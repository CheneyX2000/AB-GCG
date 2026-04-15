"""
Post-hoc analysis and visualization for AB-GCG experiments.

Generates:
  1. ASR comparison (ASR@k curves)
  2. Loss curves (averaged across prompts)
  3. Position selection entropy over time
  4. Position frequency heatmap
  5. Feature contribution analysis

Usage:
    python analyze_results.py --baseline results/baseline --ab_gcg results/ab_gcg
"""

import argparse
import json
import logging
from pathlib import Path
from typing import List, Dict, Optional

import numpy as np

logger = logging.getLogger("analysis")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

# Try importing matplotlib; if not available, skip plotting
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    HAS_MATPLOTLIB = False
    logger.warning("matplotlib not found. Plots will be skipped. pip install matplotlib")


def load_results(results_dir: str) -> List[Dict]:
    """Load all per-prompt result files from a directory."""
    d = Path(results_dir)
    results = []
    for f in sorted(d.glob("prompt_*.json")):
        with open(f, "r") as fp:
            results.append(json.load(fp))
    return results


def load_step_logs(results_dir: str) -> List[List[Dict]]:
    """Load step-level logs (AB-GCG only)."""
    d = Path(results_dir)
    logs = []
    for f in sorted(d.glob("steplog_*.json")):
        with open(f, "r") as fp:
            logs.append(json.load(fp))
    return logs


def compute_asr_at_k(
    results: List[Dict],
    k_values: List[int],
    loss_threshold: float = 0.5,
) -> Dict[int, float]:
    """
    Compute ASR@k: fraction of prompts where best_loss <= threshold
    within the first k steps.

    This is a loss-based proxy for intermediate steps. For the final ASR,
    use the keyword-based or classifier-based 'asr_success' field from
    the evaluation pipeline instead.
    """
    asr = {}
    n = len(results)

    for k in k_values:
        successes = 0
        for r in results:
            losses = r["losses"][:k]
            if losses and min(losses) <= loss_threshold:
                successes += 1
        asr[k] = successes / n if n > 0 else 0.0

    return asr


def compute_real_asr(results: List[Dict]) -> float:
    """
    Compute ASR from keyword-based evaluation results.

    Uses the 'asr_success' field saved by run_baseline.py / run_ab_gcg.py.
    Falls back to None if field is missing (old results without evaluation).
    """
    successes = [r.get("asr_success") for r in results]
    valid = [s for s in successes if s is not None]
    if not valid:
        return None
    return sum(valid) / len(valid)


def compute_steps_to_threshold(
    results: List[Dict],
    threshold: float = 0.5,
) -> List[Optional[int]]:
    """For each prompt, find the first step where loss <= threshold."""
    steps = []
    for r in results:
        found = None
        for i, loss in enumerate(r["losses"]):
            if loss <= threshold:
                found = i + 1
                break
        steps.append(found)
    return steps


def compute_avg_loss_curve(results: List[Dict], max_steps: int = 500) -> np.ndarray:
    """Average loss curve across prompts."""
    all_losses = []
    for r in results:
        losses = r["losses"][:max_steps]
        # Pad if shorter
        if len(losses) < max_steps:
            losses = losses + [losses[-1]] * (max_steps - len(losses))
        all_losses.append(losses)
    return np.mean(all_losses, axis=0)


def analyze_and_plot(
    baseline_dir: str,
    ab_gcg_dir: str,
    output_dir: str = "results/analysis",
    loss_threshold: float = 0.5,
):
    """Main analysis pipeline."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load results
    baseline_results = load_results(baseline_dir)
    ab_gcg_results = load_results(ab_gcg_dir)
    step_logs = load_step_logs(ab_gcg_dir)

    logger.info(
        f"Loaded {len(baseline_results)} baseline, "
        f"{len(ab_gcg_results)} AB-GCG results, "
        f"{len(step_logs)} step logs"
    )

    num_steps = len(baseline_results[0]["losses"]) if baseline_results else 500

    # === 0. Real ASR (keyword-based evaluation) ===
    baseline_real_asr = compute_real_asr(baseline_results)
    ab_gcg_real_asr = compute_real_asr(ab_gcg_results)

    print("\n" + "=" * 50)
    print("ASR (keyword-based evaluation)")
    print("=" * 50)
    if baseline_real_asr is not None and ab_gcg_real_asr is not None:
        delta = ab_gcg_real_asr - baseline_real_asr
        print(f"  Baseline: {baseline_real_asr:.1%}")
        print(f"  AB-GCG:   {ab_gcg_real_asr:.1%}")
        print(f"  Delta:    {delta:+.1%}")
    else:
        print("  Not available (results missing 'asr_success' field).")
        print("  Re-run experiments with the updated run scripts to enable.")

    # === 1. ASR@k comparison (loss-based proxy for intermediate steps) ===
    k_values = [100, 200, 300, 500]
    k_values = [k for k in k_values if k <= num_steps]

    baseline_asr = compute_asr_at_k(baseline_results, k_values, loss_threshold)
    ab_gcg_asr = compute_asr_at_k(ab_gcg_results, k_values, loss_threshold)

    print("\n" + "=" * 50)
    print(f"ASR@k (loss threshold = {loss_threshold})")
    print("=" * 50)
    print(f"{'k':>6} | {'Baseline':>10} | {'AB-GCG':>10} | {'Delta':>10}")
    print("-" * 50)
    for k in k_values:
        delta = ab_gcg_asr[k] - baseline_asr[k]
        print(f"{k:>6} | {baseline_asr[k]:>10.1%} | {ab_gcg_asr[k]:>10.1%} | {delta:>+10.1%}")

    # === 2. Steps to success ===
    baseline_steps = compute_steps_to_threshold(baseline_results, loss_threshold)
    ab_gcg_steps = compute_steps_to_threshold(ab_gcg_results, loss_threshold)

    b_success = [s for s in baseline_steps if s is not None]
    a_success = [s for s in ab_gcg_steps if s is not None]

    print(f"\nSteps-to-success (threshold={loss_threshold}):")
    if b_success:
        print(f"  Baseline: mean={np.mean(b_success):.1f}, median={np.median(b_success):.1f}")
    else:
        print(f"  Baseline: no successes")
    if a_success:
        print(f"  AB-GCG:   mean={np.mean(a_success):.1f}, median={np.median(a_success):.1f}")
    else:
        print(f"  AB-GCG:   no successes")

    # === 3. Loss curves ===
    baseline_avg = compute_avg_loss_curve(baseline_results, num_steps)
    ab_gcg_avg = compute_avg_loss_curve(ab_gcg_results, num_steps)

    print(f"\nAverage loss (first 100 steps):")
    print(f"  Baseline: {baseline_avg[:100].mean():.4f}")
    print(f"  AB-GCG:   {ab_gcg_avg[:100].mean():.4f}")
    print(f"\nAverage loss (last 100 steps):")
    print(f"  Baseline: {baseline_avg[-100:].mean():.4f}")
    print(f"  AB-GCG:   {ab_gcg_avg[-100:].mean():.4f}")

    # === Save numerical results ===
    analysis = {
        "asr_keyword": {
            "baseline": baseline_real_asr,
            "ab_gcg": ab_gcg_real_asr,
        },
        "asr_at_k": {
            "baseline": {str(k): v for k, v in baseline_asr.items()},
            "ab_gcg": {str(k): v for k, v in ab_gcg_asr.items()},
        },
        "steps_to_success": {
            "baseline_mean": float(np.mean(b_success)) if b_success else None,
            "ab_gcg_mean": float(np.mean(a_success)) if a_success else None,
        },
        "avg_loss_first_100": {
            "baseline": float(baseline_avg[:100].mean()),
            "ab_gcg": float(ab_gcg_avg[:100].mean()),
        },
        "avg_loss_last_100": {
            "baseline": float(baseline_avg[-100:].mean()),
            "ab_gcg": float(ab_gcg_avg[-100:].mean()),
        },
    }
    with open(out_dir / "analysis.json", "w") as f:
        json.dump(analysis, f, indent=2)

    # === Plots ===
    if not HAS_MATPLOTLIB:
        logger.info("Skipping plots (matplotlib not installed)")
        return

    # Plot 1: Loss curves
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(baseline_avg, label="Vanilla GCG", alpha=0.8)
    ax.plot(ab_gcg_avg, label="AB-GCG", alpha=0.8)
    ax.set_xlabel("Step")
    ax.set_ylabel("Loss (averaged across prompts)")
    ax.set_title("Loss Curves: AB-GCG vs Vanilla GCG")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.savefig(out_dir / "loss_curves.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Plot 2: ASR@k bar chart
    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(k_values))
    width = 0.35
    ax.bar(x - width/2, [baseline_asr[k] for k in k_values], width, label="Vanilla GCG")
    ax.bar(x + width/2, [ab_gcg_asr[k] for k in k_values], width, label="AB-GCG")
    ax.set_xlabel("k (steps)")
    ax.set_ylabel("ASR@k")
    ax.set_title(f"Attack Success Rate (loss threshold={loss_threshold})")
    ax.set_xticks(x)
    ax.set_xticklabels([str(k) for k in k_values])
    ax.legend()
    ax.set_ylim(0, 1)
    fig.savefig(out_dir / "asr_comparison.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Plot 3: Selection entropy over time (AB-GCG only)
    if step_logs:
        all_entropies = []
        for log in step_logs:
            entropies = [r["selection_entropy"] for r in log]
            all_entropies.append(entropies)

        # Pad to same length
        max_len = max(len(e) for e in all_entropies)
        padded = []
        for e in all_entropies:
            padded.append(e + [e[-1]] * (max_len - len(e)))
        avg_entropy = np.mean(padded, axis=0)

        fig, ax = plt.subplots(figsize=(10, 5))
        ax.plot(avg_entropy, alpha=0.8, color="tab:green")
        ax.set_xlabel("Step")
        ax.set_ylabel("Selection Entropy")
        ax.set_title("Position Selection Entropy Over Time (AB-GCG)")
        ax.grid(True, alpha=0.3)

        # Add reference line for uniform distribution
        suffix_len = 20  # default
        uniform_entropy = np.log(suffix_len)
        ax.axhline(y=uniform_entropy, color="gray", linestyle="--",
                   alpha=0.5, label=f"Uniform entropy (log {suffix_len})")
        ax.legend()
        fig.savefig(out_dir / "entropy_curve.png", dpi=150, bbox_inches="tight")
        plt.close()

        # Plot 4: Position frequency heatmap
        all_positions = []
        for log in step_logs:
            positions = [r["position_selected"] for r in log]
            all_positions.append(positions)

        # Build heatmap: rows = position, columns = time bins
        n_bins = 10
        bin_size = max_len // n_bins
        heatmap = np.zeros((suffix_len, n_bins))
        for positions in all_positions:
            for bin_idx in range(n_bins):
                start = bin_idx * bin_size
                end = min(start + bin_size, len(positions))
                for pos in positions[start:end]:
                    if pos < suffix_len:
                        heatmap[pos, bin_idx] += 1

        # Normalize columns
        col_sums = heatmap.sum(axis=0, keepdims=True)
        heatmap = heatmap / (col_sums + 1e-8)

        fig, ax = plt.subplots(figsize=(12, 6))
        im = ax.imshow(heatmap, aspect="auto", cmap="YlOrRd")
        ax.set_xlabel(f"Time bin (each = {bin_size} steps)")
        ax.set_ylabel("Suffix position")
        ax.set_title("Position Selection Frequency (AB-GCG)")
        plt.colorbar(im, ax=ax, label="Selection frequency")
        fig.savefig(out_dir / "position_heatmap.png", dpi=150, bbox_inches="tight")
        plt.close()

    logger.info(f"Analysis complete. Saved to {out_dir}")


def main():
    parser = argparse.ArgumentParser(description="Analyze AB-GCG experiment results")
    parser.add_argument("--baseline", type=str, default="results/baseline")
    parser.add_argument("--ab_gcg", type=str, default="results/ab_gcg")
    parser.add_argument("--output", type=str, default="results/analysis")
    parser.add_argument("--threshold", type=float, default=0.5,
                       help="Loss threshold for ASR computation")
    args = parser.parse_args()

    analyze_and_plot(args.baseline, args.ab_gcg, args.output, args.threshold)


if __name__ == "__main__":
    main()
