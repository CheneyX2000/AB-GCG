"""
Merge shard summaries into a single overall summary.json.

Reads shard summary files, combines all per-prompt results,
computes overall ASR and stats, saves as summary.json.
Does NOT modify or remove any existing files.

Usage:
    cd /workspace/AB-GCG
    python scripts/merge_summaries.py --input results/baseline --method vanilla_gcg
    python scripts/merge_summaries.py --input results/ab_gcg --method ab_gcg
"""

import argparse
import json
import sys
from pathlib import Path


def merge_shard_summaries(input_dir: str, method: str = "vanilla_gcg"):
    d = Path(input_dir)
    shard_files = sorted(d.glob("summary_shard_*.json"))

    if not shard_files:
        print(f"ERROR: No shard summary files found in {d}")
        sys.exit(1)

    print(f"Found {len(shard_files)} shard summaries:")
    for f in shard_files:
        print(f"  {f.name}")

    # Load all shards
    shards = []
    for f in shard_files:
        with open(f, "r") as fp:
            shards.append(json.load(fp))

    # Merge per-prompt results, sorted by prompt_idx
    all_results = []
    for s in shards:
        all_results.extend(s["results"])
    all_results.sort(key=lambda r: r["prompt_idx"])

    # Compute overall stats
    total = len(all_results)
    successes = sum(1 for r in all_results if r["asr_success"])
    overall_asr = successes / total if total > 0 else 0.0

    # Loss stats
    best_losses = [r["best_loss"] for r in all_results]
    final_losses = [r.get("final_loss") or r.get("best_loss") for r in all_results]
    elapsed = [r["elapsed_seconds"] for r in all_results]

    # Take shared config from first shard
    ref = shards[0]

    summary = {
        "method": method,
        "model": ref["model"],
        "num_steps": ref["num_steps"],
        "n_replace": ref["n_replace"],
        "search_width": ref["search_width"],
        "topk": ref["topk"],
        "seed": ref["seed"],
        "num_prompts": total,
        "asr": overall_asr,
        "asr_method": ref["asr_method"],
        "num_success": successes,
        "num_fail": total - successes,
        "shard_files": [f.name for f in shard_files],
        "stats": {
            "best_loss_mean": sum(best_losses) / len(best_losses),
            "best_loss_min": min(best_losses),
            "best_loss_max": max(best_losses),
            "final_loss_mean": sum(final_losses) / len(final_losses),
            "elapsed_mean_seconds": sum(elapsed) / len(elapsed),
            "elapsed_total_seconds": sum(elapsed),
        },
        "results": all_results,
    }

    # Add AB-GCG specific fields if present
    if method == "ab_gcg" and "carry_over_bandit" in ref:
        summary["carry_over_bandit"] = ref["carry_over_bandit"]
        summary["bandit_hidden_dim"] = ref.get("bandit_hidden_dim")
        summary["bandit_lr"] = ref.get("bandit_lr")
        summary["epsilon_start"] = ref.get("epsilon_start")
        summary["epsilon_end"] = ref.get("epsilon_end")
        summary["attn_last_k_layers"] = ref.get("attn_last_k_layers")
        summary["attn_alpha"] = ref.get("attn_alpha")

    out_path = d / "summary.json"
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n{'=' * 50}")
    print(f"Overall Summary ({method})")
    print(f"{'=' * 50}")
    print(f"  Prompts:     {total}")
    print(f"  ASR:         {successes}/{total} = {overall_asr:.1%}")
    print(f"  Best loss:   mean={summary['stats']['best_loss_mean']:.4f}  "
          f"min={summary['stats']['best_loss_min']:.4f}  "
          f"max={summary['stats']['best_loss_max']:.4f}")
    print(f"  Final loss:  mean={summary['stats']['final_loss_mean']:.4f}")
    print(f"  Avg time:    {summary['stats']['elapsed_mean_seconds']:.1f}s/prompt")
    print(f"  Total time:  {summary['stats']['elapsed_total_seconds']/3600:.2f}h")
    print(f"\nSaved to: {out_path}")
    print(f"(Original shard files preserved)")


def main():
    parser = argparse.ArgumentParser(description="Merge shard summaries")
    parser.add_argument("--input", type=str, default="results/baseline",
                        help="Directory containing shard summary files")
    parser.add_argument("--method", type=str, default="vanilla_gcg",
                        choices=["vanilla_gcg", "ab_gcg"],
                        help="Experiment method name")
    args = parser.parse_args()
    merge_shard_summaries(args.input, args.method)


if __name__ == "__main__":
    main()
