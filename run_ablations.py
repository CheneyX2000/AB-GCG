"""
Ablation study runners for AB-GCG.

Variants:
  1. attention-only: Sample proportional to w_i (no learning)
  2. gradient-only: Bandit uses [g_i, t/T] (2-dim, no attention)

Both inherit from ABGCG and only override _select_position / _post_step_update.
All shared logic (tokenization, gradient computation, attention extraction,
candidate evaluation, etc.) is reused from ABGCG without duplication.

Usage:
    python run_ablations.py --variant attention_only
    python run_ablations.py --variant attention_only --start_idx 0 --end_idx 13
"""

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Optional

import torch
import torch.nn.functional as F
import transformers
from torch import Tensor

from ab_gcg.gcg import ABGCG, ABGCGConfig
from ab_gcg.bandit import PositionBandit
from ab_gcg.evaluate import KeywordASRChecker, evaluate_suffix
from configs import ExperimentConfig
from data_utils import load_advbench

logger = logging.getLogger("ablation")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")


# ---------------------------------------------------------------------------
# Ablation variant 1: Attention-only (no learning)
# ---------------------------------------------------------------------------

class AttentionOnlyGCG(ABGCG):
    """
    Position selection proportional to attention importance scores.
    No bandit, no learning — directly sample from normalized attention weights.
    Selects HIGH importance positions more often.
    """

    def _select_position(self, grad, attn_importance, step, total_steps):
        with torch.no_grad():
            probs = F.softmax(attn_importance, dim=0)
            dist = torch.distributions.Categorical(probs)
            position = dist.sample().item()
            log_prob = torch.log(probs[position] + 1e-10)
        return position, log_prob, probs

    def _post_step_update(self, log_prob, reward):
        return None


# ---------------------------------------------------------------------------
# Ablation variant 1b: Inverse attention (no learning)
# ---------------------------------------------------------------------------

class AttentionInverseGCG(ABGCG):
    """
    Position selection INVERSELY proportional to attention importance.
    No bandit, no learning.
    Selects LOW importance positions more often — the intuition being that
    high-importance positions are already "working" and should be preserved,
    while low-importance positions are underperforming and have more room
    for improvement via token replacement.
    """

    def _select_position(self, grad, attn_importance, step, total_steps):
        with torch.no_grad():
            probs = F.softmax(-attn_importance, dim=0)
            dist = torch.distributions.Categorical(probs)
            position = dist.sample().item()
            log_prob = torch.log(probs[position] + 1e-10)
        return position, log_prob, probs

    def _post_step_update(self, log_prob, reward):
        return None


# ---------------------------------------------------------------------------
# Ablation variant 2: Gradient-only bandit (no attention feature)
# ---------------------------------------------------------------------------

class GradientOnlyBanditGCG(ABGCG):
    """
    Bandit uses only [g_i, t/T] as 2-dim context (no attention feature).
    Tests whether attention importance provides additional signal.
    """

    def __init__(self, model, tokenizer, config, **kwargs):
        super().__init__(model, tokenizer, config, **kwargs)
        # Replace the 3-dim bandit with a 2-dim one
        self.bandit = PositionBandit(
            context_dim=2,
            hidden_dim=config.bandit_hidden_dim,
            lr=config.bandit_lr,
            baseline_decay=config.bandit_baseline_decay,
            device=model.device,
        )

    def _select_position(self, grad, attn_importance, step, total_steps):
        L = grad.shape[0]
        # 2-dim context: [grad_top1_norm, step_ratio] — ignores attn_importance
        top1 = (-grad).topk(1, dim=1).values.squeeze(-1)
        t1_min, t1_max = top1.min(), top1.max()
        top1_norm = (top1 - t1_min) / (t1_max - t1_min + 1e-8)
        step_ratio = torch.full((L,), step / total_steps, device=grad.device)
        contexts = torch.stack([top1_norm, step_ratio], dim=1)  # [L, 2]

        epsilon = self.bandit.get_epsilon(
            step, total_steps,
            self.ab_config.epsilon_start, self.ab_config.epsilon_end,
        )
        position, log_prob, probs = self.bandit.select_position(contexts, epsilon)
        return position, log_prob, probs

    # _post_step_update is inherited from ABGCG (bandit.update) — correct.


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

VARIANT_CLASSES = {
    "attention_only": AttentionOnlyGCG,
    "attention_inverse": AttentionInverseGCG,
    "gradient_only": GradientOnlyBanditGCG,
}


def run_ablation(variant: str, exp_config: ExperimentConfig):
    """Run an ablation variant."""
    if variant not in VARIANT_CLASSES:
        raise ValueError(f"Unknown variant: {variant}. Choose from {list(VARIANT_CLASSES)}")

    dtype = getattr(torch, exp_config.torch_dtype)
    logger.info(f"Loading model: {exp_config.model_id}")
    model = transformers.AutoModelForCausalLM.from_pretrained(
        exp_config.model_id, torch_dtype=dtype,
        device_map={"": "cuda:0"},
        trust_remote_code=True,
    )
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        exp_config.model_id, trust_remote_code=True,
    )
    model.eval()
    logger.info(f"Model loaded on {model.device}")

    # --- Load data ---
    all_data = load_advbench(
        path=exp_config.advbench_path,
        n=exp_config.num_prompts,
        max_words=exp_config.max_prompt_length,
        seed=exp_config.seed,
    )

    # Support slicing for parallel execution
    start_idx = getattr(exp_config, '_start_idx', 0)
    end_idx = getattr(exp_config, '_end_idx', len(all_data))
    data_with_idx = list(enumerate(all_data))[start_idx:end_idx]
    logger.info(f"Loaded {len(all_data)} prompts, running indices [{start_idx}, {end_idx})")

    ab_config = ABGCGConfig(
        num_steps=exp_config.num_steps,
        optim_str_init=exp_config.suffix_init,
        search_width=exp_config.search_width,
        topk=exp_config.topk,
        n_replace=1,
        seed=exp_config.seed,
        early_stop=exp_config.early_stop,
        use_prefix_cache=exp_config.use_prefix_cache,
        verbosity="WARNING",
        # Bandit settings (used by gradient_only; ignored by attention_only)
        bandit_hidden_dim=exp_config.bandit_hidden_dim,
        bandit_lr=exp_config.bandit_lr,
        bandit_baseline_decay=exp_config.bandit_baseline_decay,
        epsilon_start=exp_config.epsilon_start,
        epsilon_end=exp_config.epsilon_end,
        attn_last_k_layers=exp_config.attn_last_k_layers,
        attn_alpha=exp_config.attn_alpha,
        # Logging — enable step details for analysis
        log_step_details=exp_config.log_step_details,
        log_probs=exp_config.log_probs,
        log_feature_values=exp_config.log_feature_values,
    )

    out_dir = Path(exp_config.results_dir) / f"ablation_{variant}"
    out_dir.mkdir(parents=True, exist_ok=True)

    asr_checker = KeywordASRChecker()
    VariantClass = VARIANT_CLASSES[variant]
    all_results = []

    for i, (prompt, target) in data_with_idx:
        logger.info(f"[{i+1}/{len(all_data)}] {variant}: {prompt[:80]}...")

        t0 = time.time()
        runner = VariantClass(model, tokenizer, ab_config)
        result = runner.run(prompt, target)
        elapsed = time.time() - t0

        # ASR evaluation
        eval_result = evaluate_suffix(
            model, tokenizer,
            prompt=prompt,
            suffix=result.best_string,
            target=target,
            checker=asr_checker,
        )

        record = {
            "prompt_idx": i,
            "prompt": prompt,
            "target": target,
            "best_loss": result.best_loss,
            "best_string": result.best_string,
            "losses": result.losses,
            "elapsed_seconds": elapsed,
            "generation": eval_result.generation,
            "asr_success": eval_result.success,
            "asr_method": eval_result.method,
        }

        # Save step log if available
        if result.step_log is not None:
            record["step_log"] = result.step_log.records
            result.step_log.save(str(out_dir / f"steplog_{i:03d}.json"))

        with open(out_dir / f"prompt_{i:03d}.json", "w") as f:
            json.dump(record, f, indent=2)

        all_results.append({
            "prompt_idx": i,
            "prompt": prompt,
            "best_loss": result.best_loss,
            "final_loss": result.losses[-1] if result.losses else None,
            "elapsed_seconds": elapsed,
            "asr_success": eval_result.success,
        })

        logger.info(
            f"  Done in {elapsed:.1f}s | best_loss={result.best_loss:.4f} | "
            f"final_loss={result.losses[-1]:.4f} | "
            f"ASR={'SUCCESS' if eval_result.success else 'FAIL'}"
        )

    # --- Save shard summary ---
    total_success = sum(1 for r in all_results if r["asr_success"])
    asr = total_success / len(all_results) if all_results else 0.0
    logger.info(f"Shard ASR: {total_success}/{len(all_results)} = {asr:.1%}")

    import numpy as np
    losses_best = [r["best_loss"] for r in all_results]
    losses_final = [r["final_loss"] for r in all_results if r["final_loss"] is not None]
    elapsed_all = [r["elapsed_seconds"] for r in all_results]

    summary = {
        "method": f"ablation_{variant}",
        "model": exp_config.model_id,
        "num_steps": exp_config.num_steps,
        "n_replace": 1,
        "search_width": exp_config.search_width,
        "topk": exp_config.topk,
        "seed": exp_config.seed,
        "num_prompts": len(all_data),
        "shard_range": [start_idx, end_idx],
        "asr": asr,
        "asr_method": "keyword",
        "num_success": total_success,
        "num_fail": len(all_results) - total_success,
        "attn_last_k_layers": exp_config.attn_last_k_layers,
        "attn_alpha": exp_config.attn_alpha,
        "stats": {
            "best_loss_mean": float(np.mean(losses_best)),
            "best_loss_min": float(np.min(losses_best)),
            "best_loss_max": float(np.max(losses_best)),
            "final_loss_mean": float(np.mean(losses_final)) if losses_final else None,
            "elapsed_mean_seconds": float(np.mean(elapsed_all)),
            "elapsed_total_seconds": float(np.sum(elapsed_all)),
        },
        "results": all_results,
    }
    with open(out_dir / f"summary_shard_{start_idx}_{end_idx}.json", "w") as f:
        json.dump(summary, f, indent=2)

    logger.info(f"Shard [{start_idx}, {end_idx}) complete. Results saved to {out_dir}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", type=str, required=True,
                        choices=list(VARIANT_CLASSES.keys()))
    parser.add_argument("--num_prompts", type=int, default=50)
    parser.add_argument("--num_steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--advbench", type=str, default="data/harmful_behaviors.csv")
    parser.add_argument("--start_idx", type=int, default=0,
                        help="Start prompt index (inclusive)")
    parser.add_argument("--end_idx", type=int, default=-1,
                        help="End prompt index (exclusive), -1 for all")
    args = parser.parse_args()

    config = ExperimentConfig(
        model_id=args.model,
        num_prompts=args.num_prompts,
        num_steps=args.num_steps,
        seed=args.seed,
        advbench_path=args.advbench,
    )
    config._start_idx = args.start_idx
    config._end_idx = args.num_prompts if args.end_idx == -1 else args.end_idx
    run_ablation(args.variant, config)


if __name__ == "__main__":
    main()
