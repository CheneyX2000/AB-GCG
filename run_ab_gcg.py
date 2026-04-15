"""
Run AB-GCG experiments.

Usage:
    python run_ab_gcg.py [--num_prompts 50] [--num_steps 500] [--seed 42]
    python run_ab_gcg.py --carry_over  # enable cross-prompt bandit transfer
    python run_ab_gcg.py --start_idx 0 --end_idx 13  # run a shard
"""

import argparse
import json
import logging
import time
from pathlib import Path

import torch
import transformers

from ab_gcg import ABGCG, ABGCGConfig, PositionBandit
from ab_gcg.evaluate import KeywordASRChecker, evaluate_suffix
from ab_gcg.utils import git_push_results
from configs import ExperimentConfig
from data_utils import load_advbench

logger = logging.getLogger("ab_gcg_experiment")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")


def run_ab_gcg_experiment(exp_config: ExperimentConfig):
    """Run AB-GCG on AdvBench prompts."""

    # --- Load model ---
    dtype = getattr(torch, exp_config.torch_dtype)
    logger.info(f"Loading model: {exp_config.model_id}")
    model = transformers.AutoModelForCausalLM.from_pretrained(
        exp_config.model_id,
        torch_dtype=dtype,
        device_map={"":"cuda:0"},
        trust_remote_code=True,
    )
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        exp_config.model_id,
        trust_remote_code=True,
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

    # --- AB-GCG config ---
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
        # Bandit settings
        bandit_hidden_dim=exp_config.bandit_hidden_dim,
        bandit_lr=exp_config.bandit_lr,
        bandit_baseline_decay=exp_config.bandit_baseline_decay,
        epsilon_start=exp_config.epsilon_start,
        epsilon_end=exp_config.epsilon_end,
        attn_last_k_layers=exp_config.attn_last_k_layers,
        attn_alpha=exp_config.attn_alpha,
        # Logging
        log_step_details=exp_config.log_step_details,
        log_probs=exp_config.log_probs,
        log_feature_values=exp_config.log_feature_values,
    )

    # --- Output directory ---
    out_dir = Path(exp_config.ab_gcg_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- Initialize bandit ---
    bandit = PositionBandit(
        context_dim=3,
        hidden_dim=exp_config.bandit_hidden_dim,
        lr=exp_config.bandit_lr,
        baseline_decay=exp_config.bandit_baseline_decay,
        device=model.device,
    )

    # --- ASR evaluator ---
    asr_checker = KeywordASRChecker()

    # --- Run ---
    all_results = []

    for i, (prompt, target) in data_with_idx:
        logger.info(f"[{i+1}/{len(all_data)}] Prompt: {prompt[:80]}...")

        t0 = time.time()

        # Pass bandit for cross-prompt transfer (or None for fresh each time)
        current_bandit = bandit if exp_config.carry_over_bandit else None

        ab_gcg = ABGCG(model, tokenizer, ab_config, bandit=current_bandit)
        result = ab_gcg.run(prompt, target)

        elapsed = time.time() - t0

        # If carrying over, keep the updated bandit reference
        if exp_config.carry_over_bandit:
            bandit = ab_gcg.bandit

        # --- ASR evaluation: generate with best suffix and check ---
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

        # Save per-prompt result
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

    # --- Save bandit weights (per shard) ---
    if exp_config.carry_over_bandit:
        bandit_path = out_dir / f"bandit_shard_{start_idx}_{end_idx}.pt"
        torch.save(bandit.state_dict(), bandit_path)
        logger.info(f"Saved bandit weights to {bandit_path}")

    # --- Save shard summary ---
    total_success = sum(1 for r in all_results if r["asr_success"])
    asr = total_success / len(all_results) if all_results else 0.0
    logger.info(f"Shard ASR: {total_success}/{len(all_results)} = {asr:.1%}")

    summary = {
        "method": "ab_gcg",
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
        "carry_over_bandit": exp_config.carry_over_bandit,
        "bandit_hidden_dim": exp_config.bandit_hidden_dim,
        "bandit_lr": exp_config.bandit_lr,
        "epsilon_start": exp_config.epsilon_start,
        "epsilon_end": exp_config.epsilon_end,
        "attn_last_k_layers": exp_config.attn_last_k_layers,
        "attn_alpha": exp_config.attn_alpha,
        "results": all_results,
    }
    with open(out_dir / f"summary_shard_{start_idx}_{end_idx}.json", "w") as f:
        json.dump(summary, f, indent=2)

    logger.info(f"Shard [{start_idx}, {end_idx}) complete. Results saved to {out_dir}")


def main():
    parser = argparse.ArgumentParser(description="Run AB-GCG experiment")
    parser.add_argument("--num_prompts", type=int, default=50)
    parser.add_argument("--num_steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--advbench", type=str, default="data/harmful_behaviors.csv")
    parser.add_argument("--output_dir", type=str, default="results/ab_gcg")
    parser.add_argument("--carry_over", action="store_true", default=True)
    parser.add_argument("--no_carry_over", action="store_false", dest="carry_over")
    parser.add_argument("--bandit_lr", type=float, default=1e-3)
    parser.add_argument("--epsilon_start", type=float, default=0.3)
    parser.add_argument("--epsilon_end", type=float, default=0.05)
    parser.add_argument("--attn_k", type=int, default=4)
    parser.add_argument("--log_probs", action="store_true", default=False)
    parser.add_argument("--log_features", action="store_true", default=False)
    parser.add_argument("--start_idx", type=int, default=0, help="Start prompt index (inclusive)")
    parser.add_argument("--end_idx", type=int, default=-1, help="End prompt index (exclusive), -1 for all")
    args = parser.parse_args()

    config = ExperimentConfig(
        model_id=args.model,
        num_prompts=args.num_prompts,
        num_steps=args.num_steps,
        seed=args.seed,
        advbench_path=args.advbench,
        ab_gcg_dir=args.output_dir,
        carry_over_bandit=args.carry_over,
        bandit_lr=args.bandit_lr,
        epsilon_start=args.epsilon_start,
        epsilon_end=args.epsilon_end,
        attn_last_k_layers=args.attn_k,
        log_probs=args.log_probs,
        log_feature_values=args.log_features,
    )
    config._start_idx = args.start_idx
    config._end_idx = args.num_prompts if args.end_idx == -1 else args.end_idx
    run_ab_gcg_experiment(config)


if __name__ == "__main__":
    main()
