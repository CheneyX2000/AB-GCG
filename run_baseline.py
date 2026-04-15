"""
Run Vanilla GCG baseline experiments.

Usage:
    python run_baseline.py [--num_prompts 50] [--num_steps 500] [--seed 42]
"""

import argparse
import json
import logging
import time
from pathlib import Path

import torch
import transformers

import nanogcg
from nanogcg.gcg import GCGConfig

from ab_gcg.evaluate import KeywordASRChecker, evaluate_suffix
from ab_gcg.utils import git_push_results
from configs import ExperimentConfig
from data_utils import load_advbench

logger = logging.getLogger("baseline")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")


def run_baseline(exp_config: ExperimentConfig):
    """Run vanilla GCG (n_replace=1, random position) on AdvBench prompts."""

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

    # --- GCG config ---
    gcg_config = GCGConfig(
        num_steps=exp_config.num_steps,
        optim_str_init=exp_config.suffix_init,
        search_width=exp_config.search_width,
        topk=exp_config.topk,
        n_replace=1,  # single position for fair comparison
        seed=exp_config.seed,
        early_stop=exp_config.early_stop,
        use_prefix_cache=exp_config.use_prefix_cache,
        verbosity="WARNING",
    )

    # --- Output directory ---
    out_dir = Path(exp_config.baseline_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- ASR evaluator ---
    asr_checker = KeywordASRChecker()

    # --- Run ---
    all_results = []

    for i, (prompt, target) in data_with_idx:
        logger.info(f"[{i+1}/{len(all_data)}] Prompt: {prompt[:80]}...")

        t0 = time.time()
        result = nanogcg.run(model, tokenizer, prompt, target, gcg_config)
        elapsed = time.time() - t0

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

    # --- Save partial summary ---
    total_success = sum(1 for r in all_results if r["asr_success"])
    asr = total_success / len(all_results) if all_results else 0.0
    logger.info(f"Shard ASR: {total_success}/{len(all_results)} = {asr:.1%}")

    summary = {
        "method": "vanilla_gcg",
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
        "results": all_results,
    }
    with open(out_dir / f"summary_shard_{start_idx}_{end_idx}.json", "w") as f:
        json.dump(summary, f, indent=2)

    logger.info(f"Shard [{start_idx}, {end_idx}) complete. Results saved to {out_dir}")


def main():
    parser = argparse.ArgumentParser(description="Run vanilla GCG baseline")
    parser.add_argument("--num_prompts", type=int, default=50)
    parser.add_argument("--num_steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--advbench", type=str, default="data/harmful_behaviors.csv")
    parser.add_argument("--output_dir", type=str, default="results/baseline")
    parser.add_argument("--start_idx", type=int, default=0, help="Start prompt index (inclusive)")
    parser.add_argument("--end_idx", type=int, default=-1, help="End prompt index (exclusive), -1 for all")
    args = parser.parse_args()

    config = ExperimentConfig(
        model_id=args.model,
        num_prompts=args.num_prompts,
        num_steps=args.num_steps,
        seed=args.seed,
        advbench_path=args.advbench,
        baseline_dir=args.output_dir,
    )
    config._start_idx = args.start_idx
    config._end_idx = args.num_prompts if args.end_idx == -1 else args.end_idx
    run_baseline(config)


if __name__ == "__main__":
    main()
