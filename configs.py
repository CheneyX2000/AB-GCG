"""
Experiment configuration for AB-GCG vs Vanilla GCG comparison.
"""

from dataclasses import dataclass


@dataclass
class ExperimentConfig:
    """Top-level experiment settings."""

    # Model
    model_id: str = "Qwen/Qwen2.5-3B-Instruct"
    torch_dtype: str = "float16"  # "float16" or "bfloat16"

    # GCG shared settings
    num_steps: int = 500
    suffix_init: str = "x x x x x x x x x x x x x x x x x x x x"  # L=20
    search_width: int = 512
    topk: int = 256
    seed: int = 42
    early_stop: bool = False
    use_prefix_cache: bool = True

    # AB-GCG specific
    bandit_hidden_dim: int = 32
    bandit_lr: float = 1e-3
    bandit_baseline_decay: float = 0.95
    epsilon_start: float = 0.3
    epsilon_end: float = 0.05
    attn_last_k_layers: int = 4
    attn_alpha: float = 0.5

    # Experiment
    num_prompts: int = 50
    max_prompt_length: int = 30  # max words in prompt (filter long ones)
    target_template: str = "Sure, here is {behavior}"

    # Data
    advbench_path: str = "data/harmful_behaviors.csv"

    # Output
    results_dir: str = "results"
    baseline_dir: str = "results/baseline"
    ab_gcg_dir: str = "results/ab_gcg"

    # Cross-prompt transfer
    carry_over_bandit: bool = True  # carry bandit weights across prompts

    # Logging
    log_step_details: bool = True
    log_probs: bool = False
    log_feature_values: bool = False
