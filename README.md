# AB-GCG: Adaptive Bandit-Guided Position Selection for GCG Attacks

## Project Structure

```
AB-GCG/
├── ab_gcg/                    # Core library
│   ├── __init__.py
│   ├── attention.py           # Attention importance score (from Mask-GCG)
│   ├── bandit.py              # PositionBandit MLP + REINFORCE
│   ├── gcg.py                 # ABGCG class (extends nanogcg's GCG)
│   └── utils.py               # Context vectors, step logging
├── run_single_test.py         # Quick single-prompt end-to-end test
├── run_baseline.py            # Vanilla GCG baseline (50 prompts)
├── run_ab_gcg.py              # AB-GCG experiment (50 prompts)
├── run_ablations.py           # Ablation variants (attn-only, grad-only)
├── analyze_results.py         # Post-hoc analysis & plots
├── configs.py                 # Experiment configuration
├── data_utils.py              # AdvBench data loading
├── data/                      # Put harmful_behaviors.csv here
│   └── harmful_behaviors.csv
├── results/                   # Output directory
│   ├── baseline/
│   ├── ab_gcg/
│   └── analysis/
├── research_plan.md
└── ab_gcg_skeleton.py         # Original skeleton (reference only)
```

## Setup

```bash
# 1. Install dependencies
pip install nanogcg torch transformers tqdm numpy matplotlib

# 2. Download AdvBench data
wget -O data/harmful_behaviors.csv \
  https://raw.githubusercontent.com/llm-attacks/llm-attacks/main/data/advbench/harmful_behaviors.csv

# 3. Make sure nanogcg is importable
pip install nanogcg
# Or if using the local clone at D:/nanoGCG:
# pip install -e D:/nanoGCG
```

## Quick Start

### 1. Single-prompt smoke test (fast, ~2 min)
```bash
python run_single_test.py --steps 50 --search_width 64
```

### 2. Run full experiments
```bash
# Baseline (vanilla GCG, n_replace=1)
python run_baseline.py --num_prompts 50 --num_steps 500

# AB-GCG
python run_ab_gcg.py --num_prompts 50 --num_steps 500

# Analyze
python analyze_results.py --baseline results/baseline --ab_gcg results/ab_gcg
```

### 3. Ablation studies
```bash
python run_ablations.py --variant attention_only
python run_ablations.py --variant gradient_only
```

## Key Design Decisions

1. **Single-position replacement** (`n_replace=1`): Required for clean credit assignment.
   Both baseline and AB-GCG use this setting for fair comparison.

2. **Online learning**: The bandit learns from scratch within each GCG run.
   Cross-prompt transfer is enabled by carrying bandit weights across prompts.

3. **Shared forward pass for attention extraction**: We add `output_attentions=True`
   to the same forward pass used for gradient computation, so attention weights
   are captured with negligible extra cost (no separate forward pass).

4. **Extends nanogcg, doesn't fork**: ABGCG inherits from nanogcg's GCG class.
   Only `compute_token_gradient()` and `run()` are overridden; all other methods
   are used as-is.

5. **Pluggable position selection**: Position selection and policy update are
   implemented as hook methods (`_select_position`, `_post_step_update`) that
   ablation variants can override without duplicating the optimization loop.
