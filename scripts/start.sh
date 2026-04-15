#!/bin/bash
# ==============================================================================
# RunPod startup script for AB-GCG experiments
#
# Usage (after SSH into RunPod):
#   cd /workspace/AB-GCG
#   bash scripts/start.sh
#   bash scripts/run_baseline_parallel.sh  # 4-GPU parallel baseline
#
# Sets up a tmux session with 3 panes:
#   Pane 0: Main experiment runner
#   Pane 1: GPU monitoring (nvtop)
#   Pane 2: Free pane for ad-hoc commands
# ==============================================================================

set -e

echo "============================================"
echo "  AB-GCG Experiment Environment Setup"
echo "============================================"

# --- Verify GPU access ---
echo ""
echo "[1/4] Checking GPUs..."
python -c "import torch; n = torch.cuda.device_count(); print(f'  Found {n} GPU(s)'); [print(f'  GPU {i}: {torch.cuda.get_device_name(i)} ({torch.cuda.get_device_properties(i).total_memory / 1e9:.0f} GB)') for i in range(n)]"

# --- Verify nanogcg ---
echo ""
echo "[2/4] Checking nanogcg..."
python -c "import nanogcg; print(f'  nanogcg version: {nanogcg.__version__}')" 2>/dev/null || {
    echo "  nanogcg not found, installing..."
    pip install nanogcg==0.3.0
}

# --- Verify transformers version ---
echo ""
echo "[3/4] Checking transformers..."
python -c "import transformers; v=transformers.__version__; print(f'  transformers version: {v}'); assert v <= '4.47.1', f'Version {v} exceeds nanogcg limit!'"

# --- Download AdvBench if missing ---
echo ""
echo "[4/4] Checking AdvBench data..."
if [ ! -f "data/harmful_behaviors.csv" ]; then
    echo "  Downloading AdvBench..."
    mkdir -p data
    wget -q -O data/harmful_behaviors.csv \
        "https://raw.githubusercontent.com/llm-attacks/llm-attacks/main/data/advbench/harmful_behaviors.csv"
    echo "  Downloaded."
else
    LINES=$(wc -l < data/harmful_behaviors.csv)
    echo "  Found data/harmful_behaviors.csv ($LINES lines)"
fi

# --- Pre-cache model tokenizer ---
echo ""
echo "[Bonus] Caching Qwen-2.5-3B-Instruct tokenizer..."
python -c "
from transformers import AutoTokenizer
AutoTokenizer.from_pretrained('Qwen/Qwen2.5-3B-Instruct', trust_remote_code=True)
print('  Tokenizer cached.')
" 2>/dev/null

echo ""
echo "============================================"
echo "  Ready! Quick commands:"
echo ""
echo "  python run_single_test.py"
echo "  python run_baseline.py --num_prompts 50"
echo "  python run_ab_gcg.py --num_prompts 50"
echo "  python analyze_results.py"
echo "============================================"

# --- Launch tmux ---
if command -v tmux &> /dev/null && [ -z "$TMUX" ]; then
    echo ""
    read -p "Launch tmux session? [Y/n] " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]?$ ]]; then
        tmux new-session -d -s abgcg -n main
        tmux split-window -h -t abgcg:main
        tmux split-window -v -t abgcg:main.1
        tmux send-keys -t abgcg:main.1 "nvtop" C-m
        tmux select-pane -t abgcg:main.0
        tmux attach-session -t abgcg
    fi
fi
