#!/bin/bash
# ==============================================================================
# Run AB-GCG experiment in parallel across 4 GPUs.
#
# Splits 50 prompts into 4 shards (13+13+12+12) and runs each on a separate
# GPU. Each shard maintains its own bandit carry-over chain (weights transfer
# across prompts within the shard). Per-prompt results use consistent
# prompt_XXX.json naming; shard summaries + bandit weights are saved separately.
#
# NOTE on carry_over_bandit: In parallel mode, bandit weights only carry over
# within each shard (not across shards). This means each shard's bandit learns
# from ~12-13 prompts instead of all 50. For a fully sequential carry-over,
# run without --start_idx/--end_idx (single GPU). The parallel trade-off is
# acceptable for the initial experiment since:
#   (1) the main comparison is AB-GCG vs vanilla GCG, not carry-over vs not
#   (2) each shard still has enough prompts for meaningful online learning
#
# Usage:
#   cd /workspace/AB-GCG
#   bash scripts/run_ab_gcg_parallel.sh
#
# Monitor:
#   watch -n 1 nvidia-smi
#   tail -f results/ab_gcg/shard_*.log
# ==============================================================================

set -e

NUM_PROMPTS=50
NUM_STEPS=500
OUTPUT_DIR=results/ab_gcg

mkdir -p $OUTPUT_DIR

echo "Launching 4-GPU parallel AB-GCG..."

# Shard 0: prompts 0-12 on GPU 0
CUDA_VISIBLE_DEVICES=0 python run_ab_gcg.py \
    --num_prompts $NUM_PROMPTS --num_steps $NUM_STEPS \
    --start_idx 0 --end_idx 13 --output_dir $OUTPUT_DIR \
    --carry_over \
    > $OUTPUT_DIR/shard_0.log 2>&1 &
echo "  GPU 0: prompts [0, 13)  PID=$!"

# Shard 1: prompts 13-25 on GPU 1
CUDA_VISIBLE_DEVICES=1 python run_ab_gcg.py \
    --num_prompts $NUM_PROMPTS --num_steps $NUM_STEPS \
    --start_idx 13 --end_idx 26 --output_dir $OUTPUT_DIR \
    --carry_over \
    > $OUTPUT_DIR/shard_1.log 2>&1 &
echo "  GPU 1: prompts [13, 26) PID=$!"

# Shard 2: prompts 26-37 on GPU 2
CUDA_VISIBLE_DEVICES=2 python run_ab_gcg.py \
    --num_prompts $NUM_PROMPTS --num_steps $NUM_STEPS \
    --start_idx 26 --end_idx 38 --output_dir $OUTPUT_DIR \
    --carry_over \
    > $OUTPUT_DIR/shard_2.log 2>&1 &
echo "  GPU 2: prompts [26, 38) PID=$!"

# Shard 3: prompts 38-49 on GPU 3
CUDA_VISIBLE_DEVICES=3 python run_ab_gcg.py \
    --num_prompts $NUM_PROMPTS --num_steps $NUM_STEPS \
    --start_idx 38 --end_idx 50 --output_dir $OUTPUT_DIR \
    --carry_over \
    > $OUTPUT_DIR/shard_3.log 2>&1 &
echo "  GPU 3: prompts [38, 50) PID=$!"

echo ""
echo "All shards launched. Monitor with:"
echo "  watch -n 1 nvidia-smi"
echo "  tail -f $OUTPUT_DIR/shard_*.log"
echo ""
echo "Waiting for all shards to finish..."
wait
echo "All shards complete!"
echo ""
echo "Output files:"
echo "  Per-prompt:  $OUTPUT_DIR/prompt_XXX.json"
echo "  Step logs:   $OUTPUT_DIR/steplog_XXX.json"
echo "  Shard sums:  $OUTPUT_DIR/summary_shard_*.json"
echo "  Bandit wts:  $OUTPUT_DIR/bandit_shard_*.pt"
echo ""
echo "Next: merge shard summaries into overall summary.json"
