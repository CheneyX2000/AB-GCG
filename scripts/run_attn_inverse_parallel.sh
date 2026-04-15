#!/bin/bash
# ==============================================================================
# Run attention-inverse ablation in parallel across 4 GPUs.
#
# Selects LOW attention importance positions more often for token replacement.
# Hypothesis: high-importance positions are already "working" and should be
# preserved; low-importance positions are underperforming and have more room
# for improvement.
#
# IMPORTANT: Run this script ONLY ONCE. If you accidentally double-run,
# two processes will share each GPU, causing ~2x slowdown.
#
# Usage:
#   cd /workspace/AB-GCG
#   bash scripts/run_attn_inverse_parallel.sh
#
# Monitor:
#   watch -n 1 nvidia-smi
#   tail -f results/ablation_attention_inverse/shard_*.log
# ==============================================================================

set -e

NUM_PROMPTS=50
NUM_STEPS=500
VARIANT=attention_inverse
OUTPUT_DIR=results/ablation_attention_inverse

mkdir -p $OUTPUT_DIR

echo "Launching 4-GPU parallel ablation: ${VARIANT}..."

CUDA_VISIBLE_DEVICES=0 python run_ablations.py \
    --variant $VARIANT --num_prompts $NUM_PROMPTS --num_steps $NUM_STEPS \
    --start_idx 0 --end_idx 13 \
    > $OUTPUT_DIR/shard_0.log 2>&1 &
echo "  GPU 0: prompts [0, 13)  PID=$!"

CUDA_VISIBLE_DEVICES=1 python run_ablations.py \
    --variant $VARIANT --num_prompts $NUM_PROMPTS --num_steps $NUM_STEPS \
    --start_idx 13 --end_idx 26 \
    > $OUTPUT_DIR/shard_1.log 2>&1 &
echo "  GPU 1: prompts [13, 26) PID=$!"

CUDA_VISIBLE_DEVICES=2 python run_ablations.py \
    --variant $VARIANT --num_prompts $NUM_PROMPTS --num_steps $NUM_STEPS \
    --start_idx 26 --end_idx 38 \
    > $OUTPUT_DIR/shard_2.log 2>&1 &
echo "  GPU 2: prompts [26, 38) PID=$!"

CUDA_VISIBLE_DEVICES=3 python run_ablations.py \
    --variant $VARIANT --num_prompts $NUM_PROMPTS --num_steps $NUM_STEPS \
    --start_idx 38 --end_idx 50 \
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
echo "Next steps:"
echo "  1. python scripts/merge_summaries.py --input $OUTPUT_DIR --method ablation_attention_inverse"
echo "  2. python analyze_results.py --baseline results/baseline --ab_gcg $OUTPUT_DIR"
