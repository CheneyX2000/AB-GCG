#!/bin/bash
# ==============================================================================
# Run attention-only ablation in parallel across 4 GPUs.
#
# Splits 50 prompts into 4 shards (13+13+12+12).
# No bandit learning — positions sampled from softmax(attn_importance).
#
# Usage:
#   cd /workspace/AB-GCG
#   bash scripts/run_attn_only_parallel.sh
#
# Monitor:
#   watch -n 1 nvidia-smi
#   tail -f results/ablation_attention_only/shard_*.log
# ==============================================================================

set -e

NUM_PROMPTS=50
NUM_STEPS=500
VARIANT=attention_only
OUTPUT_DIR=results/ablation_attention_only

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
echo "Output files:"
echo "  Per-prompt:  $OUTPUT_DIR/prompt_XXX.json"
echo "  Step logs:   $OUTPUT_DIR/steplog_XXX.json"
echo "  Shard sums:  $OUTPUT_DIR/summary_shard_*.json"
echo ""
echo "Next steps:"
echo "  1. python scripts/merge_summaries.py --dir $OUTPUT_DIR --method ablation_attention_only"
echo "  2. python analyze_results.py --baseline results/baseline --ab_gcg $OUTPUT_DIR"
