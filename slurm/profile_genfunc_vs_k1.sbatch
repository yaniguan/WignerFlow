#!/usr/bin/env bash
#SBATCH --job-name=wf-prof-genfunc
#SBATCH --partition=pi_sautet
# Alternative partitions: --partition=pi_shared or --partition=pi_shared24
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/profile_genfunc_%A_%a.out
#SBATCH --error=logs/profile_genfunc_%A_%a.err

# Issue #131: Time 200 training steps of B_genfunc vs B_S3a_k1 at unroll m=1 and m=4
# with full throughput, step-time breakdown, GPU memory/util, and torch.profiler trace.

source "${SLURM_SUBMIT_DIR:-$(pwd)}/slurm/common.sh"
mkdir -p logs

CONFIGS=(
  configs/argon/B_genfunc.yaml
  configs/argon/B_genfunc.yaml
  configs/argon/B_S3a_k1.yaml
  configs/argon/B_S3a_k1.yaml
)
UNROLLS=(1 4 1 4)
NAMES=(B_genfunc_m1 B_genfunc_m4 B_S3a_k1_m1 B_S3a_k1_m4)

IDX="${SLURM_ARRAY_TASK_ID:-0}"
CFG="${CONFIGS[$IDX]}"
M="${UNROLLS[$IDX]}"
OUT_DIR="results/profiling/genfunc_vs_k1/${NAMES[$IDX]}"

wf_profile_config "$CFG" "$OUT_DIR" \
  --random \
  --m "$M" \
  --train-steps 200 \
  --train-warmup 10
