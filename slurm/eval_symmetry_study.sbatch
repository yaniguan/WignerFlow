#!/usr/bin/env bash
#SBATCH --job-name=wf-sym-eval
#SBATCH --partition=pi_sautet
# Alternative partitions: --partition=pi_shared or --partition=pi_shared24
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --array=0-14
#SBATCH --output=logs/eval_sym_%A_%a.out
#SBATCH --error=logs/eval_sym_%A_%a.err

# Issue #130: Evaluate all 15 symmetry-study runs under the #109 overlap rule,
# plus same-device GPU latency benchmark (task 0).

source "${SLURM_SUBMIT_DIR:-$(pwd)}/slurm/common.sh"
mkdir -p logs

RUNS=(
  results/argon/B_S3a_seed1
  results/argon/B_S3a_seed2
  results/argon/B_S3a_seed3
  results/argon/B_S3a_seed4
  results/argon/B_S3a_seed5
  results/argon/B_plain_seed1
  results/argon/B_plain_seed2
  results/argon/B_plain_seed3
  results/argon/B_plain_seed4
  results/argon/B_plain_seed5
  results/argon/B_plain_aug_seed1
  results/argon/B_plain_aug_seed2
  results/argon/B_plain_aug_seed3
  results/argon/B_plain_aug_seed4
  results/argon/B_plain_aug_seed5
)

RUN_DIR="${RUNS[${SLURM_ARRAY_TASK_ID:-0}]}"
OUT_DIR="$RUN_DIR/eval_r109"
mkdir -p "$OUT_DIR"

wf_start_gpu_monitor "$OUT_DIR/profile"
python scripts/evaluate.py \
  --run "$RUN_DIR" \
  --ckpt best.pt \
  --steps 10000 \
  --starts 3 \
  --seeds 5 \
  --sampling_steps 10 \
  --device cuda \
  --out "$OUT_DIR"

if [ "${SLURM_ARRAY_TASK_ID:-0}" -eq 0 ]; then
  python scripts/plain_vs_equi.py bench \
    --device cuda \
    --batch 15 \
    --warmup 5 \
    --reps 50 \
    --fast \
    --out results/bench/plain_vs_equi_gpu.json
fi
wf_stop_gpu_monitor

# After all 15 tasks complete, run the arm comparison:
#   python scripts/plain_vs_equi.py compare \
#     --equi 'results/argon/B_S3a_seed*/eval_r109/metrics.json' \
#     --plain_aug 'results/argon/B_plain_aug_seed*/eval_r109/metrics.json' \
#     --plain 'results/argon/B_plain_seed*/eval_r109/metrics.json' \
#     --bench results/bench/plain_vs_equi_gpu.json \
#     --out results/argon/plain_vs_equi/base.json
