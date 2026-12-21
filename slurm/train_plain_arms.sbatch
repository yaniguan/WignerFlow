#!/usr/bin/env bash
#SBATCH --job-name=wf-plain-arms
#SBATCH --partition=pi_sautet
# Alternative partitions: --partition=pi_shared or --partition=pi_shared24
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --array=0-9
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH --output=logs/train_plain_%A_%a.out
#SBATCH --error=logs/train_plain_%A_%a.err

# Issue #130: Train B_plain_seed{1..5} and B_plain_aug_seed{1..5} with GPU profiling.

source "${SLURM_SUBMIT_DIR:-$(pwd)}/slurm/common.sh"
mkdir -p logs

CONFIGS=(
  configs/argon/B_plain_seed1.yaml
  configs/argon/B_plain_seed2.yaml
  configs/argon/B_plain_seed3.yaml
  configs/argon/B_plain_seed4.yaml
  configs/argon/B_plain_seed5.yaml
  configs/argon/B_plain_aug_seed1.yaml
  configs/argon/B_plain_aug_seed2.yaml
  configs/argon/B_plain_aug_seed3.yaml
  configs/argon/B_plain_aug_seed4.yaml
  configs/argon/B_plain_aug_seed5.yaml
)

CFG="${CONFIGS[${SLURM_ARRAY_TASK_ID:-0}]}"
OUT_DIR="$(python -c "import yaml; print(yaml.safe_load(open('$CFG'))['out_dir'])")"
mkdir -p "$OUT_DIR"

# Profile throughput, step-time breakdown, GPU memory/util, and torch.profiler trace
if [ ! -f "$OUT_DIR/profile/summary.json" ]; then
  wf_profile_config "$CFG" "$OUT_DIR/profile" --train-steps 50 --train-warmup 5
fi

wf_start_gpu_monitor "$OUT_DIR/profile"
python -m equitraj train --config "$CFG" --device cuda
wf_stop_gpu_monitor
