#!/usr/bin/env bash
#SBATCH --job-name=wf-genfunc-k1
#SBATCH --partition=pi_sautet
# Alternative partitions: --partition=pi_shared or --partition=pi_shared24
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --array=0-1
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH --output=logs/train_genfunc_%A_%a.out
#SBATCH --error=logs/train_genfunc_%A_%a.err

# Issue #131: Train and evaluate B_genfunc (task 0) and B_S3a_k1 (task 1) on identical
# 15 starting windows (--starts 15 --seeds 1), plus trained symplecticity check for B_genfunc.

source "${SLURM_SUBMIT_DIR:-$(pwd)}/slurm/common.sh"
mkdir -p logs

CONFIGS=(
  configs/argon/B_genfunc.yaml
  configs/argon/B_S3a_k1.yaml
)
CFG="${CONFIGS[${SLURM_ARRAY_TASK_ID:-0}]}"
OUT_DIR="$(python -c "import yaml; print(yaml.safe_load(open('$CFG'))['out_dir'])")"
mkdir -p "$OUT_DIR"

if [ ! -f "$OUT_DIR/profile/summary.json" ]; then
  wf_profile_config "$CFG" "$OUT_DIR/profile" --train-steps 50 --train-warmup 5
fi

wf_start_gpu_monitor "$OUT_DIR/profile"
python -m equitraj train --config "$CFG" --device cuda

python scripts/evaluate.py \
  --run "$OUT_DIR" \
  --ckpt best.pt \
  --steps 10000 \
  --starts 15 \
  --seeds 1 \
  --sampling_steps 10 \
  --device cuda \
  --out "$OUT_DIR/eval_r109"
wf_stop_gpu_monitor

if [ "${SLURM_ARRAY_TASK_ID:-0}" -eq 0 ]; then
  python scripts/genfunc_symplecticity.py \
    --ckpt "$OUT_DIR/best.pt" \
    --fcc_m 3 \
    --n_iter 3 8 \
    --threads "${SLURM_CPUS_PER_TASK:-4}" \
    --out "$OUT_DIR/symplecticity.json"
fi
