#!/usr/bin/env bash
#SBATCH --job-name=wf-efilter-eval
#SBATCH --partition=pi_sautet
# Alternative partitions: --partition=pi_shared or --partition=pi_shared24
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --array=0-3
#SBATCH --output=logs/eval_efilter_%A_%a.out
#SBATCH --error=logs/eval_efilter_%A_%a.err

# Issue #131: Evaluate energy filter (lj on release + distill_1step + distill_2step; ff with FF_S0).
# Submit task 3 (or the full array) with --dependency=afterok:<train_ff_jobid>.

source "${SLURM_SUBMIT_DIR:-$(pwd)}/slurm/common.sh"
mkdir -p logs

DATA_DIR="${DATA_DIR:-data/argon}"
DISTILL_1STEP_CKPT="${DISTILL_1STEP_CKPT:-results/argon/distill_1step/argon_student_1step.pt}"
DISTILL_2STEP_CKPT="${DISTILL_2STEP_CKPT:-results/argon/distill_2step/argon_student_2step.pt}"

case "${SLURM_ARRAY_TASK_ID:-0}" in
  0)
    OUT_DIR="results/argon/B_S3a_seed1/eval_step10000_efilter_lj"
    wf_start_gpu_monitor "$OUT_DIR/profile"
    python scripts/evaluate.py \
      --run results/argon/B_S3a_seed1 \
      --ckpt checkpoints/argon_flow_v0.pt \
      --data_dir "$DATA_DIR" \
      --steps 10000 --starts 3 --seeds 5 --sampling_steps 10 \
      --energy_filter lj --device cuda --out "$OUT_DIR"
    ;;
  1)
    OUT_DIR="results/argon/distill_1step/eval_efilter_lj"
    wf_start_gpu_monitor "$OUT_DIR/profile"
    python scripts/evaluate.py \
      --run results/argon/distill_1step \
      --ckpt "$DISTILL_1STEP_CKPT" \
      --data_dir "$DATA_DIR" \
      --steps 10000 --starts 3 --seeds 5 --sampling_steps 1 \
      --energy_filter lj --device cuda --out "$OUT_DIR"
    ;;
  2)
    OUT_DIR="results/argon/distill_2step/eval_efilter_lj"
    wf_start_gpu_monitor "$OUT_DIR/profile"
    python scripts/evaluate.py \
      --run results/argon/distill_2step \
      --ckpt "$DISTILL_2STEP_CKPT" \
      --data_dir "$DATA_DIR" \
      --steps 10000 --starts 3 --seeds 5 --sampling_steps 2 \
      --energy_filter lj --device cuda --out "$OUT_DIR"
    ;;
  3)
    OUT_DIR="results/argon/B_S3a_seed1/eval_step10000_efilter_ff"
    wf_start_gpu_monitor "$OUT_DIR/profile"
    python scripts/evaluate.py \
      --run results/argon/B_S3a_seed1 \
      --ckpt checkpoints/argon_flow_v0.pt \
      --data_dir "$DATA_DIR" \
      --steps 10000 --starts 3 --seeds 5 --sampling_steps 10 \
      --energy_filter ff --energy_filter_run results/argon/FF_S0 \
      --device cuda --out "$OUT_DIR"
    ;;
  *)
    echo "Unexpected SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}" >&2
    exit 1
    ;;
esac
wf_stop_gpu_monitor
