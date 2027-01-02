#!/usr/bin/env bash
#SBATCH --job-name=wf-h100v1-trajcast
#SBATCH --partition=pi_sautet
# Alternative partitions: --partition=pi_shared or --partition=pi_shared24
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --array=0-3
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH --output=logs/h100v1_vs_trajcast_%A_%a.out
#SBATCH --error=logs/h100v1_vs_trajcast_%A_%a.err

# Issue #135: Multi-seed h100_v1 (seeds 1-3) and matched-recipe TrajCast baseline,
# evaluated at 15 x 10000 rollouts both prior-on and prior-off (--no_prior).
#   task 0: h100_v1 (seed 1, existing ckpt) prior-on & prior-off 15x10000 eval
#   task 1: train & eval h100_v1_seed2 (prior-on & prior-off)
#   task 2: train & eval h100_v1_seed3 (prior-on & prior-off)
#   task 3: train & eval trajcast_h100_matched (15 starts x 1 seed, prior-on & prior-off)

source "${SLURM_SUBMIT_DIR:-$(pwd)}/slurm/common.sh"
mkdir -p logs

case "${SLURM_ARRAY_TASK_ID:-0}" in
  0)
    RUN_DIR="results/argon/h100_v1"
    wf_start_gpu_monitor "$RUN_DIR/profile_i135"
    python scripts/evaluate.py --run "$RUN_DIR" --ckpt best_stable.pt \
      --steps 10000 --starts 3 --seeds 5 --sampling_steps 10 --device cuda \
      --out "$RUN_DIR/eval_r109_prior_on"
    python scripts/evaluate.py --run "$RUN_DIR" --ckpt best_stable.pt \
      --steps 10000 --starts 3 --seeds 5 --sampling_steps 10 --device cuda \
      --no_prior --out "$RUN_DIR/eval_r109_prior_off"
    ;;
  1|2)
    SEED=$(( SLURM_ARRAY_TASK_ID + 1 ))
    CFG="configs/argon/h100_v1_seed${SEED}.yaml"
    RUN_DIR="results/argon/h100_v1_seed${SEED}"
    wf_start_gpu_monitor "$RUN_DIR/profile"
    python -m equitraj train --config "$CFG" --device cuda
    python scripts/evaluate.py --run "$RUN_DIR" --ckpt best_stable.pt \
      --steps 10000 --starts 3 --seeds 5 --sampling_steps 10 --device cuda \
      --out "$RUN_DIR/eval_r109"
    python scripts/evaluate.py --run "$RUN_DIR" --ckpt best_stable.pt \
      --steps 10000 --starts 3 --seeds 5 --sampling_steps 10 --device cuda \
      --no_prior --out "$RUN_DIR/eval_r109_prior_off"
    ;;
  3)
    CFG="configs/argon/trajcast_h100_matched.yaml"
    RUN_DIR="results/argon/trajcast_h100_matched"
    wf_start_gpu_monitor "$RUN_DIR/profile"
    python -m equitraj train --config "$CFG" --device cuda
    python scripts/evaluate.py --run "$RUN_DIR" --ckpt best_stable.pt \
      --steps 10000 --starts 15 --seeds 1 --sampling_steps 1 --device cuda \
      --out "$RUN_DIR/eval_r109"
    python scripts/evaluate.py --run "$RUN_DIR" --ckpt best_stable.pt \
      --steps 10000 --starts 15 --seeds 1 --sampling_steps 1 --device cuda \
      --no_prior --out "$RUN_DIR/eval_r109_prior_off"
    ;;
  *)
    echo "Unexpected SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID}" >&2
    exit 1
    ;;
esac
wf_stop_gpu_monitor
