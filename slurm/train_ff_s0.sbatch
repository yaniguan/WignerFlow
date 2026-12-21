#!/usr/bin/env bash
#SBATCH --job-name=wf-train-ff
#SBATCH --partition=pi_sautet
# Alternative partitions: --partition=pi_shared or --partition=pi_shared24
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --signal=B:USR1@600
#SBATCH --output=logs/train_ff_%j.out
#SBATCH --error=logs/train_ff_%j.err

# Issue #131: Train the EquiFF learned energy model (configs/argon/FF_S0.yaml)
# required by --energy_filter ff.

source "${SLURM_SUBMIT_DIR:-$(pwd)}/slurm/common.sh"
mkdir -p logs results/argon/FF_S0/profile

wf_start_gpu_monitor "results/argon/FF_S0/profile"
python scripts/train_ff.py --config configs/argon/FF_S0.yaml --device cuda
wf_stop_gpu_monitor
