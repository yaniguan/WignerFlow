#!/usr/bin/env bash
set -euo pipefail

# Hoffman2 Slurm common setup for WignerFlow GPU jobs.
# Override VENV_DIR, REPO_DIR, or PARTITION via environment or sbatch flags
# (available partitions: pi_sautet, pi_shared, pi_shared24).

REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
VENV_DIR="${VENV_DIR:-/u/scratch/y/yaniguan/autolab_gpu/labrl_runs/venv_cu128}"
DATA_ROOT="${DATA_ROOT:-$REPO_DIR}"

cd "$REPO_DIR"
if [ -f "$VENV_DIR/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "$VENV_DIR/bin/activate"
else
  echo "ERROR: venv not found at $VENV_DIR" >&2
  exit 1
fi

export PYTHONPATH="$REPO_DIR:${PYTHONPATH:-}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export PYTHONUNBUFFERED=1

echo "=== WignerFlow GPU Job Environment ==="
echo "Date:      $(date -Is)"
echo "Host:      $(hostname)"
echo "Job ID:    ${SLURM_JOB_ID:-local} (array task: ${SLURM_ARRAY_TASK_ID:-none})"
echo "Partition: ${SLURM_JOB_PARTITION:-none}"
echo "Repo:      $REPO_DIR ($(git rev-parse --short HEAD 2>/dev/null || echo unknown))"
echo "Venv:      $VENV_DIR"
python -c "import torch; print('PyTorch:', torch.__version__, 'CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu')"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader 2>/dev/null || true

WF_GPU_MON_PID=""

wf_start_gpu_monitor() {
  local out_dir="$1"
  mkdir -p "$out_dir"
  if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw       --format=csv -l 5 > "$out_dir/gpu_monitor.csv" 2>/dev/null &
    WF_GPU_MON_PID=$!
    trap wf_stop_gpu_monitor EXIT
  fi
}

wf_stop_gpu_monitor() {
  if [ -n "${WF_GPU_MON_PID:-}" ]; then
    kill "$WF_GPU_MON_PID" 2>/dev/null || true
    wait "$WF_GPU_MON_PID" 2>/dev/null || true
    WF_GPU_MON_PID=""
  fi
}

wf_profile_config() {
  local cfg="$1"
  local out_dir="$2"
  shift 2
  mkdir -p "$out_dir"
  echo "=== Profiling $cfg -> $out_dir ==="
  python scripts/profile_run.py \
    --config "$cfg" \
    --out "$out_dir" \
    --device cuda \
    --profile train \
    --profile-steps 3 \
    "$@"
}
