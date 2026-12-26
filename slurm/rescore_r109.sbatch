#!/usr/bin/env bash
#SBATCH --job-name=wf-rescore-r109
#SBATCH --partition=pi_sautet
# Alternative partitions: --partition=pi_shared or --partition=pi_shared24
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=06:00:00
#SBATCH --array=0-23%4
#SBATCH --output=logs/rescore_r109_%A_%a.out
#SBATCH --error=logs/rescore_r109_%A_%a.err

# Issue #128: Re-score the argon results table under the #109 system-aware overlap rule.
# Optional env vars:
#   CKPT_MAP=configs/rescore_r109_ckpts.yaml
#   DATA_DIR_OVERRIDE=/path/to/argon_eval_50ps

source "${SLURM_SUBMIT_DIR:-$(pwd)}/slurm/common.sh"
mkdir -p logs

EXTRA_ARGS=(--device cuda --skip_existing)
if [ -n "${CKPT_MAP:-}" ]; then
  EXTRA_ARGS+=(--ckpt_map "$CKPT_MAP")
fi
if [ -n "${DATA_DIR_OVERRIDE:-}" ]; then
  EXTRA_ARGS+=(--data_dir_override "$DATA_DIR_OVERRIDE")
fi

MANIFEST_CMD_FILE="logs/rescore_r109_cmds_${SLURM_ARRAY_JOB_ID:-local}.txt"
if [ "${SLURM_ARRAY_TASK_ID:-0}" -eq 0 ] || [ ! -s "$MANIFEST_CMD_FILE" ]; then
  python scripts/rescore_r109.py --print "${EXTRA_ARGS[@]}" > "$MANIFEST_CMD_FILE.tmp"
  mv -f "$MANIFEST_CMD_FILE.tmp" "$MANIFEST_CMD_FILE"
fi
# Brief wait in case task 0 is still writing the manifest
for _ in 1 2 3 4 5; do
  [ -s "$MANIFEST_CMD_FILE" ] && break
  sleep 2
done

LINE_NUM=$(( ${SLURM_ARRAY_TASK_ID:-0} + 1 ))
CMD="$(sed -n "${LINE_NUM}p" "$MANIFEST_CMD_FILE")"
if [ -z "$CMD" ]; then
  echo "No command for array task ${SLURM_ARRAY_TASK_ID:-0} (manifest has $(wc -l < "$MANIFEST_CMD_FILE") rows); exiting cleanly."
  exit 0
fi

PROF_DIR="logs/profile_rescore_r109_task_${SLURM_ARRAY_TASK_ID:-0}"
wf_start_gpu_monitor "$PROF_DIR"
echo "Running: $CMD"
eval "$CMD"
wf_stop_gpu_monitor

# After all array tasks finish, regenerate RESULTS.md and B_S3a_seeds.md:
#   python scripts/make_results.py
#   python scripts/summarize_seeds.py
