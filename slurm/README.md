# Hoffman2 Slurm GPU Runners

Ready-to-submit Slurm scripts for the GPU-backed evaluations and training runs tracked in issues #128, #130, and #131.

All scripts source `slurm/common.sh`, activate `/u/scratch/y/yaniguan/autolab_gpu/labrl_runs/venv_cu128` (override with `VENV_DIR`), and save GPU profiling outputs (throughput, step-time breakdown, GPU memory/utilization, and `torch.profiler` traces) alongside each run directory.

Default partition is `pi_sautet`. Override at submission time if needed:
```bash
sbatch --partition=pi_shared slurm/<script>.sbatch
sbatch --partition=pi_shared24 slurm/<script>.sbatch
```

## Issue #128: Re-score argon table under #109 overlap rule
```bash
# Optional: pass CKPT_MAP=configs/rescore_r109_ckpts.yaml for host-specific checkpoint paths
sbatch slurm/rescore_r109.sbatch

# Multi-GPU / multi-row-per-GPU direct runner with incremental partial table (issue #138):
python scripts/rescore_r109.py --skip_existing --device cuda \
  --gpus 0,1 --workers 2 --status_table results/argon/RESCORE_R109_VERDICT_TABLE.md --update_results

# After completion, regenerate RESULTS.md and seed summary:
python scripts/make_results.py
python scripts/summarize_seeds.py
```

## Issue #130: Symmetry study (plain vs rotation-augmented vs equivariant)
```bash
# 1. Train B_plain_seed{1..5} and B_plain_aug_seed{1..5}
J_PLAIN=$(sbatch --parsable slurm/train_plain_arms.sbatch)

# 2. Evaluate all 15 runs under #109 rule + GPU latency benchmark
sbatch --dependency=afterok:$J_PLAIN slurm/eval_symmetry_study.sbatch

# 3. Compare arms with same-device eager GPU latency
python scripts/plain_vs_equi.py compare \
  --equi 'results/argon/B_S3a_seed*/eval_r109/metrics.json' \
  --plain_aug 'results/argon/B_plain_aug_seed*/eval_r109/metrics.json' \
  --plain 'results/argon/B_plain_seed*/eval_r109/metrics.json' \
  --bench results/bench/plain_vs_equi_gpu.json \
  --out results/argon/plain_vs_equi/base.json
```

## Issue #131: Energy filter & generating-function head
```bash
# 1. Energy filter: train FF_S0, then run lj (3 checkpoints) + ff evaluations
J_FF=$(sbatch --parsable slurm/train_ff_s0.sbatch)
sbatch --dependency=afterok:$J_FF slurm/eval_energy_filter.sbatch

# 2. Generating-function head: 200-step GPU profiling vs B_S3a_k1 at m=1 and m=4
sbatch slurm/profile_genfunc_vs_k1.sbatch

# 3. Train & evaluate B_genfunc and B_S3a_k1 (15 identical starts) + trained symplecticity check
sbatch slurm/train_eval_genfunc_k1.sbatch
```

## Issue #135: Multi-seed h100_v1 (3 seeds) & matched-recipe TrajCast (15 rollouts, prior on/off)
```bash
sbatch slurm/eval_h100_v1_vs_trajcast.sbatch
```
