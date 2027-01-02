# Argon rescoring under the system-aware overlap rule (#128): partial results

**Partial: 17 of 24 rows are done.** The run stopped gracefully at 2026-12-30 04:14:57 PST, before the 18-hour cap, because no remaining row was expected to finish before the deadline (exit code 75). The 7 rows not run are listed below. This document does not update `RESULTS.md` or `README.md`. The new metrics are written next to the old ones as `*_r109`, as proposed in #128. The verdict table written by the run is `results/argon/RESCORE_R109_VERDICT_TABLE.md`.

The new rule is `0.75 x data contact distance`. The stored threshold `stability.min_dist_A` is 2.353 A for the `data/argon` rows, 2.367 A for the 3 x 1000 CPU audit and 2.365 A for the cpu_reduced rows, instead of the fixed 0.5 A.

Code commit of the evaluation host: `7ef3d9a`. GPU rows ran on one NVIDIA RTX A6000.

## Old vs new

"Stored verdict" is the `v0_verdict` written in `metrics.json`. Old files of short runs store a pass/fail verdict even though the table shows them as `n/a (short run)`; the new files store `not applicable (short run)` or `not applicable (thermostat)` directly. Temperature is the relative error. "Closest pair" is the minimum of `min_pair_distance_per_rollout` over all rollouts of the new file.

| row | rollouts | crashed old -> new | closest pair, new (min over rollouts), A | temperature rel. err. old -> new | stored verdict old -> new |
|---|---|---|---|---|---|
| A_S3a_direct/eval | 3 | 0 -> 3 (frozen) | 3.063 | 0.6084 -> not computed | fail -> n/a (short run) |
| A_S3a_seed1/eval | 3 | 0 -> 0 | 3.078 | 0.3906 -> 0.3857 | fail -> n/a (short run) |
| A_S3a_seed2/eval | 3 | 0 -> 0 | 3.087 | 0.4639 -> 0.4595 | fail -> n/a (short run) |
| B_S3a_direct/eval | 15 | 0 -> 0 | 2.833 | 0.7255 -> 0.7252 | fail -> fail |
| B_S3a_h400/eval | 15 | 0 -> 0 | 2.964 | 0.1320 -> 0.1341 | fail -> fail |
| B_S3a_seed1/eval | 15 | 0 -> 0 | 2.819 | 0.6959 -> 0.7123 | fail -> fail |
| B_S3a_seed1/eval_csvr500 | 15 | 0 -> 0 | 2.985 | 0.0020 -> 0.0034 | pass -> n/a (thermostat) |
| B_S3a_seed1/eval_step10000 | 15 | 0 -> 0 | 2.993 | 0.0599 -> 0.0587 | fail -> fail |
| B_S3a_seed1/eval_step10000_cpu_3x1000 | 3 | 0 -> 0 | 3.085 | 0.0288 -> 0.0384 | pass -> n/a (short run) |
| B_S3a_seed1/eval_step10000_csvr500 | 15 | 0 -> 0 | 2.964 | 0.0009 -> 0.0061 | pass -> n/a (thermostat) |
| B_S3a_seed3/eval | 15 | 0 -> 0 | 2.970 | 0.0285 -> 0.0301 | pass -> pass |
| B_S3a_seed4/eval | 15 | 0 -> 0 | 2.998 | 0.0241 -> 0.0243 | pass -> pass |
| cpu_reduced/v0 | 1 | 0 -> 0 | 3.152 | 0.0037 -> 0.0187 | pass -> n/a (short run) |
| cpu_reduced/v1 | 1 | 0 -> 0 | 3.134 | 0.1068 -> 0.1133 | fail -> n/a (short run) |
| distill_10to4_teacher/eval | 15 | 0 -> 0 | 2.990 | 0.1873 -> 0.1874 | fail -> fail |
| h100_v1/eval | 15 | 0 -> 0 | 2.946 | 0.0103 -> 0.0140 | pass -> pass |
| trajcast_h100/eval | 3 | 0 -> 0 | 3.069 | 0.1693 -> 0.1765 | fail -> n/a (short run) |

Rows not run (7):

| row | old crashed rollouts | old stored verdict |
|---|---|---|
| B_S3a_seed1/eval_step10000_gpu_energy | 0/15 | fail |
| B_S3a_seed2/eval | 15/15 (reason not stored) | none stored |
| B_S3a_seed5/eval | 0/15 | fail |
| B_S3a_stable_ft/eval | 0/15 | fail |
| distill_1step/eval | 0/15 | fail |
| distill_2step/eval | 0/15 | fail |
| distill_4step_teacher/eval | 0/15 | fail |

What changed:

- All three headline `pass` rows are done, and all still pass under the new rule: `h100_v1`, `B_S3a_seed3` and `B_S3a_seed4`. Their closest pairs over all 15 rollouts are 2.946 A, 2.970 A and 2.998 A, above the 2.353 A threshold.
- No completed row crashed from overlap (`crash_reasons.overlap` is 0 in every new file). The closest pair in any completed row is 2.819 A (`B_S3a_seed1/eval`).
- `B_S3a_direct`, `B_S3a_h400`, `B_S3a_seed1`, `B_S3a_seed1/eval_step10000` and `distill_10to4_teacher` stay `fail`.
- `A_S3a_direct` changed: the old file has 0 crashed rollouts, the new file has 3, all with reason `frozen` (temperature below the frozen floor of 31.6 K), at steps 1640, 1530 and 1600. The closest pairs were 3.06-3.15 A, so this is not an overlap crash. Git history confirms the cause (#140): the old `A_S3a_direct/eval/metrics.json` was generated at commit `4761fa5b` (2026-10-14), before the `t_min = T_gt / 3` frozen crash check was added in commit `7e04944` (#101–#104); `scripts/evaluate.py` at `4761fa5b` passed only `t_max = 3 * t_gt`. The row has 3 rollouts and is `n/a (short run)` either way.
- The two thermostat rows (`eval_csvr500`, `eval_step10000_csvr500`, tau 500 fs) stored `pass` in the old files and are `not applicable (thermostat)` in the new files.
- Temperature errors moved slightly between runs (for example h100_v1 0.0103 -> 0.0140, B_S3a_seed3 0.0285 -> 0.0301) without changing any check.

## Multi-seed summary

The new `B_S3a_seeds_r109` summary covers the 3 re-scored seeds `B_S3a_seed1`, `B_S3a_seed3` and `B_S3a_seed4`. The old summary covers 5 seeds. Seeds 2 (15 crashed rollouts in the old run) and 5 were not re-run, so the two summaries are not directly comparable.

| | old: 5 seeds | new: 3 seeds (1, 3, 4) |
|---|---|---|
| Seeds with no crashed rollout | 4/5 | 3/3 (95% CI 44%-100%) |
| Seeds meeting every v0 criterion | 2/5 | 2/3 (95% CI 21%-94%) |
| Crashed rollouts (pooled) | 15/75 | 0/45 |
| T error, mean +/- std | 22 +/- 32.1% | 25.6 +/- 39.6% |
| D error, mean +/- std | 21.1 +/- 26.4% | 23.7 +/- 34% |

## cpu_reduced data does not match the stored hashes

The cpu_reduced rows were evaluated on regenerated data in `data/argon_cpu_reduced`. Its `config.yaml` and `traj_000.h5` to `traj_003.h5` all differ in sha256 from the stored `data/argon` files, and the check reports `cpu_reduced data identical to stored hashes: False`. Root cause (#139): the original `cpu_reduced/{v0,v1}` metrics (2026-10-29, `a34a9d04`) used `configs/data/argon.yaml` when `production_ps` was `20.0` (4,000 frames per trajectory, 27,130,768 bytes, `out_dir: data/argon`, `T_gt = 96.887 K`; see `results/argon/cpu_reduced/environment_data.json`). Commit `b027c182` (2026-11-22) changed `configs/data/argon.yaml` to `production_ps: 60.0` (12,000 frames), and the rescoring run regenerated `data/argon_cpu_reduced` from that 60 ps config (`T_gt = 92.354 K`, `out_dir: data/argon_cpu_reduced`). The cpu_reduced numbers are therefore a different dataset (not a like-for-like rescoring: v0 temperature error 0.0037 -> 0.0187 and v1 0.1068 -> 0.1133) and are excluded from judging the #109 overlap rule.

## The 3 x 1000 CPU audit

The new `B_S3a_seed1/eval_step10000_cpu_3x1000_r109/metrics.json` stores `min_dist_rule: "0.75 x data contact distance"` and `v0_verdict: "not applicable (short run)"`, which is the leftover listed in #128. It took 4653 s on CPU. Its reference temperature is 94.011 K in the old file and 94.224 K in the new one.

## Cost

| row | device | wall time |
|---|---|---|
| A_S3a_direct/eval | GPU | 112 s |
| A_S3a_seed1/eval | GPU | 628 s |
| A_S3a_seed2/eval | GPU | 689 s |
| B_S3a_direct/eval | GPU | 5896 s |
| B_S3a_h400/eval | GPU | 5756 s |
| B_S3a_seed1/eval | GPU | 5806 s |
| B_S3a_seed1/eval_csvr500 | GPU | 5763 s |
| B_S3a_seed1/eval_step10000 | GPU | 5805 s |
| B_S3a_seed1/eval_step10000_cpu_3x1000 | CPU | 4653 s |
| B_S3a_seed1/eval_step10000_csvr500 | GPU | 5861 s |
| B_S3a_seed3/eval | GPU | 5726 s |
| B_S3a_seed4/eval | GPU | 5724 s |
| cpu_reduced/v0 | CPU | 159 s |
| cpu_reduced/v1 | CPU | 135 s |
| distill_10to4_teacher/eval | GPU | 3267 s |
| h100_v1/eval | GPU | 5739 s |
| trajcast_h100/eval | GPU | 394 s |

A 15 x 10000 GPU row takes about 5720-5900 s, roughly 1.6 h. The estimated time for the 7 rows not run is 32,150 s, about 8.9 h, on one A6000.

## Profiling

nvidia-smi over the production run (54,519 samples): mean GPU utilization 92.5%, median 97%, at least 90% in 93.2% of samples; peak memory 10,051 MiB.

A short probe on `B_S3a_seed3/eval` measured 1.267 s per step, peak allocated 4331 MiB and peak reserved 4664 MiB. During the probe the running evaluation slowed from 1.867 to 0.802 steps/s. The production 15 x 10000 rows took 5724-5896 s, about 0.56 s per rollout step on average.

### Nsight Systems

A separate short capture of `B_S3a_seed3` evaluation (5 rollout steps) was profiled with Nsight Systems 2026.6.1 (`--trace=cuda,nvtx,osrt`). It is not part of the measured run.

| | value |
|---|---|
| NVTX range | 6.782 s |
| rollout step 1 (warm-up) | 1.633 s |
| rollout steps 2-5 | 1.266-1.290 s each |
| GPU busy (kernels, memcpy, memset) | 2.718 s (40.1% of the GPU span) |
| kernels launched | 21,306, total 2.715 s |
| `cudaStreamSynchronize` | 2,607 calls, 1.106 s (66.6% of CUDA API time) |
| `cudaLaunchKernel` | 21,301 calls, 27.1% of CUDA API time |

GEMM kernels take 45.9% of kernel time (`ampere_sgemm_128x128_nt` alone 23.1%), and indexing, concatenation and gather kernels take 36.6%. The step time in the capture (about 1.27 s) is more than twice the production average (about 0.56 s); the files do not establish the cause. The timeline shows the GPU busy most of the time, with gaps that line up with stream synchronization on the main thread.

![B1 WignerFlow evaluation Nsight Systems timeline](img/b1_timeline.png)

The capture reports and the `.nsys-rep` file are stored with the run outputs.
