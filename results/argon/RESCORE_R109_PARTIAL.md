# Argon rescoring under the system-aware overlap rule (#128): partial results

**Partial: 9 of 24 rows are done.** The remaining 15 rows are still being evaluated, so this document does not update `RESULTS.md` or `README.md`. The new metrics are written next to the old ones as `*_r109`, as proposed in #128.

The new rule is `0.75 x data contact distance`. The stored threshold `stability.min_dist_A` is 2.353 A for the `data/argon` rows, 2.367 A for the 3 x 1000 CPU audit and 2.365 A for the cpu_reduced rows, instead of the fixed 0.5 A.

Code commit of the evaluation host: `7ef3d9a`. GPU rows ran on one NVIDIA RTX A6000.

## Old vs new

"Stored verdict" is the `v0_verdict` written in `metrics.json`. Old files of short runs store a pass/fail verdict even though the table shows them as `n/a (short run)`; the new files store `not applicable (short run)` directly. Temperature is the relative error.

| row | rollouts | crashed old -> new | closest pair, new (min over rollouts), A | temperature rel. err. old -> new | stored verdict old -> new |
|---|---|---|---|---|---|
| A_S3a_direct/eval | 3 | 0 -> 3 (frozen) | 3.063 | 0.6084 -> not computed | fail -> n/a (short run) |
| A_S3a_seed1/eval | 3 | 0 -> 0 | 3.078 | 0.3906 -> 0.3857 | fail -> n/a (short run) |
| A_S3a_seed2/eval | 3 | 0 -> 0 | 3.087 | 0.4639 -> 0.4595 | fail -> n/a (short run) |
| B_S3a_direct/eval | 15 | 0 -> 0 | 2.833 | 0.7255 -> 0.7252 | fail -> fail |
| B_S3a_seed3/eval | 15 | 0 -> 0 | 2.970 | 0.0285 -> 0.0301 | pass -> pass |
| h100_v1/eval | 15 | 0 -> 0 | 2.946 | 0.0103 -> 0.0140 | pass -> pass |
| B_S3a_seed1/eval_step10000_cpu_3x1000 | 3 | 0 -> 0 | 3.085 | 0.0288 -> 0.0384 | pass -> n/a (short run) |
| cpu_reduced/v0 | 1 | 0 -> 0 | 3.152 | 0.0037 -> 0.0187 | pass -> n/a (short run) |
| cpu_reduced/v1 | 1 | 0 -> 0 | 3.134 | 0.1068 -> 0.1133 | fail -> n/a (short run) |

What changed so far:

- Of the two headline `pass` rows that are done, `h100_v1` and `B_S3a_seed3` still pass under the new rule. Their closest pair over all 15 rollouts is 2.946 A and 2.970 A, above the 2.353 A threshold. No rollout in any completed row crashed from overlap. The third headline row, `B_S3a_seed4`, is not done.
- `B_S3a_direct` stays `fail`.
- `A_S3a_direct` changed: the old file has 0 crashed rollouts, the new file has 3, all with reason `frozen` (temperature below the frozen floor of 31.6 K), at steps 1640, 1530 and 1600. The closest pairs were 3.06-3.15 A, so this is not an overlap crash. The old file does not store crash reasons, so it cannot be told from the files whether the old run had the frozen check. The row has 3 rollouts and is `n/a (short run)` either way.
- Temperature errors moved slightly between runs (for example h100_v1 0.0103 -> 0.0140, B_S3a_seed3 0.0285 -> 0.0301) without changing any check.

## cpu_reduced data does not match the stored hashes

The cpu_reduced rows were evaluated on regenerated data in `data/argon_cpu_reduced`. Its `config.yaml` and `traj_000.h5` to `traj_003.h5` all differ in sha256 from the stored `data/argon` files, and the check reports `cpu_reduced data identical to stored hashes: False`. The old cpu_reduced metrics record `data_dir: data/argon`. The regenerated config is the reconstructed CPU-reduced dataset (n_traj 4, production_ps 60, seed0 20261029, test split [3]), which #136 already notes is not the original production config. The cpu_reduced numbers are therefore not a like-for-like rescoring: v0 temperature error 0.0037 -> 0.0187 and v1 0.1068 -> 0.1133. They should not be used to judge the overlap rule.

## The 3 x 1000 CPU audit

The new `B_S3a_seed1/eval_step10000_cpu_3x1000_r109/metrics.json` stores `min_dist_rule: "0.75 x data contact distance"` and `v0_verdict: "not applicable (short run)"`, which is the leftover listed in #128. It took 4653 s on CPU.

## Cost

| row | device | wall time |
|---|---|---|
| A_S3a_direct/eval | GPU | 112 s |
| A_S3a_seed1/eval | GPU | 628 s |
| A_S3a_seed2/eval | GPU | 689 s |
| B_S3a_direct/eval | GPU | 5896 s |
| h100_v1/eval | GPU | 5739 s |
| B_S3a_seed3/eval | GPU | 5726 s |
| B_S3a_seed1/eval_step10000_cpu_3x1000 | CPU | 4653 s |
| cpu_reduced/v0 | CPU | 159 s |
| cpu_reduced/v1 | CPU | 135 s |

A 15 x 10000 GPU row takes about 5730-5900 s, roughly 1.6 h. The 15 remaining rows include mostly 15-rollout GPU rows, so finishing them serially takes on the order of a day on one A6000.

Profiling: a short probe on `B_S3a_seed3/eval` measured 1.27 s per step, peak allocated 4331 MiB and peak reserved 4664 MiB, with GPU utilization near 100% during the probe window. Running two evaluations at once on the same GPU slowed the step from 1.87 s to a combined rate that was about 15% slower per evaluation, so rows run one at a time. Nsight Systems timelines are not included yet and will be added separately.
