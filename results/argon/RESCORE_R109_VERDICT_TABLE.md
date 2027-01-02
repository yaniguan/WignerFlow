# B1 WignerFlow #128: old vs #109 re-scored verdicts

| row | device | data | rc | old verdict | new verdict | old not crashed | new not crashed | old threshold A | new threshold A | T_gt old | T_gt new |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A_S3a_direct/eval | cuda | (run config data_dir) | 0 | fail | not applicable (short run) | 3/3 | 0/3 (3 frozen; pre-#101 had no frozen check) | - | 2.353 | 94.906 | 94.906 |
| A_S3a_seed1/eval | cuda | (run config data_dir) | 0 | fail | not applicable (short run) | 3/3 | 3/3 | - | 2.353 | 94.906 | 94.906 |
| A_S3a_seed2/eval | cuda | (run config data_dir) | 0 | fail | not applicable (short run) | 3/3 | 3/3 | - | 2.353 | 94.906 | 94.906 |
| B_S3a_direct/eval | cuda | (run config data_dir) | 0 | fail | fail | 15/15 | 15/15 | - | 2.353 | 94.906 | 94.906 |
| B_S3a_h400/eval | cuda | (run config data_dir) | 0 | fail | fail | 15/15 | 15/15 | - | 2.353 | 94.906 | 94.906 |
| B_S3a_seed1/eval | cuda | (run config data_dir) | 0 | fail | fail | 15/15 | 15/15 | - | 2.353 | 94.906 | 94.906 |
| B_S3a_seed1/eval_csvr500 | cuda | (run config data_dir) | 0 | pass | not applicable (thermostat) | 15/15 | 15/15 | - | 2.353 | 94.906 | 94.906 |
| B_S3a_seed1/eval_step10000 | cuda | (run config data_dir) | 0 | fail | fail | 15/15 | 15/15 | - | 2.353 | 94.906 | 94.906 |
| B_S3a_seed1/eval_step10000_cpu_3x1000 | cpu | data/argon_eval_50ps | 0 | pass | not applicable (short run) | 3/3 | 3/3 | - | 2.367 | 94.011 | 94.224 |
| B_S3a_seed1/eval_step10000_csvr500 | cuda | (run config data_dir) | 0 | pass | not applicable (thermostat) | 15/15 | 15/15 | - | 2.353 | 94.906 | 94.906 |
| B_S3a_seed1/eval_step10000_gpu_energy | cuda | data/argon | missing | fail | - | 15/15 | - | - | - | 94.906 | - |
| B_S3a_seed2/eval | cuda | (run config data_dir) | missing | None | - | 0/15 | - | - | - | 94.906 | - |
| B_S3a_seed3/eval | cuda | (run config data_dir) | 0 | pass | pass | 15/15 | 15/15 | - | 2.353 | 94.906 | 94.906 |
| B_S3a_seed4/eval | cuda | (run config data_dir) | 0 | pass | pass | 15/15 | 15/15 | - | 2.353 | 94.906 | 94.906 |
| B_S3a_seed5/eval | cuda | (run config data_dir) | missing | fail | - | 15/15 | - | - | - | 94.906 | - |
| B_S3a_stable_ft/eval | cuda | data/argon | missing | fail | - | 15/15 | - | - | - | 94.906 | - |
| cpu_reduced/v0 | cpu | data/argon_cpu_reduced (different dataset: 60 ps vs original 20 ps; not like-for-like) | 0 | pass | not applicable (short run) | 1/1 | 1/1 | - | 2.365 | 96.887 | 92.354 |
| cpu_reduced/v1 | cpu | data/argon_cpu_reduced (different dataset: 60 ps vs original 20 ps; not like-for-like) | 0 | fail | not applicable (short run) | 1/1 | 1/1 | - | 2.365 | 96.887 | 92.354 |
| distill_10to4_teacher/eval | cuda | data/argon | 0 | fail | fail | 15/15 | 15/15 | - | 2.353 | 94.906 | 94.906 |
| distill_1step/eval | cuda | data/argon | missing | fail | - | 15/15 | - | - | - | 94.906 | - |
| distill_2step/eval | cuda | data/argon | missing | fail | - | 15/15 | - | - | - | 94.906 | - |
| distill_4step_teacher/eval | cuda | data/argon | missing | fail | - | 15/15 | - | - | - | 94.906 | - |
| h100_v1/eval | cuda | (run config data_dir) | 0 | pass | pass | 15/15 | 15/15 | - | 2.353 | 94.906 | 94.906 |
| trajcast_h100/eval | cuda | (run config data_dir) | 0 | fail | not applicable (short run) | 3/3 | 3/3 | - | 2.353 | 94.906 | 94.906 |
