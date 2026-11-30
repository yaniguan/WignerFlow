# Argon full-data run (argon_full_oct29): diagnosis and stable fine-tune

> **Attention mode.** The training snapshots in this run (including `B_S3a_smooth_seed1/snapshots/*` and the
> stable fine-tune snapshots) were trained with v1 attention. Snapshots saved before 2026-11-18 do not store an
> `attention_version` field, so pass `--attention-version v1` to `scripts/evaluate.py`,
> `scripts/select_checkpoint.py` and `scripts/rank_snapshots.py` when you load them. The exported
> `argon_flow_v1_stable_ft_release.pt` already stores `attention_version="v1"`.

## What the A100 run measured (Drive `WignerFlow_runs/argon_full_oct29/train/log.jsonl`, `training.log`)

Config `B_S3a_seed1` (batch 8, LR 3e-4 cosine over 40k, grad clip 1.0, truncated unroll 1 → 2 at 10k → 4 at 20k,
loss on the last unroll step only, no prior). Validation: 4 starts × 1000 steps on the val trajectory, T_ref = 95 K.

| step | m | crash frac | steps before crash | val RDF L1 | val T_end (K) |
|---:|---:|---:|---:|---:|---:|
| 2000 | 1 | 0 | 1000 | 2.520 | 0.28 |
| 4000 | 1 | 0 | 1000 | 2.399 | 0.25 |
| 6000 | 1 | 1.0 | 865 | — | — |
| 8000 | 1 | 0 | 1000 | 0.276 | 123.4 |
| 10000 | 1→2 | 0.25 | 1000 | 0.542 | 236.8 |
| 12000 | 2 | 0 | 1000 | 1.716 | 0.96 |
| 14000 | 2 | 1.0 | 317.5 | — | — |
| 16000 | 2 | 0 | 1000 | 0.283 | 134.1 |
| 18000 | 2 | 0 | 1000 | 0.707 | 34.0 |
| 20000 | 2 | 0 | 1000 | 0.433 | 54.6 |
| 22000 | 4 | 1.0 | 272.5 | — | — |

> **Audit note (`t_min` low-temperature crash check):** The historical `crash frac` column above was logged before `StabilityMonitor` had a low-temperature floor (`t_min`). Under the current symmetric default `t_min = T_ref / 3` (`31.7 K` at `T_ref = 95 K`), the validation rollouts at steps **2000** (`0.28 K`), **4000** (`0.25 K`), and **12000** (`0.96 K`) are flagged as `"frozen"` crashes rather than counted as stable.

Train loss: ~0.10–0.13 at m=2; at the first logged m=4 window (step 20050) 11.8 (18.8 after the resume), up to 26.0,
settling at 0.4–0.8 (3–6× the m=2 level). The session ended at step ~22400. No final evaluation was run.

## Diagnosis

1. **Curriculum jump.** m goes 2 → 4 in one step at full LR (1.55e-4). In truncated mode the loss is taken only on the
   last step, whose context is three model predictions made with 2 flow steps each. The Δx target is relative to the
   drifted context, so its normalised size, and the loss, jump by ~100×. Clipping at 1.0 bounds the step size but
   every update is then a full-norm step along the gradient of those outlier windows. Single-step accuracy degrades
   and validation crashes 2000 steps later (272 steps before crash).
2. **Intrinsic instability even at m ≤ 2.** Crashes at steps 6000 and 14000, and T_end swinging between 0.3 K
   (frozen) and 237 K, show the model is not stable from step to step. Short 4-start validation is noisy, so the
   checkpoint choice matters.
3. **Selection.** This run used the legacy `best.pt` (100·crash + RDF) on 4 × 1000-step rollouts. That picks a
   short-horizon winner (best.pt = step 8000, RDF 0.276, T_end 123 K vs 95 K).

## Fix (`configs/argon/B_S3a_stable_ft.yaml`, `colab/argon_stable_ft.ipynb`)

- Fine-tune from the most stable m ≤ 2 snapshot (`scripts/rank_snapshots.py`: 8 starts × 2000 steps, with the
  repulsion prior on, ranked by `selection_score`). `train.init_from` loads the weights non-strictly, only for the
  prior buffer. The initial weights are evaluated at step 0, so `best_stable.pt` is never worse than the start.
- Gradual unroll curriculum 2 → 3 (3k) → 4 (8k) with `rewarmup_steps: 1000`: LR 0.1× → 1× after each switch.
- `unroll_loss_weights: [1,1,1,1]`: the loss is on every unroll step, not only the last, so the m=4 loss stays on
  the scale of the m=2 loss.
- `loss_spike_factor: 5`: updates with a non-finite loss, or a loss above 5× the running median at the current
  m, are skipped and counted (`skipped_updates` in the log). Non-finite gradient norms are skipped too.
  `ckpt.pt` stores the guard history, the current unroll length, and the skip count, and resume restores
  them. An older checkpoint has no guard state, so the count starts again for that session.
- LR 1e-4 (warmup 300, cosine over 16k), grad clip 0.5.
- Memory at m=4: with batch 8 (full batch, no micro-batching) one training step peaked at 50.2 GB (profiling, A100-80GB) and ran out of
  memory on an A100-40GB. From `micro_batch_min_m: 4` on, each batch is run as micro-batches of
  `micro_batch_size: 4` windows with gradient accumulation. The gradient and the loss are the same as for
  the full batch (test_micro_batch_gradient_equals_full_batch); only the memory peak goes down. Both keys
  are also the defaults in `equitraj/train.py`, so older runtime configs get them too.
- Stability options (docs/STABILITY.md): repulsion prior (0.95 r_min, 2 iterations), noise annealing
  0.02 → 0.005, overlap penalty 0.1.
- Selection: `best_stable.pt` (`selection_score`: crash fraction, frozen-rollout indicator `val_crash_frozen > 0`,
  then steps survived, then RDF + |T−T_ref|/T_ref, with `t_min = T_ref / 3` active by default) on 8 × 2000-step
  selection rollouts.
- Final evaluation: `scripts/eval_multiseed.py` on v0 and `best_stable.pt`, test trajectory, 8 starts × 3 seeds ×
  1000 steps. Then `scripts/compare_v0.py` writes `v0_vs_v1.json` with a pass/fail on all four metrics
  (temperature_rel_err, rdf_l1, vacf_zero_rel_err, D_rel_err; lower is better) and on crash fraction.

## Resume vs new fine-tune (`colab/argon_stable_ft.ipynb`)

- **Resume an existing fine-tune:** keep `FT_NAME` unchanged (default `'train_stable_ft'`) and leave `INIT_SNAPSHOT = 'auto'`. When `<FT_NAME>/B_S3a_stable_ft_runtime.yaml` already exists, the notebook keeps its saved `init_from` path and continues from `<FT_NAME>/ckpt.pt`.
- **Start a new fine-tune from another snapshot:** change `FT_NAME` to a new folder name (for example `'train_stable_ft_s16k'`) and set `INIT_SNAPSHOT` to the file name in `train/snapshots/` (for example `'step016000.pt'`). If `FT_NAME` already has a runtime config with a different `init_from`, the notebook prints a warning that `INIT_SNAPSHOT` was ignored.
- **Two meanings of "step 8000":** `train/snapshots/step008000.pt` is step 8000 of the original `argon_full_oct29/train` run (used as `init_from`), whereas step 8000 inside `<FT_NAME>` is where the fine-tune curriculum switches from `m = 3` to `m = 4`.

## Measured Hoffman2 GPU evaluation (`results/argon/B_S3a_stable_ft/`)

Validation selection (`split="val"`) and held-out test reporting (`split="test"`, run once on the selected `best_stable.pt`) are kept strictly separate.

### 1. Snapshot ranking & validation selection (`val` split only)

`scripts/rank_snapshots.py` (`8 starts × 2000 steps`, `t_min = T_ref / 3 = 31.64 K`, repulsion prior `0.95 r_min`) ranked the pre-`m=4` candidate snapshots on Hoffman2 `NVIDIA L40S` ([`results/argon/B_S3a_stable_ft/init_rank.json`](../results/argon/B_S3a_stable_ft/init_rank.json)):

| Candidate snapshot | Source step | Val crash frac | Steps survived | Val `T_end` (K) | Val `|T - T_ref|/T_ref` | Val RDF L1 | `stability_score` |
|---|---:|---:|---:|---:|---:|---:|---|
| `B_S3a_smooth_seed1/snapshots/step018000.pt` (**chosen**) | 18000 | **0.00** | **2000.0** | 110.69 | 0.140 | **0.136** | `[0.0, 0.0, -2000.0, 0.276]` |
| `B_S3a_smooth_seed1/snapshots/step014000.pt` | 14000 | 0.00 | 2000.0 | 64.80 | 0.306 | 0.324 | `[0.0, 0.0, -2000.0, 0.630]` |
| `B_S3a_seed1/snapshots/best_step10000.pt` | 10000 | 1.00 (`8/8` frozen) | 328.8 | — | — | — | `[1.0, 1.0, -328.75, 11.0]` |

Fine-tuning with `configs/argon/B_S3a_stable_ft.yaml` (`attention_version="v1"`, `init_from = B_S3a_smooth_seed1/snapshots/step018000.pt`, SHA-256 `35661f9a7752bf04eb930b8e39347f47273fa07443314dfdcedaf9961eac5e09`) ran through step `7350` (`m = 2 -> 3` with `0` skipped updates; [`results/argon/B_S3a_stable_ft/log.jsonl`](../results/argon/B_S3a_stable_ft/log.jsonl)):

| FT step | `m` | `sel_val` crash frac (`8 × 2000`) | `sel_val` steps | `val` `T_end` (K) | `val` RDF L1 | `selection_score` |
|---:|---:|---:|---:|---:|---:|---|
| **0** (`best_stable.pt`) | 2 | **0.00** | **2000.0** | **112.90** | **0.141** | **`[0.0, 0.0, -2000.0, 0.408]`** |
| 2000 | 2 | 0.00 | 2000.0 | 228.33 | 0.651 | `[0.0, 0.0, -2000.0, 2.182]` |
| 4000 | 3 | 1.00 (`8/8` frozen) | 1060.0 | 33.67 | 0.539 | `[1.0, 1.0, -1060.0, 11.0]` |
| 6000 | 3 | 0.00 | 2000.0 | 135.94 | 0.211 | `[0.0, 0.0, -2000.0, 0.886]` |

Step-0 evaluation preserved the best validation snapshot (`best_stable_step = 0`, `best_stable.pt` SHA-256 `096fbda2ed63302093e6cfb8397bbfb016bd066c5fdbef1f5f1c88fcbd3f6989`, exported with `attention_version="v1"` as `argon_flow_v1_stable_ft_release.pt`, `7.9 MB`, SHA-256 `7a27302d92ea8dfa189504fed02bda218947ecea3170c1b0bbb8b153cc88d6d7`; [`results/argon/B_S3a_stable_ft/provenance.json`](../results/argon/B_S3a_stable_ft/provenance.json)).

### 2. Full `15 × 10⁴` held-out test rollout (`test` split)

Evaluated once on `test` (`3 starts × 5 seeds × 10,000 steps = 15 × 10⁴ steps = 0.5 ns/rollout`, `T_gt = 94.91 K`, [`results/argon/B_S3a_stable_ft/eval/metrics.json`](../results/argon/B_S3a_stable_ft/eval/metrics.json)) alongside the released `v0` checkpoint ([`results/argon/B_S3a_seed1/eval_step10000_gpu_energy/metrics.json`](../results/argon/B_S3a_seed1/eval_step10000_gpu_energy/metrics.json)):

| Checkpoint (`15 × 10⁴` test) | Attention | Survived | `T` (2nd half, K) | RDF peak pos err (Å) | RDF peak height err | VACF 1st zero err | `D` err | `H = U_ref + K` drift (kJ/mol/ns/dof) | `all_pass` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `argon_flow_v0.pt` (`B_S3a_seed1` s10k) | `v0` | **15 / 15** | 89.36 (−5.8%) | 0.027 | 0.6% | 0.5% | 9.9% | −0.0298 | False (`T`) |
| `best_stable.pt` (`B_S3a_stable_ft`) | `v1` | **15 / 15** | 110.48 (+16.4%) | 0.005 | 4.5% | 1.9% | 22.3% | +0.0909 | False (`T`, `D`) |

### 3. Paired `8 starts × 3 seeds × 1000 steps` `v0` vs `v1` comparison

Per [`results/argon/B_S3a_stable_ft/eval_multiseed/v0_vs_v1.json`](../results/argon/B_S3a_stable_ft/eval_multiseed/v0_vs_v1.json) and [`metrics.md`](../results/argon/B_S3a_stable_ft/eval_multiseed/metrics.md):

| Metric | `argon_flow_v0.pt` (95% CI) | `best_stable.pt` `v1` (95% CI) | `v1` better / non-inferior |
|---|---:|---:|---|
| `crash_fraction` | **0.000** `[0.000, 0.000]` | **0.000** `[0.000, 0.000]` | True (`24 / 24` survived) |
| `temperature_rel_err` | **0.0382** `[0.0355, 0.0407]` | 0.0985 `[0.0945, 0.1028]` | False |
| `rdf_l1` (Å) | **0.0781** `[0.0767, 0.0800]` | 0.1353 `[0.1288, 0.1418]` | False |
| `vacf_zero_rel_err` | **0.0100** `[0.0069, 0.0132]` | 0.0127 `[0.0086, 0.0170]` | False |
| `D_rel_err` | **0.0890** `[0.0657, 0.1103]` | 0.0918 `[0.0701, 0.1128]` | False |

Takeaway: ranking pre-`m=4` `v1` snapshots with the repulsion prior completely eliminates the `argon_full_oct29` crash failure (`15/15` surviving `10⁴` test steps, matching `v0` on VACF and short-time diffusion within overlapping CIs), but `best_stable.pt` equilibrates `+16.4%` warm (`110.5 K`), so `argon_flow_v0.pt` remains the primary argon release checkpoint.
