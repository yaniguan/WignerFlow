# WignerFlow lab-scale plan

Status: milestones M1–M4 executed and gated on Hoffman2 GPUs (Nov 2026); all evaluation artifacts committed under [`results/`](../results/).

## Role in the lab agent

The lab agent has three parts: YLM is the brain (reasons over protocols), ouroboros-ocsr is the eyes (turns pages and images into structures), and WignerFlow is the physics sense. WignerFlow is a fast generative surrogate for molecular dynamics. The goal: give the agent a cheap feel for how molecules move, and distill expensive simulation into a small model that can run next to the robot.

Analogy: a robot that only drills moves is an athlete who only drills dunks; WignerFlow is the physics class that lets it plan new moves.

## What exists today

Facts from this repo across LJ argon and vacuum alanine dipeptide (`ala2`).

| Item | Fact | Source |
|---|---|---|
| Model | E(3)-equivariant net (`v0` and cutoff-continuous `v1` attention), jumps 50 fs (argon) or 20 fs (`ala2`) per step, no integrator | [README.md](../README.md) |
| Release checkpoint | `argon_flow_v0.pt`: LJ argon, 256 atoms, flow head, 7.9 MB (`H = U_ref + K` drift `−0.0298 kJ/mol/ns/dof` over `15 × 10⁴` GPU test steps) | [checkpoints/README.md](../checkpoints/README.md), [results/argon/B_S3a_seed1/eval_step10000_gpu_energy/metrics.json](../results/argon/B_S3a_seed1/eval_step10000_gpu_energy/metrics.json) |
| Full-data `v1` stable fine-tune (`#50`) | `B_S3a_stable_ft` (`best_stable.pt`, `attention_version="v1"`): `15/15` survive `10⁴` test steps (`T = 110.5 K`, `+16.4%`, RDF/VACF pass, `all_pass = false`) | [docs/ARGON_STABLE_FT.md](ARGON_STABLE_FT.md), [results/argon/B_S3a_stable_ft/eval/metrics.json](../results/argon/B_S3a_stable_ft/eval/metrics.json) |
| Stability (`v0` seeds) | 4 of 5 seeds run 10⁴ steps without a crash; 2 of 5 meet every `v0` criterion | [docs/release_v0.md](release_v0.md), [results/argon/B_S3a_seeds.md](../results/argon/B_S3a_seeds.md) |
| Flow-step distillation (`#64`) | `10 -> 4 -> 2 -> 1` pure-endpoint distillation run on GPU: 2-step & 1-step students both survive `15/15` `10⁴` steps (`1`-step passes `5/6` `v0` gates on `val`, `T = 82.6 K` `−13.0%` on `test`, `all_pass = false`) | [results/argon/distill_2step/eval/metrics.json](../results/argon/distill_2step/eval/metrics.json), [results/argon/distill_1step/eval/metrics.json](../results/argon/distill_1step/eval/metrics.json) |
| Batched surrogate + SH/Wigner cache (`#67`) | `FastRollout` precomputed `sh_m0` + compact Wigner-D + sliding spatial cache: `2.08×` FP32 (`B=1`, `225.6 ns/day`) and `1.37×` BF16+FP32-equiv (`B=8`, `424.3 ns/day`, `9.82 rollouts/s`) on `NVIDIA L40S`, `16/16` batched `v0` gate pass | [docs/SPEED.md](SPEED.md), [results/bench/batched_surrogate_nvtx_gpu.json](../results/bench/batched_surrogate_nvtx_gpu.json) |
| First small-molecule flow model (`#65`) | `ala2/B_S3a_v1_bonds` (`v1` attention + covalent bond hops + 1-2/1-3 exclusions): `13/15` survive `10⁴` test steps (`0.2 ns` each, `0` bond ruptures, `T` `−3.5%`, bond MAE `0.0014 Å`, `h(r)` MAE `0.0605`, VDOS cos `0.832`, Ramachandran JS `0.0631`) | [RESULTS.md](../RESULTS.md), [results/ala2/B_S3a_v1_bonds/eval_mol/metrics.json](../results/ala2/B_S3a_v1_bonds/eval_mol/metrics.json) |
| Edge / 24 GB single-GPU package (`#66`) | 1-step student (`467 ms`/query `fp32`, `147 ms`/query batched `B=8`, `312 MiB` VRAM under `24.0 GiB` cap on `NVIDIA RTX PRO 6000 Blackwell`); `int8` edge export shrinks `7.90 -> 2.17 MB` (`3.64×`) and survives `15/15` `10⁴` test steps (`5/6` `v0` gates), whereas `bf16` autocast crashes at `~340` steps | [scripts/bench_edge_query.py](../scripts/bench_edge_query.py), [results/edge/argon_edge_24gb_benchmark.json](../results/edge/argon_edge_24gb_benchmark.json) |
| Speed vs classical MD | Still slower than OpenMM CPU on cheap LJ argon; payoff requires ab initio / expensive force fields | [README.md](../README.md), [docs/SPEED.md](SPEED.md) |
| MD17/MD22 coarse-step baseline | Coarse-step pair-potential baseline in `equitraj/mdbench.py` alongside the trained `ala2` network rollout | [docs/PURE_MD_MD17_BENCHMARK.md](PURE_MD_MD17_BENCHMARK.md) |

Lab integration modules (see [lab/](../lab/)):

- [lab/surrogate_query.py](../lab/surrogate_query.py): single and batched JSON query in (`run_query`, `run_batch_queries`), JSON report + `[physics]` reasoner lines out. Keeps `REGISTRY` strictly gated to checkpoints that pass release stability (`argon` today; refuses `ala2`, `aspirin`, `ethanol`, etc. until a small-molecule checkpoint passes `15/15` `all_pass` and `< 2 MB` packaging).
- [lab/distill_edge.py](../lab/distill_edge.py) + [lab/configs/distill_edge.json](../lab/configs/distill_edge.json): teacher -> student stage scaffold with `--dry-run`.
- [scripts/bench_edge_query.py](../scripts/bench_edge_query.py) + [equitraj/surrogate_workload.py](../equitraj/surrogate_workload.py): `<= 24 GB` edge-budget latency/memory/gate benchmark and NVTX-annotated batched GPU rollout workload.
- [tests/test_lab_scale.py](../tests/test_lab_scale.py) & [tests/test_hoffman2_gpu_milestones.py](../tests/test_hoffman2_gpu_milestones.py): offline + equivariance + quantization + batched workload tests.

## Lab tasks it serves

| Task | Input | Output | Benchmark |
|---|---|---|---|
| Physics sanity check (argon) | system name, steps, seed (single or batched) | crash step, mean T vs reference, closest pair, `gate_verdict` | `v0` criteria in [scripts/evaluate.py](../scripts/evaluate.py) + [results/edge/argon_edge_24gb_benchmark.json](../results/edge/argon_edge_24gb_benchmark.json) |
| Step debugging support | a YLM question about one step | `[physics]` context lines, or `"unsupported"` | [lab/ylm_context_example.py](../lab/ylm_context_example.py) |
| Molecule sense from OCSR | SMILES from ouroboros-ocsr | lookup to a supported system (`[Ar]`), else refuse | [tests/test_lab_scale.py](../tests/test_lab_scale.py) |
| Small-molecule dynamics (`ala2` evaluated) | 3-frame context of `ala2` (20 fs stride) | `15 × 10⁴` vacuum trajectory, bond MAE, `h(r)`, VDOS, Ramachandran JS | [scripts/evaluate_molecule.py](../scripts/evaluate_molecule.py), [results/ala2/B_S3a_v1_bonds/eval_mol/metrics.json](../results/ala2/B_S3a_v1_bonds/eval_mol/metrics.json) (gated out of `REGISTRY` pending `15/15` `all_pass`) |

Protocol benchmarks (LAB-Bench, BioProBench, BioPlanner) score the brain, not this repo. They run in [labbench-posttrain](https://github.com/yaniguan/labbench-posttrain) and YLM.

## Plan & measured milestone outcomes

| M | Goal | Data | Method | Measured outcome | Status |
|---|---|---|---|---|---|
| M1 | Query API on argon | `argon_flow_v0.pt` | `lab/surrogate_query.py` (`run_query`, `run_batch_queries`) | Schema + OCSR refusal tests pass; batched NVTX rollout reaches `9.82 rollouts/s` (`424.3 ns/day`, `16/16` gate pass) on 1× `NVIDIA L40S` | **Done** (`#67`) |
| M2 | Few-step argon student | Argon train split (`trajs 0–6`, `4,096` contexts) | `10 -> 4` teacher calibration + `4 -> 2 -> 1` pure-endpoint `scripts/distill.py` (`--supervised-weight 0.0`) | Both 2-step & 1-step survive `15/15` `10⁴` steps; 1-step hits `83.2 steps/s` (`359.2 ns/day` eager fp32; `211.0 steps/s` = `911.7 ns/day` compiled bf16) and passes `5/6` `v0` gates on `val` (`T` `−13.0%` on `test`, `all_pass = false`) | **Done** (`#64`) |
| M3 | First small molecule | `ala2` OpenMM NVE ground truth (`trajs 0–6` train, `7` val, `8–9` test) | `configs/ala2/B_S3a_v1_bonds.yaml` (`v1` attention, `max_bond_hops=3`, 1-2/1-3 exclusions) | `13/15` survive `10⁴` test steps (`0` bond ruptures, `15/15` `mdbench` stability, `T = 289.3 K` `−3.5%`, bond MAE `0.00144 Å`, `h(r)` MAE `0.0605`, VDOS cos `0.832`); kept out of `REGISTRY` (`all_pass = false`) | **Done** (`#65`) |
| M4 | Edge / 24 GB single-GPU package | M2 1-step student (`argon_student_1step.pt`) | `fp32`, `bf16`, and `Int8DynamicLinear` (`export_int8_edge_checkpoint`) under `24.0 GiB` VRAM cap | `fp32`: `467 ms`/query (`312 MiB` VRAM, `5/5` surrogate gate pass); `int8`: `2.17 MB` (`3.64×` smaller), `579 ms`/query, `15/15` survive `10⁴` test steps (`5/6` `v0` gates pass, `T` `−9.5%`); `bf16`: crashes at median `340` steps | **Done** (`#66`) |

## Distillation and edge results (`#64`, `#66`, `#67`)

```
teacher (argon_flow_v0.pt, 10 flow steps, 7.90 MB)
  -> raw 4-step evaluation (heats +25.3% to 118.9 K; fails T & D)
  -> 10 -> 4 pure-endpoint teacher (MSE 3.16e-4 -> 1.06e-6; 15/15 stable)
  -> 4 -> 2 student (15/15 stable on val & test; 67.4 steps/s = 291.1 ns/day)
  -> 2 -> 1 student (15/15 stable on val & test; 5/6 v0 gates on val; 83.2 steps/s = 359.2 ns/day)
  -> int8 invariant-linear edge export (2.17 MB, 3.64x compression; 15/15 stable on 10^4 test, 5/6 v0 gates)
```

### 1. Progressive distillation gate summary (`15 × 10⁴` steps = `0.5 ns/rollout`, `data/argon`)

Validation (`split="val"`, traj 7) was used exclusively to select learning rate (`1e-4` over `{2e-5, 5e-5, 1e-4}`) and `--supervised-weight 0.0` (coupled-noise endpoint MSE `~1e-6`, avoiding `10³×` random-`τ` flow-matching gradient interference); `split="test"` (trajs 8–9) was evaluated once per stage:

| Stage | Flow steps | Split | Survived | `T` 2nd half (K) | RDF pos err (Å) | RDF height err | VACF 1st zero err | `D` err | `H` drift (kJ/mol/ns/dof) | `v0` `all_pass` | Source |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `argon_flow_v0.pt` (teacher) | 10 | `test` | **15 / 15** | 89.36 (−5.8%) | 0.027 | 0.6% | 0.5% | 9.9% | −0.0298 | **fail** (`T`) | [eval_step10000_gpu_energy](../results/argon/B_S3a_seed1/eval_step10000_gpu_energy/metrics.json) |
| Raw `v0` @ 4 Euler steps | 4 | `val` / `test` | **15 / 15** | 119.27 / 118.89 (+25.3%) | 0.036 / 0.010 | 5.5% / 6.1% | 1.7% / 3.1% | 32.5% / 28.2% | +0.207 | **fail** (`T`, `D`) | [distill_4step_teacher](../results/argon/distill_4step_teacher/eval/metrics.json) |
| Calibrated `10 -> 4` teacher | 4 | `val` / `test` | **15 / 15** | 77.26 / 77.13 (−18.7%) | 0.021 / 0.032 | 5.0% / 4.3% | 2.6% / 1.1% | 25.4% / 27.8% | −0.0892 | **fail** (`T`, `D`) | [distill_10to4_teacher](../results/argon/distill_10to4_teacher/eval/metrics.json) |
| Distilled `4 -> 2` student | 2 | `val` / `test` | **15 / 15** | 77.09 / 77.13 (−18.7%) | 0.022 / 0.037 | 4.9% / 3.8% | 2.7% / 1.1% | 25.5% / 28.0% | −0.0844 | **fail** (`T`, `D`) | [distill_2step](../results/argon/distill_2step/eval/metrics.json) |
| Distilled `2 -> 1` student (`fp32`) | 1 | `val` / `test` | **15 / 15** | 82.52 / 82.56 (−13.0%) | 0.008 / 0.033 | 3.2% / 2.2% | 1.6% / 0.3% | **17.6%** / 20.1% | −0.0595 | **fail** (`T` on `val`; `T, D` on `test`) | [distill_1step](../results/argon/distill_1step/eval/metrics.json) |

Throughput scaling at `256` atoms (`scripts/bench_speed.py`, `NVIDIA RTX PRO 6000 Blackwell`, [`results/speed_gpu/sweep_argon_gpu.jsonl`](../results/speed_gpu/sweep_argon_gpu.jsonl)):
- Eager `fp32` (`R=1`): `26.79 steps/s` (`115.7 ns/day` @ 10 steps) -> `67.38 steps/s` (`291.1 ns/day` @ 2 steps, **`2.52×`**) -> `83.15 steps/s` (`359.2 ns/day` @ 1 step, **`3.10×`**).
- Compiled `bf16` (`R=1`, 1 step): **`211.04 steps/s` (`911.7 ns/day`)**; compiled `fp32` (`R=4`, 1 step): **`1,231.6 ns/day` aggregate**.

### 2. Single-GPU `<= 24 GB` edge benchmark & low-precision physics gates (`#66`)

Measured on 1× Hoffman2 **`NVIDIA RTX PRO 6000 Blackwell Server Edition`** (`94.97 GiB` physical VRAM, compute capability `12.0`) with `torch.cuda.set_per_process_memory_fraction(0.252705, 0)` enforcing a strict **`24.0 GiB` VRAM budget** ([`results/edge/argon_edge_24gb_benchmark.json`](../results/edge/argon_edge_24gb_benchmark.json), [`results/edge/bf16_student_test/metrics.json`](../results/edge/bf16_student_test/metrics.json), [`results/edge/int8_student_test/metrics.json`](../results/edge/int8_student_test/metrics.json)):

- **Checkpoint & parameter footprint**: `argon_student_1step.pt` (`7.896 MB` `fp32`) exports via `export_int8_edge_checkpoint` to **`2.171 MB`** (`3.64×` disk compression; active model parameter/buffer RAM drops from `7.78 MB` to `4.35 MB`), quantizing O(3)-invariant scalar/`m=0` `nn.Linear` layers (`Int8DynamicLinear`) while preserving FP32 on Wigner-D rotations (`so3.py`), `EquivariantLinear`, and `SO2Linear` `m > 0` maps.
- **Latency, memory & long-horizon `v0` gate**:

| Mode (`1` flow step) | Disk MB | Single-query p50 ms (`20` steps = `1 ps`) | Batched `B=8` ms/query (`queries/s`) | Single / `B=8` peak CUDA MiB (cap `24,576 MiB`) | `15 × 10⁴` test survived | `15 × 10⁴` test `T` (K) | `15 × 10⁴` test `v0` gates passed |
|---|---:|---:|---:|---:|---:|---:|---|
| **`fp32`** | 7.90 | **467.4 ms** | 146.8 ms (6.81/s) | 311.5 / 2,294.8 MiB | **15 / 15** | 82.56 (−13.0%) | `4 / 6` (`5 / 6` on `val`; `5 / 5` on `1k`-step surrogate gate) |
| **`bf16` autocast** | 7.90 | 516.6 ms | **145.2 ms** (**6.89/s**) | 316.2 / 2,275.0 MiB | **0 / 15** (median crash `340` steps) | crashes `> 284.7 K` | **0 / 6** (`step_1` RMSD jumps `7×` to `0.0071 Å` from 7-bit mantissa rounding in `SO2Linear`) |
| **`int8` invariant edge** | **2.17** | 579.1 ms | 164.1 ms (6.10/s) | 328.0 / 2,397.3 MiB | **15 / 15** | **85.93 (−9.5%)** | **`5 / 6` PASS** (`no_crash`, RDF pos `0.030 Å`, RDF height `1.5%`, VACF `0.08%`, `D` `15.1%`; fails `5%` `T` gate) |

Key edge finding: peak memory is `< 0.35 GiB` single-query and `< 2.4 GiB` at `B=8` (easily fitting inside a `24 GB` rented GPU or an `8 GB` Jetson Orin Nano Super). Naive `bf16` autocast is **only** safe for short `<= 200`-step (`<= 10 ps`) triage queries and overheats over `10⁴` steps, whereas **`fp32`** (`467 ms`/query) and **`int8` invariant-linear quantization** (`2.17 MB` package, `15/15` `10⁴`-step survival, `5/6` `v0` gates) preserve long-horizon NVE-like liquid structure and transport.

## Small-molecule benchmark (`ala2`, `#65`)

Comparing the pre-existing `v0` baseline (`results/ala2/B_S3a_seed1` on Hoffman2, which lacked `v1` attention, covalent bond-hop embeddings, and 1-2/1-3 pair exclusions; `val_loss = 1.68`, `100%` crash at `42.5` steps) against [`configs/ala2/B_S3a_v1_bonds.yaml`](../configs/ala2/B_S3a_v1_bonds.yaml) (`attention_version="v1"`, `max_bond_hops=3`, 1-2/1-3 exclusions, gradual `1 -> 2 -> 4` unroll; `train_step = 14000`, [`results/ala2/B_S3a_v1_bonds/eval_mol/metrics.json`](../results/ala2/B_S3a_v1_bonds/eval_mol/metrics.json)):
- **Stability (`15 × 10,000` steps @ `20 fs` = `0.2 ns/rollout`)**: **`13 / 15` survived** (`0` covalent bond ruptures, `15 / 15` `equitraj.mdbench` `0.5 Å / 0.7 Å` stability = `100%`; `2` rollouts dipped below `t_min = 99.9 K` on 22-atom 63-DOF instantaneous `T(t)` at steps `890` and `2,560`).
- **Structural & vibrational fidelity**: **`T = 289.27 K` vs `299.75 K` (`−3.49%`, `< 10%` PASS)**, covalent bond MAE **`0.00144 Å`** (`< 0.02 Å` PASS), intramolecular `h(r)` MAE **`0.0605`** (`l1 = 0.0763`), Nyquist-bounded VDOS cosine similarity **`0.8317`** (`l1 = 0.2722`), Ramachandran `(φ, ψ)` JS divergence **`0.0631`** (vs ground-truth inter-trajectory spread `0.0281`).
- **Registry decision**: `lab/surrogate_query.py` `REGISTRY` remains **argon-only** because `ala2` has `criteria.all_pass = false` (`13/15` vs `15/15` `no_crash`) and its `7.91 MB` `.pt` exceeds the `< 2 MB` git-tracking rule.

## Cost

Shared cost doc: [YLM docs/lab_cost_setup.md](https://github.com/yaniguan/YLM/blob/main/docs/lab_cost_setup.md). Estimates, Nov 2026; prices move daily.

Single-GPU plan (one H200 or B200 kept busy, with this repo's calls batched into the same loop): [YLM docs/single_gpu_saturation.md](https://github.com/yaniguan/YLM/blob/main/docs/single_gpu_saturation.md).

| Need | Lean choice | Price (estimate) | Source |
|---|---|---|---|
| Dev, tests | laptop CPU | $0 | — |
| M2/M3 training | rented L4 / RTX 4090 bursts | L4 from $0.44/hr; 4090 ~$0.34/hr | cirrun.com/gpu/l4.html, runailocal.dev/gpu-prices |
| Long eval rollouts | rented A100 80GB | $1.19–1.39/hr | runpod.io/pricing |
| M4 edge test | rented 24GB GPU first; Jetson Orin Nano Super optional | $0.34/hr rented; $399 board | developer.nvidia.com/embedded/faq |

- Do not buy a GPU box for this repo. A used 4090 (~$3k) equals ~8,800 rented 4090 hours at $0.34/hr.
- Edge tests ran under a `24.0 GiB` single-GPU cap first (`peak < 2.4 GiB` at `B=8`); no hardware purchase required.

## Risks

- `REGISTRY` is argon only; `lab/surrogate_query.py` refuses out-of-domain systems (`ala2`, `aspirin`, `ethanol`, etc.) rather than guessing.
- Checkpoint choice and precision matter: `bf16` autocast heats 1-step rollouts past `285 K` around `340` steps, whereas `fp32` and `int8` invariant-linear quantization survive `10⁴` steps (`−13.0%` and `−9.5%` temperature offset, respectively).
- On CPU (and on cheap pairwise LJ argon) WignerFlow is slower than classical OpenMM MD; value comes where reference forces (DFT / coupled-cluster / polarizable FF) dominate step cost.
- Licenses: this repo is Apache-2.0. MD17/MD22 data come from sGDML archives; check terms before commercial use. LAB-Bench (CC-BY-SA-4.0, share-alike) and BioProBench (CC-BY-NC-4.0, **non-commercial**) are used on the YLM side; a startup must flag this.

## Next steps

Completed in this wave:
1. Wired single and batched surrogate queries + NVTX GPU profiling (`M1`, `#67`).
2. Distilled the argon flow head `10 -> 4 -> 2 -> 1` steps and gated on `val` and `test` (`M2`, `#64`).
3. Trained and evaluated the first `v1` small-molecule flow model on `ala2` with bond checks (`M3`, `#65`).
4. Benchmarked `fp32`, `bf16`, and `2.17 MB` `int8` edge queries + `15 × 10⁴` gates under a `24.0 GiB` single-GPU budget (`M4`, `#66`).

Follow-up milestones:
- Narrow-channel (`c = 32`) distilled student (`< 2 MB` uncompressed) + temperature-calibrated endpoint matching so a 1-step student meets the strict `5%` `v0` temperature gate without CSVR.
- Multi-seed `ala2` / `aspirin` training with per-DOF kinetic floor tuning so a small-molecule checkpoint reaches `15/15` `all_pass` for `REGISTRY` promotion.
