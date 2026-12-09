<p>
  <a href="https://antigravity.google/"><img src="assets/google-antigravity-logo.svg" alt="Google Antigravity" height="40" align="left"></a>
  <sub>This project uses API credits from the Google Antigravity for Science program. Thank you, Google Antigravity!</sub>
</p>
<br clear="left">

<div align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/WignerFlow_mark_dark.svg">
  <img src="assets/WignerFlow_mark_light.svg" alt="WignerFlow logo" width="96">
</picture>

# WignerFlow

**Molecular dynamics without an integrator: an equivariant model that jumps a trajectory 50 fs per step.**

**Project Website & Interactive 3D Studio:** [https://yaniguan.github.io/WignerFlow/](https://yaniguan.github.io/WignerFlow/)

[![Project Website](https://img.shields.io/badge/project_page-live_3D_studio-b5d88e?style=flat&labelColor=101820)](https://yaniguan.github.io/WignerFlow/)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![tests](https://github.com/yaniguan/WignerFlow/actions/workflows/tests.yml/badge.svg)](https://github.com/yaniguan/WignerFlow/actions/workflows/tests.yml)
[![Discussions Q&A](https://img.shields.io/badge/discussions-Q%26A-purple.svg)](https://github.com/yaniguan/WignerFlow/discussions/categories/q-a)

</div>

## What it does

WignerFlow generates molecular dynamics trajectories directly. Given the last 3 frames (positions and velocities), an E(3)-equivariant network predicts the frame 50 fs later, so a rollout needs no force field and no numerical integrator. v0 shows the full pipeline on Lennard-Jones argon and tests whether a learned model stays physical for 10⁴ autoregressive steps.

## Quickstart

```bash
git clone https://github.com/yaniguan/WignerFlow.git && cd WignerFlow
pip install -e .                                   # torch, e3nn, numpy, scipy, h5py, matplotlib
# argon_flow_v0.pt is tracked in checkpoints/ (and also attached to the v0.1.0 GitHub release)
(cd checkpoints && sha256sum -c argon_flow_v0.pt.sha256)

python scripts/demo.py --ckpt checkpoints/argon_flow_v0.pt --steps 20 --out demo_out
```

No OpenMM and no data files needed. The demo rolls out 256 argon atoms from the bundled starting frames and writes `demo_out/summary.json` plus RDF, VACF and temperature plots against the ground truth. 20 steps (1 ps) take about 20 s on a laptop CPU; drop `--steps` for the default (200 on CPU, 1000 on GPU).

## Key features

- **No integrator.** The model alone advances the system, 50 fs per step (10× the 5 fs step of classical argon MD).
- **E(3)-equivariant by construction.** eSCN-style SO(2) convolutions with Wigner-D edge alignment (l_max = 2) and invariant-only temporal attention.
- **Residual targets.** Predicts the change relative to coasting at constant velocity, which stops the system from cooling every step.
- **Two heads.** Deterministic regression or equivariant conditional flow matching.
- **Anti-drift training.** Teacher forcing, input noise and unrolled training with a curriculum.
- **Honest evaluation.** Model-only 10⁴-step rollouts, scored on crashes (NaN, steric overlap, and symmetric temperature bounds `T_ref / 3 <= T <= 3 T_ref`), temperature, reference-Hamiltonian total-energy drift (`H = U_ref + K`), position-velocity kinematic consistency, RDF, VACF and diffusion, with every seed reported.

## Results

Argon, 256 atoms, flow head, 15 rollouts × 10⁴ steps (0.5 ns each) per seed, model only, no thermostat (with full 15 × 10⁴ GPU and 3 × 10³ CPU audits for reference-force-field energy drift, plus first vacuum alanine dipeptide `v1` rollouts).

| Result | Value | Source |
|---|---|---|
| Seeds stable for 10⁴ steps (no crash, `T_ref / 3 <= T <= 3 T_ref`) | **4 of 5** (`min T_end = 79.6 K > 31.6 K`) | [`results/argon/B_S3a_seeds.md`](results/argon/B_S3a_seeds.md) |
| Seeds meeting every v0 criterion | **2 of 5** | same |
| Released checkpoint, full protocol (15 × 10⁴ GPU, OpenMM ground truth `data/argon`): temperature vs truth | −5.8% (89.4 K vs 94.9 K; v0 **fail**) | [`RESULTS.md`](RESULTS.md), [`results/argon/B_S3a_seed1/eval_step10000_gpu_energy/metrics.json`](results/argon/B_S3a_seed1/eval_step10000_gpu_energy/metrics.json) |
| Released checkpoint, full protocol: total-energy drift `H = U_ref + K` | **−0.0298 kJ/mol/ns/dof** (`ΔU = −0.050`, `ΔK = −0.069` kJ/mol/atom over `0.5 ns`; OpenMM NVE truth `−6.58e−5`) | same |
| Released checkpoint, short CPU audit (3 × 10³, NumPy ground truth `data/argon_eval_50ps`; not a v0 verdict) | T −2.9% (91.3 K vs 94.0 K of that set), `H` drift −0.442 kJ/mol/ns/dof over the first 50 ps (no NVE drift is stored for that set) | [`results/argon/B_S3a_seed1/eval_step10000_cpu_3x1000/metrics.json`](results/argon/B_S3a_seed1/eval_step10000_cpu_3x1000/metrics.json), [`configs/data/argon_eval_50ps.yaml`](configs/data/argon_eval_50ps.yaml) |
| Full-data `v1` stable fine-tune (`B_S3a_stable_ft`, `best_stable.pt`, 15 × 10⁴ GPU) | **15 / 15 stable** (`T` `+16.4%`, RDF pos `0.005 Å`, RDF height `4.5%`, VACF zero `1.9%`, `D` `+22.3%`, `H` drift `+0.0909 kJ/mol/ns/dof`) | [`results/argon/B_S3a_stable_ft/eval/metrics.json`](results/argon/B_S3a_stable_ft/eval/metrics.json) |
| Alanine dipeptide (`ala2`, 22 atoms, `v1` + covalent bonds, 15 × 10⁴ GPU, 20 fs stride) | **13 / 15 stable** (`0` bond ruptures, `T` `−3.5%`, bond mean err `0.0014 Å`, `h(r)` MAE `0.061`, VDOS cos `0.832`) | [`RESULTS.md`](RESULTS.md), [`results/ala2/B_S3a_v1_bonds/eval_mol/metrics.json`](results/ala2/B_S3a_v1_bonds/eval_mol/metrics.json) |
| Rollout speed, one A100 / L40S / RTX PRO 6000 Blackwell | **25.8 ns/day** (A100, 10-step) · **424.3 ns/day** (L40S batched `B=8`, 2-step) · **911.7 ns/day** (Blackwell `B=1` compiled bf16, 1-step) | [`results/bench/batched_surrogate_nvtx_gpu.json`](results/bench/batched_surrogate_nvtx_gpu.json), [`results/speed_gpu/sweep_argon_gpu.jsonl`](results/speed_gpu/sweep_argon_gpu.jsonl) |

v0 criteria: no crash (`T_ref / 3 <= T <= 3 T_ref`, no NaN, no overlap; the committed stability rows used the old fixed 0.5 Å overlap threshold, and new evaluations default to 0.75 × the data contact distance, see #109); temperature within 5%; RDF peak position within 0.05 Å and height within 10%; VACF first zero within 10%; diffusion within 20%. The v0 pass/fail verdict applies only to the full model-only protocol (at least 15 rollouts × 10⁴ steps, no thermostat); short CPU audits and CSVR runs report the same per-criterion numbers with the verdict `n/a` (#108). Full tables (including reference-force-field energy drift and position-velocity kinematic consistency): [`RESULTS.md`](RESULTS.md).

Note: `checkpoints/argon_flow_v0.pt` was trained under tag `v0.1.0` (`attention_version="v0"`). On `main`, `EquiTraj` and the release loaders (`scripts/demo.py`, `scripts/evaluate.py`) automatically run `v0` checkpoints with their exact training-time `v0` attention (no tag checkout needed), while `v1` checkpoints use the cutoff-continuous `v1` attention (`log(envelope)` inside `segment_softmax` with a zero-logit sink).

## How it works

```mermaid
flowchart LR
    A["Last 3 frames<br/>positions + velocities"] --> B["Equivariant spatial encoder<br/>SO(2) conv + Wigner-D, l ≤ 2"]
    B --> C["Causal temporal attention<br/>(invariant weights)"]
    C --> D["Head: regression or<br/>flow matching"]
    D --> E["Δx − vΔt, Δv<br/>(residual targets)"]
    E --> F["Next frame, t + 50 fs"]
    F -- "autoregressive rollout" --> A
```

## Repo layout

```
equitraj/     model, layers, Wigner-D (so3.py), training, rollout, analysis
scripts/      demo, data generation, evaluation, profiling, checkpoint tools
configs/      one YAML per experiment
tests/        pytest suite (equivariance, permutation, PBC, neighbors, ...)
results/      metrics.json and figures per experiment
site/         project website (GitHub Pages)
colab/        GPU notebooks (full retrain, stable fine-tune, long rollout)
checkpoints/  small .pt weights (~8 MB) and SHA-256 checksums
```

## Limitations / status

- **Released checkpoints are argon only.** `checkpoints/argon_flow_v0.pt` covers LJ argon. A first `v1` flow model on vacuum alanine dipeptide (`results/ala2/B_S3a_v1_bonds/eval_mol/metrics.json`) reaches `13/15` stable `10⁴`-step rollouts with `0` bond ruptures, but it is not a release. Li⁺/EC, the stride sweep and full baselines are still open.
- **Checkpoint choice matters.** Temperature can swing by tens of percent between checkpoints 2000 steps apart; one seed crashes at ~4000 steps.
- **Not faster than classical MD yet.** OpenMM runs argon faster on a CPU. The payoff would come from replacing ab initio MD.
- Under periodic boundaries the box breaks global rotation symmetry; equivariance is local only. The model has no Hamiltonian and therefore exhibits measurable total-energy drift under the reference force field (`−0.0298 kJ/mol/ns/dof` across `15 × 10⁴` GPU steps / `0.5 ns` as the trajectory settles near `89.4 K`, vs `−0.442 kJ/mol/ns/dof` over initial `50 ps` `3 × 1000`-step CPU rollouts and `−6.58e−5` for OpenMM NVE).
- The full-data `v1` stable fine-tune ([`results/argon/B_S3a_stable_ft/eval/metrics.json`](results/argon/B_S3a_stable_ft/eval/metrics.json)) eliminates crashes across all `15 × 10⁴` held-out test rollouts (`15/15` survived) and meets the RDF and VACF `v0` gates, while running `+16.4%` warm (`110.5 K` vs `94.9 K`, diffusion `+22.3%`) so `v0` remains the sharper equilibrium checkpoint (`v1_beats_v0_on_all_four = false` in [`results/argon/B_S3a_stable_ft/eval_multiseed/v0_vs_v1.json`](results/argon/B_S3a_stable_ft/eval_multiseed/v0_vs_v1.json)).

## Train and evaluate

```bash
python scripts/gen_data.py --config configs/data/argon.yaml                         # reference MD data (OpenMM)
python -m equitraj.train --config configs/argon/B_S3a_seed1.yaml                    # train
python scripts/select_checkpoint.py --run results/argon/B_S3a_seed1 --steps 4000 --starts 4
python scripts/evaluate.py --run results/argon/B_S3a_seed1 --steps 10000 --seeds 5 --starts 3
python scripts/make_results.py                                                      # rebuild RESULTS.md
```

Older side tools (PocketMD, Studio server, solvation funnel, hybrid rollout, surrogate query, extra benchmarks and notes) were removed from `main` in December 2026. They are kept under the git tag [`archive/pre-slim-2026-12`](https://github.com/yaniguan/WignerFlow/tree/archive/pre-slim-2026-12).

## Citation

```bibtex
@misc{wignerflow2026,
  title  = {WignerFlow: Autoregressive E(3)-Equivariant Generation of Molecular Dynamics Trajectories},
  author = {Guan, Yani},
  year   = {2026},
  url    = {https://github.com/yaniguan/WignerFlow},
  note   = {v0.1.0, work in progress}
}
```

Related work: TrajCast, FlashMD, Timewarp, MDGen.

## License

Apache-2.0. See [LICENSE](LICENSE).
