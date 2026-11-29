# Opt-in inference speed path

`FastRollout(model, sampling_steps=10, precision="fp32", neighbor="verlet")`
copies the model for inference. `predict(pos, vel, types, box, masses, noise=None)`
accepts `(R,k,N,3)` contexts and returns `(dx, v_new)` with shape `(R,N,3)`.
`rollout(..., n_steps)` accumulates positions in float64, returning saved CPU
positions/velocities and final device contexts. Inputs must already be on the
model device. It is a compute path without crash monitoring or thermostats;
validate trained dynamics using the existing monitored rollout.

The original model APIs and defaults are preserved. Each replica/context slot
has its own Verlet cache, shared by fusion for the newest frame. Pairs are built
at cutoff+skin and filtered at the physical cutoff each call. Movement beyond
skin/2, a box change, or an optional rebuild_every call interval rebuilds them.
Unwrapped reference displacements conservatively rebuild on periodic jumps.
Cell lookup uses sorted sparse cell IDs and vectorised range expansion, with no
atom loops. Sorting costs O(N log N), followed by O(N+E) candidate work at bounded
density; it is not a strict worst-case O(N) algorithm. Dense/clustered systems
can still have quadratic edge counts. Small periodic boxes use brute force.
Triclinic bins use perpendicular cell widths and the same fractional minimum
image as the reference implementation (not a general closest-lattice solver).
The physical cutoff must be below half the smallest perpendicular box width;
the larger skin radius need not satisfy this restriction.

Use precision="bf16" for CPU/CUDA autocast. precision="fp8" lazily tries
`torchao.float8.convert_to_float8_training` (its Linear modules also support
forward inference under no_grad). Only nn.Linear is converted; Wigner rotations,
SO(2) structure and equivariant tensor operations retain fp32/bf16 arithmetic.
Unsupported devices, missing torchao, incompatible dimensions, and execution
errors fall back with a warning. A100 does not have native float8 Tensor Cores;
expect fp8 fallback or no benefit there. Benchmark records requested and effective
precision; never label fallback timing as native fp8 throughput.

`compile=True` accepts compile_mode="reduce-overhead" or "max-autotune" and
falls back to eager on construction/execution failures. `cuda_graphs=True`
pads the two concatenated graphs to power-of-two edge capacities, or a supplied
edge_capacity. Masked dummy edges have zero envelope and attention, including
for isolated nodes. Graph construction and displacement checks remain outside
capture; numeric prediction uses static buffers and externally generated noise.
Shape/capacity changes recapture. Explicit capacity overflow is an error, never
edge truncation. Capture failures disable CUDA graphs with a warning. A repulsion
prior may require data-dependent work and cause capture fallback. Compile/capture
warmup is excluded from timing; inspect activation flags in JSONL results.

## Train one or two flow steps

Running an existing ten-step flow with one Euler step changes its numerical
solution and need not preserve accuracy. Distil before claiming few-step quality.
The progressive endpoint objective couples teacher and student with identical
COM-free Gaussian noise: a frozen n-step teacher supervises an n/2-step student
in normalized displacement/velocity target units. Student integration uses
predict_with_grad; optional teacher-endpoint flow-matching uses model.loss.
Use training contexts only, retain independent validation for model selection,
and assess held-out stability, RDF, diffusion and temperature after every stage.

Export a trained model using scripts/export_ckpt.py. Save training-context tensors
as a dictionary (or list of batch dictionaries) in a .pt file: pos and vel have
shape (B,k,N,3), types/masses shape (N,), box shape (B,3,3) or None. Units Å, Å/fs.
Then progressively distil (start from a teacher validated at four steps):

```sh
python scripts/distill.py --teacher four.pt --data train_contexts.pt --teacher-steps 4 --out two.pt --device cuda
python scripts/distill.py --teacher two.pt --data train_contexts.pt --teacher-steps 2 --out one.pt --device cuda
```

Ten steps can halve to five, but an odd five-step stage cannot halve exactly;
train/validate a four-step teacher first, or start with a power-of-two schedule.
Checkpoint sampling_steps records the intended integration budget. Learning rate,
iteration count, optional supervised-weight and validation remain experiment
choices; distillation is not a guarantee of physical fidelity.

## Compare throughput fairly

```sh
python scripts/bench_speed.py --micro --sizes 128 512 2048 --steps 20 --out micro.jsonl
python scripts/bench_speed.py --device cuda --platform CUDA --neighbors verlet --sampling-steps 1 10 --out speed.jsonl --trace speed_trace
```

Defaults sweep 128–16384 atoms, fp32/bf16/fp8, 1/2/10 sampling steps, 1/4
replicas, compile off/on and brute/cell/Verlet neighbours. Architecture defaults
match B_S3a dimensions: channels=64, lmax=2, heads=8, n_rbf=32, cutoff=6 Å.
Use --channels, --lmax, --heads, --n-rbf and block counts to change compute size.
Synthetic FCC argon or rocksalt NaCl tiles are truncated to exact atom counts;
non-cubic counts leave vacancies in the cubic periodic volume. Both engines
receive identical coordinates. These are compute fixtures, not equilibrated
physical reference datasets. Argon uses periodic Lennard-Jones; NaCl uses simple
charged PME NonbondedForce. Random model weights cannot establish accuracy or
20 ns stability. Compare production checkpoints on matched physical systems
with scripts/bench_openmm.py and the existing validation workflow.

Every timed model call advances all replicas; steps/s and ns/day refer to each
replica, aggregate ns/day multiplies by replicas. Each ns/day speedup is compared
to one OpenMM trajectory. OpenMM and torch GPU work are synchronized. CUDA peak
allocated bytes include setup/warmup and model buffers; CPU/OpenMM peak memory
is unavailable (null). Failure/OOM rows record errors and the sweep continues.
Micro mode includes the first Verlet build amortised over repeated unchanged
frames; this is the best-case reuse limit, not a moving-system throughput claim.

Per model step, work includes k spatial graphs, temporal fusion, and the sampling
budget of denoiser evaluations. OpenMM instead evaluates forces per integrator
step. Physical step size must accompany steps/s: 50 fs model stride vs 2 fs MD
means 25× fewer calls per nanosecond. Thus
`ns/day = steps/s × stride_fs × 86400 / 1e6`.
Report per-step latency and physical throughput together; fewer calls can offset
more expensive steps. Multi-replica aggregate speedup is a throughput comparison,
not single-trajectory latency. Profiler traces and fallback flags explain which
optimisations were actually active.

## Measured CPU numbers (Oct 30 2026, 8-core box, idle; random weights, B_S3a-size model)

Neighbor list, ms per call (`bench_speed.py --micro`, `results/speed_cpu/neighbors_micro.jsonl`):

| atoms | brute | cell | Verlet (amortised) |
|---:|---:|---:|---:|
| 128 | 0.55 | 0.85 | 0.36 |
| 512 | 2.62 | 1.76 | 0.62 |
| 2048 | 46.6 | 3.42 | 1.17 |
| 8192 | 760 | 24.6 | 4.86 |

Argon, model stride 50 fs vs OpenMM CPU (LJ, dt 5 fs), batch 1, no compile ([`results/speed_cpu/sweep_argon_cpu.jsonl`](../results/speed_cpu/sweep_argon_cpu.jsonl), generated by [`scripts/bench_speed.py`](../scripts/bench_speed.py); compare with the 256-atom ground-truth run including HDF5 I/O at 515 ns/day in [`results/argon/ground_truth/metrics.json`](../results/argon/ground_truth/metrics.json)):

| atoms | OpenMM ns/day | WF fp32 1-step | WF fp32 10-step | WF bf16 1-step | WF bf16 10-step |
|---:|---:|---:|---:|---:|---:|
| 128 | 3366 | 63.0 | 28.7 | 64.2 | 26.3 |
| 512 | 2790 | 8.5 | 3.8 | 14.2 | 8.2 |

On CPU, a cutoff-only LJ argon force evaluation is far cheaper than an lmax=2 equivariant network, so OpenMM wins here even with a 10x larger stride. The relevant comparison is the GPU sweep below (bf16, compile, replicas) on systems where reference force evaluation is much more expensive.

## Measured GPU numbers (Nov 28 2026, Hoffman2 `NVIDIA RTX PRO 6000 Blackwell`, Verlet, B_S3a-size model)

Generated by [`scripts/bench_speed.py`](../scripts/bench_speed.py) ([`results/speed_gpu/sweep_argon_gpu.jsonl`](../results/speed_gpu/sweep_argon_gpu.jsonl), model stride 50 fs, 30 timed steps after 5 warmup steps):

| atoms | replicas | compile | precision | 1-step `steps/s` (`ns/day`) | 2-step `steps/s` (`ns/day`) | 10-step `steps/s` (`ns/day`) | peak CUDA MB |
|---:|---:|---:|---|---:|---:|---:|---:|
| 256 | 1 | off | fp32 | **83.15** (359.2) | **67.38** (291.1) | **26.79** (115.7) | 235.6 |
| 256 | 1 | off | bf16 | 76.80 (331.8) | 63.47 (274.2) | 25.87 (111.7) | 234.5 |
| 256 | 1 | on | bf16 | **211.04** (**911.7**) | 62.93 (271.8) | 25.63 (110.7) | 288.5 |
| 256 | 4 | on | fp32 | **71.28/rep** (**1231.6 agg**) | **63.31/rep** (**1094.0 agg**) | **33.44/rep** (**577.8 agg**) | 726.5 |
| 512 | 1 | off | fp32 | 74.39 (321.4) | 61.18 (264.3) | 25.01 (108.1) | 408.7 |
| 2048 | 1 | off | fp32 | 31.06 (134.2) | 26.63 (115.1) | 11.96 (51.7) | 1763.9 |
| 2048 | 1 | off | bf16 | **33.60** (**145.1**) | **28.54** (**123.3**) | **12.89** (**55.7**) | 1746.4 |

## Batched surrogate rollouts + precomputed SH/Wigner + NVTX GPU profile (Hoffman2 `NVIDIA L40S`)

Profiled with `YLM/scripts/profile_gpu.py --nvtx --peak-tflops 362.05` on 1× `NVIDIA L40S` (`48 GB`, [`equitraj/surrogate_workload.py`](../equitraj/surrogate_workload.py), [`results/bench/batched_surrogate_nvtx_gpu.json`](../results/bench/batched_surrogate_nvtx_gpu.json); `10` rollout steps × `2` flow steps per batched surrogate reward call on `checkpoints/argon_flow_v0.pt`):

Optimizations active in `FastRollout(..., precompute_sh_cg=True, sliding_spatial_cache=True)` while keeping FP32 on all equivariance- and force-critical paths (`so3.py`, `EquivariantLinear`):
1. **Precomputed `m=0` spherical harmonics (`sh_m0`) & block-compact Wigner-D (`D_1, D_2`)**: skips trivial `l=0` `1×1` identity blocks and off-diagonal zeros in `to_edge_frame_blocks` / `from_edge_frame_blocks`, and replaces the `9×9` dense `embed` rotation with elementwise `sh_m0` scaling (`9×` fewer FLOPs).
2. **Per-graph RBF / cutoff / log-envelope cache + device degree-index cache**: computes `gaussian_rbf`, `envelope`, and `log(envelope)` once per frame graph instead of repeating across spatial, fusion, and denoiser blocks, and eliminates per-layer CPU-to-GPU index allocations.
3. **Batched `±m` `SO2Linear` GEMMs + dynamic `torch.compile` denoiser**: stacks `+m` and `-m` irreps into one GEMM when `parity=True` and compiles `Denoiser.forward(..., dynamic=True)` across variable neighbor counts.
4. **Sliding-window spatial feature & Verlet reuse**: across autoregressive steps `[t-2, t-1, t] -> [t-1, t, t+1]`, builds a Verlet neighbor graph only for the newest frame (`1/3` of baseline neighbor + Wigner work), reuses the middle frame's spatial features directly, and batches Frame `0` (`disp=0`) with Frame `k-1` into a single 2-frame spatial pass.

| Batch `N` (256-atom rollouts) | Baseline FP32 `rollouts/s` (`ns/day`) | Baseline peak GB | Optimized FP32 `rollouts/s` (`ns/day`) | FP32 speedup | Optimized BF16+FP32-equiv `rollouts/s` (`ns/day`) | BF16 speedup | Optimized peak GB |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2.515 (108.7) | 0.12 | **5.223** (**225.6**) | **2.08×** | 4.697 (202.9) | 1.87× | 0.19 |
| 8 | 7.195 (310.8) | 0.83 | 8.955 (386.9) | 1.25× | **9.821** (**424.3**) | **1.37×** | 1.72 |
| 16 | 7.359 (317.9) | 1.64 | 8.832 (381.6) | 1.20× | **9.644** (**416.6**) | **1.31×** | 3.45 |
| 32 | 7.455 (322.0) | 3.26 | 8.829 (381.4) | 1.18× | **9.445** (**408.0**) | **1.27×** | 9.42 |

Verification on CUDA (`NVIDIA L40S`):
- **O(3) equivariance (proper + improper rotations, FP32)**: `max_rel_err = 7.25e-6`, `median_rel_err = 6.64e-6` (`< 1e-4` gate **PASS**).
- **Batched `v0` physics gate (`N = 16 × 200` steps = `10 ps`, `sampling_steps = 4`)**: **`16 / 16` PASS**.
