# CPU inference API: latency budget and measured numbers

`equitraj/api.py` serves the released argon model (`checkpoints/argon_flow_v0.pt`). This model and every number here are **argon only**.
`scripts/bench_api.py` produced the numbers below. Raw output: [`results/cpu_api/bench.json`](../results/cpu_api/bench.json).

## What the 1 s budget covers

One request = `ArgonPredictor.predict(...)` with `n_steps=1`: input checks, one 50 fs step of the flow model
(3 context frames in, 1 frame out), the stability monitor, and building the JSON-ready result.

Not included:

- model loading and warm-up (once per process, in `ArgonPredictor.__init__`);
- HTTP transfer and JSON parsing in FastAPI;
- `n_steps=k` costs about k times one step, so the budget is per 50 fs step.

## Setup

- CPU: `Intel(R) Xeon(R) Processor` (8 logical CPUs), 1 torch thread, torch 2.15 (CPU build).
- Network: `checkpoints/argon_flow_v0.pt` run with the attention it was trained with (`attention_version: "v0"`,
  SHA-256 `4c8e035e...3372`); both are recorded in the bench JSON.
- The machine is shared with other jobs. The latency run started at load average 2.0 (1-minute) and ended at 3.0.
  **Wall** time includes waiting for the CPU. **CPU** time is the process time of the request, i.e. about its cost on an idle core.
- Input: the bundled 256-atom argon context stored in the checkpoint. A 108-atom FCC box at the training density shows how cost scales with size.
- 30 requests per setting for 256 atoms, 10 for 108 atoms.
- The rollouts were run as one `bench_api.py` process per S in parallel (1 to 3 threads each, under a load average up to about 24)
  and merged into `bench.json` with `--rollouts-from`; rollout results do not depend on timing.
  Raw parts: `results/cpu_api/parts/rollouts_S*.json`.

## Latency per request (ms)

S = flow sampling steps (Euler). The released model was evaluated with S = 10; the API default is now S = 4 (it was S = 2, see below).

| Atoms | S | wall p50 / p95 | CPU p50 / p95 | under 1 s? |
|---|---|---|---|---|
| 256 | 1 | 1160 / 1989 | 1159 / 1989 | no |
| 256 | 2 | 1415 / 1549 | 1415 / 1524 | no |
| **256** | **4 (default)** | **1933 / 2107** | **1933 / 2101** | no |
| 256 | 10 | 2624 / 3570 | 2625 / 3488 | no |
| 256 | 10, `EquiTraj.predict` (reference path) | 2862 / 3121 | 2842 / 3117 | no |
| 108 | 1 | 274 / 407 | 274 / 407 | yes |
| 108 | 2 | 323 / 372 | 323 / 372 | yes |
| **108** | **4 (default)** | **421 / 536** | **421 / 534** | yes |
| 108 | 10 | 714 / 918 | 714 / 917 | yes |

The earlier table (commit be58fa1, a different shared host) had 256 atoms at S = 2 in 944 ms wall p50; this host is slower
per request even at a low load (CPU time 1415 ms vs 919 ms then), so the two runs are not a like-for-like latency comparison.

**Honest result:** on this host no setting meets 1 s per request at 256 atoms; about 100 atoms fit at every S up to 10.
Moving the default from S = 2 to S = 4 costs +518 ms p50 (+37%) at 256 atoms and +98 ms (+30%) at 108 atoms.

## Accuracy of fewer sampling steps

One step, same noise, compared with S = 10 (relative RMS of the predicted displacement dx and velocity v, mean of 5 noise seeds):

| S | dx | v |
|---|---|---|
| 1 | 0.81% | 1.00% |
| 2 | 0.81% | 0.83% |
| 4 | 0.45% | 0.36% |

The frame-split path matches `EquiTraj.predict` exactly (max abs diff 0.0).

100-step rollouts from the bundled context, 3 seeds, no thermostat (reference temperature 94.9 K), no crash in any run:

| S | second-half T (K), per seed | mean T (K) | T error | RDF first peak position error (Å) | RDF first peak height error |
|---|---|---|---|---|---|
| 1 | 112.3 / 113.7 / 114.7 | 113.6 | +19.7% | 0.037 | 2.7% |
| 2 | 106.0 / 106.4 / 107.0 | 106.4 | +12.2% | 0.026 | 2.1% |
| **4** | **96.2 / 97.7 / 95.9** | **96.6** | **+1.8%** | **0.039** | **1.5%** |
| 10 | 93.3 / 95.8 / 94.3 | 94.5 | −0.5% | 0.038 | 1.6% |

- With the v0 attention the model tracks the reference temperature at S = 10. The few-step sampler runs **hot**:
  S = 2 is 11.7% to 12.7% hot on every seed and S = 1 is 20% hot. The old claim that the model cools to about 63 K at every S
  (and that the cooling was "a property of the v0 model") came from a run of this checkpoint with the wrong (v1) attention; it is withdrawn.
- S = 4 is the smallest S that stays within 5% on all 3 seeds (+1.0% to +3.0%), so it is now the API default
  (`equitraj/api.py`, `DEFAULT_SAMPLING_STEPS`). Callers can still pass `sampling_steps=2` (or 1) for lower latency,
  knowing that it runs hot. A distilled few-step student (#64) is the longer-term fix.
- With the optional CSVR thermostat at 95 K (`thermostat_K=95`, 3 seeds): S = 2 gives 97.8 K, RDF peak position error 0.016 Å,
  height error 2.6%; S = 1 gives 99.2 K, 0.035 Å, 3.4% (`bench_csvr95_s*.json`). The thermostat pulls T toward its target, so these are not model-only numbers.
- 100 steps (5 ps) from one context is a short check of the sampler, not the v0 protocol (15 rollouts x 10^4 steps).

## Where the time goes

One 256-atom S = 2 request, timed per stage (10 requests, load about 18, 1223 ms total). This breakdown is from the
earlier run (commit be58fa1) and was not re-measured; the denoiser share grows with S (about twice as large at S = 4):

| Stage | ms | share |
|---|---|---|
| spatial blocks (2 blocks x 3 frames) | 551 | 45% |
| denoiser (2 sampling steps) | 399 | 33% |
| fusion blocks | 189 | 15% |
| embed, temporal, neighbor graph | 79 | 6% |

## Options to get 256 atoms under 1 s at p95

1. **Cache frames across a rollout.** Two of the three context frames in step t+1 were already encoded in step t.
   A session that keeps the per-frame spatial output would cut the spatial cost by about two thirds (about 350 ms here). Exact, no accuracy cost.
2. **int8 dynamic quantization** of the linear layers in the spatial and denoiser blocks; needs an equivariance and rollout check before use.
3. **A smaller distilled checkpoint** (fewer channels or blocks); needs new training and a new argon evaluation.
4. **ONNX / TorchScript export** of the per-frame blocks to cut Python overhead; gain not measured.
5. **S = 1 or 2** are faster (1160 / 1415 ms p50 here) but run 20% / 12% hot over 100 steps.
6. A faster or dedicated core: on this host even S = 1 needs 1159 ms CPU time p50 at 256 atoms.

## Reproduce

```bash
# rollouts, one process per S (can run in parallel; the parts only need their rollout block)
for s in 1 2 4 10; do
  python scripts/bench_api.py --sampling-steps $s --reps 1 --one-step-seeds 1 --out results/cpu_api/parts/rollouts_S$s.json
done
# latency and one-step accuracy on 1 thread, merging the rollout parts
python scripts/bench_api.py --rollouts-from results/cpu_api/parts/rollouts_S{1,2,4,10}.json --out results/cpu_api/bench.json
# CSVR at 95 K
python scripts/bench_api.py --sampling-steps 2 --reps 3 --one-step-seeds 1 --thermostat-K 95 --out results/cpu_api/bench_csvr95_s2.json
python scripts/bench_api.py --sampling-steps 1 --reps 3 --one-step-seeds 1 --thermostat-K 95 --out results/cpu_api/bench_csvr95_s1.json
```
