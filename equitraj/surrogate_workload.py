"""Workload factories for profiling batched argon surrogate rollouts with YLM/scripts/profile_gpu.py.

Exposes two `pkg.module:factory` entrypoints matching `YLM/scripts/profile_gpu.py`'s
`load_workload(spec, torch, device, dtype)` contract:
  - `equitraj.surrogate_workload:make_baseline_workload`
        Unoptimized batched N-start argon surrogate rollout + v0 gate:
        FrameSplitPredictor loop, dense (E, S, S) Wigner-D matrices, no SH/RBF/envelope
        or sliding-frame spatial caching, no torch.compile.
  - `equitraj.surrogate_workload:make_optimized_workload`
        Optimized batched N-start argon surrogate rollout + v0 gate:
        FastRollout with Verlet neighbor list reuse, precomputed spherical harmonics (`sh_m0`)
        and block-compact Wigner-D (`D_1, D_2`), cached RBF/envelope, sliding-window spatial
        feature reuse across autoregressive steps, fused `+-m` SO(2) GEMMs, and optional
        compiled denoiser while keeping FP32 on equivariance- and force-critical paths.

Environment overrides (optional):
  WIGNERFLOW_PROFILE_BATCH          batch size N of parallel argon rollouts (default: 16)
  WIGNERFLOW_PROFILE_ROLLOUT_STEPS  rollout steps per reward call (default: 10)
  WIGNERFLOW_PROFILE_SAMPLING_STEPS flow integration steps per rollout step (default: 2)
  WIGNERFLOW_PROFILE_CKPT           checkpoint path (default: checkpoints/argon_flow_v0.pt)
  WIGNERFLOW_PROFILE_COMPILE        '1' (default for optimized on CUDA) or '0'
"""

from contextlib import contextmanager
import importlib.util
import os
from pathlib import Path
import sys

from equitraj import so3
from equitraj.api import FrameSplitPredictor
from equitraj.fast import FastRollout
from equitraj.rollout import rollout

ROOT = Path(__file__).resolve().parents[1]


def _load_wignerflow_surrogate_query():
    """Load WignerFlow's lab/surrogate_query.py by file path to avoid colliding with YLM's `lab` package."""
    mod_name = "_wignerflow_lab_surrogate_query"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, ROOT / "lab" / "surrogate_query.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


sq = _load_wignerflow_surrogate_query()


@contextmanager
def _nvtx(torch_mod, name: str, enabled: bool):
    if enabled:
        torch_mod.cuda.nvtx.range_push(name)
    try:
        yield
    finally:
        if enabled:
            torch_mod.cuda.nvtx.range_pop()


def _estimate_rollout_flops(
    *,
    batch_size: int,
    n_atoms: int,
    avg_edges_per_frame: int,
    k_frames: int,
    n_rollout_steps: int,
    sampling_steps: int,
    channels: int,
    lmax: int,
    sliding_cache: bool,
    compact_wigner: bool,
) -> float:
    """Analytical dense-equivalent FLOP estimate for one batched N-start rollout call."""
    c = channels
    s = (lmax + 1) ** 2
    e_frame = batch_size * avg_edges_per_frame
    n_nodes = batch_size * n_atoms

    # Per Block FLOPs on (N_nodes, E_edges):
    # radial MLP: 2 * E * (32*64 + 64 * (lmax+1)*2c)
    rad_flops = 2.0 * (32 * 64 + 64 * (lmax + 1) * 2 * c)
    # Wigner rotations (in: 2c, out: c): dense 2*S^2 vs compact 2*sum_{l>=1}(2l+1)^2
    rot_elems = sum((2 * l + 1) ** 2 for l in range(1, lmax + 1)) if compact_wigner else (s * s)
    wigner_flops = 2.0 * rot_elems * (2 * c + c)
    # SO2_1 (2c->c) + SO2_2 (c->c): m=0 (lmax+1), and +-m for m=1..lmax
    so2_pairs = (lmax + 1) ** 2 + 2 * sum((lmax + 1 - m) ** 2 for m in range(1, lmax + 1))
    so2_flops = 2.0 * so2_pairs * (2 * c * c + c * c)
    # logits MLP: 2 * E * (c*c + c*8) + gate: 2 * E * (c * lmax * c)
    edge_misc = 2.0 * (c * c + c * 8 + c * lmax * c)
    per_edge_block = rad_flops + wigner_flops + so2_flops + edge_misc

    # Node out + FF (EquivariantLinear c->c, c->2c, 2c->c across l=0..lmax + FF gate)
    per_node_block = 2.0 * ((lmax + 1) * (c * c + 2 * c * c + 2 * c * c) + 2 * c * lmax * 2 * c)

    spatial_frames_first = k_frames
    spatial_frames_later = 2 if sliding_cache else k_frames
    total = 0.0
    for r_step in range(n_rollout_steps):
        sf = spatial_frames_first if r_step == 0 else spatial_frames_later
        # 2 spatial blocks on sf frames + 2 fusion blocks on 1 frame + 2*sampling_steps denoiser blocks on 1 frame
        n_edge_blocks = 2 * sf + 2 + 2 * sampling_steps
        total += n_edge_blocks * (e_frame * per_edge_block + n_nodes * per_node_block)
    return float(total)


class _UnoptimizedBaselinePredictor:
    """Reference pre-optimization predictor: FrameSplit loop + dense (E, S, S) Wigner + no radial/SH cache."""

    def __init__(self, model, torch_mod, use_nvtx: bool):
        self.model = model
        self.fsp = FrameSplitPredictor(model)
        self._torch = torch_mod
        self._nvtx_on = use_nvtx

    def _dense_only_graph(self, pos_f, box):
        from equitraj.neighbors import brute_force

        n = pos_f.shape[1]
        srcs, dsts, vecs = [], [], []
        for f in range(pos_f.shape[0]):
            s, d, v = brute_force(pos_f[f], None if box is None else box[f], self.model.cutoff)
            srcs.append(s + f * n)
            dsts.append(d + f * n)
            vecs.append(v)
        src, dst, vec = self._torch.cat(srcs), self._torch.cat(dsts), self._torch.cat(vecs)
        return {
            "src": src,
            "dst": dst,
            "vec": vec,
            "dist": self._torch.linalg.norm(vec, dim=-1),
            "wigner": so3.edge_wigner(vec, self.model.lmax),
            "_disable_radial_cache": True,
        }

    def predict(self, pos, vel, types, box, masses, noise=None, n_steps=2):
        from equitraj.model import remove_com

        m = self.model
        b, k, n, _ = pos.shape
        tb = types.repeat(b)
        disp = self._torch.zeros_like(pos)
        disp[:, 1:] = pos[:, 1:] - pos[:, :-1]
        frames = []
        graph = None
        for f in range(k):
            with _nvtx(self._torch, f"neighbor_and_dense_wigner_f{f}", self._nvtx_on):
                graph = self._dense_only_graph(pos[:, f], box)
            with _nvtx(self._torch, f"spatial_encode_f{f}", self._nvtx_on):
                vf = vel[:, f].reshape(b * n, 3) / m.v_std[tb][:, None]
                df = disp[:, f].reshape(b * n, 3) / m.dx_std[tb][:, None]
                x = m.embed(tb, vf, df, graph, b * n)
                for blk in m.spatial:
                    x = blk(x, graph)
                frames.append(x.view(b, n, *x.shape[1:]))
        with _nvtx(self._torch, "temporal_and_fusion", self._nvtx_on):
            cond = m.temporal(self._torch.stack(frames, dim=1)).reshape(b * n, *frames[0].shape[2:])
            for blk in m.fusion:
                cond = blk(cond, graph)
        with _nvtx(self._torch, "flow_denoiser", self._nvtx_on):
            y = m.com_free_noise(b, types, masses, like=cond) if noise is None else noise
            dt = 1.0 / n_steps
            for i in range(n_steps):
                tau0 = self._torch.full((b * n,), i * dt, dtype=cond.dtype, device=cond.device)
                y = y + dt * m.denoiser(cond, graph, y, tau0)
        dx, vn = m.y_to_targets(y, types, vel[:, -1], masses=masses)
        dx, vn = remove_com(dx, masses), remove_com(vn, masses)
        return dx, vn


def _build_common_setup(torch_mod, device, *, optimized: bool):
    batch_size = int(os.environ.get("WIGNERFLOW_PROFILE_BATCH", "16"))
    n_rollout_steps = int(os.environ.get("WIGNERFLOW_PROFILE_ROLLOUT_STEPS", "10"))
    sampling_steps = int(os.environ.get("WIGNERFLOW_PROFILE_SAMPLING_STEPS", "2"))
    ckpt_env = os.environ.get("WIGNERFLOW_PROFILE_CKPT")
    ckpt_path = Path(ckpt_env) if ckpt_env else (ROOT / sq.REGISTRY["argon"]["checkpoint"])
    compile_env = os.environ.get("WIGNERFLOW_PROFILE_COMPILE")
    use_compile = (device.type == "cuda") if compile_env is None else (compile_env == "1")

    model, ck = sq.load_release(ckpt_path, str(device))
    demo, ref = ck["demo"], ck["reference"]
    t_ref = float(ref["T_K"])
    t_min = t_ref / 3.0
    pos_b = demo["pos"][None].expand(batch_size, *demo["pos"].shape).contiguous().to(device)
    vel_b = demo["vel"][None].expand(batch_size, *demo["vel"].shape).contiguous().to(device)
    box_b = None if demo["box"] is None else demo["box"][None].expand(batch_size, 3, 3).contiguous().to(device)
    types = ck["types"].to(device)
    masses = ck["masses"].to(device)

    # Count actual initial edges per frame for calibrated FLOP accounting.
    from equitraj.neighbors import brute_force

    s0, _, _ = brute_force(demo["pos"][-1], demo["box"], model.cutoff)
    avg_edges = int(s0.numel())
    use_nvtx = device.type == "cuda"

    if optimized:
        precision = "bf16" if os.environ.get("WIGNERFLOW_PROFILE_PRECISION") == "bf16" else "fp32"
        fast_pred = FastRollout(
            model,
            sampling_steps=sampling_steps,
            precision=precision,
            neighbor="verlet",
            compile=bool(use_compile),
            precompute_sh_cg=True,
            sliding_spatial_cache=True,
        )

        def step():
            fast_pred.reset_caches()
            gen = torch_mod.Generator(device=device).manual_seed(0)
            with _nvtx(torch_mod, "batched_surrogate_optimized", use_nvtx):
                out = rollout(
                    model,
                    pos_b,
                    vel_b,
                    types,
                    box_b,
                    masses,
                    n_rollout_steps,
                    sampling_steps=sampling_steps,
                    check_every=n_rollout_steps,
                    save_every=n_rollout_steps,
                    t_max=3.0 * t_ref,
                    t_min=t_min,
                    predictor=fast_pred,
                    generator=gen,
                )
            with _nvtx(torch_mod, "v0_gate_verdict", use_nvtx):
                last_verdicts = []
                for bi in range(batch_size):
                    rep = sq._format_rollout_report(
                        {
                            "system": "argon",
                            "n_steps": n_rollout_steps,
                            "sampling_steps": sampling_steps,
                            "attention_version": model.attention_version,
                        },
                        ck,
                        out["positions"][:, bi],
                        out["velocities"][:, bi],
                        int(out["crash_step"][bi]),
                        out["diagnostics"]["crash_reason"][bi] if int(out["crash_step"][bi]) >= 0 else None,
                        out["wall_s"],
                        batch_size=batch_size,
                        model=model,
                        t_min=t_min,
                    )
                    last_verdicts.append(rep["gate_verdict"]["passed"])
            step.last_gate_pass_count = sum(last_verdicts)
            step.last_total = batch_size

    else:
        base_pred = _UnoptimizedBaselinePredictor(model, torch_mod, use_nvtx)

        def step():
            gen = torch_mod.Generator(device=device).manual_seed(0)
            with _nvtx(torch_mod, "batched_surrogate_baseline", use_nvtx):
                out = rollout(
                    model,
                    pos_b,
                    vel_b,
                    types,
                    box_b,
                    masses,
                    n_rollout_steps,
                    sampling_steps=sampling_steps,
                    check_every=1,
                    save_every=1,
                    t_max=3.0 * t_ref,
                    t_min=t_min,
                    predictor=base_pred,
                    generator=gen,
                )
            with _nvtx(torch_mod, "v0_gate_verdict", use_nvtx):
                last_verdicts = []
                for bi in range(batch_size):
                    rep = sq._format_rollout_report(
                        {
                            "system": "argon",
                            "n_steps": n_rollout_steps,
                            "sampling_steps": sampling_steps,
                            "attention_version": model.attention_version,
                        },
                        ck,
                        out["positions"][:, bi],
                        out["velocities"][:, bi],
                        int(out["crash_step"][bi]),
                        out["diagnostics"]["crash_reason"][bi] if int(out["crash_step"][bi]) >= 0 else None,
                        out["wall_s"],
                        batch_size=batch_size,
                        model=model,
                        t_min=t_min,
                    )
                    last_verdicts.append(rep["gate_verdict"]["passed"])
            step.last_gate_pass_count = sum(last_verdicts)
            step.last_total = batch_size

    flops = _estimate_rollout_flops(
        batch_size=batch_size,
        n_atoms=int(len(ck["types"])),
        avg_edges_per_frame=avg_edges,
        k_frames=int(ck["k"]),
        n_rollout_steps=n_rollout_steps,
        sampling_steps=sampling_steps,
        channels=int(model.c),
        lmax=int(model.lmax),
        sliding_cache=optimized,
        compact_wigner=optimized,
    )
    return {
        "step": step,
        "items_per_step": batch_size,
        "flops_per_step": flops,
        "bytes_per_step": None,
    }


def make_baseline_workload(torch, device, dtype):
    """YLM profile_gpu.py factory for pre-optimization batched argon surrogate rollouts."""
    _ = dtype  # Equivariance-critical paths run in float32.
    return _build_common_setup(torch, device, optimized=False)


def make_optimized_workload(torch, device, dtype):
    """YLM profile_gpu.py factory for SH/Wigner-cached + sliding-frame batched surrogate rollouts."""
    _ = dtype
    return _build_common_setup(torch, device, optimized=True)
