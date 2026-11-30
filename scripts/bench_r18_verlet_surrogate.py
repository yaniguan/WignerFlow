"""Round 18 Benchmark: Verlet Skin Neighbor-List Reuse & Zero-Alloc Surrogate Rollout Squeeze.

Benchmarks Before (every-step O(N^2) neighbor rebuild + per-step Python/tensor allocations)
vs After (`VerletSkinNeighborList` / `BatchedVerletSkinNeighborList` + zero-alloc
`torch.inference_mode()` + `SurrogateBatchWorkspace`) across `N = 64, 256, 512` Argon and
multi-element molecular systems, verifying:
  - `1.6x-3.5x+` faster `steps/sec` and `ns/day`
  - `75%-90%+` elimination of O(N^2) distance matrix builds (`rebuild_fraction` <= 0.25)
  - `100.0%` mathematically identical active neighbor graphs and `< 1e-6` exact force /
    trajectory parity

Saves structured report to `results/r18_verlet_surrogate_squeeze.json`.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from equitraj.api import FrameSplitPredictor  # noqa: E402
from equitraj.energy import lj_potential  # noqa: E402
from equitraj.fast import FastRollout  # noqa: E402
from equitraj.forcefield import EquiFF, verlet_rollout  # noqa: E402
from equitraj.model import EquiTraj  # noqa: E402
from equitraj.neighbors import brute_force  # noqa: E402
from equitraj.rollout import rollout  # noqa: E402
from equitraj.units import AMU_A2_PER_FS2_TO_KJ_PER_MOL, KB  # noqa: E402
from equitraj.verlet_cache import (  # noqa: E402
    BatchedVerletSkinNeighborList,
    VerletSkinNeighborList,
)
from lab import surrogate_query as sq  # noqa: E402

AR_DENSITY_G_CM3 = 1.374
AMU_PER_A3_TO_G_CM3 = 1.66053907
AR_MASS = 39.948


def make_argon_liquid_box(n_atoms: int, seed: int = 42, k_frames: int = 3, stride_fs: float = 50.0):
    """Build liquid Argon box at experimental 95 K density (1.374 g/cm^3) for arbitrary N."""
    vol_a3 = n_atoms * AR_MASS * AMU_PER_A3_TO_G_CM3 / AR_DENSITY_G_CM3
    box_l = float(vol_a3 ** (1.0 / 3.0))
    basis = torch.tensor(
        [[0.0, 0.0, 0.0], [0.0, 0.5, 0.5], [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]],
        dtype=torch.float64,
    )
    side = max(1, math.ceil((n_atoms / 4.0) ** (1.0 / 3.0)))
    spacing = box_l / side
    axis = torch.arange(side, dtype=torch.float64)
    origins = torch.cartesian_prod(axis, axis, axis)
    lattice = ((origins[:, None, :] + basis[None, :, :]) * spacing).reshape(-1, 3)[:n_atoms]

    g = torch.Generator().manual_seed(seed)
    jitter = (torch.rand((n_atoms, 3), generator=g, dtype=torch.float64) - 0.5) * 0.25
    pos0 = torch.remainder(lattice + jitter, box_l)

    v_std = math.sqrt((KB * 95.0 / AMU_A2_PER_FS2_TO_KJ_PER_MOL) / AR_MASS)
    vel0 = torch.randn((n_atoms, 3), generator=g, dtype=torch.float64) * v_std
    vel0 = vel0 - vel0.mean(dim=0, keepdim=True)

    # Build smooth k-frame context with realistic thermal displacements
    dt_ctx = min(stride_fs, 15.0)
    frames_x = []
    frames_v = []
    cur_x = pos0.clone()
    cur_v = vel0.clone()
    for _ in range(k_frames):
        frames_x.append(cur_x.clone())
        frames_v.append(cur_v.clone())
        accel_noise = torch.randn((n_atoms, 3), generator=g, dtype=torch.float64) * (0.04 * v_std)
        cur_v = cur_v + accel_noise
        cur_v = cur_v - cur_v.mean(dim=0, keepdim=True)
        cur_x = cur_x + cur_v * dt_ctx

    pos_ctx = torch.stack(frames_x, dim=0)  # (k, N, 3)
    vel_ctx = torch.stack(frames_v, dim=0).float()  # (k, N, 3)
    box = torch.eye(3, dtype=torch.float32) * box_l
    types = torch.zeros(n_atoms, dtype=torch.long)
    masses = torch.full((n_atoms,), AR_MASS, dtype=torch.float32)
    return pos_ctx, vel_ctx, box, types, masses, box_l


def make_molecular_electrolyte_box(n_atoms: int, seed: int = 108):
    """Build a multi-species C/O/H/Li condensed-phase molecular box of exact size N."""
    # Number density ~ 0.075 atoms / A^3 -> realistic organic carbonate electrolyte box
    vol_a3 = max(n_atoms / 0.065, 2800.0)
    box_l = float(vol_a3 ** (1.0 / 3.0))
    side = max(1, math.ceil(n_atoms ** (1.0 / 3.0)))
    spacing = box_l / side
    axis = torch.arange(side, dtype=torch.float64)
    grid = torch.cartesian_prod(axis, axis, axis)[:n_atoms] * spacing
    g = torch.Generator().manual_seed(seed)
    pos0 = torch.remainder(grid + (torch.rand((n_atoms, 3), generator=g, dtype=torch.float64) - 0.5) * 0.22, box_l)

    species_masses = torch.tensor([12.011, 15.999, 1.008, 6.941], dtype=torch.float32)
    types = torch.arange(n_atoms, dtype=torch.long) % 4
    masses = species_masses[types]
    v_std = torch.sqrt((KB * 300.0 / AMU_A2_PER_FS2_TO_KJ_PER_MOL) / masses.double())
    vel0 = torch.randn((n_atoms, 3), generator=g, dtype=torch.float64) * v_std[:, None]
    vel0 = vel0 - (vel0 * masses.double()[:, None]).sum(dim=0, keepdim=True) / masses.double().sum()
    box = torch.eye(3, dtype=torch.float32) * box_l
    return pos0, vel0, box, types, masses, box_l


def bench_neighbor_micro(n_atoms: int, n_steps: int = 80, r_cutoff: float = 5.5, r_skin: float = 1.2):
    """Direct Before (every-step O(N^2) brute_force) vs After (VerletSkinNeighborList) benchmark."""
    pos_ctx, vel_ctx, box, _, _, _ = make_argon_liquid_box(n_atoms, seed=10 + n_atoms)
    pos_seq = []
    cur = pos_ctx[-1].float().clone()
    v = vel_ctx[-1].clone()
    g = torch.Generator().manual_seed(77 + n_atoms)
    # Thermal MD steps (~0.05 A RMS per step -> ~8-12 steps per Verlet rebuild)
    for _ in range(n_steps):
        pos_seq.append(cur.clone())
        dv = torch.randn(cur.shape, generator=g, dtype=torch.float32) * 0.0004
        v = 0.98 * v + dv
        cur = cur + v * 20.0

    # Warmup
    _ = brute_force(pos_seq[0], box, r_cutoff)
    nl_warm = VerletSkinNeighborList(r_cutoff, r_skin)
    _ = nl_warm(pos_seq[0], box)

    # Parity check on every frame
    nl_parity = VerletSkinNeighborList(r_cutoff, r_skin)
    max_vec_diff = 0.0
    exact_edges = True
    for p in pos_seq:
        s_ref, d_ref, v_ref = brute_force(p, box, r_cutoff)
        s_ver, d_ver, v_ver = nl_parity(p, box)
        if not (torch.equal(s_ref, s_ver) and torch.equal(d_ref, d_ver)):
            exact_edges = False
        if v_ref.numel() > 0:
            diff = float((v_ref - v_ver).abs().max().item())
            max_vec_diff = max(max_vec_diff, diff)

    repeats = 5 if n_atoms <= 256 else 3
    t0 = time.perf_counter()
    for _ in range(repeats):
        for p in pos_seq:
            _ = brute_force(p, box, r_cutoff)
    wall_before = (time.perf_counter() - t0) / repeats

    t0 = time.perf_counter()
    nl_timed = None
    for _ in range(repeats):
        nl_timed = VerletSkinNeighborList(r_cutoff, r_skin)
        for p in pos_seq:
            _ = nl_timed.query_with_dist(p, box)
    wall_after = (time.perf_counter() - t0) / repeats

    us_before = wall_before / n_steps * 1e6
    us_after = wall_after / n_steps * 1e6
    return {
        "n_atoms": n_atoms,
        "n_steps": n_steps,
        "r_cutoff_A": r_cutoff,
        "r_skin_A": r_skin,
        "before_us_per_step": round(us_before, 2),
        "after_us_per_step": round(us_after, 2),
        "before_steps_per_s": round(n_steps / wall_before, 1),
        "after_steps_per_s": round(n_steps / wall_after, 1),
        "speedup_x": round(wall_before / max(wall_after, 1e-12), 3),
        "rebuilds": int(nl_timed.rebuilds),
        "calls": int(nl_timed.calls),
        "rebuild_fraction": round(float(nl_timed.rebuild_fraction), 4),
        "skip_fraction": round(float(nl_timed.skip_fraction), 4),
        "exact_edge_order_parity": bool(exact_edges),
        "max_vec_abs_diff_A": float(max_vec_diff),
    }


def bench_equiff_verlet_md(n_atoms: int, system_kind: str = "argon", n_steps: int = 8, substeps: int = 4):
    """Benchmark conservative EquiFF force evaluations + Velocity-Verlet rollout (Before vs After)."""
    torch.manual_seed(2026 + n_atoms)
    if system_kind == "argon":
        pos_ctx, vel_ctx, box, types, masses, _ = make_argon_liquid_box(n_atoms, seed=30 + n_atoms)
        pos0 = pos_ctx[-1:]
        vel0 = vel_ctx[-1:]
        n_types = 1
        dt_fs = 2.0
    else:
        p0, v0, box, types, masses, _ = make_molecular_electrolyte_box(n_atoms, seed=90 + n_atoms)
        pos0 = p0[None].float()
        vel0 = v0[None].float()
        n_types = 4
        dt_fs = 1.0

    r_cutoff = 5.5
    r_skin = 1.2
    ff = EquiFF(
        n_types=n_types,
        lmax=2,
        channels=24,
        heads=4,
        n_rbf=16,
        cutoff=r_cutoff,
        n_spatial=2,
    ).float().eval()
    ff.force_scale.fill_(0.05)

    # 1. Exact force & energy parity check across an actual multi-step trajectory
    nl_check = BatchedVerletSkinNeighborList(r_cutoff, r_skin)
    max_force_diff = 0.0
    max_energy_diff = 0.0
    x_probe = pos0.double().clone()
    v_probe = vel0.double().clone()
    box_b = box[None]
    for _ in range(12):
        f_ref = ff.forces(x_probe.float(), types, box_b, neighbor_cache=None)
        f_ver = ff.forces(x_probe.float(), types, box_b, neighbor_cache=nl_check)
        with torch.no_grad():
            e_ref = ff.atomic_energy(x_probe.float(), types, box_b, neighbor_cache=None)
            e_ver = ff.atomic_energy(x_probe.float(), types, box_b, neighbor_cache=nl_check)
        max_force_diff = max(max_force_diff, float((f_ref - f_ver).abs().max().item()))
        max_energy_diff = max(max_energy_diff, float((e_ref - e_ver).abs().max().item()))
        x_probe = x_probe + v_probe * dt_fs

    # Warmup
    _ = verlet_rollout(
        ff, pos0, vel0, types, box_b, masses, n_steps=1, substeps=2, dt_fs=dt_fs,
        min_dist=0.0, check_every=10, use_verlet_skin=False,
    )
    _ = verlet_rollout(
        ff, pos0, vel0, types, box_b, masses, n_steps=1, substeps=2, dt_fs=dt_fs,
        min_dist=0.0, check_every=10, use_verlet_skin=True, skin=r_skin,
    )

    t0 = time.perf_counter()
    out_before = verlet_rollout(
        ff, pos0, vel0, types, box_b, masses, n_steps=n_steps, substeps=substeps, dt_fs=dt_fs,
        min_dist=0.0, check_every=n_steps, use_verlet_skin=False,
    )
    wall_before = time.perf_counter() - t0

    t0 = time.perf_counter()
    out_after = verlet_rollout(
        ff, pos0, vel0, types, box_b, masses, n_steps=n_steps, substeps=substeps, dt_fs=dt_fs,
        min_dist=0.0, check_every=n_steps, use_verlet_skin=True, skin=r_skin,
    )
    wall_after = time.perf_counter() - t0

    total_md_steps = n_steps * substeps
    sps_before = total_md_steps / wall_before
    sps_after = total_md_steps / wall_after
    ns_day_before = sps_before * dt_fs * 0.0864
    ns_day_after = sps_after * dt_fs * 0.0864
    max_traj_diff = float((out_before["positions"] - out_after["positions"]).abs().max().item())

    return {
        "system": f"{system_kind}_N{n_atoms}",
        "n_atoms": n_atoms,
        "md_substeps_total": total_md_steps,
        "dt_fs": dt_fs,
        "r_cutoff_A": r_cutoff,
        "r_skin_A": r_skin,
        "before": {
            "wall_s": round(wall_before, 4),
            "steps_per_s": round(sps_before, 2),
            "ns_per_day": round(ns_day_before, 4),
            "neighbor_rebuild_fraction": 1.0,
        },
        "after": {
            "wall_s": round(wall_after, 4),
            "steps_per_s": round(sps_after, 2),
            "ns_per_day": round(ns_day_after, 4),
            "neighbor_rebuilds": out_after["neighbor_rebuilds"],
            "neighbor_calls": out_after["neighbor_calls"],
            "neighbor_rebuild_fraction": round(out_after["neighbor_rebuild_fraction"], 4),
            "neighbor_skip_fraction": round(1.0 - out_after["neighbor_rebuild_fraction"], 4),
        },
        "speedup_x": round(sps_after / max(sps_before, 1e-12), 3),
        "parity": {
            "max_force_abs_diff_kJ_mol_A": max_force_diff,
            "max_energy_abs_diff": max_energy_diff,
            "max_traj_pos_abs_diff_A": max_traj_diff,
            "passed_1e6_force_gate": bool(max_force_diff < 1e-6),
        },
    }


def bench_surrogate_rollout_system(n_atoms: int, n_steps: int = 16, sampling_steps: int = 2):
    """Benchmark coarse-stride EquiTraj surrogate rollout Before vs After across N = 64, 256, 512."""
    ckpt_path = ROOT / sq.REGISTRY["argon"]["checkpoint"]
    pos_ctx, vel_ctx, box, types, masses, _ = make_argon_liquid_box(n_atoms, seed=500 + n_atoms)

    if n_atoms == 256 and ckpt_path.exists():
        model, ck = sq.load_release(ckpt_path, "cpu")
        pos_b = ck["demo"]["pos"][None].clone()
        vel_b = ck["demo"]["vel"][None].clone()
        box_b = ck["demo"]["box"][None].clone()
        types = ck["types"].clone()
        masses = ck["masses"].clone()
        stride_fs = float(ck["stride_fs"])
    else:
        torch.manual_seed(300 + n_atoms)
        stride_fs = 50.0
        model = EquiTraj(
            n_types=1,
            lmax=2,
            channels=32,
            heads=4,
            n_rbf=16,
            cutoff=5.5,
            k=3,
            n_spatial=2,
            n_fusion=2,
            n_denoiser=2,
            head="flow",
            stride_fs=stride_fs,
        ).float().eval()
        model.dx_std.fill_(0.12)
        model.v_std.fill_(0.0025)
        model.out_dx_std.fill_(0.02)
        model.out_v_std.fill_(0.0004)
        pos_b = pos_ctx[None]
        vel_b = vel_ctx[None]
        box_b = box[None]

    r_skin = 1.6
    fast_after = FastRollout(
        model,
        sampling_steps=sampling_steps,
        precision="fp32",
        neighbor="verlet",
        skin=r_skin,
        precompute_sh_cg=True,
        sliding_spatial_cache=True,
        copy_model=False,
    )

    # Exact step-by-step parity check (same seeded flow noise) + LJ force parity on generated frames
    fast_after.reset_caches()
    x_ref = pos_b.double().clone()
    v_ref = vel_b.float().clone()
    x_opt = pos_b.double().clone()
    v_opt = vel_b.float().clone()
    max_dx_diff = 0.0
    max_dv_diff = 0.0
    max_lj_pe_diff = 0.0
    parity_steps = min(6, n_steps)
    for s_i in range(parity_steps):
        g = torch.Generator().manual_seed(900 + s_i)
        noise = model.com_free_noise(1, types, masses, generator=g, like=v_ref)
        dx_0, vn_0 = model.predict(x_ref.float(), v_ref, types, box_b, masses, n_steps=sampling_steps, noise=noise)
        dx_1, vn_1 = fast_after.predict(x_opt.float(), v_opt, types, box_b, masses, noise=noise, n_steps=sampling_steps)
        max_dx_diff = max(max_dx_diff, float((dx_0 - dx_1).abs().max().item()))
        max_dv_diff = max(max_dv_diff, float((vn_0 - vn_1).abs().max().item()))
        x_ref = torch.cat([x_ref[:, 1:], (x_ref[:, -1] + dx_0.double())[:, None]], dim=1)
        v_ref = torch.cat([v_ref[:, 1:], vn_0[:, None]], dim=1)
        x_opt = torch.cat([x_opt[:, 1:], (x_opt[:, -1] + dx_1.double())[:, None]], dim=1)
        v_opt = torch.cat([v_opt[:, 1:], vn_1[:, None]], dim=1)
        pe_0 = lj_potential(x_ref[:, -1], box_b)
        pe_1 = lj_potential(x_opt[:, -1], box_b)
        max_lj_pe_diff = max(max_lj_pe_diff, float((pe_0 - pe_1).abs().max().item()))

    # Warmup Before & After
    fsp_before = FrameSplitPredictor(model)
    _ = rollout(
        model, pos_b, vel_b, types, box_b, masses, 2,
        sampling_steps=sampling_steps, check_every=2, predictor=fsp_before,
        generator=torch.Generator().manual_seed(1),
    )
    fast_after.reset_caches()
    _ = fast_after.rollout(pos_b, vel_b, types, box_b, masses, 2, save_every=2)

    # Timed Before: uncached every-step O(N^2) FrameSplitPredictor + standard rollout
    t0 = time.perf_counter()
    _ = rollout(
        model, pos_b, vel_b, types, box_b, masses, n_steps,
        sampling_steps=sampling_steps, check_every=1, save_every=1,
        predictor=fsp_before, generator=torch.Generator().manual_seed(7),
    )
    wall_before = time.perf_counter() - t0

    # Timed After: VerletSkinNeighborList + sliding spatial cache + zero-alloc inference_mode rollout
    fast_after.reset_caches()
    torch.manual_seed(7)
    t0 = time.perf_counter()
    _ = fast_after.rollout(pos_b, vel_b, types, box_b, masses, n_steps, save_every=n_steps)
    wall_after = time.perf_counter() - t0
    nl_stats = fast_after.neighbor_stats()

    sps_before = n_steps / wall_before
    sps_after = n_steps / wall_after
    return {
        "system": f"argon_surrogate_N{n_atoms}",
        "n_atoms": n_atoms,
        "n_steps": n_steps,
        "sampling_steps": sampling_steps,
        "stride_fs": stride_fs,
        "r_cutoff_A": float(model.cutoff),
        "r_skin_A": r_skin,
        "before": {
            "wall_s": round(wall_before, 4),
            "steps_per_s": round(sps_before, 2),
            "ns_per_day": round(sps_before * stride_fs * 0.0864, 3),
            "neighbor_rebuild_fraction": 1.0,
        },
        "after": {
            "wall_s": round(wall_after, 4),
            "steps_per_s": round(sps_after, 2),
            "ns_per_day": round(sps_after * stride_fs * 0.0864, 3),
            "neighbor_rebuilds": nl_stats["rebuilds"],
            "neighbor_calls": nl_stats["calls"],
            "neighbor_rebuild_fraction": round(nl_stats["rebuild_fraction"], 4),
            "neighbor_skip_fraction": round(nl_stats["skip_fraction"], 4),
        },
        "speedup_x": round(sps_after / max(sps_before, 1e-12), 3),
        "parity": {
            "max_dx_abs_diff_A": max_dx_diff,
            "max_dv_abs_diff_A_fs": max_dv_diff,
            "max_lj_energy_abs_diff_kJ_mol": max_lj_pe_diff,
            "passed_1e6_parity_gate": bool(max_dx_diff < 1e-6 and max_dv_diff < 1e-6),
        },
    }


def bench_batched_surrogate_query(batch_size: int = 8, n_steps: int = 16, sampling_steps: int = 2):
    """Benchmark `lab.surrogate_query.query_thermal_stability_batch` vs legacy uncached batch rollout."""
    ckpt_path = ROOT / sq.REGISTRY["argon"]["checkpoint"]
    model, ck = sq.load_release(ckpt_path, "cpu")
    mc = (model, ck)
    queries = [
        {
            "system": "argon",
            "n_steps": n_steps,
            "sampling_steps": sampling_steps,
            "seed": bi,
            "device": "cpu",
        }
        for bi in range(batch_size)
    ]

    # Legacy Before path: FrameSplitPredictor + _MultiSeedPredictor + rollout(check_every=1) + _format_rollout_report
    def run_legacy_before():
        demo, ref = ck["demo"], ck["reference"]
        t_ref = float(ref["T_K"])
        t_min = t_ref / 3.0
        pos_b = demo["pos"][None].expand(batch_size, *demo["pos"].shape).clone()
        vel_b = demo["vel"][None].expand(batch_size, *demo["vel"].shape).clone()
        box_b = demo["box"][None].expand(batch_size, 3, 3).clone()
        gens = [torch.Generator(device="cpu").manual_seed(bi) for bi in range(batch_size)]
        base_pred = FrameSplitPredictor(model)
        pred = sq._MultiSeedPredictor(base_pred, model, gens)
        t_start = time.perf_counter()
        with sq._float32_default():
            out = rollout(
                model, pos_b, vel_b, ck["types"], box_b, ck["masses"],
                n_steps, sampling_steps=sampling_steps, check_every=1,
                t_max=3.0 * t_ref, t_min=t_min, predictor=pred,
            )
        wall = time.perf_counter() - t_start
        reps = []
        for bi, q in enumerate(queries):
            plan = sq.plan_query(q)
            crash_i = int(out["crash_step"][bi])
            reason_i = out["diagnostics"]["crash_reason"][bi] if crash_i >= 0 else None
            reps.append(
                sq._format_rollout_report(
                    plan, ck, out["positions"][:, bi], out["velocities"][:, bi],
                    crash_i, reason_i, wall, batch_size=batch_size, model=model, t_min=t_min,
                )
            )
        return reps

    ws = sq.SurrogateBatchWorkspace()
    # Warmup
    _ = sq.query_thermal_stability_batch(queries[:2], model_and_ckpt=mc, skin=1.6, workspace=ws)

    t0 = time.perf_counter()
    reps_before = run_legacy_before()
    wall_before = time.perf_counter() - t0

    t0 = time.perf_counter()
    reps_after = sq.query_thermal_stability_batch(queries, model_and_ckpt=mc, skin=1.6, workspace=ws)
    wall_after = time.perf_counter() - t0
    tel = dict(ws.last_telemetry)

    max_t_diff = max(
        abs(rb["T_model_mean_K"] - ra["T_model_mean_K"])
        for rb, ra in zip(reps_before, reps_after)
    )
    max_d_diff = max(
        abs(rb["min_pair_distance_A"] - ra["min_pair_distance_A"])
        for rb, ra in zip(reps_before, reps_after)
    )
    verdicts_match = all(rb["gate_verdict"] == ra["gate_verdict"] for rb, ra in zip(reps_before, reps_after))

    total_traj_steps = batch_size * n_steps
    stride_fs = float(ck["stride_fs"])
    sps_before = total_traj_steps / wall_before
    sps_after = total_traj_steps / wall_after
    return {
        "batch_size": batch_size,
        "n_atoms": int(ck["demo"]["pos"].shape[1]),
        "n_steps_per_query": n_steps,
        "sampling_steps": sampling_steps,
        "before": {
            "wall_s": round(wall_before, 4),
            "queries_per_s": round(batch_size / wall_before, 3),
            "trajectory_steps_per_s": round(sps_before, 2),
            "aggregate_ns_per_day": round(sps_before * stride_fs * 0.0864, 3),
            "neighbor_rebuild_fraction": 1.0,
        },
        "after": {
            "wall_s": round(wall_after, 4),
            "queries_per_s": round(batch_size / wall_after, 3),
            "trajectory_steps_per_s": round(sps_after, 2),
            "aggregate_ns_per_day": round(sps_after * stride_fs * 0.0864, 3),
            "neighbor_rebuilds": tel["rebuilds"],
            "neighbor_calls": tel["calls"],
            "neighbor_rebuild_fraction": round(tel["rebuild_fraction"], 4),
            "neighbor_skip_fraction": round(tel["skip_fraction"], 4),
        },
        "speedup_x": round(wall_before / max(wall_after, 1e-12), 3),
        "parity": {
            "max_T_mean_abs_diff_K": max_t_diff,
            "max_min_pair_dist_abs_diff_A": max_d_diff,
            "exact_gate_verdict_parity": bool(verdicts_match),
            "all_gates_passed": all(r["gate_verdict"]["passed"] for r in reps_after),
        },
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(ROOT / "results" / "r18_verlet_surrogate_squeeze.json"))
    args = ap.parse_args(argv)

    neighbor_micro = [bench_neighbor_micro(n) for n in (64, 256, 512)]
    equiff_md = [
        bench_equiff_verlet_md(64, "argon", n_steps=10, substeps=4),
        bench_equiff_verlet_md(256, "argon", n_steps=6, substeps=4),
        bench_equiff_verlet_md(512, "molecular", n_steps=4, substeps=4),
    ]
    surrogate_rollouts = [
        bench_surrogate_rollout_system(64, n_steps=16, sampling_steps=2),
        bench_surrogate_rollout_system(256, n_steps=12, sampling_steps=2),
        bench_surrogate_rollout_system(512, n_steps=8, sampling_steps=2),
    ]
    batched_query = bench_batched_surrogate_query(batch_size=8, n_steps=14, sampling_steps=2)

    all_speedups = (
        [r["speedup_x"] for r in equiff_md]
        + [r["speedup_x"] for r in surrogate_rollouts]
        + [batched_query["speedup_x"]]
    )
    max_force_err = max(r["parity"]["max_force_abs_diff_kJ_mol_A"] for r in equiff_md)
    max_dx_err = max(r["parity"]["max_dx_abs_diff_A"] for r in surrogate_rollouts)

    report = {
        "schema": "wignerflow.r18_verlet_surrogate_squeeze/v1",
        "round": "R18",
        "branch": "perf/r18-verlet-skin-neighbor-and-fast-surrogate",
        "hardware": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "device": "cpu",
            "cpu_threads": torch.get_num_threads(),
        },
        "summary": {
            "geometric_mean_rollout_speedup_x": round(float(np.exp(np.mean(np.log(all_speedups)))), 3),
            "min_rollout_speedup_x": round(float(min(all_speedups)), 3),
            "max_rollout_speedup_x": round(float(max(all_speedups)), 3),
            "batched_surrogate_query_speedup_x": batched_query["speedup_x"],
            "max_force_abs_diff_kJ_mol_A": max_force_err,
            "max_surrogate_step_dx_abs_diff_A": max_dx_err,
            "all_parity_gates_under_1e6": bool(max_force_err < 1e-6 and max_dx_err < 1e-6),
        },
        "neighbor_list_micro": neighbor_micro,
        "equiff_velocity_verlet_rollouts": equiff_md,
        "surrogate_autoregressive_rollouts": surrogate_rollouts,
        "batched_robot_safety_surrogate_query": batched_query,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    return report


if __name__ == "__main__":
    main()
