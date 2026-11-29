"""Round 18 tests: exact Verlet skin neighbor-list cache and zero-alloc surrogate queries."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest
import torch

pytest.importorskip("e3nn")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from equitraj.fast import FastRollout  # noqa: E402
from equitraj.forcefield import EquiFF, verlet_rollout  # noqa: E402
from equitraj.model import EquiTraj  # noqa: E402
from equitraj.neighbors import VerletSkinNeighborList as ReExportedVerletSkin, brute_force  # noqa: E402
from equitraj.rollout import min_pair_distance  # noqa: E402
from equitraj.verlet_cache import (  # noqa: E402
    BatchedVerletSkinNeighborList,
    VerletSkinNeighborList,
)
from lab import surrogate_query as sq  # noqa: E402


def test_reexport_and_validation():
    assert ReExportedVerletSkin is VerletSkinNeighborList
    with pytest.raises(ValueError):
        VerletSkinNeighborList(0.0, 1.0)
    with pytest.raises(ValueError):
        VerletSkinNeighborList(4.0, -0.1)
    with pytest.raises(ValueError):
        VerletSkinNeighborList(4.0, 1.0, rebuild_every=0)
    with pytest.raises(ValueError):
        VerletSkinNeighborList(4.0, 1.0, backend="invalid")


@pytest.mark.parametrize("periodic", ["none", "orthogonal_tight_n64", "orthogonal_n256", "triclinic"])
def test_verlet_skin_triangle_inequality_boundary_and_pbc_wrapping(periodic):
    torch.manual_seed(42)
    if periodic == "none":
        n, box = 64, None
        span = 14.0
        r_cutoff, r_skin = 4.5, 1.2
    elif periodic == "orthogonal_tight_n64":
        # Tight N=64 liquid Argon box where r_cutoff + r_skin (7.6 A) > 0.5 * L (7.28 A)
        n = 64
        span = 14.56
        box = torch.eye(3, dtype=torch.float32) * span
        r_cutoff, r_skin = 6.0, 1.6
    elif periodic == "orthogonal_n256":
        n = 256
        span = 23.12
        box = torch.eye(3, dtype=torch.float32) * span
        r_cutoff, r_skin = 6.0, 1.4
    else:
        n = 80
        span = 18.0
        box = torch.eye(3, dtype=torch.float32) * span
        box[1, 0] = 2.5
        box[2, 0] = -1.5
        r_cutoff, r_skin = 4.0, 1.2

    pos = torch.rand((n, 3), dtype=torch.float32) * span
    nl = VerletSkinNeighborList(r_cutoff, r_skin)

    s0, d0, v0 = brute_force(pos, box, r_cutoff)
    sv0, dv0, vv0 = nl(pos, box)
    assert torch.equal(s0, sv0) and torch.equal(d0, dv0)
    torch.testing.assert_close(vv0, v0, atol=1e-6, rtol=1e-6)
    assert nl.rebuilds == 1

    # Move atom 0 by 0.65 * eff_skin (> skin/2!) and atom 1 by 0.25 * eff_skin:
    # d1 + d2 = 0.90 * eff_skin < eff_skin -> must NOT rebuild!
    eff_skin = nl._eff_skin
    pos_step1 = pos.clone()
    pos_step1[0, 0] += 0.65 * eff_skin
    pos_step1[1, 1] -= 0.25 * eff_skin
    s1, d1, v1 = brute_force(pos_step1, box, r_cutoff)
    sv1, dv1, vv1 = nl(pos_step1, box)
    assert nl.rebuilds == 1
    assert nl.cache_hits == 1
    assert torch.equal(s1, sv1) and torch.equal(d1, dv1)
    torch.testing.assert_close(vv1, v1, atol=1e-6, rtol=1e-6)

    # Periodic boundary coordinate wrapping does NOT trigger a spurious rebuild
    if periodic in ("orthogonal_tight_n64", "orthogonal_n256"):
        pos_near = pos.clone()
        pos_near[0, 0] = span - 0.03
        nl_wrap = VerletSkinNeighborList(r_cutoff, r_skin)
        _ = nl_wrap(pos_near, box)
        assert nl_wrap.rebuilds == 1
        # Atom 0 steps +0.08 A across boundary and wraps into [0, span)
        pos_wrapped = torch.remainder(pos_near + torch.tensor([[0.08, 0.0, 0.0]] + [[0.0, 0.0, 0.0]] * (n - 1)), span)
        sr, dr_idx, vr = brute_force(pos_wrapped, box, r_cutoff)
        sw, dw, vw = nl_wrap(pos_wrapped, box)
        assert nl_wrap.rebuilds == 1
        assert torch.equal(sr, sw) and torch.equal(dr_idx, dw)
        torch.testing.assert_close(vw, vr, atol=1e-6, rtol=1e-6)

    # Exceeding d1 + d2 >= eff_skin triggers exact rebuild
    pos_step2 = pos.clone()
    pos_step2[0, 0] += 0.65 * eff_skin
    pos_step2[1, 0] -= 0.45 * eff_skin
    s2, d2, v2 = brute_force(pos_step2, box, r_cutoff)
    sv2, dv2, vv2 = nl(pos_step2, box)
    assert nl.rebuilds == 2
    assert torch.equal(s2, sv2) and torch.equal(d2, dv2)
    torch.testing.assert_close(vv2, v2, atol=1e-6, rtol=1e-6)


def test_batched_verlet_skin_partial_rebuild_and_min_distance_f64():
    torch.manual_seed(19)
    b, n = 4, 48
    boxes = torch.stack([torch.eye(3, dtype=torch.float32) * (15.0 + i) for i in range(b)])
    pos = torch.rand((b, n, 3), dtype=torch.float32) * 14.0
    r_cutoff, r_skin = 4.5, 1.2
    bnl = BatchedVerletSkinNeighborList(r_cutoff, r_skin)

    src, dst, vec, dist = bnl.query_with_dist(pos, boxes)
    assert bnl.rebuilds == b and bnl.calls == b

    # Perturb all replicas slightly (< skin), except replica 2 which jumps > skin
    pos2 = pos + torch.randn_like(pos) * 0.03
    pos2[2, 0, 0] += 1.35
    src2, dst2, vec2, dist2 = bnl.query_with_dist(pos2, boxes)
    # Only replica 2 rebuilt!
    assert bnl.rebuilds == b + 1
    assert bnl.cache_hits == b - 1

    # Compare concatenated graph against per-replica brute_force
    ref_srcs, ref_dsts, ref_vecs = [], [], []
    for i in range(b):
        si, di, vi = brute_force(pos2[i], boxes[i], r_cutoff)
        ref_srcs.append(si + i * n)
        ref_dsts.append(di + i * n)
        ref_vecs.append(vi)
    assert torch.equal(src2, torch.cat(ref_srcs))
    assert torch.equal(dst2, torch.cat(ref_dsts))
    torch.testing.assert_close(vec2, torch.cat(ref_vecs), atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(dist2, torch.linalg.norm(torch.cat(ref_vecs), dim=-1), atol=1e-6, rtol=1e-6)

    # Exact float64 min_pair_distance parity (including dilute replica fallback when min_dist >= r_cutoff)
    pos_f64 = pos2.double()
    # Spread replica 3 far apart in a huge box so all pairs exceed r_cutoff
    boxes_dilute = boxes.clone()
    boxes_dilute[3] = torch.eye(3) * 200.0
    pos_f64_dilute = pos_f64.clone()
    pos_f64_dilute[3] = torch.arange(n, dtype=torch.float64)[:, None] * torch.tensor([6.0, 0.0, 0.0]) % 190.0
    # Ensure non-wrapping spacing > r_cutoff for small 4-atom test as well
    bnl_small = BatchedVerletSkinNeighborList(3.0, 0.8)
    pos_small = torch.tensor(
        [
            [[0.0, 0.0, 0.0], [2.1, 0.0, 0.0], [0.0, 5.0, 0.0]],  # min_dist = 2.1 < 3.0
            [[0.0, 0.0, 0.0], [4.4, 0.0, 0.0], [0.0, 5.5, 0.0]],  # min_dist = 4.4 >= 3.0 (fallback)
        ],
        dtype=torch.float64,
    )
    box_small = torch.eye(3, dtype=torch.float32)[None].expand(2, 3, 3) * 20.0
    bnl_small.query_with_dist(pos_small.float(), box_small)
    d_fast = bnl_small.min_pair_distance_f64(pos_small, box_small.double())
    d_ref = min_pair_distance(pos_small, box_small.double())
    torch.testing.assert_close(d_fast, d_ref, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_equiff_forces_and_verlet_rollout_exact_parity_and_inference_mode(dtype):
    prev = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        torch.manual_seed(33)
        n = 32
        box = (torch.eye(3, dtype=dtype) * 14.0)[None]
        pos = torch.rand((1, n, 3), dtype=dtype) * 13.0
        vel = (torch.randn((1, n, 3), dtype=dtype) * 0.004)
        types = torch.zeros(n, dtype=torch.long)
        masses = torch.full((n,), 39.948, dtype=dtype)

        ff = EquiFF(n_types=1, lmax=2, channels=16, heads=2, n_rbf=8, cutoff=4.5, n_spatial=1).to(dtype).eval()
        nl = BatchedVerletSkinNeighborList(4.5, 1.2)

        for step_i in range(6):
            p_cur = pos + step_i * 0.03 * torch.sin(pos)
            f_ref = ff.forces(p_cur, types, box, neighbor_cache=None)
            f_ver = ff.forces(p_cur, types, box, neighbor_cache=nl)
            tol = 1e-6 if dtype == torch.float32 else 1e-12
            assert float((f_ref - f_ver).abs().max().item()) < tol

        assert nl.rebuild_fraction <= 0.25

        # Works cleanly inside torch.inference_mode()
        with torch.inference_mode():
            f_inf = ff.forces(pos, types, box, neighbor_cache=BatchedVerletSkinNeighborList(4.5, 1.2))
        assert float((f_inf - ff.forces(pos, types, box)).abs().max().item()) < (1e-6 if dtype == torch.float32 else 1e-12)

        # Multi-step Velocity-Verlet rollout matches uncached O(N^2) rollout
        out_uncached = verlet_rollout(
            ff, pos, vel, types, box, masses, n_steps=4, substeps=4, dt_fs=1.0,
            min_dist=0.0, use_verlet_skin=False,
        )
        out_cached = verlet_rollout(
            ff, pos, vel, types, box, masses, n_steps=4, substeps=4, dt_fs=1.0,
            min_dist=0.0, use_verlet_skin=True, skin=1.2,
        )
        assert out_cached["neighbor_rebuild_fraction"] < 0.30
        traj_tol = 1e-6 if dtype == torch.float32 else 1e-11
        torch.testing.assert_close(out_cached["positions"], out_uncached["positions"], atol=traj_tol, rtol=traj_tol)
        torch.testing.assert_close(out_cached["velocities"], out_uncached["velocities"], atol=traj_tol, rtol=traj_tol)
    finally:
        torch.set_default_dtype(prev)


def test_fast_rollout_frontier_verlet_no_leak_and_exact_parity():
    torch.manual_seed(71)
    n = 64
    model = EquiTraj(
        n_types=1, lmax=2, channels=16, heads=2, n_rbf=8, cutoff=5.0, k=3,
        n_spatial=1, n_fusion=1, n_denoiser=1, head="flow", stride_fs=50.0,
    ).float().eval()
    model.dx_std.fill_(0.1)
    model.v_std.fill_(0.002)
    model.out_dx_std.fill_(0.015)
    model.out_v_std.fill_(0.0003)

    box = (torch.eye(3, dtype=torch.float32) * 14.5)[None].expand(2, 3, 3)
    pos0 = torch.rand((2, 3, n, 3), dtype=torch.float32) * 14.0
    vel0 = torch.randn((2, 3, n, 3), dtype=torch.float32) * 0.002
    types = torch.zeros(n, dtype=torch.long)
    masses = torch.full((n,), 39.948, dtype=torch.float32)

    fast = FastRollout(
        model,
        sampling_steps=2,
        precision="fp32",
        neighbor="verlet",
        skin=1.6,
        precompute_sh_cg=True,
        sliding_spatial_cache=True,
        copy_model=False,
    )

    x_ref, v_ref = pos0.double(), vel0.clone()
    x_fast, v_fast = pos0.double(), vel0.clone()
    for s in range(12):
        g = torch.Generator().manual_seed(400 + s)
        noise = model.com_free_noise(2, types, masses, generator=g, like=vel0)
        dx_r, vn_r = model.predict(x_ref.float(), v_ref, types, box, masses, n_steps=2, noise=noise)
        dx_f, vn_f = fast.predict(x_fast.float(), v_fast, types, box, masses, noise=noise, n_steps=2)
        assert float((dx_f - dx_r).abs().max().item()) < 1e-6
        assert float((vn_f - vn_r).abs().max().item()) < 1e-6
        x_ref = torch.cat([x_ref[:, 1:], (x_ref[:, -1] + dx_r.double())[:, None]], dim=1)
        v_ref = torch.cat([v_ref[:, 1:], vn_r[:, None]], dim=1)
        x_fast = torch.cat([x_fast[:, 1:], (x_fast[:, -1] + dx_f.double())[:, None]], dim=1)
        v_fast = torch.cat([v_fast[:, 1:], vn_f[:, None]], dim=1)

    # Zero leaked per-step VerletList instances in self._lists, and high cache-hit rate on _frontier_verlet
    assert len(fast._lists) == 0
    stats = fast.neighbor_stats()
    assert stats["calls"] == 24
    assert stats["rebuilds"] < stats["calls"]
    assert stats["rebuild_fraction"] <= 0.65


def test_query_thermal_stability_batch_zero_alloc_workspace_and_benchmark_json():
    ckpt_path = ROOT / sq.REGISTRY["argon"]["checkpoint"]
    if not ckpt_path.exists():
        pytest.skip("release checkpoint not present")

    rel = sq.load_release(ckpt_path, "cpu")
    ws = sq.SurrogateBatchWorkspace()
    queries_1 = [
        {"system": "argon", "n_steps": 4, "sampling_steps": 1, "seed": 0},
        {"smiles": "[Ar]", "n_steps": 4, "sampling_steps": 1, "seed": 1},
        {"smiles": "CCO", "n_steps": 2, "sampling_steps": 1},
        {"bad": 1},
    ]
    reps_1 = sq.query_thermal_stability_batch(queries_1, model_and_ckpt=rel, skin=1.6, workspace=ws)
    assert [r["status"] for r in reps_1] == ["ok", "ok", "unsupported", "invalid"]
    assert ws.last_telemetry["rebuild_fraction"] <= 0.50

    # Capture buffer pointers after first batch and verify zero reallocation on second batch
    ptrs_1 = (
        ws.x_ctx_f64.data_ptr(),
        ws.x_ctx_f32.data_ptr(),
        ws.v_ctx_f32.data_ptr(),
        ws.eps_buf.data_ptr(),
        ws.step_temp_f64.data_ptr(),
        ws.step_min_dist_f64.data_ptr(),
    )
    queries_2 = [
        {"system": "argon", "n_steps": 3, "sampling_steps": 1, "seed": 5},
        {"system": "argon", "n_steps": 4, "sampling_steps": 1, "seed": 6},
    ]
    reps_2 = sq.query_thermal_stability_batch(queries_2, model_and_ckpt=rel, skin=1.6, workspace=ws)
    ptrs_2 = (
        ws.x_ctx_f64.data_ptr(),
        ws.x_ctx_f32.data_ptr(),
        ws.v_ctx_f32.data_ptr(),
        ws.eps_buf.data_ptr(),
        ws.step_temp_f64.data_ptr(),
        ws.step_min_dist_f64.data_ptr(),
    )
    assert ptrs_1 == ptrs_2
    assert all(r["status"] == "ok" for r in reps_2)

    # Verify frozen-trajectory detection when t_min_K is set above ambient temperature
    frozen_rep = sq.query_thermal_stability_batch(
        [{"system": "argon", "n_steps": 2, "sampling_steps": 1, "seed": 0, "t_min_K": 500.0}],
        model_and_ckpt=rel,
        workspace=ws,
    )[0]
    assert frozen_rep["crashed_at_step"] == 1
    assert frozen_rep["crash_reason"] == "frozen"
    assert frozen_rep["gate_verdict"]["passed"] is False

    # Verify committed R18 benchmark report if present
    bench_json = ROOT / "results" / "r18_verlet_surrogate_squeeze.json"
    if bench_json.exists():
        data = json.loads(bench_json.read_text(encoding="utf-8"))
        assert data["schema"] == "wignerflow.r18_verlet_surrogate_squeeze/v1"
        assert data["summary"]["all_parity_gates_under_1e6"] is True
        assert data["summary"]["batched_surrogate_query_speedup_x"] >= 1.15
