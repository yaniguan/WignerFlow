"""Unit tests for Wave 6 GPU milestone features (#50, #64, #65, #66, #67)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch

o3 = pytest.importorskip("e3nn.o3")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from equitraj import so3, surrogate_workload  # noqa: E402
from equitraj.fast import (  # noqa: E402
    FastRollout,
    Int8DynamicLinear,
    export_int8_edge_checkpoint,
    load_int8_edge_checkpoint,
    quantize_invariant_linears_int8,
)
from equitraj.model import EquiTraj, build_graph, build_graph_compact  # noqa: E402
from equitraj.train import infer_vacuum_bonds_and_r0, validation_rollout  # noqa: E402
from lab import surrogate_query as sq  # noqa: E402


def test_wigner_blocks_and_sh_m0_match_dense_float64():
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        torch.manual_seed(11)
        vec = torch.randn(32, 3, dtype=torch.float64)
        dense = so3.edge_wigner(vec, 2)
        blocks, sh_m0 = so3.edge_wigner_blocks(vec, 2)
        blocks2, sh_m0_2 = so3.blocks_from_dense_wigner(dense, 2)
        for b1, b2 in zip(blocks, blocks2):
            torch.testing.assert_close(b1, b2, atol=1e-13, rtol=1e-13)
        torch.testing.assert_close(sh_m0, sh_m0_2, atol=1e-13, rtol=1e-13)

        x = torch.randn(32, 9, 16, dtype=torch.float64)
        torch.testing.assert_close(
            so3.to_edge_frame_blocks(blocks, x),
            so3.to_edge_frame(dense, x),
            atol=1e-13,
            rtol=1e-13,
        )
        torch.testing.assert_close(
            so3.from_edge_frame_blocks(blocks, x),
            so3.from_edge_frame(dense, x),
            atol=1e-13,
            rtol=1e-13,
        )

        # Clebsch-Gordan cache returns orthonormal float64-derived coupling tensor
        cg = so3.clebsch_gordan(1, 1, 2, torch.float64, "cpu")
        assert cg.shape == (3, 3, 5)
        assert torch.isfinite(cg).all()

        # build_graph_compact matches build_graph embed & Block outputs bit-for-bit in float64
        pos = torch.randn(2, 6, 3, dtype=torch.float64)
        g_dense = build_graph(pos, None, 4.0, 2)
        g_comp = build_graph_compact(pos, None, 4.0, 2)
        m = EquiTraj(n_types=2, lmax=2, channels=16, heads=2, n_rbf=8, cutoff=4.0, k=2,
                     n_spatial=1, n_fusion=1, n_denoiser=1).double().eval()
        types = torch.tensor([0, 1, 0, 1, 0, 1], dtype=torch.long)
        masses = torch.ones(6, dtype=torch.float64)
        vel = torch.randn(1, 2, 6, 3, dtype=torch.float64) * 0.01
        noise = m.com_free_noise(1, types, masses, like=vel)
        g_last_d = build_graph(pos[-1:], None, 4.0, 2)
        g_last_c = build_graph_compact(pos[-1:], None, 4.0, 2)
        dx1, v1 = m.predict_with_grad(pos[None], vel, types, None, masses, 2, noise, (g_dense, g_last_d))
        dx2, v2 = m.predict_with_grad(pos[None], vel, types, None, masses, 2, noise, (g_comp, g_last_c))
        torch.testing.assert_close(dx1, dx2, atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(v1, v2, atol=1e-12, rtol=1e-12)
    finally:
        torch.set_default_dtype(prev)


def test_int8_dynamic_linear_preserves_o3_equivariance_and_exports(tmp_path):
    torch.manual_seed(7)
    model = EquiTraj(
        n_types=2, lmax=2, channels=16, heads=2, n_rbf=8, cutoff=4.0, k=3,
        n_spatial=1, n_fusion=1, n_denoiser=1, head="flow", stride_fs=50.0,
    ).float().eval()

    # Check O(3) equivariance with Int8DynamicLinear active across proper + improper rotations
    fast_i8 = FastRollout(model, sampling_steps=2, precision="int8", neighbor="brute")
    assert any(isinstance(sub, Int8DynamicLinear) for sub in fast_i8.model.modules())

    errs = []
    types = torch.tensor([0, 1, 0, 1, 0, 1, 0, 1], dtype=torch.long)
    masses = torch.tensor([12.0, 16.0] * 4, dtype=torch.float32)
    for seed in range(6):
        g = torch.Generator().manual_seed(100 + seed)
        pos = torch.randn(2, 3, 8, 3, generator=g, dtype=torch.float32) * 1.8
        vel = torch.randn(2, 3, 8, 3, generator=g, dtype=torch.float32) * 0.01
        noise = model.com_free_noise(2, types, masses, generator=g, like=pos)
        rot = o3.rand_matrix().float()
        if seed % 2 == 1:
            rot = -rot
        dx, vn = fast_i8.predict(pos, vel, types, None, masses, noise=noise, n_steps=2)
        dx_r, vn_r = fast_i8.predict(pos @ rot.T, vel @ rot.T, types, None, masses, noise=noise @ rot.T, n_steps=2)
        err_dx = ((dx_r - dx @ rot.T).abs().max() / dx.abs().max()).item()
        err_vn = ((vn_r - vn @ rot.T).abs().max() / vn.abs().max()).item()
        errs.append(max(err_dx, err_vn))
    errs_t = torch.tensor(errs)
    assert errs_t.median() < 2e-5 and errs_t.max() < 2e-4, errs_t

    # Export and reload compact int8 edge checkpoint
    fp32_pt = tmp_path / "student_fp32.pt"
    int8_pt = tmp_path / "student_int8.pt"
    demo_pos = torch.randn(3, 8, 3, dtype=torch.float32)
    demo_vel = torch.randn(3, 8, 3, dtype=torch.float32) * 0.01
    torch.save(
        {
            "format": "wignerflow-v0",
            "attention_version": "v1",
            "train_step": 500,
            "elements": ["C", "O"],
            "types": types,
            "masses": masses,
            "k": 3,
            "stride_fs": 50.0,
            "stride_steps": 10,
            "periodic": False,
            "model_cfg": {
                "lmax": 2, "channels": 16, "heads": 2, "n_rbf": 8, "cutoff": 4.0,
                "n_spatial": 1, "n_fusion": 1, "n_denoiser": 1, "head": "flow",
            },
            "model": model.state_dict(),
            "demo": {"pos": demo_pos, "vel": demo_vel, "box": None},
            "reference": {"T_K": 300.0, "rdf_r": [1.0, 2.0], "rdf_g": [0.0, 1.0], "vacf_lag_fs": [0.0], "vacf": [1.0]},
        },
        fp32_pt,
    )
    export_int8_edge_checkpoint(fp32_pt, int8_pt)
    assert int8_pt.stat().st_size < fp32_pt.stat().st_size
    loaded_m, loaded_ck = load_int8_edge_checkpoint(int8_pt, "cpu")
    assert loaded_ck["format"] == "wignerflow-v0"
    dx_l, vn_l = loaded_m.predict(demo_pos[None], demo_vel[None], types, None, masses, n_steps=1)
    assert torch.isfinite(dx_l).all() and torch.isfinite(vn_l).all()


def test_sliding_spatial_cache_matches_standard_rollout():
    torch.manual_seed(21)
    m = EquiTraj(
        n_types=1, lmax=2, channels=16, heads=2, n_rbf=8, cutoff=4.5, k=3,
        n_spatial=1, n_fusion=1, n_denoiser=1, head="flow", stride_fs=50.0,
    ).float().eval()
    pos = torch.rand(2, 3, 12, 3, dtype=torch.float32) * 10.0
    vel = torch.randn(2, 3, 12, 3, dtype=torch.float32) * 0.005
    box = torch.eye(3, dtype=torch.float32)[None].expand(2, 3, 3) * 12.0
    types = torch.zeros(12, dtype=torch.long)
    masses = torch.full((12,), 39.948, dtype=torch.float32)

    fast_slide = FastRollout(
        m, sampling_steps=2, precision="fp32", neighbor="verlet",
        precompute_sh_cg=True, sliding_spatial_cache=True,
    )
    assert fast_slide.sliding_spatial_cache is True

    x_ref, v_ref = pos.double(), vel.clone()
    x_sl, v_sl = pos.double(), vel.clone()
    for step_idx in range(4):
        g = torch.Generator().manual_seed(50 + step_idx)
        noise = m.com_free_noise(2, types, masses, generator=g, like=vel)
        dx_r, vn_r = m.predict(x_ref.float(), v_ref, types, box, masses, n_steps=2, noise=noise)
        dx_s, vn_s = fast_slide.predict(x_sl.float(), v_sl, types, box, masses, noise=noise, n_steps=2)
        torch.testing.assert_close(dx_s, dx_r, atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(vn_s, vn_r, atol=2e-5, rtol=2e-5)
        x_ref = torch.cat([x_ref[:, 1:], (x_ref[:, -1] + dx_r.double())[:, None]], dim=1)
        v_ref = torch.cat([v_ref[:, 1:], vn_r[:, None]], dim=1)
        x_sl = torch.cat([x_sl[:, 1:], (x_sl[:, -1] + dx_s.double())[:, None]], dim=1)
        v_sl = torch.cat([v_sl[:, 1:], vn_s[:, None]], dim=1)

    # Fresh unrelated batch invalidates sliding cache cleanly
    fresh_pos = torch.rand(2, 3, 12, 3, dtype=torch.float32) * 10.0
    g = torch.Generator().manual_seed(999)
    noise = m.com_free_noise(2, types, masses, generator=g, like=vel)
    dx_r2, vn_r2 = m.predict(fresh_pos, vel, types, box, masses, n_steps=2, noise=noise)
    dx_s2, vn_s2 = fast_slide.predict(fresh_pos, vel, types, box, masses, noise=noise, n_steps=2)
    torch.testing.assert_close(dx_s2, dx_r2, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(vn_s2, vn_r2, atol=2e-5, rtol=2e-5)


def test_surrogate_workload_factories_and_bench_edge_cli(tmp_path, monkeypatch):
    ckpt = ROOT / sq.REGISTRY["argon"]["checkpoint"]
    if not ckpt.exists():
        pytest.skip("release checkpoint not present")
    # Simulate YLM's top-level `lab` package shadowing WignerFlow's `lab` on sys.path[0]
    fake_ylm = tmp_path / "fake_ylm_pkg"
    (fake_ylm / "lab").mkdir(parents=True)
    (fake_ylm / "lab" / "__init__.py").write_text("", encoding="utf-8")
    monkeypatch.syspath_prepend(str(fake_ylm))
    monkeypatch.delitem(sys.modules, "_wignerflow_lab_surrogate_query", raising=False)
    loaded_sq = surrogate_workload._load_wignerflow_surrogate_query()
    assert hasattr(loaded_sq, "run_batch_queries")

    monkeypatch.setenv("WIGNERFLOW_PROFILE_BATCH", "2")
    monkeypatch.setenv("WIGNERFLOW_PROFILE_ROLLOUT_STEPS", "2")
    monkeypatch.setenv("WIGNERFLOW_PROFILE_SAMPLING_STEPS", "1")
    monkeypatch.setenv("WIGNERFLOW_PROFILE_COMPILE", "0")

    w_base = surrogate_workload.make_baseline_workload(torch, torch.device("cpu"), torch.float32)
    w_opt = surrogate_workload.make_optimized_workload(torch, torch.device("cpu"), torch.float32)
    assert w_base["items_per_step"] == 2 and w_opt["items_per_step"] == 2
    assert w_base["flops_per_step"] > 0 and w_opt["flops_per_step"] > 0
    w_base["step"]()
    w_opt["step"]()
    assert w_base["step"].last_total == 2 and w_opt["step"].last_total == 2

    from scripts import bench_edge_query

    out_json = tmp_path / "edge_bench.json"
    bench_edge_query.main([
        "--ckpt", str(ckpt),
        "--sampling-steps", "1",
        "--query-steps", "1",
        "--gate-steps", "1",
        "--gate-seeds", "2",
        "--repeats", "1",
        "--warmup", "0",
        "--batch-size", "2",
        "--device", "cpu",
        "--out", str(out_json),
    ])
    rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert set(rep["modes"]) == {"fp32", "bf16", "int8"}
    assert rep["student_checkpoint"]["compression_ratio"] > 2.0


def test_vacuum_bond_inference_and_validation_bond_checks():
    class DummyVacuumDS:
        periodic = False
        bonds = None
        f = 1
        k = 2
        types = torch.tensor([0, 0, 1], dtype=torch.long)
        masses = torch.tensor([12.0, 12.0, 1.0], dtype=torch.float32)
        meta = {"elements": np.array(["C", "C", "H"])}
        # C0-C1 at 1.52 A, C1-H2 at 1.09 A
        pos = [
            np.tile(
                np.array([[[0.0, 0.0, 0.0], [1.52, 0.0, 0.0], [1.52, 1.09, 0.0]]], dtype=np.float32),
                (12, 1, 1),
            )
        ]
        vel = [np.ones((12, 3, 3), dtype=torch.float32 if False else np.float32) * 0.005]
        index = [(0, i) for i in range(6)]

        def __len__(self):
            return len(self.index)

        def __getitem__(self, idx):
            _, s = self.index[idx]
            return (
                torch.from_numpy(self.pos[0][s:s + 3]),
                torch.from_numpy(self.vel[0][s:s + 3]),
                torch.zeros((3, 3), dtype=torch.float32),
            )

    ds = DummyVacuumDS()
    bonds, r0 = infer_vacuum_bonds_and_r0(ds)
    assert bonds.tolist() == [[0, 1], [1, 2]]
    assert np.allclose(r0.numpy(), [1.52, 1.09], atol=1e-4)

    m = EquiTraj(
        n_types=2, lmax=1, channels=8, heads=2, n_rbf=4, cutoff=4.0, k=2,
        n_spatial=1, n_fusion=1, n_denoiser=1, head="regression", stride_fs=10.0,
    ).float().eval()
    metrics = validation_rollout(
        m, ds, n_starts=2, n_steps=3, sampling_steps=1, device=torch.device("cpu"),
        t_ref=300.0, bond_checks=True, max_bond_dev=0.5, min_dist=0.5,
    )
    assert "val_crash_bond" in metrics


def test_bf16_autocast_segment_softmax_v0_and_v1():
    from equitraj.layers import segment_softmax, segment_softmax_v0

    logits_bf16 = torch.randn(20, 4, dtype=torch.bfloat16)
    idx = torch.randint(0, 5, (20,), dtype=torch.long)
    s_v1 = segment_softmax(logits_bf16, idx, 5)
    s_v0 = segment_softmax_v0(logits_bf16, idx, 5)
    assert s_v1.dtype == torch.float32 and torch.isfinite(s_v1).all()
    assert s_v0.dtype == torch.float32 and torch.isfinite(s_v0).all()

    for attn_ver in ("v0", "v1"):
        m = EquiTraj(
            n_types=1, lmax=2, channels=16, heads=2, n_rbf=8, cutoff=4.5, k=3,
            n_spatial=1, n_fusion=1, n_denoiser=1, head="flow", stride_fs=50.0,
            attention_version=attn_ver,
        ).float().eval()
        fast_bf16 = FastRollout(
            m, sampling_steps=2, precision="bf16", neighbor="verlet",
            precompute_sh_cg=True, sliding_spatial_cache=True,
        )
        pos = torch.rand(2, 3, 10, 3, dtype=torch.float32) * 9.0
        vel = torch.randn(2, 3, 10, 3, dtype=torch.float32) * 0.005
        box = torch.eye(3, dtype=torch.float32)[None].expand(2, 3, 3) * 11.0
        types = torch.zeros(10, dtype=torch.long)
        masses = torch.full((10,), 39.948, dtype=torch.float32)
        for _ in range(2):
            dx, vn = fast_bf16.predict(pos, vel, types, box, masses, n_steps=2)
            assert dx.dtype == torch.float32 and vn.dtype == torch.float32
            assert torch.isfinite(dx).all() and torch.isfinite(vn).all()
            pos = torch.cat([pos[:, 1:], (pos[:, -1] + dx)[:, None]], dim=1)
            vel = torch.cat([vel[:, 1:], vn[:, None]], dim=1)
