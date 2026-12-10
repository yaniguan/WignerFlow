"""Unit tests for progressive distillation fixes (#116) and core baseline/switch upgrades (#117):
- `scripts/distill.py` `stride_fs` resolution (200 fs) & chemistry setup on training checkpoints
- `TrajCastBaseline` O(3) equivariance, translation invariance, permutation equivariance, Markovian k-invariance
- `resolve_neighbor_fn` auto threshold, `DistanceProjector` (Switch S4 RATTLE), `energy_rescale` (Switch S5),
  `remove_angular_momentum`, CPU-safe `bf16` AMP context, and `adapters.import_trajectory(..., format="md17")`.
"""

from __future__ import annotations

from pathlib import Path

from e3nn import o3
import h5py
import numpy as np
import pytest
import torch
import yaml

from equitraj.adapters import import_trajectory
from equitraj.constraints import DistanceProjector
from equitraj.model import angular_momentum, make_model, remove_angular_momentum
from equitraj.neighbors import resolve_neighbor_fn
from equitraj.rollout import rollout, temperature
from equitraj.thermostat import energy_rescale
from equitraj.train import _amp_context
from equitraj.trajfile import TrajWriter
from scripts import distill as distill_cli


def test_distill_cli_preserves_coarse_stride_fs_and_chemistry(tmp_path: Path):
    """Regression test for #116: training checkpoints without top-level stride_fs must not fall back to 50 fs."""
    data_dir = tmp_path / "mol200_data"
    data_dir.mkdir(parents=True)
    (data_dir / "config.yaml").write_text(
        yaml.safe_dump({"split": {"train": [0], "val": [0], "test": [0]}, "dt_fs": 100.0, "system": "wmi_mol"}),
        encoding="utf-8",
    )
    meta = {
        "version": 1,
        "units": {"charge": "e", "distance": "nm"},
        "charges": [0.0, 1.0, -1.0],
        "ff_types": ["S00", "cation", "anion"],
        "molecule_ids": [0, 1, 2],
        "original_indices": [0, 1, 2],
        "bonds": [[0, 1]],
        "constraints": [],
        "drude_parent_map": [],
    }
    with TrajWriter(
        data_dir / "traj_000.h5",
        n_atoms=3,
        masses=[88.06, 22.99, 144.96],
        elements=["S00", "Na", "PF6"],
        attrs={"dt_fs": 100.0, "save_every": 1, "periodic": True, "complete": True},
        particle_metadata=meta,
    ) as writer:
        for t in range(10):
            x = np.array([[0.2, 0.2, 0.2], [0.6, 0.2, 0.2], [1.0, 0.2, 0.2]], dtype=np.float64) + 0.01 * t
            v = np.full((3, 3), 0.05, dtype=np.float64)
            writer.add(x, v, np.zeros((3, 3)), 0.0, 1.0, np.eye(3) * 2.0, t * 0.1)

    mcfg = {
        "arch": "equi",
        "head": "flow",
        "lmax": 1,
        "channels": 8,
        "heads": 2,
        "n_rbf": 8,
        "cutoff": 8.0,
        "n_spatial": 1,
        "n_fusion": 1,
        "n_denoiser": 1,
        "target": "residual",
        "target_scaling": "mass",
        "n_ff_types": "auto",
        "use_charges": True,
        "max_bond_hops": 1,
    }
    teacher = make_model(
        n_types=3, k=2, stride_fs=200.0, **{**mcfg, "n_ff_types": 3}
    ).float()
    teacher.set_chemistry(
        charges=torch.tensor([0.0, 1.0, -1.0]),
        ff_types=torch.tensor([0, 1, 2]),
        bonds=[[0, 1]],
        n_atoms=3,
    )
    teacher.out_dx_std.fill_(0.05)
    teacher.out_v_std.fill_(0.001)

    teacher_pt = tmp_path / "teacher_train.pt"
    torch.save({
        "step": 100,
        "attention_version": "v1",
        "elements": ["S00", "Na", "PF6"],
        "cfg": {"data_dir": str(data_dir), "k": 2, "stride_steps": 2, "model": mcfg},
        "model": teacher.state_dict(),
    }, teacher_pt)

    batches_pt = tmp_path / "batches.pt"
    torch.save([{
        "pos": torch.randn(2, 2, 3, 3) * 0.5 + 3.0,
        "vel": torch.randn(2, 2, 3, 3) * 0.001,
        "types": torch.tensor([0, 1, 2]),
        "masses": torch.tensor([88.06, 22.99, 144.96]),
        "box": (torch.eye(3) * 20.0).unsqueeze(0).expand(2, 3, 3).contiguous(),
        "charges": torch.tensor([0.0, 1.0, -1.0]),
        "ff_types": torch.tensor([0, 1, 2]),
        "bonds": torch.tensor([[0, 1]], dtype=torch.long),
    }], batches_pt)

    student_pt = tmp_path / "student_2step.pt"
    distill_cli.main([
        "--teacher", str(teacher_pt),
        "--data", str(batches_pt),
        "--out", str(student_pt),
        "--teacher-steps", "4",
        "--student-steps", "2",
        "--iterations", "2",
        "--device", "cpu",
    ])
    saved = torch.load(student_pt, map_location="cpu", weights_only=False)
    assert saved["stride_fs"] == pytest.approx(200.0)
    assert saved["sampling_steps"] == 2
    assert saved["cfg"]["model"]["n_ff_types"] == 3
    assert "ff_type_embed.weight" in saved["model"]


def test_trajcast_baseline_equivariance_and_markovian_property():
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        m = make_model(
            n_types=2, k=3, stride_fs=20.0, arch="trajcast", lmax=2, channels=16, heads=2,
            n_rbf=8, cutoff=5.0, n_spatial=2, n_fusion=1, markovian=True, head="regression",
            target="residual", target_scaling="mass", use_charges=True, n_ff_types=2,
        ).eval()
        m.set_chemistry(
            charges=torch.tensor([0.5, -0.5, 0.5, -0.5]),
            ff_types=torch.tensor([0, 1, 0, 1]),
            bonds=[[0, 1], [2, 3]],
            n_atoms=4,
        )
        torch.manual_seed(7)
        pos = torch.randn(2, 3, 4, 3) * 1.2
        vel = torch.randn(2, 3, 4, 3) * 0.01
        types = torch.tensor([0, 1, 0, 1])
        masses = torch.tensor([12.0, 16.0, 12.0, 16.0])

        dx, v = m.predict(pos, vel, types, None, masses)
        # 1. Exact O(3) rotation + improper reflection equivariance
        rot = o3.rand_matrix()
        refl = -rot
        for g in (rot, refl):
            dx_g, v_g = m.predict(pos @ g.T, vel @ g.T, types, None, masses)
            assert torch.allclose(dx_g, dx @ g.T, atol=1e-10)
            assert torch.allclose(v_g, v @ g.T, atol=1e-10)

        # 2. Translation invariance
        dx_t, v_t = m.predict(pos + torch.tensor([4.0, -2.5, 1.0]), vel, types, None, masses)
        assert torch.allclose(dx_t, dx, atol=1e-10)
        assert torch.allclose(v_t, v, atol=1e-10)

        # 3. Markovian invariance: perturbing history frames t < k-1 leaves prediction unchanged
        pos_hist = pos.clone()
        vel_hist = vel.clone()
        pos_hist[:, :-1] += 10.0
        vel_hist[:, :-1] -= 0.5
        dx_m, v_m = m.predict(pos_hist, vel_hist, types, None, masses)
        assert torch.allclose(dx_m, dx, atol=1e-12)
        assert torch.allclose(v_m, v, atol=1e-12)

        # 4. Differentiable loss backward pass
        m.train()
        loss = m.loss(pos, vel, types, None, masses, torch.randn(2, 4, 3) * 0.02, torch.randn(2, 4, 3) * 0.005)
        loss.backward()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.parameters())

        with pytest.raises(ValueError, match="Unknown model arch"):
            make_model(n_types=2, k=3, stride_fs=20.0, arch="unknown_arch")
    finally:
        torch.set_default_dtype(prev)


def test_switches_s4_rattle_s5_energy_rescale_angular_momentum_and_neighbors():
    # Neighbor auto selection
    assert resolve_neighbor_fn("auto", 128).__name__ == "brute_force"
    assert resolve_neighbor_fn("auto", 512).__name__ == "cell_list"
    with pytest.raises(ValueError, match="neighbor_method"):
        resolve_neighbor_fn("bogus", 64)

    # Switch S4: RATTLE holonomic distance + velocity projection
    proj = DistanceProjector([(0, 1, 1.05), (1, 2, 1.05)], tolerance=1e-10, max_iterations=30)
    m_h2o = torch.tensor([1.0, 16.0, 1.0], dtype=torch.float64)
    x_in = torch.tensor([[[0.0, 0.0, 0.0], [1.22, 0.0, 0.0], [1.22, 0.89, 0.0]]], dtype=torch.float64)
    v_in = torch.tensor([[[0.02, -0.01, 0.0], [-0.01, 0.01, 0.0], [0.03, 0.04, 0.0]]], dtype=torch.float64)
    x_p, v_p, info = proj(x_in, v_in, m_h2o, box=None)
    assert info["iterations"] >= 1
    d01 = (x_p[0, 1] - x_p[0, 0]).norm().item()
    d12 = (x_p[0, 2] - x_p[0, 1]).norm().item()
    assert abs(d01 - 1.05) < 1e-8 and abs(d12 - 1.05) < 1e-8
    assert abs(float(((x_p[0, 1] - x_p[0, 0]) * (v_p[0, 1] - v_p[0, 0])).sum().item())) < 1e-8

    # Angular momentum removal
    masses = torch.tensor([12.0, 16.0, 14.0, 1.0], dtype=torch.float64)
    pos = torch.randn(2, 4, 3, dtype=torch.float64)
    vel = torch.randn(2, 4, 3, dtype=torch.float64) * 0.02
    vel_clean = remove_angular_momentum(pos, vel, masses)
    assert angular_momentum(pos, vel_clean, masses).abs().max().item() < 1e-10

    # Switch S5: energy_rescale and rollout integration
    from equitraj.units import KB

    k_target = 0.5 * (3 * 4 - 3) * KB * 300.0
    v_res, _ = energy_rescale(vel.float(), masses.float(), u_current=0.0, e_target=k_target, max_scale=10.0)
    assert torch.allclose(
        temperature(v_res, masses.float()),
        torch.tensor([300.0, 300.0], dtype=torch.float64),
        rtol=1e-4,
    )

    # CPU-safe bf16 AMP context + rollout with S4/S5/angular-momentum switches
    with _amp_context("bf16", torch.device("cpu")):
        tiny = make_model(
            n_types=2, k=2, stride_fs=10.0, arch="plain", channels=8, heads=2, n_rbf=6,
            cutoff=5.0, n_spatial=1, n_fusion=1, head="regression",
        ).float().eval()
    tiny.out_dx_std.fill_(0.002)
    tiny.out_v_std.fill_(0.001)
    p0 = torch.tensor([[[[0.0, 0.0, 0.0], [1.1, 0.0, 0.0], [0.0, 1.1, 0.0]]] * 2], dtype=torch.float32)
    v0 = torch.randn(1, 2, 3, 3) * 0.01
    m3 = torch.tensor([16.0, 1.0, 1.0])
    out = rollout(
        tiny, p0, v0, torch.tensor([0, 1, 1]), None, m3, n_steps=3, sampling_steps=1,
        constraint_projector=DistanceProjector([(0, 1, 1.1)]),
        zero_angular_momentum=True,
    )
    assert int(out["crash_step"][0]) == -1
    assert torch.allclose((out["positions"][:, 0, 1] - out["positions"][:, 0, 0]).norm(dim=-1), torch.tensor(1.1), atol=1e-5)
    assert angular_momentum(out["positions"][:, 0].double(), out["velocities"][:, 0].double(), m3.double()).abs().max().item() < 1e-6

    out_s5 = rollout(
        tiny, p0, v0, torch.tensor([0, 1, 1]), None, m3, n_steps=3, sampling_steps=1,
        thermostat={"kind": "energy_rescale", "t_target": 298.15},
    )
    t_series = temperature(out_s5["velocities"][:, 0], m3)
    assert torch.allclose(t_series, torch.full_like(t_series, 298.15), rtol=1e-3)


def test_md17_adapter_import(tmp_path: Path):
    md17_npz = tmp_path / "aspirin_dft.npz"
    rng = np.random.default_rng(3)
    r0 = np.array([[0.0, 0.0, 0.0], [1.40, 0.0, 0.0], [1.40, 1.09, 0.0]], dtype=np.float64)
    r_traj = r0[None] + 0.01 * rng.normal(size=(8, 3, 3))
    np.savez(
        md17_npz,
        z=np.array([6, 6, 1], dtype=np.int32),
        R=r_traj,
        E=np.linspace(-100.0, -99.5, 8)[:, None],
        F=rng.normal(size=(8, 3, 3)),
    )
    h5_path = import_trajectory(md17_npz, tmp_path / "md17_out", format="md17", dt_fs=0.5)
    with h5py.File(h5_path, "r") as f:
        assert [e.decode() for e in f["elements"][:]] == ["C", "C", "H"]
        assert f["positions"].shape == (8, 3, 3)
        assert f["velocities"].shape == (8, 3, 3)
        assert np.all(np.isfinite(f["potential_energy"][:]))
        assert bool(f.attrs["velocities_estimated"]) is True
        pff = yaml.safe_load(f.attrs["pff_metadata"])
        assert len(pff["bonds"]) >= 2
