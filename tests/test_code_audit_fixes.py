"""Regression tests for core physics, dtype, PBC, thermostat, and training audit fixes."""

import sys

import numpy as np
import pytest
import torch
import yaml

pytest.importorskip("e3nn")

from equitraj import align, analysis
from equitraj.distill import distillation_loss
from equitraj.evaluation import first_zero
from equitraj.forcefield import EquiFF, verlet_rollout
from equitraj.model import EquiTraj
from equitraj.rollout import max_bond_deviation
from equitraj.thermostat import csvr
from equitraj.trajfile import TrajWriter


def test_csvr_zero_velocity_and_dof1_are_finite():
    masses = torch.tensor([12.0, 1.0, 16.0], dtype=torch.float32)
    v_zero = torch.zeros((2, 3, 3), dtype=torch.float32)
    gen = torch.Generator().manual_seed(17)
    v_out = csvr(v_zero, masses, t_target=300.0, tau_fs=100.0, dt_fs=10.0, dof=6, generator=gen)
    assert v_out.dtype == torch.float32
    assert torch.isfinite(v_out).all()
    assert (v_out.norm(dim=-1) > 0).all()
    com = (v_out.double() * masses.double()[None, :, None]).sum(dim=1)
    assert torch.allclose(com, torch.zeros_like(com), atol=1e-6)

    v64_out = csvr(v_zero.double(), masses.double(), t_target=300.0, tau_fs=100.0, dt_fs=10.0, dof=6, generator=gen)
    com64 = (v64_out * masses.double()[None, :, None]).sum(dim=1)
    assert torch.allclose(com64, torch.zeros_like(com64), atol=1e-12)

    # dof == 1 avoids Gamma(0) crash
    v1 = torch.tensor([[[0.01, 0.0, 0.0]]], dtype=torch.float32)
    v1_out = csvr(v1, torch.tensor([4.0]), t_target=100.0, tau_fs=50.0, dt_fs=10.0, dof=1, generator=gen)
    assert torch.isfinite(v1_out).all()

    with pytest.raises(ValueError, match="dof"):
        csvr(v1, torch.tensor([4.0]), t_target=100.0, tau_fs=50.0, dt_fs=10.0, dof=0)


def test_distillation_loss_supports_mass_scaling_and_position_only():
    pos = torch.randn(2, 3, 4, 3)
    vel = torch.randn(2, 3, 4, 3) * 0.01
    types = torch.tensor([0, 1, 0, 1], dtype=torch.long)
    masses = torch.tensor([12.0, 1.0, 12.0, 1.0])
    kw = dict(
        n_types=2, lmax=1, channels=8, heads=2, n_rbf=8, cutoff=5.0, k=3,
        n_spatial=1, n_fusion=1, n_denoiser=1, head="flow",
        target_scaling="mass", use_velocity=False, stride_fs=10.0,
    )
    teacher = EquiTraj(**kw)
    student = EquiTraj(**kw)
    loss = distillation_loss(student, teacher, pos, vel, types, None, masses, teacher_steps=4, supervised_weight=0.1)
    assert torch.isfinite(loss)
    loss.backward()


def test_posttrain_transport_unwraps_pbc_and_excludes_short_bonds():
    box_l = 12.0
    # 2 bonded atoms (r_bond = 1.21 A < 1.65 A) crossing periodic boundary at x = 12.0 -> 0.1
    t_frames = 6
    raw_unw = np.zeros((t_frames, 3, 3), dtype=np.float64)
    for t in range(t_frames):
        x0 = 11.7 + 0.2 * t
        raw_unw[t, 0] = [x0, 2.0, 2.0]
        raw_unw[t, 1] = [x0 + 1.21, 2.0, 2.0]
        raw_unw[t, 2] = [6.0 - 0.1 * t, 6.0, 6.0]
    wrapped = raw_unw % box_l
    vel = np.gradient(raw_unw, 10.0, axis=0)
    win_wrapped = {
        "positions": wrapped,
        "velocities": vel,
        "types": np.array([0, 1, 0], dtype=np.int64),
        "masses": np.array([12.0, 16.0, 6.94], dtype=np.float64),
        "box": np.eye(3) * box_l,
        "bonds": np.array([[0, 1]], dtype=np.int64),
        "ion_indices": np.array([0, 2], dtype=np.int64),
    }
    win_unwrapped = dict(win_wrapped, positions=raw_unw)
    model = EquiTraj(
        n_types=2, lmax=1, channels=8, heads=2, n_rbf=8, cutoff=5.0, k=2,
        n_spatial=1, n_fusion=1, n_denoiser=1, head="flow", target_scaling="mass", stride_fs=10.0,
    )
    model.mass_dx_std.fill_(0.05)
    model.mass_v_std.fill_(0.005)
    res_w = align.posttrain_equitraj_transport(model, [win_wrapped], steps=2, unroll_m=2, sampling_steps=2, seed=7)
    res_u = align.posttrain_equitraj_transport(model, [win_unwrapped], steps=2, unroll_m=2, sampling_steps=2, seed=7)
    assert all(np.isfinite(h["total_loss"]) for h in res_w["history"])
    assert res_w["history"][0]["traj_loss"] == pytest.approx(res_u["history"][0]["traj_loss"], rel=1e-4)
    assert res_w["history"][0]["msd_loss"] == pytest.approx(res_u["history"][0]["msd_loss"], rel=1e-4)


def test_analysis_and_evaluation_edge_cases_and_forcefield_nograd():
    t = np.array([0.0, 10.0, 20.0])
    assert first_zero(t, np.array([-0.5, -0.2, 0.1])) is None
    assert first_zero(t, np.array([0.0, -0.2, 0.1])) == 0.0
    assert first_zero(t, np.array([1.0, -1.0, 0.0])) == pytest.approx(5.0)

    r = np.linspace(1.0, 5.0, 10)
    g_mono = np.linspace(0.0, 2.0, 10)  # peak at final bin
    assert analysis.first_minimum_after_peak(r, g_mono) == r[-1]

    freq, spec = analysis.vdos(np.zeros(8), dt_fs=10.0)
    assert len(freq) == len(spec) and np.all(spec == 0.0)

    # Periodic max_bond_deviation wraps across box
    box = torch.eye(3)[None] * 10.0
    pos_pbc = torch.tensor([[[0.1, 0.0, 0.0], [9.1, 0.0, 0.0]]])
    dev = max_bond_deviation(pos_pbc, torch.tensor([[0, 1]]), torch.tensor([1.0]), box=box)
    assert dev.item() == pytest.approx(0.0, abs=1e-6)

    # EquiFF.forces works inside torch.no_grad() and verlet_rollout handles save_every > n_steps
    ff = EquiFF(n_types=1, lmax=1, channels=8, heads=2, n_rbf=8, cutoff=4.0, n_spatial=1)
    x0 = torch.tensor([[[0.0, 0.0, 0.0], [2.5, 0.0, 0.0], [0.0, 2.5, 0.0]]])
    v0 = torch.zeros_like(x0)
    with torch.no_grad():
        f_val = ff.forces(x0, torch.zeros(3, dtype=torch.long), None)
    assert f_val.shape == (1, 3, 3) and torch.isfinite(f_val).all()
    vr = verlet_rollout(ff, x0, v0, torch.zeros(3, dtype=torch.long), None, torch.ones(3), n_steps=2, substeps=2, dt_fs=0.5, save_every=5)
    assert vr["positions"] is None and vr["steps_done"] == 2


def test_train_main_populates_mass_scaling_and_chemistry_exclusions(tmp_path, monkeypatch):
    from equitraj import train as train_mod

    data_dir = tmp_path / "mol_data"
    data_dir.mkdir()
    (data_dir / "config.yaml").write_text(
        yaml.safe_dump({"split": {"train": [0], "val": [0], "test": [0]}, "dt_fs": 1.0}),
        encoding="utf-8",
    )
    n_frames, n_atoms = 16, 3
    rng = np.random.default_rng(42)
    meta = {
        "version": 1,
        "units": {"charge": "e", "distance": "nm"},
        "charges": [0.4, -0.8, 0.4],
        "ff_types": ["H_w", "O_w", "H_w"],
        "molecule_ids": [0, 0, 0],
        "original_indices": [0, 1, 2],
        "bonds": [[0, 1], [1, 2]],
        "constraints": [],
        "drude_parent_map": [],
    }
    h5_path = data_dir / "traj_000.h5"
    with TrajWriter(
        h5_path, n_atoms=n_atoms, masses=[1.008, 15.999, 1.008], elements=["H", "O", "H"],
        attrs={"dt_fs": 1.0, "save_every": 1, "periodic": False, "complete": True},
        particle_metadata=meta,
    ) as w:
        base_nm = np.array([[0.096, 0.0, 0.0], [0.0, 0.0, 0.0], [-0.032, 0.090, 0.0]], dtype=np.float32)
        for f in range(n_frames):
            pos_nm = base_nm + 0.002 * rng.normal(size=base_nm.shape).astype(np.float32)
            vel_nm_ps = 0.2 * rng.normal(size=base_nm.shape).astype(np.float32)
            w.add(pos_nm, vel_nm_ps, np.zeros_like(pos_nm), 0.0, 1.0, np.eye(3, dtype=np.float32) * 2.0, float(f) * 0.001)

    out_dir = tmp_path / "run_out"
    cfg = {
        "seed": 0,
        "data_dir": str(data_dir),
        "out_dir": str(out_dir),
        "stride_steps": 1,
        "k": 2,
        "model": {
            "lmax": 1, "channels": 8, "heads": 2, "n_rbf": 8, "cutoff": 4.0,
            "n_spatial": 1, "n_fusion": 1, "n_denoiser": 1, "head": "flow",
            "target_scaling": "mass", "use_charges": True, "n_ff_types": "auto", "max_bond_hops": 2,
            "repulsion_prior": {"enabled": True, "percentile": 5.0},
        },
        "train": {
            "batch_size": 2, "lr": 1e-3, "steps": 1, "warmup": 1, "workers": 0,
            "unroll": [[0, 1]], "unroll_sampling_steps": 2,
            "overlap_penalty": {"weight": 0.05, "percentile": 5.0},
        },
        "eval": {"every": 1, "val_batches": 1, "rollout_starts": 1, "rollout_steps": 2, "sampling_steps": 2},
    }
    cfg_path = tmp_path / "train.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

    monkeypatch.setattr(sys, "argv", ["equitraj.train", "--config", str(cfg_path), "--device", "cpu", "--no_tensorboard"])
    train_mod.main()

    ck = torch.load(out_dir / "ckpt.pt", map_location="cpu", weights_only=False)
    assert ck["step"] == 1
    assert float(ck["model"]["mass_dx_std"]) != pytest.approx(1.0)
    assert float(ck["model"]["mass_v_std"]) != pytest.approx(1.0)
    # Bonded H-O (0.96 A) and 1-3 H-H (~1.51 A) are all excluded, so no nonbonded pairs exist in 1 water molecule -> rmin == 0
    assert torch.all(ck["model"]["prior.rmin"] == 0.0)
