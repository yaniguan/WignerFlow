"""Generating-function head (issue #124): symplecticity, momentum, fixed-point counter, training smoke."""
import sys

import numpy as np
import pytest
import torch
import yaml

from equitraj.genfunc import GenFuncTraj, model_map, symplecticity_residual
from equitraj.model import make_model
from equitraj.trajfile import TrajWriter

AR_MASS = 39.948
SMALL = dict(lmax=1, channels=8, heads=2, n_rbf=8, cutoff=4.0, n_spatial=1)


def _scale(model):
    # unit-scale buffers make S_θ negligible; these give a correction of a few % of the 50 fs step
    model.out_dx_std.fill_(0.05)
    model.out_v_std.fill_(0.001)
    model.v_std.fill_(0.003)
    model.dx_std.fill_(0.15)
    return model


def _cluster(seed=0):
    """4 argon atoms (no box) about 3.8 Å apart with thermal momenta (amu Å/fs), float64."""
    g = torch.Generator().manual_seed(seed)
    q = torch.tensor([[0.0, 0.0, 0.0], [3.8, 0.0, 0.0], [0.0, 3.8, 0.0], [0.0, 0.0, 3.8]], dtype=torch.float64)
    q = q + 0.1 * torch.randn(4, 3, generator=g, dtype=torch.float64)
    v = 0.003 * torch.randn(4, 3, generator=g, dtype=torch.float64)
    masses = torch.full((4,), AR_MASS, dtype=torch.float64)
    return q, (v - v.mean(0)) * AR_MASS, torch.zeros(4, dtype=torch.long), masses


def _model(arch, **kw):
    torch.manual_seed(0)
    return _scale(make_model(n_types=1, k=1, stride_fs=50.0, arch=arch, **SMALL, **kw).double())


def test_genfunc_map_is_symplectic_and_regression_map_is_not():
    torch.set_num_threads(1)  # many tiny backward passes; extra threads only add overhead
    q, p, types, masses = _cluster()
    gf = _model("genfunc")
    res_gf = symplecticity_residual(model_map(gf, types, None, masses, n_iter=8), q, p, masses)
    reg = _model("equi", head="regression", n_fusion=1)
    res_reg = symplecticity_residual(model_map(reg, types, None, masses), q, p, masses)
    assert res_gf < 1e-10
    assert res_reg > 1e-3
    assert res_reg > 1e6 * res_gf


def test_genfunc_conserves_total_momentum_in_a_periodic_box():
    q, p, types, masses = _cluster(1)
    box = torch.eye(3, dtype=torch.float64)[None] * 9.0
    gf = _model("genfunc")
    v = p / AR_MASS
    dx, v_new = gf.predict(q[None, None], v[None, None], types, box, masses)
    dp_atom = masses[:, None] * (v_new[0] - v)
    assert float(dp_atom.abs().max()) > 1e-7  # S_θ really moved the momenta of single atoms
    assert float(dp_atom.sum(0).abs().max()) < 1e-6 * float(dp_atom.abs().max())  # but not their sum


def test_non_convergence_counter():
    q, p, types, masses = _cluster(2)
    v = (p / AR_MASS)[None, None]
    gf = _model("genfunc", n_iter=1, tol=1e-12)
    gf.predict(q[None, None], v, types, None, masses)
    assert gf.n_solves == 1 and gf.n_not_converged == 1
    assert not bool(gf.last_converged[0])
    gf.n_iter, gf.tol = 20, 1e-4
    gf.predict(q[None, None], v, types, None, masses)
    assert gf.n_solves == 2 and gf.n_not_converged == 1
    assert bool(gf.last_converged[0])


def test_argon_config_builds_the_genfunc_head():
    with open("configs/argon/B_genfunc.yaml", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    model = make_model(n_types=1, k=cfg["k"], stride_fs=50.0, **cfg["model"])
    assert isinstance(model, GenFuncTraj) and model.head_type == "genfunc"


def test_genfunc_rejects_history_longer_than_one():
    with pytest.raises(ValueError):
        GenFuncTraj(n_types=1, k=3, **SMALL)


def test_fast_rollout_rejects_the_genfunc_head():
    from equitraj.fast import FastRollout

    with pytest.raises(ValueError, match="FastRollout supports"):
        FastRollout(_model("genfunc"))


def _write_traj(path, n_frames, seed):
    # trajectory files are in nm and nm/ps: 4 atoms 0.45 nm apart in a 0.9 nm box, ~0.3 nm/ps thermal speed
    rng = np.random.default_rng(seed)
    base = np.array([[0.0, 0.0, 0.0], [0.45, 0.0, 0.0], [0.0, 0.45, 0.0], [0.45, 0.45, 0.45]]) + 0.2
    v = rng.normal(0, 0.3, (4, 3))
    writer = TrajWriter(path, 4, [AR_MASS] * 4, ["Ar"] * 4, dict(complete=True, dt_fs=5.0, save_every=1, periodic=True))
    for t in range(n_frames):
        pos = base + v * 0.005 * t + rng.normal(0, 0.001, (4, 3))
        writer.add(pos.astype(np.float32), v.astype(np.float32), np.zeros((4, 3)), 0.0, 0.1, np.eye(3) * 0.9,
                   t * 0.005)
    writer.close()


def test_train_two_steps_with_arch_genfunc(tmp_path, monkeypatch):
    from equitraj.train import main

    data_dir, out_dir = tmp_path / "data", tmp_path / "run"
    data_dir.mkdir()
    _write_traj(data_dir / "traj_000.h5", 24, 0)
    _write_traj(data_dir / "traj_001.h5", 12, 1)
    (data_dir / "config.yaml").write_text(yaml.safe_dump({"split": {"train": [0], "val": [1], "test": []}}))
    cfg = {"name": "genfunc_smoke", "seed": 0, "data_dir": str(data_dir), "stride_steps": 2, "k": 1,
           "model": {"arch": "genfunc", **SMALL, "n_iter": 2},
           "train": {"batch_size": 2, "lr": 1.0e-3, "steps": 2, "warmup": 1, "noise_sigma": 0.01,
                     "unroll": [[0, 1]], "backprop": "truncated", "workers": 0, "ckpt_minutes": 10000},
           "eval": {"every": 2, "val_batches": 1, "rollout_steps": 2, "rollout_starts": 1, "sampling_steps": 1},
           "out_dir": str(out_dir)}
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(sys, "argv", ["train", "--config", str(config_path), "--device", "cpu", "--no_tensorboard"])
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        main()
    finally:
        torch.set_default_dtype(prev)
    ckpt = torch.load(out_dir / "ckpt.pt", map_location="cpu", weights_only=False)
    assert ckpt["step"] == 2
    assert ckpt["cfg"]["model"]["arch"] == "genfunc"
    assert all(torch.isfinite(t).all() for t in ckpt["model"].values() if torch.is_tensor(t) and t.is_floating_point())



def test_evaluate_genfunc_is_deterministic_and_logs_convergence(tmp_path, monkeypatch):
    """Issue #129: genfunc is deterministic (seeds_per_start == 1) and logs solve counters."""
    import json
    from equitraj.train import main as train_main
    from scripts.evaluate import main as eval_main

    data_dir, out_dir = tmp_path / "data", tmp_path / "run"
    data_dir.mkdir()
    _write_traj(data_dir / "traj_000.h5", 24, 0)
    _write_traj(data_dir / "traj_001.h5", 24, 1)
    _write_traj(data_dir / "traj_002.h5", 24, 2)
    (data_dir / "config.yaml").write_text(yaml.safe_dump({"split": {"train": [0], "val": [1], "test": [2]}}))
    cfg = {"name": "genfunc_eval_smoke", "seed": 0, "data_dir": str(data_dir), "stride_steps": 2, "k": 1,
           "model": {"arch": "genfunc", **SMALL, "n_iter": 2},
           "train": {"batch_size": 2, "lr": 1.0e-3, "steps": 2, "warmup": 1, "noise_sigma": 0.01,
                     "unroll": [[0, 1]], "backprop": "truncated", "workers": 0, "ckpt_minutes": 10000},
           "eval": {"every": 2, "val_batches": 1, "rollout_steps": 2, "rollout_starts": 1, "sampling_steps": 1},
           "out_dir": str(out_dir)}
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(sys, "argv", ["train", "--config", str(config_path), "--device", "cpu", "--no_tensorboard"])
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        train_main()
        eval_out = tmp_path / "eval_out"
        eval_main([
            "--run", str(out_dir),
            "--ckpt", str(out_dir / "ckpt.pt"),
            "--device", "cpu",
            "--steps", "3",
            "--starts", "1",
            "--seeds", "5",
            "--out", str(eval_out),
        ])
        # FastRollout does not support the genfunc head: --fast and reduced precision are argument errors
        for extra in (["--fast"], ["--precision", "bf16"]):
            with pytest.raises(SystemExit) as exc:
                eval_main(["--run", str(out_dir), "--ckpt", str(out_dir / "ckpt.pt"), "--device", "cpu",
                           "--steps", "3", "--starts", "1", "--out", str(tmp_path / "eval_fast"), *extra])
            assert exc.value.code == 2
    finally:
        torch.set_default_dtype(prev)

    metrics = json.loads((eval_out / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["head"] == "genfunc"
    assert metrics["seeds_per_start"] == 1
    assert metrics["n_rollouts"] == 1
    assert metrics["v0_verdict"] == "not applicable (short run)"
    assert metrics["fast_rollout"] is False
    gf_info = metrics["genfunc"]
    assert gf_info is not None
    assert gf_info["n_solves"] >= 3
    assert gf_info["n_not_converged"] >= 0
    assert gf_info["n_iter"] == 2 and "tol" in gf_info


def test_genfunc_symplecticity_ckpt_loads_scales_and_rejects_cutoff(tmp_path):
    from scripts.genfunc_symplecticity import main as symp_main

    model_cfg = {"arch": "genfunc", "channels": 8, "layers": 1, "cutoff": 5.0, "n_rbf": 8,
                 "n_iter": 3, "tol": 1e-6}
    stride_fs = 50.0
    torch.manual_seed(0)
    gf = make_model(n_types=1, k=1, stride_fs=stride_fs, **model_cfg)
    gf.v_std.fill_(0.0042)
    gf.dx_std.fill_(0.21)
    gf.out_v_std.fill_(0.00042)
    gf.out_dx_std.fill_(0.021)
    ckpt_path = tmp_path / "best.pt"
    torch.save({
        "model": gf.state_dict(),
        "step": 42,
        "stride_fs": stride_fs,
        "elements": ["Ar"],
        "cfg": {"k": 1, "stride_steps": 10, "model": model_cfg},
    }, ckpt_path)

    with pytest.raises(SystemExit) as exc:
        symp_main(["--ckpt", str(ckpt_path), "--cutoff", "4.0"])
    assert exc.value.code == 2

    out_path = tmp_path / "symp.json"
    rep = symp_main(["--ckpt", str(ckpt_path), "--fcc_m", "2", "--n_iter", "8", "--threads", "1",
                     "--out", str(out_path)])
    assert rep["checkpoint"] == str(ckpt_path)
    assert rep["train_step"] == 42
    assert rep["scales"]["v_std_A_per_fs"] == pytest.approx(0.0042, rel=1e-5)
    assert rep["maps"]["genfunc_n_iter8"]["symplecticity_residual"] < 1e-4
