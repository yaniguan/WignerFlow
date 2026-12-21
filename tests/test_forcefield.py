"""EquiFF: forces are the gradient of the energy, equivariant, translation invariant, and Verlet conserves the model's own energy."""

import json

import numpy as np
import pytest
import torch
import yaml
from e3nn import o3

from equitraj.forcefield import EquiFF, verlet_rollout
from equitraj.trajfile import TrajWriter


@pytest.fixture(autouse=True)
def _float64_dtype():
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        yield
    finally:
        torch.set_default_dtype(prev)


def build():
    return EquiFF(n_types=1, lmax=2, channels=16, heads=2, n_rbf=8, cutoff=4.0, n_spatial=1).eval()


def conf(n=8):
    torch.manual_seed(1)
    # a loose cluster so every atom has neighbours; no box
    return (torch.randn(1, n, 3) * 1.2), torch.zeros(n, dtype=torch.long)


def test_forces_match_finite_difference():
    m = build()
    x, t = conf()
    f = m.forces(x, t, None)
    eps = 1e-5
    for i, d in [(0, 0), (3, 2)]:
        xp, xm = x.clone(), x.clone()
        xp[0, i, d] += eps
        xm[0, i, d] -= eps
        num = -(m.atomic_energy(xp, t, None) - m.atomic_energy(xm, t, None)) / (2 * eps) * m.force_scale
        assert torch.allclose(f[0, i, d], num[0], atol=1e-6)


def test_forces_equivariant_and_translation_invariant():
    m = build()
    x, t = conf()
    f = m.forces(x, t, None)
    r = o3.rand_matrix()
    assert torch.allclose(m.forces(x @ r.T, t, None), f @ r.T, atol=1e-8)
    assert torch.allclose(m.forces(x + torch.tensor([1.0, -2.0, 0.5]), t, None), f, atol=1e-8)
    assert torch.allclose(f.sum(1), torch.zeros(1, 3), atol=1e-8)  # no net force: a consequence of translation invariance


def test_verlet_conserves_model_energy():
    m = build()
    x, t = conf()
    masses = torch.full((8,), 40.0)
    v = torch.randn(1, 8, 3) * 0.002
    e0 = m.atomic_energy(x, t, None).item() * m.force_scale.item() + 0.5 * (masses[None, :, None] * v**2).sum().item() * 1e4
    out = verlet_rollout(m, x, v, t, None, masses, n_steps=5, substeps=4, dt_fs=1.0, min_dist=0.0)
    x1, v1 = out["positions"][-1], out["velocities"][-1]
    e1 = m.atomic_energy(x1.double(), t, None).item() * m.force_scale.item() + 0.5 * (masses[None, :, None] * v1.double() ** 2).sum().item() * 1e4
    assert abs(e1 - e0) < 1e-3 * max(abs(e0), 1.0) + 0.5


def _write_ff_traj(path, n_frames, seed):
    # 4 argon atoms in a 0.9 nm box (nm, nm/ps); forces (kJ/mol/nm) saved on every frame
    rng = np.random.default_rng(seed)
    base = np.array([[0.0, 0.0, 0.0], [0.45, 0.0, 0.0], [0.0, 0.45, 0.0], [0.45, 0.45, 0.45]]) + 0.2
    v = rng.normal(0, 0.3, (4, 3))
    writer = TrajWriter(path, 4, [39.948] * 4, ["Ar"] * 4, dict(complete=True, dt_fs=5.0, save_every=1, periodic=True))
    for t in range(n_frames):
        pos = base + v * 0.005 * t + rng.normal(0, 0.001, (4, 3))
        writer.add(pos.astype(np.float32), v.astype(np.float32), rng.normal(0, 50.0, (4, 3)).astype(np.float32),
                   0.0, 0.1, np.eye(3) * 0.9, t * 0.005)
    writer.close()


def test_train_ff_writes_resumable_checkpoints_and_loads(tmp_path):
    """scripts/train_ff.py on a tiny synthetic data set: ckpt.pt + best.pt, resume, then load_model."""
    from equitraj.__main__ import main as cli_main
    from equitraj.evaluation import load_model
    from scripts.train_ff import main as train_ff

    data_dir, out_dir = tmp_path / "data", tmp_path / "FF"
    data_dir.mkdir()
    for i in range(3):
        _write_ff_traj(data_dir / f"traj_{i:03d}.h5", 12, i)
    (data_dir / "config.yaml").write_text(yaml.safe_dump({"split": {"train": [0], "val": [1], "test": [2]}}))
    cfg = {"kind": "ff", "name": "FF_tiny", "data_dir": str(data_dir), "seed": 0, "k": 1, "stride_steps": 2,
           "model": {"lmax": 1, "channels": 8, "heads": 2, "n_rbf": 4, "cutoff": 4.0, "n_spatial": 1},
           "train": {"batch_size": 2, "lr": 1.0e-3, "steps": 4, "warmup": 1, "eval_every": 2, "val_configs": 2},
           "out_dir": str(out_dir)}
    config_path = tmp_path / "ff.yaml"
    config_path.write_text(yaml.safe_dump(cfg))
    torch.set_default_dtype(torch.float32)  # the module fixture restores float64 afterwards

    train_ff(["--config", str(config_path), "--device", "cpu"])
    ck = torch.load(out_dir / "ckpt.pt", map_location="cpu", weights_only=False)
    assert ck["step"] == 4 and ck["elements"] == ["Ar"] and ck["cfg"]["kind"] == "ff"
    assert {"model", "optimizer", "best", "attention_version"} <= set(ck)
    assert (out_dir / "best.pt").is_file()
    log = [json.loads(line) for line in (out_dir / "log.jsonl").read_text().splitlines()]
    assert [r["step"] for r in log] == [2, 4]
    assert all(r["steps_per_s"] > 0 and r["samples_per_s"] == pytest.approx(2 * r["steps_per_s"]) for r in log)
    done = json.loads((out_dir / "done.json").read_text())
    assert done["resumed_from_step"] == 0 and done["steps_this_session"] == 4 and done["steps_per_s"] > 0
    assert done["peak_gpu_mem_MiB"] is None  # CPU run

    # longer schedule, same out_dir: continues from ckpt.pt (through the `python -m equitraj train-ff` entry point)
    cfg["train"]["steps"] = 6
    config_path.write_text(yaml.safe_dump(cfg))
    assert cli_main(["train-ff", "--config", str(config_path), "--device", "cpu"]) == 0
    assert torch.load(out_dir / "ckpt.pt", map_location="cpu", weights_only=False)["step"] == 6
    done = json.loads((out_dir / "done.json").read_text())
    assert done["resumed_from_step"] == 4 and done["steps_this_session"] == 2
    assert [json.loads(line)["step"] for line in (out_dir / "log.jsonl").read_text().splitlines()] == [2, 4, 6]

    train_ff(["--config", str(config_path), "--device", "cpu", "--no-resume"])
    assert json.loads((out_dir / "done.json").read_text())["resumed_from_step"] == 0

    model, loaded_cfg, ds, step = load_model(str(out_dir), "best.pt", torch.device("cpu"))
    assert isinstance(model, EquiFF) and loaded_cfg["kind"] == "ff" and step in (2, 4, 6)
    pos = torch.tensor(np.array(ds.pos[0][:1]), dtype=torch.float32)
    forces = model.forces(pos, ds.types, ds.boxes[0][None])
    assert forces.shape == (1, 4, 3) and torch.isfinite(forces).all()
