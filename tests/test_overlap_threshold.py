"""System-aware overlap crash threshold (issue #109)."""
from types import SimpleNamespace

import numpy as np
import torch

from equitraj.monitor import StabilityMonitor
from equitraj.rollout import min_pair_distance
from scripts.evaluate import DEFAULT_MIN_DIST_A, resolve_min_dist


def _argon_like_ds(spacing=3.75, n_side=3, frames=4, seed=0):
    rng = np.random.default_rng(seed)
    g = np.arange(n_side) * spacing
    lattice = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
    box = np.eye(3) * spacing * n_side
    pos = [np.stack([lattice + rng.normal(0, 0.05, lattice.shape) for _ in range(frames)])]
    return SimpleNamespace(pos=pos, boxes=[torch.as_tensor(box)], periodic=True,
                           types=np.zeros(len(lattice), dtype=np.int64), elements=["Ar"]), lattice, box


def test_default_rule_uses_data_contact_distance():
    ds, _, _ = _argon_like_ds()
    d, rule = resolve_min_dist(None, None, ds)
    assert "contact" in rule
    assert 2.5 < d < 3.0  # 0.75 x ~3.6 A


def test_cli_and_config_override_the_default():
    ds, _, _ = _argon_like_ds()
    assert resolve_min_dist(0.5, {"min_dist_A": 1.0}, ds) == (0.5, "cli")
    assert resolve_min_dist(None, {"min_dist_A": 1.0}, ds) == (1.0, "config")


def test_molecules_keep_half_angstrom():
    ds = SimpleNamespace(periodic=False)
    assert resolve_min_dist(None, None, ds) == (DEFAULT_MIN_DIST_A, "default 0.5 A")


def test_pair_at_two_angstrom_is_overlap_only_under_default_rule():
    ds, lattice, box = _argon_like_ds()
    x = torch.as_tensor(lattice, dtype=torch.float64).clone()
    x[1] = x[0] + 2.0 * torch.ones(3, dtype=torch.float64) / 3 ** 0.5  # toward the cell center
    bx = torch.as_tensor(box, dtype=torch.float64)[None]
    dmin = float(min_pair_distance(x[None], bx))
    assert abs(dmin - 2.0) < 1e-6
    default_thr, _ = resolve_min_dist(None, None, ds)
    assert dmin < default_thr       # flagged as overlap by the default rule
    assert not dmin < 0.5           # not flagged with --min_dist_A 0.5


def test_monitor_accepts_min_dist():
    import inspect

    assert "min_dist" in inspect.signature(StabilityMonitor).parameters


def _write_traj(path, n_frames, seed):
    from equitraj.trajfile import TrajWriter

    # trajectory files are in nm and nm/ps: 4 atoms 0.45 nm apart in a 0.9 nm box, ~0.3 nm/ps thermal speed
    rng = np.random.default_rng(seed)
    base = np.array([[0.0, 0.0, 0.0], [0.45, 0.0, 0.0], [0.0, 0.45, 0.0], [0.45, 0.45, 0.45]]) + 0.2
    v = rng.normal(0, 0.3, (4, 3))
    writer = TrajWriter(path, 4, [39.948] * 4, ["Ar"] * 4, dict(complete=True, dt_fs=5.0, save_every=1, periodic=True))
    for t in range(n_frames):
        pos = base + v * 0.005 * t + rng.normal(0, 0.001, (4, 3))
        writer.add(pos.astype(np.float32), v.astype(np.float32), np.zeros((4, 3)), 0.0, 0.1, np.eye(3) * 0.9,
                   t * 0.005)
    writer.close()


def test_evaluate_writes_overlap_threshold_and_min_pair_distances(tmp_path, monkeypatch):
    """End to end: a 2-step CPU training run, then scripts/evaluate.py records the threshold it used."""
    import json
    import sys

    import yaml

    from equitraj.train import main as train_main
    from scripts.evaluate import main as evaluate_main

    data_dir, run_dir = tmp_path / "data", tmp_path / "run"
    data_dir.mkdir()
    _write_traj(data_dir / "traj_000.h5", 24, 0)
    _write_traj(data_dir / "traj_001.h5", 24, 1)
    (data_dir / "config.yaml").write_text(yaml.safe_dump({"split": {"train": [0], "val": [1], "test": [1]}}))
    cfg = {"name": "overlap_eval", "seed": 0, "data_dir": str(data_dir), "stride_steps": 2, "k": 2,
           "model": {"head": "regression", "lmax": 1, "channels": 4, "heads": 2, "n_rbf": 4,
                     "cutoff": 4.0, "n_spatial": 1, "n_fusion": 1},
           "train": {"batch_size": 2, "lr": 1.0e-3, "steps": 2, "warmup": 1, "noise_sigma": 0.01,
                     "unroll": [[0, 1]], "backprop": "truncated", "workers": 0, "ckpt_minutes": 10000},
           "eval": {"every": 1000, "val_batches": 1, "rollout_steps": 1, "rollout_starts": 1, "sampling_steps": 1},
           "out_dir": str(run_dir)}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(sys, "argv", ["train", "--config", str(tmp_path / "config.yaml"), "--device", "cpu",
                                      "--no_tensorboard"])
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        train_main()
        for extra, rule in (([], "contact"), (["--min_dist_A", "1.25"], "cli")):
            out = tmp_path / ("eval_" + rule)
            evaluate_main(["--run", str(run_dir), "--ckpt", "ckpt.pt", "--steps", "4", "--seeds", "1",
                           "--starts", "2", "--device", "cpu", "--out", str(out), *extra])
            st = json.loads((out / "metrics.json").read_text())["stability"]
            assert rule in st["min_dist_rule"]
            if rule == "cli":
                assert st["min_dist_A"] == 1.25
            else:
                assert 2.0 < st["min_dist_A"] < 4.5  # 0.75 x the ~4.5 Å contact distance of the data
            dmins = st["min_pair_distance_per_rollout"]
            assert len(dmins) == 2
            assert all(d is None or d > 0 for d in dmins)
            assert any(d is not None for d in dmins)
    finally:
        torch.set_default_dtype(prev)
