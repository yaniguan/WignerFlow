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
