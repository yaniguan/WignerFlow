"""Regression tests for batched PBC shapes, hybrid chunk parity, and analysis edge cases (#91)."""

import pytest
import torch

pytest.importorskip("e3nn")

from equitraj.energy import lj_potential
from equitraj.model import EquiTraj, make_model, remove_com
from equitraj.rollout import max_bond_deviation, temperature


def test_max_bond_deviation_batched_boxes_and_empty_bonds():
    # System 0 has box L=10 (atoms at 0.1 and 9.1 -> wrapped bond length 1.0, dev 0.0)
    # System 1 has box L=20 (atoms at 0.1 and 9.1 -> wrapped bond length 9.0, dev 8.0)
    pos = torch.tensor([
        [[0.1, 0.0, 0.0], [9.1, 0.0, 0.0], [0.1, 1.0, 0.0]],
        [[0.1, 0.0, 0.0], [9.1, 0.0, 0.0], [0.1, 1.0, 0.0]],
    ], dtype=torch.float64)
    boxes = torch.stack([torch.eye(3, dtype=torch.float64) * 10.0, torch.eye(3, dtype=torch.float64) * 20.0])
    bonds = torch.tensor([[0, 1], [0, 2]], dtype=torch.long)
    r0 = torch.tensor([1.0, 1.0], dtype=torch.float64)

    dev = max_bond_deviation(pos, bonds, r0, box=boxes)
    assert dev.shape == (2,)
    assert dev[0].item() == pytest.approx(0.0, abs=1e-9)
    assert dev[1].item() == pytest.approx(8.0, abs=1e-9)

    empty_dev = max_bond_deviation(pos, torch.zeros((0, 2), dtype=torch.long), torch.zeros(0), box=boxes)
    assert empty_dev.shape == (2,) and torch.all(empty_dev == 0)

    # Single-atom temperature returns finite 0 instead of NaN/Inf
    t_one = temperature(torch.ones(2, 1, 3), torch.tensor([40.0]))
    assert t_one.shape == (2,) and torch.isfinite(t_one).all()


def test_lj_potential_batched_per_frame_boxes():
    # Test both B == N (2 systems, 2 atoms) and B != N (3 systems, 2 atoms)
    pos2 = torch.tensor([
        [[0.0, 0.0, 0.0], [7.4, 0.0, 0.0]],
        [[0.0, 0.0, 0.0], [7.4, 0.0, 0.0]],
    ], dtype=torch.float64)
    boxes2 = torch.stack([torch.eye(3) * 14.0, torch.eye(3) * 30.0])
    u_batch = lj_potential(pos2, boxes2)
    u0 = lj_potential(pos2[0:1], boxes2[0])
    u1 = lj_potential(pos2[1:2], boxes2[1])
    assert u_batch.shape == (2,)
    assert u_batch[0].item() == pytest.approx(u0.item(), rel=1e-12)
    assert u_batch[1].item() == pytest.approx(u1.item(), rel=1e-12)
    assert abs(u_batch[0].item() - u_batch[1].item()) > 1e-3

    pos3 = torch.cat([pos2, pos2[:1]], dim=0)
    boxes3 = torch.cat([boxes2, boxes2[:1]], dim=0)
    u3 = lj_potential(pos3, boxes3)
    assert u3.shape == (3,) and torch.isfinite(u3).all()


def test_pbc_lattice_shift_and_per_graph_remove_com():
    box = (torch.eye(3, dtype=torch.float64) * 14.0)[None]
    pos_unw = torch.tensor([[
        [[13.8, 1.0, 1.0], [2.0, 2.0, 2.0]],
        [[14.1, 1.0, 1.0], [2.1, 2.0, 2.0]],
        [[14.4, 1.0, 1.0], [2.2, 2.0, 2.0]],
    ]], dtype=torch.float64)
    # Uniform integer lattice shift of atom 0 across all k frames preserves unwrapped displacements
    pos_shift = pos_unw.clone()
    pos_shift[:, :, 0, 0] -= 14.0
    vel = torch.full_like(pos_unw, 0.01)
    types = torch.zeros(2, dtype=torch.long)
    masses = torch.tensor([40.0, 40.0], dtype=torch.float64)

    for arch in ("equi", "plain"):
        m = make_model(n_types=1, k=3, stride_fs=10.0, arch=arch, lmax=1, channels=8, heads=2,
                       n_rbf=8, cutoff=5.0, n_spatial=1, n_fusion=1, n_denoiser=1, head="regression").double().eval()
        dx_u, v_u = m.predict(pos_unw, vel, types, box, masses)
        dx_s, v_s = m.predict(pos_shift, vel, types, box, masses)
        assert torch.allclose(dx_u, dx_s, atol=1e-10)
        assert torch.allclose(v_u, v_s, atol=1e-10)

    # Missing bonds when max_bond_hops > 0 raises a clear ValueError
    m_bonds = EquiTraj(n_types=1, lmax=1, channels=8, heads=2, n_rbf=8, cutoff=5.0, k=3,
                       n_spatial=1, n_fusion=1, head="regression", max_bond_hops=2).double().eval()
    with pytest.raises(ValueError, match="bonds required"):
        m_bonds.predict(pos_unw, vel, types, box, masses)
    dx_ok, _ = m_bonds.predict(pos_unw, vel, types, box, masses, bonds=[])
    assert torch.isfinite(dx_ok).all()

    # Per-graph remove_com removes COM independently on flat (M, 3) node arrays
    vec_flat = torch.tensor([[1.0, 0.0, 0.0], [3.0, 0.0, 0.0], [-2.0, 1.0, 0.0], [-4.0, -1.0, 0.0]])
    m_flat = torch.tensor([1.0, 1.0, 2.0, 2.0])
    batch = torch.tensor([0, 0, 1, 1], dtype=torch.long)
    cleaned = remove_com(vec_flat, m_flat, batch=batch, n_graphs=2)
    assert torch.allclose((cleaned[:2] * m_flat[:2, None]).sum(0), torch.zeros(3), atol=1e-6)
    assert torch.allclose((cleaned[2:] * m_flat[2:, None]).sum(0), torch.zeros(3), atol=1e-6)


