"""Baseline: a learned equivariant force field plus a velocity Verlet integrator.

EquiFF has the same encoder blocks as EquiTraj (SO(2) graph attention, l_max = 2) but a different job: it predicts one scalar
energy per atom from a single frame, E = sum of atomic energies, and the forces are F = -dE/dx, so they are conservative and
equivariant by construction. It is trained on forces only. A rollout then integrates with velocity Verlet using small
substeps, i.e. the standard "machine-learned force field + integrator" pipeline.

This is the comparison that matters for a trajectory generator: one model call per stride (EquiTraj) against
`substeps` force evaluations per stride (EquiFF + Verlet).

Units: positions Å, velocities Å/fs, energies kJ/mol, forces kJ/mol/Å, masses amu.
"""

import time

import torch
import torch.nn as nn

from equitraj import so3
from equitraj.layers import MLP
from equitraj.model import EquiTraj, build_graph
from equitraj.units import AMU_A2_PER_FS2_TO_KJ_PER_MOL
from equitraj.verlet_cache import BatchedVerletSkinNeighborList, VerletSkinNeighborList


def _graph_from_neighbor_cache(pos, box, lmax, neighbor_cache):
    """Build compact equivariant frame graph from a VerletSkinNeighborList or BatchedVerletSkinNeighborList."""
    if isinstance(neighbor_cache, BatchedVerletSkinNeighborList):
        src, dst, vec, dist = neighbor_cache.query_with_dist(pos, box)
    else:
        b, n, _ = pos.shape
        if b == 1:
            bx0 = None if box is None else (box[0] if box.ndim == 3 else box)
            src, dst, vec, dist = neighbor_cache.query_with_dist(pos[0], bx0)
        else:
            srcs, dsts, vecs, dists = [], [], [], []
            for f in range(b):
                bxf = None if box is None else (box[f] if box.ndim == 3 else box)
                s, d, v, di = neighbor_cache.query_with_dist(pos[f], bxf)
                srcs.append(s + f * n)
                dsts.append(d + f * n)
                vecs.append(v)
                dists.append(di)
            src, dst = torch.cat(srcs), torch.cat(dsts)
            vec, dist = torch.cat(vecs), torch.cat(dists)
    w_blocks, sh_m0 = so3.edge_wigner_blocks(vec, lmax)
    return {
        "src": src,
        "dst": dst,
        "vec": vec,
        "dist": dist,
        "wigner_blocks": w_blocks,
        "sh_m0": sh_m0,
    }


class EquiFF(nn.Module):
    def __init__(self, n_types, lmax=2, channels=64, heads=8, n_rbf=32, cutoff=6.0, n_spatial=3, parity=True,
                 neighbor_method="brute_force", attention_version="v1", **_unused):
        super().__init__()
        # reuse the encoder pieces of EquiTraj, then drop what a force field does not need
        net = EquiTraj(n_types, lmax=lmax, channels=channels, heads=heads, n_rbf=n_rbf, cutoff=cutoff, k=1,
                       n_spatial=n_spatial, n_fusion=0, head="regression", parity=parity,
                       neighbor_method=neighbor_method, attention_version=attention_version)
        for name in ["temporal", "fusion", "readout", "y_out"]:
            delattr(net, name)
        self.net = net
        self.attention_version = attention_version
        self.lmax, self.cutoff, self.neighbor_method = lmax, cutoff, neighbor_method
        self.energy = MLP([channels, channels, 1])
        self.register_buffer("force_scale", torch.ones(1))  # std of the training forces, kJ/mol/Å

    def atomic_energy(self, pos, types, box, *, neighbor_cache=None):
        """pos: (B, N, 3). Returns the energy of each system (B,), in units of force_scale * Å."""
        b, n, _ = pos.shape
        if neighbor_cache is not None:
            graph = _graph_from_neighbor_cache(pos, box, self.lmax, neighbor_cache)
        else:
            graph = build_graph(pos, box, self.cutoff, self.lmax, self.neighbor_method)
        tf = types.repeat(b)
        zero = torch.zeros(b * n, 3, dtype=pos.dtype, device=pos.device)
        x = self.net.embed(tf, zero, zero, graph, b * n)
        for blk in self.net.spatial:
            x = blk(x, graph)
        return self.energy(x[:, 0, :]).view(b, n).sum(1)

    def forces(self, pos, types, box, create_graph=False, *, neighbor_cache=None):
        """F = -dE/dx in kJ/mol/Å, shape (B, N, 3)."""
        with torch.inference_mode(False):
            with torch.enable_grad():
                if pos.requires_grad and not pos.is_inference():
                    pos_g = pos
                else:
                    pos_g = pos.detach().clone().requires_grad_(True)
                box_g = None if box is None else (box.detach().clone() if box.is_inference() else box)
                types_g = types.detach().clone() if types.is_inference() else types
                e = self.atomic_energy(pos_g, types_g, box_g, neighbor_cache=neighbor_cache).sum()
                (g,) = torch.autograd.grad(e, pos_g, create_graph=create_graph)
                scale = self.force_scale.detach().clone() if self.force_scale.is_inference() else self.force_scale
                return -g * scale


def verlet_rollout(model, pos, vel, types, box, masses, n_steps, substeps, dt_fs, save_every=1, min_dist=0.5, t_max=None,
                   t_min=None, bonds=None, bond_r0=None, max_bond_dev=0.5, check_every=10, n_constraints=0,
                   excluded_pairs=None, history=20, *, use_verlet_skin=True, skin=1.2, neighbor_cache=None):
    """Velocity Verlet with the learned forces. One output step = `substeps` Verlet steps of dt_fs (= one stride).

    pos, vel: (B, N, 3) the current frame (not a context window). Returns the same dict as rollout.rollout so that
    scripts/evaluate.py can analyse it unchanged. Positions are accumulated in float64.
    When `use_verlet_skin=True` (default), reuses an exact `BatchedVerletSkinNeighborList` across substeps.
    """
    from equitraj.monitor import StabilityMonitor

    param = next(model.parameters())
    device, dtype = param.device, param.dtype
    b = pos.shape[0]
    x = pos.to(device, torch.float64)
    v = vel.to(device, torch.float64)
    types, masses = types.to(device), masses.to(device).double()
    box = None if box is None else box.to(device)
    box_dt = None if box is None else box.to(dtype)
    inv_m = 1.0 / (masses * AMU_A2_PER_FS2_TO_KJ_PER_MOL)  # Å/fs^2 per (kJ/mol/Å)

    nl_cache = neighbor_cache
    if nl_cache is None and use_verlet_skin and hasattr(model, "cutoff"):
        nl_cache = BatchedVerletSkinNeighborList(float(model.cutoff), float(skin))

    def acc(xx):
        if nl_cache is not None:
            f = model.forces(xx.to(dtype), types, box_dt, neighbor_cache=nl_cache)
        else:
            f = model.forces(xx.to(dtype), types, box_dt)
        return f.double() * inv_m[None, :, None]

    monitor = StabilityMonitor(
        types, masses.float(), box=box, min_dist=min_dist, t_max=t_max, t_min=t_min,
        bonds=bonds, bond_r0=bond_r0, max_bond_dev=max_bond_dev, history=history,
        stride_fs=float(substeps) * float(dt_fs), n_constraints=n_constraints,
        excluded_pairs=excluded_pairs,
    )
    crash = torch.full((b,), -1, dtype=torch.long, device=device)
    saved_x, saved_v = [], []
    a = acc(x)
    t0 = time.time()
    for step in range(1, n_steps + 1):
        for _ in range(substeps):
            v = v + 0.5 * dt_fs * a
            x = x + dt_fs * v
            a = acc(x)
            v = v + 0.5 * dt_fs * a
        if step % save_every == 0:
            saved_x.append(x.float().cpu())
            saved_v.append(v.float().cpu())
        if step % check_every == 0 or step == n_steps:
            bad = monitor.check(step, x, v.float())
            crash = torch.where((crash < 0) & bad, torch.full_like(crash, step), crash)
            if (crash >= 0).all():
                break
    if device.type == "cuda":
        torch.cuda.synchronize()
    out = {
        "positions": torch.stack(saved_x) if saved_x else None,
        "velocities": torch.stack(saved_v) if saved_v else None,
        "crash_step": crash.cpu(),
        "steps_done": step,
        "wall_s": time.time() - t0,
        "diagnostics": monitor.diagnostics(),
    }
    if nl_cache is not None:
        out["neighbor_rebuilds"] = int(nl_cache.rebuilds)
        out["neighbor_calls"] = int(nl_cache.calls)
        out["neighbor_rebuild_fraction"] = float(nl_cache.rebuild_fraction)
    return out
