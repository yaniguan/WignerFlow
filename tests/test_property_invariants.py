"""Randomized property tests for bugs we fixed before.

Each test turns one fixed bug class into a rule that must always hold, then throws many
random and extreme inputs at the code. Inputs come from seeded NumPy generators, so a
failure prints the seed and the case index and can be replayed exactly.

Knobs (environment variables):
    STRESS_EXAMPLES  random cases per property (default 50; use 500 for a long local run)
    STRESS_SEED      base seed (default 20261201)

The bug catalog behind these tests is in docs/BUG_CLASSES.md.
"""

from __future__ import annotations

import os
import random
import zlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from equitraj import analysis
from equitraj.energy import R_CUT, lj_potential
from equitraj.evaluation import first_zero
from equitraj.layers import (
    ATTENTION_VERSION_ENV,
    VALID_ATTENTION_VERSIONS,
    MissingAttentionVersion,
    resolve_attention_version,
)
from equitraj.model import remove_com
from equitraj.monitor import REASONS, StabilityMonitor
from equitraj.neighbors import brute_force, cell_list, minimum_image
from equitraj.pair_masks import bond_hop_matrix, exclusions_from_bonds
from equitraj.rollout import max_bond_deviation, min_pair_distance, temperature
from equitraj.thermostat import csvr
from equitraj.train import (
    EpochBatchSampler,
    SpikeGuard,
    apply_resume_rng,
    capture_rng_state,
    selection_score,
)
from equitraj.verlet_cache import BatchedVerletSkinNeighborList, VerletSkinNeighborList

F64 = torch.float64
N_EXAMPLES = max(1, int(os.environ.get("STRESS_EXAMPLES", "50")))
BASE_SEED = int(os.environ.get("STRESS_SEED", "20261201"))


def cases(name, n=None):
    """Yield (label, rng) pairs. The seed depends only on BASE_SEED, the property name and the index."""
    n = N_EXAMPLES if n is None else max(1, int(n))
    for i in range(n):
        seed = (BASE_SEED * 1_000_003 + zlib.crc32(name.encode()) + i) % (2**63)
        yield f"{name}[case={i} seed={seed}]", np.random.default_rng(seed)


def rand_box(rng, *, triclinic, lo=8.0, hi=30.0):
    """Random box with rows as box vectors. Triclinic tilt stays below 30 % of the box length."""
    lengths = rng.uniform(lo, hi, size=3)
    box = np.diag(lengths)
    if triclinic:
        box[1, 0] = rng.uniform(-0.3, 0.3) * lengths[0]
        box[2, 0] = rng.uniform(-0.3, 0.3) * lengths[0]
        box[2, 1] = rng.uniform(-0.3, 0.3) * lengths[1]
    return torch.as_tensor(box, dtype=F64)


def perp_widths(box):
    a, b, c = box[0], box[1], box[2]
    vol = torch.abs(torch.dot(a, torch.linalg.cross(b, c)))
    return vol / torch.stack([torch.linalg.norm(torch.linalg.cross(b, c)),
                              torch.linalg.norm(torch.linalg.cross(c, a)),
                              torch.linalg.norm(torch.linalg.cross(a, b))])


def edge_dict(src, dst, vec):
    return {(int(s), int(d)): v for s, d, v in zip(src.tolist(), dst.tolist(), vec)}


def assert_same_graph(label, got, ref, atol):
    g, r = edge_dict(*got), edge_dict(*ref)
    assert g.keys() == r.keys(), f"{label}: edge sets differ (missing {sorted(r.keys() - g.keys())[:5]}, extra {sorted(g.keys() - r.keys())[:5]})"
    for key, v in r.items():
        assert torch.allclose(g[key].to(v.dtype), v, atol=atol, rtol=0), f"{label}: vec mismatch on edge {key}"


# ---------------------------------------------------------------- PBC (#87, #91, #95, issue #91)

def test_minimum_image_lands_in_the_reference_cell_and_is_lattice_invariant():
    """Bug class: periodic unwrapping and minimum-image errors (PR #87, PR #95 / issue #91).

    Rule: for any box (orthorhombic or triclinic) the wrapped vector has fractional
    coordinates in [-0.5, 0.5], differs from the input by a whole lattice vector, and does
    not change when integer box vectors are added to the input.
    Inputs: random boxes 8-30 A with tilt, displacement vectors from 1e-9 A up to 1e4 box
    lengths, and random integer lattice shifts in [-1000, 1000].
    """
    for label, rng in cases("minimum_image"):
        box = rand_box(rng, triclinic=bool(rng.integers(2)))
        n = int(rng.integers(1, 40))
        scale = 10.0 ** rng.uniform(-9, 4)
        dr = torch.as_tensor(rng.normal(size=(n, 3)) * scale * 20.0, dtype=F64)
        out = minimum_image(dr, box)
        inv = torch.linalg.inv(box)
        frac = out @ inv
        assert torch.isfinite(out).all(), label
        assert (frac.abs() <= 0.5 + 1e-9).all(), f"{label}: fractional coordinate outside [-0.5, 0.5]"
        k = (dr - out) @ inv
        assert torch.allclose(k, torch.round(k), atol=1e-6 * max(1.0, scale)), f"{label}: change is not a lattice vector"
        shift = torch.as_tensor(rng.integers(-1000, 1001, size=(n, 3)), dtype=F64) @ box
        out2 = minimum_image(dr + shift, box)
        # equal up to an image when a point sits exactly on the cell face
        diff = (out2 - out) @ inv
        assert torch.allclose(diff, torch.round(diff), atol=1e-6 * max(1.0, scale)), label
        assert torch.allclose(out2.norm(dim=-1), out.norm(dim=-1), atol=1e-6 * max(1.0, scale)), label


def test_numpy_minimum_image_matches_torch_for_orthorhombic_boxes():
    """Bug class: two minimum-image helpers drifting apart (PR #87 periodic unwrapping).

    Rule: analysis.minimum_image (NumPy, used by RDF and analysis) and neighbors.minimum_image
    (torch, used by the model) give the same distances, and every component is at most L/2.
    Inputs: random orthorhombic boxes, vectors up to 1e3 box lengths, and None (no PBC).
    """
    for label, rng in cases("np_vs_torch_minimum_image"):
        lengths = rng.uniform(2.0, 40.0, size=3)
        dr = rng.normal(size=(int(rng.integers(1, 50)), 3)) * lengths * 10.0 ** rng.uniform(-3, 3)
        a = analysis.minimum_image(dr, lengths)
        b = minimum_image(torch.as_tensor(dr), torch.as_tensor(np.diag(lengths))).numpy()
        assert np.all(np.abs(a) <= lengths / 2 + 1e-9), label
        assert np.allclose(np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1), atol=1e-7), label
        assert np.array_equal(analysis.minimum_image(dr, None), dr), label


def test_min_pair_distance_equals_exhaustive_image_search():
    """Bug class: overlap check using the wrong image or wrong threshold (issue #109, PR #91).

    Rule: min_pair_distance equals an exhaustive search over the 27 nearest images, is
    unchanged by random whole-box jumps of single atoms and by a global translation, and
    ignores pairs that are excluded.
    Inputs: orthorhombic boxes 6-25 A, 2-30 atoms placed anywhere (including far outside the
    cell), atoms stacked on top of each other, and random symmetric exclusion masks.
    """
    images = torch.cartesian_prod(*[torch.arange(-1, 2, dtype=F64)] * 3)
    for label, rng in cases("min_pair_distance"):
        lengths = torch.as_tensor(rng.uniform(6.0, 25.0, size=3), dtype=F64)
        box = torch.diag(lengths)
        n = int(rng.integers(2, 31))
        x = torch.as_tensor(rng.uniform(-3, 4, size=(n, 3)), dtype=F64) * lengths
        if rng.random() < 0.2:
            x[1] = x[0]  # exact overlap
        got = min_pair_distance(x[None], box[None])[0]
        wrapped = torch.remainder(x, lengths)
        dr = wrapped[:, None, None, :] - wrapped[None, :, None, :] + images[None, None] * lengths
        d = dr.norm(dim=-1).amin(dim=-1)
        d.fill_diagonal_(float("inf"))
        assert torch.isclose(got, d.min(), atol=1e-9), f"{label}: {got} vs {d.min()}"
        jump = torch.as_tensor(rng.integers(-5, 6, size=(n, 3)), dtype=F64) * lengths
        moved = x + jump + torch.as_tensor(rng.normal(size=3) * 100.0, dtype=F64)
        assert torch.isclose(min_pair_distance(moved[None], box[None])[0], got, atol=1e-8), label
        mask = torch.as_tensor(rng.random((n, n)) < 0.3)
        mask = (mask | mask.T) & ~torch.eye(n, dtype=torch.bool)
        got_ex = min_pair_distance(x[None], box[None], excluded_pairs=mask)[0]
        d_ex = d.masked_fill(mask, float("inf"))
        assert torch.isclose(got_ex, d_ex.min(), atol=1e-9) or (torch.isinf(got_ex) and torch.isinf(d_ex.min())), label


# ---------------------------------------------------------------- neighbor lists (#111 R18, #87)

def _rand_positions(rng, n, box, span):
    if box is None:
        return torch.as_tensor(rng.uniform(0, span, size=(n, 3)), dtype=torch.float32)
    frac = rng.uniform(-0.2, 1.2, size=(n, 3))  # some atoms start outside the cell
    return torch.as_tensor(frac, dtype=F64).matmul(box).float()


def test_verlet_skin_cache_matches_brute_force_on_random_trajectories():
    """Bug class: cached Verlet skin neighbor list missing edges (PR #111, R18 cache).

    Rule: at every step of a random trajectory the cached list returns exactly the same
    directed edges as brute force, with the same minimum-image vectors, whether or not it
    rebuilds. A rebuild must happen whenever the two largest displacements add up to the
    effective skin.
    Inputs: 0-90 atoms, no box / orthorhombic / triclinic boxes where cutoff + skin can be
    larger than half the box, random skins (0 to 2 A), and steps that mix tiny jitter, single
    large jumps, whole-box jumps, and moves across the cell face.
    """
    for label, rng in cases("verlet_skin", n=max(5, N_EXAMPLES // 2)):
        kind = rng.choice(["none", "ortho", "tri"])
        r_cutoff = float(rng.uniform(2.0, 5.0))
        r_skin = float(rng.choice([0.0, rng.uniform(0.1, 2.0)]))
        if kind == "none":
            box, span = None, float(rng.uniform(5.0, 20.0))
        else:
            box = rand_box(rng, triclinic=kind == "tri", lo=2.05 * r_cutoff + 0.2, hi=2.6 * r_cutoff + 6.0)
            while float(perp_widths(box).min()) <= 2.0 * r_cutoff + 0.05:
                box = box * 1.1
            span = None
        n = int(rng.choice([0, 1, 2, rng.integers(3, 90)]))
        boxf = None if box is None else box.float()
        pos = _rand_positions(rng, n, box, span)
        nl = VerletSkinNeighborList(r_cutoff, r_skin)
        for step in range(int(rng.integers(3, 9))):
            got = nl(pos, boxf)
            ref = brute_force(pos, boxf, r_cutoff)
            assert_same_graph(f"{label} step={step} kind={kind} n={n}", got, ref, atol=1e-4)
            if n == 0:
                break
            mode = rng.integers(4)
            step_size = float(rng.uniform(0.0, 1.5 * max(r_skin, 0.1)))
            delta = torch.zeros_like(pos)
            if mode == 0:
                delta = torch.as_tensor(rng.normal(size=pos.shape) * step_size * 0.1, dtype=pos.dtype)
            elif mode == 1:
                delta[int(rng.integers(n))] = torch.as_tensor(rng.normal(size=3) * step_size, dtype=pos.dtype)
            elif mode == 2 and box is not None:
                delta[int(rng.integers(n))] = torch.as_tensor(rng.integers(-2, 3, size=3), dtype=F64).matmul(box).float()
            else:
                delta = torch.as_tensor(rng.normal(size=pos.shape) * step_size, dtype=pos.dtype)
            pos = pos + delta


def test_batched_verlet_cache_matches_per_replica_brute_force():
    """Bug class: batched neighbor cache mixing replicas or skipping a needed rebuild (PR #111).

    Rule: the batched cache returns, for each replica, exactly the brute-force edges offset by
    replica * N, and its float64 min pair distance equals min_pair_distance (also for dilute
    replicas where no pair is inside the cutoff).
    Inputs: 1-5 replicas with different box sizes, 2-40 atoms, random per-replica moves where
    only some replicas move more than the skin, and one dilute replica in a large box.
    """
    for label, rng in cases("batched_verlet", n=max(3, N_EXAMPLES // 5)):
        b, n = int(rng.integers(1, 6)), int(rng.integers(2, 41))
        r_cutoff, r_skin = float(rng.uniform(2.5, 4.5)), float(rng.uniform(0.2, 1.5))
        sizes = rng.uniform(2.2 * r_cutoff, 2.2 * r_cutoff + 12.0, size=b)
        boxes = torch.stack([torch.eye(3) * float(s) for s in sizes])
        pos = torch.as_tensor(rng.uniform(0, 1, size=(b, n, 3)) * sizes[:, None, None], dtype=torch.float32)
        bnl = BatchedVerletSkinNeighborList(r_cutoff, r_skin)
        for step in range(3):
            src, dst, vec, dist = bnl.query_with_dist(pos, boxes)
            for i in range(b):
                sel = (src >= i * n) & (src < (i + 1) * n)
                got = (src[sel] - i * n, dst[sel] - i * n, vec[sel])
                ref = brute_force(pos[i], boxes[i], r_cutoff)
                assert_same_graph(f"{label} step={step} replica={i}", got, ref, atol=1e-4)
            assert torch.allclose(dist, vec.norm(dim=-1), atol=1e-5), label
            movers = torch.as_tensor(rng.random(b) < 0.5)
            jitter = torch.as_tensor(rng.normal(size=(b, n, 3)), dtype=torch.float32)
            pos = pos + jitter * torch.where(movers, 1.2 * r_skin, 0.05 * r_skin)[:, None, None]
        pos64 = pos.double()
        if b > 1 and rng.random() < 0.5:
            boxes = boxes.clone()
            boxes[-1] = torch.eye(3) * 400.0
            pos64[-1] = torch.arange(n, dtype=F64)[:, None] * torch.tensor([r_cutoff + 1.0, 0.0, 0.0])
        # min_pair_distance_f64 requires query_with_dist on the same frame first (documented contract)
        bnl.query_with_dist(pos64.float(), boxes)
        d_fast = bnl.min_pair_distance_f64(pos64, boxes.double())
        d_ref = min_pair_distance(pos64, boxes.double())
        assert torch.allclose(d_fast, d_ref, atol=1e-9), f"{label}: {d_fast} vs {d_ref}"


def test_cell_list_matches_brute_force():
    """Bug class: cell list dropping pairs near cell faces or in small/triclinic boxes (PR #87).

    Rule: cell_list returns the same directed edges and vectors as brute_force.
    Inputs: 0-150 atoms, no box, orthorhombic and triclinic boxes from barely legal
    (cutoff just below half the width) to large, atoms placed outside the cell.
    """
    for label, rng in cases("cell_list", n=max(5, N_EXAMPLES // 2)):
        cutoff = float(rng.uniform(1.5, 5.0))
        kind = rng.choice(["none", "ortho", "tri"])
        box = None if kind == "none" else rand_box(rng, triclinic=kind == "tri", lo=2.05 * cutoff, hi=8.0 * cutoff)
        if box is not None:
            while float(perp_widths(box).min()) <= 2.0 * cutoff + 1e-3:
                box = box * 1.1
        n = int(rng.choice([0, 1, rng.integers(2, 150)]))
        pos = _rand_positions(rng, n, box, float(rng.uniform(3, 30))).double()
        assert_same_graph(f"{label} kind={kind}", cell_list(pos, box, cutoff), brute_force(pos, box, cutoff), atol=1e-9)


# ---------------------------------------------------------------- COM, temperature, thermostat (#87, #91)

def test_remove_com_zeroes_momentum_per_graph_for_every_layout():
    """Bug class: per-graph COM removal mixing graphs in flat batches (PR #95 / issue #91).

    Rule: after remove_com the mass-weighted sum of every graph is zero, applying it twice
    changes nothing, and the flat (pad-free) layout equals the per-graph result.
    Inputs: 1-6 graphs with 1-20 atoms each (single-atom graphs too), masses from 1e-3 to
    1e3 amu, vectors up to 1e6 in size, and masses given as (N,) or (B, N).
    """
    for label, rng in cases("remove_com"):
        sizes = rng.integers(1, 21, size=int(rng.integers(1, 7)))
        m = torch.as_tensor(10.0 ** rng.uniform(-3, 3, size=int(sizes.sum())), dtype=F64)
        v = torch.as_tensor(rng.normal(size=(int(sizes.sum()), 3)) * 10.0 ** rng.uniform(-6, 6), dtype=F64)
        batch = torch.as_tensor(np.repeat(np.arange(len(sizes)), sizes))
        out = remove_com(v, m, batch=batch, n_graphs=len(sizes))
        scale = float(v.abs().max()) * float(m.max()) * 1e-9 + 1e-12
        for g in range(len(sizes)):
            sel = batch == g
            p = (out[sel] * m[sel, None]).sum(0)
            assert torch.allclose(p, torch.zeros(3, dtype=F64), atol=scale * int(sel.sum())), f"{label} graph={g}"
            ref = remove_com(v[sel][None], m[sel])[0]
            assert torch.allclose(out[sel], ref, atol=scale), label
        assert torch.allclose(remove_com(out, m, batch=batch, n_graphs=len(sizes)), out, atol=scale), label
        # (B, N) masses on a padded layout
        bsz, n = int(rng.integers(1, 5)), int(rng.integers(1, 12))
        vb = torch.as_tensor(rng.normal(size=(bsz, n, 3)), dtype=F64)
        mb = torch.as_tensor(10.0 ** rng.uniform(-3, 3, size=(bsz, n)), dtype=F64)
        ob = remove_com(vb, mb)
        assert torch.allclose(torch.einsum("bn,bnd->bd", mb, ob), torch.zeros(bsz, 3, dtype=F64), atol=1e-8 * float(mb.max()) * n), label


def test_temperature_is_finite_nonnegative_and_quadratic():
    """Bug class: NaN/Inf temperature for 1-atom systems or too many constraints (PR #95, #87 G7 DOF).

    Rule: temperature is finite and >= 0 for any atom count and constraint count (0 when
    there are no degrees of freedom left), and scaling velocities by s scales T by s^2.
    Inputs: 1-50 atoms, 0 to 3N+3 constraints, velocities from 0 to 1e3 A/fs, masses 1e-3-1e3.
    """
    for label, rng in cases("temperature"):
        b, n = int(rng.integers(1, 4)), int(rng.integers(1, 51))
        vel = torch.as_tensor(rng.normal(size=(b, n, 3)) * 10.0 ** rng.uniform(-6, 3), dtype=F64)
        if rng.random() < 0.2:
            vel[0] = 0.0
        masses = torch.as_tensor(10.0 ** rng.uniform(-3, 3, size=n), dtype=F64)
        nc = int(rng.integers(0, 3 * n + 4))
        t = temperature(vel, masses, nc)
        assert t.shape == (b,) and torch.isfinite(t).all() and (t >= 0).all(), label
        if 3 * n - nc - 3 <= 0:
            assert torch.all(t == 0), label
        s = float(rng.uniform(0.1, 10.0))
        assert torch.allclose(temperature(vel * s, masses, nc), t * s * s, rtol=1e-9, atol=1e-300), label


def test_csvr_output_is_finite_reproducible_and_keeps_direction():
    """Bug class: CSVR thermostat giving NaN for zero velocities or dof = 1 (PR #87).

    Rule: for any dof >= 1 the output is finite with the input shape and dtype; a system with
    nonzero kinetic energy is only rescaled (same direction, scale >= 0) so zero COM momentum
    stays zero; the same generator seed gives the same output; dof < 1 raises ValueError.
    Inputs: 1-4 systems, 1-30 atoms, all-zero systems, dof from 1 to 3N, target T from 1e-3 to
    1e5 K, tau/dt ratios from 1e-3 to 1e4, float32 and float64.
    """
    for label, rng in cases("csvr"):
        b, n = int(rng.integers(1, 5)), int(rng.integers(1, 31))
        dtype = torch.float32 if rng.random() < 0.5 else F64
        masses = torch.as_tensor(rng.uniform(1.0, 200.0, size=n), dtype=F64)
        v = torch.as_tensor(rng.normal(size=(b, n, 3)) * 10.0 ** rng.uniform(-5, -1), dtype=F64)
        if n > 1:
            v = remove_com(v, masses)
        zero = torch.as_tensor(rng.random(b) < 0.3)
        v[zero] = 0.0
        v = v.to(dtype)
        dof = int(rng.integers(1, 3 * n + 1))
        kw = dict(t_target=float(10.0 ** rng.uniform(-3, 5)), tau_fs=float(10.0 ** rng.uniform(0, 4)),
                  dt_fs=float(10.0 ** rng.uniform(-1, 1)), dof=dof)
        out = csvr(v, masses, generator=torch.Generator().manual_seed(int(rng.integers(1 << 31))), **kw)
        assert out.shape == v.shape and out.dtype == v.dtype and torch.isfinite(out).all(), label
        seed = int(rng.integers(1 << 31))
        a = csvr(v, masses, generator=torch.Generator().manual_seed(seed), **kw)
        c = csvr(v, masses, generator=torch.Generator().manual_seed(seed), **kw)
        assert torch.equal(a, c), f"{label}: same seed gave different output"
        vd, ad = v.double(), a.double()
        for i in range(b):
            if bool(zero[i]):
                continue
            ratio = (ad[i] * vd[i]).sum() / (vd[i] * vd[i]).sum()
            assert ratio >= -1e-12, label
            tol = 1e-4 if dtype == torch.float32 else 1e-9
            assert torch.allclose(ad[i], ratio * vd[i], atol=tol * float(vd[i].abs().max()) + 1e-30), f"{label}: direction changed"
            if n > 1:
                p = (ad[i] * masses[:, None]).sum(0)
                assert p.abs().max() <= tol * 1e3 * float(ad[i].abs().max() * masses.sum()) + 1e-20, f"{label}: COM momentum appeared"
        with pytest.raises(ValueError):
            csvr(v, masses, t_target=100.0, tau_fs=100.0, dt_fs=1.0, dof=int(rng.integers(-5, 1)))


# ---------------------------------------------------------------- batched physics helpers (#91)

def test_max_bond_deviation_batched_boxes_match_single_system_calls():
    """Bug class: (B, 3, 3) box broadcast bug in max_bond_deviation when B > 1 (PR #95 / issue #91).

    Rule: the batched result equals one call per system with its own box, is unchanged when
    atoms jump by whole box vectors, and is zeros of shape (B,) for no bonds.
    Inputs: 1-6 systems with different box sizes (B equal to and different from N), 2-20
    atoms, 1-30 random bonds, random r0 from 0.5 to 3 A, positions outside the cell.
    """
    for label, rng in cases("max_bond_deviation"):
        b, n = int(rng.integers(1, 7)), int(rng.integers(2, 21))
        if rng.random() < 0.3:
            b = n
        lengths = rng.uniform(5.0, 30.0, size=b)
        boxes = torch.stack([torch.eye(3, dtype=F64) * float(s) for s in lengths])
        pos = torch.as_tensor(rng.uniform(-1, 2, size=(b, n, 3)) * lengths[:, None, None], dtype=F64)
        nb = int(rng.integers(1, 31))
        i = rng.integers(0, n, size=nb)
        j = (i + rng.integers(1, n, size=nb)) % n
        bonds = torch.as_tensor(np.stack([i, j], 1), dtype=torch.long)
        r0 = torch.as_tensor(rng.uniform(0.5, 3.0, size=nb), dtype=F64)
        dev = max_bond_deviation(pos, bonds, r0, box=boxes)
        assert dev.shape == (b,) and torch.isfinite(dev).all(), label
        for k in range(b):
            single = max_bond_deviation(pos[k:k + 1], bonds, r0, box=boxes[k])
            assert torch.allclose(dev[k], single[0], atol=1e-10), f"{label} system={k}"
        jump = torch.as_tensor(rng.integers(-3, 4, size=(b, n, 3)), dtype=F64) * torch.as_tensor(lengths)[:, None, None]
        assert torch.allclose(max_bond_deviation(pos + jump, bonds, r0, box=boxes), dev, atol=1e-8), label
        empty = max_bond_deviation(pos, torch.zeros((0, 2), dtype=torch.long), torch.zeros(0), box=boxes)
        assert empty.shape == (b,) and torch.all(empty == 0), label


def test_lj_potential_batched_boxes_match_per_frame_calls():
    """Bug class: 4D box broadcast bug in lj_potential with per-frame boxes (PR #95 / issue #91).

    Rule: lj_potential with (F, 3, 3) boxes equals one call per frame, for F equal to and
    different from N, and is invariant to whole-box jumps of atoms.
    Inputs: 1-5 frames, 2-12 atoms, boxes from 2 x R_CUT to 40 A, positions outside the cell.
    """
    for label, rng in cases("lj_potential"):
        f, n = int(rng.integers(1, 6)), int(rng.integers(2, 13))
        if rng.random() < 0.3:
            f = n
        lengths = rng.uniform(2 * R_CUT + 0.5, 40.0, size=f)
        boxes = torch.stack([torch.eye(3, dtype=F64) * float(s) for s in lengths])
        pos = torch.as_tensor(rng.uniform(-1, 2, size=(f, n, 3)) * lengths[:, None, None], dtype=F64)
        u = lj_potential(pos, boxes)
        assert u.shape == (f,), label
        for k in range(f):
            uk = lj_potential(pos[k:k + 1], boxes[k])[0]
            assert torch.isclose(u[k], uk, rtol=1e-10, atol=1e-10), f"{label} frame={k}"
        jump = torch.as_tensor(rng.integers(-2, 3, size=(f, n, 3)), dtype=F64) * torch.as_tensor(lengths)[:, None, None]
        assert torch.allclose(lj_potential(pos + jump, boxes), u, rtol=1e-7, atol=1e-7), label


# ---------------------------------------------------------------- stability monitor (#102, #109, PR #105)

def test_monitor_flags_nan_and_frozen_and_keeps_first_crash():
    """Bug class: frozen (zero-velocity) rollouts counted as stable, NaN not flagged (issue #102, PR #105).

    Rule: a system becomes 'crashed' at the first check where a crash rule fires and its
    crash step never changes after that; any NaN/Inf in x or v is a crash with reason 'nan'
    (highest priority); T < t_min is a crash with reason 'frozen'; a healthy lattice never
    crashes.
    Inputs: 1-6 systems on lattices with 2-3 atoms per side, random thermal velocities, and
    random events at random checks: NaN, +Inf or -Inf in x or v, or velocities scaled by
    1e-3 to 1e-8 (frozen).
    """
    for label, rng in cases("monitor", n=max(5, N_EXAMPLES // 3)):
        b, side = int(rng.integers(1, 7)), int(rng.integers(2, 4))
        r = torch.arange(side, dtype=F64) * 3.4
        lattice = torch.stack(torch.meshgrid(r, r, r, indexing="ij"), -1).reshape(-1, 3)
        n = lattice.shape[0]
        masses = torch.full((n,), 40.0, dtype=F64)
        types = torch.zeros(n, dtype=torch.long)
        v0 = remove_com(torch.as_tensor(rng.normal(size=(b, n, 3)) * 0.003, dtype=F64), masses)
        t0 = float(temperature(v0, masses).min())
        t_min = t0 / 3.0 if t0 > 0 else None
        mon = StabilityMonitor(types, masses, min_dist=0.5, t_max=1e9, t_min=t_min)
        expected = [-1] * b
        expected_reason = [None] * b
        x, v = lattice[None].repeat(b, 1, 1), v0.clone()
        for step in range(10, 10 * int(rng.integers(3, 10)), 10):
            x = x + torch.as_tensor(rng.normal(size=x.shape) * 0.01, dtype=F64)
            for k in range(b):
                if expected[k] >= 0 or rng.random() > 0.25:
                    continue
                kind = rng.integers(3 if t_min is not None else 2)
                if kind == 0:
                    tgt = x if rng.random() < 0.5 else v
                    tgt[k, int(rng.integers(n)), int(rng.integers(3))] = float(rng.choice([np.nan, np.inf, -np.inf]))
                    expected[k], expected_reason[k] = step, "nan"
                elif kind == 1:
                    pass  # healthy step
                else:
                    v[k] = v[k] * float(10.0 ** rng.uniform(-8, -3))
                    expected[k], expected_reason[k] = step, "frozen"
            mon.check(step, x, v)
            assert mon.crash_step.tolist() == expected, f"{label} step={step}: {mon.crash_step.tolist()} vs {expected}"
        d = mon.diagnostics()
        assert d["crash_reason"] == expected_reason, label
        for k in range(b):
            if d["crashes"][k] is not None:
                assert d["crashes"][k]["reason"] in REASONS and d["crashes"][k]["step"] == expected[k], label


def test_selection_score_ranks_crashes_then_frozen_first():
    """Bug class: frozen validation rollouts ranked as good checkpoints (issue #102, PR #105).

    Rule: a lower total crash fraction always ranks better; at the same crash fraction any
    frozen rollout ranks strictly worse, whatever its RDF, temperature error, or length; the
    score is always finite for comparison even when the structure metrics are NaN or missing.
    Inputs: random metric dicts with crash fractions on a 1/8 grid, NaN/Inf/missing RDF and
    temperature errors, frozen counts, and the sel_ prefix.
    """
    def metric(rng, prefix):
        m = {prefix + "val_crash_frac": float(rng.integers(0, 9)) / 8.0,
             prefix + "val_steps_before_crash": float(rng.integers(0, 20000))}
        if rng.random() < 0.7:
            m[prefix + "val_rdf_l1"] = float(rng.choice([rng.uniform(0, 2), np.nan, np.inf]))
        if rng.random() < 0.7:
            m[prefix + "val_T_rel_err"] = float(rng.choice([rng.uniform(0, 1), np.nan]))
        m[prefix + "val_crash_frozen"] = float(rng.choice([0.0, 0.0, rng.uniform(0.01, 1.0)]))
        return m

    for label, rng in cases("selection_score", n=N_EXAMPLES * 4):
        prefix = "sel_" if rng.random() < 0.3 else ""
        a, c = metric(rng, prefix), metric(rng, prefix)
        sa, sc = selection_score(a), selection_score(c)
        assert all(np.isfinite(x) for x in sa), f"{label}: {sa}"
        fa, fc = a[prefix + "val_crash_frac"], c[prefix + "val_crash_frac"]
        if fa < fc:
            assert sa < sc, label
        elif fa == fc:
            fra, frc = a[prefix + "val_crash_frozen"] > 0, c[prefix + "val_crash_frozen"] > 0
            if fra and not frc:
                assert sc < sa, label
            if frc and not fra:
                assert sa < sc, label


# ---------------------------------------------------------------- overlap threshold (#109)

def test_overlap_threshold_follows_the_data_and_the_override_order():
    """Bug class: fixed 0.5 A overlap rule far below the argon contact distance (issue #109).

    Rule: for periodic data the default threshold is 0.75 x the data contact distance, so it
    scales exactly with the lattice spacing and stays well above 0.5 A for dense liquids;
    the CLI value beats the config value, which beats the data rule; molecules keep 0.5 A.
    Inputs: random cubic lattices with spacing 2.5-6 A, 2-4 atoms per side, thermal noise,
    random global scale factors 0.5-3, and random CLI/config values.
    """
    pytest.importorskip("scripts.evaluate")
    from scripts.evaluate import DEFAULT_MIN_DIST_A, resolve_min_dist

    def ds_for(rng, spacing, side, scale):
        g = np.arange(side) * spacing
        lat = np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)
        frames = np.stack([lat + rng.normal(0, 0.02 * spacing, lat.shape) for _ in range(3)]) * scale
        box = np.eye(3) * spacing * side * scale
        return SimpleNamespace(pos=[frames], boxes=[torch.as_tensor(box)], periodic=True,
                               types=np.zeros(len(lat), dtype=np.int64), elements=["Ar"])

    for label, rng in cases("overlap_threshold", n=max(3, N_EXAMPLES // 10)):
        spacing, side = float(rng.uniform(2.5, 6.0)), int(rng.integers(3, 5))
        seed = int(rng.integers(1 << 31))
        d1, rule = resolve_min_dist(None, None, ds_for(np.random.default_rng(seed), spacing, side, 1.0))
        assert "contact" in rule and 0.5 * spacing < d1 < 0.8 * spacing and d1 > DEFAULT_MIN_DIST_A, f"{label}: {d1}"
        scale = float(rng.uniform(0.5, 3.0))
        d2, _ = resolve_min_dist(None, None, ds_for(np.random.default_rng(seed), spacing, side, scale))
        assert abs(d2 - scale * d1) < 1e-6 * scale * d1, f"{label}: threshold does not scale with the data"
        cli, cfg = float(rng.uniform(0.1, 5)), float(rng.uniform(0.1, 5))
        ds = ds_for(rng, spacing, side, 1.0)
        assert resolve_min_dist(cli, {"min_dist_A": cfg}, ds) == (cli, "cli"), label
        assert resolve_min_dist(None, {"min_dist_A": cfg}, ds) == (cfg, "config"), label
        assert resolve_min_dist(None, None, SimpleNamespace(periodic=False)) == (DEFAULT_MIN_DIST_A, "default 0.5 A")


# ---------------------------------------------------------------- attention version (#45, #52, #101, #106)

def test_attention_version_never_silently_falls_back_for_training_snapshots(tmp_path, monkeypatch):
    """Bug class: field-less training snapshots silently run with v0 attention (issues #45, #101, #106).

    Rule: a training checkpoint (it has a cfg dict) without attention_version raises
    MissingAttentionVersion unless an override is given; an explicit valid field (top level
    or cfg.model) always wins; a valid override or env var always wins; any other override
    string raises ValueError; the result is always 'v0' or 'v1'.
    Inputs: random checkpoint dicts with random extra keys, random step numbers, cfg with or
    without a model block, random junk override strings (empty, 'V1', ' v0', 'v2', unicode).
    """
    monkeypatch.delenv(ATTENTION_VERSION_ENV, raising=False)
    junk = ["", " v0", "v0 ", "V1", "v2", "1", "none", "null", "v\u2080", "v0\n", "auto"]
    for label, rng in cases("attention_version"):
        ck = {f"k{int(x)}": int(x) for x in rng.integers(0, 100, size=int(rng.integers(0, 4)))}
        ck["step"] = int(rng.integers(0, 10**6))
        ck["cfg"] = {"model": {"head": "flow"}} if rng.random() < 0.7 else {"train": {}}
        path = tmp_path / f"step{int(rng.integers(10**6)):06d}.pt"
        torch.save(ck, path)
        with pytest.raises(MissingAttentionVersion):
            resolve_attention_version(ck, source=str(path))
        mode = str(rng.choice(VALID_ATTENTION_VERSIONS))
        assert resolve_attention_version(ck, source=str(path), override=mode) == mode, label
        monkeypatch.setenv(ATTENTION_VERSION_ENV, mode)
        assert resolve_attention_version(ck, source=str(path)) == mode, label
        monkeypatch.delenv(ATTENTION_VERSION_ENV)
        bad = str(rng.choice(junk))
        if bad:  # empty string means "not set" for the env var path, so only test it as an override
            with pytest.raises(ValueError):
                resolve_attention_version(ck, source=str(path), override=bad)
        explicit = str(rng.choice(VALID_ATTENTION_VERSIONS))
        ck2 = dict(ck)
        if rng.random() < 0.5:
            ck2["attention_version"] = explicit
        else:
            ck2["cfg"] = {"model": {"head": "flow", "attention_version": explicit}}
        assert resolve_attention_version(ck2, source=str(path)) == explicit, label


# ---------------------------------------------------------------- resume determinism (#23)

def test_epoch_sampler_resume_continues_the_exact_batch_order():
    """Bug class: resume replaying or skipping batches, global RNG drift (PR #23).

    Rule: one epoch is a set of disjoint batches drawn from range(n); resuming from a saved
    state after any number of batches yields exactly the remaining batches of that epoch,
    even when the new sampler starts from a different generator seed; an old checkpoint
    without RNG state re-seeds with seed + step instead of replaying the opening batches.
    Inputs: n from 0 to 300, batch sizes from 1 to n + 3, random stop points (including 0
    and the last batch), random seeds and steps.
    """
    saved_rng = capture_rng_state()
    try:
        for label, rng in cases("epoch_sampler"):
            n = int(rng.choice([0, 1, rng.integers(2, 301)]))
            bs = int(rng.integers(1, n + 4))
            sampler = EpochBatchSampler(n, bs, torch.Generator().manual_seed(int(rng.integers(1 << 31))))
            full = [list(x) for x in sampler]
            flat = [i for batch in full for i in batch]
            assert len(full) == n // bs and all(len(x) == bs for x in full), label
            assert len(flat) == len(set(flat)) and set(flat) <= set(range(n)), label
            stop = int(rng.integers(0, len(full) + 1))
            sampler.next_batch = stop
            state = sampler.state_dict()
            other = EpochBatchSampler(n, bs, torch.Generator().manual_seed(int(rng.integers(1 << 31))))
            apply_resume_rng({"rng": capture_rng_state(), "loader": state}, 0, stop, other.generator, other, n)
            rest = [list(x) for x in other]
            if stop < len(full):
                assert rest == full[stop:], f"{label}: resumed batches differ"
            seed, step = int(rng.integers(0, 1000)), int(rng.integers(1, 10**5))
            old = EpochBatchSampler(n, bs, torch.Generator())
            apply_resume_rng({}, seed, step, old.generator, old, n)
            got = [list(x) for x in old]
            perm = torch.randperm(n, generator=torch.Generator().manual_seed(seed + step)).tolist() if n else []
            assert got == [perm[i * bs:(i + 1) * bs] for i in range(n // bs)], label
    finally:
        from equitraj.train import restore_rng_state
        restore_rng_state(saved_rng)
        random.seed()


def test_spike_guard_never_accepts_non_finite_and_round_trips():
    """Bug class: loss-spike guard state lost on resume, NaN losses applied (PR #23, Oct 30 fine-tune).

    Rule: NaN/Inf losses are never accepted; the history never exceeds the window and is
    reset when the unroll length changes; a guard restored from state_dict() makes the same
    accept/skip decisions as the original on any later loss stream.
    Inputs: random loss streams with NaN, +Inf, -Inf, 0, 1e-30, 1e30 and 1000x spikes,
    random windows, min_history and factor (including 0 = disabled), random unroll lengths.
    """
    specials = [np.nan, np.inf, -np.inf, 0.0, 1e-30, 1e30]
    for label, rng in cases("spike_guard"):
        g = SpikeGuard(factor=float(rng.choice([0.0, rng.uniform(1.5, 10)])),
                       window=int(rng.integers(1, 50)), min_history=int(rng.integers(0, 20)))

        def stream(k):
            out = []
            for _ in range(k):
                r = rng.random()
                if r < 0.1:
                    loss = float(rng.choice(specials))
                elif r < 0.2:
                    loss = float(rng.uniform(100, 1000))
                else:
                    loss = float(rng.uniform(0.1, 1.0))
                out.append((loss, int(rng.integers(1, 4)) if rng.random() < 0.05 else 2))
            return out

        for loss, m in stream(int(rng.integers(0, 200))):
            ok = g.check(loss, m)
            assert not (ok and not np.isfinite(loss)), label
            assert len(g.hist) <= g.window, label
        clone = SpikeGuard(factor=g.factor, window=g.window, min_history=g.min_history)
        clone.load_state_dict(g.state_dict())
        for loss, m in stream(100):
            assert g.check(loss, m) == clone.check(loss, m), label
        assert g.state_dict() == clone.state_dict(), label


# ---------------------------------------------------------------- analysis edge cases (#91, #103)

def test_vacf_msd_first_zero_handle_extreme_shapes():
    """Bug class: VACF/MSD/first-zero crashing or dividing by zero on short series (PR #95, #87).

    Rule: vacf returns min(max_lag, n) finite values, all equal to <|v|^2> for constant
    velocities, and is empty for no frames or atoms; msd of straight-line motion is
    |v|^2 lag^2 for every lag (lags >= n use the full span); first_zero is None or a time
    inside the sampled range where the linear interpolant is zero.
    Inputs: 0-60 frames, 0-20 atoms, max_lag from -5 to 200, velocities up to 1e3, random
    sign-changing correlation curves, curves that start at 0 or below 0.
    """
    for label, rng in cases("analysis_edges"):
        nt, na = int(rng.integers(0, 61)), int(rng.integers(0, 21))
        v = np.broadcast_to(rng.normal(size=(1, na, 3)) * 10.0 ** rng.uniform(-3, 3), (nt, na, 3)).copy()
        lag = int(rng.integers(-5, 201))
        c = analysis.vacf(v, lag)
        assert c.shape == (max(0, min(lag, nt)) if (nt and na) else 0,) and np.isfinite(c).all(), label
        if c.size:
            ref = np.mean(np.sum(v[0] ** 2, axis=-1))
            assert np.allclose(c, ref, rtol=1e-8, atol=1e-12 * max(ref, 1)), label
        if nt and na:
            vel = rng.normal(size=(na, 3))
            pos = np.arange(nt)[:, None, None] * vel[None]
            lags = rng.integers(-2, nt + 5, size=6)
            got = analysis.msd(pos, lags)
            want = [0.0 if L <= 0 else np.mean(np.sum(vel**2, -1)) * min(int(L), nt - 1) ** 2 for L in lags]
            assert np.allclose(got, want, rtol=1e-9, atol=1e-9), label
        k = int(rng.integers(0, 40))
        t = np.cumsum(rng.uniform(0.1, 2.0, size=k))
        cc = rng.normal(size=k) + float(rng.uniform(-1, 3))
        if k and rng.random() < 0.1:
            cc[0] = 0.0
        z = first_zero(t, cc)
        if z is not None:
            assert t[0] <= z <= t[-1], label
            i = int(np.searchsorted(t, z))
            assert i == 0 or cc[i - 1] >= 0, label


def test_bond_hop_matrix_matches_bfs_and_rejects_bad_bonds():
    """Bug class: chemistry bond-exclusion wiring errors (PR #87).

    Rule: bond_hop_matrix equals the breadth-first shortest path truncated at max_hops, is
    symmetric with a zero diagonal, exclusions_from_bonds equals hops > 0, and self bonds,
    out-of-range, negative, non-integer float, and boolean bond lists raise ValueError.
    Inputs: random graphs with 0-30 atoms and 0-60 bonds (chains, rings, duplicates, isolated
    atoms), max_hops from 1 to 6.
    """
    for label, rng in cases("bond_hops"):
        n = int(rng.integers(0, 31))
        max_hops = int(rng.integers(1, 7))
        nb = int(rng.integers(0, 61)) if n >= 2 else 0
        i = rng.integers(0, max(n, 1), size=nb)
        j = (i + rng.integers(1, max(n, 2), size=nb)) % max(n, 1)
        bonds = np.stack([i, j], 1) if nb else np.zeros((0, 2), dtype=np.int64)
        hops = bond_hop_matrix(torch.as_tensor(bonds), n, max_hops=max_hops)
        adj = [[] for _ in range(n)]
        for a, c in bonds.tolist():
            adj[a].append(c)
            adj[c].append(a)
        ref = np.zeros((n, n), dtype=np.int64)
        for s in range(n):
            dist, frontier = {s: 0}, [s]
            while frontier:
                nxt = []
                for u in frontier:
                    for w in adj[u]:
                        if w not in dist:
                            dist[w] = dist[u] + 1
                            nxt.append(w)
                frontier = nxt
            for w, d in dist.items():
                if 0 < d <= max_hops:
                    ref[s, w] = d
        assert np.array_equal(hops.numpy(), ref), label
        assert torch.equal(exclusions_from_bonds(torch.as_tensor(bonds), n, max_hops=max_hops), hops > 0), label
        if n >= 2:
            bad = [[0, 0], [0, n], [-1, 0], [0.5, 1.0]]
            with pytest.raises(ValueError):
                bond_hop_matrix(torch.as_tensor([bad[int(rng.integers(4))]]), n)
            with pytest.raises(ValueError):
                bond_hop_matrix(torch.ones((1, 2), dtype=torch.bool), n)


# ---------------------------------------------------------------- model wiring (#91, #95 parity)

def test_model_predictions_ignore_whole_box_jumps_in_the_context():
    """Bug class: wrapped context frames giving fake jumps to the model (PR #95, commit 3a34ab6).

    Rule: moving any atom by whole box vectors in all context frames does not change the
    predicted displacement or velocity, for both the equivariant and the plain model.
    Inputs: random tiny models (seeded weights), 2-6 atoms, k = 2-3 context frames, atoms
    crossing the cell face, integer shifts from -3 to 3 box lengths per atom.
    """
    pytest.importorskip("e3nn")
    from equitraj.model import make_model

    for label, rng in cases("model_lattice_shift", n=max(2, N_EXAMPLES // 10)):
        torch.manual_seed(int(rng.integers(1 << 31)))
        k, n = int(rng.integers(2, 4)), int(rng.integers(2, 7))
        arch = str(rng.choice(["equi", "plain"]))
        m = make_model(n_types=1, k=k, stride_fs=10.0, arch=arch, lmax=1, channels=8, heads=2, n_rbf=8,
                       cutoff=5.0, n_spatial=1, n_fusion=1, n_denoiser=1, head="regression").double().eval()
        L = float(rng.uniform(12.0, 18.0))
        box = (torch.eye(3, dtype=F64) * L)[None]
        x0 = torch.as_tensor(rng.uniform(0, L, size=(n, 3)), dtype=F64)
        v = torch.as_tensor(rng.normal(size=(1, k, n, 3)) * 0.01, dtype=F64)
        pos = torch.stack([x0 + j * 10.0 * v[0, j] for j in range(k)])[None]
        shift = torch.as_tensor(rng.integers(-3, 4, size=(n, 3)), dtype=F64) * L
        types, masses = torch.zeros(n, dtype=torch.long), torch.full((n,), 40.0, dtype=F64)
        with torch.no_grad():
            dx_a, v_a = m.predict(pos, v, types, box, masses)
            dx_b, v_b = m.predict(pos + shift[None, None], v, types, box, masses)
        assert torch.allclose(dx_a, dx_b, atol=1e-9) and torch.allclose(v_a, v_b, atol=1e-9), f"{label} arch={arch}"
