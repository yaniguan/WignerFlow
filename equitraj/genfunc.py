"""Generating-function head: a symplectic 50 fs map from one learned invariant scalar (issue #124).

Bigi and Ceriotti (arXiv:2508.01068) learn a scalar generating function of midpoint variables whose
partial derivatives define a long-step update. Here the map (q, p) -> (Q, P) over one stride Δt uses
the midpoint (Poincaré) generating function S(q̄, p̄) with q̄ = (q + Q) / 2 and p̄ = (p + P) / 2:

    Q = q + ∂S/∂p̄ (q̄, p̄)        P = p - ∂S/∂q̄ (q̄, p̄)

For any smooth S this map is symplectic (it is the implicit midpoint rule when S = Δt H). The learned
S keeps the residual coasting reference of EquiTraj:

    S = Δt Σ_i |p̄_i|² / (2 m_i) + S_θ(q̄, p̄)

so S_θ = 0 is free flight (Q = q + Δt p / m, P = p). S_θ is one invariant scalar per configuration,
a sum of per-atom scalars read from the l = 0 channels of the existing equivariant spatial encoder
(the same blocks as EquiTraj, history length 1, velocity p̄ / m as the vector input). An invariant S
gives equivariant (Q, P); a translation-invariant S conserves total momentum exactly.

The update is implicit. predict() solves it with a few fixed-point iterations (default 3) starting
from free flight and records which systems did not converge (last_converged, n_not_converged).
Training differentiates through the iterations (second-order autograd: S is differentiated once in
the map and again by the loss). symplecticity_residual() measures max |JᵀΩJ - Ω| of the learned map
by autograd Jacobian, the check the issue asks for on small LJ boxes.

Units: positions Å, velocities Å/fs, momenta amu Å/fs, masses amu, S in amu Å² / fs.
"""

import torch
import torch.nn as nn

from equitraj.layers import MLP
from equitraj.model import EquiTraj, build_graph


class GenFuncTraj(nn.Module):
    """Trajectory model with the same predict()/loss() interface as EquiTraj (history k = 1)."""

    def __init__(self, n_types, lmax=2, channels=64, heads=8, n_rbf=32, cutoff=6.0, n_spatial=2, parity=True,
                 neighbor_method="brute_force", stride_fs=50.0, k=1, n_iter=3, tol=1e-4,
                 attention_version="v1", **_unused):
        super().__init__()
        if int(k) != 1:
            raise ValueError("the generating-function head uses history length k = 1")
        if int(n_iter) < 1:
            raise ValueError("n_iter must be >= 1")
        net = EquiTraj(n_types, lmax=lmax, channels=channels, heads=heads, n_rbf=n_rbf, cutoff=cutoff, k=1,
                       n_spatial=n_spatial, n_fusion=0, head="regression", parity=parity,
                       neighbor_method=neighbor_method, attention_version=attention_version)
        for name in ["temporal", "fusion", "readout", "y_out"]:
            delattr(net, name)
        self.net = net
        self.scalar = MLP([channels, channels, 1])
        self.lmax, self.c, self.cutoff, self.k = lmax, channels, cutoff, 1
        self.neighbor_method = neighbor_method
        self.stride_fs = float(stride_fs)
        self.n_iter, self.tol = int(n_iter), float(tol)
        self.head_type = "genfunc"
        self.deterministic = True
        self.target = "residual"
        self.target_scaling = "element_std"
        self.use_velocity = True
        self.prior = None
        self.attention_version = attention_version
        for name in ["dx_std", "v_std", "out_dx_std", "out_v_std"]:
            self.register_buffer(name, torch.ones(n_types))
        self.last_converged = None
        self.n_not_converged = 0
        self.n_solves = 0

    # ------------------------------------------------------------ generating function

    def s_theta(self, qb, pb, types, box, masses):
        """Learned part of S, (B,), from midpoint positions qb (B, N, 3) and momenta pb (B, N, 3).

        Each atom contributes scale_i * e_i with scale_i = out_dx_std * m_i * v_std of its element, so that
        ∂S/∂p̄ is of the order of the residual displacement (the input velocity is p̄ / (m v_std)).
        """
        b, n, _ = qb.shape
        tf = types.repeat(b)
        m = masses.to(qb).repeat(b)
        graph = build_graph(qb, box, self.cutoff, self.lmax, self.neighbor_method)
        v_norm = pb.reshape(-1, 3) / (m * self.v_std[tf])[:, None]
        zero = torch.zeros_like(v_norm)
        x = self.net.embed(tf, v_norm, zero, graph, b * n)
        for blk in self.net.spatial:
            x = blk(x, graph)
        e = self.scalar(x[:, 0, :]).squeeze(-1)
        scale = self.out_dx_std[tf] * m * self.v_std[tf]
        return (e * scale).view(b, n).sum(1)

    def generating_function(self, qb, pb, types, box, masses):
        """Full S(q̄, p̄) = Δt Σ |p̄|² / 2m + S_θ, (B,)."""
        m = masses.to(pb)[None, :, None]
        return self.stride_fs * (pb**2 / (2 * m)).sum((1, 2)) + self.s_theta(qb, pb, types, box, masses)

    def _grads(self, qb, pb, types, box, masses, create_graph):
        if not create_graph:
            qb, pb = qb.detach().requires_grad_(True), pb.detach().requires_grad_(True)
        else:
            if not qb.requires_grad:
                qb = qb.requires_grad_(True)
            if not pb.requires_grad:
                pb = pb.requires_grad_(True)
        s = self.s_theta(qb, pb, types, box, masses).sum()
        g_q, g_p = torch.autograd.grad(s, (qb, pb), create_graph=create_graph)
        return g_q, g_p

    def step(self, q, p, types, box, masses, n_iter=None, create_graph=False):
        """Symplectic map (q, p) -> (Q, P) for (B, N, 3) inputs. Returns Q, P and the final fixed-point change."""
        n_iter = self.n_iter if n_iter is None else int(n_iter)
        m = masses.to(p)[None, :, None]
        dt = self.stride_fs
        with torch.enable_grad():
            big_q, big_p = q + dt * p / m, p  # free flight as the starting guess
            change = torch.zeros(q.shape[0], dtype=q.dtype, device=q.device)
            for _ in range(n_iter):
                qb, pb = 0.5 * (q + big_q), 0.5 * (p + big_p)
                g_q, g_p = self._grads(qb, pb, types, box, masses, create_graph)
                new_q = q + dt * pb / m + g_p
                new_p = p - g_q
                # fixed-point change of this iteration, relative to the step size, per system
                dq = (new_q - big_q).detach().flatten(1).abs().max(1).values
                ref = (new_q - q).detach().flatten(1).abs().max(1).values.clamp_min(1e-12)
                change = dq / ref
                big_q, big_p = new_q, new_p
        return big_q, big_p, change

    # ------------------------------------------------------------ EquiTraj-compatible interface

    def _map(self, pos, vel, types, box, masses, create_graph):
        q = pos[:, -1]
        m = masses.to(vel)[None, :, None]
        big_q, big_p, change = self.step(q, vel[:, -1] * m, types, box, masses, create_graph=create_graph)
        conv = change <= self.tol
        self.last_converged = conv
        self.n_not_converged += int((~conv).sum())
        self.n_solves += int(conv.numel())
        return big_q - q, big_p / m

    def predict(self, pos, vel, types, box, masses, n_steps=None, noise=None, sampler=None, **_unused):
        """One step from the newest frame. pos, vel: (B, k, N, 3). Returns (dx, v_new); n_steps is ignored."""
        dx, v = self._map(pos, vel, types, box, masses, create_graph=False)
        return dx.detach(), v.detach()

    def predict_with_grad(self, pos, vel, types, box, masses, n_steps=None, noise=None, graphs=None, sampler=None,
                          **_unused):
        return self._map(pos, vel, types, box, masses, create_graph=True)

    def loss(self, pos, vel, types, box, masses, dx_target, v_target, **_unused):
        """MSE of (Δx, v_new) in units of the per-element std of the residual targets, like EquiTraj.

        The coasting part cancels in the difference, so this equals the error of the residual targets
        (Δx - v Δt, v_new - v)."""
        dx, v = self._map(pos, vel, types, box, masses, create_graph=True)
        tb = types[None, :]
        a = (dx - dx_target) / self.out_dx_std[tb][..., None]
        c = (v - v_target) / self.out_v_std[tb][..., None]
        return 0.5 * ((a**2).mean() + (c**2).mean())

    def com_free_noise(self, *args, **kwargs):  # pragma: no cover - deterministic head, never called by rollout
        raise RuntimeError("the generating-function head is deterministic")


def symplecticity_residual(map_fn, q, p, masses=None):
    """max |JᵀΩJ - Ω| of the map (q, p) -> (Q, P) at one point, by autograd Jacobian.

    map_fn(q, p) -> (Q, P) for single-system tensors (N, 3). Coordinates are canonical (q, p); when
    masses are given, p is in amu Å/fs and the result is reported for mass-weighted coordinates
    (q √m, p / √m), which makes the residual dimensionless. Returns a float. Exact symplectic maps give
    float rounding; the cost is one backward pass per output coordinate (fine for ~100 atoms on CPU).
    """
    n = q.shape[0]
    sm = torch.ones(n, 1, dtype=q.dtype) if masses is None else masses.to(q).sqrt()[:, None]

    def flat_map(z):
        qq = z[: 3 * n].view(n, 3) / sm
        pp = z[3 * n:].view(n, 3) * sm
        big_q, big_p = map_fn(qq, pp)
        return torch.cat([(big_q * sm).reshape(-1), (big_p / sm).reshape(-1)])

    z0 = torch.cat([(q * sm).reshape(-1), (p / sm).reshape(-1)]).detach()
    jac = torch.autograd.functional.jacobian(flat_map, z0)
    d = 3 * n
    omega = torch.zeros(2 * d, 2 * d, dtype=jac.dtype)
    omega[:d, d:] = torch.eye(d, dtype=jac.dtype)
    omega[d:, :d] = -torch.eye(d, dtype=jac.dtype)
    return float((jac.T @ omega @ jac - omega).abs().max())


def model_map(model, types, box, masses, n_iter=None):
    """map_fn(q, p) for symplecticity_residual: one step of a trajectory model from a single frame.

    For GenFuncTraj this is the learned symplectic map. For any other model with predict_with_grad and
    history k = 1 (the unconstrained history-1 regression head of the issue) it is (q + dx, m v_new).
    """
    m = masses[:, None]
    bx = None if box is None else box[None]

    def fn(q, p):
        if isinstance(model, GenFuncTraj):
            big_q, big_p, _ = model.step(q[None], p[None], types, bx, masses, n_iter=n_iter, create_graph=True)
            return big_q[0], big_p[0]
        dx, v = model.predict_with_grad(q[None, None], (p / m)[None, None].to(q.dtype), types, bx, masses,
                                        n_steps=1)
        return q + dx[0], v[0] * m

    return fn
