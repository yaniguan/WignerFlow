"""Inference-time switch S6: CSVR thermostat (Bussi, Donadio, Parrinello 2007), TrajCast style.

Applied to the model's predicted velocities after every rollout step. It is NOT part of the model;
any result that uses it is labeled as such. It answers: "is the model stable once its
kinetic-energy drift is corrected?"
"""

import math

import torch

from equitraj.units import AMU_A2_PER_FS2_TO_KJ_PER_MOL, KB


def csvr(vel, masses, t_target, tau_fs, dt_fs, dof, generator=None):
    """Rescale velocities (B, N, 3) so that the kinetic energy relaxes to t_target with time constant tau.

    Uses the exact CSVR update of the kinetic energy K:
        K' = K e^{-dt/tau} + K0/dof (1 - e^{-dt/tau}) (R1^2 + sum_{i=2}^{dof} Ri^2)
             + 2 e^{-dt/(2 tau)} sqrt(K0/dof (1 - e^{-dt/tau}) K) R1
    with K0 = dof k_B T / 2 and Ri standard normal.
    """
    if dof < 1:
        raise ValueError(f"dof must be >= 1, got {dof}")
    v = vel.double()
    m = masses.to(device=v.device, dtype=torch.float64)
    k = 0.5 * torch.einsum("n,bnd->b", m, v**2) * AMU_A2_PER_FS2_TO_KJ_PER_MOL
    k0 = 0.5 * dof * KB * t_target
    c = math.exp(-dt_fs / tau_fs)
    gen_dev = v.device if generator is None else generator.device
    r1 = torch.randn(k.shape, generator=generator, dtype=k.dtype, device=gen_dev).to(v.device)
    # sum of (dof - 1) squared normals = chi-squared with dof - 1 degrees of freedom = 2 * Gamma((dof-1)/2)
    if dof == 1:
        s = torch.zeros_like(k)
    elif generator is None:
        gamma = torch.distributions.Gamma(torch.tensor((dof - 1) / 2.0, dtype=k.dtype), torch.tensor(1.0, dtype=k.dtype))
        s = 2.0 * gamma.sample(k.shape).to(k.device)
    else:
        conc = torch.full(k.shape, (dof - 1) / 2.0, dtype=k.dtype, device=gen_dev)
        s = (2.0 * torch._standard_gamma(conc, generator=generator)).to(v.device)
    k_new = k * c + k0 / dof * (1 - c) * (r1**2 + s) + 2 * math.sqrt(c) * torch.sqrt(k0 / dof * (1 - c) * k) * r1
    k_new = torch.clamp(k_new, min=0.0)
    scale = torch.where(k > 0, torch.sqrt(k_new / k.clamp_min(1e-300)), torch.zeros_like(k))
    v_out = v * scale[:, None, None]
    if (k == 0).any():
        for b_idx in torch.nonzero(k == 0).flatten().tolist():
            if k_new[b_idx] > 0:
                z = torch.randn(v[b_idx].shape, generator=generator, dtype=v.dtype, device=gen_dev).to(v.device)
                z = z * m.rsqrt()[:, None]
                if v.shape[1] > 1 and dof <= 3 * v.shape[1] - 3:
                    z = z - (z * m[:, None]).sum(0, keepdim=True) / m.sum()
                kz = 0.5 * (m[:, None] * z**2).sum() * AMU_A2_PER_FS2_TO_KJ_PER_MOL
                if kz > 0:
                    v_out[b_idx] = z * torch.sqrt(k_new[b_idx] / kz)
    return v_out.to(vel.dtype)


# ---------------------------------------------------------------------------------------------------
# Inference-time switch S7: FlashMD-style energy filter (issue #123).
#
# After every model step the center-of-mass-free velocities are rescaled globally so that
# U_ref(x) + K(v) equals the total energy H(0) of the starting frame. U_ref is a reference potential:
# the exact LJ force field (equitraj/energy.py, energy only) or a learned energy such as FF_S0.
# Like CSVR, it is NOT part of the model, and because it needs U_ref it is a diagnostic, not a
# replacement for the force-field-free rollout. Results that use it are labeled (metrics.json
# "energy_filter", eval_efilter_* directories) and get no v0 verdict.
# ---------------------------------------------------------------------------------------------------


def energy_rescale(vel, masses, u_ref=None, h_target=None, *, u_current=None, e_target=None, max_scale=None):
    """Rescale velocities (B, N, 3) to match target total energy.

    - Switch S7 (default positional `(vel, masses, u_ref, h_target)`): rescales COM-free velocities so
      `u_ref + K = h_target` per system while keeping center-of-mass velocity unchanged, returning
      `(v_out, fallback)` where `fallback` `(B,)` bool marks systems with `u_ref + K_com >= h_target`.
    - Switch S5 (`u_current=..., e_target=..., max_scale=...`): scales full velocities by clamped factor
      `alpha in [1/max_scale, max_scale]` so `u_current + K(alpha * vel) = e_target`, returning
      `(v_out, scale)`.
    """
    if u_current is not None or e_target is not None or max_scale is not None:
        ms = 2.0 if max_scale is None else float(max_scale)
        if ms < 1.0:
            raise ValueError(f"max_scale must be >= 1.0, got {ms}")
        u_in = u_current if u_current is not None else u_ref
        e_in = e_target if e_target is not None else h_target
        v = vel.double()
        m = masses.to(device=v.device, dtype=torch.float64)
        u = torch.as_tensor(u_in, device=v.device, dtype=torch.float64)
        e0 = torch.as_tensor(e_in, device=v.device, dtype=torch.float64)
        k = 0.5 * torch.einsum("n,bnd->b", m, v**2) * AMU_A2_PER_FS2_TO_KJ_PER_MOL
        k_des = (e0 - u).clamp_min(0.0)
        raw = torch.where(k > 1e-30, torch.sqrt(k_des / k.clamp_min(1e-30)), torch.ones_like(k))
        scale = raw.clamp(min=1.0 / ms, max=ms)
        return (v * scale[:, None, None]).to(vel.dtype), scale.float()

    v = vel.double()
    m = masses.to(device=v.device, dtype=torch.float64)
    v_com = torch.einsum("n,bnd->bd", m, v) / m.sum()
    v_int = v - v_com[:, None, :]
    k_int = 0.5 * torch.einsum("n,bnd->b", m, v_int**2) * AMU_A2_PER_FS2_TO_KJ_PER_MOL
    k_com = 0.5 * m.sum() * (v_com**2).sum(-1) * AMU_A2_PER_FS2_TO_KJ_PER_MOL
    k_target = h_target.to(v).double() - u_ref.to(v).double() - k_com
    fallback = (k_target <= 0) | (k_int <= 0) | ~torch.isfinite(k_target)
    scale = torch.where(fallback, torch.ones_like(k_int), torch.sqrt(k_target.clamp_min(0) / k_int.clamp_min(1e-300)))
    v_out = torch.where(fallback[:, None, None], v, v_com[:, None, :] + v_int * scale[:, None, None])
    return v_out.to(vel.dtype), fallback


def lj_energy_fn():
    """U_ref(x, box) with the exact LJ argon force field of the ground truth (energy only, no forces)."""
    from equitraj.energy import lj_potential  # noqa: PLC0415

    def energy(pos, box):
        if box is None:
            raise ValueError("the LJ argon energy filter needs a periodic box")
        return lj_potential(pos, box)

    return energy


def learned_energy_fn(ff_model, types):
    """U_ref(x, box) from a learned energy model (EquiFF, e.g. FF_S0), in kJ/mol.

    The additive offset of a learned energy cancels, because H(0) is measured with the same function.
    """
    def energy(pos, box):
        with torch.no_grad():
            e = ff_model.atomic_energy(pos.to(next(ff_model.parameters()).dtype), types, box)
            return (e * ff_model.force_scale).double()

    return energy
