"""Autoregressive rollout: the model replaces the integrator. No OpenMM here.

Positions are accumulated in float64 (x_new = x_last + dx) so rounding does not build up
over 10^4+ steps; the model itself runs in float32.
"""

import time

import torch

from equitraj.model import remove_angular_momentum
from equitraj.neighbors import minimum_image
from equitraj.pair_masks import exclusion_mask
from equitraj.energy import kinetic
from equitraj.thermostat import csvr, energy_rescale
from equitraj.units import AMU_A2_PER_FS2_TO_KJ_PER_MOL, KB


def temperature(vel, masses, n_constraints=0):
    """Instantaneous temperature (K) per system. vel: (B, N, 3) Å/fs."""
    ke = 0.5 * torch.einsum("n,bnd->b", masses.double(), vel.double() ** 2) * AMU_A2_PER_FS2_TO_KJ_PER_MOL
    dof = 3 * vel.shape[1] - n_constraints - 3
    if dof <= 0:
        return torch.zeros_like(ke)
    return 2 * ke / (dof * KB)


def min_pair_distance(pos, box, excluded_pairs=None):
    """Smallest interatomic distance per system (minimum image). pos: (B, N, 3), box: (B, 3, 3) or None."""
    dr = pos[:, :, None, :] - pos[:, None, :, :]
    if box is not None:
        dr = minimum_image(dr, box[:, None].to(dr.dtype))
    d = torch.linalg.norm(dr, dim=-1)
    n = pos.shape[1]
    mask = exclusion_mask(excluded_pairs, n, d.device) | torch.eye(n, dtype=torch.bool, device=d.device)
    d = d.masked_fill(mask, float("inf"))
    return d.flatten(1).min(dim=1).values


def max_bond_deviation(pos, bonds, r0, box=None):
    """Largest relative bond-length deviation |r - r0| / r0 per system. bonds: (n_bonds, 2)."""
    if bonds is None or bonds.numel() == 0:
        return pos.new_zeros(pos.shape[0])
    dr = pos[:, bonds[:, 0]] - pos[:, bonds[:, 1]]
    if box is not None:
        bx = box[None] if box.ndim == 2 else box
        dr = minimum_image(dr, bx.to(dr.dtype))
    r = torch.linalg.norm(dr, dim=-1)
    return ((r - r0) / r0).abs().max(dim=1).values


@torch.no_grad()
def rollout(model, pos, vel, types, box, masses, n_steps, sampling_steps=10, save_every=1,
            min_dist=0.5, t_max=None, bonds=None, bond_r0=None, max_bond_dev=0.5, check_every=10,
            thermostat=None, energy_fn=None, history=20, monitor=None, predictor=None,
            constraint_projector=None, excluded_pairs=None, *, t_min=None, generator=None,
            return_state=False, step_offset=0, check_on_last=True,
            conserve_energy=False, zero_angular_momentum=False, energy_filter=None):
    """Roll out B systems in parallel.

    pos, vel: (B, k, N, 3) context (Å, Å/fs). box: (B, 3, 3) or None. Returns a dict with saved frames (n_saved, B, N, 3),
    crash_step (B,) = first step at which a crash criterion fired (-1 if never), timing, and
    'diagnostics' (StabilityMonitor.diagnostics(): crash reasons, offending atoms, T/KE drift, ...).
    Crash criteria: NaN, a pair closer than min_dist Å, temperature above t_max or below t_min ('frozen'),
    a bond off by more than max_bond_dev (relative). Crashed systems keep being integrated, but their frames
    after the crash should be ignored.
    thermostat: None (model only) or dict(t_target, tau_fs, dt_fs) for the CSVR switch S6.
    energy_fn: optional callable(pos (B, N, 3), box) -> (B,) potential energy in kJ/mol, tracked by the monitor.
    history: number of checks kept in crash reports. monitor: a custom StabilityMonitor (then the
    crash-criterion arguments above are ignored).
    predictor: optional object with predict(); defaults to the model. Off unless passed in.
    constraint_projector: optional DistanceProjector. Off by default. Applied after the thermostat.
    excluded_pairs: optional symmetric boolean (N, N) mask. True skips that pair. Off by default.
    generator: optional torch.Generator for deterministic flow noise and CSVR thermostat sampling.
    return_state: when True, include a resumable 'state' dict (float64 context positions, float32
        context velocities, global step count, and RNG state if generator is given).
    step_offset: starting global step index before this call (0 for fresh rollouts).
    energy_filter: None (model only), a callable U_ref(pos (B, N, 3), box) -> (B,) kJ/mol, or a dict with
        "energy_fn" and optionally "h0" (B,). Switch S7 (thermostat.energy_rescale): after every step the
        COM-free velocities are rescaled so that U_ref + K equals H0 (default: U_ref + K of the newest
        context frame). Steps where U_ref >= H0 leave the velocities unchanged and are counted in
        out["energy_filter"]["fallback_steps"]. Cannot be combined with the thermostat.
    """
    from equitraj.monitor import StabilityMonitor  # monitor.py imports this module

    if min(n_steps, save_every, check_every, sampling_steps) < 1 or step_offset < 0:
        raise ValueError("step counts and intervals must be positive and step_offset >= 0")
    if predictor is None:
        predictor = model
    base_model = getattr(predictor, "model", predictor)
    device = next(model.parameters()).device
    b = pos.shape[0]
    x = pos.to(device, torch.float64)
    v = vel.to(device, torch.float32)
    types, masses = types.to(device), masses.to(device)
    box = None if box is None else box.to(device)
    if conserve_energy and energy_fn is None:
        raise ValueError("conserve_energy=True (switch S5) requires energy_fn(pos, box)")
    if zero_angular_momentum and box is not None:
        raise ValueError("zero_angular_momentum=True is only valid for isolated systems in vacuum (box=None)")
    if monitor is None:
        monitor = StabilityMonitor(types, masses, box=box, min_dist=min_dist, t_max=t_max, t_min=t_min,
                                   bonds=bonds, bond_r0=bond_r0, max_bond_dev=max_bond_dev, energy_fn=energy_fn,
                                   history=history, stride_fs=getattr(model, "stride_fs", 1.0),
                                   excluded_pairs=excluded_pairs)
    projection_diagnostics = []
    e_target = None
    if conserve_energy:
        k0 = 0.5 * torch.einsum("n,bnd->b", masses.double(), v[:, -1].double() ** 2) * AMU_A2_PER_FS2_TO_KJ_PER_MOL
        u0 = energy_fn(x[:, -1].float(), box).to(device=device, dtype=torch.float64)
        e_target = u0 + k0
    n_constraints = 0 if constraint_projector is None else constraint_projector.n_constraints
    if constraint_projector is not None:
        monitor.n_constraints = n_constraints
    efilter_fn, h0, fallback = None, None, None
    if energy_filter is not None:
        if thermostat is not None:
            raise ValueError("use either the CSVR thermostat or the energy filter, not both")
        efilter_fn = energy_filter["energy_fn"] if isinstance(energy_filter, dict) else energy_filter
        h0 = energy_filter.get("h0") if isinstance(energy_filter, dict) else None
        if h0 is None:
            h0 = efilter_fn(x[:, -1], box).double() + kinetic(v[:, -1], masses)
        h0 = torch.as_tensor(h0, dtype=torch.float64, device=device).reshape(b)
        fallback = torch.zeros(b, dtype=torch.long, device=device)
    from equitraj.fast import FastRollout

    trusted_fast = (
        isinstance(predictor, FastRollout)
        and getattr(predictor.predict, "__func__", None) is FastRollout.predict
        and predictor.sliding_spatial_cache
    )
    if trusted_fast:
        predictor.reset_caches()

    n_atoms = x.shape[2]
    n_saved_max = (step_offset + n_steps) // save_every - step_offset // save_every
    saved_x = torch.empty((n_saved_max, b, n_atoms, 3), dtype=torch.float32, device="cpu") if n_saved_max > 0 else None
    saved_v = torch.empty((n_saved_max, b, n_atoms, 3), dtype=v.dtype, device="cpu") if n_saved_max > 0 else None
    save_idx = 0
    stage_cuda = device.type == "cuda" and n_saved_max > 0
    chunk_size = min(n_saved_max, max(int(check_every), 16)) if stage_cuda else 0
    gpu_x = torch.empty((chunk_size, b, n_atoms, 3), dtype=torch.float32, device=device) if stage_cuda else None
    gpu_v = torch.empty((chunk_size, b, n_atoms, 3), dtype=v.dtype, device=device) if stage_cuda else None
    buf_idx = 0

    def _flush_saved():
        nonlocal save_idx, buf_idx
        if buf_idx > 0:
            saved_x[save_idx:save_idx + buf_idx].copy_(gpu_x[:buf_idx])
            saved_v[save_idx:save_idx + buf_idx].copy_(gpu_v[:buf_idx])
            save_idx += buf_idx
            buf_idx = 0

    x_f32 = x.float()
    crash = torch.full((b,), -1, dtype=torch.long, device=device)
    t0 = time.time()
    for step in range(1, n_steps + 1):
        global_step = step_offset + step
        pred_kw = {"_trusted_slide": True} if trusted_fast else {}
        if (generator is not None and getattr(base_model, "head_type", None) == "flow"
                and hasattr(base_model, "com_free_noise")):
            noise = base_model.com_free_noise(b, types, masses, generator=generator, like=v)
            dx, v_new = predictor.predict(x_f32, v, types, box, masses, noise=noise, n_steps=sampling_steps, **pred_kw)
        else:
            dx, v_new = predictor.predict(x_f32, v, types, box, masses, n_steps=sampling_steps, **pred_kw)
        if thermostat is not None:
            dof_eff = max(3 * v_new.shape[1] - 3 - n_constraints, 1)
            if thermostat.get("kind") == "energy_rescale":
                ke_now = 0.5 * torch.einsum("n,bnd->b", masses.double(), v_new.double() ** 2) * AMU_A2_PER_FS2_TO_KJ_PER_MOL
                ke_tgt = 0.5 * dof_eff * KB * float(thermostat["t_target"])
                sc = torch.sqrt(ke_tgt / ke_now.clamp_min(1e-12)).to(v_new.dtype)
                v_new = v_new * sc[:, None, None]
            else:
                v_new = csvr(v_new, masses, thermostat["t_target"], thermostat["tau_fs"], thermostat["dt_fs"],
                             dof=dof_eff, generator=generator)
        x_new = x[:, -1] + dx.double()
        if efilter_fn is not None:
            v_new, fb = energy_rescale(v_new, masses, efilter_fn(x_new, box), h0)
            fallback += (fb & (crash < 0)).long()
        if constraint_projector is not None:
            x_new, v_new, stats = constraint_projector(x_new, v_new, masses, box)
            projection_diagnostics.append({"step": global_step, **stats})
        if zero_angular_momentum:
            v_new = remove_angular_momentum(x_new, v_new, masses)
        if conserve_energy:
            u_now = energy_fn(x_new.float(), box)
            v_new, _ = energy_rescale(v_new, masses, u_current=u_now, e_target=e_target)
        x_new_f32 = x_new.float()
        x = torch.cat([x[:, 1:], x_new[:, None]], dim=1)
        x_f32 = torch.cat([x_f32[:, 1:], x_new_f32[:, None]], dim=1)
        v = torch.cat([v[:, 1:], v_new[:, None]], dim=1)
        if global_step % save_every == 0:
            if stage_cuda:
                gpu_x[buf_idx].copy_(x_new_f32)
                gpu_v[buf_idx].copy_(v_new)
                buf_idx += 1
                if buf_idx == chunk_size:
                    _flush_saved()
            else:
                saved_x[save_idx].copy_(x_new_f32)
                saved_v[save_idx].copy_(v_new)
                save_idx += 1
        if global_step % check_every == 0 or (check_on_last and step == n_steps):
            bad = monitor.check(global_step, x_new, v_new)
            crash = torch.where((crash < 0) & bad, torch.full_like(crash, global_step), crash)
            if (crash >= 0).all():
                break
    _flush_saved()
    if device.type == "cuda":
        torch.cuda.synchronize()
    diagnostics = monitor.diagnostics()
    if constraint_projector is not None:
        diagnostics["constraint_projection"] = projection_diagnostics
    out = {
        "positions": saved_x[:save_idx] if save_idx > 0 else None,
        "velocities": saved_v[:save_idx] if save_idx > 0 else None,
        "crash_step": crash.cpu(),
        "steps_done": step,
        "wall_s": time.time() - t0,
        "diagnostics": diagnostics,
    }
    if efilter_fn is not None:
        out["energy_filter"] = {"H0_kJ_mol": h0.cpu().tolist(), "fallback_steps": fallback.cpu().tolist(),
                                "steps": int(step)}
    if return_state:
        out["state"] = {
            "context_positions": x.detach().cpu(),
            "context_velocities": v.detach().cpu(),
            "box": None if box is None else box.detach().cpu(),
            "types": types.detach().cpu(),
            "masses": masses.detach().cpu(),
            "steps_done": step_offset + step,
            "rng_state": None if generator is None else generator.get_state().clone().cpu(),
        }
    return out
