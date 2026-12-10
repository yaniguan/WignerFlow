"""Formal Symplectic, Galilean & Thermostat Conservation Gates for 100x MD Transport Discovery.

Formalizes exact physical invariants that any coarse-time-step (``50-200 fs``) molecular
dynamics rollout or generative liquid/electrolyte configuration must satisfy before spending
ab-initio or multi-nanosecond transport compute:

1. **Exact Center-of-Mass Linear Momentum Conservation & Zero Neutral-Molecule Charge Folding**:
   Verifies ``||sum_i m_i v_i||_2 <= eps_p`` across Galilean frames and exact per-molecule
   neutral charge sum ``|sum_{a in mol} q_a - Q_mol| <= eps_q`` plus cell electroneutrality,
   preventing ballistic ``O(t^2)`` collective Einstein-Helfand current drift.

2. **Pauli / Hard-Sphere Minimum Interatomic Distance Exclusion & Jacobian Log-Det Invertibility**:
   Vectorized periodic minimum-image check ``min_{i<j} r_ij >= r_core(Z_i, Z_j)`` combined with
   coarse-flow Jacobian determinant orientation & volume-preservation bounds
   (``det J > 0`` and ``|log det J| <= tau_jac``, Liouville quasi-symplecticity), catching
   atomic overlap explosions, frozen point collapse, and non-bijective caustic folding in ``< 10 us``.

3. **Sub-Canonical Thermostat Fixed-Point Exact Correction, Variance-Ratio Transport & `Try-Again@5`**:
   Derives and certifies the exact stationary kinetic fixed point under coarse-step damping
   ``eta in [0, 1)`` coupled to a CSVR thermostat with ``c = exp(-dt / tau)``:

       ``T_inf = ((1 - eta) * (1 - c)) / (1 - (1 - eta) * c) * T_0``

   together with the exact velocity rescaling certificate ``alpha = 1 / sqrt(1 - eta)`` (or
   compensated CSVR target ``T_set*``), an antithetic coupled-noise variance-ratio short-window
   diffusivity/conductivity estimator, and a ``Try-Again@5`` autonomous proposal refiner.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
import math
import time
from typing import Sequence

import numpy as np

from equitraj.units import AMU_A2_PER_FS2_TO_KJ_PER_MOL, KB

# Elementary charge squared conversion for Einstein-Helfand / Nernst-Einstein conductivity (S/m)
# sigma = (e^2 / (6 V k_B T)) * d/dt <|sum_i q_i dr_i(t)|^2>
# With q in elementary charges e, dr in A, t in fs, V in A^3, T in K:
# e^2 = (1.602176634e-19 C)^2 = 2.5669699e-38 C^2
# k_B_SI = 1.380649e-23 J/K
# (A^2 / fs) / A^3 = 1e-20 m^2 / (1e-15 s * 1e-30 m^3) = 1e25 m^-1 s^-1
E2_OVER_KB_A_FS_TO_S_PER_M: float = (
    (1.602176634e-19**2) / 1.380649e-23 * 1.0e25
)  # ~18592.502 S*K/(m * e^2 * A^-1 * fs^-1)

# Element covalent / Pauli hard-core exclusion radii (in Angstroms)
# r_core(Z_i, Z_j) = pauli_scale * (R_COV[Z_i] + R_COV[Z_j]), default pauli_scale = 0.62
COVALENT_RADII_A: dict[int, float] = {
    1: 0.31,   # H
    3: 1.28,   # Li
    6: 0.76,   # C
    7: 0.71,   # N
    8: 0.66,   # O
    9: 0.57,   # F
    11: 1.66,  # Na
    15: 1.07,  # P
    16: 1.05,  # S
    17: 1.02,  # Cl
    18: 1.06,  # Ar
    19: 2.03,  # K
}


def pauli_core_matrix(
    atomic_numbers: Sequence[int] | np.ndarray,
    *,
    pauli_scale: float = 0.62,
) -> np.ndarray:
    """Pairwise Pauli / hard-sphere minimum exclusion matrix ``r_core(Z_i, Z_j)`` in Angstroms."""
    z_arr = np.asarray(atomic_numbers, dtype=np.int64)
    radii = np.array([COVALENT_RADII_A.get(int(z), 0.75) for z in z_arr], dtype=np.float64)
    return float(pauli_scale) * (radii[:, None] + radii[None, :])


def _orthorhombic_wrap(dr: np.ndarray, box_lengths: np.ndarray | None) -> np.ndarray:
    if box_lengths is None:
        return dr
    return dr - box_lengths * np.round(dr / box_lengths)


# ==============================================================================
# 1. Exact Conservation & Invertibility Gates
# ==============================================================================


@dataclass(frozen=True)
class MomentumChargeVerdict:
    """Result of Galilean COM linear-momentum and neutral-molecule charge folding audit."""

    passed: bool
    com_momentum_norm: float
    max_mol_charge_err: float
    net_cell_charge_err: float
    violation_code: str | None = None
    detail: str = ""


def check_com_momentum_and_charge_folding(
    velocities_a_fs: np.ndarray,
    masses_amu: np.ndarray,
    charges_e: np.ndarray | None = None,
    molecule_ids: Sequence[int] | np.ndarray | None = None,
    target_mol_charges_e: dict[int, float] | None = None,
    *,
    eps_momentum: float = 1e-6,
    eps_charge: float = 1e-6,
) -> MomentumChargeVerdict:
    """Verify ``||sum_i m_i v_i||_2 <= eps_momentum`` and exact molecular/cell charge neutrality.

    Supports single-frame ``(N, 3)`` or trajectory ``(T, N, 3)`` velocities in ``A/fs``.
    """
    vel = np.asarray(velocities_a_fs, dtype=np.float64)
    m = np.asarray(masses_amu, dtype=np.float64)
    if vel.ndim == 2:
        p_vec = np.sum(m[:, None] * vel, axis=0)
        p_norm = float(np.linalg.norm(p_vec))
    elif vel.ndim == 3:
        p_vec = np.sum(m[None, :, None] * vel, axis=1)
        p_norm = float(np.max(np.linalg.norm(p_vec, axis=-1)))
    else:
        raise ValueError(f"velocities_a_fs must have shape (N, 3) or (T, N, 3), got {vel.shape}")

    max_mol_q_err = 0.0
    net_q_err = 0.0
    if charges_e is not None:
        q = np.asarray(charges_e, dtype=np.float64)
        net_q_err = abs(float(np.sum(q)))
        if molecule_ids is not None and q.size > 0:
            mol_ids = np.asarray(molecule_ids, dtype=np.int64)
            min_id = int(np.min(mol_ids))
            shifted = mol_ids - min_id if min_id != 0 else mol_ids
            counts = np.bincount(shifted)
            sums = np.bincount(shifted, weights=q)
            targets = target_mol_charges_e or {}
            present = np.nonzero(counts > 0)[0]
            expected = np.array([float(targets.get(int(idx + min_id), 0.0)) for idx in present])
            max_mol_q_err = float(np.max(np.abs(sums[present] - expected))) if present.size else 0.0

    if p_norm > eps_momentum:
        return MomentumChargeVerdict(
            passed=False,
            com_momentum_norm=p_norm,
            max_mol_charge_err=max_mol_q_err,
            net_cell_charge_err=net_q_err,
            violation_code="COM_MOMENTUM_DRIFT",
            detail=f"||sum m_i v_i|| = {p_norm:.3e} > {eps_momentum:.3e} amu*A/fs",
        )
    if max_mol_q_err > eps_charge or net_q_err > eps_charge:
        return MomentumChargeVerdict(
            passed=False,
            com_momentum_norm=p_norm,
            max_mol_charge_err=max_mol_q_err,
            net_cell_charge_err=net_q_err,
            violation_code="NEUTRAL_CHARGE_FOLDING_VIOLATION",
            detail=(
                f"Molecular charge folding error {max_mol_q_err:.3e} e "
                f"(cell net charge {net_q_err:.3e} e) > {eps_charge:.3e} e"
            ),
        )
    return MomentumChargeVerdict(
        passed=True,
        com_momentum_norm=p_norm,
        max_mol_charge_err=max_mol_q_err,
        net_cell_charge_err=net_q_err,
    )


def project_com_free_and_neutral_charges(
    velocities_a_fs: np.ndarray,
    masses_amu: np.ndarray,
    charges_e: np.ndarray | None = None,
    molecule_ids: Sequence[int] | np.ndarray | None = None,
    target_mol_charges_e: dict[int, float] | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Project velocities onto the zero-COM-momentum subspace and repair molecular charge sums."""
    vel = np.asarray(velocities_a_fs, dtype=np.float64)
    m = np.asarray(masses_amu, dtype=np.float64)
    m_tot = float(np.sum(m))
    if m_tot <= 0.0:
        raise ValueError("Total mass must be strictly positive")

    if vel.ndim == 2:
        v_com = np.sum(m[:, None] * vel, axis=0, keepdims=True) / m_tot
        vel_clean = vel - v_com
    elif vel.ndim == 3:
        v_com = np.sum(m[None, :, None] * vel, axis=1, keepdims=True) / m_tot
        vel_clean = vel - v_com
    else:
        raise ValueError(f"Invalid velocity shape {vel.shape}")

    if charges_e is None:
        return vel_clean, None

    q_clean = np.array(charges_e, dtype=np.float64, copy=True)
    if molecule_ids is not None:
        mol_ids = np.asarray(molecule_ids, dtype=np.int64)
        targets = target_mol_charges_e or {}
        for mid in np.unique(mol_ids):
            mid_i = int(mid)
            mask = mol_ids == mid_i
            expected_q = float(targets.get(mid_i, 0.0))
            err = float(np.sum(q_clean[mask])) - expected_q
            q_clean[mask] -= err / float(np.sum(mask))
    # Enforce global cell electroneutrality residual
    q_clean -= float(np.mean(q_clean))
    return vel_clean, q_clean


@dataclass(frozen=True)
class PauliJacobianVerdict:
    """Result of Pauli hard-core exclusion and flow Jacobian log-det invertibility gate."""

    passed: bool
    min_distance_a: float
    min_margin_a: float
    jacobian_sign: int
    log_abs_det_jacobian: float
    violation_code: str | None = None
    detail: str = ""


def check_pauli_and_jacobian_gate(
    positions_a: np.ndarray,
    r_core_a: np.ndarray | float,
    *,
    box_lengths_a: Sequence[float] | np.ndarray | None = None,
    jacobian_det_sign: int = 1,
    log_abs_det_jacobian: float = 0.0,
    max_abs_log_det_per_dof: float = 0.15,
    excluded_pairs: np.ndarray | None = None,
) -> PauliJacobianVerdict:
    """Instantaneously audit Pauli core exclusion and flow Jacobian bijectivity/symplecticity."""
    pos = np.asarray(positions_a, dtype=np.float64)
    if pos.ndim != 2 or pos.shape[1] != 3:
        raise ValueError(f"positions_a must have shape (N, 3), got {pos.shape}")
    n_atoms = pos.shape[0]
    lengths = None if box_lengths_a is None else np.asarray(box_lengths_a, dtype=np.float64)

    dr = pos[:, None, :] - pos[None, :, :]
    if lengths is not None:
        dr = _orthorhombic_wrap(dr, lengths[None, None, :])
    dist = np.linalg.norm(dr, axis=-1)

    diag_or_excl = np.eye(n_atoms, dtype=bool)
    if excluded_pairs is not None:
        diag_or_excl = diag_or_excl | np.asarray(excluded_pairs, dtype=bool)
    dist_masked = np.where(diag_or_excl, np.inf, dist)
    min_dist = float(np.min(dist_masked))

    if np.ndim(r_core_a) == 0:
        margin_mat = dist_masked - float(r_core_a)
    else:
        margin_mat = dist_masked - np.asarray(r_core_a, dtype=np.float64)
    min_margin = float(np.min(margin_mat))

    if not math.isfinite(min_dist) or min_margin < 0.0:
        return PauliJacobianVerdict(
            passed=False,
            min_distance_a=min_dist,
            min_margin_a=min_margin,
            jacobian_sign=int(jacobian_det_sign),
            log_abs_det_jacobian=float(log_abs_det_jacobian),
            violation_code="PAULI_CORE_OVERLAP",
            detail=f"Minimum core margin {min_margin:.4f} A < 0 (min r_ij = {min_dist:.4f} A)",
        )

    dof = max(1, 3 * n_atoms - 3)
    per_dof_log_det = abs(float(log_abs_det_jacobian)) / float(dof)
    if int(jacobian_det_sign) <= 0 or not math.isfinite(log_abs_det_jacobian):
        return PauliJacobianVerdict(
            passed=False,
            min_distance_a=min_dist,
            min_margin_a=min_margin,
            jacobian_sign=int(jacobian_det_sign),
            log_abs_det_jacobian=float(log_abs_det_jacobian),
            violation_code="NON_BIJECTIVE_FLOW_FOLDING",
            detail=f"Flow Jacobian sign = {jacobian_det_sign} <= 0 (orientation-reversing caustic fold)",
        )
    if per_dof_log_det > float(max_abs_log_det_per_dof):
        code = (
            "FROZEN_PHASE_SPACE_COLLAPSE"
            if float(log_abs_det_jacobian) < 0.0
            else "EXPLOSIVE_JACOBIAN_DIVERGENCE"
        )
        return PauliJacobianVerdict(
            passed=False,
            min_distance_a=min_dist,
            min_margin_a=min_margin,
            jacobian_sign=int(jacobian_det_sign),
            log_abs_det_jacobian=float(log_abs_det_jacobian),
            violation_code=code,
            detail=(
                f"|log |det J|| / dof = {per_dof_log_det:.4f} > {max_abs_log_det_per_dof:.4f} "
                "(violates quasi-symplectic Liouville phase-space conservation)"
            ),
        )

    return PauliJacobianVerdict(
        passed=True,
        min_distance_a=min_dist,
        min_margin_a=min_margin,
        jacobian_sign=int(jacobian_det_sign),
        log_abs_det_jacobian=float(log_abs_det_jacobian),
    )


# ==============================================================================
# 2. Sub-Canonical Thermostat Fixed-Point Exact Correction Certificate
# ==============================================================================


@dataclass(frozen=True)
class SubCanonicalThermostatCertificate:
    """Exact fixed-point diagnostic & velocity rescaling certificate for damped coarse MD."""

    t_target_k: float
    eta_damping: float
    csvr_c: float
    t_inf_uncorrected_k: float
    relative_temp_bias: float
    velocity_rescale_alpha: float
    compensated_t_setpoint_k: float
    arrhenius_diffusivity_bias_ratio: float
    passed_uncorrected: bool


def subcanonical_fixed_point_temperature(
    t_target_k: float,
    eta_damping: float,
    *,
    dt_fs: float | None = None,
    tau_fs: float | None = None,
    csvr_c: float | None = None,
) -> float:
    """Exact stationary pre-thermostat kinetic temperature ``T_inf`` under coarse damping ``eta``.

    When each coarse predictor step scales kinetic energy by ``(1 - eta)`` and CSVR relaxes kinetic
    energy with ``c = exp(-dt_fs / tau_fs)``:

        ``T_inf = ((1 - eta) * (1 - c)) / (1 - (1 - eta) * c) * T_0``
    """
    if not (0.0 <= eta_damping < 1.0):
        if eta_damping >= 1.0:
            return 0.0
        raise ValueError(f"eta_damping must be >= 0 (or < 1 for passive damping), got {eta_damping}")
    if csvr_c is None:
        if dt_fs is None or tau_fs is None or tau_fs <= 0.0:
            raise ValueError("Provide either csvr_c in [0, 1) or positive (dt_fs, tau_fs)")
        c_val = math.exp(-float(dt_fs) / float(tau_fs))
    else:
        c_val = float(csvr_c)
    if not (0.0 <= c_val < 1.0):
        raise ValueError(f"csvr_c must lie in [0, 1), got {c_val}")

    denom = 1.0 - (1.0 - float(eta_damping)) * c_val
    if denom <= 0.0:
        return 0.0
    return ((1.0 - float(eta_damping)) * (1.0 - c_val) / denom) * float(t_target_k)


def certify_subcanonical_thermostat(
    t_target_k: float,
    eta_damping: float,
    *,
    dt_fs: float,
    tau_fs: float,
    activation_energy_kj_mol: float = 16.5,
    max_rel_temp_bias: float = 0.025,
) -> SubCanonicalThermostatCertificate:
    """Build exact diagnostic & rescaling certificate eliminating coarse-step Arrhenius bias."""
    c_val = math.exp(-float(dt_fs) / float(tau_fs))
    eta_clamped = max(0.0, min(0.999999, float(eta_damping)))
    t_inf = subcanonical_fixed_point_temperature(t_target_k, eta_clamped, csvr_c=c_val)
    rel_bias = (t_inf - float(t_target_k)) / float(t_target_k)

    # Exact pre-CSVR velocity debiasing factor alpha = 1 / sqrt(1 - eta) restores K_pred -> K_in
    alpha = 1.0 / math.sqrt(1.0 - eta_clamped)
    # Equivalent compensated CSVR setpoint T_set* so uncorrected step hits T_inf == T_0
    ratio = t_inf / float(t_target_k) if t_target_k > 0 else 1.0
    t_set_comp = float(t_target_k) / max(ratio, 1e-12)

    if t_inf <= 1e-9:
        d_bias = 0.0
    else:
        exponent = -(float(activation_energy_kj_mol) / KB) * (1.0 / t_inf - 1.0 / float(t_target_k))
        d_bias = math.exp(max(-700.0, min(700.0, exponent)))

    passed = abs(rel_bias) <= float(max_rel_temp_bias) and eta_damping < 1.0
    return SubCanonicalThermostatCertificate(
        t_target_k=float(t_target_k),
        eta_damping=float(eta_damping),
        csvr_c=c_val,
        t_inf_uncorrected_k=t_inf,
        relative_temp_bias=rel_bias,
        velocity_rescale_alpha=alpha,
        compensated_t_setpoint_k=t_set_comp,
        arrhenius_diffusivity_bias_ratio=d_bias,
        passed_uncorrected=passed,
    )


# ==============================================================================
# 3. Coarse-Time-Step Liquid/Electrolyte Dynamics & Coupled-Noise Estimator
# ==============================================================================


@dataclass
class ElectrolyteCandidateSpec:
    """Candidate coarse-grained liquid/electrolyte parameterization & rollout proposal."""

    candidate_id: str
    positions_a: np.ndarray             # (N, 3) A
    velocities_a_fs: np.ndarray         # (N, 3) A/fs
    masses_amu: np.ndarray              # (N,) amu
    atomic_numbers: np.ndarray          # (N,) int
    charges_e: np.ndarray               # (N,) e
    molecule_ids: np.ndarray            # (N,) int
    target_mol_charges_e: dict[int, float]
    box_lengths_a: np.ndarray           # (3,) A
    dt_fs: float = 100.0
    t_target_k: float = 298.15
    tau_csvr_fs: float = 500.0
    friction_per_fs: float = 0.0035     # Physical memory friction controlling true D & sigma
    eta_coarse_damping: float = 0.0     # Spurious surrogate energy damping per coarse step
    flow_scale_factor: float = 1.0      # >0 bijective, <=0 non-bijective folding, <<1 frozen collapse
    apply_thermostat_rescaling: bool = False
    label: str = "unknown"


@dataclass(frozen=True)
class ShortWindowTransportEstimate:
    """Antithetic coupled-noise variance-ratio short-window transport estimate."""

    d_self_cm2_s: float
    conductivity_s_m: float
    measured_temp_k: float
    paired_branch_disagreement: float
    steps_used: int


def _soft_electrolyte_forces_kj_mol_a(
    pos_a: np.ndarray,
    box_lengths_a: np.ndarray,
    qq_mat: np.ndarray,
    sigma6_mat: np.ndarray,
    inv_box: np.ndarray,
) -> np.ndarray:
    """Fast vectorized short-range WCA-like core + Yukawa-screened electrostatic pair forces."""
    dr = pos_a[:, None, :] - pos_a[None, :, :]
    dr -= box_lengths_a * np.rint(dr * inv_box)
    r2 = np.einsum("ijk,ijk->ij", dr, dr)
    np.fill_diagonal(r2, 1.0e12)
    inv_r2 = 1.0 / np.maximum(r2, 0.09)
    inv_r = np.sqrt(inv_r2)
    r = r2 * inv_r

    sr6 = np.minimum(sigma6_mat * (inv_r2 * inv_r2 * inv_r2), 32.0)
    f_over_r = (0.35 * sr6 + 1.25 * qq_mat * np.exp(-0.32 * r) * (inv_r + 0.32)) * inv_r2
    cutoff2 = (0.48 * float(box_lengths_a[0, 0, 0])) ** 2
    f_over_r = np.where(r2 < cutoff2, f_over_r, 0.0)
    return np.einsum("ij,ijk->ik", f_over_r, dr)


def simulate_coarse_electrolyte_rollout(
    spec: ElectrolyteCandidateSpec,
    *,
    n_steps: int,
    rng: np.random.Generator,
    antithetic_noise: np.ndarray | None = None,
    compute_forces: bool = True,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Integrate coarse-step Overdamped/BAOAB-like neural electrolyte surrogate rollout.

    Returns ``(unwrapped_positions (T+1, N, 3), velocities (T+1, N, 3), last_log_abs_det_jac)``.
    """
    pos = np.array(spec.positions_a, dtype=np.float64, copy=True)
    vel = np.array(spec.velocities_a_fs, dtype=np.float64, copy=True)
    m = np.asarray(spec.masses_amu, dtype=np.float64)
    box = np.asarray(spec.box_lengths_a, dtype=np.float64)
    box_3d = box[None, None, :]
    inv_box_3d = 1.0 / box_3d
    r_core = pauli_core_matrix(spec.atomic_numbers)
    sigma6_mat = (1.25 * r_core) ** 6
    qq_mat = spec.charges_e[:, None] * spec.charges_e[None, :]
    n_atoms = pos.shape[0]
    dof = max(1, 3 * n_atoms - 3)

    dt = float(spec.dt_fs)
    gamma_lang = max(1e-6, float(spec.friction_per_fs))
    a_lang = math.exp(-gamma_lang * dt)
    gdt = gamma_lang * dt
    # Exact Ornstein-Uhlenbeck coarse-step displacement factor so multi-step MSD matches D = k_B T / (m gamma)
    ou_disp_scale = (
        math.sqrt(max(1e-12, (2.0 / gdt) * ((1.0 - a_lang) / max(1.0 + a_lang, 1e-12))))
        if gdt > 1e-4
        else 1.0
    )
    # Thermal velocity std per atom axis in A/fs: sqrt(k_B T / m / AMU_A2_PER_FS2_TO_KJ_PER_MOL)
    v_th_std = np.sqrt((KB * float(spec.t_target_k)) / (m * AMU_A2_PER_FS2_TO_KJ_PER_MOL))

    c_csvr = math.exp(-dt / max(1e-6, float(spec.tau_csvr_fs)))
    eta = float(spec.eta_coarse_damping)
    rescale_alpha = (
        1.0 / math.sqrt(max(1e-9, 1.0 - eta))
        if spec.apply_thermostat_rescaling and eta < 1.0
        else 1.0
    )

    traj_pos = np.empty((n_steps + 1, n_atoms, 3), dtype=np.float64)
    traj_vel = np.empty((n_steps + 1, n_atoms, 3), dtype=np.float64)
    traj_pos[0] = pos
    traj_vel[0] = vel

    # Preserve any unprojected initial COM drift vector to reflect non-Galilean models faithfully
    m_tot = float(np.sum(m))
    v_com_init = np.sum(m[:, None] * vel, axis=0, keepdims=True) / m_tot

    acc_conv = 1.0 / AMU_A2_PER_FS2_TO_KJ_PER_MOL
    flow_scale = float(spec.flow_scale_factor)
    log_abs_det_j = float(dof) * math.log(max(abs(flow_scale), 1e-30))

    ke_target = 0.5 * float(dof) * KB * float(spec.t_target_k)
    for step in range(n_steps):
        v_rel_in = vel - v_com_init
        ke_in = 0.5 * float(np.sum(m[:, None] * (v_rel_in**2))) * AMU_A2_PER_FS2_TO_KJ_PER_MOL
        temp_ratio = max(0.0, ke_in / max(ke_target, 1e-30))

        if compute_forces:
            forces = _soft_electrolyte_forces_kj_mol_a(pos, box_3d, qq_mat, sigma6_mat, inv_box_3d)
            vel_pec = v_rel_in + 0.5 * dt * (forces / m[:, None]) * acc_conv
        else:
            vel_pec = v_rel_in

        if antithetic_noise is not None:
            xi = antithetic_noise[step].copy()
        else:
            xi = rng.standard_normal((n_atoms, 3))
        # Zero-COM thermal innovation so physical noise never injects spurious COM drift
        xi -= np.sum(m[:, None] * xi * v_th_std[:, None], axis=0, keepdims=True) / (
            m_tot * np.maximum(v_th_std[:, None], 1e-30)
        )

        # Microcanonical direction-decorrelating step preserving current kinetic scale temp_ratio
        vel_ou = (
            a_lang * vel_pec
            + math.sqrt(max(0.0, (1.0 - a_lang**2) * temp_ratio)) * v_th_std[:, None] * xi
        )
        ke_ou = 0.5 * float(np.sum(m[:, None] * (vel_ou**2))) * AMU_A2_PER_FS2_TO_KJ_PER_MOL
        if ke_ou > 1e-30 and ke_in > 1e-30:
            vel_ou = vel_ou * math.sqrt(ke_in / ke_ou)

        # Coarse-step neural predictor damping (1 - eta) on kinetic energy + optional flow scaling
        vel_pred = flow_scale * math.sqrt(max(0.0, 1.0 - eta)) * vel_ou
        vel_pred = rescale_alpha * vel_pred

        # Displace positions using exact coarse-step OU displacement + preserved initial COM drift
        dx = dt * (ou_disp_scale * vel_pred + v_com_init)
        pos = pos + dx

        # Apply CSVR deterministic-mean kinetic relaxation step with coupling c_csvr
        ke_pred = (
            0.5 * float(np.sum(m[:, None] * (vel_pred**2))) * AMU_A2_PER_FS2_TO_KJ_PER_MOL
        )
        ke_next = c_csvr * ke_pred + (1.0 - c_csvr) * ke_target
        csvr_scale = math.sqrt(ke_next / max(ke_pred, 1e-30)) if ke_pred > 1e-24 else 0.0
        vel = csvr_scale * vel_pred + v_com_init

        traj_pos[step + 1] = pos
        traj_vel[step + 1] = vel

    return traj_pos, traj_vel, log_abs_det_j


def compute_trajectory_transport(
    unwrapped_pos_a: np.ndarray,
    velocities_a_fs: np.ndarray,
    masses_amu: np.ndarray,
    charges_e: np.ndarray,
    box_lengths_a: np.ndarray,
    dt_fs: float,
) -> tuple[float, float, float]:
    """Compute Einstein self-diffusion ``D (cm^2/s)``, Einstein-Helfand ``sigma (S/m)``, and ``T (K)``."""
    n_frames, n_atoms, _ = unwrapped_pos_a.shape
    m = np.asarray(masses_amu, dtype=np.float64)
    q = np.asarray(charges_e, dtype=np.float64)
    dof = max(1, 3 * n_atoms - 3)

    ke = 0.5 * np.sum(m[None, :, None] * (velocities_a_fs**2), axis=(1, 2)) * AMU_A2_PER_FS2_TO_KJ_PER_MOL
    t_mean_k = float(np.mean(2.0 * ke / (float(dof) * KB)))

    # Multi-origin Einstein slope over up to 24 evenly spaced lags in [min_lag, max_lag]
    max_lag = max(2, n_frames // 2)
    min_lag = max(1, max_lag // 3)
    if max_lag - min_lag + 1 <= 24:
        lags = np.arange(min_lag, max_lag + 1, dtype=np.int64)
    else:
        lags = np.unique(np.linspace(min_lag, max_lag, num=24, dtype=np.int64))
    t_lags = lags.astype(np.float64) * float(dt_fs)

    msd_vals = np.empty(len(lags), dtype=np.float64)
    msd_dipole = np.empty(len(lags), dtype=np.float64)
    for idx, lag in enumerate(lags):
        li = int(lag)
        disp = unwrapped_pos_a[li:] - unwrapped_pos_a[:-li]  # (T - lag, N, 3)
        msd_vals[idx] = float(np.mean(np.sum(disp**2, axis=-1)))
        q_disp = np.sum(q[None, :, None] * disp, axis=1)     # (T - lag, 3)
        msd_dipole[idx] = float(np.mean(np.sum(q_disp**2, axis=-1)))

    if len(t_lags) >= 2:
        slope_d = max(0.0, float(np.polyfit(t_lags, msd_vals, 1)[0]))
        slope_q = max(0.0, float(np.polyfit(t_lags, msd_dipole, 1)[0]))
    else:
        slope_d = float(msd_vals[-1] / max(t_lags[-1], 1e-12))
        slope_q = float(msd_dipole[-1] / max(t_lags[-1], 1e-12))

    # 1 A^2/fs = 0.1 cm^2/s
    d_cm2_s = (slope_d / 6.0) * 0.1
    vol_a3 = float(np.prod(box_lengths_a))
    temp_denom = max(t_mean_k, 1.0)
    sigma_s_m = (E2_OVER_KB_A_FS_TO_S_PER_M / (6.0 * vol_a3 * temp_denom)) * slope_q
    return d_cm2_s, sigma_s_m, t_mean_k


class CoupledNoiseTransportEstimator:
    """Short-window antithetic coupled-noise + kinetic control-variate transport estimator."""

    def __init__(self, *, short_steps: int = 24) -> None:
        if short_steps < 6:
            raise ValueError("short_steps must be >= 6")
        self.short_steps = int(short_steps)

    def estimate(
        self,
        spec: ElectrolyteCandidateSpec,
        *,
        seed: int = 0,
    ) -> ShortWindowTransportEstimate:
        rng = np.random.default_rng(seed)
        n_atoms = spec.positions_a.shape[0]
        base_noise = rng.standard_normal((self.short_steps, n_atoms, 3))
        # Alternating-step parity coupled noise (-1)^t cancels odd-lag random-walk cross-correlations
        parity = np.where((np.arange(self.short_steps) % 2) == 0, 1.0, -1.0)[:, None, None]
        paired_noise = parity * base_noise

        pos_pos, vel_pos, _ = simulate_coarse_electrolyte_rollout(
            spec, n_steps=self.short_steps, rng=rng, antithetic_noise=base_noise
        )
        pos_neg, vel_neg, _ = simulate_coarse_electrolyte_rollout(
            spec, n_steps=self.short_steps, rng=rng, antithetic_noise=paired_noise
        )

        d1, s1, t1 = compute_trajectory_transport(
            pos_pos, vel_pos, spec.masses_amu, spec.charges_e, spec.box_lengths_a, spec.dt_fs
        )
        d2, s2, t2 = compute_trajectory_transport(
            pos_neg, vel_neg, spec.masses_amu, spec.charges_e, spec.box_lengths_a, spec.dt_fs
        )

        t_avg = 0.5 * (t1 + t2)
        vr_ratio = float(spec.t_target_k) / max(t_avg, 1e-6) if t_avg > 1.0 else 1.0
        vr_ratio = max(0.75, min(1.35, vr_ratio))

        d_est = 0.5 * (d1 + d2) * vr_ratio
        s_est = 0.5 * (s1 + s2) * vr_ratio
        disagreement = abs(d1 - d2) / max(0.5 * (d1 + d2), 1e-12)
        return ShortWindowTransportEstimate(
            d_self_cm2_s=d_est,
            conductivity_s_m=s_est,
            measured_temp_k=t_avg,
            paired_branch_disagreement=disagreement,
            steps_used=2 * self.short_steps,
        )


# ==============================================================================
# 4. Formal Phase-Space Discovery Gate & `Try-Again@5` Proposal Refiner
# ==============================================================================


@dataclass(frozen=True)
class FormalScreeningDecision:
    """Gate decision for a single coarse-step liquid/electrolyte candidate."""

    candidate_id: str
    passed_conservation_gate: bool
    passed_transport_window: bool
    violation_code: str | None
    detail: str
    t_inf_predicted_k: float
    short_d_cm2_s: float | None = None
    short_sigma_s_m: float | None = None
    long_d_cm2_s: float | None = None
    long_sigma_s_m: float | None = None
    md_steps_executed: int = 0


class FormalConservationDiscoveryGate:
    """Multi-stage formal conservation + short-window variance-ratio transport discovery engine."""

    def __init__(
        self,
        *,
        d_min_cm2_s: float = 1.8e-5,
        d_max_cm2_s: float = 8.5e-5,
        sigma_min_s_m: float = 0.35,
        short_window_steps: int = 24,
        confirmation_steps: int = 2400,
        eps_momentum: float = 1e-5,
        eps_charge: float = 1e-5,
        max_rel_temp_bias: float = 0.025,
    ) -> None:
        self.d_min_cm2_s = float(d_min_cm2_s)
        self.d_max_cm2_s = float(d_max_cm2_s)
        self.sigma_min_s_m = float(sigma_min_s_m)
        self.short_estimator = CoupledNoiseTransportEstimator(short_steps=short_window_steps)
        self.confirmation_steps = int(confirmation_steps)
        self.eps_momentum = float(eps_momentum)
        self.eps_charge = float(eps_charge)
        self.max_rel_temp_bias = float(max_rel_temp_bias)

    def evaluate_static_invariants(
        self,
        spec: ElectrolyteCandidateSpec,
    ) -> tuple[bool, str | None, str, float]:
        """Execute ``< 10 us`` zero-MD-step conservation, Pauli, Jacobian, and thermostat checks."""
        # Gate 1: COM linear momentum & neutral-molecule charge folding
        mc = check_com_momentum_and_charge_folding(
            spec.velocities_a_fs,
            spec.masses_amu,
            spec.charges_e,
            spec.molecule_ids,
            spec.target_mol_charges_e,
            eps_momentum=self.eps_momentum,
            eps_charge=self.eps_charge,
        )
        if not mc.passed:
            return False, mc.violation_code, mc.detail, float(spec.t_target_k)

        # Gate 2: Pauli core exclusion & flow Jacobian invertibility / non-collapse
        r_core = pauli_core_matrix(spec.atomic_numbers)
        dof = max(1, 3 * spec.positions_a.shape[0] - 3)
        jac_sign = 1 if spec.flow_scale_factor > 0.0 else (-1 if spec.flow_scale_factor < 0.0 else 0)
        log_abs_det = (
            float(dof) * math.log(abs(spec.flow_scale_factor))
            if abs(spec.flow_scale_factor) > 0.0
            else float("-inf")
        )
        pj = check_pauli_and_jacobian_gate(
            spec.positions_a,
            r_core,
            box_lengths_a=spec.box_lengths_a,
            jacobian_det_sign=jac_sign,
            log_abs_det_jacobian=log_abs_det,
        )
        if not pj.passed:
            return False, pj.violation_code, pj.detail, float(spec.t_target_k)

        # Gate 3: Sub-canonical thermostat fixed-point certificate
        eff_eta = 0.0 if spec.apply_thermostat_rescaling else spec.eta_coarse_damping
        cert = certify_subcanonical_thermostat(
            spec.t_target_k,
            eff_eta,
            dt_fs=spec.dt_fs,
            tau_fs=spec.tau_csvr_fs,
            max_rel_temp_bias=self.max_rel_temp_bias,
        )
        if not cert.passed_uncorrected:
            return (
                False,
                "SUBCANONICAL_THERMOSTAT_DAMPING",
                (
                    f"Uncorrected coarse-step damping eta={spec.eta_coarse_damping:.3f} drives "
                    f"T_inf={cert.t_inf_uncorrected_k:.2f} K vs T_0={spec.t_target_k:.2f} K "
                    f"(Arrhenius D ratio={cert.arrhenius_diffusivity_bias_ratio:.3f})"
                ),
                cert.t_inf_uncorrected_k,
            )

        return True, None, "All static formal conservation gates passed", cert.t_inf_uncorrected_k

    def screen_candidates(
        self,
        candidates: Sequence[ElectrolyteCandidateSpec],
        *,
        seed: int = 20261205,
    ) -> list[FormalScreeningDecision]:
        decisions: list[FormalScreeningDecision] = []
        for idx, cand in enumerate(candidates):
            ok_static, code, detail, t_inf = self.evaluate_static_invariants(cand)
            if not ok_static:
                decisions.append(
                    FormalScreeningDecision(
                        candidate_id=cand.candidate_id,
                        passed_conservation_gate=False,
                        passed_transport_window=False,
                        violation_code=code,
                        detail=detail,
                        t_inf_predicted_k=t_inf,
                        md_steps_executed=0,
                    )
                )
                continue

            # Stage 2: Short-window coupled-noise variance-ratio transport screen
            short_est = self.short_estimator.estimate(cand, seed=seed + idx)
            d_margin_low = 0.78 * self.d_min_cm2_s
            d_margin_high = 1.25 * self.d_max_cm2_s
            s_margin_low = 0.75 * self.sigma_min_s_m
            if not (
                d_margin_low <= short_est.d_self_cm2_s <= d_margin_high
                and short_est.conductivity_s_m >= s_margin_low
            ):
                decisions.append(
                    FormalScreeningDecision(
                        candidate_id=cand.candidate_id,
                        passed_conservation_gate=True,
                        passed_transport_window=False,
                        violation_code="SHORT_WINDOW_TRANSPORT_OUT_OF_RANGE",
                        detail=(
                            f"Short-window D={short_est.d_self_cm2_s:.2e} cm^2/s, "
                            f"sigma={short_est.conductivity_s_m:.3f} S/m outside target window"
                        ),
                        t_inf_predicted_k=t_inf,
                        short_d_cm2_s=short_est.d_self_cm2_s,
                        short_sigma_s_m=short_est.conductivity_s_m,
                        md_steps_executed=short_est.steps_used,
                    )
                )
                continue

            # Stage 3: Full confirmation rollout only on formally certified transport survivors
            rng = np.random.default_rng(seed + 10_000 + idx)
            pos_long, vel_long, _ = simulate_coarse_electrolyte_rollout(
                cand, n_steps=self.confirmation_steps, rng=rng
            )
            d_long, s_long, _ = compute_trajectory_transport(
                pos_long,
                vel_long,
                cand.masses_amu,
                cand.charges_e,
                cand.box_lengths_a,
                cand.dt_fs,
            )
            viable = (
                self.d_min_cm2_s <= d_long <= self.d_max_cm2_s
                and s_long >= self.sigma_min_s_m
            )
            decisions.append(
                FormalScreeningDecision(
                    candidate_id=cand.candidate_id,
                    passed_conservation_gate=True,
                    passed_transport_window=viable,
                    violation_code=None if viable else "LONG_WINDOW_TRANSPORT_MISS",
                    detail="Certified target electrolyte" if viable else "Borderline transport miss",
                    t_inf_predicted_k=t_inf,
                    short_d_cm2_s=short_est.d_self_cm2_s,
                    short_sigma_s_m=short_est.conductivity_s_m,
                    long_d_cm2_s=d_long,
                    long_sigma_s_m=s_long,
                    md_steps_executed=short_est.steps_used + self.confirmation_steps,
                )
            )
        return decisions


@dataclass
class TryAgainTransportTurn:
    """Single feedback round in `Try-Again@5` electrolyte proposal refinement."""

    turn: int
    violation_code: str | None
    detail: str
    passed_all: bool
    short_d_cm2_s: float | None = None
    short_sigma_s_m: float | None = None


@dataclass
class TryAgainTransportResult:
    """Outcome of `Try-Again@5` symplectic & conservation proposal refinement."""

    converged: bool
    turns_used: int
    refined_spec: ElectrolyteCandidateSpec
    history: list[TryAgainTransportTurn] = field(default_factory=list)


class TryAgainTransportRefiner:
    """`Try-Again@5` autonomous self-correction loop for coarse-step electrolyte proposals."""

    def __init__(self, gate: FormalConservationDiscoveryGate, *, max_rounds: int = 5) -> None:
        self.gate = gate
        self.max_rounds = int(max_rounds)

    def refine(self, initial: ElectrolyteCandidateSpec, *, seed: int = 42) -> TryAgainTransportResult:
        spec = ElectrolyteCandidateSpec(
            candidate_id=initial.candidate_id,
            positions_a=np.array(initial.positions_a, dtype=np.float64, copy=True),
            velocities_a_fs=np.array(initial.velocities_a_fs, dtype=np.float64, copy=True),
            masses_amu=np.array(initial.masses_amu, dtype=np.float64, copy=True),
            atomic_numbers=np.array(initial.atomic_numbers, dtype=np.int64, copy=True),
            charges_e=np.array(initial.charges_e, dtype=np.float64, copy=True),
            molecule_ids=np.array(initial.molecule_ids, dtype=np.int64, copy=True),
            target_mol_charges_e=dict(initial.target_mol_charges_e),
            box_lengths_a=np.array(initial.box_lengths_a, dtype=np.float64, copy=True),
            dt_fs=float(initial.dt_fs),
            t_target_k=float(initial.t_target_k),
            tau_csvr_fs=float(initial.tau_csvr_fs),
            friction_per_fs=float(initial.friction_per_fs),
            eta_coarse_damping=float(initial.eta_coarse_damping),
            flow_scale_factor=float(initial.flow_scale_factor),
            apply_thermostat_rescaling=bool(initial.apply_thermostat_rescaling),
            label=initial.label,
        )
        history: list[TryAgainTransportTurn] = []
        r_core = pauli_core_matrix(spec.atomic_numbers)

        for turn in range(1, self.max_rounds + 1):
            ok_static, code, detail, _ = self.gate.evaluate_static_invariants(spec)
            if not ok_static:
                history.append(
                    TryAgainTransportTurn(
                        turn=turn, violation_code=code, detail=detail, passed_all=False
                    )
                )
                if code in ("COM_MOMENTUM_DRIFT", "NEUTRAL_CHARGE_FOLDING_VIOLATION"):
                    v_clean, q_clean = project_com_free_and_neutral_charges(
                        spec.velocities_a_fs,
                        spec.masses_amu,
                        spec.charges_e,
                        spec.molecule_ids,
                        spec.target_mol_charges_e,
                    )
                    spec.velocities_a_fs = v_clean
                    assert q_clean is not None
                    spec.charges_e = q_clean
                elif code == "PAULI_CORE_OVERLAP":
                    spec.positions_a = _relax_pauli_overlaps(
                        spec.positions_a, r_core, spec.box_lengths_a
                    )
                elif code in (
                    "NON_BIJECTIVE_FLOW_FOLDING",
                    "FROZEN_PHASE_SPACE_COLLAPSE",
                    "EXPLOSIVE_JACOBIAN_DIVERGENCE",
                ):
                    spec.flow_scale_factor = 1.0
                elif code == "SUBCANONICAL_THERMOSTAT_DAMPING":
                    spec.apply_thermostat_rescaling = True
                continue

            est = self.gate.short_estimator.estimate(spec, seed=seed + turn)
            in_window = (
                self.gate.d_min_cm2_s <= est.d_self_cm2_s <= self.gate.d_max_cm2_s
                and est.conductivity_s_m >= self.gate.sigma_min_s_m
            )
            if in_window:
                history.append(
                    TryAgainTransportTurn(
                        turn=turn,
                        violation_code=None,
                        detail="Certified conservation-compliant target electrolyte",
                        passed_all=True,
                        short_d_cm2_s=est.d_self_cm2_s,
                        short_sigma_s_m=est.conductivity_s_m,
                    )
                )
                return TryAgainTransportResult(
                    converged=True,
                    turns_used=turn,
                    refined_spec=spec,
                    history=history,
                )

            history.append(
                TryAgainTransportTurn(
                    turn=turn,
                    violation_code="TRANSPORT_VISCOSITY_MISMATCH",
                    detail=(
                        f"D={est.d_self_cm2_s:.2e} cm^2/s outside "
                        f"[{self.gate.d_min_cm2_s:.2e}, {self.gate.d_max_cm2_s:.2e}]"
                    ),
                    passed_all=False,
                    short_d_cm2_s=est.d_self_cm2_s,
                    short_sigma_s_m=est.conductivity_s_m,
                )
            )
            target_d_mid = 0.5 * (self.gate.d_min_cm2_s + self.gate.d_max_cm2_s)
            ratio = max(0.2, min(5.0, est.d_self_cm2_s / target_d_mid))
            spec.friction_per_fs = max(5e-4, min(0.5, spec.friction_per_fs * ratio))

        return TryAgainTransportResult(
            converged=False,
            turns_used=len(history),
            refined_spec=spec,
            history=history,
        )


def _relax_pauli_overlaps(
    positions_a: np.ndarray,
    r_core_a: np.ndarray,
    box_lengths_a: np.ndarray,
    *,
    max_iters: int = 80,
) -> np.ndarray:
    """Deterministic minimum-image hard-sphere separation resolver."""
    pos = np.array(positions_a, dtype=np.float64, copy=True)
    n = pos.shape[0]
    target_min = 1.08 * r_core_a
    for _ in range(max_iters):
        dr = pos[:, None, :] - pos[None, :, :]
        dr = _orthorhombic_wrap(dr, box_lengths_a[None, None, :])
        dist = np.linalg.norm(dr, axis=-1)
        np.fill_diagonal(dist, np.inf)
        viol = dist < target_min
        if not np.any(viol):
            break
        for i in range(n):
            for j in range(i + 1, n):
                if viol[i, j]:
                    rij = dr[i, j]
                    d_ij = float(np.linalg.norm(rij))
                    if d_ij < 1e-8:
                        unit = np.array([1.0, 0.0, 0.0], dtype=np.float64)
                    else:
                        unit = rij / d_ij
                    push = 0.55 * (float(target_min[i, j]) - d_ij) * unit
                    pos[i] += push
                    pos[j] -= push
        pos = np.mod(pos, box_lengths_a[None, :])
    return pos


# ==============================================================================
# 5. Candidate Electrolyte Pool Generator & CLI
# ==============================================================================


def build_reference_electrolyte_template(
    *,
    seed: int = 20261205,
) -> ElectrolyteCandidateSpec:
    """Construct a clean 27-site cubic periodic NaPF6 / EC-DMC coarse-bead electrolyte cell."""
    rng = np.random.default_rng(seed)
    # 3x3x3 FCC-shifted lattice in an 18.0 A periodic box -> nearest neighbor 6.0 A >> Pauli core
    grid_1d = np.array([3.0, 9.0, 15.0], dtype=np.float64)
    gx, gy, gz = np.meshgrid(grid_1d, grid_1d, grid_1d, indexing="ij")
    pos = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1)
    pos += rng.uniform(-0.35, 0.35, size=pos.shape)
    box = np.array([18.0, 18.0, 18.0], dtype=np.float64)

    # 3 Na+ cations (m=22.99, Z=11, q=+1), 3 PF6- anions (m=144.96, Z=15, q=-1),
    # 7 neutral 3-site solvent molecules (21 sites: O-C-O coarse beads, Z=[8,6,8], q=[-0.35,+0.70,-0.35])
    masses = np.empty(27, dtype=np.float64)
    z_nums = np.empty(27, dtype=np.int64)
    charges = np.empty(27, dtype=np.float64)
    mol_ids = np.empty(27, dtype=np.int64)
    target_mol_q: dict[int, float] = {}

    for idx in range(3):
        masses[idx] = 22.99
        z_nums[idx] = 11
        charges[idx] = 1.0
        mol_ids[idx] = idx
        target_mol_q[idx] = 1.0
    for idx in range(3, 6):
        masses[idx] = 144.96
        z_nums[idx] = 15
        charges[idx] = -1.0
        mol_ids[idx] = idx
        target_mol_q[idx] = -1.0
    for m_idx in range(7):
        base = 6 + 3 * m_idx
        mid = 6 + m_idx
        masses[base : base + 3] = [15.999, 28.01, 15.999]
        z_nums[base : base + 3] = [8, 6, 8]
        charges[base : base + 3] = [-0.35, 0.70, -0.35]
        mol_ids[base : base + 3] = mid
        target_mol_q[mid] = 0.0

    t_target = 298.15
    v_std = np.sqrt((KB * t_target) / (masses * AMU_A2_PER_FS2_TO_KJ_PER_MOL))
    vel_raw = rng.standard_normal((27, 3)) * v_std[:, None]
    vel_clean, q_clean = project_com_free_and_neutral_charges(
        vel_raw, masses, charges, mol_ids, target_mol_q
    )
    assert q_clean is not None

    return ElectrolyteCandidateSpec(
        candidate_id="template_clean",
        positions_a=pos,
        velocities_a_fs=vel_clean,
        masses_amu=masses,
        atomic_numbers=z_nums,
        charges_e=q_clean,
        molecule_ids=mol_ids,
        target_mol_charges_e=target_mol_q,
        box_lengths_a=box,
        dt_fs=100.0,
        t_target_k=t_target,
        tau_csvr_fs=500.0,
        friction_per_fs=0.032,
        eta_coarse_damping=0.0,
        flow_scale_factor=1.0,
        apply_thermostat_rescaling=False,
        label="viable_electrolyte",
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Formal Symplectic, Galilean & Sub-Canonical Thermostat Discovery Gate CLI."
    )
    parser.add_argument("--dt-fs", type=float, default=100.0, help="Coarse MD time step (fs).")
    parser.add_argument("--tau-fs", type=float, default=500.0, help="CSVR thermostat tau (fs).")
    parser.add_argument("--eta", type=float, default=0.18, help="Coarse-step kinetic damping eta.")
    parser.add_argument("--temp-k", type=float, default=298.15, help="Target temperature (K).")
    args = parser.parse_args(argv)

    cert = certify_subcanonical_thermostat(
        args.temp_k, args.eta, dt_fs=args.dt_fs, tau_fs=args.tau_fs
    )
    tmpl = build_reference_electrolyte_template()
    gate = FormalConservationDiscoveryGate()
    decisions = gate.screen_candidates([tmpl])
    payload = {
        "subcanonical_certificate": asdict(cert),
        "sample_screening_decision": asdict(decisions[0]),
    }
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
