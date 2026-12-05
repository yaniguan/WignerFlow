"""Tests for Formal Symplectic, Galilean & Sub-Canonical Thermostat Conservation Discovery."""

from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.formal_100x_transport_discovery import run_benchmark  # noqa: E402
from equitraj.formal_conservation_discovery import (  # noqa: E402
    CoupledNoiseTransportEstimator,
    FormalConservationDiscoveryGate,
    TryAgainTransportRefiner,
    build_reference_electrolyte_template,
    certify_subcanonical_thermostat,
    check_com_momentum_and_charge_folding,
    check_pauli_and_jacobian_gate,
    compute_trajectory_transport,
    main as cli_main,
    pauli_core_matrix,
    project_com_free_and_neutral_charges,
    simulate_coarse_electrolyte_rollout,
    subcanonical_fixed_point_temperature,
)
import wignerflow.formal_conservation_discovery as wf_alias  # noqa: E402


def test_com_momentum_and_neutral_charge_folding_gates() -> None:
    tmpl = build_reference_electrolyte_template(seed=101)
    assert wf_alias.subcanonical_fixed_point_temperature is subcanonical_fixed_point_temperature

    v_ok = check_com_momentum_and_charge_folding(
        tmpl.velocities_a_fs,
        tmpl.masses_amu,
        tmpl.charges_e,
        tmpl.molecule_ids,
        tmpl.target_mol_charges_e,
    )
    assert v_ok.passed is True
    assert v_ok.com_momentum_norm < 1e-12
    assert v_ok.max_mol_charge_err < 1e-12
    assert v_ok.net_cell_charge_err < 1e-12

    # Inject COM velocity drift -> rejected immediately
    drifted_vel = tmpl.velocities_a_fs + np.array([[0.004, -0.002, 0.001]])
    v_com_bad = check_com_momentum_and_charge_folding(
        drifted_vel,
        tmpl.masses_amu,
        tmpl.charges_e,
        tmpl.molecule_ids,
        tmpl.target_mol_charges_e,
    )
    assert v_com_bad.passed is False
    assert v_com_bad.violation_code == "COM_MOMENTUM_DRIFT"

    # Inject neutral-solvent charge folding leak -> rejected immediately
    bad_q = tmpl.charges_e.copy()
    bad_q[6] += 0.08
    bad_q[9] -= 0.08  # Cell stays neutral, but neutral molecules 6 & 7 acquire +/-0.08 e net charge!
    v_q_bad = check_com_momentum_and_charge_folding(
        tmpl.velocities_a_fs,
        tmpl.masses_amu,
        bad_q,
        tmpl.molecule_ids,
        tmpl.target_mol_charges_e,
    )
    assert v_q_bad.passed is False
    assert v_q_bad.violation_code == "NEUTRAL_CHARGE_FOLDING_VIOLATION"
    assert v_q_bad.max_mol_charge_err == pytest.approx(0.08, abs=1e-9)

    # Projection repairs both COM momentum and molecular charge neutrality to machine precision
    vel_rep, q_rep = project_com_free_and_neutral_charges(
        drifted_vel,
        tmpl.masses_amu,
        bad_q,
        tmpl.molecule_ids,
        tmpl.target_mol_charges_e,
    )
    assert q_rep is not None
    v_repaired = check_com_momentum_and_charge_folding(
        vel_rep, tmpl.masses_amu, q_rep, tmpl.molecule_ids, tmpl.target_mol_charges_e
    )
    assert v_repaired.passed is True
    assert v_repaired.com_momentum_norm < 1e-13
    assert v_repaired.max_mol_charge_err < 1e-13


def test_pauli_core_exclusion_periodic_wrapping_and_jacobian_invertibility() -> None:
    tmpl = build_reference_electrolyte_template(seed=202)
    r_core = pauli_core_matrix(tmpl.atomic_numbers)

    ok = check_pauli_and_jacobian_gate(
        tmpl.positions_a,
        r_core,
        box_lengths_a=tmpl.box_lengths_a,
        jacobian_det_sign=1,
        log_abs_det_jacobian=0.0,
    )
    assert ok.passed is True
    assert ok.min_margin_a > 1.0

    # Periodic boundary collision across x = 0.04 A and x = 17.96 A in 18.0 A box (distance 0.08 A!)
    pbc_pos = tmpl.positions_a.copy()
    pbc_pos[0] = np.array([0.04, 5.0, 5.0])
    pbc_pos[1] = np.array([17.96, 5.0, 5.0])
    pbc_bad = check_pauli_and_jacobian_gate(
        pbc_pos, r_core, box_lengths_a=tmpl.box_lengths_a
    )
    assert pbc_bad.passed is False
    assert pbc_bad.violation_code == "PAULI_CORE_OVERLAP"
    assert pbc_bad.min_distance_a == pytest.approx(0.08, abs=1e-9)

    # Non-bijective caustic flow folding (det J <= 0)
    fold_bad = check_pauli_and_jacobian_gate(
        tmpl.positions_a,
        r_core,
        box_lengths_a=tmpl.box_lengths_a,
        jacobian_det_sign=-1,
        log_abs_det_jacobian=-0.02,
    )
    assert fold_bad.passed is False
    assert fold_bad.violation_code == "NON_BIJECTIVE_FLOW_FOLDING"

    # Frozen phase-space collapse (large negative log |det J|)
    frozen_bad = check_pauli_and_jacobian_gate(
        tmpl.positions_a,
        r_core,
        box_lengths_a=tmpl.box_lengths_a,
        jacobian_det_sign=1,
        log_abs_det_jacobian=-85.0,
    )
    assert frozen_bad.passed is False
    assert frozen_bad.violation_code == "FROZEN_PHASE_SPACE_COLLAPSE"


def test_subcanonical_thermostat_fixed_point_and_rescaling_certificate() -> None:
    t0 = 298.15
    dt_fs = 100.0
    tau_fs = 500.0
    c = math.exp(-dt_fs / tau_fs)

    # Boundary identities
    assert subcanonical_fixed_point_temperature(t0, 0.0, csvr_c=c) == pytest.approx(t0)
    assert subcanonical_fixed_point_temperature(t0, 0.25, csvr_c=0.0) == pytest.approx(0.75 * t0)

    eta = 0.22
    expected_t_inf = ((1.0 - eta) * (1.0 - c) / (1.0 - (1.0 - eta) * c)) * t0
    cert = certify_subcanonical_thermostat(t0, eta, dt_fs=dt_fs, tau_fs=tau_fs)
    assert cert.t_inf_uncorrected_k == pytest.approx(expected_t_inf)
    assert cert.passed_uncorrected is False
    assert cert.velocity_rescale_alpha == pytest.approx(1.0 / math.sqrt(1.0 - eta))

    # Empirical verification on coarse-step rollout: pre-CSVR displacement temperature matches T_inf,
    # and applying exact velocity rescaling restores T_0!
    spec_damped = build_reference_electrolyte_template(seed=303)
    spec_damped.eta_coarse_damping = eta
    spec_damped.apply_thermostat_rescaling = False

    spec_rescaled = deepcopy(spec_damped)
    spec_rescaled.apply_thermostat_rescaling = True

    rng1 = np.random.default_rng(777)
    pos_d, vel_d, _ = simulate_coarse_electrolyte_rollout(
        spec_damped, n_steps=500, rng=rng1, compute_forces=False
    )
    d_uncorr, _, _ = compute_trajectory_transport(
        pos_d[100:],
        vel_d[100:],
        spec_damped.masses_amu,
        spec_damped.charges_e,
        spec_damped.box_lengths_a,
        spec_damped.dt_fs,
    )

    rng2 = np.random.default_rng(777)
    pos_r, vel_r, _ = simulate_coarse_electrolyte_rollout(
        spec_rescaled, n_steps=500, rng=rng2, compute_forces=False
    )
    d_corr, _, t_post_corr = compute_trajectory_transport(
        pos_r[100:],
        vel_r[100:],
        spec_rescaled.masses_amu,
        spec_rescaled.charges_e,
        spec_rescaled.box_lengths_a,
        spec_rescaled.dt_fs,
    )

    # Uncorrected diffusivity scales linearly with T_inf / T_0 in pure Langevin diffusion!
    assert (d_uncorr / d_corr) == pytest.approx(expected_t_inf / t0, rel=0.05)
    assert t_post_corr == pytest.approx(t0, rel=0.02)


def test_coupled_noise_estimator_variance_reduction_and_try_again_refiner() -> None:
    tmpl = build_reference_electrolyte_template(seed=404)
    est_engine = CoupledNoiseTransportEstimator(short_steps=20)

    vr_estimates = [est_engine.estimate(tmpl, seed=1000 + s).d_self_cm2_s for s in range(16)]
    raw_estimates = []
    for s in range(16):
        rng = np.random.default_rng(2000 + s)
        p, v, _ = simulate_coarse_electrolyte_rollout(tmpl, n_steps=20, rng=rng)
        d_raw, _, _ = compute_trajectory_transport(
            p, v, tmpl.masses_amu, tmpl.charges_e, tmpl.box_lengths_a, tmpl.dt_fs
        )
        raw_estimates.append(d_raw)

    assert float(np.std(vr_estimates)) < float(np.std(raw_estimates))

    # Multi-defect proposal repaired in <= 5 rounds by TryAgainTransportRefiner
    gate = FormalConservationDiscoveryGate(short_window_steps=20, confirmation_steps=400)
    refiner = TryAgainTransportRefiner(gate, max_rounds=5)

    flawed = deepcopy(tmpl)
    flawed.velocities_a_fs = flawed.velocities_a_fs + np.array([[0.005, 0.0, -0.003]])
    flawed.charges_e[6] += 0.06
    flawed.positions_a[2] = flawed.positions_a[1] + np.array([0.05, 0.02, -0.01])
    flawed.flow_scale_factor = -0.9
    flawed.eta_coarse_damping = 0.24
    flawed.apply_thermostat_rescaling = False

    res = refiner.refine(flawed, seed=55)
    assert res.converged is True
    assert res.turns_used <= 5
    ok_final, code_final, _, _ = gate.evaluate_static_invariants(res.refined_spec)
    assert ok_final is True and code_final is None


def test_110x_transport_discovery_benchmark_and_cli(capsys) -> None:
    summary = run_benchmark(confirmation_steps=1200, short_window_steps=10, seed=20261205)
    assert summary["safety_and_recall"]["pathology_catch_rate_pct"] == 100.0
    assert summary["safety_and_recall"]["viable_recall_pct"] == 100.0
    assert summary["safety_and_recall"]["false_positive_candidates"] == 0
    assert summary["speedup"]["md_step_compute_speedup_x"] >= 110.0
    assert summary["speedup"]["wall_clock_speedup_x"] >= 110.0
    assert summary["try_again_at_5"]["recovery_rate_pct"] == 100.0

    rc = cli_main(["--dt-fs", "100", "--tau-fs", "500", "--eta", "0.20"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["subcanonical_certificate"]["passed_uncorrected"] is False
    assert payload["sample_screening_decision"]["passed_transport_window"] is True
