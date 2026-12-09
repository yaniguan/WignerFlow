"""Short CPU audits and thermostat runs get no v0 pass/fail verdict (issue #108)."""
import json
import sys
from pathlib import Path

import pytest
import yaml

from equitraj.verdict import v0_not_applicable_reason, v0_passed, v0_status
from scripts.evaluate import resolve_thermostat_target

ROOT = Path(__file__).resolve().parents[1]


def _metrics(steps, n_rollouts, tau=0.0, all_pass=True, **extra):
    return {"n_rollouts": n_rollouts, "steps": steps, "thermostat_tau_fs": tau, "head": "flow", "stride_fs": 50.0,
            "train_step": 10000, "T_ground_truth_K": 94.9, "stability": {"crashed": 0},
            "temperature": {"T_model_second_half_K": 92.0, "rel_err": 0.03},
            "rdf": {"peak_pos_err_A": 0.01, "peak_height_rel_err": 0.01}, "vacf": {"first_zero_rel_err": 0.01},
            "diffusion": {"rel_err": 0.05}, "v0_verdict": {"all_pass": all_pass}, **extra}


def test_reason_labels():
    assert v0_not_applicable_reason(10000, 15) is None
    assert v0_not_applicable_reason(1000, 3) == "not applicable (short run)"
    assert v0_not_applicable_reason(10000, 15, 500.0) == "not applicable (thermostat)"
    assert v0_not_applicable_reason(100, 1, 500.0) == "not applicable (short run, thermostat)"
    assert v0_not_applicable_reason(10000, 15, 0.0, "lj") == "not applicable (energy filter)"


def test_status_of_old_and_new_files():
    assert v0_status(_metrics(10000, 15)) is True
    assert v0_status(_metrics(10000, 15, all_pass=False)) is False
    # older files stored a dict verdict for short and CSVR runs; the rule applies to them too
    assert v0_status(_metrics(1000, 3)) == "not applicable (short run)"
    assert v0_status(_metrics(10000, 15, tau=500.0)) == "not applicable (thermostat)"
    assert not v0_passed(_metrics(1000, 3)) and v0_passed(_metrics(10000, 15))


def test_make_results_marks_short_and_csvr_rows(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT / "scripts"))
    import make_results  # noqa: PLC0415

    runs = {"eval": _metrics(10000, 15, all_pass=False),
            "eval_cpu_3x1000": _metrics(1000, 3, data_dir="data/argon_eval_50ps",
                                        data_config={"platform": "numpy"}, speed={"device": "cpu"},
                                        energy={"H_drift_kJ_mol_ns_dof_mean": -0.442}),
            "eval_csvr500": _metrics(10000, 15, tau=500.0)}
    for name, m in runs.items():
        d = tmp_path / "results" / "argon" / "B_S3a_seed1" / name
        d.mkdir(parents=True)
        (d / "metrics.json").write_text(json.dumps(m), encoding="utf-8")
    gt = tmp_path / "results" / "argon" / "ground_truth"
    gt.mkdir(parents=True)
    (gt / "metrics.json").write_text(json.dumps({
        "n_traj": 2, "T_mean_K": 94.9, "energy_drift_kJmol_per_ns_per_dof": {"mean": -6.58e-5, "max_abs": 1e-4},
        "rdf": {"Ar-Ar": {"first_peak_A": 3.69, "first_peak_height": 2.86}}, "diffusion": {"D_cm2_per_s": 2.2e-5},
        "per_traj": [{"ns_per_day_with_io": 500.0, "platform": "CPU"}]}), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    make_results.main()
    rows = {line.split("|")[1].strip(): line for line in (tmp_path / "RESULTS.md").read_text().splitlines()
            if line.startswith("| argon/")}
    assert rows["argon/B_S3a_seed1, step 10000"].rstrip().endswith("| **fail** |")
    cpu = rows["argon/B_S3a_seed1 (eval_cpu_3x1000), step 10000"]
    assert cpu.rstrip().endswith("| n/a (short run) |")
    assert "data/argon_eval_50ps (NumPy)" in cpu and "from data/argon, not this set" in cpu
    assert rows["argon/B_S3a_seed1 (eval_csvr500), step 10000"].rstrip().endswith("| n/a (thermostat) |")
    assert "0.5 Å (fixed); min d not stored" in cpu


def test_csvr_target_defaults_to_data_config_temperature():
    assert resolve_thermostat_target(None, {"temperature_K": 95.0}, 94.0) == (95.0, "data config temperature_K")
    assert resolve_thermostat_target(90.0, {"temperature_K": 95.0}, 94.0) == (90.0, "cli")
    assert resolve_thermostat_target(None, None, 94.0)[0] == 94.0


def test_eval_50ps_config_reproduces_recorded_data_config():
    cfg = yaml.safe_load((ROOT / "configs/data/argon_eval_50ps.yaml").read_text())
    m = json.loads((ROOT / "results/argon/B_S3a_seed1/eval_step10000_cpu_3x1000/metrics.json").read_text())
    assert cfg == m["data_config"]


def test_summarize_seeds_ignores_not_applicable_verdicts():
    sys.path.insert(0, str(ROOT / "scripts"))
    from summarize_seeds import summarize  # noqa: PLC0415

    good = _metrics(10000, 15)
    short = {**_metrics(1000, 3), "v0_verdict": "not applicable (short run)"}
    assert summarize([good, short])["all_pass_seeds"] == 1


@pytest.mark.parametrize("path", ["results/argon/cpu_reduced/comparison.json",
                                  "results/argon/cpu_reduced/comparison_2026-10-29.json"])
def test_cpu_reduced_comparison_commands_match_metrics(path):
    d = json.loads((ROOT / path).read_text())
    evals = [c["command"] for c in d["commands"] if c["name"].startswith("evaluation_")]
    for name, m in d["metrics"].items():
        if "command" in m:  # files that record the command in the metrics must list the same one
            assert m["command"] in evals, name
