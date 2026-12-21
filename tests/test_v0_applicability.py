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
    assert v0_not_applicable_reason(10000, 15, rotation_filter=True) == "not applicable (rotation filter)"


def test_status_of_old_and_new_files():
    assert v0_status(_metrics(10000, 15)) is True
    assert v0_status(_metrics(10000, 15, all_pass=False)) is False
    # older files stored a dict verdict for short and CSVR runs; the rule applies to them too
    assert v0_status(_metrics(1000, 3)) == "not applicable (short run)"
    assert v0_status(_metrics(10000, 15, tau=500.0)) == "not applicable (thermostat)"
    assert not v0_passed(_metrics(1000, 3)) and v0_passed(_metrics(10000, 15))


def _all_crashed(steps, n_rollouts, verdict=None, **extra):
    m = {**_metrics(steps, n_rollouts, **extra), "stability": {"crashed": n_rollouts}}
    for key in ("temperature", "rdf", "vacf", "diffusion", "v0_verdict"):
        m.pop(key)
    if verdict is not None:
        m["v0_verdict"] = verdict
    return m


def test_all_crashed_full_run_is_a_fail():
    # older files: no stored verdict when every rollout crashed
    assert v0_status(_all_crashed(10000, 15)) is False
    assert v0_status(_all_crashed(1000, 3)) == "not applicable (short run)"
    assert v0_status(_all_crashed(10000, 15, tau=500.0)) == "not applicable (thermostat)"
    # new files store the verdict
    assert v0_status(_all_crashed(10000, 15, {"no_crash": False, "all_pass": False})) is False
    assert v0_status({**_all_crashed(10000, 15), "rotation_filter": True}) == "not applicable (rotation filter)"
    # a file with no verdict and surviving rollouts stays unknown
    assert v0_status({**_all_crashed(10000, 15), "stability": {"crashed": 3}}) is None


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



def _results_tree(tmp_path, runs):
    for name, m in runs.items():
        d = tmp_path / "results" / "argon" / "B_S3a_seed1" / name
        d.mkdir(parents=True)
        (d / "metrics.json").write_text(json.dumps(m), encoding="utf-8")


def _make_results(tmp_path, monkeypatch, argv=()):
    sys.path.insert(0, str(ROOT / "scripts"))
    import make_results  # noqa: PLC0415

    monkeypatch.chdir(tmp_path)
    make_results.main(list(argv))
    text = (tmp_path / "RESULTS.md").read_text(encoding="utf-8")
    rows = {line.split("|")[1].strip(): line for line in text.splitlines() if line.startswith("| argon/")}
    return text, rows


def _stab(crashed, min_dist=None, dmins=None):
    st = {"crashed": crashed}
    if min_dist is not None:
        st.update(min_dist_A=min_dist, min_dist_rule="0.75 x data contact distance",
                  min_pair_distance_per_rollout=dmins)
    return st


def test_make_results_all_crashed_full_run_renders_fail(tmp_path, monkeypatch):
    _results_tree(tmp_path, {"eval": _all_crashed(10000, 15)})
    _, rows = _make_results(tmp_path, monkeypatch)
    row = rows["argon/B_S3a_seed1, step 10000"]
    assert row.rstrip().endswith("| **fail** |") and "| 0/15 |" in row


def test_make_results_rescored_row_supersedes_the_old_row(tmp_path, monkeypatch):
    old = _all_crashed(10000, 15)
    new = _metrics(10000, 15, stability=_stab(2, 2.81, [3.05, None, 3.12]), v0_verdict={"all_pass": False})
    _results_tree(tmp_path, {"eval": old, "eval_r109": new,
                             "eval_csvr500": _metrics(10000, 15, tau=500.0, stability=_stab(0, 2.81, [3.2]))})
    text, rows = _make_results(tmp_path, monkeypatch)
    assert "argon/B_S3a_seed1 (eval_r109), step 10000" not in rows
    row = rows["argon/B_S3a_seed1, step 10000"]
    assert "| 13/15 | 2.81 Å; min d 3.05 Å |" in row
    assert "Re-scored under #109" in text
    note = [line for line in text.splitlines() if line.startswith("- argon/B_S3a_seed1, step 10000:")]
    assert note == ["- argon/B_S3a_seed1, step 10000: **fail** -> **fail**; not crashed 0/15 -> 13/15; "
                    "overlap threshold 2.81 Å; min pair distance 3.05 Å"]
    # every rendered row stores its threshold, so the fixed 0.5 Å footnote is gone
    assert "old fixed 0.5 Å" not in text


def test_make_results_rescore_verdict_change_and_footnote(tmp_path, monkeypatch):
    _results_tree(tmp_path, {"eval": _metrics(10000, 15, all_pass=False),
                             "eval_r109": _metrics(10000, 15, stability=_stab(0, 2.81, [3.0])),
                             "eval_step10000": _metrics(10000, 15)})
    text, rows = _make_results(tmp_path, monkeypatch)
    assert rows["argon/B_S3a_seed1, step 10000"].rstrip().endswith("| pass |")
    assert "- argon/B_S3a_seed1, step 10000: **fail** -> pass; overlap threshold 2.81 Å; min pair distance 3.00 Å" \
        in text.splitlines()
    assert "old fixed 0.5 Å" in text  # eval_step10000 has no stored threshold
    # an empty suffix turns the superseding off
    text, rows = _make_results(tmp_path, monkeypatch, ["--rescore_suffix", ""])
    assert "argon/B_S3a_seed1 (eval_r109), step 10000" in rows and "Re-scored under #109" not in text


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


def test_evaluate_all_crashed_full_protocol_stores_fail_and_speed(tmp_path, monkeypatch):
    """15 x 10000 run in which every rollout crashes at step 1 (overlap threshold above the box size)."""
    import numpy as np
    import torch

    from equitraj.trajfile import TrajWriter
    from equitraj.train import main as train_main
    from scripts.evaluate import main as eval_main

    data_dir, run_dir = tmp_path / "data", tmp_path / "run"
    data_dir.mkdir()
    for i in range(3):
        rng = np.random.default_rng(i)
        base = np.array([[0.0, 0.0, 0.0], [0.45, 0.0, 0.0], [0.0, 0.45, 0.0], [0.45, 0.45, 0.45]]) + 0.2
        v = rng.normal(0, 0.3, (4, 3))
        writer = TrajWriter(data_dir / f"traj_{i:03d}.h5", 4, [39.948] * 4, ["Ar"] * 4,
                            dict(complete=True, dt_fs=5.0, save_every=1, periodic=True))
        for t in range(24):
            writer.add((base + v * 0.005 * t).astype(np.float32), v.astype(np.float32), np.zeros((4, 3)), 0.0, 0.1,
                       np.eye(3) * 0.9, t * 0.005)
        writer.close()
    (data_dir / "config.yaml").write_text(yaml.safe_dump({"split": {"train": [0], "val": [1], "test": [2]}}))
    cfg = {"name": "all_crashed", "seed": 0, "data_dir": str(data_dir), "stride_steps": 2, "k": 2,
           "model": {"lmax": 1, "channels": 4, "heads": 2, "n_rbf": 4, "cutoff": 4.0, "n_spatial": 1,
                     "n_fusion": 1, "n_denoiser": 1},
           "train": {"batch_size": 2, "lr": 1.0e-3, "steps": 2, "warmup": 1, "noise_sigma": 0.01,
                     "unroll": [[0, 1]], "backprop": "truncated", "workers": 0, "ckpt_minutes": 10000},
           "eval": {"every": 1000, "val_batches": 1, "rollout_steps": 1, "rollout_starts": 1, "sampling_steps": 1},
           "out_dir": str(run_dir)}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(sys, "argv", ["train", "--config", str(tmp_path / "config.yaml"), "--device", "cpu",
                                      "--no_tensorboard"])
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        train_main()
        out = tmp_path / "eval"
        eval_main(["--run", str(run_dir), "--ckpt", "ckpt.pt", "--device", "cpu", "--steps", "10000",
                   "--starts", "3", "--seeds", "5", "--sampling_steps", "1", "--min_dist_A", "100",
                   "--out", str(out)])
    finally:
        torch.set_default_dtype(prev)
    m = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert m["n_rollouts"] == 15 and m["stability"]["crashed"] == 15
    assert m["v0_checks"] == {"no_crash": False}
    assert m["v0_verdict"] == {"no_crash": False, "all_pass": False}
    assert v0_status(m) is False
    assert m["fast_rollout"] is False and m["speed"]["device"] == "cpu"
