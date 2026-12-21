"""Manifest of evaluations to re-score under the #109 overlap rule (issue #128)."""
import json
import shlex

import pytest
import yaml

from scripts.rescore_r109 import build_manifest, main, reconstruct_args, stored_args


def _metrics(**extra):
    m = {"run": "results/argon/B_S3a_seed3", "checkpoint": "best.pt", "data_dir": None, "split": "test",
         "steps": 10000, "n_rollouts": 15, "seeds_per_start": 5, "head": "flow", "thermostat_tau_fs": 0.0,
         "stability": {"crashed": 0}}
    m.update(extra)
    return m


def _write(root, rel, m):
    d = root / rel
    d.mkdir(parents=True, exist_ok=True)
    (d / "metrics.json").write_text(json.dumps(m), encoding="utf-8")
    return d


@pytest.fixture
def results(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "results" / "argon"
    _write(root, "B_S3a_seed3/eval", _metrics())
    _write(root, "B_S3a_seed3/eval_csvr500", _metrics(thermostat_tau_fs=500.0))
    _write(root, "A_S3a_seed1/eval", _metrics(run="results/argon/A_S3a_seed1", head="regression", n_rollouts=3,
                                               seeds_per_start=1))
    _write(root, "B_S3a_seed1/eval_cpu", _metrics(
        run=".", checkpoint="checkpoints/argon_flow_v0.pt", data_dir="data/argon_eval_50ps", steps=1000,
        n_rollouts=3, seeds_per_start=1,
        command=["python.exe", "scripts/evaluate.py", "--run", ".", "--ckpt", "checkpoints/argon_flow_v0.pt",
                 "--data_dir", "data/argon_eval_50ps", "--steps", "1000", "--seeds", "1", "--starts", "3",
                 "--min_dist_A", "0.5", "--device", "cpu", "--out", "results/argon/B_S3a_seed1/eval_cpu"]))
    # skipped: validation sets, existing re-scores, the CPU smoke test, and non-evaluate.py files
    _write(root, "distill_1step/eval_val", _metrics())
    _write(root, "B_S3a_seed1/evalval_best_step10000", _metrics(split="val"))
    _write(root, "B_S3a_seed3/eval_r109", _metrics())
    _write(root, "B_S3a_seed1/eval_step10000_cpu_1x50", _metrics())
    _write(root, "ground_truth", {"n_traj": 2})
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints" / "argon_flow_v0.pt").write_bytes(b"")
    return root


def _rows(**kw):
    return {row["id"]: row for row in build_manifest("results/argon", **kw)}


def test_manifest_rows_are_sorted_and_skip_non_test_rows(results):
    rows = build_manifest("results/argon")
    assert [r["id"] for r in rows] == ["A_S3a_seed1/eval", "B_S3a_seed1/eval_cpu", "B_S3a_seed3/eval",
                                       "B_S3a_seed3/eval_csvr500"]
    assert build_manifest("results/argon") == rows  # deterministic


def test_reconstructed_command(results):
    row = _rows()["B_S3a_seed3/eval"]
    assert row["source"] == "reconstructed"
    assert row["argv"] == ["--run", "results/argon/B_S3a_seed3", "--ckpt", "best.pt", "--steps", "10000",
                           "--starts", "3", "--seeds", "5", "--sampling_steps", "10",
                           "--out", "results/argon/B_S3a_seed3/eval_r109"]
    assert row["ckpt_file"] == "results/argon/B_S3a_seed3/best.pt" and not row["ckpt_exists"]
    csvr = _rows()["B_S3a_seed3/eval_csvr500"]["argv"]
    assert csvr[csvr.index("--thermostat_tau_fs") + 1] == "500"
    assert csvr[-1] == "results/argon/B_S3a_seed3/eval_csvr500_r109"


def test_regression_head_uses_one_seed_per_start():
    args = reconstruct_args(_metrics(head="regression", n_rollouts=3, seeds_per_start=5))
    assert args[args.index("--seeds") + 1] == "1" and args[args.index("--starts") + 1] == "3"


def test_stored_command_drops_min_dist_and_out(results):
    row = _rows()["B_S3a_seed1/eval_cpu"]
    assert row["source"] == "stored command"
    assert "--min_dist_A" not in row["argv"]
    assert row["argv"].count("--out") == 1 and row["argv"][-1] == "results/argon/B_S3a_seed1/eval_cpu_r109"
    assert row["argv"][:4] == ["--run", ".", "--ckpt", "checkpoints/argon_flow_v0.pt"]
    assert row["ckpt_exists"]
    assert shlex.split(row["command"])[:2] == ["python", "scripts/evaluate.py"]
    assert stored_args(["python", "scripts/demo.py"]) is None


def test_overrides(results, tmp_path):
    ckpt = tmp_path / "restored_seed3.pt"
    ckpt.write_bytes(b"")
    rows = _rows(ckpt_map={"B_S3a_seed3": str(ckpt), "A_S3a_seed1/eval": "missing.pt"},
                 data_dir_override="data/argon", device="cuda")
    seed3 = rows["B_S3a_seed3/eval"]
    assert seed3["argv"][seed3["argv"].index("--ckpt") + 1] == str(ckpt) and seed3["ckpt_exists"]
    assert rows["B_S3a_seed3/eval_csvr500"]["ckpt_exists"]  # the run-name key covers every row of the run
    assert rows["A_S3a_seed1/eval"]["ckpt"] == "missing.pt"
    for row in rows.values():
        assert row["argv"].count("--data_dir") == 1 and row["argv"].count("--device") == 1
        assert row["argv"][row["argv"].index("--device") + 1] == "cuda"
    assert list(_rows(only="seed3")) == ["B_S3a_seed3/eval", "B_S3a_seed3/eval_csvr500"]


def test_skip_existing(results):
    _write(results, "B_S3a_seed1/eval_cpu_r109", _metrics())
    assert "B_S3a_seed1/eval_cpu" not in _rows(skip_existing=True)
    assert "B_S3a_seed1/eval_cpu" in _rows()


def test_missing_checkpoint_refuses_to_run_but_can_be_listed(results, tmp_path, capsys, monkeypatch):
    import scripts.rescore_r109 as rescore

    monkeypatch.setattr(rescore.subprocess, "run", lambda *a, **k: pytest.fail("must not execute"))
    assert main([]) == 2
    assert "B_S3a_seed3/eval" in capsys.readouterr().err
    assert main(["--print"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 4 and all(line.startswith("python scripts/evaluate.py ") for line in lines)
    manifest = tmp_path / "manifest.json"
    assert main(["--emit", str(manifest), "--dry_run"]) == 0
    assert len(json.loads(manifest.read_text())["rows"]) == 4


def test_only_rows_with_checkpoints_are_executed(results, tmp_path, monkeypatch):
    import scripts.rescore_r109 as rescore

    calls = []
    monkeypatch.setattr(rescore.subprocess, "run", lambda cmd, check: calls.append(cmd))
    ckpt_map = tmp_path / "ckpts.yaml"
    ckpt_map.write_text(yaml.safe_dump({"B_S3a_seed3": "checkpoints/argon_flow_v0.pt"}))
    assert main(["--only", "seed3", "--ckpt_map", str(ckpt_map)]) == 0
    assert len(calls) == 2 and all(c[1].endswith("evaluate.py") for c in calls)
