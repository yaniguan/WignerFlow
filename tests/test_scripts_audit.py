"""Regression tests for script, notebook, and packaging audit fixes."""

from __future__ import annotations

import json
from pathlib import Path, PureWindowsPath
import sys

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))


def test_demo_load_release_keeps_float32_under_float64_default():
    pytest.importorskip("e3nn")
    pytest.importorskip("matplotlib")
    import demo  # noqa: PLC0415

    ckpt = ROOT / "checkpoints" / "argon_flow_v0.pt"
    if not ckpt.exists():
        pytest.skip("release checkpoint not present")

    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        model, ck = demo.load_release(str(ckpt), torch.device("cpu"))
        assert next(model.parameters()).dtype == torch.float32
        assert ck["masses"].device.type == "cpu"
    finally:
        torch.set_default_dtype(prev)

    assert demo.first_zero(np.array([0.0, 10.0, 20.0]), np.array([-0.2, -0.1, 0.0])) is None
    assert demo.first_zero(np.array([0.0, 10.0, 20.0]), np.array([1.0, 0.5, -0.5])) == pytest.approx(15.0)


def test_summarize_seeds_and_make_results_path_parts(tmp_path, monkeypatch):
    import make_results  # noqa: PLC0415
    import summarize_seeds  # noqa: PLC0415

    seed_dir = tmp_path / "results" / "argon" / "B_S3a_seed1" / "eval"
    seed_dir.mkdir(parents=True)
    m = {
        "n_rollouts": 5,
        "stability": {"crashed": 0},
        "v0_verdict": {"all_pass": True},
        "temperature": {"rel_err": 0.02, "T_model_second_half_K": 93.0},
        "T_ground_truth_K": 95.0,
        "rdf": {"peak_pos_err_A": 0.02, "peak_height_rel_err": 0.03},
        "vacf": {"first_zero_rel_err": 0.01},
        "diffusion": {"rel_err": 0.05},
        "head": "flow",
        "stride_fs": 50.0,
        "steps": 100,
        "train_step": 1000,
    }
    (seed_dir / "metrics.json").write_text(json.dumps(m), encoding="utf-8")
    out_prefix = tmp_path / "summary" / "seeds_out"
    assert PureWindowsPath(r"results\argon\B_S3a_seed1\eval\metrics.json").parts[-3] == "B_S3a_seed1"
    glob_pat = str(tmp_path / "results" / "argon" / "B_S3a_seed*" / "eval" / "metrics.json")
    summarize_seeds.main(["--glob", glob_pat, "--out", str(out_prefix)])
    data = json.loads(Path(str(out_prefix) + ".json").read_text(encoding="utf-8"))
    assert data["runs"] == ["B_S3a_seed1"]

    monkeypatch.chdir(tmp_path)
    gt_dir = tmp_path / "results" / "argon" / "ground_truth"
    gt_dir.mkdir(parents=True)
    (gt_dir / "metrics.json").write_text(
        json.dumps({
            "n_traj": 2,
            "T_mean_K": 95.0,
            "energy_drift_kJmol_per_ns_per_dof": {"mean": 1e-4, "max_abs": 2e-4},
            "rdf": {"Ar-Ar": {"first_peak_A": 3.70, "first_peak_height": 2.95}},
            "diffusion": {"D_cm2_per_s": 2.4e-5},
            "per_traj": [{"ns_per_day_with_io": 500.0, "platform": "CPU"}],
        }),
        encoding="utf-8",
    )
    # Include a crashed validation log entry where val_T_end is null
    log_path = tmp_path / "results" / "argon" / "B_S3a_seed1" / "log.jsonl"
    log_path.write_text(
        json.dumps({"step": 200, "val_T_end": 94.0, "val_rdf_l1": 0.12}) + "\n"
        + json.dumps({"step": 400, "val_T_end": None, "val_rdf_l1": None}) + "\n",
        encoding="utf-8",
    )
    make_results.main()
    assert (tmp_path / "RESULTS.md").exists()
    res_text = (tmp_path / "RESULTS.md").read_text(encoding="utf-8")
    assert "argon/B_S3a_seed1" in res_text
    assert "not measured" in res_text

    # Add a second evaluated run WITH an energy block and verify formatted energy drift + U/K offsets appear
    eval_e_dir = tmp_path / "results" / "argon" / "B_S3a_seed1" / "eval_cpu_energy"
    eval_e_dir.mkdir(parents=True)
    m_with_energy = {
        **m,
        "speed": {"device": "cpu"},
        "energy": {
            "H_drift_kJ_mol_ns_dof_mean": -0.042,
            "U_model_minus_gt_per_atom": 0.015,
            "K_model_minus_gt_per_atom": -0.008,
        },
    }
    (eval_e_dir / "metrics.json").write_text(json.dumps(m_with_energy), encoding="utf-8")
    make_results.main()
    res_text2 = (tmp_path / "RESULTS.md").read_text(encoding="utf-8")
    assert "-0.042 (gt 0.0001)" in res_text2
    assert "+0.015" in res_text2
    assert "-0.008" in res_text2
    assert "(CPU)" in res_text2


def test_colab_notebooks_are_valid_json_and_compile():
    for nb_path in sorted((ROOT / "colab").glob("*.ipynb")):
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        for idx, cell in enumerate(nb.get("cells", [])):
            if cell.get("cell_type") == "code":
                src = "".join(cell.get("source", []))
                compile(src, f"{nb_path.name}#cell{idx}", "exec")
