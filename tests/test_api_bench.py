"""CPU API and its bench report (issue #107): the bench records which network it measured."""
import json
import sys
from pathlib import Path

import pytest
import torch

from equitraj.api import DEFAULT_SAMPLING_STEPS, ArgonPredictor, FrameSplitPredictor, InputError
from equitraj.model import EquiTraj

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import bench_api  # noqa: E402


@pytest.fixture(autouse=True)
def float32_default():
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    yield
    torch.set_default_dtype(previous)


def _tiny_cfg():
    return {"lmax": 1, "channels": 8, "heads": 2, "n_rbf": 4, "cutoff": 6.0, "n_spatial": 1, "n_fusion": 1,
            "n_denoiser": 1, "head": "flow", "target": "residual"}


@pytest.fixture(scope="module")
def tiny_release(tmp_path_factory):
    """A release-format checkpoint with a tiny v0 network on a 108-atom FCC argon box (seconds on CPU)."""
    torch.manual_seed(0)
    model = EquiTraj(n_types=1, k=3, stride_fs=50.0, attention_version="v0", **_tiny_cfg())
    model.v_std.fill_(0.003)
    model.dx_std.fill_(0.15)
    model.out_dx_std.fill_(0.01)
    model.out_v_std.fill_(0.0003)
    pos, vel, box = bench_api.fcc_argon(3, 39.948)
    n = pos.shape[1]
    ck = {"format": "wignerflow-v0", "attention_version": "v0", "name": "tiny", "train_step": 0,
          "model": model.state_dict(), "model_cfg": _tiny_cfg(), "k": 3, "stride_fs": 50.0, "stride_steps": 10,
          "elements": ["Ar"], "types": torch.zeros(n, dtype=torch.long), "masses": torch.full((n,), 39.948),
          "periodic": True,
          "demo": {"pos": torch.as_tensor(pos, dtype=torch.float32), "vel": torch.as_tensor(vel, dtype=torch.float32),
                   "box": torch.diag(torch.tensor(box, dtype=torch.float32))},
          "reference": {"T_K": 95.0, "rdf_r": [0.05 * (i + 1) for i in range(160)], "rdf_g": [1.0] * 160}}
    path = tmp_path_factory.mktemp("ckpt") / "tiny_flow_v0.pt"
    torch.save(ck, path)
    return path


def test_bench_report_records_attention_version_and_sha(tiny_release, tmp_path):
    out = tmp_path / "bench.json"
    rep = bench_api.main(["--ckpt", str(tiny_release), "--skip-rollouts", "--reps", "1", "--sampling-steps", "1",
                          "--one-step-seeds", "1", "--out", str(out)])
    saved = json.loads(out.read_text())
    assert saved["attention_version"] == rep["attention_version"] == "v0"
    assert len(saved["checkpoint_sha256"]) == 64
    assert "N=256,S=1" in saved["latency_ms"] and saved["rollouts"] == {}
    assert saved["one_step"]["S=1_vs_S=10_rel_rms"]["dx"] >= 0.0


def test_committed_bench_measured_v0_attention():
    rep = json.loads((ROOT / "results/cpu_api/bench.json").read_text())
    assert rep["attention_version"] == "v0"
    sha = (ROOT / "checkpoints/argon_flow_v0.pt.sha256").read_text().split()[0]
    assert rep["checkpoint_sha256"] == sha


def test_api_default_sampling_steps_is_within_5_percent_in_the_committed_bench():
    rep = json.loads((ROOT / "results/cpu_api/bench.json").read_text())
    runs = rep["rollouts"][f"S={DEFAULT_SAMPLING_STEPS}"]["runs"]
    assert len(runs) >= 3 and all(r["crash_step"] == -1 for r in runs)
    assert all(abs(r["T_second_half_K"] / r["T_ref_K"] - 1) < 0.05 for r in runs)


def test_predictor_reports_sampling_steps_and_attention(tiny_release):
    p = ArgonPredictor(tiny_release, threads=1)
    d = p.ck["demo"]
    res = p.predict(d["pos"], d["vel"], d["box"], seed=1)
    assert res["model"]["attention_version"] == "v0"
    assert res["model"]["sampling_steps"] == p.sampling_steps
    assert len(res["positions"]) == 1
    with pytest.raises(InputError, match="argon only"):
        p.predict(d["pos"], d["vel"], d["box"], species="Ne")


def test_frame_split_matches_equitraj_predict():
    torch.manual_seed(0)
    model = EquiTraj(n_types=1, k=3, stride_fs=50.0, attention_version="v0", **_tiny_cfg())
    n = 32
    pos = torch.rand(1, 3, n, 3) * 13.0
    vel = torch.randn(1, 3, n, 3) * 0.003
    types, masses, box = torch.zeros(n, dtype=torch.long), torch.full((n,), 39.948), torch.eye(3)[None] * 13.0
    noise = model.com_free_noise(1, types, masses, like=vel[0], generator=torch.Generator().manual_seed(1))
    a = model.predict(pos, vel, types, box, masses, n_steps=3, noise=noise)
    b = FrameSplitPredictor(model).predict(pos, vel, types, box, masses, n_steps=3, noise=noise)
    for x, y in zip(a, b):
        torch.testing.assert_close(x, y, rtol=1e-5, atol=1e-6)
