"""Equivariant vs plain vs rotation-augmented plain (issue #125): symmetry probe, augmentation, verdict."""
import json
import sys

import numpy as np
import pytest
import torch
import yaml

from equitraj.augment import (RandomRotationPredictor, augment_batch, equivariance_error, random_orthogonal,
                              rotate_windows)
from equitraj.energy import kinetic, lj_potential
from equitraj.model import make_model
from equitraj.rollout import min_pair_distance
from equitraj.symmetry_study import compare_arms
from equitraj.trajfile import TrajWriter
from scripts.plain_vs_equi import AR_MASS, fcc_argon_window

SMALL = dict(lmax=1, channels=8, heads=2, n_rbf=8, cutoff=4.0, n_spatial=1, n_fusion=1, n_denoiser=1)


def _window(m=2, k=2, jitter=0.2, seed=0):
    pos, vel, box = (t.double() for t in fcc_argon_window(m, k=k, seed=seed))
    g = torch.Generator().manual_seed(seed)
    pos = pos + jitter * torch.randn(pos.shape, generator=g, dtype=torch.float64)
    n = pos.shape[2]
    return pos, vel, box, torch.zeros(n, dtype=torch.long), torch.full((n,), AR_MASS, dtype=torch.float64)


def _model(arch):
    torch.manual_seed(0)
    model = make_model(n_types=1, k=2, stride_fs=50.0, arch=arch, **SMALL).double().eval()
    model.out_dx_std.fill_(0.05)
    model.out_v_std.fill_(0.001)
    return model


def _rotation(reflection):
    gen = torch.Generator().manual_seed(4)
    for _ in range(20):  # first draw with the requested determinant
        rot = random_orthogonal(1, reflections=True, generator=gen)
        if (float(torch.linalg.det(rot[0])) < 0) == reflection:
            return rot
    raise AssertionError("no rotation with the requested determinant")


def test_equivariant_model_has_float_rounding_rotation_error_and_plain_model_does_not():
    pos, vel, box, types, masses = _window()
    for reflection in (False, True):
        rot = _rotation(reflection)
        eq = equivariance_error(_model("equi"), pos, vel, types, box, masses, rot, n_steps=2,
                                generator=torch.Generator().manual_seed(1))
        pl = equivariance_error(_model("plain"), pos, vel, types, box, masses, rot, n_steps=2,
                                generator=torch.Generator().manual_seed(1))
        assert eq["dx_A"] < 1e-10 and eq["v_A_per_fs"] < 1e-12, (reflection, eq)
        assert pl["dx_A"] > 1e-4 and pl["v_A_per_fs"] > 1e-6, (reflection, pl)


def test_rotation_filter_leaves_the_equivariant_model_unchanged():
    pos, vel, box, types, masses = _window()
    torch.manual_seed(0)  # regression head: deterministic, so both calls see the same model output
    model = make_model(n_types=1, k=2, stride_fs=50.0, head="regression", **SMALL).double().eval()
    filt = RandomRotationPredictor(model, generator=torch.Generator().manual_seed(5))
    with torch.no_grad():
        dx, v = model.predict(pos, vel, types, box, masses)
        dx_f, v_f = filt.predict(pos, vel, types, box, masses)
    assert torch.allclose(dx_f, dx, atol=1e-10) and torch.allclose(v_f, v, atol=1e-12)


def test_augmentation_preserves_physics_of_a_rotated_box():
    pos, vel, box, _, masses = _window(m=3, k=2, jitter=0.1)  # 108 atoms, box above twice the LJ cutoff
    for reflection in (False, True):
        rot = _rotation(reflection)
        p, v, bx = rotate_windows(pos, vel, box, rot)
        assert not torch.allclose(bx, box)  # the box really is rotated (no longer diagonal)
        for f in range(pos.shape[1]):
            e0, e1 = lj_potential(pos[:, f], box), lj_potential(p[:, f], bx)
            assert torch.allclose(e1, e0, rtol=1e-10, atol=1e-8)
            assert torch.allclose(min_pair_distance(p[:, f], bx), min_pair_distance(pos[:, f], box), atol=1e-10)
            assert torch.allclose(kinetic(v[:, f], masses), kinetic(vel[:, f], masses), rtol=1e-12)
        # relative vectors along the window (the displacement the model learns) rotate with the frame
        assert torch.allclose(p[:, 1] - p[:, 0], (pos[:, 1] - pos[:, 0]) @ rot[0].T, atol=1e-10)
    p, v, bx = augment_batch(pos.repeat(4, 1, 1, 1), vel.repeat(4, 1, 1, 1), box.repeat(4, 1, 1),
                             generator=torch.Generator().manual_seed(6))
    e = torch.stack([lj_potential(p[b, :1], bx[b]) for b in range(4)])
    assert torch.allclose(e, lj_potential(pos[:, 0], box).expand_as(e), rtol=1e-10, atol=1e-8)


def _metrics(ttf, t_rel_err, s_per_step, n_rollouts=5, t_gt=95.0):
    crashed = sum(s < 10000 for s in ttf)
    return {"steps": 10000, "split": "test", "stability": {"crashed": crashed, "steps_before_crash": list(ttf),
                          "median_steps_before_crash": float(sorted(ttf)[len(ttf) // 2])},
            "T_ground_truth_K": t_gt,
            "temperature": {"T_model_second_half_K": t_gt * (1 + t_rel_err)},
            "rdf": {"l1": 0.1},
            "speed": {"s_per_step_batch": s_per_step * n_rollouts},
            "n_rollouts": n_rollouts,
            "v0_verdict": {"all_pass": crashed == 0}}


def test_compare_arms_success_when_equivariance_clearly_helps():
    equi = [_metrics([10000] * 5, e, 0.02) for e in (0.01, 0.012, 0.009)]
    aug = [_metrics([800, 900, 1000, 1100, 1200], e, 0.01) for e in (0.2, 0.25, 0.3)]
    rep = compare_arms(equi, aug, n_boot=500)
    assert rep["verdict"].startswith("success")
    assert rep["equi_minus_aug_time_to_failure_steps"]["ci_lo"] > 0
    assert rep["equi_minus_aug_abs_T_rel_err"]["ci_hi"] < 0
    assert rep["arms"]["equi"]["stable_seeds"] == 3 and rep["arms"]["plain_aug"]["stable_seeds"] == 0


def test_compare_arms_kill_when_augmented_plain_matches_and_is_faster():
    equi = [_metrics([10000] * 5, 0.02, 0.02) for _ in range(3)]
    aug = [_metrics([10000] * 5, 0.02, 0.01) for _ in range(3)]
    plain = [_metrics([500] * 5, 0.5, 0.01) for _ in range(3)]
    rep = compare_arms(equi, aug, plain, n_boot=500)
    assert rep["aug_faster_per_step"]
    assert rep["verdict"].startswith("kill")
    assert set(rep["arms"]) == {"equi", "plain_aug", "plain"}


def test_compare_arms_inconclusive_when_matching_but_not_faster():
    equi = [_metrics([10000] * 5, 0.02, 0.01) for _ in range(3)]
    aug = [_metrics([10000] * 5, 0.02, 0.02) for _ in range(3)]
    assert compare_arms(equi, aug, n_boot=500)["verdict"] == "inconclusive"


def test_fast_rollout_rejects_the_plain_model():
    from equitraj.fast import FastRollout

    with pytest.raises(ValueError, match="FastRollout supports"):
        FastRollout(_model("plain"))
    FastRollout(_model("equi"))


def _write_traj(path, n_frames, seed):
    # trajectory files are in nm and nm/ps: 4 atoms 0.45 nm apart in a 0.9 nm box, ~0.3 nm/ps thermal speed
    rng = np.random.default_rng(seed)
    base = np.array([[0.0, 0.0, 0.0], [0.45, 0.0, 0.0], [0.0, 0.45, 0.0], [0.45, 0.45, 0.45]]) + 0.2
    v = rng.normal(0, 0.3, (4, 3))
    writer = TrajWriter(path, 4, [AR_MASS] * 4, ["Ar"] * 4, dict(complete=True, dt_fs=5.0, save_every=1, periodic=True))
    for t in range(n_frames):
        pos = base + v * 0.005 * t + rng.normal(0, 0.001, (4, 3))
        writer.add(pos.astype(np.float32), v.astype(np.float32), np.zeros((4, 3)), 0.0, 0.1, np.eye(3) * 0.9,
                   t * 0.005)
    writer.close()


def test_evaluate_plain_model_on_cpu_records_no_fast_rollout_and_rejects_fast(tmp_path, monkeypatch):
    from equitraj.train import main as train_main
    from scripts.evaluate import main as eval_main

    data_dir, run_dir = tmp_path / "data", tmp_path / "run"
    data_dir.mkdir()
    for i in range(3):
        _write_traj(data_dir / f"traj_{i:03d}.h5", 24, i)
    (data_dir / "config.yaml").write_text(yaml.safe_dump({"split": {"train": [0], "val": [1], "test": [2]}}))
    cfg = {"name": "plain_eval_smoke", "seed": 0, "data_dir": str(data_dir), "stride_steps": 2, "k": 2,
           "model": {"arch": "plain", **SMALL},
           "train": {"batch_size": 2, "lr": 1.0e-3, "steps": 2, "warmup": 1, "noise_sigma": 0.01,
                     "unroll": [[0, 1]], "backprop": "truncated", "workers": 0, "ckpt_minutes": 10000},
           "eval": {"every": 1000, "val_batches": 1, "rollout_steps": 1, "rollout_starts": 1, "sampling_steps": 1},
           "out_dir": str(run_dir)}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(sys, "argv", ["train", "--config", str(tmp_path / "config.yaml"), "--device", "cpu",
                                      "--no_tensorboard"])
    base = ["--run", str(run_dir), "--ckpt", "ckpt.pt", "--device", "cpu", "--steps", "3", "--starts", "1",
            "--seeds", "1", "--sampling_steps", "1"]
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        train_main()
        eval_main([*base, "--out", str(tmp_path / "eval")])
        for extra in (["--fast"], ["--precision", "int8"], ["--rotation_filter", "--fast"]):
            with pytest.raises(SystemExit) as exc:
                eval_main([*base, "--out", str(tmp_path / "eval_fast"), *extra])
            assert exc.value.code == 2
    finally:
        torch.set_default_dtype(prev)
    metrics = json.loads((tmp_path / "eval" / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["fast_rollout"] is False
    assert metrics["head"] == "flow"
    assert "speed" in metrics


def _make_metrics(t_err=0.01, crashed=0, min_dist_rule="0.75 x data contact distance", min_dist_A=2.364,
                  steps=10000, n_rollouts=15, s_batch=1.5):
    return {
        "steps": steps,
        "n_rollouts": n_rollouts,
        "split": "test",
        "T_ground_truth_K": 95.0,
        "temperature": {"T_model_second_half_K": 95.0 * (1.0 + t_err)},
        "stability": {
            "crashed": crashed,
            "steps_before_crash": [steps] * (n_rollouts - crashed) + [100] * crashed,
            "median_steps_before_crash": float(steps if crashed < n_rollouts / 2 else 100),
            "min_dist_rule": min_dist_rule,
            "min_dist_A": min_dist_A,
        },
        "speed": {"s_per_step_batch": s_batch},
        "v0_verdict": {"all_pass": crashed == 0 and abs(t_err) < 0.05},
    }


def test_compare_arms_rejects_mixed_overlap_rules_and_bench_overrides_speed(tmp_path):
    from equitraj.symmetry_study import compare_arms, seed_summary
    from scripts.plain_vs_equi import main as pve_main

    eq = [_make_metrics(min_dist_rule=None, min_dist_A=None) for _ in range(3)]
    aug = [_make_metrics() for _ in range(3)]
    with pytest.raises(ValueError, match="min_dist_rule"):
        compare_arms(eq, aug)

    # short-run dict must not count as v0_pass
    short = _make_metrics(steps=1000, n_rollouts=3)
    assert seed_summary(short)["v0_pass"] is False

    # --bench overrides aug_faster and records speed_source
    eq_dir, aug_dir = tmp_path / "eq", tmp_path / "aug"
    eq_dir.mkdir()
    aug_dir.mkdir()
    for i in range(3):
        (eq_dir / f"s{i}.json").write_text(json.dumps(_make_metrics(s_batch=0.1)), encoding="utf-8")
        (aug_dir / f"s{i}.json").write_text(json.dumps(_make_metrics(s_batch=5.0)), encoding="utf-8")
    bench_path = tmp_path / "bench.json"
    bench_path.write_text(json.dumps({
        "device": "cuda",
        "device_name": "FakeGPU",
        "batch": 15,
        "arms": {
            "equi": {"latency": {"wall_s_median": 1.5, "s_per_step_per_rollout": 0.10, "path": "eager"}},
            "plain": {"latency": {"wall_s_median": 0.3, "s_per_step_per_rollout": 0.02, "path": "eager"}},
        },
    }), encoding="utf-8")
    out_path = tmp_path / "cmp.json"
    rep = pve_main([
        "compare",
        "--equi", str(eq_dir / "*.json"),
        "--plain_aug", str(aug_dir / "*.json"),
        "--min_seeds", "3",
        "--bench", str(bench_path),
        "--out", str(out_path),
    ])
    assert rep["aug_faster_per_step"] is True
    assert rep["speed_source"]["kind"] == "bench"
    assert rep["speed_source"]["path"] == "eager"


def test_bench_cpu_records_device_path_and_per_rollout_latency(tmp_path):
    from scripts.plain_vs_equi import main as pve_main

    cfg_dir = tmp_path / "cfgs"
    cfg_dir.mkdir()
    for name, arch, aug in [
        ("B_S3a_seed1.yaml", "equi", False),
        ("B_plain_seed1.yaml", "plain", False),
        ("B_plain_aug_seed1.yaml", "plain", True),
    ]:
        (cfg_dir / name).write_text(yaml.safe_dump({
            "k": 3, "stride_steps": 10,
            "model": {"arch": arch, **SMALL, "cutoff": 2.5},
            "train": {"augment_o3": aug},
        }), encoding="utf-8")
    out_path = tmp_path / "bench_cpu.json"
    rep = pve_main([
        "bench", "--base_dir", str(cfg_dir), "--device", "cpu", "--fcc_m", "1", "--batch", "2",
        "--sampling_steps", "1", "--warmup", "1", "--reps", "1", "--threads", "1", "--out", str(out_path),
    ])
    assert rep["device"] == "cpu" and rep["batch"] == 2
    assert rep["arms"]["equi"]["path"] == "eager"
    assert rep["arms"]["equi"]["latency"]["path"] == "eager"
    assert rep["arms"]["equi"]["latency"]["s_per_step_per_rollout"] > 0
    assert rep["arms"]["plain"]["latency"]["s_per_step_per_rollout"] > 0


def test_train_augment_o3_calls_augment_batch(tmp_path, monkeypatch):
    import equitraj.train as train_mod

    data_dir, run_dir = tmp_path / "data", tmp_path / "run"
    data_dir.mkdir()
    for i in range(3):
        _write_traj(data_dir / f"traj_{i:03d}.h5", 24, i)
    (data_dir / "config.yaml").write_text(yaml.safe_dump({"split": {"train": [0], "val": [1], "test": [2]}}))
    cfg = {
        "name": "plain_aug_smoke", "seed": 0, "data_dir": str(data_dir), "stride_steps": 2, "k": 2,
        "model": {"arch": "plain", **SMALL},
        "train": {
            "batch_size": 2, "lr": 1.0e-3, "steps": 2, "warmup": 1, "noise_sigma": 0.01,
            "augment_o3": True, "augment_reflections": True,
            "unroll": [[0, 1]], "backprop": "truncated", "workers": 0, "ckpt_minutes": 10000,
        },
        "eval": {"every": 1000, "val_batches": 1, "rollout_steps": 1, "rollout_starts": 1, "sampling_steps": 1},
        "out_dir": str(run_dir),
    }
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(cfg))
    calls = {"n": 0}
    orig_aug = train_mod.augment_batch

    def counting_aug(*args, **kwargs):
        calls["n"] += 1
        return orig_aug(*args, **kwargs)

    monkeypatch.setattr(train_mod, "augment_batch", counting_aug)
    monkeypatch.setattr(sys, "argv", ["train", "--config", str(tmp_path / "config.yaml"),
                                      "--device", "cpu", "--no_tensorboard"])
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        train_mod.main()
    finally:
        torch.set_default_dtype(prev)
    assert calls["n"] >= 2
