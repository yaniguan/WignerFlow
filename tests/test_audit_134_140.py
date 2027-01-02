"""Regression tests for issues #134, #135, #136, #138, #139, #140, and #130 prep fix."""

import inspect
import json
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
import yaml

from equitraj.evaluation import dataset_file_sha256
from equitraj.fast import FastRollout, quantize_invariant_linears_int8
from equitraj.layers import EquivariantLinear, SO2Linear
from equitraj.model import EquiTraj, make_model
from equitraj.prior import RepulsionPrior
from equitraj.rollout import rollout
from equitraj.trajfile import TrajWriter
from equitraj.verlet_cache import BatchedVerletSkinNeighborList, VerletSkinNeighborList
from scripts import evaluate as evaluate_cli
from scripts import make_results, rescore_r109

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ #136: RESULTS.md sync & argon_prod.yaml

def test_committed_results_md_matches_make_results_output(monkeypatch):
    monkeypatch.chdir(ROOT)
    expected, n_rows = make_results.render_results()
    assert n_rows >= 23
    committed = (ROOT / "RESULTS.md").read_text(encoding="utf-8")
    assert committed == expected, "RESULTS.md differs from scripts/make_results.py output; run `python scripts/make_results.py`"
    assert make_results.main(["--check"]) == 0


def test_committed_results_shows_seed2_fail_and_cpu_1x50_and_audit_labels():
    text = (ROOT / "RESULTS.md").read_text(encoding="utf-8")
    rows = {line.split("|")[1].strip(): line for line in text.splitlines() if line.startswith("| argon/")}
    # #136: seed 2 fail + cpu_1x50 present
    assert rows["argon/B_S3a_seed2, step 32000"].rstrip().endswith("| **fail** |")
    assert "argon/B_S3a_seed1 (eval_step10000_cpu_1x50), step 10000" in rows
    # #134: B_S3a_stable_ft marked as step 0 (init snapshot)
    assert "argon/B_S3a_stable_ft, step 0 (init snapshot)" in rows
    # #135: Prior column marks h100_v1 and B_S3a_stable_ft as prior on, trajcast as off + n/a
    assert "| on (cfg) |" in rows["argon/h100_v1, step 2000"]
    assert "| on (cfg) |" in rows["argon/B_S3a_stable_ft, step 0 (init snapshot)"]
    assert "| off |" in rows["argon/trajcast_h100, step 36000"]
    assert rows["argon/trajcast_h100, step 36000"].rstrip().endswith("| n/a (short run) |")
    # #140: A_S3a_direct displays frozen crash reason in both table and rescore list
    assert "| 0/3 (3 frozen) |" in rows["argon/A_S3a_direct, step 6000"]
    assert "not crashed 3/3 -> 0/3 (3 frozen)" in text


def test_argon_prod_data_config_matches_headline_metrics_and_readme():
    prod_cfg = yaml.safe_load((ROOT / "configs/data/argon_prod.yaml").read_text(encoding="utf-8"))
    cited = [
        "results/argon/B_S3a_seed1/eval_step10000_gpu_energy/metrics.json",
        "results/argon/B_S3a_stable_ft/eval/metrics.json",
        "results/argon/distill_10to4_teacher/eval/metrics.json",
        "results/argon/distill_1step/eval/metrics.json",
        "results/argon/distill_2step/eval/metrics.json",
        "results/argon/distill_4step_teacher/eval/metrics.json",
    ]
    for rel in cited:
        m = json.loads((ROOT / rel).read_text(encoding="utf-8"))
        assert m["data_config"] == prod_cfg, rel
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "configs/data/argon_prod.yaml" in readme
    assert "initial snapshot" in readme.lower()
    assert "TrajCast`: `n/a (short run, 3 rollouts)`" in readme


# ------------------------------------------------------------------ #134: step-0 init_from labeling

def test_make_results_marks_step0_finetune_only_when_init_from_set(tmp_path, monkeypatch):
    def _write_run(run_name, step, init_from_cfg=None, init_from_metrics=None):
        run_dir = tmp_path / "results" / "argon" / run_name
        (run_dir / "eval").mkdir(parents=True)
        cfg = {"seed": 1, "model": {"target": "residual"}}
        if init_from_cfg is not None:
            cfg["train"] = {"init_from": init_from_cfg}
        (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
        m = {
            "n_rollouts": 15, "steps": 10000, "thermostat_tau_fs": 0.0, "head": "flow",
            "stride_fs": 50.0, "train_step": step, "T_ground_truth_K": 94.9,
            "stability": {"crashed": 0}, "temperature": {"T_model_second_half_K": 95.0, "rel_err": 0.001},
            "rdf": {"peak_pos_err_A": 0.01, "peak_height_rel_err": 0.01},
            "vacf": {"first_zero_rel_err": 0.01}, "diffusion": {"rel_err": 0.05},
            "v0_verdict": {"all_pass": True},
        }
        if init_from_metrics is not None:
            m["init_from"] = init_from_metrics
        (run_dir / "eval" / "metrics.json").write_text(json.dumps(m), encoding="utf-8")

    _write_run("ft_step0_cfg", 0, init_from_cfg="prev/step018000.pt")
    _write_run("ft_step0_metrics", 0, init_from_metrics="prev/step018000.pt")
    _write_run("ft_step2000", 2000, init_from_cfg="prev/step018000.pt")
    _write_run("scratch_step0", 0)
    monkeypatch.chdir(tmp_path)
    text, _ = make_results.render_results()
    rows = {line.split("|")[1].strip(): line for line in text.splitlines() if line.startswith("| argon/")}
    assert "argon/ft_step0_cfg, step 0 (init snapshot)" in rows
    assert "argon/ft_step0_metrics, step 0 (init snapshot)" in rows
    assert "argon/ft_step2000, step 2000" in rows
    assert "argon/scratch_step0, step 0" in rows


# ------------------------------------------------------------------ #135 & #139: prior stats, --no_prior, data_sha256

def test_repulsion_prior_tracks_activations_without_mutating_state_dict():
    prior = RepulsionPrior(1, strength=0.5, width=0.1, n_iter=2, rmin=3.0).double()
    sd_keys = set(prior.state_dict().keys())
    assert sd_keys == {"rmin"}

    # Separated pair: 0 activations
    pos_sep = torch.tensor([[[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]]], dtype=torch.float64)
    dx = torch.zeros_like(pos_sep)
    vel = torch.zeros_like(pos_sep)
    types = torch.zeros(2, dtype=torch.long)
    masses = torch.full((2,), 39.948, dtype=torch.float64)
    prior(pos_sep, dx, vel, types, None, masses)
    st1 = prior.stats()
    assert st1["enabled"] is True and st1["calls"] == 1 and st1["active_calls"] == 0 and st1["active_pairs"] == 0
    assert st1["active_frac"] == 0.0 and st1["r0_min_A"] == pytest.approx(3.0)

    # Overlapping pair: fires in both iterations
    pos_ov = torch.tensor([[[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]]], dtype=torch.float64)
    prior(pos_ov, dx, vel, types, None, masses)
    st2 = prior.stats()
    assert st2["calls"] == 2 and st2["active_calls"] == 1 and st2["active_pairs"] >= 1
    assert st2["active_systems"] == 1 and st2["active_frac"] == pytest.approx(0.5)

    prior.reset_stats()
    assert prior.stats()["calls"] == 0 and set(prior.state_dict().keys()) == sd_keys


def test_evaluate_records_prior_stats_no_prior_flag_and_data_sha256(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    data_cfg = {"split": {"train": [0], "val": [0], "test": [0]}, "dt_fs": 5.0, "system": "argon"}
    (data_dir / "config.yaml").write_text(yaml.safe_dump(data_cfg), encoding="utf-8")
    rng = np.random.default_rng(7)
    base = np.array([[0.0, 0.0, 0.0], [0.45, 0.0, 0.0], [0.0, 0.45, 0.0], [0.45, 0.45, 0.45]], dtype=np.float32) + 0.2
    with TrajWriter(
        data_dir / "traj_000.h5", 4, [39.948] * 4, ["Ar"] * 4,
        {"complete": True, "dt_fs": 5.0, "save_every": 1, "periodic": True},
    ) as w:
        v = rng.normal(0, 0.3, (4, 3)).astype(np.float32)
        for f in range(18):
            w.add((base + v * 0.005 * f).astype(np.float32), v, np.zeros((4, 3), np.float32),
                  0.0, 0.1, np.eye(3, dtype=np.float32) * 0.9, f * 0.005)

    model_cfg = {
        "head": "regression", "lmax": 1, "channels": 8, "heads": 2, "n_rbf": 4,
        "cutoff": 4.0, "n_spatial": 1, "n_fusion": 1,
        "repulsion_prior": {"enabled": True, "strength": 0.5, "rmin": 4.8, "rmin_scale": 1.0, "n_iter": 1},
    }
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        model = make_model(n_types=1, k=2, stride_fs=10.0, **model_cfg).eval()
        run_dir = tmp_path / "run"
        run_dir.mkdir()
        cfg = {"name": "prior_test", "seed": 1, "data_dir": str(data_dir), "stride_steps": 2, "k": 2,
               "model": model_cfg, "train": {"init_from": "prev/step001000.pt"}}
        (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
        torch.save({"step": 0, "attention_version": "v1", "elements": ["Ar"], "cfg": cfg, "model": model.state_dict()},
                   run_dir / "best.pt")

        out_on = tmp_path / "eval_on"
        evaluate_cli.main([
            "--run", str(run_dir), "--ckpt", "best.pt", "--steps", "3", "--starts", "1", "--seeds", "1",
            "--no_t_min", "--min_dist_A", "0.1", "--device", "cpu", "--out", str(out_on),
        ])
        out_off = tmp_path / "eval_off"
        evaluate_cli.main([
            "--run", str(run_dir), "--ckpt", "best.pt", "--steps", "3", "--starts", "1", "--seeds", "1",
            "--no_t_min", "--min_dist_A", "0.1", "--no_prior", "--device", "cpu", "--out", str(out_off),
        ])
    finally:
        torch.set_default_dtype(prev)

    m_on = json.loads((out_on / "metrics.json").read_text(encoding="utf-8"))
    m_off = json.loads((out_off / "metrics.json").read_text(encoding="utf-8"))
    assert m_on["init_from"] == "prev/step001000.pt"
    assert m_on["repulsion_prior"]["enabled"] is True
    assert m_on["repulsion_prior"]["calls"] == 3 and m_on["repulsion_prior"]["active_calls"] >= 1
    assert m_off["repulsion_prior"] == {"enabled": False, "disabled_by_cli": True}
    # #139: data_sha256 records config.yaml and split traj_000.h5
    expected_hashes = dataset_file_sha256(str(data_dir), split="test", data_cfg=data_cfg)
    assert set(expected_hashes) == {"config.yaml", "traj_000.h5"}
    assert m_on["data_sha256"] == expected_hashes
    # Modifying config.yaml changes hash
    (data_dir / "config.yaml").write_text(yaml.safe_dump({**data_cfg, "seed0": 99}), encoding="utf-8")
    assert dataset_file_sha256(str(data_dir), split="test", data_cfg=data_cfg)["config.yaml"] != expected_hashes["config.yaml"]

    assert make_results.prior_cell(m_on).startswith("on (")
    assert make_results.prior_cell(m_off) == "off (cli)"


def test_h100_v1_multiseed_and_matched_trajcast_configs_instantiate():
    h1 = yaml.safe_load((ROOT / "configs/argon/h100_v1.yaml").read_text(encoding="utf-8"))
    for seed in (2, 3):
        c = yaml.safe_load((ROOT / f"configs/argon/h100_v1_seed{seed}.yaml").read_text(encoding="utf-8"))
        assert c["seed"] == seed
        assert c["model"] == h1["model"]
        assert c["train"] == h1["train"]
    tc = yaml.safe_load((ROOT / "configs/argon/trajcast_h100_matched.yaml").read_text(encoding="utf-8"))
    assert tc["model"]["arch"] == "trajcast"
    assert tc["model"]["repulsion_prior"] == h1["model"]["repulsion_prior"]
    assert tc["train"]["noise_schedule"] == h1["train"]["noise_schedule"]
    assert tc["train"]["unroll"] == h1["train"]["unroll"]
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        m = make_model(n_types=1, k=tc["k"], stride_fs=50.0, **tc["model"])
        assert m.prior is not None
    finally:
        torch.set_default_dtype(prev)


# ------------------------------------------------------------------ #139 & #140: dataset mismatch & crash reasons

def test_dataset_mismatch_flags_committed_cpu_reduced_r109_rows():
    for arm in ("v0", "v1"):
        old = json.loads((ROOT / f"results/argon/cpu_reduced/{arm}/metrics.json").read_text(encoding="utf-8"))
        new = json.loads((ROOT / f"results/argon/cpu_reduced/{arm}_r109/metrics.json").read_text(encoding="utf-8"))
        reason = rescore_r109.dataset_mismatch(old, new)
        assert reason is not None and "data/argon -> data/argon_cpu_reduced" in reason
        note = make_results.rescore_note(f"argon/cpu_reduced ({arm})", old, new)
        assert "not like-for-like" in note

    # Like-for-like production row has no mismatch
    h_old = json.loads((ROOT / "results/argon/h100_v1/eval/metrics.json").read_text(encoding="utf-8"))
    h_new = json.loads((ROOT / "results/argon/h100_v1/eval_r109/metrics.json").read_text(encoding="utf-8"))
    assert rescore_r109.dataset_mismatch(h_old, h_new) is None


def test_not_crashed_cell_and_rescore_note_show_crash_reasons():
    old = {"n_rollouts": 3, "steps": 10000, "stability": {"crashed": 0}, "v0_verdict": "not applicable (short run)"}
    new = {
        "n_rollouts": 3, "steps": 10000,
        "stability": {
            "crashed": 3,
            "crash_reasons": {"nan": 0, "overlap": 0, "temperature": 0, "frozen": 3, "bond": 0},
            "min_dist_A": 2.353,
            "min_pair_distance_per_rollout": [3.13, 3.06, 3.15],
        },
        "v0_verdict": "not applicable (short run)",
    }
    assert make_results.not_crashed_cell(new) == "0/3 (3 frozen)"
    note = make_results.rescore_note("argon/A_S3a_direct, step 6000", old, new)
    assert "not crashed 3/3 -> 0/3 (3 frozen)" in note


# ------------------------------------------------------------------ #138: SO2Linear parity, rollout syncs, sharding & partial table

@pytest.mark.parametrize("lmax", [0, 1, 2, 3])
@pytest.mark.parametrize("parity", [True, False])
def test_so2_linear_matches_reference_and_uses_no_list_indexing(lmax, parity):
    torch.manual_seed(0)
    c_in, c_out = 12, 8
    layer = SO2Linear(lmax, c_in, c_out, parity=parity).double()
    # Non-persistent permutation buffers do not pollute state_dict
    assert "_perm_in" not in layer.state_dict() and "_perm_out" not in layer.state_dict()
    src = inspect.getsource(SO2Linear.forward)
    assert "self.idx_plus" not in src and "self.idx_minus" not in src

    s = (lmax + 1) ** 2
    for e in (0, 1, 17):
        x = torch.randn(e, s, c_in, dtype=torch.float64)
        actual = layer(x)
        # Reference implementation using explicit index lists
        ref = x.new_zeros(e, s, c_out)
        ref[:, layer.idx_m0, :] = layer.lin_m0(
            x[:, layer.idx_m0, :].reshape(e, len(layer.idx_m0) * c_in)
        ).view(e, len(layer.idx_m0), c_out)
        for k in range(lmax):
            n_l = len(layer.idx_plus[k])
            xp = x[:, layer.idx_plus[k], :].reshape(e, n_l * c_in)
            xm = x[:, layer.idx_minus[k], :].reshape(e, n_l * c_in)
            if parity:
                yp = layer.w1[k](xp)
                ym = layer.w1[k](xm)
            else:
                yp = layer.w1[k](xp) - layer.w2[k](xm)
                ym = layer.w1[k](xm) + layer.w2[k](xp)
            ref[:, layer.idx_plus[k], :] = yp.view(e, n_l, c_out)
            ref[:, layer.idx_minus[k], :] = ym.view(e, n_l, c_out)
        torch.testing.assert_close(actual, ref, atol=1e-12, rtol=1e-12)


def test_so2_linear_int8_and_equivariant_linear_parity():
    torch.manual_seed(1)
    m = EquiTraj(1, lmax=2, channels=16, heads=2, n_rbf=8, cutoff=4.0, k=2,
                 n_spatial=1, n_fusion=1, n_denoiser=1).float().eval()
    quantize_invariant_linears_int8(m)
    x = torch.randn(2, 2, 6, 3, dtype=torch.float32)
    v = torch.randn_like(x) * 0.01
    t = torch.zeros(6, dtype=torch.long)
    mass = torch.ones(6, dtype=torch.float32)
    dx, vn = m.predict(x, v, t, None, mass, n_steps=1)
    assert torch.isfinite(dx).all() and torch.isfinite(vn).all()

    lin = EquivariantLinear(2, 8, 6).double()
    inp = torch.randn(5, 9, 8, dtype=torch.float64)
    out = lin(inp)
    parts = [inp[:, l * l:(l + 1) ** 2, :] @ lin.weights[l] for l in range(3)]
    ref = torch.cat(parts, dim=1)
    ref[:, 0, :] = ref[:, 0, :] + lin.bias
    torch.testing.assert_close(out, ref, atol=1e-12, rtol=1e-12)


def test_trusted_slide_rollout_matches_eager_across_steps_and_early_crash():
    torch.manual_seed(5)
    m = EquiTraj(1, lmax=1, channels=8, heads=2, n_rbf=4, cutoff=4.0, k=3,
                 n_spatial=1, n_fusion=1, n_denoiser=1, head="flow").float().eval()
    m.out_dx_std.fill_(1e-3)
    m.out_v_std.fill_(1e-5)
    x = torch.randn(3, 3, 6, 3, dtype=torch.float32) * 2.0
    v = torch.randn_like(x) * 0.005
    box = (torch.eye(3, dtype=torch.float32) * 12.0)[None].repeat(3, 1, 1)
    t = torch.zeros(6, dtype=torch.long)
    mass = torch.full((6,), 39.948, dtype=torch.float32)

    fast = FastRollout(m, sampling_steps=2, neighbor="verlet", precompute_sh_cg=True, sliding_spatial_cache=True)
    gen_ref = torch.Generator().manual_seed(11)
    gen_fast = torch.Generator().manual_seed(11)
    ref = rollout(m, x, v, t, box, mass, n_steps=4, sampling_steps=2, check_every=2, min_dist=0.1, generator=gen_ref)
    out = rollout(m, x, v, t, box, mass, n_steps=4, sampling_steps=2, check_every=2, min_dist=0.1,
                  predictor=fast, generator=gen_fast)
    torch.testing.assert_close(out["positions"], ref["positions"], atol=5e-5, rtol=5e-5)
    torch.testing.assert_close(out["velocities"], ref["velocities"], atol=5e-5, rtol=5e-5)
    assert out["crash_step"].tolist() == ref["crash_step"].tolist()

    # Early crash truncates saved frames to steps actually executed
    crashed = rollout(m, x, v, t, box, mass, n_steps=6, sampling_steps=1, check_every=2, min_dist=100.0, predictor=fast)
    assert crashed["steps_done"] == 2 and crashed["positions"].shape[0] == 2


def test_verlet_box_version_guard_catches_inplace_box_mutation():
    torch.manual_seed(0)
    pos = torch.tensor([[0.1, 0.0, 0.0], [9.9, 0.0, 0.0]], dtype=torch.float32)
    box = torch.eye(3, dtype=torch.float32) * 10.0
    nl = VerletSkinNeighborList(1.5, r_skin=0.5)
    s1, _, _ = nl(pos, box)
    assert s1.numel() == 2  # minimum-image distance is 0.2 < 1.5
    box.mul_(2.0)  # in-place mutation -> box becomes 20 A, distance becomes 9.8 > 1.5
    s2, _, _ = nl(pos, box)
    assert s2.numel() == 0

    bnl = BatchedVerletSkinNeighborList(1.5, r_skin=0.5)
    bpos = pos[None].repeat(2, 1, 1)
    bbox = (torch.eye(3, dtype=torch.float32) * 10.0)[None].repeat(2, 1, 1)
    bs1, _, _ = bnl(bpos, bbox)
    assert bs1.numel() == 4
    bbox.mul_(2.0)
    bs2, _, _ = bnl(bpos, bbox)
    assert bs2.numel() == 0


def test_rescore_r109_sharding_workers_gpus_and_partial_status_table(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "results" / "argon"
    (tmp_path / "checkpoints").mkdir()
    (tmp_path / "checkpoints" / "m.pt").write_bytes(b"")

    for name, n_roll, steps in [("r_big1", 15, 10000), ("r_big2", 15, 10000), ("r_med", 3, 10000), ("r_small", 3, 1000)]:
        d = root / name / "eval"
        d.mkdir(parents=True)
        m = {
            "run": ".", "checkpoint": "checkpoints/m.pt", "split": "test",
            "steps": steps, "n_rollouts": n_roll, "seeds_per_start": 1, "head": "flow",
            "stride_fs": 50.0, "train_step": 1000, "T_ground_truth_K": 94.9,
            "thermostat_tau_fs": 0.0, "stability": {"crashed": 0},
            "v0_verdict": {"all_pass": True},
        }
        (d / "metrics.json").write_text(json.dumps(m), encoding="utf-8")

    # Sharding splits disjointly and balances workload
    s0 = rescore_r109.build_manifest("results/argon", shard="0/2")
    s1 = rescore_r109.build_manifest("results/argon", shard="1/2")
    assert {r["id"] for r in s0}.isdisjoint({r["id"] for r in s1})
    assert {r["id"] for r in s0} | {r["id"] for r in s1} == {"r_big1/eval", "r_big2/eval", "r_med/eval", "r_small/eval"}
    w0 = sum(r["n_rollouts"] * r["steps"] for r in s0)
    w1 = sum(r["n_rollouts"] * r["steps"] for r in s1)
    assert max(w0, w1) - min(w0, w1) <= 30000

    # Concurrent multi-GPU runner + incremental partial table + --update_results
    seen_envs = []

    def fake_run(cmd, check, env=None):
        seen_envs.append((cmd[-1], None if env is None else env.get("CUDA_VISIBLE_DEVICES")))
        out_dir = Path(cmd[cmd.index("--out") + 1])
        out_dir.mkdir(parents=True, exist_ok=True)
        base_m = json.loads((out_dir.parent / "eval" / "metrics.json").read_text(encoding="utf-8"))
        base_m["stability"] = {
            "crashed": 0, "min_dist_A": 2.353, "min_dist_rule": "0.75 x data contact distance",
            "min_pair_distance_per_rollout": [2.95],
        }
        (out_dir / "metrics.json").write_text(json.dumps(base_m), encoding="utf-8")

    monkeypatch.setattr(rescore_r109.subprocess, "run", fake_run)
    status_md = tmp_path / "status.md"
    rc = rescore_r109.main([
        "--gpus", "0,1", "--workers", "2", "--compile",
        "--status_table", str(status_md), "--update_results",
    ])
    assert rc == 0
    assert len(seen_envs) == 4
    assert {gpu for _, gpu in seen_envs} <= {"0", "1"}
    status_text = status_md.read_text(encoding="utf-8")
    assert "(4/4 rows complete)" in status_text and "2.353" in status_text
    assert (tmp_path / "RESULTS.md").is_file()


# ------------------------------------------------------------------ #130: plain_vs_equi bench --fast fix

def test_plain_vs_equi_bench_fast_works_on_cpu(tmp_path):
    from scripts.plain_vs_equi import main as pve_main

    cfg_dir = tmp_path / "cfgs"
    cfg_dir.mkdir()
    small = dict(lmax=1, channels=8, heads=2, n_rbf=8, cutoff=2.5, n_spatial=1, n_fusion=1, n_denoiser=1)
    for name, arch, aug in [
        ("B_S3a_seed1.yaml", "equi", False),
        ("B_plain_seed1.yaml", "plain", False),
        ("B_plain_aug_seed1.yaml", "plain", True),
    ]:
        (cfg_dir / name).write_text(yaml.safe_dump({
            "k": 3, "stride_steps": 10,
            "model": {"arch": arch, **small},
            "train": {"augment_o3": aug},
        }), encoding="utf-8")
    out_path = tmp_path / "bench_fast.json"
    rep = pve_main([
        "bench", "--base_dir", str(cfg_dir), "--device", "cpu", "--fcc_m", "1", "--batch", "2",
        "--sampling_steps", "1", "--warmup", "1", "--reps", "1", "--threads", "1", "--fast",
        "--out", str(out_path),
    ])
    assert "latency_fast" in rep["arms"]["equi"]
    assert rep["arms"]["equi"]["latency_fast"]["path"] == "fast"
    assert rep["arms"]["equi"]["latency_fast"]["s_per_step_per_rollout"] > 0
