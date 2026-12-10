"""Equivariant (B_S3a) vs plain vs rotation-augmented plain model: sweep configs and seed statistics (issue #125).

Three arms share data, unroll curriculum, checkpoint selection and evaluation; only the architecture and
the augmentation differ:
    equi       configs/argon/B_S3a_seed*.yaml       (EquiTraj, E(3)-equivariant by construction)
    plain      configs/argon/B_plain_seed*.yaml     (PlainTraj, no symmetry)
    plain_aug  configs/argon/B_plain_aug_seed*.yaml (PlainTraj + random O(3) augmentation, train.augment_o3)

make_sweep_configs() derives the per-setting configs; compare_arms() turns per-seed metrics.json files
(scripts/evaluate.py) into the issue's success / kill verdict with a seed-bootstrap 90% interval.
No numbers here come from training; they need the GPU runs described in the PR.
"""

import copy

import numpy as np

ARMS = {"equi": "B_S3a_seed{seed}", "plain": "B_plain_seed{seed}", "plain_aug": "B_plain_aug_seed{seed}"}

# settings named after the existing argon configs: "base" = data/argon at a 10-step (50 fs) stride as in
# B_S3a_seed*, "n5" = the 5-step stride and longer final unroll of B_S3a_n5, "full" = data/argon_full
SETTINGS = ("base", "n5", "full")


def make_sweep_configs(base_cfgs, settings=("n5", "full")):
    """base_cfgs: {(arm, seed): config dict}. Returns {"<arm>_<setting>_seed<seed>": config dict}."""
    out = {}
    for (arm, seed), cfg in sorted(base_cfgs.items()):
        for setting in settings:
            if setting not in SETTINGS:
                raise ValueError(f"unknown setting {setting!r}; expected one of {SETTINGS}")
            c = copy.deepcopy(cfg)
            if setting == "n5":
                c["stride_steps"] = 5
                c["train"]["unroll"] = [[s, 8 if m == max(mm for _, mm in cfg["train"]["unroll"]) else m]
                                        for s, m in cfg["train"]["unroll"]]
            elif setting == "full":
                c["data_dir"] = "data/argon_full"
            name = f"{arm}_{setting}_seed{seed}"
            c["name"] = name
            c["out_dir"] = f"results/argon/plain_vs_equi/{name}"
            out[name] = c
    return out


def seed_summary(m):
    """Per-seed numbers from one evaluate.py metrics.json dict."""
    st = m["stability"]
    t_gt = m["T_ground_truth_K"]
    t_m = m.get("temperature", {}).get("T_model_second_half_K")
    speed = m.get("speed", {})
    return {
        "stable": st["crashed"] == 0,
        "time_to_failure_steps": float(st.get("median_steps_before_crash", np.median(st["steps_before_crash"]))),
        "T_rel_err": None if t_m is None else (t_m - t_gt) / t_gt,
        "rdf_l1": m.get("rdf", {}).get("l1"),
        "s_per_step": None if not speed.get("s_per_step_batch") else speed["s_per_step_batch"] / m["n_rollouts"],
        "v0_pass": isinstance(m.get("v0_verdict"), dict) and bool(m["v0_verdict"].get("all_pass")),
    }


def _abs_t(rows):
    # a seed whose rollouts all crashed has no temperature; count it as a 100% error
    return np.array([1.0 if r["T_rel_err"] is None else abs(r["T_rel_err"]) for r in rows])


def bootstrap_diff(a, b, stat, n_boot=10000, seed=0, level=0.90):
    """Seed bootstrap of stat(a) - stat(b), resampling the seeds of each arm independently."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    d = np.array([stat(rng.choice(a, len(a))) - stat(rng.choice(b, len(b))) for _ in range(n_boot)])
    lo, hi = np.quantile(d, [(1 - level) / 2, 1 - (1 - level) / 2])
    return {"estimate": float(stat(a) - stat(b)), "ci_lo": float(lo), "ci_hi": float(hi), "level": level}


def compare_arms(equi_metrics, aug_metrics, plain_metrics=None, n_boot=10000, seed=0):
    """Issue #125 verdict for one setting. Each argument is a list of metrics.json dicts, one per seed.

    success: equi has a longer median time to failure AND a smaller |T error|, both with the 90% interval
             of the difference excluding 0.
    kill:    both intervals include 0 and the augmented plain model is faster per step.
    Otherwise inconclusive.
    """
    eq = [seed_summary(m) for m in equi_metrics]
    au = [seed_summary(m) for m in aug_metrics]
    arms = {"equi": eq, "plain_aug": au}
    if plain_metrics:
        arms["plain"] = [seed_summary(m) for m in plain_metrics]
    ttf = bootstrap_diff([r["time_to_failure_steps"] for r in eq], [r["time_to_failure_steps"] for r in au],
                         np.median, n_boot, seed)
    terr = bootstrap_diff(_abs_t(eq), _abs_t(au), np.mean, n_boot, seed + 1)
    eq_speed = [r["s_per_step"] for r in eq if r["s_per_step"] is not None]
    au_speed = [r["s_per_step"] for r in au if r["s_per_step"] is not None]
    aug_faster = bool(eq_speed and au_speed and np.median(au_speed) < np.median(eq_speed))
    if ttf["ci_lo"] > 0 and terr["ci_hi"] < 0:
        verdict = "success: equivariance helps (outside the 90% seed-bootstrap interval)"
    elif ttf["ci_lo"] <= 0 <= ttf["ci_hi"] and terr["ci_lo"] <= 0 <= terr["ci_hi"] and aug_faster:
        verdict = "kill: augmented plain matches within the interval and is faster per step"
    else:
        verdict = "inconclusive"
    per_arm = {}
    for name, rows in arms.items():
        t = [r["T_rel_err"] for r in rows if r["T_rel_err"] is not None]
        per_arm[name] = {
            "n_seeds": len(rows),
            "stable_seeds": int(sum(r["stable"] for r in rows)),
            "v0_pass_seeds": int(sum(r["v0_pass"] for r in rows)),
            "median_time_to_failure_steps": float(np.median([r["time_to_failure_steps"] for r in rows])),
            "T_rel_err_mean": None if not t else float(np.mean(t)),
            "T_rel_err_std": None if not t else float(np.std(t)),
            "rdf_l1_mean": (None if not [r for r in rows if r["rdf_l1"] is not None]
                            else float(np.mean([r["rdf_l1"] for r in rows if r["rdf_l1"] is not None]))),
            "s_per_step_median": (None if not [r for r in rows if r["s_per_step"]]
                                  else float(np.median([r["s_per_step"] for r in rows if r["s_per_step"]]))),
        }
    return {"arms": per_arm,
            "equi_minus_aug_time_to_failure_steps": ttf,
            "equi_minus_aug_abs_T_rel_err": terr,
            "aug_faster_per_step": aug_faster,
            "verdict": verdict}
