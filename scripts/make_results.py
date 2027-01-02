"""Rebuild RESULTS.md from results/*/ground_truth/metrics.json and results/*/*/eval*/metrics.json.

    python scripts/make_results.py
    python scripts/make_results.py --check   # exit 1 with unified diff if RESULTS.md is stale

When <dir>_r109/metrics.json (written by scripts/rescore_r109.py) exists next to <dir>/metrics.json, the
re-scored metrics replace the old row under the old row label, and a list under the table shows each
verdict change.
"""

import argparse
import difflib
import glob
import json
import os
import sys
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import yaml

from equitraj.verdict import v0_status


def _read_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _read_yaml(path):
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def fmt(x, spec=".3g"):
    if x is None:
        return "–"
    if isinstance(x, bool):
        return "pass" if x else "**fail**"
    return format(x, spec)


def ground_truth_rows():
    rows = []
    for path in sorted(glob.glob("results/*/ground_truth/metrics.json")):
        system = Path(path).parts[1]
        m = _read_json(path)
        pt = m["per_traj"]
        first_pair = next(iter(m["rdf"]))
        rdf = m["rdf"][first_pair]
        d = m.get("diffusion", {}).get("D_cm2_per_s")
        rows.append(f"| {system} | {m['n_traj']} | {m['T_mean_K']:.1f} | {fmt(m['energy_drift_kJmol_per_ns_per_dof']['mean'])} "
                    f"(max {fmt(m['energy_drift_kJmol_per_ns_per_dof']['max_abs'])}) | {first_pair}: {rdf['first_peak_A']:.2f} Å, "
                    f"{rdf['first_peak_height']:.2f} | {fmt(d)} | {pt[0]['ns_per_day_with_io']:.0f} ({pt[0]['platform']}) |")
    return rows


def _gt_energy_drifts():
    drifts = {}
    for path in sorted(glob.glob("results/*/ground_truth/metrics.json")):
        system = Path(path).parts[1]
        m = _read_json(path)
        ed = m.get("energy_drift_kJmol_per_ns_per_dof", {})
        if "mean" in ed:
            drifts[system] = float(ed["mean"])
    return drifts


# data directory that results/<system>/ground_truth/metrics.json (the NVE drift column) was computed from
GT_DRIFT_DATA_DIR = {"argon": "data/argon", "ala2": "data/ala2", "aspirin": "data/aspirin"}
_OPENMM_PLATFORMS = {"cpu", "cuda", "opencl", "reference", "hip", "metal"}


def ground_truth_label(m, system):
    """'<data dir> (<generator>)' for the ground-truth set an evaluation was scored against.

    The generator comes from data_config.platform when the metrics file stores it ("numpy" is the
    pure-NumPy fallback, OpenMM platform names mean OpenMM); older files without data_config were
    all scored against the OpenMM reference sets.
    """
    data_dir = m.get("data_dir") or GT_DRIFT_DATA_DIR.get(system, "?")
    platform = str((m.get("data_config") or {}).get("platform", "")).lower()
    if platform == "numpy":
        gen = "NumPy"
    elif platform in _OPENMM_PLATFORMS or not platform:
        gen = "OpenMM"
    else:
        gen = platform
    return f"{data_dir} ({gen})"


def gt_drift_suffix(m, system, gt_drifts):
    """' (gt X)' when the NVE drift comes from the same data set as the row, else names the other set."""
    gt_d = gt_drifts.get(system)
    if gt_d is None:
        return ""
    gt_dir = GT_DRIFT_DATA_DIR.get(system)
    if m.get("data_dir") in (None, gt_dir):
        return f" (gt {fmt(gt_d)})"
    return f" (gt {fmt(gt_d)} from {gt_dir}, not this set)"


def format_crash_reasons(st):
    """Compact summary of nonzero crash reasons, e.g. '3 frozen' or '2 overlap, 1 frozen' (issue #140)."""
    reasons = st.get("crash_reasons")
    if not isinstance(reasons, dict):
        return ""
    return ", ".join(f"{int(v)} {k}" for k, v in reasons.items() if v)


def not_crashed_cell(m):
    """'<ok>/<total>' plus crash reasons in parentheses when crashed > 0 and reasons are recorded."""
    st = m["stability"]
    crashed = int(st.get("crashed", 0))
    n_roll = int(m["n_rollouts"])
    base = f"{n_roll - crashed}/{n_roll}"
    if crashed > 0:
        r_str = format_crash_reasons(st)
        if r_str:
            return f"{base} ({r_str})"
    return base


def prior_cell(m, cfg=None):
    """Inference-time repulsion prior status for a row (issue #135)."""
    rp = m.get("repulsion_prior")
    if isinstance(rp, dict):
        if rp.get("enabled"):
            calls = int(rp.get("calls", 0) or 0)
            if calls > 0:
                active = int(rp.get("active_calls", 0) or 0)
                pct = 100.0 * active / calls
                return f"on ({active}/{calls}, {pct:.1f}%)"
            return "on"
        return "off (cli)" if rp.get("disabled_by_cli") else "off"
    cfg_rp = (cfg or {}).get("model", {}).get("repulsion_prior")
    if isinstance(cfg_rp, dict) and cfg_rp.get("enabled", True):
        return "on (cfg)"
    return "off"


def overlap_cell(st):
    """Overlap crash threshold used by the row and the closest pair seen over all rollouts (issue #109)."""
    thr = st.get("min_dist_A")
    if thr is None:
        return "0.5 Å (fixed); min d not stored"
    dmins = [d for d in st.get("min_pair_distance_per_rollout") or [] if d is not None]
    return f"{thr:.2f} Å; min d {fmt(min(dmins), '.2f') + ' Å' if dmins else '–'}"


def v0_cell(m):
    status = v0_status(m)
    if isinstance(status, str):
        cell = status.replace("not applicable", "n/a")
        ef = m.get("energy_filter")
        if "energy filter" in cell and isinstance(ef, dict) and ef.get("fallback_frac") is not None:
            fb_pct = 100.0 * float(ef["fallback_frac"])
            if cell.endswith(")"):
                cell = f"{cell[:-1]}; fallback {fb_pct:.1f}%)"
            else:
                cell = f"{cell} (fallback {fb_pct:.1f}%)"
        return cell
    return fmt(status)


def _min_pair_distance(st):
    dmins = [d for d in st.get("min_pair_distance_per_rollout") or [] if d is not None]
    return min(dmins) if dmins else None


def rescore_note(name, old, new):
    """One line of the "Re-scored under #109" list: verdict change, Not-crashed change, closest pair."""
    note = f"- {name}: {v0_cell(old)} -> {v0_cell(new)}"
    n_old, n_new = old.get("n_rollouts", 0), new.get("n_rollouts", 0)
    ok_old = n_old - old["stability"].get("crashed", 0)
    ok_new = n_new - new["stability"].get("crashed", 0)
    if (ok_old, n_old) != (ok_new, n_new):
        r_str = format_crash_reasons(new["stability"])
        suffix = f" ({r_str})" if r_str else ""
        note += f"; not crashed {ok_old}/{n_old} -> {ok_new}/{n_new}{suffix}"
    thr = new["stability"].get("min_dist_A")
    if thr is not None:
        note += f"; overlap threshold {thr:.2f} Å"
    dmin = _min_pair_distance(new["stability"])
    note += f"; min pair distance {fmt(dmin, '.2f') + ' Å' if dmin is not None else '–'}"
    old_dir, new_dir = old.get("data_dir"), new.get("data_dir")
    old_sha, new_sha = old.get("data_sha256"), new.get("data_sha256")
    if old_dir and new_dir and old_dir != new_dir:
        note += f"; dataset changed ({old_dir} -> {new_dir}, not like-for-like)"
    elif isinstance(old_sha, dict) and isinstance(new_sha, dict) and old_sha and new_sha and old_sha != new_sha:
        note += "; reference data sha256 differs (not like-for-like)"
    return note


def eval_rows(rescore_suffix="_r109", stats=None):
    """Table rows. `stats` (a dict, optional) receives "rescored" (list of notes) and "fixed_overlap" (count of
    rendered rows without a stored overlap threshold)."""
    gt_drifts = _gt_energy_drifts()
    rows = []
    rescored, fixed_overlap = [], 0
    for path in sorted(glob.glob("results/*/*/eval*/metrics.json")):
        parts = Path(path).parts
        if rescore_suffix and parts[3].endswith(rescore_suffix):
            base = os.path.join(*parts[:3], parts[3][: -len(rescore_suffix)], "metrics.json")
            if os.path.exists(base):
                continue  # rendered in place of the base row
        m = _read_json(path)
        old = None
        rescore_path = os.path.join(*parts[:3], parts[3] + rescore_suffix, "metrics.json") if rescore_suffix else None
        if rescore_path and os.path.exists(rescore_path):
            new = _read_json(rescore_path)
            if "stability" in new and "stability" in m:
                old, m = m, new
        if "stability" not in m:
            continue  # skip multiseed/summary reports that do not follow evaluate.py schema
        if m.get("split", "test") != "test":
            continue  # validation-set evaluations are only for choosing checkpoints
        if parts[3].startswith("eval_mol") or ("bonds" in m and "rdf" not in m):
            continue  # vacuum molecule evaluations are rendered in molecule_eval_rows()
        system = parts[1]
        cfg_path = os.path.join(*parts[:3], "config.yaml")
        cfg = _read_yaml(cfg_path) if os.path.exists(cfg_path) else {}
        init_from = m.get("init_from") or (cfg.get("train") or {}).get("init_from")
        step_val = m.get("train_step", "?")
        step_label = "step 0 (init snapshot)" if (step_val == 0 and init_from) else f"step {step_val}"
        name = f"{parts[1]}/{parts[2]}" + ("" if parts[3] == "eval" else f" ({parts[3]})") + f", {step_label}"
        st = m["stability"]
        if old is not None:
            rescored.append(rescore_note(name, old, m))
        if st.get("min_dist_A") is None:
            fixed_overlap += 1
        target = cfg.get("model", {}).get("target", m.get("target", "?"))
        seed = cfg.get("seed", "?")
        dev = str(m.get("speed", {}).get("device", ""))
        is_cpu = dev.lower() == "cpu" or "cpu" in parts[3].lower()
        rollout_label = f"{m['n_rollouts']} × {m['steps']}" + (" (CPU)" if is_cpu else "")
        t_m = m.get("temperature", {}).get("T_model_second_half_K")
        t_err = None if t_m is None else (t_m - m["T_ground_truth_K"]) / m["T_ground_truth_K"]
        en = m.get("energy")
        if isinstance(en, dict) and en.get("H_drift_kJ_mol_ns_dof_mean") is not None:
            gt_suffix = gt_drift_suffix(m, system, gt_drifts)
            h_drift_str = f"{fmt(en['H_drift_kJ_mol_ns_dof_mean'], '+.3g')}{gt_suffix}"
            du_str = fmt(en.get("U_model_minus_gt_per_atom"), "+.3g")
            dk_str = fmt(en.get("K_model_minus_gt_per_atom"), "+.3g")
        else:
            h_drift_str = "not measured"
            du_str = "not measured"
            dk_str = "not measured"
        rows.append(
            f"| {name} | {m['head']} | {target} | {prior_cell(m, cfg)} | {seed} | {m['stride_fs']:.0f} | {rollout_label} | "
            f"{ground_truth_label(m, system)} | "
            f"{not_crashed_cell(m)} | {overlap_cell(st)} | "
            f"{fmt(t_m, '.1f')} / {m['T_ground_truth_K']:.1f} ({fmt(t_err, '+.1%')}) | "
            f"{h_drift_str} | {du_str} | {dk_str} | "
            f"{fmt(m.get('rdf', {}).get('peak_pos_err_A'))} | {fmt(m.get('rdf', {}).get('peak_height_rel_err'))} | "
            f"{fmt(m.get('vacf', {}).get('first_zero_rel_err'))} | {fmt(m.get('diffusion', {}).get('rel_err'))} | "
            f"{v0_cell(m)} |")
    if stats is not None:
        stats["rescored"] = rescored
        stats["fixed_overlap"] = fixed_overlap
    return rows


def molecule_eval_rows():
    rows = []
    for path in sorted(glob.glob("results/*/*/eval_mol*/metrics.json")):
        parts = Path(path).parts
        m = _read_json(path)
        if "stability" not in m:
            continue  # skip multiseed/summary reports that do not follow evaluate.py schema
        if m.get("split", "test") != "test":
            continue
        name = f"{parts[1]}/{parts[2]}" + ("" if parts[3] == "eval_mol" else f" ({parts[3]})") + f", step {m.get('train_step', '?')}"
        st = m["stability"]
        cfg_path = os.path.join(*parts[:3], "config.yaml")
        cfg = _read_yaml(cfg_path) if os.path.exists(cfg_path) else {}
        seed = cfg.get("seed", "?")
        dev = str(m.get("speed", {}).get("device", ""))
        is_cpu = dev.lower() == "cpu" or "cpu" in parts[3].lower()
        rollout_label = f"{m['n_rollouts']} × {m['steps']}" + (" (CPU)" if is_cpu else "")
        t_m = m.get("temperature", {}).get("T_model_second_half_K")
        t_err = None if t_m is None else (t_m - m["T_ground_truth_K"]) / m["T_ground_truth_K"]
        bonds = m.get("bonds", {})
        pd = m.get("pair_distance", {})
        vc = m.get("vacf", {})
        rama = m.get("ramachandran", {})
        crit = m.get("criteria", {})
        hr_val = pd.get("h_r_mae", pd.get("l1"))
        vdos_cos = vc.get("vdos_cosine_sim")
        vdos_l1 = vc.get("vdos_l1")
        rama_str = (
            f"{fmt(rama.get('js_model_vs_matched_gt_window'))} (gt {fmt(rama.get('js_gt_vs_gt_own_spread'))})"
            if rama.get("js_model_vs_matched_gt_window") is not None
            else "–"
        )
        rows.append(
            f"| {name} | {m.get('head', '?')} | {m.get('attention_version') or '?'} | {seed} | {m['stride_fs']:.0f} | "
            f"{rollout_label} | {m['n_rollouts'] - st['crashed']}/{m['n_rollouts']} | "
            f"{fmt(t_m, '.1f')} / {m['T_ground_truth_K']:.1f} ({fmt(t_err, '+.1%')}) | "
            f"{fmt(bonds.get('mean_abs_err_A'))} | {fmt(hr_val)} | {fmt(vdos_cos)} | {fmt(vdos_l1)} | "
            f"{rama_str} | {fmt(crit.get('all_pass')) if crit else '–'} |"
        )
    return rows


def electrolyte_eval_rows():
    rows = []
    for path in sorted(glob.glob("results/*/*/*/results_wignerflow.json")):
        parts = Path(path).parts
        m = _read_json(path)
        name = f"{parts[1]}/{parts[2]} ({parts[3]})"
        sp_speed = m.get("speed", {})
        b_rep = int(sp_speed.get("batch_replicas", m.get("n_rollouts", 0)))
        s_steps = sp_speed.get("sampling_steps", "?")
        stride = sp_speed.get("stride_fs")
        stride_str = f"{stride:.0f}" if stride is not None else "?"
        ns_all = sp_speed.get("ns_per_day_all_rollouts")
        ns_one = sp_speed.get("ns_per_day_per_rollout")
        dev = str(sp_speed.get("device", "")).replace("NVIDIA ", "").replace(" Server Edition", "")
        speed_str = f"{fmt(ns_all, '.1f')} ({fmt(ns_one, '.1f')}/traj, {dev})" if ns_all is not None else "–"
        if m.get("status") == "all_crashed":
            rows.append(
                f"| {name} | ? | {stride_str} | {s_steps} | 0/{b_rep} | **all crashed** | – | – | – | – | {speed_str} |"
            )
            continue
        crashed = int(m.get("crashed_rollouts", 0))
        ok_cnt = int(m.get("n_rollouts", b_rep - crashed))
        tot_cnt = ok_cnt + crashed
        temp = m.get("temperature", {})
        t_m = temp.get("T_model_second_half_K")
        t_gt = temp.get("T_ground_truth_K")
        t_str = f"{t_m:.1f} / {t_gt:.1f}" if (t_m is not None and t_gt is not None) else "–"
        sys_p = m.get("system_properties", {})
        sig_tot = sys_p.get("conductivity_total [mS/cm]")
        sig_se = sys_p.get("conductivity_total_se [mS/cm]")
        sig_str = f"{sig_tot:.2f} ± {sig_se:.2f}" if (sig_tot is not None and sig_se is not None) else fmt(sig_tot)
        vs_exp = m.get("vs_experiment", {})
        err_pct = vs_exp.get("rel_err_total_pct")
        err_str = f"{err_pct:+.1f}%" if err_pct is not None else "–"
        cl = {c["category"]: c["fraction"] for c in m.get("cluster", [])}
        cl_str = (
            f"{100 * cl.get('SSIP', 0):.1f} / {100 * cl.get('CIP', 0):.1f} / {100 * cl.get('AGG', 0):.1f}%"
            if cl else "–"
        )
        rows.append(
            f"| {name} | {m.get('resolution', '?')} | {stride_str} | {s_steps} | {ok_cnt}/{tot_cnt} | "
            f"{t_str} | {sig_str} | {err_str} | {fmt(sys_p.get('ionicity'), '.3f')} | {cl_str} | {speed_str} |"
        )
    return rows


def has_stability_figure_inputs():
    return bool(sorted(glob.glob("results/argon/B_S3a_seed*/log.jsonl"))
                and os.path.exists("results/argon/ground_truth/metrics.json"))


def stability_figure(path="results/argon/stability_vs_step.png"):
    """Validation rollouts (1000 steps, every 2000 training steps) of the flow-head residual runs, one line per seed.

    Top: final temperature of the rollout relative to the ground truth. Bottom: RDF L1 error.
    Dots mark the checkpoint that was tested with 10^4-step rollouts (value = test temperature / truth).
    """
    import matplotlib.pyplot as plt

    from equitraj import plots

    runs = sorted(glob.glob("results/argon/B_S3a_seed*/log.jsonl"))
    if not runs or not os.path.exists("results/argon/ground_truth/metrics.json"):
        return None
    t_gt = _read_json("results/argon/ground_truth/metrics.json")["T_mean_K"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7, 6.5), sharex=True)
    for k, log in enumerate(runs):
        name = Path(log).parts[2]
        with open(log, encoding="utf-8") as fh:
            parsed = [json.loads(line) for line in fh if '"val_T_end"' in line]
        rows = [r for r in parsed if r.get("val_T_end") is not None and r.get("val_rdf_l1") is not None]
        step = [r["step"] for r in rows]
        c = plots.SERIES[k % len(plots.SERIES)]
        label = name.replace("B_S3a_", "")
        ax1.plot(step, [r["val_T_end"] / t_gt for r in rows], color=c, linewidth=2, label=label)
        ax2.plot(step, [r["val_rdf_l1"] for r in rows], color=c, linewidth=2)
        ev = os.path.join(os.path.dirname(log), "eval", "metrics.json")
        if os.path.exists(ev):
            m = _read_json(ev)
            t_test = m.get("temperature", {}).get("T_model_second_half_K")
            if t_test is not None:
                ax1.scatter([m["train_step"]], [t_test / t_gt], color=c, s=60, zorder=3, edgecolor="black")
            else:  # every test rollout crashed
                ax1.scatter([m["train_step"]], [0.0], color=c, s=60, zorder=3, marker="x")
    ax1.axhline(1.0, color=plots.GRAY, linewidth=1, linestyle="--")
    ax1.axhspan(0.95, 1.05, color=plots.GRAY, alpha=0.15, linewidth=0)
    ax1.set_ylim(0, 2.8)
    plots._style(ax1, "", "T / T_ground-truth", "Validation rollout temperature by training step")
    ax1.legend(frameon=False, ncol=3, fontsize=9)
    ax2.set_yscale("log")
    plots._style(ax2, "training step", "RDF L1 error", "RDF error of validation rollouts")
    fig.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def render_results(rescore_suffix="_r109", include_stability_figure=None):
    """Render RESULTS.md text in memory without touching disk. Returns (markdown_text, n_eval_rows)."""
    stats = {}
    rows = eval_rows(rescore_suffix, stats)
    lines = ["# Results", "",
             "Generated by `python scripts/make_results.py` from the `metrics.json` files under `results/`.",
             "Rollouts replace the integrator completely (no OpenMM). \"Model only\" means no thermostat and no energy rescaling.",
             "", "## Ground truth (OpenMM, NVE)", "",
             "| System | Trajectories | T (K) | Energy drift (kJ/mol/ns/dof) | First RDF peak | D (cm²/s) | OpenMM speed (ns/day) |",
             "|---|---|---|---|---|---|---|"]
    lines += ground_truth_rows()
    lines += ["", "## Model rollouts", "",
              "Errors are relative unless marked Å; the temperature column shows the signed error. "
              "`Prior` indicates whether the inference-time short-range repulsion prior (`RepulsionPrior`) was enabled "
              "(`on (cfg)` marks runs evaluated before activation counts were written to `metrics.json`). "
              "`(init snapshot)` marks a fine-tune run evaluated at `train_step 0` (its `init_from` starting weights, "
              "because fine-tuning did not improve the selection score). "
              "`Not crashed` lists crash reasons in parentheses when crashes occur and reasons are stored. "
              "`H drift` reports total-energy drift (`U_ref + K`, in `kJ/mol/ns/dof`) evaluated under the reference "
              "Lennard-Jones force field next to the OpenMM NVE ground-truth drift, and `ΔU/atom`, `ΔK/atom` (in `kJ/mol`) "
              "report second-half potential and kinetic energy offsets per atom relative to ground truth (`not measured` "
              "for earlier runs evaluated before the `energy` block was recorded; short CPU evaluations are labeled `(CPU)` "
              "and are distinct from the full `15 × 10000` GPU protocol). "
              "v0 criteria (argon): no crash (`T_ref / 3 <= T <= 3 T_ref`, no NaN, no overlap); |ΔT|/T < 5%; "
              "RDF peak position < 0.05 Å; peak height < 10%; VACF first zero < 10%; D < 20%. "
              "The v0 verdict applies only to the full model-only protocol (at least 15 rollouts × 10⁴ steps, no "
              "thermostat); short CPU audits and thermostat (CSVR) runs show `n/a` and keep their per-criterion numbers. "
              "`Ground truth` names the data set (and generator) each row is scored against; a `gt` drift from another "
              "set says so. `Overlap rule` is the overlap crash threshold of the row"
              + (" (rows without a stored value used the old fixed 0.5 Å)" if stats["fixed_overlap"] else "")
              + " and the closest pair seen in any rollout.", "",
              "| Run | Head | Target | Prior | Seed | Stride (fs) | Rollouts × steps | Ground truth | Not crashed | Overlap rule | T model / truth (K) | H drift (kJ/mol/ns/dof) | ΔU/atom (kJ/mol) | ΔK/atom (kJ/mol) | RDF peak pos (Å) | RDF peak height | VACF zero | D | v0 |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    lines += rows if rows else ["| (no evaluated models yet) |" + " |" * 18]
    if stats["rescored"]:
        lines += ["", "Re-scored under #109 (system-aware overlap rule; the re-scored metrics replace the old row "
                      "above; old verdict -> new verdict):", "", *stats["rescored"]]
    mol_rows = molecule_eval_rows()
    if mol_rows:
        lines += [
            "",
            "## Small-molecule model rollouts (vacuum)",
            "",
            "Evaluated by `scripts/evaluate_molecule.py` with covalent bond-rupture checks (`max_bond_dev = 0.5`, steric clash `min_dist = 0.5 Å` plus `equitraj.mdbench` `0.5 Å / 0.7 Å` stability), intramolecular `h(r)` integrated L1 error, Nyquist-bounded VDOS cosine similarity and L1 error, and alanine dipeptide Ramachandran `(φ, ψ)` Jensen-Shannon divergence.",
            "",
            "| Run | Head | Attention | Seed | Stride (fs) | Rollouts × steps | Not crashed | T model / truth (K) | Bond MAE (Å) | h(r) MAE | VDOS cosine | VDOS L1 | Ramachandran JS | Criteria |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
            *mol_rows,
        ]
    elec_rows = electrolyte_eval_rows()
    if elec_rows:
        lines += [
            "",
            "## Polarizable electrolyte model rollouts (NaPF6 in EC:DMC, 298.15 K)",
            "",
            "Evaluated by `scripts/evaluate_electrolyte.py` on held-out `best-napf6-ec-dmc-m4a__r2` (`8,264` AMOEBA-like polarizable sites with `2,120` lone-pair virtual sites folded onto parent heavy atoms; experimental conductivity `8.60 mS/cm`; `MU-PFF` explicit polarizable MD `7.19 mS/cm` (`−16.4%`) at `34.7–69.2 ns/day`; `ByteFF-pol` `12.98 mS/cm` (`+50.9%`)).",
            "",
            "| Run | Resolution | Stride (fs) | ODE steps | Not crashed | T model / truth (K) | σ_total (mS/cm) | vs 8.60 mS/cm | Ionicity | SSIP / CIP / AGG | Throughput ns/day |",
            "|---|---|---|---|---|---|---|---|---|---|---|",
            *elec_rows,
        ]
    lines += [
        "",
        "## Reading the `kinematics` and `energy` diagnostics (`metrics.json`)",
        "",
        "- **Position-velocity consistency (`kinematics` block, report-only):** `scripts/evaluate.py` computes three checks "
        "identically on surviving model rollouts and on ground-truth trajectories subsampled at the same 50 fs stride:",
        "  1. `trapezoid_residual` = `RMS(Δx - 0.5 * (v_t + v_{t+1}) * Δt) / RMS(Δx)`. At a 50 fs stride in liquid argon, "
        "atomic accelerations curve the trajectory between saved frames, so ground truth has a nonzero baseline (~0.021); "
        "a substantially larger model value indicates decoupled `Δx` and `v_new` heads.",
        "  2. `displacement_temperature_K` (from chord velocities `Δx / Δt`) vs `velocity_temperature_K` (from predicted `v`) and "
        "`temperature_rel_gap = (T_vel - T_disp) / T_disp`. At 50 fs, chord averaging slightly filters high-frequency motion in "
        "ground truth (`temperature_rel_gap` ~ +1.1%); a large excess gap shows velocity statistics and spatial step sizes "
        "disagree.",
        "  3. `green_kubo_D_cm2_s` (trapezoidal time integral `(1/3) ∫ <v(0)·v(t)> dt` over the VACF window) vs `einstein_D_cm2_s` "
        "(linear MSD slope `slope / 6`), testing whether velocity-space memory and position-space transport give consistent "
        "diffusivity.",
        "- **Reference-Hamiltonian energy (`energy` block):** Direct 50 fs predictors do not integrate a conservative Hamiltonian; "
        "`H_drift_kJ_mol_ns_dof_mean` measures linear drift of `H = U_ref(x) + K(v)` per ns per degree of freedom on surviving "
        "rollouts, while `U_model_minus_gt_per_atom` and `K_model_minus_gt_per_atom` show whether steady-state energy errors "
        "arise from steric configurational offset (`ΔU`) or thermal offset (`ΔK`). Note: `B_S3a_seed3` and `B_S3a_seed4` now "
        "report measured energy drift from their `#109` re-evaluations, while `B_S3a_seed5` remains `not measured` pending its "
        "GPU re-evaluation (#128).",
    ]
    show_fig = has_stability_figure_inputs() if include_stability_figure is None else bool(include_stability_figure)
    if show_fig:
        lines += ["", "## Stability by training step", "",
                  "![Validation rollouts by training step](results/argon/stability_vs_step.png)", "",
                  "Each line is one training seed (flow head, residual targets, default `best.pt` selection). Rollouts are 1000 steps on validation "
                  "trajectories, evaluated every 2000 training steps; the grey band is ±5% of the ground-truth temperature. "
                  "Dots are the checkpoints that were tested with 10⁴-step rollouts (dot height = test temperature / truth); an x marks a checkpoint whose 10⁴-step test rollouts all crashed."]
    return "\n".join(lines) + "\n", len(rows)


def main(argv=()):
    ap = argparse.ArgumentParser()
    ap.add_argument("--rescore_suffix", default="_r109",
                    help="directory suffix of re-scored evaluations that replace their base row ('' disables)")
    ap.add_argument("--check", action="store_true",
                    help="check that RESULTS.md matches generator output without writing files")
    ap.add_argument("--no_fig", action="store_true",
                    help="do not regenerate results/argon/stability_vs_step.png")
    args = ap.parse_args(argv)
    if args.check:
        expected, _ = render_results(args.rescore_suffix)
        actual = Path("RESULTS.md").read_text(encoding="utf-8") if os.path.exists("RESULTS.md") else ""
        if actual != expected:
            diff = difflib.unified_diff(
                actual.splitlines(keepends=True),
                expected.splitlines(keepends=True),
                fromfile="RESULTS.md (committed)",
                tofile="RESULTS.md (generated)",
            )
            sys.stderr.writelines(diff)
            return 1
        print("RESULTS.md is up to date")
        return 0
    fig = None if args.no_fig else stability_figure()
    text, n_rows = render_results(args.rescore_suffix, include_stability_figure=(bool(fig) if not args.no_fig else None))
    tmp_path = "RESULTS.md.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp_path, "RESULTS.md")
    print(f"RESULTS.md: {n_rows} evaluated runs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
