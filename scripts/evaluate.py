"""Evaluate a trained model by long rollouts that replace the integrator (no OpenMM).

    python scripts/evaluate.py --run results/argon/B_S3a_seed1 --steps 10000 --seeds 5 --starts 3

For each test starting window and seed: roll out --steps steps, then compare with the ground-truth
test trajectories (statistically; trajectories decorrelate after ~1 ps):
    stability (steps before a crash), temperature, RDF, VACF/VDOS (ground truth subsampled to the
    model stride), MSD/diffusion, short-range error, speed.
Writes <run>/eval/metrics.json and figures, and checks the v0 criteria for argon.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
import torch
import yaml

from equitraj import analysis, plots
from equitraj.augment import RandomRotationPredictor
from equitraj.dataset import TrajWindows
from equitraj.energy import kinetic, lj_potential
from equitraj.forcefield import verlet_rollout
from equitraj.model import EquiTraj
from equitraj.monitor import REASONS
from equitraj.prior import DEFAULT_MIN_DIST_A, MIN_DIST_CONTACT_FRACTION, resolve_min_dist  # noqa: F401
from equitraj.rollout import rollout, temperature
from equitraj.thermostat import learned_energy_fn, lj_energy_fn
from equitraj.train import resolve_eval_t_min
from equitraj.verdict import v0_not_applicable_reason

V0_CRITERIA = {  # argon, model only (no thermostat)
    "no_crash": "all rollouts reach the full number of steps",
    "temperature_rel_err": 0.05,
    "rdf_peak_pos_err_A": 0.05,
    "rdf_peak_height_rel_err": 0.10,
    "vacf_first_zero_rel_err": 0.10,
    "diffusion_rel_err": 0.20,
}


from equitraj.evaluation import dataset_file_sha256, first_zero, load_model



def resolve_thermostat_target(cli_value, data_cfg, t_test):
    """CSVR target temperature (K) and where it came from.

    Order: --thermostat_K, then temperature_K of the data config (the temperature the reference MD was
    run at), then the measured test-set temperature. The last one is only a fallback: targeting the
    measured test temperature makes the temperature criterion meet itself (issue #108).
    """
    if cli_value is not None:
        return float(cli_value), "cli"
    if isinstance(data_cfg, dict) and data_cfg.get("temperature_K") is not None:
        return float(data_cfg["temperature_K"]), "data config temperature_K"
    return float(t_test), "test-set temperature (no data config)"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None, help="training run directory (optional when --ckpt is a file path)")
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--starts", type=int, default=3)
    ap.add_argument("--sampling_steps", type=int, default=10)
    ap.add_argument("--precision", choices=["fp32", "bf16", "fp8", "int8"], default="fp32",
                    help="inference precision (uses FastRollout when not fp32)")
    ap.add_argument("--fast", action="store_true",
                    help="use FastRollout (Verlet + precomputed SH/Wigner + sliding spatial cache) even on CPU fp32")
    ap.add_argument("--no_fast", action="store_true",
                    help="disable default FastRollout acceleration on CUDA fp32")
    ap.add_argument("--compile", action="store_true",
                    help="enable torch.compile inside FastRollout (CUDA/CPU fp32/bf16 speedup, issue #138)")
    ap.add_argument("--no_prior", action="store_true",
                    help="disable the model's inference-time repulsion prior during evaluation (issue #135)")
    ap.add_argument("--thermostat_tau_fs", type=float, default=0.0, help=">0: CSVR switch S6 (reported separately)")
    ap.add_argument("--thermostat_K", type=float, default=None,
                    help="CSVR target temperature (default: temperature_K of the data config, else the test-set T)")
    ap.add_argument("--energy_filter", choices=["none", "lj", "ff"], default="none",
                    help="switch S7 (diagnostic, reported separately): rescale COM-free velocities after every step so "
                         "that U_ref + K stays at H(0); lj = exact LJ argon energy, ff = learned energy (--energy_filter_run)")
    ap.add_argument("--energy_filter_run", default=None, help="run directory of the learned energy model (e.g. FF_S0)")
    ap.add_argument("--energy_filter_ckpt", default="best.pt", help="checkpoint of the learned energy model")
    ap.add_argument("--rotation_filter", action="store_true",
                    help="predict every step in a fresh random O(3) frame and rotate back (for the plain baseline)")
    ap.add_argument("--t_min_K", type=float, default=None,
                    help="low-temperature ('frozen') crash floor in K (default: T_gt / 3; <=0 disables)")
    ap.add_argument("--no_t_min", action="store_true", help="disable the low-temperature frozen rollout check")
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--split", default="test", help="test for reporting; val for choosing among checkpoints")
    ap.add_argument("--data_dir", default=None, help="ground-truth data override; required for release checkpoints")
    ap.add_argument("--threads", type=int, default=None, help="explicit PyTorch CPU thread count")
    ap.add_argument("--min_dist_A", type=float, default=None,
                    help="overlap crash threshold in A (default: 0.75 x data contact distance for periodic systems, 0.5 otherwise)")
    ap.add_argument("--attention-version", dest="attention_version", choices=["v0", "v1"], default=None,
                    help="attention mode for checkpoints without an attention_version field")
    args = ap.parse_args(argv)
    if args.run is None and not os.path.isfile(args.ckpt):
        ap.error("--run is required unless --ckpt points to an existing checkpoint file")
    if args.threads is not None:
        torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if args.energy_filter != "none" and args.thermostat_tau_fs > 0:
        ap.error("use either --thermostat_tau_fs or --energy_filter, not both")
    if args.energy_filter == "ff" and args.energy_filter_run is None:
        ap.error("--energy_filter ff needs --energy_filter_run")
    if args.rotation_filter and (args.fast or args.precision != "fp32"):
        # FastRollout caches per-frame spatial features, which a new random frame every step invalidates
        ap.error("--rotation_filter cannot be combined with --fast or reduced precision")
    tag = "eval" if args.thermostat_tau_fs <= 0 else f"eval_csvr{int(args.thermostat_tau_fs)}"
    if args.energy_filter != "none":
        tag = f"eval_efilter_{args.energy_filter}"
    if args.rotation_filter:
        tag += "_rotfilter"
    default_out = os.path.join(args.run, tag) if args.run is not None else os.path.join("results", f"{tag}_{Path(args.ckpt).stem}")
    out_dir = args.out or default_out
    os.makedirs(os.path.join(out_dir, "figs"), exist_ok=True)

    model, cfg, ds, step = load_model(args.run, args.ckpt, device, args.split, args.data_dir,
                                      attention_version=args.attention_version)
    had_prior = getattr(model, "prior", None) is not None
    if args.no_prior and had_prior:
        model.prior = None
    k, f, dt = cfg["k"], ds.f, ds.stride_fs
    n_atoms = len(ds.types)
    is_ff = cfg.get("kind") == "ff"
    deterministic = is_ff or getattr(model, "deterministic", model.head_type == "regression")
    seeds = 1 if deterministic else args.seeds  # the regression head gives the same rollout for every seed
    # FastRollout only supports equivariant EquiTraj flow / regression heads (not force fields, the genfunc
    # head or the plain baseline)
    fast_ok = (isinstance(model, EquiTraj) and getattr(model, "head_type", "flow") in {"flow", "regression"}
               and getattr(model, "supports_fast_rollout", True))
    if not fast_ok and (args.fast or args.precision != "fp32"):
        head = "forcefield" if is_ff else getattr(model, "head_type", None)
        ap.error(f"--fast and reduced --precision need an equivariant EquiTraj model with a flow or regression head; "
                 f"this checkpoint is {type(model).__name__} with head {head!r}")
    use_fast = fast_ok and (args.precision != "fp32" or args.fast or (device.type == "cuda" and not args.no_fast))
    if args.rotation_filter:
        use_fast = False

    # ---- ground-truth reference at the model stride, from the test trajectories ----
    gt_x = [np.asarray(p[::f]) for p in ds.pos]  # each (T, N, 3), frames dt apart
    gt_v = [np.asarray(v[::f]) for v in ds.vel]
    gt_box = [b.numpy() for b in ds.boxes]
    t_gt = float(np.mean([temperature(torch.from_numpy(v[::10].copy()), ds.masses).mean().item() for v in gt_v]))

    if args.no_t_min:
        t_min, defaulted_t_min = None, False
    elif args.t_min_K is not None:
        t_min, defaulted_t_min = (None if args.t_min_K <= 0.0 else float(args.t_min_K)), False
    else:
        t_min, defaulted_t_min = resolve_eval_t_min(cfg.get("eval"), t_gt)
    if defaulted_t_min:
        print(json.dumps({"eval_t_min_K": t_min, "default_applied": True, "rule": "T_gt / 3"}), flush=True)

    # ---- starting windows: evenly spread over the test trajectories ----
    starts = []
    for i in range(args.starts):
        traj = i % len(ds.pos)
        n_avail = len(gt_x[traj]) - k - 1
        frac = (i // len(ds.pos)) / max(1, int(np.ceil(args.starts / len(ds.pos))))
        starts.append((traj, int(frac * n_avail)))
    pos0 = torch.stack([torch.from_numpy(gt_x[t][s:s + k].copy()) for t, s in starts])
    vel0 = torch.stack([torch.from_numpy(gt_v[t][s:s + k].copy()) for t, s in starts])
    box0 = torch.stack([ds.boxes[t] for t, _ in starts]) if ds.periodic else None

    # one batch with all (start, seed) pairs
    pos = pos0.repeat_interleave(seeds, 0)
    vel = vel0.repeat_interleave(seeds, 0)
    box = None if box0 is None else box0.repeat_interleave(seeds, 0)
    labels = [(t, s, seed) for (t, s) in starts for seed in range(seeds)]
    torch.manual_seed(0)
    data_cfg_path = os.path.join(cfg["data_dir"], "config.yaml")
    data_cfg = None
    if os.path.isfile(data_cfg_path):
        with open(data_cfg_path, encoding="utf-8") as fh:
            data_cfg = yaml.safe_load(fh) or {}
    thermostat = None
    t_target, t_target_source = None, None
    if args.thermostat_tau_fs > 0:
        t_target, t_target_source = resolve_thermostat_target(args.thermostat_K, data_cfg, t_gt)
        print(json.dumps({"thermostat_target_K": t_target, "source": t_target_source}), flush=True)
        thermostat = {"t_target": t_target, "tau_fs": args.thermostat_tau_fs, "dt_fs": dt}
    energy_filter = None
    if is_ff and args.energy_filter != "none":
        ap.error("--energy_filter applies to trajectory models, not to force-field (Verlet) runs")
    if args.energy_filter == "lj":
        energy_filter = lj_energy_fn()
    elif args.energy_filter == "ff":
        ff_model, _, _, _ = load_model(args.energy_filter_run, args.energy_filter_ckpt, device, args.split,
                                       args.data_dir or cfg["data_dir"])
        energy_filter = learned_energy_fn(ff_model, ds.types.to(device))
    t_max = 3.0 * t_gt
    min_dist, min_dist_rule = resolve_min_dist(args.min_dist_A, cfg.get("eval"), ds)
    print(json.dumps({"min_dist_A": min_dist, "rule": min_dist_rule}), flush=True)
    eff_precision = args.precision
    if is_ff:
        out = verlet_rollout(model, pos[:, -1], vel[:, -1], ds.types, box, ds.masses, args.steps,
                             substeps=cfg["stride_steps"], dt_fs=ds.meta["dt_fs"], save_every=1,
                             t_max=t_max, t_min=t_min, min_dist=min_dist)
    else:
        predictor = None
        if use_fast:
            from equitraj.fast import FastRollout

            predictor = FastRollout(
                model,
                sampling_steps=args.sampling_steps,
                precision=args.precision,
                neighbor="verlet",
                compile=args.compile,
                precompute_sh_cg=True,
                sliding_spatial_cache=True,
            )
            eff_precision = predictor.effective_precision
        active_model = getattr(predictor, "model", model) if predictor is not None else model
        if getattr(active_model, "prior", None) is not None:
            active_model.prior.reset_stats()
        if args.rotation_filter:
            predictor = RandomRotationPredictor(model, predictor=predictor)
        if getattr(model, "head_type", None) == "genfunc":
            model.n_solves = 0
            model.n_not_converged = 0
        out = rollout(model, pos, vel, ds.types, box, ds.masses, args.steps, sampling_steps=args.sampling_steps,
                      save_every=1, t_max=t_max, t_min=t_min, thermostat=thermostat, predictor=predictor,
                      min_dist=min_dist, energy_filter=energy_filter)
    x = out["positions"].numpy()   # (steps, B, N, 3)
    v = out["velocities"].numpy()
    crash = out["crash_step"].numpy()
    n_roll = len(labels)
    ok = crash < 0
    ckpt_file = (
        args.ckpt
        if (args.run is None or os.path.isabs(args.ckpt) or os.path.isfile(args.ckpt))
        else os.path.join(args.run, args.ckpt)
    )
    ckpt_sha256 = hashlib.sha256(open(ckpt_file, "rb").read()).hexdigest() if os.path.isfile(ckpt_file) else None
    data_sha256 = dataset_file_sha256(cfg["data_dir"], split=args.split, data_cfg=data_cfg)
    prior_mod = None if is_ff else getattr(active_model, "prior", None)
    if prior_mod is not None:
        repulsion_prior_info = prior_mod.stats()
    else:
        repulsion_prior_info = {"enabled": False}
        if args.no_prior and had_prior:
            repulsion_prior_info["disabled_by_cli"] = True
    init_from = (cfg.get("train") or {}).get("init_from")
    m = {"run": args.run, "checkpoint": args.ckpt, "checkpoint_sha256": ckpt_sha256,
         "attention_version": getattr(model, "attention_version", None),
         "data_dir": cfg["data_dir"], "data_sha256": data_sha256, "split": args.split,
         "train_step": int(step), "init_from": init_from,
         "head": "forcefield+verlet" if is_ff else model.head_type, "target": "-" if is_ff else model.target,
         "stride_fs": dt, "steps": args.steps, "sampling_steps": int(args.sampling_steps),
         "requested_precision": args.precision, "effective_precision": eff_precision,
         "fast_rollout": bool(use_fast), "compiled": bool(args.compile and use_fast),
         "repulsion_prior": repulsion_prior_info,
         "n_rollouts": n_roll,
         "seeds_per_start": seeds, "thermostat_tau_fs": args.thermostat_tau_fs,
         "thermostat_target_K": t_target, "thermostat_target_source": t_target_source, "T_ground_truth_K": t_gt,
         "rotation_filter": bool(args.rotation_filter),
         "genfunc": None if (is_ff or getattr(model, "head_type", None) != "genfunc") else {
             "n_iter": int(model.n_iter),
             "tol": float(model.tol),
             "n_solves": int(model.n_solves),
             "n_not_converged": int(model.n_not_converged),
         },
         "energy_filter": None if energy_filter is None else {
             "kind": args.energy_filter,
             "U_ref": "exact LJ argon (equitraj/energy.py)" if args.energy_filter == "lj"
             else f"learned energy {args.energy_filter_run}/{args.energy_filter_ckpt}",
             "fallback_steps_per_rollout": out["energy_filter"]["fallback_steps"],
             "fallback_frac": float(
                 np.sum(out["energy_filter"]["fallback_steps"])
                 / max(1, int(np.sum(np.where(ok, out["steps_done"], np.minimum(crash, out["steps_done"])))))
             ),
             "note": "switch S7: COM-free velocities rescaled after every step so that U_ref + K = H(0); "
                     "a diagnostic that needs U_ref, not a force-field-free rollout"},
         "command": [os.path.basename(sys.executable), *(sys.argv if argv is None else ["scripts/evaluate.py", *argv])]}

    # ---- stability ----
    steps_before = np.where(ok, args.steps, crash)
    reasons_list = out.get("diagnostics", {}).get("crash_reason", [None] * n_roll)
    crash_reasons = {reason: int(sum(r == reason for r in reasons_list)) for reason in REASONS}
    m["stability"] = {"crashed": int((~ok).sum()), "crash_reasons": crash_reasons,
                      "crash_reason_per_rollout": list(reasons_list),
                      "t_min_K": t_min, "t_max_K": float(t_max),
                      "min_dist_A": float(min_dist), "min_dist_rule": min_dist_rule,
                      "min_pair_distance_per_rollout": [
                          None if not np.isfinite(d) else float(d)
                          for d in out.get("diagnostics", {}).get("min_pair_distance", [float("nan")] * n_roll)],
                      "steps_before_crash": steps_before.tolist(),
                      "median_steps_before_crash": float(np.median(steps_before))}
    surv_t = np.arange(0, args.steps + 1, max(1, args.steps // 200))
    survival = [(steps_before >= s).mean() for s in surv_t]
    plots.line_plot(os.path.join(out_dir, "figs", "survival.png"), [("model", surv_t * dt / 1000, survival)],
                    "rollout time (ps)", "fraction not crashed", "Rollout stability", ylim=(0, 1.05))

    # ---- temperature ----
    n_done = x.shape[0]  # fewer than args.steps when every rollout crashed early
    temp = temperature(torch.from_numpy(v.reshape(-1, n_atoms, 3)), ds.masses).numpy().reshape(n_done, n_roll)
    t_axis = np.arange(1, n_done + 1) * dt / 1000
    every = max(1, n_done // 500)
    curves = [("ground truth", t_axis[::every], np.full(len(t_axis[::every]), t_gt))]
    for j in range(min(n_roll, 4)):
        curves.append((f"rollout {j}", t_axis[::every], temp[::every, j]))
    plots.line_plot(os.path.join(out_dir, "figs", "temperature.png"), curves, "rollout time (ps)", "T (K)",
                    "Temperature (CSVR on)" if thermostat is not None
                    else ("Temperature (energy filter on)" if energy_filter is not None else "Temperature (model only)"))
    half = args.steps // 2
    if ok.any():
        t_model = float(temp[half:, ok].mean())
        m["temperature"] = {"T_model_second_half_K": t_model, "rel_err": abs(t_model - t_gt) / t_gt,
                            "T_end_per_rollout": temp[-1].tolist()}

    # ---- energy under the reference force field (argon only) ----
    data_sys = None
    if data_cfg is not None:
        data_sys = data_cfg.get("system")
        m["data_config"] = data_cfg
    if ds.periodic and data_sys == "argon" and ok.any():
        box0 = ds.boxes[0]
        sub = np.arange(0, n_done, max(1, n_done // 200))
        dof = 3 * n_atoms - 3

        def total_energy(xx, vv):
            return (
                lj_potential(torch.from_numpy(np.ascontiguousarray(xx)), box0).numpy(),
                kinetic(torch.from_numpy(np.ascontiguousarray(vv)), ds.masses).numpy(),
            )

        ug, kg_ = zip(*[
            total_energy(xx[::max(1, len(xx) // 200)], vv[::max(1, len(vv) // 200)])
            for xx, vv in zip(gt_x, gt_v)
        ])
        u_gt, k_gt = float(np.mean(ug)), float(np.mean(kg_))
        rows, slopes, curves = [], [], []
        for j in np.where(ok)[0]:
            u, k_ = total_energy(x[sub, j], v[sub, j])
            h = u + k_
            late = len(sub) // 2
            rows.append((u[late:].mean(), k_[late:].mean(), h[late:].mean(), np.abs(h - h[0]).max()))
            slopes.append(np.polyfit(sub * dt * 1e-6, h, 1)[0] / dof if len(sub) > 1 else 0.0)
            curves.append(h / n_atoms)
        rows = np.array(rows)
        m["energy"] = {
            "U_gt_per_atom": u_gt / n_atoms,
            "K_gt_per_atom": k_gt / n_atoms,
            "H_gt_per_atom": (u_gt + k_gt) / n_atoms,
            "U_model_minus_gt_per_atom": float(rows[:, 0].mean() / n_atoms - u_gt / n_atoms),
            "K_model_minus_gt_per_atom": float(rows[:, 1].mean() / n_atoms - k_gt / n_atoms),
            "H_model_minus_gt_per_atom": float(rows[:, 2].mean() / n_atoms - (u_gt + k_gt) / n_atoms),
            "H_drift_kJ_mol_ns_dof_mean": float(np.mean(slopes)),
            "H_drift_kJ_mol_ns_dof_abs_max": float(np.abs(slopes).max()),
            "H_max_excursion_per_atom": float(rows[:, 3].max() / n_atoms),
            "note": "H = U_ref(x) + K(v) evaluated on rollout frames with the ground-truth LJ force field",
        }
        plots.line_plot(
            os.path.join(out_dir, "figs", "energy.png"),
            [("ground truth mean", sub * dt / 1000, np.full(len(sub), (u_gt + k_gt) / n_atoms))]
            + [(f"rollout {j}", sub * dt / 1000, curves[j]) for j in range(min(4, len(curves)))],
            "rollout time (ps)",
            "U_ref + K per atom (kJ/mol)",
            "Total energy under the reference force field",
        )

    # ---- short-range error (first 20 steps vs the ground-truth continuation) ----
    n_short = min(20, args.steps, n_done)
    min_ref_len = min((len(gt_x[t]) - (s + k) for t, s, _ in labels), default=0)
    n_short = max(0, min(n_short, min_ref_len))
    if n_short > 0:
        err = []
        for j, (t, s, _) in enumerate(labels):
            ref = gt_x[t][s + k:s + k + n_short]
            err.append(np.sqrt(((x[:n_short, j] - ref) ** 2).sum(-1).mean(-1)))
        err = np.mean(err, axis=0)
        m["short_range_rmsd_A"] = {"step_1": float(err[0]), "step_10": float(err[min(9, len(err) - 1)]),
                                   "step_20": float(err[-1])}
        plots.line_plot(os.path.join(out_dir, "figs", "short_error.png"), [("model", np.arange(1, len(err) + 1), err)],
                        "rollout step", "RMSD to ground truth (Å)", "Short-range error")

    # ---- speed ----
    wall_s = max(float(out["wall_s"]), 1e-9)
    steps_done = max(int(out["steps_done"]), 1)
    m["speed"] = {"wall_s": out["wall_s"], "s_per_step_batch": out["wall_s"] / steps_done,
                  "ns_per_day_per_rollout": out["steps_done"] * dt * 1e-6 / wall_s * 86400,
                  "ns_per_day_all_rollouts": n_roll * out["steps_done"] * dt * 1e-6 / wall_s * 86400,
                  "device": torch.cuda.get_device_name(0) if device.type == "cuda" else str(device)}

    not_applicable = v0_not_applicable_reason(args.steps, n_roll, args.thermostat_tau_fs,
                                              None if args.energy_filter == "none" else args.energy_filter,
                                              rotation_filter=args.rotation_filter)
    if not ok.any():
        m["note"] = "every rollout crashed; structural and dynamical metrics skipped"
        m["v0_criteria"] = V0_CRITERIA
        m["v0_checks"] = {"no_crash": False}
        m["v0_verdict"] = {"no_crash": False, "all_pass": False} if not_applicable is None else not_applicable
        json.dump(m, open(os.path.join(out_dir, "metrics.json"), "w"), indent=2)
        print(json.dumps(m, indent=2))
        return

    # ---- structure: RDF over the second half of all non-crashed rollouts ----
    idx = np.arange(n_atoms)
    stride_rdf = max(1, args.steps // 400)
    r_max = min(10.0, 0.49 * float(np.diag(gt_box[0]).min())) if ds.periodic else 8.0
    g_model = []
    for j in np.where(ok)[0]:
        frames = x[half::stride_rdf, j]
        bx = None if box is None else np.tile(box[j].numpy(), (len(frames), 1, 1))
        r, g, _ = analysis.rdf(frames, bx, idx, idx, r_max, 200)
        g_model.append(g)
    g_model = np.mean(g_model, axis=0)
    g_gt = []
    for t in range(len(gt_x)):
        frames = gt_x[t][::max(1, len(gt_x[t]) // 400)]
        bx = None if box is None else np.tile(gt_box[t], (len(frames), 1, 1))
        _, g, _ = analysis.rdf(frames, bx, idx, idx, r_max, 200)
        g_gt.append(g)
    g_gt = np.mean(g_gt, axis=0)
    pm, hm = analysis.first_peak(r, g_model)
    pg, hg = analysis.first_peak(r, g_gt)
    m["rdf"] = {"l1": float(analysis.rdf_l1(r, g_model, g_gt)), "peak_pos_model_A": float(pm), "peak_pos_gt_A": float(pg),
                "peak_pos_err_A": float(abs(pm - pg)), "peak_height_model": float(hm), "peak_height_gt": float(hg),
                "peak_height_rel_err": float(abs(hm - hg) / hg)}
    plots.line_plot(os.path.join(out_dir, "figs", "rdf.png"), [("ground truth", r, g_gt), ("model", r, g_model)],
                    "r (Å)", "g(r)", "RDF, second half of rollouts")

    # ---- dynamics: VACF / VDOS at the model stride ----
    max_lag = max(1, min(max(1, args.steps // 4), int(max(1, 2000 / dt)), n_done - half))
    c_model = np.mean([analysis.vacf(v[half:, j], max_lag) for j in np.where(ok)[0]], axis=0)
    c_gt = np.mean([analysis.vacf(vv[:len(vv) // 2 * 2], max_lag) for vv in gt_v], axis=0)
    lag_fs = np.arange(max_lag) * dt
    zm, zg = first_zero(lag_fs, c_model / c_model[0]), first_zero(lag_fs, c_gt / c_gt[0])
    km, sm = analysis.vdos(c_model, dt)
    kg, sg = analysis.vdos(c_gt, dt)
    zm = None if zm is None else float(zm)
    zg = None if zg is None else float(zg)
    m["vacf"] = {"first_zero_model_fs": zm, "first_zero_gt_fs": zg,
                 "first_zero_rel_err": None if (zm is None or zg is None) else float(abs(zm - zg) / zg),
                 "vdos_peak_model_cm1": float(km[np.argmax(sm)]), "vdos_peak_gt_cm1": float(kg[np.argmax(sg)]),
                 "nyquist_cm1": float(km[-1]),
                 "note": f"both sampled every {dt} fs, so frequencies above {km[-1]:.0f} cm^-1 are not resolved"}
    plots.line_plot(os.path.join(out_dir, "figs", "vacf.png"),
                    [("ground truth (same stride)", lag_fs / 1000, c_gt / c_gt[0]), ("model", lag_fs / 1000, c_model / c_model[0])],
                    "t (ps)", "C(t) / C(0)", "Velocity autocorrelation", hline=0.0)
    plots.line_plot(os.path.join(out_dir, "figs", "vdos.png"), [("ground truth (same stride)", kg, sg), ("model", km, sm)],
                    "wavenumber (cm⁻¹)", "VDOS (normalized)", "Vibrational density of states", xlim=(0, min(km[-1], 200)))

    # ---- diffusion (periodic systems) ----
    dm_val, dg_val = None, None
    if ds.periodic:
        max_lag_msd = min(args.steps // 2, int(20000 / dt), min(len(xx) - 1 for xx in gt_x))
        lags = np.unique(np.linspace(0, max_lag_msd, 100).astype(int))
        msd_model = np.mean([analysis.msd(x[:, j], lags) for j in np.where(ok)[0]], axis=0)
        msd_gt = np.mean([analysis.msd(xx, lags) for xx in gt_x], axis=0)
        t_lag = lags * dt
        fit = (0.25 * t_lag[-1], t_lag[-1])
        dm = analysis.diffusion_coefficient(t_lag, msd_model, *fit)[1]
        dg = analysis.diffusion_coefficient(t_lag, msd_gt, *fit)[1]
        dm_val, dg_val = float(dm), float(dg)
        m["diffusion"] = {"D_model_cm2_s": dm_val, "D_gt_cm2_s": dg_val, "rel_err": float(abs(dm - dg) / dg),
                          "fit_range_fs": list(fit)}
        plots.line_plot(os.path.join(out_dir, "figs", "msd.png"), [("ground truth", t_lag / 1000, msd_gt), ("model", t_lag / 1000, msd_model)],
                        "t (ps)", "MSD (Å²)", "Mean squared displacement")

    # ---- position-velocity kinematic consistency (report only; not part of v0_verdict) ----
    masses_np = ds.masses.numpy()
    kin_slice = slice(half, n_done) if (n_done - half) >= 2 else slice(0, n_done)
    mod_kin_rows = []
    for j in np.where(ok)[0]:
        xj = x[kin_slice, j]
        vj = v[kin_slice, j]
        if len(xj) < 2:
            xj = np.concatenate([pos[j, -1:].numpy(), x[:, j]], axis=0)
            vj = np.concatenate([vel[j, -1:].numpy(), v[:, j]], axis=0)
        bx_j = None if box is None else box[j].numpy()
        mod_kin_rows.append(
            analysis.kinematic_consistency(
                xj, vj, dt, masses_np, box=bx_j, n_constraints=ds.n_constraints, max_vacf_lag=max_lag
            )
        )
    gt_kin_rows = [
        analysis.kinematic_consistency(
            xx, vv, dt, masses_np, box=(gt_box[idx_t] if ds.periodic else None),
            n_constraints=ds.n_constraints, max_vacf_lag=max_lag,
        )
        for idx_t, (xx, vv) in enumerate(zip(gt_x, gt_v))
    ]
    _, d_gk_m = analysis.green_kubo_diffusion(c_model, dt)
    _, d_gk_g = analysis.green_kubo_diffusion(c_gt, dt)
    t_vel_m = float(np.mean([r["velocity_temperature_K"] for r in mod_kin_rows]))
    t_disp_m = float(np.mean([r["displacement_temperature_K"] for r in mod_kin_rows]))
    t_vel_g = float(np.mean([r["velocity_temperature_K"] for r in gt_kin_rows]))
    t_disp_g = float(np.mean([r["displacement_temperature_K"] for r in gt_kin_rows]))
    m["kinematics"] = {
        "stride_fs": float(dt),
        "vacf_integration_horizon_fs": float(max(0, max_lag - 1) * dt),
        "model": {
            "trapezoid_residual": float(np.mean([r["trapezoid_residual"] for r in mod_kin_rows])),
            "velocity_temperature_K": t_vel_m,
            "displacement_temperature_K": t_disp_m,
            "temperature_rel_gap": float((t_vel_m - t_disp_m) / t_disp_m) if t_disp_m > 0 else None,
            "green_kubo_D_cm2_s": float(d_gk_m),
            "einstein_D_cm2_s": dm_val,
            "green_kubo_vs_einstein_rel_diff": (
                float((d_gk_m - dm_val) / abs(dm_val)) if (dm_val is not None and dm_val != 0.0) else None
            ),
        },
        "ground_truth": {
            "trapezoid_residual": float(np.mean([r["trapezoid_residual"] for r in gt_kin_rows])),
            "velocity_temperature_K": t_vel_g,
            "displacement_temperature_K": t_disp_g,
            "temperature_rel_gap": float((t_vel_g - t_disp_g) / t_disp_g) if t_disp_g > 0 else None,
            "green_kubo_D_cm2_s": float(d_gk_g),
            "einstein_D_cm2_s": dg_val,
            "green_kubo_vs_einstein_rel_diff": (
                float((d_gk_g - dg_val) / abs(dg_val)) if (dg_val is not None and dg_val != 0.0) else None
            ),
        },
        "note": (
            "Report-only position-velocity consistency check at the model stride (not part of v0_verdict); "
            "compare model values against ground_truth at the same stride."
        ),
    }

    # ---- v0 verdict ----
    verdict = {
        "no_crash": bool(ok.all()),
        "temperature": m.get("temperature", {}).get("rel_err", 1.0) < V0_CRITERIA["temperature_rel_err"],
        "rdf_peak_position": m["rdf"]["peak_pos_err_A"] < V0_CRITERIA["rdf_peak_pos_err_A"],
        "rdf_peak_height": m["rdf"]["peak_height_rel_err"] < V0_CRITERIA["rdf_peak_height_rel_err"],
        "vacf_first_zero": m["vacf"]["first_zero_rel_err"] is not None and m["vacf"]["first_zero_rel_err"] < V0_CRITERIA["vacf_first_zero_rel_err"],
        "diffusion": m.get("diffusion", {}).get("rel_err", 1.0) < V0_CRITERIA["diffusion_rel_err"],
    }
    verdict = {key: bool(val) for key, val in verdict.items()}
    verdict["all_pass"] = all(verdict.values())
    m["v0_criteria"] = V0_CRITERIA
    # the per-criterion checks are always kept; the pass/fail verdict only applies to the full
    # model-only protocol (>= 15 rollouts x 10^4 steps, no thermostat), see equitraj/verdict.py
    m["v0_checks"] = verdict
    m["v0_verdict"] = verdict if not_applicable is None else not_applicable
    with open(os.path.join(out_dir, "metrics.json"), "w") as fh:
        json.dump(m, fh, indent=2)
    print(json.dumps({key: val for key, val in m.items() if key not in ("stability",)}, indent=2))


if __name__ == "__main__":
    main()
