"""Run a v0 checkpoint: generate a trajectory with the model alone (no integrator, no OpenMM, no data files).

    python scripts/demo.py --ckpt checkpoints/argon_flow_v0.pt --out demo_out

Starts from the bundled 3-frame context, rolls out --steps steps, and compares temperature, RDF and VACF
with the bundled ground-truth reference. Writes figures and demo_out/summary.json.
"""

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
import torch

from equitraj import analysis, plots
from equitraj.layers import resolve_attention_version
from equitraj.model import make_model
from equitraj.rollout import rollout, temperature


def load_release(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    assert ck.get("format") == "wignerflow-v0", "not a WignerFlow v0 release checkpoint"
    model_cfg = dict(ck["model_cfg"])
    if model_cfg.get("arch", "equi") != "plain":
        model_cfg["attention_version"] = resolve_attention_version(ck, source=path)
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        model = make_model(n_types=len(ck["elements"]), k=ck["k"], stride_fs=ck["stride_fs"], **model_cfg)
    finally:
        torch.set_default_dtype(prev_dtype)
    model.load_state_dict(ck["model"])
    model = model.to(device).eval()
    chem = ck.get("chemistry")
    if isinstance(chem, dict) and hasattr(model, "set_chemistry"):
        model.set_chemistry(
            charges=chem.get("charges"),
            ff_types=chem.get("ff_types"),
            bonds=chem.get("bonds"),
            n_atoms=len(ck["types"]),
        )
    return model, ck


def first_zero(t, c):
    if len(c) == 0:
        return None
    if c[0] <= 0:
        return float(t[0]) if c[0] == 0 else None
    i = int(np.argmax(c < 0))
    if c[i] >= 0:
        return None
    return float(t[i - 1] + (t[i] - t[i - 1]) * c[i - 1] / (c[i - 1] - c[i]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/argon_flow_v0.pt")
    ap.add_argument("--steps", type=int, default=None, help="default: 1000 on GPU, 200 on CPU (~1 s/step)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sampling_steps", type=int, default=10, help="flow-matching ODE steps per frame")
    ap.add_argument("--t_min_K", type=float, default=None, help="low-temperature floor in K (default: T_ref / 3; <=0 disables)")
    ap.add_argument("--out", default="demo_out")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    device = torch.device(args.device)
    if args.steps is None:
        args.steps = 1000 if device.type == "cuda" else 200
    os.makedirs(args.out, exist_ok=True)
    model, ck = load_release(args.ckpt, device)
    ref, dt = ck["reference"], ck["stride_fs"]
    demo = ck["demo"]
    box = None if demo["box"] is None else demo["box"][None]
    n_atoms = len(ck["types"])
    t_min = float(ref["T_K"]) / 3.0 if args.t_min_K is None else (None if args.t_min_K <= 0 else float(args.t_min_K))

    torch.manual_seed(args.seed)
    out = rollout(model, demo["pos"][None], demo["vel"][None], ck["types"], box, ck["masses"], args.steps,
                  sampling_steps=args.sampling_steps, t_max=3 * ref["T_K"], t_min=t_min)
    crashed = int(out["crash_step"][0])
    crash_reason = out["diagnostics"]["crash_reason"][0] if crashed >= 0 else None
    x, v = out["positions"][:, 0].numpy(), out["velocities"][:, 0].numpy()
    n_ok = args.steps if crashed < 0 else max(0, crashed - 1)
    half = n_ok // 2
    temp = temperature(torch.from_numpy(v[:n_ok]), ck["masses"]).numpy() if n_ok > 0 else np.empty(0, dtype=np.float32)
    summary = {"checkpoint": os.path.basename(args.ckpt), "attention_version": model.attention_version,
               "train_step": ck["train_step"], "device": str(device),
               "steps": args.steps, "stride_fs": dt, "simulated_ps": args.steps * dt / 1000,
               "crashed_at_step": None if crashed < 0 else crashed, "crash_reason": crash_reason,
               "wall_s": out["wall_s"], "T_ref_K": ref["T_K"],
               "T_model_second_half_K": float(temp[half:].mean()) if n_ok > 1 else None}

    idx = np.arange(n_atoms)
    r_ref, g_ref = np.array(ref["rdf_r"]), np.array(ref["rdf_g"])
    if n_ok >= 20 and box is not None:
        frames = x[half:n_ok:max(1, (n_ok - half) // 200)]
        r, g, _ = analysis.rdf(frames, np.tile(box[0].numpy(), (len(frames), 1, 1)), idx, idx, float(r_ref[-1]) + 1e-6, len(r_ref))
        pm, hm = analysis.first_peak(r, g)
        pg, hg = analysis.first_peak(r_ref, g_ref)
        summary["rdf_peak_pos_err_A"] = float(abs(pm - pg))
        summary["rdf_peak_height_rel_err"] = float(abs(hm - hg) / hg)
        plots.line_plot(os.path.join(args.out, "rdf.png"), [("ground truth", r_ref, g_ref), ("model", r, g)],
                        "r (Å)", "g(r)", "RDF (second half of the rollout)")
    lag = np.array(ref["vacf_lag_fs"])
    max_lag = min(len(lag), n_ok // 2)
    if max_lag > 5:
        c = analysis.vacf(v[half:n_ok] if n_ok - half > max_lag else v[:n_ok], max_lag)
        c = c / max(abs(float(c[0])), 1e-30)
        z_model, z_ref = first_zero(lag[:max_lag], c), first_zero(lag, np.array(ref["vacf"]))
        summary["vacf_first_zero_fs"] = {"model": z_model, "reference": z_ref}
        plots.line_plot(os.path.join(args.out, "vacf.png"),
                        [("ground truth", lag / 1000, ref["vacf"]), ("model", lag[:max_lag] / 1000, c)],
                        "t (ps)", "C(t) / C(0)", "Velocity autocorrelation", hline=0.0)
    if n_ok > 0:
        t_axis = np.arange(1, n_ok + 1) * dt / 1000
        plots.line_plot(os.path.join(args.out, "temperature.png"),
                        [("ground truth", t_axis, np.full(n_ok, ref["T_K"])), ("model", t_axis, temp)],
                        "rollout time (ps)", "T (K)", "Temperature (model only)")
    np.save(os.path.join(args.out, "positions.npy"), x[:n_ok])
    with open(os.path.join(args.out, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
