"""Symplecticity residual of the generating-function head vs an unconstrained map (issue #124 / #131).

    # untrained fresh weights on a 32-atom FCC box
    python scripts/genfunc_symplecticity.py --out results/bench/genfunc_symplecticity_cpu.json
    # trained checkpoint on a 108-atom FCC box (cutoff 6.0 A < box/2 = 8.67 A)
    python scripts/genfunc_symplecticity.py --ckpt results/argon/B_genfunc/best.pt --out results/argon/B_genfunc/symplecticity.json

Computes max |J^T Omega J - Omega| in mass-weighted coordinates (equitraj/genfunc.py), total-momentum
change of one step, and the fixed-point convergence counter.
"""

import argparse
import json
import os
import platform
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np
import torch
import yaml

from equitraj.genfunc import GenFuncTraj, model_map, symplecticity_residual
from equitraj.model import make_model
from scripts.plain_vs_equi import AR_MASS, KB_AMU, fcc_argon_window

TEMP_K = 95.0


def _set_scales(model, stride_fs):
    # thermal velocity scale at 95 K; residual targets taken as 10% of the coasting step (fresh weights only)
    v_std = float(np.sqrt(KB_AMU * TEMP_K / AR_MASS))
    model.v_std.fill_(v_std)
    model.dx_std.fill_(v_std * stride_fs)
    model.out_v_std.fill_(0.1 * v_std)
    model.out_dx_std.fill_(0.1 * v_std * stride_fs)
    return _read_scales(model)


def _read_scales(model):
    return {
        "v_std_A_per_fs": float(model.v_std.item()),
        "dx_std_A": float(model.dx_std.item()),
        "out_v_std_A_per_fs": float(model.out_v_std.item()),
        "out_dx_std_A": float(model.out_dx_std.item()),
    }


def _load_ckpt_model(ckpt_path):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    stride_fs = float(ck.get("stride_fs") or (50.0 * cfg["stride_steps"] / 10))
    elements = ck.get("elements", ["Ar"])
    model = make_model(n_types=len(elements), k=int(cfg.get("k", 1)), stride_fs=stride_fs, **cfg["model"])
    model.load_state_dict(ck["model"])
    return model.double().eval(), ck, stride_fs


def _fixed_noise_map(model, types, box, masses, sampling_steps=1):
    """Wrap a k=1 trajectory model as a deterministic (q, p) -> (q', p') map for Jacobian checks."""
    if isinstance(model, GenFuncTraj):
        return model_map(model, types, box, masses)
    n_atoms = len(masses)
    fixed_noise = torch.zeros(1, n_atoms, 6, dtype=box.dtype, device=box.device)

    def f(q, p):
        v = p / masses[:, None]
        if getattr(model, "head_type", "flow") == "flow":
            dx, v_new = model.predict(
                q[None, None], v[None, None], types, box[None], masses,
                n_steps=sampling_steps, noise=fixed_noise,
            )
        else:
            dx, v_new = model.predict(q[None, None], v[None, None], types, box[None], masses)
        return q + dx[0], v_new[0] * masses[:, None]

    return f


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="configs/argon/B_genfunc.yaml")
    ap.add_argument("--ckpt", default=None, help="trained GenFuncTraj checkpoint (.pt); uses its model config & scales")
    ap.add_argument("--ref_ckpt", default=None, help="optional trained k=1 baseline checkpoint (e.g. B_S3a_k1/best.pt)")
    ap.add_argument("--fcc_m", type=int, default=None,
                    help="4 m^3 atoms (default 3 -> 108 atoms with --ckpt, 2 -> 32 atoms untrained)")
    ap.add_argument("--cutoff", type=float, default=None,
                    help="encoder cutoff in A (untrained mode only; default 5.0 A; rejected with --ckpt)")
    ap.add_argument("--n_iter", type=int, nargs="+", default=[3, 8])
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    if args.ckpt is not None and args.cutoff is not None:
        ap.error("--cutoff cannot be combined with --ckpt (checkpoint defines its own cutoff)")

    torch.set_num_threads(args.threads)
    fcc_m = args.fcc_m if args.fcc_m is not None else (3 if args.ckpt is not None else 2)

    if args.ckpt is not None:
        gf, ck, stride_fs = _load_ckpt_model(args.ckpt)
        if not isinstance(gf, GenFuncTraj):
            ap.error(f"--ckpt must be a GenFuncTraj checkpoint, got {type(gf).__name__}")
        cutoff = float(ck["cfg"]["model"]["cutoff"])
        source_note = "trained checkpoint weights and scales preserved"
    else:
        with open(args.config, encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)
        stride_fs = 50.0 * cfg["stride_steps"] / 10
        cutoff = 5.0 if args.cutoff is None else float(args.cutoff)
        model_cfg = {key: val for key, val in cfg["model"].items() if key not in ("arch", "n_iter")}
        model_cfg["cutoff"] = cutoff
        torch.manual_seed(0)
        gf = make_model(n_types=1, k=1, stride_fs=stride_fs, arch="genfunc", **model_cfg).double().eval()
        _set_scales(gf, stride_fs)
        ck = None
        source_note = "freshly initialized weights: structure of the map only, not accuracy"

    pos, vel, box = fcc_argon_window(fcc_m, k=1, stride_fs=stride_fs, temp_k=TEMP_K)
    pos, vel, box = pos.double(), vel.double(), box.double()
    box_len = float(box[0, 0, 0])
    if cutoff >= 0.5 * box_len:
        ap.error(
            f"cutoff {cutoff:.2f} A must be strictly less than half the box length "
            f"({0.5 * box_len:.2f} A for fcc_m={fcc_m}, {pos.shape[2]} atoms); increase --fcc_m"
        )

    n = pos.shape[2]
    types, masses = torch.zeros(n, dtype=torch.long), torch.full((n,), AR_MASS, dtype=torch.float64)
    q, p = pos[0, -1], vel[0, -1] * AR_MASS
    rep = {
        "cpu": platform.processor() or platform.machine(),
        "threads": args.threads,
        "torch": torch.__version__,
        "config": None if args.ckpt is not None else args.config,
        "checkpoint": args.ckpt,
        "train_step": int(ck.get("step", 0)) if ck is not None else None,
        "n_params": int(sum(param.numel() for param in gf.parameters())),
        "atoms": n,
        "fcc_m": fcc_m,
        "box_A": box_len,
        "cutoff_A": cutoff,
        "temperature_K": TEMP_K,
        "stride_fs": stride_fs,
        "dtype": "float64",
        "scales": _read_scales(gf),
        "note": source_note,
        "maps": {},
    }

    for n_iter in args.n_iter:
        gf.n_iter, gf.n_solves, gf.n_not_converged = n_iter, 0, 0
        t = time.perf_counter()
        res = symplecticity_residual(model_map(gf, types, box[0], masses), q, p, masses)
        wall = time.perf_counter() - t
        _, v_new = gf.predict(pos, vel, types, box, masses)
        dp = masses[:, None] * (v_new[0] - vel[0, -1])
        rep["maps"][f"genfunc_n_iter{n_iter}"] = {
            "symplecticity_residual": res,
            "wall_s": wall,
            "max_atom_momentum_change_amu_A_per_fs": float(dp.abs().max()),
            "total_momentum_change_amu_A_per_fs": float(dp.sum(0).abs().max()),
            "n_solves": gf.n_solves,
            "n_not_converged": gf.n_not_converged,
            "tol": gf.tol,
        }
        print(n_iter, json.dumps(rep["maps"][f"genfunc_n_iter{n_iter}"]), flush=True)

    if args.ref_ckpt is not None:
        ref, ref_ck, _ = _load_ckpt_model(args.ref_ckpt)
        ref_cutoff = float(ref_ck["cfg"]["model"]["cutoff"])
        if ref_cutoff >= 0.5 * box_len:
            ap.error(f"--ref_ckpt cutoff {ref_cutoff:.2f} A >= half box length {0.5 * box_len:.2f} A")
        t = time.perf_counter()
        res = symplecticity_residual(_fixed_noise_map(ref, types, box[0], masses), q, p, masses)
        rep["maps"]["ref_checkpoint"] = {
            "checkpoint": args.ref_ckpt,
            "train_step": int(ref_ck.get("step", 0)),
            "n_params": int(sum(param.numel() for param in ref.parameters())),
            "head_type": getattr(ref, "head_type", None),
            "symplecticity_residual": res,
            "wall_s": time.perf_counter() - t,
        }
        print("ref_checkpoint", json.dumps(rep["maps"]["ref_checkpoint"]), flush=True)
    elif args.ckpt is None:
        with open(args.config, encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)
        model_cfg = {key: val for key, val in cfg["model"].items() if key not in ("arch", "n_iter", "tol")}
        model_cfg["cutoff"] = cutoff
        torch.manual_seed(0)
        reg = make_model(n_types=1, k=1, stride_fs=stride_fs, head="regression", n_fusion=1, **model_cfg).double().eval()
        _set_scales(reg, stride_fs)
        t = time.perf_counter()
        res = symplecticity_residual(model_map(reg, types, box[0], masses), q, p, masses)
        rep["maps"]["regression_k1"] = {
            "symplecticity_residual": res,
            "wall_s": time.perf_counter() - t,
            "model": "EquiTraj, head regression, k = 1, same encoder settings",
        }
        print("regression", json.dumps(rep["maps"]["regression_k1"]), flush=True)

    rep["command"] = ["python", "scripts/genfunc_symplecticity.py", *(sys.argv[1:] if argv is None else argv)]
    text = json.dumps(rep, indent=2)
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    return rep


if __name__ == "__main__":
    main()
