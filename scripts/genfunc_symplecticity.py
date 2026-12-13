"""Symplecticity residual of the generating-function head vs an unconstrained regression map (issue #124).

    python scripts/genfunc_symplecticity.py --out results/bench/genfunc_symplecticity_cpu.json

CPU only, no training. Both maps use freshly initialized weights of the configs/argon/B_genfunc.yaml encoder
on a small FCC argon box at the training density (float64), so this checks the structure of the map,
not accuracy: max |JᵀΩJ - Ω| in mass-weighted coordinates (equitraj/genfunc.py), the total-momentum change
of one step and the fixed-point convergence counter.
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
    return {"v_std_A_per_fs": v_std, "dx_std_A": v_std * stride_fs,
            "out_v_std_A_per_fs": 0.1 * v_std, "out_dx_std_A": 0.1 * v_std * stride_fs}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", default="configs/argon/B_genfunc.yaml")
    ap.add_argument("--fcc_m", type=int, default=2, help="4 m^3 atoms (2 -> 32)")
    ap.add_argument("--cutoff", type=float, default=5.0,
                    help="encoder cutoff in Å; must be below half the box (5.78 Å for 32 atoms)")
    ap.add_argument("--n_iter", type=int, nargs="+", default=[3, 8])
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    torch.set_num_threads(args.threads)
    with open(args.config, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    stride_fs = 50.0 * cfg["stride_steps"] / 10
    pos, vel, box = fcc_argon_window(args.fcc_m, k=1, stride_fs=stride_fs, temp_k=TEMP_K)
    pos, vel, box = pos.double(), vel.double(), box.double()
    n = pos.shape[2]
    types, masses = torch.zeros(n, dtype=torch.long), torch.full((n,), AR_MASS, dtype=torch.float64)
    q, p = pos[0, -1], vel[0, -1] * AR_MASS
    rep = {"cpu": platform.processor() or platform.machine(), "threads": args.threads, "torch": torch.__version__,
           "config": args.config, "atoms": n, "box_A": float(box[0, 0, 0]), "temperature_K": TEMP_K,
           "stride_fs": stride_fs, "dtype": "float64",
           "note": "freshly initialized weights: structure of the map only, not accuracy", "maps": {}}

    model_cfg = {key: val for key, val in cfg["model"].items() if key not in ("arch", "n_iter")}
    model_cfg["cutoff"] = args.cutoff
    rep["cutoff_A"] = args.cutoff
    torch.manual_seed(0)
    gf = make_model(n_types=1, k=1, stride_fs=stride_fs, arch="genfunc", **model_cfg).double()
    rep["scales"] = _set_scales(gf, stride_fs)
    for n_iter in args.n_iter:
        gf.n_iter, gf.n_solves, gf.n_not_converged = n_iter, 0, 0
        t = time.perf_counter()
        res = symplecticity_residual(model_map(gf, types, box[0], masses), q, p, masses)
        wall = time.perf_counter() - t
        _, v_new = gf.predict(pos, vel, types, box, masses)
        dp = masses[:, None] * (v_new[0] - vel[0, -1])
        rep["maps"][f"genfunc_n_iter{n_iter}"] = {
            "symplecticity_residual": res, "wall_s": wall,
            "max_atom_momentum_change_amu_A_per_fs": float(dp.abs().max()),
            "total_momentum_change_amu_A_per_fs": float(dp.sum(0).abs().max()),
            "n_solves": gf.n_solves, "n_not_converged": gf.n_not_converged, "tol": gf.tol}
        print(n_iter, json.dumps(rep["maps"][f"genfunc_n_iter{n_iter}"]), flush=True)

    reg_cfg = {key: val for key, val in model_cfg.items() if key not in ("tol",)}
    torch.manual_seed(0)
    reg = make_model(n_types=1, k=1, stride_fs=stride_fs, head="regression", n_fusion=1, **reg_cfg).double().eval()
    _set_scales(reg, stride_fs)
    t = time.perf_counter()
    res = symplecticity_residual(model_map(reg, types, box[0], masses), q, p, masses)
    rep["maps"]["regression_k1"] = {"symplecticity_residual": res, "wall_s": time.perf_counter() - t,
                                    "model": "EquiTraj, head regression, k = 1, same encoder settings"}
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
