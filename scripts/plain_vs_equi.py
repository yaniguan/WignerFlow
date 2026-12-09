"""Equivariant vs plain vs rotation-augmented plain argon models (issue #125).

    # write the sweep configs (3 seeds x 3 arms x the n5 and full settings)
    python scripts/plain_vs_equi.py configs --seeds 1 2 3 --settings n5 full --out configs/argon/plain_vs_equi
    # after training + scripts/evaluate.py on every run: seed statistics and the success / kill verdict
    python scripts/plain_vs_equi.py compare --equi 'results/argon/plain_vs_equi/equi_n5_seed*/eval/metrics.json' \
        --plain_aug 'results/argon/plain_vs_equi/plain_aug_n5_seed*/eval/metrics.json' \
        --plain 'results/argon/plain_vs_equi/plain_n5_seed*/eval/metrics.json' --out results/argon/plain_vs_equi/n5.json
    # CPU only, no training: parameter counts, rotation error and per-step cost of the three architectures
    python scripts/plain_vs_equi.py bench --out results/bench/plain_vs_equi_cpu.json

The bench uses freshly initialized weights on a 256-atom FCC argon box, so it measures cost and built-in
symmetry only, not accuracy.
"""

import argparse
import glob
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

from equitraj.augment import RandomRotationPredictor, equivariance_error, n_params, random_orthogonal
from equitraj.model import make_model
from equitraj.symmetry_study import ARMS, SETTINGS, compare_arms, make_sweep_configs

AR_MASS = 39.948
AR_DENSITY_G_CM3 = 1.374
AMU_PER_A3_TO_G_CM3 = 1.66053907
KB_AMU = 0.83144626e-4  # kB in amu A^2 fs^-2 K^-1


def fcc_argon_window(m=4, k=3, stride_fs=50.0, temp_k=95.0, seed=0):
    """(1, k, 4 m^3, 3) coasting context frames on an FCC lattice at the training density, and the box."""
    n = 4 * m ** 3
    side = (n * AR_MASS * AMU_PER_A3_TO_G_CM3 / AR_DENSITY_G_CM3) ** (1 / 3)
    base = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]])
    cells = np.array([[i, j, kk] for i in range(m) for j in range(m) for kk in range(m)])
    x = (cells[:, None, :] + base[None]).reshape(-1, 3) * side / m
    rng = np.random.default_rng(seed)
    v = rng.normal(0, np.sqrt(KB_AMU * temp_k / AR_MASS), (n, 3))
    v -= v.mean(0)
    pos = np.stack([x - (k - 1 - f) * stride_fs * v for f in range(k)])
    to = lambda a: torch.as_tensor(a, dtype=torch.float32)[None]  # noqa: E731
    return to(pos), to(np.stack([v] * k)), to(np.eye(3) * side)


def cmd_configs(args):
    base = {}
    for arm, pattern in ARMS.items():
        for seed in args.seeds:
            path = os.path.join(args.base_dir, pattern.format(seed=seed) + ".yaml")
            with open(path, encoding="utf-8") as fh:
                base[(arm, seed)] = yaml.safe_load(fh)
    os.makedirs(args.out, exist_ok=True)
    for name, cfg in make_sweep_configs(base, args.settings).items():
        with open(os.path.join(args.out, name + ".yaml"), "w", encoding="utf-8") as fh:
            yaml.safe_dump(cfg, fh, sort_keys=False)
        print(os.path.join(args.out, name + ".yaml"))


def _load(pattern):
    paths = sorted(glob.glob(pattern))
    if not paths:
        raise SystemExit(f"no metrics.json matches {pattern}")
    out = []
    for p in paths:
        with open(p, encoding="utf-8") as fh:
            out.append(json.load(fh))
    return out, paths


def cmd_compare(args):
    equi, equi_p = _load(args.equi)
    aug, aug_p = _load(args.plain_aug)
    plain, plain_p = _load(args.plain) if args.plain else (None, [])
    rep = compare_arms(equi, aug, plain, n_boot=args.n_boot)
    rep["inputs"] = {"equi": equi_p, "plain_aug": aug_p, "plain": plain_p}
    text = json.dumps(rep, indent=2)
    print(text)
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")


def _timed(fn, reps):
    fn()  # warm up
    wall, cpu = [], []
    for _ in range(reps):
        t, c = time.perf_counter(), time.process_time()
        fn()
        wall.append(time.perf_counter() - t)
        cpu.append(time.process_time() - c)
    return {"n": reps, "wall_s_median": float(np.median(wall)), "cpu_s_median": float(np.median(cpu))}


def cmd_bench(args):
    torch.set_num_threads(args.threads)
    pos, vel, box = fcc_argon_window(args.fcc_m)
    n = pos.shape[2]
    types, masses = torch.zeros(n, dtype=torch.long), torch.full((n,), AR_MASS)
    rot = random_orthogonal(1, reflections=True, generator=torch.Generator().manual_seed(1), dtype=torch.float32)
    rep = {"cpu": platform.processor() or platform.machine(), "threads": args.threads, "torch": torch.__version__,
           "atoms": n, "sampling_steps": args.sampling_steps, "reps": args.reps,
           "rotation_det": float(torch.linalg.det(rot[0].double())),
           "note": "freshly initialized weights: cost and built-in symmetry only, not accuracy", "arms": {}}
    seen = set()
    for arm, pattern in ARMS.items():
        path = os.path.join(args.base_dir, pattern.format(seed=1) + ".yaml")
        with open(path, encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)
        key = json.dumps(cfg["model"], sort_keys=True)
        torch.manual_seed(0)
        model = make_model(n_types=1, k=cfg["k"], stride_fs=50.0 * cfg["stride_steps"] / 10, **cfg["model"]).eval()
        err = equivariance_error(model, pos, vel, types, box, masses, rot, n_steps=args.sampling_steps,
                                 generator=torch.Generator().manual_seed(2))
        with torch.no_grad():
            dx, _ = model.predict(pos, vel, types, box, masses, n_steps=args.sampling_steps)
        row = {"config": path, "n_params": n_params(model), "augment_o3": bool(cfg["train"].get("augment_o3", False)),
               "rotation_error_dx_A": err["dx_A"], "rotation_error_v_A_per_fs": err["v_A_per_fs"],
               "max_abs_dx_A": float(dx.abs().max())}
        if key in seen:  # plain_aug has the same network as plain; only training differs
            row["latency"] = "same network as plain"
        else:
            with torch.no_grad():
                row["latency"] = _timed(lambda: model.predict(pos, vel, types, box, masses,  # noqa: B023
                                                              n_steps=args.sampling_steps), args.reps)
                if arm != "equi":
                    filt = RandomRotationPredictor(model, generator=torch.Generator().manual_seed(3))
                    row["latency_rotation_filter"] = _timed(
                        lambda: filt.predict(pos, vel, types, box, masses, n_steps=args.sampling_steps),  # noqa: B023
                        args.reps)
        seen.add(key)
        rep["arms"][arm] = row
        print(arm, json.dumps(row), flush=True)
    text = json.dumps(rep, indent=2)
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("configs")
    c.add_argument("--base_dir", default="configs/argon")
    c.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    c.add_argument("--settings", nargs="+", default=["n5", "full"], choices=SETTINGS)
    c.add_argument("--out", default="configs/argon/plain_vs_equi")
    p = sub.add_parser("compare")
    p.add_argument("--equi", required=True)
    p.add_argument("--plain_aug", required=True)
    p.add_argument("--plain", default=None)
    p.add_argument("--n_boot", type=int, default=10000)
    p.add_argument("--out", default=None)
    b = sub.add_parser("bench")
    b.add_argument("--base_dir", default="configs/argon")
    b.add_argument("--fcc_m", type=int, default=4, help="4 m^3 atoms (4 -> 256, the training size)")
    b.add_argument("--sampling_steps", type=int, default=10)
    b.add_argument("--reps", type=int, default=3)
    b.add_argument("--threads", type=int, default=1)
    b.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    return {"configs": cmd_configs, "compare": cmd_compare, "bench": cmd_bench}[args.cmd](args)


if __name__ == "__main__":
    main()
