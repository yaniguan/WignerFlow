"""Equivariant vs plain vs rotation-augmented plain argon models (issue #125).

    # write the sweep configs (3 seeds x 3 arms x the n5 and full settings)
    python scripts/plain_vs_equi.py configs --seeds 1 2 3 --settings n5 full --out configs/argon/plain_vs_equi
    # after training + scripts/evaluate.py on every run: seed statistics and the success / kill verdict
    python scripts/plain_vs_equi.py compare \
        --equi 'results/argon/B_S3a_seed*/eval_r109/metrics.json' \
        --plain_aug 'results/argon/B_plain_aug_seed*/eval_r109/metrics.json' \
        --plain 'results/argon/B_plain_seed*/eval_r109/metrics.json' \
        --bench results/bench/plain_vs_equi_gpu.json \
        --out results/argon/plain_vs_equi/base.json
    # latency and built-in symmetry benchmark on CPU or CUDA (fresh weights, no training)
    python scripts/plain_vs_equi.py bench --device cpu --out results/bench/plain_vs_equi_cpu.json
    python scripts/plain_vs_equi.py bench --device cuda --batch 15 --reps 50 --out results/bench/plain_vs_equi_gpu.json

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
from equitraj.fast import FastRollout
from equitraj.model import EquiTraj, make_model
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


def _load(patterns):
    if isinstance(patterns, str):
        patterns = [patterns]
    paths = []
    for pat in patterns:
        matched = sorted(glob.glob(pat))
        if matched:
            paths.extend(matched)
        elif os.path.isfile(pat):
            paths.append(pat)
    paths = sorted(dict.fromkeys(paths))
    if not paths:
        raise SystemExit(f"no metrics.json matches {patterns}")
    out = []
    for p in paths:
        with open(p, encoding="utf-8") as fh:
            out.append(json.load(fh))
    return out, paths


def _bench_speed_from_json(path):
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    arms = data.get("arms") or {}
    batch = int(data.get("batch", 1))
    equi_lat = (arms.get("equi") or {}).get("latency")
    plain_lat = (arms.get("plain") or {}).get("latency")
    if not isinstance(equi_lat, dict) or not isinstance(plain_lat, dict):
        raise SystemExit(f"bench file {path} missing numeric latency dicts for equi/plain")
    eq_s = equi_lat.get("s_per_step_per_rollout")
    if eq_s is None:
        eq_s = float(equi_lat["wall_s_median"]) / max(1, batch)
    pl_s = plain_lat.get("s_per_step_per_rollout")
    if pl_s is None:
        pl_s = float(plain_lat["wall_s_median"]) / max(1, batch)
    return {
        "equi_s_per_step": float(eq_s),
        "plain_s_per_step": float(pl_s),
        "device": data.get("device", "cpu"),
        "device_name": data.get("device_name") or data.get("cpu"),
        "path": "eager",
        "bench_file": path,
    }


def cmd_compare(args):
    equi, equi_p = _load(args.equi)
    aug, aug_p = _load(args.plain_aug)
    plain, plain_p = _load(args.plain) if args.plain else (None, [])
    if len(equi) < args.min_seeds:
        raise SystemExit(f"equi has {len(equi)} seed(s), fewer than --min_seeds {args.min_seeds}")
    if len(aug) < args.min_seeds:
        raise SystemExit(f"plain_aug has {len(aug)} seed(s), fewer than --min_seeds {args.min_seeds}")
    if plain is not None and len(plain) < args.min_seeds:
        raise SystemExit(f"plain has {len(plain)} seed(s), fewer than --min_seeds {args.min_seeds}")
    bench_speed = _bench_speed_from_json(args.bench) if args.bench else None
    rep = compare_arms(
        equi, aug, plain,
        n_boot=args.n_boot,
        allow_mixed=args.allow_mixed,
        labels={"equi": equi_p, "plain_aug": aug_p, "plain": plain_p},
        bench_speed=bench_speed,
    )
    rep["inputs"] = {"equi": equi_p, "plain_aug": aug_p, "plain": plain_p}
    text = json.dumps(rep, indent=2)
    print(text)
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    return rep


def _sync(device):
    if device is not None and device.type == "cuda":
        torch.cuda.synchronize(device)


def _timed(fn, reps, warmup=1, batch=1, device=None, path="eager"):
    for _ in range(max(1, warmup)):
        fn()
    _sync(device)
    if device is not None and device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    wall, cpu = [], []
    for _ in range(reps):
        _sync(device)
        t, c = time.perf_counter(), time.process_time()
        fn()
        _sync(device)
        wall.append(time.perf_counter() - t)
        cpu.append(time.process_time() - c)
    wall_med = float(np.median(wall))
    out = {
        "n": int(reps),
        "warmup": int(warmup),
        "batch": int(batch),
        "path": path,
        "wall_s_median": wall_med,
        "cpu_s_median": float(np.median(cpu)),
        "s_per_step_per_rollout": wall_med / max(1, int(batch)),
    }
    if device is not None and device.type == "cuda":
        out["peak_memory_mb"] = float(torch.cuda.max_memory_allocated(device) / 1e6)
    return out


def cmd_bench(args):
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA requested for bench but torch.cuda.is_available() is False")
    if device.type == "cpu":
        torch.set_num_threads(args.threads)
    batch = args.batch if args.batch is not None else (15 if device.type == "cuda" else 1)
    warmup = args.warmup if args.warmup is not None else (5 if device.type == "cuda" else 1)
    reps = args.reps if args.reps is not None else (50 if device.type == "cuda" else 3)

    pos1, vel1, box1 = fcc_argon_window(args.fcc_m)
    n = pos1.shape[2]
    types = torch.zeros(n, dtype=torch.long, device=device)
    masses = torch.full((n,), AR_MASS, device=device)
    pos1, vel1, box1 = pos1.to(device), vel1.to(device), box1.to(device)
    pos = pos1.expand(batch, -1, -1, -1).contiguous()
    vel = vel1.expand(batch, -1, -1, -1).contiguous()
    box = box1.expand(batch, -1, -1).contiguous()
    rot = random_orthogonal(1, reflections=True, generator=torch.Generator().manual_seed(1),
                            dtype=torch.float32).to(device)
    device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else (
        platform.processor() or platform.machine()
    )
    rep = {
        "device": device.type,
        "device_name": device_name,
        "cpu": platform.processor() or platform.machine(),
        "threads": args.threads if device.type == "cpu" else None,
        "torch": torch.__version__,
        "atoms": n,
        "batch": batch,
        "sampling_steps": args.sampling_steps,
        "warmup": warmup,
        "reps": reps,
        "rotation_det": float(torch.linalg.det(rot[0].double().cpu())),
        "note": "freshly initialized weights: cost and built-in symmetry only, not accuracy; "
                "latency is always eager-vs-eager on the same device",
        "arms": {},
    }
    seen = set()
    for arm, pattern in ARMS.items():
        path = os.path.join(args.base_dir, pattern.format(seed=1) + ".yaml")
        with open(path, encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)
        key = json.dumps(cfg["model"], sort_keys=True)
        torch.manual_seed(0)
        model = make_model(
            n_types=1, k=cfg["k"], stride_fs=50.0 * cfg["stride_steps"] / 10, **cfg["model"]
        ).to(device).eval()
        err = equivariance_error(
            model, pos1, vel1, types, box1, masses, rot, n_steps=args.sampling_steps,
            generator=torch.Generator(device=device).manual_seed(2),
        )
        with torch.no_grad():
            dx, _ = model.predict(pos1, vel1, types, box1, masses, n_steps=args.sampling_steps)
        row = {
            "config": path,
            "n_params": n_params(model),
            "augment_o3": bool(cfg["train"].get("augment_o3", False)),
            "rotation_error_dx_A": err["dx_A"],
            "rotation_error_v_A_per_fs": err["v_A_per_fs"],
            "max_abs_dx_A": float(dx.abs().max()),
            "path": "eager",
        }
        if key in seen:  # plain_aug has the same network as plain; only training differs
            row["latency"] = "same network as plain"
        else:
            with torch.no_grad():
                row["latency"] = _timed(
                    lambda: model.predict(pos, vel, types, box, masses, n_steps=args.sampling_steps),  # noqa: B023
                    reps=reps, warmup=warmup, batch=batch, device=device, path="eager",
                )
                if args.fast and isinstance(model, EquiTraj) and getattr(model, "supports_fast_rollout", True):
                    fast_pred = FastRollout(model, precision="fp32", compile=False)
                    row["latency_fast"] = _timed(
                        lambda: fast_pred.predict(pos, vel, types, box, masses, n_steps=args.sampling_steps),  # noqa: B023
                        reps=reps, warmup=warmup, batch=batch, device=device, path="fast",
                    )
                if arm != "equi":
                    filt = RandomRotationPredictor(model, generator=torch.Generator(device=device).manual_seed(3))
                    row["latency_rotation_filter"] = _timed(
                        lambda: filt.predict(pos, vel, types, box, masses, n_steps=args.sampling_steps),  # noqa: B023
                        reps=reps, warmup=warmup, batch=batch, device=device, path="eager",
                    )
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
    p.add_argument("--equi", nargs="+", required=True)
    p.add_argument("--plain_aug", nargs="+", required=True)
    p.add_argument("--plain", nargs="+", default=None)
    p.add_argument("--min_seeds", type=int, default=5)
    p.add_argument("--bench", default=None, help="plain_vs_equi.py bench JSON for same-device eager speed clause")
    p.add_argument("--allow_mixed", action="store_true")
    p.add_argument("--n_boot", type=int, default=10000)
    p.add_argument("--out", default=None)
    b = sub.add_parser("bench")
    b.add_argument("--base_dir", default="configs/argon")
    b.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    b.add_argument("--fcc_m", type=int, default=4, help="4 m^3 atoms (4 -> 256, the training size)")
    b.add_argument("--batch", type=int, default=None, help="batch size (default 15 on cuda, 1 on cpu)")
    b.add_argument("--sampling_steps", type=int, default=10)
    b.add_argument("--warmup", type=int, default=None, help="warmup reps (default 5 on cuda, 1 on cpu)")
    b.add_argument("--reps", type=int, default=None, help="timed reps (default 50 on cuda, 3 on cpu)")
    b.add_argument("--fast", action="store_true", help="also time FastRollout for EquiTraj (plain remains eager)")
    b.add_argument("--threads", type=int, default=1)
    b.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    return {"configs": cmd_configs, "compare": cmd_compare, "bench": cmd_bench}[args.cmd](args)


if __name__ == "__main__":
    main()
