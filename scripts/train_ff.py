"""Train the force-field baseline (equitraj/forcefield.py) on the forces saved in the ground-truth HDF5 files.

    python scripts/train_ff.py --config configs/argon/FF_S0.yaml

Forces only (conservative by construction: F = -dE/dx). Keeps best.pt, the checkpoint with the lowest validation force RMSE.
Evaluate with scripts/evaluate.py (it integrates with velocity Verlet when the config has `kind: ff`).

Every `ckpt_every` steps (default: `eval_every`) the run writes a resumable ckpt.pt (model, optimizer, step,
best validation RMSE, RNG state); running the same command again continues from it unless --no-resume is given.
log.jsonl and done.json record step throughput and, on CUDA, the peak GPU memory.
"""

import argparse
import json
import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import h5py
import numpy as np
import torch
import yaml

from equitraj.forcefield import EquiFF
from equitraj.layers import ATTENTION_VERSION
from equitraj.train import capture_rng_state, restore_rng_state
from equitraj.units import NM_TO_A


def load_split(data_dir, ids):
    """Positions (n, N, 3) in Å and forces (n, N, 3) in kJ/mol/Å at the frames where forces were saved."""
    xs, fs = [], []
    for i in ids:
        with h5py.File(os.path.join(data_dir, f"traj_{i:03d}.h5"), "r") as f:
            every = int(f.attrs["force_every"]) // int(f.attrs["save_every"])
            force = f["forces"][:]
            xs.append(f["positions"][::every][: len(force)] * NM_TO_A)
            fs.append(force / NM_TO_A)
            box, elements = f["box"][0] * NM_TO_A, [e.decode() for e in f["elements"][:]]
    return np.concatenate(xs).astype(np.float32), np.concatenate(fs).astype(np.float32), box.astype(np.float32), elements


def _save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _peak_gpu_mem_mib(device):
    if device.type != "cuda":
        return None
    return torch.cuda.max_memory_allocated(device) / 2**20


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-resume", dest="no_resume", action="store_true",
                    help="start from scratch even when out_dir/ckpt.pt exists")
    args = ap.parse_args(argv)
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    with open(args.config, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    tc, out_dir = cfg["train"], cfg["out_dir"]
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.yaml"), "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh)
    device = torch.device(args.device)
    torch.manual_seed(cfg.get("seed", 0))
    with open(os.path.join(cfg["data_dir"], "config.yaml"), encoding="utf-8") as fh:
        split = yaml.safe_load(fh)["split"]
    x_tr, f_tr, box, elements = load_split(cfg["data_dir"], split["train"])
    x_va, f_va, _, _ = load_split(cfg["data_dir"], split["val"])
    types_names = sorted(set(elements))
    types = torch.tensor([types_names.index(e) for e in elements], device=device)
    box_t = torch.tensor(box, device=device)[None].expand(tc["batch_size"], 3, 3)

    model = EquiFF(n_types=len(types_names), **cfg["model"]).to(device)
    scale = float(np.sqrt((f_tr**2).mean()))
    model.force_scale.fill_(scale)
    n_params = sum(p.numel() for p in model.parameters())
    print(json.dumps({"n_params": n_params, "force_rms_kJ_mol_A": scale, "n_train": len(x_tr), "n_val": len(x_va)}), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc.get("weight_decay", 0.0))
    x_tr_t, f_tr_t = torch.from_numpy(x_tr), torch.from_numpy(f_tr)

    ckpt_path = os.path.join(out_dir, "ckpt.pt")
    start, best = 0, math.inf
    if not args.no_resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        start, best = int(ck["step"]), float(ck["best"])
        scale = float(model.force_scale.item())
        if ck.get("rng") is not None:
            restore_rng_state(ck["rng"])
        print(json.dumps({"resumed_from_step": start, "best_val_force_rmse": best}), flush=True)

    def lr_at(s):
        warm = tc.get("warmup", 1000)
        if s < warm:
            return tc["lr"] * (s + 1) / warm
        return tc["lr"] * 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, tc["steps"] - warm))))

    def val_rmse():
        model.eval()
        idx = np.linspace(0, len(x_va) - 1, tc.get("val_configs", 128)).astype(int)
        err = []
        for j in range(0, len(idx), tc["batch_size"]):
            b = idx[j:j + tc["batch_size"]]
            xb = torch.from_numpy(x_va[b]).to(device)
            pred = model.forces(xb, types, box_t[:len(b)])
            err.append(((pred - torch.from_numpy(f_va[b]).to(device)) ** 2).mean().item())
        model.train()
        return float(np.sqrt(np.mean(err)))

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def save_ckpt(step):
        _save({"model": model.state_dict(), "optimizer": opt.state_dict(), "step": step, "best": best, "cfg": cfg,
               "elements": types_names, "attention_version": ATTENTION_VERSION, "rng": capture_rng_state()},
              ckpt_path)

    eval_every = tc.get("eval_every", 2000)
    ckpt_every = tc.get("ckpt_every", eval_every)
    t0, running = time.time(), []
    train_s, interval_s, interval_steps = 0.0, 0.0, 0
    with open(os.path.join(out_dir, "log.jsonl"), "a", encoding="utf-8") as log:
        model.train()
        for step in range(start + 1, tc["steps"] + 1):
            t_step = time.perf_counter()
            idx = torch.randint(0, len(x_tr_t), (tc["batch_size"],))
            xb, fb = x_tr_t[idx].to(device), f_tr_t[idx].to(device)
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            pred = model.forces(xb, types, box_t, create_graph=True)
            loss = ((pred - fb) ** 2).mean() / scale**2
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc.get("grad_clip", 1.0))
            opt.step()
            running.append(loss.item())  # .item() synchronizes, so the step time below is complete
            dt_step = time.perf_counter() - t_step
            train_s += dt_step
            interval_s += dt_step
            interval_steps += 1
            if step % eval_every == 0 or step == tc["steps"]:
                rmse = val_rmse()
                steps_per_s = interval_steps / max(interval_s, 1e-9)
                rec = {"step": step, "train_loss": float(np.mean(running)), "val_force_rmse": rmse,
                       "val_force_rmse_rel": rmse / scale, "elapsed_h": (time.time() - t0) / 3600,
                       "steps_per_s": steps_per_s, "samples_per_s": steps_per_s * tc["batch_size"]}
                if device.type == "cuda":
                    sync()
                    rec["peak_gpu_mem_MiB"] = _peak_gpu_mem_mib(device)
                running, interval_s, interval_steps = [], 0.0, 0
                log.write(json.dumps(rec) + "\n")
                log.flush()
                print(json.dumps(rec), flush=True)
                if rmse < best:
                    best = rmse
                    _save({"model": model.state_dict(), "step": step, "cfg": cfg, "elements": types_names,
                           "attention_version": ATTENTION_VERSION},
                          os.path.join(out_dir, "best.pt"))
            if step % ckpt_every == 0 or step == tc["steps"]:
                save_ckpt(step)
    n_steps = max(0, tc["steps"] - start)
    steps_per_s = n_steps / train_s if train_s > 0 else None
    done = {"step": tc["steps"], "best_val_force_rmse": best, "hours": (time.time() - t0) / 3600,
            "resumed_from_step": start, "steps_this_session": n_steps, "steps_per_s": steps_per_s,
            "samples_per_s": None if steps_per_s is None else steps_per_s * tc["batch_size"],
            "peak_gpu_mem_MiB": _peak_gpu_mem_mib(device)}
    with open(os.path.join(out_dir, "done.json"), "w", encoding="utf-8") as fh:
        json.dump(done, fh)


if __name__ == "__main__":
    main()
