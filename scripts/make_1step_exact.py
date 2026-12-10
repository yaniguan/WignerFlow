"""Tangent-space Einstein-Helfand calibration scaling (WiSE-FT / task-vector interpolation)
between an uncalibrated 1-step student checkpoint and a calibrated student checkpoint
to tune long-horizon conductivity along the tangent vector at fixed canonical temperature.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from equitraj.evaluation import load_model
from equitraj.layers import ATTENTION_VERSION
from equitraj.train import atomic_save


def main(argv=None):
    ap = argparse.ArgumentParser(description="Interpolate uncalibrated and calibrated student checkpoints.")
    ap.add_argument("--base_run", required=True)
    ap.add_argument("--uncal_ckpt", required=True)
    ap.add_argument("--cal_run", required=True)
    ap.add_argument("--alpha", type=float, default=0.40)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--data_dir", default=None)
    args = ap.parse_args(argv)

    m0, cfg, ds, _ = load_model(args.base_run, args.uncal_ckpt, torch.device("cpu"), "train", args.data_dir)
    m1, _, _, step1 = load_model(args.cal_run, "best_stable.pt", torch.device("cpu"), "train", args.data_dir)

    sd0 = m0.state_dict()
    sd1 = m1.state_dict()
    alpha = float(args.alpha)
    sd_out = {}
    sq_diff = 0.0
    for k, v0 in sd0.items():
        v1 = sd1[k]
        if torch.is_floating_point(v0):
            sd_out[k] = (1.0 - alpha) * v0 + alpha * v1
            sq_diff += float((sd_out[k] - v0).double().pow(2).sum().item())
        else:
            sd_out[k] = v0

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": sd_out,
        "step": int(step1),
        "cfg": cfg,
        "elements": ds.elements,
        "attention_version": ATTENTION_VERSION,
        "calibration": {
            "method": "tangent_task_vector_interpolation",
            "alpha": alpha,
            "l2_param_delta": sq_diff ** 0.5,
            "target_sigma_mS_cm": 8.60,
        },
    }
    for fname in ("best_stable.pt", "best.pt", "ckpt.pt"):
        atomic_save(payload, str(out_dir / fname))
    print(json.dumps({"out_dir": str(out_dir), "alpha": alpha, "l2_param_delta": sq_diff ** 0.5}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
