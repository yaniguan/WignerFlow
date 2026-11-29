"""Benchmark WignerFlow surrogate queries under an edge / single-24GB-GPU memory budget (#66).

Starts from a distilled student release checkpoint, exports an int8 edge package,
enforces a <= 24 GB CUDA per-process memory cap when running on larger datacenter GPUs
(e.g. NVIDIA L40S 48GB), measures single-query and batched-query latency + peak memory
across fp32, bf16, and int8, and verifies the surrogate physics gate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from equitraj.fast import export_int8_edge_checkpoint, load_int8_edge_checkpoint  # noqa: E402
from lab import surrogate_query as sq  # noqa: E402


def _sync(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _param_and_buffer_bytes(model: torch.nn.Module) -> int:
    total = sum(p.numel() * p.element_size() for p in model.parameters())
    total += sum(b.numel() * b.element_size() for b in model.buffers())
    return int(total)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True, help="distilled student release checkpoint (.pt)")
    ap.add_argument("--sampling-steps", type=int, default=2)
    ap.add_argument("--query-steps", type=int, default=20, help="rollout steps per interactive surrogate query")
    ap.add_argument("--gate-steps", type=int, default=1000, help="rollout steps for surrogate gate verification")
    ap.add_argument("--gate-seeds", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=15)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--vram-budget-gb", type=float, default=24.0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--int8-out", default=None, help="optional path to persist int8 edge checkpoint")
    ap.add_argument("--out", required=True, help="output JSON report path")
    args = ap.parse_args(argv)

    dev = torch.device(args.device)
    hw_meta = {"requested_device": args.device, "torch_version": torch.__version__}
    if dev.type == "cuda":
        dev_idx = 0 if dev.index is None else int(dev.index)
        props = torch.cuda.get_device_properties(dev_idx)
        total_gb = props.total_memory / (1024**3)
        frac = min(1.0, float(args.vram_budget_gb) / total_gb)
        torch.cuda.set_per_process_memory_fraction(frac, dev_idx)
        hw_meta.update({
            "physical_gpu": torch.cuda.get_device_name(dev_idx),
            "physical_vram_gib": round(total_gb, 2),
            "enforced_vram_budget_gib": round(total_gb * frac, 2),
            "memory_fraction_cap": round(frac, 6),
            "compute_capability": f"{props.major}.{props.minor}",
        })
    else:
        hw_meta["physical_gpu"] = "cpu"

    ckpt_path = Path(args.ckpt)
    fp32_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    fp32_size_mb = ckpt_path.stat().st_size / 1e6
    base_model, base_ck = sq.load_release(ckpt_path, str(dev))

    with tempfile.TemporaryDirectory() as tmpd:
        int8_path = Path(args.int8_out) if args.int8_out else (Path(tmpd) / "student_int8_edge.pt")
        export_int8_edge_checkpoint(ckpt_path, int8_path)
        int8_size_mb = int8_path.stat().st_size / 1e6
        int8_sha = hashlib.sha256(int8_path.read_bytes()).hexdigest()
        int8_model, int8_ck = load_int8_edge_checkpoint(int8_path, str(dev))

    modes = [
        ("fp32", (base_model, base_ck), "fp32"),
        ("bf16", (base_model, base_ck), "bf16"),
        ("int8", (int8_model, int8_ck), "int8"),
    ]

    results_by_mode = {}
    for mode_name, mc_pair, prec in modes:
        if dev.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)

        single_q = {
            "system": "argon",
            "n_steps": args.query_steps,
            "sampling_steps": args.sampling_steps,
            "seed": 0,
            "device": "cuda" if dev.type == "cuda" else "cpu",
        }
        # Warmup single query
        for w in range(args.warmup):
            _ = sq.run_query({**single_q, "seed": w}, model_and_ckpt=mc_pair, precision=prec, fast=True)
        _sync(dev)
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)

        lat_ms = []
        last_rep = None
        for r in range(args.repeats):
            _sync(dev)
            t0 = time.perf_counter()
            last_rep = sq.run_query({**single_q, "seed": r}, model_and_ckpt=mc_pair, precision=prec, fast=True)
            _sync(dev)
            lat_ms.append((time.perf_counter() - t0) * 1e3)
        single_peak_mb = (
            torch.cuda.max_memory_allocated(dev) / (1024**2) if dev.type == "cuda" else None
        )
        single_reserved_mb = (
            torch.cuda.max_memory_reserved(dev) / (1024**2) if dev.type == "cuda" else None
        )

        # Batched query benchmark
        batch_qs = [
            {
                "system": "argon",
                "n_steps": args.query_steps,
                "sampling_steps": args.sampling_steps,
                "seed": bi,
                "device": "cuda" if dev.type == "cuda" else "cpu",
            }
            for bi in range(args.batch_size)
        ]
        for _ in range(args.warmup):
            _ = sq.run_batch_queries(batch_qs, model_and_ckpt=mc_pair, precision=prec, fast=True)
        _sync(dev)
        if dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(dev)
        batch_lat_ms = []
        for _ in range(max(3, args.repeats // 2)):
            _sync(dev)
            t0 = time.perf_counter()
            _ = sq.run_batch_queries(batch_qs, model_and_ckpt=mc_pair, precision=prec, fast=True)
            _sync(dev)
            batch_lat_ms.append((time.perf_counter() - t0) * 1e3)
        batch_peak_mb = (
            torch.cuda.max_memory_allocated(dev) / (1024**2) if dev.type == "cuda" else None
        )

        # Multi-seed surrogate gate check at args.gate_steps
        gate_qs = [
            {
                "system": "argon",
                "n_steps": args.gate_steps,
                "sampling_steps": args.sampling_steps,
                "seed": s_idx,
                "device": "cuda" if dev.type == "cuda" else "cpu",
            }
            for s_idx in range(args.gate_seeds)
        ]
        gate_reps = sq.run_batch_queries(gate_qs, model_and_ckpt=mc_pair, precision=prec, fast=True)
        gate_passed = [bool(gr["gate_verdict"]["passed"]) for gr in gate_reps]
        t_rels = [gr["T_rel_err"] for gr in gate_reps if gr["T_rel_err"] is not None]
        min_dists = [gr["min_pair_distance_A"] for gr in gate_reps if gr["min_pair_distance_A"] is not None]

        # Compute-only FastRollout model memory footprint
        from equitraj.fast import FastRollout

        fr_tmp = FastRollout(mc_pair[0], sampling_steps=args.sampling_steps, precision=prec)
        mem_footprint_mb = _param_and_buffer_bytes(fr_tmp.model) / 1e6

        results_by_mode[mode_name] = {
            "requested_precision": prec,
            "effective_precision": last_rep.get("effective_precision", prec),
            "model_param_buffer_mb": round(mem_footprint_mb, 3),
            "single_query": {
                "n_steps": args.query_steps,
                "sampling_steps": args.sampling_steps,
                "latency_mean_ms": round(float(np.mean(lat_ms)), 3),
                "latency_p50_ms": round(float(np.percentile(lat_ms, 50)), 3),
                "latency_p95_ms": round(float(np.percentile(lat_ms, 95)), 3),
                "queries_per_s": round(1000.0 / float(np.mean(lat_ms)), 3),
                "steps_per_s": round(args.query_steps * 1000.0 / float(np.mean(lat_ms)), 3),
                "peak_allocated_mib": None if single_peak_mb is None else round(single_peak_mb, 2),
                "peak_reserved_mib": None if single_reserved_mb is None else round(single_reserved_mb, 2),
                "sample_context": sq.to_reasoner_context(last_rep),
            },
            "batched_queries": {
                "batch_size": args.batch_size,
                "n_steps": args.query_steps,
                "batch_latency_mean_ms": round(float(np.mean(batch_lat_ms)), 3),
                "effective_ms_per_query": round(float(np.mean(batch_lat_ms)) / args.batch_size, 3),
                "queries_per_s": round(args.batch_size * 1000.0 / float(np.mean(batch_lat_ms)), 3),
                "peak_allocated_mib": None if batch_peak_mb is None else round(batch_peak_mb, 2),
            },
            "surrogate_gate": {
                "n_seeds": args.gate_seeds,
                "n_steps": args.gate_steps,
                "simulated_ps": args.gate_steps * float(base_ck["stride_fs"]) / 1000.0,
                "pass_count": int(sum(gate_passed)),
                "all_passed": bool(all(gate_passed)),
                "mean_abs_T_rel_err": round(float(np.mean(np.abs(t_rels))), 5) if t_rels else None,
                "worst_min_pair_distance_A": round(float(np.min(min_dists)), 4) if min_dists else None,
            },
        }

    summary = {
        "schema": "wignerflow.edge_query_benchmark/v1",
        "hardware": hw_meta,
        "student_checkpoint": {
            "path": os.path.basename(str(ckpt_path)),
            "fp32_sha256": fp32_sha,
            "fp32_file_mb": round(fp32_size_mb, 3),
            "int8_edge_sha256": int8_sha,
            "int8_edge_file_mb": round(int8_size_mb, 3),
            "compression_ratio": round(fp32_size_mb / max(int8_size_mb, 1e-9), 3),
            "sampling_steps": args.sampling_steps,
            "attention_version": getattr(base_model, "attention_version", None),
            "train_step": int(base_ck["train_step"]),
        },
        "modes": results_by_mode,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
