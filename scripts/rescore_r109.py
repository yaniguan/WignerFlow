"""Re-score stored argon evaluations under the system-aware overlap rule of issue #109.

    python scripts/rescore_r109.py --dry_run                      # list the rows and their commands
    python scripts/rescore_r109.py --print > rescore.txt          # one command per line (Slurm array)
    python scripts/rescore_r109.py --emit rescore_manifest.json   # machine-readable manifest
    python scripts/rescore_r109.py --only B_S3a_seed1 --device cuda
    python scripts/rescore_r109.py --skip_existing --device cuda --gpus 0,1 --workers 2 \
        --status_table results/argon/RESCORE_R109_VERDICT_TABLE.md --update_results
    python scripts/rescore_r109.py --skip_existing --device cuda --shard 0/2

Walks <results_dir>/**/metrics.json written by scripts/evaluate.py and rebuilds the exact evaluate.py
arguments of each row: the stored command when the file has one (without --min_dist_A and --out),
otherwise the arguments reconstructed from the stored fields. Every row writes to <dir>_r109, with no
--min_dist_A, so the overlap threshold comes from the #109 rule. scripts/make_results.py renders a
<dir>_r109 result in place of <dir>.

Validation-set evaluations (eval_val, evalval_*), existing *_r109 results and the 1 x 50 step CPU smoke
test (cpu_1x50) are skipped. A row whose checkpoint file is missing is never executed; --ckpt_map
(a YAML mapping from row id, e.g. "B_S3a_seed3/eval", or run name, e.g. "B_S3a_seed3", to a checkpoint
path) points such rows at a checkpoint restored elsewhere.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import glob
import json
import os
import shlex
import subprocess
import sys
import threading
from pathlib import Path

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from equitraj.verdict import v0_status

EVALUATE = "scripts/evaluate.py"
SUFFIX = "_r109"
SKIP_EXACT = ("eval_val",)
SKIP_PREFIX = ("evalval_",)
SKIP_CONTAINS = ("cpu_1x50",)
STRIP_OPTIONS = ("--min_dist_A", "--out")


def skip_dir(name, suffix=SUFFIX):
    return (name in SKIP_EXACT or name.startswith(SKIP_PREFIX) or name.endswith(suffix)
            or any(s in name for s in SKIP_CONTAINS))


def _strip_options(args, options):
    """args without each option in `options` and its value (both `--opt value` and `--opt=value`)."""
    out, i = [], 0
    while i < len(args):
        a = args[i]
        if a in options:
            i += 2
            continue
        if any(a.startswith(opt + "=") for opt in options):
            i += 1
            continue
        out.append(a)
        i += 1
    return out


def _get_option(args, option):
    for i, a in enumerate(args):
        if a == option and i + 1 < len(args):
            return args[i + 1]
        if a.startswith(option + "="):
            return a.split("=", 1)[1]
    return None


def _set_option(args, option, value):
    return [*_strip_options(args, (option,)), option, str(value)]


def stored_args(command):
    """evaluate.py arguments of a stored command (the items after the evaluate.py script), or None."""
    if not command:
        return None
    for i, a in enumerate(command):
        if str(a).replace("\\", "/").endswith(EVALUATE) or Path(str(a)).name == "evaluate.py":
            return [str(x) for x in command[i + 1:]]
    return None


def reconstruct_args(m):
    """evaluate.py arguments rebuilt from the fields of a metrics.json without a stored command."""
    args = []
    if m.get("run") is not None:
        args += ["--run", str(m["run"])]
    if m.get("checkpoint") is not None:
        args += ["--ckpt", str(m["checkpoint"])]
    if m.get("data_dir"):
        args += ["--data_dir", str(m["data_dir"])]
    n_roll = int(m["n_rollouts"])
    if m.get("head") == "regression":  # deterministic: one seed per start
        starts, seeds = n_roll, 1
    else:
        seeds = max(1, int(m.get("seeds_per_start") or 1))
        starts = n_roll // seeds
    args += ["--steps", str(int(m["steps"])), "--starts", str(starts), "--seeds", str(seeds),
             "--sampling_steps", str(int(m.get("sampling_steps") or 10))]
    if m.get("split") not in (None, "test"):
        args += ["--split", str(m["split"])]
    precision = m.get("requested_precision")
    if precision not in (None, "fp32"):
        args += ["--precision", str(precision)]
    tau = m.get("thermostat_tau_fs") or 0.0
    if float(tau) > 0:
        args += ["--thermostat_tau_fs", f"{float(tau):g}"]
        if m.get("thermostat_target_source") == "cli" and m.get("thermostat_target_K") is not None:
            args += ["--thermostat_K", f"{float(m['thermostat_target_K']):g}"]
    ef = m.get("energy_filter")
    if isinstance(ef, dict) and ef.get("kind"):
        args += ["--energy_filter", str(ef["kind"])]
    if m.get("rotation_filter"):
        args.append("--rotation_filter")
    return args


def checkpoint_file(run, ckpt):
    """Checkpoint path as scripts/evaluate.py resolves it."""
    if ckpt is None:
        return None
    if run is None or os.path.isabs(ckpt) or os.path.isfile(ckpt):
        return ckpt
    return os.path.join(run, ckpt)


def _ckpt_override(ckpt_map, row_id, run):
    if not ckpt_map:
        return None
    if row_id in ckpt_map:
        return ckpt_map[row_id]
    run_name = None if run is None else Path(run).name
    return ckpt_map.get(run_name)


def dataset_mismatch(old, new):
    """Return a human-readable reason if old and new metrics used different reference datasets (issue #139)."""
    reasons = []
    old_dir, new_dir = old.get("data_dir"), new.get("data_dir")
    if old_dir and new_dir and old_dir != new_dir:
        reasons.append(f"data_dir {old_dir} -> {new_dir}")
    old_sha, new_sha = old.get("data_sha256"), new.get("data_sha256")
    if isinstance(old_sha, dict) and isinstance(new_sha, dict) and old_sha and new_sha and old_sha != new_sha:
        reasons.append("data_sha256 differs")
    t_old, t_new = old.get("T_ground_truth_K"), new.get("T_ground_truth_K")
    if t_old is not None and t_new is not None and abs(float(t_old) - float(t_new)) > 1.0:
        reasons.append(f"T_gt {float(t_old):.3f} -> {float(t_new):.3f} K")
    return "; ".join(reasons) if reasons else None


def parse_shard(spec):
    """Parse 'i/n' shard specification (0 <= i < n)."""
    parts = str(spec).split("/")
    if len(parts) != 2:
        raise ValueError(f"invalid --shard {spec!r}; expected I/N (e.g. 0/4)")
    idx, total = int(parts[0]), int(parts[1])
    if total < 1 or not (0 <= idx < total):
        raise ValueError(f"invalid --shard {spec!r}; need 0 <= I < N and N >= 1")
    return idx, total


def shard_rows(rows, shard_spec):
    """Partition rows across N shards with load balancing by rollout work (n_rollouts * steps)."""
    idx, total = parse_shard(shard_spec)
    if total == 1:
        return list(rows)
    # Greedy longest-processing-time-first assignment into `total` bins for balanced GPU shards.
    ordered = sorted(rows, key=lambda r: (-(int(r.get("n_rollouts", 1)) * int(r.get("steps", 1))), r["id"]))
    loads = [0] * total
    bins = [[] for _ in range(total)]
    for row in ordered:
        b = min(range(total), key=lambda k: loads[k])
        bins[b].append(row)
        loads[b] += int(row.get("n_rollouts", 1)) * int(row.get("steps", 1))
    return sorted(bins[idx], key=lambda r: r["id"])


def _fmt_verdict(m):
    if m is None:
        return "-"
    st = v0_status(m)
    if st is True:
        return "pass"
    if st is False:
        return "fail"
    if st is None:
        return "None"
    return str(st)


def _fmt_not_crashed(m):
    if m is None:
        return "-"
    st = m["stability"]
    crashed = int(st.get("crashed", 0))
    n_roll = int(m["n_rollouts"])
    base = f"{n_roll - crashed}/{n_roll}"
    if crashed > 0:
        reasons = st.get("crash_reasons")
        if isinstance(reasons, dict):
            r_str = ", ".join(f"{int(v)} {k}" for k, v in reasons.items() if v)
            if r_str:
                return f"{base} ({r_str})"
    return base


def render_status_table(results_dir="results/argon", suffix=SUFFIX):
    """Build a partial/complete markdown verdict table comparing base rows vs <dir><suffix> rows (#138)."""
    rows = build_manifest(results_dir, suffix=suffix)
    done = 0
    body = []
    for row in rows:
        with open(row["metrics"], encoding="utf-8") as fh:
            old = json.load(fh)
        new_path = os.path.join(row["out_dir"], "metrics.json")
        new = None
        if os.path.isfile(new_path):
            with open(new_path, encoding="utf-8") as fh:
                new = json.load(fh)
            done += 1
        old_thr = old["stability"].get("min_dist_A")
        new_thr = None if new is None else new["stability"].get("min_dist_A")
        dmins = [] if new is None else [d for d in (new["stability"].get("min_pair_distance_per_rollout") or []) if d is not None]
        min_d = f"{min(dmins):.3f}" if dmins else "-"
        t_old = old.get("T_ground_truth_K")
        t_new = None if new is None else new.get("T_ground_truth_K")
        mismatch = "-" if new is None else (dataset_mismatch(old, new) or "ok")
        status = "done" if new is not None else "pending"
        body.append(
            f"| {row['id']} | {status} | {_fmt_verdict(old)} | {_fmt_verdict(new)} | "
            f"{_fmt_not_crashed(old)} | {_fmt_not_crashed(new)} | "
            f"{'-' if old_thr is None else f'{old_thr:.3f}'} | {'-' if new_thr is None else f'{new_thr:.3f}'} | "
            f"{min_d} | {'-' if t_old is None else f'{t_old:.3f}'} | {'-' if t_new is None else f'{t_new:.3f}'} | {mismatch} |"
        )
    header = [
        f"# Argon #128 rescoring status ({done}/{len(rows)} rows complete)",
        "",
        "| row | status | old verdict | new verdict | old not crashed | new not crashed | old threshold A | new threshold A | min pair A | T_gt old | T_gt new | dataset |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    return "\n".join(header + body) + "\n"


def write_status_table(results_dir, out_path, suffix=SUFFIX):
    text = render_status_table(results_dir, suffix=suffix)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    tmp = str(out_path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, out_path)
    return out_path


def build_row(metrics_path, results_dir, *, ckpt_map=None, data_dir_override=None, device=None, suffix=SUFFIX,
              compile_model=False):
    with open(metrics_path, encoding="utf-8") as fh:
        m = json.load(fh)
    if "stability" not in m or "n_rollouts" not in m:
        return None  # not an evaluate.py metrics file (ground truth, multiseed summaries)
    if m.get("split", "test") not in (None, "test"):
        return None
    eval_dir = os.path.dirname(metrics_path)
    row_id = Path(os.path.relpath(eval_dir, results_dir)).as_posix()
    out_dir = eval_dir + suffix
    args = stored_args(m.get("command"))
    source = "stored command" if args is not None else "reconstructed"
    if args is None:
        args = reconstruct_args(m)
    args = _strip_options(args, STRIP_OPTIONS)
    run = _get_option(args, "--run")
    override = _ckpt_override(ckpt_map, row_id, run)
    if override is not None:
        args = _set_option(args, "--ckpt", override)
    if data_dir_override is not None:
        args = _set_option(args, "--data_dir", data_dir_override)
    if device is not None:
        args = _set_option(args, "--device", device)
    if compile_model and "--compile" not in args:
        args.append("--compile")
    args += ["--out", out_dir]
    ckpt = _get_option(args, "--ckpt") or "best.pt"
    ckpt_path = checkpoint_file(run, ckpt)
    return {"id": row_id, "metrics": metrics_path, "out_dir": out_dir, "source": source,
            "head": m.get("head"), "run": run, "ckpt": ckpt, "ckpt_file": ckpt_path,
            "ckpt_exists": bool(ckpt_path) and os.path.isfile(ckpt_path),
            "n_rollouts": int(m["n_rollouts"]), "steps": int(m["steps"]),
            "old_min_dist_A": m["stability"].get("min_dist_A"), "argv": args,
            "command": shlex.join(["python", EVALUATE, *args])}


def build_manifest(results_dir="results/argon", *, ckpt_map=None, data_dir_override=None, device=None, only=None,
                   skip_existing=False, suffix=SUFFIX, shard=None, compile_model=False):
    """Rows to re-score, sorted by metrics path (optionally load-balanced into --shard I/N)."""
    rows = []
    for path in sorted(glob.glob(os.path.join(results_dir, "**", "metrics.json"), recursive=True)):
        if skip_dir(Path(path).parent.name, suffix):
            continue
        row = build_row(path, results_dir, ckpt_map=ckpt_map, data_dir_override=data_dir_override,
                        device=device, suffix=suffix, compile_model=compile_model)
        if row is None:
            continue
        if only and only not in row["id"]:
            continue
        if skip_existing and os.path.isfile(os.path.join(row["out_dir"], "metrics.json")):
            continue
        rows.append(row)
    if shard is not None:
        rows = shard_rows(rows, shard)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--results_dir", default="results/argon")
    ap.add_argument("--ckpt_map", default=None, help="YAML mapping row id or run name -> checkpoint path")
    ap.add_argument("--data_dir_override", default=None, help="ground-truth data directory for every row")
    ap.add_argument("--device", default=None, help="evaluate.py --device for every row (default: as stored)")
    ap.add_argument("--only", default=None, help="keep rows whose id contains this substring")
    ap.add_argument("--skip_existing", action="store_true", help="skip rows whose <dir>_r109/metrics.json exists")
    ap.add_argument("--shard", default=None, help="load-balanced shard I/N across GPUs (e.g. 0/4)")
    ap.add_argument("--workers", type=int, default=None,
                    help="concurrent evaluation workers (default: len(--gpus) if given, else 1)")
    ap.add_argument("--gpus", default=None,
                    help="comma-separated GPU indices for workers (e.g. '0,1' or '0,0,1,1' for 2 rows/GPU)")
    ap.add_argument("--compile", action="store_true",
                    help="pass --compile to scripts/evaluate.py for FastRollout kernel fusion")
    ap.add_argument("--status_table", default=None,
                    help="write/update a markdown partial-progress table after each finished row")
    ap.add_argument("--update_results", action="store_true",
                    help="regenerate RESULTS.md atomically after each finished row")
    ap.add_argument("--emit", default=None, help="write the manifest to this JSON file")
    ap.add_argument("--print", dest="print_cmds", action="store_true",
                    help="print one shell command per line (for a Slurm array) instead of running")
    ap.add_argument("--dry_run", action="store_true", help="list the rows without running them")
    args = ap.parse_args(argv)

    ckpt_map = None
    if args.ckpt_map:
        with open(args.ckpt_map, encoding="utf-8") as fh:
            ckpt_map = yaml.safe_load(fh) or {}
        if not isinstance(ckpt_map, dict):
            ap.error("--ckpt_map must be a YAML mapping")
        ckpt_map = {str(k): str(v) for k, v in ckpt_map.items()}
    rows = build_manifest(args.results_dir, ckpt_map=ckpt_map, data_dir_override=args.data_dir_override,
                          device=args.device, only=args.only, skip_existing=args.skip_existing,
                          shard=args.shard, compile_model=args.compile)
    if args.emit:
        with open(args.emit, "w", encoding="utf-8") as fh:
            json.dump({"results_dir": args.results_dir, "suffix": SUFFIX, "rows": rows}, fh, indent=2)
    if args.print_cmds:
        for row in rows:
            print(row["command"])
    if args.dry_run:
        for row in rows:
            flag = "" if row["ckpt_exists"] else "  [checkpoint missing]"
            print(f"{row['id']} ({row['source']}){flag}\n    {row['command']}")
    if args.status_table and (args.emit or args.print_cmds or args.dry_run):
        write_status_table(args.results_dir, args.status_table)
    if args.emit or args.print_cmds or args.dry_run:
        return 0

    missing = [row for row in rows if not row["ckpt_exists"]]
    if missing:
        listing = "\n".join(f"  {row['id']}: {row['ckpt_file']}" for row in missing)
        print(f"refusing to run: checkpoint missing for {len(missing)} row(s)\n{listing}\n"
              "restore the checkpoints, map them with --ckpt_map, or select rows with --only", file=sys.stderr)
        return 2

    gpu_slots = [g.strip() for g in args.gpus.split(",") if g.strip()] if args.gpus else None
    workers = args.workers if args.workers is not None else (len(gpu_slots) if gpu_slots else 1)
    if workers < 1:
        ap.error("--workers must be >= 1")

    report_lock = threading.Lock()

    def _on_row_done():
        if not args.status_table and not args.update_results:
            return
        with report_lock:
            if args.status_table:
                write_status_table(args.results_dir, args.status_table)
            if args.update_results:
                import scripts.make_results as make_results  # noqa: PLC0415

                make_results.main(["--no_fig"])

    if workers == 1 and gpu_slots is None:
        for row in rows:
            print(f"[rescore] {row['id']}: {row['command']}", flush=True)
            subprocess.run([sys.executable, os.path.join(ROOT, EVALUATE), *row["argv"]], check=True)
            _on_row_done()
        return 0

    slot_pool = list(range(workers))
    slot_lock = threading.Lock()
    slot_sem = threading.Semaphore(workers)

    def _run_one(row):
        slot_sem.acquire()
        with slot_lock:
            slot = slot_pool.pop(0)
        try:
            env = os.environ.copy()
            gpu_tag = ""
            if gpu_slots:
                gpu_id = gpu_slots[slot % len(gpu_slots)]
                env["CUDA_VISIBLE_DEVICES"] = gpu_id
                gpu_tag = f" [GPU {gpu_id}]"
            print(f"[rescore{gpu_tag}] {row['id']}: {row['command']}", flush=True)
            subprocess.run([sys.executable, os.path.join(ROOT, EVALUATE), *row["argv"]], check=True, env=env)
            _on_row_done()
        finally:
            with slot_lock:
                slot_pool.append(slot)
            slot_sem.release()

    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run_one, row) for row in rows]
        for fut in as_completed(futs):
            fut.result()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
