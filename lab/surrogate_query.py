"""Surrogate query: the lab agent asks WignerFlow for a cheap physics check.

A query is a small JSON dict (schema `wignerflow.surrogate_query/v1`). The reasoner
(YLM) sends either a `system` name or an `ouroboros-ocsr` `smiles` string; this module
validates it, maps supported SMILES without guessing, runs a model-only rollout from a
release checkpoint, and returns a JSON report (`wignerflow.surrogate_report/v1`) plus
short `[physics]` lines for `YLM`'s `lab.protocol_qa.build_prompt(..., physics_lines)`.
`run_batch_queries` packs multiple queries into one batched rollout and returns one
report (including `gate_verdict`) per query.

Only systems in REGISTRY are in domain. Today that is LJ argon (checkpoints/README.md).
Anything else returns status "unsupported". The report holds raw rollout numbers from
this run only. It is not a benchmark result.

    python -m lab.surrogate_query --query lab/fixtures/argon_query.json --dry-run
    python -m lab.surrogate_query --query lab/fixtures/argon_query.json --context
    python -m lab.surrogate_query --query lab/fixtures/ocsr_argon_query.json --context
"""

import argparse
import contextlib
import json
import math
import sys
import time
import weakref
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

QUERY_SCHEMA = "wignerflow.surrogate_query/v1"
REPORT_SCHEMA = "wignerflow.surrogate_report/v1"

# Facts copied from checkpoints/README.md; tests/test_lab_scale.py checks them against the file.
REGISTRY = {
    "argon": {
        "checkpoint": "checkpoints/argon_flow_v0.pt",
        "attention_version": "v0",
        "elements": ["Ar"],
        "n_atoms": 256,
        "stride_fs": 50.0,
        "source": "checkpoints/README.md",
    },
}

# Exact lookup from ouroboros-ocsr SMILES to a supported REGISTRY key. Never guess.
SMILES_TO_SYSTEM = {
    "[Ar]": "argon",
    "[18Ar]": "argon",
    "[36Ar]": "argon",
    "[40Ar]": "argon",
}

LIMITS = {"n_steps": (1, 10000), "sampling_steps": (1, 50)}
DEFAULTS = {"n_steps": 20, "sampling_steps": 10, "seed": 0, "device": "cpu"}
GATE_LIMITS = {"max_temp_rel_err": 0.15, "min_pair_distance_A": 2.5}
CAVEATS = [
    "model-only rollout: no thermostat, no force field",
    "trained on LJ argon only; not valid for other molecules",
    "short rollouts say little about long-time stability (see docs/STABILITY.md)",
]


def lookup_smiles(smiles):
    """Map an OCSR SMILES string to a supported REGISTRY system, or return None."""
    if not isinstance(smiles, str):
        return None
    return SMILES_TO_SYSTEM.get(smiles.strip())


def query_from_ocsr(record, **overrides):
    """Build a surrogate query dict from an ouroboros-ocsr row or molecule_context record."""
    if not isinstance(record, dict):
        raise ValueError("OCSR record must be a dict")
    smiles = (record.get("smiles") or record.get("pred") or record.get("prediction") or "").strip()
    out = {"schema": QUERY_SCHEMA, "smiles": smiles}
    out.update(overrides)
    return out


def validate_query(query):
    """Return a list of error strings. Empty list means the query is valid."""
    if not isinstance(query, dict):
        return ["query must be a JSON object"]
    errors = []
    allowed = {"schema", "system", "smiles", "n_steps", "sampling_steps", "seed", "device", "question", "t_min_K"}
    extra = sorted(set(query) - allowed)
    if extra:
        errors.append(f"unknown keys: {extra}")
    schema = query.get("schema")
    if schema is not None and schema != QUERY_SCHEMA:
        errors.append(f"schema must be '{QUERY_SCHEMA}'")
    has_system = "system" in query
    has_smiles = "smiles" in query
    system = query.get("system")
    smiles = query.get("smiles")
    if not has_system and not has_smiles:
        errors.append("system or smiles must be provided")
    if has_system and (not isinstance(system, str) or not system.strip()):
        errors.append("system must be a non-empty string")
    if has_smiles and (not isinstance(smiles, str) or not smiles.strip()):
        errors.append("smiles must be a non-empty string")
    if (
        has_system and isinstance(system, str) and system.strip()
        and has_smiles and isinstance(smiles, str) and smiles.strip()
    ):
        mapped = lookup_smiles(smiles)
        sys_key = system.strip().lower()
        if sys_key in REGISTRY and mapped != sys_key:
            errors.append(f"system '{system}' and smiles '{smiles}' do not match")
    for key, (lo, hi) in LIMITS.items():
        val = query.get(key, DEFAULTS[key])
        if isinstance(val, bool) or not isinstance(val, int) or not lo <= val <= hi:
            errors.append(f"{key} must be an int in [{lo}, {hi}]")
    seed = query.get("seed", 0)
    if isinstance(seed, bool) or not isinstance(seed, int):
        errors.append("seed must be an int")
    if query.get("device", "cpu") not in ("cpu", "cuda"):
        errors.append("device must be 'cpu' or 'cuda'")
    if "t_min_K" in query and query["t_min_K"] is not None:
        tm = query["t_min_K"]
        if isinstance(tm, bool) or not isinstance(tm, (int, float)) or not math.isfinite(float(tm)):
            errors.append("t_min_K must be a finite number or null")
    return errors


def plan_query(query):
    """Describe what run_query would do. Standard library only; never loads torch."""
    errors = validate_query(query)
    if errors:
        return {"schema": REPORT_SCHEMA, "status": "invalid", "errors": errors}
    q = {**DEFAULTS, **query}
    smiles = q.get("smiles").strip() if isinstance(q.get("smiles"), str) else None
    raw_system = q.get("system").strip() if isinstance(q.get("system"), str) else None

    if raw_system is not None:
        sys_key = raw_system.lower()
        entry = REGISTRY.get(sys_key)
        if entry is None:
            rep = {
                "schema": REPORT_SCHEMA,
                "status": "unsupported",
                "system": raw_system,
                "supported": sorted(REGISTRY),
                "reason": "no trained checkpoint for this system",
            }
            if smiles is not None:
                rep["smiles"] = smiles
            return rep
    else:
        mapped = lookup_smiles(smiles)
        if mapped is None:
            return {
                "schema": REPORT_SCHEMA,
                "status": "unsupported",
                "system": smiles,
                "smiles": smiles,
                "supported": sorted(REGISTRY),
                "supported_smiles": sorted(SMILES_TO_SYSTEM),
                "reason": "no trained checkpoint for this SMILES",
            }
        sys_key = mapped
        entry = REGISTRY[sys_key]

    ckpt = ROOT / entry["checkpoint"]
    planned = {
        "schema": REPORT_SCHEMA,
        "status": "planned",
        "system": sys_key,
        "checkpoint": entry["checkpoint"],
        "attention_version": entry["attention_version"],
        "checkpoint_present": ckpt.exists(),
        "n_atoms": entry["n_atoms"],
        "n_steps": q["n_steps"],
        "sampling_steps": q["sampling_steps"],
        "seed": q["seed"],
        "device": q["device"],
        "stride_fs": entry["stride_fs"],
        "simulated_ps": q["n_steps"] * entry["stride_fs"] / 1000.0,
    }
    if smiles is not None:
        planned["smiles"] = smiles
    return planned


@contextlib.contextmanager
def _float32_default():
    """Release checkpoints are float32. Guard against a caller that left float64 as the default."""
    import torch

    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


def load_release(path, device="cpu"):
    """Load a wignerflow-v0 release checkpoint (same format as scripts/demo.py)."""
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import torch
    from equitraj.layers import resolve_attention_version
    from equitraj.model import make_model

    if hasattr(torch.serialization, "add_safe_globals"):
        torch.serialization.add_safe_globals([slice])
    ck = torch.load(path, map_location="cpu", weights_only=True)
    if ck.get("format") != "wignerflow-v0":
        raise ValueError(f"{path} is not a WignerFlow v0 release checkpoint")
    attn_ver = resolve_attention_version(ck, source=path)
    model_cfg = {**ck["model_cfg"], "attention_version": attn_ver}
    with _float32_default():
        model = make_model(n_types=len(ck["elements"]), k=ck["k"], stride_fs=ck["stride_fs"], **model_cfg)
        model.load_state_dict(ck["model"])
    return model.to(device).eval(), ck


def _clean_float(val):
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _resolve_t_min(query, t_ref):
    if "t_min_K" in query:
        raw_tm = query["t_min_K"]
        return None if (raw_tm is None or float(raw_tm) <= 0.0) else float(raw_tm)
    return float(t_ref) / 3.0


def _build_gate_verdict(crashed_at_step, frames_used, n_steps, t_rel_err, min_dist):
    no_crash = crashed_at_step is None and frames_used == n_steps
    temp_ok = t_rel_err is not None and abs(t_rel_err) <= GATE_LIMITS["max_temp_rel_err"]
    sterics_ok = min_dist is not None and min_dist >= GATE_LIMITS["min_pair_distance_A"]
    return {
        "no_crash": bool(no_crash),
        "temperature_ok": bool(temp_ok),
        "sterics_ok": bool(sterics_ok),
        "passed": bool(no_crash and temp_ok and sterics_ok),
    }


def _make_predictor(model, *, device="cpu", sampling_steps=10, precision="fp32", fast=False, skin=1.5, copy_model=True):
    if fast or precision != "fp32":
        from equitraj.fast import FastRollout

        return FastRollout(
            model,
            sampling_steps=sampling_steps,
            precision=precision,
            neighbor="verlet",
            skin=skin,
            precompute_sh_cg=True,
            sliding_spatial_cache=True,
            copy_model=copy_model,
        )
    if str(device).startswith("cuda"):
        return model
    from equitraj.api import FrameSplitPredictor

    try:
        return FrameSplitPredictor(model)
    except ValueError:
        return model


class SurrogateBatchWorkspace:
    """Reusable pre-allocated state and telemetry buffers for zero-alloc batched surrogate queries.

    Eliminates per-step Python dict/list allocations, per-step `torch.cat` ring-buffer shifts,
    per-step host-device `.cpu()` synchronizations, redundant `copy.deepcopy(model)` calls, and
    per-step O(B * N^2) float64 pair-distance matrices under `torch.inference_mode()`.
    """

    def __init__(self):
        self._buf_shape = None
        self._buf_device = None
        self.x_ctx_f64 = None
        self.x_ctx_f32 = None
        self.v_ctx_f32 = None
        self.box_b_f32 = None
        self.box_b_f64 = None
        self.eps_buf = None
        self.noise_buf = None
        self.a_buf = None
        self.c_buf = None
        self.step_temp_f64 = None
        self.step_min_dist_f64 = None
        self.step_finite_bool = None
        self._static_key = None
        self.types_dev = None
        self.masses_f32 = None
        self.masses_f64 = None
        self.mass_w_f32 = None
        self.out_dx_std_bn = None
        self.out_v_std_bn = None
        self.inv_out_dx_std_bn = None
        self.inv_out_v_std_bn = None
        self._predictor_cache = {}
        self.last_telemetry = {}

    def get_predictor(self, model, *, device: str, sampling_steps: int, precision: str, skin: float, use_verlet_cache: bool):
        from equitraj.fast import FastRollout

        dev_str = str(device)
        neighbor_mode = "verlet" if use_verlet_cache else "brute"
        slide = bool(use_verlet_cache)
        key = (id(model), dev_str, precision, int(sampling_steps), float(skin), neighbor_mode, slide)
        entry = self._predictor_cache.get(key)
        if entry is not None:
            ref_m, pred = entry
            if ref_m() is model:
                return pred
        pred = FastRollout(
            model,
            sampling_steps=sampling_steps,
            precision=precision,
            neighbor=neighbor_mode,
            skin=float(skin),
            precompute_sh_cg=True,
            sliding_spatial_cache=slide,
            copy_model=False,
        )
        # Bound cache size while retaining active model instances via weakref
        if len(self._predictor_cache) >= 8:
            self._predictor_cache.clear()
        self._predictor_cache[key] = (weakref.ref(model), pred)
        return pred

    def ensure_capacity(self, *, b: int, k: int, n: int, max_steps: int, device, model, types, masses, has_box: bool):
        import torch

        dev = torch.device(device)
        inf_mode = torch.is_inference_mode_enabled()
        need_realloc = (
            self._buf_shape is None
            or self._buf_device != (dev, inf_mode)
            or b > self._buf_shape[0]
            or k != self._buf_shape[1]
            or n != self._buf_shape[2]
            or max_steps > self._buf_shape[3]
        )
        if need_realloc:
            b_cap = max(b, self._buf_shape[0] if (self._buf_shape and self._buf_device == (dev, inf_mode)) else b)
            t_cap = max(max_steps, self._buf_shape[3] if (self._buf_shape and self._buf_device == (dev, inf_mode)) else max_steps)
            self.x_ctx_f64 = torch.empty((b_cap, k, n, 3), dtype=torch.float64, device=dev)
            self.x_ctx_f32 = torch.empty((b_cap, k, n, 3), dtype=torch.float32, device=dev)
            self.v_ctx_f32 = torch.empty((b_cap, k, n, 3), dtype=torch.float32, device=dev)
            self.box_b_f32 = torch.empty((b_cap, 3, 3), dtype=torch.float32, device=dev)
            self.box_b_f64 = torch.empty((b_cap, 3, 3), dtype=torch.float64, device=dev)
            self.eps_buf = torch.empty((b_cap * n, 2, 3), dtype=torch.float32, device=dev)
            self.noise_buf = torch.empty((b_cap * n, 2, 3), dtype=torch.float32, device=dev)
            self.a_buf = torch.empty((b_cap, n, 3), dtype=torch.float32, device=dev)
            self.c_buf = torch.empty((b_cap, n, 3), dtype=torch.float32, device=dev)
            self.step_temp_f64 = torch.empty((t_cap, b_cap), dtype=torch.float64, device=dev)
            self.step_min_dist_f64 = torch.empty((t_cap, b_cap), dtype=torch.float64, device=dev)
            self.step_finite_bool = torch.empty((t_cap, b_cap), dtype=torch.bool, device=dev)
            self._buf_shape = (b_cap, k, n, t_cap)
            self._buf_device = (dev, inf_mode)
            self._static_key = None

        stat_key = (id(model), id(types), id(masses), b, n, dev, inf_mode, has_box)
        if self._static_key != stat_key:
            self.types_dev = types.to(dev)
            self.masses_f32 = masses.to(dev, torch.float32)
            self.masses_f64 = masses.to(dev, torch.float64)
            self.mass_w_f32 = self.masses_f32 / self.masses_f32.sum().clamp_min(1e-30)
            tb = self.types_dev.repeat(b)
            self.out_dx_std_bn = model.out_dx_std.to(dev, torch.float32)[tb][:, None]
            self.out_v_std_bn = model.out_v_std.to(dev, torch.float32)[tb][:, None]
            self.inv_out_dx_std_bn = 1.0 / self.out_dx_std_bn
            self.inv_out_v_std_bn = 1.0 / self.out_v_std_bn
            self._static_key = stat_key


_DEFAULT_SURROGATE_WORKSPACE = SurrogateBatchWorkspace()
_RELEASE_CKPT_CACHE = {}


def _format_summary_report(
    plan,
    ck,
    temp_seq_cpu,
    min_dist_seq_cpu,
    finite_seq_cpu,
    wall_s: float,
    batch_size: int,
    *,
    model=None,
    t_min=None,
):
    req_steps = int(plan["n_steps"])
    ref = ck["reference"]
    t_ref = float(ref["T_K"])
    t_max = 3.0 * t_ref
    attn_used = getattr(model, "attention_version", ck.get("attention_version", plan.get("attention_version")))

    crashed = None
    reason = None
    for s_idx in range(req_steps):
        if not bool(finite_seq_cpu[s_idx]):
            crashed = s_idx + 1
            reason = "nan"
            break
        d_s = float(min_dist_seq_cpu[s_idx])
        t_s = float(temp_seq_cpu[s_idx])
        if not (math.isfinite(d_s) and math.isfinite(t_s)):
            crashed = s_idx + 1
            reason = "nan"
            break
        if d_s < 0.5:
            crashed = s_idx + 1
            reason = "overlap"
            break
        if t_s > t_max:
            crashed = s_idx + 1
            reason = "temperature"
            break
        if t_min is not None and t_s < t_min:
            crashed = s_idx + 1
            reason = "frozen"
            break

    n_ok = req_steps if crashed is None else max(crashed - 1, 0)
    t_mean = None
    t_rel = None
    d_min = None
    if n_ok > 0:
        t_raw = _clean_float(float(temp_seq_cpu[:n_ok].mean().item()))
        d_raw = _clean_float(float(min_dist_seq_cpu[:n_ok].min().item()))
        if t_raw is not None:
            t_mean = t_raw
            t_rel = (t_mean - t_ref) / t_ref
        if d_raw is not None:
            d_min = d_raw
    gate = _build_gate_verdict(crashed, n_ok, req_steps, t_rel, d_min)
    return {
        **plan,
        "status": "ok",
        "attention_version": attn_used,
        "train_step": ck["train_step"],
        "batch_size": int(batch_size),
        "crashed_at_step": crashed,
        "crash_reason": reason,
        "frames_used": n_ok,
        "wall_s": float(wall_s),
        "T_ref_K": t_ref,
        "t_min_K": t_min,
        "t_max_K": t_max,
        "T_model_mean_K": t_mean,
        "T_rel_err": t_rel,
        "min_pair_distance_A": d_min,
        "gate_verdict": gate,
        "caveats": list(CAVEATS),
    }


def query_thermal_stability_batch(
    queries,
    model_and_ckpt=None,
    *,
    precision="fp32",
    skin=1.5,
    use_verlet_cache=True,
    workspace: SurrogateBatchWorkspace | None = None,
    include_precision_fields=False,
):
    """Zero-allocation batched robot-safety thermal stability surrogate query under `torch.inference_mode()`.

    Validates each query against `wignerflow.surrogate_query/v1`, groups compatible valid queries,
    executes multi-step rollouts in pre-allocated context buffers with `BatchedVerletSkinNeighborList`
    (`r_list = r_cutoff + skin`), and returns one `wignerflow.surrogate_report/v1` dict per query.
    """
    if not isinstance(queries, (list, tuple)):
        raise ValueError("queries must be a list of query dicts")
    if not queries:
        return []

    results = [None] * len(queries)
    groups = {}
    for idx, q in enumerate(queries):
        plan = plan_query(q)
        if plan["status"] != "planned":
            results[idx] = plan
            continue
        if model_and_ckpt is None and not plan["checkpoint_present"]:
            results[idx] = {**plan, "status": "error", "errors": ["checkpoint file missing"]}
            continue
        tm_spec = (
            ("set", None if (q["t_min_K"] is None or float(q["t_min_K"]) <= 0.0) else float(q["t_min_K"]))
            if "t_min_K" in q
            else ("auto", None)
        )
        key = (plan["checkpoint"], plan["device"], plan["sampling_steps"], tm_spec)
        groups.setdefault(key, []).append((idx, plan))

    if not groups:
        return results

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import torch
    from equitraj.rollout import min_pair_distance
    from equitraj.units import AMU_A2_PER_FS2_TO_KJ_PER_MOL, KB

    ws = _DEFAULT_SURROGATE_WORKSPACE if workspace is None else workspace
    total_rebuilds = 0
    total_calls = 0

    for (ckpt_rel, dev, samp_steps, tm_spec), items in groups.items():
        if dev == "cuda" and not torch.cuda.is_available():
            for idx, plan in items:
                results[idx] = {**plan, "status": "error", "errors": ["CUDA requested but not available"]}
            continue
        if model_and_ckpt is not None:
            model, ck = model_and_ckpt
            if next(model.parameters()).device != torch.device(dev):
                model = model.to(dev)
            model.eval()
        else:
            cache_key = (str(ROOT / ckpt_rel), dev)
            if cache_key not in _RELEASE_CKPT_CACHE:
                _RELEASE_CKPT_CACHE[cache_key] = load_release(ROOT / ckpt_rel, dev)
            model, ck = _RELEASE_CKPT_CACHE[cache_key]

        b = len(items)
        max_steps = max(int(p["n_steps"]) for _, p in items)
        demo, ref = ck["demo"], ck["reference"]
        t_ref = float(ref["T_K"])
        t_min = tm_spec[1] if tm_spec[0] == "set" else (t_ref / 3.0)
        k_ctx, n_atoms, _ = demo["pos"].shape
        has_box = demo["box"] is not None
        dof = max(1, 3 * n_atoms - 3)
        temp_scale = AMU_A2_PER_FS2_TO_KJ_PER_MOL / (dof * KB)

        t0 = time.perf_counter()
        with torch.inference_mode(), _float32_default():
            fast_pred = ws.get_predictor(
                model,
                device=dev,
                sampling_steps=samp_steps,
                precision=precision,
                skin=skin,
                use_verlet_cache=use_verlet_cache,
            )
            fast_pred.reset_caches()
            ws.ensure_capacity(
                b=b,
                k=k_ctx,
                n=n_atoms,
                max_steps=max_steps,
                device=dev,
                model=fast_pred.model,
                types=ck["types"],
                masses=ck["masses"],
                has_box=has_box,
            )

            x64 = ws.x_ctx_f64[:b]
            xf32 = ws.x_ctx_f32[:b]
            vf32 = ws.v_ctx_f32[:b]
            x64.copy_(demo["pos"][None].expand(b, k_ctx, n_atoms, 3))
            xf32.copy_(x64)
            vf32.copy_(demo["vel"][None].expand(b, k_ctx, n_atoms, 3))

            if has_box:
                box_f32 = ws.box_b_f32[:b]
                box_f64 = ws.box_b_f64[:b]
                box_f32.copy_(demo["box"][None].expand(b, 3, 3))
                box_f64.copy_(demo["box"][None].expand(b, 3, 3))
            else:
                box_f32 = None
                box_f64 = None

            gens = [torch.Generator(device=dev).manual_seed(int(p["seed"])) for _, p in items]
            eps = ws.eps_buf[: b * n_atoms]
            noise = ws.noise_buf[: b * n_atoms] if fast_pred.model.head_type == "flow" else None
            elem_scaling = fast_pred.model.target_scaling == "element_std"

            for s_idx in range(max_steps):
                if noise is not None:
                    for bi, g in enumerate(gens):
                        torch.randn(
                            (n_atoms, 2, 3),
                            generator=g,
                            dtype=torch.float32,
                            device=dev,
                            out=eps[bi * n_atoms : (bi + 1) * n_atoms],
                        )
                    if elem_scaling:
                        a = ws.a_buf[:b]
                        c = ws.c_buf[:b]
                        torch.mul(eps[:, 0], ws.out_dx_std_bn, out=a.view(b * n_atoms, 3))
                        torch.mul(eps[:, 1], ws.out_v_std_bn, out=c.view(b * n_atoms, 3))
                        com_a = torch.einsum("n,bnd->bd", ws.mass_w_f32, a)
                        com_c = torch.einsum("n,bnd->bd", ws.mass_w_f32, c)
                        a.sub_(com_a[:, None, :])
                        c.sub_(com_c[:, None, :])
                        torch.mul(a.view(b * n_atoms, 3), ws.inv_out_dx_std_bn, out=noise[:, 0])
                        torch.mul(c.view(b * n_atoms, 3), ws.inv_out_v_std_bn, out=noise[:, 1])
                    else:
                        from equitraj.model import remove_com

                        a, c = fast_pred.model.scale_up(eps, ws.types_dev, b, masses=ws.masses_f32)
                        noise = fast_pred.model.scale_down(
                            remove_com(a, ws.masses_f32),
                            remove_com(c, ws.masses_f32),
                            ws.types_dev,
                            masses=ws.masses_f32,
                        )

                trusted = fast_pred.sliding_spatial_cache and (s_idx > 0)
                dx, vn = fast_pred._predict_impl(
                    xf32, vf32, ws.types_dev, box_f32, ws.masses_f32,
                    noise=noise, n_steps=samp_steps, _trusted_slide=trusted,
                )

                # If s_idx > 0, _frontier_verlet was just updated on x64[:, -1] (previous step's x_new)!
                if s_idx > 0 and fast_pred._frontier_verlet is not None:
                    ws.step_min_dist_f64[s_idx - 1, :b].copy_(
                        fast_pred._frontier_verlet.min_pair_distance_f64(x64[:, -1], box_f64)
                    )

                for f_i in range(k_ctx - 1):
                    x64[:, f_i].copy_(x64[:, f_i + 1])
                    xf32[:, f_i].copy_(xf32[:, f_i + 1])
                    vf32[:, f_i].copy_(vf32[:, f_i + 1])
                torch.add(x64[:, -2] if k_ctx > 1 else x64[:, -1], dx.double(), out=x64[:, -1])
                xf32[:, -1].copy_(x64[:, -1])
                vf32[:, -1].copy_(vn)

                if fast_pred._frontier_verlet is None:
                    ws.step_min_dist_f64[s_idx, :b].copy_(min_pair_distance(x64[:, -1], box_f64))

                # Instantaneous kinetic temperature (float64) & finiteness check
                v_d = vn.double()
                ke_2 = torch.einsum("n,bnd->b", ws.masses_f64, v_d * v_d)
                ws.step_temp_f64[s_idx, :b].copy_(ke_2 * temp_scale)
                fin = torch.isfinite(x64[:, -1]).all(dim=(1, 2)) & torch.isfinite(vn).all(dim=(1, 2))
                ws.step_finite_bool[s_idx, :b].copy_(fin)

            if fast_pred._frontier_verlet is not None:
                # Validate Verlet skin on final frame x64[:, -1] and extract O(B * |E_list|) min_dist
                fast_pred._frontier_verlet.query_with_dist(xf32[:, -1], box_f32)
                ws.step_min_dist_f64[max_steps - 1, :b].copy_(
                    fast_pred._frontier_verlet.min_pair_distance_f64(x64[:, -1], box_f64)
                )

            if dev == "cuda":
                torch.cuda.synchronize()

            temp_cpu = ws.step_temp_f64[:max_steps, :b].cpu()
            min_d_cpu = ws.step_min_dist_f64[:max_steps, :b].cpu()
            fin_cpu = ws.step_finite_bool[:max_steps, :b].cpu()
            nl_stats = fast_pred.neighbor_stats()
            total_rebuilds += nl_stats["rebuilds"]
            total_calls += nl_stats["calls"]

        wall_s = time.perf_counter() - t0
        for batch_i, (orig_idx, plan) in enumerate(items):
            rep = _format_summary_report(
                plan,
                ck,
                temp_cpu[:, batch_i],
                min_d_cpu[:, batch_i],
                fin_cpu[:, batch_i],
                wall_s,
                batch_size=b,
                model=model,
                t_min=t_min,
            )
            if include_precision_fields or precision != "fp32":
                rep["requested_precision"] = precision
                rep["effective_precision"] = getattr(fast_pred, "effective_precision", precision)
            results[orig_idx] = rep

    ws.last_telemetry = {
        "rebuilds": int(total_rebuilds),
        "calls": int(total_calls),
        "rebuild_fraction": (total_rebuilds / total_calls) if total_calls > 0 else 0.0,
        "skip_fraction": ((total_calls - total_rebuilds) / total_calls) if total_calls > 0 else 0.0,
    }
    return results


def _format_rollout_report(plan, ck, positions_i, velocities_i, crash_i, crash_reason_i, wall_s, batch_size=1,
                           *, model=None, t_min=None):
    from equitraj.rollout import min_pair_distance, temperature

    req_steps = int(plan["n_steps"])
    crashed = None if (crash_i < 0 or crash_i > req_steps) else int(crash_i)
    reason = crash_reason_i if crashed is not None else None
    n_ok = min(req_steps, len(positions_i)) if crashed is None else max(crashed - 1, 0)
    x = positions_i[:n_ok]
    v = velocities_i[:n_ok]
    ref = ck["reference"]
    demo = ck["demo"]
    t_ref = float(ref["T_K"])
    attn_used = getattr(model, "attention_version", ck.get("attention_version", plan.get("attention_version")))
    t_mean = None
    t_rel = None
    d_min = None
    if n_ok > 0:
        t_raw = _clean_float(temperature(v, ck["masses"].cpu()).mean().item())
        d_boxes = None if demo["box"] is None else demo["box"].cpu()[None].expand(n_ok, 3, 3)
        d_raw = _clean_float(min_pair_distance(x.double(), d_boxes).min().item())
        if t_raw is not None:
            t_mean = t_raw
            t_rel = (t_mean - t_ref) / t_ref
        if d_raw is not None:
            d_min = d_raw
    gate = _build_gate_verdict(crashed, n_ok, req_steps, t_rel, d_min)
    return {
        **plan,
        "status": "ok",
        "attention_version": attn_used,
        "train_step": ck["train_step"],
        "batch_size": int(batch_size),
        "crashed_at_step": crashed,
        "crash_reason": reason,
        "frames_used": n_ok,
        "wall_s": float(wall_s),
        "T_ref_K": t_ref,
        "t_min_K": t_min,
        "t_max_K": 3.0 * t_ref,
        "T_model_mean_K": t_mean,
        "T_rel_err": t_rel,
        "min_pair_distance_A": d_min,
        "gate_verdict": gate,
        "caveats": list(CAVEATS),
    }


def run_query(query, model_and_ckpt=None, *, precision="fp32", fast=False):
    """Run a model-only rollout from the bundled start frames and return a JSON report."""
    if fast or precision != "fp32":
        return query_thermal_stability_batch(
            [query],
            model_and_ckpt=model_and_ckpt,
            precision=precision,
            include_precision_fields=True,
        )[0]
    plan = plan_query(query)
    if plan["status"] != "planned":
        return plan
    if model_and_ckpt is None and not plan["checkpoint_present"]:
        return {**plan, "status": "error", "errors": ["checkpoint file missing"]}
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import torch

    if plan["device"] == "cuda" and not torch.cuda.is_available():
        return {**plan, "status": "error", "errors": ["CUDA requested but not available"]}

    return query_thermal_stability_batch(
        [query],
        model_and_ckpt=model_and_ckpt,
        precision="fp32",
        include_precision_fields=False,
    )[0]


class _MultiSeedPredictor:
    """Wraps a predictor so each item in a batch draws from its own seeded Generator."""

    def __init__(self, base_predictor, model, generators):
        self.base = base_predictor
        self.model = model
        self.generators = generators

    def predict(self, pos, vel, types, box, masses, noise=None, n_steps=2):
        import torch
        from equitraj.model import remove_com

        if noise is None and self.model.head_type == "flow":
            b = len(self.generators)
            n = types.shape[0]
            eps_parts = [
                torch.randn(n, 2, 3, generator=g, dtype=vel.dtype, device=g.device).to(vel.device)
                for g in self.generators
            ]
            eps = torch.cat(eps_parts, dim=0)
            types_dev = types.to(vel.device)
            masses_dev = masses.to(vel.device)
            a, c = self.model.scale_up(eps, types_dev, b, masses=masses_dev)
            noise = self.model.scale_down(
                remove_com(a, masses_dev), remove_com(c, masses_dev), types_dev, masses=masses_dev
            )
        return self.base.predict(pos, vel, types, box, masses, noise=noise, n_steps=n_steps)


def run_batch_queries(queries, model_and_ckpt=None, *, precision="fp32", fast=False):
    """Pack valid queries into batched pad-free rollouts and return one report per query."""
    return query_thermal_stability_batch(
        queries,
        model_and_ckpt=model_and_ckpt,
        precision=precision,
        include_precision_fields=bool(fast or precision != "fp32"),
    )


def to_reasoner_context(report):
    """Short plain-text lines the reasoner can paste into its molecule context."""
    status = report.get("status")
    if status == "unsupported":
        return [f"[physics] no surrogate for '{report['system']}'; supported: {', '.join(report['supported'])}."]
    if status in ("invalid", "error"):
        return [f"[physics] query {status}: {'; '.join(report.get('errors', []))}"]
    if status == "planned":
        return [f"[physics] planned: {report['system']}, {report['n_steps']} steps "
                f"({report['simulated_ps']:g} ps), not run yet."]
    lines = [f"[physics] {report['system']}: {report['frames_used']} of {report['n_steps']} steps "
             f"({report['simulated_ps']:g} ps requested), checkpoint step {report['train_step']}."]
    if report["crashed_at_step"] is not None:
        lines.append(f"[physics] rollout crashed at step {report['crashed_at_step']} ({report['crash_reason']}).")
    if report["T_model_mean_K"] is not None:
        lines.append(f"[physics] mean T {report['T_model_mean_K']:.1f} K vs reference {report['T_ref_K']:.1f} K "
                     f"({100 * report['T_rel_err']:+.1f}%); closest pair {report['min_pair_distance_A']:.2f} A.")
    lines.append("[physics] caveats: " + "; ".join(report["caveats"]) + ".")
    return lines


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--query", required=True, help="path to a query JSON file (dict or list of dicts)")
    ap.add_argument("--dry-run", action="store_true", help="validate and plan only; do not load torch")
    ap.add_argument("--context", action="store_true", help="print reasoner context lines, not JSON")
    args = ap.parse_args(argv)
    payload = json.loads(Path(args.query).read_text(encoding="utf-8"))
    if isinstance(payload, list):
        reports = [plan_query(q) for q in payload] if args.dry_run else run_batch_queries(payload)
        if args.context:
            print("\n\n".join("\n".join(to_reasoner_context(r)) for r in reports))
        else:
            print(json.dumps(reports, indent=2, allow_nan=False))
        ok = all(r["status"] in ("planned", "ok", "unsupported") for r in reports)
        return 0 if ok else 1
    report = plan_query(payload) if args.dry_run else run_query(payload)
    print("\n".join(to_reasoner_context(report)) if args.context else json.dumps(report, indent=2, allow_nan=False))
    return 0 if report["status"] in ("planned", "ok", "unsupported") else 1


if __name__ == "__main__":
    sys.exit(main())
