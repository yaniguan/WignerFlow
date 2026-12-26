"""Opt-in inference acceleration and low-precision (bf16 / fp8 / int8) edge export.

The supplied model is never mutated. Equivariance-critical paths (Wigner-D edge
rotations, spherical harmonics, EquivariantLinear channel mixing, SO(2) m>0
maps, and float64 coordinate accumulation) retain floating-point fidelity.
"""
import copy
from contextlib import nullcontext
from pathlib import Path
import warnings

import torch
import torch.nn as nn

from equitraj import so3
from equitraj.layers import cached_radial_cutoff
from equitraj.neighbors import VerletList, brute_force, cell_list
from equitraj.verlet_cache import BatchedVerletSkinNeighborList, VerletSkinNeighborList


class Int8DynamicLinear(nn.Module):
    """Per-channel int8 weight + per-row dynamic int8 activation linear layer (CPU & CUDA).

    Used strictly on O(3)-invariant scalar (l=0 / m=0) linear sublayers so exact
    3D rotational and reflection equivariance is preserved at the float32 floor.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.register_buffer("weight_int8", torch.zeros((self.out_features, self.in_features), dtype=torch.int8))
        self.register_buffer("weight_scale", torch.ones((self.out_features,), dtype=torch.float32))
        if bias:
            self.register_buffer("bias", torch.zeros((self.out_features,), dtype=torch.float32))
        else:
            self.register_buffer("bias", None)

    @classmethod
    def from_linear(cls, linear: nn.Linear) -> "Int8DynamicLinear":
        has_bias = linear.bias is not None
        mod = cls(linear.in_features, linear.out_features, bias=has_bias).to(linear.weight.device)
        w = linear.weight.detach().float()
        w_scale = w.abs().amax(dim=1).clamp_min(1e-12) / 127.0
        w_q = torch.clamp(torch.round(w / w_scale[:, None]), -127.0, 127.0).to(torch.int8)
        mod.weight_int8.copy_(w_q)
        mod.weight_scale.copy_(w_scale)
        if has_bias:
            mod.bias.copy_(linear.bias.detach().float())
        return mod

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        orig_dtype = x.dtype
        if x.numel() == 0:
            out = x.new_zeros(*orig_shape[:-1], self.out_features)
            return out if self.bias is None else out + self.bias.to(out.dtype)
        with torch.autocast(device_type=x.device.type, enabled=False):
            xf = x.float().reshape(-1, self.in_features)
            x_scale = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 127.0
            x_q = torch.clamp(torch.round(xf / x_scale), -127.0, 127.0)
            m_rows = x_q.shape[0]
            if (
                x.is_cuda
                and hasattr(torch, "_int_mm")
                and m_rows > 16
                and self.in_features >= 16
                and self.in_features % 8 == 0
                and self.out_features % 8 == 0
            ):
                acc_i32 = torch._int_mm(x_q.to(torch.int8).contiguous(), self.weight_int8.t())
                out = acc_i32.float() * (x_scale * self.weight_scale[None, :])
            else:
                out = (x_q @ self.weight_int8.float().t()) * (x_scale * self.weight_scale[None, :])
            if self.bias is not None:
                out = out + self.bias[None, :]
        return out.reshape(*orig_shape[:-1], self.out_features).to(orig_dtype)


def _replace_mlp_linears_int8(mlp_mod: nn.Module) -> int:
    count = 0
    if hasattr(mlp_mod, "net") and isinstance(mlp_mod.net, nn.Sequential):
        for idx, layer in enumerate(mlp_mod.net):
            if isinstance(layer, nn.Linear):
                mlp_mod.net[idx] = Int8DynamicLinear.from_linear(layer)
                count += 1
    return count


def _replace_block_invariant_linears_int8(blk: nn.Module) -> int:
    count = 0
    attn = getattr(blk, "attn", None)
    if attn is not None:
        count += _replace_mlp_linears_int8(attn.radial)
        count += _replace_mlp_linears_int8(attn.logits)
        if isinstance(attn.so2_1.lin_m0, nn.Linear):
            attn.so2_1.lin_m0 = Int8DynamicLinear.from_linear(attn.so2_1.lin_m0)
            count += 1
        if isinstance(attn.so2_2.lin_m0, nn.Linear):
            attn.so2_2.lin_m0 = Int8DynamicLinear.from_linear(attn.so2_2.lin_m0)
            count += 1
        if getattr(attn.gate, "gates", None) is not None and isinstance(attn.gate.gates, nn.Linear):
            attn.gate.gates = Int8DynamicLinear.from_linear(attn.gate.gates)
            count += 1
    ff = getattr(blk, "ff", None)
    if ff is not None and getattr(ff.gate, "gates", None) is not None and isinstance(ff.gate.gates, nn.Linear):
        ff.gate.gates = Int8DynamicLinear.from_linear(ff.gate.gates)
        count += 1
    return count


def quantize_invariant_linears_int8(model: nn.Module) -> nn.Module:
    """Convert O(3)-invariant scalar/m=0 Linear layers in-place to Int8DynamicLinear."""
    for attr in ("scalar_in", "edge_radial", "charge_in", "stride_in"):
        sub = getattr(model, attr, None)
        if sub is not None:
            _replace_mlp_linears_int8(sub)
    if isinstance(getattr(model, "edge_type", None), nn.Linear):
        model.edge_type = Int8DynamicLinear.from_linear(model.edge_type)
    for stage_name in ("spatial", "fusion"):
        for blk in getattr(model, stage_name, ()):
            _replace_block_invariant_linears_int8(blk)
    temporal = getattr(model, "temporal", None)
    if temporal is not None:
        for t_attr in ("query", "key"):
            if isinstance(getattr(temporal, t_attr, None), nn.Linear):
                setattr(temporal, t_attr, Int8DynamicLinear.from_linear(getattr(temporal, t_attr)))
    denoiser = getattr(model, "denoiser", None)
    if denoiser is not None:
        _replace_mlp_linears_int8(denoiser.scalar_in)
        for blk in denoiser.blocks:
            _replace_block_invariant_linears_int8(blk)
    return model


def export_int8_edge_checkpoint(ckpt_path, out_path):
    """Export a compact int8-weight WignerFlow edge checkpoint (< 2.5 MB for B_S3a).

    Stores 2D weight tensors as symmetric per-row int8 + fp32 scales on disk so edge
    deployment packages shrink ~3.5-4x; load_int8_edge_checkpoint restores the model
    with Int8DynamicLinear on invariant paths and linear FP32 weights on equivariant paths.
    """
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck["model"]
    q_tensors = {}
    q_scales = {}
    fp_tensors = {}
    for k, v in sd.items():
        t = v.detach().cpu()
        if t.is_floating_point() and t.ndim == 2 and t.numel() >= 64:
            tf = t.float()
            scale = tf.abs().amax(dim=1).clamp_min(1e-12) / 127.0
            tq = torch.clamp(torch.round(tf / scale[:, None]), -127.0, 127.0).to(torch.int8)
            q_tensors[k] = tq
            q_scales[k] = scale.half()
        else:
            fp_tensors[k] = t.float() if t.is_floating_point() else t
    edge_ck = {k: v for k, v in ck.items() if k != "model"}
    edge_ck["edge_quantization"] = {
        "scheme": "symmetric_per_row_int8_weights_plus_dynamic_int8_invariant_activations",
        "quantized_tensors": q_tensors,
        "quantized_scales_fp16": q_scales,
        "float_tensors": fp_tensors,
    }
    edge_ck["format"] = "wignerflow-v0-int8-edge"
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(edge_ck, out_path)
    return out_path


def load_int8_edge_checkpoint(path, device="cpu"):
    """Load an exported wignerflow-v0-int8-edge checkpoint with Int8DynamicLinear active."""
    from equitraj.layers import resolve_attention_version
    from equitraj.model import make_model

    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("format") != "wignerflow-v0-int8-edge":
        raise ValueError(f"{path} is not a wignerflow-v0-int8-edge checkpoint")
    eq = ck["edge_quantization"]
    sd = dict(eq["float_tensors"])
    for k, tq in eq["quantized_tensors"].items():
        sc = eq["quantized_scales_fp16"][k].float()
        sd[k] = tq.float() * sc[:, None]
    attn_ver = resolve_attention_version(ck, source=path)
    raw_cfg = dict(ck["model_cfg"] if "model_cfg" in ck else ck["cfg"]["model"])
    raw_cfg["attention_version"] = attn_ver
    k_ctx = int(ck["k"] if "k" in ck else ck["cfg"]["k"])
    stride_fs = float(ck.get("stride_fs", 50.0))
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    try:
        model = make_model(n_types=len(ck["elements"]), k=k_ctx, stride_fs=stride_fs, **raw_cfg)
        model.load_state_dict(sd)
        quantize_invariant_linears_int8(model)
    finally:
        torch.set_default_dtype(prev)
    restored_ck = {k: v for k, v in ck.items() if k != "edge_quantization"}
    restored_ck["format"] = "wignerflow-v0"
    restored_ck["model"] = sd
    return model.to(device).eval(), restored_ck


FAST_HEAD_TYPES = frozenset({"flow", "regression"})


class FastRollout:
    """Batch replicas as (R,k,N,3), sharing weights but not neighbour caches.

    predict returns physical (dx, velocity); rollout returns saved CPU frames and
    final device contexts. This compute-only rollout does not perform stability
    monitoring: use equitraj.rollout.rollout for production validation.
    CUDA graphs capture only fixed-shape model work, not neighbour construction.
    """

    def __init__(
        self,
        model,
        *,
        sampling_steps=10,
        precision="fp32",
        neighbor="verlet",
        skin=1.0,
        rebuild_every=None,
        compile=False,
        compile_mode="reduce-overhead",
        cuda_graphs=False,
        edge_capacity=None,
        sampler="euler",
        precompute_sh_cg=True,
        sliding_spatial_cache=False,
        copy_model=True,
    ):
        from equitraj.model import EquiTraj  # noqa: PLC0415

        head_type = getattr(model, "head_type", None)
        if (not isinstance(model, EquiTraj) or head_type not in FAST_HEAD_TYPES
                or not getattr(model, "supports_fast_rollout", True)):
            raise ValueError(
                f"FastRollout supports equivariant EquiTraj models with head_type in {sorted(FAST_HEAD_TYPES)}; "
                f"got {type(model).__name__} with head_type={head_type!r}"
            )
        if precision not in {"fp32", "bf16", "fp8", "int8"} or sampling_steps < 1:
            raise ValueError("invalid precision or sampling_steps")
        if sampler not in {"euler", "heun"}:
            raise ValueError("sampler must be euler or heun")
        if neighbor not in {"brute", "cell", "verlet"}:
            raise ValueError("neighbor must be brute, cell or verlet")
        if compile_mode not in {"default", "reduce-overhead", "max-autotune"}:
            raise ValueError("invalid compile mode")
        need_copy = bool(copy_model) or precision in {"int8", "fp8"}
        self.model = (copy.deepcopy(model).float().eval() if need_copy else model.float().eval())
        self.sampling_steps, self.precision, self.sampler = sampling_steps, precision, sampler
        self.neighbor, self.skin, self.rebuild_every = neighbor, skin, rebuild_every
        if cuda_graphs and getattr(self.model, "geometry_aware", False):
            warnings.warn("CUDA graphs incompatible with geometry_aware=True; using eager", RuntimeWarning)
            cuda_graphs = False
        self.cuda_graphs, self.edge_capacity = cuda_graphs, edge_capacity
        self.precompute_sh_cg = bool(precompute_sh_cg)
        self.sliding_spatial_cache = bool(
            sliding_spatial_cache
            and not cuda_graphs
            and getattr(self.model, "k", 0) >= 2
            and not getattr(self.model, "use_charges", False)
            and getattr(self.model, "max_bond_hops", 0) == 0
            and getattr(self.model, "n_ff_types", 0) == 0
            and not getattr(self.model, "stride_conditioning", False)
            and not getattr(self.model, "geometry_aware", False)
            and getattr(self.model, "head_type", "flow") == "flow"
            and getattr(self.model, "use_velocity", True)
        )
        self._lists = {}
        self._frontier_verlet = (
            BatchedVerletSkinNeighborList(self.model.cutoff, self.skin, self.rebuild_every)
            if self.neighbor == "verlet"
            else None
        )
        self._sliding_state = None
        self._step_buffers = {}
        self._tau_cache = {}
        self._capture = None
        self._compiled = None
        self._compiled_denoiser = None
        self._fp32_model = None
        self.effective_precision = precision
        if precision == "int8":
            # Avoid double quantization if model already uses Int8DynamicLinear.
            has_int8 = any(isinstance(m, Int8DynamicLinear) for m in self.model.modules())
            if not has_int8:
                quantize_invariant_linears_int8(self.model)
        elif precision == "fp8":
            try:
                if next(self.model.parameters()).device.type != "cuda":
                    raise RuntimeError("float8 Linear requires supported CUDA hardware")
                if torch.cuda.get_device_capability(next(self.model.parameters()).device) < (8, 9):
                    raise RuntimeError("native float8 requires CUDA compute capability >= 8.9")
                from torchao.float8 import convert_to_float8_training

                original = copy.deepcopy(self.model)
                # torchao replaces nn.Linear only; Wigner and equivariant matmuls
                # retain their original floating-point representation.
                convert_to_float8_training(self.model)
                self._fp32_model = original
            except Exception as exc:
                warnings.warn(f"fp8 unavailable; using fp32: {exc}", RuntimeWarning)
                if "original" in locals():
                    self.model = original
                self.effective_precision = "fp32"
        if compile:
            try:
                if self.sliding_spatial_cache:
                    eff_mode = "default" if compile_mode == "reduce-overhead" else compile_mode
                    self._compiled_denoiser = torch.compile(
                        self.model.denoiser.forward, mode=eff_mode, dynamic=True
                    )
                else:
                    self._compiled = torch.compile(self.model.predict_with_grad, mode=compile_mode)
            except Exception as exc:
                warnings.warn(f"compile unavailable; using eager: {exc}", RuntimeWarning)

    def reset_caches(self):
        """Clear Verlet neighbor lists and any sliding spatial context state."""
        self._lists.clear()
        if self._frontier_verlet is not None:
            self._frontier_verlet.reset()
        self._sliding_state = None

    def neighbor_stats(self) -> dict:
        """Aggregate Verlet skin neighbor-list rebuild and cache-hit statistics."""
        rebuilds = sum(getattr(nl, "rebuilds", 0) for nl in self._lists.values())
        calls = sum(getattr(nl, "calls", 0) for nl in self._lists.values())
        hits = sum(getattr(nl, "cache_hits", 0) for nl in self._lists.values())
        if self._frontier_verlet is not None:
            rebuilds += self._frontier_verlet.rebuilds
            calls += self._frontier_verlet.calls
            hits += self._frontier_verlet.cache_hits
        return {
            "rebuilds": int(rebuilds),
            "calls": int(calls),
            "cache_hits": int(hits),
            "rebuild_fraction": (rebuilds / calls) if calls > 0 else 0.0,
            "skip_fraction": (hits / calls) if calls > 0 else 0.0,
        }

    def _single_or_multi_graph(self, frames, boxes, keys):
        n = frames.shape[1]
        src, dst, vec, dist_parts = [], [], [], []
        have_all_dists = True
        for f, key in enumerate(keys):
            box = None if boxes is None else boxes[f]
            if key in self._step_pairs:
                s, d, v, di = self._step_pairs[key]
            elif self.neighbor == "verlet":
                nl = self._lists.setdefault(
                    key, VerletSkinNeighborList(self.model.cutoff, self.skin, self.rebuild_every)
                )
                s, d, v, di = nl.query_with_dist(frames[f], box)
            else:
                fn = brute_force if self.neighbor == "brute" else cell_list
                s, d, v = fn(frames[f], box, self.model.cutoff)
                di = None
                have_all_dists = False
            self._step_pairs[key] = (s, d, v, di)
            src.append(s + f * n)
            dst.append(d + f * n)
            vec.append(v)
            if di is not None:
                dist_parts.append(di)
            else:
                have_all_dists = False
        s, d, v = torch.cat(src), torch.cat(dst), torch.cat(vec)
        count = s.numel()
        if self.cuda_graphs:
            capacity = self.edge_capacity or max(1, 2 ** (max(1, count) - 1).bit_length())
            if count > capacity:
                raise ValueError(f"edge capacity {capacity} exceeded by {count}; increase edge_capacity")
            pad = capacity - count
            s = torch.cat((s, s.new_zeros(pad)))
            d = torch.cat((d, d.new_zeros(pad)))
            dummy = v.new_zeros(pad, 3)
            dummy[:, 1] = self.model.cutoff
            v = torch.cat((v, dummy))
            have_all_dists = False
        mask = torch.arange(s.numel(), device=s.device) < count
        dist = torch.cat(dist_parts) if have_all_dists else torch.linalg.norm(v, dim=-1)
        if self.cuda_graphs:
            dist = torch.where(mask, dist, dist.new_full((), self.model.cutoff))
        if self.precompute_sh_cg and not self.cuda_graphs:
            w_blocks, sh_m0 = so3.edge_wigner_blocks(v, self.model.lmax)
            out = dict(src=s, dst=d, vec=v, dist=dist, mask=mask, wigner_blocks=w_blocks, sh_m0=sh_m0)
            cached_radial_cutoff(out, dist, self.model.cutoff, self.model.n_rbf)
            return out
        wigner = so3.edge_wigner(v, self.model.lmax)
        out = dict(src=s, dst=d, vec=v, dist=dist, mask=mask, wigner=wigner)
        if self.precompute_sh_cg:
            w_blocks, sh_m0 = so3.blocks_from_dense_wigner(wigner, self.model.lmax)
            out["wigner_blocks"] = w_blocks
            out["sh_m0"] = sh_m0
        else:
            out["_disable_radial_cache"] = True
        return out

    def _batched_frame_graph(self, frame_pos, box, *, use_frontier_verlet: bool):
        """Build a multi-replica frame graph `(R, N, 3)` without per-replica Python loops on cached steps."""
        r, n, _ = frame_pos.shape
        if use_frontier_verlet and self._frontier_verlet is not None:
            s, d, v, dist = self._frontier_verlet.query_with_dist(frame_pos, box)
        else:
            fn = brute_force if self.neighbor != "cell" else cell_list
            srcs, dsts, vecs = [], [], []
            for a in range(r):
                bx_a = None if box is None else (box[a] if box.ndim == 3 else box)
                sa, da, va = fn(frame_pos[a], bx_a, self.model.cutoff)
                srcs.append(sa + a * n)
                dsts.append(da + a * n)
                vecs.append(va)
            s, d, v = torch.cat(srcs), torch.cat(dsts), torch.cat(vecs)
            dist = torch.linalg.norm(v, dim=-1)
        if self.precompute_sh_cg:
            w_blocks, sh_m0 = so3.edge_wigner_blocks(v, self.model.lmax)
            out = dict(src=s, dst=d, vec=v, dist=dist, wigner_blocks=w_blocks, sh_m0=sh_m0)
            cached_radial_cutoff(out, dist, self.model.cutoff, self.model.n_rbf)
            return out
        wigner = so3.edge_wigner(v, self.model.lmax)
        return dict(src=s, dst=d, vec=v, dist=dist, wigner=wigner, _disable_radial_cache=True)

    def _graph(self, frames, boxes, keys):
        return self._single_or_multi_graph(frames, boxes, keys)

    def _autocast(self, device):
        return (
            torch.autocast(device.type, dtype=torch.bfloat16)
            if self.effective_precision == "bf16"
            else nullcontext()
        )

    @staticmethod
    def _concat_frame_graphs(graphs, nodes_per_graph: int):
        if len(graphs) == 1:
            return graphs[0]
        srcs = [g["src"] + i * nodes_per_graph for i, g in enumerate(graphs)]
        dsts = [g["dst"] + i * nodes_per_graph for i, g in enumerate(graphs)]
        out = {
            "src": torch.cat(srcs, dim=0),
            "dst": torch.cat(dsts, dim=0),
            "vec": torch.cat([g["vec"] for g in graphs], dim=0),
            "dist": torch.cat([g["dist"] for g in graphs], dim=0),
        }
        if all("wigner_blocks" in g for g in graphs):
            n_b = len(graphs[0]["wigner_blocks"])
            out["wigner_blocks"] = tuple(
                torch.cat([g["wigner_blocks"][bi] for g in graphs], dim=0) for bi in range(n_b)
            )
        if all("sh_m0" in g for g in graphs):
            out["sh_m0"] = torch.cat([g["sh_m0"] for g in graphs], dim=0)
        if all("wigner" in g for g in graphs):
            out["wigner"] = torch.cat([g["wigner"] for g in graphs], dim=0)
        if all("_radial_cache" in g for g in graphs):
            shared_keys = set(graphs[0]["_radial_cache"].keys())
            for g in graphs[1:]:
                shared_keys &= set(g["_radial_cache"].keys())
            if shared_keys:
                out["_radial_cache"] = {
                    rk: tuple(torch.cat([g["_radial_cache"][rk][ti] for g in graphs], dim=0) for ti in range(3))
                    for rk in shared_keys
                }
        return out

    def _get_sliding_buffers(self, r: int, k: int, n: int, types: torch.Tensor, dtype: torch.dtype, device: torch.device):
        inf_mode = torch.is_inference_mode_enabled()
        key = (r, k, n, dtype, device, inf_mode)
        buf = self._step_buffers.get(key)
        if buf is None:
            m = self.model
            rn = r * n
            t2 = types.repeat(2 * r)
            tk = types.repeat(k * r)
            buf = {
                "t2": t2,
                "tk": tk,
                "inv_v_std_t2": (1.0 / m.v_std[t2][:, None]).to(dtype),
                "inv_dx_std_t2": (1.0 / m.dx_std[t2][:, None]).to(dtype),
                "inv_v_std_tk": (1.0 / m.v_std[tk][:, None]).to(dtype),
                "inv_dx_std_tk": (1.0 / m.dx_std[tk][:, None]).to(dtype),
                "v2_buf": torch.empty((2 * rn, 3), dtype=dtype, device=device),
                "d2_buf": torch.zeros((2 * rn, 3), dtype=dtype, device=device),
            }
            self._step_buffers[key] = buf
        return buf

    def _get_tau_steps(self, n_steps: int, rn: int, dtype: torch.dtype, device: torch.device):
        use_scalar = self._compiled_denoiser is None
        key = (n_steps, self.sampler, 1 if use_scalar else rn, dtype, device)
        taus = self._tau_cache.get(key)
        if taus is None:
            dt = 1.0 / n_steps
            sz = 1 if use_scalar else rn
            if self.sampler == "euler":
                taus = tuple((torch.full((sz,), i * dt, dtype=dtype, device=device), None) for i in range(n_steps))
            else:
                taus = tuple(
                    (
                        torch.full((sz,), i * dt, dtype=dtype, device=device),
                        torch.full((sz,), (i + 1) * dt, dtype=dtype, device=device),
                    )
                    for i in range(n_steps)
                )
            self._tau_cache[key] = taus
        return taus

    def _predict_sliding(self, pos, vel, types, box, masses, n_steps, noise, *, _trusted_slide=False):
        """Autoregressive fast path: reuses Verlet skin neighbor cache and spatial features across sliding frames."""
        from equitraj.model import remove_com

        m = self.model
        r, k, n, _ = pos.shape
        rn = r * n
        buf = self._get_sliding_buffers(r, k, n, types, pos.dtype, pos.device)

        st = self._sliding_state
        if _trusted_slide and st is not None:
            can_slide = True
        else:
            can_slide = (
                st is not None
                and st["pos"] is not None
                and st["pos"].shape == pos.shape
                and (
                    (box is None and st["box"] is None)
                    or (box is not None and st["box"] is not None and torch.equal(box, st["box"]))
                )
                and torch.equal(pos[:, :-1], st["pos"][:, 1:])
                and torch.equal(vel[:, :-1], st["vel"][:, 1:])
            )

        with self._autocast(pos.device):
            if can_slide:
                # Shift frame graphs: old [1..k-1] become new [0..k-2]; only newest frame k-1 queries Verlet skin cache.
                g_new = self._batched_frame_graph(pos[:, -1], box, use_frontier_verlet=True)
                frame_graphs = [*st["graphs"][1:], g_new]

                # Batch Frame 0 (disp=0) and newest Frame k-1 into a single 2-frame spatial pass;
                # middle frames 1..k-2 reuse previous step's spatial features [2..k-1] directly.
                g_pair = self._concat_frame_graphs([frame_graphs[0], g_new], rn)
                v2 = buf["v2_buf"]
                v2[:rn].copy_(vel[:, 0].reshape(rn, 3))
                v2[rn:].copy_(vel[:, -1].reshape(rn, 3))
                v2.mul_(buf["inv_v_std_t2"])

                d2 = buf["d2_buf"]
                d2[:rn].zero_()
                torch.sub(pos[:, -1], pos[:, -2], out=d2[rn:].view(r, n, 3))
                d2[rn:].mul_(buf["inv_dx_std_t2"][rn:])

                h2 = m.embed(buf["t2"], v2, d2, g_pair, 2 * rn)
                for blk in m.spatial:
                    h2 = blk(h2, g_pair)
                h2 = h2.view(2, r, n, *h2.shape[1:])
                spatial_h = [h2[0], *st["spatial_h"][2:], h2[1]]
            else:
                self._lists.clear()
                if self._frontier_verlet is not None:
                    self._frontier_verlet.reset()
                frame_graphs = []
                for f in range(k - 1):
                    frame_graphs.append(self._batched_frame_graph(pos[:, f], box, use_frontier_verlet=False))
                frame_graphs.append(self._batched_frame_graph(pos[:, k - 1], box, use_frontier_verlet=True))

                g_all = self._concat_frame_graphs(frame_graphs, rn)
                disp = torch.zeros_like(pos)
                disp[:, 1:] = pos[:, 1:] - pos[:, :-1]
                vk = vel.transpose(0, 1).reshape(k * rn, 3) * buf["inv_v_std_tk"]
                dk = disp.transpose(0, 1).reshape(k * rn, 3) * buf["inv_dx_std_tk"]
                hk = m.embed(buf["tk"], vk, dk, g_all, k * rn)
                for blk in m.spatial:
                    hk = blk(hk, g_all)
                hk = hk.view(k, r, n, *hk.shape[1:])
                spatial_h = [hk[f] for f in range(k)]

            if _trusted_slide:
                if st is None:
                    self._sliding_state = {
                        "pos": None,
                        "vel": None,
                        "box": None,
                        "graphs": frame_graphs,
                        "spatial_h": [h.detach() for h in spatial_h],
                    }
                else:
                    st["pos"] = None
                    st["vel"] = None
                    st["graphs"] = frame_graphs
                    st["spatial_h"] = [h.detach() for h in spatial_h]
            else:
                self._sliding_state = {
                    "pos": pos.detach().clone(),
                    "vel": vel.detach().clone(),
                    "box": None if box is None else box.detach().clone(),
                    "graphs": frame_graphs,
                    "spatial_h": [h.detach() for h in spatial_h],
                }

            graph_last = frame_graphs[-1]
            cond = m.temporal(torch.stack(spatial_h, dim=1)).reshape(rn, *spatial_h[0].shape[2:])
            for blk in m.fusion:
                cond = blk(cond, graph_last)

            y = m.com_free_noise(r, types, masses, like=cond) if noise is None else noise.to(cond.dtype)
            den_fn = m.denoiser if self._compiled_denoiser is None else self._compiled_denoiser
            dt = 1.0 / n_steps
            taus = self._get_tau_steps(n_steps, rn, cond.dtype, cond.device)
            for tau0, tau1 in taus:
                v0 = den_fn(cond, graph_last, y, tau0)
                if self.sampler == "euler":
                    y = y + dt * v0
                else:
                    y_pred = y + dt * v0
                    v1 = den_fn(cond, graph_last, y_pred, tau1)
                    y = y + 0.5 * dt * (v0 + v1)

        dx, vn = m.y_to_targets(y.float(), types, vel[:, -1], masses=masses)
        dx, vn = remove_com(dx, masses), remove_com(vn, masses)
        if m.prior is not None:
            dx, vn = m.prior(pos[:, -1], dx, vn, types, box, masses)
        return dx.float(), vn.float()

    def _eager(self, args):
        fn = self.model.predict_with_grad if self._compiled is None else self._compiled
        try:
            with self._autocast(args[0].device):
                dx, vn = fn(*args)
            return dx.float(), vn.float()
        except Exception as exc:
            if self._compiled is not None:
                warnings.warn(f"compiled execution failed; using eager: {exc}", RuntimeWarning)
                self._compiled = None
                return self._eager(args)
            if self._fp32_model is not None:
                warnings.warn(f"fp8 execution failed; using fp32: {exc}", RuntimeWarning)
                self.model, self._fp32_model = self._fp32_model, None
                self.effective_precision = "fp32"
                return self._eager(args)
            raise

    def predict(self, pos, vel, types, box, masses, noise=None, n_steps=None, *, _trusted_slide=False):
        if self.effective_precision == "fp8":
            with torch.no_grad():
                return self._predict_impl(
                    pos, vel, types, box, masses, noise=noise, n_steps=n_steps, _trusted_slide=_trusted_slide
                )
        outer_inf = torch.is_inference_mode_enabled()
        with torch.inference_mode():
            dx, vn = self._predict_impl(
                pos, vel, types, box, masses, noise=noise, n_steps=n_steps, _trusted_slide=_trusted_slide
            )
        if outer_inf:
            return dx, vn
        return dx.clone(), vn.clone()

    def _predict_impl(self, pos, vel, types, box, masses, noise=None, n_steps=None, *, _trusted_slide=False):
        dev = next(self.model.parameters()).device
        if pos.device != dev or pos.dtype != torch.float32:
            pos = pos.to(dev, torch.float32)
        if vel.device != dev or vel.dtype != torch.float32:
            vel = vel.to(dev, torch.float32)
        if types.device != dev:
            types = types.to(dev)
        if masses.device != dev:
            masses = masses.to(dev)
        if box is not None and (box.device != dev or box.dtype != torch.float32):
            box = box.to(dev, torch.float32)
        if noise is not None and (noise.device != dev or noise.dtype != torch.float32):
            noise = noise.to(dev, torch.float32)
        if n_steps is None:
            n_steps = self.sampling_steps
        if self.sliding_spatial_cache:
            try:
                return self._predict_sliding(
                    pos, vel, types, box, masses, n_steps, noise, _trusted_slide=_trusted_slide
                )
            except Exception as exc:
                if self._compiled_denoiser is not None:
                    warnings.warn(f"compiled denoiser failed; using eager: {exc}", RuntimeWarning)
                    self._compiled_denoiser = None
                    return self._predict_sliding(
                        pos, vel, types, box, masses, n_steps, noise, _trusted_slide=_trusted_slide
                    )
                raise
        r, k, n, _ = pos.shape
        self._step_pairs = {}
        boxes = None if box is None else box[:, None].expand(r, k, 3, 3).reshape(-1, 3, 3)
        graphs = (
            self._graph(pos.reshape(-1, n, 3), boxes, [(a, t) for a in range(r) for t in range(k)]),
            self._graph(pos[:, -1], box, [(a, k - 1) for a in range(r)]),
        )
        if noise is None and self.model.head_type != "regression":
            noise = self.model.com_free_noise(r, types, masses, like=pos)
        args = (pos, vel, types, box, masses, n_steps, noise, graphs, self.sampler)
        if self.cuda_graphs and pos.is_cuda:
            try:
                def signature(x):
                    if isinstance(x, torch.Tensor):
                        return (tuple(x.shape), x.dtype, x.device)
                    if isinstance(x, dict):
                        return tuple((k_i, signature(v_i)) for k_i, v_i in x.items() if k_i != "_radial_cache")
                    if isinstance(x, tuple):
                        return tuple(map(signature, x))
                    return x

                def clone(x):
                    if isinstance(x, torch.Tensor):
                        return x.clone()
                    if isinstance(x, dict):
                        return {k_i: clone(v_i) for k_i, v_i in x.items() if k_i != "_radial_cache"}
                    if isinstance(x, tuple):
                        return tuple(map(clone, x))
                    return x

                def update(dst_x, src_x):
                    if isinstance(src_x, torch.Tensor):
                        dst_x.copy_(src_x)
                    elif isinstance(src_x, dict):
                        for key in src_x:
                            if key != "_radial_cache":
                                update(dst_x[key], src_x[key])
                    elif isinstance(src_x, tuple):
                        for a, b in zip(dst_x, src_x):
                            update(a, b)

                sig = signature(args)
                if self._capture is None or self._capture[0] != sig:
                    static = clone(args)
                    stream = torch.cuda.Stream(device=pos.device)
                    stream.wait_stream(torch.cuda.current_stream(pos.device))
                    with torch.cuda.stream(stream):
                        for _ in range(3):
                            self._eager(static)
                    torch.cuda.current_stream(pos.device).wait_stream(stream)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        output = self._eager(static)
                    self._capture = (sig, static, graph, output)
                _, static, graph, output = self._capture
                update(static, args)
                graph.replay()
                return tuple(x.clone().float() for x in output)
            except Exception as exc:
                warnings.warn(f"CUDA graphs unavailable; using eager: {exc}", RuntimeWarning)
                self.cuda_graphs, self._capture = False, None
        elif self.cuda_graphs:
            warnings.warn("CUDA graphs require CUDA; using eager", RuntimeWarning)
            self.cuda_graphs = False
        return tuple(x.float() for x in self._eager(args))

    def monitored_rollout(self, pos, vel, types, box, masses, n_steps, **kwargs):
        """Run fast predictions with stability checks."""
        from equitraj.rollout import rollout

        kwargs.setdefault("sampling_steps", self.sampling_steps)
        result = rollout(self.model, pos, vel, types, box, masses, n_steps, predictor=self, **kwargs)
        result["effective_precision"] = self.effective_precision
        return result

    def rollout(self, pos, vel, types, box, masses, n_steps, *, save_every=1):
        if n_steps < 1 or save_every < 1:
            raise ValueError("n_steps and save_every must be positive")
        dev = next(self.model.parameters()).device
        with torch.inference_mode():
            x = pos.to(dev, torch.float64).clone()
            x_f32 = x.to(torch.float32)
            v = vel.to(dev, torch.float32).clone()
            types_d = types.to(dev)
            masses_d = masses.to(dev)
            box_d = None if box is None else box.to(dev, torch.float32)
            n_saved = n_steps // save_every
            save_x = (
                torch.empty((n_saved, x.shape[0], x.shape[2], 3), dtype=torch.float32, device="cpu")
                if n_saved > 0
                else None
            )
            save_v = (
                torch.empty((n_saved, v.shape[0], v.shape[2], 3), dtype=torch.float32, device="cpu")
                if n_saved > 0
                else None
            )
            if self.sliding_spatial_cache:
                self._sliding_state = None
            save_idx = 0
            for step in range(1, n_steps + 1):
                trusted = self.sliding_spatial_cache and (step > 1)
                dx, vn = self.predict(x_f32, v, types_d, box_d, masses_d, _trusted_slide=trusted)
                xn = x[:, -1] + dx.double()
                for f_i in range(x.shape[1] - 1):
                    x[:, f_i].copy_(x[:, f_i + 1])
                    x_f32[:, f_i].copy_(x_f32[:, f_i + 1])
                    v[:, f_i].copy_(v[:, f_i + 1])
                x[:, -1].copy_(xn)
                x_f32[:, -1].copy_(xn)
                v[:, -1].copy_(vn)
                if step % save_every == 0:
                    save_x[save_idx].copy_(x_f32[:, -1])
                    save_v[save_idx].copy_(vn)
                    save_idx += 1
        return dict(
            positions=None if save_x is None else save_x.clone(),
            velocities=None if save_v is None else save_v.clone(),
            context_positions=x.clone(),
            context_velocities=v.clone(),
            steps_done=n_steps,
        )
