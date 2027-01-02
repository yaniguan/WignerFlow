"""Equivariant building blocks.

Node features: x of shape (N, S, C), S = (lmax+1)^2, layout described in so3.py.
All features have natural parity (-1)^l, so the layers are O(3)-equivariant
(rotations and reflections), not just SO(3).

Blocks:
    EquivariantLinear   mixes channels separately for each l
    EquivariantRMSNorm  layer norm for l=0, RMS norm per l for l>0
    Gate                SiLU on scalars, sigmoid gates on l>0
    SO2Linear           eSCN linear map in the edge frame (the cheap replacement for a CG tensor product)
    GraphAttention      Equiformer-v2-style attention over neighbors
    FeedForward         per-node MLP
    TemporalAttention   per-atom attention over the past k frames
"""

import hashlib
import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

from equitraj import so3

ATTENTION_VERSION = "v1"
VALID_ATTENTION_VERSIONS = ("v0", "v1")
_WARNED_LEGACY_ATTENTION = set()
# SHA-256 of committed v1 files exported before export_ckpt.py wrote attention_version
_V1_CHECKPOINT_SHA256 = {
    "ff3d4cf1552e1ae4a6851c661adbe7007f292e32c5392b5518e1f81837e8717f",  # argon_flow_v1_cpu_reduced.pt
}
# SHA-256 of committed files trained and released with v0 attention and no attention_version field
_V0_CHECKPOINT_SHA256 = {
    "4c8e035ee177bb8ad7d9abe45a95d047b5e5d49996ad8a38bff9ae9619ec3372",  # argon_flow_v0.pt
}
ATTENTION_VERSION_ENV = "WIGNERFLOW_ATTENTION_VERSION"


class MissingAttentionVersion(ValueError):
    """A training checkpoint has no attention_version field and no override was given."""


def _file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_attention_version(ck, source=None):
    """Warn once only when a checkpoint carries an unrecognized attention_version value.

    Checkpoints with attention_version in ('v0', 'v1') or missing the field are resolved
    silently by resolve_attention_version() and executed with their matching GraphAttention.
    """
    ver = ck.get("attention_version")
    if ver is None and isinstance(ck.get("cfg"), dict):
        ver = ck["cfg"].get("model", {}).get("attention_version")
    if ver is None or ver in VALID_ATTENTION_VERSIONS:
        return None
    label = os.path.basename(str(source)) if source else str(ck.get("name", "checkpoint"))
    key = (label, str(ver))
    if key in _WARNED_LEGACY_ATTENTION or label in _WARNED_LEGACY_ATTENTION:
        return None
    _WARNED_LEGACY_ATTENTION.add(label)
    _WARNED_LEGACY_ATTENTION.add(key)
    msg = (
        f"WARNING: {label} has unknown attention_version={ver!r}; "
        f"falling back to '{ATTENTION_VERSION}'."
    )
    print(msg, file=sys.stderr, flush=True)
    return msg


def resolve_attention_version(ck, source=None, override=None):
    """Resolve the GraphAttention mode ('v0' or 'v1') for a checkpoint dictionary.

    - `override` (or the WIGNERFLOW_ATTENTION_VERSION env var) wins when given.
    - Explicit 'v0' or 'v1' in the checkpoint returns that mode with no warning.
    - Missing field: files listed in _V1_CHECKPOINT_SHA256 / _V0_CHECKPOINT_SHA256 resolve
      to that mode. Training checkpoints (they carry `cfg`) raise MissingAttentionVersion,
      because snapshots saved between 2026-10-29 and 2026-11-18 were trained with v1
      attention but do not store the field. Other field-less files fall back to 'v0'
      with a one-time warning.
    - Unknown values warn once via check_attention_version() and fall back to ATTENTION_VERSION ('v1').
    """
    if override is None:
        override = os.environ.get(ATTENTION_VERSION_ENV) or None
    if override is not None:
        if override not in VALID_ATTENTION_VERSIONS:
            raise ValueError(
                f"attention_version override must be one of {VALID_ATTENTION_VERSIONS}, got {override!r}"
            )
        return override
    ver = ck.get("attention_version")
    if ver is None and isinstance(ck.get("cfg"), dict):
        ver = ck["cfg"].get("model", {}).get("attention_version")
    if ver is None:
        sha = _file_sha256(source) if source is not None and os.path.isfile(source) else None
        if sha in _V1_CHECKPOINT_SHA256:
            return "v1"
        if sha in _V0_CHECKPOINT_SHA256:
            return "v0"
        label = os.path.basename(str(source)) if source else "checkpoint"
        if isinstance(ck.get("cfg"), dict):
            raise MissingAttentionVersion(
                f"{label} is a training checkpoint without an attention_version field. "
                "Snapshots saved between 2026-10-29 and 2026-11-18 used v1 attention; older ones used v0. "
                f"Pass --attention-version v0|v1 (or set {ATTENTION_VERSION_ENV})."
            )
        if label not in _WARNED_LEGACY_ATTENTION:
            _WARNED_LEGACY_ATTENTION.add(label)
            print(
                f"WARNING: {label} has no attention_version field and is not a known release file; "
                "using 'v0'. Pass --attention-version to choose.",
                file=sys.stderr,
                flush=True,
            )
        return "v0"
    if ver in VALID_ATTENTION_VERSIONS:
        return ver
    check_attention_version(ck, source=source)
    return ATTENTION_VERSION


# ---------------------------------------------------------------- radial functions

def gaussian_rbf(d, cutoff, n):
    """Gaussian radial basis on [0, cutoff]: (E,) -> (E, n)."""
    centers = torch.linspace(0.0, cutoff, n, device=d.device, dtype=d.dtype)
    width = cutoff / n
    return torch.exp(-0.5 * ((d[:, None] - centers) / width) ** 2)


def envelope(d, cutoff, p=5):
    """Smooth cutoff (DimeNet): 1 at d=0, goes to 0 at d=cutoff with zero first and second derivative.

    Multiplying edge contributions by this makes the network output a smooth function of the
    positions even when atoms cross the cutoff. That matters for a dynamics model.
    The factored form (1-x)^3 * sum_{k=0}^{p-1} C(k+2, 2) x^k is evaluated
    with Horner's method to avoid cancellation near the cutoff.
    """
    x = d / cutoff
    q = torch.zeros_like(x)
    for k in range(p - 1, -1, -1):
        q = q * x + (k + 1) * (k + 2) / 2
    e = (1 - x) ** 3 * q
    return torch.where(x < 1, e, torch.zeros_like(e))


class MLP(nn.Module):
    def __init__(self, sizes):
        super().__init__()
        layers = []
        for i in range(len(sizes) - 1):
            layers.append(nn.Linear(sizes[i], sizes[i + 1]))
            if i < len(sizes) - 2:
                layers.append(nn.SiLU())
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# ---------------------------------------------------------------- per-node layers

class EquivariantLinear(nn.Module):
    """y_l = x_l @ W_l for each l; a bias only on l=0."""

    def __init__(self, lmax, c_in, c_out):
        super().__init__()
        self.lmax = lmax
        self.weights = nn.ParameterList([nn.Parameter(torch.randn(c_in, c_out) / math.sqrt(c_in)) for _ in range(lmax + 1)])
        self.bias = nn.Parameter(torch.zeros(c_out))

    def forward(self, x):
        # Keep equivariant channel mixing in at least float32 even under bf16 autocast.
        wdtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        with torch.autocast(device_type=x.device.type, enabled=False):
            xw = x.to(wdtype)
            out = [xw[:, 0:1, :] @ self.weights[0].to(wdtype) + self.bias.to(wdtype)]
            for l in range(1, self.lmax + 1):
                out.append(xw[:, l * l:(l + 1) ** 2, :] @ self.weights[l].to(wdtype))
            out = torch.cat(out, dim=1)
        return out.to(x.dtype) if x.dtype == torch.float64 else out


class EquivariantRMSNorm(nn.Module):
    """LayerNorm on the l=0 channels; for l>0, divide by the RMS over (m, channels) of that l.

    eps is added to the mean square. It must not be tiny: when a node's l>0 features are close
    to zero (e.g. an atom with no neighbors), dividing by their RMS amplifies float32 rounding
    noise, and the output stops being equivariant (measured: 4e-3 relative error with eps=1e-6,
    6e-6 with eps=1e-3).
    """

    def __init__(self, lmax, c, eps=1e-3):
        super().__init__()
        self.lmax = lmax
        self.eps = eps
        self.norm0 = nn.LayerNorm(c)
        self.scale = nn.Parameter(torch.ones(lmax, c))

    def forward(self, x):
        out = [self.norm0(x[:, 0:1, :])]
        for l in range(1, self.lmax + 1):
            xl = x[:, l * l:(l + 1) ** 2, :]
            rms = torch.sqrt(xl.pow(2).mean(dim=(1, 2), keepdim=True) + self.eps)
            out.append(xl / rms * self.scale[l - 1])
        return torch.cat(out, dim=1)


class Gate(nn.Module):
    """SiLU on the l=0 channels; each l>0 channel is multiplied by a sigmoid computed from the scalars."""

    def __init__(self, lmax, c):
        super().__init__()
        self.lmax = lmax
        self.gates = nn.Linear(c, lmax * c) if lmax > 0 else None

    def forward(self, x):
        s = x[:, 0, :]
        out = [F.silu(s)[:, None, :]]
        if self.lmax > 0:
            g = torch.sigmoid(self.gates(s)).view(x.shape[0], self.lmax, x.shape[-1])
            for l in range(1, self.lmax + 1):
                out.append(x[:, l * l:(l + 1) ** 2, :] * g[:, l - 1:l, :])
        return torch.cat(out, dim=1)


class FeedForward(nn.Module):
    def __init__(self, lmax, c, hidden):
        super().__init__()
        self.lin1 = EquivariantLinear(lmax, c, hidden)
        self.gate = Gate(lmax, hidden)
        self.lin2 = EquivariantLinear(lmax, hidden, c)

    def forward(self, x):
        return self.lin2(self.gate(self.lin1(x)))


# ---------------------------------------------------------------- edge-frame layers

class SO2Linear(nn.Module):
    """Linear map on edge-frame features that commutes with rotations about the edge (y) axis.

    In the edge frame, a rotation by angle g about y acts on each pair (x_{+m}, x_{-m}) like
    multiplication of the complex number x_{+m} + i x_{-m} by exp(i m g). A linear map commutes
    with that iff it acts on each pair like a complex matrix W1 + i W2:
        y_{+m} = W1 x_{+m} - W2 x_{-m}
        y_{-m} = W2 x_{+m} + W1 x_{-m}
    and for m = 0 any real matrix works. W1, W2 may mix all l >= m (that is what makes this
    equivalent to a CG tensor product with the edge's spherical harmonics, at O(L^3) cost).

    Reflections: a mirror through a plane that contains the y axis flips the sign of all m < 0
    components and keeps all m >= 0 components, for every l (checked numerically in tests).
    The W2 term changes sign under that mirror, so parity=True (default) sets W2 = 0, which
    makes the layer O(3)-equivariant.
    """

    def __init__(self, lmax, c_in, c_out, parity=True):
        super().__init__()
        self.lmax = lmax
        self.c_out = c_out
        self.parity = parity
        self.lin_m0 = nn.Linear((lmax + 1) * c_in, (lmax + 1) * c_out)
        self.w1 = nn.ModuleList()
        self.w2 = nn.ModuleList()
        for m in range(1, lmax + 1):
            n_l = lmax + 1 - m  # number of l values with l >= m
            self.w1.append(nn.Linear(n_l * c_in, n_l * c_out, bias=False))
            if not parity:
                self.w2.append(nn.Linear(n_l * c_in, n_l * c_out, bias=False))
        # index lists into the S axis (kept as Python lists for inspection; device-resident
        # non-persistent permutation buffers below avoid per-call HtoD copies and CUDA stream syncs)
        self.idx_m0 = [so3.index(l, 0) for l in range(lmax + 1)]
        self.idx_plus = [[so3.index(l, m) for l in range(m, lmax + 1)] for m in range(1, lmax + 1)]
        self.idx_minus = [[so3.index(l, -m) for l in range(m, lmax + 1)] for m in range(1, lmax + 1)]
        perm = list(self.idx_m0)
        self._m_offsets = []
        offset = len(self.idx_m0)
        for k in range(lmax):
            n_l = len(self.idx_plus[k])
            self._m_offsets.append((offset, n_l))
            perm.extend(self.idx_plus[k])
            perm.extend(self.idx_minus[k])
            offset += 2 * n_l
        inv_perm = [0] * len(perm)
        for dst_i, src_i in enumerate(perm):
            inv_perm[src_i] = dst_i
        self.register_buffer("_perm_in", torch.tensor(perm, dtype=torch.long), persistent=False)
        self.register_buffer("_perm_out", torch.tensor(inv_perm, dtype=torch.long), persistent=False)

    def forward(self, x):
        e = x.shape[0]
        c_in = x.shape[-1]
        n_m0 = len(self.idx_m0)
        # Single gather puts m=0 and each (+m, -m) pair into contiguous slices with zero HtoD syncs.
        xp = x.index_select(1, self._perm_in)
        parts = [
            self.lin_m0(xp[:, :n_m0, :].reshape(e, n_m0 * c_in)).view(e, n_m0, self.c_out).to(x.dtype)
        ]
        for k, (start, n_l) in enumerate(self._m_offsets):
            if self.parity:
                # +m and -m are adjacent in _perm_in: zero-copy view batches both into one GEMM.
                xpm = xp[:, start:start + 2 * n_l, :].reshape(e, 2, n_l * c_in)
                parts.append(self.w1[k](xpm).view(e, 2 * n_l, self.c_out).to(x.dtype))
            else:
                x_p = xp[:, start:start + n_l, :].reshape(e, n_l * c_in)
                x_m = xp[:, start + n_l:start + 2 * n_l, :].reshape(e, n_l * c_in)
                yp = self.w1[k](x_p) - self.w2[k](x_m)
                ym = self.w1[k](x_m) + self.w2[k](x_p)
                parts.append(yp.view(e, n_l, self.c_out).to(x.dtype))
                parts.append(ym.view(e, n_l, self.c_out).to(x.dtype))
        return torch.cat(parts, dim=1).index_select(1, self._perm_out)


def per_l_scale(x, scale, lmax):
    """Multiply every component of degree l by scale[:, l, :] (E, lmax+1, C). Invariant, so allowed in the edge frame."""
    return x * scale[:, so3.degree_index(lmax, scale.device), :]


def cached_radial_cutoff(graph, dist, cutoff, n_rbf):
    """Fetch or compute (rbf, env, log_env) once per (cutoff, n_rbf, dtype) on `graph`."""
    if graph.get("_disable_radial_cache", False):
        rbf = gaussian_rbf(dist, cutoff, n_rbf)
        env = envelope(dist, cutoff)
        log_env = torch.where(env > 0, env, torch.ones_like(env)).log().masked_fill(env <= 0, -torch.inf)
        return rbf, env, log_env
    cache = graph.setdefault("_radial_cache", {})
    key = (float(cutoff), int(n_rbf), dist.dtype)
    entry = cache.get(key)
    if entry is None:
        rbf = gaussian_rbf(dist, cutoff, n_rbf)
        env = envelope(dist, cutoff)
        log_env = torch.where(env > 0, env, torch.ones_like(env)).log().masked_fill(env <= 0, -torch.inf)
        entry = (rbf, env, log_env)
        cache[key] = entry
    return entry


def segment_softmax(logits, index, n):
    """Softmax over edges into each node with an implicit zero-logit, zero-value sink.

    Edge weights sum to <= 1; all-masked segments have zero weights.
    """
    h = logits.shape[1]
    idx = index[:, None].expand(-1, h)
    work_dtype = torch.float32 if logits.dtype in (torch.float16, torch.bfloat16) else logits.dtype
    logits_w = logits.to(work_dtype)
    max_per_node = torch.zeros((n, h), dtype=work_dtype, device=logits.device)
    max_per_node = max_per_node.scatter_reduce(0, idx, logits_w, reduce="amax", include_self=True)
    ex = torch.exp(logits_w - max_per_node[index])
    denom = torch.exp(-max_per_node).to(ex.dtype).index_add(0, index, ex)
    return ex / denom[index]


def segment_softmax_v0(logits, index, n):
    """Softmax of logits (E, H) over all edges sharing the same receiving node (tag v0.1.0)."""
    h = logits.shape[1]
    idx = index[:, None].expand(-1, h)
    work_dtype = torch.float32 if logits.dtype in (torch.float16, torch.bfloat16) else logits.dtype
    logits_w = logits.to(work_dtype)
    max_per_node = torch.full((n, h), -torch.inf, dtype=work_dtype, device=logits.device)
    max_per_node = max_per_node.scatter_reduce(0, idx, logits_w, reduce="amax", include_self=True)
    ex = torch.exp(logits_w - max_per_node[index])
    denom = torch.zeros((n, h), dtype=ex.dtype, device=logits.device).index_add_(0, index, ex)
    return ex / (denom[index] + 1e-16)


class GraphAttention(nn.Module):
    """Equivariant attention over neighbors (a simplified Equiformer-v2 block).

    Supports two attention modes:
      - 'v1' (default): attention logits include log(envelope(d)) inside segment_softmax with a
        zero-logit, zero-value sink, so edge weights go smoothly to 0 as d -> cutoff.
      - 'v0' (tag v0.1.0): plain neighbor softmax over logits(h[:, 0, :]) followed by
        post-multiplication alpha * envelope(d), matching checkpoints trained under v0.1.0.
    """

    def __init__(self, lmax, c, heads, n_rbf, cutoff, parity=True, edge_dim=0, attention_version="v1"):
        super().__init__()
        assert c % heads == 0
        if attention_version not in VALID_ATTENTION_VERSIONS:
            raise ValueError(f"attention_version must be one of {VALID_ATTENTION_VERSIONS}, got {attention_version!r}")
        self.lmax, self.c, self.heads, self.n_rbf, self.cutoff = lmax, c, heads, n_rbf, cutoff
        self.edge_dim = int(edge_dim)
        self.attention_version = attention_version
        self.radial = MLP([n_rbf + self.edge_dim, 64, (lmax + 1) * 2 * c])
        self.so2_1 = SO2Linear(lmax, 2 * c, c, parity)
        self.logits = MLP([c, c, heads])
        self.gate = Gate(lmax, c)
        self.so2_2 = SO2Linear(lmax, c, c, parity)
        self.out = EquivariantLinear(lmax, c, c)

    def forward(self, x, graph):
        src, dst, dist = graph["src"], graph["dst"], graph["dist"]
        e = src.shape[0]
        w_blocks = graph.get("wigner_blocks")
        x_pair = torch.cat([x[src], x[dst]], dim=-1)
        if w_blocks is not None:
            xe = so3.to_edge_frame_blocks(w_blocks, x_pair)
        else:
            xe = so3.to_edge_frame(graph["wigner"], x_pair)
        rbf, env, log_env = cached_radial_cutoff(graph, dist, self.cutoff, self.n_rbf)
        if self.edge_dim > 0:
            edge_attr = graph.get("edge_attr")
            if edge_attr is None:
                edge_attr = rbf.new_zeros(e, self.edge_dim)
            rbf = torch.cat([rbf, edge_attr.to(rbf.dtype)], dim=-1)
        rad = self.radial(rbf).view(e, self.lmax + 1, 2 * self.c)
        h = self.so2_1(per_l_scale(xe, rad, self.lmax))
        if self.attention_version == "v0":
            alpha = segment_softmax_v0(self.logits(h[:, 0, :]), dst, x.shape[0])  # (E, heads)
            alpha = alpha * env[:, None]
        else:
            alpha = segment_softmax(self.logits(h[:, 0, :]) + log_env[:, None], dst, x.shape[0])  # (E, heads)
        v_edge = self.so2_2(self.gate(h))
        v = (
            so3.from_edge_frame_blocks(w_blocks, v_edge)
            if w_blocks is not None
            else so3.from_edge_frame(graph["wigner"], v_edge)
        )  # (E, S, C)
        v = v.view(e, v.shape[1], self.heads, self.c // self.heads) * alpha[:, None, :, None]
        agg = torch.zeros_like(x).index_add_(0, dst, v.view(e, v.shape[1], self.c).to(x.dtype))
        return self.out(agg)


class Block(nn.Module):
    """x + attention(norm(x)), then x + feedforward(norm(x))."""

    def __init__(self, lmax, c, heads, n_rbf, cutoff, parity=True, edge_dim=0, attention_version="v1"):
        super().__init__()
        self.norm1 = EquivariantRMSNorm(lmax, c)
        self.attn = GraphAttention(
            lmax, c, heads, n_rbf, cutoff, parity, edge_dim=edge_dim, attention_version=attention_version
        )
        self.norm2 = EquivariantRMSNorm(lmax, c)
        self.ff = FeedForward(lmax, c, 2 * c)

    def forward(self, x, graph):
        x = x + self.attn(self.norm1(x), graph)
        return x + self.ff(self.norm2(x))


class TemporalAttention(nn.Module):
    """Each atom attends over its own features in the past k frames.

    Attention weights use only invariants (the l=0 channels and the norm of each l>0 block),
    plus a learned embedding of how many frames back each frame is. The values are mixed per l
    with a linear layer, so the output stays equivariant. The query is the newest frame.
    Input (B, k, N, S, C) -> output (B, N, S, C).
    """

    def __init__(self, lmax, c, heads, k_max=16):
        super().__init__()
        assert c % heads == 0
        self.lmax, self.heads = lmax, heads
        n_inv = c * (lmax + 1)
        self.query = nn.Linear(n_inv, c)
        self.key = nn.Linear(n_inv, c)
        self.age = nn.Embedding(k_max, c)
        self.value = EquivariantLinear(lmax, c, c)
        self.out = EquivariantLinear(lmax, c, c)
        self.norm = EquivariantRMSNorm(lmax, c)

    def invariants(self, h):
        parts = [h[..., 0, :]]
        for l in range(1, self.lmax + 1):
            parts.append(torch.linalg.norm(h[..., l * l:(l + 1) ** 2, :], dim=-2))
        return torch.cat(parts, dim=-1)

    def forward(self, h):
        b, k, n, s, c = h.shape
        hn = self.norm(h.reshape(-1, s, c)).view(b, k, n, s, c)
        inv = self.invariants(hn)  # (B, k, N, n_inv)
        age = self.age(torch.arange(k - 1, -1, -1, device=h.device))  # frame k-1 is the newest (age 0)
        q = self.query(inv[:, -1]).view(b, n, self.heads, -1)
        k_lin = self.key(inv)
        key = (k_lin + age[None, :, None, :].to(k_lin.dtype)).view(b, k, n, self.heads, -1)
        logits = torch.einsum("bnhd,bknhd->bknh", q, key.to(q.dtype)) / math.sqrt(q.shape[-1])
        logits_w = logits.float() if logits.dtype in (torch.float16, torch.bfloat16) else logits
        w = torch.softmax(logits_w, dim=1)  # over frames
        v = self.value(hn.reshape(-1, s, c)).view(b, k, n, s, self.heads, -1)
        mixed = torch.einsum("bknh,bknshd->bnshd", w.to(v.dtype), v).reshape(b * n, s, c)
        return h[:, -1] + self.out(mixed).view(b, n, s, c)
