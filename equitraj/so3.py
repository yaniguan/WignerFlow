"""Rotations of equivariant features (Wigner-D matrices), using e3nn's conventions.

Feature layout used everywhere: x has shape (..., S, C) with S = (lmax+1)^2 and the
components ordered l = 0, 1, ..., lmax, and within each l, m = -l, ..., l.
Index of (l, m) is l*l + l + m.

e3nn uses the y axis as the "pole". So in this file the edge frame is the frame where
the edge vector points along +y. Two facts are used by the SO(2) convolution:
  * after rotating into the edge frame, the spherical harmonics of the edge are nonzero
    only at m = 0;
  * a rotation about the y axis only mixes the components (l, m) and (l, -m).
"""

import torch
from e3nn import o3


def n_components(lmax):
    return (lmax + 1) ** 2


def index(l, m):
    return l * l + l + m


def edge_angles(vec):
    """Euler angles (alpha, beta) such that R(alpha, beta, 0) @ e_y = vec / |vec| (same as e3nn.o3.xyz_to_angles).

    beta uses atan2(sqrt(x^2 + z^2), y) instead of acos(y): acos loses precision when the edge is
    close to the y axis (error ~ sqrt(float eps), about 3e-4 in float32), which breaks equivariance.
    The tiny constant keeps the gradient finite when an edge points exactly along y; the Wigner-D builders
    avoid that point altogether (see _frame_blocks), since the gradient through alpha is wrong there.
    """
    x, y, z = vec[..., 0], vec[..., 1], vec[..., 2]
    alpha = torch.atan2(x, z)
    beta = torch.atan2(torch.sqrt(x * x + z * z + 1e-30), y)
    return alpha, beta


def rotation_about_y(l, theta):
    """Wigner-D of a rotation by theta about the y axis (the pole), written out explicitly.

    It only couples (l, -m) and (l, +m): cos(m theta) on the diagonal, +-sin(m theta) off it.
    theta: (E,) -> (E, 2l+1, 2l+1).
    """
    d = torch.zeros(theta.shape[0], 2 * l + 1, 2 * l + 1, dtype=theta.dtype, device=theta.device)
    d[:, l, l] = 1.0
    for m in range(1, l + 1):
        c, s = torch.cos(m * theta), torch.sin(m * theta)
        lo, hi = l - m, l + m
        d[:, lo, lo] = c
        d[:, lo, hi] = s
        d[:, hi, lo] = -s
        d[:, hi, hi] = c
    return d


_Y_TO_X = {}
_DEGREE_INDEX = {}
_CG_CACHE = {}


def degree_index(lmax, device):
    """Cached long index tensor of length (lmax+1)^2 mapping component s -> degree l."""
    dev = torch.device(device)
    key = (int(lmax), dev)
    if key not in _DEGREE_INDEX:
        with torch.inference_mode(False):
            idx = [l for l in range(int(lmax) + 1) for _ in range(2 * l + 1)]
            _DEGREE_INDEX[key] = torch.tensor(idx, dtype=torch.long, device=dev)
    return _DEGREE_INDEX[key]


def clebsch_gordan(l1, l2, l3, dtype, device):
    """Cached real O(3) Clebsch-Gordan tensor C^{(l1, l2 -> l3)} computed in float64."""
    dev = torch.device(device)
    key = (int(l1), int(l2), int(l3), dtype, dev)
    if key not in _CG_CACHE:
        with torch.inference_mode(False):
            prev = torch.get_default_dtype()
            torch.set_default_dtype(torch.float64)
            try:
                cg = o3.wigner_3j(int(l1), int(l2), int(l3)) * ((2 * int(l3) + 1) ** 0.5)
            finally:
                torch.set_default_dtype(prev)
            _CG_CACHE[key] = cg.to(dtype=dtype, device=dev).contiguous()
    return _CG_CACHE[key]


def y_to_x(l, dtype, device):
    """Wigner-D of the fixed rotation that maps the y axis onto the x axis (-90 deg about z). Cached.

    A rotation about x by beta equals this matrix times a rotation about y by beta times its transpose.
    e3nn's Irrep.D_from_matrix builds its generator tables in torch.get_default_dtype(), so compute the
    constant change-of-basis matrix under float64 before casting to `dtype`.
    """
    dev = torch.device(device)
    key = (l, dtype, dev)
    if key not in _Y_TO_X:
        with torch.inference_mode(False):
            prev = torch.get_default_dtype()
            torch.set_default_dtype(torch.float64)
            try:
                m = torch.tensor([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64)
                irrep = o3.Irrep(l, (-1) ** l)
                d_mat = irrep.D_from_matrix(m)
            finally:
                torch.set_default_dtype(prev)
            _Y_TO_X[key] = d_mat.to(dtype=dtype, device=dev)
    return _Y_TO_X[key]


def _work_dtype(dtype):
    return torch.float64 if dtype == torch.float64 else torch.float32


# Edges with x^2 + z^2 < _POLE_TOL * y^2 lie within ~0.6 deg of the y axis, where alpha is undefined and the
# gradient through (alpha, beta) is wrong (exactly zero on the axis, ~eps / sin(beta) noise next to it).
_POLE_TOL = 1e-4


def _frame_blocks(v, lmax):
    """Per-degree Wigner-D blocks (D_1, ..., D_lmax) of a rotation R with R e_y = v / |v|, each (E, 2l+1, 2l+1).

    Generic edges use R(alpha, beta, 0) = Ry(alpha) Rx(beta). Near the y axis the frame is instead built for
    u = M v = (y, -x, z), where M is the fixed rotation y_to_x (so u is far from the pole), and R = M^T R(u),
    i.e. D = D(M)^T D(u). The two frames differ only by a rotation about the edge, which the SO(2) convolution
    is equivariant to, so outputs are unchanged while the gradient stays smooth through the pole.
    """
    x, y, z = v[..., 0], v[..., 1], v[..., 2]
    near_pole = x * x + z * z < _POLE_TOL * (y * y)
    u = torch.where(near_pole[:, None], torch.stack((y, -x, z), dim=-1), v)
    alpha, beta = edge_angles(u)
    blocks = []
    for l in range(1, lmax + 1):
        j = y_to_x(l, v.dtype, v.device)
        rx = j @ rotation_about_y(l, beta) @ j.T
        dl = rotation_about_y(l, alpha) @ rx
        blocks.append(torch.where(near_pole[:, None, None], j.T @ dl, dl).contiguous())
    return tuple(blocks)


def edge_wigner_blocks(vec, lmax):
    """Compute per-degree Wigner-D blocks (D_1, ..., D_lmax) and m=0 spherical harmonics sh_m0 (E, S).

    Skips allocating off-diagonal zeros in (E, S, S) and runs in at least float32 even under autocast.
    sh_m0[:, l^2:(l+1)^2] holds column index l (m=0) of D_l, i.e. sqrt(4*pi/(2l+1)) * Y_{l,m}(vec/|vec|).
    """
    wdtype = _work_dtype(vec.dtype)
    with torch.autocast(device_type=vec.device.type, enabled=False):
        v = vec.to(wdtype)
        e = v.shape[0]
        s = n_components(lmax)
        sh_m0 = torch.empty((e, s), dtype=wdtype, device=v.device)
        sh_m0[:, 0] = 1.0
        blocks = _frame_blocks(v, lmax)
        for l, dl in enumerate(blocks, start=1):
            sh_m0[:, l * l:(l + 1) * (l + 1)] = dl[:, :, l]
    return blocks, sh_m0


def blocks_from_dense_wigner(d, lmax):
    """Extract compact (blocks, sh_m0) views from an existing dense (E, S, S) Wigner-D tensor."""
    wdtype = _work_dtype(d.dtype)
    dw = d.to(wdtype)
    e, s, _ = dw.shape
    sh_m0 = torch.empty((e, s), dtype=wdtype, device=dw.device)
    sh_m0[:, 0] = 1.0
    blocks = []
    for l in range(1, lmax + 1):
        a, b = l * l, (l + 1) * (l + 1)
        dl = dw[:, a:b, a:b].contiguous()
        blocks.append(dl)
        sh_m0[:, a:b] = dl[:, :, l]
    return tuple(blocks), sh_m0


def edge_wigner(vec, lmax):
    """Block-diagonal Wigner-D matrices D (E, S, S) for the rotation R(alpha, beta, 0) = Ry(alpha) Rx(beta) of each edge.

    to_edge_frame(x) = D^T x  puts the edge along +y;  from_edge_frame(y) = D y  undoes it.
    Built from explicit rotations about y (no matrix exponentials), so it is fast on GPU.
    """
    wdtype = _work_dtype(vec.dtype)
    with torch.autocast(device_type=vec.device.type, enabled=False):
        v = vec.to(wdtype)
        s = n_components(lmax)
        d = torch.zeros(v.shape[0], s, s, dtype=wdtype, device=v.device)
        d[:, 0, 0] = 1.0  # l = 0 is invariant
        for l, dl in enumerate(_frame_blocks(v, lmax), start=1):
            d[:, l * l:(l + 1) * (l + 1), l * l:(l + 1) * (l + 1)] = dl
    return d.to(vec.dtype) if vec.dtype == torch.float64 else d


def to_edge_frame_blocks(blocks, x):
    """Block-diagonal global -> edge frame rotation in FP32/FP64 without zero-block FLOPs."""
    if x.shape[0] == 0 or not blocks:
        return x
    wdtype = _work_dtype(x.dtype)
    with torch.autocast(device_type=x.device.type, enabled=False):
        xw = x.to(wdtype)
        parts = [xw[:, 0:1, :]]
        for l_idx, dl in enumerate(blocks, start=1):
            a, b = l_idx * l_idx, (l_idx + 1) * (l_idx + 1)
            parts.append(torch.bmm(dl.to(wdtype).transpose(1, 2), xw[:, a:b, :]))
        out = torch.cat(parts, dim=1)
    return out.to(x.dtype) if x.dtype == torch.float64 else out


def from_edge_frame_blocks(blocks, y):
    """Block-diagonal edge -> global frame rotation in FP32/FP64 without zero-block FLOPs."""
    if y.shape[0] == 0 or not blocks:
        return y
    wdtype = _work_dtype(y.dtype)
    with torch.autocast(device_type=y.device.type, enabled=False):
        yw = y.to(wdtype)
        parts = [yw[:, 0:1, :]]
        for l_idx, dl in enumerate(blocks, start=1):
            a, b = l_idx * l_idx, (l_idx + 1) * (l_idx + 1)
            parts.append(torch.bmm(dl.to(wdtype), yw[:, a:b, :]))
        out = torch.cat(parts, dim=1)
    return out.to(y.dtype) if y.dtype == torch.float64 else out


def to_edge_frame(d, x):
    """x: (E, S, C) in the global frame -> edge frame."""
    wdtype = _work_dtype(x.dtype)
    with torch.autocast(device_type=x.device.type, enabled=False):
        out = torch.einsum("eij,eic->ejc", d.to(wdtype), x.to(wdtype))
    return out.to(x.dtype) if x.dtype == torch.float64 else out


def from_edge_frame(d, y):
    """y: (E, S, C) in the edge frame -> global frame."""
    wdtype = _work_dtype(y.dtype)
    with torch.autocast(device_type=y.device.type, enabled=False):
        out = torch.einsum("eij,ejc->eic", d.to(wdtype), y.to(wdtype))
    return out.to(y.dtype) if y.dtype == torch.float64 else out


def rotate(x, rotation, lmax):
    """Apply a 3x3 rotation or reflection matrix to features x (..., S, C) with natural parity (-1)^l.

    Used only in tests. In e3nn (>= 0.5) the l=1 components are ordered (x, y, z), so an
    xyz vector can be used directly as an l=1 feature, and D for l=1 equals the matrix itself.
    """
    prev = torch.get_default_dtype()
    work_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    torch.set_default_dtype(work_dtype)
    try:
        irreps = o3.Irreps([(1, (l, (-1) ** l)) for l in range(lmax + 1)])
        d = irreps.D_from_matrix(rotation.to(dtype=work_dtype, device="cpu"))
    finally:
        torch.set_default_dtype(prev)
    return torch.einsum("ij,...jc->...ic", d.to(dtype=x.dtype, device=x.device), x)
