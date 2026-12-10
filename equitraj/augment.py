"""Random O(3) augmentation, a random-rotation inference filter and an equivariance probe (issue #125).

These let the non-equivariant baseline (PlainTraj, equitraj/baselines.py) learn rotation symmetry from
data instead of having it built in, FlashMD style:

    random_orthogonal   Haar-random rotations (and, optionally, reflections), one per system
    rotate_windows      rotate positions, velocities and the periodic box of a batch of windows together
    RandomRotationPredictor
                        inference filter: rotate the input by a fresh random R, predict, rotate back
    equivariance_error  max |f(R x) - R f(x)| for one model call, with the flow noise rotated too

Rotating the box rows together with the coordinates keeps the system physically identical: the
minimum image is taken in fractional coordinates (equitraj/neighbors.py), so every relative vector is
rotated exactly. The equivariant model is unchanged by any of this (up to float rounding).
"""

import torch


def random_orthogonal(b, reflections=True, generator=None, dtype=torch.float64, device="cpu"):
    """(b, 3, 3) Haar-distributed rotation matrices; with reflections=True half of them have det = -1."""
    gen_dev = "cpu" if generator is None else generator.device
    a = torch.randn(b, 3, 3, generator=generator, dtype=torch.float64, device=gen_dev)
    q, r = torch.linalg.qr(a)
    q = q * torch.sign(torch.diagonal(r, dim1=-2, dim2=-1))[:, None, :]  # Haar measure on O(3)
    det = torch.linalg.det(q)
    q = q * det.sign()[:, None, None]  # now det = +1 for all (SO(3))
    if reflections:
        flip = torch.rand(b, generator=generator, dtype=torch.float64, device=gen_dev) < 0.5
        q = torch.where(flip[:, None, None], -q, q)
    return q.to(device=device, dtype=dtype)


def _apply(vec, rot):
    """vec (B, ..., 3) -> vec @ R^T per system, i.e. R applied to every vector."""
    b = vec.shape[0]
    flat = vec.reshape(b, -1, 3)
    return (flat @ rot.transpose(1, 2).to(vec.dtype)).reshape(vec.shape)


def rotate_windows(pos, vel, box, rot):
    """Rotate a batch of windows. pos, vel: (B, T, N, 3); box: (B, 3, 3) with rows as box vectors, or None."""
    return _apply(pos, rot), _apply(vel, rot), None if box is None else _apply(box, rot)


def augment_batch(pos, vel, box, reflections=True, generator=None):
    """One random O(3) element (or SO(3) when reflections=False) per window, applied to the whole window."""
    rot = random_orthogonal(pos.shape[0], reflections, generator, dtype=pos.dtype, device=pos.device)
    return rotate_windows(pos, vel, box, rot)


def _rotate_noise(noise, rot, b):
    """Flow noise in normalized units (B*N, 2, 3): rotate both vector channels of every atom."""
    if noise is None:
        return None
    return _apply(noise.reshape(b, -1, 3), rot).reshape(noise.shape)


class RandomRotationPredictor:
    """Inference filter: predict in a randomly rotated (and optionally reflected) frame, then rotate back.

    For an equivariant model this changes nothing. For a plain model it averages away a fixed
    orientation bias across steps (FlashMD's optional random-rotation filter). It has the
    predict() signature that equitraj.rollout.rollout expects from a predictor.
    """

    def __init__(self, model, reflections=True, generator=None, predictor=None):
        self.model = getattr(model, "model", model)
        self.inner = predictor if predictor is not None else model
        self.reflections = reflections
        self.generator = generator

    def predict(self, pos, vel, types, box, masses, noise=None, n_steps=10, **kw):
        b = pos.shape[0]
        rot = random_orthogonal(b, self.reflections, self.generator, dtype=torch.float64, device=pos.device)
        p, v, bx = rotate_windows(pos, vel, box, rot)
        dx, v_new = self.inner.predict(p, v, types, bx, masses, noise=_rotate_noise(noise, rot, b),
                                       n_steps=n_steps, **kw)
        inv = rot.transpose(1, 2)
        return _apply(dx, inv), _apply(v_new, inv)


@torch.no_grad()
def equivariance_error(model, pos, vel, types, box, masses, rot, n_steps=2, generator=None):
    """Max abs difference between f(R x) and R f(x) for one prediction, per output.

    The same flow noise is used for both calls (rotated for the rotated input), so for an equivariant
    model the error is float rounding only. Returns {"dx_A": float, "v_A_per_fs": float}.
    """
    b = pos.shape[0]
    noise = None
    if getattr(model, "head_type", None) == "flow":
        noise = model.com_free_noise(b, types, masses, generator=generator, like=vel[:, -1].reshape(-1, 3))
    dx, v = model.predict(pos, vel, types, box, masses, n_steps=n_steps, noise=noise)
    p, vv, bx = rotate_windows(pos, vel, box, rot)
    dx_r, v_r = model.predict(p, vv, types, bx, masses, n_steps=n_steps, noise=_rotate_noise(noise, rot, b))
    return {"dx_A": float((dx_r - _apply(dx, rot)).abs().max()),
            "v_A_per_fs": float((v_r - _apply(v, rot)).abs().max())}


def n_params(model):
    return sum(p.numel() for p in model.parameters())
