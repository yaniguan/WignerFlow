"""Exact skin-buffered Verlet neighbor-list cache (single-frame and batched).

Mathematical guarantee (triangle inequality on R^3 and minimum-image periodic tori):
At build time t_build, all directed atom pairs (src != dst) with minimum-image distance
    d_ij(t_build) < r_list = r_cutoff + r_skin
are recorded in canonical lexicographic (src, dst) order.

At any subsequent step t, let Delta_r_i = minimum_image(r_i(t) - r_i(t_build), box) and
let d_(1) >= d_(2) be the two largest per-atom displacement norms ||Delta_r_i||_2.
For every pair (i, j) excluded at t_build (d_ij(t_build) >= r_cutoff + r_skin):
    d_ij(t) >= d_ij(t_build) - ||Delta_r_i||_2 - ||Delta_r_j||_2
            >= (r_cutoff + r_skin) - (d_(1) + d_(2)).
Whenever d_(1) + d_(2) < r_skin, we have d_ij(t) > r_cutoff strictly for every excluded
pair. Filtering active edges d_ij(t) < r_cutoff over only the O(|E_list|) candidate list
is therefore 100.0% mathematically identical (same directed edge set in the same
canonical order, and identical displacement vectors) to an O(N^2) brute-force rebuild.
"""

from __future__ import annotations

import torch

from equitraj.neighbors import _check_box, cell_list


def _perpendicular_widths(box: torch.Tensor) -> torch.Tensor:
    a, b, c = box[0], box[1], box[2]
    volume = torch.abs(torch.dot(a, torch.linalg.cross(b, c)))
    return volume / torch.stack([
        torch.linalg.norm(torch.linalg.cross(b, c)),
        torch.linalg.norm(torch.linalg.cross(c, a)),
        torch.linalg.norm(torch.linalg.cross(a, b)),
    ])


class CachedBox:
    """Precomputed periodic box inverse and orthogonal diagonal fastpath."""

    def __init__(self, box: torch.Tensor, r_cutoff: float):
        _check_box(box, r_cutoff)
        self.raw_box = box.detach().clone()
        diag = torch.diagonal(self.raw_box)
        off_diag = self.raw_box - torch.diag(diag)
        self.is_orthogonal = bool((off_diag == 0).all().item())
        if self.is_orthogonal:
            widths = diag.abs()
        else:
            widths = _perpendicular_widths(self.raw_box)
        self.min_width = float(widths.min().item())
        self._diag_f64 = diag.to(torch.float64)
        self._inv_diag_f64 = 1.0 / self._diag_f64
        self._box_f64 = self.raw_box.to(torch.float64)
        self._inv_box_f64 = torch.linalg.inv(self._box_f64)
        self._typed_diag: dict[torch.dtype, tuple[torch.Tensor, torch.Tensor]] = {}
        self._typed_mats: dict[torch.dtype, tuple[torch.Tensor, torch.Tensor]] = {}

    def _get_diag(self, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        pair = self._typed_diag.get(dtype)
        if pair is None:
            if dtype == torch.float64:
                pair = (self._diag_f64, self._inv_diag_f64)
            else:
                d = self.raw_box.diagonal().to(dtype)
                pair = (d, 1.0 / d)
            self._typed_diag[dtype] = pair
        return pair

    def _get_mats(self, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        pair = self._typed_mats.get(dtype)
        if pair is None:
            if dtype == torch.float64:
                pair = (self._box_f64, self._inv_box_f64)
            else:
                b = self.raw_box.to(dtype)
                pair = (b, torch.linalg.inv(b))
            self._typed_mats[dtype] = pair
        return pair

    def effective_skin(self, r_cutoff: float, r_skin: float) -> float:
        if self.is_orthogonal:
            # Coordinate-wise rounding in orthogonal boxes finds the exact closest
            # lattice image globally for any candidate radius r_list > 0.
            return float(r_skin)
        # For skewed triclinic boxes, keep r_cutoff + eff_skin < 0.5 * min_width
        # so fractional rounding remains exact on the candidate shell.
        max_skin = max(0.0, 0.4999 * self.min_width - float(r_cutoff))
        return min(float(r_skin), max_skin)

    def can_use_cell_list(self, r_list: float) -> bool:
        if r_list <= 0:
            return False
        if self.is_orthogonal:
            dims = torch.floor(self._diag_f64.abs() / r_list)
            return bool((dims >= 3).all().item())
        inv_norms = torch.linalg.norm(self._inv_box_f64, dim=0)
        widths = 1.0 / inv_norms
        dims = torch.floor(widths / r_list)
        return bool((dims >= 3).all().item())

    def wrap(self, dr: torch.Tensor) -> torch.Tensor:
        if self.is_orthogonal:
            d, inv_d = self._get_diag(dr.dtype)
            frac = dr * inv_d
            return (frac - torch.round(frac)) * d
        b_mat, inv_b = self._get_mats(dr.dtype)
        frac = dr @ inv_b
        return (frac - torch.round(frac)) @ b_mat


class CachedBatchBox:
    """Precomputed periodic box cache for batched (B, 3, 3) frames."""

    def __init__(self, box: torch.Tensor, r_cutoff: float):
        if box.ndim == 2:
            box = box[None]
        self.raw_box = box.detach().clone()
        self.batch_size = int(self.raw_box.shape[0])
        self.shared = self.batch_size == 1 or bool((self.raw_box == self.raw_box[0:1]).all().item())
        if self.shared:
            self.single = CachedBox(self.raw_box[0], r_cutoff)
            self.per_box = None
            self.all_orthogonal = self.single.is_orthogonal
        else:
            self.single = None
            self.per_box = [CachedBox(self.raw_box[i], r_cutoff) for i in range(self.batch_size)]
            self.all_orthogonal = all(cb.is_orthogonal for cb in self.per_box)
            if self.all_orthogonal:
                self._diags_f64 = torch.stack([cb._diag_f64 for cb in self.per_box], dim=0)
                self._inv_diags_f64 = 1.0 / self._diags_f64
                self._typed_batch_diag: dict[torch.dtype, tuple[torch.Tensor, torch.Tensor]] = {}

    def effective_skins(self, r_cutoff: float, r_skin: float) -> list[float]:
        if self.shared:
            s = self.single.effective_skin(r_cutoff, r_skin)
            return [s] * self.batch_size
        return [cb.effective_skin(r_cutoff, r_skin) for cb in self.per_box]

    def item_cache(self, b_idx: int) -> CachedBox:
        return self.single if self.shared else self.per_box[b_idx]

    def _get_batch_diag(self, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        pair = self._typed_batch_diag.get(dtype)
        if pair is None:
            if dtype == torch.float64:
                pair = (self._diags_f64, self._inv_diags_f64)
            else:
                d = torch.diagonal(self.raw_box, dim1=-2, dim2=-1).to(dtype)
                pair = (d, 1.0 / d)
            self._typed_batch_diag[dtype] = pair
        return pair

    def wrap_nodes(self, dr: torch.Tensor) -> torch.Tensor:
        """Wrap node displacements dr of shape (B, N, 3)."""
        if self.shared:
            return self.single.wrap(dr)
        if self.all_orthogonal:
            d, inv_d = self._get_batch_diag(dr.dtype)
            frac = dr * inv_d[:, None, :]
            return (frac - torch.round(frac)) * d[:, None, :]
        return torch.stack([self.per_box[i].wrap(dr[i]) for i in range(self.batch_size)], dim=0)

    def wrap_edges(self, dr: torch.Tensor, edge_batch: torch.Tensor) -> torch.Tensor:
        """Wrap flat edge vectors dr of shape (E_total, 3) given edge_batch (E_total,)."""
        if self.shared:
            return self.single.wrap(dr)
        if dr.numel() == 0:
            return dr
        if self.all_orthogonal:
            d, inv_d = self._get_batch_diag(dr.dtype)
            d_e = d[edge_batch]
            inv_e = inv_d[edge_batch]
            frac = dr * inv_e
            return (frac - torch.round(frac)) * d_e
        b_mats = torch.stack([cb._get_mats(dr.dtype)[0] for cb in self.per_box], dim=0)[edge_batch]
        inv_mats = torch.stack([cb._get_mats(dr.dtype)[1] for cb in self.per_box], dim=0)[edge_batch]
        frac = torch.bmm(dr[:, None, :], inv_mats).squeeze(1)
        return torch.bmm((frac - torch.round(frac))[:, None, :], b_mats).squeeze(1)


def _skin_guard_eps(dtype: torch.dtype) -> float:
    return 1e-11 if dtype == torch.float64 else 1e-5


def _build_candidates_single(
    pos_det: torch.Tensor,
    box_cache: CachedBox | None,
    r_list: float,
    backend: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build canonical lexicographically sorted (cand_src, cand_dst) within r_list."""
    n = pos_det.shape[0]
    device = pos_det.device
    if n <= 1 or r_list <= 0.0:
        empty = torch.empty(0, dtype=torch.long, device=device)
        return empty, empty

    use_cell = (
        backend == "cell"
        or (backend == "auto" and n > 2048)
    ) and (box_cache is None or box_cache.can_use_cell_list(r_list))

    if use_cell:
        raw_box = None if box_cache is None else box_cache.raw_box
        s, d, _ = cell_list(pos_det, raw_box, r_list, _validate=False)
        if s.numel() > 1:
            order = torch.argsort(s * n + d)
            s, d = s[order], d[order]
        return s, d

    dr = pos_det[:, None, :] - pos_det[None, :, :]
    if box_cache is not None:
        dr = box_cache.wrap(dr)
    d2 = (dr * dr).sum(dim=-1)
    mask = d2 < (r_list * r_list)
    mask.fill_diagonal_(False)
    src, dst = torch.nonzero(mask, as_tuple=True)
    return src, dst


class VerletSkinNeighborList:
    """Mathematically exact Verlet neighbor-list cache using the two-largest-displacements bound.

    Rebuilds the outer candidate list (radius `r_list = r_cutoff + r_skin`) only when
        max_1 ||Delta r_i|| + max_2 ||Delta r_i|| >= r_skin
    (under minimum-image periodic boundaries when `box` is given), or when structural
    metadata (box, shape, device, dtype, or optional `rebuild_every`) changes.
    """

    def __init__(
        self,
        r_cutoff: float,
        r_skin: float = 1.2,
        rebuild_every: int | None = None,
        *,
        backend: str = "auto",
    ):
        if r_cutoff <= 0 or r_skin < 0 or (rebuild_every is not None and rebuild_every < 1):
            raise ValueError("invalid r_cutoff, r_skin, or rebuild_every")
        if backend not in ("auto", "brute", "cell"):
            raise ValueError("backend must be 'auto', 'brute', or 'cell'")
        self.r_cutoff = float(r_cutoff)
        self.r_skin = float(r_skin)
        self.r_list = self.r_cutoff + self.r_skin
        # Aliases for drop-in compatibility with equitraj.neighbors.VerletList
        self.cutoff = self.r_cutoff
        self.skin = self.r_skin
        self.rebuild_every = rebuild_every
        self.backend = backend

        self.reference: torch.Tensor | None = None
        self._box_cache: CachedBox | None = None
        self._last_box_ref: torch.Tensor | None = None
        self._last_box_ver: int = -1
        self._eff_skin: float = self.r_skin
        self.cand_src: torch.Tensor | None = None
        self.cand_dst: torch.Tensor | None = None

        self.age = 0
        self.rebuilds = 0
        self.calls = 0
        self.cache_hits = 0
        self.last_max1_disp = 0.0
        self.last_max2_disp = 0.0

    @property
    def rebuild_fraction(self) -> float:
        return self.rebuilds / self.calls if self.calls > 0 else 0.0

    @property
    def skip_fraction(self) -> float:
        return self.cache_hits / self.calls if self.calls > 0 else 0.0

    def reset(self) -> None:
        """Invalidate cached reference coordinates and candidate pair list."""
        self.reference = None
        self._box_cache = None
        self._last_box_ref = None
        self._last_box_ver = -1
        self.cand_src = None
        self.cand_dst = None
        self.age = 0

    def _needs_rebuild(self, pos_det: torch.Tensor, box: torch.Tensor | None) -> bool:
        inf_mode = torch.is_inference_mode_enabled()
        struct_changed = (
            self.reference is None
            or self.reference.shape != pos_det.shape
            or self.reference.device != pos_det.device
            or self.reference.dtype != pos_det.dtype
            or (self.reference.is_inference() != inf_mode)
            or ((box is None) != (self._box_cache is None))
        )
        box_changed = False
        if box is not None:
            same_box_ref = (
                self._box_cache is not None
                and not box.is_inference()
                and self._last_box_ref is box
                and box._version == self._last_box_ver
            )
            if not same_box_ref:
                if self._box_cache is None or not torch.equal(box, self._box_cache.raw_box):
                    self._box_cache = CachedBox(box, self.r_cutoff)
                    self._eff_skin = self._box_cache.effective_skin(self.r_cutoff, self.r_skin)
                    box_changed = True
                if not box.is_inference():
                    self._last_box_ref = box
                    self._last_box_ver = box._version
                else:
                    self._last_box_ref = None
                    self._last_box_ver = -1
        else:
            if self._box_cache is not None:
                self._box_cache = None
                box_changed = True
            self._last_box_ref = None
            self._last_box_ver = -1
            self._eff_skin = self.r_skin

        if struct_changed or box_changed:
            return True
        if self.rebuild_every is not None and self.age >= self.rebuild_every:
            return True

        n = pos_det.shape[0]
        if n <= 1:
            self.last_max1_disp = 0.0
            self.last_max2_disp = 0.0
            return False

        if self._eff_skin <= 0.0:
            return not bool(torch.equal(pos_det, self.reference))

        disp = pos_det - self.reference
        if self._box_cache is not None:
            disp = self._box_cache.wrap(disp)
        d_sq = (disp * disp).sum(dim=-1)
        top2_sq = torch.topk(d_sq, k=2, largest=True, sorted=True).values
        top2 = torch.sqrt(top2_sq)
        d1 = float(top2[0].item())
        d2 = float(top2[1].item())
        self.last_max1_disp = d1
        self.last_max2_disp = d2
        threshold = max(0.0, self._eff_skin - _skin_guard_eps(pos_det.dtype))
        return (d1 + d2) >= threshold

    def query_with_dist(
        self, pos: torch.Tensor, box: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return active `(src, dst, vec, dist)` with `dist < r_cutoff` (differentiable in `pos`)."""
        pos_det = pos.detach()
        if self._needs_rebuild(pos_det, box):
            r_list_eff = self.r_cutoff + self._eff_skin
            self.cand_src, self.cand_dst = _build_candidates_single(
                pos_det, self._box_cache, r_list_eff, self.backend
            )
            self.reference = pos_det.clone()
            self.age = 0
            self.rebuilds += 1
            self.last_max1_disp = 0.0
            self.last_max2_disp = 0.0
        else:
            self.cache_hits += 1

        self.calls += 1
        self.age += 1

        if self.cand_src.numel() == 0:
            empty_d = pos.new_empty((0,))
            return self.cand_src, self.cand_dst, pos[:0], empty_d

        raw_dr = pos[self.cand_src] - pos[self.cand_dst]
        dr = raw_dr if self._box_cache is None else self._box_cache.wrap(raw_dr)
        d2 = (dr * dr).sum(dim=-1)
        keep = d2 < (self.r_cutoff * self.r_cutoff)
        src_act = self.cand_src[keep]
        dst_act = self.cand_dst[keep]
        vec_act = dr[keep]
        dist_act = torch.linalg.norm(vec_act, dim=-1)
        return src_act, dst_act, vec_act, dist_act

    def __call__(
        self, pos: torch.Tensor, box: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(src, dst, vec)` matching `equitraj.neighbors.brute_force` exactly."""
        src, dst, vec, _ = self.query_with_dist(pos, box)
        return src, dst, vec


class BatchedVerletSkinNeighborList:
    """Vectorized `(B, N, 3)` Verlet skin neighbor-list cache with flat O(B * |E_list|) filtering.

    Eliminates per-replica Python loops on cached steps by evaluating the top-2 atom
    displacements across `(B, N)` in one batched tensor pass and filtering active edges
    across all `B` replicas in a single flat gather.
    """

    def __init__(
        self,
        r_cutoff: float,
        r_skin: float = 1.2,
        rebuild_every: int | None = None,
        *,
        backend: str = "auto",
    ):
        if r_cutoff <= 0 or r_skin < 0 or (rebuild_every is not None and rebuild_every < 1):
            raise ValueError("invalid r_cutoff, r_skin, or rebuild_every")
        self.r_cutoff = float(r_cutoff)
        self.r_skin = float(r_skin)
        self.cutoff = self.r_cutoff
        self.skin = self.r_skin
        self.rebuild_every = rebuild_every
        self.backend = backend

        self.reference: torch.Tensor | None = None  # (B, N, 3)
        self._box_cache: CachedBatchBox | None = None
        self._last_box_ref: torch.Tensor | None = None
        self._last_box_ver: int = -1
        self._eff_skins: torch.Tensor | None = None  # (B,)
        self._ages: torch.Tensor | None = None  # (B,) long

        self._per_src: list[torch.Tensor] = []
        self._per_dst: list[torch.Tensor] = []
        self.cand_src_flat: torch.Tensor | None = None
        self.cand_dst_flat: torch.Tensor | None = None
        self.cand_batch: torch.Tensor | None = None

        self.rebuilds = 0  # total replica rebuilds
        self.calls = 0  # total replica calls
        self.cache_hits = 0  # total replica cache hits
        self.step_calls = 0
        self.step_rebuilds = 0

    @property
    def rebuild_fraction(self) -> float:
        return self.rebuilds / self.calls if self.calls > 0 else 0.0

    @property
    def skip_fraction(self) -> float:
        return self.cache_hits / self.calls if self.calls > 0 else 0.0

    def reset(self) -> None:
        self.reference = None
        self._box_cache = None
        self._last_box_ref = None
        self._last_box_ver = -1
        self._eff_skins = None
        self._ages = None
        self._per_src = []
        self._per_dst = []
        self.cand_src_flat = None
        self.cand_dst_flat = None
        self.cand_batch = None

    def _sync_flat_candidates(self, device: torch.device) -> None:
        if not self._per_src:
            empty = torch.empty(0, dtype=torch.long, device=device)
            self.cand_src_flat = empty
            self.cand_dst_flat = empty
            self.cand_batch = empty
            return
        self.cand_src_flat = torch.cat(self._per_src, dim=0)
        self.cand_dst_flat = torch.cat(self._per_dst, dim=0)
        counts = torch.tensor([s.numel() for s in self._per_src], dtype=torch.long, device=device)
        self.cand_batch = torch.repeat_interleave(
            torch.arange(len(self._per_src), dtype=torch.long, device=device), counts
        )

    def _rebuild_indices(self, pos_det: torch.Tensor, dirty_indices: list[int]) -> None:
        b, n, _ = pos_det.shape
        if len(self._per_src) != b:
            self._per_src = [torch.empty(0, dtype=torch.long, device=pos_det.device) for _ in range(b)]
            self._per_dst = [torch.empty(0, dtype=torch.long, device=pos_det.device) for _ in range(b)]

        # Vectorized multi-replica O(B_dirty * N^2) build when memory is modest (<= 2M pairs)
        can_batch_brute = (
            self.backend != "cell"
            and n <= 1024
            and len(dirty_indices) * n * n <= 2_100_000
            and (self._box_cache is None or self._box_cache.shared)
        )
        if can_batch_brute and len(dirty_indices) > 1 and n > 1:
            idx_t = torch.tensor(dirty_indices, dtype=torch.long, device=pos_det.device)
            sub_pos = pos_det[idx_t]  # (D, N, 3)
            dr = sub_pos[:, :, None, :] - sub_pos[:, None, :, :]
            if self._box_cache is not None:
                dr = self._box_cache.single.wrap(dr)
            d2 = (dr * dr).sum(dim=-1)
            r_lists = (self.r_cutoff + self._eff_skins[idx_t]).view(-1, 1, 1)
            mask = d2 < (r_lists * r_lists)
            eye = torch.eye(n, dtype=torch.bool, device=pos_det.device)[None]
            mask = mask & ~eye
            for local_i, sys_b in enumerate(dirty_indices):
                s_i, d_i = torch.nonzero(mask[local_i], as_tuple=True)
                offset = sys_b * n
                self._per_src[sys_b] = s_i + offset
                self._per_dst[sys_b] = d_i + offset
        else:
            for sys_b in dirty_indices:
                bc = None if self._box_cache is None else self._box_cache.item_cache(sys_b)
                eff_s = float(self._eff_skins[sys_b].item())
                s_i, d_i = _build_candidates_single(
                    pos_det[sys_b], bc, self.r_cutoff + eff_s, self.backend
                )
                offset = sys_b * n
                self._per_src[sys_b] = s_i + offset
                self._per_dst[sys_b] = d_i + offset

        self._sync_flat_candidates(pos_det.device)

    def query_with_dist(
        self, pos: torch.Tensor, box: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return concatenated `(src, dst, vec, dist)` for `pos` `(B, N, 3)` with node offset `b * N`."""
        pos_det = pos.detach()
        b, n, _ = pos_det.shape
        device = pos_det.device

        box_norm = box[None] if (box is not None and box.ndim == 2) else box
        inf_mode = torch.is_inference_mode_enabled()
        struct_changed = (
            self.reference is None
            or self.reference.shape != pos_det.shape
            or self.reference.device != device
            or self.reference.dtype != pos_det.dtype
            or (self.reference.is_inference() != inf_mode)
            or ((box_norm is None) != (self._box_cache is None))
        )
        box_changed = False
        if box_norm is not None:
            same_box_ref = (
                self._box_cache is not None
                and not box_norm.is_inference()
                and self._last_box_ref is box_norm
                and box_norm._version == self._last_box_ver
            )
            if not same_box_ref:
                if (
                    self._box_cache is None
                    or self._box_cache.raw_box.shape != box_norm.shape
                    or not torch.equal(box_norm, self._box_cache.raw_box)
                ):
                    self._box_cache = CachedBatchBox(box_norm, self.r_cutoff)
                    skins = self._box_cache.effective_skins(self.r_cutoff, self.r_skin)
                    self._eff_skins = torch.tensor(skins, dtype=pos_det.dtype, device=device)
                    box_changed = True
                if not box_norm.is_inference():
                    self._last_box_ref = box_norm
                    self._last_box_ver = box_norm._version
                else:
                    self._last_box_ref = None
                    self._last_box_ver = -1
        else:
            if self._box_cache is not None:
                self._box_cache = None
                box_changed = True
            self._last_box_ref = None
            self._last_box_ver = -1
            if self._eff_skins is None or self._eff_skins.shape != (b,) or self._eff_skins.device != device:
                self._eff_skins = torch.full((b,), self.r_skin, dtype=pos_det.dtype, device=device)

        if struct_changed or box_changed:
            self.reference = pos_det.clone()
            self._ages = torch.zeros(b, dtype=torch.long, device=device)
            dirty = list(range(b))
            self._rebuild_indices(pos_det, dirty)
            self.rebuilds += b
            self.step_rebuilds += 1
        else:
            if n <= 1:
                dirty_mask = torch.zeros(b, dtype=torch.bool, device=device)
            else:
                disp = pos_det - self.reference
                if self._box_cache is not None:
                    disp = self._box_cache.wrap_nodes(disp)
                d_sq = (disp * disp).sum(dim=-1)  # (B, N)
                top2 = torch.sqrt(torch.topk(d_sq, k=2, largest=True, sorted=True, dim=-1).values)
                max_sum = top2[:, 0] + top2[:, 1]
                thresholds = (self._eff_skins - _skin_guard_eps(pos_det.dtype)).clamp_min(0.0)
                dirty_mask = (max_sum >= thresholds) | (self._eff_skins <= 0.0)
            if self.rebuild_every is not None:
                dirty_mask = dirty_mask | (self._ages >= self.rebuild_every)

            if bool(dirty_mask.any().item()):
                dirty = torch.nonzero(dirty_mask, as_tuple=False).flatten().tolist()
                self._rebuild_indices(pos_det, dirty)
                self.reference[dirty_mask] = pos_det[dirty_mask]
                self._ages[dirty_mask] = 0
                n_dirty = len(dirty)
                self.rebuilds += n_dirty
                self.cache_hits += b - n_dirty
                self.step_rebuilds += 1
            else:
                self.cache_hits += b

        self.calls += b
        self.step_calls += 1
        self._ages += 1

        if self.cand_src_flat.numel() == 0:
            empty_d = pos.new_empty((0,))
            return self.cand_src_flat, self.cand_dst_flat, pos.reshape(-1, 3)[:0], empty_d

        pos_flat = pos.reshape(b * n, 3)
        raw_dr = pos_flat[self.cand_src_flat] - pos_flat[self.cand_dst_flat]
        dr = raw_dr if self._box_cache is None else self._box_cache.wrap_edges(raw_dr, self.cand_batch)
        d2 = (dr * dr).sum(dim=-1)
        keep = d2 < (self.r_cutoff * self.r_cutoff)
        vec_act = dr[keep]
        return (
            self.cand_src_flat[keep],
            self.cand_dst_flat[keep],
            vec_act,
            torch.linalg.norm(vec_act, dim=-1),
        )

    def min_pair_distance_f64(
        self, pos_f64: torch.Tensor, box: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Exact float64 minimum interatomic distance per replica in O(B * |E_list|).

        Assumes `query_with_dist(pos, box)` has already been called for this frame
        (or calls it if uninitialized) so the outer skin list covers all pairs < r_cutoff.
        Falls back to full O(N^2) only for dilute replicas that have zero pairs within r_cutoff.
        """
        from equitraj.rollout import min_pair_distance

        b, n, _ = pos_f64.shape
        if n <= 1:
            return torch.full((b,), float("inf"), dtype=torch.float64, device=pos_f64.device)
        if self.reference is None or self.reference.shape != pos_f64.shape:
            self.query_with_dist(pos_f64.float(), box)

        out = torch.full((b,), float("inf"), dtype=torch.float64, device=pos_f64.device)
        if self.cand_src_flat is not None and self.cand_src_flat.numel() > 0:
            pos_flat = pos_f64.reshape(b * n, 3)
            raw_dr = pos_flat[self.cand_src_flat] - pos_flat[self.cand_dst_flat]
            dr = raw_dr if self._box_cache is None else self._box_cache.wrap_edges(raw_dr, self.cand_batch)
            d2 = (dr * dr).sum(dim=-1)
            out.scatter_reduce_(0, self.cand_batch, torch.sqrt(d2), reduce="amin", include_self=True)

        # Any replica whose closest pair >= r_cutoff (e.g. dilute ideal gas) falls back to exact O(N^2)
        unresolved = out >= self.r_cutoff
        if bool(unresolved.any().item()):
            idx = torch.nonzero(unresolved, as_tuple=False).flatten()
            sub_box = None if box is None else (box[None].expand(b, 3, 3)[idx] if box.ndim == 2 else box[idx])
            out[idx] = min_pair_distance(pos_f64[idx], sub_box)
        return out

    def __call__(
        self, pos: torch.Tensor, box: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        src, dst, vec, _ = self.query_with_dist(pos, box)
        return src, dst, vec
