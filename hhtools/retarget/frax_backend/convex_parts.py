# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
#
# Plane-reduced convex part decomposition and internal seam pruning adapted from
# EMR (Apache-2.0): https://github.com/Beat-in-our-hearts/EMR
"""Plane-reduced convex part decomposition for rigid HOI objects.

Decomposes an arbitrary object mesh into convex parts reduced to at most
``max_planes`` (default 32) conservative outer half-spaces per part, with
internal seam-plane identification so interior push-out normals never bounce
between adjacent parts across a shared cut plane:

* When the optional ``emr-hoi`` extra (``coacd``) is installed and enabled,
  runs fixed-seed CoACD decomposition and caches the reduced half-space parts
  to ``<hhtools_cache_dir>/frax-convex-parts/<hash>.npz`` + ``.json`` (no
  pickle, atomic write).
* When ``coacd`` is not installed (default base install), seamlessly falls back
  to a single plane-reduced convex hull (``source="single_hull"``) or analytic
  box (``source="box"``), letting ``FraxScenePipeline`` pair with
  ``cavity_fill``-enhanced :class:`~hhtools.retarget.frax_backend.objects.ObjectSDF`.

This module has zero top-level ``jax``, ``frax``, ``mujoco``, ``torch``, or
``coacd`` imports.
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import logging
import math
import os
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

_log = logging.getLogger(__name__)

__all__ = [
    "CONVEX_PARTS_SCHEMA_VERSION",
    "DEFAULT_CONTACT_TOLERANCE_M",
    "DEFAULT_MAX_PARTS",
    "DEFAULT_MAX_PLANES",
    "MAX_PLANES_PER_PART",
    "ConvexPart",
    "ConvexPartDecomposition",
    "coacd_available",
    "decompose_convex_parts",
    "mark_internal_seam_planes",
    "reduce_convex_hull_planes",
]

CONVEX_PARTS_SCHEMA_VERSION = 7
DEFAULT_MAX_PARTS = 16
DEFAULT_MAX_PLANES = 32
MAX_PLANES_PER_PART = 32
DEFAULT_CONTACT_TOLERANCE_M = 0.002
_INACTIVE_PLANE_OFFSET = 1e6
_COPLANAR_COS = float(math.cos(math.radians(2.0)))
_OPPOSITE_COS = -float(math.cos(math.radians(10.0)))
_TINY = 1e-12


@dataclass(frozen=True)
class ConvexPart:
    """One convex half-space polytope ``{x : normals @ x <= offsets}``."""

    #: ``(M, 3)`` outward unit plane normals (``M <= max_planes``).
    normals: NDArray[np.float64]
    #: ``(M,)`` plane offsets (metres).
    offsets: NDArray[np.float64]
    #: ``(M,)`` True for exterior faces, False for internal cut seams between parts.
    exterior_mask: NDArray[np.bool_]
    #: ``(3,)`` part vertex centroid.
    centroid: NDArray[np.float64]
    #: ``(3,)`` local lower AABB corner.
    bounds_min: NDArray[np.float64]
    #: ``(3,)`` local upper AABB corner.
    bounds_max: NDArray[np.float64]

    @property
    def num_planes(self) -> int:
        return int(self.normals.shape[0])


@dataclass(frozen=True)
class ConvexPartDecomposition:
    """Union of plane-reduced convex parts in the object's scaled local frame."""

    parts: tuple[ConvexPart, ...]
    source: Literal["coacd", "single_hull", "box"]
    max_planes_per_part: int
    seam_planes_marked: int
    contact_tolerance: float = DEFAULT_CONTACT_TOLERANCE_M
    content_hash: str = ""

    def as_ref(self, *, pad_parts: int | None = None, pad_planes: int | None = None) -> dict:
        """Pack parts into fixed-shape arrays for JAX/NumPy distance evaluation."""
        n_parts = len(self.parts)
        k_out = max(n_parts, int(pad_parts) if pad_parts is not None else n_parts, 1)
        m_max = max((p.num_planes for p in self.parts), default=6)
        p_out = max(m_max, int(pad_planes) if pad_planes is not None else m_max, 1)

        normals = np.zeros((k_out, p_out, 3), dtype=np.float64)
        offsets = np.full((k_out, p_out), _INACTIVE_PLANE_OFFSET, dtype=np.float64)
        exterior = np.zeros((k_out, p_out), dtype=np.bool_)
        part_active = np.zeros((k_out,), dtype=np.bool_)

        for k, part in enumerate(self.parts):
            m = part.num_planes
            normals[k, :m] = part.normals
            offsets[k, :m] = part.offsets
            exterior[k, :m] = part.exterior_mask
            part_active[k] = True

        return {
            "normals": normals,
            "offsets": offsets,
            "exterior": exterior,
            "part_active": part_active,
            "contact_tolerance": np.asarray(float(self.contact_tolerance), dtype=np.float64),
        }

    def signed_distance_and_normal(
        self, local_points: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Conservative signed distance and outward unit normal at ``local_points`` ``(..., 3)``.

        * Outside every part: piecewise-smooth (Lipschitz ``C^0`` across plane
          activation boundaries, smooth on each active-plane region) conservative
          supporting-plane distance ``sum(max(r, 0)^2) / ||sum(max(r, 0) n)||
          <= dist(x, P_k)`` (exact on orthogonal faces, edges, and corners).
        * Inside a part: exits through the nearest exposed exterior face (never
          across an internal cut seam or a partially covered strip into an
          adjacent part).
        """
        pts = np.asarray(local_points, dtype=np.float64)
        batch = pts.shape[:-1]
        flat = pts.reshape(-1, 3)
        d, n = _eval_parts_distance_numpy(self.as_ref(), flat)
        return d.reshape(batch), n.reshape(*batch, 3)


def coacd_available() -> bool:
    """Return True when the optional ``coacd`` package is importable."""
    return importlib.util.find_spec("coacd") is not None


def _box_part(lo: NDArray[np.float64], hi: NDArray[np.float64]) -> ConvexPart:
    lo = np.asarray(lo, dtype=np.float64).reshape(3)
    hi = np.asarray(hi, dtype=np.float64).reshape(3)
    normals = np.array(
        [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )
    offsets = np.array([hi[0], -lo[0], hi[1], -lo[1], hi[2], -lo[2]], dtype=np.float64)
    return ConvexPart(
        normals=normals,
        offsets=offsets,
        exterior_mask=np.ones(6, dtype=np.bool_),
        centroid=0.5 * (lo + hi),
        bounds_min=lo.copy(),
        bounds_max=hi.copy(),
    )


def _obb_part(verts: NDArray[np.float64], *, min_half_thickness: float = 1e-3) -> ConvexPart:
    """Tight bounded 6-plane OBB enclosing ``verts`` (handles coplanar / rank-deficient meshes)."""
    center = verts.mean(axis=0)
    centered = verts - center
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    # Ensure right-handed orthonormal frame (3, 3)
    axes = np.asarray(vt, dtype=np.float64)
    if axes.shape[0] < 3:
        axes = np.eye(3, dtype=np.float64)
    if np.linalg.det(axes) < 0.0:
        axes[2] = -axes[2]
    proj = verts @ axes.T  # (V, 3)
    lo_p = proj.min(axis=0)
    hi_p = proj.max(axis=0)
    half_span = 0.5 * (hi_p - lo_p)
    pad = np.maximum(float(min_half_thickness) - half_span, 0.0)
    lo_p = lo_p - pad
    hi_p = hi_p + pad

    normals = np.vstack([axes, -axes])
    offsets = np.concatenate([hi_p, -lo_p])
    # Compute conservative world AABB from the 8 padded OBB corners
    corners_local = np.array(
        [
            [x, y, z]
            for x in (lo_p[0], hi_p[0])
            for y in (lo_p[1], hi_p[1])
            for z in (lo_p[2], hi_p[2])
        ],
        dtype=np.float64,
    )
    corners_world = corners_local @ axes
    return ConvexPart(
        normals=np.ascontiguousarray(normals, dtype=np.float64),
        offsets=np.ascontiguousarray(offsets, dtype=np.float64),
        exterior_mask=np.ones(6, dtype=np.bool_),
        centroid=center.copy(),
        bounds_min=corners_world.min(axis=0),
        bounds_max=corners_world.max(axis=0),
    )


def _normals_are_bounded(normals: NDArray[np.float64], min_support: float = 0.05) -> bool:
    """True iff half-space normals positively span R^3 (so the polytope is bounded).

    By Farkas' lemma, ``{x : n_i . x <= d_i}`` has zero recession cone iff the
    origin lies strictly inside ``conv({n_1, ..., n_m})``.  For unit-normal
    outward facet equations ``a_f . x + b_f <= 0`` of ``ConvexHull(normals)``,
    the inscribed sphere radius around the origin is ``r = -max_f b_f``, so
    every unit direction ``u`` satisfies ``max_i (u . n_i) >= r``.
    """
    from scipy.spatial import ConvexHull, QhullError

    if normals.shape[0] < 4:
        return False
    try:
        hull = ConvexHull(normals)
    except QhullError:
        return False
    eqs = np.asarray(hull.equations, dtype=np.float64)
    if eqs.shape[0] < 4:
        return False
    return bool(float(-np.max(eqs[:, 3])) > float(min_support))


def reduce_convex_hull_planes(
    vertices: NDArray[np.float64],
    *,
    max_planes: int = DEFAULT_MAX_PLANES,
) -> ConvexPart:
    """Build a conservative outer half-space polytope with ``<= max_planes`` faces.

    Every input vertex ``v`` satisfies ``normals @ v <= offsets + 1e-9``.
    Enforces ``6 <= max_planes <= MAX_PLANES_PER_PART`` (32) and handles
    coplanar / rank-deficient meshes via a bounded thin OBB extrusion.
    """
    from scipy.spatial import ConvexHull, QhullError

    max_p = int(max_planes)
    if max_p < 6 or max_p > MAX_PLANES_PER_PART:
        raise ValueError(
            f"max_planes must be in [6, {MAX_PLANES_PER_PART}], got {max_planes!r}"
        )
    verts = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    verts = verts[np.all(np.isfinite(verts), axis=1)]
    if verts.shape[0] == 0:
        raise ValueError("reduce_convex_hull_planes requires at least one finite vertex")

    lo = verts.min(axis=0)
    hi = verts.max(axis=0)
    span = hi - lo
    if verts.shape[0] < 4 or float(np.max(span)) < 1e-9:
        pad = np.maximum(0.5 * (2e-3 - span), 0.0)
        return _box_part(lo - pad, hi + pad)

    # Detect affine rank deficiency (coplanar / collinear meshes) before Qhull.
    centered = verts - verts.mean(axis=0)
    svals = np.linalg.svd(centered, compute_uv=False)
    if svals.size < 3 or float(svals[2]) < max(1e-6, 1e-5 * float(svals[0])):
        return _obb_part(verts)

    hull = None
    for opts in (None, "QJ"):
        try:
            hull = ConvexHull(verts, qhull_options=opts)
            break
        except QhullError:
            continue
    if hull is None or hull.equations.shape[0] == 0:
        return _obb_part(verts)

    hull_verts = verts[hull.vertices]
    eqs = np.asarray(hull.equations, dtype=np.float64)  # (F, 4): n . x + b <= 0
    raw_n = eqs[:, :3]
    norms = np.linalg.norm(raw_n, axis=1, keepdims=True)
    valid = norms[:, 0] > _TINY
    raw_n = raw_n[valid] / norms[valid]
    if raw_n.shape[0] < 4:
        return _obb_part(verts)

    # Deduplicate near-coplanar normals keeping outermost supporting offset max(n . v).
    kept_n: list[NDArray[np.float64]] = []
    for n in raw_n:
        if not kept_n:
            kept_n.append(n)
            continue
        dots = np.asarray(kept_n, dtype=np.float64) @ n
        if float(dots.max()) < _COPLANAR_COS:
            kept_n.append(n)

    n_arr = np.asarray(kept_n, dtype=np.float64)

    # Iteratively merge the most-parallel normal pair until len(n_arr) <= max_p.
    while n_arr.shape[0] > max_p:
        gram = n_arr @ n_arr.T
        np.fill_diagonal(gram, -2.0)
        flat_idx = int(np.argmax(gram))
        i, j = divmod(flat_idx, n_arr.shape[0])
        if i > j:
            i, j = j, i
        avg = n_arr[i] + n_arr[j]
        avg_norm = float(np.linalg.norm(avg))
        merged = avg / avg_norm if avg_norm > _TINY else n_arr[i]
        keep_mask = np.ones(n_arr.shape[0], dtype=bool)
        keep_mask[j] = False
        n_arr[i] = merged
        n_arr = n_arr[keep_mask]

    if not _normals_are_bounded(n_arr):
        return _obb_part(verts)

    # Exact conservative outer offsets: max_{v in hull_verts} (n . v).
    offsets = np.max(hull_verts @ n_arr.T, axis=0)
    return ConvexPart(
        normals=np.ascontiguousarray(n_arr, dtype=np.float64),
        offsets=np.ascontiguousarray(offsets, dtype=np.float64),
        exterior_mask=np.ones(n_arr.shape[0], dtype=np.bool_),
        centroid=hull_verts.mean(axis=0),
        bounds_min=hull_verts.min(axis=0),
        bounds_max=hull_verts.max(axis=0),
    )


def _tangent_basis(normal: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Deterministic right-handed orthonormal basis ``(e1, e2)`` orthogonal to ``normal``."""
    axis = np.zeros(3, dtype=np.float64)
    axis[int(np.argmin(np.abs(normal)))] = 1.0
    e1 = np.cross(axis, normal)
    e1 = e1 / max(float(np.linalg.norm(e1)), _TINY)
    e2 = np.cross(normal, e1)
    e2 = e2 / max(float(np.linalg.norm(e2)), _TINY)
    return e1, e2


def _poly_area_2d(poly: NDArray[np.float64]) -> float:
    if poly.shape[0] < 3:
        return 0.0
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _clip_halfplane_2d(
    poly: NDArray[np.float64], a: NDArray[np.float64], b: float, *, eps: float = 1e-11
) -> NDArray[np.float64]:
    """Clip 2-D convex polygon ``poly`` to the half-plane ``a . xy <= b``."""
    n = int(poly.shape[0])
    if n < 3:
        return np.zeros((0, 2), dtype=np.float64)
    vals = poly @ a - float(b)
    if float(vals.max()) <= eps:
        return poly
    if float(vals.min()) >= -eps:
        return np.zeros((0, 2), dtype=np.float64)
    out: list[NDArray[np.float64]] = []
    for idx in range(n):
        p0 = poly[idx]
        p1 = poly[(idx + 1) % n]
        v0 = float(vals[idx])
        v1 = float(vals[(idx + 1) % n])
        in0 = v0 <= eps
        in1 = v1 <= eps
        if in0:
            out.append(p0)
        if in0 != in1:
            denom = v0 - v1
            if abs(denom) > 1e-15:
                t = max(0.0, min(1.0, v0 / denom))
                out.append(p0 + t * (p1 - p0))
    if len(out) < 3:
        return np.zeros((0, 2), dtype=np.float64)
    return np.asarray(out, dtype=np.float64)


def _part_face_polygon_2d(
    part: ConvexPart,
    face_idx: int,
    p0: NDArray[np.float64],
    e1: NDArray[np.float64],
    e2: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Exact 2-D convex face polygon of plane ``face_idx`` in ``(p0, e1, e2)`` coordinates."""
    span = float(np.linalg.norm(part.bounds_max - part.bounds_min))
    half = max(2.0 * span, 1.0)
    poly = np.array(
        [[-half, -half], [half, -half], [half, half], [-half, half]], dtype=np.float64
    )
    for j in range(part.num_planes):
        if j == face_idx:
            continue
        nj = part.normals[j]
        dj = float(part.offsets[j])
        a = np.array([float(nj @ e1), float(nj @ e2)], dtype=np.float64)
        rhs = dj - float(nj @ p0)
        an = float(np.linalg.norm(a))
        if an <= 1e-12:
            if rhs < -1e-9:
                return np.zeros((0, 2), dtype=np.float64)
            continue
        poly = _clip_halfplane_2d(poly, a / an, (rhs + 1e-9) / an)
        if poly.shape[0] < 3:
            return np.zeros((0, 2), dtype=np.float64)
    return poly


def mark_internal_seam_planes(
    parts: Sequence[ConvexPart],
    part_vertices: Sequence[NDArray[np.float64]],
    *,
    seam_probe_m: float = 0.002,
    plane_tol_m: float = 1e-5,
) -> tuple[tuple[ConvexPart, ...], int]:
    """Identify fully-covered internal cut-seam planes between adjacent convex parts.

    A plane ``(n_i, d_i)`` of part ``k`` is marked non-exterior (internal seam)
    ONLY when exact 2-D convex polygon subtraction proves that the entire face
    polygon, nudged strictly outward by ``seam_probe_m``, is covered by the union
    of neighboring parts sliced with tolerance
    ``slice_tol = min(plane_tol_m, 0.25 * seam_probe_m)``.

    Clamping ``slice_tol < seam_probe_m`` guarantees that:
    * A neighboring part lying *inside* part ``k`` and merely sharing face ``i``
      cannot reach the outward-probed plane and never suppresses an exposed face.
    * Narrow exposed strips (e.g. a 4 mm gap between two neighboring boxes) keep
      non-zero uncovered polygon area and stay exterior; local per-query checks
      suppress only exit rays that enter a neighbor.
    """
    _ = part_vertices  # retained in signature for API compatibility; faces come from half-spaces
    n_parts = len(parts)
    if n_parts <= 1:
        return tuple(parts), 0

    probe_dist = max(float(seam_probe_m), 1e-5)
    slice_tol = max(0.0, min(float(plane_tol_m), 0.25 * probe_dist))
    _MAX_SPLIT_PIECES = 64
    updated: list[ConvexPart] = []
    total_seams = 0
    for k, part in enumerate(parts):
        ext_mask = np.ones(part.num_planes, dtype=np.bool_)
        for i in range(part.num_planes):
            ni = part.normals[i]
            di = float(part.offsets[i])
            p0 = part.centroid + (di - float(ni @ part.centroid)) * ni
            e1, e2 = _tangent_basis(ni)
            face_poly = _part_face_polygon_2d(part, i, p0, e1, e2)
            face_area = _poly_area_2d(face_poly)
            if face_area <= 1e-10:
                continue

            p_probe = p0 + probe_dist * ni
            verts_face = (
                p0[None, :] + face_poly[:, 0:1] * e1[None, :] + face_poly[:, 1:2] * e2[None, :]
            )
            verts_probe = verts_face + probe_dist * ni[None, :]
            f_lo = np.minimum(verts_face.min(axis=0), verts_probe.min(axis=0))
            f_hi = np.maximum(verts_face.max(axis=0), verts_probe.max(axis=0))

            remaining: list[NDArray[np.float64]] = [face_poly]
            bailed = False
            for m, other in enumerate(parts):
                if m == k:
                    continue
                if np.any(f_hi + slice_tol < other.bounds_min) or np.any(
                    f_lo - slice_tol > other.bounds_max
                ):
                    continue
                # Require part m to cover BOTH the original face plane p0 AND the strictly
                # outward probe plane p_probe (via convexity, taking max(nmq.p0, nmq.p_probe)):
                # prevents jumping across real air gaps (e.g. 1.5 mm) as well as inner boxes.
                halfplanes: list[tuple[NDArray[np.float64], float]] = []
                empty_slice = False
                for q in range(other.num_planes):
                    nmq = other.normals[q]
                    dmq = float(other.offsets[q]) + slice_tol
                    aq = np.array([float(nmq @ e1), float(nmq @ e2)], dtype=np.float64)
                    bq = dmq - max(float(nmq @ p0), float(nmq @ p_probe))
                    an = float(np.linalg.norm(aq))
                    if an <= 1e-12:
                        if bq < 0.0:
                            empty_slice = True
                            break
                        continue
                    halfplanes.append((aq / an, bq / an))
                if empty_slice:
                    continue
                if not halfplanes:
                    # Every half-space of part m contains the entire probed plane.
                    remaining = []
                    break

                next_remaining: list[NDArray[np.float64]] = []
                for piece in remaining:
                    inter = piece
                    for aq, bq in halfplanes:
                        inter = _clip_halfplane_2d(inter, aq, bq, eps=0.0)
                        if inter.shape[0] < 3:
                            break
                    if _poly_area_2d(inter) <= 1e-14:
                        next_remaining.append(piece)
                        continue
                    cur = piece
                    for aq, bq in halfplanes:
                        outside = _clip_halfplane_2d(cur, -aq, -bq, eps=0.0)
                        if _poly_area_2d(outside) > 1e-14:
                            next_remaining.append(outside)
                        cur = _clip_halfplane_2d(cur, aq, bq, eps=0.0)
                        if _poly_area_2d(cur) <= 1e-14:
                            break
                    if len(next_remaining) > _MAX_SPLIT_PIECES:
                        bailed = True
                        break
                if bailed:
                    break
                remaining = next_remaining
                if not remaining:
                    break

            if not bailed:
                uncovered_area = sum(_poly_area_2d(p) for p in remaining)
                if uncovered_area <= 1e-14:
                    ext_mask[i] = False
                    total_seams += 1
        updated.append(
            ConvexPart(
                normals=part.normals,
                offsets=part.offsets,
                exterior_mask=ext_mask,
                centroid=part.centroid,
                bounds_min=part.bounds_min,
                bounds_max=part.bounds_max,
            )
        )
    return tuple(updated), total_seams


def _eval_parts_distance_numpy(
    ref: dict, local: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Pure-NumPy evaluation of union-of-convex-parts signed distance and outward unit normal."""
    normals = np.asarray(ref["normals"], dtype=np.float64)  # (K, P, 3)
    offsets = np.asarray(ref["offsets"], dtype=np.float64)  # (K, P)
    exterior = np.asarray(ref["exterior"], dtype=bool)  # (K, P)
    part_active = np.asarray(ref["part_active"], dtype=bool)  # (K,)
    pts = np.asarray(local, dtype=np.float64).reshape(-1, 3)  # (N, 3)
    K = int(normals.shape[0])

    # Signed plane residuals: r[n, k, p] = normals[k, p] . pts[n] - offsets[k, p]
    r = np.einsum("ni,kpi->nkp", pts, normals) - offsets[None, :, :]  # (N, K, P)
    max_r = np.max(r, axis=-1)  # (N, K)
    outside_part = max_r > 0.0

    # Outside conservative supporting plane: d = sum(pos^2) / ||sum(pos * n)||
    pos = np.maximum(r, 0.0)
    w = np.einsum("nkp,kpi->nki", pos, normals)  # (N, K, 3)
    w_norm2 = np.sum(w * w, axis=-1)  # (N, K)
    w_ok = w_norm2 > _TINY
    w_norm = np.sqrt(np.where(w_ok, w_norm2, 1.0))
    sup_d = np.where(w_ok, np.sum(pos * pos, axis=-1) / w_norm, max_r)
    argmax_r = np.argmax(r, axis=-1)  # (N, K)
    k_idx = np.arange(K)[None, :]
    fallback_n = normals[k_idx, argmax_r]  # (N, K, 3)
    sup_n = np.where(w_ok[:, :, None], w / w_norm[:, :, None], fallback_n)

    # Inside: exit through nearest exposed exterior plane (excluding both fully-marked
    # internal seams and partially-covered patches whose projected exit neighborhood is
    # continuously covered along [0, 1 mm] by the union of neighboring parts).
    has_ext = np.any(exterior, axis=-1)  # (K,)
    use_ext = np.where(has_ext[:, None], exterior, True)  # (K, P)
    use_ext_n = np.broadcast_to(use_ext[None, :, :], r.shape).copy()
    active_ks = np.flatnonzero(part_active)
    if active_ks.size > 1:
        _hex_ang = np.arange(6, dtype=np.float64) * (np.pi / 3.0)
        _hex_cos = np.concatenate([[0.0], np.cos(_hex_ang)]) * 2.0e-4  # (7,)
        _hex_sin = np.concatenate([[0.0], np.sin(_hex_ang)]) * 2.0e-4  # (7,)
        _ray_len = 1.0e-3
        _ray_tol = 1.0e-5
        for k in active_ks:
            in_k = np.flatnonzero(~outside_part[:, k])
            if in_k.size == 0:
                continue
            nk = normals[k]  # (P, 3)
            ref_ax = np.where(
                np.abs(nk[:, 0:1]) < 0.9,
                np.array([[1.0, 0.0, 0.0]], dtype=np.float64),
                np.array([[0.0, 1.0, 0.0]], dtype=np.float64),
            )
            e1_k = np.cross(nk, ref_ax)
            e1_k = e1_k / np.maximum(np.linalg.norm(e1_k, axis=-1, keepdims=True), 1e-12)
            e2_k = np.cross(nk, e1_k)
            # 7-ray tangent stencil (center + 6 hex rays at 0.20 mm radius). For each ray
            # x(t) = x_face + u_s + t * n_k (t in [0, 1 mm]), each convex neighbor m yields an
            # exact closed interval [lo_m, hi_m]; union continuity across neighbors is verified
            # analytically (accepts inclined splits while rejecting any air gap > 0.02 mm).
            u7_k = (
                _hex_cos[:, None, None] * e1_k[None, :, :]
                + _hex_sin[:, None, None] * e2_k[None, :, :]
            )  # (7, P, 3)

            step_face_k = np.maximum(-r[in_k, k, :], 0.0)  # (Nk, P)
            x_face_k = (
                pts[in_k, None, :] + step_face_k[:, :, None] * nk[None, :, :]
            )  # (Nk, P, 3)
            other_ms = [int(m) for m in active_ks if m != k]
            n_other = len(other_ms)
            los = np.full((n_other, 7, in_k.size, nk.shape[0]), np.inf, dtype=np.float64)
            his = np.full((n_other, 7, in_k.size, nk.shape[0]), -np.inf, dtype=np.float64)
            # Reduce over neighbor planes q sequentially so NumPy allocates ZERO (Nk, P, P)
            # residual buffers (only (Nk, P) per active plane, skipping padded dummy planes).
            for m_i, m in enumerate(other_ms):
                nm = normals[m]
                off_m = offsets[m]
                lo_m = np.zeros((7, in_k.size, nk.shape[0]), dtype=np.float64)
                hi_m = np.full((7, in_k.size, nk.shape[0]), _ray_len, dtype=np.float64)
                for q in range(nm.shape[0]):
                    nmq = nm[q]
                    if not np.any(nmq):
                        continue
                    r_face_q = x_face_k @ nmq - off_m[q]  # (Nk, P)
                    g_q = nk @ nmq  # (P,)
                    pos_g = g_q > 1e-12
                    neg_g = g_q < -1e-12
                    safe_g = np.where(pos_g | neg_g, g_q, 1.0)
                    sh_q = u7_k @ nmq  # (7, P)
                    for s_i in range(7):
                        r_sq = r_face_q + sh_q[s_i][None, :]
                        t_b = (_ray_tol - r_sq) / safe_g[None, :]
                        par_bad = (~pos_g[None, :]) & (~neg_g[None, :]) & (r_sq > _ray_tol)
                        lo_q = np.where(neg_g[None, :], t_b, np.where(par_bad, np.inf, 0.0))
                        hi_q = np.where(pos_g[None, :], t_b, np.where(par_bad, -np.inf, _ray_len))
                        np.maximum(lo_m[s_i], lo_q, out=lo_m[s_i])
                        np.minimum(hi_m[s_i], hi_q, out=hi_m[s_i])
                los[m_i] = lo_m
                his[m_i] = hi_m
            order = np.argsort(los, axis=0)
            lo_s = np.take_along_axis(los, order, axis=0)
            hi_s = np.take_along_axis(his, order, axis=0)
            reach = np.zeros((7, in_k.size, nk.shape[0]), dtype=np.float64)
            for m_i in range(n_other):
                valid = (lo_s[m_i] <= hi_s[m_i]) & (lo_s[m_i] <= reach)
                reach = np.where(valid, np.maximum(reach, hi_s[m_i]), reach)
            inside_other_k = np.all(reach >= _ray_len, axis=0)
            exposed_k = use_ext_n[in_k, k, :] & (~inside_other_k)
            has_exposed_k = np.any(exposed_k, axis=-1, keepdims=True)
            use_ext_n[in_k, k, :] = np.where(has_exposed_k, exposed_k, use_ext_n[in_k, k, :])

    r_exit = np.where(use_ext_n, r, -1e30)
    exit_idx = np.argmax(r_exit, axis=-1)  # (N, K)
    in_d = np.take_along_axis(r_exit, exit_idx[:, :, None], axis=-1)[..., 0]
    in_n = normals[k_idx, exit_idx]  # (N, K, 3)

    part_d = np.where(outside_part, sup_d, in_d)
    part_n = np.where(outside_part[:, :, None], sup_n, in_n)
    part_d = np.where(part_active[None, :], part_d, 1e30)

    best_k = np.argmin(part_d, axis=-1)  # (N,)
    n_idx = np.arange(pts.shape[0])
    return part_d[n_idx, best_k], part_n[n_idx, best_k]


def _convex_cache_dir(cache_dir: Path | None) -> Path | None:
    if cache_dir is not None:
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            return cache_dir
        except OSError:
            return None
    raw = os.environ.get("HHTOOLS_FRAX_PROXY_CACHE", "").strip()
    if raw.lower() in {"0", "false", "off", "no"}:
        return None
    if raw:
        path = Path(raw) / "convex-parts"
    else:
        try:
            from hhtools.utils.paths import hhtools_cache_dir

            path = hhtools_cache_dir() / "frax-convex-parts"
        except Exception:
            return None
    try:
        path.mkdir(parents=True, exist_ok=True)
        return path
    except OSError:
        return None


def _atomic_write_bytes(target: Path, payload: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        for attempt in range(5):
            try:
                os.replace(tmp_path, target)
                return
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.02 * (attempt + 1))
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _parts_hash(
    verts: NDArray[np.float64],
    faces: NDArray[np.int64],
    *,
    max_parts: int,
    max_planes: int,
    threshold: float,
    seed: int,
    use_coacd: bool,
    coacd_ver: str,
) -> str:
    h = hashlib.sha256()
    header = {
        "schema": CONVEX_PARTS_SCHEMA_VERSION,
        "max_parts": int(max_parts),
        "max_planes": int(max_planes),
        "threshold": round(float(threshold), 6),
        "seed": int(seed),
        "use_coacd": bool(use_coacd),
        "coacd_ver": coacd_ver,
        "n_verts": int(verts.shape[0]),
        "n_faces": int(faces.shape[0]),
    }
    h.update(json.dumps(header, sort_keys=True).encode("utf-8"))
    h.update(np.ascontiguousarray(verts, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(faces, dtype=np.int64).tobytes())
    return h.hexdigest()[:32]


def _load_cached_parts(
    cdir: Path,
    content_hash: str,
    *,
    contact_tolerance: float,
) -> ConvexPartDecomposition | None:
    npz_path = cdir / f"{content_hash}.npz"
    meta_path = cdir / f"{content_hash}.json"
    if not (npz_path.is_file() and meta_path.is_file()):
        return None
    try:
        manifest = json.loads(meta_path.read_text(encoding="utf-8"))
        if (
            int(manifest.get("schema", -1)) != CONVEX_PARTS_SCHEMA_VERSION
            or str(manifest.get("content_hash", "")) != content_hash
        ):
            return None
        source = str(manifest["source"])
        if source not in ("coacd", "single_hull", "box"):
            return None
        n_parts = int(manifest["n_parts"])
        with np.load(npz_path, allow_pickle=False) as data:
            parts: list[ConvexPart] = []
            for k in range(n_parts):
                parts.append(
                    ConvexPart(
                        normals=np.asarray(data[f"n_{k}"], dtype=np.float64),
                        offsets=np.asarray(data[f"d_{k}"], dtype=np.float64),
                        exterior_mask=np.asarray(data[f"e_{k}"], dtype=np.bool_),
                        centroid=np.asarray(data[f"c_{k}"], dtype=np.float64),
                        bounds_min=np.asarray(data[f"lo_{k}"], dtype=np.float64),
                        bounds_max=np.asarray(data[f"hi_{k}"], dtype=np.float64),
                    )
                )
        return ConvexPartDecomposition(
            parts=tuple(parts),
            source=source,  # type: ignore[arg-type]
            max_planes_per_part=int(manifest["max_planes_per_part"]),
            seam_planes_marked=int(manifest["seam_planes_marked"]),
            contact_tolerance=float(contact_tolerance),
            content_hash=content_hash,
        )
    except Exception:
        _log.debug("ignoring corrupt convex-parts cache entry %s", content_hash, exc_info=True)
        return None


def _save_cached_parts(cdir: Path, decomp: ConvexPartDecomposition) -> None:
    arrays: dict[str, NDArray] = {}
    for k, part in enumerate(decomp.parts):
        arrays[f"n_{k}"] = part.normals
        arrays[f"d_{k}"] = part.offsets
        arrays[f"e_{k}"] = part.exterior_mask
        arrays[f"c_{k}"] = part.centroid
        arrays[f"lo_{k}"] = part.bounds_min
        arrays[f"hi_{k}"] = part.bounds_max
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    manifest = {
        "schema": CONVEX_PARTS_SCHEMA_VERSION,
        "content_hash": decomp.content_hash,
        "source": decomp.source,
        "n_parts": len(decomp.parts),
        "max_planes_per_part": decomp.max_planes_per_part,
        "seam_planes_marked": decomp.seam_planes_marked,
    }
    try:
        _atomic_write_bytes(cdir / f"{decomp.content_hash}.npz", buf.getvalue())
        _atomic_write_bytes(
            cdir / f"{decomp.content_hash}.json",
            json.dumps(manifest, sort_keys=True).encode("utf-8"),
        )
    except OSError:
        _log.debug("could not write convex-parts cache %s", decomp.content_hash, exc_info=True)


def decompose_convex_parts(
    vertices: NDArray[np.float64] | None,
    faces: NDArray[np.int64] | None = None,
    *,
    box_half_extents: NDArray[np.float64] | Sequence[float] | None = None,
    max_parts: int = DEFAULT_MAX_PARTS,
    max_planes: int = DEFAULT_MAX_PLANES,
    threshold: float = 0.05,
    seed: int = 0,
    contact_tolerance: float = DEFAULT_CONTACT_TOLERANCE_M,
    use_coacd: bool = True,
    cache_dir: Path | None = None,
    use_cache: bool = True,
) -> ConvexPartDecomposition:
    """Decompose a scaled object mesh into plane-reduced convex parts.

    Uses optional ``coacd`` when available and ``use_coacd=True``; otherwise
    gracefully falls back to a single plane-reduced convex hull (or analytic
    box if ``vertices`` is ``None``).
    """
    max_p = int(max_planes)
    if max_p < 6 or max_p > MAX_PLANES_PER_PART:
        raise ValueError(
            f"max_planes must be in [6, {MAX_PLANES_PER_PART}], got {max_planes!r}"
        )
    max_k = max(1, int(max_parts))
    tol = float(contact_tolerance)
    if not math.isfinite(tol) or tol < 0.0:
        raise ValueError(f"contact_tolerance must be finite and >= 0, got {contact_tolerance!r}")

    if vertices is None:
        if box_half_extents is None:
            raise ValueError("either vertices or box_half_extents must be provided")
        half = np.asarray(box_half_extents, dtype=np.float64).reshape(3)
        part = _box_part(-half, half)
        return ConvexPartDecomposition(
            parts=(part,),
            source="box",
            max_planes_per_part=max_p,
            seam_planes_marked=0,
            contact_tolerance=tol,
            content_hash="",
        )

    verts = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    tris = (
        np.zeros((0, 3), dtype=np.int64)
        if faces is None
        else np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    )
    if verts.shape[0] == 0:
        raise ValueError("decompose_convex_parts requires non-empty vertices")

    has_coacd = bool(use_coacd and tris.shape[0] > 0 and coacd_available())
    coacd_ver = ""
    if has_coacd:
        try:
            import coacd

            coacd_ver = str(getattr(coacd, "__version__", "unknown"))
        except Exception:
            has_coacd = False

    content_hash = _parts_hash(
        verts,
        tris,
        max_parts=max_k,
        max_planes=max_p,
        threshold=float(threshold),
        seed=int(seed),
        use_coacd=has_coacd,
        coacd_ver=coacd_ver,
    )
    cdir = _convex_cache_dir(cache_dir) if use_cache else None
    if cdir is not None:
        cached = _load_cached_parts(cdir, content_hash, contact_tolerance=tol)
        if cached is not None:
            return cached

    parts_list: list[ConvexPart] = []
    part_verts_list: list[NDArray[np.float64]] = []
    source: Literal["coacd", "single_hull", "box"] = "single_hull"

    if has_coacd:
        try:
            import coacd

            if hasattr(coacd, "set_log_level"):
                coacd.set_log_level("error")
            mesh_in = coacd.Mesh(verts, tris)
            raw_parts = coacd.run_coacd(
                mesh_in,
                threshold=float(threshold),
                max_convex_hull=max_k,
                seed=int(seed),
            )
            for pv, _pf in raw_parts:
                pv_arr = np.asarray(pv, dtype=np.float64).reshape(-1, 3)
                if pv_arr.shape[0] >= 4:
                    parts_list.append(reduce_convex_hull_planes(pv_arr, max_planes=max_p))
                    part_verts_list.append(pv_arr)
            if parts_list:
                source = "coacd"
        except Exception:
            _log.warning("coacd decomposition failed; falling back to single hull", exc_info=True)
            parts_list.clear()
            part_verts_list.clear()

    if not parts_list:
        parts_list = [reduce_convex_hull_planes(verts, max_planes=max_p)]
        part_verts_list = [verts]
        source = "single_hull"

    marked_parts, seams = mark_internal_seam_planes(parts_list, part_verts_list)
    decomp = ConvexPartDecomposition(
        parts=marked_parts,
        source=source,
        max_planes_per_part=max_p,
        seam_planes_marked=seams,
        contact_tolerance=tol,
        content_hash=content_hash,
    )
    if cdir is not None:
        _save_cached_parts(cdir, decomp)
    return decomp
