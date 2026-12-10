# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
#
# Orientation-bounded floor support points (Eq. 3) and 1-2 link bounding
# capsules (Eq. 4) adapted from EMR (Apache-2.0):
# https://github.com/Beat-in-our-hearts/EMR
"""Automatic arbitrary-URDF geometry proxies for FRAX/EMR constraints.

Builds and caches two lightweight collision representations directly from any
``URDFRobotModel`` without hand-authored per-robot geometry files:

1. **Orientation-bounded floor support points (EMR Eq. 3)** — greedy set cover
   over a Fibonacci sphere of unit directions on each link's convex hull
   vertices (union of MuJoCo collision + visual geometry, matching
   :mod:`hhtools.analysis.emr_eval`). Split into:

   * ``foot_floor_points`` — all foot links (``feet.*_contact_link`` /
     ``ik_map.*_ankle`` plus *all* kinematic descendants such as toes),
   * ``body_floor_points`` — non-foot links (catching hands, knees, head,
     torso shells during crouch/kneel/crawl).

2. **1–2 bounding capsules per link (EMR Eq. 4) + false-contact filtering** —
   minimum-volume Nelder-Mead capsule fitting (automatically fitting 2
   capsules with exact convex-hull cut-plane cross-sections on wide/flat links
   and 1 capsule on slender links, with safe radius shrink floor
   ``max(r - shrink_m, 0.5 * r, 1e-3)``), candidate pairs derived from the
   collapsed active-link kinematic graph (distance >= 2 across branches and
   >= 3 on same chains after folding geometry-less bodies), and fixed-seed
   random-pose mesh checks to filter permanent CAD seam overlaps and
   rest-pose capsule-only cutout false contacts.

All results are persisted in ``<hhtools cache>/frax-proxies/`` using content-
addressed ``.npz`` + ``.json`` manifests (strictly no pickle) with atomic
fsync-and-replace writes.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import tempfile
import threading
import time
import types
import weakref
import xml.etree.ElementTree as ET
from collections import OrderedDict, deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from hhtools.robot.loader import URDFRobotModel

_log = logging.getLogger(__name__)

__all__ = [
    "CapsuleSpec",
    "PROXY_SCHEMA_VERSION",
    "RobotGeometryProxies",
    "build_robot_geometry_proxies",
    "fit_floor_support_points",
    "fit_link_capsules",
    "foot_sole_edge_points",
    "sample_sole_edge_points",
]

PROXY_SCHEMA_VERSION = 5

DEFAULT_FLOOR_EPS_M = 1e-3
DEFAULT_BODY_FLOOR_EPS_M = 2e-3
DEFAULT_FLOOR_DIRS = 10_000
DEFAULT_BODY_FLOOR_DIRS = 2_500
DEFAULT_FOOT_MAX_POINTS: int | None = 128
DEFAULT_BODY_MAX_POINTS: int | None = 48
DEFAULT_CAPSULE_SHRINK_M = 0.005
DEFAULT_RANDOM_POSE_SAMPLES = 256
DEFAULT_EXCLUDE_MAX_TREE_DIST = 4
DEFAULT_RANDOM_SEED = 0

_MAX_FLOOR_DIRS = 100_000
_DIR_CHUNK_SIZE = 1_024
_CAPSULE_SPLIT_ASPECT = 0.40
_CAPSULE_SPLIT_FLATNESS = 1.5
_CAPSULE_SPLIT_MIN_WIDTH_M = 0.04
_CAPSULE_SPLIT_VOL_RATIO = 0.90

_MIN_ROBOT_HEIGHT_M = 0.05
_MAX_ROBOT_HEIGHT_M = 5.0

_MEMO_LOCK = threading.RLock()
_MEMO: OrderedDict[str, RobotGeometryProxies] = OrderedDict()
_BUILD_LOCKS_GUARD = threading.Lock()
_BUILD_LOCKS: weakref.WeakValueDictionary[str, threading.Lock] = weakref.WeakValueDictionary()
_MAX_MEMO = 16


@dataclass(frozen=True)
class CapsuleSpec:
    """One bounding capsule expressed in its owning URDF link frame."""

    p0: tuple[float, float, float]
    p1: tuple[float, float, float]
    radius: float


@dataclass(frozen=True)
class RobotGeometryProxies:
    """Complete fitted floor-point and capsule proxies for one robot."""

    robot_name: str
    content_hash: str
    foot_links: tuple[str, ...]
    #: Link name -> (P, 3) floor support points in the link frame (feet).
    foot_floor_points: Mapping[str, NDArray[np.float64]]
    #: Link name -> (P, 3) floor support points in the link frame (non-foot links).
    body_floor_points: Mapping[str, NDArray[np.float64]]
    #: Link name -> 1 or 2 bounding capsules in the link frame.
    capsules: Mapping[str, tuple[CapsuleSpec, ...]]
    #: Candidate self-collision link pairs (sorted tuples) after exclude filtering.
    capsule_pairs: tuple[tuple[str, str], ...]
    #: Excluded pairs (CAD seam overlaps / capsule-only cutout false contacts).
    exclude_pairs: tuple[tuple[str, str], ...] = ()
    #: Diagnostics recorded during fitting (timings, max support error, counts).
    meta: Mapping[str, Any] = field(default_factory=dict)

    def signature(self) -> str:
        return self.content_hash


# ---------------------------------------------------------------------------
# Eq. 3: Orientation-bounded floor support points
# ---------------------------------------------------------------------------


def _fibonacci_directions(n_dirs: int) -> NDArray[np.float64]:
    """``(n_dirs, 3)`` quasi-uniform unit vectors on the sphere."""
    n = max(64, min(int(n_dirs), _MAX_FLOOR_DIRS))
    i = np.arange(n, dtype=np.float64) + 0.5
    z = 1.0 - 2.0 * i / n
    r = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    phi = np.pi * (1.0 + math.sqrt(5.0)) * i
    return np.column_stack([r * np.cos(phi), r * np.sin(phi), z])


def _convex_hull_vertices(points: NDArray[np.float64]) -> NDArray[np.float64]:
    """Unique convex-hull vertices of ``points``, with Qhull ``QJ`` thin-plate fallback."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if pts.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float64)
    # 0.1 mm quantization removes duplicate STL vertices cleanly before Qhull.
    if pts.shape[0] > 512:
        _, idx = np.unique(np.round(pts * 1e4).astype(np.int64), axis=0, return_index=True)
        uniq = pts[np.sort(idx)]
    else:
        uniq = np.unique(np.round(pts, 7), axis=0)
    if uniq.shape[0] <= 4:
        return uniq
    from scipy.spatial import ConvexHull, QhullError

    try:
        hull = ConvexHull(uniq)
        return uniq[np.sort(hull.vertices)]
    except (QhullError, ValueError):
        try:
            hull = ConvexHull(uniq, qhull_options="QJ")
            return uniq[np.sort(hull.vertices)]
        except (QhullError, ValueError):
            return uniq


def fit_floor_support_points(
    points: NDArray[np.float64],
    *,
    eps_m: float = DEFAULT_FLOOR_EPS_M,
    n_dirs: int = DEFAULT_FLOOR_DIRS,
    max_points: int | None = DEFAULT_FOOT_MAX_POINTS,
    directions: NDArray[np.float64] | None = None,
    is_hull: bool = False,
) -> tuple[NDArray[np.float64], float]:
    """Select an orientation-bounded subset of hull vertices (EMR Eq. 3).

    Guarantees that for every unit direction ``d`` in the Fibonacci sphere,
    ``min_{p in selected} (p . d) - min_{v in points} (v . d) <= eps_m``
    when ``max_points`` is ``None`` or large enough to cover the hull.

    Returns ``(selected_points [K, 3], max_error_m)``.
    """
    eps = float(eps_m)
    if not math.isfinite(eps) or eps <= 0.0:
        raise ValueError(f"eps_m must be positive and finite, got {eps_m!r}")
    hv = (
        np.asarray(points, dtype=np.float64).reshape(-1, 3)
        if is_hull
        else _convex_hull_vertices(points)
    )
    if hv.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float64), 0.0
    cap = hv.shape[0] if max_points is None else max(1, int(max_points))
    if hv.shape[0] <= min(cap, 12):
        return hv.copy(), 0.0

    dirs = _fibonacci_directions(n_dirs) if directions is None else directions
    n_d = int(dirs.shape[0])
    # Chunked float32 argmin keeps peak memory bounded even for dense uploaded CAD hulls.
    hv32 = hv.astype(np.float32, copy=False)
    dirs32 = dirs.astype(np.float32, copy=False)
    ext_parts: list[NDArray[np.intp]] = []
    for start in range(0, n_d, _DIR_CHUNK_SIZE):
        chunk = dirs32[start : start + _DIR_CHUNK_SIZE]
        ext_parts.append(np.argmin(hv32 @ chunk.T, axis=0))
    extremes = np.unique(np.concatenate(ext_parts))
    cand_hv = hv[extremes]
    # Exact float64 minimum support values over all hull candidates, computed in chunks.
    s_min = np.empty(n_d, dtype=np.float64)
    for start in range(0, n_d, _DIR_CHUNK_SIZE):
        end = min(start + _DIR_CHUNK_SIZE, n_d)
        s_min[start:end] = np.min(cand_hv @ dirs[start:end].T, axis=0)

    # Cap dense candidate sets (e.g. smooth high-poly spheres) via quantized deduplication
    # before allocating the (C, N_dir) boolean cover matrix so candidate count stays <= 2048.
    reduced = False
    if cand_hv.shape[0] > 2048:
        step = max(eps * 0.25, 1e-4)
        _, keep = np.unique(np.round(cand_hv / step).astype(np.int64), axis=0, return_index=True)
        cand_hv = cand_hv[np.sort(keep)]
        if cand_hv.shape[0] > 2048:
            # Deterministic stride subsample preserving spatial spread.
            pick = np.linspace(0, cand_hv.shape[0] - 1, 2048, dtype=np.int64)
            cand_hv = cand_hv[pick]
        reduced = True

    # Build cover against max(s_min + eps, s_min_cand + 1e-12): preserves the exact eps bound
    # whenever a reduced candidate is within eps of the unreduced hull, while guaranteeing
    # every direction stays coverable by at least one candidate if the 2048 cap clipped it.
    s_min_cand = np.empty(n_d, dtype=np.float64) if reduced else s_min
    cover = np.empty((cand_hv.shape[0], n_d), dtype=bool)
    for start in range(0, n_d, _DIR_CHUNK_SIZE):
        end = min(start + _DIR_CHUNK_SIZE, n_d)
        proj_c = cand_hv @ dirs[start:end].T
        if reduced:
            s_min_cand[start:end] = np.min(proj_c, axis=0)
            thresh = np.maximum(s_min[start:end] + eps, s_min_cand[start:end] + 1e-12)
        else:
            thresh = s_min[start:end] + eps
        cover[:, start:end] = proj_c <= thresh[None, :]

    uncovered = np.ones(n_d, dtype=bool)
    counts = np.count_nonzero(cover, axis=1).astype(np.int64)
    selected: list[int] = []

    # Incremental greedy set cover: each covered direction is subtracted at most once
    # across the entire loop -> O(C * N_dir) total instead of O(K * C * N_dir).
    while len(selected) < cap:
        best = int(np.argmax(counts))
        if counts[best] <= 0:
            break
        selected.append(best)
        newly = cover[best] & uncovered
        if not np.any(newly):
            break
        uncovered &= ~newly
        if not np.any(uncovered):
            break
        counts -= np.count_nonzero(cover[:, newly], axis=1)

    sel_arr = np.asarray(selected, dtype=np.int64)
    if sel_arr.size == 0:
        sel_arr = np.array([0], dtype=np.int64)
    sel_pts = cand_hv[sel_arr]
    max_err = 0.0
    for start in range(0, n_d, _DIR_CHUNK_SIZE):
        end = min(start + _DIR_CHUNK_SIZE, n_d)
        sel_min_c = np.min(sel_pts @ dirs[start:end].T, axis=0)
        max_err = max(max_err, float(np.max(sel_min_c - s_min[start:end])))
    return sel_pts.copy(), max(0.0, max_err)


# ---------------------------------------------------------------------------
# Eq. 4: 1–2 bounding capsules per link
# ---------------------------------------------------------------------------


def _points_to_segment_dist(
    pts: NDArray[np.float64],
    a: NDArray[np.float64],
    b: NDArray[np.float64],
) -> NDArray[np.float64]:
    ab = b - a
    ab2 = float(np.dot(ab, ab))
    if ab2 <= 1e-18:
        return np.linalg.norm(pts - a, axis=1)
    t = np.clip(((pts - a) @ ab) / ab2, 0.0, 1.0)
    return np.linalg.norm(pts - (a + np.outer(t, ab)), axis=1)


def _capsule_volume(a: NDArray[np.float64], b: NDArray[np.float64], r: float) -> float:
    return float(math.pi * r * r * float(np.linalg.norm(b - a)) + (4.0 / 3.0) * math.pi * (r**3))


_CAPSULE_OPT_DIRS = _fibonacci_directions(320)


def _fit_single_capsule_raw(
    points: NDArray[np.float64],
    *,
    is_hull: bool = False,
) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
    """Fit minimum-volume enclosing capsule (unshrunk) on convex hull vertices."""
    from scipy.optimize import minimize

    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    hv = pts if is_hull else _convex_hull_vertices(pts)
    if hv.shape[0] == 0:
        z = np.zeros(3, dtype=np.float64)
        return z, z, 1e-3

    mean = np.mean(hv, axis=0)
    centered = hv - mean
    if hv.shape[0] < 3 or float(np.max(np.abs(centered))) < 1e-6:
        r_raw = max(float(np.max(np.linalg.norm(centered, axis=1))), 1e-3)
        return mean.copy(), mean.copy(), r_raw

    # Subsample huge CAD hulls to <= ~250 extreme vertices during Nelder-Mead, then
    # compute the exact final enclosing radius over all hull vertices.
    if hv.shape[0] > 256:
        ext_idx = np.unique(np.argmax(hv @ _CAPSULE_OPT_DIRS.T, axis=0))
        hv_opt = hv[ext_idx]
    else:
        hv_opt = hv

    _, _, vt = np.linalg.svd(hv_opt - np.mean(hv_opt, axis=0), full_matrices=False)
    axis = vt[0]
    t = (hv_opt - mean) @ axis
    t_min, t_max = float(np.min(t)), float(np.max(t))

    # Fast 1D grid along principal axis for best initial segment before Nelder-Mead.
    best_vol = float("inf")
    best_a = mean + t_min * axis
    best_b = mean + t_max * axis
    for frac in (0.0, 0.25, 0.5, 0.75, 0.9, 1.0):
        a0 = mean + (frac * t_min) * axis
        b0 = mean + (frac * t_max) * axis
        r0 = float(np.max(_points_to_segment_dist(hv_opt, a0, b0)))
        v0 = _capsule_volume(a0, b0, r0)
        if v0 < best_vol:
            best_vol, best_a, best_b = v0, a0, b0

    def _cost(z: NDArray[np.float64]) -> float:
        a, b = z[:3], z[3:]
        r = float(np.max(_points_to_segment_dist(hv_opt, a, b)))
        return _capsule_volume(a, b, r)

    # Refine 6-DoF endpoints with translation-invariant Nelder-Mead simplex (EMR Eq. 4).
    z_init = np.concatenate([best_a, best_b])
    step = max(0.05 * (t_max - t_min), 5e-3)
    simplex = np.tile(z_init, (7, 1))
    for k in range(6):
        simplex[k + 1, k] += step
    res = minimize(
        _cost,
        z_init,
        method="Nelder-Mead",
        options={"initial_simplex": simplex, "maxiter": 350, "xatol": 2e-4, "fatol": 1e-9},
    )
    a_opt, b_opt = res.x[:3], res.x[3:]
    r_opt = float(np.max(_points_to_segment_dist(hv_opt, a_opt, b_opt)))
    if _capsule_volume(a_opt, b_opt, r_opt) < best_vol:
        best_a, best_b = a_opt, b_opt
    r_final = max(float(np.max(_points_to_segment_dist(hv, best_a, best_b))), 1e-3)
    return best_a, best_b, r_final


def _make_capsule_spec(
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    r_raw: float,
    shrink_m: float,
) -> CapsuleSpec:
    """Build a ``CapsuleSpec`` with the safe radius shrink floor."""
    sh = float(shrink_m)
    if not math.isfinite(sh) or sh < 0.0:
        raise ValueError(f"shrink_m must be finite and non-negative, got {shrink_m!r}")
    r_eff = max(float(r_raw) - sh, 0.5 * float(r_raw), 1e-3)
    return CapsuleSpec(
        p0=(float(a[0]), float(a[1]), float(a[2])),
        p1=(float(b[0]), float(b[1]), float(b[2])),
        radius=float(r_eff),
    )


def _hull_cut_section_and_samples(
    hv: NDArray[np.float64],
    u: NDArray[np.float64],
    cut: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Intersect convex-hull edges with plane ``u = cut`` and return dense verification samples.

    Including the cut-plane cross-section in both split halves guarantees that
    ``conv(lo) union conv(hi) == conv(hv)``, preventing interior gaps on sparse
    hulls such as box corners or low-poly flat torso plates.
    """
    from scipy.spatial import ConvexHull, QhullError

    simplices: NDArray[np.intp] | None = None
    if hv.shape[0] >= 4:
        try:
            simplices = ConvexHull(hv).simplices
        except (QhullError, ValueError):
            try:
                simplices = ConvexHull(hv, qhull_options="QJ").simplices
            except (QhullError, ValueError):
                simplices = None

    section_list: list[NDArray[np.float64]] = []
    verify_chunks: list[NDArray[np.float64]] = [hv]

    if simplices is not None and simplices.shape[0] > 0:
        # Facet centroids
        verify_chunks.append(np.mean(hv[simplices], axis=1))
        # Unique undirected hull edges
        edges_raw = np.vstack([simplices[:, [0, 1]], simplices[:, [1, 2]], simplices[:, [0, 2]]])
        edges_sorted = np.sort(edges_raw, axis=1)
        edges = np.unique(edges_sorted, axis=0)
        ei, ej = edges[:, 0], edges[:, 1]
        verify_chunks.append(0.5 * (hv[ei] + hv[ej]))
        du_i = u[ei] - cut
        du_j = u[ej] - cut
        cross = (du_i * du_j) < 0.0
        if np.any(cross):
            ci, cj = ei[cross], ej[cross]
            alpha = -du_i[cross] / (du_j[cross] - du_i[cross])
            section_pts = hv[ci] + alpha[:, None] * (hv[cj] - hv[ci])
            section_list.append(section_pts)
            verify_chunks.append(section_pts)
    else:
        # Degenerate coplanar / low-rank hull: intersect all lo-hi vertex pairs.
        lo_idx = np.flatnonzero(u < cut)
        hi_idx = np.flatnonzero(u > cut)
        if lo_idx.size > 0 and hi_idx.size > 0 and lo_idx.size * hi_idx.size <= 4096:
            ii, jj = np.meshgrid(lo_idx, hi_idx, indexing="ij")
            ci, cj = ii.ravel(), jj.ravel()
            alpha = (cut - u[ci]) / (u[cj] - u[ci])
            section_pts = hv[ci] + alpha[:, None] * (hv[cj] - hv[ci])
            section_list.append(section_pts)
            verify_chunks.append(section_pts)

    on_plane = hv[np.abs(u - cut) <= 1e-9]
    if on_plane.shape[0] > 0:
        section_list.append(on_plane)

    section = np.vstack(section_list) if section_list else np.zeros((0, 3), dtype=np.float64)
    verify_pts = np.vstack(verify_chunks)
    return section, verify_pts


def _fit_single_capsule(
    points: NDArray[np.float64],
    *,
    shrink_m: float = DEFAULT_CAPSULE_SHRINK_M,
    is_hull: bool = False,
) -> CapsuleSpec:
    """Fit one tight bounding capsule along ``points`` with safe radius shrink floor."""
    a, b, r_raw = _fit_single_capsule_raw(points, is_hull=is_hull)
    return _make_capsule_spec(a, b, r_raw, shrink_m)


def fit_link_capsules(
    points: NDArray[np.float64],
    *,
    n_capsules: int | str = "auto",
    shrink_m: float = DEFAULT_CAPSULE_SHRINK_M,
    is_hull: bool = False,
) -> tuple[CapsuleSpec, ...]:
    """Fit 1 or 2 tight bounding capsules to a link's surface points (EMR Eq. 4).

    With ``n_capsules="auto"``, wide/flat links (e.g., palms, feet, flat torso
    plates) are split into 2 capsules along the secondary principal axis (with
    exact cut-plane cross-section vertices included in both halves so the union
    encloses the full convex hull) when the pair meaningfully reduces bounding
    volume (<= 90% of 1-capsule volume) and passes full-hull coverage checks.
    """
    if n_capsules not in ("auto", 1, 2):
        raise ValueError(f"n_capsules must be 'auto', 1, or 2, got {n_capsules!r}")
    sh = float(shrink_m)
    if not math.isfinite(sh) or sh < 0.0:
        raise ValueError(f"shrink_m must be finite and non-negative, got {shrink_m!r}")
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if pts.shape[0] == 0:
        return ()
    hv = pts if is_hull else _convex_hull_vertices(pts)
    if hv.shape[0] < 6:
        return (_fit_single_capsule(hv, shrink_m=shrink_m, is_hull=True),)

    mean = np.mean(hv, axis=0)
    centered = hv - mean
    _, svals, vt = np.linalg.svd(centered, full_matrices=False)
    try_two = False
    force_two = n_capsules == 2
    if force_two:
        try_two = True
    elif n_capsules == "auto" and len(svals) == 3 and svals[0] > 1e-6:
        extents = np.ptp(centered @ vt.T, axis=0)  # (e1, e2, e3)
        aspect_w = float(svals[1] / svals[0])
        flatness = float(svals[1] / max(float(svals[2]), 1e-6))
        if (
            aspect_w >= _CAPSULE_SPLIT_ASPECT
            and flatness >= _CAPSULE_SPLIT_FLATNESS
            and float(extents[1]) >= _CAPSULE_SPLIT_MIN_WIDTH_M
        ):
            try_two = True

    one_a, one_b, one_r = _fit_single_capsule_raw(hv, is_hull=True)
    one_spec = (_make_capsule_spec(one_a, one_b, one_r, shrink_m),)
    if not try_two:
        return one_spec

    # Split along secondary axis vt[1] using 1D 2-means initialized at median.
    u = centered @ vt[1]
    cut = float(np.median(u))
    for _ in range(15):
        m_lo = u <= cut
        m_hi = ~m_lo
        if not np.any(m_lo) or not np.any(m_hi):
            break
        new_cut = 0.5 * (float(np.mean(u[m_lo])) + float(np.mean(u[m_hi])))
        if abs(new_cut - cut) < 1e-9:
            break
        cut = new_cut
    lo_raw = hv[u <= cut]
    hi_raw = hv[u > cut]
    # Include exact hull cross-section at u = cut in both halves so the two half-hulls
    # cover 100% of the full convex hull with zero interior gap. If either side is too small
    # or the cut-plane intersection cannot be constructed, fall back to 1 capsule.
    section_pts, verify_pts = (
        _hull_cut_section_and_samples(hv, u, cut)
        if lo_raw.shape[0] >= 3 and hi_raw.shape[0] >= 3
        else (np.zeros((0, 3), dtype=np.float64), hv)
    )
    if section_pts.shape[0] == 0:
        return one_spec
    lo = np.vstack([lo_raw, section_pts])
    hi = np.vstack([hi_raw, section_pts])

    a0, b0, r0 = _fit_single_capsule_raw(lo, is_hull=False)
    a1, b1, r1 = _fit_single_capsule_raw(hi, is_hull=False)

    # Verify full-hull coverage BEFORE shrinking radii or comparing volumes.
    d_union = np.minimum(
        _points_to_segment_dist(verify_pts, a0, b0) - r0,
        _points_to_segment_dist(verify_pts, a1, b1) - r1,
    )
    v1 = _capsule_volume(one_a, one_b, one_r)
    v2 = _capsule_volume(a0, b0, r0) + _capsule_volume(a1, b1, r1)
    if float(np.max(d_union)) > 1e-3 or (not force_two and v2 > _CAPSULE_SPLIT_VOL_RATIO * v1):
        return one_spec

    return (
        _make_capsule_spec(a0, b0, r0, shrink_m),
        _make_capsule_spec(a1, b1, r1, shrink_m),
    )


# ---------------------------------------------------------------------------
# Kinematic graph, random-pose false-contact filtering, and disk caching
# ---------------------------------------------------------------------------


def _foot_descendant_links(robot: URDFRobotModel) -> tuple[str, ...]:
    """Foot links: declared contact/ankle links plus all kinematic descendants."""
    preset = robot.preset
    raw_feet = getattr(preset, "feet", None)
    feet = raw_feet if isinstance(raw_feet, Mapping) else {}
    ik_map = dict(preset.ik_map or {})
    children: dict[str, list[str]] = {}
    if preset.urdf_path is not None and Path(preset.urdf_path).is_file():
        try:
            root = ET.parse(preset.urdf_path).getroot()
        except (ET.ParseError, OSError):
            _log.warning("failed to parse URDF %s while discovering foot links", preset.urdf_path)
            root = None
        if root is not None:
            for joint in root.findall("joint"):
                p = joint.find("parent")
                c = joint.find("child")
                if p is not None and c is not None:
                    children.setdefault(str(p.get("link")), []).append(str(c.get("link")))

    def _ik_link(slot: str) -> str | None:
        spec = ik_map.get(slot)
        if isinstance(spec, str):
            return spec
        if isinstance(spec, Mapping):
            v = spec.get("t_body") or spec.get("link") or spec.get("body")
            return str(v) if v is not None else None
        return None

    out: list[str] = []
    seen: set[str] = set()
    for side in ("left", "right"):
        seed = feet.get(f"{side}_contact_link") or _ik_link(f"{side}_ankle")
        if not seed:
            continue
        stack = [str(seed)]
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            out.append(cur)
            stack.extend(children.get(cur, ()))
    return tuple(out)


def _urdf_link_geometry_in_mj_bodies(
    robot: URDFRobotModel, mj_model: Any
) -> tuple[
    dict[str, int],
    dict[str, NDArray[np.float64]],
    dict[int, list[int]],
    dict[str, NDArray[np.float64]],
    bool,
]:
    """Collect union(collision + visual) points for each representative URDF link.

    Maps each geometry-bearing MuJoCo body to its canonical URDF link name.
    Candidate pair filtering collapses rigidly welded bodies by ``body_weldid``
    so proxy pairs remain invariant whether static URDF links are fused or kept
    as distinct bodies (``fusestatic=False``).
    """
    import mujoco

    from hhtools.robot.mj_geometry import mj_geom_surface_points as _mj_geom_surface_points

    has_free = mj_model.njnt > 0 and int(mj_model.jnt_type[0]) == int(mujoco.mjtJoint.mjJNT_FREE)
    urdf_path = Path(robot.preset.urdf_path) if robot.preset.urdf_path else None

    root_link_name: str | None = None
    if urdf_path is not None and urdf_path.is_file():
        try:
            urdf_root = ET.parse(urdf_path).getroot()
        except (ET.ParseError, OSError):
            _log.warning("failed to parse URDF %s while collecting link geometry", urdf_path)
            urdf_root = None
        if urdf_root is not None:
            children = {
                str(j.find("child").get("link"))
                for j in urdf_root.findall("joint")
                if j.find("child") is not None and j.find("child").get("link")
            }
            roots = [
                str(el.get("name"))
                for el in urdf_root.findall("link")
                if el.get("name") and str(el.get("name")) not in children
            ]
            root_link_name = roots[0] if len(roots) == 1 else None

    body_geoms: dict[int, list[int]] = {}
    for gid in range(int(mj_model.ngeom)):
        bid = int(mj_model.geom_bodyid[gid])
        if has_free and bid == 0:
            continue
        body_geoms.setdefault(bid, []).append(gid)

    link_to_bid: dict[str, int] = {}
    link_points: dict[str, NDArray[np.float64]] = {}
    body_hulls: dict[str, NDArray[np.float64]] = {}

    for bid, gids in sorted(body_geoms.items()):
        if bid == 0 and not has_free and root_link_name:
            lname = root_link_name
        else:
            raw_name = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, bid)
            if not raw_name or raw_name == "world":
                continue
            lname = str(raw_name)
        chunks = [_mj_geom_surface_points(mj_model, gid) for gid in gids]
        chunks = [c for c in chunks if c.shape[0] > 0]
        if not chunks:
            continue
        pts = np.vstack(chunks)
        link_to_bid[lname] = bid
        link_points[lname] = pts
        body_hulls[lname] = _convex_hull_vertices(pts)

    return link_to_bid, link_points, body_geoms, body_hulls, has_free


def _collapsed_candidate_pairs(
    mj_model: Any,
    link_to_bid: Mapping[str, int],
) -> tuple[list[tuple[str, str]], dict[tuple[str, str], int]]:
    """Candidate self-collision link pairs combining collapsed and uncollapsed tree distances.

    * **Collapsed active-body distance** (>= 2): folds geometry-less intermediate
      bodies (such as empty 3-DoF hip or shoulder gimbal carriers) and connects
      root-level active bodies through a virtual root ``-1`` so sibling limbs
      under a geometry-less ``base_link`` never disconnect with distance ``999``.
      This removes directly adjacent active bodies (collapsed distance == 1).
    * **Uncollapsed MuJoCo tree distance** (>= 3 on same-chain ancestor-descendant
      pairs, >= 2 across branches): matches EMR's ``tree_distance >= 3`` on the
      true kinematic tree so universal-joint sockets (e.g. ``torso <-> shoulder_roll``)
      are excluded without dropping ``torso <-> forearm`` or ``thigh <-> foot`` when
      intermediate gimbal bodies carry no geometry.

    Returns ``(sorted_pairs, pair_distances)`` where ``pair_distances`` holds
    the collapsed graph distance (used for ``max_tree_distance`` exclude checks).
    """
    bid_to_link = {bid: lname for lname, bid in link_to_bid.items()}
    active_bids = sorted(bid_to_link)
    if len(active_bids) < 2:
        return [], {}

    # Collapse rigidly welded bodies (fixed-joint children when compiled with
    # fusestatic=False) onto their MuJoCo weld group so welded links never pair
    # with each other or inflate kinematic tree distances.
    weld_of = {b: int(mj_model.body_weldid[b]) for b in active_bids}
    active_welds = sorted(set(weld_of.values()))
    if len(active_welds) < 2:
        return [], {}
    active_weld_set = set(active_welds)

    def _weld_parent(wid: int) -> int:
        p = int(mj_model.body_parentid[wid])
        return int(mj_model.body_weldid[p])

    # 1. Collapsed active weld-group graph (virtual root -1 links root-level groups).
    virtual_root = -1
    adj_col: dict[int, set[int]] = {w: set() for w in active_welds}
    adj_col[virtual_root] = set()
    parent_active: dict[int, int | None] = {w: None for w in active_welds}
    for w in active_welds:
        cur = _weld_parent(w)
        hops = 0
        while cur != w and hops < 64:
            if cur in active_weld_set:
                adj_col[w].add(cur)
                adj_col[cur].add(w)
                parent_active[w] = cur
                break
            nxt = _weld_parent(cur)
            if nxt == cur:
                break
            cur = nxt
            hops += 1
        if parent_active[w] is None:
            adj_col[w].add(virtual_root)
            adj_col[virtual_root].add(w)

    # 2. Full weld-group kinematic tree for EMR same-chain tree_distance >= 3 check.
    nbody = int(mj_model.nbody)
    all_welds = sorted({int(mj_model.body_weldid[b]) for b in range(nbody)})
    adj_full: dict[int, set[int]] = {w: set() for w in all_welds}
    for w in all_welds:
        if w == 0:
            continue
        p = _weld_parent(w)
        if p != w and p in adj_full:
            adj_full[w].add(p)
            adj_full[p].add(w)

    # Precompute ancestor sets on the collapsed active weld-group tree.
    ancestors: dict[int, set[int]] = {}
    for w in active_welds:
        anc: set[int] = set()
        cur_p = parent_active[w]
        for _ in range(64):
            if cur_p is None:
                break
            anc.add(cur_p)
            cur_p = parent_active[cur_p]
        ancestors[w] = anc

    def _bfs(adj_map: dict[int, set[int]], start: int) -> dict[int, int]:
        dist = {start: 0}
        queue = deque([start])
        while queue:
            u = queue.popleft()
            for v in adj_map.get(u, ()):
                if v not in dist:
                    dist[v] = dist[u] + 1
                    queue.append(v)
        return dist

    d_col_by_weld = {w: _bfs(adj_col, w) for w in active_welds}
    d_full_by_weld = {w: _bfs(adj_full, w) for w in active_welds}

    pairs: list[tuple[str, str]] = []
    pair_dist: dict[tuple[str, str], int] = {}
    for i, ba in enumerate(active_bids):
        wa = weld_of[ba]
        d_col_map = d_col_by_weld[wa]
        d_full_map = d_full_by_weld[wa]
        for bb in active_bids[i + 1 :]:
            wb = weld_of[bb]
            if wa == wb:
                continue
            d_col = d_col_map.get(wb, 999)
            if d_col < 2:
                continue
            same_chain = (wa in ancestors[wb]) or (wb in ancestors[wa])
            if same_chain and d_full_map.get(wb, 999) < 3:
                continue
            la, lb = bid_to_link[ba], bid_to_link[bb]
            pair = (la, lb) if la < lb else (lb, la)
            pairs.append(pair)
            pair_dist[pair] = d_col
    pairs.sort()
    return pairs, pair_dist


def _np_segment_distance_batch(
    a0: NDArray[np.float64],
    a1: NDArray[np.float64],
    b0: NDArray[np.float64],
    b1: NDArray[np.float64],
) -> NDArray[np.float64]:
    d1, d2, r = a1 - a0, b1 - b0, a0 - b0
    a = np.sum(d1 * d1, axis=-1)
    e = np.sum(d2 * d2, axis=-1)
    f = np.sum(d2 * r, axis=-1)
    c = np.sum(d1 * r, axis=-1)
    b = np.sum(d1 * d2, axis=-1)
    denom = a * e - b * b
    eps = 1e-12
    a_pos = a > eps
    e_pos = e > eps
    non_parallel = a_pos & e_pos & (denom > eps * (a * e))
    safe_denom = np.where(non_parallel, denom, 1.0)
    safe_a = np.where(a_pos, a, 1.0)
    safe_e = np.where(e_pos, e, 1.0)
    s = np.where(non_parallel, np.clip((b * f - c * e) / safe_denom, 0.0, 1.0), 0.0)
    s = np.where(e_pos, s, np.clip(-c / safe_a, 0.0, 1.0))
    s = np.where(a_pos, s, 0.0)
    t = np.where(e_pos, (b * s + f) / safe_e, 0.0)
    tc = np.clip(t, 0.0, 1.0)
    s = np.where((t != tc) & a_pos, np.clip((tc * b - c) / safe_a, 0.0, 1.0), s)
    diff = (b0 + tc[..., None] * d2) - (a0 + s[..., None] * d1)
    return np.sqrt(np.maximum(np.sum(diff * diff, axis=-1), 0.0))


def _path_actuated_joints(mj_model: Any, ba: int, bb: int) -> list[int]:
    """Actuated joint IDs along the shortest kinematic tree path between ``ba`` and ``bb``."""
    import mujoco

    def _ancestors(bid: int) -> list[int]:
        chain = [bid]
        cur = bid
        for _ in range(128):
            nxt = int(mj_model.body_parentid[cur])
            if nxt == cur:
                break
            chain.append(nxt)
            cur = nxt
        return chain

    pa = _ancestors(ba)
    pb = _ancestors(bb)
    pb_set = set(pb)
    common = next((x for x in pa if x in pb_set), 0)
    path_bodies = pa[: pa.index(common)] + pb[: pb.index(common)]
    joints: list[int] = []
    for b in path_bodies:
        jadr = int(mj_model.body_jntadr[b])
        jnum = int(mj_model.body_jntnum[b])
        for j in range(jadr, jadr + jnum):
            jtype = int(mj_model.jnt_type[j])
            if jtype in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
                joints.append(j)
    return joints


def _filter_exclude_pairs(
    mj_model: Any,
    link_to_bid: Mapping[str, int],
    body_geoms: Mapping[int, Sequence[int]],
    capsules: Mapping[str, tuple[CapsuleSpec, ...]],
    candidate_pairs: Sequence[tuple[str, str]],
    *,
    pair_distances: Mapping[tuple[str, str], int] | None = None,
    max_tree_distance: int = DEFAULT_EXCLUDE_MAX_TREE_DIST,
    shrink_m: float = DEFAULT_CAPSULE_SHRINK_M,
    n_samples: int = DEFAULT_RANDOM_POSE_SAMPLES,
    seed: int = DEFAULT_RANDOM_SEED,
) -> tuple[tuple[tuple[str, str], ...], tuple[tuple[str, str], ...]]:
    """Filter permanent CAD seam overlaps and rest-pose capsule-only false contacts.

    * Only nearby link pairs (``tree_distance <= max_tree_distance``) can suffer
      CAD seam overlaps or capsule-only cutout false contacts; distant limb
      pairs are unconditionally kept.
    * For nearby pairs whose capsules overlap at the reference rest pose
      (``qpos0`` clamped to joint limits), samples the exact actuated joints on
      the shortest kinematic path between the two links.
    * Excludes a nearby pair iff:
      (a) permanent CAD seam: real meshes intersect at the reference pose
          (``< -2 mm``) and in ``> 50%`` of sampled poses, OR
      (b) rest-pose capsule-only false contact: capsules overlap at the
          reference pose (``< -0.1 mm``) while real evaluation geoms **never**
          penetrate across global and path-joint sweeps (``min_mesh_d >= -1 mm``).
          Pairs that are separated at rest are never dropped by rule (b), so
          sparse deep-flexion contacts (e.g. elbow-vs-torso) are preserved.
    * Pairs where real meshes CAN collide are **kept** and handled via per-pair
      ``zero_pose_clearance``.

    Note: ``mujoco.mj_geomDistance`` operates on the convex hull of mesh geoms.
    """
    import mujoco

    if not candidate_pairs:
        return (), ()

    valid_pairs = [
        (la, lb)
        for la, lb in candidate_pairs
        if la in capsules and lb in capsules and la in link_to_bid and lb in link_to_bid
    ]
    if not valid_pairs:
        return (), ()

    check_indices = [
        idx
        for idx, pair in enumerate(valid_pairs)
        if pair_distances is None or pair_distances.get(pair, 999) <= max_tree_distance
    ]
    if not check_indices:
        return tuple(valid_pairs), ()

    check_pairs = [valid_pairs[idx] for idx in check_indices]

    eval_geoms: dict[int, list[int]] = {}
    for bid, gids in body_geoms.items():
        coll = [
            int(g)
            for g in gids
            if int(mj_model.geom_contype[g]) or int(mj_model.geom_conaffinity[g])
        ]
        eval_geoms[bid] = coll if coll else [int(g) for g in gids]

    mj_data = mujoco.MjData(mj_model)
    qpos_ref = np.asarray(mj_model.qpos0, dtype=np.float64).copy()
    has_free = mj_model.njnt > 0 and int(mj_model.jnt_type[0]) == int(mujoco.mjtJoint.mjJNT_FREE)
    if has_free:
        qpos_ref[:3] = 0.0
        qpos_ref[3:7] = (1.0, 0.0, 0.0, 0.0)

    jnt_qpos_adrs: list[int] = []
    jnt_lo: list[float] = []
    jnt_hi: list[float] = []
    jnt_range_by_id: dict[int, tuple[int, float, float]] = {}
    for jid in range(int(mj_model.njnt)):
        jtype = int(mj_model.jnt_type[jid])
        if jtype not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
            continue
        adr = int(mj_model.jnt_qposadr[jid])
        if bool(mj_model.jnt_limited[jid]):
            lo, hi = float(mj_model.jnt_range[jid, 0]), float(mj_model.jnt_range[jid, 1])
            if math.isfinite(lo) and math.isfinite(hi) and lo <= hi:
                qpos_ref[adr] = float(np.clip(qpos_ref[adr], lo, hi))
        elif jtype == int(mujoco.mjtJoint.mjJNT_SLIDE):
            lo, hi = -0.5, 0.5
        else:
            lo, hi = -math.pi, math.pi
        if math.isfinite(lo) and math.isfinite(hi) and lo < hi:
            jnt_qpos_adrs.append(adr)
            jnt_lo.append(lo)
            jnt_hi.append(hi)
            jnt_range_by_id[jid] = (adr, lo, hi)

    rng = np.random.default_rng(int(seed))
    n_act = len(jnt_qpos_adrs)
    n_rand = max(0, int(n_samples))
    if n_act > 0 and n_rand > 0:
        samples = rng.uniform(
            np.asarray(jnt_lo, dtype=np.float64),
            np.asarray(jnt_hi, dtype=np.float64),
            size=(n_rand, n_act),
        )
    else:
        samples = np.zeros((0, n_act), dtype=np.float64)

    cap_owner_bid: list[int] = []
    cap_p0: list[tuple[float, float, float]] = []
    cap_p1: list[tuple[float, float, float]] = []
    cap_r: list[float] = []
    link_cap_ids: dict[str, list[int]] = {}
    for lname, clist in capsules.items():
        if lname not in link_to_bid:
            continue
        bid = link_to_bid[lname]
        for cap in clist:
            link_cap_ids.setdefault(lname, []).append(len(cap_owner_bid))
            cap_owner_bid.append(bid)
            cap_p0.append(cap.p0)
            cap_p1.append(cap.p1)
            cap_r.append(cap.radius)

    cap_owner_arr = np.asarray(cap_owner_bid, dtype=np.int64)
    cap_p0_arr = np.asarray(cap_p0, dtype=np.float64)
    cap_p1_arr = np.asarray(cap_p1, dtype=np.float64)
    cap_r_arr = np.asarray(cap_r, dtype=np.float64)

    cp_a: list[int] = []
    cp_b: list[int] = []
    cp_pair_idx: list[int] = []
    for p_idx, (la, lb) in enumerate(check_pairs):
        for ia in link_cap_ids[la]:
            for ib in link_cap_ids[lb]:
                cp_a.append(ia)
                cp_b.append(ib)
                cp_pair_idx.append(p_idx)
    cp_a_arr = np.asarray(cp_a, dtype=np.int64)
    cp_b_arr = np.asarray(cp_b, dtype=np.int64)
    cp_pair_arr = np.asarray(cp_pair_idx, dtype=np.int64)
    cp_rad_sum = cap_r_arr[cp_a_arr] + cap_r_arr[cp_b_arr]

    n_pairs = len(check_pairs)
    zero_cap_d = np.full(n_pairs, np.inf, dtype=np.float64)
    zero_mesh_d = np.full(n_pairs, np.inf, dtype=np.float64)
    mesh_overlap_hits = np.zeros(n_pairs, dtype=np.int64)
    fromto = np.zeros(6, dtype=np.float64)
    adrs_arr = np.asarray(jnt_qpos_adrs, dtype=np.int64)
    cap_gate = 2.0 * max(0.0, float(shrink_m)) + 0.005

    def _mesh_dist_pair(la: str, lb: str) -> float:
        ga_list = eval_geoms[link_to_bid[la]]
        gb_list = eval_geoms[link_to_bid[lb]]
        best = 0.03
        for ga in ga_list:
            for gb in gb_list:
                cutoff = max(best, 1e-6)
                d = float(mujoco.mj_geomDistance(mj_model, mj_data, ga, gb, cutoff, fromto))
                best = min(best, d)
        return best

    def _cap_dist_pair(la: str, lb: str) -> float:
        ba, bb = link_to_bid[la], link_to_bid[lb]
        ra = np.asarray(mj_data.xmat[ba], dtype=np.float64).reshape(3, 3)
        rb = np.asarray(mj_data.xmat[bb], dtype=np.float64).reshape(3, 3)
        pa = np.asarray(mj_data.xpos[ba], dtype=np.float64)
        pb = np.asarray(mj_data.xpos[bb], dtype=np.float64)
        best = float("inf")
        for ca in capsules[la]:
            a0 = pa + ra @ np.asarray(ca.p0, dtype=np.float64)
            a1 = pa + ra @ np.asarray(ca.p1, dtype=np.float64)
            for cb in capsules[lb]:
                b0 = pb + rb @ np.asarray(cb.p0, dtype=np.float64)
                b1 = pb + rb @ np.asarray(cb.p1, dtype=np.float64)
                d = float(
                    _np_segment_distance_batch(a0[None, :], a1[None, :], b0[None, :], b1[None, :])[
                        0
                    ]
                )
                best = min(best, d - ca.radius - cb.radius)
        return best

    total_poses = 1 + len(samples)
    for step in range(total_poses):
        mj_data.qpos[:] = qpos_ref
        if step > 0 and n_act > 0:
            mj_data.qpos[adrs_arr] = samples[step - 1]
        mujoco.mj_kinematics(mj_model, mj_data)

        xmat = np.asarray(mj_data.xmat, dtype=np.float64).reshape(-1, 3, 3)
        xpos = np.asarray(mj_data.xpos, dtype=np.float64)
        rot_c = xmat[cap_owner_arr]
        pos_c = xpos[cap_owner_arr]
        w0 = np.einsum("cab,cb->ca", rot_c, cap_p0_arr) + pos_c
        w1 = np.einsum("cab,cb->ca", rot_c, cap_p1_arr) + pos_c
        cap_gaps = (
            _np_segment_distance_batch(w0[cp_a_arr], w1[cp_a_arr], w0[cp_b_arr], w1[cp_b_arr])
            - cp_rad_sum
        )
        pair_cap_min = np.full(n_pairs, np.inf, dtype=np.float64)
        np.minimum.at(pair_cap_min, cp_pair_arr, cap_gaps)

        if step == 0:
            zero_cap_d[:] = pair_cap_min

        need_mesh = np.arange(n_pairs) if step == 0 else np.flatnonzero(pair_cap_min < cap_gate)
        for p_idx in need_mesh:
            la, lb = check_pairs[int(p_idx)]
            dm = _mesh_dist_pair(la, lb)
            if step == 0:
                zero_mesh_d[p_idx] = dm
            if step > 0 and dm < -1e-3:
                mesh_overlap_hits[p_idx] += 1

    # Focused path-joint sweep (EMR rule) for nearby pairs that showed capsule overlap
    # without any mesh penetration so far: exercises their exact relative workspace.
    n_path_samples = min(max(n_rand, 64), 192) if n_rand > 0 else 0
    excluded_set: set[tuple[str, str]] = set()
    denom_rand = max(1, len(samples))
    for p_idx, pair in enumerate(check_pairs):
        la, lb = pair
        mesh_frac = float(mesh_overlap_hits[p_idx]) / denom_rand
        permanent_cad_seam = (zero_mesh_d[p_idx] < -2e-3) and (
            len(samples) == 0 or mesh_frac > 0.50
        )
        if permanent_cad_seam:
            excluded_set.add(pair)
            continue

        # Rule (b): only drop capsule-only false contacts when sampling actually ran (n_rand > 0)
        # AND capsules ALREADY overlap at the reference rest pose (tight shoulder/hip cutouts).
        rest_cap_overlap = zero_cap_d[p_idx] < -1e-4
        if (
            n_rand <= 0
            or not rest_cap_overlap
            or mesh_overlap_hits[p_idx] > 0
            or zero_mesh_d[p_idx] < -1e-3
        ):
            continue

        path_jids = [
            j
            for j in _path_actuated_joints(mj_model, link_to_bid[la], link_to_bid[lb])
            if j in jnt_range_by_id
        ]
        path_mesh_hit = False
        if path_jids and n_path_samples > 0:
            p_adrs = np.array([jnt_range_by_id[j][0] for j in path_jids], dtype=np.int64)
            p_lo = np.array([jnt_range_by_id[j][1] for j in path_jids], dtype=np.float64)
            p_hi = np.array([jnt_range_by_id[j][2] for j in path_jids], dtype=np.float64)
            p_samples = rng.uniform(p_lo, p_hi, size=(n_path_samples, len(path_jids)))
            for s_row in p_samples:
                mj_data.qpos[:] = qpos_ref
                mj_data.qpos[p_adrs] = s_row
                mujoco.mj_kinematics(mj_model, mj_data)
                if _cap_dist_pair(la, lb) < cap_gate and _mesh_dist_pair(la, lb) < -1e-3:
                    path_mesh_hit = True
                    break
        if not path_mesh_hit:
            excluded_set.add(pair)

    kept = tuple(p for p in valid_pairs if p not in excluded_set)
    excluded = tuple(p for p in valid_pairs if p in excluded_set)
    return kept, excluded


# ---------------------------------------------------------------------------
# Content-addressed disk cache (.npz + .json manifest, strictly no pickle)
# ---------------------------------------------------------------------------


def _proxy_cache_dir() -> Path | None:
    raw = os.environ.get("HHTOOLS_FRAX_PROXY_CACHE", "").strip()
    if raw.lower() in {"0", "false", "off", "no"}:
        return None
    if raw:
        path = Path(raw)
    else:
        try:
            from hhtools.utils.paths import hhtools_cache_dir

            path = hhtools_cache_dir() / "frax-proxies"
        except Exception:
            return None
    try:
        path.mkdir(parents=True, exist_ok=True)
        return path
    except OSError:
        return None


def _compute_content_hash(
    robot: URDFRobotModel,
    mj_model: Any,
    *,
    eps_m: float,
    n_dirs: int,
    foot_max_points: int | None,
    body_max_points: int | None,
    shrink_m: float,
    n_random_poses: int,
    seed: int,
    exclude_links: tuple[str, ...] = (),
) -> str:
    import mujoco

    h = hashlib.sha256()
    preset = robot.preset
    raw_feet = getattr(preset, "feet", None)
    header = {
        "schema_version": PROXY_SCHEMA_VERSION,
        "mujoco_version": str(getattr(mujoco, "__version__", "")),
        "ik_map": dict(preset.ik_map or {}),
        "feet": dict(raw_feet) if isinstance(raw_feet, Mapping) else {},
        "dof_order": list(robot.dof_names()),
        "eps_m": float(eps_m),
        "body_eps_m": float(DEFAULT_BODY_FLOOR_EPS_M),
        "n_dirs": int(n_dirs),
        "body_n_dirs": int(DEFAULT_BODY_FLOOR_DIRS),
        "foot_max_points": int(foot_max_points) if foot_max_points is not None else None,
        "body_max_points": int(body_max_points) if body_max_points is not None else None,
        "shrink_m": float(shrink_m),
        "n_random_poses": int(n_random_poses),
        "exclude_max_tree_dist": int(DEFAULT_EXCLUDE_MAX_TREE_DIST),
        "capsule_split": (
            _CAPSULE_SPLIT_ASPECT,
            _CAPSULE_SPLIT_FLATNESS,
            _CAPSULE_SPLIT_MIN_WIDTH_M,
            _CAPSULE_SPLIT_VOL_RATIO,
        ),
        "seed": int(seed),
    }
    if exclude_links:
        header["exclude_links"] = list(exclude_links)
    h.update(json.dumps(header, sort_keys=True, default=str).encode("utf-8"))
    if preset.urdf_path is not None and Path(preset.urdf_path).is_file():
        h.update(Path(preset.urdf_path).read_bytes())
    # Include all MuJoCo compiled geometry, contact, and kinematic buffers so any
    # mesh, frame, limit, or contact-mask edit cleanly invalidates cached proxies.
    for arr in (
        mj_model.geom_type,
        mj_model.geom_bodyid,
        mj_model.geom_dataid,
        mj_model.geom_contype,
        mj_model.geom_conaffinity,
        mj_model.geom_pos,
        mj_model.geom_quat,
        mj_model.geom_size,
        mj_model.mesh_vertadr,
        mj_model.mesh_vertnum,
        mj_model.mesh_vert,
        mj_model.mesh_faceadr,
        mj_model.mesh_facenum,
        mj_model.mesh_face,
        mj_model.body_parentid,
        mj_model.body_pos,
        mj_model.body_quat,
        mj_model.jnt_type,
        mj_model.jnt_limited,
        mj_model.jnt_range,
        mj_model.jnt_axis,
        mj_model.jnt_pos,
        mj_model.qpos0,
    ):
        h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()[:32]


def _atomic_write_bytes(target: Path, payload: bytes) -> None:
    """Write ``payload`` via same-dir temp file + fsync + atomic os.replace."""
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
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _save_proxies_to_cache(cache_dir: Path, proxies: RobotGeometryProxies) -> None:
    import io

    digest = proxies.content_hash
    npz_path = cache_dir / f"{digest}.npz"
    manifest_path = cache_dir / f"{digest}.json"

    arrays: dict[str, NDArray[np.float64]] = {}
    foot_keys: dict[str, str] = {}
    for idx, (lname, pts) in enumerate(sorted(proxies.foot_floor_points.items())):
        key = f"foot_{idx}"
        arrays[key] = np.ascontiguousarray(pts, dtype=np.float64)
        foot_keys[lname] = key
    body_keys: dict[str, str] = {}
    for idx, (lname, pts) in enumerate(sorted(proxies.body_floor_points.items())):
        key = f"body_{idx}"
        arrays[key] = np.ascontiguousarray(pts, dtype=np.float64)
        body_keys[lname] = key

    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    _atomic_write_bytes(npz_path, buf.getvalue())

    manifest = {
        "schema_version": PROXY_SCHEMA_VERSION,
        "robot_name": proxies.robot_name,
        "content_hash": digest,
        "foot_links": list(proxies.foot_links),
        "foot_point_keys": foot_keys,
        "body_point_keys": body_keys,
        "capsules": {
            lname: [{"p0": list(c.p0), "p1": list(c.p1), "radius": c.radius} for c in clist]
            for lname, clist in sorted(proxies.capsules.items())
        },
        "capsule_pairs": [list(p) for p in proxies.capsule_pairs],
        "exclude_pairs": [list(p) for p in proxies.exclude_pairs],
        "meta": dict(proxies.meta),
    }
    _atomic_write_bytes(
        manifest_path, json.dumps(manifest, indent=2, sort_keys=True).encode("utf-8")
    )


def _load_proxies_from_cache(cache_dir: Path, digest: str) -> RobotGeometryProxies | None:
    npz_path = cache_dir / f"{digest}.npz"
    manifest_path = cache_dir / f"{digest}.json"
    if not (npz_path.is_file() and manifest_path.is_file()):
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if int(manifest.get("schema_version", -1)) != PROXY_SCHEMA_VERSION:
            return None
        if str(manifest.get("content_hash", "")) != digest:
            return None
        with np.load(npz_path, allow_pickle=False) as data:
            foot_pts = {
                str(lname): np.asarray(data[key], dtype=np.float64).reshape(-1, 3)
                for lname, key in manifest.get("foot_point_keys", {}).items()
            }
            body_pts = {
                str(lname): np.asarray(data[key], dtype=np.float64).reshape(-1, 3)
                for lname, key in manifest.get("body_point_keys", {}).items()
            }
        capsules: dict[str, tuple[CapsuleSpec, ...]] = {}
        for lname, entries in manifest.get("capsules", {}).items():
            capsules[str(lname)] = tuple(
                CapsuleSpec(
                    p0=(float(e["p0"][0]), float(e["p0"][1]), float(e["p0"][2])),
                    p1=(float(e["p1"][0]), float(e["p1"][1]), float(e["p1"][2])),
                    radius=float(e["radius"]),
                )
                for e in entries
            )
        return RobotGeometryProxies(
            robot_name=str(manifest["robot_name"]),
            content_hash=digest,
            foot_links=tuple(str(x) for x in manifest.get("foot_links", ())),
            foot_floor_points=foot_pts,
            body_floor_points=body_pts,
            capsules=capsules,
            capsule_pairs=tuple((str(a), str(b)) for a, b in manifest.get("capsule_pairs", ())),
            exclude_pairs=tuple((str(a), str(b)) for a, b in manifest.get("exclude_pairs", ())),
            meta={**dict(manifest.get("meta", {})), "cache_hit": True},
        )
    except Exception:
        _log.debug("ignoring corrupt proxy cache entry %s", digest, exc_info=True)
        return None


# ---------------------------------------------------------------------------
# Public builder
# ---------------------------------------------------------------------------


def _freeze_proxy_arrays(proxies: RobotGeometryProxies) -> RobotGeometryProxies:
    """Return an immutable view (read-only numpy arrays + MappingProxyType dicts)."""
    foot_ro: dict[str, NDArray[np.float64]] = {}
    for k, arr in proxies.foot_floor_points.items():
        a = np.asarray(arr, dtype=np.float64)
        a.setflags(write=False)
        foot_ro[k] = a
    body_ro: dict[str, NDArray[np.float64]] = {}
    for k, arr in proxies.body_floor_points.items():
        a = np.asarray(arr, dtype=np.float64)
        a.setflags(write=False)
        body_ro[k] = a
    return replace(
        proxies,
        foot_floor_points=types.MappingProxyType(foot_ro),
        body_floor_points=types.MappingProxyType(body_ro),
        capsules=types.MappingProxyType(dict(proxies.capsules)),
        meta=types.MappingProxyType(dict(proxies.meta)),
    )


def _with_cache_hit_meta(
    proxies: RobotGeometryProxies, *, hit: bool, robot_name: str | None = None
) -> RobotGeometryProxies:
    updates: dict[str, Any] = {}
    if bool(proxies.meta.get("cache_hit", False)) != hit:
        updates["meta"] = types.MappingProxyType({**dict(proxies.meta), "cache_hit": hit})
    if robot_name is not None and proxies.robot_name != robot_name:
        updates["robot_name"] = robot_name
    return replace(proxies, **updates) if updates else proxies


def _digest_lock(digest: str) -> threading.Lock:
    with _BUILD_LOCKS_GUARD:
        lock = _BUILD_LOCKS.get(digest)
        if lock is None:
            lock = threading.Lock()
            _BUILD_LOCKS[digest] = lock
        return lock


def build_robot_geometry_proxies(
    robot: URDFRobotModel,
    *,
    eps_m: float = DEFAULT_FLOOR_EPS_M,
    n_dirs: int = DEFAULT_FLOOR_DIRS,
    foot_max_points: int | None = DEFAULT_FOOT_MAX_POINTS,
    body_max_points: int | None = DEFAULT_BODY_MAX_POINTS,
    shrink_m: float = DEFAULT_CAPSULE_SHRINK_M,
    n_random_poses: int = DEFAULT_RANDOM_POSE_SAMPLES,
    seed: int = DEFAULT_RANDOM_SEED,
    use_cache: bool = True,
    cache_dir: Path | None = None,
    exclude_links: frozenset[str] | set[str] | None = None,
) -> RobotGeometryProxies:
    """Fit (or load from disk cache) orientation-bounded floor points and capsules.

    Works automatically for any uploaded URDF with zero hand-authored files.
    """
    from hhtools.robot.loader import ensure_mujoco_model

    mj_model = ensure_mujoco_model(robot)
    excl_tuple = tuple(sorted(str(x) for x in exclude_links)) if exclude_links else ()
    excl_set = frozenset(excl_tuple)
    digest = _compute_content_hash(
        robot,
        mj_model,
        eps_m=eps_m,
        n_dirs=n_dirs,
        foot_max_points=foot_max_points,
        body_max_points=body_max_points,
        shrink_m=shrink_m,
        n_random_poses=n_random_poses,
        seed=seed,
        exclude_links=excl_tuple,
    )

    req_name = str(robot.preset.name)
    if use_cache:
        with _MEMO_LOCK:
            hit = _MEMO.get(digest)
            if hit is not None:
                _MEMO.move_to_end(digest)
                return _with_cache_hit_meta(hit, hit=True, robot_name=req_name)

    with _digest_lock(digest):
        if use_cache:
            with _MEMO_LOCK:
                hit = _MEMO.get(digest)
                if hit is not None:
                    _MEMO.move_to_end(digest)
                    return _with_cache_hit_meta(hit, hit=True, robot_name=req_name)

        resolved_cache = (
            cache_dir if cache_dir is not None else (_proxy_cache_dir() if use_cache else None)
        )
        if use_cache and resolved_cache is not None:
            disk_hit = _load_proxies_from_cache(resolved_cache, digest)
            if disk_hit is not None:
                frozen_hit = _freeze_proxy_arrays(disk_hit)
                with _MEMO_LOCK:
                    _MEMO[digest] = frozen_hit
                    while len(_MEMO) > _MAX_MEMO:
                        _MEMO.popitem(last=False)
                return _with_cache_hit_meta(frozen_hit, hit=True, robot_name=req_name)

        t0 = time.perf_counter()
        link_to_bid, _link_points, body_geoms, body_hulls, has_free = (
            _urdf_link_geometry_in_mj_bodies(robot, mj_model)
        )
        if excl_set:
            link_to_bid = {k: v for k, v in link_to_bid.items() if k not in excl_set}
            body_hulls = {k: v for k, v in body_hulls.items() if k not in excl_set}

        # Sanity-check overall robot scale (detect mm-unit wild URDFs early).
        import mujoco

        mj_data = mujoco.MjData(mj_model)
        mj_data.qpos[:] = mj_model.qpos0
        if has_free:
            mj_data.qpos[:3] = 0.0
            mj_data.qpos[3:7] = (1.0, 0.0, 0.0, 0.0)
        mujoco.mj_kinematics(mj_model, mj_data)
        all_world_z: list[NDArray[np.float64]] = []
        xmat0 = np.asarray(mj_data.xmat, dtype=np.float64).reshape(-1, 3, 3)
        xpos0 = np.asarray(mj_data.xpos, dtype=np.float64)
        for lname, hv in body_hulls.items():
            bid = link_to_bid[lname]
            all_world_z.append(hv @ xmat0[bid, 2, :] + xpos0[bid, 2])
        if all_world_z:
            z_cat = np.concatenate(all_world_z)
            height_m = float(np.max(z_cat) - np.min(z_cat))
            if height_m < _MIN_ROBOT_HEIGHT_M or height_m > _MAX_ROBOT_HEIGHT_M:
                _log.warning(
                    "robot %r has unusual vertical span %.4f m (expected [%.2f, %.1f] m; "
                    "check URDF length units / mesh scale)",
                    robot.preset.name,
                    height_m,
                    _MIN_ROBOT_HEIGHT_M,
                    _MAX_ROBOT_HEIGHT_M,
                )

        from hhtools.robot.mj_geometry import urdf_link_to_mj_body as _urdf_link_to_mj_body

        urdf_path = Path(robot.preset.urdf_path) if robot.preset.urdf_path else None
        link_to_mj = _urdf_link_to_mj_body(mj_model, urdf_path)
        foot_set = set(_foot_descendant_links(robot))
        if not foot_set:
            _log.warning(
                "robot %r has no declared feet.*_contact_link or ik_map.*_ankle links; "
                "foot_floor_points will be empty",
                robot.preset.name,
            )
        foot_bids = {link_to_mj[k][0] for k in foot_set if k in link_to_mj}
        foot_dirs = _fibonacci_directions(n_dirs)
        body_dirs = _fibonacci_directions(min(n_dirs, DEFAULT_BODY_FLOOR_DIRS))
        foot_floor_points: dict[str, NDArray[np.float64]] = {}
        body_floor_points: dict[str, NDArray[np.float64]] = {}
        capsules: dict[str, tuple[CapsuleSpec, ...]] = {}
        max_foot_err_m = 0.0
        max_body_err_m = 0.0

        for lname, hv in sorted(body_hulls.items()):
            is_foot = lname in foot_set or link_to_bid.get(lname, -1) in foot_bids
            cap_pts = foot_max_points if is_foot else body_max_points
            sel, err_m = fit_floor_support_points(
                hv,
                eps_m=eps_m if is_foot else max(eps_m, DEFAULT_BODY_FLOOR_EPS_M),
                max_points=cap_pts,
                directions=foot_dirs if is_foot else body_dirs,
                is_hull=True,
            )
            if is_foot:
                max_foot_err_m = max(max_foot_err_m, err_m)
            else:
                max_body_err_m = max(max_body_err_m, err_m)
            if sel.shape[0] > 0:
                if is_foot:
                    foot_floor_points[lname] = sel
                else:
                    body_floor_points[lname] = sel
            fitted_caps = fit_link_capsules(hv, n_capsules="auto", shrink_m=shrink_m, is_hull=True)
            if fitted_caps:
                capsules[lname] = fitted_caps

        if max_foot_err_m > float(eps_m) + 1e-6:
            _log.warning(
                "robot %r foot floor support error %.3f mm exceeded eps %.3f mm "
                "(foot_max_points=%r)",
                robot.preset.name,
                max_foot_err_m * 1e3,
                float(eps_m) * 1e3,
                foot_max_points,
            )

        candidates, pair_dists = _collapsed_candidate_pairs(mj_model, link_to_bid)
        kept_pairs, exclude_pairs = _filter_exclude_pairs(
            mj_model,
            link_to_bid,
            body_geoms,
            capsules,
            candidates,
            pair_distances=pair_dists,
            shrink_m=shrink_m,
            n_samples=n_random_poses,
            seed=seed,
        )

        elapsed_s = time.perf_counter() - t0
        proxies = _freeze_proxy_arrays(
            RobotGeometryProxies(
                robot_name=str(robot.preset.name),
                content_hash=digest,
                foot_links=tuple(sorted(foot_floor_points)),
                foot_floor_points=foot_floor_points,
                body_floor_points=body_floor_points,
                capsules=capsules,
                capsule_pairs=kept_pairs,
                exclude_pairs=exclude_pairs,
                meta={
                    "fit_seconds": round(elapsed_s, 4),
                    "max_foot_floor_error_mm": round(max_foot_err_m * 1e3, 4),
                    "max_body_floor_error_mm": round(max_body_err_m * 1e3, 4),
                    "foot_point_count": int(sum(len(v) for v in foot_floor_points.values())),
                    "body_point_count": int(sum(len(v) for v in body_floor_points.values())),
                    "capsule_count": int(sum(len(v) for v in capsules.values())),
                    "candidate_pair_count": len(candidates),
                    "kept_pair_count": len(kept_pairs),
                    "excluded_pair_count": len(exclude_pairs),
                    "cache_hit": False,
                },
            )
        )

        if use_cache and resolved_cache is not None:
            try:
                _save_proxies_to_cache(resolved_cache, proxies)
            except OSError:
                _log.warning("failed to persist geometry proxy cache %s", digest, exc_info=True)

        if use_cache:
            with _MEMO_LOCK:
                _MEMO[digest] = proxies
                while len(_MEMO) > _MAX_MEMO:
                    _MEMO.popitem(last=False)
        return proxies


# ---------------------------------------------------------------------------
# Phase 3: Dense sole perimeter/grid sampling for non-convex stair/step edges
# ---------------------------------------------------------------------------


def _orthonormal_plane_basis(normal: NDArray[np.float64]) -> tuple[NDArray, NDArray, NDArray]:
    u = np.asarray(normal, dtype=np.float64).reshape(3)
    un = float(np.linalg.norm(u))
    u = u / un if un > 1e-12 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
    ref = (
        np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(u[0]) < 0.9
        else np.array([0.0, 1.0, 0.0], dtype=np.float64)
    )
    e1 = ref - float(np.dot(ref, u)) * u
    e1 = e1 / float(np.linalg.norm(e1))
    e2 = np.cross(u, e1)
    return e1, e2, u


def sample_sole_edge_points(
    vertices: NDArray[np.float64],
    *,
    local_up: NDArray[np.float64] = np.array([0.0, 0.0, 1.0], dtype=np.float64),
    max_spacing: float = 0.02,
    radius: float = 0.002,
    sole_band_m: float = 0.015,
    max_points: int = 32,
    preserve_perimeter: bool = True,
) -> NDArray[np.float64]:
    """Densely sample sole perimeter edges and interior grid with spacing ``<= max_spacing``.

    Each returned point is lifted by ``radius`` along ``local_up`` from the lowest
    sole plane so a small sphere of radius ``radius`` sits tangent to the real
    sole surface (zero vertical offset) while preventing non-convex stair edges
    from poking between sparse convex-hull vertices.

    When ``preserve_perimeter=True`` (default for stair-edge barriers), the full
    subdivided perimeter (every consecutive outline gap ``<= max_spacing``) is
    always preserved and ``max_points`` budgets interior grid points via
    farthest-point sampling.  When ``preserve_perimeter=False`` (e.g. compact
    NoSlip support subsets), selection seeds from the four ``±e1 / ±e2`` hull
    extrema and runs farthest-point sampling across the full outline so rounded
    soles never drop an arc.
    """
    from scipy.spatial import ConvexHull, QhullError

    pts = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if pts.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float64)
    spacing = max(1e-3, float(max_spacing))
    rad = max(0.0, float(radius))
    cap = max(4, int(max_points))

    e1, e2, up = _orthonormal_plane_basis(local_up)
    z_proj = pts @ up
    z_min = float(z_proj.min())
    sole = pts[z_proj <= z_min + max(float(sole_band_m), 1e-4)]
    if sole.shape[0] == 0:
        sole = pts

    uv = np.column_stack([sole @ e1, sole @ e2])
    poly_2d: NDArray[np.float64]
    if uv.shape[0] >= 3:
        try:
            hull2 = ConvexHull(uv, qhull_options="QJ")
            poly_2d = uv[hull2.vertices]
        except QhullError:
            lo2, hi2 = uv.min(axis=0), uv.max(axis=0)
            poly_2d = np.array(
                [[lo2[0], lo2[1]], [hi2[0], lo2[1]], [hi2[0], hi2[1]], [lo2[0], hi2[1]]],
                dtype=np.float64,
            )
    else:
        poly_2d = uv

    # 1. Walk the closed perimeter keeping all 4 (±e1, ±e2) extrema and ensuring
    #    every consecutive perimeter edge gap is <= max_spacing.
    perim_list: list[NDArray[np.float64]] = []
    n_poly = len(poly_2d)
    if n_poly >= 2:
        extreme_idx = {
            int(np.argmin(poly_2d[:, 0])),
            int(np.argmax(poly_2d[:, 0])),
            int(np.argmin(poly_2d[:, 1])),
            int(np.argmax(poly_2d[:, 1])),
        }
        start_i = min(extreme_idx)
        ordered = np.roll(poly_2d, -start_i, axis=0)
        ext_shifted = {(idx - start_i) % n_poly for idx in extreme_idx}
        last_pt = ordered[0]
        perim_list.append(last_pt)
        for i in range(n_poly):
            a = ordered[i]
            next_idx = (i + 1) % n_poly
            b = ordered[next_idx]
            edge_len = float(np.linalg.norm(b - a))
            if edge_len > spacing:
                if float(np.linalg.norm(a - last_pt)) > 1e-6:
                    perim_list.append(a)
                    last_pt = a
                n_seg = int(math.ceil(edge_len / spacing))
                for k in range(1, n_seg):
                    t = float(k) / float(n_seg)
                    pt = (1.0 - t) * a + t * b
                    perim_list.append(pt)
                    last_pt = pt
                if next_idx != 0:
                    perim_list.append(b)
                    last_pt = b
            else:
                # Lookahead invariant: keep ``norm(cur_vertex - last_pt) <= spacing``.
                # If advancing to ``b`` would exceed ``spacing`` from ``last_pt``,
                # emit ``a`` first so every consecutive pair (including wrap-around)
                # has Euclidean gap <= ``spacing``.
                if float(np.linalg.norm(b - last_pt)) > spacing and (
                    float(np.linalg.norm(a - last_pt)) > 1e-6
                ):
                    perim_list.append(a)
                    last_pt = a
                if next_idx != 0:
                    dist_from_last = float(np.linalg.norm(b - last_pt))
                    if dist_from_last >= 0.7 * spacing or next_idx in ext_shifted:
                        perim_list.append(b)
                        last_pt = b
        wrap_len = float(np.linalg.norm(ordered[0] - last_pt))
        if wrap_len > spacing:
            n_wrap = int(math.ceil(wrap_len / spacing))
            for k in range(1, n_wrap):
                t = float(k) / float(n_wrap)
                perim_list.append((1.0 - t) * last_pt + t * ordered[0])
    elif n_poly == 1:
        perim_list.append(poly_2d[0])

    perim_arr = np.asarray(perim_list, dtype=np.float64).reshape(-1, 2)
    if len(perim_arr) > 0:
        _, first_p = np.unique(np.round(perim_arr, 6), axis=0, return_index=True)
        perim_arr = perim_arr[np.sort(first_p)]

    # 2. Interior grid points strictly inside the 2D polygon to guard middle-of-sole over risers.
    lo2, hi2 = poly_2d.min(axis=0), poly_2d.max(axis=0)
    span2 = hi2 - lo2
    interior_samples: list[NDArray[np.float64]] = []
    if n_poly >= 3 and float(span2.min()) > 0.5 * spacing:
        nx = max(1, int(math.floor(span2[0] / spacing)))
        ny = max(1, int(math.floor(span2[1] / spacing)))
        xs = np.linspace(lo2[0], hi2[0], nx + 2)[1:-1]
        ys = np.linspace(lo2[1], hi2[1], ny + 2)[1:-1]
        c2 = poly_2d.mean(axis=0)
        inward_n = []
        inward_d = []
        for i in range(n_poly):
            a = poly_2d[i]
            b = poly_2d[(i + 1) % n_poly]
            d = b - a
            dn = float(np.linalg.norm(d))
            if dn < 1e-9:
                continue
            n_edge = np.array([-d[1], d[0]], dtype=np.float64) / dn
            if float(np.dot(n_edge, c2 - a)) < 0.0:
                n_edge = -n_edge
            inward_n.append(n_edge)
            inward_d.append(float(np.dot(n_edge, a)))
        if inward_n:
            n_mat = np.asarray(inward_n, dtype=np.float64)
            d_vec = np.asarray(inward_d, dtype=np.float64)
            for gx in xs:
                for gy in ys:
                    p2 = np.array([gx, gy], dtype=np.float64)
                    if np.all(n_mat @ p2 >= d_vec - 1e-6):
                        interior_samples.append(p2)

    int_arr = (
        np.asarray(interior_samples, dtype=np.float64).reshape(-1, 2)
        if interior_samples
        else np.zeros((0, 2), dtype=np.float64)
    )

    def _fps_select(
        candidates: NDArray[np.float64], seed_pts: NDArray[np.float64], k_pick: int
    ) -> NDArray[np.float64]:
        if k_pick <= 0 or len(candidates) == 0:
            return np.zeros((0, 2), dtype=np.float64)
        if len(candidates) <= k_pick:
            return candidates
        rem = list(range(len(candidates)))
        chosen: list[int] = []
        if len(seed_pts) > 0:
            nearest = np.min(
                np.linalg.norm(candidates[:, None, :] - seed_pts[None, :, :], axis=-1), axis=1
            )
        else:
            nearest = np.full(len(candidates), np.inf, dtype=np.float64)
        while len(chosen) < k_pick and rem:
            pick_rel = int(np.argmax(nearest))
            pick = rem.pop(pick_rel)
            chosen.append(pick)
            if rem:
                d_new = np.linalg.norm(candidates[rem] - candidates[pick], axis=-1)
                nearest = np.minimum(np.delete(nearest, pick_rel), d_new)
        return candidates[chosen]

    if preserve_perimeter:
        # Always preserve the full <= max_spacing perimeter outline; cap interior separately.
        int_budget = max(0, cap - len(perim_arr))
        int_kept = _fps_select(int_arr, perim_arr, int_budget)
        arr_2d = np.vstack([perim_arr, int_kept]) if len(int_kept) else perim_arr
    else:
        combined = np.vstack([perim_arr, int_arr]) if len(int_arr) else perim_arr
        _, first = np.unique(np.round(combined, 6), axis=0, return_index=True)
        arr_2d = combined[np.sort(first)]
        if len(arr_2d) > cap:
            seed_idxs: list[int] = []
            for idx in (
                int(np.argmin(arr_2d[:, 0])),
                int(np.argmax(arr_2d[:, 0])),
                int(np.argmin(arr_2d[:, 1])),
                int(np.argmax(arr_2d[:, 1])),
            ):
                if idx not in seed_idxs:
                    seed_idxs.append(idx)
            seed_idxs = seed_idxs[:cap]
            seed_set = set(seed_idxs)
            rem_arr = np.asarray(
                [arr_2d[i] for i in range(len(arr_2d)) if i not in seed_set], dtype=np.float64
            )
            extra = _fps_select(rem_arr, arr_2d[seed_idxs], cap - len(seed_idxs))
            arr_2d = np.vstack([arr_2d[seed_idxs], extra]) if len(extra) else arr_2d[seed_idxs]

    z_center = z_min + rad
    return arr_2d[:, 0:1] * e1[None, :] + arr_2d[:, 1:2] * e2[None, :] + z_center * up[None, :]


def foot_sole_edge_points(
    mj_model: Any,
    foot_links: Sequence[str],
    *,
    max_spacing: float = 0.02,
    radius: float = 0.002,
    max_points_per_foot: int = 24,
    preserve_perimeter: bool = True,
) -> list[Any]:
    """Sample dense sole perimeter/interior sphere points for ``foot_links`` on ``mj_model``.

    Returns :class:`~hhtools.retarget.interaction_mesh.mpc_loop.RobotMpcPoint`
    entries (semantic ``"sole_edge"``) ready for :class:`TerrainConstraint`.
    """
    import mujoco

    from hhtools.retarget.frax_backend.collision import _body_points
    from hhtools.retarget.interaction_mesh.mpc_loop import RobotMpcPoint

    data = mujoco.MjData(mj_model)
    mujoco.mj_forward(mj_model, data)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    out: list[RobotMpcPoint] = []
    seen: set[str] = set()
    for link in foot_links:
        bname = str(link)
        if not bname or bname in seen:
            continue
        bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, bname)
        if bid <= 0:
            continue
        seen.add(bname)
        verts = _body_points(mj_model, bname)
        if verts.shape[0] == 0:
            continue
        rot = np.asarray(data.xmat[bid], dtype=np.float64).reshape(3, 3)
        local_up = rot.T @ world_up
        samples = sample_sole_edge_points(
            verts,
            local_up=local_up,
            max_spacing=max_spacing,
            radius=radius,
            max_points=max_points_per_foot,
            preserve_perimeter=preserve_perimeter,
        )
        for pt in samples:
            out.append(RobotMpcPoint(body_name=bname, local_offset=pt, semantic="sole_edge"))
    return out
