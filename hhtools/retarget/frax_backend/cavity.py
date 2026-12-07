# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
#
# Open-container cavity filling and hand-free grasp pocket carving adapted from
# EMR (Apache-2.0): https://github.com/Beat-in-our-hearts/EMR
"""Open-container ``cavity_fill`` and ``hand_free_solid`` for FRAX object SDFs.

Thin-walled open containers (cups, bowls, mugs, buckets) trap collision spheres
and hand surface points inside their hollow interiors when represented solely as
thin surface shells.  This module provides:

1. :func:`cavity_fill_mesh` — voxelizes a scaled object mesh, fills closed
   voids (``raw_solid``), and detects one-sided open cavities via 6-direction
   axial ray casting (``>= 5`` blocked axial directions).  Requiring at least 5
   blocked directions mathematically guarantees that any through-hole or handle
   loop with a 2-ray pass-through along an axis has ``<= 4`` blocked directions
   and remains strictly open.  Filling is gated by ``cavity_ratio >= threshold``
   (default ``1.0``: open cavity volume at least as large as raw solid volume)
   so solid objects, chairs, and dented blocks are never altered.  Results are
   persisted in a content-addressed ``.npz`` + ``.json`` disk cache (no pickle).
2. :func:`hand_free_solid` — when the source human hand legitimately reaches
   into a filled cavity (e.g. pinching a rim or scooping), carves a clearance
   pocket exclusively out of ``cavity_mask`` while keeping ``raw_solid`` walls
   strictly untouched.

This module has zero top-level ``jax``, ``frax``, ``mujoco``, ``torch``, or
``coacd`` imports.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import tempfile
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

_log = logging.getLogger(__name__)

__all__ = [
    "CAVITY_SCHEMA_VERSION",
    "DEFAULT_CAVITY_RATIO_THRESHOLD",
    "DEFAULT_HAND_CLEARANCE_M",
    "CavityFillResult",
    "cavity_fill_mesh",
    "detect_open_cavity_voxels",
    "hand_free_solid",
]

CAVITY_SCHEMA_VERSION = 7
DEFAULT_CAVITY_RATIO_THRESHOLD = 1.0
DEFAULT_HAND_CLEARANCE_M = 0.02
DEFAULT_MAX_GRID_DIM = 160


@dataclass(frozen=True)
class CavityFillResult:
    """Voxelized cavity-fill result for one scaled object mesh."""

    #: True iff ``cavity_ratio >= threshold`` and at least one cavity voxel exists.
    applied: bool
    #: ``cavity_voxels / max(raw_solid_voxels, 1)``.
    cavity_ratio: float
    #: Original surface shell with closed interior holes filled, shape ``(nx, ny, nz)``.
    raw_solid: NDArray[np.bool_]
    #: Open-cavity voxels strictly disjoint from ``raw_solid``, shape ``(nx, ny, nz)``.
    cavity_mask: NDArray[np.bool_]
    #: Effective solid occupancy after cavity fill and optional hand-pocket carving.
    filled_solid: NDArray[np.bool_]
    #: Number of ``cavity_mask`` voxels carved by :func:`hand_free_solid`.
    pocket_carved_voxels: int
    #: Object-local coordinates of voxel ``(0, 0, 0)`` center, shape ``(3,)``.
    origin: NDArray[np.float64]
    #: Effective voxel pitch in metres.
    voxel: float
    #: Content-addressed SHA-256 prefix for geometry cache lookup.
    content_hash: str


def _has_clear_los(
    solid: NDArray[np.bool_], p0: NDArray[np.float64], target: NDArray[np.float64]
) -> NDArray[np.bool_]:
    """True for points in ``p0`` (M, 3) whose straight segment to ``target`` avoids ``solid``."""
    n_pts = int(p0.shape[0])
    if n_pts == 0:
        return np.zeros(0, dtype=bool)
    diff = target[None, :] - p0
    dist = np.linalg.norm(diff, axis=1)
    max_steps = int(math.ceil(float(dist.max()))) if dist.size else 0
    if max_steps <= 0:
        return np.ones(n_pts, dtype=bool)
    step = diff / np.maximum(dist[:, None], 1e-12)
    nx, ny, nz = solid.shape
    clear = np.ones(n_pts, dtype=bool)
    rem = np.arange(n_pts)
    for k in range(1, max_steps + 1):
        still = dist[rem] > (float(k) + 0.5)
        if not still.any():
            break
        rem = rem[still]
        pos = p0[rem] + float(k) * step[rem]
        idx = np.rint(pos).astype(np.int32)
        inb = (
            (idx[:, 0] >= 0)
            & (idx[:, 0] < nx)
            & (idx[:, 1] >= 0)
            & (idx[:, 1] < ny)
            & (idx[:, 2] >= 0)
            & (idx[:, 2] < nz)
        )
        rem = rem[inb]
        idx = idx[inb]
        if rem.size == 0:
            break
        hit = solid[idx[:, 0], idx[:, 1], idx[:, 2]]
        if hit.any():
            clear[rem[hit]] = False
            rem = rem[~hit]
            if rem.size == 0:
                break
    return clear


def _ray_escapes(
    solid: NDArray[np.bool_], p0: NDArray[np.float64], direction: NDArray[np.float64]
) -> NDArray[np.bool_]:
    """True for points in ``p0`` (M, 3) whose ray along ``direction`` exits avoiding ``solid``."""
    n_pts = int(p0.shape[0])
    if n_pts == 0:
        return np.zeros(0, dtype=bool)
    max_comp = max(float(np.max(np.abs(direction))), 1e-12)
    step = direction / max_comp
    nx, ny, nz = solid.shape
    max_steps = int(math.ceil(math.sqrt(nx * nx + ny * ny + nz * nz))) + 2
    esc = np.ones(n_pts, dtype=bool)
    rem = np.arange(n_pts)
    pos = p0.copy()
    for _ in range(max_steps):
        pos += step
        idx = np.rint(pos).astype(np.int32)
        inb = (
            (idx[:, 0] >= 0)
            & (idx[:, 0] < nx)
            & (idx[:, 1] >= 0)
            & (idx[:, 1] < ny)
            & (idx[:, 2] >= 0)
            & (idx[:, 2] < nz)
        )
        if not inb.any():
            break
        rem = rem[inb]
        pos = pos[inb]
        idx = idx[inb]
        hit = solid[idx[:, 0], idx[:, 1], idx[:, 2]]
        if hit.any():
            esc[rem[hit]] = False
            keep = ~hit
            if not keep.any():
                break
            rem = rem[keep]
            pos = pos[keep]
    return esc


def _dominant_normal_axes_3d(
    n: NDArray[np.float64],
    w: NDArray[np.float64],
    vecs: NDArray[np.float64],
    tri_centroids: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Resolve a 3-fold degenerate covariance frame from observed 3-D face-normal clusters.

    Requires dominant planar face clusters (>=15% of total area) before overriding the
    eigenspace so curved/revolved shapes at an exact 3-way normal-eigenvalue tie (e.g. a
    magic-angle tapered cup) never snap to a single curved side facet; those fall back to
    area-weighted triangle-centroid covariance to recover their exact symmetry axis.
    """
    total_w = max(float(w.sum()), 1e-12)
    flip = (n[:, 2] < -1e-9) | (
        (np.abs(n[:, 2]) <= 1e-9)
        & ((n[:, 1] < -1e-9) | ((np.abs(n[:, 1]) <= 1e-9) & (n[:, 0] < 0.0)))
    )
    nc = np.where(flip[:, None], -n, n)
    q_keys = np.rint(nc * 40.0).astype(np.int64)
    uniq_keys, inv = np.unique(q_keys, axis=0, return_inverse=True)
    n_bins = int(uniq_keys.shape[0])
    bin_area = np.bincount(inv, weights=w, minlength=n_bins)
    bin_vec = np.zeros((n_bins, 3), dtype=np.float64)
    for ax in range(3):
        bin_vec[:, ax] = np.bincount(inv, weights=w * nc[:, ax], minlength=n_bins)
    bin_norm = np.linalg.norm(bin_vec, axis=1, keepdims=True)
    valid_b = bin_norm[:, 0] > 1e-12
    if valid_b.any():
        bin_dirs = bin_vec[valid_b] / bin_norm[valid_b]
        bin_w = bin_area[valid_b]
        order = np.argsort(-bin_w)[:64]
        cand_dirs = bin_dirs[order]
        scores = (np.abs(cand_dirs @ bin_dirs.T) >= 0.999) @ bin_w
        best1 = int(np.argmax(scores))
        if float(scores[best1]) >= 0.15 * total_w:
            d1 = cand_dirs[best1]
            dot1 = nc @ d1
            w1_mask = np.abs(dot1) >= 0.999
            v1 = np.sum(
                (w[w1_mask] * np.where(dot1[w1_mask] >= 0.0, 1.0, -1.0))[:, None] * nc[w1_mask], 0
            )
            a1 = v1 / max(float(np.linalg.norm(v1)), 1e-12)

            orth_cand = np.flatnonzero(np.abs(cand_dirs @ a1) <= 0.15)
            a2: NDArray[np.float64] | None = None
            if orth_cand.size > 0:
                best2 = int(orth_cand[int(np.argmax(scores[orth_cand]))])
                if float(scores[best2]) >= 0.15 * total_w:
                    d2 = cand_dirs[best2]
                    dot2 = nc @ d2
                    w2_mask = np.abs(dot2) >= 0.999
                    v2 = np.sum(
                        (w[w2_mask] * np.where(dot2[w2_mask] >= 0.0, 1.0, -1.0))[:, None]
                        * nc[w2_mask],
                        0,
                    )
                    v2 = v2 - float(np.dot(v2, a1)) * a1
                    n2 = float(np.linalg.norm(v2))
                    if n2 > 1e-9:
                        a2 = v2 / n2
            if a2 is None:
                proj = vecs.T - (vecs.T @ a1)[:, None] * a1[None, :]
                norms = np.linalg.norm(proj, axis=1)
                a2 = proj[int(np.argmax(norms))]
                a2 = a2 / max(float(np.linalg.norm(a2)), 1e-12)

            a3 = np.cross(a1, a2)
            a3 = a3 / max(float(np.linalg.norm(a3)), 1e-12)
            return np.ascontiguousarray(np.vstack([a1, a2, a3]), dtype=np.float64)

    # Curved/revolved 3-way tie fallback: area-weighted surface centroid covariance.
    mean_c = np.sum(tri_centroids * w[:, None], axis=0) / total_w
    dc = tri_centroids - mean_c[None, :]
    c_cov = (dc * w[:, None]).T @ dc
    c_evals, c_vecs = np.linalg.eigh(c_cov)
    if float(c_evals[2] - c_evals[0]) > 1e-4 * max(float(c_evals.sum()), 1e-12):
        return np.ascontiguousarray(c_vecs.T, dtype=np.float64)
    return np.ascontiguousarray(vecs.T, dtype=np.float64)


def _dominant_surface_normal_frame(
    verts: NDArray[np.float64], faces: NDArray[np.int64]
) -> NDArray[np.float64]:
    """Orthonormal 3x3 row-frame aligned with the mesh's dominant orthogonal face normals.

    Starts from the area-weighted face-normal covariance eigenvectors (exact for any
    asymmetric box/chair/L-shape and for the symmetry axis of curved cups/tubes).
    Whenever two or all three eigenvalues are nearly equal (e.g., a symmetric square
    tray or cube where ``eigh`` can pick oblique axes inside a degenerate eigenspace),
    resolves the ambiguous subspace from clustered observed face-normal directions.
    """
    if faces.size == 0 or verts.size == 0:
        return np.eye(3, dtype=np.float64)
    e1 = verts[faces[:, 1]] - verts[faces[:, 0]]
    e2 = verts[faces[:, 2]] - verts[faces[:, 0]]
    cr = np.cross(e1, e2)
    area = 0.5 * np.linalg.norm(cr, axis=1)
    ok = area > 1e-12
    if not ok.any():
        return np.eye(3, dtype=np.float64)
    n = cr[ok] / (2.0 * area[ok, None])
    w = area[ok]

    cov = (n * w[:, None]).T @ n
    evals, vecs = np.linalg.eigh(cov)
    tr = max(float(evals.sum()), 1e-12)
    deg_tol = 0.05 * tr
    g01 = float(evals[1] - evals[0])
    g12 = float(evals[2] - evals[1])
    # Distinguish a sharp 2-fold tie (e.g. a revolved cup whose radial eigenvalues match to
    # machine precision while the axial eigenvalue differs by ~1-3%) from a genuine 3-fold tie.
    deg01 = g01 <= deg_tol and not (g12 <= deg_tol and g01 > max(1e-4 * tr, 4.0 * g12))
    deg12 = g12 <= deg_tol and not (g01 <= deg_tol and g12 > max(1e-4 * tr, 4.0 * g01))
    if deg01 and deg12:
        tri_c = (verts[faces[ok, 0]] + verts[faces[ok, 1]] + verts[faces[ok, 2]]) / 3.0
        return _dominant_normal_axes_3d(n, w, vecs, tri_c)
    if deg01 != deg12:
        a1 = vecs[:, 0] if deg12 else vecs[:, 2]
        b1, b2 = (vecs[:, 1], vecs[:, 2]) if deg12 else (vecs[:, 0], vecs[:, 1])
        u, v = n @ b1, n @ b2
        rad = np.hypot(u, v)
        use = rad > 0.25
        if use.any():
            ang = np.mod(np.arctan2(v[use], u[use]), np.pi)
            n_ang = 60  # 3-degree bins over [0, pi)
            bins = np.floor(ang / np.pi * n_ang).astype(np.int64) % n_ang
            hist = np.bincount(bins, weights=w[use], minlength=n_ang)
            smooth_h = hist + np.roll(hist, 1) + np.roll(hist, -1)
            peak_ang = (int(np.argmax(smooth_h)) + 0.5) * (np.pi / n_ang)
            nu, nv = u[use] / rad[use], v[use] / rad[use]
            dot_p = nu * np.cos(peak_ang) + nv * np.sin(peak_ang)
            near = np.abs(dot_p) >= 0.99
            if near.any():
                sgn = np.where(dot_p[near] >= 0.0, 1.0, -1.0)
                mu = float(np.sum(w[use][near] * sgn * nu[near]))
                mv = float(np.sum(w[use][near] * sgn * nv[near]))
                mn = float(np.hypot(mu, mv))
                if mn > 1e-12:
                    a2 = (mu / mn) * b1 + (mv / mn) * b2
                    a2 = a2 - float(np.dot(a2, a1)) * a1
                    a2 = a2 / max(float(np.linalg.norm(a2)), 1e-12)
                    a3 = np.cross(a1, a2)
                    a3 = a3 / max(float(np.linalg.norm(a3)), 1e-12)
                    return np.ascontiguousarray(np.vstack([a1, a2, a3]), dtype=np.float64)
    return np.ascontiguousarray(vecs.T, dtype=np.float64)


def _minimax_bridge_depth_ratio(
    sub: NDArray[np.bool_],
    mouth_a: NDArray[np.bool_],
    mouth_b: NDArray[np.bool_],
    outward_dir: NDArray[np.float64],
) -> float:
    """Minimum inward depth fraction required to connect ``mouth_a`` and ``mouth_b`` in ``sub``.

    A rim-bridging handle splits a single container mouth into two co-directional patches that
    reconnect immediately beneath the handle bar (ratio <= 0.25).  A U-shaped tube separates
    its two co-directional openings with a full solid wall all the way to the bottom bend
    (ratio >= 0.55).
    """
    from scipy.ndimage import binary_dilation, label

    pts_sub = np.argwhere(sub).astype(np.float64)
    if pts_sub.size == 0:
        return 1.0
    proj_sub = pts_sub @ outward_dir
    pts_m = np.argwhere(mouth_a | mouth_b).astype(np.float64)
    h_mouth = float((pts_m @ outward_dir).max())
    total_depth = max(h_mouth - float(proj_sub.min()), 1.0)
    depth_arr = np.full(sub.shape, np.inf, dtype=np.float64)
    depth_arr[sub] = h_mouth - proj_sub
    s6 = np.zeros((3, 3, 3), dtype=bool)
    s6[1, 1, 1] = True
    s6[0, 1, 1] = s6[2, 1, 1] = s6[1, 0, 1] = s6[1, 2, 1] = s6[1, 1, 0] = s6[1, 1, 2] = True
    seed_a = binary_dilation(mouth_a, structure=s6) & sub
    seed_b = binary_dilation(mouth_b, structure=s6) & sub
    if not (seed_a.any() and seed_b.any()):
        return 1.0
    lo, hi = 0.0, total_depth
    for _ in range(7):
        mid = 0.5 * (lo + hi)
        allowed = sub & (depth_arr <= mid + 1e-6)
        lbl, _ = label(allowed, structure=s6)
        la = set(lbl[seed_a & allowed].tolist()) - {0}
        lb = set(lbl[seed_b & allowed].tolist()) - {0}
        if la & lb:
            hi = mid
        else:
            lo = mid
    return float(hi / total_depth)


def _mouth_patches(
    sub: NDArray[np.bool_], ext_air: NDArray[np.bool_]
) -> tuple[list[NDArray[np.bool_]], list[NDArray[np.float64]], list[NDArray[np.float64]]]:
    """Masks, centroids, and outward unit normals of 26-connected mouth patches of ``sub``."""
    from scipy.ndimage import binary_dilation, label

    s6 = np.zeros((3, 3, 3), dtype=bool)
    s6[1, 1, 1] = True
    s6[0, 1, 1] = s6[2, 1, 1] = s6[1, 0, 1] = s6[1, 2, 1] = s6[1, 1, 0] = s6[1, 1, 2] = True
    s26 = np.ones((3, 3, 3), dtype=bool)

    mouth = binary_dilation(sub, structure=s6) & ext_air
    ml, nm = label(mouth, structure=s26)
    masks: list[NDArray[np.bool_]] = []
    centroids: list[NDArray[np.float64]] = []
    normals: list[NDArray[np.float64]] = []
    for mid in range(1, int(nm) + 1):
        m_mask = ml == mid
        if int(m_mask.sum()) < 2:
            continue
        m_pts = np.argwhere(m_mask).astype(np.float64)
        n_sum = np.zeros(3, dtype=np.float64)
        for ax, sgn in ((0, 1), (0, -1), (1, 1), (1, -1), (2, 1), (2, -1)):
            n_sum[ax] += float(sgn * int((m_mask & np.roll(sub, sgn, axis=ax)).sum()))
        nn = float(np.linalg.norm(n_sum))
        if nn < 1e-9:
            continue
        masks.append(m_mask)
        centroids.append(m_pts.mean(axis=0))
        normals.append(n_sum / nn)
    return masks, centroids, normals


def _has_opposing_or_deep_split_mouths(
    sub: NDArray[np.bool_],
    masks: list[NDArray[np.bool_]],
    normals: list[NDArray[np.float64]],
    *,
    max_same_cos: float = 0.25,
    max_bridge_depth_ratio: float = 0.35,
) -> tuple[bool, bool]:
    """Return ``(has_deep_u_split, has_opposing)`` for mouth patches of ``sub``."""
    has_deep = False
    has_opp = False
    for a in range(len(masks)):
        for b in range(a + 1, len(masks)):
            if float(np.dot(normals[a], normals[b])) <= max_same_cos:
                has_opp = True
            else:
                u_avg = normals[a] + normals[b]
                u_avg = u_avg / max(float(np.linalg.norm(u_avg)), 1e-12)
                if _minimax_bridge_depth_ratio(sub, masks[a], masks[b], u_avg) > (
                    max_bridge_depth_ratio
                ):
                    has_deep = True
                    return has_deep, has_opp
    return has_deep, has_opp


def _hull_air_and_through_holes(
    solid: NDArray[np.bool_],
) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """Return ``(hull_air, through_holes)`` inside ``convex_hull(solid) \\ solid``.

    * Co-directional mouth pairs whose shallowest internal connection dips past 35% of the
      cavity depth (U-shaped tubes with two upward openings) exclude the entire component.
    * Opposing/non-coplanar mouth pairs (``dot <= 0.25``) exclude voxels with clear opposing
      sightlines (straight/tapered tubes at any angle and air underneath tall arch handles),
      preserving open-container interiors below the rim.
    """
    from scipy.ndimage import find_objects, label
    from scipy.spatial import ConvexHull, QhullError

    empty = np.zeros_like(solid, dtype=bool)
    any_xy = solid.any(axis=2)
    if int(any_xy.sum()) < 3:
        return empty, empty
    nz = int(solid.shape[2])
    xs, ys = np.nonzero(any_xy)
    cols = solid[xs, ys]
    z_min = np.argmax(cols, axis=1)
    z_max = (nz - 1) - np.argmax(cols[:, ::-1], axis=1)
    pts_lo = np.column_stack([xs, ys, z_min])
    pts_hi = np.column_stack([xs, ys, z_max])
    diff_mask = z_max != z_min
    extreme_pts = (
        np.vstack([pts_lo, pts_hi[diff_mask]]).astype(np.float64)
        if diff_mask.any()
        else pts_lo.astype(np.float64)
    )
    if extreme_pts.shape[0] < 4:
        return empty, empty
    span = extreme_pts.max(axis=0) - extreme_pts.min(axis=0)
    if float(span.min()) < 1.0:
        return empty, empty
    try:
        hull = ConvexHull(extreme_pts)
    except QhullError:
        return empty, empty

    lo = extreme_pts.min(axis=0).astype(int)
    hi = extreme_pts.max(axis=0).astype(int)
    sub_shape = (hi[0] - lo[0] + 1, hi[1] - lo[1] + 1, hi[2] - lo[2] + 1)
    gx, gy, gz = np.mgrid[lo[0] : hi[0] + 1, lo[1] : hi[1] + 1, lo[2] : hi[2] + 1]
    coords = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()]).astype(np.float64)
    sub_solid_flat = solid[lo[0] : hi[0] + 1, lo[1] : hi[1] + 1, lo[2] : hi[2] + 1].ravel()
    active = np.flatnonzero(~sub_solid_flat)
    eqs = np.asarray(hull.equations, dtype=np.float64)
    for eq in eqs:
        if active.size == 0:
            break
        keep = (coords[active] @ eq[:3] + eq[3]) <= 1e-6
        active = active[keep]
    if active.size == 0:
        return empty, empty

    hull_air = np.zeros_like(solid, dtype=bool)
    sub_air_flat = np.zeros(sub_solid_flat.shape, dtype=bool)
    sub_air_flat[active] = True
    hull_air[lo[0] : hi[0] + 1, lo[1] : hi[1] + 1, lo[2] : hi[2] + 1] = sub_air_flat.reshape(
        sub_shape
    )

    s6 = np.zeros((3, 3, 3), dtype=bool)
    s6[1, 1, 1] = True
    s6[0, 1, 1] = s6[2, 1, 1] = s6[1, 0, 1] = s6[1, 2, 1] = s6[1, 1, 0] = s6[1, 1, 2] = True

    solid_pad = np.pad(solid, 1, mode="constant", constant_values=False)
    hull_pad = np.pad(hull_air, 1, mode="constant", constant_values=False)
    ext_air_pad = (~solid_pad) & (~hull_pad)
    comp_labels, _ = label(hull_pad, structure=s6)
    through_pad = np.zeros_like(hull_pad, dtype=bool)
    for cid, slc in enumerate(find_objects(comp_labels), start=1):
        if slc is None:
            continue
        exp = tuple(
            slice(max(0, s.start - 1), min(comp_labels.shape[ax], s.stop + 1))
            for ax, s in enumerate(slc)
        )
        sub_comp = comp_labels[exp] == cid
        m_masks, m_centroids, m_normals = _mouth_patches(sub_comp, ext_air_pad[exp])
        if len(m_masks) < 2:
            continue
        is_u_tube, has_opp = _has_opposing_or_deep_split_mouths(sub_comp, m_masks, m_normals)
        if is_u_tube:
            through_pad[exp] |= sub_comp
            continue
        if not has_opp:
            continue
        sub_pts = np.argwhere(sub_comp).astype(np.float64)
        sub_solid_exp = solid_pad[exp]
        los_c = [_has_clear_los(sub_solid_exp, sub_pts, c) for c in m_centroids]
        esc_n = [_ray_escapes(sub_solid_exp, sub_pts, u) for u in m_normals]
        unit_c = [
            (c[None, :] - sub_pts)
            / np.maximum(np.linalg.norm(c[None, :] - sub_pts, axis=1, keepdims=True), 1e-12)
            for c in m_centroids
        ]
        is_thr = np.zeros(len(sub_pts), dtype=bool)
        for a in range(len(m_centroids)):
            for b in range(a + 1, len(m_centroids)):
                if float(np.dot(m_normals[a], m_normals[b])) > 0.25:
                    continue
                cc = los_c[a] & los_c[b] & (np.sum(unit_c[a] * unit_c[b], axis=1) < -0.25)
                uc = esc_n[a] & los_c[b] & ((unit_c[b] @ m_normals[a]) < -0.25)
                cu = los_c[a] & esc_n[b] & ((unit_c[a] @ m_normals[b]) < -0.25)
                uu = esc_n[a] & esc_n[b] & (float(np.dot(m_normals[a], m_normals[b])) < -0.25)
                is_thr |= cc | uc | cu | uu
        if is_thr.any():
            tp = sub_pts[is_thr].astype(int)
            sub_thr = np.zeros_like(sub_comp, dtype=bool)
            sub_thr[tp[:, 0], tp[:, 1], tp[:, 2]] = True
            through_pad[exp] |= sub_thr
    return hull_air, through_pad[1:-1, 1:-1, 1:-1]


def detect_open_cavity_voxels(
    raw_solid: NDArray[np.bool_],
    *,
    ray_axes: NDArray[np.float64] | None = None,
) -> NDArray[np.bool_]:
    """Detect one-sided open cavity voxels outside ``raw_solid``.

    Combines 6-direction ray enclosure (requiring ``>= 5`` blocked rays along
    ``ray_axes``, defaulting to world axes and set to the mesh's dominant
    surface-normal covariance frame by :func:`cavity_fill_mesh` for full
    rotation invariance) with topological through-hole exclusion:

    * **Open corner / chair-seat preservation**: in the wall-normal frame,
      an open corner has 3 blocked rays and an armchair seat has at most 4.
    * **Through-hole preservation (straight, tapered, bent, and U-shaped)**:
      opposing-mouth bore voxels and U-shaped tubes whose co-directional mouths
      only reconnect deep inside the cavity (``bridge_depth > 0.35``) are
      excluded while open containers with rim-bridging arch handles stay filled.
    """
    from scipy.ndimage import find_objects, label

    solid = np.asarray(raw_solid, dtype=bool)
    if solid.ndim != 3 or solid.size == 0 or not solid.any():
        return np.zeros_like(solid, dtype=bool)

    hull_air, through_holes = _hull_air_and_through_holes(solid)
    use_rotated = (
        ray_axes is not None
        and hull_air.any()
        and not np.allclose(np.max(np.abs(ray_axes), axis=1), 1.0, atol=1e-3)
    )
    if use_rotated:
        cand_pts = np.argwhere(hull_air & (~through_holes)).astype(np.float64)
        cand = np.zeros_like(solid, dtype=bool)
        if cand_pts.shape[0] > 0:
            hits_n = np.zeros(cand_pts.shape[0], dtype=np.uint8)
            for ax in range(3):
                hits_n += (~_ray_escapes(solid, cand_pts, ray_axes[ax])).astype(np.uint8)
                hits_n += (~_ray_escapes(solid, cand_pts, -ray_axes[ax])).astype(np.uint8)
            kept = hits_n >= 5
            if kept.any():
                kc = cand_pts[kept].astype(int)
                cand[kc[:, 0], kc[:, 1], kc[:, 2]] = True
    else:
        hit_neg_x = np.maximum.accumulate(solid, axis=0)
        hit_pos_x = np.maximum.accumulate(solid[::-1, :, :], axis=0)[::-1, :, :]
        hit_neg_y = np.maximum.accumulate(solid, axis=1)
        hit_pos_y = np.maximum.accumulate(solid[:, ::-1, :], axis=1)[:, ::-1, :]
        hit_neg_z = np.maximum.accumulate(solid, axis=2)
        hit_pos_z = np.maximum.accumulate(solid[:, :, ::-1], axis=2)[:, :, ::-1]

        hits = (
            hit_neg_x.astype(np.uint8)
            + hit_pos_x.astype(np.uint8)
            + hit_neg_y.astype(np.uint8)
            + hit_pos_y.astype(np.uint8)
            + hit_neg_z.astype(np.uint8)
            + hit_pos_z.astype(np.uint8)
        )
        cand = (~solid) & (hits >= 5) & (~through_holes)

    if not cand.any():
        return cand

    # Final topological mouth check on remaining candidate components.
    s6 = np.zeros((3, 3, 3), dtype=bool)
    s6[1, 1, 1] = True
    s6[0, 1, 1] = s6[2, 1, 1] = s6[1, 0, 1] = s6[1, 2, 1] = s6[1, 1, 0] = s6[1, 1, 2] = True

    solid_pad = np.pad(solid, 1, mode="constant", constant_values=False)
    cand_pad = np.pad(cand, 1, mode="constant", constant_values=False)
    air_pad = (~solid_pad) & (~cand_pad)
    comp_labels, _ = label(cand_pad, structure=s6)
    out_pad = np.zeros_like(cand_pad, dtype=bool)

    slices = find_objects(comp_labels)
    for cid, slc in enumerate(slices, start=1):
        if slc is None:
            continue
        exp = tuple(
            slice(max(0, s.start - 1), min(comp_labels.shape[ax], s.stop + 1))
            for ax, s in enumerate(slc)
        )
        sub_comp = comp_labels[exp] == cid
        m_masks, _, m_normals = _mouth_patches(sub_comp, air_pad[exp])
        if len(m_masks) < 2:
            out_pad[exp] |= sub_comp
            continue
        is_u_tube, has_opp = _has_opposing_or_deep_split_mouths(sub_comp, m_masks, m_normals)
        if not is_u_tube and not has_opp:
            out_pad[exp] |= sub_comp

    return out_pad[1:-1, 1:-1, 1:-1]


def _cavity_cache_dir(cache_dir: Path | None) -> Path | None:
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
        path = Path(raw) / "cavity"
    else:
        try:
            from hhtools.utils.paths import hhtools_cache_dir

            path = hhtools_cache_dir() / "frax-cavity"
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


def _compute_mesh_hash(
    verts: NDArray[np.float64],
    faces: NDArray[np.int64],
    *,
    voxel: float,
    pad: float,
    max_grid_dim: int,
) -> str:
    h = hashlib.sha256()
    header = {
        "schema": CAVITY_SCHEMA_VERSION,
        "voxel": round(float(voxel), 9),
        "pad": round(float(pad), 9),
        "max_grid_dim": int(max_grid_dim),
        "n_verts": int(verts.shape[0]),
        "n_faces": int(faces.shape[0]),
    }
    h.update(json.dumps(header, sort_keys=True).encode("utf-8"))
    h.update(np.ascontiguousarray(verts, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(faces, dtype=np.int64).tobytes())
    return h.hexdigest()[:32]


def _load_cached_geometry(
    cdir: Path,
    content_hash: str,
) -> tuple[NDArray[np.bool_], NDArray[np.bool_], NDArray[np.float64], float] | None:
    npz_path = cdir / f"{content_hash}.npz"
    meta_path = cdir / f"{content_hash}.json"
    if not (npz_path.is_file() and meta_path.is_file()):
        return None
    try:
        manifest = json.loads(meta_path.read_text(encoding="utf-8"))
        if (
            int(manifest.get("schema", -1)) != CAVITY_SCHEMA_VERSION
            or str(manifest.get("content_hash", "")) != content_hash
        ):
            return None
        with np.load(npz_path, allow_pickle=False) as data:
            raw_solid = np.asarray(data["raw_solid"], dtype=bool)
            cavity_mask = np.asarray(data["cavity_mask"], dtype=bool)
            origin = np.asarray(data["origin"], dtype=np.float64).reshape(3)
            eff_voxel = float(np.asarray(data["voxel"], dtype=np.float64).reshape(-1)[0])
        if (
            raw_solid.ndim != 3
            or cavity_mask.shape != raw_solid.shape
            or not math.isfinite(eff_voxel)
            or eff_voxel <= 0.0
        ):
            return None
        return raw_solid, cavity_mask, origin, eff_voxel
    except Exception:
        _log.debug("ignoring corrupt cavity cache entry %s", content_hash, exc_info=True)
        return None


def _save_cached_geometry(
    cdir: Path,
    content_hash: str,
    raw_solid: NDArray[np.bool_],
    cavity_mask: NDArray[np.bool_],
    origin: NDArray[np.float64],
    eff_voxel: float,
) -> None:
    import io

    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        raw_solid=np.asarray(raw_solid, dtype=np.bool_),
        cavity_mask=np.asarray(cavity_mask, dtype=np.bool_),
        origin=np.asarray(origin, dtype=np.float64),
        voxel=np.asarray([eff_voxel], dtype=np.float64),
    )
    meta = {
        "schema": CAVITY_SCHEMA_VERSION,
        "content_hash": content_hash,
        "shape": [int(s) for s in raw_solid.shape],
        "voxel": float(eff_voxel),
    }
    try:
        _atomic_write_bytes(cdir / f"{content_hash}.npz", buf.getvalue())
        _atomic_write_bytes(
            cdir / f"{content_hash}.json",
            json.dumps(meta, sort_keys=True).encode("utf-8"),
        )
    except OSError:
        _log.debug("could not write cavity cache %s", content_hash, exc_info=True)


def cavity_fill_mesh(
    vertices: NDArray[np.float64],
    faces: NDArray[np.int64],
    *,
    voxel: float = 0.004,
    pad: float = 0.08,
    cavity_ratio_threshold: float = DEFAULT_CAVITY_RATIO_THRESHOLD,
    max_grid_dim: int = DEFAULT_MAX_GRID_DIM,
    cache_dir: Path | None = None,
    use_cache: bool = True,
) -> CavityFillResult:
    """Compute open-container cavity fill on a scaled object mesh.

    Args:
        vertices: ``(V, 3)`` mesh vertices in the scaled object-local frame.
        faces: ``(F, 3)`` triangle vertex indices.
        voxel: Target voxel pitch in metres (adaptively coarsened if the padded
            grid would exceed ``max_grid_dim`` along any axis).
        pad: Exterior padding (m) around mesh bounds.
        cavity_ratio_threshold: Minimum ``cavity_voxels / raw_solid_voxels``
            ratio required to enable cavity filling (default ``1.0``).
        max_grid_dim: Hard upper bound per voxel grid axis to prevent OOM on
            large props.
        cache_dir: Optional explicit cache directory (defaults to
            ``<hhtools_cache_dir>/frax-cavity``).
        use_cache: Set ``False`` to bypass disk caching.
    """
    verts = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    tris = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    if verts.shape[0] == 0 or tris.shape[0] == 0:
        raise ValueError("cavity_fill_mesh requires a non-empty mesh")
    if not math.isfinite(float(voxel)) or float(voxel) <= 0.0:
        raise ValueError(f"voxel must be finite and > 0, got {voxel!r}")
    if not math.isfinite(float(pad)) or float(pad) < 0.0:
        raise ValueError(f"pad must be finite and >= 0, got {pad!r}")
    if not math.isfinite(float(cavity_ratio_threshold)) or float(cavity_ratio_threshold) < 0.0:
        raise ValueError(
            f"cavity_ratio_threshold must be finite and >= 0, got {cavity_ratio_threshold!r}"
        )
    if int(max_grid_dim) < 8:
        raise ValueError(f"max_grid_dim must be >= 8, got {max_grid_dim!r}")

    content_hash = _compute_mesh_hash(
        verts, tris, voxel=float(voxel), pad=float(pad), max_grid_dim=int(max_grid_dim)
    )
    cdir = _cavity_cache_dir(cache_dir) if use_cache else None
    cached = _load_cached_geometry(cdir, content_hash) if cdir is not None else None
    if cached is not None:
        raw_solid, cavity_mask, origin, eff_voxel = cached
    else:
        import trimesh
        from scipy.ndimage import binary_fill_holes

        mesh = trimesh.Trimesh(vertices=verts, faces=tris, process=True)
        lo, hi = np.asarray(mesh.bounds, dtype=np.float64)
        span = np.maximum(hi - lo, 1e-4)
        eff_voxel = float(voxel)
        # Ensure padded grid stays within max_grid_dim per axis (leaving >= 2 margin voxels).
        max_span_padded = float(np.max(span)) + 2.0 * float(pad)
        if max_span_padded / eff_voxel + 4.0 > float(max_grid_dim):
            eff_voxel = max_span_padded / max(float(max_grid_dim) - 4.0, 4.0)

        surface = mesh.voxelized(eff_voxel)
        mat = np.asarray(surface.matrix, dtype=bool)
        margin = max(2, int(math.ceil(float(pad) / eff_voxel)) + 1)
        shell = np.pad(mat, margin, mode="constant", constant_values=False)
        origin = np.asarray(surface.translation, dtype=np.float64) - margin * eff_voxel
        raw_solid = np.asarray(binary_fill_holes(shell), dtype=bool)
        ray_axes = _dominant_surface_normal_frame(verts, tris)
        cavity_mask = detect_open_cavity_voxels(raw_solid, ray_axes=ray_axes)
        if cdir is not None:
            _save_cached_geometry(cdir, content_hash, raw_solid, cavity_mask, origin, eff_voxel)

    raw_count = int(raw_solid.sum())
    cav_count = int(cavity_mask.sum())
    ratio = float(cav_count) / float(max(raw_count, 1))
    applied = bool(cav_count > 0 and ratio >= float(cavity_ratio_threshold))
    filled_solid = (raw_solid | cavity_mask) if applied else raw_solid.copy()
    return CavityFillResult(
        applied=applied,
        cavity_ratio=ratio,
        raw_solid=raw_solid,
        cavity_mask=cavity_mask,
        filled_solid=filled_solid,
        pocket_carved_voxels=0,
        origin=origin,
        voxel=float(eff_voxel),
        content_hash=content_hash,
    )


def hand_free_solid(
    cavity_result: CavityFillResult,
    hand_local_points: NDArray[np.float64] | None,
    *,
    hand_clearance: float = DEFAULT_HAND_CLEARANCE_M,
) -> CavityFillResult:
    """Carve a legal grasp pocket out of ``cavity_mask`` where the source hand enters.

    Only voxels belonging to ``cavity_result.cavity_mask`` within
    ``hand_clearance`` (m) of any finite point in ``hand_local_points`` are
    cleared.  ``cavity_result.raw_solid`` (the container's physical walls) is
    **never** carved.
    """
    if not cavity_result.applied or hand_local_points is None:
        return cavity_result
    clearance = float(hand_clearance)
    if not math.isfinite(clearance) or clearance < 0.0:
        raise ValueError(f"hand_clearance must be finite and >= 0, got {hand_clearance!r}")

    pts = np.asarray(hand_local_points, dtype=np.float64).reshape(-1, 3)
    pts = pts[np.all(np.isfinite(pts), axis=1)] if pts.shape[0] > 0 else pts
    cav_idx = np.argwhere(cavity_result.cavity_mask) if pts.shape[0] > 0 else np.empty((0, 3), int)
    if cav_idx.shape[0] == 0:
        return cavity_result

    cav_centers = cavity_result.origin[None, :] + cav_idx.astype(np.float64) * cavity_result.voxel
    # Fast AABB pre-filter before KD-tree lookup.
    lo = cav_centers.min(axis=0) - clearance
    hi = cav_centers.max(axis=0) + clearance
    pts = pts[np.all((pts >= lo) & (pts <= hi), axis=1)]
    if pts.shape[0] == 0:
        return cavity_result

    from scipy.spatial import cKDTree

    tree = cKDTree(pts)
    dists, _ = tree.query(cav_centers, distance_upper_bound=clearance)
    carve = np.isfinite(dists) & (dists <= clearance)
    carved_count = int(carve.sum())
    if carved_count == 0:
        return cavity_result

    new_filled = cavity_result.filled_solid.copy()
    carved_idx = cav_idx[carve]
    new_filled[carved_idx[:, 0], carved_idx[:, 1], carved_idx[:, 2]] = False
    # Guarantee physical wall voxels are strictly preserved.
    new_filled |= cavity_result.raw_solid
    total_carved = int((cavity_result.cavity_mask & ~new_filled).sum())
    return replace(
        cavity_result,
        filled_solid=new_filled,
        pocket_carved_voxels=total_carved,
    )
