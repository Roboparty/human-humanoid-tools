# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
#
# Multi-slice head clearance sampling adapted from EMR (Apache-2.0):
# https://github.com/Beat-in-our-hearts/EMR
"""Multi-slice head clearance point sampling for FRAX scene constraints.

Single head collision spheres underfill visors, cameras, helmets, and brows
during parkour crawls, vaults, and overhead-obstacle clearances.
:func:`head_clearance_points` samples horizontal perimeter rings across
``n_slices`` vertical Z-bands plus the crown apex of every head body, returning
:class:`~hhtools.retarget.interaction_mesh.mpc_loop.RobotMpcPoint` entries that
plug directly into terrain and object barriers.

This module has zero top-level ``jax``, ``frax``, ``mujoco``, ``torch``, or
``coacd`` imports.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from hhtools.retarget.interaction_mesh.mpc_loop import RobotMpcPoint

__all__ = [
    "HEAD_FALLBACK_TAGS",
    "HEAD_PRIMARY_TAGS",
    "head_clearance_points",
    "head_slice_points_from_vertices",
]

#: Primary head-body name substrings.
HEAD_PRIMARY_TAGS: tuple[str, ...] = ("head", "skull", "helmet", "visor", "camera")
#: Fallback head-region tags used only when no primary head body has geometry.
HEAD_FALLBACK_TAGS: tuple[str, ...] = ("neck",)


def head_slice_points_from_vertices(
    vertices: NDArray[np.float64],
    *,
    n_slices: int = 3,
    points_per_slice: int = 8,
    include_crown: bool = True,
) -> NDArray[np.float64]:
    """Sample multi-slice horizontal perimeter rings + crown apex from ``vertices``.

    Partitions the vertex Z-span into ``n_slices`` vertical bands; inside each
    band divides azimuth around the band XY centroid into ``points_per_slice``
    angular sectors and retains the radially outermost point per non-empty
    sector.  Deterministic and duplicate-free.
    """
    pts = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    if pts.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float64)
    finite = np.all(np.isfinite(pts), axis=1)
    pts = pts[finite]
    if pts.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float64)

    slices = max(1, int(n_slices))
    sectors = max(3, int(points_per_slice))
    z_min = float(pts[:, 2].min())
    z_max = float(pts[:, 2].max())
    z_span = z_max - z_min

    picked: list[NDArray[np.float64]] = []
    if z_span <= 1e-6:
        bands = [pts]
    else:
        edges = np.linspace(z_min, z_max, slices + 1)
        bands = []
        for s in range(slices):
            lo, hi = edges[s], edges[s + 1]
            mask = (pts[:, 2] >= lo) & (pts[:, 2] <= hi if s == slices - 1 else pts[:, 2] < hi)
            if mask.any():
                bands.append(pts[mask])

    for band in bands:
        center_xy = band[:, :2].mean(axis=0)
        rel = band[:, :2] - center_xy[None, :]
        r2 = np.sum(rel * rel, axis=1)
        angles = np.arctan2(rel[:, 1], rel[:, 0])  # [-pi, pi]
        sec_idx = np.floor((angles + np.pi) / (2.0 * np.pi) * sectors).astype(int)
        sec_idx = np.clip(sec_idx, 0, sectors - 1)
        for sec in range(sectors):
            in_sec = np.flatnonzero(sec_idx == sec)
            if in_sec.size == 0:
                continue
            best = in_sec[int(np.argmax(r2[in_sec]))]
            picked.append(band[best])

    if include_crown:
        picked.append(pts[int(np.argmax(pts[:, 2]))])
        picked.append(pts[int(np.argmin(pts[:, 2]))])

    if not picked:
        return np.zeros((0, 3), dtype=np.float64)
    out = np.asarray(picked, dtype=np.float64)
    _, first = np.unique(np.round(out, 6), axis=0, return_index=True)
    return out[np.sort(first)]


def _collect_body_mesh_and_prim_points(mj_model: Any, body_name: str) -> NDArray[np.float64]:
    """Collect local geometry points of ``body_name`` (colliding or visual fallback)."""
    from hhtools.retarget.frax_backend.collision import _body_points

    pts = _body_points(mj_model, body_name)
    return np.asarray(pts, dtype=np.float64).reshape(-1, 3)


_TORSO_TAGS: tuple[str, ...] = ("torso", "chest", "waist", "trunk", "upper_body", "spine")


def _fused_head_crown_points(
    mj_model: Any, *, n_slices: int, points_per_slice: int
) -> list[RobotMpcPoint]:
    """Fallback for robots whose head is fused into the upper torso body (e.g. rp1, toy).

    Locates the highest-Z torso/chest/waist body in zero pose and samples multi-slice
    rings across its upper head/crown cap (top 35% of body height, capped at 0.28 m).
    """
    import mujoco

    from hhtools.retarget.interaction_mesh.mpc_loop import RobotMpcPoint

    data = mujoco.MjData(mj_model)
    mujoco.mj_forward(mj_model, data)
    best_body: str | None = None
    best_top_z = -np.inf
    best_pts: NDArray[np.float64] | None = None
    best_world_z: NDArray[np.float64] | None = None

    for bid in range(1, int(mj_model.nbody)):
        name = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
        low = name.lower()
        if not name or not any(tag in low for tag in _TORSO_TAGS):
            continue
        pts = _collect_body_mesh_and_prim_points(mj_model, name)
        if pts.shape[0] == 0:
            continue
        rot = np.asarray(data.xmat[bid], dtype=np.float64).reshape(3, 3)
        pos = np.asarray(data.xpos[bid], dtype=np.float64)
        world_z = (pts @ rot.T + pos[None, :])[:, 2]
        top_z = float(world_z.max())
        if top_z > best_top_z:
            best_top_z = top_z
            best_body = name
            best_pts = pts
            best_world_z = world_z

    if best_body is None or best_pts is None or best_world_z is None:
        return []
    z_span = float(best_world_z.max() - best_world_z.min())
    cap_depth = min(0.28, max(0.08, 0.35 * z_span))
    cap_pts = best_pts[best_world_z >= best_top_z - cap_depth]
    if cap_pts.shape[0] == 0:
        cap_pts = best_pts
    ring_pts = head_slice_points_from_vertices(
        cap_pts, n_slices=n_slices, points_per_slice=points_per_slice
    )
    return [
        RobotMpcPoint(body_name=best_body, local_offset=pt, semantic="head_clearance")
        for pt in ring_pts
    ]


def head_clearance_points(
    mj_model: Any,
    *,
    head_links: Sequence[str] = (),
    n_slices: int = 3,
    points_per_slice: int = 8,
) -> list[RobotMpcPoint]:
    """Sample multi-slice clearance points on the robot's head body (or bodies).

    Prefers explicit ``head_links`` (e.g. from ``preset.ik_map``) and bodies
    matching :data:`HEAD_PRIMARY_TAGS`; falls back to :data:`HEAD_FALLBACK_TAGS`,
    then to the crown cap of the highest torso body when the head is fixed-joint
    fused into the torso.
    """
    import mujoco

    from hhtools.retarget.interaction_mesh.mpc_loop import RobotMpcPoint

    explicit = {str(n).strip() for n in head_links if str(n).strip()}
    primary_names: list[str] = []
    fallback_names: list[str] = []
    for bid in range(1, int(mj_model.nbody)):
        name = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
        if not name:
            continue
        low = name.lower()
        if name in explicit or any(tag in low for tag in HEAD_PRIMARY_TAGS):
            primary_names.append(name)
        elif any(tag in low for tag in HEAD_FALLBACK_TAGS):
            fallback_names.append(name)

    def _sample_bodies(names: list[str]) -> list[RobotMpcPoint]:
        result: list[RobotMpcPoint] = []
        for bname in names:
            verts = _collect_body_mesh_and_prim_points(mj_model, bname)
            if verts.shape[0] == 0:
                continue
            ring_pts = head_slice_points_from_vertices(
                verts, n_slices=n_slices, points_per_slice=points_per_slice
            )
            for pt in ring_pts:
                result.append(
                    RobotMpcPoint(
                        body_name=bname,
                        local_offset=pt,
                        semantic="head_clearance",
                    )
                )
        return result

    pts_out = _sample_bodies(primary_names)
    if not pts_out and fallback_names:
        pts_out = _sample_bodies(fallback_names)
    if not pts_out:
        pts_out = _fused_head_crown_points(
            mj_model, n_slices=n_slices, points_per_slice=points_per_slice
        )
    return pts_out
