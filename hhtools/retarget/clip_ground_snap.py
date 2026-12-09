# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""Clip-wide foot floor snap for retargeted trajectories.

After Newton IK or Interaction-Mesh MPC, the floating base can sit a few
centimetres above ``z = 0`` even when the scaled source looks planted: IK
tracks ankle frames, not sole meshes, and foot geometry differs from the
human.  :func:`snap_joint_q_clip_floor` applies one global root-Z translation
so the **lowest foot sole among upright frames** (or all frames if none) sits
on ``ground_z`` while preserving relative jumps and steps.

Lie→stand clips must ignore prone-frame sole penetration when choosing the
snap reference — otherwise lifting those frames floats the standing feet.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from hhtools.robot.foot_geometry import (
    pelvis_offset_in_link_frame,
    quat_xyzw_to_rotmat,
    snapshot_configuration,
)

if TYPE_CHECKING:
    from hhtools.robot.loader import URDFRobotModel

_log = logging.getLogger(__name__)

# Pelvis/root above sole (m) to count as upright for snap reference selection.
UPRIGHT_ROOT_ABOVE_SOLE_M = 0.25
_UPRIGHT_ROOT_ABOVE_SOLE_M = UPRIGHT_ROOT_ABOVE_SOLE_M
# Lower percentile and bounds used by :func:`robust_floor_z_from_samples` to
# suppress sparse, shallow foot-penetration outliers without masking deep
# penetrations, continuous ramps, or brief airborne jump landings.
# ``_MAX_OUTLIER_FRAC`` is strictly below ``_PENETRATION_FLOOR_PERCENTILE / 100``
# so continuous lower tails are rejected, and ``_MIN_FLOOR_SUPPORT_FRAC``
# requires a genuine stance plateau near the candidate floor plane.
_PENETRATION_FLOOR_PERCENTILE = 10.0
_MAX_OUTLIER_DEPTH_M = 0.085
_MAX_OUTLIER_FRAC = 0.06
_FLOOR_TOL_M = 0.003
_FLOOR_SUPPORT_BAND_M = 0.020
_MIN_FLOOR_SUPPORT_FRAC = 0.20

__all__ = [
    "UPRIGHT_ROOT_ABOVE_SOLE_M",
    "foot_link_parts",
    "frame_min_foot_world_z",
    "measure_clip_min_foot_world_z",
    "robot_has_foot_floor_geometry",
    "robust_floor_z_from_samples",
    "snap_joint_q_clip_floor",
    "snap_joint_q_clip_floor_with_status",
]


def _root_transform(root_xyzw: NDArray) -> NDArray[np.float64]:
    root = np.asarray(root_xyzw, dtype=np.float64).reshape(-1)
    T = np.eye(4, dtype=np.float64)
    if root.size < 7:
        return T
    T[:3, 3] = root[:3]
    T[:3, :3] = quat_xyzw_to_rotmat(root[3:7])
    return T


def foot_link_parts(robot: URDFRobotModel) -> list[tuple[str, tuple]]:
    """Cached ``(link_name, mesh_parts)`` entries for the robot's foot links."""
    from hhtools.robot.foot_geometry import (
        _foot_contact_links,
        _foot_mesh_node_parts,
    )

    left, right = _foot_contact_links(robot)
    out: list[tuple[str, tuple]] = []
    for link in (left, right):
        if not link:
            continue
        parts = _foot_mesh_node_parts(robot, link)
        if parts:
            out.append((link, parts))
    return out


_foot_link_parts = foot_link_parts


def robot_has_foot_floor_geometry(robot: URDFRobotModel) -> bool:
    """True when ``robot`` has measurable foot meshes/links for floor snapping."""
    return bool(foot_link_parts(robot))


def frame_min_foot_world_z(
    robot: URDFRobotModel,
    root7: NDArray,
    *,
    foot_parts: list[tuple[str, tuple]],
) -> float | None:
    """Lowest foot sole world-Z for the current robot configuration."""
    from hhtools.robot.foot_geometry import _cached_geom_vertices

    scene = robot.urdf.scene
    Tw = _root_transform(root7)
    zs: list[float] = []

    for link, parts in foot_parts:
        for node, geom_name in parts:
            v = _cached_geom_vertices(robot, geom_name)
            if v is None:
                continue
            mat = scene.graph.get(node)[0]
            ones = np.ones((v.shape[0], 1), dtype=np.float64)
            w = (Tw @ mat @ np.c_[v, ones].T).T[:, :3]
            zs.append(float(w[:, 2].min()))
        if not parts:
            try:
                Tl, _ = scene.graph.get(link)
            except Exception:
                try:
                    Tl = scene.graph.get(frame_to=link)[0]
                except Exception:
                    continue
            zs.append(float((Tw @ Tl)[2, 3]))

    return min(zs) if zs else None


_frame_min_foot_world_z = frame_min_foot_world_z


def robust_floor_z_from_samples(
    sole_zs: Sequence[float],
    *,
    lower_percentile: float = _PENETRATION_FLOOR_PERCENTILE,
    max_outlier_depth: float = _MAX_OUTLIER_DEPTH_M,
    max_outlier_frac: float = _MAX_OUTLIER_FRAC,
    floor_tol_m: float = _FLOOR_TOL_M,
    floor_support_band_m: float = _FLOOR_SUPPORT_BAND_M,
    min_floor_support_frac: float = _MIN_FLOOR_SUPPORT_FRAC,
    eps: float = 1e-4,
) -> float | None:
    """Translation-equivariant contact-floor estimator from per-frame sole heights.

    Computes the exact minimum ``m`` and lower quantile ``q = percentile(zs,
    lower_percentile)``.  The lower tail ``zs < q - tol`` (with
    ``tol = max(eps, floor_tol_m)``) is treated as transient penetration only
    when **all three** independent criteria hold:

    1. **Shallow drop**: ``q - m <= max_outlier_depth`` (deep anomalies are kept).
    2. **Sparse tail**: ``mean(zs < q - tol) <= max_outlier_frac`` (strictly
       below ``lower_percentile / 100``, rejecting smooth ramps and sustained
       lower-step contacts).
    3. **Stance plateau support**: at least ``min_floor_support_frac`` of
       samples sit inside ``[q - tol, q + floor_support_band_m]`` (rejecting
       mostly-airborne flips/jumps whose transition frames happen to sit within
       ``max_outlier_depth`` of a brief landing).

    Smooth ramps spanning at most ``tol / (lower_percentile/100 - max_outlier_frac)``
    (``<= 7.5 cm`` at the defaults) can satisfy all three bounds and return
    ``q`` with a bounded ``<= 7.5 mm`` residual.  Otherwise returns the exact
    minimum ``m``.
    """
    arr = np.asarray(sole_zs, dtype=np.float64).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None
    m = float(arr.min())
    q = float(np.percentile(arr, float(lower_percentile)))
    tol = max(float(eps), float(floor_tol_m))
    if (q - m) <= tol:
        return m
    outlier_frac = float(np.mean(arr < q - tol))
    support_frac = float(
        np.mean((arr >= q - tol) & (arr <= q + float(floor_support_band_m)))
    )
    if (
        (q - m) <= float(max_outlier_depth) + 1e-6
        and outlier_frac <= float(max_outlier_frac) + 1e-9
        and support_frac >= float(min_floor_support_frac) - 1e-9
    ):
        return q
    return m


def _collect_clip_foot_world_zs(
    robot: URDFRobotModel,
    joint_q: NDArray,
    *,
    root_coord_count: int = 7,
    upright_only: bool = False,
    upright_root_above_sole_m: float = _UPRIGHT_ROOT_ABOVE_SOLE_M,
) -> tuple[list[float], list[float]]:
    """Collect ``(all_zs, upright_zs)`` lowest foot-sole world Z per frame."""
    q = np.asarray(joint_q, dtype=np.float64)
    if q.ndim != 2 or q.shape[0] == 0 or q.shape[1] < root_coord_count:
        return [], []

    foot_parts = _foot_link_parts(robot)
    if not foot_parts:
        _log.warning(
            "clip floor snap: robot %r has no foot meshes/links; skip measure",
            getattr(getattr(robot, "preset", None), "name", "?"),
        )
        return [], []

    from hhtools.robot.foot_geometry import model_pose_lock

    dof_names = robot.dof_names()
    n_dof = min(len(dof_names), q.shape[1] - root_coord_count)
    all_zs: list[float] = []
    upright_zs: list[float] = []
    with model_pose_lock(robot):
        saved = snapshot_configuration(robot)
        zero_cfg = robot.zero_configuration()
        try:
            # Robots rooted at foot level measure uprightness from the hips instead
            # of the root origin; ``None`` keeps the root origin (pelvis-rooted).
            pelvis_offset = (
                pelvis_offset_in_link_frame(robot)
                if upright_only and root_coord_count >= 7
                else None
            )
            for f in range(q.shape[0]):
                if n_dof > 0:
                    cfg = {
                        dof_names[i]: float(q[f, root_coord_count + i])
                        for i in range(n_dof)
                    }
                    robot.apply_configuration(cfg)
                else:
                    robot.apply_configuration(zero_cfg)
                z = frame_min_foot_world_z(
                    robot, q[f, :root_coord_count], foot_parts=foot_parts,
                )
                if z is None or not np.isfinite(z):
                    continue
                zf = float(z)
                all_zs.append(zf)
                if upright_only:
                    upright_ref_z = float(q[f, 2])
                    if pelvis_offset is not None:
                        upright_ref_z += float(
                            (quat_xyzw_to_rotmat(q[f, 3:7]) @ pelvis_offset)[2]
                        )
                    if upright_ref_z - zf >= float(upright_root_above_sole_m):
                        upright_zs.append(zf)
        finally:
            robot.apply_configuration(saved)

    return all_zs, upright_zs


def measure_clip_min_foot_world_z(
    robot: "URDFRobotModel",
    joint_q: NDArray,
    *,
    root_coord_count: int = 7,
    upright_only: bool = False,
    upright_root_above_sole_m: float = _UPRIGHT_ROOT_ABOVE_SOLE_M,
) -> float | None:
    """Minimum foot-sole world Z over frames of ``joint_q``.

    When ``upright_only`` is true, only frames whose root sits at least
    ``upright_root_above_sole_m`` above the sole are considered.  If no such
    frame exists, falls back to the full-clip minimum.  On robots whose root
    link sits at foot level, "root" here means the hips (see
    :func:`~hhtools.robot.foot_geometry.pelvis_offset_in_link_frame`).
    """
    all_zs, upright_zs = _collect_clip_foot_world_zs(
        robot,
        joint_q,
        root_coord_count=root_coord_count,
        upright_only=upright_only,
        upright_root_above_sole_m=upright_root_above_sole_m,
    )
    if upright_only and upright_zs:
        return float(min(upright_zs))
    if all_zs:
        return float(min(all_zs))
    return None


def snap_joint_q_clip_floor_with_status(
    robot: URDFRobotModel,
    joint_q: NDArray,
    *,
    root_coord_count: int = 7,
    ground_z: float = 0.0,
    z_index: int = 2,
    robust: bool = False,
) -> tuple[NDArray, float, bool]:
    """Like :func:`snap_joint_q_clip_floor`, also reporting whether a sole height was measured.

    Returns ``(joint_q_out, delta_z, measured)`` where ``measured`` is ``True``
    only when at least one finite foot-sole world Z was successfully measured
    (even when ``abs(delta_z) < 1e-4`` because the soles already rest on
    ``ground_z``).
    """
    q = np.asarray(joint_q)
    if q.ndim != 2 or q.shape[0] == 0 or q.shape[1] <= z_index:
        return q, 0.0, False

    all_zs, upright_zs = _collect_clip_foot_world_zs(
        robot, q, root_coord_count=root_coord_count, upright_only=True,
    )
    ref_samples = upright_zs if upright_zs else all_zs
    if not ref_samples:
        return q, 0.0, False
    ref_z = (
        robust_floor_z_from_samples(ref_samples)
        if robust
        else float(min(ref_samples))
    )
    if ref_z is None or not np.isfinite(ref_z):
        return q, 0.0, False

    delta = float(ref_z) - float(ground_z)
    if abs(delta) < 1e-4:
        return q, 0.0, True

    out = q.astype(np.float32, copy=True)
    out[:, z_index] = out[:, z_index] - np.float32(delta)
    _log.info(
        "clip floor snap: Δz=%+.4fm so upright reference foot sole (was %.4fm) "
        "sits on z=%.4fm",
        delta,
        ref_z,
        ground_z,
    )
    return out, delta, True


def snap_joint_q_clip_floor(
    robot: URDFRobotModel,
    joint_q: NDArray,
    *,
    root_coord_count: int = 7,
    ground_z: float = 0.0,
    z_index: int = 2,
    robust: bool = False,
) -> tuple[NDArray, float]:
    """Translate root Z so the reference foot sole sits on ``ground_z``.

    Prefers **upright** frames (root clearly above the feet) and falls back to
    all frames on fully prone clips.  By default (``robust=False``), snaps on
    the exact minimum sole Z so H2R pipelines preserve historical zero-dip
    semantics; callers that opt into ``robust=True`` use
    :func:`robust_floor_z_from_samples` to suppress sparse, shallow penetration
    outliers without masking deep anomalies or jump landings.

    Returns ``(joint_q_out, delta_z)`` where ``delta_z`` was subtracted from the
    root height column (``out[:, z_index] = in[:, z_index] - delta_z``).
    """
    out, delta, _measured = snap_joint_q_clip_floor_with_status(
        robot,
        joint_q,
        root_coord_count=root_coord_count,
        ground_z=ground_z,
        z_index=z_index,
        robust=robust,
    )
    return out, delta
