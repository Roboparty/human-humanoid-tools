# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
# Adapted in part from Extreme Motion Retargeting (EMR, Apache-2.0).
"""Two-stage whole-body HOI + dexterous hand retargeting (EMR Phase 4 / Arch B).

Coordinates dexterous hand planning, whole-body tracking, and fixed-palm finger refit:

* **Stage 1 (:class:`HandStage`)**: discovers robot hands via :func:`discover_robot_hands`,
  extracts 21-keypoint human hand motion (+ optional :class:`HandContactAnchors`), solves
  floating hands in the scaled solver frame (KP interaction-mesh or HM contact-anchored,
  with optional bimanual alternating clearance, SDF surface polish, and bidirectional
  convex-hull projection), and outputs a :class:`HandPlan` containing planned fingers,
  object-relative and free palm targets, contact/distance blend weights, and wrist-mounted
  hand collision spheres.
* **Stage 2 (Body tasks & constraints)**: :func:`make_two_stage_body_terms` builds
  ``frax.ik`` tasks (:class:`PlannedPalmTask`, :class:`RelativePalmTask`,
  :class:`ForearmDirectionTask`) and :class:`HandSpheresBodyConstraint` so the finger-free
  body solver tracks the planned palms while keeping wrist-mounted hand spheres clear of
  the torso and legs.
* **Stage 3 (Refit + Merge)**: :meth:`HandStage.refit_and_merge` measures achieved-vs-planned
  palm misses in the pre-snap frame, re-solves fingers with fixed achieved palms where
  ``blend >= 0.999`` and ``(pos_miss > refit_mm | ang_miss > refit_deg)`` (Gaussian-smoothed
  delta via :func:`refit_fingers`), and merges actuated + mimic/polynomial-coupled follower
  joints into ``joint_q`` via :func:`merge_hand_joints_into_q`.
* **Scene-free whole-body integration**: :func:`solve_and_merge_hands_for_body_motion`
  solves fingers directly at achieved body wrist poses for :class:`FraxPipeline`.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from hhtools.retarget.dexterous.bimanual import (
    hand_gap_mm,
    other_hand_capsules,
    solve_bimanual_alternating,
)
from hhtools.retarget.dexterous.contact_solver import (
    ContactAnchoredRetargeter,
    ContactSolverSettings,
    map_anchors_to_pads,
)
from hhtools.retarget.dexterous.human_hand import (
    HandContactAnchors,
    HumanHandData,
    Side,
    extract_human_hand_keypoints,
)
from hhtools.retarget.dexterous.interaction_mesh import (
    InteractionMeshRetargeter,
    InteractionMeshSettings,
    ObjectConvexParts,
    palm_alignment,
    palm_frame,
    unwrap_rotvec,
)
from hhtools.retarget.dexterous.model import (
    DexterousHandModel,
    DexterousHandSpec,
    discover_robot_hands,
)
from hhtools.retarget.dexterous.parts_collision import (
    PartsProjectionSettings,
    project_parts_trajectory,
)
from hhtools.retarget.dexterous.surface_polish import (
    SurfacePolishSettings,
    polish_hand_trajectory,
)

_log = logging.getLogger(__name__)

FULL_TARGET = 0.999
SIDES: tuple[Side, Side] = ("right", "left")


@dataclass(frozen=True)
class TwoStageHOIConfig:
    """Settings for Stage 1 hand planning, Stage 2 body tracking, and Stage 3 refit."""

    mode: Literal["auto", "kp", "hm", "two_stage"] = "auto"
    contact_enter_m: float = 0.035
    contact_leave_m: float = 0.055
    contact_min_frames: int = 2
    contact_ramp: int = 8
    #: Rest/contact blend profile: ``"linear"`` (default) or half-cosine ``"smooth"``.
    rest_ramp_mode: Literal["smooth", "linear"] = "linear"
    #: Running median window (frames) applied to Stage 3 refit deltas (1 disables, 3 kills spikes).
    projection_median: int = 1
    #: Soft joint-limit easing margin (degrees) on non-zero Stage 3 refit deltas (0 disables).
    smooth_w_limit_deg: float = 0.0
    near_m: float = 0.05
    far_m: float = 0.25
    free_sigma_frames: float = 4.0
    idle_bypass: bool = True
    enable_bimanual: bool = True
    bimanual_margin_mm: float = 4.0
    bimanual_max_rounds: int = 2
    enable_surface_polish: bool = True
    enable_parts_projection: bool = True
    enable_refit: bool = True
    refit_mm: float = 6.0
    refit_deg: float = 5.0
    refit_sigma_frames: float = 2.0
    palm_pos_weight: float = 12.0
    palm_rot_weight: float = 4.0
    rel_palm_pos_weight: float = 10.0
    rel_palm_rot_weight: float = 3.0
    forearm_weight: float = 1.5
    hand_body_margin_m: float = 0.005
    hand_sphere_max: int = 16
    hand_body_max_rows: int = 16
    kp_settings: InteractionMeshSettings = field(default_factory=InteractionMeshSettings)
    hm_settings: ContactSolverSettings = field(default_factory=ContactSolverSettings)
    polish_settings: SurfacePolishSettings = field(default_factory=SurfacePolishSettings)
    parts_settings: PartsProjectionSettings = field(default_factory=PartsProjectionSettings)


@dataclass
class HandPlan:
    """Stage 1 hand planning output consumed by Stage 2 body IK and Stage 3 refit."""

    sides: tuple[Side, ...]
    resolved_mode: str
    hand_specs: dict[Side, DexterousHandSpec]
    hand_models: dict[Side, DexterousHandModel]
    retargeters: dict[Side, InteractionMeshRetargeter]
    human_hands: dict[Side, HumanHandData]
    fingers: dict[Side, NDArray[np.float64]]  # side -> (T, n_act)
    palm_poses: dict[Side, NDArray[np.float64]]  # side -> (T, 4, 4) planned palm in solver frame
    palm_in_obj: dict[Side, NDArray[np.float64]]  # side -> (T, 4, 4)
    object_idx: dict[Side, NDArray[np.int64]]  # side -> (T,)
    palm_free: dict[Side, NDArray[np.float64]]  # side -> (T, 4, 4)
    palm_target: dict[Side, NDArray[np.float64]]  # side -> (T, 4, 4) blended Stage 2 target
    blend: dict[Side, NDArray[np.float64]]  # side -> (T,) in [0, 1]
    contact: dict[Side, NDArray[np.float64]]  # side -> (T,) in [0, 1]
    hand_spheres_palm: dict[Side, NDArray[np.float64]]  # side -> (T, S, 4) in spec.palm_link frame
    object_parts_by_obj: list[ObjectConvexParts] = field(default_factory=list)
    object_meshes_by_obj: list[Any] = field(default_factory=list)
    object_sdfs_by_obj: list[Any] = field(default_factory=list)
    solve_s: float = 0.0
    diagnostics: dict[str, Any] = field(default_factory=dict)

    @property
    def hand_spheres_wrist(self) -> dict[Side, NDArray[np.float64]]:
        """Backward-compatible alias for :attr:`hand_spheres_palm`."""
        return self.hand_spheres_palm


# --------------------------------------------------------------------------- pure-NumPy utilities
def contact_blend(
    mask: NDArray[np.bool_],
    ramp: int,
    *,
    mode: Literal["linear", "smooth"] = "linear",
) -> NDArray[np.float64]:
    """Smooth ``[0, 1]`` ramp rising over ``ramp`` frames into/out of ``mask``.

    ``mode="linear"`` uses a triangular ramp; ``mode="smooth"`` (EMR v0.1.9.2)
    uses a C^1 half-cosine ramp ``0.5 * (1 - cos(pi * u))`` and bridges short
    speed-flicker gaps narrower than ``ramp`` frames.
    """
    m = np.asarray(mask, dtype=bool).reshape(-1)
    T = len(m)
    if T == 0:
        return np.zeros(0, dtype=np.float64)
    if not m.any():
        return np.zeros(T, dtype=np.float64)
    if ramp <= 0:
        return m.astype(np.float64)
    if mode == "smooth":
        # Merge brief flicker gaps narrower than ramp frames before half-cosine blending.
        idx0 = np.flatnonzero(m)
        if len(idx0) > 1:
            m = m.copy()
            gaps = np.diff(idx0) - 1
            for k in np.flatnonzero((gaps > 0) & (gaps < int(ramp))):
                m[idx0[k] + 1 : idx0[k + 1]] = True
    idx = np.flatnonzero(m)
    t_arr = np.arange(T)
    pos = np.searchsorted(idx, t_arr)
    left_d = np.where(pos > 0, t_arr - idx[np.maximum(pos - 1, 0)], T + int(ramp))
    right_d = np.where(pos < len(idx), idx[np.minimum(pos, len(idx) - 1)] - t_arr, T + int(ramp))
    dist = np.minimum(left_d, right_d)
    u = np.clip(1.0 - dist / float(ramp), 0.0, 1.0)
    if mode == "smooth":
        return 0.5 * (1.0 - np.cos(np.pi * u))
    return u


def distance_blend(dist_m: NDArray[np.float64], near_m: float, far_m: float) -> NDArray[np.float64]:
    """Smooth ``[0, 1]`` proximity blend: 1 at ``<= near_m``, 0 at ``>= far_m``."""
    d = np.asarray(dist_m, dtype=np.float64)
    span = max(float(far_m) - float(near_m), 1e-6)
    t = np.clip((float(far_m) - d) / span, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def smooth_poses(poses: NDArray[np.float64], sigma: float) -> NDArray[np.float64]:
    """Gaussian-smooth ``(T, 4, 4)`` rigid poses over time (positions + unwrapped rotvec)."""
    arr = np.asarray(poses, dtype=np.float64)
    T = len(arr)
    if T < 3 or sigma <= 0.0:
        return arr.copy()
    pos = gaussian_filter1d(arr[:, :3, 3], float(sigma), axis=0, mode="nearest")
    rv = unwrap_rotvec(Rotation.from_matrix(arr[:, :3, :3]).as_rotvec())
    rv_s = gaussian_filter1d(rv, float(sigma), axis=0, mode="nearest")
    out = np.broadcast_to(np.eye(4, dtype=np.float64), (T, 4, 4)).copy()
    out[:, :3, :3] = Rotation.from_rotvec(rv_s).as_matrix()
    out[:, :3, 3] = pos
    return out


def blend_poses(
    pose_a: NDArray[np.float64],
    pose_b: NDArray[np.float64],
    weight_b: NDArray[np.float64],
) -> NDArray[np.float64]:
    """SLERP + LERP blend between ``pose_a`` (weight 0) and ``pose_b`` (weight 1)."""
    A = np.asarray(pose_a, dtype=np.float64)
    B = np.asarray(pose_b, dtype=np.float64)
    w = np.clip(np.asarray(weight_b, dtype=np.float64), 0.0, 1.0)
    T = len(A)
    out = np.broadcast_to(np.eye(4, dtype=np.float64), (T, 4, 4)).copy()
    out[:, :3, 3] = (1.0 - w[:, None]) * A[:, :3, 3] + w[:, None] * B[:, :3, 3]
    dR = np.einsum("tji,tjk->tik", A[:, :3, :3], B[:, :3, :3])
    dvec = Rotation.from_matrix(dR).as_rotvec()
    out[:, :3, :3] = A[:, :3, :3] @ Rotation.from_rotvec(w[:, None] * dvec).as_matrix()
    return out


def pose_errors(
    poses_a: NDArray[np.float64], poses_b: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Position (mm) and geodesic rotation (deg) errors between ``(..., 4, 4)`` poses."""
    A = np.asarray(poses_a, dtype=np.float64)
    B = np.asarray(poses_b, dtype=np.float64)
    pos_mm = 1000.0 * np.linalg.norm(A[..., :3, 3] - B[..., :3, 3], axis=-1)
    rr = np.einsum("...ji,...jk->...ik", A[..., :3, :3], B[..., :3, :3])
    tr = np.trace(rr, axis1=-2, axis2=-1)
    ang_deg = np.degrees(np.arccos(np.clip(0.5 * (tr - 1.0), -1.0, 1.0)))
    return pos_mm, ang_deg


def refit_fingers(
    plan_fingers: NDArray[np.float64],
    refit_out: NDArray[np.float64],
    mask: NDArray[np.bool_],
    sigma: float,
    *,
    median_window: int = 1,
    joint_lower: NDArray[np.float64] | None = None,
    joint_upper: NDArray[np.float64] | None = None,
    limit_soft_deg: float = 0.0,
) -> NDArray[np.float64]:
    """Add filtered refit delta on ``mask`` frames to ``plan_fingers``.

    When ``median_window >= 3`` (EMR v0.1.9.2 ``projection_median``), applies a
    temporal running median filter to the refit delta before Gaussian smoothing
    to remove single-frame projection spikes.  When ``joint_lower`` /
    ``joint_upper`` and ``limit_soft_deg > 0`` are supplied, eases smoothed
    values softly inside the final limit margin instead of hard clipping.
    """
    delta = np.where(
        np.asarray(mask, dtype=bool)[:, None],
        np.asarray(refit_out, dtype=np.float64) - np.asarray(plan_fingers, dtype=np.float64),
        0.0,
    )
    mw = int(median_window)
    if mw >= 3 and len(delta) >= mw:
        from scipy.ndimage import median_filter

        delta = median_filter(delta, size=(mw | 1, 1), mode="nearest")
    if sigma > 0.0 and len(delta) >= 3:
        delta = gaussian_filter1d(delta, float(sigma), axis=0, mode="constant")
    plan_arr = np.asarray(plan_fingers, dtype=np.float64)
    out = plan_arr + delta
    if joint_lower is not None and joint_upper is not None:
        lo = np.asarray(joint_lower, dtype=np.float64)
        hi = np.asarray(joint_upper, dtype=np.float64)
        if float(limit_soft_deg) > 0.0:
            span = np.maximum(hi - lo, 0.0)
            margin = np.minimum(np.radians(float(limit_soft_deg)), 0.25 * span)
            plan_c = np.clip(plan_arr, lo, hi)
            # Compress ONLY the excess driven toward a limit by a non-zero refit delta.
            # When delta == 0 (including episode boundaries), out == plan_c with zero shift.
            start_hi = np.maximum(plan_c, hi - margin)
            room_hi = np.maximum(hi - start_hi, 0.0)
            safe_r_hi = np.where(room_hi > 1e-9, room_hi, 1.0)
            excess_hi = (plan_c + delta) - start_hi
            out = np.where(
                (delta > 0.0) & (excess_hi > 0.0) & (room_hi > 1e-9),
                start_hi + safe_r_hi * np.tanh(excess_hi / safe_r_hi),
                out,
            )
            start_lo = np.minimum(plan_c, lo + margin)
            room_lo = np.maximum(start_lo - lo, 0.0)
            safe_r_lo = np.where(room_lo > 1e-9, room_lo, 1.0)
            excess_lo = start_lo - (plan_c + delta)
            out = np.where(
                (delta < 0.0) & (excess_lo > 0.0) & (room_lo > 1e-9),
                start_lo - safe_r_lo * np.tanh(excess_lo / safe_r_lo),
                out,
            )
        out = np.clip(out, lo, hi)
    return out


def merge_hand_joints_into_q(
    joint_q: NDArray,
    dof_names: Sequence[str],
    hand_specs: Mapping[Side, DexterousHandSpec],
    fingers_by_side: Mapping[Side, NDArray[np.float64]],
    *,
    root_coord_count: int = 7,
) -> NDArray[np.float32]:
    """Merge actuated + coupled/mimic finger angles into unified ``joint_q`` in ``dof_names`` order.

    Evaluates :meth:`DexterousHandSpec.expand_moving_angles` so every URDF ``<mimic>``
    and polynomial-coupled follower joint in ``dof_names`` matches its driver exactly.
    """
    out = np.array(joint_q, dtype=np.float64, copy=True)
    col = {str(name): idx for idx, name in enumerate(dof_names)}
    T = out.shape[0]
    for side, theta_act in fingers_by_side.items():
        spec = hand_specs.get(side)
        if spec is None:
            continue
        th = np.asarray(theta_act, dtype=np.float64)
        if th.shape[0] != T or th.shape[1] != spec.n_actuated:
            raise ValueError(
                f"hand {side!r} fingers shape {th.shape} incompatible with ({T}, {spec.n_actuated})"
            )
        th_clamped = np.clip(th, spec.joint_lower[None, :], spec.joint_upper[None, :])
        expanded = spec.expand_moving_angles(th_clamped)
        mov_bounds: dict[str, tuple[float, float]] = {}
        if spec.moving_lower is not None and spec.moving_upper is not None:
            mov_bounds = {
                name: (float(lo), float(hi))
                for name, lo, hi in zip(
                    spec.moving_joints, spec.moving_lower, spec.moving_upper, strict=False
                )
            }
        for jname, vals in expanded.items():
            c = col.get(jname)
            if c is None:
                continue
            v = np.asarray(vals, dtype=np.float64)
            if jname in mov_bounds:
                lo_m, hi_m = mov_bounds[jname]
                if (np.isfinite(lo_m) and np.any(v < lo_m - 1e-4)) or (
                    np.isfinite(hi_m) and np.any(v > hi_m + 1e-4)
                ):
                    raise ValueError(
                        f"expanded hand joint {jname!r} exceeds URDF limits "
                        f"[{lo_m:.6f}, {hi_m:.6f}]: "
                        f"got [{float(v.min()):.6f}, {float(v.max()):.6f}]"
                    )
                if np.isfinite(lo_m):
                    v = np.maximum(v, lo_m)
                if np.isfinite(hi_m):
                    v = np.minimum(v, hi_m)
            out[:, int(root_coord_count) + c] = v
    return out.astype(np.float32)


def _palm_frame_in_frax_model(
    model: Any,
    spec: DexterousHandSpec,
) -> tuple[int, NDArray[np.float64]]:
    """Return ``(frax_joint_idx, T_joint_to_palm)`` for ``spec`` inside ``FraxRobotModel``."""
    if spec.palm_link in model.link_frames:
        j_idx, T_jp = model.link_frames[spec.palm_link]
        return int(j_idx), np.asarray(T_jp, dtype=np.float64)
    if spec.mount_parent_link and spec.mount_parent_link in model.link_frames:
        j_idx, T_jw = model.link_frames[spec.mount_parent_link]
        return int(j_idx), np.asarray(T_jw, dtype=np.float64) @ np.asarray(
            spec.mount_transform, dtype=np.float64
        )
    raise KeyError(
        f"cannot map hand {spec.name!r} palm {spec.palm_link!r} into FraxRobotModel link_frames"
    )


def _achieved_palms_from_frax_q(
    model: Any,
    q_frax: NDArray[np.float64],
    hand_specs: Mapping[Side, DexterousHandSpec],
    sides: Sequence[Side],
) -> dict[Side, NDArray[np.float64]]:
    """Evaluate world palm poses ``(T, 4, 4)`` for each side from ``q_frax (T, nq)``."""
    from hhtools.retarget.frax_backend._jax_env import configure_jax

    configure_jax()
    import jax
    import jax.numpy as jnp

    tfs_all = np.asarray(
        jax.vmap(model.robot.joint_to_world_transforms)(jnp.asarray(q_frax, dtype=jnp.float64)),
        dtype=np.float64,
    )
    out: dict[Side, NDArray[np.float64]] = {}
    for side in sides:
        spec = hand_specs[side]
        j_idx, T_off = _palm_frame_in_frax_model(model, spec)
        out[side] = np.einsum("tij,jk->tik", tfs_all[:, j_idx], T_off)
    return out


# --------------------------------------------------------------------------- Stage 2 FRAX tasks
def make_two_stage_body_terms(
    model: Any,
    plan: HandPlan,
    *,
    fps: float,
    config: TwoStageHOIConfig,
    ik_map: Mapping[str, Any] | None = None,
    barrier_gain: float | None = None,
) -> tuple[list[Any], list[Any], list[str], dict[str, Any]]:
    """Build Stage 2 ``frax.ik`` tasks, constraints, and per-frame target arrays for ``plan``.

    Returns ``(extra_tasks, extra_constraints, term_names, extra_frames)``.
    """
    from hhtools.retarget.frax_backend._jax_env import configure_jax

    configure_jax()
    import jax
    import jax.numpy as jnp
    from frax.ik.constraints import DEFAULT_PENALTY, InequalityConstraint
    from frax.ik.tasks import Task
    from frax.utils.rotation_utils import orientation_error_quat
    from frax.utils.spatial_utils import offset_transforms_and_jacobians, point_jacobians

    robot = model.robot
    gain = float(fps)
    sides = plan.sides
    if not sides:
        return [], [], [], {}

    T = next(iter(plan.palm_target.values())).shape[0]
    wrist_joints: list[int] = []
    palm_offsets: list[NDArray[np.float64]] = []
    for side in sides:
        j_idx, T_off = _palm_frame_in_frax_model(model, plan.hand_specs[side])
        wrist_joints.append(j_idx)
        palm_offsets.append(T_off)
    w_joints_arr = np.asarray(wrist_joints, dtype=np.int64)
    offsets_arr = np.stack(palm_offsets, axis=0)  # (H, 4, 4)

    @jax.tree_util.register_static
    class PlannedPalmTask(Task):
        """Tracks planned world palm poses weighted per frame by ``ref['palm_w']``."""

        def __init__(self, rb, joints, offsets, g, w_pos, w_rot):
            self.robot = rb
            self.joints = np.asarray(joints, dtype=np.int64)
            self.offsets = np.asarray(offsets, dtype=np.float64)
            self.gain = float(g)
            self.w_pos = float(w_pos)
            self.w_rot = float(w_rot)
            self.num_rows = 6 * len(self.joints)

        def linearize(self, q, ref):
            tfs = self.robot.joint_to_world_transforms(q)
            jv, jw = self.robot._joint_jacobians(tfs)
            P, Pv, Pw = offset_transforms_and_jacobians(
                tfs[self.joints], jv[self.joints], jw[self.joints], jnp.asarray(self.offsets)
            )
            ep = ref["palm_pos"] - P[:, :3, 3]  # (H, 3)
            er = jax.vmap(orientation_error_quat)(ref["palm_rmat"], P[:, :3, :3])  # (H, 3)
            # orientation_error_quat(target, current) gives rotation error from current -> target.
            Jp = Pv.reshape(-1, self.robot.nv)
            Jr = Pw.reshape(-1, self.robot.nv)
            vp = (self.gain * ep).reshape(-1)
            vr = (self.gain * er).reshape(-1)
            wp = jnp.repeat(self.w_pos * ref["palm_w"], 3)
            wr = jnp.repeat(self.w_rot * ref["palm_w"], 3)
            return (
                jnp.concatenate([Jp, Jr], axis=0),
                jnp.concatenate([vp, vr], axis=0),
                jnp.concatenate([wp, wr], axis=0),
            )

    extra_tasks: list[Any] = [
        PlannedPalmTask(
            robot,
            w_joints_arr,
            offsets_arr,
            gain,
            config.palm_pos_weight,
            config.palm_rot_weight,
        )
    ]
    term_names = ["planned_palm"]
    extra_frames: dict[str, Any] = {
        "palm_pos": np.stack([plan.palm_target[s][:, :3, 3] for s in sides], axis=1),
        "palm_rmat": np.stack([plan.palm_target[s][:, :3, :3] for s in sides], axis=1),
        "palm_w": np.stack([plan.blend[s] for s in sides], axis=1),
    }

    # Optional RelativePalmTask on two-hand holds (right = 0, left = 1).
    if "right" in sides and "left" in sides:
        ri = sides.index("right")
        li = sides.index("left")
        pair_joints = np.asarray([wrist_joints[ri], wrist_joints[li]], dtype=np.int64)
        pair_offsets = np.stack([palm_offsets[ri], palm_offsets[li]], axis=0)

        @jax.tree_util.register_static
        class RelativePalmTask(Task):
            """Locks left palm relative to right palm on two-hand grasps."""

            def __init__(self, rb, joints2, offsets2, g, w_pos, w_rot):
                self.robot = rb
                self.joints = np.asarray(joints2, dtype=np.int64)
                self.offsets = np.asarray(offsets2, dtype=np.float64)
                self.gain = float(g)
                self.w_vec = np.r_[np.full(3, float(w_pos)), np.full(3, float(w_rot))]
                self.num_rows = 6

            def linearize(self, q, ref):
                tfs = self.robot.joint_to_world_transforms(q)
                jv, jw = self.robot._joint_jacobians(tfs)
                P, Pv, Pw = offset_transforms_and_jacobians(
                    tfs[self.joints], jv[self.joints], jw[self.joints], jnp.asarray(self.offsets)
                )
                Pc, Po = P[0], P[1]
                Jcv, Jov = Pv[0], Pv[1]
                Jcw, Jow = Pw[0], Pw[1]
                r_vec = Pc[:3, :3] @ ref["rel_palm_pos"]
                ep = (Pc[:3, 3] + r_vec) - Po[:3, 3]
                Rt = Pc[:3, :3] @ ref["rel_palm_rmat"]
                er = orientation_error_quat(Rt, Po[:3, :3])
                Jp = Jov - (Jcv + jnp.cross(Jcw, r_vec[:, None], axisa=0, axisb=0, axisc=0))
                Jr = Jow - Jcw
                return (
                    jnp.concatenate([Jp, Jr], axis=0),
                    self.gain * jnp.concatenate([ep, er], axis=0),
                    jnp.asarray(self.w_vec) * ref["rel_palm_w"],
                )

        Pr = plan.palm_target["right"]
        Pl = plan.palm_target["left"]
        T_rel = np.linalg.inv(Pr) @ Pl
        rel_w = np.minimum(plan.blend["right"], plan.blend["left"])
        extra_tasks.append(
            RelativePalmTask(
                robot,
                pair_joints,
                pair_offsets,
                gain,
                config.rel_palm_pos_weight,
                config.rel_palm_rot_weight,
            )
        )
        term_names.append("relative_palm")
        extra_frames["rel_palm_pos"] = T_rel[:, :3, 3]
        extra_frames["rel_palm_rmat"] = T_rel[:, :3, :3]
        extra_frames["rel_palm_w"] = rel_w

    # Optional ForearmDirectionTask when elbow links & human forearm_dir are available.
    if config.forearm_weight > 0.0 and ik_map:
        fore_joints: list[int] = []
        fore_axes: list[NDArray[np.float64]] = []
        fore_dirs: list[NDArray[np.float64]] = []
        fore_ws: list[NDArray[np.float64]] = []
        q_def = jnp.asarray(robot.default_configuration, dtype=jnp.float64)
        tfs0 = np.asarray(robot.joint_to_world_transforms(q_def), dtype=np.float64)
        for side in sides:
            hdata = plan.human_hands.get(side)
            if hdata is None or hdata.forearm_dir is None:
                continue
            elb_val = ik_map.get(f"{side}_elbow")
            elb_lk = elb_val if isinstance(elb_val, str) else ""
            if not elb_lk or elb_lk not in model.link_frames:
                continue
            j_elb, _ = model.link_frames[elb_lk]
            j_w, T_w = _palm_frame_in_frax_model(model, plan.hand_specs[side])
            p_e = tfs0[j_elb, :3, 3]
            p_w = tfs0[j_w, :3, :3] @ T_w[:3, 3] + tfs0[j_w, :3, 3]
            v_w = p_w - p_e
            vn = float(np.linalg.norm(v_w))
            if vn < 0.02:
                continue
            loc_ax = tfs0[j_elb, :3, :3].T @ (v_w / vn)
            fore_joints.append(int(j_elb))
            fore_axes.append(loc_ax)
            fore_dirs.append(hdata.forearm_dir)
            fore_ws.append(plan.blend[side])
        if fore_joints:
            fj_arr = np.asarray(fore_joints, dtype=np.int64)
            fa_arr = np.stack(fore_axes, axis=0)

            @jax.tree_util.register_static
            class ForearmDirectionTask(Task):
                """Aligns elbow-to-wrist forearm axis with human forearm direction."""

                def __init__(self, rb, elbows, axes, g, w):
                    self.robot = rb
                    self.elbows = np.asarray(elbows, dtype=np.int64)
                    self.axes = np.asarray(axes, dtype=np.float64)
                    self.gain = float(g)
                    self.weight = float(w)
                    self.num_rows = 3 * len(self.elbows)

                def linearize(self, q, ref):
                    tfs = self.robot.joint_to_world_transforms(q)
                    _, jw = self.robot._joint_jacobians(tfs)
                    d_cur = jnp.einsum(
                        "nij,nj->ni", tfs[self.elbows, :3, :3], jnp.asarray(self.axes)
                    )
                    Jw = jw[self.elbows]
                    J = (-jnp.cross(d_cur[:, :, None], Jw, axisa=1, axisb=1, axisc=1)).reshape(
                        3 * len(self.elbows), -1
                    )
                    v_des = (self.gain * (ref["fore_dir"] - d_cur)).reshape(-1)
                    w_vec = jnp.repeat(self.weight * ref["fore_w"], 3)
                    return J, v_des, w_vec

            extra_tasks.append(
                ForearmDirectionTask(robot, fj_arr, fa_arr, gain, config.forearm_weight)
            )
            term_names.append("forearm_dir")
            extra_frames["fore_dir"] = np.stack(fore_dirs, axis=1)
            extra_frames["fore_w"] = np.stack(fore_ws, axis=1)

    # Optional HandSpheresBodyConstraint: wrist-mounted hand spheres vs non-arm body spheres.
    extra_constraints: list[Any] = []
    if model.has_collision and config.hand_body_max_rows > 0:
        flat_idx = np.asarray(robot.collision_slice_indices)
        k_pad = int(np.asarray(robot.padded_collision_positions).shape[1])
        owners = flat_idx // k_pad
        # Exclude wrist, palm, mount parent, and immediate arm-chain joints from body spheres.
        arm_j_excl: set[int] = set(wrist_joints)
        for side in sides:
            spec = plan.hand_specs[side]
            for lk in (spec.palm_link, spec.mount_parent_link):
                if isinstance(lk, str) and lk in model.link_frames:
                    arm_j_excl.add(int(model.link_frames[lk][0]))
        if ik_map:
            for side in sides:
                for slot in (f"{side}_wrist", f"{side}_elbow", f"{side}_shoulder"):
                    lk = ik_map.get(slot)
                    if isinstance(lk, str) and lk in model.link_frames:
                        arm_j_excl.add(int(model.link_frames[lk][0]))
        body_sph_idxs = np.asarray(
            [i for i in range(len(flat_idx)) if int(owners[i]) not in arm_j_excl],
            dtype=np.int64,
        )
        # Pad hand_spheres_palm across sides to uniform S and attach to spec.palm_link's FK frame.
        max_s = max(int(plan.hand_spheres_palm[s].shape[1]) for s in sides)
        if len(body_sph_idxs) > 0 and max_s > 0:
            hc_list, hr_list, hs_joints = [], [], []
            for side in sides:
                sph = plan.hand_spheres_palm[side]  # (T, S_i, 4) in spec.palm_link frame
                spec = plan.hand_specs[side]
                j_p, T_jp = _palm_frame_in_frax_model(model, spec)
                # Express palm-local spheres in j_p's joint frame so articulated wrists carry them!
                c_loc = np.einsum("ij,tsj->tsi", T_jp[:3, :3], sph[..., :3]) + T_jp[:3, 3]
                r_loc = sph[..., 3]
                if sph.shape[1] < max_s:
                    pad_n = max_s - sph.shape[1]
                    c_loc = np.concatenate(
                        [c_loc, np.repeat(c_loc[:, -1:, :], pad_n, axis=1)], axis=1
                    )
                    r_loc = np.concatenate([r_loc, np.zeros((T, pad_n), dtype=np.float64)], axis=1)
                hc_list.append(c_loc)
                hr_list.append(r_loc)
                hs_joints.append(int(j_p))
            hs_joints_arr = np.asarray(hs_joints, dtype=np.int64)
            body_frames = owners[body_sph_idxs]
            body_slots = flat_idx[body_sph_idxs] % k_pad
            body_local = np.asarray(robot.padded_collision_positions, dtype=np.float64)[
                body_frames, body_slots
            ]
            body_rad = np.asarray(robot.flat_collision_radii, dtype=np.float64)[body_sph_idxs]
            n_pairs_total = len(sides) * max_s * len(body_sph_idxs)
            n_rows = min(int(config.hand_body_max_rows), n_pairs_total)

            @jax.tree_util.register_static
            class HandSpheresBodyConstraint(InequalityConstraint):
                """Keeps wrist-mounted planned hand spheres outside non-arm body spheres."""

                def __init__(self, rb, h_joints, b_frames, b_loc, b_rad, max_r, g, mgn, pen):
                    self.robot = rb
                    self.h_joints = np.asarray(h_joints, dtype=np.int64)
                    self.b_frames = np.asarray(b_frames, dtype=np.int64)
                    self.b_loc = np.asarray(b_loc, dtype=np.float64)
                    self.b_rad = np.asarray(b_rad, dtype=np.float64)
                    self.num_rows = int(max_r)
                    self.gain = float(g)
                    self.margin = float(mgn)
                    self.penalty = float(pen)

                def rows(self, q, ref):
                    tfs = self.robot.joint_to_world_transforms(q)
                    jv, jw = self.robot._joint_jacobians(tfs)
                    hc = ref["hand_sph_c"]  # (H, S, 3)
                    hr = ref["hand_sph_r"]  # (H, S)
                    H_n, S_n = hc.shape[0], hc.shape[1]
                    Th = tfs[self.h_joints]  # (H, 4, 4)
                    hw = jnp.einsum("hij,hsj->hsi", Th[:, :3, :3], hc) + Th[:, None, :3, 3]
                    hw_flat = hw.reshape(H_n * S_n, 3)
                    hr_flat = hr.reshape(H_n * S_n)
                    hf_flat = jnp.repeat(jnp.asarray(self.h_joints), S_n)

                    b_fr_arr = jnp.asarray(self.b_frames, dtype=jnp.int32)
                    Tb = tfs[b_fr_arr]
                    bw = (
                        jnp.einsum("bij,bj->bi", Tb[:, :3, :3], jnp.asarray(self.b_loc))
                        + Tb[:, :3, 3]
                    )
                    br = jnp.asarray(self.b_rad)
                    B_n = bw.shape[0]

                    diff = hw_flat[:, None, :] - bw[None, :, :]  # (HS, B, 3)
                    dist = jnp.sqrt(jnp.sum(diff * diff, axis=-1) + 1e-18)
                    gap = dist - hr_flat[:, None] - br[None, :] - self.margin
                    gap = jnp.where(hr_flat[:, None] > 1e-6, gap, 10.0)
                    flat_gap = gap.reshape(-1)
                    _, top_idx = jax.lax.top_k(-flat_gap, self.num_rows)
                    hi = top_idx // B_n
                    bi = top_idx % B_n
                    g_sel = flat_gap[top_idx]
                    d_sel = dist[hi, bi]
                    n_sel = diff[hi, bi] / jnp.maximum(d_sel[:, None], 1e-9)

                    Jh = point_jacobians(
                        jv[hf_flat[hi]], jw[hf_flat[hi]], hw_flat[hi] - tfs[hf_flat[hi], :3, 3]
                    )
                    b_sel = b_fr_arr[bi]
                    Jb = point_jacobians(
                        jv[b_sel],
                        jw[b_sel],
                        bw[bi] - tfs[b_sel, :3, 3],
                    )
                    G = -jnp.einsum("ri,rij->rj", n_sel, Jh - Jb)
                    active = (g_sel < 0.08) & (hr_flat[hi] > 1e-6)
                    G = jnp.where(active[:, None], G, 0.0)
                    h = jnp.where(active, self.gain * g_sel, 10.0)
                    return G, h

                @staticmethod
                def _chunk_dims(
                    hs_n: int, b_n: int, *, max_bytes: int = 8 * 1024 * 1024
                ) -> tuple[int, int, int]:
                    """Choose ``(frame_chunk, hs_chunk, b_chunk)`` with ``<= max_bytes`` diff."""
                    max_pairs = max(1, int(max_bytes // (3 * 8)))
                    b_chunk = max(1, min(b_n, max_pairs))
                    hs_chunk = max(1, min(hs_n, max_pairs // b_chunk))
                    f_chunk = max(1, min(64, max_pairs // max(1, hs_chunk * b_chunk)))
                    return f_chunk, hs_chunk, b_chunk

                def _world_spheres_chunk(
                    self,
                    tfs_fn: Any,
                    q_slice: NDArray[np.float64],
                    hc_slice: NDArray[np.float64],
                    hr_slice: NDArray[np.float64],
                ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
                    c_len = int(q_slice.shape[0])
                    hs_n = int(hc_slice.shape[1] * hc_slice.shape[2])
                    tfs_c = np.asarray(
                        tfs_fn(jnp.asarray(q_slice, dtype=jnp.float64)),
                        dtype=jnp.float64,
                    )
                    Th = tfs_c[:, self.h_joints]  # (C, H, 4, 4)
                    hw = (
                        np.einsum("thij,thsj->thsi", Th[..., :3, :3], hc_slice)
                        + Th[..., None, :3, 3]
                    ).reshape(c_len, hs_n, 3)
                    hr_flat = hr_slice.reshape(c_len, hs_n)
                    Tb = tfs_c[:, self.b_frames]  # (C, B, 4, 4)
                    bw = (
                        np.einsum("tbij,bj->tbi", Tb[..., :3, :3], self.b_loc) + Tb[..., :3, 3]
                    )
                    return hw, hr_flat, bw

                def gap_per_frame(
                    self,
                    q_frax_batch: NDArray[np.float64],
                    hand_sph_c: NDArray[np.float64],
                    hand_sph_r: NDArray[np.float64],
                ) -> NDArray[np.float64]:
                    """Evaluate per-pair signed clearance ``(T, H*S*B)`` in <= 8 MiB chunks."""
                    q_arr = np.asarray(q_frax_batch, dtype=np.float64)
                    hc_arr = np.asarray(hand_sph_c, dtype=np.float64)
                    hr_arr = np.asarray(hand_sph_r, dtype=np.float64)
                    T_n = int(q_arr.shape[0])
                    hs_n = int(hc_arr.shape[1] * hc_arr.shape[2]) if hc_arr.ndim == 4 else 0
                    b_n = int(len(self.b_frames))
                    if T_n == 0 or hs_n == 0 or b_n == 0:
                        return np.zeros((T_n, hs_n * b_n), dtype=np.float64)

                    f_chunk, hs_chunk, b_chunk = self._chunk_dims(hs_n, b_n)
                    tfs_fn = jax.jit(jax.vmap(self.robot.joint_to_world_transforms))
                    out = np.empty((T_n, hs_n, b_n), dtype=np.float64)
                    for t0 in range(0, T_n, f_chunk):
                        t1 = min(t0 + f_chunk, T_n)
                        hw, hr_flat, bw = self._world_spheres_chunk(
                            tfs_fn, q_arr[t0:t1], hc_arr[t0:t1], hr_arr[t0:t1]
                        )
                        for h0 in range(0, hs_n, hs_chunk):
                            h1 = min(h0 + hs_chunk, hs_n)
                            hw_blk = hw[:, h0:h1, :]
                            hr_blk = hr_flat[:, h0:h1]
                            for b0 in range(0, b_n, b_chunk):
                                b1 = min(b0 + b_chunk, b_n)
                                diff = hw_blk[:, :, None, :] - bw[:, None, b0:b1, :]
                                dist = np.linalg.norm(diff, axis=-1)
                                gap = (
                                    dist
                                    - hr_blk[:, :, None]
                                    - self.b_rad[None, None, b0:b1]
                                    - self.margin
                                )
                                out[t0:t1, h0:h1, b0:b1] = np.where(
                                    hr_blk[:, :, None] > 1e-6, gap, 10.0
                                )
                    return out.reshape(T_n, hs_n * b_n)

                def pair_violation_margin_per_frame(
                    self,
                    q_pre_frax: NDArray[np.float64],
                    q_cur_frax: NDArray[np.float64],
                    hand_sph_c: NDArray[np.float64],
                    hand_sph_r: NDArray[np.float64],
                ) -> NDArray[np.float64]:
                    """Return ``(T, 1)`` pair-wise margin ``min_{h,b}(g_cur - min(g_pre, 0))``.

                    Mathematically equivalent to ``_worse_frame_mask`` over all ``H*S*B`` pairs
                    while using ``O(T)`` output memory and unconditionally ``<= 8 MiB`` temporaries.
                    """
                    q_pre = np.asarray(q_pre_frax, dtype=np.float64)
                    q_cur = np.asarray(q_cur_frax, dtype=np.float64)
                    hc_arr = np.asarray(hand_sph_c, dtype=np.float64)
                    hr_arr = np.asarray(hand_sph_r, dtype=np.float64)
                    T_n = int(q_cur.shape[0])
                    hs_n = int(hc_arr.shape[1] * hc_arr.shape[2]) if hc_arr.ndim == 4 else 0
                    b_n = int(len(self.b_frames))
                    if T_n == 0 or hs_n == 0 or b_n == 0:
                        return np.zeros((T_n, 1), dtype=np.float64)

                    f_chunk, hs_chunk, b_chunk = self._chunk_dims(hs_n, b_n)
                    tfs_fn = jax.jit(jax.vmap(self.robot.joint_to_world_transforms))
                    out = np.full(T_n, np.inf, dtype=np.float64)
                    for t0 in range(0, T_n, f_chunk):
                        t1 = min(t0 + f_chunk, T_n)
                        hw_pre, hr_flat, bw_pre = self._world_spheres_chunk(
                            tfs_fn, q_pre[t0:t1], hc_arr[t0:t1], hr_arr[t0:t1]
                        )
                        hw_cur, _, bw_cur = self._world_spheres_chunk(
                            tfs_fn, q_cur[t0:t1], hc_arr[t0:t1], hr_arr[t0:t1]
                        )
                        best_c = np.full(t1 - t0, np.inf, dtype=np.float64)
                        for h0 in range(0, hs_n, hs_chunk):
                            h1 = min(h0 + hs_chunk, hs_n)
                            hr_blk = hr_flat[:, h0:h1]
                            act_h = hr_blk[:, :, None] > 1e-6
                            for b0 in range(0, b_n, b_chunk):
                                b1 = min(b0 + b_chunk, b_n)
                                rad_b = self.b_rad[None, None, b0:b1]
                                d_pre = np.linalg.norm(
                                    hw_pre[:, h0:h1, None, :] - bw_pre[:, None, b0:b1, :],
                                    axis=-1,
                                )
                                g_pre = np.where(
                                    act_h,
                                    d_pre - hr_blk[:, :, None] - rad_b - self.margin,
                                    10.0,
                                )
                                d_cur = np.linalg.norm(
                                    hw_cur[:, h0:h1, None, :] - bw_cur[:, None, b0:b1, :],
                                    axis=-1,
                                )
                                g_cur = np.where(
                                    act_h,
                                    d_cur - hr_blk[:, :, None] - rad_b - self.margin,
                                    10.0,
                                )
                                nan_pre = np.isnan(g_pre)
                                nan_cur = np.isnan(g_cur)
                                floor = np.where(nan_pre, 0.0, np.minimum(g_pre, 0.0))
                                margin = np.where(
                                    nan_cur & ~nan_pre,
                                    -np.inf,
                                    np.where(nan_cur & nan_pre, 0.0, g_cur - floor),
                                )
                                best_c = np.minimum(best_c, margin.min(axis=(1, 2)))
                        out[t0:t1] = best_c
                    return out[:, None]

            eff_barrier_gain = float(gain if barrier_gain is None else barrier_gain)
            extra_constraints.append(
                HandSpheresBodyConstraint(
                    robot,
                    hs_joints_arr,
                    body_frames,
                    body_local,
                    body_rad,
                    n_rows,
                    eff_barrier_gain,
                    config.hand_body_margin_m,
                    DEFAULT_PENALTY,
                )
            )
            term_names.append("hand_spheres_body")
            extra_frames["hand_sph_c"] = np.stack(hc_list, axis=1)  # (T, H, S, 3)
            extra_frames["hand_sph_r"] = np.stack(hr_list, axis=1)  # (T, H, S)

    return extra_tasks, extra_constraints, term_names, extra_frames


# --------------------------------------------------------------------------- Stage 1 & 3 HandStage
def _transform_anchors(
    anchors: HandContactAnchors | None,
    z_min: float,
    scale: float,
) -> HandContactAnchors | None:
    if anchors is None:
        return None
    shift = np.array([0.0, 0.0, float(z_min)], dtype=np.float64)
    return HandContactAnchors(
        region_names=anchors.region_names,
        active=anchors.active,
        points=(anchors.points - shift[None, None, :]) * float(scale),
        normals=anchors.normals,
        weights=anchors.weights,
        u_frac=anchors.u_frac,
    )


def _object_poses_from_pos_rot(
    object_pos: NDArray[np.float64],
    object_rot: NDArray[np.float64],
    obj_idx: int,
) -> NDArray[np.float64]:
    T = object_pos.shape[0]
    poses = np.broadcast_to(np.eye(4, dtype=np.float64), (T, 4, 4)).copy()
    poses[:, :3, :3] = object_rot[:, obj_idx]
    poses[:, :3, 3] = object_pos[:, obj_idx]
    return poses


def _hand_min_object_distance(
    kp_solver: NDArray[np.float64],
    object_sdfs: Sequence[Any],
    object_pos: NDArray[np.float64] | None,
    object_rot: NDArray[np.float64] | None,
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Return ``(min_dist_m [T], nearest_obj_idx [T])`` from hand keypoints to objects."""
    T = kp_solver.shape[0]
    if not object_sdfs or object_pos is None or object_rot is None:
        return np.full(T, np.inf, dtype=np.float64), np.zeros(T, dtype=np.int64)
    K = len(object_sdfs)
    dists = np.empty((T, K), dtype=np.float64)
    for ko, sdf in enumerate(object_sdfs):
        rel = kp_solver - object_pos[:, ko : ko + 1, :]
        loc = np.einsum("tki,tij->tkj", rel, object_rot[:, ko])  # (T, 21, 3)
        sd = sdf.signed_distance(loc.reshape(-1, 3)).reshape(T, -1)
        dists[:, ko] = sd.min(axis=1)
    best_obj = np.argmin(dists, axis=1).astype(np.int64)
    min_dist = dists[np.arange(T), best_obj]
    return min_dist, best_obj


class HandStage:
    """EMR Arch B Stage 1 hand planner & Stage 3 fixed-palm finger refitter."""

    def __init__(
        self,
        robot: Any,
        config: TwoStageHOIConfig | None = None,
    ) -> None:
        self.robot = robot
        self.config = config or TwoStageHOIConfig()
        self.hand_specs: dict[Side, DexterousHandSpec] = discover_robot_hands(robot)
        self._hand_models: dict[Side, DexterousHandModel] = {}
        self._kp_retargeters: dict[Side, InteractionMeshRetargeter] = {}
        self._hm_retargeters: dict[Side, ContactAnchoredRetargeter] = {}

    def _model_for(self, side: Side) -> DexterousHandModel:
        if side not in self._hand_models:
            self._hand_models[side] = DexterousHandModel.from_robot_model(
                self.robot, self.hand_specs[side]
            )
        return self._hand_models[side]

    def _kp_for(self, side: Side) -> InteractionMeshRetargeter:
        if side not in self._kp_retargeters:
            self._kp_retargeters[side] = InteractionMeshRetargeter(
                self._model_for(side), self.config.kp_settings
            )
        return self._kp_retargeters[side]

    def _hm_for(self, side: Side) -> ContactAnchoredRetargeter:
        if side not in self._hm_retargeters:
            self._hm_retargeters[side] = ContactAnchoredRetargeter(
                self._model_for(side), self.config.hm_settings
            )
        return self._hm_retargeters[side]

    def solve(
        self,
        motion: Any,
        *,
        z_min: float = 0.0,
        smpl_scale: float = 1.0,
        object_sdfs: Sequence[Any] = (),
        object_pos: NDArray[np.float64] | None = None,
        object_rot: NDArray[np.float64] | None = None,
    ) -> HandPlan | None:
        """Run Stage 1 hand planning in the scaled solver frame; returns ``None`` if unavailable."""
        if not self.hand_specs:
            return None

        t0 = time.perf_counter()
        cfg = self.config
        shift = np.array([0.0, 0.0, float(z_min)], dtype=np.float64)
        scale = float(smpl_scale)

        human_hands: dict[Side, HumanHandData] = {}
        for side in SIDES:
            if side not in self.hand_specs:
                continue
            hdata = extract_human_hand_keypoints(motion, side=side)
            if hdata is None:
                continue
            kp_scaled = (hdata.keypoints - shift[None, None, :]) * scale
            anc_scaled = _transform_anchors(hdata.anchors, z_min, scale)
            human_hands[side] = HumanHandData(
                side=side,
                keypoints=kp_scaled,
                fps=hdata.fps,
                source=hdata.source,
                forearm_dir=hdata.forearm_dir,
                anchors=anc_scaled,
            )
        if not human_hands:
            return None

        sides = tuple(s for s in SIDES if s in human_hands)
        T = next(iter(human_hands.values())).num_frames
        has_objects = bool(object_sdfs) and object_pos is not None and object_rot is not None
        any_anchors = any(h.anchors is not None for h in human_hands.values())

        if cfg.mode == "auto":
            resolved_mode = "two_stage" if has_objects else ("hm" if any_anchors else "kp")
        else:
            resolved_mode = cfg.mode

        # Build ObjectConvexParts + surface mesh per scene object in scaled solver frame.
        obj_parts_list: list[ObjectConvexParts] = []
        obj_meshes_list: list[Any] = []
        if has_objects and object_pos is not None and object_rot is not None:
            import trimesh

            from hhtools.retarget.frax_backend.objects import build_object_convex_parts

            for ko, ob in enumerate(getattr(motion, "objects", ())[: len(object_sdfs)]):
                poses_k = _object_poses_from_pos_rot(object_pos, object_rot, ko)
                decomp = build_object_convex_parts(ob, scale, use_coacd=True)
                obj_parts_list.append(
                    ObjectConvexParts.from_convex_part_decomposition(decomp, poses_k)
                )
                ext = np.asarray(ob.extents, dtype=np.float64) * scale
                mesh_k = None
                mp = getattr(ob, "mesh_path", None)
                if mp:
                    try:
                        loaded = trimesh.load(str(mp), force="mesh")
                        if isinstance(loaded, trimesh.Trimesh) and len(loaded.vertices) > 0:
                            verts = (
                                (
                                    np.asarray(loaded.vertices, dtype=np.float64)
                                    - np.asarray(loaded.vertices, dtype=np.float64).mean(axis=0)
                                )
                                * float(getattr(ob, "scale", 1.0))
                                * scale
                            )
                            mesh_k = trimesh.Trimesh(
                                vertices=verts, faces=loaded.faces, process=False
                            )
                    except Exception:
                        mesh_k = None
                if mesh_k is None:
                    mesh_k = trimesh.creation.box(extents=np.maximum(ext, 1e-3))
                obj_meshes_list.append(mesh_k)

        # Contact & proximity blends per side.
        from hhtools.retarget.frax_backend.hand_contact import contact_mask

        contact_map: dict[Side, NDArray[np.float64]] = {}
        blend_map: dict[Side, NDArray[np.float64]] = {}
        obj_idx_map: dict[Side, NDArray[np.int64]] = {}
        idle_map: dict[Side, bool] = {}
        for side in sides:
            min_d, nearest_o = _hand_min_object_distance(
                human_hands[side].keypoints, object_sdfs, object_pos, object_rot
            )
            if has_objects:
                cmask = contact_mask(
                    min_d,
                    enter=float(cfg.contact_enter_m),
                    leave=float(cfg.contact_leave_m),
                    min_frames=int(cfg.contact_min_frames),
                )
                c_bl = contact_blend(cmask, int(cfg.contact_ramp), mode=cfg.rest_ramp_mode)
                d_bl = distance_blend(min_d, float(cfg.near_m), float(cfg.far_m))
                bl = np.maximum(c_bl, d_bl)
            else:
                cmask = np.zeros(T, dtype=bool)
                c_bl = np.zeros(T, dtype=np.float64)
                bl = np.zeros(T, dtype=np.float64)
            contact_map[side] = c_bl
            blend_map[side] = bl
            obj_idx_map[side] = nearest_o
            idle_map[side] = bool(cfg.idle_bypass) and not cmask.any() and not (bl > 0.0).any()

        episodes_by_side: dict[Side, list[tuple[int, int, int | None]]] = {
            s: _object_episodes(obj_idx_map[s], blend_map[s], len(obj_parts_list), idle_map[s])
            for s in sides
        }

        def _solve_side_once(
            side: Side, other_caps: dict[str, NDArray[np.float64]] | None
        ) -> _EpisodeSolveResult:
            hdata = human_hands[side]
            spec = self.hand_specs[side]
            episodes = episodes_by_side[side]
            use_hm = resolved_mode == "hm" and hdata.anchors is not None
            q_full = np.zeros((T, 6 + spec.n_actuated), dtype=np.float64)
            palms_full = np.broadcast_to(np.eye(4, dtype=np.float64), (T, 4, 4)).copy()
            prev_fingers: NDArray[np.float64] | None = None
            for a, b, ko in episodes:
                parts_k = None if ko is None else obj_parts_list[ko].slice_frames(a, b)
                mesh_k = None if ko is None else obj_meshes_list[ko]
                poses_k = (
                    None
                    if (ko is None or object_pos is None or object_rot is None)
                    else _object_poses_from_pos_rot(object_pos[a:b], object_rot[a:b], ko)
                )
                oh_seg = _slice_caps(other_caps, a, b)
                if use_hm:
                    h_seg = _slice_human_hand(hdata, a, b)
                    res_seg = self._hm_for(side).retarget(
                        h_seg,
                        object_parts=parts_k,
                        other_hand_capsules=oh_seg,
                    )
                else:
                    res_seg = self._kp_for(side).retarget(
                        hdata.keypoints[a:b],
                        fps=hdata.fps,
                        object_mesh=mesh_k,
                        object_poses=poses_k,
                        object_parts=parts_k,
                        other_hand_capsules=oh_seg,
                        init_fingers=prev_fingers,
                    )
                q_full[a:b] = res_seg.q
                palms_full[a:b] = res_seg.palm_poses
                prev_fingers = res_seg.q[-1, 6:].copy()
            q_full[:, 3:6] = unwrap_rotvec(q_full[:, 3:6])
            return _EpisodeSolveResult(
                q=q_full,
                palm_poses=palms_full,
                fingers=q_full[:, 6:].copy(),
            )

        diag: dict[str, Any] = {"resolved_mode": resolved_mode}
        raw_results: dict[Side, _EpisodeSolveResult] = {}
        if cfg.enable_bimanual and "right" in sides and "left" in sides:
            res_r, res_l, bi_diag = solve_bimanual_alternating(
                self._model_for("right"),
                self._model_for("left"),
                lambda oh: _solve_side_once("right", oh),
                lambda oh: _solve_side_once("left", oh),
                margin_mm=float(cfg.bimanual_margin_mm),
                max_rounds=int(cfg.bimanual_max_rounds),
            )
            raw_results["right"] = res_r
            raw_results["left"] = res_l
            diag.update(bi_diag)
        else:
            for side in sides:
                raw_results[side] = _solve_side_once(side, None)

        # Optional SDF surface polish + bidirectional convex-parts projection per active episode,
        # passing active pad contact targets so contact-preservation terms stay enabled.
        q_by_side: dict[Side, NDArray[np.float64]] = {}
        for side in sides:
            dhm = self._model_for(side)
            spec = self.hand_specs[side]
            hdata = human_hands[side]
            q_s = np.array(raw_results[side].q, dtype=np.float64, copy=True)
            pol_before = 0.0
            pol_after = 0.0
            proj_before = 0.0
            proj_after = 0.0
            ran_polish = False
            ran_proj = False
            if cfg.enable_surface_polish or cfg.enable_parts_projection:
                for a, b, ko in episodes_by_side[side]:
                    if ko is None or object_pos is None or object_rot is None:
                        continue
                    poses_seg = _object_poses_from_pos_rot(object_pos[a:b], object_rot[a:b], ko)
                    h_seg = _slice_human_hand(hdata, a, b)
                    pad_act, pad_tgt = _active_pad_targets_for_episode(
                        dhm,
                        q_s[a:b],
                        h_seg,
                        cfg.hm_settings,
                        object_sdfs[ko],
                        poses_seg,
                        contact_map[side][a:b],
                        reach_mm=max(
                            float(cfg.polish_settings.reach_mm),
                            float(cfg.parts_settings.reach_mm),
                        ),
                    )
                    if cfg.enable_surface_polish:
                        pol = polish_hand_trajectory(
                            dhm,
                            q_s[a:b],
                            object_sdfs[ko],
                            poses_seg,
                            settings=cfg.polish_settings,
                            pad_active=pad_act,
                            pad_target_pts=pad_tgt,
                        )
                        q_s[a:b] = pol.q
                        pol_before = max(
                            pol_before, float(pol.diagnostics.get("max_depth_before_mm", 0.0))
                        )
                        pol_after = max(
                            pol_after, float(pol.diagnostics.get("max_depth_after_mm", 0.0))
                        )
                        ran_polish = True
                    if cfg.enable_parts_projection:
                        proj = project_parts_trajectory(
                            dhm,
                            q_s[a:b],
                            obj_parts_list[ko].slice_frames(a, b),
                            settings=cfg.parts_settings,
                            pad_active=pad_act,
                            pad_target_pts=pad_tgt,
                        )
                        q_s[a:b] = proj.q
                        proj_before = max(
                            proj_before, float(proj.diagnostics.get("max_pen_before_mm", 0.0))
                        )
                        proj_after = max(
                            proj_after, float(proj.diagnostics.get("max_pen_after_mm", 0.0))
                        )
                        ran_proj = True
            if ran_polish:
                diag[f"{side}_polish_depth_before_mm"] = pol_before
                diag[f"{side}_polish_depth_after_mm"] = pol_after
            if ran_proj:
                diag[f"{side}_parts_pen_before_mm"] = proj_before
                diag[f"{side}_parts_pen_after_mm"] = proj_after
            q_s[:, 3:6] = unwrap_rotvec(q_s[:, 3:6])
            q_s[:, 6:] = np.clip(q_s[:, 6:], spec.joint_lower, spec.joint_upper)
            q_by_side[side] = q_s

        # Re-check bimanual clearance AFTER independent polishing/projection and correct if needed.
        if cfg.enable_bimanual and "right" in sides and "left" in sides:
            dhm_r = self._model_for("right")
            dhm_l = self._model_for("left")
            gap_post = hand_gap_mm(dhm_r, q_by_side["right"], dhm_l, q_by_side["left"])
            if float(gap_post.min()) < float(cfg.bimanual_margin_mm) - 0.5:
                palms_r = _palms_from_q(q_by_side["right"])
                palms_l = _palms_from_q(q_by_side["left"])
                f_r, f_l, gap_post = _correct_bimanual_fixed_palm(
                    dhm_r,
                    dhm_l,
                    self._kp_for("right"),
                    self._kp_for("left"),
                    human_hands["right"],
                    human_hands["left"],
                    palms_r,
                    palms_l,
                    q_by_side["right"][:, 6:],
                    q_by_side["left"][:, 6:],
                    episodes_r=episodes_by_side["right"],
                    episodes_l=episodes_by_side["left"],
                    object_parts_by_obj=obj_parts_list,
                    object_meshes_by_obj=obj_meshes_list,
                    object_sdfs_by_obj=object_sdfs,
                    object_pos=object_pos,
                    object_rot=object_rot,
                    contact_r=contact_map["right"],
                    contact_l=contact_map["left"],
                    hm_settings=cfg.hm_settings,
                    reach_mm=max(
                        float(cfg.polish_settings.reach_mm), float(cfg.parts_settings.reach_mm)
                    ),
                    margin_mm=float(cfg.bimanual_margin_mm),
                    max_rounds=int(cfg.bimanual_max_rounds),
                )
                q_by_side["right"][:, 6:] = f_r
                q_by_side["left"][:, 6:] = f_l
            diag["min_inter_hand_gap_after_mm"] = round(float(gap_post.min()), 3)
            diag["stage1_min_inter_hand_gap_mm"] = round(float(gap_post.min()), 3)

        fingers_map: dict[Side, NDArray[np.float64]] = {}
        palm_poses_map: dict[Side, NDArray[np.float64]] = {}
        palm_in_obj_map: dict[Side, NDArray[np.float64]] = {}
        palm_free_map: dict[Side, NDArray[np.float64]] = {}
        palm_target_map: dict[Side, NDArray[np.float64]] = {}
        spheres_palm_map: dict[Side, NDArray[np.float64]] = {}

        for side in sides:
            dhm = self._model_for(side)
            q_s = q_by_side[side]
            P_palm = _palms_from_q(q_s)

            P_free = smooth_poses(P_palm, float(cfg.free_sigma_frames))
            if has_objects and object_pos is not None and object_rot is not None:
                P_obj = np.broadcast_to(np.eye(4, dtype=np.float64), (T, 4, 4)).copy()
                ar_t = np.arange(T)
                P_obj[:, :3, :3] = object_rot[ar_t, obj_idx_map[side]]
                P_obj[:, :3, 3] = object_pos[ar_t, obj_idx_map[side]]
                P_in_obj = np.linalg.inv(P_obj) @ P_palm
                P_rel_world = P_obj @ P_in_obj
                P_tgt = blend_poses(P_free, P_rel_world, blend_map[side])
            else:
                P_in_obj = P_palm.copy()
                P_tgt = P_free.copy()

            # Keep hand collision spheres in spec.palm_link's local frame so articulated wrists
            # carry them accurately during Stage 2 whole-body solving.
            sph_palm = dhm.hand_spheres_in_palm_frame(
                q_s[:, 6:], max_spheres=int(cfg.hand_sphere_max)
            )

            fingers_map[side] = q_s[:, 6:].copy()
            palm_poses_map[side] = P_palm
            palm_in_obj_map[side] = P_in_obj
            palm_free_map[side] = P_free
            palm_target_map[side] = P_tgt
            spheres_palm_map[side] = sph_palm
            diag[f"{side}_idle"] = bool(idle_map[side])
            diag[f"{side}_contact_frames"] = int((contact_map[side] >= FULL_TARGET).sum())
            diag[f"{side}_object_episodes"] = len(episodes_by_side[side])

        return HandPlan(
            sides=sides,
            resolved_mode=resolved_mode,
            hand_specs={s: self.hand_specs[s] for s in sides},
            hand_models={s: self._model_for(s) for s in sides},
            retargeters={s: self._kp_for(s) for s in sides},
            human_hands=human_hands,
            fingers=fingers_map,
            palm_poses=palm_poses_map,
            palm_in_obj=palm_in_obj_map,
            object_idx=obj_idx_map,
            palm_free=palm_free_map,
            palm_target=palm_target_map,
            blend=blend_map,
            contact=contact_map,
            hand_spheres_palm=spheres_palm_map,
            object_parts_by_obj=obj_parts_list,
            object_meshes_by_obj=obj_meshes_list,
            object_sdfs_by_obj=list(object_sdfs),
            solve_s=time.perf_counter() - t0,
            diagnostics=diag,
        )

    def refit_and_merge(
        self,
        plan: HandPlan,
        frax_model: Any,
        q_frax_final: NDArray[np.float64],
        joint_q: NDArray,
        dof_names: Sequence[str],
        *,
        object_pos: NDArray[np.float64] | None = None,
        object_rot: NDArray[np.float64] | None = None,
    ) -> tuple[NDArray[np.float32], dict[str, Any]]:
        """Stage 3: fixed-palm refit on palm misses, bimanual check, and merge into ``joint_q``."""
        t0 = time.perf_counter()
        cfg = self.config
        achieved = _achieved_palms_from_frax_q(
            frax_model, q_frax_final, plan.hand_specs, plan.sides
        )
        final_fingers: dict[Side, NDArray[np.float64]] = {}
        diag: dict[str, Any] = dict(plan.diagnostics)
        diag["stage1_solve_s"] = round(float(plan.solve_s), 4)
        diag["sides"] = list(plan.sides)
        total_refit_frames = 0
        episodes_by_side: dict[Side, list[tuple[int, int, int | None]]] = {}

        for side in plan.sides:
            plan_f = plan.fingers[side].copy()
            target_p = plan.palm_target[side]
            ach_p = achieved[side]
            pos_err_mm, ang_err_deg = pose_errors(ach_p, target_p)
            full_mask = plan.blend[side] >= FULL_TARGET
            refit_mask = full_mask & (
                (pos_err_mm > float(cfg.refit_mm)) | (ang_err_deg > float(cfg.refit_deg))
            )
            n_refit = int(refit_mask.sum())
            total_refit_frames += n_refit
            diag[f"{side}_palm_miss_mm_mean"] = (
                round(float(pos_err_mm[full_mask].mean()), 3) if full_mask.any() else 0.0
            )
            diag[f"{side}_palm_miss_deg_mean"] = (
                round(float(ang_err_deg[full_mask].mean()), 3) if full_mask.any() else 0.0
            )
            diag[f"{side}_refit_frames"] = n_refit

            episodes = _object_episodes(
                plan.object_idx[side],
                plan.blend[side],
                len(plan.object_parts_by_obj),
                idle=False,
            )
            episodes_by_side[side] = episodes

            if cfg.enable_refit and n_refit > 0:
                hdata = plan.human_hands[side]
                retargeter = plan.retargeters[side]
                dhm = plan.hand_models[side]
                q_plan_side = _q_from_palms_and_fingers(plan.palm_poses[side], plan.fingers[side])
                reach_mm = max(
                    float(cfg.polish_settings.reach_mm), float(cfg.parts_settings.reach_mm)
                )
                for a, b, ko in episodes:
                    if not refit_mask[a:b].any():
                        continue
                    parts_k = (
                        None if ko is None else plan.object_parts_by_obj[ko].slice_frames(a, b)
                    )
                    mesh_k = None if ko is None else plan.object_meshes_by_obj[ko]
                    poses_k = (
                        None
                        if (ko is None or object_pos is None or object_rot is None)
                        else _object_poses_from_pos_rot(object_pos[a:b], object_rot[a:b], ko)
                    )
                    pad_act: NDArray[np.bool_] | None = None
                    pad_tgt: NDArray[np.float64] | None = None
                    h_seg = _slice_human_hand(hdata, a, b)
                    if h_seg.anchors is not None:
                        mapped = map_anchors_to_pads(dhm, h_seg.anchors, cfg.hm_settings)
                        pad_act = np.asarray(mapped["active"] > 0.5, dtype=bool)
                        pad_tgt = np.asarray(mapped["c"], dtype=np.float64)
                    elif (
                        ko is not None
                        and ko < len(plan.object_sdfs_by_obj)
                        and poses_k is not None
                    ):
                        pad_act, pad_tgt = _active_pad_targets_for_episode(
                            dhm,
                            q_plan_side[a:b],
                            h_seg,
                            cfg.hm_settings,
                            plan.object_sdfs_by_obj[ko],
                            poses_k,
                            plan.contact[side][a:b],
                            reach_mm=reach_mm,
                        )
                    refit_seg = retargeter.refit_fixed_palm(
                        hdata.keypoints[a:b],
                        ach_p[a:b],
                        fps=hdata.fps,
                        object_mesh=mesh_k,
                        object_poses=poses_k,
                        object_parts=parts_k,
                        init_fingers=plan_f[a],
                        pad_active=pad_act,
                        pad_target_pts=pad_tgt,
                    )
                    # Smooth each object episode independently so refit deltas never bleed
                    # across object switches onto a neighboring episode.
                    spec_s = plan.hand_specs[side]
                    plan_f[a:b] = refit_fingers(
                        plan_f[a:b],
                        refit_seg,
                        refit_mask[a:b],
                        float(cfg.refit_sigma_frames),
                        median_window=int(cfg.projection_median),
                        joint_lower=spec_s.joint_lower,
                        joint_upper=spec_s.joint_upper,
                        limit_soft_deg=float(cfg.smooth_w_limit_deg),
                    )
            spec = plan.hand_specs[side]
            final_fingers[side] = np.clip(plan_f, spec.joint_lower, spec.joint_upper)

        # Verify & correct bimanual clearance at the FINAL achieved palms after Stage 3 refit.
        if cfg.enable_bimanual and "right" in plan.sides and "left" in plan.sides:
            dhm_r = plan.hand_models["right"]
            dhm_l = plan.hand_models["left"]
            q_r = _q_from_palms_and_fingers(achieved["right"], final_fingers["right"])
            q_l = _q_from_palms_and_fingers(achieved["left"], final_fingers["left"])
            gap_s3 = hand_gap_mm(dhm_r, q_r, dhm_l, q_l)
            corrected = False
            if float(gap_s3.min()) < float(cfg.bimanual_margin_mm) - 0.5:
                f_r, f_l, gap_s3 = _correct_bimanual_fixed_palm(
                    dhm_r,
                    dhm_l,
                    plan.retargeters["right"],
                    plan.retargeters["left"],
                    plan.human_hands["right"],
                    plan.human_hands["left"],
                    achieved["right"],
                    achieved["left"],
                    final_fingers["right"],
                    final_fingers["left"],
                    episodes_r=episodes_by_side["right"],
                    episodes_l=episodes_by_side["left"],
                    object_parts_by_obj=plan.object_parts_by_obj,
                    object_meshes_by_obj=plan.object_meshes_by_obj,
                    object_sdfs_by_obj=plan.object_sdfs_by_obj,
                    object_pos=object_pos,
                    object_rot=object_rot,
                    contact_r=plan.contact["right"],
                    contact_l=plan.contact["left"],
                    hm_settings=cfg.hm_settings,
                    reach_mm=max(
                        float(cfg.polish_settings.reach_mm), float(cfg.parts_settings.reach_mm)
                    ),
                    margin_mm=float(cfg.bimanual_margin_mm),
                    max_rounds=int(cfg.bimanual_max_rounds),
                )
                final_fingers["right"] = f_r
                final_fingers["left"] = f_l
                corrected = True
            diag["min_inter_hand_gap_mm"] = round(float(gap_s3.min()), 3)
            diag["min_inter_hand_gap_after_mm"] = round(float(gap_s3.min()), 3)
            diag["bimanual_stage3_corrected"] = corrected

        merged = merge_hand_joints_into_q(joint_q, dof_names, plan.hand_specs, final_fingers)
        diag["refit_frames_total"] = total_refit_frames
        diag["refit_applied"] = bool(cfg.enable_refit and total_refit_frames > 0)
        diag["stage3_solve_s"] = round(time.perf_counter() - t0, 4)
        return merged, diag


# ------------------------------------------------------------------ episode / bimanual helpers
@dataclass
class _EpisodeSolveResult:
    q: NDArray[np.float64]
    palm_poses: NDArray[np.float64]
    fingers: NDArray[np.float64]


def _slice_anchors(
    anchors: HandContactAnchors | None, start: int, stop: int
) -> HandContactAnchors | None:
    if anchors is None:
        return None
    return HandContactAnchors(
        region_names=anchors.region_names,
        active=anchors.active[start:stop],
        points=anchors.points[start:stop],
        normals=anchors.normals[start:stop],
        weights=None if anchors.weights is None else anchors.weights[start:stop],
        u_frac=None if anchors.u_frac is None else anchors.u_frac[start:stop],
    )


def _slice_human_hand(hdata: HumanHandData, start: int, stop: int) -> HumanHandData:
    return HumanHandData(
        side=hdata.side,
        keypoints=hdata.keypoints[start:stop],
        fps=hdata.fps,
        source=hdata.source,
        forearm_dir=None if hdata.forearm_dir is None else hdata.forearm_dir[start:stop],
        anchors=_slice_anchors(hdata.anchors, start, stop),
    )


def _slice_caps(
    caps: dict[str, NDArray[np.float64]] | None, start: int, stop: int
) -> dict[str, NDArray[np.float64]] | None:
    if caps is None:
        return None
    return {
        "p0": caps["p0"][start:stop],
        "p1": caps["p1"][start:stop],
        "r": caps["r"][start:stop] if caps["r"].ndim == 2 else caps["r"],
    }


def _palms_from_q(q_arr: NDArray[np.float64]) -> NDArray[np.float64]:
    T = len(q_arr)
    palms = np.broadcast_to(np.eye(4, dtype=np.float64), (T, 4, 4)).copy()
    palms[:, :3, :3] = Rotation.from_rotvec(q_arr[:, 3:6]).as_matrix()
    palms[:, :3, 3] = q_arr[:, :3]
    return palms


def _q_from_palms_and_fingers(
    palms: NDArray[np.float64], fingers: NDArray[np.float64]
) -> NDArray[np.float64]:
    rv = unwrap_rotvec(Rotation.from_matrix(palms[:, :3, :3]).as_rotvec())
    return np.concatenate([palms[:, :3, 3], rv, fingers], axis=1)


def _object_episodes(
    obj_idx: NDArray[np.int64],
    blend: NDArray[np.float64],
    n_objects: int,
    idle: bool,
) -> list[tuple[int, int, int | None]]:
    """Partition ``[0, T)`` into contiguous active-object episodes ``[(a, b, ko), ...]``."""
    T = len(obj_idx)
    if T == 0:
        return []
    if n_objects <= 0 or idle:
        return [(0, T, None)]
    active_f = np.flatnonzero(blend > 0.05)
    if len(active_f) == 0:
        return [(0, T, None)]
    uniq_active = np.unique(obj_idx[active_f])
    if len(uniq_active) == 1:
        return [(0, T, int(uniq_active[0]))]

    # Assign inactive air-gap frames to their nearest active frame's object (O(T log T)) so
    # inactive frames never split a single contact episode into spurious micro-segments.
    t_arr = np.arange(T)
    pos = np.searchsorted(active_f, t_arr)
    left_i = active_f[np.maximum(pos - 1, 0)]
    right_i = active_f[np.minimum(pos, len(active_f) - 1)]
    left_d = np.where(pos > 0, t_arr - left_i, T + 1)
    right_d = np.where(pos < len(active_f), right_i - t_arr, T + 1)
    nearest_act = np.where(left_d <= right_d, left_i, right_i)
    assign = np.where(blend > 0.05, obj_idx, obj_idx[nearest_act])

    cuts = np.r_[0, np.flatnonzero(np.diff(assign) != 0) + 1, T]
    return [(int(a), int(b), int(assign[a])) for a, b in zip(cuts[:-1], cuts[1:], strict=True)]


def _active_pad_targets_for_episode(
    hand_model: DexterousHandModel,
    q_seg: NDArray[np.float64],
    hdata_seg: HumanHandData,
    hm_settings: ContactSolverSettings,
    object_sdf: Any,
    poses_seg: NDArray[np.float64],
    contact_seg: NDArray[np.float64],
    *,
    reach_mm: float = 10.0,
) -> tuple[NDArray[np.bool_], NDArray[np.float64]]:
    """Compute ``(pad_active [T, F], pad_target_pts [T, F, 3])`` for contact-preserving polish."""
    T = len(q_seg)
    n_pads = len(hand_model.pad_links)
    if hdata_seg.anchors is not None:
        mapped = map_anchors_to_pads(hand_model, hdata_seg.anchors, hm_settings)
        return (
            np.asarray(mapped["active"] > 0.5, dtype=bool),
            np.asarray(mapped["c"], dtype=np.float64),
        )

    pad_active = np.zeros((T, n_pads), dtype=bool)
    pad_target_pts = np.zeros((T, n_pads, 3), dtype=np.float64)
    if T == 0 or n_pads == 0:
        return pad_active, pad_target_pts

    active_frames = np.flatnonzero(np.asarray(contact_seg, dtype=np.float64) >= FULL_TARGET)
    if len(active_frames) == 0:
        return pad_active, pad_target_pts

    import jax
    import jax.numpy as jnp

    pad_pts = hand_model.geometry.pad_points  # (F, S, 3)
    pad_valid = hand_model.geometry.pad_valid  # (F, S)
    n_samples = int(pad_pts.shape[1])
    pts_per_frame = max(1, n_pads * n_samples)
    max_sdf_pts = 32_768
    # Keep each SDF lookup unconditionally <= 32,768 points even when 1 frame > 32,768 samples.
    frame_chunk = max(1, min(32, max_sdf_pts // pts_per_frame))
    reach_m = max(float(reach_mm) * 1e-3, 0.005)
    poses_fn = jax.jit(jax.vmap(hand_model.coupled.link_poses))

    for c0 in range(0, len(active_frames), frame_chunk):
        idx_c = active_frames[c0 : c0 + frame_chunk]
        q_c = q_seg[idx_c]
        rot_q = Rotation.from_rotvec(q_c[:, 3:6]).as_quat()  # xyzw
        x_c = np.concatenate([q_c[:, :3], rot_q[:, [3, 0, 1, 2]], q_c[:, 6:]], axis=1)
        P_c = np.asarray(poses_fn(jnp.asarray(x_c, dtype=jnp.float64)), dtype=np.float64)
        T_pad = P_c[:, hand_model.pad_link_index]  # (C, F, 4, 4)
        pad_w = (
            np.einsum("tfij,fsj->tfsi", T_pad[..., :3, :3], pad_pts) + T_pad[..., None, :3, 3]
        )  # (C, F, S, 3)
        R_o = poses_seg[idx_c, :3, :3]  # (C, 3, 3)
        t_o = poses_seg[idx_c, :3, 3]  # (C, 3)
        rel = pad_w - t_o[:, None, None, :]
        loc = np.einsum("tfsi,tij->tfsj", rel, R_o)  # (C, F, S, 3)
        C = len(idx_c)
        loc_flat = loc.reshape(-1, 3)
        sd_flat = np.empty(loc_flat.shape[0], dtype=np.float64)
        for p0 in range(0, loc_flat.shape[0], max_sdf_pts):
            p1 = min(p0 + max_sdf_pts, loc_flat.shape[0])
            sd_flat[p0:p1] = object_sdf.signed_distance(loc_flat[p0:p1])
        sd = sd_flat.reshape(C, n_pads, n_samples)
        sd = np.where(pad_valid[None, :, :], sd, 1e6)
        best_s = np.argmin(sd, axis=-1)  # (C, F)
        ar_c = np.arange(C)[:, None]
        ar_f = np.arange(n_pads)[None, :]
        sd_best = sd[ar_c, ar_f, best_s]
        loc_best = loc[ar_c, ar_f, best_s]  # (C, F, 3)

        act_c = sd_best <= reach_m
        pad_active[idx_c] = act_c
        if np.any(act_c):
            ci, fi = np.nonzero(act_c)
            pts_act = loc_best[ci, fi]
            n_act_pts = int(pts_act.shape[0])
            sd_a = np.empty(n_act_pts, dtype=np.float64)
            n_a = np.empty((n_act_pts, 3), dtype=np.float64)
            for p0 in range(0, n_act_pts, max_sdf_pts):
                p1 = min(p0 + max_sdf_pts, n_act_pts)
                sd_blk, n_blk = object_sdf.distance_and_normal(pts_act[p0:p1])
                sd_a[p0:p1] = sd_blk
                n_a[p0:p1] = n_blk
            surf_loc = pts_act - sd_a[:, None] * n_a
            surf_w = np.einsum("kij,kj->ki", R_o[ci], surf_loc) + t_o[ci]
            tgt_c = np.zeros((C, n_pads, 3), dtype=np.float64)
            tgt_c[ci, fi] = surf_w
            pad_target_pts[idx_c] = tgt_c
    return pad_active, pad_target_pts


def _correct_bimanual_fixed_palm(
    dhm_r: DexterousHandModel,
    dhm_l: DexterousHandModel,
    ret_r: InteractionMeshRetargeter,
    ret_l: InteractionMeshRetargeter,
    hdata_r: HumanHandData,
    hdata_l: HumanHandData,
    palms_r: NDArray[np.float64],
    palms_l: NDArray[np.float64],
    fingers_r: NDArray[np.float64],
    fingers_l: NDArray[np.float64],
    *,
    episodes_r: Sequence[tuple[int, int, int | None]],
    episodes_l: Sequence[tuple[int, int, int | None]],
    object_parts_by_obj: Sequence[ObjectConvexParts],
    object_meshes_by_obj: Sequence[Any],
    object_pos: NDArray[np.float64] | None,
    object_rot: NDArray[np.float64] | None,
    margin_mm: float,
    max_rounds: int,
    object_sdfs_by_obj: Sequence[Any] = (),
    contact_r: NDArray[np.float64] | None = None,
    contact_l: NDArray[np.float64] | None = None,
    hm_settings: ContactSolverSettings | None = None,
    reach_mm: float = 10.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Alternating fixed-palm clearance pass keeping both palms fixed and preserving contacts."""
    f_r = fingers_r.copy()
    f_l = fingers_l.copy()
    q_r = _q_from_palms_and_fingers(palms_r, f_r)
    q_l = _q_from_palms_and_fingers(palms_l, f_l)
    gap = hand_gap_mm(dhm_r, q_r, dhm_l, q_l)
    eff_hm_settings = hm_settings or ContactSolverSettings()

    def _refit_one_side(
        dhm: DexterousHandModel,
        ret: InteractionMeshRetargeter,
        hdata: HumanHandData,
        palms: NDArray[np.float64],
        cur_f: NDArray[np.float64],
        episodes: Sequence[tuple[int, int, int | None]],
        obs_caps: dict[str, NDArray[np.float64]],
        bad_frames: NDArray[np.bool_],
        contact_side: NDArray[np.float64] | None,
    ) -> NDArray[np.float64]:
        out_f = cur_f.copy()
        q_cur = _q_from_palms_and_fingers(palms, cur_f)
        for a, b, ko in episodes:
            if not bad_frames[a:b].any():
                continue
            parts_k = None if ko is None else object_parts_by_obj[ko].slice_frames(a, b)
            mesh_k = None if ko is None else object_meshes_by_obj[ko]
            poses_k = (
                None
                if (ko is None or object_pos is None or object_rot is None)
                else _object_poses_from_pos_rot(object_pos[a:b], object_rot[a:b], ko)
            )
            pad_act: NDArray[np.bool_] | None = None
            pad_tgt: NDArray[np.float64] | None = None
            h_seg = _slice_human_hand(hdata, a, b)
            if h_seg.anchors is not None:
                mapped = map_anchors_to_pads(dhm, h_seg.anchors, eff_hm_settings)
                pad_act = np.asarray(mapped["active"] > 0.5, dtype=bool)
                pad_tgt = np.asarray(mapped["c"], dtype=np.float64)
            elif (
                ko is not None
                and ko < len(object_sdfs_by_obj)
                and poses_k is not None
                and contact_side is not None
            ):
                pad_act, pad_tgt = _active_pad_targets_for_episode(
                    dhm,
                    q_cur[a:b],
                    h_seg,
                    eff_hm_settings,
                    object_sdfs_by_obj[ko],
                    poses_k,
                    contact_side[a:b],
                    reach_mm=reach_mm,
                )
            solved = ret.refit_fixed_palm(
                hdata.keypoints[a:b],
                palms[a:b],
                fps=hdata.fps,
                object_mesh=mesh_k,
                object_poses=poses_k,
                object_parts=parts_k,
                other_hand_capsules=_slice_caps(obs_caps, a, b),
                init_fingers=cur_f[a],
                pad_active=pad_act,
                pad_target_pts=pad_tgt,
            )
            mask_seg = bad_frames[a:b]
            out_f[a:b] = np.where(mask_seg[:, None], solved, cur_f[a:b])
        return np.clip(out_f, ret.hand.spec.joint_lower, ret.hand.spec.joint_upper)

    for _ in range(max(1, int(max_rounds))):
        bad = gap < float(margin_mm) - 0.5
        if not bad.any():
            break
        obs_r = other_hand_capsules(dhm_r, q_r, dhm_l, q_l, margin_mm=margin_mm, overlap_split=0.5)
        f_r = _refit_one_side(
            dhm_r, ret_r, hdata_r, palms_r, f_r, episodes_r, obs_r, bad, contact_r
        )
        q_r = _q_from_palms_and_fingers(palms_r, f_r)
        gap = hand_gap_mm(dhm_r, q_r, dhm_l, q_l)
        bad_l = gap < float(margin_mm) - 0.5
        if bad_l.any():
            obs_l = other_hand_capsules(
                dhm_l, q_l, dhm_r, q_r, margin_mm=margin_mm, overlap_split=0.0
            )
            f_l = _refit_one_side(
                dhm_l, ret_l, hdata_l, palms_l, f_l, episodes_l, obs_l, bad_l, contact_l
            )
            q_l = _q_from_palms_and_fingers(palms_l, f_l)
            gap = hand_gap_mm(dhm_r, q_r, dhm_l, q_l)
    return f_r, f_l, gap


# ------------------------------------------------------------------ scene-free FraxPipeline helper
def _align_hand_to_achieved_palms(
    hdata: HumanHandData,
    achieved_palms: NDArray[np.float64],
    hand_model: DexterousHandModel,
) -> HumanHandData:
    """Place human keypoints, contact anchors, and forearm direction into achieved robot palms."""
    kp_human = hdata.keypoints
    rest_kp = hand_model.rest_keypoints()
    r_align = palm_alignment(hand_model)
    r_human = palm_frame(kp_human)  # (T, 3, 3)
    origin_h = kp_human[:, 0:1, :]  # (T, 1, 3)
    # Human points in robot palm local frame: R_hr^T @ (p - origin_h).
    R_hr = np.einsum("tij,jk->tik", r_human, r_align)  # (T, 3, 3)
    kp_loc = np.einsum("tji,tkj->tki", R_hr, kp_human - origin_h)
    # Uniformly scale finger span to match robot hand rest span.
    knuckles = [5, 9, 13, 17]
    h_span = float(np.median(np.linalg.norm(kp_loc[:, knuckles], axis=-1)))
    r_span = float(np.median(np.linalg.norm(rest_kp[knuckles] - rest_kp[0], axis=-1)))
    hand_scale = float(np.clip(r_span / max(h_span, 1e-4), 0.5, 2.0))
    R_ach = achieved_palms[:, :3, :3]
    t_ach = achieved_palms[:, :3, 3]
    kp_aligned = (
        np.einsum("tij,tkj->tki", R_ach, rest_kp[0:1, :] + kp_loc * hand_scale) + t_ach[:, None, :]
    )
    # Rotation mapping human world vectors to robot world vectors: R_ach @ R_hr.T.
    R_map = np.einsum("tij,tkj->tik", R_ach, R_hr)

    forearm_aligned = (
        None if hdata.forearm_dir is None else np.einsum("tij,tj->ti", R_map, hdata.forearm_dir)
    )
    anc_aligned: HandContactAnchors | None = None
    if hdata.anchors is not None:
        anc = hdata.anchors
        act_mask = anc.active[..., None]
        # Mask inactive slots before arithmetic so inactive NaNs cannot poison valid entries.
        pts_safe = np.where(act_mask, anc.points, origin_h)
        nrm_safe = np.where(act_mask, anc.normals, 0.0)
        pts_loc = np.einsum("tji,trj->tri", R_hr, pts_safe - origin_h)
        pts_rot = (
            np.einsum("tij,trj->tri", R_ach, rest_kp[0:1, :] + pts_loc * hand_scale)
            + t_ach[:, None, :]
        )
        nrm_rot = np.einsum("tij,trj->tri", R_map, nrm_safe)
        nrm_len = np.linalg.norm(nrm_rot, axis=-1, keepdims=True)
        nrm_rot = np.where(nrm_len > 1e-9, nrm_rot / np.maximum(nrm_len, 1e-9), 0.0)
        anc_aligned = HandContactAnchors(
            region_names=anc.region_names,
            active=anc.active,
            points=np.where(act_mask, pts_rot, 0.0),
            normals=np.where(act_mask, nrm_rot, 0.0),
            weights=anc.weights,
            u_frac=anc.u_frac,
        )

    return HumanHandData(
        side=hdata.side,
        keypoints=kp_aligned,
        fps=hdata.fps,
        source=hdata.source,
        forearm_dir=forearm_aligned,
        anchors=anc_aligned,
    )


def _align_keypoints_to_achieved_palms(
    kp_human: NDArray[np.float64],
    achieved_palms: NDArray[np.float64],
    hand_model: DexterousHandModel,
) -> NDArray[np.float64]:
    """Place human hand keypoints into each frame's achieved robot palm pose with span scaling."""
    aligned = _align_hand_to_achieved_palms(
        HumanHandData(side=hand_model.spec.side, keypoints=kp_human, fps=30.0, source="keypoints"),
        achieved_palms,
        hand_model,
    )
    return aligned.keypoints


def solve_and_merge_hands_for_body_motion(
    robot: Any,
    frax_model: Any,
    motion: Any,
    joint_q: NDArray,
    *,
    mode: str = "auto",
    config: TwoStageHOIConfig | None = None,
) -> tuple[NDArray[np.float32], dict[str, Any]]:
    """Solve dexterous fingers at achieved body palm poses and merge into ``joint_q``.

    Used by scene-free :class:`FraxPipeline` when ``hand_retarget_mode != "off"``.
    Never raises on non-hand robots or clips lacking finger keypoints — returns ``joint_q``
    unchanged with a clear diagnostic ``status``.
    """
    t0 = time.perf_counter()
    cfg = config or TwoStageHOIConfig(mode=mode if mode != "off" else "auto")  # type: ignore[arg-type]
    hand_specs = discover_robot_hands(robot)
    if not hand_specs:
        return np.asarray(joint_q, dtype=np.float32), {
            "status": "no_robot_hands",
            "mode": str(mode),
        }

    human_hands: dict[Side, HumanHandData] = {}
    for side in SIDES:
        if side not in hand_specs:
            continue
        hd = extract_human_hand_keypoints(motion, side=side)
        if hd is not None:
            human_hands[side] = hd
    if not human_hands:
        return np.asarray(joint_q, dtype=np.float32), {
            "status": "no_human_hand_keypoints",
            "mode": str(mode),
            "robot_hands": sorted(hand_specs),
        }

    sides = tuple(s for s in SIDES if s in human_hands)
    q_frax = frax_model.frax_q_from_joint_q(joint_q)
    achieved_palms = _achieved_palms_from_frax_q(frax_model, q_frax, hand_specs, sides)
    hand_models = {s: DexterousHandModel.from_robot_model(robot, hand_specs[s]) for s in sides}
    aligned_hands = {
        s: _align_hand_to_achieved_palms(human_hands[s], achieved_palms[s], hand_models[s])
        for s in sides
    }

    any_anchors = any(aligned_hands[s].anchors is not None for s in sides)
    resolved = ("hm" if any_anchors else "kp") if mode in ("auto", "two_stage") else str(mode)

    fingers_out: dict[Side, NDArray[np.float64]] = {}
    kp_retargeters: dict[Side, InteractionMeshRetargeter] = {}
    diag: dict[str, Any] = {
        "status": "applied",
        "requested_mode": str(mode),
        "resolved_mode": resolved,
        "sides": list(sides),
    }

    for side in sides:
        dhm = hand_models[side]
        hdata_al = aligned_hands[side]
        if resolved == "hm" and hdata_al.anchors is not None:
            # Lock all 6 palm coordinates to achieved_palms so contact errors match returned robot.
            T = achieved_palms[side].shape[0]
            rv = unwrap_rotvec(Rotation.from_matrix(achieved_palms[side][:, :3, :3]).as_rotvec())
            q_init = np.concatenate(
                [achieved_palms[side][:, :3, 3], rv, np.zeros((T, dhm.n_actuated))], axis=1
            )
            res = ContactAnchoredRetargeter(dhm, cfg.hm_settings).retarget(
                hdata_al,
                q_init=q_init,
                fixed_palm=True,
            )
            fingers_out[side] = res.fingers
            diag[f"{side}_mean_contact_err_mm"] = round(
                float(res.diagnostics.get("mean_contact_err_mm", 0.0)), 3
            )
        else:
            retargeter = InteractionMeshRetargeter(dhm, cfg.kp_settings)
            kp_retargeters[side] = retargeter
            fingers_out[side] = retargeter.refit_fixed_palm(
                hdata_al.keypoints, achieved_palms[side], fps=hdata_al.fps
            )

    if cfg.enable_bimanual and "right" in sides and "left" in sides:
        q_r = _q_from_palms_and_fingers(achieved_palms["right"], fingers_out["right"])
        q_l = _q_from_palms_and_fingers(achieved_palms["left"], fingers_out["left"])
        gap_bi = hand_gap_mm(hand_models["right"], q_r, hand_models["left"], q_l)
        if float(gap_bi.min()) < float(cfg.bimanual_margin_mm) - 0.5:
            T_bi = q_r.shape[0]
            ret_r = kp_retargeters.get("right") or InteractionMeshRetargeter(
                hand_models["right"], cfg.kp_settings
            )
            ret_l = kp_retargeters.get("left") or InteractionMeshRetargeter(
                hand_models["left"], cfg.kp_settings
            )
            f_r, f_l, gap_bi = _correct_bimanual_fixed_palm(
                hand_models["right"],
                hand_models["left"],
                ret_r,
                ret_l,
                aligned_hands["right"],
                aligned_hands["left"],
                achieved_palms["right"],
                achieved_palms["left"],
                fingers_out["right"],
                fingers_out["left"],
                episodes_r=[(0, T_bi, None)],
                episodes_l=[(0, T_bi, None)],
                object_parts_by_obj=(),
                object_meshes_by_obj=(),
                object_pos=None,
                object_rot=None,
                margin_mm=float(cfg.bimanual_margin_mm),
                max_rounds=int(cfg.bimanual_max_rounds),
            )
            fingers_out["right"] = f_r
            fingers_out["left"] = f_l
        diag["min_inter_hand_gap_mm"] = round(float(gap_bi.min()), 3)

    merged = merge_hand_joints_into_q(joint_q, robot.dof_names(), hand_specs, fingers_out)
    diag["solve_s"] = round(time.perf_counter() - t0, 4)
    return merged, diag


__all__ = [
    "FULL_TARGET",
    "SIDES",
    "HandPlan",
    "HandStage",
    "TwoStageHOIConfig",
    "blend_poses",
    "contact_blend",
    "distance_blend",
    "make_two_stage_body_terms",
    "merge_hand_joints_into_q",
    "pose_errors",
    "refit_fingers",
    "smooth_poses",
    "solve_and_merge_hands_for_body_motion",
]
