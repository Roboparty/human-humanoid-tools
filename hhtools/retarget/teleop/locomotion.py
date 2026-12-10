# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
# Adapted in part from Extreme Motion Retargeting (EMR, Apache-2.0).
"""Strict-causal 3-mode (``full`` / ``five_point`` / ``four_point``) teleop locomotion solver.

Features:
* Zero heavy top-level imports (``jax`` / ``frax`` / ``elastiqp`` imported lazily via
  :func:`hhtools.retarget.frax_backend._jax_env.import_frax`, preserving global
  ``jax_enable_x64=True`` consistency with offline FRAX retargeting).
* Dynamic-``dt`` traced QP formulation: AOT-lowered & compiled once per mode during
  :meth:`TeleopLocomotionSolver.warmup`, running variable ``dt`` (30–120 Hz) and
  tracker dropouts with **zero recompilations**.
* Exact damped-pseudoinverse :class:`NullspacePostureTask`, feasible priority-ordered
  joint position/velocity/acceleration limits (``_JointAccelLimit``), Phase 1 automatic
  convex-hull floor & capsule self-collision CBF constraints with dynamic-``dt`` gain cap,
  constant-arc spine displacement, and $C^1$ arm reach-sphere projection.
"""

from __future__ import annotations

import gc
import logging
import math
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from hhtools.retarget.frax_backend._urdf import zero_pose_link_transforms
from hhtools.retarget.teleop.filters import (
    ConditionedTrackerState,
    normalize_quat_xyzw,
    quat_inv_xyzw,
    quat_mul_xyzw,
    quat_rotate_vec_xyzw,
    quat_to_rotmat_xyzw,
    rotmat_to_quat_xyzw,
)
from hhtools.robot.loader import URDFRobotModel

_log = logging.getLogger(__name__)

TrackingMode = Literal["full", "five_point", "four_point"]
VALID_TRACKING_MODES: tuple[TrackingMode, ...] = ("full", "five_point", "four_point")

__all__ = [
    "LocomotionStepOutput",
    "TeleopLocomotionConfig",
    "TeleopLocomotionSolver",
    "TeleopRobotGeometry",
    "TrackingMode",
    "VALID_TRACKING_MODES",
    "apply_spine_arc_displacement",
    "canonicalize_tracker_name",
    "extract_teleop_robot_geometry",
    "hip_gimbal_ranges",
    "project_hand_to_reach_sphere",
]

# Canonical slot order (used across full / five_point / four_point).
_CANONICAL_SLOTS: tuple[str, ...] = (
    "pelvis",
    "spine",
    "chest",
    "head",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_foot",
    "right_foot",
)

# Alias lookup mapping common VR / OpenXR / SMPL / BVH / hhtools tracker names -> canonical slot.
_TRACKER_ALIASES: dict[str, str] = {
    "pelvis": "pelvis",
    "hips": "pelvis",
    "hip": "pelvis",
    "root": "pelvis",
    "waist": "pelvis",
    "base": "pelvis",
    "spine": "spine",
    "spine1": "spine",
    "spine_1": "spine",
    "spine2": "chest",
    "spine_2": "chest",
    "torso": "chest",
    "chest": "chest",
    "spine3": "chest",
    "spine_3": "chest",
    "upper_chest": "chest",
    "head": "head",
    "hmd": "head",
    "headset": "head",
    "left_shoulder": "left_shoulder",
    "l_shoulder": "left_shoulder",
    "leftshoulder": "left_shoulder",
    "left_upper_arm": "left_shoulder",
    "left_arm": "left_shoulder",
    "leftarm": "left_shoulder",
    "right_shoulder": "right_shoulder",
    "r_shoulder": "right_shoulder",
    "rightshoulder": "right_shoulder",
    "right_upper_arm": "right_shoulder",
    "right_arm": "right_shoulder",
    "rightarm": "right_shoulder",
    "left_elbow": "left_elbow",
    "l_elbow": "left_elbow",
    "leftforearm": "left_elbow",
    "left_forearm": "left_elbow",
    "left_fore_arm": "left_elbow",
    "right_elbow": "right_elbow",
    "r_elbow": "right_elbow",
    "rightforearm": "right_elbow",
    "right_forearm": "right_elbow",
    "right_fore_arm": "right_elbow",
    "left_wrist": "left_wrist",
    "l_wrist": "left_wrist",
    "left_hand": "left_wrist",
    "l_hand": "left_wrist",
    "lefthand": "left_wrist",
    "left_controller": "left_wrist",
    "leftcontroller": "left_wrist",
    "right_wrist": "right_wrist",
    "r_wrist": "right_wrist",
    "right_hand": "right_wrist",
    "r_hand": "right_wrist",
    "righthand": "right_wrist",
    "right_controller": "right_wrist",
    "rightcontroller": "right_wrist",
    "left_hip": "left_hip",
    "l_hip": "left_hip",
    "leftupleg": "left_hip",
    "left_up_leg": "left_hip",
    "left_thigh": "left_hip",
    "right_hip": "right_hip",
    "r_hip": "right_hip",
    "rightupleg": "right_hip",
    "right_up_leg": "right_hip",
    "right_thigh": "right_hip",
    "left_knee": "left_knee",
    "l_knee": "left_knee",
    "leftleg": "left_knee",
    "left_leg": "left_knee",
    "left_shin": "left_knee",
    "right_knee": "right_knee",
    "r_knee": "right_knee",
    "rightleg": "right_knee",
    "right_leg": "right_knee",
    "right_shin": "right_knee",
    "left_ankle": "left_ankle",
    "l_ankle": "left_ankle",
    "left_foot": "left_foot",
    "l_foot": "left_foot",
    "leftfoot": "left_foot",
    "left_toe": "left_foot",
    "left_toe_base": "left_foot",
    "right_ankle": "right_ankle",
    "r_ankle": "right_ankle",
    "right_foot": "right_foot",
    "r_foot": "right_foot",
    "rightfoot": "right_foot",
    "right_toe": "right_foot",
    "right_toe_base": "right_foot",
}

# Slot membership & base weights (pos_w, rot_w) per tracking mode.
_MODE_SLOT_WEIGHTS: dict[TrackingMode, dict[str, tuple[float, float]]] = {
    "full": {
        "pelvis": (3.0, 2.2),
        "spine": (1.6, 1.4),
        "chest": (2.2, 1.8),
        "head": (2.0, 1.8),
        "left_shoulder": (1.2, 0.8),
        "right_shoulder": (1.2, 0.8),
        "left_elbow": (1.8, 0.9),
        "right_elbow": (1.8, 0.9),
        "left_wrist": (3.2, 1.8),
        "right_wrist": (3.2, 1.8),
        "left_hip": (1.2, 0.7),
        "right_hip": (1.2, 0.7),
        "left_knee": (1.8, 0.8),
        "right_knee": (1.8, 0.8),
        "left_ankle": (3.4, 2.0),
        "right_ankle": (3.4, 2.0),
        "left_foot": (2.4, 1.5),
        "right_foot": (2.4, 1.5),
    },
    "five_point": {
        "head": (3.0, 2.4),
        "pelvis": (1.4, 1.2),  # synthesized via spine arc when not directly observed
        "left_wrist": (3.5, 2.0),
        "right_wrist": (3.5, 2.0),
        "left_ankle": (3.8, 2.2),
        "right_ankle": (3.8, 2.2),
    },
    "four_point": {
        "head": (3.0, 2.4),
        "pelvis": (3.4, 2.4),
        "left_wrist": (3.6, 2.0),
        "right_wrist": (3.6, 2.0),
        "left_ankle": (1.2, 0.8),  # soft stance anchor beneath pelvis when untracked
        "right_ankle": (1.2, 0.8),
    },
}


def canonicalize_tracker_name(name: str) -> str:
    """Normalize VR / mocap / URDF tracker names into canonical ``hhtools`` slot ids."""
    raw = str(name).strip()
    snake = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", raw)
    key = snake.lower().replace("-", "_").replace(" ", "_")
    return _TRACKER_ALIASES.get(key, key)


@dataclass(frozen=True)
class TeleopRobotGeometry:
    """Zero-pose geometric measurements derived automatically from any URDF.

    All ``slot_rest_pos`` vectors are expressed in the **standing world frame**
    (where the robot's soles rest on the ``z = 0`` floor).
    """

    preset_name: str
    slot_to_link: dict[str, str]
    slot_local_offsets: dict[str, NDArray[np.float64]]
    slot_rest_pos: dict[str, NDArray[np.float64]]
    slot_rest_rot_xyzw: dict[str, NDArray[np.float64]]
    standing_height_m: float
    pelvis_height_m: float
    spine_length_m: float
    arm_reach_m: dict[str, float]
    shoulder_offset_in_pelvis: dict[str, NDArray[np.float64]]
    ankle_offset_in_pelvis: dict[str, NDArray[np.float64]]
    sole_z_m: float
    urdf_sole_z_m: float = 0.0


def _match_ik_slot(ik_map: Mapping[str, Any], slot: str) -> str | None:
    """Resolve canonical slot name against ``robot.preset.ik_map`` keys."""
    if slot in ik_map:
        return _extract_link_name(ik_map[slot])
    # Fallback synonyms used across diverse hhtools robot.yaml presets.
    synonyms: dict[str, tuple[str, ...]] = {
        "pelvis": ("hips", "root", "base", "pelvis"),
        "chest": ("chest", "spine3", "torso", "spine2", "spine"),
        "spine": ("spine", "spine1", "spine2", "torso"),
        "head": ("head", "neck"),
        "left_shoulder": ("left_shoulder", "l_shoulder", "left_upper_arm"),
        "right_shoulder": ("right_shoulder", "r_shoulder", "right_upper_arm"),
        "left_elbow": ("left_elbow", "l_elbow", "left_forearm"),
        "right_elbow": ("right_elbow", "r_elbow", "right_forearm"),
        "left_wrist": ("left_wrist", "l_wrist", "left_hand", "l_hand"),
        "right_wrist": ("right_wrist", "r_wrist", "right_hand", "r_hand"),
        "left_hip": ("left_hip", "l_hip"),
        "right_hip": ("right_hip", "r_hip"),
        "left_knee": ("left_knee", "l_knee"),
        "right_knee": ("right_knee", "r_knee"),
        "left_ankle": ("left_ankle", "l_ankle", "left_foot", "l_foot"),
        "right_ankle": ("right_ankle", "r_ankle", "right_foot", "r_foot"),
        "left_foot": ("left_foot", "left_toe", "l_foot"),
        "right_foot": ("right_foot", "right_toe", "r_foot"),
    }
    lower_map = {str(k).lower(): v for k, v in ik_map.items()}
    for syn in synonyms.get(slot, (slot,)):
        if syn in lower_map:
            link = _extract_link_name(lower_map[syn])
            if link:
                return link
    return None


def _extract_link_name(entry: Any) -> str | None:
    if isinstance(entry, str) and entry.strip():
        return entry.strip()
    if isinstance(entry, Mapping):
        for k in ("link", "robot_link", "body", "name"):
            v = entry.get(k)
            if isinstance(v, str) and v.strip():
                return v.strip()
    if hasattr(entry, "link") and isinstance(entry.link, str) and entry.link.strip():
        return entry.link.strip()
    return None


def extract_teleop_robot_geometry(
    robot_model: URDFRobotModel,
    *,
    sole_z_override: float | None = None,
) -> TeleopRobotGeometry:
    """Measure standing height, spine arc length, arm reach, and standing rest poses from any URDF."""
    tfs = zero_pose_link_transforms(robot_model.preset.urdf_path)
    ik_map = getattr(robot_model.preset, "ik_map", None) or {}
    slot_to_link: dict[str, str] = {}
    slot_local_offsets: dict[str, NDArray[np.float64]] = {}
    raw_pos: dict[str, NDArray[np.float64]] = {}
    slot_rest_rot_xyzw: dict[str, NDArray[np.float64]] = {}

    for slot in _CANONICAL_SLOTS:
        link = _match_ik_slot(ik_map, slot)
        if link and link in tfs:
            slot_to_link[slot] = link
            slot_local_offsets[slot] = np.eye(4, dtype=np.float64)
            mat = np.asarray(tfs[link], dtype=np.float64)
            raw_pos[slot] = mat[:3, 3].copy()
            slot_rest_rot_xyzw[slot] = rotmat_to_quat_xyzw(mat[:3, :3])

    # Fallback: if pelvis wasn't mapped, take root link of URDF.
    if "pelvis" not in slot_to_link and tfs:
        root_link = getattr(robot_model.preset, "root_link", None) or next(iter(tfs))
        if root_link in tfs:
            slot_to_link["pelvis"] = root_link
            slot_local_offsets["pelvis"] = np.eye(4, dtype=np.float64)
            mat = np.asarray(tfs[root_link], dtype=np.float64)
            raw_pos["pelvis"] = mat[:3, 3].copy()
            slot_rest_rot_xyzw["pelvis"] = rotmat_to_quat_xyzw(mat[:3, :3])

    # Compute raw URDF sole height (typically negative when URDF root/pelvis is at z=0).
    if sole_z_override is not None and math.isfinite(float(sole_z_override)):
        urdf_sole_z = float(sole_z_override)
    else:
        foot_zs = [
            float(raw_pos[k][2])
            for k in ("left_foot", "right_foot", "left_ankle", "right_ankle")
            if k in raw_pos
        ]
        if foot_zs:
            urdf_sole_z = min(foot_zs) - 0.04
        elif tfs:
            urdf_sole_z = min(float(m[2, 3]) for m in tfs.values())
        else:
            urdf_sole_z = 0.0

    # Shift all rest positions into standing world frame where soles sit on z = 0.
    z_lift = -urdf_sole_z
    slot_rest_pos: dict[str, NDArray[np.float64]] = {
        k: p + np.array([0.0, 0.0, z_lift], dtype=np.float64) for k, p in raw_pos.items()
    }

    pelvis_p = slot_rest_pos.get("pelvis", np.array([0.0, 0.0, 0.85], dtype=np.float64))
    pelvis_q = slot_rest_rot_xyzw.get("pelvis", np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64))
    pelvis_q_inv = quat_inv_xyzw(pelvis_q)
    pelvis_height = max(0.35, float(pelvis_p[2]))

    # For headless URDFs (e.g. rp1 / G1 without a head ik_map entry), discover a URDF head/neck
    # link or attach a virtual head frame above the shoulder midpoint on the chest/pelvis link
    # so 4-point and 5-point VR headset tracking always drives upper-body posture cleanly.
    if "head" not in slot_to_link:
        urdf_head_link = next(
            (
                ln
                for ln in sorted(tfs)
                if any(tok in ln.lower() for tok in ("head", "neck")) and "camera" not in ln.lower()
            ),
            None,
        )
        if urdf_head_link is not None:
            slot_to_link["head"] = urdf_head_link
            slot_local_offsets["head"] = np.eye(4, dtype=np.float64)
            mat = np.asarray(tfs[urdf_head_link], dtype=np.float64)
            slot_rest_pos["head"] = mat[:3, 3].copy() + np.array([0.0, 0.0, z_lift])
            slot_rest_rot_xyzw["head"] = rotmat_to_quat_xyzw(mat[:3, :3])
        else:
            host_slot = (
                "chest"
                if "chest" in slot_to_link
                else ("spine" if "spine" in slot_to_link else "pelvis")
            )
            if host_slot in slot_to_link:
                host_link = slot_to_link[host_slot]
                host_mat = np.asarray(tfs[host_link], dtype=np.float64)
                host_pos_w = slot_rest_pos[host_slot]
                shoulder_zs = [
                    float(slot_rest_pos[s][2])
                    for s in ("left_shoulder", "right_shoulder")
                    if s in slot_rest_pos
                ]
                if shoulder_zs:
                    head_z_w = float(np.mean(shoulder_zs)) + 0.22 * pelvis_height
                else:
                    head_z_w = pelvis_height / 0.54
                virt_head_w = np.array([host_pos_w[0], host_pos_w[1], head_z_w], dtype=np.float64)
                # Express virtual head offset in host_link's local frame.
                local_t = host_mat[:3, :3].T @ (virt_head_w - host_pos_w)
                off_mat = np.eye(4, dtype=np.float64)
                off_mat[:3, 3] = local_t
                slot_to_link["head"] = host_link
                slot_local_offsets["head"] = off_mat
                slot_rest_pos["head"] = virt_head_w
                slot_rest_rot_xyzw["head"] = slot_rest_rot_xyzw[host_slot].copy()

    head_p = slot_rest_pos.get("head")
    if head_p is not None:
        standing_height = max(0.75, float(head_p[2]))
        spine_len = float(np.linalg.norm(head_p - pelvis_p))
    else:
        standing_height = max(0.75, pelvis_height / 0.54)
        spine_len = 0.42 * standing_height
    spine_len = float(min(max(spine_len, 0.25), 1.05))

    arm_reach: dict[str, float] = {}
    shoulder_off: dict[str, NDArray[np.float64]] = {}
    ankle_off: dict[str, NDArray[np.float64]] = {}

    for side in ("left", "right"):
        s_key = f"{side}_shoulder"
        e_key = f"{side}_elbow"
        w_key = f"{side}_wrist"
        a_key = f"{side}_ankle"
        sign_y = 1.0 if side == "left" else -1.0

        if s_key in slot_rest_pos:
            s_p = slot_rest_pos[s_key]
            shoulder_off[side] = quat_rotate_vec_xyzw(pelvis_q_inv, s_p - pelvis_p)
        else:
            shoulder_off[side] = np.array([0.0, sign_y * 0.16 * standing_height, 0.72 * spine_len])
            s_p = pelvis_p + quat_rotate_vec_xyzw(pelvis_q, shoulder_off[side])

        if e_key in slot_rest_pos and w_key in slot_rest_pos:
            e_p = slot_rest_pos[e_key]
            w_p = slot_rest_pos[w_key]
            reach = float(np.linalg.norm(e_p - s_p) + np.linalg.norm(w_p - e_p))
        elif w_key in slot_rest_pos:
            reach = float(np.linalg.norm(slot_rest_pos[w_key] - s_p)) * 1.05
        else:
            reach = 0.38 * standing_height
        arm_reach[side] = float(min(max(reach, 0.20), 1.20))

        if a_key in slot_rest_pos:
            a_p = slot_rest_pos[a_key]
            ankle_off[side] = quat_rotate_vec_xyzw(pelvis_q_inv, a_p - pelvis_p)
        else:
            ankle_off[side] = np.array([0.0, sign_y * 0.10, -pelvis_height + 0.05])

    return TeleopRobotGeometry(
        preset_name=str(robot_model.preset.name),
        slot_to_link=slot_to_link,
        slot_local_offsets=slot_local_offsets,
        slot_rest_pos=slot_rest_pos,
        slot_rest_rot_xyzw=slot_rest_rot_xyzw,
        standing_height_m=standing_height,
        pelvis_height_m=pelvis_height,
        spine_length_m=spine_len,
        arm_reach_m=arm_reach,
        shoulder_offset_in_pelvis=shoulder_off,
        ankle_offset_in_pelvis=ankle_off,
        sole_z_m=0.0,
        urdf_sole_z_m=urdf_sole_z,
    )


def apply_spine_arc_displacement(
    head_pos: ArrayLike,
    head_quat_xyzw: ArrayLike,
    *,
    standing_head_z: float,
    standing_pelvis_z: float,
    spine_length_m: float,
    pelvis_pos: ArrayLike | None = None,
    pelvis_quat_xyzw: ArrayLike | None = None,
    foot_midpoint_xy: ArrayLike | None = None,
    max_lean_rad: float = 0.65,
    lean_fraction: float = 0.55,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Constant-arc spine kinematics linking head drop/lean to pelvis crouch & chord bounds.

    Returns ``(adj_head_pos, syn_pelvis_pos, syn_pelvis_quat_xyzw)``:
    * When ``pelvis_pos`` is ``None`` (e.g. ``five_point`` without waist tracker), synthesizes
      a physically consistent pelvis pose below the head along a constant-length spine arc,
      splitting head height drop between torso forward lean (shifting pelvis slightly behind
      head along heading) and knee crouch (lowering pelvis).
    * When ``pelvis_pos`` is provided (e.g. ``four_point`` / ``full``), keeps the pelvis pose
      and gently clamps impossible spine over-extension (``||head - pelvis|| > 1.08 * L``).
    """
    h_p = np.asarray(head_pos, dtype=np.float64).reshape(3).copy()
    h_q, _ = normalize_quat_xyzw(head_quat_xyzw)
    L = max(float(spine_length_m), 0.20)

    # Extract horizontal heading (yaw) from head quaternion assuming +X forward in local frame.
    fwd = quat_rotate_vec_xyzw(h_q, np.array([1.0, 0.0, 0.0], dtype=np.float64))
    fwd_xy = np.array([fwd[0], fwd[1], 0.0], dtype=np.float64)
    fwd_norm = float(np.linalg.norm(fwd_xy))
    if fwd_norm > 1e-6:
        fwd_xy /= fwd_norm
    else:
        fwd_xy = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    yaw = math.atan2(fwd_xy[1], fwd_xy[0])
    yaw_q = np.array([0.0, 0.0, math.sin(0.5 * yaw), math.cos(0.5 * yaw)], dtype=np.float64)

    if pelvis_pos is not None:
        p_p = np.asarray(pelvis_pos, dtype=np.float64).reshape(3).copy()
        p_q = (
            normalize_quat_xyzw(pelvis_quat_xyzw)[0]
            if pelvis_quat_xyzw is not None
            else yaw_q.copy()
        )
        chord = h_p - p_p
        dist = float(np.linalg.norm(chord))
        max_chord = 1.08 * L
        if dist > max_chord and dist > 1e-8:
            h_p = p_p + chord * (max_chord / dist)
        return h_p, p_p, p_q

    # Five-point / head-only pelvis synthesis via constant-arc spine curve.
    drop = max(0.0, float(standing_head_z) - float(h_p[2]))
    lean_drop = min(drop * float(min(max(lean_fraction, 0.0), 1.0)), 0.75 * L)
    cos_th = min(max(1.0 - lean_drop / L, math.cos(float(max_lean_rad))), 1.0)
    theta = math.acos(cos_th)  # forward lean angle in [0, max_lean_rad]

    # Constant-arc rod of length L pitched forward by theta:
    # head - pelvis = (L * sin(theta) * fwd_xy, L * cos(theta)).
    pelvis_from_head = np.array(
        [
            h_p[0] - L * math.sin(theta) * fwd_xy[0],
            h_p[1] - L * math.sin(theta) * fwd_xy[1],
            max(0.25, h_p[2] - L * math.cos(theta)),
        ],
        dtype=np.float64,
    )
    if foot_midpoint_xy is not None:
        fxy = np.asarray(foot_midpoint_xy, dtype=np.float64).reshape(2)
        if np.all(np.isfinite(fxy)):
            # Blend horizontal pelvis gently toward foot support center for balance stability.
            pelvis_from_head[0] = 0.65 * pelvis_from_head[0] + 0.35 * fxy[0]
            pelvis_from_head[1] = 0.65 * pelvis_from_head[1] + 0.35 * fxy[1]

    # Clamp synthesized pelvis height relative to standing height.
    pelvis_from_head[2] = min(pelvis_from_head[2], float(standing_pelvis_z) + 0.15)

    # Compose pelvis orientation = yaw * slight forward pitch (0.5 * theta around local +Y).
    pitch_half = 0.5 * (0.5 * theta)
    pitch_q = np.array([0.0, math.sin(pitch_half), 0.0, math.cos(pitch_half)], dtype=np.float64)
    p_q, _ = normalize_quat_xyzw(quat_mul_xyzw(yaw_q, pitch_q))
    return h_p, pelvis_from_head, p_q


def project_hand_to_reach_sphere(
    hand_pos: ArrayLike,
    shoulder_pos: ArrayLike,
    arm_reach_m: float,
    *,
    soft_ratio: float = 0.92,
    max_ratio: float = 0.99,
) -> tuple[NDArray[np.float64], bool]:
    """Smooth $C^1$ projection of a hand target into the robot arm's reachable sphere.

    Inside ``soft_ratio * R``, returns ``hand_pos`` unmodified. Beyond ``soft_ratio * R``,
    smoothly compresses radial excess via ``tanh`` so the target never exceeds
    ``max_ratio * R`` from ``shoulder_pos``, avoiding torso drag or QP infeasibility.
    """
    h = np.asarray(hand_pos, dtype=np.float64).reshape(3)
    s = np.asarray(shoulder_pos, dtype=np.float64).reshape(3)
    reach = max(float(arm_reach_m), 0.10)
    r_soft = reach * float(min(max(soft_ratio, 0.5), 0.98))
    r_max = reach * float(min(max(max_ratio, r_soft / reach + 0.01), 1.05))

    diff = h - s
    dist = float(np.linalg.norm(diff))
    if not math.isfinite(dist) or dist <= r_soft or dist < 1e-9:
        return h.copy(), False
    span = max(r_max - r_soft, 1e-6)
    r_eff = r_soft + span * math.tanh((dist - r_soft) / span)
    return (s + diff * (r_eff / dist)).astype(np.float64), True


@dataclass(frozen=True)
class TeleopLocomotionConfig:
    """Configuration for the strict-causal real-time teleop locomotion solver."""

    mode: TrackingMode = "four_point"
    nominal_fps: float = 60.0
    steps_per_frame: int = 1
    kp_pos: float = 28.0
    kp_rot: float = 24.0
    max_gain_dt: float = 0.85
    nullspace_weight: float = 0.35
    nullspace_gain: float = 8.0
    nullspace_damping: float = 0.08
    regularization: float = 0.04
    velocity_damping: float = 0.08
    max_joint_velocity: float = 10.0
    max_joint_accel: float = 80.0
    max_root_linear_accel: float = 40.0
    max_root_angular_speed: float = 6.0
    max_root_angular_accel: float = 40.0
    cbf_gain_dt_cap: float = 0.75
    floor_margin: float = 0.002
    self_collision_margin: float = 0.01
    self_collision_max_rows: int = 32
    enable_floor: bool = True
    enable_self_collision: bool = True
    enable_spine_arc: bool = True
    enable_reach_sphere: bool = True
    reach_soft_ratio: float = 0.92
    reach_max_ratio: float = 0.99
    solver_tol: float = 1e-4
    #: Primary QP iteration cap. Steady-state frames exit in 2-5 iters; 60 gives enough headroom
    #: for coupled floor + self-collision transition frames (e.g. 31-DOF H2 fall/crouch poses)
    #: without triggering cold-start non-convergence latch-up.
    qp_max_iter: int = 60
    #: Maximum constraint slack allowed when integrating a finite, non-converged QP step.
    max_unconverged_slack: float = 0.25
    penalty: float = 1e5
    dt_min: float = 1.0 / 240.0
    dt_max: float = 1.0 / 10.0
    human_height_m: float | None = None
    scale_to_robot: bool = True
    #: Optional margin (degrees) keeping each leg's middle hip joint away from its gimbal-lock
    #: singularity where the first and third hip axes align (EMR v0.2.0; ``None`` disables).
    hip_gimbal_margin_deg: float | None = 10.0
    #: Multiplier applied to pelvis vertical (Z) tracking weight (e.g. >1 reduces knee dip during
    #: high overhead reaches in sparse modes; ``1.0`` keeps uniform XYZ pelvis weight).
    root_z_weight_scale: float = 1.0
    #: Align incoming world-space bone/tracker orientations to robot rest link frames on first
    #: observation (or explicit ``calibrate()``). Keep ``True`` for BVH / SMPL / VR tracker
    #: streams whose local bone axes differ from URDF link frames; set ``False`` only when
    #: input quaternions are already expressed directly in URDF link frames.
    align_rotations_to_rest: bool = True
    #: Solve steady-state QPs without Ruiz equilibration (``ruiz=False, target_kappa=0.0``) and
    #: fall back to ``ruiz=True`` inside the cold-start retry branch on non-convergence.
    fast_qp: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.fast_qp, bool):
            raise ValueError(f"fast_qp must be a bool, got {self.fast_qp!r}")
        if self.mode not in VALID_TRACKING_MODES:
            raise ValueError(
                f"unsupported teleop mode {self.mode!r}; expected one of {VALID_TRACKING_MODES}"
            )
        if int(self.steps_per_frame) < 1:
            raise ValueError(f"steps_per_frame must be >= 1, got {self.steps_per_frame!r}")
        if (
            isinstance(self.qp_max_iter, bool)
            or not isinstance(self.qp_max_iter, int)
            or self.qp_max_iter < 1
        ):
            raise ValueError(f"qp_max_iter must be a positive integer, got {self.qp_max_iter!r}")
        for name, val in (
            ("nominal_fps", self.nominal_fps),
            ("kp_pos", self.kp_pos),
            ("kp_rot", self.kp_rot),
            ("max_gain_dt", self.max_gain_dt),
            ("max_joint_velocity", self.max_joint_velocity),
            ("max_joint_accel", self.max_joint_accel),
            ("dt_min", self.dt_min),
            ("dt_max", self.dt_max),
            ("penalty", self.penalty),
        ):
            fv = float(val)
            if not math.isfinite(fv) or fv <= 0.0:
                raise ValueError(f"{name} must be positive and finite, got {val!r}")
        if float(self.dt_min) > float(self.dt_max):
            raise ValueError(f"dt_min ({self.dt_min}) must be <= dt_max ({self.dt_max})")
        mus = float(self.max_unconverged_slack)
        if not math.isfinite(mus) or mus < 0.0:
            raise ValueError(
                f"max_unconverged_slack must be finite and >= 0, got {self.max_unconverged_slack!r}"
            )
        if self.hip_gimbal_margin_deg is not None:
            hgm = float(self.hip_gimbal_margin_deg)
            if not math.isfinite(hgm) or hgm < 0.0 or hgm >= 90.0:
                raise ValueError(
                    "hip_gimbal_margin_deg must be None or in [0, 90), "
                    f"got {self.hip_gimbal_margin_deg!r}"
                )
        rzs = float(self.root_z_weight_scale)
        if not math.isfinite(rzs) or rzs <= 0.0:
            raise ValueError(
                f"root_z_weight_scale must be positive and finite, got {self.root_z_weight_scale!r}"
            )


@dataclass(frozen=True)
class LocomotionStepOutput:
    """Single-frame output and diagnostics from :class:`TeleopLocomotionSolver`."""

    joint_q: NDArray[np.float32]
    frax_q: NDArray[np.float64]
    dt: float
    mode: TrackingMode
    solve_ms: float
    qp_converged: bool
    qp_iters: int
    max_slack: float
    nonfinite_fallback: bool
    qp_slack_rejected: bool = False
    qp_ruiz_fallback: bool = False
    reach_clamped_sides: tuple[str, ...] = ()
    active_slots: tuple[str, ...] = ()
    scale_ratio: float = 1.0


@dataclass
class _CompiledModeBundle:
    mode: TrackingMode
    slots: tuple[str, ...]
    base_pos_w: NDArray[np.float64]
    base_rot_w: NDArray[np.float64]
    compiled_init: Any
    compiled_step: Any
    compile_ms: float
    floor_active: bool = False
    self_collision_active: bool = False
    primary_task: Any = None
    pos_buf: NDArray[np.float64] = field(default_factory=lambda: np.zeros((0, 3), dtype=np.float64))
    rmat_buf: NDArray[np.float64] = field(
        default_factory=lambda: np.zeros((0, 3, 3), dtype=np.float64)
    )
    w_pos_buf: NDArray[np.float64] = field(default_factory=lambda: np.zeros((0,), dtype=np.float64))
    w_rot_buf: NDArray[np.float64] = field(default_factory=lambda: np.zeros((0,), dtype=np.float64))
    rest_pos_buf: NDArray[np.float64] = field(
        default_factory=lambda: np.zeros((0, 3), dtype=np.float64)
    )
    rest_rmat_buf: NDArray[np.float64] = field(
        default_factory=lambda: np.zeros((0, 3, 3), dtype=np.float64)
    )
    q_default_buf: NDArray[np.float64] = field(
        default_factory=lambda: np.zeros((0,), dtype=np.float64)
    )
    q_init_buf: NDArray[np.float64] = field(
        default_factory=lambda: np.zeros((0,), dtype=np.float64)
    )
    zero_v_buf: NDArray[np.float64] = field(
        default_factory=lambda: np.zeros((0,), dtype=np.float64)
    )


def hip_gimbal_ranges(
    robot: Any,
    foot_joint_indices: Sequence[int],
    margin_rad: float,
) -> list[tuple[int, float, float]]:
    """Compute safe ``(actuated_index, lo, hi)`` bounds avoiding hip gimbal-lock singularities.

    Adapted from EMR v0.2.0: for each leg chain ending at a foot joint, finds the last 6
    revolute joints and inspects its first 3 hip joints ``(j1, j2, j3)``. When the first/second
    and second/third axes are nearly orthogonal (``|cos| <= 0.1``) at the robot's default pose,
    computes the two nearest middle-joint angles where ``axis_3`` aligns with ``±axis_1`` and
    returns an interval around the default pose keeping ``margin_rad`` clearance from both.
    """
    margin = float(margin_rad)
    if not math.isfinite(margin) or margin < 0.0:
        raise ValueError(f"margin_rad must be finite and >= 0, got {margin_rad!r}")
    if margin == 0.0 or not foot_joint_indices:
        return []

    q0 = np.asarray(robot.default_configuration, dtype=np.float64)
    tfs = np.asarray(robot.joint_to_world_transforms(q0), dtype=np.float64)
    axes = np.asarray(robot.joint_axes, dtype=np.float64)
    rev = np.asarray(robot.revolute_mask, dtype=bool)
    parents = np.asarray(robot.parent_idxs, dtype=np.int64)
    n_base = int(len(robot.joint_names) - int(robot.num_actuated_joints))
    nq_float = int(robot.nq_floating)

    seen_mid: set[int] = set()
    out: list[tuple[int, float, float]] = []
    for foot_j in foot_joint_indices:
        chain_rev: list[int] = []
        cur = int(foot_j)
        visited: set[int] = set()
        while 0 <= cur < len(parents) and cur not in visited:
            visited.add(cur)
            if cur >= n_base and bool(rev[cur]):
                chain_rev.append(cur)
            nxt = int(parents[cur])
            if nxt == cur or nxt < 0:
                break
            cur = nxt
        chain_rev.reverse()
        if len(chain_rev) < 5:
            continue
        # 6+ joint chains (standard 6-DoF leg, or waist + 6-DoF leg) select the first 3 of
        # the last 6 revolute joints; 5-joint chains (5-DoF leg or proximal ankle link such
        # as Unitree H2's ankle_roll_link) select the 3 hip joints at chain_rev[:3].
        j1, j2, j3 = (
            (chain_rev[-6], chain_rev[-5], chain_rev[-4])
            if len(chain_rev) >= 6
            else (chain_rev[0], chain_rev[1], chain_rev[2])
        )
        act_mid = int(j2 - n_base)
        if act_mid < 0 or act_mid in seen_mid:
            continue

        u1 = tfs[j1, :3, :3] @ axes[j1]
        u2 = tfs[j2, :3, :3] @ axes[j2]
        u3 = tfs[j3, :3, :3] @ axes[j3]
        n1, n2, n3 = np.linalg.norm(u1), np.linalg.norm(u2), np.linalg.norm(u3)
        if n1 < 1e-8 or n2 < 1e-8 or n3 < 1e-8:
            continue
        u1, u2, u3 = u1 / n1, u2 / n2, u3 / n3
        if abs(float(np.dot(u1, u2))) > 0.1 or abs(float(np.dot(u2, u3))) > 0.1:
            continue

        v1 = u1 - float(np.dot(u1, u2)) * u2
        v3 = u3 - float(np.dot(u3, u2)) * u2
        nv1, nv3 = np.linalg.norm(v1), np.linalg.norm(v3)
        if nv1 < 1e-8 or nv3 < 1e-8:
            continue
        v1, v3 = v1 / nv1, v3 / nv3

        # Angle delta_theta about u2 that rotates v3 onto +v1; singularities at phi and phi ± pi.
        phi = math.atan2(float(np.dot(u2, np.cross(v3, v1))), float(np.dot(v3, v1)))
        if abs(phi) < 1e-6 or abs(abs(phi) - math.pi) < 1e-6:
            continue
        if phi > 0.0:
            lo_sing = phi - math.pi
            hi_sing = phi
        else:
            lo_sing = phi
            hi_sing = phi + math.pi

        q0_mid = float(q0[nq_float + act_mid]) if nq_float + act_mid < len(q0) else 0.0
        lo = q0_mid + lo_sing + margin
        hi = q0_mid + hi_sing - margin
        if lo < hi:
            seen_mid.add(act_mid)
            out.append((act_mid, lo, hi))
    return out


def _build_mode_bundle(
    frax_model: Any,
    geom: TeleopRobotGeometry,
    mode: TrackingMode,
    cfg: TeleopLocomotionConfig,
    *,
    locked_frax_joints: tuple[int, ...] = (),
) -> _CompiledModeBundle:
    """Build and AOT-compile a dynamic-``dt`` single-step solver for ``mode``."""
    from hhtools.retarget.frax_backend._jax_env import import_frax

    import_frax()

    import elastiqp
    import jax
    import jax.numpy as jnp
    from frax.ik import DEFAULT_PENALTY, DiffIKSolver, FrameTask
    from frax.ik.constraints import InequalityConstraint
    from frax.ik.tasks import Task
    from frax.utils.spatial_utils import offset_transforms_and_jacobians

    robot = frax_model.robot
    slot_spec = _MODE_SLOT_WEIGHTS[mode]
    slots: list[str] = []
    joint_idxs: list[int] = []
    offsets: list[NDArray[np.float64]] = []
    base_pos_w: list[float] = []
    base_rot_w: list[float] = []

    for slot, (pw, rw) in slot_spec.items():
        link = geom.slot_to_link.get(slot)
        if not link or link not in frax_model.link_frames:
            continue
        j_idx, T_j_link = frax_model.link_frames[link]
        local_off = geom.slot_local_offsets.get(slot, np.eye(4, dtype=np.float64))
        slots.append(slot)
        joint_idxs.append(int(j_idx))
        offsets.append(
            np.asarray(T_j_link, dtype=np.float64) @ np.asarray(local_off, dtype=np.float64)
        )
        base_pos_w.append(float(pw))
        base_rot_w.append(float(rw))

    if not slots:
        raise ValueError(
            f"robot {geom.preset_name!r} has no mapped IK links for teleop mode {mode!r}"
        )

    n_slots = len(slots)
    joints_arr = np.asarray(joint_idxs, dtype=np.int32)
    offsets_arr = np.asarray(offsets, dtype=np.float64)
    pos_w_arr = np.asarray(base_pos_w, dtype=np.float64)
    rot_w_arr = np.asarray(base_rot_w, dtype=np.float64)

    @jax.tree_util.register_static
    class _DynamicDtFrameTask(FrameTask):
        """FrameTask with traced ``dt`` gain cap and dynamic per-slot weights."""

        def __init__(
            self,
            rob: Any,
            j_arr: NDArray[np.int32],
            off_arr: NDArray[np.float64],
            kp_pos: float,
            kp_rot: float,
            max_gain_dt: float,
            pelvis_slot_idx: int | None = None,
            root_z_weight_scale: float = 1.0,
        ) -> None:
            super().__init__(
                rob,
                j_arr,
                gain_pos=1.0,
                gain_rot=1.0,
                weight_pos=1.0,
                weight_rot=1.0,
                pos_key="frame_pos",
                rot_key="frame_rmat",
                offsets=off_arr,
            )
            self.kp_pos = float(kp_pos)
            self.kp_rot = float(kp_rot)
            self.max_gain_dt = float(max_gain_dt)
            self._n_slots = int(len(j_arr))
            self._pelvis_z_row = (
                6 * int(pelvis_slot_idx) + 2
                if pelvis_slot_idx is not None and abs(float(root_z_weight_scale) - 1.0) > 1e-12
                else None
            )
            self._root_z_weight_scale = float(root_z_weight_scale)

        def linearize_with_fk(self, tfs, Jv, Jw, ref):
            tfs_j = tfs[self.joints]
            Jv_j = Jv[self.joints]
            Jw_j = Jw[self.joints]
            if self.offsets is not None:
                tfs_j, Jv_j, Jw_j = offset_transforms_and_jacobians(tfs_j, Jv_j, Jw_j, self.offsets)
            J, v_unit, _ = self._pose_rows(tfs_j, jnp.concatenate([Jv_j, Jw_j], axis=1), ref)
            dt = ref["dt"]
            g_pos = jnp.minimum(self.kp_pos, self.max_gain_dt / dt)
            g_rot = jnp.minimum(self.kp_rot, self.max_gain_dt / dt)
            # FRAX _PoseTask._pose_rows interleaves [pos(3), rot(3)] PER TRACKER!
            g_slot = jnp.array([g_pos, g_pos, g_pos, g_rot, g_rot, g_rot], dtype=tfs.dtype)
            v_des = v_unit * jnp.tile(g_slot, self._n_slots)
            w_pos_3 = jnp.repeat(ref["w_pos"][:, None], 3, axis=1)
            w_rot_3 = jnp.repeat(ref["w_rot"][:, None], 3, axis=1)
            w_all = jnp.concatenate([w_pos_3, w_rot_3], axis=1).reshape(-1)
            if self._pelvis_z_row is not None:
                w_all = w_all.at[self._pelvis_z_row].multiply(self._root_z_weight_scale)
            return J, v_des, w_all

        def linearize(self, q, ref):
            tfs = self.robot.joint_to_world_transforms(q)
            Jv, Jw = self.robot._joint_jacobians(tfs)
            return self.linearize_with_fk(tfs, Jv, Jw, ref)

    pelvis_slot_idx = slots.index("pelvis") if "pelvis" in slots else None
    primary_task = _DynamicDtFrameTask(
        robot,
        joints_arr,
        offsets_arr,
        kp_pos=cfg.kp_pos,
        kp_rot=cfg.kp_rot,
        max_gain_dt=cfg.max_gain_dt,
        pelvis_slot_idx=pelvis_slot_idx,
        root_z_weight_scale=cfg.root_z_weight_scale,
    )

    # Identify locked joints (frozen_joints + optional hand_locked_frax_joints).
    locked_set = set(int(i) for i in getattr(frax_model, "frozen_joints", ()))
    locked_set.update(int(i) for i in locked_frax_joints)
    nv_float = int(robot.nv_floating)
    nq_float = int(robot.nq_floating)
    n_act = int(robot.nv) - nv_float
    act_q_idxs = np.arange(nq_float, int(robot.nq), dtype=np.int32)
    q_nom_act = np.asarray(robot.default_configuration[act_q_idxs], dtype=np.float64)

    @jax.tree_util.register_static
    class NullspacePostureTask(Task):
        """Nullspace-projected posture regularization task.

        Projects the desired neutral-posture velocity ``v_post = -g * (q_act - q_nom)`` into the
        damped right nullspace of the weighted active primary task Jacobian ``J_p`` via a compact
        ``(m, m)`` linear solve before submitting it as a low-weight task in the shared QP, so
        posture targets do not directly oppose tracked VR / mocap task velocities.
        """

        def __init__(
            self,
            rob: Any,
            p_task: Any,
            q_nom: NDArray[np.float64],
            gain: float,
            weight: float,
            damping: float,
            max_gain_dt: float,
        ) -> None:
            self.robot = rob
            self.primary_task = p_task
            self.q_nom = np.asarray(q_nom, dtype=np.float64)
            self.act_v = np.arange(rob.nv_floating, rob.nv, dtype=np.int32)
            self.act_q = np.arange(rob.nq_floating, rob.nq, dtype=np.int32)
            self.J = np.eye(rob.nv, dtype=np.float64)[self.act_v]
            self.num_rows = int(len(self.act_v))
            self.gain = float(gain)
            self.weight = np.full(self.num_rows, float(weight), dtype=np.float64)
            self.damping2 = float(damping) * float(damping)
            self.max_gain_dt = float(max_gain_dt)

        def linearize_with_primary(self, q, ref, J_p, w_p):
            dt = ref["dt"]
            g_eff = jnp.minimum(self.gain, self.max_gain_dt / dt)
            v_post_act = -g_eff * (q[self.act_q] - self.q_nom)
            v_full = jnp.zeros((self.robot.nv,), dtype=q.dtype).at[self.act_v].set(v_post_act)

            # Active binary/soft mask (normalised so zero-weight dropped trackers release rows).
            w_scale = jnp.where(w_p > 1e-6, jnp.minimum(w_p, 1.0), 0.0)
            Jw = J_p * w_scale[:, None]
            m = Jw.shape[0]
            A = Jw @ Jw.T + self.damping2 * jnp.eye(m, dtype=q.dtype)
            y = jnp.linalg.solve(A, Jw @ v_full)
            v_null = v_full - Jw.T @ y
            return self.J, v_null[self.act_v], jnp.asarray(self.weight, dtype=q.dtype)

        def linearize(self, q, ref):
            J_p, _, w_p = self.primary_task.linearize(q, ref)
            return self.linearize_with_primary(q, ref, J_p, w_p)

    tasks: list[Any] = [primary_task]
    if cfg.nullspace_weight > 0.0 and n_act > 0:
        tasks.append(
            NullspacePostureTask(
                robot,
                primary_task,
                q_nom=q_nom_act,
                gain=cfg.nullspace_gain,
                weight=cfg.nullspace_weight,
                damping=cfg.nullspace_damping,
                max_gain_dt=cfg.max_gain_dt,
            )
        )

    # Joint position, velocity, AND acceleration limits (guaranteed non-empty feasible box!).
    j_lo = np.asarray(robot.actuated_joint_lower_limits, dtype=np.float64).copy()
    j_hi = np.asarray(robot.actuated_joint_upper_limits, dtype=np.float64).copy()
    j_lo = np.where(np.isfinite(j_lo), j_lo, -1e4)
    j_hi = np.where(np.isfinite(j_hi), j_hi, 1e4)
    j_hi = np.maximum(j_hi, j_lo)
    if cfg.hip_gimbal_margin_deg is not None and float(cfg.hip_gimbal_margin_deg) > 0.0:
        foot_j_idxs: list[int] = []
        for foot_slot in ("left_ankle", "right_ankle", "left_foot", "right_foot"):
            link_name = geom.slot_to_link.get(foot_slot)
            if link_name and link_name in frax_model.link_frames:
                foot_j_idxs.append(int(frax_model.link_frames[link_name][0]))
        for k_mid, lo_mid, hi_mid in hip_gimbal_ranges(
            robot, foot_j_idxs, math.radians(float(cfg.hip_gimbal_margin_deg))
        ):
            if 0 <= k_mid < n_act:
                new_lo = max(float(j_lo[k_mid]), lo_mid)
                new_hi = min(float(j_hi[k_mid]), hi_mid)
                if new_lo <= new_hi:
                    j_lo[k_mid] = new_lo
                    j_hi[k_mid] = new_hi
    v_max_act = np.full(n_act, float(cfg.max_joint_velocity), dtype=np.float64)
    a_max_act = np.full(n_act, float(cfg.max_joint_accel), dtype=np.float64)
    for lk in locked_set:
        if 0 <= lk < n_act:
            q_def_i = float(q_nom_act[lk])
            j_lo[lk] = q_def_i
            j_hi[lk] = q_def_i
            v_max_act[lk] = 0.0
            a_max_act[lk] = 0.0

    # Also apply acceleration limits to floating base (6 DoF: linear xyz, angular xyz).
    v_max_root = np.array(
        [
            float(cfg.max_joint_velocity),
            float(cfg.max_joint_velocity),
            float(cfg.max_joint_velocity),
            float(cfg.max_root_angular_speed),
            float(cfg.max_root_angular_speed),
            float(cfg.max_root_angular_speed),
        ],
        dtype=np.float64,
    )
    a_max_root = np.array(
        [
            float(cfg.max_root_linear_accel),
            float(cfg.max_root_linear_accel),
            float(cfg.max_root_linear_accel),
            float(cfg.max_root_angular_accel),
            float(cfg.max_root_angular_accel),
            float(cfg.max_root_angular_accel),
        ],
        dtype=np.float64,
    )

    @jax.tree_util.register_static
    class _JointAccelLimit(InequalityConstraint):
        """Priority-ordered joint position + velocity + discrete acceleration bounds.

        Enforces ``lb <= v <= ub`` for floating base and all actuated joints where:
        * Position limits ``[(q_lo - q)/dt, (q_hi - q)/dt]`` take strict priority,
        * Velocity limits ``[-v_max, +v_max]`` clamp speed,
        * Discrete acceleration bounds ``[v_prev - a_max*dt, v_prev + a_max*dt]`` are
          intersected safely so ``lb <= ub`` holds unconditionally.
        """

        def __init__(
            self,
            rob: Any,
            lo: NDArray[np.float64],
            hi: NDArray[np.float64],
            v_max_r: NDArray[np.float64],
            a_max_r: NDArray[np.float64],
            v_max_a: NDArray[np.float64],
            a_max_a: NDArray[np.float64],
            steps: int,
            penalty: float,
        ) -> None:
            self.robot = rob
            self.nv = int(rob.nv)
            self.nv_float = int(rob.nv_floating)
            self.nq_float = int(rob.nq_floating)
            self.lo = np.asarray(lo, dtype=np.float64)
            self.hi = np.asarray(hi, dtype=np.float64)
            inv_k = 1.0 / float(max(1, int(steps)))
            self.v_max_all = np.concatenate([v_max_r, v_max_a]) * inv_k
            self.a_max_all = np.concatenate([a_max_r, a_max_a]) * inv_k
            eye = np.eye(self.nv, dtype=np.float64)
            self.G = np.vstack([eye, -eye])
            self.num_rows = 2 * self.nv
            self.penalty = float(penalty)
            self.gain = float(cfg.kp_pos)

        def rows(self, q, ref):
            dt = ref["dt"]
            v_prev = ref["v_prev"]
            use_acc = ref["use_acc"]

            q_act = q[self.nq_float :]
            u_pos_act = jnp.clip(
                (self.hi - q_act) / dt,
                -self.v_max_all[self.nv_float :],
                self.v_max_all[self.nv_float :],
            )
            l_pos_act = jnp.clip(
                (self.lo - q_act) / dt,
                -self.v_max_all[self.nv_float :],
                self.v_max_all[self.nv_float :],
            )
            u_pos = jnp.concatenate([self.v_max_all[: self.nv_float], u_pos_act])
            l_pos = jnp.concatenate([-self.v_max_all[: self.nv_float], l_pos_act])

            dv_max = self.a_max_all * dt
            acc_ub = jnp.minimum(u_pos, jnp.maximum(v_prev + dv_max, l_pos))
            acc_lb = jnp.maximum(l_pos, jnp.minimum(v_prev - dv_max, acc_ub))

            ub = jnp.where(use_acc > 0.5, acc_ub, u_pos)
            lb = jnp.where(use_acc > 0.5, acc_lb, l_pos)
            h = jnp.concatenate([ub, -lb], axis=0)
            return jnp.asarray(self.G, dtype=q.dtype), h

    constraints: list[Any] = [
        _JointAccelLimit(
            robot,
            j_lo,
            j_hi,
            v_max_root,
            a_max_root,
            v_max_act,
            a_max_act,
            steps=cfg.steps_per_frame,
            penalty=cfg.penalty,
        )
    ]

    # Dynamic-dt capped-gain wrapper for Phase 1 floor & self-collision CBF constraints.
    @jax.tree_util.register_static
    class _DynamicDtCappedGainConstraint(InequalityConstraint):
        def __init__(self, inner: Any, eta: float) -> None:
            self.robot = inner.robot
            self.inner = inner
            self.num_rows = int(inner.num_rows)
            self.penalty = inner.penalty
            self.base_gain = float(getattr(inner, "gain", 1.0))
            self.eta = float(eta)
            self.gain = self.base_gain

        def _scale_h(self, G, h, ref):
            if self.base_gain <= 0.0:
                return G, h
            dt = ref["dt"]
            eff_gain = jnp.minimum(self.base_gain, self.eta / dt)
            return G, h * (eff_gain / self.base_gain)

        def rows(self, q, ref):
            G, h = self.inner.rows(q, ref)
            return self._scale_h(G, h, ref)

        def rows_with_fk(self, joint_tfs, jv, jw, ref):
            G, h = self.inner.rows_with_fk(joint_tfs, jv, jw, ref)
            return self._scale_h(G, h, ref)

    proxies = getattr(frax_model, "proxies", None)
    floor_active = False
    self_collision_active = False
    if cfg.enable_floor and proxies is not None:
        from hhtools.retarget.frax_backend.constraints import (
            LinkPointFloorConstraint,
            PointFloorConstraint,
        )

        foot_joints: list[int] = []
        foot_pts_list: list[NDArray[np.float64]] = []
        for link, pts in sorted((getattr(proxies, "foot_floor_points", None) or {}).items()):
            frame = frax_model.link_frames.get(link)
            if frame is None or len(pts) == 0:
                continue
            j_idx, T = frame
            pts_j = np.asarray(pts, dtype=np.float64) @ T[:3, :3].T + T[:3, 3]
            foot_joints.extend([int(j_idx)] * len(pts_j))
            foot_pts_list.append(pts_j)
        if foot_pts_list:
            c_floor = PointFloorConstraint(
                robot,
                joint_idx=np.asarray(foot_joints, dtype=np.int64),
                points=np.vstack(foot_pts_list),
                max_rows=None,
                gain=float(cfg.kp_pos),
                penalty=cfg.penalty,
                margin=cfg.floor_margin,
            )
            constraints.append(_DynamicDtCappedGainConstraint(c_floor, cfg.cbf_gain_dt_cap))
            floor_active = True

        body_j_list: list[int] = []
        body_p_list: list[NDArray[np.float64]] = []
        for link, pts in sorted((getattr(proxies, "body_floor_points", None) or {}).items()):
            frame = frax_model.link_frames.get(link)
            if frame is None or len(pts) == 0:
                continue
            j_idx, T = frame
            pts_j = np.asarray(pts, dtype=np.float64) @ T[:3, :3].T + T[:3, 3]
            body_j_list.append(int(j_idx))
            body_p_list.append(pts_j)
        if body_p_list:
            c_body = LinkPointFloorConstraint(
                robot,
                joint_idx=np.asarray(body_j_list, dtype=np.int64),
                points=body_p_list,
                rows_per_link=4,
                gain=float(cfg.kp_pos),
                penalty=cfg.penalty,
                margin=cfg.floor_margin,
            )
            constraints.append(_DynamicDtCappedGainConstraint(c_body, cfg.cbf_gain_dt_cap))
            floor_active = True

    if cfg.enable_self_collision and proxies is not None:
        from hhtools.retarget.frax_backend.constraints import (
            CapsuleSelfCollision,
            compute_capsule_zero_pose_margins,
        )

        cap_joints: list[int] = []
        cap_p0: list[NDArray[np.float64]] = []
        cap_p1: list[NDArray[np.float64]] = []
        cap_r: list[float] = []
        link_cap_ids: dict[str, list[int]] = {}
        for link, clist in sorted((getattr(proxies, "capsules", None) or {}).items()):
            frame = frax_model.link_frames.get(link)
            if frame is None:
                continue
            j_idx, T = frame
            for cap in clist:
                link_cap_ids.setdefault(link, []).append(len(cap_joints))
                cap_joints.append(int(j_idx))
                cap_p0.append(T[:3, :3] @ np.asarray(cap.p0, dtype=np.float64) + T[:3, 3])
                cap_p1.append(T[:3, :3] @ np.asarray(cap.p1, dtype=np.float64) + T[:3, 3])
                cap_r.append(float(cap.radius))
        pair_idxs: list[tuple[int, int]] = []
        for la, lb in getattr(proxies, "capsule_pairs", ()) or ():
            if la not in link_cap_ids or lb not in link_cap_ids:
                continue
            for ia in link_cap_ids[la]:
                for ib in link_cap_ids[lb]:
                    if cap_joints[ia] != cap_joints[ib]:
                        pair_idxs.append((ia, ib))
        if pair_idxs:
            sc_margin = compute_capsule_zero_pose_margins(
                robot,
                cap_joints,
                cap_p0,
                cap_p1,
                cap_r,
                pair_idxs,
                margin=float(cfg.self_collision_margin),
            )
            c_self = CapsuleSelfCollision(
                robot,
                joint_idx=cap_joints,
                p0=cap_p0,
                p1=cap_p1,
                radius=cap_r,
                pairs=pair_idxs,
                max_rows=int(cfg.self_collision_max_rows),
                gain=float(cfg.kp_pos),
                penalty=cfg.penalty,
                margin=sc_margin,
            )
            constraints.append(_DynamicDtCappedGainConstraint(c_self, cfg.cbf_gain_dt_cap))
            self_collision_active = True

    @jax.tree_util.register_static
    class _TeleopDiffIKSolver(DiffIKSolver):
        """Real-time DiffIK solver with shared-FK QP assembly, fast QP, and NaN fallback."""

        def __init__(self) -> None:
            super().__init__(
                robot,
                tasks,
                constraints=constraints,
                regularization=cfg.regularization,
                damping=0.0,
                solver_tol=cfg.solver_tol,
                warm_start=True,
            )
            self.vel_damp = float(cfg.velocity_damping)
            self.fast_qp = bool(cfg.fast_qp)

        def _qp(self, q, ref):
            rob = self.robot
            joint_tfs = rob.joint_to_world_transforms(q)
            jv, jw = rob._joint_jacobians(joint_tfs)

            js_list = []
            v_des_list = []
            ws_list = []
            primary_cache: tuple[Any, Any] | None = None
            for task in self.tasks:
                if hasattr(task, "linearize_with_fk"):
                    j_t, v_t, w_t = task.linearize_with_fk(joint_tfs, jv, jw, ref)
                    if task is primary_task:
                        primary_cache = (j_t, w_t)
                elif hasattr(task, "linearize_with_primary") and primary_cache is not None:
                    j_t, v_t, w_t = task.linearize_with_primary(
                        q, ref, primary_cache[0], primary_cache[1]
                    )
                else:
                    j_t, v_t, w_t = task.linearize(q, ref)
                js_list.append(j_t)
                v_des_list.append(v_t)
                ws_list.append(w_t)

            w = jnp.concatenate(ws_list)
            wj = w[:, None] * jnp.concatenate(js_list)
            w_v_des = w * jnp.concatenate(v_des_list)
            task_error = jnp.sum(w_v_des**2)
            P = wj.T @ wj + jnp.diag(self.regularization + self.damping * task_error)
            c = -w_v_des @ wj

            gs_list = [jnp.zeros((0, rob.nv), dtype=P.dtype)]
            hs_list = [jnp.zeros((0,), dtype=P.dtype)]
            for con in self.inequalities:
                inner = getattr(con, "inner", con)
                if hasattr(con, "rows_with_fk") and hasattr(inner, "rows_with_fk"):
                    g_c, h_c = con.rows_with_fk(joint_tfs, jv, jw, ref)
                else:
                    g_c, h_c = con.rows(q, ref)
                gs_list.append(g_c)
                hs_list.append(h_c)
            G = jnp.concatenate(gs_list)
            h = jnp.concatenate(hs_list)
            cost = task_error + jnp.maximum(-h, 0.0) @ self.penalty

            A = b = None
            if self.equalities:
                as_list = []
                bs_list = []
                for con in self.equalities:
                    inner = getattr(con, "inner", con)
                    if hasattr(con, "rows_with_fk") and hasattr(inner, "rows_with_fk"):
                        a_c, b_c = con.rows_with_fk(joint_tfs, jv, jw, ref)
                    else:
                        a_c, b_c = con.rows(q, ref)
                    as_list.append(a_c)
                    bs_list.append(b_c)
                A = jnp.concatenate(as_list)
                b = jnp.concatenate(bs_list)
                cost = cost + DEFAULT_PENALTY * jnp.sum(jnp.abs(b))

            if self.vel_damp > 0.0:
                use_acc = ref["use_acc"]
                dt = ref["dt"]
                # Normalize velocity-smoothing term for dt so smoothing time constant stays consistent.
                w_v = jnp.where(use_acc > 0.5, self.vel_damp * (1.0 / (60.0 * dt)), 0.0)
                v_prev = ref["v_prev"]
                P = P + w_v * jnp.eye(rob.nv, dtype=P.dtype)
                c = c - w_v * v_prev
            return P, c, G, h, A, b, cost

        def solve_safe(self, q, ref, ws):
            P, c, G, h, A, b, cost = self._qp(q, ref)
            qp_ok = (
                jnp.all(jnp.isfinite(q))
                & jnp.all(jnp.isfinite(P))
                & jnp.all(jnp.isfinite(c))
                & jnp.all(jnp.isfinite(G))
                & jnp.all(jnp.isfinite(h))
            )
            if A is not None:
                qp_ok = qp_ok & jnp.all(jnp.isfinite(A)) & jnp.all(jnp.isfinite(b))

            eye_nv = jnp.eye(self.robot.nv, dtype=P.dtype)
            P_s = jnp.where(qp_ok, P, eye_nv)
            c_s = jnp.where(qp_ok, c, jnp.zeros_like(c))
            G_s = jnp.where(qp_ok, G, jnp.zeros_like(G))
            h_s = jnp.where(qp_ok, h, jnp.ones_like(h))
            A_s = None if A is None else jnp.where(qp_ok, A, jnp.zeros_like(A))
            b_s = None if b is None else jnp.where(qp_ok, b, jnp.zeros_like(b))

            zero_ws = (
                jnp.zeros((self.robot.nv,), dtype=q.dtype),
                jnp.zeros((self.n_eq,), dtype=q.dtype),
                jnp.zeros((self.n_ineq,), dtype=q.dtype),
            )
            ws_ok = (
                qp_ok
                & jnp.all(jnp.isfinite(ws[0]))
                & jnp.all(jnp.isfinite(ws[1]))
                & jnp.all(jnp.isfinite(ws[2]))
            )
            ws_in = jax.tree.map(lambda a, z: jnp.where(ws_ok, a, z), ws, zero_ws)

            prim_max_iter = int(cfg.qp_max_iter)
            # Give cold-start Ruiz retry 2x budget on normal configs so a coupled floor +
            # self-collision transition frame converges and restores a valid warm start instead
            # of latching into repeated zero-warm-start stalls; keep tiny test budgets (< 8) exact.
            cold_max_iter = prim_max_iter if prim_max_iter < 8 else 2 * prim_max_iter
            max_unconv_slack = float(cfg.max_unconverged_slack)
            use_fast = self.fast_qp
            prim_ruiz = not use_fast
            eff_kappa = 0.0 if use_fast else 1e-3

            res1 = elastiqp.jax.solve(
                P_s,
                c_s,
                G_s,
                h_s,
                penalty=self.penalty,
                A=A_s,
                b=b_s,
                eps_abs=self.solver_tol,
                max_iter=int(cfg.qp_max_iter),
                ruiz=prim_ruiz,
                target_kappa=eff_kappa,
                warm_start=ws_in,
            )
            sol1_ok = (
                qp_ok
                & jnp.all(jnp.isfinite(res1.x))
                & jnp.all(jnp.isfinite(res1.y))
                & jnp.all(jnp.isfinite(res1.z))
            )
            conv1 = (res1.converged != 0) & sol1_ok

            # If a warm-started (or ruiz=False) solve stalls, retry once from a clean cold start
            # with ruiz=True (warm_start=None -> warm=False). Skipped on converged steady steps.
            def _keep_first(_):
                return (
                    res1.x,
                    res1.y,
                    res1.z,
                    conv1,
                    res1.iters.astype(jnp.int32),
                    sol1_ok,
                    jnp.asarray(False),
                )

            def _cold_retry(_):
                res2 = elastiqp.jax.solve(
                    P_s,
                    c_s,
                    G_s,
                    h_s,
                    penalty=self.penalty,
                    A=A_s,
                    b=b_s,
                    eps_abs=self.solver_tol,
                    max_iter=cold_max_iter,
                    ruiz=True,
                    target_kappa=eff_kappa,
                    warm_start=None,
                )
                sol2_ok = (
                    qp_ok
                    & jnp.all(jnp.isfinite(res2.x))
                    & jnp.all(jnp.isfinite(res2.y))
                    & jnp.all(jnp.isfinite(res2.z))
                )
                conv2 = (res2.converged != 0) & sol2_ok
                # Pick whichever finite iterate has smaller constraint violation if both stall.
                sl1 = (
                    jnp.where(sol1_ok, jnp.max(jnp.maximum(G_s @ res1.x - h_s, 0.0)), jnp.inf)
                    if self.n_ineq > 0
                    else jnp.asarray(0.0, dtype=q.dtype)
                )
                sl2 = (
                    jnp.where(sol2_ok, jnp.max(jnp.maximum(G_s @ res2.x - h_s, 0.0)), jnp.inf)
                    if self.n_ineq > 0
                    else jnp.asarray(0.0, dtype=q.dtype)
                )
                use2 = conv2 | (sol2_ok & ((~sol1_ok) | (sl2 <= sl1)))
                rx = jnp.where(use2, res2.x, res1.x)
                ry = jnp.where(use2, res2.y, res1.y)
                rz = jnp.where(use2, res2.z, res1.z)
                sok = jnp.where(use2, sol2_ok, sol1_ok)
                return (
                    rx,
                    ry,
                    rz,
                    conv2,
                    (res1.iters + res2.iters).astype(jnp.int32),
                    sok,
                    jnp.asarray(use_fast),
                )

            v, res_y, res_z, conv_ok, iters_used, sol_ok, ruiz_fb = jax.lax.cond(
                conv1 | (~qp_ok),
                _keep_first,
                _cold_retry,
                operand=None,
            )
            max_slack = (
                jnp.where(sol_ok, jnp.max(jnp.maximum(G_s @ v - h_s, 0.0)), 0.0)
                if self.n_ineq > 0
                else jnp.asarray(0.0, dtype=q.dtype)
            )
            # Reject grossly infeasible unconverged iterates rather than integrating stalled vel.
            slack_rejected = sol_ok & (~conv_ok) & (max_slack > max_unconv_slack)
            step_safe = sol_ok & (~slack_rejected)
            v_out = jnp.where(step_safe, v, jnp.zeros_like(v))
            # NEVER carry a non-converged dual warm start into the next frame (prevents latch-up).
            ws_out = jax.tree.map(
                lambda a, z: jnp.where(conv_ok, a, z),
                (v, res_y, res_z),
                zero_ws,
            )
            return (
                v_out,
                ws_out,
                conv_ok,
                iters_used,
                max_slack,
                ~sol_ok,
                slack_rejected,
                ruiz_fb,
            )

    solver = _TeleopDiffIKSolver()
    q_default = jnp.asarray(robot.default_configuration, dtype=jnp.float64)
    zero_v = jnp.zeros((robot.nv,), dtype=jnp.float64)
    zero_ws_init = (
        jnp.zeros((robot.nv,), dtype=jnp.float64),
        jnp.zeros((solver.n_eq,), dtype=jnp.float64),
        jnp.zeros((solver.n_ineq,), dtype=jnp.float64),
    )

    k_steps = int(cfg.steps_per_frame)

    def _init_fn(ref):
        # Run 24 quick damped convergence steps from default pose (no acceleration cap) to snap
        # cleanly to the first streaming frame without a slow ramp-in artifact.
        q0 = jnp.where(jnp.all(jnp.isfinite(ref["q_init"])), ref["q_init"], q_default)
        ref_init = dict(ref)
        ref_init["use_acc"] = jnp.asarray(0.0, dtype=jnp.float64)
        ref_init["v_prev"] = zero_v
        ref_init["dt"] = jnp.asarray(1.0 / max(cfg.nominal_fps, 30.0), dtype=jnp.float64)

        def _body(_i, carry):
            q_c, ws_c, conv_c, it_c, sl_c, fb_c, sr_c, rf_c = carry
            v_s, ws_n, conv_n, it_n, sl_n, fb_n, sr_n, rf_n = solver.solve_safe(q_c, ref_init, ws_c)
            q_n = robot.integrate(q_c, v_s, ref_init["dt"])
            nf_n = fb_n | (~jnp.all(jnp.isfinite(q_n)))
            ok = (~nf_n) & (~sr_n)
            q_out = jnp.where(ok, q_n, q_c)
            ws_out = jax.tree.map(
                lambda a, b, _keep=ok & conv_n: jnp.where(_keep, a, b),
                ws_n,
                zero_ws_init,
            )
            return (q_out, ws_out, conv_n & ok, it_n, sl_n, fb_c | nf_n, sr_c | sr_n, rf_c | rf_n)

        q_f, ws_f, conv_f, it_f, sl_f, fb_f, sr_f, rf_f = jax.lax.fori_loop(
            0,
            24,
            _body,
            (
                q0,
                zero_ws_init,
                jnp.asarray(True),
                jnp.asarray(0, dtype=jnp.int32),
                jnp.asarray(0.0, dtype=jnp.float64),
                jnp.asarray(False),
                jnp.asarray(False),
                jnp.asarray(False),
            ),
        )
        return (q_f, zero_v, ws_f), (conv_f, it_f, sl_f, fb_f, sr_f, rf_f)

    def _step_fn(state, ref):
        q_cur, v_prev, ws_cur = state
        dt = ref["dt"]
        q_work = q_cur
        ws_work = ws_cur
        v_sum = zero_v
        conv_all = jnp.asarray(True)
        iters_tot = jnp.asarray(0, dtype=jnp.int32)
        max_sl = jnp.asarray(0.0, dtype=jnp.float64)
        any_fb = jnp.asarray(False)
        any_sr = jnp.asarray(False)
        any_rf = jnp.asarray(False)

        for _ in range(k_steps):
            ref_k = dict(ref)
            ref_k["v_prev"] = v_prev / float(k_steps)
            ref_k["use_acc"] = jnp.asarray(1.0, dtype=jnp.float64)
            v_k, ws_n, conv_k, it_k, sl_k, fb_k, sr_k, rf_k = solver.solve_safe(
                q_work, ref_k, ws_work
            )
            q_next = robot.integrate(q_work, v_k, dt)
            nf_k = fb_k | (~jnp.all(jnp.isfinite(q_next)))
            ok = (~nf_k) & (~sr_k)
            q_work = jnp.where(ok, q_next, q_work)
            ws_work = jax.tree.map(
                lambda a, b, _keep=ok & conv_k: jnp.where(_keep, a, b),
                ws_n,
                zero_ws_init,
            )
            v_sum = v_sum + jnp.where(ok, v_k, zero_v)
            conv_all = conv_all & conv_k & ok
            iters_tot = iters_tot + it_k
            max_sl = jnp.maximum(max_sl, sl_k)
            any_fb = any_fb | nf_k
            any_sr = any_sr | sr_k
            any_rf = any_rf | rf_k

        v_next = jnp.where(any_fb | any_sr, zero_v, v_sum)
        return (q_work, v_next, ws_work), (conv_all, iters_tot, max_sl, any_fb, any_sr, any_rf)

    example_ref = {
        "frame_pos": jnp.zeros((n_slots, 3), dtype=jnp.float64),
        "frame_rmat": jnp.broadcast_to(jnp.eye(3, dtype=jnp.float64), (n_slots, 3, 3)),
        "w_pos": jnp.asarray(pos_w_arr, dtype=jnp.float64),
        "w_rot": jnp.asarray(rot_w_arr, dtype=jnp.float64),
        "dt": jnp.asarray(1.0 / max(cfg.nominal_fps, 30.0), dtype=jnp.float64),
        "v_prev": zero_v,
        "use_acc": jnp.asarray(1.0, dtype=jnp.float64),
        "q_init": q_default,
    }
    example_state = (q_default, zero_v, zero_ws_init)

    t0 = time.perf_counter()
    compiled_init = jax.jit(_init_fn).lower(example_ref).compile()
    compiled_step = jax.jit(_step_fn).lower(example_state, example_ref).compile()
    compile_ms = (time.perf_counter() - t0) * 1000.0

    rest_pos_buf = np.zeros((n_slots, 3), dtype=np.float64)
    rest_rmat_buf = np.zeros((n_slots, 3, 3), dtype=np.float64)
    for i, slot in enumerate(slots):
        rp = geom.slot_rest_pos.get(slot)
        if rp is not None:
            rest_pos_buf[i] = rp
        rq = geom.slot_rest_rot_xyzw.get(slot)
        rest_rmat_buf[i] = (
            quat_to_rotmat_xyzw(rq) if rq is not None else np.eye(3, dtype=np.float64)
        )
    q_default_np = np.asarray(robot.default_configuration, dtype=np.float64).copy()

    return _CompiledModeBundle(
        mode=mode,
        slots=tuple(slots),
        base_pos_w=pos_w_arr,
        base_rot_w=rot_w_arr,
        compiled_init=compiled_init,
        compiled_step=compiled_step,
        compile_ms=compile_ms,
        floor_active=floor_active,
        self_collision_active=self_collision_active,
        primary_task=primary_task,
        pos_buf=np.zeros((n_slots, 3), dtype=np.float64),
        rmat_buf=np.broadcast_to(np.eye(3, dtype=np.float64), (n_slots, 3, 3)).copy(),
        w_pos_buf=np.zeros((n_slots,), dtype=np.float64),
        w_rot_buf=np.zeros((n_slots,), dtype=np.float64),
        rest_pos_buf=rest_pos_buf,
        rest_rmat_buf=rest_rmat_buf,
        q_default_buf=q_default_np,
        q_init_buf=q_default_np.copy(),
        zero_v_buf=np.zeros((int(robot.nv),), dtype=np.float64),
    )


class TeleopLocomotionSolver:
    """Strict-causal 3-mode (``full`` / ``five_point`` / ``four_point``) locomotion solver.

    Call :meth:`warmup` before real-time streaming to AOT-compile the active (or all)
    modes and guarantee zero recompilations during :meth:`step`.
    """

    def __init__(
        self,
        robot_model: URDFRobotModel,
        config: TeleopLocomotionConfig | None = None,
        *,
        locked_hand_joints: Sequence[str] = (),
        frax_model: Any | None = None,
    ) -> None:
        self.robot_model = robot_model
        self.config = config or TeleopLocomotionConfig()
        self._locked_hand_joint_names = tuple(str(n) for n in locked_hand_joints)
        self._frax_model: Any | None = frax_model
        self._locked_frax_joints: tuple[int, ...] = ()
        self._geometry: TeleopRobotGeometry | None = None
        self._bundles: dict[TrackingMode, _CompiledModeBundle] = {}
        self._state: Any | None = None
        self._state_mode: TrackingMode | None = None
        self._active_mode: TrackingMode = self.config.mode
        self._compile_count: int = 0
        self._step_count: int = 0
        self._scale_ratio: float = 1.0
        self._human_height_est: float | None = self.config.human_height_m
        self._rest_rot_offsets: dict[str, NDArray[np.float64]] = {}
        self._init_heading_yaw: float | None = None
        self._stance_anchor_xy: dict[str, NDArray[np.float64]] = {}
        self._gc_frozen: bool = False
        self._proxy_error: str | None = None
        self._floor_active: bool = False
        self._self_collision_active: bool = False

    @property
    def geometry(self) -> TeleopRobotGeometry:
        if self._geometry is None:
            self._ensure_model()
        assert self._geometry is not None
        return self._geometry

    @property
    def frax_model(self) -> Any:
        self._ensure_model()
        return self._frax_model

    @property
    def dof_names(self) -> tuple[str, ...]:
        self._ensure_model()
        return tuple(self._frax_model.dof_names)

    @property
    def compile_count(self) -> int:
        return int(self._compile_count)

    @property
    def step_count(self) -> int:
        return int(self._step_count)

    @property
    def mode(self) -> TrackingMode:
        return self._active_mode

    @property
    def warmed_modes(self) -> tuple[TrackingMode, ...]:
        """Tracking modes already AOT-compiled in this solver instance."""
        return tuple(self._bundles.keys())

    @property
    def floor_active(self) -> bool:
        return bool(self._floor_active)

    @property
    def self_collision_active(self) -> bool:
        return bool(self._self_collision_active)

    @property
    def degraded_reasons(self) -> tuple[str, ...]:
        reasons: list[str] = []
        if self._proxy_error:
            reasons.append(f"proxy_build_failed: {self._proxy_error}")
        if self.config.enable_floor and not self._floor_active and self._bundles:
            reasons.append("floor_constraint_unavailable")
        if self.config.enable_self_collision and not self._self_collision_active and self._bundles:
            reasons.append("self_collision_constraint_unavailable")
        return tuple(reasons)

    def _ensure_model(self) -> None:
        if self._frax_model is None:
            from hhtools.retarget.frax_backend.model import build_frax_robot_model

            proxies = None
            if self.config.enable_floor or self.config.enable_self_collision:
                try:
                    from hhtools.retarget.frax_backend.proxies import build_robot_geometry_proxies

                    proxies = build_robot_geometry_proxies(self.robot_model)
                    self._proxy_error = None
                except Exception as exc:  # noqa: BLE001
                    self._proxy_error = str(exc)
                    _log.warning(
                        "teleop proxy build failed for %r (%s); continuing with degraded constraints",
                        self.robot_model.preset.name,
                        exc,
                    )
            self._frax_model = build_frax_robot_model(
                self.robot_model,
                proxies=proxies,
            )
        if self._geometry is None:
            sole_z_exact: float | None = None
            proxies_obj = getattr(self._frax_model, "proxies", None)
            if proxies_obj is not None and getattr(proxies_obj, "foot_floor_points", None):
                tfs = zero_pose_link_transforms(self.robot_model.preset.urdf_path)
                min_z = math.inf
                for lname, pts in proxies_obj.foot_floor_points.items():
                    mat = tfs.get(lname)
                    if mat is not None and len(pts) > 0:
                        pts_arr = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
                        world_z = pts_arr @ mat[2, :3] + mat[2, 3]
                        min_z = min(min_z, float(np.min(world_z)))
                if math.isfinite(min_z):
                    sole_z_exact = min_z
            self._geometry = extract_teleop_robot_geometry(
                self.robot_model,
                sole_z_override=sole_z_exact,
            )
        if self._locked_hand_joint_names and not self._locked_frax_joints:
            name_to_idx = {
                str(n): int(idx)
                for n, idx in zip(
                    self._frax_model.dof_names, self._frax_model.dof_to_frax, strict=False
                )
            }
            self._locked_frax_joints = tuple(
                sorted({name_to_idx[n] for n in self._locked_hand_joint_names if n in name_to_idx})
            )

    def _get_bundle(
        self,
        mode: TrackingMode,
        *,
        allow_lazy_compile: bool = True,
    ) -> _CompiledModeBundle:
        self._ensure_model()
        bundle = self._bundles.get(mode)
        if bundle is None:
            if not allow_lazy_compile:
                warmed = list(self._bundles.keys())
                raise ValueError(
                    f"mode {mode!r} is not warmed for this session (warmed modes: {warmed}); "
                    "reconfigure with warmup_modes including this mode"
                )
            bundle = _build_mode_bundle(
                self._frax_model,
                self.geometry,
                mode,
                self.config,
                locked_frax_joints=self._locked_frax_joints,
            )
            self._bundles[mode] = bundle
            self._compile_count += 1
        self._floor_active = bool(bundle.floor_active)
        self._self_collision_active = bool(bundle.self_collision_active)
        return bundle

    def warmup(
        self,
        modes: TrackingMode | Sequence[TrackingMode] | Literal["all"] | None = None,
        *,
        freeze_gc: bool = False,
        warmup_steps: int = 3,
    ) -> dict[str, Any]:
        """AOT-compile and warm up the selected mode(s) so steady-state steps never recompile."""
        if modes is None:
            target_modes: tuple[TrackingMode, ...] = (self._active_mode,)
        elif modes == "all":
            target_modes = VALID_TRACKING_MODES
        elif isinstance(modes, str):
            target_modes = (modes,)  # type: ignore[assignment]
        else:
            target_modes = tuple(modes)

        compiled_ms: dict[str, float] = {}
        dt_nom = 1.0 / max(float(self.config.nominal_fps), 30.0)
        geom = self.geometry

        for m in target_modes:
            if m not in VALID_TRACKING_MODES:
                raise ValueError(f"unsupported teleop mode {m!r}")
            bundle = self._get_bundle(m)
            compiled_ms[m] = round(bundle.compile_ms, 2)
            # Execute init + N warm steps using zero-pose rest poses to warm CPU caches / XLA pools.
            rest_obs = {
                s: ConditionedTrackerState(
                    name=s,
                    pos=geom.slot_rest_pos[s].copy(),
                    quat_xyzw=geom.slot_rest_rot_xyzw[s].copy(),
                    weight_scale=1.0,
                    observed=True,
                )
                for s in bundle.slots
                if s in geom.slot_rest_pos
            }
            prev_mode = self._active_mode
            self._active_mode = m
            self.reset()
            for _ in range(max(1, int(warmup_steps))):
                self.step(rest_obs, dt_nom)
            self.reset()
            self._active_mode = prev_mode

        if freeze_gc and not self._gc_frozen:
            gc.collect()
            gc.freeze()
            self._gc_frozen = True

        return {
            "modes": list(target_modes),
            "compile_ms": compiled_ms,
            "compile_count": self._compile_count,
            "gc_frozen": self._gc_frozen,
            "floor_active": self._floor_active,
            "self_collision_active": self._self_collision_active,
            "degraded_reasons": list(self.degraded_reasons),
        }

    def set_mode(self, mode: TrackingMode, *, reset_state: bool = False) -> None:
        if mode not in VALID_TRACKING_MODES:
            raise ValueError(f"unsupported teleop mode {mode!r}")
        self._active_mode = mode
        if reset_state:
            self.reset()

    def reset(self) -> None:
        """Reset solver carry state and online calibration buffers."""
        self._state = None
        self._state_mode = None
        self._step_count = 0
        self._rest_rot_offsets.clear()
        self._init_heading_yaw = None
        self._stance_anchor_xy.clear()
        self._human_height_est = self.config.human_height_m
        self._scale_ratio = 1.0

    def _estimate_horizontal_yaw(
        self,
        poses: Mapping[str, ConditionedTrackerState],
    ) -> float | None:
        """Infer initial facing azimuth (yaw around +Z) from observed left/right tracker pairs."""
        for l_slot, r_slot in (
            ("left_shoulder", "right_shoulder"),
            ("left_hip", "right_hip"),
            ("left_wrist", "right_wrist"),
            ("left_ankle", "right_ankle"),
        ):
            ls = poses.get(l_slot)
            rs = poses.get(r_slot)
            if (
                ls is not None
                and rs is not None
                and ls.observed
                and rs.observed
                and ls.weight_scale > 0.5
                and rs.weight_scale > 0.5
            ):
                lr = np.asarray(ls.pos, dtype=np.float64).reshape(3) - np.asarray(
                    rs.pos, dtype=np.float64
                ).reshape(3)
                # Right-handed Z-up (+X forward, +Y left): (left - right) x z_hat points forward.
                fwd_x = float(lr[1])
                fwd_y = float(-lr[0])
                if math.hypot(fwd_x, fwd_y) >= 0.10:
                    return math.atan2(fwd_y, fwd_x)
        return None

    def _heading_rest_quat(self, slot: str) -> NDArray[np.float64]:
        geom = self.geometry
        q_rest = geom.slot_rest_rot_xyzw[slot]
        yaw = self._init_heading_yaw or 0.0
        if abs(yaw) <= 1e-9:
            return q_rest
        q_yaw = np.array(
            [0.0, 0.0, math.sin(0.5 * yaw), math.cos(0.5 * yaw)],
            dtype=np.float64,
        )
        q_out, _ = normalize_quat_xyzw(quat_mul_xyzw(q_yaw, q_rest))
        return q_out

    def calibrate(
        self,
        conditioned_poses: Mapping[str, ConditionedTrackerState],
        *,
        human_height_m: float | None = None,
    ) -> dict[str, Any]:
        """Lock rest-pose rotation offsets, heading yaw, and stature scale from a T-pose/standing frame."""
        geom = self.geometry
        self._rest_rot_offsets.clear()
        self._stance_anchor_xy.clear()
        self._human_height_est = self.config.human_height_m
        self._scale_ratio = 1.0
        self._init_heading_yaw = self._estimate_horizontal_yaw(conditioned_poses)
        scale = self._update_scale(conditioned_poses, human_height_m)

        for slot, st in conditioned_poses.items():
            if not st.observed or st.weight_scale <= 1e-6 or slot not in geom.slot_rest_rot_xyzw:
                continue
            q_in, ok = normalize_quat_xyzw(st.quat_xyzw)
            if not ok:
                continue
            q_rest_h = self._heading_rest_quat(slot)
            self._rest_rot_offsets[slot] = quat_mul_xyzw(quat_inv_xyzw(q_in), q_rest_h)

        return {
            "calibrated_slots": sorted(self._rest_rot_offsets.keys()),
            "scale_ratio": round(float(scale), 4),
            "human_height_m": (
                None if self._human_height_est is None else round(float(self._human_height_est), 4)
            ),
            "heading_yaw_rad": round(float(self._init_heading_yaw or 0.0), 4),
        }

    def _update_scale(
        self,
        poses: Mapping[str, ConditionedTrackerState],
        human_height_override: float | None,
    ) -> float:
        geom = self.geometry
        if not self.config.scale_to_robot:
            self._scale_ratio = 1.0
            return 1.0
        if human_height_override is not None and math.isfinite(float(human_height_override)):
            h_m = max(0.5, float(human_height_override))
            self._human_height_est = h_m
            self._scale_ratio = float(min(max(geom.standing_height_m / h_m, 0.45), 2.2))
            return self._scale_ratio
        if self._human_height_est is not None:
            self._scale_ratio = float(
                min(max(geom.standing_height_m / max(self._human_height_est, 0.5), 0.45), 2.2)
            )
            return self._scale_ratio
        # Infer human standing height causally once from first observed head/ankle or pelvis pose.
        head_st = poses.get("head")
        if head_st is not None and head_st.observed and head_st.weight_scale > 0.5:
            foot_zs = [
                float(poses[k].pos[2])
                for k in ("left_ankle", "right_ankle", "left_foot", "right_foot")
                if k in poses and poses[k].observed and poses[k].weight_scale > 0.5
            ]
            floor_ref = min(foot_zs) - 0.05 if foot_zs else 0.0
            h_est = float(head_st.pos[2]) - floor_ref
            if 0.85 <= h_est <= 2.30:
                self._human_height_est = h_est
                self._scale_ratio = float(min(max(geom.standing_height_m / h_est, 0.45), 2.2))
                return self._scale_ratio
        pelvis_st = poses.get("pelvis")
        if pelvis_st is not None and pelvis_st.observed and pelvis_st.weight_scale > 0.5:
            pz = float(pelvis_st.pos[2])
            if 0.45 <= pz <= 1.35:
                # Lock an equivalent standing height so late-arriving trackers never jump scale.
                self._human_height_est = pz * (
                    geom.standing_height_m / max(geom.pelvis_height_m, 0.35)
                )
                self._scale_ratio = float(min(max(geom.pelvis_height_m / pz, 0.45), 2.2))
                return self._scale_ratio
        return self._scale_ratio

    def _prepare_ref(
        self,
        bundle: _CompiledModeBundle,
        conditioned: Mapping[str, ConditionedTrackerState],
        dt_eff: float,
        human_height_override: float | None,
    ) -> tuple[dict[str, Any], tuple[str, ...], tuple[str, ...]]:
        geom = self.geometry
        cfg = self.config
        scale = self._update_scale(conditioned, human_height_override)

        pos_arr = bundle.pos_buf
        rmat_arr = bundle.rmat_buf
        w_pos = bundle.w_pos_buf
        w_rot = bundle.w_rot_buf
        active_slots: list[str] = []
        clamped_sides: list[str] = []

        # Collect scaled poses for all available slots.
        scaled_pos: dict[str, NDArray[np.float64]] = {}
        scaled_quat: dict[str, NDArray[np.float64]] = {}
        slot_wscale: dict[str, float] = {}

        # Lock initial horizontal heading once on the first frame so rest-rotation alignment
        # matches the subject's world facing direction without twisting the torso.
        if cfg.align_rotations_to_rest and self._init_heading_yaw is None:
            yaw_est = self._estimate_horizontal_yaw(conditioned)
            if yaw_est is not None:
                self._init_heading_yaw = yaw_est

        align_rest = cfg.align_rotations_to_rest
        rest_rots = geom.slot_rest_rot_xyzw
        rest_offsets = self._rest_rot_offsets
        for slot, st in conditioned.items():
            ws_val = float(st.weight_scale)
            if ws_val <= 1e-6:
                continue
            p_raw = st.pos
            p_sc = np.array(
                (float(p_raw[0]) * scale, float(p_raw[1]) * scale, float(p_raw[2]) * scale),
                dtype=np.float64,
            )
            q_in, _ = normalize_quat_xyzw(st.quat_xyzw)
            if align_rest and slot in rest_rots:
                off_q = rest_offsets.get(slot)
                if off_q is None:
                    q_rest_h = self._heading_rest_quat(slot)
                    off_q = quat_mul_xyzw(quat_inv_xyzw(q_in), q_rest_h)
                    rest_offsets[slot] = off_q
                x1, y1, z1, w1 = float(q_in[0]), float(q_in[1]), float(q_in[2]), float(q_in[3])
                x2, y2, z2, w2 = float(off_q[0]), float(off_q[1]), float(off_q[2]), float(off_q[3])
                mx = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
                my = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
                mz = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2
                mw = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
                inv_n = 1.0 / max(math.sqrt(mx * mx + my * my + mz * mz + mw * mw), 1e-12)
                q_in = np.array((mx * inv_n, my * inv_n, mz * inv_n, mw * inv_n), dtype=np.float64)
            scaled_pos[slot] = p_sc
            scaled_quat[slot] = q_in
            slot_wscale[slot] = ws_val

        # If a VR stream supplies left_foot / right_foot without left_ankle / right_ankle,
        # use it as the ankle tracker fallback (without overwriting an explicit ankle tracker).
        for side in ("left", "right"):
            a_slot = f"{side}_ankle"
            f_slot = f"{side}_foot"
            if a_slot not in scaled_pos and f_slot in scaled_pos:
                scaled_pos[a_slot] = scaled_pos[f_slot]
                scaled_quat[a_slot] = scaled_quat[f_slot]
                slot_wscale[a_slot] = slot_wscale[f_slot]

        # Spine arc displacement (5pt pelvis synthesis & 4pt/full spine over-extension clamp).
        if cfg.enable_spine_arc and "head" in scaled_pos:
            foot_xys = [scaled_pos[k][:2] for k in ("left_ankle", "right_ankle") if k in scaled_pos]
            foot_mid = np.mean(foot_xys, axis=0) if foot_xys else None
            adj_head, syn_pelvis_p, syn_pelvis_q = apply_spine_arc_displacement(
                scaled_pos["head"],
                scaled_quat["head"],
                standing_head_z=geom.standing_height_m + geom.sole_z_m,
                standing_pelvis_z=geom.pelvis_height_m + geom.sole_z_m,
                spine_length_m=geom.spine_length_m,
                pelvis_pos=scaled_pos.get("pelvis"),
                pelvis_quat_xyzw=scaled_quat.get("pelvis"),
                foot_midpoint_xy=foot_mid,
            )
            scaled_pos["head"] = adj_head
            if "pelvis" not in scaled_pos:
                scaled_pos["pelvis"] = syn_pelvis_p
                scaled_quat["pelvis"] = syn_pelvis_q
                slot_wscale["pelvis"] = slot_wscale.get("head", 1.0)

        # In 4-point mode without ankle trackers, synthesize soft stance anchors beneath pelvis.
        if bundle.mode == "four_point" and "pelvis" in scaled_pos:
            p_pel = scaled_pos["pelvis"]
            q_pel = scaled_quat["pelvis"]
            # Extract yaw-only pelvis heading for natural foot placement.
            fwd = quat_rotate_vec_xyzw(q_pel, np.array([1.0, 0.0, 0.0], dtype=np.float64))
            yaw = math.atan2(float(fwd[1]), float(fwd[0]))
            yaw_q = np.array([0.0, 0.0, math.sin(0.5 * yaw), math.cos(0.5 * yaw)], dtype=np.float64)
            for side in ("left", "right"):
                a_slot = f"{side}_ankle"
                if a_slot not in scaled_pos and a_slot in geom.slot_rest_pos:
                    off = geom.ankle_offset_in_pelvis[side]
                    rot_off = quat_rotate_vec_xyzw(yaw_q, np.array([off[0], off[1], 0.0]))
                    target_xy = p_pel[:2] + rot_off[:2]
                    # Continuous leash: hold stance XY steady while standing, and slide smoothly
                    # along the ground once pelvis moves past 0.15 m (zero instantaneous snaps).
                    prev_xy = self._stance_anchor_xy.get(side)
                    if prev_xy is None:
                        self._stance_anchor_xy[side] = target_xy.copy()
                    else:
                        delta_xy = prev_xy - target_xy
                        dist_xy = math.hypot(float(delta_xy[0]), float(delta_xy[1]))
                        if dist_xy > 0.15:
                            self._stance_anchor_xy[side] = target_xy + delta_xy * (0.15 / dist_xy)
                    foot_z = float(geom.slot_rest_pos[a_slot][2])
                    scaled_pos[a_slot] = np.array(
                        [self._stance_anchor_xy[side][0], self._stance_anchor_xy[side][1], foot_z],
                        dtype=np.float64,
                    )
                    scaled_quat[a_slot] = yaw_q
                    slot_wscale[a_slot] = 0.65 * slot_wscale.get("pelvis", 1.0)

        # Arm reach-sphere projection relative to shoulder world position.
        if cfg.enable_reach_sphere:
            p_pel_est = scaled_pos.get(
                "pelvis",
                geom.slot_rest_pos.get("pelvis", np.array([0.0, 0.0, geom.pelvis_height_m])),
            )
            q_pel_est = scaled_quat.get(
                "pelvis",
                geom.slot_rest_rot_xyzw.get("pelvis", np.array([0.0, 0.0, 0.0, 1.0])),
            )
            for side in ("left", "right"):
                w_slot = f"{side}_wrist"
                if w_slot not in scaled_pos:
                    continue
                s_slot = f"{side}_shoulder"
                if s_slot in scaled_pos:
                    sh_pos = scaled_pos[s_slot]
                else:
                    sh_pos = p_pel_est + quat_rotate_vec_xyzw(
                        q_pel_est, geom.shoulder_offset_in_pelvis[side]
                    )
                proj_p, was_clamped = project_hand_to_reach_sphere(
                    scaled_pos[w_slot],
                    sh_pos,
                    geom.arm_reach_m[side],
                    soft_ratio=cfg.reach_soft_ratio,
                    max_ratio=cfg.reach_max_ratio,
                )
                scaled_pos[w_slot] = proj_p
                if was_clamped:
                    clamped_sides.append(side)

        # Populate pre-allocated fixed-shape buffers matching the compiled mode slots.
        base_pos_w = bundle.base_pos_w
        base_rot_w = bundle.base_rot_w
        rest_pos_buf = bundle.rest_pos_buf
        rest_rmat_buf = bundle.rest_rmat_buf
        for i, slot in enumerate(bundle.slots):
            sp = scaled_pos.get(slot)
            if sp is not None:
                pos_arr[i] = sp
                sq = scaled_quat[slot]
                x, y, z, w = float(sq[0]), float(sq[1]), float(sq[2]), float(sq[3])
                xx, yy, zz = x * x, y * y, z * z
                xy, xz, yz = x * y, x * z, y * z
                wx, wy, wz = w * x, w * y, w * z
                rmat_arr[i, 0, 0] = 1.0 - 2.0 * (yy + zz)
                rmat_arr[i, 0, 1] = 2.0 * (xy - wz)
                rmat_arr[i, 0, 2] = 2.0 * (xz + wy)
                rmat_arr[i, 1, 0] = 2.0 * (xy + wz)
                rmat_arr[i, 1, 1] = 1.0 - 2.0 * (xx + zz)
                rmat_arr[i, 1, 2] = 2.0 * (yz - wx)
                rmat_arr[i, 2, 0] = 2.0 * (xz - wy)
                rmat_arr[i, 2, 1] = 2.0 * (yz + wx)
                rmat_arr[i, 2, 2] = 1.0 - 2.0 * (xx + yy)
                ws = slot_wscale[slot]
                w_pos[i] = base_pos_w[i] * ws
                w_rot[i] = base_rot_w[i] * ws
                active_slots.append(slot)
            else:
                pos_arr[i] = rest_pos_buf[i]
                rmat_arr[i] = rest_rmat_buf[i]
                w_pos[i] = 0.0
                w_rot[i] = 0.0

        # Build initial root guess q_init (used only on frame 0 init).
        q_init = bundle.q_init_buf
        if self._state is None:
            np.copyto(q_init, bundle.q_default_buf)
            pel_p = scaled_pos.get("pelvis")
            if pel_p is not None:
                q_init[0:3] = pel_p
                pq = scaled_quat["pelvis"]
                q_init[3] = pq[3]  # frax wxyz
                q_init[4:7] = pq[0:3]

        ref = {
            "frame_pos": pos_arr,
            "frame_rmat": rmat_arr,
            "w_pos": w_pos,
            "w_rot": w_rot,
            "dt": np.float64(dt_eff),
            "v_prev": bundle.zero_v_buf,
            "use_acc": np.float64(1.0),
            "q_init": q_init,
        }
        return ref, tuple(active_slots), tuple(clamped_sides)

    def step(
        self,
        conditioned_poses: Mapping[str, ConditionedTrackerState],
        dt: float,
        *,
        mode: TrackingMode | None = None,
        human_height_m: float | None = None,
        allow_lazy_compile: bool = True,
    ) -> LocomotionStepOutput:
        """Execute one strict-causal differential-IK step for ``dt`` seconds."""
        use_mode = self._active_mode if mode is None else mode
        dt_val = float(dt)
        if not math.isfinite(dt_val) or dt_val <= 0.0:
            dt_eff = 1.0 / max(float(self.config.nominal_fps), 30.0)
        else:
            dt_eff = min(max(dt_val, self.config.dt_min), self.config.dt_max)

        bundle = self._get_bundle(use_mode, allow_lazy_compile=allow_lazy_compile)
        if use_mode != self._active_mode:
            self._active_mode = use_mode
        t0 = time.perf_counter()
        ref, active_slots, clamped_sides = self._prepare_ref(
            bundle, conditioned_poses, dt_eff, human_height_m
        )

        if self._state is None:
            self._state, diag = bundle.compiled_init(ref)
        else:
            if self._state_mode != use_mode:
                import jax.numpy as jnp

                # Preserve (q, v_prev) continuity while zeroing QP dual warm start across modes.
                q_c, v_c, ws_c = self._state
                zero_ws = tuple(jnp.zeros_like(x) for x in ws_c)
                self._state = (q_c, v_c, zero_ws)
            self._state, diag = bundle.compiled_step(self._state, ref)
        self._state_mode = use_mode

        q_frax = np.asarray(self._state[0], dtype=np.float64)
        conv, iters, max_sl, fb, sr, rf = diag
        solve_ms = (time.perf_counter() - t0) * 1000.0
        self._step_count += 1

        jq = self._frax_model.joint_q_from_frax_q(q_frax)[0]
        return LocomotionStepOutput(
            joint_q=jq,
            frax_q=q_frax,
            dt=dt_eff,
            mode=use_mode,
            solve_ms=solve_ms,
            qp_converged=bool(conv),
            qp_iters=int(iters),
            max_slack=float(max_sl),
            nonfinite_fallback=bool(fb),
            qp_slack_rejected=bool(sr),
            qp_ruiz_fallback=bool(rf),
            reach_clamped_sides=clamped_sides,
            active_slots=active_slots,
            scale_ratio=float(self._scale_ratio),
        )
