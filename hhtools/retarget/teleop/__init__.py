# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
# Adapted in part from Extreme Motion Retargeting (EMR, Apache-2.0).
"""Strict-causal real-time streaming teleoperation retargeting engine.

Zero heavy top-level imports (``jax``, ``frax``, ``mujoco``, ``torch``, ``coacd``,
``trimesh``, ``elastiqp`` are never imported at module load time).
"""

from __future__ import annotations

from hhtools.retarget.teleop.engine import (
    LatencySummary,
    TeleopConfig,
    TeleopEngine,
    TeleopFrame,
    TeleopStepResult,
    build_motion_slot_map,
    extract_motion_teleop_frame,
)
from hhtools.retarget.teleop.filters import (
    ConditionedTrackerState,
    JumpGateConfig,
    OneEuroConfig,
    OneEuroFilter,
    PoseStreamConditioner,
    SE3Filter,
    SE3FilterConfig,
    normalize_quat_xyzw,
    quat_geodesic_angle,
    quat_slerp_xyzw,
)
from hhtools.retarget.teleop.hands import (
    HandStepOutput,
    HandTeleopConfig,
    HandTeleopMode,
    StreamingHandRetargeter,
    align_human_keypoints_to_robot_palm,
)
from hhtools.retarget.teleop.locomotion import (
    VALID_TRACKING_MODES,
    LocomotionStepOutput,
    TeleopLocomotionConfig,
    TeleopLocomotionSolver,
    TeleopRobotGeometry,
    TrackingMode,
    apply_spine_arc_displacement,
    canonicalize_tracker_name,
    extract_teleop_robot_geometry,
    hip_gimbal_ranges,
    project_hand_to_reach_sphere,
)

__all__ = [
    "ConditionedTrackerState",
    "HandStepOutput",
    "HandTeleopConfig",
    "HandTeleopMode",
    "JumpGateConfig",
    "LatencySummary",
    "LocomotionStepOutput",
    "OneEuroConfig",
    "OneEuroFilter",
    "PoseStreamConditioner",
    "SE3Filter",
    "SE3FilterConfig",
    "StreamingHandRetargeter",
    "TeleopConfig",
    "TeleopEngine",
    "TeleopFrame",
    "TeleopLocomotionConfig",
    "TeleopLocomotionSolver",
    "TeleopRobotGeometry",
    "TeleopStepResult",
    "TrackingMode",
    "VALID_TRACKING_MODES",
    "align_human_keypoints_to_robot_palm",
    "apply_spine_arc_displacement",
    "build_motion_slot_map",
    "canonicalize_tracker_name",
    "extract_motion_teleop_frame",
    "extract_teleop_robot_geometry",
    "hip_gimbal_ranges",
    "normalize_quat_xyzw",
    "project_hand_to_reach_sphere",
    "quat_geodesic_angle",
    "quat_slerp_xyzw",
]
