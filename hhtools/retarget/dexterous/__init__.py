# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""Dexterous hand retargeting subpackage (EMR Phase 4).

Provides pure NumPy / SciPy / JAX / ElastiQP dexterous hand modeling and retargeting
with zero ``torch`` dependency and zero bundled MANO weights:

* :mod:`.human_hand`: canonical 21-keypoint extraction from SMPL-X / SMPL-H / metadata,
  optional contact anchors, and per-frame metadata slicing.
* :mod:`.model`: :class:`DexterousHandModel`, :class:`JointCoupling`, :class:`CoupledFrax`,
  automatic arbitrary-URDF wrist-subtree hand discovery, and disk-cached pad/capsule/hull
  geometry derivation.
* :mod:`.interaction_mesh`: 21-keypoint Delaunay Laplacian interaction-mesh SQP (KP mode)
  with convex-part collision, cross-finger clearance, wrist-range rows, and fixed-palm refit.
* :mod:`.contact_solver`: contact-anchored trust-region SQP (HM mode) with pseudo-object
  or convex-parts collision.
* :mod:`.surface_polish`: 2 mm SDF surface polish with monotone backtracking and
  information-weighted temporal smoothing.
* :mod:`.parts_collision`: simulator-aligned bidirectional convex-hull clearance projection.
* :mod:`.bimanual`: ``MIRROR_X`` bimanual mirroring and alternating half-split two-hand
  clearance.
"""

from __future__ import annotations

from hhtools.retarget.dexterous.bimanual import (
    LEFT_NEGATED_JOINTS,
    MIRROR_X,
    ROBOT_LOCAL_MIRROR,
    hand_capsules_world,
    hand_gap_mm,
    left_from_mirrored,
    mirror_points,
    mirror_pose,
    other_hand_capsules,
    solve_bimanual_alternating,
)
from hhtools.retarget.dexterous.contact_solver import (
    ContactAnchoredRetargeter,
    ContactSolveResult,
    ContactSolverSettings,
    build_local_pseudo_object_planes,
    free_weight,
    map_anchors_to_pads,
)
from hhtools.retarget.dexterous.human_hand import (
    FINGER_NAMES,
    HAND_CHAIN_EDGES,
    HAND_FINGERTIP_INDICES,
    N_HAND_KEYPOINTS,
    HandContactAnchors,
    HumanHandData,
    extract_human_hand_keypoints,
    slice_motion_hand_meta,
)
from hhtools.retarget.dexterous.interaction_mesh import (
    InteractionMeshResult,
    InteractionMeshRetargeter,
    InteractionMeshSettings,
    ObjectConvexParts,
    palm_alignment,
    palm_frame,
    sample_object_points,
    strided_topology,
    unwrap_rotvec,
)
from hhtools.retarget.dexterous.model import (
    CoupledFrax,
    DexterousHandModel,
    DexterousHandSpec,
    FingerSpec,
    HandGeometry,
    JointCoupling,
    KeypointMap,
    derive_hand_geometry,
    discover_robot_hands,
    finger_pairs,
    hand_descendant_links,
    resolve_joint_couplings,
)
from hhtools.retarget.dexterous.parts_collision import (
    PartsProjectionResult,
    PartsProjectionSettings,
    bidirectional_hull_rows,
    ensure_object_part_geometry,
    project_parts_trajectory,
)
from hhtools.retarget.dexterous.surface_polish import (
    SurfacePolishResult,
    SurfacePolishSettings,
    info_smooth_deltas,
    polish_hand_trajectory,
)

__all__ = [
    "FINGER_NAMES",
    "HAND_CHAIN_EDGES",
    "HAND_FINGERTIP_INDICES",
    "LEFT_NEGATED_JOINTS",
    "MIRROR_X",
    "N_HAND_KEYPOINTS",
    "ROBOT_LOCAL_MIRROR",
    "ContactAnchoredRetargeter",
    "ContactSolveResult",
    "ContactSolverSettings",
    "CoupledFrax",
    "DexterousHandModel",
    "DexterousHandSpec",
    "FingerSpec",
    "HandContactAnchors",
    "HandGeometry",
    "HumanHandData",
    "InteractionMeshResult",
    "InteractionMeshRetargeter",
    "InteractionMeshSettings",
    "JointCoupling",
    "KeypointMap",
    "ObjectConvexParts",
    "PartsProjectionResult",
    "PartsProjectionSettings",
    "SurfacePolishResult",
    "SurfacePolishSettings",
    "bidirectional_hull_rows",
    "build_local_pseudo_object_planes",
    "derive_hand_geometry",
    "discover_robot_hands",
    "ensure_object_part_geometry",
    "extract_human_hand_keypoints",
    "finger_pairs",
    "free_weight",
    "hand_capsules_world",
    "hand_descendant_links",
    "hand_gap_mm",
    "info_smooth_deltas",
    "left_from_mirrored",
    "map_anchors_to_pads",
    "mirror_points",
    "mirror_pose",
    "other_hand_capsules",
    "palm_alignment",
    "palm_frame",
    "polish_hand_trajectory",
    "project_parts_trajectory",
    "resolve_joint_couplings",
    "sample_object_points",
    "slice_motion_hand_meta",
    "solve_bimanual_alternating",
    "strided_topology",
    "unwrap_rotvec",
]
