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

__all__ = [
    "FINGER_NAMES",
    "HAND_CHAIN_EDGES",
    "HAND_FINGERTIP_INDICES",
    "N_HAND_KEYPOINTS",
    "HandContactAnchors",
    "HumanHandData",
    "extract_human_hand_keypoints",
    "slice_motion_hand_meta",
]
