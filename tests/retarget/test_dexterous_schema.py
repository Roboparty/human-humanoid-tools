# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for Phase 4 URDF mimic metadata and human 21-keypoint hand extraction."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from hhtools.core.hierarchy import Hierarchy
from hhtools.core.motion import Motion
from hhtools.retarget.dexterous.human_hand import (
    FINGER_NAMES,
    HAND_FINGERTIP_INDICES,
    N_HAND_KEYPOINTS,
    HandContactAnchors,
    extract_human_hand_keypoints,
    slice_motion_hand_meta,
)
from hhtools.robot.base import RobotPreset
from hhtools.robot.loader import load_robot


def _make_smplx_hand_motion(
    num_frames: int = 8,
    *,
    collapsed_fingers: bool = False,
    with_tips: bool = False,
) -> Motion:
    """Minimal SMPL-X-named skeleton with right elbow, wrist, and 15 finger joints."""
    names = ["pelvis", "right_elbow", "right_wrist"]
    parents = [-1, 0, 1]
    for finger in FINGER_NAMES:
        for seg in (1, 2, 3):
            names.append(f"right_{finger}{seg}")
            parents.append(2 if seg == 1 else len(names) - 2)
    h = Hierarchy.from_parent_indices(names, parents)
    pos = np.zeros((num_frames, len(names), 3), dtype=np.float32)
    quats = np.tile([0.0, 0.0, 0.0, 1.0], (num_frames, len(names), 1)).astype(np.float32)
    for t in range(num_frames):
        dx = 0.01 * t
        pos[t, 0] = [dx, 0.0, 1.0]
        pos[t, 1] = [dx, -0.30, 1.15]
        pos[t, 2] = [dx + 0.25, -0.30, 1.15]  # wrist
        if collapsed_fingers:
            pos[t, 3:] = pos[t, 2]
        else:
            # Spread 5 fingers along +Y (lateral) and +X (distal) from wrist.
            y_offsets = (-0.04, -0.02, 0.0, 0.02, 0.04)
            idx = 3
            for y_off in y_offsets:
                for x_off in (0.06, 0.09, 0.115):
                    pos[t, idx] = pos[t, 2] + np.array([x_off, y_off, 0.0], dtype=np.float32)
                    idx += 1
    meta: dict[str, object] = {}
    if with_tips:
        tips = np.zeros((num_frames, 5, 3), dtype=np.float32)
        for t in range(num_frames):
            for fi, y_off in enumerate((-0.04, -0.02, 0.0, 0.02, 0.04)):
                tips[t, fi] = pos[t, 2] + np.array([0.135, y_off, 0.0], dtype=np.float32)
        meta["hand_tips_right"] = tips
    return Motion(
        name="smplx_hand_test",
        hierarchy=h,
        positions=pos,
        quaternions=quats,
        framerate=30.0,
        meta=meta,
    )


def test_dexterous_package_has_zero_heavy_top_level_imports() -> None:
    code = (
        "import sys; import hhtools.retarget.dexterous; "
        "heavy = {'jax', 'frax', 'mujoco', 'torch', 'coacd'}; "
        "loaded = sorted(heavy.intersection(sys.modules)); "
        "assert not loaded, loaded"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_urdf_loader_parses_mimic_joint_metadata(tmp_path: Path) -> None:
    urdf_xml = """<?xml version="1.0"?>
<robot name="mimic_hand">
  <link name="palm"/>
  <link name="prox"/>
  <link name="dist"/>
  <link name="tip"/>
  <joint name="mcp" type="revolute">
    <parent link="palm"/>
    <child link="prox"/>
    <axis xyz="0 1 0"/>
    <limit lower="0.0" upper="1.5" effort="5.0" velocity="10.0"/>
  </joint>
  <joint name="pip" type="revolute">
    <parent link="prox"/>
    <child link="dist"/>
    <axis xyz="0 1 0"/>
    <limit lower="0.0" upper="1.8" effort="5.0" velocity="10.0"/>
    <mimic joint="mcp" multiplier="1.2" offset="0.05"/>
  </joint>
  <joint name="dip" type="revolute">
    <parent link="dist"/>
    <child link="tip"/>
    <axis xyz="0 1 0"/>
    <limit lower="0.0" upper="1.5" effort="5.0" velocity="10.0"/>
    <mimic joint="mcp"/>
  </joint>
</robot>
"""
    urdf_path = tmp_path / "mimic_hand.urdf"
    urdf_path.write_text(urdf_xml, encoding="utf-8")
    preset = RobotPreset(
        name="mimic_hand",
        display_name="Mimic Hand",
        root_dir=tmp_path,
        urdf_path=urdf_path,
    )
    model = load_robot(preset, compile_mjcf=False)
    by_name = {j.name: j for j in model.joints}

    assert by_name["mcp"].is_actuated is True
    assert by_name["mcp"].is_mimic is False
    assert by_name["mcp"].is_independent_actuated is True
    assert by_name["mcp"].mimic_joint is None

    assert by_name["pip"].is_actuated is True
    assert by_name["pip"].is_mimic is True
    assert by_name["pip"].is_independent_actuated is False
    assert by_name["pip"].mimic_joint == "mcp"
    assert by_name["pip"].mimic_multiplier == pytest.approx(1.2)
    assert by_name["pip"].mimic_offset == pytest.approx(0.05)

    # Default multiplier=1.0, offset=0.0 when omitted in XML.
    assert by_name["dip"].is_mimic is True
    assert by_name["dip"].mimic_joint == "mcp"
    assert by_name["dip"].mimic_multiplier == pytest.approx(1.0)
    assert by_name["dip"].mimic_offset == pytest.approx(0.0)


def test_extract_human_hand_keypoints_variants_and_slicing() -> None:
    # 1. SMPL-X with explicit fingertips
    m_tips = _make_smplx_hand_motion(num_frames=6, with_tips=True)
    hd = extract_human_hand_keypoints(m_tips, "right")
    assert hd is not None
    assert hd.source == "smpl_joints_with_tips"
    assert hd.keypoints.shape == (6, N_HAND_KEYPOINTS, 3)
    assert hd.forearm_dir is not None
    assert np.allclose(hd.forearm_dir, [1.0, 0.0, 0.0], atol=1e-5)
    assert np.allclose(hd.keypoints[:, HAND_FINGERTIP_INDICES, :], m_tips.meta["hand_tips_right"])
    assert extract_human_hand_keypoints(m_tips, "left") is None

    # 2. SMPL-X without tips -> extrapolated distal tips
    m_est = _make_smplx_hand_motion(num_frames=6, with_tips=False)
    hd_est = extract_human_hand_keypoints(m_est, "right")
    assert hd_est is not None
    assert hd_est.source == "smpl_joints_estimated_tips"
    # Distal segment is 0.025 m along +X -> tip sits +0.65 * 0.025 = +0.01625 m beyond DIP.
    expected_tip_x = m_est.positions[0, 2, 0] + 0.115 + 0.65 * 0.025
    assert float(hd_est.keypoints[0, 4, 0]) == pytest.approx(expected_tip_x, abs=1e-5)

    # 3. Collapsed fallback bones are cleanly rejected
    m_bad = _make_smplx_hand_motion(num_frames=4, collapsed_fingers=True)
    assert extract_human_hand_keypoints(m_bad, "right") is None

    # 4. Explicit 21-keypoint + HandContactAnchors meta and frame slicing
    anchors = HandContactAnchors(
        region_names=("palm", "index_distal"),
        active=np.ones((6, 2), dtype=bool),
        points=np.zeros((6, 2, 3), dtype=np.float64),
        normals=np.tile([0.0, 0.0, 1.0], (6, 2, 1)),
    )
    m_tips.meta["hand_keypoints_right"] = hd.keypoints.copy()
    m_tips.meta["hand_contact_anchors_right"] = anchors
    hd_exp = extract_human_hand_keypoints(m_tips, "right")
    assert hd_exp is not None
    assert hd_exp.source == "meta_keypoints"
    assert hd_exp.anchors is not None and hd_exp.anchors.num_regions == 2

    sliced = slice_motion_hand_meta(m_tips.meta, slice(1, 4), expected_frames=6)
    assert sliced["hand_tips_right"].shape == (3, 5, 3)
    assert sliced["hand_keypoints_right"].shape == (3, 21, 3)
    assert sliced["hand_contact_anchors_right"].num_frames == 3
