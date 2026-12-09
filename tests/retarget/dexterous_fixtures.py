# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""Reusable synthetic dexterous hand & humanoid-with-hands URDF fixtures for Phase 4 tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from hhtools.core.hierarchy import Hierarchy
from hhtools.core.motion import Motion
from hhtools.retarget.dexterous.human_hand import FINGER_NAMES, N_HAND_KEYPOINTS
from hhtools.robot.base import RobotPreset
from hhtools.robot.loader import URDFRobotModel, load_robot


def _finger_xml(
    prefix: str,
    palm_link: str,
    *,
    coupled: bool = False,
    y_sign: float = 1.0,
    include_tip_links: bool = True,
) -> tuple[str, list[str], list[str]]:
    """Return ``(xml_snippet, all_moving_joints, actuated_joints)`` for 5 fingers."""
    parts: list[str] = []
    moving: list[str] = []
    actuated: list[str] = []

    # (name, mount_xyz, seg_lengths, width, flex_axis)
    specs = [
        (
            "thumb",
            (0.025, 0.036 * y_sign, -0.008),
            (0.028, 0.024, 0.022),
            0.014,
            (0.0, 0.0, -y_sign),
        ),
        ("index", (0.075, 0.028 * y_sign, 0.0), (0.032, 0.022, 0.018), 0.012, (0.0, 1.0, 0.0)),
        ("middle", (0.078, 0.008 * y_sign, 0.0), (0.035, 0.024, 0.019), 0.012, (0.0, 1.0, 0.0)),
        ("ring", (0.075, -0.012 * y_sign, 0.0), (0.032, 0.022, 0.018), 0.012, (0.0, 1.0, 0.0)),
        ("pinky", (0.070, -0.030 * y_sign, 0.0), (0.026, 0.018, 0.016), 0.011, (0.0, 1.0, 0.0)),
    ]

    for fname, (mx, my, mz), (l1, l2, l3), w, (ax, ay, az) in specs:
        p_lk = f"{prefix}{fname}_proximal"
        m_lk = f"{prefix}{fname}_middle"
        d_lk = f"{prefix}{fname}_distal"
        t_lk = f"{prefix}{fname}_tip"

        for lk, seg_l in ((p_lk, l1), (m_lk, l2), (d_lk, l3)):
            parts.append(
                f"""  <link name="{lk}">
    <inertial><origin xyz="{0.5 * seg_l:.4f} 0 0"/><mass value="0.02"/>
      <inertia ixx="1e-5" ixy="0" ixz="0" iyy="1e-5" iyz="0" izz="1e-5"/></inertial>
    <visual><origin xyz="{0.5 * seg_l:.4f} 0 0"/>
      <geometry><box size="{seg_l:.4f} {w:.4f} {w:.4f}"/></geometry></visual>
    <collision><origin xyz="{0.5 * seg_l:.4f} 0 0"/>
      <geometry><box size="{seg_l:.4f} {w:.4f} {w:.4f}"/></geometry></collision>
  </link>"""
            )
        if include_tip_links:
            parts.append(
                f"""  <link name="{t_lk}">
    <inertial><origin xyz="0 0 0"/><mass value="0.001"/>
      <inertia ixx="1e-6" ixy="0" ixz="0" iyy="1e-6" iyz="0" izz="1e-6"/></inertial>
  </link>"""
            )

        j_mcp = f"{prefix}{fname}_mcp_joint"
        j_pip = f"{prefix}{fname}_pip_joint"
        j_dip = f"{prefix}{fname}_dip_joint"
        moving.extend([j_mcp, j_pip, j_dip])
        actuated.append(j_mcp)

        if fname == "thumb" and coupled:
            # Thumb gets 2 actuated joints + 1 coupled IP (6 actuated total, DH116S-style).
            actuated.append(j_pip)
            pip_mimic = ""
            dip_mimic = f'\n    <mimic joint="{j_pip}" multiplier="0.9" offset="0.0"/>'
        elif coupled:
            pip_mimic = f'\n    <mimic joint="{j_mcp}" multiplier="1.1" offset="0.0"/>'
            dip_mimic = f'\n    <mimic joint="{j_mcp}" multiplier="0.85" offset="0.0"/>'
        else:
            actuated.extend([j_pip, j_dip])
            pip_mimic = ""
            dip_mimic = ""

        parts.append(
            f"""  <joint name="{j_mcp}" type="revolute">
    <parent link="{palm_link}"/><child link="{p_lk}"/>
    <origin xyz="{mx:.4f} {my:.4f} {mz:.4f}" rpy="0 0 0"/>
    <axis xyz="{ax:.3f} {ay:.3f} {az:.3f}"/>
    <limit lower="-0.2" upper="1.5" effort="2.0" velocity="8.0"/>
  </joint>
  <joint name="{j_pip}" type="revolute">
    <parent link="{p_lk}"/><child link="{m_lk}"/>
    <origin xyz="{l1:.4f} 0 0" rpy="0 0 0"/>
    <axis xyz="{ax:.3f} {ay:.3f} {az:.3f}"/>
    <limit lower="0.0" upper="1.6" effort="2.0" velocity="8.0"/>{pip_mimic}
  </joint>
  <joint name="{j_dip}" type="revolute">
    <parent link="{m_lk}"/><child link="{d_lk}"/>
    <origin xyz="{l2:.4f} 0 0" rpy="0 0 0"/>
    <axis xyz="{ax:.3f} {ay:.3f} {az:.3f}"/>
    <limit lower="0.0" upper="1.5" effort="2.0" velocity="8.0"/>{dip_mimic}
  </joint>"""
        )
        if include_tip_links:
            parts.append(
                f"""  <joint name="{prefix}{fname}_tip_fixed" type="fixed">
    <parent link="{d_lk}"/><child link="{t_lk}"/>
    <origin xyz="{l3:.4f} 0 0" rpy="0 0 0"/>
  </joint>"""
            )

    return "\n".join(parts), moving, actuated


def write_dexterous_hand_urdf(
    tmp_path: Path,
    *,
    name: str = "toy_dex_hand",
    side: str = "right",
    coupled: bool = False,
    include_tip_links: bool = True,
    quadratic_coupling: bool = False,
) -> URDFRobotModel:
    """Write and load a standalone 5-finger dexterous hand URDF."""
    y_sign = 1.0 if side == "right" else -1.0
    prefix = "rh_" if side == "right" else "lh_"
    palm_link = f"{prefix}palm"
    finger_xml, moving, actuated = _finger_xml(
        prefix, palm_link, coupled=coupled, y_sign=y_sign, include_tip_links=include_tip_links
    )
    urdf_xml = f"""<?xml version="1.0"?>
<robot name="{name}">
  <link name="{palm_link}">
    <inertial><origin xyz="0.038 0 0"/><mass value="0.25"/>
      <inertia ixx="1e-4" ixy="0" ixz="0" iyy="1e-4" iyz="0" izz="1e-4"/></inertial>
    <visual><origin xyz="0.038 0 0"/>
      <geometry><box size="0.076 0.072 0.020"/></geometry></visual>
    <collision><origin xyz="0.038 0 0"/>
      <geometry><box size="0.076 0.072 0.020"/></geometry></collision>
  </link>
{finger_xml}
</robot>
"""
    urdf_path = tmp_path / f"{name}.urdf"
    urdf_path.write_text(urdf_xml, encoding="utf-8")
    meta: dict[str, Any] = {}
    if quadratic_coupling:
        jc: dict[str, dict[str, Any]] = {}
        for fn in ("index", "middle", "ring", "pinky"):
            jc[f"{prefix}{fn}_pip_joint"] = {
                "source": f"{prefix}{fn}_mcp_joint",
                "polycoef": [0.02, 0.95, 0.18],
            }
            jc[f"{prefix}{fn}_dip_joint"] = {
                "source": f"{prefix}{fn}_mcp_joint",
                "polycoef": [0.0, 0.80, 0.10],
            }
        jc[f"{prefix}thumb_dip_joint"] = {
            "source": f"{prefix}thumb_pip_joint",
            "polycoef": [0.01, 0.85, 0.12],
        }
        meta["hands"] = {
            side: {
                "palm_link": palm_link,
                "joint_coupling": jc,
                "fingers": {
                    fn: {
                        "segment_links": {
                            "proximal": f"{prefix}{fn}_proximal",
                            "middle": f"{prefix}{fn}_middle",
                            "distal": f"{prefix}{fn}_distal",
                        },
                        "tip_frame": f"{prefix}{fn}_tip"
                        if include_tip_links
                        else f"{prefix}{fn}_distal",
                        "joints": [
                            f"{prefix}{fn}_mcp_joint",
                            f"{prefix}{fn}_pip_joint",
                            f"{prefix}{fn}_dip_joint",
                        ],
                    }
                    for fn in FINGER_NAMES
                },
            }
        }
    preset = RobotPreset(
        name=name,
        display_name=name,
        root_dir=tmp_path,
        urdf_path=urdf_path,
        dof_order=tuple(moving),
        meta=meta,
    )
    return load_robot(preset, compile_mjcf=False)


def write_humanoid_with_hands_urdf(
    tmp_path: Path,
    *,
    name: str = "toy_humanoid_hands",
    coupled: bool = True,
    compile_mjcf: bool = True,
) -> URDFRobotModel:
    """Write and load a minimal full humanoid URDF with both left & right 5-finger hands."""
    rh_xml, rh_moving, _ = _finger_xml("rh_", "right_hand_palm", coupled=coupled, y_sign=1.0)
    lh_xml, lh_moving, _ = _finger_xml("lh_", "left_hand_palm", coupled=coupled, y_sign=-1.0)

    body_dofs = [
        "left_hip_pitch",
        "left_knee_pitch",
        "left_ankle_pitch",
        "right_hip_pitch",
        "right_knee_pitch",
        "right_ankle_pitch",
        "waist_yaw",
        "left_shoulder_pitch",
        "left_shoulder_roll",
        "left_elbow_pitch",
        "left_wrist_yaw",
        "right_shoulder_pitch",
        "right_shoulder_roll",
        "right_elbow_pitch",
        "right_wrist_yaw",
    ]
    urdf_xml = f"""<?xml version="1.0"?>
<robot name="{name}">
  <link name="pelvis">
    <inertial><origin xyz="0 0 0"/><mass value="5.0"/>
      <inertia ixx="0.05" ixy="0" ixz="0" iyy="0.05" iyz="0" izz="0.05"/></inertial>
    <visual><origin xyz="0 0 0"/><geometry><box size="0.18 0.24 0.14"/></geometry></visual>
    <collision><origin xyz="0 0 0"/><geometry><box size="0.18 0.24 0.14"/></geometry></collision>
  </link>
  <link name="torso_link">
    <inertial><origin xyz="0 0 0.18"/><mass value="6.0"/>
      <inertia ixx="0.06" ixy="0" ixz="0" iyy="0.06" iyz="0" izz="0.06"/></inertial>
    <visual><origin xyz="0 0 0.18"/><geometry><box size="0.20 0.28 0.36"/></geometry></visual>
    <collision><origin xyz="0 0 0.18"/><geometry><box size="0.20 0.28 0.36"/></geometry></collision>
  </link>
  <joint name="waist_yaw" type="revolute">
    <parent link="pelvis"/><child link="torso_link"/>
    <origin xyz="0 0 0.08"/><axis xyz="0 0 1"/>
    <limit lower="-1.2" upper="1.2" effort="50" velocity="8"/>
  </joint>
  <link name="head_link">
    <inertial><origin xyz="0 0 0.10"/><mass value="1.5"/>
      <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/></inertial>
    <visual><origin xyz="0 0 0.10"/><geometry><sphere radius="0.09"/></geometry></visual>
    <collision><origin xyz="0 0 0.10"/><geometry><sphere radius="0.09"/></geometry></collision>
  </link>
  <joint name="head_fixed" type="fixed">
    <parent link="torso_link"/><child link="head_link"/><origin xyz="0 0 0.38"/>
  </joint>

  <!-- Left leg -->
  <link name="left_thigh_link">
    <inertial><origin xyz="0 0 -0.18"/><mass value="2.5"/>
      <inertia ixx="0.02" ixy="0" ixz="0" iyy="0.02" iyz="0" izz="0.01"/></inertial>
    <collision><origin xyz="0 0 -0.18"/>
      <geometry><box size="0.08 0.08 0.36"/></geometry></collision>
    <visual><origin xyz="0 0 -0.18"/><geometry><box size="0.08 0.08 0.36"/></geometry></visual>
  </link>
  <joint name="left_hip_pitch" type="revolute">
    <parent link="pelvis"/><child link="left_thigh_link"/>
    <origin xyz="0 0.10 -0.06"/><axis xyz="0 1 0"/>
    <limit lower="-1.6" upper="1.6" effort="80" velocity="10"/>
  </joint>
  <link name="left_shin_link">
    <inertial><origin xyz="0 0 -0.18"/><mass value="2.0"/>
      <inertia ixx="0.02" ixy="0" ixz="0" iyy="0.02" iyz="0" izz="0.01"/></inertial>
    <collision><origin xyz="0 0 -0.18"/>
      <geometry><box size="0.07 0.07 0.36"/></geometry></collision>
    <visual><origin xyz="0 0 -0.18"/><geometry><box size="0.07 0.07 0.36"/></geometry></visual>
  </link>
  <joint name="left_knee_pitch" type="revolute">
    <parent link="left_thigh_link"/><child link="left_shin_link"/>
    <origin xyz="0 0 -0.36"/><axis xyz="0 1 0"/>
    <limit lower="-0.1" upper="2.2" effort="80" velocity="10"/>
  </joint>
  <link name="left_foot_link">
    <inertial><origin xyz="0.04 0 -0.02"/><mass value="0.8"/>
      <inertia ixx="0.005" ixy="0" ixz="0" iyy="0.005" iyz="0" izz="0.005"/></inertial>
    <collision><origin xyz="0.04 0 -0.02"/>
      <geometry><box size="0.18 0.08 0.04"/></geometry></collision>
    <visual><origin xyz="0.04 0 -0.02"/><geometry><box size="0.18 0.08 0.04"/></geometry></visual>
  </link>
  <joint name="left_ankle_pitch" type="revolute">
    <parent link="left_shin_link"/><child link="left_foot_link"/>
    <origin xyz="0 0 -0.36"/><axis xyz="0 1 0"/>
    <limit lower="-0.8" upper="0.8" effort="40" velocity="10"/>
  </joint>

  <!-- Right leg -->
  <link name="right_thigh_link">
    <inertial><origin xyz="0 0 -0.18"/><mass value="2.5"/>
      <inertia ixx="0.02" ixy="0" ixz="0" iyy="0.02" iyz="0" izz="0.01"/></inertial>
    <collision><origin xyz="0 0 -0.18"/>
      <geometry><box size="0.08 0.08 0.36"/></geometry></collision>
    <visual><origin xyz="0 0 -0.18"/><geometry><box size="0.08 0.08 0.36"/></geometry></visual>
  </link>
  <joint name="right_hip_pitch" type="revolute">
    <parent link="pelvis"/><child link="right_thigh_link"/>
    <origin xyz="0 -0.10 -0.06"/><axis xyz="0 1 0"/>
    <limit lower="-1.6" upper="1.6" effort="80" velocity="10"/>
  </joint>
  <link name="right_shin_link">
    <inertial><origin xyz="0 0 -0.18"/><mass value="2.0"/>
      <inertia ixx="0.02" ixy="0" ixz="0" iyy="0.02" iyz="0" izz="0.01"/></inertial>
    <collision><origin xyz="0 0 -0.18"/>
      <geometry><box size="0.07 0.07 0.36"/></geometry></collision>
    <visual><origin xyz="0 0 -0.18"/><geometry><box size="0.07 0.07 0.36"/></geometry></visual>
  </link>
  <joint name="right_knee_pitch" type="revolute">
    <parent link="right_thigh_link"/><child link="right_shin_link"/>
    <origin xyz="0 0 -0.36"/><axis xyz="0 1 0"/>
    <limit lower="-0.1" upper="2.2" effort="80" velocity="10"/>
  </joint>
  <link name="right_foot_link">
    <inertial><origin xyz="0.04 0 -0.02"/><mass value="0.8"/>
      <inertia ixx="0.005" ixy="0" ixz="0" iyy="0.005" iyz="0" izz="0.005"/></inertial>
    <collision><origin xyz="0.04 0 -0.02"/>
      <geometry><box size="0.18 0.08 0.04"/></geometry></collision>
    <visual><origin xyz="0.04 0 -0.02"/><geometry><box size="0.18 0.08 0.04"/></geometry></visual>
  </link>
  <joint name="right_ankle_pitch" type="revolute">
    <parent link="right_shin_link"/><child link="right_foot_link"/>
    <origin xyz="0 0 -0.36"/><axis xyz="0 1 0"/>
    <limit lower="-0.8" upper="0.8" effort="40" velocity="10"/>
  </joint>

  <!-- Left arm + hand -->
  <link name="left_shoulder_link">
    <inertial><origin xyz="0 0 0"/><mass value="0.4"/>
      <inertia ixx="0.002" ixy="0" ixz="0" iyy="0.002" iyz="0" izz="0.002"/></inertial>
  </link>
  <joint name="left_shoulder_pitch" type="revolute">
    <parent link="torso_link"/><child link="left_shoulder_link"/>
    <origin xyz="0 0.18 0.30"/><axis xyz="0 1 0"/>
    <limit lower="-2.5" upper="2.5" effort="30" velocity="10"/>
  </joint>
  <link name="left_upper_arm_link">
    <inertial><origin xyz="0 0 -0.12"/><mass value="1.0"/>
      <inertia ixx="0.005" ixy="0" ixz="0" iyy="0.005" iyz="0" izz="0.005"/></inertial>
    <collision><origin xyz="0 0 -0.12"/>
      <geometry><box size="0.06 0.06 0.24"/></geometry></collision>
    <visual><origin xyz="0 0 -0.12"/><geometry><box size="0.06 0.06 0.24"/></geometry></visual>
  </link>
  <joint name="left_shoulder_roll" type="revolute">
    <parent link="left_shoulder_link"/><child link="left_upper_arm_link"/>
    <origin xyz="0 0 0"/><axis xyz="1 0 0"/>
    <limit lower="-1.5" upper="2.0" effort="30" velocity="10"/>
  </joint>
  <link name="left_forearm_link">
    <inertial><origin xyz="0.11 0 0"/><mass value="0.8"/>
      <inertia ixx="0.003" ixy="0" ixz="0" iyy="0.003" iyz="0" izz="0.003"/></inertial>
    <collision><origin xyz="0.11 0 0"/><geometry><box size="0.22 0.05 0.05"/></geometry></collision>
    <visual><origin xyz="0.11 0 0"/><geometry><box size="0.22 0.05 0.05"/></geometry></visual>
  </link>
  <joint name="left_elbow_pitch" type="revolute">
    <parent link="left_upper_arm_link"/><child link="left_forearm_link"/>
    <origin xyz="0 0 -0.24"/><axis xyz="0 1 0"/>
    <limit lower="-2.2" upper="1.5" effort="20" velocity="10"/>
  </joint>
  <link name="left_wrist_link">
    <inertial><origin xyz="0.02 0 0"/><mass value="0.2"/>
      <inertia ixx="1e-4" ixy="0" ixz="0" iyy="1e-4" iyz="0" izz="1e-4"/></inertial>
    <collision><origin xyz="0.02 0 0"/><geometry><box size="0.04 0.05 0.03"/></geometry></collision>
    <visual><origin xyz="0.02 0 0"/><geometry><box size="0.04 0.05 0.03"/></geometry></visual>
  </link>
  <joint name="left_wrist_yaw" type="revolute">
    <parent link="left_forearm_link"/><child link="left_wrist_link"/>
    <origin xyz="0.22 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-1.4" upper="1.4" effort="10" velocity="10"/>
  </joint>
  <link name="left_hand_palm">
    <inertial><origin xyz="0.038 0 0"/><mass value="0.25"/>
      <inertia ixx="1e-4" ixy="0" ixz="0" iyy="1e-4" iyz="0" izz="1e-4"/></inertial>
    <collision><origin xyz="0.038 0 0"/>
      <geometry><box size="0.076 0.072 0.020"/></geometry></collision>
    <visual><origin xyz="0.038 0 0"/><geometry><box size="0.076 0.072 0.020"/></geometry></visual>
  </link>
  <joint name="left_hand_mount" type="fixed">
    <parent link="left_wrist_link"/><child link="left_hand_palm"/><origin xyz="0.04 0 0"/>
  </joint>
{lh_xml}

  <!-- Right arm + hand -->
  <link name="right_shoulder_link">
    <inertial><origin xyz="0 0 0"/><mass value="0.4"/>
      <inertia ixx="0.002" ixy="0" ixz="0" iyy="0.002" iyz="0" izz="0.002"/></inertial>
  </link>
  <joint name="right_shoulder_pitch" type="revolute">
    <parent link="torso_link"/><child link="right_shoulder_link"/>
    <origin xyz="0 -0.18 0.30"/><axis xyz="0 1 0"/>
    <limit lower="-2.5" upper="2.5" effort="30" velocity="10"/>
  </joint>
  <link name="right_upper_arm_link">
    <inertial><origin xyz="0 0 -0.12"/><mass value="1.0"/>
      <inertia ixx="0.005" ixy="0" ixz="0" iyy="0.005" iyz="0" izz="0.005"/></inertial>
    <collision><origin xyz="0 0 -0.12"/>
      <geometry><box size="0.06 0.06 0.24"/></geometry></collision>
    <visual><origin xyz="0 0 -0.12"/><geometry><box size="0.06 0.06 0.24"/></geometry></visual>
  </link>
  <joint name="right_shoulder_roll" type="revolute">
    <parent link="right_shoulder_link"/><child link="right_upper_arm_link"/>
    <origin xyz="0 0 0"/><axis xyz="1 0 0"/>
    <limit lower="-2.0" upper="1.5" effort="30" velocity="10"/>
  </joint>
  <link name="right_forearm_link">
    <inertial><origin xyz="0.11 0 0"/><mass value="0.8"/>
      <inertia ixx="0.003" ixy="0" ixz="0" iyy="0.003" iyz="0" izz="0.003"/></inertial>
    <collision><origin xyz="0.11 0 0"/><geometry><box size="0.22 0.05 0.05"/></geometry></collision>
    <visual><origin xyz="0.11 0 0"/><geometry><box size="0.22 0.05 0.05"/></geometry></visual>
  </link>
  <joint name="right_elbow_pitch" type="revolute">
    <parent link="right_upper_arm_link"/><child link="right_forearm_link"/>
    <origin xyz="0 0 -0.24"/><axis xyz="0 1 0"/>
    <limit lower="-2.2" upper="1.5" effort="20" velocity="10"/>
  </joint>
  <link name="right_wrist_link">
    <inertial><origin xyz="0.02 0 0"/><mass value="0.2"/>
      <inertia ixx="1e-4" ixy="0" ixz="0" iyy="1e-4" iyz="0" izz="1e-4"/></inertial>
    <collision><origin xyz="0.02 0 0"/><geometry><box size="0.04 0.05 0.03"/></geometry></collision>
    <visual><origin xyz="0.02 0 0"/><geometry><box size="0.04 0.05 0.03"/></geometry></visual>
  </link>
  <joint name="right_wrist_yaw" type="revolute">
    <parent link="right_forearm_link"/><child link="right_wrist_link"/>
    <origin xyz="0.22 0 0"/><axis xyz="0 0 1"/>
    <limit lower="-1.4" upper="1.4" effort="10" velocity="10"/>
  </joint>
  <link name="right_hand_palm">
    <inertial><origin xyz="0.038 0 0"/><mass value="0.25"/>
      <inertia ixx="1e-4" ixy="0" ixz="0" iyy="1e-4" iyz="0" izz="1e-4"/></inertial>
    <collision><origin xyz="0.038 0 0"/>
      <geometry><box size="0.076 0.072 0.020"/></geometry></collision>
    <visual><origin xyz="0.038 0 0"/><geometry><box size="0.076 0.072 0.020"/></geometry></visual>
  </link>
  <joint name="right_hand_mount" type="fixed">
    <parent link="right_wrist_link"/><child link="right_hand_palm"/><origin xyz="0.04 0 0"/>
  </joint>
{rh_xml}
</robot>
"""
    urdf_path = tmp_path / f"{name}.urdf"
    urdf_path.write_text(urdf_xml, encoding="utf-8")
    preset = RobotPreset(
        name=name,
        display_name=name,
        root_dir=tmp_path,
        urdf_path=urdf_path,
        ik_map={
            "pelvis": "pelvis",
            "spine": "torso_link",
            "head": "head_link",
            "left_hip": "left_thigh_link",
            "left_knee": "left_shin_link",
            "left_ankle": "left_foot_link",
            "right_hip": "right_thigh_link",
            "right_knee": "right_shin_link",
            "right_ankle": "right_foot_link",
            "left_shoulder": "left_upper_arm_link",
            "left_elbow": "left_forearm_link",
            "left_wrist": "left_wrist_link",
            "right_shoulder": "right_upper_arm_link",
            "right_elbow": "right_forearm_link",
            "right_wrist": "right_wrist_link",
        },
        feet={"left_contact_link": "left_foot_link", "right_contact_link": "right_foot_link"},
        dof_order=tuple(body_dofs + lh_moving + rh_moving),
    )
    return load_robot(preset, compile_mjcf=compile_mjcf)


def make_synthetic_hand_keypoints(
    num_frames: int = 12,
    *,
    side: str = "right",
    curl_schedule: NDArray[np.float64] | None = None,
    wrist_origin: tuple[float, float, float] = (0.30, -0.18, 0.90),
    wrist_shift_per_frame: tuple[float, float, float] = (0.002, 0.0, 0.001),
) -> NDArray[np.float64]:
    """Generate clean ``(T, 21, 3)`` human hand keypoints with smooth finger curl."""
    y_sign = 1.0 if side == "right" else -1.0
    if curl_schedule is None:
        curl = np.linspace(0.05, 0.9, num_frames)
    else:
        curl = np.asarray(curl_schedule, dtype=np.float64)
    specs = [
        ((0.025, 0.036 * y_sign, -0.008), (0.028, 0.024, 0.022), True),
        ((0.075, 0.028 * y_sign, 0.0), (0.032, 0.022, 0.018), False),
        ((0.078, 0.008 * y_sign, 0.0), (0.035, 0.024, 0.019), False),
        ((0.075, -0.012 * y_sign, 0.0), (0.032, 0.022, 0.018), False),
        ((0.070, -0.030 * y_sign, 0.0), (0.026, 0.018, 0.016), False),
    ]
    kp = np.zeros((num_frames, N_HAND_KEYPOINTS, 3), dtype=np.float64)
    w0 = np.asarray(wrist_origin, dtype=np.float64)
    dw = np.asarray(wrist_shift_per_frame, dtype=np.float64)
    for t in range(num_frames):
        w = w0 + t * dw
        kp[t, 0] = w
        ang = float(curl[t])
        for fi, ((mx, my, mz), (l1, l2, l3), is_thumb) in enumerate(specs):
            base = 1 + 4 * fi
            p1 = w + np.array([mx, my, mz])
            kp[t, base] = p1
            cur = p1.copy()
            cum = 0.0
            for seg_i, seg_l in enumerate((l1, l2, l3)):
                cum += ang * (0.7 if seg_i == 0 else 0.9)
                if is_thumb:
                    step = np.array([seg_l * np.cos(cum), -y_sign * seg_l * np.sin(cum), 0.0])
                else:
                    step = np.array([seg_l * np.cos(cum), 0.0, -seg_l * np.sin(cum)])
                cur = cur + step
                kp[t, base + 1 + seg_i] = cur
    return kp


def make_humanoid_with_hands_motion(
    num_frames: int = 12,
    *,
    fps: float = 30.0,
    with_object: bool = True,
) -> Motion:
    """Create a synthetic full-body + bimanual 21-KP motion (optionally holding a box)."""
    from hhtools.core.scene import SceneObject

    names = [
        "pelvis",
        "spine",
        "head",
        "left_hip",
        "left_knee",
        "left_ankle",
        "right_hip",
        "right_knee",
        "right_ankle",
        "left_shoulder",
        "left_elbow",
        "left_wrist",
        "right_shoulder",
        "right_elbow",
        "right_wrist",
    ]
    parents = [-1, 0, 1, 0, 3, 4, 0, 6, 7, 1, 9, 10, 1, 12, 13]
    h = Hierarchy.from_parent_indices(names, parents)
    pos = np.zeros((num_frames, len(names), 3), dtype=np.float32)
    quats = np.tile([0.0, 0.0, 0.0, 1.0], (num_frames, len(names), 1)).astype(np.float32)
    for t in range(num_frames):
        dz = 0.01 * np.sin(2.0 * np.pi * t / max(num_frames - 1, 1))
        pos[t] = np.array(
            [
                [0.0, 0.0, 0.80 + dz],  # pelvis
                [0.0, 0.0, 1.05 + dz],  # spine
                [0.0, 0.0, 1.38 + dz],  # head
                [0.0, 0.10, 0.74 + dz],  # l_hip
                [0.0, 0.10, 0.38 + dz],  # l_knee
                [0.0, 0.10, 0.04],  # l_ankle
                [0.0, -0.10, 0.74 + dz],  # r_hip
                [0.0, -0.10, 0.38 + dz],  # r_knee
                [0.0, -0.10, 0.04],  # r_ankle
                [0.0, 0.18, 1.18 + dz],  # l_shoulder
                [0.0, 0.18, 0.94 + dz],  # l_elbow
                [0.24, 0.18, 0.94 + dz],  # l_wrist
                [0.0, -0.18, 1.18 + dz],  # r_shoulder
                [0.0, -0.18, 0.94 + dz],  # r_elbow
                [0.24, -0.18, 0.94 + dz],  # r_wrist
            ],
            dtype=np.float32,
        )
    kp_r = make_synthetic_hand_keypoints(
        num_frames,
        side="right",
        wrist_origin=(0.28, -0.18, 0.94),
        wrist_shift_per_frame=(0.0, 0.0, 0.002),
    )
    kp_l = make_synthetic_hand_keypoints(
        num_frames,
        side="left",
        wrist_origin=(0.28, 0.18, 0.94),
        wrist_shift_per_frame=(0.0, 0.0, 0.002),
    )
    objects: list[SceneObject] = []
    if with_object:
        obj_pos = np.tile([0.36, 0.0, 0.92], (num_frames, 1)).astype(np.float32)
        obj_pos[:, 2] += (0.002 * np.arange(num_frames)).astype(np.float32)
        obj_quat = np.tile([0.0, 0.0, 0.0, 1.0], (num_frames, 1)).astype(np.float32)
        objects.append(
            SceneObject(
                name="crate",
                positions=obj_pos,
                quaternions=obj_quat,
                extents=np.array([0.14, 0.24, 0.14], dtype=np.float32),
                mesh_path=None,
                scale=1.0,
            )
        )
    return Motion(
        name="humanoid_hands_hoi",
        hierarchy=h,
        positions=pos,
        quaternions=quats,
        framerate=fps,
        objects=objects,
        meta={"hand_keypoints_right": kp_r, "hand_keypoints_left": kp_l},
    )
