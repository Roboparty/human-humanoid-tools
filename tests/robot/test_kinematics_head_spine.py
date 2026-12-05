from __future__ import annotations

from pathlib import Path

from hhtools.retarget.ik_mapping import resolve_ik_map
from hhtools.robot.base import RobotPreset
from hhtools.robot.kinematics import (
    effective_ik_map,
    infer_ik_map_from_kinematics,
    prepare_ik_map,
    validate_ik_map,
)
from hhtools.robot.scaffold import scaffold_preset


def _g1_like_urdf(path: Path) -> Path:
    path.write_text(
        """<robot name="g1_like">
  <link name="pelvis"/>
  <link name="waist_roll_link"/>
  <joint name="waist_roll_joint" type="revolute">
    <parent link="pelvis"/><child link="waist_roll_link"/>
    <origin xyz="-0.004 0 0.035"/><axis xyz="1 0 0"/>
    <limit lower="-0.5" upper="0.5" effort="10" velocity="2"/>
  </joint>
  <link name="torso_link"/>
  <joint name="waist_pitch_joint" type="revolute">
    <parent link="waist_roll_link"/><child link="torso_link"/>
    <origin xyz="0 0 0.019"/><axis xyz="0 1 0"/>
    <limit lower="-0.5" upper="0.5" effort="10" velocity="2"/>
  </joint>
  <link name="head_link"/>
  <joint name="head_joint" type="fixed">
    <parent link="torso_link"/><child link="head_link"/>
    <origin xyz="0.004 0 -0.054"/>
  </joint>
  <link name="left_shoulder_pitch_link"/>
  <joint name="left_shoulder_pitch_joint" type="revolute">
    <parent link="torso_link"/><child link="left_shoulder_pitch_link"/>
    <origin xyz="0 0.12 0.24"/><axis xyz="0 1 0"/>
    <limit lower="-2" upper="2" effort="10" velocity="2"/>
  </joint>
  <link name="left_elbow_link"/>
  <joint name="left_elbow_joint" type="revolute">
    <parent link="left_shoulder_pitch_link"/><child link="left_elbow_link"/>
    <origin xyz="0 0 -0.25"/><axis xyz="0 1 0"/>
    <limit lower="-2" upper="2" effort="10" velocity="2"/>
  </joint>
  <link name="left_wrist_link"/>
  <joint name="left_wrist_joint" type="revolute">
    <parent link="left_elbow_link"/><child link="left_wrist_link"/>
    <origin xyz="0 0 -0.22"/><axis xyz="0 1 0"/>
    <limit lower="-2" upper="2" effort="10" velocity="2"/>
  </joint>
  <link name="right_shoulder_pitch_link"/>
  <joint name="right_shoulder_pitch_joint" type="revolute">
    <parent link="torso_link"/><child link="right_shoulder_pitch_link"/>
    <origin xyz="0 -0.12 0.24"/><axis xyz="0 1 0"/>
    <limit lower="-2" upper="2" effort="10" velocity="2"/>
  </joint>
  <link name="right_elbow_link"/>
  <joint name="right_elbow_joint" type="revolute">
    <parent link="right_shoulder_pitch_link"/><child link="right_elbow_link"/>
    <origin xyz="0 0 -0.25"/><axis xyz="0 1 0"/>
    <limit lower="-2" upper="2" effort="10" velocity="2"/>
  </joint>
  <link name="right_wrist_link"/>
  <joint name="right_wrist_joint" type="revolute">
    <parent link="right_elbow_link"/><child link="right_wrist_link"/>
    <origin xyz="0 0 -0.22"/><axis xyz="0 1 0"/>
    <limit lower="-2" upper="2" effort="10" velocity="2"/>
  </joint>
  <link name="left_hip_roll_link"/>
  <joint name="left_hip_roll_joint" type="revolute">
    <parent link="pelvis"/><child link="left_hip_roll_link"/>
    <origin xyz="0 0.1 -0.05"/><axis xyz="1 0 0"/>
    <limit lower="-1" upper="1" effort="10" velocity="2"/>
  </joint>
  <link name="left_knee_link"/>
  <joint name="left_knee_joint" type="revolute">
    <parent link="left_hip_roll_link"/><child link="left_knee_link"/>
    <origin xyz="0 0 -0.35"/><axis xyz="0 1 0"/>
    <limit lower="0" upper="2" effort="10" velocity="2"/>
  </joint>
  <link name="left_ankle_roll_link"/>
  <joint name="left_ankle_roll_joint" type="revolute">
    <parent link="left_knee_link"/><child link="left_ankle_roll_link"/>
    <origin xyz="0 0 -0.35"/><axis xyz="1 0 0"/>
    <limit lower="-1" upper="1" effort="10" velocity="2"/>
  </joint>
  <link name="right_hip_roll_link"/>
  <joint name="right_hip_roll_joint" type="revolute">
    <parent link="pelvis"/><child link="right_hip_roll_link"/>
    <origin xyz="0 -0.1 -0.05"/><axis xyz="1 0 0"/>
    <limit lower="-1" upper="1" effort="10" velocity="2"/>
  </joint>
  <link name="right_knee_link"/>
  <joint name="right_knee_joint" type="revolute">
    <parent link="right_hip_roll_link"/><child link="right_knee_link"/>
    <origin xyz="0 0 -0.35"/><axis xyz="0 1 0"/>
    <limit lower="0" upper="2" effort="10" velocity="2"/>
  </joint>
  <link name="right_ankle_roll_link"/>
  <joint name="right_ankle_roll_joint" type="revolute">
    <parent link="right_knee_link"/><child link="right_ankle_roll_link"/>
    <origin xyz="0 0 -0.35"/><axis xyz="1 0 0"/>
    <limit lower="-1" upper="1" effort="10" velocity="2"/>
  </joint>
</robot>""",
        encoding="utf-8",
    )
    return path


def _actuated_head_urdf(path: Path) -> Path:
    path.write_text(
        """<robot name="headed_bot">
  <link name="base_link"/>
  <link name="waist_yaw_link"/>
  <joint name="waist_yaw_joint" type="revolute">
    <parent link="base_link"/><child link="waist_yaw_link"/>
    <origin xyz="0 0 -0.016"/><axis xyz="0 0 1"/>
    <limit lower="-1" upper="1" effort="10" velocity="2"/>
  </joint>
  <link name="torso_link"/>
  <joint name="torso_joint" type="fixed">
    <parent link="waist_yaw_link"/><child link="torso_link"/>
    <origin xyz="0 0 0.39"/>
  </joint>
  <link name="head_yaw_link"/>
  <joint name="head_yaw_joint" type="revolute">
    <parent link="torso_link"/><child link="head_yaw_link"/>
    <origin xyz="0 0 0.12"/><axis xyz="0 0 1"/>
    <limit lower="-1" upper="1" effort="10" velocity="2"/>
  </joint>
  <link name="head_pitch_link"/>
  <joint name="head_pitch_joint" type="revolute">
    <parent link="head_yaw_link"/><child link="head_pitch_link"/>
    <origin xyz="0 0 0.05"/><axis xyz="0 1 0"/>
    <limit lower="-0.5" upper="0.5" effort="10" velocity="2"/>
  </joint>
  <link name="rgbd_head_camera_link"/>
  <joint name="rgbd_head_camera_joint" type="fixed">
    <parent link="head_pitch_link"/><child link="rgbd_head_camera_link"/>
    <origin xyz="0.06 0 0.02"/>
  </joint>
  <link name="left_shoulder_pitch_link"/>
  <joint name="left_shoulder_pitch_joint" type="revolute">
    <parent link="torso_link"/><child link="left_shoulder_pitch_link"/>
    <origin xyz="0 0.15 0"/><axis xyz="0 1 0"/>
    <limit lower="-2" upper="2" effort="10" velocity="2"/>
  </joint>
  <link name="left_ankle_roll_link"/>
  <joint name="left_ankle_roll_joint" type="revolute">
    <parent link="base_link"/><child link="left_ankle_roll_link"/>
    <origin xyz="0 0.12 -0.85"/><axis xyz="1 0 0"/>
    <limit lower="-1" upper="1" effort="10" velocity="2"/>
  </joint>
</robot>""",
        encoding="utf-8",
    )
    return path


def test_g1_like_pelvis_origin_head_is_not_mapped_and_dropped_at_runtime(tmp_path: Path) -> None:
    urdf = _g1_like_urdf(tmp_path / "g1_like.urdf")

    inferred = infer_ik_map_from_kinematics(urdf)
    assert "head" not in inferred
    assert "spine" not in inferred

    scaffold = scaffold_preset(tmp_path, urdf)
    assert "head" not in scaffold.preset.ik_map
    assert "spine" not in scaffold.preset.ik_map

    # Pre-existing robot.yaml with head: head_link is flagged and stripped safely.
    legacy_map = dict(scaffold.preset.ik_map)
    legacy_map["head"] = "head_link"
    issues = validate_ik_map(urdf, legacy_map)
    assert any(issue.slot == "head" and "below chest" in issue.message for issue in issues)

    prepared, _ = prepare_ik_map(urdf, legacy_map)
    assert "head" not in prepared

    preset = RobotPreset(
        name="g1_like",
        display_name="G1 Like",
        root_dir=tmp_path,
        urdf_path=urdf,
        ik_map=legacy_map,
        weights=scaffold.preset.weights,
    )
    eff = effective_ik_map(preset)
    assert "head" not in eff

    mapping = resolve_ik_map(preset, ["pelvis", "torso_link", "head_link", "left_ankle_roll_link"])
    assert "head" not in mapping.canonical_names

    # Explicit t_offset lifting head_link up to actual head height (+0.45 m) is respected.
    compensated = dict(scaffold.preset.ik_map)
    compensated["head"] = {"t_body": "head_link", "t_offset": [0.0, 0.0, 0.45]}
    assert not any(issue.slot == "head" for issue in validate_ik_map(urdf, compensated))


def test_actuated_head_picks_distal_link_and_drops_below_hips_spine(tmp_path: Path) -> None:
    urdf = _actuated_head_urdf(tmp_path / "headed.urdf")

    scaffold = scaffold_preset(tmp_path, urdf)
    assert scaffold.preset.ik_map["head"] == "head_pitch_link"
    assert "spine" not in scaffold.preset.ik_map
    assert scaffold.preset.weights["t_weight"]["head"] == 0.3
    assert scaffold.preset.weights["r_weight"]["head"] == 0.3

    legacy_map = dict(scaffold.preset.ik_map)
    legacy_map["spine"] = "waist_yaw_link"
    issues = validate_ik_map(urdf, legacy_map)
    assert any(issue.slot == "spine" and "below hips" in issue.message for issue in issues)

    preset = RobotPreset(
        name="headed",
        display_name="Headed",
        root_dir=tmp_path,
        urdf_path=urdf,
        ik_map=legacy_map,
    )
    assert "spine" not in effective_ik_map(preset)
    assert effective_ik_map(preset)["head"] == "head_pitch_link"


def test_minimal_zero_origin_urdf_does_not_falsely_reject_head(tmp_path: Path) -> None:
    urdf = tmp_path / "minimal.urdf"
    urdf.write_text(
        """<robot name="minimal">
  <link name="pelvis"/>
  <link name="torso_link"/>
  <joint name="j1" type="fixed"><parent link="pelvis"/><child link="torso_link"/></joint>
  <link name="head_link"/>
  <joint name="j2" type="fixed"><parent link="torso_link"/><child link="head_link"/></joint>
</robot>""",
        encoding="utf-8",
    )
    ik_map = {"hips": "pelvis", "chest": "torso_link", "head": "head_link"}
    assert validate_ik_map(urdf, ik_map) == []
