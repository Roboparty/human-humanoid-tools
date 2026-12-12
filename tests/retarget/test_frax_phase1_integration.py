# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""End-to-end Phase 1 integration tests (config, YAML round-trip, frame alignment, FraxPipeline)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from hhtools.retarget.frax_backend import FraxConfig, frax_available, frax_config_for_preset
from hhtools.retarget.frax_backend.collision import (
    CollisionSpec,
    dump_collision_spec,
    load_collision_spec,
)
from hhtools.robot.base import RobotPreset


def _preset_with_yaml(tmp_path: Path, frax_block: dict) -> RobotPreset:
    yp = tmp_path / "robot.yaml"
    yp.write_text(yaml.safe_dump({"retarget": {"frax": frax_block}}), encoding="utf-8")
    return RobotPreset(
        name="cfg_bot",
        display_name="Cfg Bot",
        root_dir=tmp_path,
        urdf_path=None,
        meta={"yaml_path": str(yp)},
    )


def test_frax_config_profile_expansion_precedence_and_validation(tmp_path: Path):
    # Direct construction retains legacy. Empty robot presets use EMR.
    cfg_default = FraxConfig()
    assert cfg_default.profile == "legacy"
    assert cfg_default.floor_mode == "spheres"
    assert cfg_default.self_collision_mode == "spheres"
    assert cfg_default.cbf_gain_dt_cap == 1.0
    assert frax_config_for_preset(_preset_with_yaml(tmp_path, {})) == FraxConfig.from_profile("emr")
    assert frax_config_for_preset(_preset_with_yaml(tmp_path, {"profile": "legacy"})) == cfg_default

    # Profile expansion via from_profile and with_overrides stay 100% consistent in both directions.
    cfg_emr = FraxConfig.from_profile("emr")
    assert FraxConfig().with_overrides(profile="emr") == cfg_emr
    assert cfg_emr.with_overrides(profile="legacy") == cfg_default
    # Non-profile overrides preserve robot.yaml fields untouched.
    preset_keep = _preset_with_yaml(tmp_path, {"regularization": 0.25, "self_collision_rows": 40})
    cfg_keep = frax_config_for_preset(preset_keep).with_overrides(floor_margin=0.01)
    assert cfg_keep.regularization == pytest.approx(0.25)
    assert cfg_keep.self_collision_rows == 40
    assert cfg_keep.floor_margin == pytest.approx(0.01)
    assert cfg_emr.profile == "emr"
    assert cfg_emr.floor_mode == "points"
    assert cfg_emr.floor_body_points is True
    assert cfg_emr.self_collision_mode == "capsules"
    assert cfg_emr.self_collision_margin == pytest.approx(0.002)
    assert cfg_emr.self_collision_zero_pose_clearance is True
    assert cfg_emr.self_collision_rows == 48
    assert cfg_emr.cbf_gain_dt_cap == pytest.approx(0.8)

    # Strict precedence: CLI override > robot.yaml > profile > legacy.
    preset = _preset_with_yaml(
        tmp_path,
        {"profile": "emr", "self_collision_rows": 36, "floor_body_rows_per_link": 3},
    )
    cfg = frax_config_for_preset(preset, self_collision_rows=24)
    assert cfg.profile == "emr"
    assert cfg.floor_mode == "points"  # from profile
    assert cfg.floor_body_rows_per_link == 3  # from robot.yaml
    assert cfg.self_collision_rows == 24  # CLI override wins

    # Validation errors name the bad field.
    with pytest.raises(ValueError, match="floor_mode"):
        frax_config_for_preset(_preset_with_yaml(tmp_path, {"floor_mode": "voxels"}))
    with pytest.raises(ValueError, match="self_collision_mode"):
        frax_config_for_preset(_preset_with_yaml(tmp_path, {"self_collision_mode": "meshes"}))
    with pytest.raises(ValueError, match="cbf_gain_dt_cap"):
        frax_config_for_preset(_preset_with_yaml(tmp_path, {"cbf_gain_dt_cap": 1.5}))
    with pytest.raises(ValueError, match="profile"):
        frax_config_for_preset(_preset_with_yaml(tmp_path, {"profile": "turbo"}))


def test_collision_yaml_emr_fields_round_trip(tmp_path: Path):
    spec = CollisionSpec(
        spheres={"pelvis": [((0.0, 0.0, 0.0), 0.08)]},
        self_collision_pairs=[("left_arm", "pelvis")],
        sole_links=("left_foot",),
        floor_points={"left_foot": [(0.1, 0.04, -0.02), (-0.1, -0.04, -0.02)]},
        capsules={"left_arm": [((0.0, 0.0, 0.0), (0.0, 0.0, -0.25), 0.035)]},
        exclude_pairs=[("left_arm", "right_arm")],
    )
    p = tmp_path / "frax_collision.yaml"
    p.write_text(dump_collision_spec(spec), encoding="utf-8")
    loaded = load_collision_spec(p)
    assert loaded.signature() == spec.signature()
    assert loaded.floor_points == spec.floor_points
    assert loaded.capsules == spec.capsules
    assert loaded.exclude_pairs == spec.exclude_pairs


_MINI_HUMANOID_URDF = """<?xml version="1.0"?>
<robot name="mini_phase1_bot">
  <link name="pelvis">
    <inertial><origin xyz="0 0 0"/><mass value="5.0"/>
      <inertia ixx="0.05" ixy="0" ixz="0" iyy="0.05" iyz="0" izz="0.05"/>
    </inertial>
    <collision>
      <origin xyz="0 0 0.05"/>
      <geometry><box size="0.18 0.24 0.22"/></geometry>
    </collision>
  </link>
  <link name="left_thigh">
    <inertial><origin xyz="0 0 -0.15"/><mass value="2.0"/>
      <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/>
    </inertial>
    <collision>
      <origin xyz="0 0 -0.15"/>
      <geometry><cylinder radius="0.045" length="0.28"/></geometry>
    </collision>
  </link>
  <joint name="left_hip_pitch" type="revolute">
    <parent link="pelvis"/><child link="left_thigh"/>
    <origin xyz="0 0.10 -0.08"/><axis xyz="0 1 0"/>
    <limit lower="-1.4" upper="1.4" effort="40" velocity="8"/>
  </joint>
  <link name="left_foot">
    <inertial><origin xyz="0 0 -0.02"/><mass value="1.0"/>
      <inertia ixx="0.005" ixy="0" ixz="0" iyy="0.005" iyz="0" izz="0.005"/>
    </inertial>
    <collision>
      <origin xyz="0.02 0 -0.02"/>
      <geometry><box size="0.20 0.09 0.04"/></geometry>
    </collision>
  </link>
  <joint name="left_ankle_pitch" type="revolute">
    <parent link="left_thigh"/><child link="left_foot"/>
    <origin xyz="0 0 -0.32"/><axis xyz="0 1 0"/>
    <limit lower="-0.8" upper="0.8" effort="20" velocity="8"/>
  </joint>

  <link name="right_thigh">
    <inertial><origin xyz="0 0 -0.15"/><mass value="2.0"/>
      <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/>
    </inertial>
    <collision>
      <origin xyz="0 0 -0.15"/>
      <geometry><cylinder radius="0.045" length="0.28"/></geometry>
    </collision>
  </link>
  <joint name="right_hip_pitch" type="revolute">
    <parent link="pelvis"/><child link="right_thigh"/>
    <origin xyz="0 -0.10 -0.08"/><axis xyz="0 1 0"/>
    <limit lower="-1.4" upper="1.4" effort="40" velocity="8"/>
  </joint>
  <link name="right_foot">
    <inertial><origin xyz="0 0 -0.02"/><mass value="1.0"/>
      <inertia ixx="0.005" ixy="0" ixz="0" iyy="0.005" iyz="0" izz="0.005"/>
    </inertial>
    <collision>
      <origin xyz="0.02 0 -0.02"/>
      <geometry><box size="0.20 0.09 0.04"/></geometry>
    </collision>
  </link>
  <joint name="right_ankle_pitch" type="revolute">
    <parent link="right_thigh"/><child link="right_foot"/>
    <origin xyz="0 0 -0.32"/><axis xyz="0 1 0"/>
    <limit lower="-0.8" upper="0.8" effort="20" velocity="8"/>
  </joint>

  <link name="left_arm">
    <inertial><origin xyz="0 0 -0.14"/><mass value="1.0"/>
      <inertia ixx="0.008" ixy="0" ixz="0" iyy="0.008" iyz="0" izz="0.008"/>
    </inertial>
    <collision>
      <origin xyz="0 0 -0.14"/>
      <geometry><cylinder radius="0.035" length="0.26"/></geometry>
    </collision>
  </link>
  <joint name="left_shoulder_roll" type="revolute">
    <parent link="pelvis"/><child link="left_arm"/>
    <origin xyz="0 0.18 0.12"/><axis xyz="1 0 0"/>
    <limit lower="-1.2" upper="1.2" effort="20" velocity="8"/>
  </joint>
</robot>
"""


@pytest.mark.skipif(not frax_available(), reason="FRAX / JAX dependencies unavailable")
def test_phase1_end_to_end_pipeline_frame_alignment_and_non_regression(tmp_path: Path):
    import mujoco

    from hhtools.analysis.emr_eval import evaluate_retargeted_motion
    from hhtools.core.hierarchy import Hierarchy
    from hhtools.core.motion import Motion
    from hhtools.retarget.frax_backend import FraxPipeline
    from hhtools.retarget.frax_backend.constraints import PointFloorConstraint
    from hhtools.retarget.frax_backend.pipeline import _sanitize_nonfinite_frames
    from hhtools.retarget.ik_pipeline import PipelineConfig
    from hhtools.retarget.newton_basic.config import ScalerConfig
    from hhtools.robot.loader import ensure_mujoco_model, load_robot

    urdf = tmp_path / "mini_phase1_bot.urdf"
    urdf.write_text(_MINI_HUMANOID_URDF, encoding="utf-8")
    preset = RobotPreset(
        name="mini_phase1_bot",
        display_name="Mini Phase 1 Bot",
        root_dir=tmp_path,
        urdf_path=urdf,
        dof_order=[
            "left_hip_pitch",
            "left_ankle_pitch",
            "right_hip_pitch",
            "right_ankle_pitch",
            "left_shoulder_roll",
        ],
        ik_map={
            "hips": "pelvis",
            "left_hip": "left_thigh",
            "left_ankle": "left_foot",
            "right_hip": "right_thigh",
            "right_ankle": "right_foot",
            "left_wrist": "left_arm",
        },
        feet={"left_contact_link": "left_foot", "right_contact_link": "right_foot"},
    )
    robot = load_robot(preset)
    joints = ["hips", "left_hip", "left_ankle", "right_hip", "right_ankle", "left_wrist"]
    scaler_cfg = ScalerConfig(
        human_height_assumption=1.7,
        model_height=0.60,
        joint_scales={j: 1.0 for j in joints},
    )
    pipe_cfg = PipelineConfig()

    # Build a simple 12-frame standing + slight squat motion.
    T = 12
    pos = np.zeros((T, len(joints), 3), dtype=np.float32)
    quat = np.zeros((T, len(joints), 4), dtype=np.float32)
    quat[..., 3] = 1.0  # xyzw identity
    phase = np.linspace(0.0, np.pi, T)
    pelvis_z = 0.44 - 0.04 * np.sin(phase)
    pos[:, 0, :] = np.column_stack([np.zeros(T), np.zeros(T), pelvis_z])
    pos[:, 1, :] = np.column_stack([np.zeros(T), np.full(T, 0.10), pelvis_z - 0.08])
    pos[:, 2, :] = np.column_stack([np.zeros(T), np.full(T, 0.10), np.full(T, 0.04)])
    pos[:, 3, :] = np.column_stack([np.zeros(T), np.full(T, -0.10), pelvis_z - 0.08])
    pos[:, 4, :] = np.column_stack([np.zeros(T), np.full(T, -0.10), np.full(T, 0.04)])
    pos[:, 5, :] = np.column_stack([np.zeros(T), np.full(T, 0.18), pelvis_z + 0.02])
    motion = Motion(
        name="mini_squat",
        hierarchy=Hierarchy(
            bone_names=joints,
            parent_indices=np.array([-1, 0, 1, 0, 3, 0], dtype=np.int32),
            parent_names=[None, "hips", "left_hip", "hips", "right_hip", "hips"],
        ),
        positions=pos,
        quaternions=quat,
        framerate=30.0,
    )

    # 1. Legacy pipeline: zero proxies built, postprocess policy stays None.
    pipe_legacy = FraxPipeline(
        robot,
        scaler_config=scaler_cfg,
        pipeline_config=pipe_cfg,
        frax_config=FraxConfig(),
    )
    assert pipe_legacy.frax_model.proxies is None
    assert pipe_legacy._postprocess_policy() is None
    res_legacy = pipe_legacy.run(motion)
    assert np.all(np.isfinite(res_legacy.joint_q))
    assert res_legacy.meta["frax"]["profile"] == "legacy"
    assert res_legacy.meta["frax"]["floor_mode"] == "spheres"

    # 2. EMR Phase 1 pipeline (points + body_points + capsules + zero_pose_clearance + cap 0.8).
    pipe_emr = FraxPipeline(
        robot,
        scaler_config=scaler_cfg,
        pipeline_config=pipe_cfg,
        frax_config=FraxConfig.from_profile("emr"),
    )
    assert pipe_emr.frax_model.proxies is not None
    emr_post = pipe_emr._postprocess_policy()
    assert emr_post is not None
    assert emr_post.enable_per_frame_foot_height_clamp is False

    # Verify exact frame alignment: frax PointFloorConstraint min-z at q0 == MuJoCo zero-pose min-z!
    mj_model = ensure_mujoco_model(robot)
    mj_data = mujoco.MjData(mj_model)
    mj_data.qpos[:] = 0.0
    mujoco.mj_kinematics(mj_model, mj_data)
    bid_lf = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "left_foot")
    mj_lf_min_z = float(mj_data.xpos[bid_lf, 2]) - 0.04  # box origin z=-0.02, half-height=0.02

    j_lf, T_lf = pipe_emr.frax_model.link_frame("left_foot")
    pts_lf = pipe_emr.frax_model.proxies.foot_floor_points["left_foot"]
    pts_lf_j = pts_lf @ T_lf[:3, :3].T + T_lf[:3, 3]
    pfc = PointFloorConstraint(
        pipe_emr.frax_model.robot, [j_lf] * len(pts_lf_j), pts_lf_j, max_rows=None, gain=1.0
    )
    import jax.numpy as jnp

    tfs0 = pipe_emr.frax_model.robot.joint_to_world_transforms(
        jnp.asarray(pipe_emr.frax_model.robot.default_configuration, dtype=jnp.float64)
    )
    frax_lf_min_z = float(np.min(np.asarray(pfc.heights(tfs0)[0])))
    assert frax_lf_min_z == pytest.approx(mj_lf_min_z, abs=1e-5)

    res_emr = pipe_emr.run(motion)
    assert np.all(np.isfinite(res_emr.joint_q))
    fmeta = res_emr.meta["frax"]
    assert fmeta["profile"] == "emr"
    assert "floor_points" in fmeta["constraints"]
    assert "floor_body_points" in fmeta["constraints"]
    assert "self_collision_capsules" in fmeta["constraints"]
    assert fmeta["nonfinite_fallback_frames"] == 0
    assert "proxy_meta" in fmeta

    # Phase 0 mesh evaluator runs cleanly on Phase 1 output with negligible floor penetration.
    ev = evaluate_retargeted_motion(robot, res_emr, source_motion=motion)
    assert ev.floor_pen_max_mm < 5.0
    assert ev.limit_violation_rad < 1e-4

    # 3. LinkPairSelfCollision mode also solves cleanly end-to-end.
    pipe_links = FraxPipeline(
        robot,
        scaler_config=scaler_cfg,
        pipeline_config=pipe_cfg,
        frax_config=FraxConfig(
            self_collision_mode="links", self_collision_zero_pose_clearance=True
        ),
    )
    res_links = pipe_links.run(motion)
    assert np.all(np.isfinite(res_links.joint_q))
    assert "self_collision_links" in res_links.meta["frax"]["constraints"]

    # 4. Non-finite sanitizer forward-fills NaN frames without crashing.
    q_bad = np.array([[1.0, 2.0], [np.nan, 0.0], [3.0, 4.0]])
    n_bad = _sanitize_nonfinite_frames(q_bad, np.array([0.0, 0.0]))
    assert n_bad == 1
    np.testing.assert_allclose(q_bad[1], [1.0, 2.0])


def test_foot_descendant_ground_deficit_handles_lower_descendant_and_virtual_contact():
    from types import SimpleNamespace

    from hhtools.retarget.frax_backend.pipeline import _foot_descendant_ground_deficit_m

    class _FakeRobot:
        default_configuration = np.zeros(7, dtype=np.float64)

        def joint_to_world_transforms(self, _q):
            t0 = np.eye(4, dtype=np.float64)
            t1 = np.eye(4, dtype=np.float64)
            t1[2, 3] = -0.05  # descendant sole sits 50 mm lower than contact link
            return np.stack([t0, t1], axis=0)

    preset = SimpleNamespace(
        feet={"left_contact_link": "left_ankle_roll"},
        ik_map={},
    )
    urdf_robot = SimpleNamespace(preset=preset)
    cfg = FraxConfig.from_profile("emr")

    # Case 1: contact link has its own mesh at z=0, descendant sole sits at z=-0.055.
    model_with_mesh = SimpleNamespace(
        robot=_FakeRobot(),
        link_frames={
            "left_ankle_roll": (0, np.eye(4, dtype=np.float64)),
            "left_foot_sole": (1, np.eye(4, dtype=np.float64)),
        },
        proxies=SimpleNamespace(
            foot_floor_points={
                "left_ankle_roll": np.array([[0.0, 0.0, -0.005]], dtype=np.float64),
                "left_foot_sole": np.array([[0.0, 0.0, -0.005]], dtype=np.float64),
            }
        ),
    )
    assert _foot_descendant_ground_deficit_m(urdf_robot, model_with_mesh, cfg) == pytest.approx(
        0.05, abs=1e-6
    )

    # Case 2: contact link is virtual (no mesh in foot_floor_points); uses link origin z=0.
    model_virtual = SimpleNamespace(
        robot=_FakeRobot(),
        link_frames=model_with_mesh.link_frames,
        proxies=SimpleNamespace(
            foot_floor_points={
                "left_foot_sole": np.array([[0.0, 0.0, -0.005]], dtype=np.float64),
            }
        ),
    )
    assert _foot_descendant_ground_deficit_m(urdf_robot, model_virtual, cfg) == pytest.approx(
        0.055, abs=1e-6
    )

    # Case 3: legacy spheres floor mode returns 0.0.
    assert _foot_descendant_ground_deficit_m(urdf_robot, model_with_mesh, FraxConfig()) == 0.0


def test_config_and_collision_input_validation(tmp_path: Path):
    # Bare FraxConfig(profile="emr") must fail fast instead of creating a silent hybrid config.
    with pytest.raises(ValueError, match="from_profile"):
        FraxConfig(profile="emr")

    # Dict-form ik_map using {"t_body": ...} resolves foot contact links in proxies & deficit.
    from types import SimpleNamespace

    from hhtools.retarget.frax_backend.proxies import _foot_descendant_links

    fake_robot = SimpleNamespace(
        preset=SimpleNamespace(
            feet={},
            ik_map={
                "left_ankle": {"t_body": "l_foot", "r_body": "l_foot"},
                "right_ankle": {"t_body": "r_foot"},
            },
            urdf_path=None,
        )
    )
    assert _foot_descendant_links(fake_robot) == ("l_foot", "r_foot")

    # Boolean values must not silently coerce to integer config counts.
    with pytest.raises(ValueError, match="floor_body_rows_per_link"):
        FraxConfig(floor_body_rows_per_link=True)
    with pytest.raises(ValueError, match="self_collision_rows"):
        frax_config_for_preset(_preset_with_yaml(tmp_path, {"self_collision_rows": True}))

    # String coordinates like "123" must be rejected by collision YAML parser.
    bad_yaml = tmp_path / "bad_coll.yaml"
    bad_yaml.write_text('collision_spheres: {}\nfloor_points:\n  left_foot: ["123"]\n')
    with pytest.raises(ValueError, match="invalid floor point"):
        load_collision_spec(bad_yaml)

    # Newly added YAML capsules get paired cleanly with existing links.
    from hhtools.retarget.frax_backend.pipeline import _apply_yaml_proxy_overrides
    from hhtools.retarget.frax_backend.proxies import CapsuleSpec, RobotGeometryProxies

    base_p = RobotGeometryProxies(
        robot_name="bot",
        content_hash="abc",
        foot_links=(),
        foot_floor_points={},
        body_floor_points={},
        capsules={"a": (CapsuleSpec((0.0, 0.0, 0.0), (0.0, 0.0, 0.1), 0.03),)},
        capsule_pairs=(),
        exclude_pairs=(),
    )
    override_spec = CollisionSpec(
        spheres={},
        capsules={"b": [((0.0, 0.0, 0.0), (0.0, 0.0, 0.1), 0.03)]},
    )
    merged = _apply_yaml_proxy_overrides(base_p, override_spec)
    assert ("a", "b") in merged.capsule_pairs


