# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for EMR Phase 4 Step 5: Two-stage whole-body HOI + dexterous hand integration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from dexterous_fixtures import (
    make_humanoid_with_hands_motion,
    write_humanoid_with_hands_urdf,
)

from hhtools.retarget.dexterous import discover_robot_hands, hand_descendant_links
from hhtools.retarget.frax_backend import (
    FraxConfig,
    FraxPipeline,
    FraxSceneConfig,
    FraxScenePipeline,
    frax_available,
    frax_config_for_preset,
)
from hhtools.retarget.frax_backend.hoi_two_stage import (
    HandStage,
    TwoStageHOIConfig,
    blend_poses,
    contact_blend,
    distance_blend,
    merge_hand_joints_into_q,
    pose_errors,
    refit_fingers,
    smooth_poses,
)
from hhtools.retarget.newton_basic.config import ScalerConfig
from hhtools.robot.base import RobotPreset


def test_two_stage_numpy_helpers_and_config_validation(tmp_path: Path) -> None:
    """Verify pure-NumPy blend/error/refit helpers and FraxConfig.hand_retarget_mode validation."""
    mask = np.array([False, False, True, True, False, False], dtype=bool)
    cb = contact_blend(mask, ramp=2)
    np.testing.assert_allclose(cb, [0.0, 0.5, 1.0, 1.0, 0.5, 0.0], atol=1e-12)

    db = distance_blend(np.array([0.02, 0.05, 0.15, 0.25, 0.40]), near_m=0.05, far_m=0.25)
    assert db[0] == pytest.approx(1.0)
    assert db[1] == pytest.approx(1.0)
    assert 0.4 < db[2] < 0.6
    assert db[3] == pytest.approx(0.0)
    assert db[4] == pytest.approx(0.0)

    p_id = np.broadcast_to(np.eye(4, dtype=np.float64), (5, 4, 4)).copy()
    p_shift = p_id.copy()
    p_shift[:, 0, 3] = 0.02
    bl = blend_poses(p_id, p_shift, np.linspace(0.0, 1.0, 5))
    np.testing.assert_allclose(bl[:, 0, 3], np.linspace(0.0, 0.02, 5), atol=1e-12)
    pos_mm, ang_deg = pose_errors(p_id, p_shift)
    np.testing.assert_allclose(pos_mm, 20.0, atol=1e-9)
    np.testing.assert_allclose(ang_deg, 0.0, atol=1e-9)

    sm = smooth_poses(bl, sigma=1.0)
    assert sm.shape == (5, 4, 4)

    plan_f = np.zeros((6, 3), dtype=np.float64)
    ref_f = np.ones((6, 3), dtype=np.float64)
    rmask = np.array([False, False, True, True, False, False], dtype=bool)
    out_f = refit_fingers(plan_f, ref_f, rmask, sigma=0.0)
    np.testing.assert_allclose(out_f[2:4], 1.0)
    np.testing.assert_allclose(out_f[0:2], 0.0)

    # FraxConfig validation & YAML parsing.
    assert FraxConfig().hand_retarget_mode == "off"
    for mode in ("off", "auto", "kp", "hm", "two_stage"):
        cfg = FraxConfig(hand_retarget_mode=mode)  # type: ignore[arg-type]
        assert cfg.hand_retarget_mode == mode
    with pytest.raises(ValueError, match="hand_retarget_mode"):
        FraxConfig(hand_retarget_mode="invalid")  # type: ignore[arg-type]

    preset = RobotPreset(
        name="cfg_test",
        display_name="cfg_test",
        root_dir=tmp_path,
        urdf_path=tmp_path / "dummy.urdf",
        meta={"retarget": {"frax": {"hand_retarget_mode": "two_stage"}}},
    )
    assert frax_config_for_preset(preset).hand_retarget_mode == "two_stage"


def _scaler_cfg_for(robot) -> ScalerConfig:
    return ScalerConfig(
        human_height_assumption=1.7,
        model_height=1.45,
        root_joint="pelvis",
        joint_scales={str(k): 1.0 for k in (robot.preset.ik_map or {})},
    )


def _save_zero_calibration(robot, tmp_path: Path) -> str:
    from hhtools.retarget.calibration import RobotRetargetCalibration, save_calibration

    cal_path = tmp_path / f"{robot.preset.name}_cal.yaml"
    save_calibration(
        RobotRetargetCalibration(
            robot=robot.preset.name,
            reference="smpl",
            calibrated_joint_q={name: 0.0 for name in robot.dof_names()},
            notes="phase4 test",
        ),
        cal_path,
    )
    return str(cal_path)


@pytest.mark.skipif(not frax_available(), reason="retarget-frax extra not installed")
def test_scene_free_frax_pipeline_dexterous_hands_and_mimic_coupling(tmp_path: Path) -> None:
    """Scene-free FraxPipeline solves body + coupled dexterous hands and enforces <mimic> laws."""
    robot = write_humanoid_with_hands_urdf(tmp_path, name="hum_coupled", coupled=True)
    motion = make_humanoid_with_hands_motion(num_frames=8, with_object=False)
    scaler_cfg = _scaler_cfg_for(robot)

    # 1. hand_retarget_mode="off": finger joints stay inactive, no hand_retarget meta.
    src_map = {str(k): str(k) for k in (robot.preset.ik_map or {})}
    pipe_off = FraxPipeline(
        robot,
        scaler_config=scaler_cfg,
        source_to_canonical=src_map,
        frax_config=FraxConfig.from_profile("emr", hand_retarget_mode="off"),
    )
    res_off = pipe_off.run(motion)
    assert "hand_retarget" not in res_off.meta
    assert np.all(np.isfinite(res_off.joint_q))

    # 2. hand_retarget_mode="auto": phalanges excluded from body proxies, fingers articulate!
    pipe_on = FraxPipeline(
        robot,
        scaler_config=scaler_cfg,
        source_to_canonical=src_map,
        frax_config=FraxConfig.from_profile("emr", hand_retarget_mode="auto"),
    )
    descendants = hand_descendant_links(robot)
    assert len(descendants) >= 20
    # Full collision geometry is retained before seeing a clip's active human hand data.
    res_on = pipe_on.run(motion)
    if pipe_on._last_active_frax_model.proxies is not None:
        assert descendants.isdisjoint(pipe_on._last_active_frax_model.proxies.capsules.keys())
    assert np.all(np.isfinite(res_on.joint_q))
    hr = res_on.meta["hand_retarget"]
    assert hr["status"] == "applied"
    assert set(hr["sides"]) == {"right", "left"}
    assert res_on.meta["frax"]["hand_excluded_sides"] == ["left", "right"]

    dof_idx = {n: i for i, n in enumerate(res_on.dof_names)}
    # Check right index MCP actuated joint flexes over time and PIP/DIP followers obey <mimic>.
    rh_mcp = res_on.joint_q[:, 7 + dof_idx["rh_index_mcp_joint"]]
    rh_pip = res_on.joint_q[:, 7 + dof_idx["rh_index_pip_joint"]]
    rh_dip = res_on.joint_q[:, 7 + dof_idx["rh_index_dip_joint"]]
    assert float(rh_mcp[-1] - rh_mcp[0]) > 0.10
    np.testing.assert_allclose(rh_pip, 1.1 * rh_mcp, atol=1e-5)
    np.testing.assert_allclose(rh_dip, 0.85 * rh_mcp, atol=1e-5)

    # Check graceful fallback on a clip without hand keypoints: collision geometry stays intact!
    motion_no_hands = make_humanoid_with_hands_motion(num_frames=6, with_object=False)
    motion_no_hands.meta = {}
    res_no_kp = pipe_on.run(motion_no_hands)
    assert res_no_kp.meta["hand_retarget"]["status"] == "no_human_hand_keypoints"
    assert res_no_kp.meta["frax"]["hand_excluded_sides"] == []
    if pipe_on._last_active_frax_model.proxies is not None:
        assert not descendants.isdisjoint(pipe_on._last_active_frax_model.proxies.capsules.keys())

    # Check graceful fallback on a non-hand robot (zero crash, zero joint drift vs off).
    from frax_toy_robot import write_toy_robot

    toy = write_toy_robot(tmp_path / "toy_no_hands")
    toy_src_map = {str(k): str(k) for k in (toy.preset.ik_map or {})}
    toy_src_map["pelvis"] = "hips"
    toy_src_map["spine"] = "chest"
    toy_scaler = ScalerConfig(
        human_height_assumption=1.7,
        model_height=1.45,
        root_joint="pelvis",
        joint_scales={
            "pelvis": 1.0,
            "spine": 1.0,
            **{str(k): 1.0 for k in (toy.preset.ik_map or {})},
        },
    )
    pipe_toy_off = FraxPipeline(
        toy,
        scaler_config=toy_scaler,
        source_to_canonical=toy_src_map,
        frax_config=FraxConfig.from_profile("emr", hand_retarget_mode="off"),
    )
    pipe_toy_auto = FraxPipeline(
        toy,
        scaler_config=toy_scaler,
        source_to_canonical=toy_src_map,
        frax_config=FraxConfig.from_profile("emr", hand_retarget_mode="auto"),
    )
    r_off = pipe_toy_off.run(motion)
    r_auto = pipe_toy_auto.run(motion)
    assert r_auto.meta["hand_retarget"]["status"] == "no_robot_hands"
    np.testing.assert_allclose(r_auto.joint_q, r_off.joint_q, atol=1e-6)


@pytest.mark.skipif(not frax_available(), reason="retarget-frax extra not installed")
def test_two_stage_hoi_scene_pipeline_end_to_end_and_refit(tmp_path: Path) -> None:
    """FraxScenePipeline with hand_retarget_mode='two_stage' runs Stage 1-3 + refit cleanly."""
    robot = write_humanoid_with_hands_urdf(tmp_path, name="hum_hoi_ts", coupled=True)
    motion = make_humanoid_with_hands_motion(num_frames=8, with_object=True)
    cal_path = _save_zero_calibration(robot, tmp_path)

    pipe = FraxScenePipeline.from_calibration(
        robot,
        motion,
        cal_path,
        frax_config=FraxConfig.from_profile("emr", hand_retarget_mode="two_stage"),
        scene_config=FraxSceneConfig.from_profile("emr", post_smoother=False, object_feedback=True),
    )
    res = pipe.run(motion)
    assert res.joint_q.shape == (8, 7 + len(robot.dof_names()))
    assert np.all(np.isfinite(res.joint_q))

    tasks = res.meta["frax"]["tasks"]
    assert "planned_palm" in tasks
    assert "relative_palm" in tasks
    assert res.meta["frax"]["hand_retarget_mode"] == "two_stage"
    hr = res.meta["hand_retarget"]
    assert hr["status"] == "applied"
    assert hr["resolved_mode"] == "two_stage"
    assert set(hr["sides"]) == {"right", "left"}

    # Verify fingers move and mimic followers stay exact in final exported joint_q.
    dof_idx = {n: i for i, n in enumerate(res.dof_names)}
    rh_mcp = res.joint_q[:, 7 + dof_idx["rh_index_mcp_joint"]]
    rh_pip = res.joint_q[:, 7 + dof_idx["rh_index_pip_joint"]]
    lh_mcp = res.joint_q[:, 7 + dof_idx["lh_index_mcp_joint"]]
    lh_pip = res.joint_q[:, 7 + dof_idx["lh_index_pip_joint"]]
    assert float(np.ptp(rh_mcp)) > 0.05 or float(np.max(np.abs(rh_mcp))) > 0.05
    np.testing.assert_allclose(rh_pip, 1.1 * rh_mcp, atol=1e-5)
    np.testing.assert_allclose(lh_pip, 1.1 * lh_mcp, atol=1e-5)

    # Explicitly test Stage 3 fixed-palm refit trigger when achieved palm misses target > refit_mm.
    stage = HandStage(
        robot,
        TwoStageHOIConfig(
            mode="two_stage",
            enable_surface_polish=False,
            enable_parts_projection=False,
            enable_refit=True,
            refit_mm=1.0,
            refit_deg=1.0,
        ),
    )
    plan = stage.solve(motion)
    assert plan is not None
    # Force full blend on all frames and perturb achieved palm by 15 mm via root shift.
    for side in plan.sides:
        plan.blend[side][:] = 1.0
    q_frax = pipe.frax_model.frax_q_from_joint_q(res.joint_q)
    q_frax[:, 2] += 0.025  # 25 mm Z miss triggers refit on every frame
    merged_q, refit_diag = stage.refit_and_merge(
        plan, pipe.frax_model, q_frax, res.joint_q, res.dof_names
    )
    assert refit_diag["refit_applied"] is True
    assert refit_diag["refit_frames_total"] >= 8
    assert np.all(np.isfinite(merged_q))


def test_merge_hand_joints_into_q_respects_coupling_and_limits(tmp_path: Path) -> None:
    """merge_hand_joints_into_q clamps actuated DOFs and expands mimic followers exactly."""
    robot = write_humanoid_with_hands_urdf(
        tmp_path, name="hum_merge_test", coupled=True, compile_mjcf=False
    )
    specs = discover_robot_hands(robot)
    dof_names = robot.dof_names()
    T = 4
    jq = np.zeros((T, 7 + len(dof_names)), dtype=np.float32)
    jq[:, 6] = 1.0  # identity root quat
    # Deliberately exceed upper limit to check clamping before coupling expansion.
    theta_r = np.full((T, specs["right"].n_actuated), 5.0, dtype=np.float64)
    theta_l = np.full((T, specs["left"].n_actuated), 0.4, dtype=np.float64)
    merged = merge_hand_joints_into_q(jq, dof_names, specs, {"right": theta_r, "left": theta_l})

    col = {n: i for i, n in enumerate(dof_names)}
    r_spec = specs["right"]
    idx_i = r_spec.actuated_joints.index("rh_index_mcp_joint")
    expected_mcp = float(r_spec.joint_upper[idx_i])
    np.testing.assert_allclose(merged[:, 7 + col["rh_index_mcp_joint"]], expected_mcp, atol=1e-5)
    np.testing.assert_allclose(
        merged[:, 7 + col["rh_index_pip_joint"]], 1.1 * expected_mcp, atol=1e-5
    )
    np.testing.assert_allclose(merged[:, 7 + col["lh_index_mcp_joint"]], 0.4, atol=1e-5)
    np.testing.assert_allclose(merged[:, 7 + col["lh_index_pip_joint"]], 0.44, atol=1e-5)
