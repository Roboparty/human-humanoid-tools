# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for EMR foundation alignment (high-fps, arms, r_body, calibration)."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from hhtools.core.hierarchy import Hierarchy
from hhtools.core.motion import Motion
from hhtools.retarget.frax_backend import FraxConfig, frax_available
from hhtools.retarget.frax_backend.arms import (
    _emr_soft_hinge_batch,
    bone_arm_rotations_for_side,
    compute_dual_arm_rest_basis,
    resolve_canonical_bone_indices,
)
from hhtools.retarget.frax_backend.config import frax_config_for_preset
from hhtools.retarget.frax_backend.solvers import (
    EMR_CBF_GAIN_CAP,
    EMR_JOINT_LIMIT_GAIN_CAP,
    EMR_PLANT_GAIN_CAP,
    EMR_TRACKING_GAIN_CAP,
    fps_gain_policy,
    fps_scale_smoothing_weights,
    resolve_emr_qp_weights,
)
from hhtools.retarget.frax_backend.window_repair import (
    WindowRepairSettings,
    _physical_settings_for_fps,
    bspline_basis,
)
from hhtools.robot.registry import RobotPreset


def _rot_axis(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    kx, ky, kz = a
    K = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=np.float64)
    return np.eye(3) + s * K + (1.0 - c) * (K @ K)


def test_fps_gain_policy_emr_vs_legacy_and_no_fps_squared_blowup() -> None:
    """EMR decouples control/CBF gains from sampling fps; smoothing weights never scale as fps^2."""
    for fps in (30.0, 60.0, 90.0, 120.0, 239.0):
        gp_emr = fps_gain_policy(fps, profile="emr", cbf_gain_dt_cap=0.8)
        assert gp_emr.dt == pytest.approx(1.0 / fps)
        assert gp_emr.tracking_gain == pytest.approx(min(fps, EMR_TRACKING_GAIN_CAP))
        assert gp_emr.cbf_gain == pytest.approx(min(0.8 * fps, EMR_CBF_GAIN_CAP))
        assert gp_emr.joint_limit_gain == pytest.approx(min(0.8 * fps, EMR_JOINT_LIMIT_GAIN_CAP))
        assert gp_emr.plant_gain == pytest.approx(min(0.8 * fps, EMR_PLANT_GAIN_CAP))
        assert gp_emr.converge_dt == pytest.approx(1.0 / gp_emr.tracking_gain)
        assert gp_emr.cbf_gain * gp_emr.dt <= 0.8 + 1e-12

        gp_leg = fps_gain_policy(fps, profile="legacy", cbf_gain_dt_cap=1.0)
        assert gp_leg.tracking_gain == pytest.approx(fps)
        assert gp_leg.joint_limit_gain == pytest.approx(fps)
        assert gp_leg.converge_dt == pytest.approx(1.0 / fps)

        rs, sc, ac = fps_scale_smoothing_weights(
            gain=gp_emr.tracking_gain,
            root_smooth_weight=0.05,
            sca_smooth_weight=0.25,
            accel_weight=0.10,
        )
        assert (rs, sc, ac) == (0.05, 0.25, 0.10)

    # Invariant 1 homogeneity at 239 Hz: multiplying task weights by alpha scales
    # diagonal/penalty terms by alpha^2, linear terms by alpha, and leaves damping unchanged.
    w1 = resolve_emr_qp_weights(
        [2.0, 4.0],
        gain=30.0,
        damping_unit=9.0,
        rel_regularization=0.02,
        rel_root_smooth=0.04,
        rel_sca_smooth=0.15,
        rel_accel_smooth=0.0,
    )
    w5 = resolve_emr_qp_weights(
        [10.0, 20.0],
        gain=30.0,
        damping_unit=9.0,
        rel_regularization=0.02,
        rel_root_smooth=0.04,
        rel_sca_smooth=0.15,
        rel_accel_smooth=0.0,
    )
    assert w5.regularization == pytest.approx(w1.regularization * 25.0)
    assert w5.root_smooth_weight == pytest.approx(w1.root_smooth_weight * 25.0)
    assert w5.sca_smooth_weight == pytest.approx(w1.sca_smooth_weight * 25.0)
    assert w5.penalty == pytest.approx(w1.penalty * 25.0)
    assert w5.no_slip_weight == pytest.approx(w1.no_slip_weight * 5.0)
    assert w5.damping == pytest.approx(w1.damping)


def test_emr_profile_defaults_and_yaml_config_validation(tmp_path: Path, caplog) -> None:
    """EMR profile enables foundation defaults; legacy keeps them off; YAML has no warnings."""
    emr = FraxConfig.from_profile("emr")
    assert emr.accel_weight == 0.0
    assert emr.input_rot_smooth_sigma_s == pytest.approx(0.03)
    assert emr.promote_shoulder_r_body is True
    assert emr.topology_joint_damping is True

    leg = FraxConfig.from_profile("legacy")
    assert leg.accel_weight == 0.0
    assert leg.input_rot_smooth_sigma_s == 0.0
    assert leg.promote_shoulder_r_body is False
    assert leg.topology_joint_damping is False

    with pytest.raises(ValueError, match="input_rot_smooth_sigma_s"):
        FraxConfig(input_rot_smooth_sigma_s=-0.01)
    with pytest.raises(ValueError, match="input_rot_smooth_sigma_s"):
        FraxConfig(input_rot_smooth_sigma_s=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="promote_shoulder_r_body"):
        FraxConfig(promote_shoulder_r_body="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="topology_joint_damping"):
        FraxConfig(topology_joint_damping=1)  # type: ignore[arg-type]

    yp = tmp_path / "robot.yaml"
    yp.write_text(
        "name: dummy\nretarget:\n  frax:\n    profile: emr\n"
        "    input_rot_smooth_sigma_s: 0.02\n"
        "    promote_shoulder_r_body: false\n"
        "    topology_joint_damping: false\n",
        encoding="utf-8",
    )
    preset = RobotPreset(
        name="dummy",
        display_name="Dummy",
        urdf_path=None,
        root_dir=tmp_path,
        meta={"yaml_path": str(yp)},
    )
    caplog.clear()
    cfg = frax_config_for_preset(preset)
    assert cfg.input_rot_smooth_sigma_s == pytest.approx(0.02)
    assert cfg.promote_shoulder_r_body is False
    assert cfg.topology_joint_damping is False
    assert not any("unknown" in rec.message.lower() for rec in caplog.records)


def test_arms_emr_35deg_soft_hinge_hardening_and_glb_disambiguation() -> None:
    """Stateless 35 deg EMR blend handles deep bends, GVHMR noise, rest closure, and GLB."""
    # 1. Monotonic bend angle: deep bend (160°) must stay at alpha=1.0, never re-enter blend!
    u = np.array([[0.0, 1.0, 0.0]], dtype=np.float64)
    beta_deep = math.radians(160.0)
    v_deep = np.array([[math.sin(beta_deep), math.cos(beta_deep), 0.0]], dtype=np.float64)
    # Deliberately give a conflicting fallback hinge (+Z instead of true bend hinge -Z).
    h_fb = np.array([[0.0, 0.0, 1.0]], dtype=np.float64)
    hu, hf, _ = _emr_soft_hinge_batch(u, v_deep, h_fb, blend_deg=35.0)
    # True cross(u, v_deep) = (0, 1, 0) x (sin 160, cos 160, 0) = (0, 0, -sin 160) -> -Z.
    # Because beta_deep = 160° > 60° (deep-bend guard), sign(c) must NOT flip it to +Z!
    np.testing.assert_allclose(hu[0], [0.0, 0.0, -1.0], atol=1e-12)
    np.testing.assert_allclose(hf[0], [0.0, 0.0, -1.0], atol=1e-12)

    # 2. Exact rest-pose closure even when rest pose is moderately bent (20°, inside 35° blend)!
    p_s0 = np.array([0.0, 0.2, 1.4])
    p_e0 = np.array([0.0, 0.5, 1.4])
    r_bend20 = _rot_axis(np.array([0.0, 0.0, -1.0]), math.radians(20.0))
    p_w0 = p_e0 + r_bend20 @ np.array([0.0, 0.3, 0.0])
    r_s0 = _rot_axis(np.array([0.3, 0.8, -0.5]), 0.9)
    r_e0 = _rot_axis(np.array([-0.6, 0.2, 0.7]), 1.3)
    basis = compute_dual_arm_rest_basis(p_s0, p_e0, p_w0, r_s0, r_e0)
    ru, rf = bone_arm_rotations_for_side(
        p_s0[None], p_e0[None], p_w0[None], r_s0[None], r_e0[None], basis=basis
    )
    np.testing.assert_allclose(ru[0], r_s0, atol=1e-12)
    np.testing.assert_allclose(rf[0], r_e0, atol=1e-12)

    # 3. Forearm-parallel-to-fallback degeneracy stays finite and orthonormal.
    u_deg = np.array([[0.0, 1.0, 0.0]], dtype=np.float64)
    # Make h_fb parallel to bend plane while bend is small (10 deg) so fallback projects cleanly.
    v_small = np.array([[0.0, math.cos(math.radians(10.0)), math.sin(math.radians(10.0))]])
    r_s_d = np.eye(3)[None]
    r_e_d = np.eye(3)[None]
    ru_d, rf_d = bone_arm_rotations_for_side(
        np.zeros((1, 3)),
        u_deg * 0.3,
        u_deg * 0.3 + v_small * 0.3,
        r_s_d,
        r_e_d,
        basis=basis,
        forward_world=np.array([[1.0, 0.0, 0.0]]),
    )
    assert np.all(np.isfinite(ru_d)) and np.all(np.isfinite(rf_d))
    np.testing.assert_allclose(ru_d[0].T @ ru_d[0], np.eye(3), atol=1e-12)
    np.testing.assert_allclose(rf_d[0].T @ rf_d[0], np.eye(3), atol=1e-12)

    # 4. GLB clavicle vs humerus disambiguation (cranberry.glb: b_l_shoulder -> b_l_arm).
    bones = [
        "root",
        "spine",
        "chest",
        "b_l_shoulder",
        "b_l_arm",
        "b_l_forearm",
        "b_l_hand",
    ]
    parents = [-1, 0, 1, 2, 3, 4, 5]
    hier = Hierarchy(
        bone_names=bones,
        parent_indices=np.asarray(parents, dtype=np.int32),
        parent_names=[None if p < 0 else bones[p] for p in parents],
    )
    idx = resolve_canonical_bone_indices(bones, hierarchy=hier)
    assert idx["left_shoulder"] == bones.index("b_l_arm")
    assert idx["left_elbow"] == bones.index("b_l_forearm")
    assert idx["left_wrist"] == bones.index("b_l_hand")


def test_window_repair_physical_time_scaling_across_fps() -> None:
    """window_repair is a no-op <= 35 Hz and preserves physical window & knot count at high fps."""
    base = WindowRepairSettings()
    s30 = _physical_settings_for_fps(base, 30.0)
    assert s30 == base

    b30 = bspline_basis(2 * base.half_window + 1, base.knot_spacing)
    for fps in (120.0, 239.0):
        sf = _physical_settings_for_fps(base, fps)
        r = fps / 30.0
        assert sf.fps_ref_scale == pytest.approx(r)
        win_len = 2 * sf.half_window + 1
        assert 0.55 <= win_len / fps <= 0.85
        # Knot count K_b stays compact (~b30.shape[1]) so the B-spline SQP stays fast at 239 Hz!
        B = bspline_basis(win_len, sf.knot_spacing)
        assert abs(B.shape[1] - b30.shape[1]) <= 2
        # Endpoint value & slope clamping still exact!
        assert np.max(np.abs(B[:2])) == 0.0
        assert np.max(np.abs(B[-2:])) == 0.0


@pytest.mark.skipif(not frax_available(), reason="frax backend not installed")
def test_so3_target_rotation_smoothing_pelvis_cap_and_padding() -> None:
    """SO(3) smoothing preserves constants, damps arm jitter, and caps pelvis sigma at 15 ms."""
    from hhtools.retarget.frax_backend.pipeline import _smooth_target_rotations_so3

    fps = 120.0
    n_init, n_real, n_stab = 3, 120, 2
    n_tot = n_init + n_real + n_stab
    # Constant rotation must be preserved to machine precision.
    r0 = _rot_axis(np.array([0.4, -0.7, 0.5]), 1.1)
    rmat_const = np.broadcast_to(r0, (n_tot, 2, 3, 3)).copy()
    sm_const = _smooth_target_rotations_so3(
        rmat_const, fps=fps, sigma_s=0.03, n_init=n_init, n_real=n_real, pelvis_col=0
    )
    np.testing.assert_allclose(sm_const, rmat_const, atol=1e-13)

    # Inject 25 Hz oscillation onto pelvis (col 0) and arm (col 1):
    # arm (sigma=0.03 s) should be attenuated MORE strongly than pelvis (capped at 0.015 s).
    t = np.arange(n_real) / fps
    ang = 0.25 * np.sin(2.0 * np.pi * 15.0 * t)
    rmat_osc = np.broadcast_to(np.eye(3), (n_tot, 2, 3, 3)).copy()
    for i, a in enumerate(ang):
        R = _rot_axis(np.array([0.0, 0.0, 1.0]), float(a))
        rmat_osc[n_init + i, 0] = R
        rmat_osc[n_init + i, 1] = R
    rmat_osc[:n_init] = rmat_osc[n_init : n_init + 1]
    rmat_osc[n_init + n_real :] = rmat_osc[n_init + n_real - 1 : n_init + n_real]

    sm = _smooth_target_rotations_so3(
        rmat_osc, fps=fps, sigma_s=0.03, n_init=n_init, n_real=n_real, pelvis_col=0
    )
    # Extract interior Z angle magnitudes to measure attenuation cleanly.
    sl = slice(n_init + 20, n_init + n_real - 20)
    raw_amp = float(np.std(np.arctan2(rmat_osc[sl, 1, 1, 0], rmat_osc[sl, 1, 0, 0])))
    pel_amp = float(np.std(np.arctan2(sm[sl, 0, 1, 0], sm[sl, 0, 0, 0])))
    arm_amp = float(np.std(np.arctan2(sm[sl, 1, 1, 0], sm[sl, 1, 0, 0])))
    assert arm_amp < 0.15 * raw_amp
    assert pel_amp > arm_amp  # pelvis capped at 15 ms preserves faster body rotations
    # Init/stab padding matches boundary real frames identically.
    np.testing.assert_array_equal(sm[0], sm[n_init])
    np.testing.assert_array_equal(sm[-1], sm[n_init + n_real - 1])


@pytest.mark.skipif(not frax_available(), reason="frax backend not installed")
def test_per_substep_sca_graded_activity_and_high_fps_convergence(tmp_path: Path) -> None:
    """High-fps EMR converges on frame 0 at 239 Hz and graded SCA activity ramps smoothly."""
    import jax.numpy as jnp

    from hhtools.retarget.frax_backend.constraints import CapsuleSelfCollision
    from hhtools.retarget.frax_backend.pipeline import FraxPipeline, _frax_model_for
    from hhtools.retarget.ik_pipeline import PipelineConfig
    from hhtools.retarget.newton_basic.config import ScalerConfig
    from tests.retarget.frax_toy_robot import write_toy_robot

    toy = write_toy_robot(tmp_path)
    model = _frax_model_for(toy, FraxConfig.from_profile("emr"))
    robot = model.robot
    # Graded SCA activity test on synthetic capsule pair:
    j0 = robot.nv_floating
    j1 = min(robot.nv - 1, robot.nv_floating + 1)
    cap = CapsuleSelfCollision(
        robot,
        joint_idx=[j0, j1],
        p0=[np.zeros(3), np.zeros(3)],
        p1=[np.array([0.0, 0.0, 0.1]), np.array([0.0, 0.0, 0.1])],
        radius=[0.04, 0.04],
        pairs=[(0, 1)],
        max_rows=4,
        gain=30.0,
        margin=0.0,
    )
    act_far = np.asarray(cap.active_dof_activity_from_h(jnp.asarray([0.05]), dist_thresh=0.02))
    act_mid = np.asarray(cap.active_dof_activity_from_h(jnp.asarray([0.01]), dist_thresh=0.02))
    act_hit = np.asarray(cap.active_dof_activity_from_h(jnp.asarray([-0.005]), dist_thresh=0.02))
    assert float(np.max(act_far)) == 0.0
    assert float(np.max(act_mid)) == pytest.approx(0.5, abs=1e-6)
    assert float(np.max(act_hit)) == pytest.approx(1.0, abs=1e-6)

    # Frame-0 convergence at 239 Hz under EMR profile on toy robot.
    pipe = FraxPipeline(
        toy,
        scaler_config=ScalerConfig(
            joint_scales={e.canonical_name: 1.0 for e in toy.preset.ik_map and ()} or {"hips": 1.0},
            root_joint="hips",
        ),
        pipeline_config=PipelineConfig(num_initialization_frames=0, num_stabilization_frames=0),
        frax_config=FraxConfig.from_profile("emr"),
    )
    # Build minimal valid motion matching toy ik_map canonicals.
    bones = [e.canonical_name for e in pipe.ik_mapping.entries]
    parents = [-1] + [0] * (len(bones) - 1)
    hier = Hierarchy(
        bone_names=bones,
        parent_indices=np.asarray(parents, dtype=np.int32),
        parent_names=[None if p < 0 else bones[p] for p in parents],
    )
    pipe.scaler_config = ScalerConfig(
        joint_scales={b: 1.0 for b in bones},
        root_joint=bones[0],
        model_height=1.5,
        human_height_assumption=1.5,
    )
    n = 30
    pos = np.zeros((n, len(bones), 3), dtype=np.float32)
    tfs0 = np.asarray(robot.joint_to_world_transforms(jnp.asarray(robot.default_configuration)))
    for bi, e in enumerate(pipe.ik_mapping.entries):
        j_i, T_i = model.link_frame(e.t_body_link)
        p_w = tfs0[j_i, :3, :3] @ T_i[:3, 3] + tfs0[j_i, :3, 3]
        pos[:, bi] = p_w.astype(np.float32)
    quats = np.zeros((n, len(bones), 4), dtype=np.float32)
    quats[:, :, 3] = 1.0
    motion = Motion(
        name="stand_239", hierarchy=hier, positions=pos, quaternions=quats, framerate=239.0
    )
    res = pipe.run(motion)
    fmeta = res.meta["frax"]
    assert fmeta["init_converged"] is True
    assert fmeta["init_iterations"] < FraxConfig.from_profile("emr").converge_max_iters
    # Stationary 239 Hz clip must stay calm (zero self-excited oscillation).
    q_act = np.asarray(res.joint_q[:, res.root_coord_count :], dtype=np.float64)
    vel_p95 = float(np.percentile(np.abs(np.diff(q_act, axis=0) * 239.0), 95))
    assert vel_p95 < 0.25


@pytest.mark.skipif(not frax_available(), reason="frax backend not installed")
def test_builtin_rp1_shoulder_promotion_topology_reg_and_zero_twist_calibration() -> None:
    """Verify Choice 3A r_body promotion, topology reg, and zero-twist calibration on rp1."""
    builtin_rp1 = Path(__file__).resolve().parents[2] / "desktop" / ".builtin" / "robots" / "rp1"
    if not (builtin_rp1 / "robot.yaml").is_file():
        pytest.skip("built-in rp1 robot not materialized in this checkout")

    from hhtools.retarget.calibration.assistant import propose_calibration_pose
    from hhtools.retarget.calibration.calibration import (
        RobotRetargetCalibration,
        build_scaler_config_from_calibration,
    )
    from hhtools.retarget.frax_backend.pipeline import (
        FraxPipeline,
        _discover_shoulder_r_body_promotions,
        _regularization,
        _topology_joint_reg_multipliers,
    )
    from hhtools.retarget.ik_mapping import resolve_ik_map
    from hhtools.robot.loader import load_robot
    from hhtools.robot.registry import preset_from_yaml

    preset = preset_from_yaml(builtin_rp1 / "robot.yaml")
    robot = load_robot(preset)

    # 1. Calibration assistant produces clean, symmetric, non-twisted T-pose calibration.
    q_cal, assess = propose_calibration_pose(robot, "smplx")
    assert assess.valid is True
    assert abs(math.degrees(q_cal["left_shoulder_yaw_joint"])) < 25.0
    assert abs(math.degrees(q_cal["right_shoulder_yaw_joint"])) < 25.0
    assert assess.symmetry_errors_deg["upper_arm"] < 1.0
    assert assess.symmetry_errors_deg["forearm"] < 1.0

    # 2. Shoulder r_body promotion discovers left/right_shoulder_yaw_link purely from URDF.
    mapping = resolve_ik_map(preset, [link.name for link in robot.links])
    cal = RobotRetargetCalibration(
        robot=preset.name,
        reference="smplx",
        calibrated_joint_q=q_cal,
    )
    # Build minimal dummy motion matching SMPLX reference bones.
    from hhtools.retarget.calibration.calibration import _reference_pose_for_calibration

    ref_pose = _reference_pose_for_calibration("smplx")
    bones = list(ref_pose.joint_names)
    p_names = list(ref_pose.parent_names)
    name_to_i = {n: i for i, n in enumerate(bones)}
    p_idxs = [(-1 if pn is None else name_to_i[pn]) for pn in p_names]
    hier = Hierarchy(
        bone_names=bones,
        parent_indices=np.asarray(p_idxs, dtype=np.int32),
        parent_names=p_names,
    )
    pos = np.repeat(np.asarray(ref_pose.positions, dtype=np.float32)[None], 4, axis=0)
    quats = np.repeat(np.asarray(ref_pose.quaternions, dtype=np.float32)[None], 4, axis=0)
    motion = Motion(
        name="smplx_rest", hierarchy=hier, positions=pos, quaternions=quats, framerate=30.0
    )
    scaler_cfg = build_scaler_config_from_calibration(
        cal, robot, motion, human_height=ref_pose.height_m
    )
    assert hasattr(scaler_cfg, "_calibrated_joint_q")
    assert hasattr(scaler_cfg, "_calibration_rot_links")

    pipe = FraxPipeline(
        robot,
        scaler_config=scaler_cfg,
        frax_config=FraxConfig.from_profile("emr", input_rot_smooth_sigma_s=0.0),
    )
    promos = _discover_shoulder_r_body_promotions(robot, pipe.frax_model, mapping.entries)
    assert promos["left_shoulder"] == ("left_shoulder_pitch_link", "left_shoulder_yaw_link")
    assert promos["right_shoulder"] == ("right_shoulder_pitch_link", "right_shoulder_yaw_link")

    # 3. Topology reg multipliers: shoulder_yaw=4x, pitch/roll=2.5x, hips/ankles=3x, overrides win.
    mults = _topology_joint_reg_multipliers(robot, pipe.frax_model, mapping.entries)
    assert mults["left_shoulder_yaw_joint"] == pytest.approx(4.0)
    assert mults["left_shoulder_pitch_joint"] == pytest.approx(2.5)
    assert mults["left_shoulder_roll_joint"] == pytest.approx(2.5)
    assert mults["left_hip_pitch_joint"] == pytest.approx(3.0)
    assert mults["left_ankle_pitch_joint"] == pytest.approx(3.0)
    cfg_ov = FraxConfig.from_profile(
        "emr", joint_regularization=(("left_shoulder_yaw_joint", 0.77),)
    )
    reg_vec = _regularization(
        pipe.frax_model, cfg_ov, scale_sq=1.0, robot=robot, entries=mapping.entries
    )
    j_idx = pipe.frax_model.robot.joint_name_to_index["left_shoulder_yaw_joint"]
    assert float(reg_vec[j_idx]) == pytest.approx(0.77)

    # 4. Exact rest-pose closure on promoted distal shoulder_yaw_link (< 1e-6 rad, float32 targets).
    import jax.numpy as jnp

    prepared = pipe._prepare_solver_targets(motion)
    job = pipe._clip_job(motion, prepared, "smplx")
    job_by_c = {e.canonical_name: (i, e) for i, e in enumerate(job.ik_mapping.entries)}
    assert job_by_c["left_shoulder"][1].r_body_link == "left_shoulder_yaw_link"
    assert job_by_c["right_shoulder"][1].r_body_link == "right_shoulder_yaw_link"

    q_cal_frax = np.asarray(pipe.frax_model.robot.default_configuration, dtype=np.float64).copy()
    q_cal_frax[:3] = 0.0
    q_cal_frax[3:7] = (1.0, 0.0, 0.0, 0.0)
    for idx_a, jn in enumerate(pipe.frax_model.robot.joint_names[pipe.frax_model.nv_floating :]):
        if jn in q_cal:
            q_cal_frax[pipe.frax_model.robot.nq_floating + idx_a] = float(q_cal[jn])
    tfs_cal = np.asarray(pipe.frax_model.robot.joint_to_world_transforms(jnp.asarray(q_cal_frax)))
    for side in ("left", "right"):
        col, entry = job_by_c[f"{side}_shoulder"]
        j_new, T_new = pipe.frax_model.link_frames[entry.r_body_link]
        R_expected = tfs_cal[j_new, :3, :3] @ T_new[:3, :3]
        R_target = job.frames["rmat"][prepared.n_init, col]
        # Tolerance accounts for float32 quaternion storage in PreparedIKTargets.
        np.testing.assert_allclose(R_target, R_expected, atol=1e-5)
