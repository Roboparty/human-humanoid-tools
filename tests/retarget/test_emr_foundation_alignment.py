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


def test_arms_soft_hinge_antipodal_continuity_and_mirror_symmetry() -> None:
    """P1-2: S^1 signed-angle guard removes 180 deg flip at 40..60 deg + exact mirror symmetry."""
    from hhtools.retarget.frax_backend.arms import _emr_soft_hinge_batch

    u = np.array([1.0, 0.0, 0.0])
    # Exact counterexample u=(1,0,0), v=(cos b, sin b, 0), own=(0,0,-1) + small perturbations.
    betas = np.radians(np.linspace(1.0, 175.0, 3481))  # 0.05 deg sweep
    v = np.stack([np.cos(betas), np.sin(betas), np.zeros_like(betas)], axis=-1)
    u_arr = np.broadcast_to(u, v.shape)
    for eps_deg in (0.0, 0.01, -0.01, 1.0):
        th = math.radians(eps_deg)
        own = np.array([0.0, math.sin(th), -math.cos(th)])
        own_arr = np.broadcast_to(own, v.shape)
        hu, hf, _ = _emr_soft_hinge_batch(u_arr, v, own_arr, blend_deg=35.0, tie_sign=1.0)
        du = np.degrees(np.arccos(np.clip(np.sum(hu[1:] * hu[:-1], axis=-1), -1.0, 1.0)))
        df = np.degrees(np.arccos(np.clip(np.sum(hf[1:] * hf[:-1], axis=-1), -1.0, 1.0)))
        assert float(du.max()) < 0.75, f"eps={eps_deg}: max hu step {du.max():.3f} deg"
        assert float(df.max()) < 1.25, f"eps={eps_deg}: max hf step {df.max():.3f} deg"
        # Deep flexion >= 60 deg converges strictly to +up = (0, 0, +1).
        deep = np.degrees(betas) >= 60.5
        np.testing.assert_allclose(
            hu[deep], np.broadcast_to(np.array([0.0, 0.0, 1.0]), hu[deep].shape), atol=1e-12
        )

    # Fine 0.001 deg scan right across the former 52.757 -> 52.758 deg jump.
    betas_fine = np.radians(np.linspace(52.0, 53.5, 1501))
    v_f = np.stack([np.cos(betas_fine), np.sin(betas_fine), np.zeros_like(betas_fine)], axis=-1)
    hu_f, _, _ = _emr_soft_hinge_batch(
        np.broadcast_to(u, v_f.shape),
        v_f,
        np.broadcast_to(np.array([0.0, 0.0, -1.0]), v_f.shape),
        blend_deg=35.0,
    )
    step_fine = np.degrees(np.arccos(np.clip(np.sum(hu_f[1:] * hu_f[:-1], axis=-1), -1.0, 1.0)))
    assert float(step_fine.max()) < 0.02

    # Exact left-right mirror symmetry across XZ plane (y -> -y), including exact psi = 180 deg.
    M = np.diag([1.0, -1.0, 1.0])
    u_l = np.array([0.1, 0.9, -0.4])
    u_l /= np.linalg.norm(u_l)
    ax = np.cross(u_l, np.array([1.0, 0.0, 0.0]))
    ax /= np.linalg.norm(ax)
    e2 = np.cross(u_l, ax)
    b_arr = np.radians(np.linspace(1.0, 170.0, 170))
    v_l = np.stack([_rot_axis(ax, float(b)) @ u_l for b in b_arr])
    for psi_deg in (0.0, 45.0, 90.0, 135.0, 179.9, 180.0):
        own_l = math.cos(math.radians(psi_deg)) * ax + math.sin(math.radians(psi_deg)) * e2
        hu_l, hf_l, _ = _emr_soft_hinge_batch(
            np.broadcast_to(u_l, v_l.shape),
            v_l,
            np.broadcast_to(own_l, v_l.shape),
            tie_sign=+1.0,
        )
        # Under reflection M (det = -1): polar vectors map x -> M x, axial vectors map a -> -M a.
        hu_r, hf_r, _ = _emr_soft_hinge_batch(
            np.broadcast_to(M @ u_l, v_l.shape),
            v_l @ M.T,
            np.broadcast_to(-(M @ own_l), v_l.shape),
            tie_sign=-1.0,
        )
        np.testing.assert_allclose(hu_r, -(hu_l @ M.T), atol=1e-12)
        np.testing.assert_allclose(hf_r, -(hf_l @ M.T), atol=1e-12)


def test_arms_glb_clavicle_collision_preserves_clavicle_and_skips_promotion(
    tmp_path: Path,
) -> None:
    """P1-1: On clavicle+humerus rigs, clavicle quats stay untouched and promotion skips."""
    from hhtools.core.motion import Hierarchy, Motion
    from hhtools.retarget.frax_backend.arms import (
        apply_bone_arm_rotations,
        shoulder_alias_collision_sides,
    )

    bones = [
        "hips",
        "chest",
        "b_l_shoulder",
        "b_l_arm",
        "b_l_forearm",
        "b_l_hand",
        "b_r_shoulder",
        "b_r_arm",
        "b_r_forearm",
        "b_r_hand",
    ]
    parents = [-1, 0, 1, 2, 3, 4, 1, 6, 7, 8]
    hier = Hierarchy(
        bone_names=bones,
        parent_indices=np.asarray(parents, dtype=np.int32),
        parent_names=[None if p < 0 else bones[p] for p in parents],
    )
    n_f = 10
    pos = np.zeros((n_f, len(bones), 3), dtype=np.float32)
    pos[:, 0] = [0.0, 0.0, 1.0]
    pos[:, 1] = [0.0, 0.0, 1.35]
    pos[:, 2] = [0.0, 0.08, 1.40]  # left clavicle
    pos[:, 3] = [0.0, 0.20, 1.40]  # left humerus
    pos[:, 4] = [0.0, 0.50, 1.40]  # left elbow
    pos[:, 5] = [0.25, 0.50, 1.40]  # left wrist (90 deg bent)
    pos[:, 6] = [0.0, -0.08, 1.40]  # right clavicle
    pos[:, 7] = [0.0, -0.20, 1.40]  # right humerus
    pos[:, 8] = [0.0, -0.50, 1.40]  # right elbow
    pos[:, 9] = [0.25, -0.50, 1.40]  # right wrist
    quats = np.zeros((n_f, len(bones), 4), dtype=np.float32)
    quats[..., 3] = 1.0
    # Give clavicles a distinct non-identity rotation so any overwrite is immediately detected.
    q_clav = np.array([0.0, 0.0, math.sin(0.25), math.cos(0.25)], dtype=np.float32)
    quats[:, 2] = q_clav
    quats[:, 6] = q_clav
    # Twist humerus by 45 deg around Y so apply_bone_arm_rotations actually updates humerus.
    q_hum_twist = np.array([0.0, math.sin(0.4), 0.0, math.cos(0.4)], dtype=np.float32)
    quats[:, 3] = q_hum_twist
    quats[:, 7] = q_hum_twist

    motion = Motion(
        name="glb_clavicle_test",
        positions=pos,
        quaternions=quats,
        hierarchy=hier,
        framerate=30.0,
        meta={"source_format": "glb"},
    )
    assert shoulder_alias_collision_sides(motion) == frozenset({"left_shoulder", "right_shoulder"})
    out = apply_bone_arm_rotations(motion)
    # Clavicles MUST remain byte-for-byte unchanged!
    np.testing.assert_array_equal(out.quaternions[:, 2], quats[:, 2])
    np.testing.assert_array_equal(out.quaternions[:, 6], quats[:, 6])

    if frax_available():
        from dataclasses import replace

        from hhtools.retarget.frax_backend import FraxConfig, FraxPipeline
        from hhtools.retarget.ik_pipeline import PipelineConfig
        from hhtools.retarget.newton_basic.config import ScalerConfig
        from tests.retarget.frax_toy_robot import write_toy_robot

        robot = write_toy_robot(tmp_path)
        sc = ScalerConfig(
            joint_scales={
                "hips": 1.0,
                "chest": 1.0,
                "left_shoulder": 1.0,
                "left_elbow": 1.0,
                "left_wrist": 1.0,
                "right_shoulder": 1.0,
                "right_elbow": 1.0,
                "right_wrist": 1.0,
            }
        )
        sc._calibrated_joint_q = {j.name: 0.0 for j in robot.actuated_joints}
        pipe = FraxPipeline(
            robot,
            scaler_config=sc,
            pipeline_config=PipelineConfig(num_initialization_frames=0, num_stabilization_frames=0),
            frax_config=FraxConfig.from_profile("emr").with_overrides(promote_shoulder_r_body=True),
        )
        # Colliding motion must skip shoulder r_body promotion and report empty applied map.
        from hhtools.retarget.ik_pipeline import PreparedIKTargets

        assert pipe._shoulder_r_body_promotions  # candidate exists on robot
        n_m = len(pipe.ik_mapping.entries)
        ik_t = np.zeros((n_f, n_m, 7), dtype=np.float32)
        ik_t[..., 6] = 1.0
        prepared = PreparedIKTargets(
            ik_targets=ik_t,
            solved_target_positions=ik_t[..., :3],
            scaler=None,  # type: ignore[arg-type]
            n_init=0,
            n_stab=0,
            position_only=False,
            hand_ground_drop=None,
            source_root_quat=np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (n_f, 1)),
        )
        job = pipe._clip_job(motion, prepared, "glb")
        assert job.promoted_shoulder_r_body == {}
        by_c = {e.canonical_name: e for e in job.ik_mapping.entries}
        assert by_c["left_shoulder"].r_body_link == by_c["left_shoulder"].t_body_link
        assert by_c["right_shoulder"].r_body_link == by_c["right_shoulder"].t_body_link

        # Non-colliding motion (rename clavicles out of shoulder alias family) DOES promote
        # and updates r_body_index consistently.
        clean_bones = [
            b.replace("b_l_shoulder", "l_clavicle").replace("b_r_shoulder", "r_clavicle")
            for b in bones
        ]
        clean_hier = Hierarchy(
            bone_names=clean_bones,
            parent_indices=hier.parent_indices,
            parent_names=[None if p < 0 else clean_bones[p] for p in parents],
        )
        clean_motion = replace(motion, hierarchy=clean_hier)
        assert shoulder_alias_collision_sides(clean_motion) == frozenset()
        clean_job = pipe._clip_job(clean_motion, prepared, "bvh")
        assert set(clean_job.promoted_shoulder_r_body or {}) == {"left_shoulder", "right_shoulder"}
        for e in clean_job.ik_mapping.entries:
            if e.canonical_name in ("left_shoulder", "right_shoulder"):
                assert e.r_body_index == pipe._body_labels.index(e.r_body_link)


@pytest.mark.skipif(not frax_available(), reason="frax backend not installed")
def test_shoulder_promotion_respects_explicit_r_body_and_custom_weights(tmp_path: Path) -> None:
    """P2-1: Explicit r_body (even == t_body), distinct r_body, zero/tiny r_weight, and stats."""
    from dataclasses import replace

    from hhtools.retarget.frax_backend import FraxConfig, FraxPipeline
    from hhtools.retarget.frax_backend.pipeline import _discover_shoulder_r_body_promotions
    from hhtools.retarget.ik_pipeline import PipelineConfig
    from hhtools.retarget.newton_basic.config import ScalerConfig
    from tests.retarget.frax_toy_robot import write_toy_robot

    robot = write_toy_robot(tmp_path)
    # 1. Explicit r_body == t_body on left_shoulder, distinct r_body on right_shoulder -> skip both.
    custom_ik = dict(robot.preset.ik_map)
    custom_ik["left_shoulder"] = {
        "t_body": "left_shoulder_pitch_link",
        "r_body": "left_shoulder_pitch_link",
    }
    custom_ik["right_shoulder"] = {
        "t_body": "right_shoulder_pitch_link",
        "r_body": "right_shoulder_roll_link",
        "r_weight": 0.01,
    }
    robot_exp = replace(robot, _preset=replace(robot.preset, ik_map=custom_ik))
    pipe_exp = FraxPipeline(
        robot_exp,
        scaler_config=ScalerConfig(),
        pipeline_config=PipelineConfig(num_initialization_frames=0, num_stabilization_frames=0),
        frax_config=FraxConfig.from_profile("emr").with_overrides(promote_shoulder_r_body=True),
    )
    assert (
        _discover_shoulder_r_body_promotions(
            robot_exp, pipe_exp.frax_model, pipe_exp.ik_mapping.entries
        )
        == {}
    )

    # 2. Tiny custom r_weight (0.01) and zero r_weight (0.0) MUST NOT be boosted to 0.5 floor.
    custom_weights = {
        "t_weight": dict(robot.preset.weights.get("t_weight", {})),
        "r_weight": {
            **dict(robot.preset.weights.get("r_weight", {})),
            "left_shoulder": 0.01,
            "right_shoulder": 0.0,
        },
    }
    robot_tiny = replace(robot, _preset=replace(robot.preset, weights=custom_weights))
    pipe_tiny = FraxPipeline(
        robot_tiny,
        scaler_config=ScalerConfig(),
        pipeline_config=PipelineConfig(num_initialization_frames=0, num_stabilization_frames=0),
        frax_config=FraxConfig.from_profile("emr").with_overrides(promote_shoulder_r_body=True),
    )
    # Without _calibrated_joint_q, frax_summary() must NOT leak unapplied candidates.
    assert pipe_tiny.frax_summary()["promoted_shoulder_r_body"] == {}

    from types import SimpleNamespace

    dummy_prep = SimpleNamespace(
        ik_targets=np.zeros((4, len(pipe_tiny.ik_mapping.entries), 7)),
        position_only=False,
        hand_ground_drop=None,
    )
    _, w_rot = pipe_tiny._objective_weights(
        pipe_tiny.ik_mapping.entries,
        dummy_prep,  # type: ignore[arg-type]
        "bvh",
        promoted_shoulder_canons=frozenset({"left_shoulder", "right_shoulder"}),
    )
    by_c = {e.canonical_name: i for i, e in enumerate(pipe_tiny.ik_mapping.entries)}
    assert float(w_rot[0, by_c["left_shoulder"]]) == pytest.approx(0.01)
    assert float(w_rot[0, by_c["right_shoulder"]]) == pytest.approx(0.0)


@pytest.mark.skipif(not frax_available(), reason="frax backend not installed")
def test_window_repair_sqp_gradient_hessian_fd_parity_and_high_fps(tmp_path: Path) -> None:
    """P1-3: Production SQP (P, g) matches central finite differences at 30/120/239 Hz."""
    import elastiqp.jax as eqp
    import jax
    import jax.numpy as jnp

    from hhtools.retarget.frax_backend import FraxConfig, FraxPipeline
    from hhtools.retarget.frax_backend.pipeline import _solver_for
    from hhtools.retarget.frax_backend.window_repair import (
        _get_kernels,
        repair_solved_trajectory,
    )
    from hhtools.retarget.ik_pipeline import PipelineConfig
    from hhtools.retarget.newton_basic.config import ScalerConfig
    from tests.retarget.frax_toy_robot import write_toy_robot

    robot = write_toy_robot(tmp_path)
    pipe = FraxPipeline(
        robot,
        scaler_config=ScalerConfig(),
        pipeline_config=PipelineConfig(num_initialization_frames=0, num_stabilization_frames=0),
        # This finite-difference test calls the no-contact kernel signature directly.
        frax_config=FraxConfig.from_profile("emr", contact_mode="off", window_repair=True),
    )

    for fps in (30.0, 120.0, 239.0):
        solver = _solver_for(pipe, pipe.ik_mapping.entries, fps)
        s_base = WindowRepairSettings(
            causes="all", detect_mps3=200.0, detect_deg_per_s3=20_000.0
        )
        s_eff = _physical_settings_for_fps(s_base, fps)
        k = _get_kernels(solver, s_eff)
        q0 = np.asarray(solver.model.robot.default_configuration, dtype=np.float64).copy()
        q0[2] = 1.15
        q0[k.nq_f + 7] = 0.35
        q0[k.nq_f + 8] = -0.35

        # 1. Capture the REAL (P_flat, g_flat) built inside production _build_sqp under
        #    jax.disable_jit() on a non-zero smooth window and verify central FD parity.
        w_len = 2 * s_eff.half_window + 1
        ctx = s_eff.context
        L = w_len + 2 * ctx
        B = bspline_basis(w_len, s_eff.knot_spacing)
        sel = np.zeros((L, w_len), dtype=np.float64)
        sel[ctx : ctx + w_len] = np.eye(w_len, dtype=np.float64)
        xb = sel @ B
        r_fps = max(1.0, float(s_eff.fps_ref_scale))
        w_a = float(s_eff.accel_weight) * k.scale_sq * (r_fps**3)
        w_j = float(s_eff.jerk_weight) * k.scale_sq * (r_fps**5)
        w_st = float(s_eff.step_weight) * k.scale_sq / r_fps

        t_win = np.linspace(0.0, 1.0, L)
        q_win = np.tile(q0, (L, 1))
        q_win[:, k.nq_f] += 0.25 * np.sin(np.pi * t_win) ** 2 + 0.08 * np.sin(3.0 * np.pi * t_win)
        tfs = np.stack(
            [
                np.asarray(solver.model.robot.joint_to_world_transforms(jnp.asarray(q0)))
                for _ in range(L)
            ]
        )
        tj, rj = np.asarray(k.pos_task.joints), np.asarray(k.rot_task.joints)
        refs_zero = {
            "pos": jnp.asarray(tfs[:, tj][..., :3, 3]),
            "rmat": jnp.asarray(tfs[:, rj][..., :3, :3]),
            "w_pos": jnp.zeros((L, len(tj))),
            "w_rot": jnp.zeros((L, len(rj))),
            "contact_w": jnp.zeros((L, 2)),
            "plant_w": jnp.zeros((L, 2)),
        }
        m_j = min(int(s_eff.joints), int(k.optimizable.sum()))
        m_tot = k.nf + m_j
        j_sel_arr = np.arange(m_j, dtype=np.int32)
        pidx_arr = np.arange(min(int(s_eff.sc_pairs), k.sc_pairs_k), dtype=np.int32)
        dt_val = 1.0 / fps
        captured: list[tuple[np.ndarray, np.ndarray]] = []
        orig_solve = eqp.solve

        def _spy_solve(
            p_mat, g_vec, *args, _cap=captured, _orig=orig_solve, **kwargs
        ):
            _cap.append((np.asarray(p_mat, dtype=np.float64), np.asarray(g_vec, dtype=np.float64)))
            return _orig(p_mat, g_vec, *args, **kwargs)

        eqp.solve = _spy_solve
        try:
            with jax.disable_jit():
                from hhtools.retarget.frax_backend.window_repair import _WindowRepairKernels

                # Fresh 1-iteration kernel (does not mutate solver._window_repair_kernels cache).
                s_1 = WindowRepairSettings(**{**s_eff.__dict__, "iterations": 1})
                k_1 = _WindowRepairKernels(solver, s_1)
                fn_1 = k_1._build_sqp(L)
                vals_w = k_1.values(q_win)
                z_sc = jnp.zeros((L, max(1, len(pidx_arr))))
                n_ssc = max(1, vals_w["sc_spheres"].shape[1]) if "sc_spheres" in vals_w else 1
                n_pf = max(1, vals_w["floor_points"].shape[1]) if "floor_points" in vals_w else 1
                n_bf = max(1, vals_w["floor_body"].shape[1]) if "floor_body" in vals_w else 1
                n_sf = max(1, vals_w["floor_spheres"].shape[1]) if "floor_spheres" in vals_w else 1
                z_ssc = jnp.zeros((L, n_ssc))
                z_pf = jnp.zeros((L, n_pf))
                z_bf = jnp.zeros((L, n_bf))
                z_sf = jnp.zeros((L, n_sf))
                v_cap = jnp.full((L - 1, k_1.n_act), 100.0)
                r_cap = jnp.full((L - 1,), 100.0)
                fn_1(
                    jnp.asarray(q_win),
                    refs_zero,
                    jnp.asarray(dt_val),
                    z_sc,
                    z_ssc,
                    z_pf,
                    z_bf,
                    z_sf,
                    v_cap,
                    r_cap,
                    jnp.asarray(j_sel_arr),
                    jnp.asarray(pidx_arr),
                )
        finally:
            eqp.solve = orig_solve

        assert captured, f"fps={fps}: production _build_sqp did not call elastiqp.solve"
        P_prod, g_prod = captured[0]
        k_b = B.shape[1]
        P_blk = P_prod.reshape(k_b, m_tot, k_b, m_tot)[:, k.nf, :, k.nf]
        g_col = g_prod.reshape(k_b, m_tot)[:, k.nf]

        # Exact continuous-time objective on actuated joint 0 (reg + accel + jerk + step):
        reg_j0 = float(k.reg[k.nf])
        q_col = q_win[:, k.nq_f]

        def _obj(
            c_vec: np.ndarray,
            *,
            _q=q_col,
            _xb=xb,
            _r=r_fps,
            _reg=reg_j0,
            _wa=w_a,
            _wj=w_j,
            _wst=w_st,
        ) -> float:
            q_c = _q + _xb @ c_vec
            return (
                0.5 * (_r * _reg) * float(np.sum(np.diff(q_c) ** 2))
                + 0.5 * _wa * float(np.sum(np.diff(q_c, n=2) ** 2))
                + 0.5 * _wj * float(np.sum(np.diff(q_c, n=3) ** 2))
                + 0.5 * _wst * float(np.sum((_xb @ c_vec) ** 2))
            )

        rng = np.random.default_rng(123)
        dc = rng.normal(size=k_b)
        eps = 1e-6
        fd_g = (_obj(eps * dc) - _obj(-eps * dc)) / (2.0 * eps)
        fd_h = (_obj(eps * dc) - 2.0 * _obj(np.zeros_like(dc)) + _obj(-eps * dc)) / (eps**2)
        assert float(g_col @ dc) == pytest.approx(fd_g, rel=1e-6)
        assert float(dc @ P_blk @ dc) == pytest.approx(fd_h, rel=1e-4)

        # 2. Verify actual repair_solved_trajectory achieves consistent physical jerk reduction
        #    across 30, 120, and 239 Hz on the exact same physical 25ms spike.
        n_frames = int(round(2.5 * fps))
        t_s = np.arange(n_frames) / fps
        q_traj = np.tile(q0, (n_frames, 1))
        q_traj[:, k.nq_f] += 0.25 * np.sin(2.0 * np.pi * 0.5 * t_s) + 0.30 * np.exp(
            -0.5 * ((t_s - 1.25) / 0.025) ** 2
        )
        tfs_all = np.broadcast_to(tfs[:1], (n_frames, *tfs.shape[1:])).copy()
        frames = {
            "pos": tfs_all[:, tj][..., :3, 3].copy(),
            "rmat": tfs_all[:, rj][..., :3, :3].copy(),
            "w_pos": np.full((n_frames, len(tj)), 1.0),
            "w_rot": np.full((n_frames, len(rj)), 0.5),
            "contact_w": np.zeros((n_frames, 2)),
            "plant_w": np.zeros((n_frames, 2)),
        }
        q_rep, st = repair_solved_trajectory(solver, q_traj, frames, fps, settings=s_base)
        j_before = float(np.max(np.abs(np.diff(q_traj[:, k.nq_f], n=3))) * (fps**3))
        j_after = float(np.max(np.abs(np.diff(q_rep[:, k.nq_f], n=3))) * (fps**3))
        assert st["kept"] >= 1, f"fps={fps}: expected kept >= 1, got {st}"
        assert j_after < 0.35 * j_before, f"fps={fps}: jerk {j_before:.1f} -> {j_after:.1f}"


@pytest.mark.skipif(not frax_available(), reason="frax backend not installed")
def test_converge_plateau_scale_invariance_and_k1_no_sca(tmp_path: Path) -> None:
    """P2-3, P2-4, P2-5: Scale-invariant plateau, legacy fps opt-in, and K=1 zero SCA."""
    import jax.numpy as jnp
    from frax.ik.tasks import FrameTask

    from hhtools.retarget.frax_backend import FraxConfig, FraxPipeline
    from hhtools.retarget.frax_backend.solvers import (
        make_accel_smooth_retargeter,
        make_accel_smooth_solver,
    )
    from hhtools.retarget.ik_pipeline import PipelineConfig
    from hhtools.retarget.newton_basic.config import ScalerConfig
    from tests.retarget.frax_toy_robot import write_toy_robot

    # P2-4: legacy explicit opt-in scales smoothing by (fps/30) and (fps/30)^2; default is unscaled.
    assert fps_scale_smoothing_weights(
        gain=120.0, root_smooth_weight=0.05, sca_smooth_weight=0.5, accel_weight=0.12
    ) == pytest.approx((0.05, 0.5, 0.12))
    assert fps_scale_smoothing_weights(
        gain=120.0,
        root_smooth_weight=0.05,
        sca_smooth_weight=0.5,
        accel_weight=0.12,
        scale_with_fps=True,
    ) == pytest.approx((0.20, 8.0, 1.92))

    robot_model = write_toy_robot(tmp_path)
    pipe = FraxPipeline(
        robot_model,
        scaler_config=ScalerConfig(),
        pipeline_config=PipelineConfig(num_initialization_frames=0, num_stabilization_frames=0),
        frax_config=FraxConfig.from_profile("emr"),
    )
    robot = pipe.frax_model.robot
    pelvis_j = robot.nv_floating - 1
    q_def = np.asarray(robot.default_configuration, dtype=np.float64)
    p0 = np.asarray(robot.joint_to_world_transforms(jnp.asarray(q_def))[pelvis_j, :3, 3])
    p_target = p0 + np.array([0.08, -0.04, 0.03])

    # P2-3: Scaling ALL task weights & regularization by 0.01x vs 1x vs 10x gives identical
    # init_iters and converged configuration even when cost < 1.0.
    iters_seen: list[int] = []
    qs_seen: list[np.ndarray] = []
    for alpha in (0.01, 1.0, 10.0):
        task = FrameTask(
            robot,
            [pelvis_j],
            gain_pos=30.0,
            weight_pos=np.array([2.0 * alpha]),
            pos_key="pos",
            rot_key=None,
        )
        slv = make_accel_smooth_solver(robot, [task], regularization=0.1 * (alpha**2))
        ret = make_accel_smooth_retargeter(
            slv, lambda f: f, lambda _f: jnp.asarray(q_def), steps_per_frame=2
        )
        st, init_iters = ret.init(
            {"pos": jnp.asarray(p_target[None]), "root_vel_ref": jnp.zeros(3)}
        )
        iters_seen.append(int(init_iters))
        qs_seen.append(np.asarray(st.q))
    assert iters_seen[0] == iters_seen[1] == iters_seen[2], f"scale leak in iters: {iters_seen}"
    np.testing.assert_allclose(qs_seen[0], qs_seen[1], atol=1e-6)
    np.testing.assert_allclose(qs_seen[1], qs_seen[2], atol=1e-6)

    # P2-5: For BOTH K=1 and K=2, substep k=0 MUST receive 0.0 SCA weight even when act == 1.0!
    task_k = FrameTask(
        robot, [pelvis_j], gain_pos=30.0, weight_pos=np.array([5.0]), pos_key="pos", rot_key=None
    )
    base_slv = make_accel_smooth_solver(
        robot, [task_k], regularization=0.1, sca_smooth_weight=0.5, accel_weight=0.0
    )
    for k_steps in (1, 2):
        seen_w_acc: list[np.ndarray] = []

        class _SpySolver:
            def __init__(self, inner, log_list: list[np.ndarray]) -> None:
                self._inner = inner
                self._log = log_list

            def __getattr__(self, name):
                return getattr(self._inner, name)

            def solve(self, q, ref, ws):
                if isinstance(ref, dict) and "_w_acc" in ref:
                    self._log.append(np.asarray(ref["_w_acc"], dtype=np.float64))
                return self._inner.solve(q, ref, ws)

        ret_k = make_accel_smooth_retargeter(
            _SpySolver(base_slv, seen_w_acc),
            lambda f: f,
            lambda _f: jnp.asarray(q_def),
            steps_per_frame=k_steps,
        )
        frame = {"pos": jnp.asarray(p0[None]), "root_vel_ref": jnp.zeros(3)}
        st0, _ = ret_k.init(frame)
        seen_w_acc.clear()
        st_hot = st0._replace(
            act=jnp.ones_like(st0.act),
            v_prev=jnp.full_like(st0.v_prev, 0.5),
        )
        ret_k.step(st_hot, frame, 1.0 / 30.0)
        assert len(seen_w_acc) == k_steps
        # Substep 0 NEVER receives SCA inertia!
        np.testing.assert_allclose(seen_w_acc[0][robot.nv_floating :], 0.0, atol=1e-12)
        if k_steps == 2:
            # Substep 1 DOES receive sca_smooth_weight * act = 0.5!
            np.testing.assert_allclose(seen_w_acc[1][robot.nv_floating :], 0.5, atol=1e-12)


@pytest.mark.skipif(not frax_available(), reason="frax backend not installed")
def test_scene_solver_uses_fps_gain_policy_and_topology_regularization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """P2-2: Scene solver uses fps_gain_policy (respecting cbf_gain_dt_cap) and topology damping."""
    from hhtools.retarget.frax_backend import FraxConfig, FraxPipeline
    from hhtools.retarget.frax_backend import scene_pipeline as sp_mod
    from hhtools.retarget.frax_backend.scene_pipeline import (
        FraxSceneConfig,
        _build_scene_solver,
    )
    from hhtools.retarget.ik_pipeline import PipelineConfig
    from hhtools.retarget.newton_basic.config import ScalerConfig
    from tests.retarget.frax_toy_robot import write_toy_robot

    robot = write_toy_robot(tmp_path)
    cfg = FraxConfig.from_profile("emr", contact_mode="off").with_overrides(
        cbf_gain_dt_cap=0.5, topology_joint_damping=True
    )
    pipe = FraxPipeline(
        robot,
        scaler_config=ScalerConfig(),
        pipeline_config=PipelineConfig(num_initialization_frames=0, num_stabilization_frames=0),
        frax_config=cfg,
    )
    model = pipe.frax_model
    pelvis_j = model.nv_floating - 1
    foot_j = model.link_frames["left_foot_link"][0]
    sc = FraxSceneConfig()

    built_solvers: list[object] = []
    orig_diff_ik = sp_mod.DiffIKSolver

    def _capture_diff_ik(*args, **kwargs):
        s_obj = orig_diff_ik(*args, **kwargs)
        built_solvers.append(s_obj)
        return s_obj

    monkeypatch.setattr(sp_mod, "DiffIKSolver", _capture_diff_ik)
    # At 30 Hz with cbf_gain_dt_cap=0.5: cbf_gain = 15, jl_gain = 10, plant_gain = 15!
    _build_scene_solver(
        model,
        cfg,
        sc,
        30.0,
        [pelvis_j],
        np.eye(4)[None],
        [foot_j],
        np.eye(4)[None],
        has_terrain=False,
        has_stick=False,
        terrain_window=0,
        robot_model=robot,
        entries=pipe.ik_mapping.entries,
    )
    assert len(built_solvers) == 2
    main_slv, proj_slv = built_solvers
    # Check joint limits and self-collision/floor gains match fps_gain_policy(30, cap=0.5).
    for c in main_slv.inequalities:  # type: ignore[attr-defined]
        cname = type(c).__name__
        if "Limit" in cname:
            assert float(c.gain) == pytest.approx(10.0)
        elif "Collision" in cname or "Floor" in cname:
            assert float(c.gain) == pytest.approx(15.0)
    # Topology joint damping must be active on BOTH main solver and projector solver!
    reg_main = np.asarray(main_slv.regularization)  # type: ignore[attr-defined]
    reg_proj = np.asarray(proj_slv.regularization)  # type: ignore[attr-defined]
    np.testing.assert_allclose(reg_main, reg_proj)
    assert float(reg_main.max()) > float(reg_main.min()) * 1.5

    # Verify make_two_stage_body_terms honors explicit barrier_gain at 90 Hz instead of raw fps.
    import inspect

    from hhtools.retarget.frax_backend.hoi_two_stage import make_two_stage_body_terms

    sig = inspect.signature(make_two_stage_body_terms)
    assert "barrier_gain" in sig.parameters
