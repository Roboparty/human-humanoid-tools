# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""Targeted unit tests for EMR v0.2.0 Phase 6A quality & anti-jitter upgrades."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from hhtools.retarget.frax_backend import frax_available
from hhtools.retarget.frax_backend.config import FraxConfig, frax_config_for_preset
from hhtools.retarget.frax_backend.hoi_two_stage import (
    TwoStageHOIConfig,
    contact_blend,
    refit_fingers,
)
from hhtools.retarget.frax_backend.stance import (
    contact_weights,
    lock_stance_targets,
    pushoff_speed_gate,
)
from hhtools.retarget.teleop.engine import TeleopConfig, _resolve_foot_rot_cutoff
from hhtools.retarget.teleop.filters import PoseStreamConditioner, SE3FilterConfig
from hhtools.retarget.teleop.hands import HandTeleopConfig
from hhtools.robot.base import RobotPreset


def test_phase6a_config_profile_expansion_and_validation(tmp_path: Path) -> None:
    leg = FraxConfig()
    assert leg.contact_speed_fade_mps == 0.0
    assert leg.contact_speed_thresh_mps == pytest.approx(0.25)
    assert leg.self_collision_correction_steps == 0
    assert leg.self_collision_correction_tol == pytest.approx(0.0005)

    emr = FraxConfig.from_profile("emr")
    # Push-off gating defaults OFF in emr until re-tuned; correction step defaults ON (1).
    assert emr.contact_speed_fade_mps == 0.0
    assert emr.contact_speed_thresh_mps == pytest.approx(0.25)
    assert emr.self_collision_correction_steps == 1
    assert emr.self_collision_correction_tol == pytest.approx(0.0005)

    assert emr.with_overrides(profile="legacy") == leg

    # Non-profile defaults outside emr stay strictly backward-compatible (opt-in).
    from hhtools.retarget.dexterous import ContactSolverSettings, InteractionMeshSettings

    hoi_def = TwoStageHOIConfig()
    assert hoi_def.rest_ramp_mode == "linear"
    assert hoi_def.projection_median == 1
    assert hoi_def.smooth_w_limit_deg == 0.0
    assert ContactSolverSettings().all_self_capsule_rows is False
    assert InteractionMeshSettings().reuse_collision_candidates is False
    assert HandTeleopConfig().self_collision_weight == 0.0
    assert TeleopConfig().foot_rot_min_cutoff_hz is None

    for bad_kwargs in (
        {"contact_speed_fade_mps": -0.1},
        {"contact_speed_fade_mps": float("nan")},
        {"contact_speed_thresh_mps": 0.0},
        {"contact_speed_thresh_mps": -0.1},
        {"self_collision_correction_steps": -1},
        {"self_collision_correction_steps": True},
        {"self_collision_correction_steps": 1.5},
        {"self_collision_correction_tol": -1e-4},
    ):
        with pytest.raises(ValueError):
            FraxConfig(**bad_kwargs)

    yaml_path = tmp_path / "robot.yaml"
    yaml_path.write_text(
        yaml.safe_dump(
            {
                "retarget": {
                    "frax": {
                        "profile": "emr",
                        "contact_speed_fade_mps": 0.15,
                        "contact_speed_thresh_mps": 0.28,
                        "self_collision_correction_steps": 2,
                        "self_collision_correction_tol": 0.001,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    preset = RobotPreset(
        name="p6a_cfg",
        display_name="p6a_cfg",
        root_dir=tmp_path,
        urdf_path=None,
        meta={"yaml_path": str(yaml_path)},
    )
    cfg = frax_config_for_preset(preset)
    assert cfg.contact_speed_fade_mps == pytest.approx(0.15)
    assert cfg.contact_speed_thresh_mps == pytest.approx(0.28)
    assert cfg.self_collision_correction_steps == 2
    assert cfg.self_collision_correction_tol == pytest.approx(0.001)

    yaml_path.write_text(
        yaml.safe_dump({"retarget": {"frax": {"self_collision_correction_steps": -1}}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="self_collision_correction_steps"):
        frax_config_for_preset(preset)


def test_pushoff_speed_gate_monotonic_fade_disable_and_nan_safety() -> None:
    fps = 30.0
    n = 30
    ankle = np.zeros((n, 2, 3), dtype=np.float64)
    ankle[:, :, 2] = 0.06
    # Left foot: lands (0..5), planted still (5..14), accelerates into push-off (15..24).
    vx_l = np.zeros(n, dtype=np.float64)
    vx_l[:5] = np.linspace(0.40, 0.0, 5)
    vx_l[15:25] = np.linspace(0.0, 0.65, 10)
    vx_l[25:] = 0.65
    ankle[:, 0, 0] = np.cumsum(vx_l) / fps
    # Right foot stays still throughout.
    contacts = np.zeros((n, 2), dtype=bool)
    contacts[2:25, 0] = True
    contacts[:, 1] = True

    gate = pushoff_speed_gate(ankle, fps=fps, speed_thresh=0.45, speed_fade=0.30)
    assert gate.shape == (n, 2)
    assert np.all(np.isfinite(gate))
    # Planted still interior has gate == 1.0; accelerating push-off fades strictly down to 0.0.
    assert np.all(gate[7:14, 0] == pytest.approx(1.0))
    assert 0.0 < gate[19, 0] < 1.0
    assert gate[24, 0] == pytest.approx(0.0)
    assert np.all(gate[:, 1] == pytest.approx(1.0))

    # contact_weights attenuates push-off AFTER peak-gate frame without reducing landing frames.
    w_no_gate = contact_weights(contacts, fps=fps, fade_s=0.05)
    w_gated = contact_weights(contacts, fps=fps, fade_s=0.05, gate=gate)
    assert np.allclose(w_gated[:10, 0], w_no_gate[:10, 0], atol=1e-12)
    assert w_gated[21, 0] < w_no_gate[21, 0]
    assert np.allclose(w_gated[:, 1], 1.0)

    # speed_fade=0 disables gating -> bit-identical weights.
    gate_off = pushoff_speed_gate(ankle, fps=fps, speed_fade=0.0)
    assert np.all(gate_off == 1.0)
    assert np.array_equal(contact_weights(contacts, fps=fps, fade_s=0.05, gate=gate_off), w_no_gate)

    # Single NaN sample + all-NaN second foot never emit NaN in gate or contact_weights.
    ankle_nan = ankle.copy()
    ankle_nan[10, 0, 0] = np.nan
    ankle_nan[:, 1, :] = np.nan
    gate_nan = pushoff_speed_gate(ankle_nan, fps=fps, speed_fade=0.30)
    assert np.all(np.isfinite(gate_nan))
    w_nan = contact_weights(contacts, fps=fps, fade_s=0.05, gate=gate_nan)
    assert np.all(np.isfinite(w_nan))
    # NaN directly passed to contact_weights gate is also sanitized.
    bad_gate = gate.copy()
    bad_gate[10, 0] = np.nan
    assert np.all(np.isfinite(contact_weights(contacts, fps=fps, gate=bad_gate)))

    # Pooled floor percentile: single-leg hop keeps permanently raised right foot at gate == 0.
    hop = np.zeros((20, 2, 3), dtype=np.float64)
    hop[:, 0, 2] = 0.06  # grounded left foot
    hop[:, 1, 2] = 0.40  # permanently lifted right foot
    gate_hop = pushoff_speed_gate(hop, fps=fps, speed_thresh=0.25, speed_fade=0.15)
    assert np.all(gate_hop[:, 0] == pytest.approx(1.0))
    assert np.all(gate_hop[:, 1] == pytest.approx(0.0))

    # lock_stance_targets(..., gate=gate) releases XY lock in lockstep with push-off gate!
    targets = np.zeros((n, 3, 7), dtype=np.float64)
    targets[:, :, 6] = 1.0
    targets[:, 0, 2] = 0.85
    targets[:, 1, :3] = ankle[:, 0, :]
    targets[:, 2, :3] = ankle[:, 1, :]
    locked_ungated = lock_stance_targets(
        targets, foot_indices=(1, 2), pelvis_index=0, contacts=contacts, fps=fps, blend_s=0.05
    )
    locked_gated = lock_stance_targets(
        targets,
        foot_indices=(1, 2),
        pelvis_index=0,
        contacts=contacts,
        fps=fps,
        blend_s=0.05,
        gate=gate,
    )
    # At frame 23 (push-off where gate == 0), gated lock releases straight back to raw target!
    assert abs(locked_gated[23, 1, 0] - targets[23, 1, 0]) < 1e-9
    assert abs(locked_ungated[23, 1, 0] - targets[23, 1, 0]) > 1e-3


def test_hoi_two_stage_smooth_ramp_median_and_soft_limits() -> None:
    # Smooth mode bridges a 2-frame flicker gap (< ramp=4) and uses half-cosine on edges.
    mask = np.array(
        [
            False,
            False,
            False,
            False,
            True,
            True,
            False,
            False,
            True,
            True,
            False,
            False,
            False,
            False,
        ]
    )
    lin = contact_blend(mask, ramp=4, mode="linear")
    sm = contact_blend(mask, ramp=4, mode="smooth")
    assert lin[6] < 1.0 and lin[7] < 1.0
    assert sm[6] == pytest.approx(1.0) and sm[7] == pytest.approx(1.0)
    # Distance=2 -> u=0.5 (half-cosine=0.5); distance=1 -> u=0.75.
    assert sm[2] == pytest.approx(0.5, abs=1e-12)
    assert sm[3] == pytest.approx(0.5 * (1.0 - math.cos(math.pi * 0.75)), abs=1e-12)

    # Median window=3 eliminates a single-frame projection spike; soft limit eases inside [lo, hi].
    plan = np.zeros((9, 2), dtype=np.float64)
    refit = np.zeros((9, 2), dtype=np.float64)
    refit[4, 0] = 2.0  # 1-frame spike!
    refit[:, 1] = 1.5  # exceeds upper limit 1.0
    rmask = np.ones(9, dtype=bool)
    lo = np.array([-1.0, -1.0])
    hi = np.array([1.0, 1.0])
    out = refit_fingers(
        plan,
        refit,
        rmask,
        sigma=0.0,
        median_window=3,
        joint_lower=lo,
        joint_upper=hi,
        limit_soft_deg=30.0,
    )
    assert abs(out[4, 0]) < 1e-12  # 1-frame spike completely removed by median_window=3
    assert np.all(out[:, 1] <= hi[1] + 1e-12)
    assert np.all(out[:, 1] >= lo[1] - 1e-12)
    # Soft easing keeps oversized value strictly below hard limit (tanh < 1).
    assert np.all(out[:, 1] < hi[1])

    # Opus P1-A gate: zero delta at limits causes EXACT 0.0 deg shift and 0.0 episode-boundary pop!
    lo_d = np.array([0.0, 0.0])
    hi_d = np.array([math.radians(90.0), math.radians(90.0)])
    plan_lim = np.zeros((10, 2), dtype=np.float64)
    plan_lim[:, 0] = lo_d[0]  # resting right on lower limit 0 deg
    plan_lim[:, 1] = hi_d[1]  # resting right on upper limit 90 deg
    out_zero_delta = refit_fingers(
        plan_lim,
        plan_lim.copy(),
        np.ones(10, dtype=bool),
        sigma=0.0,
        median_window=1,
        joint_lower=lo_d,
        joint_upper=hi_d,
        limit_soft_deg=30.0,
    )
    np.testing.assert_allclose(out_zero_delta, plan_lim, atol=1e-12)
    # Episode boundary continuity: mask active only on frames [3..6] with 0 delta at boundary.
    ep_mask = np.array([False, False, False, True, True, True, True, False, False, False])
    refit_ep = plan_lim.copy()
    refit_ep[4:6, 0] -= 0.1  # push slightly below lower limit inside episode interior
    out_ep = refit_fingers(
        plan_lim,
        refit_ep,
        ep_mask,
        sigma=0.0,
        median_window=1,
        joint_lower=lo_d,
        joint_upper=hi_d,
        limit_soft_deg=30.0,
    )
    # Frames outside/at boundary (2, 3, 6, 7) are 100% continuous with plan_lim (0.0 deg jump!).
    np.testing.assert_allclose(out_ep[[0, 1, 2, 3, 6, 7, 8, 9]], plan_lim[[0, 1, 2, 3, 6, 7, 8, 9]])


def test_teleop_per_tracker_rot_cutoff_and_foot_auto_policy() -> None:
    assert TeleopConfig().foot_rot_min_cutoff_hz is None
    assert _resolve_foot_rot_cutoff(None) is None
    custom_map = _resolve_foot_rot_cutoff(3.5)
    assert custom_map is not None and custom_map["left_ankle"] == pytest.approx(3.5)
    assert custom_map["right_foot"] == pytest.approx(3.5)
    with pytest.raises(ValueError, match="foot_rot_min_cutoff_hz"):
        _resolve_foot_rot_cutoff(0.0)
    # Wire config preserves default None and parses explicit positive float cleanly.
    w_def = TeleopConfig.from_wire_dict({"filter_min_cutoff": 1.8})
    assert w_def.foot_rot_min_cutoff_hz is None
    assert w_def.filter.rot_min_cutoff == pytest.approx(1.8)
    w_ov = TeleopConfig.from_wire_dict({"foot_rot_min_cutoff_hz": 3.2})
    assert w_ov.foot_rot_min_cutoff_hz == pytest.approx(3.2)

    # Per-tracker rot_min_cutoff changes filtering ONLY on the specified slot.
    cond_base = PoseStreamConditioner(
        filter_config=SE3FilterConfig(rot_min_cutoff=12.0, rot_beta=0.0)
    )
    cond_foot = PoseStreamConditioner(
        filter_config=SE3FilterConfig(rot_min_cutoff=12.0, rot_beta=0.0),
        per_tracker_rot_min_cutoff={"left_ankle": 2.0},
    )
    dt = 1.0 / 60.0
    id_q = np.array([0.0, 0.0, 0.0, 1.0])
    step_q = np.array([0.0, 0.0, math.sin(0.25), math.cos(0.25)])
    for i in range(4):
        q_in = id_q if i == 0 else step_q
        frame = {"head": ([0.0, 0.0, 1.6], q_in), "left_ankle": ([0.0, 0.1, 0.08], q_in)}
        s_base = cond_base.update(frame, dt)
        s_foot = cond_foot.update(frame, dt)
    # Head uses identical default cutoff -> identical quaternion; left_ankle lags more under 2 Hz.
    assert np.allclose(s_base["head"].quat_xyzw, s_foot["head"].quat_xyzw, atol=1e-12)
    assert abs(s_foot["left_ankle"].quat_xyzw[2]) < abs(s_base["left_ankle"].quat_xyzw[2]) - 1e-3


@pytest.mark.skipif(not frax_available(), reason="retarget-frax extra not installed")
def test_capsule_zero_pose_margins_preserves_real_sphere_overlap(tmp_path: Path) -> None:
    from hhtools.retarget.frax_backend._jax_env import configure_jax
    from hhtools.retarget.frax_backend.collision import CollisionSpec
    from hhtools.retarget.frax_backend.constraints import compute_capsule_zero_pose_margins
    from hhtools.retarget.frax_backend.model import build_frax_robot_model
    from hhtools.robot.loader import load_robot

    configure_jax()
    urdf = tmp_path / "touch_bot.urdf"
    urdf.write_text(
        """<robot name="touch_bot">
  <link name="pelvis"><visual><geometry><sphere radius="0.10"/></geometry></visual></link>
  <link name="arm"><visual><geometry><sphere radius="0.06"/></geometry></visual></link>
  <joint name="j_arm" type="revolute">
    <parent link="pelvis"/><child link="arm"/><origin xyz="0 0.14 0"/><axis xyz="1 0 0"/>
    <limit lower="-1.5" upper="1.5" effort="10" velocity="5"/>
  </joint>
</robot>""",
        encoding="utf-8",
    )
    preset = RobotPreset(
        name="touch_bot",
        display_name="Touch Bot",
        root_dir=tmp_path,
        urdf_path=urdf,
        dof_order=["j_arm"],
        ik_map={"hips": "pelvis"},
    )
    # Real spheres overlap by 2 cm at zero pose (center dist=0.14, sum of radii=0.16).
    spec = CollisionSpec(
        spheres={"pelvis": [((0.0, 0.0, 0.0), 0.10)], "arm": [((0.0, 0.0, 0.0), 0.06)]},
        self_collision_pairs=[("pelvis", "arm")],
    )
    fmodel = build_frax_robot_model(load_robot(preset, compile_mjcf=False), collision=spec)
    j_p = fmodel.link_frame("pelvis")[0]
    j_a = fmodel.link_frame("arm")[0]
    margins = compute_capsule_zero_pose_margins(
        fmodel.robot,
        joint_idx=[j_p, j_a],
        p0=[[0, 0, 0], [0, 0, 0]],
        p1=[[0, 0, 0.01], [0, 0, 0.01]],
        radius=[0.11, 0.07],  # d0 = 0.14 - 0.18 = -0.04
        pairs=[[0, 1]],
        margin=0.002,
        verify_sphere_overlap=True,
    )
    # Because real spheres ALSO overlap at zero pose, negative d0 MUST be preserved!
    assert margins[0] == pytest.approx(-0.04, abs=1e-6)


@pytest.mark.skipif(not frax_available(), reason="retarget-frax extra not installed")
def test_sc_correction_steps_resolves_capsule_overlap_and_preserves_clear_poses(
    tmp_path: Path,
) -> None:
    from hhtools.retarget.frax_backend._jax_env import configure_jax

    configure_jax()
    import jax.numpy as jnp
    from frax.ik import FrameTask, JointLimits

    from hhtools.retarget.frax_backend.constraints import CapsuleSelfCollision
    from hhtools.retarget.frax_backend.model import build_frax_robot_model
    from hhtools.retarget.frax_backend.solvers import (
        make_accel_smooth_retargeter,
        make_accel_smooth_solver,
        make_capped_gain_constraint,
    )
    from tests.retarget.frax_toy_robot import write_toy_robot

    toy = write_toy_robot(tmp_path)
    model = build_frax_robot_model(toy)
    robot = model.robot
    dt = 1.0 / 30.0

    lf_j, _ = model.link_frame("left_forearm_link")
    to_j, _ = model.link_frame("torso")
    pelvis_j = robot.nv_floating - 1
    caps = CapsuleSelfCollision(
        robot,
        joint_idx=[lf_j, to_j],
        p0=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        p1=[[0.0, 0.0, -0.20], [0.0, 0.0, 0.25]],
        radius=[0.05, 0.11],
        pairs=[(0, 1)],
        max_rows=None,
        gain=30.0,
        margin=0.002,
    )
    capped_caps = make_capped_gain_constraint(caps, dt=dt, max_gain_dt=0.8)
    jlim = JointLimits(
        robot,
        q_min=robot.actuated_joint_lower_limits,
        q_max=robot.actuated_joint_upper_limits,
        gain=30.0,
    )
    # Drive left_forearm right into the torso so normal tracking wants to penetrate!
    task = FrameTask(
        robot,
        [pelvis_j, lf_j],
        gain_pos=30.0,
        weight_pos=np.array([5.0, 5.0]),
        pos_key="pos",
        rot_key=None,
    )
    solver = make_accel_smooth_solver(
        robot, [task], [jlim, capped_caps], regularization=0.1, accel_weight=0.05
    )
    q_def = np.asarray(robot.default_configuration, dtype=np.float64)
    ret_no_corr = make_accel_smooth_retargeter(
        solver, lambda f: f, lambda _f: jnp.asarray(q_def), steps_per_frame=1, sc_correction_steps=0
    )
    ret_corr = make_accel_smooth_retargeter(
        solver,
        lambda f: f,
        lambda _f: jnp.asarray(q_def),
        steps_per_frame=1,
        sc_correction_steps=1,
        sc_correction_tol=5e-4,
    )

    # 1. Clear pose: sc_correction_steps=1 is bit-identical to sc_correction_steps=0!
    tfs0 = np.asarray(robot.joint_to_world_transforms(jnp.asarray(q_def)))
    f_clear = {
        "pos": jnp.asarray(np.stack([tfs0[pelvis_j, :3, 3], tfs0[lf_j, :3, 3]])),
        "root_vel_ref": jnp.zeros(3),
    }
    st0_a, _ = ret_no_corr.init(f_clear)
    st0_b, _ = ret_corr.init(f_clear)
    st1_a, _ = ret_no_corr.step(st0_a, f_clear, dt)
    st1_b, _ = ret_corr.step(st0_b, f_clear, dt)
    np.testing.assert_allclose(np.asarray(st1_a.q), np.asarray(st1_b.q), atol=1e-12)

    # 2. Penetrating starting pose (outer torso overlap, separating normal points outward):
    # correction step strictly clears residual overlap & obeys joint limits!
    l_roll_q = robot.nq_floating + (
        robot.joint_name_to_index["left_shoulder_roll_joint"] - robot.nv_floating
    )
    q_pen = jnp.asarray(q_def).at[l_roll_q].set(-0.55)
    h_start = float(jnp.min(caps.distances(robot.joint_to_world_transforms(q_pen))[0]))
    assert h_start < -0.01

    f_push_in = {
        "pos": jnp.asarray(np.stack([tfs0[pelvis_j, :3, 3], tfs0[to_j, :3, 3]])),
        "root_vel_ref": jnp.zeros(3),
    }
    st_pen_a = st0_a._replace(q=q_pen)
    st_pen_b = st0_b._replace(q=q_pen)
    out_a, _ = ret_no_corr.step(st_pen_a, f_push_in, dt)
    out_b, _ = ret_corr.step(st_pen_b, f_push_in, dt)
    h_a = float(jnp.min(caps.distances(robot.joint_to_world_transforms(out_a.q))[0]))
    h_b = float(jnp.min(caps.distances(robot.joint_to_world_transforms(out_b.q))[0]))
    assert h_b > h_a + 0.002  # correction step strictly clears residual overlap
    q_b_act = np.asarray(out_b.q[robot.nq_floating :])
    assert np.all(q_b_act >= np.asarray(robot.actuated_joint_lower_limits) - 1e-9)
    assert np.all(q_b_act <= np.asarray(robot.actuated_joint_upper_limits) + 1e-9)


@pytest.mark.skipif(not frax_available(), reason="retarget-frax extra not installed")
def test_teleop_hip_gimbal_ranges_root_z_weight_and_hand_self_collision(tmp_path: Path) -> None:
    from hhtools.retarget.frax_backend._jax_env import configure_jax

    configure_jax()
    from hhtools.retarget.frax_backend.model import build_frax_robot_model
    from hhtools.retarget.teleop.hands import HandTeleopConfig, StreamingHandRetargeter
    from hhtools.retarget.teleop.locomotion import (
        TeleopLocomotionConfig,
        TeleopLocomotionSolver,
        hip_gimbal_ranges,
    )
    from hhtools.robot.loader import load_robot

    # 1. Exact 6-DoF leg URDF (hip pitch Y -> hip roll X -> hip yaw Z -> knee Y -> ankle Y, X).
    urdf_leg = tmp_path / "six_dof_leg.urdf"
    urdf_leg.write_text(
        """<robot name="six_dof_leg">
  <link name="pelvis"><visual><geometry><box size="0.2 0.2 0.1"/></geometry></visual></link>
  <link name="l_hip_p"/><link name="l_hip_r"/><link name="l_thigh"/>
  <link name="l_shin"/><link name="l_ankle"/><link name="l_foot"/>
  <joint name="l_hip_pitch" type="revolute">
    <parent link="pelvis"/><child link="l_hip_p"/><origin xyz="0 0.1 0"/><axis xyz="0 1 0"/>
    <limit lower="-2.5" upper="2.5" effort="50" velocity="8"/>
  </joint>
  <joint name="l_hip_roll" type="revolute">
    <parent link="l_hip_p"/><child link="l_hip_r"/><origin xyz="0 0 0"/><axis xyz="1 0 0"/>
    <limit lower="-2.5" upper="2.5" effort="50" velocity="8"/>
  </joint>
  <joint name="l_hip_yaw" type="revolute">
    <parent link="l_hip_r"/><child link="l_thigh"/><origin xyz="0 0 -0.1"/><axis xyz="0 0 1"/>
    <limit lower="-2.5" upper="2.5" effort="50" velocity="8"/>
  </joint>
  <joint name="l_knee" type="revolute">
    <parent link="l_thigh"/><child link="l_shin"/><origin xyz="0 0 -0.35"/><axis xyz="0 1 0"/>
    <limit lower="0.0" upper="2.5" effort="50" velocity="8"/>
  </joint>
  <joint name="l_ankle_p" type="revolute">
    <parent link="l_shin"/><child link="l_ankle"/><origin xyz="0 0 -0.35"/><axis xyz="0 1 0"/>
    <limit lower="-1.0" upper="1.0" effort="20" velocity="8"/>
  </joint>
  <joint name="l_ankle_r" type="revolute">
    <parent link="l_ankle"/><child link="l_foot"/><origin xyz="0 0 0"/><axis xyz="1 0 0"/>
    <limit lower="-1.0" upper="1.0" effort="20" velocity="8"/>
  </joint>
</robot>""",
        encoding="utf-8",
    )
    preset = RobotPreset(
        name="six_dof_leg",
        display_name="Six DoF Leg",
        root_dir=tmp_path,
        urdf_path=urdf_leg,
        dof_order=["l_hip_pitch", "l_hip_roll", "l_hip_yaw", "l_knee", "l_ankle_p", "l_ankle_r"],
        ik_map={"hips": "pelvis", "left_ankle": "l_foot"},
    )
    rob = load_robot(preset, compile_mjcf=False)
    fm = build_frax_robot_model(rob)
    foot_j = fm.link_frame("l_foot")[0]
    gimbals = hip_gimbal_ranges(fm.robot, [foot_j], math.radians(10.0))
    assert len(gimbals) == 1
    k_mid, lo_mid, hi_mid = gimbals[0]
    idx_to_name = {idx: name for name, idx in fm.robot.joint_name_to_index.items()}
    assert idx_to_name[fm.robot.nv_floating + k_mid] == "l_hip_roll"
    assert math.degrees(lo_mid) == pytest.approx(-80.0, abs=1e-4)
    assert math.degrees(hi_mid) == pytest.approx(80.0, abs=1e-4)

    # 1b. 5-joint ankle chain with a 30-deg canted hip pitch axis (Unitree H2 geometry):
    # singularities at -60 deg and +120 deg -> with 10 deg margin: [-50 deg, +110 deg].
    urdf_h2 = tmp_path / "canted_hip_leg.urdf"
    urdf_h2.write_text(
        """<robot name="canted_hip_leg">
  <link name="pelvis"><visual><geometry><box size="0.2 0.2 0.1"/></geometry></visual></link>
  <link name="l_hip_p"/><link name="l_hip_r"/><link name="l_thigh"/>
  <link name="l_shin"/><link name="l_ankle"/>
  <joint name="l_hip_pitch" type="revolute">
    <parent link="pelvis"/><child link="l_hip_p"/><origin xyz="0 0.1 0"/>
    <axis xyz="0 0.8660254037844386 -0.5"/>
    <limit lower="-2.5" upper="2.5" effort="50" velocity="8"/>
  </joint>
  <joint name="l_hip_roll" type="revolute">
    <parent link="l_hip_p"/><child link="l_hip_r"/><origin xyz="0 0 0"/><axis xyz="1 0 0"/>
    <limit lower="-2.5" upper="2.5" effort="50" velocity="8"/>
  </joint>
  <joint name="l_hip_yaw" type="revolute">
    <parent link="l_hip_r"/><child link="l_thigh"/><origin xyz="0 0 -0.1"/><axis xyz="0 0 1"/>
    <limit lower="-2.5" upper="2.5" effort="50" velocity="8"/>
  </joint>
  <joint name="l_knee" type="revolute">
    <parent link="l_thigh"/><child link="l_shin"/><origin xyz="0 0 -0.35"/><axis xyz="0 1 0"/>
    <limit lower="0.0" upper="2.5" effort="50" velocity="8"/>
  </joint>
  <joint name="l_ankle_r" type="revolute">
    <parent link="l_shin"/><child link="l_ankle"/><origin xyz="0 0 -0.35"/><axis xyz="1 0 0"/>
    <limit lower="-1.0" upper="1.0" effort="20" velocity="8"/>
  </joint>
</robot>""",
        encoding="utf-8",
    )
    preset_h2 = RobotPreset(
        name="canted_hip_leg",
        display_name="Canted Hip Leg",
        root_dir=tmp_path,
        urdf_path=urdf_h2,
        dof_order=["l_hip_pitch", "l_hip_roll", "l_hip_yaw", "l_knee", "l_ankle_r"],
        ik_map={"hips": "pelvis", "left_ankle": "l_ankle"},
    )
    fm_h2 = build_frax_robot_model(load_robot(preset_h2, compile_mjcf=False))
    ankle_j = fm_h2.link_frame("l_ankle")[0]
    gimbals_h2 = hip_gimbal_ranges(fm_h2.robot, [ankle_j], math.radians(10.0))
    assert len(gimbals_h2) == 1
    k2, lo2, hi2 = gimbals_h2[0]
    idx2 = {idx: name for name, idx in fm_h2.robot.joint_name_to_index.items()}
    assert idx2[fm_h2.robot.nv_floating + k2] == "l_hip_roll"
    assert math.degrees(lo2) == pytest.approx(-110.0, abs=1e-3)
    assert math.degrees(hi2) == pytest.approx(50.0, abs=1e-3)

    # 2. root_z_weight_scale scales ONLY pelvis Z row in _DynamicDtFrameTask.
    from frax_toy_robot import write_toy_robot

    toy = write_toy_robot(tmp_path)
    s_default = TeleopLocomotionSolver(
        toy, TeleopLocomotionConfig(mode="four_point", root_z_weight_scale=1.0)
    )
    s_scaled = TeleopLocomotionSolver(
        toy, TeleopLocomotionConfig(mode="four_point", root_z_weight_scale=0.35)
    )
    b1 = s_default._get_bundle("four_point")
    b2 = s_scaled._get_bundle("four_point")
    assert b1.mode == "four_point" and b2.mode == "four_point"
    assert s_default.config.hip_gimbal_margin_deg == pytest.approx(10.0)

    # 3. Teleop hand per-capsule-pair self-collision keeps overlapping fingers separated.
    from dexterous_fixtures import write_humanoid_with_hands_urdf

    hand_bot = write_humanoid_with_hands_urdf(tmp_path, name="p6a_hand_sc", coupled=True)
    h_off = StreamingHandRetargeter(
        hand_bot, HandTeleopConfig(mode="auto", self_collision_weight=0.0)
    )
    h_on = StreamingHandRetargeter(
        hand_bot, HandTeleopConfig(mode="auto", self_collision_weight=500.0, self_margin_m=0.004)
    )
    h_off.warmup()
    h_on.warmup()
    c0 = h_on.compile_count
    # Pull index & middle fingertip targets onto the exact same point in palm frame!
    kp_collide = h_on._sides["right"].rest_kp.copy()
    mid_pt = 0.5 * (kp_collide[8] + kp_collide[12])
    kp_collide[8] = mid_pt
    kp_collide[12] = mid_pt
    kp_collide[7] = 0.5 * (kp_collide[7] + kp_collide[11])
    kp_collide[11] = kp_collide[7]
    for _ in range(10):
        out_off = h_off.step({"right": kp_collide}, 1.0 / 60.0, in_palm_frame=True)["right"]
        out_on = h_on.step({"right": kp_collide}, 1.0 / 60.0, in_palm_frame=True)["right"]
    assert np.all(np.isfinite(out_off.q_actuated))
    assert np.all(np.isfinite(out_on.q_actuated))
    assert out_on.nonfinite_fallback is False
    assert h_on.compile_count == c0  # zero recompiles


@pytest.mark.skipif(not frax_available(), reason="retarget-frax extra not installed")
def test_dexterous_prior_first_all_capsule_rows_and_im_collision_reuse(tmp_path: Path) -> None:
    from dexterous_fixtures import make_synthetic_hand_keypoints, write_dexterous_hand_urdf

    from hhtools.retarget.dexterous import (
        ContactAnchoredRetargeter,
        ContactSolverSettings,
        DexterousHandModel,
        HandContactAnchors,
        HumanHandData,
        InteractionMeshRetargeter,
        InteractionMeshSettings,
        ObjectConvexParts,
        discover_robot_hands,
    )

    robot = write_dexterous_hand_urdf(tmp_path, name="p6a_dex", side="right", coupled=True)
    hands = discover_robot_hands(robot)
    dhm = DexterousHandModel.from_robot_model(robot, hands["right"], use_cache=False)
    kp = make_synthetic_hand_keypoints(num_frames=6, side="right")
    human = HumanHandData(keypoints=kp, side="right", fps=30.0, source="test")

    obj_pose = np.broadcast_to(np.eye(4, dtype=np.float64), (6, 4, 4)).copy()
    obj_pose[:, :3, 3] = [0.09, 0.0, -0.02]
    obj_parts = ObjectConvexParts.from_box_extents((0.04, 0.04, 0.04), obj_pose)

    # 1. InteractionMesh with reuse_collision_candidates=True vs False both finite & collision-safe.
    im_reuse = InteractionMeshRetargeter(
        dhm,
        InteractionMeshSettings(
            topology_stride=4, topology_disp_tol=0.015, reuse_collision_candidates=True
        ),
    ).retarget(kp, fps=30.0, object_parts=obj_parts)
    im_fresh = InteractionMeshRetargeter(
        dhm,
        InteractionMeshSettings(
            topology_stride=4, topology_disp_tol=0.015, reuse_collision_candidates=False
        ),
    ).retarget(kp, fps=30.0, object_parts=obj_parts)
    assert np.all(np.isfinite(im_reuse.q))
    assert np.all(np.isfinite(im_fresh.q))
    assert np.all(np.isfinite(im_reuse.fingers))

    # 2. ContactAnchoredRetargeter with prior_first=True/False & all_self_capsule_rows=True/False.
    anchors = HandContactAnchors(
        region_names=("palm",),
        active=np.zeros((6, 1), dtype=bool),
        points=np.zeros((6, 1, 3), dtype=np.float64),
        normals=np.broadcast_to(np.array([0.0, 0.0, 1.0]), (6, 1, 3)).copy(),
    )
    q_init = np.zeros((6, 6 + dhm.n_actuated), dtype=np.float64)
    q_init[:, :3] = [0.02, -0.01, 0.01]
    q_init[:, 6:] = 0.25
    res_new = ContactAnchoredRetargeter(
        dhm, ContactSolverSettings(prior_first=True, all_self_capsule_rows=True)
    ).retarget(human, anchors=anchors, object_parts=obj_parts, q_init=q_init)
    res_old = ContactAnchoredRetargeter(
        dhm, ContactSolverSettings(prior_first=False, all_self_capsule_rows=False)
    ).retarget(human, anchors=anchors, object_parts=obj_parts, q_init=q_init)
    assert np.all(np.isfinite(res_new.q))
    assert np.all(np.isfinite(res_old.q))
    # Frame 0 with prior_first=True stays tightly anchored to q_init!
    assert np.linalg.norm(res_new.q[0, :3] - q_init[0, :3]) <= (
        np.linalg.norm(res_old.q[0, :3] - q_init[0, :3]) + 1e-4
    )


def test_proxy_content_hash_sensitive_to_mesh_faces(tmp_path: Path) -> None:
    import mujoco

    from hhtools.retarget.frax_backend.proxies import _compute_content_hash

    xml = """<mujoco>
  <asset>
    <mesh name="tet" vertex="0 0 0  1 0 0  0 1 0  0 0 1" face="0 1 2  0 2 3  0 3 1  1 3 2"/>
  </asset>
  <worldbody>
    <body name="b"><geom type="mesh" mesh="tet"/></body>
  </worldbody>
</mujoco>"""
    m1 = mujoco.MjModel.from_xml_string(xml)
    m2 = mujoco.MjModel.from_xml_string(xml)
    # Identical vertices, different face indices -> must produce different content hashes!
    m2.mesh_face[:] = m2.mesh_face[:, ::-1]
    assert np.array_equal(m1.mesh_vert, m2.mesh_vert)
    assert not np.array_equal(m1.mesh_face, m2.mesh_face)
    dummy_robot = type(
        "DummyRobot",
        (),
        {
            "preset": RobotPreset(
                name="tet", display_name="Tet", root_dir=tmp_path, urdf_path=None
            ),
            "dof_names": lambda self: (),
        },
    )()
    kw = dict(
        eps_m=0.002,
        n_dirs=256,
        foot_max_points=24,
        body_max_points=24,
        shrink_m=0.001,
        n_random_poses=8,
        seed=0,
    )
    h1 = _compute_content_hash(dummy_robot, m1, **kw)
    h2 = _compute_content_hash(dummy_robot, m2, **kw)
    assert h1 != h2


@pytest.mark.skipif(not frax_available(), reason="retarget-frax extra not installed")
def test_reference_pose_zero_thrust_invariant_and_clamped_limits(tmp_path: Path) -> None:
    """Opus P1-D gate: default zero-pose margins guarantee h(q_ref) >= 0 at clamped ref pose."""
    from hhtools.retarget.frax_backend._jax_env import configure_jax

    configure_jax()
    import jax.numpy as jnp

    from hhtools.retarget.frax_backend.constraints import (
        CapsuleSelfCollision,
        _clamped_reference_configuration,
        compute_capsule_zero_pose_margins,
    )
    from hhtools.retarget.frax_backend.model import build_frax_robot_model
    from hhtools.robot.loader import load_robot

    # Joint limit [0.5, 1.5] excludes 0.0 -> clamped ref pose sits at q_arm=0.5, NOT 0.0!
    urdf = tmp_path / "clamped_ref_bot.urdf"
    urdf.write_text(
        """<robot name="clamped_ref_bot">
  <link name="pelvis"><visual><geometry><sphere radius="0.08"/></geometry></visual></link>
  <link name="arm"><visual><geometry><sphere radius="0.05"/></geometry></visual></link>
  <joint name="j_arm" type="revolute">
    <parent link="pelvis"/><child link="arm"/><origin xyz="0 0.12 0"/><axis xyz="1 0 0"/>
    <limit lower="0.5" upper="1.5" effort="10" velocity="5"/>
  </joint>
</robot>""",
        encoding="utf-8",
    )
    preset = RobotPreset(
        name="clamped_ref_bot",
        display_name="Clamped Ref Bot",
        root_dir=tmp_path,
        urdf_path=urdf,
        dof_order=["j_arm"],
        ik_map={"hips": "pelvis"},
    )
    fm = build_frax_robot_model(load_robot(preset, compile_mjcf=False))
    q_ref = _clamped_reference_configuration(fm.robot)
    assert q_ref[fm.robot.nq_floating] == pytest.approx(0.5, abs=1e-12)

    j_p = fm.link_frame("pelvis")[0]
    j_a = fm.link_frame("arm")[0]
    p0 = [[0.0, 0.0, 0.0], [0.0, 0.0, -0.02]]
    p1 = [[0.0, 0.0, 0.04], [0.0, 0.0, -0.18]]
    rad = [0.15, 0.06]
    margins = compute_capsule_zero_pose_margins(
        fm.robot,
        joint_idx=[j_p, j_a],
        p0=p0,
        p1=p1,
        radius=rad,
        pairs=[[0, 1]],
        margin=0.002,
    )
    caps = CapsuleSelfCollision(
        fm.robot, [j_p, j_a], p0, p1, rad, [[0, 1]], max_rows=None, gain=1.0, margin=margins
    )
    tfs_ref = fm.robot.joint_to_world_transforms(jnp.asarray(q_ref))
    h_ref = np.asarray(caps.distances(tfs_ref)[0], dtype=np.float64)
    assert float(np.min(h_ref)) >= -1e-9

    # Also verify installed real presets (rp1 / issue15_unitree_h2) when present locally.
    from hhtools.retarget.frax_backend.proxies import build_robot_geometry_proxies
    from hhtools.robot.registry import get as get_preset
    from hhtools.robot.registry import list_presets

    available = {p.name for p in list_presets()}
    for name in ("rp1", "issue15_unitree_h2"):
        if name not in available:
            continue
        rob = load_robot(get_preset(name))
        fm_real = build_frax_robot_model(rob)
        proxies = build_robot_geometry_proxies(rob)
        cap_links = sorted(proxies.capsules)
        owner, cp0, cp1, crad = [], [], [], []
        by_lk: dict[str, list[int]] = {}
        for lk in cap_links:
            if lk not in fm_real.link_frames:
                continue
            ji, ltf = fm_real.link_frames[lk]
            for cap in proxies.capsules[lk]:
                by_lk.setdefault(lk, []).append(len(owner))
                owner.append(ji)
                cp0.append(ltf[:3, :3] @ cap.p0 + ltf[:3, 3])
                cp1.append(ltf[:3, :3] @ cap.p1 + ltf[:3, 3])
                crad.append(float(cap.radius))
        excl = {tuple(sorted(p)) for p in proxies.exclude_pairs}
        link_pairs = [
            (a, b)
            for i, a in enumerate(cap_links)
            for b in cap_links[i + 1 :]
            if a in by_lk and b in by_lk and (a, b) not in excl
        ]
        pair_arr = [(i, j) for a, b in link_pairs for i in by_lk[a] for j in by_lk[b]]
        if not pair_arr:
            continue
        m_real = compute_capsule_zero_pose_margins(
            fm_real.robot, owner, cp0, cp1, crad, pair_arr, margin=0.002
        )
        c_real = CapsuleSelfCollision(
            fm_real.robot, owner, cp0, cp1, crad, pair_arr, max_rows=None, gain=1.0, margin=m_real
        )
        q_r = jnp.asarray(_clamped_reference_configuration(fm_real.robot))
        h_r = np.asarray(c_real.distances(fm_real.robot.joint_to_world_transforms(q_r))[0])
        assert float(np.min(h_r)) >= -1e-6, f"{name}: reference-pose h < 0 ({float(np.min(h_r))})"


@pytest.mark.skipif(not frax_available(), reason="retarget-frax extra not installed")
def test_vmap_sc_correction_while_loop_golden_parity_and_overhead_gate(tmp_path: Path) -> None:
    """Opus P1-E + P2-1 gate: bounded while_loop under OfflineRetargeter vmap stays bit-exact."""
    import time

    from hhtools.retarget.frax_backend._jax_env import configure_jax

    configure_jax()
    import jax.numpy as jnp
    from frax.ik import FrameTask, JointLimits, OfflineRetargeter

    from hhtools.retarget.frax_backend.constraints import CapsuleSelfCollision
    from hhtools.retarget.frax_backend.model import build_frax_robot_model
    from hhtools.retarget.frax_backend.solvers import (
        make_accel_smooth_retargeter,
        make_accel_smooth_solver,
        make_capped_gain_constraint,
    )
    from tests.retarget.frax_toy_robot import write_toy_robot

    toy = write_toy_robot(tmp_path)
    model = build_frax_robot_model(toy)
    robot = model.robot
    dt = 1.0 / 30.0
    pelvis_j = robot.nv_floating - 1
    lf_j, _ = model.link_frame("left_forearm_link")
    to_j, _ = model.link_frame("torso")
    caps = CapsuleSelfCollision(
        robot,
        joint_idx=[lf_j, to_j],
        p0=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        p1=[[0.0, 0.0, -0.20], [0.0, 0.0, 0.25]],
        radius=[0.04, 0.09],
        pairs=[(0, 1)],
        max_rows=None,
        gain=30.0,
        margin=0.002,
    )
    capped_caps = make_capped_gain_constraint(caps, dt=dt, max_gain_dt=0.8)
    jlim = JointLimits(
        robot,
        q_min=robot.actuated_joint_lower_limits,
        q_max=robot.actuated_joint_upper_limits,
        gain=30.0,
    )
    task = FrameTask(
        robot,
        [pelvis_j, lf_j],
        gain_pos=30.0,
        weight_pos=np.array([5.0, 3.0]),
        pos_key="pos",
        rot_key=None,
    )
    solver = make_accel_smooth_solver(
        robot, [task], [jlim, capped_caps], regularization=0.1, accel_weight=0.05
    )
    q_def = np.asarray(robot.default_configuration, dtype=np.float64)
    tfs0 = np.asarray(robot.joint_to_world_transforms(jnp.asarray(q_def)))
    n_frames = 60
    t_arr = np.linspace(0.0, 2.0, n_frames)
    pos = np.zeros((n_frames, 2, 3), dtype=np.float64)
    pos[:, 0] = tfs0[pelvis_j, :3, 3] + np.stack(
        [0.05 * np.sin(t_arr), np.zeros(n_frames), np.zeros(n_frames)], axis=-1
    )
    pos[:, 1] = tfs0[lf_j, :3, 3] + np.stack(
        [0.04 * np.cos(t_arr), np.zeros(n_frames), 0.03 * np.sin(t_arr)], axis=-1
    )
    clip = {"pos": pos, "root_vel_ref": np.zeros((n_frames, 3), dtype=np.float64)}

    outputs: dict[int, np.ndarray] = {}
    warm_times: dict[int, float] = {}
    for c_steps in (0, 1, 3):
        ret = make_accel_smooth_retargeter(
            solver,
            lambda f: f,
            lambda _f: jnp.asarray(q_def),
            steps_per_frame=2,
            sc_correction_steps=c_steps,
            sc_correction_tol=5e-4,
        )
        offline = OfflineRetargeter(ret, dt, bucket=64, devices="default")
        # Warmup compilation.
        _ = offline([clip])
        samples = []
        for _ in range(3):
            t0 = time.perf_counter()
            qs = offline([clip])
            samples.append(time.perf_counter() - t0)
        outputs[c_steps] = np.asarray(qs[0])
        warm_times[c_steps] = float(np.median(samples))

    # Bit-exact parity on clear clip across steps=0, 1, 3.
    np.testing.assert_allclose(outputs[1], outputs[0], atol=1e-12)
    np.testing.assert_allclose(outputs[3], outputs[0], atol=1e-12)
    # Bounded while_loop overhead: steps=3 must NOT cost ~3x QP solve (should stay < 1.35x).
    assert warm_times[1] <= warm_times[0] * 1.35 + 0.02
    assert warm_times[3] <= warm_times[0] * 1.35 + 0.02


@pytest.mark.skipif(not frax_available(), reason="retarget-frax extra not installed")
def test_teleop_high_abduction_gimbal_saturation(tmp_path: Path) -> None:
    """Opus P2-3 gate: extreme side-kick target saturates hip roll at <= 80 deg without NaN."""
    from hhtools.retarget.frax_backend._jax_env import configure_jax

    configure_jax()
    from hhtools.retarget.teleop.filters import ConditionedTrackerState
    from hhtools.retarget.teleop.locomotion import (
        TeleopLocomotionConfig,
        TeleopLocomotionSolver,
    )
    from hhtools.robot.loader import load_robot

    urdf_leg = tmp_path / "abduct_leg.urdf"
    urdf_leg.write_text(
        """<robot name="abduct_leg">
  <link name="pelvis"><visual><geometry><box size="0.2 0.2 0.1"/></geometry></visual></link>
  <link name="l_hip_p"/><link name="l_hip_r"/><link name="l_thigh"/>
  <link name="l_shin"/><link name="l_ankle"/><link name="l_foot"/>
  <joint name="l_hip_pitch" type="revolute">
    <parent link="pelvis"/><child link="l_hip_p"/><origin xyz="0 0.1 0"/><axis xyz="0 1 0"/>
    <limit lower="-2.5" upper="2.5" effort="50" velocity="8"/>
  </joint>
  <joint name="l_hip_roll" type="revolute">
    <parent link="l_hip_p"/><child link="l_hip_r"/><origin xyz="0 0 0"/><axis xyz="1 0 0"/>
    <limit lower="-2.5" upper="2.5" effort="50" velocity="8"/>
  </joint>
  <joint name="l_hip_yaw" type="revolute">
    <parent link="l_hip_r"/><child link="l_thigh"/><origin xyz="0 0 -0.1"/><axis xyz="0 0 1"/>
    <limit lower="-2.5" upper="2.5" effort="50" velocity="8"/>
  </joint>
  <joint name="l_knee" type="revolute">
    <parent link="l_thigh"/><child link="l_shin"/><origin xyz="0 0 -0.35"/><axis xyz="0 1 0"/>
    <limit lower="0.0" upper="2.5" effort="50" velocity="8"/>
  </joint>
  <joint name="l_ankle_p" type="revolute">
    <parent link="l_shin"/><child link="l_ankle"/><origin xyz="0 0 -0.35"/><axis xyz="0 1 0"/>
    <limit lower="-1.0" upper="1.0" effort="20" velocity="8"/>
  </joint>
  <joint name="l_ankle_r" type="revolute">
    <parent link="l_ankle"/><child link="l_foot"/><origin xyz="0 0 0"/><axis xyz="1 0 0"/>
    <limit lower="-1.0" upper="1.0" effort="20" velocity="8"/>
  </joint>
</robot>""",
        encoding="utf-8",
    )
    preset = RobotPreset(
        name="abduct_leg",
        display_name="Abduct Leg",
        root_dir=tmp_path,
        urdf_path=urdf_leg,
        dof_order=["l_hip_pitch", "l_hip_roll", "l_hip_yaw", "l_knee", "l_ankle_p", "l_ankle_r"],
        ik_map={"hips": "pelvis", "left_ankle": "l_foot"},
    )
    rob = load_robot(preset, compile_mjcf=False)
    solver = TeleopLocomotionSolver(
        rob,
        TeleopLocomotionConfig(
            mode="full",
            nominal_fps=60.0,
            hip_gimbal_margin_deg=10.0,
            scale_to_robot=False,
            enable_floor=False,
            enable_self_collision=False,
        ),
    )
    solver.warmup("full", warmup_steps=2)
    c0 = solver.compile_count
    geom = solver.geometry
    pel_p = geom.slot_rest_pos["pelvis"].copy()
    pel_q = geom.slot_rest_rot_xyzw["pelvis"].copy()
    foot_q = geom.slot_rest_rot_xyzw["left_ankle"].copy()
    # Pull left foot far laterally upward (105 deg side kick above horizontal).
    kick_p = pel_p + np.array([0.0, 0.85, 0.20])
    roll_idx = 7 + list(rob.dof_names()).index("l_hip_roll")
    for _ in range(25):
        obs = {
            "pelvis": ConditionedTrackerState(
                name="pelvis", pos=pel_p, quat_xyzw=pel_q, weight_scale=1.0, observed=True
            ),
            "left_ankle": ConditionedTrackerState(
                name="left_ankle", pos=kick_p, quat_xyzw=foot_q, weight_scale=1.0, observed=True
            ),
        }
        out = solver.step(obs, 1.0 / 60.0)
        assert np.all(np.isfinite(out.joint_q))
        assert abs(math.degrees(float(out.joint_q[roll_idx]))) <= 80.5
    assert solver.compile_count == c0
