# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for Phase 2 MultiStepRetargeter, AccelSmoothSolver, and AccelSmoothRetargeter."""

from __future__ import annotations

import numpy as np
import pytest

from hhtools.retarget.frax_backend.solvers import (
    make_accel_smooth_retargeter,
    make_accel_smooth_solver,
    make_capped_gain_constraint,
    make_multi_step_retargeter,
    resolve_emr_qp_weights,
    semantic_b_step_limits,
)


def _setup_toy(tmp_path):
    pytest.importorskip("frax")
    pytest.importorskip("jax")
    from hhtools.retarget.frax_backend._jax_env import configure_jax

    configure_jax()
    from hhtools.retarget.frax_backend.model import build_frax_robot_model
    from tests.retarget.frax_toy_robot import write_toy_robot

    toy = write_toy_robot(tmp_path)
    return toy, build_frax_robot_model(toy)


def test_semantic_b_multistep_enforces_net_frame_velocity_and_root_caps(tmp_path):
    """Under Semantic B (K=2), net per-frame joint delta & root angular speed stay <= caps."""
    import jax.numpy as jnp
    from frax.ik import FrameTask, JointLimits

    from hhtools.retarget.frax_backend.pipeline import _RootAngularSpeedLimit

    _toy, model = _setup_toy(tmp_path)
    robot = model.robot
    fps = 30.0
    dt = 1.0 / fps
    k_steps = 2
    v_cap = 2.0  # rad/s net per-frame joint velocity cap
    omega_cap = 1.5  # rad/s net per-frame root angular speed cap

    n_act = robot.nv - robot.nv_floating
    lim = semantic_b_step_limits(
        steps_per_frame=k_steps,
        fps=fps,
        joint_v_max=np.full(n_act, v_cap),
        root_angular_cap=omega_cap,
    )

    pelvis_j = robot.nv_floating - 1
    lhand_j, _ = model.link_frame("left_hand_link")
    task_p = FrameTask(
        robot,
        [pelvis_j, lhand_j],
        gain_pos=fps,
        weight_pos=np.array([5.0, 5.0]),
        pos_key="pos",
        rot_key=None,
    )
    task_r = FrameTask(
        robot,
        [pelvis_j],
        gain_rot=fps,
        weight_rot=np.array([5.0]),
        pos_key=None,
        rot_key="rmat",
    )
    jlim = JointLimits(
        robot,
        q_min=robot.actuated_joint_lower_limits,
        q_max=robot.actuated_joint_upper_limits,
        v_max=lim.joint_v_max,
        v_min=-lim.joint_v_max,
        gain=fps,
    )
    rcap = _RootAngularSpeedLimit(robot, gain=fps)

    solver = make_accel_smooth_solver(
        robot,
        [task_p, task_r],
        [jlim, rcap],
        regularization=0.05,
        root_smooth_weight=0.05,
    )
    q_def = np.asarray(robot.default_configuration, dtype=np.float64)
    retargeter = make_multi_step_retargeter(
        solver, lambda f: f, lambda _f: jnp.asarray(q_def), steps_per_frame=k_steps
    )

    # Create a harsh jump in both left hand target and pelvis yaw to saturate all speed caps.
    tfs0 = np.asarray(robot.joint_to_world_transforms(jnp.asarray(q_def)))
    p_pelvis0 = tfs0[pelvis_j, :3, 3]
    p_hand0 = tfs0[lhand_j, :3, 3]
    n_frames = 10
    pos = np.zeros((n_frames, 2, 3), dtype=np.float64)
    pos[:, 0] = p_pelvis0
    pos[:, 1] = p_hand0
    pos[3:, 1] = p_hand0 + np.array([0.45, -0.35, 0.30])  # large step jump!

    rmat = np.broadcast_to(np.eye(3), (n_frames, 1, 3, 3)).copy()
    ang = 1.2  # sudden 1.2 rad yaw jump on frame 3!
    rmat[3:, 0] = np.array(
        [[np.cos(ang), -np.sin(ang), 0.0], [np.sin(ang), np.cos(ang), 0.0], [0.0, 0.0, 1.0]]
    )
    frames = {
        "pos": jnp.asarray(pos),
        "rmat": jnp.asarray(rmat),
        "root_cap": jnp.full((n_frames,), float(lim.root_angular_cap)),
    }
    q_traj, infos, _ = retargeter.retarget_clip(frames, dt)
    q_np = np.asarray(q_traj)
    assert np.all(np.isfinite(q_np))
    assert int(np.sum(np.asarray(infos.nonfinite_fallback))) == 0

    # Net per-frame joint velocity across all K=2 substeps MUST NOT exceed v_cap!
    dq_per_s = np.max(np.abs(np.diff(q_np[:, robot.nq_floating :], axis=0))) / dt
    assert dq_per_s <= v_cap + 1e-3

    # Net per-frame root angular rotation speed MUST NOT exceed omega_cap!
    quats = q_np[:, 3:7]
    dots = np.clip(np.abs(np.sum(quats[1:] * quats[:-1], axis=1)), 0.0, 1.0)
    ang_vel = 2.0 * np.arccos(dots) / dt
    assert float(np.max(ang_vel)) <= omega_cap + 1e-2


def test_sca_chain_locality_and_fps_invariant_decay(tmp_path):
    """SCA triggers ONLY on colliding chain DOFs (not other limbs/base) and decays at 0.85/30Hz."""
    import jax.numpy as jnp
    from frax.ik import FrameTask

    from hhtools.retarget.frax_backend.constraints import CapsuleSelfCollision

    _toy, model = _setup_toy(tmp_path)
    robot = model.robot

    # Put one capsule on left_forearm_link (y=+0.20 at q=0) and one on torso (y=0).
    # Sum of radii = 0.14 m -> 6 cm clear at q=0, colliding when left_shoulder_roll rolls inward.
    lf_j, _ = model.link_frame("left_forearm_link")
    to_j, _ = model.link_frame("torso")
    caps = CapsuleSelfCollision(
        robot,
        joint_idx=[lf_j, to_j],
        p0=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        p1=[[0.0, 0.0, -0.20], [0.0, 0.0, 0.25]],
        radius=[0.04, 0.10],
        pairs=[(0, 1)],
        max_rows=None,
        gain=30.0,
        margin=0.002,
    )
    capped_caps = make_capped_gain_constraint(caps, dt=1.0 / 30.0, max_gain_dt=0.8)

    pelvis_j = robot.nv_floating - 1
    task = FrameTask(
        robot, [pelvis_j], gain_pos=30.0, weight_pos=np.array([5.0]), pos_key="pos", rot_key=None
    )
    solver = make_accel_smooth_solver(
        robot,
        [task],
        [capped_caps],
        regularization=0.1,
        sca_smooth_weight=0.5,
    )
    q_def = np.asarray(robot.default_configuration, dtype=np.float64)
    retargeter = make_accel_smooth_retargeter(
        solver,
        lambda f: f,
        lambda _f: jnp.asarray(q_def),
        steps_per_frame=2,
        sca_decay=0.85,
        sca_dist_thresh=0.02,
    )

    # Pose 1: roll left shoulder strongly inward so left_forearm_link touches torso.
    idx_map = robot.joint_name_to_index
    q_near = jnp.asarray(q_def)
    l_roll_q = robot.nq_floating + (idx_map["left_shoulder_roll_joint"] - robot.nv_floating)
    q_near = q_near.at[l_roll_q].set(-1.1)

    tfs_near = robot.joint_to_world_transforms(q_near)
    mask_near = np.asarray(capped_caps.active_dof_mask(tfs_near, dist_thresh=0.05))
    # Floating base (0:6), right arm, and both legs MUST be strictly False!
    assert not np.any(mask_near[: robot.nv_floating])
    for name in (
        "waist_yaw_joint",
        "right_shoulder_pitch_joint",
        "right_shoulder_roll_joint",
        "right_elbow_joint",
        "left_hip_pitch_joint",
        "right_hip_pitch_joint",
        "left_knee_joint",
    ):
        assert not mask_near[idx_map[name]], f"unrelated joint {name} should not be masked"
    # Left arm chain DOFs MUST be True!
    for name in ("left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_elbow_joint"):
        assert mask_near[idx_map[name]], f"left arm joint {name} should be masked"

    # Verify decay rate across 30 Hz vs 60 Hz over the same elapsed time (1/30 s):
    # Starting from act=1.0 on a clear pose (q_def), 1 step at 30 Hz == 2 steps at 60 Hz == 0.85!
    p0 = np.asarray(robot.joint_to_world_transforms(jnp.asarray(q_def))[pelvis_j, :3, 3])
    frame_clear = {"pos": jnp.asarray(p0[None]), "root_vel_ref": jnp.zeros(3)}
    st0, _ = retargeter.init(frame_clear)
    l_idx = idx_map["left_shoulder_roll_joint"]
    st_hot = st0._replace(act=st0.act.at[l_idx].set(1.0))

    st_30, _ = retargeter.step(st_hot, frame_clear, 1.0 / 30.0)
    st_60_1, _ = retargeter.step(st_hot, frame_clear, 1.0 / 60.0)
    st_60_2, _ = retargeter.step(st_60_1, frame_clear, 1.0 / 60.0)
    assert float(st_30.act[l_idx]) == pytest.approx(0.85, abs=1e-6)
    assert float(st_60_2.act[l_idx]) == pytest.approx(0.85, abs=1e-6)
    assert float(st_30.act[idx_map["right_hip_pitch_joint"]]) == pytest.approx(0.0, abs=1e-12)


def test_nan_injection_rolls_back_safely_and_recovers_without_poisoning_scan(tmp_path):
    """Injecting NaN into frame t rolls back cleanly (q[t]==q[t-1]) and recovers on frame t+1."""
    import jax.numpy as jnp
    from frax.ik import FrameTask, JointLimits

    _toy, model = _setup_toy(tmp_path)
    robot = model.robot
    fps = 30.0
    dt = 1.0 / fps
    pelvis_j = robot.nv_floating - 1
    lhand_j, _ = model.link_frame("left_hand_link")
    task = FrameTask(
        robot,
        [pelvis_j, lhand_j],
        gain_pos=fps,
        weight_pos=np.array([5.0, 3.0]),
        pos_key="pos",
        rot_key=None,
    )
    jlim = JointLimits(
        robot,
        q_min=robot.actuated_joint_lower_limits,
        q_max=robot.actuated_joint_upper_limits,
        gain=fps,
    )
    solver = make_accel_smooth_solver(
        robot,
        [task],
        [jlim],
        regularization=0.1,
        root_smooth_weight=0.05,
        sca_smooth_weight=0.2,
    )
    q_def = np.asarray(robot.default_configuration, dtype=np.float64)
    retargeter = make_accel_smooth_retargeter(
        solver, lambda f: f, lambda _f: jnp.asarray(q_def), steps_per_frame=2
    )

    tfs0 = np.asarray(robot.joint_to_world_transforms(jnp.asarray(q_def)))
    n_frames = 12
    pos = np.zeros((n_frames, 2, 3), dtype=np.float64)
    pos[:, 0] = tfs0[pelvis_j, :3, 3] + np.linspace(0.0, 0.2, n_frames)[:, None] * [1.0, 0.0, 0.0]
    pos[:, 1] = tfs0[lhand_j, :3, 3] + np.linspace(0.0, 0.2, n_frames)[:, None] * [1.0, 0.0, 0.0]
    # Poison frame 5 with NaN!
    pos[5, 0, :] = np.nan

    frames = {
        "pos": jnp.asarray(pos),
        "root_vel_ref": jnp.zeros((n_frames, 3)),
    }
    q_traj, infos, _ = retargeter.retarget_clip(frames, dt)
    q_np = np.asarray(q_traj)
    fb = np.asarray(infos.nonfinite_fallback)

    # Zero NaNs anywhere in output trajectory; frame 5 rolled back to frame 4; frame 6+ recovered!
    assert np.all(np.isfinite(q_np))
    assert fb[4] == 1  # infos index f-1 corresponds to frame f=5
    assert np.allclose(q_np[5], q_np[4], atol=1e-12)
    assert int(np.sum(fb[5:])) == 0
    # Pelvis continued tracking forward on frames 6..11 after recovery.
    assert q_np[11, 0] > q_np[5, 0] + 0.05


def test_accel_smooth_fps_consistency_scale_invariance_and_offline_vmap(tmp_path):
    """30/60/120 Hz consistency, alpha weight scale invariance, and OfflineRetargeter batching."""
    import jax.numpy as jnp
    from frax.ik import FrameTask, OfflineRetargeter

    _toy, model = _setup_toy(tmp_path)
    robot = model.robot
    pelvis_j = robot.nv_floating - 1
    lhand_j, _ = model.link_frame("left_hand_link")
    q_def = np.asarray(robot.default_configuration, dtype=np.float64)
    tfs0 = np.asarray(robot.joint_to_world_transforms(jnp.asarray(q_def)))

    def _run_at_fps(fps: float, alpha: float = 1.0):
        duration = 0.5
        n_frames = int(round(duration * fps)) + 1
        t = np.linspace(0.0, duration, n_frames)
        pos = np.zeros((n_frames, 2, 3), dtype=np.float64)
        shift = 0.15 * (1.0 - np.cos(2.0 * np.pi * t))
        pos[:, 0] = tfs0[pelvis_j, :3, 3] + shift[:, None] * np.array([1.0, 0.0, 0.0])
        pos[:, 1] = tfs0[lhand_j, :3, 3] + shift[:, None] * np.array([1.0, 0.0, 0.2])
        root_vel = np.zeros((n_frames, 3), dtype=np.float64)
        root_vel[1:] = np.diff(pos[:, 0], axis=0) * fps

        w_pos = np.array([5.0, 3.0]) * alpha
        resolved = resolve_emr_qp_weights(
            w_pos,
            gain=fps,
            rel_regularization=0.05,
            rel_root_smooth=0.05,
            rel_sca_smooth=0.2,
            rel_accel_smooth=0.15,
        )
        assert resolved.accel_weight == pytest.approx(
            0.15 * (resolved.task_scale / resolved.reference_scale) ** 2 * (fps / 30.0)
        )
        task = FrameTask(
            robot, [pelvis_j, lhand_j], gain_pos=fps, weight_pos=w_pos, pos_key="pos", rot_key=None
        )
        solver = make_accel_smooth_solver(
            robot,
            [task],
            regularization=resolved.regularization,
            damping=resolved.damping,
            root_smooth_weight=resolved.root_smooth_weight,
            sca_smooth_weight=resolved.sca_smooth_weight,
            accel_weight=resolved.accel_weight,
        )
        ret = make_accel_smooth_retargeter(
            solver, lambda f: f, lambda _f: jnp.asarray(q_def), steps_per_frame=2
        )
        frames = {"pos": jnp.asarray(pos), "root_vel_ref": jnp.asarray(root_vel)}
        q_traj, _, _ = ret.retarget_clip(frames, 1.0 / fps)
        return np.asarray(q_traj), ret, frames

    # 1. Exact scale invariance under alpha in {0.1, 1.0, 10.0} at 30 Hz.
    q_1, ret_30, frames_30 = _run_at_fps(30.0, alpha=1.0)
    q_lo, _, _ = _run_at_fps(30.0, alpha=0.1)
    q_hi, _, _ = _run_at_fps(30.0, alpha=10.0)
    assert np.max(np.abs(q_lo - q_1)) < 1e-7
    assert np.max(np.abs(q_hi - q_1)) < 1e-7

    # 2. 30 / 60 / 120 Hz consistency at the same physical timestamps!
    q_60, _, _ = _run_at_fps(60.0)
    q_120, _, _ = _run_at_fps(120.0)
    assert np.max(np.abs(q_60[::2, :3] - q_1[:, :3])) < 0.015  # < 15 mm across 2x fps
    assert np.max(np.abs(q_120[::4, :3] - q_1[:, :3])) < 0.020  # < 20 mm across 4x fps

    # 3. OfflineRetargeter (device_vmap + bucket padding + truncation) works with SmoothState!
    clip_a = {k: np.asarray(v) for k, v in frames_30.items()}
    clip_b = {k: np.asarray(v)[:10] for k, v in frames_30.items()}
    offline = OfflineRetargeter(ret_30, 1.0 / 30.0, bucket=16, devices="default")
    qs = offline([clip_a, clip_b])
    assert len(qs) == 2
    assert qs[0].shape == q_1.shape
    assert qs[1].shape == (10, robot.nq)
    assert np.max(np.abs(qs[0] - q_1)) < 1e-10
    assert np.max(np.abs(qs[1] - q_1[:10])) < 1e-10
