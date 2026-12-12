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


def test_liftoff_cost_preserves_original_tracking_and_vertical_rows(tmp_path):
    _, model = _setup_toy(tmp_path)
    import jax.numpy as jnp

    from hhtools.retarget.frax_backend.pipeline import _WeightedFrameTask

    robot = model.robot
    joints = [robot.nv_floating - 1, robot.nv - 1]
    task = _WeightedFrameTask(
        robot, joints, gain=30, offsets=None, pos_key="pos", rot_key=None, w_key="w_pos"
    )
    q = jnp.asarray(robot.default_configuration)
    targets = robot.joint_to_world_transforms(q)[np.asarray(joints), :3, 3] + 0.04
    ref = {"pos": targets, "w_pos": jnp.array([2.0, 3.0])}
    j0, v0, w0 = task.linearize(q, ref)
    ref["liftoff_xy"] = jnp.array([[0.0, 0.0, 0.0], [-1.0, 0.25, 4.0]])
    jac, vel, weight = task.linearize(q, ref)
    np.testing.assert_array_equal(jac, j0)
    np.testing.assert_allclose(weight**2, w0**2 * np.array([1, 1, 1, 5, 5, 1]))
    extra = np.array([0, 0, 0, -1.0, 0.25, 0])
    np.testing.assert_allclose(weight**2 * vel, w0**2 * (v0 + 4.0 * extra))


def test_semantic_b_multistep_enforces_net_frame_velocity_and_root_caps(tmp_path):
    """Under Semantic B (K=2), net per-frame joint delta & root angular speed stay <= caps."""
    _toy, model = _setup_toy(tmp_path)
    import jax.numpy as jnp
    from frax.ik import FrameTask, JointLimits

    from hhtools.retarget.frax_backend.pipeline import _RootAngularSpeedLimit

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
    _toy, model = _setup_toy(tmp_path)
    import jax.numpy as jnp
    from frax.ik import FrameTask

    from hhtools.retarget.frax_backend.constraints import CapsuleSelfCollision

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
    _toy, model = _setup_toy(tmp_path)
    import jax.numpy as jnp
    from frax.ik import FrameTask, JointLimits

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
    _toy, model = _setup_toy(tmp_path)
    import jax.numpy as jnp
    from frax.ik import FrameTask, OfflineRetargeter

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
        scale_sq = (resolved.task_scale / resolved.reference_scale) ** 2
        assert resolved.root_smooth_weight == pytest.approx(0.05 * scale_sq)
        assert resolved.sca_smooth_weight == pytest.approx(0.2 * scale_sq)
        assert resolved.accel_weight == pytest.approx(0.15 * scale_sq)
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

    # 2. 30 / 60 / 120 Hz physical consistency on BOTH root AND actuated joints!
    q_60, _, _ = _run_at_fps(60.0)
    q_120, _, _ = _run_at_fps(120.0)
    assert np.max(np.abs(q_60[::2, :3] - q_1[:, :3])) < 0.008  # < 8 mm across 2x fps
    assert np.max(np.abs(q_120[::4, :3] - q_1[:, :3])) < 0.012  # < 12 mm across 4x fps
    # Actuated joints also stay consistent across 30 / 60 / 120 Hz!
    act0 = robot.nq_floating
    assert np.max(np.abs(q_60[::2, act0:] - q_1[:, act0:])) < 0.05
    assert np.max(np.abs(q_120[::4, act0:] - q_1[:, act0:])) < 0.08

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


def test_late_substep_failure_rolls_back_whole_frame_atomically_and_preserves_state(tmp_path):
    """Astra P1-6 & Opus P2-4: NaN on substep 2 reverts whole frame & keeps v_prev/act intact."""
    _toy, model = _setup_toy(tmp_path)
    import jax.numpy as jnp
    from frax.ik import FrameTask

    robot = model.robot
    pelvis_j = robot.nv_floating - 1
    q_def = np.asarray(robot.default_configuration, dtype=np.float64)
    tfs0 = np.asarray(robot.joint_to_world_transforms(jnp.asarray(q_def)))
    p0 = tfs0[pelvis_j, :3, 3]
    fps = 30.0
    dt = 1.0 / fps

    task = FrameTask(
        robot, [pelvis_j], gain_pos=fps, weight_pos=np.array([5.0]), pos_key="pos", rot_key=None
    )
    base_solver = make_accel_smooth_solver(
        robot,
        [task],
        regularization=0.05,
        root_smooth_weight=0.05,
        sca_smooth_weight=0.1,
        accel_weight=0.1,
    )

    # Wrap solver.solve to inject NaN strictly on substep 2 (when q[0] > p0[0] + 0.01).
    class _FailSubstep2Solver:
        def __init__(self, inner):
            self._inner = inner

        def __getattr__(self, name):
            return getattr(self._inner, name)

        def solve(self, q, ref, ws):
            v, ws_out, info = self._inner.solve(q, ref, ws)
            poison = ref.get("poison_second", False) & (q[0] > p0[0] + 0.01)
            v_bad = jnp.where(poison, jnp.full_like(v, jnp.nan), v)
            return v_bad, ws_out, info

    wrapped = _FailSubstep2Solver(base_solver)

    for use_smooth in (False, True):
        if use_smooth:
            ret = make_accel_smooth_retargeter(
                wrapped, lambda f: f, lambda _f: jnp.asarray(q_def), steps_per_frame=2
            )
        else:
            ret = make_multi_step_retargeter(
                wrapped, lambda f: f, lambda _f: jnp.asarray(q_def), steps_per_frame=2
            )

        f0 = {
            "pos": jnp.asarray(p0[None]),
            "root_vel_ref": jnp.zeros(3),
            "poison_second": jnp.asarray(False),
        }
        st0, _ = ret.init(f0)
        # Seed non-zero v_prev and act on smooth retargeter to verify rollback preserves them!
        if use_smooth:
            v_seed = jnp.full((robot.nv,), 0.42, dtype=jnp.float64)
            act_seed = jnp.zeros((robot.nv,), dtype=jnp.float64).at[robot.nv_floating].set(0.75)
            st0 = st0._replace(v_prev=v_seed, act=act_seed)

        # Frame 1: target shifted +0.10m in X -> substep 1 advances past p0+0.01, substep 2 NaNs!
        f1 = {
            "pos": jnp.asarray((p0 + np.array([0.10, 0.0, 0.0]))[None]),
            "root_vel_ref": jnp.array([3.0, 0.0, 0.0]),
            "poison_second": jnp.asarray(True),
        }
        st1, info1 = ret.step(st0, f1, dt)
        assert int(info1.nonfinite_fallback) == 1
        # Whole frame MUST roll back atomically to st0.q (NO partial substep-1 advance!).
        assert np.allclose(np.asarray(st1.q), np.asarray(st0.q), atol=1e-12)
        # Warm start reset cleanly to zero.
        for arr in st1.qp_warm_start:
            assert np.all(np.asarray(arr) == 0.0)
        if use_smooth:
            # v_prev and act MUST be preserved (not zeroed or corrupted!).
            assert np.allclose(np.asarray(st1.v_prev), np.asarray(v_seed), atol=1e-12)
            assert np.allclose(np.asarray(st1.act), np.asarray(act_seed), atol=1e-12)

        # Frame 2 (clean): advances cleanly to target!
        f2 = {
            "pos": jnp.asarray((p0 + np.array([0.10, 0.0, 0.0]))[None]),
            "root_vel_ref": jnp.array([3.0, 0.0, 0.0]),
            "poison_second": jnp.asarray(False),
        }
        st2, info2 = ret.step(st1, f2, dt)
        assert int(info2.nonfinite_fallback) == 0
        assert float(st2.q[0]) > float(st0.q[0]) + 0.05


def test_init_fallback_diagnostics_on_single_frame_clip(tmp_path):
    """Astra P1-7: nonfinite init guess on a 1-frame clip reports init_fb == 1."""
    _toy, model = _setup_toy(tmp_path)
    import jax.numpy as jnp
    from frax.ik import FrameTask

    robot = model.robot
    pelvis_j = robot.nv_floating - 1
    q_def = np.asarray(robot.default_configuration, dtype=np.float64)
    p0 = np.asarray(robot.joint_to_world_transforms(jnp.asarray(q_def))[pelvis_j, :3, 3])

    task = FrameTask(
        robot, [pelvis_j], gain_pos=30.0, weight_pos=np.array([5.0]), pos_key="pos", rot_key=None
    )
    solver = make_accel_smooth_solver(robot, [task], regularization=0.1, accel_weight=0.1)
    ret = make_accel_smooth_retargeter(
        solver,
        lambda f: f,
        lambda _f: jnp.full_like(jnp.asarray(q_def), jnp.nan),
        steps_per_frame=2,
    )
    frames = {"pos": jnp.asarray(p0[None, None]), "root_vel_ref": jnp.zeros((1, 3))}
    q_all, infos, _iters, init_fb, _init_ov = ret.retarget_clip_with_diagnostics(frames, 1.0 / 30.0)
    assert q_all.shape == (1, robot.nq)
    assert np.all(np.isfinite(np.asarray(q_all)))
    assert int(init_fb) == 1
    assert infos.nonfinite_fallback.shape == (0,)

    # Astra R2 P1-4: finite pelvis initial_q + NaN non-pelvis target on a 1-frame clip
    # MUST report init_fb == 1 (never silently report init_fb == 0 / init_converged == True)
    # for BOTH AccelSmoothRetargeter and MultiStepRetargeter!
    lf_j, _ = model.link_frame("left_foot_link")
    tfs0 = np.asarray(robot.joint_to_world_transforms(jnp.asarray(q_def)))
    task_two = FrameTask(
        robot,
        [pelvis_j, lf_j],
        gain_pos=30.0,
        weight_pos=np.array([5.0, 5.0]),
        pos_key="pos",
        rot_key=None,
    )
    bad_pos = np.stack([tfs0[pelvis_j, :3, 3], np.array([np.nan, 0.0, 0.0])], axis=0)[None]
    frames_bad_tgt = {"pos": jnp.asarray(bad_pos), "root_vel_ref": jnp.zeros((1, 3))}
    for make_ret in (
        lambda s: make_accel_smooth_retargeter(
            s, lambda f: f, lambda _f: jnp.asarray(q_def), steps_per_frame=2
        ),
        lambda s: make_multi_step_retargeter(
            s, lambda f: f, lambda _f: jnp.asarray(q_def), steps_per_frame=2
        ),
    ):
        s_bad = make_accel_smooth_solver(robot, [task_two], regularization=0.1, accel_weight=0.1)
        r_bad = make_ret(s_bad)
        q_b, _inf_b, _it_b, fb_b, _ov_b = r_bad.retarget_clip_with_diagnostics(
            frames_bad_tgt, 1.0 / 30.0
        )
        assert np.all(np.isfinite(np.asarray(q_b)))
        assert int(fb_b) == 1
