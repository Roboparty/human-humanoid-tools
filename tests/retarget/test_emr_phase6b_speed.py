# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""Phase 6B acceptance-gate tests: shared-FK QP, fast_qp, packed tape, fast teleop, emr_eval."""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pytest

from hhtools.retarget.frax_backend import frax_available
from hhtools.retarget.frax_backend.config import FraxConfig
from hhtools.retarget.teleop.filters import (
    JumpGateConfig,
    OneEuroConfig,
    OneEuroFilter,
    PoseStreamConditioner,
    SE3FilterConfig,
    normalize_quat_xyzw,
    quat_geodesic_angle,
    quat_inv_xyzw,
    quat_mul_xyzw,
    quat_rotate_vec_xyzw,
    quat_slerp_xyzw,
    quat_to_rotmat_xyzw,
)
from hhtools.retarget.teleop.locomotion import TeleopLocomotionConfig, TeleopLocomotionSolver


def test_phase6b_config_profile_defaults_and_strict_bool_validation() -> None:
    """Legacy profile keeps fast_qp/packed_tape off; EMR profile enables both with strict bools."""
    legacy = FraxConfig()
    assert legacy.fast_qp is False
    assert legacy.packed_tape is False

    emr = FraxConfig.from_profile("emr")
    assert emr.fast_qp is True
    assert emr.packed_tape is True
    assert emr.with_overrides(fast_qp=False).fast_qp is False
    assert emr.with_overrides(packed_tape=False).packed_tape is False

    with pytest.raises(ValueError, match="fast_qp"):
        FraxConfig(fast_qp=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="packed_tape"):
        FraxConfig(packed_tape="true")  # type: ignore[arg-type]

    teleop_default = TeleopLocomotionConfig()
    assert teleop_default.fast_qp is True
    with pytest.raises(ValueError, match="fast_qp"):
        TeleopLocomotionConfig(fast_qp=1)  # type: ignore[arg-type]


@pytest.mark.skipif(not frax_available(), reason="retarget-frax extra not installed")
def test_shared_fk_qp_assembly_exact_parity_against_diffiksolver(tmp_path: Path) -> None:
    """AccelSmoothSolver.evaluate_qp (shared FK) matches DiffIKSolver._qp to < 1e-12."""
    from hhtools.retarget.frax_backend._jax_env import configure_jax

    configure_jax()
    import jax.numpy as jnp
    from frax.ik import DiffIKSolver, FrameTask, JointLimits

    from hhtools.retarget.frax_backend.collision import collision_spec_for_robot
    from hhtools.retarget.frax_backend.constraints import (
        CapsuleSelfCollision,
        LinkPairSelfCollision,
        LinkPointFloorConstraint,
        PointFloorConstraint,
    )
    from hhtools.retarget.frax_backend.model import build_frax_robot_model
    from hhtools.retarget.frax_backend.pipeline import (
        _RootAngularSpeedLimit,
        _SmoothJointFilterTask,
        _WeightedFrameTask,
    )
    from hhtools.retarget.frax_backend.solvers import (
        make_accel_smooth_solver,
        make_capped_gain_constraint,
    )
    from hhtools.retarget.frax_backend.stance import make_no_slip_task
    from tests.retarget.frax_toy_robot import write_toy_robot

    toy = write_toy_robot(tmp_path)
    coll = collision_spec_for_robot(toy)
    model = build_frax_robot_model(toy, collision=coll)
    robot = model.robot
    dt = 1.0 / 30.0
    gain = 30.0

    # Build a full stack covering FrameTask, _WeightedFrameTask, _SmoothJointFilterTask,
    # NoSlipTask, _RootAngularSpeedLimit, PointFloor, LinkPointFloor, CapsuleSC, and LinkPairSC.
    j_pelvis = model.link_frame("pelvis")[0]
    j_lfoot = model.link_frame("left_foot_link")[0]
    j_rfoot = model.link_frame("right_foot_link")[0]
    j_lhand = model.link_frame("left_hand_link")[0]
    j_rhand = model.link_frame("right_hand_link")[0]
    tracked = np.asarray([j_pelvis, j_lfoot, j_rfoot, j_lhand, j_rhand], dtype=np.int32)
    offsets = np.broadcast_to(np.eye(4, dtype=np.float64), (len(tracked), 4, 4)).copy()
    offsets[:, 2, 3] = 0.02

    lo = np.asarray(robot.actuated_joint_lower_limits, dtype=np.float64)
    hi = np.asarray(robot.actuated_joint_upper_limits, dtype=np.float64)
    tasks = [
        _WeightedFrameTask(
            robot,
            tracked,
            gain=gain,
            offsets=offsets,
            pos_key="pos",
            rot_key=None,
            w_key="w_pos",
        ),
        _WeightedFrameTask(
            robot,
            tracked,
            gain=gain,
            offsets=offsets,
            pos_key=None,
            rot_key="rmat",
            w_key="w_rot",
        ),
        FrameTask(
            robot,
            tracked[:2],
            gain_pos=gain,
            gain_rot=gain,
            weight_pos=1.5,
            weight_rot=1.0,
            pos_key="pos_sub",
            rot_key="rmat_sub",
            offsets=offsets[:2],
        ),
        _SmoothJointFilterTask(robot, lo, hi, np.ones(len(lo), dtype=np.float64), 0.2, gain),
        make_no_slip_task(
            robot,
            [
                (np.asarray([j_lfoot, j_lfoot]), np.array([[0.0, 0.0, -0.02], [0.05, 0.0, -0.02]])),
                (np.asarray([j_rfoot, j_rfoot]), np.array([[0.0, 0.0, -0.02], [0.05, 0.0, -0.02]])),
            ],
            weight=1.2,
            plant_weight=0.8,
            gain_plant=0.8 * gain,
            floor_z=0.0,
        ),
    ]
    constraints = [
        JointLimits(robot, q_min=lo, q_max=hi, gain=gain),
        _RootAngularSpeedLimit(robot, gain, steps_per_frame=2),
        make_capped_gain_constraint(
            PointFloorConstraint(
                robot,
                joint_idx=[j_lfoot, j_rfoot],
                points=np.array([[0.0, 0.0, -0.02], [0.0, 0.0, -0.02]]),
                gain=gain,
            ),
            dt=dt,
            max_gain_dt=0.8,
        ),
        make_capped_gain_constraint(
            LinkPointFloorConstraint(
                robot,
                joint_idx=[j_lhand, j_rhand],
                points=[
                    np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -0.03]]),
                    np.array([[0.0, 0.0, 0.0], [0.0, 0.0, -0.03]]),
                ],
                rows_per_link=2,
                gain=gain,
            ),
            dt=dt,
            max_gain_dt=0.8,
        ),
        make_capped_gain_constraint(
            CapsuleSelfCollision(
                robot,
                joint_idx=[j_lhand, j_rhand, j_lfoot, j_rfoot],
                p0=np.zeros((4, 3)),
                p1=np.array([[0.0, 0.0, -0.1]] * 4),
                radius=[0.04, 0.04, 0.04, 0.04],
                pairs=[(0, 1), (0, 2), (1, 3), (2, 3)],
                max_rows=3,
                gain=gain,
                margin=0.005,
            ),
            dt=dt,
            max_gain_dt=0.8,
        ),
    ]
    if model.has_self_collision:
        constraints.append(
            make_capped_gain_constraint(
                LinkPairSelfCollision(robot, max_rows=8, gain=gain, margin=0.005),
                dt=dt,
                max_gain_dt=0.8,
            )
        )

    ref_solver = DiffIKSolver(
        robot, tasks, constraints=constraints, regularization=0.1, damping=0.02
    )
    fast_solver = make_accel_smooth_solver(
        robot, tasks, constraints=constraints, regularization=0.1, damping=0.02, fast_qp=True
    )

    rng = np.random.default_rng(42)
    for _ in range(5):
        q_np = np.asarray(robot.default_configuration, dtype=np.float64).copy()
        q_np[:3] = rng.uniform(-0.3, 0.3, size=3)
        q_np[2] += 0.9
        q_np[7:] = np.clip(rng.uniform(-0.5, 0.5, size=len(q_np) - 7), lo + 0.05, hi - 0.05)
        q = jnp.asarray(q_np)
        pos_all = jnp.asarray(rng.uniform(-0.5, 0.5, size=(len(tracked), 3)))
        rmat_all = jnp.broadcast_to(jnp.eye(3, dtype=jnp.float64), (len(tracked), 3, 3))
        ref = {
            "pos": pos_all,
            "rmat": rmat_all,
            "pos_sub": pos_all[:2],
            "rmat_sub": rmat_all[:2],
            "w_pos": jnp.asarray([3.0, 2.5, 2.5, 2.0, 2.0], dtype=jnp.float64),
            "w_rot": jnp.asarray([2.0, 1.5, 1.5, 1.0, 1.0], dtype=jnp.float64),
            "root_cap": jnp.asarray(5.0, dtype=jnp.float64),
            "contact_w": jnp.asarray([0.8, 0.2], dtype=jnp.float64),
            "plant_w": jnp.asarray([0.5, 0.0], dtype=jnp.float64),
        }
        P_ref, c_ref, G_ref, h_ref, A_ref, b_ref, cost_ref = ref_solver._qp(q, ref)
        P_new, c_new, G_new, h_new, A_new, b_new, cost_new = fast_solver.evaluate_qp(q, ref)
        assert A_ref is None and A_new is None and b_ref is None and b_new is None
        assert float(jnp.max(jnp.abs(P_ref - P_new))) < 1e-12
        assert float(jnp.max(jnp.abs(c_ref - c_new))) < 1e-12
        assert float(jnp.max(jnp.abs(G_ref - G_new))) < 1e-12
        assert float(jnp.max(jnp.abs(h_ref - h_new))) < 1e-12
        assert abs(float(cost_ref) - float(cost_new)) < 1e-12


@pytest.mark.skipif(not frax_available(), reason="retarget-frax extra not installed")
def test_fast_qp_forward_parity_cross_mode_warmstart_and_ruiz_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify fast_qp parity, cross-mode warm-start reuse, and forced ruiz=True recovery."""
    from hhtools.retarget.frax_backend._jax_env import configure_jax

    configure_jax()
    import elastiqp.jax
    import jax.numpy as jnp
    from frax.ik import FrameTask, JointLimits

    from hhtools.retarget.frax_backend.model import build_frax_robot_model
    from hhtools.retarget.frax_backend.solvers import make_accel_smooth_solver
    from tests.retarget.frax_toy_robot import write_toy_robot

    toy = write_toy_robot(tmp_path)
    model = build_frax_robot_model(toy)
    robot = model.robot
    j_pelvis = model.link_frame("pelvis")[0]
    j_lhand = model.link_frame("left_hand_link")[0]
    tasks = [
        FrameTask(
            robot,
            [j_pelvis, j_lhand],
            gain_pos=30.0,
            gain_rot=30.0,
            pos_key="pos",
            rot_key="rmat",
        )
    ]
    lo = np.asarray(robot.actuated_joint_lower_limits, dtype=np.float64)
    hi = np.asarray(robot.actuated_joint_upper_limits, dtype=np.float64)
    constraints = [JointLimits(robot, q_min=lo, q_max=hi, gain=30.0)]

    solver_std = make_accel_smooth_solver(
        robot, tasks, constraints=constraints, regularization=0.1, fast_qp=False
    )
    solver_fast = make_accel_smooth_solver(
        robot, tasks, constraints=constraints, regularization=0.1, fast_qp=True
    )

    q = jnp.asarray(robot.default_configuration, dtype=jnp.float64)
    ref = {
        "pos": jnp.asarray([[0.05, 0.0, 0.95], [0.25, 0.25, 1.1]], dtype=jnp.float64),
        "rmat": jnp.broadcast_to(jnp.eye(3, dtype=jnp.float64), (2, 3, 3)),
    }
    ws0 = solver_std.init(q).qp_warm_start

    # 1. Exact forward parity on standard solve.
    v_std, ws_std, info_std = solver_std.solve(q, ref, ws0)
    v_fast, ws_fast, info_fast = solver_fast.solve(q, ref, ws0)
    assert bool(info_std.qp_converged) and bool(info_fast.qp_converged)
    assert int(info_fast.qp_ruiz_fallback) == 0
    assert float(jnp.max(jnp.abs(v_std - v_fast))) < 1e-10

    # 2. Cross-mode warm-start test: dual from ruiz=True converges quickly under ruiz=False.
    v_cross, _ws_cross, info_cross = solver_fast.solve(q, ref, ws_std)
    assert bool(info_cross.qp_converged)
    assert int(info_cross.qp_ruiz_fallback) == 0
    assert int(info_cross.qp_iters) <= 2
    assert float(jnp.max(jnp.abs(v_cross - v_std))) < 1e-10

    # 3. Forced primary non-convergence triggers bounded ruiz=True fallback and recovers exact v.
    real_solve = elastiqp.jax.solve

    def _fail_unequilibrated(*args, **kwargs):
        if kwargs.get("ruiz", True) is False:
            res = real_solve(*args, **kwargs)
            return elastiqp.jax.Result(
                x=jnp.full_like(res.x, jnp.nan),
                t=res.t,
                y=res.y,
                z_t=res.z_t,
                z=res.z,
                converged=jnp.asarray(0, dtype=jnp.int32),
                iters=res.iters,
            )
        return real_solve(*args, **kwargs)

    monkeypatch.setattr(elastiqp.jax, "solve", _fail_unequilibrated)
    v_fb, _ws_fb, info_fb = solver_fast.solve(q, ref, ws0)
    assert int(info_fb.qp_ruiz_fallback) == 1
    assert bool(info_fb.qp_converged)
    assert int(info_fb.nonfinite_fallback) == 0
    assert float(jnp.max(jnp.abs(v_fb - v_std))) < 1e-10


@pytest.mark.skipif(not frax_available(), reason="retarget-frax extra not installed")
def test_packed_tape_parity_compile_once_single_frame_and_nan_rollback(tmp_path: Path) -> None:
    """Packed tape matches non-tape across varied lengths, compiles once, and isolates NaN."""
    from hhtools.retarget.frax_backend._jax_env import configure_jax

    configure_jax()
    from hhtools.core.motion import Hierarchy, Motion
    from hhtools.retarget.frax_backend import FraxPipeline
    from hhtools.retarget.frax_backend.pipeline import _solver_for
    from hhtools.retarget.ik_pipeline import PipelineConfig
    from hhtools.retarget.newton_basic.config import ScalerConfig
    from tests.retarget.frax_toy_robot import write_toy_robot

    toy = write_toy_robot(tmp_path)
    pipe_cfg = PipelineConfig(num_initialization_frames=0, num_stabilization_frames=0)
    cfg_tape = FraxConfig.from_profile("emr").with_overrides(frame_bucket=16)
    cfg_ref = cfg_tape.with_overrides(packed_tape=False)

    bones = (
        "hips",
        "chest",
        "head",
        "left_shoulder",
        "left_elbow",
        "left_wrist",
        "right_shoulder",
        "right_elbow",
        "right_wrist",
        "left_hip",
        "left_knee",
        "left_ankle",
        "right_hip",
        "right_knee",
        "right_ankle",
    )
    scaler_cfg = ScalerConfig(joint_scales={b: 1.0 for b in bones})
    pipe_tape = FraxPipeline(
        toy, scaler_config=scaler_cfg, pipeline_config=pipe_cfg, frax_config=cfg_tape
    )
    pipe_ref = FraxPipeline(
        toy, scaler_config=scaler_cfg, pipeline_config=pipe_cfg, frax_config=cfg_ref
    )
    parents = (-1, 0, 1, 1, 3, 4, 1, 6, 7, 0, 9, 10, 0, 12, 13)
    base_pos = np.array(
        [
            [0.0, 0.0, 0.90],
            [0.0, 0.0, 1.15],
            [0.0, 0.0, 1.55],
            [0.0, 0.20, 1.35],
            [0.0, 0.20, 1.10],
            [0.0, 0.20, 0.88],
            [0.0, -0.20, 1.35],
            [0.0, -0.20, 1.10],
            [0.0, -0.20, 0.88],
            [0.0, 0.10, 0.80],
            [0.0, 0.10, 0.45],
            [0.0, 0.10, 0.08],
            [0.0, -0.10, 0.80],
            [0.0, -0.10, 0.45],
            [0.0, -0.10, 0.08],
        ],
        dtype=np.float32,
    )
    hier = Hierarchy(
        bone_names=list(bones),
        parent_indices=np.asarray(parents, dtype=np.int32),
        parent_names=[None if p < 0 else bones[p] for p in parents],
    )

    def _make_motion(num_frames: int, name: str, phase: float = 0.0) -> Motion:
        t = np.linspace(0.0, 1.0, max(num_frames, 1), dtype=np.float32) + phase
        pos = np.broadcast_to(base_pos[None], (num_frames, len(bones), 3)).copy()
        pos[:, :, 0] += 0.15 * np.sin(2.0 * np.pi * t)[:, None]
        pos[:, 5, 2] += 0.10 * np.cos(2.0 * np.pi * t)
        pos[:, 8, 2] -= 0.08 * np.sin(2.0 * np.pi * t)
        quats = np.zeros((num_frames, len(bones), 4), dtype=np.float32)
        quats[:, :, 3] = 1.0
        return Motion(name=name, hierarchy=hier, positions=pos, quaternions=quats, framerate=30.0)

    # Single-clip parity (including 1-frame clip and multi-block clip).
    m_1 = _make_motion(num_frames=1, name="clip_1", phase=0.1)
    m_23 = _make_motion(num_frames=23, name="clip_23", phase=0.0)
    m_41 = _make_motion(num_frames=41, name="clip_41", phase=0.3)

    r_tape_23 = pipe_tape.run(m_23)
    r_ref_23 = pipe_ref.run(m_23)
    assert np.max(np.abs(r_tape_23.joint_q - r_ref_23.joint_q)) < 1e-6
    assert r_tape_23.meta["frax"]["packed_tape"] is True
    assert r_tape_23.meta["frax"]["fast_qp"] is True
    assert r_tape_23.meta["frax"]["qp_ruiz_fallback_rate"] == 0.0

    # Zero recompilations for ANY subsequent clip length or batch size!
    r_tape_1 = pipe_tape.run(m_1)
    r_ref_1 = pipe_ref.run(m_1)
    assert r_tape_1.meta["frax"]["compile_s"] == 0.0
    assert np.max(np.abs(r_tape_1.joint_q - r_ref_1.joint_q)) < 1e-6

    r_tape_41 = pipe_tape.run(m_41)
    assert r_tape_41.meta["frax"]["compile_s"] == 0.0

    # Multi-clip varied-length batch parity & zero recompiles.
    batch_motions = [
        _make_motion(num_frames=1, name="b1", phase=0.2),
        _make_motion(num_frames=9, name="b9", phase=0.4),
        _make_motion(num_frames=25, name="b25", phase=0.6),
        _make_motion(num_frames=37, name="b37", phase=0.8),
    ]
    outs_tape = pipe_tape.run_batch(batch_motions)
    outs_ref = pipe_ref.run_batch(batch_motions)
    assert len(outs_tape) == len(batch_motions)
    for out_t, out_r in zip(outs_tape, outs_ref, strict=True):
        assert out_t.meta["frax"]["compile_s"] == 0.0
        assert out_t.joint_q.shape == out_r.joint_q.shape
        assert np.max(np.abs(out_t.joint_q - out_r.joint_q)) < 1e-6

    solver_tape = _solver_for(pipe_tape, pipe_tape.ik_mapping.entries, m_23.framerate)
    assert solver_tape.tape_compile_count == 1

    # NaN frame rollback inside a SINGLE-LANE (max_workers=1) 2-clip packed tape: rolls back
    # frame 3 of clip A, recovers on frame 4, and never poisons clip B immediately following it
    # on the very same scan lane.
    prep_a = pipe_tape._prepare_solver_targets(m_23)
    job_a = pipe_tape._clip_job(m_23, prep_a, "bvh")
    frames_nan = {k: v[:10].copy() for k, v in job_a.frames.items()}
    frames_nan["pos"][3] = np.nan
    frames_clean = {k: v[:8].copy() for k, v in job_a.frames.items()}
    qs_clean_solo, _, _, _ = solver_tape.run_packed_tape([frames_clean], 16, max_workers=1)
    qs_pair, diags_pair, _, _ = solver_tape.run_packed_tape(
        [frames_nan, frames_clean], 16, max_workers=1
    )
    assert np.all(np.isfinite(qs_pair[0]))
    assert np.allclose(qs_pair[0][3], qs_pair[0][2], atol=1e-12)
    assert int(diags_pair[0]["solver_fallback_frames"]) >= 1
    assert np.max(np.abs(qs_pair[1] - qs_clean_solo[0])) < 1e-12

    # P2-2: fast_qp=True with packed_tape=False disables fast_qp under device_vmap cleanly.
    solver_ref = _solver_for(pipe_ref, pipe_ref.ik_mapping.entries, m_23.framerate)
    assert getattr(solver_ref.retargeter.solver, "fast_qp", False) is False


def test_teleop_scalar_filters_exact_math_and_speed() -> None:
    """Pure-Python scalar filter fast paths preserve exact SO(3)/One-Euro behavior and speed."""
    q_a, ok_a = normalize_quat_xyzw([0.1, -0.2, 0.3, 0.9])
    q_b, ok_b = normalize_quat_xyzw([0.2, 0.1, -0.1, 0.95])
    assert ok_a and ok_b
    assert abs(np.linalg.norm(q_a) - 1.0) < 1e-14
    assert quat_geodesic_angle(q_a, -q_a) < 1e-12
    assert np.allclose(quat_mul_xyzw(q_a, quat_inv_xyzw(q_a)), [0.0, 0.0, 0.0, 1.0], atol=1e-13)
    v = np.array([0.4, -0.7, 1.2])
    assert np.allclose(quat_rotate_vec_xyzw(q_a, v), quat_to_rotmat_xyzw(q_a) @ v, atol=1e-13)
    q_mid = quat_slerp_xyzw(q_a, q_b, 0.5)
    assert abs(quat_geodesic_angle(q_a, q_mid) - 0.5 * quat_geodesic_angle(q_a, q_b)) < 1e-12

    # Reference pure-NumPy One-Euro check on 3D sequence.
    cfg_1e = OneEuroConfig(min_cutoff=2.0, beta=0.05, d_cutoff=1.0)
    f3 = OneEuroFilter(cfg_1e)
    f4 = OneEuroFilter(cfg_1e)  # 4D uses generic ndarray path
    dt = 1.0 / 60.0
    rng = np.random.default_rng(7)
    for _ in range(40):
        vec4 = rng.normal(size=4)
        out3 = f3.update(vec4[:3], dt)
        out4 = f4.update(vec4, dt)
        assert np.max(np.abs(out3 - out4[:3])) < 1e-13

    # PoseStreamConditioner lifecycle: spike gating, slew reacquire, dropout, and speed gate.
    cond = PoseStreamConditioner(
        filter_config=SE3FilterConfig(),
        gate_config=JumpGateConfig(reacquire_frames=2),
        per_tracker_rot_min_cutoff={"left_ankle": 4.0},
    )
    trackers = [f"t{i}" for i in range(11)] + ["left_ankle"]
    times_ms: list[float] = []
    for k in range(120):
        obs = {
            name: (
                np.array([0.01 * k, 0.1 * i, 1.0], dtype=np.float64),
                np.array([0.0, 0.0, math.sin(0.01 * k), math.cos(0.01 * k)], dtype=np.float64),
            )
            for i, name in enumerate(trackers)
        }
        t0 = time.perf_counter()
        st = cond.update(obs, dt, expected_trackers=trackers)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        assert len(st) == len(trackers)
        assert all(not s.gated for s in st.values())
    assert float(np.median(times_ms[10:])) < 0.25

    # Verify single-frame spike is gated and 2-frame relocation enters slew re-acquisition.
    obs_spike = {
        "t0": (np.array([5.0, 0.0, 1.0]), np.array([0.0, 0.0, 0.0, 1.0])),
    }
    st_sp = cond.update(obs_spike, dt, expected_trackers=["t0"])
    assert st_sp["t0"].gated is True
    st_reloc = cond.update(obs_spike, dt, expected_trackers=["t0"])
    assert st_reloc["t0"].reacquiring is True


@pytest.mark.skipif(not frax_available(), reason="retarget-frax extra not installed")
def test_teleop_locomotion_fast_qp_parity_zero_recompile_and_latchup(tmp_path: Path) -> None:
    """Teleop shared-FK + fast_qp matches ruiz=True, never recompiles, and recovers poisoned ws."""
    from hhtools.retarget.frax_backend._jax_env import configure_jax

    configure_jax()
    import jax.numpy as jnp

    from hhtools.retarget.teleop.filters import ConditionedTrackerState
    from tests.retarget.frax_toy_robot import write_toy_robot

    toy = write_toy_robot(tmp_path)
    cfg_fast = TeleopLocomotionConfig(
        mode="four_point", fast_qp=True, align_rotations_to_rest=False
    )
    cfg_std = TeleopLocomotionConfig(
        mode="four_point", fast_qp=False, align_rotations_to_rest=False
    )

    s_fast = TeleopLocomotionSolver(toy, cfg_fast)
    s_std = TeleopLocomotionSolver(toy, cfg_std)
    s_fast.warmup("four_point")
    s_std.warmup("four_point")
    assert s_fast.compile_count == 1

    geom = s_fast.geometry
    dts = [1.0 / 30.0, 1.0 / 60.0, 1.0 / 90.0, 1.0 / 120.0, 1.0 / 45.0]
    for k in range(20):
        obs = {
            slot: ConditionedTrackerState(
                name=slot,
                pos=geom.slot_rest_pos[slot]
                + np.array([0.02 * math.sin(0.2 * k), 0.01 * math.cos(0.2 * k), 0.0]),
                quat_xyzw=geom.slot_rest_rot_xyzw[slot].copy(),
                weight_scale=1.0,
                observed=True,
            )
            for slot in ("pelvis", "head", "left_wrist", "right_wrist")
            if slot in geom.slot_rest_pos
        }
        dt = dts[k % len(dts)]
        out_f = s_fast.step(obs, dt, allow_lazy_compile=False)
        out_s = s_std.step(obs, dt, allow_lazy_compile=False)
        assert out_f.qp_converged and out_s.qp_converged
        assert np.max(np.abs(out_f.frax_q - out_s.frax_q)) < 1e-8

    # Zero recompilations across 30-120 Hz variable dt.
    assert s_fast.compile_count == 1

    # Poisoned warm start recovers cleanly without latch-up.
    q_c, v_c, ws_c = s_fast._state
    poisoned_ws = (ws_c[0], ws_c[1], jnp.full_like(ws_c[2], 1e8))
    s_fast._state = (q_c, v_c, poisoned_ws)
    out_rec = s_fast.step(obs, 1.0 / 60.0, allow_lazy_compile=False)
    assert out_rec.qp_converged
    assert not out_rec.nonfinite_fallback
    assert np.all(np.isfinite(out_rec.frax_q))


def test_emr_eval_broadphase_and_vectorized_floor_exact_parity(tmp_path: Path) -> None:
    """Accelerated emr_eval matches brute-force GJK + per-frame floor math to < 1e-12."""
    mujoco = pytest.importorskip("mujoco")
    from hhtools.analysis.emr_eval import (
        _independent_body_pairs,
        _pair_min_geom_distance,
        _prim_lowest_world_point,
        _quat_xyzw_to_rotmat,
        _set_mj_pose,
        evaluate_retargeted_motion,
    )
    from hhtools.retarget.retarget_result import RetargetedMotion
    from hhtools.robot.loader import ensure_mujoco_model
    from tests.retarget.frax_toy_robot import write_toy_robot

    toy = write_toy_robot(tmp_path)
    mj_model = ensure_mujoco_model(toy)
    mj_data = mujoco.MjData(mj_model)
    has_free = mj_model.njnt > 0 and int(mj_model.jnt_type[0]) == int(mujoco.mjtJoint.mjJNT_FREE)

    dof_names = tuple(toy.dof_names())
    n_dof = len(dof_names)
    rng = np.random.default_rng(123)
    n_frames = 30
    q_traj = np.zeros((n_frames, 7 + n_dof), dtype=np.float32)
    q_traj[:, 2] = np.linspace(0.65, 0.95, n_frames)  # includes floor contact + lift
    q_traj[:, 6] = 1.0
    # Sweep joints strongly to create both clear frames and self-collision overlap frames.
    q_traj[:, 7:] = rng.uniform(-1.1, 1.1, size=(n_frames, n_dof)).astype(np.float32)

    ret = RetargetedMotion(
        name="parity_clip",
        joint_q=q_traj,
        sample_rate=30.0,
        dof_names=dof_names,
        root_coord_count=7,
        meta={},
    )
    proxy_caps = {
        "left_hand": [(np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, -0.1]), 0.04)],
        "right_hand": [(np.array([0.0, 0.0, 0.0]), np.array([0.0, 0.0, -0.1]), 0.04)],
        "pelvis": [(np.array([0.0, 0.0, -0.1]), np.array([0.0, 0.0, 0.1]), 0.08)],
    }

    ev = evaluate_retargeted_motion(toy, ret, proxy_capsules=proxy_caps)

    # Independent brute-force self-collision reference (no broadphase culling).
    dof_adrs = np.array(
        [
            int(mj_model.jnt_qposadr[mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, n)])
            for n in dof_names
        ],
        dtype=np.int64,
    )
    body_geoms: dict[int, list[int]] = {}
    for gid in range(int(mj_model.ngeom)):
        if int(mj_model.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_PLANE):
            continue
        bid = int(mj_model.geom_bodyid[gid])
        if has_free and bid == 0:
            continue
        body_geoms.setdefault(bid, []).append(gid)
    raw_pairs, rot_2hop = _independent_body_pairs(mj_model, body_geoms)
    _set_mj_pose(
        mj_model,
        mj_data,
        has_free=has_free,
        root7=np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
        dof_row=np.zeros(n_dof),
        dof_qpos_adrs=dof_adrs,
    )
    raw_d0 = np.array(
        [
            _pair_min_geom_distance(mj_model, mj_data, body_geoms[a], body_geoms[b])
            for a, b in raw_pairs
        ]
    )
    keep = np.array(
        [not (p in rot_2hop and d0 < -0.005) for p, d0 in zip(raw_pairs, raw_d0, strict=True)]
    )
    sc_pairs = [p for p, k in zip(raw_pairs, keep, strict=True) if k]
    baseline = np.minimum(raw_d0[keep], 0.0)
    assert ev.eval_self_pair_count == len(sc_pairs)

    bf_excess = np.zeros(n_frames, dtype=np.float64)
    q64 = q_traj.astype(np.float64)
    for f in range(n_frames):
        _set_mj_pose(
            mj_model,
            mj_data,
            has_free=has_free,
            root7=q64[f, :7],
            dof_row=q64[f, 7:],
            dof_qpos_adrs=dof_adrs,
        )
        worst = 0.0
        for p_idx, (a, b) in enumerate(sc_pairs):
            d = _pair_min_geom_distance(mj_model, mj_data, body_geoms[a], body_geoms[b])
            worst = max(worst, float(baseline[p_idx] - d))
        bf_excess[f] = worst

    assert abs(ev.self_pen_rate_1mm - float(np.mean(bf_excess > 1e-3))) < 1e-12
    assert abs(ev.self_pen_rate_10mm - float(np.mean(bf_excess > 1e-2))) < 1e-12
    assert abs(ev.self_pen_max_mm - float(np.max(bf_excess) * 1e3)) < 1e-12

    # Direct vectorized vs scalar primitive floor-envelope parity across all 4 curved types.
    from hhtools.analysis.emr_eval import _prim_lowest_world_points_batch

    rots = _quat_xyzw_to_rotmat(rng.normal(size=(15, 4)))
    poss = rng.normal(size=(15, 3))
    c_b = np.array([0.03, -0.02, 0.05])
    r_b = _quat_xyzw_to_rotmat(np.array([0.2, -0.3, 0.4, 0.8]))
    for tag, sz in (
        ("sphere", np.array([0.08, 0.0, 0.0])),
        ("capsule", np.array([0.05, 0.14, 0.0])),
        ("cylinder", np.array([0.06, 0.12, 0.0])),
        ("ellipsoid", np.array([0.05, 0.09, 0.13])),
    ):
        zb, pb = _prim_lowest_world_points_batch(tag, c_b, r_b, sz, rots, poss)
        for i in range(len(rots)):
            zs, ps = _prim_lowest_world_point(tag, c_b, r_b, sz, rots[i], poss[i])
            assert abs(float(zb[i]) - zs) < 1e-13
            assert np.max(np.abs(pb[i] - ps)) < 1e-13


def test_emr_eval_cache_invalidates_on_body_kinematics_change(tmp_path: Path) -> None:
    """Opus P1-2: mutating body kinematics at the same URDF path must invalidate emr_eval cache."""
    pytest.importorskip("mujoco")
    from hhtools.analysis.emr_eval import _EVAL_MODEL_CACHE, evaluate_retargeted_motion
    from hhtools.retarget.retarget_result import RetargetedMotion
    from hhtools.robot.loader import ensure_mujoco_model
    from tests.retarget.frax_toy_robot import write_toy_robot

    toy = write_toy_robot(tmp_path)
    mj_model = ensure_mujoco_model(toy)
    dof_names = tuple(toy.dof_names())
    q_traj = np.zeros((5, 7 + len(dof_names)), dtype=np.float32)
    q_traj[:, 2] = 0.9
    q_traj[:, 6] = 1.0
    ret = RetargetedMotion(
        name="cache_inv_clip",
        joint_q=q_traj,
        sample_rate=30.0,
        dof_names=dof_names,
        root_coord_count=7,
        meta={},
    )

    _EVAL_MODEL_CACHE.clear()
    _ = evaluate_retargeted_motion(toy, ret)
    assert len(_EVAL_MODEL_CACHE) == 1

    # Shift a non-root body's kinematic offset in place (same URDF path, same geom_pos/size).
    saved_pos = mj_model.body_pos.copy()
    try:
        target_bid = min(2, int(mj_model.nbody) - 1)
        mj_model.body_pos[target_bid, 1] -= 0.08
        ev_mut = evaluate_retargeted_motion(toy, ret)
        assert len(_EVAL_MODEL_CACHE) == 2

        _EVAL_MODEL_CACHE.clear()
        ev_fresh = evaluate_retargeted_motion(toy, ret)
        assert abs(ev_mut.self_pen_rate_10mm - ev_fresh.self_pen_rate_10mm) < 1e-12
        assert abs(ev_mut.self_pen_max_mm - ev_fresh.self_pen_max_mm) < 1e-12
        assert abs(ev_mut.floor_pen_max_mm - ev_fresh.floor_pen_max_mm) < 1e-12
    finally:
        mj_model.body_pos[:] = saved_pos
        _EVAL_MODEL_CACHE.clear()


@pytest.mark.skipif(not frax_available(), reason="retarget-frax extra not installed")
def test_step_overflow_count_no_double_counting_and_teleop_ruiz_telemetry(
    tmp_path: Path,
) -> None:
    """Opus P2-3 & P2-5: single overflowing pose counts once; engine surfaces qp_ruiz_fallback."""
    from hhtools.retarget.frax_backend._jax_env import configure_jax

    configure_jax()
    import jax.numpy as jnp
    from frax.ik import FrameTask

    from hhtools.retarget.frax_backend.constraints import PointFloorConstraint
    from hhtools.retarget.frax_backend.model import build_frax_robot_model
    from hhtools.retarget.frax_backend.solvers import (
        make_accel_smooth_retargeter,
        make_accel_smooth_solver,
    )
    from hhtools.retarget.teleop import TeleopConfig, TeleopEngine, TeleopFrame
    from tests.retarget.frax_toy_robot import write_toy_robot

    toy = write_toy_robot(tmp_path)
    model = build_frax_robot_model(toy)
    robot = model.robot
    j_pelvis = model.link_frame("pelvis")[0]

    # PointFloorConstraint with 3 points at z_local=0 and max_rows=1 -> any pose with
    # pelvis z < 0 overflows by exactly (3 - 1) = 2 rows; z > 0 overflows by 0 rows.
    pfloor = PointFloorConstraint(
        robot,
        joint_idx=[j_pelvis, j_pelvis, j_pelvis],
        points=np.array([[0.0, 0.0, 0.0], [0.05, 0.0, 0.0], [-0.05, 0.0, 0.0]]),
        max_rows=1,
        gain=30.0,
        margin=0.0,
    )
    task = FrameTask(robot, [j_pelvis], gain_pos=30.0, gain_rot=30.0, pos_key="pos", rot_key="rmat")
    solver = make_accel_smooth_solver(
        robot, [task], constraints=[pfloor], regularization=0.1, fast_qp=False
    )
    q0_def = np.asarray(robot.default_configuration, dtype=np.float64)
    ret = make_accel_smooth_retargeter(
        solver,
        lambda f: f,
        lambda f: jnp.asarray(q0_def).at[:3].set(f["pos"][0]),
        steps_per_frame=1,
        converge_max_iters=20,
    )
    # Place frame 0 above floor (0 overflow), frame 1 underground (-0.2 m, triggers 2 overflow),
    # frame 2 high above floor (0 overflow). With no double-counting, total overflow must equal
    # exact sum_t overflow_count(q[t]).
    frames = {
        "pos": jnp.asarray(
            [[[0.0, 0.0, 1.0]], [[0.0, 0.0, -0.5]], [[0.0, 0.0, 1.0]]], dtype=jnp.float64
        ),
        "rmat": jnp.broadcast_to(jnp.eye(3, dtype=jnp.float64), (3, 1, 3, 3)),
    }
    q_all, infos, _it, _fb, init_ov = ret.retarget_clip_with_diagnostics(frames, 1.0 / 30.0)
    reported_total = int(init_ov) + int(np.sum(np.asarray(infos.overflow_count)))
    exact_post = sum(
        int(pfloor.overflow_count(robot.joint_to_world_transforms(q_all[t])))
        for t in range(q_all.shape[0])
    )
    assert reported_total == exact_post

    # P2-5: TeleopEngine exposes qp_ruiz_fallback in TeleopStepResult, wire dict, LatencySummary.
    eng = TeleopEngine(
        toy, TeleopConfig(locomotion=TeleopLocomotionConfig(mode="four_point", fast_qp=True))
    )
    eng.warmup(modes=("four_point",))
    geom = eng.locomotion.geometry
    frame = TeleopFrame(
        poses={
            slot: (geom.slot_rest_pos[slot].copy(), geom.slot_rest_rot_xyzw[slot].copy())
            for slot in ("pelvis", "head", "left_wrist", "right_wrist")
            if slot in geom.slot_rest_pos
        },
        dt=1.0 / 60.0,
    )
    res0 = eng.step(frame)
    res1 = eng.step(frame)
    assert isinstance(res1.qp_ruiz_fallback, bool)
    wire = res1.to_wire_dict()
    assert "qp_ruiz_fallback" in wire["diagnostics"]
    summary = eng.latency_summary()
    assert hasattr(summary, "qp_ruiz_fallbacks")
    assert hasattr(summary, "qp_ruiz_fallback_rate")
    assert summary.qp_ruiz_fallbacks >= 0
    assert 0.0 <= summary.qp_ruiz_fallback_rate <= 1.0
    _ = res0
