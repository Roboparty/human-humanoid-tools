# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit and real-robot user-scenario tests for the 3-mode causal teleop locomotion solver."""

from __future__ import annotations

import math
import subprocess
import sys

import numpy as np
import pytest

from hhtools.retarget.frax_backend import missing_frax_dependencies
from hhtools.retarget.teleop.filters import ConditionedTrackerState
from hhtools.retarget.teleop.locomotion import (
    TeleopLocomotionConfig,
    TeleopLocomotionSolver,
    apply_spine_arc_displacement,
    canonicalize_tracker_name,
    project_hand_to_reach_sphere,
)


def _frax_available() -> bool:
    return not missing_frax_dependencies()


def test_locomotion_zero_heavy_top_level_imports() -> None:
    """Importing teleop.locomotion must keep jax/frax/mujoco/torch/trimesh unloaded."""
    code = (
        "import sys, hhtools.retarget.teleop.locomotion; "
        "heavy = [m for m in ('jax','frax','mujoco','torch','coacd','trimesh','elastiqp') "
        "if m in sys.modules]; assert not heavy, heavy"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr


def test_canonicalize_tracker_aliases_and_kinematic_conditioners() -> None:
    assert canonicalize_tracker_name("HMD") == "head"
    assert canonicalize_tracker_name("LeftController") == "left_wrist"
    assert canonicalize_tracker_name("r_hand") == "right_wrist"
    assert canonicalize_tracker_name("Waist") == "pelvis"

    # Reach sphere: inside soft_ratio unchanged; far outside smoothly clamped < max_ratio * R.
    sh = np.array([0.0, 0.2, 1.3])
    p_in, c_in = project_hand_to_reach_sphere(sh + np.array([0.3, 0.0, 0.0]), sh, 0.60)
    assert c_in is False
    assert np.allclose(p_in, sh + np.array([0.3, 0.0, 0.0]))

    p_far, c_far = project_hand_to_reach_sphere(sh + np.array([2.5, 0.0, 0.0]), sh, 0.60)
    assert c_far is True
    assert 0.92 * 0.60 < float(np.linalg.norm(p_far - sh)) <= 0.99 * 0.60 + 1e-12

    # Spine arc: 5-point synthesis on head squat shifts pelvis backward & down smoothly.
    id_q = np.array([0.0, 0.0, 0.0, 1.0])
    _, pel_stand, _ = apply_spine_arc_displacement(
        [0.0, 0.0, 1.60],
        id_q,
        standing_head_z=1.60,
        standing_pelvis_z=0.95,
        spine_length_m=0.65,
    )
    _, pel_squat, _ = apply_spine_arc_displacement(
        [0.0, 0.0, 1.25],
        id_q,
        standing_head_z=1.60,
        standing_pelvis_z=0.95,
        spine_length_m=0.65,
    )
    assert pel_squat[2] < pel_stand[2]
    assert pel_squat[0] < pel_stand[0]  # forward lean shifts pelvis behind head along -X

    # 4-point/full spine over-extension clamping bounds ||head - pelvis|| <= 1.08 * L.
    adj_h, _, _ = apply_spine_arc_displacement(
        [0.0, 0.0, 2.5],
        id_q,
        standing_head_z=1.60,
        standing_pelvis_z=0.95,
        spine_length_m=0.65,
        pelvis_pos=[0.0, 0.0, 0.95],
        pelvis_quat_xyzw=id_q,
    )
    assert float(np.linalg.norm(adj_h - np.array([0.0, 0.0, 0.95]))) <= 1.08 * 0.65 + 1e-6

    # Canonicalization must be strictly idempotent and keep left_ankle vs left_foot distinct!
    from hhtools.retarget.teleop.locomotion import _CANONICAL_SLOTS, _TRACKER_ALIASES

    for raw in (*_TRACKER_ALIASES.keys(), *_CANONICAL_SLOTS):
        once = canonicalize_tracker_name(raw)
        twice = canonicalize_tracker_name(once)
        assert once == twice, f"non-idempotent alias {raw!r} -> {once!r} -> {twice!r}"
    assert canonicalize_tracker_name("left_ankle") == "left_ankle"
    assert canonicalize_tracker_name("left_toe") == "left_foot"
    assert canonicalize_tracker_name("left_foot") == "left_foot"


@pytest.mark.skipif(not _frax_available(), reason="JAX/FRAX not installed")
def test_three_mode_warmup_zero_recompile_variable_dt_and_strict_causality(tmp_path) -> None:
    """All 3 modes AOT-compile once, stay 0-recompile on 30..120 Hz dt, and are strictly causal."""
    from frax_toy_robot import write_toy_robot

    robot = write_toy_robot(tmp_path)
    cfg = TeleopLocomotionConfig(
        mode="four_point",
        nominal_fps=60.0,
        max_joint_accel=60.0,
        max_joint_velocity=8.0,
        scale_to_robot=False,
    )
    solver = TeleopLocomotionSolver(robot, cfg)
    warm = solver.warmup("all", warmup_steps=2)
    assert set(warm["modes"]) == {"full", "five_point", "four_point"}
    compiles_after_warmup = solver.compile_count
    assert compiles_after_warmup == 3

    geom = solver.geometry
    dts = [1.0 / 30.0, 1.0 / 60.0, 1.0 / 90.0, 1.0 / 120.0]

    def _make_obs(step_i: int, mode: str, *, overreach: bool = False) -> dict[str, ConditionedTrackerState]:
        slots = (
            ("head", "pelvis", "left_wrist", "right_wrist")
            if mode == "four_point"
            else (
                ("head", "left_wrist", "right_wrist", "left_ankle", "right_ankle")
                if mode == "five_point"
                else tuple(geom.slot_rest_pos.keys())
            )
        )
        obs: dict[str, ConditionedTrackerState] = {}
        t = step_i * 0.05
        for s in slots:
            if s not in geom.slot_rest_pos:
                continue
            p = geom.slot_rest_pos[s].copy()
            if s == "right_wrist":
                p = p + np.array([1.8 if overreach else 0.12 * math.sin(t), 0.0, 0.08 * math.cos(t)])
            elif s == "left_wrist":
                p = p + np.array([0.08 * math.cos(t), 0.0, 0.06 * math.sin(t)])
            elif s == "head":
                p = p + np.array([0.02 * math.sin(t), 0.0, -0.05 * (1.0 - math.cos(t))])
            obs[s] = ConditionedTrackerState(
                name=s,
                pos=p,
                quat_xyzw=geom.slot_rest_rot_xyzw[s].copy(),
                weight_scale=1.0,
                observed=True,
            )
        return obs

    # 1. Run all 3 modes across variable dt -> ZERO recompilations, finite outputs, limits held.
    j_lo = np.asarray(solver.frax_model.robot.actuated_joint_lower_limits, dtype=np.float64)
    j_hi = np.asarray(solver.frax_model.robot.actuated_joint_upper_limits, dtype=np.float64)
    for mode in ("full", "five_point", "four_point"):
        solver.set_mode(mode, reset_state=True)
        prev_q = None
        for i in range(16):
            dt = dts[i % len(dts)]
            out = solver.step(_make_obs(i, mode, overreach=(i == 10)), dt)
            assert np.all(np.isfinite(out.joint_q))
            assert out.nonfinite_fallback is False
            if i == 10:
                assert "right" in out.reach_clamped_sides
            # Joint limit check (tolerance <= 1e-3 rad).
            act_q = out.frax_q[7:]
            assert np.all(act_q >= j_lo - 1e-3)
            assert np.all(act_q <= j_hi + 1e-3)
            if prev_q is not None:
                # Joint velocity bounded by max_joint_velocity (+ small numerical margin).
                dq_rate = np.max(np.abs(act_q - prev_q)) / dt
                assert dq_rate <= cfg.max_joint_velocity + 0.25
            prev_q = act_q

    assert solver.compile_count == compiles_after_warmup, "variable dt triggered recompilation!"

    # 2. Strict causality: altering future frames >= 5 produces bit-identical joint_q for 0..4.
    solver.set_mode("four_point", reset_state=True)
    seq_a = []
    for i in range(10):
        seq_a.append(solver.step(_make_obs(i, "four_point"), 1.0 / 60.0).joint_q.copy())

    solver.set_mode("four_point", reset_state=True)
    seq_b = []
    for i in range(10):
        obs = _make_obs(i, "four_point", overreach=(i >= 5))
        if i >= 5:
            obs["head"] = ConditionedTrackerState(
                name="head",
                pos=obs["head"].pos + np.array([0.4, -0.3, -0.25]),
                quat_xyzw=obs["head"].quat_xyzw,
                weight_scale=1.0,
                observed=True,
            )
        seq_b.append(solver.step(obs, 1.0 / 60.0).joint_q.copy())

    for i in range(5):
        assert np.array_equal(seq_a[i], seq_b[i]), f"causality broken at frame {i}"


@pytest.mark.skipif(not _frax_available(), reason="JAX/FRAX not installed")
def test_dynamic_dt_frame_task_interleaved_row_weights_and_gains(tmp_path) -> None:
    """Dropping tracker k must zero ONLY tracker k's interleaved [pos(3), rot(3)] rows."""
    import jax.numpy as jnp

    from hhtools.retarget.frax_backend._jax_env import import_frax
    from frax_toy_robot import write_toy_robot

    import_frax()
    robot = write_toy_robot(tmp_path)
    cfg = TeleopLocomotionConfig(
        mode="four_point",
        kp_pos=18.0,
        kp_rot=9.0,
        max_gain_dt=0.9,
        scale_to_robot=False,
    )
    solver = TeleopLocomotionSolver(robot, cfg)
    solver.warmup("four_point", warmup_steps=1)
    bundle = solver._bundles["four_point"]
    primary_task = bundle.primary_task
    n_slots = len(bundle.slots)
    assert n_slots >= 3

    drop_idx = 1
    w_pos = np.ones((n_slots,), dtype=np.float64) * 2.0
    w_rot = np.ones((n_slots,), dtype=np.float64) * 1.5
    w_pos[drop_idx] = 0.0
    w_rot[drop_idx] = 0.0

    geom = solver.geometry
    frame_pos = np.stack([geom.slot_rest_pos[s] + 0.05 for s in bundle.slots], axis=0)
    frame_rmat = np.broadcast_to(np.eye(3, dtype=np.float64), (n_slots, 3, 3)).copy()
    q0 = jnp.asarray(solver.frax_model.robot.default_configuration, dtype=jnp.float64)
    ref = {
        "frame_pos": jnp.asarray(frame_pos, dtype=jnp.float64),
        "frame_rmat": jnp.asarray(frame_rmat, dtype=jnp.float64),
        "w_pos": jnp.asarray(w_pos, dtype=jnp.float64),
        "w_rot": jnp.asarray(w_rot, dtype=jnp.float64),
        "dt": jnp.asarray(1.0 / 60.0, dtype=jnp.float64),
    }
    _, v_des, w_all = primary_task.linearize(q0, ref)
    w_np = np.asarray(w_all, dtype=np.float64)
    assert w_np.shape == (6 * n_slots,)
    for k in range(n_slots):
        sl = w_np[6 * k : 6 * (k + 1)]
        if k == drop_idx:
            assert np.all(sl == 0.0), f"dropped slot {k} retained non-zero weights {sl}"
        else:
            assert np.allclose(sl[:3], 2.0)
            assert np.allclose(sl[3:], 1.5)

    # Gains also apply per-slot [g_pos*3, g_rot*3] rather than [all_pos, all_rot].
    _, v_unit, _ = super(type(primary_task), primary_task).linearize(q0, ref)
    v_np = np.asarray(v_des, dtype=np.float64)
    vu_np = np.asarray(v_unit, dtype=np.float64)
    g_pos = min(cfg.kp_pos, cfg.max_gain_dt * 60.0)
    g_rot = min(cfg.kp_rot, cfg.max_gain_dt * 60.0)
    expected_gains = np.tile(np.array([g_pos, g_pos, g_pos, g_rot, g_rot, g_rot]), n_slots)
    assert np.allclose(v_np, vu_np * expected_gains, atol=1e-12)


@pytest.mark.skipif(not _frax_available(), reason="JAX/FRAX not installed")
def test_proxy_build_failure_reports_degraded_constraints_truthfully(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When proxy construction fails, warmup & replay must disclose degraded floor/collision."""
    import hhtools.retarget.frax_backend.proxies as proxies_mod
    from hhtools.retarget.teleop import TeleopConfig, TeleopEngine
    from dexterous_fixtures import make_humanoid_with_hands_motion
    from frax_toy_robot import write_toy_robot

    def _boom(*_args, **_kwargs):
        raise RuntimeError("synthetic proxy failure")

    monkeypatch.setattr(proxies_mod, "build_robot_geometry_proxies", _boom)
    robot = write_toy_robot(tmp_path)
    engine = TeleopEngine(robot, TeleopConfig(mode="four_point", hands_mode="off"))
    warm = engine.warmup("four_point", warmup_steps=1)

    assert warm["floor_active"] is False
    assert warm["self_collision_active"] is False
    assert any("proxy_build_failed" in r for r in warm["degraded_reasons"])
    assert "floor_constraint_unavailable" in warm["degraded_reasons"]

    motion = make_humanoid_with_hands_motion(num_frames=4, with_object=False)
    ret, _ = engine.replay_motion(motion, mode="four_point")
    assert ret.meta["sole_grounded"] is False
    assert ret.meta["teleop_floor_active"] is False
    assert any("proxy_build_failed" in r for r in ret.meta["teleop_degraded_reasons"])


@pytest.mark.skipif(not _frax_available(), reason="JAX/FRAX not installed")
def test_scale_locks_on_first_pelvis_observation_and_unwarmed_mode_is_rejected(tmp_path) -> None:
    """Pelvis-first scale locks cleanly without later jump; allow_lazy_compile=False blocks cold modes."""
    from frax_toy_robot import write_toy_robot

    robot = write_toy_robot(tmp_path)
    solver = TeleopLocomotionSolver(robot, TeleopLocomotionConfig(mode="four_point"))
    solver.warmup("four_point", warmup_steps=1)

    id_q = np.array([0.0, 0.0, 0.0, 1.0])
    s1 = solver._update_scale(
        {
            "pelvis": ConditionedTrackerState(
                name="pelvis",
                pos=np.array([0.0, 0.0, 0.90]),
                quat_xyzw=id_q,
                weight_scale=1.0,
                observed=True,
            )
        },
        None,
    )
    # Later head observation must NOT jump scale once pelvis locked it.
    s2 = solver._update_scale(
        {
            "pelvis": ConditionedTrackerState(
                name="pelvis",
                pos=np.array([0.0, 0.0, 0.90]),
                quat_xyzw=id_q,
                weight_scale=1.0,
                observed=True,
            ),
            "head": ConditionedTrackerState(
                name="head",
                pos=np.array([0.0, 0.0, 2.00]),
                quat_xyzw=id_q,
                weight_scale=1.0,
                observed=True,
            ),
        },
        None,
    )
    assert s2 == pytest.approx(s1, abs=1e-12)

    # Attempting an unwarmed mode with allow_lazy_compile=False raises ValueError with 0 compiles.
    c_before = solver.compile_count
    with pytest.raises(ValueError, match="not warmed"):
        solver.step({}, 1.0 / 60.0, mode="full", allow_lazy_compile=False)
    assert solver.compile_count == c_before


@pytest.mark.skipif(not _frax_available(), reason="JAX/FRAX not installed")
def test_teleop_locomotion_qp_warm_start_latchup_recovery(tmp_path) -> None:
    """Poisoned dual warm starts must recover via cold-start retry and never latch up."""
    import jax.numpy as jnp
    from frax_toy_robot import write_toy_robot

    robot = write_toy_robot(tmp_path)
    solver = TeleopLocomotionSolver(
        robot,
        TeleopLocomotionConfig(mode="full", nominal_fps=30.0, qp_max_iter=40),
    )
    solver.warmup("full", warmup_steps=2)
    c_after_warm = solver.compile_count

    id_q = np.array([0.0, 0.0, 0.0, 1.0])
    dt = 1.0 / 30.0
    poses = {
        "pelvis": ConditionedTrackerState("pelvis", np.array([0.0, 0.0, 0.85]), id_q, 1.0, True),
        "head": ConditionedTrackerState("head", np.array([0.0, 0.0, 1.40]), id_q, 1.0, True),
        "left_wrist": ConditionedTrackerState(
            "left_wrist", np.array([0.2, 0.25, 1.05]), id_q, 1.0, True
        ),
        "right_wrist": ConditionedTrackerState(
            "right_wrist", np.array([0.2, -0.25, 1.05]), id_q, 1.0, True
        ),
        "left_ankle": ConditionedTrackerState(
            "left_ankle", np.array([0.0, 0.10, 0.06]), id_q, 1.0, True
        ),
        "right_ankle": ConditionedTrackerState(
            "right_ankle", np.array([0.0, -0.10, 0.06]), id_q, 1.0, True
        ),
    }

    for _ in range(3):
        out0 = solver.step(poses, dt)
        assert out0.qp_converged is True
        assert np.all(np.isfinite(out0.joint_q))

    # 1. Inject an adversarial finite warm start (huge velocity + huge duals) that stalls warm ADMM.
    q_cur, v_cur, ws_cur = solver._state
    poison_ws = (
        jnp.full_like(ws_cur[0], 1e4),
        jnp.full_like(ws_cur[1], 1e6),
        jnp.full_like(ws_cur[2], 1e6),
    )
    solver._state = (q_cur, v_cur, poison_ws)

    base_z = float(out0.joint_q[2])
    for _ in range(15):
        out = solver.step(poses, dt)
        assert np.all(np.isfinite(out.joint_q))
        assert out.qp_converged is True
        assert abs(float(out.joint_q[2]) - base_z) < 0.25

    # 2. Inject a NaN warm start -> sanitized and recovered with zero recompiles.
    q_cur, v_cur, ws_cur = solver._state
    nan_ws = (
        jnp.full_like(ws_cur[0], jnp.nan),
        ws_cur[1],
        jnp.full_like(ws_cur[2], jnp.nan),
    )
    solver._state = (q_cur, v_cur, nan_ws)
    out_nan = solver.step(poses, dt)
    assert np.all(np.isfinite(out_nan.joint_q))
    assert out_nan.qp_converged is True
    assert solver.compile_count == c_after_warm

    # 3. Unconditionally verify non-converged solve clears dual warm start and separates
    # qp_slack_rejected from nonfinite_fallback.
    tiny_solver = TeleopLocomotionSolver(
        robot,
        TeleopLocomotionConfig(
            mode="full",
            nominal_fps=30.0,
            qp_max_iter=1,
            max_unconverged_slack=0.0,
        ),
    )
    tiny_solver.warmup("full", warmup_steps=1)
    # Drive a large single-step displacement into floor/limits so 1-iter QP cannot converge.
    hard_poses = {
        "pelvis": ConditionedTrackerState("pelvis", np.array([0.0, 0.0, 0.20]), id_q, 1.0, True),
        "head": ConditionedTrackerState("head", np.array([0.8, 0.0, 0.30]), id_q, 1.0, True),
        "left_wrist": ConditionedTrackerState(
            "left_wrist", np.array([0.9, 0.6, -0.30]), id_q, 1.0, True
        ),
        "right_wrist": ConditionedTrackerState(
            "right_wrist", np.array([-0.9, -0.6, -0.30]), id_q, 1.0, True
        ),
        "left_ankle": ConditionedTrackerState(
            "left_ankle", np.array([0.0, 0.10, -0.40]), id_q, 1.0, True
        ),
        "right_ankle": ConditionedTrackerState(
            "right_ankle", np.array([0.0, -0.10, -0.40]), id_q, 1.0, True
        ),
    }
    tiny_solver.step(poses, dt)
    tiny_out = tiny_solver.step(hard_poses, dt)
    assert np.all(np.isfinite(tiny_out.joint_q))
    assert tiny_out.qp_converged is False
    assert tiny_out.nonfinite_fallback is False
    if tiny_out.max_slack > 0.0:
        assert tiny_out.qp_slack_rejected is True
    _, _, ws_after = tiny_solver._state
    assert float(np.max(np.abs(np.asarray(ws_after[0])))) == 0.0
    assert float(np.max(np.abs(np.asarray(ws_after[2])))) == 0.0
