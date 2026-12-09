# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""Golden mathematical contract tests for FRAX/EMR QP scaling and multi-step semantics."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from hhtools.retarget.frax_backend.solvers import (
    compute_active_position_scale,
    make_capped_gain_constraint,
    resolve_emr_qp_weights,
    semantic_b_step_limits,
)

frax = pytest.importorskip("frax")


_TWO_LINK_URDF = """<?xml version="1.0"?>
<robot name="two_link">
  <link name="base">
    <inertial><origin xyz="0 0 0"/><mass value="2.0"/>
      <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/>
    </inertial>
  </link>
  <link name="arm">
    <inertial><origin xyz="0 0 0.2"/><mass value="1.0"/>
      <inertia ixx="0.005" ixy="0" ixz="0" iyy="0.005" iyz="0" izz="0.005"/>
    </inertial>
  </link>
  <joint name="j0" type="revolute">
    <parent link="base"/><child link="arm"/>
    <origin xyz="0 0 0.2"/>
    <axis xyz="0 1 0"/>
    <limit lower="-1.2" upper="1.2" effort="10" velocity="6.0"/>
  </joint>
  <link name="tip">
    <inertial><origin xyz="0 0 0.2"/><mass value="0.5"/>
      <inertia ixx="0.002" ixy="0" ixz="0" iyy="0.002" iyz="0" izz="0.002"/>
    </inertial>
  </link>
  <joint name="j1" type="revolute">
    <parent link="arm"/><child link="tip"/>
    <origin xyz="0 0 0.3"/>
    <axis xyz="0 1 0"/>
    <limit lower="-1.0" upper="1.0" effort="10" velocity="6.0"/>
  </joint>
</robot>
"""


@pytest.fixture()
def frax_two_link(tmp_path: Path):
    from hhtools.retarget.frax_backend._jax_env import import_frax

    fx = import_frax()
    urdf = tmp_path / "two_link.urdf"
    urdf.write_text(_TWO_LINK_URDF, encoding="utf-8")
    return fx.Robot(str(urdf), floating_base="quaternion")


def test_frax_qp_golden_contract(frax_two_link):
    """Verify frax==0.2.0 DiffIKSolver._qp matches the exact quadratic/linear contract."""
    import jax.numpy as jnp
    from frax.ik import DiffIKSolver, FrameTask, JointLimits

    robot = frax_two_link
    w_pos = np.array([2.5, 4.0], dtype=np.float64)
    w_rot = np.array([1.5, 0.5], dtype=np.float64)
    task = FrameTask(
        robot,
        [robot.nv_floating - 1, robot.nv - 1],
        gain_pos=30.0,
        gain_rot=30.0,
        weight_pos=w_pos,
        weight_rot=w_rot,
    )
    limits = JointLimits(robot, gain=15.0)
    reg = np.full(robot.nv, 0.35, dtype=np.float64)
    damping = 0.02
    solver = DiffIKSolver(robot, [task], [limits], regularization=reg, damping=damping)

    q = jnp.asarray(robot.default_configuration, dtype=jnp.float64)
    q = q.at[robot.nq_floating :].set(jnp.array([0.25, -0.35], dtype=jnp.float64))
    ref = {
        "frame_pos": jnp.array([[0.05, -0.02, 0.03], [0.15, 0.01, 0.45]], dtype=jnp.float64),
        "frame_rmat": jnp.stack([jnp.eye(3, dtype=jnp.float64)] * 2),
    }

    p_mat, c_vec, _g, h_vec, _a, _b, cost = solver._qp(q, ref)
    jac, v_des, ws = task.linearize(q, ref)
    wj = ws[:, None] * jac
    w_vdes = ws * v_des
    task_error = jnp.sum(w_vdes**2)
    expected_p = wj.T @ wj + jnp.diag(jnp.asarray(reg) + damping * task_error)
    expected_c = -w_vdes @ wj
    expected_cost = task_error + jnp.maximum(-h_vec, 0.0) @ jnp.asarray(solver.penalty)

    np.testing.assert_allclose(np.asarray(p_mat), np.asarray(expected_p), rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(np.asarray(c_vec), np.asarray(expected_c), rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(float(cost), float(expected_cost), rtol=1e-11, atol=1e-11)


def test_invariant1_alpha_scale_invariance_end_to_end(frax_two_link):
    """Scaling all task weights by alpha must yield identical QP velocity v*."""
    import jax.numpy as jnp
    from frax.ik import DiffIKSolver, FrameTask, JointLimits

    robot = frax_two_link
    base_pos = np.array([2.0, 5.0], dtype=np.float64)
    base_rot = np.array([1.0, 0.5], dtype=np.float64)
    gain = 30.0

    q = jnp.asarray(robot.default_configuration, dtype=jnp.float64)
    # Place joint 1 near its upper limit so the inequality constraint is active.
    q = q.at[robot.nq_floating :].set(jnp.array([0.3, 0.99], dtype=jnp.float64))
    ref = {
        "frame_pos": jnp.array([[0.04, 0.0, 0.02], [0.30, 0.0, 0.35]], dtype=jnp.float64),
        "frame_rmat": jnp.stack([jnp.eye(3, dtype=jnp.float64)] * 2),
    }

    solutions: list[np.ndarray] = []
    for alpha in (0.1, 1.0, 10.0):
        w_p = alpha * base_pos
        w_r = alpha * base_rot
        resolved = resolve_emr_qp_weights(
            w_p,
            gain=gain,
            rel_regularization=0.2,
            damping_unit=0.5,
            base_penalty=1e6,
        )
        task = FrameTask(
            robot,
            [robot.nv_floating - 1, robot.nv - 1],
            gain_pos=gain,
            gain_rot=gain,
            weight_pos=w_p,
            weight_rot=w_r,
        )
        limits = JointLimits(robot, gain=20.0, penalty=resolved.penalty)
        solver = DiffIKSolver(
            robot,
            [task],
            [limits],
            regularization=resolved.regularization,
            damping=resolved.damping,
            solver_tol=1e-9,
        )
        state = solver.init(q)
        vel, _ws, _info = solver.solve(state.q, ref, state.qp_warm_start)
        solutions.append(np.asarray(vel, dtype=np.float64))

    np.testing.assert_allclose(solutions[0], solutions[1], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(solutions[2], solutions[1], rtol=1e-6, atol=1e-6)


def test_invariant1_fps_damping_and_fallback():
    # Fallback on empty / zero / non-finite position weights.
    assert compute_active_position_scale([]) == pytest.approx(1.0)
    assert compute_active_position_scale([0.0, -1.0, np.nan]) == pytest.approx(1.0)
    assert compute_active_position_scale([3.0, 4.0]) == pytest.approx(np.sqrt(12.5))

    # LM damping scales as 1 / gain^2 so damping * E (with E ~ gain^2) stays fps-invariant.
    w30 = resolve_emr_qp_weights([2.0, 4.0], gain=30.0, damping_unit=9.0)
    w60 = resolve_emr_qp_weights([2.0, 4.0], gain=60.0, damping_unit=9.0)
    w120 = resolve_emr_qp_weights([2.0, 4.0], gain=120.0, damping_unit=9.0)
    assert w30.damping * (30.0**2) == pytest.approx(w60.damping * (60.0**2))
    assert w30.damping * (30.0**2) == pytest.approx(w120.damping * (120.0**2))


def test_invariant3_semantic_b_and_capped_gain_constraint(frax_two_link):
    import jax.numpy as jnp
    from frax.ik import JointLimits

    lim1 = semantic_b_step_limits(
        steps_per_frame=1,
        fps=60.0,
        cbf_gain_dt_cap=0.8,
        joint_v_max=np.array([10.0, 8.0]),
        root_angular_cap=6.0,
        foot_stick_cap=0.06,
    )
    lim2 = semantic_b_step_limits(
        steps_per_frame=2,
        fps=60.0,
        cbf_gain_dt_cap=0.8,
        joint_v_max=np.array([10.0, 8.0]),
        root_angular_cap=6.0,
        foot_stick_cap=0.06,
    )
    np.testing.assert_allclose(lim2.joint_v_max, lim1.joint_v_max / 2.0)
    assert lim2.root_angular_cap == pytest.approx(lim1.root_angular_cap / 2.0)
    assert lim2.foot_stick_cap == pytest.approx(lim1.foot_stick_cap / 2.0)
    # Barrier gain cap is NOT divided by steps_per_frame (each substep integrates full dt).
    assert lim2.cbf_gain_cap == pytest.approx(lim1.cbf_gain_cap)
    assert lim2.cbf_gain_cap * lim2.dt == pytest.approx(0.8)

    # _CappedGainConstraint caps an excessive gain (120 1/s at dt=1/30 s) down to 0.8 / dt = 24 1/s.
    from frax.ik import DiffIKSolver

    robot = frax_two_link
    raw = JointLimits(robot, gain=120.0)
    capped = make_capped_gain_constraint(raw, dt=1.0 / 30.0, max_gain_dt=0.8)
    q = jnp.asarray(robot.default_configuration, dtype=jnp.float64)
    _, h_raw = raw.rows(q, {})
    _, h_cap = capped.rows(q, {})
    np.testing.assert_allclose(np.asarray(h_cap), np.asarray(h_raw) * (24.0 / 120.0), rtol=1e-12)
    assert capped.gain == pytest.approx(24.0)

    # Verify inside DiffIKSolver._qp that no double-capping occurs (RHS == min(g, eta/dt) * h_raw).
    from frax.ik import FrameTask

    dummy_task = FrameTask(
        robot, [robot.nv_floating - 1], gain_pos=1.0, gain_rot=1.0, weight_pos=1.0, weight_rot=1.0
    )
    dummy_ref = {
        "frame_pos": jnp.zeros((1, 3), dtype=jnp.float64),
        "frame_rmat": jnp.eye(3, dtype=jnp.float64)[None, :, :],
    }
    solver_raw = DiffIKSolver(robot, tasks=[dummy_task], constraints=[raw])
    solver_cap = DiffIKSolver(robot, tasks=[dummy_task], constraints=[capped])
    qp_raw = solver_raw._qp(q, dummy_ref)
    qp_cap = solver_cap._qp(q, dummy_ref)
    np.testing.assert_allclose(
        np.asarray(qp_cap[3]), np.asarray(qp_raw[3]) * (24.0 / 120.0), rtol=1e-12
    )

    # Tighter cap wins when both fixed dt (1/30) and ref["dt"] are present:
    # - ref["dt"] = 1/60 (cap 48) is looser than static 1/30 (cap 24) -> keeps 24.
    # - ref["dt"] = 1/15 (cap 12) is tighter than static 1/30 (cap 24) -> tightens to 12.
    _, h_looser = capped.rows(q, {"dt": jnp.asarray(1.0 / 60.0, dtype=jnp.float64)})
    np.testing.assert_allclose(np.asarray(h_looser), np.asarray(h_raw) * (24.0 / 120.0), rtol=1e-12)
    _, h_tighter = capped.rows(q, {"dt": jnp.asarray(1.0 / 15.0, dtype=jnp.float64)})
    np.testing.assert_allclose(
        np.asarray(h_tighter), np.asarray(h_raw) * (12.0 / 120.0), rtol=1e-12
    )

    # Dynamic-only wrapper (dt=None) uses ref["dt"] directly and clamps negative dt safely.
    capped_dyn = make_capped_gain_constraint(raw, dt=None, max_gain_dt=0.8)
    _, h_dyn = capped_dyn.rows(q, {"dt": jnp.asarray(1.0 / 60.0, dtype=jnp.float64)})
    np.testing.assert_allclose(np.asarray(h_dyn), np.asarray(h_raw) * (48.0 / 120.0), rtol=1e-12)
    _, h_neg = capped_dyn.rows(q, {"dt": jnp.asarray(-0.05, dtype=jnp.float64)})
    np.testing.assert_allclose(np.asarray(h_neg), np.asarray(h_raw), rtol=1e-12)

    # Missing .gain attribute is rejected explicitly (never silently falls back to 1.0).
    class _NoGain:
        robot = frax_two_link
        num_rows = 1
        penalty = 1e6

    with pytest.raises(ValueError, match="gain"):
        make_capped_gain_constraint(_NoGain(), dt=1.0 / 30.0)

    # Consistent ratio scaling across all parameters when reference_scale != 1.0.
    w_ref = resolve_emr_qp_weights(
        [4.0, 4.0],
        gain=30.0,
        reference_scale=4.0,
        rel_regularization=0.1,
        rel_no_slip=2.0,
        rel_plant=3.0,
        rel_root_smooth=0.5,
        rel_sca_smooth=0.25,
    )
    assert w_ref.regularization == pytest.approx(0.1)
    assert w_ref.no_slip_weight == pytest.approx(2.0)
    assert w_ref.plant_weight == pytest.approx(3.0)
    assert w_ref.root_smooth_weight == pytest.approx(0.5)
    assert w_ref.sca_smooth_weight == pytest.approx(0.25)
