"""Focused tests for opt-in two-level hierarchical ElastiQP in AccelSmoothSolver."""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import pytest

pytest.importorskip("frax")
pytest.importorskip("elastiqp")

from frax_toy_robot import write_toy_robot  # noqa: E402

from hhtools.retarget.frax_backend._jax_env import import_frax  # noqa: E402

import_frax()

import elastiqp.jax  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from frax.ik import InequalityConstraint, Task  # noqa: E402
from frax.ik import constraints as _frax_constraints  # noqa: E402

from hhtools.retarget.frax_backend.model import build_frax_robot_model  # noqa: E402
from hhtools.retarget.frax_backend.solvers import (  # noqa: E402
    make_accel_smooth_retargeter,
    make_accel_smooth_solver,
    make_multi_step_retargeter,
)

_EqualityConstraint = getattr(_frax_constraints, "EqualityConstraint", None)

if _EqualityConstraint is not None:

    @jax.tree_util.register_static
    class _LinearEquality(_EqualityConstraint):
        """Fixed-shape linear equality ``A v = b`` sourced from ``ref``."""

        def __init__(self, robot: Any, num_rows: int) -> None:
            self.robot = robot
            self.num_rows = int(num_rows)

        def rows(self, q: Any, ref: Any):
            return (
                jnp.asarray(ref["a_eq"], dtype=jnp.float64),
                jnp.asarray(ref["b_eq"], dtype=jnp.float64),
            )
else:
    _LinearEquality = None


class _FakeQPResult(NamedTuple):
    x: Any
    y: Any
    z: Any
    converged: Any
    iters: Any


@jax.tree_util.register_static
class _VelocityTargetTask(Task):
    """Identity-Jacobian velocity tracking task driven by ``ref['v_des']`` and ``ref['w_task']``."""

    def __init__(self, robot: Any) -> None:
        self.robot = robot

    def linearize(self, q: Any, ref: Any):
        nv = self.robot.nv
        return (
            jnp.eye(nv, dtype=jnp.float64),
            jnp.asarray(ref["v_des"], dtype=jnp.float64),
            jnp.asarray(ref["w_task"], dtype=jnp.float64),
        )


@jax.tree_util.register_static
class _LinearInequalityConstraint(InequalityConstraint):
    """Fixed-shape linear inequality ``G v <= h`` sourced from ``ref``."""

    def __init__(
        self,
        robot: Any,
        num_rows: int,
        *,
        g_key: str,
        h_key: str,
        penalty: float = 1e4,
    ) -> None:
        self.robot = robot
        self.num_rows = int(num_rows)
        self.g_key = str(g_key)
        self.h_key = str(h_key)
        self.penalty = float(penalty)

    def rows(self, q: Any, ref: Any):
        return (
            jnp.asarray(ref[self.g_key], dtype=jnp.float64),
            jnp.asarray(ref[self.h_key], dtype=jnp.float64),
        )


@jax.tree_util.register_static
class _MockSupportContactConstraint(InequalityConstraint):
    """Minimal stand-in matching SupportContactConstraint's hierarchical row contract."""

    def __init__(
        self,
        robot: Any,
        num_rows: int,
        n_slices: int,
        *,
        g_key: str = "g_sup",
        h_key: str = "h_sup",
        penalty: float = 50.0,
        hierarchical: bool = False,
    ) -> None:
        self.robot = robot
        self.num_rows = int(num_rows)
        self.slices = tuple((i, i + 1) for i in range(int(n_slices)))
        self.g_key = str(g_key)
        self.h_key = str(h_key)
        self.penalty = float(penalty)
        self.hierarchical = bool(hierarchical)

    def rows(self, q: Any, ref: Any):
        return (
            jnp.asarray(ref[self.g_key], dtype=jnp.float64),
            jnp.asarray(ref[self.h_key], dtype=jnp.float64),
        )


@pytest.fixture(scope="module")
def toy_robot(tmp_path_factory):
    toy = write_toy_robot(tmp_path_factory.mktemp("robots") / "toy_hier")
    return build_frax_robot_model(toy).robot


def _zero_ws(solver: Any):
    return (
        jnp.zeros(solver.robot.nv, dtype=jnp.float64),
        jnp.zeros(solver.n_eq, dtype=jnp.float64),
        jnp.zeros(solver.n_ineq, dtype=jnp.float64),
    )


def _conflicting_ref(nv: int, *, active: bool = True) -> dict[str, jax.Array]:
    v_des = np.zeros(nv, dtype=np.float64)
    v_des[1] = 0.5
    v_des[2] = 2.0
    w_task = np.full(nv, 5.0, dtype=np.float64)
    w_task[2] = 20.0
    g_sup = np.zeros((2, nv), dtype=np.float64)
    h_sup = np.array([1.0, 1.0], dtype=np.float64)
    if active:
        g_sup[1, 2] = 1.0
        h_sup[1] = 0.0
    return {
        "v_des": jnp.asarray(v_des),
        "w_task": jnp.asarray(w_task),
        "g_sup": jnp.asarray(g_sup),
        "h_sup": jnp.asarray(h_sup),
    }


@pytest.mark.parametrize("fast_qp", [False, True])
def test_conflicting_tracking_protects_support_contact(toy_robot, fast_qp: bool) -> None:
    q0 = jnp.asarray(toy_robot.default_configuration, dtype=jnp.float64)
    ref = _conflicting_ref(toy_robot.nv, active=True)
    task = _VelocityTargetTask(toy_robot)

    single_solver = make_accel_smooth_solver(
        toy_robot,
        [task],
        constraints=[
            _MockSupportContactConstraint(toy_robot, 2, 1, penalty=50.0, hierarchical=False)
        ],
        regularization=0.1,
        solver_tol=1e-5,
        fast_qp=fast_qp,
    )
    hier_solver = make_accel_smooth_solver(
        toy_robot,
        [task],
        constraints=[
            _MockSupportContactConstraint(toy_robot, 2, 1, penalty=50.0, hierarchical=True)
        ],
        regularization=0.1,
        solver_tol=1e-5,
        fast_qp=fast_qp,
    )

    v_s, _, info_s = jax.jit(single_solver.solve)(q0, ref, _zero_ws(single_solver))
    v_h, ws_h, info_h = jax.jit(hier_solver.solve)(q0, ref, _zero_ws(hier_solver))

    # Single-level tracking overpowers finite penalty; two-level protects the active contact row.
    assert float(v_s[2]) > 1.0
    assert float(v_h[2]) <= 2e-5
    # Orthogonal tracking remains intact and cost remains finite.
    assert abs(float(v_h[1]) - 0.5) < 0.01
    assert np.isfinite(float(info_h.cost))
    assert bool(info_h.qp_converged)
    assert int(info_h.nonfinite_fallback) == 0
    assert int(info_h.qp_hierarchy_attempts) == 1
    assert int(info_h.qp_hierarchy_fallbacks) == 0
    assert int(info_s.qp_hierarchy_attempts) == 0
    assert int(info_s.qp_hierarchy_fallbacks) == 0

    # Output info dtypes match across single-level and hierarchical solvers.
    for field_s, field_h in zip(info_s, info_h, strict=True):
        assert field_s.dtype == field_h.dtype

    # Warm starts remain finite and reusable on subsequent compiled solves.
    assert all(bool(jnp.all(jnp.isfinite(arr))) for arr in ws_h)
    v_h2, ws_h2, info_h2 = jax.jit(hier_solver.solve)(q0, ref, ws_h)
    np.testing.assert_allclose(np.asarray(v_h2), np.asarray(v_h), atol=1e-5)
    assert all(bool(jnp.all(jnp.isfinite(arr))) for arr in ws_h2)
    assert int(info_h2.qp_hierarchy_attempts) == 1
    assert int(info_h2.qp_hierarchy_fallbacks) == 0


@pytest.mark.parametrize("fast_qp", [False, True])
def test_infeasible_constraints_preserve_per_row_stage1_slack(toy_robot, fast_qp: bool) -> None:
    q0 = jnp.asarray(toy_robot.default_configuration, dtype=jnp.float64)
    nv = toy_robot.nv

    # Floor lower bound (-v[2] <= -0.3, high penalty) conflicts with support upper bound
    # (v[2] <= 0.1, lower penalty), while v[3] <= 0.0 is independently feasible.
    g_floor = np.zeros((1, nv), dtype=np.float64)
    g_floor[0, 2] = -1.0
    h_floor = np.array([-0.3], dtype=np.float64)

    g_sup = np.zeros((2, nv), dtype=np.float64)
    g_sup[0, 2] = 1.0
    g_sup[1, 3] = 1.0
    h_sup = np.array([0.1, 0.0], dtype=np.float64)

    v_des = np.zeros(nv, dtype=np.float64)
    v_des[1] = 0.4
    v_des[2] = 2.0
    v_des[3] = 2.0
    w_task = np.full(nv, 5.0, dtype=np.float64)
    w_task[2] = 20.0
    w_task[3] = 20.0
    ref = {
        "v_des": jnp.asarray(v_des),
        "w_task": jnp.asarray(w_task),
        "g_floor": jnp.asarray(g_floor),
        "h_floor": jnp.asarray(h_floor),
        "g_sup": jnp.asarray(g_sup),
        "h_sup": jnp.asarray(h_sup),
    }

    task = _VelocityTargetTask(toy_robot)
    floor_con = _LinearInequalityConstraint(
        toy_robot, 1, g_key="g_floor", h_key="h_floor", penalty=5000.0
    )
    single_solver = make_accel_smooth_solver(
        toy_robot,
        [task],
        constraints=[
            floor_con,
            _MockSupportContactConstraint(toy_robot, 2, 2, penalty=50.0, hierarchical=False),
        ],
        regularization=0.1,
        solver_tol=1e-5,
        fast_qp=fast_qp,
    )
    hier_solver = make_accel_smooth_solver(
        toy_robot,
        [task],
        constraints=[
            floor_con,
            _MockSupportContactConstraint(toy_robot, 2, 2, penalty=50.0, hierarchical=True),
        ],
        regularization=0.1,
        solver_tol=1e-5,
        fast_qp=fast_qp,
    )

    v_s, _, _ = jax.jit(single_solver.solve)(q0, ref, _zero_ws(single_solver))
    v_h, _, info_h = jax.jit(hier_solver.solve)(q0, ref, _zero_ws(hier_solver))

    assert float(v_s[2]) > 1.0
    assert float(v_s[3]) > 1.0
    # Stage 1 picks v[2] = 0.3 (0.2 minimum slack on support upper bound, 0 on floor) and v[3] = 0.
    assert abs(float(v_h[2]) - 0.3) <= 3e-5
    assert float(v_h[3]) <= 2e-5
    assert abs(float(v_h[1]) - 0.4) < 0.01
    assert abs(float(info_h.max_slack) - 0.2) <= 3e-5
    assert bool(info_h.qp_converged)
    assert int(info_h.qp_hierarchy_attempts) == 1
    assert int(info_h.qp_hierarchy_fallbacks) == 0


@pytest.mark.parametrize("fast_qp", [False, True])
def test_inactive_normal_rows_preserve_single_level_and_skip_extra_solves(
    toy_robot, fast_qp: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    q0 = jnp.asarray(toy_robot.default_configuration, dtype=jnp.float64)
    nv = toy_robot.nv

    # Leading 2 rows are nonzero (e.g., floor/tangential), while the final len(slices)=2
    # normal rows are identically zero -> hierarchy must remain inactive.
    g_sup = np.zeros((4, nv), dtype=np.float64)
    g_sup[0, 2] = -1.0
    g_sup[1, 3] = -1.0
    h_sup = np.array([0.5, 0.5, 1.0, 1.0], dtype=np.float64)
    v_des = np.zeros(nv, dtype=np.float64)
    v_des[1] = 0.5
    v_des[2] = 2.0
    w_task = np.full(nv, 5.0, dtype=np.float64)
    w_task[2] = 20.0
    ref_inactive = {
        "v_des": jnp.asarray(v_des),
        "w_task": jnp.asarray(w_task),
        "g_sup": jnp.asarray(g_sup),
        "h_sup": jnp.asarray(h_sup),
    }

    g_sup_active = g_sup.copy()
    g_sup_active[3, 2] = 1.0
    h_sup_active = h_sup.copy()
    h_sup_active[3] = 0.0
    ref_active = {
        **ref_inactive,
        "g_sup": jnp.asarray(g_sup_active),
        "h_sup": jnp.asarray(h_sup_active),
    }

    task = _VelocityTargetTask(toy_robot)
    single_solver = make_accel_smooth_solver(
        toy_robot,
        [task],
        constraints=[
            _MockSupportContactConstraint(toy_robot, 4, 2, penalty=50.0, hierarchical=False)
        ],
        regularization=0.1,
        solver_tol=1e-5,
        fast_qp=fast_qp,
    )
    hier_solver = make_accel_smooth_solver(
        toy_robot,
        [task],
        constraints=[
            _MockSupportContactConstraint(toy_robot, 4, 2, penalty=50.0, hierarchical=True)
        ],
        regularization=0.1,
        solver_tol=1e-5,
        fast_qp=fast_qp,
    )

    v_s, ws_s, info_s = jax.jit(single_solver.solve)(q0, ref_inactive, _zero_ws(single_solver))
    v_h, ws_h, info_h = jax.jit(hier_solver.solve)(q0, ref_inactive, _zero_ws(hier_solver))

    np.testing.assert_allclose(np.asarray(v_h), np.asarray(v_s), atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(ws_h[0]), np.asarray(ws_s[0]), atol=1e-12, rtol=1e-12)
    assert int(info_h.qp_iters) == int(info_s.qp_iters)
    assert int(info_h.qp_hierarchy_attempts) == 0
    assert int(info_h.qp_hierarchy_fallbacks) == 0

    # Verify runtime lax.cond executes 1 solve when inactive and 2 solves (never 3) when active.
    runtime_calls: list[int] = []
    orig_solve = elastiqp.jax.solve

    def _counted_solve(*args, **kwargs):
        res = orig_solve(*args, **kwargs)
        jax.debug.callback(lambda _: runtime_calls.append(1), res.iters)
        return res

    monkeypatch.setattr(elastiqp.jax, "solve", _counted_solve)
    counted_solver = make_accel_smooth_solver(
        toy_robot,
        [task],
        constraints=[
            _MockSupportContactConstraint(toy_robot, 4, 2, penalty=50.0, hierarchical=True)
        ],
        regularization=0.1,
        solver_tol=1e-5,
        fast_qp=fast_qp,
    )
    jit_solve = jax.jit(counted_solver.solve)

    _, _, info_inact = jit_solve(q0, ref_inactive, _zero_ws(counted_solver))
    jax.block_until_ready(info_inact)
    if hasattr(jax, "effects_barrier"):
        jax.effects_barrier()
    assert len(runtime_calls) == 1
    assert int(info_inact.qp_hierarchy_attempts) == 0

    runtime_calls.clear()
    v_act, _, info_act = jit_solve(q0, ref_active, _zero_ws(counted_solver))
    jax.block_until_ready(info_act)
    if hasattr(jax, "effects_barrier"):
        jax.effects_barrier()
    assert len(runtime_calls) == 2
    assert float(v_act[2]) <= 2e-5
    assert int(info_act.qp_hierarchy_attempts) == 1
    assert int(info_act.qp_hierarchy_fallbacks) == 0


@pytest.mark.parametrize("mode", ["excess", "nonconverged", "nonfinite_z"])
@pytest.mark.parametrize("fast_qp", [False, True])
def test_stage2_fallback_on_excess_nonconvergence_and_nonfinite(
    toy_robot, mode: str, fast_qp: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    q0 = jnp.asarray(toy_robot.default_configuration, dtype=jnp.float64)
    ref = _conflicting_ref(toy_robot.nv, active=True)
    task = _VelocityTargetTask(toy_robot)

    single_solver = make_accel_smooth_solver(
        toy_robot,
        [task],
        constraints=[
            _MockSupportContactConstraint(toy_robot, 2, 1, penalty=50.0, hierarchical=False)
        ],
        regularization=0.1,
        solver_tol=1e-5,
        fast_qp=fast_qp,
    )
    v_single, _, _ = jax.jit(single_solver.solve)(q0, ref, _zero_ws(single_solver))

    orig_solve = elastiqp.jax.solve

    def _faulty_stage2_solve(*args, **kwargs):
        res = orig_solve(*args, **kwargs)
        pen = kwargs.get("penalty")
        is_stage2 = isinstance(pen, (float, np.floating)) and bool(np.isinf(pen))
        if not is_stage2:
            return res
        if mode == "excess":
            return _FakeQPResult(
                x=res.x.at[2].add(jnp.asarray(1e-4, dtype=res.x.dtype)),
                y=res.y,
                z=res.z,
                converged=jnp.asarray(True, dtype=jnp.bool_),
                iters=res.iters,
            )
        if mode == "nonconverged":
            return _FakeQPResult(
                x=res.x,
                y=res.y,
                z=res.z,
                converged=jnp.asarray(False, dtype=jnp.bool_),
                iters=res.iters,
            )
        return _FakeQPResult(
            x=res.x,
            y=res.y,
            z=jnp.full_like(res.z, jnp.nan),
            converged=jnp.asarray(True, dtype=jnp.bool_),
            iters=res.iters,
        )

    monkeypatch.setattr(elastiqp.jax, "solve", _faulty_stage2_solve)
    hier_solver = make_accel_smooth_solver(
        toy_robot,
        [task],
        constraints=[
            _MockSupportContactConstraint(toy_robot, 2, 1, penalty=50.0, hierarchical=True)
        ],
        regularization=0.1,
        solver_tol=1e-5,
        fast_qp=fast_qp,
    )

    v_fb, ws_fb, info_fb = jax.jit(hier_solver.solve)(q0, ref, _zero_ws(hier_solver))

    np.testing.assert_allclose(np.asarray(v_fb), np.asarray(v_single), atol=1e-10, rtol=1e-10)
    assert all(bool(jnp.all(jnp.isfinite(arr))) for arr in ws_fb)
    assert bool(info_fb.qp_converged)
    assert int(info_fb.nonfinite_fallback) == 0
    assert int(info_fb.qp_hierarchy_attempts) == 1
    assert int(info_fb.qp_hierarchy_fallbacks) == 1


def test_equality_constraint_preservation_and_infeasible_fallback(toy_robot) -> None:
    if _LinearEquality is None:
        pytest.skip("frax.ik.constraints.EqualityConstraint not available")

    q0 = jnp.asarray(toy_robot.default_configuration, dtype=jnp.float64)
    nv = toy_robot.nv
    task = _VelocityTargetTask(toy_robot)

    # Feasible equality v[0] == 0.25 with active contact v[2] <= 0.0 and conflicting tracking.
    a_ok = np.zeros((1, nv), dtype=np.float64)
    a_ok[0, 0] = 1.0
    b_ok = np.array([0.25], dtype=np.float64)
    ref_ok = {
        **_conflicting_ref(nv, active=True),
        "a_eq": jnp.asarray(a_ok),
        "b_eq": jnp.asarray(b_ok),
    }
    solver_ok = make_accel_smooth_solver(
        toy_robot,
        [task],
        constraints=[
            _LinearEquality(toy_robot, 1),
            _MockSupportContactConstraint(toy_robot, 2, 1, penalty=50.0, hierarchical=True),
        ],
        regularization=0.1,
        solver_tol=1e-5,
        fast_qp=True,
    )
    v_ok, _, info_ok = jax.jit(solver_ok.solve)(q0, ref_ok, _zero_ws(solver_ok))
    assert abs(float(v_ok[0]) - 0.25) <= 3e-5
    assert float(v_ok[2]) <= 2e-5
    assert int(info_ok.qp_hierarchy_attempts) == 1
    assert int(info_ok.qp_hierarchy_fallbacks) == 0

    # Contradictory equalities (v[0] == 0 and v[0] == 1) fail Stage 1 equality check and fall back.
    a_bad = np.zeros((2, nv), dtype=np.float64)
    a_bad[0, 0] = 1.0
    a_bad[1, 0] = 1.0
    b_bad = np.array([0.0, 1.0], dtype=np.float64)
    ref_bad = {
        **_conflicting_ref(nv, active=True),
        "a_eq": jnp.asarray(a_bad),
        "b_eq": jnp.asarray(b_bad),
    }
    solver_bad = make_accel_smooth_solver(
        toy_robot,
        [task],
        constraints=[
            _LinearEquality(toy_robot, 2),
            _MockSupportContactConstraint(toy_robot, 2, 1, penalty=50.0, hierarchical=True),
        ],
        regularization=0.1,
        solver_tol=1e-5,
        fast_qp=False,
    )
    _, _, info_bad = jax.jit(solver_bad.solve)(q0, ref_bad, _zero_ws(solver_bad))
    assert int(info_bad.qp_hierarchy_attempts) == 1
    assert int(info_bad.qp_hierarchy_fallbacks) == 1


@pytest.mark.parametrize("retargeter_kind", ["multi_step", "accel_smooth"])
def test_retargeters_aggregate_hierarchy_counters_and_tape_dtypes(
    toy_robot, retargeter_kind: str
) -> None:
    q0 = jnp.asarray(toy_robot.default_configuration, dtype=jnp.float64)
    nv = toy_robot.nv
    task = _VelocityTargetTask(toy_robot)
    solver = make_accel_smooth_solver(
        toy_robot,
        [task],
        constraints=[
            _MockSupportContactConstraint(toy_robot, 2, 1, penalty=50.0, hierarchical=True)
        ],
        regularization=0.1,
        solver_tol=1e-5,
        fast_qp=True,
    )

    make_ret = (
        make_multi_step_retargeter
        if retargeter_kind == "multi_step"
        else make_accel_smooth_retargeter
    )
    retargeter = make_ret(
        solver,
        lambda frame: frame,
        lambda frame: q0,
        steps_per_frame=2,
        converge_max_iters=5,
        converge_dt=1.0 / 30.0,
    )

    ref_init = {
        **_conflicting_ref(nv, active=False),
        "v_des": jnp.zeros((nv,), dtype=jnp.float64),
    }
    ref_active = _conflicting_ref(nv, active=True)
    ref_inactive = _conflicting_ref(nv, active=False)
    frames = jax.tree.map(
        lambda a, b, c, d: jnp.stack([a, b, c, d], axis=0),
        ref_init,
        ref_active,
        ref_inactive,
        ref_active,
    )

    q_all, infos, _, _, _ = jax.jit(
        lambda f: retargeter.retarget_clip_with_diagnostics(f, 1.0 / 30.0)
    )(frames)
    assert np.all(np.isfinite(np.asarray(q_all)))
    np.testing.assert_array_equal(np.asarray(infos.qp_hierarchy_attempts), [2, 0, 2])
    np.testing.assert_array_equal(np.asarray(infos.qp_hierarchy_fallbacks), [0, 0, 0])
    assert infos.qp_hierarchy_attempts.dtype == np.int32
    assert infos.qp_hierarchy_fallbacks.dtype == np.int32

    # Packed-tape path exercises lax.cond between step() and _dummy_smooth_info().
    init_state0, *_ = retargeter.init_frame_for_tape(ref_init)
    block_init_states = jax.tree.map(
        lambda x: jnp.broadcast_to(x[None, ...], (4, *x.shape)), init_state0
    )
    is_start = jnp.array([True, False, False, False])
    is_valid = jnp.array([True, True, True, False])
    _, qs_blk, infos_blk = jax.jit(
        lambda c, bf, ist, iv, bis: retargeter.run_tape_block(c, bf, ist, iv, bis, 1.0 / 30.0)
    )(init_state0, frames, is_start, is_valid, block_init_states)
    assert np.all(np.isfinite(np.asarray(qs_blk)))
    np.testing.assert_array_equal(np.asarray(infos_blk.qp_hierarchy_attempts), [0, 2, 0, 0])
    np.testing.assert_array_equal(np.asarray(infos_blk.qp_hierarchy_fallbacks), [0, 0, 0, 0])
    assert infos_blk.qp_hierarchy_attempts.dtype == np.int32
    assert infos_blk.qp_hierarchy_fallbacks.dtype == np.int32


@pytest.mark.parametrize("scale_sq", [1.0, 1e-3])
def test_hierarchy_keeps_slip_elastic_while_protecting_normal(toy_robot, scale_sq):
    ref = _conflicting_ref(toy_robot.nv)
    ref["g_sup"] = ref["g_sup"].at[0, 1].set(1.0)
    ref["h_sup"] = jnp.array([0.01, -0.3])
    ref["w_task"] *= np.sqrt(scale_sq)
    con = _MockSupportContactConstraint(toy_robot, 2, 1, penalty=0.1 * scale_sq, hierarchical=True)
    con.num_tangent_rows = 1
    con.scale_sq = scale_sq
    solver = make_accel_smooth_solver(
        toy_robot,
        [_VelocityTargetTask(toy_robot)],
        constraints=[con],
        regularization=0.1 * scale_sq,
        solver_tol=1e-6,
        fast_qp=True,
    )
    q = jnp.asarray(toy_robot.default_configuration)
    v, _, info = jax.jit(solver.solve)(q, ref, _zero_ws(solver))
    assert int(info.qp_hierarchy_attempts) == 1
    assert int(info.qp_hierarchy_fallbacks) == 0
    assert float(v[1]) > 0.4
    assert float(v[2]) == pytest.approx(-0.3, abs=3e-5)
