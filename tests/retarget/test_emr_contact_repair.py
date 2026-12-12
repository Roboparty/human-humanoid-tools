"""Focused Phase 7C tests for support-aware flat-ground FRAX WindowRepair."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from hhtools.retarget.frax_backend._jax_env import import_frax

pytest.importorskip("frax")
pytest.importorskip("elastiqp")
import_frax()

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from frax.ik import JointLimits  # noqa: E402

from hhtools.retarget.frax_backend.constraints import PointFloorConstraint  # noqa: E402
from hhtools.retarget.frax_backend.support import SupportContactConstraint  # noqa: E402
from hhtools.retarget.frax_backend.window_repair import (  # noqa: E402
    GUARD_TOL,
    SUPPORT_GAP_TOL,
    SUPPORT_SLIP_TOL_MPS,
    WindowRepairSettings,
    _ClipState,
    _detect,
    _get_kernels,
    _guard,
    link_jerks,
    repair_solved_trajectory,
)

# ---------------------------------------------------------------------------
# Minimal exact-kinematics floating-base biped + tasks + SupportContactConstraint
# ---------------------------------------------------------------------------


def _quat_to_rot(q: jax.Array) -> jax.Array:
    nrm = jnp.sqrt(jnp.maximum(jnp.sum(q * q), 1e-24))
    w, x, y, z = q[0] / nrm, q[1] / nrm, q[2] / nrm, q[3] / nrm
    return jnp.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=q.dtype,
    )


def _quat_mul(q1: jax.Array, q2: jax.Array) -> jax.Array:
    w1, x1, y1, z1 = q1[0], q1[1], q1[2], q1[3]
    w2, x2, y2, z2 = q2[0], q2[1], q2[2], q2[3]
    return jnp.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=q1.dtype,
    )


def _rotvec_to_quat(rv: jax.Array) -> jax.Array:
    sq = jnp.sum(rv * rv)
    nz = sq > 1e-16
    ang = jnp.where(nz, jnp.sqrt(jnp.where(nz, sq, 1.0)), 0.0)
    half = 0.5 * ang
    scale = jnp.where(nz, jnp.sin(half) / jnp.where(nz, ang, 1.0), 0.5)
    return jnp.concatenate([jnp.cos(half)[None], rv * scale])


def _log_so3(r_mat: jax.Array) -> jax.Array:
    v = 0.5 * jnp.stack(
        [
            r_mat[..., 2, 1] - r_mat[..., 1, 2],
            r_mat[..., 0, 2] - r_mat[..., 2, 0],
            r_mat[..., 1, 0] - r_mat[..., 0, 1],
        ],
        axis=-1,
    )
    sin_a = jnp.sqrt(jnp.maximum(jnp.sum(v * v, axis=-1), 1e-24))
    cos_a = 0.5 * (r_mat[..., 0, 0] + r_mat[..., 1, 1] + r_mat[..., 2, 2] - 1.0)
    ang = jnp.arctan2(sin_a, cos_a)
    small = sin_a < 1e-6
    scale = jnp.where(small, 1.0, ang / jnp.where(small, 1.0, sin_a))
    return v * scale[..., None]


def _rot_y(theta: jax.Array) -> jax.Array:
    c, s = jnp.cos(theta), jnp.sin(theta)
    return jnp.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=theta.dtype)


def _make_tf(r_mat: jax.Array, pos: jax.Array) -> jax.Array:
    out = jnp.eye(4, dtype=pos.dtype)
    out = out.at[:3, :3].set(r_mat)
    return out.at[:3, 3].set(pos)


class _BipedTestRobot:
    """Floating-base 2-foot robot (nv=14, nq=15) with exact analytical FK & Jacobians.

    Joints 0..5: floating root (root link index = 5).
    Joints 6..9: left leg prismatic (x, y, z) + pitch revolute (left foot = 9).
    Joints 10..13: right leg prismatic (x, y, z) + pitch revolute (right foot = 13).
    """

    nv = 14
    nq = 15
    nv_floating = 6
    nq_floating = 7
    actuated_joint_lower_limits = np.full(8, -1.5)
    actuated_joint_upper_limits = np.full(8, 1.5)
    actuated_joint_max_velocities = np.full(8, np.inf)
    left_foot_joint = 9
    right_foot_joint = 13

    def __init__(self) -> None:
        self.parent_idxs = np.array([0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 5, 10, 11, 12], dtype=np.int64)
        self.default_configuration = np.array(
            [0.0, 0.0, 0.8, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            dtype=np.float64,
        )

    def joint_to_world_transforms(self, q: jax.Array) -> jax.Array:
        p_r = q[0:3]
        r_r = _quat_to_rot(q[3:7])
        lx, ly, lz, lp = q[7], q[8], q[9], q[10]
        rx, ry, rz, rp = q[11], q[12], q[13], q[14]

        t_root = _make_tf(r_r, p_r)
        p6 = p_r + r_r @ jnp.array([lx, 0.1, -0.8], dtype=q.dtype)
        p7 = p_r + r_r @ jnp.array([lx, 0.1 + ly, -0.8], dtype=q.dtype)
        p8 = p_r + r_r @ jnp.array([lx, 0.1 + ly, -0.8 + lz], dtype=q.dtype)
        t9 = _make_tf(r_r @ _rot_y(lp), p8)

        p10 = p_r + r_r @ jnp.array([rx, -0.1, -0.8], dtype=q.dtype)
        p11 = p_r + r_r @ jnp.array([rx, -0.1 + ry, -0.8], dtype=q.dtype)
        p12 = p_r + r_r @ jnp.array([rx, -0.1 + ry, -0.8 + rz], dtype=q.dtype)
        t13 = _make_tf(r_r @ _rot_y(rp), p12)

        return jnp.stack(
            [
                t_root,
                t_root,
                t_root,
                t_root,
                t_root,
                t_root,
                _make_tf(r_r, p6),
                _make_tf(r_r, p7),
                _make_tf(r_r, p8),
                t9,
                _make_tf(r_r, p10),
                _make_tf(r_r, p11),
                _make_tf(r_r, p12),
                t13,
            ],
            axis=0,
        )

    def _joint_jacobians(self, tfs: jax.Array) -> tuple[jax.Array, jax.Array]:
        p_r = tfs[5, :3, 3]
        r_r = tfs[5, :3, :3]
        ex, ey, ez = r_r[:, 0], r_r[:, 1], r_r[:, 2]

        jv = jnp.zeros((self.nv, 3, self.nv), dtype=tfs.dtype)
        jw = jnp.zeros((self.nv, 3, self.nv), dtype=tfs.dtype)
        eye3 = jnp.eye(3, dtype=tfs.dtype)
        jv = jv.at[:, :, 0:3].set(eye3[None, :, :])
        jw = jw.at[:, :, 3:6].set(eye3[None, :, :])

        r_rel = tfs[:, :3, 3] - p_r[None, :]
        # w x r = -skew(r) @ w
        neg_skew = jnp.zeros((self.nv, 3, 3), dtype=tfs.dtype)
        neg_skew = neg_skew.at[:, 0, 1].set(r_rel[:, 2])
        neg_skew = neg_skew.at[:, 0, 2].set(-r_rel[:, 1])
        neg_skew = neg_skew.at[:, 1, 0].set(-r_rel[:, 2])
        neg_skew = neg_skew.at[:, 1, 2].set(r_rel[:, 0])
        neg_skew = neg_skew.at[:, 2, 0].set(r_rel[:, 1])
        neg_skew = neg_skew.at[:, 2, 1].set(-r_rel[:, 0])
        jv = jv.at[:, :, 3:6].set(neg_skew)

        jv = jv.at[6:10, :, 6].set(ex)
        jv = jv.at[7:10, :, 7].set(ey)
        jv = jv.at[8:10, :, 8].set(ez)
        jw = jw.at[9, :, 9].set(ey)

        jv = jv.at[10:14, :, 10].set(ex)
        jv = jv.at[11:14, :, 11].set(ey)
        jv = jv.at[12:14, :, 12].set(ez)
        jw = jw.at[13, :, 13].set(ey)
        return jv, jw

    def integrate(self, q: jax.Array, v: jax.Array, dt: jax.Array | float) -> jax.Array:
        p_new = q[0:3] + dt * v[0:3]
        q_rot = _quat_mul(_rotvec_to_quat(dt * v[3:6]), q[3:7])
        q_rot = q_rot / jnp.sqrt(jnp.maximum(jnp.sum(q_rot * q_rot), 1e-24))
        a_new = q[7:] + dt * v[6:]
        return jnp.concatenate([p_new, q_rot, a_new])

    def difference(self, q0: jax.Array, q1: jax.Array) -> jax.Array:
        dp = q1[0:3] - q0[0:3]
        dw = _log_so3(_quat_to_rot(q1[3:7]) @ _quat_to_rot(q0[3:7]).T)
        da = q1[7:] - q0[7:]
        return jnp.concatenate([dp, dw, da])


class _PosTask:
    pos_key = "pos"
    rot_key = None
    gain_pos = 1.0

    def __init__(self, joints: list[int], weights: list[float]) -> None:
        self.joints = np.asarray(joints, dtype=np.int64)
        self._j = jnp.asarray(self.joints, dtype=jnp.int32)
        self._w = jnp.repeat(jnp.asarray(weights, dtype=jnp.float64), 3)

    def linearize_with_fk(
        self, tfs: jax.Array, jv: jax.Array, jw: jax.Array, ref: dict[str, Any]
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        del jw
        p_cur = tfs[self._j, :3, 3]
        p_ref = ref["pos"]
        v_des = self.gain_pos * (p_ref - p_cur).reshape(-1)
        jac = jv[self._j].reshape(-1, jv.shape[-1])
        return jac, v_des, self._w


class _RotTask:
    pos_key = None
    rot_key = "rmat"
    gain_rot = 1.0

    def __init__(self, joints: list[int], weights: list[float]) -> None:
        self.joints = np.asarray(joints, dtype=np.int64)
        self._j = jnp.asarray(self.joints, dtype=jnp.int32)
        self._w = jnp.repeat(jnp.asarray(weights, dtype=jnp.float64), 3)

    def linearize_with_fk(
        self, tfs: jax.Array, jv: jax.Array, jw: jax.Array, ref: dict[str, Any]
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        del jv
        r_cur = tfs[self._j, :3, :3]
        r_ref = ref["rmat"]
        r_err = jnp.einsum("nij,nkj->nik", r_ref, r_cur)
        v_des = (self.gain_rot * _log_so3(r_err)).reshape(-1)
        jac = jw[self._j].reshape(-1, jw.shape[-1])
        return jac, v_des, self._w


class _CappedWrapper:
    """Mimics ``_CappedGainConstraint`` wrapping an inner geometric constraint."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner


def _sole_geometry() -> tuple[np.ndarray, np.ndarray, tuple[tuple[int, int], ...]]:
    """4 sole corner points per foot (heel at x=-0.08, toe at x=+0.12, width +-0.03)."""
    foot_pts = np.array(
        [
            [-0.08, 0.03, 0.0],
            [-0.08, -0.03, 0.0],
            [0.12, 0.03, 0.0],
            [0.12, -0.03, 0.0],
        ],
        dtype=np.float64,
    )
    joint_idx = np.array([9, 9, 9, 9, 13, 13, 13, 13], dtype=np.int64)
    points = np.vstack([foot_pts, foot_pts])
    return joint_idx, points, ((0, 4), (4, 8))


def _make_solver(
    *,
    with_support: bool = True,
    with_pfloor: bool = True,
    wrap_support: bool = False,
    band: float = 0.002,
    tangent_speed: float = 0.01,
    floor_z: float = 0.0,
    extra_constraints: list[Any] | None = None,
) -> tuple[Any, _BipedTestRobot]:
    robot = _BipedTestRobot()
    joint_idx, points, slices = _sole_geometry()
    constraints: list[Any] = [
        JointLimits(
            robot,
            q_min=np.full((8,), -1.5, dtype=np.float64),
            q_max=np.full((8,), 1.5, dtype=np.float64),
        )
    ]
    if with_pfloor:
        constraints.append(PointFloorConstraint(robot, joint_idx, points, margin=floor_z))
    if with_support:
        sup = SupportContactConstraint(
            robot,
            [(joint_idx[a:b], points[a:b]) for a, b in slices],
            side_indices=(0, 1),
            floor_z=floor_z,
            band=band,
            tangent_speed=tangent_speed,
        )
        constraints.append(_CappedWrapper(sup) if wrap_support else sup)
    if extra_constraints:
        constraints.extend(extra_constraints)

    tasks = (
        _PosTask([5, 9, 13], [3.0, 1.5, 1.5]),
        _RotTask([5, 9, 13], [1.0, 0.5, 0.5]),
    )
    ik_solver = SimpleNamespace(
        tasks=tasks,
        constraints=tuple(constraints),
        regularization=1e-3,
        damping=0.0,
        root_smooth_weight=0.0,
        pelvis_index=0,
    )
    solver_wrap = SimpleNamespace(
        retargeter=SimpleNamespace(solver=ik_solver),
        model=SimpleNamespace(robot=robot),
        steps_per_frame=1,
        pelvis_index=0,
        resolved_qp_weights=SimpleNamespace(task_scale=1.0, reference_scale=1.0),
    )
    return solver_wrap, robot


def _make_standing_clip(
    n_frames: int,
    *,
    mode_l: int = 2,
    mode_r: int = 2,
    plant_l: float = 1.0,
    plant_r: float = 1.0,
    contact_l: float = 1.0,
    contact_r: float = 1.0,
    include_support_refs: bool = True,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    robot = _BipedTestRobot()
    q = np.repeat(robot.default_configuration[None, :], n_frames, axis=0)
    pos = np.repeat(
        np.array([[[0.0, 0.0, 0.8], [0.0, 0.1, 0.0], [0.0, -0.1, 0.0]]], dtype=np.float64),
        n_frames,
        axis=0,
    )
    rmat = np.repeat(np.eye(3, dtype=np.float64)[None, None, :, :], n_frames, axis=0)
    rmat = np.repeat(rmat, 3, axis=1)
    frames: dict[str, np.ndarray] = {"pos": pos, "rmat": rmat}
    if include_support_refs:
        frames["support_mode"] = np.repeat(
            np.array([[mode_l, mode_r]], dtype=np.int32), n_frames, axis=0
        )
        frames["plant_w"] = np.repeat(
            np.array([[plant_l, plant_r]], dtype=np.float64), n_frames, axis=0
        )
        frames["contact_w"] = np.repeat(
            np.array([[contact_l, contact_r]], dtype=np.float64), n_frames, axis=0
        )
    return q, frames


# ---------------------------------------------------------------------------
# Focused Phase 7C tests
# ---------------------------------------------------------------------------


def test_support_constraint_recognized_and_fail_closed_preserved() -> None:
    """SupportContactConstraint is recognized (raw or wrapped) without disabling repair."""
    s = WindowRepairSettings(half_window=6, lead=6)
    for wrapped in (False, True):
        solver_wrap, _ = _make_solver(with_support=True, with_pfloor=True, wrap_support=wrapped)
        k = _get_kernels(solver_wrap, s)
        assert k.unsupported_constraints == ()
        assert k.has_support is True
        assert k.support_covered_by_pfloor is True
        assert "support_floor" in k.keys

    # Duplicate SupportContactConstraint still fails closed.
    joint_idx, points, slices = _sole_geometry()
    dup = SupportContactConstraint(
        _BipedTestRobot(), [(joint_idx[a:b], points[a:b]) for a, b in slices]
    )
    solver_dup, _ = _make_solver(with_support=True, extra_constraints=[dup])
    k_dup = _get_kernels(solver_dup, s)
    assert "duplicate:SupportContactConstraint" in k_dup.unsupported_constraints

    # Unknown constraint still fails closed.
    class _MysteryConstraint:
        pass

    solver_unk, _ = _make_solver(with_support=True, extra_constraints=[_MysteryConstraint()])
    k_unk = _get_kernels(solver_unk, s)
    assert "_MysteryConstraint" in k_unk.unsupported_constraints


def test_off_path_unchanged_without_support() -> None:
    """Solvers without SupportContactConstraint keep exact off-path kernel and repair behavior."""
    solver_wrap, _ = _make_solver(with_support=False, with_pfloor=True)
    s = WindowRepairSettings(half_window=6, lead=6, causes="all")
    k = _get_kernels(solver_wrap, s)
    assert k.has_support is False
    assert "support_floor" not in k.keys

    q_sol, frames = _make_standing_clip(35, include_support_refs=False)
    # Inject a pelvis vertical pop while keeping feet on ground.
    q_sol[17, 2] += 0.04
    q_sol[17, 9] -= 0.04
    q_sol[17, 13] -= 0.04

    q_rep, stats = repair_solved_trajectory(solver_wrap, q_sol, frames, fps=30.0, settings=s)
    assert "skipped_reason" not in stats
    assert stats["kept"] >= 1
    assert np.abs(q_rep[17, 2] - 0.8) < np.abs(q_sol[17, 2] - 0.8)


def test_repair_preserves_stable_stance_gap_and_slip_under_conflict() -> None:
    """Window SQP keeps a stance pop repair while holding foot gap <= band and zero added slip."""
    solver_wrap, _ = _make_solver(with_support=True, with_pfloor=True, band=0.002)
    s = WindowRepairSettings(half_window=6, lead=6, causes="constraint")
    q_sol, frames = _make_standing_clip(35)

    # Pelvis pop + compensating leg deltas (feet stay planted at z=0, xy=const in q_sol).
    q_sol[17, 0] += 0.03
    q_sol[17, 2] += 0.04
    q_sol[17, 7] -= 0.03
    q_sol[17, 9] -= 0.04
    q_sol[17, 11] -= 0.03
    q_sol[17, 13] -= 0.04

    # Add an upward ankle-target conflict on left foot (+25 mm) to test the SQP normal upper bound.
    frames["pos"][:, 1, 2] = 0.025

    q_rep, stats = repair_solved_trajectory(solver_wrap, q_sol, frames, fps=30.0, settings=s)
    assert "skipped_reason" not in stats
    assert stats["kept"] >= 1
    assert stats["changed_frames"] > 0

    k = _get_kernels(solver_wrap, s)
    tf_orig = k.link_poses(q_sol)
    tf_rep = k.link_poses(q_rep)
    jp_o, _ = link_jerks(tf_orig[..., :3, 3], tf_orig[..., :3, :3], fps=30.0)
    jp_r, _ = link_jerks(tf_rep[..., :3, 3], tf_rep[..., :3, :3], fps=30.0)
    assert float(jp_r.max()) < float(jp_o.max())

    # Actual per-foot minimum gap stays within band + tolerance and without penetration.
    vals_rep = k.values_np(tf_rep, q=q_rep)
    foot_gaps = k._support_foot_gaps_np(vals_rep["support_floor"])
    assert float(foot_gaps.min()) >= -GUARD_TOL
    assert float(foot_gaps.max()) <= k.support_band + SUPPORT_GAP_TOL

    # Same-material-point XY slip stays within tangent_speed + tolerance.
    _, disp_rep = k._support_step_disp_np(tf_rep)
    max_slip_mps = float(disp_rep.max()) * 30.0
    assert max_slip_mps <= k.support_tangent_speed + SUPPORT_SLIP_TOL_MPS


def test_repair_preserves_swing_liftoff_and_heel_rolling() -> None:
    """Allow swing liftoff while preserving rolling heel stance."""
    solver_wrap, _ = _make_solver(with_support=True, with_pfloor=True)
    s = WindowRepairSettings(half_window=6, lead=6, causes="all")
    # Left foot in heel stance (mode=1), right foot in swing (mode=0).
    q_sol, frames = _make_standing_clip(
        35,
        mode_l=1,
        mode_r=0,
        plant_l=1.0,
        plant_r=0.0,
        contact_l=1.0,
        contact_r=0.0,
    )
    # Pitch left foot backward (negative pitch around Y lifts toe at x=+0.12, heel at x=-0.08 stays
    # on ground when foot origin is raised by 0.08 * sin(|pitch|)).
    t_grid = np.linspace(0.0, 1.0, 35)
    pitch_l = -0.25 + 0.15 * t_grid  # smoothly rolling from -0.25 to -0.10 rad
    q_sol[:, 10] = pitch_l
    q_sol[:, 9] = 0.08 * np.sin(-pitch_l)  # exact heel contact at z = 0.0
    # Right foot swings smoothly at z = 0.15 m with a single-frame pop at frame 17.
    q_sol[:, 13] = 0.15
    frames["pos"][:, 2, 2] = 0.15
    frames["pos"][:, 1, 2] = q_sol[:, 9]
    q_sol[17, 13] += 0.045

    q_rep, stats = repair_solved_trajectory(solver_wrap, q_sol, frames, fps=30.0, settings=s)
    assert "skipped_reason" not in stats
    assert stats["kept"] >= 1

    k = _get_kernels(solver_wrap, s)
    tf_rep = k.link_poses(q_rep)
    vals_rep = k.values_np(tf_rep, q=q_rep)
    foot_gaps = k._support_foot_gaps_np(vals_rep["support_floor"])
    # Swing right foot must stay lifted near 0.15 m (never sucked down to floor).
    assert float(foot_gaps[:, 1].min()) > 0.12
    # Stance left foot heel stays in contact band.
    assert float(foot_gaps[:, 0].max()) <= k.support_band + SUPPORT_GAP_TOL


def test_guard_tapers_allowed_gap_growth_and_releases_swing() -> None:
    """Reject increased gaps beyond the stance band. Permit swing and in-band gaps."""
    solver_wrap, _ = _make_solver(with_support=True, with_pfloor=True, band=0.002)
    s = WindowRepairSettings(half_window=6, lead=6)
    k = _get_kernels(solver_wrap, s)

    q_sol, frames = _make_standing_clip(35)
    # Put a pelvis pop at frame 17 so a clean candidate is strictly smoother.
    q_sol[17, 2] += 0.05
    q_sol[17, 9] -= 0.05
    q_sol[17, 13] -= 0.05
    a, b = 11, 24
    tf_cur = k.link_poses(q_sol)
    base_vals = k.values_np(tf_cur[a:b], q=q_sol[a:b])

    # Baseline smooth candidate (pelvis pop removed, both feet at z=0.0).
    cand_ok, _ = _make_standing_clip(35)
    reason, _ = _guard(k, cand_ok, q_sol, a, b, 30.0, base_vals, s, tf_cur, frames=frames)
    assert reason == ""

    # Lifting left foot to 1.5 mm (within 2 mm band) is accepted.
    cand_in_band = cand_ok.copy()
    cand_in_band[15:20, 9] = 0.0015
    reason, _ = _guard(k, cand_in_band, q_sol, a, b, 30.0, base_vals, s, tf_cur, frames=frames)
    assert reason == ""

    # Lifting left foot to 4.0 mm (outside 2 mm band) during stable stance is rejected.
    cand_float = cand_ok.copy()
    cand_float[17, 9] = 0.004
    reason, _ = _guard(k, cand_float, q_sol, a, b, 30.0, base_vals, s, tf_cur, frames=frames)
    assert reason.startswith("support_gap:")

    # Non-worsened baseline gap (q_sol already at 4.0 mm, cand stays at 4.0 mm) is accepted.
    q_base_hi = q_sol.copy()
    q_base_hi[17, 9] += 0.004
    tf_hi = k.link_poses(q_base_hi)
    base_vals_hi = k.values_np(tf_hi[a:b], q=q_base_hi[a:b])
    reason, _ = _guard(k, cand_float, q_base_hi, a, b, 30.0, base_vals_hi, s, tf_hi, frames=frames)
    assert reason == ""

    # Half confidence or swing allows this small lift at 30 Hz.
    frames_trans = {**frames, "plant_w": np.full_like(frames["plant_w"], 0.5)}
    reason, _ = _guard(k, cand_float, q_sol, a, b, 30.0, base_vals, s, tf_cur, frames=frames_trans)
    assert reason == ""

    # No cliff just below 0.95. Half confidence at higher fps allows a smaller
    # per-frame release, and very weak support still guards against a large pop.
    for confidence, fps, dz in [(0.94, 30.0, 0.004), (0.5, 120.0, 0.004), (0.15, 30.0, 0.035)]:
        weak = {**frames, "plant_w": np.full_like(frames["plant_w"], confidence)}
        pop = cand_ok.copy()
        pop[17, 9] = dz
        reason, _ = _guard(k, pop, q_sol, a, b, fps, base_vals, s, tf_cur, frames=weak)
        assert reason.startswith("support_gap:")

    zero = {**frames, "plant_w": np.zeros_like(frames["plant_w"])}
    reason, _ = _guard(k, cand_float, q_sol, a, b, 30.0, base_vals, s, tf_cur, frames=zero)
    assert reason == ""

    frames_swing = {**frames, "support_mode": np.zeros_like(frames["support_mode"])}
    reason, _ = _guard(k, cand_float, q_sol, a, b, 30.0, base_vals, s, tf_cur, frames=frames_swing)
    assert reason == ""


def test_guard_rejects_same_material_point_slip_including_window_boundary() -> None:
    """Check interior and boundary slip under rolling and released contacts."""
    solver_wrap, _ = _make_solver(with_support=True, with_pfloor=True, tangent_speed=0.01)
    s = WindowRepairSettings(half_window=6, lead=6)
    k = _get_kernels(solver_wrap, s)

    q_sol, frames = _make_standing_clip(35)
    q_sol[17, 2] += 0.05
    q_sol[17, 9] -= 0.05
    q_sol[17, 13] -= 0.05
    a, b = 11, 24
    tf_cur = k.link_poses(q_sol)
    base_vals = k.values_np(tf_cur[a:b], q=q_sol[a:b])

    cand_base, _ = _make_standing_clip(35)

    # 1. Interior slip: +2 mm in one frame (0.06 m/s >> 0.01 m/s) during stable flat stance.
    cand_int = cand_base.copy()
    cand_int[17, 7] += 0.002
    reason, _ = _guard(k, cand_int, q_sol, a, b, 30.0, base_vals, s, tf_cur, frames=frames)
    assert reason.startswith("support_slip:")

    # Shift the entire interval by 2 mm. Only boundary steps slip.
    cand_bnd = cand_base.copy()
    cand_bnd[a:b, 7] += 0.002
    reason, _ = _guard(k, cand_bnd, q_sol, a, b, 30.0, base_vals, s, tf_cur, frames=frames)
    assert reason.startswith("support_slip:")

    # Releasing the XY lock allows slip while the vertical guard remains active.
    frames_no_xy = {**frames, "contact_w": np.zeros_like(frames["contact_w"])}
    reason, _ = _guard(k, cand_bnd, q_sol, a, b, 30.0, base_vals, s, tf_cur, frames=frames_no_xy)
    assert reason == ""

    cand_bnd_float = cand_bnd.copy()
    cand_bnd_float[17, 9] = 0.004
    reason, _ = _guard(
        k, cand_bnd_float, q_sol, a, b, 30.0, base_vals, s, tf_cur, frames=frames_no_xy
    )
    assert reason.startswith("support_gap:")

    # 4. Heel rolling (mode = 1): pivoting around stationary heel so airborne toe moves is accepted.
    q_roll_sol, frames_roll = _make_standing_clip(35, mode_l=1, mode_r=2)
    q_roll_sol[:, 10] = -0.30  # toe lifted ~3.5 cm, heel on ground
    q_roll_sol[:, 9] = 0.08 * np.sin(0.30)
    q_roll_sol[17, 2] += 0.05
    q_roll_sol[17, 9] -= 0.05
    q_roll_sol[17, 13] -= 0.05
    tf_roll = k.link_poses(q_roll_sol)
    bv_roll = k.values_np(tf_roll[a:b], q=q_roll_sol[a:b])

    cand_roll, _ = _make_standing_clip(35, mode_l=1, mode_r=2)
    pitch_seq = np.full((35,), -0.30, dtype=np.float64)
    pitch_seq[a:b] = -0.30 + 0.06 * np.sin(np.linspace(0.0, np.pi, b - a))
    cand_roll[:, 10] = pitch_seq
    # Keep heel local point (-0.08, *, 0) strictly fixed in world X and Z while rolling.
    cand_roll[:, 7] = 0.08 * (np.cos(-pitch_seq) - np.cos(0.30))
    cand_roll[:, 9] = 0.08 * np.sin(-pitch_seq)
    reason, _ = _guard(
        k, cand_roll, q_roll_sol, a, b, 30.0, bv_roll, s, tf_roll, frames=frames_roll
    )
    assert reason == ""


def test_standalone_support_without_pfloor_guards_penetration_and_repairs() -> None:
    """The support guard checks penetration even without separate floor rows."""
    solver_wrap, _ = _make_solver(with_support=True, with_pfloor=False)
    s = WindowRepairSettings(half_window=6, lead=6, causes="constraint")
    k = _get_kernels(solver_wrap, s)
    assert k.has_support is True
    assert k.has_pfloor is False
    assert k.support_covered_by_pfloor is False
    assert k.has_floor is True

    q_sol, frames = _make_standing_clip(35)
    q_sol[17, 2] += 0.04
    q_sol[17, 9] -= 0.04
    q_sol[17, 13] -= 0.04
    a, b = 11, 24
    tf_cur = k.link_poses(q_sol)
    base_vals = k.values_np(tf_cur[a:b], q=q_sol[a:b])

    # Candidate penetrating floor by -3 mm must be rejected by support_floor.
    cand_pen, _ = _make_standing_clip(35)
    cand_pen[17, 9] = -0.003
    reason, _ = _guard(k, cand_pen, q_sol, a, b, 30.0, base_vals, s, tf_cur, frames=frames)
    assert reason.startswith("support_floor:")

    # Full repair succeeds without floor penetration or float.
    q_rep, stats = repair_solved_trajectory(solver_wrap, q_sol, frames, fps=30.0, settings=s)
    assert "skipped_reason" not in stats
    assert stats["kept"] >= 1
    tf_rep = k.link_poses(q_rep)
    vals_rep = k.values_np(tf_rep, q=q_rep)
    assert float(vals_rep["support_floor"].min()) >= -GUARD_TOL
    assert float(k._support_foot_gaps_np(vals_rep["support_floor"]).max()) <= (
        k.support_band + SUPPORT_GAP_TOL
    )


def test_support_upper_bound_uses_exact_min_and_matches_numeric_derivative() -> None:
    """SQP support upper bound uses exact min height & Jacobian, not softmax."""
    solver_wrap, robot = _make_solver(with_support=True, with_pfloor=True, band=0.002)
    s = WindowRepairSettings(half_window=6, lead=6, causes="constraint")
    k = _get_kernels(solver_wrap, s)
    assert k.support is not None

    # Tilt root roll (0.02 rad) and foot pitch (-0.01 rad) for unique strict min vertices.
    q = robot.default_configuration.copy()
    q[3:7] = np.asarray(_rotvec_to_quat(jnp.array([0.02, 0.0, 0.0])), dtype=np.float64)
    q[[10, 14]] = -0.01
    tf0 = np.asarray(robot.joint_to_world_transforms(jnp.asarray(q)), dtype=np.float64)
    pw0 = k._support_points_world_np(tf0[None, k.link_joints])[0]
    q[9] += (0.002 - float(pw0[0:4, 2].min())) / float(np.cos(0.02))
    q[13] += (0.004 - float(pw0[4:8, 2].min())) / float(np.cos(0.02))

    q_j = jnp.asarray(q, dtype=jnp.float64)
    tfs = robot.joint_to_world_transforms(q_j)
    jv, jw = robot._joint_jacobians(tfs)
    ref = {
        "support_mode": jnp.array([2, 2], dtype=jnp.int32),
        "plant_w": jnp.ones((2,), dtype=jnp.float64),
        "contact_w": jnp.ones((2,), dtype=jnp.float64),
    }
    _, _, min_gap, min_jz = k._support_points_and_min_jax(tfs, jv, jw)
    soft_gap, soft_jac, _, _ = k.support.selected_with_fk(tfs, jv, jw, ref)
    min_np = np.asarray(min_gap, dtype=np.float64)
    soft_np = np.asarray(soft_gap, dtype=np.float64)
    assert np.allclose(min_np, [0.002, 0.004], atol=1e-12)
    assert np.all(soft_np > min_np + 1e-4)

    # Exact-min upper RHS is 0 at baseline (feasible at dx=0), whereas softmax RHS is < 0.
    sl_gap = np.maximum(0.0, min_np - k.support_band)
    assert np.allclose((k.support_band + sl_gap) - min_np, 0.0, atol=1e-12)
    assert np.all((k.support_band + sl_gap) - soft_np < -1e-4)

    # Central finite-difference check along a coupled 14-DOF tangent direction.
    v = np.array([0.2, -0.3, 0.4, -0.7, 0.5, 0.1, 0.2, -0.1, 0.3, 1.0, -0.2, 0.1, 0.25, 1.0])
    eps, v_j = 1e-6, jnp.asarray(v, dtype=jnp.float64)
    tfs_p = robot.joint_to_world_transforms(robot.integrate(q_j, v_j, eps))
    tfs_m = robot.joint_to_world_transforms(robot.integrate(q_j, v_j, -eps))
    g_p = k._support_points_and_min_jax(tfs_p, *robot._joint_jacobians(tfs_p))[2]
    g_m = k._support_points_and_min_jax(tfs_m, *robot._joint_jacobians(tfs_m))[2]
    fd = (np.asarray(g_p, dtype=np.float64) - np.asarray(g_m, dtype=np.float64)) / (2.0 * eps)
    assert np.allclose(np.asarray(min_jz, dtype=np.float64) @ v, fd, atol=1e-6)
    assert np.all(np.abs(np.asarray(soft_jac[:, 2, :], dtype=np.float64) @ v - fd) > 5e-3)

    # End-to-end repair with tilted left foot sitting right at band=2 mm at baseline.
    q_sol, frames = _make_standing_clip(35)
    q_sol[:, 10] = -0.01
    q_sol[:, 9] = 0.002 + 0.08 * np.sin(0.01)
    frames["rmat"][:, 1] = np.asarray(_rot_y(jnp.asarray(-0.01)), dtype=np.float64)
    frames["pos"][:, 1, 2] = 0.025
    q_sol[17, [2, 9, 13]] += [0.04, -0.04, -0.04]
    q_rep, stats = repair_solved_trajectory(solver_wrap, q_sol, frames, fps=30.0, settings=s)
    assert "skipped_reason" not in stats
    assert stats["kept"] >= 1
    foot_gaps = k._support_foot_gaps_np(k.values_np(k.link_poses(q_rep), q=q_rep)["support_floor"])
    assert float(foot_gaps.min()) >= -GUARD_TOL
    assert float(foot_gaps.max()) <= k.support_band + SUPPORT_GAP_TOL


def _support_window_inputs(k, q_ref, frames):
    w_len = len(q_ref)
    refs_j = {
        kk: jnp.asarray(v[None], dtype=jnp.float64 if v.dtype.kind == "f" else v.dtype)
        for kk, v in frames.items()
    }
    z1 = jnp.zeros((1, w_len, 1), dtype=jnp.float64)
    z8 = jnp.zeros((1, w_len, 8), dtype=jnp.float64)
    return (
        refs_j,
        jnp.asarray([1.0 / 30.0], dtype=jnp.float64),
        z1,
        z1,
        z8,
        z1,
        z1,
        jnp.full((1, w_len - 1, k.n_act), 1e6, dtype=jnp.float64),
        jnp.full((1, w_len - 1), 1e6, dtype=jnp.float64),
        jnp.arange(k.n_act, dtype=jnp.int32)[None],
        jnp.zeros((1, 1), dtype=jnp.int32),
        z8,
        jnp.zeros((1, w_len, 2), dtype=jnp.float64),
        jnp.full((1, w_len - 1, 8), k.support_tangent_speed / 30.0, dtype=jnp.float64),
        jnp.asarray(q_ref[None], dtype=jnp.float64),
    )


def test_support_tangential_sqp_cost_matches_finite_differences(monkeypatch):
    """Isolate the production support velocity term from all other SQP costs."""
    import elastiqp.jax as eqp

    from hhtools.retarget.frax_backend.window_repair import (
        _SUPPORT_TAN_COST_WEIGHT,
        bspline_basis,
    )

    s = WindowRepairSettings(half_window=6, lead=6, iterations=1)
    k = _get_kernels(_make_solver(with_support=True)[0], s)
    length = 2 * s.half_window + 1 + 2 * s.context
    q, frames = _make_standing_clip(length)
    q[:, 0] += 0.0001 * np.sin(np.arange(length))
    solve = k._build_sqp(length)
    captured = []

    class CapturedError(Exception):
        pass

    def capture(p, g, *args, **kwargs):
        captured.append((np.asarray(p), np.asarray(g)))
        raise CapturedError

    monkeypatch.setattr(eqp, "solve", capture)
    with jax.disable_jit():
        for weight in (0.0, 0.6):
            frames["contact_w"][:] = weight
            inputs = _support_window_inputs(k, q, frames)
            with pytest.raises(CapturedError):
                solve(jnp.asarray(q), *jax.tree.map(lambda x: x[0], inputs))

    (p0, g0), (p1, g1) = captured
    basis = bspline_basis(length - 2 * s.context, s.knot_spacing)
    direction = np.zeros_like(g0)
    direction[:: k.nf + k.n_act] = np.cos(np.arange(basis.shape[1]))
    dx = np.pad(basis @ direction[:: k.nf + k.n_act], s.context)

    def cost(step):
        # Both soles translate exactly along X with the floating base.
        velocity = np.diff(q[:, 0] + step * dx)
        return _SUPPORT_TAN_COST_WEIGHT * k.scale_sq * 0.6**2 * (velocity @ velocity)

    eps = 1e-5
    grad = (cost(eps) - cost(-eps)) / (2 * eps)
    hess = (cost(eps) + cost(-eps) - 2 * cost(0)) / eps**2
    assert (g1 - g0) @ direction == pytest.approx(grad, rel=1e-6)
    assert direction @ (p1 - p0) @ direction == pytest.approx(hess, rel=1e-6)


def test_support_seed_backtracking_retains_feasible_fraction() -> None:
    """Infeasible smoothed seeds backtrack toward q_reference instead of full discard."""
    solver_wrap, _ = _make_solver(with_support=True, with_pfloor=True, band=0.002)
    s = WindowRepairSettings(half_window=6, lead=6, iterations=3)
    k = _get_kernels(solver_wrap, s)
    w_len = 2 * s.half_window + 1 + 2 * s.context
    q_ref, frames = _make_standing_clip(w_len)
    q_ref[8, [2, 9, 13]] += [0.04, -0.04, -0.04]
    tail = _support_window_inputs(k, q_ref, frames)

    def _run(q_seed: np.ndarray) -> tuple[dict[str, np.ndarray], float]:
        args = (jnp.asarray(q_seed[None], dtype=jnp.float64), *tail)
        fn, cs = k.sqp(w_len, args)
        return {kk: np.asarray(vv) for kk, vv in fn(*args).items()}, cs

    q_ok, q_part, q_bad = q_ref.copy(), q_ref.copy(), q_ref.copy()
    q_ok[8, [2, 9, 13]] = [0.80, 0.001, 0.0]  # feasible within 2 mm band -> alpha=1.0
    q_part[8, [2, 9, 13]] = [0.80, 0.006, 0.0]  # feasible at alpha=0.25 (1.5 mm)
    q_bad[8, 9] -= 0.05  # penetrates floor even at alpha=1/64 -> fallback alpha=0.0
    out_ok, _ = _run(q_ok)
    out_part, cs_part = _run(q_part)
    out_bad, cs_bad = _run(q_bad)
    assert cs_part == 0.0
    assert cs_bad == 0.0
    assert np.isclose(float(out_ok["seed_alpha"][0]), 1.0)
    assert np.isclose(float(out_part["seed_alpha"][0]), 0.25)
    assert np.isclose(float(out_bad["seed_alpha"][0]), 0.0)
    assert np.sum(out_part["track0"][0]) < np.sum(out_bad["track0"][0])
    q_out = out_part["q"][0]
    gaps = k._support_foot_gaps_np(k.values_np(k.link_poses(q_out), q=q_out)["support_floor"])
    assert float(gaps.min()) >= -GUARD_TOL
    assert float(gaps.max()) <= k.support_band + SUPPORT_GAP_TOL


def test_ankle_xy_jerk_cost_matches_differences_only_across_same_side_lift(monkeypatch):
    import elastiqp.jax as eqp

    from hhtools.retarget.frax_backend.window_repair import bspline_basis

    solver, _ = _make_solver(with_support=True)
    n = 17
    q, frames = _make_standing_clip(n)
    q[:, 7] += 0.0001 * np.sin(np.arange(n))
    frames["support_mode"][9:, 0] = 0
    frames["support_mode"][:9, 1] = 0  # simultaneous right touchdown
    captured = []

    class CapturedError(Exception):
        pass

    def capture(p, g, *args, **kwargs):
        captured.append((np.asarray(p), np.asarray(g)))
        raise CapturedError

    monkeypatch.setattr(eqp, "solve", capture)
    with jax.disable_jit():
        for weight in (0.0, 12.0):
            settings = WindowRepairSettings(
                half_window=6,
                lead=6,
                iterations=1,
                ankle_jerk_weight=weight,
                ankle_frames=((1, 13, (0.0, 0.0, 0.0)), (0, 9, (0.0, 0.0, 0.03))),
            )
            k = _get_kernels(solver, settings)
            solve = k._build_sqp(n)
            inputs = _support_window_inputs(k, q, frames)
            with pytest.raises(CapturedError):
                solve(jnp.asarray(q), *jax.tree.map(lambda x: x[0], inputs))

    (p0, g0), (p1, g1) = captured
    # A left ankle pitch rotates the fixed 30 mm offset along world X.
    # Include a right foot translation, which must not affect this residual.
    basis = bspline_basis(n - 4, 2)
    direction = np.zeros_like(g0).reshape(-1, k.nv)
    direction[:, 9] = np.cos(np.arange(basis.shape[1]))
    direction[:, 10] = direction[:, 9]
    pitch = np.pad(basis @ direction[:, 9], 2)
    vector = direction.ravel()

    def cost(step):
        x = q[:, 7] + 0.03 * np.sin(step * pitch)
        d3 = np.diff(x, n=3)[6:9]  # stencils containing the edge 8 -> 9
        return 0.5 * 12.0 * k.scale_sq * (d3 @ d3)

    eps = 1e-4
    grad = (cost(eps) - cost(-eps)) / (2 * eps)
    hess = (cost(eps) - 2 * cost(0.0) + cost(-eps)) / eps**2
    assert abs(grad) > 1e-9 and hess > 1e-6
    np.testing.assert_allclose(vector @ (g1 - g0), grad, rtol=1e-5)
    np.testing.assert_allclose(vector @ (p1 - p0) @ vector, hess, rtol=1e-5)


def test_lazy_sqp_skips_successful_retry_and_preserves_batches(monkeypatch):
    solver, _ = _make_solver(with_support=True, with_pfloor=True)
    k = _get_kernels(solver, WindowRepairSettings(lazy_qp=True))
    retries = []

    def retry(v):
        jax.debug.callback(lambda x: retries.append(float(x[0])), v)
        return -v

    def solve(v):
        return {"q": jax.lax.cond(v[0] > 0, lambda x: x, retry, v)}

    monkeypatch.setattr(k, "_build_sqp", lambda length: solve)
    for batch in [[[1.0]], [[-2.0]], [[3.0], [-4.0]]]:
        x = jnp.array(batch)
        fn, _ = k.sqp(1, (x,))
        np.testing.assert_array_equal(fn(x)["q"], np.abs(batch))
        jax.effects_barrier()
        if len(batch) == 1:
            assert retries == ([] if x[0, 0] > 0 else [-2.0])


def test_weak_support_sqp_restricts_lift_before_final_guard() -> None:
    """Match the guard for an already elevated foot, including a change in frame rate."""
    from hhtools.retarget.frax_backend.window_repair import _physical_settings_for_fps

    solver, _ = _make_solver(with_support=True, with_pfloor=True, band=0.002)
    old = WindowRepairSettings(half_window=6, lead=6, iterations=1)
    new = WindowRepairSettings(
        half_window=6,
        lead=6,
        iterations=1,
        weak_support=True,
        lazy_qp=True,
        ankle_jerk_weight=12.0,
        ankle_frames=((0, 9, (0.0, 0.0, 0.0)),),
    )
    assert _physical_settings_for_fps(new, 120).weak_support
    assert _physical_settings_for_fps(new, 120).lazy_qp
    assert _physical_settings_for_fps(new, 120).ankle_frames == new.ankle_frames
    assert _physical_settings_for_fps(new, 120).ankle_jerk_weight == 12.0
    k_old, k_new = _get_kernels(solver, old), _get_kernels(solver, new)
    assert k_old is not k_new
    n = 2 * old.half_window + 1 + 2 * old.context
    q, frames = _make_standing_clip(n)
    q[8, 9] = 0.010
    frames["plant_w"][8, 0] = 0.5
    seed = q.copy()
    seed[8, 9] += 0.008

    def run(k, fps):
        tail = list(_support_window_inputs(k, q, frames))
        tail[1] = jnp.array([1.0 / fps], dtype=jnp.float64)
        tail[-3] = tail[-3].at[0, 8, 0].set(0.010 - k.support_band)
        args = (jnp.asarray(seed[None]), *tail)
        fn, _ = k.sqp(n, args)
        result = fn(*args)
        return float(result["seed_alpha"][0]), np.asarray(result["q"][0])

    assert run(k_old, 30)[0] == 1.0
    for fps, expected in [(30, 0.5), (60, 0.25)]:
        alpha, out = run(k_new, fps)
        assert alpha == expected
        gaps = k_new._support_foot_gaps_np(
            k_new.values_np(k_new.link_poses(out), q=out)["support_floor"]
        )
        allowed = SUPPORT_GAP_TOL + (1.0 - 0.5 / 0.95) * k_new.support.release_speed / fps
        assert gaps[8, 0] <= 0.010 + allowed + 1e-9
    frames["support_mode"][8, 0] = 0
    assert run(k_new, 30)[0] == 1.0


def test_support_guard_joint_jerk_nonregression_and_noise_tolerance() -> None:
    """Support guard rejects joint-space jerk regressions while tolerating small noise."""
    s = WindowRepairSettings(half_window=6, lead=6)
    k = _get_kernels(_make_solver(with_support=True, with_pfloor=True)[0], s)
    k_off = _get_kernels(_make_solver(with_support=False, with_pfloor=True)[0], s)
    a, b = 11, 24
    q_sol, frames = _make_standing_clip(35, mode_r=0, plant_r=0.0, contact_r=0.0)
    q_sol[:, 13] = 0.15
    q_sol[17, 2] += 0.05
    tf_cur = k.link_poses(q_sol)
    bv = k.values_np(tf_cur[a:b], q=q_sol[a:b])
    bv_off = k_off.values_np(tf_cur[a:b], q=q_sol[a:b])
    cand_clean = q_sol.copy()
    cand_clean[17, 2] = 0.8
    alt = np.where(np.arange(9) % 2 == 0, 1.0, -1.0)

    cand_noise, cand_jagged = cand_clean.copy(), cand_clean.copy()
    cand_noise[13:22, 14] = 1e-4 * alt
    cand_jagged[13:22, 14] = 0.02 * alt
    assert _guard(k, cand_noise, q_sol, a, b, 30.0, bv, s, tf_cur, frames=frames)[0] == ""
    assert _guard(k, cand_jagged, q_sol, a, b, 30.0, bv, s, tf_cur, frames=frames)[0].startswith(
        "joint_jerk:p95:"
    )
    assert _guard(k_off, cand_jagged, q_sol, a, b, 30.0, bv_off, s, tf_cur)[0] == ""

    q_nz = q_sol.copy()
    q_nz[13:22, 14] = 0.005 * alt
    tf_nz = k.link_poses(q_nz)
    bv_nz = k.values_np(tf_nz[a:b], q=q_nz[a:b])
    cand_tol, cand_reg = cand_clean.copy(), cand_clean.copy()
    cand_tol[13:22, 14], cand_reg[13:22, 14] = 0.00505 * alt, 0.007 * alt
    assert _guard(k, cand_tol, q_nz, a, b, 30.0, bv_nz, s, tf_nz, frames=frames)[0] == ""
    assert _guard(k, cand_reg, q_nz, a, b, 30.0, bv_nz, s, tf_nz, frames=frames)[0].startswith(
        "joint_jerk:p95:"
    )


def test_detect_support_does_not_force_unrelated_or_natural_motion() -> None:
    """Support detection ignores natural motion, inactive bands, and uncoupled limb pops."""
    s = WindowRepairSettings(half_window=6, lead=6, causes="constraint", near_mm=5.0)
    k = _get_kernels(_make_solver(with_support=True, with_pfloor=True, band=0.002)[0], s)

    # 1. Natural fast swing matching target during stable stance triggers no pops.
    q_nat, fr_nat = _make_standing_clip(35, mode_r=0, plant_r=0.0, contact_r=0.0)
    q_nat[:, 13] = fr_nat["pos"][:, 2, 2] = 0.15
    q_nat[17, 13] += 0.05
    fr_nat["pos"][17, 2, 2] += 0.05
    st_nat = _ClipState(k, s, q_nat, fr_nat, fps=30.0)
    assert st_nat.support_stable_any is not None
    assert bool(st_nat.support_stable_any.all())
    assert len(_detect(k, s, q_nat, st_nat, 30.0, 0, 35)[0]) == 0

    # 2. Stable stance well inside a wide band (neither floor nor upper bound near, zero slip).
    k_wide = _get_kernels(_make_solver(with_support=True, with_pfloor=True, band=0.080)[0], s)
    q_mid, fr_mid = _make_standing_clip(35)
    q_mid[:, 9] = q_mid[:, 13] = fr_mid["pos"][:, 1, 2] = fr_mid["pos"][:, 2, 2] = 0.020
    q_mid[17, 13] += 0.04
    st_mid = _ClipState(k_wide, s, q_mid, fr_mid, fps=30.0)
    assert float(st_mid.jp.max()) >= s.detect_mps3
    assert len(_detect(k_wide, s, q_mid, st_mid, 30.0, 0, 35)[0]) == 0

    # 3. Active left stance upper bound triggers for left-leg pop, not uncoupled right-swing pop.
    q_unrel, fr_unrel = _make_standing_clip(35, mode_r=0, plant_r=0.0, contact_r=0.0)
    q_unrel[:, 9] = fr_unrel["pos"][:, 1, 2] = 0.015
    q_unrel[:, 13] = fr_unrel["pos"][:, 2, 2] = 0.20
    q_unrel[17, 13] += 0.04
    st_unrel = _ClipState(k, s, q_unrel, fr_unrel, fps=30.0)
    assert float(st_unrel.jp.max()) >= s.detect_mps3
    assert len(_detect(k, s, q_unrel, st_unrel, 30.0, 0, 35)[0]) == 0

    q_coupled = q_unrel.copy()
    q_coupled[17, 13] = 0.20
    q_coupled[17, 9] += 0.04
    st_coupled = _ClipState(k, s, q_coupled, fr_unrel, fps=30.0)
    assert 17 in _detect(k, s, q_coupled, st_coupled, 30.0, 0, 35)[0]
