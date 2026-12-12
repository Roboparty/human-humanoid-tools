# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Phase 7B flat-ground SupportContactConstraint."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("frax")
pytest.importorskip("elastiqp")

# isort: off
# Configure FRAX precision before importing JAX.
from hhtools.retarget.frax_backend.support import (  # noqa: E402
    DEFAULT_NORMAL_PENALTY,
    DEFAULT_TANGENT_PENALTY,
    SUPPORT_MODE_FLAT,
    SUPPORT_MODE_HEEL,
    SUPPORT_MODE_SWING,
    SUPPORT_MODE_TOE,
    SUPPORT_MODE_UNKNOWN,
    SupportContactConstraint,
)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from frax.ik import DiffIKSolver, FrameTask, InequalityConstraint  # noqa: E402

from hhtools.retarget.frax_backend.constraints import PointFloorConstraint  # noqa: E402
from hhtools.retarget.frax_backend.model import build_frax_robot_model  # noqa: E402
from hhtools.retarget.frax_backend.solvers import make_accel_smooth_solver  # noqa: E402
from tests.retarget.frax_toy_robot import write_toy_robot  # noqa: E402
# isort: on

# Bottom 4 sole corners of toy_humanoid_urdf's foot box
# (<box size="0.2 0.08 0.04"/> at 0.04 0 -0.04).
SOLE_CORNERS_LOCAL = np.array(
    [
        [-0.06, -0.04, -0.06],  # heel-right
        [-0.06, 0.04, -0.06],  # heel-left
        [0.14, -0.04, -0.06],  # toe-right
        [0.14, 0.04, -0.06],  # toe-left
    ],
    dtype=np.float64,
)


@pytest.fixture(scope="module")
def toy_model(tmp_path_factory):
    toy = write_toy_robot(tmp_path_factory.mktemp("emr_support_robot") / "toy")
    return build_frax_robot_model(toy)


def _feet_support(model) -> list[tuple[np.ndarray, np.ndarray]]:
    lf_j, lf_T = model.link_frame("left_foot_link")
    rf_j, rf_T = model.link_frame("right_foot_link")
    lf_pts = SOLE_CORNERS_LOCAL @ lf_T[:3, :3].T + lf_T[:3, 3]
    rf_pts = SOLE_CORNERS_LOCAL @ rf_T[:3, :3].T + rf_T[:3, 3]
    return [
        (np.full((len(lf_pts),), lf_j, dtype=np.int64), lf_pts),
        (np.full((len(rf_pts),), rf_j, dtype=np.int64), rf_pts),
    ]


def _foot_heights(robot, q: np.ndarray, j_idx: int, pts: np.ndarray) -> np.ndarray:
    tfs = np.asarray(robot.joint_to_world_transforms(jnp.asarray(q, dtype=jnp.float64)))
    return tfs[j_idx, 2, 3] + pts @ tfs[j_idx, 2, :3]


def _foot_centroid_xy(robot, q: np.ndarray, j_idx: int, pts: np.ndarray) -> np.ndarray:
    tfs = np.asarray(robot.joint_to_world_transforms(jnp.asarray(q, dtype=jnp.float64)))
    world = tfs[j_idx, :3, 3] + pts @ tfs[j_idx, :3, :3].T
    return np.mean(world[:, :2], axis=0)


def _grounded_q(model, *, knee_rad: float = 0.0) -> np.ndarray:
    robot = model.robot
    q = np.asarray(robot.default_configuration, dtype=np.float64).copy()
    act_names = list(robot.joint_names[int(robot.nv_floating) :])
    q_off = int(robot.nq_floating)
    if knee_rad != 0.0:
        for side in ("left", "right"):
            q[q_off + act_names.index(f"{side}_hip_pitch_joint")] = -0.5 * knee_rad
            q[q_off + act_names.index(f"{side}_knee_joint")] = knee_rad
            q[q_off + act_names.index(f"{side}_ankle_joint")] = -0.5 * knee_rad
    feet = _feet_support(model)
    min_z = min(
        float(np.min(_foot_heights(robot, q, int(feet[0][0][0]), feet[0][1]))),
        float(np.min(_foot_heights(robot, q, int(feet[1][0][0]), feet[1][1]))),
    )
    q[2] -= min_z
    return q


def test_layout_penalties_fk_sharing_jit_vmap_and_validation(toy_model):
    robot = toy_model.robot
    feet = _feet_support(toy_model)
    scale_sq = 2.5
    con = SupportContactConstraint(
        robot,
        feet,
        side_indices=(0, 1),
        gain=24.0,
        floor_z=0.0,
        scale_sq=scale_sq,
        band=0.002,
        tangent_speed=0.01,
    )

    assert isinstance(con, InequalityConstraint)
    assert con.num_rows == 10
    assert con.num_tangent_rows == 8
    assert con.num_normal_rows == 2
    assert con.tangent_slice == slice(0, 8)
    assert con.normal_slice == slice(8, 10)
    assert con.penalty.shape == (10,)
    assert np.allclose(con.penalty[:8], DEFAULT_TANGENT_PENALTY * scale_sq)
    assert np.allclose(con.penalty[8:], DEFAULT_NORMAL_PENALTY * scale_sq)

    # Window-repair attributes mirror NoSlipTask exactly.
    assert con.joint_idx.shape == (8,)
    assert con.points.shape == (8, 3)
    assert con.slices == ((0, 4), (4, 8))
    assert con.side_indices == (0, 1)

    q = jnp.asarray(_grounded_q(toy_model), dtype=jnp.float64)
    ref = {
        "support_mode": jnp.array([SUPPORT_MODE_FLAT, SUPPORT_MODE_FLAT], dtype=jnp.int32),
        "plant_w": jnp.array([1.0, 0.75], dtype=jnp.float64),
        "contact_w": jnp.array([0.8, 0.5], dtype=jnp.float64),
    }

    tfs = robot.joint_to_world_transforms(q)
    jv, jw = robot._joint_jacobians(tfs)
    g_rows, h_rows = con.rows(q, ref)
    g_fk, h_fk = con.rows_with_fk(tfs, jv, jw, ref)
    assert g_rows.shape == (10, robot.nv)
    assert h_rows.shape == (10,)
    assert np.allclose(np.asarray(g_rows), np.asarray(g_fk), atol=1e-12)
    assert np.allclose(np.asarray(h_rows), np.asarray(h_fk), atol=1e-12)

    # JIT parity for rows and selected_with_fk.
    g_jit, h_jit = jax.jit(con.rows)(q, ref)
    assert np.allclose(np.asarray(g_jit), np.asarray(g_rows), atol=1e-12)
    assert np.allclose(np.asarray(h_jit), np.asarray(h_rows), atol=1e-12)

    gap, jac, w_norm, w_tan = jax.jit(con.selected_with_fk)(tfs, jv, jw, ref)
    assert gap.shape == (2,)
    assert jac.shape == (2, 3, robot.nv)
    assert w_norm.shape == (2,)
    assert w_tan.shape == (2,)
    assert np.allclose(np.asarray(gap), 0.0, atol=1e-10)
    assert np.allclose(np.asarray(w_norm), [1.0, 0.75], atol=1e-12)
    assert np.allclose(np.asarray(w_tan), [0.8, 0.5], atol=1e-12)

    # Window-level vmap usability for SQP.
    t_len = 4
    tfs_b = jnp.broadcast_to(tfs[None], (t_len, *tfs.shape))
    jv_b = jnp.broadcast_to(jv[None], (t_len, *jv.shape))
    jw_b = jnp.broadcast_to(jw[None], (t_len, *jw.shape))
    ref_b = jax.tree.map(lambda x: jnp.broadcast_to(x[None], (t_len, *x.shape)), ref)
    gap_b, jac_b, wn_b, wt_b = jax.jit(jax.vmap(con.selected_with_fk, in_axes=(0, 0, 0, 0)))(
        tfs_b, jv_b, jw_b, ref_b
    )
    assert gap_b.shape == (t_len, 2)
    assert jac_b.shape == (t_len, 2, 3, robot.nv)
    assert wn_b.shape == (t_len, 2)
    assert wt_b.shape == (t_len, 2)
    assert np.all(np.isfinite(np.asarray(jac_b)))

    # Constructor input validation.
    with pytest.raises(ValueError):
        SupportContactConstraint(robot, [], side_indices=(), gain=10.0, floor_z=0.0)
    with pytest.raises(ValueError):
        SupportContactConstraint(robot, feet, side_indices=(0,), gain=10.0, floor_z=0.0)
    with pytest.raises(ValueError):
        SupportContactConstraint(robot, feet, side_indices=(0, 1), gain=0.0, floor_z=0.0)
    with pytest.raises(ValueError):
        SupportContactConstraint(
            robot, feet, side_indices=(0, 1), gain=10.0, floor_z=0.0, scale_sq=0.0
        )
    with pytest.raises(ValueError):
        SupportContactConstraint(
            robot, feet, side_indices=(0, 1), gain=10.0, floor_z=0.0, band=-1e-3
        )
    with pytest.raises(ValueError):
        SupportContactConstraint(
            robot, feet, side_indices=(0, 1), gain=10.0, floor_z=0.0, forward_dirs=[(1.0, 0.0, 0.0)]
        )


def test_missing_fields_and_swing_yield_inert_rows(toy_model):
    robot = toy_model.robot
    feet = _feet_support(toy_model)
    con = SupportContactConstraint(
        robot, feet, side_indices=(0, 1), gain=24.0, floor_z=0.0, dt=1.0 / 30.0
    )
    q_np = _grounded_q(toy_model, knee_rad=0.50)
    q = jnp.asarray(q_np, dtype=jnp.float64)
    tfs = robot.joint_to_world_transforms(q)
    jv, jw = robot._joint_jacobians(tfs)

    inert_refs = [
        {},
        None,
        {"pos": jnp.zeros((1, 3))},
        {"support_mode": jnp.array([SUPPORT_MODE_FLAT, SUPPORT_MODE_FLAT])},
        {"plant_w": jnp.array([1.0, 1.0]), "contact_w": jnp.array([1.0, 1.0])},
        {
            "support_mode": jnp.array([SUPPORT_MODE_SWING, SUPPORT_MODE_SWING]),
            "plant_w": jnp.array([1.0, 1.0]),
            "contact_w": jnp.array([1.0, 1.0]),
        },
        {
            "support_mode": jnp.array([np.nan, -1.0]),
            "plant_w": jnp.array([np.nan, np.inf]),
            "contact_w": jnp.array([np.nan, 1.0]),
        },
    ]
    for ref in inert_refs:
        gap, jac, wn, wt = con.selected_with_fk(tfs, jv, jw, ref)
        g_mat, h_vec = con.rows_with_fk(tfs, jv, jw, ref)
        assert np.all(np.isfinite(np.asarray(gap)))
        assert np.all(np.isfinite(np.asarray(jac)))
        assert np.allclose(np.asarray(wn), 0.0, atol=1e-12)
        assert np.allclose(np.asarray(wt), 0.0, atol=1e-12)
        assert np.allclose(np.asarray(g_mat), 0.0, atol=1e-12)
        assert np.all(np.asarray(h_vec) > 0.0)
        assert float(jnp.maximum(-h_vec, 0.0) @ con.penalty) == pytest.approx(0.0, abs=1e-12)

    # Swing foot must preserve full lift-off freedom while stance foot remains grounded.
    pelvis_j = int(robot.nv_floating) - 1
    lf_j = int(feet[0][0][0])
    rf_j = int(feet[1][0][0])
    task = FrameTask(
        robot,
        [pelvis_j, lf_j, rf_j],
        gain_pos=30.0,
        weight_pos=np.array([3.0, 3.0, 3.0]),
        pos_key="pos",
        rot_key=None,
    )
    floor_c = PointFloorConstraint(
        robot,
        joint_idx=con.joint_idx,
        points=con.points,
        gain=24.0,
        margin=0.0,
    )
    tgt_pos = np.asarray(tfs[np.array([pelvis_j, lf_j, rf_j]), :3, 3]).copy()
    tgt_pos[1, 2] += 0.06  # lift left ankle 6 cm while pelvis & right stay put

    solver_plain = DiffIKSolver(robot, [task], [floor_c], regularization=0.05, solver_tol=1e-8)
    solver_sup = DiffIKSolver(robot, [task], [floor_c, con], regularization=0.05, solver_tol=1e-8)

    # All-swing must match solving without SupportContactConstraint identically.
    ref_all_swing = {
        "pos": jnp.asarray(tgt_pos),
        "support_mode": jnp.array([SUPPORT_MODE_SWING, SUPPORT_MODE_SWING], dtype=jnp.int32),
        "plant_w": jnp.array([0.0, 0.0]),
        "contact_w": jnp.array([0.0, 0.0]),
    }
    st_p = solver_plain.init(q)
    st_s = solver_sup.init(q)
    v_plain, _, _ = solver_plain.solve(st_p.q, ref_all_swing, st_p.qp_warm_start)
    v_swing, _, _ = solver_sup.solve(st_s.q, ref_all_swing, st_s.qp_warm_start)
    assert np.max(np.abs(np.asarray(v_swing) - np.asarray(v_plain))) < 1e-5

    # Left swing + right flat stance: left lifts freely, right stays within contact band.
    ref_mixed = {
        "pos": jnp.asarray(tgt_pos),
        "support_mode": jnp.array([SUPPORT_MODE_SWING, SUPPORT_MODE_FLAT], dtype=jnp.int32),
        "plant_w": jnp.array([0.0, 1.0]),
        "contact_w": jnp.array([0.0, 1.0]),
    }
    v_mix, _, info_mix = solver_sup.solve(st_s.q, ref_mixed, st_s.qp_warm_start)
    assert bool(info_mix.qp_converged)
    q_next = np.asarray(robot.integrate(st_s.q, v_mix, 1.0 / 30.0))
    z_left = _foot_heights(robot, q_next, lf_j, feet[0][1])
    z_right = _foot_heights(robot, q_next, rf_j, feet[1][1])
    assert float(np.min(z_left)) > 0.03
    assert -5e-4 <= float(np.min(z_right)) <= 0.003


def test_side_mapping_single_foot_and_swapped_sides(toy_model):
    robot = toy_model.robot
    feet = _feet_support(toy_model)
    q = jnp.asarray(_grounded_q(toy_model), dtype=jnp.float64)
    tfs = robot.joint_to_world_transforms(q)
    jv, jw = robot._joint_jacobians(tfs)

    # Single available right foot mapped to side index 1.
    con_r = SupportContactConstraint(
        robot,
        [feet[1]],
        side_indices=(1,),
        gain=24.0,
        floor_z=0.0,
        scale_sq=2.0,
    )
    assert con_r.num_rows == 5
    assert con_r.slices == ((0, 4),)
    assert con_r.side_indices == (1,)
    assert np.allclose(con_r.penalty[:4], DEFAULT_TANGENT_PENALTY * 2.0)
    assert np.allclose(con_r.penalty[4:], DEFAULT_NORMAL_PENALTY * 2.0)

    # Left active / right swing -> right-only constraint must be completely inert.
    ref_left_only = {
        "support_mode": jnp.array([SUPPORT_MODE_FLAT, SUPPORT_MODE_SWING], dtype=jnp.int32),
        "plant_w": jnp.array([1.0, 0.0]),
        "contact_w": jnp.array([1.0, 0.0]),
    }
    _, _, wn, wt = con_r.selected_with_fk(tfs, jv, jw, ref_left_only)
    g_in, h_in = con_r.rows_with_fk(tfs, jv, jw, ref_left_only)
    assert np.allclose(np.asarray(wn), [0.0])
    assert np.allclose(np.asarray(wt), [0.0])
    assert np.allclose(np.asarray(g_in), 0.0)
    assert np.all(np.asarray(h_in) > 0.0)

    # Right active with reach-attenuated contact_w=0 -> normal active, tangent inert.
    ref_right_reach = {
        "support_mode": jnp.array([SUPPORT_MODE_SWING, SUPPORT_MODE_FLAT], dtype=jnp.int32),
        "plant_w": jnp.array([0.0, 1.0]),
        "contact_w": jnp.array([0.0, 0.0]),
    }
    _, jac_r, wn_r, wt_r = con_r.selected_with_fk(tfs, jv, jw, ref_right_reach)
    g_rr, h_rr = con_r.rows_with_fk(tfs, jv, jw, ref_right_reach)
    assert np.allclose(np.asarray(wn_r), [1.0])
    assert np.allclose(np.asarray(wt_r), [0.0])
    assert np.allclose(np.asarray(g_rr[:4]), 0.0)
    assert np.allclose(np.asarray(g_rr[4]), np.asarray(jac_r[0, 2]), atol=1e-12)
    assert float(h_rr[4]) == pytest.approx(24.0 * 0.002, abs=1e-6)

    # Swapped side ordering: feet=[right, left], side_indices=(1, 0).
    con_swap = SupportContactConstraint(
        robot,
        [feet[1], feet[0]],
        side_indices=(1, 0),
        gain=24.0,
        floor_z=0.0,
    )
    ref_asym = {
        "support_mode": jnp.array([SUPPORT_MODE_FLAT, SUPPORT_MODE_SWING], dtype=jnp.int32),
        "plant_w": jnp.array([0.9, 0.0]),
        "contact_w": jnp.array([0.6, 0.0]),
    }
    _, _, wn_sw, wt_sw = con_swap.selected_with_fk(tfs, jv, jw, ref_asym)
    assert np.allclose(np.asarray(wn_sw), [0.0, 0.9], atol=1e-12)
    assert np.allclose(np.asarray(wt_sw), [0.0, 0.6], atol=1e-12)


def test_tilt_heel_toe_and_non_x_forward_without_forcing_sole_flat(toy_model):
    robot = toy_model.robot
    feet = _feet_support(toy_model)
    lf_j, lf_T = toy_model.link_frame("left_foot_link")
    q_flat_np = _grounded_q(toy_model)
    q_flat = jnp.asarray(q_flat_np, dtype=jnp.float64)
    tfs_flat = robot.joint_to_world_transforms(q_flat)
    jv_flat, jw_flat = robot._joint_jacobians(tfs_flat)

    # 1. Flat sole with explicit +X forward favors toe vs heel vs centered flat/unknown.
    con_fwd = SupportContactConstraint(
        robot,
        feet,
        side_indices=(0, 1),
        gain=24.0,
        floor_z=0.0,
        forward_dirs=[(1.0, 0.0, 0.0), (1.0, 0.0, 0.0)],
    )

    def _sel_x(mode_code: int):
        ref = {
            "support_mode": jnp.array([mode_code, SUPPORT_MODE_SWING], dtype=jnp.int32),
            "plant_w": jnp.array([1.0, 0.0]),
            "contact_w": jnp.array([1.0, 0.0]),
        }
        gap, jac, wn, wt = con_fwd.selected_with_fk(tfs_flat, jv_flat, jw_flat, ref)
        # At R_base = I, v_z = -rx * wy => rx = -jac[0, 2, 4] relative to base origin.
        rx_world = float(q_flat_np[0]) - float(jac[0, 2, 4])
        return rx_world, float(gap[0]), float(wn[0]), float(wt[0])

    rx_toe, gap_toe, _, wt_toe = _sel_x(SUPPORT_MODE_TOE)
    rx_heel, gap_heel, _, wt_heel = _sel_x(SUPPORT_MODE_HEEL)
    rx_flat, gap_flat, _, wt_flat = _sel_x(SUPPORT_MODE_FLAT)
    rx_unk, gap_unk, _, wt_unk = _sel_x(SUPPORT_MODE_UNKNOWN)

    assert rx_toe > 0.11  # favors +0.14 toe edge
    assert rx_heel < -0.03  # favors -0.06 heel edge
    assert rx_flat == pytest.approx(0.04, abs=0.01)
    assert rx_unk == pytest.approx(0.04, abs=0.01)
    assert max(abs(gap_toe), abs(gap_heel), abs(gap_flat), abs(gap_unk)) < 1e-9
    assert wt_unk < wt_toe <= wt_flat
    assert wt_heel == pytest.approx(wt_toe)

    # 2. Non-+X foot (+Y forward): omitted forward_dirs never assumes +X; explicit +Y works.
    y_sole_local = np.array(
        [
            [-0.04, -0.08, -0.06],
            [0.04, -0.08, -0.06],
            [-0.04, 0.12, -0.06],
            [0.04, 0.12, -0.06],
        ],
        dtype=np.float64,
    )
    y_pts = y_sole_local @ lf_T[:3, :3].T + lf_T[:3, 3]
    y_support = [(np.full((len(y_pts),), lf_j, dtype=np.int64), y_pts)]
    con_no_fwd = SupportContactConstraint(
        robot, y_support, side_indices=(0,), gain=24.0, floor_z=0.0
    )
    con_y_fwd = SupportContactConstraint(
        robot,
        y_support,
        side_indices=(0,),
        gain=24.0,
        floor_z=0.0,
        forward_dirs=[(0.0, 1.0, 0.0)],
    )
    ref_toe = {
        "support_mode": jnp.array([SUPPORT_MODE_TOE, SUPPORT_MODE_SWING], dtype=jnp.int32),
        "plant_w": jnp.array([1.0, 0.0]),
        "contact_w": jnp.array([1.0, 0.0]),
    }
    ref_heel = {
        "support_mode": jnp.array([SUPPORT_MODE_HEEL, SUPPORT_MODE_SWING], dtype=jnp.int32),
        "plant_w": jnp.array([1.0, 0.0]),
        "contact_w": jnp.array([1.0, 0.0]),
    }
    _, jac_nf_toe, _, _ = con_no_fwd.selected_with_fk(tfs_flat, jv_flat, jw_flat, ref_toe)
    _, jac_nf_heel, _, _ = con_no_fwd.selected_with_fk(tfs_flat, jv_flat, jw_flat, ref_heel)
    assert np.allclose(np.asarray(jac_nf_toe), np.asarray(jac_nf_heel), atol=1e-12)

    lf_y0 = float(tfs_flat[lf_j, 1, 3])
    _, jac_yf_toe, _, _ = con_y_fwd.selected_with_fk(tfs_flat, jv_flat, jw_flat, ref_toe)
    _, jac_yf_heel, _, _ = con_y_fwd.selected_with_fk(tfs_flat, jv_flat, jw_flat, ref_heel)
    # At R_base = I, v_z = +ry * wx => p_w_y = q_base_y + jac[0, 2, 3].
    ry_toe = float(q_flat_np[1]) + float(jac_yf_toe[0, 2, 3]) - lf_y0
    ry_heel = float(q_flat_np[1]) + float(jac_yf_heel[0, 2, 3]) - lf_y0
    assert ry_toe > 0.09
    assert ry_heel < -0.05

    # 3. Tilted foot (toe at z=0.0, heel raised +25 mm): even opposite-tilt HEEL selects toe
    # and never forces the sole flat.
    pitch = float(np.arcsin(0.025 / 0.20))
    q_tilt_np = q_flat_np.copy()
    q_tilt_np[3:7] = np.array([np.cos(0.5 * pitch), 0.0, np.sin(0.5 * pitch), 0.0])
    z_raw = _foot_heights(robot, q_tilt_np, lf_j, feet[0][1])
    q_tilt_np[2] -= float(np.min(z_raw))
    z_chk = _foot_heights(robot, q_tilt_np, lf_j, feet[0][1])
    assert float(np.min(z_chk)) == pytest.approx(0.0, abs=1e-10)
    assert float(np.max(z_chk)) == pytest.approx(0.025, abs=2e-3)

    q_tilt = jnp.asarray(q_tilt_np, dtype=jnp.float64)
    tfs_tilt = robot.joint_to_world_transforms(q_tilt)
    jv_tilt, jw_tilt = robot._joint_jacobians(tfs_tilt)
    for m_code in (SUPPORT_MODE_TOE, SUPPORT_MODE_FLAT, SUPPORT_MODE_HEEL, SUPPORT_MODE_UNKNOWN):
        ref_m = {
            "support_mode": jnp.array([m_code, SUPPORT_MODE_SWING], dtype=jnp.int32),
            "plant_w": jnp.array([1.0, 0.0]),
            "contact_w": jnp.array([1.0, 0.0]),
        }
        gap_m, _, _, _ = con_fwd.selected_with_fk(tfs_tilt, jv_tilt, jw_tilt, ref_m)
        assert float(gap_m[0]) < 1e-3

    # Pure pitching roll about the planted toe edge satisfies both tangent and normal rows.
    toe_w = tfs_tilt[lf_j, :3, 3] + tfs_tilt[lf_j, :3, :3] @ jnp.asarray(
        0.5 * (feet[0][1][2] + feet[0][1][3])
    )
    omega_w = jnp.array([0.0, 1.0, 0.0])
    r_base = tfs_tilt[int(robot.nv_floating) - 1, :3, :3]
    v_roll = jnp.zeros(robot.nv, dtype=jnp.float64)
    v_roll = v_roll.at[:3].set(-jnp.cross(omega_w, toe_w - q_tilt[:3]))
    v_roll = v_roll.at[3:6].set(r_base.T @ omega_w)
    g_roll, h_roll = con_fwd.rows_with_fk(tfs_tilt, jv_tilt, jw_tilt, ref_toe)
    assert float(jnp.max(g_roll @ v_roll - h_roll)) <= 1e-4

    # Closed-loop QP step under both TOE and opposite-tilt HEEL preserves heel lift.
    task_hold = FrameTask(
        robot, [lf_j], gain_pos=30.0, weight_pos=np.array([2.0]), pos_key="pos", rot_key=None
    )
    floor_c = PointFloorConstraint(
        robot, joint_idx=con_fwd.joint_idx, points=con_fwd.points, gain=24.0, margin=0.0
    )
    solver = DiffIKSolver(robot, [task_hold], [floor_c, con_fwd], regularization=0.05)
    st = solver.init(q_tilt)
    tgt_lf = (np.asarray(tfs_tilt[lf_j, :3, 3]) + np.array([0.005, 0.0, 0.005]))[None, :]
    for m_code in (SUPPORT_MODE_TOE, SUPPORT_MODE_HEEL):
        v_sol, _, info = solver.solve(
            st.q,
            {
                "pos": jnp.asarray(tgt_lf),
                "support_mode": jnp.array([m_code, SUPPORT_MODE_SWING], dtype=jnp.int32),
                "plant_w": jnp.array([1.0, 0.0]),
                "contact_w": jnp.array([1.0, 0.0]),
            },
            st.qp_warm_start,
        )
        assert bool(info.qp_converged)
        q_step = np.asarray(robot.integrate(st.q, v_sol, 1.0 / 30.0))
        z_step = _foot_heights(robot, q_step, lf_j, feet[0][1])
        assert float(np.min(z_step)) >= -5e-4
        assert float(np.min(z_step)) <= 0.003
        assert float(np.max(z_step)) > 0.020  # raised heel is NOT slammed flat!

    # 4. Nearly vertical foot (~85 deg pitch): finite, NaN-free, picks lowest tip.
    steep = float(np.deg2rad(85.0))
    q_vert_np = q_flat_np.copy()
    q_vert_np[3:7] = np.array([np.cos(0.5 * steep), 0.0, np.sin(0.5 * steep), 0.0])
    q_vert_np[2] -= float(np.min(_foot_heights(robot, q_vert_np, lf_j, feet[0][1])))
    q_vert = jnp.asarray(q_vert_np, dtype=jnp.float64)
    g_v, h_v = con_fwd.rows(q_vert, ref_heel)
    assert np.all(np.isfinite(np.asarray(g_v)))
    assert np.all(np.isfinite(np.asarray(h_v)))


def test_smooth_bounded_transitions_and_dt_consistency(toy_model):
    robot = toy_model.robot
    feet = _feet_support(toy_model)
    con = SupportContactConstraint(
        robot,
        feet,
        side_indices=(0, 1),
        gain=24.0,
        floor_z=0.0,
        band=0.002,
        tangent_speed=0.01,
        max_approach_speed=0.6,
    )

    # Hover 2 cm above the floor: effective bounds must tighten monotonically as w: 0 -> 1.
    q_hover = _grounded_q(toy_model, knee_rad=0.60)
    q_hover[2] += 0.020
    q_j = jnp.asarray(q_hover, dtype=jnp.float64)
    tfs = robot.joint_to_world_transforms(q_j)
    jv, jw = robot._joint_jacobians(tfs)

    eff_norm_bounds: list[float] = []
    eff_tan_bounds: list[float] = []
    for w in (0.2, 0.4, 0.6, 0.8, 1.0):
        ref = {
            "support_mode": jnp.array([SUPPORT_MODE_FLAT, SUPPORT_MODE_SWING], dtype=jnp.int32),
            "plant_w": jnp.array([w, 0.0]),
            "contact_w": jnp.array([w, 0.0]),
        }
        _, h = con.rows_with_fk(tfs, jv, jw, ref)
        eff_norm_bounds.append(float(h[con.normal_slice][0]) / w)
        eff_tan_bounds.append(float(h[0]) / w)

    assert all(a > b for a, b in zip(eff_norm_bounds[:-1], eff_norm_bounds[1:], strict=True))
    assert all(a > b for a, b in zip(eff_tan_bounds[:-1], eff_tan_bounds[1:], strict=True))
    assert eff_norm_bounds[0] == pytest.approx(0.2 * 24.0 * (0.002 - 0.020), abs=1e-6)
    assert eff_tan_bounds[0] == pytest.approx(0.01 + 0.8 * 0.25)
    assert eff_norm_bounds[-1] == pytest.approx(24.0 * (0.002 - 0.020), abs=1e-6)
    assert eff_tan_bounds[-1] == pytest.approx(0.01, abs=1e-12)

    # Large hover (15 cm): requested downward approach is bounded by max_approach_speed.
    q_high = _grounded_q(toy_model)
    q_high[2] += 0.15
    ref_full = {
        "support_mode": jnp.array([SUPPORT_MODE_FLAT, SUPPORT_MODE_FLAT], dtype=jnp.int32),
        "plant_w": jnp.array([1.0, 1.0]),
        "contact_w": jnp.array([1.0, 1.0]),
    }
    _, h_high = con.rows(jnp.asarray(q_high, dtype=jnp.float64), ref_full)
    assert float(h_high[con.normal_slice][0]) == pytest.approx(-0.6, abs=1e-12)

    # A weak stance may lift off near the surface but still requests descent
    # from a visible gap. Its effective bound stays finite as confidence fades.
    for w in (0.2, 0.04, 1e-5):
        weak = {**ref_full, "plant_w": jnp.full(2, w)}
        _, h_far = con.rows(jnp.asarray(q_high), weak)
        _, h_near = con.rows(jnp.asarray(_grounded_q(toy_model)), weak)
        assert float(h_far[-1]) / w == pytest.approx(-0.60 * w)
        assert 0.15 < float(h_near[-1]) / w <= con.release_speed

    # dt consistency: 30/60/120 Hz share identical physical gain (24 s^-1); 15 Hz caps at 0.8/dt=12.
    q_15mm = _grounded_q(toy_model)
    q_15mm[2] += 0.015
    q_15mm_j = jnp.asarray(q_15mm, dtype=jnp.float64)
    rhs_by_fps: dict[float, float] = {}
    for fps in (15.0, 30.0, 60.0, 120.0):
        c_fps = SupportContactConstraint(
            robot, feet, side_indices=(0, 1), gain=24.0, floor_z=0.0, dt=1.0 / fps
        )
        _, h_fps = c_fps.rows(q_15mm_j, ref_full)
        rhs_by_fps[fps] = float(h_fps[c_fps.normal_slice][0])

    assert rhs_by_fps[30.0] == pytest.approx(24.0 * (0.002 - 0.015), abs=1e-6)
    assert rhs_by_fps[60.0] == pytest.approx(rhs_by_fps[30.0], abs=1e-12)
    assert rhs_by_fps[120.0] == pytest.approx(rhs_by_fps[30.0], abs=1e-12)
    assert rhs_by_fps[15.0] == pytest.approx(12.0 * (0.002 - 0.015), abs=1e-6)

    # Dynamic ref["dt"] obeys the same stability cap.
    _, h_dyn15 = con.rows(q_15mm_j, {**ref_full, "dt": jnp.asarray(1.0 / 15.0)})
    assert float(h_dyn15[con.normal_slice][0]) == pytest.approx(rhs_by_fps[15.0], abs=1e-6)

    # Closed-loop settling over 0.15 s from 2 cm hover at 30 Hz and 120 Hz.
    pelvis_j = int(robot.nv_floating) - 1
    lf_j = int(feet[0][0][0])
    rf_j = int(feet[1][0][0])
    task = FrameTask(
        robot,
        [pelvis_j, lf_j, rf_j],
        gain_pos=30.0,
        weight_pos=np.array([2.0, 2.0, 2.0]),
        pos_key="pos",
        rot_key=None,
    )
    floor_c = PointFloorConstraint(
        robot, joint_idx=con.joint_idx, points=con.points, gain=24.0, margin=0.0
    )
    hover_pos = np.asarray(tfs[np.array([pelvis_j, lf_j, rf_j]), :3, 3])
    for fps, n_steps in ((30.0, 5), (120.0, 18)):
        dt = 1.0 / fps
        c_fps = SupportContactConstraint(
            robot, feet, side_indices=(0, 1), gain=24.0, floor_z=0.0, dt=dt
        )
        solver = DiffIKSolver(robot, [task], [floor_c, c_fps], regularization=0.05)
        st = solver.init(q_j)
        ref_step = {**ref_full, "pos": jnp.asarray(hover_pos)}
        for _ in range(n_steps):
            st, _, info = solver.step(st, ref_step, dt)
            assert bool(info.qp_converged)
        q_end = np.asarray(st.q)
        z_l = _foot_heights(robot, q_end, lf_j, feet[0][1])
        z_r = _foot_heights(robot, q_end, rf_j, feet[1][1])
        assert -5e-4 <= float(np.min(z_l)) <= 0.0035
        assert -5e-4 <= float(np.min(z_r)) <= 0.0035


def test_upward_ankle_conflict_scale_invariance_and_floor_compatibility(toy_model):
    robot = toy_model.robot
    feet = _feet_support(toy_model)
    pelvis_j = int(robot.nv_floating) - 1
    lf_j = int(feet[0][0][0])
    rf_j = int(feet[1][0][0])
    dt = 1.0 / 30.0

    q0_np = _grounded_q(toy_model, knee_rad=0.50)
    q0 = jnp.asarray(q0_np, dtype=jnp.float64)
    tfs0 = robot.joint_to_world_transforms(q0)
    xy0_left = _foot_centroid_xy(robot, q0_np, lf_j, feet[0][1])

    # Pull left ankle UP +5 cm and forward +4 cm while left foot is in flat stance.
    tgt_conflict = np.asarray(tfs0[np.array([pelvis_j, lf_j, rf_j]), :3, 3]).copy()
    tgt_conflict[1, 0] += 0.04
    tgt_conflict[1, 2] += 0.05

    task = FrameTask(
        robot,
        [pelvis_j, lf_j, rf_j],
        gain_pos=30.0,
        weight_pos=np.array([3.0, 3.0, 3.0]),
        pos_key="pos",
        rot_key=None,
    )
    floor_c = PointFloorConstraint(
        robot,
        joint_idx=np.concatenate([feet[0][0], feet[1][0]]),
        points=np.vstack([feet[0][1], feet[1][1]]),
        gain=24.0,
        margin=0.0,
    )
    sup_c = SupportContactConstraint(
        robot,
        feet,
        side_indices=(0, 1),
        gain=24.0,
        floor_z=0.0,
        scale_sq=1.0,
        band=0.002,
        tangent_speed=0.01,
        dt=dt,
    )
    ref_full = {
        "pos": jnp.asarray(tgt_conflict),
        "support_mode": jnp.array([SUPPORT_MODE_FLAT, SUPPORT_MODE_FLAT], dtype=jnp.int32),
        "plant_w": jnp.array([1.0, 1.0]),
        "contact_w": jnp.array([1.0, 1.0]),
    }

    # Baseline without SupportContactConstraint lifts the foot off the floor.
    solver_base = DiffIKSolver(robot, [task], [floor_c], regularization=0.1, solver_tol=1e-6)
    st_b = solver_base.init(q0)
    v_base, _, _ = solver_base.solve(st_b.q, ref_full, st_b.qp_warm_start)
    q_base = np.asarray(robot.integrate(st_b.q, v_base, dt))
    assert float(np.min(_foot_heights(robot, q_base, lf_j, feet[0][1]))) > 0.02

    # With SupportContactConstraint: DiffIKSolver and FK-sharing AccelSmoothSolver agree exactly,
    # holding the foot grounded within band and suppressing horizontal slip.
    solver_diff = DiffIKSolver(robot, [task], [floor_c, sup_c], regularization=0.1, solver_tol=1e-6)
    solver_fk = make_accel_smooth_solver(
        robot, [task], [floor_c, sup_c], regularization=0.1, solver_tol=1e-6
    )
    st_d = solver_diff.init(q0)
    st_f = solver_fk.init(q0)
    v_diff, _, info_d = solver_diff.solve(st_d.q, ref_full, st_d.qp_warm_start)
    v_fk, _, info_f = solver_fk.solve(st_f.q, ref_full, st_f.qp_warm_start)
    assert bool(info_d.qp_converged) and bool(info_f.qp_converged)
    assert np.max(np.abs(np.asarray(v_fk) - np.asarray(v_diff))) < 1e-9

    q_sup = np.asarray(robot.integrate(st_d.q, v_diff, dt))
    z_sup = _foot_heights(robot, q_sup, lf_j, feet[0][1])
    xy_sup = _foot_centroid_xy(robot, q_sup, lf_j, feet[0][1])
    slide_locked = float(np.linalg.norm(xy_sup - xy0_left))
    assert -5e-4 <= float(np.min(z_sup)) <= 0.003
    assert slide_locked <= 0.002

    # Reach attenuation (plant_w=1, contact_w=0): keeps vertical ground contact while releasing XY.
    ref_reach = {
        **ref_full,
        "plant_w": jnp.array([1.0, 1.0]),
        "contact_w": jnp.array([0.0, 1.0]),
    }
    v_reach, _, info_r = solver_diff.solve(st_d.q, ref_reach, st_d.qp_warm_start)
    assert bool(info_r.qp_converged)
    q_reach = np.asarray(robot.integrate(st_d.q, v_reach, dt))
    z_reach = _foot_heights(robot, q_reach, lf_j, feet[0][1])
    xy_reach = _foot_centroid_xy(robot, q_reach, lf_j, feet[0][1])
    slide_free = float(np.linalg.norm(xy_reach - xy0_left))
    assert -5e-4 <= float(np.min(z_reach)) <= 0.003
    assert slide_free > 0.01

    # Floor compatibility when starting slightly below z = 0 (-6 mm): lower & upper bounds stay
    # jointly feasible and the step lifts the foot back out of penetration.
    q_pen_np = q0_np.copy()
    q_pen_np[2] -= 0.006
    q_pen = jnp.asarray(q_pen_np, dtype=jnp.float64)
    st_pen = solver_diff.init(q_pen)
    v_pen, _, info_pen = solver_diff.solve(st_pen.q, ref_full, st_pen.qp_warm_start)
    assert bool(info_pen.qp_converged)
    q_pen_next = np.asarray(robot.integrate(st_pen.q, v_pen, dt))
    z_pen_next = float(np.min(_foot_heights(robot, q_pen_next, lf_j, feet[0][1])))
    assert z_pen_next > -0.0025

    # Exact Invariant 1 scale invariance: multiplying task weights by alpha and scale_sq by alpha^2.
    def _solve_scaled(alpha: float) -> np.ndarray:
        a2 = alpha * alpha
        t_s = FrameTask(
            robot,
            [pelvis_j, lf_j, rf_j],
            gain_pos=30.0,
            weight_pos=np.array([3.0, 3.0, 3.0]) * alpha,
            pos_key="pos",
            rot_key=None,
        )
        fl_s = PointFloorConstraint(
            robot,
            joint_idx=sup_c.joint_idx,
            points=sup_c.points,
            gain=24.0,
            penalty=1e6 * a2,
            margin=0.0,
        )
        su_s = SupportContactConstraint(
            robot,
            feet,
            side_indices=(0, 1),
            gain=24.0,
            floor_z=0.0,
            scale_sq=a2,
            band=0.002,
            tangent_speed=0.01,
            dt=dt,
        )
        s = DiffIKSolver(robot, [t_s], [fl_s, su_s], regularization=0.1 * a2, solver_tol=1e-8)
        st_s = s.init(q0)
        v_s, _, _ = s.solve(st_s.q, ref_full, st_s.qp_warm_start)
        return np.asarray(v_s)

    v1 = _solve_scaled(1.0)
    assert np.max(np.abs(_solve_scaled(0.2) - v1)) < 1e-5
    assert np.max(np.abs(_solve_scaled(5.0) - v1)) < 1e-5


def test_terrain_contact_uses_tread_top_and_local_basis(toy_model):
    """A split-level sole has one valid tread, not an interpolated stair height."""
    con = SupportContactConstraint(
        toy_model.robot,
        [(np.array([0, 0]), [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]])],
        side_indices=(1,),
        terrain=True,
        gain=24.0,
        floor_z=0.001,
    )
    tf = jnp.eye(4)[None].at[0, 2, 3].set(0.206)
    jv = jnp.eye(3)[None]
    jw = jnp.zeros_like(jv)
    ref = {
        "plant_w": jnp.asarray([0.0, 1.0]),
        "contact_w": jnp.asarray([0.0, 1.0]),
        "support_mode": jnp.asarray([0, 2]),
        "sole_target_normal": jnp.asarray([[0.0, 0.0, 1.0], [-0.6, 0.0, 0.8]]),
        "terrain": {
            "origin": jnp.zeros(2),
            "inv_dx": jnp.array(10.0),
            "heights": jnp.array([[0.0], [0.2]]),
            "floor_z": jnp.array(0.0),
        },
    }
    selected = jax.jit(con.selected_with_fk)
    gap, jac, wn, wt = selected(tf, jv, jw, ref)
    np.testing.assert_allclose(gap, [0.005 * 0.8], atol=1e-10)
    np.testing.assert_allclose(jac[0, 2], ref["sole_target_normal"][1], atol=1e-10)
    np.testing.assert_allclose(jac[0] @ jac[0].T, np.eye(3), atol=1e-10)
    assert float(wn[0]) == float(wt[0]) == 1.0
    # A whole foot outside the grid must never be snapped to a clamped edge cell.
    outside = tf.at[0, 0, 3].set(-1.0)
    g, h = jax.jit(con.rows_with_fk)(outside, jv, jw, ref)
    assert np.isfinite(h).all() and np.all(h >= 0.0)
    assert np.allclose(g, 0.0)


def test_substep_speed_budget_and_initial_contact(toy_model):
    from hhtools.retarget.frax_backend.solvers import _initial_contact_ref

    q = _grounded_q(toy_model)
    q[2] += 0.15
    ref = {
        "support_mode": jnp.array([SUPPORT_MODE_FLAT, SUPPORT_MODE_SWING]),
        "plant_w": jnp.ones(2),
        "contact_w": jnp.ones(2),
        "support_tangent_w": jnp.ones(2),
    }
    for k in (1, 2, 4):
        con = SupportContactConstraint(
            toy_model.robot,
            _feet_support(toy_model),
            steps_per_frame=k,
            contact_key="support_tangent_w",
            gain=24.0,
        )
        _, h = con.rows(jnp.asarray(q), ref)
        assert float(h[0]) * k == pytest.approx(0.01)
        assert float(h[-2]) * k == pytest.approx(-0.60)
        assert float(h[-1]) * k == pytest.approx(0.25)
        init = _initial_contact_ref(ref)
        g_init, h_init = con.rows(jnp.asarray(q), init)
        assert not np.any(g_init[:8])
        assert np.any(g_init[-2]) and h_init[-2] < 0
        assert not np.any(init["contact_w"])
        assert np.all(ref["contact_w"])
    with pytest.raises(ValueError, match="steps_per_frame"):
        SupportContactConstraint(toy_model.robot, _feet_support(toy_model), steps_per_frame=0)
