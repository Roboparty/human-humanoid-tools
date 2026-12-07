# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for Phase 2 stance contact detection, target locking, and NoSlipTask."""

from __future__ import annotations

import numpy as np
import pytest

from hhtools.retarget.frax_backend.solvers import resolve_emr_qp_weights
from hhtools.retarget.frax_backend.stance import (
    contact_weights,
    detect_foot_contacts,
    lock_stance_targets,
    make_no_slip_task,
)


def test_detect_foot_contacts_hysteresis_gap_merge_and_r2r_ankle_only():
    fps = 30.0
    n = 60
    ankle = np.zeros((n, 2, 3), dtype=np.float64)
    # Left foot: planted on frames 0..59, except 1-frame noise glitch at frame 20 (merged by gap).
    ankle[:, 0, 2] = 0.08
    ankle[20, 0, 2] = 0.20  # 1-frame gap = 0.033s <= max_gap_s=0.05 -> bridged!
    # Right foot: planted 0..19, swings high & fast 20..39, planted 40..59.
    ankle[:, 1, 2] = 0.08
    ankle[20:40, 1, 2] = 0.22
    ankle[20:40, 1, 0] = np.linspace(0.0, 0.5, 20)
    ankle[40:, 1, 0] = 0.5

    mask_r2r = detect_foot_contacts(ankle, fps=fps, toe_pos=None)
    assert mask_r2r.shape == (n, 2)
    assert mask_r2r[:, 0].all()  # 1-frame spike bridged
    assert mask_r2r[:18, 1].all()
    assert not mask_r2r[22:38, 1].any()
    assert mask_r2r[42:, 1].all()

    # Flamingo test: permanently lifted right foot must NOT self-ground!
    flamingo = np.zeros((n, 2, 3), dtype=np.float64)
    flamingo[:, 0, 2] = 0.08
    flamingo[:, 1, 2] = 0.48
    mask_flam = detect_foot_contacts(flamingo, fps=fps)
    assert mask_flam[:, 0].all()
    assert not mask_flam[:, 1].any()

    # H2R ankle+toe: heel lifts during toe-off while toe stays planted -> remains in stance.
    toe = ankle.copy()
    toe[:, :, 2] = 0.01
    toe_off_ankle = np.zeros((n, 2, 3), dtype=np.float64)
    toe_off_ankle[:, :, 2] = 0.08
    toe_off_ankle[20:30, 0, 2] = 0.17  # heel lifted 9 cm while toe stays on z = 0.01
    toe_off_toe = np.zeros((n, 2, 3), dtype=np.float64)
    toe_off_toe[:, :, 2] = 0.01
    mask_h2r = detect_foot_contacts(toe_off_ankle, fps=fps, toe_pos=toe_off_toe)
    assert mask_h2r[20:30, 0].all()


def test_contact_weights_cosine_fade_and_lock_stance_reach_attenuation():
    fps = 30.0
    n = 40
    contacts = np.zeros((n, 2), dtype=bool)
    contacts[10:30, 0] = True
    contacts[:, 1] = True  # planted for entire clip -> stays 1.0 including boundaries

    w = contact_weights(contacts, fps=fps, fade_s=0.10)
    assert np.all(w[:10, 0] == 0.0)
    assert np.all(w[30:, 0] == 0.0)
    assert 0.0 < w[10, 0] < 1.0
    assert w[20, 0] == pytest.approx(1.0)
    assert 0.0 < w[29, 0] < 1.0
    assert np.all(w[:, 1] == 1.0)

    # Lock stance targets: verify XY drift is removed inside reach and released beyond max reach.
    # Layout: 0=pelvis, 1=left_ankle, 2=right_ankle.
    targets = np.zeros((n, 3, 7), dtype=np.float64)
    targets[:, :, 6] = 1.0
    targets[:, 0, 2] = 0.70  # pelvis at z=0.70
    targets[:, 1, 2] = 0.05
    targets[:, 2, 2] = 0.05
    # Left foot drifts 4 cm in X during stance [10..29] while pelvis stays above it (dist=0.65m).
    targets[10:30, 1, 0] = np.linspace(-0.02, 0.02, 20)
    # Right foot anchored at x=0, while pelvis runs away to x=1.2m -> exceeds max_leg_reach=0.80m!
    targets[:, 0, 0] = np.linspace(0.0, 1.2, n)
    targets[:, 2, 0] = np.linspace(0.0, 0.9, n)  # raw right foot follows pelvis

    orig = targets.copy()
    locked_short_reach = lock_stance_targets(
        targets,
        foot_indices=(1, 2),
        pelvis_index=0,
        contacts=contacts,
        fps=fps,
        max_leg_reach=0.80,
        blend_s=0.06,
    )
    # Input must never be mutated.
    assert np.array_equal(targets, orig)
    # Frame 0 (dist=0.65 < 0.736): pulled toward anchor (~0.45). Frame 39 (dist=0.992 > 0.80):
    # reach attenuation MUST release the anchor completely (w_reach == 0)!
    assert locked_short_reach[39, 2, 0] == pytest.approx(targets[39, 2, 0], abs=1e-12)

    # With stationary pelvis within reach, stance drift on left foot is locked to median XY.
    targets_stat = targets.copy()
    targets_stat[:, 0, 0] = 0.0
    locked_stat = lock_stance_targets(
        targets_stat,
        foot_indices=(1, 2),
        pelvis_index=0,
        contacts=contacts,
        fps=fps,
        max_leg_reach=0.90,
        blend_s=0.06,
    )
    anchor_x = float(np.median(targets_stat[10:30, 1, 0]))
    assert np.allclose(locked_stat[15:25, 1, 0], anchor_x, atol=1e-12)
    # Z is untouched by XY stance locking.
    assert np.allclose(locked_stat[:, :, 2], targets_stat[:, :, 2])


def test_no_slip_task_allows_pure_toe_rotation_suppresses_slide_and_is_scale_invariant(tmp_path):
    pytest.importorskip("frax")
    pytest.importorskip("jax")
    from hhtools.retarget.frax_backend._jax_env import configure_jax

    configure_jax()
    import jax.numpy as jnp
    from frax.ik import DiffIKSolver, FrameTask

    from hhtools.retarget.frax_backend.stance import estimate_robot_max_leg_reach
    from tests.retarget.frax_toy_robot import write_toy_robot

    toy = write_toy_robot(tmp_path)
    # Check exact kinematic pelvis-to-ankle leg reach: hip offset + thigh (0.35) + shin (0.35).
    reach_l, reach_r = estimate_robot_max_leg_reach(toy)
    assert reach_l is not None and reach_r is not None
    assert reach_l == pytest.approx(reach_r, abs=1e-6)
    assert reach_l == pytest.approx(np.hypot(0.1, 0.1) + 0.35 + 0.35, abs=1e-4)

    from hhtools.retarget.frax_backend.model import build_frax_robot_model

    model = build_frax_robot_model(toy)
    robot = model.robot

    # Put a 2-point sole (heel at x=-0.08, toe at x=+0.12) on left/right foot links.
    lf_j, lf_T = model.link_frame("left_foot_link")
    rf_j, rf_T = model.link_frame("right_foot_link")
    sole_pts_local = np.array([[-0.08, 0.0, -0.02], [0.12, 0.0, -0.02]], dtype=np.float64)
    lf_pts = sole_pts_local @ lf_T[:3, :3].T + lf_T[:3, 3]
    rf_pts = sole_pts_local @ rf_T[:3, :3].T + rf_T[:3, 3]

    task = make_no_slip_task(
        robot,
        [
            (np.array([lf_j, lf_j]), lf_pts),
            (np.array([rf_j, rf_j]), rf_pts),
        ],
        weight=2.0,
        plant_weight=0.5,
        gain_plant=30.0,
        sigma=0.005,
        floor_z=0.0,
    )

    # 1. Pure rotation about the planted toe vs pure horizontal translation!
    # Tilt the robot slightly forward (pitch around +Y) so the toe is strictly lower than the heel
    # -> softmax weights p_toe -> 1.0, p_heel -> 0.0.
    q0 = jnp.asarray(robot.default_configuration, dtype=jnp.float64)
    # Pitch floating base by +0.35 rad about Y (wxyz quat: cos(a/2), 0, sin(a/2), 0).
    a = 0.35
    q_tilted = q0.at[3:7].set(jnp.array([np.cos(a / 2), 0.0, np.sin(a / 2), 0.0]))
    q_tilted = q_tilted.at[2].set(1.10)  # leg length ~0.82 m -> foot floats ~0.28 m above z=0
    ref = {"contact_w": jnp.array([1.0, 0.0]), "plant_w": jnp.array([1.0, 0.0])}
    J, v_des, w = task.linearize(q_tilted, ref)

    # Extract left-foot XY rows (rows 0:2) and world toe point offset from base origin.
    tfs = robot.joint_to_world_transforms(q_tilted)
    toe_w = tfs[lf_j, :3, :3] @ lf_pts[1] + tfs[lf_j, :3, 3]
    base_p = q_tilted[:3]
    r_base_to_toe = toe_w - base_p

    # Pure world yaw omega_w=(0, 0, 1) about the TOE;
    # frax floating-base angular velocity v[3:6] is in base body frame (R_base^T @ omega_w).
    omega_w = jnp.array([0.0, 0.0, 1.0])
    r_base = tfs[robot.nv_floating - 1, :3, :3]
    v_pivot = jnp.zeros(robot.nv, dtype=jnp.float64)
    v_pivot = v_pivot.at[:3].set(-jnp.cross(omega_w, r_base_to_toe))
    v_pivot = v_pivot.at[3:6].set(r_base.T @ omega_w)

    # Pure horizontal translation vx = 1.0 m/s:
    v_slide = jnp.zeros(robot.nv, dtype=jnp.float64).at[0].set(1.0)

    pivot_res = float(jnp.linalg.norm(w[:2] * (J[:2] @ v_pivot - v_des[:2])))
    slide_res = float(jnp.linalg.norm(w[:2] * (J[:2] @ v_slide - v_des[:2])))
    # Pure toe rotation produces ~0 no-slip cost; horizontal translation is strongly penalized!
    assert pivot_res < 1e-3 * slide_res
    assert slide_res == pytest.approx(2.0, abs=1e-6)

    # 2. Soft floor planting pulls floating foot down (v_des_z < 0) and is 0 on/below floor.
    assert float(v_des[2]) < 0.0  # floating at z ~ 0.5m -> pulls down
    q_low = q_tilted.at[2].set(-0.50)
    _, v_des_low, _ = task.linearize(q_low, ref)
    assert float(v_des_low[2]) == pytest.approx(0.0, abs=1e-12)  # never pushes further underground!

    # 3. Exact Invariant 1 scale invariance: scaling all task weights by alpha in {0.1, 10.0}
    # yields identical QP solution v* to < 1e-10!
    pelvis_j = robot.nv_floating - 1
    base_w_pos = np.array([3.0, 5.0, 5.0])
    gain = 30.0

    def _solve_scaled(alpha: float) -> np.ndarray:
        w_scaled = base_w_pos * alpha
        resolved = resolve_emr_qp_weights(
            w_scaled,
            gain=gain,
            rel_regularization=0.1,
            rel_no_slip=1.5,
            rel_plant=0.4,
        )
        ft = FrameTask(
            robot,
            [pelvis_j, lf_j, rf_j],
            gain_pos=gain,
            weight_pos=w_scaled,
            pos_key="pos",
            rot_key=None,
        )
        ns = make_no_slip_task(
            robot,
            [(np.array([lf_j, lf_j]), lf_pts), (np.array([rf_j, rf_j]), rf_pts)],
            weight=resolved.no_slip_weight,
            plant_weight=resolved.plant_weight,
            gain_plant=gain,
            sigma=0.015,
            floor_z=0.0,
        )
        solver = DiffIKSolver(
            robot,
            [ft, ns],
            regularization=resolved.regularization,
            damping=resolved.damping,
        )
        tfs_q = robot.joint_to_world_transforms(q_tilted)
        tgt_pos = tfs_q[np.array([pelvis_j, lf_j, rf_j]), :3, 3] + np.array([0.05, -0.02, 0.01])
        st = solver.init(q_tilted)
        v_sol, _, _ = solver.solve(
            st.q,
            {"pos": tgt_pos, "contact_w": jnp.array([1.0, 0.5]), "plant_w": jnp.array([1.0, 0.5])},
            st.qp_warm_start,
        )
        return np.asarray(v_sol)

    v1 = _solve_scaled(1.0)
    v_lo = _solve_scaled(0.1)
    v_hi = _solve_scaled(10.0)
    assert np.max(np.abs(v_lo - v1)) < 1e-10
    assert np.max(np.abs(v_hi - v1)) < 1e-10
