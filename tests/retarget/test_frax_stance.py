# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for Phase 2 stance contact detection, target locking, and NoSlipTask."""

from __future__ import annotations

import numpy as np
import pytest

from hhtools.retarget.frax_backend.solvers import resolve_emr_qp_weights
from hhtools.retarget.frax_backend.stance import (
    contact_weights,
    detect_foot_contact_modes,
    detect_foot_contacts,
    estimate_robot_hip_leg_reach,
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


def test_declared_floor_datum_preserves_airborne_flight():
    """Astra P1-3 (R1 & R2): airborne ankles/toes (+0.65m and +0.12m) get zero stance."""
    n = 30
    ankle = np.zeros((n, 2, 3), dtype=np.float64)
    ankle[:, :, 2] = 0.65
    modes = detect_foot_contact_modes(ankle, fps=30.0, floor_z=0.0)
    assert not modes.any_contact.any()
    assert not modes.ankle_contact.any()

    # Astra R2 P1-3: grounded foot (ankle=0.06, toe=0.02) raised +0.12 m above floor_z=0.0.
    ankle_low = np.zeros((n, 2, 3), dtype=np.float64)
    toe_low = np.zeros((n, 2, 3), dtype=np.float64)
    ankle_low[:, :, 2] = 0.06 + 0.12
    toe_low[:, :, 2] = 0.02 + 0.12
    modes_12cm = detect_foot_contact_modes(ankle_low, fps=30.0, toe_pos=toe_low, floor_z=0.0)
    assert not modes_12cm.any_contact.any()
    assert not modes_12cm.ankle_contact.any()
    assert modes_12cm.toe_contact is not None and not modes_12cm.toe_contact.any()

    # Astra R2 P1-1: one NaN ankle sample inside a bridged stance never poisons neighbor frames.
    targets = np.zeros((20, 3, 7), dtype=np.float64)
    targets[:, 0, 2] = 0.85  # pelvis
    targets[:, 1, :3] = [0.20, 0.10, 0.06]  # left ankle
    targets[:, 2, :3] = [0.20, -0.10, 0.06]  # right ankle
    targets[10, 1, 0] = np.nan
    contacts = np.ones((20, 2), dtype=bool)
    locked, reach_w = lock_stance_targets(
        targets,
        foot_indices=(1, 2),
        pelvis_index=0,
        contacts=contacts,
        fps=30.0,
        max_leg_reach=(0.95, 0.95),
        return_reach_weights=True,
    )
    valid_idx = [t for t in range(20) if t != 10]
    assert np.all(np.isfinite(locked[valid_idx, 1, :2]))
    assert np.allclose(locked[valid_idx, 1, 0], 0.20, atol=1e-12)
    assert np.isnan(locked[10, 1, 0])
    assert reach_w[10, 0] == pytest.approx(0.0)
    assert np.all(reach_w[valid_idx, 0] > 0.99)


def test_fps_invariant_gap_merge_and_min_stance_across_30_60_120_hz():
    """Astra P1-9: a 66.7ms swing stays unmerged at 30, 60, and 120 Hz under max_gap_s=0.05."""
    for fps in (30.0, 60.0, 120.0):
        # 1.0 s clip; swing gap from t=0.40s to t=0.4667s (duration = 66.7 ms > 50 ms).
        n = int(round(1.0 * fps))
        ankle = np.zeros((n, 2, 3), dtype=np.float64)
        ankle[:, :, 2] = 0.08
        g0 = int(round(0.40 * fps))
        gap_frames = int(round((2.0 / 30.0) * fps))  # 2 @ 30Hz, 4 @ 60Hz, 8 @ 120Hz
        ankle[g0 : g0 + gap_frames, 0, 2] = 0.25
        # Short 33.3ms gap (1 @ 30Hz, 2 @ 60Hz, 4 @ 120Hz) <= 50ms MUST bridge at all fps.
        short_gap = int(round((1.0 / 30.0) * fps))
        ankle[g0 : g0 + short_gap, 1, 2] = 0.25

        mask = detect_foot_contacts(ankle, fps=fps, max_gap_s=0.05, min_stance_s=0.06)
        assert not mask[g0 : g0 + gap_frames, 0].all(), f"66.7ms gap wrongly merged at {fps} Hz"
        assert mask[:, 1].all(), f"33.3ms gap failed to bridge at {fps} Hz"

    # Single-frame static pose policy (n == 1) and contact_weights edge cases.
    one_low = np.array([[[0.0, 0.1, 0.05], [0.0, -0.1, 0.05]]], dtype=np.float64)
    assert detect_foot_contacts(one_low, fps=30.0, floor_z=0.0).all()
    one_high = np.array([[[0.0, 0.1, 0.65], [0.0, -0.1, 0.65]]], dtype=np.float64)
    assert not detect_foot_contacts(one_high, fps=30.0, floor_z=0.0).any()

    # contact_weights: n=1, no-stance, single-frame internal stance, short < ramp.
    assert np.all(contact_weights(np.array([[True, False]]), fps=30.0) == np.array([[1.0, 0.0]]))
    assert np.all(contact_weights(np.zeros((10, 2), dtype=bool), fps=30.0) == 0.0)
    short_c = np.zeros((12, 2), dtype=bool)
    short_c[5, 0] = True  # single-frame internal stance
    short_c[4:7, 1] = True  # 3-frame internal stance shorter than 2*ramp
    w_short = contact_weights(short_c, fps=30.0, fade_s=0.10)
    assert 0.0 < w_short[5, 0] <= 1.0
    assert w_short[5, 1] > w_short[4, 1] and w_short[4, 1] == pytest.approx(w_short[6, 1])


def test_toe_only_support_separation_short_c2_product_and_hip_reach():
    """Astra P1-4, P1-9, P2-reach & Opus P2-2: toe-off releases ankle lock; hip reach attenuates."""
    fps = 30.0
    n = 40
    ankle = np.zeros((n, 2, 3), dtype=np.float64)
    toe = np.zeros((n, 2, 3), dtype=np.float64)
    ankle[:, :, 2] = 0.08
    toe[:, :, 2] = 0.01
    # Frames 15..28: left heel lifts (ankle rises to 0.18m & moves forward), toe stays planted.
    ankle[15:29, 0, 2] = 0.18
    ankle[15:29, 0, 0] = np.linspace(0.0, 0.08, 14)
    modes = detect_foot_contact_modes(ankle, fps=fps, toe_pos=toe, floor_z=0.0)
    assert modes.any_contact[16:28, 0].all()
    assert not modes.ankle_contact[16:28, 0].any()

    # Short internal stance (5 frames < 2 * ramp=4) uses smooth product envelope (no cusp).
    # Layout: 0=pelvis, 1=left_hip, 2=right_hip, 3=left_ankle, 4=right_ankle.
    targets = np.zeros((20, 5, 7), dtype=np.float64)
    targets[:, :, 6] = 1.0
    targets[:, 0, :] = [0.0, 0.0, 0.70, 0.0, 0.0, 0.0, 1.0]
    targets[:, 1, :3] = [0.0, 0.12, 0.65]  # left hip
    targets[:, 2, :3] = [0.0, -0.12, 0.65]  # right hip
    targets[:, 3, :3] = [0.0, 0.12, 0.05]
    # Right foot placed far across midline (+Y = 0.45): dist from right hip is
    # hypot(0.57, 0.60)=0.83 > hip reach 0.72, while dist from pelvis is 0.79 < 0.85.
    targets[:, 4, :3] = [0.0, 0.45, 0.05]
    targets[8:13, 3, 0] = 0.05  # step offset on short 5-frame internal stance
    c_short = np.zeros((20, 2), dtype=bool)
    c_short[8:13, 0] = True
    c_short[:, 1] = True

    locked, reach_w = lock_stance_targets(
        targets,
        foot_indices=(3, 4),
        pelvis_index=0,
        hip_indices=(1, 2),
        contacts=c_short,
        fps=fps,
        max_leg_reach=0.85,
        hip_leg_reach=0.72,
        blend_s=0.12,
        return_reach_weights=True,
    )
    # Right side exceeds hip-centered reach 0.72 -> attenuated completely to 0!
    assert np.all(reach_w[:, 1] == 0.0)
    assert np.allclose(locked[:, 4, :2], targets[:, 4, :2])
    # Short internal envelope is symmetric around midpoint frame 10.
    assert locked[8, 3, 0] == pytest.approx(locked[12, 3, 0], abs=1e-12)
    assert locked[9, 3, 0] == pytest.approx(locked[11, 3, 0], abs=1e-12)


def test_no_slip_plant_zero_on_touching_tilted_foot_and_closed_loop_toe_off(tmp_path):
    """Astra P1-4: tilted foot touching floor at z_min=0 emits zero downward plant velocity."""
    pytest.importorskip("frax")
    pytest.importorskip("jax")
    from hhtools.retarget.frax_backend._jax_env import configure_jax

    configure_jax()
    import jax.numpy as jnp
    from frax.ik import DiffIKSolver, FrameTask

    from hhtools.retarget.frax_backend.constraints import PointFloorConstraint
    from hhtools.retarget.frax_backend.model import build_frax_robot_model
    from tests.retarget.frax_toy_robot import write_toy_robot

    toy = write_toy_robot(tmp_path)
    hip_l, hip_r = estimate_robot_hip_leg_reach(toy)
    assert hip_l is not None and hip_r is not None
    assert hip_l == pytest.approx(0.70, abs=1e-4)  # thigh 0.35 + shin 0.35, excluding pelvis offset

    model = build_frax_robot_model(toy)
    robot = model.robot
    lf_j, lf_T = model.link_frame("left_foot_link")
    rf_j, rf_T = model.link_frame("right_foot_link")
    sole_pts_local = np.array([[-0.08, 0.0, -0.02], [0.12, 0.0, -0.02]], dtype=np.float64)
    lf_pts = sole_pts_local @ lf_T[:3, :3].T + lf_T[:3, 3]
    rf_pts = sole_pts_local @ rf_T[:3, :3].T + rf_T[:3, 3]

    task = make_no_slip_task(
        robot,
        [(np.array([lf_j, lf_j]), lf_pts), (np.array([rf_j, rf_j]), rf_pts)],
        weight=2.0,
        plant_weight=0.8,
        gain_plant=24.0,
        sigma=0.015,
        floor_z=0.0,
    )

    # Pitch robot so toe is EXACTLY at z=0.0 and heel is at z=+15mm (Astra P1-4 probe!).
    q0 = jnp.asarray(robot.default_configuration, dtype=jnp.float64)
    # 0.20 m heel-to-toe distance -> sin(pitch) = 0.015 / 0.20 = 0.075 rad.
    pitch = float(np.arcsin(0.015 / 0.20))
    q_tilt = q0.at[3:7].set(jnp.array([np.cos(pitch / 2), 0.0, np.sin(pitch / 2), 0.0]))
    tfs_tmp = robot.joint_to_world_transforms(q_tilt)
    z_pts = np.einsum("kab,kb->ka", np.asarray(tfs_tmp[[lf_j, lf_j], :3, :3]), lf_pts)[:, 2] + (
        np.asarray(tfs_tmp[[lf_j, lf_j], 2, 3])
    )
    # Shift root Z so lowest support point (toe) sits right at z = 0.0 while heel is ~15 mm above.
    q_touch = q_tilt.at[2].set(float(q_tilt[2]) - float(np.min(z_pts)))
    tfs_touch = robot.joint_to_world_transforms(q_touch)
    z_touch = np.einsum("kab,kb->ka", np.asarray(tfs_touch[[lf_j, lf_j], :3, :3]), lf_pts)[:, 2] + (
        np.asarray(tfs_touch[[lf_j, lf_j], 2, 3])
    )
    assert float(np.min(z_touch)) == pytest.approx(0.0, abs=1e-10)
    assert float(np.max(z_touch)) == pytest.approx(0.015, abs=2e-3)

    ref = {"contact_w": jnp.array([1.0, 0.0]), "plant_w": jnp.array([1.0, 0.0])}
    _, v_des, w = task.linearize(q_touch, ref)
    assert float(v_des[2]) == pytest.approx(0.0, abs=1e-12)
    assert float(w[2]) == pytest.approx(0.0, abs=1e-12)

    # Closed-loop solve: ankle rises slightly for toe-off while PointFloorConstraint + NoSlip run.
    ft = FrameTask(
        robot, [lf_j], gain_pos=30.0, weight_pos=np.array([2.0]), pos_key="pos", rot_key=None
    )
    floor_c = PointFloorConstraint(
        robot,
        joint_idx=np.array([lf_j, lf_j, rf_j, rf_j]),
        points=np.vstack([lf_pts, rf_pts]),
        gain=24.0,
        margin=0.0,
    )
    solver = DiffIKSolver(robot, [ft, task], [floor_c], regularization=0.05)
    ankle_cur = np.asarray(tfs_touch[lf_j, :3, 3])
    tgt_pos = (ankle_cur + np.array([0.01, 0.0, 0.02]))[None, :]
    st = solver.init(q_touch)
    v_sol, _, _ = solver.solve(
        st.q,
        {"pos": tgt_pos, "contact_w": jnp.array([1.0, 0.0]), "plant_w": jnp.array([1.0, 0.0])},
        st.qp_warm_start,
    )
    q_next = robot.integrate(st.q, v_sol, 1.0 / 30.0)
    tfs_next = robot.joint_to_world_transforms(q_next)
    z_next = np.einsum("kab,kb->ka", np.asarray(tfs_next[[lf_j, lf_j], :3, :3]), lf_pts)[:, 2] + (
        np.asarray(tfs_next[[lf_j, lf_j], 2, 3])
    )
    assert float(np.min(z_next)) >= -1e-4  # zero floor penetration!
