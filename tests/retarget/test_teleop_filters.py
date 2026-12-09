# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit and user-scenario tests for strict-causal teleop filters & jump gating."""

from __future__ import annotations

import math
import sys

import numpy as np
import pytest

from hhtools.retarget.teleop.filters import (
    JumpGateConfig,
    OneEuroConfig,
    OneEuroFilter,
    PoseStreamConditioner,
    SE3Filter,
    SE3FilterConfig,
    normalize_quat_xyzw,
    quat_geodesic_angle,
    quat_mul_xyzw,
    quat_rotate_vec_xyzw,
    quat_slerp_xyzw,
    quat_to_rotmat_xyzw,
    rotmat_to_quat_xyzw,
)


def _axis_angle_quat_xyzw(axis: np.ndarray, angle: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    s = math.sin(0.5 * angle)
    return np.array([a[0] * s, a[1] * s, a[2] * s, math.cos(0.5 * angle)], dtype=np.float64)


def test_teleop_filters_zero_heavy_top_level_imports() -> None:
    """Importing teleop filters must NOT load jax, frax, mujoco, torch, or trimesh."""
    import subprocess

    code = (
        "import sys, hhtools.retarget.teleop, hhtools.retarget.teleop.filters; "
        "heavy = [m for m in ('jax','frax','mujoco','torch','coacd','trimesh','elastiqp') "
        "if m in sys.modules]; assert not heavy, heavy"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr


def test_quaternion_helpers_roundtrip_and_sanitization() -> None:
    q = _axis_angle_quat_xyzw(np.array([0.3, -0.7, 0.6]), 1.23)
    R = quat_to_rotmat_xyzw(q)
    assert np.allclose(R @ R.T, np.eye(3), atol=1e-12)
    assert np.isclose(np.linalg.det(R), 1.0, atol=1e-12)
    q_back = rotmat_to_quat_xyzw(R)
    assert quat_geodesic_angle(q, q_back) < 1e-12
    assert quat_geodesic_angle(q, -q) < 1e-12

    v = np.array([0.4, -1.2, 0.8])
    assert np.allclose(quat_rotate_vec_xyzw(q, v), R @ v, atol=1e-12)

    q_half = quat_slerp_xyzw([0, 0, 0, 1], q, 0.5)
    assert quat_geodesic_angle(quat_mul_xyzw(q_half, q_half), q) < 1e-12

    # Non-finite and zero-norm sanitization never emits NaN.
    for bad in ([np.nan, 0, 0, 1], [0, 0, 0, 0], [np.inf, 0, 0, 0]):
        qn, ok = normalize_quat_xyzw(bad)
        assert not ok
        assert np.allclose(qn, [0, 0, 0, 1])

    # Exact full geodesic angle: 90 deg -> pi/2, 180 deg -> pi (and double-cover -q -> pi).
    id_q = np.array([0.0, 0.0, 0.0, 1.0])
    q_90 = _axis_angle_quat_xyzw(np.array([0.0, 0.0, 1.0]), math.pi / 2.0)
    q_180 = _axis_angle_quat_xyzw(np.array([0.0, 1.0, 0.0]), math.pi)
    assert quat_geodesic_angle(id_q, q_90) == pytest.approx(math.pi / 2.0, abs=1e-12)
    assert quat_geodesic_angle(id_q, q_180) == pytest.approx(math.pi, abs=1e-12)
    assert quat_geodesic_angle(id_q, -q_180) == pytest.approx(math.pi, abs=1e-12)


def test_one_euro_reduces_jitter_tracks_fast_motion_and_is_strictly_causal() -> None:
    """User scenario: stationary hand jitter is damped while fast reach stays responsive."""
    rng = np.random.default_rng(42)
    dt = 1.0 / 60.0
    filt = OneEuroFilter(OneEuroConfig(min_cutoff=1.5, beta=0.3))
    # 1. Stationary noisy signal (sigma=10 mm) -> filtered std must drop sharply.
    raw_static = rng.normal(0.0, 0.01, size=(120, 3))
    out_static = np.array([filt.update(x, dt) for x in raw_static])
    assert np.std(out_static[20:]) < 0.5 * np.std(raw_static[20:])

    # 2. Fast ramp -> adaptive beta strictly reduces lag vs fixed low-pass (beta=0).
    filt_fixed = OneEuroFilter(OneEuroConfig(min_cutoff=1.5, beta=0.0))
    filt_adapt = OneEuroFilter(OneEuroConfig(min_cutoff=1.5, beta=2.5))
    t = np.arange(90) * dt
    ramp = np.stack([0.8 * t, np.zeros_like(t), np.zeros_like(t)], axis=-1)
    out_fixed = np.array([filt_fixed.update(x, dt) for x in ramp])
    out_adapt = np.array([filt_adapt.update(x, dt) for x in ramp])
    lag_fixed = abs(out_fixed[-1, 0] - ramp[-1, 0])
    lag_adapt = abs(out_adapt[-1, 0] - ramp[-1, 0])
    assert lag_adapt < 0.5 * lag_fixed
    assert lag_adapt < 0.04

    # 3. Strict causality: altering frames >= 30 never alters frames < 30 bit-for-bit.
    seq_a = rng.normal(0.0, 0.2, size=(60, 3))
    seq_b = seq_a.copy()
    seq_b[30:] += 50.0
    fa = OneEuroFilter(OneEuroConfig(min_cutoff=2.0, beta=0.1))
    fb = OneEuroFilter(OneEuroConfig(min_cutoff=2.0, beta=0.1))
    oa = np.array([fa.update(x, dt) for x in seq_a])
    ob = np.array([fb.update(x, dt) for x in seq_b])
    assert np.array_equal(oa[:30], ob[:30])

    # 4. NaN injection mid-stream holds last valid state without poisoning future outputs.
    fa.reset()
    v0 = fa.update([1.0, 2.0, 3.0], dt)
    v_nan = fa.update([np.nan, 0.0, 0.0], dt)
    assert np.allclose(v_nan, v0)
    v_next = fa.update([1.01, 2.0, 3.0], dt)
    assert np.all(np.isfinite(v_next))


def test_se3_filter_handles_quaternion_sign_flips_and_variable_dt() -> None:
    """User scenario: VR driver randomly negates quaternion hemisphere at 30..120 Hz."""
    filt = SE3Filter(SE3FilterConfig(rot_min_cutoff=2.0, rot_beta=0.1))
    dts = [1.0 / 30.0, 1.0 / 120.0, 1.0 / 60.0, 1.0 / 90.0]
    axis = np.array([0.0, 0.0, 1.0])
    prev_q = None
    for i in range(80):
        dt = dts[i % len(dts)]
        angle = 0.02 * i
        q = _axis_angle_quat_xyzw(axis, angle)
        if i % 2 == 1:
            q = -q  # hemisphere flip every other frame!
        p, q_out = filt.update([0.01 * i, 0.0, 1.5], q, dt)
        assert np.all(np.isfinite(p)) and np.all(np.isfinite(q_out))
        assert abs(np.linalg.norm(q_out) - 1.0) < 1e-12
        if prev_q is not None:
            # Must NEVER flip 180 deg across adjacent frames.
            assert quat_geodesic_angle(prev_q, q_out) < 0.15
        prev_q = q_out


def test_conditioner_gates_single_spike_reacquires_relocation_and_decays_dropout() -> None:
    """User scenario: tracker teleports 1 frame, then later truly relocates, then drops out."""
    cond = PoseStreamConditioner(
        gate_config=JumpGateConfig(
            max_pos_jump_m=0.20,
            max_linear_speed_mps=4.0,
            reacquire_frames=3,
            reacquire_speed_mps=2.0,
            dropout_hold_s=0.10,
            dropout_decay_s=0.20,
            reentry_ramp_s=0.10,
        )
    )
    dt = 1.0 / 60.0
    id_q = np.array([0.0, 0.0, 0.0, 1.0])

    # 1. Warm baseline at x = 0.0.
    for _ in range(5):
        st = cond.update({"head": ([0.0, 0.0, 1.6], id_q)}, dt)["head"]
        assert st.observed and not st.gated and st.weight_scale == pytest.approx(1.0)

    # 2. Single-frame teleport spike to x = 3.0 m -> MUST be gated and hold x ~= 0.
    st_spike = cond.update({"head": ([3.0, 0.0, 1.6], id_q)}, dt)["head"]
    assert st_spike.gated is True
    assert abs(st_spike.pos[0]) < 0.01

    # Next normal frame at x = 0.01 resumes cleanly.
    st_ok = cond.update({"head": ([0.01, 0.0, 1.6], id_q)}, dt)["head"]
    assert st_ok.gated is False
    assert abs(st_ok.pos[0]) < 0.02

    # 3. Genuine sustained relocation to x = 1.0 m -> gated for first 2 frames, then smoothly
    # re-acquired at bounded slew speed without teleporting in a single frame!
    reacq_seen = False
    prev_x = st_ok.pos[0]
    for step_i in range(45):
        st_rel = cond.update({"head": ([1.0, 0.0, 1.6], id_q)}, dt)["head"]
        if step_i < 2:
            assert st_rel.gated is True
        if st_rel.reacquiring:
            reacq_seen = True
        assert abs(st_rel.pos[0] - prev_x) <= 0.06  # bounded per-frame slew!
        prev_x = st_rel.pos[0]
    assert reacq_seen is True
    assert abs(prev_x - 1.0) < 0.05  # converged cleanly to relocated target!

    # 4. Tracker dropout for 0.40s -> holds weight=1.0 for 0.10s, then decays smoothly to 0.0.
    weights = []
    for _ in range(25):
        st_drop = cond.update({}, dt, expected_trackers=("head",))["head"]
        assert st_drop.dropped is True
        weights.append(st_drop.weight_scale)
    assert weights[0] == pytest.approx(1.0)
    assert weights[-1] == pytest.approx(0.0)
    assert all(weights[i] >= weights[i + 1] - 1e-12 for i in range(len(weights) - 1))

    # 5. Returning far away after long dropout ramps weight AND re-acquires smoothly!
    st_back = cond.update({"head": ([2.5, 0.0, 1.6], id_q)}, dt)["head"]
    assert 0.0 < st_back.weight_scale < 1.0
    assert st_back.gated is True  # does NOT snap 1.5m on frame 1 of wake-up!
    assert abs(st_back.pos[0] - prev_x) < 0.05

    # 6. Non-finite payload rejected without corrupting pose.
    st_bad = cond.update({"head": ([np.nan, 0.0, 1.6], id_q)}, dt)["head"]
    assert st_bad.nonfinite_rejected is True
    assert np.all(np.isfinite(st_bad.pos))


def test_conditioner_rotational_jump_gate_and_bounded_slot_pruning() -> None:
    """Rotational spike gates at physical angle (not half-angle) and rotating IDs stay bounded."""
    dt = 1.0 / 60.0
    id_q = np.array([0.0, 0.0, 0.0, 1.0])
    q_90 = _axis_angle_quat_xyzw(np.array([0.0, 0.0, 1.0]), math.pi / 2.0)

    cond = PoseStreamConditioner(
        gate_config=JumpGateConfig(
            max_rot_jump_rad=1.0,  # pi/2 (~1.57 rad) MUST be gated; pi/4 (~0.785) would pass
            max_angular_speed_rps=15.0,
            dropout_hold_s=0.05,
            dropout_decay_s=0.05,
        ),
        max_slots=32,
    )
    cond.update({"head": ([0.0, 0.0, 1.6], id_q)}, dt)
    st_rot_spike = cond.update({"head": ([0.0, 0.0, 1.6], q_90)}, dt)["head"]
    assert st_rot_spike.gated is True
    assert quat_geodesic_angle(st_rot_spike.quat_xyzw, id_q) < 0.05

    # Stream 150 rotating tracker IDs -> stale decayed slots evicted; table stays <= max_slots.
    for i in range(150):
        cond.update({f"rot_tracker_{i}": ([0.0, 0.0, 1.0], id_q)}, dt)
        assert len(cond._slots) <= 32

    # Previously evicted slot returning later ramps weight smoothly instead of jumping to 1.0.
    assert "rot_tracker_0" not in cond._slots
    st_return = cond.update({"rot_tracker_0": ([0.0, 0.0, 1.0], id_q)}, dt)["rot_tracker_0"]
    assert 0.0 < st_return.weight_scale < 1.0

    # SE3Filter with invalid first quaternion must NOT lock identity; first valid quat initializes.
    se3 = SE3Filter()
    _, q0 = se3.update([0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0], dt)
    assert np.allclose(q0, id_q)
    _, q1 = se3.update([0.0, 0.0, 1.0], q_90, dt)
    assert quat_geodesic_angle(q1, q_90) < 1e-12


def test_conditioner_athletic_speed_no_false_gate_vs_true_teleport() -> None:
    """Fast 30 Hz athletic motion passes with tight defaults while 0.5 m / 90 deg spikes gate."""
    dt = 1.0 / 30.0
    cond = PoseStreamConditioner()  # default SE3FilterConfig + JumpGateConfig (6 m/s, 16 rad/s)
    axis = np.array([0.0, 0.0, 1.0])

    # 1. Single-frame 30 Hz outliers (0.5 m position spike and 90 deg orientation flip) MUST gate.
    id_q = np.array([0.0, 0.0, 0.0, 1.0])
    cond_spike = PoseStreamConditioner()
    cond_spike.update({"pelvis": ([0.0, 0.0, 0.9], id_q)}, dt)
    st_pos_50cm = cond_spike.update({"pelvis": ([0.5, 0.0, 0.9], id_q)}, dt)["pelvis"]
    assert st_pos_50cm.gated is True
    cond_rot = PoseStreamConditioner()
    cond_rot.update({"pelvis": ([0.0, 0.0, 0.9], id_q)}, dt)
    q_90 = _axis_angle_quat_xyzw(axis, math.pi / 2.0)
    st_rot_90 = cond_rot.update({"pelvis": ([0.0, 0.0, 0.9], q_90)}, dt)["pelvis"]
    assert st_rot_90.gated is True

    # 2. Stream 30 frames of continuous 10 m/s sprint foot / punch motion + 20 rad/s spin.
    for i in range(30):
        t = i * dt
        p = np.array([10.0 * t, 0.0, 0.5])
        q = _axis_angle_quat_xyzw(axis, 20.0 * t)
        st = cond.update({"left_ankle": (p, q)}, dt)["left_ankle"]
        assert st.gated is False, f"false jump gate at frame {i}"
        assert st.reacquiring is False, f"false reacquisition at frame {i}"

    # 3. A sudden 1.5 m 1-frame teleport spike MUST still be gated immediately.
    last_pos = st.pos.copy()
    spike_pos = np.array([10.0 * 30 * dt + 1.5, 0.0, 0.5])
    spike_q = _axis_angle_quat_xyzw(axis, 20.0 * 30 * dt)
    st_spike = cond.update({"left_ankle": (spike_pos, spike_q)}, dt)["left_ankle"]
    assert st_spike.gated is True
    assert np.allclose(st_spike.pos, last_pos)

    # 4. Sustained relocation triggers smooth slew with bounded angular step from last_valid_quat.
    prev_q = st_spike.quat_xyzw.copy()
    target_q = _axis_angle_quat_xyzw(axis, 20.0 * 30 * dt + math.pi * 0.75)
    max_dr = cond.gate_config.reacquire_ang_speed_rps * dt
    reacq_seen = False
    for _ in range(20):
        st_rel = cond.update({"left_ankle": (spike_pos, target_q)}, dt)["left_ankle"]
        if st_rel.reacquiring:
            reacq_seen = True
            step_ang = quat_geodesic_angle(prev_q, st_rel.quat_xyzw)
            assert step_ang <= max_dr + 1e-6
        prev_q = st_rel.quat_xyzw.copy()
    assert reacq_seen is True
