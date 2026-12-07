# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for Invariant 4 dual rest-frame elbow-plane arm rotations."""

from __future__ import annotations

import math

import numpy as np
import pytest

from hhtools.core.hierarchy import Hierarchy
from hhtools.core.math import quaternion as Q
from hhtools.core.motion import Motion
from hhtools.retarget.frax_backend.arms import (
    apply_bone_arm_rotations,
    bone_arm_rotations_for_side,
    compute_dual_arm_rest_basis,
    estimate_dual_arm_rest_basis_from_clip,
    orthonormal_frame,
)


def _rot_axis(axis: np.ndarray, angle_rad: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    c = math.cos(angle_rad)
    s = math.sin(angle_rad)
    kx, ky, kz = a
    K = np.array([[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]], dtype=np.float64)
    return np.eye(3) + s * K + (1.0 - c) * (K @ K)


def _geodesic_angle_rad(r1: np.ndarray, r2: np.ndarray) -> float:
    tr = float(np.trace(r1.T @ r2))
    return math.acos(min(max((tr - 1.0) * 0.5, -1.0), 1.0))


def test_dual_rest_frame_identity_with_distinct_shoulder_elbow_axes():
    """Rest-pose identity holds even when shoulder & elbow use distinct local axes."""
    p_s0 = np.array([0.0, 0.2, 1.4])
    p_e0 = np.array([0.0, 0.5, 1.4])  # left arm along +Y
    p_w0 = np.array([0.0, 0.8, 1.4])

    # Deliberately give shoulder and elbow distinct arbitrary local axes (twisted BVH).
    r_s0 = _rot_axis(np.array([1.0, 2.0, -0.5]), 0.83)
    r_e0 = _rot_axis(np.array([-0.3, 0.7, 1.4]), 1.92)

    basis = compute_dual_arm_rest_basis(
        p_s0, p_e0, p_w0, r_s0, r_e0, forward_world_0=np.array([1.0, 0.0, 0.0])
    )
    r_up, r_fo = bone_arm_rotations_for_side(
        p_s0[None], p_e0[None], p_w0[None], r_s0[None], r_e0[None], basis=basis
    )

    assert np.allclose(r_up[0], r_s0, atol=1e-12)
    assert np.allclose(r_fo[0], r_e0, atol=1e-12)
    assert np.allclose(r_up[0].T @ r_up[0], np.eye(3), atol=1e-12)
    assert np.linalg.det(r_up[0]) == pytest.approx(1.0, abs=1e-12)
    assert np.linalg.det(r_fo[0]) == pytest.approx(1.0, abs=1e-12)


def test_elbow_bend_removes_spurious_shoulder_twist_and_tracks_hinge_plane():
    """60° elbow bend aligns shoulder/forearm to true elbow plane despite raw twist."""
    p_s0 = np.array([0.0, 0.2, 1.4])
    p_e0 = np.array([0.0, 0.5, 1.4])
    p_w0 = np.array([0.0, 0.8, 1.4])
    r_s0 = _rot_axis(np.array([0.2, 1.0, -0.4]), 0.6)
    r_e0 = _rot_axis(np.array([-1.0, 0.3, 0.8]), -1.1)

    basis = compute_dual_arm_rest_basis(p_s0, p_e0, p_w0, r_s0, r_e0)

    # Pure hinge bend of 60° around world -Z (bending forearm forward toward +X).
    hinge_world = np.array([0.0, 0.0, -1.0])
    r_bend = _rot_axis(hinge_world, math.radians(60.0))
    p_s = p_s0.copy()
    p_e = p_e0.copy()
    p_w = p_e0 + r_bend @ (p_w0 - p_e0)

    # Inject a huge 70° noisy axial twist error into raw r_shoulder!
    r_noise = _rot_axis(np.array([0.0, 1.0, 0.0]), math.radians(70.0))
    r_s_noisy = r_noise @ r_s0
    r_e_true = r_bend @ r_e0

    r_up, r_fo = bone_arm_rotations_for_side(
        p_s[None], p_e[None], p_w[None], r_s_noisy[None], r_e_true[None], basis=basis
    )
    # Above straight_blend_hi_deg (22°), the noisy axial twist is completely rejected!
    assert _geodesic_angle_rad(r_up[0], r_s0) < 1e-10
    assert _geodesic_angle_rad(r_fo[0], r_e_true) < 1e-10


def test_straight_arm_geodesic_continuity_and_hyperextension_no_180_flip():
    """Sweeping +30° -> 0° -> -6° hyperextension -> +30° stays smooth with zero 180° flip."""
    p_s0 = np.array([0.0, 0.2, 1.4])
    p_e0 = np.array([0.0, 0.5, 1.4])
    p_w0 = np.array([0.0, 0.8, 1.4])
    r_s0 = np.eye(3)
    r_e0 = _rot_axis(np.array([0.0, 1.0, 0.0]), 0.5)  # distinct elbow frame
    basis = compute_dual_arm_rest_basis(p_s0, p_e0, p_w0, r_s0, r_e0)

    # Sweep elbow angle smoothly through 0° and slight hyperextension (-6°), then back.
    angles_deg = np.concatenate(
        [
            np.linspace(35.0, -6.0, 82),
            np.linspace(-6.0, 35.0, 82),
        ]
    )
    hinge = np.array([0.0, 0.0, -1.0])
    n = len(angles_deg)
    ps = np.tile(p_s0, (n, 1))
    pe = np.tile(p_e0, (n, 1))
    pw = np.empty((n, 3))
    rs = np.empty((n, 3, 3))
    re = np.empty((n, 3, 3))
    # Give raw shoulder a modest 40° constant twist offset so fallback != bend plane.
    r_twist = _rot_axis(np.array([0.0, 1.0, 0.0]), math.radians(40.0))
    for t, deg in enumerate(angles_deg):
        rb = _rot_axis(hinge, math.radians(float(deg)))
        pw[t] = p_e0 + rb @ (p_w0 - p_e0)
        rs[t] = r_twist @ r_s0
        re[t] = rb @ r_e0

    r_up, r_fo = bone_arm_rotations_for_side(ps, pe, pw, rs, re, basis=basis)

    # Check every frame is exact SO(3) and frame-to-frame step is smooth (no 180° jump!).
    max_step_up = max(_geodesic_angle_rad(r_up[t], r_up[t - 1]) for t in range(1, n))
    max_step_fo = max(_geodesic_angle_rad(r_fo[t], r_fo[t - 1]) for t in range(1, n))
    assert max_step_up < math.radians(8.0)
    assert max_step_fo < math.radians(8.0)
    for t in range(n):
        assert np.allclose(r_up[t].T @ r_up[t], np.eye(3), atol=1e-11)
        assert np.allclose(r_fo[t].T @ r_fo[t], np.eye(3), atol=1e-11)


def test_clip_basis_estimation_and_apply_bone_arm_rotations_on_motion():
    """apply_bone_arm_rotations works without rest_motion, is immutable, skips pos-only."""
    bones = [
        "Hips",
        "Spine2",
        "LeftArm",
        "LeftForeArm",
        "LeftHand",
        "RightArm",
        "RightForeArm",
        "RightHand",
    ]
    parents = [
        None,
        "Hips",
        "Spine2",
        "LeftArm",
        "LeftForeArm",
        "Spine2",
        "RightArm",
        "RightForeArm",
    ]
    hier = Hierarchy.from_parent_names(bones, parents)

    n = 30
    pos = np.zeros((n, len(bones), 3), dtype=np.float32)
    quats = Q.identity(n, len(bones), dtype=np.float32)

    # Build a synthetic Mixamo/LAFAN-style motion with distinct shoulder/elbow local frames.
    r_ls0 = _rot_axis(np.array([1.0, 0.5, 0.2]), 0.4)
    r_le0 = _rot_axis(np.array([-0.2, 0.8, 0.5]), -0.7)
    r_rs0 = _rot_axis(np.array([0.3, -1.0, 0.2]), -0.5)
    r_re0 = _rot_axis(np.array([0.6, 0.2, -0.8]), 0.9)

    q_ls0 = Q.from_matrix(r_ls0)
    q_rs0 = Q.from_matrix(r_rs0)

    pos[:, 0] = [0.0, 0.0, 1.0]
    pos[:, 1] = [0.0, 0.0, 1.4]
    pos[:, 2] = [0.0, 0.2, 1.4]
    pos[:, 3] = [0.0, 0.5, 1.4]
    pos[:, 5] = [0.0, -0.2, 1.4]
    pos[:, 6] = [0.0, -0.5, 1.4]

    for t in range(n):
        ang = math.radians(10.0 + 70.0 * (t / max(1, n - 1)))
        rb_l = _rot_axis(np.array([0.0, 0.0, -1.0]), ang)
        rb_r = _rot_axis(np.array([0.0, 0.0, 1.0]), ang)
        pos[t, 4] = pos[t, 3] + (rb_l @ np.array([0.0, 0.3, 0.0])).astype(np.float32)
        pos[t, 7] = pos[t, 6] + (rb_r @ np.array([0.0, -0.3, 0.0])).astype(np.float32)
        quats[t, 2] = q_ls0
        quats[t, 3] = Q.from_matrix(rb_l @ r_le0)
        quats[t, 5] = q_rs0
        quats[t, 6] = Q.from_matrix(rb_r @ r_re0)

    motion = Motion(
        name="arm_test", hierarchy=hier, positions=pos, quaternions=quats, framerate=30.0
    )
    orig_q = motion.quaternions.copy()
    out = apply_bone_arm_rotations(motion)

    # Input motion must not be mutated.
    assert np.array_equal(motion.quaternions, orig_q)
    assert out is not motion
    # On clean anatomical flexion, output matches ground-truth shoulder & elbow rotations closely!
    for idx in (2, 3, 5, 6):
        dots = np.abs(np.sum(out.quaternions[:, idx] * orig_q[:, idx], axis=-1))
        assert np.all(dots > 0.9999)

    # Position-only motion (all identity quats) is returned unchanged.
    pos_only = Motion(
        name="pos_only",
        hierarchy=hier,
        positions=pos,
        quaternions=Q.identity(n, len(bones), dtype=np.float32),
        framerate=30.0,
    )
    assert apply_bone_arm_rotations(pos_only) is pos_only

    # Basis estimation helper also handles straight-only clips cleanly without error.
    straight_ps = np.tile([0.0, 0.2, 1.4], (5, 1))
    straight_pe = np.tile([0.0, 0.5, 1.4], (5, 1))
    straight_pw = np.tile([0.0, 0.8, 1.4], (5, 1))
    straight_rs = np.broadcast_to(r_ls0[None], (5, 3, 3))
    straight_re = np.broadcast_to(r_le0[None], (5, 3, 3))
    b_straight = estimate_dual_arm_rest_basis_from_clip(
        straight_ps, straight_pe, straight_pw, straight_rs, straight_re
    )
    r_up_s, r_fo_s = bone_arm_rotations_for_side(
        straight_ps, straight_pe, straight_pw, straight_rs, straight_re, basis=b_straight
    )
    assert np.allclose(r_up_s[0], r_ls0, atol=1e-12)
    assert np.allclose(r_fo_s[0], r_le0, atol=1e-12)

    # orthonormal_frame handles parallel secondary vector without NaN.
    f_deg = orthonormal_frame([0.0, 1.0, 0.0], [0.0, 2.0, 0.0])
    assert np.allclose(f_deg.T @ f_deg, np.eye(3), atol=1e-12)
    assert np.linalg.det(f_deg) == pytest.approx(1.0, abs=1e-12)
