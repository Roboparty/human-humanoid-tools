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
    _emr_soft_hinge_batch,
    apply_bone_arm_rotations,
    bone_arm_rotations_for_side,
    compute_dual_arm_rest_basis,
    estimate_dual_arm_rest_basis_from_clip,
    orthonormal_frame,
    resolve_canonical_bone_indices,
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
    rel = r1.T @ r2
    cos_t = (float(np.trace(rel)) - 1.0) * 0.5
    skew = rel - rel.T
    sin_t = 0.5 * math.sqrt(float(skew[2, 1] ** 2 + skew[0, 2] ** 2 + skew[1, 0] ** 2))
    return math.atan2(sin_t, cos_t)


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


def test_forearm_pronation_does_not_corrupt_rest_frame_identity():
    """Astra P1-1: straight rest frame + bent pronated frame preserves frame-0 identity."""
    p_s0 = np.array([0.0, 0.2, 1.4])
    p_e0 = np.array([0.0, 0.5, 1.4])
    p_w0 = np.array([0.0, 0.8, 1.4])
    r_s0 = _rot_axis(np.array([0.3, -0.7, 0.5]), 0.8)
    r_e0 = _rot_axis(np.array([-0.6, 0.4, 0.9]), -1.2)

    hinge = np.array([0.0, 0.0, -1.0])
    r_bend = _rot_axis(hinge, math.radians(60.0))
    v_bent = r_bend @ np.array([0.0, 1.0, 0.0])
    r_pronate = _rot_axis(v_bent, math.radians(90.0))

    ps = np.stack([p_s0, p_s0], axis=0)
    pe = np.stack([p_e0, p_e0], axis=0)
    pw = np.stack([p_w0, p_e0 + r_bend @ (p_w0 - p_e0)], axis=0)
    rs = np.stack([r_s0, r_s0], axis=0)
    re = np.stack([r_e0, r_pronate @ r_bend @ r_e0], axis=0)

    basis = estimate_dual_arm_rest_basis_from_clip(ps, pe, pw, rs, re)
    r_up, r_fo = bone_arm_rotations_for_side(ps, pe, pw, rs, re, basis=basis)

    assert _geodesic_angle_rad(r_up[0], r_s0) < 1e-10
    assert _geodesic_angle_rad(r_fo[0], r_e0) < 1e-10
    # Frame 1 pronation is stripped cleanly while tracking the 60° hinge bend.
    assert _geodesic_angle_rad(r_fo[1], r_bend @ r_e0) < 1e-10


def test_geodesic_blend_has_no_180_antipodal_branch_discontinuity():
    """Astra P1-2: sweeping raw shoulder twist across 180° at alpha=0.5 stays continuous."""
    p_s0 = np.array([0.0, 0.2, 1.4])
    p_e0 = np.array([0.0, 0.5, 1.4])
    p_w0 = np.array([0.0, 0.8, 1.4])
    r_s0 = np.eye(3)
    r_e0 = np.eye(3)
    basis = compute_dual_arm_rest_basis(p_s0, p_e0, p_w0, r_s0, r_e0)

    # Pick bend angle right in the middle of [8°, 22°] so alpha ≈ 0.5.
    bend_rad = math.radians(15.0)
    hinge = np.array([0.0, 0.0, -1.0])
    r_bend = _rot_axis(hinge, bend_rad)
    pw_bent = p_e0 + r_bend @ (p_w0 - p_e0)

    # Sweep raw shoulder twist smoothly across the antipode 180° (179.5° -> 180.5°).
    twist_degs = [179.5, 179.7, 179.9, 180.1, 180.3, 180.5]
    n = len(twist_degs)
    ps = np.tile(p_s0, (n, 1))
    pe = np.tile(p_e0, (n, 1))
    pw = np.tile(pw_bent, (n, 1))
    rs = np.stack(
        [_rot_axis(np.array([0.0, 1.0, 0.0]), math.radians(d)) @ r_s0 for d in twist_degs],
        axis=0,
    )
    re = np.tile(r_bend @ r_e0, (n, 1, 1))

    r_up, r_fo = bone_arm_rotations_for_side(ps, pe, pw, rs, re, basis=basis)
    max_step_up = max(_geodesic_angle_rad(r_up[t], r_up[t - 1]) for t in range(1, n))
    max_step_fo = max(_geodesic_angle_rad(r_fo[t], r_fo[t - 1]) for t in range(1, n))
    assert max_step_up < math.radians(2.0)
    assert max_step_fo < math.radians(2.0)


@pytest.mark.parametrize("bend_deg", [45.0, 50.0, 55.0])
@pytest.mark.parametrize("direction", [-1.0, 1.0])
def test_deep_bend_twist_crossing_antipode_is_continuous(bend_deg, direction):
    """A 0.02° twist across ±π must not flip either arm frame at fixed flexion."""
    ps = np.array([0.0, 0.2, 1.4])
    pe = np.array([0.0, 0.5, 1.4])
    pw = np.array([0.0, 0.8, 1.4])
    basis = compute_dual_arm_rest_basis(ps, pe, pw, np.eye(3), np.eye(3))
    bend = _rot_axis(np.array([0.0, 0.0, -1.0]), math.radians(bend_deg))
    twist = 180.0 + direction * np.array([-0.03, -0.01, 0.01, 0.0, -0.01, 0.01, 0.03])
    rs = np.stack([_rot_axis(np.array([0.0, 1.0, 0.0]), math.radians(d)) for d in twist])
    n = len(twist)
    upper, fore = bone_arm_rotations_for_side(
        np.tile(ps, (n, 1)),
        np.tile(pe, (n, 1)),
        np.tile(pe + bend @ (pw - pe), (n, 1)),
        rs,
        np.tile(bend, (n, 1, 1)),
        basis=basis,
    )
    for frames in (upper, fore):
        assert max(
            _geodesic_angle_rad(prev, cur)
            for prev, cur in zip(frames[:-1], frames[1:], strict=True)
        ) < math.radians(0.1)


@pytest.mark.parametrize("reset_bend", [20.0, 80.0])
def test_deep_bend_arc_resets_and_mirrors_at_trust_boundary(reset_bend):
    """Cross the nearest-plane trust boundary, then start a separate opposite arc."""
    # The two arcs start on different sides of the ±π cut. An unwrap over
    # the whole clip would carry a full turn through the intervening frame.
    sweep = np.linspace(119.0, 121.0, 41)
    twist = np.deg2rad(np.r_[sweep, 180.0, -sweep])
    bends = np.full_like(twist, 50.0)
    bends[len(sweep)] = reset_bend
    beta = np.deg2rad(bends)
    u = np.tile([1.0, 0.0, 0.0], (len(beta), 1))
    v = np.column_stack([np.cos(beta), np.sin(beta), np.zeros_like(beta)])
    own = np.column_stack([np.zeros_like(twist), np.sin(twist), np.cos(twist)])

    mirror = np.diag([1.0, -1.0, 1.0])
    left = _emr_soft_hinge_batch(u, v, own, tie_sign=1.0)
    right = _emr_soft_hinge_batch(u @ mirror, v @ mirror, -own @ mirror, tie_sign=-1.0)
    for a, b in zip(left[:2], right[:2], strict=True):
        np.testing.assert_allclose(b, -a @ mirror, atol=1e-12)
    for part in (slice(None, len(sweep)), slice(len(sweep) + 1, None)):
        alone = _emr_soft_hinge_batch(u[part], v[part], own[part])
        reverse = _emr_soft_hinge_batch(u[part][::-1], v[part][::-1], own[part][::-1])
        for full, segment, backward in zip(left[:2], alone[:2], reverse[:2], strict=True):
            np.testing.assert_allclose(full[part], segment, atol=1e-12)
            np.testing.assert_allclose(segment, backward[::-1], atol=1e-12)
            assert np.max(np.linalg.norm(np.diff(segment, axis=0), axis=1)) < 0.01


def test_hyperextension_entering_blend_band_stays_continuous():
    """Astra P1-2: hyperextension sweep entering -15° (inside [8°, 22°]) has no 180° jump."""
    p_s0 = np.array([0.0, 0.2, 1.4])
    p_e0 = np.array([0.0, 0.5, 1.4])
    p_w0 = np.array([0.0, 0.8, 1.4])
    r_s0 = np.eye(3)
    r_e0 = _rot_axis(np.array([0.0, 1.0, 0.0]), 0.4)
    basis = compute_dual_arm_rest_basis(p_s0, p_e0, p_w0, r_s0, r_e0)

    angles_deg = np.concatenate([np.linspace(35.0, -18.0, 107), np.linspace(-18.0, 35.0, 107)])
    hinge = np.array([0.0, 0.0, -1.0])
    n = len(angles_deg)
    ps = np.tile(p_s0, (n, 1))
    pe = np.tile(p_e0, (n, 1))
    pw = np.empty((n, 3))
    rs = np.empty((n, 3, 3))
    re = np.empty((n, 3, 3))
    r_twist = _rot_axis(np.array([0.0, 1.0, 0.0]), math.radians(35.0))
    for t, deg in enumerate(angles_deg):
        rb = _rot_axis(hinge, math.radians(float(deg)))
        pw[t] = p_e0 + rb @ (p_w0 - p_e0)
        rs[t] = r_twist @ r_s0
        re[t] = rb @ r_e0

    r_up, r_fo = bone_arm_rotations_for_side(ps, pe, pw, rs, re, basis=basis)
    max_step_up = max(_geodesic_angle_rad(r_up[t], r_up[t - 1]) for t in range(1, n))
    max_step_fo = max(_geodesic_angle_rad(r_fo[t], r_fo[t - 1]) for t in range(1, n))
    assert max_step_up < math.radians(15.0)
    assert max_step_fo < math.radians(15.0)
    # Reversible return to +35° matches exact flexion twist.
    assert _geodesic_angle_rad(r_up[-1], r_up[0]) < 1e-10
    assert _geodesic_angle_rad(r_fo[-1], r_fo[0]) < 1e-10


def test_straight_arm_humerus_rotation_rebend_has_no_180_flip():
    """Opus R2 P1-A: bend 15° -> straight -> rotate humerus 144° -> re-bend 60°."""
    p_s0 = np.array([0.0, 0.2, 1.4])
    p_e0 = np.array([0.0, 0.5, 1.4])
    p_w0 = np.array([0.0, 0.8, 1.4])
    r_s0 = np.eye(3)
    r_e0 = _rot_axis(np.array([0.0, 1.0, 0.0]), 0.4)
    basis = compute_dual_arm_rest_basis(p_s0, p_e0, p_w0, r_s0, r_e0)
    hinge0 = np.array([0.0, 0.0, -1.0])

    seq_bend = list(np.linspace(15.0, 0.0, 16)) + [0.0] * 20 + list(np.linspace(0.0, 60.0, 31))
    seq_rot = [0.0] * 16 + list(np.linspace(0.0, 144.0, 20)) + [144.0] * 31
    n = len(seq_bend)
    ps = np.tile(p_s0, (n, 1))
    pe = np.tile(p_e0, (n, 1))
    pw = np.empty((n, 3))
    rs = np.empty((n, 3, 3))
    re = np.empty((n, 3, 3))
    for t, (b_deg, r_deg) in enumerate(zip(seq_bend, seq_rot, strict=True)):
        r_hum = _rot_axis(np.array([0.0, 1.0, 0.0]), math.radians(float(r_deg)))
        r_b = _rot_axis(r_hum @ hinge0, math.radians(float(b_deg)))
        pw[t] = p_e0 + r_b @ (p_w0 - p_e0)
        rs[t] = r_hum @ r_s0
        re[t] = r_b @ r_hum @ r_e0

    r_up, r_fo = bone_arm_rotations_for_side(ps, pe, pw, rs, re, basis=basis)
    max_step_up = max(_geodesic_angle_rad(r_up[t], r_up[t - 1]) for t in range(1, n))
    max_step_fo = max(_geodesic_angle_rad(r_fo[t], r_fo[t - 1]) for t in range(1, n))
    assert max_step_up < math.radians(10.0)
    assert max_step_fo < math.radians(10.0)
    r_hum_end = _rot_axis(np.array([0.0, 1.0, 0.0]), math.radians(144.0))
    r_b_end = _rot_axis(r_hum_end @ hinge0, math.radians(60.0))
    assert _geodesic_angle_rad(r_up[-1], r_hum_end @ r_s0) < 1e-10
    assert _geodesic_angle_rad(r_fo[-1], r_b_end @ r_hum_end @ r_e0) < 1e-10


def test_mild_hyperextension_to_deep_flexion_sweep_has_no_180_jump():
    """Astra R2 P1-2: planar -12° -> +60° sweep in 1° steps has zero 180° snap."""
    p_s0 = np.array([0.0, 0.2, 1.4])
    p_e0 = np.array([0.0, 0.5, 1.4])
    p_w0 = np.array([0.0, 0.8, 1.4])
    r_s0 = np.eye(3)
    r_e0 = _rot_axis(np.array([0.0, 1.0, 0.0]), 0.4)
    basis = compute_dual_arm_rest_basis(p_s0, p_e0, p_w0, r_s0, r_e0)
    hinge = np.array([0.0, 0.0, -1.0])

    angles_deg = np.arange(-12.0, 61.0, 1.0)
    n = len(angles_deg)
    ps = np.tile(p_s0, (n, 1))
    pe = np.tile(p_e0, (n, 1))
    pw = np.empty((n, 3))
    rs = np.tile(r_s0, (n, 1, 1))
    re = np.empty((n, 3, 3))
    for t, deg in enumerate(angles_deg):
        rb = _rot_axis(hinge, math.radians(float(deg)))
        pw[t] = p_e0 + rb @ (p_w0 - p_e0)
        re[t] = rb @ r_e0

    r_up, r_fo = bone_arm_rotations_for_side(ps, pe, pw, rs, re, basis=basis)
    max_step_up = max(_geodesic_angle_rad(r_up[t], r_up[t - 1]) for t in range(1, n))
    max_step_fo = max(_geodesic_angle_rad(r_fo[t], r_fo[t - 1]) for t in range(1, n))
    assert max_step_up < math.radians(20.0)
    assert max_step_fo < math.radians(20.0)
    # Above +22° (including +34° -> +35° and +60°), output matches exact flexion.
    assert _geodesic_angle_rad(r_up[-1], r_s0) < 1e-10
    assert _geodesic_angle_rad(r_fo[-1], _rot_axis(hinge, math.radians(60.0)) @ r_e0) < 1e-10


@pytest.mark.parametrize("raw_err_deg", [110.0, 150.0])
def test_noisy_raw_twist_in_blend_band_never_latches_180_sign(raw_err_deg: float):
    """Opus P1-1: 110°/150° raw shoulder error at 15° bend cannot latch -1 sign at 90° bend."""
    p_s0 = np.array([0.0, 0.2, 1.4])
    p_e0 = np.array([0.0, 0.5, 1.4])
    p_w0 = np.array([0.0, 0.8, 1.4])
    r_s0 = np.eye(3)
    r_e0 = _rot_axis(np.array([1.0, 0.2, -0.3]), 0.7)
    basis = compute_dual_arm_rest_basis(p_s0, p_e0, p_w0, r_s0, r_e0)

    hinge = np.array([0.0, 0.0, -1.0])
    angles_deg = [0.0, 15.0, 18.0, 25.0, 45.0, 70.0, 90.0]
    n = len(angles_deg)
    ps = np.tile(p_s0, (n, 1))
    pe = np.tile(p_e0, (n, 1))
    pw = np.empty((n, 3))
    rs = np.empty((n, 3, 3))
    re = np.empty((n, 3, 3))
    for t, deg in enumerate(angles_deg):
        rb = _rot_axis(hinge, math.radians(deg))
        pw[t] = p_e0 + rb @ (p_w0 - p_e0)
        # Inject large raw twist error on early frames (0°–18°), then clean raw data.
        err = raw_err_deg if deg <= 18.0 else 0.0
        rs[t] = _rot_axis(np.array([0.0, 1.0, 0.0]), math.radians(err)) @ r_s0
        re[t] = rb @ r_e0

    r_up, r_fo = bone_arm_rotations_for_side(ps, pe, pw, rs, re, basis=basis)
    rb_final = _rot_axis(hinge, math.radians(90.0))
    assert _geodesic_angle_rad(r_up[-1], r_s0) < 1e-10
    assert _geodesic_angle_rad(r_fo[-1], rb_final @ r_e0) < 1e-10


def test_apply_bone_arm_rotations_preserves_up_axis_and_accepts_rest_pose():
    """up_axis is preserved and calibrated SourceRestPose enforces rest identity."""
    from types import SimpleNamespace

    bones = ["Hips", "Spine2", "LeftArm", "LeftForeArm", "LeftHand"]
    parents = [None, "Hips", "Spine2", "LeftArm", "LeftForeArm"]
    hier = Hierarchy.from_parent_names(bones, parents)

    r_ls0 = _rot_axis(np.array([0.4, 0.9, -0.2]), 0.7)
    r_le0 = _rot_axis(np.array([-0.5, 0.3, 0.8]), -1.1)
    rest_pos = np.array(
        [
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.4],
            [0.0, 0.2, 1.4],
            [0.0, 0.5, 1.4],
            [0.0, 0.8, 1.4],
        ],
        dtype=np.float32,
    )
    rest_q = Q.identity(len(bones), dtype=np.float32)
    rest_q[2] = Q.from_matrix(r_ls0)
    rest_q[3] = Q.from_matrix(r_le0)
    rest_pose = SimpleNamespace(bone_names=tuple(bones), positions=rest_pos, quaternions=rest_q)

    # Frame 0 is already bent & pronated; frame 1 returns to rest_pose.
    hinge = np.array([0.0, 0.0, -1.0])
    rb = _rot_axis(hinge, math.radians(65.0))
    v_bent = rb @ np.array([0.0, 1.0, 0.0])
    r_pron = _rot_axis(v_bent, math.radians(90.0))

    pos = np.stack([rest_pos.copy(), rest_pos.copy()], axis=0)
    pos[0, 4] = pos[0, 3] + (rb @ np.array([0.0, 0.3, 0.0])).astype(np.float32)
    quats = np.stack([rest_q.copy(), rest_q.copy()], axis=0)
    quats[0, 3] = Q.from_matrix(r_pron @ rb @ r_le0)

    motion = Motion(
        name="yup_test",
        hierarchy=hier,
        positions=pos,
        quaternions=quats,
        framerate=30.0,
        up_axis="Y",
    )
    out = apply_bone_arm_rotations(motion, rest_pose=rest_pose)
    assert out.up_axis == "Y"
    # Frame 1 equals calibrated rest_pose -> exact rest identity despite frame 0 pronation.
    assert abs(float(np.dot(out.quaternions[1, 2], rest_q[2]))) > 1.0 - 1e-6
    assert abs(float(np.dot(out.quaternions[1, 3], rest_q[3]))) > 1.0 - 1e-6


def test_resolve_canonical_bone_indices_matches_scaler_precedence():
    """Exact canonical wins over alias; explicit override authoritative; toe takes last."""
    bones = ("LeftArm", "left_shoulder", "LeftToeBase", "LeftToe")
    resolved = resolve_canonical_bone_indices(bones)
    assert resolved["left_shoulder"] == 1  # exact canonical wins over alias
    assert resolved["left_foot"] == 3  # last toe row wins

    # Explicit partial override is authoritative (does not silently re-alias unmapped bones).
    explicit = resolve_canonical_bone_indices(
        ("LeftArm", "CustomShoulder"),
        source_to_canonical={"CustomShoulder": "left_shoulder"},
    )
    assert explicit["left_shoulder"] == 1
    assert "LeftArm" in explicit and explicit["LeftArm"] == 0
