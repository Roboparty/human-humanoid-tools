"""Unit tests for banded Cholesky Gauss-Newton smoother & gated CBF projection (Phase 3)."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from hhtools.retarget.frax_backend.smoother import (
    _so3_exp,
    _so3_jr_inv,
    _so3_log,
    _so3_smooth_cost,
    extract_violation_windows,
    gate_and_project_violated_windows,
    smooth_trajectory_banded,
    solve_block_pentadiagonal_spd,
)


def test_smoother_module_has_zero_heavy_top_level_imports() -> None:
    code = (
        "import sys; import hhtools.retarget.frax_backend.smoother; "
        "heavy = {'jax', 'frax', 'mujoco', 'torch', 'coacd'}; "
        "loaded = sorted(heavy.intersection(sys.modules)); "
        "assert not loaded, loaded"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize(("n_frames", "d"), [(1, 3), (2, 3), (5, 1), (12, 3), (24, 6)])
def test_banded_cholesky_matches_dense_solve_under_1e10(n_frames: int, d: int) -> None:
    """Plan acceptance test: banded Cholesky equals dense solve to < 1e-10."""
    T = n_frames
    rng = np.random.default_rng(100 * T + d)
    # Build guaranteed SPD block-pentadiagonal H = J^T J + diag(I) from 3-frame stencils.
    diag = np.broadcast_to(np.eye(d), (T, d, d)).copy()
    off1 = np.zeros((max(T - 1, 0), d, d), dtype=np.float64)
    off2 = np.zeros((max(T - 2, 0), d, d), dtype=np.float64)

    for t in range(T):
        A = rng.normal(size=(d, d))
        diag[t] += A.T @ A
    for t in range(T - 1):
        A = rng.normal(scale=0.5, size=(d, d))
        B = rng.normal(scale=0.5, size=(d, d))
        diag[t] += A.T @ A
        diag[t + 1] += B.T @ B
        off1[t] += A.T @ B
    for t in range(T - 2):
        A = rng.normal(scale=0.4, size=(d, d))
        B = rng.normal(scale=0.4, size=(d, d))
        C = rng.normal(scale=0.4, size=(d, d))
        diag[t] += A.T @ A
        diag[t + 1] += B.T @ B
        diag[t + 2] += C.T @ C
        off1[t] += A.T @ B
        off1[t + 1] += B.T @ C
        off2[t] += A.T @ C

    rhs = rng.normal(size=(T, d))
    x_banded = solve_block_pentadiagonal_spd(diag, off1, off2, rhs)

    # Assemble dense H and compare.
    H = np.zeros((T * d, T * d), dtype=np.float64)
    for t in range(T):
        H[t * d : (t + 1) * d, t * d : (t + 1) * d] = diag[t]
    for t in range(T - 1):
        H[t * d : (t + 1) * d, (t + 1) * d : (t + 2) * d] = off1[t]
        H[(t + 1) * d : (t + 2) * d, t * d : (t + 1) * d] = off1[t].T
    for t in range(T - 2):
        H[t * d : (t + 1) * d, (t + 2) * d : (t + 3) * d] = off2[t]
        H[(t + 2) * d : (t + 3) * d, t * d : (t + 1) * d] = off2[t].T
    x_dense = np.linalg.solve(H, rhs.reshape(-1)).reshape(T, d)
    assert float(np.max(np.abs(x_banded - x_dense))) < 1e-10


def test_so3_right_jacobian_inverse_matches_finite_differences() -> None:
    rng = np.random.default_rng(7)
    for phi in [
        np.array([1e-6, -2e-6, 1e-6]),
        np.array([0.8, -0.5, 0.3]),
        np.array([1.7, 0.9, -0.4]),
    ]:
        R0 = Rotation.random(random_state=rng).as_matrix()
        R = R0 @ _so3_exp(phi[None])[0]
        Jr_inv = _so3_jr_inv(phi[None])[0]
        eps = 1e-7
        J_fd = np.zeros((3, 3), dtype=np.float64)
        for k in range(3):
            d = np.zeros(3)
            d[k] = eps
            ep = _so3_log((R0.T @ R @ _so3_exp(d[None])[0])[None])[0]
            em = _so3_log((R0.T @ R @ _so3_exp((-d)[None])[0])[None])[0]
            J_fd[:, k] = (ep - em) / (2.0 * eps)
        assert np.allclose(Jr_inv, J_fd, atol=1e-6)


def test_banded_smoother_reduces_jerk_and_decreases_so3_cost() -> None:
    rng = np.random.default_rng(11)
    T = 60
    t = np.linspace(0.0, 2.0, T)
    q = np.zeros((T, 10), dtype=np.float64)
    # Smooth baseline + high-frequency jitter on root xyz, yaw crossing pi, and 3 DOFs.
    q[:, 0] = 0.5 * t + rng.normal(scale=0.015, size=T)
    q[:, 2] = 0.9 + 0.05 * np.sin(2.0 * np.pi * t) + rng.normal(scale=0.01, size=T)
    yaw = np.linspace(2.6, 3.8, T) + rng.normal(scale=0.08, size=T)  # crosses pi!
    q[:, 3:7] = Rotation.from_euler("z", yaw[:, None]).as_quat()
    q[:, 7:] = np.sin(np.pi * t)[:, None] + rng.normal(scale=0.05, size=(T, 3))

    q_sm, chunks, gn_iters = smooth_trajectory_banded(
        q,
        fps=30.0,
        vel_weight=0.0,
        acc_weight=0.5,
        dof_lower=-2.0 * np.ones(3),
        dof_upper=2.0 * np.ones(3),
    )
    assert chunks == 1
    assert gn_iters >= 1
    # Euclidean jerk drops dramatically.
    jerk_before = float(np.mean(np.abs(np.diff(q[:, 7:], n=3, axis=0))))
    jerk_after = float(np.mean(np.abs(np.diff(q_sm[:, 7:], n=3, axis=0))))
    assert jerk_after < 0.35 * jerk_before

    # Exact SO(3) cost strictly decreases, and quaternions remain unit length.
    R_ref = Rotation.from_quat(q[:, 3:7]).as_matrix()
    R_sm = Rotation.from_quat(q_sm[:, 3:7]).as_matrix()
    wt = np.ones(T, dtype=np.float64)
    assert _so3_smooth_cost(R_sm, R_ref, wt, 0.0, 0.5) < _so3_smooth_cost(
        R_ref, R_ref, wt, 0.0, 0.5
    )
    assert np.allclose(np.linalg.norm(q_sm[:, 3:7], axis=-1), 1.0, atol=1e-5)


def test_smoother_fps_invariance_and_long_clip_chunking() -> None:
    # Sample the same signal at 30 Hz and 60 Hz; smoothed curves match at shared timestamps.
    t30 = np.arange(0, 61, dtype=np.float64) / 30.0
    t60 = np.arange(0, 121, dtype=np.float64) / 60.0

    def make_sig(t: np.ndarray) -> np.ndarray:
        q = np.zeros((len(t), 8), dtype=np.float64)
        q[:, 6] = 1.0
        q[:, 7] = np.sin(2.0 * np.pi * 0.5 * t) + 0.15 * np.sin(2.0 * np.pi * 4.0 * t)
        return q

    s30, _, _ = smooth_trajectory_banded(make_sig(t30), fps=30.0, acc_weight=0.2)
    s60, _, _ = smooth_trajectory_banded(make_sig(t60), fps=60.0, acc_weight=0.2)
    # Compare interior frames [5:-5] at matching timestamps (every 2nd frame of 60 Hz).
    diff = np.abs(s30[5:-5, 7] - s60[10:-10:2, 7])
    assert float(diff.mean()) < 0.015

    # Long clip chunking produces smooth transitions with zero spike at chunk seams.
    T = 220
    t_long = np.linspace(0.0, 4.0, T)
    q_long = np.zeros((T, 9), dtype=np.float64)
    q_long[:, 6] = 1.0
    q_long[:, 7] = np.sin(2.0 * t_long) + 0.05 * np.sin(25.0 * t_long)
    q_long[:, 8] = np.cos(1.5 * t_long) - 0.04 * np.cos(20.0 * t_long)
    full, c_full, _ = smooth_trajectory_banded(q_long, fps=30.0, acc_weight=0.3, chunk_frames=512)
    chunked, c_chunk, _ = smooth_trajectory_banded(
        q_long, fps=30.0, acc_weight=0.3, chunk_frames=64, overlap_frames=20
    )
    assert c_full == 1 and c_chunk >= 4
    assert float(np.max(np.abs(full - chunked))) < 0.015


def test_gated_cbf_projection_skips_clean_clips_and_projects_only_violated_windows() -> None:
    T = 80
    q_pre = np.zeros((T, 8), dtype=np.float32)
    q_pre[:, 2] = 0.05  # feasible (> 0)
    q_pre[:, 6] = 1.0

    # Gap function: z height (negative = floor penetration).
    def gap_fn(jq: np.ndarray) -> np.ndarray:
        return jq[:, 2:3].astype(np.float64)

    calls: list[tuple[int, int, int]] = []

    def project_fn(q_win: np.ndarray, a: int, b: int, padded_len: int) -> np.ndarray:
        calls.append((a, b, padded_len))
        out = q_win.copy()
        out[:, 2] = np.maximum(out[:, 2], 0.002)
        return out

    # 1. Clean smooth trajectory -> zero projection calls!
    q_clean = q_pre.copy()
    q_clean[:, 2] = 0.04
    res_clean = gate_and_project_violated_windows(q_pre, q_clean, gap_fn, project_fn)
    assert res_clean.violated_frames_before == 0
    assert res_clean.projected_windows == 0
    assert len(calls) == 0

    # 2. Localized penetration on frames [30, 35) -> single bucketed window projected, zero after!
    q_bad = q_pre.copy()
    q_bad[30:35, 2] = -0.02
    assert extract_violation_windows(q_bad[:, 2] < 0.0, pad_frames=4, merge_gap=6) == [(26, 39)]
    res_proj = gate_and_project_violated_windows(
        q_pre, q_bad, gap_fn, project_fn, pad_frames=4, window_bucket=32
    )
    assert res_proj.violated_frames_before == 5
    assert res_proj.projected_windows == 1
    assert res_proj.violated_frames_after == 0
    assert res_proj.window_buckets_used == (32,)
    assert calls == [(26, 39, 32)]
    assert float(res_proj.joint_q[:, 2].min()) >= -1e-4
    # Frames far outside window [26, 39) remain untouched.
    assert np.allclose(res_proj.joint_q[:20], q_bad[:20])
    assert np.allclose(res_proj.joint_q[45:], q_bad[45:])

    # 3. Retraction without projector (project_fn=None) counts retracted, NOT projected.
    res_ret = gate_and_project_violated_windows(
        q_pre, q_bad, gap_fn, None, pad_frames=4, window_bucket=32
    )
    assert res_ret.projected_windows == 0
    assert res_ret.projected_frames == 0
    assert res_ret.retracted_windows == 1
    assert res_ret.retracted_frames > 0
    assert res_ret.violated_frames_after == 0


def test_so3_right_jacobian_inverse_remains_exact_near_pi() -> None:
    import math

    axis = np.array([1.0, -2.0, 0.5], dtype=np.float64)
    axis /= np.linalg.norm(axis)
    phi = (math.pi - 1e-4) * axis
    J_ana = _so3_jr_inv(phi[None, :])[0]
    R = _so3_exp(phi[None, :])[0]
    eps = 1e-7
    J_fd = np.zeros((3, 3), dtype=np.float64)
    for k in range(3):
        e = np.zeros(3)
        e[k] = eps
        wp = _so3_log((R @ _so3_exp(e[None, :])[0])[None, :])[0]
        wm = _so3_log((R @ _so3_exp(-e[None, :])[0])[None, :])[0]
        J_fd[:, k] = (wp - wm) / (2.0 * eps)
    np.testing.assert_allclose(J_ana, J_fd, atol=1e-6, rtol=1e-5)


def test_smoother_retraction_never_exceeds_saturated_velocity_limit() -> None:
    """When pre-smooth motion saturates v_max, retraction falls back cleanly with 0 violations."""
    T, fps, v_lim = 160, 30.0, 0.30
    q_pre = np.zeros((T, 8), dtype=np.float32)
    q_pre[:, 6] = 1.0
    q_pre[:, 7] = np.arange(T, dtype=np.float32) * np.float32(v_lim / fps)

    q_cand = q_pre.copy()
    q_cand[: T // 2, 7] += np.float32(0.003)
    q_cand[T // 2 :, 7] += np.float32(0.004)

    def vel_gap_fn(jq: np.ndarray) -> np.ndarray:
        rate = np.abs(np.diff(jq[:, 7].astype(np.float64))) * fps
        g = np.full((len(jq), 1), np.inf, dtype=np.float64)
        g[1:, 0] = np.minimum(g[1:, 0], v_lim - rate)
        g[:-1, 0] = np.minimum(g[:-1, 0], v_lim - rate)
        return g

    res = gate_and_project_violated_windows(q_pre, q_cand, vel_gap_fn, project_fn=None)
    assert res.violated_frames_before > 0
    assert res.violated_frames_after == 0
    max_rate = float(np.abs(np.diff(res.joint_q[:, 7].astype(np.float64))).max() * fps)
    assert max_rate <= v_lim + 1e-4

    # When NO positive blend toward q_cand is feasible inside _smooth_retract_to_pre,
    # the whole-clip safety fallback fires and reports full_retraction_fallback=True.
    def strict_coupled_gap_fn(jq: np.ndarray) -> np.ndarray:
        diff = np.abs(jq[:, 7:8].astype(np.float64) - q_pre[:, 7:8].astype(np.float64))
        # Any non-zero deviation anywhere marks the entire clip violated.
        return np.full((len(jq), 1), -1.0 if float(diff.max()) > 1e-9 else 0.0, dtype=np.float64)

    res_fb = gate_and_project_violated_windows(
        q_pre, q_cand, strict_coupled_gap_fn, project_fn=lambda q_win, _a, _b, _p: q_win
    )
    assert res_fb.violated_frames_after == 0
    assert res_fb.full_retraction_fallback is True
    assert res_fb.applied is False
    assert res_fb.retracted_frames == T
    np.testing.assert_allclose(res_fb.joint_q, q_pre, atol=0.0)

    # Direct all-frame window retraction with project_fn=None also marks full_retraction_fallback,
    # even when candidate root quaternions have opposite signs (no SLERP round-off/sign drift).
    q_pre12 = np.zeros((12, 8), dtype=np.float32)
    q_pre12[:, 3:7] = np.array([0.0, 0.0, np.sin(0.3), np.cos(0.3)], dtype=np.float32)
    q_bad12 = q_pre12.copy()
    q_bad12[:, 3:7] = -q_bad12[:, 3:7]  # antipodal quaternion representation
    q_bad12[:, 7] = -0.1
    res_all = gate_and_project_violated_windows(
        q_pre12, q_bad12, lambda jq: jq[:, 7:8].astype(np.float64), project_fn=None
    )
    assert res_all.retracted_frames == 12
    assert res_all.violated_frames_after == 0
    assert res_all.full_retraction_fallback is True
    assert res_all.applied is False
    assert np.array_equal(res_all.joint_q, q_pre12)

    # 600-frame same-sign random unit-quaternion probe (guards against float32 SLERP round-off).
    rng = np.random.default_rng(7)
    q_pre600 = np.zeros((600, 8), dtype=np.float32)
    q_rand = rng.standard_normal((600, 4))
    q_rand /= np.linalg.norm(q_rand, axis=-1, keepdims=True)
    q_pre600[:, 3:7] = q_rand.astype(np.float32)
    q_bad600 = q_pre600.copy()
    q_bad600[:, 7] = -0.1
    res_all600 = gate_and_project_violated_windows(
        q_pre600, q_bad600, lambda jq: jq[:, 7:8].astype(np.float64), project_fn=None
    )
    assert res_all600.retracted_frames == 600
    assert res_all600.violated_frames_after == 0
    assert res_all600.full_retraction_fallback is True
    assert res_all600.applied is False
    assert np.array_equal(res_all600.joint_q, q_pre600)


def test_per_transition_velocity_guard_detects_middle_violation() -> None:
    """Separate incoming/outgoing velocity columns catch a new violation flanked by old ones."""
    fps, v_lim = 30.0, 0.30
    # Transitions: [0.80, 0.20, 0.80] rad/s -> smoothed to [0.72, 0.32, 0.72] rad/s
    q_pre = np.zeros((4, 8), dtype=np.float32)
    q_pre[:, 6] = 1.0
    q_pre[:, 7] = np.cumsum([0.0, 0.80 / fps, 0.20 / fps, 0.80 / fps]).astype(np.float32)
    q_sm = np.zeros((4, 8), dtype=np.float32)
    q_sm[:, 6] = 1.0
    q_sm[:, 7] = np.cumsum([0.0, 0.72 / fps, 0.32 / fps, 0.72 / fps]).astype(np.float32)

    def split_vel_gap_fn(jq: np.ndarray) -> np.ndarray:
        rate = np.abs(np.diff(jq[:, 7].astype(np.float64))) * fps
        margin = v_lim - rate
        v_in = np.full((len(jq), 1), np.inf, dtype=np.float64)
        v_out = np.full((len(jq), 1), np.inf, dtype=np.float64)
        v_in[1:, 0] = margin
        v_out[:-1, 0] = margin
        return np.concatenate([v_in, v_out], axis=1)

    res = gate_and_project_violated_windows(q_pre, q_sm, split_vel_gap_fn, project_fn=None)
    assert res.violated_frames_before >= 2
    assert res.violated_frames_after == 0
    mid_rate = float(abs(float(res.joint_q[2, 7]) - float(res.joint_q[1, 7])) * fps)
    assert mid_rate <= v_lim + 1e-4
