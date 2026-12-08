# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
#
# Banded Cholesky Gauss-Newton trajectory smoothing and gated CBF window
# projection adapted from EMR (Apache-2.0): https://github.com/Beat-in-our-hearts/EMR
"""Full-clip banded Cholesky Gauss-Newton smoother and gated CBF projection.

Provides:

1. :func:`solve_block_pentadiagonal_spd` — exact O(T d^3) banded Cholesky
   solver for symmetric positive-definite block-pentadiagonal linear systems
   (``scipy.linalg.cholesky_banded`` / ``cho_solve_banded``), verified to agree
   with dense ``np.linalg.solve`` to ``< 1e-10``.
2. :func:`smooth_trajectory_banded` — full-clip fps-invariant trajectory
   refinement over ``joint_q (T, 7+N)`` (Euclidean root translation + actuated
   DOFs, exact SO(3) Gauss-Newton with right/left inverse Jacobians on root
   quaternions), with automatic overlapping chunked windowing and C^2 quintic
   blending so 10,000+ frame clips stay strictly bounded in memory.
3. :func:`gate_and_project_violated_windows` — evaluates a caller-provided
   constraint gap function on the smoothed trajectory and invokes CBF
   projection **only** on contiguous violated windows (padded to bucketed
   lengths to prevent JAX recompilation), with C^2 boundary blending and
   per-frame non-worsening verification.

This module has zero top-level ``jax``, ``frax``, ``mujoco``, ``torch``, or
``coacd`` imports.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import cho_solve_banded, cholesky_banded, solveh_banded
from scipy.spatial.transform import Rotation

__all__ = [
    "DEFAULT_CHUNK_FRAMES",
    "DEFAULT_OVERLAP_FRAMES",
    "DEFAULT_WINDOW_BUCKET",
    "SmootherResult",
    "extract_violation_windows",
    "gate_and_project_violated_windows",
    "smooth_trajectory_banded",
    "solve_block_pentadiagonal_spd",
]

_REF_FPS = 30.0
DEFAULT_CHUNK_FRAMES = 1024
DEFAULT_OVERLAP_FRAMES = 64
DEFAULT_WINDOW_BUCKET = 32


@dataclass(frozen=True)
class SmootherResult:
    """Output and diagnostics of banded smoothing + gated CBF projection."""

    joint_q: NDArray[np.float32]
    applied: bool
    chunks: int
    gn_iters: int
    violated_frames_before: int
    projected_windows: int
    projected_frames: int
    violated_frames_after: int
    window_buckets_used: tuple[int, ...]
    retracted_windows: int = 0
    retracted_frames: int = 0
    full_retraction_fallback: bool = False


# ---------------------------------------------------------------------------
# Exact block-pentadiagonal banded Cholesky solver
# ---------------------------------------------------------------------------


def solve_block_pentadiagonal_spd(
    diag_blocks: NDArray[np.float64],
    off1_blocks: NDArray[np.float64],
    off2_blocks: NDArray[np.float64],
    rhs: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Solve an SPD block-pentadiagonal linear system ``H x = rhs`` in O(T d^3).

    Args:
        diag_blocks: ``(T, d, d)`` symmetric diagonal blocks ``H[t, t]``.
        off1_blocks: ``(T-1, d, d)`` first super-diagonal blocks ``H[t, t+1]``.
        off2_blocks: ``(T-2, d, d)`` second super-diagonal blocks ``H[t, t+2]``.
        rhs: ``(T, d)`` right-hand side.

    Returns:
        ``(T, d)`` exact solution matching ``np.linalg.solve(H_dense, rhs)``.
    """
    diag = np.asarray(diag_blocks, dtype=np.float64)
    off1 = np.asarray(off1_blocks, dtype=np.float64)
    off2 = np.asarray(off2_blocks, dtype=np.float64)
    b = np.asarray(rhs, dtype=np.float64)
    if diag.ndim != 3 or diag.shape[1] != diag.shape[2]:
        raise ValueError(f"diag_blocks must have shape (T, d, d), got {diag.shape}")
    T, d, _ = diag.shape
    if b.shape != (T, d):
        raise ValueError(f"rhs shape {b.shape} does not match ({T}, {d})")
    if T == 0:
        return np.zeros((0, d), dtype=np.float64)
    if T == 1:
        return np.linalg.solve(0.5 * (diag[0] + diag[0].T), b[0])[None, :]

    if off1.shape != (T - 1, d, d):
        raise ValueError(f"off1_blocks shape {off1.shape} != ({T - 1}, {d}, {d})")
    if T >= 3 and off2.shape != (T - 2, d, d):
        raise ValueError(f"off2_blocks shape {off2.shape} != ({T - 2}, {d}, {d})")

    n = T * d
    u = min(3, T) * d - 1  # upper half-bandwidth
    ab = np.zeros((u + 1, n), dtype=np.float64)

    # Diagonal blocks: upper triangle (r <= c) -> row u + r - c in ab, col t*d + c.
    t_all = np.arange(T, dtype=np.int64)
    for r in range(d):
        for c in range(r, d):
            ab[u + r - c, t_all * d + c] = 0.5 * (diag[:, r, c] + diag[:, c, r])

    # First super-diagonal blocks H[t, t+1]: i = t*d + r, j = (t+1)*d + c -> j - i = d + c - r.
    t1 = np.arange(T - 1, dtype=np.int64)
    for r in range(d):
        for c in range(d):
            ab[u - (d + c - r), (t1 + 1) * d + c] = off1[:, r, c]

    # Second super-diagonal blocks H[t, t+2]: j - i = 2*d + c - r.
    if T >= 3:
        t2 = np.arange(T - 2, dtype=np.int64)
        for r in range(d):
            for c in range(d):
                ab[u - (2 * d + c - r), (t2 + 2) * d + c] = off2[:, r, c]

    chol = cholesky_banded(ab, lower=False, overwrite_ab=True, check_finite=False)
    sol = cho_solve_banded((chol, False), b.reshape(n), check_finite=False)
    return sol.reshape(T, d)


# ---------------------------------------------------------------------------
# SO(3) Lie algebra utilities (exact right/left inverse Jacobians)
# ---------------------------------------------------------------------------


def _hat(w: NDArray[np.float64]) -> NDArray[np.float64]:
    """Batch skew-symmetric matrices ``(..., 3, 3)`` for vectors ``w (..., 3)``."""
    out = np.zeros((*w.shape[:-1], 3, 3), dtype=np.float64)
    out[..., 0, 1] = -w[..., 2]
    out[..., 0, 2] = w[..., 1]
    out[..., 1, 0] = w[..., 2]
    out[..., 1, 2] = -w[..., 0]
    out[..., 2, 0] = -w[..., 1]
    out[..., 2, 1] = w[..., 0]
    return out


def _so3_exp(w: NDArray[np.float64]) -> NDArray[np.float64]:
    """Batch ``SO(3)`` exponential map ``w (..., 3) -> R (..., 3, 3)``."""
    return Rotation.from_rotvec(w.reshape(-1, 3)).as_matrix().reshape(*w.shape[:-1], 3, 3)


def _so3_log(rot: NDArray[np.float64]) -> NDArray[np.float64]:
    """Batch ``SO(3)`` logarithm ``rot (..., 3, 3) -> w (..., 3)``."""
    return Rotation.from_matrix(rot.reshape(-1, 3, 3)).as_rotvec().reshape(*rot.shape[:-2], 3)


def _so3_jr_inv(phi: NDArray[np.float64]) -> NDArray[np.float64]:
    """Exact right-Jacobian inverse ``J_r^{-1}(phi)`` for batch ``phi (..., 3)``."""
    theta = np.linalg.norm(phi, axis=-1)
    small = theta < 1e-4
    # Near theta = pi, sin(theta / 2) -> 1 and cos(theta / 2) -> 0, so the
    # half-angle formula is completely nonsingular without any upper angle clip.
    safe_th = np.where(small, 1.0, theta)
    half_th = 0.5 * safe_th
    cot_half = np.cos(half_th) / np.sin(half_th)
    coeff_large = (1.0 - half_th * cot_half) / (safe_th * safe_th)
    coeff_small = (1.0 / 12.0) + (theta * theta) / 720.0
    coeff = np.where(small, coeff_small, coeff_large)[..., None, None]

    K = _hat(phi)
    eye = np.broadcast_to(np.eye(3, dtype=np.float64), K.shape)
    return eye + 0.5 * K + coeff * (K @ K)


def _quintic_smoothstep(u: NDArray[np.float64]) -> NDArray[np.float64]:
    x = np.clip(u, 0.0, 1.0)
    return x * x * x * (10.0 + x * (-15.0 + 6.0 * x))


def _slerp_quats_xyzw(
    q0: NDArray[np.float64], q1: NDArray[np.float64], alpha: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Shortest-arc vectorized SLERP for xyzw quaternions ``(N, 4)`` with ``alpha (N,)``."""
    a = q0 / np.maximum(np.linalg.norm(q0, axis=-1, keepdims=True), 1e-12)
    b = q1 / np.maximum(np.linalg.norm(q1, axis=-1, keepdims=True), 1e-12)
    dot = np.sum(a * b, axis=-1)
    b = np.where(dot[:, None] < 0.0, -b, b)
    dot = np.clip(np.abs(dot), 0.0, 1.0)
    t = np.clip(alpha, 0.0, 1.0)
    close = dot > 0.9995
    theta = np.arccos(np.where(close, 1.0, dot))
    sin_th = np.sin(np.where(close, 1.0, theta))
    w0 = np.where(close, 1.0 - t, np.sin((1.0 - t) * theta) / sin_th)
    w1 = np.where(close, t, np.sin(t * theta) / sin_th)
    out = w0[:, None] * a + w1[:, None] * b
    return out / np.maximum(np.linalg.norm(out, axis=-1, keepdims=True), 1e-12)


# ---------------------------------------------------------------------------
# Single-chunk Euclidean & SO(3) banded Gauss-Newton smoothers
# ---------------------------------------------------------------------------


def _smooth_euclidean_chunk(
    x_ref: NDArray[np.float64],
    w_track: NDArray[np.float64],
    w_vel: float,
    w_acc: float,
) -> NDArray[np.float64]:
    """Solve exact pentadiagonal smoothing for Euclidean channels ``x_ref (T, C)``."""
    T, C = x_ref.shape
    if T <= 1 or (w_vel <= 0.0 and w_acc <= 0.0):
        return x_ref.copy()

    # Fast path when all channels share identical per-frame tracking weights (1 Cholesky!).
    wt = np.asarray(w_track, dtype=np.float64)
    if wt.ndim == 1:
        wt_1d = np.maximum(wt, 1e-12)
        shared_weights = True
    elif wt.shape == (T, C) and np.allclose(wt, wt[:, :1]):
        wt_1d = np.maximum(wt[:, 0], 1e-12)
        shared_weights = True
    else:
        shared_weights = False

    def _build_band_1d(w_t: NDArray[np.float64]) -> NDArray[np.float64]:
        d0 = w_t.copy()
        d1 = np.zeros(T - 1, dtype=np.float64)
        d2 = np.zeros(max(T - 2, 0), dtype=np.float64)
        if w_vel > 0.0:
            d0[:-1] += w_vel
            d0[1:] += w_vel
            d1 -= w_vel
        if w_acc > 0.0 and T >= 3:
            d0[:-2] += w_acc
            d0[1:-1] += 4.0 * w_acc
            d0[2:] += w_acc
            d1[:-1] -= 2.0 * w_acc
            d1[1:] -= 2.0 * w_acc
            d2 += w_acc
        ab = np.zeros((3, T), dtype=np.float64)
        ab[2, :] = d0
        ab[1, 1:] = d1
        if T >= 3:
            ab[0, 2:] = d2
        return ab

    if shared_weights:
        ab = _build_band_1d(wt_1d)
        rhs = wt_1d[:, None] * x_ref
        return solveh_banded(ab, rhs, lower=False, overwrite_ab=True, check_finite=False)

    out = np.empty_like(x_ref)
    for c in range(C):
        wc = np.maximum(wt[:, c], 1e-12)
        ab = _build_band_1d(wc)
        out[:, c] = solveh_banded(
            ab, wc * x_ref[:, c], lower=False, overwrite_ab=True, check_finite=False
        )
    return out


def _so3_smooth_cost(
    rot: NDArray[np.float64],
    rot_ref: NDArray[np.float64],
    w_track: NDArray[np.float64],
    w_vel: float,
    w_acc: float,
) -> float:
    e_tr = _so3_log(np.einsum("tji,tjk->tik", rot_ref, rot))
    cost = 0.5 * float(np.sum(w_track[:, None] * (e_tr * e_tr)))
    if rot.shape[0] >= 2 and (w_vel > 0.0 or w_acc > 0.0):
        e_v = _so3_log(np.einsum("tji,tjk->tik", rot[:-1], rot[1:]))
        if w_vel > 0.0:
            cost += 0.5 * w_vel * float(np.sum(e_v * e_v))
        if w_acc > 0.0 and rot.shape[0] >= 3:
            e_a = e_v[1:] - e_v[:-1]
            cost += 0.5 * w_acc * float(np.sum(e_a * e_a))
    return cost


def _smooth_so3_chunk(
    quats_xyzw: NDArray[np.float64],
    w_track: NDArray[np.float64],
    w_vel: float,
    w_acc: float,
    *,
    max_gn_iters: int = 6,
    tol: float = 1e-8,
) -> tuple[NDArray[np.float64], int]:
    """Exact banded Gauss-Newton smoothing on ``SO(3)`` root rotations."""
    T = quats_xyzw.shape[0]
    q_in = np.asarray(quats_xyzw, dtype=np.float64)
    q_norm = q_in / np.maximum(np.linalg.norm(q_in, axis=-1, keepdims=True), 1e-12)
    if T <= 1 or (w_vel <= 0.0 and w_acc <= 0.0):
        return q_norm, 0

    R_ref = Rotation.from_quat(q_norm).as_matrix()  # (T, 3, 3)
    R = R_ref.copy()
    wt = np.maximum(np.asarray(w_track, dtype=np.float64).reshape(T), 1e-12)
    cur_cost = _so3_smooth_cost(R, R_ref, wt, w_vel, w_acc)
    iters_run = 0

    for _it in range(int(max_gn_iters)):
        iters_run += 1
        diag = np.zeros((T, 3, 3), dtype=np.float64)
        off1 = np.zeros((T - 1, 3, 3), dtype=np.float64)
        off2 = np.zeros((max(T - 2, 0), 3, 3), dtype=np.float64)
        grad = np.zeros((T, 3), dtype=np.float64)

        # Tracking residual: e_tr[t] = log(R_ref[t]^T R[t]), J = J_r^{-1}(e_tr[t]).
        e_tr = _so3_log(np.einsum("tji,tjk->tik", R_ref, R))
        J_tr = _so3_jr_inv(e_tr)
        diag += wt[:, None, None] * np.einsum("tji,tjk->tik", J_tr, J_tr)
        grad += wt[:, None] * np.einsum("tji,tj->ti", J_tr, e_tr)

        # Geodesic velocity residuals: e_v[t] = log(R[t]^T R[t+1])
        # d(e_v[t])/d(delta[t+1]) = A_t = J_r^{-1}(e_v[t])
        # d(e_v[t])/d(delta[t])   = B_t = -J_l^{-1}(e_v[t]) = -J_r^{-1}(-e_v[t])
        e_v = _so3_log(np.einsum("tji,tjk->tik", R[:-1], R[1:]))
        A = _so3_jr_inv(e_v)  # (T-1, 3, 3)
        B = -_so3_jr_inv(-e_v)  # (T-1, 3, 3)

        if w_vel > 0.0:
            diag[:-1] += w_vel * np.einsum("tji,tjk->tik", B, B)
            diag[1:] += w_vel * np.einsum("tji,tjk->tik", A, A)
            off1 += w_vel * np.einsum("tji,tjk->tik", B, A)
            grad[:-1] += w_vel * np.einsum("tji,tj->ti", B, e_v)
            grad[1:] += w_vel * np.einsum("tji,tj->ti", A, e_v)

        if w_acc > 0.0 and T >= 3:
            # e_a[s] = e_v[s+1] - e_v[s] for s = 0..T-3 (centered at frame s+1).
            # Jacobians wrt (delta[s], delta[s+1], delta[s+2]):
            #   J0 = -B[s], J1 = B[s+1] - A[s], J2 = A[s+1]
            e_a = e_v[1:] - e_v[:-1]
            J0 = -B[:-1]
            J1 = B[1:] - A[:-1]
            J2 = A[1:]
            diag[:-2] += w_acc * np.einsum("tji,tjk->tik", J0, J0)
            diag[1:-1] += w_acc * np.einsum("tji,tjk->tik", J1, J1)
            diag[2:] += w_acc * np.einsum("tji,tjk->tik", J2, J2)
            off1[:-1] += w_acc * np.einsum("tji,tjk->tik", J0, J1)
            off1[1:] += w_acc * np.einsum("tji,tjk->tik", J1, J2)
            off2 += w_acc * np.einsum("tji,tjk->tik", J0, J2)
            grad[:-2] += w_acc * np.einsum("tji,tj->ti", J0, e_a)
            grad[1:-1] += w_acc * np.einsum("tji,tj->ti", J1, e_a)
            grad[2:] += w_acc * np.einsum("tji,tj->ti", J2, e_a)

        # Tiny LM floor guarantees strict SPD even under degenerate weightings.
        diag += 1e-12 * np.eye(3, dtype=np.float64)[None, :, :]
        delta = solve_block_pentadiagonal_spd(diag, off1, off2, -grad)
        max_step = float(np.max(np.abs(delta)))
        if max_step <= tol:
            break

        # Backtracking line search to guarantee monotonic decrease on SO(3).
        step = 1.0
        accepted = False
        for _bt in range(6):
            R_try = np.einsum("tij,tjk->tik", R, _so3_exp(step * delta))
            try_cost = _so3_smooth_cost(R_try, R_ref, wt, w_vel, w_acc)
            if try_cost <= cur_cost + 1e-12:
                R = R_try
                cur_cost = try_cost
                accepted = True
                break
            step *= 0.5
        if not accepted or step * max_step <= tol:
            break

    q_out = Rotation.from_matrix(R).as_quat()  # xyzw
    # Preserve hemisphere continuity with input quaternions.
    flip = np.sum(q_out * q_norm, axis=-1) < 0.0
    q_out = np.where(flip[:, None], -q_out, q_out)
    return q_out, iters_run


def _smooth_single_chunk(
    joint_q: NDArray[np.float64],
    fps: float,
    *,
    vel_weight: float,
    acc_weight: float,
    root_rot_acc_scale: float,
    track_weights: NDArray[np.float64] | None,
    dof_lower: NDArray[np.float64] | None,
    dof_upper: NDArray[np.float64] | None,
    max_gn_iters: int,
) -> tuple[NDArray[np.float64], int]:
    T, D = joint_q.shape
    scale = float(fps) / _REF_FPS
    w_vel = float(vel_weight) * (scale**2)
    w_acc = float(acc_weight) * (scale**4)
    w_rot_vel = w_vel * float(root_rot_acc_scale)
    w_rot_acc = w_acc * float(root_rot_acc_scale)

    wt = (
        np.ones(T, dtype=np.float64)
        if track_weights is None
        else np.asarray(track_weights, dtype=np.float64).reshape(T)
    )
    out = joint_q.copy()
    # Euclidean channels: root xyz [0:3] and actuated DOFs [7:]
    euc_cols = list(range(3)) + list(range(7, D))
    out[:, euc_cols] = _smooth_euclidean_chunk(joint_q[:, euc_cols], wt, w_vel, w_acc)
    # SO(3) channel: root quaternion [3:7] (xyzw)
    q_rot, gn_iters = _smooth_so3_chunk(
        joint_q[:, 3:7], wt, w_rot_vel, w_rot_acc, max_gn_iters=max_gn_iters
    )
    out[:, 3:7] = q_rot
    if dof_lower is not None and dof_upper is not None and D > 7:
        out[:, 7:] = np.clip(out[:, 7:], dof_lower, dof_upper)
    return out, gn_iters


# ---------------------------------------------------------------------------
# Full-clip overlapping chunked banded smoother
# ---------------------------------------------------------------------------


def smooth_trajectory_banded(
    joint_q: NDArray,
    fps: float,
    *,
    vel_weight: float = 0.0,
    acc_weight: float = 0.05,
    root_rot_acc_scale: float = 1.0,
    track_weights: NDArray[np.float64] | None = None,
    dof_lower: NDArray[np.float64] | None = None,
    dof_upper: NDArray[np.float64] | None = None,
    chunk_frames: int = DEFAULT_CHUNK_FRAMES,
    overlap_frames: int = DEFAULT_OVERLAP_FRAMES,
    max_gn_iters: int = 6,
) -> tuple[NDArray[np.float32], int, int]:
    """Smooth ``joint_q (T, 7+N)`` with banded Cholesky Gauss-Newton.

    Automatically partitions long clips (``T > chunk_frames``) into overlapping
    windows blended with a C^2 quintic smoothstep (SLERP on root quaternions)
    to keep peak memory O(chunk_frames).

    Returns:
        ``(smoothed_joint_q_f32, num_chunks, total_gn_iters)``.
    """
    jq = np.asarray(joint_q, dtype=np.float64)
    if jq.ndim != 2 or jq.shape[1] < 7:
        raise ValueError(f"joint_q must have shape (T, >=7), got {jq.shape}")
    n_frames = int(jq.shape[0])
    if n_frames <= 2 or (float(vel_weight) <= 0.0 and float(acc_weight) <= 0.0):
        return jq.astype(np.float32), 0, 0
    if not math.isfinite(float(fps)) or float(fps) <= 0.0:
        raise ValueError(f"fps must be finite and > 0, got {fps!r}")
    if float(vel_weight) < 0.0 or float(acc_weight) < 0.0:
        raise ValueError("vel_weight and acc_weight must be >= 0")

    chunk = max(8, int(chunk_frames))
    overlap = max(2, min(int(overlap_frames), chunk // 2))
    lo = None if dof_lower is None else np.asarray(dof_lower, dtype=np.float64)
    hi = None if dof_upper is None else np.asarray(dof_upper, dtype=np.float64)

    if n_frames <= chunk:
        out, gn = _smooth_single_chunk(
            jq,
            float(fps),
            vel_weight=float(vel_weight),
            acc_weight=float(acc_weight),
            root_rot_acc_scale=float(root_rot_acc_scale),
            track_weights=track_weights,
            dof_lower=lo,
            dof_upper=hi,
            max_gn_iters=max_gn_iters,
        )
        return out.astype(np.float32), 1, gn

    stride = chunk - overlap
    starts: list[int] = []
    pos = 0
    while pos < n_frames:
        starts.append(pos)
        if pos + chunk >= n_frames:
            break
        pos += stride

    accum = np.zeros_like(jq)
    prev_end = 0
    total_gn = 0
    for idx, s in enumerate(starts):
        e = min(s + chunk, n_frames)
        wt_slice = None if track_weights is None else np.asarray(track_weights)[s:e]
        part, gn = _smooth_single_chunk(
            jq[s:e],
            float(fps),
            vel_weight=float(vel_weight),
            acc_weight=float(acc_weight),
            root_rot_acc_scale=float(root_rot_acc_scale),
            track_weights=wt_slice,
            dof_lower=lo,
            dof_upper=hi,
            max_gn_iters=max_gn_iters,
        )
        total_gn += gn
        if idx == 0:
            accum[s:e] = part
        else:
            ov_len = max(0, prev_end - s)
            if ov_len > 0:
                u = (np.arange(ov_len, dtype=np.float64) + 0.5) / float(ov_len)
                w = _quintic_smoothstep(u)
                prev_ov = accum[s:prev_end]
                curr_ov = part[:ov_len]
                # Blend Euclidean channels and SLERP root quaternions.
                euc_cols = list(range(3)) + list(range(7, jq.shape[1]))
                accum[s:prev_end, euc_cols] = (1.0 - w[:, None]) * prev_ov[:, euc_cols] + w[
                    :, None
                ] * curr_ov[:, euc_cols]
                accum[s:prev_end, 3:7] = _slerp_quats_xyzw(prev_ov[:, 3:7], curr_ov[:, 3:7], w)
            if e > prev_end:
                accum[prev_end:e] = part[ov_len:]
        prev_end = e

    if lo is not None and hi is not None and jq.shape[1] > 7:
        accum[:, 7:] = np.clip(accum[:, 7:], lo, hi)
    return accum.astype(np.float32), len(starts), total_gn


# ---------------------------------------------------------------------------
# Gated bucketed CBF projection
# ---------------------------------------------------------------------------


def extract_violation_windows(
    violated_mask: NDArray[np.bool_],
    *,
    pad_frames: int = 4,
    merge_gap: int = 6,
) -> list[tuple[int, int]]:
    """Group boolean violated frames into padded, merged half-open windows ``[a, b)``."""
    mask = np.asarray(violated_mask, dtype=bool).reshape(-1)
    T = int(mask.shape[0])
    if T == 0 or not mask.any():
        return []
    idx = np.flatnonzero(mask)
    raw: list[tuple[int, int]] = []
    start = int(idx[0])
    prev = int(idx[0])
    for f in idx[1:]:
        fi = int(f)
        if fi > prev + 1:
            raw.append((start, prev + 1))
            start = fi
        prev = fi
    raw.append((start, prev + 1))

    pad = max(0, int(pad_frames))
    gap = max(0, int(merge_gap))
    merged: list[tuple[int, int]] = []
    for a, b in raw:
        pa = max(0, a - pad)
        pb = min(T, b + pad)
        if merged and pa <= merged[-1][1] + gap:
            merged[-1] = (merged[-1][0], max(merged[-1][1], pb))
        else:
            merged.append((pa, pb))
    return merged


def _worse_frame_mask(
    gap_pre: NDArray[np.float64],
    gap_cur: NDArray[np.float64],
    tol: float,
) -> NDArray[np.bool_]:
    floor = np.where(np.isnan(gap_pre), -tol, np.minimum(gap_pre, 0.0) - tol)
    below = (gap_cur < floor) | (np.isnan(gap_cur) & ~np.isnan(gap_pre))
    return below.reshape(gap_cur.shape[0], -1).any(axis=1)


def _blend_trajectories(
    q_a: NDArray[np.float64],
    q_b: NDArray[np.float64],
    alpha: NDArray[np.float64],
    euc_cols: list[int],
) -> NDArray[np.float32]:
    """Blend ``q_a -> q_b`` with per-frame weight ``alpha`` in [0, 1] (SLERP on root quat)."""
    w = np.clip(np.asarray(alpha, dtype=np.float64), 0.0, 1.0)
    out = q_a.copy()
    out[:, euc_cols] = (1.0 - w[:, None]) * q_a[:, euc_cols] + w[:, None] * q_b[:, euc_cols]
    out[:, 3:7] = _slerp_quats_xyzw(q_a[:, 3:7], q_b[:, 3:7], w)
    return out.astype(np.float32)


def _smooth_retract_to_pre(
    q_pre: NDArray[np.float32],
    q_cand: NDArray[np.float32],
    gap_pre: NDArray[np.float64],
    gap_fn: Callable[[NDArray], NDArray],
    *,
    tol: float,
    euc_cols: list[int],
    ramp_half_width: int = 4,
    bisect_steps: int = 6,
) -> tuple[NDArray[np.float32], NDArray[np.bool_], bool]:
    """Smoothly retract ``q_cand`` toward ``q_pre`` where constraints worsen (no 1-frame spikes).

    Uses per-frame bisection on ``alpha in [0, 1]`` (``alpha=1`` keeps ``q_cand``, ``alpha=0``
    returns ``q_pre``) followed by widening centered min-filter + box average passes, global
    scalar bisection if a coupled transition constraint resists localized feathering, and a
    final verified whole-clip fallback to ``q_pre`` (returned with ``full_fallback=True``).
    """
    from scipy.ndimage import minimum_filter1d, uniform_filter1d

    T = int(q_pre.shape[0])
    qa = q_pre.astype(np.float64)
    qb = q_cand.astype(np.float64)

    def worse(alpha: NDArray[np.float64]) -> NDArray[np.bool_]:
        blended = _blend_trajectories(qa, qb, alpha, euc_cols)
        return _worse_frame_mask(gap_pre, np.asarray(gap_fn(blended), dtype=np.float64), tol)

    alpha = np.ones(T, dtype=np.float64)
    bad = worse(alpha)
    if not bad.any():
        return q_cand, bad, False

    lo = np.zeros(T, dtype=np.float64)
    hi = np.ones(T, dtype=np.float64)
    for _ in range(int(bisect_steps)):
        mid = 0.5 * (lo + hi)
        ok = ~worse(mid)
        lo = np.where(ok, mid, lo)
        hi = np.where(ok, hi, mid)
    alpha = np.where(bad, lo, 1.0)

    base_half = max(1, int(ramp_half_width))
    alpha_cur = alpha.copy()
    for p_idx in range(4):
        width = 2 * min(T, base_half * (1 << p_idx)) + 1
        alpha_smooth = minimum_filter1d(alpha_cur, width, mode="nearest")
        alpha_smooth = uniform_filter1d(alpha_smooth, width, mode="nearest")
        alpha_smooth = np.minimum(alpha_smooth, alpha_cur)
        out = _blend_trajectories(qa, qb, alpha_smooth, euc_cols)
        still_bad = _worse_frame_mask(gap_pre, np.asarray(gap_fn(out), dtype=np.float64), tol)
        if not still_bad.any():
            if bool(np.all(alpha_smooth <= 1e-9)):
                return q_pre.copy(), np.zeros(T, dtype=bool), True
            return out, still_bad, False
        # Dilate violating mask by 1 frame so both endpoints of any violating transition
        # (e.g. velocity-limit step across t-1 -> t) retract together on the next pass.
        dilated = still_bad.copy()
        if T > 1:
            dilated[1:] |= still_bad[:-1]
            dilated[:-1] |= still_bad[1:]
        alpha_cur = np.where(dilated, 0.0, alpha_smooth)

    # Local feathering could not satisfy a coupled/transition constraint (for example a
    # saturated velocity limit where any ramp in alpha adds delta-slope).  Try scaling
    # alpha_cur globally toward 0 via bisection; c = 0 is the verified q_pre baseline.
    if np.any(alpha_cur > 1e-6):
        c_lo = 0.0
        c_hi = 1.0
        best_out: NDArray[np.float32] | None = None
        for _ in range(8):
            c_mid = 0.5 * (c_lo + c_hi)
            cand_c = _blend_trajectories(qa, qb, c_mid * alpha_cur, euc_cols)
            bad_c = _worse_frame_mask(gap_pre, np.asarray(gap_fn(cand_c), dtype=np.float64), tol)
            if not bad_c.any():
                c_lo = c_mid
                best_out = cand_c
            else:
                c_hi = c_mid
        if best_out is not None:
            return best_out, np.zeros(T, dtype=bool), False

    # Final hard safety fallback: return the verified pre-smooth trajectory q_pre.
    return q_pre.copy(), np.zeros(T, dtype=bool), True


def gate_and_project_violated_windows(
    joint_q_pre: NDArray,
    joint_q_smooth: NDArray,
    gap_fn: Callable[[NDArray], NDArray],
    project_fn: Callable[[NDArray, int, int, int], NDArray] | None = None,
    *,
    violation_tol: float = 1e-4,
    pad_frames: int = 4,
    merge_gap: int = 6,
    window_bucket: int = DEFAULT_WINDOW_BUCKET,
    chunks: int = 1,
    gn_iters: int = 0,
) -> SmootherResult:
    """Trigger CBF projection strictly on windows where smoothing introduced violations.

    * If every smoothed frame satisfies ``gap >= min(gap_pre, 0) - violation_tol``,
      returns ``joint_q_smooth`` immediately with ``projected_windows == 0``.
    * For each violated window ``[a, b)``, pads the solver length to a multiple of
      ``window_bucket`` (avoiding JAX recompilation) before calling ``project_fn``.
    * Applies C^2 quintic boundary blending (with root quaternion SLERP) across
      non-edge window margins so transitions have no kinks, and if any frame still
      worsens a constraint, smoothly retracts a local envelope toward ``q_pre``
      without introducing single-frame discontinuity spikes.
    """
    q_pre = np.asarray(joint_q_pre, dtype=np.float32)
    q_sm = np.asarray(joint_q_smooth, dtype=np.float32)
    T = int(q_sm.shape[0])
    if T == 0:
        return SmootherResult(
            joint_q=q_sm,
            applied=False,
            chunks=chunks,
            gn_iters=gn_iters,
            violated_frames_before=0,
            projected_windows=0,
            projected_frames=0,
            violated_frames_after=0,
            window_buckets_used=(),
        )

    gap_pre = np.asarray(gap_fn(q_pre), dtype=np.float64)
    gap_sm = np.asarray(gap_fn(q_sm), dtype=np.float64)
    bad = _worse_frame_mask(gap_pre, gap_sm, float(violation_tol))
    viol_before = int(bad.sum())
    if viol_before == 0:
        return SmootherResult(
            joint_q=q_sm,
            applied=True,
            chunks=chunks,
            gn_iters=gn_iters,
            violated_frames_before=0,
            projected_windows=0,
            projected_frames=0,
            violated_frames_after=0,
            window_buckets_used=(),
        )

    windows = extract_violation_windows(bad, pad_frames=pad_frames, merge_gap=merge_gap)
    # Fast exact path: when projection is disabled and a single window spans the entire
    # clip, return q_pre directly without SLERP round-off or quaternion sign drift.
    if project_fn is None and windows == [(0, T)]:
        return SmootherResult(
            joint_q=q_pre.copy(),
            applied=False,
            chunks=chunks,
            gn_iters=gn_iters,
            violated_frames_before=viol_before,
            projected_windows=0,
            projected_frames=0,
            violated_frames_after=0,
            window_buckets_used=(),
            retracted_windows=1,
            retracted_frames=T,
            full_retraction_fallback=True,
        )

    out = q_sm.astype(np.float64, copy=True)
    bucket = max(1, int(window_bucket))
    buckets_used: list[int] = []
    projected_windows = 0
    projected_frames = 0
    retracted_windows = 0
    retracted_frames = 0
    euc_cols = list(range(3)) + list(range(7, q_sm.shape[1]))

    for a, b in windows:
        win_len = b - a
        if project_fn is not None:
            padded_len = max(bucket, -(-win_len // bucket) * bucket)
            buckets_used.append(padded_len)
            q_proj = np.asarray(project_fn(q_sm[a:b], a, b, padded_len), dtype=np.float64)
            if q_proj.shape != (win_len, q_sm.shape[1]):
                raise ValueError(
                    f"project_fn returned shape {q_proj.shape}, expected {(win_len, q_sm.shape[1])}"
                )
            projected_windows += 1
            projected_frames += win_len
        else:
            q_proj = q_pre[a:b].astype(np.float64, copy=True)
            retracted_windows += 1
            retracted_frames += win_len

        # Smooth C^2 boundary blend at interior edges where the clip continues.
        blend_w = np.ones(win_len, dtype=np.float64)
        margin = min(max(0, int(pad_frames)), win_len // 3)
        if margin > 0:
            ramp = _quintic_smoothstep((np.arange(margin, dtype=np.float64) + 0.5) / float(margin))
            if a > 0:
                blend_w[:margin] = np.minimum(blend_w[:margin], ramp)
            if b < T:
                blend_w[-margin:] = np.minimum(blend_w[-margin:], ramp[::-1])

        base_win = q_sm[a:b].astype(np.float64)
        blended = base_win.copy()
        blended[:, euc_cols] = (1.0 - blend_w[:, None]) * base_win[:, euc_cols] + blend_w[
            :, None
        ] * q_proj[:, euc_cols]
        blended[:, 3:7] = _slerp_quats_xyzw(base_win[:, 3:7], q_proj[:, 3:7], blend_w)

        out[a:b] = blended

    # Verify blended windows do not worsen constraints; smoothly retract locally if needed.
    out_f32 = out.astype(np.float32)
    gap_after = np.asarray(gap_fn(out_f32), dtype=np.float64)
    still_bad = _worse_frame_mask(gap_pre, gap_after, float(violation_tol))
    full_fallback = False
    if still_bad.any():
        retract_wins = extract_violation_windows(
            still_bad, pad_frames=pad_frames, merge_gap=merge_gap
        )
        if project_fn is not None:
            retracted_windows += len(retract_wins)
            retracted_frames += sum(wb - wa for wa, wb in retract_wins)
        out_f32, still_bad, full_fallback = _smooth_retract_to_pre(
            q_pre,
            out_f32,
            gap_pre,
            gap_fn,
            tol=float(violation_tol),
            euc_cols=euc_cols,
            ramp_half_width=max(2, int(pad_frames)),
        )
        if full_fallback:
            retracted_windows = max(retracted_windows, 1)
            retracted_frames = T

    return SmootherResult(
        joint_q=out_f32,
        applied=not full_fallback,
        chunks=chunks,
        gn_iters=gn_iters,
        violated_frames_before=viol_before,
        projected_windows=projected_windows,
        projected_frames=projected_frames,
        violated_frames_after=int(still_bad.sum()),
        window_buckets_used=tuple(buckets_used),
        retracted_windows=retracted_windows,
        retracted_frames=retracted_frames,
        full_retraction_fallback=full_fallback,
    )
