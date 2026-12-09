# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
#
# Elbow-plane arm orientation formulation adapted from EMR (Apache-2.0):
# https://github.com/Beat-in-our-hearts/EMR
"""Dual rest-frame elbow-plane arm rotations for arbitrary source skeletons.

Implements Section 3 Invariant 4 of the EMR-in-hhtools architecture:

* Builds **separate** rest-pose bases ``B_s`` (shoulder native frame) and ``B_e``
  (elbow native frame) sharing the same world elbow-hinge axis ``h_0`` so that
  skeletons whose shoulder and elbow bones use different local coordinate axes
  (BVH, SOMA, Mixamo, Xsens, GLB, SMPL/SMPL-X) satisfy strict rest-pose
  identity: ``R_upper(rest) == R_{s,0}`` and ``R_fore(rest) == R_{e,0}``.
* Blends between the raw shoulder twist fallback and the kinematic elbow-plane
  hinge axis via exact **spherical geodesic (angular) interpolation** on the
  unit circle orthogonal to the upper-arm axis ``u`` (never linear matrix
  blending), paired with **temporal sign hysteresis** to prevent 180° flips
  near full elbow extension or slight hyperextension.
* Pure NumPy (zero JAX / MuJoCo / frax imports) so it stays safe on all
  supported Python versions.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import ArrayLike, NDArray

from hhtools.core.math import quaternion as Q
from hhtools.core.motion import Motion

__all__ = [
    "DualArmRestBasis",
    "apply_bone_arm_rotations",
    "bone_arm_rotations_for_side",
    "compute_dual_arm_rest_basis",
    "estimate_dual_arm_rest_basis_from_clip",
    "orthonormal_frame",
    "resolve_canonical_bone_indices",
]

_EPS = 1e-9
_DEFAULT_STRAIGHT_LO_DEG = 8.0
_DEFAULT_STRAIGHT_LO_SIN = math.sin(math.radians(_DEFAULT_STRAIGHT_LO_DEG))


@dataclass(frozen=True)
class DualArmRestBasis:
    """Rest-pose local bases for one arm side (shoulder + elbow native frames)."""

    b_upper: NDArray[np.float64]  # (3, 3) SO(3): frame(d_{0,s}, n_{0,s})
    b_fore: NDArray[np.float64]  # (3, 3) SO(3): frame(d_{0,e}, n_{0,e})
    d_upper_local: NDArray[np.float64]  # (3,) unit upper-arm bone in shoulder local frame
    n_upper_local: NDArray[np.float64]  # (3,) unit hinge axis in shoulder local frame
    d_fore_local: NDArray[np.float64]  # (3,) unit forearm bone in elbow local frame
    n_fore_local: NDArray[np.float64]  # (3,) unit hinge axis in elbow local frame


def _quat_xyzw_to_mat64(q: NDArray[np.float64]) -> NDArray[np.float64]:
    """Convert xyzw quaternions ``(..., 4)`` to float64 rotation matrices ``(..., 3, 3)``."""
    arr = np.asarray(q, dtype=np.float64)
    n = np.linalg.norm(arr, axis=-1, keepdims=True)
    bad = ~np.isfinite(n) | (n < _EPS)
    safe = np.where(
        bad, np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64), arr / np.where(bad, 1.0, n)
    )
    x, y, z, w = safe[..., 0], safe[..., 1], safe[..., 2], safe[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    m = np.stack(
        [
            1.0 - 2.0 * (yy + zz),
            2.0 * (xy - wz),
            2.0 * (xz + wy),
            2.0 * (xy + wz),
            1.0 - 2.0 * (xx + zz),
            2.0 * (yz - wx),
            2.0 * (xz - wy),
            2.0 * (yz + wx),
            1.0 - 2.0 * (xx + yy),
        ],
        axis=-1,
    )
    return m.reshape((*arr.shape[:-1], 3, 3))


def _mat64_to_quat_xyzw(mat: NDArray[np.float64]) -> NDArray[np.float64]:
    """Convert float64 SO(3) matrices ``(..., 3, 3)`` to unit xyzw float64 quaternions."""
    m = np.asarray(mat, dtype=np.float64)
    shape = m.shape[:-2]
    m_flat = m.reshape(-1, 3, 3)
    q = np.empty((m_flat.shape[0], 4), dtype=np.float64)
    trace = m_flat[:, 0, 0] + m_flat[:, 1, 1] + m_flat[:, 2, 2]
    pos = trace > 0.0
    if np.any(pos):
        s = 0.5 / np.sqrt(np.maximum(trace[pos] + 1.0, _EPS))
        q[pos, 3] = 0.25 / s
        q[pos, 0] = (m_flat[pos, 2, 1] - m_flat[pos, 1, 2]) * s
        q[pos, 1] = (m_flat[pos, 0, 2] - m_flat[pos, 2, 0]) * s
        q[pos, 2] = (m_flat[pos, 1, 0] - m_flat[pos, 0, 1]) * s
    rem = ~pos
    if np.any(rem):
        mr = m_flat[rem]
        idx = np.argmax(np.stack([mr[:, 0, 0], mr[:, 1, 1], mr[:, 2, 2]], axis=-1), axis=-1)
        out = np.empty((mr.shape[0], 4), dtype=np.float64)
        for k in range(3):
            sel = idx == k
            if not np.any(sel):
                continue
            mk = mr[sel]
            if k == 0:
                s = 2.0 * np.sqrt(np.maximum(1.0 + mk[:, 0, 0] - mk[:, 1, 1] - mk[:, 2, 2], _EPS))
                out[sel, 0] = 0.25 * s
                out[sel, 1] = (mk[:, 0, 1] + mk[:, 1, 0]) / s
                out[sel, 2] = (mk[:, 0, 2] + mk[:, 2, 0]) / s
                out[sel, 3] = (mk[:, 2, 1] - mk[:, 1, 2]) / s
            elif k == 1:
                s = 2.0 * np.sqrt(np.maximum(1.0 - mk[:, 0, 0] + mk[:, 1, 1] - mk[:, 2, 2], _EPS))
                out[sel, 0] = (mk[:, 0, 1] + mk[:, 1, 0]) / s
                out[sel, 1] = 0.25 * s
                out[sel, 2] = (mk[:, 1, 2] + mk[:, 2, 1]) / s
                out[sel, 3] = (mk[:, 0, 2] - mk[:, 2, 0]) / s
            else:
                s = 2.0 * np.sqrt(np.maximum(1.0 - mk[:, 0, 0] - mk[:, 1, 1] + mk[:, 2, 2], _EPS))
                out[sel, 0] = (mk[:, 0, 2] + mk[:, 2, 0]) / s
                out[sel, 1] = (mk[:, 1, 2] + mk[:, 2, 1]) / s
                out[sel, 2] = 0.25 * s
                out[sel, 3] = (mk[:, 1, 0] - mk[:, 0, 1]) / s
        q[rem] = out
    norms = np.linalg.norm(q, axis=-1, keepdims=True)
    bad = ~np.isfinite(norms) | (norms < _EPS)
    q = np.where(
        bad, np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64), q / np.where(bad, 1.0, norms)
    )
    return q.reshape((*shape, 4))


def _unit3(v: NDArray[np.float64]) -> tuple[NDArray[np.float64], float]:
    vec = np.asarray(v, dtype=np.float64).reshape(3)
    norm = float(np.linalg.norm(vec))
    if not math.isfinite(norm) or norm < _EPS:
        return np.zeros(3, dtype=np.float64), 0.0
    return vec / norm, norm


def _arbitrary_perp(u: NDArray[np.float64]) -> NDArray[np.float64]:
    """Deterministic unit vector orthogonal to unit vector ``u``."""
    axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(u, axis))) > 0.9:
        axis = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    p = axis - float(np.dot(axis, u)) * u
    p_unit, _ = _unit3(p)
    return p_unit


def _project_perp(
    vec: NDArray[np.float64], u: NDArray[np.float64]
) -> tuple[NDArray[np.float64], float]:
    proj = np.asarray(vec, dtype=np.float64).reshape(3) - float(np.dot(vec, u)) * u
    return _unit3(proj)


def orthonormal_frame(primary: ArrayLike, secondary: ArrayLike) -> NDArray[np.float64]:
    """Construct a right-handed ``SO(3)`` frame ``[e1, e2, e3]`` from ``(primary, secondary)``.

    ``e1 = unit(primary)``, ``e2 = unit(secondary - (secondary · e1) e1)``,
    ``e3 = e1 × e2``. Falls back deterministically if ``secondary`` is parallel
    to ``primary``.
    """
    e1, n1 = _unit3(np.asarray(primary, dtype=np.float64))
    if n1 < _EPS:
        return np.eye(3, dtype=np.float64)
    e2, n2 = _project_perp(np.asarray(secondary, dtype=np.float64), e1)
    if n2 < _EPS:
        e2 = _arbitrary_perp(e1)
    e3 = np.cross(e1, e2)
    e3, _ = _unit3(e3)
    return np.column_stack((e1, e2, e3))


def _quintic_smoothstep(x: float) -> float:
    t = min(max(float(x), 0.0), 1.0)
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def _orthonormal_frame_batch(
    primary: NDArray[np.float64],
    secondary: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Vectorized right-handed ``SO(3)`` frames ``(F, 3, 3)`` matching :func:`orthonormal_frame`."""
    n = primary.shape[0]
    p = np.asarray(primary, dtype=np.float64)
    s = np.asarray(secondary, dtype=np.float64)

    n1 = np.linalg.norm(p, axis=-1)
    ok1 = np.isfinite(n1) & (n1 >= _EPS)
    e1 = np.where(ok1[:, None], p / np.where(ok1, n1, 1.0)[:, None], 0.0)

    proj = s - np.sum(s * e1, axis=-1, keepdims=True) * e1
    n2 = np.linalg.norm(proj, axis=-1)
    ok2 = ok1 & np.isfinite(n2) & (n2 >= _EPS)
    e2 = np.where(ok2[:, None], proj / np.where(ok2, n2, 1.0)[:, None], 0.0)

    need_arb = ok1 & (~ok2)
    if np.any(need_arb):
        u_sub = e1[need_arb]
        use_y = np.abs(u_sub[:, 0]) > 0.9
        axis = np.zeros_like(u_sub)
        axis[~use_y, 0] = 1.0
        axis[use_y, 1] = 1.0
        ap = axis - np.sum(axis * u_sub, axis=-1, keepdims=True) * u_sub
        an = np.linalg.norm(ap, axis=-1)
        a_ok = np.isfinite(an) & (an >= _EPS)
        e2[need_arb] = np.where(a_ok[:, None], ap / np.where(a_ok, an, 1.0)[:, None], 0.0)

    e3_raw = np.cross(e1, e2)
    n3 = np.linalg.norm(e3_raw, axis=-1)
    ok3 = ok1 & np.isfinite(n3) & (n3 >= _EPS)
    e3 = np.where(ok3[:, None], e3_raw / np.where(ok3, n3, 1.0)[:, None], 0.0)

    out = np.empty((n, 3, 3), dtype=np.float64)
    out[:, :, 0] = e1
    out[:, :, 1] = e2
    out[:, :, 2] = e3
    if not np.all(ok1):
        out[~ok1] = np.eye(3, dtype=np.float64)
    return out


def _infer_torso_forward_batch(
    p_left_shoulder: NDArray[np.float64],
    p_right_shoulder: NDArray[np.float64],
    p_hips: NDArray[np.float64],
    p_chest: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Vectorized ``(F, 3)`` equivalent of :func:`_infer_torso_forward`."""
    lv = p_left_shoulder - p_right_shoulder
    uv = p_chest - p_hips
    nl = np.linalg.norm(lv, axis=-1)
    nu = np.linalg.norm(uv, axis=-1)
    ok_lu = np.isfinite(nl) & (nl > _EPS) & np.isfinite(nu) & (nu > _EPS)
    left_unit = np.where(ok_lu[:, None], lv / np.where(ok_lu, nl, 1.0)[:, None], 0.0)
    up_unit = np.where(ok_lu[:, None], uv / np.where(ok_lu, nu, 1.0)[:, None], 0.0)
    c = np.cross(left_unit, up_unit)
    nf = np.linalg.norm(c, axis=-1)
    ok_f = ok_lu & np.isfinite(nf) & (nf > 1e-4)
    out = np.broadcast_to(np.array([1.0, 0.0, 0.0], dtype=np.float64), lv.shape).copy()
    if np.any(ok_f):
        out[ok_f] = c[ok_f] / nf[ok_f, None]
    return out


def _infer_torso_forward(
    p_left_shoulder: NDArray[np.float64] | None,
    p_right_shoulder: NDArray[np.float64] | None,
    p_hips: NDArray[np.float64] | None,
    p_chest: NDArray[np.float64] | None,
) -> NDArray[np.float64]:
    """Coordinate-system-invariant anatomical forward ``unit((L - R) × (chest - hips))``."""
    if (
        p_left_shoulder is not None
        and p_right_shoulder is not None
        and p_hips is not None
        and p_chest is not None
    ):
        left_vec, nl = _unit3(p_left_shoulder - p_right_shoulder)
        up_vec, nu = _unit3(p_chest - p_hips)
        if nl > _EPS and nu > _EPS:
            fwd, nf = _unit3(np.cross(left_vec, up_vec))
            if nf > 1e-4:
                return fwd
    return np.array([1.0, 0.0, 0.0], dtype=np.float64)


def compute_dual_arm_rest_basis(
    p_shoulder_0: ArrayLike,
    p_elbow_0: ArrayLike,
    p_wrist_0: ArrayLike,
    r_shoulder_0: ArrayLike,
    r_elbow_0: ArrayLike,
    *,
    forward_world_0: ArrayLike = (1.0, 0.0, 0.0),
) -> DualArmRestBasis:
    """Compute dual shoulder/elbow rest bases preserving native local frames (Invariant 4).

    At the rest pose ``(p_s0, p_e0, p_w0, R_{s,0}, R_{e,0})`` with hinge axis
    ``h_0``, this guarantees ``frame(u_0, h_0) @ B_s^T == R_{s,0}`` and
    ``frame(v_0, h_0) @ B_e^T == R_{e,0}`` even when shoulder and elbow joints
    use completely different local coordinate axes.
    """
    ps0 = np.asarray(p_shoulder_0, dtype=np.float64).reshape(3)
    pe0 = np.asarray(p_elbow_0, dtype=np.float64).reshape(3)
    pw0 = np.asarray(p_wrist_0, dtype=np.float64).reshape(3)
    rs0 = np.asarray(r_shoulder_0, dtype=np.float64).reshape(3, 3)
    re0 = np.asarray(r_elbow_0, dtype=np.float64).reshape(3, 3)
    fwd0, nf = _unit3(np.asarray(forward_world_0, dtype=np.float64))
    if nf < _EPS:
        fwd0 = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    u0, nu = _unit3(pe0 - ps0)
    if nu < _EPS:
        raise ValueError("rest upper-arm bone (elbow - shoulder) has zero length")
    v0, nv = _unit3(pw0 - pe0)
    if nv < _EPS:
        raise ValueError("rest forearm bone (wrist - elbow) has zero length")

    # Prefer actual rest bend plane when the rest pose itself has a clear bend;
    # otherwise use anatomical forward elbow flexion u_0 × f_world_0.
    bend_cross, bend_sin = _unit3(np.cross(u0, v0))
    if bend_sin >= _DEFAULT_STRAIGHT_LO_SIN:
        h0 = bend_cross
    else:
        h0, nh = _unit3(np.cross(u0, fwd0))
        if nh < 1e-4:
            h0 = _arbitrary_perp(u0)

    d_s = rs0.T @ u0
    d_s, _ = _unit3(d_s)
    n_s = rs0.T @ h0
    n_s, _ = _project_perp(n_s, d_s)

    d_e = re0.T @ v0
    d_e, _ = _unit3(d_e)
    # Same world hinge axis expressed in elbow native coordinates: R_{e,0}^T (R_{s,0} n_{0,s}).
    n_e_raw = re0.T @ (rs0 @ n_s)
    n_e, ne_norm = _project_perp(n_e_raw, d_e)
    if ne_norm < _EPS:
        n_e = _arbitrary_perp(d_e)

    b_s = orthonormal_frame(d_s, n_s)
    b_e = orthonormal_frame(d_e, n_e)
    return DualArmRestBasis(
        b_upper=b_s,
        b_fore=b_e,
        d_upper_local=d_s,
        n_upper_local=n_s,
        d_fore_local=d_e,
        n_fore_local=n_e,
    )


def estimate_dual_arm_rest_basis_from_clip(
    p_shoulder: ArrayLike,
    p_elbow: ArrayLike,
    p_wrist: ArrayLike,
    r_shoulder: ArrayLike,
    r_elbow: ArrayLike,
    *,
    forward_world: ArrayLike | None = None,
    min_bend_sin: float = _DEFAULT_STRAIGHT_LO_SIN,
) -> DualArmRestBasis:
    """Estimate dual rest bases directly from a motion clip when no rest pose is given.

    On rigid skeletons, ``R_s(t)^T (p_e(t) - p_s(t))`` and
    ``R_e(t)^T (p_w(t) - p_e(t))`` are frame-invariant local bone directions,
    and on bent frames ``R_s(t)^T (u(t) × v(t))`` / ``R_e(t)^T (u(t) × v(t))``
    cluster around the intrinsic elbow hinge axis in each bone's native frame.
    Falls back to frame 0 + torso forward direction on straight-arm clips.
    """
    ps = np.asarray(p_shoulder, dtype=np.float64)
    pe = np.asarray(p_elbow, dtype=np.float64)
    pw = np.asarray(p_wrist, dtype=np.float64)
    rs = np.asarray(r_shoulder, dtype=np.float64)
    re = np.asarray(r_elbow, dtype=np.float64)
    n_frames = ps.shape[0]
    if n_frames == 0:
        raise ValueError("cannot estimate arm rest basis from empty clip")

    fwd_arr: NDArray[np.float64] | None = None
    if forward_world is not None:
        fwd_arr = np.asarray(forward_world, dtype=np.float64)
        if fwd_arr.ndim == 1:
            fwd_arr = np.broadcast_to(fwd_arr[None, :], (n_frames, 3))

    du_raw = pe - ps
    dv_raw = pw - pe
    lu = np.linalg.norm(du_raw, axis=1)
    lv = np.linalg.norm(dv_raw, axis=1)
    valid = np.isfinite(lu) & np.isfinite(lv) & (lu > 1e-6) & (lv > 1e-6)
    if not np.any(valid):
        raise ValueError("clip has no valid non-degenerate arm frames")

    u = np.zeros_like(du_raw)
    v = np.zeros_like(dv_raw)
    u[valid] = du_raw[valid] / lu[valid, None]
    v[valid] = dv_raw[valid] / lv[valid, None]

    # Local bone directions (constant on rigid skeletons; median rejects outlier frames).
    d_s_samples = np.einsum("fji,fj->fi", rs[valid], u[valid])
    d_e_samples = np.einsum("fji,fj->fi", re[valid], v[valid])
    d_s, nds = _unit3(np.median(d_s_samples, axis=0))
    d_e, nde = _unit3(np.median(d_e_samples, axis=0))
    if nds < _EPS or nde < _EPS:
        f0 = int(np.flatnonzero(valid)[0])
        fwd0 = fwd_arr[f0] if fwd_arr is not None else np.array([1.0, 0.0, 0.0])
        return compute_dual_arm_rest_basis(
            ps[f0], pe[f0], pw[f0], rs[f0], re[f0], forward_world_0=fwd0
        )

    f0 = int(np.flatnonzero(valid)[0])
    cross = np.cross(u, v)
    sin_theta = np.linalg.norm(cross, axis=1)
    bent = valid & (sin_theta >= float(min_bend_sin))

    if np.any(bent):
        # Estimate the shoulder-local hinge axis from bent frames (upper-arm
        # orientation is unaffected by forearm pronation/supination), then map
        # that SAME rest-pose world hinge axis into the elbow rest frame via
        # R_{e,f0}^T (R_{s,f0} n_s) so rest-frame identity holds for both upper
        # arm and forearm even if later frames pronate strongly.
        c_bent = cross[bent]
        ns_acc = np.sum(np.einsum("fji,fj->fi", rs[bent], c_bent), axis=0)
        n_s, nns = _project_perp(ns_acc, d_s)
        if nns > 1e-4:
            if sin_theta[f0] >= _DEFAULT_STRAIGHT_LO_SIN:
                h0, nh0 = _unit3(cross[f0])
                if nh0 > _EPS:
                    # Keep rest-pose identity exact when frame f0 itself is bent.
                    n_s_f0, nns_f0 = _project_perp(rs[f0].T @ h0, d_s)
                    if nns_f0 > 1e-4:
                        n_s = n_s_f0
            else:
                h0, nh0 = _project_perp(rs[f0] @ n_s, u[f0])
            if nh0 > 1e-4:
                n_e, nne = _project_perp(re[f0].T @ h0, d_e)
                if nne > 1e-4:
                    return DualArmRestBasis(
                        b_upper=orthonormal_frame(d_s, n_s),
                        b_fore=orthonormal_frame(d_e, n_e),
                        d_upper_local=d_s,
                        n_upper_local=n_s,
                        d_fore_local=d_e,
                        n_fore_local=n_e,
                    )

    fwd0 = fwd_arr[f0] if fwd_arr is not None else np.array([1.0, 0.0, 0.0])
    return compute_dual_arm_rest_basis(ps[f0], pe[f0], pw[f0], rs[f0], re[f0], forward_world_0=fwd0)


def bone_arm_rotations_for_side(
    p_shoulder: ArrayLike,
    p_elbow: ArrayLike,
    p_wrist: ArrayLike,
    r_shoulder: ArrayLike,
    r_elbow: ArrayLike,
    *,
    basis: DualArmRestBasis,
    forward_world: ArrayLike | None = None,
    straight_blend_lo_deg: float = 8.0,
    straight_blend_hi_deg: float = 22.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute elbow-plane upper-arm and forearm rotation matrices for one arm.

    Args:
        p_shoulder, p_elbow, p_wrist: ``(F, 3)`` world positions.
        r_shoulder, r_elbow: ``(F, 3, 3)`` raw world rotation matrices.
        basis: Dual shoulder/elbow rest basis from :func:`compute_dual_arm_rest_basis`
            or :func:`estimate_dual_arm_rest_basis_from_clip`.
        forward_world: Optional ``(F, 3)`` or ``(3,)`` torso forward vectors used
            only as a secondary fallback if the raw shoulder axis is degenerate.
        straight_blend_lo_deg: Bend angle (deg) below which the hinge axis is
            100% raw shoulder fallback (``alpha == 0``).
        straight_blend_hi_deg: Bend angle (deg) above which the hinge axis is
            100% kinematic ``u × v`` plane normal (``alpha == 1``).

    Returns:
        ``(R_upper, R_fore)`` each ``(F, 3, 3)`` float64 ``SO(3)`` matrices.
    """
    ps = np.asarray(p_shoulder, dtype=np.float64)
    pe = np.asarray(p_elbow, dtype=np.float64)
    pw = np.asarray(p_wrist, dtype=np.float64)
    rs = np.asarray(r_shoulder, dtype=np.float64)
    re = np.asarray(r_elbow, dtype=np.float64)
    n_frames = ps.shape[0]
    if n_frames == 0:
        return np.empty((0, 3, 3), dtype=np.float64), np.empty((0, 3, 3), dtype=np.float64)

    sin_lo = math.sin(math.radians(max(0.0, float(straight_blend_lo_deg))))
    sin_hi = math.sin(
        math.radians(max(float(straight_blend_lo_deg) + 1e-3, float(straight_blend_hi_deg)))
    )

    fwd_arr: NDArray[np.float64] | None = None
    if forward_world is not None:
        fwd_arr = np.asarray(forward_world, dtype=np.float64)
        if fwd_arr.ndim == 1:
            fwd_arr = np.broadcast_to(fwd_arr[None, :], (n_frames, 3))

    b_s_t = basis.b_upper.T
    b_e_t = basis.b_fore.T
    n_upper_local = basis.n_upper_local

    du = pe - ps
    dv = pw - pe
    lu = np.linalg.norm(du, axis=-1)
    lv = np.linalg.norm(dv, axis=-1)
    valid = np.isfinite(lu) & (lu >= 1e-6) & np.isfinite(lv) & (lv >= 1e-6)
    u = np.where(valid[:, None], du / np.where(valid, lu, 1.0)[:, None], 0.0)
    v = np.where(valid[:, None], dv / np.where(valid, lv, 1.0)[:, None], 0.0)

    # Vectorized primary fallback hinge axis: raw shoulder twist projected orthogonal to u.
    raw_n = np.einsum("fij,j->fi", rs, n_upper_local)
    fb_proj = raw_n - np.sum(raw_n * u, axis=-1, keepdims=True) * u
    nh_fb = np.linalg.norm(fb_proj, axis=-1)
    fb_ok = valid & np.isfinite(nh_fb) & (nh_fb >= 1e-4)

    # Rare degenerate frames (raw shoulder axis nearly parallel to humerus) may chain via h_prev;
    # fall back to the exact sequential loop only when such a frame occurs.
    if np.any(valid & (~fb_ok)):
        return _bone_arm_rotations_sequential(
            ps, pe, pw, rs, re, b_s_t, b_e_t, n_upper_local, fwd_arr, sin_lo, sin_hi
        )

    h_fb = np.where(fb_ok[:, None], fb_proj / np.where(fb_ok, nh_fb, 1.0)[:, None], 0.0)

    cross = np.cross(u, v)
    s = np.linalg.norm(cross, axis=-1)
    x_clamped = np.clip((s - sin_lo) / (sin_hi - sin_lo), 0.0, 1.0)
    alpha = x_clamped * x_clamped * x_clamped * (x_clamped * (x_clamped * 6.0 - 15.0) + 10.0)

    straight = (~valid) | (alpha <= 0.0) | (s <= 1e-6)
    full_bend = valid & (~straight) & (alpha >= 1.0)
    in_blend = valid & (~straight) & (~full_bend)
    h_bend = np.where((~straight)[:, None], cross / np.where(~straight, s, 1.0)[:, None], 0.0)

    h_out = np.where(full_bend[:, None], h_bend, h_fb)

    blend_idxs = np.flatnonzero(in_blend)
    if blend_idxs.size > 0:
        # Only frames in the straight-to-bent transition band (and any immediately preceding
        # full-bend frame) participate in S^1 geodesic phase unwrapping.
        e_b_all = np.cross(u, h_fb)
        dot_b = np.sum(h_bend * e_b_all, axis=-1)
        dot_a = np.sum(h_bend * h_fb, axis=-1)
        phi_raw = np.arctan2(dot_b, dot_a)

        phi_vals = np.empty(blend_idxs.size, dtype=np.float64)
        two_pi = 2.0 * math.pi
        inv_two_pi = 1.0 / two_pi
        prev_t = -2
        phi_prev: float | None = None
        for k, t_idx in enumerate(blend_idxs.tolist()):
            if t_idx != prev_t + 1:
                phi_prev = (
                    float(phi_raw[t_idx - 1]) if (t_idx > 0 and full_bend[t_idx - 1]) else None
                )
            pr = float(phi_raw[t_idx])
            if phi_prev is not None:
                phi = pr + two_pi * round((phi_prev - pr) * inv_two_pi)
            else:
                phi = pr
            phi_prev = phi
            prev_t = t_idx
            phi_vals[k] = phi

        ang = alpha[blend_idxs] * phi_vals
        hb = np.cos(ang)[:, None] * h_fb[blend_idxs] + np.sin(ang)[:, None] * e_b_all[blend_idxs]
        nh_b = np.linalg.norm(hb, axis=-1)
        hb_ok = np.isfinite(nh_b) & (nh_b >= _EPS)
        h_out[blend_idxs] = np.where(
            hb_ok[:, None], hb / np.where(hb_ok, nh_b, 1.0)[:, None], h_fb[blend_idxs]
        )

    r_upper = np.einsum("fij,jk->fik", _orthonormal_frame_batch(u, h_out), b_s_t)
    r_fore = np.einsum("fij,jk->fik", _orthonormal_frame_batch(v, h_out), b_e_t)
    if not np.all(valid):
        r_upper[~valid] = rs[~valid]
        r_fore[~valid] = re[~valid]
    return r_upper, r_fore


def _bone_arm_rotations_sequential(
    ps: NDArray[np.float64],
    pe: NDArray[np.float64],
    pw: NDArray[np.float64],
    rs: NDArray[np.float64],
    re: NDArray[np.float64],
    b_s_t: NDArray[np.float64],
    b_e_t: NDArray[np.float64],
    n_upper_local: NDArray[np.float64],
    fwd_arr: NDArray[np.float64] | None,
    sin_lo: float,
    sin_hi: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    n_frames = ps.shape[0]
    r_upper = np.empty((n_frames, 3, 3), dtype=np.float64)
    r_fore = np.empty((n_frames, 3, 3), dtype=np.float64)

    h_prev: NDArray[np.float64] | None = None
    phi_prev: float | None = None

    for t in range(n_frames):
        u, lu = _unit3(pe[t] - ps[t])
        v, lv = _unit3(pw[t] - pe[t])
        if lu < 1e-6 or lv < 1e-6:
            r_upper[t] = rs[t]
            r_fore[t] = re[t]
            phi_prev = None
            continue

        h_fb, nh_fb = _project_perp(rs[t] @ n_upper_local, u)
        if nh_fb < 1e-4 and h_prev is not None:
            h_fb, nh_fb = _project_perp(h_prev, u)
        if nh_fb < 1e-4 and fwd_arr is not None:
            h_fb, nh_fb = _unit3(np.cross(u, fwd_arr[t]))
        if nh_fb < 1e-4:
            h_fb = _arbitrary_perp(u)

        cross = np.cross(u, v)
        s = float(np.linalg.norm(cross))
        alpha = _quintic_smoothstep((s - sin_lo) / (sin_hi - sin_lo))

        if alpha <= 0.0 or s <= 1e-6:
            h_out = h_fb
            phi_prev = None
        else:
            h_bend = cross / s
            e_a = h_fb
            e_b = np.cross(u, e_a)
            phi_raw = math.atan2(float(np.dot(h_bend, e_b)), float(np.dot(h_bend, e_a)))
            if alpha >= 1.0:
                h_out = h_bend
                phi_prev = phi_raw
            else:
                if phi_prev is not None:
                    phi = phi_raw + 2.0 * math.pi * round((phi_prev - phi_raw) / (2.0 * math.pi))
                else:
                    phi = phi_raw
                phi_prev = phi
                h_out = math.cos(alpha * phi) * e_a + math.sin(alpha * phi) * e_b
                h_out, nh_out = _unit3(h_out)
                if nh_out < _EPS:
                    h_out = h_fb

        h_prev = h_out
        r_upper[t] = orthonormal_frame(u, h_out) @ b_s_t
        r_fore[t] = orthonormal_frame(v, h_out) @ b_e_t

    return r_upper, r_fore


_FALLBACK_ARM_ALIASES: Mapping[str, str] = {
    "hips": "hips",
    "pelvis": "hips",
    "chest": "chest",
    "spine2": "chest",
    "spine3": "chest",
    "leftarm": "left_shoulder",
    "left_arm": "left_shoulder",
    "leftforearm": "left_elbow",
    "left_forearm": "left_elbow",
    "lefthand": "left_wrist",
    "left_hand": "left_wrist",
    "rightarm": "right_shoulder",
    "right_arm": "right_shoulder",
    "rightforearm": "right_elbow",
    "right_forearm": "right_elbow",
    "righthand": "right_wrist",
    "right_hand": "right_wrist",
}


_FALLBACK_EXTRA_ALIASES: Mapping[str, str] = {
    **_FALLBACK_ARM_ALIASES,
    "leftankle": "left_ankle",
    "leftfoot": "left_ankle",
    "l_ankle": "left_ankle",
    "l_foot": "left_ankle",
    "rightankle": "right_ankle",
    "rightfoot": "right_ankle",
    "r_ankle": "right_ankle",
    "r_foot": "right_ankle",
    "lefttoe": "left_foot",
    "lefttoebase": "left_foot",
    "lefttoeend": "left_foot",
    "l_toe": "left_foot",
    "ltoe": "left_foot",
    "righttoe": "right_foot",
    "righttoebase": "right_foot",
    "righttoeend": "right_foot",
    "r_toe": "right_foot",
    "rtoe": "right_foot",
}


def resolve_canonical_bone_indices(
    bone_names: tuple[str, ...],
    source_to_canonical: Mapping[str, str] | None = None,
    *,
    allow_fallback_aliases: bool = True,
) -> dict[str, int]:
    """Resolve ``canonical_name -> bone_index`` with exact scaler alias precedence.

    Mirrors :func:`hhtools.retarget.newton_basic.human_aliases.effectors_to_canonical_table`:
    1. When explicit ``source_to_canonical`` is supplied, it is authoritative
       (bones absent from the override map keep their own name; no auto/fallback
       re-aliasing).
    2. Otherwise :func:`auto_source_to_canonical` fills the map, with optional
       minimal lowercase fallback aliases only for still-missing canonicals on
       partial/upper-body rigs.
    3. Exact canonical name matches (``bone == canon``) win first; for
       ``left_foot`` / ``right_foot`` the last matching row wins (toe after toe
       base); all other canonicals take first-seen.
    """
    from hhtools.retarget.newton_basic.human_aliases import auto_source_to_canonical

    if source_to_canonical is not None:
        ovr = {str(k): str(v) for k, v in source_to_canonical.items()}
        rename = {b: ovr.get(b, b) for b in bone_names}
    else:
        rename = dict(auto_source_to_canonical(bone_names))

    canon_to_idx: dict[str, int] = {}
    # Pass 1: exact canonical names win.
    for idx, bname in enumerate(bone_names):
        cname = rename.get(bname, bname)
        if bname == cname:
            canon_to_idx[cname] = idx
    # Pass 2: aliases (last-row wins for toes, first-seen for everything else).
    for idx, bname in enumerate(bone_names):
        cname = rename.get(bname, bname)
        if cname in ("left_foot", "right_foot"):
            canon_to_idx[cname] = idx
        elif cname not in canon_to_idx:
            canon_to_idx[cname] = idx

    # Pass 3: partial/custom rig fallback only when no explicit override was provided.
    if source_to_canonical is None and allow_fallback_aliases:
        resolved_primary = set(canon_to_idx.keys())
        for idx, bname in enumerate(bone_names):
            fb = _FALLBACK_EXTRA_ALIASES.get(bname.lower())
            if fb is None:
                continue
            if fb in ("left_foot", "right_foot"):
                # Don't overwrite an explicit toe bone already resolved in passes 1–2,
                # and don't alias the ankle bone onto the toe canonical; within fallback
                # aliases, last matching toe row wins (toe after toe base).
                ankle_key = "left_ankle" if fb == "left_foot" else "right_ankle"
                if canon_to_idx.get(ankle_key) != idx and fb not in resolved_primary:
                    canon_to_idx[fb] = idx
            elif fb not in canon_to_idx:
                canon_to_idx[fb] = idx
    return canon_to_idx


def _resolve_canonical_indices(
    bone_names: tuple[str, ...],
    source_to_canonical: Mapping[str, str] | None = None,
) -> dict[str, int]:
    return resolve_canonical_bone_indices(bone_names, source_to_canonical)


def _is_position_only_quats(quats: NDArray) -> bool:
    if quats.size == 0:
        return True
    arr = np.asarray(quats, dtype=np.float64).reshape(-1, 4)
    # Identity xyzw is (0, 0, 0, ±1).
    return bool(np.all(np.abs(arr[:, :3]) < 1e-5))


def apply_bone_arm_rotations(
    motion: Motion,
    *,
    source_to_canonical: Mapping[str, str] | None = None,
    rest_motion: Motion | None = None,
    rest_pose: object | None = None,
    straight_blend_lo_deg: float = 8.0,
    straight_blend_hi_deg: float = 22.0,
) -> Motion:
    """Return a copy of ``motion`` with elbow-plane shoulder & elbow rotations.

    Operates strictly in source skeleton space (before ``HumanToRobotScaler``
    and ``q_offset``). Skips cleanly and returns ``motion`` unchanged when
    ``motion`` is empty, position-only, or lacks shoulder/elbow/wrist chains.

    When ``rest_motion`` or ``rest_pose`` (a ``SourceRestPose`` snapshot from
    calibration) is provided, the dual shoulder/elbow rest basis is derived from
    that exact calibrated rest pose so ``R_upper(rest) == R_{s,rest}`` and
    ``R_fore(rest) == R_{e,rest}`` match ``q_offset`` to machine precision.
    """
    if motion.num_frames == 0 or _is_position_only_quats(motion.quaternions):
        return motion

    bones = tuple(motion.hierarchy.bone_names)
    c2i = _resolve_canonical_indices(bones, source_to_canonical)

    has_left = all(k in c2i for k in ("left_shoulder", "left_elbow", "left_wrist"))
    has_right = all(k in c2i for k in ("right_shoulder", "right_elbow", "right_wrist"))
    if not (has_left or has_right):
        return motion

    pos = np.asarray(motion.positions, dtype=np.float64)
    quats_in = np.asarray(motion.quaternions, dtype=np.float64)
    n_frames = pos.shape[0]

    # Per-frame torso forward direction (if torso landmarks are available).
    fwd_world: NDArray[np.float64] | None = None
    if all(k in c2i for k in ("left_shoulder", "right_shoulder", "hips", "chest")):
        ils, irs, ihip, ich = (
            c2i["left_shoulder"],
            c2i["right_shoulder"],
            c2i["hips"],
            c2i["chest"],
        )
        fwd_world = _infer_torso_forward_batch(pos[:, ils], pos[:, irs], pos[:, ihip], pos[:, ich])

    rest_c2i: dict[str, int] | None = None
    rest_pos0: NDArray[np.float64] | None = None
    rest_q0: NDArray[np.float64] | None = None
    rest_fwd0: NDArray[np.float64] | None = None
    if rest_motion is not None and rest_motion.num_frames > 0:
        rest_c2i = _resolve_canonical_indices(
            tuple(rest_motion.hierarchy.bone_names), source_to_canonical
        )
        rest_pos0 = np.asarray(rest_motion.positions[0], dtype=np.float64)
        rest_q0 = np.asarray(rest_motion.quaternions[0], dtype=np.float64)
    elif rest_pose is not None:
        rp_bones = getattr(rest_pose, "bone_names", None)
        rp_pos = getattr(rest_pose, "positions", None)
        rp_q = getattr(rest_pose, "quaternions", None)
        if rp_bones is not None and rp_pos is not None and rp_q is not None:
            rest_c2i = _resolve_canonical_indices(tuple(rp_bones), source_to_canonical)
            rest_pos0 = np.asarray(rp_pos, dtype=np.float64)
            rest_q0 = np.asarray(rp_q, dtype=np.float64)
    if rest_c2i is not None and rest_pos0 is not None:
        rest_fwd0 = _infer_torso_forward(
            rest_pos0[rest_c2i["left_shoulder"]] if "left_shoulder" in rest_c2i else None,
            rest_pos0[rest_c2i["right_shoulder"]] if "right_shoulder" in rest_c2i else None,
            rest_pos0[rest_c2i["hips"]] if "hips" in rest_c2i else None,
            rest_pos0[rest_c2i["chest"]] if "chest" in rest_c2i else None,
        )

    quats_out = np.array(motion.quaternions, copy=True)
    out_dtype = quats_out.dtype
    changed = False

    for side in ("left", "right"):
        sk, ek, wk = f"{side}_shoulder", f"{side}_elbow", f"{side}_wrist"
        if not (sk in c2i and ek in c2i and wk in c2i):
            continue
        is_, ie, iw = c2i[sk], c2i[ek], c2i[wk]
        ps = pos[:, is_, :]
        pe = pos[:, ie, :]
        pw = pos[:, iw, :]
        rs = _quat_xyzw_to_mat64(quats_in[:, is_, :])
        re = _quat_xyzw_to_mat64(quats_in[:, ie, :])

        basis: DualArmRestBasis | None = None
        if (
            rest_c2i is not None
            and rest_pos0 is not None
            and rest_q0 is not None
            and sk in rest_c2i
            and ek in rest_c2i
            and wk in rest_c2i
        ):
            try:
                basis = compute_dual_arm_rest_basis(
                    rest_pos0[rest_c2i[sk]],
                    rest_pos0[rest_c2i[ek]],
                    rest_pos0[rest_c2i[wk]],
                    _quat_xyzw_to_mat64(rest_q0[rest_c2i[sk]]),
                    _quat_xyzw_to_mat64(rest_q0[rest_c2i[ek]]),
                    forward_world_0=rest_fwd0 if rest_fwd0 is not None else (1.0, 0.0, 0.0),
                )
            except ValueError:
                basis = None
        if basis is None:
            try:
                basis = estimate_dual_arm_rest_basis_from_clip(
                    ps, pe, pw, rs, re, forward_world=fwd_world
                )
            except ValueError:
                continue

        r_up, r_fo = bone_arm_rotations_for_side(
            ps,
            pe,
            pw,
            rs,
            re,
            basis=basis,
            forward_world=fwd_world,
            straight_blend_lo_deg=straight_blend_lo_deg,
            straight_blend_hi_deg=straight_blend_hi_deg,
        )
        q_up = _mat64_to_quat_xyzw(r_up)
        q_fo = _mat64_to_quat_xyzw(r_fo)
        # Align frame-0 sign with original input quaternion, then enforce temporal continuity.
        if float(np.dot(q_up[0], quats_in[0, is_])) < 0.0:
            q_up[0] *= -1.0
        if float(np.dot(q_fo[0], quats_in[0, ie])) < 0.0:
            q_fo[0] *= -1.0
        q_up = Q.ensure_continuous(q_up)
        q_fo = Q.ensure_continuous(q_fo)
        quats_out[:, is_, :] = q_up.astype(out_dtype)
        quats_out[:, ie, :] = q_fo.astype(out_dtype)
        changed = True

    if not changed:
        return motion

    return replace(
        motion,
        positions=motion.positions.copy(),
        quaternions=quats_out,
        meta=dict(motion.meta),
    )
