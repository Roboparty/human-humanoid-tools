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
  blending). Resolve opposite hinge directions symmetrically and keep the
  interpolation arc continuous inside each deep-bend transition.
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
_DEFAULT_BLEND_DEG = 35.0
_DEEP_BEND_GUARD_LO_RAD = math.radians(40.0)
_DEEP_BEND_GUARD_HI_RAD = math.radians(60.0)


def _emr_soft_hinge_batch(
    u: NDArray[np.float64],
    v: NDArray[np.float64],
    own: NDArray[np.float64],
    *,
    blend_deg: float = _DEFAULT_BLEND_DEG,
    tie_sign: float = 1.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """EMR soft signed-angle blend for the elbow hinge axis ``(F, 3)``.

    Returns ``(h_upper, h_fore, up)`` where ``h_upper`` is strictly unit and
    orthogonal to ``u``, and ``h_fore`` is guarded orthogonal to ``v`` (falling
    back to ``up = unit(u × v)`` when ``h_upper`` aligns with ``v``). Uses the
    monotonic bend angle ``beta = atan2(||u × v||, u · v)`` so deep flexion
    ``> 145°`` never re-enters the straight-arm blend band, and interpolates the
    hinge angle directly on ``S^1 ⟂ u`` across the ``40–60°`` deep-bend guard so
    the unit hinge vector never crosses zero even when ``own ≈ -up``.
    """
    cross = np.cross(u, v)
    s = np.linalg.norm(cross, axis=-1, keepdims=True)
    dot_uv = np.sum(u * v, axis=-1, keepdims=True)
    beta = np.arctan2(s, dot_uv)

    has_plane = s > 1e-6
    up = np.where(has_plane, cross / np.where(has_plane, s, 1.0), own)

    # Orthonormal circle basis (own_u, e_perp) in the plane orthogonal to u.
    own_raw = own - np.sum(own * u, axis=-1, keepdims=True) * u
    own_n = np.linalg.norm(own_raw, axis=-1, keepdims=True)
    own_ok = np.isfinite(own_n) & (own_n >= 1e-6)
    own_u = np.where(own_ok, own_raw / np.where(own_ok, own_n, 1.0), up)
    e_perp_raw = np.cross(u, own_u)
    e_perp_n = np.linalg.norm(e_perp_raw, axis=-1, keepdims=True)
    e_perp_ok = np.isfinite(e_perp_n) & (e_perp_n >= 1e-6)
    e_perp = np.where(e_perp_ok, e_perp_raw / np.where(e_perp_ok, e_perp_n, 1.0), 0.0)

    k = max(math.sin(math.radians(max(1e-3, min(89.0, float(blend_deg))))), 1e-4)
    # Match sin(beta) identically for 0..90 deg and saturate at 1.0 for 90..175 deg so
    # deep elbow flexion never re-enters the straight-arm blend band.
    p_mag = np.where(s < 1e-4, s, np.sin(np.minimum(beta, 0.5 * math.pi)))
    t_bend = np.clip(p_mag / k, 0.0, 1.0)
    w_bend = t_bend / np.maximum(t_bend + (1.0 - t_bend) ** 2, _EPS)

    cos_c = np.clip(np.sum(up * own_u, axis=-1, keepdims=True), -1.0, 1.0)
    sin_c = np.sum(up * e_perp, axis=-1, keepdims=True)
    delta_pos = np.arctan2(sin_c, cos_c)

    # EMR nearest-plane signed angle in [-pi/2, +pi/2], scaled by trust = clip(|cos|/0.5, 0, 1)
    # so it stays smooth across cos == 0 (90 deg) and immune to straight-arm hyperextension flips.
    trust = np.clip(np.abs(cos_c) / 0.5, 0.0, 1.0)
    delta_nearest = np.where(
        cos_c >= 0.0,
        np.arctan2(sin_c, cos_c),
        np.arctan2(-sin_c, -cos_c),
    )
    theta_emr = w_bend * (trust * delta_nearest)

    # Above 40..60 deg flexion a human elbow cannot hyperextend; smoothly rotate on S^1 ⟂ u
    # from theta_emr to delta_pos (+up) with unit norm everywhere (zero-crossing impossible).
    u_deep = np.where(
        s >= 1e-4,
        np.clip(
            (beta - _DEEP_BEND_GUARD_LO_RAD) / (_DEEP_BEND_GUARD_HI_RAD - _DEEP_BEND_GUARD_LO_RAD),
            0.0,
            1.0,
        ),
        0.0,
    )
    g_deep = u_deep * u_deep * (3.0 - 2.0 * u_deep)
    # Resolve antipodal ties between the two *interpolated endpoints*. With a
    # trusted nearest plane, theta_emr points exactly opposite +up even when
    # the raw shoulder axis is only nearly antipodal. Choosing the arc from
    # the raw twist then turns a harmless ±π wrap into a π flip at 50°.
    turn = delta_pos - theta_emr
    tied = np.abs(np.abs(turn) - math.pi) < 1e-12
    turn = np.where(tied, math.copysign(math.pi, tie_sign), turn)

    # At the edge of the tied region the chosen arc can differ from its
    # neighbour by a full turn. Unwrap only within a continuous blend and
    # anchor at the least ambiguous frame. Neither endpoint carries history.
    blending = (g_deep[:, 0] > 0.0) & (g_deep[:, 0] < 1.0)
    wraps = np.abs(np.diff(turn[:, 0])) > math.pi
    if np.any(blending[1:] & blending[:-1] & wraps):
        edges = np.flatnonzero(np.diff(blending, prepend=False, append=False))
        for start, stop in edges.reshape(-1, 2):
            arc = turn[start:stop, 0]
            anchor = np.argmin(np.abs(arc))
            continuous = np.unwrap(arc)
            arc[:] = continuous + (arc[anchor] - continuous[anchor])
    theta = theta_emr + g_deep * turn

    hinge = np.cos(theta) * own_u + np.sin(theta) * e_perp

    # Guard upper-arm projection orthogonal to u.
    hu_raw = hinge - np.sum(hinge * u, axis=-1, keepdims=True) * u
    hu_norm = np.linalg.norm(hu_raw, axis=-1, keepdims=True)
    hu_ok = np.isfinite(hu_norm) & (hu_norm >= 1e-3)
    h_upper = np.where(hu_ok, hu_raw / np.where(hu_ok, hu_norm, 1.0), own_u)

    # Guard forearm projection orthogonal to v (when hinge || v, fall back to up).
    hf_raw = h_upper - np.sum(h_upper * v, axis=-1, keepdims=True) * v
    hf_norm = np.linalg.norm(hf_raw, axis=-1, keepdims=True)
    hf_ok = np.isfinite(hf_norm) & (hf_norm >= 1e-3)
    up_perp_v = up - np.sum(up * v, axis=-1, keepdims=True) * v
    up_v_norm = np.linalg.norm(up_perp_v, axis=-1, keepdims=True)
    up_v_ok = has_plane & np.isfinite(up_v_norm) & (up_v_norm >= 1e-3)
    up_v_unit = np.where(up_v_ok, up_perp_v / np.where(up_v_ok, up_v_norm, 1.0), h_upper)
    h_fore = np.where(hf_ok, hf_raw / np.where(hf_ok, hf_norm, 1.0), up_v_unit)
    return h_upper, h_fore, up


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
    blend_deg: float = _DEFAULT_BLEND_DEG,
    tie_sign: float = 1.0,
) -> DualArmRestBasis:
    """Compute dual shoulder/elbow rest bases preserving native local frames (Invariant 4).

    Evaluates the exact runtime EMR soft-hinge blend at the rest pose so that
    ``frame(u_0, h_upper_0) @ B_s^T == R_{s,0}`` and
    ``frame(v_0, h_fore_0) @ B_e^T == R_{e,0}`` to machine precision across straight,
    slightly bent (e.g. SMPL-X), and bent rest poses even when shoulder and elbow
    joints use different local coordinate conventions.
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

    # Define shoulder-local fallback hinge axis n_s: prefer actual rest bend plane when
    # the rest pose has a clear bend; otherwise anatomical forward flexion u_0 × fwd_0.
    bend_cross, bend_sin = _unit3(np.cross(u0, v0))
    if bend_sin >= _DEFAULT_STRAIGHT_LO_SIN:
        h0_fb = bend_cross
    else:
        h0_fb, nh = _unit3(np.cross(u0, fwd0))
        if nh < 1e-4:
            h0_fb = _arbitrary_perp(u0)

    d_s = rs0.T @ u0
    d_s, _ = _unit3(d_s)
    n_s = rs0.T @ h0_fb
    n_s, _ = _project_perp(n_s, d_s)

    d_e = re0.T @ v0
    d_e, _ = _unit3(d_e)

    # Evaluate the EXACT runtime soft-hinge blend at rest so rest-pose closure is exact.
    own0, _ = _project_perp(rs0 @ n_s, u0)
    hu0_arr, hf0_arr, _ = _emr_soft_hinge_batch(
        u0[None, :], v0[None, :], own0[None, :], blend_deg=blend_deg, tie_sign=tie_sign
    )
    hu0 = hu0_arr[0]
    hf0 = hf0_arr[0]

    # Exact rest-pose bases: frame(u0, hu0) @ B_s^T == R_{s,0} <=> B_s = R_{s,0}^T @ frame(u0, hu0)
    b_s = rs0.T @ orthonormal_frame(u0, hu0)
    b_e = re0.T @ orthonormal_frame(v0, hf0)
    n_e, ne_norm = _project_perp(re0.T @ hf0, d_e)
    if ne_norm < _EPS:
        n_e = _arbitrary_perp(d_e)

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
    blend_deg: float = _DEFAULT_BLEND_DEG,
    straight_blend_lo_deg: float | None = None,
    straight_blend_hi_deg: float | None = None,
    tie_sign: float = 1.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute EMR soft-blended upper-arm and forearm rotation matrices.

    Pass frames in temporal order. If the signed arc wraps within a continuous
    40–60° elbow-bend transition, adjacent frames disambiguate the turn. Splitting
    a clip inside that transition can therefore select a different arc.

    Args:
        p_shoulder, p_elbow, p_wrist: ``(F, 3)`` world positions.
        r_shoulder, r_elbow: ``(F, 3, 3)`` raw world rotation matrices.
        basis: Dual shoulder/elbow rest basis from :func:`compute_dual_arm_rest_basis`
            or :func:`estimate_dual_arm_rest_basis_from_clip`.
        forward_world: Optional ``(F, 3)`` or ``(3,)`` torso forward vectors used
            only as a secondary fallback if the raw shoulder axis is degenerate.
        blend_deg: Elbow bend angle (deg) below which the hinge axis smoothly blends
            into the shoulder's own implied hinge axis (EMR default: ``35.0`` deg).
        straight_blend_lo_deg, straight_blend_hi_deg: Deprecated legacy keyword
            arguments accepted for backwards compatibility (if ``straight_blend_hi_deg``
            is explicitly supplied without ``blend_deg``, it sets the blend angle).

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

    eff_blend_deg = float(blend_deg)
    if straight_blend_hi_deg is not None and blend_deg == _DEFAULT_BLEND_DEG:
        eff_blend_deg = max(float(straight_blend_hi_deg), 1.0)
    _ = straight_blend_lo_deg  # retained for signature backwards compatibility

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

    # Primary fallback hinge axis: raw shoulder twist projected orthogonal to u.
    raw_n = np.einsum("fij,j->fi", rs, n_upper_local)
    fb_proj = raw_n - np.sum(raw_n * u, axis=-1, keepdims=True) * u
    nh_fb = np.linalg.norm(fb_proj, axis=-1)
    fb_ok = valid & np.isfinite(nh_fb) & (nh_fb >= 1e-4)
    h_fb = np.where(fb_ok[:, None], fb_proj / np.where(fb_ok, nh_fb, 1.0)[:, None], 0.0)

    # Stateless fallback for rare degenerate frames where raw shoulder axis is parallel to u.
    degen_idxs = np.flatnonzero(valid & (~fb_ok))
    for t_idx in degen_idxs.tolist():
        ut = u[t_idx]
        ht = np.zeros(3, dtype=np.float64)
        nh = 0.0
        if fwd_arr is not None:
            ht, nh = _unit3(np.cross(ut, fwd_arr[t_idx]))
        if nh < 1e-4:
            ht = _arbitrary_perp(ut)
        h_fb[t_idx] = ht

    h_upper, h_fore, _ = _emr_soft_hinge_batch(
        u, v, h_fb, blend_deg=eff_blend_deg, tie_sign=tie_sign
    )

    r_upper = np.einsum("fij,jk->fik", _orthonormal_frame_batch(u, h_upper), b_s_t)
    r_fore = np.einsum("fij,jk->fik", _orthonormal_frame_batch(v, h_fore), b_e_t)
    if not np.all(valid):
        r_upper[~valid] = rs[~valid]
        r_fore[~valid] = re[~valid]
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
    hierarchy: object | None = None,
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
    4. When ``hierarchy`` is provided and auto-aliasing produces multiple candidates
       for ``left_shoulder`` / ``right_shoulder`` (e.g. GLB rigs with both clavicle
       ``b_l_shoulder`` and humerus ``b_l_arm``), prefer the candidate that is the
       direct parent of the same-side elbow bone.
    """
    from hhtools.retarget.newton_basic.human_aliases import auto_source_to_canonical

    if source_to_canonical is not None:
        ovr = {str(k): str(v) for k, v in source_to_canonical.items()}
        rename = {b: ovr.get(b, b) for b in bone_names}
    else:
        rename = dict(auto_source_to_canonical(bone_names))

    canon_to_idx: dict[str, int] = {}
    candidates_by_canon: dict[str, list[int]] = {}
    # Pass 1: exact canonical names win.
    for idx, bname in enumerate(bone_names):
        cname = rename.get(bname, bname)
        candidates_by_canon.setdefault(cname, []).append(idx)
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

    # Pass 4: disambiguate clavicle vs humerus shoulder aliases using skeleton hierarchy
    # (only on auto-aliased rigs where no exact canonical name existed).
    parent_indices = getattr(hierarchy, "parent_indices", None)
    if source_to_canonical is None and parent_indices is not None:
        for side in ("left", "right"):
            sk, ek = f"{side}_shoulder", f"{side}_elbow"
            cands = candidates_by_canon.get(sk, [])
            if len(cands) > 1 and ek in canon_to_idx and sk not in bone_names:
                elbow_idx = canon_to_idx[ek]
                if 0 <= elbow_idx < len(parent_indices):
                    p_elbow = int(parent_indices[elbow_idx])
                    if p_elbow in cands:
                        canon_to_idx[sk] = p_elbow
    return canon_to_idx


def _resolve_canonical_indices(
    bone_names: tuple[str, ...],
    source_to_canonical: Mapping[str, str] | None = None,
    *,
    hierarchy: object | None = None,
) -> dict[str, int]:
    return resolve_canonical_bone_indices(bone_names, source_to_canonical, hierarchy=hierarchy)


def _is_position_only_quats(quats: NDArray) -> bool:
    if quats.size == 0:
        return True
    arr = np.asarray(quats, dtype=np.float64).reshape(-1, 4)
    # Identity xyzw is (0, 0, 0, ±1).
    return bool(np.all(np.abs(arr[:, :3]) < 1e-5))


def shoulder_alias_collision_sides(
    motion: Motion,
    *,
    source_to_canonical: Mapping[str, str] | None = None,
) -> frozenset[str]:
    """Return canonical shoulders where first-wins scaler aliases differ from humerus hierarchy.

    On rigs with both clavicle (``b_l_shoulder``) and humerus (``b_l_arm``) matching the
    ``left_shoulder`` alias family, first-wins scaler mapping resolves the clavicle while
    hierarchy disambiguation resolves the humerus parent of the elbow.
    """
    bones = tuple(motion.hierarchy.bone_names)
    hier_c2i = _resolve_canonical_indices(bones, source_to_canonical, hierarchy=motion.hierarchy)
    scaler_c2i = _resolve_canonical_indices(bones, source_to_canonical, hierarchy=None)
    colliding: list[str] = []
    for side in ("left", "right"):
        sk = f"{side}_shoulder"
        if sk in hier_c2i and sk in scaler_c2i and hier_c2i[sk] != scaler_c2i[sk]:
            colliding.append(sk)
    return frozenset(colliding)


def apply_bone_arm_rotations(
    motion: Motion,
    *,
    source_to_canonical: Mapping[str, str] | None = None,
    rest_motion: Motion | None = None,
    rest_pose: object | None = None,
    blend_deg: float = _DEFAULT_BLEND_DEG,
    straight_blend_lo_deg: float | None = None,
    straight_blend_hi_deg: float | None = None,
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

    eff_blend_deg = float(blend_deg)
    if straight_blend_hi_deg is not None and blend_deg == _DEFAULT_BLEND_DEG:
        eff_blend_deg = max(float(straight_blend_hi_deg), 1.0)

    bones = tuple(motion.hierarchy.bone_names)
    c2i = _resolve_canonical_indices(bones, source_to_canonical, hierarchy=motion.hierarchy)

    has_left = all(k in c2i for k in ("left_shoulder", "left_elbow", "left_wrist"))
    has_right = all(k in c2i for k in ("right_shoulder", "right_elbow", "right_wrist"))
    if not (has_left or has_right):
        return motion

    pos = np.asarray(motion.positions, dtype=np.float64)
    quats_in = np.asarray(motion.quaternions, dtype=np.float64)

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
    rest_bones_t: tuple[str, ...] = ()
    rest_pos0: NDArray[np.float64] | None = None
    rest_q0: NDArray[np.float64] | None = None
    rest_fwd0: NDArray[np.float64] | None = None
    if rest_motion is not None and rest_motion.num_frames > 0:
        rest_bones_t = tuple(rest_motion.hierarchy.bone_names)
        rest_c2i = _resolve_canonical_indices(
            rest_bones_t, source_to_canonical, hierarchy=rest_motion.hierarchy
        )
        rest_pos0 = np.asarray(rest_motion.positions[0], dtype=np.float64)
        rest_q0 = np.asarray(rest_motion.quaternions[0], dtype=np.float64)
    elif rest_pose is not None:
        rp_bones = getattr(rest_pose, "bone_names", None)
        rp_pos = getattr(rest_pose, "positions", None)
        rp_q = getattr(rest_pose, "quaternions", None)
        if rp_bones is not None and rp_pos is not None and rp_q is not None:
            rest_bones_t = tuple(rp_bones)
            rest_c2i = _resolve_canonical_indices(rest_bones_t, source_to_canonical)
            rest_pos0 = np.asarray(rp_pos, dtype=np.float64)
            rest_q0 = np.asarray(rp_q, dtype=np.float64)
    rest_name_to_idx = {name: idx for idx, name in enumerate(rest_bones_t)}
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
        tie_sign = 1.0 if side == "left" else -1.0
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
            # When rest_pose lacks hierarchy (SourceRestPose snapshot) and the motion has
            # clavicle+humerus alias collisions, match the exact humerus bone name if present.
            r_s_idx = rest_name_to_idx.get(bones[is_], rest_c2i[sk])
            r_e_idx = rest_name_to_idx.get(bones[ie], rest_c2i[ek])
            r_w_idx = rest_name_to_idx.get(bones[iw], rest_c2i[wk])
            try:
                basis = compute_dual_arm_rest_basis(
                    rest_pos0[r_s_idx],
                    rest_pos0[r_e_idx],
                    rest_pos0[r_w_idx],
                    _quat_xyzw_to_mat64(rest_q0[r_s_idx]),
                    _quat_xyzw_to_mat64(rest_q0[r_e_idx]),
                    forward_world_0=rest_fwd0 if rest_fwd0 is not None else (1.0, 0.0, 0.0),
                    blend_deg=eff_blend_deg,
                    tie_sign=tie_sign,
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
            blend_deg=eff_blend_deg,
            straight_blend_lo_deg=straight_blend_lo_deg,
            straight_blend_hi_deg=straight_blend_hi_deg,
            tie_sign=tie_sign,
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
        # Write strictly back to the true humerus (is_) and forearm (ie) bones; never
        # overwrite a distinct clavicle slot on rigs with clavicle+humerus alias collisions.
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
