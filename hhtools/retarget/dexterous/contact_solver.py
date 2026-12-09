# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
# Adapted in part from Extreme Motion Retargeting (EMR, Apache-2.0).
"""Contact-anchored dexterous hand SQP solver (HM mode, EMR CARD Eq. 1).

Solves per-frame dexterous hand retargeting from semantic :class:`HandContactAnchors`
and 21-keypoint human hand motion on ``frax`` + ``JAX (CPU float64)`` + ``elastiqp.jax``:

* Sliding pad-surface contact selection (Eq. 2) with exact tangent-plane sliding Jacobian
  for contact reach, palmar normal alignment, and consecutive-frame anti-slip;
* Non-contact fingertip apex and phalanx bone-direction style priors from human keypoints;
* Free-vs-contact prior ramping smoothly between anchor frames and free-motion frames;
* Real convex-part object collision (:class:`ObjectConvexParts`) OR automatic per-frame
  local pseudo-object convex hull built from active contact anchors when no mesh is given;
* Moving-palm convex-hull clearance, cross-finger capsule clearance, optional bimanual
  other-hand capsule clearance, velocity caps, and Savitzky-Golay output filtering.

Zero heavy top-level imports.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.signal import savgol_filter
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from hhtools.retarget.dexterous.human_hand import (
    FINGER_NAMES,
    HAND_FINGERTIP_INDICES,
    HandContactAnchors,
    HumanHandData,
)
from hhtools.retarget.dexterous.interaction_mesh import (
    ObjectConvexParts,
    _jax_helpers,
    palm_alignment,
    palm_frame,
    unwrap_rotvec,
)
from hhtools.retarget.dexterous.model import DexterousHandModel

_MM = 1000.0
_SQRT_HALF = math.sqrt(0.5)


@dataclass(frozen=True)
class ContactSolverSettings:
    """Hyperparameters for :class:`ContactAnchoredRetargeter` (HM mode)."""

    # Contact Eq. 1 weights
    w_c: float = 1.6  # contact reach weight (per mm)
    lam_cone: float = 0.25  # contact normal-cone weight multiplier
    r_cone_mm: float = 12.0  # normal-cone effective lever arm (mm)
    w_fix: float = 0.25  # consecutive-frame anti-slip weight (per mm)
    alpha_finger: float = 0.15  # Eq. 2 centerline bias for finger pads
    alpha_palm: float = 0.35  # Eq. 2 centerline bias for palm pad
    # Style & keypoint priors
    w_tip: float = 0.18  # fingertip apex prior (per mm)
    w_bone: float = 1.2  # phalanx long-axis direction prior
    contact_tip_scale: float = 0.15  # attenuate tip prior when finger has active contact
    # Temporal smoothness
    w_t: float = 0.20  # wrist translation velocity smoothness (per mm)
    w_omega: float = 8.0  # wrist rotation smoothness (per rad)
    w_theta: float = 4.0  # actuated joint smoothness (per rad)
    smooth_follow: float = 0.5  # fraction of q_init step followed in smoothness reference
    # Free vs contact tracking priors toward q_init
    prior_first: bool = True  # apply wrist & joint tracking priors on frame 0 too (EMR v0.1.9.2)
    free_wt: float = 0.45  # per mm
    free_wr: float = 18.0  # per rad
    free_wj: float = 8.0  # per rad
    contact_wt: float = 0.12  # per mm
    contact_wr: float = 8.0  # per rad
    contact_wj: float = 1.5  # per rad
    free_ramp: int = 5  # frames to ramp linearly from contact prior to free prior
    # Hard collision / clearance parameters
    delta_max_mm: float = 1.0  # allowed object penetration tolerance (mm)
    palm_margin_mm: float = 2.0  # finger-to-palm hull clearance margin (mm)
    self_margin_mm: float = 3.0  # cross-finger capsule clearance margin (mm)
    all_self_capsule_rows: bool = True  # one row per unique cross-finger capsule pair (no hopping)
    hh_margin_mm: float = 4.0  # bimanual inter-hand clearance margin (mm)
    k_near: int = 48  # closest/deepest hand surface points per frame passed to ElastiQP
    row_penalty: float = 1e5
    box_penalty: float = 1e7
    # Trust region & velocity caps
    max_iters: int = 10
    free_iters: int = 5
    step_t_m: float = 0.015
    step_rot_rad: float = 0.18
    step_joint_rad: float = 0.28
    vel_cap_t_m: float = 0.04
    vel_cap_theta_rad: float = 0.45
    reg: float = 1e-2
    qp_tol: float = 1e-6
    # Output filter
    output_sg_window: int = 7
    output_sg_order: int = 2
    # Pseudo-object (used when object_parts is None)
    pseudo_inward_m: float = 0.002
    pseudo_max_planes: int = 16


@dataclass
class ContactSolveResult:
    """Output of :meth:`ContactAnchoredRetargeter.retarget`."""

    q: NDArray[np.float64]  # (T, 6 + n_act)
    q_raw: NDArray[np.float64]
    palm_poses: NDArray[np.float64]  # (T, 4, 4)
    fingers: NDArray[np.float64]  # (T, n_act)
    active_pads: NDArray[np.bool_]  # (T, F)
    contact_err_mm: NDArray[np.float64]  # (T,) mean active-pad contact distance (mm)
    max_pen_mm: NDArray[np.float64]  # (T,) max surface penetration (mm)
    timing: dict[str, float] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)


def free_weight(active: NDArray[np.bool_], ramp: int) -> NDArray[np.float64]:
    """Per-frame no-contact weight: 0 on anchor frames, ramping linearly to 1 over ``ramp``."""
    act = np.asarray(active, dtype=bool).reshape(len(active), -1).any(axis=1)
    T = len(act)
    if T == 0:
        return np.zeros(0, dtype=np.float64)
    if not act.any():
        return np.ones(T, dtype=np.float64)
    idx = np.flatnonzero(act)
    ar = np.arange(T, dtype=np.int64)
    pos = np.searchsorted(idx, ar)
    d_right = np.where(pos < len(idx), idx[np.minimum(pos, len(idx) - 1)] - ar, T)
    d_left = np.where(pos > 0, ar - idx[np.maximum(pos - 1, 0)], T)
    d = np.minimum(d_left, d_right)
    return np.clip(d / max(int(ramp), 1), 0.0, 1.0)


def _resolve_region_pad_index(hand: DexterousHandModel, region_name: str) -> int | None:
    """Map a semantic contact region name onto ``hand.pad_links`` index (or ``None``)."""
    raw = str(region_name).strip()
    if raw in hand.pad_index:
        return hand.pad_index[raw]
    low = raw.lower()
    if low == "palm" or low.endswith("_palm"):
        return hand.pad_index.get(hand.spec.palm_link)

    for finger in FINGER_NAMES:
        f_spec = hand.spec.fingers.get(finger)
        if f_spec is None:
            continue
        aliases = (finger, "little") if finger == "pinky" else (finger,)
        matched = False
        rest = ""
        for alias in aliases:
            if low == alias:
                matched = True
                rest = "distal"
                break
            if low.startswith(alias + "_"):
                matched = True
                rest = low[len(alias) + 1 :]
                break
        if not matched:
            continue
        if rest in ("tip", "fingertip", "dist", "distal", "dp"):
            seg = "distal"
        elif rest in ("mid", "middle", "intermediate", "mp"):
            seg = "middle" if "middle" in f_spec.segment_links else "proximal"
        elif rest in ("prox", "proximal", "base", "pp"):
            seg = "proximal"
        else:
            seg = "distal"
        link = f_spec.segment_links.get(seg) or f_spec.segment_links.get("distal")
        if link is not None and link in hand.pad_index:
            return hand.pad_index[link]
    return None


def _interpolate_centerline(centerline: NDArray[np.float64], u: float) -> NDArray[np.float64]:
    """Evaluate link-local centerline ``(K, 3)`` at fractional coordinate ``u in [0, 1]``."""
    K = len(centerline)
    if K == 1:
        return centerline[0].copy()
    pos = float(np.clip(u, 0.0, 1.0)) * (K - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, K - 1)
    frac = pos - lo
    return (1.0 - frac) * centerline[lo] + frac * centerline[hi]


def map_anchors_to_pads(
    hand: DexterousHandModel,
    anchors: HandContactAnchors,
    settings: ContactSolverSettings,
) -> dict[str, NDArray[np.float64]]:
    """Merge semantic :class:`HandContactAnchors` onto ``hand.pad_links``."""
    T = anchors.num_frames
    F = len(hand.pad_links)
    active = np.zeros((T, F), dtype=np.float64)
    c = np.zeros((T, F, 3), dtype=np.float64)
    d = np.zeros((T, F, 3), dtype=np.float64)
    rho = np.zeros((T, F), dtype=np.float64)
    psi = np.zeros((T, F, 3), dtype=np.float64)
    alpha = np.full((T, F), float(settings.alpha_finger), dtype=np.float64)

    palm_pad_i = hand.pad_index.get(hand.spec.palm_link, -1)
    if 0 <= palm_pad_i < F:
        alpha[:, palm_pad_i] = float(settings.alpha_palm)

    # Group region indices by mapped pad index.
    pad_to_regions: dict[int, list[int]] = {}
    for ri, rname in enumerate(anchors.region_names):
        pidx = _resolve_region_pad_index(hand, rname)
        if pidx is not None:
            pad_to_regions.setdefault(pidx, []).append(ri)

    w_src = (
        anchors.weights
        if anchors.weights is not None
        else np.ones((T, anchors.num_regions), dtype=np.float64)
    )
    u_src = (
        anchors.u_frac
        if anchors.u_frac is not None
        else np.full((T, anchors.num_regions), 0.5, dtype=np.float64)
    )
    cl = hand.geometry.centerline  # (F, K, 3)

    for pidx in range(F):
        # Default centerline midpoint when inactive.
        psi[:, pidx, :] = _interpolate_centerline(cl[pidx], 0.5)
        r_indices = pad_to_regions.get(pidx)
        if not r_indices:
            continue
        act_sub = anchors.active[:, r_indices]  # (T, M)
        pts_sub = anchors.points[:, r_indices, :]  # (T, M, 3)
        nrm_sub = anchors.normals[:, r_indices, :]  # (T, M, 3)
        w_raw = w_src[:, r_indices]  # (T, M)
        u_raw = u_src[:, r_indices]  # (T, M)
        if np.any(act_sub):
            if not np.all(np.isfinite(pts_sub[act_sub])):
                raise ValueError("active hand contact anchor points contain non-finite values")
            if not np.all(np.isfinite(nrm_sub[act_sub])):
                raise ValueError("active hand contact anchor normals contain non-finite values")
            if not np.all(np.isfinite(w_raw[act_sub])):
                raise ValueError("active hand contact anchor weights contain non-finite values")
            if not np.all(np.isfinite(u_raw[act_sub])):
                raise ValueError("active hand contact anchor u_frac contains non-finite values")
        # Mask inactive entries BEFORE arithmetic so inactive NaNs cannot poison active sums.
        pts_clean = np.where(act_sub[..., None], pts_sub, 0.0)
        nrm_clean = np.where(act_sub[..., None], nrm_sub, 0.0)
        w_clean = np.where(act_sub, w_raw, 0.0)
        u_clean = np.where(act_sub, u_raw, 0.5)
        w_sub = np.where(act_sub, np.maximum(w_clean, 1e-6), 0.0)  # (T, M)
        any_act = act_sub.any(axis=1)
        w_sum = np.maximum(w_sub.sum(axis=1), 1e-12)
        active[:, pidx] = any_act.astype(np.float64)
        rho[:, pidx] = np.where(any_act, w_sub.max(axis=1), 0.0)
        c_avg = np.einsum("tm,tmk->tk", w_sub, pts_clean) / w_sum[:, None]
        d_raw = np.einsum("tm,tmk->tk", w_sub, nrm_clean)
        d_norm = np.linalg.norm(d_raw, axis=1, keepdims=True)
        d_unit = np.where(d_norm > 1e-9, d_raw / np.maximum(d_norm, 1e-9), 0.0)
        c[:, pidx, :] = np.where(any_act[:, None], c_avg, 0.0)
        d[:, pidx, :] = np.where(any_act[:, None], d_unit, 0.0)
        u_avg = np.sum(w_sub * u_clean, axis=1) / w_sum
        for t in np.flatnonzero(any_act):
            psi[t, pidx, :] = _interpolate_centerline(cl[pidx], float(u_avg[t]))

    return {
        "active": active,
        "c": c,
        "d": d,
        "rho": rho,
        "psi": psi,
        "alpha": alpha,
    }


def _planes_from_points_hull(
    pts: NDArray[np.float64],
    max_planes: int,
) -> NDArray[np.float64] | None:
    """Return outer convex-hull half-space equations ``(M, 4)`` with ``n.x + b <= 0``."""
    uniq = np.unique(np.asarray(pts, dtype=np.float64).reshape(-1, 3), axis=0)
    if len(uniq) < 4:
        return None
    try:
        hull = ConvexHull(uniq, qhull_options="QJ")
    except Exception:
        return None
    if float(getattr(hull, "volume", 0.0)) < 1e-10:
        return None
    eq = np.asarray(hull.equations, dtype=np.float64)
    norms = np.linalg.norm(eq[:, :3], axis=1, keepdims=True)
    ok = norms[:, 0] > 1e-12
    eq = eq[ok] / norms[ok]
    if len(eq) == 0:
        return None
    if len(eq) > max_planes:
        hv = uniq[hull.vertices]
        sel = [0]
        dist = np.full(len(eq), np.inf)
        for _ in range(max_planes - 1):
            dist = np.minimum(dist, np.linalg.norm(eq[:, :3] - eq[sel[-1], :3], axis=1))
            sel.append(int(np.argmax(dist)))
        n_sub = eq[np.asarray(sel), :3]
        b_sub = -(hv @ n_sub.T).max(axis=0)
        eq = np.column_stack([n_sub, b_sub])
    return eq


def build_local_pseudo_object_planes(
    anchors: HandContactAnchors,
    *,
    inward_m: float = 0.002,
    max_planes: int = 16,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_], NDArray[np.float64]]:
    """Build per-frame world half-spaces ``(n_w, b_w, outer_mask, has_obj)`` from active anchors.

    Used in HM mode when no real :class:`ObjectConvexParts` is provided so fingers cannot
    collapse through the grasped volume.
    """
    T = anchors.num_frames
    H = max(int(max_planes), 6)
    n_w = np.zeros((T, 1, H, 3), dtype=np.float64)
    b_w = np.full((T, 1, H), -1e3, dtype=np.float64)
    outer = np.zeros((T, 1, H), dtype=bool)
    has_obj = np.zeros(T, dtype=np.float64)

    non_palm = np.asarray(
        [str(r).strip().lower() != "palm" for r in anchors.region_names], dtype=bool
    )
    for t in range(T):
        act_t = anchors.active[t]
        idx_np = np.flatnonzero(act_t & non_palm)
        idx_all = np.flatnonzero(act_t)
        use = idx_np if len(idx_np) >= 4 else idx_all
        if len(use) < 2:
            continue
        pts = anchors.points[t, use]
        nrm = anchors.normals[t, use]
        nrm_len = np.linalg.norm(nrm, axis=1, keepdims=True)
        nrm_u = np.where(nrm_len > 1e-9, nrm / np.maximum(nrm_len, 1e-9), 0.0)
        # Shift inward along push direction so anchor surface points sit on the hull boundary.
        shifted = pts + float(inward_m) * nrm_u
        eq = _planes_from_points_hull(shifted, H) if len(use) >= 4 else None
        if eq is None and len(use) >= 2:
            # Opposing-pinch fallback: build a thin conservative slab between opposing anchors.
            dots = nrm_u @ nrm_u.T
            i_best, j_best = np.unravel_index(int(np.argmin(dots)), dots.shape)
            if float(dots[i_best, j_best]) < -0.25:
                pa, pb = shifted[i_best], shifted[j_best]
                axis = pb - pa
                span = float(np.linalg.norm(axis))
                if span > 0.004:
                    u0 = axis / span
                    ref = (
                        np.array([1.0, 0.0, 0.0]) if abs(u0[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
                    )
                    u1 = np.cross(u0, ref)
                    u1 /= np.linalg.norm(u1)
                    u2 = np.cross(u0, u1)
                    mid = 0.5 * (pa + pb)
                    hx = max(0.5 * span - 0.001, 0.002)
                    hyz = max(0.35 * span, 0.008)
                    normals = np.stack([u0, -u0, u1, -u1, u2, -u2], axis=0)
                    halfs = np.array([hx, hx, hyz, hyz, hyz, hyz], dtype=np.float64)
                    b = -(normals @ mid + halfs)
                    eq = np.column_stack([normals, b])
        if eq is not None:
            m = min(len(eq), H)
            n_w[t, 0, :m] = eq[:m, :3]
            b_w[t, 0, :m] = eq[:m, 3]
            outer[t, 0, :m] = True
            has_obj[t] = 1.0
    return n_w, b_w, outer, has_obj


def _build_bone_targets(
    hand: DexterousHandModel,
    keypoints: NDArray[np.float64],
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """Return ``(pad_indices [B], human_unit_bone_dirs [T, B, 3])`` for finger phalanges."""
    T = keypoints.shape[0]
    pad_ids: list[int] = []
    dirs: list[NDArray[np.float64]] = []
    seg_kp_edges = {
        "proximal": (0, 1),
        "middle": (1, 2),
        "distal": (2, 3),
    }
    for fi, fname in enumerate(FINGER_NAMES):
        f_spec = hand.spec.fingers.get(fname)
        if f_spec is None:
            continue
        base = 1 + 4 * fi
        for seg_name, link_name in f_spec.segment_links.items():
            if seg_name not in seg_kp_edges or link_name not in hand.pad_index:
                continue
            a_off, b_off = seg_kp_edges[seg_name]
            v = keypoints[:, base + b_off] - keypoints[:, base + a_off]
            vn = np.linalg.norm(v, axis=1, keepdims=True)
            v_unit = np.where(vn > 1e-9, v / np.maximum(vn, 1e-9), 0.0)
            pad_ids.append(hand.pad_index[link_name])
            dirs.append(v_unit)
    if not pad_ids:
        return np.zeros(0, dtype=np.int64), np.zeros((T, 0, 3), dtype=np.float64)
    return np.asarray(pad_ids, dtype=np.int64), np.stack(dirs, axis=1)


def _initial_q_from_keypoints(
    hand: DexterousHandModel,
    keypoints: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Geometric palm-aligned initial trajectory ``(T, 6 + n_act)``."""
    T = keypoints.shape[0]
    r_align = palm_alignment(hand)
    r_palm = palm_frame(keypoints) @ r_align[None, :, :]
    rest_kp = hand.rest_keypoints()
    t_palm = keypoints[:, 0, :] - np.einsum("tij,j->ti", r_palm, rest_kp[0])
    rv = unwrap_rotvec(Rotation.from_matrix(r_palm).as_rotvec())
    theta0 = np.clip(
        np.zeros(hand.n_actuated, dtype=np.float64),
        hand.spec.joint_lower,
        hand.spec.joint_upper,
    )
    return np.concatenate(
        [t_palm, rv, np.broadcast_to(theta0[None, :], (T, hand.n_actuated))], axis=1
    )


class ContactAnchoredRetargeter:
    """Compiled JAX + ElastiQP contact-anchored dexterous hand solver (HM mode)."""

    def __init__(
        self,
        hand: DexterousHandModel,
        settings: ContactSolverSettings | None = None,
    ) -> None:
        self.hand = hand
        self.settings = settings or ContactSolverSettings()
        self._compiled: dict[tuple[int, int, int, int, bool], Any] = {}
        self._metric_compiled: dict[tuple[int, int], Any] = {}

    def _get_solver(
        self,
        n_parts: int,
        n_planes: int,
        n_bones: int,
        n_other_caps: int,
        fixed_palm: bool = False,
    ) -> Any:
        key = (n_parts, n_planes, n_bones, n_other_caps, bool(fixed_palm))
        if key in self._compiled:
            return self._compiled[key]

        from hhtools.retarget.frax_backend._jax_env import configure_jax

        configure_jax()
        import elastiqp.jax as eqp
        import jax
        import jax.numpy as jnp

        skew, aa_to_quat, quat_to_aa, _, _, seg_params = _jax_helpers()
        hand = self.hand
        coupled = hand.coupled
        st = self.settings
        nv = coupled.nv
        n_act = hand.n_actuated
        n_pads = len(hand.pad_links)

        q_lo = jnp.asarray(hand.spec.joint_lower, dtype=jnp.float64)
        q_hi = jnp.asarray(hand.spec.joint_upper, dtype=jnp.float64)
        pad_lidx = jnp.asarray(hand.pad_link_index, dtype=jnp.int32)
        pad_pts = jnp.asarray(hand.geometry.pad_points, dtype=jnp.float64)  # (F, S, 3)
        pad_pts_sq = jnp.sum(pad_pts * pad_pts, axis=-1)  # (F, S)
        pad_nrm = jnp.asarray(hand.geometry.pad_normals, dtype=jnp.float64)  # (F, S, 3)
        pad_valid = jnp.asarray(hand.geometry.pad_valid, dtype=jnp.bool_)  # (F, S)
        long_axis = jnp.asarray(hand.geometry.long_axis, dtype=jnp.float64)  # (F, 3)

        tip_lidx = jnp.asarray(hand.tip_link_index, dtype=jnp.int32)  # (5,)
        apex_loc = jnp.asarray(hand.geometry.apex, dtype=jnp.float64)  # (5, 3)

        surf_pts = jnp.asarray(hand.geometry.surface_points, dtype=jnp.float64)
        surf_lidx = jnp.asarray(hand.geometry.surface_link_idx, dtype=jnp.int32)
        n_surf = int(surf_pts.shape[0])
        K_pen = min(int(st.k_near), max(n_surf, 1)) if n_parts > 0 else 0

        palm_lidx = int(hand.link_index[hand.spec.palm_link])
        palm_eq = jnp.asarray(hand.geometry.palm_hull_eq, dtype=jnp.float64)  # (Hp, 4)
        # Test distal fingertip apexes against the palm hull so fingers never pass through the palm.
        palm_test_lidx = tip_lidx
        n_palm_rows = int(palm_test_lidx.shape[0])

        cap_lidx = jnp.asarray(hand.capsule_link_index, dtype=jnp.int32)
        cap_p0 = jnp.asarray(hand.geometry.capsule_p0, dtype=jnp.float64)
        cap_p1 = jnp.asarray(hand.geometry.capsule_p1, dtype=jnp.float64)
        cap_r = jnp.asarray(hand.geometry.capsule_radius, dtype=jnp.float64)
        has_self = len(hand.self_pairs) > 0 and hand.n_finger_pairs > 0
        all_cap_rows = bool(st.all_self_capsule_rows) and has_self
        if all_cap_rows:
            uniq_pairs = np.unique(np.asarray(hand.self_pairs, dtype=np.int32), axis=0)
            ci = jnp.asarray(uniq_pairs[:, 0], dtype=jnp.int32)
            cj = jnp.asarray(uniq_pairs[:, 1], dtype=jnp.int32)
            n_self_rows = int(len(uniq_pairs))
        else:
            ci = (
                jnp.asarray(hand.self_pairs[:, 0], dtype=jnp.int32)
                if has_self
                else jnp.zeros(0, jnp.int32)
            )
            cj = (
                jnp.asarray(hand.self_pairs[:, 1], dtype=jnp.int32)
                if has_self
                else jnp.zeros(0, jnp.int32)
            )
            n_self_rows = hand.n_finger_pairs if has_self else 0
        n_fp = hand.n_finger_pairs if has_self else 0
        per_fp = hand.pairs_per_finger_pair if has_self else 1
        n_caps = int(cap_lidx.shape[0])
        n_hh = n_caps if n_other_caps > 0 else 0

        step_cap = jnp.asarray(
            np.concatenate(
                [
                    np.full(3, float(st.step_t_m)),
                    np.full(3, float(st.step_rot_rad)),
                    np.full(n_act, float(st.step_joint_rad)),
                ]
            ),
            dtype=jnp.float64,
        )
        vel_cap = jnp.asarray(
            np.concatenate(
                [
                    np.full(3, float(st.vel_cap_t_m)),
                    np.full(3, 10.0),
                    np.full(n_act, float(st.vel_cap_theta_rad)),
                ]
            ),
            dtype=jnp.float64,
        )

        n_hard = K_pen + n_palm_rows + n_self_rows + n_hh
        qp_pen = jnp.concatenate(
            [
                jnp.full(n_hard, float(st.row_penalty), dtype=jnp.float64),
                jnp.full(2 * nv, float(st.box_penalty), dtype=jnp.float64),
            ]
        )

        def _body_rot_err(r_cur, r_tgt):
            dR = r_cur.T @ r_tgt
            return 0.5 * jnp.array(
                [dR[2, 1] - dR[1, 2], dR[0, 2] - dR[2, 0], dR[1, 0] - dR[0, 1]],
                dtype=jnp.float64,
            )

        def _quat_to_rotmat(q):
            w, x, y, z = q[0], q[1], q[2], q[3]
            return jnp.array(
                [
                    [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                    [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                    [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
                ],
                dtype=jnp.float64,
            )

        def solve_frame(carry, fr, bone_pad_idx):
            x_prev, prev_s, prev_act, has_prev = carry
            q_init = fr["q_init"]
            q_init_prev = fr["q_init_prev"]
            act = fr["active"]
            c_tgt = fr["c"]
            d_tgt = fr["d"]
            rho = fr["rho"]
            psi = fr["psi"]
            alpha = fr["alpha"]
            tip_tgt = fr["tips"]
            tip_w = fr["tip_w"]
            bone_dirs = fr["bone_dirs"]
            free_a = fr["free_a"]

            R_init = _quat_to_rotmat(aa_to_quat(q_init[3:6]))
            R_prev = _quat_to_rotmat(x_prev[3:7])
            # Smoothness target: q_prev + smooth_follow * dq_init
            dq_t = q_init[:3] - q_init_prev[:3]
            dq_j = q_init[6:] - q_init_prev[6:]
            t_smooth_ref = x_prev[:3] + float(st.smooth_follow) * has_prev * dq_t
            th_smooth_ref = x_prev[7:] + float(st.smooth_follow) * has_prev * dq_j

            # Warm start from x_prev + dq_init (or q_init on frame 0).
            x_init = jnp.concatenate([q_init[:3], aa_to_quat(q_init[3:6]), q_init[6:]])
            if fixed_palm:
                x_warm = x_init.at[7:].set(jnp.clip(x_prev[7:] + dq_j, q_lo, q_hi))
            else:
                x_warm = x_prev.at[:3].set(x_prev[:3] + dq_t)
                x_warm = x_warm.at[7:].set(jnp.clip(x_prev[7:] + dq_j, q_lo, q_hi))
            x0 = jnp.where(has_prev > 0.5, x_warm, x_init)

            # Frame feasible bounds (joint limits intersected with velocity caps).
            lo_q = jnp.where(has_prev > 0.5, jnp.maximum(q_lo, x_prev[7:] - vel_cap[6:]), q_lo)
            hi_q = jnp.where(has_prev > 0.5, jnp.minimum(q_hi, x_prev[7:] + vel_cap[6:]), q_hi)
            hi_q = jnp.maximum(hi_q, lo_q)
            if fixed_palm:
                lo_t = q_init[:3]
                hi_t = q_init[:3]
            else:
                lo_t = jnp.where(has_prev > 0.5, x_prev[:3] - vel_cap[:3], jnp.full(3, -1e3))
                hi_t = jnp.where(has_prev > 0.5, x_prev[:3] + vel_cap[:3], jnp.full(3, 1e3))
                x0 = x0.at[:3].set(jnp.clip(x0[:3], lo_t, hi_t))
            x0 = x0.at[7:].set(jnp.clip(x0[7:], lo_q, hi_q))

            prior_wt = free_a * float(st.free_wt) + (1.0 - free_a) * float(st.contact_wt)
            prior_wr = free_a * float(st.free_wr) + (1.0 - free_a) * float(st.contact_wr)
            prior_wj = free_a * float(st.free_wj) + (1.0 - free_a) * float(st.contact_wj)
            prev_valid = prev_act * act * has_prev

            n_it = jnp.where(jnp.any(act > 0.5), int(st.max_iters), int(st.free_iters))
            bone_lidx = pad_lidx[bone_pad_idx]
            bone_axis = long_axis[bone_pad_idx]

            def select_pads(poses):
                Tp = poses[pad_lidx]
                Rp, pp = Tp[:, :3, :3], Tp[:, :3, 3]
                c_loc = jnp.einsum("fji,fj->fi", Rp, c_tgt - pp)
                a = alpha[:, None]
                aim = (c_loc + a * psi) / (1.0 + a)
                score = pad_pts_sq - 2.0 * jnp.einsum("fk,fsk->fs", aim, pad_pts)
                score = jnp.where(pad_valid, score, jnp.inf)
                return jnp.argmin(score, axis=-1)

            def iter_body(it_i, x):
                P, Jv, Jw, orig = coupled.link_poses_and_jacobians(x)

                def jpt(l_idx, pts_w):
                    return Jv[l_idx] - jnp.einsum(
                        "nij,njk->nik", skew(pts_w - orig[l_idx]), Jw[l_idx]
                    )

                def jdir(l_idx, dirs_w):
                    return -jnp.einsum("nij,njk->nik", skew(dirs_w), Jw[l_idx])

                # 1. Sliding pad contact selection (Eq. 2) & exact sliding Jacobian.
                idx_s = select_pads(jax.lax.stop_gradient(P))
                ar_f = jnp.arange(n_pads)
                s0 = pad_pts[ar_f, idx_s]
                n0 = pad_nrm[ar_f, idx_s]
                Tp = P[pad_lidx]
                Rp, pp = Tp[:, :3, :3], Tp[:, :3, 3]
                s_w = jnp.einsum("fij,fj->fi", Rp, s0) + pp
                n_w = jnp.einsum("fij,fj->fi", Rp, n0)

                Jp_orig = jpt(pad_lidx, pp)
                Dc = jnp.einsum(
                    "fji,fjk->fik",
                    Rp,
                    jnp.einsum("fij,fjk->fik", skew(c_tgt - pp), Jw[pad_lidx]) - Jp_orig,
                )
                Pt = jnp.eye(3, dtype=jnp.float64)[None, :, :] - n0[:, :, None] * n0[:, None, :]
                Ds = jnp.einsum("fij,fjk->fik", Pt, Dc) / (1.0 + alpha[:, None, None])

                wa = rho * float(st.w_c) * act
                r_reach = (wa[:, None] * _MM * (s_w - c_tgt)).reshape(-1)
                J_reach = (
                    wa[:, None, None]
                    * _MM
                    * (jpt(pad_lidx, s_w) + jnp.einsum("fij,fjk->fik", Rp, Ds))
                ).reshape(-1, nv)

                wc_cone = wa * math.sqrt(float(st.lam_cone)) * float(st.r_cone_mm) * _SQRT_HALF
                r_cone = (wc_cone[:, None] * (n_w - d_tgt)).reshape(-1)
                J_cone = (wc_cone[:, None, None] * jdir(pad_lidx, n_w)).reshape(-1, nv)

                w_slip = rho * float(st.w_fix) * prev_valid * _MM
                r_slip = (w_slip[:, None] * (s0 - prev_s)).reshape(-1)
                J_slip = (w_slip[:, None, None] * Ds).reshape(-1, nv)

                # 2. Fingertip apex prior (attenuated on fingers in contact).
                Tt = P[tip_lidx]
                apex_w = jnp.einsum("fij,fj->fi", Tt[:, :3, :3], apex_loc) + Tt[:, :3, 3]
                wt_f = float(st.w_tip) * tip_w * _MM
                r_tip = (wt_f[:, None] * (apex_w - tip_tgt)).reshape(-1)
                J_tip = (wt_f[:, None, None] * jpt(tip_lidx, apex_w)).reshape(-1, nv)

                # 3. Bone direction prior.
                r_list = [r_reach, r_cone, r_slip, r_tip]
                J_list = [J_reach, J_cone, J_slip, J_tip]
                if n_bones > 0:
                    Tb = P[bone_lidx]
                    ax_w = jnp.einsum("bij,bj->bi", Tb[:, :3, :3], bone_axis)
                    r_bone = (float(st.w_bone) * _SQRT_HALF * (ax_w - bone_dirs)).reshape(-1)
                    J_bone = (float(st.w_bone) * _SQRT_HALF * jdir(bone_lidx, ax_w)).reshape(-1, nv)
                    r_list.append(r_bone)
                    J_list.append(J_bone)

                # 4. Free / contact tracking prior toward q_init.
                prior_gate = 1.0 if bool(st.prior_first) else has_prev
                R_cur = _quat_to_rotmat(x[3:7])
                rot_err_init = _body_rot_err(R_cur, R_init)
                r_pt = prior_gate * prior_wt * _MM * (x[:3] - q_init[:3])
                r_pr = -prior_gate * prior_wr * rot_err_init
                r_pj = prior_gate * prior_wj * (x[7:] - q_init[6:])
                J_prior = prior_gate * jnp.diag(
                    jnp.concatenate(
                        [
                            jnp.full(3, prior_wt * _MM),
                            jnp.full(3, prior_wr),
                            jnp.full(n_act, prior_wj),
                        ]
                    )
                )
                r_list.append(jnp.concatenate([r_pt, r_pr, r_pj]))
                J_list.append(J_prior)

                # 5. Temporal smoothness toward previous frame.
                rot_err_prev = _body_rot_err(R_cur, R_prev)
                r_st = has_prev * float(st.w_t) * _MM * (x[:3] - t_smooth_ref)
                r_sr = -has_prev * float(st.w_omega) * rot_err_prev
                r_sj = has_prev * float(st.w_theta) * (x[7:] - th_smooth_ref)
                J_smooth = has_prev * jnp.diag(
                    jnp.concatenate(
                        [
                            jnp.full(3, float(st.w_t) * _MM),
                            jnp.full(3, float(st.w_omega)),
                            jnp.full(n_act, float(st.w_theta)),
                        ]
                    )
                )
                r_list.append(jnp.concatenate([r_st, r_sr, r_sj]))
                J_list.append(J_smooth)

                r_all = jnp.concatenate(r_list, axis=0)
                J_all = jnp.concatenate(J_list, axis=0)
                Q_mat = J_all.T @ J_all + float(st.reg) * jnp.eye(nv, dtype=jnp.float64)
                c_vec = J_all.T @ r_all

                # Hard inequality constraints G v <= h (metres / radians scaled consistently).
                G_rows = []
                h_rows = []

                # 6a. Object convex-part non-penetration (top K_pen deepest surface samples).
                if K_pen > 0:
                    T_s = P[surf_lidx]
                    X_s = jnp.einsum("nij,nj->ni", T_s[:, :3, :3], surf_pts) + T_s[:, :3, 3]
                    obj_n = fr["obj_n"]  # (P, H, 3)
                    obj_b = fr["obj_b"]  # (P, H)
                    obj_outer = fr["obj_outer"]  # (P, H)
                    has_o = fr["has_obj"]
                    vals_all = (
                        jnp.einsum("ni,phi->nph", X_s, obj_n) + obj_b[None, :, :]
                    )  # (Ns, P, H)
                    part_sd = jnp.max(vals_all, axis=-1)  # (Ns, P): <= 0 inside part
                    best_p = jnp.argmin(part_sd, axis=-1)  # (Ns,)
                    min_sd = part_sd[jnp.arange(n_surf), best_p]  # (Ns,)
                    # Select closest/deepest points (including approaching points within 8 mm).
                    _, top_i = jax.lax.top_k(-min_sd, K_pen)
                    pts_k = X_s[top_i]
                    lks_k = surf_lidx[top_i]
                    pk = best_p[top_i]
                    vals_k = vals_all[top_i, pk]  # (K_pen, H)
                    outer_k = obj_outer[pk]
                    vals_out = jnp.where(outer_k, vals_k, -1e9)
                    any_out = jnp.any(outer_k, axis=-1)
                    h_out = jnp.argmax(vals_out, axis=-1)
                    h_all = jnp.argmax(vals_k, axis=-1)
                    h_sel = jnp.where((min_sd[top_i] <= 0.0) & any_out, h_out, h_all)
                    nk = obj_n[pk, h_sel]  # (K_pen, 3)
                    sd_k = vals_k[jnp.arange(K_pen), h_sel]
                    active_k = (has_o > 0.5) & (min_sd[top_i] < 0.008)
                    # Want sd_k + nk . dX >= -delta_max  =>  -(nk . dX) <= sd_k + delta_max
                    G_obj = -jnp.einsum("ki,kij->kj", nk, jpt(lks_k, pts_k))
                    G_obj = jnp.where(active_k[:, None], G_obj, 0.0)
                    h_obj = jnp.where(active_k, sd_k + float(st.delta_max_mm) / _MM, 1.0)
                    G_rows.append(G_obj)
                    h_rows.append(h_obj)

                # 6b. Palm-hull clearance for distal fingertip apexes (exact moving-palm Jacobian).
                Rp_m = P[palm_lidx, :3, :3]
                pp_m = P[palm_lidx, :3, 3]
                dpp_m = Jv[palm_lidx] - skew(pp_m - orig[palm_lidx]) @ Jw[palm_lidx]
                Xw_pt = apex_w
                Xp_pt = jnp.einsum("ji,cj->ci", Rp_m, Xw_pt - pp_m[None, :])  # (5, 3)
                pvals = Xp_pt @ palm_eq[:, :3].T + palm_eq[None, :, 3]  # (5, Hp)
                pplane = jnp.argmax(pvals, axis=-1)  # (5,)
                pgap = pvals[jnp.arange(n_palm_rows), pplane]  # (5,)
                # d(Xp) = Rp^T @ (jpt(lk, Xw) - dpp + skew(Xw - pp) @ Jw[palm])
                dXw = jpt(palm_test_lidx, Xw_pt)
                sw_palm = jnp.einsum("cij,jk->cik", skew(Xw_pt - pp_m[None, :]), Jw[palm_lidx])
                dXp = jnp.einsum("ji,cjk->cik", Rp_m, dXw - dpp_m[None, :, :] + sw_palm)
                pnrm = palm_eq[pplane, :3]  # (5, 3)
                # Want pgap + pnrm . dXp >= palm_margin  =>  -(pnrm . dXp) <= pgap - palm_margin
                G_palm = -jnp.einsum("ci,cij->cj", pnrm, dXp)
                h_palm = pgap - float(st.palm_margin_mm) / _MM
                G_rows.append(G_palm)
                h_rows.append(h_palm)

                # 6c. Cross-finger capsule clearance.
                if has_self:
                    Tc = P[cap_lidx]
                    cp0 = jnp.einsum("cij,cj->ci", Tc[:, :3, :3], cap_p0) + Tc[:, :3, 3]
                    cp1 = jnp.einsum("cij,cj->ci", Tc[:, :3, :3], cap_p1) + Tc[:, :3, 3]
                    sa, tb = seg_params(cp0[ci], cp1[ci], cp0[cj], cp1[cj])
                    pa = cp0[ci] + sa[:, None] * (cp1[ci] - cp0[ci])
                    pb = cp0[cj] + tb[:, None] * (cp1[cj] - cp0[cj])
                    dist = jnp.sqrt(jnp.sum((pa - pb) ** 2, axis=-1) + 1e-24)
                    gap = dist - cap_r[ci] - cap_r[cj]
                    if all_cap_rows:
                        nrm_s = (pa - pb) / jnp.maximum(dist[:, None], 1e-12)
                        G_self = -jnp.einsum(
                            "pi,pij->pj",
                            nrm_s,
                            jpt(cap_lidx[ci], pa) - jpt(cap_lidx[cj], pb),
                        )
                        h_self = gap - float(st.self_margin_mm) / _MM
                    else:
                        k_min = jnp.argmin(gap.reshape(n_fp, per_fp), axis=-1)
                        k_min = k_min + per_fp * jnp.arange(n_fp)
                        nrm_s = (pa[k_min] - pb[k_min]) / jnp.maximum(dist[k_min, None], 1e-12)
                        G_self = -jnp.einsum(
                            "pi,pij->pj",
                            nrm_s,
                            jpt(cap_lidx[ci[k_min]], pa[k_min])
                            - jpt(cap_lidx[cj[k_min]], pb[k_min]),
                        )
                        h_self = gap[k_min] - float(st.self_margin_mm) / _MM
                    G_rows.append(G_self)
                    h_rows.append(h_self)

                # 6d. Optional bimanual other-hand capsule clearance.
                if n_hh > 0:
                    Tc = P[cap_lidx]
                    cp0 = jnp.einsum("cij,cj->ci", Tc[:, :3, :3], cap_p0) + Tc[:, :3, 3]
                    cp1 = jnp.einsum("cij,cj->ci", Tc[:, :3, :3], cap_p1) + Tc[:, :3, 3]
                    op0 = fr["oh_p0"]  # (Co, 3)
                    op1 = fr["oh_p1"]  # (Co, 3)
                    orr = fr["oh_r"]  # (Co,)
                    sa_h, tb_h = seg_params(
                        cp0[:, None, :], cp1[:, None, :], op0[None, :, :], op1[None, :, :]
                    )
                    qa = cp0[:, None, :] + sa_h[..., None] * (cp1 - cp0)[:, None, :]
                    qb = op0[None, :, :] + tb_h[..., None] * (op1 - op0)[None, :, :]
                    dh = jnp.sqrt(jnp.sum((qa - qb) ** 2, axis=-1) + 1e-24)
                    gh = dh - cap_r[:, None] - orr[None, :]
                    best_o = jnp.argmin(gh, axis=-1)
                    ar_c = jnp.arange(n_caps)
                    qa_b = qa[ar_c, best_o]
                    qb_b = qb[ar_c, best_o]
                    dh_b = dh[ar_c, best_o]
                    nh = (qa_b - qb_b) / jnp.maximum(dh_b[:, None], 1e-12)
                    G_hh = -jnp.einsum("ci,cij->cj", nh, jpt(cap_lidx, qa_b))
                    h_hh = gh[ar_c, best_o] - float(st.hh_margin_mm) / _MM
                    G_rows.append(G_hh)
                    h_rows.append(h_hh)

                # Variable bounds: trust step box intersected with frame feasible bounds.
                if fixed_palm:
                    lb_t = jnp.zeros(3, dtype=jnp.float64)
                    ub_t = jnp.zeros(3, dtype=jnp.float64)
                    lb_r = jnp.zeros(3, dtype=jnp.float64)
                    ub_r = jnp.zeros(3, dtype=jnp.float64)
                else:
                    lb_t = jnp.maximum(lo_t - x[:3], -step_cap[:3])
                    ub_t = jnp.minimum(hi_t - x[:3], step_cap[:3])
                    lb_r = -step_cap[3:6]
                    ub_r = step_cap[3:6]
                lb_j = jnp.maximum(lo_q - x[7:], -step_cap[6:])
                ub_j = jnp.minimum(hi_q - x[7:], step_cap[6:])
                lb = jnp.concatenate([lb_t, lb_r, lb_j])
                ub = jnp.maximum(jnp.concatenate([ub_t, ub_r, ub_j]), lb)

                G_all = jnp.concatenate(
                    [*G_rows, jnp.eye(nv, dtype=jnp.float64), -jnp.eye(nv, dtype=jnp.float64)],
                    axis=0,
                )
                h_all = jnp.concatenate([*h_rows, ub, -lb], axis=0)
                scale = 1e-4
                v = eqp.solve(
                    scale * Q_mat,
                    scale * c_vec,
                    G_all,
                    h_all,
                    penalty=qp_pen,
                    eps_abs=float(st.qp_tol),
                    ruiz=False,
                ).x
                v_ok = jnp.all(jnp.isfinite(v))
                v_safe = jnp.where(
                    v_ok,
                    jnp.clip(jnp.where(jnp.isfinite(v), v, 0.0), lb, ub),
                    jnp.zeros_like(v),
                )
                xn = coupled.integrate(x, v_safe, 1.0)
                if fixed_palm:
                    xn = xn.at[:7].set(x_init[:7])
                else:
                    xn = xn.at[:3].set(jnp.clip(xn[:3], lo_t, hi_t))
                xn = xn.at[7:].set(jnp.clip(xn[7:], lo_q, hi_q))
                xn_ok = v_ok & jnp.all(jnp.isfinite(xn))
                return jnp.where((it_i < n_it) & xn_ok, xn, x)

            x_fin = jax.lax.fori_loop(0, int(st.max_iters), iter_body, x0)
            P_fin = coupled.link_poses(x_fin)
            idx_fin = select_pads(P_fin)
            ar_f = jnp.arange(n_pads)
            s_fin_loc = pad_pts[ar_f, idx_fin]
            Tp_f = P_fin[pad_lidx]
            s_fin_w = jnp.einsum("fij,fj->fi", Tp_f[:, :3, :3], s_fin_loc) + Tp_f[:, :3, 3]
            err_per = jnp.linalg.norm(s_fin_w - c_tgt, axis=-1) * _MM
            act_sum = jnp.sum(act)
            mean_err = jnp.where(
                act_sum > 0.5, jnp.sum(err_per * act) / jnp.maximum(act_sum, 1.0), 0.0
            )

            if K_pen > 0:
                T_sf = P_fin[surf_lidx]
                X_sf = jnp.einsum("nij,nj->ni", T_sf[:, :3, :3], surf_pts) + T_sf[:, :3, 3]
                vals_f = jnp.einsum("ni,phi->nph", X_sf, fr["obj_n"]) + fr["obj_b"][None, :, :]
                min_sd_f = jnp.min(jnp.max(vals_f, axis=-1), axis=-1)
                max_pen = jnp.maximum(jnp.max(-min_sd_f), 0.0) * _MM * fr["has_obj"]
            else:
                max_pen = jnp.zeros((), dtype=jnp.float64)

            q_out = jnp.concatenate([x_fin[:3], quat_to_aa(x_fin[3:7]), x_fin[7:]])
            new_carry = (x_fin, s_fin_loc, act, jnp.ones((), dtype=jnp.float64))
            return new_carry, (q_out, mean_err, max_pen)

        @jax.jit
        def run_scan(frames, bone_pad_idx):
            x_z = jnp.zeros(coupled.nq, dtype=jnp.float64).at[3].set(1.0)
            carry0 = (
                x_z,
                jnp.zeros((n_pads, 3), dtype=jnp.float64),
                jnp.zeros(n_pads, dtype=jnp.float64),
                jnp.zeros((), dtype=jnp.float64),
            )
            _, outs = jax.lax.scan(lambda c, f: solve_frame(c, f, bone_pad_idx), carry0, frames)
            return outs

        self._compiled[key] = run_scan
        return run_scan

    def _get_metric_evaluator(self, n_obj_parts: int, n_obj_planes: int):
        """Return a JIT evaluator measuring contact error & penetration on final poses."""
        key = (int(n_obj_parts), int(n_obj_planes))
        if key in self._metric_compiled:
            return self._metric_compiled[key]

        from hhtools.retarget.frax_backend._jax_env import configure_jax

        configure_jax()
        import jax
        import jax.numpy as jnp

        hand = self.hand
        geom = hand.geometry
        coupled = hand.coupled
        _, aa_to_quat, _, _, _, _ = _jax_helpers()

        pad_lidx = jnp.asarray(hand.pad_link_index, dtype=jnp.int32)
        pad_pts = jnp.asarray(geom.pad_points, dtype=jnp.float64)
        pad_pts_sq = jnp.sum(pad_pts * pad_pts, axis=-1)
        pad_valid = jnp.asarray(geom.pad_valid, dtype=jnp.bool_)
        n_pads = int(pad_lidx.shape[0])
        surf_pts = jnp.asarray(geom.surface_points, dtype=jnp.float64)
        surf_lidx = jnp.asarray(geom.surface_link_idx, dtype=jnp.int32)
        n_surf = int(surf_pts.shape[0])

        def eval_frame(_carry, fr):
            q_f = fr["q"]
            x_f = jnp.concatenate([q_f[:3], aa_to_quat(q_f[3:6]), q_f[6:]])
            P_f = coupled.link_poses(x_f)
            Tp = P_f[pad_lidx]
            Rp, pp = Tp[:, :3, :3], Tp[:, :3, 3]
            c_tgt = fr["c"]
            c_loc = jnp.einsum("fji,fj->fi", Rp, c_tgt - pp)
            a = fr["alpha"][:, None]
            aim = (c_loc + a * fr["psi"]) / (1.0 + a)
            score = pad_pts_sq - 2.0 * jnp.einsum("fk,fsk->fs", aim, pad_pts)
            score = jnp.where(pad_valid, score, jnp.inf)
            idx_fin = jnp.argmin(score, axis=-1)
            ar_f = jnp.arange(n_pads)
            s_fin_w = jnp.einsum("fij,fj->fi", Rp, pad_pts[ar_f, idx_fin]) + pp
            err_per = jnp.linalg.norm(s_fin_w - c_tgt, axis=-1) * _MM
            act = fr["active"]
            act_sum = jnp.sum(act)
            mean_err = jnp.where(
                act_sum > 0.5, jnp.sum(err_per * act) / jnp.maximum(act_sum, 1.0), 0.0
            )
            if n_surf > 0:
                T_sf = P_f[surf_lidx]
                X_sf = jnp.einsum("nij,nj->ni", T_sf[:, :3, :3], surf_pts) + T_sf[:, :3, 3]
                vals_f = jnp.einsum("ni,phi->nph", X_sf, fr["obj_n"]) + fr["obj_b"][None, :, :]
                min_sd_f = jnp.min(jnp.max(vals_f, axis=-1), axis=-1)
                max_pen = jnp.maximum(jnp.max(-min_sd_f), 0.0) * _MM * fr["has_obj"]
            else:
                max_pen = jnp.zeros((), dtype=jnp.float64)
            return None, (mean_err, max_pen)

        @jax.jit
        def eval_scan(eval_frames):
            _, outs = jax.lax.scan(eval_frame, None, eval_frames)
            return outs

        self._metric_compiled[key] = eval_scan
        return eval_scan

    def retarget(
        self,
        human: HumanHandData,
        *,
        anchors: HandContactAnchors | None = None,
        object_parts: ObjectConvexParts | None = None,
        q_init: NDArray[np.float64] | None = None,
        other_hand_capsules: dict[str, NDArray[np.float64]] | None = None,
        fixed_palm: bool = False,
    ) -> ContactSolveResult:
        """Solve contact-anchored dexterous retargeting over ``human``'s trajectory."""
        t0 = time.perf_counter()
        st = self.settings
        anc = anchors if anchors is not None else human.anchors
        if anc is None:
            raise ValueError("ContactAnchoredRetargeter requires HandContactAnchors")

        kp = np.asarray(human.keypoints, dtype=np.float64)
        T = kp.shape[0]
        if T == 0:
            raise ValueError("HumanHandData has zero frames")
        if anc.num_frames != T:
            raise ValueError(f"anchors frames ({anc.num_frames}) != keypoints frames ({T})")

        pad_data = map_anchors_to_pads(self.hand, anc, st)
        q0_np = (
            np.asarray(q_init, dtype=np.float64).copy()
            if q_init is not None
            else _initial_q_from_keypoints(self.hand, kp)
        )
        q0_np[:, 3:6] = unwrap_rotvec(q0_np[:, 3:6])
        q0_np[:, 6:] = np.clip(q0_np[:, 6:], self.hand.spec.joint_lower, self.hand.spec.joint_upper)
        q0_prev = np.concatenate([q0_np[:1], q0_np[:-1]], axis=0)

        # Attenuate fingertip style prior on fingers that already have an active contact pad.
        tip_w = np.ones((T, 5), dtype=np.float64)
        for fi, fname in enumerate(FINGER_NAMES):
            f_spec = self.hand.spec.fingers.get(fname)
            if f_spec is None:
                continue
            f_pads = [
                self.hand.pad_index[lk]
                for lk in f_spec.segment_links.values()
                if lk in self.hand.pad_index
            ]
            if f_pads:
                has_c = (pad_data["active"][:, f_pads] > 0.5).any(axis=1)
                tip_w[:, fi] = np.where(has_c, float(st.contact_tip_scale), 1.0)

        bone_pad_idx, bone_dirs = _build_bone_targets(self.hand, kp)
        free_a = free_weight(pad_data["active"] > 0.5, st.free_ramp)

        # Prepare object convex-part planes (real object OR pseudo-object from anchors).
        if object_parts is not None:
            if object_parts.num_frames != T:
                raise ValueError(
                    f"object_parts frames ({object_parts.num_frames}) != keypoints frames ({T})"
                )
            n_w, b_w = object_parts.world_planes()  # (T, P, H, 3), (T, P, H)
            P_obj, H_obj = n_w.shape[1], n_w.shape[2]
            if object_parts.outer_plane_mask is not None:
                outer_m = np.broadcast_to(
                    object_parts.outer_plane_mask[None, :, :], (T, P_obj, H_obj)
                ).copy()
            else:
                outer_m = np.ones((T, P_obj, H_obj), dtype=bool)
            # Mask out invalid parts with far-negative planes so they never bind.
            for pi, valid in enumerate(object_parts.valid_parts):
                if not valid:
                    n_w[:, pi] = 0.0
                    b_w[:, pi] = 1e3
                    outer_m[:, pi] = False
            has_obj = (
                np.ones(T, dtype=np.float64) if np.any(object_parts.valid_parts) else np.zeros(T)
            )
            obj_source = "convex_parts"
        else:
            n_w, b_w, outer_m, has_obj = build_local_pseudo_object_planes(
                anc, inward_m=st.pseudo_inward_m, max_planes=st.pseudo_max_planes
            )
            P_obj, H_obj = n_w.shape[1], n_w.shape[2]
            obj_source = "pseudo_object"

        n_other = 0
        if other_hand_capsules is not None:
            oh_p0 = np.asarray(other_hand_capsules["p0"], dtype=np.float64)
            oh_p1 = np.asarray(other_hand_capsules["p1"], dtype=np.float64)
            oh_r = np.asarray(other_hand_capsules["r"], dtype=np.float64)
            n_other = int(oh_p0.shape[1])

        from hhtools.retarget.frax_backend._jax_env import configure_jax

        configure_jax()
        import jax.numpy as jnp

        frames: dict[str, Any] = {
            "q_init": jnp.asarray(q0_np, dtype=jnp.float64),
            "q_init_prev": jnp.asarray(q0_prev, dtype=jnp.float64),
            "active": jnp.asarray(pad_data["active"], dtype=jnp.float64),
            "c": jnp.asarray(pad_data["c"], dtype=jnp.float64),
            "d": jnp.asarray(pad_data["d"], dtype=jnp.float64),
            "rho": jnp.asarray(pad_data["rho"], dtype=jnp.float64),
            "psi": jnp.asarray(pad_data["psi"], dtype=jnp.float64),
            "alpha": jnp.asarray(pad_data["alpha"], dtype=jnp.float64),
            "tips": jnp.asarray(kp[:, HAND_FINGERTIP_INDICES, :], dtype=jnp.float64),
            "tip_w": jnp.asarray(tip_w, dtype=jnp.float64),
            "bone_dirs": jnp.asarray(bone_dirs, dtype=jnp.float64),
            "free_a": jnp.asarray(free_a, dtype=jnp.float64),
            "obj_n": jnp.asarray(n_w, dtype=jnp.float64),
            "obj_b": jnp.asarray(b_w, dtype=jnp.float64),
            "obj_outer": jnp.asarray(outer_m, dtype=jnp.bool_),
            "has_obj": jnp.asarray(has_obj, dtype=jnp.float64),
        }
        if n_other > 0:
            frames["oh_p0"] = jnp.asarray(oh_p0, dtype=jnp.float64)
            frames["oh_p1"] = jnp.asarray(oh_p1, dtype=jnp.float64)
            frames["oh_r"] = jnp.asarray(oh_r, dtype=jnp.float64)

        t_solve0 = time.perf_counter()
        run_scan = self._get_solver(P_obj, H_obj, len(bone_pad_idx), n_other, fixed_palm=fixed_palm)
        q_raw_j, err_j, pen_j = run_scan(frames, jnp.asarray(bone_pad_idx, dtype=jnp.int32))
        q_raw = np.array(q_raw_j, dtype=np.float64, copy=True)
        if fixed_palm:
            q_raw[:, :6] = q0_np[:, :6]
        else:
            q_raw[:, 3:6] = unwrap_rotvec(q_raw[:, 3:6])
        err_mm = np.asarray(err_j, dtype=np.float64)
        pen_mm = np.asarray(pen_j, dtype=np.float64)
        t_solve1 = time.perf_counter()

        q_out = q_raw.copy()
        win = min(int(st.output_sg_window), T if T % 2 == 1 else T - 1)
        if win >= max(int(st.output_sg_order) + 2, 3):
            if fixed_palm:
                q_out[:, 6:] = savgol_filter(
                    q_out[:, 6:],
                    window_length=win,
                    polyorder=int(st.output_sg_order),
                    axis=0,
                    mode="interp",
                )
            else:
                q_out = savgol_filter(
                    q_out,
                    window_length=win,
                    polyorder=int(st.output_sg_order),
                    axis=0,
                    mode="interp",
                )
        q_out[:, 6:] = np.clip(q_out[:, 6:], self.hand.spec.joint_lower, self.hand.spec.joint_upper)

        # Re-evaluate contact error and penetration on the FINAL filtered/clipped pose q_out
        # so diagnostics always match the exact returned trajectory.
        if T > 0:
            eval_scan = self._get_metric_evaluator(P_obj, H_obj)
            err_j_out, pen_j_out = eval_scan(
                {
                    "q": jnp.asarray(q_out, dtype=jnp.float64),
                    "active": frames["active"],
                    "c": frames["c"],
                    "psi": frames["psi"],
                    "alpha": frames["alpha"],
                    "obj_n": frames["obj_n"],
                    "obj_b": frames["obj_b"],
                    "has_obj": frames["has_obj"],
                }
            )
            err_mm = np.asarray(err_j_out, dtype=np.float64)
            pen_mm = np.asarray(pen_j_out, dtype=np.float64)

        palm_poses = np.broadcast_to(np.eye(4, dtype=np.float64), (T, 4, 4)).copy()
        palm_poses[:, :3, :3] = Rotation.from_rotvec(q_out[:, 3:6]).as_matrix()
        palm_poses[:, :3, 3] = q_out[:, :3]

        active_pads = pad_data["active"] > 0.5
        contact_frames = active_pads.any(axis=1)
        mean_contact_err = float(err_mm[contact_frames].mean()) if np.any(contact_frames) else 0.0

        return ContactSolveResult(
            q=q_out,
            q_raw=q_raw,
            palm_poses=palm_poses,
            fingers=q_out[:, 6:].copy(),
            active_pads=active_pads,
            contact_err_mm=err_mm,
            max_pen_mm=pen_mm,
            timing={
                "total_s": time.perf_counter() - t0,
                "solve_s": t_solve1 - t_solve0,
            },
            diagnostics={
                "mode": "hm",
                "object_source": obj_source,
                "contact_frames": int(contact_frames.sum()),
                "mean_contact_err_mm": mean_contact_err,
                "max_pen_mm": float(pen_mm.max()) if T else 0.0,
            },
        )


__all__ = [
    "ContactAnchoredRetargeter",
    "ContactSolveResult",
    "ContactSolverSettings",
    "build_local_pseudo_object_planes",
    "free_weight",
    "map_anchors_to_pads",
]
