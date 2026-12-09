# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
# Adapted in part from Extreme Motion Retargeting (EMR, Apache-2.0).
"""Simulator-aligned bidirectional convex-hull clearance projection (EMR Phase 4).

Enforces bidirectional non-penetration between each robot hand link's convex hull
(``hand.geometry.link_hull_*``) and each object convex part (:class:`ObjectConvexParts`):

* **Direction 1**: Hand link convex-hull boundary samples against object part planes
  (selecting exterior exit faces when ``outer_plane_mask`` marks internal CoACD seams);
* **Direction 2**: Object part outer boundary samples against transformed hand link
  convex-hull planes, using the exact moving-plane Jacobian
  ``d(phi_2)/dv = -(R_g n_loc)^T jpt(g, Y_w)``;
* Plus cross-finger capsule clearance, moving-palm hull clearance, optional gentle
  contact-pad retention, and information-weighted temporal smoothing
  (:func:`info_smooth_deltas`).

Zero heavy top-level imports.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linprog
from scipy.spatial import ConvexHull, HalfspaceIntersection
from scipy.spatial.transform import Rotation

from hhtools.retarget.dexterous.interaction_mesh import (
    ObjectConvexParts,
    _jax_helpers,
    unwrap_rotvec,
)
from hhtools.retarget.dexterous.model import DexterousHandModel, _farthest_subset
from hhtools.retarget.dexterous.surface_polish import info_smooth_deltas

_MM = 1000.0
_NEAR_SKIP_M = 0.003
_PAIR_BAND_M = 0.015


@dataclass(frozen=True)
class PartsProjectionSettings:
    """Hyperparameters for :func:`project_parts_trajectory`."""

    iters: int = 5
    tol_mm: float = 0.25
    max_pairs: int = 48
    rows_per_dir: int = 4
    max_pen_rows: int = 128
    self_margin_mm: float = 3.0
    palm_margin_mm: float = 2.0
    w_t: float = 25.0  # per mm
    w_r: float = 2000.0  # per rad
    w_j: float = 800.0  # per rad
    w_gap: float = 15.0  # gentle active pad retention (per mm)
    reach_mm: float = 10.0
    smooth_vel: float = 1.5
    step_t_m: float = 0.004
    step_rot_rad: float = 0.06
    step_joint_rad: float = 0.12
    total_t_m: float = 0.018
    total_rot_rad: float = 0.22
    total_joint_rad: float = 0.45
    row_penalty: float = 1e6
    box_penalty: float = 1e8
    qp_tol: float = 1e-6
    info_smooth: bool = True
    info_lambda: float = 300.0
    part_samples: int = 128


@dataclass
class PartsProjectionResult:
    """Output of :func:`project_parts_trajectory`."""

    q: NDArray[np.float64]  # (T, 6 + n_act)
    pen_before_mm: NDArray[np.float64]  # (T,) bidirectional penetration before (mm)
    pen_after_mm: NDArray[np.float64]  # (T,) bidirectional penetration after (mm)
    active_frames: NDArray[np.bool_]  # (T,) frames where projection ran
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _chebyshev_interior_point(eq: NDArray[np.float64]) -> NDArray[np.float64] | None:
    """Find a strictly interior point ``x`` of ``{x : n_i . x + b_i <= 0}`` via LP."""
    n = eq[:, :3]
    b = eq[:, 3]
    # Maximize r  <=>  minimize -r  s.t.  n_i . x + r <= -b_i,  r >= 0.
    c = np.array([0.0, 0.0, 0.0, -1.0], dtype=np.float64)
    A_ub = np.hstack([n, np.ones((len(eq), 1), dtype=np.float64)])
    b_ub = -b
    bounds = [(-1e3, 1e3), (-1e3, 1e3), (-1e3, 1e3), (0.0, 1e3)]
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
    if not res.success or res.x is None or float(res.x[3]) < 1e-6:
        return None
    return np.asarray(res.x[:3], dtype=np.float64)


def _polytope_vertices_from_planes(eq: NDArray[np.float64]) -> NDArray[np.float64]:
    """Reconstruct all vertices of a bounded convex polytope ``{x : n_i . x + b_i <= 0}``.

    Returns an empty ``(0, 3)`` array if the half-space intersection is empty,
    degenerate, or unbounded (i.e. outward normals do not positively span ``R^3``).
    """
    empty = np.zeros((0, 3), dtype=np.float64)
    valid = np.linalg.norm(eq[:, :3], axis=1) > 1e-9
    eq_v = eq[valid]
    if len(eq_v) < 4:
        return empty
    # A non-empty polyhedron is compact iff 0 lies strictly inside conv(outward_normals).
    try:
        n_hull = ConvexHull(eq_v[:, :3])
        if not np.all(n_hull.equations[:, 3] < -1e-7):
            return empty
        interior = _chebyshev_interior_point(eq_v)
        if interior is None:
            return empty
        hs = HalfspaceIntersection(eq_v, interior)
        verts = np.unique(np.asarray(hs.intersections, dtype=np.float64), axis=0)
    except Exception:
        return empty
    return verts if (len(verts) >= 4 and np.all(np.isfinite(verts))) else empty


def _sample_polytope_from_planes(
    eq: NDArray[np.float64],
    n_samples: int,
    seed: int = 0,
) -> NDArray[np.float64]:
    """Reconstruct boundary samples of a convex polytope from its half-spaces ``(M, 4)``."""
    verts = _polytope_vertices_from_planes(eq)
    if len(verts) < 4:
        return np.zeros((0, 3), dtype=np.float64)
    import trimesh

    try:
        hull = ConvexHull(verts, qhull_options="QJ")
        ch = trimesh.Trimesh(vertices=verts, faces=hull.simplices, process=False)
        sp, _ = trimesh.sample.sample_surface(ch, max(256, 4 * int(n_samples)), seed=seed)
        pool = np.vstack([verts[hull.vertices], np.asarray(sp, dtype=np.float64)])
    except Exception:
        pool = verts
    return pool[_farthest_subset(pool, int(n_samples))]


def ensure_object_part_geometry(
    object_parts: ObjectConvexParts,
    *,
    n_samples: int = 128,
    seam_eps: float = 2e-4,
) -> dict[str, NDArray[np.float64] | NDArray[np.bool_]]:
    """Return padded part geometry arrays for bidirectional convex-hull projection."""
    P = object_parts.num_parts
    eq_all = np.asarray(object_parts.planes_local, dtype=np.float64)  # (P, H, 4)
    valid_p = np.asarray(object_parts.valid_parts, dtype=bool)
    outer_pl = (
        np.asarray(object_parts.outer_plane_mask, dtype=bool)
        if object_parts.outer_plane_mask is not None
        else (np.linalg.norm(eq_all[..., :3], axis=-1) > 1e-9)
    )

    if object_parts.part_samples_local is not None and object_parts.part_samples_mask is not None:
        o_pts = np.asarray(object_parts.part_samples_local, dtype=np.float64)
        o_mask = np.asarray(object_parts.part_samples_mask, dtype=bool)
    else:
        S = int(n_samples)
        o_pts = np.zeros((P, S, 3), dtype=np.float64)
        o_mask = np.zeros((P, S), dtype=bool)
        # Reconstruct per-part boundary samples and prune points buried in sibling parts.
        raw_samples: list[NDArray[np.float64]] = []
        for pi in range(P):
            if not valid_p[pi]:
                raw_samples.append(np.zeros((0, 3), dtype=np.float64))
                continue
            raw_samples.append(_sample_polytope_from_planes(eq_all[pi], S, seed=pi))
        for pi in range(P):
            pts = raw_samples[pi]
            if len(pts) == 0:
                continue
            if P > 1:
                buried = np.zeros(len(pts), dtype=bool)
                for qi in range(P):
                    if qi == pi or not valid_p[qi]:
                        continue
                    eq_q = eq_all[qi]
                    v_q = np.linalg.norm(eq_q[:, :3], axis=1) > 1e-9
                    if not np.any(v_q):
                        continue
                    sd_q = (pts @ eq_q[v_q, :3].T + eq_q[v_q, 3]).max(axis=1)
                    buried |= sd_q < -seam_eps
                kept = pts[~buried]
                if len(kept) >= 8:
                    pts = kept
            m = min(len(pts), S)
            o_pts[pi, :m] = pts[:m]
            o_pts[pi, m:] = pts[0]
            o_mask[pi, :m] = True

    o_cen = np.zeros((P, 3), dtype=np.float64)
    o_rad = np.zeros(P, dtype=np.float64)
    for pi in range(P):
        if not valid_p[pi]:
            continue
        pts_v = o_pts[pi, o_mask[pi]]
        # Always enclose the FULL convex part reconstructed from planes_local so partial
        # exposed-face sample sets (after sibling pruning or caller-provided subsets) can
        # never shrink the broad-phase bounding sphere and discard valid Direction-1 checks.
        poly_verts = _polytope_vertices_from_planes(eq_all[pi])
        if len(poly_verts) >= 4:
            bound_pts = np.vstack([poly_verts, pts_v]) if len(pts_v) > 0 else poly_verts
            cen = 0.5 * (bound_pts.min(axis=0) + bound_pts.max(axis=0))
            rad = float(np.linalg.norm(bound_pts - cen[None, :], axis=1).max())
            o_cen[pi] = cen
            o_rad[pi] = rad
        else:
            # Planes do not reconstruct a bounded polytope — disable b2 broad-phase pruning.
            o_rad[pi] = np.inf

    return {
        "o_pts": o_pts,
        "o_mask": o_mask,
        "o_eq": eq_all,
        "o_outer": outer_pl,
        "o_cen": o_cen,
        "o_rad": o_rad,
        "part_ok": valid_p.astype(np.float64),
    }


def _smallest_k(x, k: int):
    import jax.numpy as jnp

    vals, idx = [], []
    ar = jnp.arange(x.shape[-1])
    for _ in range(int(k)):
        j = jnp.argmin(x, axis=-1)
        vals.append(jnp.take_along_axis(x, j[..., None], axis=-1)[..., 0])
        idx.append(j)
        x = jnp.where(ar == j[..., None], jnp.inf, x)
    return jnp.stack(vals, axis=-1), jnp.stack(idx, axis=-1)


def bidirectional_hull_rows(
    hand: DexterousHandModel,
    x,
    rot_p,
    tp,
    part_ok,
    o_pts,
    o_mask,
    o_eq,
    o_outer,
    o_cen,
    o_rad,
    *,
    n_pairs: int = 48,
    rows_per_dir: int = 4,
    max_rows: int = 128,
):
    """Evaluate exact bidirectional convex-hull clearance rows and Jacobians at ``x``.

    Returns ``(phi [N_qp], G [N_qp, nv], valid [N_qp], near_any, min_phi)`` where
    ``phi`` is signed clearance in metres (negative = penetrating) and
    ``G @ v <= phi + tol_m`` linearizes ``phi(x) + d(phi)/dv @ v >= -tol_m``.
    """
    import jax
    import jax.numpy as jnp

    Rp = rot_p
    skew, _, _, _, _, _ = _jax_helpers()
    P, Jv, Jw, orig = hand.coupled.link_poses_and_jacobians(x)

    def jpt(lk, pts_w):
        return Jv[lk] - jnp.einsum("nij,njk->nik", skew(pts_w - orig[lk]), Jw[lk])

    g_link = jnp.asarray(hand.geometry.link_hull_idx, dtype=jnp.int32)
    g_pts = jnp.asarray(hand.geometry.link_hull_pts, dtype=jnp.float64)
    g_mask = jnp.asarray(hand.geometry.link_hull_mask, dtype=jnp.bool_)
    g_eq = jnp.asarray(hand.geometry.link_hull_eq, dtype=jnp.float64)
    g_cen = jnp.asarray(hand.geometry.link_hull_center, dtype=jnp.float64)
    g_rad = jnp.asarray(hand.geometry.link_hull_radius, dtype=jnp.float64)

    G_n = int(g_link.shape[0])
    P_n = int(Rp.shape[0])
    Bp = min(int(n_pairs), max(G_n * P_n, 1))
    M_dir = int(rows_per_dir)
    N_cand = 2 * Bp * M_dir
    N_qp = min(int(max_rows), N_cand)

    Tg = P[g_link]
    Rg, pg = Tg[:, :3, :3], Tg[:, :3, 3]
    hc_w = jnp.einsum("gij,gj->gi", Rg, g_cen) + pg
    oc_w = jnp.einsum("pij,pj->pi", Rp, o_cen) + tp

    # Exact plane-sphere separation lower bound per (hand geom, object part).
    hc_in_p = jnp.einsum("pji,gpj->gpi", Rp, hc_w[:, None, :] - tp[None, :, :])
    b1 = (
        jnp.max(jnp.einsum("gpi,phi->gph", hc_in_p, o_eq[:, :, :3]) + o_eq[None, :, :, 3], axis=-1)
        - g_rad[:, None]
    )
    oc_in_g = jnp.einsum("gji,gpj->gpi", Rg, oc_w[None, :, :] - pg[:, None, :])
    b2_raw = (
        jnp.max(jnp.einsum("gpi,ghi->gph", oc_in_g, g_eq[:, :, :3]) + g_eq[:, None, :, 3], axis=-1)
        - o_rad[None, :]
    )
    has_safe_o_bound = jnp.isfinite(o_rad) & (o_rad > 0.0)
    b2 = jnp.where(has_safe_o_bound[None, :], b2_raw, -jnp.inf)
    pbound = jnp.where(part_ok[None, :] > 0.5, jnp.maximum(b1, b2), jnp.inf)
    min_pbound = jnp.min(pbound)

    neg_s, flat_ids = jax.lax.top_k(-pbound.reshape(-1), Bp)
    pair_ok = (-neg_s) < _PAIR_BAND_M
    gi = flat_ids // P_n
    pi = flat_ids % P_n

    Rg_b, pg_b = Rg[gi], pg[gi]
    Rp_b, tp_b = Rp[pi], tp[pi]

    # Direction 1: hand hull samples in object part planes (exterior exit plane when penetrating).
    hp_b = g_pts[gi]
    hm_b = g_mask[gi]
    Xw = jnp.einsum("bij,bsj->bsi", Rg_b, hp_b) + pg_b[:, None, :]
    Xp = jnp.einsum("bji,bsj->bsi", Rp_b, Xw - tp_b[:, None, :])
    oeq_b = o_eq[pi]
    oout_b = o_outer[pi]
    V1 = jnp.einsum("bsi,bhi->bsh", Xp, oeq_b[:, :, :3]) + oeq_b[:, None, :, 3]
    v1_all = jnp.max(V1, axis=-1)
    phi1_raw, s1 = _smallest_k(jnp.where(hm_b & pair_ok[:, None], v1_all, jnp.inf), M_dir)
    V1_sel = jnp.take_along_axis(V1, s1[..., None], axis=1)  # (Bp, M_dir, Ho)
    h1_all = jnp.argmax(V1_sel, axis=-1)
    V1_out = jnp.where(oout_b[:, None, :], V1_sel, -1e9)
    any_out = jnp.any(oout_b, axis=-1)[:, None]
    h1_out = jnp.argmax(V1_out, axis=-1)
    h1 = jnp.where((phi1_raw <= 0.0) & any_out, h1_out, h1_all)
    phi1 = jnp.take_along_axis(V1_sel, h1[..., None], axis=-1)[..., 0]
    pw1 = jnp.take_along_axis(Xw, s1[..., None], axis=1)
    n_loc1 = jnp.take_along_axis(oeq_b[:, None, :, :3], h1[:, :, None, None], axis=2)[..., 0, :]
    n_push1 = jnp.einsum("bij,bmj->bmi", Rp_b, n_loc1)
    ok1 = pair_ok[:, None] & jnp.isfinite(phi1_raw) & (phi1_raw < _PAIR_BAND_M)

    # Direction 2: outer object part samples in moving hand link hull planes.
    op_b = o_pts[pi]
    om_b = o_mask[pi]
    Yw = jnp.einsum("bij,bsj->bsi", Rp_b, op_b) + tp_b[:, None, :]
    Yl = jnp.einsum("bji,bsj->bsi", Rg_b, Yw - pg_b[:, None, :])
    heq_b = g_eq[gi]
    V2 = jnp.einsum("bsi,bhi->bsh", Yl, heq_b[:, :, :3]) + heq_b[:, None, :, 3]
    v2_all = jnp.max(V2, axis=-1)
    phi2, s2 = _smallest_k(jnp.where(om_b & pair_ok[:, None], v2_all, jnp.inf), M_dir)
    V2_sel = jnp.take_along_axis(V2, s2[..., None], axis=1)
    h2 = jnp.argmax(V2_sel, axis=-1)
    pw2 = jnp.take_along_axis(Yw, s2[..., None], axis=1)
    n_loc2 = jnp.take_along_axis(heq_b[:, None, :, :3], h2[:, :, None, None], axis=2)[..., 0, :]
    # Outward hand normal points into object; push-out normal is -R_g @ n_loc2.
    n_push2 = -jnp.einsum("bij,bmj->bmi", Rg_b, n_loc2)
    ok2 = pair_ok[:, None] & jnp.isfinite(phi2) & (phi2 < _PAIR_BAND_M)

    links_b = jnp.broadcast_to(g_link[gi][:, None], (Bp, M_dir))
    phi_all = jnp.concatenate([phi1.reshape(-1), phi2.reshape(-1)], axis=0)
    ok_all = jnp.concatenate([ok1.reshape(-1), ok2.reshape(-1)], axis=0)
    pw_all = jnp.concatenate([pw1.reshape(-1, 3), pw2.reshape(-1, 3)], axis=0)
    np_all = jnp.concatenate([n_push1.reshape(-1, 3), n_push2.reshape(-1, 3)], axis=0)
    lk_all = jnp.concatenate([links_b.reshape(-1), links_b.reshape(-1)], axis=0)

    score = jnp.where(ok_all, phi_all, 1.0)
    if N_qp < N_cand:
        _, sel = jax.lax.top_k(-score, N_qp)
    else:
        sel = jnp.arange(N_cand)
    phi_q = jnp.where(ok_all[sel], phi_all[sel], 1.0)
    valid_q = ok_all[sel]
    G_q = -jnp.einsum("ri,rij->rj", np_all[sel], jpt(lk_all[sel], pw_all[sel]))
    G_q = jnp.where(valid_q[:, None], G_q, 0.0)
    min_phi = jnp.min(jnp.where(ok_all, phi_all, 0.0))
    return phi_q, G_q, valid_q, min_pbound < _NEAR_SKIP_M, min_phi


def project_parts_trajectory(
    hand: DexterousHandModel,
    q_init: NDArray[np.float64],
    object_parts: ObjectConvexParts,
    *,
    settings: PartsProjectionSettings | None = None,
    pad_active: NDArray[np.bool_] | None = None,
    pad_target_pts: NDArray[np.float64] | None = None,
) -> PartsProjectionResult:
    """Project ``q_init [T, 6 + n_act]`` to enforce bidirectional convex-hull clearance."""
    from hhtools.retarget.frax_backend._jax_env import configure_jax

    configure_jax()
    import elastiqp.jax as eqp
    import jax
    import jax.numpy as jnp

    st = settings or PartsProjectionSettings()
    q0_np = np.asarray(q_init, dtype=np.float64).copy()
    T = len(q0_np)
    if T == 0:
        empty = np.zeros(0, dtype=np.float64)
        return PartsProjectionResult(
            q=q0_np,
            pen_before_mm=empty,
            pen_after_mm=empty,
            active_frames=np.zeros(0, dtype=bool),
            diagnostics={"max_pen_before_mm": 0.0, "max_pen_after_mm": 0.0, "active_frames": 0},
        )
    if object_parts.num_frames != T:
        raise ValueError(
            f"object_parts frames ({object_parts.num_frames}) != trajectory frames ({T})"
        )

    part_geom = ensure_object_part_geometry(object_parts, n_samples=st.part_samples)
    o_pts_j = jnp.asarray(part_geom["o_pts"], dtype=jnp.float64)
    o_mask_j = jnp.asarray(part_geom["o_mask"], dtype=jnp.bool_)
    o_eq_j = jnp.asarray(part_geom["o_eq"], dtype=jnp.float64)
    o_outer_j = jnp.asarray(part_geom["o_outer"], dtype=jnp.bool_)
    o_cen_j = jnp.asarray(part_geom["o_cen"], dtype=jnp.float64)
    o_rad_j = jnp.asarray(part_geom["o_rad"], dtype=jnp.float64)
    part_ok_j = jnp.asarray(part_geom["part_ok"], dtype=jnp.float64)

    skew, aa_to_quat, quat_to_aa, _, _, seg_params = _jax_helpers()
    coupled = hand.coupled
    nv = coupled.nv
    n_act = hand.n_actuated
    q_lo = jnp.asarray(hand.spec.joint_lower, dtype=jnp.float64)
    q_hi = jnp.asarray(hand.spec.joint_upper, dtype=jnp.float64)

    n_pads = len(hand.pad_links)
    pad_lidx = jnp.asarray(hand.pad_link_index, dtype=jnp.int32)
    pad_pts_loc = jnp.asarray(hand.geometry.pad_points, dtype=jnp.float64)
    pad_nrm_loc = jnp.asarray(hand.geometry.pad_normals, dtype=jnp.float64)
    pad_valid = jnp.asarray(hand.geometry.pad_valid, dtype=jnp.bool_)

    cap_lidx = jnp.asarray(hand.capsule_link_index, dtype=jnp.int32)
    cap_p0 = jnp.asarray(hand.geometry.capsule_p0, dtype=jnp.float64)
    cap_p1 = jnp.asarray(hand.geometry.capsule_p1, dtype=jnp.float64)
    cap_r = jnp.asarray(hand.geometry.capsule_radius, dtype=jnp.float64)
    has_self = len(hand.self_pairs) > 0 and hand.n_finger_pairs > 0
    ci = (
        jnp.asarray(hand.self_pairs[:, 0], dtype=jnp.int32) if has_self else jnp.zeros(0, jnp.int32)
    )
    cj = (
        jnp.asarray(hand.self_pairs[:, 1], dtype=jnp.int32) if has_self else jnp.zeros(0, jnp.int32)
    )
    n_fp = hand.n_finger_pairs if has_self else 0
    per_fp = hand.pairs_per_finger_pair if has_self else 1

    palm_lidx = int(hand.link_index[hand.spec.palm_link])
    palm_eq = jnp.asarray(hand.geometry.palm_hull_eq, dtype=jnp.float64)
    tip_lidx = jnp.asarray(hand.tip_link_index, dtype=jnp.int32)
    apex_loc = jnp.asarray(hand.geometry.apex, dtype=jnp.float64)
    n_palm = int(tip_lidx.shape[0])

    G_n = int(hand.geometry.link_hull_idx.shape[0])
    P_n = int(object_parts.num_parts)
    Bp = min(int(st.max_pairs), max(G_n * P_n, 1))
    N_qp = min(int(st.max_pen_rows), 2 * Bp * int(st.rows_per_dir))

    w_fid_np = np.concatenate(
        [
            np.full(3, float(st.w_t) * _MM),
            np.full(3, float(st.w_r)),
            np.full(n_act, float(st.w_j)),
        ]
    )
    w_fid2 = jnp.asarray(w_fid_np**2, dtype=jnp.float64)
    H_prior = jnp.diag(w_fid2)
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
    tot_cap = jnp.asarray(
        np.concatenate(
            [
                np.full(3, float(st.total_t_m)),
                np.full(3, float(st.total_rot_rad)),
                np.full(n_act, float(st.total_joint_rad)),
            ]
        ),
        dtype=jnp.float64,
    )
    tol_m = float(st.tol_mm) / _MM
    reach_m = max(float(st.reach_mm) / _MM, 0.005)
    self_m = float(st.self_margin_mm) / _MM
    palm_m = float(st.palm_margin_mm) / _MM

    n_ineq_rows = N_qp + n_fp + n_palm
    qp_pen = jnp.concatenate(
        [
            jnp.full(n_ineq_rows, float(st.row_penalty), dtype=jnp.float64),
            jnp.full(2 * nv, float(st.box_penalty), dtype=jnp.float64),
        ]
    )

    def self_and_palm_rows(poses, j_v, j_w, orig, gap_ref, palm_ref):
        P, Jv, Jw = poses, j_v, j_w

        def jpt(lk, pts_w):
            return Jv[lk] - jnp.einsum("nij,njk->nik", skew(pts_w - orig[lk]), Jw[lk])

        G_parts, h_parts = [], []
        if has_self:
            Tc = P[cap_lidx]
            cp0 = jnp.einsum("cij,cj->ci", Tc[:, :3, :3], cap_p0) + Tc[:, :3, 3]
            cp1 = jnp.einsum("cij,cj->ci", Tc[:, :3, :3], cap_p1) + Tc[:, :3, 3]
            sa, tb = seg_params(cp0[ci], cp1[ci], cp0[cj], cp1[cj])
            pa = cp0[ci] + sa[:, None] * (cp1[ci] - cp0[ci])
            pb = cp0[cj] + tb[:, None] * (cp1[cj] - cp0[cj])
            dist = jnp.sqrt(jnp.sum((pa - pb) ** 2, axis=-1) + 1e-24)
            gap = dist - cap_r[ci] - cap_r[cj]
            k_min = jnp.argmin(gap.reshape(n_fp, per_fp), axis=-1) + per_fp * jnp.arange(n_fp)
            nrm = (pa[k_min] - pb[k_min]) / jnp.maximum(dist[k_min, None], 1e-12)
            G_cap = -jnp.einsum(
                "pi,pij->pj",
                nrm,
                jpt(cap_lidx[ci[k_min]], pa[k_min]) - jpt(cap_lidx[cj[k_min]], pb[k_min]),
            )
            G_parts.append(G_cap)
            h_parts.append(gap[k_min] - gap_ref)

        Rp_l = P[palm_lidx, :3, :3]
        pp_l = P[palm_lidx, :3, 3]
        dpp = Jv[palm_lidx] - skew(pp_l - orig[palm_lidx]) @ Jw[palm_lidx]
        Tt = P[tip_lidx]
        Xw = jnp.einsum("fij,fj->fi", Tt[:, :3, :3], apex_loc) + Tt[:, :3, 3]
        Xp = jnp.einsum("ji,cj->ci", Rp_l, Xw - pp_l[None, :])
        pvals = Xp @ palm_eq[:, :3].T + palm_eq[None, :, 3]
        pplane = jnp.argmax(pvals, axis=-1)
        pgap = pvals[jnp.arange(n_palm), pplane]
        sw_p = jnp.einsum("cij,jk->cik", skew(Xw - pp_l[None, :]), Jw[palm_lidx])
        dXp = jnp.einsum("ji,cjk->cik", Rp_l, jpt(tip_lidx, Xw) - dpp[None, :, :] + sw_p)
        G_palm = -jnp.einsum("ci,cij->cj", palm_eq[pplane, :3], dXp)
        G_parts.append(G_palm)
        h_parts.append(pgap - palm_ref)
        return jnp.concatenate(G_parts, axis=0), jnp.concatenate(h_parts, axis=0)

    def solve_frame(carry, fr):
        delta_prev, has_prev = carry
        q_ref = fr["q_ref"]
        Rp = fr["Rp"]
        tp = fr["tp"]
        p_act = fr["p_act"]
        p_tgt = fr["p_tgt"]

        x0 = jnp.concatenate([q_ref[:3], aa_to_quat(q_ref[3:6]), q_ref[6:]])
        _, _, _, _, min_phi0 = bidirectional_hull_rows(
            hand,
            x0,
            Rp,
            tp,
            part_ok_j,
            o_pts_j,
            o_mask_j,
            o_eq_j,
            o_outer_j,
            o_cen_j,
            o_rad_j,
            n_pairs=Bp,
            rows_per_dir=int(st.rows_per_dir),
            max_rows=N_qp,
        )
        pen0_mm = jnp.maximum(-min_phi0 * _MM, 0.0)

        def already_clear(_):
            return (jnp.zeros(nv, dtype=jnp.float64), jnp.zeros((), dtype=jnp.float64)), (
                q_ref,
                jnp.zeros(nv, dtype=jnp.float64),
                H_prior,
                jnp.zeros((), dtype=jnp.bool_),
                pen0_mm,
                pen0_mm,
            )

        def project_active(_):
            P0 = coupled.link_poses(x0)
            # Pick nearest valid pad sample to target for gentle contact retention.
            T_pad0 = P0[pad_lidx]
            pad_w0 = (
                jnp.einsum("fij,fsj->fsi", T_pad0[:, :3, :3], pad_pts_loc) + T_pad0[:, None, :3, 3]
            )
            d2 = jnp.where(pad_valid, jnp.sum((pad_w0 - p_tgt[:, None, :]) ** 2, axis=-1), 1e6)
            best_s = jnp.argmin(d2, axis=-1)
            ar_f = jnp.arange(n_pads)
            s_loc0 = pad_pts_loc[ar_f, best_s]
            n_loc0 = pad_nrm_loc[ar_f, best_s]
            s_w0 = pad_w0[ar_f, best_s]
            dist0 = jnp.sqrt(jnp.sum((s_w0 - p_tgt) ** 2, axis=-1) + 1e-18)
            taper = jnp.clip(1.0 - dist0 / reach_m, 0.0, 1.0) ** 2
            wg = float(st.w_gap) * p_act * taper

            if has_self:
                Tc0 = P0[cap_lidx]
                cp0_0 = jnp.einsum("cij,cj->ci", Tc0[:, :3, :3], cap_p0) + Tc0[:, :3, 3]
                cp1_0 = jnp.einsum("cij,cj->ci", Tc0[:, :3, :3], cap_p1) + Tc0[:, :3, 3]
                sa0, tb0 = seg_params(cp0_0[ci], cp1_0[ci], cp0_0[cj], cp1_0[cj])
                pa0 = cp0_0[ci] + sa0[:, None] * (cp1_0[ci] - cp0_0[ci])
                pb0 = cp0_0[cj] + tb0[:, None] * (cp1_0[cj] - cp0_0[cj])
                dist_s0 = jnp.sqrt(jnp.sum((pa0 - pb0) ** 2, axis=-1) + 1e-24)
                gap_s0 = dist_s0 - cap_r[ci] - cap_r[cj]
                gap_ref = jnp.minimum(jnp.min(gap_s0.reshape(n_fp, per_fp), axis=-1), self_m)
            else:
                gap_ref = jnp.zeros(0, dtype=jnp.float64)

            Rp_l0 = P0[palm_lidx, :3, :3]
            pp_l0 = P0[palm_lidx, :3, 3]
            Tt0 = P0[tip_lidx]
            Xw0 = jnp.einsum("fij,fj->fi", Tt0[:, :3, :3], apex_loc) + Tt0[:, :3, 3]
            Xp0 = jnp.einsum("ji,cj->ci", Rp_l0, Xw0 - pp_l0[None, :])
            palm_ref = jnp.minimum(
                jnp.max(Xp0 @ palm_eq[:, :3].T + palm_eq[None, :, 3], axis=-1), palm_m
            )

            def body_iter(_, c_it):
                x, delta = c_it
                phi_q, G_pen, valid_q, _, _ = bidirectional_hull_rows(
                    hand,
                    x,
                    Rp,
                    tp,
                    part_ok_j,
                    o_pts_j,
                    o_mask_j,
                    o_eq_j,
                    o_outer_j,
                    o_cen_j,
                    o_rad_j,
                    n_pairs=Bp,
                    rows_per_dir=int(st.rows_per_dir),
                    max_rows=N_qp,
                )
                h_pen = jnp.where(valid_q, phi_q + tol_m, 1.0)
                P, Jv, Jw, orig = coupled.link_poses_and_jacobians(x)

                def jpt(lk, pts_w):
                    return Jv[lk] - jnp.einsum("nij,njk->nik", skew(pts_w - orig[lk]), Jw[lk])

                G_self, h_self = self_and_palm_rows(P, Jv, Jw, orig, gap_ref, palm_ref)
                w_seq = has_prev * float(st.smooth_vel)
                H = jnp.diag((1.0 + w_seq) * w_fid2 + 1e-6)
                g = w_fid2 * delta + w_seq * w_fid2 * (delta - delta_prev)

                Tp = P[pad_lidx]
                s_w = jnp.einsum("fij,fj->fi", Tp[:, :3, :3], s_loc0) + Tp[:, :3, 3]
                n_w = jnp.einsum("fij,fj->fi", Tp[:, :3, :3], n_loc0)
                diff = s_w - p_tgt
                Jp_pad = jpt(pad_lidx, s_w)
                r_n = wg * _MM * jnp.sum(n_w * diff, axis=-1)
                J_n = (wg * _MM)[:, None] * jnp.einsum("fi,fij->fj", n_w, Jp_pad)
                r_t = (0.35 * wg[:, None] * _MM * diff).reshape(-1)
                J_t = (0.35 * wg[:, None, None] * _MM * Jp_pad).reshape(-1, nv)
                H = H + J_n.T @ J_n + J_t.T @ J_t
                g = g + J_n.T @ r_n + J_t.T @ r_t

                room_lo = jnp.concatenate([jnp.full(6, -jnp.inf), q_lo - x[7:]])
                room_hi = jnp.concatenate([jnp.full(6, jnp.inf), q_hi - x[7:]])
                lb = jnp.maximum(jnp.maximum(-tot_cap - delta, room_lo), -step_cap)
                ub = jnp.maximum(jnp.minimum(jnp.minimum(tot_cap - delta, room_hi), step_cap), lb)

                Ga = jnp.concatenate(
                    [
                        G_pen,
                        G_self,
                        jnp.eye(nv, dtype=jnp.float64),
                        -jnp.eye(nv, dtype=jnp.float64),
                    ],
                    axis=0,
                )
                ha = jnp.concatenate([h_pen, h_self, ub, -lb], axis=0)
                scale = 1e-4
                v = eqp.solve(
                    scale * H,
                    scale * g,
                    Ga,
                    ha,
                    penalty=qp_pen,
                    eps_abs=float(st.qp_tol),
                    ruiz=False,
                ).x
                v = jnp.clip(v, lb, ub)
                xn = coupled.integrate(x, v, 1.0)
                xn = xn.at[7:].set(jnp.clip(xn[7:], q_lo, q_hi))
                return xn, delta + v

            xf, df = jax.lax.fori_loop(
                0, int(st.iters), body_iter, (x0, jnp.zeros(nv, dtype=jnp.float64))
            )
            phi_f, G_pen_f, valid_f, _, min_phi_f = bidirectional_hull_rows(
                hand,
                xf,
                Rp,
                tp,
                part_ok_j,
                o_pts_j,
                o_mask_j,
                o_eq_j,
                o_outer_j,
                o_cen_j,
                o_rad_j,
                n_pairs=Bp,
                rows_per_dir=int(st.rows_per_dir),
                max_rows=N_qp,
            )
            Pf, Jvf, Jwf, Of = coupled.link_poses_and_jacobians(xf)
            G_self_f, h_self_f = self_and_palm_rows(Pf, Jvf, Jwf, Of, gap_ref, palm_ref)

            # Information matrix pins active non-penetration & self-collision normals.
            m_pen_mm = (phi_f + tol_m) * _MM
            wr_pen = (500.0 * _MM) * valid_f * jax.nn.sigmoid((0.30 - m_pen_mm) / 0.12)
            Jp = wr_pen[:, None] * G_pen_f
            m_self_mm = h_self_f * _MM
            wr_self = (500.0 * _MM) * jax.nn.sigmoid((0.25 - m_self_mm) / 0.10)
            Js = wr_self[:, None] * G_self_f
            H_info = H_prior + Jp.T @ Jp + Js.T @ Js

            qf = jnp.concatenate([xf[:3], quat_to_aa(xf[3:7]), xf[7:]])
            pen_f_mm = jnp.maximum(-min_phi_f * _MM, 0.0)
            return (df, jnp.ones((), dtype=jnp.float64)), (
                qf,
                df,
                H_info,
                jnp.ones((), dtype=jnp.bool_),
                pen0_mm,
                pen_f_mm,
            )

        need = (min_phi0 < -tol_m) | ((float(st.w_gap) > 0.0) & jnp.any(p_act > 0.5))
        return jax.lax.cond(need, project_active, already_clear, None)

    @jax.jit
    def run_scan(frames):
        carry0 = (jnp.zeros(nv, dtype=jnp.float64), jnp.zeros((), dtype=jnp.float64))
        _, outs = jax.lax.scan(solve_frame, carry0, frames)
        return outs

    eval_pen_batch = jax.jit(
        jax.vmap(
            lambda q_in, rot_p, tp: jnp.maximum(
                -bidirectional_hull_rows(
                    hand,
                    jnp.concatenate([q_in[:3], aa_to_quat(q_in[3:6]), q_in[6:]]),
                    rot_p,
                    tp,
                    part_ok_j,
                    o_pts_j,
                    o_mask_j,
                    o_eq_j,
                    o_outer_j,
                    o_cen_j,
                    o_rad_j,
                    n_pairs=Bp,
                    rows_per_dir=int(st.rows_per_dir),
                    max_rows=N_qp,
                )[4]
                * _MM,
                0.0,
            )
        )
    )

    integrate_batch = jax.jit(
        jax.vmap(
            lambda q0, dv: coupled.integrate(
                jnp.concatenate([q0[:3], aa_to_quat(q0[3:6]), q0[6:]]), dv, 1.0
            )
        )
    )

    p_act_np = (
        np.asarray(pad_active, dtype=np.float64)
        if pad_active is not None
        else np.zeros((T, n_pads), dtype=np.float64)
    )
    p_tgt_np = (
        np.asarray(pad_target_pts, dtype=np.float64)
        if pad_target_pts is not None
        else np.zeros((T, n_pads, 3), dtype=np.float64)
    )
    Rp_j = jnp.asarray(object_parts.part_poses[..., :3, :3], dtype=jnp.float64)
    tp_j = jnp.asarray(object_parts.part_poses[..., :3, 3], dtype=jnp.float64)
    frames = {
        "q_ref": jnp.asarray(q0_np, dtype=jnp.float64),
        "Rp": Rp_j,
        "tp": tp_j,
        "p_act": jnp.asarray(p_act_np, dtype=jnp.float64),
        "p_tgt": jnp.asarray(p_tgt_np, dtype=jnp.float64),
    }

    q_proj_j, deltas_j, hess_j, active_j, pen0_j, pen_pre_j = run_scan(frames)
    q_proj = np.array(q_proj_j, dtype=np.float64, copy=True)
    q_proj[:, 3:6] = unwrap_rotvec(q_proj[:, 3:6])
    pen0_np = np.asarray(pen0_j, dtype=np.float64)
    pen_pre_np = np.asarray(pen_pre_j, dtype=np.float64)
    active_np = np.asarray(active_j, dtype=bool)

    if st.info_smooth and T >= 3 and bool(active_np.any()):
        sm_d = info_smooth_deltas(
            np.asarray(deltas_j, dtype=np.float64),
            np.asarray(hess_j, dtype=np.float64),
            w_fid_np,
            float(st.info_lambda),
        )
        xs_sm = np.asarray(
            integrate_batch(jnp.asarray(q0_np, dtype=jnp.float64), jnp.asarray(sm_d)),
            dtype=np.float64,
        )
        rv_sm = unwrap_rotvec(Rotation.from_quat(xs_sm[:, [4, 5, 6, 3]]).as_rotvec())
        q_out = np.concatenate([xs_sm[:, :3], rv_sm, xs_sm[:, 7:]], axis=1)
        q_out[:, 6:] = np.clip(q_out[:, 6:], hand.spec.joint_lower, hand.spec.joint_upper)
        pen_after_np = np.asarray(
            eval_pen_batch(jnp.asarray(q_out, dtype=jnp.float64), Rp_j, tp_j), dtype=np.float64
        )
    else:
        q_out = q_proj
        q_out[:, 6:] = np.clip(q_out[:, 6:], hand.spec.joint_lower, hand.spec.joint_upper)
        pen_after_np = pen_pre_np

    return PartsProjectionResult(
        q=q_out,
        pen_before_mm=pen0_np,
        pen_after_mm=pen_after_np,
        active_frames=active_np,
        diagnostics={
            "max_pen_before_mm": float(pen0_np.max()),
            "max_pen_after_mm": float(pen_after_np.max()),
            "max_pen_pre_smooth_mm": float(pen_pre_np.max()),
            "active_frames": int(active_np.sum()),
        },
    )


__all__ = [
    "PartsProjectionResult",
    "PartsProjectionSettings",
    "bidirectional_hull_rows",
    "ensure_object_part_geometry",
    "project_parts_trajectory",
]
