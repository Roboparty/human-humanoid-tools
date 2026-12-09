# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
# Adapted in part from Extreme Motion Retargeting (EMR, Apache-2.0).
"""Object-SDF surface polish for dexterous hand trajectories (EMR Phase 4).

Refines a dexterous hand trajectory ``q [T, 6 + n_act]`` directly against an
:class:`~hhtools.retarget.frax_backend.objects.ObjectSDF` signed-distance grid:

* Softplus one-sided penetration rows on the deepest ``surface_k`` samples per link;
* Optional contact-pad surface-gap rows bringing active contact pads onto the object surface;
* Softplus cross-finger capsule clearance rows;
* Prior toward the incoming pose + bound-handling active-set Gauss-Newton steps;
* Optional monotone backtracking (full / half / quarter step) to prevent thin-wall jump-through;
* Information-weighted banded temporal smoothing (``info``) via ``scipy.linalg.solveh_banded``
  (or Savitzky-Golay ``sg``) so constrained contact/penetration corrections stay sharp while
  unconstrained directions remain smooth.

Zero heavy top-level imports.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import solveh_banded
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation

from hhtools.retarget.dexterous.interaction_mesh import _jax_helpers, unwrap_rotvec
from hhtools.retarget.dexterous.model import DexterousHandModel

_MM = 1000.0
_SOFT_MM = 0.2
_BOUND_ROUNDS = 3
_MONOTONE_SLACK_MM = 0.05


@dataclass(frozen=True)
class SurfacePolishSettings:
    """Hyperparameters for :func:`polish_hand_trajectory`."""

    iters: int = 4
    passes: int = 1
    tol_mm: float = 1.0
    w_pen: float = 250.0
    w_gap: float = 40.0
    w_self: float = 100.0
    w_t: float = 20.0  # per mm
    w_r: float = 2000.0  # per rad
    w_j: float = 800.0  # per rad
    reach_mm: float = 6.0
    surface_k: int = 6
    self_margin_mm: float = 4.0
    step_t_m: float = 0.0025
    step_rot_rad: float = 0.035
    step_joint_rad: float = 0.08
    total_t_m: float = 0.006
    total_rot_rad: float = 0.08
    total_joint_rad: float = 0.25
    monotone: bool = True
    smooth_mode: str = "info"  # "info" | "sg" | "none"
    info_lambda: float = 500.0
    sg_window: int = 7


@dataclass
class SurfacePolishResult:
    """Output of :func:`polish_hand_trajectory`."""

    q: NDArray[np.float64]  # (T, 6 + n_act)
    depth_before_mm: NDArray[np.float64]  # (T,)
    depth_after_mm: NDArray[np.float64]  # (T,)
    diagnostics: dict[str, Any] = field(default_factory=dict)


def info_smooth_deltas(
    deltas: NDArray[np.float64],
    hessians: NDArray[np.float64],
    w_prior: NDArray[np.float64],
    lam: float,
) -> NDArray[np.float64]:
    """Information-weighted banded temporal smoothing of per-frame tangent corrections.

    Minimizes ``sum_t (x_t - d_t)^T H_t (x_t - d_t) + lam * sum_t ||W d^2 x_t||^2``
    via exact banded Cholesky (``solveh_banded``, bandwidth ``2 * nv``).
    """
    T, nv = deltas.shape
    if T < 3 or lam <= 0.0:
        return deltas.copy()
    w2 = float(lam) * (np.asarray(w_prior, dtype=np.float64) ** 2)
    N = T * nv
    bw = 2 * nv
    # Lower banded storage ab[i - j, j] for i >= j.
    ab = np.zeros((bw + 1, N), dtype=np.float64)
    rhs = np.zeros(N, dtype=np.float64)

    for t in range(T):
        Ht = 0.5 * (hessians[t] + hessians[t].T) + 1e-6 * np.eye(nv)
        b0 = t * nv
        rhs[b0 : b0 + nv] = Ht @ deltas[t]
        for r in range(nv):
            for c in range(r + 1):
                ab[r - c, b0 + c] += Ht[r, c]

    # Second-difference acceleration stencil [1, -2, 1] on t = 1..T-2.
    for t in range(1, T - 1):
        i0, i1, i2 = (t - 1) * nv, t * nv, (t + 1) * nv
        for k in range(nv):
            wk = w2[k]
            ab[0, i0 + k] += wk
            ab[0, i1 + k] += 4.0 * wk
            ab[0, i2 + k] += wk
            ab[nv, i0 + k] -= 2.0 * wk
            ab[nv, i1 + k] -= 2.0 * wk
            ab[2 * nv, i0 + k] += wk

    sol = solveh_banded(ab, rhs, lower=True)
    return sol.reshape(T, nv)


def _sample_sdf_trilinear(values, valid_shape, origin, dx, p_local):
    """Differentiable trilinear lookup on an :class:`ObjectSDF` grid (metres)."""
    import jax.numpy as jnp

    g = (p_local - origin) / dx
    top = jnp.asarray(valid_shape, dtype=jnp.float64) - 1.0001
    gc = jnp.clip(g, 0.0, top)
    i0 = jnp.floor(gc).astype(jnp.int32)
    w = gc - i0
    ny, nz = values.shape[1], values.shape[2]
    flat = values.reshape(-1)
    base = (i0[..., 0] * ny + i0[..., 1]) * nz + i0[..., 2]
    out = jnp.zeros(p_local.shape[:-1], dtype=jnp.float64)
    for ox in (0, 1):
        wx = w[..., 0] if ox else 1.0 - w[..., 0]
        for oy in (0, 1):
            wy = w[..., 1] if oy else 1.0 - w[..., 1]
            for oz in (0, 1):
                wz = w[..., 2] if oz else 1.0 - w[..., 2]
                v = flat[base + (ox * ny + oy) * nz + oz]
                out = out + v * wx * wy * wz
    # Outside grid box: add Euclidean excess so gradients still point outward.
    lo_box = origin
    hi_box = origin + (jnp.asarray(valid_shape, dtype=jnp.float64) - 1.0) * dx
    clamped_p = jnp.clip(p_local, lo_box, hi_box)
    excess = jnp.sqrt(jnp.sum((p_local - clamped_p) ** 2, axis=-1) + 1e-24) - 1e-12
    return out + jnp.maximum(excess, 0.0)


def polish_hand_trajectory(
    hand: DexterousHandModel,
    q_init: NDArray[np.float64],
    object_sdf: Any,
    object_poses: NDArray[np.float64],
    *,
    settings: SurfacePolishSettings | None = None,
    pad_active: NDArray[np.bool_] | None = None,
    pad_target_pts: NDArray[np.float64] | None = None,
) -> SurfacePolishResult:
    """Polish ``q_init [T, 6 + n_act]`` against ``object_sdf`` over ``object_poses [T, 4, 4]``."""
    from hhtools.retarget.frax_backend._jax_env import configure_jax

    configure_jax()
    import jax
    import jax.numpy as jnp

    st = settings or SurfacePolishSettings()
    q_cur = np.asarray(q_init, dtype=np.float64).copy()
    T = len(q_cur)
    if T == 0:
        empty = np.zeros(0, dtype=np.float64)
        return SurfacePolishResult(
            q=q_cur,
            depth_before_mm=empty,
            depth_after_mm=empty,
            diagnostics={
                "max_depth_before_mm": 0.0,
                "max_depth_after_mm": 0.0,
                "max_depth_pre_smooth_mm": 0.0,
                "smooth_mode": st.smooth_mode,
            },
        )
    poses_o = np.asarray(object_poses, dtype=np.float64)
    if poses_o.shape != (T, 4, 4):
        raise ValueError(f"object_poses must be ({T}, 4, 4), got {poses_o.shape}")

    skew, aa_to_quat, quat_to_aa, _, _, seg_params = _jax_helpers()
    coupled = hand.coupled
    nv = coupled.nv
    n_act = hand.n_actuated
    q_lo = jnp.asarray(hand.spec.joint_lower, dtype=jnp.float64)
    q_hi = jnp.asarray(hand.spec.joint_upper, dtype=jnp.float64)

    # Surface blocks grouped by link index (per-link top-k selection).
    surf_np = hand.geometry.surface_points
    slink_np = hand.geometry.surface_link_idx
    order = np.argsort(slink_np, kind="stable")
    surf_np = surf_np[order]
    slink_np = slink_np[order]
    cuts = np.r_[0, np.flatnonzero(np.diff(slink_np) != 0) + 1, len(slink_np)]
    blocks = [(int(slink_np[a]), int(a), int(b)) for a, b in zip(cuts[:-1], cuts[1:], strict=True)]
    surf = jnp.asarray(surf_np, dtype=jnp.float64)
    surf_link = jnp.asarray(slink_np, dtype=jnp.int32)

    pad_lidx = jnp.asarray(hand.pad_link_index, dtype=jnp.int32)
    pad_pts_loc = jnp.asarray(hand.geometry.pad_points, dtype=jnp.float64)
    pad_valid = jnp.asarray(hand.geometry.pad_valid, dtype=jnp.bool_)
    n_pads = len(hand.pad_links)

    cap_lidx = jnp.asarray(hand.capsule_link_index, dtype=jnp.int32)
    cap_p0 = jnp.asarray(hand.geometry.capsule_p0, dtype=jnp.float64)
    cap_p1 = jnp.asarray(hand.geometry.capsule_p1, dtype=jnp.float64)
    cap_r = jnp.asarray(hand.geometry.capsule_radius, dtype=jnp.float64)
    has_self = len(hand.self_pairs) > 0
    ci = (
        jnp.asarray(hand.self_pairs[:, 0], dtype=jnp.int32) if has_self else jnp.zeros(0, jnp.int32)
    )
    cj = (
        jnp.asarray(hand.self_pairs[:, 1], dtype=jnp.int32) if has_self else jnp.zeros(0, jnp.int32)
    )
    n_fp = hand.n_finger_pairs
    per_fp = hand.pairs_per_finger_pair

    w_prior_np = np.concatenate(
        [
            np.full(3, float(st.w_t) * _MM),
            np.full(3, float(st.w_r)),
            np.full(n_act, float(st.w_j)),
        ]
    )
    w_prior = jnp.asarray(w_prior_np, dtype=jnp.float64)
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

    sdf_vals = jnp.asarray(object_sdf.values, dtype=jnp.float64)
    sdf_shape = jnp.asarray(object_sdf.valid_shape, dtype=jnp.float64)
    sdf_origin = jnp.asarray(object_sdf.origin, dtype=jnp.float64)
    sdf_dx = float(object_sdf.dx)

    def polish_one(q0, rot_o, po, p_act, p_tgt):
        def sd_mm_single(xw):
            pl = rot_o.T @ (xw - po)
            return _sample_sdf_trilinear(sdf_vals, sdf_shape, sdf_origin, sdf_dx, pl) * _MM

        sd_vg = jax.vmap(jax.value_and_grad(sd_mm_single))

        x0 = jnp.concatenate([q0[:3], aa_to_quat(q0[3:6]), q0[6:]])
        P0 = coupled.link_poses(x0)

        # Evaluate all surface samples at incoming pose and pick deepest k per link.
        X0 = jnp.concatenate(
            [surf[a:b] @ P0[li, :3, :3].T + P0[li, :3, 3] for li, a, b in blocks], axis=0
        )
        sd0, _ = sd_vg(X0)
        d0 = -sd0
        depth_before = jnp.maximum(jnp.max(d0), 0.0)
        sel_pts = jnp.concatenate(
            [a + jax.lax.top_k(d0[a:b], min(int(st.surface_k), b - a))[1] for _, a, b in blocks],
            axis=0,
        )
        sel_links = surf_link[sel_pts]

        # Select nearest valid pad sample per pad to target point (when contact pads provided).
        T_pad0 = P0[pad_lidx]
        pad_w0 = jnp.einsum("fij,fsj->fsi", T_pad0[:, :3, :3], pad_pts_loc) + T_pad0[:, None, :3, 3]
        d_pad = jnp.sum((pad_w0 - p_tgt[:, None, :]) ** 2, axis=-1)
        d_pad = jnp.where(pad_valid, d_pad, 1e6)
        best_s = jnp.argmin(d_pad, axis=-1)
        s_loc = pad_pts_loc[jnp.arange(n_pads), best_s]
        s_w0 = pad_w0[jnp.arange(n_pads), best_s]
        near_pad = jnp.sum((s_w0 - p_tgt) ** 2, axis=-1) <= (float(st.reach_mm) / _MM) ** 2
        wg = float(st.w_gap) * p_act * near_pad.astype(jnp.float64)
        tgt_sd, _ = sd_vg(p_tgt)
        tgt_sd = jnp.maximum(tgt_sd, -float(st.tol_mm))

        # Incoming cross-finger gap reference.
        if has_self and n_fp > 0:
            Tc0 = P0[cap_lidx]
            cp0_0 = jnp.einsum("cij,cj->ci", Tc0[:, :3, :3], cap_p0) + Tc0[:, :3, 3]
            cp1_0 = jnp.einsum("cij,cj->ci", Tc0[:, :3, :3], cap_p1) + Tc0[:, :3, 3]
            sa0, tb0 = seg_params(cp0_0[ci], cp1_0[ci], cp0_0[cj], cp1_0[cj])
            pa0 = cp0_0[ci] + sa0[:, None] * (cp1_0[ci] - cp0_0[ci])
            pb0 = cp0_0[cj] + tb0[:, None] * (cp1_0[cj] - cp0_0[cj])
            dist0 = jnp.sqrt(jnp.sum((pa0 - pb0) ** 2, axis=-1) + 1e-24)
            gap0 = (dist0 - cap_r[ci] - cap_r[cj]) * _MM
            gap_ref = jnp.minimum(
                jnp.min(gap0.reshape(n_fp, per_fp), axis=-1), float(st.self_margin_mm)
            )
        else:
            gap_ref = jnp.zeros(0, dtype=jnp.float64)

        def step(carry, _):
            x, delta, _ = carry
            P, Jv, Jw, orig = coupled.link_poses_and_jacobians(x)

            def jpt(l_idx, pts_w):
                return Jv[l_idx] - jnp.einsum("nij,njk->nik", skew(pts_w - orig[l_idx]), Jw[l_idx])

            # 1. Surface penetration rows.
            Tp = P[sel_links]
            Xp = jnp.einsum("nij,nj->ni", Tp[:, :3, :3], surf[sel_pts]) + Tp[:, :3, 3]
            v_pen, g_pen = sd_vg(Xp)
            excess = (-v_pen - float(st.tol_mm)) / _SOFT_MM
            r_pen = float(st.w_pen) * _SOFT_MM * jax.nn.softplus(excess)
            J_pen = (-float(st.w_pen) * jax.nn.sigmoid(excess))[:, None] * jnp.einsum(
                "ni,nik->nk", g_pen, jpt(sel_links, Xp)
            )

            # 2. Contact pad gap rows.
            Tpad = P[pad_lidx]
            s_w = jnp.einsum("fij,fj->fi", Tpad[:, :3, :3], s_loc) + Tpad[:, :3, 3]
            v_gap, g_gap = sd_vg(s_w)
            r_gap = wg * (v_gap - tgt_sd)
            J_gap = wg[:, None] * jnp.einsum("fi,fik->fk", g_gap, jpt(pad_lidx, s_w))

            r_list = [r_pen, r_gap, w_prior * delta]
            J_list = [J_pen, J_gap, jnp.diag(w_prior)]

            # 3. Cross-finger clearance rows.
            if has_self and n_fp > 0:
                Tc = P[cap_lidx]
                cp0 = jnp.einsum("cij,cj->ci", Tc[:, :3, :3], cap_p0) + Tc[:, :3, 3]
                cp1 = jnp.einsum("cij,cj->ci", Tc[:, :3, :3], cap_p1) + Tc[:, :3, 3]
                sa, tb = seg_params(cp0[ci], cp1[ci], cp0[cj], cp1[cj])
                pa = cp0[ci] + sa[:, None] * (cp1[ci] - cp0[ci])
                pb = cp0[cj] + tb[:, None] * (cp1[cj] - cp0[cj])
                dist = jnp.sqrt(jnp.sum((pa - pb) ** 2, axis=-1) + 1e-24)
                gap = (dist - cap_r[ci] - cap_r[cj]) * _MM
                k_min = jnp.argmin(gap.reshape(n_fp, per_fp), axis=-1) + per_fp * jnp.arange(n_fp)
                nrm = (pa[k_min] - pb[k_min]) / jnp.maximum(dist[k_min, None], 1e-12)
                short = (gap_ref - gap[k_min]) / _SOFT_MM
                r_self = float(st.w_self) * _SOFT_MM * jax.nn.softplus(short)
                J_self = (-float(st.w_self) * _MM * jax.nn.sigmoid(short))[:, None] * jnp.einsum(
                    "pi,pik->pk",
                    nrm,
                    jpt(cap_lidx[ci[k_min]], pa[k_min]) - jpt(cap_lidx[cj[k_min]], pb[k_min]),
                )
                r_list.append(r_self)
                J_list.append(J_self)

            r_all = jnp.concatenate(r_list, axis=0)
            J_all = jnp.concatenate(J_list, axis=0)
            H = J_all.T @ J_all + 1e-6 * jnp.eye(nv, dtype=jnp.float64)
            g = J_all.T @ r_all

            room_lo = jnp.concatenate([jnp.full(6, -jnp.inf), q_lo - x[7:]])
            room_hi = jnp.concatenate([jnp.full(6, jnp.inf), q_hi - x[7:]])
            lb = jnp.minimum(jnp.maximum(-tot_cap - delta, room_lo), 0.0)
            ub = jnp.maximum(jnp.minimum(tot_cap - delta, room_hi), 0.0)
            v = jnp.linalg.solve(H, -g)
            held = jnp.zeros(nv, dtype=jnp.bool_)
            for _ in range(_BOUND_ROUNDS):
                held = held | (v < lb) | (v > ub)
                vb = jnp.where(held, jnp.clip(v, lb, ub), 0.0)
                Hf = jnp.where(held[:, None] | held[None, :], 0.0, H) + jnp.diag(
                    jnp.where(held, 1.0, 0.0)
                )
                v = jnp.linalg.solve(Hf, jnp.where(held, vb, -(g + H @ vb)))
            v = jnp.clip(v, lb, ub)
            v = v / jnp.maximum(jnp.max(jnp.abs(v) / step_cap), 1.0)

            if not st.monotone:
                xn = coupled.integrate(x, v, 1.0)
                xn = xn.at[7:].set(jnp.clip(xn[7:], q_lo, q_hi))
                return (xn, delta + v, H), None

            worst = jnp.maximum(jnp.max(-v_pen - float(st.tol_mm)), 0.0) + _MONOTONE_SLACK_MM
            x_new, dv, done = x, jnp.zeros(nv, dtype=jnp.float64), jnp.zeros((), dtype=jnp.bool_)
            for alpha in (1.0, 0.5, 0.25):
                xa = coupled.integrate(x, alpha * v, 1.0)
                xa = xa.at[7:].set(jnp.clip(xa[7:], q_lo, q_hi))
                Ta = coupled.link_poses(xa)[sel_links]
                Xa = jnp.einsum("nij,nj->ni", Ta[:, :3, :3], surf[sel_pts]) + Ta[:, :3, 3]
                va, _ = sd_vg(Xa)
                ok = jnp.max(-va - float(st.tol_mm)) <= worst
                take = ok & (~done)
                x_new = jnp.where(take, xa, x_new)
                dv = jnp.where(take, alpha * v, dv)
                done = done | ok
            return (x_new, delta + dv, H), None

        (x_fin, delta_fin, H_last), _ = jax.lax.scan(
            step,
            (x0, jnp.zeros(nv, dtype=jnp.float64), jnp.eye(nv, dtype=jnp.float64)),
            None,
            length=int(st.iters),
        )
        P_fin = coupled.link_poses(x_fin)
        X_fin = jnp.concatenate(
            [surf[a:b] @ P_fin[li, :3, :3].T + P_fin[li, :3, 3] for li, a, b in blocks], axis=0
        )
        sd_fin, _ = sd_vg(X_fin)
        depth_after = jnp.maximum(jnp.max(-sd_fin), 0.0)
        q_out = jnp.concatenate([x_fin[:3], quat_to_aa(x_fin[3:7]), x_fin[7:]])
        return q_out, depth_before, depth_after, delta_fin, H_last

    batch_polish = jax.jit(jax.vmap(polish_one))

    def eval_depth_one(q_in, rot_o, po):
        x = jnp.concatenate([q_in[:3], aa_to_quat(q_in[3:6]), q_in[6:]])
        P = coupled.link_poses(x)
        X = jnp.concatenate(
            [surf[a:b] @ P[li, :3, :3].T + P[li, :3, 3] for li, a, b in blocks], axis=0
        )
        Pl = (X - po[None, :]) @ rot_o
        sd = _sample_sdf_trilinear(sdf_vals, sdf_shape, sdf_origin, sdf_dx, Pl) * _MM
        return jnp.maximum(jnp.max(-sd), 0.0)

    eval_depth_batch = jax.jit(jax.vmap(eval_depth_one))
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
    Ro_j = jnp.asarray(poses_o[:, :3, :3], dtype=jnp.float64)
    po_j = jnp.asarray(poses_o[:, :3, 3], dtype=jnp.float64)
    p_act_j = jnp.asarray(p_act_np, dtype=jnp.float64)
    p_tgt_j = jnp.asarray(p_tgt_np, dtype=jnp.float64)

    depth_before_first: NDArray[np.float64] | None = None
    depth_after_last = np.zeros(T, dtype=np.float64)

    for _ in range(max(int(st.passes), 1)):
        q_in = q_cur.copy()
        q_p, db, da, deltas, hess = batch_polish(
            jnp.asarray(q_in, dtype=jnp.float64), Ro_j, po_j, p_act_j, p_tgt_j
        )
        q_p_np = np.array(q_p, dtype=np.float64, copy=True)
        db_np = np.asarray(db, dtype=np.float64)
        da_np = np.asarray(da, dtype=np.float64)
        if depth_before_first is None:
            depth_before_first = db_np

        if st.smooth_mode == "info" and T >= 3:
            sm_d = info_smooth_deltas(
                np.asarray(deltas, dtype=np.float64),
                np.asarray(hess, dtype=np.float64),
                w_prior_np,
                float(st.info_lambda),
            )
            xs_sm = np.asarray(
                integrate_batch(jnp.asarray(q_in, dtype=jnp.float64), jnp.asarray(sm_d)),
                dtype=np.float64,
            )
            rv_sm = unwrap_rotvec(Rotation.from_quat(xs_sm[:, [4, 5, 6, 3]]).as_rotvec())
            q_cur = np.concatenate([xs_sm[:, :3], rv_sm, xs_sm[:, 7:]], axis=1)
        elif st.smooth_mode == "sg" and T >= 5:
            q_p_np[:, 3:6] = unwrap_rotvec(q_p_np[:, 3:6])
            diff_q = q_p_np - q_in
            win = min(int(st.sg_window), T if T % 2 == 1 else T - 1)
            if win >= 3:
                diff_q = savgol_filter(
                    diff_q, window_length=win, polyorder=2, axis=0, mode="interp"
                )
            q_cur = q_in + diff_q
        else:
            q_p_np[:, 3:6] = unwrap_rotvec(q_p_np[:, 3:6])
            q_cur = q_p_np

        q_cur[:, 6:] = np.clip(q_cur[:, 6:], hand.spec.joint_lower, hand.spec.joint_upper)
        depth_after_last = da_np

    assert depth_before_first is not None
    # Re-evaluate true depth after final smoothing pass via a single FK + SDF pass.
    depth_final_np = np.asarray(
        eval_depth_batch(jnp.asarray(q_cur, dtype=np.float64), Ro_j, po_j),
        dtype=np.float64,
    )

    return SurfacePolishResult(
        q=q_cur,
        depth_before_mm=depth_before_first,
        depth_after_mm=depth_final_np,
        diagnostics={
            "max_depth_before_mm": float(depth_before_first.max()) if T else 0.0,
            "max_depth_after_mm": float(depth_final_np.max()) if T else 0.0,
            "max_depth_pre_smooth_mm": float(depth_after_last.max()) if T else 0.0,
            "smooth_mode": st.smooth_mode,
        },
    )


__all__ = [
    "SurfacePolishResult",
    "SurfacePolishSettings",
    "info_smooth_deltas",
    "polish_hand_trajectory",
]
