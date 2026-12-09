# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
# Adapted in part from Extreme Motion Retargeting (EMR, Apache-2.0).
"""Strict-causal real-time streaming dexterous hand retargeter.

Reuses Phase 4's :func:`discover_robot_hands`, :class:`DexterousHandModel`, and
:class:`CoupledFrax` Horner polynomial ``<mimic>`` coupling to provide sub-millisecond
single-frame hand retargeting in the robot palm frame.

* Zero heavy top-level imports (``jax`` / ``frax`` imported lazily inside compilation).
* AOT-compiled once per available hand side -> **zero recompilations** across variable ``dt``.
* Gracefully degrades to a zero-overhead no-op on robots without dexterous hands.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from hhtools.retarget.dexterous.human_hand import N_HAND_KEYPOINTS, Side
from hhtools.retarget.teleop.filters import OneEuroConfig, OneEuroFilter

_log = logging.getLogger(__name__)

HandTeleopMode = Literal["auto", "on", "off"]

__all__ = [
    "HandStepOutput",
    "HandTeleopConfig",
    "HandTeleopMode",
    "StreamingHandRetargeter",
    "align_human_keypoints_to_robot_palm",
    "palm_frame_from_keypoints",
]

# Fingertip indices in canonical 21-keypoint layout: wrist=0, thumb=1..4, index=5..8, ...
_TIP_INDICES: tuple[int, ...] = (4, 8, 12, 16, 20)
_PINCH_PAIRS: tuple[tuple[int, int], ...] = ((4, 8), (4, 12), (4, 16), (4, 20))


def _default_kp_weights() -> NDArray[np.float64]:
    w = np.full((N_HAND_KEYPOINTS,), 0.6, dtype=np.float64)
    w[0] = 0.2  # wrist (anchored at palm frame)
    for mcp in (1, 5, 9, 13, 17):
        w[mcp] = 0.5
    for pip in (2, 6, 10, 14, 18):
        w[pip] = 0.9
    for dip in (3, 7, 11, 15, 19):
        w[dip] = 1.2
    for tip in _TIP_INDICES:
        w[tip] = 2.5
    return w


def palm_frame_from_keypoints(
    kp: ArrayLike,
) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
    """Compute canonical orthonormal palm basis ``(origin [3], R [3,3], span_m)`` from 21 kps.

    * Origin: ``kp[0]`` (wrist)
    * ``x_axis``: unit vector from wrist ``kp[0]`` toward middle MCP ``kp[9]`` (forward along fingers)
    * ``y_axis``: orthogonalized lateral vector from pinky MCP ``kp[17]`` toward index MCP ``kp[5]``
    * ``z_axis``: ``x_axis x y_axis`` (right-handed palm normal)
    * ``span_m``: characteristic palm length ``||kp[9] - kp[0]||`` (fallback ``0.08 m``)
    """
    pts = np.asarray(kp, dtype=np.float64).reshape(N_HAND_KEYPOINTS, 3)
    origin = pts[0].copy()
    fwd = pts[9] - origin
    fwd_n = float(np.linalg.norm(fwd))
    if not math.isfinite(fwd_n) or fwd_n < 1e-6:
        fwd = np.mean(pts[[5, 9, 13, 17]], axis=0) - origin
        fwd_n = float(np.linalg.norm(fwd))
    if not math.isfinite(fwd_n) or fwd_n < 1e-6:
        return origin, np.eye(3, dtype=np.float64), 0.08
    x_ax = fwd / fwd_n

    lat = pts[5] - pts[17]
    lat = lat - float(np.dot(lat, x_ax)) * x_ax
    lat_n = float(np.linalg.norm(lat))
    if not math.isfinite(lat_n) or lat_n < 1e-6:
        # Pick any deterministic perpendicular axis.
        ref = np.array([0.0, 1.0, 0.0]) if abs(x_ax[1]) < 0.9 else np.array([0.0, 0.0, 1.0])
        lat = np.cross(ref, x_ax)
        lat_n = max(float(np.linalg.norm(lat)), 1e-12)
    y_ax = lat / lat_n
    z_ax = np.cross(x_ax, y_ax)
    z_n = float(np.linalg.norm(z_ax))
    if z_n < 1e-8:
        return origin, np.eye(3, dtype=np.float64), fwd_n
    z_ax /= z_n
    y_ax = np.cross(z_ax, x_ax)
    R = np.column_stack([x_ax, y_ax, z_ax])
    return origin, R, float(fwd_n)


def align_human_keypoints_to_robot_palm(
    human_kp: ArrayLike,
    robot_rest_kp: ArrayLike,
    *,
    scale_override: float | None = None,
) -> tuple[NDArray[np.float64], float]:
    """Map world- or hand-frame human 21 keypoints into the robot hand's palm frame.

    Strictly single-frame and causal: aligns the human palm basis ``(o_h, R_h)`` onto
    the robot rest palm basis ``(o_r, R_r)`` and scales by ``span_r / span_h`` (or
    ``scale_override`` once established on frame 0).
    """
    h_pts = np.asarray(human_kp, dtype=np.float64).reshape(N_HAND_KEYPOINTS, 3)
    r_pts = np.asarray(robot_rest_kp, dtype=np.float64).reshape(N_HAND_KEYPOINTS, 3)
    o_h, R_h, span_h = palm_frame_from_keypoints(h_pts)
    o_r, R_r, span_r = palm_frame_from_keypoints(r_pts)

    if scale_override is not None and math.isfinite(float(scale_override)) and scale_override > 0.0:
        scale = float(scale_override)
    else:
        raw_s = span_r / max(span_h, 0.02)
        scale = float(min(max(raw_s, 0.45), 2.25))

    local_h = (h_pts - o_h[None, :]) @ R_h  # in canonical human palm frame
    in_robot_palm = (local_h * scale) @ R_r.T + o_r[None, :]
    return in_robot_palm.astype(np.float64), scale


@dataclass(frozen=True)
class HandTeleopConfig:
    """Configuration for real-time causal streaming dexterous hand retargeting."""

    mode: HandTeleopMode = "auto"
    nominal_fps: float = 60.0
    gn_iters: int = 3
    damping: float = 1e-4
    rest_reg: float = 1e-4
    velocity_smooth: float = 2e-4
    pinch_weight: float = 2.0
    max_joint_velocity: float = 12.0
    max_joint_accel: float = 120.0
    kp_filter_min_cutoff: float = 4.0
    kp_filter_beta: float = 0.2
    #: Opt-in weight for per-capsule-pair cross-finger self-collision hinge barrier (0 disables).
    self_collision_weight: float = 0.0
    #: Desired minimum clearance (m) between non-adjacent cross-finger capsules.
    self_margin_m: float = 0.002
    dt_min: float = 1.0 / 240.0
    dt_max: float = 1.0 / 10.0

    def __post_init__(self) -> None:
        if self.mode not in ("auto", "on", "off"):
            raise ValueError(f"unsupported hand teleop mode {self.mode!r}")
        if int(self.gn_iters) < 1:
            raise ValueError(f"gn_iters must be >= 1, got {self.gn_iters!r}")
        for name, val in (
            ("nominal_fps", self.nominal_fps),
            ("damping", self.damping),
            ("max_joint_velocity", self.max_joint_velocity),
            ("max_joint_accel", self.max_joint_accel),
            ("dt_min", self.dt_min),
            ("dt_max", self.dt_max),
        ):
            fv = float(val)
            if not math.isfinite(fv) or fv <= 0.0:
                raise ValueError(f"{name} must be positive and finite, got {val!r}")
        for name, val in (
            ("self_collision_weight", self.self_collision_weight),
            ("self_margin_m", self.self_margin_m),
        ):
            fv = float(val)
            if not math.isfinite(fv) or fv < 0.0:
                raise ValueError(f"{name} must be finite and >= 0, got {val!r}")


@dataclass(frozen=True)
class HandStepOutput:
    """Single-frame causal output for one dexterous hand."""

    side: Side
    q_actuated: NDArray[np.float64]
    q_moving: NDArray[np.float64]
    actuated_joint_names: tuple[str, ...]
    moving_joint_names: tuple[str, ...]
    solve_ms: float
    nonfinite_fallback: bool = False


@dataclass
class _CompiledHandSide:
    side: Side
    dhm: Any
    rest_kp: NDArray[np.float64]
    moving_joint_names: tuple[str, ...]
    actuated_joint_names: tuple[str, ...]
    compiled_step: Any
    compile_ms: float
    kp_filter: OneEuroFilter
    state: Any | None = None
    scale_est: float | None = None
    last_output: HandStepOutput | None = None


def _compile_hand_side(
    dhm: Any,
    cfg: HandTeleopConfig,
) -> _CompiledHandSide:
    """Build and AOT-compile a sub-millisecond Gauss-Newton step for one hand."""
    from hhtools.retarget.frax_backend._jax_env import import_frax

    import_frax()

    import jax
    import jax.numpy as jnp

    spec = dhm.spec
    coupled = dhm.coupled
    n_act = int(spec.n_actuated)
    kp_lidx = jnp.asarray(dhm.kp_link_index, dtype=jnp.int32)
    kp_off = jnp.asarray(dhm.kp_offsets_local, dtype=jnp.float64)
    kp_w = jnp.asarray(_default_kp_weights(), dtype=jnp.float64)
    pinch_a = jnp.asarray([p[0] for p in _PINCH_PAIRS], dtype=jnp.int32)
    pinch_b = jnp.asarray([p[1] for p in _PINCH_PAIRS], dtype=jnp.int32)
    pinch_w = float(cfg.pinch_weight)

    q_lo = jnp.asarray(spec.joint_lower, dtype=jnp.float64)
    q_hi = jnp.asarray(spec.joint_upper, dtype=jnp.float64)
    q_rest = jnp.clip(jnp.zeros((n_act,), dtype=jnp.float64), q_lo, q_hi)
    palm_id = jnp.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=jnp.float64)
    eye_act = jnp.eye(n_act, dtype=jnp.float64)

    n_iters = int(cfg.gn_iters)
    lam = float(cfg.damping)
    w_reg = float(cfg.rest_reg)
    w_vel = float(cfg.velocity_smooth)
    v_max = float(cfg.max_joint_velocity)
    a_max = float(cfg.max_joint_accel)
    w_sc = float(cfg.self_collision_weight)
    sc_margin_base = float(cfg.self_margin_m)

    # Precompute all cross-finger capsule pairs (one smooth row per capsule pair, avoiding
    # finger-pair argmin switching jitter as fingers curl — EMR v0.1.9.2).
    geom = getattr(dhm, "geometry", None)
    link_to_idx = {str(lk): idx for idx, lk in enumerate(spec.all_links)}
    has_cap_sc = False
    cap_lidx = jnp.zeros((0,), dtype=jnp.int32)
    cap_p0 = jnp.zeros((0, 3), dtype=jnp.float64)
    cap_p1 = jnp.zeros((0, 3), dtype=jnp.float64)
    cap_r = jnp.zeros((0,), dtype=jnp.float64)
    pair_a = jnp.zeros((0,), dtype=jnp.int32)
    pair_b = jnp.zeros((0,), dtype=jnp.int32)
    pair_margin = jnp.zeros((0,), dtype=jnp.float64)

    def _seg_closest(a0, a1, b0, b1):
        d1 = a1 - a0
        d2 = b1 - b0
        r = a0 - b0
        a = jnp.sum(d1 * d1, axis=-1)
        e = jnp.sum(d2 * d2, axis=-1)
        f = jnp.sum(d2 * r, axis=-1)
        c_dot = jnp.sum(d1 * r, axis=-1)
        b_dot = jnp.sum(d1 * d2, axis=-1)
        denom = a * e - b_dot * b_dot
        safe_d = jnp.where(denom > 1e-12, denom, 1.0)
        s = jnp.where(denom > 1e-12, jnp.clip((b_dot * f - c_dot * e) / safe_d, 0.0, 1.0), 0.0)
        safe_a = jnp.where(a > 1e-12, a, 1.0)
        s = jnp.where(
            a > 1e-12,
            jnp.where(e > 1e-12, s, jnp.clip(-c_dot / safe_a, 0.0, 1.0)),
            0.0,
        )
        safe_e = jnp.where(e > 1e-12, e, 1.0)
        t = jnp.where(e > 1e-12, (b_dot * s + f) / safe_e, 0.0)
        tc = jnp.clip(t, 0.0, 1.0)
        s = jnp.where((t != tc) & (a > 1e-12), jnp.clip((tc * b_dot - c_dot) / safe_a, 0.0, 1.0), s)
        return a0 + s[:, None] * d1, b0 + tc[:, None] * d2

    if w_sc > 0.0 and geom is not None and len(getattr(geom, "capsule_links", ())) >= 2:
        c_links = list(geom.capsule_links)
        c_fingers = np.asarray(geom.capsule_finger, dtype=np.int64)
        valid_c = [i for i, lk in enumerate(c_links) if str(lk) in link_to_idx]
        if len(valid_c) >= 2:
            c_lidx_np = np.array([link_to_idx[str(c_links[i])] for i in valid_c], dtype=np.int32)
            c_p0_np = np.asarray(geom.capsule_p0, dtype=np.float64)[valid_c]
            c_p1_np = np.asarray(geom.capsule_p1, dtype=np.float64)[valid_c]
            c_r_np = np.asarray(geom.capsule_radius, dtype=np.float64)[valid_c]
            c_f_np = c_fingers[valid_c]
            pairs_list = [
                (i, j)
                for i in range(len(valid_c))
                for j in range(i + 1, len(valid_c))
                if c_f_np[i] != c_f_np[j] and c_lidx_np[i] != c_lidx_np[j]
            ]
            if pairs_list:
                cap_lidx = jnp.asarray(c_lidx_np, dtype=jnp.int32)
                cap_p0 = jnp.asarray(c_p0_np, dtype=jnp.float64)
                cap_p1 = jnp.asarray(c_p1_np, dtype=jnp.float64)
                cap_r = jnp.asarray(c_r_np, dtype=jnp.float64)
                pair_a = jnp.asarray([p[0] for p in pairs_list], dtype=jnp.int32)
                pair_b = jnp.asarray([p[1] for p in pairs_list], dtype=jnp.int32)
                # Respect zero-pose clearance so rest-touching capsules do not push apart at rest.
                P0, _, _, _ = coupled.link_poses_and_jacobians(
                    jnp.concatenate([palm_id, q_rest], axis=0)
                )
                Tc0 = P0[cap_lidx]
                w0_0 = jnp.einsum("cij,cj->ci", Tc0[:, :3, :3], cap_p0) + Tc0[:, :3, 3]
                w1_0 = jnp.einsum("cij,cj->ci", Tc0[:, :3, :3], cap_p1) + Tc0[:, :3, 3]
                pa0, pb0 = _seg_closest(w0_0[pair_a], w1_0[pair_a], w0_0[pair_b], w1_0[pair_b])
                d0 = jnp.sqrt(jnp.sum((pa0 - pb0) ** 2, axis=-1) + 1e-24)
                gap0 = d0 - cap_r[pair_a] - cap_r[pair_b]
                pair_margin = jnp.minimum(sc_margin_base, gap0)
                has_cap_sc = True

    def _kp_pos_and_jac(q_act):
        x = jnp.concatenate([palm_id, q_act], axis=0)
        P, Jv, Jw, orig = coupled.link_poses_and_jacobians(x)
        Pk = P[kp_lidx]  # (21, 4, 4)
        Jvk = Jv[kp_lidx, :, 6:]  # (21, 3, n_act)
        Jwk = Jw[kp_lidx, :, 6:]  # (21, 3, n_act)
        ok = orig[kp_lidx]  # (21, 3)

        pts = jnp.einsum("kij,kj->ki", Pk[:, :3, :3], kp_off) + Pk[:, :3, 3]
        r = pts - ok  # (21, 3)
        # J_pt = Jv - skew(r) @ Jw = Jv + cross(Jw, r) = Jv - cross(r, Jw)
        # r[:, :, None] x Jwk along axis 1:
        rx_jw = jnp.cross(r[:, :, None], Jwk, axisa=1, axisb=1, axisc=1)
        J_pts = Jvk - rx_jw  # (21, 3, n_act)
        return pts, J_pts, P, Jv, Jw, orig

    def _step_fn(state, kp_tgt, dt):
        q_prev, v_prev = state
        tgt_ok = jnp.all(jnp.isfinite(kp_tgt)) & jnp.isfinite(dt) & (dt > 0.0)
        kp_safe = jnp.where(tgt_ok, kp_tgt, jnp.zeros_like(kp_tgt))

        q_cur = q_prev
        for _ in range(n_iters):
            pts, J_pts, P, Jv, Jw, orig = _kp_pos_and_jac(q_cur)
            # Keypoint residual (21, 3) -> (63,)
            res_kp = ((kp_safe - pts) * kp_w[:, None]).reshape(-1)
            J_kp = (J_pts * kp_w[:, None, None]).reshape(-1, n_act)

            # Relative thumb-to-fingertip pinch vectors preserve pinch closure accurately.
            res_p = (
                ((kp_safe[pinch_a] - kp_safe[pinch_b]) - (pts[pinch_a] - pts[pinch_b])) * pinch_w
            ).reshape(-1)
            J_p = ((J_pts[pinch_a] - J_pts[pinch_b]) * pinch_w).reshape(-1, n_act)

            H = (J_kp.T @ J_kp) + (J_p.T @ J_p)
            g = (J_kp.T @ res_kp) + (J_p.T @ res_p)

            # Per-capsule-pair cross-finger self-collision hinge (no discrete finger-pair hopping).
            if has_cap_sc:
                Tc = P[cap_lidx]
                w0 = jnp.einsum("cij,cj->ci", Tc[:, :3, :3], cap_p0) + Tc[:, :3, 3]
                w1 = jnp.einsum("cij,cj->ci", Tc[:, :3, :3], cap_p1) + Tc[:, :3, 3]
                pa, pb = _seg_closest(w0[pair_a], w1[pair_a], w0[pair_b], w1[pair_b])
                diff = pa - pb
                dist = jnp.sqrt(jnp.sum(diff * diff, axis=-1) + 1e-24)
                nrm = diff / jnp.maximum(dist[:, None], 1e-12)
                gap = dist - cap_r[pair_a] - cap_r[pair_b]
                viol = jnp.maximum(pair_margin - gap, 0.0)
                active = viol > 0.0
                la = cap_lidx[pair_a]
                lb = cap_lidx[pair_b]
                ra = pa - orig[la]
                rb = pb - orig[lb]
                Jpa = Jv[la, :, 6:] - jnp.cross(ra[:, :, None], Jw[la, :, 6:], axisa=1, axisb=1, axisc=1)
                Jpb = Jv[lb, :, 6:] - jnp.cross(rb[:, :, None], Jw[lb, :, 6:], axisa=1, axisb=1, axisc=1)
                J_sc = jnp.where(
                    active[:, None],
                    w_sc * jnp.einsum("mi,mij->mj", nrm, Jpa - Jpb),
                    0.0,
                )
                res_sc = jnp.where(active, w_sc * viol, 0.0)
                H = H + (J_sc.T @ J_sc)
                g = g + (J_sc.T @ res_sc)

            # Rest regularization + viscous damping toward q_prev (fps-scaled, zero momentum overshoot).
            w_v_eff = w_vel / jnp.maximum(60.0 * dt, 0.25)
            H = H + (lam + w_reg + w_v_eff) * eye_act
            g = g - w_reg * (q_cur - q_rest) - w_v_eff * (q_cur - q_prev)

            dq = jnp.linalg.solve(H, g)
            q_cand = jnp.clip(q_cur + dq, q_lo, q_hi)
            q_cur = jnp.where(jnp.all(jnp.isfinite(q_cand)), q_cand, q_cur)

        # Enforce strict priority-ordered position, velocity, and discrete acceleration limits.
        v_raw = (q_cur - q_prev) / dt
        v_pos_hi = jnp.clip((q_hi - q_prev) / dt, -v_max, v_max)
        v_pos_lo = jnp.clip((q_lo - q_prev) / dt, -v_max, v_max)
        v_ub = jnp.minimum(v_pos_hi, jnp.maximum(v_prev + a_max * dt, v_pos_lo))
        v_lb = jnp.maximum(v_pos_lo, jnp.minimum(v_prev - a_max * dt, v_ub))
        v_clamped = jnp.clip(v_raw, v_lb, v_ub)
        q_next = jnp.clip(q_prev + v_clamped * dt, q_lo, q_hi)

        step_ok = tgt_ok & jnp.all(jnp.isfinite(q_next)) & jnp.all(jnp.isfinite(v_clamped))
        q_out = jnp.where(step_ok, q_next, q_prev)
        v_out = jnp.where(step_ok, v_clamped, jnp.zeros_like(v_prev))

        x_out = jnp.concatenate([palm_id, q_out], axis=0)
        q_mov = coupled.expand(x_out)[7:]
        return (q_out, v_out), q_mov, ~step_ok

    q0 = jnp.asarray(q_rest, dtype=jnp.float64)
    v0 = jnp.zeros((n_act,), dtype=jnp.float64)
    kp0 = jnp.asarray(dhm.rest_keypoints(), dtype=jnp.float64)
    dt0 = jnp.asarray(1.0 / max(cfg.nominal_fps, 30.0), dtype=jnp.float64)

    t0 = time.perf_counter()
    compiled_step = jax.jit(_step_fn).lower((q0, v0), kp0, dt0).compile()
    compile_ms = (time.perf_counter() - t0) * 1000.0

    moving_names = tuple(str(n) for n in coupled.base.joint_names[6:])
    return _CompiledHandSide(
        side=spec.side,
        dhm=dhm,
        rest_kp=np.asarray(dhm.rest_keypoints(), dtype=np.float64),
        moving_joint_names=moving_names,
        actuated_joint_names=tuple(spec.actuated_joints),
        compiled_step=compiled_step,
        compile_ms=compile_ms,
        kp_filter=OneEuroFilter(
            OneEuroConfig(
                min_cutoff=cfg.kp_filter_min_cutoff,
                beta=cfg.kp_filter_beta,
                dt_min=cfg.dt_min,
                dt_max=cfg.dt_max,
            )
        ),
    )


class StreamingHandRetargeter:
    """Causal bilateral streaming dexterous hand retargeter with graceful degradation."""

    def __init__(
        self,
        robot_model: Any,
        config: HandTeleopConfig | None = None,
        *,
        hands_config: Mapping[str, Any] | None = None,
    ) -> None:
        self.robot_model = robot_model
        self.config = config or HandTeleopConfig()
        self._hands_config = hands_config
        self._specs: dict[Side, Any] = {}
        self._sides: dict[Side, _CompiledHandSide] = {}
        self._compile_count: int = 0
        self._discovered: bool = False

        if self.config.mode != "off":
            self._discover()

    def _discover(self) -> None:
        if self._discovered:
            return
        self._discovered = True
        try:
            from hhtools.retarget.dexterous.model import discover_robot_hands

            self._specs = discover_robot_hands(
                self.robot_model,
                hands_config=self._hands_config,
            )
        except Exception as exc:  # noqa: BLE001
            _log.warning(
                "teleop hand discovery failed for %r (%s); disabling hand teleop",
                getattr(getattr(self.robot_model, "preset", None), "name", "?"),
                exc,
            )
            self._specs = {}

    @property
    def available_sides(self) -> tuple[Side, ...]:
        if self.config.mode == "off":
            return ()
        return tuple(sorted(self._specs.keys()))  # type: ignore[return-value]

    @property
    def compile_count(self) -> int:
        return int(self._compile_count)

    @property
    def locked_joint_names(self) -> tuple[str, ...]:
        """All hand moving joint names to keep locked during the whole-body QP."""
        if self.config.mode == "off":
            return ()
        names: list[str] = []
        for side in self.available_sides:
            spec = self._specs[side]
            names.extend(str(j) for j in spec.moving_joints)
        return tuple(dict.fromkeys(names))

    def _ensure_side(self, side: Side) -> _CompiledHandSide | None:
        if self.config.mode == "off" or side not in self._specs:
            return None
        compiled = self._sides.get(side)
        if compiled is None:
            from hhtools.retarget.dexterous.model import DexterousHandModel

            dhm = DexterousHandModel.from_robot_model(self.robot_model, self._specs[side])
            compiled = _compile_hand_side(dhm, self.config)
            self._sides[side] = compiled
            self._compile_count += 1
        return compiled

    def warmup(self, *, warmup_steps: int = 3) -> dict[str, Any]:
        """AOT-compile and warm up all available dexterous hands."""
        if self.config.mode == "off" or not self.available_sides:
            return {"sides": [], "compile_ms": {}, "compile_count": self._compile_count}
        dt_nom = 1.0 / max(float(self.config.nominal_fps), 30.0)
        compile_ms: dict[str, float] = {}
        for side in self.available_sides:
            cs = self._ensure_side(side)
            if cs is None:
                continue
            compile_ms[side] = round(cs.compile_ms, 2)
            self.reset_side(side)
            for _ in range(max(1, int(warmup_steps))):
                self.step({side: cs.rest_kp}, dt_nom, in_palm_frame=True)
            self.reset_side(side)
        return {
            "sides": list(self.available_sides),
            "compile_ms": compile_ms,
            "compile_count": self._compile_count,
        }

    def reset_side(self, side: Side) -> None:
        cs = self._sides.get(side)
        if cs is not None:
            cs.state = None
            cs.scale_est = None
            cs.last_output = None
            cs.kp_filter.reset()

    def reset(self) -> None:
        for side in list(self._sides):
            self.reset_side(side)

    def step(
        self,
        hand_keypoints: Mapping[Side, ArrayLike | None],
        dt: float,
        *,
        in_palm_frame: bool = False,
        hold_missing: bool = True,
    ) -> dict[Side, HandStepOutput]:
        """Execute one strict-causal hand retargeting step for each provided side.

        When ``hold_missing=True`` and a previously active side is omitted on a frame,
        holds its last solved pose smoothly instead of dropping it from splicing (which
        would snap fingers instantaneously to the body solver's locked zero angle).
        """
        if self.config.mode == "off":
            return {}
        if not hand_keypoints and not (
            hold_missing and any(cs.last_output is not None for cs in self._sides.values())
        ):
            return {}

        dt_val = float(dt)
        if not math.isfinite(dt_val) or dt_val <= 0.0:
            dt_eff = 1.0 / max(float(self.config.nominal_fps), 30.0)
        else:
            dt_eff = min(max(dt_val, self.config.dt_min), self.config.dt_max)

        from hhtools.retarget.frax_backend._jax_env import import_frax

        import_frax()
        import jax.numpy as jnp

        outputs: dict[Side, HandStepOutput] = {}
        for side, raw_kp in hand_keypoints.items():
            if raw_kp is None or side not in self._specs:
                continue
            cs = self._ensure_side(side)
            if cs is None:
                continue

            t0 = time.perf_counter()
            n_act = int(cs.dhm.spec.n_actuated)
            if cs.state is None:
                q_lo = np.asarray(cs.dhm.spec.joint_lower, dtype=np.float64)
                q_hi = np.asarray(cs.dhm.spec.joint_upper, dtype=np.float64)
                q0 = np.clip(np.zeros((n_act,), dtype=np.float64), q_lo, q_hi)
                cs.state = (
                    jnp.asarray(q0, dtype=jnp.float64),
                    jnp.zeros((n_act,), dtype=jnp.float64),
                )

            try:
                arr = np.asarray(raw_kp, dtype=np.float64).reshape(N_HAND_KEYPOINTS, 3)
                kp_valid = bool(np.all(np.isfinite(arr)))
            except ValueError:
                arr = cs.rest_kp.copy()
                kp_valid = False

            if not kp_valid:
                # Hold last valid state cleanly on malformed / NaN hand frame.
                q_act_cur = np.asarray(cs.state[0], dtype=np.float64)
                cs.state = (cs.state[0], jnp.zeros_like(cs.state[1]))
                x_cur = jnp.concatenate(
                    [jnp.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]), cs.state[0]]
                )
                q_mov_cur = np.asarray(cs.dhm.coupled.expand(x_cur)[7:], dtype=np.float64)
                out_fb = HandStepOutput(
                    side=side,
                    q_actuated=q_act_cur,
                    q_moving=q_mov_cur,
                    actuated_joint_names=cs.actuated_joint_names,
                    moving_joint_names=cs.moving_joint_names,
                    solve_ms=(time.perf_counter() - t0) * 1000.0,
                    nonfinite_fallback=True,
                )
                cs.last_output = out_fb
                outputs[side] = out_fb
                continue

            if in_palm_frame:
                kp_palm = arr
            else:
                kp_palm, scale_used = align_human_keypoints_to_robot_palm(
                    arr, cs.rest_kp, scale_override=cs.scale_est
                )
                if cs.scale_est is None:
                    cs.scale_est = scale_used

            kp_filt = cs.kp_filter.update(kp_palm, dt_eff)
            cs.state, q_mov_j, fb_j = cs.compiled_step(
                cs.state,
                jnp.asarray(kp_filt, dtype=jnp.float64),
                jnp.asarray(dt_eff, dtype=jnp.float64),
            )
            solve_ms = (time.perf_counter() - t0) * 1000.0
            out_ok = HandStepOutput(
                side=side,
                q_actuated=np.asarray(cs.state[0], dtype=np.float64),
                q_moving=np.asarray(q_mov_j, dtype=np.float64),
                actuated_joint_names=cs.actuated_joint_names,
                moving_joint_names=cs.moving_joint_names,
                solve_ms=solve_ms,
                nonfinite_fallback=bool(fb_j),
            )
            cs.last_output = out_ok
            outputs[side] = out_ok

        # Hold any previously initialized side that was omitted on this frame.
        if hold_missing:
            for side, cs in self._sides.items():
                if side not in outputs and cs.last_output is not None:
                    if cs.state is not None:
                        cs.state = (cs.state[0], jnp.zeros_like(cs.state[1]))
                    prev = cs.last_output
                    outputs[side] = HandStepOutput(
                        side=side,
                        q_actuated=prev.q_actuated.copy(),
                        q_moving=prev.q_moving.copy(),
                        actuated_joint_names=prev.actuated_joint_names,
                        moving_joint_names=prev.moving_joint_names,
                        solve_ms=0.0,
                        nonfinite_fallback=False,
                    )
        return outputs

    @staticmethod
    def splice_into_joint_q(
        joint_q: NDArray[np.float32],
        dof_names: tuple[str, ...] | list[str],
        hand_outputs: Mapping[Side, HandStepOutput],
    ) -> NDArray[np.float32]:
        """Write solved moving hand joint angles into a full robot ``joint_q`` vector."""
        if not hand_outputs:
            return joint_q
        out = np.asarray(joint_q, dtype=np.float32).copy()
        idx_map = {str(n): i for i, n in enumerate(dof_names)}
        for ho in hand_outputs.values():
            for jname, val in zip(ho.moving_joint_names, ho.q_moving, strict=False):
                di = idx_map.get(jname)
                if di is not None and 7 + di < out.shape[0] and math.isfinite(float(val)):
                    out[7 + di] = np.float32(val)
        return out
