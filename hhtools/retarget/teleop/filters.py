# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
# Adapted in part from Extreme Motion Retargeting (EMR, Apache-2.0).
"""Strict-causal One-Euro / SE(3) pose filters, jump gating, and dropout conditioning.

All public quaternions follow canonical ``hhtools`` ``[x, y, z, w]`` order.
Pure NumPy — zero heavy top-level imports.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "ConditionedTrackerState",
    "JumpGateConfig",
    "OneEuroConfig",
    "OneEuroFilter",
    "PoseStreamConditioner",
    "SE3Filter",
    "SE3FilterConfig",
    "normalize_quat_xyzw",
    "quat_geodesic_angle",
    "quat_inv_xyzw",
    "quat_mul_xyzw",
    "quat_rotate_vec_xyzw",
    "quat_slerp_xyzw",
    "quat_to_rotmat_xyzw",
    "rotmat_to_quat_xyzw",
]

_IDENTITY_QUAT_XYZW = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)


def _smoothing_alpha(dt: float, cutoff_hz: float) -> float:
    """Backward-Euler discrete 1st-order low-pass factor ``dt / (dt + tau)`` in ``(0, 1]``."""
    tau = 1.0 / (2.0 * math.pi * cutoff_hz)
    return float(dt / (dt + tau))


def _clamp_dt(dt: float, dt_min: float, dt_max: float) -> float:
    val = float(dt)
    if not math.isfinite(val) or val <= 0.0:
        return dt_min
    return min(max(val, dt_min), dt_max)


def normalize_quat_xyzw(
    quat: ArrayLike,
    *,
    fallback: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], bool]:
    """Return ``(unit_quat_xyzw, is_valid)`` without ever emitting NaN/Inf."""
    fb = _IDENTITY_QUAT_XYZW.copy() if fallback is None else np.asarray(fallback, dtype=np.float64)
    try:
        q = np.asarray(quat, dtype=np.float64).reshape(4)
    except ValueError:
        return fb.copy(), False
    if not np.all(np.isfinite(q)):
        return fb.copy(), False
    norm = float(np.linalg.norm(q))
    if not math.isfinite(norm) or norm < 1e-8:
        return fb.copy(), False
    return (q / norm).astype(np.float64, copy=False), True


def quat_geodesic_angle(q1_xyzw: ArrayLike, q2_xyzw: ArrayLike) -> float:
    """Exact physical geodesic rotation angle in ``[0, pi]`` between two unit ``xyzw`` quats."""
    a, ok_a = normalize_quat_xyzw(q1_xyzw)
    b, ok_b = normalize_quat_xyzw(q2_xyzw)
    if not (ok_a and ok_b):
        return 0.0
    if float(np.dot(a, b)) < 0.0:
        b = -b
    # For unit quats at half-angle theta/2, ||a-b|| = 2*sin(theta/4) and ||a+b|| = 2*cos(theta/4),
    # so 4 * atan2(||a-b||, ||a+b||) == theta in [0, pi].
    diff_norm = float(np.linalg.norm(a - b))
    sum_norm = float(np.linalg.norm(a + b))
    return float(4.0 * math.atan2(diff_norm, max(sum_norm, 1e-12)))


def quat_slerp_xyzw(q1_xyzw: ArrayLike, q2_xyzw: ArrayLike, alpha: float) -> NDArray[np.float64]:
    """Shortest-arc SLERP between two ``xyzw`` unit quaternions for ``alpha in [0, 1]``."""
    a, _ = normalize_quat_xyzw(q1_xyzw)
    b, _ = normalize_quat_xyzw(q2_xyzw)
    t = float(min(max(alpha, 0.0), 1.0))
    dot = float(np.dot(a, b))
    if dot < 0.0:
        b = -b
        dot = -dot
    if dot > 0.9995:
        out = (1.0 - t) * a + t * b
        out_n, _ = normalize_quat_xyzw(out, fallback=a)
        return out_n
    dot = min(max(dot, -1.0), 1.0)
    theta_0 = math.acos(dot)
    sin_theta_0 = math.sin(theta_0)
    if abs(sin_theta_0) < 1e-12:
        out = (1.0 - t) * a + t * b
        out_n, _ = normalize_quat_xyzw(out, fallback=a)
        return out_n
    s0 = math.sin((1.0 - t) * theta_0) / sin_theta_0
    s1 = math.sin(t * theta_0) / sin_theta_0
    out_n, _ = normalize_quat_xyzw(s0 * a + s1 * b, fallback=a)
    return out_n


def quat_mul_xyzw(q1: ArrayLike, q2: ArrayLike) -> NDArray[np.float64]:
    """Hamilton product ``q1 * q2`` in ``xyzw`` convention."""
    x1, y1, z1, w1 = np.asarray(q1, dtype=np.float64).reshape(4)
    x2, y2, z2, w2 = np.asarray(q2, dtype=np.float64).reshape(4)
    return np.array(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        dtype=np.float64,
    )


def quat_inv_xyzw(q: ArrayLike) -> NDArray[np.float64]:
    """Inverse of a unit ``xyzw`` quaternion."""
    u, _ = normalize_quat_xyzw(q)
    return np.array([-u[0], -u[1], -u[2], u[3]], dtype=np.float64)


def quat_rotate_vec_xyzw(q: ArrayLike, v: ArrayLike) -> NDArray[np.float64]:
    """Rotate 3D vector ``v`` by unit ``xyzw`` quaternion ``q``."""
    u, _ = normalize_quat_xyzw(q)
    vec = np.asarray(v, dtype=np.float64).reshape(3)
    qv = u[:3]
    qw = u[3]
    t = 2.0 * np.cross(qv, vec)
    return vec + qw * t + np.cross(qv, t)


def quat_to_rotmat_xyzw(q: ArrayLike) -> NDArray[np.float64]:
    """Convert unit ``xyzw`` quaternion to ``(3, 3)`` rotation matrix."""
    x, y, z, w = normalize_quat_xyzw(q)[0]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=np.float64,
    )


def rotmat_to_quat_xyzw(rotmat: ArrayLike) -> NDArray[np.float64]:
    """Convert ``(3, 3)`` rotation matrix to canonical unit ``xyzw`` quaternion (``w >= 0``)."""
    m = np.asarray(rotmat, dtype=np.float64).reshape(3, 3)
    if not np.all(np.isfinite(m)):
        return _IDENTITY_QUAT_XYZW.copy()
    tr = float(m[0, 0] + m[1, 1] + m[2, 2])
    if tr > 0.0:
        s = math.sqrt(max(tr + 1.0, 1e-12)) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(max(1.0 + m[0, 0] - m[1, 1] - m[2, 2], 1e-12)) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(max(1.0 + m[1, 1] - m[0, 0] - m[2, 2], 1e-12)) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(max(1.0 + m[2, 2] - m[0, 0] - m[1, 1], 1e-12)) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q, _ = normalize_quat_xyzw([x, y, z, w])
    if q[3] < 0.0:
        q = -q
    return q


@dataclass(frozen=True)
class OneEuroConfig:
    """Parameters for a causal One-Euro low-pass filter."""

    min_cutoff: float = 2.0
    beta: float = 0.05
    d_cutoff: float = 1.0
    dt_min: float = 1e-4
    dt_max: float = 0.25

    def __post_init__(self) -> None:
        for name, val in (
            ("min_cutoff", self.min_cutoff),
            ("d_cutoff", self.d_cutoff),
            ("dt_min", self.dt_min),
            ("dt_max", self.dt_max),
        ):
            fv = float(val)
            if not math.isfinite(fv) or fv <= 0.0:
                raise ValueError(f"{name} must be positive and finite, got {val!r}")
        if not math.isfinite(float(self.beta)) or float(self.beta) < 0.0:
            raise ValueError(f"beta must be non-negative and finite, got {self.beta!r}")
        if float(self.dt_min) > float(self.dt_max):
            raise ValueError(f"dt_min ({self.dt_min}) must be <= dt_max ({self.dt_max})")


class OneEuroFilter:
    """Strict-causal vector/array One-Euro filter supporting variable ``dt``."""

    def __init__(self, config: OneEuroConfig | None = None) -> None:
        self.config = config or OneEuroConfig()
        self._x_prev: NDArray[np.float64] | None = None
        self._dx_prev: NDArray[np.float64] | None = None

    @property
    def initialized(self) -> bool:
        return self._x_prev is not None

    @property
    def last_value(self) -> NDArray[np.float64] | None:
        return None if self._x_prev is None else self._x_prev.copy()

    def reset(self, initial_value: ArrayLike | None = None) -> None:
        if initial_value is None:
            self._x_prev = None
            self._dx_prev = None
            return
        arr = np.asarray(initial_value, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            self._x_prev = None
            self._dx_prev = None
            return
        self._x_prev = arr.copy()
        self._dx_prev = np.zeros_like(self._x_prev)

    def update(self, x: ArrayLike, dt: float) -> NDArray[np.float64]:
        """Filter one causal sample ``x`` with step interval ``dt`` (seconds)."""
        arr = np.asarray(x, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            if self._x_prev is not None:
                return self._x_prev.copy()
            return np.zeros_like(arr, dtype=np.float64)

        if self._x_prev is None or self._x_prev.shape != arr.shape:
            self._x_prev = arr.copy()
            self._dx_prev = np.zeros_like(self._x_prev)
            return self._x_prev.copy()

        cfg = self.config
        dt_eff = _clamp_dt(dt, cfg.dt_min, cfg.dt_max)
        dx = (arr - self._x_prev) / dt_eff
        alpha_d = _smoothing_alpha(dt_eff, cfg.d_cutoff)
        dx_hat = alpha_d * dx + (1.0 - alpha_d) * self._dx_prev

        cutoff = cfg.min_cutoff + cfg.beta * np.abs(dx_hat)
        tau = 1.0 / (2.0 * math.pi * cutoff)
        alpha = dt_eff / (dt_eff + tau)
        x_hat = alpha * arr + (1.0 - alpha) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        return x_hat.copy()


@dataclass(frozen=True)
class SE3FilterConfig:
    """Parameters for causal SE(3) position + $SO(3)$ orientation filtering."""

    pos: OneEuroConfig = field(default_factory=lambda: OneEuroConfig(min_cutoff=2.5, beta=0.08))
    rot_min_cutoff: float = 2.5
    rot_beta: float = 0.08
    rot_d_cutoff: float = 1.0
    dt_min: float = 1e-4
    dt_max: float = 0.25

    def __post_init__(self) -> None:
        for name, val in (
            ("rot_min_cutoff", self.rot_min_cutoff),
            ("rot_d_cutoff", self.rot_d_cutoff),
            ("dt_min", self.dt_min),
            ("dt_max", self.dt_max),
        ):
            fv = float(val)
            if not math.isfinite(fv) or fv <= 0.0:
                raise ValueError(f"{name} must be positive and finite, got {val!r}")
        if not math.isfinite(float(self.rot_beta)) or float(self.rot_beta) < 0.0:
            raise ValueError(f"rot_beta must be non-negative and finite, got {self.rot_beta!r}")
        if float(self.dt_min) > float(self.dt_max):
            raise ValueError(f"dt_min ({self.dt_min}) must be <= dt_max ({self.dt_max})")


class SE3Filter:
    """Strict-causal SE(3) filter with One-Euro translation and $SO(3)$ geodesic SLERP."""

    def __init__(self, config: SE3FilterConfig | None = None) -> None:
        self.config = config or SE3FilterConfig()
        self._pos_filter = OneEuroFilter(self.config.pos)
        self._q_prev: NDArray[np.float64] | None = None
        self._omega_hat: float = 0.0

    @property
    def initialized(self) -> bool:
        return self._pos_filter.initialized and self._q_prev is not None

    @property
    def last_pose(self) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
        p = self._pos_filter.last_value
        if p is None or self._q_prev is None:
            return None
        return p, self._q_prev.copy()

    def reset(
        self,
        pos: ArrayLike | None = None,
        quat_xyzw: ArrayLike | None = None,
    ) -> None:
        self._omega_hat = 0.0
        if pos is None or quat_xyzw is None:
            self._pos_filter.reset()
            self._q_prev = None
            return
        p = np.asarray(pos, dtype=np.float64).reshape(3)
        q, q_ok = normalize_quat_xyzw(quat_xyzw)
        if not (np.all(np.isfinite(p)) and q_ok):
            self._pos_filter.reset()
            self._q_prev = None
            return
        self._pos_filter.reset(p)
        self._q_prev = q.copy()

    def update(
        self,
        pos: ArrayLike,
        quat_xyzw: ArrayLike,
        dt: float,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Filter one ``(pos, quat_xyzw)`` pose causally with interval ``dt``."""
        p_arr = np.asarray(pos, dtype=np.float64).reshape(3)
        p_out = self._pos_filter.update(p_arr, dt)

        q_in, q_ok = normalize_quat_xyzw(quat_xyzw, fallback=self._q_prev)
        if self._q_prev is None:
            if not q_ok:
                return p_out, _IDENTITY_QUAT_XYZW.copy()
            self._q_prev = q_in.copy()
            self._omega_hat = 0.0
            return p_out, self._q_prev.copy()
        if not q_ok:
            return p_out, self._q_prev.copy()

        # Align hemisphere to avoid quaternion double-cover sign flips.
        if float(np.dot(self._q_prev, q_in)) < 0.0:
            q_in = -q_in

        cfg = self.config
        dt_eff = _clamp_dt(dt, cfg.dt_min, cfg.dt_max)
        ang = quat_geodesic_angle(self._q_prev, q_in)
        omega = ang / dt_eff
        alpha_d = _smoothing_alpha(dt_eff, cfg.rot_d_cutoff)
        self._omega_hat = alpha_d * omega + (1.0 - alpha_d) * self._omega_hat
        cutoff = cfg.rot_min_cutoff + cfg.rot_beta * abs(self._omega_hat)
        alpha_r = _smoothing_alpha(dt_eff, cutoff)
        q_out = quat_slerp_xyzw(self._q_prev, q_in, alpha_r)
        self._q_prev = q_out
        return p_out, q_out.copy()


@dataclass(frozen=True)
class JumpGateConfig:
    """Position/rotation outlier gating, dropout decay, and smooth re-acquisition."""

    max_pos_jump_m: float = 0.25
    max_linear_speed_mps: float = 6.0
    max_rot_jump_rad: float = 0.85
    max_angular_speed_rps: float = 16.0
    #: Consecutive consistent relocated frames before starting slew-rate re-acquisition.
    reacquire_frames: int = 3
    reacquire_consistency_m: float = 0.08
    reacquire_consistency_rad: float = 0.35
    reacquire_speed_mps: float = 2.5
    reacquire_ang_speed_rps: float = 6.0
    #: Hold last filtered pose at full weight for this duration on tracker dropout.
    dropout_hold_s: float = 0.15
    #: Smooth cosine decay of tracking weight after ``dropout_hold_s``.
    dropout_decay_s: float = 0.35
    #: Smooth ramp-in duration when a dropped tracker re-appears.
    reentry_ramp_s: float = 0.10
    #: If False, jump gating is bypassed (filtering and NaN sanitization still apply).
    enabled: bool = True

    def __post_init__(self) -> None:
        for name, val in (
            ("max_pos_jump_m", self.max_pos_jump_m),
            ("max_linear_speed_mps", self.max_linear_speed_mps),
            ("max_rot_jump_rad", self.max_rot_jump_rad),
            ("max_angular_speed_rps", self.max_angular_speed_rps),
            ("reacquire_consistency_m", self.reacquire_consistency_m),
            ("reacquire_consistency_rad", self.reacquire_consistency_rad),
            ("reacquire_speed_mps", self.reacquire_speed_mps),
            ("reacquire_ang_speed_rps", self.reacquire_ang_speed_rps),
            ("dropout_hold_s", self.dropout_hold_s),
            ("dropout_decay_s", self.dropout_decay_s),
            ("reentry_ramp_s", self.reentry_ramp_s),
        ):
            fv = float(val)
            if not math.isfinite(fv) or fv < 0.0:
                raise ValueError(f"{name} must be finite and >= 0, got {val!r}")
        if int(self.reacquire_frames) < 1:
            raise ValueError(f"reacquire_frames must be >= 1, got {self.reacquire_frames!r}")


@dataclass(frozen=True)
class ConditionedTrackerState:
    """Conditioned causal pose and diagnostic flags for one tracker slot."""

    name: str
    pos: NDArray[np.float64]
    quat_xyzw: NDArray[np.float64]
    weight_scale: float
    observed: bool
    gated: bool = False
    reacquiring: bool = False
    dropped: bool = False
    nonfinite_rejected: bool = False
    dropout_age_s: float = 0.0


@dataclass
class _TrackerSlot:
    filt: SE3Filter
    last_valid_pos: NDArray[np.float64] | None = None
    last_valid_quat: NDArray[np.float64] | None = None
    last_raw_pos: NDArray[np.float64] | None = None
    last_raw_quat: NDArray[np.float64] | None = None
    time_since_accepted_s: float = 0.0
    dropout_age_s: float = 0.0
    weight_scale: float = 0.0
    pending_pos: NDArray[np.float64] | None = None
    pending_quat: NDArray[np.float64] | None = None
    pending_count: int = 0
    reacquiring: bool = False


class PoseStreamConditioner:
    """Multi-tracker causal stream conditioner (sanitize -> jump gate -> SE(3) filter -> dropout).

    Maintains independent filter and outlier-gating state per named tracker slot
    (e.g. ``head``, ``pelvis``, ``left_wrist``, ``right_wrist``, ``left_ankle``, ``right_ankle``).
    """

    def __init__(
        self,
        *,
        filter_config: SE3FilterConfig | None = None,
        gate_config: JumpGateConfig | None = None,
        max_slots: int = 64,
        per_tracker_rot_min_cutoff: Mapping[str, float] | None = None,
    ) -> None:
        self.filter_config = filter_config or SE3FilterConfig()
        self.gate_config = gate_config or JumpGateConfig()
        self.max_slots = max(1, int(max_slots))
        self.per_tracker_rot_min_cutoff: dict[str, float] = {}
        if per_tracker_rot_min_cutoff:
            for k, v in per_tracker_rot_min_cutoff.items():
                fv = float(v)
                if not math.isfinite(fv) or fv <= 0.0:
                    raise ValueError(
                        f"per_tracker_rot_min_cutoff[{k!r}] must be positive and finite, got {v!r}"
                    )
                self.per_tracker_rot_min_cutoff[str(k)] = fv
        self._slots: dict[str, _TrackerSlot] = {}
        self._step_counter: int = 0
        self._slot_last_seen_step: dict[str, int] = {}
        # Bounded history of evicted/expired tracker names so returning trackers ramp in smoothly.
        self._expired_slots: OrderedDict[str, bool] = OrderedDict()

    def reset(self) -> None:
        """Clear all tracker filter and gate histories."""
        self._slots.clear()
        self._slot_last_seen_step.clear()
        self._expired_slots.clear()
        self._step_counter = 0

    def _record_expired_slot(self, name: str) -> None:
        self._expired_slots[name] = True
        self._expired_slots.move_to_end(name)
        max_hist = max(256, 4 * self.max_slots)
        while len(self._expired_slots) > max_hist:
            self._expired_slots.popitem(last=False)

    def _prune_stale_slots(self, protected: set[str]) -> None:
        """Evict decayed unobserved tracker slots so memory & per-frame work stay bounded."""
        expire_age = self.gate_config.dropout_hold_s + self.gate_config.dropout_decay_s + 1.0
        for name in list(self._slots):
            if name in protected:
                continue
            slot = self._slots[name]
            if slot.weight_scale <= 1e-9 and slot.dropout_age_s >= expire_age:
                self._slots.pop(name, None)
                self._slot_last_seen_step.pop(name, None)
                self._record_expired_slot(name)

        if len(self._slots) > self.max_slots:
            candidates = sorted(
                (n for n in self._slots if n not in protected),
                key=lambda n: (
                    self._slots[n].weight_scale > 1e-9,
                    self._slot_last_seen_step.get(n, -1),
                ),
            )
            excess = len(self._slots) - self.max_slots
            for name in candidates[:excess]:
                self._slots.pop(name, None)
                self._slot_last_seen_step.pop(name, None)
                self._record_expired_slot(name)

    def _slot(self, name: str) -> _TrackerSlot:
        slot = self._slots.get(name)
        if slot is None:
            rot_cut = self.per_tracker_rot_min_cutoff.get(name)
            fcfg = (
                SE3FilterConfig(
                    pos=self.filter_config.pos,
                    rot_min_cutoff=rot_cut,
                    rot_beta=self.filter_config.rot_beta,
                    rot_d_cutoff=self.filter_config.rot_d_cutoff,
                    dt_min=self.filter_config.dt_min,
                    dt_max=self.filter_config.dt_max,
                )
                if rot_cut is not None
                else self.filter_config
            )
            slot = _TrackerSlot(filt=SE3Filter(fcfg))
            self._slots[name] = slot
        return slot

    def _dropout_weight(self, age_s: float) -> float:
        cfg = self.gate_config
        if age_s <= cfg.dropout_hold_s:
            return 1.0
        if cfg.dropout_decay_s <= 1e-9:
            return 0.0
        u = min(max((age_s - cfg.dropout_hold_s) / cfg.dropout_decay_s, 0.0), 1.0)
        return float(0.5 * (1.0 + math.cos(math.pi * u)))

    def update(
        self,
        observed_poses: Mapping[str, tuple[ArrayLike, ArrayLike] | None],
        dt: float,
        *,
        expected_trackers: tuple[str, ...] | list[str] = (),
    ) -> dict[str, ConditionedTrackerState]:
        """Advance all tracker slots by one causal step ``dt`` (seconds)."""
        dt_eff = _clamp_dt(dt, self.filter_config.dt_min, self.filter_config.dt_max)
        gate = self.gate_config
        self._step_counter += 1
        active_input_names = set(expected_trackers) | set(observed_poses.keys())
        self._prune_stale_slots(active_input_names)
        all_names = list(dict.fromkeys([*expected_trackers, *observed_poses.keys(), *self._slots]))
        out: dict[str, ConditionedTrackerState] = {}

        for name in all_names:
            slot = self._slot(name)
            raw = observed_poses.get(name)
            if raw is not None:
                self._slot_last_seen_step[name] = self._step_counter

            # Parse & sanitize raw observation.
            valid_obs = False
            nonfinite_rejected = False
            p_raw = np.zeros(3, dtype=np.float64)
            q_raw = _IDENTITY_QUAT_XYZW.copy()
            if raw is not None:
                try:
                    p_cand = np.asarray(raw[0], dtype=np.float64).reshape(3)
                    q_cand, q_ok = normalize_quat_xyzw(raw[1])
                    if np.all(np.isfinite(p_cand)) and q_ok:
                        p_raw = p_cand
                        q_raw = q_cand
                        valid_obs = True
                    else:
                        nonfinite_rejected = True
                except Exception:  # noqa: BLE001
                    nonfinite_rejected = True

            if not valid_obs:
                slot.pending_count = 0
                slot.pending_pos = None
                slot.pending_quat = None
                slot.reacquiring = False
                if slot.last_valid_pos is None or slot.last_valid_quat is None:
                    slot.dropout_age_s += dt_eff
                    slot.weight_scale = 0.0
                    out[name] = ConditionedTrackerState(
                        name=name,
                        pos=np.zeros(3, dtype=np.float64),
                        quat_xyzw=_IDENTITY_QUAT_XYZW.copy(),
                        weight_scale=0.0,
                        observed=False,
                        dropped=True,
                        nonfinite_rejected=nonfinite_rejected,
                        dropout_age_s=slot.dropout_age_s,
                    )
                    continue
                slot.dropout_age_s += dt_eff
                slot.time_since_accepted_s += dt_eff
                slot.weight_scale = self._dropout_weight(slot.dropout_age_s)
                out[name] = ConditionedTrackerState(
                    name=name,
                    pos=slot.last_valid_pos.copy(),
                    quat_xyzw=slot.last_valid_quat.copy(),
                    weight_scale=slot.weight_scale,
                    observed=False,
                    dropped=True,
                    nonfinite_rejected=nonfinite_rejected,
                    dropout_age_s=slot.dropout_age_s,
                )
                continue

            # First valid observation for this tracker (or re-entry after slot eviction).
            if slot.last_valid_pos is None or slot.last_valid_quat is None:
                was_evicted = self._expired_slots.pop(name, None) is not None
                slot.filt.reset(p_raw, q_raw)
                slot.last_valid_pos = p_raw.copy()
                slot.last_valid_quat = q_raw.copy()
                slot.last_raw_pos = p_raw.copy()
                slot.last_raw_quat = q_raw.copy()
                slot.time_since_accepted_s = 0.0
                slot.dropout_age_s = 0.0
                if was_evicted and gate.reentry_ramp_s > 1e-9:
                    slot.weight_scale = min(1.0, dt_eff / gate.reentry_ramp_s)
                else:
                    slot.weight_scale = 1.0
                out[name] = ConditionedTrackerState(
                    name=name,
                    pos=p_raw.copy(),
                    quat_xyzw=q_raw.copy(),
                    weight_scale=slot.weight_scale,
                    observed=True,
                )
                continue

            # Smooth weight ramp-in after dropout.
            was_decayed = slot.weight_scale < 1.0 - 1e-6
            elapsed = slot.time_since_accepted_s + dt_eff
            slot.dropout_age_s = 0.0
            if was_decayed and gate.reentry_ramp_s > 1e-9:
                slot.weight_scale = min(1.0, slot.weight_scale + dt_eff / gate.reentry_ramp_s)
            else:
                slot.weight_scale = 1.0

            # Compare jump gate against the last accepted RAW pose (immune to One-Euro filter lag
            # during fast sprinting/punching), while slew re-acquisition always steps from the
            # filtered output ``last_valid_pos`` / ``last_valid_quat`` for smooth continuity.
            ref_pos = slot.last_raw_pos if slot.last_raw_pos is not None else slot.last_valid_pos
            ref_quat = (
                slot.last_raw_quat if slot.last_raw_quat is not None else slot.last_valid_quat
            )
            pos_err = float(np.linalg.norm(p_raw - ref_pos))
            rot_err = quat_geodesic_angle(q_raw, ref_quat)
            # Cap elapsed time used for jump allowance so waking from a dropout or holding
            # pending frames during a relocation never inflates the gate into snapping
            # instantaneously instead of entering smooth slew-rate re-acquisition.
            gate_elapsed = min(elapsed, max(dt_eff, 0.05))
            eff_pos_gate = gate.max_pos_jump_m + gate.max_linear_speed_mps * gate_elapsed
            eff_rot_gate = min(
                math.pi, gate.max_rot_jump_rad + gate.max_angular_speed_rps * gate_elapsed
            )

            is_jump = gate.enabled and (pos_err > eff_pos_gate or rot_err > eff_rot_gate)

            if is_jump and not slot.reacquiring:
                # Check if consecutive jumped samples are mutually consistent (real relocation).
                if (
                    slot.pending_pos is not None
                    and slot.pending_quat is not None
                    and float(np.linalg.norm(p_raw - slot.pending_pos))
                    <= gate.reacquire_consistency_m
                    and quat_geodesic_angle(q_raw, slot.pending_quat)
                    <= gate.reacquire_consistency_rad
                ):
                    slot.pending_count += 1
                else:
                    slot.pending_count = 1
                slot.pending_pos = p_raw.copy()
                slot.pending_quat = q_raw.copy()

                if slot.pending_count >= gate.reacquire_frames:
                    slot.reacquiring = True
                else:
                    # Reject transient spike: hold last filtered pose.
                    slot.time_since_accepted_s = elapsed
                    out[name] = ConditionedTrackerState(
                        name=name,
                        pos=slot.last_valid_pos.copy(),
                        quat_xyzw=slot.last_valid_quat.copy(),
                        weight_scale=slot.weight_scale,
                        observed=True,
                        gated=True,
                    )
                    continue

            if slot.reacquiring:
                # Guard against a fresh outlier spike arriving mid-reacquisition.
                if (
                    gate.enabled
                    and slot.pending_pos is not None
                    and slot.pending_quat is not None
                    and (
                        float(np.linalg.norm(p_raw - slot.pending_pos)) > eff_pos_gate
                        or quat_geodesic_angle(q_raw, slot.pending_quat) > eff_rot_gate
                    )
                ):
                    slot.time_since_accepted_s = elapsed
                    out[name] = ConditionedTrackerState(
                        name=name,
                        pos=slot.last_valid_pos.copy(),
                        quat_xyzw=slot.last_valid_quat.copy(),
                        weight_scale=slot.weight_scale,
                        observed=True,
                        gated=True,
                        reacquiring=True,
                    )
                    continue
                slot.pending_pos = p_raw.copy()
                slot.pending_quat = q_raw.copy()
                # Slew-rate-limited smooth re-acquisition toward relocated target.
                # Advance directly by the bounded slew step and synchronize the SE(3)
                # filter state so re-acquisition tracks at the configured slew speed
                # without double-attenuating through the low-pass filter.
                max_dp = max(gate.reacquire_speed_mps * dt_eff, 1e-6)
                max_dr = max(gate.reacquire_ang_speed_rps * dt_eff, 1e-6)
                dp_vec = p_raw - slot.last_valid_pos
                dp_norm = float(np.linalg.norm(dp_vec))
                dr_angle = quat_geodesic_angle(q_raw, slot.last_valid_quat)
                if dp_norm > max_dp:
                    p_out = slot.last_valid_pos + dp_vec * (max_dp / dp_norm)
                else:
                    p_out = p_raw.copy()
                if dr_angle > max_dr:
                    q_out = quat_slerp_xyzw(slot.last_valid_quat, q_raw, max_dr / dr_angle)
                else:
                    q_out = q_raw.copy()

                slot.filt.reset(p_out, q_out)
                slot.last_valid_pos = p_out
                slot.last_valid_quat = q_out
                slot.last_raw_pos = p_out.copy()
                slot.last_raw_quat = q_out.copy()
                slot.time_since_accepted_s = 0.0

                rem_p = float(np.linalg.norm(p_raw - p_out))
                rem_r = quat_geodesic_angle(q_raw, q_out)
                if rem_p <= 0.5 * max(gate.max_pos_jump_m, 1e-3) and rem_r <= 0.5 * max(
                    gate.max_rot_jump_rad, 1e-3
                ):
                    slot.reacquiring = False
                    slot.pending_count = 0
                    slot.pending_pos = None
                    slot.pending_quat = None

                out[name] = ConditionedTrackerState(
                    name=name,
                    pos=p_out.copy(),
                    quat_xyzw=q_out.copy(),
                    weight_scale=slot.weight_scale,
                    observed=True,
                    reacquiring=True,
                )
                continue

            # Normal accepted sample.
            slot.pending_count = 0
            slot.pending_pos = None
            slot.pending_quat = None
            p_out, q_out = slot.filt.update(p_raw, q_raw, dt_eff)
            slot.last_valid_pos = p_out
            slot.last_valid_quat = q_out
            slot.last_raw_pos = p_raw.copy()
            slot.last_raw_quat = q_raw.copy()
            slot.time_since_accepted_s = 0.0
            out[name] = ConditionedTrackerState(
                name=name,
                pos=p_out.copy(),
                quat_xyzw=q_out.copy(),
                weight_scale=slot.weight_scale,
                observed=True,
            )

        self._prune_stale_slots(active_input_names)
        return out
