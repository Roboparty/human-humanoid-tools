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
from dataclasses import dataclass, field, replace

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
_IDENTITY_QUAT_TUPLE: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
_TWO_PI: float = 2.0 * math.pi


def _smoothing_alpha(dt: float, cutoff_hz: float) -> float:
    """Backward-Euler discrete 1st-order low-pass factor ``dt / (dt + tau)`` in ``(0, 1]``."""
    tau = 1.0 / (_TWO_PI * cutoff_hz)
    return float(dt / (dt + tau))


def _clamp_dt(dt: float, dt_min: float, dt_max: float) -> float:
    val = float(dt)
    if not math.isfinite(val) or val <= 0.0:
        return dt_min
    if val < dt_min:
        return dt_min
    if val > dt_max:
        return dt_max
    return val


def _extract_vec3(vec: ArrayLike) -> tuple[float, float, float, bool]:
    """Fast scalar extraction and finiteness check for a 3-element pose vector."""
    if isinstance(vec, np.ndarray):
        if vec.size != 3:
            return 0.0, 0.0, 0.0, False
        flat = vec if vec.ndim == 1 else vec.reshape(3)
        x = float(flat[0])
        y = float(flat[1])
        z = float(flat[2])
    elif isinstance(vec, (tuple, list)) and len(vec) == 3:
        try:
            x = float(vec[0])
            y = float(vec[1])
            z = float(vec[2])
        except (TypeError, ValueError):
            return 0.0, 0.0, 0.0, False
    else:
        try:
            arr = np.asarray(vec, dtype=np.float64).reshape(3)
        except (TypeError, ValueError):
            return 0.0, 0.0, 0.0, False
        x = float(arr[0])
        y = float(arr[1])
        z = float(arr[2])
    if math.isfinite(x) and math.isfinite(y) and math.isfinite(z):
        return x, y, z, True
    return 0.0, 0.0, 0.0, False


def _extract_unit_quat(
    quat: ArrayLike,
    fallback: tuple[float, float, float, float] = _IDENTITY_QUAT_TUPLE,
) -> tuple[float, float, float, float, bool]:
    """Fast scalar extraction and unit normalization for an ``xyzw`` quaternion."""
    if isinstance(quat, np.ndarray):
        if quat.size != 4:
            return fallback[0], fallback[1], fallback[2], fallback[3], False
        flat = quat if quat.ndim == 1 else quat.reshape(4)
        x = float(flat[0])
        y = float(flat[1])
        z = float(flat[2])
        w = float(flat[3])
    elif isinstance(quat, (tuple, list)) and len(quat) == 4:
        try:
            x = float(quat[0])
            y = float(quat[1])
            z = float(quat[2])
            w = float(quat[3])
        except (TypeError, ValueError):
            return fallback[0], fallback[1], fallback[2], fallback[3], False
    else:
        try:
            arr = np.asarray(quat, dtype=np.float64).reshape(4)
        except (TypeError, ValueError):
            return fallback[0], fallback[1], fallback[2], fallback[3], False
        x = float(arr[0])
        y = float(arr[1])
        z = float(arr[2])
        w = float(arr[3])
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z) and math.isfinite(w)):
        return fallback[0], fallback[1], fallback[2], fallback[3], False
    n2 = x * x + y * y + z * z + w * w
    if not math.isfinite(n2) or n2 < 1e-16:
        return fallback[0], fallback[1], fallback[2], fallback[3], False
    inv_n = 1.0 / math.sqrt(n2)
    return x * inv_n, y * inv_n, z * inv_n, w * inv_n, True


def _quat_geodesic_unit(
    ax: float,
    ay: float,
    az: float,
    aw: float,
    bx: float,
    by: float,
    bz: float,
    bw: float,
) -> float:
    """Exact geodesic angle in ``[0, pi]`` between two unit ``xyzw`` quaternions."""
    if ax * bx + ay * by + az * bz + aw * bw < 0.0:
        bx, by, bz, bw = -bx, -by, -bz, -bw
    dx, dy, dz, dw = ax - bx, ay - by, az - bz, aw - bw
    sx, sy, sz, sw = ax + bx, ay + by, az + bz, aw + bw
    diff_norm = math.sqrt(dx * dx + dy * dy + dz * dz + dw * dw)
    sum_norm = math.sqrt(sx * sx + sy * sy + sz * sz + sw * sw)
    return 4.0 * math.atan2(diff_norm, sum_norm if sum_norm > 1e-12 else 1e-12)


def _quat_slerp_unit(
    ax: float,
    ay: float,
    az: float,
    aw: float,
    bx: float,
    by: float,
    bz: float,
    bw: float,
    alpha: float,
) -> tuple[float, float, float, float]:
    """Shortest-arc SLERP between two unit ``xyzw`` quaternions."""
    t = 0.0 if alpha < 0.0 else (1.0 if alpha > 1.0 else alpha)
    dot = ax * bx + ay * by + az * bz + aw * bw
    if dot < 0.0:
        bx, by, bz, bw = -bx, -by, -bz, -bw
        dot = -dot
    if dot > 0.9995:
        omt = 1.0 - t
        ox = omt * ax + t * bx
        oy = omt * ay + t * by
        oz = omt * az + t * bz
        ow = omt * aw + t * bw
    else:
        if dot > 1.0:
            dot = 1.0
        elif dot < -1.0:
            dot = -1.0
        theta_0 = math.acos(dot)
        sin_theta_0 = math.sin(theta_0)
        if abs(sin_theta_0) < 1e-12:
            omt = 1.0 - t
            ox = omt * ax + t * bx
            oy = omt * ay + t * by
            oz = omt * az + t * bz
            ow = omt * aw + t * bw
        else:
            inv_s = 1.0 / sin_theta_0
            s0 = math.sin((1.0 - t) * theta_0) * inv_s
            s1 = math.sin(t * theta_0) * inv_s
            ox = s0 * ax + s1 * bx
            oy = s0 * ay + s1 * by
            oz = s0 * az + s1 * bz
            ow = s0 * aw + s1 * bw
    n2 = ox * ox + oy * oy + oz * oz + ow * ow
    if not math.isfinite(n2) or n2 < 1e-16:
        return ax, ay, az, aw
    inv_n = 1.0 / math.sqrt(n2)
    return ox * inv_n, oy * inv_n, oz * inv_n, ow * inv_n


def normalize_quat_xyzw(
    quat: ArrayLike,
    *,
    fallback: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], bool]:
    """Return ``(unit_quat_xyzw, is_valid)`` without ever emitting NaN/Inf."""
    if fallback is None:
        fb_t = _IDENTITY_QUAT_TUPLE
    else:
        fb_arr = np.asarray(fallback, dtype=np.float64).reshape(4)
        fb_t = (float(fb_arr[0]), float(fb_arr[1]), float(fb_arr[2]), float(fb_arr[3]))
    x, y, z, w, ok = _extract_unit_quat(quat, fb_t)
    return np.array((x, y, z, w), dtype=np.float64), ok


def quat_geodesic_angle(q1_xyzw: ArrayLike, q2_xyzw: ArrayLike) -> float:
    """Exact physical geodesic rotation angle in ``[0, pi]`` between two unit ``xyzw`` quats."""
    ax, ay, az, aw, ok_a = _extract_unit_quat(q1_xyzw)
    bx, by, bz, bw, ok_b = _extract_unit_quat(q2_xyzw)
    if not (ok_a and ok_b):
        return 0.0
    return _quat_geodesic_unit(ax, ay, az, aw, bx, by, bz, bw)


def quat_slerp_xyzw(q1_xyzw: ArrayLike, q2_xyzw: ArrayLike, alpha: float) -> NDArray[np.float64]:
    """Shortest-arc SLERP between two ``xyzw`` unit quaternions for ``alpha in [0, 1]``."""
    ax, ay, az, aw, _ = _extract_unit_quat(q1_xyzw)
    bx, by, bz, bw, _ = _extract_unit_quat(q2_xyzw)
    ox, oy, oz, ow = _quat_slerp_unit(ax, ay, az, aw, bx, by, bz, bw, float(alpha))
    return np.array((ox, oy, oz, ow), dtype=np.float64)


def quat_mul_xyzw(q1: ArrayLike, q2: ArrayLike) -> NDArray[np.float64]:
    """Hamilton product ``q1 * q2`` in ``xyzw`` convention."""
    a = (
        q1
        if isinstance(q1, np.ndarray) and q1.ndim == 1 and q1.size == 4
        else np.asarray(q1, dtype=np.float64).reshape(4)
    )
    b = (
        q2
        if isinstance(q2, np.ndarray) and q2.ndim == 1 and q2.size == 4
        else np.asarray(q2, dtype=np.float64).reshape(4)
    )
    x1, y1, z1, w1 = float(a[0]), float(a[1]), float(a[2]), float(a[3])
    x2, y2, z2, w2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    return np.array(
        (
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ),
        dtype=np.float64,
    )


def quat_inv_xyzw(q: ArrayLike) -> NDArray[np.float64]:
    """Inverse of a unit ``xyzw`` quaternion."""
    x, y, z, w, _ = _extract_unit_quat(q)
    return np.array((-x, -y, -z, w), dtype=np.float64)


def quat_rotate_vec_xyzw(q: ArrayLike, v: ArrayLike) -> NDArray[np.float64]:
    """Rotate 3D vector ``v`` by unit ``xyzw`` quaternion ``q``."""
    qx, qy, qz, qw, _ = _extract_unit_quat(q)
    va = (
        v
        if isinstance(v, np.ndarray) and v.ndim == 1 and v.size == 3
        else np.asarray(v, dtype=np.float64).reshape(3)
    )
    vx, vy, vz = float(va[0]), float(va[1]), float(va[2])
    tx = 2.0 * (qy * vz - qz * vy)
    ty = 2.0 * (qz * vx - qx * vz)
    tz = 2.0 * (qx * vy - qy * vx)
    return np.array(
        (
            vx + qw * tx + (qy * tz - qz * ty),
            vy + qw * ty + (qz * tx - qx * tz),
            vz + qw * tz + (qx * ty - qy * tx),
        ),
        dtype=np.float64,
    )


def quat_to_rotmat_xyzw(q: ArrayLike) -> NDArray[np.float64]:
    """Convert unit ``xyzw`` quaternion to ``(3, 3)`` rotation matrix."""
    x, y, z, w, _ = _extract_unit_quat(q)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        (
            (1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)),
            (2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)),
            (2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)),
        ),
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
        # Zero-allocation scalar cache used on the 3D pose hot path.
        self._x3: tuple[float, float, float] | None = None
        self._dx3: tuple[float, float, float] | None = None

    @property
    def initialized(self) -> bool:
        return self._x3 is not None or self._x_prev is not None

    @property
    def last_value(self) -> NDArray[np.float64] | None:
        if self._x3 is not None:
            return np.array(self._x3, dtype=np.float64)
        return None if self._x_prev is None else self._x_prev.copy()

    def reset(self, initial_value: ArrayLike | None = None) -> None:
        self._x3 = None
        self._dx3 = None
        if initial_value is None:
            self._x_prev = None
            self._dx_prev = None
            return
        arr = np.asarray(initial_value, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            self._x_prev = None
            self._dx_prev = None
            return
        if arr.shape == (3,):
            self._x3 = (float(arr[0]), float(arr[1]), float(arr[2]))
            self._dx3 = (0.0, 0.0, 0.0)
            self._x_prev = None
            self._dx_prev = None
            return
        self._x_prev = arr.copy()
        self._dx_prev = np.zeros_like(self._x_prev)

    def reset_vec3(self, x0: float, x1: float, x2: float) -> None:
        self._x_prev = None
        self._dx_prev = None
        self._x3 = (x0, x1, x2)
        self._dx3 = (0.0, 0.0, 0.0)

    def update_vec3(self, x0: float, x1: float, x2: float, dt: float) -> tuple[float, float, float]:
        """Zero-allocation 3D scalar One-Euro update for finite ``(x0, x1, x2)``."""
        x_prev = self._x3
        if x_prev is None:
            if self._x_prev is not None and self._x_prev.shape == (3,):
                x_prev = (
                    float(self._x_prev[0]),
                    float(self._x_prev[1]),
                    float(self._x_prev[2]),
                )
                dx_prev = (
                    float(self._dx_prev[0]),
                    float(self._dx_prev[1]),
                    float(self._dx_prev[2]),
                )
                self._x_prev = None
                self._dx_prev = None
            else:
                self._x3 = (x0, x1, x2)
                self._dx3 = (0.0, 0.0, 0.0)
                self._x_prev = None
                self._dx_prev = None
                return x0, x1, x2
        else:
            dx_prev = self._dx3 or (0.0, 0.0, 0.0)

        cfg = self.config
        dt_eff = _clamp_dt(dt, cfg.dt_min, cfg.dt_max)
        inv_dt = 1.0 / dt_eff
        alpha_d = dt_eff / (dt_eff + 1.0 / (_TWO_PI * cfg.d_cutoff))
        om_ad = 1.0 - alpha_d
        min_c = cfg.min_cutoff
        beta = cfg.beta
        two_pi_dt = _TWO_PI * dt_eff

        px0, px1, px2 = x_prev
        pdx0, pdx1, pdx2 = dx_prev

        ndx0 = alpha_d * ((x0 - px0) * inv_dt) + om_ad * pdx0
        ndx1 = alpha_d * ((x1 - px1) * inv_dt) + om_ad * pdx1
        ndx2 = alpha_d * ((x2 - px2) * inv_dt) + om_ad * pdx2

        c0 = min_c + beta * abs(ndx0)
        c1 = min_c + beta * abs(ndx1)
        c2 = min_c + beta * abs(ndx2)
        a0 = (two_pi_dt * c0) / (two_pi_dt * c0 + 1.0)
        a1 = (two_pi_dt * c1) / (two_pi_dt * c1 + 1.0)
        a2 = (two_pi_dt * c2) / (two_pi_dt * c2 + 1.0)

        hx0 = a0 * x0 + (1.0 - a0) * px0
        hx1 = a1 * x1 + (1.0 - a1) * px1
        hx2 = a2 * x2 + (1.0 - a2) * px2

        self._x3 = (hx0, hx1, hx2)
        self._dx3 = (ndx0, ndx1, ndx2)
        return hx0, hx1, hx2

    def update(self, x: ArrayLike, dt: float) -> NDArray[np.float64]:
        """Filter one causal sample ``x`` with step interval ``dt`` (seconds)."""
        if isinstance(x, np.ndarray) and x.shape == (3,):
            x0, x1, x2 = float(x[0]), float(x[1]), float(x[2])
            if math.isfinite(x0) and math.isfinite(x1) and math.isfinite(x2):
                hx0, hx1, hx2 = self.update_vec3(x0, x1, x2, dt)
                return np.array((hx0, hx1, hx2), dtype=np.float64)
            if self._x3 is not None:
                return np.array(self._x3, dtype=np.float64)
            if self._x_prev is not None:
                return self._x_prev.copy()
            return np.zeros(3, dtype=np.float64)

        arr = np.asarray(x, dtype=np.float64)
        if not np.all(np.isfinite(arr)):
            if self._x3 is not None:
                return np.array(self._x3, dtype=np.float64)
            if self._x_prev is not None:
                return self._x_prev.copy()
            return np.zeros_like(arr, dtype=np.float64)

        if arr.shape == (3,):
            hx0, hx1, hx2 = self.update_vec3(float(arr[0]), float(arr[1]), float(arr[2]), dt)
            return np.array((hx0, hx1, hx2), dtype=np.float64)

        if self._x3 is not None:
            self._x3 = None
            self._dx3 = None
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
        tau = 1.0 / (_TWO_PI * cutoff)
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
        self._q_prev_t: tuple[float, float, float, float] | None = None
        self._omega_hat: float = 0.0

    @property
    def initialized(self) -> bool:
        return self._pos_filter.initialized and self._q_prev_t is not None

    @property
    def last_pose(self) -> tuple[NDArray[np.float64], NDArray[np.float64]] | None:
        p = self._pos_filter.last_value
        if p is None or self._q_prev_t is None:
            return None
        return p, np.array(self._q_prev_t, dtype=np.float64)

    def reset(
        self,
        pos: ArrayLike | None = None,
        quat_xyzw: ArrayLike | None = None,
    ) -> None:
        self._omega_hat = 0.0
        if pos is None or quat_xyzw is None:
            self._pos_filter.reset()
            self._q_prev_t = None
            return
        px, py, pz, p_ok = _extract_vec3(pos)
        qx, qy, qz, qw, q_ok = _extract_unit_quat(quat_xyzw)
        if not (p_ok and q_ok):
            self._pos_filter.reset()
            self._q_prev_t = None
            return
        self._pos_filter.reset_vec3(px, py, pz)
        self._q_prev_t = (qx, qy, qz, qw)

    def reset_scalar(
        self,
        px: float,
        py: float,
        pz: float,
        qx: float,
        qy: float,
        qz: float,
        qw: float,
    ) -> None:
        self._omega_hat = 0.0
        self._pos_filter.reset_vec3(px, py, pz)
        self._q_prev_t = (qx, qy, qz, qw)

    def update_scalar(
        self,
        px: float,
        py: float,
        pz: float,
        qx: float,
        qy: float,
        qz: float,
        qw: float,
        dt: float,
    ) -> tuple[tuple[float, float, float], tuple[float, float, float, float]]:
        """Zero-allocation SE(3) update for already-validated finite pos & unit quat."""
        p_out = self._pos_filter.update_vec3(px, py, pz, dt)
        q_prev = self._q_prev_t
        if q_prev is None:
            q_new = (qx, qy, qz, qw)
            self._q_prev_t = q_new
            self._omega_hat = 0.0
            return p_out, q_new

        ax, ay, az, aw = q_prev
        if ax * qx + ay * qy + az * qz + aw * qw < 0.0:
            qx, qy, qz, qw = -qx, -qy, -qz, -qw

        cfg = self.config
        dt_eff = _clamp_dt(dt, cfg.dt_min, cfg.dt_max)
        ang = _quat_geodesic_unit(ax, ay, az, aw, qx, qy, qz, qw)
        omega = ang / dt_eff
        alpha_d = dt_eff / (dt_eff + 1.0 / (_TWO_PI * cfg.rot_d_cutoff))
        self._omega_hat = alpha_d * omega + (1.0 - alpha_d) * self._omega_hat
        cutoff = cfg.rot_min_cutoff + cfg.rot_beta * abs(self._omega_hat)
        alpha_r = dt_eff / (dt_eff + 1.0 / (_TWO_PI * cutoff))
        q_out = _quat_slerp_unit(ax, ay, az, aw, qx, qy, qz, qw, alpha_r)
        self._q_prev_t = q_out
        return p_out, q_out

    def update(
        self,
        pos: ArrayLike,
        quat_xyzw: ArrayLike,
        dt: float,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Filter one ``(pos, quat_xyzw)`` pose causally with interval ``dt``."""
        px, py, pz, p_ok = _extract_vec3(pos)
        if p_ok:
            p_t = self._pos_filter.update_vec3(px, py, pz, dt)
            p_out = np.array(p_t, dtype=np.float64)
        else:
            p_out = self._pos_filter.update(np.asarray(pos, dtype=np.float64).reshape(3), dt)

        q_prev = self._q_prev_t
        qx, qy, qz, qw, q_ok = _extract_unit_quat(
            quat_xyzw, _IDENTITY_QUAT_TUPLE if q_prev is None else q_prev
        )
        if q_prev is None:
            if not q_ok:
                return p_out, _IDENTITY_QUAT_XYZW.copy()
            self._q_prev_t = (qx, qy, qz, qw)
            self._omega_hat = 0.0
            return p_out, np.array(self._q_prev_t, dtype=np.float64)
        if not q_ok:
            return p_out, np.array(q_prev, dtype=np.float64)

        ax, ay, az, aw = q_prev
        if ax * qx + ay * qy + az * qz + aw * qw < 0.0:
            qx, qy, qz, qw = -qx, -qy, -qz, -qw

        cfg = self.config
        dt_eff = _clamp_dt(dt, cfg.dt_min, cfg.dt_max)
        ang = _quat_geodesic_unit(ax, ay, az, aw, qx, qy, qz, qw)
        omega = ang / dt_eff
        alpha_d = dt_eff / (dt_eff + 1.0 / (_TWO_PI * cfg.rot_d_cutoff))
        self._omega_hat = alpha_d * omega + (1.0 - alpha_d) * self._omega_hat
        cutoff = cfg.rot_min_cutoff + cfg.rot_beta * abs(self._omega_hat)
        alpha_r = dt_eff / (dt_eff + 1.0 / (_TWO_PI * cutoff))
        q_out = _quat_slerp_unit(ax, ay, az, aw, qx, qy, qz, qw, alpha_r)
        self._q_prev_t = q_out
        return p_out, np.array(q_out, dtype=np.float64)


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
    last_valid_pos: tuple[float, float, float] | None = None
    last_valid_quat: tuple[float, float, float, float] | None = None
    last_raw_pos: tuple[float, float, float] | None = None
    last_raw_quat: tuple[float, float, float, float] | None = None
    time_since_accepted_s: float = 0.0
    dropout_age_s: float = 0.0
    weight_scale: float = 0.0
    pending_pos: tuple[float, float, float] | None = None
    pending_quat: tuple[float, float, float, float] | None = None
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
                replace(self.filter_config, rot_min_cutoff=rot_cut)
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
        if len(self._slots) > len(active_input_names) or len(self._slots) > self.max_slots:
            self._prune_stale_slots(active_input_names)
        all_names = list(dict.fromkeys([*expected_trackers, *observed_poses.keys(), *self._slots]))
        out: dict[str, ConditionedTrackerState] = {}
        sqrt = math.sqrt
        slots_map = self._slots
        last_seen = self._slot_last_seen_step
        step_counter = self._step_counter
        gate_enabled = gate.enabled

        for name in all_names:
            slot = slots_map.get(name)
            if slot is None:
                slot = self._slot(name)
            raw = observed_poses.get(name)
            if raw is not None:
                last_seen[name] = step_counter

            # Parse & sanitize raw observation in pure Python scalar floats.
            valid_obs = False
            nonfinite_rejected = False
            px = py = pz = 0.0
            qx = qy = qz = 0.0
            qw = 1.0
            if raw is not None:
                try:
                    px, py, pz, p_ok = _extract_vec3(raw[0])
                    if p_ok:
                        qx, qy, qz, qw, q_ok = _extract_unit_quat(raw[1])
                        if q_ok:
                            valid_obs = True
                        else:
                            nonfinite_rejected = True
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
                    pos=np.array(slot.last_valid_pos, dtype=np.float64),
                    quat_xyzw=np.array(slot.last_valid_quat, dtype=np.float64),
                    weight_scale=slot.weight_scale,
                    observed=False,
                    dropped=True,
                    nonfinite_rejected=nonfinite_rejected,
                    dropout_age_s=slot.dropout_age_s,
                )
                continue

            p_raw_t = (px, py, pz)
            q_raw_t = (qx, qy, qz, qw)

            # First valid observation for this tracker (or re-entry after slot eviction).
            if slot.last_valid_pos is None or slot.last_valid_quat is None:
                was_evicted = self._expired_slots.pop(name, None) is not None
                slot.filt.reset_scalar(px, py, pz, qx, qy, qz, qw)
                slot.last_valid_pos = p_raw_t
                slot.last_valid_quat = q_raw_t
                slot.last_raw_pos = p_raw_t
                slot.last_raw_quat = q_raw_t
                slot.time_since_accepted_s = 0.0
                slot.dropout_age_s = 0.0
                if was_evicted and gate.reentry_ramp_s > 1e-9:
                    slot.weight_scale = min(1.0, dt_eff / gate.reentry_ramp_s)
                else:
                    slot.weight_scale = 1.0
                out[name] = ConditionedTrackerState(
                    name=name,
                    pos=np.array(p_raw_t, dtype=np.float64),
                    quat_xyzw=np.array(q_raw_t, dtype=np.float64),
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
            dx_r = px - ref_pos[0]
            dy_r = py - ref_pos[1]
            dz_r = pz - ref_pos[2]
            pos_err = sqrt(dx_r * dx_r + dy_r * dy_r + dz_r * dz_r)
            rot_err = _quat_geodesic_unit(
                qx, qy, qz, qw, ref_quat[0], ref_quat[1], ref_quat[2], ref_quat[3]
            )
            # Cap elapsed time used for jump allowance so waking from a dropout or holding
            # pending frames during a relocation never inflates the gate into snapping
            # instantaneously instead of entering smooth slew-rate re-acquisition.
            gate_elapsed = (
                elapsed
                if elapsed < (dt_eff if dt_eff > 0.05 else 0.05)
                else (dt_eff if dt_eff > 0.05 else 0.05)
            )
            eff_pos_gate = gate.max_pos_jump_m + gate.max_linear_speed_mps * gate_elapsed
            eff_rot_raw = gate.max_rot_jump_rad + gate.max_angular_speed_rps * gate_elapsed
            eff_rot_gate = math.pi if eff_rot_raw > math.pi else eff_rot_raw

            is_jump = gate_enabled and (pos_err > eff_pos_gate or rot_err > eff_rot_gate)

            if is_jump and not slot.reacquiring:
                # Check if consecutive jumped samples are mutually consistent (real relocation).
                pp = slot.pending_pos
                pq = slot.pending_quat
                if pp is not None and pq is not None:
                    dpx = px - pp[0]
                    dpy = py - pp[1]
                    dpz = pz - pp[2]
                    consistent = (
                        sqrt(dpx * dpx + dpy * dpy + dpz * dpz) <= gate.reacquire_consistency_m
                        and _quat_geodesic_unit(qx, qy, qz, qw, pq[0], pq[1], pq[2], pq[3])
                        <= gate.reacquire_consistency_rad
                    )
                else:
                    consistent = False
                if consistent:
                    slot.pending_count += 1
                else:
                    slot.pending_count = 1
                slot.pending_pos = p_raw_t
                slot.pending_quat = q_raw_t

                if slot.pending_count >= gate.reacquire_frames:
                    slot.reacquiring = True
                else:
                    # Reject transient spike: hold last filtered pose.
                    slot.time_since_accepted_s = elapsed
                    out[name] = ConditionedTrackerState(
                        name=name,
                        pos=np.array(slot.last_valid_pos, dtype=np.float64),
                        quat_xyzw=np.array(slot.last_valid_quat, dtype=np.float64),
                        weight_scale=slot.weight_scale,
                        observed=True,
                        gated=True,
                    )
                    continue

            if slot.reacquiring:
                # Guard against a fresh outlier spike arriving mid-reacquisition.
                pp = slot.pending_pos
                pq = slot.pending_quat
                if gate_enabled and pp is not None and pq is not None:
                    dpx = px - pp[0]
                    dpy = py - pp[1]
                    dpz = pz - pp[2]
                    if (
                        sqrt(dpx * dpx + dpy * dpy + dpz * dpz) > eff_pos_gate
                        or _quat_geodesic_unit(qx, qy, qz, qw, pq[0], pq[1], pq[2], pq[3])
                        > eff_rot_gate
                    ):
                        slot.time_since_accepted_s = elapsed
                        out[name] = ConditionedTrackerState(
                            name=name,
                            pos=np.array(slot.last_valid_pos, dtype=np.float64),
                            quat_xyzw=np.array(slot.last_valid_quat, dtype=np.float64),
                            weight_scale=slot.weight_scale,
                            observed=True,
                            gated=True,
                            reacquiring=True,
                        )
                        continue
                slot.pending_pos = p_raw_t
                slot.pending_quat = q_raw_t
                # Slew-rate-limited smooth re-acquisition toward relocated target.
                max_dp = max(gate.reacquire_speed_mps * dt_eff, 1e-6)
                max_dr = max(gate.reacquire_ang_speed_rps * dt_eff, 1e-6)
                lvp = slot.last_valid_pos
                lvq = slot.last_valid_quat
                dp_x = px - lvp[0]
                dp_y = py - lvp[1]
                dp_z = pz - lvp[2]
                dp_norm = sqrt(dp_x * dp_x + dp_y * dp_y + dp_z * dp_z)
                dr_angle = _quat_geodesic_unit(qx, qy, qz, qw, lvq[0], lvq[1], lvq[2], lvq[3])
                if dp_norm > max_dp:
                    s_dp = max_dp / dp_norm
                    p_out_t = (lvp[0] + dp_x * s_dp, lvp[1] + dp_y * s_dp, lvp[2] + dp_z * s_dp)
                else:
                    p_out_t = p_raw_t
                if dr_angle > max_dr:
                    q_out_t = _quat_slerp_unit(
                        lvq[0], lvq[1], lvq[2], lvq[3], qx, qy, qz, qw, max_dr / dr_angle
                    )
                else:
                    q_out_t = q_raw_t

                slot.filt.reset_scalar(
                    p_out_t[0],
                    p_out_t[1],
                    p_out_t[2],
                    q_out_t[0],
                    q_out_t[1],
                    q_out_t[2],
                    q_out_t[3],
                )
                slot.last_valid_pos = p_out_t
                slot.last_valid_quat = q_out_t
                slot.last_raw_pos = p_out_t
                slot.last_raw_quat = q_out_t
                slot.time_since_accepted_s = 0.0

                rx = px - p_out_t[0]
                ry = py - p_out_t[1]
                rz = pz - p_out_t[2]
                rem_p = sqrt(rx * rx + ry * ry + rz * rz)
                rem_r = _quat_geodesic_unit(
                    qx, qy, qz, qw, q_out_t[0], q_out_t[1], q_out_t[2], q_out_t[3]
                )
                if rem_p <= 0.5 * max(gate.max_pos_jump_m, 1e-3) and rem_r <= 0.5 * max(
                    gate.max_rot_jump_rad, 1e-3
                ):
                    slot.reacquiring = False
                    slot.pending_count = 0
                    slot.pending_pos = None
                    slot.pending_quat = None

                out[name] = ConditionedTrackerState(
                    name=name,
                    pos=np.array(p_out_t, dtype=np.float64),
                    quat_xyzw=np.array(q_out_t, dtype=np.float64),
                    weight_scale=slot.weight_scale,
                    observed=True,
                    reacquiring=True,
                )
                continue

            # Normal accepted sample.
            slot.pending_count = 0
            slot.pending_pos = None
            slot.pending_quat = None
            p_out_t, q_out_t = slot.filt.update_scalar(px, py, pz, qx, qy, qz, qw, dt_eff)
            slot.last_valid_pos = p_out_t
            slot.last_valid_quat = q_out_t
            slot.last_raw_pos = p_raw_t
            slot.last_raw_quat = q_raw_t
            slot.time_since_accepted_s = 0.0
            out[name] = ConditionedTrackerState(
                name=name,
                pos=np.array(p_out_t, dtype=np.float64),
                quat_xyzw=np.array(q_out_t, dtype=np.float64),
                weight_scale=slot.weight_scale,
                observed=True,
            )

        if len(self._slots) > len(active_input_names) or len(self._slots) > self.max_slots:
            self._prune_stale_slots(active_input_names)
        return out
