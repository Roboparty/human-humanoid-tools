# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
#
# Foot contact detection, quintic stance locking, and NoSlipTask formulations
# adapted from EMR (Apache-2.0): https://github.com/Beat-in-our-hearts/EMR
"""Stance contact detection, C^2 stance target locking, and QP NoSlipTask.

All preprocessing utilities (:func:`detect_foot_contacts`,
:func:`detect_foot_contact_modes`, :func:`build_foot_contact_plan`,
:func:`contact_weights`, :func:`lock_stance_targets`,
:func:`estimate_robot_max_leg_reach`, :func:`extract_source_foot_positions`)
are pure NumPy with zero JAX / MuJoCo / frax imports at module import time.
:func:`make_no_slip_task` lazily imports ``jax`` and ``frax`` only when called.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from hhtools.core.motion import Motion

__all__ = [
    "SUPPORT_FLAT",
    "SUPPORT_HEEL",
    "SUPPORT_SWING",
    "SUPPORT_TOE",
    "SUPPORT_UNKNOWN",
    "FootContactPlan",
    "FootContactResult",
    "build_foot_contact_plan",
    "contact_weights",
    "detect_foot_contact_modes",
    "detect_foot_contacts",
    "estimate_robot_hip_leg_reach",
    "estimate_robot_max_leg_reach",
    "extract_source_foot_positions",
    "lock_stance_targets",
    "make_no_slip_task",
    "pushoff_speed_gate",
    "r2r_floor_samples",
]

SUPPORT_SWING: int = 0
SUPPORT_HEEL: int = 1
SUPPORT_FLAT: int = 2
SUPPORT_TOE: int = 3
SUPPORT_UNKNOWN: int = 4
_DEFAULT_MIN_STANCE_S = 0.06


@dataclass(frozen=True)
class FootContactResult:
    """Separated foot contact masks preserving ankle-flat vs toe-only support.

    Attributes:
        any_contact: ``(F, 2)`` bool — ankle OR toe in stance (drives ``NoSlipTask``).
        ankle_contact: ``(F, 2)`` bool — ankle itself low and slow (drives ankle XY
            target locking so toe-off pivots never fight a locked ankle target).
        toe_contact: Optional ``(F, 2)`` bool — toe in stance (``None`` on R2R /
            ankle-only inputs).
    """

    any_contact: NDArray[np.bool_]
    ankle_contact: NDArray[np.bool_]
    toe_contact: NDArray[np.bool_] | None = None


@dataclass(frozen=True)
class FootContactPlan:
    """Vectorized foot support classification and continuous normal confidence.

    Attributes:
        any_contact: ``(F, 2)`` bool — effective stance mask after vertical-jump
            gating (always a subset of the input ``any_contact``).
        ankle_contact: ``(F, 2)`` bool — effective ankle-support mask.
        toe_contact: Optional ``(F, 2)`` bool — effective toe-support mask
            (``None`` on ankle-only inputs).
        support_mode: ``(F, 2)`` int32 — per-foot support mode code:
            ``0`` swing, ``1`` heel, ``2`` flat, ``3`` toe, ``4`` unknown.
        normal_confidence: ``(F, 2)`` float64 in ``[0, 1]`` — continuous faded
            normal-support confidence for entry and exit transitions,
            independent of leg-reach attenuation.
        has_toe_signal: Whether toe masks or finite toe positions were available.
    """

    any_contact: NDArray[np.bool_]
    ankle_contact: NDArray[np.bool_]
    toe_contact: NDArray[np.bool_] | None
    support_mode: NDArray[np.int32]
    normal_confidence: NDArray[np.float64]
    has_toe_signal: bool = False


def _quintic_smoothstep(u: NDArray[np.float64] | float) -> NDArray[np.float64] | float:
    t = np.clip(u, 0.0, 1.0)
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def _xy_speed(pos: NDArray[np.float64], fps: float) -> NDArray[np.float64]:
    """Central-difference XY speed ``(F, 2)`` in m/s."""
    n = pos.shape[0]
    if n <= 1:
        return np.zeros((n, pos.shape[1]), dtype=np.float64)
    vel = np.empty_like(pos[:, :, :2], dtype=np.float64)
    vel[0] = (pos[1, :, :2] - pos[0, :, :2]) * fps
    vel[-1] = (pos[-1, :, :2] - pos[-2, :, :2]) * fps
    if n > 2:
        vel[1:-1] = (pos[2:, :, :2] - pos[:-2, :, :2]) * (0.5 * fps)
    speed = np.linalg.norm(vel, axis=-1)
    return np.where(np.isfinite(speed), speed, np.inf)


def _bridge_short_gaps(mask: NDArray[np.bool_], max_gap_frames: int) -> NDArray[np.bool_]:
    """Fill False runs of length ``<= max_gap_frames`` flanked by True on both sides."""
    out = mask.copy()
    n = len(out)
    if max_gap_frames <= 0 or n < 3:
        return out
    i = 0
    while i < n:
        if not out[i]:
            j = i
            while j < n and not out[j]:
                j += 1
            if i > 0 and j < n and (j - i) <= max_gap_frames:
                out[i:j] = True
            i = j
        else:
            i += 1
    return out


def _drop_short_stances(
    mask: NDArray[np.bool_],
    min_stance_frames: int,
    *,
    allow_full_clip_stance: bool = True,
) -> NDArray[np.bool_]:
    """Drop True runs shorter than ``min_stance_frames`` (preserving full-clip slices)."""
    out = mask.copy()
    n = len(out)
    if min_stance_frames <= 1 or n == 0:
        return out
    if allow_full_clip_stance and n < min_stance_frames and bool(np.all(out)):
        return out
    i = 0
    while i < n:
        if out[i]:
            j = i
            while j < n and out[j]:
                j += 1
            if (j - i) < min_stance_frames:
                out[i:j] = False
            i = j
        else:
            i += 1
    return out


def _pooled_ground_z(pos: NDArray[np.float64]) -> float:
    """Robust 5th-percentile Z across both feet so a permanently lifted foot never self-grounds."""
    zs = pos[:, :, 2].ravel()
    finite = zs[np.isfinite(zs)]
    if finite.size == 0:
        return 0.0
    if finite.size < 5:
        return float(np.min(finite))
    return float(np.percentile(finite, 5))


def _resolve_ground_baseline(
    pos: NDArray[np.float64],
    *,
    explicit_ground_z: float | None,
    floor_z: float | None,
    max_above_floor: float,
) -> float:
    """Resolve foot baseline Z while respecting a declared world floor datum.

    When ``floor_z`` is declared (e.g. ``0.0`` after source floor normalization)
    and ``explicit_ground_z`` is omitted, caps the estimated baseline at
    ``floor_z + max_above_floor`` so genuine airborne/flight clips never self-ground.
    """
    if explicit_ground_z is not None:
        return float(explicit_ground_z)
    z_est = _pooled_ground_z(pos)
    if floor_z is not None:
        return min(z_est, float(floor_z) + float(max_above_floor))
    return z_est


def _hysteresis_filter(
    enter_cond: NDArray[np.bool_],
    stay_cond: NDArray[np.bool_],
    *,
    max_gap_frames: int,
    min_stance_frames: int,
) -> NDArray[np.bool_]:
    n = enter_cond.shape[0]
    contacts = np.zeros((n, 2), dtype=bool)
    for side in range(2):
        raw = np.zeros(n, dtype=bool)
        active = False
        for t in range(n):
            active = bool(stay_cond[t, side]) if active else bool(enter_cond[t, side])
            raw[t] = active
        bridged = _bridge_short_gaps(raw, max_gap_frames)
        # Single-frame static poses (n == 1) rely strictly on the height check
        # (velocity is zero); multi-frame clips strictly enforce min_stance_s
        # except when the entire cropped slice stays continuously in stance.
        if n == 1:
            contacts[:, side] = bridged
        else:
            contacts[:, side] = _drop_short_stances(
                bridged, min_stance_frames, allow_full_clip_stance=True
            )
    return contacts


def r2r_floor_samples(
    ankle_pos: NDArray[np.float64], *, sole_depth: float, fps: float
) -> NDArray[np.bool_]:
    """Find sustained source sole heights at the declared, normalized floor.

    A robot can glide without a stationary foot. These samples establish a
    vertical datum only and must never generate a no-slip or plant constraint.
    """
    from hhtools.retarget.clip_ground_snap import FLOOR_TOL_M

    near = np.abs(ankle_pos[..., 2] - sole_depth) <= FLOOR_TOL_M
    return _hysteresis_filter(
        near,
        near,
        max_gap_frames=0,
        min_stance_frames=max(1, math.ceil(_DEFAULT_MIN_STANCE_S * fps - 1e-9)),
    )


def detect_foot_contact_modes(
    ankle_pos: ArrayLike,
    *,
    fps: float,
    toe_pos: ArrayLike | None = None,
    enter_vel: float = 0.15,
    exit_vel: float = 0.25,
    enter_height: float = 0.04,
    exit_height: float = 0.07,
    min_stance_s: float = _DEFAULT_MIN_STANCE_S,
    max_gap_s: float = 0.05,
    ground_z_ankle: float | None = None,
    ground_z_toe: float | None = None,
    floor_z: float | None = None,
    max_ankle_above_floor: float = 0.11,
    max_toe_above_floor: float = 0.04,
) -> FootContactResult:
    """Detect separated ankle-flat, toe, and combined foot stance masks.

    Duration thresholds compare physical durations ``frames / fps`` consistently
    across frame rates:

    * Swing gaps of ``g`` frames are bridged iff ``g / fps <= max_gap_s``
      (``max_gap_frames = floor(max_gap_s * fps + 1e-9)``).
    * Stance runs of ``m`` frames are kept iff ``m / fps >= min_stance_s``
      (``min_stance_frames = ceil(min_stance_s * fps - 1e-9)``), except for an
      explicit single-frame pose (``F == 1``) or a cropped slice that remains
      continuously in stance on every frame.
    """
    safe_fps = float(fps)
    if not math.isfinite(safe_fps) or safe_fps <= 0.0:
        raise ValueError(f"fps must be positive and finite, got {fps!r}")
    if enter_vel < 0.0 or exit_vel < enter_vel:
        raise ValueError("require 0 <= enter_vel <= exit_vel")
    if enter_height < 0.0 or exit_height < enter_height:
        raise ValueError("require 0 <= enter_height <= exit_height")

    ank = np.asarray(ankle_pos, dtype=np.float64)
    if ank.ndim != 3 or ank.shape[1:] != (2, 3):
        raise ValueError(f"ankle_pos must have shape (F, 2, 3), got {ank.shape}")
    n = ank.shape[0]
    if n == 0:
        empty = np.zeros((0, 2), dtype=bool)
        return FootContactResult(
            any_contact=empty,
            ankle_contact=empty.copy(),
            toe_contact=None if toe_pos is None else empty.copy(),
        )

    toe: NDArray[np.float64] | None = None
    eff_max_ankle = float(max_ankle_above_floor)
    if toe_pos is not None:
        toe = np.asarray(toe_pos, dtype=np.float64)
        if toe.shape != ank.shape:
            raise ValueError(f"toe_pos shape {toe.shape} must match ankle_pos {ank.shape}")
        if floor_z is not None and ground_z_ankle is None:
            foot_dz = ank[:, :, 2] - toe[:, :, 2]
            finite_dz = foot_dz[np.isfinite(foot_dz)]
            if finite_dz.size > 0:
                eff_max_ankle = min(
                    eff_max_ankle,
                    float(max_toe_above_floor) + max(0.0, float(np.median(finite_dz))),
                )

    z0_a = _resolve_ground_baseline(
        ank,
        explicit_ground_z=ground_z_ankle,
        floor_z=floor_z,
        max_above_floor=eff_max_ankle,
    )
    h_a = ank[:, :, 2] - z0_a
    v_a = _xy_speed(ank, safe_fps)
    enter_a = (h_a <= enter_height) & (v_a <= enter_vel)
    stay_a = (h_a <= exit_height) & (v_a <= exit_vel)

    max_gap_frames = max(0, int(math.floor(max(0.0, float(max_gap_s)) * safe_fps + 1e-9)))
    min_stance_frames = (
        max(1, int(math.ceil(max(0.0, float(min_stance_s)) * safe_fps - 1e-9)))
        if min_stance_s > 0.0
        else 1
    )

    ankle_contacts = _hysteresis_filter(
        enter_a,
        stay_a,
        max_gap_frames=max_gap_frames,
        min_stance_frames=min_stance_frames,
    )

    if toe is None:
        return FootContactResult(
            any_contact=ankle_contacts,
            ankle_contact=ankle_contacts.copy(),
            toe_contact=None,
        )

    z0_t = _resolve_ground_baseline(
        toe,
        explicit_ground_z=ground_z_toe,
        floor_z=floor_z,
        max_above_floor=max_toe_above_floor,
    )
    h_t = toe[:, :, 2] - z0_t
    v_t = _xy_speed(toe, safe_fps)
    enter_t = (h_t <= enter_height) & (v_t <= enter_vel)
    stay_t = (h_t <= exit_height) & (v_t <= exit_vel)

    toe_contacts = _hysteresis_filter(
        enter_t,
        stay_t,
        max_gap_frames=max_gap_frames,
        min_stance_frames=min_stance_frames,
    )
    any_contacts = _hysteresis_filter(
        enter_a | enter_t,
        stay_a | stay_t,
        max_gap_frames=max_gap_frames,
        min_stance_frames=min_stance_frames,
    )
    return FootContactResult(
        any_contact=any_contacts,
        ankle_contact=ankle_contacts,
        toe_contact=toe_contacts,
    )


def detect_foot_contacts(
    ankle_pos: ArrayLike,
    *,
    fps: float,
    toe_pos: ArrayLike | None = None,
    enter_vel: float = 0.15,
    exit_vel: float = 0.25,
    enter_height: float = 0.04,
    exit_height: float = 0.07,
    min_stance_s: float = _DEFAULT_MIN_STANCE_S,
    max_gap_s: float = 0.05,
    ground_z_ankle: float | None = None,
    ground_z_toe: float | None = None,
    floor_z: float | None = None,
    max_ankle_above_floor: float = 0.11,
    max_toe_above_floor: float = 0.04,
) -> NDArray[np.bool_]:
    """Detect left/right foot stance intervals with enter/exit hysteresis.

    Supports both H2R (``ankle_pos`` + ``toe_pos``) and R2R (ankle-only,
    ``toe_pos=None``). Returns the combined ``any_contact`` mask ``(F, 2)``;
    call :func:`detect_foot_contact_modes` when separated ankle-flat and
    toe-only support masks are needed.
    """
    return detect_foot_contact_modes(
        ankle_pos,
        fps=fps,
        toe_pos=toe_pos,
        enter_vel=enter_vel,
        exit_vel=exit_vel,
        enter_height=enter_height,
        exit_height=exit_height,
        min_stance_s=min_stance_s,
        max_gap_s=max_gap_s,
        ground_z_ankle=ground_z_ankle,
        ground_z_toe=ground_z_toe,
        floor_z=floor_z,
        max_ankle_above_floor=max_ankle_above_floor,
        max_toe_above_floor=max_toe_above_floor,
    ).any_contact


def _contiguous_runs(mask: NDArray[np.bool_]) -> list[tuple[int, int]]:
    """Return inclusive ``[(start, end), ...]`` index pairs for True runs in a 1D mask."""
    runs: list[tuple[int, int]] = []
    n = len(mask)
    i = 0
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            runs.append((i, j - 1))
            i = j
        else:
            i += 1
    return runs


def pushoff_speed_gate(
    ankle_pos: ArrayLike,
    *,
    fps: float,
    toe_pos: ArrayLike | None = None,
    speed_thresh: float = 0.25,
    speed_fade: float = 0.0,
    height_margin: float = 0.03,
    floor_percentile: float = 5.0,
) -> NDArray[np.float64]:
    """Smooth push-off speed gate ``(F, N_feet)`` in ``[0, 1]`` for stance weights.

    For each foot, evaluates the slower point among ankle and (optional) toe
    within ``height_margin`` of the clip's pooled floor percentile (across all
    feet so single-leg hops never misestimate the raised foot's floor). Returns
    ``1.0`` while speed ``<= speed_thresh - speed_fade`` and falls smoothly via
    cubic smoothstep to ``0.0`` at ``speed_thresh``.
    """
    safe_fps = float(fps)
    if not math.isfinite(safe_fps) or safe_fps <= 0.0:
        raise ValueError(f"fps must be positive and finite, got {fps!r}")
    ank = np.asarray(ankle_pos, dtype=np.float64)
    if ank.ndim != 3 or ank.shape[2] != 3 or ank.shape[1] < 1:
        raise ValueError(f"ankle_pos must have shape (F, N_feet, 3), got {ank.shape}")
    n_frames, n_feet, _ = ank.shape
    fade = float(speed_fade)
    if n_frames == 0:
        return np.zeros((0, n_feet), dtype=np.float64)
    if fade <= 0.0 or n_frames <= 1:
        return np.ones((n_frames, n_feet), dtype=np.float64)

    speed = np.full((n_frames, n_feet), np.inf, dtype=np.float64)
    point_sets: list[NDArray[np.float64]] = [ank]
    if toe_pos is not None:
        toe = np.asarray(toe_pos, dtype=np.float64)
        if toe.shape == ank.shape:
            point_sets.append(toe)

    pct = float(np.clip(floor_percentile, 0.0, 100.0))
    hm = float(height_margin)
    for pts in point_sets:
        finite = np.all(np.isfinite(pts), axis=-1)
        if not np.any(finite):
            continue
        # Pool all feet when estimating the clip floor level (matching EMR) so a
        # permanently lifted leg during a single-leg hop is not mistaken for grounded.
        floor_z = float(np.percentile(pts[finite, 2], pct))
        diffs = np.linalg.norm(np.diff(pts, axis=0), axis=-1) * safe_fps
        vel = np.full((n_frames, n_feet), np.inf, dtype=np.float64)
        vel[0] = diffs[0]
        vel[-1] = diffs[-1]
        if n_frames > 2:
            d_prev = diffs[:-1]
            d_next = diffs[1:]
            ok_prev = np.isfinite(d_prev)
            ok_next = np.isfinite(d_next)
            vel[1:-1] = np.where(
                ok_prev & ok_next,
                0.5 * (d_prev + d_next),
                np.where(ok_prev, d_prev, np.where(ok_next, d_next, np.inf)),
            )
        near_floor = finite & (pts[..., 2] < floor_z + hm) & np.isfinite(vel)
        speed = np.minimum(speed, np.where(near_floor, vel, np.inf))

    x = np.clip((float(speed_thresh) - speed) / fade, 0.0, 1.0)
    return (x * x * (3.0 - 2.0 * x)).astype(np.float64, copy=False)


def contact_weights(
    contacts: ArrayLike,
    *,
    fps: float,
    fade_s: float = 0.05,
    gate: ArrayLike | None = None,
) -> NDArray[np.float64]:
    """Smooth cosine fade-in / fade-out weights in ``[0, 1]`` for stance masks.

    Frames outside stance have weight strictly ``0.0``; interior stance frames
    (and clip boundaries that start/end already in stance) have weight ``1.0``;
    internal swing ↔ stance transitions ramp smoothly via
    ``0.5 * (1 - cos(pi * u))``.  When ``gate`` ``(F, N_feet)`` in ``[0, 1]``
    is supplied (e.g. from :func:`pushoff_speed_gate`), each stance interval
    multiplies weights from its peak-gate (slowest) frame onward by ``gate`` so
    a foot accelerating into push-off releases smoothly before lift-off.
    """
    safe_fps = float(fps)
    if not math.isfinite(safe_fps) or safe_fps <= 0.0:
        raise ValueError(f"fps must be positive and finite, got {fps!r}")
    mask = np.asarray(contacts, dtype=bool)
    if mask.ndim != 2 or mask.shape[1] < 1:
        raise ValueError(f"contacts must have shape (F, N_feet) with N_feet >= 1, got {mask.shape}")
    n, n_feet = int(mask.shape[0]), int(mask.shape[1])
    weights = np.zeros((n, n_feet), dtype=np.float64)
    if n == 0:
        return weights

    gate_arr: NDArray[np.float64] | None = None
    if gate is not None:
        gate_raw = np.asarray(gate, dtype=np.float64)
        if gate_raw.shape != (n, n_feet):
            raise ValueError(f"gate must have shape {(n, n_feet)}, got {gate_raw.shape}")
        gate_arr = np.where(np.isfinite(gate_raw), np.clip(gate_raw, 0.0, 1.0), 1.0)

    ramp = max(1, int(round(max(0.0, float(fade_s)) * safe_fps))) if fade_s > 0.0 else 0
    for side in range(n_feet):
        for a, b in _contiguous_runs(mask[:, side]):
            weights[a : b + 1, side] = 1.0
            if gate_arr is not None:
                run_gate = gate_arr[a : b + 1, side]
                k_peak = int(np.argmax(run_gate))
                weights[a + k_peak : b + 1, side] *= run_gate[k_peak:]
            if ramp <= 0:
                continue
            if a > 0:
                end_in = min(b + 1, a + ramp)
                idx = np.arange(end_in - a, dtype=np.float64)
                u = (idx + 0.5) / float(ramp)
                w_in = 0.5 * (1.0 - np.cos(math.pi * np.clip(u, 0.0, 1.0)))
                weights[a:end_in, side] *= w_in
            if b < n - 1:
                start_out = max(a, b - ramp + 1)
                idx = np.arange(b - start_out + 1, dtype=np.float64)
                u = (idx[::-1] + 0.5) / float(ramp)
                w_out = 0.5 * (1.0 - np.cos(math.pi * np.clip(u, 0.0, 1.0)))
                weights[start_out : b + 1, side] *= w_out
    return weights


def _smoothstep_falloff(
    val: NDArray[np.float64],
    soft: float,
    hard: float,
) -> NDArray[np.float64]:
    """Cubic smoothstep falling from ``1.0`` at ``<= soft`` to ``0.0`` at ``>= hard``."""
    span = max(float(hard) - float(soft), 1e-9)
    u = np.where(np.isfinite(val), np.clip((float(hard) - val) / span, 0.0, 1.0), 0.0)
    return (u * u * (3.0 - 2.0 * u)).astype(np.float64, copy=False)


def _point_vertical_kinematics(
    pos: NDArray[np.float64],
    *,
    fps: float,
    explicit_ground_z: float | None,
    floor_z: float | None,
    max_above_floor: float,
) -> tuple[NDArray[np.bool_], NDArray[np.float64], NDArray[np.float64]]:
    """Return ``(finite, height, vertical_score)`` each ``(F, 2)`` in ``[0, 1]``."""
    n = int(pos.shape[0])
    finite = np.all(np.isfinite(pos), axis=-1)
    z0 = _resolve_ground_baseline(
        pos,
        explicit_ground_z=explicit_ground_z,
        floor_z=floor_z,
        max_above_floor=max_above_floor,
    )
    z_safe = np.where(finite, pos[:, :, 2], 0.0)
    height = np.where(finite, z_safe - z0, np.inf)
    s_height = _smoothstep_falloff(height, 0.020, 0.045)

    if n <= 1:
        return finite, height, np.where(finite, s_height, 0.0)

    # Physical-time window (~1/30 s) keeps vertical-speed and ballistic-apex checks
    # consistent across frame rates without amplifying high-fps mocap jitter.
    win = min(n - 1, max(1, int(round(float(fps) / 30.0))))
    idx = np.arange(n, dtype=np.int64)
    prev_idx = np.maximum(idx - win, 0)
    next_idx = np.minimum(idx + win, n - 1)
    dt_prev = np.maximum(idx - prev_idx, 1).astype(np.float64) / float(fps)
    dt_next = np.maximum(next_idx - idx, 1).astype(np.float64) / float(fps)

    vz_prev = np.where(
        (idx > 0)[:, None] & finite & finite[prev_idx],
        (z_safe - z_safe[prev_idx]) / dt_prev[:, None],
        0.0,
    )
    vz_next = np.where(
        (idx < n - 1)[:, None] & finite & finite[next_idx],
        (z_safe[next_idx] - z_safe) / dt_next[:, None],
        0.0,
    )
    # At the boundaries use a second one-sided interval. Duplicating the first
    # difference would treat one noisy sample as sustained vertical motion.
    vz_prev[0] = vz_next[min(win, n - 2)]
    vz_next[-1] = vz_prev[max(1, n - 1 - win)]

    same_sign = (vz_prev * vz_next) > 0.0
    vz_sustained = np.where(same_sign, np.minimum(np.abs(vz_prev), np.abs(vz_next)), 0.0)
    s_vel = _smoothstep_falloff(vz_sustained, 0.15, 0.35)

    # Reject ballistic hop arcs (downward free-fall acceleration above ground) so short
    # vertical jumps whose apices stay under detect_foot_contact_modes' exit_height never latch.
    dt_mid = 0.5 * (dt_prev + dt_next)[:, None]
    a_down = (vz_prev - vz_next) / dt_mid
    is_ballistic = (
        (idx > 0)[:, None]
        & (idx < n - 1)[:, None]
        & (height > 0.015)
        & (a_down >= 5.0)
        & (np.maximum(vz_prev, -vz_next) >= 0.15)
    )
    score = np.where(finite & ~is_ballistic, s_height * s_vel, 0.0)
    return finite, height, score


def build_foot_contact_plan(
    contacts: FootContactResult,
    *,
    fps: float,
    ankle_pos: ArrayLike | None = None,
    toe_pos: ArrayLike | None = None,
    fade_s: float = 0.05,
    ground_z_ankle: float | None = None,
    ground_z_toe: float | None = None,
    floor_z: float | None = None,
    max_ankle_above_floor: float = 0.11,
    max_toe_above_floor: float = 0.04,
) -> FootContactPlan:
    """Build a vectorized foot support mode and normal-confidence plan.

    Derives per-frame ``support_mode`` (``0=swing``, ``1=heel``, ``2=flat``,
    ``3=toe``, ``4=unknown``) and continuous entry/exit ``normal_confidence``
    from ``contacts`` and optional raw source ``ankle_pos`` / ``toe_pos``:

    * Strictly preserves swing (``any_contact == False`` always maps to
      ``SUPPORT_SWING`` with ``0.0`` confidence).
    * Gates out vertical jumps / hops that horizontal-only hysteresis can latch.
    * Uses conservative ``SUPPORT_UNKNOWN`` on ankle-only inputs (never infers
      a flat sole from low ankle velocity alone).
    * Exposes continuous faded normal confidence independent of leg reach.
    """
    safe_fps = float(fps)
    if not math.isfinite(safe_fps) or safe_fps <= 0.0:
        raise ValueError(f"fps must be positive and finite, got {fps!r}")
    if not math.isfinite(float(fade_s)) or float(fade_s) < 0.0:
        raise ValueError(f"fade_s must be finite and >= 0, got {fade_s!r}")
    any_in = np.asarray(contacts.any_contact, dtype=bool)
    ank_raw = np.asarray(contacts.ankle_contact, dtype=bool)
    if any_in.ndim != 2 or any_in.shape[1] != 2:
        raise ValueError(f"any_contact must have shape (F, 2), got {any_in.shape}")
    if ank_raw.shape != any_in.shape:
        raise ValueError(f"ankle_contact shape {ank_raw.shape} must match {any_in.shape}")
    n = int(any_in.shape[0])
    toe_raw = None if contacts.toe_contact is None else np.asarray(contacts.toe_contact, dtype=bool)
    if toe_raw is not None and toe_raw.shape != (n, 2):
        raise ValueError(f"toe_contact shape {toe_raw.shape} must match {(n, 2)}")

    ank = None if ankle_pos is None else np.asarray(ankle_pos, dtype=np.float64)
    if ank is not None and ank.shape != (n, 2, 3):
        raise ValueError(f"ankle_pos must have shape {(n, 2, 3)}, got {ank.shape}")
    toe = None if toe_pos is None else np.asarray(toe_pos, dtype=np.float64)
    if toe is not None and toe.shape != (n, 2, 3):
        raise ValueError(f"toe_pos must have shape {(n, 2, 3)}, got {toe.shape}")

    has_toe_input = (toe_raw is not None) or (toe is not None)
    if n == 0:
        empty_b = np.zeros((0, 2), dtype=bool)
        return FootContactPlan(
            any_contact=empty_b,
            ankle_contact=empty_b.copy(),
            toe_contact=None if not has_toe_input else empty_b.copy(),
            support_mode=np.zeros((0, 2), dtype=np.int32),
            normal_confidence=np.zeros((0, 2), dtype=np.float64),
            has_toe_signal=has_toe_input,
        )

    ank_in = ank_raw & any_in
    toe_in = None if toe_raw is None else (toe_raw & any_in)

    eff_max_ankle = float(max_ankle_above_floor)
    if ank is not None and toe is not None and floor_z is not None and ground_z_ankle is None:
        foot_dz = ank[:, :, 2] - toe[:, :, 2]
        finite_dz = foot_dz[np.isfinite(foot_dz)]
        if finite_dz.size > 0:
            eff_max_ankle = min(
                eff_max_ankle,
                float(max_toe_above_floor) + max(0.0, float(np.median(finite_dz))),
            )

    if ank is not None:
        ank_fin, h_a, s_a = _point_vertical_kinematics(
            ank,
            fps=safe_fps,
            explicit_ground_z=ground_z_ankle,
            floor_z=floor_z,
            max_above_floor=eff_max_ankle,
        )
    else:
        ank_fin = np.zeros((n, 2), dtype=bool)
        h_a = np.zeros((n, 2), dtype=np.float64)
        s_a = np.ones((n, 2), dtype=np.float64)

    if toe is not None:
        toe_fin, h_t, s_t = _point_vertical_kinematics(
            toe,
            fps=safe_fps,
            explicit_ground_z=ground_z_toe,
            floor_z=floor_z,
            max_above_floor=float(max_toe_above_floor),
        )
    else:
        toe_fin = np.zeros((n, 2), dtype=bool)
        h_t = np.zeros((n, 2), dtype=np.float64)
        s_t = np.zeros((n, 2), dtype=np.float64)

    has_toe_signal = bool((toe_in is not None) or (toe is not None and np.any(toe_fin)))

    both_fin = ank_fin & toe_fin
    only_ank_fin = ank_fin & ~toe_fin
    only_toe_fin = ~ank_fin & toe_fin
    foot_v_score = np.where(
        both_fin,
        np.maximum(s_a, s_t),
        np.where(only_ank_fin, s_a, np.where(only_toe_fin, s_t, 1.0)),
    )
    if ank is not None or toe is not None:
        foot_v_score = np.where(ank_fin | toe_fin, foot_v_score, 0.0)
    eff_any = any_in & (foot_v_score > 0.0)

    if toe is not None:
        can_classify_toe = toe_fin & (ank_fin if ank is not None else np.ones((n, 2), dtype=bool))
    elif toe_in is not None:
        can_classify_toe = np.ones((n, 2), dtype=bool)
    else:
        can_classify_toe = np.zeros((n, 2), dtype=bool)

    h_a_safe = np.where(ank_fin, h_a, 0.0)
    h_t_safe = np.where(toe_fin, h_t, 0.0)
    dh = h_t_safe - h_a_safe
    p_th = 0.020  # heel/toe relative elevation in metres
    ank_pitched_up = (dh < -p_th) & (s_t > 0.0) & (h_a_safe > p_th)
    toe_pitched_up = (dh > p_th) & (s_a > 0.0) & (h_t_safe > p_th)

    ank_kin = np.where(
        both_fin,
        (s_a > 0.0) & ~ank_pitched_up,
        np.where(ank_fin, s_a > 0.0, True),
    )
    toe_kin = np.where(
        both_fin,
        (s_t > 0.0) & ~toe_pitched_up,
        np.where(toe_fin, s_t > 0.0, True),
    )

    if toe_in is not None:
        a_prim = ank_in & ank_kin
        t_prim = toe_in & toe_kin
        use_fallback = eff_any & can_classify_toe & ~(a_prim | t_prim) & both_fin
        a_sup = np.where(use_fallback, ank_kin & ~toe_kin, a_prim)
        t_sup = np.where(use_fallback, toe_kin & ~ank_kin, t_prim)
    else:
        a_sup = ank_kin
        t_sup = toe_kin

    classify = eff_any & can_classify_toe
    is_flat = classify & a_sup & t_sup
    is_heel = classify & a_sup & ~t_sup
    is_toe = classify & ~a_sup & t_sup
    is_unknown = eff_any & ~(is_flat | is_heel | is_toe)

    mode = np.full((n, 2), SUPPORT_SWING, dtype=np.int32)
    mode = np.where(is_heel, SUPPORT_HEEL, mode)
    mode = np.where(is_flat, SUPPORT_FLAT, mode)
    mode = np.where(is_toe, SUPPORT_TOE, mode)
    mode = np.where(is_unknown, SUPPORT_UNKNOWN, mode)

    s_a_eff = np.where(ank_fin, s_a, 1.0)
    s_t_eff = np.where(toe_fin, s_t, 1.0)
    kin_conf = np.zeros((n, 2), dtype=np.float64)
    kin_conf = np.where(is_heel, s_a_eff, kin_conf)
    kin_conf = np.where(is_toe, s_t_eff, kin_conf)
    kin_conf = np.where(is_flat, np.maximum(s_a_eff, s_t_eff), kin_conf)
    kin_conf = np.where(is_unknown, foot_v_score, kin_conf)

    w_fade = contact_weights(eff_any, fps=safe_fps, fade_s=float(fade_s))
    normal_confidence = np.where(eff_any, np.clip(w_fade * kin_conf, 0.0, 1.0), 0.0)

    eff_ank = is_heel | is_flat | (is_unknown & ank_in)
    eff_toe = None if not has_toe_input else (is_flat | is_toe)
    return FootContactPlan(
        any_contact=eff_any,
        ankle_contact=eff_ank,
        toe_contact=eff_toe,
        support_mode=mode,
        normal_confidence=normal_confidence,
        has_toe_signal=has_toe_signal,
    )


def extract_source_foot_positions(
    motion: Motion,
    *,
    source_to_canonical: Mapping[str, str] | None = None,
    is_r2r: bool = False,
) -> tuple[NDArray[np.float64] | None, NDArray[np.float64] | None]:
    """Extract ``(ankle_pos, toe_pos)`` each ``(F, 2, 3)`` from a source :class:`Motion`.

    Uses :func:`~hhtools.retarget.frax_backend.arms.resolve_canonical_bone_indices`
    so alias precedence matches ``HumanToRobotScaler`` identically. Returns
    ``(None, None)`` if left/right ankles cannot be resolved. When ``is_r2r=True``,
    ``toe_pos`` is always ``None`` (source robots typically have rigid foot bodies
    without articulated human toes).
    """
    if motion.num_frames == 0:
        return None, None
    from hhtools.retarget.frax_backend.arms import resolve_canonical_bone_indices

    bones = tuple(motion.hierarchy.bone_names)
    canon_to_idx = resolve_canonical_bone_indices(bones, source_to_canonical)
    la = canon_to_idx.get("left_ankle")
    ra = canon_to_idx.get("right_ankle")
    if la is None or ra is None:
        return None, None

    pos = np.asarray(motion.positions, dtype=np.float64)
    ankle_pos = np.stack([pos[:, la, :], pos[:, ra, :]], axis=1)
    if is_r2r:
        return ankle_pos, None

    lt = canon_to_idx.get("left_foot")
    rt = canon_to_idx.get("right_foot")
    if lt is not None and rt is not None and lt != la and rt != ra:
        toe_pos = np.stack([pos[:, lt, :], pos[:, rt, :]], axis=1)
        return ankle_pos, toe_pos
    return ankle_pos, None


def _resolve_link_and_offset(spec: Any) -> tuple[str | None, NDArray[np.float64]]:
    zero = np.zeros(3, dtype=np.float64)
    if isinstance(spec, str):
        return spec, zero
    if isinstance(spec, Mapping):
        val = spec.get("t_body") or spec.get("link") or spec.get("body")
        off_raw = spec.get("t_offset")
        off = zero
        if off_raw is not None:
            arr = np.asarray(off_raw, dtype=np.float64).reshape(-1)
            if arr.size == 3 and np.all(np.isfinite(arr)):
                off = arr
        return (str(val) if val else None), off
    return None, zero


def _estimate_chain_leg_reach(
    robot: Any,
    *,
    stop_at_hip: bool,
) -> tuple[float | None, float | None]:
    import xml.etree.ElementTree as ET
    from pathlib import Path

    from hhtools.retarget.frax_backend._urdf import zero_pose_link_transforms

    preset = getattr(robot, "preset", None)
    urdf_path = getattr(preset, "urdf_path", None) if preset is not None else None
    if urdf_path is None or not Path(urdf_path).is_file():
        return None, None

    ik_map = dict(getattr(preset, "ik_map", None) or {})
    feet = getattr(preset, "feet", None)
    feet_dict = feet if isinstance(feet, dict) else {}

    pelvis_link, _ = _resolve_link_and_offset(ik_map.get("hips") or ik_map.get("pelvis"))
    tree = ET.parse(urdf_path)
    urdf_root = tree.getroot()
    parent_of: dict[str, str] = {}
    for j_el in urdf_root.findall("joint"):
        p_el, c_el = j_el.find("parent"), j_el.find("child")
        if p_el is not None and c_el is not None:
            p_name, c_name = p_el.get("link"), c_el.get("link")
            if p_name and c_name:
                parent_of[c_name] = p_name
    zero_tfs = zero_pose_link_transforms(urdf_root)

    reaches: list[float | None] = []
    for side in ("left", "right"):
        ankle_link, ankle_t_offset = _resolve_link_and_offset(ik_map.get(f"{side}_ankle"))
        if not ankle_link:
            ankle_link, ankle_t_offset = _resolve_link_and_offset(
                feet_dict.get(f"{side}_contact_link")
            )
        if not ankle_link or ankle_link not in zero_tfs:
            reaches.append(None)
            continue

        stop_link = pelvis_link
        if stop_at_hip:
            hip_link, _ = _resolve_link_and_offset(ik_map.get(f"{side}_hip"))
            if hip_link and hip_link in zero_tfs:
                stop_link = hip_link

        chain = [ankle_link]
        cur = ankle_link
        for _ in range(128):
            if stop_link and cur == stop_link:
                break
            par = parent_of.get(cur)
            if par is None or par in chain:
                break
            chain.append(par)
            cur = par
        if len(chain) < 2:
            reaches.append(None)
            continue
        # If stop_at_hip was requested but the hip link was not an ancestor of ankle,
        # avoid silently returning a pelvis-rooted reach as a hip reach.
        if stop_at_hip and stop_link != pelvis_link and chain[-1] != stop_link:
            reaches.append(None)
            continue
        total = 0.0
        for child, parent in zip(chain[:-1], chain[1:], strict=True):
            if child in zero_tfs and parent in zero_tfs:
                total += float(np.linalg.norm(zero_tfs[child][:3, 3] - zero_tfs[parent][:3, 3]))
        total += float(np.linalg.norm(ankle_t_offset))
        reaches.append(total if math.isfinite(total) and total > 0.05 else None)
    return reaches[0], reaches[1]


def estimate_robot_max_leg_reach(robot: Any) -> tuple[float | None, float | None]:
    """Kinematic upper bound on pelvis-to-ankle-target reach ``(left, right)`` in metres."""
    return _estimate_chain_leg_reach(robot, stop_at_hip=False)


def estimate_robot_hip_leg_reach(robot: Any) -> tuple[float | None, float | None]:
    """Kinematic upper bound on hip-to-ankle-target reach ``(left, right)`` in metres.

    Excludes the rigid lateral pelvis-to-hip offset so reach attenuation checks
    the true hip-centered spherical leg workspace (including any ankle ``t_offset``).
    """
    return _estimate_chain_leg_reach(robot, stop_at_hip=True)


def lock_stance_targets(
    targets: ArrayLike,
    *,
    foot_indices: tuple[int | None, int | None],
    pelvis_index: int | None,
    contacts: ArrayLike,
    fps: float,
    max_leg_reach: float | tuple[float | None, float | None] | None = None,
    hip_indices: tuple[int | None, int | None] | None = None,
    hip_leg_reach: float | tuple[float | None, float | None] | None = None,
    blend_s: float = 0.12,
    strength: float = 1.0,
    reach_soft_ratio: float = 0.92,
    reach_hard_ratio: float = 1.00,
    gate: ArrayLike | None = None,
    return_reach_weights: bool = False,
) -> NDArray[np.float64] | tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Anchor stance-foot target XY with C^2 quintic blending and leg-reach attenuation.

    For each contiguous stance interval ``[a, b]``, blends the foot target's XY
    toward the interval median XY using a product of C^2 quintic smoothsteps
    (strictly C^2 even on short internal windows where fade-in and fade-out
    overlap). Whenever anchoring would place the foot beyond the leg's kinematic
    workspace (preferring the hip-centered reach when ``hip_indices`` and
    ``hip_leg_reach`` are available, falling back to ``pelvis_index`` +
    ``max_leg_reach``), the lock weight decays smoothly to ``0``.

    When ``return_reach_weights=True``, returns ``(locked_targets, reach_weights)``
    where ``reach_weights`` has shape ``(F, 2)`` in ``[0, 1]`` so ``NoSlipTask``
    releases over-stretched feet in lockstep with target locking.

    Never mutates ``targets``.
    """
    safe_fps = float(fps)
    if not math.isfinite(safe_fps) or safe_fps <= 0.0:
        raise ValueError(f"fps must be positive and finite, got {fps!r}")
    if reach_soft_ratio <= 0.0 or reach_hard_ratio <= reach_soft_ratio:
        raise ValueError("require 0 < reach_soft_ratio < reach_hard_ratio")

    out = np.array(targets, dtype=np.float64, copy=True)
    if out.ndim != 3 or out.shape[2] < 3:
        raise ValueError(f"targets must have shape (F, M, >=3), got {out.shape}")
    n = out.shape[0]
    mask = np.asarray(contacts, dtype=bool)
    if mask.shape != (n, 2):
        raise ValueError(f"contacts shape {mask.shape} must be ({n}, 2)")
    reach_out = np.ones((n, 2), dtype=np.float64)
    if n == 0 or strength <= 0.0:
        return (out, reach_out) if return_reach_weights else out

    if isinstance(max_leg_reach, tuple):
        pelvis_reach_pair: tuple[float | None, float | None] = max_leg_reach
    else:
        pelvis_reach_pair = (max_leg_reach, max_leg_reach)

    if isinstance(hip_leg_reach, tuple):
        hip_reach_pair: tuple[float | None, float | None] = hip_leg_reach
    else:
        hip_reach_pair = (hip_leg_reach, hip_leg_reach)

    ramp = max(1, int(round(max(0.0, float(blend_s)) * safe_fps))) if blend_s > 0.0 else 0
    clamped_strength = min(max(float(strength), 0.0), 1.0)
    gate_arr: NDArray[np.float64] | None = None
    if gate is not None:
        gate_raw = np.asarray(gate, dtype=np.float64)
        if gate_raw.shape != (n, 2):
            raise ValueError(f"gate shape {gate_raw.shape} must be ({n}, 2)")
        gate_arr = np.where(np.isfinite(gate_raw), np.clip(gate_raw, 0.0, 1.0), 1.0)

    for side in range(2):
        fi = foot_indices[side]
        if fi is None or not (0 <= fi < out.shape[1]):
            continue

        # Prefer side's hip-centered kinematic workspace when both hip target and reach exist.
        hi = hip_indices[side] if hip_indices is not None else None
        h_r = hip_reach_pair[side]
        p_r = pelvis_reach_pair[side]
        if (
            hi is not None
            and 0 <= hi < out.shape[1]
            and h_r is not None
            and math.isfinite(float(h_r))
            and float(h_r) > 0.0
        ):
            anchor_ref_idx: int | None = hi
            max_r: float | None = float(h_r)
        elif (
            pelvis_index is not None
            and 0 <= pelvis_index < out.shape[1]
            and p_r is not None
            and math.isfinite(float(p_r))
            and float(p_r) > 0.0
        ):
            anchor_ref_idx = pelvis_index
            max_r = float(p_r)
        else:
            anchor_ref_idx = None
            max_r = None

        check_reach = anchor_ref_idx is not None and max_r is not None
        soft_r = (
            float(reach_soft_ratio) * float(max_r) if check_reach and max_r is not None else 0.0
        )
        hard_r = (
            float(reach_hard_ratio) * float(max_r) if check_reach and max_r is not None else 0.0
        )

        for a, b in _contiguous_runs(mask[:, side]):
            seg_xy = out[a : b + 1, fi, :2]
            finite_xy = np.all(np.isfinite(seg_xy), axis=1)
            if not np.any(finite_xy):
                reach_out[a : b + 1, side] = 0.0
                continue
            anchor_xy = np.median(seg_xy[finite_xy], axis=0)
            seg_len = b - a + 1
            w_env = np.ones(seg_len, dtype=np.float64)
            if gate_arr is not None:
                run_gate = gate_arr[a : b + 1, side]
                k_peak = int(np.argmax(run_gate))
                w_env[k_peak:] *= run_gate[k_peak:]
            if ramp > 0:
                if a > 0:
                    k = min(seg_len, ramp)
                    u_in = (np.arange(k, dtype=np.float64) + 1.0) / float(ramp + 1)
                    w_env[:k] *= np.asarray(_quintic_smoothstep(u_in), dtype=np.float64)
                if b < n - 1:
                    k = min(seg_len, ramp)
                    u_out = (np.arange(k, dtype=np.float64)[::-1] + 1.0) / float(ramp + 1)
                    w_env[seg_len - k :] *= np.asarray(_quintic_smoothstep(u_out), dtype=np.float64)

            w_reach = np.ones(seg_len, dtype=np.float64)
            if check_reach and anchor_ref_idx is not None:
                p_ref = out[a : b + 1, anchor_ref_idx, :3]
                p_anchor = np.empty((seg_len, 3), dtype=np.float64)
                p_anchor[:, :2] = anchor_xy[None, :]
                p_anchor[:, 2] = out[a : b + 1, fi, 2]
                dist = np.linalg.norm(p_ref - p_anchor, axis=1)
                valid_dist = np.isfinite(dist)
                t_reach = np.where(valid_dist, (dist - soft_r) / max(hard_r - soft_r, 1e-9), 1.0)
                w_reach = np.where(
                    valid_dist,
                    1.0 - np.asarray(_quintic_smoothstep(t_reach), dtype=np.float64),
                    0.0,
                )
            w_reach = np.where(finite_xy, w_reach, 0.0)
            reach_out[a : b + 1, side] = w_reach

            w = np.clip(clamped_strength * w_env * w_reach, 0.0, 1.0)[:, None]
            # Blend finite samples only so a single NaN sample never poisons neighbors
            # (and avoids IEEE 0.0 * NaN = NaN on invalid frames).
            blended = (1.0 - w) * np.where(finite_xy[:, None], seg_xy, anchor_xy[None, :]) + (
                w * anchor_xy[None, :]
            )
            out[a : b + 1, fi, :2] = np.where(finite_xy[:, None], blended, seg_xy)
    return (out, reach_out) if return_reach_weights else out


_NO_SLIP_TASK_CLS: Any = None


def _get_no_slip_task_cls() -> Any:
    global _NO_SLIP_TASK_CLS  # noqa: PLW0603 - single JAX pytree static class registration
    if _NO_SLIP_TASK_CLS is not None:
        return _NO_SLIP_TASK_CLS

    from hhtools.retarget.frax_backend._jax_env import import_frax

    import_frax()
    import jax
    import jax.numpy as jnp
    from frax.ik import Task
    from frax.utils.spatial_utils import point_jacobians

    @jax.tree_util.register_static
    class NoSlipTask(Task):
        """Contact-centroid horizontal zero-velocity task + optional soft floor planting.

        For each foot ``f`` with support points ``{(j_{f,k}, p_{f,k})}``, forms
        height-localized Boltzmann contact weights
        ``p_k = softmax(-(z_{f,k} - z_min_f) / sigma)`` and penalizes the
        contact-centroid horizontal velocity ``sum_k p_k J_{f,k,xy} v`` with
        row weight ``weight * sqrt(c_f)`` (so ``c_f`` enters linearly in the
        squared QP objective). Pure rotation/pivoting about the contact patch or
        toe produces zero centroid velocity and is freely permitted, while
        horizontal sliding is suppressed.

        When ``plant_weight > 0``, adds one vertical soft-plant row per foot
        pulling floating stance feet gently down toward ``floor_z`` (never
        pushing below ``floor_z`` so it never fights :class:`PointFloorConstraint`).
        """

        def __init__(
            self,
            robot: Any,
            feet_joint_idx: tuple[NDArray[np.int64], ...],
            feet_points: tuple[NDArray[np.float64], ...],
            *,
            weight: float,
            plant_weight: float = 0.0,
            gain_plant: float = 10.0,
            sigma: float = 0.015,
            floor_z: float = 0.0,
            contact_key: str = "contact_w",
            plant_key: str | None = "plant_w",
            side_indices: tuple[int, ...] | None = None,
            terrain_key: str | None = None,
            floor_z_key: str | None = None,
        ) -> None:
            self.robot = robot
            self.n_feet = len(feet_joint_idx)
            counts = [len(j) for j in feet_joint_idx]
            if self.n_feet == 0 or any(c == 0 for c in counts):
                raise ValueError("NoSlipTask requires at least one support point per foot")
            self.side_indices = (
                tuple(range(self.n_feet))
                if side_indices is None
                else tuple(int(s) for s in side_indices)
            )
            if len(self.side_indices) != self.n_feet:
                raise ValueError("side_indices length must match feet_joint_idx")
            self.joint_idx = np.concatenate(feet_joint_idx).astype(np.int64)
            self.points = np.vstack(feet_points).astype(np.float64)
            slices: list[tuple[int, int]] = []
            off = 0
            for c in counts:
                slices.append((off, off + c))
                off += c
            self.slices = tuple(slices)
            self.weight = float(weight)
            self.plant_weight = float(plant_weight)
            self.gain = float(gain_plant)
            self.sigma = float(sigma)
            self.floor_z = float(floor_z)
            self.contact_key = str(contact_key)
            self.plant_key = None if plant_key is None else str(plant_key)
            self.terrain_key = None if terrain_key is None else str(terrain_key)
            self.floor_z_key = None if floor_z_key is None else str(floor_z_key)
            self.use_plant = self.plant_weight > 0.0
            self.num_rows = self.n_feet * (3 if self.use_plant else 2)

        def linearize_with_fk(self, joint_tfs: Any, jv: Any, jw: Any, ref: Any):
            dtype = joint_tfs.dtype
            tfs = joint_tfs[self.joint_idx]
            r = jnp.einsum("kab,kb->ka", tfs[:, :3, :3], self.points)
            world_pts = tfs[:, :3, 3] + r
            z = world_pts[:, 2]
            jac = point_jacobians(jv[self.joint_idx], jw[self.joint_idx], r)

            # On terrain, localize contact and soft-plant relative to local column height H(x, y).
            use_terrain = (
                self.terrain_key is not None
                and isinstance(ref, Mapping)
                and self.terrain_key in ref
            )
            if use_terrain:
                terr = ref[self.terrain_key]
                heights = jnp.asarray(terr["heights"], dtype=dtype)
                origin = jnp.asarray(terr["origin"], dtype=dtype)
                inv_dx = jnp.asarray(terr["inv_dx"], dtype=dtype)
                base_floor = jnp.asarray(terr["floor_z"], dtype=dtype)
                f_xy = (world_pts[:, :2] - origin[None, :]) * inv_dx
                shape = jnp.asarray(heights.shape)
                on_grid = jnp.all((f_xy >= -0.5) & (f_xy <= shape - 0.5), axis=-1)
                idx_xy = jnp.clip(jnp.round(f_xy), 0, shape - 1).astype(jnp.int32)
                z_support = jnp.where(on_grid, heights[idx_xy[:, 0], idx_xy[:, 1]], base_floor)
                z_rel = z - z_support
            else:
                z_rel = z

            use_per_foot_floor = (
                (not use_terrain)
                and self.floor_z_key is not None
                and isinstance(ref, Mapping)
                and self.floor_z_key in ref
            )
            floor_z_arr = (
                jnp.asarray(ref[self.floor_z_key], dtype=dtype) if use_per_foot_floor else None
            )

            c_xy = jnp.asarray(ref[self.contact_key], dtype=dtype)
            if self.plant_key is not None and isinstance(ref, Mapping) and self.plant_key in ref:
                c_z = jnp.asarray(ref[self.plant_key], dtype=dtype)
            else:
                c_z = c_xy

            j_rows = []
            v_rows = []
            w_rows = []
            zero2 = jnp.zeros((2,), dtype=dtype)
            for f, (s0, s1) in enumerate(self.slices):
                col = self.side_indices[f]
                z_f = z_rel[s0:s1]
                jac_f = jac[s0:s1]
                p_k = jax.nn.softmax(-(z_f - jnp.min(z_f)) / self.sigma)
                j_xy = jnp.einsum("k,kdv->dv", p_k, jac_f[:, :2, :])
                w_xy = self.weight * jnp.sqrt(jnp.maximum(c_xy[col], 0.0))
                j_rows.append(j_xy)
                v_rows.append(zero2)
                w_rows.append(jnp.stack([w_xy, w_xy]))
                if self.use_plant:
                    # Use actual lowest-point clearance above local support (H(x,y) + floor_z
                    # on terrain, or flat floor_z) so a touching foot gets ZERO downward plant.
                    z_min_f = jnp.min(z_f)
                    fz_target = floor_z_arr[col] if floor_z_arr is not None else self.floor_z
                    clearance = jnp.maximum(z_min_f - fz_target, 0.0)
                    sigma_plant = min(self.sigma, 0.003)
                    p_plant = jax.nn.softmax(-(z_f - z_min_f) / sigma_plant)
                    j_z = jnp.einsum("k,kv->v", p_plant, jac_f[:, 2, :])[None, :]
                    v_z = jnp.array([-self.gain * clearance], dtype=dtype)
                    plant_gate = jnp.clip(clearance / 0.002, 0.0, 1.0)
                    w_z = jnp.array(
                        [self.plant_weight * plant_gate * jnp.sqrt(jnp.maximum(c_z[col], 0.0))],
                        dtype=dtype,
                    )
                    j_rows.append(j_z)
                    v_rows.append(v_z)
                    w_rows.append(w_z)

            return (
                jnp.concatenate(j_rows, axis=0),
                jnp.concatenate(v_rows, axis=0),
                jnp.concatenate(w_rows, axis=0),
            )

        def linearize(self, q: Any, ref: Any):
            joint_tfs = self.robot.joint_to_world_transforms(q)
            jv, jw = self.robot._joint_jacobians(joint_tfs)
            return self.linearize_with_fk(joint_tfs, jv, jw, ref)

    _NO_SLIP_TASK_CLS = NoSlipTask
    return _NO_SLIP_TASK_CLS


def make_no_slip_task(
    robot: Any,
    feet_support: Sequence[tuple[ArrayLike, ArrayLike]],
    *,
    weight: float,
    plant_weight: float = 0.0,
    gain_plant: float = 10.0,
    sigma: float = 0.015,
    floor_z: float = 0.0,
    contact_key: str = "contact_w",
    plant_key: str | None = "plant_w",
    side_indices: tuple[int, ...] | None = None,
    terrain_key: str | None = None,
    floor_z_key: str | None = None,
) -> Any:
    """Lazily construct a ``NoSlipTask`` (contact-centroid XY + optional soft Z planting).

    Args:
        robot: ``frax.Robot`` instance.
        feet_support: Sequence (one per foot, typically ``[left, right]``) of
            ``(joint_idx_1d, points_Px3)`` in ``frax`` joint frames.
        weight: Absolute no-slip task weight (scaled by ``s_w / s_ref`` per Invariant 1).
        plant_weight: Optional absolute soft floor-planting weight (scaled by ``s_w / s_ref``).
        gain_plant: Soft-plant velocity gain (1/s, typically ``cbf_gain_dt_cap * fps``).
        sigma: Height softmax temperature (m, default ``0.015``).
        floor_z: Floor plane height (m, matching ``floor_margin``).
        contact_key: Reference dict key for per-foot XY no-slip weights ``(n_feet,)``.
        plant_key: Optional reference dict key for per-foot Z soft-plant weights ``(n_feet,)``.
    """
    if not math.isfinite(float(weight)) or float(weight) < 0.0:
        raise ValueError(f"weight must be finite and >= 0, got {weight!r}")
    if not math.isfinite(float(plant_weight)) or float(plant_weight) < 0.0:
        raise ValueError(f"plant_weight must be finite and >= 0, got {plant_weight!r}")
    if not math.isfinite(float(gain_plant)) or float(gain_plant) <= 0.0:
        raise ValueError(f"gain_plant must be positive and finite, got {gain_plant!r}")
    if not math.isfinite(float(sigma)) or float(sigma) <= 0.0:
        raise ValueError(f"sigma must be positive and finite, got {sigma!r}")

    j_list: list[NDArray[np.int64]] = []
    p_list: list[NDArray[np.float64]] = []
    for j_idx, pts in feet_support:
        ja = np.asarray(j_idx, dtype=np.int64).reshape(-1)
        pa = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
        if len(ja) != len(pa) or len(pa) == 0:
            raise ValueError(
                "each foot in feet_support needs matching non-empty (joint_idx, points)"
            )
        j_list.append(ja)
        p_list.append(pa)

    cls = _get_no_slip_task_cls()
    return cls(
        robot,
        tuple(j_list),
        tuple(p_list),
        weight=float(weight),
        plant_weight=float(plant_weight),
        gain_plant=float(gain_plant),
        sigma=float(sigma),
        floor_z=float(floor_z),
        contact_key=contact_key,
        plant_key=plant_key,
        side_indices=side_indices,
        terrain_key=terrain_key,
        floor_z_key=floor_z_key,
    )
