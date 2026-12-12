"""Phase 6C local 21-frame B-spline SQP pop repair for flat-ground FRAX trajectories.

Upstream algorithmic lineage:
    Adapted from EMR v0.2.0 ``window_repair.py`` (Apache-2.0,
    Beat-in-our-hearts/EMR), preserving the local B-spline SQP formulation,
    non-degradation guard, and two-stage causality-free offline repair while
    reusing HHTools' own FRAX solver tasks, offset-aware Jacobians, capped
    constraints, Semantic-B step limits, and physical-unit fps normalization
    (``m/s^3`` and ``deg/s^3`` invariant across 30/60/120 Hz).

This module has ZERO heavy top-level imports (no ``jax``, ``frax``,
``elastiqp``, or ``scipy`` at import time); all JAX/SciPy imports occur
lazily inside the kernel builders and execution entry points.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

_log = logging.getLogger(__name__)

# Physical-unit pop thresholds equivalent to EMR's 50 mm / 10 deg per frame^3 at 30 Hz:
#   0.05 m * 30^3 = 1350.0 m/s^3
#   10.0 deg * 30^3 = 270000.0 deg/s^3
DEFAULT_DETECT_MPS3 = 1350.0
DEFAULT_DETECT_DEG_PER_S3 = 270_000.0
GUARD_TOL = 1e-4  # 0.1 mm / 0.1 mrad non-degradation tolerance
JERK_TOL = 1e-4  # require strict peak link-jerk reduction
STABLE_SUPPORT_CONF = 0.95  # minimum support confidence for active stance bounds
SUPPORT_GAP_TOL = 2e-4  # 0.2 mm numerical tolerance on per-foot positive gap outside band
SUPPORT_SLIP_TOL_MPS = 0.005  # 5 mm/s physical tolerance on added same-material-point slip
SUPPORT_JOINT_JERK_REL_TOL = 0.02  # 2% relative non-regression tolerance on joint-space jerk
SUPPORT_JOINT_JERK_ABS_TOL = 20.0  # rad/s^3 noise floor for near-static joint trajectories
_MAX_WINDOW_SUPPORT_SLIP_PAIRS = 40  # cap (step, foot) octagon blocks per window
_SUPPORT_TAN_COST_WEIGHT = 10.0  # smooth tangential velocity fidelity weight (dimensionless)
_MAX_KERNELS_PER_SOLVER = 8
_MAX_SQP_PROGRAMS = 16


@dataclass(frozen=True)
class WindowRepairSettings:
    """Configuration for local 21-frame B-spline SQP pop repair.

    Detection thresholds are expressed in physical units (``m/s^3`` and
    ``deg/s^3``) so 30 / 60 / 120 Hz trajectories trigger on identical
    physical acceleration spikes rather than frame-rate-dependent deltas.
    """

    causes: str = "constraint"  # "constraint" (near active constraint) or "all"
    detect_mps3: float = DEFAULT_DETECT_MPS3
    detect_deg_per_s3: float = DEFAULT_DETECT_DEG_PER_S3
    detect_ratio: float = 3.0  # robot link jerk must exceed detect_ratio * target neighborhood
    near_mm: float = 5.0  # constraint-activity proximity band (mm)
    half_window: int = 10  # 2*half_window + 1 = 21 free frames
    lead: int = 10  # frames placed before the cluster center
    context: int = 2  # fixed boundary frames on each side
    knot_spacing: int = 2  # cubic B-spline knot stride (frames)
    smooth_start: int = 7  # Savitzky-Golay warm-start width (0 disables)
    accel_weight: float = 2.0
    jerk_weight: float = 6.0
    step_weight: float = 0.05
    penalty: float = 1e4
    iterations: int = 3  # SQP iterations per window
    floor_rows: int = 6  # per-frame foot/body floor rows
    sc_rows: int = 12  # per-frame capsule/sphere self-collision rows
    limit_rows: int = 16  # per-frame joint limit rows
    window_floor_rows: int = 136
    window_sc_rows: int = 48
    window_limit_rows: int = 64
    window_speed_rows: int = 32
    qp_margin_mm: float = 1.0  # linearization safety inset on SC / floor rows
    qp_ruiz: bool = False
    qp_eps: float = 1e-6
    qp_max_iter: int = 0  # 0 uses elastiqp backend default
    max_rounds: int = 4
    batch: int = 1  # windows solved per vmap call (1 compiles once)
    joints: int = 12  # actuated DOFs optimized per window alongside floating base
    sc_pairs: int = 24  # closest capsule pairs over window included in SQP
    fps_ref_scale: float = 1.0  # physical fps/30 derivative scale (1.0 at <=35 Hz)
    weak_support: bool = False  # include fading stance in normal gap rows
    lazy_qp: bool = False  # keep the fallback branch lazy in a singleton batch
    ankle_jerk_weight: float = 0.0
    # Each mapped ankle is (source side, owning joint, link origin in joint frame).
    ankle_frames: tuple[tuple[int, int, tuple[float, ...]], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.weak_support, bool):
            raise ValueError("weak_support must be a boolean")
        if not isinstance(self.lazy_qp, bool):
            raise ValueError("lazy_qp must be a boolean")
        if not math.isfinite(self.ankle_jerk_weight) or self.ankle_jerk_weight < 0:
            raise ValueError("ankle_jerk_weight must be finite and nonnegative")
        if self.causes not in ("constraint", "all"):
            raise ValueError(f"causes must be 'constraint' or 'all', got {self.causes!r}")
        if self.lead > 2 * self.half_window:
            raise ValueError("lead must be at most 2 * half_window")
        if self.half_window < 2 or self.context < 2 or self.knot_spacing < 1 or self.iterations < 1:
            raise ValueError(
                "half_window >= 2, context >= 2, knot_spacing >= 1 and iterations >= 1 are required"
            )
        for name, val in (
            ("detect_mps3", self.detect_mps3),
            ("detect_deg_per_s3", self.detect_deg_per_s3),
            ("detect_ratio", self.detect_ratio),
        ):
            fv = float(val)
            if not math.isfinite(fv) or fv <= 0.0:
                raise ValueError(f"{name} must be positive and finite, got {val!r}")


def _kernel_settings_key(s: WindowRepairSettings) -> tuple[Any, ...]:
    """Cache key containing ONLY fields that affect ``_WindowRepairKernels`` / compiled SQP.

    Detector-only settings (``causes``, ``detect_mps3``, ``detect_deg_per_s3``,
    ``detect_ratio``, ``near_mm``, ``half_window``, ``lead``, ``smooth_start``,
    ``max_rounds``) are intentionally excluded so changing detection thresholds
    reuses the existing kernel and compiled executables without cache bloat.
    """
    return (
        int(s.context),
        int(s.knot_spacing),
        float(s.accel_weight),
        float(s.jerk_weight),
        float(s.step_weight),
        float(s.penalty),
        int(s.iterations),
        int(s.floor_rows),
        int(s.sc_rows),
        int(s.limit_rows),
        int(s.window_floor_rows),
        int(s.window_sc_rows),
        int(s.window_limit_rows),
        int(s.window_speed_rows),
        float(s.qp_margin_mm),
        bool(s.qp_ruiz),
        float(s.qp_eps),
        int(s.qp_max_iter),
        int(s.batch),
        int(s.joints),
        int(s.sc_pairs),
        round(float(s.fps_ref_scale), 6),
        s.weak_support,
        s.lazy_qp,
        s.ankle_jerk_weight,
        s.ankle_frames,
    )


def _physical_settings_for_fps(s: WindowRepairSettings, fps: float) -> WindowRepairSettings:
    """Scale frame-unit window & knot counts to physical time for high-fps clips (> 35 Hz).

    At 30 Hz (``fps <= 35``), returns ``s`` verbatim. Above 35 Hz, scales ``half_window``,
    ``lead``, ``knot_spacing``, and ``smooth_start`` proportionally to ``fps / 30`` (capped
    so B-spline knot count ``K_b`` stays bounded and compile/solve time stays constant) and
    records ``fps_ref_scale = fps / 30`` for physical-unit ``d2``/``d3`` derivative weighting.
    """
    fps_f = float(fps)
    if fps_f <= 35.0 or float(s.fps_ref_scale) != 1.0:
        return s
    r = fps_f / 30.0
    # Scale window & knot stride together so K_b (~2*half_window/knot_spacing) stays ~11 knots.
    r_win = min(r, 8.0)
    hw = max(int(s.half_window), int(round(int(s.half_window) * r_win)))
    lead = min(2 * hw, max(int(s.lead), int(round(int(s.lead) * r_win))))
    ks = max(int(s.knot_spacing), int(round(int(s.knot_spacing) * r_win)))
    ctx = max(int(s.context), 3)
    sm = int(s.smooth_start)
    if sm > 0:
        sm = max(sm, int(round(sm * r_win)))
        if sm % 2 == 0:
            sm += 1
    return WindowRepairSettings(
        causes=s.causes,
        detect_mps3=s.detect_mps3,
        detect_deg_per_s3=s.detect_deg_per_s3,
        detect_ratio=s.detect_ratio,
        near_mm=s.near_mm,
        half_window=hw,
        lead=lead,
        context=ctx,
        knot_spacing=ks,
        smooth_start=sm,
        accel_weight=s.accel_weight,
        jerk_weight=s.jerk_weight,
        step_weight=s.step_weight,
        penalty=s.penalty,
        iterations=s.iterations,
        floor_rows=s.floor_rows,
        sc_rows=s.sc_rows,
        limit_rows=s.limit_rows,
        window_floor_rows=s.window_floor_rows,
        window_sc_rows=s.window_sc_rows,
        window_limit_rows=s.window_limit_rows,
        window_speed_rows=s.window_speed_rows,
        qp_margin_mm=s.qp_margin_mm,
        qp_ruiz=s.qp_ruiz,
        qp_eps=s.qp_eps,
        qp_max_iter=s.qp_max_iter,
        max_rounds=s.max_rounds,
        batch=s.batch,
        joints=s.joints,
        sc_pairs=s.sc_pairs,
        fps_ref_scale=r,
        weak_support=s.weak_support,
        lazy_qp=s.lazy_qp,
        ankle_jerk_weight=s.ankle_jerk_weight,
        ankle_frames=s.ankle_frames,
    )


def bspline_basis(n: int, spacing: int) -> NDArray[np.float64]:
    """``(n, K)`` uniform cubic B-spline basis clamped at both free endpoints.

    For ``n >= 5``, every basis function vanishes identically at ``t = 0, 1``
    and ``t = n - 2, n - 1`` so both endpoint values AND endpoint first-step
    velocities (``x[0] == 0``, ``x[1] - x[0] == 0``, ``x[-1] == 0``,
    ``x[-1] - x[-2] == 0``) remain strictly clamped to zero.
    """

    def _b3(u: NDArray[np.float64]) -> NDArray[np.float64]:
        au = np.abs(u)
        return np.where(
            au < 1.0,
            2.0 / 3.0 - au * au + 0.5 * au * au * au,
            np.where(au < 2.0, ((2.0 - au) ** 3) / 6.0, 0.0),
        )

    t = np.arange(n, dtype=np.float64)
    if n < 3:
        return np.zeros((n, 1), dtype=np.float64)
    if n >= 5:
        first, last = 1.0, float(n - 2)
    else:
        first, last = 0.0, float(n - 1)
    lo_k = first + 2.0 * spacing
    hi_k = last - 2.0 * spacing
    if lo_k <= hi_k + 1e-9:
        knots = np.arange(lo_k, hi_k + 1e-9, float(spacing), dtype=np.float64)
        eff_spacing = float(spacing)
    else:
        knots = np.array([0.5 * (n - 1)], dtype=np.float64)
        eff_spacing = max(1e-6, 0.25 * (last - first))
    return _b3((t[:, None] - knots[None, :]) / eff_spacing)


def _rot_log(r: NDArray[np.float64]) -> NDArray[np.float64]:
    """Exact axis-angle rotation vectors of rotation matrices ``(..., 3, 3)``.

    Includes a numerically stable near-``pi`` branch so exact half-turns such
    as ``diag(-1, -1, 1)`` recover the true ``pi`` rotation vector instead of
    collapsing to zero when ``R - R^T == 0``.
    """
    r = np.asarray(r, dtype=np.float64)
    v = np.stack(
        [
            r[..., 2, 1] - r[..., 1, 2],
            r[..., 0, 2] - r[..., 2, 0],
            r[..., 1, 0] - r[..., 0, 1],
        ],
        axis=-1,
    )
    tr = r[..., 0, 0] + r[..., 1, 1] + r[..., 2, 2]
    sin2 = np.linalg.norm(v, axis=-1)
    ang = np.arctan2(sin2, tr - 1.0)  # in [0, pi]

    near_zero = ang < 1e-6
    near_pi = (tr < -1.0 + 1e-5) & (sin2 < 1e-5)
    normal_scale = np.where(near_zero, 0.5, ang / np.maximum(sin2, 1e-300))
    out = v * normal_scale[..., None]

    if np.any(near_pi):
        # At theta == pi, 0.5 * (R + I) = u u^T; pick the column with largest diagonal.
        r_pi = r[near_pi]
        m_pi = 0.5 * (r_pi + np.eye(3, dtype=np.float64))
        diag = np.stack([m_pi[..., 0, 0], m_pi[..., 1, 1], m_pi[..., 2, 2]], axis=-1)
        best = np.argmax(diag, axis=-1)
        idx = np.arange(len(r_pi))
        cols = m_pi[idx, :, best]
        cnorm = np.linalg.norm(cols, axis=-1, keepdims=True)
        axis = np.where(cnorm > 1e-12, cols / np.maximum(cnorm, 1e-12), np.array([1.0, 0.0, 0.0]))
        v_pi = v[near_pi]
        dot_v = np.sum(axis * v_pi, axis=-1, keepdims=True)
        axis = np.where(dot_v < 0.0, -axis, axis)
        out[near_pi] = ang[near_pi, None] * axis

    return out


def _quat_wxyz_step_angles(q_wxyz: NDArray[np.float64]) -> NDArray[np.float64]:
    """Geodesic rotation angles (rad) between consecutive ``wxyz`` quaternions."""
    if len(q_wxyz) <= 1:
        return np.zeros((0,), dtype=np.float64)
    q = np.asarray(q_wxyz, dtype=np.float64)
    nrm = np.linalg.norm(q, axis=-1, keepdims=True)
    qn = q / np.maximum(nrm, 1e-12)
    q0 = qn[:-1]
    q1 = qn[1:]
    # Relative quaternion q_rel = conj(q0) * q1 in wxyz.
    w = q0[:, 0] * q1[:, 0] + q0[:, 1] * q1[:, 1] + q0[:, 2] * q1[:, 2] + q0[:, 3] * q1[:, 3]
    x = q0[:, 0] * q1[:, 1] - q0[:, 1] * q1[:, 0] - q0[:, 2] * q1[:, 3] + q0[:, 3] * q1[:, 2]
    y = q0[:, 0] * q1[:, 2] + q0[:, 1] * q1[:, 3] - q0[:, 2] * q1[:, 0] - q0[:, 3] * q1[:, 1]
    z = q0[:, 0] * q1[:, 3] - q0[:, 1] * q1[:, 2] + q0[:, 2] * q1[:, 1] - q0[:, 3] * q1[:, 0]
    v_norm = np.sqrt(x * x + y * y + z * z)
    return 2.0 * np.arctan2(v_norm, np.abs(w))


def link_jerks(
    p: NDArray[np.float64],
    r: NDArray[np.float64],
    fps: float = 30.0,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Physical link position jerk (``m/s^3``) and angular jerk (``deg/s^3``).

    Args:
        p: ``(T, L, 3)`` world link positions (m).
        r: ``(T, L, 3, 3)`` world link rotation matrices.
        fps: Trajectory frame rate (Hz).

    Returns:
        ``(jp_mps3, jr_deg_s3)`` each ``(T, L)`` centered, zero at boundaries.
    """
    t = len(p)
    jp = np.zeros(p.shape[:2], dtype=np.float64)
    jr = np.zeros(p.shape[:2], dtype=np.float64)
    if t < 5:
        return jp, jr
    fps3 = float(fps) ** 3
    d3p = p[3:] - 3.0 * p[2:-1] + 3.0 * p[1:-2] - p[:-3]
    jp[1:-2] = np.linalg.norm(d3p, axis=-1) * fps3
    w = _rot_log(np.matmul(np.swapaxes(r[:-1], -1, -2), r[1:]))
    d2w = w[2:] - 2.0 * w[1:-1] + w[:-2]
    jr[1:-2] = np.degrees(np.linalg.norm(d2w, axis=-1)) * fps3
    return jp, jr


def _joint_jerk_rms(q_act: NDArray[np.float64], fps: float) -> NDArray[np.float64]:
    """Per-frame RMS actuated joint-space jerk (``rad/s^3``)."""
    if len(q_act) < 4 or q_act.shape[1] == 0:
        return np.zeros((0,), dtype=np.float64)
    d3 = q_act[3:] - 3.0 * q_act[2:-1] + 3.0 * q_act[1:-2] - q_act[:-3]
    return np.sqrt(np.mean(d3 * d3, axis=-1)) * (float(fps) ** 3)


def _savgol_window(q: NDArray[np.float64], length: int, nq_floating: int) -> NDArray[np.float64]:
    from scipy.signal import savgol_filter

    out = q.copy()
    if length < 3 or len(q) <= length:
        return out
    win_len = int(length) if int(length) % 2 == 1 else int(length) + 1
    if len(q) <= win_len:
        return out
    x = q.copy()
    has_quat = nq_floating >= 7
    sign: NDArray[np.float64] | None = None
    if has_quat:
        dots = np.sum(x[1:, 3:7] * x[:-1, 3:7], axis=1)
        sign = np.concatenate([[1.0], np.cumprod(np.where(dots < 0.0, -1.0, 1.0))])
        x[:, 3:7] *= sign[:, None]
    sm = savgol_filter(x, win_len, 2, axis=0, mode="interp")
    if has_quat and sign is not None:
        nrm = np.linalg.norm(sm[:, 3:7], axis=1, keepdims=True)
        sm[:, 3:7] = np.where(nrm > 1e-12, sm[:, 3:7] / np.maximum(nrm, 1e-12), q[:, 3:7])
        sm[:, 3:7] *= sign[:, None]
    return sm


def _smooth_start(
    q_win: NDArray[np.float64],
    s: WindowRepairSettings,
    nq_floating: int,
) -> NDArray[np.float64]:
    """Savitzky-Golay warm start with strictly clamped free endpoints & slopes."""
    if s.smooth_start < 3:
        return q_win.copy()
    sm = _savgol_window(q_win, s.smooth_start, nq_floating)
    n, c = len(q_win), s.context
    # Keep context frames AND the 2 outer free frames at each end strictly equal to q_win
    # so warm start preserves exact endpoint values and first-step velocities.
    w_len = n - 2 * c
    edge = 2 if w_len >= 5 else (1 if w_len >= 3 else w_len)
    pad = c + edge
    if n <= 2 * pad:
        return q_win.copy()
    ramp = np.ones(n, dtype=np.float64)
    ramp[:pad] = 0.0
    ramp[n - pad :] = 0.0
    blend = min(c, (n - 2 * pad) // 2)
    if blend > 0:
        x = np.arange(1, blend + 1, dtype=np.float64) / (blend + 1)
        curve = x * x * (3.0 - 2.0 * x)
        ramp[pad : pad + blend] = curve
        ramp[n - pad - blend : n - pad] = curve[::-1]
    out = q_win + ramp[:, None] * (sm - q_win)
    if nq_floating >= 7:
        sign = np.where(np.sum(sm[:, 3:7] * q_win[:, 3:7], axis=1) < 0.0, -1.0, 1.0)
        q_interp = q_win[:, 3:7] + ramp[:, None] * (sign[:, None] * sm[:, 3:7] - q_win[:, 3:7])
        nrm = np.linalg.norm(q_interp, axis=1, keepdims=True)
        q_norm = np.where(nrm > 1e-12, q_interp / np.maximum(nrm, 1e-12), q_win[:, 3:7])
        out[:, 3:7] = np.where(ramp[:, None] > 0.0, q_norm, q_win[:, 3:7])
    return out


def _np_segment_closest_points(
    a0: NDArray[np.float64],
    a1: NDArray[np.float64],
    b0: NDArray[np.float64],
    b1: NDArray[np.float64],
    eps: float = 1e-12,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Pure NumPy vectorized segment closest points (mirrors ``segment_closest_points``)."""
    d1 = a1 - a0
    d2 = b1 - b0
    r = a0 - b0
    a = np.sum(d1 * d1, axis=-1)
    e = np.sum(d2 * d2, axis=-1)
    f = np.sum(d2 * r, axis=-1)
    c = np.sum(d1 * r, axis=-1)
    b = np.sum(d1 * d2, axis=-1)

    a_pos = a > eps
    e_pos = e > eps
    safe_a = np.where(a_pos, a, 1.0)
    safe_e = np.where(e_pos, e, 1.0)
    denom = a * e - b * b
    non_parallel = a_pos & e_pos & (denom > eps * (a * e))
    safe_denom = np.where(non_parallel, denom, 1.0)

    s = np.where(non_parallel, np.clip((b * f - c * e) / safe_denom, 0.0, 1.0), 0.0)
    s = np.where(e_pos, s, np.clip(-c / safe_a, 0.0, 1.0))
    s = np.where(a_pos, s, 0.0)

    t = np.where(e_pos, (b * s + f) / safe_e, 0.0)
    tc = np.clip(t, 0.0, 1.0)
    s = np.where((t != tc) & a_pos, np.clip((tc * b - c) / safe_a, 0.0, 1.0), s)
    return a0 + s[..., None] * d1, b0 + tc[..., None] * d2


def _unwrap_constraint(c: Any) -> Any:
    """Unwrap ``_CappedGainConstraint`` to its underlying geometric constraint."""
    return getattr(c, "inner", c)


def _chunked(fn: Any, x: Any, chunk: int = 256) -> dict[str, NDArray[np.float64]]:
    """Evaluate a jitted vmapped kernel over axis 0 in fixed-size chunks (compiles once)."""
    leaves = x if isinstance(x, dict) else {"_": x}
    total = len(next(iter(leaves.values())))
    if total == 0:
        return {}
    parts: list[dict[str, NDArray[np.float64]]] = []
    for start in range(0, total, chunk):
        sub = {k: np.asarray(v[start : start + chunk]) for k, v in leaves.items()}
        n_sub = len(next(iter(sub.values())))
        if n_sub < chunk:
            sub = {
                k: np.concatenate([v, np.repeat(v[-1:], chunk - n_sub, axis=0)], axis=0)
                for k, v in sub.items()
            }
        out = fn(sub if isinstance(x, dict) else sub["_"])
        parts.append({k: np.asarray(v, dtype=np.float64)[:n_sub] for k, v in out.items()})
    return {k: np.concatenate([p[k] for p in parts], axis=0) for k in parts[0]}


def _root_polytope_dirs() -> NDArray[np.float64]:
    """26 unit directions of the rhombicuboctahedron ball inner approximation."""
    dirs = [
        (x, y, z)
        for x in (-1.0, 0.0, 1.0)
        for y in (-1.0, 0.0, 1.0)
        for z in (-1.0, 0.0, 1.0)
        if (x, y, z) != (0.0, 0.0, 0.0)
    ]
    arr = np.asarray(dirs, dtype=np.float64)
    return arr / np.linalg.norm(arr, axis=1, keepdims=True)


def _xy_octagon_dirs() -> NDArray[np.float64]:
    """8 unit directions approximating the 2D Euclidean disk (sec(pi/8) ~= 1.082)."""
    c = math.sqrt(0.5)
    return np.array(
        [
            [1.0, 0.0],
            [-1.0, 0.0],
            [0.0, 1.0],
            [0.0, -1.0],
            [c, c],
            [c, -c],
            [-c, c],
            [-c, -c],
        ],
        dtype=np.float64,
    )


def _support_gap_allowance(weight: Any, release_speed: float, fps: Any, *, xp: Any) -> Any:
    """Maximum additional gap above the band relative to the original solve."""
    release = xp.maximum(0.0, 1.0 - weight / STABLE_SUPPORT_CONF)
    return SUPPORT_GAP_TOL + release * release_speed / fps


def _support_weights_np(
    side_indices: tuple[int, ...],
    frames: dict[str, NDArray],
    sl_start: int,
    sl_stop: int,
) -> tuple[NDArray[np.float64], NDArray[np.bool_], NDArray[np.bool_], bool]:
    """Extract per-foot ``(normal_weight, stable_t, is_flat, all_finite)`` masks."""
    t_len = max(0, sl_stop - sl_start)
    n_f = len(side_indices)
    sides = list(side_indices)
    if t_len == 0 or n_f == 0:
        empty = np.zeros((t_len, n_f), dtype=bool)
        return empty.astype(np.float64), empty, empty, True

    if "support_mode" in frames:
        mode_raw = np.asarray(frames["support_mode"][sl_start:sl_stop], dtype=np.float64)[:, sides]
        if not np.all(np.isfinite(mode_raw)):
            empty = np.zeros((t_len, n_f), dtype=bool)
            return empty.astype(np.float64), empty, empty, False
        mode = np.rint(mode_raw).astype(np.int64)
        non_swing = mode != 0
        is_flat = mode == 2
    else:
        non_swing = np.ones((t_len, n_f), dtype=bool)
        is_flat = np.zeros((t_len, n_f), dtype=bool)

    if "plant_w" in frames:
        plant_w = np.asarray(frames["plant_w"][sl_start:sl_stop], dtype=np.float64)[:, sides]
        if not np.all(np.isfinite(plant_w)):
            empty = np.zeros((t_len, n_f), dtype=bool)
            return empty.astype(np.float64), empty, empty, False
        normal_weight = np.where(non_swing, np.clip(plant_w, 0.0, 1.0), 0.0)
    else:
        normal_weight = np.zeros((t_len, n_f), dtype=np.float64)

    key = "support_tangent_w" if "support_tangent_w" in frames else "contact_w"
    if key in frames:
        contact_w = np.asarray(frames[key][sl_start:sl_stop], dtype=np.float64)[:, sides]
        if not np.all(np.isfinite(contact_w)):
            empty = np.zeros((t_len, n_f), dtype=bool)
            return empty.astype(np.float64), empty, empty, False
        stable_t = (normal_weight >= STABLE_SUPPORT_CONF) & (contact_w >= STABLE_SUPPORT_CONF)
    else:
        stable_t = np.zeros((t_len, n_f), dtype=bool)

    return normal_weight, stable_t, is_flat, True


class _WindowRepairKernels:
    """Compiled per-solver detector, constraint guard, and batched window SQP."""

    def __init__(self, solver_wrap: Any, settings: WindowRepairSettings) -> None:
        import jax
        import jax.numpy as jnp
        from frax.ik import FloorConstraint, JointLimits, SelfCollisionConstraint

        from hhtools.retarget.frax_backend.constraints import (
            CapsuleSelfCollision,
            LinkPointFloorConstraint,
            PointFloorConstraint,
            segment_closest_points,
        )
        from hhtools.retarget.frax_backend.solvers import REFERENCE_TASK_SCALE

        self.s = settings
        self.solver_wrap = solver_wrap
        ik_solver = solver_wrap.retargeter.solver
        robot = solver_wrap.model.robot
        self.robot = robot
        self.nv = int(robot.nv)
        self.nq = int(robot.nq)
        self.nf = int(robot.nv_floating)
        self.nq_f = int(robot.nq_floating)
        self.n_act = self.nv - self.nf
        self.steps = max(1, int(getattr(solver_wrap, "steps_per_frame", 1)))
        self._segment_closest_points = segment_closest_points
        self._sqp_lock = threading.Lock()

        # Extract tasks directly from the solver (zero duplicated task math).
        self.tasks = tuple(ik_solver.tasks)
        self.pos_task: Any | None = None
        self.rot_task: Any | None = None
        self.noslip_task: Any | None = None
        self.other_pos_tasks: list[Any] = []
        for task in self.tasks:
            tname = type(task).__name__
            if getattr(task, "pos_key", None) == "pos" and getattr(task, "rot_key", None) is None:
                self.pos_task = task
            elif (
                getattr(task, "rot_key", None) == "rmat" and getattr(task, "pos_key", None) is None
            ):
                self.rot_task = task
            elif tname == "NoSlipTask":
                self.noslip_task = task
            else:
                self.other_pos_tasks.append(task)

        # Regularization, residual-scaled damping (solvers.py:648), and root smoothing.
        reg_raw = getattr(ik_solver, "regularization", 0.0)
        reg_arr = np.asarray(reg_raw, dtype=np.float64)
        if reg_arr.ndim == 0:
            self.reg = np.full((self.nv,), float(reg_arr), dtype=np.float64)
        else:
            self.reg = reg_arr.reshape(self.nv).copy()
        self.damping = float(getattr(ik_solver, "damping", 0.0) or 0.0)
        self.root_w = float(getattr(ik_solver, "root_smooth_weight", 0.0) or 0.0)
        # pelvis_index lives on the _Solver wrapper (pipeline.py:1723), not inner solver.
        pelvis_wrap = getattr(solver_wrap, "pelvis_index", None)
        self.pelvis_index = (
            pelvis_wrap if pelvis_wrap is not None else getattr(ik_solver, "pelvis_index", None)
        )

        # Scale dimensionless B-spline smoothness & elastic penalty to match solver task scale.
        rw = getattr(solver_wrap, "resolved_qp_weights", None)
        if rw is not None and float(rw.reference_scale) > 1e-12:
            scale_ratio = float(rw.task_scale) / float(rw.reference_scale)
        else:
            scale_ratio = 1.0 / (REFERENCE_TASK_SCALE / 10.0)
        self.scale_sq = max(scale_ratio * scale_ratio, 1e-6)

        # Extract ALL active constraints from solver (fail closed on unknown types).
        self.pfloor: PointFloorConstraint | None = None
        self.bfloor: LinkPointFloorConstraint | None = None
        self.sfloors: list[FloorConstraint] = []
        self.sc: CapsuleSelfCollision | None = None
        self.ssc: SelfCollisionConstraint | None = None
        self.support: Any | None = None
        self.root_cap_key: str | None = None
        unsupported: list[str] = []

        q_min = np.full((self.n_act,), -np.inf, dtype=np.float64)
        q_max = np.full((self.n_act,), np.inf, dtype=np.float64)
        v_max_raw: NDArray[np.float64] | None = None
        for raw_c in ik_solver.constraints:
            c = _unwrap_constraint(raw_c)
            cname = type(c).__name__
            if isinstance(c, JointLimits):
                if getattr(c, "q_min", None) is not None:
                    q_min = np.maximum(
                        q_min, np.asarray(c.q_min, dtype=np.float64).reshape(self.n_act)
                    )
                if getattr(c, "q_max", None) is not None:
                    q_max = np.minimum(
                        q_max, np.asarray(c.q_max, dtype=np.float64).reshape(self.n_act)
                    )
                if getattr(c, "v_max", None) is not None:
                    vm = np.asarray(c.v_max, dtype=np.float64).reshape(self.n_act)
                    v_max_raw = vm if v_max_raw is None else np.minimum(v_max_raw, vm)
            elif cname == "_RootAngularSpeedLimit" or (
                hasattr(c, "cap_key") and hasattr(c, "G") and self.nf >= 6
            ):
                self.root_cap_key = str(getattr(c, "cap_key", "root_cap"))
            elif isinstance(c, PointFloorConstraint):
                if self.pfloor is not None:
                    unsupported.append(f"duplicate:{cname}")
                else:
                    self.pfloor = c
            elif isinstance(c, LinkPointFloorConstraint):
                if self.bfloor is not None:
                    unsupported.append(f"duplicate:{cname}")
                else:
                    self.bfloor = c
            elif isinstance(c, FloorConstraint):
                self.sfloors.append(c)
            elif isinstance(c, CapsuleSelfCollision):
                if self.sc is not None:
                    unsupported.append(f"duplicate:{cname}")
                else:
                    self.sc = c
            elif isinstance(c, SelfCollisionConstraint):
                if self.ssc is not None:
                    unsupported.append(f"duplicate:{cname}")
                else:
                    self.ssc = c
            elif cname == "SupportContactConstraint":
                if self.support is not None:
                    unsupported.append(f"duplicate:{cname}")
                else:
                    self.support = c
            else:
                unsupported.append(cname)

        self.q_min = q_min
        self.q_max = q_max
        self.has_lo = np.isfinite(q_min)
        self.has_hi = np.isfinite(q_max)
        # Only truly zero-span joints are locked; narrow bounds (e.g. [-0.003, 0.003])
        # and one-sided bounds remain actively enforced in both QP and _guard.
        self.locked = self.has_lo & self.has_hi & ((q_max - q_min) <= 1e-6)
        self.optimizable = ~self.locked
        self.free = self.has_lo | self.has_hi
        if v_max_raw is not None:
            # Semantic B divided JointLimits.v_max by steps_per_frame; restore per-frame speed cap.
            self.v_cap: NDArray[np.float64] | None = v_max_raw * float(self.steps)
        else:
            self.v_cap = None

        # Detector links: root (when floating) + child link of every actuated joint.
        if self.nf > 0:
            self.link_joints = np.array([self.nf - 1, *range(self.nf, self.nv)], dtype=np.int64)
        else:
            self.link_joints = np.arange(self.nv, dtype=np.int64)

        parents = np.asarray(robot.parent_idxs, dtype=np.int64)
        anc: dict[int, set[int]] = {}
        for j in range(self.nv):
            chain: set[int] = set()
            cur = j
            while cur > 0:
                cur = int(parents[cur])
                chain.add(cur)
            anc[j] = chain

        q0 = jnp.asarray(robot.default_configuration, dtype=jnp.float64)
        z0 = np.asarray(robot.joint_to_world_transforms(q0), dtype=np.float64)[:, :3, 3]

        def _nearest_tracked(task: Any | None) -> NDArray[np.int64]:
            if task is None or len(getattr(task, "joints", ())) == 0:
                return np.zeros((len(self.link_joints),), dtype=np.int64)
            tracked: dict[int, int] = {}
            for idx_entry, j_val in enumerate(np.asarray(task.joints, dtype=np.int64).tolist()):
                tracked.setdefault(int(j_val), idx_entry)
            fallback_j = next(iter(tracked.keys()))
            out_ref: list[int] = []
            for j in self.link_joints.tolist():
                cands = [k for k in tracked if k == j or k in anc[j] or j in anc[k]] or [fallback_j]
                best = min(cands, key=lambda k: float(np.linalg.norm(z0[k] - z0[j])))
                out_ref.append(tracked[best])
            return np.asarray(out_ref, dtype=np.int64)

        self.ref_pos_idx = _nearest_tracked(self.pos_task)
        self.ref_rot_idx = _nearest_tracked(self.rot_task)

        # chain_of_link [L, n_act]: actuated joints on the kinematic chain from root to each link.
        self.chain_of_link = np.zeros((len(self.link_joints), self.n_act), dtype=np.float64)
        for li, j in enumerate(self.link_joints.tolist()):
            for a in {j, *anc[j]}:
                if a >= self.nf:
                    self.chain_of_link[li, a - self.nf] = 1.0

        # Precompute NumPy constraint geometry indexed by detector link column.
        col = {int(j): i for i, j in enumerate(self.link_joints.tolist())}
        if self.sc is not None:
            sc_j = np.asarray(self.sc.joint_idx, dtype=np.int64)
            if all(int(j) in col for j in sc_j.tolist()):
                self.sc_col = np.array([col[int(j)] for j in sc_j.tolist()], dtype=np.int64)
                p0 = np.asarray(self.sc.p0, dtype=np.float64)
                p1 = np.asarray(self.sc.p1, dtype=np.float64)
                self.sc_p0 = p0
                self.sc_p1 = p1
                self.sc_half = 0.5 * np.linalg.norm(p1 - p0, axis=1)
                self.sc_pairs_arr = np.asarray(self.sc.pairs, dtype=np.int64)
                self.sc_offset = np.broadcast_to(
                    np.asarray(self.sc.offset, dtype=np.float64), (len(self.sc_pairs_arr),)
                ).copy()
                self.sc_pairs_k = min(int(settings.sc_pairs), len(self.sc_pairs_arr))
            else:
                unsupported.append("CapsuleSelfCollision:unmapped_joint")
                self.sc = None

        self.foot_groups: list[tuple[int, int, NDArray[np.float64]]] = []
        self.pfloor_margin = 0.0
        if self.pfloor is not None:
            self.pfloor_margin = float(self.pfloor.margin)
            pf_j = np.asarray(self.pfloor.joint_idx, dtype=np.int64)
            pf_p = np.asarray(self.pfloor.points, dtype=np.float64)
            if not all(int(j) in col for j in pf_j.tolist()):
                unsupported.append("PointFloorConstraint:unmapped_joint")
                self.pfloor = None
            else:
                by_j: dict[int, list[NDArray[np.float64]]] = {}
                for jv_i, pt in zip(pf_j.tolist(), pf_p, strict=True):
                    by_j.setdefault(jv_i, []).append(pt)
                for jv_i, plist in sorted(by_j.items()):
                    self.foot_groups.append((jv_i, col[jv_i], np.vstack(plist)))

        self.body_col: NDArray[np.int64] = np.zeros((0,), dtype=np.int64)
        self.body_pts: NDArray[np.float64] = np.zeros((0, 0, 3), dtype=np.float64)
        self.body_ok: NDArray[np.bool_] = np.zeros((0, 0), dtype=bool)
        self.body_rad: NDArray[np.float64] = np.zeros((0,), dtype=np.float64)
        self.bfloor_margin = 0.0
        if self.bfloor is not None:
            self.bfloor_margin = float(self.bfloor.margin)
            bf_j = np.asarray(self.bfloor.joint_idx, dtype=np.int64)
            if all(int(j) in col for j in bf_j.tolist()):
                self.body_col = np.array([col[int(j)] for j in bf_j.tolist()], dtype=np.int64)
                self.body_pts = np.asarray(self.bfloor.points, dtype=np.float64)
                self.body_ok = np.asarray(self.bfloor.valid, dtype=bool)
                self.body_rad = np.where(
                    self.body_ok, np.linalg.norm(self.body_pts, axis=-1), 0.0
                ).max(axis=1)
            else:
                unsupported.append("LinkPointFloorConstraint:unmapped_joint")
                self.bfloor = None

        # Aggregate sphere floor constraints (legacy FloorConstraint & floor_spheres_remainder).
        self.sfloor_idxs: NDArray[np.int64] = np.zeros((0,), dtype=np.int64)
        self.sfloor_radii: NDArray[np.float64] = np.zeros((0,), dtype=np.float64)
        self.sfloor_margins: NDArray[np.float64] = np.zeros((0,), dtype=np.float64)
        if self.sfloors:
            all_idx: list[NDArray[np.int64]] = []
            all_rad: list[NDArray[np.float64]] = []
            all_mar: list[NDArray[np.float64]] = []
            for sf in self.sfloors:
                s_idx = np.asarray(sf.sphere_idxs, dtype=np.int64).reshape(-1)
                if len(s_idx) == 0:
                    continue
                rad = np.asarray(sf.radii, dtype=np.float64)[s_idx]
                mar = np.broadcast_to(np.asarray(sf.margin, dtype=np.float64), (len(s_idx),)).copy()
                all_idx.append(s_idx)
                all_rad.append(rad)
                all_mar.append(mar)
            if all_idx:
                self.sfloor_idxs = np.concatenate(all_idx)
                self.sfloor_radii = np.concatenate(all_rad)
                self.sfloor_margins = np.concatenate(all_mar)
            else:
                self.sfloors = []

        self.ssc_margin: NDArray[np.float64] = np.zeros((0,), dtype=np.float64)
        self.ssc_radii: NDArray[np.float64] = np.zeros((0,), dtype=np.float64)
        if self.ssc is not None:
            n_sp = len(np.asarray(robot.sc_pairs))
            if n_sp > 0:
                self.ssc_radii = np.asarray(self.ssc.radii, dtype=np.float64)
                self.ssc_margin = np.broadcast_to(
                    np.asarray(self.ssc.margin, dtype=np.float64), (n_sp,)
                ).copy()
            else:
                self.ssc = None

        self.support_joint_idx: NDArray[np.int64] = np.zeros((0,), dtype=np.int64)
        self.support_col: NDArray[np.int64] = np.zeros((0,), dtype=np.int64)
        self.support_pts: NDArray[np.float64] = np.zeros((0, 3), dtype=np.float64)
        self.support_slices: tuple[tuple[int, int], ...] = ()
        self.support_side_indices: tuple[int, ...] = ()
        self.support_floor_z: float = 0.0
        self.support_band: float = 0.002
        self.support_tangent_speed: float = 0.01
        self.support_covered_by_pfloor: bool = False
        self.support_foot_chains: NDArray[np.float64] = np.zeros((0, self.n_act), dtype=np.float64)
        self.support_foot_links: NDArray[np.bool_] = np.zeros(
            (0, len(self.link_joints)), dtype=bool
        )
        if self.support is not None:
            try:
                sup_j = np.asarray(self.support.joint_idx, dtype=np.int64).reshape(-1)
                sup_p = np.asarray(self.support.points, dtype=np.float64).reshape(-1, 3)
                raw_slices = tuple((int(s0), int(s1)) for s0, s1 in self.support.slices)
                raw_sides = tuple(int(si) for si in self.support.side_indices)
                floor_z = float(self.support.floor_z)
                band = float(getattr(self.support, "band", 0.002))
                tan_speed = float(getattr(self.support, "tangent_speed", 0.01))
                has_sel = callable(getattr(self.support, "selected_with_fk", None))
            except (AttributeError, TypeError, ValueError):
                unsupported.append("SupportContactConstraint:invalid_spec")
                self.support = None
            else:
                valid_dims = (
                    has_sel
                    and len(sup_j) == len(sup_p)
                    and len(raw_slices) == len(raw_sides)
                    and math.isfinite(floor_z)
                    and math.isfinite(band)
                    and band >= 0.0
                    and math.isfinite(tan_speed)
                    and tan_speed >= 0.0
                    and all(0 <= s0 < s1 <= len(sup_j) for s0, s1 in raw_slices)
                    and all(si in (0, 1) for si in raw_sides)
                )
                if not valid_dims:
                    unsupported.append("SupportContactConstraint:invalid_spec")
                    self.support = None
                elif len(raw_slices) == 0:
                    self.support = None
                elif not all(int(j) in col for j in sup_j.tolist()):
                    unsupported.append("SupportContactConstraint:unmapped_joint")
                    self.support = None
                else:
                    self.support_joint_idx = sup_j
                    self.support_col = np.array(
                        [col[int(j)] for j in sup_j.tolist()], dtype=np.int64
                    )
                    self.support_pts = sup_p
                    self.support_slices = raw_slices
                    self.support_side_indices = raw_sides
                    self.support_floor_z = floor_z
                    self.support_band = band
                    self.support_tangent_speed = tan_speed
                    # Track actuated chains per foot so pelvis pops retain stance-leg DOFs.
                    foot_chains: list[NDArray[np.float64]] = []
                    for s0, s1 in raw_slices:
                        fc = np.zeros((self.n_act,), dtype=np.float64)
                        for j_pt in sup_j[s0:s1].tolist():
                            fc = np.maximum(fc, self.chain_of_link[col[int(j_pt)]])
                        foot_chains.append(fc)
                    self.support_foot_chains = np.stack(foot_chains, axis=0)
                    # Track detector links coupled to each support foot (root + leg chain).
                    foot_links = np.zeros((len(raw_slices), len(self.link_joints)), dtype=bool)
                    for fi, (s0, s1) in enumerate(raw_slices):
                        if self.nf > 0:
                            foot_links[fi, 0] = True
                        for j_pt in sup_j[s0:s1].tolist():
                            foot_links[fi, col[int(j_pt)]] = True
                        if self.n_act > 0:
                            shared = (self.chain_of_link > 0.0) & (
                                self.support_foot_chains[fi][None, :] > 0.0
                            )
                            foot_links[fi] |= shared.any(axis=1)
                    self.support_foot_links = foot_links
                    # Avoid duplicating lower-bound floor rows when PointFloorConstraint matches.
                    if (
                        self.pfloor is not None
                        and abs(self.support_floor_z - self.pfloor_margin) <= 1e-9
                    ):
                        pf_by_j = {jv_i: pts for jv_i, _, pts in self.foot_groups}
                        covered = True
                        for j_pt, pt in zip(sup_j.tolist(), sup_p, strict=True):
                            pts_pf = pf_by_j.get(int(j_pt))
                            if pts_pf is None or not np.any(
                                np.linalg.norm(pts_pf - pt[None, :], axis=1) <= 1e-9
                            ):
                                covered = False
                                break
                        self.support_covered_by_pfloor = covered

        self.unsupported_constraints: tuple[str, ...] = tuple(unsupported)
        self.has_support = self.support is not None
        self.has_pfloor = bool(self.foot_groups)
        self.has_bfloor = self.bfloor is not None and len(self.body_col) > 0
        self.has_sfloor = len(self.sfloor_idxs) > 0
        self.has_floor = (
            self.has_pfloor
            or self.has_bfloor
            or self.has_sfloor
            or (self.has_support and not self.support_covered_by_pfloor)
        )
        self.has_sc = self.sc is not None
        self.has_ssc = self.ssc is not None

        self.keys: list[str] = []
        if self.has_sc:
            self.keys.append("sc")
        if self.has_ssc:
            self.keys.append("sc_spheres")
        if self.has_pfloor:
            self.keys.append("floor_points")
        if self.has_bfloor:
            self.keys.append("floor_body")
        if self.has_sfloor:
            self.keys.append("floor_spheres")
        if self.has_support:
            self.keys.append("support_floor")

        link_j_jax = jnp.asarray(self.link_joints, dtype=jnp.int32)
        self._poses_fn = jax.jit(
            jax.vmap(lambda q_row: robot.joint_to_world_transforms(q_row)[link_j_jax])
        )
        self._sfloor_fn: Any = None
        if self.has_sfloor:
            sf_idx_j = jnp.asarray(self.sfloor_idxs, dtype=jnp.int32)
            sf_off_j = jnp.asarray(self.sfloor_radii + self.sfloor_margins, dtype=jnp.float64)

            def _sf_one(q_row: Any) -> Any:
                tfs_all = robot.joint_to_world_transforms(q_row)
                pos = robot._link_collision_positions(tfs_all)[sf_idx_j]
                return pos[:, 2] - sf_off_j

            self._sfloor_fn = jax.jit(jax.vmap(_sf_one))

        self._ssc_fn: Any = None
        if self.has_ssc:
            ssc_rad_j = jnp.asarray(self.ssc_radii, dtype=jnp.float64)
            ssc_mar_j = jnp.asarray(self.ssc_margin, dtype=jnp.float64)

            def _ssc_one(q_row: Any) -> Any:
                tfs_all = robot.joint_to_world_transforms(q_row)
                pos = robot._link_collision_positions(tfs_all)
                dists = robot._self_collision_distances_from_link_data(pos, ssc_rad_j)
                return dists - ssc_mar_j

            self._ssc_fn = jax.jit(jax.vmap(_ssc_one))

        self._sqp_cache: OrderedDict[tuple[Any, ...], Any] = OrderedDict()

    def link_poses(self, q: NDArray[np.float64]) -> NDArray[np.float64]:
        chunk = 256 if len(q) > 64 else 32
        return _chunked(lambda x: {"p": self._poses_fn(x)}, np.asarray(q, dtype=np.float64), chunk)[
            "p"
        ]

    def _sc_matrix_np(self, tf: NDArray[np.float64], exact_below: float) -> NDArray[np.float64]:
        assert self.sc is not None
        pr = self.sc_pairs_arr
        t = tf[:, self.sc_col]
        with np.errstate(over="ignore", invalid="ignore"):
            w0 = t[..., :3, 3] + np.einsum("tcab,cb->tca", t[..., :3, :3], self.sc_p0)
            w1 = t[..., :3, 3] + np.einsum("tcab,cb->tca", t[..., :3, :3], self.sc_p1)
            c = 0.5 * (w0 + w1)
            val = (
                np.linalg.norm(c[:, pr[:, 0]] - c[:, pr[:, 1]], axis=-1)
                - self.sc_half[pr[:, 0]]
                - self.sc_half[pr[:, 1]]
                - self.sc_offset
            )
            ti, mi = np.nonzero(np.isfinite(val) & (val < exact_below))
            if len(ti):
                pa, pb = _np_segment_closest_points(
                    w0[ti, pr[mi, 0]], w1[ti, pr[mi, 0]], w0[ti, pr[mi, 1]], w1[ti, pr[mi, 1]]
                )
                val[ti, mi] = (
                    np.sqrt(np.maximum(np.sum((pb - pa) ** 2, axis=-1), 1e-18)) - self.sc_offset[mi]
                )
        return val

    def _support_points_world_np(self, tf: NDArray[np.float64]) -> NDArray[np.float64]:
        """World 3D positions ``(T, N, 3)`` of all support contact points."""
        t = tf[:, self.support_col]
        return t[..., :3, 3] + np.einsum("tnab,nb->tna", t[..., :3, :3], self.support_pts)

    def _support_foot_gaps_np(self, support_floor: NDArray[np.float64]) -> NDArray[np.float64]:
        """Actual per-foot minimum gap ``(T, F)`` above ``support_floor_z``."""
        return np.stack(
            [support_floor[:, s0:s1].min(axis=1) for s0, s1 in self.support_slices],
            axis=1,
        )

    def _support_step_disp_np(
        self, tf: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Per-step midpoint z ``(T-1, N)`` and same-material-point XY step ``(T-1, N)``."""
        n_pts = len(self.support_joint_idx)
        if len(tf) <= 1 or n_pts == 0:
            empty = np.zeros((0, n_pts), dtype=np.float64)
            return empty, empty
        pw = self._support_points_world_np(tf)
        z_rel = pw[:, :, 2] - self.support_floor_z
        z_step = 0.5 * (z_rel[:-1] + z_rel[1:])
        disp_xy = np.linalg.norm(pw[1:, :, :2] - pw[:-1, :, :2], axis=-1)
        return z_step, disp_xy

    def values_np(
        self,
        tf: NDArray[np.float64],
        q: NDArray[np.float64] | None = None,
        exact_below: float = 0.01,
    ) -> dict[str, NDArray[np.float64]]:
        """Per-element clearance matrices ``(T, M_k)`` for every active geometric constraint.

        Preserves individual points/pairs (never reducing across contacts) so one
        contact's existing penetration can never mask another contact's regression.
        """
        out: dict[str, NDArray[np.float64]] = {}
        if self.has_sc:
            out["sc"] = self._sc_matrix_np(tf, exact_below)
        if self.has_pfloor:
            parts = [
                tf[:, cj, 2, 3][:, None]
                + np.einsum("pb,tb->tp", pts, tf[:, cj, 2, :3])
                - self.pfloor_margin
                for _, cj, pts in self.foot_groups
            ]
            out["floor_points"] = np.concatenate(parts, axis=1)
        if self.has_bfloor:
            z_all = tf[:, self.body_col, 2, 3][:, :, None] + np.einsum(
                "tlb,lpb->tlp", tf[:, self.body_col, 2, :3], self.body_pts
            )
            # Only keep valid points per link, flattened to (T, n_valid_body_pts).
            valid_mask = self.body_ok
            out["floor_body"] = z_all[:, valid_mask] - self.bfloor_margin
        if self.has_sfloor:
            if q is None:
                raise ValueError("q is required to evaluate sphere floor constraints")
            chunk = 256 if len(q) > 64 else 32
            out["floor_spheres"] = _chunked(
                lambda x: {"v": self._sfloor_fn(x)}, np.asarray(q, dtype=np.float64), chunk
            )["v"]
        if self.has_ssc:
            if q is None:
                raise ValueError("q is required to evaluate sphere self-collision constraints")
            chunk = 256 if len(q) > 64 else 32
            out["sc_spheres"] = _chunked(
                lambda x: {"v": self._ssc_fn(x)}, np.asarray(q, dtype=np.float64), chunk
            )["v"]
        if self.has_support:
            pw_sup = self._support_points_world_np(tf)
            out["support_floor"] = pw_sup[:, :, 2] - self.support_floor_z
        return out

    def values(self, q: NDArray[np.float64]) -> dict[str, NDArray[np.float64]]:
        q_arr = np.asarray(q, dtype=np.float64)
        return self.values_np(self.link_poses(q_arr), q=q_arr)

    def window_pairs(self, tf: NDArray[np.float64]) -> NDArray[np.int64]:
        assert self.sc is not None
        lb = self._sc_matrix_np(tf, 0.05).min(axis=0)
        return np.sort(np.argsort(lb, kind="stable")[: self.sc_pairs_k]).astype(np.int64)

    def _sc_sub_jax(self, tfs: Any, pidx: Any) -> tuple[Any, Any, Any]:
        import jax.numpy as jnp

        assert self.sc is not None
        pr = jnp.asarray(self.sc_pairs_arr, dtype=jnp.int32)[pidx]
        tf = tfs[jnp.asarray(self.sc.joint_idx, dtype=jnp.int32)]
        w0 = tf[:, :3, 3] + jnp.einsum("cab,cb->ca", tf[:, :3, :3], jnp.asarray(self.sc_p0))
        w1 = tf[:, :3, 3] + jnp.einsum("cab,cb->ca", tf[:, :3, :3], jnp.asarray(self.sc_p1))
        pa, pb = self._segment_closest_points(
            w0[pr[:, 0]], w1[pr[:, 0]], w0[pr[:, 1]], w1[pr[:, 1]]
        )
        d = jnp.sqrt(jnp.maximum(jnp.sum((pb - pa) ** 2, axis=-1), 1e-18))
        return d - jnp.asarray(self.sc_offset)[pidx], pa, pb

    def _sc_rows_jax(
        self, tfs: Any, jv: Any, jw: Any, k_rows: int, pidx: Any, slack_sc: Any
    ) -> tuple[Any, Any]:
        import jax
        import jax.numpy as jnp
        from frax.utils.spatial_utils import point_jacobians

        assert self.sc is not None
        h, pa, pb = self._sc_sub_jax(tfs, pidx)
        h_adj = h + slack_sc
        _, ik = jax.lax.top_k((-h_adj).astype(jnp.float32), int(k_rows))
        hk = h_adj[ik]
        pr = jnp.asarray(self.sc_pairs_arr, dtype=jnp.int32)[pidx[ik]]
        sc_j = jnp.asarray(self.sc.joint_idx, dtype=jnp.int32)
        ja, jb = sc_j[pr[:, 0]], sc_j[pr[:, 1]]
        pa, pb = pa[ik], pb[ik]
        n_dir = (pb - pa) / jnp.sqrt(
            jnp.maximum(jnp.sum((pb - pa) ** 2, axis=-1, keepdims=True), 1e-18)
        )
        g = -jnp.einsum(
            "ka,kav->kv",
            n_dir,
            point_jacobians(jv[jb], jw[jb], pb - tfs[jb, :3, 3])
            - point_jacobians(jv[ja], jw[ja], pa - tfs[ja, :3, 3]),
        )
        return g, hk

    def _ssc_rows_jax(
        self, tfs: Any, jv: Any, jw: Any, k_rows: int, slack_ssc: Any
    ) -> tuple[Any, Any]:
        import jax
        import jax.numpy as jnp

        pos = self.robot._link_collision_positions(tfs)
        dists = self.robot._self_collision_distances_from_link_data(
            pos, jnp.asarray(self.ssc_radii, dtype=tfs.dtype)
        )
        h_adj = dists - jnp.asarray(self.ssc_margin, dtype=tfs.dtype) + slack_ssc
        _, ik = jax.lax.top_k((-h_adj).astype(jnp.float32), int(k_rows))
        jac = self.robot._self_collision_jacobian(tfs, jv, jw, pos, ik)
        return -jac, h_adj[ik]

    def _floor_rows_jax(
        self,
        tfs: Any,
        jv: Any,
        jw: Any,
        k_rows: int,
        slack_pf: Any,
        slack_bf: Any,
        slack_sf: Any,
        slack_sup_fl: Any = None,
    ) -> tuple[Any, Any]:
        import jax
        import jax.numpy as jnp
        from frax.utils.spatial_utils import point_jacobians

        gs: list[Any] = []
        hs: list[Any] = []
        pf_offset = 0
        for j_idx, _, pts_np in self.foot_groups:
            n_pts = len(pts_np)
            pts = jnp.asarray(pts_np, dtype=tfs.dtype)
            tf = tfs[j_idx]
            pw = tf[:3, 3] + pts @ tf[:3, :3].T
            hf = pw[:, 2] - self.pfloor_margin + slack_pf[pf_offset : pf_offset + n_pts]
            pf_offset += n_pts
            k_eff = min(int(k_rows), n_pts)
            _, ik = jax.lax.top_k((-hf).astype(jnp.float32), k_eff)
            pw_sel = pw[ik]
            hf_sel = hf[ik]
            r_off = pw_sel - tf[:3, 3]
            j_mat = point_jacobians(
                jnp.broadcast_to(jv[j_idx], (k_eff, 3, self.nv)),
                jnp.broadcast_to(jw[j_idx], (k_eff, 3, self.nv)),
                r_off,
            )
            gs.append(-j_mat[:, 2, :])
            hs.append(hf_sel)

        if self.has_bfloor:
            assert self.bfloor is not None
            b_j = jnp.asarray(self.bfloor.joint_idx, dtype=jnp.int32)
            tfs_b = tfs[b_j]
            b_pts = jnp.asarray(self.body_pts, dtype=tfs.dtype)
            b_ok = jnp.asarray(self.body_ok)
            z_raw = (
                tfs_b[:, None, 2, 3]
                + jnp.einsum("lb,lpb->lp", tfs_b[:, 2, :3], b_pts)
                - self.bfloor_margin
            )
            # Scatter per-valid-point slack back to (L, P_max) for exact per-point comparison.
            sl_mat = jnp.zeros(self.body_ok.shape, dtype=tfs.dtype)
            valid_coords = np.nonzero(self.body_ok)
            sl_mat = sl_mat.at[valid_coords].set(slack_bf)
            z_adj = jnp.where(b_ok, z_raw + sl_mat, jnp.asarray(1e6, dtype=tfs.dtype))
            p_min_idx = jnp.argmin(z_adj, axis=1)
            link_ids = jnp.arange(len(self.body_col))
            z_link = z_adj[link_ids, p_min_idx]
            k_b = min(int(k_rows), len(self.body_col))
            _, ib = jax.lax.top_k((-z_link).astype(jnp.float32), k_b)
            j_sel_b = b_j[ib]
            p_sel_b = b_pts[ib, p_min_idx[ib]]
            r_off_b = jnp.einsum("kab,kb->ka", tfs[j_sel_b, :3, :3], p_sel_b)
            j_mat_b = point_jacobians(jv[j_sel_b], jw[j_sel_b], r_off_b)
            gs.append(-j_mat_b[:, 2, :])
            hs.append(z_link[ib])

        if self.has_sfloor:
            sf_idx_j = jnp.asarray(self.sfloor_idxs, dtype=jnp.int32)
            sf_off_j = jnp.asarray(self.sfloor_radii + self.sfloor_margins, dtype=tfs.dtype)
            pos = self.robot._link_collision_positions(tfs)[sf_idx_j]
            h_sf = pos[:, 2] - sf_off_j + slack_sf
            k_sf = min(int(k_rows), len(self.sfloor_idxs))
            if k_sf < len(self.sfloor_idxs):
                _, isf = jax.lax.top_k((-h_sf).astype(jnp.float32), k_sf)
                spheres = sf_idx_j[isf]
                h_sel = h_sf[isf]
            else:
                spheres = sf_idx_j
                h_sel = h_sf
            j_sf = self.robot._link_collision_jacobians(tfs, jv, jw, spheres)
            gs.append(-j_sf[:, 2, :])
            hs.append(h_sel)

        if self.has_support and not self.support_covered_by_pfloor:
            sup_j_all = jnp.asarray(self.support_joint_idx, dtype=jnp.int32)
            sup_p_all = jnp.asarray(self.support_pts, dtype=tfs.dtype)
            sl_sup_arr = (
                slack_sup_fl
                if slack_sup_fl is not None
                else jnp.zeros((len(self.support_joint_idx),), dtype=tfs.dtype)
            )
            for s0, s1 in self.support_slices:
                n_pts = s1 - s0
                j_sl = sup_j_all[s0:s1]
                p_sl = sup_p_all[s0:s1]
                tfs_s = tfs[j_sl]
                r_off_all = jnp.einsum("pab,pb->pa", tfs_s[:, :3, :3], p_sl)
                pw = tfs_s[:, :3, 3] + r_off_all
                hf = pw[:, 2] - self.support_floor_z + sl_sup_arr[s0:s1]
                k_eff = min(int(k_rows), n_pts)
                _, ik = jax.lax.top_k((-hf).astype(jnp.float32), k_eff)
                j_sel_p = j_sl[ik]
                j_mat = point_jacobians(jv[j_sel_p], jw[j_sel_p], r_off_all[ik])
                gs.append(-j_mat[:, 2, :])
                hs.append(hf[ik])

        if not gs:
            return jnp.zeros((0, self.nv), dtype=tfs.dtype), jnp.zeros((0,), dtype=tfs.dtype)
        # Interleave tightest-first rows round-robin across foot/body/sphere groups so tied
        # flat-stance floor margins never starve the second foot during window top_k selection.
        g_cat = jnp.concatenate(gs, axis=0)
        h_cat = jnp.concatenate(hs, axis=0)
        if len(gs) > 1:
            sizes = [int(arr.shape[0]) for arr in hs]
            offsets: list[int] = []
            acc = 0
            for sz in sizes:
                offsets.append(acc)
                acc += sz
            rr_order = [
                offsets[gi] + ri
                for ri in range(max(sizes))
                for gi, sz in enumerate(sizes)
                if ri < sz
            ]
            rr_idx = jnp.asarray(rr_order, dtype=jnp.int32)
            g_cat = g_cat[rr_idx]
            h_cat = h_cat[rr_idx]
        return g_cat, h_cat

    def _support_points_and_min_jax(
        self, tfs: Any, jv: Any, jw: Any
    ) -> tuple[Any, Any, Any, Any]:
        """World support points, 3D point Jacobians, and exact per-foot min gap & z-Jacobian."""
        import jax.numpy as jnp
        from frax.utils.spatial_utils import point_jacobians

        sup_j_idx = jnp.asarray(self.support_joint_idx, dtype=jnp.int32)
        sup_pts_j = jnp.asarray(self.support_pts, dtype=tfs.dtype)
        tfs_sup = tfs[sup_j_idx]
        r_sup_w = jnp.einsum("nab,nb->na", tfs_sup[:, :3, :3], sup_pts_j)
        pw_sup = tfs_sup[:, :3, 3] + r_sup_w
        j_sup_3d = point_jacobians(jv[sup_j_idx], jw[sup_j_idx], r_sup_w)
        z_rel = pw_sup[:, 2] - jnp.asarray(self.support_floor_z, dtype=tfs.dtype)

        min_gaps: list[Any] = []
        min_jzs: list[Any] = []
        for s0, s1 in self.support_slices:
            z_f = z_rel[s0:s1]
            gap = jnp.min(z_f)
            # At a tie any convex combination of active rows is a valid
            # generalized derivative. Avoid a vertex-order bias on flat feet.
            active = (z_f <= gap + 1e-10).astype(z_f.dtype)
            min_gaps.append(gap)
            min_jzs.append((active / active.sum()) @ j_sup_3d[s0:s1, 2, :])
        return pw_sup, j_sup_3d, jnp.stack(min_gaps, axis=0), jnp.stack(min_jzs, axis=0)

    def _floor_rows_per_frame(self, k_rows: int) -> int:
        n_f = sum(min(int(k_rows), len(pts)) for _, _, pts in self.foot_groups)
        n_b = min(int(k_rows), len(self.body_col)) if self.has_bfloor else 0
        n_s = min(int(k_rows), len(self.sfloor_idxs)) if self.has_sfloor else 0
        n_sup = (
            sum(min(int(k_rows), s1 - s0) for s0, s1 in self.support_slices)
            if (self.has_support and not self.support_covered_by_pfloor)
            else 0
        )
        return n_f + n_b + n_s + n_sup

    def _violation_frame_jax(
        self,
        q: Any,
        pidx: Any,
        slack_sc: Any,
        slack_ssc: Any,
        slack_pf: Any,
        slack_bf: Any,
        slack_sf: Any,
    ) -> Any:
        """Per-element worst violation above each contact's own baseline slack."""
        import jax.numpy as jnp

        tfs = self.robot.joint_to_world_transforms(q)
        out = jnp.zeros((), dtype=q.dtype)
        if self.has_sc:
            h_sc = self._sc_sub_jax(tfs, pidx)[0]
            out = jnp.maximum(out, jnp.max(-h_sc - slack_sc))
        if self.has_ssc:
            pos = self.robot._link_collision_positions(tfs)
            dists = self.robot._self_collision_distances_from_link_data(
                pos, jnp.asarray(self.ssc_radii, dtype=tfs.dtype)
            )
            h_ssc = dists - jnp.asarray(self.ssc_margin, dtype=tfs.dtype)
            out = jnp.maximum(out, jnp.max(-h_ssc - slack_ssc))
        if self.has_pfloor:
            pf_offset = 0
            for j_idx, _, pts_np in self.foot_groups:
                n_pts = len(pts_np)
                pts = jnp.asarray(pts_np, dtype=tfs.dtype)
                hf = tfs[j_idx, 2, 3] + pts @ tfs[j_idx, 2, :3] - self.pfloor_margin
                out = jnp.maximum(out, jnp.max(-hf - slack_pf[pf_offset : pf_offset + n_pts]))
                pf_offset += n_pts
        if self.has_bfloor:
            assert self.bfloor is not None
            b_j = jnp.asarray(self.bfloor.joint_idx, dtype=jnp.int32)
            tfs_b = tfs[b_j]
            z = (
                tfs_b[:, None, 2, 3]
                + jnp.einsum("lb,lpb->lp", tfs_b[:, 2, :3], jnp.asarray(self.body_pts))
                - self.bfloor_margin
            )
            valid_coords = np.nonzero(self.body_ok)
            z_valid = z[valid_coords]
            out = jnp.maximum(out, jnp.max(-z_valid - slack_bf))
        if self.has_sfloor:
            sf_idx_j = jnp.asarray(self.sfloor_idxs, dtype=jnp.int32)
            sf_off_j = jnp.asarray(self.sfloor_radii + self.sfloor_margins, dtype=tfs.dtype)
            pos = self.robot._link_collision_positions(tfs)[sf_idx_j]
            h_sf = pos[:, 2] - sf_off_j
            out = jnp.maximum(out, jnp.max(-h_sf - slack_sf))
        return out

    def sqp(self, length: int, args: tuple[Any, ...]) -> tuple[Any, float]:
        import jax

        treedef = jax.tree_util.tree_structure(args)
        leaf_sig = tuple((tuple(x.shape), str(x.dtype)) for x in jax.tree_util.tree_leaves(args))
        key = (int(length), treedef, leaf_sig)
        with self._sqp_lock:
            cached = self._sqp_cache.get(key)
            if cached is not None:
                self._sqp_cache.move_to_end(key)
                return cached, 0.0
            t0 = time.perf_counter()
            solve = self._build_sqp(int(length))
            if self.s.lazy_qp and args[0].shape[0] == 1:
                # vmap over a data-dependent cond can turn it into a select,
                # executing both the primary solve and the full Ruiz retry.
                # Keep scalar control flow and the public batched shapes.
                def batched(*inputs):
                    result = solve(*jax.tree.map(lambda x: x[0], inputs))
                    return jax.tree.map(lambda x: x[None], result)
            else:
                batched = jax.vmap(solve)
            fn = jax.jit(batched).lower(*args).compile()
            compile_s = time.perf_counter() - t0
            self._sqp_cache[key] = fn
            if len(self._sqp_cache) > _MAX_SQP_PROGRAMS:
                self._sqp_cache.popitem(last=False)
            return fn, compile_s

    def _build_sqp(self, length: int) -> Any:
        import elastiqp.jax as eqp
        import jax
        import jax.numpy as jnp

        s = self.s
        robot = self.robot
        ctx, nv, nf, nq_f = s.context, self.nv, self.nf, self.nq_f
        n_opt = int(self.optimizable.sum())
        m_j = min(int(s.joints), n_opt)
        m = nf + m_j
        w_len = length - 2 * ctx
        basis = bspline_basis(w_len, s.knot_spacing)
        k_b = basis.shape[1]
        sel = np.zeros((length, w_len), dtype=np.float64)
        sel[ctx : ctx + w_len] = np.eye(w_len, dtype=np.float64)
        xb = sel @ basis  # [L, K]
        d1 = xb[1:] - xb[:-1]
        d2 = d1[1:] - d1[:-1]
        d3 = d2[1:] - d2[:-1]

        # Continuous-time integral scaling relative to 30 Hz (r = fps / 30):
        # Tracking/step sums scale by 1/r, velocity sums by r, acceleration by r^3, jerk by r^5
        # so P and g stay O(1) well-conditioned AND share the exact same objective at all fps.
        r_fps = max(1.0, float(s.fps_ref_scale))
        inv_r = 1.0 / r_fps
        w_acc_eff = float(s.accel_weight) * self.scale_sq * (r_fps**3)
        w_jrk_eff = float(s.jerk_weight) * self.scale_sq * (r_fps**5)
        w_stp_eff = float(s.step_weight) * self.scale_sq * inv_r
        eff_pen = float(s.penalty) * self.scale_sq
        m_smooth = w_acc_eff * (d2.T @ d2) + w_jrk_eff * (d3.T @ d3)
        n_steps, n_var = length - 1, k_b * m

        reg_j = jnp.asarray(self.reg, dtype=jnp.float64)
        damping_f = float(self.damping)
        root_w = float(self.root_w)
        pelvis_idx = self.pelvis_index
        q_min_j = jnp.asarray(self.q_min, dtype=jnp.float64)
        q_max_j = jnp.asarray(self.q_max, dtype=jnp.float64)
        has_lo_j = jnp.asarray(self.has_lo)
        has_hi_j = jnp.asarray(self.has_hi)

        pos_task = self.pos_task
        rot_task = self.rot_task
        noslip_task = self.noslip_task
        other_pos_tasks = tuple(self.other_pos_tasks)

        def _gain_vec(task: Any | None, attr: str) -> Any:
            if task is None:
                return jnp.asarray(1.0, dtype=jnp.float64)
            raw_g = np.asarray(getattr(task, attr, 1.0), dtype=np.float64)
            if raw_g.ndim == 0:
                return jnp.asarray(float(raw_g), dtype=jnp.float64)
            return jnp.asarray(np.repeat(raw_g.reshape(-1), 3), dtype=jnp.float64)

        pos_gain = _gain_vec(pos_task, "gain_pos")
        rot_gain = _gain_vec(rot_task, "gain_rot")

        k_sc = 0 if not self.has_sc else min(int(s.sc_rows), self.sc_pairs_k)
        k_ssc = 0 if not self.has_ssc else min(int(s.sc_rows), len(self.ssc_margin))
        k_sc_total = k_sc + k_ssc
        k_fl = self._floor_rows_per_frame(s.floor_rows) if self.has_floor else 0
        k_lim = min(int(s.limit_rows), m_j)
        n_row_frame = k_fl + k_sc_total + 2 * k_lim
        has_speed = self.v_cap is not None and m_j > 0 and s.window_speed_rows > 0
        has_root_cap = self.root_cap_key is not None and nf >= 6
        root_dirs_j = jnp.asarray(_root_polytope_dirs(), dtype=jnp.float64)
        root_poly_radius = float(np.sqrt(3.0) / np.sqrt(1.0 + 2.0 * (np.sqrt(2.0) - 1.0) ** 2))
        k_rc_steps = min(6, n_steps) if has_root_cap else 0

        xb_j = jnp.asarray(xb, dtype=jnp.float64)
        d1_j = jnp.asarray(d1, dtype=jnp.float64)
        d2_j = jnp.asarray(d2, dtype=jnp.float64)
        d3_j = jnp.asarray(d3, dtype=jnp.float64)
        m_smooth_j = jnp.asarray(m_smooth, dtype=jnp.float64)
        xb_gram_j = jnp.asarray(xb.T @ xb, dtype=jnp.float64)
        sel_free = np.arange(ctx, ctx + w_len)
        # Only frames with non-zero B-spline basis can move; excluding clamped endpoint frames
        # prevents zero-Jacobian rows from consuming window constraint budgets.
        active_local = np.flatnonzero(np.any(basis != 0.0, axis=1))
        n_active = int(len(active_local))
        sel_active = ctx + active_local
        basis_active_j = jnp.asarray(basis[active_local], dtype=jnp.float64)

        has_sup = self.has_support
        n_sup_f = len(self.support_slices)
        ankles = [
            (self.support_side_indices.index(side), j, xyz)
            for side, j, xyz in s.ankle_frames
            if side in self.support_side_indices
        ]
        use_ankle_cost = bool(has_sup and s.ankle_jerk_weight > 0 and ankles)
        if use_ankle_cost:
            from frax.utils.spatial_utils import point_jacobians

            ankle_cols = jnp.asarray([a[0] for a in ankles], dtype=jnp.int32)
            ankle_ids = jnp.asarray([a[1] for a in ankles], dtype=jnp.int32)
            ankle_xyz = jnp.asarray([a[2] for a in ankles], dtype=jnp.float64)
            ankle_weight = float(s.ankle_jerk_weight) * self.scale_sq * (r_fps**5)
        sup_floor_z = float(self.support_floor_z)
        sup_band = float(self.support_band)
        has_sup_up = has_sup and n_active > 0
        if has_sup:
            sup_j_idx = jnp.asarray(self.support_joint_idx, dtype=jnp.int32)
            sup_pts_j = jnp.asarray(self.support_pts, dtype=jnp.float64)
            sup_sides_j = jnp.asarray(self.support_side_indices, dtype=jnp.int32)
            active_steps = np.flatnonzero(
                np.any(xb[:-1] != 0.0, axis=1) | np.any(xb[1:] != 0.0, axis=1)
            )
            n_active_steps = int(len(active_steps))
            active_steps_j = jnp.asarray(active_steps, dtype=jnp.int32)
            k_tan_pairs = (
                min(_MAX_WINDOW_SUPPORT_SLIP_PAIRS, n_active_steps * n_sup_f)
                if n_active_steps > 0
                else 0
            )
            oct_dirs_j = jnp.asarray(_xy_octagon_dirs(), dtype=jnp.float64)
        else:
            sup_j_idx = None
            sup_pts_j = None
            sup_sides_j = None
            n_active_steps = 0
            active_steps_j = None
            k_tan_pairs = 0
            oct_dirs_j = None

        def frame_terms(
            q: Any,
            ref: dict[str, Any],
            dt: Any,
            e_sel: Any,
            j_sel: Any,
            pidx: Any,
            sl_sc_f: Any,
            sl_ssc_f: Any,
            sl_pf_f: Any,
            sl_bf_f: Any,
            sl_sf_f: Any,
            sl_sup_fl_f: Any = None,
            sl_sup_gap_f: Any = None,
        ) -> dict[str, Any]:
            tfs = robot.joint_to_world_transforms(q)
            jv, jw = robot._joint_jacobians(tfs)

            h_mat = jnp.zeros((m, m), dtype=q.dtype)
            g_vec = jnp.zeros((m,), dtype=q.dtype)
            track_val = jnp.zeros((), dtype=q.dtype)
            task_error = jnp.zeros((), dtype=q.dtype)

            # Reuse solver's exact offset-aware _WeightedFrameTask linearizations:
            # v_des = -gain * e  =>  e = -v_des / gain, cost = 0.5 ||w * (J x + e)||^2.
            for task, gain_val in ((pos_task, pos_gain), (rot_task, rot_gain)):
                if task is None:
                    continue
                j_t, v_des, w_t = task.linearize_with_fk(tfs, jv, jw, ref)
                e_t = -v_des / gain_val
                wj = (w_t[:, None] * j_t) @ e_sel.T
                we = w_t * e_t
                h_mat = h_mat + wj.T @ wj
                g_vec = g_vec + wj.T @ we
                track_val = track_val + jnp.sum(we * we)
                w_v = w_t * v_des
                task_error = task_error + jnp.sum(w_v * w_v)

            for otask in other_pos_tasks:
                j_o, v_o, w_o = otask.linearize(q, ref)
                og = float(getattr(otask, "gain", 1.0))
                e_o = -v_o / max(og, 1e-12)
                wj = (w_o[:, None] * j_o) @ e_sel.T
                we = w_o * e_o
                h_mat = h_mat + wj.T @ wj
                g_vec = g_vec + wj.T @ we
                w_vo = w_o * v_o
                task_error = task_error + jnp.sum(w_vo * w_vo)

            # Velocity-level costs matching solvers.py:647-648 & 698:
            # damping scales with total residual task_error (including NoSlip rows).
            ns_terms: tuple[Any, Any, Any] | None = None
            if noslip_task is not None:
                j_ns, v_ns, w_ns = noslip_task.linearize_with_fk(tfs, jv, jw, ref)
                w_vns = w_ns * v_ns
                task_error = task_error + jnp.sum(w_vns * w_vns)
                ns_terms = (j_ns, v_ns, w_ns)
            qv = jnp.diag(reg_j + damping_f * task_error)
            bv = jnp.zeros((nv,), dtype=q.dtype)
            has_rvel = "root_vel_ref" in ref or "root_vel" in ref
            if root_w > 0.0 and nf >= 3 and (has_rvel or pelvis_idx is not None):
                qv = qv.at[jnp.arange(3), jnp.arange(3)].add(root_w)
                if "root_vel_ref" in ref:
                    bv = bv.at[:3].add(root_w * ref["root_vel_ref"] * dt)
                elif "root_vel" in ref:
                    bv = bv.at[:3].add(root_w * ref["root_vel"] * dt)
            if ns_terms is not None:
                j_ns, v_ns, w_ns = ns_terms
                wr = w_ns[:, None] * j_ns
                qv = qv + wr.T @ wr
                bv = bv + wr.T @ (w_ns * v_ns * dt)

            gs: list[Any] = []
            hs: list[Any] = []
            if k_fl > 0:
                gf, hf = self._floor_rows_jax(
                    tfs, jv, jw, s.floor_rows, sl_pf_f, sl_bf_f, sl_sf_f, sl_sup_fl_f
                )
                gs.append(gf @ e_sel.T)
                hs.append(hf - 1e-3 * s.qp_margin_mm)
            if k_sc > 0:
                gsc, hsc = self._sc_rows_jax(tfs, jv, jw, k_sc, pidx, sl_sc_f)
                gs.append(gsc @ e_sel.T)
                hs.append(hsc - 1e-3 * s.qp_margin_mm)
            if k_ssc > 0:
                gssc, hssc = self._ssc_rows_jax(tfs, jv, jw, k_ssc, sl_ssc_f)
                gs.append(gssc @ e_sel.T)
                hs.append(hssc - 1e-3 * s.qp_margin_mm)
            if k_lim > 0:
                qa = q[nq_f:][j_sel]
                lo = q_min_j[j_sel]
                hi = q_max_j[j_sel]
                hl = has_lo_j[j_sel]
                hh = has_hi_j[j_sel]
                margin_hi = jnp.where(hh, hi - qa, jnp.inf)
                margin_lo = jnp.where(hl, qa - lo, jnp.inf)
                margin_lim = jnp.minimum(margin_hi, margin_lo)
                _, il = jax.lax.top_k((-margin_lim).astype(jnp.float32), k_lim)
                eye_m = jnp.eye(m, dtype=q.dtype)[nf + il]
                gs.append(jnp.concatenate([eye_m, -eye_m], axis=0))
                hs.append(
                    jnp.concatenate(
                        [
                            jnp.where(hh[il], (hi - qa)[il], 1e6),
                            jnp.where(hl[il], (qa - lo)[il], 1e6),
                        ],
                        axis=0,
                    )
                )

            g_all = jnp.concatenate(gs, axis=0) if gs else jnp.zeros((0, m), dtype=q.dtype)
            h_all = jnp.concatenate(hs, axis=0) if hs else jnp.zeros((0,), dtype=q.dtype)
            out_ft: dict[str, Any] = {
                "H": h_mat,
                "g": g_vec,
                "track": track_val,
                "Qv": qv,
                "bv": bv,
                "G": g_all,
                "h": h_all,
            }
            if use_ankle_cost:
                offsets = jnp.einsum("fij,fj->fi", tfs[ankle_ids, :3, :3], ankle_xyz)
                jac = point_jacobians(jv[ankle_ids], jw[ankle_ids], offsets)
                out_ft["ankle_xy"] = tfs[ankle_ids, :2, 3] + offsets[:, :2]
                out_ft["ankle_jac"] = jac[:, :2] @ e_sel.T
            if has_sup:
                assert self.support is not None
                _, sup_jac, sup_wn, sup_wt = self.support.selected_with_fk(tfs, jv, jw, ref)
                sup_jac = jnp.asarray(sup_jac, dtype=q.dtype).reshape(n_sup_f, 3, nv)
                sup_wn = jnp.asarray(sup_wn, dtype=q.dtype).reshape(n_sup_f)
                sup_wt = jnp.asarray(sup_wt, dtype=q.dtype).reshape(n_sup_f)
                if "support_mode" in ref:
                    sup_mode_f = jnp.rint(jnp.asarray(ref["support_mode"], dtype=q.dtype)).astype(
                        jnp.int32
                    )[sup_sides_j]
                    non_swing_f = sup_mode_f != 0
                    is_flat_f = sup_mode_f == 2
                else:
                    non_swing_f = jnp.ones((n_sup_f,), dtype=jnp.bool_)
                    is_flat_f = jnp.zeros((n_sup_f,), dtype=jnp.bool_)
                stable_n_f = non_swing_f & (sup_wn >= STABLE_SUPPORT_CONF)
                wt_eff_f = jnp.where(non_swing_f, jnp.clip(sup_wt, 0.0, 1.0), 0.0)
                stable_t_f = stable_n_f & (wt_eff_f >= STABLE_SUPPORT_CONF)

                pw_sup, j_sup_3d, sup_min_gap, sup_min_jz = self._support_points_and_min_jax(
                    tfs, jv, jw
                )
                # Linearized exact-min normal gap upper rows:
                # J_min_z dx <= max(band, base_gap) - min_gap.
                g_sup_up_raw = sup_min_jz @ e_sel.T
                h_sup_up_raw = (sup_band + sl_sup_gap_f) - sup_min_gap
                active_n_f = non_swing_f & (sup_wn > 0) if s.weak_support else stable_n_f
                out_ft["G_sup_up"] = jnp.where(active_n_f[:, None], g_sup_up_raw, 0.0)
                out_ft["h_sup_up"] = jnp.where(
                    active_n_f, h_sup_up_raw, jnp.asarray(1e6, dtype=q.dtype)
                )
                out_ft["sup_wt_eff"] = wt_eff_f
                out_ft["sup_J_xy_full"] = sup_jac[:, :2, :]
                out_ft["sup_stable_t"] = stable_t_f
                out_ft["sup_is_flat"] = is_flat_f
                out_ft["pw_sup"] = pw_sup
                out_ft["J_sup_xy"] = jnp.einsum("ndv,mv->ndm", j_sup_3d[:, :2, :], e_sel)
            return out_ft

        def _run_impl(
            q_win: Any,
            refs: dict[str, Any],
            dt: Any,
            slack_sc: Any,
            slack_ssc: Any,
            slack_pf: Any,
            slack_bf: Any,
            slack_sf: Any,
            v_cap_step: Any,
            root_cap_step: Any,
            j_sel: Any,
            pidx: Any,
            slack_sup_fl: Any = None,
            slack_sup_gap: Any = None,
            cap_sup_slip: Any = None,
            q_reference: Any = None,
        ) -> dict[str, Any]:
            if m_j > 0:
                dof_ids = jnp.concatenate([jnp.arange(nf, dtype=jnp.int32), nf + j_sel])
            else:
                dof_ids = jnp.arange(nf, dtype=jnp.int32)
            e_sel = jnp.eye(nv, dtype=q_win.dtype)[dof_ids]  # [m, nv]

            if has_sup:
                if "support_mode" in refs:
                    sup_mode_w = jnp.rint(
                        jnp.asarray(refs["support_mode"], dtype=q_win.dtype)
                    ).astype(jnp.int32)[:, sup_sides_j]
                    non_swing_w = sup_mode_w != 0
                    is_flat_w = sup_mode_w == 2
                else:
                    non_swing_w = jnp.ones((length, n_sup_f), dtype=jnp.bool_)
                    is_flat_w = jnp.zeros((length, n_sup_f), dtype=jnp.bool_)
                if "plant_w" in refs:
                    wn_w = jnp.asarray(refs["plant_w"], dtype=q_win.dtype)[:, sup_sides_j]
                    stable_n_w = non_swing_w & (wn_w >= STABLE_SUPPORT_CONF)
                else:
                    stable_n_w = jnp.zeros((length, n_sup_f), dtype=jnp.bool_)
                active_n_w = stable_n_w
                if s.weak_support and "plant_w" in refs:
                    # The same base excess feeds the linearization and every
                    # feasibility check. Never compound slack across repairs.
                    weak_w = non_swing_w & (wn_w > 0) & ~stable_n_w
                    active_n_w = stable_n_w | weak_w
                    allowance = _support_gap_allowance(
                        wn_w, float(self.support.release_speed), 1.0 / dt, xp=jnp
                    )
                    slack_sup_gap = slack_sup_gap + jnp.where(weak_w, allowance, 0.0)
                key = "support_tangent_w" if "support_tangent_w" in refs else "contact_w"
                if key in refs:
                    wt_w = jnp.asarray(refs[key], dtype=q_win.dtype)[:, sup_sides_j]
                    stable_t_w = stable_n_w & (wt_w >= STABLE_SUPPORT_CONF)
                else:
                    stable_t_w = jnp.zeros((length, n_sup_f), dtype=jnp.bool_)
                stable_t_step_w = stable_t_w[:-1] & stable_t_w[1:]
                flat_step_w = is_flat_w[:-1] & is_flat_w[1:]
                if use_ankle_cost:
                    down = non_swing_w[:, ankle_cols]
                    lift = down[:-1] & ~down[1:]
                    across_lift = lift[:-2] | lift[1:-1] | lift[2:]

            def violation(qs: Any) -> Any:
                v_frames = jax.vmap(
                    self._violation_frame_jax,
                    in_axes=(0, None, 0, 0, 0, 0, 0),
                )(
                    qs[sel_free],
                    pidx,
                    slack_sc[sel_free],
                    slack_ssc[sel_free],
                    slack_pf[sel_free],
                    slack_bf[sel_free],
                    slack_sf[sel_free],
                )
                out = jnp.max(v_frames)
                if has_sup:
                    tfs_all = jax.vmap(robot.joint_to_world_transforms)(qs)
                    tfs_s = tfs_all[:, sup_j_idx]
                    pw_all = tfs_s[:, :, :3, 3] + jnp.einsum(
                        "tnab,nb->tna", tfs_s[:, :, :3, :3], sup_pts_j
                    )
                    z_rel = pw_all[:, :, 2] - sup_floor_z
                    z_free = z_rel[sel_free]
                    # 1. Per-point support floor penetration on free frames.
                    out = jnp.maximum(
                        out, jnp.max(jnp.maximum(0.0, -z_free - slack_sup_fl[sel_free]))
                    )
                    # 2. Actual positive gap outside each active foot's envelope.
                    d_foot = jnp.stack(
                        [jnp.min(z_free[:, s0:s1], axis=1) for s0, s1 in self.support_slices],
                        axis=1,
                    )
                    gap_excess = jnp.maximum(0.0, d_foot - sup_band) - slack_sup_gap[sel_free]
                    if s.weak_support and "plant_w" in refs:
                        # Seed and line search each allow 0.5 * GUARD_TOL on
                        # top of the offset below. Do not spend this twice.
                        gap_excess += jnp.where(weak_w[sel_free], GUARD_TOL, 0.0)
                    gap_viol = jnp.max(
                        jnp.where(active_n_w[sel_free], jnp.maximum(0.0, gap_excess), 0.0)
                    )
                    out = jnp.maximum(out, jnp.maximum(0.0, gap_viol - 0.5 * GUARD_TOL))
                    # 3. Same-material-point XY slip during stable tangential support.
                    z_step = 0.5 * (z_rel[:-1] + z_rel[1:])
                    dp_xy = pw_all[1:, :, :2] - pw_all[:-1, :, :2]
                    disp_xy = jnp.sqrt(jnp.maximum(jnp.sum(dp_xy * dp_xy, axis=-1), 1e-18))
                    slip_tol_m = jnp.maximum(SUPPORT_SLIP_TOL_MPS * dt, GUARD_TOL)
                    v_slip_raw = jnp.zeros((), dtype=qs.dtype)
                    for f_idx, (s0, s1) in enumerate(self.support_slices):
                        zf = z_step[:, s0:s1]
                        zmin = jnp.min(zf, axis=1, keepdims=True)
                        thresh = jnp.where(
                            flat_step_w[:, f_idx : f_idx + 1],
                            max(0.5 * sup_band, 1e-4),
                            1e-4,
                        )
                        pt_ok = zf <= (zmin + thresh)
                        sv_f = jnp.where(
                            stable_t_step_w[:, f_idx : f_idx + 1] & pt_ok,
                            jnp.maximum(0.0, disp_xy[:, s0:s1] - cap_sup_slip[:, s0:s1]),
                            0.0,
                        )
                        v_slip_raw = jnp.maximum(v_slip_raw, jnp.max(sv_f))
                    out = jnp.maximum(out, jnp.maximum(0.0, v_slip_raw - 0.5 * slip_tol_m))
                return out

            def one_iter(carry: Any, _: Any) -> tuple[Any, dict[str, Any]]:
                q_cur, ws, v_cur = carry
                sup_axes = (0, 0) if has_sup else (None, None)
                ft = jax.vmap(
                    frame_terms,
                    in_axes=(0, 0, None, None, None, None, 0, 0, 0, 0, 0, *sup_axes),
                )(
                    q_cur,
                    refs,
                    dt,
                    e_sel,
                    j_sel,
                    pidx,
                    slack_sc,
                    slack_ssc,
                    slack_pf,
                    slack_bf,
                    slack_sf,
                    slack_sup_fl,
                    slack_sup_gap,
                )
                dbar = jax.vmap(robot.difference)(q_cur[:-1], q_cur[1:])  # [L-1, nv]

                P = inv_r * jnp.einsum("tk,tl,tij->kilj", xb_j, xb_j, ft["H"])
                g = inv_r * jnp.einsum("tk,ti->ki", xb_j, ft["g"])
                if use_ankle_cost:
                    # Differentiate the whole FK linearization J(t) B(t).
                    # D3(B) alone misses changes of the ankle Jacobian.
                    dx = jnp.einsum("tfdi,tk->tfdki", ft["ankle_jac"], xb_j)
                    dj = jnp.diff(dx, n=3, axis=0) * across_lift[:, :, None, None, None]
                    residual = jnp.diff(ft["ankle_xy"], n=3, axis=0)
                    a_xy = dj.reshape(-1, n_var)
                    P += ankle_weight * (a_xy.T @ a_xy).reshape(k_b, m, k_b, m)
                    g += ankle_weight * (a_xy.T @ residual.reshape(-1)).reshape(k_b, m)

                qv = ft["Qv"][1:]
                bv_step = ft["bv"][1:]
                if has_sup:
                    # Smooth tangential velocity fidelity on steps where both frames have XY lock.
                    wt_step = jnp.minimum(ft["sup_wt_eff"][:-1], ft["sup_wt_eff"][1:])
                    w_tan_sc = jnp.sqrt(
                        jnp.asarray(_SUPPORT_TAN_COST_WEIGHT * self.scale_sq, dtype=P.dtype)
                    )
                    wr_tan = (
                        (w_tan_sc * wt_step)[:, :, None, None] * ft["sup_J_xy_full"][1:]
                    ).reshape(n_steps, 2 * n_sup_f, nv)
                    qv = qv + jnp.einsum("tki,tkj->tij", wr_tan, wr_tan)
                if (
                    root_w > 0.0
                    and nf >= 3
                    and "root_vel_ref" not in refs
                    and "root_vel" not in refs
                    and pelvis_idx is not None
                    and "pos" in refs
                ):
                    d_root_ref = refs["pos"][1:, pelvis_idx] - refs["pos"][:-1, pelvis_idx]
                    bv_step = bv_step.at[:, :3].add(root_w * d_root_ref)
                qv_s = jnp.einsum("ai,tij,bj->tab", e_sel, qv, e_sel)
                P = P + r_fps * jnp.einsum("tk,tl,tij->kilj", d1_j, d1_j, qv_s)
                g = (
                    g
                    + r_fps * jnp.einsum("tk,ai,tij,tj->ka", d1_j, e_sel, qv, dbar)
                    - r_fps * jnp.einsum("tk,ai,ti->ka", d1_j, e_sel, bv_step)
                )

                a_bar = (dbar[1:] - dbar[:-1]) @ e_sel.T
                j_bar = a_bar[1:] - a_bar[:-1]
                eye_m = jnp.eye(m, dtype=P.dtype)[None, :, None, :]
                P = P + m_smooth_j[:, None, :, None] * eye_m
                g = g + w_acc_eff * (d2_j.T @ a_bar) + w_jrk_eff * (d3_j.T @ j_bar)
                P = P + w_stp_eff * xb_gram_j[:, None, :, None] * eye_m
                P_flat = P.reshape(n_var, n_var)
                g_flat = g.reshape(n_var)

                gsel: list[Any] = []
                hsel: list[Any] = []
                if n_row_frame > 0 and n_active > 0:
                    gf = ft["G"][sel_active]
                    hf = ft["h"][sel_active]
                    g1 = jnp.einsum("trv,tk->trkv", gf, basis_active_j)
                    for lo_r, hi_r, r_win in (
                        (0, k_fl, s.window_floor_rows),
                        (k_fl, k_fl + k_sc_total, s.window_sc_rows),
                        (k_fl + k_sc_total, n_row_frame, s.window_limit_rows),
                    ):
                        if hi_r <= lo_r or r_win <= 0:
                            continue
                        # Transpose (frame, row) -> (row, frame) before top_k so tied margins
                        # break round-robin across all active frames instead of starving later ones.
                        gk = jnp.swapaxes(g1[:, lo_r:hi_r], 0, 1).reshape(-1, n_var)
                        hk = jnp.swapaxes(hf[:, lo_r:hi_r], 0, 1).reshape(-1)
                        if r_win >= hk.shape[0]:
                            gsel.append(gk)
                            hsel.append(hk)
                        else:
                            _, ik = jax.lax.top_k((-hk).astype(jnp.float32), int(r_win))
                            gsel.append(gk[ik])
                            hsel.append(hk[ik])

                if has_sup_up:
                    g_su = jnp.einsum(
                        "trv,tk->trkv", ft["G_sup_up"][sel_active], basis_active_j
                    ).reshape(-1, n_var)
                    h_su = ft["h_sup_up"][sel_active].reshape(-1)
                    gsel.append(g_su)
                    hsel.append(h_su)

                if k_tan_pairs > 0:
                    xb_0 = xb_j[active_steps_j]
                    xb_1 = xb_j[active_steps_j + 1]
                    ar_s = jnp.arange(n_active_steps)
                    g_tan_list: list[Any] = []
                    h_tan_list: list[Any] = []
                    h_min_list: list[Any] = []
                    for f_idx, (s0, s1) in enumerate(self.support_slices):
                        pw_0 = ft["pw_sup"][active_steps_j, s0:s1]
                        pw_1 = ft["pw_sup"][active_steps_j + 1, s0:s1]
                        z_st = 0.5 * (pw_0[:, :, 2] + pw_1[:, :, 2]) - sup_floor_z
                        z_min = jnp.min(z_st, axis=1, keepdims=True)
                        flat_st = (
                            ft["sup_is_flat"][active_steps_j, f_idx]
                            & ft["sup_is_flat"][active_steps_j + 1, f_idx]
                        )
                        thresh = jnp.where(flat_st[:, None], max(0.5 * sup_band, 1e-4), 1e-4)
                        pt_ok = z_st <= (z_min + thresh)
                        dp_all = pw_1[:, :, :2] - pw_0[:, :, :2]
                        disp_cur = jnp.sqrt(jnp.maximum(jnp.sum(dp_all * dp_all, axis=-1), 1e-18))
                        cap_sl = cap_sup_slip[active_steps_j, s0:s1]
                        i_sel = jnp.argmax(jnp.where(pt_ok, disp_cur - cap_sl, -1e9), axis=1)
                        dp_sel = dp_all[ar_s, i_sel]
                        cap_sel = cap_sl[ar_s, i_sel]
                        j0_sel = ft["J_sup_xy"][active_steps_j, s0 + i_sel]
                        j1_sel = ft["J_sup_xy"][active_steps_j + 1, s0 + i_sel]
                        g_dp = (
                            jnp.einsum("sk,sdm->sdkm", xb_1, j1_sel)
                            - jnp.einsum("sk,sdm->sdkm", xb_0, j0_sel)
                        ).reshape(n_active_steps, 2, n_var)
                        g_oct = jnp.einsum("od,sdv->sov", oct_dirs_j, g_dp)
                        proj_cur = jnp.einsum("od,sd->so", oct_dirs_j, dp_sel)
                        h_oct_raw = cap_sel[:, None] - proj_cur
                        st_f = (
                            ft["sup_stable_t"][active_steps_j, f_idx]
                            & ft["sup_stable_t"][active_steps_j + 1, f_idx]
                        )
                        g_oct_f = jnp.where(st_f[:, None, None], g_oct, 0.0)
                        h_oct_f = jnp.where(
                            st_f[:, None], h_oct_raw, jnp.asarray(1e6, dtype=P.dtype)
                        )
                        g_tan_list.append(g_oct_f)
                        h_tan_list.append(h_oct_f)
                        h_min_list.append(jnp.min(h_oct_f, axis=1))
                    # Interleave (step, foot) so tied margins never starve one foot.
                    g_tan_all = jnp.stack(g_tan_list, axis=1).reshape(
                        n_active_steps * n_sup_f, 8, n_var
                    )
                    h_tan_all = jnp.stack(h_tan_list, axis=1).reshape(n_active_steps * n_sup_f, 8)
                    h_tan_min = jnp.stack(h_min_list, axis=1).reshape(n_active_steps * n_sup_f)
                    if k_tan_pairs >= n_active_steps * n_sup_f:
                        gsel.append(g_tan_all.reshape(-1, n_var))
                        hsel.append(h_tan_all.reshape(-1))
                    else:
                        _, itan = jax.lax.top_k((-h_tan_min).astype(jnp.float32), k_tan_pairs)
                        gsel.append(g_tan_all[itan].reshape(-1, n_var))
                        hsel.append(h_tan_all[itan].reshape(-1))

                if has_speed:
                    d_act = dbar[:, nf + j_sel]
                    caps = v_cap_step[:, j_sel]
                    sl_sp = jnp.minimum(caps - d_act, caps + d_act).reshape(-1)
                    k_sp = min(int(s.window_speed_rows), sl_sp.shape[0])
                    _, isp = jax.lax.top_k((-sl_sp).astype(jnp.float32), k_sp)
                    st_idx, jj_idx = isp // m_j, isp % m_j
                    g_sp = (
                        d1_j[st_idx][:, :, None]
                        * jnp.eye(m, dtype=P.dtype)[nf + jj_idx][:, None, :]
                    ).reshape(-1, n_var)
                    dsel = d_act.reshape(-1)[isp]
                    csel = caps.reshape(-1)[isp]
                    gsel.extend([g_sp, -g_sp])
                    hsel.extend([csel - dsel, csel + dsel])

                if k_rc_steps > 0:
                    d_rot = dbar[:, 3:6]  # [n_steps, 3]
                    proj = d_rot @ root_dirs_j.T  # [n_steps, 26]
                    cap_poly = root_cap_step / root_poly_radius  # [n_steps]
                    sl_rc = cap_poly[:, None] - proj  # [n_steps, 26]
                    sl_step_min = jnp.min(sl_rc, axis=1)
                    _, irc = jax.lax.top_k((-sl_step_min).astype(jnp.float32), k_rc_steps)
                    # Build rows for all 26 polytope directions at the tightest steps.
                    e_rot = jnp.eye(m, dtype=P.dtype)[3:6]  # [3, m]
                    dir_m = root_dirs_j @ e_rot  # [26, m]
                    g_rc = (d1_j[irc][:, None, :, None] * dir_m[None, :, None, :]).reshape(
                        -1, n_var
                    )
                    h_rc = sl_rc[irc].reshape(-1)
                    gsel.append(g_rc)
                    hsel.append(h_rc)

                if gsel:
                    g_mat = jnp.concatenate(gsel, axis=0)
                    h_vec = jnp.concatenate(hsel, axis=0)
                    res = eqp.solve(
                        P_flat,
                        g_flat,
                        g_mat,
                        h_vec,
                        penalty=eff_pen,
                        eps_abs=s.qp_eps,
                        target_kappa=0.0,
                        ruiz=s.qp_ruiz,
                        max_iter=s.qp_max_iter or None,
                        warm_start=(
                            jnp.zeros_like(g_flat),
                            jnp.zeros((0,), dtype=g_flat.dtype),
                            ws,
                        ),
                    )
                    ok1 = (res.converged != 0) & jnp.all(jnp.isfinite(res.x))
                    if not s.qp_ruiz:

                        def _keep_qp(_):
                            return res.x, res.z, res.iters, jnp.asarray(True)

                        def _ruiz_qp(_):
                            r2 = eqp.solve(
                                P_flat,
                                g_flat,
                                g_mat,
                                h_vec,
                                penalty=eff_pen,
                                eps_abs=s.qp_eps,
                                target_kappa=0.0,
                                ruiz=True,
                                max_iter=s.qp_max_iter or None,
                                warm_start=None,
                            )
                            ok2 = (r2.converged != 0) & jnp.all(jnp.isfinite(r2.x))
                            return (
                                jnp.where(ok2, r2.x, jnp.zeros_like(res.x)),
                                jnp.where(ok2, r2.z, jnp.zeros_like(ws)),
                                r2.iters,
                                ok2,
                            )

                        rx, rz, iters, qp_ok = jax.lax.cond(ok1, _keep_qp, _ruiz_qp, None)
                    else:
                        rx = jnp.where(ok1, res.x, jnp.zeros_like(res.x))
                        rz = jnp.where(ok1, res.z, jnp.zeros_like(ws))
                        iters = res.iters
                        qp_ok = ok1
                    sol_x = jnp.where(qp_ok & jnp.all(jnp.isfinite(rx)), rx, jnp.zeros_like(rx))
                    ws_next = jnp.where(qp_ok & jnp.all(jnp.isfinite(rz)), rz, jnp.zeros_like(ws))
                else:
                    sol_x = jnp.linalg.solve(
                        P_flat + 1e-8 * jnp.eye(n_var, dtype=P_flat.dtype), -g_flat
                    )
                    qp_ok = jnp.all(jnp.isfinite(sol_x))
                    sol_x = jnp.where(qp_ok, sol_x, jnp.zeros_like(sol_x))
                    ws_next = ws
                    iters = jnp.asarray(1, dtype=jnp.int32)

                x_step = (xb_j @ sol_x.reshape(k_b, m)) @ e_sel  # [L, nv]
                v_ok = jnp.maximum(v_cur, 0.5 * GUARD_TOL)

                def _step(alpha: Any) -> Any:
                    return jax.vmap(lambda qq, xx: robot.integrate(qq, xx, alpha))(q_cur, x_step)

                def _shorter(state: Any) -> Any:
                    alpha_new = 0.5 * state[0]
                    q_a = _step(alpha_new)
                    return alpha_new, q_a, violation(q_a)

                min_alpha = 1.0 / 64.0 if has_sup else 0.125
                q_one = _step(1.0)
                _, q_trial, v_trial = jax.lax.while_loop(
                    lambda state: (state[2] > v_ok) & (state[0] > min_alpha),
                    _shorter,
                    (jnp.asarray(1.0, dtype=x_step.dtype), q_one, violation(q_one)),
                )
                accept_step = (
                    qp_ok
                    & jnp.all(jnp.isfinite(q_trial))
                    & jnp.isfinite(v_trial)
                    & (v_trial <= v_ok)
                )
                q_new = jnp.where(accept_step, q_trial, q_cur)
                v_new = jnp.where(accept_step, v_trial, v_cur)
                return (q_new, ws_next, v_new), {
                    "track": ft["track"],
                    "iters": iters,
                    "qp_ok": qp_ok,
                    "step_accepted": accept_step,
                }

            n_rows = (
                (
                    min(s.window_floor_rows, n_active * k_fl)
                    if (k_fl > 0 and n_active > 0 and s.window_floor_rows > 0)
                    else 0
                )
                + (
                    min(s.window_sc_rows, n_active * k_sc_total)
                    if (k_sc_total > 0 and n_active > 0 and s.window_sc_rows > 0)
                    else 0
                )
                + (
                    min(s.window_limit_rows, n_active * 2 * k_lim)
                    if (k_lim > 0 and n_active > 0 and s.window_limit_rows > 0)
                    else 0
                )
                + (n_active * n_sup_f if has_sup_up else 0)
                + (8 * k_tan_pairs if k_tan_pairs > 0 else 0)
                + (2 * min(s.window_speed_rows, n_steps * m_j) if has_speed else 0)
                + (26 * k_rc_steps if k_rc_steps > 0 else 0)
            )
            ws0 = jnp.zeros((n_rows,), dtype=q_win.dtype)
            v_start = violation(q_win)
            seed_alpha: Any = None
            if has_sup:
                # Backtrack an infeasible smoothed seed toward q_reference so a
                # feasible fraction is retained instead of discarding the seed.
                v_ref = violation(q_reference)
                seed_tol = jnp.asarray(0.5 * GUARD_TOL, dtype=q_win.dtype)
                v_seed_ok = jnp.where(
                    jnp.isfinite(v_ref), jnp.maximum(v_ref, seed_tol), seed_tol
                )
                seed_finite = jnp.all(jnp.isfinite(q_win))
                q_seed_init = jnp.where(seed_finite, q_win, q_reference)
                v_seed_init = jnp.where(seed_finite, v_start, v_ref)
                d_seed = jax.vmap(robot.difference)(q_reference, q_seed_init)
                min_seed_alpha = jnp.asarray(1.0 / 64.0, dtype=q_win.dtype)
                half_alpha = jnp.asarray(0.5, dtype=q_win.dtype)

                def _seed_cond(state: Any) -> Any:
                    alpha, q_s, v_s = state
                    ok = jnp.all(jnp.isfinite(q_s)) & jnp.isfinite(v_s) & (v_s <= v_seed_ok)
                    return seed_finite & (~ok) & (alpha > min_seed_alpha)

                def _seed_body(state: Any) -> Any:
                    alpha_new = half_alpha * state[0]
                    q_a = jax.vmap(lambda qq, dx: robot.integrate(qq, dx, alpha_new))(
                        q_reference, d_seed
                    )
                    return alpha_new, q_a, violation(q_a)

                alpha_try, q_try, v_try = jax.lax.while_loop(
                    _seed_cond,
                    _seed_body,
                    (jnp.asarray(1.0, dtype=q_win.dtype), q_seed_init, v_seed_init),
                )
                feasible = (
                    seed_finite
                    & jnp.all(jnp.isfinite(q_try))
                    & jnp.isfinite(v_try)
                    & (v_try <= v_seed_ok)
                )
                q_win = jnp.where(feasible, q_try, q_reference)
                v_start = jnp.where(feasible, v_try, v_ref)
                seed_alpha = jnp.where(
                    feasible, alpha_try, jnp.asarray(0.0, dtype=q_win.dtype)
                )
            (q_out, _, _), hist = jax.lax.scan(
                one_iter, (q_win, ws0, v_start), None, length=s.iterations
            )
            out_sqp: dict[str, Any] = {
                "q": q_out,
                "track0": hist["track"][0],
                "track": hist["track"][-1],
                "qp_iters": hist["iters"],
                "qp_ok": hist["qp_ok"],
                "step_accepted": hist["step_accepted"],
            }
            if has_sup:
                out_sqp["seed_alpha"] = seed_alpha
            return out_sqp

        if has_sup:

            def run_support(
                q_win: Any,
                refs: dict[str, Any],
                dt: Any,
                slack_sc: Any,
                slack_ssc: Any,
                slack_pf: Any,
                slack_bf: Any,
                slack_sf: Any,
                v_cap_step: Any,
                root_cap_step: Any,
                j_sel: Any,
                pidx: Any,
                slack_sup_fl: Any,
                slack_sup_gap: Any,
                cap_sup_slip: Any,
                q_reference: Any,
            ) -> dict[str, Any]:
                return _run_impl(
                    q_win,
                    refs,
                    dt,
                    slack_sc,
                    slack_ssc,
                    slack_pf,
                    slack_bf,
                    slack_sf,
                    v_cap_step,
                    root_cap_step,
                    j_sel,
                    pidx,
                    slack_sup_fl=slack_sup_fl,
                    slack_sup_gap=slack_sup_gap,
                    cap_sup_slip=cap_sup_slip,
                    q_reference=q_reference,
                )

            return run_support

        def run(
            q_win: Any,
            refs: dict[str, Any],
            dt: Any,
            slack_sc: Any,
            slack_ssc: Any,
            slack_pf: Any,
            slack_bf: Any,
            slack_sf: Any,
            v_cap_step: Any,
            root_cap_step: Any,
            j_sel: Any,
            pidx: Any,
        ) -> dict[str, Any]:
            return _run_impl(
                q_win,
                refs,
                dt,
                slack_sc,
                slack_ssc,
                slack_pf,
                slack_bf,
                slack_sf,
                v_cap_step,
                root_cap_step,
                j_sel,
                pidx,
            )

        return run


def _get_kernels(solver_wrap: Any, settings: WindowRepairSettings) -> _WindowRepairKernels:
    kkey = _kernel_settings_key(settings)
    lock = getattr(solver_wrap, "lock", None)

    def _lookup() -> _WindowRepairKernels:
        per = getattr(solver_wrap, "_window_repair_kernels", None)
        if not isinstance(per, OrderedDict):
            per = OrderedDict()
            solver_wrap._window_repair_kernels = per
        cached = per.get(kkey)
        if cached is not None:
            per.move_to_end(kkey)
            return cached
        created = _WindowRepairKernels(solver_wrap, settings)
        per[kkey] = created
        if len(per) > _MAX_KERNELS_PER_SOLVER:
            per.popitem(last=False)
        return created

    if lock is not None:
        with lock:
            return _lookup()
    return _lookup()


class _ClipState:
    """Per-clip detector/guard caches storing per-element clearances lazily by frame."""

    def __init__(
        self,
        k: _WindowRepairKernels,
        s: WindowRepairSettings,
        q_sol: NDArray[np.float64],
        frames: dict[str, NDArray],
        fps: float,
    ) -> None:
        from scipy.ndimage import maximum_filter1d

        self.k = k
        self.q_sol = q_sol
        self.fps = float(fps)
        self.tf = k.link_poses(q_sol)
        self.jp, self.jr = link_jerks(self.tf[..., :3, 3], self.tf[..., :3, :3], fps=self.fps)

        # Target jerks directly from frames["pos"] and frames["rmat"] mapped to each detector link.
        tp = np.asarray(frames["pos"], dtype=np.float64)[:, k.ref_pos_idx]
        tr = np.asarray(frames["rmat"], dtype=np.float64)[:, k.ref_rot_idx]
        hp, hr = link_jerks(tp, tr, fps=self.fps)
        # Constant ~+-67 ms neighborhood across 30/60/120 Hz (5 frames at 30 Hz).
        self.nb_footprint = max(5, 2 * round(2.0 * self.fps / 30.0) + 1)
        self.gp = s.detect_ratio * np.maximum(
            np.median(hp, axis=0, keepdims=True),
            maximum_filter1d(hp, self.nb_footprint, axis=0, mode="nearest"),
        )
        self.gr = s.detect_ratio * np.maximum(
            np.median(hr, axis=0, keepdims=True),
            maximum_filter1d(hr, self.nb_footprint, axis=0, mode="nearest"),
        )

        self.keys = list(k.keys)
        self.base_rows: dict[str, dict[int, NDArray[np.float64]]] = {kk: {} for kk in self.keys}
        self.cur_rows: dict[str, dict[int, NDArray[np.float64]]] = {kk: {} for kk in self.keys}
        self.base_tf: NDArray[np.float64] | None = None
        self.support_stable_n: NDArray[np.bool_] | None = None
        self.support_stable_t: NDArray[np.bool_] | None = None
        self.support_is_flat: NDArray[np.bool_] | None = None
        self.support_stable_any: NDArray[np.bool_] | None = None
        self.base_sup_cap_disp: NDArray[np.float64] | None = None
        if k.has_support:
            self.base_tf = self.tf.copy()
            normal_w, st_t, is_flat, ok_sup = _support_weights_np(
                k.support_side_indices, frames, 0, len(q_sol)
            )
            if ok_sup:
                st_n = normal_w >= STABLE_SUPPORT_CONF
                self.support_stable_n = st_n
                self.support_stable_t = st_t
                self.support_is_flat = is_flat
                self.support_stable_any = st_n.any(axis=1)
            _, base_disp = k._support_step_disp_np(self.tf)
            self.base_sup_cap_disp = np.maximum(k.support_tangent_speed / self.fps, base_disp)

    def base_at(self, idx: NDArray[np.int64]) -> dict[str, NDArray[np.float64]]:
        idx_list = [int(i) for i in idx.tolist()]
        if not self.keys or not idx_list:
            return {}
        first_map = self.base_rows[self.keys[0]]
        missing = sorted({i for i in idx_list if i not in first_map})
        if missing:
            miss_arr = np.asarray(missing, dtype=np.int64)
            tf_src = self.base_tf if self.base_tf is not None else self.tf
            vals = self.k.values_np(tf_src[miss_arr], q=self.q_sol[miss_arr])
            for kk in self.keys:
                row_map = self.base_rows[kk]
                arr = vals[kk]
                for pos, frame_i in enumerate(missing):
                    row_map[frame_i] = arr[pos]
        return {kk: np.stack([self.base_rows[kk][i] for i in idx_list], axis=0) for kk in self.keys}

    def cur_at(self, idx: NDArray[np.int64]) -> dict[str, NDArray[np.float64]]:
        idx_list = [int(i) for i in idx.tolist()]
        if not self.keys or not idx_list:
            return {}
        first_cur = self.cur_rows[self.keys[0]]
        missing = sorted({i for i in idx_list if i not in first_cur})
        if missing:
            base_miss = self.base_at(np.asarray(missing, dtype=np.int64))
            for kk in self.keys:
                cur_map = self.cur_rows[kk]
                arr = base_miss[kk]
                for pos, frame_i in enumerate(missing):
                    cur_map[frame_i] = arr[pos]
        return {kk: np.stack([self.cur_rows[kk][i] for i in idx_list], axis=0) for kk in self.keys}

    def keep(
        self,
        a: int,
        b: int,
        lo: int,
        tf: NDArray[np.float64],
        vals: dict[str, NDArray[np.float64]],
    ) -> None:
        self.tf[lo : lo + len(tf)] = tf
        for kk in self.keys:
            cur_map = self.cur_rows[kk]
            arr = vals[kk]
            for offset, frame_i in enumerate(range(a, b)):
                cur_map[frame_i] = arr[offset]
        n = len(self.tf)
        s0, s1 = max(a - 3, 0), min(b + 3, n)
        jp, jr = link_jerks(self.tf[s0:s1, :, :3, 3], self.tf[s0:s1, :, :3, :3], fps=self.fps)
        if s1 - s0 >= 5:
            self.jp[s0 + 1 : s1 - 2] = jp[1:-2]
            self.jr[s0 + 1 : s1 - 2] = jr[1:-2]


def _detect(
    k: _WindowRepairKernels,
    s: WindowRepairSettings,
    q: NDArray[np.float64],
    st: _ClipState,
    fps: float,
    valid_lo: int,
    valid_hi: int,
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    from scipy.ndimage import maximum_filter1d

    jp, jr = st.jp, st.jr
    pop = ((jp > st.gp) & (jp >= s.detect_mps3)) | ((jr > st.gr) & (jr >= s.detect_deg_per_s3))
    frame_pop = pop.any(axis=1)
    # Mask out n_init / n_stab padding frames so only real trajectory frames trigger repair.
    if valid_lo > 0:
        frame_pop[:valid_lo] = False
    if valid_hi < len(frame_pop):
        frame_pop[valid_hi:] = False

    if s.causes == "constraint" and frame_pop.any():
        n = len(q)
        near = np.flatnonzero(
            maximum_filter1d(frame_pop.astype(np.int8), st.nb_footprint, mode="constant").astype(
                bool
            )
        )
        act = np.zeros(len(near), dtype=bool)
        lo_idx = np.maximum(near - 1, 0)
        if k.n_act > 0:
            joints = q[:, k.nq_f :]
            if k.v_cap is not None:
                vel = np.abs(joints[near] - joints[lo_idx]) * fps
                act |= (vel >= 0.98 * k.v_cap[None, :]).any(axis=1) & (near > 0)
            near_lo = k.has_lo & (joints[near] <= k.q_min + 1e-3)
            near_hi = k.has_hi & (joints[near] >= k.q_max - 1e-3)
            act |= (near_lo | near_hi).any(axis=1)
        near_thresh = s.near_mm * 1e-3
        cur_near: dict[str, NDArray[np.float64]] = {}
        if st.keys:
            cur_near = st.cur_at(near)
            for kk in st.keys:
                act |= cur_near[kk].min(axis=-1) < near_thresh
        if (
            st.support_stable_n is not None
            and st.support_stable_t is not None
            and st.support_is_flat is not None
            and "support_floor" in cur_near
        ):
            # Trigger on support constraints only when a stance bound is near/violated on a
            # foot coupled to a popped link, never unconditionally on every stance frame.
            pop_valid = pop.copy()
            if valid_lo > 0:
                pop_valid[:valid_lo] = False
            if valid_hi < len(pop_valid):
                pop_valid[valid_hi:] = False
            pop_near_link = maximum_filter1d(
                pop_valid.astype(np.int8), st.nb_footprint, axis=0, mode="constant"
            ).astype(bool)[near]
            gap_near = k._support_foot_gaps_np(cur_near["support_floor"])
            pw_cur = k._support_points_world_np(st.tf[near])
            pw_prev = k._support_points_world_np(st.tf[lo_idx])
            z_mid = 0.5 * (pw_cur[:, :, 2] + pw_prev[:, :, 2]) - k.support_floor_z
            speed_xy = np.linalg.norm(pw_cur[:, :, :2] - pw_prev[:, :, :2], axis=-1) * float(fps)
            slip_thresh = max(0.98 * k.support_tangent_speed, 1e-6)
            for f_idx, (s0, s1) in enumerate(k.support_slices):
                coupled = pop_near_link[:, k.support_foot_links[f_idx]].any(axis=1)
                if not np.any(coupled):
                    continue
                up_near = st.support_stable_n[near, f_idx] & (
                    (k.support_band - gap_near[:, f_idx]) < near_thresh
                )
                zf = z_mid[:, s0:s1]
                zmin = zf.min(axis=1, keepdims=True)
                flat_st = st.support_is_flat[lo_idx, f_idx] & st.support_is_flat[near, f_idx]
                thresh = np.where(flat_st[:, None], max(0.5 * k.support_band, 1e-4), 1e-4)
                pt_ok = zf <= (zmin + thresh)
                slip_f = np.where(pt_ok, speed_xy[:, s0:s1], 0.0).max(axis=1)
                st_t_f = (
                    st.support_stable_t[lo_idx, f_idx]
                    & st.support_stable_t[near, f_idx]
                    & (near > 0)
                )
                slip_near = st_t_f & (slip_f >= slip_thresh)
                act |= coupled & (up_near | slip_near)
        active = np.zeros(n, dtype=bool)
        active[near[act]] = True
        frame_pop &= maximum_filter1d(
            active.astype(np.int8), st.nb_footprint, mode="nearest"
        ).astype(bool)

    link_score = np.where(pop, np.maximum(jp / s.detect_mps3, jr / s.detect_deg_per_s3), 0.0)
    return np.flatnonzero(frame_pop).astype(np.int64), link_score


def plan_windows(
    pops: NDArray[np.int64],
    n_frames: int,
    settings: WindowRepairSettings,
    *,
    valid_lo: int = 0,
    valid_hi: int | None = None,
) -> list[tuple[int, int, int, int]]:
    """Cluster pop indices into non-empty ``(a, b, first_pop, last_pop)`` windows."""
    s = settings
    w = 2 * s.half_window + 1
    end_hi = n_frames if valid_hi is None else min(n_frames, int(valid_hi))
    lo = max(s.context, int(valid_lo))
    hi = min(n_frames - s.context, end_hi) - w
    if hi < lo or len(pops) == 0:
        return []
    out: list[tuple[int, int, int, int]] = []
    sorted_pops = np.sort(pops)
    i = 0
    cluster_gap = w - 2 * max(2, s.half_window // 2)
    while i < len(sorted_pops):
        j = i
        while j + 1 < len(sorted_pops) and int(sorted_pops[j + 1] - sorted_pops[i]) <= cluster_gap:
            j += 1
        center = int(sorted_pops[i] + sorted_pops[j]) // 2
        offset = s.half_window if s.lead < 0 else s.lead
        a = int(np.clip(center - offset, lo, hi))
        out.append((a, a + w, int(sorted_pops[i]), int(sorted_pops[j])))
        i = j + 1
    return out


def _window_start(
    q_win: NDArray[np.float64],
    s: WindowRepairSettings,
    k: _WindowRepairKernels,
    pop_score: NDArray[np.float64],
    stance_chain: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    start = _smooth_start(q_win, s, k.nq_f)
    opt_idx = np.flatnonzero(k.optimizable)
    m_j = min(int(s.joints), len(opt_idx))
    if m_j == 0:
        if k.n_act > 0:
            start[:, k.nq_f :] = q_win[:, k.nq_f :]
        return start, np.zeros((0,), dtype=np.int64)
    moved = np.abs(start[:, k.nq_f + opt_idx] - q_win[:, k.nq_f + opt_idx]).max(axis=0)
    chain = (k.chain_of_link[:, opt_idx] * pop_score[:, None]).max(axis=0)
    if stance_chain is not None and k.nf > 0 and len(pop_score) > 0:
        root_pop = float(pop_score[0])
        if root_pop > 0.0:
            chain = np.maximum(chain, 0.5 * root_pop * stance_chain[opt_idx])
    order = np.lexsort((-moved, -chain))
    j_sel = np.sort(opt_idx[order[:m_j]]).astype(np.int64)
    keep = np.setdiff1d(np.arange(k.n_act), j_sel)
    if len(keep):
        start[:, k.nq_f + keep] = q_win[:, k.nq_f + keep]
    return start, j_sel


def _guard_support(  # noqa: PLR0911 - early exits report the first failing invariant
    k: _WindowRepairKernels,
    cand: NDArray[np.float64],
    q_sol: NDArray[np.float64],
    a: int,
    b: int,
    fps: float,
    base_vals: dict[str, NDArray[np.float64]],
    vals: dict[str, NDArray[np.float64]],
    tf_new: NDArray[np.float64],
    lo: int,
    frames: dict[str, NDArray],
    tf_base: NDArray[np.float64] | None,
) -> str:
    """Reject worsened actual per-foot positive gap outside band or added stance slip."""
    lo_s, hi_s = max(a - 1, 0), min(b + 1, len(cand))
    normal_w, stable_t, is_flat, ok_sup = _support_weights_np(
        k.support_side_indices, frames, lo_s, hi_s
    )
    if not ok_sup:
        return "nonfinite"

    # 1. Even a fading stance must not acquire a large gap in one repair.
    # Grant up to one frame of release, tapering to the strict stable bound.
    # A true swing has no normal constraint. Use the physical per-frame speed.
    weight = normal_w[a - lo_s : b - lo_s]
    tf_b_slice: NDArray[np.float64] | None = None
    if np.any(weight > 0.0):
        sf_new = vals["support_floor"]
        sf_old = base_vals.get("support_floor")
        if sf_old is None:
            tf_b_slice = (
                tf_base[lo_s:hi_s] if tf_base is not None else k.link_poses(q_sol[lo_s:hi_s])
            )
            if not np.all(np.isfinite(tf_b_slice)):
                return "nonfinite"
            sf_old = (
                k._support_points_world_np(tf_b_slice[a - lo_s : b - lo_s])[:, :, 2]
                - k.support_floor_z
            )
        gap_new = k._support_foot_gaps_np(sf_new)
        gap_old = k._support_foot_gaps_np(sf_old)
        if not (np.all(np.isfinite(gap_new)) and np.all(np.isfinite(gap_old))):
            return "nonfinite"
        excess_new = np.maximum(0.0, gap_new - k.support_band)
        excess_old = np.maximum(0.0, gap_old - k.support_band)
        allowance = _support_gap_allowance(
            weight, float(k.support.release_speed), float(fps), xp=np
        )
        worse_gap = np.where(weight > 0.0, excess_new - excess_old, 0.0)
        violation = worse_gap - allowance
        if np.any(violation > 0.0):
            t_rel, f_idx = np.unravel_index(int(np.argmax(violation)), violation.shape)
            return f"support_gap:{1e3 * float(worse_gap[t_rel, f_idx]):.2f}mm@{a + int(t_rel)}"

    # 2. Same-material-point XY slip during stable tangential support including window boundaries.
    if hi_s - lo_s > 1:
        stable_t_step = stable_t[:-1] & stable_t[1:]
        if np.any(stable_t_step):
            tf_n_s = tf_new[lo_s - lo : hi_s - lo]
            if tf_b_slice is None:
                tf_b_slice = (
                    tf_base[lo_s:hi_s] if tf_base is not None else k.link_poses(q_sol[lo_s:hi_s])
                )
            if not np.all(np.isfinite(tf_b_slice)):
                return "nonfinite"
            z_step_new, disp_new = k._support_step_disp_np(tf_n_s)
            _, disp_old = k._support_step_disp_np(tf_b_slice)
            speed_new = disp_new * float(fps)
            speed_old = disp_old * float(fps)
            if not (np.all(np.isfinite(speed_new)) and np.all(np.isfinite(speed_old))):
                return "nonfinite"
            flat_step = is_flat[:-1] & is_flat[1:]
            slip_tol = max(SUPPORT_SLIP_TOL_MPS, GUARD_TOL * float(fps))
            worst_slip = 0.0
            worst_t = 0
            for f_idx, (s0, s1) in enumerate(k.support_slices):
                st_f = stable_t_step[:, f_idx]
                if not np.any(st_f):
                    continue
                zf = z_step_new[:, s0:s1]
                zmin = zf.min(axis=1, keepdims=True)
                thresh = np.where(
                    flat_step[:, f_idx : f_idx + 1], max(0.5 * k.support_band, 1e-4), 1e-4
                )
                pt_active = zf <= (zmin + thresh)
                ex_new = np.maximum(0.0, speed_new[:, s0:s1] - k.support_tangent_speed)
                ex_old = np.maximum(0.0, speed_old[:, s0:s1] - k.support_tangent_speed)
                delta = np.where(st_f[:, None] & pt_active, ex_new - ex_old, 0.0)
                max_d = float(delta.max())
                if max_d > worst_slip:
                    worst_slip = max_d
                    worst_t = int(np.unravel_index(int(np.argmax(delta)), delta.shape)[0])
            if worst_slip > slip_tol:
                return f"support_slip:{1e3 * worst_slip:.1f}mm/s@{lo_s + worst_t}"
    return ""


def _guard_joint_jerk(
    k: _WindowRepairKernels,
    cand: NDArray[np.float64],
    q_sol: NDArray[np.float64],
    a: int,
    b: int,
    lo: int,
    hi: int,
    fps: float,
    q_prev: NDArray[np.float64] | None,
) -> str:
    """Reject joint-space jerk P95 or peak regressions beyond tolerance on support repairs."""
    if q_prev is not None:
        q_old_win = cand[lo:hi].copy()
        q_old_win[a - lo : b - lo] = q_prev
    else:
        q_old_win = q_sol[lo:hi]
    jj_n = _joint_jerk_rms(cand[lo:hi, k.nq_f :], fps)
    jj_o = _joint_jerk_rms(q_old_win[:, k.nq_f :], fps)
    if not (np.all(np.isfinite(jj_n)) and np.all(np.isfinite(jj_o))):
        return "nonfinite"
    if len(jj_n) == 0:
        return ""
    jj_abs_tol = SUPPORT_JOINT_JERK_ABS_TOL
    p95_n = float(np.percentile(jj_n, 95))
    p95_o = float(np.percentile(jj_o, 95))
    max_n = float(jj_n.max())
    max_o = float(jj_o.max())
    if p95_n > (1.0 + SUPPORT_JOINT_JERK_REL_TOL) * p95_o + jj_abs_tol:
        return f"joint_jerk:p95:{p95_n:.1f}>{p95_o:.1f}"
    if max_n > (1.0 + SUPPORT_JOINT_JERK_REL_TOL) * max_o + jj_abs_tol:
        return f"joint_jerk:peak:{max_n:.1f}>{max_o:.1f}"
    return ""


def _guard(  # noqa: PLR0911 - sequential early-exit safety checks
    k: _WindowRepairKernels,
    cand: NDArray[np.float64],
    q_sol: NDArray[np.float64],
    a: int,
    b: int,
    fps: float,
    base_vals: dict[str, NDArray[np.float64]],
    s: WindowRepairSettings,
    tf_cur: NDArray[np.float64],
    frames: dict[str, NDArray] | None = None,
    tf_base: NDArray[np.float64] | None = None,
    q_prev: NDArray[np.float64] | None = None,
) -> tuple[str, dict[str, Any]]:
    """Strict non-degradation guard on geometry, limits, speed caps, root cap, and jerk."""
    if not np.all(np.isfinite(cand[a:b])):
        return "nonfinite", {}
    lo_s, hi_s = max(a - 1, 0), min(b + 1, len(cand))
    if k.n_act > 0:
        j = cand[a:b, k.nq_f :]
        j_old = q_sol[a:b, k.nq_f :]
        lo_new = np.where(k.has_lo, np.maximum(k.q_min - j, 0.0), 0.0)
        hi_new = np.where(k.has_hi, np.maximum(j - k.q_max, 0.0), 0.0)
        lo_old = np.where(k.has_lo, np.maximum(k.q_min - j_old, 0.0), 0.0)
        hi_old = np.where(k.has_hi, np.maximum(j_old - k.q_max, 0.0), 0.0)
        lim_new = np.maximum(lo_new, hi_new)
        lim_old = np.maximum(lo_old, hi_old)
        if np.any(lim_new > lim_old + GUARD_TOL):
            return "joint_limit", {}
        if np.any(k.locked) and np.any(np.abs(j[:, k.locked] - j_old[:, k.locked]) > GUARD_TOL):
            return "joint_limit", {}
        if k.v_cap is not None:
            st_new = np.abs(np.diff(cand[lo_s:hi_s, k.nq_f :], axis=0))
            st_old = np.abs(np.diff(q_sol[lo_s:hi_s, k.nq_f :], axis=0))
            cap = k.v_cap / fps
            if np.any(np.maximum(st_new - cap, 0.0) > np.maximum(st_old - cap, 0.0) + GUARD_TOL):
                return "speed", {}

    if (
        k.root_cap_key is not None
        and k.nq_f >= 7
        and frames is not None
        and k.root_cap_key in frames
        and hi_s - lo_s > 1
    ):
        rc_raw = np.asarray(frames[k.root_cap_key][lo_s + 1 : hi_s], dtype=np.float64) / fps
        ang_new = _quat_wxyz_step_angles(cand[lo_s:hi_s, 3:7])
        ang_old = _quat_wxyz_step_angles(q_sol[lo_s:hi_s, 3:7])
        if not (np.all(np.isfinite(ang_new)) and np.all(np.isfinite(rc_raw))):
            return "nonfinite", {}
        if np.any(
            np.maximum(ang_new - rc_raw, 0.0) > np.maximum(ang_old - rc_raw, 0.0) + GUARD_TOL
        ):
            return "root_speed", {}

    pad_ctx = max(int(s.context), 3)
    lo, hi = max(a - pad_ctx, 0), min(b + pad_ctx, len(cand))
    tf_new = k.link_poses(cand[lo:hi])
    if not np.all(np.isfinite(tf_new)):
        return "nonfinite", {}
    vals = k.values_np(tf_new[a - lo : b - lo], q=cand[a:b])
    for key, v in vals.items():
        if not np.all(np.isfinite(v)):
            return "nonfinite", {}
        bv = base_vals[key]
        if not np.all(np.isfinite(bv)):
            return "nonfinite", {}
        worse = np.minimum(bv, 0.0) - np.minimum(v, 0.0)
        if np.any(worse > GUARD_TOL):
            flat_idx = int(np.argmax(worse))
            t_rel = flat_idx // v.shape[1] if v.ndim > 1 else flat_idx
            return f"{key}:{1e3 * float(worse.max()):.2f}mm@{a + t_rel}", {}

    if k.has_support and frames is not None:
        sup_reason = _guard_support(
            k, cand, q_sol, a, b, fps, base_vals, vals, tf_new, lo, frames, tf_base
        )
        if sup_reason:
            return sup_reason, {}

    tf_old = tf_cur[lo:hi]
    jp_n, jr_n = link_jerks(tf_new[..., :3, 3], tf_new[..., :3, :3], fps=fps)
    jp_o, jr_o = link_jerks(tf_old[..., :3, 3], tf_old[..., :3, :3], fps=fps)
    if not (np.all(np.isfinite(jp_n)) and np.all(np.isfinite(jr_n))):
        return "nonfinite", {}
    jn = float(np.maximum(jp_n / s.detect_mps3, jr_n / s.detect_deg_per_s3).max())
    jo = float(np.maximum(jp_o / s.detect_mps3, jr_o / s.detect_deg_per_s3).max())
    if not (math.isfinite(jn) and math.isfinite(jo)):
        return "nonfinite", {}
    if not (jn <= jo - JERK_TOL):
        return "not_smoother", {}
    if k.has_support and k.n_act > 0:
        jj_reason = _guard_joint_jerk(k, cand, q_sol, a, b, lo, hi, fps, q_prev)
        if jj_reason:
            return jj_reason, {}
    return "", {"tf": tf_new, "vals": vals, "lo": lo}


def repair_solved_trajectory(
    solver_wrap: Any,
    q_sol: NDArray[np.float64],
    frames: dict[str, NDArray],
    fps: float,
    *,
    settings: WindowRepairSettings | None = None,
    valid_range: tuple[int, int] | None = None,
) -> tuple[NDArray[np.float64], dict[str, Any]]:
    """Repair single-frame pops in a flat-ground FRAX trajectory ``q_sol`` (in solver space).

    Args:
        solver_wrap: ``_Solver`` instance that solved ``q_sol``.
        q_sol: ``(T, nq)`` float64 trajectory in frax configuration space.
        frames: Solver target dict matching ``q_sol`` (with pre-solve datum shift applied).
        fps: Trajectory frame rate (Hz).
        settings: Optional :class:`WindowRepairSettings` override.
        valid_range: Optional ``(lo, hi)`` real-frame slice excluding ``n_init`` / ``n_stab``.

    Returns:
        ``(q_repaired, stats_dict)``.
    """
    import jax.numpy as jnp

    s_in = settings or WindowRepairSettings()
    t0 = time.perf_counter()
    q_orig = np.asarray(q_sol, dtype=np.float64)
    n = len(q_orig)
    fps_f = float(fps)
    s = _physical_settings_for_fps(s_in, fps_f)
    v_lo = 0 if valid_range is None else max(0, int(valid_range[0]))
    v_hi = n if valid_range is None else min(n, int(valid_range[1]))

    stats: dict[str, Any] = {
        "enabled": True,
        "settings": asdict(s),
        "frames": n,
        "pops": 0,
        "windows": 0,
        "kept": 0,
        "rejected": 0,
        "qp_failed_windows": 0,
        "line_search_failed_windows": 0,
        "reasons": {},
        "kept_windows": [],
        "changed_frames": 0,
        "compile_s": 0.0,
        "sqp_s": 0.0,
        "repair_s": 0.0,
    }
    w = 2 * s.half_window + 1
    win_len = w + 2 * s.context
    if n < win_len or (v_hi - v_lo) < w:
        stats["skipped_reason"] = "too_short"
        stats["repair_s"] = round(time.perf_counter() - t0, 4)
        return q_orig.copy(), stats

    k = _get_kernels(solver_wrap, s)
    if k.unsupported_constraints:
        _log.warning(
            "window_repair skipped: solver has unsupported constraints %s",
            list(k.unsupported_constraints),
        )
        stats["skipped_reason"] = f"unsupported_constraints:{','.join(k.unsupported_constraints)}"
        stats["repair_s"] = round(time.perf_counter() - t0, 4)
        return q_orig.copy(), stats

    q = q_orig.copy()
    st = _ClipState(k, s, q_orig, frames, fps_f)
    v_step = (k.v_cap / fps_f) if k.v_cap is not None else None
    steps_sol = (
        np.abs(np.diff(q_orig[:, k.nq_f :], axis=0))
        if k.n_act > 0
        else np.zeros((max(n - 1, 0), 0), dtype=np.float64)
    )
    root_ang_orig = (
        _quat_wxyz_step_angles(q_orig[:, 3:7])
        if k.nq_f >= 7
        else np.zeros((max(n - 1, 0),), dtype=np.float64)
    )
    root_cap_arr = (
        np.asarray(frames[k.root_cap_key], dtype=np.float64) / fps_f
        if (k.root_cap_key is not None and k.root_cap_key in frames)
        else None
    )
    done = np.zeros(n, dtype=bool)
    # Velocity feedforward is a per-substep task. The window interprets the
    # position task as a geometric residual and must retain its original target.
    frame_keys = sorted(
        kk for kk, arr in frames.items()
        if kk != "liftoff_xy" and isinstance(arr, np.ndarray) and arr.ndim >= 1
    )

    n_pf_cols = sum(len(pts) for _, _, pts in k.foot_groups)
    n_bf_cols = int(k.body_ok.sum()) if k.has_bfloor else 0
    n_sf_cols = len(k.sfloor_idxs) if k.has_sfloor else 0
    n_ssc_cols = len(k.ssc_margin) if k.has_ssc else 0

    def _canon_ref(arr: NDArray) -> Any:
        a_np = np.asarray(arr)
        if np.issubdtype(a_np.dtype, np.floating):
            return jnp.asarray(a_np, dtype=jnp.float64)
        return jnp.asarray(a_np)

    def _win_stance_chain(start_idx: int) -> NDArray[np.float64] | None:
        if not k.has_support or st.support_stable_n is None or k.n_act == 0:
            return None
        in_stance = st.support_stable_n[start_idx : start_idx + win_len].any(axis=0)
        if not np.any(in_stance):
            return None
        return k.support_foot_chains[in_stance].max(axis=0)

    for _ in range(s.max_rounds):
        pops, link_score = _detect(k, s, q, st, fps_f, v_lo, v_hi)
        if stats["pops"] == 0:
            stats["pops"] = int(len(pops))
        pops = pops[~done[pops]]
        wins = plan_windows(pops, n, s, valid_lo=v_lo, valid_hi=v_hi)
        if not wins:
            break

        batch_wins: list[tuple[int, int]] = []
        last_end = -(10**9)
        for a, b, p0, p1 in wins:
            if a - s.context >= last_end:
                batch_wins.append((a, b))
                last_end = b + s.context
                done[p0 : p1 + 1] = True
                done[a:b] = True

        for c0 in range(0, len(batch_wins), s.batch):
            chunk = batch_wins[c0 : c0 + s.batch]
            idx = [a - s.context for a, _ in chunk] + [chunk[0][0] - s.context] * (
                s.batch - len(chunk)
            )
            starts = [
                _window_start(
                    q[i : i + win_len],
                    s,
                    k,
                    link_score[i : i + win_len].max(axis=0),
                    stance_chain=_win_stance_chain(i),
                )
                for i in idx
            ]
            q_win = np.stack([x[0] for x in starts], axis=0)
            j_sel = np.stack([x[1] for x in starts], axis=0)
            refs = {
                kk: np.stack([np.asarray(frames[kk])[i : i + win_len] for i in idx], axis=0)
                for kk in frame_keys
            }
            bv = [st.base_at(np.arange(i, i + win_len, dtype=np.int64)) for i in idx]
            pidx = np.stack(
                [
                    k.window_pairs(st.tf[i : i + win_len])
                    if k.has_sc
                    else np.zeros((1,), dtype=np.int64)
                    for i in idx
                ],
                axis=0,
            )
            sl_sc = np.stack(
                [
                    np.maximum(0.0, -v["sc"][:, pidx[bi]])
                    if k.has_sc
                    else np.zeros((win_len, 1), dtype=np.float64)
                    for bi, v in enumerate(bv)
                ],
                axis=0,
            )
            sl_ssc = np.stack(
                [
                    np.maximum(0.0, -v["sc_spheres"])
                    if k.has_ssc
                    else np.zeros((win_len, max(1, n_ssc_cols)), dtype=np.float64)
                    for v in bv
                ],
                axis=0,
            )
            sl_pf = np.stack(
                [
                    np.maximum(0.0, -v["floor_points"])
                    if k.has_pfloor
                    else np.zeros((win_len, max(1, n_pf_cols)), dtype=np.float64)
                    for v in bv
                ],
                axis=0,
            )
            sl_bf = np.stack(
                [
                    np.maximum(0.0, -v["floor_body"])
                    if k.has_bfloor
                    else np.zeros((win_len, max(1, n_bf_cols)), dtype=np.float64)
                    for v in bv
                ],
                axis=0,
            )
            sl_sf = np.stack(
                [
                    np.maximum(0.0, -v["floor_spheres"])
                    if k.has_sfloor
                    else np.zeros((win_len, max(1, n_sf_cols)), dtype=np.float64)
                    for v in bv
                ],
                axis=0,
            )
            if v_step is not None:
                caps = np.stack(
                    [np.maximum(v_step[None, :], steps_sol[i : i + win_len - 1]) for i in idx],
                    axis=0,
                )
            else:
                caps = np.full((s.batch, win_len - 1, k.n_act), 1e6, dtype=np.float64)
            if root_cap_arr is not None:
                rcaps = np.stack(
                    [
                        np.maximum(
                            root_cap_arr[i + 1 : i + win_len],
                            root_ang_orig[i : i + win_len - 1],
                        )
                        for i in idx
                    ],
                    axis=0,
                )
            else:
                rcaps = np.full((s.batch, win_len - 1), 1e6, dtype=np.float64)

            args: tuple[Any, ...] = (
                jnp.asarray(q_win, dtype=jnp.float64),
                {kk: _canon_ref(v) for kk, v in refs.items()},
                jnp.full((s.batch,), 1.0 / fps_f, dtype=jnp.float64),
                jnp.asarray(sl_sc, dtype=jnp.float64),
                jnp.asarray(sl_ssc, dtype=jnp.float64),
                jnp.asarray(sl_pf, dtype=jnp.float64),
                jnp.asarray(sl_bf, dtype=jnp.float64),
                jnp.asarray(sl_sf, dtype=jnp.float64),
                jnp.asarray(caps, dtype=jnp.float64),
                jnp.asarray(rcaps, dtype=jnp.float64),
                jnp.asarray(j_sel, dtype=jnp.int32),
                jnp.asarray(pidx, dtype=jnp.int32),
            )
            if k.has_support:
                assert st.base_sup_cap_disp is not None
                sl_sup_fl = np.stack(
                    [np.maximum(0.0, -v["support_floor"]) for v in bv],
                    axis=0,
                )
                sl_sup_gap = np.stack(
                    [
                        np.maximum(
                            0.0, k._support_foot_gaps_np(v["support_floor"]) - k.support_band
                        )
                        for v in bv
                    ],
                    axis=0,
                )
                cap_sup_slip = np.stack(
                    [st.base_sup_cap_disp[i : i + win_len - 1] for i in idx],
                    axis=0,
                )
                args = (
                    *args,
                    jnp.asarray(sl_sup_fl, dtype=jnp.float64),
                    jnp.asarray(sl_sup_gap, dtype=jnp.float64),
                    jnp.asarray(cap_sup_slip, dtype=jnp.float64),
                    jnp.asarray(np.stack([q[i : i + win_len] for i in idx]), dtype=jnp.float64),
                )
            fn, c_s = k.sqp(win_len, args)
            stats["compile_s"] += c_s
            t1 = time.perf_counter()
            out_sqp = fn(*args)
            q_new = np.asarray(out_sqp["q"], dtype=np.float64)
            qp_ok_all = np.asarray(out_sqp["qp_ok"], dtype=bool)
            step_ok_all = np.asarray(out_sqp["step_accepted"], dtype=bool)
            stats["sqp_s"] += time.perf_counter() - t1

            edge = 2 if w >= 5 else (1 if w >= 3 else w)
            for bi, (a, b) in enumerate(chunk):
                stats["windows"] += 1
                if not np.any(qp_ok_all[bi]):
                    stats["rejected"] += 1
                    stats["qp_failed_windows"] += 1
                    stats["reasons"]["qp_failed"] = stats["reasons"].get("qp_failed", 0) + 1
                    continue
                if not np.any(step_ok_all[bi]):
                    stats["rejected"] += 1
                    stats["line_search_failed_windows"] += 1
                    stats["reasons"]["line_search_failed"] = (
                        stats["reasons"].get("line_search_failed", 0) + 1
                    )
                    continue
                prev = q[a:b].copy()
                q[a:b] = q_new[bi, s.context : s.context + w]
                # Preserve strictly clamped outer free endpoints and unselected/locked DOFs;
                # project only selected interior DOFs onto the non-degrading limit envelope so
                # soft-limit slack in q_orig never creates boundary step artifacts.
                if edge > 0:
                    q[a : a + edge] = prev[:edge]
                    q[b - edge : b] = prev[w - edge :]
                if k.n_act > 0:
                    sel_j = j_sel[bi]
                    cand_act = prev[:, k.nq_f :].copy()
                    if len(sel_j) > 0 and w > 2 * edge:
                        inner = slice(edge, w - edge)
                        j_sel_new = q[a + edge : b - edge, k.nq_f + sel_j].copy()
                        j_sel_orig = q_orig[a + edge : b - edge, k.nq_f + sel_j]
                        lo_env = np.minimum(k.q_min[sel_j], j_sel_orig)
                        hi_env = np.maximum(k.q_max[sel_j], j_sel_orig)
                        j_sel_new = np.where(
                            k.has_lo[sel_j], np.maximum(j_sel_new, lo_env), j_sel_new
                        )
                        j_sel_new = np.where(
                            k.has_hi[sel_j], np.minimum(j_sel_new, hi_env), j_sel_new
                        )
                        cand_act[inner, sel_j] = j_sel_new
                    q[a:b, k.nq_f :] = cand_act
                reason, new = _guard(
                    k,
                    q,
                    q_orig,
                    a,
                    b,
                    fps_f,
                    st.base_at(np.arange(a, b, dtype=np.int64)),
                    s,
                    st.tf,
                    frames=frames,
                    tf_base=st.base_tf,
                    q_prev=prev,
                )
                if reason:
                    q[a:b] = prev
                    stats["rejected"] += 1
                    rkey = reason.split(":")[0]
                    stats["reasons"][rkey] = stats["reasons"].get(rkey, 0) + 1
                    continue
                st.keep(a, b, int(new["lo"]), new["tf"], new["vals"])
                stats["kept"] += 1
                stats["kept_windows"].append([int(a), int(b)])

    stats["changed_frames"] = int(np.any(np.abs(q - q_orig) > 1e-12, axis=1).sum())
    stats["compile_s"] = round(float(stats["compile_s"]), 4)
    stats["sqp_s"] = round(float(stats["sqp_s"]), 4)
    stats["repair_s"] = round(max(0.0, time.perf_counter() - t0 - float(stats["compile_s"])), 4)
    return q, stats


__all__ = [
    "DEFAULT_DETECT_DEG_PER_S3",
    "DEFAULT_DETECT_MPS3",
    "GUARD_TOL",
    "JERK_TOL",
    "STABLE_SUPPORT_CONF",
    "SUPPORT_GAP_TOL",
    "SUPPORT_JOINT_JERK_ABS_TOL",
    "SUPPORT_JOINT_JERK_REL_TOL",
    "SUPPORT_SLIP_TOL_MPS",
    "WindowRepairSettings",
    "bspline_basis",
    "link_jerks",
    "plan_windows",
    "repair_solved_trajectory",
]
