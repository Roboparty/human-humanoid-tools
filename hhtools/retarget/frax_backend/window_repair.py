# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
#
# Adapted in part from Extreme Motion Retargeting (EMR v0.2.0, Apache-2.0):
# https://github.com/Beat-in-our-hearts/EMR
# Modified for hhtools FraxPipeline: physical-unit fps-normalized pop detection
# (m/s^3 and deg/s^3 across 30/60/120 Hz), direct reuse of AccelSmoothSolver
# tasks/constraints (offset-aware _WeightedFrameTask, NoSlipTask, _SmoothJointFilterTask),
# active real-frame window slicing (excluding n_init/n_stab padding), and zero
# heavy top-level imports.
"""Local 21-frame B-spline SQP repair for single-frame pops in flat FRAX solves.

Runs strictly after the per-frame solve and before post-solve grounding
(:meth:`FraxPipeline._finalize_solved_joint_q`), operating in the solver's own
ground datum (``z_shift`` / ``floor_margin``). Off by default (``window_repair=False``).

Pipeline stages:

1. **Detect** — Computes per-link physical position jerk (``m/s^3``) and angular
   jerk (``deg/s^3``) against the nearest tracked frame target's jerk over a
   ``+-67 ms`` neighborhood. With ``causes="constraint"`` (default), only pops
   near an active self-collision pair, joint limit, or joint speed cap qualify.
2. **Re-solve** — For each cluster of pops, builds a 21-frame free window
   (``2 * half_window + 1``) flanked by ``context`` fixed frames on each side,
   parameterizes the correction on the floating base plus the ``joints`` most
   affected actuated DOFs via a cubic B-spline vanishing with zero slope at both
   ends, and runs ``iterations`` sequential QP iterations reusing the solver's
   own task linearizations and floor / self-collision / limit constraints.
3. **Guard** — Keeps a repaired window only if every frame (and boundary step)
   is finite, respects joint limits, speed caps, all solver floor points, and
   all solver capsule pairs to ``GUARD_TOL`` (no worse than the solved trajectory),
   and strictly reduces peak normalized link jerk. Frames outside kept windows
   remain bit-identical to the solve.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

GUARD_TOL: float = 1e-4  # m or rad non-degradation tolerance vs solved trajectory
JERK_TOL: float = 1e-6

# At 30 Hz: 50 mm / frame^3 = 0.050 * 30^3 = 1350 m/s^3; 10 deg / frame^3 = 270,000 deg/s^3.
DEFAULT_DETECT_MPS3: float = 1350.0
DEFAULT_DETECT_DEG_PER_S3: float = 270_000.0


@dataclass(frozen=True)
class WindowRepairSettings:
    """Configuration for :func:`repair_solved_trajectory`."""

    half_window: int = 10  # 2 * half_window + 1 free frames (default 21)
    lead: int = 13  # frames before pop center (-1 centers the window)
    context: int = 3  # fixed context frames on each side
    knot_spacing: int = 2  # cubic B-spline knot spacing (frames)
    detect_mps3: float = DEFAULT_DETECT_MPS3  # position jerk threshold (m / s^3)
    detect_deg_per_s3: float = DEFAULT_DETECT_DEG_PER_S3  # rotation jerk threshold (deg / s^3)
    detect_ratio: float = 3.0  # minimum ratio over tracked target jerk
    causes: Literal["constraint", "all"] = "constraint"
    near_mm: float = 5.0  # self-collision distance (mm) considered constraint-active
    accel_weight: float = 3000.0  # B-spline 2nd-difference weight (scaled by task_scale^2)
    jerk_weight: float = 3000.0  # B-spline 3rd-difference weight (scaled by task_scale^2)
    iterations: int = 3  # SQP iterations per window
    step_weight: float = 3000.0  # trust-region proximal weight (scaled by task_scale^2)
    smooth_start: int = 7  # Savitzky-Golay warm-start length (0 disables)
    sc_rows: int = 4  # closest self-collision rows per frame
    floor_rows: int = 2  # lowest sole / body floor rows per frame
    limit_rows: int = 4  # tightest joint-limit rows per frame
    penalty: float = 1e6  # elastic constraint slack penalty (scaled by task_scale^2)
    window_sc_rows: int = 10**6
    window_floor_rows: int = 10**6
    window_limit_rows: int = 8
    window_speed_rows: int = 48
    qp_margin_mm: float = 1.0  # linearization safety inset on SC / floor rows
    qp_ruiz: bool = False
    qp_eps: float = 1e-6
    qp_max_iter: int = 0  # 0 uses elastiqp backend default
    max_rounds: int = 4
    batch: int = 1  # windows solved per vmap call (1 compiles once)
    joints: int = 12  # actuated DOFs optimized per window alongside floating base
    sc_pairs: int = 24  # closest capsule pairs over window included in SQP

    def __post_init__(self) -> None:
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


def bspline_basis(n: int, spacing: int) -> NDArray[np.float64]:
    """``(n, K)`` uniform cubic B-spline basis vanishing with zero slope outside ``0..n-1``."""

    def _b3(u: NDArray[np.float64]) -> NDArray[np.float64]:
        au = np.abs(u)
        return np.where(
            au < 1.0,
            2.0 / 3.0 - au * au + 0.5 * au * au * au,
            np.where(au < 2.0, ((2.0 - au) ** 3) / 6.0, 0.0),
        )

    t = np.arange(n, dtype=np.float64)
    first, last = -1.0, float(n)
    knots = np.arange(first + spacing, last - 0.5 * spacing, spacing, dtype=np.float64)
    keep = (knots - 2.0 * spacing >= first - 1e-9) & (knots + 2.0 * spacing <= last + 1e-9)
    knots = knots[keep]
    eff_spacing = float(spacing)
    if len(knots) == 0:
        knots = np.array([(n - 1) / 2.0], dtype=np.float64)
        eff_spacing = float(max(1, (n + 1) // 4))
    return _b3((t[:, None] - knots[None, :]) / eff_spacing)


def _rot_log(r: NDArray[np.float64]) -> NDArray[np.float64]:
    """Axis-angle rotation vectors of rotation matrices ``(..., 3, 3)``."""
    v = np.stack(
        [
            r[..., 2, 1] - r[..., 1, 2],
            r[..., 0, 2] - r[..., 2, 0],
            r[..., 1, 0] - r[..., 0, 1],
        ],
        axis=-1,
    )
    sin2 = np.linalg.norm(v, axis=-1)
    ang = np.arctan2(sin2, r[..., 0, 0] + r[..., 1, 1] + r[..., 2, 2] - 1.0)
    scale = np.where(sin2 > 1e-12, ang / np.maximum(sin2, 1e-300), 0.5)
    return v * scale[..., None]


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
    """Savitzky-Golay warm start blended smoothly into fixed context frames."""
    if s.smooth_start < 3:
        return q_win.copy()
    sm = _savgol_window(q_win, s.smooth_start, nq_floating)
    n, c = len(q_win), s.context
    if n <= 2 * c:
        return q_win.copy()
    ramp = np.ones(n, dtype=np.float64)
    ramp[:c] = 0.0
    ramp[n - c :] = 0.0
    blend = min(c, (n - 2 * c) // 2)
    if blend > 0:
        x = np.arange(1, blend + 1, dtype=np.float64) / (blend + 1)
        curve = x * x * (3.0 - 2.0 * x)
        ramp[c : c + blend] = curve
        ramp[n - c - blend : n - c] = curve[::-1]
    out = q_win + ramp[:, None] * (sm - q_win)
    if nq_floating >= 7:
        sign = np.where(np.sum(sm[:, 3:7] * q_win[:, 3:7], axis=1) < 0.0, -1.0, 1.0)
        q_interp = q_win[:, 3:7] + ramp[:, None] * (sign[:, None] * sm[:, 3:7] - q_win[:, 3:7])
        nrm = np.linalg.norm(q_interp, axis=1, keepdims=True)
        out[:, 3:7] = np.where(nrm > 1e-12, q_interp / np.maximum(nrm, 1e-12), q_win[:, 3:7])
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


class _WindowRepairKernels:
    """Compiled per-solver detector, constraint guard, and batched window SQP."""

    def __init__(self, solver_wrap: Any, settings: WindowRepairSettings) -> None:
        import jax
        import jax.numpy as jnp
        from frax.ik import FloorConstraint, JointLimits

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

        # Regularization and root velocity smoothing matching AccelSmoothSolver.
        reg_raw = getattr(ik_solver, "regularization", 0.0)
        reg_arr = np.asarray(reg_raw, dtype=np.float64)
        if reg_arr.ndim == 0:
            self.reg = np.full((self.nv,), float(reg_arr), dtype=np.float64)
        else:
            self.reg = reg_arr.reshape(self.nv).copy()
        damping = float(getattr(ik_solver, "damping", 0.0) or 0.0)
        if damping > 0.0:
            self.reg = self.reg + damping
        self.root_w = float(getattr(ik_solver, "root_smooth_weight", 0.0) or 0.0)
        self.pelvis_index = getattr(ik_solver, "pelvis_index", None)

        # Scale dimensionless B-spline smoothness & elastic penalty to match solver task scale.
        rw = getattr(solver_wrap, "resolved_qp_weights", None)
        if rw is not None and float(rw.reference_scale) > 1e-12:
            scale_ratio = float(rw.task_scale) / float(rw.reference_scale)
        else:
            scale_ratio = 1.0 / (REFERENCE_TASK_SCALE / 10.0)
        self.scale_sq = max(scale_ratio * scale_ratio, 1e-6)

        # Extract constraints from solver (unwrapping capped-gain wrappers).
        self.pfloor: PointFloorConstraint | None = None
        self.bfloor: LinkPointFloorConstraint | None = None
        self.sfloor: FloorConstraint | None = None
        self.sc: CapsuleSelfCollision | None = None
        q_min = np.full((self.n_act,), -np.inf, dtype=np.float64)
        q_max = np.full((self.n_act,), np.inf, dtype=np.float64)
        v_max_raw: NDArray[np.float64] | None = None
        for raw_c in ik_solver.constraints:
            c = _unwrap_constraint(raw_c)
            if isinstance(c, JointLimits):
                if getattr(c, "q_min", None) is not None:
                    q_min = np.asarray(c.q_min, dtype=np.float64).reshape(self.n_act)
                if getattr(c, "q_max", None) is not None:
                    q_max = np.asarray(c.q_max, dtype=np.float64).reshape(self.n_act)
                if getattr(c, "v_max", None) is not None:
                    v_max_raw = np.asarray(c.v_max, dtype=np.float64).reshape(self.n_act)
            elif isinstance(c, PointFloorConstraint):
                self.pfloor = c
            elif isinstance(c, LinkPointFloorConstraint):
                self.bfloor = c
            elif isinstance(c, FloorConstraint):
                self.sfloor = c
            elif isinstance(c, CapsuleSelfCollision):
                self.sc = c

        self.q_min = q_min
        self.q_max = q_max
        self.free = np.isfinite(q_min) & np.isfinite(q_max) & ((q_max - q_min) > 0.01)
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
        self._has_all_sc_cols = False
        if self.sc is not None:
            sc_j = np.asarray(self.sc.joint_idx, dtype=np.int64)
            if all(int(j) in col for j in sc_j.tolist()):
                self._has_all_sc_cols = True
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
                self.sc = None

        self.foot_groups: list[tuple[int, int, NDArray[np.float64]]] = []
        self.floor_margin = 0.0
        if self.pfloor is not None:
            self.floor_margin = float(self.pfloor.margin)
            pf_j = np.asarray(self.pfloor.joint_idx, dtype=np.int64)
            pf_p = np.asarray(self.pfloor.points, dtype=np.float64)
            by_j: dict[int, list[NDArray[np.float64]]] = {}
            for jv_i, pt in zip(pf_j.tolist(), pf_p, strict=True):
                if jv_i in col:
                    by_j.setdefault(jv_i, []).append(pt)
            for jv_i, plist in sorted(by_j.items()):
                self.foot_groups.append((jv_i, col[jv_i], np.vstack(plist)))

        self.body_col: NDArray[np.int64] = np.zeros((0,), dtype=np.int64)
        self.body_pts: NDArray[np.float64] = np.zeros((0, 0, 3), dtype=np.float64)
        self.body_ok: NDArray[np.bool_] = np.zeros((0, 0), dtype=bool)
        self.body_rad: NDArray[np.float64] = np.zeros((0,), dtype=np.float64)
        if self.bfloor is not None:
            self.floor_margin = float(self.bfloor.margin)
            bf_j = np.asarray(self.bfloor.joint_idx, dtype=np.int64)
            if all(int(j) in col for j in bf_j.tolist()):
                self.body_col = np.array([col[int(j)] for j in bf_j.tolist()], dtype=np.int64)
                self.body_pts = np.asarray(self.bfloor.points, dtype=np.float64)
                self.body_ok = np.asarray(self.bfloor.valid, dtype=bool)
                self.body_rad = np.where(
                    self.body_ok, np.linalg.norm(self.body_pts, axis=-1), 0.0
                ).max(axis=1)
            else:
                self.bfloor = None

        self.has_floor = bool(self.foot_groups) or self.bfloor is not None
        self.keys: list[str] = []
        if self.sc is not None:
            self.keys.append("sc")
        if self.has_floor:
            self.keys.append("floor")

        link_j_jax = jnp.asarray(self.link_joints, dtype=jnp.int32)
        self._poses_fn = jax.jit(
            jax.vmap(lambda q_row: robot.joint_to_world_transforms(q_row)[link_j_jax])
        )
        self._sqp_cache: dict[tuple[int, int], Any] = {}

    def link_poses(self, q: NDArray[np.float64]) -> NDArray[np.float64]:
        chunk = 256 if len(q) > 64 else 32
        return _chunked(lambda x: {"p": self._poses_fn(x)}, np.asarray(q, dtype=np.float64), chunk)[
            "p"
        ]

    def _sc_matrix_np(self, tf: NDArray[np.float64], exact_below: float) -> NDArray[np.float64]:
        assert self.sc is not None
        pr = self.sc_pairs_arr
        t = tf[:, self.sc_col]
        w0 = t[..., :3, 3] + np.einsum("tcab,cb->tca", t[..., :3, :3], self.sc_p0)
        w1 = t[..., :3, 3] + np.einsum("tcab,cb->tca", t[..., :3, :3], self.sc_p1)
        c = 0.5 * (w0 + w1)
        val = (
            np.linalg.norm(c[:, pr[:, 0]] - c[:, pr[:, 1]], axis=-1)
            - self.sc_half[pr[:, 0]]
            - self.sc_half[pr[:, 1]]
            - self.sc_offset
        )
        ti, mi = np.nonzero(val < exact_below)
        if len(ti):
            pa, pb = _np_segment_closest_points(
                w0[ti, pr[mi, 0]], w1[ti, pr[mi, 0]], w0[ti, pr[mi, 1]], w1[ti, pr[mi, 1]]
            )
            val[ti, mi] = (
                np.sqrt(np.maximum(np.sum((pb - pa) ** 2, axis=-1), 1e-18)) - self.sc_offset[mi]
            )
        return val

    def values_np(
        self, tf: NDArray[np.float64], exact_below: float = 0.01
    ) -> dict[str, NDArray[np.float64]]:
        out: dict[str, NDArray[np.float64]] = {}
        if self.sc is not None:
            out["sc"] = self._sc_matrix_np(tf, exact_below).min(axis=1)
        if self.has_floor:
            if self.foot_groups:
                lows = [
                    tf[:, cj, 2, 3][:, None] + np.einsum("pb,tb->tp", pts, tf[:, cj, 2, :3])
                    for _, cj, pts in self.foot_groups
                ]
                low = np.min(np.concatenate(lows, axis=1), axis=1)
            else:
                low = np.full(len(tf), np.inf, dtype=np.float64)
            if self.bfloor is not None and len(self.body_col) > 0:
                z = tf[:, self.body_col, 2, 3]
                bound = z - self.body_rad
                ti, li = np.nonzero(bound - self.floor_margin < exact_below)
                low = np.minimum(
                    low, np.maximum(bound.min(axis=1), self.floor_margin + exact_below)
                )
                if len(ti):
                    zz = z[ti, li][:, None] + np.einsum(
                        "kpb,kb->kp", self.body_pts[li], tf[ti, self.body_col[li], 2, :3]
                    )
                    zz = np.where(self.body_ok[li], zz, np.inf).min(axis=1)
                    np.minimum.at(low, ti, zz)
            out["floor"] = low - self.floor_margin
        return out

    def values(self, q: NDArray[np.float64]) -> dict[str, NDArray[np.float64]]:
        return self.values_np(self.link_poses(q))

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

    def _sc_rows_jax(self, tfs: Any, jv: Any, jw: Any, k_rows: int, pidx: Any) -> tuple[Any, Any]:
        import jax
        import jax.numpy as jnp
        from frax.utils.spatial_utils import point_jacobians

        assert self.sc is not None
        h, pa, pb = self._sc_sub_jax(tfs, pidx)
        _, ik = jax.lax.top_k((-h).astype(jnp.float32), int(k_rows))
        hk = h[ik]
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

    def _floor_rows_jax(self, tfs: Any, jv: Any, jw: Any, k_rows: int) -> tuple[Any, Any]:
        import jax
        import jax.numpy as jnp
        from frax.utils.spatial_utils import point_jacobians

        gs: list[Any] = []
        hs: list[Any] = []
        margin = self.floor_margin
        for j_idx, _, pts_np in self.foot_groups:
            pts = jnp.asarray(pts_np, dtype=tfs.dtype)
            tf = tfs[j_idx]
            pw = tf[:3, 3] + pts @ tf[:3, :3].T
            hf = pw[:, 2] - margin
            k_eff = min(int(k_rows), len(pts_np))
            if k_eff < len(pts_np):
                _, ik = jax.lax.top_k((-hf).astype(jnp.float32), k_eff)
                pw_sel = pw[ik]
                hf_sel = hf[ik]
            else:
                pw_sel = pw
                hf_sel = hf
            r_off = pw_sel - tf[:3, 3]
            j_mat = point_jacobians(
                jnp.broadcast_to(jv[j_idx], (k_eff, 3, self.nv)),
                jnp.broadcast_to(jw[j_idx], (k_eff, 3, self.nv)),
                r_off,
            )
            gs.append(-j_mat[:, 2, :])
            hs.append(hf_sel)

        if self.bfloor is not None:
            # Lowest 1 point per body link, then top-k lowest body links (gain = 1).
            b_j = jnp.asarray(self.bfloor.joint_idx, dtype=jnp.int32)
            tfs_b = tfs[b_j]
            b_pts = jnp.asarray(self.body_pts, dtype=tfs.dtype)
            b_ok = jnp.asarray(self.body_ok)
            z_raw = tfs_b[:, None, 2, 3] + jnp.einsum("lb,lpb->lp", tfs_b[:, 2, :3], b_pts)
            z_masked = jnp.where(b_ok, z_raw, jnp.asarray(1e6, dtype=tfs.dtype))
            p_min_idx = jnp.argmin(z_masked, axis=1)
            link_ids = jnp.arange(len(self.body_col))
            z_link = z_masked[link_ids, p_min_idx] - margin
            k_b = min(int(k_rows), len(self.body_col))
            _, ib = jax.lax.top_k((-z_link).astype(jnp.float32), k_b)
            j_sel_b = b_j[ib]
            p_sel_b = b_pts[ib, p_min_idx[ib]]
            r_off_b = jnp.einsum("kab,kb->ka", tfs[j_sel_b, :3, :3], p_sel_b)
            j_mat_b = point_jacobians(jv[j_sel_b], jw[j_sel_b], r_off_b)
            gs.append(-j_mat_b[:, 2, :])
            hs.append(z_link[ib])

        if not gs:
            return jnp.zeros((0, self.nv), dtype=tfs.dtype), jnp.zeros((0,), dtype=tfs.dtype)
        return jnp.concatenate(gs, axis=0), jnp.concatenate(hs, axis=0)

    def _floor_rows_per_frame(self, k_rows: int) -> int:
        n_f = sum(min(int(k_rows), len(pts)) for _, _, pts in self.foot_groups)
        n_b = min(int(k_rows), len(self.body_col)) if self.bfloor is not None else 0
        return n_f + n_b

    def _floor_min_jax(self, tfs: Any) -> Any:
        import jax.numpy as jnp

        lows: list[Any] = []
        for j_idx, _, pts_np in self.foot_groups:
            pts = jnp.asarray(pts_np, dtype=tfs.dtype)
            lows.append(jnp.min(tfs[j_idx, 2, 3] + pts @ tfs[j_idx, 2, :3]))
        if self.bfloor is not None:
            b_j = jnp.asarray(self.bfloor.joint_idx, dtype=jnp.int32)
            tfs_b = tfs[b_j]
            z = tfs_b[:, None, 2, 3] + jnp.einsum(
                "lb,lpb->lp", tfs_b[:, 2, :3], jnp.asarray(self.body_pts, dtype=tfs.dtype)
            )
            lows.append(jnp.min(jnp.where(jnp.asarray(self.body_ok), z, jnp.inf)))
        return jnp.min(jnp.stack(lows)) - self.floor_margin

    def _values_frame_jax(self, q: Any, pidx: Any) -> dict[str, Any]:
        tfs = self.robot.joint_to_world_transforms(q)
        out: dict[str, Any] = {}
        if self.sc is not None:
            out["sc"] = self._sc_sub_jax(tfs, pidx)[0].min()
        if self.has_floor:
            out["floor"] = self._floor_min_jax(tfs)
        return out

    def sqp(self, length: int, args: tuple[Any, ...]) -> tuple[Any, float]:
        import jax

        key = (int(length), int(args[0].shape[0]))
        if key in self._sqp_cache:
            return self._sqp_cache[key], 0.0
        t0 = time.perf_counter()
        fn = jax.jit(jax.vmap(self._build_sqp(int(length)))).lower(*args).compile()
        self._sqp_cache[key] = fn
        return fn, time.perf_counter() - t0

    def _build_sqp(self, length: int) -> Any:
        import elastiqp.jax as eqp
        import jax
        import jax.numpy as jnp

        s = self.s
        robot = self.robot
        ctx, nv, nf, nq_f, n_act = s.context, self.nv, self.nf, self.nq_f, self.n_act
        m_j = min(int(s.joints), n_act)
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

        w_acc = float(s.accel_weight) * self.scale_sq
        w_jrk = float(s.jerk_weight) * self.scale_sq
        w_stp = float(s.step_weight) * self.scale_sq
        eff_pen = float(s.penalty) * self.scale_sq
        m_smooth = w_acc * (d2.T @ d2) + w_jrk * (d3.T @ d3)
        n_steps, n_var = length - 1, k_b * m

        reg_j = jnp.asarray(self.reg, dtype=jnp.float64)
        root_w = float(self.root_w)
        pelvis_idx = self.pelvis_index
        q_min_j = jnp.asarray(self.q_min, dtype=jnp.float64)
        q_max_j = jnp.asarray(self.q_max, dtype=jnp.float64)
        free_j = jnp.asarray(self.free)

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

        k_sc = 0 if self.sc is None else min(int(s.sc_rows), self.sc_pairs_k)
        k_fl = self._floor_rows_per_frame(s.floor_rows) if self.has_floor else 0
        k_lim = min(int(s.limit_rows), m_j)
        n_row_frame = k_fl + k_sc + 2 * k_lim
        has_speed = self.v_cap is not None and m_j > 0 and s.window_speed_rows > 0

        xb_j = jnp.asarray(xb, dtype=jnp.float64)
        d1_j = jnp.asarray(d1, dtype=jnp.float64)
        d2_j = jnp.asarray(d2, dtype=jnp.float64)
        d3_j = jnp.asarray(d3, dtype=jnp.float64)
        basis_j = jnp.asarray(basis, dtype=jnp.float64)
        m_smooth_j = jnp.asarray(m_smooth, dtype=jnp.float64)
        xb_gram_j = jnp.asarray(xb.T @ xb, dtype=jnp.float64)
        sel_free = np.arange(ctx, ctx + w_len)

        def frame_terms(
            q: Any, ref: dict[str, Any], dt: Any, e_sel: Any, j_sel: Any, pidx: Any
        ) -> dict[str, Any]:
            tfs = robot.joint_to_world_transforms(q)
            jv, jw = robot._joint_jacobians(tfs)

            h_mat = jnp.zeros((m, m), dtype=q.dtype)
            g_vec = jnp.zeros((m,), dtype=q.dtype)
            track_val = jnp.zeros((), dtype=q.dtype)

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

            for otask in other_pos_tasks:
                j_o, v_o, w_o = otask.linearize(q, ref)
                og = float(getattr(otask, "gain", 1.0))
                e_o = -v_o / max(og, 1e-12)
                wj = (w_o[:, None] * j_o) @ e_sel.T
                we = w_o * e_o
                h_mat = h_mat + wj.T @ wj
                g_vec = g_vec + wj.T @ we

            # Velocity-level costs on step d = q_{t+1} - q_t (multiplied through by dt^2):
            qv = jnp.diag(reg_j)
            bv = jnp.zeros((nv,), dtype=q.dtype)
            if root_w > 0.0 and nf >= 3 and ("root_vel" in ref or pelvis_idx is not None):
                qv = qv.at[jnp.arange(3), jnp.arange(3)].add(root_w)
                if "root_vel" in ref:
                    bv = bv.at[:3].add(root_w * ref["root_vel"] * dt)
            if noslip_task is not None:
                j_ns, v_ns, w_ns = noslip_task.linearize_with_fk(tfs, jv, jw, ref)
                wr = w_ns[:, None] * j_ns
                qv = qv + wr.T @ wr
                bv = bv + wr.T @ (w_ns * v_ns * dt)

            gs: list[Any] = []
            hs: list[Any] = []
            if k_fl > 0:
                gf, hf = self._floor_rows_jax(tfs, jv, jw, s.floor_rows)
                gs.append(gf @ e_sel.T)
                hs.append(hf - 1e-3 * s.qp_margin_mm)
            if k_sc > 0:
                gsc, hsc = self._sc_rows_jax(tfs, jv, jw, k_sc, pidx)
                gs.append(gsc @ e_sel.T)
                hs.append(hsc - 1e-3 * s.qp_margin_mm)
            if k_lim > 0:
                qa = q[nq_f:][j_sel]
                lo = q_min_j[j_sel]
                hi = q_max_j[j_sel]
                fr = free_j[j_sel]
                margin_lim = jnp.where(fr, jnp.minimum(hi - qa, qa - lo), jnp.inf)
                _, il = jax.lax.top_k((-margin_lim).astype(jnp.float32), k_lim)
                eye_m = jnp.eye(m, dtype=q.dtype)[nf + il]
                gs.append(jnp.concatenate([eye_m, -eye_m], axis=0))
                hs.append(
                    jnp.concatenate(
                        [
                            jnp.where(fr[il], (hi - qa)[il], 1e6),
                            jnp.where(fr[il], (qa - lo)[il], 1e6),
                        ],
                        axis=0,
                    )
                )

            g_all = jnp.concatenate(gs, axis=0) if gs else jnp.zeros((0, m), dtype=q.dtype)
            h_all = jnp.concatenate(hs, axis=0) if hs else jnp.zeros((0,), dtype=q.dtype)
            return {
                "H": h_mat,
                "g": g_vec,
                "track": track_val,
                "Qv": qv,
                "bv": bv,
                "G": g_all,
                "h": h_all,
            }

        def run(
            q_win: Any,
            refs: dict[str, Any],
            dt: Any,
            slack_sc: Any,
            slack_floor: Any,
            v_cap_step: Any,
            j_sel: Any,
            pidx: Any,
        ) -> dict[str, Any]:
            if m_j > 0:
                dof_ids = jnp.concatenate([jnp.arange(nf, dtype=jnp.int32), nf + j_sel])
            else:
                dof_ids = jnp.arange(nf, dtype=jnp.int32)
            e_sel = jnp.eye(nv, dtype=q_win.dtype)[dof_ids]  # [m, nv]

            def violation(qs: Any) -> Any:
                vals = jax.vmap(self._values_frame_jax, in_axes=(0, None))(qs[sel_free], pidx)
                out = jnp.zeros((), dtype=qs.dtype)
                if "sc" in vals:
                    out = jnp.maximum(out, jnp.max(-vals["sc"] - slack_sc[sel_free]))
                if "floor" in vals:
                    out = jnp.maximum(out, jnp.max(-vals["floor"] - slack_floor[sel_free]))
                return out

            def one_iter(carry: Any, _: Any) -> tuple[Any, dict[str, Any]]:
                q_cur, ws, v_cur = carry
                ft = jax.vmap(frame_terms, in_axes=(0, 0, None, None, None, None))(
                    q_cur, refs, dt, e_sel, j_sel, pidx
                )
                dbar = jax.vmap(robot.difference)(q_cur[:-1], q_cur[1:])  # [L-1, nv]

                P = jnp.einsum("tk,tl,tij->kilj", xb_j, xb_j, ft["H"])
                g = jnp.einsum("tk,ti->ki", xb_j, ft["g"])

                qv = ft["Qv"][1:]
                bv_step = ft["bv"][1:]
                if (
                    root_w > 0.0
                    and nf >= 3
                    and "root_vel" not in refs
                    and pelvis_idx is not None
                    and "pos" in refs
                ):
                    d_root_ref = refs["pos"][1:, pelvis_idx] - refs["pos"][:-1, pelvis_idx]
                    bv_step = bv_step.at[:, :3].add(root_w * d_root_ref)
                qv_s = jnp.einsum("ai,tij,bj->tab", e_sel, qv, e_sel)
                P = P + jnp.einsum("tk,tl,tij->kilj", d1_j, d1_j, qv_s)
                g = (
                    g
                    + jnp.einsum("tk,ai,tij,tj->ka", d1_j, e_sel, qv, dbar)
                    - jnp.einsum("tk,ai,ti->ka", d1_j, e_sel, bv_step)
                )

                a_bar = (dbar[1:] - dbar[:-1]) @ e_sel.T
                j_bar = a_bar[1:] - a_bar[:-1]
                eye_m = jnp.eye(m, dtype=P.dtype)[None, :, None, :]
                P = P + m_smooth_j[:, None, :, None] * eye_m
                g = g + w_acc * (d2_j.T @ a_bar) + w_jrk * (d3_j.T @ j_bar)
                P = P + w_stp * xb_gram_j[:, None, :, None] * eye_m
                P_flat = P.reshape(n_var, n_var)
                g_flat = g.reshape(n_var)

                gsel: list[Any] = []
                hsel: list[Any] = []
                if n_row_frame > 0:
                    gf = ft["G"][sel_free]
                    hf = ft["h"][sel_free]
                    sl_parts: list[Any] = []
                    if k_fl > 0:
                        sl_parts.append(
                            jnp.broadcast_to(slack_floor[sel_free, None], (w_len, k_fl))
                        )
                    if k_sc > 0:
                        sl_parts.append(jnp.broadcast_to(slack_sc[sel_free, None], (w_len, k_sc)))
                    if k_lim > 0:
                        sl_parts.append(jnp.zeros((w_len, 2 * k_lim), dtype=hf.dtype))
                    slack_rows = jnp.concatenate(sl_parts, axis=1)
                    g1 = jnp.einsum("trv,tk->trkv", gf, basis_j)
                    h1 = hf + slack_rows
                    for lo_r, hi_r, r_win in (
                        (0, k_fl, s.window_floor_rows),
                        (k_fl, k_fl + k_sc, s.window_sc_rows),
                        (k_fl + k_sc, n_row_frame, s.window_limit_rows),
                    ):
                        if hi_r <= lo_r or r_win <= 0:
                            continue
                        gk = g1[:, lo_r:hi_r].reshape(-1, n_var)
                        hk = h1[:, lo_r:hi_r].reshape(-1)
                        if r_win >= hk.shape[0]:
                            gsel.append(gk)
                            hsel.append(hk)
                        else:
                            _, ik = jax.lax.top_k((-hk).astype(jnp.float32), int(r_win))
                            gsel.append(gk[ik])
                            hsel.append(hk[ik])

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
                    if not s.qp_ruiz:
                        ok1 = (res.converged != 0) & jnp.all(jnp.isfinite(res.x))

                        def _keep_qp(_):
                            return res.x, res.z, res.iters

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
                            use2 = (r2.converged != 0) & jnp.all(jnp.isfinite(r2.x))
                            return (
                                jnp.where(use2, r2.x, res.x),
                                jnp.where(use2, r2.z, res.z),
                                r2.iters,
                            )

                        rx, rz, iters = jax.lax.cond(ok1, _keep_qp, _ruiz_qp, None)
                    else:
                        rx, rz, iters = res.x, res.z, res.iters
                    sol_x = jnp.where(jnp.all(jnp.isfinite(rx)), rx, jnp.zeros_like(rx))
                    ws_next = jnp.where(jnp.all(jnp.isfinite(rz)), rz, jnp.zeros_like(ws))
                else:
                    sol_x = jnp.linalg.solve(
                        P_flat + 1e-8 * jnp.eye(n_var, dtype=P_flat.dtype), -g_flat
                    )
                    sol_x = jnp.where(jnp.all(jnp.isfinite(sol_x)), sol_x, jnp.zeros_like(sol_x))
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

                q_one = _step(1.0)
                _, q_new, v_new = jax.lax.while_loop(
                    lambda state: (state[2] > v_ok) & (state[0] > 0.125),
                    _shorter,
                    (jnp.asarray(1.0, dtype=x_step.dtype), q_one, violation(q_one)),
                )
                return (q_new, ws_next, v_new), {"track": ft["track"], "iters": iters}

            n_rows = (
                (min(s.window_floor_rows, w_len * k_fl) if k_fl > 0 else 0)
                + (min(s.window_sc_rows, w_len * k_sc) if k_sc > 0 else 0)
                + (min(s.window_limit_rows, w_len * 2 * k_lim) if k_lim > 0 else 0)
                + (2 * min(s.window_speed_rows, n_steps * m_j) if has_speed else 0)
            )
            ws0 = jnp.zeros((n_rows,), dtype=q_win.dtype)
            (q_out, _, _), hist = jax.lax.scan(
                one_iter, (q_win, ws0, violation(q_win)), None, length=s.iterations
            )
            return {
                "q": q_out,
                "track0": hist["track"][0],
                "track": hist["track"][-1],
                "qp_iters": hist["iters"],
            }

        return run


def _get_kernels(solver_wrap: Any, settings: WindowRepairSettings) -> _WindowRepairKernels:
    lock = getattr(solver_wrap, "lock", None)
    if lock is not None:
        with lock:
            per = getattr(solver_wrap, "_window_repair_kernels", None)
            if per is None:
                per = {}
                solver_wrap._window_repair_kernels = per
            if settings not in per:
                per[settings] = _WindowRepairKernels(solver_wrap, settings)
            return per[settings]
    per = getattr(solver_wrap, "_window_repair_kernels", None)
    if per is None:
        per = {}
        solver_wrap._window_repair_kernels = per
    if settings not in per:
        per[settings] = _WindowRepairKernels(solver_wrap, settings)
    return per[settings]


class _ClipState:
    """Per-clip detector/guard caches updated incrementally as windows are kept."""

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

        n = len(q_sol)
        self.keys = list(k.keys)
        self.base = {kk: np.full(n, np.nan, dtype=np.float64) for kk in self.keys}
        self.cur = {kk: np.full(n, np.nan, dtype=np.float64) for kk in self.keys}
        self.have_base = np.zeros(n, dtype=bool)
        self.have_cur = np.zeros(n, dtype=bool)

    def base_at(self, idx: NDArray[np.int64]) -> dict[str, NDArray[np.float64]]:
        need = idx[~self.have_base[idx]]
        if len(need):
            vals = self.k.values(self.q_sol[need])
            for kk in self.keys:
                self.base[kk][need] = vals[kk]
            self.have_base[need] = True
        return {kk: self.base[kk][idx] for kk in self.keys}

    def cur_at(self, idx: NDArray[np.int64]) -> dict[str, NDArray[np.float64]]:
        need = idx[~self.have_cur[idx]]
        if len(need):
            vals = self.base_at(need)
            for kk in self.keys:
                self.cur[kk][need] = vals[kk]
            self.have_cur[need] = True
        return {kk: self.cur[kk][idx] for kk in self.keys}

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
            self.cur[kk][a:b] = vals[kk]
        self.have_cur[a:b] = True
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
        if k.n_act > 0:
            joints = q[:, k.nq_f :]
            lo_idx = np.maximum(near - 1, 0)
            if k.v_cap is not None:
                vel = np.abs(joints[near] - joints[lo_idx]) * fps
                act |= (vel >= 0.98 * k.v_cap[None, :]).any(axis=1) & (near > 0)
            act |= (
                ((joints[near] <= k.q_min + 1e-3) | (joints[near] >= k.q_max - 1e-3)) & k.free
            ).any(axis=1)
        if "sc" in st.keys:
            act |= st.cur_at(near)["sc"] < s.near_mm * 1e-3
        if "floor" in st.keys:
            act |= st.cur_at(near)["floor"] < s.near_mm * 1e-3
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
) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    start = _smooth_start(q_win, s, k.nq_f)
    m_j = min(int(s.joints), k.n_act)
    if m_j == 0:
        return start, np.zeros((0,), dtype=np.int64)
    moved = np.abs(start[:, k.nq_f :] - q_win[:, k.nq_f :]).max(axis=0)
    chain = (k.chain_of_link * pop_score[:, None]).max(axis=0)
    order = np.lexsort((-moved, -chain))
    j_sel = np.sort(order[:m_j]).astype(np.int64)
    keep = np.setdiff1d(np.arange(k.n_act), j_sel)
    if len(keep):
        start[:, k.nq_f + keep] = q_win[:, k.nq_f + keep]
    return start, j_sel


def _guard(
    k: _WindowRepairKernels,
    cand: NDArray[np.float64],
    q_sol: NDArray[np.float64],
    a: int,
    b: int,
    fps: float,
    base_vals: dict[str, NDArray[np.float64]],
    s: WindowRepairSettings,
    tf_cur: NDArray[np.float64],
) -> tuple[str, dict[str, Any]]:
    """Non-degradation guard on solver geometry, limits, speed caps, and peak link jerk."""
    if not np.all(np.isfinite(cand[a:b])):
        return "nonfinite", {}
    if k.n_act > 0:
        j = cand[a:b, k.nq_f :]
        j_old = q_sol[a:b, k.nq_f :]
        lim_new = np.maximum(np.maximum(k.q_min - j, j - k.q_max), 0.0) * k.free
        lim_old = np.maximum(np.maximum(k.q_min - j_old, j_old - k.q_max), 0.0) * k.free
        if np.any(lim_new > lim_old + GUARD_TOL):
            return "joint_limit", {}
        if k.v_cap is not None:
            lo_s, hi_s = max(a - 1, 0), min(b + 1, len(cand))
            st_new = np.abs(np.diff(cand[lo_s:hi_s, k.nq_f :], axis=0))
            st_old = np.abs(np.diff(q_sol[lo_s:hi_s, k.nq_f :], axis=0))
            cap = k.v_cap / fps
            if np.any(np.maximum(st_new - cap, 0.0) > np.maximum(st_old - cap, 0.0) + GUARD_TOL):
                return "speed", {}

    lo, hi = max(a - s.context, 0), min(b + s.context, len(cand))
    tf_new = k.link_poses(cand[lo:hi])
    vals = k.values_np(tf_new[a - lo : b - lo])
    for key, v in vals.items():
        worse = np.minimum(base_vals[key], 0.0) - np.minimum(v, 0.0)
        if np.any(worse > GUARD_TOL):
            return f"{key}:{1e3 * float(worse.max()):.2f}mm@{a + int(np.argmax(worse))}", {}

    tf_old = tf_cur[lo:hi]
    jp_n, jr_n = link_jerks(tf_new[..., :3, 3], tf_new[..., :3, :3], fps=fps)
    jp_o, jr_o = link_jerks(tf_old[..., :3, 3], tf_old[..., :3, :3], fps=fps)
    jn = float(np.maximum(jp_n / s.detect_mps3, jr_n / s.detect_deg_per_s3).max())
    jo = float(np.maximum(jp_o / s.detect_mps3, jr_o / s.detect_deg_per_s3).max())
    if jn > jo - JERK_TOL:
        return "not_smoother", {}
    return "", {"tf": tf_new, "vals": vals}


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

    s = settings or WindowRepairSettings()
    t0 = time.perf_counter()
    q_orig = np.asarray(q_sol, dtype=np.float64)
    n = len(q_orig)
    fps_f = float(fps)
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
        stats["repair_s"] = round(time.perf_counter() - t0, 4)
        return q_orig.copy(), stats

    k = _get_kernels(solver_wrap, s)
    q = q_orig.copy()
    st = _ClipState(k, s, q_orig, frames, fps_f)
    v_step = (k.v_cap / fps_f) if k.v_cap is not None else None
    steps_sol = (
        np.abs(np.diff(q_orig[:, k.nq_f :], axis=0))
        if k.n_act > 0
        else np.zeros((max(n - 1, 0), 0), dtype=np.float64)
    )
    done = np.zeros(n, dtype=bool)
    frame_keys = [kk for kk, arr in frames.items() if isinstance(arr, np.ndarray) and arr.ndim >= 1]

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
                _window_start(q[i : i + win_len], s, k, link_score[i : i + win_len].max(axis=0))
                for i in idx
            ]
            q_win = np.stack([x[0] for x in starts], axis=0)
            j_sel = np.stack([x[1] for x in starts], axis=0)
            refs = {
                kk: np.stack([np.asarray(frames[kk])[i : i + win_len] for i in idx], axis=0)
                for kk in frame_keys
            }
            bv = [st.base_at(np.arange(i, i + win_len, dtype=np.int64)) for i in idx]
            sl_sc = np.stack(
                [np.maximum(0.0, -v["sc"]) if "sc" in v else np.zeros(win_len) for v in bv],
                axis=0,
            )
            sl_fl = np.stack(
                [np.maximum(0.0, -v["floor"]) if "floor" in v else np.zeros(win_len) for v in bv],
                axis=0,
            )
            if v_step is not None:
                caps = np.stack(
                    [np.maximum(v_step[None, :], steps_sol[i : i + win_len - 1]) for i in idx],
                    axis=0,
                )
            else:
                caps = np.full((s.batch, win_len - 1, k.n_act), 1e6, dtype=np.float64)
            pidx = np.stack(
                [
                    k.window_pairs(st.tf[i : i + win_len])
                    if k.sc is not None
                    else np.zeros((1,), dtype=np.int64)
                    for i in idx
                ],
                axis=0,
            )
            args = (
                jnp.asarray(q_win, dtype=jnp.float64),
                {kk: jnp.asarray(v) for kk, v in refs.items()},
                jnp.full((s.batch,), 1.0 / fps_f, dtype=jnp.float64),
                jnp.asarray(sl_sc, dtype=jnp.float64),
                jnp.asarray(sl_fl, dtype=jnp.float64),
                jnp.asarray(caps, dtype=jnp.float64),
                jnp.asarray(j_sel, dtype=jnp.int32),
                jnp.asarray(pidx, dtype=jnp.int32),
            )
            fn, c_s = k.sqp(win_len, args)
            stats["compile_s"] += c_s
            t1 = time.perf_counter()
            q_new = np.asarray(fn(*args)["q"], dtype=np.float64)
            stats["sqp_s"] += time.perf_counter() - t1

            for bi, (a, b) in enumerate(chunk):
                stats["windows"] += 1
                prev = q[a:b].copy()
                q[a:b] = q_new[bi, s.context : s.context + w]
                if k.n_act > 0:
                    q[a:b, k.nq_f :] = np.where(
                        k.free, np.clip(q[a:b, k.nq_f :], k.q_min, k.q_max), q[a:b, k.nq_f :]
                    )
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
                )
                if reason:
                    q[a:b] = prev
                    stats["rejected"] += 1
                    rkey = reason.split(":")[0]
                    stats["reasons"][rkey] = stats["reasons"].get(rkey, 0) + 1
                    continue
                st.keep(a, b, max(a - s.context, 0), new["tf"], new["vals"])
                stats["kept"] += 1
                stats["kept_windows"].append([int(a), int(b)])

    stats["changed_frames"] = int(np.any(np.abs(q - q_orig) > 0.0, axis=1).sum())
    stats["compile_s"] = round(float(stats["compile_s"]), 4)
    stats["sqp_s"] = round(float(stats["sqp_s"]), 4)
    stats["repair_s"] = round(max(0.0, time.perf_counter() - t0 - float(stats["compile_s"])), 4)
    return q, stats


__all__ = [
    "DEFAULT_DETECT_DEG_PER_S3",
    "DEFAULT_DETECT_MPS3",
    "GUARD_TOL",
    "JERK_TOL",
    "WindowRepairSettings",
    "bspline_basis",
    "link_jerks",
    "plan_windows",
    "repair_solved_trajectory",
]
