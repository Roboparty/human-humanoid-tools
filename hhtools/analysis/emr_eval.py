# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
#
# Metric definitions and evaluation thresholds adapted from EMR (Apache-2.0):
# https://github.com/Beat-in-our-hearts/EMR
"""Geometry-independent, mesh-accurate EMR kinematic evaluation suite.

Provides reproducible A/B benchmarking metrics aligned with EMR Appendix B
without sharing collision proxies with the solver (avoiding circular
validation):

* **Ground penetration** — exact lower-envelope height over real MuJoCo
  collision + visual geometry vertices per body (split into foot vs non-foot
  body links) at 1 / 2 / 3 / 5 / 10 mm thresholds plus peak penetration.
* **Self-collision** — pairwise signed GJK/EPA distances via
  ``mujoco.mj_geomDistance`` over an independently constructed non-adjacent
  body-pair graph, measured differentially against the zero-pose baseline so
  built-in CAD seam overlaps do not trigger false positives.
* **Proxy vs mesh gap** — optional diagnostic comparing solver proxy geometry
  (floor points / capsules) against true link meshes.
* **Contact, float, slide** — source-referenced (H2R ankle+toe or R2R
  ankle-only) contact intervals, ``Foot@2``, ``Float`` (> 3 cm), and
  horizontal sole slide (both mm/frame and m/s).
* **Fidelity & smoothness** — root-relative ``MPJPE`` and world ``g-MPJPE``
  plus separate ``root_drift_mm`` evaluated against *pre-EMR raw scaled
  targets*, limb direction errors (``upper_arm``, ``forearm``, ``thigh``,
  ``shank``, ``spine``), fps-normalized joint jerk (``filter_mode="none"``),
  unexplained single-frame joint jumps, URDF limit violations, and split
  ``compile_s`` / ``steady_fps`` timing.
* **Paired A/B & Pareto gate** — median, p95, worst-N paired clip summaries
  and Pareto non-regression gate verification.
"""

from __future__ import annotations

import hashlib
import math
import threading
import xml.etree.ElementTree as ET
from collections import OrderedDict, deque
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from hhtools.robot.mj_geometry import (
    mj_geom_surface_points as _mj_geom_surface_points,
)
from hhtools.robot.mj_geometry import (
    urdf_link_to_mj_body as _urdf_link_to_mj_body,
)

if TYPE_CHECKING:
    from hhtools.core.motion import Motion
    from hhtools.retarget.retarget_result import IKTargetTrace, RetargetedMotion
    from hhtools.robot.loader import URDFRobotModel

__all__ = [
    "EMREvalResult",
    "EMRProxyDiagnostic",
    "ParetoGateResult",
    "PairedMetricSummary",
    "check_pareto_gate",
    "detect_source_contacts",
    "evaluate_retargeted_motion",
    "summarize_ab_comparison",
]

# ---------------------------------------------------------------------------
# Protocol thresholds (EMR Appendix B)
# ---------------------------------------------------------------------------

ROBOT_CONTACT_HEIGHT_M = 0.02
FLOAT_HEIGHT_M = 0.03
FLOOR_PEN_THRESHOLDS_MM: tuple[int, ...] = (1, 2, 3, 5, 10)
SELF_PEN_THRESHOLDS_MM: tuple[int, ...] = (1, 10)
LIMIT_TOL_RAD = 1e-3
JUMP_RAD = 0.5
JUMP_SOURCE_SLOW_RAD = 0.25

DEFAULT_SOURCE_CONTACT_HEIGHT_M = 0.03
DEFAULT_SOURCE_CONTACT_SPEED_MPS = 0.30
DEFAULT_SOURCE_FLOOR_PERCENTILE = 5.0
DEFAULT_SOURCE_MIN_FRAMES = 3

# Limb direction pairs in canonical hhtools joint names.
_LIMB_SEGMENTS: dict[str, tuple[str, str]] = {
    "l_upper_arm": ("left_shoulder", "left_elbow"),
    "r_upper_arm": ("right_shoulder", "right_elbow"),
    "l_forearm": ("left_elbow", "left_wrist"),
    "r_forearm": ("right_elbow", "right_wrist"),
    "l_thigh": ("left_hip", "left_knee"),
    "r_thigh": ("right_hip", "right_knee"),
    "l_shank": ("left_knee", "left_ankle"),
    "r_shank": ("right_knee", "right_ankle"),
    "spine": ("hip_center", "shoulder_center"),
}

_LIMB_GROUPS: dict[str, tuple[str, ...]] = {
    "upper_arm": ("l_upper_arm", "r_upper_arm"),
    "forearm": ("l_forearm", "r_forearm"),
    "thigh": ("l_thigh", "r_thigh"),
    "shank": ("l_shank", "r_shank"),
    "spine": ("spine",),
}

_REGION_TOKENS: dict[str, tuple[str, ...]] = {
    "l_leg": ("left_hip", "left_knee", "left_ankle", "left_toe", "l_hip", "l_knee", "l_ankle"),
    "r_leg": ("right_hip", "right_knee", "right_ankle", "right_toe", "r_hip", "r_knee", "r_ankle"),
    "l_arm": ("left_shoulder", "left_elbow", "left_wrist", "l_shoulder", "l_elbow", "l_wrist"),
    "r_arm": ("right_shoulder", "right_elbow", "right_wrist", "r_shoulder", "r_elbow", "r_wrist"),
    "torso": ("waist", "torso", "spine", "chest", "pelvis"),
    "head": ("neck", "head"),
}

_SOURCE_REGION_CANONICAL: dict[str, tuple[str, ...]] = {
    "l_leg": ("left_hip", "left_knee", "left_ankle", "left_foot", "left_toe"),
    "r_leg": ("right_hip", "right_knee", "right_ankle", "right_foot", "right_toe"),
    "l_arm": ("left_shoulder", "left_elbow", "left_wrist", "left_hand"),
    "r_arm": ("right_shoulder", "right_elbow", "right_wrist", "right_hand"),
    "torso": ("hips", "pelvis", "spine", "spine1", "spine2", "spine3", "chest"),
    "head": ("neck", "head"),
}


# ---------------------------------------------------------------------------
# Result dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EMRProxyDiagnostic:
    """Gap between solver proxy geometry and true evaluation meshes."""

    proxy_vs_mesh_floor_max_gap_mm: float = 0.0
    proxy_vs_mesh_floor_mean_gap_mm: float = 0.0
    proxy_vs_mesh_self_max_gap_mm: float = 0.0
    proxy_vs_mesh_self_mean_gap_mm: float = 0.0


@dataclass(frozen=True)
class EMREvalResult:
    """Complete EMR-protocol kinematic evaluation of one retargeted clip."""

    clip_name: str
    robot_name: str
    num_frames: int
    fps: float
    contact_source: str  # "source_h2r" | "source_r2r" | "explicit" | "robot_self"
    raw_targets_provided: bool
    jerk_filter_mode: str = "none"

    # Ground penetration (overall, foot-only, non-foot body-only)
    floor_pen_rate_1mm: float = 0.0
    floor_pen_rate_2mm: float = 0.0
    floor_pen_rate_3mm: float = 0.0
    floor_pen_rate_5mm: float = 0.0
    floor_pen_rate_10mm: float = 0.0
    floor_pen_max_mm: float = 0.0
    # Collision-geoms-only floor penetration (disentangles visual-only mesh overhang)
    collision_floor_pen_rate_2mm: float = 0.0
    collision_floor_pen_max_mm: float = 0.0

    foot_floor_pen_rate_1mm: float = 0.0
    foot_floor_pen_rate_2mm: float = 0.0
    foot_floor_pen_rate_3mm: float = 0.0
    foot_floor_pen_rate_5mm: float = 0.0
    foot_floor_pen_rate_10mm: float = 0.0
    foot_floor_pen_max_mm: float = 0.0

    body_floor_pen_rate_1mm: float = 0.0
    body_floor_pen_rate_2mm: float = 0.0
    body_floor_pen_rate_3mm: float = 0.0
    body_floor_pen_rate_5mm: float = 0.0
    body_floor_pen_rate_10mm: float = 0.0
    body_floor_pen_max_mm: float = 0.0

    # Independent mesh self-collision (differential vs zero-pose baseline)
    self_pen_rate_1mm: float = 0.0
    self_pen_rate_10mm: float = 0.0
    self_pen_max_mm: float = 0.0
    eval_self_pair_count: int = 0

    # Foot contact, floating, sliding
    foot_contact_at_2cm: float = 0.0
    float_rate: float = 0.0
    foot_slide_mm: float = 0.0
    foot_slide_mps: float = 0.0

    # Tracking fidelity (against raw pre-EMR targets when provided)
    mpjpe_mm: float | None = None
    g_mpjpe_mm: float | None = None
    g_mpjpe_z_aligned_mm: float | None = None
    g_mpjpe_z_shift_mm: float | None = None
    root_drift_mm: float | None = None
    limb_dir_deg: dict[str, float] = field(default_factory=dict)
    limb_dir_mean_deg: float | None = None

    # Smoothness, feasibility, solver telemetry
    joint_jerk: float = 0.0
    joint_jump_rate: float = 0.0
    unexplained_jump_rate: float = 0.0
    limit_violation_rad: float = 0.0
    limit_violation_rate_1mrad: float = 0.0
    nonfinite_count: int = 0
    nonfinite_fallback_frames: int = 0
    constraint_overflow_count: int = 0

    # Timing (explicitly separated)
    compile_s: float | None = None
    solve_s: float | None = None
    steady_fps: float | None = None

    # Proxy-vs-mesh diagnostic (optional)
    proxy_diagnostic: EMRProxyDiagnostic | None = None

    # HOI / object placeholders (populated in Phase 3 / 4)
    contact_at_2mm: float | None = None
    contact_at_5mm: float | None = None
    obj_pen_max_mm: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PairedMetricSummary:
    """Paired baseline vs candidate distribution over matched clips."""

    metric: str
    lower_is_better: bool
    baseline_median: float
    candidate_median: float
    baseline_p95: float
    candidate_p95: float
    delta_median: float
    delta_p95: float
    worst_clips: tuple[tuple[str, float, float, float], ...]
    baseline_p05: float = 0.0
    candidate_p05: float = 0.0
    delta_p05: float = 0.0


@dataclass(frozen=True)
class ParetoGateResult:
    """Outcome of the Section 2.3 Pareto non-regression acceptance gate."""

    passed: bool
    hard_failures: tuple[str, ...]
    regressions: tuple[str, ...]
    improvements: tuple[str, ...]
    summaries: dict[str, PairedMetricSummary]
    applied_rel_tols: dict[str, float] = field(default_factory=dict)
    applied_abs_tols: dict[str, float] = field(default_factory=dict)
    datum_adjusted_clips: tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# Pure geometry helpers (no MuJoCo required at import time)
# ---------------------------------------------------------------------------


def _quat_xyzw_to_rotmat(q: NDArray[np.float64]) -> NDArray[np.float64]:
    """Convert xyzw quaternion(s) ``(..., 4)`` to rotation matrix ``(..., 3, 3)``."""
    arr = np.asarray(q, dtype=np.float64)
    norm = np.linalg.norm(arr, axis=-1, keepdims=True)
    safe = np.where(norm > 1e-12, arr / np.maximum(norm, 1e-12), np.array([0.0, 0.0, 0.0, 1.0]))
    x, y, z, w = safe[..., 0], safe[..., 1], safe[..., 2], safe[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    row0 = np.stack([1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)], axis=-1)
    row1 = np.stack([2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)], axis=-1)
    row2 = np.stack([2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)], axis=-1)
    return np.stack([row0, row1, row2], axis=-2)


def _hull_vertices(points: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return convex-hull vertices of ``points`` (exact for linear lower-envelope z)."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if pts.shape[0] <= 8:
        return pts
    from scipy.spatial import ConvexHull, QhullError

    uniq = np.unique(np.round(pts, 7), axis=0)
    if uniq.shape[0] <= 8:
        return uniq
    try:
        hull = ConvexHull(uniq)
        return uniq[hull.vertices]
    except (QhullError, ValueError):
        try:
            hull = ConvexHull(uniq, qhull_options="QJ")
            return uniq[hull.vertices]
        except (QhullError, ValueError):
            return uniq


# ---------------------------------------------------------------------------
# Source contact detection (H2R ankle+toe and R2R ankle-only)
# ---------------------------------------------------------------------------


def _contact_intervals(mask: NDArray[np.bool_], min_frames: int) -> list[tuple[int, int]]:
    arr = np.concatenate([[False], np.asarray(mask, dtype=bool), [False]])
    edges = np.flatnonzero(np.diff(arr.astype(np.int8)))
    return [
        (int(a), int(b))
        for a, b in zip(edges[::2], edges[1::2], strict=True)
        if b - a >= min_frames
    ]


def detect_source_contacts(
    positions: NDArray[np.float64],
    fps: float,
    *,
    ankle_indices: Sequence[int],
    toe_indices: Sequence[int] = (),
    height_margin: float = DEFAULT_SOURCE_CONTACT_HEIGHT_M,
    speed_thresh: float = DEFAULT_SOURCE_CONTACT_SPEED_MPS,
    floor_percentile: float = DEFAULT_SOURCE_FLOOR_PERCENTILE,
    min_frames: int = DEFAULT_SOURCE_MIN_FRAMES,
) -> NDArray[np.bool_]:
    """Detect per-frame source foot contacts ``(T, F)`` per EMR Appendix B.

    For each foot, a frame is in contact if the ankle (or optional toe) lies
    within ``height_margin`` of the clip-wide ``floor_percentile`` height AND
    has central-difference speed below ``speed_thresh``. Runs shorter than
    ``min_frames`` are dropped.
    """
    pos = np.asarray(positions, dtype=np.float64)
    n_frames = int(pos.shape[0])
    n_feet = len(ankle_indices)
    if n_frames == 0 or n_feet == 0:
        return np.zeros((n_frames, n_feet), dtype=bool)

    groups: list[NDArray[np.float64]] = [pos[:, list(ankle_indices), :]]
    if len(toe_indices) == n_feet:
        groups.append(pos[:, list(toe_indices), :])

    raw = np.zeros((n_frames, n_feet), dtype=bool)
    safe_fps = max(float(fps), 1e-6)
    for pts in groups:
        floor_z = float(np.percentile(pts[..., 2], floor_percentile))
        vel = np.zeros((n_frames, n_feet), dtype=np.float64)
        if n_frames > 1:
            d = np.linalg.norm(np.diff(pts, axis=0), axis=-1) * safe_fps
            if n_frames > 2:
                vel[1:-1] = 0.5 * (d[1:] + d[:-1])
            vel[0], vel[-1] = d[0], d[-1]
        raw |= (pts[..., 2] < floor_z + float(height_margin)) & (vel < float(speed_thresh))

    out = np.zeros_like(raw)
    min_len = max(1, int(min_frames))
    for f in range(n_feet):
        for a, b in _contact_intervals(raw[:, f], min_len):
            out[a:b, f] = True
    return out


# ---------------------------------------------------------------------------
# Robot kinematic / geometric evaluator helpers
# ---------------------------------------------------------------------------


def _foot_descendant_links(robot: URDFRobotModel) -> tuple[set[str], set[str]]:
    """Return ``(left_foot_links, right_foot_links)`` including all URDF descendants."""
    preset = robot.preset
    feet = preset.feet if isinstance(getattr(preset, "feet", None), dict) else {}
    ik_map = dict(preset.ik_map or {})
    children: dict[str, list[str]] = {}
    urdf_path = preset.urdf_path
    if urdf_path is not None and Path(urdf_path).is_file():
        root = ET.parse(urdf_path).getroot()
        for joint in root.findall("joint"):
            p = joint.find("parent")
            c = joint.find("child")
            if p is not None and c is not None:
                children.setdefault(str(p.get("link")), []).append(str(c.get("link")))

    def _descendants(seed: str | None) -> set[str]:
        if not seed:
            return set()
        seen: set[str] = set()
        stack = [str(seed)]
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            stack.extend(children.get(cur, ()))
        return seen

    left_seed = feet.get("left_contact_link") or _resolve_ik_link_name(ik_map.get("left_ankle"))
    right_seed = feet.get("right_contact_link") or _resolve_ik_link_name(ik_map.get("right_ankle"))
    return _descendants(left_seed), _descendants(right_seed)


def _resolve_ik_link_name(spec: Any) -> str | None:
    if spec is None:
        return None
    if isinstance(spec, str):
        return spec
    if isinstance(spec, Mapping):
        link = spec.get("t_body") or spec.get("link") or spec.get("body")
        return str(link) if link is not None else None
    return str(spec)


def _independent_body_pairs(
    mj_model: Any, body_geoms: Mapping[int, list[int]]
) -> tuple[list[tuple[int, int]], set[tuple[int, int]]]:
    """Build non-adjacent body pairs strictly from MuJoCo kinematics (solver-independent).

    Collapses geometry-less intermediate bodies (e.g., 3-DoF gimbal carriers) to
    exclude directly adjacent active bodies (``d_col < 2``). Also returns the
    subset ``rotary_two_hop_same_chain`` of pairs that lie exactly 2 hops apart
    on the same kinematic chain across two revolute (hinge) joints, so
    ``evaluate_retargeted_motion`` can distinguish verified rest-overlapping
    rotary gimbal housings from prismatic chains or non-housing collisions.
    """
    import mujoco

    active = sorted(bid for bid, gids in body_geoms.items() if gids)
    if len(active) < 2:
        return [], set()

    # Collapse rigidly welded bodies (static fixed-joint children when compiled with
    # fusestatic=False) onto their MuJoCo weld group so welded assemblies never
    # collide with themselves or with directly adjacent weld groups.
    weld_of = {b: int(mj_model.body_weldid[b]) for b in active}
    active_welds = sorted(set(weld_of.values()))
    if len(active_welds) < 2:
        return [], set()
    active_weld_set = set(active_welds)

    def _weld_parent(wid: int) -> int:
        p = int(mj_model.body_parentid[wid])
        return int(mj_model.body_weldid[p])

    # 1. Collapsed active weld-group graph (virtual root -1 links root-level groups).
    virtual_root = -1
    adj_col: dict[int, set[int]] = {w: set() for w in active_welds}
    adj_col[virtual_root] = set()
    parent_active: dict[int, int | None] = {w: None for w in active_welds}
    for w in active_welds:
        cur = _weld_parent(w)
        hops = 0
        while cur != w and hops < 64:
            if cur in active_weld_set:
                adj_col[w].add(cur)
                adj_col[cur].add(w)
                parent_active[w] = cur
                break
            nxt = _weld_parent(cur)
            if nxt == cur:
                break
            cur = nxt
            hops += 1
        if parent_active[w] is None:
            adj_col[w].add(virtual_root)
            adj_col[virtual_root].add(w)

    def _is_hinge_only_body(bid: int) -> bool:
        jadr = int(mj_model.body_jntadr[bid])
        jnum = int(mj_model.body_jntnum[bid])
        return jnum > 0 and all(
            int(mj_model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_HINGE)
            for j in range(jadr, jadr + jnum)
        )

    def _bfs(adj_map: dict[int, set[int]], start: int, max_d: int) -> dict[int, int]:
        dist = {start: 0}
        queue = deque([start])
        while queue:
            u = queue.popleft()
            if dist[u] >= max_d:
                continue
            for v in adj_map.get(u, ()):
                if v not in dist:
                    dist[v] = dist[u] + 1
                    queue.append(v)
        return dist

    weld_dists = {w: _bfs(adj_col, w, 2) for w in active_welds}
    pairs: list[tuple[int, int]] = []
    rotary_two_hop_same_chain: set[tuple[int, int]] = set()
    for i, a in enumerate(active):
        wa = weld_of[a]
        d_col = weld_dists[wa]
        for b in active[i + 1 :]:
            wb = weld_of[b]
            if wa == wb or d_col.get(wb, 999) < 2:
                continue
            pairs.append((a, b))
            # Check if wa and wb are exact 2-hop rotary ancestor/descendant across two
            # hinge joints (i.e. a 2-DoF rotary gimbal housing).
            pb = _weld_parent(wb)
            pa = _weld_parent(wa)
            if (
                pb != wb
                and _weld_parent(pb) == wa
                and _is_hinge_only_body(pb)
                and _is_hinge_only_body(wb)
            ) or (
                pa != wa
                and _weld_parent(pa) == wb
                and _is_hinge_only_body(pa)
                and _is_hinge_only_body(wa)
            ):
                rotary_two_hop_same_chain.add((a, b))
    return pairs, rotary_two_hop_same_chain


def _prim_lowest_world_point(
    gtype_tag: str,
    center_b: NDArray[np.float64],
    rot_b: NDArray[np.float64],
    size: NDArray[np.float64],
    rot_w: NDArray[np.float64],
    pos_w: NDArray[np.float64],
) -> tuple[float, NDArray[np.float64]]:
    """Exact analytic minimum world Z and contact point for curved MuJoCo primitives."""
    c_w = rot_w @ center_b + pos_w
    r_g = rot_w @ rot_b
    # Bottom row of r_g is world +Z expressed in the geom's local frame.
    rz = r_g[2]
    if gtype_tag == "sphere":
        rad = float(size[0])
        p_w = c_w - np.array([0.0, 0.0, rad], dtype=np.float64)
        return float(c_w[2] - rad), p_w
    if gtype_tag == "capsule":
        rad, half_len = float(size[0]), float(size[1])
        z_min = float(c_w[2] - half_len * abs(float(rz[2])) - rad)
        u2 = r_g[:, 2]
        if abs(float(rz[2])) > 1e-6:
            sgn = 1.0 if rz[2] > 0.0 else -1.0
            p_w = c_w - (sgn * half_len) * u2 - np.array([0.0, 0.0, rad], dtype=np.float64)
        else:
            p_w = c_w - np.array([0.0, 0.0, rad], dtype=np.float64)
        return z_min, p_w
    if gtype_tag == "cylinder":
        rad, half_len = float(size[0]), float(size[1])
        rho = math.hypot(float(rz[0]), float(rz[1]))
        z_min = float(c_w[2] - half_len * abs(float(rz[2])) - rad * rho)
        pz_loc = -half_len if rz[2] > 1e-6 else (half_len if rz[2] < -1e-6 else 0.0)
        if rho > 1e-9:
            px_loc = -rad * float(rz[0]) / rho
            py_loc = -rad * float(rz[1]) / rho
        else:
            px_loc, py_loc = 0.0, 0.0
        p_w = c_w + r_g @ np.array([px_loc, py_loc, pz_loc], dtype=np.float64)
        return z_min, p_w
    # Ellipsoid
    sx, sy, sz = float(size[0]), float(size[1]), float(size[2])
    denom = math.sqrt(
        (sx * float(rz[0])) ** 2 + (sy * float(rz[1])) ** 2 + (sz * float(rz[2])) ** 2
    )
    z_min = float(c_w[2] - denom)
    if denom > 1e-12:
        p_loc = np.array(
            [
                -(sx * sx * float(rz[0])) / denom,
                -(sy * sy * float(rz[1])) / denom,
                -(sz * sz * float(rz[2])) / denom,
            ],
            dtype=np.float64,
        )
        p_w = c_w + r_g @ p_loc
    else:
        p_w = c_w.copy()
    return z_min, p_w


def _prim_lowest_world_points_batch(
    gtype_tag: str,
    center_b: NDArray[np.float64],
    rot_b: NDArray[np.float64],
    size: NDArray[np.float64],
    rot_w: NDArray[np.float64],
    pos_w: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Vectorized analytic minimum world Z ``(T,)`` and contact point ``(T, 3)`` for primitives."""
    c_w = np.einsum("tab,b->ta", rot_w, center_b) + pos_w
    r_g = np.einsum("tab,bc->tac", rot_w, rot_b)
    rz = r_g[:, 2, :]
    if gtype_tag == "sphere":
        rad = float(size[0])
        p_w = c_w.copy()
        p_w[:, 2] -= rad
        return c_w[:, 2] - rad, p_w
    if gtype_tag == "capsule":
        rad, half_len = float(size[0]), float(size[1])
        rz2 = rz[:, 2]
        z_min = c_w[:, 2] - half_len * np.abs(rz2) - rad
        u2 = r_g[:, :, 2]
        sgn = np.where(np.abs(rz2) > 1e-6, np.where(rz2 > 0.0, 1.0, -1.0), 0.0)
        p_w = c_w - (sgn * half_len)[:, None] * u2
        p_w[:, 2] -= rad
        return z_min, p_w
    if gtype_tag == "cylinder":
        rad, half_len = float(size[0]), float(size[1])
        rz2 = rz[:, 2]
        rho = np.hypot(rz[:, 0], rz[:, 1])
        z_min = c_w[:, 2] - half_len * np.abs(rz2) - rad * rho
        pz_loc = np.where(rz2 > 1e-6, -half_len, np.where(rz2 < -1e-6, half_len, 0.0))
        safe_rho = np.where(rho > 1e-9, rho, 1.0)
        px_loc = np.where(rho > 1e-9, -rad * rz[:, 0] / safe_rho, 0.0)
        py_loc = np.where(rho > 1e-9, -rad * rz[:, 1] / safe_rho, 0.0)
        p_loc = np.stack([px_loc, py_loc, pz_loc], axis=-1)
        p_w = c_w + np.einsum("tab,tb->ta", r_g, p_loc)
        return z_min, p_w
    # Ellipsoid
    sx, sy, sz = float(size[0]), float(size[1]), float(size[2])
    denom = np.sqrt((sx * rz[:, 0]) ** 2 + (sy * rz[:, 1]) ** 2 + (sz * rz[:, 2]) ** 2)
    z_min = c_w[:, 2] - denom
    safe_d = np.where(denom > 1e-12, denom, 1.0)
    p_loc = np.where(
        (denom > 1e-12)[:, None],
        np.stack(
            [
                -(sx * sx * rz[:, 0]) / safe_d,
                -(sy * sy * rz[:, 1]) / safe_d,
                -(sz * sz * rz[:, 2]) / safe_d,
            ],
            axis=-1,
        ),
        0.0,
    )
    p_w = c_w + np.einsum("tab,tb->ta", r_g, p_loc)
    return z_min, p_w


def _geom_bounds_in_body(
    mj_model: Any,
    gid: int,
    surf_pts: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], float, NDArray[np.float64]]:
    """Exact enclosing ``(center_b, sphere_radius, half_extents_b)`` in owning body frame."""
    import mujoco

    gtype = int(mj_model.geom_type[gid])
    c_b = np.asarray(mj_model.geom_pos[gid], dtype=np.float64).copy()
    sz = np.asarray(mj_model.geom_size[gid], dtype=np.float64)
    if gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
        r = float(sz[0])
        return c_b, r, np.array([r, r, r], dtype=np.float64)
    if gtype in (
        int(mujoco.mjtGeom.mjGEOM_CAPSULE),
        int(mujoco.mjtGeom.mjGEOM_CYLINDER),
        int(mujoco.mjtGeom.mjGEOM_ELLIPSOID),
        int(mujoco.mjtGeom.mjGEOM_BOX),
    ):
        qw, qx, qy, qz = (float(v) for v in mj_model.geom_quat[gid])
        r_g = _quat_xyzw_to_rotmat(np.array([qx, qy, qz, qw], dtype=np.float64))
        if gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            rad, half_len = float(sz[0]), float(sz[1])
            half_b = np.abs(r_g[:, 2]) * half_len + rad
            return c_b, rad + half_len, half_b
        if gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
            rad, half_len = float(sz[0]), float(sz[1])
            u = r_g[:, 2]
            half_b = np.abs(u) * half_len + rad * np.sqrt(np.maximum(0.0, 1.0 - u * u))
            return c_b, float(math.hypot(rad, half_len)), half_b
        if gtype == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):
            sx, sy, sz_e = float(sz[0]), float(sz[1]), float(sz[2])
            half_b = np.sqrt(
                (r_g[:, 0] * sx) ** 2 + (r_g[:, 1] * sy) ** 2 + (r_g[:, 2] * sz_e) ** 2
            )
            return c_b, max(sx, sy, sz_e), half_b
        # BOX
        half_b = np.abs(r_g) @ np.abs(sz[:3])
        box_r = float(math.sqrt(float(sz[0]) ** 2 + float(sz[1]) ** 2 + float(sz[2]) ** 2))
        return c_b, box_r, half_b

    pts = surf_pts if surf_pts is not None else _mj_geom_surface_points(mj_model, gid)
    if pts.shape[0] > 0:
        p_min = np.min(pts, axis=0)
        p_max = np.max(pts, axis=0)
        center = 0.5 * (p_min + p_max)
        half_b = 0.5 * (p_max - p_min)
        rad = float(np.max(np.linalg.norm(pts - center, axis=1)))
        return center, rad, half_b
    return c_b, 1e6, np.array([1e6, 1e6, 1e6], dtype=np.float64)


_EVAL_MODEL_CACHE_LOCK = threading.Lock()
_EVAL_MODEL_CACHE: OrderedDict[str, dict[str, Any]] = OrderedDict()
_MAX_EVAL_MODEL_CACHE = 8


def _eval_model_cache_key(
    mj_model: Any,
    urdf_path: Path | None,
    has_free: bool,
    dof_qpos_adrs: NDArray[np.int64],
) -> str:
    h = hashlib.blake2b(digest_size=16)
    h.update(
        f"{mj_model.nbody}:{mj_model.ngeom}:{mj_model.njnt}:{mj_model.nmesh}:"
        f"{mj_model.nmeshvert}:{mj_model.nmeshface}:{int(has_free)}:{urdf_path}".encode()
    )
    if urdf_path is not None and urdf_path.is_file():
        try:
            h.update(urdf_path.read_bytes())
        except OSError:
            pass
    for attr in (
        "body_parentid",
        "body_pos",
        "body_quat",
        "jnt_type",
        "jnt_bodyid",
        "jnt_pos",
        "jnt_axis",
        "geom_type",
        "geom_bodyid",
        "geom_pos",
        "geom_quat",
        "geom_size",
        "geom_contype",
        "geom_conaffinity",
        "mesh_vert",
        "mesh_face",
    ):
        arr = getattr(mj_model, attr, None)
        if arr is not None:
            h.update(np.ascontiguousarray(arr).tobytes())
    h.update(np.ascontiguousarray(dof_qpos_adrs).tobytes())
    return h.hexdigest()


def _set_mj_pose(
    mj_model: Any,
    mj_data: Any,
    *,
    has_free: bool,
    root7: NDArray[np.float64] | None,
    dof_row: NDArray[np.float64],
    dof_qpos_adrs: NDArray[np.int64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Apply one frame to MuJoCo ``mj_data`` and run ``mj_kinematics``.

    Returns ``(R_ext, t_ext)`` — the external rigid root transform to compose on
    top of MuJoCo body world poses (identity when ``has_free`` is True).
    """
    import mujoco

    mj_data.qpos[:] = 0.0
    if has_free:
        if root7 is not None:
            mj_data.qpos[0:3] = root7[0:3]
            mj_data.qpos[3] = root7[6]  # w
            mj_data.qpos[4:7] = root7[3:6]  # xyz
        else:
            mj_data.qpos[3] = 1.0
        r_ext = np.eye(3, dtype=np.float64)
        t_ext = np.zeros(3, dtype=np.float64)
    elif root7 is not None:
        r_ext = _quat_xyzw_to_rotmat(root7[3:7])
        t_ext = root7[0:3].astype(np.float64, copy=False)
    else:
        r_ext = np.eye(3, dtype=np.float64)
        t_ext = np.zeros(3, dtype=np.float64)

    valid = dof_qpos_adrs >= 0
    if np.any(valid):
        mj_data.qpos[dof_qpos_adrs[valid]] = dof_row[valid]

    mujoco.mj_kinematics(mj_model, mj_data)
    return r_ext, t_ext


def _pair_min_geom_distance(
    mj_model: Any,
    mj_data: Any,
    geoms_a: Sequence[int],
    geoms_b: Sequence[int],
    distmax: float = 0.2,
) -> float:
    """Minimum exact signed GJK/EPA distance between two bodies' geoms."""
    import mujoco

    best = float(distmax)
    fromto = np.zeros(6, dtype=np.float64)
    for ga in geoms_a:
        for gb in geoms_b:
            cutoff = max(best, 1e-6)
            d = float(mujoco.mj_geomDistance(mj_model, mj_data, int(ga), int(gb), cutoff, fromto))
            best = min(best, d)
    return best


def _joint_region(name: str) -> str | None:
    low = str(name).lower()
    for region, tokens in _REGION_TOKENS.items():
        if any(tok in low for tok in tokens):
            return region
    return None


def _source_region_max_rot_rad(
    source_motion: Motion | None,
    n_frames: int,
) -> dict[str, NDArray[np.float64]]:
    """Per-frame max geodesic rotation step (rad) of source joints per body region."""
    if source_motion is None or n_frames < 2:
        return {}
    quats = getattr(source_motion, "quaternions", None)
    hier = getattr(source_motion, "hierarchy", None)
    if quats is None or hier is None:
        return {}
    q_arr = np.asarray(quats[:n_frames], dtype=np.float64)
    if q_arr.ndim != 3 or q_arr.shape[0] < 2:
        return {}

    names = [str(b).lower() for b in hier.bone_names]
    out: dict[str, NDArray[np.float64]] = {}
    for region, canonicals in _SOURCE_REGION_CANONICAL.items():
        idxs = [i for i, n in enumerate(names) if any(c in n for c in canonicals)]
        if not idxs:
            continue
        sub = q_arr[:, idxs, :]
        norms = np.linalg.norm(sub, axis=-1, keepdims=True)
        sub = sub / np.maximum(norms, 1e-12)
        dots = np.clip(np.abs(np.sum(sub[1:] * sub[:-1], axis=-1)), 0.0, 1.0)
        angles = 2.0 * np.arccos(dots)  # (T-1, K)
        out[region] = np.max(angles, axis=1)
    return out


def _direction_angle_deg(a: NDArray[np.float64], b: NDArray[np.float64]) -> NDArray[np.float64]:
    na = np.linalg.norm(a, axis=-1, keepdims=True)
    nb = np.linalg.norm(b, axis=-1, keepdims=True)
    ua = a / np.maximum(na, 1e-12)
    ub = b / np.maximum(nb, 1e-12)
    cos = np.clip(np.sum(ua * ub, axis=-1), -1.0, 1.0)
    return np.degrees(np.arccos(cos))


def _eval_proxy_floor_gap(
    robot_body_z_min: NDArray[np.float64],
    proxy_floor_points: Mapping[int, NDArray[np.float64]] | None,
    body_world_rot: NDArray[np.float64],
    body_world_pos: NDArray[np.float64],
) -> tuple[float, float]:
    """Max and mean vertical gap (mm) where true mesh dips below proxy floor points."""
    if not proxy_floor_points:
        return 0.0, 0.0
    t_len = body_world_pos.shape[0]
    if t_len == 0:
        return 0.0, 0.0
    proxy_z = np.full(t_len, np.inf, dtype=np.float64)
    for bid, pts in proxy_floor_points.items():
        if pts.shape[0] == 0:
            continue
        z = np.einsum("tj,pj->tp", body_world_rot[:, bid, 2, :], pts) + body_world_pos[:, bid, 2:3]
        proxy_z = np.minimum(proxy_z, np.min(z, axis=1))
    if not np.all(np.isfinite(proxy_z)):
        return 0.0, 0.0
    gap_mm = np.maximum(0.0, (proxy_z - robot_body_z_min) * 1e3)
    return float(np.max(gap_mm)), float(np.mean(gap_mm))


# ---------------------------------------------------------------------------
# Main evaluation entry point
# ---------------------------------------------------------------------------


def evaluate_retargeted_motion(
    robot: URDFRobotModel,
    retargeted: RetargetedMotion,
    *,
    source_motion: Motion | None = None,
    source_contact: NDArray[np.bool_] | None = None,
    raw_ik_targets: IKTargetTrace | None = None,
    ground_z: float = 0.0,
    is_r2r: bool = False,
    compile_s: float | None = None,
    solve_s: float | None = None,
    proxy_floor_points: Mapping[str, NDArray[np.float64]] | None = None,
    proxy_capsules: Mapping[str, Sequence[tuple[NDArray[np.float64], NDArray[np.float64], float]]]
    | None = None,
    self_collision_stride: int = 1,
) -> EMREvalResult:
    """Evaluate a retargeted trajectory with independent MuJoCo mesh geometry.

    Args:
        robot: Target robot model (MuJoCo model compiled lazily if needed).
        retargeted: Retargeted trajectory to score.
        source_motion: Optional source human/robot motion (used for contact
            labels and unexplained-jump filtering).
        source_contact: Optional explicit ``(T, 2)`` boolean contact mask
            (left, right); overrides automatic source contact detection.
        raw_ik_targets: Optional *pre-EMR* raw scaled target trace for MPJPE /
            g-MPJPE / limb-direction fidelity. Falls back to
            ``retargeted.ik_targets`` when omitted.
        ground_z: Flat ground plane height (m).
        is_r2r: True for Robot-to-Robot evaluation (ankle-only source contact).
        compile_s / solve_s: Optional explicit timing override; otherwise read
            from ``retargeted.meta.get("frax")``.
        proxy_floor_points / proxy_capsules: Optional solver proxy geometry
            (link name → arrays) for reporting proxy-vs-mesh discrepancy.
        self_collision_stride: Evaluate self-collision every N frames (>= 1).
    """
    import mujoco

    from hhtools.robot.loader import ensure_mujoco_model

    mj_model = ensure_mujoco_model(robot)
    mj_data = mujoco.MjData(mj_model)
    has_free = mj_model.njnt > 0 and int(mj_model.jnt_type[0]) == int(mujoco.mjtJoint.mjJNT_FREE)

    joint_q = np.asarray(retargeted.joint_q, dtype=np.float64)
    n_frames = int(joint_q.shape[0])
    fps = float(retargeted.sample_rate) if retargeted.sample_rate > 0 else 30.0
    dt = 1.0 / fps
    root_n = int(retargeted.root_coord_count)
    root7 = joint_q[:, :root_n] if root_n >= 7 else None
    dof_q = joint_q[:, root_n:] if joint_q.shape[1] > root_n else np.zeros((n_frames, 0))
    dof_names = tuple(retargeted.dof_names)

    nonfinite_count = int(np.count_nonzero(~np.isfinite(joint_q)))
    safe_root7 = np.where(np.isfinite(root7), root7, 0.0) if root7 is not None else None
    if safe_root7 is not None:
        q_norm = np.linalg.norm(safe_root7[:, 3:7], axis=1)
        bad_q = q_norm < 1e-9
        safe_root7[bad_q, 3:7] = np.array([0.0, 0.0, 0.0, 1.0])
    safe_dof_q = np.where(np.isfinite(dof_q), dof_q, 0.0)

    # Map retargeted DOF columns to MuJoCo qpos addresses and URDF limits.
    dof_qpos_adrs = np.full(len(dof_names), -1, dtype=np.int64)
    urdf_lo = np.full(len(dof_names), -np.inf, dtype=np.float64)
    urdf_hi = np.full(len(dof_names), np.inf, dtype=np.float64)
    joint_info_by_name = {j.name: j for j in robot.joints}
    for i, name in enumerate(dof_names):
        jid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid >= 0:
            dof_qpos_adrs[i] = int(mj_model.jnt_qposadr[jid])
        info = joint_info_by_name.get(name)
        if info is not None:
            if info.limit_lower is not None and math.isfinite(info.limit_lower):
                urdf_lo[i] = float(info.limit_lower)
            if info.limit_upper is not None and math.isfinite(info.limit_upper):
                urdf_hi[i] = float(info.limit_upper)

    # Collect or retrieve cached static per-model geometry, hulls, bounding spheres/AABBs,
    # and zero-pose self-collision baselines (keyed by content hash of MuJoCo model arrays).
    urdf_path = Path(robot.preset.urdf_path) if robot.preset.urdf_path else None
    model_key = _eval_model_cache_key(mj_model, urdf_path, has_free, dof_qpos_adrs)
    with _EVAL_MODEL_CACHE_LOCK:
        static_geo = _EVAL_MODEL_CACHE.get(model_key)
        if static_geo is not None:
            _EVAL_MODEL_CACHE.move_to_end(model_key)

    fromto_buf = np.zeros(6, dtype=np.float64)
    if static_geo is None:
        prim_tag_map = {
            int(mujoco.mjtGeom.mjGEOM_SPHERE): "sphere",
            int(mujoco.mjtGeom.mjGEOM_CAPSULE): "capsule",
            int(mujoco.mjtGeom.mjGEOM_CYLINDER): "cylinder",
            int(mujoco.mjtGeom.mjGEOM_ELLIPSOID): "ellipsoid",
        }
        _PrimEntry = tuple[str, NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]
        body_geoms: dict[int, list[int]] = {}
        body_coll_geoms: dict[int, list[int]] = {}
        body_hull_pts: dict[int, NDArray[np.float64]] = {}
        body_prims: dict[int, list[_PrimEntry]] = {}
        body_coll_hull_pts: dict[int, NDArray[np.float64]] = {}
        body_coll_prims: dict[int, list[_PrimEntry]] = {}
        for gid in range(int(mj_model.ngeom)):
            if int(mj_model.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_PLANE):
                continue  # static floor/wall planes are never robot self-geometry
            bid = int(mj_model.geom_bodyid[gid])
            if has_free and bid == 0:
                continue  # static world geoms (e.g. floor plane)
            body_geoms.setdefault(bid, []).append(gid)
            if int(mj_model.geom_contype[gid]) or int(mj_model.geom_conaffinity[gid]):
                body_coll_geoms.setdefault(bid, []).append(gid)

        geom_surf_cache: dict[int, NDArray[np.float64]] = {}
        geom_bounds_cache: dict[int, tuple[NDArray[np.float64], float, NDArray[np.float64]]] = {}

        def _split_poly_and_prims(
            gids: Sequence[int],
        ) -> tuple[
            NDArray[np.float64] | None,
            list[tuple[str, NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]],
        ]:
            poly_chunks: list[NDArray[np.float64]] = []
            prims: list[
                tuple[str, NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]
            ] = []
            for gid in gids:
                gtype = int(mj_model.geom_type[gid])
                tag = prim_tag_map.get(gtype)
                if tag is not None:
                    c_b = np.asarray(mj_model.geom_pos[gid], dtype=np.float64)
                    qw, qx, qy, qz = (float(v) for v in mj_model.geom_quat[gid])
                    r_b = _quat_xyzw_to_rotmat(np.array([qx, qy, qz, qw], dtype=np.float64))
                    sz = np.asarray(mj_model.geom_size[gid], dtype=np.float64)
                    prims.append((tag, c_b, r_b, sz))
                    if gid not in geom_bounds_cache:
                        geom_bounds_cache[gid] = _geom_bounds_in_body(mj_model, gid)
                else:
                    pts = geom_surf_cache.get(gid)
                    if pts is None:
                        pts = _mj_geom_surface_points(mj_model, gid)
                        geom_surf_cache[gid] = pts
                    if gid not in geom_bounds_cache:
                        geom_bounds_cache[gid] = _geom_bounds_in_body(mj_model, gid, surf_pts=pts)
                    if pts.shape[0] > 0:
                        poly_chunks.append(pts)
            hull = _hull_vertices(np.vstack(poly_chunks)) if poly_chunks else None
            return hull, prims

        for bid, gids in body_geoms.items():
            hull, prims = _split_poly_and_prims(gids)
            if hull is not None:
                body_hull_pts[bid] = hull
            if prims:
                body_prims[bid] = prims
            cgids = body_coll_geoms.get(bid)
            if cgids:
                if cgids == gids:
                    if hull is not None:
                        body_coll_hull_pts[bid] = hull
                    if prims:
                        body_coll_prims[bid] = prims
                else:
                    c_hull, c_prims = _split_poly_and_prims(cgids)
                    if c_hull is not None:
                        body_coll_hull_pts[bid] = c_hull
                    if c_prims:
                        body_coll_prims[bid] = c_prims

        link_to_mj = _urdf_link_to_mj_body(mj_model, urdf_path)
        raw_sc_pairs, rotary_two_hop = _independent_body_pairs(mj_model, body_geoms)
        zero_dof = np.zeros(len(dof_names), dtype=np.float64)
        _set_mj_pose(
            mj_model,
            mj_data,
            has_free=has_free,
            root7=np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
            dof_row=zero_dof,
            dof_qpos_adrs=dof_qpos_adrs,
        )
        xmat0 = np.asarray(mj_data.xmat, dtype=np.float64).reshape(int(mj_model.nbody), 3, 3)
        xpos0 = np.asarray(mj_data.xpos, dtype=np.float64)
        raw_pair_d0 = np.full(len(raw_sc_pairs), 0.2, dtype=np.float64)
        for p_idx, (a, b) in enumerate(raw_sc_pairs):
            best0 = 0.2
            for ga in body_geoms[a]:
                ca_b, ra, ha_b = geom_bounds_cache[ga]
                ca_w = xmat0[a] @ ca_b + xpos0[a]
                ha_w = np.abs(xmat0[a]) @ ha_b
                for gb in body_geoms[b]:
                    cb_b, rb, hb_b = geom_bounds_cache[gb]
                    cb_w = xmat0[b] @ cb_b + xpos0[b]
                    dv = ca_w - cb_w
                    lim0 = ra + rb + 1e-6
                    if float(dv[0] * dv[0] + dv[1] * dv[1] + dv[2] * dv[2]) >= lim0 * lim0:
                        continue
                    hb_w = np.abs(xmat0[b]) @ hb_b
                    if (
                        abs(float(dv[0])) - float(ha_w[0] + hb_w[0]) >= 1e-6
                        or abs(float(dv[1])) - float(ha_w[1] + hb_w[1]) >= 1e-6
                        or abs(float(dv[2])) - float(ha_w[2] + hb_w[2]) >= 1e-6
                    ):
                        continue
                    cutoff = max(best0, 1e-6)
                    d0_val = float(
                        mujoco.mj_geomDistance(
                            mj_model, mj_data, int(ga), int(gb), cutoff, fromto_buf
                        )
                    )
                    best0 = min(best0, d0_val)
            raw_pair_d0[p_idx] = best0
        keep_mask = np.array(
            [
                not (pair in rotary_two_hop and d0 < -0.005)
                for pair, d0 in zip(raw_sc_pairs, raw_pair_d0, strict=True)
            ],
            dtype=bool,
        )
        sc_pairs = [pair for pair, keep in zip(raw_sc_pairs, keep_mask, strict=True) if keep]
        pair_d0 = raw_pair_d0[keep_mask]
        pair_baseline = np.minimum(pair_d0, 0.0)
        static_geo = {
            "body_geoms": body_geoms,
            "body_hull_pts": body_hull_pts,
            "body_prims": body_prims,
            "body_coll_hull_pts": body_coll_hull_pts,
            "body_coll_prims": body_coll_prims,
            "geom_bounds_cache": geom_bounds_cache,
            "link_to_mj": link_to_mj,
            "sc_pairs": sc_pairs,
            "pair_baseline": pair_baseline,
        }
        with _EVAL_MODEL_CACHE_LOCK:
            _EVAL_MODEL_CACHE[model_key] = static_geo
            while len(_EVAL_MODEL_CACHE) > _MAX_EVAL_MODEL_CACHE:
                _EVAL_MODEL_CACHE.popitem(last=False)

    body_geoms = static_geo["body_geoms"]
    body_hull_pts = static_geo["body_hull_pts"]
    body_prims = static_geo["body_prims"]
    body_coll_hull_pts = static_geo["body_coll_hull_pts"]
    body_coll_prims = static_geo["body_coll_prims"]
    geom_bounds_cache = static_geo["geom_bounds_cache"]
    link_to_mj = static_geo["link_to_mj"]
    sc_pairs = static_geo["sc_pairs"]
    pair_baseline = static_geo["pair_baseline"]

    left_foot_links, right_foot_links = _foot_descendant_links(robot)
    left_foot_bids = {link_to_mj[k][0] for k in left_foot_links if k in link_to_mj}
    right_foot_bids = {link_to_mj[k][0] for k in right_foot_links if k in link_to_mj}
    foot_bids = left_foot_bids | right_foot_bids
    all_geom_bids = set(body_hull_pts) | set(body_prims)
    all_coll_bids = set(body_coll_hull_pts) | set(body_coll_prims)
    body_nonfoot_bids = {bid for bid in all_geom_bids if bid not in foot_bids}

    # Per-frame FK pass: body poses, exact floor envelopes, foot contact points, self-collision.
    n_bodies = int(mj_model.nbody)
    body_world_rot = np.zeros((n_frames, n_bodies, 3, 3), dtype=np.float64)
    body_world_pos = np.zeros((n_frames, n_bodies, 3), dtype=np.float64)

    foot_z_min = np.full((n_frames, 2), np.inf, dtype=np.float64)
    foot_xy_low = np.zeros((n_frames, 2, 2), dtype=np.float64)
    body_nonfoot_z_min = np.full(n_frames, np.inf, dtype=np.float64)
    overall_z_min = np.full(n_frames, np.inf, dtype=np.float64)
    collision_overall_z_min = np.full(n_frames, np.inf, dtype=np.float64)

    stride = max(1, int(self_collision_stride))
    sc_frames = list(range(0, n_frames, stride))
    self_excess_pen = np.zeros(len(sc_frames), dtype=np.float64)
    sc_frame_map = {f: idx for idx, f in enumerate(sc_frames)}

    # Proxy capsule diagnostic setup (optional).
    proxy_self_gaps: list[float] = []
    caps_by_body: dict[int, list[tuple[NDArray[np.float64], NDArray[np.float64], float]]] = {}
    if proxy_capsules:
        for lname, cap_list in proxy_capsules.items():
            if lname not in link_to_mj:
                continue
            bid, tx = link_to_mj[lname]
            for p0, p1, rad in cap_list:
                q0 = tx[:3, :3] @ np.asarray(p0, dtype=np.float64) + tx[:3, 3]
                q1 = tx[:3, :3] @ np.asarray(p1, dtype=np.float64) + tx[:3, 3]
                caps_by_body.setdefault(bid, []).append((q0, q1, float(rad)))

    # Pre-build flat broadphase geom-pair tables (exact sphere + exact rotated AABB culling).
    has_sc_broadphase = False
    if sc_pairs:
        u_gid_to_idx: dict[int, int] = {}
        u_bids_list: list[int] = []
        u_c_list: list[NDArray[np.float64]] = []
        u_r_list: list[float] = []
        u_h_list: list[NDArray[np.float64]] = []
        gp_ua_l: list[int] = []
        gp_ub_l: list[int] = []
        gp_ga_l: list[int] = []
        gp_gb_l: list[int] = []
        gp_pidx_l: list[int] = []
        gp_lim_l: list[float] = []
        gp_thresh_l: list[float] = []
        gp_dmax_l: list[float] = []
        gp_has_caps_l: list[bool] = []

        def _reg_geom(gid: int, bid: int) -> int:
            idx = u_gid_to_idx.get(gid)
            if idx is not None:
                return idx
            idx = len(u_bids_list)
            u_gid_to_idx[gid] = idx
            c_loc, r_loc, h_loc = geom_bounds_cache[gid]
            u_bids_list.append(bid)
            u_c_list.append(c_loc)
            u_r_list.append(r_loc)
            u_h_list.append(h_loc)
            return idx

        for p_idx, (a, b) in enumerate(sc_pairs):
            both_caps = bool(caps_by_body) and (a in caps_by_body) and (b in caps_by_body)
            base_p = float(pair_baseline[p_idx])
            thresh_p = max(base_p, 0.02) if both_caps else base_p
            dmax_p = 0.025 if both_caps else 0.005
            for ga in body_geoms[a]:
                ua = _reg_geom(ga, a)
                ra = u_r_list[ua]
                for gb in body_geoms[b]:
                    ub = _reg_geom(gb, b)
                    rb = u_r_list[ub]
                    gp_ua_l.append(ua)
                    gp_ub_l.append(ub)
                    gp_ga_l.append(int(ga))
                    gp_gb_l.append(int(gb))
                    gp_pidx_l.append(p_idx)
                    gp_lim_l.append(ra + rb + thresh_p + 1e-6)
                    gp_thresh_l.append(thresh_p + 1e-6)
                    gp_dmax_l.append(dmax_p)
                    gp_has_caps_l.append(both_caps)

        if gp_ua_l:
            has_sc_broadphase = True
            u_bids_arr = np.asarray(u_bids_list, dtype=np.int64)
            u_c_arr = np.asarray(u_c_list, dtype=np.float64)
            u_h_arr = np.asarray(u_h_list, dtype=np.float64)
            gp_ua_arr = np.asarray(gp_ua_l, dtype=np.int64)
            gp_ub_arr = np.asarray(gp_ub_l, dtype=np.int64)
            gp_ga_arr = np.asarray(gp_ga_l, dtype=np.int64)
            gp_gb_arr = np.asarray(gp_gb_l, dtype=np.int64)
            gp_pidx_arr = np.asarray(gp_pidx_l, dtype=np.int64)
            gp_lim_arr = np.asarray(gp_lim_l, dtype=np.float64)
            gp_lim_sq = np.where(gp_lim_arr > 0.0, gp_lim_arr * gp_lim_arr, -1.0)
            gp_thresh_arr = np.asarray(gp_thresh_l, dtype=np.float64)
            gp_dmax_arr = np.asarray(gp_dmax_l, dtype=np.float64)
            gp_has_caps_arr = np.asarray(gp_has_caps_l, dtype=bool)

    valid_dof_mask = dof_qpos_adrs >= 0
    has_valid_dofs = bool(np.any(valid_dof_mask))
    valid_qpos_adrs = dof_qpos_adrs[valid_dof_mask]
    safe_dof_valid = safe_dof_q[:, valid_dof_mask] if has_valid_dofs else None
    ext_rot_all = (
        _quat_xyzw_to_rotmat(safe_root7[:, 3:7])
        if (not has_free and safe_root7 is not None and n_frames > 0)
        else None
    )

    for f in range(n_frames):
        mj_data.qpos[:] = 0.0
        if has_free:
            if safe_root7 is not None:
                r7 = safe_root7[f]
                mj_data.qpos[0:3] = r7[0:3]
                mj_data.qpos[3] = r7[6]
                mj_data.qpos[4:7] = r7[3:6]
            else:
                mj_data.qpos[3] = 1.0
        if has_valid_dofs and safe_dof_valid is not None:
            mj_data.qpos[valid_qpos_adrs] = safe_dof_valid[f]
        mujoco.mj_kinematics(mj_model, mj_data)

        xmat = np.asarray(mj_data.xmat, dtype=np.float64).reshape(n_bodies, 3, 3)
        xpos = np.asarray(mj_data.xpos, dtype=np.float64)
        if has_free or safe_root7 is None:
            rot_w = xmat
            pos_w = xpos
            body_world_rot[f] = xmat
            body_world_pos[f] = xpos
        else:
            assert ext_rot_all is not None
            r_ext = ext_rot_all[f]
            t_ext = safe_root7[f, 0:3]
            rot_w = np.einsum("ab,nbc->nac", r_ext, xmat)
            pos_w = xpos @ r_ext.T + t_ext
            body_world_rot[f] = rot_w
            body_world_pos[f] = pos_w

        # Exact sphere + rotated-AABB broadphase-culled GJK/EPA self-collision check.
        sc_idx = sc_frame_map.get(f)
        if sc_idx is not None and has_sc_broadphase:
            u_mats = xmat[u_bids_arr]
            u_centers = np.einsum("gab,gb->ga", u_mats, u_c_arr) + xpos[u_bids_arr]
            diff = u_centers[gp_ua_arr] - u_centers[gp_ub_arr]
            d2 = diff[:, 0] * diff[:, 0] + diff[:, 1] * diff[:, 1] + diff[:, 2] * diff[:, 2]
            cands = np.flatnonzero(d2 < gp_lim_sq)
            if cands.size > 0:
                u_half_w = np.einsum("gab,gb->ga", np.abs(u_mats), u_h_arr)
                abs_d = np.abs(diff[cands])
                sum_h = u_half_w[gp_ua_arr[cands]] + u_half_w[gp_ub_arr[cands]]
                aabb_ok = np.all(abs_d - sum_h < gp_thresh_arr[cands, None], axis=1)
                cands = cands[aabb_ok]
            if cands.size > 0:
                touched: dict[int, tuple[float, bool]] = {}
                for k_i in cands:
                    p_idx = int(gp_pidx_arr[k_i])
                    prev_entry = touched.get(p_idx)
                    cur_best = float(gp_dmax_arr[k_i]) if prev_entry is None else prev_entry[0]
                    cutoff = cur_best if cur_best > 1e-6 else 1e-6
                    d_val = float(
                        mujoco.mj_geomDistance(
                            mj_model,
                            mj_data,
                            int(gp_ga_arr[k_i]),
                            int(gp_gb_arr[k_i]),
                            cutoff,
                            fromto_buf,
                        )
                    )
                    if prev_entry is None or d_val < cur_best:
                        touched[p_idx] = (
                            d_val if d_val < cur_best else cur_best,
                            bool(gp_has_caps_arr[k_i]),
                        )
                worst_excess = 0.0
                for p_idx, (best_d, check_caps) in touched.items():
                    excess = float(pair_baseline[p_idx] - best_d)
                    worst_excess = max(worst_excess, excess)
                    if check_caps and best_d < 0.02:
                        a, b = sc_pairs[p_idx]
                        cap_d = _min_capsule_distance_for_bodies_map(
                            caps_by_body, rot_w, pos_w, a, b
                        )
                        if math.isfinite(cap_d):
                            proxy_self_gaps.append(max(0.0, (cap_d - best_d) * 1e3))
                self_excess_pen[sc_idx] = worst_excess

    # Vectorized exact floor lower envelopes across all T frames: convex hulls for polyhedra
    # + analytic support for curved primitives (bit-equivalent to per-frame evaluation).
    if n_frames > 0:
        for side_idx, side_bids in enumerate((left_foot_bids, right_foot_bids)):
            side_chunks: list[NDArray[np.float64]] = []
            for bid in side_bids:
                r_b_all = body_world_rot[:, bid]
                p_b_all = body_world_pos[:, bid]
                pts = body_hull_pts.get(bid)
                if pts is not None and pts.shape[0] > 0:
                    world_pts = np.einsum("tab,pb->tpa", r_b_all, pts) + p_b_all[:, None, :]
                    side_chunks.append(world_pts)
                for tag, c_b, r_b, sz in body_prims.get(bid, ()):
                    _, p_w_batch = _prim_lowest_world_points_batch(
                        tag, c_b, r_b, sz, r_b_all, p_b_all
                    )
                    side_chunks.append(p_w_batch[:, None, :])
            if side_chunks:
                pooled = np.concatenate(side_chunks, axis=1)  # (T, N_pts, 3)
                zs = pooled[:, :, 2]
                best_z = np.min(zs, axis=1)
                near = zs <= best_z[:, None] + 0.01
                counts = np.maximum(np.sum(near, axis=1), 1)
                best_xy = np.sum(pooled[:, :, :2] * near[:, :, None], axis=1) / counts[:, None]
                foot_z_min[:, side_idx] = best_z
                foot_xy_low[:, side_idx] = best_xy

        for bid in body_nonfoot_bids:
            r_b_all = body_world_rot[:, bid]
            p_b_all = body_world_pos[:, bid]
            pts = body_hull_pts.get(bid)
            if pts is not None and pts.shape[0] > 0:
                z_b = np.min(r_b_all[:, 2, :] @ pts.T, axis=1) + p_b_all[:, 2]
                body_nonfoot_z_min = np.minimum(body_nonfoot_z_min, z_b)
            for tag, c_b, r_b, sz in body_prims.get(bid, ()):
                z_p, _ = _prim_lowest_world_points_batch(tag, c_b, r_b, sz, r_b_all, p_b_all)
                body_nonfoot_z_min = np.minimum(body_nonfoot_z_min, z_p)
        overall_z_min = np.minimum(np.min(foot_z_min, axis=1), body_nonfoot_z_min)

        for bid in all_coll_bids:
            r_b_all = body_world_rot[:, bid]
            p_b_all = body_world_pos[:, bid]
            cpts = body_coll_hull_pts.get(bid)
            if cpts is not None and cpts.shape[0] > 0:
                cz_b = np.min(r_b_all[:, 2, :] @ cpts.T, axis=1) + p_b_all[:, 2]
                collision_overall_z_min = np.minimum(collision_overall_z_min, cz_b)
            for tag, c_b, r_b, sz in body_coll_prims.get(bid, ()):
                z_p, _ = _prim_lowest_world_points_batch(tag, c_b, r_b, sz, r_b_all, p_b_all)
                collision_overall_z_min = np.minimum(collision_overall_z_min, z_p)

    # Ground penetration statistics (meters -> mm).
    foot_min_both = np.min(foot_z_min, axis=1)
    foot_pen_m = np.where(
        np.isfinite(foot_min_both), np.maximum(0.0, ground_z - foot_min_both), 0.0
    )
    body_pen_m = np.where(
        np.isfinite(body_nonfoot_z_min), np.maximum(0.0, ground_z - body_nonfoot_z_min), 0.0
    )
    overall_pen_m = np.where(
        np.isfinite(overall_z_min), np.maximum(0.0, ground_z - overall_z_min), 0.0
    )

    def _pen_rates(pen_m: NDArray[np.float64]) -> dict[int, float]:
        if n_frames == 0:
            return {mm: 0.0 for mm in FLOOR_PEN_THRESHOLDS_MM}
        return {mm: float(np.mean(pen_m > mm * 1e-3)) for mm in FLOOR_PEN_THRESHOLDS_MM}

    overall_rates = _pen_rates(overall_pen_m)
    foot_rates = _pen_rates(foot_pen_m)
    body_rates = _pen_rates(body_pen_m)

    # Self-collision rates (excess penetration past zero-pose baseline).
    self_rate_1mm = float(np.mean(self_excess_pen > 1e-3)) if self_excess_pen.size else 0.0
    self_rate_10mm = float(np.mean(self_excess_pen > 1e-2)) if self_excess_pen.size else 0.0
    self_max_mm = float(np.max(self_excess_pen) * 1e3) if self_excess_pen.size else 0.0

    # Source contact resolution (H2R, R2R, explicit, or robot-self fallback).
    contact_mask, contact_source = _resolve_contact_mask(
        n_frames=n_frames,
        fps=fps,
        foot_z_min=foot_z_min,
        ground_z=ground_z,
        source_motion=source_motion,
        source_contact=source_contact,
        is_r2r=is_r2r,
    )

    # Foot@2, Float (>3cm), and Slide metrics.
    foot_above = foot_z_min - ground_z
    valid_contact = contact_mask & np.isfinite(foot_above)
    if np.any(valid_contact):
        foot_contact_at_2cm = float(np.mean(foot_above[valid_contact] < ROBOT_CONTACT_HEIGHT_M))
        float_rate = float(np.mean(foot_above[valid_contact] > FLOAT_HEIGHT_M))
    else:
        foot_contact_at_2cm = 0.0
        float_rate = 0.0

    slide_steps_m: list[NDArray[np.float64]] = []
    if n_frames > 1:
        robot_contact = np.isfinite(foot_above) & (foot_above < ROBOT_CONTACT_HEIGHT_M)
        both_contact = contact_mask & robot_contact
        pair_contact = both_contact[1:] & both_contact[:-1]
        disp = np.linalg.norm(np.diff(foot_xy_low, axis=0), axis=-1)  # (T-1, 2)
        if np.any(pair_contact):
            slide_steps_m.append(disp[pair_contact])
    if slide_steps_m:
        all_slides = np.concatenate(slide_steps_m)
        foot_slide_mm = float(np.mean(all_slides) * 1e3)
        foot_slide_mps = float(np.mean(all_slides) * fps)
    else:
        foot_slide_mm = 0.0
        foot_slide_mps = 0.0

    # Tracking fidelity (MPJPE, g-MPJPE, Z-aligned g-MPJPE, root drift, limb direction errors).
    trace = raw_ik_targets if raw_ik_targets is not None else retargeted.ik_targets
    raw_targets_provided = raw_ik_targets is not None
    (
        mpjpe_mm,
        g_mpjpe_mm,
        g_mpjpe_z_aligned_mm,
        g_mpjpe_z_shift_mm,
        root_drift_mm,
        limb_dir_deg,
        limb_dir_mean_deg,
    ) = _compute_fidelity(
        trace=trace,
        link_to_mj=link_to_mj,
        body_world_rot=body_world_rot,
        body_world_pos=body_world_pos,
        n_frames=n_frames,
    )

    # Smoothness, jumps, joint limits.
    if n_frames >= 4 and safe_dof_q.shape[1] > 0:
        jerk_vec = np.diff(safe_dof_q, n=3, axis=0) / (dt**3)
        joint_jerk = float(np.sqrt(np.mean(np.sum(jerk_vec**2, axis=1))))
    else:
        joint_jerk = 0.0

    joint_jump_rate = 0.0
    unexplained_jump_rate = 0.0
    if n_frames >= 2 and safe_dof_q.shape[1] > 0:
        dq = np.abs(np.diff(safe_dof_q, axis=0))  # (T-1, D)
        jump_mask = dq > JUMP_RAD
        joint_jump_rate = float(np.mean(np.any(jump_mask, axis=1)))
        src_rot = _source_region_max_rot_rad(source_motion, n_frames)
        if src_rot:
            unexp = np.zeros(n_frames - 1, dtype=bool)
            for j_idx, j_name in enumerate(dof_names):
                j_jump = jump_mask[:, j_idx]
                if not np.any(j_jump):
                    continue
                reg = _joint_region(j_name)
                if reg is not None and reg in src_rot:
                    unexp |= j_jump & (src_rot[reg] < JUMP_SOURCE_SLOW_RAD)
                else:
                    unexp |= j_jump
            unexplained_jump_rate = float(np.mean(unexp))
        else:
            unexplained_jump_rate = joint_jump_rate

    if safe_dof_q.size > 0:
        viol_lo = np.maximum(0.0, urdf_lo[None, :] - safe_dof_q)
        viol_hi = np.maximum(0.0, safe_dof_q - urdf_hi[None, :])
        viol = np.maximum(viol_lo, viol_hi)
        limit_violation_rad = float(np.max(viol))
        limit_violation_rate_1mrad = float(np.mean(np.any(viol > LIMIT_TOL_RAD, axis=1)))
    else:
        limit_violation_rad = 0.0
        limit_violation_rate_1mrad = 0.0

    # Timing & overflow telemetry from metadata.
    frax_meta = retargeted.meta.get("frax") if isinstance(retargeted.meta, Mapping) else None
    if not isinstance(frax_meta, Mapping):
        frax_meta = {}
    overflow_count = int(frax_meta.get("constraint_overflow_count", 0) or 0)
    nonfinite_fallback_frames = int(frax_meta.get("nonfinite_fallback_frames", 0) or 0)
    coll_pen_m = np.where(
        np.isfinite(collision_overall_z_min),
        np.maximum(0.0, ground_z - collision_overall_z_min),
        0.0,
    )
    coll_floor_rate_2mm = float(np.mean(coll_pen_m > 0.002)) if coll_pen_m.size else 0.0
    coll_floor_max_mm = float(np.max(coll_pen_m) * 1e3) if coll_pen_m.size else 0.0
    eff_compile = (
        float(compile_s)
        if compile_s is not None
        else (float(frax_meta["compile_s"]) if "compile_s" in frax_meta else None)
    )
    eff_solve = (
        float(solve_s)
        if solve_s is not None
        else (
            float(frax_meta["solve_s"])
            if "solve_s" in frax_meta
            else (float(frax_meta["batch_solve_s"]) if "batch_solve_s" in frax_meta else None)
        )
    )
    steady_fps = (
        float(n_frames / eff_solve)
        if eff_solve is not None and eff_solve > 0.0 and n_frames > 0
        else None
    )

    # Optional proxy-vs-mesh diagnostic.
    proxy_diag = None
    if proxy_floor_points is not None or proxy_capsules is not None:
        mapped_floor: dict[int, NDArray[np.float64]] = {}
        if proxy_floor_points:
            for lname, pts in proxy_floor_points.items():
                if lname not in link_to_mj:
                    continue
                bid, tx = link_to_mj[lname]
                arr = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
                local_in_body = arr @ tx[:3, :3].T + tx[:3, 3]
                if bid in mapped_floor:
                    mapped_floor[bid] = np.vstack([mapped_floor[bid], local_in_body])
                else:
                    mapped_floor[bid] = local_in_body
        fl_max, fl_mean = _eval_proxy_floor_gap(
            overall_z_min, mapped_floor, body_world_rot, body_world_pos
        )
        sc_max = float(np.max(proxy_self_gaps)) if proxy_self_gaps else 0.0
        sc_mean = float(np.mean(proxy_self_gaps)) if proxy_self_gaps else 0.0
        proxy_diag = EMRProxyDiagnostic(
            proxy_vs_mesh_floor_max_gap_mm=fl_max,
            proxy_vs_mesh_floor_mean_gap_mm=fl_mean,
            proxy_vs_mesh_self_max_gap_mm=sc_max,
            proxy_vs_mesh_self_mean_gap_mm=sc_mean,
        )

    return EMREvalResult(
        clip_name=str(retargeted.name),
        robot_name=str(robot.preset.name),
        num_frames=n_frames,
        fps=fps,
        contact_source=contact_source,
        raw_targets_provided=raw_targets_provided,
        jerk_filter_mode="none",
        floor_pen_rate_1mm=overall_rates[1],
        floor_pen_rate_2mm=overall_rates[2],
        floor_pen_rate_3mm=overall_rates[3],
        floor_pen_rate_5mm=overall_rates[5],
        floor_pen_rate_10mm=overall_rates[10],
        floor_pen_max_mm=float(np.max(overall_pen_m) * 1e3) if overall_pen_m.size else 0.0,
        collision_floor_pen_rate_2mm=coll_floor_rate_2mm,
        collision_floor_pen_max_mm=coll_floor_max_mm,
        foot_floor_pen_rate_1mm=foot_rates[1],
        foot_floor_pen_rate_2mm=foot_rates[2],
        foot_floor_pen_rate_3mm=foot_rates[3],
        foot_floor_pen_rate_5mm=foot_rates[5],
        foot_floor_pen_rate_10mm=foot_rates[10],
        foot_floor_pen_max_mm=float(np.max(foot_pen_m) * 1e3) if foot_pen_m.size else 0.0,
        body_floor_pen_rate_1mm=body_rates[1],
        body_floor_pen_rate_2mm=body_rates[2],
        body_floor_pen_rate_3mm=body_rates[3],
        body_floor_pen_rate_5mm=body_rates[5],
        body_floor_pen_rate_10mm=body_rates[10],
        body_floor_pen_max_mm=float(np.max(body_pen_m) * 1e3) if body_pen_m.size else 0.0,
        self_pen_rate_1mm=self_rate_1mm,
        self_pen_rate_10mm=self_rate_10mm,
        self_pen_max_mm=self_max_mm,
        eval_self_pair_count=len(sc_pairs),
        foot_contact_at_2cm=foot_contact_at_2cm,
        float_rate=float_rate,
        foot_slide_mm=foot_slide_mm,
        foot_slide_mps=foot_slide_mps,
        mpjpe_mm=mpjpe_mm,
        g_mpjpe_mm=g_mpjpe_mm,
        g_mpjpe_z_aligned_mm=g_mpjpe_z_aligned_mm,
        g_mpjpe_z_shift_mm=g_mpjpe_z_shift_mm,
        root_drift_mm=root_drift_mm,
        limb_dir_deg=limb_dir_deg,
        limb_dir_mean_deg=limb_dir_mean_deg,
        joint_jerk=joint_jerk,
        joint_jump_rate=joint_jump_rate,
        unexplained_jump_rate=unexplained_jump_rate,
        limit_violation_rad=limit_violation_rad,
        limit_violation_rate_1mrad=limit_violation_rate_1mrad,
        nonfinite_count=nonfinite_count,
        nonfinite_fallback_frames=nonfinite_fallback_frames,
        constraint_overflow_count=overflow_count,
        compile_s=eff_compile,
        solve_s=eff_solve,
        steady_fps=steady_fps,
        proxy_diagnostic=proxy_diag,
    )


def _min_capsule_distance_for_bodies_map(
    caps_by_body: Mapping[int, Sequence[tuple[NDArray[np.float64], NDArray[np.float64], float]]],
    rot_w: NDArray[np.float64],
    pos_w: NDArray[np.float64],
    bid_a: int,
    bid_b: int,
) -> float:
    caps_a = caps_by_body.get(bid_a)
    caps_b = caps_by_body.get(bid_b)
    if not caps_a or not caps_b:
        return math.inf
    ra_mat = rot_w[bid_a]
    pa_vec = pos_w[bid_a]
    rb_mat = rot_w[bid_b]
    pb_vec = pos_w[bid_b]
    best = math.inf
    for a0, a1, ra in caps_a:
        wa0 = ra_mat @ a0 + pa_vec
        wa1 = ra_mat @ a1 + pa_vec
        for b0, b1, rb in caps_b:
            wb0 = rb_mat @ b0 + pb_vec
            wb1 = rb_mat @ b1 + pb_vec
            d = _np_segment_distance(wa0, wa1, wb0, wb1) - ra - rb
            best = min(best, d)
    return best


def _min_capsule_distance_for_bodies(
    caps: Sequence[tuple[int, NDArray[np.float64], NDArray[np.float64], float]],
    rot_w: NDArray[np.float64],
    pos_w: NDArray[np.float64],
    bid_a: int,
    bid_b: int,
) -> float:
    caps_a = [c for c in caps if c[0] == bid_a]
    caps_b = [c for c in caps if c[0] == bid_b]
    if not caps_a or not caps_b:
        return math.inf
    best = math.inf
    for _, a0, a1, ra in caps_a:
        wa0 = rot_w[bid_a] @ a0 + pos_w[bid_a]
        wa1 = rot_w[bid_a] @ a1 + pos_w[bid_a]
        for _, b0, b1, rb in caps_b:
            wb0 = rot_w[bid_b] @ b0 + pos_w[bid_b]
            wb1 = rot_w[bid_b] @ b1 + pos_w[bid_b]
            d = _np_segment_distance(wa0, wa1, wb0, wb1) - ra - rb
            best = min(best, d)
    return best


def _np_segment_distance(
    a0: NDArray[np.float64],
    a1: NDArray[np.float64],
    b0: NDArray[np.float64],
    b1: NDArray[np.float64],
) -> float:
    d1, d2, r = a1 - a0, b1 - b0, a0 - b0
    a = float(np.dot(d1, d1))
    e = float(np.dot(d2, d2))
    f = float(np.dot(d2, r))
    c = float(np.dot(d1, r))
    b = float(np.dot(d1, d2))
    denom = a * e - b * b
    eps = 1e-12
    if a <= eps and e <= eps:
        return float(np.linalg.norm(r))
    if a <= eps:
        s = 0.0
        t = float(np.clip(f / e, 0.0, 1.0))
    elif e <= eps:
        t = 0.0
        s = float(np.clip(-c / a, 0.0, 1.0))
    else:
        s = float(np.clip((b * f - c * e) / denom, 0.0, 1.0)) if denom > eps * (a * e) else 0.0
        t = (b * s + f) / e
        if t < 0.0:
            t = 0.0
            s = float(np.clip(-c / a, 0.0, 1.0))
        elif t > 1.0:
            t = 1.0
            s = float(np.clip((b - c) / a, 0.0, 1.0))
    pa = a0 + s * d1
    pb = b0 + t * d2
    return float(np.linalg.norm(pb - pa))


def _resolve_contact_mask(
    *,
    n_frames: int,
    fps: float,
    foot_z_min: NDArray[np.float64],
    ground_z: float,
    source_motion: Motion | None,
    source_contact: NDArray[np.bool_] | None,
    is_r2r: bool,
) -> tuple[NDArray[np.bool_], str]:
    if source_contact is not None:
        arr = np.asarray(source_contact, dtype=bool)
        if arr.shape != (n_frames, 2):
            raise ValueError(f"source_contact must have shape ({n_frames}, 2), got {arr.shape}")
        return arr, "explicit"

    if source_motion is not None and source_motion.num_frames >= n_frames:
        if getattr(source_motion, "up_axis", "Z") != "Z":
            from hhtools.core.coord import to_up_axis

            source_motion = to_up_axis(source_motion, "Z")
        names = [str(b) for b in source_motion.hierarchy.bone_names]
        low = [n.lower() for n in names]

        def _find(candidates: Sequence[str]) -> int | None:
            for c in candidates:
                if c in low:
                    return low.index(c)
            for c in candidates:
                for i, name in enumerate(low):
                    if c in name:
                        return i
            return None

        la = _find(("left_ankle", "leftfoot", "l_ankle", "lankle"))
        ra = _find(("right_ankle", "rightfoot", "r_ankle", "rankle"))
        if la is not None and ra is not None:
            pos = np.asarray(source_motion.positions[:n_frames], dtype=np.float64)
            toes: tuple[int, ...] = ()
            if not is_r2r:
                lt = _find(("left_toe", "lefttoebase", "lefttoe", "left_foot", "l_toe", "ltoe"))
                rt = _find(("right_toe", "righttoebase", "righttoe", "right_foot", "r_toe", "rtoe"))
                if lt is not None and rt is not None and lt != la and rt != ra:
                    toes = (lt, rt)
            mask = detect_source_contacts(pos, fps, ankle_indices=(la, ra), toe_indices=toes)
            return mask, ("source_r2r" if is_r2r or not toes else "source_h2r")

    # Fallback when no source motion was provided: infer contact from solved robot feet.
    above = foot_z_min - ground_z
    return np.isfinite(above) & (above < ROBOT_CONTACT_HEIGHT_M), "robot_self"


def _compute_fidelity(
    *,
    trace: IKTargetTrace | None,
    link_to_mj: Mapping[str, tuple[int, NDArray[np.float64]]],
    body_world_rot: NDArray[np.float64],
    body_world_pos: NDArray[np.float64],
    n_frames: int,
) -> tuple[
    float | None,
    float | None,
    float | None,
    float | None,
    float | None,
    dict[str, float],
    float | None,
]:
    if trace is None or n_frames == 0 or len(trace.canonical_names) == 0:
        return None, None, None, None, None, {}, None

    t_pos = np.asarray(trace.positions[:n_frames], dtype=np.float64)
    offsets = np.asarray(trace.link_offsets, dtype=np.float64)
    if t_pos.shape[0] != n_frames:
        return None, None, None, None, None, {}, None

    solved_by_name: dict[str, NDArray[np.float64]] = {}
    target_by_name: dict[str, NDArray[np.float64]] = {}
    global_errs: list[NDArray[np.float64]] = []
    diffs_list: list[NDArray[np.float64]] = []
    matched_names: list[str] = []

    for i, (cname, link) in enumerate(zip(trace.canonical_names, trace.t_body_links, strict=True)):
        entry = link_to_mj.get(link)
        if entry is None:
            continue
        bid, tx = entry
        off_in_body = tx[:3, :3] @ offsets[i] + tx[:3, 3]
        world_p = (
            np.einsum("tab,b->ta", body_world_rot[:, bid], off_in_body) + body_world_pos[:, bid]
        )
        tgt_p = t_pos[:, i]
        if not (np.all(np.isfinite(world_p)) and np.all(np.isfinite(tgt_p))):
            continue
        solved_by_name[cname] = world_p
        target_by_name[cname] = tgt_p
        matched_names.append(cname)
        diff = world_p - tgt_p
        diffs_list.append(diff)
        global_errs.append(np.linalg.norm(diff, axis=-1))

    if not global_errs:
        return None, None, None, None, None, {}, None

    g_mpjpe_mm = float(np.mean(np.stack(global_errs, axis=1)) * 1e3)
    # Exact 1D convex minimization of mean Euclidean error f(dz) = mean(||e - dz * z_hat||_2),
    # guaranteeing g_mpjpe_z_aligned_mm <= g_mpjpe_mm and returning optimal datum shift dz*.
    diffs = np.stack(diffs_list, axis=1)  # (T, M, 3)
    xy2 = diffs[..., 0] ** 2 + diffs[..., 1] ** 2
    ez = diffs[..., 2]
    ez_lo, ez_hi = float(np.min(ez)), float(np.max(ez))

    def _mean_err(dz: float) -> float:
        return float(np.mean(np.sqrt(xy2 + (ez - dz) ** 2)))

    if ez_hi - ez_lo <= 1e-12:
        dz_star = ez_lo
        min_err_m = _mean_err(dz_star)
    else:
        from scipy.optimize import minimize_scalar

        opt = minimize_scalar(_mean_err, bounds=(ez_lo, ez_hi), method="bounded")
        dz_star = float(opt.x)
        min_err_m = float(opt.fun)
        err0 = g_mpjpe_mm * 1e-3
        if err0 < min_err_m:
            dz_star, min_err_m = 0.0, err0
    g_mpjpe_z_aligned_mm = float(min_err_m * 1e3)
    g_mpjpe_z_shift_mm = float(dz_star * 1e3)

    # Root reference for root-relative MPJPE and separate root drift.
    root_key = next((k for k in ("hips", "pelvis") if k in solved_by_name), None)
    if root_key is not None:
        r_sol = solved_by_name[root_key]
        r_tgt = target_by_name[root_key]
        root_drift_mm = float(np.mean(np.linalg.norm(r_sol - r_tgt, axis=-1)) * 1e3)
        rel_errs = [
            np.linalg.norm((solved_by_name[k] - r_sol) - (target_by_name[k] - r_tgt), axis=-1)
            for k in matched_names
        ]
        mpjpe_mm = float(np.mean(np.stack(rel_errs, axis=1)) * 1e3)
    else:
        root_drift_mm = None
        mpjpe_mm = g_mpjpe_mm

    # Limb direction errors.
    for d in (solved_by_name, target_by_name):
        if "left_hip" in d and "right_hip" in d:
            d["hip_center"] = 0.5 * (d["left_hip"] + d["right_hip"])
        if "left_shoulder" in d and "right_shoulder" in d:
            d["shoulder_center"] = 0.5 * (d["left_shoulder"] + d["right_shoulder"])

    per_seg: dict[str, float] = {}
    for seg, (a, b) in _LIMB_SEGMENTS.items():
        if (
            a in solved_by_name
            and b in solved_by_name
            and a in target_by_name
            and b in target_by_name
        ):
            ang = _direction_angle_deg(
                target_by_name[b] - target_by_name[a],
                solved_by_name[b] - solved_by_name[a],
            )
            per_seg[seg] = float(np.mean(ang))

    limb_dir_deg: dict[str, float] = {}
    for grp, segs in _LIMB_GROUPS.items():
        vals = [per_seg[s] for s in segs if s in per_seg]
        if vals:
            limb_dir_deg[grp] = float(np.mean(vals))
    limb_dir_mean = float(np.mean(list(limb_dir_deg.values()))) if limb_dir_deg else None
    return (
        mpjpe_mm,
        g_mpjpe_mm,
        g_mpjpe_z_aligned_mm,
        g_mpjpe_z_shift_mm,
        root_drift_mm,
        limb_dir_deg,
        limb_dir_mean,
    )


# ---------------------------------------------------------------------------
# Paired A/B statistics and Pareto non-regression gate
# ---------------------------------------------------------------------------

_DEFAULT_AB_METRICS: tuple[tuple[str, bool], ...] = (
    ("floor_pen_rate_2mm", True),
    ("floor_pen_max_mm", True),
    ("collision_floor_pen_rate_2mm", True),
    ("collision_floor_pen_max_mm", True),
    ("foot_floor_pen_rate_2mm", True),
    ("body_floor_pen_rate_2mm", True),
    ("self_pen_rate_10mm", True),
    ("self_pen_max_mm", True),
    ("foot_contact_at_2cm", False),
    ("float_rate", True),
    ("foot_slide_mm", True),
    ("mpjpe_mm", True),
    ("g_mpjpe_mm", True),
    ("g_mpjpe_z_aligned_mm", True),
    ("root_drift_mm", True),
    ("limb_dir_mean_deg", True),
    ("joint_jerk", True),
    ("unexplained_jump_rate", True),
    ("limit_violation_rad", True),
    ("compile_s", True),
    ("steady_fps", False),
)


def _index_eval_results(
    rows: Sequence[EMREvalResult],
    *,
    role: str,
) -> dict[tuple[str, str], EMREvalResult]:
    out: dict[tuple[str, str], EMREvalResult] = {}
    for r in rows:
        key = (r.robot_name, r.clip_name)
        if key in out:
            raise ValueError(f"duplicate (robot_name, clip_name) key {key!r} in {role}")
        out[key] = r
    return out


def summarize_ab_comparison(
    baseline: Sequence[EMREvalResult],
    candidate: Sequence[EMREvalResult],
    *,
    worst_n: int = 3,
) -> dict[str, PairedMetricSummary]:
    """Compute paired median, p95, and worst-N deltas across matched clips."""
    base_by_key = _index_eval_results(baseline, role="baseline")
    cand_by_key = _index_eval_results(candidate, role="candidate")
    keys = sorted(set(base_by_key) & set(cand_by_key))
    if not keys:
        raise ValueError("baseline and candidate share no matched (robot_name, clip_name) clips")

    summaries: dict[str, PairedMetricSummary] = {}
    for metric, lower_is_better in _DEFAULT_AB_METRICS:
        triples: list[tuple[str, float, float]] = []
        for k in keys:
            bv = getattr(base_by_key[k], metric)
            cv = getattr(cand_by_key[k], metric)
            if bv is None or cv is None:
                continue
            bf, cf = float(bv), float(cv)
            if math.isfinite(bf) and math.isfinite(cf):
                triples.append((f"{k[0]}:{k[1]}", bf, cf))
        if not triples:
            continue
        b_arr = np.array([t[1] for t in triples], dtype=np.float64)
        c_arr = np.array([t[2] for t in triples], dtype=np.float64)
        b_med, c_med = float(np.median(b_arr)), float(np.median(c_arr))
        b_p95, c_p95 = float(np.percentile(b_arr, 95)), float(np.percentile(c_arr, 95))
        b_p05, c_p05 = float(np.percentile(b_arr, 5)), float(np.percentile(c_arr, 5))
        # Order worst regressions first (positive regression score = worse).
        scored = [
            (cid, bv, cv, (cv - bv) if lower_is_better else (bv - cv)) for cid, bv, cv in triples
        ]
        scored.sort(key=lambda item: -item[3])
        summaries[metric] = PairedMetricSummary(
            metric=metric,
            lower_is_better=lower_is_better,
            baseline_median=b_med,
            candidate_median=c_med,
            baseline_p95=b_p95,
            candidate_p95=c_p95,
            delta_median=c_med - b_med,
            delta_p95=c_p95 - b_p95,
            worst_clips=tuple(scored[: max(1, int(worst_n))]),
            baseline_p05=b_p05,
            candidate_p05=c_p05,
            delta_p05=c_p05 - b_p05,
        )
    return summaries


def check_pareto_gate(
    baseline: Sequence[EMREvalResult],
    candidate: Sequence[EMREvalResult],
    *,
    p95_rel_tol: float = 0.05,
    p95_rel_tols: Mapping[str, float] | None = None,
    p95_abs_tols: Mapping[str, float] | None = None,
    min_improvements: int = 1,
    allow_underground_baseline_datum: bool = False,
) -> ParetoGateResult:
    """Verify the Section 2.3 Pareto non-regression gate over paired clips.

    Args:
        allow_underground_baseline_datum: When ``True``, matched clips where
            ``baseline.floor_pen_max_mm > 5.0`` (i.e. the baseline itself sinks
            underground due to a mis-specified foot datum) evaluate global
            tracking via exact convex ``g_mpjpe_z_aligned_mm`` while enforcing
            the strict anti-float bound ``|dZ*| <= baseline.floor_pen_max_mm + 5.0``;
            grounded clips still strictly gate raw ``g_mpjpe_mm``.
    """
    summaries = summarize_ab_comparison(baseline, candidate)
    base_by_key = _index_eval_results(baseline, role="baseline")
    cand_by_key = _index_eval_results(candidate, role="candidate")
    matched_keys = sorted(set(base_by_key) & set(cand_by_key))
    abs_tols = {
        "floor_pen_rate_2mm": 0.005,
        "self_pen_rate_10mm": 0.005,
        "mpjpe_mm": 2.0,
        "g_mpjpe_mm": 3.0,
        "joint_jerk": 50.0,
        "unexplained_jump_rate": 0.005,
        "steady_fps": 10.0,
        **(dict(p95_abs_tols) if p95_abs_tols else {}),
    }
    rel_tols_override = {str(k): float(v) for k, v in (p95_rel_tols or {}).items()}

    hard_failures: list[str] = []
    for k in sorted(set(base_by_key) - set(cand_by_key)):
        hard_failures.append(f"candidate missing baseline clip {k[0]}:{k[1]}")

    for r in candidate:
        if r.num_frames <= 0:
            hard_failures.append(f"{r.robot_name}:{r.clip_name} has 0 frames")
        if r.nonfinite_count > 0:
            hard_failures.append(f"{r.robot_name}:{r.clip_name} has {r.nonfinite_count} nonfinite")
        if r.nonfinite_fallback_frames > 0:
            hard_failures.append(
                f"{r.robot_name}:{r.clip_name} had {r.nonfinite_fallback_frames} "
                "nonfinite_fallback_frames"
            )
        if r.limit_violation_rad > LIMIT_TOL_RAD:
            hard_failures.append(
                f"{r.robot_name}:{r.clip_name} limit_violation_rad={r.limit_violation_rad:.4f}"
            )

    regressions: list[str] = []
    gate_metrics = (
        "floor_pen_rate_2mm",
        "self_pen_rate_10mm",
        "mpjpe_mm",
        "g_mpjpe_mm",
        "joint_jerk",
        "unexplained_jump_rate",
        "steady_fps",
    )
    # Missing or non-finite values on gated metrics must hard-fail so corrupted or dropped
    # metrics can never silently skip a regression or turn a gate FAIL into PASS.
    for m in gate_metrics:
        for k in matched_keys:
            bv = getattr(base_by_key[k], m)
            cv = getattr(cand_by_key[k], m)
            if bv is not None and not math.isfinite(float(bv)):
                hard_failures.append(f"{k[0]}:{k[1]} nonfinite baseline {m}")
            elif (
                bv is not None
                and math.isfinite(float(bv))
                and (cv is None or not math.isfinite(float(cv)))
            ):
                hard_failures.append(f"{k[0]}:{k[1]} missing/nonfinite candidate {m}")

    datum_adjusted_clips: list[str] = []
    applied_rel_tols: dict[str, float] = {}
    applied_abs_tols: dict[str, float] = {}
    for m in gate_metrics:
        rel_tol = float(rel_tols_override.get(m, p95_rel_tol))
        abs_tol = float(abs_tols.get(m, 0.0))
        if m == "g_mpjpe_mm" and allow_underground_baseline_datum and matched_keys:
            b_vals: list[float] = []
            c_vals: list[float] = []
            datum_valid = True
            for k in matched_keys:
                br, cr = base_by_key[k], cand_by_key[k]
                if br.floor_pen_max_mm is None or not math.isfinite(float(br.floor_pen_max_mm)):
                    hard_failures.append(
                        f"{k[0]}:{k[1]} missing/nonfinite baseline floor_pen_max_mm "
                        "required for underground-baseline datum check"
                    )
                    datum_valid = False
                    continue
                base_floor_pen = float(br.floor_pen_max_mm)
                if base_floor_pen > 5.0:
                    clip_ok = True
                    if br.g_mpjpe_z_aligned_mm is None or not math.isfinite(
                        float(br.g_mpjpe_z_aligned_mm)
                    ):
                        hard_failures.append(
                            f"{k[0]}:{k[1]} missing/nonfinite baseline g_mpjpe_z_aligned_mm "
                            "required for underground-baseline datum check"
                        )
                        clip_ok = False
                    if cr.g_mpjpe_z_aligned_mm is None or not math.isfinite(
                        float(cr.g_mpjpe_z_aligned_mm)
                    ):
                        hard_failures.append(
                            f"{k[0]}:{k[1]} missing/nonfinite candidate g_mpjpe_z_aligned_mm "
                            "required for underground-baseline datum check"
                        )
                        clip_ok = False
                    if cr.g_mpjpe_z_shift_mm is None or not math.isfinite(
                        float(cr.g_mpjpe_z_shift_mm)
                    ):
                        hard_failures.append(
                            f"{k[0]}:{k[1]} missing/nonfinite candidate g_mpjpe_z_shift_mm "
                            "required for underground-baseline datum cap"
                        )
                        clip_ok = False
                    else:
                        max_shift = base_floor_pen + 5.0
                        dz = float(cr.g_mpjpe_z_shift_mm)
                        if abs(dz) > max_shift:
                            hard_failures.append(
                                f"{k[0]}:{k[1]} vertical datum shift |dZ*|={abs(dz):.1f} mm "
                                f"exceeds underground baseline cap {max_shift:.1f} mm"
                            )
                            clip_ok = False
                    if not clip_ok:
                        datum_valid = False
                        continue
                    b_eff = float(br.g_mpjpe_z_aligned_mm)
                    c_eff = float(cr.g_mpjpe_z_aligned_mm)
                    dz = float(cr.g_mpjpe_z_shift_mm)
                    datum_adjusted_clips.append(
                        f"{k[0]}:{k[1]} (base_floor_pen={base_floor_pen:.1f} mm, dZ*={dz:+.1f} mm)"
                    )
                    b_vals.append(b_eff)
                    c_vals.append(c_eff)
                else:
                    if br.g_mpjpe_mm is None:
                        continue
                    if not math.isfinite(float(br.g_mpjpe_mm)):
                        datum_valid = False
                        continue
                    if cr.g_mpjpe_mm is None or not math.isfinite(float(cr.g_mpjpe_mm)):
                        datum_valid = False
                        continue
                    b_vals.append(float(br.g_mpjpe_mm))
                    c_vals.append(float(cr.g_mpjpe_mm))
            if b_vals and datum_valid:
                applied_rel_tols[m] = rel_tol
                applied_abs_tols[m] = abs_tol
                b_p95 = float(np.percentile(np.asarray(b_vals, dtype=np.float64), 95))
                c_p95 = float(np.percentile(np.asarray(c_vals, dtype=np.float64), 95))
                tol = max(abs_tol, abs(b_p95) * rel_tol)
                if not (math.isfinite(b_p95) and math.isfinite(c_p95)):
                    hard_failures.append(f"{m} (datum-adjusted) produced non-finite p95")
                elif c_p95 > b_p95 + tol:
                    regressions.append(
                        f"{m} (datum-adjusted) p95 regressed: {b_p95:.4g} -> {c_p95:.4g}"
                    )
            continue

        s = summaries.get(m)
        if s is None:
            continue
        applied_rel_tols[m] = rel_tol
        applied_abs_tols[m] = abs_tol
        if s.lower_is_better:
            tol = max(abs_tol, abs(s.baseline_p95) * rel_tol)
            if s.candidate_p95 > s.baseline_p95 + tol:
                regressions.append(
                    f"{m} p95 regressed: {s.baseline_p95:.4g} -> {s.candidate_p95:.4g}"
                )
        else:
            # For higher-is-better metrics (e.g. steady_fps), the worst-case tail is p05.
            tol = max(abs_tol, abs(s.baseline_p05) * rel_tol)
            if s.candidate_p05 < s.baseline_p05 - tol:
                regressions.append(
                    f"{m} p05 regressed: {s.baseline_p05:.4g} -> {s.candidate_p05:.4g}"
                )

    # Significant improvement checks (aligned with Section 2.3 targets).
    improvement_rules: tuple[tuple[str, str, float], ...] = (
        ("floor_pen_rate_2mm", "p95", 0.50),
        ("foot_slide_mm", "median", 0.30),
        ("float_rate", "median", 0.30),
        ("self_pen_rate_10mm", "p95", 0.40),
        ("limb_dir_mean_deg", "median", 0.20),
    )
    improvements: list[str] = []
    for metric, stat, frac in improvement_rules:
        # Require finite candidate values on every clip where baseline is present, and
        # refuse improvement credit if any baseline value for this metric is non-finite.
        has_nonfinite_base = any(
            getattr(base_by_key[k], metric) is not None
            and not math.isfinite(float(getattr(base_by_key[k], metric)))
            for k in matched_keys
        )
        complete = (not has_nonfinite_base) and all(
            (getattr(cand_by_key[k], metric) is not None)
            and math.isfinite(float(getattr(cand_by_key[k], metric)))
            for k in matched_keys
            if getattr(base_by_key[k], metric) is not None
        )
        if not complete:
            continue
        s = summaries.get(metric)
        if s is None:
            continue
        bval = s.baseline_p95 if stat == "p95" else s.baseline_median
        cval = s.candidate_p95 if stat == "p95" else s.candidate_median
        if bval > 1e-9 and cval <= bval * (1.0 - frac):
            improvements.append(f"{metric} {stat} improved: {bval:.4g} -> {cval:.4g}")

    passed = not hard_failures and not regressions and len(improvements) >= int(min_improvements)
    return ParetoGateResult(
        passed=passed,
        hard_failures=tuple(hard_failures),
        regressions=tuple(regressions),
        improvements=tuple(improvements),
        summaries=summaries,
        applied_rel_tols=applied_rel_tols,
        applied_abs_tols=applied_abs_tols,
        datum_adjusted_clips=tuple(datum_adjusted_clips),
    )
