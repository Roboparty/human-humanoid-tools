# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
# Adapted in part from Extreme Motion Retargeting (EMR, Apache-2.0).
"""Dexterous hand kinematic/geometric model, polynomial coupling, and URDF discovery.

Zero heavy top-level imports (``jax``, ``frax``, ``mujoco``, ``torch``, ``coacd`` are
never imported at module load time).  All kinematics and geometry run on pure NumPy /
SciPy / trimesh + lazy JAX / frax.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import tempfile
import xml.etree.ElementTree as ET
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import ConvexHull

from hhtools.retarget.dexterous.human_hand import FINGER_NAMES, N_HAND_KEYPOINTS, Side
from hhtools.retarget.frax_backend._urdf import zero_pose_link_transforms
from hhtools.robot.base import JointInfo, LinkInfo

_log = logging.getLogger(__name__)

_HAND_CACHE_VERSION = 7
_MIN_FINGER_BRANCHES = 3

_FINGER_TOKENS: dict[str, tuple[str, ...]] = {
    "thumb": ("thumb", "f1", "finger1", "finger_1", "digit1", "th_", "_th"),
    "index": ("index", "f2", "finger2", "finger_2", "digit2", "idx", "ff_"),
    "middle": ("middle", "mid", "f3", "finger3", "finger_3", "digit3", "mf_"),
    "ring": ("ring", "f4", "finger4", "finger_4", "digit4", "rf_"),
    "pinky": ("pinky", "little", "f5", "finger5", "finger_5", "digit5", "lf_"),
}

_HAND_LINK_TOKENS = (
    "thumb",
    "index",
    "middle",
    "ring",
    "pinky",
    "little",
    "finger",
    "phalanx",
    "proximal",
    "distal",
    "metacarpal",
    "knuckle",
    "tip",
    "palm",
)

_DEFAULT_INERTIA_ATTRS = (
    ("ixx", "1e-4"),
    ("ixy", "0"),
    ("ixz", "0"),
    ("iyy", "1e-4"),
    ("iyz", "0"),
    ("izz", "1e-4"),
)


def finger_pairs() -> tuple[tuple[int, int], ...]:
    """All 10 unordered pairs ``(a, b)`` with ``0 <= a < b < 5`` across the 5 fingers."""
    return tuple((a, b) for a in range(5) for b in range(a + 1, 5))


# --------------------------------------------------------------------------- polynomial coupling
@dataclass(frozen=True)
class JointCoupling:
    """Passive joint driven by one actuated source via Horner polynomial.

    ``value(theta) = sum_{k=0}^{d} polycoef[k] * theta**k`` (radians), matching both
    URDF ``<mimic multiplier=m offset=o>`` (``polycoef=(o, m)``) and MuJoCo
    ``<equality><joint polycoef="..."/>`` (e.g., quadratic RP Hand DH116S laws).
    """

    source: str
    polycoef: tuple[float, ...]

    def __post_init__(self) -> None:
        if not self.source:
            raise ValueError("JointCoupling.source must be non-empty")
        coefs = tuple(float(c) for c in self.polycoef)
        if not 2 <= len(coefs) <= 5:
            raise ValueError(f"polycoef needs 2..5 entries, got {len(coefs)}")
        object.__setattr__(self, "polycoef", coefs)

    def value(self, x: Any) -> Any:
        out = 0.0 * x + self.polycoef[-1]
        for c in reversed(self.polycoef[:-1]):
            out = out * x + c
        return out

    def deriv(self, x: Any) -> Any:
        dcoefs = tuple(self.polycoef[k] * k for k in range(1, len(self.polycoef)))
        out = 0.0 * x + dcoefs[-1]
        for c in reversed(dcoefs[:-1]):
            out = out * x + c
        return out


def _compose_linear_poly(outer: tuple[float, ...], inner: tuple[float, ...]) -> tuple[float, ...]:
    """Compose ``outer(inner(x))`` when ``outer`` is linear ``(o, m)``."""
    o0, o1 = float(outer[0]), float(outer[1])
    out = [o1 * float(c) for c in inner]
    out[0] += o0
    return tuple(out)


def resolve_joint_couplings(
    joints: Sequence[JointInfo],
    overrides: Mapping[str, JointCoupling] | None = None,
) -> dict[str, JointCoupling]:
    """Resolve all passive/coupled joints (URDF ``<mimic>`` + polynomial overrides).

    Flattens linear transitive mimic chains ``j3 -> j2 -> j1`` directly to their root
    actuated source and rejects cycles cleanly.
    """
    raw: dict[str, JointCoupling] = {}
    moving_names = {j.name for j in joints if j.is_actuated}
    for j in joints:
        if j.is_actuated and j.is_mimic and j.mimic_joint is not None:
            raw[j.name] = JointCoupling(
                source=j.mimic_joint,
                polycoef=(float(j.mimic_offset), float(j.mimic_multiplier)),
            )
    if overrides:
        for follower, coup in overrides.items():
            if follower in moving_names:
                raw[str(follower)] = coup

    resolved: dict[str, JointCoupling] = {}
    for follower in raw:
        cur = follower
        poly = raw[cur].polycoef
        src = raw[cur].source
        visited = {cur}
        while src in raw:
            if src in visited:
                raise ValueError(f"cyclic joint coupling detected involving {src!r}")
            visited.add(src)
            parent = raw[src]
            if len(poly) != 2:
                raise ValueError(
                    f"nonlinear coupling on {follower!r} cannot chain through passive joint {src!r}"
                )
            poly = _compose_linear_poly(poly, parent.polycoef)
            src = parent.source
        if src not in moving_names:
            raise ValueError(f"coupled joint {follower!r} references unknown source {src!r}")
        resolved[follower] = JointCoupling(source=src, polycoef=poly)
    return resolved


# --------------------------------------------------------------------------- hand specs
@dataclass(frozen=True)
class FingerSpec:
    """Kinematic description of one finger chain on a dexterous hand."""

    name: str
    segment_links: dict[str, str]  # ("proximal", ["middle",] "distal") -> link name
    tip_link: str
    tip_offset_local: tuple[float, float, float] = (0.0, 0.0, 0.0)
    joints: tuple[str, ...] = ()
    actuated_joints: tuple[str, ...] = ()

    @property
    def segments(self) -> tuple[str, ...]:
        return tuple(self.segment_links.keys())


@dataclass(frozen=True)
class KeypointMap:
    """Robot mapping of the 21 canonical human hand keypoints."""

    links: tuple[str, ...]  # length 21
    tip_offsets_local: NDArray[np.float64]  # (21, 3) link-local point offset per keypoint
    palm_links: tuple[str, str]  # (index_mcp_link, middle_mcp_link)
    collision_excluded: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if len(self.links) != N_HAND_KEYPOINTS:
            raise ValueError(
                f"KeypointMap requires {N_HAND_KEYPOINTS} links, got {len(self.links)}"
            )
        off = np.asarray(self.tip_offsets_local, dtype=np.float64)
        if off.shape != (N_HAND_KEYPOINTS, 3):
            raise ValueError(f"tip_offsets_local must be (21, 3), got {off.shape}")
        object.__setattr__(self, "tip_offsets_local", off)


@dataclass(frozen=True)
class DexterousHandSpec:
    """Complete kinematic and semantic descriptor for one robot hand."""

    name: str
    side: Side
    urdf_path: Path
    palm_link: str
    mount_parent_link: str | None
    mount_transform: NDArray[np.float64]  # (4, 4) T_mount_parent -> palm_link at zero pose
    fingers: dict[str, FingerSpec]
    keypoint_map: KeypointMap
    all_links: tuple[str, ...]
    moving_joints: tuple[str, ...]
    actuated_joints: tuple[str, ...]
    joint_couplings: dict[str, JointCoupling]
    joint_lower: NDArray[np.float64]  # (n_act,)
    joint_upper: NDArray[np.float64]  # (n_act,)
    moving_lower: NDArray[np.float64] | None = (
        None  # (n_moving,) URDF limits for every moving joint
    )
    moving_upper: NDArray[np.float64] | None = (
        None  # (n_moving,) URDF limits for every moving joint
    )
    local_mirror: NDArray[np.float64] = field(default_factory=lambda: np.diag([1.0, -1.0, 1.0]))
    left_negated_joints: tuple[str, ...] = ()
    flexion_sign: float = 1.0
    discovery_source: str = "auto"

    @property
    def n_actuated(self) -> int:
        return len(self.actuated_joints)

    @property
    def n_moving(self) -> int:
        return len(self.moving_joints)

    def expand_moving_angles(
        self, theta_act: NDArray[np.float64]
    ) -> dict[str, NDArray[np.float64]]:
        """Evaluate every moving hand joint angle ``(T,)`` from actuated angles ``(T, n_act)``."""
        arr = np.asarray(theta_act, dtype=np.float64)
        squeeze = arr.ndim == 1
        th = np.atleast_2d(arr)
        act_idx = {n: i for i, n in enumerate(self.actuated_joints)}
        out: dict[str, NDArray[np.float64]] = {}
        for jname in self.moving_joints:
            coup = self.joint_couplings.get(jname)
            if coup is not None:
                vals = coup.value(th[:, act_idx[coup.source]])
            else:
                vals = th[:, act_idx[jname]]
            out[jname] = vals[0] if squeeze else vals
        return out


# --------------------------------------------------------------------------- URDF tree helpers
def _build_link_maps(
    links: Sequence[LinkInfo], joints: Sequence[JointInfo]
) -> tuple[dict[str, list[JointInfo]], dict[str, JointInfo]]:
    children_of: dict[str, list[JointInfo]] = {lk.name: [] for lk in links}
    parent_joint_of: dict[str, JointInfo] = {}
    for j in joints:
        children_of.setdefault(j.parent_link, []).append(j)
        parent_joint_of[j.child_link] = j
    return children_of, parent_joint_of


def _collect_subtree(
    root_link: str,
    children_of: Mapping[str, Sequence[JointInfo]],
) -> tuple[list[str], list[JointInfo]]:
    seen_links: list[str] = []
    seen_joints: list[JointInfo] = []
    stack = [root_link]
    visited = {root_link}
    while stack:
        cur = stack.pop(0)
        seen_links.append(cur)
        for j in children_of.get(cur, ()):
            seen_joints.append(j)
            if j.child_link not in visited:
                visited.add(j.child_link)
                stack.append(j.child_link)
    return seen_links, seen_joints


def _subtree_has_moving_joint(
    start_link: str,
    children_of: Mapping[str, Sequence[JointInfo]],
    entry_joint: JointInfo | None = None,
) -> bool:
    if entry_joint is not None and entry_joint.is_actuated:
        return True
    _, sub_joints = _collect_subtree(start_link, children_of)
    return any(j.is_actuated for j in sub_joints)


def _find_palm_link(
    wrist_link: str,
    children_of: Mapping[str, Sequence[JointInfo]],
) -> str:
    """Walk down fixed/single-child mount links until the finger fork (>=3 moving branches)."""
    cur = wrist_link
    visited = {cur}
    for _ in range(8):
        moving_branches = [
            j
            for j in children_of.get(cur, ())
            if _subtree_has_moving_joint(j.child_link, children_of, j)
        ]
        if len(moving_branches) >= _MIN_FINGER_BRANCHES:
            return cur
        if len(moving_branches) == 1:
            nxt = moving_branches[0].child_link
            if nxt in visited:
                break
            visited.add(nxt)
            cur = nxt
            continue
        break
    return cur


def _extract_chain_links_and_joints(
    start_joint: JointInfo,
    children_of: Mapping[str, Sequence[JointInfo]],
) -> tuple[list[str], list[JointInfo]]:
    """Follow one finger branch down its longest kinematic chain."""
    links: list[str] = [start_joint.child_link]
    joints: list[JointInfo] = [start_joint]
    cur = start_joint.child_link
    visited = {cur}
    while True:
        kids = [j for j in children_of.get(cur, ()) if j.child_link not in visited]
        if not kids:
            break
        # Prefer the child branch with the longest remaining link chain.
        best_j = max(kids, key=lambda j: len(_collect_subtree(j.child_link, children_of)[0]))
        joints.append(best_j)
        links.append(best_j.child_link)
        visited.add(best_j.child_link)
        cur = best_j.child_link
    return links, joints


def _link_mesh_vertices_local(robot_model: Any, link_name: str) -> NDArray[np.float64]:
    """Return local-frame mesh vertices (m) for ``link_name`` from collision or visual geoms."""
    import trimesh

    urdf = getattr(robot_model, "urdf", None)
    if urdf is None:
        return np.zeros((0, 3), dtype=np.float64)
    link_map = getattr(urdf, "link_map", {})
    link_obj = link_map.get(link_name)
    if link_obj is None:
        return np.zeros((0, 3), dtype=np.float64)

    geoms = list(getattr(link_obj, "collisions", None) or ())
    if not geoms:
        geoms = list(getattr(link_obj, "visuals", None) or ())

    pts_list: list[NDArray[np.float64]] = []
    for g in geoms:
        geom = getattr(g, "geometry", None)
        if geom is None:
            continue
        mesh = None
        if getattr(geom, "box", None) is not None and geom.box.size is not None:
            mesh = trimesh.creation.box(extents=np.asarray(geom.box.size, dtype=np.float64))
        elif getattr(geom, "cylinder", None) is not None:
            r = float(geom.cylinder.radius)
            length = float(geom.cylinder.length)
            if r > 0 and length > 0:
                mesh = trimesh.creation.cylinder(radius=r, height=length, sections=16)
        elif getattr(geom, "sphere", None) is not None:
            r = float(geom.sphere.radius)
            if r > 0:
                mesh = trimesh.creation.icosphere(subdivisions=2, radius=r)
        elif getattr(geom, "mesh", None) is not None and geom.mesh.filename:
            try:
                fname = urdf._filename_handler(geom.mesh.filename)
                loaded = trimesh.load(fname, force="mesh")
                if isinstance(loaded, trimesh.Scene):
                    loaded = loaded.dump(concatenate=True)
                if isinstance(loaded, trimesh.Trimesh) and len(loaded.vertices) > 0:
                    mesh = loaded.copy()
                    scale = getattr(geom.mesh, "scale", None)
                    if scale is not None:
                        s_arr = np.asarray(scale, dtype=np.float64).reshape(-1)
                        if s_arr.size == 1:
                            mesh.apply_scale(float(s_arr[0]))
                        elif s_arr.size == 3:
                            mesh.vertices = mesh.vertices * s_arr[None, :]
            except Exception:
                mesh = None
        if mesh is None or len(mesh.vertices) == 0:
            continue
        verts = np.asarray(mesh.vertices, dtype=np.float64)
        origin = getattr(g, "origin", None)
        if origin is not None:
            T = np.asarray(origin, dtype=np.float64)
            if T.shape == (4, 4):
                verts = verts @ T[:3, :3].T + T[:3, 3]
        pts_list.append(verts)

    if not pts_list:
        return np.zeros((0, 3), dtype=np.float64)
    return np.vstack(pts_list)


def _distal_tip_offset_local(
    robot_model: Any,
    distal_link: str,
    prev_pos_in_distal: NDArray[np.float64],
) -> tuple[float, float, float]:
    """Estimate distal fingertip point in ``distal_link``'s local frame."""
    verts = _link_mesh_vertices_local(robot_model, distal_link)
    d = -np.asarray(prev_pos_in_distal, dtype=np.float64)
    norm_d = float(np.linalg.norm(d))
    if norm_d < 1e-6:
        d = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    else:
        d = d / norm_d
    if len(verts) >= 4:
        proj = verts @ d
        max_p = float(proj.max())
        tip_cluster = verts[proj >= max_p - 0.002]
        tip = tip_cluster.mean(axis=0)
        return (float(tip[0]), float(tip[1]), float(tip[2]))
    return (float(0.02 * d[0]), float(0.02 * d[1]), float(0.02 * d[2]))


def _classify_finger_branches(
    branches: list[tuple[list[str], list[JointInfo]]],
    zero_tfs: Mapping[str, NDArray[np.float64]],
    palm_link: str,
) -> dict[str, tuple[list[str], list[JointInfo]]]:
    """Assign finger branches to canonical ``thumb, index, middle, ring, pinky`` slots."""
    assigned: dict[str, tuple[list[str], list[JointInfo]]] = {}
    used: set[int] = set()

    # Pass 1: explicit name token match.
    for fi_name in FINGER_NAMES:
        tokens = _FINGER_TOKENS[fi_name]
        for bi, (blinks, bjoints) in enumerate(branches):
            if bi in used:
                continue
            blob = " ".join(blinks + [j.name for j in bjoints]).lower()
            if any(tok in blob for tok in tokens):
                assigned[fi_name] = (blinks, bjoints)
                used.add(bi)
                break

    # Pass 2: geometric lateral order in palm frame for any unnamed branches.
    remaining = [bi for bi in range(len(branches)) if bi not in used]
    unassigned_names = [fn for fn in FINGER_NAMES if fn not in assigned]
    if remaining and unassigned_names:
        T_palm = zero_tfs.get(palm_link, np.eye(4))
        R_inv = T_palm[:3, :3].T
        p_palm = T_palm[:3, 3]
        knuckles = []
        for bi in remaining:
            first_link = branches[bi][0][0]
            p_w = zero_tfs.get(first_link, T_palm)[:3, 3]
            knuckles.append(R_inv @ (p_w - p_palm))
        kn = np.asarray(knuckles, dtype=np.float64)
        # Sort along principal lateral spread axis.
        if len(kn) >= 2:
            centered = kn - kn.mean(axis=0)
            axis = np.linalg.svd(centered, full_matrices=False)[2][0]
            order = np.argsort(centered @ axis, kind="stable")
        else:
            order = np.arange(len(kn))
        for fn, oi in zip(unassigned_names, order, strict=False):
            bi = remaining[int(oi)]
            assigned[fn] = branches[bi]
            used.add(bi)

    # If a robot has 3 or 4 fingers, duplicate the nearest assigned branch for missing slots
    # so downstream 21-KP tensors keep static shape without breaking.
    if len(assigned) >= _MIN_FINGER_BRANCHES and len(assigned) < 5:
        ordered_present = [fn for fn in FINGER_NAMES if fn in assigned]
        for idx_f, fn in enumerate(FINGER_NAMES):
            if fn not in assigned:
                nearest = min(ordered_present, key=lambda p: abs(FINGER_NAMES.index(p) - idx_f))
                assigned[fn] = assigned[nearest]
    return assigned


def _joint_position_limits(jinfo: JointInfo) -> tuple[float, float]:
    """Return URDF position limits ``(lo, hi)``; ``continuous`` joints are always unbounded."""
    if str(jinfo.joint_type).strip().lower() == "continuous":
        return -np.inf, np.inf
    f_lo = -np.inf if jinfo.limit_lower is None else float(jinfo.limit_lower)
    f_hi = np.inf if jinfo.limit_upper is None else float(jinfo.limit_upper)
    return f_lo, f_hi


def _intersect_coupled_driver_bounds(
    actuated_joints: tuple[str, ...],
    couplings: Mapping[str, JointCoupling],
    joint_by_name: Mapping[str, JointInfo],
    lo: NDArray[np.float64],
    hi: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Restrict driver ``[lo, hi]`` so every coupled follower stays within URDF stops."""
    if not couplings:
        return lo, hi
    lo_out = lo.copy()
    hi_out = hi.copy()
    act_idx = {name: i for i, name in enumerate(actuated_joints)}
    # Group followers per driver so we intersect all constraints jointly on one domain.
    followers_by_driver: dict[int, list[tuple[JointCoupling, float, float]]] = {}
    for fol_name, coup in couplings.items():
        di = act_idx.get(coup.source)
        jinfo = joint_by_name.get(fol_name)
        if di is None or jinfo is None:
            continue
        f_lo, f_hi = _joint_position_limits(jinfo)
        if not np.isfinite(f_lo) and not np.isfinite(f_hi):
            continue
        followers_by_driver.setdefault(di, []).append((coup, f_lo, f_hi))

    for di, constraints in followers_by_driver.items():
        d_lo = float(lo_out[di])
        d_hi = float(hi_out[di])
        # Collect all boundary crossing points inside [d_lo, d_hi] across every follower polynomial.
        cuts: list[float] = [d_lo, d_hi]
        for coup, f_lo, f_hi in constraints:
            # polycoef is ascending [c0, c1, ...]; np.roots expects descending order.
            poly_desc = np.asarray(coup.polycoef[::-1], dtype=np.float64)
            # Trim leading zeros.
            nz = np.flatnonzero(np.abs(poly_desc) > 1e-15)
            if nz.size == 0:
                continue
            poly_desc = poly_desc[nz[0] :]
            if poly_desc.size <= 1:
                continue
            for bound in (f_lo, f_hi):
                if not np.isfinite(bound):
                    continue
                shifted = poly_desc.copy()
                shifted[-1] -= bound
                if shifted.size == 2:
                    r = -shifted[1] / shifted[0]
                    if np.isfinite(r) and d_lo < r < d_hi:
                        cuts.append(float(r))
                else:
                    for root in np.roots(shifted):
                        if abs(root.imag) < 1e-7:
                            rv = float(root.real)
                            if d_lo < rv < d_hi:
                                cuts.append(rv)

        pts = sorted(set(cuts))

        def _is_feasible_point(
            val_d: float,
            active_constraints: list[tuple[JointCoupling, float, float]] = constraints,
        ) -> bool:
            for coup, f_lo, f_hi in active_constraints:
                val = float(coup.value(val_d))
                if val < f_lo - 1e-9 or val > f_hi + 1e-9:
                    return False
            return True

        feasible_segs: list[tuple[float, float]] = []
        for a, b in zip(pts[:-1], pts[1:], strict=False):
            if b - a <= 1e-12:
                continue
            mid = 0.5 * (a + b)
            if _is_feasible_point(mid):
                if feasible_segs and abs(a - feasible_segs[-1][1]) <= 1e-9:
                    feasible_segs[-1] = (feasible_segs[-1][0], b)
                else:
                    feasible_segs.append((a, b))

        if not feasible_segs:
            # Test exact boundary/intersection points for degenerate single-point intersections.
            for p in pts:
                if _is_feasible_point(p):
                    if feasible_segs and abs(p - feasible_segs[-1][1]) <= 1e-9:
                        feasible_segs[-1] = (feasible_segs[-1][0], p)
                    else:
                        feasible_segs.append((p, p))

        if feasible_segs:
            # Prefer a feasible segment containing 0 (rest pose) if available, else the widest.
            zero_segs = [seg for seg in feasible_segs if seg[0] - 1e-9 <= 0.0 <= seg[1] + 1e-9]
            best = max(zero_segs or feasible_segs, key=lambda s: s[1] - s[0])
            lo_out[di] = best[0]
            hi_out[di] = best[1]
        else:
            # Fallback: shrink to minimum-violation point in [d_lo, d_hi] (including cuts).
            grid = np.unique(
                np.concatenate([np.linspace(d_lo, d_hi, 65), np.asarray(pts, dtype=np.float64)])
            )
            viol = np.zeros_like(grid)
            for coup, f_lo, f_hi in constraints:
                vals = np.asarray(coup.value(grid), dtype=np.float64)
                if np.isfinite(f_lo):
                    viol += np.maximum(f_lo - vals, 0.0)
                if np.isfinite(f_hi):
                    viol += np.maximum(vals - f_hi, 0.0)
            q_best = float(grid[int(np.argmin(viol))])
            lo_out[di] = q_best
            hi_out[di] = q_best
    return lo_out, hi_out


def _build_hand_spec_from_palm(
    robot_model: Any,
    *,
    name: str,
    side: Side,
    palm_link: str,
    mount_parent_link: str | None,
    children_of: Mapping[str, Sequence[JointInfo]],
    zero_tfs: Mapping[str, NDArray[np.float64]],
    explicit_cfg: Mapping[str, Any] | None = None,
) -> DexterousHandSpec | None:
    sub_links, sub_joints = _collect_subtree(palm_link, children_of)
    moving_joints = tuple(j.name for j in sub_joints if j.is_actuated)
    if not moving_joints:
        return None

    # Parse optional polynomial joint couplings from explicit config.
    coup_overrides: dict[str, JointCoupling] = {}
    if explicit_cfg and isinstance(explicit_cfg.get("joint_coupling"), Mapping):
        for fol, spec in explicit_cfg["joint_coupling"].items():
            if isinstance(spec, Mapping) and "source" in spec and "polycoef" in spec:
                coup_overrides[str(fol)] = JointCoupling(
                    source=str(spec["source"]),
                    polycoef=tuple(float(c) for c in spec["polycoef"]),
                )
    couplings = resolve_joint_couplings(sub_joints, overrides=coup_overrides)
    actuated_joints = tuple(j for j in moving_joints if j not in couplings)
    if not actuated_joints:
        return None

    joint_by_name = {j.name: j for j in sub_joints}
    act_lims = [_joint_position_limits(joint_by_name[n]) for n in actuated_joints]
    lo = np.array(
        [-np.pi if not np.isfinite(a_lo) else a_lo for a_lo, _ in act_lims],
        dtype=np.float64,
    )
    hi = np.array(
        [np.pi if not np.isfinite(a_hi) else a_hi for _, a_hi in act_lims],
        dtype=np.float64,
    )
    hi = np.maximum(hi, lo)
    mov_lims = [_joint_position_limits(joint_by_name[n]) for n in moving_joints]
    moving_lo = np.array([m_lo for m_lo, _ in mov_lims], dtype=np.float64)
    moving_hi = np.array([m_hi for _, m_hi in mov_lims], dtype=np.float64)
    finite_pair = np.isfinite(moving_lo) & np.isfinite(moving_hi)
    moving_hi = np.where(finite_pair, np.maximum(moving_hi, moving_lo), moving_hi)
    lo, hi = _intersect_coupled_driver_bounds(actuated_joints, couplings, joint_by_name, lo, hi)

    # Finger chains: explicit or topology-discovered.
    fingers: dict[str, FingerSpec] = {}
    kp_links: list[str] = [palm_link]
    kp_offsets = np.zeros((N_HAND_KEYPOINTS, 3), dtype=np.float64)
    excluded_links: list[str] = []

    if explicit_cfg and isinstance(explicit_cfg.get("fingers"), Mapping):
        raw_f = explicit_cfg["fingers"]
        for fi, fname in enumerate(FINGER_NAMES):
            if fname not in raw_f:
                return None
            fc = raw_f[fname]
            seg_links = {str(k): str(v) for k, v in fc["segment_links"].items()}
            tip_link = str(fc.get("tip_frame") or fc.get("tip_link") or seg_links["distal"])
            tip_off = tuple(float(x) for x in fc.get("tip_offset_local", (0.0, 0.0, 0.0)))
            f_joints = tuple(str(x) for x in fc.get("joints", ()))
            f_act = tuple(
                dict.fromkeys(
                    couplings[j].source if j in couplings else j
                    for j in f_joints
                    if j in joint_by_name
                )
            )
            fingers[fname] = FingerSpec(
                name=fname,
                segment_links=seg_links,
                tip_link=tip_link,
                tip_offset_local=tip_off,  # type: ignore[arg-type]
                joints=f_joints,
                actuated_joints=f_act,
            )
            prox = seg_links["proximal"]
            mid = seg_links.get("middle", seg_links["distal"])
            dist = seg_links["distal"]
            base_k = 1 + 4 * fi
            kp_links.extend([prox, mid, dist, tip_link])
            kp_offsets[base_k + 3] = np.asarray(tip_off, dtype=np.float64)
        palm_pair = tuple(
            str(x)
            for x in (
                explicit_cfg.get("palm_links")
                or (
                    fingers["index"].segment_links["proximal"],
                    fingers["middle"].segment_links["proximal"],
                )
            )
        )
        excluded_links = [str(x) for x in explicit_cfg.get("collision_excluded", ())]
        if (
            isinstance(explicit_cfg.get("keypoint_links"), Sequence)
            and len(explicit_cfg["keypoint_links"]) == N_HAND_KEYPOINTS
        ):
            kp_links = [str(x) for x in explicit_cfg["keypoint_links"]]
        discovery_src = "explicit_config"
    else:
        moving_branches = [
            _extract_chain_links_and_joints(j, children_of)
            for j in children_of.get(palm_link, ())
            if _subtree_has_moving_joint(j.child_link, children_of, j)
        ]
        if len(moving_branches) < _MIN_FINGER_BRANCHES:
            return None
        classified = _classify_finger_branches(moving_branches, zero_tfs, palm_link)
        if len(classified) < 5:
            return None

        for fi, fname in enumerate(FINGER_NAMES):
            blinks, bjoints = classified[fname]
            # Separate explicit tip link (fixed child at end with no geometry or "tip" name).
            explicit_tip: str | None = None
            body_links = list(blinks)
            if len(body_links) >= 2:
                last_lk = body_links[-1]
                last_j = bjoints[-1]
                has_geom = len(_link_mesh_vertices_local(robot_model, last_lk)) >= 4
                if (not last_j.is_actuated) and ("tip" in last_lk.lower() or not has_geom):
                    explicit_tip = last_lk
                    body_links = body_links[:-1]

            # Filter out zero-geometry intermediate abduction/yaw yokes for segment mapping,
            # recording them as collision_excluded.
            geom_links = [
                lk for lk in body_links if len(_link_mesh_vertices_local(robot_model, lk)) >= 4
            ]
            if not geom_links:
                geom_links = list(body_links)
            for lk in body_links:
                if lk not in geom_links:
                    excluded_links.append(lk)

            if len(geom_links) >= 3:
                seg_links = {
                    "proximal": geom_links[0],
                    "middle": geom_links[1],
                    "distal": geom_links[-1],
                }
                kp_seg = [geom_links[0], geom_links[1], geom_links[-1]]
            elif len(geom_links) == 2:
                seg_links = {"proximal": geom_links[0], "distal": geom_links[1]}
                kp_seg = [geom_links[0], geom_links[1], geom_links[1]]
            else:
                seg_links = {"proximal": geom_links[0], "distal": geom_links[0]}
                kp_seg = [geom_links[0], geom_links[0], geom_links[0]]

            dist_link = seg_links["distal"]
            if explicit_tip is not None:
                tip_link = explicit_tip
                tip_off = (0.0, 0.0, 0.0)
            else:
                tip_link = dist_link
                T_dist = zero_tfs.get(dist_link, np.eye(4))
                prev_lk = seg_links.get("middle", seg_links["proximal"])
                if prev_lk == dist_link:
                    prev_lk = palm_link
                T_prev = zero_tfs.get(prev_lk, np.eye(4))
                prev_in_dist = T_dist[:3, :3].T @ (T_prev[:3, 3] - T_dist[:3, 3])
                tip_off = _distal_tip_offset_local(robot_model, dist_link, prev_in_dist)

            f_moving = tuple(j.name for j in bjoints if j.is_actuated)
            f_act = tuple(
                dict.fromkeys(couplings[j].source if j in couplings else j for j in f_moving)
            )
            fingers[fname] = FingerSpec(
                name=fname,
                segment_links=seg_links,
                tip_link=tip_link,
                tip_offset_local=tip_off,
                joints=f_moving,
                actuated_joints=f_act,
            )
            base_k = 1 + 4 * fi
            kp_links.extend([kp_seg[0], kp_seg[1], kp_seg[2], tip_link])
            kp_offsets[base_k + 3] = np.asarray(tip_off, dtype=np.float64)

        palm_pair = (
            fingers["index"].segment_links["proximal"],
            fingers["middle"].segment_links["proximal"],
        )
        discovery_src = "auto_topology"

    # Mount transform T_mount_parent -> palm_link at zero pose.
    T_palm = zero_tfs.get(palm_link, np.eye(4))
    if mount_parent_link is not None and mount_parent_link in zero_tfs:
        T_parent = zero_tfs[mount_parent_link]
        T_mount = np.linalg.inv(T_parent) @ T_palm
    else:
        T_mount = np.eye(4, dtype=np.float64)

    local_mirror = np.diag([1.0, -1.0, 1.0])
    left_neg: tuple[str, ...] = ()
    flex_sign = 1.0
    if explicit_cfg:
        if "local_mirror" in explicit_cfg:
            lm = np.asarray(explicit_cfg["local_mirror"], dtype=np.float64)
            local_mirror = np.diag(lm) if lm.shape == (3,) else lm.reshape(3, 3)
        if "left_negated_joints" in explicit_cfg:
            left_neg = tuple(str(x) for x in explicit_cfg["left_negated_joints"])
        if "flexion_sign" in explicit_cfg:
            flex_sign = float(explicit_cfg["flexion_sign"])

    return DexterousHandSpec(
        name=name,
        side=side,
        urdf_path=Path(robot_model.preset.urdf_path),
        palm_link=palm_link,
        mount_parent_link=mount_parent_link,
        mount_transform=T_mount,
        fingers=fingers,
        keypoint_map=KeypointMap(
            links=tuple(kp_links),
            tip_offsets_local=kp_offsets,
            palm_links=(palm_pair[0], palm_pair[1]),
            collision_excluded=tuple(dict.fromkeys(excluded_links)),
        ),
        all_links=tuple(sub_links),
        moving_joints=moving_joints,
        actuated_joints=actuated_joints,
        joint_couplings=couplings,
        joint_lower=lo,
        joint_upper=hi,
        moving_lower=moving_lo,
        moving_upper=moving_hi,
        local_mirror=local_mirror,
        left_negated_joints=left_neg,
        flexion_sign=flex_sign,
        discovery_source=discovery_src,
    )


def discover_robot_hands(
    robot_model: Any,
    *,
    hands_config: Mapping[str, Any] | None = None,
) -> dict[Side, DexterousHandSpec]:
    """Discover dexterous hand subtrees on ``robot_model`` (explicit config or auto heuristic).

    Never raises on hand-free or malformed hand URDFs — returns ``{}`` and logs a warning
    so whole-body retargeting is never blocked.
    """
    preset = getattr(robot_model, "preset", None)
    urdf_path = getattr(preset, "urdf_path", None)
    if preset is None or urdf_path is None or not Path(urdf_path).is_file():
        return {}

    try:
        urdf_root = ET.parse(urdf_path).getroot()
        zero_tfs = zero_pose_link_transforms(urdf_root)
    except Exception as exc:
        _log.warning("discover_robot_hands(%s): failed to parse URDF: %s", preset.name, exc)
        return {}

    links = tuple(getattr(robot_model, "links", ()))
    joints = tuple(getattr(robot_model, "joints", ()))
    if not links or not joints:
        return {}
    children_of, parent_joint_of = _build_link_maps(links, joints)
    link_names = {lk.name for lk in links}

    cfg_map = hands_config
    if cfg_map is None:
        raw_meta_hands = (getattr(preset, "meta", None) or {}).get("hands")
        if isinstance(raw_meta_hands, Mapping):
            cfg_map = raw_meta_hands

    out: dict[Side, DexterousHandSpec] = {}
    if isinstance(cfg_map, Mapping):
        # Explicit robot.yaml:hands configuration (keyed by "right" / "left" or single-hand).
        if "palm_link" in cfg_map:
            side_val: Side = (
                "left" if str(cfg_map.get("side", "right")).lower() == "left" else "right"
            )
            side_entries: list[tuple[Side, Mapping[str, Any]]] = [(side_val, cfg_map)]
        else:
            side_entries = [
                (s, cfg_map[s]) for s in ("right", "left") if isinstance(cfg_map.get(s), Mapping)
            ]
        for side, scfg in side_entries:
            palm = str(scfg.get("palm_link") or "")
            if palm not in link_names:
                _log.warning("robot %s hands.%s: palm_link %r not in URDF", preset.name, side, palm)
                continue
            mount_parent = scfg.get("mount_parent_link")
            if mount_parent is None and palm in parent_joint_of:
                mount_parent = parent_joint_of[palm].parent_link
            try:
                spec = _build_hand_spec_from_palm(
                    robot_model,
                    name=f"{preset.name}_{side}",
                    side=side,
                    palm_link=palm,
                    mount_parent_link=None if mount_parent is None else str(mount_parent),
                    children_of=children_of,
                    zero_tfs=zero_tfs,
                    explicit_cfg=scfg,
                )
            except Exception as exc:
                _log.warning("robot %s hands.%s config error: %s", preset.name, side, exc)
                continue
            if spec is not None:
                out[side] = spec
        return out

    # Automatic discovery:
    # Case 1: Humanoid URDF with left_wrist / right_wrist in ik_map or link names.
    ik_map = getattr(preset, "ik_map", None) or {}
    wrist_candidates: dict[Side, str | None] = {"right": None, "left": None}
    for side in ("right", "left"):
        for k in (f"{side}_wrist", f"{side}_hand", f"{side}Hand", f"{side}Wrist"):
            lk = ik_map.get(k)
            if lk and lk in link_names:
                wrist_candidates[side] = str(lk)
                break
        if wrist_candidates[side] is None:
            pat = re.compile(rf"(^|_){side}.*(wrist|hand|palm)", re.IGNORECASE)
            # Pick the deepest link matching wrist/palm that has >= 3 finger branches.
            for lk in links:
                if pat.search(lk.name):
                    palm = _find_palm_link(lk.name, children_of)
                    branches = [
                        j
                        for j in children_of.get(palm, ())
                        if _subtree_has_moving_joint(j.child_link, children_of, j)
                    ]
                    if len(branches) >= _MIN_FINGER_BRANCHES:
                        wrist_candidates[side] = lk.name
                        break

    for side in ("right", "left"):
        wrist = wrist_candidates[side]
        if wrist is None:
            continue
        palm = _find_palm_link(wrist, children_of)
        try:
            spec = _build_hand_spec_from_palm(
                robot_model,
                name=f"{preset.name}_{side}",
                side=side,
                palm_link=palm,
                mount_parent_link=wrist,
                children_of=children_of,
                zero_tfs=zero_tfs,
            )
        except Exception as exc:
            _log.warning("robot %s auto-discovery(%s) failed: %s", preset.name, side, exc)
            continue
        if spec is not None:
            out[side] = spec

    if out:
        return out

    # Case 2: Standalone single-hand URDF (root link forks directly into >=3 finger chains).
    # Never classify a full-body / humanoid / legged URDF as a standalone hand!
    _body_tokens = (
        "pelvis",
        "torso",
        "chest",
        "waist",
        "thigh",
        "shin",
        "calf",
        "knee",
        "ankle",
        "foot",
        "hip",
        "shoulder",
        "elbow",
    )
    is_whole_body = (
        any(wrist_candidates.values())
        or any(any(tok in str(k).lower() for tok in _body_tokens) for k in ik_map)
        or any(any(tok in lk.name.lower() for tok in _body_tokens) for lk in links)
    )
    if not is_whole_body:
        root_link = getattr(robot_model, "base_link", None) or links[0].name
        palm = _find_palm_link(root_link, children_of)
        branches = [
            j
            for j in children_of.get(palm, ())
            if _subtree_has_moving_joint(j.child_link, children_of, j)
        ]
        if len(branches) >= _MIN_FINGER_BRANCHES:
            blob = " ".join(lk.name for lk in links).lower()
            side_guess: Side = (
                "left" if ("left_" in blob or "lh_" in blob) and "right_" not in blob else "right"
            )
            try:
                spec = _build_hand_spec_from_palm(
                    robot_model,
                    name=f"{preset.name}_{side_guess}",
                    side=side_guess,
                    palm_link=palm,
                    mount_parent_link=None,
                    children_of=children_of,
                    zero_tfs=zero_tfs,
                )
            except Exception as exc:
                _log.warning("robot %s standalone hand discovery failed: %s", preset.name, exc)
                spec = None
            if spec is not None:
                out[side_guess] = spec
    return out


def hand_descendant_links(
    robot_model: Any,
    *,
    hands_config: Mapping[str, Any] | None = None,
    sides: Sequence[Side] | set[Side] | frozenset[Side] | None = None,
) -> set[str]:
    """Return finger descendant links (excluding the wrist/palm mount links) for detected hands.

    When ``sides`` is given, restrict exclusions to those sides only so skipped hands retain
    their full body-collision geometry.
    """
    hands = discover_robot_hands(robot_model, hands_config=hands_config)
    side_filter = None if sides is None else set(sides)
    excl: set[str] = set()
    for side, spec in hands.items():
        if side_filter is not None and side not in side_filter:
            continue
        for lk in spec.all_links:
            if lk not in (spec.mount_parent_link, spec.palm_link):
                excl.add(lk)
    return excl


# ------------------------------------------------------------------ derived hand geometry + cache
@dataclass
class HandGeometry:
    """Derived link-local pads, capsules, surface samples, and convex hulls for one hand."""

    pad_links: tuple[str, ...]
    pad_points: NDArray[np.float64]  # (F, S, 3)
    pad_normals: NDArray[np.float64]  # (F, S, 3)
    pad_valid: NDArray[np.bool_]  # (F, S)
    palmar_dir: NDArray[np.float64]  # (F, 3)
    long_axis: NDArray[np.float64]  # (F, 3)
    centerline: NDArray[np.float64]  # (F, K, 3)
    apex: NDArray[np.float64]  # (5, 3) distal tip palmar apex per finger
    belly: NDArray[np.float64]  # (5, 3) distal tip belly normal per finger
    capsule_links: tuple[str, ...]
    capsule_p0: NDArray[np.float64]  # (C, 3)
    capsule_p1: NDArray[np.float64]  # (C, 3)
    capsule_radius: NDArray[np.float64]  # (C,)
    capsule_finger: NDArray[np.int64]  # (C,)
    surface_points: NDArray[np.float64]  # (Ns, 3)
    surface_normals: NDArray[np.float64]  # (Ns, 3)
    surface_link_idx: NDArray[np.int64]  # (Ns,) index into spec.all_links
    palm_hull_eq: NDArray[np.float64]  # (Hp, 4) n.x + b <= 0
    link_hull_idx: NDArray[np.int64]  # (G,) index into spec.all_links
    link_hull_pts: NDArray[np.float64]  # (G, Sh, 3)
    link_hull_mask: NDArray[np.bool_]  # (G, Sh)
    link_hull_eq: NDArray[np.float64]  # (G, Hh, 4)
    link_hull_center: NDArray[np.float64]  # (G, 3)
    link_hull_radius: NDArray[np.float64]  # (G,)
    content_hash: str = ""


def _farthest_subset(points: NDArray[np.float64], k: int) -> NDArray[np.int64]:
    n = len(points)
    if n <= k:
        return np.arange(n, dtype=np.int64)
    sel = [int(np.argmin(np.sum((points - points.mean(axis=0)) ** 2, axis=1)))]
    d2 = np.sum((points - points[sel[0]]) ** 2, axis=1)
    for _ in range(k - 1):
        nxt = int(np.argmax(d2))
        sel.append(nxt)
        d2 = np.minimum(d2, np.sum((points - points[nxt]) ** 2, axis=1))
    return np.asarray(sel, dtype=np.int64)


def _fit_link_capsule(
    pts: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], float]:
    """Fit one tight capsule (p0, p1, radius) to a phalanx link's point cloud."""
    if len(pts) < 4:
        c = pts.mean(axis=0) if len(pts) else np.zeros(3, dtype=np.float64)
        return c.copy(), c.copy(), 0.006
    c = pts.mean(axis=0)
    centered = pts - c
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    axis = vt[0]
    proj = centered @ axis
    lat = np.linalg.norm(centered - proj[:, None] * axis[None, :], axis=1)
    rad = float(np.clip(np.percentile(lat, 95.0), 0.004, 0.06))
    lo = float(proj.min()) + min(rad, 0.4 * float(proj.max() - proj.min()))
    hi = float(proj.max()) - min(rad, 0.4 * float(proj.max() - proj.min()))
    if hi < lo:
        mid = 0.5 * (lo + hi)
        lo = hi = mid
    return c + lo * axis, c + hi * axis, rad


def _hull_equations_and_samples(
    pts: NDArray[np.float64],
    *,
    max_planes: int = 24,
    n_samples: int = 96,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return outer convex-hull half-space equations ``(<=max_planes, 4)`` and samples."""
    uniq = np.unique(np.asarray(pts, dtype=np.float64).reshape(-1, 3), axis=0)
    if len(uniq) < 4:
        c = uniq.mean(axis=0) if len(uniq) else np.zeros(3)
        r = 0.008
        normals = np.array(
            [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
            dtype=np.float64,
        )
        eq = np.column_stack([normals, -(normals @ c + r)])
        box_pts = c[None, :] + r * normals
        return eq, box_pts
    try:
        hull = ConvexHull(uniq, qhull_options="QJ")
    except Exception:
        lo, hi = uniq.min(axis=0), uniq.max(axis=0)
        mid = 0.5 * (lo + hi)
        half = np.maximum(0.5 * (hi - lo), 0.004)
        normals = np.array(
            [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
            dtype=np.float64,
        )
        b = -(normals @ mid + np.abs(normals) @ half)
        eq = np.column_stack([normals, b])
        return eq, uniq[_farthest_subset(uniq, n_samples)]

    eq = np.asarray(hull.equations, dtype=np.float64)
    # Deduplicate nearly parallel normals, keeping outermost offset.
    nrm = eq[:, :3]
    norms = np.linalg.norm(nrm, axis=1, keepdims=True)
    ok = norms[:, 0] > 1e-12
    eq = eq[ok] / norms[ok]
    hv = uniq[hull.vertices]
    if len(eq) > max_planes:
        sel = [0]
        d = np.full(len(eq), np.inf)
        for _ in range(max_planes - 1):
            d = np.minimum(d, np.linalg.norm(eq[:, :3] - eq[sel[-1], :3], axis=1))
            sel.append(int(np.argmax(d)))
        n_sub = eq[np.asarray(sel), :3]
        # Outer-approximate offset so every hull vertex satisfies n.x + b <= 0.
        b_sub = -(hv @ n_sub.T).max(axis=0)
        eq = np.column_stack([n_sub, b_sub])

    # Build evenly distributed surface samples on the hull faces + vertices.
    import trimesh

    ch = trimesh.Trimesh(vertices=uniq, faces=hull.simplices, process=False)
    rng = np.random.default_rng(0)
    surf_pts, _ = trimesh.sample.sample_surface(
        ch, max(256, 4 * n_samples), seed=int(rng.integers(0, 1 << 30))
    )
    pool = np.vstack([hv, np.asarray(surf_pts, dtype=np.float64)])
    samples = pool[_farthest_subset(pool, n_samples)]
    return eq, samples


def _link_surface_and_normals(
    robot_model: Any,
    link_name: str,
    *,
    n_samples: int = 128,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Sample surface points and outward unit normals in ``link_name``'s local frame."""
    verts = _link_mesh_vertices_local(robot_model, link_name)
    if len(verts) < 4:
        # Synthetic small sphere around link origin if geometry is missing.
        phi = np.linspace(0.0, np.pi, 6)
        th = np.linspace(0.0, 2.0 * np.pi, 10, endpoint=False)
        pp, tt = np.meshgrid(phi, th, indexing="ij")
        nrm = np.column_stack(
            [
                (np.sin(pp) * np.cos(tt)).ravel(),
                (np.sin(pp) * np.sin(tt)).ravel(),
                np.cos(pp).ravel(),
            ]
        )
        return 0.008 * nrm, nrm

    import trimesh

    try:
        uniq_verts = np.unique(verts, axis=0)
        hull = ConvexHull(uniq_verts, qhull_options="QJ")
        ch = trimesh.Trimesh(vertices=uniq_verts, faces=hull.simplices, process=False)
        pts, fids = trimesh.sample.sample_surface(ch, max(256, 3 * n_samples), seed=0)
        pts = np.asarray(pts, dtype=np.float64)
        # SciPy ConvexHull.equations[:, :3] are guaranteed outward unit normals,
        # whereas hull.simplices triangle winding is not guaranteed consistent.
        nrms = np.asarray(hull.equations[fids, :3], dtype=np.float64)
        keep = _farthest_subset(pts, n_samples)
        pts, nrms = pts[keep], nrms[keep]
        ln = np.linalg.norm(nrms, axis=1, keepdims=True)
        nrms = np.where(ln > 1e-9, nrms / np.maximum(ln, 1e-9), np.array([0.0, 0.0, 1.0]))
        return pts, nrms
    except Exception:
        keep = _farthest_subset(verts, n_samples)
        pts = verts[keep]
        c = pts.mean(axis=0)
        nrms = pts - c
        ln = np.linalg.norm(nrms, axis=1, keepdims=True)
        nrms = np.where(ln > 1e-9, nrms / np.maximum(ln, 1e-9), np.array([0.0, 0.0, 1.0]))
        return pts, nrms


def _default_hand_cache_dir() -> Path:
    from hhtools.utils.paths import hhtools_cache_dir

    return hhtools_cache_dir() / "frax-hands"


def _hand_geometry_hash(
    spec: DexterousHandSpec,
    *,
    robot_model: Any | None = None,
    pad_samples: int = 128,
    centerline_nodes: int = 9,
    hull_samples: int = 96,
    hull_planes: int = 24,
) -> str:
    h = hashlib.sha256()
    h.update(f"v{_HAND_CACHE_VERSION}:{spec.name}:{spec.side}:{spec.palm_link}".encode())
    h.update(repr(spec.all_links).encode())
    h.update(repr(spec.keypoint_map.links).encode())
    h.update(repr(spec.keypoint_map.palm_links).encode())
    h.update(np.asarray(spec.keypoint_map.tip_offsets_local, dtype=np.float64).tobytes())
    h.update(repr(spec.keypoint_map.collision_excluded).encode())
    h.update(
        repr(
            tuple(
                (fn, tuple(sorted(spec.fingers[fn].segment_links.items())))
                for fn in FINGER_NAMES
                if fn in spec.fingers
            )
        ).encode()
    )
    h.update(f"args:{pad_samples}:{centerline_nodes}:{hull_samples}:{hull_planes}".encode())
    urdf_obj = getattr(robot_model, "urdf", None) if robot_model is not None else None
    fn_handler = getattr(urdf_obj, "_filename_handler", None) if urdf_obj is not None else None
    mesh_files: set[str] = set()
    if urdf_obj is not None and isinstance(getattr(urdf_obj, "link_map", None), Mapping):
        link_map = urdf_obj.link_map
        for lname in sorted(spec.all_links):
            link_obj = link_map.get(lname)
            if link_obj is None:
                continue
            geoms = list(getattr(link_obj, "collisions", None) or ())
            if not geoms:
                geoms = list(getattr(link_obj, "visuals", None) or ())
            for g in geoms:
                geom = getattr(g, "geometry", None)
                if geom is None:
                    continue
                origin = getattr(g, "origin", None)
                if origin is not None:
                    h.update(np.asarray(origin, dtype=np.float64).tobytes())
                mesh_el = getattr(geom, "mesh", None)
                if mesh_el is not None and getattr(mesh_el, "filename", None):
                    raw_fn = str(mesh_el.filename)
                    h.update(f"mesh:{lname}:{raw_fn}".encode())
                    scale = getattr(mesh_el, "scale", None)
                    if scale is not None:
                        h.update(np.asarray(scale, dtype=np.float64).tobytes())
                    if callable(fn_handler):
                        try:
                            # Keep exact OS pathname returned by fn_handler so open() and
                            # FilePathResolver match trimesh.load(fname) bit-for-bit.
                            raw_mesh = os.path.expanduser(str(fn_handler(raw_fn)))
                            if os.path.isfile(raw_mesh):
                                mesh_files.add(raw_mesh)
                        except Exception:
                            pass
    if spec.urdf_path.is_file():
        urdf_bytes = spec.urdf_path.read_bytes()
        h.update(urdf_bytes)
        if not mesh_files:
            try:
                urdf_root = ET.fromstring(urdf_bytes)
                hand_link_set = set(spec.all_links)
                urdf_dir = spec.urdf_path.parent
                for link_el in urdf_root.findall("link"):
                    lname = (link_el.get("name") or "").strip()
                    if lname not in hand_link_set:
                        continue
                    for mesh_el in link_el.iter("mesh"):
                        fn = (mesh_el.get("filename") or "").strip()
                        if not fn:
                            continue
                        if callable(fn_handler):
                            try:
                                raw_mesh = os.path.expanduser(str(fn_handler(fn)))
                                if os.path.isfile(raw_mesh):
                                    mesh_files.add(raw_mesh)
                                    continue
                            except Exception:
                                pass
                        rel = fn.removeprefix("package://")
                        if fn.startswith("package://") and "/" in rel:
                            rel = rel.split("/", 1)[1]
                        cand = str(urdf_dir / rel)
                        if os.path.isfile(cand):
                            mesh_files.add(cand)
                        else:
                            cand2 = str(urdf_dir.parent / rel)
                            if os.path.isfile(cand2):
                                mesh_files.add(cand2)
            except Exception:
                pass
    import struct
    from urllib.parse import unquote

    def _gltf_or_glb_doc(raw: bytes, ext: str) -> dict[str, Any] | None:
        if ext == ".gltf":
            doc = json.loads(raw.decode("utf-8"))
            return doc if isinstance(doc, dict) else None
        if ext == ".glb" and len(raw) >= 20 and raw[:4] == b"glTF":
            chunk_len, chunk_type = struct.unpack_from("<II", raw, 12)
            if chunk_type == 0x4E4F534A and 20 + chunk_len <= len(raw):
                doc = json.loads(raw[20 : 20 + chunk_len].decode("utf-8"))
                return doc if isinstance(doc, dict) else None
        return None

    for raw_mf in sorted(mesh_files):
        try:
            with open(raw_mf, "rb") as mfp:
                raw_bytes = mfp.read()
            h.update(os.path.realpath(raw_mf).encode())
            h.update(raw_bytes)
            ext = os.path.splitext(raw_mf)[1].lower()
            if ext in {".gltf", ".glb"}:
                doc = _gltf_or_glb_doc(raw_bytes, ext)
                if doc is not None:
                    # Exact parent directory computed by trimesh.resolvers.FilePathResolver.
                    clean_mf = os.path.expanduser(os.path.abspath(raw_mf))
                    parent_dir = (
                        clean_mf if os.path.isdir(clean_mf) else os.path.split(clean_mf)[0]
                    )
                    for buf in doc.get("buffers", ()) or ():
                        if not isinstance(buf, Mapping):
                            continue
                        uri = str(buf.get("uri") or "").strip()
                        if not uri or "base64," in uri or uri.startswith("data:"):
                            continue
                        # Exact FilePathResolver.get(uri) lookup order WITHOUT collapsing '..'
                        # before OS symlink traversal (abspath would misresolve symlink/../file).
                        raw_u = uri.strip()
                        unq_u = unquote(raw_u)
                        buf_candidates: list[str] = []
                        for name_u in (raw_u, unq_u):
                            for rel_u in (name_u, name_u.lstrip("/"), os.path.split(name_u)[-1]):
                                if rel_u:
                                    buf_candidates.append(os.path.join(parent_dir, rel_u))
                        buf_candidates.append(
                            os.path.join(os.path.dirname(os.path.realpath(raw_mf)), unq_u)
                        )
                        chosen_buf = next(
                            (c for c in buf_candidates if os.path.isfile(c)),
                            None,
                        )
                        if chosen_buf is not None:
                            with open(chosen_buf, "rb") as bfp:
                                buf_bytes = bfp.read()
                            h.update(f"gltf_buf:{os.path.realpath(chosen_buf)}".encode())
                            h.update(buf_bytes)
                        else:
                            h.update(f"gltf_buf_missing:{uri}".encode())
        except Exception:
            pass
    return h.hexdigest()[:20]


def _save_hand_geometry_cache(path_npz: Path, geom: HandGeometry) -> None:
    path_npz.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "version": _HAND_CACHE_VERSION,
        "content_hash": geom.content_hash,
        "pad_links": list(geom.pad_links),
        "capsule_links": list(geom.capsule_links),
    }
    fd, tmp_npz = tempfile.mkstemp(dir=path_npz.parent, suffix=".tmp.npz")
    os.close(fd)
    try:
        np.savez(
            tmp_npz,
            pad_points=geom.pad_points,
            pad_normals=geom.pad_normals,
            pad_valid=geom.pad_valid,
            palmar_dir=geom.palmar_dir,
            long_axis=geom.long_axis,
            centerline=geom.centerline,
            apex=geom.apex,
            belly=geom.belly,
            capsule_p0=geom.capsule_p0,
            capsule_p1=geom.capsule_p1,
            capsule_radius=geom.capsule_radius,
            capsule_finger=geom.capsule_finger,
            surface_points=geom.surface_points,
            surface_normals=geom.surface_normals,
            surface_link_idx=geom.surface_link_idx,
            palm_hull_eq=geom.palm_hull_eq,
            link_hull_idx=geom.link_hull_idx,
            link_hull_pts=geom.link_hull_pts,
            link_hull_mask=geom.link_hull_mask,
            link_hull_eq=geom.link_hull_eq,
            link_hull_center=geom.link_hull_center,
            link_hull_radius=geom.link_hull_radius,
        )
        os.replace(tmp_npz, path_npz)
    except Exception:
        try:
            os.unlink(tmp_npz)
        except OSError:
            pass
        raise
    manifest = path_npz.with_suffix(".json")
    fd_j, tmp_j = tempfile.mkstemp(dir=path_npz.parent, suffix=".tmp.json")
    try:
        with os.fdopen(fd_j, "w", encoding="utf-8") as fp:
            json.dump(meta, fp, indent=2)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(tmp_j, manifest)
    except Exception:
        try:
            os.unlink(tmp_j)
        except OSError:
            pass
        raise


def _load_hand_geometry_cache(path_npz: Path, expected_hash: str) -> HandGeometry | None:
    manifest = path_npz.with_suffix(".json")
    if not (path_npz.is_file() and manifest.is_file()):
        return None
    try:
        meta = json.loads(manifest.read_text(encoding="utf-8"))
        if meta.get("version") != _HAND_CACHE_VERSION or meta.get("content_hash") != expected_hash:
            return None
        with np.load(path_npz, allow_pickle=False) as d:
            return HandGeometry(
                pad_links=tuple(str(x) for x in meta["pad_links"]),
                pad_points=np.asarray(d["pad_points"], dtype=np.float64),
                pad_normals=np.asarray(d["pad_normals"], dtype=np.float64),
                pad_valid=np.asarray(d["pad_valid"], dtype=bool),
                palmar_dir=np.asarray(d["palmar_dir"], dtype=np.float64),
                long_axis=np.asarray(d["long_axis"], dtype=np.float64),
                centerline=np.asarray(d["centerline"], dtype=np.float64),
                apex=np.asarray(d["apex"], dtype=np.float64),
                belly=np.asarray(d["belly"], dtype=np.float64),
                capsule_links=tuple(str(x) for x in meta["capsule_links"]),
                capsule_p0=np.asarray(d["capsule_p0"], dtype=np.float64),
                capsule_p1=np.asarray(d["capsule_p1"], dtype=np.float64),
                capsule_radius=np.asarray(d["capsule_radius"], dtype=np.float64),
                capsule_finger=np.asarray(d["capsule_finger"], dtype=np.int64),
                surface_points=np.asarray(d["surface_points"], dtype=np.float64),
                surface_normals=np.asarray(d["surface_normals"], dtype=np.float64),
                surface_link_idx=np.asarray(d["surface_link_idx"], dtype=np.int64),
                palm_hull_eq=np.asarray(d["palm_hull_eq"], dtype=np.float64),
                link_hull_idx=np.asarray(d["link_hull_idx"], dtype=np.int64),
                link_hull_pts=np.asarray(d["link_hull_pts"], dtype=np.float64),
                link_hull_mask=np.asarray(d["link_hull_mask"], dtype=bool),
                link_hull_eq=np.asarray(d["link_hull_eq"], dtype=np.float64),
                link_hull_center=np.asarray(d["link_hull_center"], dtype=np.float64),
                link_hull_radius=np.asarray(d["link_hull_radius"], dtype=np.float64),
                content_hash=expected_hash,
            )
    except Exception:
        return None


def derive_hand_geometry(
    robot_model: Any,
    spec: DexterousHandSpec,
    *,
    cache_dir: Path | None = None,
    use_cache: bool = True,
    pad_samples: int = 128,
    centerline_nodes: int = 9,
    hull_samples: int = 96,
    hull_planes: int = 24,
) -> HandGeometry:
    """Derive pads, capsules, surface samples, and link convex hulls (with `.npz` cache)."""
    chash = _hand_geometry_hash(
        spec,
        robot_model=robot_model,
        pad_samples=pad_samples,
        centerline_nodes=centerline_nodes,
        hull_samples=hull_samples,
        hull_planes=hull_planes,
    )
    cpath: Path | None = None
    if use_cache:
        cpath = (cache_dir or _default_hand_cache_dir()) / f"{spec.name}_{chash}.npz"
        cached = _load_hand_geometry_cache(cpath, chash)
        if cached is not None:
            return cached

    urdf_root = ET.parse(spec.urdf_path).getroot()
    zero_tfs = zero_pose_link_transforms(urdf_root)
    link_to_idx = {lk: i for i, lk in enumerate(spec.all_links)}

    # Infer palmar direction in palm frame from palm -> thumb / index / middle knuckles.
    T_palm = zero_tfs.get(spec.palm_link, np.eye(4))
    p_palm = T_palm[:3, 3]
    p_idx = zero_tfs.get(spec.keypoint_map.palm_links[0], T_palm)[:3, 3]
    p_mid = zero_tfs.get(spec.keypoint_map.palm_links[1], T_palm)[:3, 3]
    v_dist = p_mid - p_palm
    v_lat = p_idx - p_mid
    palm_normal_w = np.cross(v_dist, v_lat)
    if np.linalg.norm(palm_normal_w) < 1e-8:
        palm_normal_w = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    else:
        palm_normal_w = palm_normal_w / np.linalg.norm(palm_normal_w)
        # Flip so palm normal points toward thumb (palmar side) if thumb sits off-plane.
        p_th = zero_tfs.get(spec.fingers["thumb"].segment_links["distal"], T_palm)[:3, 3]
        if float(np.dot(palm_normal_w, p_th - p_palm)) < 0.0:
            palm_normal_w = -palm_normal_w

    # Ordered unique pad links: palm + finger segments.
    pad_link_list: list[str] = [spec.palm_link]
    for fname in FINGER_NAMES:
        for lk in spec.fingers[fname].segment_links.values():
            if lk not in pad_link_list:
                pad_link_list.append(lk)
    F = len(pad_link_list)

    pad_pts = np.zeros((F, pad_samples, 3), dtype=np.float64)
    pad_nrms = np.zeros((F, pad_samples, 3), dtype=np.float64)
    pad_val = np.zeros((F, pad_samples), dtype=bool)
    palmar_dir = np.zeros((F, 3), dtype=np.float64)
    long_axis = np.zeros((F, 3), dtype=np.float64)
    centerline = np.zeros((F, centerline_nodes, 3), dtype=np.float64)

    for fi, lk in enumerate(pad_link_list):
        pts, nrms = _link_surface_and_normals(robot_model, lk, n_samples=pad_samples)
        m = min(len(pts), pad_samples)
        pad_pts[fi, :m] = pts[:m]
        pad_nrms[fi, :m] = nrms[:m]
        pad_val[fi, :m] = True

        T_l = zero_tfs.get(lk, np.eye(4))
        pdir = T_l[:3, :3].T @ palm_normal_w
        pdir = pdir / max(float(np.linalg.norm(pdir)), 1e-9)
        palmar_dir[fi] = pdir

        centered = pts[:m] - pts[:m].mean(axis=0)
        if len(centered) >= 3:
            ax = np.linalg.svd(centered, full_matrices=False)[2][0]
            if float(np.dot(ax, T_l[:3, :3].T @ v_dist)) < 0.0:
                ax = -ax
        else:
            ax = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        long_axis[fi] = ax / max(float(np.linalg.norm(ax)), 1e-9)

        # Palmar centerline polyline sampled in K uniform axial bins along long_axis.
        s = pts[:m] @ long_axis[fi]
        s_lo, s_hi = float(s.min()), float(s.max())
        p_proj = pts[:m] @ pdir
        bins = np.linspace(s_lo, s_hi, centerline_nodes)
        half_w = max(0.5 * (s_hi - s_lo) / max(centerline_nodes - 1, 1), 0.002)
        for ki, sb in enumerate(bins):
            in_b = np.abs(s - sb) <= half_w
            if in_b.any():
                sub_p = pts[:m][in_b]
                best = int(np.argmax(p_proj[in_b]))
                centerline[fi, ki] = sub_p[best]
            else:
                centerline[fi, ki] = pts[:m].mean(axis=0) + (sb - float(s.mean())) * long_axis[fi]

    # Distal fingertip apex & belly normal per finger.
    apex = np.zeros((5, 3), dtype=np.float64)
    belly = np.zeros((5, 3), dtype=np.float64)
    for fi, fname in enumerate(FINGER_NAMES):
        dlk = spec.fingers[fname].segment_links["distal"]
        p_idx_pad = pad_link_list.index(dlk)
        val_pts = pad_pts[p_idx_pad][pad_val[p_idx_pad]]
        val_nrm = pad_nrms[p_idx_pad][pad_val[p_idx_pad]]
        s = val_pts @ long_axis[p_idx_pad]
        dist_mask = s >= float(s.min() + (s.max() - s.min()) / 3.0)
        cand_pts = val_pts[dist_mask] if dist_mask.any() else val_pts
        cand_nrm = val_nrm[dist_mask] if dist_mask.any() else val_nrm
        protr = cand_pts @ palmar_dir[p_idx_pad]
        top_m = protr >= float(protr.max()) - 0.0015
        apex[fi] = cand_pts[top_m].mean(axis=0)
        b_vec = cand_nrm[top_m].mean(axis=0)
        bn = float(np.linalg.norm(b_vec))
        belly[fi] = b_vec / bn if bn > 1e-9 else palmar_dir[p_idx_pad]

    # Per-phalanx capsules (deduplicated across physical links/branches so 3- or 4-finger
    # aliased hands never generate duplicate capsules that self-collide at every pose).
    cap_links: list[str] = []
    cap_p0: list[NDArray[np.float64]] = []
    cap_p1: list[NDArray[np.float64]] = []
    cap_r: list[float] = []
    cap_f: list[int] = []
    seen_cap_links: set[str] = set()
    branch_to_fid: dict[tuple[str, ...], int] = {}
    for fi, fname in enumerate(FINGER_NAMES):
        seg_links = tuple(dict.fromkeys(spec.fingers[fname].segment_links.values()))
        if seg_links in branch_to_fid:
            # Aliased semantic slot sharing an already-built physical finger branch.
            continue
        branch_to_fid[seg_links] = fi
        for lk in seg_links:
            if lk in seen_cap_links:
                continue
            seen_cap_links.add(lk)
            verts = _link_mesh_vertices_local(robot_model, lk)
            p0, p1, r = _fit_link_capsule(verts)
            cap_links.append(lk)
            cap_p0.append(p0)
            cap_p1.append(p1)
            cap_r.append(r)
            cap_f.append(fi)

    # Whole-hand surface samples + per-link convex hulls for collision / parts_collision.
    excl_set = set(spec.keypoint_map.collision_excluded)
    surf_pts_all: list[NDArray[np.float64]] = []
    surf_nrm_all: list[NDArray[np.float64]] = []
    surf_lidx_all: list[NDArray[np.int64]] = []
    gh_idx: list[int] = []
    gh_pts: list[NDArray[np.float64]] = []
    gh_mask: list[NDArray[np.bool_]] = []
    gh_eq: list[NDArray[np.float64]] = []
    gh_cen: list[NDArray[np.float64]] = []
    gh_rad: list[float] = []

    for lk in spec.all_links:
        if lk in excl_set:
            continue
        verts = _link_mesh_vertices_local(robot_model, lk)
        if len(verts) < 4 and lk != spec.palm_link:
            continue
        li = link_to_idx[lk]
        spts, snrms = _link_surface_and_normals(robot_model, lk, n_samples=96)
        surf_pts_all.append(spts)
        surf_nrm_all.append(snrms)
        surf_lidx_all.append(np.full(len(spts), li, dtype=np.int64))

        eq, hpts = _hull_equations_and_samples(
            verts if len(verts) >= 4 else spts,
            max_planes=hull_planes,
            n_samples=hull_samples,
        )
        p_pad = np.repeat(hpts[:1], hull_samples, axis=0)
        p_pad[: len(hpts)] = hpts
        m_pad = np.zeros(hull_samples, dtype=bool)
        m_pad[: len(hpts)] = True
        e_pad = np.zeros((hull_planes, 4), dtype=np.float64)
        e_pad[:, 3] = -1e3
        e_pad[: len(eq)] = eq
        cen = 0.5 * (hpts.min(axis=0) + hpts.max(axis=0))
        rad = float(np.linalg.norm(hpts - cen, axis=1).max())
        gh_idx.append(li)
        gh_pts.append(p_pad)
        gh_mask.append(m_pad)
        gh_eq.append(e_pad)
        gh_cen.append(cen)
        gh_rad.append(rad)

    palm_verts = _link_mesh_vertices_local(robot_model, spec.palm_link)
    palm_eq, _ = _hull_equations_and_samples(palm_verts, max_planes=32, n_samples=64)

    geom = HandGeometry(
        pad_links=tuple(pad_link_list),
        pad_points=pad_pts,
        pad_normals=pad_nrms,
        pad_valid=pad_val,
        palmar_dir=palmar_dir,
        long_axis=long_axis,
        centerline=centerline,
        apex=apex,
        belly=belly,
        capsule_links=tuple(cap_links),
        capsule_p0=np.asarray(cap_p0, dtype=np.float64),
        capsule_p1=np.asarray(cap_p1, dtype=np.float64),
        capsule_radius=np.asarray(cap_r, dtype=np.float64),
        capsule_finger=np.asarray(cap_f, dtype=np.int64),
        surface_points=np.vstack(surf_pts_all),
        surface_normals=np.vstack(surf_nrm_all),
        surface_link_idx=np.concatenate(surf_lidx_all),
        palm_hull_eq=palm_eq,
        link_hull_idx=np.asarray(gh_idx, dtype=np.int64),
        link_hull_pts=np.stack(gh_pts),
        link_hull_mask=np.stack(gh_mask),
        link_hull_eq=np.stack(gh_eq),
        link_hull_center=np.stack(gh_cen),
        link_hull_radius=np.asarray(gh_rad, dtype=np.float64),
        content_hash=chash,
    )
    if use_cache and cpath is not None:
        try:
            _save_hand_geometry_cache(cpath, geom)
        except OSError as exc:
            _log.debug("failed to cache hand geometry at %s: %s", cpath, exc)
    return geom


# --------------------------------------------------------------------------- sub-URDF + CoupledFrax
def _extract_hand_sub_urdf_xml(urdf_path: Path, spec: DexterousHandSpec) -> ET.ElementTree:
    """Extract a standalone floating-base hand URDF rooted at ``spec.palm_link``."""
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    keep_links = set(spec.all_links)
    new_root = ET.Element("robot", {"name": spec.name})
    for lk in root.findall("link"):
        if lk.get("name") not in keep_links:
            continue
        lk_copy = ET.fromstring(ET.tostring(lk))
        # Ensure inertial block exists for frax==0.2.0.
        inertial = lk_copy.find("inertial")
        if inertial is None:
            inertial = ET.SubElement(lk_copy, "inertial")
            ET.SubElement(inertial, "origin", xyz="0 0 0", rpy="0 0 0")
            ET.SubElement(inertial, "mass", value="0.05")
            ET.SubElement(inertial, "inertia", dict(_DEFAULT_INERTIA_ATTRS))
        new_root.append(lk_copy)
    for j in root.findall("joint"):
        p_el = j.find("parent")
        c_el = j.find("child")
        if p_el is None or c_el is None:
            continue
        if p_el.get("link") in keep_links and c_el.get("link") in keep_links:
            j_copy = ET.fromstring(ET.tostring(j))
            # Remove <mimic> from XML fed to frax so frax exposes every moving joint cleanly;
            # CoupledFrax enforces both linear mimic and nonlinear polynomial couplings exactly.
            mimic_el = j_copy.find("mimic")
            if mimic_el is not None:
                j_copy.remove(mimic_el)
            new_root.append(j_copy)
    return ET.ElementTree(new_root)


class CoupledFrax:
    """``frax.Robot`` reduced to actuated hand coordinates via Horner polynomial coupling.

    State ``x = [t(3), quat_wxyz(4), theta_act(n_act)]`` and tangent velocity
    ``v = [v_world(3), w_body(3), theta_dot_act(n_act)]``.  Every moving URDF joint ``m``
    in ``base`` takes ``q_m = sum_k coef[m, k] * theta_act[src[m]]**k`` and its chain-rule
    velocity map ``E(x) = d v_full / d v_act`` maps ``base._joint_jacobians`` analytically
    to exact actuated Jacobians.
    """

    def __init__(
        self,
        base_robot: Any,
        actuated_names: Sequence[str],
        couplings: Mapping[str, JointCoupling],
        link_frames: Mapping[str, tuple[int, NDArray[np.float64]]],
        link_names: Sequence[str],
    ) -> None:
        import jax.numpy as jnp

        self.base = base_robot
        self.actuated_names = tuple(actuated_names)
        self.n_act = len(self.actuated_names)
        self.nq = 7 + self.n_act
        self.nv = 6 + self.n_act
        self.link_names = tuple(link_names)

        act_idx = {n: i for i, n in enumerate(self.actuated_names)}
        full_moving = list(base_robot.joint_names[6:])
        self.n_full_moving = len(full_moving)
        max_deg = max(
            (len(c.polycoef) for c in couplings.values()),
            default=2,
        )
        src = np.zeros(self.n_full_moving, dtype=np.int64)
        coef = np.zeros((self.n_full_moving, max_deg), dtype=np.float64)
        for mi, jname in enumerate(full_moving):
            coup = couplings.get(jname)
            if coup is not None:
                src[mi] = act_idx[coup.source]
                coef[mi, : len(coup.polycoef)] = coup.polycoef
            else:
                src[mi] = act_idx[jname]
                coef[mi, 1] = 1.0
        dcoef = coef[:, 1:] * np.arange(1, max_deg, dtype=np.float64)[None, :]

        self._src_np = src
        self._coef_np = coef
        self._dcoef_np = dcoef
        self._src = jnp.asarray(src)
        self._coef = jnp.asarray(coef)
        self._dcoef = jnp.asarray(dcoef)
        self._rows = jnp.asarray(6 + np.arange(self.n_full_moving, dtype=np.int64))
        self._cols = jnp.asarray(6 + src)

        self._link_jidx = jnp.asarray(
            [int(link_frames[lk][0]) for lk in self.link_names], dtype=jnp.int32
        )
        self._link_offset = jnp.asarray(
            np.stack([np.asarray(link_frames[lk][1], dtype=np.float64) for lk in self.link_names])
        )

    @staticmethod
    def _horner(c, x):
        out = c[:, -1] + 0.0 * x
        for k in range(c.shape[1] - 2, -1, -1):
            out = out * x + c[:, k]
        return out

    def expand(self, x):
        """Expand actuated state ``x [7 + n_act]`` to full ``frax`` state ``[7 + n_full]``."""
        import jax.numpy as jnp

        if self.n_full_moving == 0:
            return x[:7]
        theta = x[7:]
        q_full = self._horner(self._coef, theta[self._src])
        return jnp.concatenate([x[:7], q_full])

    def coupling_matrix(self, x):
        """Return ``E(x) = d v_full / d v_act`` of shape ``(6 + n_full, 6 + n_act)``."""
        import jax.numpy as jnp

        E = jnp.zeros((6 + self.n_full_moving, self.nv), dtype=x.dtype)
        E = E.at[:6, :6].set(jnp.eye(6, dtype=x.dtype))
        if self.n_full_moving > 0:
            theta = x[7:]
            dp = self._horner(self._dcoef, theta[self._src])
            E = E.at[self._rows, self._cols].set(dp)
        return E

    def integrate(self, x, v, dt: float = 1.0):
        """Integrate actuated state ``x`` with tangent velocity ``v``."""
        import jax.numpy as jnp
        from frax.utils.rotation_utils import quat_wxyz_exp, quat_wxyz_multiply

        pos = x[:3] + v[:3] * dt
        quat = quat_wxyz_multiply(x[3:7], quat_wxyz_exp(v[3:6] * dt))
        quat = quat / jnp.linalg.norm(quat)
        theta = x[7:] + v[6:] * dt
        return jnp.concatenate([pos, quat, theta])

    def link_poses(self, x):
        """World poses ``(L, 4, 4)`` of all hand links in ``self.link_names`` order."""
        import jax.numpy as jnp

        tfs = self.base.joint_to_world_transforms(self.expand(x))
        return jnp.einsum("lij,ljk->lik", tfs[self._link_jidx], self._link_offset)

    def link_poses_and_jacobians(self, x):
        """Return ``(P [L, 4, 4], Jv [L, 3, nv], Jw [L, 3, nv], O [L, 3])`` in actuated coords.

        For any world point ``p`` rigidly attached to link ``l``,
        ``d p / d v = Jv[l] - skew(p - O[l]) @ Jw[l]``.
        """
        import jax.numpy as jnp

        x_full = self.expand(x)
        tfs = self.base.joint_to_world_transforms(x_full)
        Jv_full, Jw_full = self.base._joint_jacobians(tfs)
        E = self.coupling_matrix(x)
        Jv_act = jnp.einsum("lik,kj->lij", Jv_full[self._link_jidx], E)
        Jw_act = jnp.einsum("lik,kj->lij", Jw_full[self._link_jidx], E)
        P = jnp.einsum("lij,ljk->lik", tfs[self._link_jidx], self._link_offset)
        orig = tfs[self._link_jidx, :3, 3]
        return P, Jv_act, Jw_act, orig


class DexterousHandModel:
    """Unified dexterous hand model coupling kinematics, geometry, and JAX/frax helpers."""

    def __init__(
        self,
        spec: DexterousHandSpec,
        geometry: HandGeometry,
        coupled: CoupledFrax,
    ) -> None:
        self.spec = spec
        self.geometry = geometry
        self.coupled = coupled
        self.link_names = spec.all_links
        self.link_index = {lk: i for i, lk in enumerate(self.link_names)}
        self.pad_links = geometry.pad_links
        self.pad_index = {lk: i for i, lk in enumerate(self.pad_links)}
        self.pad_link_index = np.asarray(
            [self.link_index[lk] for lk in self.pad_links], dtype=np.int64
        )
        self.kp_link_index = np.asarray(
            [self.link_index[lk] for lk in spec.keypoint_map.links], dtype=np.int64
        )
        self.kp_offsets_local = np.asarray(spec.keypoint_map.tip_offsets_local, dtype=np.float64)
        self.capsule_link_index = np.asarray(
            [self.link_index[lk] for lk in geometry.capsule_links], dtype=np.int64
        )
        self.tip_link_index = np.asarray(
            [self.link_index[spec.fingers[f].segment_links["distal"]] for f in FINGER_NAMES],
            dtype=np.int64,
        )
        self.tip_pad_index = np.asarray(
            [self.pad_index[spec.fingers[f].segment_links["distal"]] for f in FINGER_NAMES],
            dtype=np.int64,
        )
        # Build equal-width cross-finger capsule pair groups over distinct physical links.
        groups = [
            [
                (int(ci), int(cj))
                for ci in np.flatnonzero(geometry.capsule_finger == a)
                for cj in np.flatnonzero(geometry.capsule_finger == b)
                if self.capsule_link_index[int(ci)] != self.capsule_link_index[int(cj)]
            ]
            for a, b in finger_pairs()
        ]
        non_empty = [g for g in groups if g]
        width = max((len(g) for g in non_empty), default=1)
        pairs: list[tuple[int, int]] = []
        pair_ids: list[int] = []
        for pid, g in enumerate(groups):
            if not g:
                continue
            padded = g + g[:1] * (width - len(g))
            for pair in padded:
                pairs.append(pair)
                pair_ids.append(pid)
        self.self_pairs = (
            np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
            if pairs
            else np.zeros((0, 2), dtype=np.int64)
        )
        self.self_pair_id = np.asarray(pair_ids, dtype=np.int64)
        self.n_finger_pairs = len(non_empty)
        self.pairs_per_finger_pair = width

    @property
    def n_actuated(self) -> int:
        return self.spec.n_actuated

    @property
    def nq(self) -> int:
        return self.coupled.nq

    @property
    def nv(self) -> int:
        return self.coupled.nv

    @classmethod
    def from_robot_model(
        cls,
        robot_model: Any,
        spec: DexterousHandSpec,
        *,
        cache_dir: Path | None = None,
        use_cache: bool = True,
    ) -> DexterousHandModel:
        """Build a :class:`DexterousHandModel` from a loaded ``URDFRobotModel`` and spec."""
        from hhtools.retarget.frax_backend._jax_env import configure_jax, import_frax
        from hhtools.retarget.frax_backend.model import _link_frames

        configure_jax()
        frax = import_frax()

        geom = derive_hand_geometry(robot_model, spec, cache_dir=cache_dir, use_cache=use_cache)
        sub_tree = _extract_hand_sub_urdf_xml(spec.urdf_path, spec)
        sub_root = sub_tree.getroot()

        fd, tmp_path = tempfile.mkstemp(prefix=f"hhtools_hand_{spec.name}_", suffix=".urdf")
        os.close(fd)
        try:
            sub_tree.write(tmp_path, encoding="utf-8", xml_declaration=True)
            base_rb = frax.Robot(tmp_path, floating_base="quaternion")
            jmap = dict(base_rb.joint_name_to_index)
            floating_idx = int(base_rb.nv_floating) - 1
            frames, _ = _link_frames(sub_root, jmap, floating_idx)
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

        coupled = CoupledFrax(
            base_robot=base_rb,
            actuated_names=spec.actuated_joints,
            couplings=spec.joint_couplings,
            link_frames=frames,
            link_names=spec.all_links,
        )
        return cls(spec=spec, geometry=geom, coupled=coupled)

    def rest_link_poses(self) -> NDArray[np.float64]:
        """Link poses ``(L, 4, 4)`` at identity wrist and zero actuated joints."""
        import jax.numpy as jnp

        x0 = jnp.zeros(self.nq, dtype=jnp.float64).at[3].set(1.0)
        return np.asarray(self.coupled.link_poses(x0), dtype=np.float64)

    def rest_keypoints(self) -> NDArray[np.float64]:
        """21 keypoint positions ``(21, 3)`` in palm frame at rest."""
        P0 = self.rest_link_poses()
        T = P0[self.kp_link_index]
        return np.einsum("kij,kj->ki", T[:, :3, :3], self.kp_offsets_local) + T[:, :3, 3]

    def hand_spheres_in_palm_frame(
        self,
        theta_act: NDArray[np.float64],
        *,
        max_spheres: int = 24,
    ) -> NDArray[np.float64]:
        """Evaluate per-frame collision spheres ``(T, S, 4)`` ``(x, y, z, r)`` in palm frame.

        Each finger capsule contributes 2 endpoint spheres + 1 midpoint sphere, reduced via
        farthest-excursion clustering when ``> max_spheres`` for Stage 2 body-vs-hand clearance.
        """
        import jax
        import jax.numpy as jnp

        th = np.atleast_2d(np.asarray(theta_act, dtype=np.float64))
        T = th.shape[0]
        x = np.zeros((T, self.nq), dtype=np.float64)
        x[:, 3] = 1.0
        x[:, 7:] = th
        poses_fn = jax.jit(jax.vmap(self.coupled.link_poses))
        P = np.asarray(poses_fn(jnp.asarray(x)), dtype=np.float64)  # (T, L, 4, 4)

        geom = self.geometry
        Tc = P[:, self.capsule_link_index]  # (T, C, 4, 4)
        p0 = np.einsum("tcij,cj->tci", Tc[..., :3, :3], geom.capsule_p0) + Tc[..., :3, 3]
        p1 = np.einsum("tcij,cj->tci", Tc[..., :3, :3], geom.capsule_p1) + Tc[..., :3, 3]
        pm = 0.5 * (p0 + p1)
        rad = np.broadcast_to(geom.capsule_radius[None, :], (T, len(geom.capsule_radius)))
        centers = np.concatenate([p0, pm, p1], axis=1)
        radii = np.concatenate([rad, rad, rad], axis=1)
        sph = np.concatenate([centers, radii[..., None]], axis=-1)  # (T, 3C, 4)
        if sph.shape[1] <= max_spheres:
            return sph
        return _reduce_hand_spheres(sph, max_spheres)


def _reduce_hand_spheres(sph: NDArray[np.float64], k: int) -> NDArray[np.float64]:
    """Cover ``sph (T, S, 4)`` with ``k`` bounding spheres via farthest pairwise excursion."""
    T, S, _ = sph.shape
    if k >= S:
        return sph
    sub = sph[np.linspace(0, T - 1, min(T, 12), dtype=np.int64), :, :3]
    n2 = (sub * sub).sum(axis=-1)
    d2 = (n2[:, :, None] + n2[:, None, :] - 2.0 * np.matmul(sub, sub.transpose(0, 2, 1))).max(
        axis=0
    )
    keep = [0]
    best = d2[0].copy()
    for _ in range(k - 1):
        nxt = int(np.argmax(best))
        keep.append(nxt)
        best = np.minimum(best, d2[nxt])
    keep_arr = np.asarray(keep, dtype=np.int64)
    owner = np.argmin(d2[:, keep_arr], axis=1)
    out = sph[:, keep_arr].copy()
    for j in range(k):
        members = np.flatnonzero(owner == j)
        if len(members) > 1:
            c = sph[:, members, :3]
            r = sph[:, members, 3]
            mid = 0.5 * ((c - r[:, :, None]).min(axis=1) + (c + r[:, :, None]).max(axis=1))
            out[:, j, :3] = mid
            out[:, j, 3] = (np.linalg.norm(c - mid[:, None], axis=-1) + r).max(axis=1)
    return out


__all__ = [
    "CoupledFrax",
    "DexterousHandModel",
    "DexterousHandSpec",
    "FingerSpec",
    "HandGeometry",
    "JointCoupling",
    "KeypointMap",
    "derive_hand_geometry",
    "discover_robot_hands",
    "finger_pairs",
    "hand_descendant_links",
    "resolve_joint_couplings",
]
