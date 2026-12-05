"""URDF kinematic tree helpers for robot ik_map inference and validation.

The keyword heuristic in :mod:`hhtools.robot.scaffold` is fast but brittle on
URDFs that name links ``left_arm_yaw_link`` instead of ``left_wrist_link``.
This module walks the parent/child graph and picks **distal limb endpoints**
(elbow / wrist / knee / ankle) plus trunk links from topology, then validates
that a preset's ``ik_map`` is anatomically consistent before retarget runs.
"""

from __future__ import annotations

import logging
import math
import re
import threading
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

_log = logging.getLogger(__name__)
_WARN_LOCK = threading.Lock()
_WARNED_INVALID_SLOTS: set[tuple[str, str, str]] = set()

__all__ = [
    "CRITICAL_IK_SLOTS",
    "IkMapIssue",
    "KinematicModel",
    "effective_ik_map",
    "infer_ik_map_from_kinematics",
    "infer_smooth_joint_filter_masks",
    "mujoco_body_names",
    "prepare_ik_map",
    "repair_ik_map",
    "require_valid_ik_map",
    "resolve_urdf_link_to_mujoco_body",
    "resolve_urdf_links_to_mujoco_bodies",
    "validate_ik_map",
]

# Slots that must be correct (or absent) before retarget; optional anatomy may
# be missing on headless / mini humanoids.
CRITICAL_IK_SLOTS: frozenset[str] = frozenset(
    {
        "hips",
        "left_hip", "left_knee", "left_ankle",
        "right_hip", "right_knee", "right_ankle",
        "left_wrist", "right_wrist",
    }
)


@dataclass(frozen=True)
class IkMapIssue:
    """One anatomical inconsistency in a preset ``ik_map``."""

    slot: str
    message: str

    def format(self) -> str:
        return f"ik_map[{self.slot!r}]: {self.message}"


# Tokens that indicate a link belongs to an arm/leg chain (not trunk).
_LIMB_TOKENS: frozenset[str] = frozenset(
    {
        "arm", "shoulder", "elbow", "wrist", "hand", "forearm", "shldr",
        "upper", "lower", "effector", "ee",
        "thigh", "hip", "knee", "ankle", "foot", "shin", "shank", "calf",
        "toe", "leg", "upleg", "lowleg",
    }
)
_TRUNK_TOKENS: frozenset[str] = frozenset(
    {
        "torso", "spine", "waist", "trunk", "pelvis", "base", "chest",
        "thorax", "root",
    }
)
_ARM_TOKENS: frozenset[str] = frozenset(
    {
        "arm", "shoulder", "elbow", "wrist", "hand", "forearm", "shldr",
        "upper", "lower", "effector", "ee",
    },
)
_LEG_TOKENS: frozenset[str] = frozenset(
    {
        "thigh", "hip", "knee", "ankle", "foot", "shin", "shank", "calf",
        "toe", "leg", "tarsus",
    },
)


def _tokenise(lower: str) -> frozenset[str]:
    return frozenset(tok for tok in re.split(r"[^a-z0-9]+", lower) if tok)


def _link_matches_tokens(lower: str, tokens: frozenset[str]) -> bool:
    """Match link names to anatomy tokens without substring false positives.

    Token intersection handles ``knee_pitch_l_link`` correctly; a naive
    ``"ee" in lower`` would match inside ``knee``.
    """
    if _tokenise(lower) & tokens:
        return True
    # Compound names without separators (``upperarm``, ``lowerleg``).
    for token in tokens:
        if len(token) < 4:
            continue
        if token in lower:
            return True
    return False


def _side_of(lower: str) -> str:
    if re.search(r"(^|_)left(_|$)", lower) or lower.startswith("l_") or "_l_" in lower:
        return "left"
    if re.search(r"(^|_)right(_|$)", lower) or lower.startswith("r_") or "_r_" in lower:
        return "right"
    # Vendor suffix without a following ``_link``: ``LINK_HIP_PITCH_L``,
    # ``J00_HIP_PITCH_R`` (T800).  ``_l_`` above already covers
    # ``knee_pitch_l_link``.
    if re.search(r"(^|_)l$", lower):
        return "left"
    if re.search(r"(^|_)r$", lower):
        return "right"
    # PND / vendor camelCase: ``toeLeft``, ``shinRight``, ``shoulderPitchLeft``.
    if re.search(r"(?<=[a-z])(?:left|right)$", lower):
        return "right" if lower.endswith("right") else "left"
    # Booster T1: AL* left arm, AR* right arm.
    if re.match(r"^al\d", lower):
        return "left"
    if re.match(r"^ar\d", lower):
        return "right"
    return ""


def is_limb_link(link_name: str) -> bool:
    """True when the link name looks like arm/leg, not trunk/pelvis."""
    tokens = _tokenise(link_name.lower())
    if tokens & _TRUNK_TOKENS:
        return False
    return bool(tokens & _LIMB_TOKENS)


def is_trunk_link(link_name: str) -> bool:
    tokens = _tokenise(link_name.lower())
    return bool(tokens & _TRUNK_TOKENS) and not is_limb_link(link_name)


_Vec3 = tuple[float, float, float]
_Mat3 = tuple[_Vec3, _Vec3, _Vec3]
_IDENTITY_MAT3: _Mat3 = (
    (1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
    (0.0, 0.0, 1.0),
)
_ACTUATED_JOINT_TYPES: frozenset[str] = frozenset({"revolute", "continuous", "prismatic"})


def _parse_vec3(raw: str | None) -> _Vec3:
    if not raw:
        return (0.0, 0.0, 0.0)
    parts = raw.split()
    if len(parts) != 3:
        return (0.0, 0.0, 0.0)
    try:
        vals = (float(parts[0]), float(parts[1]), float(parts[2]))
    except ValueError:
        return (0.0, 0.0, 0.0)
    return vals if all(math.isfinite(v) for v in vals) else (0.0, 0.0, 0.0)


def _rpy_to_mat3(rpy: _Vec3) -> _Mat3:
    roll, pitch, yaw = rpy
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return (
        (cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr),
        (sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr),
        (-sp, cp * sr, cp * cr),
    )


def _mat3_vec(m: _Mat3, v: _Vec3) -> _Vec3:
    return (
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    )


def _mat3_mul(a: _Mat3, b: _Mat3) -> _Mat3:
    return tuple(
        tuple(
            a[i][0] * b[0][j] + a[i][1] * b[1][j] + a[i][2] * b[2][j]
            for j in range(3)
        )
        for i in range(3)
    )  # type: ignore[return-value]


def _slot_target_link(spec: Any) -> str:
    if isinstance(spec, Mapping):
        raw = spec.get("t_body") or spec.get("link") or spec.get("body") or ""
        return str(raw)
    return str(spec or "")


def _slot_target_offset(spec: Any) -> _Vec3:
    if isinstance(spec, Mapping):
        raw = spec.get("t_offset")
        if isinstance(raw, (list, tuple)) and len(raw) == 3:
            try:
                vals = (float(raw[0]), float(raw[1]), float(raw[2]))
            except (TypeError, ValueError):
                return (0.0, 0.0, 0.0)
            if all(math.isfinite(v) for v in vals):
                return vals
    return (0.0, 0.0, 0.0)


def _parse_kinematic_model(urdf_path: Path) -> KinematicModel:
    tree = ET.parse(urdf_path)
    root = tree.getroot()
    all_links = tuple(
        link.get("name")
        for link in root.findall("link")
        if link.get("name")
    )
    parent_of: dict[str, str | None] = {name: None for name in all_links}
    joint_for_child: dict[str, str] = {}
    joint_type_for_child: dict[str, str] = {}
    origin_for_child: dict[str, tuple[_Vec3, _Mat3]] = {}
    child_lists: dict[str, list[str]] = {name: [] for name in all_links}
    for joint in root.findall("joint"):
        parent_el = joint.find("parent")
        child_el = joint.find("child")
        jname = joint.get("name") or ""
        jtype = (joint.get("type") or "fixed").strip().lower()
        origin_el = joint.find("origin")
        xyz = _parse_vec3(origin_el.get("xyz") if origin_el is not None else None)
        rpy = _parse_vec3(origin_el.get("rpy") if origin_el is not None else None)
        if parent_el is not None and child_el is not None:
            parent = parent_el.get("link")
            child = child_el.get("link")
            parent_of[child] = parent
            joint_for_child[child] = jname
            joint_type_for_child[child] = jtype
            origin_for_child[child] = (xyz, _rpy_to_mat3(rpy))
            if parent in child_lists:
                child_lists[parent].append(child)

    child_links = {c for c in parent_of if parent_of[c] is not None}
    roots = [n for n in all_links if n not in child_links]
    base = roots[0] if roots else (all_links[0] if all_links else "")
    for candidate in roots:
        if candidate != "world":
            base = candidate
            break
    children_of = {k: tuple(v) for k, v in child_lists.items()}

    # Compute zero-pose world transforms from the tree roots (pure XML/math).
    rest_positions: dict[str, _Vec3] = {}
    rest_rotations: dict[str, _Mat3] = {}
    stack: list[tuple[str, _Vec3, _Mat3]] = []
    for r in roots:
        rest_positions[r] = (0.0, 0.0, 0.0)
        rest_rotations[r] = _IDENTITY_MAT3
        stack.append((r, (0.0, 0.0, 0.0), _IDENTITY_MAT3))
    while stack:
        link_name, p_pos, p_rot = stack.pop()
        for child in children_of.get(link_name, ()):
            if child in rest_positions:
                continue
            j_xyz, j_rot = origin_for_child.get(child, ((0.0, 0.0, 0.0), _IDENTITY_MAT3))
            d = _mat3_vec(p_rot, j_xyz)
            c_pos = (p_pos[0] + d[0], p_pos[1] + d[1], p_pos[2] + d[2])
            c_rot = _mat3_mul(p_rot, j_rot)
            rest_positions[child] = c_pos
            rest_rotations[child] = c_rot
            stack.append((child, c_pos, c_rot))

    return KinematicModel(
        base_link=base,
        parent_of=parent_of,
        all_links=all_links,
        joint_for_child=joint_for_child,
        children_of=children_of,
        joint_type_for_child=joint_type_for_child,
        rest_positions=rest_positions,
        rest_rotations=rest_rotations,
    )


@lru_cache(maxsize=64)
def _cached_kinematic_model(resolved_path: str, mtime_ns: int, size: int) -> KinematicModel:
    _ = (mtime_ns, size)
    return _parse_kinematic_model(Path(resolved_path))


@dataclass(frozen=True)
class KinematicModel:
    """Minimal URDF kinematic tree (link parent map, depths, and rest-pose FK)."""

    base_link: str
    parent_of: dict[str, str | None]
    all_links: tuple[str, ...]
    joint_for_child: dict[str, str]
    children_of: dict[str, tuple[str, ...]]
    joint_type_for_child: dict[str, str] = field(default_factory=dict)
    rest_positions: dict[str, _Vec3] = field(default_factory=dict)
    rest_rotations: dict[str, _Mat3] = field(default_factory=dict)

    @classmethod
    def from_urdf(cls, urdf_path: Path) -> KinematicModel:
        resolved = Path(urdf_path).resolve()
        try:
            st = resolved.stat()
            return _cached_kinematic_model(str(resolved), st.st_mtime_ns, st.st_size)
        except OSError:
            return _parse_kinematic_model(resolved)

    def has_non_degenerate_geometry(self) -> bool:
        """True when the URDF defines non-trivial link origin offsets (> 5 cm)."""
        if not self.rest_positions:
            return False
        base = self.rest_positions.get(self.base_link, (0.0, 0.0, 0.0))
        return any(
            math.hypot(p[0] - base[0], p[1] - base[1], p[2] - base[2]) > 0.05
            for p in self.rest_positions.values()
        )

    def has_actuated_joint_between(self, ancestor: str, descendant: str) -> bool:
        """True when at least one actuated joint lies on ``(ancestor -> descendant]``."""
        cur: str | None = descendant
        seen: set[str] = set()
        while cur and cur != ancestor and cur not in seen:
            seen.add(cur)
            if self.joint_type_for_child.get(cur, "fixed") in _ACTUATED_JOINT_TYPES:
                return True
            cur = self.parent_of.get(cur)
        return False

    def rest_point(self, link: str, offset: _Vec3 = (0.0, 0.0, 0.0)) -> _Vec3 | None:
        pos = self.rest_positions.get(link)
        if pos is None:
            return None
        if offset == (0.0, 0.0, 0.0):
            return pos
        rot = self.rest_rotations.get(link, _IDENTITY_MAT3)
        d = _mat3_vec(rot, offset)
        return (pos[0] + d[0], pos[1] + d[1], pos[2] + d[2])

    def vertical_up(self, ik_map: Mapping[str, Any] | None = None) -> _Vec3:
        """Infer the robot's vertical up axis from rest-pose anatomy (default +Z)."""
        if not self.rest_positions:
            return (0.0, 0.0, 1.0)
        high_pts: list[_Vec3] = []
        low_pts: list[_Vec3] = []
        if ik_map:
            for slot in ("left_shoulder", "right_shoulder"):
                pt = self.rest_point(_slot_target_link(ik_map.get(slot)))
                if pt is not None:
                    high_pts.append(pt)
            for slot in ("left_ankle", "right_ankle"):
                pt = self.rest_point(_slot_target_link(ik_map.get(slot)))
                if pt is not None:
                    low_pts.append(pt)
            if not low_pts:
                pt = self.rest_point(_slot_target_link(ik_map.get("hips")))
                if pt is not None:
                    low_pts.append(pt)
        if not high_pts or not low_pts:
            # Fallback to token search so infer_ik_map_from_kinematics works before ik_map exists.
            for link in self.all_links:
                pt = self.rest_positions.get(link)
                if pt is None:
                    continue
                lower = link.lower()
                if "shoulder" in lower:
                    high_pts.append(pt)
                elif "ankle" in lower or "foot" in lower:
                    low_pts.append(pt)
        if high_pts and low_pts:
            hx = sum(p[0] for p in high_pts) / len(high_pts)
            hy = sum(p[1] for p in high_pts) / len(high_pts)
            hz = sum(p[2] for p in high_pts) / len(high_pts)
            lx = sum(p[0] for p in low_pts) / len(low_pts)
            ly = sum(p[1] for p in low_pts) / len(low_pts)
            lz = sum(p[2] for p in low_pts) / len(low_pts)
            dx, dy, dz = hx - lx, hy - ly, hz - lz
            norm = math.hypot(dx, dy, dz)
            if norm > 0.1:
                ux, uy, uz = dx / norm, dy / norm, dz / norm
                axes = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
                best = max(axes, key=lambda a: abs(ux * a[0] + uy * a[1] + uz * a[2]))
                dot = ux * best[0] + uy * best[1] + uz * best[2]
                if abs(dot) > 0.7:
                    sign = 1.0 if dot >= 0.0 else -1.0
                    return (sign * best[0], sign * best[1], sign * best[2])
        return (0.0, 0.0, 1.0)

    def depth(self, link: str) -> int:
        d = 0
        cur = link
        seen: set[str] = set()
        while self.parent_of.get(cur) and cur not in seen:
            seen.add(cur)
            cur = self.parent_of[cur]  # type: ignore[assignment]
            d += 1
        return d

    def side(self, link: str) -> str:
        """Side tag from link name and the joint that attaches it to the tree."""
        got = _side_of(link.lower())
        if got:
            return got
        joint = self.joint_for_child.get(link, "")
        if joint:
            return _side_of(joint.lower())
        return ""

    def is_ancestor(self, ancestor: str, descendant: str) -> bool:
        cur: str | None = descendant
        seen: set[str] = set()
        while cur and cur not in seen:
            if cur == ancestor:
                return True
            seen.add(cur)
            cur = self.parent_of.get(cur)
        return False

    def lca(self, a: str, b: str) -> str | None:
        """Lowest common ancestor of two links, or ``None``."""
        if not a or not b:
            return None
        anc_a: set[str] = set()
        cur: str | None = a
        while cur:
            anc_a.add(cur)
            cur = self.parent_of.get(cur)
        cur = b
        while cur:
            if cur in anc_a:
                return cur
            cur = self.parent_of.get(cur)
        return None

    def _links_with_tokens(self, side: str, tokens: frozenset[str]) -> list[str]:
        out: list[str] = []
        for name in self.all_links:
            lower = name.lower()
            if side and self.side(name) not in ("", side):
                continue
            if _link_matches_tokens(lower, tokens):
                out.append(name)
        return out


def _is_finger_link(link_name: str) -> bool:
    lower = link_name.lower()
    if "finger" in lower or "thumb" in lower:
        return True
    tokens = _tokenise(lower)
    return bool(tokens & {"index", "middle", "ring", "pinky"})


def _is_sensor_link(link_name: str) -> bool:
    lower = link_name.lower()
    return any(
        tok in lower
        for tok in (
            "camera", "imu", "lidar", "rgb", "stereo", "sensor", "logo",
            "d435", "mid360",
        )
    )


def _is_end_effector_link(link_name: str) -> bool:
    lower = link_name.lower()
    return (
        "end_effector" in lower
        or "effector" in lower
        or lower.endswith("_ee")
        or lower.endswith("_ee_link")
    )


def _is_wrist_like(link_name: str) -> bool:
    lower = link_name.lower()
    if _is_finger_link(link_name) or _is_end_effector_link(link_name):
        return True
    tokens = _tokenise(lower)
    return bool(tokens & {"wrist", "hand", "palm"})


def _is_foot_like(link_name: str) -> bool:
    lower = link_name.lower()
    tokens = _tokenise(lower)
    return bool(tokens & {"foot", "toe"}) or lower.endswith("_foot_link")


def _is_ankle_like(link_name: str) -> bool:
    lower = link_name.lower()
    if _is_foot_like(link_name):
        return True
    return "ankle" in lower


def _is_hip_like(link_name: str) -> bool:
    lower = link_name.lower()
    if any(tok in lower for tok in ("knee", "shank", "shin", "ankle", "foot", "calf")):
        return False
    tokens = _tokenise(lower)
    return bool(tokens & {"hip", "thigh", "upleg"})


def _is_knee_like(link_name: str) -> bool:
    lower = link_name.lower()
    tokens = _tokenise(lower)
    return bool(tokens & {"knee", "shank", "shin", "calf", "tarsus"})


def _is_arm_segment(link_name: str) -> bool:
    lower = link_name.lower()
    if _is_leg_segment(link_name):
        return False
    if re.match(r"^a[lr]\d", lower):
        return True
    tokens = _tokenise(lower)
    return bool(tokens & _ARM_TOKENS)


def _is_leg_segment(link_name: str) -> bool:
    lower = link_name.lower()
    tokens = _tokenise(lower)
    if tokens & _LEG_TOKENS:
        return True
    if re.match(r"^shank", lower):
        return True
    return False


def _ancestor_chain(km: KinematicModel, link: str) -> list[str]:
    chain: list[str] = []
    cur: str | None = link
    seen: set[str] = set()
    while cur and cur not in seen:
        seen.add(cur)
        chain.append(cur)
        cur = km.parent_of.get(cur)
    return chain


def _subtree_links(km: KinematicModel, root: str) -> set[str]:
    out: set[str] = set()
    stack = [root]
    while stack:
        node = stack.pop()
        if node in out:
            continue
        out.add(node)
        stack.extend(km.children_of.get(node, ()))
    return out


def _branch_is_limb(km: KinematicModel, root: str, *, leg: bool) -> bool:
    for name in _subtree_links(km, root):
        if leg and _is_leg_segment(name):
            return True
        if not leg and _is_arm_segment(name):
            return True
    return False


def _pick_distal_on_side(
    km: KinematicModel,
    side: str,
    *,
    predicate,
) -> str | None:
    hits = [
        name for name in km.all_links
        if (not side or km.side(name) in ("", side))
        and predicate(name)
    ]
    if not hits:
        return None
    return max(hits, key=lambda name: (km.depth(name), name))


def _links_for_joint_keyword(km: KinematicModel, side: str, keyword: str) -> list[str]:
    hits: list[str] = []
    for link, joint in km.joint_for_child.items():
        if keyword not in joint.lower():
            continue
        link_side = km.side(link) or _side_of(joint.lower())
        if side and link_side and link_side != side:
            continue
        hits.append(link)
    return hits


def _arm_chain_links(km: KinematicModel, side: str) -> list[str]:
    """Arm links on one side, excluding leg/finger segments."""
    arm_links = km._links_with_tokens(side, _ARM_TOKENS)
    return [
        link for link in arm_links
        if not _is_finger_link(link) and not _is_leg_segment(link)
    ]


def _pick_distal_wrist(km: KinematicModel, side: str) -> str | None:
    arm_links = _arm_chain_links(km, side)
    if arm_links:
        return max(arm_links, key=lambda name: (km.depth(name), name))

    def is_arm_leaf(name: str) -> bool:
        if not _is_arm_segment(name):
            return False
        children = km.children_of.get(name, ())
        return not any(_is_arm_segment(c) for c in children)

    return _pick_distal_on_side(km, side, predicate=is_arm_leaf)


def _pick_elbow(km: KinematicModel, side: str, wrist: str | None) -> str | None:
    arm_links = _arm_chain_links(km, side)
    elbows = [
        l for l in arm_links
        if "elbow" in l.lower() or "lower_arm" in l.lower() or "forearm" in l.lower()
    ]
    elbows.extend(_links_for_joint_keyword(km, side, "elbow"))
    elbows = list(dict.fromkeys(elbows))
    if not elbows and wrist is not None:
        chain = _ancestor_chain(km, wrist)
        chain = [l for l in chain if _is_arm_segment(l) and not _is_wrist_like(l)]
        if len(chain) >= 2:
            return chain[1]
        if chain:
            return chain[0]
    if not elbows:
        return None
    if wrist is not None:
        ancestors = [l for l in elbows if l != wrist and km.is_ancestor(l, wrist)]
        if ancestors:
            if km.has_non_degenerate_geometry:
                wrist_pt = km.rest_point(wrist)
                if wrist_pt is not None:
                    separated = [
                        name
                        for name in ancestors
                        if (pt := km.rest_point(name)) is None or math.dist(pt, wrist_pt) > 1e-3
                    ]
                    if separated:
                        ancestors = separated
            return max(ancestors, key=lambda name: (km.depth(name), name))
    return max(elbows, key=lambda name: (km.depth(name), name))


def _pick_shoulder(km: KinematicModel, side: str, elbow: str | None) -> str | None:
    arm_links = _arm_chain_links(km, side)
    shoulders = [
        l for l in arm_links
        if "shoulder" in l.lower() or "upper_arm" in l.lower() or "clavicle" in l.lower()
    ]
    shoulders.extend(_links_for_joint_keyword(km, side, "shoulder"))
    shoulders = list(dict.fromkeys(shoulders))
    if not shoulders and elbow is not None:
        chain = _ancestor_chain(km, elbow)
        chain = [l for l in chain if _is_arm_segment(l)]
        if chain:
            # pitch–roll–yaw gimbals (Atom01 / RPO): target the middle link.
            roll_hits = [l for l in chain if "roll" in l.lower()]
            if roll_hits:
                return roll_hits[-1]
            return chain[-1]
    if not shoulders:
        return None
    if elbow is not None:
        ancestors = [l for l in shoulders if km.is_ancestor(l, elbow)]
        if ancestors:
            return min(ancestors, key=lambda name: (km.depth(name), name))
    return min(shoulders, key=lambda name: (km.depth(name), name))


def _pick_distal_ankle(km: KinematicModel, side: str) -> str | None:
    leg_links = km._links_with_tokens(side, _LEG_TOKENS)
    if not leg_links:
        return None
    # Prefer roll / foot over pitch when equally distal.
    def rank(name: str) -> tuple[int, int, str]:
        lower = name.lower()
        pref = 0
        if "ankle_roll" in lower or lower.endswith("_foot_link") or "_foot_" in lower:
            pref = 0
        elif "ankle" in lower or "foot" in lower:
            pref = 1
        else:
            pref = 2
        return (pref, -km.depth(name), name)

    return min(leg_links, key=rank)


def _pick_knee(km: KinematicModel, side: str, ankle: str | None) -> str | None:
    leg_links = km._links_with_tokens(side, _LEG_TOKENS)
    knees = [l for l in leg_links if _is_knee_like(l)]
    knees.extend(_links_for_joint_keyword(km, side, "knee"))
    knees = list(dict.fromkeys(knees))
    if not knees and ankle is not None:
        chain = _ancestor_chain(km, ankle)
        for link in chain:
            if link == ankle or _is_foot_like(link) or _is_ankle_like(link):
                continue
            if _is_hip_like(link):
                break
            if _is_leg_segment(link):
                return link
    if not knees:
        return None
    if ankle is not None:
        ancestors = [l for l in knees if l != ankle and km.is_ancestor(l, ankle)]
        if ancestors:
            return max(ancestors, key=lambda name: (km.depth(name), name))
    return max(knees, key=lambda name: (km.depth(name), name))


def _pick_hip(km: KinematicModel, side: str, knee: str | None) -> str | None:
    leg_links = km._links_with_tokens(side, _LEG_TOKENS)
    hips = [
        l for l in leg_links
        if "hip" in l.lower() or "thigh" in l.lower()
    ]
    if not hips:
        return None
    if knee is not None:
        ancestors = [l for l in hips if km.is_ancestor(l, knee)]
        if ancestors:
            roll_hits = [l for l in ancestors if "roll" in l.lower()]
            if roll_hits:
                return max(roll_hits, key=lambda name: (km.depth(name), name))
            return min(ancestors, key=lambda name: (km.depth(name), name))
    roll_hits = [l for l in hips if "roll" in l.lower()]
    if roll_hits:
        return max(roll_hits, key=lambda name: (km.depth(name), name))
    return min(hips, key=lambda name: (km.depth(name), name))


def _pick_trunk(km: KinematicModel) -> str | None:
    candidates = [
        l for l in km.all_links
        if is_trunk_link(l) and not is_limb_link(l)
    ]
    if not candidates:
        return None

    def rank(name: str) -> tuple[int, int, str]:
        lower = name.lower()
        if "torso" in lower or lower == "trunk":
            return (0, km.depth(name), name)
        if "waist" in lower or "spine" in lower:
            return (1, km.depth(name), name)
        if "pelvis" in lower:
            return (2, km.depth(name), name)
        if "base" in lower:
            return (3, km.depth(name), name)
        return (4, km.depth(name), name)

    return min(candidates, key=rank)


def _resolve_hips_chest_duplicate(
    km: KinematicModel,
    ik_map: dict[str, str],
) -> list[str]:
    """Split ``hips`` / ``chest`` when scaffold mapped both to the same link.

    Inverted humanoids (e.g. Booster T1: floating ``Trunk`` + leg root
    ``Waist``) and pelvis-root rigs with a separate arm trunk (Ultron:
    ``base_link`` legs + ``trunk_link`` arms) need distinct pelvis vs upper-
    torso targets.  When both slots collide on one link, use the LCA of the
    leg chains for ``hips`` and the LCA of the arm chains for ``chest``.
    """
    hips = ik_map.get("hips")
    chest = ik_map.get("chest")
    if not hips or not chest or hips != chest:
        return []

    lh, rh = ik_map.get("left_hip"), ik_map.get("right_hip")
    ls, rs = ik_map.get("left_shoulder"), ik_map.get("right_shoulder")
    leg_lca = km.lca(lh, rh) if lh and rh else None
    sh_lca = km.lca(ls, rs) if ls and rs else None
    changes: list[str] = []
    if leg_lca and sh_lca and leg_lca != sh_lca:
        ik_map["hips"] = leg_lca
        ik_map["chest"] = sh_lca
        changes.append(
            f"hips/chest: split duplicate {hips!r} → hips={leg_lca!r}, chest={sh_lca!r}"
        )
    elif sh_lca and sh_lca != hips:
        ik_map["chest"] = sh_lca
        changes.append(f"chest: {hips!r} → {sh_lca!r} (was duplicate of hips)")
    return changes


def _drop_chest_duplicate_of_hips(ik_map: dict[str, str]) -> str | None:
    """Drop ``chest`` when it still shares ``hips``' link (single rigid trunk).

    Mini humanoids (e.g. Booster K1) attach legs and arms to one ``Trunk``
    link; a second chest IK target on that link over-constrains the solver.
    Keep ``hips`` for root / pelvis tracking.
    """
    hips = ik_map.get("hips")
    chest = ik_map.get("chest")
    if hips and chest and hips == chest:
        ik_map.pop("chest")
        return chest
    return None


def _path_toward(km: KinematicModel, start: str, end: str) -> list[str]:
    """Links on the chain from ``start`` toward ``end`` (inclusive of ``start``)."""
    path: list[str] = []
    cur: str | None = start
    seen: set[str] = set()
    while cur and cur not in seen:
        seen.add(cur)
        path.append(cur)
        if cur == end:
            break
        nxt = None
        for child in km.children_of.get(cur, ()):
            if child == end or km.is_ancestor(child, end):
                nxt = child
                break
        if nxt is None:
            break
        cur = nxt
    return path


def _gimbal_smooth_masks_on_path(
    km: KinematicModel,
    start: str,
    end: str,
) -> dict[str, float]:
    """Per-link smoother weights for a 2–3 link gimbal segment."""
    path = _path_toward(km, start, end)
    if len(path) < 2:
        return {}
    masks: dict[str, float] = {path[0]: 0.1}
    for link in path[1:3]:
        jn = km.joint_for_child.get(link, "").lower()
        # Prefer explicit axis tokens.  A trailing ``_r`` / ``_y`` is a
        # side tag on T800-style names (``J20_SHOULDER_YAW_R``), not roll/yaw.
        if "roll" in jn:
            masks[link] = 1.0
        elif "yaw" in jn:
            masks[link] = 0.3
        elif "pitch" in jn:
            masks[link] = 0.1
        elif "_r_" in jn or re.search(r"(^|_)r(_link|_joint)?$", jn):
            masks[link] = 1.0
        elif "_y_" in jn or re.search(r"(^|_)y(_link|_joint)?$", jn):
            masks[link] = 0.3
        else:
            masks[link] = 0.1
    return masks


def infer_smooth_joint_filter_masks(
    urdf_path: Path,
    ik_map: dict[str, str],
) -> dict[str, float]:
    """Infer gimbal smoother masks from URDF topology + ``ik_map``."""
    km = KinematicModel.from_urdf(urdf_path)
    masks: dict[str, float] = {}
    for side in ("left", "right"):
        sh, el = ik_map.get(f"{side}_shoulder"), ik_map.get(f"{side}_elbow")
        if sh and el:
            masks.update(_gimbal_smooth_masks_on_path(km, sh, el))
        hip, kn = ik_map.get(f"{side}_hip"), ik_map.get(f"{side}_knee")
        if hip and kn:
            masks.update(_gimbal_smooth_masks_on_path(km, hip, kn))
    return masks


def _height_above(
    km: KinematicModel,
    ref_link: str | None,
    link: str,
    up: _Vec3,
    *,
    offset: _Vec3 = (0.0, 0.0, 0.0),
    ref_offset: _Vec3 = (0.0, 0.0, 0.0),
) -> float | None:
    if not ref_link:
        return None
    p_ref = km.rest_point(ref_link, ref_offset)
    p_link = km.rest_point(link, offset)
    if p_ref is None or p_link is None:
        return None
    return (
        (p_link[0] - p_ref[0]) * up[0]
        + (p_link[1] - p_ref[1]) * up[1]
        + (p_link[2] - p_ref[2]) * up[2]
    )


def _is_plausible_head_position(
    km: KinematicModel,
    link: str,
    trunk: str | None,
    hips: str | None,
    up: _Vec3,
) -> bool:
    if not km.has_non_degenerate_geometry():
        return True
    for ref in (trunk, hips):
        if not ref or ref == link:
            continue
        dz = _height_above(km, ref, link, up)
        if dz is not None and dz <= 0.02:
            return False
    return True


def _pick_head_neck(
    km: KinematicModel,
    trunk: str | None,
    hips: str | None = None,
) -> tuple[str | None, str | None]:
    """Infer head/neck from a short non-limb branch above the trunk."""
    if not trunk:
        return None, None

    up = km.vertical_up()
    explicit_neck = [
        link
        for link in km.all_links
        if "neck" in link.lower()
        and not is_limb_link(link)
        and _is_plausible_head_position(km, link, trunk, hips, up)
    ]
    explicit_head = [
        link
        for link in km.all_links
        if any(kw in link.lower() for kw in ("head", "skull"))
        and not is_limb_link(link)
        and not _is_end_effector_link(link)
        and not _is_sensor_link(link)
        and _is_plausible_head_position(km, link, trunk, hips, up)
    ]
    if explicit_head:
        # Prefer the most distal actuated head link (e.g. head_pitch_link over
        # head_yaw_link) so neck DOFs remain controlled and distal checks pass.
        actuated_head = [
            link
            for link in explicit_head
            if km.joint_type_for_child.get(link, "fixed") in _ACTUATED_JOINT_TYPES
        ]
        pool = actuated_head or explicit_head
        head = max(pool, key=lambda name: (km.depth(name), name))
        neck_hits = [link for link in explicit_neck if km.is_ancestor(link, head) and link != head]
        neck = max(neck_hits, key=lambda name: (km.depth(name), name)) if neck_hits else None
        return neck, head

    branches: list[list[str]] = []
    for child in km.children_of.get(trunk, ()):
        if _is_sensor_link(child):
            continue
        if _branch_is_limb(km, child, leg=True) or _branch_is_limb(km, child, leg=False):
            continue
        chain: list[str] = []
        cur: str | None = child
        seen: set[str] = set()
        while cur and cur not in seen:
            seen.add(cur)
            chain.append(cur)
            kids = km.children_of.get(cur, ())
            if len(kids) != 1:
                break
            cur = kids[0]
        if 1 <= len(chain) <= 4 and _is_plausible_head_position(km, chain[-1], trunk, hips, up):
            branches.append(chain)

    if not branches:
        return None, None

    best = max(branches, key=len)
    if len(best) >= 2:
        return best[-2], best[-1]
    return None, None


def _pick_hips(km: KinematicModel) -> str | None:
    for name in km.all_links:
        lower = name.lower()
        if lower in {"pelvis", "base_link", "hips", "root_link"}:
            return name
        tokens = _tokenise(lower)
        if "pelvis" in tokens or (tokens & {"base", "root"} and "link" in tokens):
            return name
    return km.base_link or None


def infer_ik_map_from_kinematics(urdf_path: Path) -> dict[str, str]:
    """Topology-first ik_map for standard humanoid slots."""
    km = KinematicModel.from_urdf(urdf_path)
    out: dict[str, str] = {}

    hips = _pick_hips(km)
    if hips:
        out["hips"] = hips

    trunk = _pick_trunk(km)
    if trunk:
        # Map trunk pose via ``chest`` only — a second ``spine`` target on the
        # same link over-constrains single-DOF torsos (Atom01/RPO) and matches
        # upstream soma-retargeter (Hips + Chest, no Spine1).
        out["chest"] = trunk

    neck, head = _pick_head_neck(km, trunk or hips, hips)
    if neck:
        out["neck"] = neck
    if head:
        out["head"] = head

    for side in ("left", "right"):
        wrist = _pick_distal_wrist(km, side)
        elbow = _pick_elbow(km, side, wrist)
        shoulder = _pick_shoulder(km, side, elbow)
        ankle = _pick_distal_ankle(km, side)
        knee = _pick_knee(km, side, ankle)
        hip = _pick_hip(km, side, knee)

        if wrist:
            out[f"{side}_wrist"] = wrist
        if elbow:
            out[f"{side}_elbow"] = elbow
        if shoulder:
            out[f"{side}_shoulder"] = shoulder
        if ankle:
            out[f"{side}_ankle"] = ankle
        if knee:
            out[f"{side}_knee"] = knee
        if hip:
            out[f"{side}_hip"] = hip

    _resolve_hips_chest_duplicate(km, out)
    _drop_chest_duplicate_of_hips(out)
    return out


def _validate_duplicate_trunk_slots(ik_map: Mapping[str, Any]) -> list[IkMapIssue]:
    """Flag when multiple trunk slots share one URDF link."""
    by_link: dict[str, list[str]] = {}
    for slot, raw in ik_map.items():
        link = _slot_target_link(raw)
        if not link or slot not in ("hips", "chest", "spine"):
            continue
        by_link.setdefault(link, []).append(slot)
    issues: list[IkMapIssue] = []
    for link, slots in by_link.items():
        if len(slots) > 1:
            issues.append(
                IkMapIssue(
                    slots[0],
                    f"→ {link!r} is shared with {', '.join(slots[1:])} "
                    f"(over-constrains IK and misaligns the yellow overlay)",
                )
            )
    return issues


def _validate_slot_link(
    km: KinematicModel,
    slot: str,
    link: str,
) -> list[IkMapIssue]:
    """Anatomical checks for one ``(slot, link)`` pair."""
    issues: list[IkMapIssue] = []

    if link not in km.all_links:
        return [IkMapIssue(slot, f"→ {link!r} is not a URDF link")]

    if slot.startswith("left_") or slot.startswith("right_"):
        want_side = "left" if slot.startswith("left_") else "right"
        got_side = km.side(link)
        if got_side and got_side != want_side:
            issues.append(
                IkMapIssue(
                    slot,
                    f"→ {link!r} is on the {got_side} side, expected {want_side}",
                )
            )

    if slot in ("spine", "chest", "neck", "head") and is_limb_link(link):
        issues.append(
            IkMapIssue(slot, f"→ {link!r} looks like a limb link, not trunk")
        )

    if slot == "head":
        if _is_end_effector_link(link) or km.side(link):
            issues.append(
                IkMapIssue(slot, f"→ {link!r} is not a head link")
            )

    if slot.endswith("_knee") and _is_hip_like(link):
        issues.append(
            IkMapIssue(slot, f"→ {link!r} looks like a hip/thigh, not a knee")
        )

    if slot.endswith("_wrist") and _is_leg_segment(link):
        issues.append(
            IkMapIssue(slot, f"→ {link!r} looks like a leg link, not a wrist")
        )

    if slot.endswith("_elbow") and _is_leg_segment(link):
        issues.append(
            IkMapIssue(slot, f"→ {link!r} looks like a leg link, not an elbow")
        )

    if slot.endswith("_shoulder") and _is_leg_segment(link):
        issues.append(
            IkMapIssue(slot, f"→ {link!r} looks like a leg link, not a shoulder")
        )

    return issues


def validate_ik_map(
    urdf_path: Path,
    ik_map: Mapping[str, Any],
) -> list[IkMapIssue]:
    """Return anatomically inconsistent ``ik_map`` entries."""
    if not ik_map:
        return []
    km = KinematicModel.from_urdf(urdf_path)
    issues: list[IkMapIssue] = _validate_duplicate_trunk_slots(ik_map)

    flat = {slot: _slot_target_link(raw) for slot, raw in ik_map.items()}
    offsets = {slot: _slot_target_offset(raw) for slot, raw in ik_map.items()}

    for slot, link in flat.items():
        if not link:
            continue
        issues.extend(_validate_slot_link(km, slot, link))

    if km.has_non_degenerate_geometry():
        up = km.vertical_up(ik_map)
        head = flat.get("head")
        if head and head in km.all_links:
            for ref_slot in ("chest", "hips"):
                ref_link = flat.get(ref_slot)
                if not ref_link or ref_link not in km.all_links or ref_link == head:
                    continue
                dz = _height_above(
                    km,
                    ref_link,
                    head,
                    up,
                    offset=offsets.get("head", (0.0, 0.0, 0.0)),
                    ref_offset=offsets.get(ref_slot, (0.0, 0.0, 0.0)),
                )
                if dz is not None and dz <= 0.01:
                    issues.append(
                        IkMapIssue(
                            "head",
                            f"→ {head!r} origin is at or below {ref_slot} ({ref_link!r}) "
                            f"in rest pose (dz={dz:+.3f} m)",
                        )
                    )
                    break

        spine = flat.get("spine")
        hips = flat.get("hips")
        if spine and hips and spine in km.all_links and hips in km.all_links and spine != hips:
            dz_spine = _height_above(
                km,
                hips,
                spine,
                up,
                offset=offsets.get("spine", (0.0, 0.0, 0.0)),
                ref_offset=offsets.get("hips", (0.0, 0.0, 0.0)),
            )
            if dz_spine is not None and dz_spine < -0.005:
                issues.append(
                    IkMapIssue(
                        "spine",
                        f"→ {spine!r} origin is below hips ({hips!r}) "
                        f"in rest pose (dz={dz_spine:+.3f} m)",
                    )
                )

    for side in ("left", "right"):
        wrist = flat.get(f"{side}_wrist")
        elbow = flat.get(f"{side}_elbow")
        if wrist and elbow:
            if km.depth(wrist) < km.depth(elbow):
                issues.append(
                    IkMapIssue(
                        f"{side}_wrist",
                        f"link {wrist!r} is proximal to elbow {elbow!r} "
                        f"(depth {km.depth(wrist)} < {km.depth(elbow)})",
                    )
                )
            elif not km.is_ancestor(elbow, wrist) and elbow != wrist:
                issues.append(
                    IkMapIssue(
                        f"{side}_wrist",
                        f"elbow {elbow!r} is not an ancestor of wrist {wrist!r}",
                    )
                )

        ankle = flat.get(f"{side}_ankle")
        knee = flat.get(f"{side}_knee")
        if ankle and knee:
            if km.depth(ankle) < km.depth(knee):
                issues.append(
                    IkMapIssue(
                        f"{side}_ankle",
                        f"link {ankle!r} is proximal to knee {knee!r}",
                    )
                )
            elif not km.is_ancestor(knee, ankle) and knee != ankle:
                issues.append(
                    IkMapIssue(
                        f"{side}_ankle",
                        f"knee {knee!r} is not an ancestor of ankle {ankle!r}",
                    )
                )

    return issues


def effective_ik_map(preset: Any) -> dict[str, Any]:
    """Return a copy of ``preset.ik_map`` with geometrically invalid optional slots dropped.

    Protects solvers, scalers, and result diagnostics against pre-existing
    ``robot.yaml`` files whose optional slots point at misplaced URDF origins
    (for example Unitree G1's fixed ``head_link`` at the pelvis origin) while
    preserving valid custom specs including explicit ``t_offset`` entries.
    """
    raw = dict(getattr(preset, "ik_map", None) or {})
    urdf_path = getattr(preset, "urdf_path", None)
    if not raw or urdf_path is None:
        return raw
    urdf = Path(urdf_path)
    if not urdf.is_file():
        return raw
    try:
        issues = validate_ik_map(urdf, raw)
    except Exception:  # noqa: BLE001 - malformed URDF surfaces through normal load errors
        return raw
    for issue in issues:
        if issue.slot in CRITICAL_IK_SLOTS:
            continue
        if issue.slot in raw:
            robot_label = str(getattr(preset, "name", urdf.stem))
            warn_key = (robot_label, issue.slot, issue.message)
            should_warn = False
            with _WARN_LOCK:
                if warn_key not in _WARNED_INVALID_SLOTS:
                    if len(_WARNED_INVALID_SLOTS) >= 256:
                        _WARNED_INVALID_SLOTS.clear()
                    _WARNED_INVALID_SLOTS.add(warn_key)
                    should_warn = True
            if should_warn:
                _log.warning(
                    "robot %r: ignoring invalid optional %s",
                    robot_label,
                    issue.format(),
                )
            raw.pop(issue.slot, None)
    return raw


def repair_ik_map(
    urdf_path: Path,
    ik_map: dict[str, str],
) -> tuple[dict[str, str], list[str]]:
    """Replace invalid slots with topology-inferred links.

    Returns ``(repaired_map, change_log)``.  Unfixable issues are left
    untouched; run :func:`validate_ik_map` on the result to see what remains.
    """
    kinematic = infer_ik_map_from_kinematics(urdf_path)
    out = dict(ik_map)
    changes: list[str] = []

    for slot, link in kinematic.items():
        if slot not in out or not out[slot]:
            if slot == "chest" and out.get("hips") == link:
                continue
            out[slot] = link
            changes.append(f"{slot}: added {link!r}")

    for _ in range(len(out) + 1):
        issues = validate_ik_map(urdf_path, out)
        if not issues:
            break
        progressed = False
        for issue in issues:
            slot = issue.slot
            if slot not in kinematic:
                continue
            new_link = kinematic[slot]
            if out.get(slot) == new_link:
                continue
            old = out.get(slot)
            out[slot] = new_link
            if old is None:
                changes.append(f"{slot}: added {new_link!r}")
            else:
                changes.append(f"{slot}: {old!r} → {new_link!r}")
            progressed = True
            break
        if not progressed:
            break

    return out, changes


def _side_has_arm_chain(km: KinematicModel, side: str) -> bool:
    return bool(_arm_chain_links(km, side))


def _strip_arm_slots_without_chain(
    urdf_path: Path,
    ik_map: dict[str, str],
    changes: list[str],
) -> None:
    """Drop shoulder/elbow/wrist when the URDF has no arm chain on that side."""
    km = KinematicModel.from_urdf(urdf_path)
    for side in ("left", "right"):
        if _side_has_arm_chain(km, side):
            continue
        for slot in (f"{side}_shoulder", f"{side}_elbow", f"{side}_wrist"):
            if slot in ik_map:
                old = ik_map.pop(slot)
                changes.append(f"{slot}: removed (no {side} arm chain, was {old!r})")


def prepare_ik_map(
    urdf_path: Path,
    ik_map: dict[str, str],
) -> tuple[dict[str, str], list[str]]:
    """Repair ``ik_map`` and drop optional slots that remain invalid.

    Returns ``(prepared_map, change_log)``.  Critical slots are always filled
    from topology when possible; unfixable critical issues remain for
    :func:`require_valid_ik_map` to surface.
    """
    repaired, changes = repair_ik_map(urdf_path, ik_map)
    _strip_arm_slots_without_chain(urdf_path, repaired, changes)
    if (
        repaired.get("spine")
        and repaired.get("chest")
        and repaired["spine"] == repaired["chest"]
    ):
        old = repaired.pop("spine")
        changes.append(f"spine: removed duplicate of chest ({old!r})")
    changes.extend(_resolve_hips_chest_duplicate(
        KinematicModel.from_urdf(urdf_path), repaired,
    ))
    dropped_chest = _drop_chest_duplicate_of_hips(repaired)
    if dropped_chest is not None:
        changes.append(
            f"chest: removed duplicate of hips ({dropped_chest!r})"
        )
    if (
        repaired.get("spine")
        and repaired.get("hips")
        and repaired["spine"] == repaired["hips"]
    ):
        old = repaired.pop("spine")
        changes.append(f"spine: removed duplicate of hips ({old!r})")
    issues = validate_ik_map(urdf_path, repaired)
    for issue in issues:
        slot = issue.slot
        if slot in CRITICAL_IK_SLOTS:
            # Arm slots on armless robots are optional (Berkeley biped, etc.).
            if slot.endswith(("_wrist", "_elbow", "_shoulder")):
                if slot in repaired:
                    old = repaired.pop(slot)
                    changes.append(f"{slot}: removed invalid {old!r}")
            continue
        if slot in repaired:
            old = repaired.pop(slot)
            changes.append(f"{slot}: removed invalid {old!r}")
    return repaired, changes


def mujoco_body_names(model) -> frozenset[str]:
    """Named MuJoCo bodies in ``model`` (excludes ``world``)."""
    import mujoco

    out: set[str] = set()
    for i in range(int(model.nbody)):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
        if name and name != "world":
            out.add(name)
    return frozenset(out)


def _mujoco_has_body(mj_bodies: frozenset[str], name: str) -> bool:
    if name in mj_bodies:
        return True
    short = name.removesuffix("_link")
    return short in mj_bodies and short != name


def _mujoco_pick_body(mj_bodies: frozenset[str], name: str) -> str | None:
    if name in mj_bodies:
        return name
    short = name.removesuffix("_link")
    if short in mj_bodies:
        return short
    return None


def resolve_urdf_link_to_mujoco_body(
    urdf_path: Path,
    mj_model,
    link: str,
    *,
    urdf_base: str | None = None,
    km: KinematicModel | None = None,
) -> str:
    """Map a URDF link name to a body that exists in a compiled MuJoCo model.

    MuJoCo's URDF importer merges the root link into ``worldbody`` (handled via
    ``floating_base`` after :func:`~hhtools.retarget.interaction_mesh.mujoco_scene._ensure_freejoint`)
    and **collapses fixed-joint children** (``torso_link``, ``imu_link``,
    ``*_end_effector_link``, …) into their parent.  An ``ik_map`` entry that
    points at a valid URDF link can therefore be absent from ``mj_model`` —
    the interaction-mesh backend must walk the URDF parent chain until it hits a
    body MuJoCo kept (e.g. ``torso_link`` → ``waist_yaw_link``).
    """
    mj_bodies = mujoco_body_names(mj_model)
    direct = _mujoco_pick_body(mj_bodies, link)
    if direct is not None:
        return direct

    tree = km if km is not None else KinematicModel.from_urdf(urdf_path)
    base = urdf_base or tree.base_link

    if link == base and "floating_base" in mj_bodies:
        return "floating_base"

    cur = link
    seen: set[str] = set()
    while cur and cur not in seen:
        seen.add(cur)
        parent = tree.parent_of.get(cur)
        if parent is None:
            break
        hit = _mujoco_pick_body(mj_bodies, parent)
        if hit is not None:
            return hit
        if parent == base and "floating_base" in mj_bodies:
            return "floating_base"
        cur = parent

    raise ValueError(
        f"MuJoCo body not found for URDF link {link!r} "
        f"(walked parents in {urdf_path.name}; "
        f"available bodies: {sorted(mj_bodies)})"
    )


def resolve_urdf_links_to_mujoco_bodies(
    urdf_path: Path,
    mj_model,
    links: list[str],
    *,
    urdf_base: str | None = None,
    log_remaps: bool = True,
) -> list[str]:
    """Resolve each URDF link in ``links`` to an addressable MuJoCo body."""
    import logging

    _log = logging.getLogger(__name__)
    km = KinematicModel.from_urdf(urdf_path)
    base = urdf_base or km.base_link
    out: list[str] = []
    for link in links:
        resolved = resolve_urdf_link_to_mujoco_body(
            urdf_path, mj_model, link, urdf_base=base, km=km,
        )
        if log_remaps and resolved != link:
            _log.info(
                "MuJoCo ik_map remap: %r → %r (fixed-joint / merged link)",
                link, resolved,
            )
        out.append(resolved)
    return out


def require_valid_ik_map(
    urdf_path: Path,
    ik_map: dict[str, str],
    *,
    robot_name: str,
) -> None:
    """Raise :class:`ValueError` when ``ik_map`` is not safe for retarget."""
    prepared, _changes = prepare_ik_map(urdf_path, ik_map)
    issues = validate_ik_map(urdf_path, prepared)
    km = KinematicModel.from_urdf(urdf_path)
    critical: list[IkMapIssue] = []
    for issue in issues:
        slot = issue.slot
        is_critical = (
            slot in CRITICAL_IK_SLOTS
            or slot.endswith("_knee")
            or slot == "head"
            or "is shared with" in issue.message
        )
        if slot.endswith(("_wrist", "_elbow", "_shoulder")):
            side = "left" if slot.startswith("left_") else "right"
            if not _side_has_arm_chain(km, side):
                is_critical = False
        if is_critical:
            critical.append(issue)
    if not critical:
        # Mutate caller dict in-place so pipelines see the repaired map.
        ik_map.clear()
        ik_map.update(prepared)
        return
    kinematic = infer_ik_map_from_kinematics(urdf_path)
    lines = [issue.format() for issue in critical]
    hints: list[str] = []
    for issue in critical:
        if issue.slot in kinematic:
            hints.append(
                f"  {issue.slot}: {kinematic[issue.slot]!r}"
            )
    msg = (
        f"robot {robot_name!r} has invalid ik_map — fix before retargeting:\n"
        + "\n".join(f"  • {line}" for line in lines)
    )
    if hints:
        msg += (
            "\nSuggested topology-inferred links:\n"
            + "\n".join(hints)
            + f"\nRun: hhtools robot validate {robot_name} --fix"
        )
    raise ValueError(msg)
