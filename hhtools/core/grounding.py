# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""Foot-based floor detection and clip-wide skeleton grounding.

The **split** vertical convention (foot floor for the skeleton, a separate
``z_offset`` for the terrain heightfield so low cells are not buried) is enabled
for ``20260429_mocap`` and ``parc_ms`` meshmimic clips.  Interaction-mesh
retarget uses :func:`human_source_floor_z_world` for the skeleton floor (clip-wide
minimum over all joints); split rules only affect terrain ``z_offset`` when the
heightfield minimum sits below that plane.

See :func:`use_split_terrain_grounding`.
"""

from __future__ import annotations

import logging
import math
import numbers
import re
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from hhtools.core.motion import Motion

_log = logging.getLogger(__name__)

# Meshmimic MoCap export tree (see ``hhtools.services.motion_library``).
_SPLIT_GROUNDING_FOLDER_LABEL = "20260429_mocap"

_FOOT_NAME_RE = re.compile(
    r"(foot|toe|ankle)$|_(foot|toe|ankle)$|(foot|toe|ankle)[._]",
    re.IGNORECASE,
)

#: ``Motion.meta`` key carrying an authoritative contact plane (world Z, metres).
#: Every floor helper below infers the plane from joint positions, which assumes
#: the clip's lowest *joint* touches the ground.  That is wrong for sources whose
#: real contact surface sits below its lowest joint — a robot clip's ankle joint
#: is one sole thickness above the floor, and the skeleton carries no toe bone to
#: reveal it.  Such producers measure their own contact plane and declare it here.
SOURCE_FLOOR_META_KEY = "source_floor_z_world"

#: ``RetargetedMotion.meta`` flag marking flat-ground solver outputs (R2R or
#: mesh-exact EMR H2R) whose target mesh soles were already planted on ``z = 0``
#: by the solver's clip-floor snap.
SOLE_GROUNDED_META_KEY = "sole_grounded"

#: ``RetargetedMotion.meta`` flag marking outputs where stance detection
#: explicitly verified no credible foot stance (genuine airborne/flight clips)
#: so the solver intentionally preserved absolute world Z rather than snapping
#: feet to ``z = 0``.  Export and playback paths honor this flag by skipping
#: downward sole-grounding lifts.
FLIGHT_PRESERVED_META_KEY = "flight_preserved"


def is_meta_flag_true(meta: Mapping[str, Any] | None, key: str) -> bool:
    """Return True when ``meta[key]`` represents an enabled boolean flag.

    Handles both native booleans (in-memory / pickle metadata) and stringified
    CSV header values (``"True"`` / ``"true"`` / ``"1"`` / ``"yes"``) without
    treating ``"False"``, ``"0"``, or non-finite floats as truthy.
    """
    if not isinstance(meta, Mapping):
        return False
    raw = meta.get(key)
    if isinstance(raw, (bool, np.bool_)):
        return bool(raw)
    if isinstance(raw, numbers.Real):
        val = float(raw)
        return math.isfinite(val) and val != 0.0
    if isinstance(raw, str):
        return raw.strip().lower() in ("true", "1", "yes")
    return False


_GROUNDING_BOOL_META_KEYS = (
    "terrain_grounded",
    "objects_grounded",
    SOLE_GROUNDED_META_KEY,
    FLIGHT_PRESERVED_META_KEY,
)


def serialize_meta_strings(meta: Mapping[str, Any] | None) -> dict[str, str]:
    """Stringify metadata while canonicalizing grounding boolean flags.

    Ensures any truthy grounding flag accepted by :func:`is_meta_flag_true`
    (such as ``True``, ``1``, or ``1.0``) serializes as canonical ``"True"``
    and falsy values serialize as ``"False"``, so CSV/PKL reload round-trips
    preserve exact flag semantics.
    """
    if not isinstance(meta, Mapping):
        return {}
    out: dict[str, str] = {}
    for key, value in meta.items():
        key_str = str(key)
        if key_str in _GROUNDING_BOOL_META_KEYS:
            out[key_str] = "True" if is_meta_flag_true(meta, key_str) else "False"
        else:
            out[key_str] = str(value)
    return out

#: ``Motion.meta`` key storing the source robot's rest sole depth below its
#: ankle link origin (metres) so R2R solvers share one consistent ``d_src``.
R2R_SOURCE_SOLE_THICKNESS_META_KEY = "robot_to_robot_source_sole_thickness_m"

#: ``Motion.meta`` key storing the source robot's zero-pose hip-above-ankle
#: height (metres) so upright contact gates scale with source robot stature.
R2R_SOURCE_REST_LEG_HEIGHT_META_KEY = "robot_to_robot_source_rest_leg_height_m"


def foot_contact_bone_indices(bone_names: tuple[str, ...]) -> NDArray[np.int64]:
    """Indices of bones likely at ground contact (feet / toes / ankles).

    Excludes false positives like ``ForeArm``.  When at least two indices exist,
    callers typically take ``min(Z)`` over those bones across all frames as a
    foot floor — Mixamo / FBX clips often leave ankle joints visibly floating if
    the global minimum came from fingertips or props.

    Prefer :func:`preferred_floor_contact_bone_indices` for floor height — it
    drops ``*FootMod`` markers and prefers ankle hubs over toe/end bones.
    """

    idx: list[int] = []
    for i, raw in enumerate(bone_names):
        n = raw.lower().replace("mixamorig:", "").replace("mixamo:", "")
        if "forearm" in n:
            continue
        if _FOOT_NAME_RE.search(n) or (
            "foot" in n and "root" not in n
        ) or ("toe" in n and "finger" not in n):
            idx.append(i)
    return np.asarray(idx, dtype=np.int64)


def preferred_floor_contact_bone_indices(
    bone_names: tuple[str, ...],
) -> NDArray[np.int64]:
    """Foot indices that define the human floor plane for grounding / preview.

    meshmimic / holosoma ``*FootMod`` sole markers are auxiliary Laplacian
    anchors — they can sit above the parent foot or carry bad Z in some
    exports.  Including them in ``min(Z)`` shifts the whole actor up and
    leaves the yellow scaled skeleton floating above the robot.

    When canonical ``left_ankle`` / ``right_ankle`` bones are identifiable,
    prefer them over toe/end bones so the floor matches the ankle joints
    drawn in the overlay (toe joints dipping below the floor in mocap would
    otherwise lift the whole body).
    """

    raw = foot_contact_bone_indices(bone_names)
    if raw.size == 0:
        return raw

    kept: list[int] = []
    for i in raw:
        n = bone_names[int(i)].lower()
        if "footmod" in n:
            continue
        kept.append(int(i))

    if len(kept) < 2:
        if kept:
            return np.asarray(kept, dtype=np.int64)
        return raw

    try:
        from hhtools.retarget.newton_basic.human_aliases import auto_source_to_canonical

        src2can = auto_source_to_canonical(bone_names)
    except Exception:
        src2can = {}

    ankle: list[int] = []
    for i in kept:
        canon = str(src2can.get(bone_names[i], "")).lower()
        if canon in ("left_ankle", "right_ankle"):
            ankle.append(i)
    if len(ankle) >= 2:
        return np.asarray(ankle, dtype=np.int64)

    hub: list[int] = []
    for i in kept:
        bn = bone_names[i].lower().replace("mixamorig:", "").replace("mixamo:", "")
        if bn.endswith("foot") and "toe" not in bn and "ball" not in bn:
            hub.append(i)
    if len(hub) >= 2:
        return np.asarray(hub, dtype=np.int64)

    return np.asarray(kept, dtype=np.int64)


def clip_floor_z_in_positions(positions: NDArray) -> float:
    """Minimum world Z over all joints in ``positions`` (``(F, J, 3)`` or ``(J, 3)``)."""

    pos = np.asarray(positions, dtype=np.float32)
    if pos.size == 0:
        return 0.0
    if pos.ndim == 2:
        return float(pos[:, 2].min())
    return float(pos[:, :, 2].min())


def foot_floor_z_in_positions(
    positions: NDArray,
    bone_names: tuple[str, ...],
) -> float:
    """Minimum world Z over preferred floor-contact bones in ``positions``."""

    pos = np.asarray(positions, dtype=np.float32)
    if pos.size == 0:
        return 0.0
    foot_i = preferred_floor_contact_bone_indices(bone_names)
    if foot_i.size >= 2:
        if pos.ndim == 2:
            return float(pos[foot_i, 2].min())
        return float(pos[:, foot_i, 2].min())
    if pos.ndim == 2:
        return float(pos[:, 2].min())
    return float(pos[:, :, 2].min())


def _meta_path_mentions_folder(meta: dict, folder_label: str) -> bool:
    """True when any known path-like meta value contains ``/<folder_label>/``."""
    needle = f"/{folder_label}/"
    for key in (
        "mocap_source_take_dir",
        "npz_path",
        "source_npz_path",
        "source_pkl",
        "terrain_mesh",
    ):
        raw = meta.get(key)
        if not isinstance(raw, str):
            continue
        if needle in raw.replace("\\", "/"):
            return True
    return False


def use_split_terrain_grounding(motion: "Motion") -> bool:
    """Whether to use foot-floor + separate terrain ``z_offset``.

    Enabled for ``20260429_mocap`` and ``parc_ms`` clips (heightfield terrain whose
    ``min(hf)`` can sit below the foot floor — a single ``dz`` for skeleton + HF
    leaves terrain half-buried in the viewer grid).
    """

    meta = getattr(motion, "meta", None)
    if not isinstance(meta, dict):
        return False
    if meta.get("dataset") in ("parc_ms",):
        return True
    if meta.get("library_folder_label") in (_SPLIT_GROUNDING_FOLDER_LABEL, "parc_ms"):
        return True
    if meta.get("split_terrain_grounding") is True:
        return True
    if _meta_path_mentions_folder(meta, _SPLIT_GROUNDING_FOLDER_LABEL):
        return True
    if _meta_path_mentions_folder(meta, "parc_ms") and "meshmimic/parc_ms/" in str(
        meta.get("source_pkl") or meta.get("terrain_mesh") or ""
    ).replace("\\", "/"):
        return True
    return False


def parc_ms_shares_human_terrain_z(motion: "Motion") -> bool:
    """Whether ``parc_ms`` skeleton and heightfield share one Z reference.

    Authored PARC / meshmimic ``parc_ms`` clips keep feet and terrain in one world
    frame, so grounding must apply the same vertical shift to both.

    ``20260429_mocap`` re-exports reuse the parc_ms pkl layout, but obstacle
    bottoms sit on the Maya floor while foot markers float ~10 cm above it.
    Those clips need an independent terrain floor (``min(hf)``) so the box
    bottoms land on the viewer grid instead of sinking below it.
    """

    meta = getattr(motion, "meta", None)
    if not isinstance(meta, dict) or meta.get("dataset") != "parc_ms":
        return False
    if meta.get("library_folder_label") == _SPLIT_GROUNDING_FOLDER_LABEL:
        return False
    if _meta_path_mentions_folder(meta, _SPLIT_GROUNDING_FOLDER_LABEL):
        return False
    return True


def declared_source_floor_z_world(motion: "Motion") -> float | None:
    """Contact plane declared via :data:`SOURCE_FLOOR_META_KEY`, if any.

    Returns ``None`` when the clip makes no claim, so callers fall back to the
    joint-minimum heuristics.
    """

    meta = getattr(motion, "meta", None)
    if not isinstance(meta, dict):
        return None
    raw = meta.get(SOURCE_FLOOR_META_KEY)
    if raw is None:
        return None
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def human_source_floor_z_world(motion: "Motion") -> float:
    """Minimum world Z over all joints across the full clip.

    Uses the clip-wide lowest point (toes, knees in kneeling, hands on floor,
    etc.) so poses where feet leave the ground still normalize correctly.

    A clip that declares :data:`SOURCE_FLOOR_META_KEY` overrides the estimate.
    """

    declared = declared_source_floor_z_world(motion)
    if declared is not None:
        return declared
    return clip_floor_z_in_positions(np.asarray(motion.positions, dtype=np.float32))


def motion_has_upright_stance(
    motion: "Motion",
    *,
    min_pelvis_above_foot_m: float = 0.25,
) -> bool:
    """True when any frame has the pelvis clearly above the foot contacts.

    Used to distinguish fully prone / crawl clips from lie→stand transitions
    (e.g. AMASS lie-to-crouch) where a fingertip floor would elevate standing
    foot targets.
    """

    names = tuple(motion.hierarchy.bone_names)
    pos = np.asarray(motion.positions, dtype=np.float32)
    if pos.ndim != 3 or pos.shape[0] == 0:
        return False

    name_to_i = {str(n).lower(): i for i, n in enumerate(names)}
    pelvis_i = None
    for key in ("pelvis", "hips", "hip", "root"):
        if key in name_to_i:
            pelvis_i = name_to_i[key]
            break
    if pelvis_i is None:
        return False

    foot_i = preferred_floor_contact_bone_indices(names)
    if foot_i.size == 0:
        return False

    pelvis_z = pos[:, pelvis_i, 2]
    foot_z = pos[:, foot_i, 2].min(axis=1)
    return bool(np.any(pelvis_z - foot_z >= float(min_pelvis_above_foot_m)))


def retarget_source_floor_z_world(motion: "Motion") -> float:
    """Floor Z used to normalize a clip before IK / yellow overlay scale.

    * Clips declaring :data:`SOURCE_FLOOR_META_KEY` → that plane verbatim.
    * Clips with upright stance frames → **foot** floor, so hand/finger contact
      during a prior lie-down does not float the standing feet.
    * Fully prone / crawl clips (no upright frame) → all-joint min, so body
      contact still reaches ``z=0``.
    """

    declared = declared_source_floor_z_world(motion)
    if declared is not None:
        return declared

    names = tuple(motion.hierarchy.bone_names)
    pos = np.asarray(motion.positions, dtype=np.float32)
    if motion_has_upright_stance(motion):
        return float(foot_floor_z_in_positions(pos, names))
    return float(human_source_floor_z_world(motion))


def terrain_heightfield_z_offset_world(motion: "Motion", z_human_floor_m: float) -> float:
    """``z_offset`` for :meth:`TerrainHeightfield.scaled` when split grounding is on.

    When :func:`use_split_terrain_grounding` is false, callers should pass the same
    ``z_human_floor_m`` used for the skeleton (legacy single ``z_min``).

    When true and a heightfield exists, returns ``min(z_human_floor_m, min(hf))``
    so obstacle geometry below the foot floor still normalises with its lowest
    sample at the working plane — except authored ``parc_ms`` clips, which share
    the human floor (:func:`parc_ms_shares_human_terrain_z`).
    """

    if not use_split_terrain_grounding(motion):
        return float(z_human_floor_m)
    terr = getattr(motion, "terrain", None)
    if terr is None:
        return float(z_human_floor_m)
    if parc_ms_shares_human_terrain_z(motion):
        return float(z_human_floor_m)
    return min(float(z_human_floor_m), float(np.min(terr.hf)))


def resolve_r2r_scene_z_offsets(
    source_motion: Any,
    meta: Mapping[str, Any] | None = None,
) -> tuple[float, float]:
    """Return ``(z_offset_objects, z_offset_terrain)`` matching the R2R solver frame.

    Prefers ``source_z_min`` / ``source_terrain_z_offset`` stamped by the scene
    solver on ``meta`` so preview, export, and solver share one coordinate frame.
    Falls back cleanly to :func:`declared_source_floor_z_world`,
    :func:`human_source_floor_z_world`, and
    :func:`terrain_heightfield_z_offset_world` when ``meta`` is absent.
    """
    m = meta if isinstance(meta, Mapping) else {}
    z_offset: float | None = None
    z_raw = m.get("source_z_min")
    if z_raw is not None:
        try:
            val = float(z_raw)
            if np.isfinite(val):
                z_offset = val
        except (TypeError, ValueError):
            pass
    if z_offset is None:
        declared = declared_source_floor_z_world(source_motion)
        if declared is not None:
            z_offset = float(declared)
        else:
            pos = getattr(source_motion, "positions", None)
            if pos is not None and np.asarray(pos).size > 0:
                z_offset = float(human_source_floor_z_world(source_motion))
            else:
                z_offset = 0.0
    if not np.isfinite(z_offset):
        z_offset = 0.0

    z_terrain_raw = m.get("source_terrain_z_offset")
    if z_terrain_raw is not None:
        try:
            val = float(z_terrain_raw)
            if np.isfinite(val):
                return z_offset, val
        except (TypeError, ValueError):
            pass
    if getattr(source_motion, "terrain", None) is not None:
        z_terrain = float(terrain_heightfield_z_offset_world(source_motion, z_offset))
        if np.isfinite(z_terrain):
            return z_offset, z_terrain
    return z_offset, z_offset


def resolve_r2r_scene_scale(
    scale_ratio: float,
    meta: Mapping[str, Any] | None = None,
) -> float:
    """Return the uniform R2R scene scale, preferring solver ``meta['smpl_scale']``."""
    ratio = float(scale_ratio)
    if isinstance(meta, Mapping) and meta.get("smpl_scale") is not None:
        try:
            solved = float(meta["smpl_scale"])
        except (TypeError, ValueError):
            solved = float("nan")
        if np.isfinite(solved) and solved > 0.0:
            if ratio > 0.0 and abs(solved - ratio) / max(solved, 1e-6) > 0.01:
                _log.warning(
                    "R2R scene scale mismatch: meta smpl_scale=%.5f vs scale_ratio=%.5f; "
                    "using solver smpl_scale",
                    solved,
                    ratio,
                )
            return solved
    return ratio


__all__ = [
    "FLIGHT_PRESERVED_META_KEY",
    "R2R_SOURCE_REST_LEG_HEIGHT_META_KEY",
    "R2R_SOURCE_SOLE_THICKNESS_META_KEY",
    "SOLE_GROUNDED_META_KEY",
    "SOURCE_FLOOR_META_KEY",
    "clip_floor_z_in_positions",
    "declared_source_floor_z_world",
    "foot_contact_bone_indices",
    "foot_floor_z_in_positions",
    "human_source_floor_z_world",
    "is_meta_flag_true",
    "motion_has_upright_stance",
    "parc_ms_shares_human_terrain_z",
    "preferred_floor_contact_bone_indices",
    "resolve_r2r_scene_scale",
    "resolve_r2r_scene_z_offsets",
    "retarget_source_floor_z_world",
    "serialize_meta_strings",
    "terrain_heightfield_z_offset_world",
    "use_split_terrain_grounding",
]
