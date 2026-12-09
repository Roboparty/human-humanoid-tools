# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""Browser-facing retarget export bundles (OMOMO / parc_ms style folders).

When a clip has terrain or interaction objects, exports are packaged as::

    <stem>/
        <stem>.csv   OR   <stem>.pkl   # robot trajectory
        object_<i>_<name>.csv|.pkl     # per interaction object (robot-scaled frame)
        <stem>_terrain.obj             # terrain mesh in robot scale
        <object_mesh>.obj              # centred mesh vertices scaled to robot frame

Interaction-object tracks are the same scaled robot-frame 6-DoF trajectories the
interaction-mesh SQP used as anchors (``smpl_scale`` + foot-floor ``z_offset``).
Terrain OBJ uses ``source_terrain_z_offset`` (split grounding) when stamped on
``retargeted.meta``; object meshes are centred + scaled by ``obj.scale * smpl_scale``.

The caller receives a ``.zip`` path suitable for ``FileResponse`` download
into the user's default browser save folder (never written under ``assets/``).
"""

from __future__ import annotations

import csv
import json
import logging
import math
import os
import pickle
import shutil
import unicodedata
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

_SUPPORTED_EXPORT_FORMATS = frozenset({"csv", "pkl", "npz"})

_log = logging.getLogger(__name__)

_WINDOWS_RESERVED_STEMS = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)


def sanitize_export_stem(stem: object) -> str:
    """Return one portable filename component while retaining readable Unicode."""
    raw = str(stem or "").strip().replace("\\", "/").rsplit("/", 1)[-1]
    safe = "".join(
        "_" if ord(char) < 32 or ord(char) == 127 or char in '<>:"|?*' else char
        for char in raw
    ).strip(" .")
    safe = safe.encode("utf-8", errors="ignore")[:120].decode(
        "utf-8",
        errors="ignore",
    ).rstrip(" .")
    if not safe or safe in {".", ".."}:
        safe = "export"
    if safe.split(".", 1)[0].upper() in _WINDOWS_RESERVED_STEMS:
        safe = f"_{safe}"
    return safe


def ensure_export_path(out_root: str | Path, candidate: str | Path) -> Path:
    """Require an output path, including existing symlinks, to stay in ``out_root``."""
    root = Path(out_root).resolve(strict=False)
    path = Path(candidate)
    try:
        path.resolve(strict=False).relative_to(root)
    except (OSError, ValueError) as err:
        raise ValueError(f"export path escapes output root: {path}") from err
    return path


def motion_has_scene(motion) -> bool:
    return bool(getattr(motion, "terrain", None) is not None or getattr(motion, "objects", None))


def resolve_clip_export_dir(
    out_root: str | Path,
    stem: str,
    source_path: str | Path | None = None,
    *,
    has_scene: bool = False,
) -> Path:
    """Directory for one clip's export files, mirroring the source tree.

    Flat sources (``AMASS/clip.npz``) write into ``out_root/clip.csv``.
    Folder clips (``OMOMO/clip/clip.pkl``) write into ``out_root/clip/``.
    Upload drops whose ``export_subdir`` already ends at the clip folder do not
    gain an extra ``clip/clip/`` nesting level.
    """
    out_root = Path(out_root)
    stem = sanitize_export_stem(stem)
    if source_path is not None:
        parent = Path(source_path).resolve().parent
        if parent.name == stem:
            if out_root.name == stem:
                return ensure_export_path(out_root, out_root)
            return ensure_export_path(out_root, out_root / stem)
        if has_scene:
            return ensure_export_path(out_root, out_root / stem)
        return ensure_export_path(out_root, out_root)
    candidate = out_root / stem if has_scene else out_root
    return ensure_export_path(out_root, candidate)


OBJECT_CSV_HEADER = (
    "time",
    "pos_x",
    "pos_y",
    "pos_z",
    "quat_x",
    "quat_y",
    "quat_z",
    "quat_w",
    "ext_x",
    "ext_y",
    "ext_z",
)


def _resolve_export_scene_params(meta: dict, source_motion) -> tuple[float, float, float]:
    """Return ``(smpl_scale, z_offset_skeleton, z_offset_terrain)`` for export."""
    from hhtools.core.grounding import terrain_heightfield_z_offset_world

    smpl_scale = float(meta.get("smpl_scale", 1.0))
    z_offset = float(meta.get("source_z_min", 0.0))
    terrain = getattr(source_motion, "terrain", None)
    if terrain is None:
        return smpl_scale, z_offset, z_offset

    z_terrain_raw = meta.get("source_terrain_z_offset")
    if z_terrain_raw is not None and np.isfinite(float(z_terrain_raw)):
        z_terrain = float(z_terrain_raw)
    else:
        z_terrain = float(terrain_heightfield_z_offset_world(source_motion, z_offset))
    return smpl_scale, z_offset, z_terrain


def _yellow_foot_z_from_motion_meta(source_motion, meta: dict) -> float | None:
    """Lowest ankle/foot Z in the retarget robot frame (``smpl_scale`` + floor snap).

    Used when no browser scaled-preview is available (batch export) so the
    baked root_z still tracks terrain/object height the same way playback does.
    """
    if source_motion is None:
        return None
    try:
        smpl_scale = float(meta.get("smpl_scale", 1.0))
        z_min = float(meta.get("source_z_min", 0.0))
    except (TypeError, ValueError):
        return None
    if not np.isfinite(smpl_scale) or smpl_scale <= 0.0:
        return None
    hierarchy = getattr(source_motion, "hierarchy", None)
    names = list(getattr(hierarchy, "bone_names", []) or [])
    positions = np.asarray(getattr(source_motion, "positions", None), dtype=np.float64)
    if not names or positions.ndim != 3 or positions.shape[0] == 0:
        return None

    def _norm(name: str) -> str:
        return str(name).lower().replace("_", "").replace(" ", "")

    name_to_i = {_norm(n): i for i, n in enumerate(names)}
    zs: list[float] = []
    pos0 = positions[0]
    for key in (
        "leftankle",
        "rightankle",
        "leftfoot",
        "rightfoot",
        "leftleg",
        "rightleg",
    ):
        idx = name_to_i.get(key)
        if idx is not None and idx < pos0.shape[0]:
            zs.append(float((pos0[idx, 2] - z_min) * smpl_scale))
    return min(zs) if zs else None


def _bake_export_joint_q(
    model,
    retargeted,
    joint_q: np.ndarray,
    source_motion,
    meta: dict,
    *,
    scaled_preview: dict | None = None,
    yellow_foot_z: float | None = None,
    preserve_absolute_z: bool | None = None,
    yellow_align: str = "sole",
) -> tuple[np.ndarray, float]:
    """Bake viewer ``mesh_z_lift`` into robot ``root_z`` for CSV/PKL export.

    Not for a result the solver already placed in the scene's frame: grounded against its
    terrain (``meta["terrain_grounded"]``), solved around its interaction objects
    (``meta["objects_grounded"]``), or sole-grounded onto ``z = 0`` by an R2R or
    mesh-exact EMR H2R pipeline (``meta["sole_grounded"]``).  Its root height is already
    absolute in the export frame, and re-aligning against a yellow overlay joint would
    shift the robot off the floor, above the exported terrain, or away from the object
    it holds.
    """
    from hhtools.core.grounding import (
        FLIGHT_PRESERVED_META_KEY,
        SOLE_GROUNDED_META_KEY,
        is_meta_flag_true,
    )
    from hhtools.io.scene_serialize import bake_playback_mesh_z_lift_into_joint_q

    grounded = (
        is_meta_flag_true(meta, "terrain_grounded")
        or is_meta_flag_true(meta, "objects_grounded")
        or is_meta_flag_true(meta, SOLE_GROUNDED_META_KEY)
        or is_meta_flag_true(meta, FLIGHT_PRESERVED_META_KEY)
    )
    if model is None or not hasattr(model, "trimesh_scene") or grounded:
        return np.asarray(joint_q, dtype=np.float32), 0.0

    if preserve_absolute_z is None:
        preserve_absolute_z = getattr(source_motion, "terrain", None) is not None
    yellow = yellow_foot_z
    if yellow is None and scaled_preview is None:
        has_scene = motion_has_scene(source_motion)
        if has_scene or preserve_absolute_z:
            yellow = _yellow_foot_z_from_motion_meta(source_motion, meta)

    return bake_playback_mesh_z_lift_into_joint_q(
        model,
        retargeted,
        joint_q,
        scaled_preview=scaled_preview,
        yellow_foot_z=yellow,
        preserve_absolute_z=bool(preserve_absolute_z),
        yellow_align=yellow_align,
    )


def bake_export_root_z(
    model,
    retargeted,
    joint_q: np.ndarray | None = None,
    source_motion=None,
    *,
    scaled_preview: dict | None = None,
    yellow_foot_z: float | None = None,
    preserve_absolute_z: bool | None = None,
) -> tuple[np.ndarray, float]:
    """Public helper: bake viewer mesh Z lift into ``joint_q`` for any export path."""
    q = joint_q if joint_q is not None else np.asarray(retargeted.joint_q, dtype=np.float32)
    meta = dict(getattr(retargeted, "meta", {}) or {})
    return _bake_export_joint_q(
        model,
        retargeted,
        q,
        source_motion,
        meta,
        scaled_preview=scaled_preview,
        yellow_foot_z=yellow_foot_z,
        preserve_absolute_z=preserve_absolute_z,
    )


def _scaled_terrain(source_motion, smpl_scale: float, z_terrain: float):
    terrain = getattr(source_motion, "terrain", None)
    if terrain is None:
        return None
    try:
        # The interaction-mesh solve imputes non-finite heights; write the surface it saw.
        from hhtools.core.terrain_repair import sanitize_terrain

        terrain = sanitize_terrain(terrain)
        return terrain.scaled(float(smpl_scale), z_offset=float(z_terrain))
    except Exception:
        return terrain


def _robot_pkl_blob(
    retargeted,
    joint_q: np.ndarray,
    sample_rate: float,
    meta: dict,
) -> dict[str, object]:
    joint_q_wxyz = np.empty_like(joint_q)
    joint_q_wxyz[:, :3] = joint_q[:, :3]
    joint_q_wxyz[:, 3] = joint_q[:, 6]
    joint_q_wxyz[:, 4] = joint_q[:, 3]
    joint_q_wxyz[:, 5] = joint_q[:, 4]
    joint_q_wxyz[:, 6] = joint_q[:, 5]
    if joint_q.shape[1] > 7:
        joint_q_wxyz[:, 7:] = joint_q[:, 7:]

    dof_all = list(getattr(retargeted, "dof_names", []) or [])
    nq_act = joint_q.shape[1] - 7
    actuated_dof_names = dof_all[-nq_act:] if len(dof_all) >= nq_act else dof_all

    from hhtools.core.grounding import serialize_meta_strings

    return {
        "joint_q": joint_q_wxyz,
        "dof_names": actuated_dof_names,
        "sample_rate": float(sample_rate),
        "name": str(getattr(retargeted, "name", "retargeted")),
        "root_quat_format": "wxyz",
        "smpl_scale": float(meta.get("smpl_scale", 1.0)),
        "z_offset": float(meta.get("source_z_min", 0.0)),
        "meta": serialize_meta_strings(meta),
    }


def _json_safe_export_value(value: Any, *, depth: int = 0) -> Any:  # noqa: PLR0911
    """Convert nested metadata into strict JSON-serializable values (no NaN/Inf/pickle)."""
    if depth > 8:
        return str(value)
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        f = float(value)
        return f if math.isfinite(f) else None
    if isinstance(value, str):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        if value.size > 256:
            return {"shape": [int(s) for s in value.shape], "dtype": str(value.dtype)}
        return _json_safe_export_value(value.tolist(), depth=depth + 1)
    if isinstance(value, Mapping):
        return {
            str(k): _json_safe_export_value(v, depth=depth + 1)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_json_safe_export_value(v, depth=depth + 1) for v in value]
    return str(value)


def _export_meta_for_npz(meta: Mapping[str, Any] | None, *, backend: str) -> dict[str, Any]:
    """Build a compact JSON-serializable metadata dict for pickle-free NPZ exports."""
    from hhtools.core.grounding import (
        FLIGHT_PRESERVED_META_KEY,
        SOLE_GROUNDED_META_KEY,
        is_meta_flag_true,
    )

    raw = dict(meta or {})
    # Strip bulky per-frame object pose arrays already exported into dedicated NPZ arrays.
    fb = raw.get("object_feedback")
    if isinstance(fb, Mapping):
        raw["object_feedback"] = {
            k: v
            for k, v in fb.items()
            if k not in ("raw_object_poses", "refined_object_poses")
        }
    safe = _json_safe_export_value(raw)
    if not isinstance(safe, dict):
        safe = {}
    safe["retarget_backend"] = str(backend)
    if FLIGHT_PRESERVED_META_KEY in raw:
        safe[FLIGHT_PRESERVED_META_KEY] = bool(is_meta_flag_true(raw, FLIGHT_PRESERVED_META_KEY))
    if SOLE_GROUNDED_META_KEY in raw:
        safe[SOLE_GROUNDED_META_KEY] = bool(is_meta_flag_true(raw, SOLE_GROUNDED_META_KEY))
    return safe


_RESERVED_NPZ_KEYS: frozenset[str] = frozenset(
    {
        "file",
        "allow_pickle",
        "args",
        "kwds",
        "hhtools_export",
        "format",
        "retarget_backend",
        "robot_name",
        "clip_name",
        "joint_q",
        "root_quat_format",
        "root_coord_count",
        "dof_names",
        "sample_rate",
        "smpl_scale",
        "z_offset",
        "flight_preserved",
        "sole_grounded",
        "terrain_grounded",
        "objects_grounded",
        "meta_json",
        "object_names",
        "object_positions",
        "object_quaternions_xyzw",
        "object_extents",
        "object_poses_source",
        "terrain_heights",
        "terrain_min_point",
        "terrain_dx",
    }
)
_MAX_NPZ_META_JSON_BYTES = 512 * 1024


def _select_csv_scalar_meta(
    raw_meta: Mapping[str, Any] | None,
    *,
    backend: str,
    extra_scalars: Mapping[str, Any] | None = None,
) -> dict[str, str]:
    """Select only flat scalar metadata + concise summaries for ``# key: value`` CSV headers.

    Never stringifies nested dicts (such as ``frax``, ``execution_provenance``,
    ``hand_retarget``, or ``object_feedback``) or arrays into raw Python reprs.
    """
    from hhtools.core.grounding import (
        FLIGHT_PRESERVED_META_KEY,
        SOLE_GROUNDED_META_KEY,
        is_meta_flag_true,
        serialize_meta_strings,
    )

    meta = dict(raw_meta or {})
    selected: dict[str, Any] = {}
    if extra_scalars:
        for k, v in extra_scalars.items():
            if v is not None and not isinstance(v, (dict, list, tuple, set, np.ndarray)):
                selected[str(k)] = v
    selected["retarget_backend"] = str(backend)

    # Copy scalar top-level metadata keys, explicitly skipping nested structures.
    for key, val in meta.items():
        k = str(key)
        if k in ("frax", "execution_provenance", "hand_retarget", "object_feedback"):
            continue
        if isinstance(val, (dict, Mapping, list, tuple, set, np.ndarray)):
            continue
        if isinstance(val, float) and not math.isfinite(val):
            continue
        if val is None:
            continue
        selected[k] = val

    if is_meta_flag_true(meta, FLIGHT_PRESERVED_META_KEY):
        selected[FLIGHT_PRESERVED_META_KEY] = True
    if is_meta_flag_true(meta, SOLE_GROUNDED_META_KEY):
        selected[SOLE_GROUNDED_META_KEY] = True

    fb_meta = meta.get("object_feedback")
    if isinstance(fb_meta, Mapping):
        selected["object_feedback_changed"] = bool(fb_meta.get("changed", False))
        if "grasp_feedback_frames" in fb_meta:
            selected["object_feedback_grasp_frames"] = int(fb_meta.get("grasp_feedback_frames", 0))
        if "rest_hold_frames" in fb_meta:
            selected["object_feedback_rest_hold_frames"] = int(fb_meta.get("rest_hold_frames", 0))
        if "max_pos_delta_m" in fb_meta:
            selected["object_feedback_max_pos_delta_m"] = (
                f"{float(fb_meta.get('max_pos_delta_m', 0.0)):.6f}"
            )

    hr_meta = meta.get("hand_retarget")
    if isinstance(hr_meta, Mapping):
        if hr_meta.get("status"):
            selected["hand_retarget_status"] = str(hr_meta["status"])
        if hr_meta.get("requested_mode") or hr_meta.get("mode"):
            selected["hand_retarget_mode"] = str(
                hr_meta.get("requested_mode") or hr_meta.get("mode")
            )

    return serialize_meta_strings(selected)


def _robot_npz_arrays(
    retargeted,
    joint_q: np.ndarray,
    sample_rate: float,
    meta: Mapping[str, Any] | None,
    *,
    backend: str,
    robot_name: str | None = None,
    export_schema: str = "retarget_v1",
    object_blobs: list[dict[str, object]] | tuple[dict[str, object], ...] = (),
    terrain_robot: Any = None,
    object_poses_source: str | None = None,
    extra_arrays: Mapping[str, np.ndarray] | None = None,
) -> dict[str, np.ndarray]:
    """Assemble strictly pickle-free (``allow_pickle=False``) NumPy arrays for NPZ export."""
    jq = np.asarray(joint_q, dtype=np.float32)
    root_cc = int(getattr(retargeted, "root_coord_count", 7))
    dof_all = list(getattr(retargeted, "dof_names", []) or [])
    nq_act = max(0, int(jq.shape[1]) - root_cc) if jq.ndim == 2 else 0
    actuated_dof_names = [
        str(n) for n in (dof_all[-nq_act:] if nq_act > 0 and len(dof_all) >= nq_act else dof_all)
    ]
    dof_arr = (
        np.asarray(actuated_dof_names, dtype=str)
        if actuated_dof_names
        else np.array([], dtype="<U1")
    )

    meta_dict = dict(meta or {})
    safe_meta = _export_meta_for_npz(meta_dict, backend=backend)
    if object_poses_source is not None:
        safe_meta["object_poses_source"] = str(object_poses_source)

    from hhtools.core.grounding import (
        FLIGHT_PRESERVED_META_KEY,
        SOLE_GROUNDED_META_KEY,
        is_meta_flag_true,
    )

    clip_name = str(getattr(retargeted, "name", "") or "retargeted")
    resolved_robot = str(
        robot_name
        or meta_dict.get("robot")
        or meta_dict.get("robot_name")
        or ""
    ).strip()
    if resolved_robot:
        # Target robot preset identity is authoritative over any stale incoming metadata.
        safe_meta["robot"] = resolved_robot
    safe_meta["clip_name"] = clip_name

    flight_preserved = bool(is_meta_flag_true(meta_dict, FLIGHT_PRESERVED_META_KEY))
    sole_grounded = bool(is_meta_flag_true(meta_dict, SOLE_GROUNDED_META_KEY))
    terrain_grounded = bool(is_meta_flag_true(meta_dict, "terrain_grounded"))
    objects_grounded = bool(is_meta_flag_true(meta_dict, "objects_grounded"))

    def _utf8_truncate(text: str, max_bytes: int) -> str:
        raw = text.encode("utf-8")
        if len(raw) <= max_bytes:
            return text
        return raw[:max_bytes].decode("utf-8", errors="ignore")

    meta_json_str = json.dumps(safe_meta, ensure_ascii=False, allow_nan=False, sort_keys=True)
    if len(meta_json_str.encode("utf-8")) > _MAX_NPZ_META_JSON_BYTES:
        compact_meta = {
            k: v
            for k, v in safe_meta.items()
            if isinstance(v, (bool, int, float))
            or (isinstance(v, str) and len(v) <= 2048)
        }
        if resolved_robot:
            compact_meta["robot"] = resolved_robot
        compact_meta["clip_name"] = clip_name
        compact_meta["meta_json_truncated"] = True
        meta_json_str = json.dumps(
            compact_meta, ensure_ascii=False, allow_nan=False, sort_keys=True
        )
        if len(meta_json_str.encode("utf-8")) > _MAX_NPZ_META_JSON_BYTES:
            # Preserve the full explicit robot name whenever it fits under the cap by
            # trimming clip_name first, and only trimming robot if robot alone overflows.
            def _serialize_minimal(r_val: str, c_val: str) -> str:
                return json.dumps(
                    {
                        "retarget_backend": _utf8_truncate(str(backend), 256),
                        "robot": r_val,
                        "clip_name": c_val,
                        FLIGHT_PRESERVED_META_KEY: flight_preserved,
                        SOLE_GROUNDED_META_KEY: sole_grounded,
                        "terrain_grounded": terrain_grounded,
                        "objects_grounded": objects_grounded,
                        "meta_json_truncated": True,
                    },
                    ensure_ascii=False,
                    allow_nan=False,
                    sort_keys=True,
                )

            meta_json_str = _serialize_minimal(resolved_robot, _utf8_truncate(clip_name, 1024))
            if len(meta_json_str.encode("utf-8")) > _MAX_NPZ_META_JSON_BYTES:
                meta_json_str = _serialize_minimal(resolved_robot, "")
            if len(meta_json_str.encode("utf-8")) > _MAX_NPZ_META_JSON_BYTES:
                lo_c, hi_c = 0, len(resolved_robot)
                best_json = _serialize_minimal("", "")
                while lo_c <= hi_c:
                    mid_c = (lo_c + hi_c) // 2
                    cand_json = _serialize_minimal(resolved_robot[:mid_c], "")
                    if len(cand_json.encode("utf-8")) <= _MAX_NPZ_META_JSON_BYTES:
                        best_json = cand_json
                        lo_c = mid_c + 1
                    else:
                        hi_c = mid_c - 1
                meta_json_str = best_json

    arrays: dict[str, np.ndarray] = {
        "hhtools_export": np.array(str(export_schema)),
        "format": np.array("npz"),
        "retarget_backend": np.array(str(backend)),
        "robot_name": np.array(resolved_robot),
        "clip_name": np.array(clip_name),
        "joint_q": jq,
        "root_quat_format": np.array("xyzw"),
        "root_coord_count": np.array(root_cc, dtype=np.int64),
        "dof_names": dof_arr,
        "sample_rate": np.array(float(sample_rate), dtype=np.float64),
        "smpl_scale": np.array(float(meta_dict.get("smpl_scale", 1.0)), dtype=np.float64),
        "z_offset": np.array(float(meta_dict.get("source_z_min", 0.0)), dtype=np.float64),
        "flight_preserved": np.array(flight_preserved, dtype=np.bool_),
        "sole_grounded": np.array(sole_grounded, dtype=np.bool_),
        "terrain_grounded": np.array(terrain_grounded, dtype=np.bool_),
        "objects_grounded": np.array(objects_grounded, dtype=np.bool_),
        "meta_json": np.array(meta_json_str),
    }

    if object_blobs:
        obj_names = [str(b["name"]) for b in object_blobs]
        obj_pos = np.stack(
            [np.asarray(b["positions"], dtype=np.float32) for b in object_blobs],
            axis=1,
        )
        obj_quats_xyzw = []
        for b in object_blobs:
            qwxyz = np.asarray(b["quaternions"], dtype=np.float32)
            qxyzw = np.empty_like(qwxyz)
            qxyzw[..., :3] = qwxyz[..., 1:]
            qxyzw[..., 3] = qwxyz[..., 0]
            obj_quats_xyzw.append(qxyzw)
        obj_extents = np.stack(
            [np.asarray(b["extents"], dtype=np.float32).reshape(3) for b in object_blobs],
            axis=0,
        )
        arrays["object_names"] = np.asarray(obj_names, dtype=str)
        arrays["object_positions"] = obj_pos
        arrays["object_quaternions_xyzw"] = np.stack(obj_quats_xyzw, axis=1)
        arrays["object_extents"] = obj_extents
        arrays["object_poses_source"] = np.array(str(object_poses_source or "raw"))

    if terrain_robot is not None:
        heights = getattr(terrain_robot, "hf", None)
        if heights is None:
            heights = getattr(terrain_robot, "heights", None)
        if heights is not None:
            arrays["terrain_heights"] = np.asarray(heights, dtype=np.float32)
        min_point = getattr(terrain_robot, "min_point", None)
        if min_point is not None:
            arrays["terrain_min_point"] = np.asarray(min_point, dtype=np.float32)
        dx = getattr(terrain_robot, "dx", None)
        if dx is not None:
            arrays["terrain_dx"] = np.array(float(dx), dtype=np.float64)

    if extra_arrays:
        reserved = set(arrays.keys()) | _RESERVED_NPZ_KEYS
        for key, arr in extra_arrays.items():
            k = str(key)
            if not k or "/" in k or "\\" in k or ".." in k:
                raise ValueError(f"invalid extra_arrays key {k!r}")
            if k in reserved:
                raise ValueError(
                    f"extra_arrays key {k!r} collides with reserved NPZ schema key"
                )
            a = np.asarray(arr)
            if a.dtype.hasobject:
                raise ValueError(
                    f"extra_arrays[{k!r}] has object dtype ({a.dtype}), which requires pickle"
                )
            arrays[k] = a
    for k, a in arrays.items():
        if a.dtype.hasobject:
            raise ValueError(
                f"NPZ member {k!r} has object dtype ({a.dtype}), which requires pickle"
            )
    return arrays


def save_robot_npz(
    path: str | Path,
    retargeted,
    joint_q: np.ndarray,
    sample_rate: float,
    meta: Mapping[str, Any] | None = None,
    *,
    backend: str = "frax",
    robot_name: str | None = None,
    export_schema: str = "retarget_v1",
    object_blobs: list[dict[str, object]] | tuple[dict[str, object], ...] = (),
    terrain_robot: Any = None,
    object_poses_source: str | None = None,
    extra_arrays: Mapping[str, np.ndarray] | None = None,
) -> Path:
    """Write a portable, pickle-free compressed ``.npz`` robot trajectory archive atomically."""
    import tempfile

    arrays = _robot_npz_arrays(
        retargeted,
        joint_q,
        sample_rate,
        meta,
        backend=backend,
        robot_name=robot_name,
        export_schema=export_schema,
        object_blobs=object_blobs,
        terrain_robot=terrain_robot,
        object_poses_source=object_poses_source,
        extra_arrays=extra_arrays,
    )
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dst.parent, prefix=f".{dst.stem}_", suffix=".tmp.npz")
    try:
        with os.fdopen(fd, "wb") as fp:
            np.savez_compressed(fp, **arrays)
        os.replace(tmp_name, dst)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return dst


def _save_object_track_npz(path: Path, blob: Mapping[str, object]) -> Path:
    """Write one interaction-object trajectory as a pickle-free compressed NPZ."""
    dst = Path(path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    positions = np.asarray(blob["positions"], dtype=np.float32)
    qwxyz = np.asarray(blob["quaternions"], dtype=np.float32)
    qxyzw = np.empty_like(qwxyz)
    qxyzw[..., :3] = qwxyz[..., 1:]
    qxyzw[..., 3] = qwxyz[..., 0]
    extents = np.asarray(blob["extents"], dtype=np.float32).reshape(3)
    with dst.open("wb") as fp:
        np.savez_compressed(
            fp,
            name=np.array(str(blob["name"])),
            positions=positions,
            quaternions_xyzw=qxyzw,
            extents=extents,
            mesh_filename=np.array(str(blob.get("mesh_filename", ""))),
            sample_rate=np.array(float(blob["sample_rate"]), dtype=np.float64),
            quat_format=np.array("xyzw"),
            frame=np.array("retarget_robot"),
            object_poses_source=np.array(str(blob.get("object_poses_source", "raw"))),
        )
    return dst


def _object_track_blob(
    ob,
    retargeted,
    *,
    smpl_scale: float,
    z_offset: float,
    source_rate: float | None = None,
    source_num_frames: int | None = None,
) -> dict[str, object]:
    """One interaction object's trajectory in the retarget / robot frame.

    ``retargeted`` is the exported (possibly resampled) result.  Short or single-pose
    tracks are hold-extended to match the robot timeline before any rate conversion,
    matching the solver's hold-last alignment rule.  When ``source_rate``, the rate
    of the object's own frames, differs from ``retargeted.sample_rate``, the track is
    resampled onto the same timeline as the robot
    (:func:`~hhtools.io.scene_serialize.resample_joint_q`: linear positions,
    normalised-lerp rotations on the short arc).
    """
    op = np.asarray(ob.positions, dtype=np.float32).copy()
    op[:, 2] -= float(z_offset)
    op *= float(smpl_scale)
    oq_xyzw = np.asarray(ob.quaternions, dtype=np.float32)
    dst_rate = float(retargeted.sample_rate)
    n_robot = int(np.asarray(getattr(retargeted, "joint_q", np.zeros((0,)))).shape[0])
    if len(op) > 0 and n_robot > 0:
        if source_rate is not None and abs(float(source_rate) - dst_rate) > 1e-6:
            if len(op) == 1:
                op = np.repeat(op, n_robot, axis=0)
                oq_xyzw = np.repeat(oq_xyzw, n_robot, axis=0)
            else:
                src_est = int(round((n_robot - 1) * float(source_rate) / max(dst_rate, 1e-6))) + 1
                if source_num_frames is not None and int(source_num_frames) > 0:
                    src_target = int(source_num_frames)
                else:
                    # Without an explicit pre-resample source length, hold-extend short
                    # tracks to ``src_est`` but never truncate a track whose terminal
                    # frame was rounded down by the inverse-rate estimate (e.g. 6 @ 60 Hz
                    # -> 3 @ 30 Hz yields src_est=5 while the real terminal frame is 6).
                    src_target = max(len(op), src_est)
                if len(op) != src_target:
                    idx_src = np.minimum(np.arange(src_target), len(op) - 1)
                    op = op[idx_src]
                    oq_xyzw = oq_xyzw[idx_src]
                from hhtools.io.scene_serialize import resample_joint_q

                q = np.asarray(oq_xyzw, dtype=np.float64).copy()
                for i in range(1, len(q)):  # one hemisphere, so interpolation takes short arc
                    if float(q[i] @ q[i - 1]) < 0.0:
                        q[i] = -q[i]
                track = resample_joint_q(
                    np.concatenate([op.astype(np.float64), q], axis=1),
                    float(source_rate),
                    dst_rate,
                    root_coord_count=7,
                )
                op, oq_xyzw = track[:, :3].astype(np.float32), track[:, 3:7].astype(np.float32)
                if len(op) != n_robot and len(op) > 0:
                    idx_dst = np.minimum(np.arange(n_robot), len(op) - 1)
                    op = op[idx_dst]
                    oq_xyzw = oq_xyzw[idx_dst]
        elif len(op) != n_robot:
            idx_hold = np.minimum(np.arange(n_robot), len(op) - 1)
            op = op[idx_hold]
            oq_xyzw = oq_xyzw[idx_hold]
    oq_wxyz = np.empty_like(oq_xyzw)
    oq_wxyz[..., 0] = oq_xyzw[..., 3]
    oq_wxyz[..., 1:] = oq_xyzw[..., :3]
    mesh_name = Path(str(getattr(ob, "mesh_path", "") or "")).name
    # Cuboid extents are metres (``SceneObject.extents``); like every scene length they
    # scale by ``smpl_scale``.  ``ob.scale`` converts raw mesh vertices only (the exported
    # OBJ uses ``ob.scale * smpl_scale``).  They are dimensions, not positions, so the
    # ``z_offset`` grounding shift does not apply.
    extents = (
        np.asarray(getattr(ob, "extents", (0.0, 0.0, 0.0)), dtype=np.float64).reshape(3)
        * float(smpl_scale)
    )
    return {
        "name": str(ob.name),
        "positions": op,
        "quaternions": oq_wxyz,
        "extents": extents.astype(np.float32),
        "mesh_filename": mesh_name,
        "mesh_path": str(getattr(ob, "mesh_path", "") or ""),
        "sample_rate": float(retargeted.sample_rate),
        "quat_format": "wxyz",
        "frame": "retarget_robot",
    }


def _object_track_blobs(
    retargeted,
    source_motion,
    *,
    smpl_scale: float,
    z_offset: float,
    source_rate: float | None = None,
    source_num_frames: int | None = None,
    use_refined_object_poses: bool = False,
) -> list[dict[str, object]]:
    objects = list(getattr(source_motion, "objects", []) or [])
    if not objects:
        return []
    meta = getattr(retargeted, "meta", None) or {}
    fb = meta.get("object_feedback") if isinstance(meta, dict) else None
    pose_track = None
    poses_source = "raw"
    if isinstance(fb, dict):
        if use_refined_object_poses and isinstance(fb.get("refined_object_poses"), dict):
            pose_track = fb["refined_object_poses"]
            poses_source = "refined"
        elif isinstance(fb.get("raw_object_poses"), dict):
            # Use the solver-aligned raw_object_poses track so raw and refined exports
            # share the exact same timeline (including static/short-track hold extension).
            pose_track = fb["raw_object_poses"]
            poses_source = "raw"

    src_n_raw = int(source_num_frames or 0)
    if src_n_raw <= 0:
        src_n_raw = int(np.asarray(getattr(source_motion, "positions", np.zeros((0,)))).shape[0])
    if src_n_raw <= 0:
        src_n_raw = int(getattr(source_motion, "num_frames", 0) or 0)
    n_robot = int(np.asarray(getattr(retargeted, "joint_q", np.zeros((0,)))).shape[0])
    blobs: list[dict[str, object]] = []
    for k, ob in enumerate(objects):
        blob = _object_track_blob(
            ob,
            retargeted,
            smpl_scale=smpl_scale,
            z_offset=z_offset,
            source_rate=source_rate,
            source_num_frames=src_n_raw or None,
        )
        if pose_track is not None:
            trk_pos = np.asarray(pose_track["positions"], dtype=np.float32)
            trk_quat_xyzw = np.asarray(pose_track["quaternions_xyzw"], dtype=np.float32)
            if trk_pos.ndim == 3 and k < trk_pos.shape[1]:
                op = trk_pos[:, k].copy()
                oq_xyzw = trk_quat_xyzw[:, k].copy()
                dst_rate = float(retargeted.sample_rate)
                if (
                    source_rate is not None
                    and abs(float(source_rate) - dst_rate) > 1e-6
                    and len(op) >= 2
                ):
                    from hhtools.io.scene_serialize import resample_joint_q

                    q = oq_xyzw.astype(np.float64)
                    for i in range(1, len(q)):
                        if float(q[i] @ q[i - 1]) < 0.0:
                            q[i] = -q[i]
                    track = resample_joint_q(
                        np.concatenate([op.astype(np.float64), q], axis=1),
                        float(source_rate),
                        dst_rate,
                        root_coord_count=7,
                    )
                    op = track[:, :3].astype(np.float32)
                    oq_xyzw = track[:, 3:7].astype(np.float32)
                if n_robot > 0 and len(op) > 0 and len(op) != n_robot:
                    idx_dst = np.minimum(np.arange(n_robot), len(op) - 1)
                    op = op[idx_dst]
                    oq_xyzw = oq_xyzw[idx_dst]
                oq_wxyz = np.empty_like(oq_xyzw)
                oq_wxyz[..., 0] = oq_xyzw[..., 3]
                oq_wxyz[..., 1:] = oq_xyzw[..., :3]
                blob["positions"] = op
                blob["quaternions"] = oq_wxyz
                blob["object_poses_source"] = poses_source
            else:
                blob["object_poses_source"] = "raw"
        else:
            blob["object_poses_source"] = "raw"
        blobs.append(blob)
    return blobs


def _save_object_track_csv(
    path: Path,
    blob: dict[str, object],
    *,
    meta: dict | None = None,
    include_header: bool = True,
) -> Path:
    """Write one interaction-object trajectory as CSV (robot frame, xyzw quat)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    positions = np.asarray(blob["positions"], dtype=np.float64)
    quats_wxyz = np.asarray(blob["quaternions"], dtype=np.float64)
    extents = np.asarray(blob["extents"], dtype=np.float64).reshape(3)
    sample_rate = float(blob["sample_rate"])
    num_frames = int(positions.shape[0])
    times = np.arange(num_frames, dtype=np.float64) / max(sample_rate, 1.0)

    header_meta = {
        "object": str(blob["name"]),
        "sample_rate": f"{sample_rate:.6f}",
        "quat_format": "xyzw",
        "frame": "retarget_robot",
        "mesh_filename": str(blob.get("mesh_filename", "")),
    }
    header_meta.update(meta or {})

    with path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp)
        if include_header:
            for key in sorted(header_meta):
                safe_key = " ".join(str(key).replace("\r", "\n").splitlines()).strip()
                safe_val = " ".join(str(header_meta[key]).replace("\r", "\n").splitlines()).strip()
                fp.write(f"# {safe_key}: {safe_val}\n")
            writer.writerow(OBJECT_CSV_HEADER)
        for frame in range(num_frames):
            q = quats_wxyz[frame]
            # Repeat the constant object dimensions on every row.  This keeps a
            # clipped or concatenated CSV self-describing even when its OBJ
            # sidecar or metadata header is not available to the consumer.
            writer.writerow([
                f"{times[frame]:.6f}",
                f"{positions[frame, 0]:.6f}",
                f"{positions[frame, 1]:.6f}",
                f"{positions[frame, 2]:.6f}",
                f"{q[1]:.6f}",
                f"{q[2]:.6f}",
                f"{q[3]:.6f}",
                f"{q[0]:.6f}",
                f"{extents[0]:.6f}",
                f"{extents[1]:.6f}",
                f"{extents[2]:.6f}",
            ])
    return path


def _export_path_key(path: Path) -> str:
    """Case-folded, Unicode-normalized resolved path key for cross-platform collision checks."""
    resolved = os.path.normcase(str(Path(path).resolve()))
    return unicodedata.normalize("NFC", unicodedata.normalize("NFD", resolved).casefold())


def _paths_same_or_alias(a: Path, b: Path) -> bool:
    """True when ``a`` and ``b`` resolve to the same path or existing filesystem inode."""
    if _export_path_key(a) == _export_path_key(b):
        return True
    try:
        if a.exists() and b.exists() and os.path.samefile(a, b):
            return True
    except OSError:
        pass
    return False


def _path_is_within_or_same_dir(path: Path, directory: Path) -> bool:
    """True if ``path`` (or its symlink location) equals or lies inside ``directory``."""
    d_res = Path(directory).resolve()
    dir_key = _export_path_key(d_res).rstrip(os.sep)
    p_raw = Path(path).expanduser()
    # Keep un-dereferenced abspath (catches files beneath symlinked subdirs inside clip_dir),
    # un-dereferenced leaf location (symlink inside clip_dir pointing outside), and resolved target.
    candidates = [
        Path(os.path.abspath(str(p_raw))),
        p_raw.parent.resolve() / p_raw.name,
        p_raw.resolve(),
    ]
    for cand in candidates:
        cand_key = os.path.normcase(str(cand))
        cand_norm = unicodedata.normalize(
            "NFC", unicodedata.normalize("NFD", cand_key).casefold()
        ).rstrip(os.sep)
        if cand_norm == dir_key or cand_norm.startswith(dir_key + os.sep):
            return True
        if any(_paths_same_or_alias(anc, d_res) for anc in (cand, *cand.parents)):
            return True
    return False


def _validate_export_target_against_source(
    clip_dir: Path,
    primary_path: Path,
    *,
    source_path: str | Path | None = None,
    source_dir: str | Path | None = None,
    extra_source_files: tuple[str | Path, ...] | list[str | Path] = (),
    extra_source_dirs: tuple[str | Path, ...] | list[str | Path] = (),
    will_wipe_clip_dir: bool = False,
) -> None:
    """Reject export destinations that would overwrite or recursively delete source inputs."""
    clip_res = Path(clip_dir).resolve()
    all_source_files: list[Path] = []
    if source_path is not None and str(source_path).strip():
        all_source_files.append(Path(source_path).expanduser())
    for raw_extra in extra_source_files:
        if raw_extra is not None and str(raw_extra).strip():
            all_source_files.append(Path(raw_extra).expanduser())

    for src_file in all_source_files:
        if _paths_same_or_alias(primary_path, src_file):
            raise ValueError(
                f"export primary destination {primary_path} aliases source file {src_file}; "
                "choose a different output path"
            )
        if will_wipe_clip_dir and _path_is_within_or_same_dir(src_file, clip_res):
            raise ValueError(
                f"export directory {clip_dir} would overwrite or delete source input "
                f"{src_file}; choose a different output directory"
            )
    if will_wipe_clip_dir:
        all_source_dirs: list[Path] = []
        if source_dir is not None and str(source_dir).strip():
            all_source_dirs.append(Path(source_dir).expanduser())
        for raw_dir in extra_source_dirs:
            if raw_dir is not None and str(raw_dir).strip():
                all_source_dirs.append(Path(raw_dir).expanduser())
        for src_dir_raw in all_source_dirs:
            if _path_is_within_or_same_dir(src_dir_raw, clip_res):
                raise ValueError(
                    f"export directory {clip_dir} would overwrite or delete source clip directory "
                    f"{src_dir_raw}; choose a different output directory"
                )


def _plan_object_tracks(
    clip_dir: Path,
    retargeted,
    source_motion,
    *,
    smpl_scale: float,
    z_offset: float,
    fmt: str,
    source_rate: float | None = None,
    source_num_frames: int | None = None,
    use_refined_object_poses: bool = False,
    filename_prefix: str = "",
    protected_paths: tuple[Path, ...] | list[Path] | set[Path] = (),
) -> list[tuple[Path, dict]]:
    """Plan and pre-validate ``<prefix>object_<i>_<name>.{csv|pkl|npz}`` destinations.

    Checks every planned sidecar against ``protected_paths`` and prior planned sidecars
    using both canonical normalized path keys and ``os.path.samefile`` so colliding
    aliases, symlinks, or pre-existing hard links fail BEFORE any file is opened.
    """
    fmt_norm = (fmt or "csv").lower()
    if fmt_norm not in _SUPPORTED_EXPORT_FORMATS:
        raise ValueError(f"unsupported export format: {fmt!r}")
    protected_list = [Path(p) for p in protected_paths]
    protected = {_export_path_key(p) for p in protected_list}
    planned: list[tuple[Path, dict]] = []
    seen_keys: set[str] = set()
    seen_paths: list[Path] = []
    blobs = _object_track_blobs(
        retargeted,
        source_motion,
        smpl_scale=smpl_scale,
        z_offset=z_offset,
        source_rate=source_rate,
        source_num_frames=source_num_frames,
        use_refined_object_poses=use_refined_object_poses,
    )
    ext = fmt_norm
    for idx, blob in enumerate(blobs):
        safe_name = "".join(
            (c if c.isalnum() or c in "._-" else "_" for c in str(blob["name"])),
        )
        obj_path = clip_dir / f"{filename_prefix}object_{idx}_{safe_name}.{ext}"
        if obj_path.exists() and obj_path.is_dir():
            raise IsADirectoryError(
                f"object track destination {obj_path} exists and is a directory"
            )
        obj_key = _export_path_key(obj_path)
        same_as_known = obj_path.exists() and any(
            p.exists() and os.path.samefile(obj_path, p) for p in (*protected_list, *seen_paths)
        )
        if obj_key in protected or obj_key in seen_keys or same_as_known:
            raise ValueError(
                f"object track destination {obj_path} collides with protected or prior output path"
            )
        seen_keys.add(obj_key)
        seen_paths.append(obj_path)
        planned.append((obj_path, blob))
    return planned


def _write_planned_object_tracks(
    clip_dir: Path,
    planned: list[tuple[Path, dict]],
    *,
    fmt: str,
    csv_header: bool = True,
    protected_paths: tuple[Path, ...] | list[Path] | set[Path] = (),
) -> list[str]:
    """Write pre-validated ``(obj_path, blob)`` sidecars with just-in-time inode re-checks."""
    written: list[str] = []
    fmt_norm = (fmt or "csv").lower()
    if fmt_norm not in _SUPPORTED_EXPORT_FORMATS:
        raise ValueError(f"unsupported export format: {fmt!r}")
    ext = fmt_norm
    protected_list = [Path(p) for p in protected_paths]
    written_paths: list[Path] = []
    for obj_path, blob in planned:
        if obj_path.exists() and any(
            p.exists() and os.path.samefile(obj_path, p) for p in (*protected_list, *written_paths)
        ):
            raise ValueError(
                f"object track destination {obj_path} collides with protected or prior output path"
            )
        if ext == "csv":
            _save_object_track_csv(
                obj_path,
                blob,
                meta={"object_poses_source": str(blob.get("object_poses_source", "raw"))},
                include_header=csv_header,
            )
        elif ext == "npz":
            _save_object_track_npz(obj_path, blob)
        else:
            clip_dir.mkdir(parents=True, exist_ok=True)
            with open(obj_path, "wb") as f:
                pickle.dump(blob, f)
        written_paths.append(obj_path)
        written.append(obj_path.name)
        _log.info(
            "object track %s %s (frames=%d)",
            ext,
            obj_path.name,
            int(np.asarray(blob["positions"]).shape[0]),
        )
    return written


def _write_object_tracks(
    clip_dir: Path,
    retargeted,
    source_motion,
    *,
    smpl_scale: float,
    z_offset: float,
    fmt: str,
    csv_header: bool = True,
    source_rate: float | None = None,
    use_refined_object_poses: bool = False,
    filename_prefix: str = "",
    protected_paths: tuple[Path, ...] | list[Path] | set[Path] = (),
) -> list[str]:
    """Write ``<prefix>object_<i>_<name>.{csv|pkl}`` sidecars in the robot frame."""
    planned = _plan_object_tracks(
        clip_dir,
        retargeted,
        source_motion,
        smpl_scale=smpl_scale,
        z_offset=z_offset,
        fmt=fmt,
        source_rate=source_rate,
        use_refined_object_poses=use_refined_object_poses,
        filename_prefix=filename_prefix,
        protected_paths=protected_paths,
    )
    return _write_planned_object_tracks(
        clip_dir,
        planned,
        fmt=fmt,
        csv_header=csv_header,
        protected_paths=protected_paths,
    )


def _export_scaled_object_mesh(ob, dst: Path, mesh_scale: float) -> bool:
    """Centre mesh on centroid and scale vertices to the robot frame."""
    raw = str(getattr(ob, "mesh_path", "") or "").strip()
    if not raw:
        return False
    src = Path(raw)
    if not src.is_file():
        return False
    try:
        import trimesh

        from hhtools.io.r2r_scene import _ALLOWED_OBJECT_MESH_EXTS, _load_confined_trimesh

        if src.suffix.lower() in _ALLOWED_OBJECT_MESH_EXTS:
            loaded = _load_confined_trimesh(src)
        else:
            loaded = trimesh.load(str(src), force="mesh", process=False)
        verts = np.asarray(getattr(loaded, "vertices", np.zeros((0, 3))), dtype=np.float64)
        faces = np.asarray(getattr(loaded, "faces", np.zeros((0, 3))), dtype=np.int64)
        if verts.size == 0 or faces.size == 0:
            return False
        centroid = verts.mean(axis=0)
        verts = (verts - centroid) * float(mesh_scale)
        mesh = trimesh.Trimesh(
            vertices=verts.astype(np.float32),
            faces=faces,
            process=False,
        )
        dst.parent.mkdir(parents=True, exist_ok=True)
        mesh.export(str(dst))
        return True
    except Exception as exc:
        _log.warning("scaled object mesh export failed %s → %s: %s", src, dst, exc)
        return False


def _copy_scene_meshes(
    clip_dir: Path,
    source_motion,
    stem: str,
    *,
    smpl_scale: float,
    z_terrain: float,
) -> list[str]:
    """Export robot-scaled terrain OBJ + interaction object meshes into ``clip_dir``."""
    from hhtools.io.parc_import import heightfield_to_wavefront_obj

    copied: list[str] = []
    terrain_robot = _scaled_terrain(source_motion, smpl_scale, z_terrain)
    if terrain_robot is not None:
        obj_path = clip_dir / f"{stem}_terrain.obj"
        try:
            heightfield_to_wavefront_obj(terrain_robot, obj_path)
            copied.append(obj_path.name)
        except OSError as exc:
            _log.warning("terrain OBJ export failed: %s", exc)

    for ob in getattr(source_motion, "objects", []) or []:
        raw = str(getattr(ob, "mesh_path", "") or "").strip()
        if not raw:
            continue
        src = Path(raw)
        dst = clip_dir / src.name
        mesh_scale = float(getattr(ob, "scale", 1.0)) * float(smpl_scale)
        if _export_scaled_object_mesh(ob, dst, mesh_scale):
            copied.append(dst.name)
        elif src.is_file() and dst.resolve() != src.resolve():
            try:
                shutil.copy2(src, dst)
                copied.append(dst.name)
                _log.warning(
                    "fell back to unscaled mesh copy for %s (trimesh export failed)",
                    src.name,
                )
            except OSError as exc:
                _log.warning("could not copy mesh %s → %s: %s", src, dst, exc)
    return copied


def identity_resample(retargeted: Any, fps: float | None):
    """No-op resample helper for CLI / batch exporters (keeps native sample rate)."""
    src = float(getattr(retargeted, "sample_rate", 30.0))
    jq = np.asarray(retargeted.joint_q, dtype=np.float32)
    if fps is None or fps <= 0 or abs(float(fps) - src) < 1e-6:
        return jq, src
    from hhtools.io.scene_serialize import resample_joint_q

    rc = int(getattr(retargeted, "root_coord_count", 7))
    return resample_joint_q(jq, src, float(fps), root_coord_count=rc), float(fps)


def resolve_export_frame_window(
    num_frames: int,
    sample_rate: float,
    t_start: float | None,
    t_end: float | None,
) -> tuple[int, int]:
    """Map optional seconds ``[t_start, t_end)`` to half-open frame indices.

    Times are relative to the retargeted clip start (same clock as playback).
    ``None`` means the natural clip start / end.
    """
    n = int(num_frames)
    if n <= 0:
        raise ValueError("cannot export an empty trajectory")
    sr = float(sample_rate)
    if not np.isfinite(sr) or sr <= 0.0:
        raise ValueError(f"invalid sample_rate for export window: {sample_rate!r}")

    i0 = 0
    i1 = n
    if t_start is not None:
        i0 = int(round(float(t_start) * sr))
    if t_end is not None:
        i1 = int(round(float(t_end) * sr))
    i0 = max(i0, 0)
    i1 = min(i1, n)
    if i0 >= n:
        raise ValueError(
            f"t_start={t_start!r}s is past clip end "
            f"({(n - 1) / sr:.3f}s, {n} frames @ {sr:.3f} Hz)"
        )
    if i1 <= i0:
        raise ValueError(
            f"empty export window after clamp: t_start={t_start!r}, t_end={t_end!r} "
            f"→ frames [{i0}, {i1}) of {n}"
        )
    return i0, i1


def _slice_scene_object(ob: Any, i0: int, i1: int) -> Any:
    """Return a shallow copy of ``ob`` with per-frame arrays sliced to ``[i0, i1)``.

    Short or single-pose static object tracks (``len(ob.positions) < i1``) hold
    their last pose across ``[i0, i1)`` to match ``FraxScenePipeline`` alignment.
    """
    import dataclasses

    pos_arr = np.asarray(ob.positions, dtype=np.float32)
    quat_arr = np.asarray(ob.quaternions, dtype=np.float32)
    n = int(pos_arr.shape[0])
    a = max(0, int(i0))
    b = max(a + 1 if n else a, int(i1)) if n else a
    if a == 0 and b == n:
        return ob
    if n == 0:
        pos_s = pos_arr[0:0].copy()
        quat_s = quat_arr[0:0].copy()
    else:
        idx = np.minimum(np.arange(a, b, dtype=np.int64), n - 1)
        pos_s = pos_arr[idx].copy()
        quat_s = quat_arr[np.minimum(idx, max(0, quat_arr.shape[0] - 1))].copy()
    kwargs = {
        "name": ob.name,
        "positions": pos_s,
        "quaternions": quat_s,
        "extents": np.asarray(getattr(ob, "extents", (0.3, 0.3, 0.3)), dtype=np.float32),
        "mesh_path": str(getattr(ob, "mesh_path", "") or ""),
        "scale": float(getattr(ob, "scale", 1.0)),
        "opacity": getattr(ob, "opacity", None),
        "color": getattr(ob, "color", None),
    }
    if dataclasses.is_dataclass(ob) and not isinstance(ob, type):
        return dataclasses.replace(
            ob,
            positions=kwargs["positions"],
            quaternions=kwargs["quaternions"],
        )
    from hhtools.core.scene import SceneObject

    return SceneObject(**kwargs)


def slice_motion_frames(motion: Any, i0: int, i1: int) -> Any:
    """Slice skeleton (+ objects) to ``[i0, i1)``; terrain is left unchanged."""
    import dataclasses

    if motion is None:
        return None
    pos = np.asarray(motion.positions)
    n = int(pos.shape[0])
    if n <= 0:
        return motion
    a = max(0, min(int(i0), n))
    b = max(a + 1, min(int(i1), n))
    if a == 0 and b == n:
        return motion
    objs = [_slice_scene_object(ob, a, b) for ob in (getattr(motion, "objects", None) or [])]
    from hhtools.core.hand_meta import slice_motion_hand_meta

    sliced_meta = slice_motion_hand_meta(
        getattr(motion, "meta", None),
        slice(a, b),
        expected_frames=n,
    )
    if dataclasses.is_dataclass(motion) and not isinstance(motion, type):
        return dataclasses.replace(
            motion,
            positions=pos[a:b].astype(np.float32, copy=True),
            quaternions=np.asarray(motion.quaternions, dtype=np.float32)[a:b].copy(),
            objects=objs,
            meta=sliced_meta,
        )
    motion.positions = pos[a:b].astype(np.float32, copy=True)
    motion.quaternions = np.asarray(motion.quaternions, dtype=np.float32)[a:b].copy()
    motion.objects = objs
    motion.meta = sliced_meta
    return motion


def apply_export_time_window(
    retargeted: Any,
    source_motion: Any,
    *,
    t_start: float | None = None,
    t_end: float | None = None,
) -> tuple[Any, Any]:
    """Trim ``retargeted`` (+ aligned ``source_motion``) before export resampling.

    ``t_start`` / ``t_end`` are seconds on the retargeted clip timeline (playback
    clock).  Omitted bounds keep the natural start / end.  Exported ``time``
    columns restart at 0 for the kept window.
    """
    import dataclasses

    if t_start is None and t_end is None:
        return retargeted, source_motion

    jq = np.asarray(retargeted.joint_q)
    sr = float(getattr(retargeted, "sample_rate", 30.0))
    i0, i1 = resolve_export_frame_window(jq.shape[0], sr, t_start, t_end)
    meta = dict(getattr(retargeted, "meta", {}) or {})
    meta["export_t_start"] = f"{i0 / sr:.6f}"
    meta["export_t_end"] = f"{i1 / sr:.6f}"
    meta["export_frame_start"] = str(i0)
    meta["export_frame_end"] = str(i1)
    if isinstance(meta.get("object_feedback"), dict):
        fb_copy = dict(meta["object_feedback"])
        for pose_key in ("raw_object_poses", "refined_object_poses"):
            if isinstance(fb_copy.get(pose_key), dict):
                pdict = dict(fb_copy[pose_key])
                for arr_key in ("positions", "quaternions_xyzw"):
                    if arr_key in pdict:
                        pdict[arr_key] = np.asarray(pdict[arr_key])[i0:i1].copy()
                fb_copy[pose_key] = pdict
        meta["object_feedback"] = fb_copy
    ret2 = dataclasses.replace(
        retargeted,
        joint_q=jq[i0:i1].astype(np.float32, copy=True),
        meta=meta,
    )

    src_n = (
        int(np.asarray(getattr(source_motion, "positions", np.zeros((0,)))).shape[0])
        if source_motion is not None
        else 0
    )
    if source_motion is not None and src_n > 0 and src_n != jq.shape[0]:
        # Map retargeted frame window onto the source frame grid.
        src_i0 = int(round(i0 * src_n / jq.shape[0]))
        src_i1 = int(round(i1 * src_n / jq.shape[0]))
        motion2 = slice_motion_frames(source_motion, src_i0, src_i1)
    else:
        motion2 = slice_motion_frames(source_motion, i0, i1)

    _log.info(
        "export time window [%.3f, %.3f)s → frames [%d, %d) of %d @ %.3f Hz",
        i0 / sr, i1 / sr, i0, i1, jq.shape[0], sr,
    )
    return ret2, motion2


def write_retarget_export_bundle(
    retargeted: Any,
    model,
    source_motion,
    out_root: str | Path,
    *,
    stem: str,
    fps: float | None,
    fmt: str,
    backend: str,
    resample_fn,
    csv_header: bool = True,
    source_path: str | Path | None = None,
    scaled_preview: dict | None = None,
    yellow_foot_z: float | None = None,
    pack_scene: bool = True,
    t_start: float | None = None,
    t_end: float | None = None,
    use_refined_object_poses: bool = False,
) -> Path:
    """Write a clip bundle and return the path to a ``.zip`` (or bare file if no scene).

    ``resample_fn`` is ``_resample_retargeted`` from
    :mod:`hhtools.application.export` to
    avoid a circular import at module load time.

    Robot ``root_z`` is baked with the same constant ``mesh_z_lift`` the browser
    applies during playback so external sims match ground / terrain / objects.

    When ``pack_scene`` is False (batch / offline), scene clips keep an uncompressed
    folder (``<stem>/<stem>.csv`` + terrain/object sidecars) instead of a ``.zip``.
    File contents match the Web export either way.

    ``t_start`` / ``t_end`` (seconds, retargeted timeline) optionally keep only a
    sub-clip; exported ``time`` restarts at 0.
    """
    import dataclasses

    retargeted, source_motion = apply_export_time_window(
        retargeted, source_motion, t_start=t_start, t_end=t_end,
    )

    from hhtools.core.grounding import FLIGHT_PRESERVED_META_KEY, is_meta_flag_true

    fmt = (fmt or "csv").lower()
    if fmt not in _SUPPORTED_EXPORT_FORMATS:
        expected = sorted(_SUPPORTED_EXPORT_FORMATS)
        raise ValueError(f"unsupported export format {fmt!r}; expected one of {expected}")
    raw_meta = getattr(retargeted, "meta", {}) or {}
    if fmt == "csv" and not csv_header and is_meta_flag_true(raw_meta, FLIGHT_PRESERVED_META_KEY):
        raise ValueError(
            "cannot export a flight_preserved trajectory as a headerless CSV "
            "(csv_header=False drops '# flight_preserved: True', causing reload "
            "playback to ground the clip); export with csv_header=True, fmt='pkl', or fmt='npz'"
        )

    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    stem = sanitize_export_stem(stem)
    has_scene = motion_has_scene(source_motion)

    orig_robot_frames = int(np.asarray(getattr(retargeted, "joint_q", np.zeros((0,)))).shape[0])
    joint_q, sample_rate = resample_fn(retargeted, fps)
    meta = dict(getattr(retargeted, "meta", {}) or {})
    joint_q, playback_lift = _bake_export_joint_q(
        model,
        retargeted,
        joint_q,
        source_motion,
        meta,
        scaled_preview=scaled_preview,
        yellow_foot_z=yellow_foot_z,
    )
    if abs(playback_lift) > 1e-12:
        meta["playback_mesh_z_lift"] = f"{playback_lift:.6f}"
    ret2 = dataclasses.replace(
        retargeted, joint_q=joint_q, sample_rate=sample_rate, meta=meta, ik_targets=None,
    )
    smpl_scale, z_offset, z_terrain = _resolve_export_scene_params(meta, source_motion)

    clip_dir = resolve_clip_export_dir(
        out_root, stem, source_path, has_scene=has_scene,
    )
    # Flat AMASS / LAFAN-style clips share one ``out_root`` (``clip_dir == out_root``).
    # Wiping ``clip_dir`` before each write would delete every prior CSV in a batch
    # export — only replace dedicated per-clip bundle directories, and only AFTER
    # pre-validating primary + sidecar destinations so rejected exports leave existing
    # bundles intact.
    flat_shared_dir = (
        not has_scene
        and clip_dir.resolve() == out_root.resolve()
    )

    csv_meta = {"retarget_backend": backend}
    if "playback_mesh_z_lift" in meta:
        csv_meta["playback_mesh_z_lift"] = meta["playback_mesh_z_lift"]
    if is_meta_flag_true(meta, FLIGHT_PRESERVED_META_KEY):
        csv_meta[FLIGHT_PRESERVED_META_KEY] = "True"
    if getattr(source_motion, "objects", None):
        has_refined = isinstance(meta.get("object_feedback"), dict) and isinstance(
            meta["object_feedback"].get("refined_object_poses"), dict
        )
        csv_meta["object_poses_source"] = (
            "refined" if (use_refined_object_poses and has_refined) else "raw"
        )
    if isinstance(meta.get("hand_retarget"), dict):
        hr_meta = meta["hand_retarget"]
        if hr_meta.get("status"):
            csv_meta["hand_retarget_status"] = str(hr_meta["status"])
        if hr_meta.get("requested_mode") or hr_meta.get("mode"):
            csv_meta["hand_retarget_mode"] = str(
                hr_meta.get("requested_mode") or hr_meta.get("mode")
            )

    primary_ext = fmt
    primary_path = ensure_export_path(out_root, clip_dir / f"{stem}.{primary_ext}")
    if primary_path.exists() and primary_path.is_dir():
        raise IsADirectoryError(
            f"primary export destination {primary_path} exists and is a directory"
        )
    source_mesh_files = [
        str(getattr(ob, "mesh_path", "") or "").strip()
        for ob in (getattr(source_motion, "objects", None) or ())
        if str(getattr(ob, "mesh_path", "") or "").strip()
    ]
    _validate_export_target_against_source(
        clip_dir,
        primary_path,
        source_path=source_path,
        source_dir=Path(source_path).expanduser().resolve().parent if source_path else None,
        extra_source_files=source_mesh_files,
        will_wipe_clip_dir=not flat_shared_dir,
    )
    primary_key = _export_path_key(primary_path)

    # Reserve primary artifact path before touching disk: if any object sidecar filename
    # would collide with ``primary_path`` (including case/Unicode aliases), assign a
    # non-colliding sidecar prefix upfront, then pre-validate all planned sidecars
    # against existing hard links / directories BEFORE cleaning ``clip_dir``.
    sidecar_prefix = ""
    raw_objects = list(getattr(source_motion, "objects", None) or [])
    if raw_objects:
        safe_obj_names = [
            "".join(c if c.isalnum() or c in "._-" else "_" for c in str(getattr(ob, "name", "")))
            for ob in raw_objects
        ]

        def _collides_primary(pfx: str) -> bool:
            return any(
                _export_path_key(clip_dir / f"{pfx}object_{idx}_{sname}.{primary_ext}")
                == primary_key
                for idx, sname in enumerate(safe_obj_names)
            )

        if _collides_primary(sidecar_prefix):
            sidecar_prefix = "track_"
            suffix_n = 1
            while _collides_primary(sidecar_prefix):
                sidecar_prefix = f"track_{suffix_n}_"
                suffix_n += 1

    planned_object_tracks: list[tuple[Path, dict]] = []
    if raw_objects:
        planned_object_tracks = _plan_object_tracks(
            clip_dir,
            ret2,
            source_motion,
            smpl_scale=smpl_scale,
            z_offset=z_offset,
            fmt=fmt,
            source_rate=float(retargeted.sample_rate),
            source_num_frames=orig_robot_frames or None,
            use_refined_object_poses=use_refined_object_poses,
            filename_prefix=sidecar_prefix,
            protected_paths=(primary_path,),
        )

    if flat_shared_dir:
        clip_dir.mkdir(parents=True, exist_ok=True)
    else:
        if clip_dir.exists() and clip_dir.is_dir():
            shutil.rmtree(clip_dir, ignore_errors=True)
        clip_dir.mkdir(parents=True, exist_ok=True)

    if fmt == "pkl":
        blob: dict[str, object] = {
            "hhtools_export": "retarget_v1",
            "format": "pkl",
            "retarget_backend": backend,
            "robot": _robot_pkl_blob(ret2, joint_q, sample_rate, meta),
            "objects": _object_track_blobs(
                ret2,
                source_motion,
                smpl_scale=smpl_scale,
                z_offset=z_offset,
                source_rate=float(retargeted.sample_rate),
                source_num_frames=orig_robot_frames or None,
                use_refined_object_poses=use_refined_object_poses,
            ),
            "object_poses_source": csv_meta.get("object_poses_source", "raw"),
        }
        terrain_robot = _scaled_terrain(source_motion, smpl_scale, z_terrain)
        if terrain_robot is not None:
            blob["terrain_data"] = terrain_robot.to_ms_terrain_data_dict()
        with open(primary_path, "wb") as f:
            pickle.dump(blob, f)
    elif fmt == "npz":
        object_blobs = _object_track_blobs(
            ret2,
            source_motion,
            smpl_scale=smpl_scale,
            z_offset=z_offset,
            source_rate=float(retargeted.sample_rate),
            source_num_frames=orig_robot_frames or None,
            use_refined_object_poses=use_refined_object_poses,
        )
        terrain_robot = _scaled_terrain(source_motion, smpl_scale, z_terrain)
        save_robot_npz(
            primary_path,
            ret2,
            joint_q,
            sample_rate,
            meta,
            backend=backend,
            robot_name=getattr(getattr(model, "preset", None), "name", None),
            object_blobs=object_blobs,
            terrain_robot=terrain_robot,
            object_poses_source=csv_meta.get("object_poses_source") if raw_objects else None,
        )
    else:
        from hhtools.io.robot_csv import save_robot_csv

        save_robot_csv(
            primary_path,
            robot=model,
            joint_q=joint_q,
            sample_rate=sample_rate,
            meta=csv_meta,
            include_header=csv_header,
        )

    object_tracks: list[str] = []
    if raw_objects:
        object_tracks = _write_planned_object_tracks(
            clip_dir,
            planned_object_tracks,
            fmt=fmt,
            csv_header=csv_header,
            protected_paths=(primary_path,),
        )

    mesh_names: list[str] = []
    if has_scene:
        mesh_names = _copy_scene_meshes(
            clip_dir, source_motion, stem, smpl_scale=smpl_scale, z_terrain=z_terrain,
        )

    if not has_scene:
        return primary_path

    if not pack_scene:
        _log.info(
            "export folder %s (meshes=%s, object_tracks=%s)",
            clip_dir,
            mesh_names,
            object_tracks,
        )
        return clip_dir

    # ``make_archive(out_root/stem, root_dir=clip_dir)`` hangs when
    # ``clip_dir == out_root`` (batch upload layout: ``out/sub10/sub10/``):
    # the ``.zip`` is created *inside* the tree being walked and gets re-
    # included.  ``zip_directory`` always writes the archive beside ``clip_dir``.
    zip_path = ensure_export_path(out_root, zip_directory(clip_dir, stem))
    shutil.rmtree(clip_dir, ignore_errors=True)
    _log.info(
        "export bundle %s (meshes=%s, object_tracks=%s)",
        zip_path.name,
        mesh_names,
        object_tracks,
    )
    return zip_path


def zip_directory(
    src_dir: Path,
    zip_stem: str,
    *,
    compress: bool = False,
) -> Path:
    """Zip ``src_dir`` contents to ``zip_stem``.zip`` next to it.

    Batch exports default to ``compress=False`` (``ZIP_STORED``): CSV/PKL are
    already mostly unique floats; DEFLATE buys little and costs a lot on large
    trees (43×3000-frame clips).
    """
    import zipfile

    src_dir = Path(src_dir)
    archive_root = src_dir.parent
    ensure_export_path(archive_root, src_dir)
    zip_stem = sanitize_export_stem(zip_stem)
    archive_path = ensure_export_path(archive_root, archive_root / f"{zip_stem}.zip")
    if archive_path.exists():
        archive_path.unlink()
    compression = zipfile.ZIP_DEFLATED if compress else zipfile.ZIP_STORED
    kwargs: dict = {"compression": compression}
    if compress:
        kwargs["compresslevel"] = 3
    members = sorted(src_dir.rglob("*"))
    for path in members:
        if path.is_symlink():
            raise ValueError(f"export bundle contains a symlink: {path}")
        if path.is_file():
            ensure_export_path(src_dir, path)
    with zipfile.ZipFile(archive_path, "w", **kwargs) as zf:
        for path in members:
            if path.is_file():
                zf.write(path, path.relative_to(src_dir).as_posix())
    return archive_path
