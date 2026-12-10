# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""Load terrain / interaction-object scenes from hhtools robot-export folders."""

from __future__ import annotations

import csv
import io
import json
import logging
import re
import struct
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

_log = logging.getLogger(__name__)

TerrainLoader = Callable[[Path], Any]


def _parse_comment_meta(path: Path) -> dict[str, str]:
    """Parse ``# key: value`` comment headers from text robot trajectory files.

    Binary exports (``.pkl`` / ``.npz``) carry metadata inside the archive, not
    as UTF-8 comment lines — skip them instead of failing decode.
    """
    meta: dict[str, str] = {}
    if path.suffix.lower() not in (".csv", ".txt"):
        return meta
    try:
        with path.open(encoding="utf-8") as fp:
            for line in fp:
                s = line.strip()
                if not s:
                    continue
                if not s.startswith("#"):
                    break
                body = s.lstrip("#").strip()
                if ":" in body:
                    k, _, v = body.partition(":")
                    meta[k.strip()] = v.strip()
    except (OSError, UnicodeDecodeError):
        pass
    return meta


def _glb_has_external_uris(raw_bytes: bytes) -> bool:
    """True if a binary GLB declares any external (non-embedded / non-data:) buffer or image URI."""
    if len(raw_bytes) < 20 or raw_bytes[:4] != b"glTF":
        return True
    chunk_len, chunk_type = struct.unpack_from("<II", raw_bytes, 12)
    if chunk_type != 0x4E4F534A or 20 + chunk_len > len(raw_bytes):
        return True
    try:
        doc = json.loads(raw_bytes[20 : 20 + chunk_len].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return True
    if not isinstance(doc, dict):
        return True
    for section in ("buffers", "images"):
        for item in doc.get(section, ()) or ():
            if not isinstance(item, Mapping):
                continue
            uri = str(item.get("uri") or "").strip()
            if uri and not uri.startswith("data:"):
                return True
    return False


def _load_confined_trimesh(mesh_path: Path) -> Any:
    """Load a mesh strictly from in-memory bytes with ``resolver=None`` (zero external I/O)."""
    import trimesh

    path = Path(mesh_path)
    raw = path.read_bytes()
    ext = path.suffix.lower().lstrip(".")
    if ext == "glb" and _glb_has_external_uris(raw):
        raise ValueError(f"GLB mesh {path.name!r} references external URI resources")
    return trimesh.load(
        io.BytesIO(raw),
        file_type=ext,
        resolver=None,
        force="mesh",
        process=False,
        skip_materials=True,
    )


def _mesh_bbox_extents(mesh_path: Path) -> np.ndarray:
    """Full-side bounding-box dimensions of a mesh, or zeros if unreadable."""
    try:
        loaded = _load_confined_trimesh(mesh_path)
        verts = np.asarray(getattr(loaded, "vertices", np.zeros((0, 3))), dtype=np.float64)
        if verts.size == 0:
            return np.zeros(3, dtype=np.float32)
        return (verts.max(axis=0) - verts.min(axis=0)).astype(np.float32)
    except Exception:  # noqa: BLE001
        return np.zeros(3, dtype=np.float32)


def _row_looks_numeric(cells: list[str]) -> bool:
    if len(cells) < 8:
        return False
    try:
        float(cells[0])
        float(cells[7])
        return True
    except ValueError:
        return False


def _looks_like_object_header(cells: list[str]) -> bool:
    if not cells:
        return False
    first = cells[0].strip().lower()
    if first == "time":
        return True
    return any(c.strip().lower() in ("pos_x", "quat_x", "quat_w") for c in cells)


def _object_display_name_from_stem(stem: str) -> str:
    """``[track_[n_]]object_0_Box_H_1`` → ``Box_H_1``; otherwise the stem itself."""
    name = str(stem)
    if name.startswith("track_"):
        rest = name[len("track_") :]
        if rest.startswith("object_"):
            name = rest
        else:
            head, sep, tail = rest.partition("_")
            if sep and head.isdigit() and tail.startswith("object_"):
                name = tail
    if name.startswith("object_") and name.count("_") >= 2:
        return name.split("_", 2)[2]
    return name


_TRACK_OBJECT_STEM_RE = re.compile(r"^track_(?:\d+_)?object_\d+_", re.IGNORECASE)


def _is_object_track_stem(stem: str) -> bool:
    low = stem.lower()
    if low.startswith("object_"):
        return True
    return bool(_TRACK_OBJECT_STEM_RE.match(stem))


def _iter_object_track_paths(
    clip_dir: Path,
    *,
    exclude_path: Path | None = None,
) -> list[Path]:
    """Enumerate object sidecar tracks (CSV and pickle-free NPZ), excluding the primary clip."""
    import os

    clip_dir = Path(clip_dir)
    if not clip_dir.is_dir():
        return []
    excl_resolved = Path(exclude_path).resolve() if exclude_path is not None else None
    patterns = (
        "object_*.csv",
        "track_*object_*.csv",
        "object_*.npz",
        "track_*object_*.npz",
    )
    by_stem: dict[str, Path] = {}
    for pat in patterns:
        for p in sorted(clip_dir.glob(pat)):
            if not p.is_file() or not _is_object_track_stem(p.stem):
                continue
            if excl_resolved is not None:
                try:
                    if p.resolve() == excl_resolved or (
                        excl_resolved.exists() and os.path.samefile(p, excl_resolved)
                    ):
                        continue
                except OSError:
                    pass
            # If both .csv and .npz exist for the same stem, keep the first (CSV).
            key = p.stem.casefold()
            if key not in by_stem:
                by_stem[key] = p
    return sorted(by_stem.values(), key=lambda x: x.name)


def _load_object_track_npz(path: Path) -> dict[str, Any] | None:
    """Parse pickle-free ``object_<i>_<name>.npz`` (ignoring primary robot trajectories)."""
    try:
        with np.load(path, allow_pickle=False) as data:
            keys = set(data.files)
            # Never confuse a primary robot trajectory named ``object_0_<name>.npz`` with a track.
            if "joint_q" in keys or "hhtools_export" in keys or "positions" not in keys:
                return None
            positions = np.asarray(data["positions"], dtype=np.float32)
            if positions.ndim != 2 or positions.shape[1] != 3 or positions.shape[0] == 0:
                return None
            if "quaternions_xyzw" in keys:
                quats = np.asarray(data["quaternions_xyzw"], dtype=np.float32)
            elif "quaternions" in keys:
                raw_q = np.asarray(data["quaternions"], dtype=np.float32)
                qfmt = (
                    str(np.asarray(data["quat_format"]).reshape(-1)[0]).strip().lower()
                    if "quat_format" in keys
                    else "wxyz"
                )
                if qfmt == "wxyz":
                    quats = np.empty_like(raw_q)
                    quats[..., :3] = raw_q[..., 1:]
                    quats[..., 3] = raw_q[..., 0]
                else:
                    quats = raw_q
            else:
                return None
            if quats.shape != (positions.shape[0], 4):
                return None
            mesh_filename = (
                str(np.asarray(data["mesh_filename"]).reshape(-1)[0]).strip()
                if "mesh_filename" in keys
                else ""
            )
            fps = (
                float(np.asarray(data["sample_rate"]).reshape(-1)[0])
                if "sample_rate" in keys
                else 30.0
            )
            raw_name = (
                str(np.asarray(data["name"]).reshape(-1)[0]).strip() if "name" in keys else ""
            )
            extents = (
                np.asarray(data["extents"], dtype=np.float32).reshape(3)
                if "extents" in keys
                else None
            )
            times = (
                np.asarray(data["times"], dtype=np.float64).reshape(-1)
                if "times" in keys
                else (
                    np.asarray(data["timestamps"], dtype=np.float64).reshape(-1)
                    if "timestamps" in keys
                    else None
                )
            )
    except Exception as exc:  # noqa: BLE001
        _log.warning("failed reading object NPZ track %s: %s", path, exc)
        return None

    meta = {"mesh_filename": mesh_filename} if mesh_filename else {}
    mesh_path = resolve_object_mesh_path(path, meta)
    if extents is None:
        extents = (
            _mesh_bbox_extents(mesh_path)
            if mesh_path is not None
            else np.zeros(3, dtype=np.float32)
        )
    name = raw_name or _object_display_name_from_stem(path.stem)
    return {
        "name": str(name),
        "positions": positions,
        "quaternions": quats,
        "extents": extents,
        "mesh_path": str(mesh_path) if mesh_path and mesh_path.is_file() else "",
        "framerate": fps,
        "times": times,
        "scale": 1.0,
    }


def _load_object_track(path: Path) -> dict[str, Any] | None:
    """Dispatch object-track sidecar loading across CSV and pickle-free NPZ."""
    suf = Path(path).suffix.lower()
    if suf == ".npz":
        return _load_object_track_npz(path)
    if suf == ".csv":
        return _load_object_track_csv(path)
    return None


# Single-file self-contained mesh formats only (excludes multi-file .gltf / .dae which
# reference external buffer/texture URIs and emit unreserved sibling .bin files on export).
_ALLOWED_OBJECT_MESH_EXTS: frozenset[str] = frozenset({".obj", ".stl", ".ply", ".glb", ".off"})


def _is_confined_mesh_file(folder: Path, candidate: Path) -> bool:
    """True iff ``candidate`` is a self-contained real mesh file strictly inside ``folder``."""
    try:
        root = folder.resolve()
        resolved = candidate.resolve()
        if not resolved.is_file():
            return False
        ext = resolved.suffix.lower()
        if ext not in _ALLOWED_OBJECT_MESH_EXTS:
            return False
        if not resolved.is_relative_to(root):
            return False
        return not (ext == ".glb" and _glb_has_external_uris(resolved.read_bytes()))
    except OSError:
        return False


def resolve_object_mesh_path(csv_path: Path, meta: dict[str, str] | None = None) -> Path | None:
    """Locate the object mesh next to an ``object_*.{csv|npz}`` track inside the clip folder.

    Rejects path traversal, symlinks escaping the bundle folder, and non-mesh extensions.
    """
    folder = Path(csv_path).parent.resolve()
    meta = meta or {}
    mesh_name = str(meta.get("mesh_filename") or "").strip()
    if (
        mesh_name
        and "/" not in mesh_name
        and "\\" not in mesh_name
        and mesh_name not in {".", ".."}
        and Path(mesh_name).name == mesh_name
    ):
        cand = folder / mesh_name
        if _is_confined_mesh_file(folder, cand):
            return cand.resolve()

    display = _object_display_name_from_stem(Path(csv_path).stem)
    preferred = [
        folder / f"{display}.obj",
        folder / f"{display}_cleaned_simplified.obj",
        folder / f"{Path(csv_path).stem}.obj",
    ]
    for cand in preferred:
        if _is_confined_mesh_file(folder, cand):
            return cand.resolve()

    for cand in sorted(folder.glob("*_cleaned_simplified.obj")):
        if _is_confined_mesh_file(folder, cand):
            return cand.resolve()

    objs = [
        p.resolve()
        for p in sorted(folder.glob("*.obj"))
        if "_terrain" not in p.name.lower() and _is_confined_mesh_file(folder, p)
    ]
    if len(objs) == 1:
        return objs[0]
    display_l = display.lower()
    for p in objs:
        stem_l = p.stem.lower()
        if display_l and (display_l in stem_l or stem_l in display_l):
            return p
    return None


def _load_object_track_csv(path: Path) -> dict[str, Any] | None:
    """Parse ``object_<i>_<name>.csv`` (robot-frame pose; geometry from mesh).

    Supports both headered exports and headerless ``time,pos,quat`` rows (the
    default when ``csv_header=0``).  ``ext_*`` columns are optional.
    """
    meta = _parse_comment_meta(path)
    meta_keys_low = {k.strip().lower() for k in meta}
    # Never misparse a primary robot trajectory CSV as an object track.
    if meta_keys_low & {"robot", "source_robot", "retarget_backend"}:
        return None
    header: list[str] | None = None
    rows: list[list[str]] = []
    try:
        with path.open(encoding="utf-8") as fp:
            reader = csv.reader(fp)
            for raw in reader:
                if not raw:
                    continue
                if raw[0].startswith("#"):
                    continue
                if header is None:
                    if _looks_like_object_header(raw):
                        header = [c.strip() for c in raw]
                        continue
                    if _row_looks_numeric(raw):
                        header = []
                        rows.append(list(raw))
                        continue
                    header = [c.strip() for c in raw]
                    continue
                rows.append(list(raw))
    except (OSError, UnicodeDecodeError, csv.Error):
        return None
    if header is None or not rows:
        return None
    header_low = {h.lower() for h in header}
    if "root_x" in header_low or any(h.startswith("dof_") for h in header_low):
        return None
    try:
        arr = np.asarray(rows, dtype=np.float64)
    except ValueError:
        return None
    if arr.ndim != 2 or arr.shape[1] < 8 or (not header and arr.shape[1] > 11):
        return None
    ncols = int(arr.shape[1])
    col = {name: i for i, name in enumerate(header)} if header else {}

    def _cols(names: tuple[str, ...], fallback: tuple[int, ...]) -> list[int]:
        if header and all(n in col for n in names):
            return [col[n] for n in names]
        return list(fallback)

    t_i = col.get("time", 0)
    pos_i = _cols(("pos_x", "pos_y", "pos_z"), (1, 2, 3))
    quat_i = _cols(("quat_x", "quat_y", "quat_z", "quat_w"), (4, 5, 6, 7))
    if t_i >= ncols or any(i >= ncols for i in (*pos_i, *quat_i)):
        return None
    times = arr[:, t_i]
    positions = arr[:, pos_i].astype(np.float32)
    quats = arr[:, quat_i].astype(np.float32)  # xyzw
    if not (
        np.all(np.isfinite(times)) and np.all(np.isfinite(positions)) and np.all(np.isfinite(quats))
    ):
        return None

    if times.shape[0] > 1:
        dt = float(times[1] - times[0])
        if not np.isfinite(dt):
            return None
        fps = float(1.0 / max(dt, 1e-6))
    else:
        raw_sr = str(meta.get("sample_rate") or "").strip()
        if not raw_sr:
            fps = 30.0
        else:
            try:
                fps = float(raw_sr)
            except ValueError:
                return None
            if not np.isfinite(fps) or fps <= 0.0:
                return None
    mesh_path = resolve_object_mesh_path(path, meta)

    ext_cols = ("ext_x", "ext_y", "ext_z")
    if all(n in col for n in ext_cols):
        ext_idx = [col[n] for n in ext_cols]
        if any(i >= ncols for i in ext_idx):
            return None
        extents = arr[0, ext_idx].astype(np.float32)
        if not np.all(np.isfinite(extents)):
            return None
    elif mesh_path is not None:
        extents = _mesh_bbox_extents(mesh_path)
    else:
        extents = np.zeros(3, dtype=np.float32)

    name = meta.get("object") or path.stem
    if name.startswith("object_") and name.count("_") >= 2:
        name = name.split("_", 2)[2]
    return {
        "name": str(name),
        "positions": positions,
        "quaternions": quats,
        "extents": extents,
        "mesh_path": str(mesh_path) if mesh_path and mesh_path.is_file() else "",
        "framerate": fps,
        "times": times.astype(np.float64),
        "scale": 1.0,
    }


def _downsample_scene_frames(num_frames: int, max_frames: int = 600) -> np.ndarray:
    from hhtools.io.scene_serialize import _downsample_indices

    return _downsample_indices(num_frames, max_frames)


def _serialize_object_for_web(
    ob: dict[str, Any],
    idx: np.ndarray,
    *,
    source_index: int,
) -> dict[str, Any]:
    pos = np.asarray(ob["positions"], dtype=np.float32)[idx]
    quat = np.asarray(ob["quaternions"], dtype=np.float32)[idx]
    return {
        "name": ob["name"],
        "extents": np.asarray(ob["extents"], dtype=np.float32).tolist(),
        "has_mesh": bool(ob.get("mesh_path")),
        "mesh_file": Path(str(ob.get("mesh_path") or "")).name,
        "scale": float(ob.get("scale", 1.0)),
        "color": [106, 159, 212],
        "opacity": 0.82,
        "positions": np.round(pos, 4).tolist(),
        "quaternions": np.round(quat, 5).tolist(),
        "source_index": source_index,
    }


def load_r2r_clip_scene(
    clip_dir: Path,
    *,
    profile: str,
    robot_path: Path,
    num_frames: int,
    framerate: float,
    terrain_loader: TerrainLoader,
) -> dict[str, Any] | None:
    """Build a ``scaled_scene`` payload from an hhtools robot-export clip folder.

    Terrain / object meshes and tracks are already in the **source robot**
    retarget frame (as written by :mod:`hhtools.io.export_bundle`).
    """
    from hhtools.io.scene_serialize import _serialize_terrain

    clip_dir = Path(clip_dir).resolve()
    prof = (profile or "mimic").strip().lower()
    payload: dict[str, Any] = {
        "scale_ratio": 1.0,
        "objects": [],
        "terrain": None,
        "framerate": float(framerate),
        "clip_dir": str(clip_dir),
    }

    stem = robot_path.stem
    terrain_obj = clip_dir / f"{stem}_terrain.obj"
    if not terrain_obj.is_file():
        hits = sorted(clip_dir.glob("*_terrain.obj"))
        terrain_obj = hits[0] if hits else None

    if prof in ("meshmimic", "auto") and terrain_obj is not None:
        try:
            hf = terrain_loader(terrain_obj)
            payload["terrain"] = _serialize_terrain(hf)
        except Exception as err:  # noqa: BLE001
            _log.warning("r2r terrain load failed for %s: %s", terrain_obj, err)

    if prof in ("intermimic", "auto"):
        obj_paths = _iter_object_track_paths(clip_dir, exclude_path=robot_path)
        for i, op in enumerate(obj_paths):
            ob = _load_object_track(op)
            if ob is None:
                continue
            n = int(ob["positions"].shape[0])
            ob_idx = _downsample_scene_frames(n)
            payload["objects"].append(
                _serialize_object_for_web(ob, ob_idx, source_index=i),
            )

    if payload["terrain"] is None and not payload["objects"]:
        return None
    return payload


def compute_r2r_target_scaled_scene(
    motion,
    *,
    scale_ratio: float,
    terrain_loader: TerrainLoader,
    clip_dir: Path,
    profile: str,
    robot_path: Path,
    num_frames: int,
    framerate: float,
    retargeted_meta: Mapping[str, Any] | None = None,
    use_refined_object_poses: bool = False,
) -> dict[str, Any] | None:
    """Scale source-robot terrain/objects for target-robot web preview.

    Uses the same uniform ``ratio`` and floor normalization as the R2R scene
    solvers and :func:`~hhtools.io.r2r_export_bundle.write_r2r_export_bundle`.
    When ``use_refined_object_poses`` is True and ``retargeted_meta`` carries
    ``object_feedback.refined_object_poses``, substitutes those solver-refined
    target-frame tracks.
    """

    from hhtools.core.grounding import resolve_r2r_scene_scale, resolve_r2r_scene_z_offsets
    from hhtools.io.scene_serialize import _serialize_terrain

    scene_motion = attach_r2r_clip_scene_to_motion(
        motion,
        clip_dir,
        profile=profile,
        robot_path=robot_path,
        terrain_loader=terrain_loader,
    )
    if scene_motion.terrain is None and not scene_motion.objects:
        return None

    ratio = resolve_r2r_scene_scale(scale_ratio, retargeted_meta)
    z_min, z_terrain = resolve_r2r_scene_z_offsets(scene_motion, retargeted_meta)
    idx = _downsample_scene_frames(int(num_frames))
    fb = retargeted_meta.get("object_feedback") if isinstance(retargeted_meta, Mapping) else None
    refined_track = (
        fb.get("refined_object_poses")
        if (use_refined_object_poses and isinstance(fb, Mapping))
        else None
    )
    ref_pos_all: np.ndarray | None = None
    ref_quat_all: np.ndarray | None = None
    if (
        isinstance(refined_track, Mapping)
        and "positions" in refined_track
        and "quaternions_xyzw" in refined_track
    ):
        cand_p = np.asarray(refined_track["positions"], dtype=np.float32)
        cand_q = np.asarray(refined_track["quaternions_xyzw"], dtype=np.float32)
        if cand_p.ndim == 3 and cand_q.ndim == 3 and cand_p.shape[:2] == cand_q.shape[:2]:
            ref_pos_all = cand_p
            ref_quat_all = cand_q

    refined_count = 0
    payload: dict[str, Any] = {
        "scale_ratio": round(ratio, 5),
        "objects": [],
        "terrain": None,
        "framerate": float(framerate),
        "clip_dir": str(Path(clip_dir).resolve()),
    }

    for i, ob in enumerate(scene_motion.objects):
        if ref_pos_all is not None and ref_quat_all is not None and i < ref_pos_all.shape[1]:
            pos, quat = _align_track_frames(
                ref_pos_all[:, i].copy(),
                ref_quat_all[:, i].copy(),
                int(num_frames),
            )
            refined_count += 1
        else:
            ob_pos = np.asarray(ob.positions, dtype=np.float32).copy()
            if z_min != 0.0:
                ob_pos[:, 2] -= np.float32(z_min)
            ob_pos *= np.float32(ratio)
            pos, quat = _align_track_frames(
                ob_pos,
                np.asarray(ob.quaternions, dtype=np.float32),
                int(num_frames),
            )
        scaled = {
            "name": ob.name,
            "positions": pos,
            "quaternions": quat,
            "extents": np.asarray(ob.extents, dtype=np.float32) * np.float32(ratio),
            "mesh_path": ob.mesh_path,
            "scale": float(ob.scale) * ratio,
        }
        payload["objects"].append(
            _serialize_object_for_web(scaled, idx, source_index=i),
        )
    if scene_motion.objects:
        if refined_count == len(scene_motion.objects):
            payload["object_poses_source"] = "refined"
        elif refined_count > 0:
            payload["object_poses_source"] = "mixed"
        else:
            payload["object_poses_source"] = "raw"

    if scene_motion.terrain is not None:
        payload["terrain"] = _serialize_terrain(
            scene_motion.terrain.scaled(ratio, z_offset=z_terrain)
        )

    return payload


def _align_track_frames(
    positions: np.ndarray,
    quaternions: np.ndarray,
    num_frames: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Trim or hold-last-frame so object tracks match ``motion.num_frames``."""
    n = int(positions.shape[0])
    if n == num_frames:
        return positions, quaternions
    if n > num_frames:
        return positions[:num_frames], quaternions[:num_frames]
    if n == 0:
        return (
            np.zeros((num_frames, 3), dtype=np.float32),
            np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (num_frames, 1)),
        )
    last_p = positions[-1:]
    last_q = quaternions[-1:]
    pad = num_frames - n
    return (
        np.concatenate([positions, np.repeat(last_p, pad, axis=0)], axis=0),
        np.concatenate([quaternions, np.repeat(last_q, pad, axis=0)], axis=0),
    )


def attach_r2r_clip_scene_to_motion(
    motion,
    clip_dir: Path,
    *,
    profile: str,
    robot_path: Path,
    terrain_loader: TerrainLoader,
):
    """Attach full-resolution terrain / objects for Interaction-Mesh retarget.

    Web preview uses downsampled ``load_r2r_clip_scene``; the MPC backend needs
    per-frame tracks aligned to ``motion.num_frames``.
    """
    from dataclasses import replace

    from hhtools.core.scene import SceneObject

    clip_dir = Path(clip_dir).resolve()
    robot_path = Path(robot_path).resolve()
    prof = (profile or "mimic").strip().lower()
    num_frames = int(motion.num_frames)
    terrain = None
    objects: list[SceneObject] = []

    stem = robot_path.stem
    terrain_obj = clip_dir / f"{stem}_terrain.obj"
    if not terrain_obj.is_file():
        hits = sorted(clip_dir.glob("*_terrain.obj"))
        terrain_obj = hits[0] if hits else None

    if prof in ("meshmimic", "auto") and terrain_obj is not None:
        try:
            terrain = terrain_loader(terrain_obj)
        except Exception as err:  # noqa: BLE001
            _log.warning("r2r terrain attach failed for %s: %s", terrain_obj, err)

    if prof in ("intermimic", "auto"):
        for op in _iter_object_track_paths(clip_dir, exclude_path=robot_path):
            ob = _load_object_track(op)
            if ob is None:
                continue
            pos, quat = _align_track_frames(
                np.asarray(ob["positions"], dtype=np.float32),
                np.asarray(ob["quaternions"], dtype=np.float32),
                num_frames,
            )
            mesh_path = str(ob.get("mesh_path") or "")
            objects.append(
                SceneObject(
                    name=str(ob["name"]),
                    positions=pos,
                    quaternions=quat,
                    extents=np.asarray(ob["extents"], dtype=np.float32),
                    mesh_path=mesh_path,
                    scale=float(ob.get("scale", 1.0)),
                ),
            )

    if terrain is None and not objects:
        return motion
    return replace(motion, terrain=terrain, objects=objects)
