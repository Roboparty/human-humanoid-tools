# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""R2R export bundles — mirror :mod:`hhtools.io.export_bundle` for robot-export clips.

Source clips already carry robot-frame terrain / object sidecars from the
human→robot export step.  R2R batch re-targets the robot trajectory onto a new
robot and re-scales scene assets with the same uniform ratio used for the yellow
overlay / IK scaler.
"""

from __future__ import annotations

import logging
import os
import pickle
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from hhtools.core.grounding import (
    FLIGHT_PRESERVED_META_KEY,
    SOLE_GROUNDED_META_KEY,
    is_meta_flag_true,
    resolve_r2r_scene_scale,
    resolve_r2r_scene_z_offsets,
)
from hhtools.io.export_bundle import (
    _SUPPORTED_EXPORT_FORMATS,
    _bake_export_joint_q,
    _export_path_key,
    _robot_pkl_blob,
    _save_object_track_csv,
    _save_object_track_npz,
    _validate_export_target_against_source,
    ensure_export_path,
    resolve_clip_export_dir,
    resolve_export_frame_window,
    sanitize_export_stem,
    save_robot_npz,
)

_log = logging.getLogger(__name__)
_R2R_DEFAULT_UPLOAD_PROFILE = "mimic"


def resolve_r2r_source_robot_path(entry: Mapping[str, Any]) -> Path | None:
    """Return the source robot trajectory file path from ``source_path`` or upload fallback."""
    source_path = str(entry.get("source_path") or "").strip()
    if source_path:
        return Path(source_path).expanduser().resolve()
    upload_drop = str(entry.get("upload_drop") or "").strip()
    sequence_id = str(entry.get("sequence_id") or "").strip()
    if upload_drop and sequence_id:
        return (Path(upload_drop).expanduser().resolve() / sequence_id).resolve()
    return None


def resolve_r2r_source_clip_dir(entry: dict[str, Any]) -> Path | None:
    """Return the folder that holds the source robot traj + scene sidecars."""
    clip_dir = str(entry.get("clip_dir") or "").strip()
    if clip_dir:
        path = Path(clip_dir).expanduser().resolve()
        if path.is_dir():
            return path

    source_path = str(entry.get("source_path") or "").strip()
    if source_path:
        path = Path(source_path).expanduser().resolve().parent
        if path.is_dir():
            return path

    upload_drop = str(entry.get("upload_drop") or "").strip()
    sequence_id = str(entry.get("sequence_id") or "").strip()
    if upload_drop and sequence_id:
        path = (Path(upload_drop).expanduser().resolve() / sequence_id).parent
        if path.is_dir():
            return path
    return None


def clip_has_export_scene(clip_dir: Path, *, stem: str, profile: str = "") -> bool:
    clip_dir = Path(clip_dir)
    prof = (profile or "").strip().lower()
    if (prof == "meshmimic" or any(clip_dir.glob("*_terrain.obj"))) and (
        (clip_dir / f"{stem}_terrain.obj").is_file() or any(clip_dir.glob("*_terrain.obj"))
    ):
        return True
    # Web robot-export: ``object_*.csv`` / ``object_*.npz`` + plain ``.obj`` (not only OMOMO
    # ``*_cleaned_simplified.obj``).
    from hhtools.io.r2r_scene import _iter_object_track_paths, _load_object_track

    for op in _iter_object_track_paths(clip_dir):
        if _load_object_track(op) is not None:
            return True
    if any(clip_dir.glob("*_cleaned_simplified.obj")):
        return True
    if prof == "intermimic":
        return any(p.is_file() and "_terrain" not in p.name.lower() for p in clip_dir.glob("*.obj"))
    return False


def r2r_entry_has_scene(
    entry: Mapping[str, Any] | None,
    *,
    source_motion: Any = None,
    stem: str = "",
    profile: str = "",
    fallback_dir: Path | None = None,
) -> bool:
    """Unified scene-presence predicate shared by R2R web preview, agent preview, and export."""
    from hhtools.core.anatomy import motion_has_interaction_scene

    if source_motion is not None and motion_has_interaction_scene(source_motion):
        return True
    e = dict(entry) if isinstance(entry, Mapping) else {}
    if bool(e.get("has_scene")):
        return True
    clip_dir = resolve_r2r_source_clip_dir(e)
    if clip_dir is None and fallback_dir is not None:
        cand = Path(fallback_dir)
        if cand.is_dir():
            clip_dir = cand
    if clip_dir is None:
        return False
    eff_stem = sanitize_export_stem(stem or str(e.get("stem") or "r2r"))
    eff_profile = str(profile or e.get("upload_profile") or _R2R_DEFAULT_UPLOAD_PROFILE)
    return clip_has_export_scene(clip_dir, stem=eff_stem, profile=eff_profile)


def _terrain_src_path(clip_dir: Path, stem: str) -> Path | None:
    clip_dir = Path(clip_dir)
    cand = clip_dir / f"{stem}_terrain.obj"
    if cand.is_file():
        return cand
    hits = sorted(clip_dir.glob("*_terrain.obj"))
    return hits[0] if hits else None


def _export_scaled_terrain_obj(
    src: Path,
    dst: Path,
    ratio: float,
    *,
    z_offset: float = 0.0,
) -> bool:
    try:
        from hhtools.io.r2r_scene import _load_confined_trimesh

        loaded = _load_confined_trimesh(src)
        verts = np.asarray(loaded.vertices, dtype=np.float64)
        if verts.size == 0:
            return False
        verts = verts.copy()
        if z_offset != 0.0:
            verts[:, 2] -= float(z_offset)
        loaded.vertices = (verts * float(ratio)).astype(np.float32)
        dst.parent.mkdir(parents=True, exist_ok=True)
        loaded.export(str(dst))
        return True
    except Exception as exc:  # noqa: BLE001
        _log.warning("r2r terrain rescale failed %s → %s: %s", src, dst, exc)
        return False


def _export_scaled_object_mesh(src: Path, dst: Path, ratio: float) -> bool:
    try:
        import trimesh

        from hhtools.io.r2r_scene import _load_confined_trimesh

        loaded = _load_confined_trimesh(src)
        verts = np.asarray(loaded.vertices, dtype=np.float64)
        faces = np.asarray(getattr(loaded, "faces", np.zeros((0, 3))), dtype=np.int64)
        if verts.size == 0 or faces.size == 0:
            return False
        centroid = verts.mean(axis=0)
        if float(np.max(np.abs(centroid))) > 1e-2:
            verts = (verts - centroid) * float(ratio)
        else:
            verts = verts * float(ratio)
        mesh = trimesh.Trimesh(vertices=verts.astype(np.float32), faces=faces, process=False)
        dst.parent.mkdir(parents=True, exist_ok=True)
        mesh.export(str(dst))
        return True
    except Exception as exc:  # noqa: BLE001
        _log.warning("r2r object mesh rescale failed %s → %s: %s", src, dst, exc)
        return False


def _time_align_r2r_object_track(
    positions: np.ndarray,
    quat_xyzw: np.ndarray,
    *,
    ob_fps: float,
    orig_sample_rate: float,
    orig_num_frames: int | None,
    dst_sample_rate: float,
    dst_num_frames: int,
    t_start: float | None = None,
    t_end: float | None = None,
    ob_times: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample an R2R object track directly at the retained exported robot timestamps.

    Sampling on the object's continuous native timeline before discarding interpolation
    neighbors guarantees exact alignment even when robot and object native framerates
    differ (e.g. 30 Hz robot + 10 Hz object with sub-frame ``t_start`` or 1-frame window).
    """
    from scipy.spatial.transform import Rotation, Slerp

    from hhtools.io.r2r_scene import _align_track_frames

    pos = np.asarray(positions, dtype=np.float64)
    quat = np.asarray(quat_xyzw, dtype=np.float64)
    n_src = int(pos.shape[0])
    n_dst = int(dst_num_frames)
    if n_src <= 0 or n_dst <= 0:
        return _align_track_frames(pos.astype(np.float32), quat.astype(np.float32), n_dst)

    if n_src == 1:
        return (
            np.repeat(pos[:1], n_dst, axis=0).astype(np.float32),
            np.repeat(quat[:1], n_dst, axis=0).astype(np.float32),
        )

    dst_rate = (
        float(dst_sample_rate) if np.isfinite(dst_sample_rate) and dst_sample_rate > 0 else 30.0
    )
    ref_rate = (
        float(orig_sample_rate)
        if np.isfinite(orig_sample_rate) and orig_sample_rate > 0.0
        else dst_rate
    )
    src_rate = float(ob_fps) if np.isfinite(ob_fps) and ob_fps > 0.0 else ref_rate

    # Compute exact original-timeline timestamps of the retained exported robot frames,
    # matching apply_export_time_window + resample_joint_q.
    if orig_num_frames and int(orig_num_frames) > 0:
        if t_start is not None or t_end is not None:
            i0, i1 = resolve_export_frame_window(int(orig_num_frames), ref_rate, t_start, t_end)
        else:
            i0, i1 = 0, int(orig_num_frames)
        t0 = float(i0) / ref_rate
        f_win = max(1, int(i1 - i0))
        dur = float(f_win - 1) / ref_rate
        if n_dst == 1 or f_win == 1:
            t_eval = np.full(n_dst, t0, dtype=np.float64)
        else:
            t_eval = t0 + np.linspace(0.0, dur, n_dst)
    else:
        t0 = max(0.0, float(t_start)) if t_start is not None else 0.0
        t_eval = t0 + np.arange(n_dst, dtype=np.float64) / dst_rate

    t_obj: np.ndarray | None = None
    if ob_times is not None:
        raw_t = np.asarray(ob_times, dtype=np.float64).reshape(-1)
        if raw_t.shape[0] == n_src and np.all(np.isfinite(raw_t)) and np.all(np.diff(raw_t) > 0.0):
            t_obj = raw_t
    if t_obj is None:
        t_obj = np.arange(n_src, dtype=np.float64) / src_rate
    t_clamped = np.clip(t_eval, t_obj[0], t_obj[-1])

    out_pos = np.column_stack(
        [np.interp(t_clamped, t_obj, pos[:, axis]) for axis in range(3)]
    ).astype(np.float32)

    q_norm = np.linalg.norm(quat, axis=-1, keepdims=True)
    id_q = np.array([0.0, 0.0, 0.0, 1.0])
    q_unit = np.where(q_norm > 1e-8, quat / np.maximum(q_norm, 1e-8), id_q)
    try:
        slerp = Slerp(t_obj, Rotation.from_quat(q_unit))
        out_quat = slerp(t_clamped).as_quat().astype(np.float32)
    except Exception:  # noqa: BLE001 - fallback to hemisphere-aligned NLERP
        q_hemi = q_unit.copy()
        for qi in range(1, n_src):
            if float(q_hemi[qi] @ q_hemi[qi - 1]) < 0.0:
                q_hemi[qi] = -q_hemi[qi]
        q_lin = np.column_stack([np.interp(t_clamped, t_obj, q_hemi[:, c]) for c in range(4)])
        qn = np.linalg.norm(q_lin, axis=-1, keepdims=True)
        out_quat = np.where(
            qn > 1e-8, q_lin / np.maximum(qn, 1e-8), np.array([0.0, 0.0, 0.0, 1.0])
        ).astype(np.float32)

    return out_pos, out_quat


def _plan_r2r_object_tracks(
    clip_dir: Path,
    source_clip_dir: Path,
    *,
    ratio: float,
    z_offset: float = 0.0,
    sample_rate: float,
    num_frames: int,
    fmt: str,
    primary_path: Path,
    source_robot_path: Path | None = None,
    orig_sample_rate: float | None = None,
    orig_num_frames: int | None = None,
    t_start: float | None = None,
    t_end: float | None = None,
    retargeted_meta: Mapping[str, Any] | None = None,
    use_refined_object_poses: bool = False,
) -> list[tuple[Path, dict[str, object]]]:
    """Plan collision-free R2R object sidecar paths before modifying disk."""
    from hhtools.io.r2r_scene import (
        _iter_object_track_paths,
        _load_object_track,
    )

    fmt_norm = (fmt or "csv").lower()
    if fmt_norm not in _SUPPORTED_EXPORT_FORMATS:
        raise ValueError(f"unsupported export format: {fmt!r}")
    ext = fmt_norm

    loaded_objs: list[tuple[dict[str, Any], str]] = []
    for src_track in _iter_object_track_paths(source_clip_dir, exclude_path=source_robot_path):
        ob = _load_object_track(src_track)
        if ob is None:
            continue
        safe = "".join(
            (c if c.isalnum() or c in "._-" else "_" for c in str(ob["name"])),
        )
        loaded_objs.append((ob, safe))

    if not loaded_objs:
        return []

    primary_key = _export_path_key(primary_path)
    sidecar_prefix = ""

    def _collides_primary(pfx: str) -> bool:
        return any(
            _export_path_key(clip_dir / f"{pfx}object_{idx}_{sname}.{ext}") == primary_key
            for idx, (_, sname) in enumerate(loaded_objs)
        )

    if _collides_primary(sidecar_prefix):
        sidecar_prefix = "track_"
        suffix_n = 1
        while _collides_primary(sidecar_prefix):
            sidecar_prefix = f"track_{suffix_n}_"
            suffix_n += 1

    eff_orig_rate = float(orig_sample_rate) if orig_sample_rate is not None else float(sample_rate)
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

    planned: list[tuple[Path, dict[str, object]]] = []
    seen_keys: set[str] = {primary_key}
    seen_paths: list[Path] = [primary_path]
    for i, (ob, safe) in enumerate(loaded_objs):
        if ref_pos_all is not None and ref_quat_all is not None and i < ref_pos_all.shape[1]:
            # Refined tracks from apply_export_time_window are already in scaled/grounded
            # target-robot world coordinates and already sliced to [t_start, t_end).
            positions = ref_pos_all[:, i].copy()
            quat_xyzw = ref_quat_all[:, i].copy()
            positions, quat_xyzw = _time_align_r2r_object_track(
                positions,
                quat_xyzw,
                ob_fps=eff_orig_rate,
                orig_sample_rate=eff_orig_rate,
                orig_num_frames=int(positions.shape[0]),
                dst_sample_rate=float(sample_rate),
                dst_num_frames=int(num_frames),
                t_start=None,
                t_end=None,
                ob_times=None,
            )
            poses_source = "refined"
        else:
            positions = np.asarray(ob["positions"], dtype=np.float32).copy()
            if z_offset != 0.0:
                positions[:, 2] -= np.float32(z_offset)
            positions *= np.float32(ratio)
            quat_xyzw = np.asarray(ob["quaternions"], dtype=np.float32)
            ob_fps = float(ob.get("framerate") or eff_orig_rate)
            positions, quat_xyzw = _time_align_r2r_object_track(
                positions,
                quat_xyzw,
                ob_fps=ob_fps,
                orig_sample_rate=eff_orig_rate,
                orig_num_frames=orig_num_frames,
                dst_sample_rate=float(sample_rate),
                dst_num_frames=int(num_frames),
                t_start=t_start,
                t_end=t_end,
                ob_times=ob.get("times"),
            )
            poses_source = "raw"
        extents = np.asarray(ob["extents"], dtype=np.float32) * np.float32(ratio)
        quat_wxyz = np.empty_like(quat_xyzw)
        quat_wxyz[..., 0] = quat_xyzw[..., 3]
        quat_wxyz[..., 1:] = quat_xyzw[..., :3]
        out_path = clip_dir / f"{sidecar_prefix}object_{i}_{safe}.{ext}"
        if out_path.exists() and out_path.is_dir():
            raise IsADirectoryError(
                f"object track destination {out_path} exists and is a directory"
            )
        out_key = _export_path_key(out_path)
        same_as_known = out_path.exists() and any(
            p.exists() and os.path.samefile(out_path, p) for p in seen_paths
        )
        if out_key in seen_keys or same_as_known:
            raise ValueError(
                f"R2R object track destination {out_path} collides with primary or prior output"
            )
        seen_keys.add(out_key)
        seen_paths.append(out_path)
        mesh_str = str(ob.get("mesh_path") or "").strip()
        blob: dict[str, object] = {
            "name": str(ob["name"]),
            "positions": positions,
            "quaternions": quat_wxyz,
            "extents": extents,
            "mesh_filename": Path(mesh_str).name if mesh_str else "",
            "sample_rate": float(sample_rate),
            "object_poses_source": poses_source,
        }
        planned.append((out_path, blob))
    return planned


def _write_r2r_object_tracks(
    clip_dir: Path,
    source_clip_dir: Path,
    *,
    ratio: float,
    z_offset: float = 0.0,
    sample_rate: float,
    num_frames: int,
    fmt: str,
    csv_header: bool,
    planned: list[tuple[Path, dict[str, object]]] | None = None,
    primary_path: Path | None = None,
    source_robot_path: Path | None = None,
) -> list[str]:
    fmt_norm = (fmt or "csv").lower()
    if fmt_norm not in _SUPPORTED_EXPORT_FORMATS:
        raise ValueError(f"unsupported export format: {fmt!r}")
    if planned is None:
        ref_primary = primary_path or (clip_dir / f"__primary_sentinel__.{fmt_norm}")
        planned = _plan_r2r_object_tracks(
            clip_dir,
            source_clip_dir,
            ratio=ratio,
            z_offset=z_offset,
            sample_rate=sample_rate,
            num_frames=num_frames,
            fmt=fmt_norm,
            primary_path=ref_primary,
            source_robot_path=source_robot_path,
        )
    written: list[str] = []
    protected = [primary_path] if primary_path is not None else []
    written_paths: list[Path] = []
    for out_path, blob in planned:
        if out_path.exists() and any(
            p.exists() and os.path.samefile(out_path, p) for p in (*protected, *written_paths)
        ):
            raise ValueError(
                f"R2R object track destination {out_path} collides with primary or prior output"
            )
        if fmt_norm == "csv":
            _save_object_track_csv(out_path, blob, include_header=csv_header)
        elif fmt_norm == "npz":
            _save_object_track_npz(out_path, blob)
        else:
            with out_path.open("wb") as fp:
                pickle.dump(blob, fp)
        written_paths.append(out_path)
        written.append(out_path.name)
    return written


def _plan_r2r_scene_meshes(
    clip_dir: Path,
    source_clip_dir: Path,
    stem: str,
    *,
    protected_paths: tuple[Path, ...] | list[Path] = (),
    source_robot_path: Path | None = None,
) -> list[tuple[str, Path, Path]]:
    """Plan confined scene mesh exports and verify zero collisions with reserved outputs.

    Returns ``(kind, resolved_src_path, dst_path)`` where ``kind`` is ``"terrain"`` or
    ``"object"``.  Every source mesh must be a real mesh file strictly inside
    ``source_clip_dir`` with an allowlisted mesh extension.
    """
    from hhtools.io.r2r_scene import (
        _is_confined_mesh_file,
        _iter_object_track_paths,
        _load_object_track,
        _parse_comment_meta,
        resolve_object_mesh_path,
    )

    protected_list = [Path(p) for p in protected_paths]
    protected_keys = {_export_path_key(p) for p in protected_list}
    planned: list[tuple[str, Path, Path]] = []
    seen_dst_keys: set[str] = set()
    seen_dst_paths: list[Path] = []
    seen_src_keys: set[str] = set()

    def _reserve(kind: str, src: Path, dst: Path) -> None:
        if not _is_confined_mesh_file(source_clip_dir, src):
            return
        src_res = src.resolve()
        src_key = _export_path_key(src_res)
        if src_key in seen_src_keys:
            return
        if dst.exists() and dst.is_dir():
            raise IsADirectoryError(f"mesh export destination {dst} exists and is a directory")
        dst_key = _export_path_key(dst)
        same_as_known = dst.exists() and any(
            p.exists() and os.path.samefile(dst, p) for p in (*protected_list, *seen_dst_paths)
        )
        if dst_key in protected_keys or dst_key in seen_dst_keys or same_as_known:
            raise ValueError(
                f"R2R mesh export destination {dst} collides with primary or prior output"
            )
        seen_src_keys.add(src_key)
        seen_dst_keys.add(dst_key)
        seen_dst_paths.append(dst)
        planned.append((kind, src_res, dst))

    terrain_src = _terrain_src_path(source_clip_dir, stem)
    if terrain_src is not None:
        _reserve("terrain", terrain_src, clip_dir / f"{stem}_terrain.obj")

    for src in sorted(source_clip_dir.glob("*_cleaned_simplified.obj")):
        _reserve("object", src, clip_dir / src.name)

    for track_path in _iter_object_track_paths(source_clip_dir, exclude_path=source_robot_path):
        mesh: Path | None = None
        if track_path.suffix.lower() == ".csv":
            mesh = resolve_object_mesh_path(track_path, _parse_comment_meta(track_path))
        else:
            ob = _load_object_track(track_path)
            if ob is not None and ob.get("mesh_path"):
                mesh = Path(str(ob["mesh_path"]))
            elif ob is not None:
                mesh = resolve_object_mesh_path(track_path)
        if mesh is None:
            continue
        _reserve("object", mesh, clip_dir / mesh.name)

    return planned


def _copy_r2r_scene_meshes(
    clip_dir: Path,
    source_clip_dir: Path,
    stem: str,
    *,
    ratio: float,
    z_terrain: float = 0.0,
    planned_meshes: list[tuple[str, Path, Path]] | None = None,
    protected_paths: tuple[Path, ...] | list[Path] = (),
    source_robot_path: Path | None = None,
) -> list[str]:
    from hhtools.io.r2r_scene import _is_confined_mesh_file

    if planned_meshes is None:
        planned_meshes = _plan_r2r_scene_meshes(
            clip_dir,
            source_clip_dir,
            stem,
            protected_paths=protected_paths,
            source_robot_path=source_robot_path,
        )
    protected_list = [Path(p) for p in protected_paths]
    written_paths: list[Path] = []
    copied: list[str] = []
    for kind, src, dst in planned_meshes:
        if not _is_confined_mesh_file(source_clip_dir, src):
            continue
        if dst.exists() and any(
            p.exists() and os.path.samefile(dst, p) for p in (*protected_list, *written_paths)
        ):
            raise ValueError(
                f"R2R mesh export destination {dst} collides with primary or prior output"
            )
        if kind == "terrain":
            if _export_scaled_terrain_obj(src, dst, ratio, z_offset=z_terrain):
                written_paths.append(dst)
                copied.append(dst.name)
        elif _export_scaled_object_mesh(src, dst, ratio):
            written_paths.append(dst)
            copied.append(dst.name)
        elif src.is_file():
            try:
                shutil.copy2(src, dst)
                written_paths.append(dst)
                copied.append(dst.name)
            except OSError as exc:
                _log.warning("object mesh copy failed %s: %s", src, exc)
    return copied


def write_r2r_export_bundle(
    retargeted: Any,
    target_model,
    source_motion,
    *,
    scene_scale_ratio: float,
    entry: dict[str, Any],
    out_root: str | Path,
    stem: str,
    fps: float | None,
    fmt: str,
    resample_fn,
    csv_header: bool = True,
    yellow_foot_z: float | None = None,
    pack_scene: bool = True,
    t_start: float | None = None,
    t_end: float | None = None,
    use_refined_object_poses: bool = False,
) -> Path:
    """Write robot + rescaled scene sidecars; zip when terrain/objects present.

    When ``pack_scene`` is False (offline batch), keep an uncompressed folder
    instead of a ``.zip``. File contents match the Web export either way.

    ``t_start`` / ``t_end`` (seconds on the retargeted timeline) keep a sub-clip.
    """
    import dataclasses

    from hhtools.io.export_bundle import apply_export_time_window

    orig_sample_rate = float(getattr(retargeted, "sample_rate", 30.0))
    orig_num_frames = int(np.asarray(getattr(retargeted, "joint_q", np.zeros((0,)))).shape[0])
    retargeted, source_motion = apply_export_time_window(
        retargeted,
        source_motion,
        t_start=t_start,
        t_end=t_end,
    )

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

    source_robot_path = resolve_r2r_source_robot_path(entry)
    source_path = entry.get("source_path") or (
        str(source_robot_path) if source_robot_path is not None else None
    )
    resolved_source_clip_dir = resolve_r2r_source_clip_dir(entry)
    source_clip_dir = resolved_source_clip_dir or out_root
    profile = str(entry.get("upload_profile") or "")
    has_scene = r2r_entry_has_scene(
        entry,
        source_motion=source_motion,
        stem=stem,
        profile=profile,
        fallback_dir=source_clip_dir,
    )

    joint_q, sample_rate = resample_fn(retargeted, fps)
    meta = dict(getattr(retargeted, "meta", {}) or {})
    ratio = resolve_r2r_scene_scale(float(scene_scale_ratio), meta)

    clip_dir = resolve_clip_export_dir(
        out_root,
        stem,
        source_path,
        has_scene=has_scene,
    )
    primary_path = ensure_export_path(out_root, clip_dir / f"{stem}.{fmt}")
    if primary_path.exists() and primary_path.is_dir():
        raise IsADirectoryError(
            f"primary export destination {primary_path} exists and is a directory"
        )
    raw_source_files: list[str | Path] = [
        str(getattr(ob, "mesh_path", "") or "").strip()
        for ob in (getattr(source_motion, "objects", None) or ())
        if str(getattr(ob, "mesh_path", "") or "").strip()
    ]
    raw_source_dirs: list[str | Path] = []
    raw_entry_src = str(entry.get("source_path") or "").strip()
    if raw_entry_src:
        raw_src_p = Path(raw_entry_src).expanduser()
        raw_source_files.append(raw_src_p)
        raw_source_dirs.append(raw_src_p.parent)
    raw_entry_clip_dir = str(entry.get("clip_dir") or "").strip()
    if raw_entry_clip_dir:
        raw_source_dirs.append(Path(raw_entry_clip_dir).expanduser())
    raw_upload_drop = str(entry.get("upload_drop") or "").strip()
    raw_seq_id = str(entry.get("sequence_id") or "").strip()
    if raw_upload_drop and raw_seq_id:
        raw_seq_p = Path(raw_upload_drop).expanduser() / raw_seq_id
        raw_source_files.append(raw_seq_p)
        raw_source_dirs.append(raw_seq_p.parent)
    if resolved_source_clip_dir is not None:
        raw_source_dirs.append(resolved_source_clip_dir)
    sm_meta = getattr(source_motion, "meta", None) or {}
    if isinstance(sm_meta, Mapping) and str(sm_meta.get("terrain_mesh") or "").strip():
        raw_source_files.append(str(sm_meta["terrain_mesh"]).strip())

    # Also protect all discovered source object-track & terrain/mesh sidecars (preserving
    # un-dereferenced symlink locations inside any candidate source directory).
    from hhtools.io.r2r_scene import (
        _iter_object_track_paths,
        _parse_comment_meta,
        resolve_object_mesh_path,
    )

    seen_src_dirs: set[str] = set()
    for raw_d in raw_source_dirs:
        cand_d = Path(raw_d)
        d_key = str(cand_d)
        if d_key in seen_src_dirs or not cand_d.is_dir():
            continue
        seen_src_dirs.add(d_key)
        for tr_p in _iter_object_track_paths(cand_d, exclude_path=source_robot_path):
            raw_source_files.append(tr_p)
            tr_meta = _parse_comment_meta(tr_p) if tr_p.suffix.lower() == ".csv" else {}
            mp = resolve_object_mesh_path(tr_p, tr_meta)
            if mp is not None:
                raw_source_files.append(mp)
        terr_p = _terrain_src_path(cand_d, stem)
        if terr_p is not None:
            raw_source_files.append(terr_p)
        for pattern in ("*_terrain.obj", "terrain.obj", "*_cleaned_simplified.obj"):
            for m_p in sorted(cand_d.glob(pattern)):
                if m_p.is_file():
                    raw_source_files.append(m_p)

    _validate_export_target_against_source(
        clip_dir,
        primary_path,
        source_path=raw_entry_src or source_robot_path,
        source_dir=resolved_source_clip_dir,
        extra_source_files=raw_source_files,
        extra_source_dirs=raw_source_dirs,
        will_wipe_clip_dir=bool(has_scene),
    )

    meta["retarget_backend"] = "r2r"
    meta["r2r_scale_ratio"] = f"{ratio:.6f}"
    # ``yellow_foot_z`` is retained in the signature for call-site compatibility.
    # R2R solvers ground the target robot on its own mesh soles (or scene
    # frame) directly; lifting onto a scaled source ankle height floats or sinks
    # cross-stature target soles whenever foot thicknesses differ.
    if yellow_foot_z is not None:
        _log.debug(
            "r2r export ignoring deprecated yellow_foot_z=%.4f (using solver/sole grounding)",
            float(yellow_foot_z),
        )
    grounded = bool(
        is_meta_flag_true(meta, "terrain_grounded")
        or is_meta_flag_true(meta, "objects_grounded")
        or is_meta_flag_true(meta, SOLE_GROUNDED_META_KEY)
        or is_meta_flag_true(meta, FLIGHT_PRESERVED_META_KEY)
    )
    if has_scene and not grounded:
        playback_lift = 0.0
    else:
        joint_q, playback_lift = _bake_export_joint_q(
            target_model,
            retargeted,
            joint_q,
            source_motion,
            meta,
            yellow_foot_z=None,
            preserve_absolute_z=False,
        )
    if abs(playback_lift) > 1e-12:
        meta["playback_mesh_z_lift"] = f"{playback_lift:.6f}"
    ret2 = dataclasses.replace(
        retargeted,
        joint_q=joint_q,
        sample_rate=sample_rate,
        meta=meta,
    )

    z_offset = 0.0
    z_terrain = 0.0
    planned_tracks: list[tuple[Path, dict[str, object]]] = []
    planned_meshes: list[tuple[str, Path, Path]] = []
    if has_scene:
        z_offset, z_terrain = resolve_r2r_scene_z_offsets(source_motion, meta)
        planned_tracks = _plan_r2r_object_tracks(
            clip_dir,
            source_clip_dir,
            ratio=ratio,
            z_offset=z_offset,
            sample_rate=sample_rate,
            num_frames=int(joint_q.shape[0]),
            fmt=fmt,
            primary_path=primary_path,
            source_robot_path=source_robot_path,
            orig_sample_rate=orig_sample_rate,
            orig_num_frames=orig_num_frames,
            t_start=t_start,
            t_end=t_end,
            retargeted_meta=meta,
            use_refined_object_poses=use_refined_object_poses,
        )
        if planned_tracks:
            sources = {b.get("object_poses_source", "raw") for _, b in planned_tracks}
            if sources == {"refined"}:
                meta["object_poses_source"] = "refined"
            elif "refined" in sources:
                meta["object_poses_source"] = "mixed"
            else:
                meta["object_poses_source"] = "raw"
            ret2 = dataclasses.replace(ret2, meta=meta)
        planned_meshes = _plan_r2r_scene_meshes(
            clip_dir,
            source_clip_dir,
            stem,
            protected_paths=[primary_path, *(p for p, _ in planned_tracks)],
            source_robot_path=source_robot_path,
        )

    if clip_dir.exists() and clip_dir.is_dir() and has_scene:
        shutil.rmtree(clip_dir, ignore_errors=True)
    clip_dir.mkdir(parents=True, exist_ok=True)

    if fmt == "pkl":
        with primary_path.open("wb") as fp:
            pickle.dump(
                {
                    "hhtools_export": "r2r_v1",
                    "format": "pkl",
                    "retarget_backend": "r2r",
                    "robot": _robot_pkl_blob(ret2, joint_q, sample_rate, meta),
                    "r2r_scale_ratio": ratio,
                },
                fp,
            )
    elif fmt == "npz":
        save_robot_npz(
            primary_path,
            ret2,
            joint_q,
            sample_rate,
            meta,
            backend="r2r",
            robot_name=getattr(getattr(target_model, "preset", None), "name", None),
            export_schema="r2r_v1",
            extra_arrays={"r2r_scale_ratio": np.array(float(ratio), dtype=np.float64)},
        )
    else:
        from hhtools.io.robot_csv import save_robot_csv

        save_robot_csv(
            primary_path,
            robot=target_model,
            joint_q=joint_q,
            sample_rate=sample_rate,
            meta=meta,
            include_header=csv_header,
        )

    object_tracks: list[str] = []
    mesh_names: list[str] = []
    if has_scene:
        object_tracks = _write_r2r_object_tracks(
            clip_dir,
            source_clip_dir,
            ratio=ratio,
            z_offset=z_offset,
            sample_rate=sample_rate,
            num_frames=int(joint_q.shape[0]),
            fmt=fmt,
            csv_header=csv_header,
            planned=planned_tracks,
            primary_path=primary_path,
            source_robot_path=source_robot_path,
        )
        mesh_names = _copy_r2r_scene_meshes(
            clip_dir,
            source_clip_dir,
            stem,
            ratio=ratio,
            z_terrain=z_terrain,
            planned_meshes=planned_meshes,
            protected_paths=[primary_path, *(p for p, _ in planned_tracks)],
            source_robot_path=source_robot_path,
        )

    if not has_scene:
        return primary_path

    if not pack_scene:
        _log.info(
            "r2r export folder %s (ratio=%.4f, meshes=%s, object_tracks=%s)",
            clip_dir,
            ratio,
            mesh_names,
            object_tracks,
        )
        return clip_dir

    # See ``write_retarget_export_bundle`` — avoid zipping a directory into
    # a ``.zip`` path that lives inside that same directory (R2R batch uploads
    # where ``out_root.name == stem``).
    from hhtools.io.export_bundle import zip_directory

    zip_path = ensure_export_path(out_root, zip_directory(clip_dir, stem))
    shutil.rmtree(clip_dir, ignore_errors=True)
    _log.info(
        "r2r export bundle %s (ratio=%.4f, meshes=%s, object_tracks=%s)",
        zip_path.name,
        ratio,
        mesh_names,
        object_tracks,
    )
    return zip_path
