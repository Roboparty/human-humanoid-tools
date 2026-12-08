# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""Frame-aligned transforms for per-frame hand metadata on :class:`Motion.meta`.

Kept in ``hhtools.core`` (pure NumPy, zero optional dependencies) so grounding,
up-axis conversion, resampling, time-windowed export, and ``limit_frames`` all
keep world-frame hand keypoints/tips/contact anchors synchronized with the body
skeleton without inverting the package dependency graph.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from numpy.typing import NDArray

#: Per-frame world-space 3D point arrays stored on ``Motion.meta``.
WORLD_POINT_HAND_META_KEYS: tuple[str, ...] = (
    "hand_tips_left",
    "hand_tips_right",
    "hand_keypoints_left",
    "hand_keypoints_right",
    "hand_vertices_left",
    "hand_vertices_right",
)

#: Per-frame non-spatial (e.g. local pose / joint angle) arrays stored on ``Motion.meta``.
PER_FRAME_AUX_HAND_META_KEYS: tuple[str, ...] = (
    "hand_pose_left",
    "hand_pose_right",
)

#: All per-frame array keys aligned to ``Motion.positions.shape[0]``.
PER_FRAME_HAND_META_KEYS: tuple[str, ...] = (
    *WORLD_POINT_HAND_META_KEYS,
    *PER_FRAME_AUX_HAND_META_KEYS,
)

#: Contact-anchor keys (either a ``HandContactAnchors`` object or plain dict).
CONTACT_ANCHOR_META_KEYS: tuple[str, ...] = (
    "hand_contact_anchors_left",
    "hand_contact_anchors_right",
)


def _is_frame_aligned(arr: NDArray, expected_frames: int | None) -> bool:
    return arr.ndim >= 1 and (expected_frames is None or int(arr.shape[0]) == int(expected_frames))


def slice_motion_hand_meta(
    meta: Mapping[str, Any] | None,
    frame_slice: slice,
    *,
    expected_frames: int | None = None,
) -> dict[str, Any]:
    """Return a shallow-copied ``meta`` with per-frame hand arrays sliced in sync."""
    if not meta:
        return {}
    out = dict(meta)
    for key in PER_FRAME_HAND_META_KEYS:
        val = out.get(key)
        if val is None:
            continue
        arr = np.asarray(val)
        if _is_frame_aligned(arr, expected_frames):
            out[key] = arr[frame_slice].copy()
    for akey in CONTACT_ANCHOR_META_KEYS:
        aval = out.get(akey)
        if aval is None:
            continue
        if hasattr(aval, "sliced") and hasattr(aval, "active"):
            act = np.asarray(aval.active)
            if _is_frame_aligned(act, expected_frames):
                out[akey] = aval.sliced(frame_slice)
        elif isinstance(aval, Mapping) and "active" in aval:
            act = np.asarray(aval["active"])
            if _is_frame_aligned(act, expected_frames):
                sliced_d = dict(aval)
                for field_k in ("active", "points", "normals", "weights", "u_frac"):
                    if field_k in sliced_d and sliced_d[field_k] is not None:
                        sliced_d[field_k] = np.asarray(sliced_d[field_k])[frame_slice].copy()
                out[akey] = sliced_d
    return out


def translate_motion_hand_meta(
    meta: Mapping[str, Any] | None,
    *,
    dx: float = 0.0,
    dy: float = 0.0,
    dz: float = 0.0,
) -> dict[str, Any]:
    """Return a shallow-copied ``meta`` with world-space hand points shifted by ``(dx, dy, dz)``."""
    if not meta:
        return {}
    out = dict(meta)
    offset = np.array([dx, dy, dz], dtype=np.float64)
    if not np.any(offset != 0.0):
        return out
    for key in WORLD_POINT_HAND_META_KEYS:
        val = out.get(key)
        if val is None:
            continue
        arr = np.asarray(val)
        if arr.ndim >= 2 and arr.shape[-1] == 3:
            out[key] = (arr.astype(np.float64) + offset).astype(arr.dtype, copy=False)
    for akey in CONTACT_ANCHOR_META_KEYS:
        aval = out.get(akey)
        if aval is None:
            continue
        if hasattr(aval, "translated"):
            out[akey] = aval.translated(dx=dx, dy=dy, dz=dz)
        elif isinstance(aval, Mapping) and "points" in aval and aval["points"] is not None:
            shifted_d = dict(aval)
            pts = np.asarray(shifted_d["points"])
            if pts.ndim >= 2 and pts.shape[-1] == 3:
                shifted_d["points"] = (pts.astype(np.float64) + offset).astype(
                    pts.dtype, copy=False
                )
            out[akey] = shifted_d
    return out


def rotate_motion_hand_meta(meta: dict[str, Any], rot_mat: NDArray) -> None:
    """In-place rotate world-space hand points and anchor normals by ``rot_mat`` ``(3, 3)``."""
    R = np.asarray(rot_mat, dtype=np.float64)
    if R.shape != (3, 3):
        return
    for key in WORLD_POINT_HAND_META_KEYS:
        val = meta.get(key)
        if val is None:
            continue
        arr = np.asarray(val)
        if arr.ndim >= 2 and arr.shape[-1] == 3:
            meta[key] = (arr.astype(np.float64) @ R.T).astype(arr.dtype, copy=False)
    for akey in CONTACT_ANCHOR_META_KEYS:
        aval = meta.get(akey)
        if aval is None:
            continue
        if hasattr(aval, "rotated"):
            meta[akey] = aval.rotated(R)
        elif isinstance(aval, Mapping):
            rot_d = dict(aval)
            changed = False
            for field_k in ("points", "normals"):
                if field_k in rot_d and rot_d[field_k] is not None:
                    arr = np.asarray(rot_d[field_k])
                    if arr.ndim >= 2 and arr.shape[-1] == 3:
                        rot_d[field_k] = (arr.astype(np.float64) @ R.T).astype(
                            arr.dtype, copy=False
                        )
                        changed = True
            if changed:
                meta[akey] = rot_d


def _resample_linear_array(
    arr: NDArray,
    src_times: NDArray[np.float64],
    dst_times: NDArray[np.float64],
) -> NDArray:
    src_n = int(arr.shape[0])
    num_dst = int(dst_times.shape[0])
    if src_n < 2:
        return np.repeat(arr[:1], num_dst, axis=0) if src_n == 1 else arr.copy()
    flat = arr.astype(np.float64).reshape(src_n, -1)
    interp = np.empty((num_dst, flat.shape[1]), dtype=np.float64)
    for c in range(flat.shape[1]):
        interp[:, c] = np.interp(dst_times, src_times, flat[:, c])
    return interp.reshape((num_dst, *arr.shape[1:])).astype(arr.dtype, copy=False)


def _resample_nearest_indices(
    src_n: int,
    src_fps: float,
    dst_fps: float,
    num_dst: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.int64]]:
    src_times = np.arange(src_n, dtype=np.float64) / float(src_fps)
    dst_times = np.clip(
        np.arange(num_dst, dtype=np.float64) / float(dst_fps),
        src_times[0],
        src_times[-1],
    )
    idx_nn = np.clip(np.rint(dst_times * float(src_fps)).astype(np.int64), 0, src_n - 1)
    return src_times, dst_times, idx_nn


def resample_motion_hand_meta(
    meta: Mapping[str, Any] | None,
    src_fps: float,
    dst_fps: float,
    num_dst: int,
    *,
    expected_frames: int | None = None,
) -> dict[str, Any]:
    """Return a shallow-copied ``meta`` with per-frame hand arrays resampled to ``num_dst``."""
    if not meta:
        return {}
    out = dict(meta)
    if num_dst <= 0 or src_fps <= 0.0 or dst_fps <= 0.0:
        return out
    for key in PER_FRAME_HAND_META_KEYS:
        val = out.get(key)
        if val is None:
            continue
        arr = np.asarray(val)
        if not _is_frame_aligned(arr, expected_frames) or arr.shape[0] == 0:
            continue
        src_times, dst_times, _ = _resample_nearest_indices(
            int(arr.shape[0]), src_fps, dst_fps, num_dst
        )
        out[key] = _resample_linear_array(arr, src_times, dst_times)
    for akey in CONTACT_ANCHOR_META_KEYS:
        aval = out.get(akey)
        if aval is None:
            continue
        if hasattr(aval, "resampled") and hasattr(aval, "active"):
            act = np.asarray(aval.active)
            if _is_frame_aligned(act, expected_frames) and act.shape[0] > 0:
                src_times, dst_times, idx_nn = _resample_nearest_indices(
                    int(act.shape[0]), src_fps, dst_fps, num_dst
                )
                out[akey] = aval.resampled(src_times, dst_times, idx_nn)
        elif isinstance(aval, Mapping) and "active" in aval:
            act = np.asarray(aval["active"])
            if _is_frame_aligned(act, expected_frames) and act.shape[0] > 0:
                src_times, dst_times, idx_nn = _resample_nearest_indices(
                    int(act.shape[0]), src_fps, dst_fps, num_dst
                )
                res_d = dict(aval)
                res_d["active"] = np.asarray(aval["active"], dtype=bool)[idx_nn].copy()
                for field_k in ("points", "normals", "weights", "u_frac"):
                    if field_k in res_d and res_d[field_k] is not None:
                        lin = _resample_linear_array(
                            np.asarray(res_d[field_k]), src_times, dst_times
                        )
                        if field_k == "normals" and lin.ndim >= 2 and lin.shape[-1] == 3:
                            nrm = np.linalg.norm(lin, axis=-1, keepdims=True)
                            lin = np.where(nrm > 1e-8, lin / np.maximum(nrm, 1e-8), lin)
                        res_d[field_k] = lin
                out[akey] = res_d
    return out


__all__ = [
    "CONTACT_ANCHOR_META_KEYS",
    "PER_FRAME_AUX_HAND_META_KEYS",
    "PER_FRAME_HAND_META_KEYS",
    "WORLD_POINT_HAND_META_KEYS",
    "resample_motion_hand_meta",
    "rotate_motion_hand_meta",
    "slice_motion_hand_meta",
    "translate_motion_hand_meta",
]
