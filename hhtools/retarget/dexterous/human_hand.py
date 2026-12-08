# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""Human hand 21-keypoint & contact-anchor extraction (zero heavy imports).

Canonical 21-keypoint layout (MANO / OpenPose / EMR convention)::

    0:  wrist
    1:  thumb_cmc,   2:  thumb_mcp,   3:  thumb_ip,   4:  thumb_tip
    5:  index_mcp,   6:  index_pip,   7:  index_dip,  8:  index_tip
    9:  middle_mcp, 10:  middle_pip, 11:  middle_dip, 12: middle_tip
   13:  ring_mcp,   14:  ring_pip,   15:  ring_dip,   16: ring_tip
   17:  pinky_mcp,  18:  pinky_pip,  19:  pinky_dip,  20: pinky_tip

This module has no top-level ``jax``, ``frax``, ``mujoco``, ``torch``, or ``coacd`` imports.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

Side = Literal["right", "left"]

FINGER_NAMES: tuple[str, ...] = ("thumb", "index", "middle", "ring", "pinky")
N_HAND_KEYPOINTS: int = 21
HAND_FINGERTIP_INDICES: tuple[int, ...] = (4, 8, 12, 16, 20)
HAND_CHAIN_EDGES: tuple[tuple[int, int], ...] = tuple(
    (chain[k], chain[k + 1])
    for chain in (
        (0, 1, 2, 3, 4),
        (0, 5, 6, 7, 8),
        (0, 9, 10, 11, 12),
        (0, 13, 14, 15, 16),
        (0, 17, 18, 19, 20),
    )
    for k in range(4)
)

# Minimum median wrist->knuckle distance (metres) to accept a skeleton as having valid
# 3D finger kinematics (rejects fallback.py collapsed zero-length proxy finger bones).
_MIN_VALID_HAND_SPAN_M: float = 0.015
_DISTAL_TIP_RATIO: float = 0.65

_PER_FRAME_HAND_META_KEYS: tuple[str, ...] = (
    "hand_tips_left",
    "hand_tips_right",
    "hand_keypoints_left",
    "hand_keypoints_right",
    "hand_pose_left",
    "hand_pose_right",
    "hand_vertices_left",
    "hand_vertices_right",
)


@dataclass(frozen=True)
class HandContactAnchors:
    """Per-frame semantic contact anchors for HM contact-anchored dexterous retargeting.

    All arrays are pure NumPy (float64 / bool) with leading frame axis ``T`` and region
    axis ``R``.  Optional MANO / tactile / mocap contact pipelines construct this directly
    without requiring PyTorch or bundled MANO weights.

    Attributes:
        region_names: Ordered semantic region names (length ``R``), e.g. ``"palm"``,
            ``"thumb_distal"``, ``"index_distal"``, etc.
        active: ``(T, R)`` bool mask of frames where each region is in contact.
        points: ``(T, R, 3)`` world-frame contact anchor positions (metres).
        normals: ``(T, R, 3)`` unit push directions (from hand toward object).
        weights: ``(T, R)`` non-negative anchor strength ``rho_f`` (default ``1.0``).
        u_frac: ``(T, R)`` fractional centerline coordinate ``u in [0, 1]`` along each
            pad link (default ``0.5``).
    """

    region_names: tuple[str, ...]
    active: NDArray[np.bool_]
    points: NDArray[np.float64]
    normals: NDArray[np.float64]
    weights: NDArray[np.float64] | None = None
    u_frac: NDArray[np.float64] | None = None

    def __post_init__(self) -> None:
        act = np.asarray(self.active, dtype=bool)
        pts = np.asarray(self.points, dtype=np.float64)
        nrm = np.asarray(self.normals, dtype=np.float64)
        if act.ndim != 2:
            raise ValueError(f"active must be (T, R), got shape {act.shape}")
        T, R = act.shape
        if len(self.region_names) != R:
            raise ValueError(f"region_names length ({len(self.region_names)}) != R ({R})")
        if pts.shape != (T, R, 3) or nrm.shape != (T, R, 3):
            raise ValueError(f"points {pts.shape} and normals {nrm.shape} must match ({T}, {R}, 3)")
        object.__setattr__(self, "active", act)
        object.__setattr__(self, "points", pts)
        object.__setattr__(self, "normals", nrm)
        if self.weights is not None:
            w = np.asarray(self.weights, dtype=np.float64)
            if w.shape != (T, R):
                raise ValueError(f"weights shape {w.shape} must match ({T}, {R})")
            object.__setattr__(self, "weights", w)
        if self.u_frac is not None:
            u = np.asarray(self.u_frac, dtype=np.float64)
            if u.shape != (T, R):
                raise ValueError(f"u_frac shape {u.shape} must match ({T}, {R})")
            object.__setattr__(self, "u_frac", u)

    @property
    def num_frames(self) -> int:
        return int(self.active.shape[0])

    @property
    def num_regions(self) -> int:
        return int(self.active.shape[1])

    def sliced(self, frame_slice: slice | NDArray[np.intp]) -> HandContactAnchors:
        return HandContactAnchors(
            region_names=self.region_names,
            active=self.active[frame_slice],
            points=self.points[frame_slice],
            normals=self.normals[frame_slice],
            weights=None if self.weights is None else self.weights[frame_slice],
            u_frac=None if self.u_frac is None else self.u_frac[frame_slice],
        )

    def translated(
        self, *, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0
    ) -> HandContactAnchors:
        offset = np.array([dx, dy, dz], dtype=np.float64)
        if not np.any(offset != 0.0):
            return self
        return HandContactAnchors(
            region_names=self.region_names,
            active=self.active.copy(),
            points=self.points + offset,
            normals=self.normals.copy(),
            weights=None if self.weights is None else self.weights.copy(),
            u_frac=None if self.u_frac is None else self.u_frac.copy(),
        )

    def rotated(self, rot_mat: NDArray[np.floating]) -> HandContactAnchors:
        R = np.asarray(rot_mat, dtype=np.float64)
        return HandContactAnchors(
            region_names=self.region_names,
            active=self.active.copy(),
            points=self.points @ R.T,
            normals=self.normals @ R.T,
            weights=None if self.weights is None else self.weights.copy(),
            u_frac=None if self.u_frac is None else self.u_frac.copy(),
        )

    def resampled(
        self,
        src_times: NDArray[np.float64],
        dst_times: NDArray[np.float64],
        idx_nn: NDArray[np.int64],
    ) -> HandContactAnchors:
        from hhtools.core.hand_meta import _resample_masked_array, _resample_masked_normals

        act_dst = self.active[idx_nn].copy()
        pts = _resample_masked_array(
            self.points, self.active, act_dst, src_times, dst_times, idx_nn, fill_value=0.0
        )
        nrm = _resample_masked_normals(
            self.normals, self.active, act_dst, src_times, dst_times, idx_nn
        )
        return HandContactAnchors(
            region_names=self.region_names,
            active=act_dst,
            points=pts,
            normals=nrm,
            weights=(
                None
                if self.weights is None
                else _resample_masked_array(
                    self.weights, self.active, act_dst, src_times, dst_times, idx_nn, fill_value=0.0
                )
            ),
            u_frac=(
                None
                if self.u_frac is None
                else _resample_masked_array(
                    self.u_frac, self.active, act_dst, src_times, dst_times, idx_nn, fill_value=0.5
                )
            ),
        )


@dataclass(frozen=True)
class HumanHandData:
    """Extracted single-hand human motion input for dexterous retargeting.

    Attributes:
        side: ``"right"`` or ``"left"``.
        keypoints: ``(T, 21, 3)`` world-frame hand keypoints in canonical MANO order (m).
        fps: Frame rate in Hz.
        source: Provenance label (``"meta_keypoints"``, ``"smpl_joints_with_tips"``,
            or ``"smpl_joints_estimated_tips"``).
        forearm_dir: Optional ``(T, 3)`` unit human forearm vector (elbow -> wrist).
        anchors: Optional :class:`HandContactAnchors` for HM contact-anchored solving.
    """

    side: Side
    keypoints: NDArray[np.float64]
    fps: float
    source: str
    forearm_dir: NDArray[np.float64] | None = None
    anchors: HandContactAnchors | None = None

    @property
    def num_frames(self) -> int:
        return int(self.keypoints.shape[0])


def _normalize_side(side: str) -> Side:
    s = str(side).strip().lower()
    if s in ("right", "r"):
        return "right"
    if s in ("left", "l"):
        return "left"
    raise ValueError(f"hand side must be 'right' or 'left', got {side!r}")


def _lookup_joint_index(name_map: dict[str, int], candidates: tuple[str, ...]) -> int | None:
    for cand in candidates:
        idx = name_map.get(cand)
        if idx is not None:
            return idx
    return None


def _extract_forearm_dir(
    positions: NDArray[np.float64],
    name_map: dict[str, int],
    side: Side,
) -> NDArray[np.float64] | None:
    prefix = "left" if side == "left" else "right"
    short = "l" if side == "left" else "r"
    elbow_i = _lookup_joint_index(
        name_map, (f"{prefix}_elbow", f"{short}_elbow", f"{prefix}forearm", f"{prefix}_forearm")
    )
    wrist_i = _lookup_joint_index(
        name_map, (f"{prefix}_wrist", f"{short}_wrist", f"{prefix}hand", f"{prefix}_hand")
    )
    if elbow_i is None or wrist_i is None:
        return None
    vec = positions[:, wrist_i] - positions[:, elbow_i]
    norms = np.linalg.norm(vec, axis=-1, keepdims=True)
    if not np.all(np.isfinite(norms)) or float(np.median(norms)) < 1e-3:
        return None
    return vec / np.maximum(norms, 1e-9)


def _hand_span_is_valid(keypoints: NDArray[np.float64]) -> bool:
    """Reject collapsed proxy hands where finger joints sit directly on the wrist."""
    if keypoints.ndim != 3 or keypoints.shape[1:] != (N_HAND_KEYPOINTS, 3):
        return False
    if keypoints.shape[0] == 0 or not np.all(np.isfinite(keypoints)):
        return False
    wrist = keypoints[:, 0:1, :]
    knuckles = keypoints[:, (5, 9, 13, 17), :]
    tips = keypoints[:, HAND_FINGERTIP_INDICES, :]
    knuckle_span = float(np.median(np.linalg.norm(knuckles - wrist, axis=-1)))
    tip_span = float(np.median(np.linalg.norm(tips - wrist, axis=-1)))
    return knuckle_span >= _MIN_VALID_HAND_SPAN_M and tip_span >= 1.2 * _MIN_VALID_HAND_SPAN_M


def _extract_contact_anchors(
    meta: dict[str, Any], side: Side, num_frames: int
) -> HandContactAnchors | None:
    raw = meta.get(f"hand_contact_anchors_{side}")
    if isinstance(raw, HandContactAnchors):
        return raw if raw.num_frames == num_frames else None
    if isinstance(raw, dict):
        try:
            raw_w = raw.get("weights")
            raw_u = raw.get("u_frac")
            anchors = HandContactAnchors(
                region_names=tuple(str(r) for r in raw["region_names"]),
                active=np.asarray(raw["active"], dtype=bool),
                points=np.asarray(raw["points"], dtype=np.float64),
                normals=np.asarray(raw["normals"], dtype=np.float64),
                weights=None if raw_w is None else np.asarray(raw_w, dtype=np.float64),
                u_frac=None if raw_u is None else np.asarray(raw_u, dtype=np.float64),
            )
            return anchors if anchors.num_frames == num_frames else None
        except (KeyError, TypeError, ValueError):
            return None
    return None


def extract_human_hand_keypoints(
    motion: Any,
    side: Side = "right",
) -> HumanHandData | None:
    """Extract canonical ``(T, 21, 3)`` hand keypoints from a :class:`Motion`.

    Resolution order:
    1. Explicit ``motion.meta[f"hand_keypoints_{side}"]`` with shape ``(T, 21, 3)``.
    2. SMPL-X / SMPL-H skeleton joints in ``motion.hierarchy`` (``{side}_wrist`` +
       ``{side}_{thumb,index,middle,ring,pinky}{1,2,3}``), paired with:
       a. exact ``motion.meta[f"hand_tips_{side}"]`` ``(T, 5, 3)`` if present, else
       b. distal-phalanx extrapolated tips ``p3 + 0.65 * (p3 - p2)``.

    Returns ``None`` when the clip has no finger data or has collapsed zero-length
    proxy finger bones (such as :mod:`hhtools.bodymodels.fallback`).
    """
    side_norm = _normalize_side(side)
    positions = np.asarray(motion.positions, dtype=np.float64)
    T = int(positions.shape[0])
    if T == 0:
        return None
    fps = float(getattr(motion, "framerate", 30.0) or 30.0)
    meta = dict(getattr(motion, "meta", None) or {})
    hierarchy = getattr(motion, "hierarchy", None)
    raw_names = (
        getattr(hierarchy, "bone_names", None) or getattr(hierarchy, "joint_names", None) or ()
    )
    names = list(raw_names)
    name_map = {n.lower(): i for i, n in enumerate(names)}
    forearm = _extract_forearm_dir(positions, name_map, side_norm)
    anchors = _extract_contact_anchors(meta, side_norm, T)

    # 1. Explicit 21-keypoint array in motion.meta.
    explicit = meta.get(f"hand_keypoints_{side_norm}")
    if explicit is not None:
        kp = np.asarray(explicit, dtype=np.float64)
        if kp.shape == (T, N_HAND_KEYPOINTS, 3) and _hand_span_is_valid(kp):
            return HumanHandData(
                side=side_norm,
                keypoints=kp,
                fps=fps,
                source="meta_keypoints",
                forearm_dir=forearm,
                anchors=anchors,
            )

    # 2. SMPL-X / SMPL-H finger joints in Motion.hierarchy.
    prefix = "left" if side_norm == "left" else "right"
    short = "l" if side_norm == "left" else "r"
    wrist_idx = _lookup_joint_index(
        name_map, (f"{prefix}_wrist", f"{short}_wrist", f"{prefix}hand", f"{prefix}_hand")
    )
    if wrist_idx is None:
        return None

    finger_indices: list[tuple[int, int, int]] = []
    for finger in FINGER_NAMES:
        f_alias = ("pinky", "little") if finger == "pinky" else (finger,)
        triple: list[int] = []
        for seg in (1, 2, 3):
            cands = tuple(
                cand
                for fa in f_alias
                for cand in (
                    f"{prefix}_{fa}{seg}",
                    f"{short}_{fa}{seg}",
                    f"{prefix}{fa}{seg}",
                    f"{prefix}_hand_{fa}{seg}",
                )
            )
            j_idx = _lookup_joint_index(name_map, cands)
            if j_idx is None:
                return None
            triple.append(j_idx)
        finger_indices.append((triple[0], triple[1], triple[2]))

    tips_raw = meta.get(f"hand_tips_{side_norm}")
    tips_arr: NDArray[np.float64] | None = None
    if tips_raw is not None:
        cand_tips = np.asarray(tips_raw, dtype=np.float64)
        if cand_tips.shape == (T, 5, 3) and np.all(np.isfinite(cand_tips)):
            tips_arr = cand_tips

    kp = np.empty((T, N_HAND_KEYPOINTS, 3), dtype=np.float64)
    kp[:, 0, :] = positions[:, wrist_idx, :]
    for fi, (j1, j2, j3) in enumerate(finger_indices):
        base = 1 + 4 * fi
        p1 = positions[:, j1, :]
        p2 = positions[:, j2, :]
        p3 = positions[:, j3, :]
        kp[:, base, :] = p1
        kp[:, base + 1, :] = p2
        kp[:, base + 2, :] = p3
        if tips_arr is not None:
            kp[:, base + 3, :] = tips_arr[:, fi, :]
        else:
            d23 = p3 - p2
            d12 = p2 - p1
            l23 = np.linalg.norm(d23, axis=-1, keepdims=True)
            ext = np.where(l23 > 1e-5, d23, d12)
            kp[:, base + 3, :] = p3 + _DISTAL_TIP_RATIO * ext

    if not _hand_span_is_valid(kp):
        return None
    source = "smpl_joints_with_tips" if tips_arr is not None else "smpl_joints_estimated_tips"
    return HumanHandData(
        side=side_norm,
        keypoints=kp,
        fps=fps,
        source=source,
        forearm_dir=forearm,
        anchors=anchors,
    )


def slice_motion_hand_meta(
    meta: dict[str, Any] | None,
    frame_slice: slice | NDArray[np.intp],
    *,
    expected_frames: int | None = None,
) -> dict[str, Any]:
    """Return a shallow copy of ``meta`` with per-frame hand arrays sliced consistently."""
    from hhtools.core.hand_meta import slice_motion_hand_meta as _core_slice

    return _core_slice(meta, frame_slice, expected_frames=expected_frames)  # type: ignore[arg-type]


__all__ = [
    "FINGER_NAMES",
    "HAND_CHAIN_EDGES",
    "HAND_FINGERTIP_INDICES",
    "N_HAND_KEYPOINTS",
    "HandContactAnchors",
    "HumanHandData",
    "Side",
    "extract_human_hand_keypoints",
    "slice_motion_hand_meta",
]
