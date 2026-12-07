# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
#
# Rigid grasp object feedback and rest_hold stabilization adapted from EMR
# (Apache-2.0): https://github.com/Beat-in-our-hearts/EMR
"""Optional rigid-grasp object pose feedback and ``rest_hold`` stabilization.

During human-to-robot object manipulation (HOI), morphological differences
between the human and robot arms cause the solved robot hands to drift slightly
relative to the raw scaled object trajectory.  :func:`refine_grasped_object_poses`
optionally derives ``refined_object_poses`` while preserving ``raw_object_poses``
untouched:

* **Rigid grasp feedback (single-hand and bimanual)**: within each contiguous
  contact episode, anchors an episode-constant rigid transform between the
  grasping robot hand(s) and the object, updates the object pose rigidly with
  clamped position/rotation deltas, and blends smoothly with a C^2 quintic ramp
  at grasp acquisition/release boundaries.
* **``rest_hold``**: during contiguous ungrasped resting intervals where linear
  and angular speed fall below rest thresholds, stabilizes mocap pose jitter to
  the episode median position and chordal-mean rotation.
* **Explicit provenance separation**: :meth:`ObjectFeedbackResult.to_meta_dict`
  records ``raw_object_poses`` and ``refined_object_poses`` as separate fields
  so downstream exporters and evaluators never confuse input and refined tracks.

This module has zero top-level ``jax``, ``frax``, ``mujoco``, ``torch``, or
``coacd`` imports.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

__all__ = [
    "ObjectFeedbackConfig",
    "ObjectFeedbackResult",
    "refine_grasped_object_poses",
]


@dataclass(frozen=True)
class ObjectFeedbackConfig:
    """Options controlling rigid grasp feedback and ``rest_hold``."""

    rest_hold: bool = True
    rest_speed_thresh_mps: float = 0.05
    rest_ang_speed_thresh_rps: float = 0.20
    rest_max_disp_m: float = 0.03
    rest_max_rot_rad: float = 0.15
    rest_min_frames: int = 4
    grasp_min_frames: int = 3
    min_grasp_object_motion_m: float = 0.005
    min_grasp_object_rot_rad: float = 0.03
    ramp_s: float = 0.12
    max_pos_correction_m: float = 0.08
    max_rot_correction_rad: float = 0.35

    def __post_init__(self) -> None:
        for fname in (
            "rest_speed_thresh_mps",
            "rest_ang_speed_thresh_rps",
            "rest_max_disp_m",
            "rest_max_rot_rad",
            "min_grasp_object_motion_m",
            "min_grasp_object_rot_rad",
            "ramp_s",
            "max_pos_correction_m",
            "max_rot_correction_rad",
        ):
            val = float(getattr(self, fname))
            if not math.isfinite(val) or val < 0.0:
                raise ValueError(f"ObjectFeedbackConfig.{fname} must be finite and >= 0")
        if int(self.rest_min_frames) < 1 or int(self.grasp_min_frames) < 1:
            raise ValueError("rest_min_frames and grasp_min_frames must be >= 1")


@dataclass(frozen=True)
class ObjectFeedbackResult:
    """Explicitly separated raw and refined object pose tracks + diagnostics."""

    #: Unmodified input object positions ``(T, K, 3)`` in the solver frame.
    raw_pos: NDArray[np.float64]
    #: Unmodified input object rotations ``(T, K, 3, 3)`` in the solver frame.
    raw_rot: NDArray[np.float64]
    #: Refined object positions ``(T, K, 3)`` after grasp feedback & rest_hold.
    refined_pos: NDArray[np.float64]
    #: Refined object rotations ``(T, K, 3, 3)`` after grasp feedback & rest_hold.
    refined_rot: NDArray[np.float64]
    grasp_feedback_frames: int
    rest_hold_frames: int
    max_pos_delta_m: float
    max_rot_delta_rad: float
    changed: bool

    def to_meta_dict(
        self,
        *,
        object_names: Sequence[str] = (),
        include_tracks: bool = True,
    ) -> dict[str, Any]:
        """Serialize diagnostics + distinct ``raw_object_poses`` / ``refined_object_poses``."""
        T, K = int(self.raw_pos.shape[0]), int(self.raw_pos.shape[1])
        names = [str(object_names[k]) if k < len(object_names) else f"object_{k}" for k in range(K)]
        out: dict[str, Any] = {
            "changed": bool(self.changed),
            "grasp_feedback_frames": int(self.grasp_feedback_frames),
            "rest_hold_frames": int(self.rest_hold_frames),
            "max_pos_delta_m": float(self.max_pos_delta_m),
            "max_rot_delta_rad": float(self.max_rot_delta_rad),
            "object_names": names,
        }
        if include_tracks and T > 0 and K > 0:
            raw_quats = np.stack(
                [Rotation.from_matrix(self.raw_rot[:, k]).as_quat() for k in range(K)], axis=1
            )
            ref_quats = np.stack(
                [Rotation.from_matrix(self.refined_rot[:, k]).as_quat() for k in range(K)], axis=1
            )
            out["raw_object_poses"] = {
                "positions": self.raw_pos.astype(np.float32),
                "quaternions_xyzw": raw_quats.astype(np.float32),
            }
            out["refined_object_poses"] = {
                "positions": self.refined_pos.astype(np.float32),
                "quaternions_xyzw": ref_quats.astype(np.float32),
            }
        return out


def _quintic(u: NDArray[np.float64]) -> NDArray[np.float64]:
    x = np.clip(u, 0.0, 1.0)
    return x * x * x * (10.0 + x * (-15.0 + 6.0 * x))


def _contiguous_runs(mask: NDArray[np.bool_], min_len: int) -> list[tuple[int, int]]:
    m = np.asarray(mask, dtype=bool).reshape(-1)
    if m.size == 0 or not m.any():
        return []
    edges = np.diff(np.concatenate([[0], m.astype(np.int8), [0]]))
    starts = np.flatnonzero(edges == 1)
    ends = np.flatnonzero(edges == -1)
    return [(int(a), int(b)) for a, b in zip(starts, ends, strict=True) if int(b - a) >= min_len]


def _chordal_mean_rotation(rots: NDArray[np.float64]) -> NDArray[np.float64]:
    """Frobenius / chordal L2 mean on ``SO(3)`` via SVD projection."""
    m = np.mean(rots, axis=0)
    u, _, vt = np.linalg.svd(m)
    d = 1.0 if float(np.linalg.det(u @ vt)) >= 0.0 else -1.0
    return u @ np.diag([1.0, 1.0, d]) @ vt


def _blend_rotation(
    r0: NDArray[np.float64], r1: NDArray[np.float64], alpha: float
) -> NDArray[np.float64]:
    """Geodesic SLERP from ``r0`` to ``r1`` by scalar ``alpha`` in ``[0, 1]``."""
    a = float(np.clip(alpha, 0.0, 1.0))
    if a <= 0.0:
        return r0.copy()
    if a >= 1.0:
        return r1.copy()
    delta = Rotation.from_matrix(r0.T @ r1).as_rotvec()
    return r0 @ Rotation.from_rotvec(a * delta).as_matrix()


def _clamp_pose_delta(
    raw_p: NDArray[np.float64],
    raw_r: NDArray[np.float64],
    pred_p: NDArray[np.float64],
    pred_r: NDArray[np.float64],
    max_pos: float,
    max_rot: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    dp = pred_p - raw_p
    dp_norm = float(np.linalg.norm(dp))
    if dp_norm > max_pos and dp_norm > 1e-12:
        p_out = raw_p + dp * (max_pos / dp_norm)
    else:
        p_out = pred_p.copy()

    rv = Rotation.from_matrix(raw_r.T @ pred_r).as_rotvec()
    ang = float(np.linalg.norm(rv))
    if ang > max_rot and ang > 1e-12:
        r_out = raw_r @ Rotation.from_rotvec(rv * (max_rot / ang)).as_matrix()
    else:
        r_out = pred_r.copy()
    return p_out, r_out


def _bimanual_frame(
    p0: NDArray[np.float64],
    r0: NDArray[np.float64],
    p1: NDArray[np.float64],
    r1: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Symmetric rigid frame anchored between two grasping hands."""
    mid = 0.5 * (p0 + p1)
    chord = p1 - p0
    chord_len = float(np.linalg.norm(chord))
    r_avg = _chordal_mean_rotation(np.stack([r0, r1], axis=0))
    if chord_len < 1e-4:
        return mid, r_avg
    ex = chord / chord_len
    ref_z = r_avg[:, 2]
    ez = ref_z - float(np.dot(ref_z, ex)) * ex
    ez_norm = float(np.linalg.norm(ez))
    if ez_norm < 1e-4:
        alt = r_avg[:, 1]
        ez = alt - float(np.dot(alt, ex)) * ex
        ez_norm = float(np.linalg.norm(ez))
    if ez_norm < 1e-6:
        return mid, r_avg
    ez = ez / ez_norm
    ey = np.cross(ez, ex)
    ey_norm = float(np.linalg.norm(ey))
    if ey_norm < 1e-6:
        return mid, r_avg
    ey = ey / ey_norm
    ez = np.cross(ex, ey)
    return mid, np.column_stack([ex, ey, ez])


def _episode_ramp_weights(
    start: int, end: int, total_frames: int, ramp_frames: int
) -> NDArray[np.float64]:
    length = end - start
    w = np.ones(length, dtype=np.float64)
    if ramp_frames <= 0 or length <= 1:
        return w
    r = min(ramp_frames, max(1, length // 2))
    curve = _quintic((np.arange(r, dtype=np.float64) + 0.5) / float(r))
    if start > 0:
        w[:r] = np.minimum(w[:r], curve)
    if end < total_frames:
        w[-r:] = np.minimum(w[-r:], curve[::-1])
    return w


def _translation_excursion(pts: NDArray[np.float64]) -> float:
    """Maximum pairwise Euclidean excursion across a ``(L, 3)`` trajectory segment."""
    n = int(pts.shape[0])
    if n <= 1:
        return 0.0
    if n <= 256:
        diffs = pts[:, None, :] - pts[None, :, :]
        return float(np.linalg.norm(diffs, axis=-1).max())
    # Exact diameter of a 3-D point set is achieved by vertices of its convex hull.
    try:
        from scipy.spatial import ConvexHull, QhullError

        hull = ConvexHull(pts)
        ext = pts[hull.vertices]
        if ext.shape[0] <= 256:
            diffs = ext[:, None, :] - ext[None, :, :]
            return float(np.linalg.norm(diffs, axis=-1).max())
    except (QhullError, ValueError):
        pass
    # Fallback for collinear / coplanar / huge hulls: endpoints + axis extrema + stride sample.
    sel = {0, n - 1}
    for ax in range(3):
        sel.add(int(np.argmin(pts[:, ax])))
        sel.add(int(np.argmax(pts[:, ax])))
    stride = max(1, n // 128)
    sel.update(range(0, n, stride))
    sub = pts[sorted(sel)]
    diffs = sub[:, None, :] - pts[None, :, :]
    return float(np.linalg.norm(diffs, axis=-1).max())


def _rotation_excursion(rots: NDArray[np.float64]) -> float:
    """Maximum pairwise SO(3) geodesic angle (rad) across a ``(L, 3, 3)`` segment."""
    n = int(rots.shape[0])
    if n <= 1:
        return 0.0
    quats = Rotation.from_matrix(rots).as_quat()  # (L, 4) unit quaternions
    if n <= 512:
        dots = np.abs(quats @ quats.T)
        min_dot = float(np.clip(dots.min(), 0.0, 1.0))
        return float(2.0 * np.arccos(min_dot))
    mean_r = _chordal_mean_rotation(rots)
    mean_q = Rotation.from_matrix(mean_r).as_quat()
    far_idx = int(np.argmin(np.abs(quats @ mean_q)))
    sel = sorted({0, n - 1, far_idx, *range(0, n, max(1, n // 192))})
    dots = np.abs(quats[sel] @ quats.T)
    min_dot = float(np.clip(dots.min(), 0.0, 1.0))
    return float(2.0 * np.arccos(min_dot))


def refine_grasped_object_poses(
    raw_pos: NDArray[np.float64],
    raw_rot: NDArray[np.float64],
    hand_pos: NDArray[np.float64],
    hand_rot: NDArray[np.float64],
    contact_mask: NDArray[np.bool_],
    fps: float,
    *,
    config: ObjectFeedbackConfig | None = None,
) -> ObjectFeedbackResult:
    """Compute rigid-grasp refined object poses and ``rest_hold`` stabilization.

    Args:
        raw_pos: ``(T, K, 3)`` input object positions (never mutated).
        raw_rot: ``(T, K, 3, 3)`` input object rotation matrices (never mutated).
        hand_pos: ``(T, H, 3)`` solved robot hand world positions.
        hand_rot: ``(T, H, 3, 3)`` solved robot hand world rotation matrices.
        contact_mask: ``(T, H, K)`` boolean mask indicating hand ``h`` grasps object ``k``.
        fps: Frame rate (Hz).
        config: Optional :class:`ObjectFeedbackConfig`.
    """
    cfg = config or ObjectFeedbackConfig()
    rp = np.array(raw_pos, dtype=np.float64, copy=True)
    rr = np.array(raw_rot, dtype=np.float64, copy=True)
    hp = np.asarray(hand_pos, dtype=np.float64)
    hr = np.asarray(hand_rot, dtype=np.float64)
    cm = np.asarray(contact_mask, dtype=bool)

    if rp.ndim != 3 or rp.shape[2] != 3:
        raise ValueError(f"raw_pos must have shape (T, K, 3), got {rp.shape}")
    T, K, _ = rp.shape
    if rr.shape != (T, K, 3, 3):
        raise ValueError(f"raw_rot shape {rr.shape} != {(T, K, 3, 3)}")
    H = int(hp.shape[1]) if hp.ndim == 3 else 0
    if T == 0 or K == 0:
        return ObjectFeedbackResult(
            raw_pos=rp,
            raw_rot=rr,
            refined_pos=rp.copy(),
            refined_rot=rr.copy(),
            grasp_feedback_frames=0,
            rest_hold_frames=0,
            max_pos_delta_m=0.0,
            max_rot_delta_rad=0.0,
            changed=False,
        )
    if hp.shape != (T, H, 3) or hr.shape != (T, H, 3, 3) or cm.shape != (T, H, K):
        raise ValueError("hand_pos, hand_rot, and contact_mask shapes must match (T, H, ...)")

    safe_fps = max(float(fps), 1e-6)
    ramp_frames = int(round(cfg.ramp_s * safe_fps))
    ref_p = rp.copy()
    ref_r = rr.copy()
    grasp_frames = 0
    rest_frames = 0

    for k in range(K):
        # 1. Rigid grasp feedback episodes — split strictly on changes in active hand set
        #    so a free hand during a left->right hand-off never drags the object.
        grasped_mask = np.zeros(T, dtype=bool)
        hand_segments: list[tuple[int, int, tuple[int, ...]]] = []
        if H > 0:
            # Bridge brief 1..(grasp_min_frames-1) single-hand dropouts inside a multi-hand
            # carry so transient sensor/IK flicker does not split a continuous grasp or break
            # a hand-off chain.
            cm_k = cm[:, :, k].copy()
            any_hand_k = cm_k.any(axis=1)
            max_dropout = max(0, int(cfg.grasp_min_frames) - 1)
            if max_dropout > 0 and H >= 2:
                for h in range(H):
                    t_d = 0
                    while t_d < T:
                        if cm_k[t_d, h]:
                            t_d += 1
                            continue
                        t_d1 = t_d + 1
                        while t_d1 < T and not cm_k[t_d1, h]:
                            t_d1 += 1
                        if (
                            t_d > 0
                            and t_d1 < T
                            and (t_d1 - t_d) <= max_dropout
                            and cm_k[t_d - 1, h]
                            and cm_k[t_d1, h]
                            and bool(any_hand_k[t_d:t_d1].all())
                        ):
                            cm_k[t_d:t_d1, h] = True
                        t_d = t_d1

            t_idx = 0
            while t_idx < T:
                active_t = tuple(int(h) for h in range(H) if cm_k[t_idx, h])
                if not active_t:
                    t_idx += 1
                    continue
                t_end = t_idx + 1
                while t_end < T:
                    next_active = tuple(int(h) for h in range(H) if cm_k[t_end, h])
                    if next_active != active_t:
                        break
                    t_end += 1
                if (t_end - t_idx) >= int(cfg.grasp_min_frames):
                    hand_segments.append((t_idx, t_end, active_t))
                t_idx = t_end

        # Group contiguous hand-set segments into manipulation episodes to gate static props:
        # a completely stationary prop (table/support surface) is never moved by leaning hands.
        obj_any_grasp = np.zeros(T, dtype=bool)
        for a, b, _ in hand_segments:
            obj_any_grasp[a:b] = True
        moving_episodes: list[tuple[int, int]] = []
        for ea, eb in _contiguous_runs(obj_any_grasp, int(cfg.grasp_min_frames)):
            ep_p = rp[ea:eb, k]
            ep_disp = float(np.linalg.norm(ep_p - ep_p[0:1], axis=-1).max())
            ep_drot = np.einsum("ji,tjk->tik", rr[ea, k], rr[ea:eb, k])
            ep_ang = float(np.linalg.norm(Rotation.from_matrix(ep_drot).as_rotvec(), axis=-1).max())
            if (
                ep_disp >= float(cfg.min_grasp_object_motion_m)
                or ep_ang >= float(cfg.min_grasp_object_rot_rad)
            ):
                moving_episodes.append((ea, eb))

        moving_segments = [
            (a, b, ah)
            for a, b, ah in hand_segments
            if any(ea <= a and b <= eb for ea, eb in moving_episodes)
        ]

        prev_seg_end = -1
        for seg_i, (a, b, active_hands) in enumerate(moving_segments):
            grasped_mask[a:b] = True

            frame_o: list[NDArray[np.float64]] = []
            frame_r: list[NDArray[np.float64]] = []
            for t in range(a, b):
                if len(active_hands) >= 2:
                    h0, h1 = active_hands[0], active_hands[1]
                    fo, fr = _bimanual_frame(hp[t, h0], hr[t, h0], hp[t, h1], hr[t, h1])
                else:
                    h0 = active_hands[0]
                    fo, fr = hp[t, h0], hr[t, h0]
                frame_o.append(fo)
                frame_r.append(fr)

            # Anchor rigid hand-to-object attachment at segment acquisition.
            # On a direct hand-off (prev_seg_end == a), carry the previous frame's
            # correction forward onto the current raw pose at frame ``a`` so the
            # hand-off stays continuous without dropping the a-1 -> a carry step.
            if prev_seg_end == a and a > 0:
                anchor_p = rp[a, k] + (ref_p[a - 1, k] - rp[a - 1, k])
                anchor_r = rr[a, k] @ (rr[a - 1, k].T @ ref_r[a - 1, k])
                p_rel = frame_r[0].T @ (anchor_p - frame_o[0])
                r_rel = frame_r[0].T @ anchor_r
                handoff_in = True
            else:
                anchor_n = min(2, b - a)
                rel_ps = np.stack(
                    [frame_r[i].T @ (rp[a + i, k] - frame_o[i]) for i in range(anchor_n)], axis=0
                )
                rel_rs = np.stack([frame_r[i].T @ rr[a + i, k] for i in range(anchor_n)], axis=0)
                p_rel = np.mean(rel_ps, axis=0)
                r_rel = _chordal_mean_rotation(rel_rs)
                handoff_in = False

            weights = _episode_ramp_weights(a, b, T, ramp_frames)
            if handoff_in and ramp_frames > 0:
                # Keep full weight across hand-off entry (already anchored continuously).
                m_in = min(ramp_frames, b - a)
                weights[:m_in] = 1.0
            # Keep full weight across hand-off exit if another moving segment immediately follows.
            next_starts_at_b = (
                seg_i + 1 < len(moving_segments) and moving_segments[seg_i + 1][0] == b
            )
            if next_starts_at_b and ramp_frames > 0:
                m_out = min(ramp_frames, b - a)
                weights[-m_out:] = 1.0

            for i in range(b - a):
                t = a + i
                pred_p = frame_o[i] + frame_r[i] @ p_rel
                pred_r = frame_r[i] @ r_rel
                clamped_p, clamped_r = _clamp_pose_delta(
                    rp[t, k],
                    rr[t, k],
                    pred_p,
                    pred_r,
                    cfg.max_pos_correction_m,
                    cfg.max_rot_correction_rad,
                )
                w = float(weights[i])
                ref_p[t, k] = (1.0 - w) * rp[t, k] + w * clamped_p
                ref_r[t, k] = _blend_rotation(rr[t, k], clamped_r, w)
            grasp_frames += b - a
            prev_seg_end = b

        # 2. rest_hold stabilization on ungrasped stationary intervals
        # Evaluate speed within each contiguous ungrasped segment over a ~0.15 s
        # window AND require bounded total displacement/rotation so slow sustained
        # motion is never erased and clamps are strictly honored.
        if cfg.rest_hold and T >= 2:
            half_w = max(1, int(round(0.075 * safe_fps)))
            is_rest = np.zeros(T, dtype=bool)
            for u0, u1 in _contiguous_runs(~grasped_mask, int(cfg.rest_min_frames)):
                seg_len = u1 - u0
                if seg_len < 2:
                    continue
                seg_p = rp[u0:u1, k]
                if seg_len >= 3:
                    pad_p = np.pad(seg_p, ((1, 1), (0, 0)), mode="edge")
                    seg_p = (pad_p[:-2] + pad_p[1:-1] + pad_p[2:]) / 3.0
                idx_seg = np.arange(seg_len, dtype=np.int64)
                lo_rel = np.maximum(idx_seg - half_w, 0)
                hi_rel = np.minimum(idx_seg + half_w, seg_len - 1)
                dt_win = np.maximum((hi_rel - lo_rel).astype(np.float64), 1.0) / safe_fps
                lin_v = np.linalg.norm(seg_p[hi_rel] - seg_p[lo_rel], axis=-1) / dt_win
                drot = np.einsum("tji,tjk->tik", rr[u0 + lo_rel, k], rr[u0 + hi_rel, k])
                ang_v = np.linalg.norm(Rotation.from_matrix(drot).as_rotvec(), axis=-1) / dt_win
                is_rest[u0:u1] = (lin_v <= cfg.rest_speed_thresh_mps) & (
                    ang_v <= cfg.rest_ang_speed_thresh_rps
                )
            for r0, r1 in _contiguous_runs(is_rest, int(cfg.rest_min_frames)):
                hold_p = np.median(rp[r0:r1, k], axis=0)
                hold_r = _chordal_mean_rotation(rr[r0:r1, k])
                # Measure full interval excursion (diameter) rather than half-span from median
                # so monotonic drifts exceeding rest_max_disp_m / rest_max_rot_rad are preserved.
                seg_disp_exc = _translation_excursion(rp[r0:r1, k])
                seg_rot_exc = _rotation_excursion(rr[r0:r1, k])
                if seg_disp_exc > float(cfg.rest_max_disp_m) or seg_rot_exc > float(
                    cfg.rest_max_rot_rad
                ):
                    continue
                weights = _episode_ramp_weights(r0, r1, T, ramp_frames)
                for i in range(r1 - r0):
                    t = r0 + i
                    clamped_p, clamped_r = _clamp_pose_delta(
                        rp[t, k],
                        rr[t, k],
                        hold_p,
                        hold_r,
                        cfg.max_pos_correction_m,
                        cfg.max_rot_correction_rad,
                    )
                    w = float(weights[i])
                    ref_p[t, k] = (1.0 - w) * rp[t, k] + w * clamped_p
                    ref_r[t, k] = _blend_rotation(rr[t, k], clamped_r, w)
                rest_frames += r1 - r0

    pos_delta = np.linalg.norm(ref_p - rp, axis=-1)
    max_pos_delta = float(pos_delta.max()) if pos_delta.size else 0.0
    rel_all = np.einsum("tkji,tkjl->tkil", rp_rot := rr, ref_r).reshape(-1, 3, 3)
    _ = rp_rot
    rot_angles = np.linalg.norm(Rotation.from_matrix(rel_all).as_rotvec(), axis=-1)
    max_rot_delta = float(rot_angles.max()) if rot_angles.size else 0.0
    changed = bool(max_pos_delta > 1e-9 or max_rot_delta > 1e-9)

    return ObjectFeedbackResult(
        raw_pos=rp,
        raw_rot=rr,
        refined_pos=ref_p,
        refined_rot=ref_r,
        grasp_feedback_frames=grasp_frames,
        rest_hold_frames=rest_frames,
        max_pos_delta_m=max_pos_delta,
        max_rot_delta_rad=max_rot_delta,
        changed=changed,
    )
