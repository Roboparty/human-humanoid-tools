# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
# Adapted in part from Extreme Motion Retargeting (EMR, Apache-2.0).
"""Bimanual mirroring and alternating half-split two-hand clearance (pure NumPy + lazy JAX).

Zero heavy top-level imports.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from hhtools.retarget.dexterous.model import DexterousHandModel

# Reflection across the world YZ plane (flips X).
MIRROR_X: NDArray[np.float64] = np.diag([-1.0, 1.0, 1.0])

ROBOT_LOCAL_MIRROR: dict[str, NDArray[np.float64]] = {
    "sharpa_wave": np.diag([1.0, -1.0, 1.0]),
    "unitree_dex5": np.diag([1.0, 1.0, -1.0]),
    "wuji_hand2": np.diag([1.0, -1.0, 1.0]),
    "rp_hand": np.diag([1.0, -1.0, 1.0]),
}

LEFT_NEGATED_JOINTS: dict[str, tuple[str, ...]] = {
    "unitree_dex5": ("Roll_12R", "Roll_21R", "Roll_31R", "Roll_41R", "Roll_51R"),
}


def mirror_points(pts: NDArray[np.float64]) -> NDArray[np.float64]:
    """Reflect world points ``(..., 3)`` across the YZ plane (``MIRROR_X``)."""
    return np.asarray(pts, dtype=np.float64) @ MIRROR_X


def mirror_pose(
    poses: NDArray[np.float64],
    local_mirror: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Reflect ``(..., 4, 4)`` poses: ``R' = W R M``, ``t' = W t``."""
    M = MIRROR_X if local_mirror is None else np.asarray(local_mirror, dtype=np.float64)
    P = np.asarray(poses, dtype=np.float64).copy()
    P[..., :3, :3] = MIRROR_X @ P[..., :3, :3] @ M
    P[..., :3, 3] = P[..., :3, 3] @ MIRROR_X
    return P


def left_from_mirrored(
    q_mirrored: NDArray[np.float64],
    *,
    local_mirror: NDArray[np.float64] | None = None,
    joint_names: Sequence[str] | None = None,
    negated_joints: Sequence[str] = (),
) -> NDArray[np.float64]:
    """Map mirrored-scene right-hand ``q [T, 6 + n]`` back to world left-hand ``q``."""
    q = np.asarray(q_mirrored, dtype=np.float64)
    M = (
        np.diag([1.0, -1.0, 1.0])
        if local_mirror is None
        else np.asarray(local_mirror, dtype=np.float64)
    )
    R = MIRROR_X @ Rotation.from_rotvec(q[:, 3:6]).as_matrix() @ M
    theta = q[:, 6:].copy()
    if negated_joints:
        if joint_names is None:
            raise ValueError(
                "left_from_mirrored requires joint_names when negated_joints is non-empty"
            )
        jlist = list(joint_names)
        for name in negated_joints:
            if name in jlist:
                theta[:, jlist.index(name)] *= -1.0
    return np.concatenate([q[:, :3] @ MIRROR_X, Rotation.from_matrix(R).as_rotvec(), theta], axis=1)


def segment_distance_np(
    p0: NDArray[np.float64],
    p1: NDArray[np.float64],
    q0: NDArray[np.float64],
    q1: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Exact segment-segment Euclidean distance (broadcast over leading axes)."""
    d1 = p1 - p0
    d2 = q1 - q0
    r = p0 - q0
    a = np.sum(d1 * d1, axis=-1)
    e = np.sum(d2 * d2, axis=-1)
    b = np.sum(d1 * d2, axis=-1)
    c = np.sum(d1 * r, axis=-1)
    f = np.sum(d2 * r, axis=-1)
    den = np.maximum(a * e - b * b, 1e-18)
    s = np.clip((b * f - c * e) / den, 0.0, 1.0)
    t = np.clip((b * s + f) / np.maximum(e, 1e-18), 0.0, 1.0)
    s = np.clip((b * t - c) / np.maximum(a, 1e-18), 0.0, 1.0)
    return np.linalg.norm(p0 + d1 * s[..., None] - q0 - d2 * t[..., None], axis=-1)


def hand_capsules_world(
    hand: DexterousHandModel,
    q: NDArray[np.float64],
    *,
    mirror_world: bool = False,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return ``(p0 [T, C, 3], p1 [T, C, 3], r [C])`` of ``hand``'s capsules in world frame."""
    from hhtools.retarget.frax_backend._jax_env import configure_jax

    configure_jax()
    import jax
    import jax.numpy as jnp

    qq = np.atleast_2d(np.asarray(q, dtype=np.float64))
    rot_xyzw = Rotation.from_rotvec(qq[:, 3:6]).as_quat()
    x = np.concatenate([qq[:, :3], rot_xyzw[:, [3, 0, 1, 2]], qq[:, 6:]], axis=1)
    poses_fn = jax.jit(jax.vmap(hand.coupled.link_poses))
    P = np.asarray(poses_fn(jnp.asarray(x)), dtype=np.float64)
    Tc = P[:, hand.capsule_link_index]
    a = np.einsum("tcij,cj->tci", Tc[..., :3, :3], hand.geometry.capsule_p0) + Tc[..., :3, 3]
    b = np.einsum("tcij,cj->tci", Tc[..., :3, :3], hand.geometry.capsule_p1) + Tc[..., :3, 3]
    if mirror_world:
        a = a @ MIRROR_X
        b = b @ MIRROR_X
    return a, b, np.asarray(hand.geometry.capsule_radius, dtype=np.float64)


def hand_gap_mm(
    right_hand: DexterousHandModel,
    q_right: NDArray[np.float64],
    left_hand: DexterousHandModel,
    q_left: NDArray[np.float64],
    *,
    left_is_mirrored: bool = False,
) -> NDArray[np.float64]:
    """Smallest inter-hand capsule gap (mm, negative = overlap) per frame ``(T,)``."""
    ra, rb, rr = hand_capsules_world(right_hand, q_right, mirror_world=False)
    la, lb, lr = hand_capsules_world(left_hand, q_left, mirror_world=left_is_mirrored)
    d = segment_distance_np(ra[:, :, None], rb[:, :, None], la[:, None], lb[:, None])
    gap = d - rr[None, :, None] - lr[None, None, :]
    return gap.reshape(len(gap), -1).min(axis=1) * 1000.0


def other_hand_capsules(
    own_hand: DexterousHandModel,
    q_own: NDArray[np.float64],
    other_hand: DexterousHandModel,
    q_other: NDArray[np.float64],
    *,
    margin_mm: float = 4.0,
    mirror_other: bool = False,
    overlap_split: float = 0.5,
) -> dict[str, NDArray[np.float64]]:
    """Build obstacle capsules of ``other_hand`` in ``own_hand``'s frame.

    When ``overlap_split > 0`` (default ``0.5`` for the first hand in a Gauss-Seidel round),
    each obstacle capsule ``j`` gets effective radius
    ``max(r_j + (1 - overlap_split) * margin - overlap_split * overlap_j, 0)``, so the first
    hand yields half the overlap plus half the margin, and the second hand (``overlap_split=0``)
    clears the exact remaining gap against the updated first hand without trading places.
    """
    oa, ob, orad = hand_capsules_world(own_hand, q_own, mirror_world=False)
    a, b, r = hand_capsules_world(other_hand, q_other, mirror_world=mirror_other)
    d = segment_distance_np(oa[:, :, None], ob[:, :, None], a[:, None], b[:, None])
    gap = d - orad[None, :, None] - r[None, None, :]  # (T, C_own, C_other)
    overlap = np.maximum(-gap, 0.0).max(axis=1)  # (T, C_other)
    s = float(np.clip(overlap_split, 0.0, 1.0))
    r_eff = np.maximum(r[None, :] + (1.0 - s) * 1e-3 * float(margin_mm) - s * overlap, 0.0)
    return {"p0": a, "p1": b, "r": r_eff}


def solve_bimanual_alternating(
    right_hand: DexterousHandModel,
    left_hand: DexterousHandModel,
    solve_right: Callable[[dict[str, NDArray[np.float64]] | None], Any],
    solve_left: Callable[[dict[str, NDArray[np.float64]] | None], Any],
    *,
    margin_mm: float = 4.0,
    max_rounds: int = 2,
    left_is_mirrored: bool = False,
) -> tuple[Any, Any, dict[str, Any]]:
    """Run independent round 0 then Gauss-Seidel alternating clearance rounds if hands overlap."""
    res_r = solve_right(None)
    res_l = solve_left(None)
    gap0 = hand_gap_mm(right_hand, res_r.q, left_hand, res_l.q, left_is_mirrored=left_is_mirrored)
    min_gap0 = float(gap0.min())
    rounds_run = 0

    for _ in range(int(max_rounds)):
        gap_cur = hand_gap_mm(
            right_hand, res_r.q, left_hand, res_l.q, left_is_mirrored=left_is_mirrored
        )
        if float(gap_cur.min()) >= float(margin_mm) - 0.5:
            break
        # Step 1: right hand yields half the current overlap + half the target margin.
        obs_for_r = other_hand_capsules(
            right_hand,
            res_r.q,
            left_hand,
            res_l.q,
            margin_mm=margin_mm,
            mirror_other=left_is_mirrored,
            overlap_split=0.5,
        )
        res_r = solve_right(obs_for_r)
        # Step 2: left hand clears the full remaining gap against the updated right hand.
        gap_mid = hand_gap_mm(
            right_hand, res_r.q, left_hand, res_l.q, left_is_mirrored=left_is_mirrored
        )
        if float(gap_mid.min()) < float(margin_mm) - 0.5:
            obs_for_l = other_hand_capsules(
                left_hand,
                res_l.q,
                right_hand,
                res_r.q,
                margin_mm=margin_mm,
                mirror_other=left_is_mirrored,
                overlap_split=0.0,
            )
            res_l = solve_left(obs_for_l)
        rounds_run += 1

    gap_final = hand_gap_mm(
        right_hand, res_r.q, left_hand, res_l.q, left_is_mirrored=left_is_mirrored
    )
    diag = {
        "bimanual_rounds": rounds_run,
        "min_inter_hand_gap_before_mm": min_gap0,
        "min_inter_hand_gap_after_mm": float(gap_final.min()),
    }
    return res_r, res_l, diag


__all__ = [
    "LEFT_NEGATED_JOINTS",
    "MIRROR_X",
    "ROBOT_LOCAL_MIRROR",
    "hand_capsules_world",
    "hand_gap_mm",
    "left_from_mirrored",
    "mirror_points",
    "mirror_pose",
    "other_hand_capsules",
    "segment_distance_np",
    "solve_bimanual_alternating",
]
