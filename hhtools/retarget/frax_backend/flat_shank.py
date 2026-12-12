"""Flat shank orientation targets, before SO(3) input smoothing."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from scipy.spatial.transform import Rotation

from hhtools.retarget.frax_backend.arms import resolve_canonical_bone_indices

if TYPE_CHECKING:
    from hhtools.core.motion import Motion
    from hhtools.retarget.ik_mapping import IKMappingEntry


#: Minimum non-degenerate shank length (m) for robot and source knee→ankle axes.
_SHANK_AXIS_MIN_LENGTH_M = 1e-2
#: Per-frame local shank direction consistency thresholds (rad / fraction).
_SHANK_AXIS_CONSISTENCY_MAX_MEDIAN_RAD = math.radians(3.0)
_SHANK_AXIS_CONSISTENCY_INLIER_RAD = math.radians(5.0)
_SHANK_AXIS_CONSISTENCY_MIN_INLIER_FRAC = 0.8
#: Minimum dot product between robot and source-in-target axes (rejects near-opposite).
_SHANK_AXIS_MIN_DOT = -0.95


def _estimate_consistent_local_axis(
    d_local: NDArray[np.float64],
) -> NDArray[np.float64] | None:
    """Return a normalized robust unit direction if ``d_local`` ``(F, 3)`` is consistent."""
    arr = np.asarray(d_local, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3 or arr.shape[0] == 0 or not np.all(np.isfinite(arr)):
        return None
    norms = np.linalg.norm(arr, axis=1)
    if not np.all(np.isfinite(norms)) or np.any(norms < 1e-6):
        return None
    unit = arr / norms[:, None]
    med = np.median(unit, axis=0)
    med_norm = float(np.linalg.norm(med))
    if not math.isfinite(med_norm) or med_norm < 0.5:
        return None
    d_med = med / med_norm
    ang_err = np.arccos(np.clip(unit @ d_med, -1.0, 1.0))
    inliers = ang_err <= _SHANK_AXIS_CONSISTENCY_INLIER_RAD
    if (
        float(np.median(ang_err)) > _SHANK_AXIS_CONSISTENCY_MAX_MEDIAN_RAD
        or float(np.mean(inliers)) < _SHANK_AXIS_CONSISTENCY_MIN_INLIER_FRAC
    ):
        return None
    est = np.mean(unit[inliers], axis=0)
    est_norm = float(np.linalg.norm(est))
    if not math.isfinite(est_norm) or est_norm < 0.5:
        return None
    return est / est_norm


def _shortest_axis_rotation(
    from_axis: NDArray[np.float64],
    to_axis: NDArray[np.float64],
    blend: float,
) -> tuple[NDArray[np.float64], float] | None:
    """Shortest SO(3) rotation from ``from_axis`` toward ``to_axis`` scaled by ``blend``."""
    a = np.asarray(from_axis, dtype=np.float64).reshape(3)
    b = np.asarray(to_axis, dtype=np.float64).reshape(3)
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return None
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if not (math.isfinite(na) and math.isfinite(nb)) or na < 1e-9 or nb < 1e-9:
        return None
    a = a / na
    b = b / nb
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot <= _SHANK_AXIS_MIN_DOT:
        return None
    cross = np.cross(a, b)
    sin_a = float(np.linalg.norm(cross))
    angle = math.atan2(sin_a, dot)
    if not math.isfinite(angle) or angle <= 1e-9 or sin_a <= 1e-12:
        return None
    axis = cross / sin_a
    scaled = float(blend) * angle
    kx, ky, kz = float(axis[0]), float(axis[1]), float(axis[2])
    k_mat = np.array(
        [[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]],
        dtype=np.float64,
    )
    r_corr = (
        np.eye(3, dtype=np.float64)
        + math.sin(scaled) * k_mat
        + (1.0 - math.cos(scaled)) * (k_mat @ k_mat)
    )
    if not np.all(np.isfinite(r_corr)):
        return None
    return r_corr, scaled


def align_shank_targets(
    rmat: NDArray,
    *,
    targets: NDArray,
    weights: NDArray,
    entries: tuple[IKMappingEntry, ...],
    motion: Motion,
    n_init: int,
    n_real: int,
    source_quat: NDArray | None,
    aliases: Mapping[str, str] | None,
    robot_axes: dict[str, NDArray],
    blend: float,
) -> tuple[NDArray, dict[str, float]]:
    """Apply one constant correction per usable leg in the knee-local frame.

    Only real frames estimate the local axis. Padding inherits the endpoint
    corrections. Per-side metadata records the maximum requested angle.
    """
    if not robot_axes or n_real < 3 or n_init < 0 or n_init + n_real > len(rmat):
        return rmat, {}
    hierarchy = motion.hierarchy
    bones = tuple(hierarchy.bone_names)
    pos_src = np.asarray(motion.positions, dtype=np.float64)
    if pos_src.shape != (n_real, len(bones), 3) or source_quat is None:
        return rmat, {}
    sbq = np.asarray(source_quat, dtype=np.float64).reshape(-1)
    sbq_norm = float(np.linalg.norm(sbq))
    if sbq.size != 4 or not math.isfinite(sbq_norm) or sbq_norm < 1e-9:
        return rmat, {}
    r_sbq = Rotation.from_quat(sbq / sbq_norm).as_matrix()
    ids = resolve_canonical_bone_indices(bones, aliases, hierarchy=hierarchy)
    real_sl = slice(n_init, n_init + n_real)
    out = rmat
    applied_deg = {}
    for side, robot_axis in robot_axes.items():
        k_canon, a_canon = f"{side}_knee", f"{side}_ankle"
        cols = [i for i, e in enumerate(entries) if e.canonical_name == k_canon]
        if len(cols) != 1 or not np.any(weights[real_sl, cols[0]] > 0):
            continue
        knee_col = cols[0]
        k_idx, a_idx = ids.get(k_canon), ids.get(a_canon)
        if k_idx is None or a_idx is None or k_idx == a_idx:
            continue
        if bones.count(bones[k_idx]) != 1 or bones.count(bones[a_idx]) != 1:
            continue
        if aliases is not None and any(
            c not in bones and sum(1 for b in bones if aliases.get(b, b) == c) > 1
            for c in (k_canon, a_canon)
        ):
            continue

        p_knee = pos_src[:, k_idx, :]
        p_ankle = pos_src[:, a_idx, :]
        q_knee_all = targets[:, knee_col, 3:7]
        r_knee_real = rmat[real_sl, knee_col]
        if not (
            np.all(np.isfinite(p_knee))
            and np.all(np.isfinite(p_ankle))
            and np.all(np.isfinite(q_knee_all))
            and np.all(np.isfinite(r_knee_real))
        ):
            continue
        if np.any(np.linalg.norm(q_knee_all, axis=1) < 1e-9):
            continue

        v_solver = (p_ankle - p_knee) @ r_sbq.T
        v_norms = np.linalg.norm(v_solver, axis=1)
        if not np.all(np.isfinite(v_norms)) or np.any(v_norms < _SHANK_AXIS_MIN_LENGTH_M):
            continue
        u_solver = v_solver / v_norms[:, None]
        d_local = np.einsum("fji,fj->fi", r_knee_real, u_solver)
        src_in_tgt = _estimate_consistent_local_axis(d_local)
        if src_in_tgt is None:
            continue

        rot_res = _shortest_axis_rotation(robot_axis, src_in_tgt, blend)
        if rot_res is None:
            continue
        r_corr, applied_rad = rot_res

        if out is rmat:
            out = rmat.copy()
        out[:, knee_col] = rmat[:, knee_col] @ r_corr
        applied_deg[side] = round(math.degrees(applied_rad), 4)
    return out, applied_deg
