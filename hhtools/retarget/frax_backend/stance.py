# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
#
# Foot contact detection, quintic stance locking, and NoSlipTask formulations
# adapted from EMR (Apache-2.0): https://github.com/Beat-in-our-hearts/EMR
"""Stance contact detection, C^2 stance target locking, and QP NoSlipTask.

All preprocessing utilities (:func:`detect_foot_contacts`,
:func:`contact_weights`, :func:`lock_stance_targets`,
:func:`estimate_robot_max_leg_reach`, :func:`extract_source_foot_positions`)
are pure NumPy with zero JAX / MuJoCo / frax imports at module import time.
:func:`make_no_slip_task` lazily imports ``jax`` and ``frax`` only when called.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from hhtools.core.motion import Motion

__all__ = [
    "contact_weights",
    "detect_foot_contacts",
    "estimate_robot_max_leg_reach",
    "extract_source_foot_positions",
    "lock_stance_targets",
    "make_no_slip_task",
]


def _quintic_smoothstep(u: NDArray[np.float64] | float) -> NDArray[np.float64] | float:
    t = np.clip(u, 0.0, 1.0)
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0)


def _xy_speed(pos: NDArray[np.float64], fps: float) -> NDArray[np.float64]:
    """Central-difference XY speed ``(F, 2)`` in m/s."""
    n = pos.shape[0]
    if n <= 1:
        return np.zeros((n, pos.shape[1]), dtype=np.float64)
    vel = np.empty_like(pos[:, :, :2], dtype=np.float64)
    vel[0] = (pos[1, :, :2] - pos[0, :, :2]) * fps
    vel[-1] = (pos[-1, :, :2] - pos[-2, :, :2]) * fps
    if n > 2:
        vel[1:-1] = (pos[2:, :, :2] - pos[:-2, :, :2]) * (0.5 * fps)
    speed = np.linalg.norm(vel, axis=-1)
    return np.where(np.isfinite(speed), speed, np.inf)


def _bridge_short_gaps(mask: NDArray[np.bool_], max_gap_frames: int) -> NDArray[np.bool_]:
    """Fill False runs of length ``<= max_gap_frames`` flanked by True on both sides."""
    out = mask.copy()
    n = len(out)
    if max_gap_frames <= 0 or n < 3:
        return out
    i = 0
    while i < n:
        if not out[i]:
            j = i
            while j < n and not out[j]:
                j += 1
            if i > 0 and j < n and (j - i) <= max_gap_frames:
                out[i:j] = True
            i = j
        else:
            i += 1
    return out


def _drop_short_stances(mask: NDArray[np.bool_], min_stance_frames: int) -> NDArray[np.bool_]:
    """Drop True runs shorter than ``min_stance_frames``."""
    out = mask.copy()
    n = len(out)
    if min_stance_frames <= 1 or n == 0:
        return out
    i = 0
    while i < n:
        if out[i]:
            j = i
            while j < n and out[j]:
                j += 1
            if (j - i) < min_stance_frames:
                out[i:j] = False
            i = j
        else:
            i += 1
    return out


def _pooled_ground_z(pos: NDArray[np.float64]) -> float:
    """Robust 5th-percentile Z across both feet so a permanently lifted foot never self-grounds."""
    zs = pos[:, :, 2].ravel()
    finite = zs[np.isfinite(zs)]
    if finite.size == 0:
        return 0.0
    if finite.size < 5:
        return float(np.min(finite))
    return float(np.percentile(finite, 5))


def detect_foot_contacts(
    ankle_pos: ArrayLike,
    *,
    fps: float,
    toe_pos: ArrayLike | None = None,
    enter_vel: float = 0.15,
    exit_vel: float = 0.25,
    enter_height: float = 0.04,
    exit_height: float = 0.07,
    min_stance_s: float = 0.06,
    max_gap_s: float = 0.05,
    ground_z_ankle: float | None = None,
    ground_z_toe: float | None = None,
) -> NDArray[np.bool_]:
    """Detect left/right foot stance intervals with enter/exit hysteresis.

    Supports both H2R (``ankle_pos`` + ``toe_pos``) and R2R (ankle-only,
    ``toe_pos=None``). When ``toe_pos`` is provided, a foot enters stance if
    *either* ankle or toe satisfies ``(height <= enter_height and speed <= enter_vel)``,
    and remains in stance while *either* satisfies the looser exit thresholds
    (capturing heel-strike through toe-off cleanly).

    Args:
        ankle_pos: ``(F, 2, 3)`` left/right ankle world positions (m).
        fps: Motion framerate (Hz, positive finite).
        toe_pos: Optional ``(F, 2, 3)`` left/right toe world positions (m).
        enter_vel, exit_vel: Horizontal speed enter/exit hysteresis (m/s).
        enter_height, exit_height: Ground-relative height enter/exit hysteresis (m).
        min_stance_s: Drop stance intervals shorter than this duration (s).
        max_gap_s: Merge swing gaps shorter than or equal to this duration (s).
        ground_z_ankle, ground_z_toe: Optional explicit baseline heights (m);
            when ``None``, estimated as the pooled 5th percentile across both feet.

    Returns:
        Boolean contact mask of shape ``(F, 2)`` (columns: ``[left, right]``).
    """
    safe_fps = float(fps)
    if not math.isfinite(safe_fps) or safe_fps <= 0.0:
        raise ValueError(f"fps must be positive and finite, got {fps!r}")
    if enter_vel < 0.0 or exit_vel < enter_vel:
        raise ValueError("require 0 <= enter_vel <= exit_vel")
    if enter_height < 0.0 or exit_height < enter_height:
        raise ValueError("require 0 <= enter_height <= exit_height")

    ank = np.asarray(ankle_pos, dtype=np.float64)
    if ank.ndim != 3 or ank.shape[1:] != (2, 3):
        raise ValueError(f"ankle_pos must have shape (F, 2, 3), got {ank.shape}")
    n = ank.shape[0]
    if n == 0:
        return np.zeros((0, 2), dtype=bool)

    z0_a = _pooled_ground_z(ank) if ground_z_ankle is None else float(ground_z_ankle)
    h_a = ank[:, :, 2] - z0_a
    v_a = _xy_speed(ank, safe_fps)
    enter_cond = (h_a <= enter_height) & (v_a <= enter_vel)
    stay_cond = (h_a <= exit_height) & (v_a <= exit_vel)

    if toe_pos is not None:
        toe = np.asarray(toe_pos, dtype=np.float64)
        if toe.shape != ank.shape:
            raise ValueError(f"toe_pos shape {toe.shape} must match ankle_pos {ank.shape}")
        z0_t = _pooled_ground_z(toe) if ground_z_toe is None else float(ground_z_toe)
        h_t = toe[:, :, 2] - z0_t
        v_t = _xy_speed(toe, safe_fps)
        enter_cond = enter_cond | ((h_t <= enter_height) & (v_t <= enter_vel))
        stay_cond = stay_cond | ((h_t <= exit_height) & (v_t <= exit_vel))

    max_gap_frames = max(0, int(round(max(0.0, float(max_gap_s)) * safe_fps)))
    min_stance_frames = max(1, int(round(max(0.0, float(min_stance_s)) * safe_fps)))
    if n < min_stance_frames:
        min_stance_frames = 1

    contacts = np.zeros((n, 2), dtype=bool)
    for side in range(2):
        raw = np.zeros(n, dtype=bool)
        active = False
        for t in range(n):
            if active:
                active = bool(stay_cond[t, side])
            else:
                active = bool(enter_cond[t, side])
            raw[t] = active
        bridged = _bridge_short_gaps(raw, max_gap_frames)
        contacts[:, side] = _drop_short_stances(bridged, min_stance_frames)
    return contacts


def _contiguous_runs(mask: NDArray[np.bool_]) -> list[tuple[int, int]]:
    """Return inclusive ``[(start, end), ...]`` index pairs for True runs in a 1D mask."""
    runs: list[tuple[int, int]] = []
    n = len(mask)
    i = 0
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            runs.append((i, j - 1))
            i = j
        else:
            i += 1
    return runs


def contact_weights(
    contacts: ArrayLike,
    *,
    fps: float,
    fade_s: float = 0.05,
) -> NDArray[np.float64]:
    """Smooth cosine fade-in / fade-out weights in ``[0, 1]`` for stance masks.

    Frames outside stance have weight strictly ``0.0``; interior stance frames
    (and clip boundaries that start/end already in stance) have weight ``1.0``;
    internal swing ↔ stance transitions ramp smoothly via
    ``0.5 * (1 - cos(pi * u))``.
    """
    safe_fps = float(fps)
    if not math.isfinite(safe_fps) or safe_fps <= 0.0:
        raise ValueError(f"fps must be positive and finite, got {fps!r}")
    mask = np.asarray(contacts, dtype=bool)
    if mask.ndim != 2 or mask.shape[1] != 2:
        raise ValueError(f"contacts must have shape (F, 2), got {mask.shape}")
    n = mask.shape[0]
    weights = np.zeros((n, 2), dtype=np.float64)
    if n == 0:
        return weights

    ramp = max(1, int(round(max(0.0, float(fade_s)) * safe_fps))) if fade_s > 0.0 else 0
    for side in range(2):
        for a, b in _contiguous_runs(mask[:, side]):
            weights[a : b + 1, side] = 1.0
            if ramp <= 0:
                continue
            if a > 0:
                end_in = min(b + 1, a + ramp)
                idx = np.arange(end_in - a, dtype=np.float64)
                u = (idx + 0.5) / float(ramp)
                w_in = 0.5 * (1.0 - np.cos(math.pi * np.clip(u, 0.0, 1.0)))
                weights[a:end_in, side] = np.minimum(weights[a:end_in, side], w_in)
            if b < n - 1:
                start_out = max(a, b - ramp + 1)
                idx = np.arange(b - start_out + 1, dtype=np.float64)
                u = (idx[::-1] + 0.5) / float(ramp)
                w_out = 0.5 * (1.0 - np.cos(math.pi * np.clip(u, 0.0, 1.0)))
                weights[start_out : b + 1, side] = np.minimum(
                    weights[start_out : b + 1, side], w_out
                )
    return weights


def extract_source_foot_positions(
    motion: Motion,
    *,
    source_to_canonical: Mapping[str, str] | None = None,
    is_r2r: bool = False,
) -> tuple[NDArray[np.float64] | None, NDArray[np.float64] | None]:
    """Extract ``(ankle_pos, toe_pos)`` each ``(F, 2, 3)`` from a source :class:`Motion`.

    Returns ``(None, None)`` if left/right ankles cannot be resolved. When
    ``is_r2r=True``, ``toe_pos`` is always ``None`` (source robots typically have
    rigid foot bodies without articulated human toes).
    """
    if motion.num_frames == 0:
        return None, None
    from hhtools.retarget.newton_basic.human_aliases import auto_source_to_canonical

    bones = tuple(motion.hierarchy.bone_names)
    s2c = dict(auto_source_to_canonical(bones))
    if source_to_canonical:
        s2c.update({str(k): str(v) for k, v in source_to_canonical.items()})

    canon_to_idx: dict[str, int] = {}
    for idx, bname in enumerate(bones):
        cname = s2c.get(bname, bname)
        if cname not in canon_to_idx:
            canon_to_idx[cname] = idx

    # Fallback aliases for minimal/custom rigs.
    lower_to_idx = {b.lower(): i for i, b in enumerate(bones)}

    def _find(canon: str, aliases: tuple[str, ...]) -> int | None:
        if canon in canon_to_idx:
            return canon_to_idx[canon]
        for a in aliases:
            if a in lower_to_idx:
                return lower_to_idx[a]
        return None

    la = _find("left_ankle", ("leftankle", "leftfoot", "l_ankle", "l_foot"))
    ra = _find("right_ankle", ("rightankle", "rightfoot", "r_ankle", "r_foot"))
    if la is None or ra is None:
        return None, None

    pos = np.asarray(motion.positions, dtype=np.float64)
    ankle_pos = np.stack([pos[:, la, :], pos[:, ra, :]], axis=1)
    if is_r2r:
        return ankle_pos, None

    lt = _find("left_foot", ("lefttoe", "lefttoebase", "lefttoeend", "l_toe", "ltoe"))
    rt = _find("right_foot", ("righttoe", "righttoebase", "righttoeend", "r_toe", "rtoe"))
    if lt is not None and rt is not None and lt != la and rt != ra:
        toe_pos = np.stack([pos[:, lt, :], pos[:, rt, :]], axis=1)
        return ankle_pos, toe_pos
    return ankle_pos, None


def estimate_robot_max_leg_reach(robot: Any) -> tuple[float | None, float | None]:
    """Kinematic upper bound on pelvis-to-ankle reach ``(left, right)`` in metres.

    Walks each ankle link up to the URDF root at zero pose and sums link-to-link
    Euclidean segment lengths (exact triangle-inequality upper bound on straight-leg
    reach for any arbitrary URDF without hardcoded joint names).
    """
    import xml.etree.ElementTree as ET
    from pathlib import Path

    from hhtools.retarget.frax_backend._urdf import zero_pose_link_transforms

    preset = getattr(robot, "preset", None)
    urdf_path = getattr(preset, "urdf_path", None) if preset is not None else None
    if urdf_path is None or not Path(urdf_path).is_file():
        return None, None

    ik_map = dict(getattr(preset, "ik_map", None) or {})
    feet = getattr(preset, "feet", None)
    feet_dict = feet if isinstance(feet, dict) else {}

    def _resolve_link(spec: Any) -> str | None:
        if isinstance(spec, str):
            return spec
        if isinstance(spec, Mapping):
            val = spec.get("t_body") or spec.get("link") or spec.get("body")
            return str(val) if val else None
        return None

    pelvis_link = _resolve_link(ik_map.get("hips") or ik_map.get("pelvis"))
    tree = ET.parse(urdf_path)
    urdf_root = tree.getroot()
    parent_of: dict[str, str] = {}
    for j_el in urdf_root.findall("joint"):
        p_el, c_el = j_el.find("parent"), j_el.find("child")
        if p_el is not None and c_el is not None:
            p_name, c_name = p_el.get("link"), c_el.get("link")
            if p_name and c_name:
                parent_of[c_name] = p_name
    zero_tfs = zero_pose_link_transforms(urdf_root)

    reaches: list[float | None] = []
    for side in ("left", "right"):
        ankle_link = _resolve_link(ik_map.get(f"{side}_ankle")) or _resolve_link(
            feet_dict.get(f"{side}_contact_link")
        )
        if not ankle_link or ankle_link not in zero_tfs:
            reaches.append(None)
            continue
        chain = [ankle_link]
        cur = ankle_link
        for _ in range(128):
            if pelvis_link and cur == pelvis_link:
                break
            par = parent_of.get(cur)
            if par is None or par in chain:
                break
            chain.append(par)
            cur = par
        if len(chain) < 2:
            reaches.append(None)
            continue
        total = 0.0
        for child, parent in zip(chain[:-1], chain[1:], strict=True):
            if child in zero_tfs and parent in zero_tfs:
                total += float(np.linalg.norm(zero_tfs[child][:3, 3] - zero_tfs[parent][:3, 3]))
        reaches.append(total if math.isfinite(total) and total > 0.05 else None)
    return reaches[0], reaches[1]


def lock_stance_targets(
    targets: ArrayLike,
    *,
    foot_indices: tuple[int | None, int | None],
    pelvis_index: int | None,
    contacts: ArrayLike,
    fps: float,
    max_leg_reach: float | tuple[float | None, float | None] | None = None,
    blend_s: float = 0.06,
    strength: float = 1.0,
    reach_soft_ratio: float = 0.92,
    reach_hard_ratio: float = 1.00,
) -> NDArray[np.float64]:
    """Anchor stance-foot target XY with C^2 quintic blending and leg-reach attenuation.

    For each contiguous stance interval ``[a, b]``, blends the foot target's XY
    toward the interval median XY using a C^2 quintic smoothstep envelope.
    Whenever anchoring would place the foot farther from the pelvis than
    ``reach_soft_ratio * max_leg_reach``, the lock weight decays smoothly to
    ``0`` at ``reach_hard_ratio * max_leg_reach`` so long strides or tall/short
    R2R transfers never over-stretch the leg or drag the pelvis.

    Never mutates ``targets``.
    """
    safe_fps = float(fps)
    if not math.isfinite(safe_fps) or safe_fps <= 0.0:
        raise ValueError(f"fps must be positive and finite, got {fps!r}")
    if reach_soft_ratio <= 0.0 or reach_hard_ratio <= reach_soft_ratio:
        raise ValueError("require 0 < reach_soft_ratio < reach_hard_ratio")

    out = np.array(targets, dtype=np.float64, copy=True)
    if out.ndim != 3 or out.shape[2] < 3:
        raise ValueError(f"targets must have shape (F, M, >=3), got {out.shape}")
    n = out.shape[0]
    mask = np.asarray(contacts, dtype=bool)
    if mask.shape != (n, 2):
        raise ValueError(f"contacts shape {mask.shape} must be ({n}, 2)")
    if n == 0 or strength <= 0.0:
        return out

    if isinstance(max_leg_reach, tuple):
        reach_pair: tuple[float | None, float | None] = max_leg_reach
    else:
        reach_pair = (max_leg_reach, max_leg_reach)

    ramp = max(1, int(round(max(0.0, float(blend_s)) * safe_fps))) if blend_s > 0.0 else 0
    clamped_strength = min(max(float(strength), 0.0), 1.0)

    for side in range(2):
        fi = foot_indices[side]
        if fi is None or not (0 <= fi < out.shape[1]):
            continue
        max_r = reach_pair[side]
        check_reach = (
            pelvis_index is not None
            and 0 <= pelvis_index < out.shape[1]
            and max_r is not None
            and math.isfinite(float(max_r))
            and float(max_r) > 0.0
        )
        soft_r = float(reach_soft_ratio) * float(max_r) if check_reach else 0.0
        hard_r = float(reach_hard_ratio) * float(max_r) if check_reach else 0.0

        for a, b in _contiguous_runs(mask[:, side]):
            anchor_xy = np.median(out[a : b + 1, fi, :2], axis=0)
            seg_len = b - a + 1
            w_env = np.ones(seg_len, dtype=np.float64)
            if ramp > 0:
                if a > 0:
                    k = min(seg_len, ramp)
                    u_in = (np.arange(k, dtype=np.float64) + 1.0) / float(ramp + 1)
                    w_env[:k] = np.minimum(w_env[:k], _quintic_smoothstep(u_in))
                if b < n - 1:
                    k = min(seg_len, ramp)
                    u_out = (np.arange(k, dtype=np.float64)[::-1] + 1.0) / float(ramp + 1)
                    w_env[seg_len - k :] = np.minimum(
                        w_env[seg_len - k :], _quintic_smoothstep(u_out)
                    )

            w_reach = np.ones(seg_len, dtype=np.float64)
            if check_reach and pelvis_index is not None:
                p_pelvis = out[a : b + 1, pelvis_index, :3]
                p_anchor = np.empty((seg_len, 3), dtype=np.float64)
                p_anchor[:, :2] = anchor_xy[None, :]
                p_anchor[:, 2] = out[a : b + 1, fi, 2]
                dist = np.linalg.norm(p_pelvis - p_anchor, axis=1)
                t_reach = (dist - soft_r) / max(hard_r - soft_r, 1e-9)
                w_reach = 1.0 - np.asarray(_quintic_smoothstep(t_reach), dtype=np.float64)

            w = np.clip(clamped_strength * w_env * w_reach, 0.0, 1.0)[:, None]
            out[a : b + 1, fi, :2] = (1.0 - w) * out[a : b + 1, fi, :2] + w * anchor_xy[None, :]
    return out


_NO_SLIP_TASK_CLS: Any = None


def _get_no_slip_task_cls() -> Any:
    global _NO_SLIP_TASK_CLS  # noqa: PLW0603 - single JAX pytree static class registration
    if _NO_SLIP_TASK_CLS is not None:
        return _NO_SLIP_TASK_CLS

    from hhtools.retarget.frax_backend._jax_env import import_frax

    import_frax()
    import jax
    import jax.numpy as jnp
    from frax.ik import Task
    from frax.utils.spatial_utils import point_jacobians

    @jax.tree_util.register_static
    class NoSlipTask(Task):
        """Contact-centroid horizontal zero-velocity task + optional soft floor planting.

        For each foot ``f`` with support points ``{(j_{f,k}, p_{f,k})}``, forms
        height-localized Boltzmann contact weights
        ``p_k = softmax(-(z_{f,k} - z_min_f) / sigma)`` and penalizes the
        contact-centroid horizontal velocity ``sum_k p_k J_{f,k,xy} v`` with
        row weight ``weight * sqrt(c_f)`` (so ``c_f`` enters linearly in the
        squared QP objective). Pure rotation/pivoting about the contact patch or
        toe produces zero centroid velocity and is freely permitted, while
        horizontal sliding is suppressed.

        When ``plant_weight > 0``, adds one vertical soft-plant row per foot
        pulling floating stance feet gently down toward ``floor_z`` (never
        pushing below ``floor_z`` so it never fights :class:`PointFloorConstraint`).
        """

        def __init__(
            self,
            robot: Any,
            feet_joint_idx: tuple[NDArray[np.int64], ...],
            feet_points: tuple[NDArray[np.float64], ...],
            *,
            weight: float,
            plant_weight: float = 0.0,
            gain_plant: float = 10.0,
            sigma: float = 0.015,
            floor_z: float = 0.0,
            contact_key: str = "contact_w",
            plant_key: str | None = "plant_w",
        ) -> None:
            self.robot = robot
            self.n_feet = len(feet_joint_idx)
            counts = [len(j) for j in feet_joint_idx]
            if self.n_feet == 0 or any(c == 0 for c in counts):
                raise ValueError("NoSlipTask requires at least one support point per foot")
            self.joint_idx = np.concatenate(feet_joint_idx).astype(np.int64)
            self.points = np.vstack(feet_points).astype(np.float64)
            slices: list[tuple[int, int]] = []
            off = 0
            for c in counts:
                slices.append((off, off + c))
                off += c
            self.slices = tuple(slices)
            self.weight = float(weight)
            self.plant_weight = float(plant_weight)
            self.gain = float(gain_plant)
            self.sigma = float(sigma)
            self.floor_z = float(floor_z)
            self.contact_key = str(contact_key)
            self.plant_key = None if plant_key is None else str(plant_key)
            self.use_plant = self.plant_weight > 0.0
            self.num_rows = self.n_feet * (3 if self.use_plant else 2)

        def linearize(self, q: Any, ref: Any):
            joint_tfs = self.robot.joint_to_world_transforms(q)
            jv, jw = self.robot._joint_jacobians(joint_tfs)
            tfs = joint_tfs[self.joint_idx]
            r = jnp.einsum("kab,kb->ka", tfs[:, :3, :3], self.points)
            z = tfs[:, 2, 3] + r[:, 2]
            jac = point_jacobians(jv[self.joint_idx], jw[self.joint_idx], r)

            c_xy = jnp.asarray(ref[self.contact_key], dtype=q.dtype)
            if self.plant_key is not None and isinstance(ref, Mapping) and self.plant_key in ref:
                c_z = jnp.asarray(ref[self.plant_key], dtype=q.dtype)
            else:
                c_z = c_xy

            j_rows = []
            v_rows = []
            w_rows = []
            zero2 = jnp.zeros((2,), dtype=q.dtype)
            for f, (s0, s1) in enumerate(self.slices):
                z_f = z[s0:s1]
                jac_f = jac[s0:s1]
                p_k = jax.nn.softmax(-(z_f - jnp.min(z_f)) / self.sigma)
                j_xy = jnp.einsum("k,kdv->dv", p_k, jac_f[:, :2, :])
                w_xy = self.weight * jnp.sqrt(jnp.maximum(c_xy[f], 0.0))
                j_rows.append(j_xy)
                v_rows.append(zero2)
                w_rows.append(jnp.stack([w_xy, w_xy]))
                if self.use_plant:
                    z_bar = jnp.sum(p_k * z_f)
                    j_z = jnp.einsum("k,kv->v", p_k, jac_f[:, 2, :])[None, :]
                    # Pull floating stance foot down to floor_z without pushing underground.
                    v_z = jnp.array(
                        [-self.gain * jnp.maximum(z_bar - self.floor_z, 0.0)],
                        dtype=q.dtype,
                    )
                    w_z = jnp.array(
                        [self.plant_weight * jnp.sqrt(jnp.maximum(c_z[f], 0.0))],
                        dtype=q.dtype,
                    )
                    j_rows.append(j_z)
                    v_rows.append(v_z)
                    w_rows.append(w_z)

            return (
                jnp.concatenate(j_rows, axis=0),
                jnp.concatenate(v_rows, axis=0),
                jnp.concatenate(w_rows, axis=0),
            )

    _NO_SLIP_TASK_CLS = NoSlipTask
    return _NO_SLIP_TASK_CLS


def make_no_slip_task(
    robot: Any,
    feet_support: Sequence[tuple[ArrayLike, ArrayLike]],
    *,
    weight: float,
    plant_weight: float = 0.0,
    gain_plant: float = 10.0,
    sigma: float = 0.015,
    floor_z: float = 0.0,
    contact_key: str = "contact_w",
    plant_key: str | None = "plant_w",
) -> Any:
    """Lazily construct a ``NoSlipTask`` (contact-centroid XY + optional soft Z planting).

    Args:
        robot: ``frax.Robot`` instance.
        feet_support: Sequence (one per foot, typically ``[left, right]``) of
            ``(joint_idx_1d, points_Px3)`` in ``frax`` joint frames.
        weight: Absolute no-slip task weight (scaled by ``s_w / s_ref`` per Invariant 1).
        plant_weight: Optional absolute soft floor-planting weight (scaled by ``s_w / s_ref``).
        gain_plant: Soft-plant velocity gain (1/s, typically ``cbf_gain_dt_cap * fps``).
        sigma: Height softmax temperature (m, default ``0.015``).
        floor_z: Floor plane height (m, matching ``floor_margin``).
        contact_key: Reference dict key for per-foot XY no-slip weights ``(n_feet,)``.
        plant_key: Optional reference dict key for per-foot Z soft-plant weights ``(n_feet,)``.
    """
    if not math.isfinite(float(weight)) or float(weight) < 0.0:
        raise ValueError(f"weight must be finite and >= 0, got {weight!r}")
    if not math.isfinite(float(plant_weight)) or float(plant_weight) < 0.0:
        raise ValueError(f"plant_weight must be finite and >= 0, got {plant_weight!r}")
    if not math.isfinite(float(gain_plant)) or float(gain_plant) <= 0.0:
        raise ValueError(f"gain_plant must be positive and finite, got {gain_plant!r}")
    if not math.isfinite(float(sigma)) or float(sigma) <= 0.0:
        raise ValueError(f"sigma must be positive and finite, got {sigma!r}")

    j_list: list[NDArray[np.int64]] = []
    p_list: list[NDArray[np.float64]] = []
    for j_idx, pts in feet_support:
        ja = np.asarray(j_idx, dtype=np.int64).reshape(-1)
        pa = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
        if len(ja) != len(pa) or len(pa) == 0:
            raise ValueError(
                "each foot in feet_support needs matching non-empty (joint_idx, points)"
            )
        j_list.append(ja)
        p_list.append(pa)

    cls = _get_no_slip_task_cls()
    return cls(
        robot,
        tuple(j_list),
        tuple(p_list),
        weight=float(weight),
        plant_weight=float(plant_weight),
        gain_plant=float(gain_plant),
        sigma=float(sigma),
        floor_z=float(floor_z),
        contact_key=contact_key,
        plant_key=plant_key,
    )
