# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""Flat-ground and terrain foot support contact inequality constraints for FRAX/EMR.

Provides :class:`SupportContactConstraint`, a fixed-shape, JAX-jittable,
FK-sharing ``frax.ik.InequalityConstraint`` that adds per-foot upper normal
gap bounds and tangential contact-point velocity bounds alongside the existing
all-point floor lower bounds (``PointFloorConstraint``).
"""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from hhtools.retarget.frax_backend._jax_env import import_frax
from hhtools.retarget.frax_backend.stance import (
    SUPPORT_FLAT as SUPPORT_MODE_FLAT,
)
from hhtools.retarget.frax_backend.stance import (
    SUPPORT_HEEL as SUPPORT_MODE_HEEL,
)
from hhtools.retarget.frax_backend.stance import (
    SUPPORT_SWING as SUPPORT_MODE_SWING,
)
from hhtools.retarget.frax_backend.stance import (
    SUPPORT_TOE as SUPPORT_MODE_TOE,
)
from hhtools.retarget.frax_backend.stance import (
    SUPPORT_UNKNOWN as SUPPORT_MODE_UNKNOWN,
)

import_frax()

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from frax.ik.constraints import InequalityConstraint  # noqa: E402
from frax.utils.spatial_utils import point_jacobians  # noqa: E402

#: Default unscaled L1 elastic penalties (multiplied by ``scale_sq``).
DEFAULT_NORMAL_PENALTY: float = 300.0
DEFAULT_TANGENT_PENALTY: float = 30.0
#: Default flat-ground contact band (m) and tangential speed allowance (m/s).
DEFAULT_CONTACT_BAND_M: float = 0.002
DEFAULT_TANGENT_SPEED_MPS: float = 0.01
#: Default discrete stability cap on ``gain * dt`` and bounded transition speeds.
DEFAULT_GAIN_DT_CAP: float = 0.8
DEFAULT_MAX_APPROACH_SPEED_MPS: float = 0.6
DEFAULT_RELEASE_SPEED_MPS: float = 0.25
# Limit the release allowance to the near-floor region. Beyond it a weak
# stance should still command approach, independent of the substep count.
_NORMAL_RELEASE_HEIGHT_M: float = 0.015
#: Default representative-point height sharpness (m) and safe heel/toe bias.
DEFAULT_HEIGHT_SIGMA_M: float = 0.001
DEFAULT_DIR_BIAS: float = 5.0
#: Mode-specific tangential confidence multipliers for rolling and uncertain contacts.
DEFAULT_ROLLING_TANGENT_SCALE: float = 0.85
DEFAULT_UNKNOWN_TANGENT_SCALE: float = 0.5

__all__ = [
    "DEFAULT_CONTACT_BAND_M",
    "DEFAULT_GAIN_DT_CAP",
    "DEFAULT_MAX_APPROACH_SPEED_MPS",
    "DEFAULT_NORMAL_PENALTY",
    "DEFAULT_RELEASE_SPEED_MPS",
    "DEFAULT_TANGENT_PENALTY",
    "DEFAULT_TANGENT_SPEED_MPS",
    "SUPPORT_MODE_FLAT",
    "SUPPORT_MODE_HEEL",
    "SUPPORT_MODE_SWING",
    "SUPPORT_MODE_TOE",
    "SUPPORT_MODE_UNKNOWN",
    "SupportContactConstraint",
]


def _validate_float(
    name: str, value: Any, *, allow_zero: bool = False, allow_neg: bool = False
) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{name} must be a finite real number, got {value!r}")
    out = float(value)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if not allow_neg and (out < 0.0 or (out == 0.0 and not allow_zero)):
        cmp = ">= 0" if allow_zero else "> 0"
        raise ValueError(f"{name} must be {cmp}, got {value!r}")
    return out


def _primary_joint_index(j_arr: NDArray[np.int64]) -> int:
    """Most frequent joint index in ``j_arr`` (ties broken by first appearance)."""
    vals, first_idx, counts = np.unique(j_arr, return_index=True, return_counts=True)
    order = np.lexsort((first_idx, -counts))
    return int(vals[order[0]])


def _terrain_clearance(points: jax.Array, grid: Mapping) -> tuple[jax.Array, jax.Array]:
    """Sample the same discrete tread tops as TerrainGrid._nodes, never a riser average."""
    xy = (points[:, :2] - grid["origin"]) * grid["inv_dx"]
    heights = jnp.asarray(grid["heights"])
    shape = jnp.asarray(heights.shape)
    on_grid = jnp.all((xy >= -0.5) & (xy <= shape - 0.5), axis=1)
    cell = jnp.clip(jnp.rint(xy).astype(jnp.int32), 0, shape - 1)
    surface_z = heights[cell[:, 0], cell[:, 1]]
    valid = on_grid & jnp.isfinite(surface_z)
    return jnp.where(valid, points[:, 2] - surface_z, 1e3), valid


def _contact_basis(normal: jax.Array) -> jax.Array:
    """Return two tangent rows and the upward unit normal of the supporting tread."""
    up = jnp.asarray([0.0, 0.0, 1.0], dtype=normal.dtype)
    n = jnp.where(jnp.all(jnp.isfinite(normal)) & (normal[2] > 0.5), normal, up)
    n = n / jnp.linalg.norm(n)
    tangent = jnp.stack([n[2], jnp.zeros_like(n[2]), -n[0]])
    tangent = tangent / jnp.linalg.norm(tangent)
    return jnp.stack([tangent, jnp.cross(n, tangent), n])


def support_heading(axis: str | None) -> tuple[float, float, float] | None:
    """World heading baked into support rows and their compiled solver key."""
    world = {
        "X": (1.0, 0.0, 0.0),
        "-X": (-1.0, 0.0, 0.0),
        "Y": (0.0, 1.0, 0.0),
        "-Y": (0.0, -1.0, 0.0),
    }
    return world.get(str(axis).strip().upper().removeprefix("+"))


def foot_forward(robot: Any, feet_support: Sequence, axis: str | None) -> NDArray | None:
    """Convert the configured heading to each proxy joint frame at rest."""
    direction = support_heading(axis)
    if direction is None:
        return None
    ids = [_primary_joint_index(joints) for joints, _ in feet_support]
    tfs = np.asarray(robot.joint_to_world_transforms(robot.default_configuration))
    return np.einsum("fij,i->fj", tfs[ids, :3, :3], direction)


@jax.tree_util.register_static
class SupportContactConstraint(InequalityConstraint):
    """Per-side elastic normal upper-gap and tangential velocity support constraint.

    For each available foot ``f in 0..F-1`` (mapped into 2-foot reference arrays
    via ``side_indices[f]``), selects one smooth representative near-lowest
    support point from ``feet_support[f]``—safely favoring heel or toe only when
    an explicit foot-frame forward direction is supplied and the favored region
    is near-lowest—and emits 5 fixed rows per side:

    * First ``4 * F`` rows (tangential): ``±J_xy v <= tangent_speed`` about the
      selected point, modulated smoothly by tangential confidence ``w_tan``
      (derived from reach-attenuated ``ref[contact_key]`` and support mode).
    * Last ``F`` rows (normal, grouped together at the end):
      ``J_z v <= gain * (band - gap)`` (with bounded approach speed and ``dt``
      stability cap), with approach request and L1 penalty scaled by normal confidence ``w_norm``
      (derived from ``ref[plant_key]`` and support mode).

    Missing reference fields (such as during frame-0 initialization) or
    ``SUPPORT_MODE_SWING`` yield strictly inert rows (zero Jacobian, positive
    RHS) with zero violation and zero dual cost.

    Attributes exposed for SQP window repair (matching ``NoSlipTask``):
        joint_idx: ``(P,)`` concatenated frax joint indices.
        points: ``(P, 3)`` concatenated joint-frame support points.
        slices: ``tuple[(start, end), ...]`` per-foot slices into ``joint_idx`` / ``points``.
        side_indices: ``tuple[int, ...]`` per-foot index into 2-foot ``ref`` arrays.
    """

    def __init__(
        self,
        robot: Any,
        feet_support: Sequence[tuple[ArrayLike, ArrayLike]],
        *,
        side_indices: Sequence[int] | None = None,
        gain: float = 10.0,
        floor_z: float = 0.0,
        terrain: bool = False,
        scale_sq: float = 1.0,
        band: float = DEFAULT_CONTACT_BAND_M,
        tangent_speed: float = DEFAULT_TANGENT_SPEED_MPS,
        forward_dirs: Sequence[ArrayLike | None] | None = None,
        normal_penalty: float = DEFAULT_NORMAL_PENALTY,
        tangent_penalty: float = DEFAULT_TANGENT_PENALTY,
        dt: float | None = None,
        steps_per_frame: int = 1,
        gain_dt_cap: float = DEFAULT_GAIN_DT_CAP,
        max_approach_speed: float | None = DEFAULT_MAX_APPROACH_SPEED_MPS,
        release_speed: float = DEFAULT_RELEASE_SPEED_MPS,
        height_sigma: float = DEFAULT_HEIGHT_SIGMA_M,
        dir_bias: float = DEFAULT_DIR_BIAS,
        rolling_tangent_scale: float = DEFAULT_ROLLING_TANGENT_SCALE,
        unknown_tangent_scale: float = DEFAULT_UNKNOWN_TANGENT_SCALE,
        mode_key: str = "support_mode",
        plant_key: str = "plant_w",
        contact_key: str = "contact_w",
        dt_key: str = "dt",
    ) -> None:
        self.robot = robot
        self.terrain = terrain
        j_list: list[NDArray[np.int64]] = []
        p_list: list[NDArray[np.float64]] = []
        for entry in feet_support:
            if not isinstance(entry, Sequence) or len(entry) != 2:
                raise ValueError("each entry in feet_support must be a (joint_idx, points) pair")
            j_raw, p_raw = entry
            ja = np.asarray(j_raw, dtype=np.int64).reshape(-1)
            pa = np.asarray(p_raw, dtype=np.float64).reshape(-1, 3)
            if len(ja) != len(pa) or len(pa) == 0:
                raise ValueError(
                    "each foot in feet_support needs matching non-empty (joint_idx, points)"
                )
            if np.any(ja < 0):
                raise ValueError("feet_support joint indices must be non-negative")
            if not np.all(np.isfinite(pa)):
                raise ValueError("feet_support points must be finite")
            j_list.append(ja)
            p_list.append(pa)
        if not j_list:
            raise ValueError("SupportContactConstraint requires at least one foot in feet_support")

        self.n_feet = len(j_list)
        if side_indices is None:
            resolved_sides = tuple(range(self.n_feet))
        else:
            sides_parsed: list[int] = []
            for s in side_indices:
                if isinstance(s, bool) or not isinstance(s, numbers.Integral) or int(s) < 0:
                    raise ValueError(f"side_indices entries must be non-negative ints, got {s!r}")
                sides_parsed.append(int(s))
            resolved_sides = tuple(sides_parsed)
        if len(resolved_sides) != self.n_feet:
            raise ValueError(
                f"side_indices length ({len(resolved_sides)}) must match feet_support "
                f"({self.n_feet})"
            )
        if len(set(resolved_sides)) != len(resolved_sides):
            raise ValueError("side_indices must be distinct")
        self.side_indices: tuple[int, ...] = resolved_sides

        self.joint_idx: NDArray[np.int64] = np.concatenate(j_list).astype(np.int64)
        self.points: NDArray[np.float64] = np.vstack(p_list).astype(np.float64)
        slices: list[tuple[int, int]] = []
        off = 0
        for ja in j_list:
            n_pts = len(ja)
            slices.append((off, off + n_pts))
            off += n_pts
        self.slices: tuple[tuple[int, int], ...] = tuple(slices)
        self.forward_joint_idx: NDArray[np.int64] = np.asarray(
            [_primary_joint_index(ja) for ja in j_list], dtype=np.int64
        )

        # Optional per-foot forward direction in the owning foot joint frame.
        # Never assumes +X when omitted or uncertain; falls back to actual lowest.
        fwd_arr = np.zeros((self.n_feet, 3), dtype=np.float64)
        has_fwd = np.zeros((self.n_feet,), dtype=bool)
        if forward_dirs is not None:
            if isinstance(forward_dirs, np.ndarray) and forward_dirs.ndim == 1:
                raise ValueError("forward_dirs must provide one optional 3-vector per foot")
            fwd_list = list(forward_dirs)
            if len(fwd_list) != self.n_feet:
                raise ValueError(
                    f"forward_dirs length ({len(fwd_list)}) must match feet_support ({self.n_feet})"
                )
            for f, item in enumerate(fwd_list):
                if item is None:
                    continue
                vec = np.asarray(item, dtype=np.float64).reshape(-1)
                if vec.shape != (3,) or not np.all(np.isfinite(vec)):
                    raise ValueError(
                        f"forward_dirs[{f}] must be None or a finite 3-vector, got {item!r}"
                    )
                nrm = float(np.linalg.norm(vec))
                if nrm > 1e-9:
                    fwd_arr[f] = vec / nrm
                    has_fwd[f] = True
        self.forward_dirs: NDArray[np.float64] = fwd_arr
        self.has_forward: NDArray[np.bool_] = has_fwd

        self.gain = _validate_float("gain", gain)
        self.floor_z = _validate_float("floor_z", floor_z, allow_zero=True, allow_neg=True)
        if not isinstance(steps_per_frame, (int, np.integer)) or steps_per_frame < 1:
            raise ValueError("steps_per_frame must be a positive integer")
        self.steps_per_frame = int(steps_per_frame)
        self.scale_sq = _validate_float("scale_sq", scale_sq)
        self.band = _validate_float("band", band, allow_zero=True)
        self.tangent_speed = _validate_float("tangent_speed", tangent_speed, allow_zero=True)
        self.normal_penalty = _validate_float("normal_penalty", normal_penalty)
        self.tangent_penalty = _validate_float("tangent_penalty", tangent_penalty)
        self.dt = None if dt is None else _validate_float("dt", dt)
        self.gain_dt_cap = _validate_float("gain_dt_cap", gain_dt_cap)
        if self.gain_dt_cap > 1.0:
            raise ValueError(f"gain_dt_cap must lie in (0, 1], got {gain_dt_cap!r}")
        self.max_approach_speed = (
            None
            if max_approach_speed is None
            else _validate_float("max_approach_speed", max_approach_speed)
        )
        self.release_speed = _validate_float("release_speed", release_speed)
        self.height_sigma = _validate_float("height_sigma", height_sigma)
        self.dir_bias = _validate_float("dir_bias", dir_bias, allow_zero=True)
        self.rolling_tangent_scale = _validate_float(
            "rolling_tangent_scale", rolling_tangent_scale, allow_zero=True
        )
        self.unknown_tangent_scale = _validate_float(
            "unknown_tangent_scale", unknown_tangent_scale, allow_zero=True
        )
        if self.rolling_tangent_scale > 1.0 or self.unknown_tangent_scale > 1.0:
            raise ValueError("rolling_tangent_scale and unknown_tangent_scale must lie in [0, 1]")

        self.mode_key = str(mode_key)
        self.plant_key = str(plant_key)
        self.contact_key = str(contact_key)
        self.dt_key = str(dt_key)

        self.num_tangent_rows = 4 * self.n_feet
        self.num_normal_rows = self.n_feet
        self.num_rows = 5 * self.n_feet
        self.tangent_slice = slice(0, self.num_tangent_rows)
        self.normal_slice = slice(self.num_tangent_rows, self.num_rows)
        self.penalty: NDArray[np.float64] = np.concatenate(
            [
                np.full(
                    (self.num_tangent_rows,),
                    self.tangent_penalty * self.scale_sq,
                    dtype=np.float64,
                ),
                np.full(
                    (self.num_normal_rows,),
                    self.normal_penalty * self.scale_sq,
                    dtype=np.float64,
                ),
            ]
        )

    def _effective_gain(self, ref: Any, dtype: Any) -> jax.Array:
        """Normal barrier gain capped for discrete ``dt`` stability when ``dt`` is known."""
        gain = jnp.asarray(self.gain, dtype=dtype)
        cap = jnp.asarray(self.gain_dt_cap, dtype=dtype)
        eps = jnp.asarray(1e-12, dtype=dtype)
        has_ref_dt = isinstance(ref, Mapping) and self.dt_key in ref
        if has_ref_dt:
            ref_dt_raw = jnp.asarray(ref[self.dt_key], dtype=dtype)
            ref_dt_ok = jnp.isfinite(ref_dt_raw) & (ref_dt_raw > 0.0)
            if self.dt is not None:
                static_dt = jnp.asarray(self.dt, dtype=dtype)
                step_dt = jnp.where(ref_dt_ok, jnp.maximum(ref_dt_raw, static_dt), static_dt)
                return jnp.minimum(gain, cap / jnp.maximum(step_dt, eps))
            safe_ref_dt = jnp.where(ref_dt_ok, ref_dt_raw, jnp.asarray(1.0, dtype=dtype))
            capped = jnp.minimum(gain, cap / jnp.maximum(safe_ref_dt, eps))
            return jnp.where(ref_dt_ok, capped, gain)
        if self.dt is not None:
            return jnp.minimum(gain, jnp.asarray(self.gain_dt_cap / self.dt, dtype=dtype))
        return gain

    def _parse_ref_confidences(
        self, ref: Any, dtype: Any
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Return ``(mode [F], w_norm [F], w_tan [F])``; missing fields yield inert zeros."""
        is_map = isinstance(ref, Mapping)
        if is_map:
            for key in (self.mode_key, self.plant_key, self.contact_key):
                if key in ref and jnp.size(ref[key]) <= max(self.side_indices):
                    raise ValueError(f"{key} does not cover configured side_indices")
        side_idx = jnp.asarray(self.side_indices, dtype=jnp.int32)
        zeros_f = jnp.zeros((self.n_feet,), dtype=dtype)

        if is_map and self.mode_key in ref:
            raw_mode = jnp.asarray(ref[self.mode_key]).reshape(-1)[side_idx]
            if jnp.issubdtype(raw_mode.dtype, jnp.floating):
                mode = jnp.where(
                    jnp.isfinite(raw_mode),
                    jnp.rint(raw_mode),
                    jnp.asarray(SUPPORT_MODE_SWING, dtype=raw_mode.dtype),
                ).astype(jnp.int32)
            else:
                mode = raw_mode.astype(jnp.int32)
        else:
            mode = jnp.full((self.n_feet,), SUPPORT_MODE_SWING, dtype=jnp.int32)

        if is_map and self.plant_key in ref:
            raw_plant = jnp.asarray(ref[self.plant_key], dtype=dtype).reshape(-1)[side_idx]
            plant_w = jnp.where(jnp.isfinite(raw_plant), jnp.clip(raw_plant, 0.0, 1.0), 0.0)
        else:
            plant_w = zeros_f

        if is_map and self.contact_key in ref:
            raw_contact = jnp.asarray(ref[self.contact_key], dtype=dtype).reshape(-1)[side_idx]
            contact_w = jnp.where(jnp.isfinite(raw_contact), jnp.clip(raw_contact, 0.0, 1.0), 0.0)
        else:
            contact_w = zeros_f

        is_heel = mode == SUPPORT_MODE_HEEL
        is_flat = mode == SUPPORT_MODE_FLAT
        is_toe = mode == SUPPORT_MODE_TOE
        is_unknown = mode == SUPPORT_MODE_UNKNOWN
        is_stance = is_heel | is_flat | is_toe | is_unknown

        w_norm = jnp.where(is_stance, plant_w, zeros_f)
        tan_scale = jnp.where(
            is_flat,
            jnp.asarray(1.0, dtype=dtype),
            jnp.where(
                is_heel | is_toe,
                jnp.asarray(self.rolling_tangent_scale, dtype=dtype),
                jnp.where(
                    is_unknown,
                    jnp.asarray(self.unknown_tangent_scale, dtype=dtype),
                    jnp.asarray(0.0, dtype=dtype),
                ),
            ),
        )
        # Tangential lock never exceeds normal support confidence (prevents mid-air XY sticking).
        w_tan = jnp.minimum(contact_w, w_norm) * tan_scale
        return mode, w_norm, w_tan

    def selected_with_fk(
        self,
        joint_tfs: jax.Array,
        jv: jax.Array,
        jw: jax.Array,
        ref: Any,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        """Select one representative near-lowest support point per foot using shared FK.

        Returns ``(gap, jac, w_norm, w_tan)`` with shapes ``(F,)``, ``(F, 3, nv)``,
        ``(F,)``, ``(F,)`` where ``F = len(self.slices)``, usable by both diff-IK
        and SQP window repair.
        """
        dtype = joint_tfs.dtype
        mode, w_norm, w_tan = self._parse_ref_confidences(ref, dtype)

        tfs = joint_tfs[self.joint_idx]
        pts = jnp.asarray(self.points, dtype=dtype)
        r = jnp.einsum("kab,kb->ka", tfs[:, :3, :3], pts)
        world_pts = tfs[:, :3, 3] + r
        z = world_pts[:, 2]
        if self.terrain:
            if not isinstance(ref, Mapping) or "terrain" not in ref:
                raise ValueError("terrain support requires a terrain grid in the reference")
            z, valid = _terrain_clearance(world_pts, ref["terrain"])
            active = jnp.stack([jnp.any(valid[a:b]) for a, b in self.slices])
            w_norm = jnp.where(active, w_norm, 0.0)
            w_tan = jnp.where(active, w_tan, 0.0)
        jac_all = point_jacobians(jv[self.joint_idx], jw[self.joint_idx], r)

        floor_z = jnp.asarray(self.floor_z, dtype=dtype)
        inv_sigma = jnp.asarray(1.0 / self.height_sigma, dtype=dtype)
        dir_bias = jnp.asarray(self.dir_bias, dtype=dtype)

        gaps: list[jax.Array] = []
        jacs: list[jax.Array] = []
        for f, (s0, s1) in enumerate(self.slices):
            z_f = z[s0:s1]
            jac_f = jac_all[s0:s1]
            dz = z_f - jnp.min(z_f)
            score = -dz * inv_sigma

            if bool(self.has_forward[f]) and self.dir_bias > 0.0:
                fwd_local = jnp.asarray(self.forward_dirs[f], dtype=dtype)
                fwd_w = joint_tfs[int(self.forward_joint_idx[f]), :3, :3] @ fwd_local
                fwd_xy = fwd_w[:2]
                h_sq = jnp.sum(fwd_xy * fwd_xy)
                h_ok = h_sq > jnp.asarray(1e-12, dtype=dtype)
                h_norm = jnp.where(
                    h_ok,
                    jnp.sqrt(jnp.where(h_ok, h_sq, jnp.asarray(1.0, dtype=dtype))),
                    jnp.asarray(0.0, dtype=dtype),
                )
                fwd_u = jnp.where(
                    h_ok,
                    fwd_xy / jnp.where(h_ok, h_norm, jnp.asarray(1.0, dtype=dtype)),
                    jnp.asarray(0.0, dtype=dtype),
                )
                # Fade directional preference to zero when the foot forward axis is nearly vertical.
                horiz_conf = jnp.clip((h_norm - 0.25) / 0.25, 0.0, 1.0)

                proj = world_pts[s0:s1, :2] @ fwd_u
                p_min = jnp.min(proj)
                p_max = jnp.max(proj)
                span = p_max - p_min
                span_conf = jnp.clip((span - 1e-3) / 1e-2, 0.0, 1.0)
                safe_span = jnp.where(span > 1e-6, span, jnp.asarray(1.0, dtype=dtype))
                u_toe = jnp.clip((proj - p_min) / safe_span, 0.0, 1.0)
                u_heel = jnp.clip((p_max - proj) / safe_span, 0.0, 1.0)

                mode_f = mode[f]
                dir_pref = jnp.where(
                    mode_f == SUPPORT_MODE_TOE,
                    u_toe,
                    jnp.where(
                        mode_f == SUPPORT_MODE_HEEL,
                        u_heel,
                        jnp.asarray(0.0, dtype=dtype),
                    ),
                )
                # Gate directional bonus by height proximity so raised heel/toe corners
                # are never pulled down to force a tilted sole flat.
                near_gate = jnp.exp(-dz * inv_sigma)
                score = score + dir_bias * horiz_conf * span_conf * dir_pref * near_gate

            weights = jax.nn.softmax(score)
            gap = jnp.sum(weights * z_f) - floor_z
            jac = jnp.einsum("k,kdv->dv", weights, jac_f)
            if self.terrain and "sole_target_normal" in ref:
                basis = _contact_basis(ref["sole_target_normal"][self.side_indices[f]])
                gap = gap * basis[2, 2]
                jac = basis @ jac
            gaps.append(gap)
            jacs.append(jac)

        return jnp.stack(gaps, axis=0), jnp.stack(jacs, axis=0), w_norm, w_tan

    def rows_with_fk(
        self,
        joint_tfs: jax.Array,
        jv: jax.Array,
        jw: jax.Array,
        ref: Any,
    ) -> tuple[jax.Array, jax.Array]:
        """Assemble ``(G [5*F, nv], h [5*F])`` with tangent rows first and normals last."""
        dtype = joint_tfs.dtype
        gap, jac, w_norm, w_tan = self.selected_with_fk(joint_tfs, jv, jw, ref)
        eff_gain = self._effective_gain(ref, dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        # Semantic B integrates each relinearization for a full frame dt.
        # Divide physical speeds, keeping the gap feedback gain per iteration.
        k = self.steps_per_frame
        rel_v = jnp.asarray(self.release_speed / k, dtype=dtype)

        # First 4 * F rows: per-foot tangential speed bounds (+Jx, +Jy, -Jx, -Jy).
        j_xy = jac[:, :2, :]
        raw_tan = jnp.concatenate([j_xy, -j_xy], axis=1)
        g_tan = (w_tan[:, None, None] * raw_tan).reshape(self.num_tangent_rows, -1)
        h_tan_f = jnp.asarray(self.tangent_speed / k, dtype=dtype) + (one - w_tan) * rel_v
        # Scale both sides so the effective bound stays finite near release.
        # A zero-confidence row must remain strictly feasible for hard solvers.
        h_tan = jnp.repeat(jnp.where(w_tan > 0.0, w_tan * h_tan_f, rel_v), 4)

        # Last F rows (grouped): per-foot normal upper-gap bound Jz v <= gain * (band - gap).
        r_raw = eff_gain * (jnp.asarray(self.band, dtype=dtype) - gap)
        if self.max_approach_speed is not None:
            r_active = jnp.maximum(r_raw, jnp.asarray(-self.max_approach_speed / k, dtype=dtype))
        else:
            r_active = r_raw
        g_norm = w_norm[:, None] * jac[:, 2, :]
        # Scale the entire RHS with confidence to keep the effective bound
        # finite. Near the floor, let a fading stance lift off progressively
        # instead of pinning it until the first zero-confidence frame.
        near_floor = jnp.clip(one - gap / _NORMAL_RELEASE_HEIGHT_M, 0.0, one)
        request = w_norm * r_active + (one - w_norm) * near_floor * rel_v
        h_norm = jnp.where(w_norm > 0.0, w_norm * request, rel_v)

        return jnp.concatenate([g_tan, g_norm], axis=0), jnp.concatenate([h_tan, h_norm], axis=0)

    def rows(self, q: jax.Array, ref: Any) -> tuple[jax.Array, jax.Array]:
        joint_tfs = self.robot.joint_to_world_transforms(q)
        jv, jw = self.robot._joint_jacobians(joint_tfs)
        return self.rows_with_fk(joint_tfs, jv, jw, ref)
