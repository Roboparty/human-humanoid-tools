# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
#
# PointFloorConstraint, LinkPointFloorConstraint, CapsuleSelfCollision,
# LinkPairSelfCollision, and segment_closest_points adapted from EMR (Apache-2.0):
# https://github.com/Beat-in-our-hearts/EMR
"""EMR floor-point and capsule/link-pair self-collision CBF constraints for FRAX.

Provides four ``frax.ik.InequalityConstraint`` subclasses built on the pinned
``frax==0.2.0`` internal kinematics API (``_joint_jacobians``,
``_self_collision_jacobian``, ``point_jacobians``):

* :class:`PointFloorConstraint` — orientation-bounded foot support points CBF.
* :class:`LinkPointFloorConstraint` — whole-body non-foot link floor points CBF
  (``rows_per_link`` lowest points per link via z-row projection + k-round
  ``argmin``).
* :class:`CapsuleSelfCollision` — 1–2 capsules per link with closed-form
  double-``where`` safe-norm :func:`segment_closest_points` and ``float32``-key
  ``lax.top_k`` row selection.
* :class:`LinkPairSelfCollision` — dense ``[K, K]`` block-matmul link-pair
  reduction for custom sphere-based ``frax_collision.yaml`` models.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from hhtools.retarget.frax_backend._jax_env import import_frax

import_frax()

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from frax.ik import SelfCollisionConstraint  # noqa: E402
from frax.ik.constraints import DEFAULT_PENALTY, InequalityConstraint  # noqa: E402
from frax.utils.spatial_utils import point_jacobians  # noqa: E402
from frax.utils.transform_utils import transform_points  # noqa: E402

__all__ = [
    "CapsuleSelfCollision",
    "LinkPairSelfCollision",
    "LinkPointFloorConstraint",
    "PointFloorConstraint",
    "compute_capsule_zero_pose_margins",
    "segment_closest_points",
]

_SAFE_NORM_EPS: float = 1e-12


def _top_k_smallest_indices(h: jax.Array, k: int) -> jax.Array:
    """Indices of the ``k`` smallest entries of ``h`` using ``float32`` sort keys.

    Casting the sort key to ``float32`` speeds up XLA CPU ``top_k`` while
    callers gather exact ``float64`` barrier values and Jacobians afterwards.
    """
    return jax.lax.top_k((-h).astype(jnp.float32), int(k))[1]


def _safe_norm_and_unit(
    diff: jax.Array,
    eps: float = _SAFE_NORM_EPS,
) -> tuple[jax.Array, jax.Array]:
    """Double-``where`` Euclidean norm and unit vector with NaN-free zero gradient.

    When ``||diff|| <= eps``, returns ``(0.0, [0, 0, 0])`` with strictly zero
    forward- and reverse-mode derivatives (no ``0 * inf = NaN`` at ``diff == 0``).
    """
    sq = jnp.sum(diff * diff, axis=-1)
    nonzero = sq > (eps * eps)
    safe_sq = jnp.where(nonzero, sq, 1.0)
    dist = jnp.where(nonzero, jnp.sqrt(safe_sq), 0.0)
    safe_dist = jnp.where(nonzero, dist, 1.0)[..., None]
    unit = jnp.where(nonzero[..., None], diff / safe_dist, 0.0)
    return dist, unit


def segment_closest_points(
    a0: jax.Array,
    a1: jax.Array,
    b0: jax.Array,
    b1: jax.Array,
    eps: float = 1e-12,
) -> tuple[jax.Array, jax.Array]:
    """Closest points of segments ``a0 -> a1`` and ``b0 -> b1`` (``[..., 3]``).

    Closed-form clamped solution (Ericson, *Real-Time Collision Detection*,
    Sec. 5.1.9) using double-``where`` division guards so parallel segments,
    zero-length (sphere) segments, and coinciding endpoints all produce finite
    values and finite, NaN-free JAX derivatives.
    """
    d1 = a1 - a0
    d2 = b1 - b0
    r = a0 - b0
    a = jnp.sum(d1 * d1, axis=-1)
    e = jnp.sum(d2 * d2, axis=-1)
    f = jnp.sum(d2 * r, axis=-1)
    c = jnp.sum(d1 * r, axis=-1)
    b = jnp.sum(d1 * d2, axis=-1)

    a_pos = a > eps
    e_pos = e > eps
    safe_a = jnp.where(a_pos, a, 1.0)
    safe_e = jnp.where(e_pos, e, 1.0)

    denom = a * e - b * b
    non_parallel = a_pos & e_pos & (denom > eps * (a * e))
    safe_denom = jnp.where(non_parallel, denom, 1.0)

    s = jnp.where(non_parallel, jnp.clip((b * f - c * e) / safe_denom, 0.0, 1.0), 0.0)
    # Segment b degenerates to a point -> project b0 onto segment a.
    s = jnp.where(e_pos, s, jnp.clip(-c / safe_a, 0.0, 1.0))
    # Segment a degenerates to a point -> s = 0.
    s = jnp.where(a_pos, s, 0.0)

    t = jnp.where(e_pos, (b * s + f) / safe_e, 0.0)
    tc = jnp.clip(t, 0.0, 1.0)
    # If t was clamped, recompute s on segment a for the clamped endpoint tc.
    s = jnp.where((t != tc) & a_pos, jnp.clip((tc * b - c) / safe_a, 0.0, 1.0), s)
    return a0 + s[..., None] * d1, b0 + tc[..., None] * d2


@jax.tree_util.register_static
class PointFloorConstraint(InequalityConstraint):
    """Floor CBF ``h = z_k - margin >= 0`` for fixed link-frame support points.

    Args:
        robot: ``frax.Robot`` instance.
        joint_idx: ``[P]`` frax joint index of each point's owning link frame.
        points: ``[P, 3]`` point coordinates expressed in each joint frame.
        max_rows: Keep only this many lowest points per step (``None``: all).
        gain: CBF gain (1/s).
        penalty: Relaxation penalty (defaults to ``frax``'s ``DEFAULT_PENALTY``).
        margin: Minimum clearance above ``z = 0`` (m).
    """

    def __init__(
        self,
        robot: Any,
        joint_idx: Any,
        points: Any,
        max_rows: int | None = None,
        gain: float = 10.0,
        penalty: float = DEFAULT_PENALTY,
        margin: float = 0.0,
    ) -> None:
        self.robot = robot
        self.joint_idx = np.asarray(joint_idx, dtype=np.int64).reshape(-1)
        self.points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        if len(self.joint_idx) != len(self.points) or len(self.points) == 0:
            raise ValueError(
                "PointFloorConstraint needs one joint index per point and at least one point"
            )
        self.gain = float(gain)
        self.penalty = float(penalty)
        self.margin = float(margin)
        n = len(self.points)
        if max_rows is not None and int(max_rows) <= 0:
            raise ValueError(f"max_rows must be positive or None, got {max_rows!r}")
        self.max_rows = None if max_rows is None or int(max_rows) >= n else int(max_rows)
        self.num_rows = n if self.max_rows is None else self.max_rows

    def heights(self, joint_tfs: jax.Array) -> tuple[jax.Array, jax.Array]:
        """World heights ``[P]`` and world-frame offsets ``[P, 3]`` from owning joint origins."""
        tfs = joint_tfs[self.joint_idx]
        r = jnp.einsum("kab,kb->ka", tfs[:, :3, :3], self.points)
        return tfs[:, 2, 3] + r[:, 2], r

    def overflow_count(self, joint_tfs: jax.Array, active_threshold: float = 0.0) -> jax.Array:
        """Number of points with ``h < active_threshold`` exceeding ``num_rows``."""
        if self.max_rows is None:
            return jnp.asarray(0, dtype=jnp.int32)
        z, _ = self.heights(joint_tfs)
        n_active = jnp.sum((z - self.margin) < active_threshold).astype(jnp.int32)
        return jnp.maximum(n_active - jnp.asarray(self.num_rows, dtype=jnp.int32), 0)

    def rows_and_overflow_with_fk(
        self, joint_tfs: jax.Array, jv: jax.Array, jw: jax.Array, ref: Any
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        z, r = self.heights(joint_tfs)
        h = z - self.margin
        if self.max_rows is None:
            keep: Any = slice(None)
            ov = jnp.asarray(0, dtype=jnp.int32)
        else:
            keep = _top_k_smallest_indices(h, self.max_rows)
            n_active = jnp.sum(h < 0.0).astype(jnp.int32)
            ov = jnp.maximum(n_active - jnp.asarray(self.num_rows, dtype=jnp.int32), 0)
        j_keep = jnp.asarray(self.joint_idx)[keep]
        jac = point_jacobians(jv[j_keep], jw[j_keep], r[keep])
        return -jac[:, 2], self.gain * h[keep], ov

    def rows_with_fk(
        self, joint_tfs: jax.Array, jv: jax.Array, jw: jax.Array, ref: Any
    ) -> tuple[jax.Array, jax.Array]:
        g, h, _ = self.rows_and_overflow_with_fk(joint_tfs, jv, jw, ref)
        return g, h

    def rows(self, q: jax.Array, ref: Any) -> tuple[jax.Array, jax.Array]:
        joint_tfs = self.robot.joint_to_world_transforms(q)
        jv, jw = self.robot._joint_jacobians(joint_tfs)
        return self.rows_with_fk(joint_tfs, jv, jw, ref)


@jax.tree_util.register_static
class LinkPointFloorConstraint(InequalityConstraint):
    """Per-link floor CBF selecting the ``rows_per_link`` lowest points of each link.

    Projects only the ``z`` row of each link's rotation matrix and runs
    ``rows_per_link`` masked ``argmin`` rounds — substantially faster on CPU
    than transforming all 3 coordinates and sorting with ``top_k``.

    Args:
        robot: ``frax.Robot`` instance.
        joint_idx: ``[L]`` frax joint index per link.
        points: Sequence of ``[P_l, 3]`` arrays (joint-frame coordinates).
        rows_per_link: Lowest points retained per link (shorter links are padded with
            inactive finite barriers so they do not shrink other links' row budgets).
        gain: CBF gain (1/s).
        penalty: Relaxation penalty.
        margin: Minimum clearance above ``z = 0`` (m).
    """

    def __init__(
        self,
        robot: Any,
        joint_idx: Any,
        points: Any,
        rows_per_link: int = 4,
        gain: float = 10.0,
        penalty: float = DEFAULT_PENALTY,
        margin: float = 0.0,
    ) -> None:
        self.robot = robot
        self.joint_idx = np.asarray(joint_idx, dtype=np.int64).reshape(-1)
        pts = [np.asarray(p, dtype=np.float64).reshape(-1, 3) for p in points]
        if len(pts) != len(self.joint_idx) or not pts or min(len(p) for p in pts) == 0:
            raise ValueError(
                "LinkPointFloorConstraint needs one non-empty point array per joint index"
            )
        self.rows_per_link = max(1, int(rows_per_link))
        max_pts = max(len(p) for p in pts)
        p_max = max(max_pts, self.rows_per_link)
        self.points = np.zeros((len(pts), p_max, 3), dtype=np.float64)
        self.valid = np.zeros((len(pts), p_max), dtype=bool)
        for i, p in enumerate(pts):
            self.points[i, : len(p)] = p
            # Fill padding slots with a valid point from the same link (masked to large finite z)
            # so a link with fewer points than rows_per_link never degrades other links' budgets.
            if len(p) < p_max:
                self.points[i, len(p) :] = p[0]
            self.valid[i, : len(p)] = True
        self.gain = float(gain)
        self.penalty = float(penalty)
        self.margin = float(margin)
        self.num_rows = len(pts) * self.rows_per_link

    def lowest(self, joint_tfs: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Heights ``[L, P_max]`` (padding slots ``+1e6``) and ``[L, rows_per_link]`` indices."""
        tfs = joint_tfs[self.joint_idx]
        z_raw = tfs[:, None, 2, 3] + jnp.einsum("lb,lpb->lp", tfs[:, 2, :3], self.points)
        pad_z = jnp.asarray(1e6, dtype=z_raw.dtype)
        z = jnp.where(self.valid, z_raw, pad_z)
        cols = jnp.arange(z.shape[1])[None, :]
        zz = z
        sel = []
        for _ in range(self.rows_per_link):
            idx = jnp.argmin(zz, axis=1)
            sel.append(idx)
            zz = jnp.where(cols == idx[:, None], jnp.inf, zz)
        return z, jnp.stack(sel, axis=1)

    def rows_with_fk(
        self, joint_tfs: jax.Array, jv: jax.Array, jw: jax.Array, ref: Any
    ) -> tuple[jax.Array, jax.Array]:
        z, sel = self.lowest(joint_tfs)
        h = jnp.take_along_axis(z, sel, axis=1).reshape(-1) - self.margin
        rows_joint = np.repeat(self.joint_idx, self.rows_per_link)
        p = jnp.take_along_axis(jnp.asarray(self.points), sel[..., None], axis=1).reshape(-1, 3)
        r = jnp.einsum("kab,kb->ka", joint_tfs[rows_joint, :3, :3], p)
        jac = point_jacobians(jv[rows_joint], jw[rows_joint], r)
        return -jac[:, 2], self.gain * h

    def rows(self, q: jax.Array, ref: Any) -> tuple[jax.Array, jax.Array]:
        joint_tfs = self.robot.joint_to_world_transforms(q)
        jv, jw = self.robot._joint_jacobians(joint_tfs)
        return self.rows_with_fk(joint_tfs, jv, jw, ref)


@jax.tree_util.register_static
class CapsuleSelfCollision(InequalityConstraint):
    """Self-collision CBF on 1–2 link bounding capsules (EMR Eq. 4 & 12).

    Barrier: ``h = ||p_b - p_a|| - r_a - r_b - margin`` where ``(p_a, p_b)``
    are the closed-form closest segment points. Uses double-``where`` safe-norm
    and ``float32``-key ``lax.top_k`` selection.
    """

    def __init__(
        self,
        robot: Any,
        joint_idx: Any,
        p0: Any,
        p1: Any,
        radius: Any,
        pairs: Any,
        max_rows: int | None = 48,
        gain: float = 10.0,
        penalty: float | None = None,
        margin: Any = 0.0,
    ) -> None:
        self.robot = robot
        self.joint_idx = np.asarray(joint_idx, dtype=np.int64).reshape(-1)
        self.p0 = np.asarray(p0, dtype=np.float64).reshape(-1, 3)
        self.p1 = np.asarray(p1, dtype=np.float64).reshape(-1, 3)
        self.radius = np.asarray(radius, dtype=np.float64).reshape(-1)
        self.pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
        if (
            not (len(self.joint_idx) == len(self.p0) == len(self.p1) == len(self.radius))
            or len(self.pairs) == 0
        ):
            raise ValueError(
                "CapsuleSelfCollision needs one joint index, segment, and radius per capsule, "
                "plus at least one pair"
            )
        margin_arr = np.asarray(margin, dtype=np.float64)
        if margin_arr.ndim and margin_arr.shape != (len(self.pairs),):
            raise ValueError(
                f"margin must be scalar or length {len(self.pairs)}, got {margin_arr.shape}"
            )
        self.margin = float(margin_arr) if not margin_arr.ndim else margin_arr
        self.offset = self.radius[self.pairs[:, 0]] + self.radius[self.pairs[:, 1]] + margin_arr
        self.gain = float(gain)
        self.penalty = float(DEFAULT_PENALTY if penalty is None else penalty)
        m = len(self.pairs)
        if max_rows is not None and int(max_rows) <= 0:
            raise ValueError(f"max_rows must be positive or None, got {max_rows!r}")
        self.max_rows = None if max_rows is None or int(max_rows) >= m else int(max_rows)
        self.num_rows = m if self.max_rows is None else self.max_rows
        # Symmetric difference of kinematic velocity masks: actuated DOFs that change
        # the relative pose of each capsule pair (floating base excluded).
        vmask = np.asarray(robot.velocity_mask, dtype=bool)
        ja = self.joint_idx[self.pairs[:, 0]]
        jb = self.joint_idx[self.pairs[:, 1]]
        chain_mask = vmask[ja] ^ vmask[jb]
        chain_mask[:, : int(robot.nv_floating)] = False
        self.pair_chain_mask = chain_mask

    def segments(self, joint_tfs: jax.Array) -> tuple[jax.Array, jax.Array]:
        """World-frame segment endpoints ``([C, 3], [C, 3])``."""
        tfs = joint_tfs[self.joint_idx]
        rot, pos = tfs[:, :3, :3], tfs[:, :3, 3]
        return (
            pos + jnp.einsum("cab,cb->ca", rot, self.p0),
            pos + jnp.einsum("cab,cb->ca", rot, self.p1),
        )

    def distances(self, joint_tfs: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Return ``(h [M], p_a [M, 3], p_b [M, 3])`` for all capsule pairs."""
        w0, w1 = self.segments(joint_tfs)
        a, b = self.pairs[:, 0], self.pairs[:, 1]
        pa, pb = segment_closest_points(w0[a], w1[a], w0[b], w1[b])
        d, _ = _safe_norm_and_unit(pb - pa)
        return d - self.offset, pa, pb

    def overflow_count_from_h(self, h: jax.Array, active_threshold: float = 0.0) -> jax.Array:
        if self.max_rows is None:
            return jnp.asarray(0, dtype=jnp.int32)
        n_active = jnp.sum(h < active_threshold).astype(jnp.int32)
        return jnp.maximum(n_active - jnp.asarray(self.num_rows, dtype=jnp.int32), 0)

    def overflow_count(self, joint_tfs: jax.Array, active_threshold: float = 0.0) -> jax.Array:
        """Number of capsule pairs with ``h < active_threshold`` exceeding ``num_rows``."""
        if self.max_rows is None:
            return jnp.asarray(0, dtype=jnp.int32)
        h, _, _ = self.distances(joint_tfs)
        return self.overflow_count_from_h(h, active_threshold=active_threshold)

    def active_dof_mask_from_h(self, h: jax.Array, dist_thresh: float = 0.015) -> jax.Array:
        near = h <= float(dist_thresh)
        return jnp.any(near[:, None] & jnp.asarray(self.pair_chain_mask), axis=0)

    def active_dof_mask(self, joint_tfs: jax.Array, dist_thresh: float = 0.015) -> jax.Array:
        """Boolean ``(nv,)`` mask of actuated DOFs driving any pair with ``h <= dist_thresh``."""
        h, _, _ = self.distances(joint_tfs)
        return self.active_dof_mask_from_h(h, dist_thresh=dist_thresh)

    def active_dof_activity_from_h(self, h: jax.Array, dist_thresh: float = 0.015) -> jax.Array:
        """Graded ``(nv,)`` proximity activity in ``[0, 1]`` from pair clearances ``h``."""
        thresh = float(dist_thresh)
        if thresh <= 0.0:
            return self.active_dof_mask_from_h(h, dist_thresh=0.0).astype(jnp.float64)
        prox = jnp.clip(1.0 - h / thresh, 0.0, 1.0)
        mask = jnp.asarray(self.pair_chain_mask, dtype=jnp.float64)
        return jnp.max(prox[:, None] * mask, axis=0)

    def active_dof_activity(self, joint_tfs: jax.Array, dist_thresh: float = 0.015) -> jax.Array:
        """Graded ``(nv,)`` proximity activity in ``[0, 1]`` for pairs within ``dist_thresh``."""
        h, _, _ = self.distances(joint_tfs)
        return self.active_dof_activity_from_h(h, dist_thresh=dist_thresh)

    def rows_and_overflow_with_fk(
        self, joint_tfs: jax.Array, jv: jax.Array, jw: jax.Array, ref: Any
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        h, pa, pb = self.distances(joint_tfs)
        ov = self.overflow_count_from_h(h)
        keep = slice(None) if self.max_rows is None else _top_k_smallest_indices(h, self.max_rows)
        pairs = jnp.asarray(self.pairs)[keep]
        ja = jnp.asarray(self.joint_idx)[pairs[:, 0]]
        jb = jnp.asarray(self.joint_idx)[pairs[:, 1]]
        pa, pb, h = pa[keep], pb[keep], h[keep]
        _, n = _safe_norm_and_unit(pb - pa)
        jpa = point_jacobians(jv[ja], jw[ja], pa - joint_tfs[ja, :3, 3])
        jpb = point_jacobians(jv[jb], jw[jb], pb - joint_tfs[jb, :3, 3])
        jac = jnp.einsum("ka,kav->kv", n, jpb - jpa)
        return -jac, self.gain * h, ov

    def rows_with_fk(
        self, joint_tfs: jax.Array, jv: jax.Array, jw: jax.Array, ref: Any
    ) -> tuple[jax.Array, jax.Array]:
        g, h, _ = self.rows_and_overflow_with_fk(joint_tfs, jv, jw, ref)
        return g, h

    def rows(self, q: jax.Array, ref: Any) -> tuple[jax.Array, jax.Array]:
        joint_tfs = self.robot.joint_to_world_transforms(q)
        jv, jw = self.robot._joint_jacobians(joint_tfs)
        return self.rows_with_fk(joint_tfs, jv, jw, ref)


def _clamped_reference_configuration(robot: Any) -> np.ndarray:
    """Reference configuration with actuated joints clamped to finite URDF limits.

    Matches the clamped ``qpos0`` reference pose used by
    :func:`hhtools.retarget.frax_backend.proxies._filter_exclude_pairs`.
    """
    q_ref = np.asarray(robot.default_configuration, dtype=np.float64).copy()
    nq_f = int(getattr(robot, "nq_floating", 0))
    if len(q_ref) <= nq_f:
        return q_ref
    lo_raw = getattr(robot, "actuated_joint_lower_limits", None)
    hi_raw = getattr(robot, "actuated_joint_upper_limits", None)
    if lo_raw is not None and hi_raw is not None:
        lo = np.asarray(lo_raw, dtype=np.float64).reshape(-1)
        hi = np.asarray(hi_raw, dtype=np.float64).reshape(-1)
        if len(lo) == len(q_ref) - nq_f and len(hi) == len(lo):
            valid = np.isfinite(lo) & np.isfinite(hi) & (lo <= hi)
            act = q_ref[nq_f:]
            q_ref[nq_f:] = np.where(valid, np.clip(act, lo, hi), act)
    return q_ref


def compute_capsule_zero_pose_margins(
    robot: Any,
    joint_idx: Any,
    p0: Any,
    p1: Any,
    radius: Any,
    pairs: Any,
    *,
    margin: float = 0.002,
    verify_sphere_overlap: bool = False,
) -> np.ndarray:
    """Compute per-pair zero-pose capsule margins with optional sphere verification.

    Evaluates capsule distances at the limit-clamped reference configuration so
    default behavior strictly upholds ``h(q_ref) >= 0`` (zero artificial push
    at rest).  When ``verify_sphere_overlap=True`` (opt-in EMR v0.2.0 rule for
    tightly hand-fitted capsule sets), a negative reference-pose capsule
    distance (``d0 < 0``) is retained only when the two links' collision
    spheres also overlap there; otherwise ``d0`` is clamped to ``0.0``.
    """
    tmp = CapsuleSelfCollision(
        robot, joint_idx, p0, p1, radius, pairs, max_rows=None, gain=1.0, margin=0.0
    )
    q0 = jnp.asarray(_clamped_reference_configuration(robot), dtype=jnp.float64)
    tfs0 = robot.joint_to_world_transforms(q0)
    d0 = np.asarray(tmp.distances(tfs0)[0], dtype=np.float64)

    if (
        verify_sphere_overlap
        and np.any(d0 < 0.0)
        and bool(getattr(robot, "has_collision_data", False))
    ):
        try:
            d0_eff = d0.copy()
            j_arr = tmp.joint_idx
            if hasattr(robot, "_link_collision_positions") and hasattr(
                robot, "flat_collision_parent_idxs"
            ):
                pos_sph = np.asarray(robot._link_collision_positions(tfs0), dtype=np.float64)
                rad_sph = np.asarray(robot.flat_collision_radii, dtype=np.float64)
                own_sph = np.asarray(robot.flat_collision_parent_idxs, dtype=np.int64)
                for idx, (ia, ib) in enumerate(tmp.pairs):
                    if d0_eff[idx] >= 0.0:
                        continue
                    ja_c, jb_c = int(j_arr[ia]), int(j_arr[ib])
                    sa = own_sph == ja_c
                    sb = own_sph == jb_c
                    if np.any(sa) and np.any(sb):
                        diff = pos_sph[sa][:, None, :] - pos_sph[sb][None, :, :]
                        d_sph = (
                            np.linalg.norm(diff, axis=-1)
                            - rad_sph[sa][:, None]
                            - rad_sph[sb][None, :]
                        )
                        if float(np.min(d_sph)) >= 0.0:
                            d0_eff[idx] = 0.0
            elif bool(getattr(robot, "has_sc_data", False)):
                sc_pairs = np.asarray(robot.sc_pairs)
                k_sph = int(np.asarray(robot.padded_collision_positions).shape[1])
                frame = np.asarray(robot.collision_slice_indices) // k_sph
                d_sph0 = np.asarray(robot.self_collision_distances(q0), dtype=np.float64)
                if len(sc_pairs) == len(d_sph0) and len(sc_pairs) > 0:
                    sphere_min_d0: dict[tuple[int, int], float] = {}
                    fa = frame[sc_pairs[:, 0]]
                    fb = frame[sc_pairs[:, 1]]
                    for ja_s, jb_s, ds in zip(fa, fb, d_sph0, strict=True):
                        key = (int(ja_s), int(jb_s)) if ja_s <= jb_s else (int(jb_s), int(ja_s))
                        prev = sphere_min_d0.get(key)
                        val = float(ds)
                        if prev is None or val < prev:
                            sphere_min_d0[key] = val
                    for idx, (ia, ib) in enumerate(tmp.pairs):
                        if d0_eff[idx] >= 0.0:
                            continue
                        ja_c, jb_c = int(j_arr[ia]), int(j_arr[ib])
                        key = (ja_c, jb_c) if ja_c <= jb_c else (jb_c, ja_c)
                        sph_d = sphere_min_d0.get(key)
                        if sph_d is not None and sph_d >= 0.0:
                            d0_eff[idx] = 0.0
            d0 = d0_eff
        except AttributeError as exc:
            import logging

            logging.getLogger(__name__).debug(
                "skipping zero-pose sphere-overlap check (missing robot attribute): %s", exc
            )

    return np.minimum(float(margin), d0)


@jax.tree_util.register_static
class LinkPairSelfCollision(SelfCollisionConstraint):
    """Dense ``[K, K]`` block-matmul self-collision CBF for sphere models.

    Selects the closest sphere pair(s) per link pair first, then runs
    ``float32``-key ``lax.top_k`` over link pairs — dramatically faster than
    running ``top_k`` over all raw sphere pairs on custom ``frax_collision.yaml``
    sphere models.
    """

    def __init__(
        self,
        robot: Any,
        max_rows: int | None = None,
        gain: float = 10.0,
        penalty: float | None = None,
        margin: Any = 0.0,
        pairs_per_link: int = 1,
        multi_links: int | None = None,
    ) -> None:
        kwargs = {} if penalty is None else {"penalty": float(penalty)}
        super().__init__(robot, max_rows=None, gain=float(gain), margin=0.0, **kwargs)
        margin_arr = np.asarray(margin, dtype=np.float64)
        n_sc = len(np.asarray(robot.sc_pairs))
        if margin_arr.ndim and margin_arr.shape != (n_sc,):
            raise ValueError(f"margin: one value per sphere pair ({n_sc}), got {margin_arr.shape}")
        self.margin = float(margin_arr) if not margin_arr.ndim else margin_arr
        if robot.has_root_collision_data:
            raise ValueError("LinkPairSelfCollision: spheres fixed to the root are not supported")
        if max_rows is not None and int(max_rows) <= 0:
            raise ValueError(f"max_rows must be positive or None, got {max_rows!r}")
        if multi_links is not None and int(multi_links) < 0:
            raise ValueError(f"multi_links must be non-negative or None, got {multi_links!r}")
        self.blocks = self._link_pair_blocks(robot)
        self.num_link_pairs = len(self.blocks["a"])
        self._set_num_rows(self.num_link_pairs, max_rows)
        block_width = int(self.blocks["offsets"].shape[1])
        self.pairs_per_link = min(max(1, int(pairs_per_link)), max(1, block_width))
        self.multi_links = (
            self.num_rows if multi_links is None else min(int(multi_links), self.num_rows)
        )
        if self.pairs_per_link > 1:
            self.num_rows += self.multi_links * (self.pairs_per_link - 1)
        vmask = np.asarray(robot.velocity_mask, dtype=bool)
        chain_mask = vmask[self.blocks["a"]] ^ vmask[self.blocks["b"]]
        chain_mask[:, : int(robot.nv_floating)] = False
        self.pair_chain_mask = chain_mask

    def _link_pair_blocks(self, robot: Any) -> dict[str, Any]:
        pairs = np.asarray(robot.sc_pairs)
        k = np.asarray(robot.padded_collision_positions).shape[1]
        flat = np.asarray(robot.collision_slice_indices)
        frame, slot = flat // k, flat % k
        a, b = frame[pairs[:, 0]], frame[pairs[:, 1]]
        sa, sb = slot[pairs[:, 0]], slot[pairs[:, 1]]
        swap = a > b
        a, b = np.where(swap, b, a), np.where(swap, a, b)
        sa, sb = np.where(swap, sb, sa), np.where(swap, sa, sb)
        if np.any(a == b):
            raise ValueError("a self-collision pair inside one frame")
        link_pairs, lp = np.unique(np.stack([a, b], axis=1), axis=0, return_inverse=True)
        lp = lp.reshape(-1)
        n = len(link_pairs)
        radii = np.asarray(robot.flat_collision_radii, dtype=np.float64)
        offset = (
            radii[pairs[:, 0]]
            + radii[pairs[:, 1]]
            + np.asarray(robot.sc_tols, dtype=np.float64)
            + np.broadcast_to(np.asarray(self.margin, dtype=np.float64), (len(pairs),))
        )
        offsets = np.full((n, k, k), -np.inf, dtype=np.float64)
        offsets[lp, sa, sb] = offset
        valid = np.zeros((n, k, k), dtype=bool)
        valid[lp, sa, sb] = True
        index = np.zeros((n, k, k), dtype=np.int64)
        index[lp, sa, sb] = np.arange(len(pairs))
        return {
            "a": link_pairs[:, 0],
            "b": link_pairs[:, 1],
            "offsets": offsets.reshape(n, k * k),
            "valid": valid.reshape(n, k * k),
            "index": index.reshape(n, k * k),
        }

    def closest_per_link_pair(self, joint_tfs: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        bl = self.blocks
        padded = jax.vmap(transform_points)(joint_tfs, self.robot.padded_collision_positions)
        pos = padded.reshape(-1, 3)[self.robot.collision_slice_indices]
        p = padded - joint_tfs[0, :3, 3]
        pa, pb = p[bl["a"]], p[bl["b"]]
        d2 = (
            jnp.sum(pa * pa, axis=-1)[:, :, None]
            + jnp.sum(pb * pb, axis=-1)[:, None, :]
            - 2.0 * jnp.einsum("lik,ljk->lij", pa, pb)
        )
        h = jnp.sqrt(jnp.maximum(d2, 0.0)).reshape(len(bl["a"]), -1) - bl["offsets"]
        if self.pairs_per_link > 1:
            return h, jnp.asarray(bl["index"]), pos
        arg = jnp.argmin(h, axis=1)
        idx = jnp.take_along_axis(jnp.asarray(bl["index"]), arg[:, None], axis=1)[:, 0]
        return jnp.take_along_axis(h, arg[:, None], axis=1)[:, 0], idx, pos

    def overflow_count(self, joint_tfs: jax.Array, active_threshold: float = 0.0) -> jax.Array:
        """Number of active link pairs exceeding ``max_rows``."""
        if self.max_rows is None:
            return jnp.asarray(0, dtype=jnp.int32)
        h_val, _, _ = self.closest_per_link_pair(joint_tfs)
        h_lp = jnp.min(h_val, axis=1) if self.pairs_per_link > 1 else h_val
        n_active = jnp.sum(h_lp < active_threshold).astype(jnp.int32)
        return jnp.maximum(n_active - jnp.asarray(self.max_rows, dtype=jnp.int32), 0)

    def active_dof_mask(self, joint_tfs: jax.Array, dist_thresh: float = 0.015) -> jax.Array:
        """Boolean ``(nv,)`` mask of actuated DOFs for link pairs with ``h <= dist_thresh``."""
        h_val, _, _ = self.closest_per_link_pair(joint_tfs)
        h_lp = jnp.min(h_val, axis=1) if self.pairs_per_link > 1 else h_val
        near = h_lp <= float(dist_thresh)
        return jnp.any(near[:, None] & jnp.asarray(self.pair_chain_mask), axis=0)

    def active_dof_activity(self, joint_tfs: jax.Array, dist_thresh: float = 0.015) -> jax.Array:
        """Graded ``(nv,)`` proximity activity in ``[0, 1]`` for pairs within ``dist_thresh``."""
        h_val, _, _ = self.closest_per_link_pair(joint_tfs)
        h_lp = jnp.min(h_val, axis=1) if self.pairs_per_link > 1 else h_val
        thresh = float(dist_thresh)
        if thresh <= 0.0:
            return (h_lp <= 0.0).any() * jnp.any(
                (h_lp <= 0.0)[:, None] & jnp.asarray(self.pair_chain_mask), axis=0
            ).astype(jnp.float64)
        prox = jnp.clip(1.0 - h_lp / thresh, 0.0, 1.0)
        mask = jnp.asarray(self.pair_chain_mask, dtype=jnp.float64)
        return jnp.max(prox[:, None] * mask, axis=0)

    def rows_and_overflow_with_fk(
        self, joint_tfs: jax.Array, jv: jax.Array, jw: jax.Array, ref: Any
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        h_min, idx, pos = self.closest_per_link_pair(joint_tfs)
        if self.max_rows is None:
            ov = jnp.asarray(0, dtype=jnp.int32)
        else:
            h_lp = jnp.min(h_min, axis=1) if self.pairs_per_link > 1 else h_min
            n_active = jnp.sum(h_lp < 0.0).astype(jnp.int32)
            ov = jnp.maximum(n_active - jnp.asarray(self.max_rows, dtype=jnp.int32), 0)
        keep_valid: jax.Array | None = None
        if self.pairs_per_link > 1:
            h_block, index = h_min, idx
            valid_block = jnp.asarray(self.blocks["valid"])
            arg = jnp.argmin(h_block, axis=1)
            h1 = jnp.take_along_axis(h_block, arg[:, None], axis=1)[:, 0]
            i1 = jnp.take_along_axis(index, arg[:, None], axis=1)[:, 0]
            v1 = jnp.take_along_axis(valid_block, arg[:, None], axis=1)[:, 0]
            n_sel = self.num_link_pairs if self.max_rows is None else self.max_rows
            sel = _top_k_smallest_indices(h1, n_sel)
            multi = sel[: self.multi_links]
            # Mask out the already-selected primary argmin slot in both h_rest and valid_rest
            # so float64/float32 ties (and all-inf rows where top_k returns index 0) can never
            # duplicate i1 or treat a masked primary slot as a valid extra pair.
            cols = jnp.arange(h_block.shape[1])[None, :]
            not_primary = cols != arg[multi, None]
            h_rest = jnp.where(not_primary, h_block[multi], jnp.inf)
            valid_rest = valid_block[multi] & not_primary
            extra = jax.lax.top_k((-h_rest).astype(jnp.float32), self.pairs_per_link - 1)[1]
            keep = jnp.concatenate(
                [i1[sel], jnp.take_along_axis(index[multi], extra, axis=1).reshape(-1)]
            )
            keep_valid = jnp.concatenate(
                [v1[sel], jnp.take_along_axis(valid_rest, extra, axis=1).reshape(-1)]
            )
        else:
            keep = (
                idx if self.max_rows is None else idx[_top_k_smallest_indices(h_min, self.max_rows)]
            )
        pairs = jnp.asarray(self.robot.sc_pairs)[keep]
        margin = self.margin if np.ndim(self.margin) == 0 else jnp.asarray(self.margin)[keep]
        d_keep, normals = _safe_norm_and_unit(pos[pairs[:, 1]] - pos[pairs[:, 0]])
        h_keep = (
            d_keep
            - jnp.asarray(self.radii)[pairs[:, 0]]
            - jnp.asarray(self.radii)[pairs[:, 1]]
            - jnp.asarray(self.robot.sc_tols)[keep]
            - margin
        )
        # Use the guarded unit normal directly rather than robot._self_collision_jacobian,
        # which divides by the unguarded center distance and yields NaN at coincident spheres.
        ja = self.robot._link_collision_jacobians(joint_tfs, jv, jw, pairs[:, 0])
        jb = self.robot._link_collision_jacobians(joint_tfs, jv, jw, pairs[:, 1])
        jac = jnp.einsum("pi,pij->pj", normals, jb - ja)
        if keep_valid is not None:
            # Padded slots carry zero Jacobian and a large positive inactive barrier so they
            # never silently inject duplicated constraints for robot.sc_pairs[0].
            jac = jnp.where(keep_valid[:, None], jac, 0.0)
            h_keep = jnp.where(keep_valid, h_keep, jnp.asarray(1e6, dtype=h_keep.dtype))
        return -jac, self.gain * h_keep, ov

    def rows_with_fk(
        self, joint_tfs: jax.Array, jv: jax.Array, jw: jax.Array, ref: Any
    ) -> tuple[jax.Array, jax.Array]:
        g, h, _ = self.rows_and_overflow_with_fk(joint_tfs, jv, jw, ref)
        return g, h

    def rows(self, q: jax.Array, ref: Any) -> tuple[jax.Array, jax.Array]:
        joint_tfs = self.robot.joint_to_world_transforms(q)
        jv, jw = self.robot._joint_jacobians(joint_tfs)
        return self.rows_with_fk(joint_tfs, jv, jw, ref)
