# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
# Adapted in part from Extreme Motion Retargeting (EMR, Apache-2.0).
"""Keypoints + object-mesh interaction-mesh dexterous hand solver (KP mode).

Solves 21-keypoint hand retargeting with Delaunay exponential-weight Laplacian
interaction meshes on ``frax`` + ``JAX (CPU float64)`` + ``elastiqp.jax``:

* Stage 1 (warm-up on frame 0): unit bone-direction IK along the 20 finger chain edges
  + wrist palm-frame alignment prior + joint regularization.
* Stage 2 (per-frame Gauss-Newton SQP via ``lax.scan``): interaction-mesh Laplacian
  matching (21 keypoints + curvature/proximity-weighted object surface samples) +
  weak bone-direction prior + wrist prior + temporal smoothness, subject to:
  - hand-object convex-part non-penetration rows (elastic L1 via ElastiQP),
  - cross-finger capsule clearance rows across all finger pairs,
  - optional wrist pitch/yaw range rows and bimanual other-hand capsule clearance,
  - per-iteration step trust box and joint limits (or locked palm for Stage 3 Refit).

Zero heavy top-level imports: ``jax`` and ``elastiqp.jax`` are imported lazily on first
solve so CLI startup and Python 3.14 portable contracts stay untouched.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.signal import savgol_filter
from scipy.spatial import Delaunay, cKDTree
from scipy.spatial.transform import Rotation

from hhtools.retarget.dexterous.human_hand import (
    HAND_CHAIN_EDGES,
    HAND_FINGERTIP_INDICES,
    N_HAND_KEYPOINTS,
)
from hhtools.retarget.dexterous.model import DexterousHandModel

_CHAIN_EDGES_NP = np.asarray(HAND_CHAIN_EDGES, dtype=np.int64)
_MAX_COMPILED = 8


# --------------------------------------------------------------------------- object convex parts
@dataclass(frozen=True)
class ObjectConvexParts:
    """Convex-part plane representation ``n_local . x_local + b_local <= 0`` over ``T`` frames.

    Attributes:
        planes_local: ``(P, H, 4)`` outward half-space equations ``(nx, ny, nz, b)`` in each
            part's local frame (padding planes use ``n = 0, b = -1e3`` so they never bind).
        valid_parts: ``(P,)`` bool mask of real (non-padded) parts.
        part_poses: ``(T, P, 4, 4)`` per-frame world transforms of each part.
        outer_plane_mask: Optional ``(P, H)`` bool mask excluding internal CoACD seam planes.
        part_samples_local: Optional ``(P, S, 3)`` outer boundary samples for bidirectional
            convex-hull projection (:mod:`.parts_collision`).
        part_samples_mask: Optional ``(P, S)`` bool validity mask for ``part_samples_local``.
    """

    planes_local: NDArray[np.float64]
    valid_parts: NDArray[np.bool_]
    part_poses: NDArray[np.float64]
    outer_plane_mask: NDArray[np.bool_] | None = None
    part_samples_local: NDArray[np.float64] | None = None
    part_samples_mask: NDArray[np.bool_] | None = None

    @property
    def num_frames(self) -> int:
        return int(self.part_poses.shape[0])

    @property
    def num_parts(self) -> int:
        return int(self.planes_local.shape[0])

    @property
    def max_planes(self) -> int:
        return int(self.planes_local.shape[1])

    def world_planes(self) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Transform local half-spaces into world frame: ``(n_w [T, P, H, 3], b_w [T, P, H])``."""
        n_loc = self.planes_local[..., :3]  # (P, H, 3)
        b_loc = self.planes_local[..., 3]  # (P, H)
        R = self.part_poses[..., :3, :3]  # (T, P, 3, 3)
        t = self.part_poses[..., :3, 3]  # (T, P, 3)
        n_w = np.einsum("tpij,phj->tphi", R, n_loc)
        b_w = b_loc[None, :, :] - np.einsum("tphi,tpi->tph", n_w, t)
        return n_w, b_w

    def slice_frames(self, start: int, stop: int) -> ObjectConvexParts:
        """Return a shallow frame slice ``[start:stop]`` sharing local part geometry."""
        return ObjectConvexParts(
            planes_local=self.planes_local,
            valid_parts=self.valid_parts,
            part_poses=self.part_poses[start:stop],
            outer_plane_mask=self.outer_plane_mask,
            part_samples_local=self.part_samples_local,
            part_samples_mask=self.part_samples_mask,
        )

    @classmethod
    def from_box_extents(
        cls,
        extents: NDArray[np.float64] | tuple[float, float, float],
        poses: NDArray[np.float64],
    ) -> ObjectConvexParts:
        """Single-part convex representation of an axis-aligned box with full ``extents``."""
        half = 0.5 * np.asarray(extents, dtype=np.float64).reshape(3)
        normals = np.array(
            [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
            dtype=np.float64,
        )
        offsets = -np.array(
            [half[0], half[0], half[1], half[1], half[2], half[2]], dtype=np.float64
        )
        planes = np.column_stack([normals, offsets])[None, :, :]  # (1, 6, 4)
        # Uniform boundary samples across corners, edges, and 6 faces for bidirectional hull checks.
        grid = np.linspace(-1.0, 1.0, 5)
        u, v = np.meshgrid(grid, grid, indexing="ij")
        uv = np.column_stack([u.ravel(), v.ravel()])
        face_pts: list[NDArray[np.float64]] = []
        for axis in range(3):
            other = [i for i in range(3) if i != axis]
            for sign in (-1.0, 1.0):
                pts_f = np.empty((len(uv), 3), dtype=np.float64)
                pts_f[:, axis] = sign * half[axis]
                pts_f[:, other[0]] = uv[:, 0] * half[other[0]]
                pts_f[:, other[1]] = uv[:, 1] * half[other[1]]
                face_pts.append(pts_f)
        samples = np.unique(np.vstack(face_pts), axis=0)[None, :, :]  # (1, S, 3)
        p = np.asarray(poses, dtype=np.float64)
        if p.ndim == 3:
            p = p[:, None, :, :]
        return cls(
            planes_local=planes,
            valid_parts=np.array([True], dtype=bool),
            part_poses=p,
            outer_plane_mask=np.ones((1, 6), dtype=bool),
            part_samples_local=samples,
            part_samples_mask=np.ones((1, samples.shape[1]), dtype=bool),
        )

    @classmethod
    def from_convex_part_decomposition(
        cls,
        decomp: Any,
        poses: NDArray[np.float64],
    ) -> ObjectConvexParts:
        """Adapt a Phase 3 :class:`ConvexPartDecomposition` and rigid ``poses (T, 4, 4)``."""
        parts = tuple(getattr(decomp, "parts", ()))
        P = len(parts)
        if P == 0:
            raise ValueError("ConvexPartDecomposition contains no parts")

        part_eqs: list[NDArray[np.float64]] = []
        part_ext: list[NDArray[np.bool_]] = []
        for part in parts:
            if hasattr(part, "normals") and hasattr(part, "offsets"):
                nrm = np.asarray(part.normals, dtype=np.float64)
                off = np.asarray(part.offsets, dtype=np.float64).reshape(-1, 1)
                # Phase 3 convention: normals @ x <= offsets  <=>  normals @ x - offsets <= 0.
                eq = np.hstack([nrm, -off])
                ext = getattr(part, "exterior_mask", None)
                ext_arr = (
                    np.asarray(ext, dtype=bool)
                    if ext is not None and len(ext) == len(eq)
                    else np.ones(len(eq), dtype=bool)
                )
            else:
                eq = np.asarray(part.planes, dtype=np.float64)
                seam = getattr(part, "internal_seam_mask", None)
                ext_arr = (
                    ~np.asarray(seam, dtype=bool)
                    if seam is not None and len(seam) == len(eq)
                    else np.ones(len(eq), dtype=bool)
                )
            part_eqs.append(eq)
            part_ext.append(ext_arr)

        H = max((len(eq) for eq in part_eqs), default=6)
        planes = np.zeros((P, H, 4), dtype=np.float64)
        planes[..., 3] = -1e3
        outer_mask = np.zeros((P, H), dtype=bool)
        for pi, (eq, ext_arr) in enumerate(zip(part_eqs, part_ext, strict=True)):
            m = len(eq)
            planes[pi, :m] = eq
            outer_mask[pi, :m] = ext_arr

        p = np.asarray(poses, dtype=np.float64)
        if p.ndim == 3:
            p = np.broadcast_to(p[:, None, :, :], (p.shape[0], P, 4, 4)).copy()
        return cls(
            planes_local=planes,
            valid_parts=np.ones(P, dtype=bool),
            part_poses=p,
            outer_plane_mask=outer_mask,
        )


# --------------------------------------------------------------------------- geometry helpers
def _palm_frame_svd_single(keypoints: NDArray[np.float64]) -> NDArray[np.float64]:
    pts = np.asarray(keypoints, dtype=np.float64)[[0, 5, 9]]
    x_vec = pts[0] - pts[2]
    centered = pts - pts.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered)
    normal = vt[2].copy()
    x = x_vec - float(np.dot(x_vec, normal)) * normal
    nx = float(np.linalg.norm(x))
    x = x / nx if nx > 1e-12 else np.array([1.0, 0.0, 0.0], dtype=np.float64)
    z = np.cross(x, normal)
    nz = float(np.linalg.norm(z))
    if nz < 1e-12:
        return np.eye(3, dtype=np.float64)
    z = z / nz
    if float(np.dot(z, pts[1] - pts[2])) < 0.0:
        normal, z = -normal, -z
    return np.stack([x, normal, z], axis=1)


def palm_frame(keypoints: NDArray[np.float64]) -> NDArray[np.float64]:
    """``(..., 3, 3)`` canonical palm rotation frame from keypoints ``0 / 5 / 9``."""
    kp = np.asarray(keypoints, dtype=np.float64)
    a = kp[..., 0, :] - kp[..., 9, :]
    b = kp[..., 5, :] - kp[..., 9, :]
    na = np.linalg.norm(a, axis=-1, keepdims=True)
    c = np.cross(b, a)
    nc = np.linalg.norm(c, axis=-1, keepdims=True)
    degen = (na[..., 0] < 1e-10) | (nc[..., 0] < 1e-10)
    if np.any(degen):
        if kp.ndim == 2:
            return _palm_frame_svd_single(kp)
        out = np.empty((*kp.shape[:-2], 3, 3), dtype=np.float64)
        ok = ~degen
        if np.any(ok):
            xo = a[ok] / na[ok]
            no = c[ok] / nc[ok]
            out[ok] = np.stack([xo, no, np.cross(xo, no)], axis=-1)
        for idx in np.argwhere(degen):
            t = tuple(idx)
            out[t] = _palm_frame_svd_single(kp[t])
        return out
    x = a / na
    normal = c / nc
    z = np.cross(x, normal)
    return np.stack([x, normal, z], axis=-1)


def palm_alignment(hand_model: DexterousHandModel) -> NDArray[np.float64]:
    """``(3, 3)`` rotation ``R_align`` mapping human palm frame to robot palm frame at rest."""
    rest_kp = hand_model.rest_keypoints()
    r_robot = palm_frame(rest_kp)
    # R_robot_world = R_human_palm @ R_align => at rest (R_robot_world = I), R_align = R_robot^T.
    return r_robot.T


def unwrap_rotvec(rotvec: NDArray[np.float64]) -> NDArray[np.float64]:
    """Continuously unwrap axis-angle vectors ``(T, 3)`` across ``2*pi`` branch cuts.

    Preserves accumulated ``2*pi`` winding even across exact-identity samples
    (where the input axis-angle norm is near zero).
    """
    rv = np.array(rotvec, dtype=np.float64, copy=True)
    T = len(rv)
    if T <= 1:
        return rv
    th = np.linalg.norm(rv, axis=1)
    ok = th > 1e-9
    u = np.where(ok[:, None], rv / np.where(ok, th, 1.0)[:, None], 0.0)
    two_pi = 2.0 * math.pi
    for t in range(1, T):
        if ok[t]:
            s = th[t] + two_pi * round((float(u[t] @ rv[t - 1]) - th[t]) / two_pi)
            rv[t] = u[t] * s
        else:
            prev_n = float(np.linalg.norm(rv[t - 1]))
            if prev_n > 1e-9:
                k_id = round(prev_n / two_pi)
                if k_id != 0:
                    rv[t] = (rv[t - 1] / prev_n) * (two_pi * k_id)
                else:
                    rv[t] = 0.0
            else:
                rv[t] = 0.0
    return rv


def sample_object_points(
    mesh_or_extents: Any,
    tips_local: NDArray[np.float64],
    *,
    count: int = 48,
    seed: int = 0,
    sigma: float = 0.05,
    alpha: float = 4.0,
) -> NDArray[np.float64]:
    """Sample ``(count, 3)`` object-frame points weighted by area, curvature & tip proximity."""
    import trimesh

    if isinstance(mesh_or_extents, trimesh.Trimesh):
        mesh = mesh_or_extents
    else:
        ext = np.asarray(mesh_or_extents, dtype=np.float64).reshape(3)
        mesh = trimesh.creation.box(extents=np.maximum(ext, 1e-3))

    areas = np.asarray(mesh.area_faces, dtype=np.float64)
    centers = np.asarray(mesh.triangles_center, dtype=np.float64)
    triangles = np.asarray(mesh.triangles, dtype=np.float64)
    adj = np.asarray(mesh.face_adjacency, dtype=np.int64).reshape(-1, 2)
    ang = np.abs(np.asarray(mesh.face_adjacency_angles, dtype=np.float64))
    if adj.size and ang.size:
        curv = np.zeros(len(areas), dtype=np.float64)
        np.add.at(curv, adj[:, 0], ang)
        np.add.at(curv, adj[:, 1], ang)
        curv = np.where(np.isfinite(curv) & (curv > 0.0), curv, 0.0)
        if curv.max() > 0.0:
            curv = curv / curv.max()
    else:
        curv = np.ones(len(areas), dtype=np.float64)

    tips = np.asarray(tips_local, dtype=np.float64).reshape(-1, 3)
    if len(tips) > 0:
        dist, _ = cKDTree(tips).query(centers, k=1)
        d2 = np.asarray(dist, dtype=np.float64) ** 2
        prox = np.exp(-0.5 * d2 / max(sigma * sigma, 1e-9))
        if prox.max() > 0.0:
            prox = prox / prox.max()
    else:
        prox = np.zeros(len(areas), dtype=np.float64)

    w = areas * (1.0 + curv + float(alpha) * prox)
    if not np.all(np.isfinite(w)) or float(w.sum()) <= 0.0:
        w = np.maximum(areas, 1e-12)
    rng = np.random.default_rng(int(seed))
    fi = rng.choice(len(areas), size=int(count), replace=True, p=w / w.sum())
    uv = rng.random((int(count), 2))
    su = np.sqrt(uv[:, 0])
    bary = np.column_stack((1.0 - su, su * (1.0 - uv[:, 1]), su * uv[:, 1]))
    return np.einsum("nf,nfd->nd", bary, triangles[fi])


def _neighbor_graph(points: NDArray[np.float64]) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Delaunay neighbor CSR graph with kNN fallback for coplanar/degenerate point sets."""
    n = len(points)
    try:
        indptr, indices = Delaunay(points, qhull_options="QJ").vertex_neighbor_vertices
        return np.asarray(indptr, dtype=np.int64), np.asarray(indices, dtype=np.int64)
    except Exception:
        k = min(6, max(n - 1, 1))
        _, nbrs = cKDTree(points).query(points, k=k + 1)
        if nbrs.ndim == 1:
            nbrs = nbrs[:, None]
        rows: list[NDArray[np.int64]] = []
        indptr_l = [0]
        for i in range(n):
            nb = np.asarray([int(j) for j in nbrs[i] if int(j) != i], dtype=np.int64)
            rows.append(nb)
            indptr_l.append(indptr_l[-1] + len(nb))
        indices = np.concatenate(rows) if rows else np.zeros(0, dtype=np.int64)
        return np.asarray(indptr_l, dtype=np.int64), indices


def _edge_laplacian(
    points: NDArray[np.float64],
    indptr: NDArray[np.int64],
    indices: NDArray[np.int64],
    decay_k: float,
    eps: float = 1e-6,
) -> NDArray[np.float64]:
    """``(F, N, N)`` normalized exponential-weight Laplacian on fixed CSR edges."""
    F, n = points.shape[:2]
    deg = np.diff(indptr)
    i = np.repeat(np.arange(n, dtype=np.int64), deg)
    j = indices
    L = np.zeros((F, n, n), dtype=np.float64)
    if len(i) == 0:
        return L
    w = np.exp(-float(decay_k) * np.linalg.norm(points[:, j] - points[:, i], axis=2))
    row_sum = np.zeros((F, n), dtype=np.float64)
    has = np.flatnonzero(deg > 0)
    row_sum[:, has] = np.add.reduceat(w, indptr[has], axis=1)
    L[:, i, j] = -w / np.where(row_sum[:, i] > eps, row_sum[:, i], 1.0)
    L[:, has, has] = 1.0
    return L


def strided_topology(
    points: NDArray[np.float64],
    decay_k: float = 15.0,
    stride: int = 4,
    disp_tol: float = 0.015,
) -> tuple[NDArray[np.float64], int]:
    """Build ``(T, N, N)`` strided Delaunay interaction-mesh Laplacians + Delaunay run count."""
    T, N, _ = points.shape
    stride = max(int(stride), 1)
    tol2 = float(disp_tol) ** 2
    out = np.zeros((T, N, N), dtype=np.float64)
    runs = 0
    a = 0
    while a < T:
        b = a + 1
        while b < T and (b - a) < stride:
            if tol2 > 0.0:
                diff = points[b] - points[a]
                if float(np.max(np.sum(diff * diff, axis=-1))) > tol2:
                    break
            b += 1
        indptr, idx = _neighbor_graph(points[a])
        out[a:b] = _edge_laplacian(points[a:b], indptr, idx, decay_k)
        runs += 1
        a = b
    return out, runs


# --------------------------------------------------------------------------- settings & result
@dataclass(frozen=True)
class InteractionMeshSettings:
    """Hyperparameters for the KP 21-keypoint interaction-mesh dexterous solver."""

    decay_k: float = 15.0
    object_samples: int = 48
    sample_sigma: float = 0.05
    sample_alpha: float = 4.0
    topology_stride: int = 4
    topology_disp_tol: float = 0.015
    #: Reuse top-k object collision surface sample candidates across a frame's inner GN iterations.
    reuse_collision_candidates: bool = True
    iters_first: int = 12
    warmup_iters_first: int = 8
    iters: int = 6
    w_lap: float = 12.0
    w_bone: float = 1.5
    w_bone_warmup: float = 8.0
    w_wrist_pos: float = 8.0
    w_wrist_rot: float = 1.5
    w_smooth_theta: float = 0.25
    w_smooth_wrist_t: float = 2.0
    w_smooth_wrist_r: float = 0.5
    w_pad_contact: float = 35.0
    reference_fps: float = 50.0
    reg: float = 1e-4
    pen_margin_m: float = 0.0005
    self_margin_m: float = 0.002
    max_pen_rows: int = 48
    row_penalty: float = 1e5
    box_penalty: float = 1e7
    wrist_pos_bound_m: float = 0.05
    wrist_rot_bound_rad: float = 0.55
    step_t_m: float = 0.015
    step_rot_rad: float = 0.20
    step_joint_rad: float = 0.35
    qp_tol: float = 1e-6
    output_sg_window: int = 7
    output_sg_order: int = 2


@dataclass
class InteractionMeshResult:
    """Output of :meth:`InteractionMeshRetargeter.retarget`."""

    q: NDArray[np.float64]  # (T, 6 + n_act): [t(3), rotvec(3), theta_act(n_act)]
    q_raw: NDArray[np.float64]  # before Savitzky-Golay filter
    palm_poses: NDArray[np.float64]  # (T, 4, 4) world poses of robot palm
    fingers: NDArray[np.float64]  # (T, n_act) clamped actuated finger joints
    timing: dict[str, float] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------- JAX solver
def _jax_helpers():
    import jax.numpy as jnp

    def skew(a):
        z = jnp.zeros(a.shape[:-1], dtype=a.dtype)
        return jnp.stack(
            [
                jnp.stack([z, -a[..., 2], a[..., 1]], axis=-1),
                jnp.stack([a[..., 2], z, -a[..., 0]], axis=-1),
                jnp.stack([-a[..., 1], a[..., 0], z], axis=-1),
            ],
            axis=-2,
        )

    def aa_to_quat(w):
        th2 = jnp.dot(w, w)
        small = th2 < 1e-12
        th = jnp.sqrt(jnp.where(small, 1.0, th2))
        hs = jnp.where(small, 0.5 - th2 / 48.0, jnp.sin(0.5 * th) / th)
        ch = jnp.where(small, 1.0 - th2 / 8.0, jnp.cos(0.5 * th))
        return jnp.concatenate([ch[None], hs * w])

    def quat_to_aa(q):
        q = q / jnp.maximum(jnp.linalg.norm(q), 1e-12)
        q = jnp.where(q[0] < 0.0, -q, q)
        v = q[1:]
        s2 = jnp.dot(v, v)
        small = s2 < 1e-16
        s = jnp.sqrt(jnp.where(small, 1.0, s2))
        sc = jnp.where(small, 2.0 / jnp.maximum(q[0], 1e-12), 2.0 * jnp.arctan2(s, q[0]) / s)
        return sc * v

    def quat_to_rotmat(q):
        w, x, y, z = q[0], q[1], q[2], q[3]
        return jnp.array(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
            ],
            dtype=q.dtype,
        )

    def rotmat_to_quat(rmat):
        t = jnp.trace(rmat)
        cands = jnp.stack(
            [
                jnp.array(
                    [
                        1.0 + t,
                        rmat[2, 1] - rmat[1, 2],
                        rmat[0, 2] - rmat[2, 0],
                        rmat[1, 0] - rmat[0, 1],
                    ]
                ),
                jnp.array(
                    [
                        rmat[2, 1] - rmat[1, 2],
                        1.0 + 2 * rmat[0, 0] - t,
                        rmat[0, 1] + rmat[1, 0],
                        rmat[0, 2] + rmat[2, 0],
                    ]
                ),
                jnp.array(
                    [
                        rmat[0, 2] - rmat[2, 0],
                        rmat[0, 1] + rmat[1, 0],
                        1.0 + 2 * rmat[1, 1] - t,
                        rmat[1, 2] + rmat[2, 1],
                    ]
                ),
                jnp.array(
                    [
                        rmat[1, 0] - rmat[0, 1],
                        rmat[0, 2] + rmat[2, 0],
                        rmat[1, 2] + rmat[2, 1],
                        1.0 + 2 * rmat[2, 2] - t,
                    ]
                ),
            ]
        )
        k = jnp.argmax(jnp.array([t, rmat[0, 0], rmat[1, 1], rmat[2, 2]]))
        q = cands[k]
        return q / jnp.maximum(jnp.linalg.norm(q), 1e-12)

    def segment_closest_params(p0, p1, q0, q1, eps=1e-12):
        d1, d2, r = p1 - p0, q1 - q0, p0 - q0
        a = jnp.sum(d1 * d1, axis=-1)
        e = jnp.sum(d2 * d2, axis=-1)
        b = jnp.sum(d1 * d2, axis=-1)
        c = jnp.sum(d1 * r, axis=-1)
        f = jnp.sum(d2 * r, axis=-1)
        a_s, e_s = jnp.maximum(a, eps), jnp.maximum(e, eps)
        q_pt = e <= eps
        denom = a * e - b * b
        par = denom <= eps * a_s * e_s
        s = jnp.where(par, 0.0, (b * f - c * e) / jnp.where(par, 1.0, denom))
        s = jnp.clip(s, 0.0, 1.0)
        t = (b * s + f) / e_s
        s = jnp.where(
            t < 0.0,
            jnp.clip(-c / a_s, 0.0, 1.0),
            jnp.where(t > 1.0, jnp.clip((b - c) / a_s, 0.0, 1.0), s),
        )
        t = jnp.clip(t, 0.0, 1.0)
        s = jnp.where(q_pt, jnp.clip(-c / a_s, 0.0, 1.0), s)
        t = jnp.where(q_pt, 0.0, t)
        return s, t

    return skew, aa_to_quat, quat_to_aa, quat_to_rotmat, rotmat_to_quat, segment_closest_params


def _jax_so3_log_and_body_jac():
    """Return a JAX function ``(R_cur, R_ref) -> (e, J_body)`` on SO(3).

    Under ``R_cur(v_b) = R_cur @ exp([v_b]_x) = exp([R_cur v_b]_x) @ R_cur``,
    the first-order derivative of ``e = log(R_cur @ R_ref.T)`` with respect to
    body angular velocity ``v_b`` is ``J_l^{-1}(e) @ R_cur``.
    """
    import jax.numpy as jnp

    skew, _, quat_to_aa, _, rotmat_to_quat, _ = _jax_helpers()

    def so3_log_and_body_jac(r_cur, r_ref):
        r_err = r_cur @ r_ref.T
        e = quat_to_aa(rotmat_to_quat(r_err))
        th2 = jnp.dot(e, e)
        small = th2 < 1e-6
        th = jnp.sqrt(jnp.where(small, 1.0, th2))
        half = 0.5 * th
        sin_h = jnp.sin(half)
        cos_h = jnp.cos(half)
        coef = jnp.where(
            small,
            (1.0 / 12.0) + th2 / 720.0,
            (1.0 / jnp.where(small, 1.0, th2)) - cos_h / jnp.maximum(2.0 * th * sin_h, 1e-12),
        )
        skew_e = skew(e)
        j_linv = jnp.eye(3, dtype=jnp.float64) - 0.5 * skew_e + coef * (skew_e @ skew_e)
        return e, j_linv @ r_cur

    return so3_log_and_body_jac


class InteractionMeshRetargeter:
    """Compiled JAX + ElastiQP 21-keypoint interaction-mesh dexterous hand solver."""

    def __init__(
        self,
        hand_model: DexterousHandModel,
        settings: InteractionMeshSettings | None = None,
    ) -> None:
        self.hand = hand_model
        self.settings = settings or InteractionMeshSettings()
        self.align = palm_alignment(hand_model)
        self._compiled: dict[tuple[Any, ...], Any] = {}

    def release(self) -> None:
        self._compiled.clear()

    def _compile_engine(
        self,
        *,
        n_nodes: int,
        n_parts: int,
        n_planes: int,
        has_object: bool,
        fixed_palm: bool,
        n_other_caps: int,
        has_wrist_rows: bool,
        has_pad_targets: bool = False,
    ):
        key = (
            n_nodes,
            n_parts,
            n_planes,
            has_object,
            fixed_palm,
            n_other_caps,
            has_wrist_rows,
            has_pad_targets,
        )
        if key in self._compiled:
            return self._compiled[key]
        if len(self._compiled) >= _MAX_COMPILED:
            self._compiled.pop(next(iter(self._compiled)))

        import elastiqp.jax as eqp
        import jax
        import jax.numpy as jnp

        skew, _, _, quat_to_rotmat, rotmat_to_quat, seg_params = _jax_helpers()
        so3_log_and_body_jac = _jax_so3_log_and_body_jac()
        st = self.settings
        hm = self.hand
        coupled = hm.coupled
        nv = coupled.nv
        n_act = hm.n_actuated

        kp_link = jnp.asarray(hm.kp_link_index, dtype=jnp.int32)
        kp_off = jnp.asarray(hm.kp_offsets_local, dtype=jnp.float64)
        e_parent = jnp.asarray(_CHAIN_EDGES_NP[:, 0], dtype=jnp.int32)
        e_child = jnp.asarray(_CHAIN_EDGES_NP[:, 1], dtype=jnp.int32)

        pad_lidx = jnp.asarray(hm.pad_link_index, dtype=jnp.int32)
        pad_pts = jnp.asarray(hm.geometry.pad_points, dtype=jnp.float64)
        pad_valid = jnp.asarray(hm.geometry.pad_valid, dtype=jnp.bool_)
        n_pads = int(pad_lidx.shape[0])

        q_lo = jnp.asarray(hm.spec.joint_lower, dtype=jnp.float64)
        q_hi = jnp.asarray(hm.spec.joint_upper, dtype=jnp.float64)

        # Surface samples for hand-object collision (cap to <= 512 farthest samples for speed).
        surf_pts_np = hm.geometry.surface_points
        surf_lidx_np = hm.geometry.surface_link_idx
        if len(surf_pts_np) > 512:
            stride_s = max(1, len(surf_pts_np) // 512)
            surf_pts_np = surf_pts_np[::stride_s][:512]
            surf_lidx_np = surf_lidx_np[::stride_s][:512]
        surf_pts = jnp.asarray(surf_pts_np, dtype=jnp.float64)
        surf_lidx = jnp.asarray(surf_lidx_np, dtype=jnp.int32)
        n_pen = min(int(st.max_pen_rows), len(surf_pts_np)) if has_object else 0

        # Cross-finger capsules.
        cap_lidx = jnp.asarray(hm.capsule_link_index, dtype=jnp.int32)
        cap_p0 = jnp.asarray(hm.geometry.capsule_p0, dtype=jnp.float64)
        cap_p1 = jnp.asarray(hm.geometry.capsule_p1, dtype=jnp.float64)
        cap_r = jnp.asarray(hm.geometry.capsule_radius, dtype=jnp.float64)
        has_self = len(hm.self_pairs) > 0
        if has_self:
            ci = jnp.asarray(hm.self_pairs[:, 0], dtype=jnp.int32)
            cj = jnp.asarray(hm.self_pairs[:, 1], dtype=jnp.int32)
            n_fp = hm.n_finger_pairs
            per_fp = hm.pairs_per_finger_pair
        else:
            ci = jnp.zeros(0, dtype=jnp.int32)
            cj = jnp.zeros(0, dtype=jnp.int32)
            n_fp = 0
            per_fp = 1

        step_cap = jnp.concatenate(
            [
                jnp.full(3, 0.0 if fixed_palm else float(st.step_t_m)),
                jnp.full(3, 0.0 if fixed_palm else float(st.step_rot_rad)),
                jnp.full(n_act, float(st.step_joint_rad)),
            ]
        )
        eye_nv = jnp.eye(nv, dtype=jnp.float64)
        G_box = jnp.concatenate([eye_nv, -eye_nv], axis=0)
        n_other_rows = len(hm.capsule_link_index) if n_other_caps > 0 else 0
        n_wrist_rows = 4 if (has_wrist_rows and not fixed_palm) else 0
        pen_vec = jnp.concatenate(
            [
                jnp.full(n_pen + n_fp + n_other_rows + n_wrist_rows, float(st.row_penalty)),
                jnp.full(2 * nv, float(st.box_penalty)),
            ]
        )

        def _select_pen_candidates(x, fr):
            P_c = coupled.link_poses(x)
            Ts_c = P_c[surf_lidx]
            Xs_c = jnp.einsum("nij,nj->ni", Ts_c[:, :3, :3], surf_pts) + Ts_c[:, :3, 3]
            vals_c = jnp.einsum("ni,phi->nph", Xs_c, fr["obj_n"]) + fr["obj_b"][None, :, :]
            sd_part_c = jnp.max(vals_c, axis=-1)
            sd_part_c = jnp.where(fr["obj_valid"][None, :], sd_part_c, 1e3)
            sd_min_c = jnp.min(sd_part_c, axis=-1)
            _, sel_c = jax.lax.top_k((-sd_min_c).astype(jnp.float32), n_pen)
            return sel_c

        def gn_step(x, x_prev, has_prev, fr, *, warmup: bool, fps_scale: float, cached_sel=None):
            P, Jv, Jw, orig = coupled.link_poses_and_jacobians(x)

            def jpt(l_idx, pts_w):
                return Jv[l_idx] - jnp.einsum("nij,njk->nik", skew(pts_w - orig[l_idx]), Jw[l_idx])

            # 21 robot keypoints & Jacobians.
            Tk = P[kp_link]
            kp_w = jnp.einsum("kij,kj->ki", Tk[:, :3, :3], kp_off) + Tk[:, :3, 3]  # (21, 3)
            J_kp = jpt(kp_link, kp_w)  # (21, 3, nv)

            # Bone-direction residuals along the 20 chain edges.
            e_vec = kp_w[e_child] - kp_w[e_parent]  # (20, 3)
            e_len2 = jnp.sum(e_vec * e_vec, axis=-1, keepdims=True)
            e_safe = jnp.sqrt(jnp.where(e_len2 > 1e-12, e_len2, 1.0))
            e_hat = jnp.where(e_len2 > 1e-12, e_vec / e_safe, 0.0)
            Je_raw = J_kp[e_child] - J_kp[e_parent]  # (20, 3, nv)
            proj = jnp.eye(3)[None, :, :] - jnp.einsum("ei,ej->eij", e_hat, e_hat)
            Je_hat = jnp.einsum("eij,ejk->eik", proj, Je_raw) / jnp.maximum(
                e_safe[:, :, None], 1e-6
            )
            wb = float(st.w_bone_warmup if warmup else st.w_bone)
            r_bone = (wb * (e_hat - fr["bone_dir"])).reshape(-1)
            J_bone = (wb * Je_hat).reshape(-1, nv)

            res_list = [r_bone]
            jac_list = [J_bone]

            # Stage 2 Laplacian interaction-mesh residuals.
            if not warmup:
                L_h = fr["L_hand"]  # (N, 21)
                lap_pred = L_h @ kp_w  # (N, 3)
                r_lap = (float(st.w_lap) * (lap_pred - fr["lap_target"])).reshape(-1)
                J_lap = (float(st.w_lap) * jnp.einsum("nk,kij->nij", L_h, J_kp)).reshape(-1, nv)
                res_list.append(r_lap)
                jac_list.append(J_lap)

            # Optional active pad contact-preservation residuals (Stage 3 refit / bimanual).
            if not warmup and has_pad_targets and n_pads > 0:
                Tp = P[pad_lidx]
                Rp_pad, pp_pad = Tp[:, :3, :3], Tp[:, :3, 3]
                tgt_loc = jnp.einsum("fji,fj->fi", Rp_pad, fr["pad_tgt"] - pp_pad)
                d2_pad = jnp.sum((pad_pts - tgt_loc[:, None, :]) ** 2, axis=-1)
                d2_pad = jnp.where(pad_valid, d2_pad, jnp.inf)
                best_s = jnp.argmin(d2_pad, axis=-1)
                s_loc = pad_pts[jnp.arange(n_pads), best_s]
                s_w = jnp.einsum("fij,fj->fi", Rp_pad, s_loc) + pp_pad
                w_p = float(st.w_pad_contact) * fr["pad_act"][:, None]
                r_pad = (w_p * (s_w - fr["pad_tgt"])).reshape(-1)
                J_pad = (w_p[:, :, None] * jpt(pad_lidx, s_w)).reshape(-1, nv)
                res_list.append(r_pad)
                jac_list.append(J_pad)

            # Wrist pose prior toward target palm frame (disabled when fixed_palm).
            if not fixed_palm:
                R_cur = quat_to_rotmat(x[3:7])
                R_tgt = fr["R_palm"]
                e_rot, J_rot = so3_log_and_body_jac(R_cur, R_tgt)
                r_wt = float(st.w_wrist_pos) * (x[:3] - fr["o_palm"])
                J_wt = (
                    jnp.zeros((3, nv), dtype=jnp.float64)
                    .at[:, :3]
                    .set(float(st.w_wrist_pos) * jnp.eye(3))
                )
                r_wr = float(st.w_wrist_rot) * e_rot
                J_wr = (
                    jnp.zeros((3, nv), dtype=jnp.float64)
                    .at[:, 3:6]
                    .set(float(st.w_wrist_rot) * J_rot)
                )
                res_list.extend([r_wt, r_wr])
                jac_list.extend([J_wt, J_wr])

            # Temporal smoothness toward previous frame.
            sm = has_prev * fps_scale
            w_st = sm * float(st.w_smooth_theta)
            r_sm_th = w_st * (x[7:] - x_prev[7:])
            J_sm_th = jnp.zeros((n_act, nv), dtype=jnp.float64).at[:, 6:].set(w_st * jnp.eye(n_act))
            res_list.append(r_sm_th)
            jac_list.append(J_sm_th)
            if not fixed_palm:
                w_swt = sm * float(st.w_smooth_wrist_t)
                r_sm_t = w_swt * (x[:3] - x_prev[:3])
                J_sm_t = jnp.zeros((3, nv), dtype=jnp.float64).at[:, :3].set(w_swt * jnp.eye(3))
                R_cur = quat_to_rotmat(x[3:7])
                R_prev = quat_to_rotmat(x_prev[3:7])
                e_dp, J_dp = so3_log_and_body_jac(R_cur, R_prev)
                w_swr = sm * float(st.w_smooth_wrist_r)
                r_sm_r = w_swr * e_dp
                J_sm_r = jnp.zeros((3, nv), dtype=jnp.float64).at[:, 3:6].set(w_swr * J_dp)
                res_list.extend([r_sm_t, r_sm_r])
                jac_list.extend([J_sm_t, J_sm_r])

            r_all = jnp.concatenate(res_list, axis=0)
            J_all = jnp.concatenate(jac_list, axis=0)
            Q_mat = J_all.T @ J_all + float(st.reg) * eye_nv
            q_vec = J_all.T @ r_all

            G_rows: list[Any] = []
            h_rows: list[Any] = []

            # 1. Hand-object convex-part non-penetration rows.
            if has_object and n_pen > 0:
                if cached_sel is not None:
                    sel = cached_sel
                    sel_l = surf_lidx[sel]
                    Ts_sel = P[sel_l]
                    sel_X = (
                        jnp.einsum("kij,kj->ki", Ts_sel[:, :3, :3], surf_pts[sel])
                        + Ts_sel[:, :3, 3]
                    )
                    vals_sel = (
                        jnp.einsum("ki,phi->kph", sel_X, fr["obj_n"]) + fr["obj_b"][None, :, :]
                    )  # (n_pen, P, H)
                    h_best_s = jnp.argmax(vals_sel, axis=-1)  # (n_pen, P)
                    sd_part_s = jnp.take_along_axis(
                        vals_sel, h_best_s[..., None], axis=-1
                    )[..., 0]
                    sd_part_s = jnp.where(fr["obj_valid"][None, :], sd_part_s, 1e3)
                    sel_p = jnp.argmin(sd_part_s, axis=-1)  # (n_pen,)
                    sel_sd = jnp.take_along_axis(sd_part_s, sel_p[:, None], axis=-1)[:, 0]
                    sel_h = h_best_s[jnp.arange(n_pen), sel_p]
                    sel_n = fr["obj_n"][sel_p, sel_h]
                else:
                    Ts = P[surf_lidx]
                    Xs = jnp.einsum("nij,nj->ni", Ts[:, :3, :3], surf_pts) + Ts[:, :3, 3]  # (Ns, 3)
                    # Signed distance to each convex part: max_h (n_{p,h} . X + b_{p,h}).
                    # Outside part p => sd_p > 0; inside => sd_p <= 0.
                    vals = (
                        jnp.einsum("ni,phi->nph", Xs, fr["obj_n"]) + fr["obj_b"][None, :, :]
                    )  # (Ns, P, H)
                    h_best = jnp.argmax(vals, axis=-1)  # (Ns, P)
                    sd_part = jnp.take_along_axis(vals, h_best[..., None], axis=-1)[..., 0]
                    sd_part = jnp.where(fr["obj_valid"][None, :], sd_part, 1e3)
                    p_best = jnp.argmin(sd_part, axis=-1)  # (Ns,)
                    sd_min = jnp.take_along_axis(sd_part, p_best[:, None], axis=-1)[:, 0]  # (Ns,)
                    # Select top-k deepest (smallest sd_min) samples via float32 top_k.
                    _, sel = jax.lax.top_k((-sd_min).astype(jnp.float32), n_pen)
                    sel_l = surf_lidx[sel]
                    sel_X = Xs[sel]
                    sel_p = p_best[sel]
                    sel_h = h_best[sel, sel_p]
                    sel_n = fr["obj_n"][sel_p, sel_h]  # (n_pen, 3) outward normal
                    sel_sd = sd_min[sel]
                J_sel = jpt(sel_l, sel_X)  # (n_pen, 3, nv)
                # Require sd + n^T J v >= pen_margin => (-n^T J) v <= sd - pen_margin.
                G_obj = -jnp.einsum("ki,kij->kj", sel_n, J_sel)
                h_obj = sel_sd - float(st.pen_margin_m)
                # Inactive far samples (> 5 cm) get huge slack so they never distort QP scaling.
                far = sel_sd > 0.05
                G_obj = jnp.where(far[:, None], 0.0, G_obj)
                h_obj = jnp.where(far, 1.0, h_obj)
                G_rows.append(G_obj)
                h_rows.append(h_obj)

            # 2. Cross-finger capsule clearance rows (Stage 2).
            if has_self and n_fp > 0:
                Tc = P[cap_lidx]
                cp0 = jnp.einsum("cij,cj->ci", Tc[:, :3, :3], cap_p0) + Tc[:, :3, 3]
                cp1 = jnp.einsum("cij,cj->ci", Tc[:, :3, :3], cap_p1) + Tc[:, :3, 3]
                sa, tb = seg_params(cp0[ci], cp1[ci], cp0[cj], cp1[cj])
                pa = cp0[ci] + sa[:, None] * (cp1[ci] - cp0[ci])
                pb = cp0[cj] + tb[:, None] * (cp1[cj] - cp0[cj])
                diff = pa - pb
                d2 = jnp.sum(diff * diff, axis=-1)
                dist = jnp.sqrt(jnp.where(d2 > 1e-18, d2, 1.0))
                dist = jnp.where(d2 > 1e-18, dist, 0.0)
                gap = dist - cap_r[ci] - cap_r[cj]
                best_k = jnp.argmin(gap.reshape(n_fp, per_fp), axis=-1) + per_fp * jnp.arange(n_fp)
                nrm_s = jnp.where(
                    dist[best_k, None] > 1e-9,
                    diff[best_k] / jnp.maximum(dist[best_k, None], 1e-9),
                    0.0,
                )
                J_rel = jpt(cap_lidx[ci[best_k]], pa[best_k]) - jpt(
                    cap_lidx[cj[best_k]], pb[best_k]
                )
                G_self = -jnp.einsum("ki,kij->kj", nrm_s, J_rel)
                h_self = gap[best_k] - float(st.self_margin_m)
                active_self = (gap[best_k] < 0.03) & (not warmup)
                G_self = jnp.where(active_self[:, None], G_self, 0.0)
                h_self = jnp.where(active_self, h_self, 1.0)
                G_rows.append(G_self)
                h_rows.append(h_self)

            # 3. Optional bimanual other-hand capsule clearance rows.
            if n_other_caps > 0:
                Tc = P[cap_lidx]
                cp0 = jnp.einsum("cij,cj->ci", Tc[:, :3, :3], cap_p0) + Tc[:, :3, 3]
                cp1 = jnp.einsum("cij,cj->ci", Tc[:, :3, :3], cap_p1) + Tc[:, :3, 3]
                op0, op1, orad = fr["oh_p0"], fr["oh_p1"], fr["oh_r"]
                sa, tb = seg_params(cp0[:, None], cp1[:, None], op0[None, :], op1[None, :])
                pa = cp0[:, None] + sa[..., None] * (cp1 - cp0)[:, None]
                pb = op0[None, :] + tb[..., None] * (op1 - op0)[None, :]
                diff = pa - pb
                d2 = jnp.sum(diff * diff, axis=-1)
                dist = jnp.sqrt(jnp.where(d2 > 1e-18, d2, 1.0))
                dist = jnp.where(d2 > 1e-18, dist, 0.0)
                gap_mat = dist - cap_r[:, None] - orad[None, :]  # (C, Co)
                j_min = jnp.argmin(gap_mat, axis=-1)
                idx_c = jnp.arange(len(hm.capsule_link_index))
                g_oh = gap_mat[idx_c, j_min]
                d_oh = dist[idx_c, j_min]
                fallback_oh = jnp.broadcast_to(
                    jnp.array([1.0, 0.0, 0.0], dtype=jnp.float64), (len(hm.capsule_link_index), 3)
                )
                n_oh = jnp.where(
                    d_oh[:, None] > 1e-9,
                    diff[idx_c, j_min] / jnp.maximum(d_oh[:, None], 1e-9),
                    fallback_oh,
                )
                J_oh = jpt(cap_lidx, pa[idx_c, j_min])
                G_oh = -jnp.einsum("ki,kij->kj", n_oh, J_oh)
                h_oh = g_oh
                act_oh = g_oh < 0.02
                G_oh = jnp.where(act_oh[:, None], G_oh, 0.0)
                h_oh = jnp.where(act_oh, h_oh, 1.0)
                G_rows.append(G_oh)
                h_rows.append(h_oh)

            # 4. Optional wrist pitch/yaw box rows.
            if has_wrist_rows and not fixed_palm:
                R_cur = quat_to_rotmat(x[3:7])
                # u = R_cur^T @ f_world => d u / d v_b = skew(u)
                u = R_cur.T @ fr["wrist_forearm"]
                val_w = fr["wrist_n"] @ u - fr["wrist_b"]  # require <= 0
                J_u = jnp.zeros((3, nv), dtype=jnp.float64).at[:, 3:6].set(skew(u))
                G_w = fr["wrist_n"] @ J_u
                h_w = -val_w
                act_w = fr["wrist_on"] > 0.5
                G_w = jnp.where(act_w[:, None], G_w, 0.0)
                h_w = jnp.where(act_w, h_w, 1.0)
                G_rows.append(G_w)
                h_rows.append(h_w)

            # Variable box: step cap intersected with joint limits and wrist offset bounds.
            lb_j = jnp.maximum(-step_cap[6:], q_lo - x[7:])
            ub_j = jnp.minimum(step_cap[6:], q_hi - x[7:])
            if fixed_palm:
                lb = jnp.concatenate([jnp.zeros(6, dtype=jnp.float64), lb_j])
                ub = jnp.concatenate([jnp.zeros(6, dtype=jnp.float64), ub_j])
            else:
                t_off = x[:3] - fr["o_palm"]
                lb_t = jnp.maximum(-step_cap[:3], -float(st.wrist_pos_bound_m) - t_off)
                ub_t = jnp.minimum(step_cap[:3], float(st.wrist_pos_bound_m) - t_off)
                lb_r = -step_cap[3:6]
                ub_r = step_cap[3:6]
                lb = jnp.concatenate([lb_t, lb_r, lb_j])
                ub = jnp.concatenate([ub_t, ub_r, ub_j])
            ub = jnp.maximum(ub, lb)

            G_rows.append(G_box)
            h_rows.append(jnp.concatenate([ub, -lb], axis=0))
            G_all = jnp.concatenate(G_rows, axis=0)
            h_all = jnp.concatenate(h_rows, axis=0)

            sol = eqp.solve(
                Q_mat,
                q_vec,
                G_all,
                h_all,
                pen_vec,
                method="das",
                eps_abs=float(st.qp_tol),
                ruiz=False,
            )
            v = jnp.where(jnp.all(jnp.isfinite(sol.x)), sol.x, jnp.zeros(nv, dtype=jnp.float64))
            v = jnp.clip(v, lb, ub)
            x_next = coupled.integrate(x, v, 1.0)
            x_next = x_next.at[7:].set(jnp.clip(x_next[7:], q_lo, q_hi))
            ok_next = jnp.all(jnp.isfinite(x_next))
            return jnp.where(ok_next, x_next, x), (~ok_next).astype(jnp.int32)

        def solve_seq(frames, x0, fps_scale):
            def body(carry, inp):
                x_prev, has_prev = carry
                fr, is_first = inp
                # Initial guess: lock palm to frame's palm target on frame 0 (or if fixed_palm).
                q_palm = rotmat_to_quat(fr["R_palm"])
                x_palm_init = jnp.concatenate([fr["o_palm"], q_palm, x_prev[7:]])
                x_start = jnp.where(
                    fixed_palm | (is_first > 0.5),
                    x_palm_init,
                    x_prev,
                )

                # Stage 1 warmup (frame 0 only when not fixed_palm).
                def run_warm(x_cur):
                    def w_step(c, _):
                        xc, fb = c
                        xn, f1 = gn_step(xc, x_prev, has_prev, fr, warmup=True, fps_scale=fps_scale)
                        return (xn, fb + f1), None

                    (xw, fbw), _ = jax.lax.scan(
                        w_step, (x_cur, jnp.int32(0)), None, length=int(st.warmup_iters_first)
                    )
                    return xw, fbw

                x_after_warm, fb_w = jax.lax.cond(
                    (is_first > 0.5) & (int(st.warmup_iters_first) > 0),
                    run_warm,
                    lambda xc: (xc, jnp.int32(0)),
                    x_start,
                )

                def run_main(x_cur, n_it):
                    sel_cached = (
                        _select_pen_candidates(x_cur, fr)
                        if (has_object and n_pen > 0 and bool(st.reuse_collision_candidates))
                        else None
                    )

                    def m_step(c, _):
                        xc, fb = c
                        xn, f1 = gn_step(
                            xc,
                            x_prev,
                            has_prev,
                            fr,
                            warmup=False,
                            fps_scale=fps_scale,
                            cached_sel=sel_cached,
                        )
                        return (xn, fb + f1), None

                    (xm, fbm), _ = jax.lax.scan(m_step, (x_cur, jnp.int32(0)), None, length=n_it)
                    return xm, fbm

                x_out, fb_m = jax.lax.cond(
                    is_first > 0.5,
                    lambda xc: run_main(xc, int(st.iters_first)),
                    lambda xc: run_main(xc, int(st.iters)),
                    x_after_warm,
                )
                return (x_out, jnp.ones((), dtype=jnp.float64)), (x_out, fb_w + fb_m)

            is_first_arr = jnp.zeros(frames["o_palm"].shape[0], dtype=jnp.float64).at[0].set(1.0)
            _, (xs, fbs) = jax.lax.scan(
                body, (x0, jnp.zeros((), dtype=jnp.float64)), (frames, is_first_arr)
            )
            return xs, fbs

        jitted = jax.jit(solve_seq)
        self._compiled[key] = jitted
        return jitted

    def _prepare_frame_inputs(
        self,
        keypoints: NDArray[np.float64],
        *,
        object_mesh: Any = None,
        object_poses: NDArray[np.float64] | None = None,
        object_parts: ObjectConvexParts | None = None,
        fixed_palm_poses: NDArray[np.float64] | None = None,
        other_hand_capsules: dict[str, NDArray[np.float64]] | None = None,
        wrist_rows: dict[str, NDArray[np.float64]] | None = None,
        pad_active: NDArray[np.bool_] | None = None,
        pad_target_pts: NDArray[np.float64] | None = None,
    ) -> tuple[dict[str, NDArray[np.float64]], int, int]:
        st = self.settings
        kp = np.asarray(keypoints, dtype=np.float64)
        T = kp.shape[0]
        if T == 0:
            raise ValueError("keypoints has zero frames")

        if fixed_palm_poses is not None:
            fp = np.asarray(fixed_palm_poses, dtype=np.float64)
            R_palm = fp[:, :3, :3]
            o_palm = fp[:, :3, 3]
        else:
            R_h = palm_frame(kp)  # (T, 3, 3)
            R_palm = np.einsum("tij,jk->tik", R_h, self.align)
            o_palm = kp[:, 0, :].copy()

        # Unit source bone directions along the 20 chain edges.
        ev = kp[:, _CHAIN_EDGES_NP[:, 1]] - kp[:, _CHAIN_EDGES_NP[:, 0]]
        en = np.linalg.norm(ev, axis=-1, keepdims=True)
        bone_dir = np.where(en > 1e-8, ev / np.maximum(en, 1e-8), 0.0)

        has_obj = object_parts is not None
        if has_obj and object_poses is not None:
            # Sample curvature/proximity-weighted object surface points in object local frame.
            poses_arr = np.asarray(object_poses, dtype=np.float64)
            tips_w = kp[:, HAND_FINGERTIP_INDICES, :]  # (T, 5, 3)
            R_o = poses_arr[:, :3, :3]
            t_o = poses_arr[:, :3, 3]
            tips_loc = np.einsum("tji,tfj->tfi", R_o, tips_w - t_o[:, None, :]).reshape(-1, 3)
            mesh_src = object_mesh if object_mesh is not None else np.array([0.1, 0.1, 0.1])
            obj_pts_loc = sample_object_points(
                mesh_src,
                tips_loc,
                count=int(st.object_samples),
                sigma=float(st.sample_sigma),
                alpha=float(st.sample_alpha),
            )
            obj_pts_w = np.einsum("tij,nj->tni", R_o, obj_pts_loc) + t_o[:, None, :]  # (T, M, 3)
            all_pts = np.concatenate([kp, obj_pts_w], axis=1)  # (T, 21 + M, 3)
        else:
            obj_pts_w = None
            all_pts = kp

        L_full, delaunay_runs = strided_topology(
            all_pts,
            decay_k=float(st.decay_k),
            stride=int(st.topology_stride),
            disp_tol=float(st.topology_disp_tol),
        )
        L_hand = L_full[:, :, :N_HAND_KEYPOINTS]  # (T, N, 21)
        # Target for L_hand @ kp_robot: L_full @ all_pts - L_obj @ obj_pts = L_hand @ kp_src!
        lap_target = np.einsum("tnk,tkd->tnd", L_hand, kp)

        frames: dict[str, NDArray[np.float64]] = {
            "R_palm": R_palm,
            "o_palm": o_palm,
            "bone_dir": bone_dir,
            "L_hand": L_hand,
            "lap_target": lap_target,
        }
        if object_parts is not None:
            n_w, b_w = object_parts.world_planes()
            frames["obj_n"] = n_w
            frames["obj_b"] = b_w
            frames["obj_valid"] = np.broadcast_to(
                object_parts.valid_parts[None, :], (T, object_parts.num_parts)
            ).copy()
        if other_hand_capsules is not None:
            frames["oh_p0"] = np.asarray(other_hand_capsules["p0"], dtype=np.float64)
            frames["oh_p1"] = np.asarray(other_hand_capsules["p1"], dtype=np.float64)
            oh_r_arr = np.asarray(other_hand_capsules["r"], dtype=np.float64)
            if oh_r_arr.ndim == 1:
                oh_r_arr = np.broadcast_to(oh_r_arr[None, :], (T, oh_r_arr.shape[0])).copy()
            frames["oh_r"] = oh_r_arr
        if wrist_rows is not None:
            frames["wrist_n"] = np.asarray(wrist_rows["n"], dtype=np.float64)
            frames["wrist_b"] = np.asarray(wrist_rows["b"], dtype=np.float64)
            frames["wrist_forearm"] = np.asarray(wrist_rows["forearm"], dtype=np.float64)
            frames["wrist_on"] = np.asarray(wrist_rows["on"], dtype=np.float64)
        if pad_active is not None and pad_target_pts is not None:
            n_pads = len(self.hand.pad_links)
            p_act = np.asarray(pad_active, dtype=bool)
            p_tgt = np.asarray(pad_target_pts, dtype=np.float64)
            if p_act.shape != (T, n_pads) or p_tgt.shape != (T, n_pads, 3):
                raise ValueError(
                    f"pad_active {p_act.shape} and pad_target_pts {p_tgt.shape} must match "
                    f"({T}, {n_pads}) and ({T}, {n_pads}, 3)"
                )
            frames["pad_act"] = p_act.astype(np.float64)
            frames["pad_tgt"] = np.where(p_act[..., None], p_tgt, 0.0)
        return frames, int(all_pts.shape[1]), delaunay_runs

    def _compute_diagnostics(
        self,
        q_out: NDArray[np.float64],
        kp_src: NDArray[np.float64],
        object_parts: ObjectConvexParts | None,
        delaunay_runs: int,
        nonfinite_fb: int,
    ) -> dict[str, Any]:
        import jax
        import jax.numpy as jnp

        hm = self.hand
        T = len(q_out)
        rot_q = Rotation.from_rotvec(q_out[:, 3:6]).as_quat()  # xyzw
        x_arr = np.concatenate([q_out[:, :3], rot_q[:, [3, 0, 1, 2]], q_out[:, 6:]], axis=1)
        poses_fn = jax.jit(jax.vmap(hm.coupled.link_poses))
        P = np.asarray(poses_fn(jnp.asarray(x_arr)), dtype=np.float64)

        Tk = P[:, hm.kp_link_index]
        kp_r = np.einsum("tkij,kj->tki", Tk[..., :3, :3], hm.kp_offsets_local) + Tk[..., :3, 3]
        mean_kp_err_mm = float(np.mean(np.linalg.norm(kp_r - kp_src, axis=-1)) * 1000.0)

        max_obj_pen_mm = 0.0
        if object_parts is not None and T > 0:
            surf = hm.geometry.surface_points
            sl = hm.geometry.surface_link_idx
            n_w, b_w = object_parts.world_planes()
            valid_p = object_parts.valid_parts
            elems_per_frame = max(1, len(surf) * object_parts.num_parts * object_parts.max_planes)
            chunk = max(1, min(64, int(16_000_000 // elems_per_frame)))
            min_sd = float("inf")
            for t0 in range(0, T, chunk):
                t1 = min(t0 + chunk, T)
                Ts = P[t0:t1, sl]
                Xs = np.einsum("tnij,nj->tni", Ts[..., :3, :3], surf) + Ts[..., :3, 3]
                vals = np.einsum("tni,tphi->tnph", Xs, n_w[t0:t1]) + b_w[t0:t1, None, :, :]
                sd_part = vals.max(axis=-1)  # (C, Ns, P)
                sd_part = np.where(valid_p[None, None, :], sd_part, 1e3)
                sd_min = sd_part.min(axis=-1)
                min_sd = min(min_sd, float(sd_min.min()))
            max_obj_pen_mm = float(max(0.0, -min_sd) * 1000.0)

        min_self_gap_mm = float("inf")
        if len(hm.self_pairs) > 0:
            Tc = P[:, hm.capsule_link_index]
            cp0 = (
                np.einsum("tcij,cj->tci", Tc[..., :3, :3], hm.geometry.capsule_p0) + Tc[..., :3, 3]
            )
            cp1 = (
                np.einsum("tcij,cj->tci", Tc[..., :3, :3], hm.geometry.capsule_p1) + Tc[..., :3, 3]
            )
            ci, cj = hm.self_pairs[:, 0], hm.self_pairs[:, 1]
            d1 = cp1[:, ci] - cp0[:, ci]
            d2 = cp1[:, cj] - cp0[:, cj]
            r = cp0[:, ci] - cp0[:, cj]
            a = np.sum(d1 * d1, axis=-1)
            e = np.sum(d2 * d2, axis=-1)
            b = np.sum(d1 * d2, axis=-1)
            c = np.sum(d1 * r, axis=-1)
            f = np.sum(d2 * r, axis=-1)
            den = np.maximum(a * e - b * b, 1e-18)
            s = np.clip((b * f - c * e) / den, 0.0, 1.0)
            t = np.clip((b * s + f) / np.maximum(e, 1e-18), 0.0, 1.0)
            s = np.clip((b * t - c) / np.maximum(a, 1e-18), 0.0, 1.0)
            dist = np.linalg.norm(
                cp0[:, ci] + s[..., None] * d1 - cp0[:, cj] - t[..., None] * d2, axis=-1
            )
            gaps = dist - hm.geometry.capsule_radius[ci] - hm.geometry.capsule_radius[cj]
            min_self_gap_mm = float(gaps.min() * 1000.0)

        return {
            "frames": T,
            "delaunay_runs": delaunay_runs,
            "nonfinite_fallback_frames": nonfinite_fb,
            "mean_kp_err_mm": mean_kp_err_mm,
            "max_obj_pen_mm": max_obj_pen_mm,
            "min_self_gap_mm": min_self_gap_mm,
        }

    def retarget(
        self,
        keypoints: NDArray[np.float64],
        *,
        fps: float = 30.0,
        object_mesh: Any = None,
        object_poses: NDArray[np.float64] | None = None,
        object_parts: ObjectConvexParts | None = None,
        fixed_palm_poses: NDArray[np.float64] | None = None,
        other_hand_capsules: dict[str, NDArray[np.float64]] | None = None,
        wrist_rows: dict[str, NDArray[np.float64]] | None = None,
        init_fingers: NDArray[np.float64] | None = None,
        pad_active: NDArray[np.bool_] | None = None,
        pad_target_pts: NDArray[np.float64] | None = None,
    ) -> InteractionMeshResult:
        """Retarget ``(T, 21, 3)`` human hand keypoints onto ``self.hand``."""
        import jax.numpy as jnp

        t_prep = time.perf_counter()
        kp = np.asarray(keypoints, dtype=np.float64)
        if kp.ndim != 3 or kp.shape[1:] != (N_HAND_KEYPOINTS, 3):
            raise ValueError(f"keypoints must be (T, 21, 3), got {kp.shape}")
        T = kp.shape[0]
        if T == 0:
            raise ValueError("keypoints has zero frames")

        has_pad_tgt = pad_active is not None and pad_target_pts is not None
        frames_np, n_nodes, delaunay_runs = self._prepare_frame_inputs(
            kp,
            object_mesh=object_mesh,
            object_poses=object_poses,
            object_parts=object_parts,
            fixed_palm_poses=fixed_palm_poses,
            other_hand_capsules=other_hand_capsules,
            wrist_rows=wrist_rows,
            pad_active=pad_active if has_pad_tgt else None,
            pad_target_pts=pad_target_pts if has_pad_tgt else None,
        )
        fixed = fixed_palm_poses is not None
        n_parts = object_parts.num_parts if object_parts is not None else 0
        n_planes = object_parts.max_planes if object_parts is not None else 0
        n_other = int(other_hand_capsules["p0"].shape[1]) if other_hand_capsules is not None else 0

        was_compiled = (
            n_nodes,
            n_parts,
            n_planes,
            object_parts is not None,
            fixed,
            n_other,
            wrist_rows is not None,
            has_pad_tgt,
        ) in self._compiled
        engine = self._compile_engine(
            n_nodes=n_nodes,
            n_parts=n_parts,
            n_planes=n_planes,
            has_object=object_parts is not None,
            fixed_palm=fixed,
            n_other_caps=n_other,
            has_wrist_rows=wrist_rows is not None,
            has_pad_targets=has_pad_tgt,
        )

        # Build initial state x0.
        theta0 = (
            np.clip(
                np.asarray(init_fingers, dtype=np.float64).reshape(-1),
                self.hand.spec.joint_lower,
                self.hand.spec.joint_upper,
            )
            if init_fingers is not None
            else np.clip(
                np.zeros(self.hand.n_actuated, dtype=np.float64),
                self.hand.spec.joint_lower,
                self.hand.spec.joint_upper,
            )
        )
        r0_xyzw = Rotation.from_matrix(frames_np["R_palm"][0]).as_quat()
        x0 = jnp.asarray(
            np.concatenate([frames_np["o_palm"][0], r0_xyzw[[3, 0, 1, 2]], theta0]),
            dtype=jnp.float64,
        )
        frames_j = {k: jnp.asarray(v, dtype=jnp.float64) for k, v in frames_np.items()}
        fps_scale = float(self.settings.reference_fps / max(float(fps), 1.0))

        t_solve = time.perf_counter()
        xs_j, fbs_j = engine(frames_j, x0, jnp.asarray(fps_scale, dtype=jnp.float64))
        xs_j.block_until_ready()
        solve_wall = time.perf_counter() - t_solve

        xs = np.asarray(xs_j, dtype=np.float64)
        nonfinite_fb = int(np.sum(np.asarray(fbs_j)))

        # Convert wxyz -> unwrapped rotvec.
        quats_xyzw = xs[:, [4, 5, 6, 3]]
        rv_raw = unwrap_rotvec(Rotation.from_quat(quats_xyzw).as_rotvec())
        q_raw = np.concatenate([xs[:, :3], rv_raw, xs[:, 7:]], axis=1)

        # Zero-phase Savitzky-Golay filter (only on joints if fixed_palm).
        q_out = q_raw.copy()
        win = min(int(self.settings.output_sg_window), T if T % 2 == 1 else T - 1)
        order = int(self.settings.output_sg_order)
        if win > order:
            if fixed:
                q_out[:, 6:] = savgol_filter(
                    q_raw[:, 6:], window_length=win, polyorder=order, axis=0, mode="interp"
                )
            else:
                q_out = savgol_filter(
                    q_raw, window_length=win, polyorder=order, axis=0, mode="interp"
                )
        q_out[:, 6:] = np.clip(q_out[:, 6:], self.hand.spec.joint_lower, self.hand.spec.joint_upper)

        palm_poses = np.repeat(np.eye(4, dtype=np.float64)[None, :, :], T, axis=0)
        if fixed and fixed_palm_poses is not None:
            palm_poses[:] = np.asarray(fixed_palm_poses, dtype=np.float64)
            q_out[:, :3] = palm_poses[:, :3, 3]
            q_out[:, 3:6] = unwrap_rotvec(Rotation.from_matrix(palm_poses[:, :3, :3]).as_rotvec())
        else:
            palm_poses[:, :3, :3] = Rotation.from_rotvec(q_out[:, 3:6]).as_matrix()
            palm_poses[:, :3, 3] = q_out[:, :3]

        diag = self._compute_diagnostics(q_out, kp, object_parts, delaunay_runs, nonfinite_fb)
        total_wall = time.perf_counter() - t_prep
        timing = {
            "prep_s": t_solve - t_prep,
            "solve_s": solve_wall,
            "compile_s": solve_wall if not was_compiled else 0.0,
            "total_s": total_wall,
            "fps": float(T / max(solve_wall, 1e-6)),
        }
        return InteractionMeshResult(
            q=q_out,
            q_raw=q_raw,
            palm_poses=palm_poses,
            fingers=q_out[:, 6:].copy(),
            timing=timing,
            diagnostics=diag,
        )

    def refit_fixed_palm(
        self,
        keypoints: NDArray[np.float64],
        fixed_palm_poses: NDArray[np.float64],
        *,
        fps: float = 30.0,
        object_mesh: Any = None,
        object_poses: NDArray[np.float64] | None = None,
        object_parts: ObjectConvexParts | None = None,
        other_hand_capsules: dict[str, NDArray[np.float64]] | None = None,
        init_fingers: NDArray[np.float64] | None = None,
        pad_active: NDArray[np.bool_] | None = None,
        pad_target_pts: NDArray[np.float64] | None = None,
    ) -> NDArray[np.float64]:
        """Re-solve actuated finger angles ``(T, n_act)`` with palm locked at target poses."""
        res = self.retarget(
            keypoints,
            fps=fps,
            object_mesh=object_mesh,
            object_poses=object_poses,
            object_parts=object_parts,
            fixed_palm_poses=fixed_palm_poses,
            other_hand_capsules=other_hand_capsules,
            init_fingers=init_fingers,
            pad_active=pad_active,
            pad_target_pts=pad_target_pts,
        )
        return res.fingers


__all__ = [
    "InteractionMeshResult",
    "InteractionMeshRetargeter",
    "InteractionMeshSettings",
    "ObjectConvexParts",
    "palm_alignment",
    "palm_frame",
    "sample_object_points",
    "strided_topology",
    "unwrap_rotvec",
]
