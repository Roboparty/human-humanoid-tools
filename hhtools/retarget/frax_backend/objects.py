"""Rigid-object signed distance fields and the object non-penetration constraint for FRAX.

An interaction object (a carried box, a chair) is represented by a signed distance field
(:class:`ObjectSDF`) sampled on a regular grid in the object's own scaled frame.  The grid is
built once per clip (:func:`build_object_sdf`); the solver then reads it every step together
with the object's pose of that frame (:func:`object_distance_rows`) and
:class:`ObjectConstraint` keeps the robot's collision spheres out of it, the same way
:class:`~hhtools.retarget.frax_backend.terrain.TerrainConstraint` keeps them out of the terrain.
"""

from __future__ import annotations

import logging
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from hhtools.retarget.frax_backend._jax_env import import_frax

frax = import_frax()

import jax  # noqa: E402  (configured by import_frax)
import jax.numpy as jnp  # noqa: E402
from frax.ik import DEFAULT_PENALTY  # noqa: E402
from frax.ik.constraints import _SphereConstraint  # noqa: E402
from frax.utils.spatial_utils import offset_transforms_and_jacobians  # noqa: E402

__all__ = [
    "ConvexPartObjectConstraint",
    "ObjectConstraint",
    "ObjectSDF",
    "build_object_convex_parts",
    "build_object_sdf",
    "convex_parts_distance_rows",
    "object_grid_pad",
    "object_distance_rows",
]

_LOG = logging.getLogger(__name__)

#: Nodes this close (m) to the surface get the exact mesh distance instead of the voxel one.
_EXACT_BAND = 0.03
_MAX_CACHED_SDFS = 8
#: Below this squared norm a vector is treated as zero.
_TINY = 1e-12
#: Below this squared norm the trilinear gradient (1/m) is flat: the cell has no usable exit
#: direction (a medial plane of a thin object) and one-sided differences decide.
_FLAT_GRAD2 = 1e-6
#: Smallest grid padding (m) around an object's bounds.
_MIN_PAD = 0.08
#: Extra clearance (m) of the grid beyond the largest sphere reach.
_PAD_SLACK = 0.03


def object_grid_pad(max_radius: float, margin: float) -> float:
    """Grid padding (m): the trilinear field is used for every centre that can touch the object.

    A sphere of radius ``max_radius`` keeping ``margin`` from the object is in contact only
    while its centre is closer than ``max_radius + margin`` to the surface (plus the slack of the
    barrier).  With this padding such a centre is inside the grid.  Outside it the field is the
    distance to the object's bounding box, a conservative lower bound; the row it gives is
    retained (it bounds the approach velocity), it is not inactive.
    """
    return max(_MIN_PAD, float(max_radius) + float(margin) + _PAD_SLACK)


@dataclass(frozen=True)
class ObjectSDF:
    """Signed distance field of one object in its (scaled) local frame.

    ``values[i, j, k]`` is the distance (m) from ``origin + (i, j, k) * dx`` to the object's
    surface, positive outside, negative inside.  Outside the grid, :func:`object_distance_rows`
    returns the distance to the object's local bounding box ``[lo, hi]`` (a lower bound of the
    distance to the object) with that distance's unit gradient: a supporting plane of a convex
    set, so a row built from it is conservative.  The pipeline pads the grid
    (:func:`object_grid_pad`) so the accurate field covers every centre in contact.
    """

    values: NDArray[np.float32]  # (nx, ny, nz)
    origin: NDArray[np.float64]  # (3,) object-local position of node (0, 0, 0)
    dx: float
    lo: NDArray[np.float64] | None = None  # (3,) lower corner of the object's local bounding box
    hi: NDArray[np.float64] | None = None  # (3,) upper corner (both default to the grid's)
    valid_shape: tuple[int, int, int] | None = None  # unpadded shape when shape-bucketed
    cavity_applied: bool = False  # True when open-container cavity_fill modified occupancy
    cavity_ratio: float = 0.0  # open cavity volume / raw solid volume
    pocket_carved_voxels: int = 0  # cavity voxels carved by hand_free_solid

    def __post_init__(self) -> None:
        vshape = (
            tuple(int(s) for s in self.values.shape)
            if self.valid_shape is None
            else tuple(int(s) for s in self.valid_shape)
        )
        if self.valid_shape is None:
            object.__setattr__(self, "valid_shape", vshape)
        extent = self.origin + (np.asarray(vshape) - 1) * self.dx
        if self.lo is None:
            object.__setattr__(self, "lo", np.asarray(self.origin, dtype=np.float64))
        if self.hi is None:
            object.__setattr__(self, "hi", np.asarray(extent, dtype=np.float64))

    def as_ref(self) -> dict[str, NDArray]:
        """Solver pytree: ``values``, ``origin``, ``dx``, ``lo``, ``hi``, and ``top``."""
        return {
            "values": np.asarray(self.values, dtype=np.float32),
            "origin": np.asarray(self.origin, dtype=np.float64),
            "dx": np.asarray(self.dx, dtype=np.float64),
            "lo": np.asarray(self.lo, dtype=np.float64),
            "hi": np.asarray(self.hi, dtype=np.float64),
            "top": np.asarray([s - 1 for s in self.valid_shape], dtype=np.float64),
        }

    def signed_distance(self, points: NDArray) -> NDArray[np.float64]:
        """Lookup at object-local ``points`` (..., 3): trilinear inside, box distance outside."""
        d, _ = _lookup(self.as_ref(), np.asarray(points, dtype=np.float64).reshape(-1, 3), np)
        return np.asarray(d).reshape(np.shape(points)[:-1])

    def distance_and_normal(
        self, points: NDArray
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Lookup at object-local ``points`` (..., 3): distance and the unit outward gradient."""
        shape = np.shape(points)[:-1]
        d, n = _lookup(self.as_ref(), np.asarray(points, dtype=np.float64).reshape(-1, 3), np)
        return np.asarray(d).reshape(shape), np.asarray(n).reshape(*shape, 3)


def _box_sdf(p: NDArray, half: NDArray) -> NDArray:
    """Exact signed distance (positive outside) of points ``p`` (n, 3) to a centred box."""
    q = np.abs(p) - half
    outside = np.linalg.norm(np.maximum(q, 0.0), axis=-1)
    inside = np.minimum(q.max(axis=-1), 0.0)
    return outside + inside


def _bucketed_shape(shape: NDArray, shape_bucket: int) -> NDArray[np.int_]:
    out = np.maximum(np.asarray(shape, dtype=int), 2)
    if shape_bucket <= 1:
        return out
    return out + ((-out) % int(shape_bucket))


def _grid_for(lo: NDArray, hi: NDArray, dx: float, pad: float):
    origin = np.floor((lo - pad) / dx) * dx
    shape = np.maximum(np.ceil((hi + pad - origin) / dx).astype(int) + 1, 2)
    axes = [origin[a] + dx * np.arange(shape[a]) for a in range(3)]
    return origin, shape, axes


_CACHE_LOCK = threading.RLock()
_CACHE: OrderedDict[tuple, ObjectSDF] = OrderedDict()
_INFLIGHT: dict[tuple, threading.Event] = {}


def _load_mesh(path: str):
    """The raw mesh at ``path`` or ``None`` (missing, unreadable or empty)."""
    if not path:
        return None
    try:
        import trimesh

        loaded = trimesh.load(path, force="mesh", process=False)
        verts = np.asarray(getattr(loaded, "vertices", np.zeros((0, 3))), dtype=np.float64)
        faces = np.asarray(getattr(loaded, "faces", np.zeros((0, 3), dtype=np.int64)))
        if verts.size == 0 or faces.size == 0:
            return None
        return verts, faces.astype(np.int64)
    except Exception:
        _LOG.warning("object mesh %s could not be loaded; using its box extents", path)
        return None


def _file_identity(path: str) -> tuple:
    """Stat fields that change when the file at ``path`` is replaced (even keeping its mtime)."""
    if not path:
        return (0,)
    try:
        st = Path(path).stat()
    except OSError:
        return (-1,)
    return (st.st_mtime_ns, st.st_ino, st.st_size, st.st_ctime_ns)


def _hand_points_digest(hand_local_points: NDArray | None) -> str:
    if hand_local_points is None:
        return ""
    pts = np.asarray(hand_local_points, dtype=np.float64).reshape(-1, 3)
    if pts.size == 0:
        return ""
    import hashlib

    h = hashlib.sha256()
    # Canonicalize -0.0 to +0.0 and hash exact float64 bytes (no precision loss).
    canon = np.ascontiguousarray(pts + 0.0, dtype=np.float64)
    h.update(str(canon.shape).encode("ascii"))
    h.update(canon.tobytes())
    return h.hexdigest()[:24]


def build_object_sdf(
    obj,
    smpl_scale: float,
    *,
    dx: float = 0.01,
    pad: float = _MIN_PAD,
    voxel: float = 0.004,
    shape_bucket: int = 16,
    cavity_fill: bool = False,
    cavity_ratio_threshold: float = 1.0,
    hand_local_points: NDArray | None = None,
    hand_clearance: float = 0.02,
    cavity_cache_dir: Path | None = None,
) -> ObjectSDF:
    """Signed distance field of ``obj`` in its scaled local frame.

    With a loadable mesh, vertices are ``(raw - mean of raw) * obj.scale * smpl_scale`` (the
    placement of the viewer, scaled into the solver frame) and the mesh is merged
    (``process=True``).  The magnitude at every node is the distance to the *unfilled* surface
    shell (voxel distance transform at ``voxel`` pitch), replaced within 3 cm of the surface by
    the exact triangle distance.  If the processed mesh is watertight the sign comes from
    ray-parity containment per connected component, weighted by nesting (a component inside an
    odd number of others is a cavity, -1; else a solid, +1) and summed, so cavities, nested
    cavities, overlapping closed parts (a union) and disjoint parts of any winding are right;
    otherwise (the bundled chairs and the like) from the filled voxelisation.  When
    ``cavity_fill=True``, open thin-walled containers (``cavity_ratio >= cavity_ratio_threshold``)
    have their one-sided hollow interior filled (preserving 2-ray handle/ring holes) with optional
    ``hand_free_solid`` grasp pocket carving around ``hand_local_points``.  The grid covers
    the mesh bounds plus ``pad`` (see :func:`object_grid_pad`); outside it the lookup returns the
    distance to the bounding box (see :class:`ObjectSDF`).  Grid dimensions are rounded up to
    multiples of ``shape_bucket`` (``<= 1`` disables bucketing) so compiled solvers are reused
    across similar objects and human scales.
    Without a mesh (empty ``mesh_path`` or a load failure) the field is the analytic box of half
    extents ``extents * smpl_scale / 2``: ``SceneObject.extents`` are metres, ``obj.scale``
    applies to raw mesh vertices only.  Results are cached in-process, keyed on the mesh file's
    identity (mtime, inode, size, ctime).
    """
    scale = float(obj.scale) * float(smpl_scale)
    path = str(obj.mesh_path or "")
    identity = _file_identity(path)
    ext = tuple(float(x) for x in np.ravel(obj.extents))
    bucket = int(shape_bucket)
    use_cavity = bool(cavity_fill)
    hand_digest = _hand_points_digest(hand_local_points) if use_cavity else ""
    key = (
        path,
        identity,
        ext,
        round(scale, 9),
        round(float(smpl_scale), 9),
        dx,
        pad,
        voxel,
        bucket,
        use_cavity,
        round(float(cavity_ratio_threshold), 6) if use_cavity else 0.0,
        round(float(hand_clearance), 6) if (use_cavity and hand_digest) else 0.0,
        hand_digest,
        str(cavity_cache_dir) if (use_cavity and cavity_cache_dir is not None) else "",
    )
    while True:
        with _CACHE_LOCK:
            cached = _CACHE.get(key)
            if cached is not None:
                _CACHE.move_to_end(key)
                return cached
            waiter = _INFLIGHT.get(key)
            if waiter is None:
                waiter = threading.Event()
                _INFLIGHT[key] = waiter
                break
        waiter.wait()

    try:
        mesh_data = _load_mesh(path) if identity != (-1,) else None
        if mesh_data is None:
            sdf = _build_box(np.asarray(ext) * float(smpl_scale) / 2.0, dx, pad, bucket)
        else:
            sdf = _build_mesh(
                mesh_data,
                scale,
                dx,
                pad,
                voxel,
                bucket,
                cavity_fill=use_cavity,
                cavity_ratio_threshold=float(cavity_ratio_threshold),
                hand_local_points=hand_local_points,
                hand_clearance=float(hand_clearance),
                cavity_cache_dir=cavity_cache_dir,
            )
        with _CACHE_LOCK:
            _CACHE[key] = sdf
            while len(_CACHE) > _MAX_CACHED_SDFS:
                _CACHE.popitem(last=False)
        return sdf
    finally:
        with _CACHE_LOCK:
            _INFLIGHT.pop(key, None)
            waiter.set()


def _build_box(half: NDArray, dx: float, pad: float, shape_bucket: int = 16) -> ObjectSDF:
    origin, raw_shape, _ = _grid_for(-half, half, dx, pad)
    shape = _bucketed_shape(raw_shape, shape_bucket)
    axes = [origin[a] + dx * np.arange(shape[a]) for a in range(3)]
    pts = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    values = _box_sdf(pts, half).reshape(tuple(shape)).astype(np.float32)
    return ObjectSDF(
        values=values,
        origin=origin,
        dx=float(dx),
        lo=-half,
        hi=half,
        valid_shape=tuple(int(x) for x in raw_shape),
    )


def _component_weights(parts, intersectors) -> list[int]:
    """``+1`` for every solid component, ``-1`` for a cavity (nested in an odd number of others).

    A component is nested in another only if its bounding box and (a sample of) all of its
    vertices lie inside the other; overlapping parts are not nested in each other.
    """
    weights = []
    for i, part in enumerate(parts):
        verts = part.vertices[:: max(1, len(part.vertices) // 2000)]
        depth = 0
        for j, other in enumerate(parts):
            if j == i or not _in_bounds(part.bounds, other.bounds).all():
                continue
            depth += int(bool(intersectors[j].contains_points(verts).all()))
        weights.append(1 if depth % 2 == 0 else -1)
    return weights


def _in_bounds(points: NDArray, bounds: NDArray) -> NDArray:
    eps = 1e-9
    return ((points >= bounds[0] - eps) & (points <= bounds[1] + eps)).all(axis=-1)


def _solid_mask(mesh, pts: NDArray, chunk: int = 20000) -> NDArray:
    """Whether each of ``pts`` is inside the solid of a watertight ``mesh``.

    Per connected component, weighted by nesting (a cavity counts -1, a solid +1), summed over
    the components that contain the point: nested cavities, overlapping closed parts (a union)
    and disjoint parts of any winding all come out right.

    Uses ``trimesh.ray.ray_triangle.RayMeshIntersector`` directly rather than ``part.contains``
    so x86_64 environments with ``embreex`` installed do not hit ``trimesh.ray.ray_pyembree``'s
    world-space ray-offset bug (``1e-4 * (100 / mesh.scale)``) that skips thin walls on small
    objects and inverts cavity parity.
    """
    from trimesh.ray.ray_triangle import RayMeshIntersector

    parts = mesh.split(only_watertight=False)
    intersectors = [RayMeshIntersector(part) for part in parts]
    weights = _component_weights(parts, intersectors)
    total = np.zeros(len(pts), dtype=np.int64)
    for part, intersector, weight in zip(parts, intersectors, weights, strict=True):
        idx = np.flatnonzero(_in_bounds(pts, part.bounds))
        for start in range(0, len(idx), chunk):
            sel = idx[start : start + chunk]
            total[sel] += weight * np.asarray(intersector.contains_points(pts[sel]), dtype=np.int64)
    return total > 0


def _build_mesh(
    mesh_data,
    scale: float,
    dx: float,
    pad: float,
    voxel: float,
    shape_bucket: int = 16,
    *,
    cavity_fill: bool = False,
    cavity_ratio_threshold: float = 1.0,
    hand_local_points: NDArray | None = None,
    hand_clearance: float = 0.02,
    cavity_cache_dir: Path | None = None,
) -> ObjectSDF:
    import trimesh
    from scipy.ndimage import binary_fill_holes, distance_transform_edt, map_coordinates

    raw, faces = mesh_data
    verts = (raw - raw.mean(axis=0)) * scale
    mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    lo, hi = mesh.bounds
    origin, raw_shape, axes = _grid_for(lo, hi, dx, pad)
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)

    cavity_applied = False
    cavity_ratio = 0.0
    pocket_carved = 0
    if cavity_fill:
        from hhtools.retarget.frax_backend.cavity import cavity_fill_mesh, hand_free_solid

        cf = cavity_fill_mesh(
            np.asarray(mesh.vertices, dtype=np.float64),
            np.asarray(mesh.faces, dtype=np.int64),
            voxel=float(voxel),
            pad=float(pad),
            cavity_ratio_threshold=float(cavity_ratio_threshold),
            cache_dir=cavity_cache_dir,
        )
        if hand_local_points is not None:
            cf = hand_free_solid(cf, hand_local_points, hand_clearance=float(hand_clearance))
        cavity_applied = cf.applied
        cavity_ratio = cf.cavity_ratio
        pocket_carved = cf.pocket_carved_voxels
        if cf.applied:
            v_eff = cf.voxel
            occ = cf.filled_solid
            filled = np.where(
                occ,
                -(distance_transform_edt(occ) * v_eff - 0.5 * v_eff),
                distance_transform_edt(~occ) * v_eff - 0.5 * v_eff,
            )
            coords = ((grid - cf.origin) / v_eff).T
            sdf_at = map_coordinates(filled, coords, order=1, mode="nearest")
            # Refine exterior nodes near the physical mesh (away from the filled cavity cap)
            # with exact triangle distance so outside wall accuracy matches legacy SDFs.
            active_cap = cf.cavity_mask & occ
            if active_cap.any():
                cap_dist_vox = distance_transform_edt(~active_cap) * v_eff
                cap_dist = map_coordinates(cap_dist_vox, coords, order=1, mode="nearest")
                away_from_cap = cap_dist > sdf_at + 1.5 * v_eff
            else:
                away_from_cap = np.ones(len(grid), dtype=bool)
            refine = (sdf_at >= 0.0) & (sdf_at < _EXACT_BAND + 2.0 * v_eff) & away_from_cap
            if refine.any():
                _, dist, _ = trimesh.proximity.closest_point(mesh, grid[refine])
                exact = dist < _EXACT_BAND
                sdf_at[refine] = np.where(exact, dist, sdf_at[refine])
            values = sdf_at.reshape(tuple(raw_shape)).astype(np.float32)
            shape = _bucketed_shape(raw_shape, shape_bucket)
            if tuple(shape) != tuple(raw_shape):
                pad_width = [(0, int(shape[a] - raw_shape[a])) for a in range(3)]
                values = np.pad(values, pad_width, mode="edge")
            return ObjectSDF(
                values=np.ascontiguousarray(values),
                origin=origin,
                dx=float(dx),
                lo=np.asarray(lo, dtype=np.float64),
                hi=np.asarray(hi, dtype=np.float64),
                valid_shape=tuple(int(x) for x in raw_shape),
                cavity_applied=True,
                cavity_ratio=float(cavity_ratio),
                pocket_carved_voxels=int(pocket_carved),
            )

    # Surface voxels on the voxel grid of the voxelisation, padded by ``pad``.
    surface = mesh.voxelized(voxel)
    mat = np.asarray(surface.matrix, dtype=bool)
    margin = int(np.ceil(pad / voxel)) + 1
    shell = np.pad(mat, margin)
    vo = np.asarray(surface.translation, dtype=np.float64) - margin * voxel  # centre of voxel 0
    occ = binary_fill_holes(shell)
    filled = np.where(
        occ,
        -(distance_transform_edt(occ) * voxel - 0.5 * voxel),
        distance_transform_edt(~occ) * voxel - 0.5 * voxel,
    )
    to_surface = distance_transform_edt(~shell) * voxel

    coords = ((grid - vo) / voxel).T
    filled_at = map_coordinates(filled, coords, order=1, mode="nearest")
    surface_dist = map_coordinates(to_surface, coords, order=1, mode="nearest")
    # Magnitude: distance to the (unfilled) surface, so a cavity wall counts like any other.
    magnitude = surface_dist.copy()

    if mesh.is_watertight:
        inside = _solid_mask(mesh, grid)
    else:
        inside = filled_at < 0.0
    near = surface_dist < _EXACT_BAND + 2.0 * voxel
    if near.any():
        _, dist, _ = trimesh.proximity.closest_point(mesh, grid[near])
        # The voxel distance to the surface is within a voxel of the true one.
        exact = dist < _EXACT_BAND
        magnitude[near] = np.where(exact, dist, magnitude[near])
    values = np.where(inside, -magnitude, magnitude).reshape(tuple(raw_shape)).astype(np.float32)
    shape = _bucketed_shape(raw_shape, shape_bucket)
    if tuple(shape) != tuple(raw_shape):
        pad_width = [(0, int(shape[a] - raw_shape[a])) for a in range(3)]
        values = np.pad(values, pad_width, mode="edge")
    return ObjectSDF(
        values=np.ascontiguousarray(values),
        origin=origin,
        dx=float(dx),
        lo=np.asarray(lo, dtype=np.float64),
        hi=np.asarray(hi, dtype=np.float64),
        valid_shape=tuple(int(x) for x in raw_shape),
        cavity_applied=cavity_applied,
        cavity_ratio=float(cavity_ratio),
        pocket_carved_voxels=int(pocket_carved),
    )


# ---------------------------------------------------------------------------
# Lookup (JAX, also NumPy for the host-side reference)
# ---------------------------------------------------------------------------


def _trilinear(values, fc, top, xp):
    """Trilinear value and raw (per-cell) gradient at clamped fractional indices ``fc`` (n, 3)."""
    base = xp.minimum(xp.floor(fc), top - 1.0)
    t = fc - base
    i0 = base.astype(xp.int32)

    def corner(di, dj, dk):
        return values[i0[:, 0] + di, i0[:, 1] + dj, i0[:, 2] + dk]

    c000, c001, c010, c011 = corner(0, 0, 0), corner(0, 0, 1), corner(0, 1, 0), corner(0, 1, 1)
    c100, c101, c110, c111 = corner(1, 0, 0), corner(1, 0, 1), corner(1, 1, 0), corner(1, 1, 1)
    tx, ty, tz = t[:, 0], t[:, 1], t[:, 2]
    c00 = c000 * (1 - tx) + c100 * tx
    c01 = c001 * (1 - tx) + c101 * tx
    c10 = c010 * (1 - tx) + c110 * tx
    c11 = c011 * (1 - tx) + c111 * tx
    c0 = c00 * (1 - ty) + c10 * ty
    c1 = c01 * (1 - ty) + c11 * ty
    d0 = c0 * (1 - tz) + c1 * tz
    gz = c1 - c0
    gy = (c10 * (1 - tz) + c11 * tz) - (c00 * (1 - tz) + c01 * tz)
    gx = (
        (c100 * (1 - ty) + c110 * ty) * (1 - tz)
        + (c101 * (1 - ty) + c111 * ty) * tz
        - (c000 * (1 - ty) + c010 * ty) * (1 - tz)
        - (c001 * (1 - ty) + c011 * ty) * tz
    )
    return d0, xp.stack([gx, gy, gz], axis=-1)


def _lookup(sdf: dict, local, xp):
    """Distance and local gradient direction at object-local points ``local`` (n, 3).

    Inside the grid: trilinear interpolation.  Where the trilinear gradient is (almost) flat
    (the medial plane of a thin object, which an inside sphere may sit on) the direction is the
    grid axis, ``+-x, +-y, +-z``, along which a one-cell step raises the field most; if the
    field is flat in all six, the point's own offset from the object origin, then +z.  Outside
    the grid: the distance to the object's bounding box ``[lo, hi]`` and that distance's unit
    gradient (the object lies inside the box, so this is a lower bound and a supporting plane;
    the row stays conservative however far a step goes).  Returns ``(d, n)`` with ``n`` of unit
    length.
    """
    values = xp.asarray(sdf["values"], dtype=xp.float64)
    origin = xp.asarray(sdf["origin"], dtype=xp.float64)
    dx = xp.asarray(sdf["dx"], dtype=xp.float64)
    shape = values.shape
    top = (
        xp.asarray(sdf["top"], dtype=xp.float64)
        if "top" in sdf
        else xp.asarray([s - 1 for s in shape], dtype=xp.float64)
    )
    f = (local - origin) / dx
    fc = xp.clip(f, 0.0, top)
    outside = xp.any((f < 0.0) | (f > top), axis=-1)
    lo = xp.asarray(sdf["lo"], dtype=xp.float64)
    hi = xp.asarray(sdf["hi"], dtype=xp.float64)
    off = local - xp.clip(local, lo, hi)  # (n, 3) offset from the nearest box point
    box2 = xp.sum(off**2, axis=-1)[:, None]
    okb = box2 > _TINY
    box_n = xp.where(okb, off / xp.sqrt(xp.where(okb, box2, 1.0)), 0.0)
    box_d = xp.sqrt(box2[:, 0])
    n_pts = fc.shape[0]

    # The value at the point and at one-cell steps along +-x, +-y, +-z (clamped to the grid).
    steps = xp.concatenate([xp.zeros((1, 3)), xp.eye(3), -xp.eye(3)], axis=0).astype(
        xp.float64
    )  # (7, 3)
    probe = xp.clip(fc[None] + steps[:, None, :], 0.0, top).reshape(-1, 3)
    d_all, g_all = _trilinear(values, probe, top, xp)
    d_all = d_all.reshape(7, n_pts)
    d0 = d_all[0]
    grad = g_all.reshape(7, n_pts, 3)[0] / dx
    g2 = xp.sum(grad**2, axis=-1)[:, None]
    ok = g2 > _FLAT_GRAD2
    n = xp.where(ok, grad / xp.sqrt(xp.where(ok, g2, 1.0)), 0.0)

    rise = d_all[1:] - d0[None]  # (6, n): +x, +y, +z, -x, -y, -z
    best = xp.argmax(rise, axis=0)
    axis_dirs = xp.concatenate([xp.eye(3), -xp.eye(3)], axis=0).astype(xp.float64)  # (6, 3)
    step_dir = axis_dirs[best]
    has_rise = (xp.max(rise, axis=0) > 1e-9)[:, None]

    r2 = xp.sum(local**2, axis=-1)[:, None]
    okr = r2 > _TINY
    radial = xp.where(okr, local / xp.sqrt(xp.where(okr, r2, 1.0)), xp.asarray([0.0, 0.0, 1.0]))
    n = xp.where(ok, n, xp.where(has_rise, step_dir, radial))
    far = outside[:, None] & okb
    return xp.where(outside, box_d, d0), xp.where(far, box_n, n)


def object_distance_rows(sdf: dict, centers, pos, rot):
    """Distance ``d`` (S,) from sphere ``centers`` (S, 3) to one posed object, and the unit
    world normals ``n`` (S, 3) pointing out of it.

    ``sdf``: :meth:`ObjectSDF.as_ref`; the object's frame sits at world ``pos`` (3,) with
    rotation ``rot`` (3, 3): ``world = pos + rot @ local``.  Positive outside.
    """
    centers = jnp.asarray(centers, dtype=jnp.float64)
    pos = jnp.asarray(pos, dtype=jnp.float64)
    rot = jnp.asarray(rot, dtype=jnp.float64)
    local = (centers - pos) @ rot  # rot.T @ (c - pos), row-wise
    d, n_local = _lookup(sdf, local, jnp)
    return d, n_local @ rot.T  # rot @ n, row-wise


@jax.tree_util.register_static
class ObjectConstraint(_SphereConstraint):
    """Keep collision spheres and surface points out of one moving rigid object.

    Each sphere contributes one barrier row ``h = d - r - margin`` with ``d`` from
    :func:`object_distance_rows`: ``-(n . J_sphere) v <= gain * h``.  Optional *points* (frames
    rigidly attached to joint frames, e.g. samples of a hand's collision mesh) contribute one
    row each, ``h = d - point_margin``, with the Jacobian of the point.  The ``max_rows``
    lowest-barrier rows over spheres and points together are kept.  A sphere or point already
    inside is pushed out along the field's gradient.  The SDF is read every step from
    ``ref[f"object_sdf_{index}"]`` and the pose from ``ref["object_pos"][index]`` (3,) and
    ``ref["object_rot"][index]`` (3, 3), so one compiled solver serves any pose track and any
    field of the same grid shape.  The row is a half-space through the closest surface point:
    exact for a convex object under translation, a local approximation for concave ones and
    for rotating limbs.  Object motion between frames is not predicted: a sphere may be reached
    by an object moving towards it faster than the gain pushes it away, so keep ``margin``
    above the per-frame object travel for fast props.

    Args:
        robot: frax robot with collision data
        index: object index ``k``
        sphere_idxs: robot collision spheres to check (default all)
        max_rows: keep only this many lowest-barrier rows per step
        gain: CBF gain (1/s)
        penalty: relaxation penalty
        margin: clearance kept from the object
        sphere_margins: per-sphere clearance (one per checked sphere), instead of ``margin``
        point_joints: frax joint index of every point (default none)
        point_offsets: ``(n, 4, 4)`` frame of every point in its joint's frame
        point_margin: clearance kept between a point and the object
    """

    def __init__(
        self,
        robot,
        index: int = 0,
        sphere_idxs=None,
        max_rows: int | None = None,
        gain: float = 10.0,
        penalty: float = DEFAULT_PENALTY,
        margin: float = 0.0,
        sphere_margins=None,
        point_joints=None,
        point_offsets=None,
        point_margin: float = 0.0,
    ):
        assert robot.has_collision_data
        super().__init__(robot, gain, penalty)
        self.index = int(index)
        self.margin = margin
        self.sphere_idxs = (
            np.arange(len(self.radii)) if sphere_idxs is None else np.asarray(sphere_idxs)
        )
        n_s = len(self.sphere_idxs)
        self.sphere_margins = (
            None
            if sphere_margins is None
            else np.broadcast_to(np.asarray(sphere_margins, dtype=float), (n_s,)).copy()
        )
        self.point_joints = np.asarray([] if point_joints is None else point_joints, dtype=int)
        n_p = len(self.point_joints)
        self.point_offsets = (
            np.zeros((0, 4, 4))
            if n_p == 0
            else np.broadcast_to(np.asarray(point_offsets, dtype=float), (n_p, 4, 4)).copy()
        )
        self.point_margin = float(point_margin)
        self._set_num_rows(n_s + n_p, max_rows)

    def rows(self, q, ref):
        robot = self.robot
        joint_tfs = robot.joint_to_world_transforms(q)
        pos = robot._link_collision_positions(joint_tfs)[self.sphere_idxs]
        radii = self.radii[self.sphere_idxs]
        k = self.index
        n_s, n_p = len(self.sphere_idxs), len(self.point_joints)
        sphere_margin = self.margin if self.sphere_margins is None else self.sphere_margins
        if n_p == 0:
            d, normals = object_distance_rows(
                ref[f"object_sdf_{k}"], pos, ref["object_pos"][k], ref["object_rot"][k]
            )
            h = d - radii - sphere_margin
            keep = jnp.arange(n_s) if self.max_rows is None else self._keep(h)
            spheres = jnp.asarray(self.sphere_idxs)[keep]
            Jv, Jw = robot._joint_jacobians(joint_tfs)
            J = robot._link_collision_jacobians(joint_tfs, Jv, Jw, spheres)  # (k, 3, nv)
            dh = jnp.einsum("ki,kij->kj", normals[keep], J)
            return -dh, self.gain * h[keep]

        Jv, Jw = robot._joint_jacobians(joint_tfs)
        pj = self.point_joints
        tfs_p, Jv_p, _ = offset_transforms_and_jacobians(
            joint_tfs[pj], Jv[pj], Jw[pj], self.point_offsets
        )  # (n_p, 4, 4), (n_p, 3, nv)
        centres = jnp.concatenate([pos, tfs_p[:, :3, 3]], axis=0)
        d, normals = object_distance_rows(
            ref[f"object_sdf_{k}"], centres, ref["object_pos"][k], ref["object_rot"][k]
        )
        h = jnp.concatenate([d[:n_s] - radii - sphere_margin, d[n_s:] - self.point_margin])
        keep = jnp.arange(n_s + n_p) if self.max_rows is None else self._keep(h)
        is_sphere = keep < n_s
        spheres = jnp.asarray(self.sphere_idxs)[jnp.minimum(keep, n_s - 1)]
        J_s = robot._link_collision_jacobians(joint_tfs, Jv, Jw, spheres)  # (k, 3, nv)
        J_p = Jv_p[jnp.clip(keep - n_s, 0, n_p - 1)]  # (k, 3, nv)
        J = jnp.where(is_sphere[:, None, None], J_s, J_p)
        dh = jnp.einsum("ki,kij->kj", normals[keep], J)
        return -dh, self.gain * h[keep]


def build_object_convex_parts(
    obj,
    smpl_scale: float,
    *,
    max_parts: int = 16,
    max_planes: int = 32,
    threshold: float = 0.05,
    seed: int = 0,
    contact_tolerance: float = 0.002,
    use_coacd: bool = True,
    cache_dir: Path | None = None,
):
    """Build a plane-reduced :class:`ConvexPartDecomposition` for ``obj`` in scaled frame."""
    from hhtools.retarget.frax_backend.convex_parts import decompose_convex_parts

    scale = float(obj.scale) * float(smpl_scale)
    path = str(obj.mesh_path or "")
    identity = _file_identity(path)
    mesh_data = _load_mesh(path) if identity != (-1,) else None
    if mesh_data is None:
        ext = np.asarray(obj.extents, dtype=np.float64).reshape(3) * float(smpl_scale) / 2.0
        return decompose_convex_parts(
            None,
            box_half_extents=ext,
            max_parts=max_parts,
            max_planes=max_planes,
            contact_tolerance=contact_tolerance,
            use_coacd=False,
            use_cache=False,
        )
    raw, faces = mesh_data
    verts = (raw - raw.mean(axis=0)) * scale
    return decompose_convex_parts(
        verts,
        faces,
        max_parts=max_parts,
        max_planes=max_planes,
        threshold=threshold,
        seed=seed,
        contact_tolerance=contact_tolerance,
        use_coacd=use_coacd,
        cache_dir=cache_dir,
    )


def convex_parts_distance_rows(parts_ref: dict, centers, pos, rot):
    """JAX signed distance ``(S,)`` and exact world spatial gradient ``(S, 3)`` for convex parts.

    Matches :meth:`ConvexPartDecomposition.signed_distance_and_normal` distances:
    conservative supporting-plane distance ``S / ||w||`` outside each part (returning
    its exact analytical spatial gradient ``2w/||w|| - (d/||w||^2) sum_{r_p>0}(w.n_p) n_p``
    so CBF QP rows match finite differences on oblique edges and corners), and exposed
    exterior-face exit distance/normal inside (skipping fully-covered internal cut seams
    and partially-covered neighbor strips).
    """
    centers = jnp.asarray(centers, dtype=jnp.float64)
    pos = jnp.asarray(pos, dtype=jnp.float64)
    rot = jnp.asarray(rot, dtype=jnp.float64)
    local = (centers - pos) @ rot  # (S, 3)

    normals = jnp.asarray(parts_ref["normals"], dtype=jnp.float64)  # (K, P, 3)
    offsets = jnp.asarray(parts_ref["offsets"], dtype=jnp.float64)  # (K, P)
    exterior = jnp.asarray(parts_ref["exterior"], dtype=jnp.bool_)  # (K, P)
    part_active = jnp.asarray(parts_ref["part_active"], dtype=jnp.bool_)  # (K,)
    K = int(normals.shape[0])

    r = jnp.einsum("ni,kpi->nkp", local, normals) - offsets[None, :, :]  # (S, K, P)
    max_r = jnp.max(r, axis=-1)  # (S, K)
    outside_part = max_r > 0.0

    pos_r = jnp.maximum(r, 0.0)
    w = jnp.einsum("nkp,kpi->nki", pos_r, normals)  # (S, K, 3)
    w_norm2 = jnp.sum(w * w, axis=-1)  # (S, K)
    w_ok = w_norm2 > _TINY
    w_norm2_safe = jnp.where(w_ok, w_norm2, 1.0)
    w_norm = jnp.sqrt(w_norm2_safe)
    sup_d = jnp.where(w_ok, jnp.sum(pos_r * pos_r, axis=-1) / w_norm, max_r)
    argmax_r = jnp.argmax(r, axis=-1)  # (S, K)
    k_idx = jnp.arange(K)[None, :]
    fallback_n = normals[k_idx, argmax_r]  # (S, K, 3)
    # Exact analytical gradient of sup_d = sum(pos_r^2) / ||w||:
    #   grad(sup_d) = (2 w / ||w||) - (sup_d / ||w||^2) * sum_{r_p > 0} (w . n_p) n_p
    nw = jnp.einsum("nki,kpi->nkp", w, normals)  # (S, K, P)
    dn_vec = jnp.einsum("nkp,kpi->nki", jnp.where(r > 0.0, nw, 0.0), normals)  # (S, K, 3)
    sup_grad = jnp.where(
        w_ok[:, :, None],
        (2.0 * w / w_norm[:, :, None]) - (sup_d / w_norm2_safe)[:, :, None] * dn_vec,
        fallback_n,
    )

    has_ext = jnp.any(exterior, axis=-1)  # (K,)
    use_ext = jnp.where(has_ext[:, None], exterior, True)  # (K, P)
    use_ext_n = jnp.broadcast_to(use_ext[None, :, :], r.shape)
    if K > 1 and int(local.shape[0]) > 0:
        n_active = jnp.sum(part_active.astype(jnp.int32))
        any_inside_multi = jnp.any((~outside_part) & part_active[None, :]) & (n_active > 1)

        def _refine_exposed(_):
            ks = jnp.arange(K, dtype=jnp.int32)
            ss = jnp.arange(local.shape[0], dtype=jnp.int32)
            ray_len = jnp.asarray(1.0e-3, dtype=normals.dtype)
            ray_tol = jnp.asarray(1.0e-5, dtype=normals.dtype)
            # Any point on the 7 rays x_face + u_s + t * nk (||u_s|| <= 2e-4, t <= 1e-3)
            # can change a unit-normal half-space residual by at most 1.2e-3 m.
            reach_bound = ray_len + jnp.asarray(2.0e-4, dtype=normals.dtype) + ray_tol
            P = int(normals.shape[1])
            empty_lo = jnp.full((7, P), jnp.inf, dtype=normals.dtype)
            empty_hi = jnp.full((7, P), -jnp.inf, dtype=normals.dtype)

            def _scan_k(_, k):
                base_k_all = jnp.broadcast_to(use_ext[k][None, :], (local.shape[0], P))
                k_needed = part_active[k] & jnp.any(~outside_part[:, k])

                def _check_k(__):
                    nk = normals[k]  # (P, 3)
                    ref_ax = jnp.where(
                        jnp.abs(nk[:, 0:1]) < 0.9,
                        jnp.array([[1.0, 0.0, 0.0]], dtype=nk.dtype),
                        jnp.array([[0.0, 1.0, 0.0]], dtype=nk.dtype),
                    )
                    e1_k = jnp.cross(nk, ref_ax)
                    e1_k = e1_k / jnp.maximum(jnp.linalg.norm(e1_k, axis=-1, keepdims=True), 1e-12)
                    e2_k = jnp.cross(nk, e1_k)
                    hex_ang = jnp.arange(6, dtype=nk.dtype) * (jnp.pi / 3.0)
                    hex_cos = jnp.concatenate([jnp.zeros((1,), dtype=nk.dtype), jnp.cos(hex_ang)])
                    hex_sin = jnp.concatenate([jnp.zeros((1,), dtype=nk.dtype), jnp.sin(hex_ang)])
                    u7_k = (2.0e-4 * hex_cos[:, None, None]) * e1_k[None, :, :] + (
                        2.0e-4 * hex_sin[:, None, None]
                    ) * e2_k[None, :, :]  # (7, P, 3)

                    def _scan_point(_carry_s, s):
                        s_needed = ~outside_part[s, k]

                        def _check_point(___):
                            step_face_s = jnp.maximum(-r[s, k, :], 0.0)  # (P,)
                            x_face_s = local[s][None, :] + step_face_s[:, None] * nk  # (P, 3)

                            def _scan_m(_carry_m, m):
                                m_needed = part_active[m] & (m != k)

                                def _check_m(____):
                                    nm = normals[m]  # (P, 3)
                                    r_face_km = (
                                        jnp.einsum("pi,qi->pq", x_face_s, nm)
                                        - offsets[m][None, :]
                                    )  # (P, P)
                                    near_m = jnp.any(jnp.max(r_face_km, axis=-1) <= reach_bound)

                                    def _eval_rays(_____):
                                        g_km = jnp.einsum("pi,qi->pq", nk, nm)  # (P, P)
                                        pos_g = g_km > 1e-12
                                        neg_g = g_km < -1e-12
                                        safe_g = jnp.where(pos_g | neg_g, g_km, 1.0)
                                        shifts_km = jnp.einsum("spi,qi->spq", u7_k, nm)  # (7, P, P)

                                        def _scan_ray(_c, sh_s):
                                            r_s = r_face_km + sh_s
                                            t_b = (ray_tol - r_s) / safe_g
                                            par_bad = (~pos_g) & (~neg_g) & (r_s > ray_tol)
                                            lo_q = jnp.where(
                                                neg_g, t_b, jnp.where(par_bad, jnp.inf, 0.0)
                                            )
                                            hi_q = jnp.where(
                                                pos_g, t_b, jnp.where(par_bad, -jnp.inf, ray_len)
                                            )
                                            lo_s = jnp.maximum(jnp.max(lo_q, axis=-1), 0.0)
                                            hi_s = jnp.minimum(jnp.min(hi_q, axis=-1), ray_len)
                                            return None, (lo_s, hi_s)

                                        _, (lo_m, hi_m) = jax.lax.scan(_scan_ray, None, shifts_km)
                                        return lo_m, hi_m

                                    return jax.lax.cond(
                                        near_m,
                                        _eval_rays,
                                        lambda _____: (empty_lo, empty_hi),
                                        None,
                                    )

                                return None, jax.lax.cond(
                                    m_needed,
                                    _check_m,
                                    lambda ____: (empty_lo, empty_hi),
                                    None,
                                )

                            _, (los, his) = jax.lax.scan(_scan_m, None, ks)  # (K, 7, P) each

                            def _cond_sweep(state):
                                _reach, changed, it = state
                                return changed & (it < K)

                            def _body_sweep(state):
                                reach, _changed, it = state

                                def _absorb_m(r_acc, lohi):
                                    lo_i, hi_i = lohi
                                    valid = (lo_i <= hi_i) & (lo_i <= r_acc)
                                    return jnp.where(valid, jnp.maximum(r_acc, hi_i), r_acc), None

                                r_next, _ = jax.lax.scan(_absorb_m, reach, (los, his))
                                return r_next, jnp.any(r_next > reach), it + 1

                            init_reach = jnp.zeros((7, P), dtype=nk.dtype)
                            reach, _, _ = jax.lax.while_loop(
                                _cond_sweep,
                                _body_sweep,
                                (init_reach, jnp.asarray(True), jnp.asarray(0, dtype=jnp.int32)),
                            )
                            inside_other_s = jnp.all(reach >= ray_len, axis=0)  # (P,)
                            exposed_s = use_ext[k] & (~inside_other_s)
                            return jnp.where(jnp.any(exposed_s), exposed_s, use_ext[k])

                        return None, jax.lax.cond(
                            s_needed, _check_point, lambda ___: use_ext[k], None
                        )

                    _, per_s = jax.lax.scan(_scan_point, None, ss)  # (S, P)
                    return per_s

                return None, jax.lax.cond(k_needed, _check_k, lambda __: base_k_all, None)

            _, per_k = jax.lax.scan(_scan_k, None, ks)  # (K, S, P)
            return jnp.swapaxes(per_k, 0, 1)  # (S, K, P)

        use_ext_n = jax.lax.cond(any_inside_multi, _refine_exposed, lambda _: use_ext_n, None)

    r_exit = jnp.where(use_ext_n, r, -1e30)
    exit_idx = jnp.argmax(r_exit, axis=-1)  # (S, K)
    in_d = jnp.take_along_axis(r_exit, exit_idx[:, :, None], axis=-1)[..., 0]
    in_n = normals[k_idx, exit_idx]  # (S, K, 3)

    part_d = jnp.where(outside_part, sup_d, in_d)
    part_g = jnp.where(outside_part[:, :, None], sup_grad, in_n)
    part_d = jnp.where(part_active[None, :], part_d, 1e30)

    best_k = jnp.argmin(part_d, axis=-1)  # (S,)
    n_idx = jnp.arange(local.shape[0])
    d_out = part_d[n_idx, best_k]
    g_local = part_g[n_idx, best_k]
    return d_out, g_local @ rot.T


@jax.tree_util.register_static
class ConvexPartObjectConstraint(_SphereConstraint):
    """Keep collision spheres and hand points out of a plane-reduced convex-part object.

    Reads the packed convex parts pytree from ``ref[f"object_parts_{index}"]`` and pose
    from ``ref["object_pos"][index]`` / ``ref["object_rot"][index]``.  Uses ``float32``
    top-k row selection (Invariant 2) and supports an explicit grasp ``contact_tolerance``
    (or per-point ``point_contact_tolerance`` array so head points stay at ``0.0``
    tolerance while hand points can close snugly onto contact faces).
    """

    def __init__(
        self,
        robot,
        index: int = 0,
        sphere_idxs=None,
        max_rows: int | None = None,
        gain: float = 10.0,
        penalty: float = DEFAULT_PENALTY,
        margin: float = 0.0,
        sphere_margins=None,
        point_joints=None,
        point_offsets=None,
        point_margin: float = 0.0,
        contact_tolerance: float = 0.0,
        point_contact_tolerance=None,
    ):
        assert robot.has_collision_data
        super().__init__(robot, gain, penalty)
        self.index = int(index)
        self.margin = float(margin)
        self.contact_tolerance = float(contact_tolerance)
        self.sphere_idxs = (
            np.arange(len(self.radii))
            if sphere_idxs is None
            else np.asarray(sphere_idxs, dtype=int)
        )
        n_s = len(self.sphere_idxs)
        self.sphere_margins = (
            None
            if sphere_margins is None
            else np.broadcast_to(np.asarray(sphere_margins, dtype=float), (n_s,)).copy()
        )
        self.point_joints = np.asarray([] if point_joints is None else point_joints, dtype=int)
        n_p = len(self.point_joints)
        self.point_offsets = (
            np.zeros((0, 4, 4))
            if n_p == 0
            else np.broadcast_to(np.asarray(point_offsets, dtype=float), (n_p, 4, 4)).copy()
        )
        self.point_margin = float(point_margin)
        if point_contact_tolerance is None:
            self.point_contact_tolerance = np.full((n_p,), self.contact_tolerance, dtype=float)
        else:
            self.point_contact_tolerance = np.broadcast_to(
                np.asarray(point_contact_tolerance, dtype=float), (n_p,)
            ).copy()
        self._set_num_rows(n_s + n_p, max_rows)

    def _keep_f32(self, h):
        if self.max_rows is None or int(self.max_rows) >= int(h.shape[0]):
            return jnp.arange(h.shape[0])
        return jax.lax.top_k(-h.astype(jnp.float32), int(self.max_rows))[1]

    def rows(self, q, ref):
        robot = self.robot
        joint_tfs = robot.joint_to_world_transforms(q)
        k = self.index
        n_s, n_p = len(self.sphere_idxs), len(self.point_joints)
        parts_ref = ref[f"object_parts_{k}"]
        if n_p == 0:
            pos = robot._link_collision_positions(joint_tfs)[self.sphere_idxs]
            radii = self.radii[self.sphere_idxs]
            sphere_margin = self.margin if self.sphere_margins is None else self.sphere_margins
            d, grads = convex_parts_distance_rows(
                parts_ref, pos, ref["object_pos"][k], ref["object_rot"][k]
            )
            h = d - radii - sphere_margin
            keep = self._keep_f32(h)
            spheres = jnp.asarray(self.sphere_idxs)[keep]
            Jv, Jw = robot._joint_jacobians(joint_tfs)
            J = robot._link_collision_jacobians(joint_tfs, Jv, Jw, spheres)
            dh = jnp.einsum("ki,kij->kj", grads[keep], J)
            return -dh, self.gain * h[keep]

        Jv, Jw = robot._joint_jacobians(joint_tfs)
        pj = self.point_joints
        tfs_p, Jv_p, _ = offset_transforms_and_jacobians(
            joint_tfs[pj], Jv[pj], Jw[pj], self.point_offsets
        )
        eff_point_margin = self.point_margin - self.point_contact_tolerance
        if n_s == 0:
            d, grads = convex_parts_distance_rows(
                parts_ref, tfs_p[:, :3, 3], ref["object_pos"][k], ref["object_rot"][k]
            )
            h = d - eff_point_margin
            keep = self._keep_f32(h)
            dh = jnp.einsum("ki,kij->kj", grads[keep], Jv_p[keep])
            return -dh, self.gain * h[keep]

        pos = robot._link_collision_positions(joint_tfs)[self.sphere_idxs]
        radii = self.radii[self.sphere_idxs]
        sphere_margin = self.margin if self.sphere_margins is None else self.sphere_margins
        centres = jnp.concatenate([pos, tfs_p[:, :3, 3]], axis=0)
        d, grads = convex_parts_distance_rows(
            parts_ref, centres, ref["object_pos"][k], ref["object_rot"][k]
        )
        h = jnp.concatenate([d[:n_s] - radii - sphere_margin, d[n_s:] - eff_point_margin])
        keep = self._keep_f32(h)
        is_sphere = keep < n_s
        spheres = jnp.asarray(self.sphere_idxs)[jnp.minimum(keep, n_s - 1)]
        J_s = robot._link_collision_jacobians(joint_tfs, Jv, Jw, spheres)
        J_p = Jv_p[jnp.clip(keep - n_s, 0, n_p - 1)]
        J = jnp.where(is_sphere[:, None, None], J_s, J_p)
        dh = jnp.einsum("ki,kij->kj", grads[keep], J)
        return -dh, self.gain * h[keep]
