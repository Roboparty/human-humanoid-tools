"""Column terrain and foot-sticking constraints for the FRAX solver.

Provides a padded, shape-bucketed heightfield container (:class:`TerrainGrid`) read as square
columns, a jit-friendly local signed distance to it (:func:`column_distance_rows`), the
:class:`TerrainConstraint` built on that distance (collision spheres stay out of the terrain,
generalizing frax's ``FloorConstraint``) and :class:`FootStickConstraint` (planted points may
not slide horizontally).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from hhtools.retarget.frax_backend._jax_env import import_frax

frax = import_frax()

import jax  # noqa: E402  (configured by import_frax)
import jax.numpy as jnp  # noqa: E402
from frax.ik import DEFAULT_PENALTY, InequalityConstraint, Task  # noqa: E402
from frax.ik.constraints import _SphereConstraint  # noqa: E402
from frax.utils.spatial_utils import offset_transforms_and_jacobians  # noqa: E402
from jax import Array  # noqa: E402

__all__ = [
    "OBSTACLE_ROWS",
    "ROWS_PER_SPHERE",
    "FootStickConstraint",
    "SoleTerrainNormalTask",
    "TerrainConstraint",
    "TerrainGrid",
    "build_terrain_grid",
    "column_distance_rows",
    "terrain_support_normal_at",
]

#: Distance reported by an inactive obstacle row; large enough to never be among the kept rows.
_INACTIVE = 1e3
#: Two obstacle normals closer than this (squared) are the same half-space; the nearer wins.
_PARALLEL_SQ = 1e-18
#: Stand-in for "no candidate" inside ``min``/``argmin`` (finite, so nothing turns into NaN).
_FAR = 1e30
#: Added to the distance of a column that only fills a slot (closer than 30 degrees to a taken
#: row), so every distinct-direction column is taken first.
_FILL = 1e6


@dataclass(frozen=True)
class TerrainGrid:
    """A heightfield laid out for the FRAX solver.

    Node ``(i, j)`` is a solid column of footprint ``dx`` x ``dx`` centred on world XY
    ``origin + (i, j) * dx``, reaching from minus infinity up to ``heights[i, j]``; an infinite
    floor plane at ``floor_z`` lies under everything (``heights >= floor_z``).
    """

    heights: NDArray[np.float64]  # (nx, ny)
    origin: NDArray[np.float64]  # (2,) world XY of node (0, 0)
    dx: float  # cell size, metres
    floor_z: float

    def as_ref(self) -> dict[str, NDArray]:
        """The pytree handed to the solver: ``heights``, ``origin``, ``inv_dx``, ``floor_z``."""
        return {
            "heights": np.asarray(self.heights, dtype=np.float64),
            "origin": np.asarray(self.origin, dtype=np.float64),
            "inv_dx": np.asarray(1.0 / self.dx, dtype=np.float64),
            "floor_z": np.asarray(self.floor_z, dtype=np.float64),
        }

    def _nodes(self, xy: NDArray) -> tuple[NDArray, NDArray, NDArray]:
        """Nearest node indices (clipped into the grid) and whether ``xy`` lies on a column."""
        f = (np.asarray(xy, dtype=np.float64) - self.origin) / self.dx
        shape = np.asarray(self.heights.shape)
        on_grid = np.all((f >= -0.5) & (f <= shape - 0.5), axis=-1)
        idx = np.clip(np.round(f), 0, shape - 1).astype(np.int64)
        return idx[..., 0], idx[..., 1], on_grid

    def column_height_at(self, xy: NDArray) -> NDArray:
        """Top of the column containing each world point ``xy`` (..., 2); ``floor_z`` off-grid."""
        i, j, on_grid = self._nodes(xy)
        return np.where(on_grid, self.heights[i, j], self.floor_z)

    def signed_distance(self, points: NDArray) -> NDArray:
        """Brute-force signed distance from world ``points`` (..., 3) to the column terrain.

        Outside: the distance to the nearest solid, i.e. to any column or the floor plane.
        Inside a column: minus the distance to the nearest free space, which lies above some
        column (straight up out of the own column, or sideways and possibly up onto a
        neighbour).  Reference for :func:`column_distance_rows`; cost is points x columns.
        """
        pts = np.asarray(points, dtype=np.float64)
        batch = pts.shape[:-1]
        pts = pts.reshape(-1, 3)
        nx, ny = self.heights.shape
        half = 0.5 * self.dx
        xk = self.origin[0] + self.dx * np.arange(nx)
        yk = self.origin[1] + self.dx * np.arange(ny)
        lx = np.maximum(np.abs(pts[:, 0, None] - xk) - half, 0.0)  # (m, nx)
        ly = np.maximum(np.abs(pts[:, 1, None] - yk) - half, 0.0)  # (m, ny)
        rho2 = (lx[:, :, None] ** 2 + ly[:, None, :] ** 2).reshape(len(pts), -1)
        s = (pts[:, 2, None, None] - self.heights).reshape(len(pts), -1)
        to_solid = np.sqrt(rho2 + np.maximum(s, 0.0) ** 2).min(axis=1)
        d_out = np.minimum(to_solid, pts[:, 2] - self.floor_z)
        d_in = -np.sqrt(rho2 + np.maximum(-s, 0.0) ** 2).min(axis=1)
        i, j, on_grid = self._nodes(pts[:, :2])
        inside = on_grid & (pts[:, 2] < self.heights[i, j])
        return np.where(inside, d_in, d_out).reshape(batch)

    def vertical_clearance(self, points: NDArray, radii: NDArray) -> NDArray:
        """How far spheres (..., 3) of ``radii`` (..., ) can move straight down before touching.

        Negative when a sphere already overlaps the terrain; a sphere exactly tangent to a
        column's side (horizontal distance ``r``) is in contact, not overlapping, and gets 0 from
        that column.  Only columns within one radius horizontally can be hit, so the search is
        local.
        """
        pts = np.asarray(points, dtype=np.float64)
        r = np.broadcast_to(np.asarray(radii, dtype=np.float64), pts.shape[:-1])
        batch = pts.shape[:-1]
        pts, r = pts.reshape(-1, 3), r.reshape(-1)
        out = pts[:, 2] - r - self.floor_z
        if not len(pts):
            return out.reshape(batch)
        nx, ny = self.heights.shape
        half = 0.5 * self.dx
        f = (pts[:, :2] - self.origin) / self.dx
        c = np.round(f).astype(np.int64)
        reach = int(np.ceil(float(r.max()) / self.dx)) + 1
        for di in range(-reach, reach + 1):
            for dj in range(-reach, reach + 1):
                i, j = c[:, 0] + di, c[:, 1] + dj
                valid = (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
                ic, jc = np.clip(i, 0, nx - 1), np.clip(j, 0, ny - 1)
                lx = np.maximum(np.abs(pts[:, 0] - (self.origin[0] + self.dx * ic)) - half, 0.0)
                ly = np.maximum(np.abs(pts[:, 1] - (self.origin[1] + self.dx * jc)) - half, 0.0)
                rho2 = lx**2 + ly**2
                hit = valid & (rho2 <= r**2)  # tangent to a top edge counts as contact
                lift = np.sqrt(np.maximum(r**2 - rho2, 0.0))
                gap = pts[:, 2] - self.heights[ic, jc] - lift
                # Side-tangent (lift 0, r > 0) below the top is contact, not overlap;
                # for r == 0, rho2 == 0 means inside the column footprint.
                gap = np.where((r > 0.0) & (rho2 == r**2), np.maximum(gap, 0.0), gap)
                out = np.where(hit, np.minimum(out, gap), out)
        return out.reshape(batch)


def build_terrain_grid(
    hf,
    min_point,
    dx: float,
    *,
    floor_z: float | None = None,
    pad_cells: int = 2,
    shape_bucket: int = 64,
) -> TerrainGrid:
    """Heightfield ``hf[ix, iy]`` (z at world XY ``min_point + (ix, iy) * dx``) as a solver grid.

    An infinite floor plane at ``floor_z`` lies under the terrain: cells below it are raised to
    it and non-finite cells become it.  ``None`` puts it at ``min(0, lowest cell)``, so it never
    cuts into the terrain; in a retarget scene ``z = 0`` is the source's lowest joint, usually an
    ankle a few centimetres above the floor it stands on.  ``pad_cells`` floor columns surround
    the terrain (points beyond them see only the floor plane), and both dimensions are then
    padded at the high-index end to multiples of ``shape_bucket`` so compiled solvers are reused
    across terrains of similar size (``shape_bucket <= 1`` disables this).
    """
    hf = np.asarray(hf, dtype=np.float64)
    if hf.ndim != 2:
        raise ValueError(f"heightfield must be 2-D, got shape {hf.shape}")
    if min(hf.shape) < 1:
        raise ValueError(f"heightfield must be non-empty, got shape {hf.shape}")
    if not dx > 0.0 or not np.isfinite(dx):
        raise ValueError(f"cell size dx must be positive and finite, got {dx}")
    min_point = np.asarray(min_point, dtype=np.float64).reshape(-1)
    if min_point.shape != (2,) or not np.all(np.isfinite(min_point)):
        raise ValueError(f"min_point must be two finite values, got {min_point}")
    if pad_cells < 1:
        # The padding columns stand for the free space beyond the grid; without them a point
        # inside an edge column could not leave through the grid's outer face.
        raise ValueError(f"pad_cells must be >= 1, got {pad_cells}")
    if floor_z is None:
        finite = hf[np.isfinite(hf)]
        floor_z = min(0.0, float(finite.min())) if finite.size else 0.0
    floor_z = float(floor_z)
    heights = np.maximum(np.where(np.isfinite(hf), hf, floor_z), floor_z)
    heights = np.pad(heights, pad_cells, constant_values=floor_z)
    if shape_bucket > 1:
        extra = [-n % shape_bucket for n in heights.shape]
        heights = np.pad(heights, [(0, e) for e in extra], constant_values=floor_z)
    # The bilinear formula needs two samples per axis.
    heights = np.pad(heights, [(0, max(0, 2 - n)) for n in heights.shape], constant_values=floor_z)
    return TerrainGrid(
        heights=np.ascontiguousarray(heights),
        origin=min_point - pad_cells * float(dx),
        dx=float(dx),
        floor_z=floor_z,
    )


def _safe_norm(sq: Array) -> Array:
    """``sqrt(sq)`` with a finite derivative at 0 (``sq >= 0``)."""
    pos = sq > 0.0
    return jnp.where(pos, jnp.sqrt(jnp.where(pos, sq, 1.0)), 0.0)


#: Raised columns that get a row per sphere, nearest first, at most one per direction.
OBSTACLE_ROWS = 8
#: Rows per sphere from :func:`column_distance_rows`: support, then the obstacle rows.
ROWS_PER_SPHERE = 1 + OBSTACLE_ROWS
#: Obstacle rows are first taken in directions at least this far apart; closer ones only fill
#: slots left empty afterwards (:func:`column_distance_rows`).
_DISTINCT_DIRECTION_COS = float(np.cos(np.deg2rad(30.0)))


def column_distance_rows(terrain: dict, centers: Array, window: int) -> tuple[Array, Array]:
    """Barrier rows of sphere centres against the column terrain.

    ``centers``: (n, 3).  Returns distances (n, 9) and unit directions (n, 9, 3) along which
    each distance grows.  Columns are searched in a ``(2 * window + 1)^2`` block around the
    nearest node (indices clamped into the grid).

    - Row 0, support.  Outside the terrain: the height above the top of the column underneath
      (the floor plane off the grid), direction up.  Inside a column: minus the distance to the
      nearest free space, which lies above some column -- straight up out of the own column,
      or sideways (and up, onto a neighbour that is lower than the own top); the direction
      points that way.
    - Rows 1-8, obstacles: the distance to the solid of *raised* columns (higher than the column
      underneath) -- horizontal to the side below the top, diagonal to the edge above --
      nearest first.  Columns whose direction is at least 30 degrees from every row already
      taken go first; if slots remain, the nearest not-yet-taken raised columns fill them (the
      angle only prioritises, it never discards: two posts in similar directions are both
      reachable).  Only a column with exactly the same normal as a nearer one is skipped (its
      half-space is weaker).  Inactive (``d = 1e3``, zero direction) when there are fewer such
      columns or the centre is inside a column.  A touching column has no direction of its own;
      it gets the direction from its centre to the centre of the column underneath, the
      outward normal of the shared face or corner.  At exactly zero distance on a seam between
      cells these per-column directions are conservative (valid for each column, not tight for
      the union).  Row 0 handles the same case for a centre inside the columns: the direction
      is the normalised sum of the horizontal directions to all free cells at zero exit
      distance, i.e. the face normal of a straight wall however many cells it spans.

    Outside the terrain the smallest row is the signed distance; inside, row 0 is (the others
    are inactive), so ``min`` over the rows is the signed distance, exact only within the
    searched window (a solid or exit beyond it is not seen).  Each obstacle row is exact for
    its own column, whose distance is convex: a translation that keeps the linearised row
    satisfied does not penetrate that column, along the whole way.  A column can still lack a
    row: more than eight raised columns (angular prioritisation fills the slots in order of
    direction, then distance, so a distant one can lose), one beyond the window, or the
    zero-distance seam conservatism above.  :meth:`TerrainGrid.signed_distance` is the
    brute-force reference.
    """
    heights = jnp.asarray(terrain["heights"], dtype=jnp.float64)
    origin = jnp.asarray(terrain["origin"], dtype=jnp.float64)
    inv_dx = jnp.asarray(terrain["inv_dx"], dtype=jnp.float64)
    floor_z = jnp.asarray(terrain["floor_z"], dtype=jnp.float64)
    centers = jnp.asarray(centers, dtype=jnp.float64)
    shape = heights.shape
    dx = 1.0 / inv_dx
    half = 0.5 * dx
    offs = jnp.arange(-window, window + 1)
    up = jnp.array([0.0, 0.0, 1.0])

    def unit(v, fallback):
        n = _safe_norm(jnp.sum(v**2, axis=-1))[..., None]
        return jnp.where(n > 0.0, v / jnp.where(n > 0.0, n, 1.0), fallback)

    def one(c):
        f = (c[:2] - origin) * inv_dx
        on_grid = jnp.all((f >= -0.5) & (f <= jnp.asarray(shape) - 0.5))
        n0 = jnp.clip(jnp.round(f), 0, jnp.asarray(shape) - 1).astype(jnp.int32)
        ii = jnp.clip(n0[0] + offs, 0, shape[0] - 1)
        jj = jnp.clip(n0[1] + offs, 0, shape[1] - 1)
        ox = c[0] - (origin[0] + dx * ii)  # (m,) centre minus column centre
        oy = c[1] - (origin[1] + dx * jj)
        ones = jnp.ones((len(offs), len(offs)))
        ox2, oy2 = ox[:, None] * ones, oy[None, :] * ones  # (m, m)
        # Vector from the nearest point of each column's footprint to the centre.
        hx = jnp.sign(ox2) * jnp.maximum(jnp.abs(ox2) - half, 0.0)
        hy = jnp.sign(oy2) * jnp.maximum(jnp.abs(oy2) - half, 0.0)
        rho2 = hx**2 + hy**2
        tops = heights[ii[:, None], jj[None, :]]
        s = c[2] - tops
        own = on_grid & (ii[:, None] == n0[0]) & (jj[None, :] == n0[1])
        top0 = jnp.where(on_grid, heights[n0[0], n0[1]], floor_z)
        inside = on_grid & (c[2] < top0)
        # Centre of the column underneath minus each column's centre (0 for the column itself).
        own_x = c[0] - (origin[0] + dx * n0[0])
        own_y = c[1] - (origin[1] + dx * n0[1])
        to_own = jnp.stack([ox2 - own_x, oy2 - own_y, jnp.zeros_like(ox2)], axis=-1)  # (m, m, 3)

        # Inside: nearest free space, above some column (the own column included).
        rise = jnp.maximum(tops - c[2], 0.0)
        exit_d = _safe_norm(rho2 + rise**2).ravel()
        k = jnp.argmin(exit_d)
        v = jnp.stack([-hx.ravel()[k], -hy.ravel()[k], rise.ravel()[k]])
        # Touching a free neighbour: leave through the shared face, away from the own column.
        n_in = unit(v, unit(-to_own.reshape(-1, 3)[k], up))
        # Centre on the boundary (zero exit distance): the free cells touching it share the
        # exit; the sum of the unit directions to their centres is the face normal of a straight
        # wall whatever cell ``argmin`` happened to pick.
        zero_tol = 1e-9 * dx
        touching = (exit_d <= zero_tol)[:, None]
        to_cell = jnp.stack([-ox2, -oy2, jnp.zeros_like(ox2)], axis=-1).reshape(-1, 3)
        to_cell = to_cell / jnp.maximum(jnp.linalg.norm(to_cell, axis=-1, keepdims=True), 1e-30)
        face = jnp.sum(jnp.where(touching, to_cell, 0.0), axis=0)
        face_norm = jnp.linalg.norm(face)
        use_face = (exit_d[k] <= zero_tol) & (face_norm > 1e-9)
        n_in = jnp.where(use_face, face / jnp.where(face_norm > 0.0, face_norm, 1.0), n_in)
        d0 = jnp.where(inside, -exit_d[k], c[2] - top0)
        n0_dir = jnp.where(inside, n_in, up)

        # Outside: nearest raised columns, one per direction.
        raised = ((tops > top0) & ~own).ravel()
        dist = _safe_norm(rho2 + jnp.maximum(s, 0.0) ** 2).ravel()
        away = jnp.stack([hx, hy, jnp.maximum(s, 0.0)], axis=-1).reshape(-1, 3)
        normals = unit(away, unit(to_own.reshape(-1, 3), up))  # (m*m, 3)
        remaining = raised & ~inside  # not taken, not a weaker duplicate of a taken row
        distinct = remaining  # ... and at least 30 degrees from every taken row
        d_rows, n_rows = [d0], [n0_dir]
        for _ in range(OBSTACLE_ROWS):
            # Distinct directions first; the rest only fill slots once those ran out.
            kq = jnp.argmin(jnp.where(distinct, dist, jnp.where(remaining, _FILL + dist, _FAR)))
            active = remaining[kq]
            nq = normals[kq]
            d_rows.append(jnp.where(active, dist[kq], _INACTIVE))
            n_rows.append(jnp.where(active, nq, 0.0))
            remaining = remaining & (jnp.sum((normals - nq) ** 2, axis=-1) > _PARALLEL_SQ)
            distinct = distinct & remaining & ((normals @ nq) < _DISTINCT_DIRECTION_COS)
        return jnp.stack(d_rows), jnp.stack(n_rows)

    return jax.vmap(one)(centers)


@jax.tree_util.register_static
class TerrainConstraint(_SphereConstraint):
    """Keep collision spheres and optional surface points out of a :class:`TerrainGrid`.

    Each sphere contributes nine barrier rows ``h = d - r - margin`` from
    :func:`column_distance_rows`, and each optional surface point (e.g. hand mesh samples)
    contributes nine barrier rows ``h = d - point_margin``; rows are ``-(n . J) v <= gain * h``
    and the ``max_rows`` lowest-barrier rows over spheres and points together are kept.  The
    *support* row holds the sphere/point above the column underneath; the *obstacle* rows hold it
    away from the nearest raised columns, distinct directions first (their wall below the top,
    their edge above).  An obstacle row is exact for its column: under a translation (exact
    Jacobian, ``0 <= gain * dt <= 1``) that satisfies it, the sphere does not penetrate that
    column anywhere along the step, because the distance to one column is convex (for a sphere
    that starts feasible, with the row unrelaxed).  A column without a row can still be reached:
    more than eight raised columns (angular prioritisation, capacity), beyond the ``window``
    columns searched each side, a seam at exactly zero distance (conservative rows), or dropped
    by the global ``max_rows`` pruning; so can any column through the linearisation error of a
    rotating limb.  A sphere already inside a column leaves towards the nearest free space.  On
    flat ground the obstacle rows are inactive and the sphere rows reduce to frax's
    ``FloorConstraint``.  The terrain is read from ``ref[terrain_key]`` every step
    (:meth:`TerrainGrid.as_ref`), so one compiled solver serves any terrain of the same grid
    shape.

    Args:
        robot: frax robot with collision data
        sphere_idxs: robot collision spheres to check (default all)
        max_rows: keep only this many lowest-barrier rows per step for spheres (or combined
            when ``point_max_rows`` is ``None``)
        gain: CBF gain (1/s)
        penalty: relaxation penalty
        margin: clearance kept from the terrain for spheres
        terrain_key: key of the terrain pytree in ``ref``
        window: columns searched on each side of the nearest node
        point_joints: frax joint index of every surface point (default none)
        point_offsets: ``(n, 4, 4)`` frame of every surface point in its joint's frame
        point_margin: clearance kept between a surface point and the terrain
        point_max_rows: dedicated row budget for surface points so dense hand samples cannot
            evict foot/body sphere rows from ``max_rows`` (when ``None``, spheres and points
            share ``max_rows``)
    """

    def __init__(
        self,
        robot,
        sphere_idxs=None,
        max_rows: int | None = None,
        gain: float = 10.0,
        penalty: float = DEFAULT_PENALTY,
        margin: float = 0.0,
        terrain_key: str = "terrain",
        window: int = 4,
        point_joints=None,
        point_offsets=None,
        point_margin: float = 0.0,
        point_max_rows: int | None = None,
        sole_point_joints=None,
        sole_point_offsets=None,
        sole_point_radius: float = 0.002,
        sole_point_margin: float = 0.0,
        sole_point_max_rows: int | None = None,
    ):
        assert robot.has_collision_data
        super().__init__(robot, gain, penalty)
        self.margin = float(margin)
        self.terrain_key = terrain_key
        self.window = int(window)
        assert self.window >= 1
        self.sphere_idxs = (
            np.arange(len(self.radii))
            if sphere_idxs is None
            else np.asarray(sphere_idxs, dtype=int)
        )
        n_s = len(self.sphere_idxs)
        self.point_joints = np.asarray([] if point_joints is None else point_joints, dtype=int)
        n_p = len(self.point_joints)
        if n_p > 0 and point_offsets is None:
            raise ValueError("point_offsets is required when point_joints is non-empty")
        self.point_offsets = (
            np.zeros((0, 4, 4))
            if n_p == 0
            else np.broadcast_to(np.asarray(point_offsets, dtype=float), (n_p, 4, 4)).copy()
        )
        self.point_margin = float(point_margin)
        if point_max_rows is not None and int(point_max_rows) < 1:
            raise ValueError(f"point_max_rows must be >= 1, got {point_max_rows}")
        self.point_max_rows = None if point_max_rows is None else int(point_max_rows)

        self.sole_point_joints = np.asarray(
            [] if sole_point_joints is None else sole_point_joints, dtype=int
        )
        n_sole = len(self.sole_point_joints)
        if n_sole > 0 and sole_point_offsets is None:
            raise ValueError("sole_point_offsets is required when sole_point_joints is non-empty")
        self.sole_point_offsets = (
            np.zeros((0, 4, 4))
            if n_sole == 0
            else np.broadcast_to(
                np.asarray(sole_point_offsets, dtype=float), (n_sole, 4, 4)
            ).copy()
        )
        self.sole_point_radius = max(0.0, float(sole_point_radius))
        self.sole_point_margin = float(sole_point_margin)
        if sole_point_max_rows is not None and int(sole_point_max_rows) < 1:
            raise ValueError(f"sole_point_max_rows must be >= 1, got {sole_point_max_rows}")
        self.sole_point_max_rows = (
            None if sole_point_max_rows is None else int(sole_point_max_rows)
        )

        # Sole points always get their own independent row budget (defaulting to all sole rows)
        # so dense stair-edge sole samples never evict or get evicted by body spheres / hand points.
        sole_total = ROWS_PER_SPHERE * n_sole
        if n_sole > 0:
            self._sole_keep = (
                None
                if (self.sole_point_max_rows is None or self.sole_point_max_rows >= sole_total)
                else self.sole_point_max_rows
            )
            sole_rows = sole_total if self._sole_keep is None else self._sole_keep
        else:
            self._sole_keep = None
            sole_rows = 0

        if n_p > 0 and self.point_max_rows is not None:
            sphere_total = ROWS_PER_SPHERE * n_s
            point_total = ROWS_PER_SPHERE * n_p
            self._sphere_keep = (
                None if (max_rows is None or max_rows >= sphere_total) else int(max_rows)
            )
            self._point_keep = None if self.point_max_rows >= point_total else self.point_max_rows
            s_rows = sphere_total if self._sphere_keep is None else self._sphere_keep
            p_rows = point_total if self._point_keep is None else self._point_keep
            self.max_rows = None
            self.num_rows = s_rows + p_rows + sole_rows
        elif n_s + n_p == 0:
            self._sphere_keep = None
            self._point_keep = None
            self.max_rows = None
            self.num_rows = sole_rows
            assert self.num_rows > 0
        else:
            self._sphere_keep = None
            self._point_keep = None
            self._set_num_rows(ROWS_PER_SPHERE * (n_s + n_p), max_rows)
            self.num_rows += sole_rows

    @staticmethod
    def _select_rows(h: Array, limit: int | None) -> Array:
        if limit is None or int(limit) >= int(h.shape[0]):
            return jnp.arange(h.shape[0])
        # Invariant 2: float32 top_k key avoids ~100x slower float64 full-sort on XLA CPU.
        return jax.lax.top_k(-h.astype(jnp.float32), int(limit))[1]

    def rows(self, q, ref):
        robot = self.robot
        joint_tfs = robot.joint_to_world_transforms(q)
        n_s = len(self.sphere_idxs)
        n_p = len(self.point_joints)
        n_sole = len(self.sole_point_joints)
        Jv, Jw = robot._joint_jacobians(joint_tfs)

        centres_parts = []
        if n_s > 0:
            centres_parts.append(robot._link_collision_positions(joint_tfs)[self.sphere_idxs])
        tfs_p = Jv_p = None
        if n_p > 0:
            pj = self.point_joints
            tfs_p, Jv_p, _ = offset_transforms_and_jacobians(
                joint_tfs[pj], Jv[pj], Jw[pj], self.point_offsets
            )
            centres_parts.append(tfs_p[:, :3, 3])
        tfs_sole = Jv_sole = None
        if n_sole > 0:
            sj = self.sole_point_joints
            tfs_sole, Jv_sole, _ = offset_transforms_and_jacobians(
                joint_tfs[sj], Jv[sj], Jw[sj], self.sole_point_offsets
            )
            centres_parts.append(tfs_sole[:, :3, 3])

        centres = (
            centres_parts[0]
            if len(centres_parts) == 1
            else jnp.concatenate(centres_parts, axis=0)
        )
        d, normals = column_distance_rows(ref[self.terrain_key], centres, self.window)

        dh_parts = []
        h_parts = []
        off = 0
        if n_s > 0 and n_p == 0:
            radii = self.radii[self.sphere_idxs]
            h_s = (d[off : off + n_s] - radii[:, None]).reshape(-1) - self.margin
            n_s_flat = normals[off : off + n_s].reshape(-1, 3)
            keep_s = self._select_rows(h_s, self.max_rows)
            spheres = jnp.asarray(self.sphere_idxs)[keep_s // ROWS_PER_SPHERE]
            J_s = robot._link_collision_jacobians(joint_tfs, Jv, Jw, spheres)
            dh_parts.append(jnp.einsum("ki,kij->kj", n_s_flat[keep_s], J_s))
            h_parts.append(h_s[keep_s])
            off += n_s
        elif n_s == 0 and n_p > 0:
            h_p = (d[off : off + n_p] - self.point_margin).reshape(-1)
            n_p_flat = normals[off : off + n_p].reshape(-1, 3)
            limit = self._point_keep if self.point_max_rows is not None else self.max_rows
            keep_p = self._select_rows(h_p, limit)
            J_p = Jv_p[keep_p // ROWS_PER_SPHERE]
            dh_parts.append(jnp.einsum("ki,kij->kj", n_p_flat[keep_p], J_p))
            h_parts.append(h_p[keep_p])
            off += n_p
        elif n_s > 0 and n_p > 0:
            radii = self.radii[self.sphere_idxs]
            h_s = (d[off : off + n_s] - radii[:, None]).reshape(-1) - self.margin
            n_s_flat = normals[off : off + n_s].reshape(-1, 3)
            off += n_s
            h_p = (d[off : off + n_p] - self.point_margin).reshape(-1)
            n_p_flat = normals[off : off + n_p].reshape(-1, 3)
            off += n_p
            if self.point_max_rows is not None:
                keep_s = self._select_rows(h_s, self._sphere_keep)
                keep_p = self._select_rows(h_p, self._point_keep)
                spheres = jnp.asarray(self.sphere_idxs)[keep_s // ROWS_PER_SPHERE]
                J_s = robot._link_collision_jacobians(joint_tfs, Jv, Jw, spheres)
                J_p = Jv_p[keep_p // ROWS_PER_SPHERE]
                dh_parts.append(jnp.einsum("ki,kij->kj", n_s_flat[keep_s], J_s))
                h_parts.append(h_s[keep_s])
                dh_parts.append(jnp.einsum("ki,kij->kj", n_p_flat[keep_p], J_p))
                h_parts.append(h_p[keep_p])
            else:
                h_sp = jnp.concatenate([h_s, h_p], axis=0)
                n_sp = jnp.concatenate([n_s_flat, n_p_flat], axis=0)
                keep = self._select_rows(h_sp, self.max_rows)
                item = keep // ROWS_PER_SPHERE
                is_sphere = item < n_s
                spheres = jnp.asarray(self.sphere_idxs)[jnp.minimum(item, n_s - 1)]
                J_s = robot._link_collision_jacobians(joint_tfs, Jv, Jw, spheres)
                J_p = Jv_p[jnp.clip(item - n_s, 0, n_p - 1)]
                J_sp = jnp.where(is_sphere[:, None, None], J_s, J_p)
                dh_parts.append(jnp.einsum("ki,kij->kj", n_sp[keep], J_sp))
                h_parts.append(h_sp[keep])

        if n_sole > 0:
            h_sole = (
                d[off : off + n_sole] - self.sole_point_radius - self.sole_point_margin
            ).reshape(-1)
            n_sole_flat = normals[off : off + n_sole].reshape(-1, 3)
            keep_sole = self._select_rows(h_sole, self._sole_keep)
            J_sole = Jv_sole[keep_sole // ROWS_PER_SPHERE]
            dh_parts.append(jnp.einsum("ki,kij->kj", n_sole_flat[keep_sole], J_sole))
            h_parts.append(h_sole[keep_sole])

        dh = dh_parts[0] if len(dh_parts) == 1 else jnp.concatenate(dh_parts, axis=0)
        h_out = h_parts[0] if len(h_parts) == 1 else jnp.concatenate(h_parts, axis=0)
        return -dh, self.gain * h_out


@jax.tree_util.register_static
class FootStickConstraint(InequalityConstraint):
    """Cap the horizontal speed of tracked points.

    For each tracked point ``p_k`` (a frame rigidly attached to a joint frame) and each of x, y:
    ``|d/dt p_k,xy| <= ref[stick_key][k]``, a per-point speed cap in m/s (shape ``(n,)``,
    non-negative) read every step.  A tiny cap pins a planted foot; a large one leaves it free.

    Rows are grouped per point in the order ``+Jx, +Jy, -Jx, -Jy`` (``num_rows = 4 * n``).
    """

    def __init__(
        self,
        robot,
        joints,
        offsets,
        gain: float,
        penalty: float = DEFAULT_PENALTY,
        stick_key: str = "foot_speed_cap",
    ):
        self.robot = robot
        self.joints = np.asarray(joints)
        n = len(self.joints)
        self.offsets = np.broadcast_to(np.asarray(offsets, dtype=float), (n, 4, 4)).copy()
        self.stick_key = stick_key
        self.num_rows = 4 * n
        assert self.num_rows > 0
        self.penalty = penalty
        # Not used by ``rows``: frax reads every term's gain to size the first-frame
        # convergence step.
        self.gain = float(gain)

    def rows(self, q, ref):
        robot = self.robot
        tfs = robot.joint_to_world_transforms(q)
        Jv, Jw = robot._joint_jacobians(tfs)
        tfs, Jv, Jw = tfs[self.joints], Jv[self.joints], Jw[self.joints]
        _, Jv, _ = offset_transforms_and_jacobians(tfs, Jv, Jw, self.offsets)
        Jxy = Jv[:, :2]  # (n, 2, nv)
        G = jnp.concatenate([Jxy, -Jxy], axis=1)  # (n, 4, nv): +Jx, +Jy, -Jx, -Jy
        cap = jnp.asarray(ref[self.stick_key])
        h = jnp.broadcast_to(cap[:, None], (cap.shape[0], 4))
        return G.reshape(self.num_rows, -1), h.reshape(self.num_rows)


def terrain_support_normal_at(
    grid: TerrainGrid,
    xy: NDArray[np.float64],
    *,
    radius_m: float = 0.08,
    height_band_m: float = 0.035,
    max_tilt_deg: float = 35.0,
) -> NDArray[np.float64]:
    """Estimate local upward terrain support normal ``(..., 3)`` at world XY positions.

    Fits a local plane strictly over grid cells within ``radius_m`` horizontally
    whose column height lies within ``height_band_m`` of the standing column
    height ``H(x, y)``.  This height-band filter excludes adjacent vertical stair
    risers/cliffs so flat stair treads always yield exact ``(0, 0, 1)``, while
    sloped ramps yield their true surface normal (clamped to ``max_tilt_deg``).
    """
    pts = np.asarray(xy, dtype=np.float64)
    batch = pts.shape[:-1]
    flat = pts.reshape(-1, 2)
    out = np.tile(np.array([0.0, 0.0, 1.0], dtype=np.float64), (len(flat), 1))
    if len(flat) == 0:
        return out.reshape(*batch, 3)

    nx, ny = grid.heights.shape
    dx = float(grid.dx)
    reach = max(1, int(np.ceil(float(radius_m) / dx)))
    rad2 = float(radius_m) ** 2 + 1e-12
    band = max(1e-4, float(height_band_m))
    max_slope = float(np.tan(np.deg2rad(float(max_tilt_deg))))

    i0, j0, on_grid = grid._nodes(flat)
    for k in range(len(flat)):
        if not on_grid[k]:
            continue
        ci, cj = int(i0[k]), int(j0[k])
        h0 = float(grid.heights[ci, cj])
        i_lo, i_hi = max(0, ci - reach), min(nx - 1, ci + reach)
        j_lo, j_hi = max(0, cj - reach), min(ny - 1, cj + reach)
        ii = np.arange(i_lo, i_hi + 1)
        jj = np.arange(j_lo, j_hi + 1)
        gx = grid.origin[0] + dx * ii[:, None]
        gy = grid.origin[1] + dx * jj[None, :]
        gz = grid.heights[i_lo : i_hi + 1, j_lo : j_hi + 1]
        ox_2d, oy_2d = np.broadcast_arrays(gx - flat[k, 0], gy - flat[k, 1])
        keep = (ox_2d * ox_2d + oy_2d * oy_2d <= rad2) & (np.abs(gz - h0) <= band)
        n_keep = int(keep.sum())
        if n_keep < 4:
            continue
        A = np.column_stack([ox_2d[keep], oy_2d[keep], np.ones(n_keep, dtype=np.float64)])
        b = gz[keep] - h0
        # Require non-collinear support cells in XY before trusting plane slope.
        if np.linalg.matrix_rank(A[:, :2], tol=1e-4) < 2:
            continue
        coef, *_ = np.linalg.lstsq(A, b, rcond=None)
        ax, ay = float(coef[0]), float(coef[1])
        if not (np.isfinite(ax) and np.isfinite(ay)):
            continue
        slope = float(np.hypot(ax, ay))
        if slope > max_slope and slope > 1e-12:
            scale = max_slope / slope
            ax *= scale
            ay *= scale
        n = np.array([-ax, -ay, 1.0], dtype=np.float64)
        out[k] = n / float(np.linalg.norm(n))

    return out.reshape(*batch, 3)


def _skew_batch(u: Array) -> Array:
    """Batch skew-symmetric matrices ``(F, 3, 3)`` for ``u (F, 3)``."""
    z = jnp.zeros_like(u[:, 0])
    r0 = jnp.stack([z, -u[:, 2], u[:, 1]], axis=-1)
    r1 = jnp.stack([u[:, 2], z, -u[:, 0]], axis=-1)
    r2 = jnp.stack([-u[:, 1], u[:, 0], z], axis=-1)
    return jnp.stack([r0, r1, r2], axis=-2)


@jax.tree_util.register_static
class SoleTerrainNormalTask(Task):
    """Soft stance-phase sole-normal alignment to the local terrain normal.

    Aligns each foot's rest-upward unit axis ``u_f = R_foot @ local_up_f`` with
    the target terrain normal ``ref[normal_key][f]`` (unit vector) during stance,
    weighted by ``weight * sqrt(max(ref[weight_key][f], 0))``.

    The velocity Jacobian ``du_f/dt = -[u_f]_x J_w v`` has strictly zero torque
    about the normal axis ``u_f``, so foot yaw heading is left completely free.
    """

    def __init__(
        self,
        robot,
        foot_joints,
        local_ups,
        *,
        gain: float = 10.0,
        weight: float = 0.5,
        normal_key: str = "sole_target_normal",
        weight_key: str = "sole_normal_w",
    ):
        self.robot = robot
        self.foot_joints = np.asarray(foot_joints, dtype=int).reshape(-1)
        self.n_feet = int(len(self.foot_joints))
        if self.n_feet == 0:
            raise ValueError("SoleTerrainNormalTask requires at least one foot joint")
        ups = np.asarray(local_ups, dtype=np.float64).reshape(self.n_feet, 3)
        norms = np.linalg.norm(ups, axis=-1, keepdims=True)
        self.local_ups = np.where(norms > 1e-12, ups / np.maximum(norms, 1e-12), [0.0, 0.0, 1.0])
        self.gain = float(gain)
        self.weight = float(weight)
        self.normal_key = str(normal_key)
        self.weight_key = str(weight_key)
        self.num_rows = 3 * self.n_feet

    def linearize(self, q, ref):
        tfs = self.robot.joint_to_world_transforms(q)
        _, Jw = self.robot._joint_jacobians(tfs)
        tfs_f = tfs[self.foot_joints]
        Jw_f = Jw[self.foot_joints]  # (F, 3, nv)
        ups = jnp.asarray(self.local_ups, dtype=q.dtype)
        u = jnp.einsum("fij,fj->fi", tfs_f[:, :3, :3], ups)  # (F, 3)

        n_des = jnp.asarray(ref[self.normal_key], dtype=q.dtype)
        n_norm = _safe_norm(jnp.sum(n_des * n_des, axis=-1))[:, None]
        n_des = jnp.where(n_norm > 1e-12, n_des / jnp.where(n_norm > 1e-12, n_norm, 1.0), u)

        # du/dt = -(u x J_w) v = -skew(u) @ J_w v
        J_u = -jnp.einsum("fab,fbv->fav", _skew_batch(u), Jw_f)  # (F, 3, nv)

        # Geodesic tangent rate on S^2 from u toward n_des (gain*(n_des - u) for small angles).
        dot = jnp.clip(jnp.sum(u * n_des, axis=-1), -1.0, 1.0)
        proj = n_des - dot[:, None] * u
        p_norm = _safe_norm(jnp.sum(proj * proj, axis=-1))
        theta = jnp.arccos(jnp.clip(dot, -1.0 + 1e-12, 1.0 - 1e-12))
        scale = jnp.where(p_norm > 1e-7, theta / jnp.where(p_norm > 1e-7, p_norm, 1.0), 1.0)
        v_des = self.gain * scale[:, None] * proj  # (F, 3)

        w_in = jnp.asarray(ref[self.weight_key], dtype=q.dtype).reshape(self.n_feet)
        w_f = self.weight * jnp.sqrt(jnp.maximum(w_in, 0.0))
        ws = jnp.repeat(w_f, 3)
        return J_u.reshape(self.num_rows, -1), v_des.reshape(self.num_rows), ws
