"""FRAX terrain building blocks: column grid, distance rows, terrain and foot-stick constraints."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("frax")
pytest.importorskip("elastiqp")

# isort: off
from frax_toy_robot import write_toy_robot  # noqa: E402

from hhtools.retarget.frax_backend.terrain import (  # noqa: E402  (configures JAX before it loads)
    ROWS_PER_SPHERE,
    FootStickConstraint,
    TerrainConstraint,
    TerrainGrid,
    build_terrain_grid,
    column_distance_rows,
)
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from frax.ik import DiffIKSolver, FloorConstraint, FrameTask, JointLimits  # noqa: E402

from hhtools.retarget.frax_backend.collision import collision_spec_for_robot  # noqa: E402
from hhtools.retarget.frax_backend.model import build_frax_robot_model  # noqa: E402

# isort: on

DT = 0.02
STAND_Z = 0.86  # root height that puts the toy robot's soles on z = 0


@pytest.fixture(scope="module")
def model(tmp_path_factory):
    toy = write_toy_robot(tmp_path_factory.mktemp("robots") / "toy")
    return build_frax_robot_model(toy, collision=collision_spec_for_robot(toy))


def _stand_q(model) -> np.ndarray:
    q = np.array(model.robot.default_configuration, dtype=np.float64)
    q[2] = STAND_Z
    return q


def _grid(heights, origin=(0.0, 0.0), dx=0.1, floor_z=0.0) -> TerrainGrid:
    return TerrainGrid(np.asarray(heights, float), np.asarray(origin, float), dx, floor_z)


# --- build_terrain_grid -------------------------------------------------------------------


def test_build_grid_pads_buckets_and_clamps_to_floor() -> None:
    hf = np.full((5, 7), 0.3)
    hf[0, 0] = -1.0  # below the floor plane
    hf[1, 1] = np.nan
    hf[2, 2] = np.inf
    grid = build_terrain_grid(hf, (1.0, -2.0), 0.05, floor_z=0.1, pad_cells=2, shape_bucket=16)
    assert grid.heights.shape == (16, 16)
    np.testing.assert_allclose(grid.origin, [1.0 - 0.1, -2.0 - 0.1])
    assert grid.dx == 0.05 and grid.floor_z == 0.1
    inner = grid.heights[2:7, 2:9]
    assert inner[0, 0] == 0.1 and inner[1, 1] == 0.1 and inner[2, 2] == 0.1
    assert inner[3, 3] == 0.3
    mask = np.ones(grid.heights.shape, bool)
    mask[2:7, 2:9] = False
    assert np.all(grid.heights[mask] == 0.1)  # padding, bucketing remainder
    assert grid.heights.dtype == np.float64

    plain = build_terrain_grid(hf, (0.0, 0.0), 0.05, pad_cells=1, shape_bucket=1)
    assert plain.heights.shape == (7, 9)
    exact = build_terrain_grid(np.zeros((30, 30)), (0.0, 0.0), 0.1, pad_cells=1, shape_bucket=32)
    assert exact.heights.shape == (32, 32)
    ref = grid.as_ref()
    assert (
        set(ref) == {"heights", "origin", "inv_dx", "floor_z"}
        and ref["floor_z"] == 0.1
        and ref["inv_dx"] == pytest.approx(20.0)
    )


def test_default_floor_never_cuts_into_the_terrain() -> None:
    # Retarget scenes put z = 0 at the source's lowest ankle, above the floor it stands on.
    hf = np.array([[-0.04, -0.04], [0.3, np.nan]])
    grid = build_terrain_grid(hf, (0.0, 0.0), 0.1, pad_cells=1, shape_bucket=1)
    assert grid.floor_z == pytest.approx(-0.04)
    np.testing.assert_allclose(grid.heights[1:3, 1:3], [[-0.04, -0.04], [0.3, -0.04]])
    assert np.all(grid.heights[0] == -0.04)  # padding is floor
    above = build_terrain_grid(np.full((2, 2), 0.2), (0.0, 0.0), 0.1, shape_bucket=1)
    assert above.floor_z == 0.0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"hf": np.zeros(4), "dx": 0.1},
        {"hf": np.zeros((2, 2, 2)), "dx": 0.1},
        {"hf": np.zeros((3, 3)), "dx": 0.0},
        {"hf": np.zeros((3, 3)), "dx": -0.1},
        {"hf": np.zeros((0, 3)), "dx": 0.1},
        {"hf": np.zeros((3, 3)), "dx": 0.1, "pad_cells": 0},
    ],
)
def test_build_grid_rejects_bad_input(kwargs) -> None:
    with pytest.raises(ValueError):
        build_terrain_grid(
            kwargs["hf"], (0.0, 0.0), kwargs["dx"], pad_cells=kwargs.get("pad_cells", 2)
        )


# --- column distance ----------------------------------------------------------------------


def _rows(grid: TerrainGrid, pts, window=20):
    out = column_distance_rows(grid.as_ref(), jnp.asarray(pts, dtype=jnp.float64), window)
    return tuple(np.asarray(x) for x in out)


def _box(top=0.6, n=24, lo=8, hi=16, dx=0.05) -> TerrainGrid:
    """Box of columns ``lo..hi-1`` (both axes) on a grid with the origin at 0."""
    hf = np.zeros((n, n))
    hf[lo:hi, lo:hi] = top
    return _grid(hf, origin=(0.0, 0.0), dx=dx)


def test_column_height_at_is_the_containing_column() -> None:
    grid = _grid([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], origin=(1.0, 2.0), dx=0.1, floor_z=-0.2)
    xy = np.array([[1.0, 2.0], [1.04, 2.14], [1.06, 2.2], [0.96, 1.96], [0.94, 2.0], [1.0, 2.26]])
    np.testing.assert_allclose(grid.column_height_at(xy), [0.1, 0.2, 0.6, 0.1, -0.2, -0.2])


def _random_terrain(seed: int, n=9) -> TerrainGrid:
    rng = np.random.default_rng(seed)
    return _grid(rng.choice([0.0, 0.1, 0.3, 0.6], (n, n)), origin=(0.0, 0.0), dx=0.05)


def _random_points(grid: TerrainGrid, count: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    lo = grid.origin - 0.1
    hi = grid.origin + grid.dx * np.asarray(grid.heights.shape) + 0.1
    xy = rng.uniform(lo, hi, (count, 2))
    return np.column_stack([xy, rng.uniform(0.0, 0.8, count)])


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_rows_match_the_brute_force_distance(seed) -> None:
    grid = _random_terrain(seed)
    pts = _random_points(grid, 400, seed)
    d, _ = _rows(grid, pts)
    assert d.shape == (400, ROWS_PER_SPHERE)
    sd = grid.signed_distance(pts)
    inside = sd < 0.0
    assert inside.any() and (~inside).any()
    np.testing.assert_allclose(d.min(axis=1), sd, atol=1e-12)
    np.testing.assert_allclose(d[inside, 0], sd[inside], atol=1e-12)
    assert (d[inside, 1:] == 1e3).all()


@pytest.mark.parametrize("seed", [0, 1])
def test_row_directions_are_the_gradients_of_their_distances(seed) -> None:
    grid = _random_terrain(seed)
    pts = _random_points(grid, 300, seed + 10)
    d0, normals = _rows(grid, pts)
    eps, wide = 1e-6, 1e-3
    axes = np.eye(3)

    def slope(step):
        return np.stack(
            [(_rows(grid, pts + step * a)[0] - _rows(grid, pts - step * a)[0]) / (2 * step)
             for a in axes],
            axis=-1,
        )  # (n, rows, 3)  # fmt: skip

    fd, lin = slope(eps), slope(wide)
    # Skip kinks: a smooth distance has the same slope at 1 um and 1 mm.
    smooth = (np.abs(fd - lin).max(axis=-1) < 1e-6) & (d0 < 1e2)
    # Later obstacle rows switch columns under small moves, so fewer of their points are smooth.
    assert smooth[:, 0].sum() > 60 and smooth[:, 1].sum() > 15 and smooth[:, 2:].sum() > 15
    for row in range(ROWS_PER_SPHERE):
        np.testing.assert_allclose(fd[smooth[:, row], row], normals[smooth[:, row], row], atol=1e-6)


def test_hand_checked_box_cases() -> None:
    grid = _box()  # columns at x, y = 0.4 .. 0.75 (centres), faces at 0.375 and 0.775
    face = 0.375
    pts = np.array(
        [
            [0.55, 0.55, 0.9],  # above the top
            [0.3, 0.55, 0.3],  # beside the wall, below the top
            [0.3, 0.55, 0.9],  # beside the wall, above the top height
            [0.33, 0.33, 0.7],  # above and beside the edge (diagonal)
            [0.395, 0.55, 0.3],  # inside, 2 cm from the face
            [0.575, 0.575, 0.55],  # inside, far from faces, 5 cm under the top
            [5.0, 5.0, 0.4],  # far outside the grid
        ]
    )
    d, n = _rows(grid, pts, window=4)
    support, plus_x = 0, 1
    assert d[0, support] == pytest.approx(0.3) and np.allclose(n[0, support], [0, 0, 1])
    assert (d[0, 1:] == 1e3).all()  # nothing on the box top is higher than it
    assert d[1, support] == pytest.approx(0.3) and np.allclose(n[1, support], [0, 0, 1])
    assert d[1, plus_x] == pytest.approx(face - 0.3) and np.allclose(n[1, plus_x], [-1, 0, 0])
    assert d[2, plus_x] == pytest.approx(np.hypot(face - 0.3, 0.3))
    np.testing.assert_allclose(n[2, plus_x] * d[2, plus_x], [-(face - 0.3), 0, 0.3], atol=1e-12)
    assert d[3, plus_x] == pytest.approx(np.sqrt(2 * (face - 0.33) ** 2 + 0.1**2))
    np.testing.assert_allclose(
        n[3, plus_x] * d[3, plus_x], [-(face - 0.33), -(face - 0.33), 0.1], atol=1e-12
    )
    assert d[4, support] == pytest.approx(-(0.395 - face)) and np.allclose(
        n[4, support], [-1, 0, 0]
    )
    assert (d[4, 1:] == 1e3).all() and not n[4, 1:].any()
    assert d[5, support] == pytest.approx(-0.05) and np.allclose(n[5, support], [0, 0, 1])
    assert d[6, support] == pytest.approx(0.4) and np.allclose(n[6, support], [0, 0, 1])
    assert (d[6, 1:] == 1e3).all() and not n[6, 1:].any()
    np.testing.assert_allclose(d.min(axis=1), grid.signed_distance(pts), atol=1e-12)


def test_distance_is_continuous_along_a_path_over_the_wall() -> None:
    grid = _box()
    a, b = np.array([0.2, 0.55, 0.3]), np.array([0.6, 0.55, 1.3])  # beside, over the edge, on top
    steps = 2000
    path = a + (b - a) * np.linspace(0.0, 1.0, steps)[:, None]
    rows, _ = _rows(grid, path)
    d = rows.min(axis=1)
    length = np.linalg.norm(b - a) / (steps - 1)
    assert d.min() > 0.0
    assert np.abs(np.diff(d)).max() <= length + 1e-12
    # The support row alone jumps where the box starts: that is what the sector rows are for.
    assert np.abs(np.diff(rows[:, 0])).max() > 5 * length


def test_rows_are_finite_on_boundaries_column_tops_and_far_away() -> None:
    grid = _random_terrain(5, n=7)
    dx = grid.dx
    rng = np.random.default_rng(0)
    nodes = grid.origin + dx * rng.integers(0, 7, (60, 2))
    xy_edge = nodes + dx * rng.choice([-0.5, 0.0, 0.5], (60, 2))  # on boundaries and centres
    z_top = grid.column_height_at(xy_edge)
    pts = np.concatenate(
        [
            np.column_stack([xy_edge, z_top]),
            np.column_stack([xy_edge, np.zeros(60)]),
            np.column_stack([xy_edge, rng.uniform(0, 1, 60)]),
            rng.uniform(-50, 50, (60, 3)),
            np.array([[1e6, -1e6, 0.0], [0.0, 0.0, 0.0], [-0.025, -0.025, 0.0]]),
        ]
    )
    for window in (1, 3, 30):
        for out in _rows(grid, pts, window):
            assert np.isfinite(out).all()
    grads = jax.vmap(jax.jacfwd(lambda p: column_distance_rows(grid.as_ref(), p[None], 3)[0]))(
        jnp.asarray(pts)
    )
    assert np.isfinite(np.asarray(grads)).all()


def test_window_limits_how_far_walls_are_seen() -> None:
    grid = _box()
    p = np.array([[0.375 - 0.3, 0.55, 0.3]])
    assert _rows(grid, p, window=2)[0][0, 1] == 1e3  # wall 6 columns away
    assert _rows(grid, p, window=8)[0][0, 1] == pytest.approx(0.3)


# Counterexamples from review: exactly representable faces and points (dx = 1/8).
_DX8 = 1 / 8


def _grid8(hf) -> TerrainGrid:
    return build_terrain_grid(hf, (0.0, 0.0), _DX8, shape_bucket=1)


@pytest.mark.parametrize("layout", ["corridor", "at_top", "above_top"])
def test_every_reachable_obstacle_has_a_row(layout) -> None:
    # One nearest-feature row missed the far wall of a corridor, and a low step beside a
    # sphere resting on the floor (the floor column underneath was nearer).
    hf = np.zeros((6, 5))
    r = 1 / 64
    if layout == "corridor":
        hf[[1, 3], :] = 0.5
        p = np.array([2 * _DX8 - 1 / 32, 2 * _DX8, 1 / 16])
    else:
        hf[3, :] = 1 / 32
        p = np.array([2 * _DX8, 2 * _DX8, 1 / 32 + (1 / 256 if layout == "above_top" else 0)])
    grid = _grid8(hf)
    end = p.copy()
    end[0] = 3 * _DX8 - _DX8 / 2 + r  # the centre finishes over or in the obstacle
    assert grid.signed_distance(p) > r > grid.signed_distance(end)
    d, n = _rows(grid, p[None], window=3)
    active = d[0] < 100
    # A pure translation (exact Jacobian, gain * dt = 1) must violate at least one row.
    assert (d[0, active] - r + n[0, active] @ (end - p)).min() < 0


@pytest.mark.parametrize("wall_i", [0, 1])
def test_point_on_a_shared_face(wall_i) -> None:
    hf = np.zeros((4, 4))
    hf[wall_i, 1] = 0.5
    d, n = _rows(_grid8(hf), np.array([[_DX8 / 2, _DX8, 1 / 32]]), window=3)
    k = int(np.argmin(d[0]))
    assert d[0, k] == pytest.approx(0, abs=1e-12)
    np.testing.assert_allclose(n[0, k], [1 if wall_i == 0 else -1, 0, 0])


def test_point_a_hair_outside_a_face_gets_a_unit_direction() -> None:
    hf = np.zeros((4, 4))
    hf[1, 1] = 0.5
    d, n = _rows(_grid8(hf), np.array([[_DX8 / 2 - 2**-40, _DX8, 1 / 32]]), window=3)
    assert 0 < d[0, 1] < 1e-9
    np.testing.assert_allclose(n[0, 1], [-1, 0, 0], atol=1e-12)


def test_inside_exit_can_be_diagonal_onto_a_lower_terrace() -> None:
    hf = np.full((4, 4), 1 / 4)
    hf[1, 1] = 3 / 4
    grid = _grid8(hf)
    e = 1 / 64
    p = np.array(
        [[_DX8 + _DX8 / 2 - e, _DX8, 1 / 4 - e]]
    )  # inside the tall column, below the terrace
    assert grid.signed_distance(p)[0] == pytest.approx(-np.hypot(e, e))
    d, n = _rows(grid, p, window=3)
    assert d[0, 0] == pytest.approx(-np.hypot(e, e))
    np.testing.assert_allclose(n[0, 0], [1 / np.sqrt(2), 0, 1 / np.sqrt(2)], atol=1e-12)


_DX16 = 1 / 16


def _rows16(hf, p, origin=(0.0, 0.0)):
    grid = build_terrain_grid(hf, origin, _DX16, shape_bucket=1)
    d, n = column_distance_rows(grid.as_ref(), jnp.asarray(p, dtype=jnp.float64)[None], 4)
    return grid, np.asarray(d)[0], np.asarray(n)[0]


@pytest.mark.parametrize("x0", [0.0, -_DX16 / 8], ids=["diagonal", "x-major"])
def test_second_post_in_the_same_direction_band_has_a_row(x0) -> None:
    # Moving tangentially to the nearer post's row into a farther post: four sector rows kept
    # only the nearer one, so no row forbade the step.
    hf = np.zeros((9, 9))
    hf[5, 5] = hf[6, 2] = 0.5
    p = np.array([x0, 0.0, _DX16])
    end = np.array([2 * _DX16, -2 * _DX16, _DX16])
    r = _DX16 / 4
    grid, d, n = _rows16(hf, p, origin=(-4 * _DX16, -4 * _DX16))
    assert grid.signed_distance(p) > r and grid.signed_distance(end) < 0.0
    active = d < 100
    assert (d[active] - r + n[active] @ (end - p)).min() < 0.0


@pytest.mark.parametrize("own_high", [True, False])
def test_stepping_out_normal_to_a_wall_at_a_grid_seam_is_allowed(own_high) -> None:
    # On the seam of a straight wall the touching columns used to get axis directions along
    # the wall, which forbade the step that clears it.
    hf = np.zeros((7, 7))
    if own_high:
        hf[:, :3] = 0.5
        outward = np.array([0.0, 1.0, 0.0])
    else:
        hf[:, 3] = 0.5
        outward = np.array([0.0, -1.0, 0.0])
    p = np.array([2.5 * _DX16, 2.5 * _DX16, 0.25])
    r = _DX16 / 8
    delta = 2 * r * outward
    grid, d, n = _rows16(hf, p)
    assert grid.signed_distance(p) == 0.0
    assert grid.signed_distance(p + delta) == pytest.approx(2 * r)
    active = d < 100
    assert (d[active] - r + n[active] @ delta).min() >= -1e-12


@pytest.mark.parametrize("layout", ["opposite-below-centre", "same-xy-band"])
def test_two_reachable_posts_with_free_slots_both_get_rows(layout) -> None:
    # The 30 degree filter only prioritises: with slots free, a post in a similar direction (here
    # the opposite side of the sphere, or the same horizontal band) is still given a row.
    hf = np.zeros((9, 9))
    if layout == "opposite-below-centre":
        hf[[3, 5], 4] = _DX16  # two posts at x = -1 and +1 cells, tops below the centre
        p = _DX16 * np.array([-1 / 32, 0.0, 3.0])  # left one strictly nearer
        end = _DX16 * np.array([1.0, 0.0, 15 / 16])  # inside the right post
        r = _DX16 / 4
    else:
        hf[7, [3, 5]] = 8 * _DX16
        p = _DX16 * np.array([0.0, -1 / 16, 1.0])  # the lower-y post is strictly nearer
        end = _DX16 * np.array([21 / 8, 1.0, 1.0])
        r = _DX16 / 8
    grid, d, n = _rows16(hf, p, origin=(-4 * _DX16, -4 * _DX16))
    assert grid.signed_distance(p) > r and grid.signed_distance(end) < 0.0
    active = d < 100
    assert (d[active] - r + n[active] @ (end - p)).min() < 0.0


def test_parallel_duplicate_rows_are_skipped_but_other_columns_fill_slots() -> None:
    # Three posts in a row along x: the middle and far ones have the same normal as the nearest
    # only if exactly parallel; here the far post keeps a row but is not duplicated.
    hf = np.zeros((9, 9))
    hf[5, 4] = hf[6, 4] = 0.5  # a wall two cells deep: same face normal, farther distance
    grid, d, n = _rows16(hf, np.array([0.0, 0.0, _DX16]), origin=(-4 * _DX16, -4 * _DX16))
    active = np.flatnonzero(d < 100)
    assert len(active) == 2  # the face of the first column, plus its upper edge at the second
    normals = n[active]
    assert not np.allclose(normals[0], normals[1], atol=1e-9)


def test_inside_a_straight_wall_on_a_seam_exits_along_the_face_normal() -> None:
    # Centre inside a wall spanning several cells, on the seam of two free cells: the exit is
    # the face normal, whichever free cell argmin picks (it used to be a diagonal, so a slide
    # along the wall satisfied the row while staying inside).  Obstacle rows at exactly zero
    # distance on a seam stay conservative, which is not tested for tightness.
    hf = np.zeros((7, 7))
    hf[:, :3] = 0.5
    p = np.array([1.5 * _DX16, 2.5 * _DX16, 0.25])  # inside cell (2, 2); free (1, 3) and (2, 3)
    r = _DX16 / 8
    delta = np.array([-2 * r, 0.0, 0.0])  # slides along the wall face
    grid, d, n = _rows16(hf, p)
    assert grid.signed_distance(p) == 0.0
    assert grid.signed_distance(p + delta) - r < 0.0  # still on the wall: overlapping by r
    np.testing.assert_allclose(n[0], [0.0, 1.0, 0.0], atol=1e-12)
    assert (d[0] - r + n[0] @ delta) < 0.0


def test_a_hair_outside_a_corner_keeps_the_diagonal_direction() -> None:
    hf = np.zeros((5, 5))
    hf[2, 2] = 0.5
    e = 2.0**-40
    _, d, n = _rows16(hf, np.array([1.5 * _DX16 - e, 1.5 * _DX16 - e, 0.25]))
    k = int(np.argmin(d))
    assert d[k] == pytest.approx(np.sqrt(2) * e, rel=1e-10, abs=0.0)
    np.testing.assert_allclose(n[k], np.array([-1.0, -1.0, 0.0]) / np.sqrt(2), atol=1e-12)


def test_vertical_clearance_beside_a_box_and_at_tangency() -> None:
    # Exactly representable geometry (dx = 1/64): a 10 cm box with its face at x = 19.5 / 64.
    dx = 1 / 64
    hf = np.zeros((40, 40))
    hf[20:, :] = 0.10
    grid = build_terrain_grid(hf, (0.0, 0.0), dx, shape_bucket=1)
    face, r = 19.5 * dx, 2 * dx  # r: a sphere radius plus the snap margin
    # Closer than r to the face, the sphere catches the box's top edge on the way down.
    near = np.array([[face - 1.5 * dx, 0.3, 0.20]])
    expected = 0.20 - (0.10 + np.sqrt(r**2 - (1.5 * dx) ** 2))
    assert grid.vertical_clearance(near, r)[0] == pytest.approx(expected, abs=1e-12)
    # Exactly r from the face it touches the edge too, rather than dropping to the floor.
    tangent = np.array([[face - r, 0.3, 0.20]])
    assert grid.vertical_clearance(tangent, r)[0] == pytest.approx(0.20 - 0.10, abs=1e-12)


def test_vertical_clearance_when_already_tangent_to_a_side_is_zero() -> None:
    # Touching a box's side below its top is contact, not an overlap of (z - top).
    dx = 1 / 16
    hf = np.zeros((7, 7))
    hf[3:, :] = 4 * dx
    grid = build_terrain_grid(hf, (0.0, 0.0), dx, shape_bucket=1)
    r = dx / 2
    p = dx * np.array([2.0, 2.0, 2.0])  # face at x = 2.5 dx: tangent, centre below the top
    assert grid.vertical_clearance(p, r) == 0.0
    # A genuine overlap keeps its negative clearance.
    assert grid.vertical_clearance(p + dx * np.array([0.25, 0.0, 0.0]), r) < 0.0


def test_vertical_clearance_matches_lowering_until_contact() -> None:
    grid = _random_terrain(3)
    rng = np.random.default_rng(4)
    pts = _random_points(grid, 300, 7)
    pts[:, 2] += 0.4
    radii = rng.uniform(0.01, 0.12, len(pts))
    clearance = grid.vertical_clearance(pts, radii)
    free = grid.signed_distance(pts) > radii
    assert free.sum() > 100
    # Lowering by the clearance makes contact; lowering by 1 mm less does not.
    at = pts[free] - np.c_[np.zeros((free.sum(), 2)), clearance[free]]
    before = pts[free] - np.c_[np.zeros((free.sum(), 2)), clearance[free] - 1e-3]
    np.testing.assert_allclose(grid.signed_distance(at), radii[free], atol=1e-9)
    assert (grid.signed_distance(before) > radii[free]).all()
    assert (clearance[~free] <= 1e-12).all()


# --- TerrainConstraint --------------------------------------------------------------------


@pytest.mark.parametrize("max_rows", [None, 12])
def test_terrain_constraint_equals_floor_constraint_on_flat_grid(model, max_rows) -> None:
    robot = model.robot
    idxs = np.asarray(model.floor_sphere_idxs)
    n = len(idxs)
    opts = {"sphere_idxs": idxs, "gain": 40.0, "margin": 0.003}
    floor = FloorConstraint(robot, max_rows=max_rows, **opts)
    terrain = TerrainConstraint(robot, max_rows=max_rows, **opts)
    assert terrain.num_rows == (ROWS_PER_SPHERE * n if max_rows is None else max_rows)
    ref = {"terrain": build_terrain_grid(np.zeros((40, 40)), (-1.0, -1.0), 0.05).as_ref()}
    rng = np.random.default_rng(1)
    for _ in range(3):
        q = _stand_q(model)
        q[7:] = np.clip(q[7:] + rng.uniform(-0.3, 0.3, q[7:].shape), 0.0, 1.2)
        q[2] = rng.uniform(0.7, 1.0)
        G0, h0 = (np.asarray(x) for x in floor.rows(jnp.asarray(q), ref))
        G1, h1 = (np.asarray(x) for x in terrain.rows(jnp.asarray(q), ref))
        active = h1 < 100.0  # the sector rows are inactive on a flat grid
        assert active.sum() == floor.num_rows  # kept rows are the same support rows
        np.testing.assert_array_equal(G1[~active], 0.0)
        order0, order1 = np.lexsort(np.c_[G0, h0].T), np.lexsort(np.c_[G1[active], h1[active]].T)
        np.testing.assert_allclose(G1[active][order1], G0[order0], atol=1e-12)
        np.testing.assert_allclose(h1[active][order1], h0[order0], atol=1e-12)


def _step_grid(top: float, face: float, dx: float = 0.02) -> TerrainGrid:
    """Terrain with a full-width block of height ``top`` whose x = ``face`` side is the wall."""
    n = 125
    hf = np.zeros((n, n))
    hf[round((face + 1.0) / dx + 0.5) :, :] = top  # columns whose footprint lies beyond ``face``
    return _grid(hf, origin=(-1.0, -1.0), dx=dx)


def _run(solver, q0, ref, steps, pos=None, substeps=1):
    """Scan ``steps`` frames of ``substeps`` solver steps; ``pos`` overrides ref["pos"]."""

    @jax.jit
    def scan(q0, pos):
        def body(state, p):
            r = {**ref, **({} if p is None else {"pos": p})}
            for _ in range(substeps):
                state, _, info = solver.step(state, r, DT)
            return state, (state.q, info.qp_converged)

        return jax.lax.scan(body, solver.init(q0), pos, length=steps)[1]

    qs, converged = scan(jnp.asarray(q0), pos)
    return np.asarray(qs), np.asarray(converged)


def _sphere_world(robot, qs):
    idx = np.arange(len(np.asarray(robot.flat_collision_radii)))
    return np.stack(
        [np.asarray(robot._link_collision_positions(robot.joint_to_world_transforms(q)))[idx]
         for q in jnp.asarray(qs)]
    )  # fmt: skip


def _sole_spheres(model, side: str | None = None) -> np.ndarray:
    """Flat indices of the sole spheres; ``side="left"`` keeps those with y > 0 when standing."""
    sole = np.asarray(model.sole_sphere_idxs)
    if side is None:
        return sole
    y = _sphere_world(model.robot, _stand_q(model)[None])[0, sole, 1]
    return sole[y > 0] if side == "left" else sole[y < 0]


def _sole_clearance(model, grid, qs) -> np.ndarray:
    """(T, S) true signed distance of every sole sphere's surface to the column terrain."""
    sole = _sole_spheres(model)
    pos = _sphere_world(model.robot, qs)[:, sole]
    radii = np.asarray(model.robot.flat_collision_radii)[sole]
    return grid.signed_distance(pos) - radii


def _foot_rig(model, grid, window, q0, max_rows=32):
    """Drive the left ankle to ``ref["pos"]`` while holding the foot flat and the pelvis upright.

    The orientation tasks stand in for the rest of a retarget's targets.  With the foot position
    alone, the floating base may rotate freely and a foot jammed into a corner ends up wherever
    floating-point details take it: two CI runs of the same code disagreed.
    """
    robot = model.robot
    foot, _ = model.link_frame("left_foot_link")
    base = robot.nv_floating - 1
    tfs = np.asarray(robot.joint_to_world_transforms(jnp.asarray(q0)))
    tasks = [
        FrameTask(robot, [foot], gain_pos=1 / DT, pos_key="pos", rot_key=None),
        FrameTask(robot, [foot], gain_rot=1 / DT, pos_key=None, rot_key="foot_rmat"),
        FrameTask(robot, [base], gain_rot=1 / DT, pos_key=None, rot_key="base_rmat"),
    ]
    constraints = [
        JointLimits(robot, v_max=None, v_min=None, gain=1 / DT),
        TerrainConstraint(
            robot,
            np.asarray(model.floor_sphere_idxs),
            max_rows=max_rows,
            gain=1 / DT,
            window=window,
        ),
    ]
    solver = DiffIKSolver(robot, tasks, constraints, regularization=0.1)
    ref = {
        "terrain": grid.as_ref(),
        "foot_rmat": tfs[foot][None, :3, :3],
        "base_rmat": tfs[base][None, :3, :3],
    }
    return solver, foot, ref


def _ankle(robot, foot, q) -> np.ndarray:
    return np.asarray(robot.joint_to_world_transforms(jnp.asarray(q)))[foot][:3, 3]


def _path(a, b, steps):
    return a + (b - a) * np.linspace(0.0, 1.0, steps)[:, None]


@pytest.mark.parametrize("per_frame", [0.01, 0.1])
@pytest.mark.parametrize("substeps", [1, 2])
def test_foot_driven_into_a_tall_wall_does_not_penetrate(model, per_frame, substeps) -> None:
    grid = _step_grid(0.6, 0.35)
    q0 = _stand_q(model)
    solver, foot, ref = _foot_rig(model, grid, 8, q0)
    a0 = _ankle(model.robot, foot, q0)
    goal = a0 + np.array([0.3, 0.0, 0.0])  # the toe would end 25 cm inside the wall
    n = int(np.ceil(0.3 / per_frame))
    pos = np.concatenate([_path(a0, goal, n), np.tile(goal, (15, 1))])[:, None]
    qs, converged = _run(solver, q0, ref, len(pos), pos, substeps)
    clearance = _sole_clearance(model, grid, qs)
    assert converged.all() and np.isfinite(qs).all()
    assert clearance.min() > -0.002
    assert clearance[-1].min() < 0.02  # the foot did reach the wall


@pytest.mark.parametrize("substeps", [1, 2])
def test_foot_driven_into_a_low_step_is_held_at_the_face(model, substeps) -> None:
    grid = _step_grid(0.15, 0.35)
    q0 = _stand_q(model)
    solver, foot, ref = _foot_rig(model, grid, 8, q0)
    a0 = _ankle(model.robot, foot, q0)
    goal = a0 + np.array([0.3, 0.0, 0.0])
    pos = np.concatenate([_path(a0, goal, 15), np.tile(goal, (20, 1))])[:, None]
    qs, converged = _run(solver, q0, ref, len(pos), pos, substeps)
    clearance = _sole_clearance(model, grid, qs)
    left = _sole_spheres(model, "left")
    sole = _sphere_world(model.robot, qs[-1:])[0, left]
    radius = np.asarray(model.robot.flat_collision_radii)[left]
    assert converged.all()
    assert clearance.min() > -0.002
    assert (sole[:, 0] + radius).max() < 0.35 + 0.002  # stopped at the face
    assert (sole[:, 2] - radius).max() < 0.01  # flat on the floor, not on the step


@pytest.mark.parametrize("substeps", [1, 2])
def test_foot_lifted_above_a_step_gets_onto_it(model, substeps) -> None:
    top = 0.15
    grid = _step_grid(top, 0.35)
    q0 = _stand_q(model)
    solver, foot, ref = _foot_rig(model, grid, 8, q0)
    a0 = _ankle(model.robot, foot, q0)
    up = a0 + np.array([0.0, 0.0, top + 0.02])  # 2 cm clearance over the edge
    over = up + np.array([0.3, 0.0, 0.0])
    goal = over - np.array([0.0, 0.0, 0.02])  # sole back on the step top
    pos = np.concatenate(
        [_path(a0, up, 10), _path(up, over, 15), _path(over, goal, 5), np.tile(goal, (15, 1))]
    )[:, None]
    qs, converged = _run(solver, q0, ref, len(pos), pos, substeps)
    clearance = _sole_clearance(model, grid, qs)
    err = np.linalg.norm(_ankle(model.robot, foot, qs[-1]) - goal)
    assert converged.all()
    assert clearance.min() > -0.002
    assert err <= 0.01


@pytest.mark.parametrize("substeps", [1, 2])
def test_spheres_inside_a_wall_leave_sideways(model, substeps) -> None:
    face = 0.35
    grid = _step_grid(0.6, face)
    q0 = _stand_q(model)
    q0[0] = face - 0.13  # toe sphere centres 1 cm inside the face: surfaces 2 cm inside
    assert _sole_clearance(model, grid, q0[None]).min() == pytest.approx(-0.02)
    solver, foot, ref = _foot_rig(model, grid, 8, q0)
    pos = np.tile(_ankle(model.robot, foot, q0), (10, 1))[:, None]
    qs, converged = _run(solver, q0, ref, 10, pos, substeps)
    clearance = _sole_clearance(model, grid, qs)
    sole = _sphere_world(model.robot, qs)[:, _sole_spheres(model)]
    assert converged.all()
    assert clearance[1].min() > -0.002  # outside after two frames
    assert sole[:, :, 2].max() < 0.02  # left through the face, not up the 60 cm wall


def test_flat_terrain_rows_have_inactive_sectors(model) -> None:
    terrain = TerrainConstraint(model.robot, np.asarray(model.floor_sphere_idxs), window=3)
    n = len(model.floor_sphere_idxs)
    assert terrain.num_rows == ROWS_PER_SPHERE * n
    ref = {"terrain": build_terrain_grid(np.zeros((40, 40)), (-1.0, -1.0), 0.05).as_ref()}
    q = jnp.asarray(_stand_q(model))
    G, h = terrain.rows(q, ref)
    h = np.asarray(h)
    assert (h > 100).sum() == (ROWS_PER_SPHERE - 1) * n
    np.testing.assert_array_equal(np.asarray(G)[h > 100], 0.0)


# --- FootStickConstraint ------------------------------------------------------------------


def test_foot_stick_caps_horizontal_speed(model) -> None:
    robot = model.robot
    joints = [model.link_frame("left_foot_link")[0], model.link_frame("right_foot_link")[0]]
    offsets = np.tile(np.eye(4), (2, 1, 1))
    cap = 0.2
    task = FrameTask(robot, joints, gain_pos=1 / DT, pos_key="pos", rot_key=None, offsets=offsets)
    stick = FootStickConstraint(robot, joints, offsets, 1 / DT)
    assert stick.num_rows == 8
    assert stick.stick_key == "foot_speed_cap"
    q0 = jnp.asarray(_stand_q(model))
    feet0 = np.asarray(robot.joint_to_world_transforms(q0))[joints][:, :3, 3]
    target = feet0 + np.array([0.0, 0.1, 0.0])  # drag both feet 10 cm sideways

    G, h = stick.rows(q0, {"foot_speed_cap": jnp.array([cap, 1e3])})
    G, h = np.asarray(G), np.asarray(h)
    assert G.shape == (8, robot.nv) and np.abs(G).max() > 0.1
    np.testing.assert_array_equal(h[:4], cap)
    np.testing.assert_array_equal(h[4:], 1e3)
    np.testing.assert_allclose(G[:2], -G[2:4])  # +Jx, +Jy, -Jx, -Jy

    solver = DiffIKSolver(
        robot, [task], [JointLimits(robot, v_max=None, v_min=None, gain=1 / DT), stick],
        regularization=0.1,
    )  # fmt: skip
    pos = jnp.asarray(target)

    def feet(qs):
        return np.stack(
            [np.asarray(robot.joint_to_world_transforms(q))[joints][:, :3, 3] for q in qs]
        )

    # Per-point cap vector: only the capped point is constrained.
    ref = {"pos": pos, "foot_speed_cap": jnp.array([cap, 1e3])}
    qs, _ = _run(solver, np.asarray(q0), ref, 12)
    path = feet(jnp.asarray(np.vstack([np.asarray(q0)[None], qs])))
    step_xy = np.linalg.norm(np.diff(path[:, 0, :2], axis=0), axis=1)
    assert step_xy.max() <= cap * DT + 1e-4
    assert step_xy.sum() > 0.5 * cap * DT * 12  # the capped foot still creeps at the cap
    free = np.linalg.norm(path[-1, 1] - target[1])
    assert free < 0.01  # the uncapped foot reaches its target

    # Small cap on both: displacement per step stays within cap * dt.
    ref = {"pos": pos, "foot_speed_cap": jnp.full(2, cap)}
    qs, _ = _run(solver, np.asarray(q0), ref, 12)
    path = feet(jnp.asarray(np.vstack([np.asarray(q0)[None], qs])))
    step_xy = np.linalg.norm(np.diff(path[:, :, :2], axis=0), axis=-1)
    assert step_xy.max() <= cap * DT + 1e-4

    # Large cap: the points reach the target.
    qs, _ = _run(solver, np.asarray(q0), {"pos": pos, "foot_speed_cap": jnp.full(2, 1e3)}, 12)
    path = feet(jnp.asarray(qs))
    assert np.abs(path[-1] - target).max() < 0.01


def test_vertical_clearance_zero_radius_point_inside_column_is_negative() -> None:
    dx = 1 / 16
    hf = np.zeros((7, 7))
    hf[3:, :] = 0.25
    grid = build_terrain_grid(hf, (0.0, 0.0), dx, shape_bucket=1)
    inside = np.array([[4.0 * dx, 3.0 * dx, 0.20]])  # 5 cm below column top
    above = np.array([[4.0 * dx, 3.0 * dx, 0.30]])  # 5 cm above column top
    assert grid.vertical_clearance(inside, 0.0)[0] == pytest.approx(-0.05, abs=1e-12)
    assert grid.vertical_clearance(above, 0.0)[0] == pytest.approx(0.05, abs=1e-12)


def test_terrain_constraint_surface_points_keep_protruding_point_out_of_block(model) -> None:
    robot = model.robot
    q0 = _stand_q(model)
    foot_joint, _ = model.link_frame("left_foot_link")
    tfs0 = np.asarray(robot.joint_to_world_transforms(jnp.asarray(q0)))
    # A surface point extending 6 cm ahead of the foot joint (past the sole spheres).
    offset = np.eye(4)
    offset[:3, 3] = [0.06, 0.0, -0.02]
    pt0 = (tfs0[foot_joint] @ offset)[:3, 3]
    # Place a tall block wall right in front of the protruding point.
    wall_x = float(pt0[0] + 0.02)
    grid = _step_grid(top=0.5, face=wall_x, dx=0.02)
    base = robot.nv_floating - 1
    tasks = [
        FrameTask(robot, [foot_joint], gain_pos=1 / DT, pos_key="pos", rot_key=None),
        FrameTask(robot, [foot_joint], gain_rot=1 / DT, pos_key=None, rot_key="foot_rmat"),
        FrameTask(robot, [base], gain_rot=1 / DT, pos_key=None, rot_key="base_rmat"),
    ]
    # Points-only (n_s == 0) and spheres+points modes both work and keep the point clear.
    for sphere_idxs in (np.asarray(model.floor_sphere_idxs), np.asarray([], dtype=int)):
        tc = TerrainConstraint(
            robot,
            sphere_idxs=sphere_idxs,
            max_rows=32,
            gain=1 / DT,
            window=4,
            point_joints=[foot_joint],
            point_offsets=offset[None],
            point_margin=0.005,
        )
        solver = DiffIKSolver(
            robot,
            tasks,
            [JointLimits(robot, v_max=None, v_min=None, gain=1 / DT), tc],
            regularization=0.1,
        )
        ref = {
            "terrain": grid.as_ref(),
            "foot_rmat": tfs0[foot_joint][None, :3, :3],
            "base_rmat": tfs0[base][None, :3, :3],
        }
        # Drive foot 12 cm straight into the wall.
        ankle0 = tfs0[foot_joint, :3, 3]
        targets = _path(ankle0, ankle0 + np.array([0.12, 0.0, 0.0]), 15)[:, None, :]
        qs, conv = _run(solver, q0, ref, 15, pos=targets)
        assert conv.all()
        pts = np.stack(
            [
                (np.asarray(robot.joint_to_world_transforms(jnp.asarray(q)))[foot_joint] @ offset)[
                    :3, 3
                ]
                for q in qs
            ]
        )
        assert grid.signed_distance(pts).min() > 0.002


def test_terrain_constraint_point_max_rows_prevents_hand_starvation_of_feet(model) -> None:
    """Dense hand points pressing a terrain block must not evict foot sphere rows."""
    robot = model.robot
    q0 = _stand_q(model)
    foot_joint, _ = model.link_frame("left_foot_link")
    tfs0 = np.asarray(robot.joint_to_world_transforms(jnp.asarray(q0)))

    # Validate explicit error when point_offsets is omitted for non-empty point_joints.
    with pytest.raises(ValueError, match="point_offsets"):
        TerrainConstraint(robot, point_joints=[foot_joint])
    with pytest.raises(ValueError, match="point_max_rows"):
        TerrainConstraint(
            robot, point_joints=[foot_joint], point_offsets=np.eye(4)[None], point_max_rows=0
        )

    # Create 96 surface points (matching rp1's 6 wrist bodies x 16) attached to the torso
    # sitting flush on the floor/block (h ≈ 0) so they flood a shared 32-row budget.
    n_pts = 96
    torso_joint, _ = model.link_frame("torso")
    torso_z = float(tfs0[torso_joint, 2, 3])
    offsets = np.tile(np.eye(4), (n_pts, 1, 1))
    offsets[:, :3, 3] = np.c_[
        np.linspace(-0.02, 0.02, n_pts),
        np.zeros(n_pts),
        np.full(n_pts, -torso_z),  # world z = 0.0 (flush with floor -> h = 0.0!)
    ]
    base = robot.nv_floating - 1
    # Place the wall clearly ahead of the standing toe spheres so q0 starts strictly feasible.
    sole_x_max = float(
        _sphere_world(robot, q0[None])[0, _sole_spheres(model), 0].max()
        + np.asarray(robot.flat_collision_radii)[_sole_spheres(model)].max()
    )
    wall_x = sole_x_max + 0.05
    grid = _step_grid(top=0.5, face=wall_x, dx=0.02)
    assert _sole_clearance(model, grid, q0[None]).min() >= -1e-6

    tc_sep = TerrainConstraint(
        robot,
        sphere_idxs=np.asarray(model.floor_sphere_idxs),
        max_rows=32,
        gain=1 / DT,
        window=4,
        point_joints=[torso_joint] * n_pts,
        point_offsets=offsets,
        point_margin=0.0,
        point_max_rows=16,
    )
    assert tc_sep.num_rows == 32 + 16
    G, h = tc_sep.rows(jnp.asarray(q0), {"terrain": grid.as_ref()})
    assert G.shape == (48, robot.nv) and h.shape == (48,)

    # Drive the foot 15 cm straight into the wall; sole spheres still keep full clearance.
    tasks = [
        FrameTask(robot, [foot_joint], gain_pos=1 / DT, pos_key="pos", rot_key=None),
        FrameTask(robot, [foot_joint], gain_rot=1 / DT, pos_key=None, rot_key="foot_rmat"),
        FrameTask(robot, [base], gain_rot=1 / DT, pos_key=None, rot_key="base_rmat"),
    ]
    solver = DiffIKSolver(
        robot,
        tasks,
        [JointLimits(robot, v_max=None, v_min=None, gain=1 / DT), tc_sep],
        regularization=0.1,
    )
    ref = {
        "terrain": grid.as_ref(),
        "foot_rmat": tfs0[foot_joint][None, :3, :3],
        "base_rmat": tfs0[base][None, :3, :3],
    }
    ankle0 = tfs0[foot_joint, :3, 3]
    targets = _path(ankle0, ankle0 + np.array([0.15, 0.0, 0.0]), 15)[:, None, :]
    qs, conv = _run(solver, q0, ref, 15, pos=targets)
    assert conv.all()
    assert _sole_clearance(model, grid, qs).min() > -0.002

    # Contrast: with a shared 32-row budget (point_max_rows=None), the 96 zero-gap points
    # starve the foot wall rows and let the foot penetrate deep into the wall.
    tc_shared = TerrainConstraint(
        robot,
        sphere_idxs=np.asarray(model.floor_sphere_idxs),
        max_rows=32,
        gain=1 / DT,
        window=4,
        point_joints=[torso_joint] * n_pts,
        point_offsets=offsets,
        point_margin=0.0,
        point_max_rows=None,
    )
    solver_shared = DiffIKSolver(
        robot,
        tasks,
        [JointLimits(robot, v_max=None, v_min=None, gain=1 / DT), tc_shared],
        regularization=0.1,
    )
    qs_shared, _ = _run(solver_shared, q0, ref, 15, pos=targets)
    assert _sole_clearance(model, grid, qs_shared).min() < -0.02
