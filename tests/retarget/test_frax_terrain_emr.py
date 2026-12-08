"""Unit tests for Phase 3 stair-edge sole barrier, SoleTerrainNormalTask, and terrain NoSlip."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from hhtools.retarget.frax_backend.proxies import sample_sole_edge_points


def test_sample_sole_edge_points_spacing_and_radius_tangent() -> None:
    # Rectangular sole footprint: 20 cm long (X) x 8 cm wide (Y), bottom at z = -0.04.
    xs = np.linspace(-0.10, 0.10, 5)
    ys = np.linspace(-0.04, 0.04, 3)
    zs = np.array([-0.04, 0.02])
    verts = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1).reshape(-1, 3)

    radius = 0.002
    pts = sample_sole_edge_points(verts, max_spacing=0.025, radius=radius, max_points=64)
    assert len(pts) >= 16
    # Sphere centers sit at z_min + radius so sphere bottom is exactly tangent to z_min = -0.04.
    assert np.allclose(pts[:, 2], -0.04 + radius, atol=1e-12)
    # Interior center near (0, 0) is covered (max distance from sole center <= 0.025 m).
    dist_to_center = np.linalg.norm(pts[:, :2], axis=1)
    assert float(dist_to_center.min()) <= 0.025


def test_sample_sole_edge_points_rounded_ellipses_respect_max_spacing() -> None:
    """Rounded / elliptical soles never exceed max_spacing between consecutive outline samples."""
    for rx, ry, nv in ((0.10, 0.05, 24), (0.12, 0.05, 64), (0.12, 0.05, 40), (0.12, 0.05, 28)):
        th = np.linspace(0.0, 2.0 * np.pi, nv, endpoint=False)
        verts = np.column_stack([rx * np.cos(th), ry * np.sin(th), np.zeros(nv)])
        pts = sample_sole_edge_points(
            verts, max_spacing=0.02, radius=0.0, max_points=24, preserve_perimeter=True
        )
        on_perim = np.abs((pts[:, 0] / rx) ** 2 + (pts[:, 1] / ry) ** 2 - 1.0) < 0.05
        perim = pts[on_perim, :2]
        assert len(perim) >= 16
        perim = perim[np.argsort(np.arctan2(perim[:, 1], perim[:, 0]))]
        gaps = np.linalg.norm(np.roll(perim, -1, axis=0) - perim, axis=1)
        assert float(gaps.max()) <= 0.02 + 1e-9


def test_stair_edge_narrow_riser_blocked_by_dense_sole_edge_points(tmp_path: Path) -> None:
    """Plan acceptance test: dense sole-edge samples prevent a step edge from poking mid-sole."""
    pytest.importorskip("frax")
    pytest.importorskip("elastiqp")
    import jax.numpy as jnp  # noqa: I001
    from frax.ik import DiffIKSolver, FrameTask
    from frax_toy_robot import write_toy_robot

    from hhtools.retarget.frax_backend.collision import collision_spec_for_robot
    from hhtools.retarget.frax_backend.model import build_frax_robot_model

    # Import terrain first to ensure JAX float64 configuration runs before jax/jnp.
    from hhtools.retarget.frax_backend.terrain import (
        ROWS_PER_SPHERE,
        TerrainConstraint,
        build_terrain_grid,
    )

    toy = write_toy_robot(tmp_path / "toy_stair")
    model = build_frax_robot_model(toy, collision=collision_spec_for_robot(toy))
    robot = model.robot

    # Build a 4 cm wide, 15 cm tall sharp stair/beam edge along x in [-0.02, +0.02].
    dx = 0.02
    nx, ny = 40, 40
    min_pt = np.array([-0.4, -0.4], dtype=np.float64)
    hf = np.zeros((nx, ny), dtype=np.float64)
    xs = min_pt[0] + dx * np.arange(nx)
    hf[(xs >= -0.02) & (xs <= 0.02), :] = 0.15
    grid = build_terrain_grid(hf, min_pt, dx, shape_bucket=1)

    # Sole rectangle 20 cm long in X, 8 cm wide in Y, bottom at z = -0.04 on the root body.
    foot_j = model.nv_floating - 1
    rect_verts = np.array(
        [[x, y, z] for x in (-0.10, 0.10) for y in (-0.04, 0.04) for z in (-0.04, 0.0)],
        dtype=np.float64,
    )
    sparse_corners = np.array(
        [[x, y, -0.038] for x in (-0.10, 0.10) for y in (-0.04, 0.04)], dtype=np.float64
    )
    dense_sole = sample_sole_edge_points(rect_verts, max_spacing=dx, radius=0.002, max_points=48)
    assert len(dense_sole) > len(sparse_corners)

    def _solve_pull_down(sole_pts: np.ndarray) -> float:
        offsets = np.tile(np.eye(4), (len(sole_pts), 1, 1))
        offsets[:, :3, 3] = sole_pts
        c = TerrainConstraint(
            robot,
            sphere_idxs=np.array([], dtype=int),
            max_rows=1,
            gain=15.0,
            window=4,
            sole_point_joints=np.full(len(sole_pts), foot_j, dtype=int),
            sole_point_offsets=offsets,
            sole_point_radius=0.002,
            sole_point_margin=0.0,
            sole_point_max_rows=32,
        )
        assert c.num_rows == min(32, ROWS_PER_SPHERE * len(sole_pts))
        task = FrameTask(
            robot, [foot_j], gain_pos=20.0, gain_rot=20.0, pos_key="pos", rot_key="rmat"
        )
        solver = DiffIKSolver(robot, [task], [c], regularization=1e-2)
        q = jnp.asarray(robot.default_configuration, dtype=jnp.float64)
        q = q.at[:3].set(jnp.array([0.0, 0.0, 0.25]))  # start safely above the 0.15 m ridge
        q = q.at[3:7].set(jnp.array([1.0, 0.0, 0.0, 0.0]))
        ref = {
            "terrain": grid.as_ref(),
            "pos": jnp.array([[0.0, 0.0, 0.10]], dtype=jnp.float64),
            "rmat": jnp.eye(3, dtype=jnp.float64)[None, :, :],
        }
        state = solver.init(q)
        for _ in range(30):
            state, _, _ = solver.step(state, ref, 1.0 / 30.0)
        # Check exact signed distance and vertical penetration at mid-sole (0, 0, -0.04).
        tf = np.asarray(robot.joint_to_world_transforms(state.q)[foot_j])
        mid_world = tf[:3, :3] @ np.array([0.0, 0.0, -0.04]) + tf[:3, 3]
        return float(grid.signed_distance(mid_world)), float(mid_world[2] - 0.15)

    # Sparse corners straddle x in [-0.02, 0.02] so the ridge pokes deep through mid-sole!
    sd_sparse, dz_sparse = _solve_pull_down(sparse_corners)
    assert sd_sparse < -0.005
    assert dz_sparse < -0.04
    # Dense sole-edge + interior samples keep mid-sole cleanly on top of the 0.15 m stair edge!
    sd_dense, dz_dense = _solve_pull_down(dense_sole)
    assert sd_dense >= -0.002
    assert dz_dense >= -0.002


def test_terrain_support_normal_cliff_safe_and_ramp_exact() -> None:
    pytest.importorskip("frax")
    from hhtools.retarget.frax_backend.terrain import build_terrain_grid, terrain_support_normal_at

    dx = 0.02
    nx, ny = 60, 40
    min_pt = np.array([-0.6, -0.4], dtype=np.float64)
    xs = min_pt[0] + dx * np.arange(nx)

    # 1. Sharp 25 cm vertical stair riser at x = 0: tread at x = 0.04 must have exact (0, 0, 1).
    hf_stair = np.zeros((nx, ny), dtype=np.float64)
    hf_stair[xs >= 0.0, :] = 0.25
    grid_stair = build_terrain_grid(hf_stair, min_pt, dx, shape_bucket=1)
    n_tread = terrain_support_normal_at(grid_stair, np.array([[0.04, 0.0], [-0.04, 0.0]]))
    assert np.allclose(n_tread[0], [0.0, 0.0, 1.0], atol=1e-9)
    assert np.allclose(n_tread[1], [0.0, 0.0, 1.0], atol=1e-9)

    # 2. 20-degree upward ramp along +X: normal = (-sin 20, 0, cos 20).
    slope = float(np.tan(np.deg2rad(20.0)))
    hf_ramp = np.broadcast_to((slope * (xs - xs.min()))[:, None], (nx, ny)).copy()
    grid_ramp = build_terrain_grid(hf_ramp, min_pt, dx, shape_bucket=1)
    n_ramp = terrain_support_normal_at(grid_ramp, np.array([[0.0, 0.0]]))[0]
    expected = np.array([-np.sin(np.deg2rad(20.0)), 0.0, np.cos(np.deg2rad(20.0))])
    cos_err = float(np.clip(np.dot(n_ramp, expected), -1.0, 1.0))
    assert float(np.rad2deg(np.arccos(cos_err))) < 1.0


def test_sole_terrain_normal_task_jacobian_yaw_free_and_aligns_ramp(tmp_path: Path) -> None:
    pytest.importorskip("frax")
    pytest.importorskip("elastiqp")
    import jax.numpy as jnp  # noqa: I001
    from frax.ik import DiffIKSolver
    from frax_toy_robot import write_toy_robot

    from hhtools.retarget.frax_backend.collision import collision_spec_for_robot
    from hhtools.retarget.frax_backend.model import build_frax_robot_model
    from hhtools.retarget.frax_backend.terrain import SoleTerrainNormalTask

    toy = write_toy_robot(tmp_path / "toy_norm")
    model = build_frax_robot_model(toy, collision=collision_spec_for_robot(toy))
    robot = model.robot

    foot_j = model.nv_floating - 1
    local_up = np.array([[0.0, 0.0, 1.0]], dtype=np.float64)
    task = SoleTerrainNormalTask(robot, [foot_j], local_up, gain=15.0, weight=2.0)

    q = jnp.asarray(robot.default_configuration, dtype=jnp.float64)
    n_ramp = np.array([[-np.sin(np.deg2rad(20.0)), 0.0, np.cos(np.deg2rad(20.0))]])
    ref = {
        "sole_target_normal": jnp.asarray(n_ramp, dtype=jnp.float64),
        "sole_normal_w": jnp.asarray([1.0], dtype=jnp.float64),
    }
    J, v_des, ws = task.linearize(q, ref)
    assert J.shape == (3, model.nv)
    assert np.allclose(np.asarray(ws), 2.0, atol=1e-12)

    # Finite-difference Jacobian verification along a random tangent direction.
    rng = np.random.default_rng(5)
    v = jnp.asarray(rng.normal(scale=0.1, size=(model.nv,)), dtype=jnp.float64)
    eps = 1e-6

    def _u_of(q_in):
        tf = robot.joint_to_world_transforms(q_in)[foot_j]
        return tf[:3, :3] @ jnp.asarray(local_up[0])

    u_p = _u_of(robot.integrate(q, v, eps))
    u_m = _u_of(robot.integrate(q, v, -eps))
    du_fd = np.asarray((u_p - u_m) / (2.0 * eps))
    assert np.allclose(np.asarray(J @ v), du_fd, atol=1e-6)

    # Pure yaw angular velocity around world Z (when u = [0, 0, 1]) produces zero residual velocity!
    v_yaw = jnp.zeros(model.nv, dtype=jnp.float64).at[5].set(1.0)
    assert float(np.linalg.norm(np.asarray(J @ v_yaw))) < 1e-12

    # Solving aligns the foot's upward vector cleanly onto the 20-degree ramp normal.
    solver = DiffIKSolver(robot, [task], [], regularization=1e-3)
    state = solver.init(q)
    for _ in range(20):
        state, _, _ = solver.step(state, ref, 1.0 / 30.0)
    u_final = np.asarray(_u_of(state.q))
    assert float(np.dot(u_final, n_ramp[0])) > np.cos(np.deg2rad(1.0))


def test_terrain_no_slip_localizes_contact_above_step_height(tmp_path: Path) -> None:
    pytest.importorskip("frax")
    import jax.numpy as jnp  # noqa: I001
    from frax_toy_robot import write_toy_robot

    from hhtools.retarget.frax_backend.collision import collision_spec_for_robot
    from hhtools.retarget.frax_backend.model import build_frax_robot_model
    from hhtools.retarget.frax_backend.stance import make_no_slip_task
    from hhtools.retarget.frax_backend.terrain import build_terrain_grid

    toy = write_toy_robot(tmp_path / "toy_ns")
    model = build_frax_robot_model(toy, collision=collision_spec_for_robot(toy))
    robot = model.robot

    # Step at x = 0: x <= 0 is upper tread (h = 0.20 m), x > 0 is lower drop (h = 0.0 m).
    dx = 0.02
    min_pt = np.array([-0.4, -0.4], dtype=np.float64)
    xs = min_pt[0] + dx * np.arange(40)
    hf = np.zeros((40, 40), dtype=np.float64)
    hf[xs <= 0.0, :] = 0.20
    grid = build_terrain_grid(hf, min_pt, dx, shape_bucket=1)

    foot_j = model.nv_floating - 1
    # Heel at x = -0.06 (resting on 0.20 m upper step), toe at x = +0.06 (overhanging 0.0 m drop).
    pts = np.array([[-0.06, 0.0, 0.0], [0.06, 0.0, 0.0]], dtype=np.float64)
    ns = make_no_slip_task(
        robot,
        [(np.array([foot_j, foot_j]), pts)],
        weight=10.0,
        plant_weight=1.0,
        gain_plant=15.0,
        floor_z=0.0,
        terrain_key="terrain",
    )
    q = jnp.asarray(robot.default_configuration, dtype=jnp.float64)
    q = q.at[:3].set(jnp.array([0.0, 0.0, 0.20]))  # heel sits exactly on h=0.20 step!
    q = q.at[3:7].set(jnp.array([1.0, 0.0, 0.0, 0.0]))
    ref = {
        "terrain": grid.as_ref(),
        "contact_w": jnp.array([1.0], dtype=jnp.float64),
        "plant_w": jnp.array([1.0], dtype=jnp.float64),
    }
    J, v_des, ws = ns.linearize(q, ref)
    # Heel sits on h=0.20 (z_rel=0), toe overhangs (z_rel=0.20) -> clearance=0, plant w=0.
    assert float(ws[2]) == pytest.approx(0.0, abs=1e-9)
    assert float(v_des[2]) == pytest.approx(0.0, abs=1e-9)
    # Raising the foot 5 cm above the step activates downward soft-plant toward H(x,y) = 0.20.
    q_hi = q.at[2].set(0.25)
    _, v_hi, ws_hi = ns.linearize(q_hi, ref)
    assert float(ws_hi[2]) > 0.5
    assert float(v_hi[2]) < -0.5


def test_sole_edge_sampler_covers_rounded_outline_and_respects_dx_spacing() -> None:
    # 1) 64-vertex rounded elliptical sole capped at 12 and 24 (preserve_perimeter=False)
    #    must cover toe (+x), heel (-x), medial (+y), and lateral (-y) extremes.
    ang = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
    rx, ry = 0.12, 0.055
    verts_round = np.column_stack([rx * np.cos(ang), ry * np.sin(ang), np.zeros(64)])
    for cap in (12, 24):
        pts = sample_sole_edge_points(
            verts_round, max_spacing=0.015, radius=0.0, max_points=cap, preserve_perimeter=False
        )
        assert len(pts) <= cap
        assert float(pts[:, 0].max()) > 0.11  # toe covered
        assert float(pts[:, 0].min()) < -0.11  # heel covered
        assert float(pts[:, 1].max()) > 0.05  # +y covered
        assert float(pts[:, 1].min()) < -0.05  # -y covered

    # 2) 240 x 100 mm sole with dx = 10 mm and default cap 24 (preserve_perimeter=True)
    #    must preserve every perimeter edge subdivision so consecutive gaps <= 10 mm.
    rect = np.array(
        [[-0.12, -0.05, 0.0], [0.12, -0.05, 0.0], [0.12, 0.05, 0.0], [-0.12, 0.05, 0.0]],
        dtype=np.float64,
    )
    pts_dx = sample_sole_edge_points(
        rect, max_spacing=0.01, radius=0.002, max_points=24, preserve_perimeter=True
    )
    # Order perimeter points (those on boundary) by azimuth around centroid and verify <= 10 mm gap.
    on_edge = (np.abs(np.abs(pts_dx[:, 0]) - 0.12) < 1e-6) | (
        np.abs(np.abs(pts_dx[:, 1]) - 0.05) < 1e-6
    )
    perim = pts_dx[on_edge, :2]
    order = np.argsort(np.arctan2(perim[:, 1], perim[:, 0]))
    perim_ord = perim[order]
    gaps = np.linalg.norm(np.roll(perim_ord, -1, axis=0) - perim_ord, axis=1)
    assert float(gaps.max()) <= 0.0101


def test_terrain_support_normal_saturates_above_max_tilt_and_single_foot_contact_weights() -> None:
    pytest.importorskip("frax")
    from hhtools.retarget.frax_backend.stance import contact_weights
    from hhtools.retarget.frax_backend.terrain import (
        build_terrain_grid,
        terrain_support_normal_at,
    )

    # 45 deg ramp along +x with max_tilt_deg = 35 deg must saturate at 35 deg, NOT (0, 0, 1).
    nx, ny, dx = 60, 40, 0.02
    xs = -0.6 + dx * np.arange(nx)
    hf = np.repeat(np.tan(np.deg2rad(45.0)) * xs[:, None], ny, axis=1)
    grid = build_terrain_grid(hf, (-0.6, -0.4), dx, shape_bucket=1)
    n45 = terrain_support_normal_at(
        grid, np.array([[0.0, 0.0]]), radius_m=0.06, height_band_m=0.20, max_tilt_deg=35.0
    )[0]
    tilt_deg = float(np.rad2deg(np.arccos(np.clip(n45[2], -1.0, 1.0))))
    assert tilt_deg == pytest.approx(35.0, abs=0.5)
    assert n45[0] < -0.5

    # Single-foot (F, 1) contact mask must work cleanly in contact_weights.
    mask1 = np.zeros((20, 1), dtype=bool)
    mask1[4:15, 0] = True
    w1 = contact_weights(mask1, fps=30.0)
    assert w1.shape == (20, 1)
    assert float(w1[8, 0]) == pytest.approx(1.0)
    assert float(w1[0, 0]) == 0.0
