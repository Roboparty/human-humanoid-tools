# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for automatic arbitrary-URDF geometry proxies (floor support points & capsules)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from hhtools.retarget.frax_backend.proxies import (
    build_robot_geometry_proxies,
    fit_floor_support_points,
    fit_link_capsules,
)

mujoco = pytest.importorskip("mujoco")


def test_fit_floor_support_points_error_bound_and_thin_plate():
    # Dense ellipsoid cloud: uncapped greedy set cover guarantees worst-case
    # directional error <= eps_m = 1 mm while compressing hundreds of hull vertices.
    rng = np.random.default_rng(42)
    raw = rng.normal(size=(2000, 3))
    raw /= np.linalg.norm(raw, axis=1, keepdims=True)
    ellipsoid = raw * np.array([0.12, 0.05, 0.03])

    pts_exact, err_exact = fit_floor_support_points(
        ellipsoid, eps_m=1e-3, n_dirs=10_000, max_points=None
    )
    assert 8 <= len(pts_exact) < 500
    assert err_exact <= 1e-3 + 1e-9

    # Capped mode respects max_points cleanly.
    pts_capped, err_capped = fit_floor_support_points(
        ellipsoid, eps_m=1e-3, n_dirs=10_000, max_points=96
    )
    assert len(pts_capped) <= 96
    assert err_capped < 5e-3

    # Coplanar thin plate (degenerate 3D convex hull) must succeed cleanly via Qhull QJ fallback.
    grid_x, grid_y = np.meshgrid(np.linspace(-0.1, 0.1, 6), np.linspace(-0.05, 0.05, 4))
    plate = np.column_stack([grid_x.ravel(), grid_y.ravel(), np.zeros(grid_x.size)])
    plate_pts, plate_err = fit_floor_support_points(plate, eps_m=1e-3, n_dirs=4_000, max_points=32)
    assert len(plate_pts) >= 4
    assert plate_err <= 1e-3 + 1e-9


def test_fit_link_capsules_auto_one_vs_two_and_shrink_floor():
    # Slender cylinder (length 0.30 m, radius 0.03 m) -> 1 capsule with safe shrink.
    rng = np.random.default_rng(7)
    ang = rng.uniform(0, 2 * np.pi, 400)
    z = rng.uniform(-0.15, 0.15, 400)
    slender = np.column_stack([0.03 * np.cos(ang), 0.03 * np.sin(ang), z])
    caps_1 = fit_link_capsules(slender, n_capsules="auto", shrink_m=0.005)
    assert len(caps_1) == 1
    assert caps_1[0].radius == pytest.approx(0.025, abs=0.003)

    # Wide flat hand/plate (0.14 x 0.10 x 0.015 m) -> auto 2 parallel capsules.
    gx, gy, gz = np.meshgrid(
        np.linspace(-0.07, 0.07, 10),
        np.linspace(-0.05, 0.05, 8),
        np.linspace(-0.0075, 0.0075, 3),
    )
    flat = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    caps_2 = fit_link_capsules(flat, n_capsules="auto", shrink_m=0.005)
    assert len(caps_2) == 2
    assert all(c.radius > 0.001 for c in caps_2)

    # Tiny 4 mm finger link: shrink_m=0.005 must NEVER yield negative radius (floor >= 0.5*r).
    tiny = slender * 0.08  # radius ~ 2.4 mm
    caps_tiny = fit_link_capsules(tiny, n_capsules="auto", shrink_m=0.005)
    assert len(caps_tiny) == 1
    assert caps_tiny[0].radius >= 0.001


_WILD_URDF = """<?xml version="1.0"?>
<robot name="wild_bot">
  <link name="pelvis">
    <inertial><origin xyz="0 0 0"/><mass value="4.0"/>
      <inertia ixx="0.04" ixy="0" ixz="0" iyy="0.04" iyz="0" izz="0.04"/>
    </inertial>
    <collision><origin xyz="0 0 0"/><geometry><box size="0.16 0.22 0.16"/></geometry></collision>
  </link>

  <!-- Zero-length geometry-less gimbal carrier link (distance collapse test) -->
  <link name="left_hip_yaw_dummy">
    <inertial><origin xyz="0 0 0"/><mass value="0.1"/>
      <inertia ixx="1e-4" ixy="0" ixz="0" iyy="1e-4" iyz="0" izz="1e-4"/>
    </inertial>
  </link>
  <joint name="left_hip_yaw" type="revolute">
    <parent link="pelvis"/><child link="left_hip_yaw_dummy"/>
    <origin xyz="0 0.10 -0.08"/><axis xyz="0 0 1"/>
    <limit lower="-0.5" upper="0.5" effort="20" velocity="8"/>
  </joint>

  <link name="left_thigh">
    <inertial><origin xyz="0 0 -0.15"/><mass value="2.0"/>
      <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/>
    </inertial>
    <collision>
      <origin xyz="0 0 -0.15"/>
      <geometry><cylinder radius="0.045" length="0.26"/></geometry>
    </collision>
  </link>
  <joint name="left_hip_pitch" type="revolute">
    <parent link="left_hip_yaw_dummy"/><child link="left_thigh"/>
    <origin xyz="0 0 0"/><axis xyz="0 1 0"/>
    <limit lower="-1.2" upper="1.2" effort="40" velocity="8"/>
  </joint>

  <link name="left_foot">
    <inertial><origin xyz="0 0 -0.02"/><mass value="1.0"/>
      <inertia ixx="0.005" ixy="0" ixz="0" iyy="0.005" iyz="0" izz="0.005"/>
    </inertial>
    <collision>
      <origin xyz="0 0 -0.02"/>
      <geometry><box size="0.20 0.09 0.04"/></geometry>
    </collision>
  </link>
  <joint name="left_ankle_pitch" type="revolute">
    <parent link="left_thigh"/><child link="left_foot"/>
    <origin xyz="0 0 -0.32"/><axis xyz="0 1 0"/>
    <limit lower="-0.8" upper="0.8" effort="20" velocity="8"/>
  </joint>

  <!-- Fixed toe site attached to left_foot -->
  <link name="left_toe_site"/>
  <joint name="left_toe_fixed" type="fixed">
    <parent link="left_foot"/><child link="left_toe_site"/>
    <origin xyz="0.09 0 -0.04"/>
  </joint>

  <link name="right_thigh">
    <inertial><origin xyz="0 0 -0.15"/><mass value="2.0"/>
      <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/>
    </inertial>
    <collision>
      <origin xyz="0 0 -0.15"/>
      <geometry><cylinder radius="0.045" length="0.26"/></geometry>
    </collision>
  </link>
  <joint name="right_hip_pitch" type="revolute">
    <parent link="pelvis"/><child link="right_thigh"/>
    <origin xyz="0 -0.10 -0.08"/><axis xyz="0 1 0"/>
    <limit lower="-1.2" upper="1.2" effort="40" velocity="8"/>
  </joint>

  <link name="right_foot">
    <inertial><origin xyz="0 0 -0.02"/><mass value="1.0"/>
      <inertia ixx="0.005" ixy="0" ixz="0" iyy="0.005" iyz="0" izz="0.005"/>
    </inertial>
    <collision>
      <origin xyz="0 0 -0.02"/>
      <geometry><box size="0.20 0.09 0.04"/></geometry>
    </collision>
  </link>
  <joint name="right_ankle_pitch" type="revolute">
    <parent link="right_thigh"/><child link="right_foot"/>
    <origin xyz="0 0 -0.32"/><axis xyz="0 1 0"/>
    <limit lower="-0.8" upper="0.8" effort="20" velocity="8"/>
  </joint>

  <link name="left_hand">
    <inertial><origin xyz="0 0 -0.10"/><mass value="0.5"/>
      <inertia ixx="0.002" ixy="0" ixz="0" iyy="0.002" iyz="0" izz="0.002"/>
    </inertial>
    <collision><origin xyz="0 0 -0.10"/><geometry><sphere radius="0.04"/></geometry></collision>
  </link>
  <joint name="left_shoulder_roll" type="revolute">
    <parent link="pelvis"/><child link="left_hand"/>
    <origin xyz="0 0.22 0.02"/><axis xyz="1 0 0"/>
    <limit lower="-1.5" upper="1.5" effort="20" velocity="8"/>
  </joint>
</robot>
"""


def test_build_proxies_on_wild_urdf_collapsed_gimbal_and_disk_cache(tmp_path: Path):
    from hhtools.robot.base import RobotPreset
    from hhtools.robot.loader import load_robot

    urdf_path = tmp_path / "wild_bot.urdf"
    urdf_path.write_text(_WILD_URDF, encoding="utf-8")
    preset = RobotPreset(
        name="wild_bot",
        display_name="Wild Bot",
        root_dir=tmp_path,
        urdf_path=urdf_path,
        dof_order=[
            "left_hip_yaw",
            "left_hip_pitch",
            "left_ankle_pitch",
            "right_hip_pitch",
            "right_ankle_pitch",
            "left_shoulder_roll",
        ],
        ik_map={
            "hips": "pelvis",
            "left_hip": "left_thigh",
            # Deliberately point left_ankle at a fixed-joint child site!
            "left_ankle": "left_toe_site",
            "right_hip": "right_thigh",
            "right_ankle": "right_foot",
            "left_wrist": "left_hand",
        },
        feet={"left_contact_link": "left_toe_site", "right_contact_link": "right_foot"},
    )
    robot = load_robot(preset)
    cache_dir = tmp_path / "proxy_cache"

    # Cold build (no memo hit) -> writes content-addressed .npz + .json (no pickle).
    p1 = build_robot_geometry_proxies(
        robot,
        n_dirs=4_000,
        n_random_poses=64,
        seed=0,
        use_cache=True,
        cache_dir=cache_dir,
    )
    assert p1.meta["cache_hit"] is False
    # Fixed-joint toe site resolves cleanly to owning foot body left_foot.
    assert "left_foot" in p1.foot_floor_points
    assert "right_foot" in p1.foot_floor_points
    assert "pelvis" in p1.body_floor_points
    assert "left_hand" in p1.body_floor_points
    # Collapsed gimbal check: pelvis <-> left_thigh is distance 1 across geometry-less
    # left_hip_yaw_dummy, so it must NOT appear as a self-collision pair!
    all_pairs = set(p1.capsule_pairs) | set(p1.exclude_pairs)
    assert ("left_thigh", "pelvis") not in all_pairs
    # Non-adjacent pairs like left_foot <-> right_foot and left_hand <-> left_thigh MUST be kept.
    assert ("left_foot", "right_foot") in p1.capsule_pairs
    assert ("left_hand", "left_thigh") in p1.capsule_pairs

    # Verify cache files exist and manifest is pure JSON (no pickle).
    manifest_file = cache_dir / f"{p1.content_hash}.json"
    npz_file = cache_dir / f"{p1.content_hash}.npz"
    assert manifest_file.is_file()
    assert npz_file.is_file()
    manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
    assert manifest["content_hash"] == p1.content_hash

    # Clear in-memory memo and verify disk cache round-trip produces exact arrays.
    from hhtools.retarget.frax_backend import proxies as proxies_mod

    proxies_mod._MEMO.clear()
    p2 = build_robot_geometry_proxies(
        robot,
        n_dirs=4_000,
        n_random_poses=64,
        seed=0,
        use_cache=True,
        cache_dir=cache_dir,
    )
    assert p2.meta["cache_hit"] is True
    assert p2.content_hash == p1.content_hash
    assert p2.capsule_pairs == p1.capsule_pairs
    for k in p1.foot_floor_points:
        np.testing.assert_allclose(p2.foot_floor_points[k], p1.foot_floor_points[k])

    # Changing seed invalidates cache key deterministically.
    p3 = build_robot_geometry_proxies(
        robot,
        n_dirs=4_000,
        n_random_poses=64,
        seed=1,
        use_cache=True,
        cache_dir=cache_dir,
    )
    assert p3.content_hash != p1.content_hash

    # In-memory memo hit reports cache_hit=True and returns immutable views.
    p3_memo = build_robot_geometry_proxies(
        robot,
        n_dirs=4_000,
        n_random_poses=64,
        seed=1,
        use_cache=True,
        cache_dir=cache_dir,
    )
    assert p3_memo.meta["cache_hit"] is True
    with pytest.raises(TypeError):
        p3_memo.meta["injected"] = True  # type: ignore[index]
    with pytest.raises(TypeError):
        p3_memo.foot_floor_points["bad"] = np.zeros((1, 3))  # type: ignore[index]
    first_foot = next(iter(p3_memo.foot_floor_points.values()))
    with pytest.raises(ValueError, match="read-only"):
        first_foot[0, 0] = 999.0


def test_two_capsule_split_encloses_sparse_flat_torso_box_center():
    """Regression test for Opus P0-1: 8-corner flat box must have zero uncovered chest gap."""
    from hhtools.retarget.frax_backend.proxies import _points_to_segment_dist

    corners = np.array(
        [(x, y, z) for x in (-0.15, 0.15) for y in (-0.10, 0.10) for z in (-0.025, 0.025)],
        dtype=np.float64,
    )
    # Dense grid over the ENTIRE box interior and faces (including center strip y=0).
    xs = np.linspace(-0.15, 0.15, 13)
    ys = np.linspace(-0.10, 0.10, 11)
    zs = np.linspace(-0.025, 0.025, 5)
    grid = np.stack(np.meshgrid(xs, ys, zs, indexing="ij"), axis=-1).reshape(-1, 3)

    # Exercise BOTH automatic split and forced 2-capsule split (guaranteeing the split path runs).
    for mode, min_caps in (("auto", 1), (2, 2)):
        caps = fit_link_capsules(corners, n_capsules=mode, shrink_m=0.0)
        assert min_caps <= len(caps) <= 2

        signed = np.full(grid.shape[0], np.inf, dtype=np.float64)
        for c in caps:
            d = _points_to_segment_dist(
                grid,
                np.asarray(c.p0, dtype=np.float64),
                np.asarray(c.p1, dtype=np.float64),
            ) - float(c.radius)
            signed = np.minimum(signed, d)
        # Every single interior and face point (especially along y=0) must lie inside the union!
        assert float(np.max(signed)) <= 1e-4


def test_fit_floor_support_points_validates_eps_and_bounds_dense_hulls():
    with pytest.raises(ValueError, match="eps_m"):
        fit_floor_support_points(np.zeros((10, 3)), eps_m=0.0)
    with pytest.raises(ValueError, match="eps_m"):
        fit_floor_support_points(np.zeros((10, 3)), eps_m=-1e-3)

    # Dense 4,000-point sphere hull exercises chunked projection + candidate cap.
    rng = np.random.default_rng(7)
    raw = rng.normal(size=(4000, 3))
    pts = raw / np.linalg.norm(raw, axis=1, keepdims=True) * 0.10
    sel_uncapped, err_uncapped = fit_floor_support_points(
        pts, eps_m=2e-3, n_dirs=2_500, max_points=None, is_hull=True
    )
    assert err_uncapped <= 2e-3 + 1e-9
    assert sel_uncapped.shape[0] < pts.shape[0]

    sel_capped, err_capped = fit_floor_support_points(
        pts, eps_m=2e-3, n_dirs=2_500, max_points=64, is_hull=True
    )
    assert 8 <= sel_capped.shape[0] <= 64
    assert err_capped < 1e-2


def test_segment_distance_scale_invariant_and_capsule_validation():
    from hhtools.retarget.frax_backend.proxies import _np_segment_distance_batch

    # Long limb (0.5 m) intersecting a near-spherical capsule (1.5e-6 m) at midpoint.
    a0 = np.array([[0.0, 0.0, 0.0]])
    a1 = np.array([[0.5, 0.0, 0.0]])
    b0 = np.array([[0.25, -0.75e-6, 0.0]])
    b1 = np.array([[0.25, 0.75e-6, 0.0]])
    d = _np_segment_distance_batch(a0, a1, b0, b1)
    assert float(d[0]) == pytest.approx(0.0, abs=1e-9)

    pts = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0]])
    with pytest.raises(ValueError, match="shrink_m"):
        fit_link_capsules(pts, shrink_m=-0.01)
    with pytest.raises(ValueError, match="shrink_m"):
        fit_link_capsules(pts, shrink_m=float("nan"))
    with pytest.raises(ValueError, match="n_capsules"):
        fit_link_capsules(pts, n_capsules=3)


