# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""Jacobian, NaN-safety, overflow, and ProgramCache tests for Phase 1b EMR constraints."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from hhtools.retarget.frax_backend import block_programs as bp
from hhtools.retarget.frax_backend import frax_available

pytestmark = pytest.mark.skipif(not frax_available(), reason="FRAX / JAX dependencies unavailable")

_TEST_URDF = """<?xml version="1.0"?>
<robot name="two_arm_bot">
  <link name="pelvis">
    <inertial><origin xyz="0 0 0"/><mass value="4.0"/>
      <inertia ixx="0.04" ixy="0" ixz="0" iyy="0.04" iyz="0" izz="0.04"/>
    </inertial>
    <collision><origin xyz="0 0 0"/><geometry><box size="0.16 0.22 0.16"/></geometry></collision>
  </link>
  <link name="left_arm">
    <inertial><origin xyz="0 0 -0.15"/><mass value="1.5"/>
      <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/>
    </inertial>
    <collision>
      <origin xyz="0 0 -0.15"/>
      <geometry><cylinder radius="0.04" length="0.28"/></geometry>
    </collision>
  </link>
  <joint name="left_shoulder" type="revolute">
    <parent link="pelvis"/><child link="left_arm"/>
    <origin xyz="0 0.18 0.04"/><axis xyz="1 0 0"/>
    <limit lower="-1.5" upper="1.5" effort="20" velocity="8"/>
  </joint>
  <link name="right_arm">
    <inertial><origin xyz="0 0 -0.15"/><mass value="1.5"/>
      <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/>
    </inertial>
    <collision>
      <origin xyz="0 0 -0.15"/>
      <geometry><cylinder radius="0.04" length="0.28"/></geometry>
    </collision>
  </link>
  <joint name="right_shoulder" type="revolute">
    <parent link="pelvis"/><child link="right_arm"/>
    <origin xyz="0 -0.18 0.04"/><axis xyz="1 0 0"/>
    <limit lower="-1.5" upper="1.5" effort="20" velocity="8"/>
  </joint>
  <link name="left_foot">
    <inertial><origin xyz="0 0 -0.15"/><mass value="1.5"/>
      <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/>
    </inertial>
    <collision>
      <origin xyz="0 0 -0.15"/>
      <geometry><box size="0.20 0.09 0.04"/></geometry>
    </collision>
  </link>
  <joint name="left_hip" type="revolute">
    <parent link="pelvis"/><child link="left_foot"/>
    <origin xyz="0 0.10 -0.12"/><axis xyz="0 1 0"/>
    <limit lower="-1.2" upper="1.2" effort="30" velocity="8"/>
  </joint>
</robot>
"""


def _build_test_frax_model(tmp_path: Path):
    from hhtools.retarget.frax_backend.collision import CollisionSpec
    from hhtools.retarget.frax_backend.model import build_frax_robot_model
    from hhtools.robot.base import RobotPreset
    from hhtools.robot.loader import load_robot

    urdf = tmp_path / "two_arm_bot.urdf"
    urdf.write_text(_TEST_URDF, encoding="utf-8")
    preset = RobotPreset(
        name="two_arm_bot",
        display_name="Two Arm Bot",
        root_dir=tmp_path,
        urdf_path=urdf,
        dof_order=["left_shoulder", "right_shoulder", "left_hip"],
        ik_map={"hips": "pelvis", "left_ankle": "left_foot"},
    )
    robot = load_robot(preset, compile_mjcf=False)
    spec = CollisionSpec(
        spheres={
            "pelvis": [((0.0, 0.0, 0.0), 0.08)],
            "left_arm": [((0.0, 0.0, -0.08), 0.04), ((0.0, 0.0, -0.22), 0.04)],
            "right_arm": [((0.0, 0.0, -0.08), 0.04), ((0.0, 0.0, -0.22), 0.04)],
            "left_foot": [((0.08, 0.0, -0.15), 0.02), ((-0.08, 0.0, -0.15), 0.02)],
        },
        self_collision_pairs=[
            ("left_arm", "right_arm"),
            ("left_arm", "pelvis"),
            ("right_arm", "left_foot"),
        ],
        sole_links=("left_foot",),
        source="test",
    )
    return build_frax_robot_model(robot, collision=spec)


def test_segment_closest_points_and_safe_norm_degenerate_nan_free():
    from hhtools.retarget.frax_backend._jax_env import import_frax

    import_frax()
    import jax
    import jax.numpy as jnp

    from hhtools.retarget.frax_backend.constraints import (
        _safe_norm_and_unit,
        segment_closest_points,
    )

    # Batch covering all degenerate cases:
    # 0: general skew segments (expected dist = 0.5)
    # 1: parallel separated segments (expected dist = 0.2)
    # 2: coinciding / intersecting segments (d = 0 -> NaN test!)
    # 3: zero-length seg a vs normal seg b (sphere vs segment, dist = 0.3)
    # 4: both zero-length and identical points (d = 0 -> NaN test!)
    a0 = jnp.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [0.0, 0.3, 0.5],
            [1.0, 2.0, 3.0],
        ],
        dtype=jnp.float64,
    )
    a1 = jnp.array(
        [
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.3, 0.5],
            [1.0, 2.0, 3.0],
        ],
        dtype=jnp.float64,
    )
    b0 = jnp.array(
        [
            [0.5, -1.0, 0.5],
            [0.2, 0.2, 0.0],
            [0.5, -0.5, 0.0],
            [0.0, 0.0, 0.0],
            [1.0, 2.0, 3.0],
        ],
        dtype=jnp.float64,
    )
    b1 = jnp.array(
        [
            [0.5, 1.0, 0.5],
            [1.2, 0.2, 0.0],
            [0.5, 0.5, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 2.0, 3.0],
        ],
        dtype=jnp.float64,
    )

    def _loss(p_a0, p_a1, p_b0, p_b1):
        pa, pb = segment_closest_points(p_a0, p_a1, p_b0, p_b1)
        d, u = _safe_norm_and_unit(pb - pa)
        return jnp.sum(d) + 0.1 * jnp.sum(u)

    pa, pb = segment_closest_points(a0, a1, b0, b1)
    d, u = _safe_norm_and_unit(pb - pa)
    expected_d = np.array([0.5, 0.2, 0.0, 0.3, 0.0])
    np.testing.assert_allclose(np.asarray(d), expected_d, atol=1e-10)
    assert np.all(np.isfinite(np.asarray(u)))

    # Reverse-mode grad must be 100% finite (zero NaNs at d=0 / parallel / 0-length!).
    grads = jax.grad(_loss, argnums=(0, 1, 2, 3))(a0, a1, b0, b1)
    for g in grads:
        assert np.all(np.isfinite(np.asarray(g)))

    # Forward-mode JVP must also be 100% finite.
    ones = jnp.ones_like(a0)
    val, tangent = jax.jvp(_loss, (a0, a1, b0, b1), (ones, ones, ones, ones))
    assert np.isfinite(float(val))
    assert np.isfinite(float(tangent))


def test_all_four_constraints_jacobians_match_finite_difference(tmp_path: Path):
    from hhtools.retarget.frax_backend._jax_env import import_frax

    import_frax()
    import jax.numpy as jnp

    from hhtools.retarget.frax_backend.constraints import (
        CapsuleSelfCollision,
        LinkPairSelfCollision,
        LinkPointFloorConstraint,
        PointFloorConstraint,
        compute_capsule_zero_pose_margins,
    )

    fmodel = _build_test_frax_model(tmp_path)
    robot = fmodel.robot
    rng = np.random.default_rng(123)

    # Non-trivial pose with rotated floating base + flexed joints so all rows are well-separated.
    q = np.asarray(robot.default_configuration, dtype=np.float64).copy()
    q[0:3] = [0.1, -0.2, 0.45]
    q[3:7] = np.array([0.92, 0.22, -0.26, 0.18])
    q[3:7] /= np.linalg.norm(q[3:7])
    q[7:] = [0.35, -0.42, 0.28]
    q_j = jnp.asarray(q)

    v_dir = rng.normal(size=robot.nv)
    v_dir /= np.linalg.norm(v_dir)
    v_j = jnp.asarray(v_dir, dtype=jnp.float64)
    eps = 1e-6
    q_plus = robot.integrate(q_j, v_j, eps)
    q_minus = robot.integrate(q_j, v_j, -eps)

    j_pelvis = fmodel.link_frame("pelvis")[0]
    j_left = fmodel.link_frame("left_arm")[0]
    j_right = fmodel.link_frame("right_arm")[0]
    j_foot = fmodel.link_frame("left_foot")[0]

    # 1. PointFloorConstraint
    pts_foot = np.array([[0.10, 0.04, -0.17], [-0.10, -0.04, -0.17], [0.0, 0.0, -0.13]])
    c_pfloor = PointFloorConstraint(
        robot,
        joint_idx=[j_foot, j_foot, j_foot],
        points=pts_foot,
        max_rows=None,
        gain=1.0,
        margin=0.002,
    )

    # 2. LinkPointFloorConstraint
    c_lfloor = LinkPointFloorConstraint(
        robot,
        joint_idx=[j_left, j_right],
        points=[
            np.array([[0.0, 0.0, -0.02], [0.0, 0.0, -0.28], [0.04, 0.0, -0.15]]),
            np.array([[0.0, 0.0, -0.02], [0.0, 0.0, -0.28], [-0.04, 0.0, -0.15]]),
        ],
        rows_per_link=2,
        gain=1.0,
        margin=0.001,
    )

    # 3. CapsuleSelfCollision
    c_caps = CapsuleSelfCollision(
        robot,
        joint_idx=[j_pelvis, j_left, j_right, j_foot],
        p0=[[0, 0, -0.05], [0, 0, -0.03], [0, 0, -0.03], [-0.08, 0, -0.15]],
        p1=[[0, 0, 0.05], [0, 0, -0.26], [0, 0, -0.26], [0.08, 0, -0.15]],
        radius=[0.07, 0.04, 0.04, 0.03],
        pairs=[[1, 2], [1, 3], [2, 3]],
        max_rows=None,
        gain=1.0,
        margin=0.002,
    )

    # 4. LinkPairSelfCollision
    c_lpsc = LinkPairSelfCollision(robot, max_rows=None, gain=1.0, margin=0.002)

    import jax

    for constraint in (c_pfloor, c_lfloor, c_caps, c_lpsc):
        G, _h0 = constraint.rows(q_j, {})
        _, h_plus = constraint.rows(q_plus, {})
        _, h_minus = constraint.rows(q_minus, {})
        # Barrier convention in frax: G v <= gain * h with G = -dh/dq -> (-G) @ v == dh/dt.
        dh_fd = (np.asarray(h_plus) - np.asarray(h_minus)) / (2.0 * eps)
        _, dh_jvp = jax.jvp(
            lambda dt_val, c=constraint: c.rows(robot.integrate(q_j, v_j, dt_val), {})[1],
            (jnp.asarray(0.0, dtype=jnp.float64),),
            (jnp.asarray(1.0, dtype=jnp.float64),),
        )
        dh_analytic = -np.asarray(G) @ v_dir
        np.testing.assert_allclose(dh_analytic, dh_fd, atol=2e-5, rtol=1e-4)
        np.testing.assert_allclose(dh_analytic, np.asarray(dh_jvp), atol=1e-6, rtol=1e-5)

    # Verify zero-pose margin helper (EMR v0.2.0 sphere-overlap verification):
    # - When capsules bulge & overlap (d0 < 0) while underlying link spheres are clear,
    #   verify_sphere_overlap=True clamps margin to 0.0 (touch allowed, penetration blocked).
    # - With verify_sphere_overlap=False, negative d0 is preserved directly.
    margins_verified = compute_capsule_zero_pose_margins(
        robot,
        joint_idx=[j_pelvis, j_left, j_right],
        p0=[[0, 0, 0], [0, 0, -0.05], [0, 0, -0.05]],
        p1=[[0, 0, 0.05], [0, 0, -0.25], [0, 0, -0.25]],
        radius=[0.20, 0.05, 0.05],  # oversized pelvis capsule bulge; real spheres are clear
        pairs=[[0, 1], [1, 2]],
        margin=0.002,
    )
    assert margins_verified[0] == pytest.approx(0.0, abs=1e-12)
    assert margins_verified[1] == pytest.approx(0.002)

    margins_unverified = compute_capsule_zero_pose_margins(
        robot,
        joint_idx=[j_pelvis, j_left, j_right],
        p0=[[0, 0, 0], [0, 0, -0.05], [0, 0, -0.05]],
        p1=[[0, 0, 0.05], [0, 0, -0.25], [0, 0, -0.25]],
        radius=[0.20, 0.05, 0.05],
        pairs=[[0, 1], [1, 2]],
        margin=0.002,
        verify_sphere_overlap=False,
    )
    assert margins_unverified[0] < 0.0
    assert margins_unverified[1] == pytest.approx(0.002)


def test_overflow_counts_and_coincident_capsule_rows_finite(tmp_path: Path):
    from hhtools.retarget.frax_backend._jax_env import import_frax

    import_frax()
    import jax.numpy as jnp

    from hhtools.retarget.frax_backend.constraints import (
        CapsuleSelfCollision,
        PointFloorConstraint,
    )

    fmodel = _build_test_frax_model(tmp_path)
    robot = fmodel.robot
    q0 = jnp.asarray(robot.default_configuration, dtype=jnp.float64)
    # Drop pelvis below floor so all 5 points have h < 0 while max_rows = 2 -> overflow = 3.
    q_low = q0.at[2].set(-0.5)
    tfs_low = robot.joint_to_world_transforms(q_low)

    j_pelvis = fmodel.link_frame("pelvis")[0]
    pfloor = PointFloorConstraint(
        robot,
        joint_idx=[j_pelvis] * 5,
        points=np.zeros((5, 3)),
        max_rows=2,
        gain=10.0,
    )
    assert int(pfloor.overflow_count(tfs_low)) == 3

    # Coincident capsules on the same origin -> d = 0, rows() must still be 100% finite.
    j_left = fmodel.link_frame("left_arm")[0]
    j_right = fmodel.link_frame("right_arm")[0]
    # Place both capsule segments at the exact same world point in default pose.
    tfs0 = np.asarray(robot.joint_to_world_transforms(q0))
    p_world = np.array([0.0, 0.0, 0.0])
    p_in_left = tfs0[j_left, :3, :3].T @ (p_world - tfs0[j_left, :3, 3])
    p_in_right = tfs0[j_right, :3, :3].T @ (p_world - tfs0[j_right, :3, 3])
    caps = CapsuleSelfCollision(
        robot,
        joint_idx=[j_left, j_right],
        p0=[p_in_left, p_in_right],
        p1=[p_in_left, p_in_right],
        radius=[0.05, 0.05],
        pairs=[[0, 1]],
        max_rows=1,
        gain=10.0,
    )
    G, h = caps.rows(q0, {})
    assert np.all(np.isfinite(np.asarray(G)))
    assert np.all(np.isfinite(np.asarray(h)))
    assert float(h[0]) == pytest.approx(-1.0, abs=1e-9)  # gain=10 * (0 - 0.10)

    # LinkPointFloorConstraint with mixed point counts (1 pt on left_arm, 6 pts on right_arm)
    # preserves rows_per_link=3 instead of shrinking to 1 and keeps padded slots finite.
    from hhtools.retarget.frax_backend.constraints import LinkPointFloorConstraint

    lp_mixed = LinkPointFloorConstraint(
        robot,
        joint_idx=[j_left, j_right],
        points=[
            np.array([[0.0, 0.0, -0.02]], dtype=np.float64),
            np.array(
                [
                    [0.0, 0.0, -0.05],
                    [0.01, 0.0, -0.04],
                    [-0.01, 0.0, -0.03],
                    [0.0, 0.01, -0.02],
                    [0.0, -0.01, -0.01],
                    [0.0, 0.0, 0.0],
                ],
                dtype=np.float64,
            ),
        ],
        rows_per_link=3,
        gain=10.0,
    )
    assert lp_mixed.num_rows == 6  # 2 links * 3 rows_per_link
    Gm, hm = lp_mixed.rows(q0, {})
    assert np.all(np.isfinite(np.asarray(Gm)))
    assert np.all(np.isfinite(np.asarray(hm)))

    # Short (1 mm) perpendicular segments must NOT be misclassified as parallel.
    from hhtools.retarget.frax_backend.constraints import (
        LinkPairSelfCollision,
        segment_closest_points,
    )

    pa, pb = segment_closest_points(
        jnp.array([[0.0, 0.0, 0.0]]),
        jnp.array([[1e-3, 0.0, 0.0]]),
        jnp.array([[5e-4, -5e-4, 0.0]]),
        jnp.array([[5e-4, 5e-4, 0.0]]),
    )
    np.testing.assert_allclose(np.asarray(pa[0]), [5e-4, 0.0, 0.0], atol=1e-9)
    np.testing.assert_allclose(np.asarray(pb[0]), [5e-4, 0.0, 0.0], atol=1e-9)

    # Oversized pairs_per_link cleanly caps to k*k without crashing.
    lpsc1 = LinkPairSelfCollision(robot, max_rows=None, pairs_per_link=999, gain=10.0)
    assert lpsc1.pairs_per_link == int(lpsc1.blocks["offsets"].shape[1])
    Glp1, hlp1 = lpsc1.rows(q0, {})
    assert np.all(np.isfinite(np.asarray(Glp1)))
    assert np.all(np.isfinite(np.asarray(hlp1)))

    # Asymmetric multi-sphere model (left_arm: 2 spheres, right_arm: 1 sphere, leg: 1 sphere ->
    # k=2, k*k=4): link pair (right_arm, leg) has only 1 valid sphere pair while pairs_per_link=2.
    # Its padded 2nd slot MUST have zero Jacobian and +1e6*gain inactive RHS (never sc_pairs[0]).
    from hhtools.retarget.frax_backend.collision import CollisionSpec
    from hhtools.retarget.frax_backend.model import build_frax_robot_model
    from hhtools.robot.base import RobotPreset
    from hhtools.robot.loader import load_robot

    urdf_asym = tmp_path / "asym_sc.urdf"
    urdf_asym.write_text(
        """<robot name="asym">
  <link name="pelvis"><visual><geometry><box size="0.1 0.1 0.1"/></geometry></visual></link>
  <link name="a1"><visual><geometry><sphere radius="0.04"/></geometry></visual></link>
  <link name="a2"><visual><geometry><sphere radius="0.04"/></geometry></visual></link>
  <link name="a3"><visual><geometry><sphere radius="0.04"/></geometry></visual></link>
  <joint name="j1" type="revolute">
    <parent link="pelvis"/><child link="a1"/><origin xyz="0 0.2 0"/><axis xyz="1 0 0"/>
    <limit lower="-1" upper="1" effort="10" velocity="5"/>
  </joint>
  <joint name="j2" type="revolute">
    <parent link="pelvis"/><child link="a2"/><origin xyz="0 -0.2 0"/><axis xyz="1 0 0"/>
    <limit lower="-1" upper="1" effort="10" velocity="5"/>
  </joint>
  <joint name="j3" type="revolute">
    <parent link="pelvis"/><child link="a3"/><origin xyz="0 0 0.3"/><axis xyz="1 0 0"/>
    <limit lower="-1" upper="1" effort="10" velocity="5"/>
  </joint>
</robot>""",
        encoding="utf-8",
    )
    preset_a = RobotPreset(
        name="asym",
        display_name="Asym",
        root_dir=tmp_path,
        urdf_path=urdf_asym,
        dof_order=["j1", "j2", "j3"],
        ik_map={"hips": "pelvis"},
    )
    spec_a = CollisionSpec(
        spheres={
            "a1": [((0.0, 0.0, 0.0), 0.04), ((0.0, 0.0, 0.05), 0.04)],
            "a2": [((0.0, 0.0, 0.0), 0.04)],
            "a3": [((0.0, 0.0, 0.0), 0.04)],
        },
        self_collision_pairs=[("a1", "a2"), ("a2", "a3")],
    )
    fm_a = build_frax_robot_model(load_robot(preset_a), collision=spec_a)
    lpsc_a = LinkPairSelfCollision(fm_a.robot, max_rows=None, pairs_per_link=2, gain=10.0)
    assert lpsc_a.pairs_per_link == 2
    assert lpsc_a.num_rows == 4  # 2 link pairs * 2 rows each
    q0_a = jnp.asarray(fm_a.robot.default_configuration, dtype=jnp.float64)
    Ga, ha = lpsc_a.rows(q0_a, {})
    Ga_np, ha_np = np.asarray(Ga), np.asarray(ha)
    # Exactly 1 padded row (for ("a2", "a3") which only has 1 real sphere pair):
    padded_mask = ha_np >= 1e6 * 10.0 - 1.0
    assert int(np.sum(padded_mask)) == 1
    np.testing.assert_allclose(Ga_np[padded_mask], 0.0, atol=1e-12)

    # Coincident sphere centers in LinkPairSelfCollision must produce finite G (never NaN).
    # Separated at q0 (d=0.4 m); coincide at (0, 0, 0) when j1=+pi/2, j2=-pi/2.
    spec_coinc = CollisionSpec(
        spheres={
            "a1": [((0.0, 0.0, 0.2), 0.1)],
            "a2": [((0.0, 0.0, 0.2), 0.1)],
        },
        self_collision_pairs=[("a1", "a2")],
    )
    fm_c = build_frax_robot_model(load_robot(preset_a), collision=spec_coinc)
    lpsc_c = LinkPairSelfCollision(fm_c.robot, max_rows=None, gain=10.0)
    q_coinc = jnp.asarray(fm_c.robot.default_configuration, dtype=jnp.float64)
    q_coinc = q_coinc.at[fm_c.robot.nq_floating : fm_c.robot.nq_floating + 2].set(
        jnp.array([np.pi / 2.0, -np.pi / 2.0])
    )
    Gc, hc = lpsc_c.rows(q_coinc, {})
    assert np.all(np.isfinite(np.asarray(Gc)))
    assert np.all(np.isfinite(np.asarray(hc)))
    np.testing.assert_allclose(np.asarray(Gc), 0.0, atol=1e-12)
    assert float(hc[0]) == pytest.approx(-2.0, abs=1e-9)


def test_program_cache_lru_linux_budget_and_block_programs(monkeypatch: pytest.MonkeyPatch):
    # 1. macOS/Windows fallback (map_count -> None): evicts down to max_droppable.
    cleared = {"n": 0}
    monkeypatch.setattr(bp, "map_count", lambda: None)
    monkeypatch.setattr(
        bp, "_clear_jax_caches_if_loaded", lambda: cleared.__setitem__("n", cleared["n"] + 1)
    )
    cache = bp.ProgramCache(droppable=lambda k: k != "pinned", max_droppable=2)
    cache["pinned"] = "keep"
    cache["a"] = 1
    cache["b"] = 2
    cache["c"] = 3
    _ = cache["a"]  # touch "a" so "b" is LRU
    dropped = cache.make_room()
    assert dropped == 1
    assert "pinned" in cache
    assert "b" not in cache
    assert "a" in cache and "c" in cache
    assert cleared["n"] == 1

    # 2. Linux /proc/self/maps budget exceeded: drops oldest third (>= 1) while keeping >= 1 entry,
    #    never evicting protected keys or a sole entry (Opus P0-1).
    monkeypatch.setattr(bp, "map_count", lambda: 50_000)
    cache_linux = bp.ProgramCache(droppable=lambda k: True, map_budget=40_000, max_droppable=10)
    cache_linux["only"] = 99
    assert cache_linux.make_room() == 0
    assert "only" in cache_linux
    for i in range(5):
        cache_linux[f"p{i}"] = i
    dropped_linux = cache_linux.make_room(protect=("only",))
    assert dropped_linux == 2
    assert "only" in cache_linux
    assert "p0" not in cache_linux and "p1" not in cache_linux
    assert len(cache_linux) == 4
    assert cleared["n"] == 2

    # 2b. setdefault / update / |= / pop / reserve=1 work cleanly under RLock without deadlocking.
    assert cache_linux.setdefault("only", -1) == 99
    assert cache_linux.setdefault("new_k", 123) == 123
    cache_linux.update({"u1": 1, "u2": 2})
    cache_linux |= {"u3": 3}
    assert cache_linux.pop("u1") == 1
    assert "u2" in cache_linux and "u3" in cache_linux and "new_k" in cache_linux

    # reserve=1 evicts proactively before compiling a new entry when at max_droppable.
    monkeypatch.setattr(bp, "map_count", lambda: None)
    cache_res = bp.ProgramCache(max_droppable=2)
    cache_res["x1"] = 1
    cache_res["x2"] = 2
    assert cache_res.make_room(reserve=1) == 1
    assert len(cache_res) == 1 and "x2" in cache_res

    # Linux map-budget eviction is NOT suppressed when also 1 entry over max_droppable.
    monkeypatch.setattr(bp, "map_count", lambda: 50_000)
    cache_both = bp.ProgramCache(map_budget=40_000, max_droppable=8)
    for i in range(9):
        cache_both[f"k{i}"] = i
    assert cache_both.make_room() == 3  # max(n_over=1, 9//3=3) == 3

    # 3. RowProgram / MapProgram / ScanProgram match exact reference on non-multiple length.
    from hhtools.retarget.frax_backend._jax_env import import_frax

    import_frax()
    import jax.numpy as jnp

    xs = np.arange(10, dtype=np.float64).reshape(5, 2)
    rp = bp.RowProgram(lambda row: row * 2.0 + 1.0, (np.zeros(2, dtype=np.float64),), block=4)
    np.testing.assert_allclose(rp(xs), xs * 2.0 + 1.0)

    mp = bp.MapProgram(
        lambda row, scale: row * scale,
        (np.zeros(2, dtype=np.float64),),
        consts=(np.float64(3.0),),
        block=(2, 4),
    )
    np.testing.assert_allclose(mp(xs, np.float64(3.0)), xs * 3.0)

    sp = bp.ScanProgram(
        lambda st, row: (st + row, st + row),
        jnp.zeros(2, dtype=jnp.float64),
        np.zeros(2, dtype=np.float64),
        block=3,
    )
    final_st, cum = sp(jnp.zeros(2, dtype=jnp.float64), xs)
    np.testing.assert_allclose(np.asarray(cum), np.cumsum(xs, axis=0))
    np.testing.assert_allclose(np.asarray(final_st), np.sum(xs, axis=0))
