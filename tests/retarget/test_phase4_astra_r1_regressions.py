# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""Targeted regression tests for EMR Phase 4 solver, model, pipeline, and inspection invariants."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dexterous_fixtures import (  # noqa: E402
    make_humanoid_with_hands_motion,
    write_dexterous_hand_urdf,
    write_humanoid_with_hands_urdf,
)

from hhtools.core.motion import Hierarchy, Motion  # noqa: E402
from hhtools.core.scene import SceneObject  # noqa: E402
from hhtools.retarget.dexterous import (  # noqa: E402
    ContactSolverSettings,
    DexterousHandModel,
    HandContactAnchors,
    InteractionMeshRetargeter,
    ObjectConvexParts,
    discover_robot_hands,
    hand_descendant_links,
    map_anchors_to_pads,
    unwrap_rotvec,
)
from hhtools.retarget.dexterous.contact_solver import free_weight  # noqa: E402
from hhtools.retarget.dexterous.human_hand import extract_human_hand_keypoints  # noqa: E402
from hhtools.retarget.dexterous.interaction_mesh import (  # noqa: E402
    _jax_helpers,
    _jax_so3_log_and_body_jac,
)
from hhtools.retarget.dexterous.model import (  # noqa: E402
    _link_surface_and_normals,
    derive_hand_geometry,
)
from hhtools.retarget.dexterous.parts_collision import (  # noqa: E402
    _sample_polytope_from_planes,
    bidirectional_hull_rows,
    ensure_object_part_geometry,
)
from hhtools.retarget.frax_backend import (  # noqa: E402
    FraxConfig,
    FraxPipeline,
    FraxSceneConfig,
    FraxScenePipeline,
    frax_available,
)
from hhtools.retarget.frax_backend.hoi_two_stage import (  # noqa: E402
    HandStage,
    TwoStageHOIConfig,
    _object_episodes,
    contact_blend,
    make_two_stage_body_terms,
    merge_hand_joints_into_q,
    solve_and_merge_hands_for_body_motion,
)
from hhtools.retarget.frax_backend.pipeline import _frax_model_for  # noqa: E402
from hhtools.retarget.frax_backend.smoother import gate_and_project_violated_windows  # noqa: E402
from hhtools.retarget.ik_pipeline import IKPipelineBase  # noqa: E402
from hhtools.retarget.newton_basic.scaler import ScalerConfig  # noqa: E402
from hhtools.robot.loader import load_robot  # noqa: E402
from hhtools.robot.registry import RobotPreset  # noqa: E402
from hhtools.services.robot_asset_inspection import _analyse_urdf  # noqa: E402


# --------------------------------------------------------------------------- P1-14: SO(3) Jacobian
@pytest.mark.skipif(not frax_available(), reason="JAX/FRAX not installed")
def test_kp_so3_wrist_jacobian_matches_jacfwd_at_large_angles() -> None:
    """SO(3) log residual and tangent Jacobian match jacfwd through 120° and stay != 0 at 180°."""
    import jax
    import jax.numpy as jnp

    _, aa_to_quat, quat_to_aa, quat_to_rotmat, rotmat_to_quat, _ = _jax_helpers()
    so3_log_jac = _jax_so3_log_and_body_jac()

    R_ref = jnp.asarray(Rotation.from_euler("xyz", [0.3, -0.4, 0.2]).as_matrix(), dtype=jnp.float64)
    axis = np.array([0.3, -0.6, 0.74161985], dtype=np.float64)
    axis /= np.linalg.norm(axis)

    for deg in (0.0, 45.0, 120.0, 179.5):
        R_delta = Rotation.from_rotvec(np.radians(deg) * axis).as_matrix()
        R_cur = jnp.asarray(R_delta @ np.asarray(R_ref), dtype=jnp.float64)
        e, J_ana = so3_log_jac(R_cur, R_ref)

        def _err_of_vb(vb, r_cur_val=R_cur):
            R_pert = r_cur_val @ quat_to_rotmat(aa_to_quat(vb))
            return quat_to_aa(rotmat_to_quat(R_pert @ R_ref.T))

        J_ad = jax.jacfwd(_err_of_vb)(jnp.zeros(3, dtype=jnp.float64))
        np.testing.assert_allclose(np.asarray(J_ana), np.asarray(J_ad), atol=1e-7, rtol=1e-6)
        assert float(np.linalg.norm(np.asarray(e))) == pytest.approx(np.radians(deg), abs=1e-6)

    # At exact 180°, residual magnitude must equal pi (never zero!) and Jacobian must be finite.
    R_180 = jnp.asarray(
        Rotation.from_rotvec(np.pi * axis).as_matrix() @ np.asarray(R_ref),
        dtype=jnp.float64,
    )
    e_180, J_180 = so3_log_jac(R_180, R_ref)
    assert float(np.linalg.norm(np.asarray(e_180))) == pytest.approx(np.pi, abs=1e-6)
    assert np.all(np.isfinite(np.asarray(J_180)))


# --------------------------------------------------------------------------- P1-15: unwrap_rotvec
def test_unwrap_rotvec_carries_winding_through_360_identity() -> None:
    """Continuous 350° -> 360° -> 370° sequence must not reset to 0° at identity."""
    degs = np.array([340.0, 350.0, 360.0, 370.0, 380.0], dtype=np.float64)
    raw = np.zeros((len(degs), 3), dtype=np.float64)
    for i, d in enumerate(degs):
        raw[i] = Rotation.from_rotvec([0.0, 0.0, np.radians(d)]).as_rotvec()
    # Explicitly ensure the 360° frame is exact zero (identity).
    raw[2] = 0.0
    # Start near +340° by pre-unwrapping from 0 or testing from [350°, 0°, 10°] directly.
    seq_350 = np.array(
        [
            [0.0, 0.0, np.radians(350.0)],
            [0.0, 0.0, 0.0],
            [0.0, 0.0, np.radians(10.0)],
        ],
        dtype=np.float64,
    )
    unwrapped = unwrap_rotvec(seq_350)
    np.testing.assert_allclose(
        np.degrees(unwrapped[:, 2]),
        [350.0, 360.0, 370.0],
        atol=1e-6,
    )
    # Small oscillation through 0° must stay centered around 0°.
    osc = np.array(
        [[0.0, 0.0, np.radians(10.0)], [0.0, 0.0, 0.0], [0.0, 0.0, np.radians(-10.0)]],
        dtype=np.float64,
    )
    np.testing.assert_allclose(np.degrees(unwrap_rotvec(osc)[:, 2]), [10.0, 0.0, -10.0], atol=1e-6)


# --------------------------------------------------------------------------- P1-5: outward normals
def test_sampled_pad_normals_all_point_outward_on_unit_box(tmp_path: Path) -> None:
    """All convex-hull surface normals sampled from a unit box must point outward."""
    urdf_path = tmp_path / "unit_box.urdf"
    urdf_path.write_text(
        """<?xml version="1.0"?>
<robot name="unit_box">
  <link name="box_link">
    <visual><geometry><box size="1.0 1.0 1.0"/></geometry></visual>
  </link>
</robot>
""",
        encoding="utf-8",
    )
    robot = load_robot(
        RobotPreset(
            name="unit_box", display_name="unit_box", root_dir=tmp_path, urdf_path=urdf_path
        )
    )
    pts, nrms = _link_surface_and_normals(robot, "box_link", n_samples=128)
    assert pts.shape == (128, 3)
    assert nrms.shape == (128, 3)
    dots = np.sum(pts * nrms, axis=1)
    assert np.all(dots > 0.4), f"found inward normals: min dot={dots.min()}"


# --------------------------------------------------------------------------- P1-6: cache key
def test_hand_geometry_cache_invalidates_on_mesh_edit_and_args(tmp_path: Path) -> None:
    """Editing a referenced mesh in place or changing derivation args invalidates the cache."""
    import trimesh

    mesh_path = tmp_path / "finger.stl"
    trimesh.creation.box(extents=[0.02, 0.02, 0.04]).export(str(mesh_path))
    urdf_path = tmp_path / "mesh_hand.urdf"
    urdf_path.write_text(
        """<?xml version="1.0"?>
<robot name="mesh_hand">
  <link name="right_palm">
    <visual><geometry><box size="0.06 0.06 0.02"/></geometry></visual>
  </link>
  <link name="thumb_proximal">
    <visual><geometry><box size="0.02 0.015 0.015"/></geometry></visual>
  </link>
  <joint name="thumb_mcp" type="revolute">
    <parent link="right_palm"/><child link="thumb_proximal"/>
    <origin xyz="0.02 -0.025 0.0" rpy="0 0 0"/><axis xyz="0 1 0"/>
    <limit lower="0.0" upper="1.5" effort="10" velocity="5"/>
  </joint>
  <link name="index_proximal">
    <visual><geometry><mesh filename="finger.stl"/></geometry></visual>
  </link>
  <joint name="index_mcp" type="revolute">
    <parent link="right_palm"/><child link="index_proximal"/>
    <origin xyz="0.03 0.0 0.0" rpy="0 0 0"/><axis xyz="0 1 0"/>
    <limit lower="0.0" upper="1.5" effort="10" velocity="5"/>
  </joint>
  <link name="middle_proximal">
    <visual><geometry><box size="0.03 0.015 0.015"/></geometry></visual>
  </link>
  <joint name="middle_mcp" type="revolute">
    <parent link="right_palm"/><child link="middle_proximal"/>
    <origin xyz="0.03 0.02 0.0" rpy="0 0 0"/><axis xyz="0 1 0"/>
    <limit lower="0.0" upper="1.5" effort="10" velocity="5"/>
  </joint>
</robot>
""",
        encoding="utf-8",
    )
    preset = RobotPreset(
        name="mesh_hand", display_name="mesh_hand", root_dir=tmp_path, urdf_path=urdf_path
    )
    robot = load_robot(preset)
    spec = discover_robot_hands(robot)["right"]
    cache_dir = tmp_path / "cache"

    g1 = derive_hand_geometry(robot, spec, cache_dir=cache_dir, pad_samples=16, centerline_nodes=6)
    assert g1.pad_points.shape[1] == 16
    assert g1.centerline.shape[1] == 6
    max_r1 = float(g1.capsule_radius.max())

    # Different derivation args must return different array dimensions (no stale cache hit).
    g2 = derive_hand_geometry(robot, spec, cache_dir=cache_dir, pad_samples=24, centerline_nodes=9)
    assert g2.pad_points.shape[1] == 24
    assert g2.centerline.shape[1] == 9

    # Editing the mesh in place (3x larger box) must invalidate the cached geometry.
    trimesh.creation.box(extents=[0.06, 0.06, 0.12]).export(str(mesh_path))
    g3 = derive_hand_geometry(robot, spec, cache_dir=cache_dir, pad_samples=16, centerline_nodes=6)
    assert float(g3.capsule_radius.max()) > max_r1 * 1.5


# --------------------------------------------------------------------------- P1-7: 3-finger hand
@pytest.mark.skipif(not frax_available(), reason="JAX/FRAX not installed")
def test_three_finger_hand_has_no_duplicate_self_collision_pairs(tmp_path: Path) -> None:
    """Aliased fingers on a 3-finger hand must not create same-link self-collision pairs."""
    urdf_path = tmp_path / "three_finger.urdf"
    urdf_path.write_text(
        """<?xml version="1.0"?>
<robot name="three_finger">
  <link name="right_palm">
    <visual><geometry><box size="0.06 0.06 0.02"/></geometry></visual>
  </link>
  <link name="thumb_distal">
    <visual><origin xyz="0.015 0 0"/><geometry><box size="0.03 0.014 0.014"/></geometry></visual>
  </link>
  <joint name="thumb_j" type="revolute">
    <parent link="right_palm"/><child link="thumb_distal"/>
    <origin xyz="0.03 -0.025 0"/><axis xyz="0 1 0"/>
    <limit lower="-0.5" upper="1.2" effort="5" velocity="5"/>
  </joint>
  <link name="index_distal">
    <visual><origin xyz="0.02 0 0"/><geometry><box size="0.04 0.014 0.014"/></geometry></visual>
  </link>
  <joint name="index_j" type="revolute">
    <parent link="right_palm"/><child link="index_distal"/>
    <origin xyz="0.04 0.02 0"/><axis xyz="0 1 0"/>
    <limit lower="0.0" upper="1.5" effort="5" velocity="5"/>
  </joint>
  <link name="middle_distal">
    <visual><origin xyz="0.02 0 0"/><geometry><box size="0.04 0.014 0.014"/></geometry></visual>
  </link>
  <joint name="middle_j" type="revolute">
    <parent link="right_palm"/><child link="middle_distal"/>
    <origin xyz="0.04 -0.002 0"/><axis xyz="0 1 0"/>
    <limit lower="0.0" upper="1.5" effort="5" velocity="5"/>
  </joint>
</robot>
""",
        encoding="utf-8",
    )
    robot = load_robot(
        RobotPreset(
            name="three_finger",
            display_name="three_finger",
            root_dir=tmp_path,
            urdf_path=urdf_path,
        )
    )
    spec = discover_robot_hands(robot)["right"]
    dhm = DexterousHandModel.from_robot_model(robot, spec, cache_dir=tmp_path / "cache")
    if len(dhm.self_pairs) > 0:
        lk_i = dhm.capsule_link_index[dhm.self_pairs[:, 0]]
        lk_j = dhm.capsule_link_index[dhm.self_pairs[:, 1]]
        assert not np.any(lk_i == lk_j), "same physical link paired against itself"
    # Verify KP solver runs cleanly without a permanent negative self-gap.
    kp0 = dhm.rest_keypoints()[None, :, :]
    res = InteractionMeshRetargeter(dhm).retarget(np.repeat(kp0, 3, axis=0))
    assert float(res.diagnostics["min_self_gap_mm"]) >= -0.5


# --------------------------------------------------------------------------- P1-4: mimic bounds
def test_mimic_and_polynomial_follower_limits_intersected_and_validated(tmp_path: Path) -> None:
    """Driver bounds intersect affine & polynomial follower URDF limits; merge validates stops."""
    urdf_path = tmp_path / "tight_mimic.urdf"
    urdf_path.write_text(
        """<?xml version="1.0"?>
<robot name="tight_mimic">
  <link name="right_palm"><visual><geometry><box size="0.05 0.05 0.02"/></geometry></visual></link>
  <link name="thumb_prox"><visual><geometry><box size="0.025 0.01 0.01"/></geometry></visual></link>
  <joint name="thumb_mcp" type="revolute">
    <parent link="right_palm"/><child link="thumb_prox"/>
    <origin xyz="0.02 -0.025 0"/><axis xyz="0 1 0"/>
    <limit lower="0.0" upper="1.0" effort="5" velocity="5"/>
  </joint>
  <link name="index_prox"><visual><geometry><box size="0.03 0.01 0.01"/></geometry></visual></link>
  <joint name="index_mcp" type="revolute">
    <parent link="right_palm"/><child link="index_prox"/>
    <origin xyz="0.03 0 0"/><axis xyz="0 1 0"/>
    <limit lower="0.0" upper="1.0" effort="5" velocity="5"/>
  </joint>
  <link name="index_mid"><visual><geometry><box size="0.025 0.01 0.01"/></geometry></visual></link>
  <joint name="index_pip" type="revolute">
    <parent link="index_prox"/><child link="index_mid"/>
    <origin xyz="0.03 0 0"/><axis xyz="0 1 0"/>
    <limit lower="0.0" upper="1.0" effort="5" velocity="5"/>
    <mimic joint="index_mcp" multiplier="2.0" offset="0.0"/>
  </joint>
  <link name="middle_prox"><visual><geometry><box size="0.03 0.01 0.01"/></geometry></visual></link>
  <joint name="middle_mcp" type="revolute">
    <parent link="right_palm"/><child link="middle_prox"/>
    <origin xyz="0.03 0.02 0"/><axis xyz="0 1 0"/>
    <limit lower="0.0" upper="1.0" effort="5" velocity="5"/>
  </joint>
</robot>
""",
        encoding="utf-8",
    )
    robot = load_robot(
        RobotPreset(
            name="tight_mimic",
            display_name="tight_mimic",
            root_dir=tmp_path,
            urdf_path=urdf_path,
        )
    )
    spec = discover_robot_hands(robot)["right"]
    idx_i = spec.actuated_joints.index("index_mcp")
    # Driver limit [0, 1.0] intersected with 2*q <= 1.0 -> upper bound must be 0.5!
    assert spec.joint_upper[idx_i] == pytest.approx(0.5, abs=1e-6)

    # Polynomial coupling q_fol = 2 * q_drv^2 with follower upper limit 1.0 -> drv <= sqrt(0.5).
    poly_cfg = {
        "right": {
            "palm_link": "right_palm",
            "joint_coupling": {"index_pip": {"source": "index_mcp", "polycoef": [0.0, 0.0, 2.0]}},
        }
    }
    spec_poly = discover_robot_hands(robot, hands_config=poly_cfg)["right"]
    idx_p = spec_poly.actuated_joints.index("index_mcp")
    assert spec_poly.joint_upper[idx_p] == pytest.approx(np.sqrt(0.5), abs=1e-6)

    # Merging driver=1.0 clips to 0.5 -> follower=1.0 (strictly within URDF stop).
    dof_names = robot.dof_names()
    jq = np.zeros((2, 7 + len(dof_names)), dtype=np.float32)
    th_in = np.zeros((2, spec.n_actuated), dtype=np.float64)
    th_in[:, idx_i] = [1.0, 0.8]
    merged = merge_hand_joints_into_q(jq, dof_names, {"right": spec}, {"right": th_in})
    pip_col = 7 + dof_names.index("index_pip")
    assert float(merged[:, pip_col].max()) <= 1.0 + 1e-6

    # Un-intersected spec that expands past moving_upper must be rejected at merge.
    from dataclasses import replace

    bad_hi = spec.joint_upper.copy()
    bad_hi[idx_i] = 1.0
    bad_spec = replace(spec, joint_upper=bad_hi)
    with pytest.raises(ValueError, match="exceeds URDF limits"):
        merge_hand_joints_into_q(jq, dof_names, {"right": bad_spec}, {"right": th_in})


# --------------------------------------------------------------------------- P1-19: mimic cycle
def test_robot_inspection_rejects_cyclic_and_invalid_mimic_declarations(tmp_path: Path) -> None:
    """URDF inspection must reject mimic cycles, self-mimics, and fixed-driver mimics."""
    from xml.etree import ElementTree

    cycle_xml = """<?xml version="1.0"?>
<robot name="cycle_bot">
  <link name="base"/><link name="a"/><link name="b"/><link name="f"/>
  <joint name="j_fixed" type="fixed"><parent link="base"/><child link="f"/></joint>
  <joint name="j_a" type="revolute">
    <parent link="base"/><child link="a"/><axis xyz="0 1 0"/>
    <limit lower="-1" upper="1" effort="1" velocity="1"/>
    <mimic joint="j_b" multiplier="1.0"/>
  </joint>
  <joint name="j_b" type="revolute">
    <parent link="a"/><child link="b"/><axis xyz="0 1 0"/>
    <limit lower="-1" upper="1" effort="1" velocity="1"/>
    <mimic joint="j_a" multiplier="1.0"/>
  </joint>
</robot>
"""
    res_cycle = _analyse_urdf(ElementTree.fromstring(cycle_xml))
    assert any("cycle" in e.message.lower() for e in res_cycle.errors), res_cycle.errors

    fixed_drv_xml = """<?xml version="1.0"?>
<robot name="fixed_drv_bot">
  <link name="base"/><link name="a"/><link name="f"/>
  <joint name="j_fixed" type="fixed"><parent link="base"/><child link="f"/></joint>
  <joint name="j_a" type="revolute">
    <parent link="base"/><child link="a"/><axis xyz="0 1 0"/>
    <limit lower="-1" upper="1" effort="1" velocity="1"/>
    <mimic joint="j_fixed" multiplier="1.0"/>
  </joint>
</robot>
"""
    res_fixed = _analyse_urdf(ElementTree.fromstring(fixed_drv_xml))
    assert any("actuated" in e.message.lower() for e in res_fixed.errors), res_fixed.errors


# --------------------------------------------------------------------------- P1-16: HM NaN masking
@pytest.mark.skipif(not frax_available(), reason="JAX/FRAX not installed")
def test_hm_map_anchors_masks_inactive_nans_and_rejects_active_nans(tmp_path: Path) -> None:
    """Inactive NaN anchor fields must not poison active regions mapped to the same pad."""
    robot = write_dexterous_hand_urdf(tmp_path, name="hm_nan", side="right", coupled=True)
    spec = discover_robot_hands(robot)["right"]
    dhm = DexterousHandModel.from_robot_model(robot, spec, cache_dir=tmp_path / "cache")

    # Two regions ("palm", "palm_center" -> both resolve to palm pad) where inactive one is NaN.
    anc = HandContactAnchors(
        region_names=("index_distal", "index_tip"),
        active=np.array([[True, False]], dtype=bool),
        points=np.array([[[0.08, 0.01, 0.0], [np.nan, np.nan, np.nan]]], dtype=np.float64),
        normals=np.array([[[0.0, 0.0, -1.0], [np.nan, np.nan, np.nan]]], dtype=np.float64),
        weights=np.array([[1.0, np.nan]], dtype=np.float64),
        u_frac=np.array([[0.5, np.nan]], dtype=np.float64),
    )
    mapped = map_anchors_to_pads(dhm, anc, ContactSolverSettings())
    assert np.all(np.isfinite(mapped["c"]))
    assert np.all(np.isfinite(mapped["d"]))
    assert np.all(np.isfinite(mapped["rho"]))
    assert np.all(np.isfinite(mapped["psi"]))
    assert np.all(np.isfinite(mapped["active"]))
    assert float(mapped["active"].sum()) >= 1.0

    # Active NaN must raise ValueError immediately.
    anc_bad = HandContactAnchors(
        region_names=("index_distal",),
        active=np.array([[True]], dtype=bool),
        points=np.array([[[np.nan, 0.0, 0.0]]], dtype=np.float64),
        normals=np.array([[[0.0, 0.0, -1.0]]], dtype=np.float64),
    )
    with pytest.raises(ValueError, match="non-finite"):
        map_anchors_to_pads(dhm, anc_bad, ContactSolverSettings())


# --------------------------------------------------------------------------- P1-17: failed polytope
@pytest.mark.skipif(not frax_available(), reason="JAX/FRAX not installed")
def test_failed_polytope_reconstruction_keeps_direction1_collision_active(tmp_path: Path) -> None:
    """Failed Chebyshev search emits no fictitious origin sample and does not prune Dir-1 checks."""
    import jax.numpy as jnp

    # Thin slab at x in [0.500000, 0.5000001] (infeasible Chebyshev LP), displaced +0.5m.
    eq = np.array(
        [
            [1.0, 0.0, 0.0, -0.5000001],
            [-1.0, 0.0, 0.0, 0.5000000],
            [0.0, 1.0, 0.0, -0.2],
            [0.0, -1.0, 0.0, -0.2],
            [0.0, 0.0, 1.0, -0.2],
            [0.0, 0.0, -1.0, -0.2],
        ],
        dtype=np.float64,
    )
    pts = _sample_polytope_from_planes(eq, n_samples=32)
    assert pts.shape == (0, 3)

    parts = ObjectConvexParts(
        planes_local=eq[None, :, :],
        valid_parts=np.array([True], dtype=bool),
        part_poses=np.eye(4, dtype=np.float64)[None, None, :, :],
    )
    geom = ensure_object_part_geometry(parts, n_samples=32)
    assert not np.any(geom["o_mask"])
    assert float(geom["o_rad"][0]) >= 1e5

    # Place hand directly intersecting the slab at x=0.50; Direction 1 must still fire (not pruned)!
    robot = write_dexterous_hand_urdf(tmp_path, name="thin_hit", side="right", coupled=True)
    dhm = DexterousHandModel.from_robot_model(
        robot, discover_robot_hands(robot)["right"], cache_dir=tmp_path / "cache"
    )
    x = jnp.zeros(dhm.coupled.nq, dtype=jnp.float64).at[0].set(0.5).at[3].set(1.0)
    phi_q, _, valid_q, near, _ = bidirectional_hull_rows(
        dhm,
        x,
        jnp.eye(3, dtype=jnp.float64)[None, :, :],
        jnp.zeros((1, 3), dtype=jnp.float64),
        jnp.asarray(geom["part_ok"]),
        jnp.asarray(geom["o_pts"]),
        jnp.asarray(geom["o_mask"]),
        jnp.asarray(geom["o_eq"]),
        jnp.asarray(geom["o_outer"]),
        jnp.asarray(geom["o_cen"]),
        jnp.asarray(geom["o_rad"]),
    )
    assert bool(near)
    assert bool(np.any(np.asarray(valid_q)))
    assert float(np.min(np.asarray(phi_q)[np.asarray(valid_q)])) <= 0.005


# ----------------------------------------------------------------------- P1-18: linear-time ramps
def test_free_weight_and_contact_blend_linear_time_exact() -> None:
    """Linear-time contact ramps match brute-force reference and handle large T without O(T^2)."""
    rng = np.random.default_rng(7)
    mask = np.zeros(120, dtype=bool)
    mask[10:25] = True
    mask[70:85] = True
    ramp = 8
    idx = np.flatnonzero(mask)
    expected = np.clip(
        1.0 - np.abs(np.arange(120)[:, None] - idx[None, :]).min(axis=1) / ramp, 0, 1
    )
    np.testing.assert_allclose(contact_blend(mask, ramp), expected, atol=1e-12)
    np.testing.assert_allclose(free_weight(mask, ramp), 1.0 - expected, atol=1e-12)

    # Large T = 10,000 must finish rapidly in O(T) memory.
    big = rng.random(10_000) < 0.1
    cb = contact_blend(big, 12)
    fw = free_weight(big, 12)
    assert cb.shape == (10_000,)
    assert fw.shape == (10_000,)
    np.testing.assert_allclose(cb + fw, 1.0, atol=1e-12)


# ----------------------------------------------------------------------- P1-2: normalization sync
def test_floor_normalization_and_bvh_bind_strip_sync_hand_meta() -> None:
    """Floor z_min shift and BVH leading bind-frame stripping keep hand metadata synchronized."""
    T = 5
    kp_r = np.zeros((T, 21, 3), dtype=np.float64)
    kp_r[:, :, 0] = np.linspace(0.0, 0.12, 21)[None, :]
    kp_r[:, :, 2] = 1.5
    anc_pts = np.zeros((T, 2, 3), dtype=np.float64)
    anc_pts[:, :, 2] = 1.6
    motion = Motion(
        name="floor_sync",
        hierarchy=Hierarchy(
            bone_names=["Hips", "Spine", "Spine1", "Spine2", "Spine3", "LeftUpLeg"],
            parent_names=[None, "Hips", "Spine", "Spine1", "Spine2", "Hips"],
            parent_indices=[-1, 0, 1, 2, 3, 0],
        ),
        positions=np.full((T, 6, 3), [0.0, 0.0, 0.4], dtype=np.float32),
        quaternions=np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (T, 6, 1)),
        framerate=30.0,
        up_axis="Z",
        meta={
            "hand_keypoints_right": kp_r,
            "hand_contact_anchors_right": HandContactAnchors(
                region_names=("index_distal", "thumb_distal"),
                active=np.ones((T, 2), dtype=bool),
                points=anc_pts,
                normals=np.tile(np.array([0.0, 0.0, -1.0]), (T, 2, 1)),
            ),
        },
    )
    # 1. Floor normalization subtracts z_min = 0.4 from BOTH positions AND hand meta.
    norm_f = IKPipelineBase._floor_normalize_motion(motion)
    np.testing.assert_allclose(norm_f.positions[:, :, 2], 0.0, atol=1e-5)
    np.testing.assert_allclose(norm_f.meta["hand_keypoints_right"][:, :, 2], 1.1, atol=1e-5)
    np.testing.assert_allclose(
        norm_f.meta["hand_contact_anchors_right"].points[:, :, 2], 1.2, atol=1e-5
    )

    # 2. BVH bind-frame stripping drops frame 0 from positions AND slices hand meta to T-1!
    # Make frame 0 identity (bind pose) and frames 1..T-1 rotated.
    q_bvh = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (T, 6, 1))
    q_bvh[1:, 1:] = np.array([0.7071, 0.7071, 0.0, 0.0], dtype=np.float32)
    motion_bvh = Motion(
        name="bvh_bind",
        hierarchy=motion.hierarchy,
        positions=motion.positions.copy(),
        quaternions=q_bvh,
        framerate=30.0,
        up_axis="Z",
        meta=dict(motion.meta),
    )
    dummy_pipe = SimpleNamespace(
        _ensure_z_up=IKPipelineBase._ensure_z_up,
        _floor_normalize_motion=IKPipelineBase._floor_normalize_motion,
    )
    norm_bvh = IKPipelineBase._normalize_input_motion(dummy_pipe, motion_bvh)
    assert norm_bvh.num_frames == T - 1
    assert norm_bvh.meta["hand_keypoints_right"].shape == (T - 1, 21, 3)
    assert norm_bvh.meta["hand_contact_anchors_right"].num_frames == T - 1
    hd = extract_human_hand_keypoints(norm_bvh, side="right")
    assert hd is not None and hd.num_frames == T - 1 and hd.anchors is not None


# --------------------------------------------------------------------------- P1-8 & P1-11
@pytest.mark.skipif(not frax_available(), reason="JAX/FRAX not installed")
def test_articulated_wrist_carries_stage2_spheres_and_smoother_guards_hand_body(
    tmp_path: Path,
) -> None:
    """Articulated wrist moves Stage 2 hand spheres; smoother guard catches penetration."""
    robot = write_humanoid_with_hands_urdf(tmp_path, name="art_wrist", coupled=True)
    motion = make_humanoid_with_hands_motion(num_frames=6, with_object=False)
    stage = HandStage(robot, TwoStageHOIConfig(mode="kp", enable_surface_polish=False))
    plan = stage.solve(motion)
    assert plan is not None

    model = _frax_model_for(
        robot,
        FraxConfig.from_profile("emr", floor=True, hand_retarget_mode="kp"),
        active_hand_sides=frozenset(plan.sides),
    )
    _, extra_con, _, extra_frames = make_two_stage_body_terms(
        model, plan, fps=30.0, config=stage.config, ik_map=robot.preset.ik_map
    )
    hb = next(c for c in extra_con if hasattr(c, "gap_per_frame"))
    # Spheres must attach to spec.palm_link's joint index (not an upstream ancestor!).
    for idx_s, side in enumerate(plan.sides):
        palm_j = int(model.link_frames[plan.hand_specs[side].palm_link][0])
        assert int(hb.h_joints[idx_s]) == palm_j

    # Verify smoother guard catches a hand-body penetration when it is the ONLY violation!
    T = motion.num_frames
    q_base = np.tile(model.robot.default_configuration[None, :], (T, 1))
    jq_pre = model.joint_q_from_frax_q(q_base)
    # Synthetic hand sphere far from torso in q_pre, overlapping in jq_sm.
    sph_c = np.zeros_like(extra_frames["hand_sph_c"])
    sph_r = np.full_like(extra_frames["hand_sph_r"], 0.05)
    # Evaluate gap_per_frame on jq_pre vs jq_sm where an arm joint swings into torso.
    jq_sm = jq_pre.copy()
    dof_names = robot.dof_names()
    for jn in dof_names:
        if "right_shoulder" in jn or "right_elbow" in jn:
            jq_sm[:, 7 + dof_names.index(jn)] = 1.4

    def _only_hand_body_gap(jq: np.ndarray) -> np.ndarray:
        return hb.gap_per_frame(model.frax_q_from_joint_q(jq), sph_c, sph_r)

    g_pre = _only_hand_body_gap(jq_pre)
    assert g_pre.shape[0] == T
    # Force an explicit negative violation on frame 2 in a synthetic smooth candidate via gap_fn.
    call_count = {"n": 0}

    def _gap_with_hb_drop(jq: np.ndarray) -> np.ndarray:
        g = _only_hand_body_gap(jq)
        if np.allclose(jq, jq_sm):
            g = g.copy()
            g[2, 0] = -0.05
        return g

    def _proj_cb(q_win, a, b, padded_len):
        call_count["n"] += 1
        return jq_pre[a:b].copy()

    sm_res = gate_and_project_violated_windows(jq_pre, jq_sm, _gap_with_hb_drop, _proj_cb)
    assert sm_res.violated_frames_before >= 1
    assert call_count["n"] >= 1


# --------------------------------------------------------------------------- P1-12 & P1-13
@pytest.mark.skipif(not frax_available(), reason="JAX/FRAX not installed")
def test_per_side_collision_exclusion_and_r2r_hand_mode_isolation(tmp_path: Path) -> None:
    """Only planned hand sides lose finger collision geometry; R2R isolates hand_retarget_mode."""
    robot = write_humanoid_with_hands_urdf(tmp_path, name="iso_bot", coupled=True)
    desc_r = hand_descendant_links(robot, sides=frozenset({"right"}))
    desc_l = hand_descendant_links(robot, sides=frozenset({"left"}))
    assert desc_r and desc_l and desc_r.isdisjoint(desc_l)

    cfg_auto = FraxConfig.from_profile("emr", hand_retarget_mode="auto")
    m_right_only = _frax_model_for(robot, cfg_auto, active_hand_sides=frozenset({"right"}))
    m_none = _frax_model_for(robot, cfg_auto, active_hand_sides=frozenset())
    assert m_right_only.proxies is not None and m_none.proxies is not None
    # Right fingers excluded; left fingers MUST remain present!
    assert desc_r.isdisjoint(m_right_only.proxies.capsules.keys())
    assert not desc_l.isdisjoint(m_right_only.proxies.capsules.keys())
    # No active sides -> neither hand excluded!
    assert not desc_r.isdisjoint(m_none.proxies.capsules.keys())
    assert not desc_l.isdisjoint(m_none.proxies.capsules.keys())

    # P1-13: R2R rejects explicit non-off hand_retarget_mode and overrides inherited preset mode.
    src_map = {str(k): str(k) for k in (robot.preset.ik_map or {})}
    scaler_cfg = ScalerConfig(
        human_height_assumption=1.7,
        model_height=1.45,
        root_joint="pelvis",
        joint_scales={str(k): 1.0 for k in (robot.preset.ik_map or {})},
    )
    with pytest.raises(ValueError, match="hand_retarget_mode"):
        FraxPipeline(
            robot,
            scaler_config=scaler_cfg,
            source_to_canonical=src_map,
            frax_config=FraxConfig.from_profile("emr", hand_retarget_mode="kp"),
            is_r2r=True,
        )

    # Inherited preset YAML with hand_retarget_mode="auto" is forced to "off" under is_r2r=True.
    from hhtools.retarget.frax_backend.config import frax_config_for_preset

    yaml_p = tmp_path / "robot.yaml"
    yaml_p.write_text(
        "retarget:\n  frax:\n    profile: emr\n    hand_retarget_mode: auto\n",
        encoding="utf-8",
    )
    robot.preset.meta["yaml_path"] = str(yaml_p)
    assert frax_config_for_preset(robot.preset).hand_retarget_mode == "auto"
    pipe_r2r = FraxPipeline(
        robot,
        scaler_config=scaler_cfg,
        source_to_canonical=src_map,
        frax_config=None,
        is_r2r=True,
    )
    assert pipe_r2r.frax_config.hand_retarget_mode == "off"
    assert not desc_r.isdisjoint(pipe_r2r.frax_model.proxies.capsules.keys())


# --------------------------------------------------------------------------- P1-3: scene-free HM
@pytest.mark.skipif(not frax_available(), reason="JAX/FRAX not installed")
def test_scene_free_hm_transforms_anchors_and_fixes_palm(tmp_path: Path) -> None:
    """Scene-free HM transforms anchors consistently with keypoints and fixes all 6 palm DOFs."""
    robot = write_humanoid_with_hands_urdf(tmp_path, name="sf_hm", coupled=True)
    motion = make_humanoid_with_hands_motion(num_frames=4, with_object=False)
    # Contact anchors directly on the human index tip (translated far from robot).
    kp_r = motion.meta["hand_keypoints_right"]
    anc_r = HandContactAnchors(
        region_names=("index_distal",),
        active=np.ones((4, 1), dtype=bool),
        points=kp_r[:, 8:9, :].copy(),
        normals=np.tile(np.array([0.0, 0.0, -1.0]), (4, 1, 1)),
    )
    motion.meta["hand_contact_anchors_right"] = anc_r

    model = _frax_model_for(robot, FraxConfig.from_profile("emr", hand_retarget_mode="hm"))
    jq = model.joint_q_from_frax_q(np.tile(model.robot.default_configuration[None, :], (4, 1)))
    # Shift root far away (+2.0 m in X) so untransformed human anchors would be >2m away!
    jq[:, 0] += 2.0

    merged, diag = solve_and_merge_hands_for_body_motion(robot, model, motion, jq, mode="hm")
    assert diag["status"] == "applied"
    assert diag["resolved_mode"] == "hm"
    # With anchor transformation + fixed_palm=True, contact error stays small (<< 2000 mm).
    assert diag["right_mean_contact_err_mm"] < 80.0
    # Body root and arm joints must remain unchanged by hand merge.
    np.testing.assert_allclose(merged[:, :7], jq[:, :7], atol=1e-6)


# --------------------------------------------------------------------------- P1-9: multi-object
@pytest.mark.skipif(not frax_available(), reason="JAX/FRAX not installed")
def test_multi_object_hand_transitions_partition_and_solve_per_episode(tmp_path: Path) -> None:
    """Hand switching from Object A to Object B partitions into 2 episodes and solves each."""
    obj_idx = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int64)
    blend = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0], dtype=np.float64)
    eps = _object_episodes(obj_idx, blend, n_objects=2, idle=False)
    assert eps == [(0, 4, 0), (4, 8, 1)]

    # End-to-end HandStage with 2 distinct scene objects touched in consecutive halves.
    robot = write_humanoid_with_hands_urdf(tmp_path, name="multi_obj", coupled=True)
    motion = make_humanoid_with_hands_motion(num_frames=8, with_object=False)
    kp_r = motion.meta["hand_keypoints_right"]
    pos_a = np.repeat(kp_r[0:1, 8, :] + np.array([0.0, 0.0, 0.04]), 8, axis=0).astype(np.float32)
    pos_b = np.repeat(kp_r[-1:, 8, :] + np.array([0.0, 0.0, 0.04]), 8, axis=0).astype(np.float32)
    # Move Object A far away in second half and Object B far away in first half.
    pos_a[4:] += np.array([1.5, 0.0, 0.0], dtype=np.float32)
    pos_b[:4] += np.array([-1.5, 0.0, 0.0], dtype=np.float32)
    q_id = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (8, 1))
    motion.objects = [
        SceneObject(
            name="box_a", positions=pos_a, quaternions=q_id, extents=np.full(3, 0.06, np.float32)
        ),
        SceneObject(
            name="box_b", positions=pos_b, quaternions=q_id, extents=np.full(3, 0.06, np.float32)
        ),
    ]
    from hhtools.retarget.frax_backend.objects import build_object_sdf

    sdfs = [build_object_sdf(ob, 1.0, dx=0.02, pad=0.1) for ob in motion.objects]
    obj_pos = np.stack([pos_a, pos_b], axis=1).astype(np.float64)
    obj_rot = np.broadcast_to(np.eye(3, dtype=np.float64), (8, 2, 3, 3)).copy()

    stage = HandStage(
        robot,
        TwoStageHOIConfig(
            mode="two_stage",
            enable_bimanual=False,
            enable_parts_projection=False,
        ),
    )
    plan = stage.solve(motion, object_sdfs=sdfs, object_pos=obj_pos, object_rot=obj_rot)
    assert plan is not None
    assert plan.diagnostics["right_object_episodes"] == 2


# ----------------------------------------------------------------------- P1-1: Stage 3 post-snap FK
@pytest.mark.skipif(not frax_available(), reason="JAX/FRAX not installed")
def test_stage3_refit_uses_final_snapped_joint_q(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Stage 3 refit measures palm misses against FINAL snapped joint_q, not pre-snap q_out."""
    robot = write_humanoid_with_hands_urdf(tmp_path, name="snap_s3", coupled=True)
    motion = make_humanoid_with_hands_motion(num_frames=4, with_object=True)
    from hhtools.retarget.calibration import RobotRetargetCalibration, save_calibration
    from hhtools.retarget.interaction_mesh.config import InteractionMeshPipelineConfig

    cal_path = tmp_path / "snap_s3_cal.yaml"
    save_calibration(
        RobotRetargetCalibration(
            robot=robot.preset.name,
            reference="smpl",
            calibrated_joint_q={name: 0.0 for name in robot.dof_names()},
            notes="stage3 snap test",
        ),
        cal_path,
    )
    pipe = FraxScenePipeline.from_calibration(
        robot,
        motion,
        str(cal_path),
        human_height=1.7,
        frax_config=FraxConfig.from_profile("emr", hand_retarget_mode="two_stage"),
        scene_config=FraxSceneConfig.from_profile("emr"),
        front_config=InteractionMeshPipelineConfig(clip_floor_snap=True),
    )
    captured: dict[str, np.ndarray] = {}
    orig_refit = pipe._hand_stage.refit_and_merge

    def _spy_refit(plan, frax_model, q_frax_final, joint_q, dof_names, **kwargs):
        captured["q_frax_final"] = np.asarray(q_frax_final, dtype=np.float64).copy()
        captured["expected_from_joint_q"] = np.asarray(
            frax_model.frax_q_from_joint_q(joint_q), dtype=np.float64
        )
        return orig_refit(plan, frax_model, q_frax_final, joint_q, dof_names, **kwargs)

    monkeypatch.setattr(pipe._hand_stage, "refit_and_merge", _spy_refit)
    res = pipe.run(motion)
    assert res.meta["hand_retarget"]["status"] == "applied"
    assert "q_frax_final" in captured
    np.testing.assert_allclose(
        captured["q_frax_final"], captured["expected_from_joint_q"], atol=1e-6
    )


# --------------------------------------------------------------------------- P2-4 & P2-5
def test_smplh_fingertips_extracted_without_mesh_and_kp_empty_raises(
    tmp_path: Path,
) -> None:
    """SMPL-H fingertips populate even when return_mesh=False; KP rejects (0, 21, 3)."""
    from contextlib import nullcontext

    from hhtools.bodymodels.engine import SmplxEngine
    from hhtools.bodymodels.layout import layout_for
    from hhtools.bodymodels.params import SmplMotionParams

    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def detach(self):
            return self

        def cpu(self):
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

    fake_joints = np.arange(3 * 73 * 3, dtype=np.float32).reshape(3, 73, 3) * 0.01

    engine = SmplxEngine.__new__(SmplxEngine)
    engine.family = "smplh"
    engine.gender = "neutral"
    engine.chunk_size = 64
    engine.layout = layout_for("smplh")
    engine._parents = np.array([-1] + list(range(72)), dtype=np.int64)
    engine._torch = SimpleNamespace(no_grad=nullcontext)
    engine._chunk_kwargs = lambda params, s, e: {}
    engine._model = lambda return_verts=False, **kw: SimpleNamespace(
        joints=_FakeTensor(fake_joints), vertices=None
    )

    params = SmplMotionParams(
        surface_model="smplh",
        gender="neutral",
        framerate=30.0,
        betas=np.zeros(10, dtype=np.float32),
        root_orient=np.zeros((3, 3), dtype=np.float32),
        body_pose=np.zeros((3, 63), dtype=np.float32),
        trans=np.zeros((3, 3), dtype=np.float32),
        hand_pose_left=np.zeros((3, 45), dtype=np.float32),
        hand_pose_right=np.zeros((3, 45), dtype=np.float32),
    )
    fwd = engine.forward(params, return_mesh=False)
    assert fwd.hand_tips_left is not None
    assert fwd.hand_tips_right is not None
    np.testing.assert_allclose(fwd.hand_tips_left, fake_joints[:, 63:68, :])
    np.testing.assert_allclose(fwd.hand_tips_right, fake_joints[:, 68:73, :])

    # P2-5: KP empty trajectory raises ValueError cleanly.
    if frax_available():
        robot = write_dexterous_hand_urdf(tmp_path, name="empty_kp", side="right", coupled=True)
        dhm = DexterousHandModel.from_robot_model(
            robot, discover_robot_hands(robot)["right"], cache_dir=tmp_path / "cache"
        )
        with pytest.raises(ValueError, match="zero frames"):
            InteractionMeshRetargeter(dhm).retarget(np.zeros((0, 21, 3), dtype=np.float64))


# ----------------------------------------------------------------------- P1-10: post-refit bimanual
@pytest.mark.skipif(not frax_available(), reason="JAX/FRAX not installed")
def test_stage3_refit_checks_and_reports_post_refit_bimanual_clearance(tmp_path: Path) -> None:
    """Stage 3 refit recomputes and corrects bimanual clearance at final achieved palms."""
    robot = write_humanoid_with_hands_urdf(tmp_path, name="bi_s3", coupled=True)
    motion = make_humanoid_with_hands_motion(num_frames=4, with_object=False)
    stage = HandStage(
        robot,
        TwoStageHOIConfig(
            mode="kp",
            enable_bimanual=True,
            enable_surface_polish=False,
            enable_parts_projection=False,
            bimanual_margin_mm=4.0,
        ),
    )
    plan = stage.solve(motion)
    assert plan is not None
    assert "stage1_min_inter_hand_gap_mm" in plan.diagnostics

    model = _frax_model_for(
        robot,
        FraxConfig.from_profile("emr", hand_retarget_mode="kp"),
        active_hand_sides=frozenset(plan.sides),
    )
    q_frax = np.tile(model.robot.default_configuration[None, :], (4, 1))
    jq = model.joint_q_from_frax_q(q_frax)
    merged, diag = stage.refit_and_merge(plan, model, q_frax, jq, robot.dof_names())
    assert merged.shape == jq.shape
    assert "min_inter_hand_gap_mm" in diag
    assert "bimanual_stage3_corrected" in diag
