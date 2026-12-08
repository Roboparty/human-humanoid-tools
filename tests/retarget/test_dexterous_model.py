# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for DexterousHandModel, CoupledFrax, auto-discovery, and disk caching."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from dexterous_fixtures import write_dexterous_hand_urdf, write_humanoid_with_hands_urdf

from hhtools.retarget.dexterous.model import (
    DexterousHandModel,
    JointCoupling,
    derive_hand_geometry,
    discover_robot_hands,
    hand_descendant_links,
    resolve_joint_couplings,
)
from hhtools.retarget.frax_backend import frax_available
from hhtools.robot.base import JointInfo, RobotPreset
from hhtools.robot.loader import load_robot


def test_dexterous_model_has_zero_heavy_top_level_imports() -> None:
    code = (
        "import sys; import hhtools.retarget.dexterous.model; "
        "heavy = {'jax', 'frax', 'mujoco', 'torch', 'coacd'}; "
        "loaded = sorted(heavy.intersection(sys.modules)); "
        "assert not loaded, loaded"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_joint_coupling_horner_transitive_and_cycle_rejection() -> None:
    jc = JointCoupling(source="mcp", polycoef=(0.05, 0.9, 0.25))
    x = np.array([0.0, 0.5, 1.0])
    np.testing.assert_allclose(jc.value(x), 0.05 + 0.9 * x + 0.25 * x * x)
    np.testing.assert_allclose(jc.deriv(x), 0.9 + 0.5 * x)

    # Transitive linear mimic chain: dip -> pip -> mcp
    joints = [
        JointInfo("mcp", "revolute", "palm", "prox"),
        JointInfo(
            "pip",
            "revolute",
            "prox",
            "mid",
            mimic_joint="mcp",
            mimic_multiplier=1.2,
            mimic_offset=0.1,
        ),
        JointInfo(
            "dip",
            "revolute",
            "mid",
            "dist",
            mimic_joint="pip",
            mimic_multiplier=0.5,
            mimic_offset=-0.05,
        ),
    ]
    resolved = resolve_joint_couplings(joints)
    assert resolved["dip"].source == "mcp"
    np.testing.assert_allclose(resolved["dip"].polycoef, (0.0, 0.6))

    # Cyclic mimic raises ValueError
    cyc = [
        JointInfo(
            "a", "revolute", "p", "c1", mimic_joint="b", mimic_multiplier=1.0, mimic_offset=0.0
        ),
        JointInfo(
            "b", "revolute", "c1", "c2", mimic_joint="a", mimic_multiplier=1.0, mimic_offset=0.0
        ),
    ]
    with pytest.raises(ValueError, match="cyclic"):
        resolve_joint_couplings(cyc)


def test_discover_robot_hands_auto_explicit_and_graceful_fallback(tmp_path: Path) -> None:
    # 1. Standalone 15-DoF fully actuated hand without tip links (synthetic tip offsets)
    hand_free = write_dexterous_hand_urdf(
        tmp_path, name="free_hand", coupled=False, include_tip_links=False
    )
    specs_free = discover_robot_hands(hand_free)
    assert set(specs_free) == {"right"}
    sp = specs_free["right"]
    assert sp.discovery_source == "auto_topology"
    assert sp.n_moving == 15 and sp.n_actuated == 15
    assert len(sp.keypoint_map.links) == 21
    # Synthetic distal tip offsets must be strictly non-zero along +X.
    for tip_i in (4, 8, 12, 16, 20):
        assert sp.keypoint_map.tip_offsets_local[tip_i, 0] > 0.01

    # 2. Underactuated 6-DoF hand with quadratic polynomial overrides (DH116S-style)
    hand_quad = write_dexterous_hand_urdf(
        tmp_path, name="rp_hand_toy", coupled=True, quadratic_coupling=True
    )
    specs_quad = discover_robot_hands(hand_quad)
    assert set(specs_quad) == {"right"}
    sp_q = specs_quad["right"]
    assert sp_q.discovery_source == "explicit_config"
    assert sp_q.n_moving == 15 and sp_q.n_actuated == 6
    expanded = sp_q.expand_moving_angles(np.full(6, 0.5))
    assert expanded["rh_index_pip_joint"] == pytest.approx(0.02 + 0.95 * 0.5 + 0.18 * 0.25)

    # 3. Full humanoid with left & right 5-finger hands
    hum = write_humanoid_with_hands_urdf(
        tmp_path, name="hum_hands", coupled=True, compile_mjcf=False
    )
    specs_hum = discover_robot_hands(hum)
    assert set(specs_hum) == {"left", "right"}
    assert specs_hum["right"].n_actuated == 6
    assert specs_hum["left"].n_actuated == 6
    desc = hand_descendant_links(hum)
    assert "rh_index_distal" in desc and "lh_thumb_proximal" in desc
    assert "right_wrist_link" not in desc and "pelvis" not in desc

    # 4. Two-finger gripper (<3 branches) gracefully returns {}
    grip_xml = """<?xml version="1.0"?>
<robot name="two_finger">
  <link name="palm"/>
  <link name="f1"/><link name="f2"/>
  <joint name="j1" type="revolute">
    <parent link="palm"/><child link="f1"/><axis xyz="0 1 0"/>
    <limit lower="0" upper="1" effort="1" velocity="1"/>
  </joint>
  <joint name="j2" type="revolute">
    <parent link="palm"/><child link="f2"/><axis xyz="0 1 0"/>
    <limit lower="0" upper="1" effort="1" velocity="1"/>
  </joint>
</robot>"""
    gp = tmp_path / "two_finger.urdf"
    gp.write_text(grip_xml, encoding="utf-8")
    g_model = load_robot(
        RobotPreset(name="two_finger", display_name="Two Finger", root_dir=tmp_path, urdf_path=gp),
        compile_mjcf=False,
    )
    assert discover_robot_hands(g_model) == {}


def test_hand_geometry_derivation_and_npz_disk_cache(tmp_path: Path) -> None:
    hand = write_dexterous_hand_urdf(tmp_path, name="cache_hand", coupled=False)
    spec = discover_robot_hands(hand)["right"]
    cdir = tmp_path / "hand_cache"

    g1 = derive_hand_geometry(hand, spec, cache_dir=cdir, use_cache=True)
    assert len(list(cdir.glob("*.npz"))) == 1
    assert len(list(cdir.glob("*.json"))) == 1
    assert g1.pad_points.shape[0] == len(g1.pad_links)
    assert g1.capsule_radius.min() >= 0.004
    assert g1.palm_hull_eq.shape[1] == 4
    assert g1.link_hull_pts.shape[0] >= 10

    g2 = derive_hand_geometry(hand, spec, cache_dir=cdir, use_cache=True)
    assert g2.content_hash == g1.content_hash
    np.testing.assert_array_equal(g2.pad_points, g1.pad_points)
    np.testing.assert_array_equal(g2.capsule_p0, g1.capsule_p0)
    np.testing.assert_array_equal(g2.link_hull_eq, g1.link_hull_eq)


@pytest.mark.skipif(not frax_available(), reason="retarget-frax extra not installed")
def test_coupled_frax_analytic_jacobian_matches_autodiff_for_quadratic_coupling(
    tmp_path: Path,
) -> None:
    import jax
    import jax.numpy as jnp

    hand = write_dexterous_hand_urdf(
        tmp_path, name="quad_jac_hand", coupled=True, quadratic_coupling=True
    )
    spec = discover_robot_hands(hand)["right"]
    dhm = DexterousHandModel.from_robot_model(hand, spec, cache_dir=tmp_path / "cache")
    assert dhm.n_actuated == 6
    assert dhm.nq == 13 and dhm.nv == 12

    q_quat = np.array([0.85, 0.25, -0.35, 0.30], dtype=np.float64)
    q_quat /= np.linalg.norm(q_quat)
    theta = np.array([0.4, 0.35, 0.5, 0.6, 0.45, 0.3], dtype=np.float64)
    x = jnp.asarray(np.concatenate([[0.12, -0.08, 0.45], q_quat, theta]))

    P, Jv, Jw, orig = dhm.coupled.link_poses_and_jacobians(x)
    # Check distal index link (driven by quadratic coupling on index_mcp_joint!).
    l_idx = dhm.link_index["rh_index_distal"]
    p_loc = jnp.array([0.012, 0.004, -0.003], dtype=jnp.float64)

    def world_pt(v):
        xn = dhm.coupled.integrate(x, v, 1.0)
        Tl = dhm.coupled.link_poses(xn)[l_idx]
        return Tl[:3, :3] @ p_loc + Tl[:3, 3]

    J_ad = jax.jacfwd(world_pt)(jnp.zeros(dhm.nv, dtype=jnp.float64))
    pw = P[l_idx, :3, :3] @ p_loc + P[l_idx, :3, 3]
    r = pw - orig[l_idx]
    skew = jnp.array(
        [[0.0, -r[2], r[1]], [r[2], 0.0, -r[0]], [-r[1], r[0], 0.0]], dtype=jnp.float64
    )
    J_an = Jv[l_idx] - skew @ Jw[l_idx]
    assert float(jnp.max(jnp.abs(J_an - J_ad))) < 1e-12

    # Check reduced hand spheres in palm frame.
    sph = dhm.hand_spheres_in_palm_frame(np.tile(theta, (5, 1)), max_spheres=16)
    assert sph.shape == (5, 16, 4)
    assert np.all(sph[..., 3] > 0.0)
