# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for EMR Phase 4 Step 4: HM contact solver, SDF polish, projection, and bimanual."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from dexterous_fixtures import make_synthetic_hand_keypoints, write_dexterous_hand_urdf

from hhtools.retarget.dexterous import (
    ContactAnchoredRetargeter,
    ContactSolverSettings,
    DexterousHandModel,
    HandContactAnchors,
    HumanHandData,
    InteractionMeshRetargeter,
    InteractionMeshSettings,
    ObjectConvexParts,
    PartsProjectionSettings,
    SurfacePolishSettings,
    bidirectional_hull_rows,
    build_local_pseudo_object_planes,
    discover_robot_hands,
    ensure_object_part_geometry,
    hand_gap_mm,
    info_smooth_deltas,
    left_from_mirrored,
    mirror_points,
    mirror_pose,
    other_hand_capsules,
    polish_hand_trajectory,
    project_parts_trajectory,
    solve_bimanual_alternating,
)
from hhtools.retarget.frax_backend import frax_available


def _load_hand(
    tmp_path: Path,
    *,
    coupled: bool = False,
    quadratic: bool = False,
    side: str = "right",
) -> DexterousHandModel:
    robot = write_dexterous_hand_urdf(
        tmp_path,
        name=f"hand_{side}_{'c' if coupled else 'f'}_{'q' if quadratic else 'l'}",
        side=side,
        coupled=coupled,
        quadratic_coupling=quadratic,
    )
    hands = discover_robot_hands(robot)
    assert side in hands
    return DexterousHandModel.from_robot_model(robot, hands[side], use_cache=False)


def test_zero_heavy_top_level_imports_all_dexterous_modules() -> None:
    """Importing the full dexterous package must not pull in jax, frax, mujoco, torch, or coacd."""
    code = (
        "import sys; "
        "import hhtools.retarget.dexterous; "
        "bad = [m for m in ('jax', 'frax', 'mujoco', 'torch', 'coacd') if m in sys.modules]; "
        "assert not bad, f'unexpected heavy imports: {bad}'"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr


def test_info_smooth_deltas_matches_dense_normal_equations() -> None:
    """Banded Cholesky solveh_banded matches exact dense normal equations to < 1e-10."""
    rng = np.random.default_rng(7)
    T, nv = 12, 9
    deltas = rng.normal(0.0, 0.05, size=(T, nv))
    hessians = np.empty((T, nv, nv), dtype=np.float64)
    for t in range(T):
        A = rng.normal(0.0, 1.0, size=(nv, nv))
        hessians[t] = A.T @ A + 0.5 * np.eye(nv)
    w_prior = rng.uniform(1.0, 5.0, size=(nv,))
    lam = 150.0

    got = info_smooth_deltas(deltas, hessians, w_prior, lam)

    N = T * nv
    M = np.zeros((N, N), dtype=np.float64)
    rhs = np.zeros(N, dtype=np.float64)
    for t in range(T):
        Ht = 0.5 * (hessians[t] + hessians[t].T) + 1e-6 * np.eye(nv)
        b0 = t * nv
        M[b0 : b0 + nv, b0 : b0 + nv] += Ht
        rhs[b0 : b0 + nv] += Ht @ deltas[t]
    W = np.diag(w_prior)
    D = np.zeros(((T - 2) * nv, N), dtype=np.float64)
    for t in range(1, T - 1):
        r0 = (t - 1) * nv
        D[r0 : r0 + nv, (t - 1) * nv : t * nv] = W
        D[r0 : r0 + nv, t * nv : (t + 1) * nv] = -2.0 * W
        D[r0 : r0 + nv, (t + 1) * nv : (t + 2) * nv] = W
    M += lam * (D.T @ D)
    expected = np.linalg.solve(M, rhs).reshape(T, nv)

    np.testing.assert_allclose(got, expected, atol=1e-10, rtol=1e-10)


@pytest.mark.skipif(not frax_available(), reason="retarget-frax extra not installed")
def test_bidirectional_hull_rows_analytic_jacobian_matches_jacfwd(tmp_path: Path) -> None:
    """Both Direction 1 (hand vs obj) and Direction 2 (obj vs hand) match jacfwd."""
    from hhtools.retarget.frax_backend._jax_env import configure_jax

    configure_jax()
    import jax
    import jax.numpy as jnp

    hand = _load_hand(tmp_path, coupled=True, quadratic=True, side="right")
    obj_pose = np.eye(4, dtype=np.float64)[None, :, :]
    # Box overlapping fingers along +X (fingers span x in [0.075, 0.15]).
    obj_pose[0, :3, 3] = [0.095, 0.0, -0.015]
    obj_parts = ObjectConvexParts.from_box_extents((0.05, 0.05, 0.05), obj_pose)
    geom = ensure_object_part_geometry(obj_parts)

    x0 = np.zeros(hand.nq, dtype=np.float64)
    x0[3] = 1.0
    x0[7:] = 0.25
    x0_j = jnp.asarray(x0, dtype=jnp.float64)
    Rp = jnp.asarray(obj_parts.part_poses[0, :, :3, :3], dtype=jnp.float64)
    tp = jnp.asarray(obj_parts.part_poses[0, :, :3, 3], dtype=jnp.float64)
    part_ok = jnp.asarray(geom["part_ok"], dtype=jnp.float64)
    o_pts = jnp.asarray(geom["o_pts"], dtype=jnp.float64)
    o_mask = jnp.asarray(geom["o_mask"], dtype=jnp.bool_)
    o_eq = jnp.asarray(geom["o_eq"], dtype=jnp.float64)
    o_outer = jnp.asarray(geom["o_outer"], dtype=jnp.bool_)
    o_cen = jnp.asarray(geom["o_cen"], dtype=jnp.float64)
    o_rad = jnp.asarray(geom["o_rad"], dtype=jnp.float64)

    _, G_analytic, valid, _, _ = bidirectional_hull_rows(
        hand, x0_j, Rp, tp, part_ok, o_pts, o_mask, o_eq, o_outer, o_cen, o_rad
    )
    valid_np = np.asarray(valid, dtype=bool)
    assert valid_np.sum() >= 8

    # Autodiff of phi(integrate(x0, v)) at v=0; note G = -d(phi)/dv.
    def phi_of_v(v):
        xv = hand.coupled.integrate(x0_j, v, 1.0)
        return bidirectional_hull_rows(
            hand, xv, Rp, tp, part_ok, o_pts, o_mask, o_eq, o_outer, o_cen, o_rad
        )[0]

    J_ad = np.asarray(jax.jacfwd(phi_of_v)(jnp.zeros(hand.nv, dtype=jnp.float64)))
    G_got = np.asarray(G_analytic)
    err = np.max(np.abs(G_got[valid_np] + J_ad[valid_np]))
    assert err < 1e-10, f"Bidirectional hull Jacobian mismatch: {err}"


@pytest.mark.skipif(not frax_available(), reason="retarget-frax extra not installed")
def test_hm_contact_solver_reduces_contact_error_with_pseudo_and_real_object(
    tmp_path: Path,
) -> None:
    """HM contact solver drives fingertips onto anchors with both pseudo-object and convex parts."""
    hand = _load_hand(tmp_path, coupled=True, quadratic=True, side="right")
    T = 8
    kp = make_synthetic_hand_keypoints(num_frames=T, curl_schedule=np.linspace(0.25, 0.55, T))

    # Rigid box grasped underneath the palm/curling fingers.
    box_ext = (0.05, 0.06, 0.045)
    obj_poses = np.broadcast_to(np.eye(4, dtype=np.float64), (T, 4, 4)).copy()
    obj_poses[:, :3, 3] = kp[:, 0, :] + np.array([0.075, 0.0, -0.042])

    # Anchors on box faces matching palm (+Z top), thumb (+Y), index & middle (+X / -Z).
    c_palm = obj_poses[:, :3, 3] + np.array([-0.015, 0.0, 0.0225])
    c_thumb = obj_poses[:, :3, 3] + np.array([-0.010, 0.030, 0.005])
    c_index = obj_poses[:, :3, 3] + np.array([0.025, 0.015, 0.002])
    c_middle = obj_poses[:, :3, 3] + np.array([0.025, -0.005, 0.002])
    pts = np.stack([c_palm, c_thumb, c_index, c_middle], axis=1)
    nrms = np.broadcast_to(
        np.array([[0.0, 0.0, -1.0], [0.0, -1.0, 0.0], [-1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])[None],
        (T, 4, 3),
    ).copy()
    active = np.ones((T, 4), dtype=bool)
    anchors = HandContactAnchors(
        region_names=("palm", "thumb_distal", "index_distal", "middle_distal"),
        active=active,
        points=pts,
        normals=nrms,
    )
    _, _, outer, has_o = build_local_pseudo_object_planes(anchors)
    assert has_o.shape == (T,)
    assert np.all(has_o > 0.5)
    assert outer.any()

    human = HumanHandData(
        side="right",
        keypoints=kp,
        fps=30.0,
        source="meta_keypoints",
        anchors=anchors,
    )

    retargeter = ContactAnchoredRetargeter(
        hand, ContactSolverSettings(max_iters=10, output_sg_window=5)
    )
    # 1. Without object mesh (automatic LocalPseudoObject).
    res_pseudo = retargeter.retarget(human, object_parts=None)
    assert res_pseudo.q.shape == (T, 6 + hand.n_actuated)
    assert np.all(np.isfinite(res_pseudo.q))
    assert np.all(res_pseudo.fingers >= hand.spec.joint_lower - 1e-9)
    assert np.all(res_pseudo.fingers <= hand.spec.joint_upper + 1e-9)
    assert res_pseudo.diagnostics["object_source"] == "pseudo_object"
    assert res_pseudo.diagnostics["mean_contact_err_mm"] < 25.0

    # 2. With real Phase 3 ConvexPartDecomposition adapted to ObjectConvexParts.
    from hhtools.retarget.frax_backend.convex_parts import decompose_convex_parts

    decomp = decompose_convex_parts(
        vertices=None, box_half_extents=0.5 * np.asarray(box_ext, dtype=np.float64)
    )
    adapted = ObjectConvexParts.from_convex_part_decomposition(decomp, obj_poses)
    assert adapted.num_parts == 1
    assert adapted.planes_local.shape == (1, 6, 4)

    res_real = retargeter.retarget(human, object_parts=adapted)
    assert np.all(np.isfinite(res_real.q))
    assert res_real.diagnostics["object_source"] == "convex_parts"
    assert res_real.diagnostics["max_pen_mm"] < 5.0
    assert res_real.diagnostics["mean_contact_err_mm"] < 25.0


@pytest.mark.skipif(not frax_available(), reason="retarget-frax extra not installed")
def test_surface_polish_reduces_sdf_penetration(tmp_path: Path) -> None:
    """SDF surface polish reduces hand penetration into a real Phase 3 ObjectSDF box."""
    from types import SimpleNamespace

    from hhtools.retarget.frax_backend.objects import build_object_sdf

    hand = _load_hand(tmp_path, coupled=False, side="right")
    T = 8
    box_ext = np.array([0.06, 0.08, 0.04], dtype=np.float64)
    obj_spec = SimpleNamespace(mesh_path=None, extents=box_ext, scale=1.0)
    sdf = build_object_sdf(obj_spec, 1.0, dx=0.004, pad=0.06)

    # Fingers span x in [0.075, 0.15], z in [-0.006, 0.006]; box at z=-0.014 penetrates deeply.
    q_init = np.zeros((T, 6 + hand.n_actuated), dtype=np.float64)
    obj_poses = np.broadcast_to(np.eye(4, dtype=np.float64), (T, 4, 4)).copy()
    obj_poses[:, :3, 3] = np.array([0.095, 0.0, -0.014])

    for mode in ("info", "sg"):
        res = polish_hand_trajectory(
            hand,
            q_init,
            sdf,
            obj_poses,
            settings=SurfacePolishSettings(
                iters=6,
                passes=2,
                tol_mm=0.5,
                total_t_m=0.025,
                step_t_m=0.008,
                smooth_mode=mode,
            ),
        )
        assert res.q.shape == q_init.shape
        assert np.all(np.isfinite(res.q))
        assert res.diagnostics["max_depth_before_mm"] > 5.0
        assert res.diagnostics["max_depth_after_mm"] < 0.5 * res.diagnostics["max_depth_before_mm"]


@pytest.mark.skipif(not frax_available(), reason="retarget-frax extra not installed")
def test_bidirectional_parts_projection_reduces_penetration(tmp_path: Path) -> None:
    """project_parts_trajectory cuts bidirectional hull penetration with/without preset samples."""
    hand = _load_hand(tmp_path, coupled=True, quadratic=True, side="right")
    T = 6
    obj_poses = np.broadcast_to(np.eye(4, dtype=np.float64), (T, 4, 4)).copy()
    obj_poses[:, :3, 3] = np.array([0.095, 0.0, -0.014])

    # 1. With precomputed part_samples_local (from_box_extents).
    obj_parts = ObjectConvexParts.from_box_extents((0.06, 0.08, 0.04), obj_poses)
    q_init = np.zeros((T, 6 + hand.n_actuated), dtype=np.float64)

    res = project_parts_trajectory(
        hand,
        q_init,
        obj_parts,
        settings=PartsProjectionSettings(
            iters=6, tol_mm=0.25, total_t_m=0.03, step_t_m=0.01, info_smooth=True
        ),
    )
    assert np.all(np.isfinite(res.q))
    assert res.active_frames.all()
    assert res.diagnostics["max_pen_before_mm"] > 5.0
    assert res.diagnostics["max_pen_after_mm"] < 0.35 * res.diagnostics["max_pen_before_mm"]

    # 2. Without preset part_samples_local (reconstructed via Chebyshev LP + HalfspaceIntersection).
    obj_parts_no_samples = ObjectConvexParts(
        planes_local=obj_parts.planes_local,
        valid_parts=obj_parts.valid_parts,
        part_poses=obj_parts.part_poses,
        outer_plane_mask=obj_parts.outer_plane_mask,
        part_samples_local=None,
        part_samples_mask=None,
    )
    res2 = project_parts_trajectory(
        hand,
        q_init,
        obj_parts_no_samples,
        settings=PartsProjectionSettings(
            iters=6, tol_mm=0.25, total_t_m=0.03, step_t_m=0.01, info_smooth=False
        ),
    )
    assert res2.diagnostics["max_pen_after_mm"] < 0.35 * res2.diagnostics["max_pen_before_mm"]


@pytest.mark.skipif(not frax_available(), reason="retarget-frax extra not installed")
def test_bimanual_mirror_and_alternating_clearance(tmp_path: Path) -> None:
    """Mirror utilities round-trip cleanly and alternating clearance separates colliding hands."""
    pts = np.array([[0.12, -0.05, 0.33], [-0.04, 0.2, -0.1]], dtype=np.float64)
    np.testing.assert_allclose(mirror_points(mirror_points(pts)), pts, atol=1e-12)

    T_pose = np.eye(4, dtype=np.float64)
    T_pose[:3, 3] = [0.2, 0.3, -0.1]
    T_mir = mirror_pose(T_pose)
    assert np.isclose(np.linalg.det(T_mir[:3, :3]), 1.0, atol=1e-12)
    np.testing.assert_allclose(mirror_pose(T_mir), T_pose, atol=1e-12)

    q_m = np.array([[0.1, 0.2, 0.3, 0.1, -0.2, 0.05, 0.4, -0.3]], dtype=np.float64)
    q_l = left_from_mirrored(q_m, joint_names=("j0", "j1"), negated_joints=("j0",))
    assert np.isclose(q_l[0, 0], -0.1)
    assert np.isclose(q_l[0, 6], -0.4)
    assert np.isclose(q_l[0, 7], -0.3)

    right_hand = _load_hand(tmp_path, coupled=False, side="right")
    left_hand = _load_hand(tmp_path, coupled=False, side="left")
    T = 6
    kp_r = make_synthetic_hand_keypoints(num_frames=T, curl_schedule=np.full(T, 0.2))
    kp_l = kp_r.copy()
    # Mirror Y locally around wrist so left hand has mirrored layout while overlapping right hand.
    kp_l[..., 1] = 2.0 * kp_r[:, 0:1, 1] - kp_r[..., 1]
    # Shift slightly apart in Z by 4 mm so capsule separation direction is well-conditioned.
    kp_r = kp_r + np.array([0.0, 0.0, 0.002])[None, None, :]
    kp_l = kp_l + np.array([0.0, 0.0, -0.002])[None, None, :]

    st = InteractionMeshSettings(
        iters_first=8, warmup_iters_first=4, iters=6, wrist_pos_bound_m=0.08, output_sg_window=3
    )
    ret_r = InteractionMeshRetargeter(right_hand, st)
    ret_l = InteractionMeshRetargeter(left_hand, st)

    # Verify other_hand_capsules half-split radii contract directly.
    q_zero_r = np.zeros((T, 6 + right_hand.n_actuated), dtype=np.float64)
    q_zero_l = np.zeros((T, 6 + left_hand.n_actuated), dtype=np.float64)
    gap_zero = hand_gap_mm(right_hand, q_zero_r, left_hand, q_zero_l)
    assert float(gap_zero.min()) < 0.0
    obs = other_hand_capsules(right_hand, q_zero_r, left_hand, q_zero_l, margin_mm=4.0)
    assert obs["p0"].shape[0] == T
    assert np.all(obs["r"] >= 0.0)

    res_r, res_l, diag = solve_bimanual_alternating(
        right_hand,
        left_hand,
        lambda oh: ret_r.retarget(kp_r, fps=30.0, other_hand_capsules=oh),
        lambda oh: ret_l.retarget(kp_l, fps=30.0, other_hand_capsules=oh),
        margin_mm=4.0,
        max_rounds=2,
    )
    assert diag["bimanual_rounds"] >= 1
    assert diag["min_inter_hand_gap_before_mm"] < 0.0
    assert diag["min_inter_hand_gap_after_mm"] > diag["min_inter_hand_gap_before_mm"] + 2.0
    assert np.all(np.isfinite(res_r.q)) and np.all(np.isfinite(res_l.q))
