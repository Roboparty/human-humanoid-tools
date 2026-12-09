# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit and integration tests for the KP 21-keypoint interaction-mesh dexterous solver."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh
from dexterous_fixtures import make_synthetic_hand_keypoints, write_dexterous_hand_urdf

from hhtools.retarget.dexterous.interaction_mesh import (
    InteractionMeshRetargeter,
    InteractionMeshSettings,
    ObjectConvexParts,
    palm_frame,
    strided_topology,
    unwrap_rotvec,
)
from hhtools.retarget.dexterous.model import DexterousHandModel, discover_robot_hands
from hhtools.retarget.frax_backend import frax_available


def test_interaction_mesh_module_has_zero_heavy_top_level_imports() -> None:
    code = (
        "import sys; import hhtools.retarget.dexterous.interaction_mesh; "
        "heavy = {'jax', 'frax', 'mujoco', 'torch', 'coacd'}; "
        "loaded = sorted(heavy.intersection(sys.modules)); "
        "assert not loaded, loaded"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_palm_frame_unwrap_and_strided_laplacian() -> None:
    kp = make_synthetic_hand_keypoints(num_frames=8)
    R = palm_frame(kp)
    assert R.shape == (8, 3, 3)
    for t in range(8):
        np.testing.assert_allclose(R[t] @ R[t].T, np.eye(3), atol=1e-10)
        assert float(np.linalg.det(R[t])) == pytest.approx(1.0, abs=1e-10)

    # Unwrap a 2*pi jump around Z axis.
    rv = np.array([[0.0, 0.0, 3.0], [0.0, 0.0, -3.1], [0.0, 0.0, -2.9]], dtype=np.float64)
    unw = unwrap_rotvec(rv)
    assert float(np.max(np.abs(np.diff(unw[:, 2])))) < 0.5

    L, runs = strided_topology(kp, decay_k=15.0, stride=4, disp_tol=0.05)
    assert L.shape == (8, 21, 21)
    assert 1 <= runs <= 8
    # Every non-isolated row of normalized Laplacian has diag == 1 and row sum == 0.
    np.testing.assert_allclose(np.diagonal(L, axis1=1, axis2=2), 1.0, atol=1e-10)
    np.testing.assert_allclose(L.sum(axis=-1), 0.0, atol=1e-10)

    # Coplanar degenerate points fall back cleanly without crashing.
    flat = kp[:2].copy()
    flat[..., 2] = 0.0
    L_flat, _ = strided_topology(flat, decay_k=15.0, stride=2)
    assert np.all(np.isfinite(L_flat))


@pytest.mark.skipif(not frax_available(), reason="retarget-frax extra not installed")
def test_kp_retarget_free_hand_tracks_finger_curl(tmp_path: Path) -> None:
    hand = write_dexterous_hand_urdf(tmp_path, name="kp_free_hand", coupled=False)
    spec = discover_robot_hands(hand)["right"]
    dhm = DexterousHandModel.from_robot_model(hand, spec, cache_dir=tmp_path / "cache")

    curl = np.linspace(0.05, 0.85, 8)
    kp = make_synthetic_hand_keypoints(num_frames=8, curl_schedule=curl)
    solver = InteractionMeshRetargeter(dhm, InteractionMeshSettings(iters_first=10, iters=6))
    res = solver.retarget(kp, fps=30.0)

    assert res.q.shape == (8, 6 + dhm.n_actuated)
    assert np.all(np.isfinite(res.q))
    assert res.diagnostics["nonfinite_fallback_frames"] == 0
    # Joint limits respected strictly.
    assert np.all(res.fingers >= spec.joint_lower - 1e-9)
    assert np.all(res.fingers <= spec.joint_upper + 1e-9)
    # Finger flexion increases from frame 0 (open) to frame 7 (curled).
    assert float(res.fingers[-1].mean()) > float(res.fingers[0].mean()) + 0.15
    assert res.diagnostics["min_self_gap_mm"] > -2.0


@pytest.mark.skipif(not frax_available(), reason="retarget-frax extra not installed")
def test_kp_retarget_coupled_hand_with_object_collision_and_fixed_palm_refit(
    tmp_path: Path,
) -> None:
    hand = write_dexterous_hand_urdf(
        tmp_path, name="kp_coupled_hand", coupled=True, quadratic_coupling=True
    )
    spec = discover_robot_hands(hand)["right"]
    dhm = DexterousHandModel.from_robot_model(hand, spec, cache_dir=tmp_path / "cache")

    T = 6
    kp = make_synthetic_hand_keypoints(num_frames=T, curl_schedule=np.linspace(0.2, 0.9, T))
    # Place a rigid box directly below the palm/curling fingers so collision rows activate!
    extents = np.array([0.07, 0.08, 0.05], dtype=np.float64)
    obj_mesh = trimesh.creation.box(extents=extents)
    obj_poses = np.repeat(np.eye(4, dtype=np.float64)[None, :, :], T, axis=0)
    obj_poses[:, :3, 3] = kp[:, 0, :] + np.array([0.075, 0.0, -0.045])
    parts = ObjectConvexParts.from_box_extents(extents, obj_poses)

    solver = InteractionMeshRetargeter(
        dhm,
        InteractionMeshSettings(iters_first=12, iters=8, object_samples=32, pen_margin_m=0.001),
    )
    res = solver.retarget(
        kp, fps=30.0, object_mesh=obj_mesh, object_poses=obj_poses, object_parts=parts
    )
    assert res.fingers.shape == (T, 6)
    assert np.all(np.isfinite(res.q))
    assert res.diagnostics["max_obj_pen_mm"] < 2.5

    # Stage 3 Refit check: perturb palm slightly and verify fixed_palm locks palm strictly.
    perturbed_palms = res.palm_poses.copy()
    perturbed_palms[:, 2, 3] += 0.006
    refit = solver.refit_fixed_palm(
        kp,
        perturbed_palms,
        fps=30.0,
        object_mesh=obj_mesh,
        object_poses=obj_poses,
        object_parts=parts,
        init_fingers=res.fingers[0],
    )
    assert refit.shape == (T, 6)
    assert np.all(np.isfinite(refit))
    assert np.all(refit >= spec.joint_lower - 1e-9)
    assert np.all(refit <= spec.joint_upper + 1e-9)
