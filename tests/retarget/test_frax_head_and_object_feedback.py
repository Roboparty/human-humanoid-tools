"""Unit tests for multi-slice head clearance and rigid grasp object feedback (Phase 3)."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
import trimesh
from scipy.spatial.transform import Rotation

from hhtools.retarget.frax_backend.head_clearance import (
    head_clearance_points,
    head_slice_points_from_vertices,
)
from hhtools.retarget.frax_backend.object_feedback import (
    ObjectFeedbackConfig,
    refine_grasped_object_poses,
)


def test_head_and_object_feedback_have_zero_heavy_top_level_imports() -> None:
    code = (
        "import sys; "
        "import hhtools.retarget.frax_backend.head_clearance; "
        "import hhtools.retarget.frax_backend.object_feedback; "
        "heavy = {'jax', 'frax', 'mujoco', 'torch', 'coacd'}; "
        "loaded = sorted(heavy.intersection(sys.modules)); "
        "assert not loaded, loaded"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_head_slice_points_covers_visor_perimeter_and_crown() -> None:
    # Asymmetric helmet with protruding visor along +X and crown at +Z.
    skull = trimesh.creation.icosphere(subdivisions=2, radius=0.10)
    visor = trimesh.creation.box(extents=(0.08, 0.14, 0.04))
    visor.apply_translation([0.11, 0.0, 0.02])
    helmet = trimesh.util.concatenate([skull, visor])
    pts = head_slice_points_from_vertices(
        np.asarray(helmet.vertices, dtype=np.float64), n_slices=3, points_per_slice=8
    )
    assert pts.ndim == 2 and pts.shape[1] == 3
    assert 10 <= len(pts) <= 3 * 8 + 2
    # Protruding visor tip (+x ~ 0.15) and crown apex (+z ~ 0.10) are captured!
    assert float(pts[:, 0].max()) >= 0.145
    assert float(pts[:, 2].max()) >= 0.095
    assert float(pts[:, 2].min()) <= -0.05


def test_head_clearance_points_on_toy_mujoco_model(tmp_path) -> None:
    pytest.importorskip("mujoco")
    from frax_toy_robot import write_toy_robot

    from hhtools.retarget.interaction_mesh.mujoco_scene import MujocoScene

    toy = write_toy_robot(tmp_path / "toy_head")
    scene = MujocoScene.from_robot(toy)
    pts = head_clearance_points(scene.model, n_slices=3, points_per_slice=8)
    assert len(pts) >= 4
    assert all(p.semantic == "head_clearance" for p in pts)
    # On toy_humanoid the head geom is fixed-joint fused onto torso; verify crown height captured.
    assert any(p.local_offset[2] > 0.25 for p in pts)


def test_rigid_grasp_feedback_bimanual_carry_and_rest_hold_provenance() -> None:
    T = 40
    fps = 30.0
    rng = np.random.default_rng(123)

    # Frames [0, 12): object rests on table with 3 mm mocap jitter.
    # Frames [12, 32): bimanual carry where robot hands hold the box 2 cm higher than raw track.
    # Frames [32, 40): object rests again with jitter.
    raw_pos = np.zeros((T, 1, 3), dtype=np.float64)
    raw_rot = np.broadcast_to(np.eye(3), (T, 1, 3, 3)).copy()
    raw_pos[:12, 0] = np.array([0.4, 0.0, 0.50]) + rng.normal(scale=0.002, size=(12, 3))
    for t in range(12, 32):
        frac = (t - 12) / 19.0
        raw_pos[t, 0] = [0.4 + 0.3 * frac, 0.0, 0.50 + 0.25 * np.sin(np.pi * frac)]
        raw_rot[t, 0] = Rotation.from_euler("z", 0.3 * frac).as_matrix()
    raw_pos[32:, 0] = np.array([0.7, 0.0, 0.50]) + rng.normal(scale=0.002, size=(8, 3))

    # Two robot hands flanking the box in Y, offset +0.025 m in Z during the carry [12, 32).
    hand_pos = np.zeros((T, 2, 3), dtype=np.float64)
    hand_rot = np.broadcast_to(np.eye(3), (T, 2, 3, 3)).copy()
    for t in range(T):
        r = raw_rot[t, 0]
        lift = 0.025 if (15 <= t < 29) else 0.0
        hand_pos[t, 0] = raw_pos[t, 0] + r @ np.array([0.0, 0.15, lift])
        hand_pos[t, 1] = raw_pos[t, 0] + r @ np.array([0.0, -0.15, lift])
        hand_rot[t, 0] = r
        hand_rot[t, 1] = r

    contact = np.zeros((T, 2, 1), dtype=bool)
    contact[12:32, :, 0] = True

    raw_pos_before = raw_pos.copy()
    res = refine_grasped_object_poses(
        raw_pos,
        raw_rot,
        hand_pos,
        hand_rot,
        contact,
        fps,
        config=ObjectFeedbackConfig(rest_hold=True, max_pos_correction_m=0.05),
    )
    # Input arrays are strictly unmutated.
    assert np.array_equal(raw_pos, raw_pos_before)
    assert np.array_equal(res.raw_pos, raw_pos_before)
    assert res.changed is True
    assert res.grasp_feedback_frames == 20
    assert res.rest_hold_frames >= 12
    # During rest [0..6], jitter is collapsed to constant median pose.
    assert float(np.std(res.refined_pos[:6, 0], axis=0).max()) < 1e-12
    # During carry, refined object tracks the lifted robot hands closely (reduced hand-box drift).
    raw_hand_err = np.linalg.norm(
        0.5 * (hand_pos[16:28, 0] + hand_pos[16:28, 1]) - res.raw_pos[16:28, 0], axis=-1
    )
    ref_hand_err = np.linalg.norm(
        0.5 * (hand_pos[16:28, 0] + hand_pos[16:28, 1]) - res.refined_pos[16:28, 0], axis=-1
    )
    assert float(ref_hand_err.mean()) < float(raw_hand_err.mean())
    # Clamping invariant holds strictly.
    assert res.max_pos_delta_m <= 0.05 + 1e-9

    # Metadata explicitly separates raw_object_poses and refined_object_poses!
    meta = res.to_meta_dict(object_names=["largebox"])
    assert "raw_object_poses" in meta and "refined_object_poses" in meta
    assert not np.allclose(
        meta["raw_object_poses"]["positions"], meta["refined_object_poses"]["positions"]
    )


def test_head_clearance_covers_visual_visor_and_uses_rest_world_up() -> None:
    mujoco = pytest.importorskip("mujoco")

    # Head with a 50 mm collision sphere AND a non-colliding visual visor reaching +105 mm forward,
    # mounted on a body rotated 90 deg around X so body-local Y is world-up (not local Z!).
    xml = """
    <mujoco>
      <worldbody>
        <body name="head_link" pos="0 0 1.5" quat="0.7071068 0.7071068 0 0">
          <geom name="head_col" type="sphere" size="0.05" contype="1" conaffinity="1"/>
          <geom name="head_visor" type="box" pos="0.085 0 0" size="0.02 0.03 0.04"
                contype="0" conaffinity="0"/>
        </body>
      </worldbody>
    </mujoco>
    """
    mj_model = mujoco.MjModel.from_xml_string(xml)
    pts = head_clearance_points(mj_model, n_slices=3, points_per_slice=8)
    assert len(pts) >= 10
    offsets = np.stack([p.local_offset for p in pts], axis=0)
    # Visual visor reaches x = 0.085 + 0.02 = 0.105 m; must be captured (not truncated at 0.05 m).
    assert float(offsets[:, 0].max()) >= 0.100
    # Body rotated +90 deg around X -> rest world-up is local +Y (crown/chin at y ~ +-0.05).
    assert float(offsets[:, 1].max()) >= 0.045
    assert float(offsets[:, 1].min()) <= -0.045
