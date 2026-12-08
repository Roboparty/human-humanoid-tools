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


def test_object_feedback_handoff_slow_motion_and_static_prop() -> None:
    fps = 30.0
    # 1. Left-only -> right-only hand-off with zero bimanual overlap:
    #    moving the free hand 120 mm while the grasping hand stands still must not move the object.
    T = 40
    raw_pos = np.zeros((T, 1, 3), dtype=np.float64)
    raw_pos[:, 0, 0] = np.linspace(0.0, 0.04, T)  # object moves gently during hand-off
    raw_rot = np.tile(np.eye(3), (T, 1, 1, 1))
    hand_pos = np.zeros((T, 2, 3), dtype=np.float64)
    hand_rot = np.tile(np.eye(3), (T, 2, 1, 1))
    # Left hand grasps [0..20) and stays at raw_pos[0]; right hand is FREE and moves 120 mm!
    hand_pos[:20, 0] = raw_pos[0, 0]
    hand_pos[:20, 1] = raw_pos[0, 0] + np.column_stack(
        [np.linspace(0.0, 0.12, 20), np.zeros(20), np.zeros(20)]
    )
    # Right hand grasps [20..40) and stays fixed; left hand is FREE and moves 120 mm!
    hand_pos[20:, 1] = raw_pos[20, 0]
    hand_pos[20:, 0] = raw_pos[20, 0] + np.column_stack(
        [np.linspace(0.0, 0.12, 20), np.zeros(20), np.zeros(20)]
    )
    contact = np.zeros((T, 2, 1), dtype=bool)
    contact[:20, 0, 0] = True
    contact[20:, 1, 0] = True
    res_ho = refine_grasped_object_poses(
        raw_pos,
        raw_rot,
        hand_pos,
        hand_rot,
        contact,
        fps,
        config=ObjectFeedbackConfig(rest_hold=False, ramp_s=0.0, max_pos_correction_m=0.08),
    )
    # During [0..20) and [20..40), the grasping hand is stationary, so refined object stays
    # strictly stationary (0.0 mm drag from the free hand's 120 mm sweep) and carries the
    # prior correction smoothly across the 19->20 hand-off without snapping back to raw.
    assert float(np.ptp(res_ho.refined_pos[:20, 0], axis=0).max()) < 1e-12
    assert float(np.ptp(res_ho.refined_pos[20:, 0], axis=0).max()) < 1e-12
    np.testing.assert_allclose(
        res_ho.refined_pos[20, 0] - res_ho.refined_pos[19, 0],
        raw_pos[20, 0] - raw_pos[19, 0],
        atol=1e-12,
    )

    # 1b. Exact left -> both -> right carry at 10 mm/frame must have zero transition lag.
    T_c = 30
    rp_c = np.zeros((T_c, 1, 3), dtype=np.float64)
    rp_c[:, 0, 0] = 0.01 * np.arange(T_c)
    rr_c = np.tile(np.eye(3), (T_c, 1, 1, 1))
    hp_c = np.zeros((T_c, 2, 3), dtype=np.float64)
    hp_c[:, 0] = rp_c[:, 0] + np.array([0.0, 0.1, 0.0])
    hp_c[:, 1] = rp_c[:, 0] + np.array([0.0, -0.1, 0.0])
    hr_c = np.tile(np.eye(3), (T_c, 2, 1, 1))
    cm_c = np.zeros((T_c, 2, 1), dtype=bool)
    cm_c[:10, 0, 0] = True
    cm_c[10:20, :, 0] = True
    cm_c[20:, 1, 0] = True
    res_carry = refine_grasped_object_poses(rp_c, rr_c, hp_c, hr_c, cm_c, fps)
    assert res_carry.max_pos_delta_m < 1e-12

    # 1c. Brief 2-frame single-hand dropout inside a two-hand carry does not break continuity,
    #     AND if the released hand moves 80 mm sideways during those 2 frames it does NOT drag.
    cm_drop = np.ones((T_c, 2, 1), dtype=bool)
    cm_drop[14:16, 1, 0] = False
    hp_drop = hp_c.copy()
    hp_drop[14:16, 1, 1] += 0.08  # released hand moves 80 mm sideways during dropout
    res_drop = refine_grasped_object_poses(rp_c, rr_c, hp_drop, hr_c, cm_drop, fps)
    assert res_drop.grasp_feedback_frames == T_c
    assert float(np.max(np.abs(res_drop.refined_pos[:, 0, 1]))) < 1e-9

    # 1d. 1-frame and 2-frame bimanual overlap hand-offs preserve an established 40 mm correction.
    for ov in (1, 2):
        cm_ov = np.zeros((T_c, 2, 1), dtype=bool)
        cm_ov[: 12 + ov, 0, 0] = True
        cm_ov[12:, 1, 0] = True
        hp_ov = hp_c.copy()
        # Start shift after the 2-frame anchor so established correction is exactly 40 mm.
        hp_ov[2:10, :, 1] += np.linspace(0.0, 0.04, 8)[:, None]
        hp_ov[10:, :, 1] += 0.04
        res_ov = refine_grasped_object_poses(
            rp_c,
            rr_c,
            hp_ov,
            hr_c,
            cm_ov,
            fps,
            config=ObjectFeedbackConfig(rest_hold=False, ramp_s=0.0, max_pos_correction_m=0.08),
        )
        assert res_ov.grasp_feedback_frames == T_c
        # Established +40 mm correction must survive the short overlap into right-hand carry.
        assert float(res_ov.refined_pos[11, 0, 1]) == pytest.approx(0.04, abs=1e-6)
        assert float(res_ov.refined_pos[15, 0, 1]) == pytest.approx(0.04, abs=1e-6)

    # 1e. Short final hand-off tail before release preserves the episode release ramp.
    T_rel = 30
    rp_rel = np.zeros((T_rel, 1, 3), dtype=np.float64)
    rp_rel[:, 0, 0] = 0.01 * np.arange(T_rel)
    hp_rel = np.zeros((T_rel, 2, 3), dtype=np.float64)
    hp_rel[:, 0] = rp_rel[:, 0] + np.array([0.0, 0.1, 0.0])
    hp_rel[:, 1] = rp_rel[:, 0] + np.array([0.0, -0.1, 0.0])
    hp_rel[2:10, :, 1] += np.linspace(0.0, 0.04, 8)[:, None]
    hp_rel[10:, :, 1] += 0.04
    cm_rel = np.zeros((T_rel, 2, 1), dtype=bool)
    # 16f left, 2f bimanual overlap, 2f right-only tail, then release at frame 20
    cm_rel[:18, 0, 0] = True
    cm_rel[16:20, 1, 0] = True
    res_rel = refine_grasped_object_poses(
        rp_rel,
        rr_c,
        hp_rel,
        hr_c,
        cm_rel,
        fps,
        config=ObjectFeedbackConfig(rest_hold=False, ramp_s=0.15, max_pos_correction_m=0.08),
    )
    # Correction must taper down cleanly before frame 20 (NOT stay at 40 mm and drop to 0 in 1f).
    assert float(res_rel.refined_pos[19, 0, 1]) < 0.015
    assert float(res_rel.refined_pos[19, 0, 1]) < float(res_rel.refined_pos[18, 0, 1])

    # 1f. Hand-off during the acquisition ramp must carry pre-ramp correction (no double-ramp):
    #     both disjoint (0-overlap) and bimanual-overlap hand-offs reach full 40 mm plateau.
    hp_acq = np.zeros((T_rel, 2, 3), dtype=np.float64)
    hp_acq[:, 0] = rp_rel[:, 0] + np.array([0.0, 0.1, 0.0])
    hp_acq[:, 1] = rp_rel[:, 0] + np.array([0.0, -0.1, 0.0])
    hp_acq[6:9, :, 1] += np.linspace(0.0, 0.04, 3)[:, None]
    hp_acq[9:, :, 1] += 0.04
    cm_disjoint = np.zeros((T_rel, 2, 1), dtype=bool)
    cm_disjoint[4:9, 0, 0] = True
    cm_disjoint[9:28, 1, 0] = True
    cm_unint = np.zeros((T_rel, 2, 1), dtype=bool)
    cm_unint[4:28, 0, 0] = True
    cfg_acq = ObjectFeedbackConfig(rest_hold=False, ramp_s=0.30, max_pos_correction_m=0.08)
    res_disjoint = refine_grasped_object_poses(
        rp_rel, rr_c, hp_acq, hr_c, cm_disjoint, fps, config=cfg_acq
    )
    res_unint = refine_grasped_object_poses(
        rp_rel, rr_c, hp_acq, hr_c, cm_unint, fps, config=cfg_acq
    )
    # Monotonic across frame-9 hand-off (no dip) and reaches full 40 mm plateau (frames 13..18).
    assert float(res_disjoint.refined_pos[9, 0, 1]) > float(res_disjoint.refined_pos[8, 0, 1])
    np.testing.assert_allclose(res_disjoint.refined_pos[13:19, 0, 1], 0.04, atol=1e-5)
    np.testing.assert_allclose(res_disjoint.refined_pos, res_unint.refined_pos, atol=1e-5)

    # Overlapping bimanual hand-off mid-motion during acquisition ramp also has exact parity.
    hp_mid = np.zeros((T_rel, 2, 3), dtype=np.float64)
    hp_mid[:, 0] = rp_rel[:, 0] + np.array([0.0, 0.1, 0.0])
    hp_mid[:, 1] = rp_rel[:, 0] + np.array([0.0, -0.1, 0.0])
    hp_mid[6:13, :, 1] += np.linspace(0.0, 0.04, 7)[:, None]
    hp_mid[13:, :, 1] += 0.04
    cm_ov = np.zeros((T_rel, 2, 1), dtype=bool)
    cm_ov[4:11, 0, 0] = True
    cm_ov[9:28, 1, 0] = True
    res_ov = refine_grasped_object_poses(rp_rel, rr_c, hp_mid, hr_c, cm_ov, fps, config=cfg_acq)
    res_ov_un = refine_grasped_object_poses(
        rp_rel, rr_c, hp_mid, hr_c, cm_unint, fps, config=cfg_acq
    )
    np.testing.assert_allclose(res_ov.refined_pos[13:19, 0, 1], 0.04, atol=1e-5)
    np.testing.assert_allclose(res_ov.refined_pos, res_ov_un.refined_pos, atol=1e-5)

    # 2. Sustained slow motion (0.04 m/s for 600 frames), 38 mm 30-frame slide, AND long
    #    1,920-frame tracks with 31 mm translation / 0.151 rad rotation must NOT trigger rest_hold.
    slide_pos = np.zeros((30, 1, 3), dtype=np.float64)
    slide_pos[:, 0, 0] = np.linspace(0.0, 0.038, 30)
    res_slide = refine_grasped_object_poses(
        slide_pos,
        np.tile(np.eye(3), (30, 1, 1, 1)),
        np.zeros((30, 0, 3)),
        np.zeros((30, 0, 3, 3)),
        np.zeros((30, 0, 1), dtype=bool),
        fps,
        config=ObjectFeedbackConfig(rest_hold=True, rest_max_disp_m=0.03),
    )
    assert res_slide.rest_hold_frames == 0
    assert np.allclose(res_slide.refined_pos, slide_pos, atol=1e-12)

    T_long = 1920
    # Slow all-rest 1,920-frame tracks with a localized 31 mm / 0.151 rad bump peaking strictly
    # off coarse stride indices (speed << 0.05 m/s so all 1,920 frames pass speed gate).
    idx_l = np.arange(T_long, dtype=np.float64)
    bump = np.exp(-0.5 * ((idx_l - 713.0) / 80.0) ** 2)
    long_pos = np.zeros((T_long, 1, 3), dtype=np.float64)
    long_pos[:, 0, 0] = 0.031 * bump
    long_rot_id = np.tile(np.eye(3), (T_long, 1, 1, 1))
    res_long_p = refine_grasped_object_poses(
        long_pos,
        long_rot_id,
        np.zeros((T_long, 0, 3)),
        np.zeros((T_long, 0, 3, 3)),
        np.zeros((T_long, 0, 1), dtype=bool),
        fps,
        config=ObjectFeedbackConfig(rest_hold=True, rest_max_disp_m=0.03),
    )
    assert res_long_p.rest_hold_frames == 0

    from scipy.spatial.transform import Rotation as _Rot

    angles_long = 0.151 * bump
    long_rot = _Rot.from_rotvec(np.column_stack([np.zeros(T_long), np.zeros(T_long), angles_long]))
    res_long_r = refine_grasped_object_poses(
        np.zeros((T_long, 1, 3), dtype=np.float64),
        long_rot.as_matrix()[:, None, :, :],
        np.zeros((T_long, 0, 3)),
        np.zeros((T_long, 0, 3, 3)),
        np.zeros((T_long, 0, 1), dtype=bool),
        fps,
        config=ObjectFeedbackConfig(rest_hold=True, rest_max_rot_rad=0.15),
    )
    assert res_long_r.rest_hold_frames == 0
    T_slow = 600
    slow_pos = np.zeros((T_slow, 1, 3), dtype=np.float64)
    slow_pos[:, 0, 0] = 0.04 * (np.arange(T_slow) / fps)
    slow_rot = np.tile(np.eye(3), (T_slow, 1, 1, 1))
    res_slow = refine_grasped_object_poses(
        slow_pos,
        slow_rot,
        np.zeros((T_slow, 2, 3)),
        np.tile(np.eye(3), (T_slow, 2, 1, 1)),
        np.zeros((T_slow, 2, 1), dtype=bool),
        fps,
        config=ObjectFeedbackConfig(rest_hold=True, max_pos_correction_m=0.08),
    )
    assert res_slow.rest_hold_frames == 0
    assert np.allclose(res_slow.refined_pos, slow_pos, atol=1e-12)

    # 3. Static prop (zero raw object motion) touched by a moving hand must NOT be dragged.
    T_st = 20
    st_pos = np.zeros((T_st, 1, 3), dtype=np.float64)
    st_rot = np.tile(np.eye(3), (T_st, 1, 1, 1))
    st_hand = np.zeros((T_st, 2, 3), dtype=np.float64)
    st_hand[:, 0, 0] = np.linspace(0.0, 0.06, T_st)
    st_contact = np.zeros((T_st, 2, 1), dtype=bool)
    st_contact[:, 0, 0] = True
    res_st = refine_grasped_object_poses(
        st_pos,
        st_rot,
        st_hand,
        np.tile(np.eye(3), (T_st, 2, 1, 1)),
        st_contact,
        fps,
        config=ObjectFeedbackConfig(rest_hold=False),
    )
    assert res_st.grasp_feedback_frames == 0
    assert np.allclose(res_st.refined_pos, st_pos, atol=1e-12)
