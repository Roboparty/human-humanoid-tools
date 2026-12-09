# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests for TeleopEngine (body + bilateral hands + wire schema + offline replay)."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from hhtools.retarget.frax_backend import missing_frax_dependencies
from hhtools.retarget.teleop import (
    TeleopConfig,
    TeleopEngine,
    TeleopFrame,
)


def _frax_available() -> bool:
    return not missing_frax_dependencies()


def test_teleop_package_zero_heavy_top_level_imports() -> None:
    """Importing the entire hhtools.retarget.teleop package leaves heavy backends unloaded."""
    code = (
        "import importlib, pkgutil, sys, hhtools.retarget.teleop as pkg; "
        "mods = [m.name for m in pkgutil.iter_modules(pkg.__path__, pkg.__name__ + '.')]; "
        "[importlib.import_module(m) for m in mods]; "
        "heavy = [m for m in ('jax','frax','mujoco','torch','coacd','trimesh','elastiqp') "
        "if m in sys.modules]; assert not heavy, heavy"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr


def test_wire_config_and_frame_validation() -> None:
    cfg = TeleopConfig.from_wire_dict(
        {"mode": "five_point", "hands": "auto", "nominal_fps": 90.0, "human_height_m": 1.75}
    )
    assert cfg.mode == "five_point"
    assert cfg.resolved_locomotion().human_height_m == pytest.approx(1.75)

    with pytest.raises(ValueError, match="invalid teleop mode"):
        TeleopConfig.from_wire_dict({"mode": "ten_point"})
    with pytest.raises(ValueError, match="nominal_fps"):
        TeleopConfig.from_wire_dict({"nominal_fps": 5000.0})

    frame = TeleopFrame.from_wire_dict(
        {
            "seq": 7,
            "dt": 1.0 / 60.0,
            "poses": {
                "HMD": {"pos": [0.0, 0.0, 1.6], "quat": [0.0, 0.0, 0.0, 1.0]},
                "LeftController": [[0.2, 0.3, 1.2], [0.0, 0.0, 0.0, 1.0]],
            },
            "hands": {"right": np.zeros((21, 3)).tolist()},
        }
    )
    assert frame.seq == 7
    assert "head" in frame.poses
    assert "left_wrist" in frame.poses
    assert frame.right_hand_kp is not None and frame.right_hand_kp.shape == (21, 3)

    # Strict bool parsing ("false" -> False) and wire freeze_gc always disabled.
    cfg_strict = TeleopConfig.from_wire_dict(
        {"enable_floor": "false", "align_rotations_to_rest": "false", "freeze_gc": True}
    )
    assert cfg_strict.resolved_locomotion().enable_floor is False
    assert cfg_strict.resolved_locomotion().align_rotations_to_rest is False
    assert cfg_strict.freeze_gc is False
    assert TeleopConfig.from_wire_dict({}).resolved_locomotion().align_rotations_to_rest is True

    # Malformed numeric / container / duplicate-alias payloads raise ValueError (never TypeError).
    with pytest.raises(ValueError, match="shape"):
        TeleopFrame.from_wire_dict({"poses": {"head": {"pos": [1.0, 2.0]}}})
    with pytest.raises(ValueError, match="shape"):
        TeleopFrame.from_wire_dict({"hands": {"left": [[0.0, 0.0, 0.0]]}})
    for bad_msg in (
        {"seq": [1], "poses": {}},
        {"dt": {}, "poses": {}},
        {"seq": float("inf"), "poses": {}},
        {"dt": -0.01, "poses": {}},
        {"poses": {"head": {"pos": {"x": 1.0}}}},
        {"poses": {"HMD": {"pos": [0, 0, 1.6]}, "head": {"pos": [0, 0, 1.5]}}},
    ):
        with pytest.raises(ValueError):
            TeleopFrame.from_wire_dict(bad_msg)


@pytest.mark.skipif(not _frax_available(), reason="JAX/FRAX not installed")
def test_teleop_engine_body_and_bilateral_hands_replay_and_causality(tmp_path) -> None:
    """Full TeleopEngine runs body + bilateral coupled hands with 0 recompiles and causality."""
    from dexterous_fixtures import (
        make_humanoid_with_hands_motion,
        write_humanoid_with_hands_urdf,
    )

    robot = write_humanoid_with_hands_urdf(tmp_path, name="eng_hands", coupled=True)
    motion = make_humanoid_with_hands_motion(num_frames=16, with_object=False)

    engine = TeleopEngine(robot, TeleopConfig(mode="four_point", hands_mode="auto", nominal_fps=60.0))
    warm = engine.warmup("all", warmup_steps=2)
    assert set(warm["hands"]["sides"]) == {"left", "right"}
    assert set(warm["locomotion"]["modes"]) == {"full", "five_point", "four_point"}

    ret, summary = engine.replay_motion(
        motion,
        mode="full",
        vary_dts=[1.0 / 30.0, 1.0 / 60.0, 1.0 / 90.0, 1.0 / 120.0],
    )
    assert ret.joint_q.shape == (16, 7 + len(engine.dof_names))
    assert np.all(np.isfinite(ret.joint_q))
    assert summary.recompiles_after_warmup == 0
    assert summary.nonfinite_fallbacks == 0
    assert summary.count == 15
    assert set(ret.meta["teleop_hands_sides"]) == {"left", "right"}

    # Wire-dict step roundtrip via timestamp deltas.
    engine.reset()
    r0 = engine.step(
        TeleopFrame.from_wire_dict(
            {
                "seq": 100,
                "timestamp": 10.000,
                "poses": {"head": {"pos": [0.0, 0.0, 1.6]}},
            }
        )
    )
    r1 = engine.step(
        TeleopFrame.from_wire_dict(
            {
                "seq": 101,
                "timestamp": 10.020,
                "poses": {"head": {"pos": [0.01, 0.0, 1.6]}},
            }
        )
    )
    wire = r1.to_wire_dict()
    assert wire["type"] == "pose"
    assert wire["seq"] == 101
    assert wire["dt"] == pytest.approx(0.02, abs=1e-4)
    assert len(wire["joint_q"]) == 7 + len(engine.dof_names)
    assert r0.compile_count == r1.compile_count


@pytest.mark.skipif(not _frax_available(), reason="JAX/FRAX not installed")
def test_hand_omission_holds_pose_and_wire_ankle_toe_remain_distinct(tmp_path) -> None:
    """Omitting one/both hands holds curled pose cleanly; wire left_ankle + left_toe stay distinct."""
    from dexterous_fixtures import write_humanoid_with_hands_urdf

    robot = write_humanoid_with_hands_urdf(tmp_path, name="hold_dex", coupled=True)
    engine = TeleopEngine(robot, TeleopConfig(mode="full", hands_mode="auto", nominal_fps=60.0))
    engine.warmup("full", warmup_steps=2)

    dt = 1.0 / 60.0
    geom = engine.locomotion.geometry
    # Wire frame with BOTH left_ankle and left_toe must NOT overwrite left_ankle with left_toe.
    ankle_pos = geom.slot_rest_pos["left_ankle"].copy()
    toe_pos = ankle_pos + np.array([0.14, 0.0, -0.02])
    frame_ft = TeleopFrame.from_wire_dict(
        {
            "seq": 1,
            "dt": dt,
            "poses": {
                "left_ankle": {"pos": ankle_pos.tolist(), "quat": [0, 0, 0, 1]},
                "left_toe": {"pos": toe_pos.tolist(), "quat": [0, 0, 0, 1]},
            },
        }
    )
    assert "left_ankle" in frame_ft.poses and "left_foot" in frame_ft.poses
    engine.step(frame_ft)
    assert "left_ankle" in engine.conditioner._slots
    assert "left_foot" in engine.conditioner._slots
    assert np.allclose(engine.conditioner._slots["left_ankle"].last_valid_pos, ankle_pos, atol=1e-6)
    assert np.allclose(engine.conditioner._slots["left_foot"].last_valid_pos, toe_pos, atol=1e-6)

    # Curl both hands smoothly in palm frame, then omit left hand, then omit both hands.
    l_cs = engine.hands._sides["left"]
    r_cs = engine.hands._sides["right"]
    l_curl = l_cs.rest_kp.copy()
    r_curl = r_cs.rest_kp.copy()
    # Pull fingertips inward toward palm center so joints curl away from zero.
    for tip_i in (4, 8, 12, 16, 20):
        l_curl[tip_i] = l_curl[0] + 0.35 * (l_curl[tip_i] - l_curl[0])
        r_curl[tip_i] = r_curl[0] + 0.35 * (r_curl[tip_i] - r_curl[0])

    dof_idx = {name: 7 + i for i, name in enumerate(engine.dof_names)}
    l_dofs = [dof_idx[n] for n in l_cs.moving_joint_names if n in dof_idx]
    r_dofs = [dof_idx[n] for n in r_cs.moving_joint_names if n in dof_idx]
    assert l_dofs and r_dofs

    base_poses = {
        s: (geom.slot_rest_pos[s].copy(), geom.slot_rest_rot_xyzw[s].copy())
        for s in ("head", "pelvis", "left_wrist", "right_wrist")
        if s in geom.slot_rest_pos
    }
    res_curled = None
    for i in range(15):
        res_curled = engine.step(
            TeleopFrame(
                poses=base_poses,
                dt=dt,
                left_hand_kp=l_curl,
                right_hand_kp=r_curl,
                hands_in_palm_frame=True,
                seq=10 + i,
            )
        )
    assert res_curled is not None
    l_q_curled = res_curled.joint_q[l_dofs].copy()
    r_q_curled = res_curled.joint_q[r_dofs].copy()
    assert float(np.max(np.abs(l_q_curled))) > 0.10
    assert float(np.max(np.abs(r_q_curled))) > 0.10

    # Omit ONLY left hand -> left fingers hold exact curled angles (do NOT snap to 0)!
    res_omit_l = engine.step(
        TeleopFrame(
            poses=base_poses,
            dt=dt,
            left_hand_kp=None,
            right_hand_kp=r_curl,
            hands_in_palm_frame=True,
            seq=30,
        )
    )
    assert np.allclose(res_omit_l.joint_q[l_dofs], l_q_curled, atol=1e-6)
    assert "left" in res_omit_l.hand_sides_active

    # Omit BOTH hands -> both hands hold cleanly (do NOT snap to 0)!
    res_omit_both = engine.step(
        TeleopFrame(
            poses=base_poses,
            dt=dt,
            left_hand_kp=None,
            right_hand_kp=None,
            hands_in_palm_frame=True,
            seq=31,
        )
    )
    assert np.allclose(res_omit_both.joint_q[l_dofs], l_q_curled, atol=1e-6)
    assert np.allclose(res_omit_both.joint_q[r_dofs], res_omit_l.joint_q[r_dofs], atol=1e-6)

    # Resume left hand with open pose -> transition obeys max_joint_velocity (no jump)!
    res_resume = engine.step(
        TeleopFrame(
            poses=base_poses,
            dt=dt,
            left_hand_kp=l_cs.rest_kp,
            right_hand_kp=None,
            hands_in_palm_frame=True,
            seq=32,
        )
    )
    max_step = engine.hands.config.max_joint_velocity * dt + 0.05
    assert float(np.max(np.abs(res_resume.joint_q[l_dofs] - l_q_curled))) <= max_step


@pytest.mark.skipif(not _frax_available(), reason="JAX/FRAX not installed")
def test_replay_motion_hand_extraction_is_strictly_causal(tmp_path) -> None:
    """Corrupting the final frame's hand keypoints with NaN must NOT alter any earlier frame."""
    import copy

    from dexterous_fixtures import (
        make_humanoid_with_hands_motion,
        write_humanoid_with_hands_urdf,
    )

    robot = write_humanoid_with_hands_urdf(tmp_path, name="causal_dex", coupled=True)
    motion_a = make_humanoid_with_hands_motion(num_frames=12, with_object=False)
    motion_b = copy.deepcopy(motion_a)

    # Corrupt ONLY the final frame (index 11) of right hand keypoints / positions to NaN.
    if "hand_keypoints_right" in motion_b.meta:
        kp_r = np.asarray(motion_b.meta["hand_keypoints_right"], dtype=np.float64).copy()
        kp_r[-1] = np.nan
        motion_b.meta["hand_keypoints_right"] = kp_r
    else:
        pos_b = np.asarray(motion_b.positions, dtype=np.float64).copy()
        for bi, bname in enumerate(motion_b.hierarchy.bone_names):
            if str(bname).lower().startswith("right_"):
                pos_b[-1, bi] = np.nan
        motion_b.positions = pos_b

    engine = TeleopEngine(robot, TeleopConfig(mode="four_point", hands_mode="auto", nominal_fps=60.0))
    ret_a, _ = engine.replay_motion(motion_a, mode="four_point")
    ret_b, _ = engine.replay_motion(motion_b, mode="four_point")

    assert "right" in ret_a.meta["teleop_hands_sides"]
    assert "right" in ret_b.meta["teleop_hands_sides"]
    assert np.array_equal(ret_a.joint_q[:11], ret_b.joint_q[:11])
    assert np.all(np.isfinite(ret_b.joint_q))


@pytest.mark.skipif(not _frax_available(), reason="JAX/FRAX not installed")
def test_default_replay_aligns_non_urdf_bone_frames_and_keeps_robot_upright(tmp_path) -> None:
    """Default replay aligns BVH-like rotated bone axes (and non-zero heading) so root stays upright."""
    import math
    from pathlib import Path

    from hhtools.core.hierarchy import Hierarchy
    from hhtools.core.motion import Motion
    from hhtools.retarget.teleop.filters import quat_mul_xyzw, quat_rotate_vec_xyzw
    from frax_toy_robot import write_toy_robot

    robot = write_toy_robot(tmp_path)
    # Build a synthetic human standing upright facing +Y (yaw = +90 deg) whose local bone axes
    # are rotated +90 deg around X (matching Y-up BVH bone frames, which would knock the robot
    # 90 deg onto its side without rest-pose alignment!).
    bones = ["pelvis", "head", "left_wrist", "right_wrist", "left_ankle", "right_ankle"]
    parents = [None, "pelvis", "pelvis", "pelvis", "pelvis", "pelvis"]
    T = 16
    pos = np.zeros((T, len(bones), 3), dtype=np.float32)
    # Facing +Y: left is -X, right is +X.
    pos[:, 0] = [0.0, 0.0, 0.95]
    pos[:, 1] = [0.0, 0.0, 1.65]
    pos[:, 2] = [-0.28, 0.10, 1.15]
    pos[:, 3] = [0.28, 0.10, 1.15]
    pos[:, 4] = [-0.12, 0.0, 0.08]
    pos[:, 5] = [0.12, 0.0, 0.08]
    # Add gentle forward walk along +Y.
    pos[:, :, 1] += np.linspace(0.0, 0.15, T, dtype=np.float32)[:, None]

    q_yaw90 = np.array([0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4)], dtype=np.float64)
    q_bvh_local = np.array([math.sin(math.pi / 4), 0.0, 0.0, math.cos(math.pi / 4)], dtype=np.float64)
    q_bone = quat_mul_xyzw(q_yaw90, q_bvh_local).astype(np.float32)
    quats = np.broadcast_to(q_bone, (T, len(bones), 4)).copy()

    motion = Motion(
        name="bvh_rotated_upright",
        hierarchy=Hierarchy(
            bone_names=bones,
            parent_indices=np.array([-1, 0, 0, 0, 0, 0], dtype=np.int32),
            parent_names=parents,
        ),
        positions=pos,
        quaternions=quats,
        framerate=60.0,
    )
    engine = TeleopEngine(robot, TeleopConfig(mode="four_point", hands_mode="off", nominal_fps=60.0))
    ret, _ = engine.replay_motion(motion, mode="four_point")
    tilts = []
    for q in ret.joint_q[:, 3:7]:
        up = quat_rotate_vec_xyzw(q, [0.0, 0.0, 1.0])
        tilts.append(math.degrees(math.acos(max(-1.0, min(1.0, float(up[2]))))))
    assert float(np.median(tilts)) < 6.0, f"robot fell over: median tilt {np.median(tilts):.1f} deg"
    assert float(np.max(tilts)) < 10.0

    # Robot heading should align with the human's +Y facing direction (not twisted to +X).
    fwd0 = quat_rotate_vec_xyzw(ret.joint_q[0, 3:7], [1.0, 0.0, 0.0])
    assert float(fwd0[1]) > 0.85, f"expected robot facing +Y, got fwd={fwd0}"

    # Real Xsens stand.bvh check when repo assets + rp1 preset are available.
    stand_bvh = Path(__file__).resolve().parents[2] / "assets/motions/mimic/Xsens_mocap/stand.bvh"
    if stand_bvh.is_file():
        from hhtools.cli.retarget import _load_motion_any
        from hhtools.robot.loader import load_robot
        from hhtools.robot.registry import get as get_preset

        try:
            rp1 = load_robot(get_preset("rp1"), compile_mjcf=False)
        except Exception:
            rp1 = None
        if rp1 is not None:
            m_stand = _load_motion_any(stand_bvh)
            eng_rp1 = TeleopEngine(rp1, TeleopConfig(mode="four_point", hands_mode="off"))
            ret_s, _ = eng_rp1.replay_motion(m_stand, mode="four_point", max_frames=30)
            s_tilts = [
                math.degrees(
                    math.acos(
                        max(-1.0, min(1.0, float(quat_rotate_vec_xyzw(q, [0.0, 0.0, 1.0])[2])))
                    )
                )
                for q in ret_s.joint_q[:, 3:7]
            ]
            assert float(np.median(s_tilts)) < 6.0
            assert float(np.max(s_tilts)) < 10.0
