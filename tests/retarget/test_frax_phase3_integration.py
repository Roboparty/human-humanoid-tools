"""End-to-end integration tests for Phase 3 EMR scene, terrain, and HOI upgrades."""

from __future__ import annotations

import dataclasses
import pickle
from pathlib import Path

import numpy as np
import pytest
import trimesh
from typer.testing import CliRunner

pytest.importorskip("frax")
pytest.importorskip("elastiqp")

# isort: off
from frax_toy_robot import write_toy_robot  # noqa: E402

from hhtools.retarget.frax_backend.scene_pipeline import (  # noqa: E402  (configures JAX first)
    FraxSceneConfig,
    FraxScenePipeline,
    _build_scene_solver,
)
from hhtools.cli.main import app as cli_app  # noqa: E402
from hhtools.core.scene import SceneObject, TerrainHeightfield  # noqa: E402
from hhtools.io.export_bundle import write_retarget_export_bundle  # noqa: E402
from hhtools.retarget.calibration import RobotRetargetCalibration, save_calibration  # noqa: E402
from hhtools.retarget.frax_backend.block_programs import max_pmap_devices_for_sdfs  # noqa: E402
from hhtools.retarget.frax_backend.config import FraxConfig  # noqa: E402
from hhtools.retarget.frax_backend.pipeline import _actuated_limits  # noqa: E402
from hhtools.retarget.frax_backend.objects import ObjectSDF  # noqa: E402

# isort: on

FLOOR = 0.2
DX = 0.05


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    return write_toy_robot(tmp_path_factory.mktemp("robots_p3") / "toy")


@pytest.fixture(scope="module")
def calibration(toy) -> str:
    path = toy.preset.root_dir / "retarget_calibration_smpl.yaml"
    save_calibration(
        RobotRetargetCalibration(
            robot=toy.preset.name,
            reference="smpl",
            calibrated_joint_q={name: 0.0 for name in toy.dof_names()},
            notes="phase3 integration fixture",
        ),
        path,
    )
    return str(path)


def _stair_terrain(nx: int = 80, ny: int = 40) -> TerrainHeightfield:
    hf = np.full((nx, ny), FLOOR, np.float32)
    xs = -1.0 + DX * np.arange(nx)
    hf[(xs >= 0.25) & (xs < 0.55)] = FLOOR + 0.04
    hf[xs >= 0.55] = FLOOR + 0.08
    return TerrainHeightfield(
        hf=hf,
        hf_maxmin=np.stack([hf, hf], axis=-1),
        min_point=np.array([-1.0, -1.0], np.float32),
        dx=DX,
    )


def _walk_motion(base_motion, *, frames: int = 24, step: float = 0.015, terrain=None, objects=()):
    pos = np.repeat(base_motion.positions[:1], frames, axis=0).copy()
    pos[:, :, 0] += step * np.arange(frames)[:, None]
    quat = np.repeat(base_motion.quaternions[:1], frames, axis=0).copy()
    return dataclasses.replace(
        base_motion,
        positions=pos,
        quaternions=quat,
        terrain=terrain,
        objects=list(objects),
    )


def _open_cup_obj(path: Path) -> str:
    outer_r, wall, height, sections = 0.12, 0.012, 0.24, 32
    inner_r = outer_r - wall
    z_bot, z_top, z_in = -0.5 * height, 0.5 * height, -0.5 * height + wall
    angles = np.linspace(0.0, 2.0 * np.pi, sections, endpoint=False)
    ca, sa = np.cos(angles), np.sin(angles)
    r0 = np.column_stack([outer_r * ca, outer_r * sa, np.full(sections, z_bot)])
    r1 = np.column_stack([outer_r * ca, outer_r * sa, np.full(sections, z_top)])
    r2 = np.column_stack([inner_r * ca, inner_r * sa, np.full(sections, z_top)])
    r3 = np.column_stack([inner_r * ca, inner_r * sa, np.full(sections, z_in)])
    verts = np.vstack([r0, r1, r2, r3, [[0.0, 0.0, z_bot]], [[0.0, 0.0, z_in]]])
    c_bot, c_in = 4 * sections, 4 * sections + 1
    faces = []
    for i in range(sections):
        j = (i + 1) % sections
        faces.extend(
            [
                (i, j, sections + j),
                (i, sections + j, sections + i),
                (sections + i, sections + j, 2 * sections + j),
                (sections + i, 2 * sections + j, 2 * sections + i),
                (2 * sections + i, 2 * sections + j, 3 * sections + j),
                (2 * sections + i, 3 * sections + j, 3 * sections + i),
                (c_bot, j, i),
                (c_in, 3 * sections + i, 3 * sections + j),
            ]
        )
    mesh = trimesh.Trimesh(vertices=verts, faces=np.asarray(faces, dtype=np.int64), process=True)
    trimesh.repair.fix_normals(mesh)
    mesh.export(str(path))
    return str(path)


def test_max_pmap_devices_for_sdfs_respects_budget() -> None:
    s1 = ObjectSDF(
        values=np.zeros((20, 20, 20), dtype=np.float32),  # 32,000 bytes
        origin=np.zeros(3),
        dx=0.01,
    )
    s2 = ObjectSDF(
        values=np.zeros((20, 20, 20), dtype=np.float32),  # 32,000 bytes
        origin=np.zeros(3),
        dx=0.01,
    )
    # Total = 64,000 bytes
    devs, nbytes = max_pmap_devices_for_sdfs([s1, s2], max_total_bytes=150_000, available_devices=8)
    assert nbytes == 64_000
    assert devs == 2
    devs_min, _ = max_pmap_devices_for_sdfs([s1, s2], max_total_bytes=10_000, available_devices=8)
    assert devs_min == 1
    devs_zero, nbytes_zero = max_pmap_devices_for_sdfs(
        [], max_total_bytes=10_000, available_devices=4
    )
    assert nbytes_zero == 0 and devs_zero == 4


def test_scene_config_profile_validation_and_mutual_exclusion(toy) -> None:
    legacy = FraxSceneConfig()
    assert legacy.profile == "legacy"
    assert legacy.foot_anti_slip_mode == "stick"
    assert legacy.post_smoother is False
    assert legacy.sole_edge_points is False
    assert legacy.object_cavity_fill is False
    assert legacy.object_feedback is False

    emr = FraxSceneConfig.from_profile("emr")
    assert emr.profile == "emr"
    assert emr.foot_anti_slip_mode == "no_slip"
    assert emr.sole_edge_points is True
    assert emr.sole_normal_weight > 0.0
    assert emr.arm_rotations is True
    assert emr.object_cavity_fill is True
    assert emr.object_convex_parts is True
    assert emr.head_clearance is True
    assert emr.post_smoother is True
    assert emr.object_feedback is True

    with pytest.raises(ValueError, match="unknown FRAX scene profile"):
        FraxSceneConfig.from_profile("bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="foot_anti_slip_mode"):
        FraxSceneConfig(foot_anti_slip_mode="both")  # type: ignore[arg-type]

    # Mutual exclusion guard inside _build_scene_solver
    from hhtools.retarget.frax_backend.collision import collision_spec_for_robot
    from hhtools.retarget.frax_backend.model import build_frax_robot_model

    model = build_frax_robot_model(toy, collision=collision_spec_for_robot(toy))
    with pytest.raises(ValueError, match="mutually exclusive"):
        _build_scene_solver(
            model,
            FraxConfig(),
            FraxSceneConfig(),
            30.0,
            [model.nv_floating - 1],
            np.eye(4)[None],
            [model.nv_floating - 1],
            np.eye(4)[None],
            has_terrain=False,
            has_stick=True,
            terrain_window=0,
            has_no_slip=True,
        )


def test_emr_profile_stair_terrain_end_to_end(toy, calibration, synthetic_terrain_motion) -> None:
    # Give the synthetic stair walk real non-identity orientations + bent elbows so
    # orientation-bearing arm rotation tracking (arms.py) is exercised end-to-end.
    motion = _walk_motion(synthetic_terrain_motion, frames=24, terrain=_stair_terrain())
    names = list(motion.hierarchy.bone_names)
    pos = motion.positions.copy()
    quat = motion.quaternions.copy()
    for side in ("left", "right"):
        iw = names.index(f"{side}_wrist")
        ie = names.index(f"{side}_elbow")
        # Bend forearms forward (+x) so the elbow plane is well-defined
        pos[:, iw, 0] += 0.14
        pos[:, iw, 2] -= 0.06
        quat[:, ie] = np.array([0.0, 0.0, np.sin(0.2), np.cos(0.2)], dtype=np.float32)
    motion = dataclasses.replace(motion, positions=pos, quaternions=quat)

    # Legacy baseline
    pipe_leg = FraxScenePipeline.from_calibration(
        toy, motion, calibration, scene_config=FraxSceneConfig.from_profile("legacy")
    )
    res_leg = pipe_leg.run(motion)
    assert res_leg.meta["frax"]["profile"] == "legacy"
    assert "foot_stick" in res_leg.meta["frax"]["constraints"]
    assert "no_slip" not in res_leg.meta["frax"]["tasks"]
    assert "smoother" not in res_leg.meta["frax"]
    assert res_leg.meta["frax"]["sole_edge_points"] == 0
    assert res_leg.meta["frax"]["head_clearance_points"] == 0

    # EMR profile
    pipe_emr = FraxScenePipeline.from_calibration(
        toy,
        motion,
        calibration,
        frax_config=FraxConfig.from_profile("emr"),
        scene_config=FraxSceneConfig.from_profile("emr"),
    )
    res_emr = pipe_emr.run(motion)
    fmeta = res_emr.meta["frax"]
    assert np.isfinite(res_emr.joint_q).all()
    assert fmeta["profile"] == "emr"
    assert fmeta["anti_slip_mode"] == "no_slip"
    assert "foot_stick" not in fmeta["constraints"]
    assert "no_slip" in fmeta["tasks"]
    assert "sole_normal" in fmeta["tasks"]
    assert "arm_rot" in fmeta["tasks"]
    assert fmeta["arm_rotations_links"] == 4
    assert fmeta["sole_edge_points"] >= 8
    assert fmeta["head_clearance_points"] >= 4
    assert fmeta["qp_converged_ratio"] == 1.0
    assert fmeta["smoother"]["applied"] is True
    assert fmeta["smoother"]["violated_frames_after"] == 0

    # Joint limits respected after smoother + gated projection
    lower, upper = _actuated_limits(pipe_emr.frax_model, pipe_emr.frax_config)
    dof = res_emr.joint_q[:, 7:]
    order = pipe_emr.frax_model.dof_to_frax
    assert (dof >= lower[order] - 1e-5).all() and (dof <= upper[order] + 1e-5).all()
    assert res_emr.meta["terrain_signed_min_gap"] >= -0.012

    # Disabling arm_rotations cleanly omits arm_rot while keeping terrain/no_slip/smoother active
    pipe_no_arm = FraxScenePipeline.from_calibration(
        toy,
        motion,
        calibration,
        frax_config=FraxConfig.from_profile("emr"),
        scene_config=FraxSceneConfig.from_profile("emr", arm_rotations=False),
    )
    res_no_arm = pipe_no_arm.run(motion)
    assert res_no_arm.meta["frax"]["arm_rotations_links"] == 0
    assert "arm_rot" not in res_no_arm.meta["frax"]["tasks"]


def test_emr_profile_open_cup_hoi_cavity_feedback_and_export(
    toy, calibration, synthetic_terrain_motion, tmp_path
) -> None:
    frames = 24
    cup_path = _open_cup_obj(tmp_path / "cup.obj")
    # Place cup near the right wrist and carry it gently along +x
    wrist_i = synthetic_terrain_motion.hierarchy.bone_names.index("right_wrist")
    w0 = synthetic_terrain_motion.positions[0, wrist_i].copy()
    obj_pos = np.repeat(w0[None, :], frames, axis=0)
    obj_pos[:, 0] += 0.015 * np.arange(frames)
    # Introduce a small drift in the second half so object_feedback produces a visible delta
    obj_pos[frames // 2 :, 1] += 0.02
    cup_obj = SceneObject(
        name="open_cup",
        positions=obj_pos.astype(np.float32),
        quaternions=np.tile([0.0, 0.0, 0.0, 1.0], (frames, 1)).astype(np.float32),
        extents=np.array([0.24, 0.24, 0.24], dtype=np.float32),
        mesh_path=cup_path,
        scale=1.0,
    )
    motion = _walk_motion(synthetic_terrain_motion, frames=frames, terrain=None, objects=[cup_obj])

    cfg_emr = FraxSceneConfig.from_profile(
        "emr",
        object_grid_dx=0.012,
        object_contact_distance=0.25,
        object_contact_release=0.30,
        max_sdf_pmap_bytes=64 * 1024,
    )
    pipe = FraxScenePipeline.from_calibration(
        toy, motion, calibration, frax_config=FraxConfig.from_profile("emr"), scene_config=cfg_emr
    )
    result = pipe.run(motion)
    fmeta = result.meta["frax"]

    assert np.isfinite(result.joint_q).all()
    assert fmeta["objects"] == 1
    assert fmeta["object_cavity_applied"] == [True]
    # Cavity-filled container keeps cavity-enhanced SDF unless force_hull is explicitly set.
    assert fmeta["object_modes"] == ["sdf"]
    assert fmeta["object_sdf_bytes"] > 0
    assert fmeta["max_pmap_devices"] == 1

    fb = result.meta["object_feedback"]
    assert "raw_object_poses" in fb and "refined_object_poses" in fb
    raw_p = np.asarray(fb["raw_object_poses"]["positions"])
    ref_p = np.asarray(fb["refined_object_poses"]["positions"])
    assert raw_p.shape == (frames, 1, 3) and ref_p.shape == (frames, 1, 3)
    assert np.isfinite(ref_p).all()

    def _identity_resample(ret, _fps):
        return np.asarray(ret.joint_q, dtype=np.float32), float(ret.sample_rate)

    # Export raw (default) vs refined (opt-in), including PKL & time-windowed CSV
    out_raw_dir = write_retarget_export_bundle(
        result,
        toy,
        motion,
        tmp_path / "exp_raw",
        stem="cup_raw",
        fps=None,
        fmt="pkl",
        backend="frax",
        resample_fn=_identity_resample,
        pack_scene=False,
        use_refined_object_poses=False,
    )
    with open(out_raw_dir / "cup_raw.pkl", "rb") as fp:
        pkl_raw = pickle.load(fp)
    assert pkl_raw["object_poses_source"] == "raw"
    assert pkl_raw["objects"][0]["object_poses_source"] == "raw"

    out_ref_dir = write_retarget_export_bundle(
        result,
        toy,
        motion,
        tmp_path / "exp_ref",
        stem="cup_ref",
        fps=None,
        fmt="pkl",
        backend="frax",
        resample_fn=_identity_resample,
        pack_scene=False,
        t_start=0.1,
        t_end=0.6,
        use_refined_object_poses=True,
    )
    with open(out_ref_dir / "cup_ref.pkl", "rb") as fp:
        pkl_ref = pickle.load(fp)
    assert pkl_ref["object_poses_source"] == "refined"
    assert pkl_ref["objects"][0]["object_poses_source"] == "refined"
    assert pkl_ref["objects"][0]["positions"].shape[0] == pkl_ref["robot"]["joint_q"].shape[0]

    out_csv_dir = write_retarget_export_bundle(
        result,
        toy,
        motion,
        tmp_path / "exp_csv",
        stem="cup_csv",
        fps=None,
        fmt="csv",
        backend="frax",
        resample_fn=_identity_resample,
        pack_scene=False,
        use_refined_object_poses=True,
    )
    csv_text = (out_csv_dir / "cup_csv.csv").read_text(encoding="utf-8")
    assert "# object_poses_source: refined" in csv_text
    obj_csv = next(out_csv_dir.glob("object_0_*.csv")).read_text(encoding="utf-8")
    assert "# object_poses_source: refined" in obj_csv


def test_emr_profile_convex_parts_force_hull_end_to_end(
    toy, calibration, synthetic_terrain_motion
) -> None:
    frames = 18
    wrist_i = synthetic_terrain_motion.hierarchy.bone_names.index("right_wrist")
    w0 = synthetic_terrain_motion.positions[0, wrist_i].copy()
    obj_pos = np.repeat((w0 + np.array([0.25, 0.0, 0.0]))[None, :], frames, axis=0)
    box_obj = SceneObject(
        name="carry_box",
        positions=obj_pos.astype(np.float32),
        quaternions=np.tile([0.0, 0.0, 0.0, 1.0], (frames, 1)).astype(np.float32),
        extents=np.array([0.24, 0.24, 0.24], dtype=np.float32),
        mesh_path="",
        scale=1.0,
    )
    motion = _walk_motion(synthetic_terrain_motion, frames=frames, terrain=None, objects=[box_obj])
    cfg = FraxSceneConfig.from_profile("emr", object_convex_parts_force_hull=True)
    pipe = FraxScenePipeline.from_calibration(
        toy, motion, calibration, frax_config=FraxConfig.from_profile("emr"), scene_config=cfg
    )
    result = pipe.run(motion)
    assert np.isfinite(result.joint_q).all()
    assert result.meta["frax"]["object_modes"] == ["convex_parts"]
    assert result.meta["frax"]["qp_converged_ratio"] == 1.0
    assert result.meta["object_signed_min_gap"] >= -0.01


def test_cli_exposes_frax_profile_option(toy, tmp_path: Path) -> None:
    import re

    from hhtools.retarget.frax_backend.config import frax_config_for_preset

    cli_env = {"NO_COLOR": "1", "TERM": "dumb", "COLUMNS": "200"}
    runner = CliRunner()
    res = runner.invoke(cli_app, ["retarget", "interaction-mesh", "run", "--help"], env=cli_env)
    assert res.exit_code == 0
    plain_help = re.sub(r"\x1b\[[0-9;]*m", "", res.output)
    assert "--frax-profile" in plain_help
    assert "--use-refined-object-poses" in plain_help

    # Passing --frax-profile with --solver osqp must fail fast with BadParameter.
    dummy_in = tmp_path / "dummy.pkl"
    dummy_in.write_bytes(b"")
    res_bad = runner.invoke(
        cli_app,
        [
            "retarget",
            "interaction-mesh",
            "run",
            str(dummy_in),
            "--robot",
            "rp1",
            "--output",
            str(tmp_path / "out.csv"),
            "--solver",
            "osqp",
            "--frax-profile",
            "emr",
        ],
        env=cli_env,
    )
    assert res_bad.exit_code != 0
    plain_bad = re.sub(r"\x1b\[[0-9;]*m", "", res_bad.output)
    assert "--frax-profile requires --solver frax" in plain_bad

    # Preset-level overrides survive explicit profile selection via frax_config_for_preset.
    preset = dataclasses.replace(
        toy.preset,
        meta={"retarget": {"frax": {"regularization": 0.25, "velocity_limits": True}}},
    )
    cfg_leg = frax_config_for_preset(preset, profile="legacy")
    assert cfg_leg.regularization == pytest.approx(0.25)
    assert cfg_leg.velocity_limits is True
    cfg_emr = frax_config_for_preset(preset, profile="emr")
    assert cfg_emr.profile == "emr"
    assert cfg_emr.regularization == pytest.approx(0.25)
    assert cfg_emr.velocity_limits is True

    with pytest.raises(ValueError, match="object_convex_max_planes"):
        FraxSceneConfig(object_convex_max_planes=64)


def test_robot_csv_round_trip_with_emr_object_feedback_and_multiline_meta(
    toy, calibration, synthetic_terrain_motion, tmp_path
) -> None:
    from hhtools.io.robot_csv import load_robot_csv, save_robot_csv

    frames = 12
    wrist_i = synthetic_terrain_motion.hierarchy.bone_names.index("right_wrist")
    w0 = synthetic_terrain_motion.positions[0, wrist_i].copy()
    obj_pos = np.repeat(w0[None, :], frames, axis=0)
    obj_pos[:, 0] += 0.01 * np.arange(frames)
    box_obj = SceneObject(
        name="small_box",
        positions=obj_pos.astype(np.float32),
        quaternions=np.tile([0.0, 0.0, 0.0, 1.0], (frames, 1)).astype(np.float32),
        extents=np.array([0.16, 0.16, 0.16], dtype=np.float32),
        mesh_path="",
        scale=1.0,
    )
    motion = _walk_motion(synthetic_terrain_motion, frames=frames, terrain=None, objects=[box_obj])
    pipe = FraxScenePipeline.from_calibration(
        toy,
        motion,
        calibration,
        frax_config=FraxConfig.from_profile("emr"),
        scene_config=FraxSceneConfig.from_profile("emr"),
    )
    res = pipe.run(motion)
    # Even if raw meta with nested numpy arrays is passed directly to save_robot_csv,
    # header sanitization guarantees load_robot_csv reads it back cleanly without crashing!
    csv_path = tmp_path / "emr_obj.csv"
    save_robot_csv(
        csv_path,
        robot=toy,
        joint_q=res.joint_q,
        sample_rate=res.sample_rate,
        meta=dict(res.meta),
    )
    loaded = load_robot_csv(csv_path)
    assert loaded.joint_q.shape == res.joint_q.shape
    assert np.allclose(loaded.joint_q, res.joint_q, atol=1e-5)


def test_single_foot_emr_scene_and_airborne_stance_gate(
    toy, calibration, synthetic_terrain_motion
) -> None:
    from hhtools.retarget.frax_backend.scene_pipeline import _terrain_stance_mask

    # 1. Vertical jump at fixed XY: airborne ascent, apex, and descent must NOT be planted.
    T = 30
    jump_z = np.zeros(T, dtype=np.float64)
    jump_z[8:22] = 0.30 * np.sin(np.pi * np.linspace(0.0, 1.0, 14))
    tpos = np.zeros((T, 2, 3), dtype=np.float64)
    tpos[:, :, 2] = 0.02 + jump_z[:, None]
    mask = _terrain_stance_mask(
        tpos,
        30.0,
        None,
        np.array([0.02, 0.02]),
        velocity_threshold=0.01,
    )
    assert mask[:6].all()
    assert not mask[9:21].any(), "airborne vertical jump frames must not receive plant_w"
    assert mask[24:].all()

    # 2. Single-foot scenes (left-only and right-only) must run cleanly under EMR profile.
    motion = _walk_motion(synthetic_terrain_motion, frames=12, terrain=_stair_terrain())
    for drop_side in ("right", "left"):
        ik_one = {
            k: v for k, v in toy.preset.ik_map.items() if not k.startswith(f"{drop_side}_ankle")
        }
        preset_one = dataclasses.replace(toy.preset, ik_map=ik_one)
        toy_one = dataclasses.replace(toy, _preset=preset_one)
        pipe = FraxScenePipeline.from_calibration(
            toy_one,
            motion,
            calibration,
            frax_config=FraxConfig.from_profile("emr"),
            scene_config=FraxSceneConfig.from_profile("emr"),
        )
        res = pipe.run(motion)
        assert np.isfinite(res.joint_q).all()
        assert "no_slip" in res.meta["frax"]["tasks"]


def test_single_pose_prop_time_window_resampled_export_matches_robot_frames(
    toy, calibration, synthetic_terrain_motion, tmp_path
) -> None:
    from hhtools.io.scene_serialize import resample_joint_q

    frames = 30
    wrist_i = synthetic_terrain_motion.hierarchy.bone_names.index("right_wrist")
    w0 = synthetic_terrain_motion.positions[0, wrist_i].copy()
    # Single-pose static prop (len == 1 while motion has 30 frames at 30 Hz)
    prop = SceneObject(
        name="static_prop",
        positions=w0[None, :].astype(np.float32),
        quaternions=np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32),
        extents=np.array([0.2, 0.2, 0.2], dtype=np.float32),
        mesh_path="",
        scale=1.0,
    )
    motion = _walk_motion(synthetic_terrain_motion, frames=frames, terrain=None, objects=[prop])
    pipe = FraxScenePipeline.from_calibration(
        toy,
        motion,
        calibration,
        frax_config=FraxConfig.from_profile("emr"),
        scene_config=FraxSceneConfig.from_profile("emr"),
    )
    res = pipe.run(motion)

    def _resample_60(ret, target_fps):
        dst = float(target_fps or ret.sample_rate)
        jq = resample_joint_q(ret.joint_q, float(ret.sample_rate), dst, root_coord_count=7)
        return jq.astype(np.float32), dst

    for refined_flag, sub in ((False, "raw60"), (True, "ref60")):
        out_dir = write_retarget_export_bundle(
            res,
            toy,
            motion,
            tmp_path / sub,
            stem=sub,
            fps=60.0,
            fmt="pkl",
            backend="frax",
            resample_fn=_resample_60,
            pack_scene=False,
            t_start=0.1,
            t_end=0.8,
            use_refined_object_poses=refined_flag,
        )
        with open(out_dir / f"{sub}.pkl", "rb") as fp:
            pkl = pickle.load(fp)
        n_robot = pkl["robot"]["joint_q"].shape[0]
        n_obj = pkl["objects"][0]["positions"].shape[0]
        assert n_robot > 30 and n_obj == n_robot


def test_arm_rotation_fallback_tracks_yaw_without_chest_point(
    toy, calibration, synthetic_terrain_motion
) -> None:
    from hhtools.retarget.interaction_mesh.mujoco_scene import MujocoScene

    motion = _walk_motion(synthetic_terrain_motion, frames=10, terrain=None)
    pipe = FraxScenePipeline.from_calibration(
        toy, motion, calibration, scene_config=FraxSceneConfig.from_profile("emr")
    )
    scene = MujocoScene.from_robot(toy)
    st = pipe.front.prepare_scene_targets(motion, mj_model=scene.model)
    # Remove chest point and rotate targets +90 deg around Z
    keep = [i for i, p in enumerate(st.robot_points) if p.semantic != "chest"]
    pts_no_ch = [st.robot_points[i] for i in keep]
    pj, poff = pipe._frames_for(scene, pts_no_ch)
    targ0 = st.positions[:, keep, :].copy()
    # Rotate frame 5..9 by +90 deg around Z
    Rz90 = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    targ_rot = targ0.copy()
    targ_rot[5:] = np.einsum("ij,tpj->tpi", Rz90, targ0[5:])
    arm_j, arm_R = pipe._scene_arm_rotation_targets(pts_no_ch, pj, poff, targ_rot)
    assert len(arm_j) >= 2 and arm_R is not None
    # Straight-arm fallback at frame 5 must rotate by ~90 deg relative to frame 0!
    dR = arm_R[0, 0].T @ arm_R[5, 0]
    angle_deg = float(np.rad2deg(np.arccos(np.clip(0.5 * (np.trace(dR) - 1.0), -1.0, 1.0))))
    assert angle_deg == pytest.approx(90.0, abs=5.0)


def test_smoother_gate_enforces_velocity_limits_when_enabled(
    toy, calibration, synthetic_terrain_motion
) -> None:
    motion = _walk_motion(synthetic_terrain_motion, frames=20, terrain=_stair_terrain())
    fcfg = FraxConfig.from_profile("emr", velocity_limits=True)
    pipe = FraxScenePipeline.from_calibration(
        toy,
        motion,
        calibration,
        frax_config=fcfg,
        scene_config=FraxSceneConfig.from_profile("emr", smoother_acc_weight=0.15),
    )
    res = pipe.run(motion)
    assert res.meta["frax"]["smoother"]["violated_frames_after"] == 0
    v_max = np.asarray(pipe.frax_model.robot.actuated_joint_max_velocities, dtype=np.float64)[
        pipe.frax_model.dof_to_frax
    ]
    dq_rate = np.abs(np.diff(res.joint_q[:, 7:].astype(np.float64), axis=0)) * res.sample_rate
    assert np.all(dq_rate <= v_max[None, :] + 1e-2)


def test_robot_csv_header_framing_quotes_and_key_validation(toy, tmp_path: Path) -> None:
    """Quotes/commas in metadata values round-trip cleanly; newline/colon keys fail fast."""
    from hhtools.io.robot_csv import load_robot_csv, save_robot_csv

    jq = np.zeros((4, 7 + len(toy.dof_names())), dtype=np.float32)
    jq[:, 6] = 1.0
    p = tmp_path / "quoted_meta.csv"
    save_robot_csv(p, robot=toy, joint_q=jq, sample_rate=30.0, meta={"note": 'part,"A'})
    loaded = load_robot_csv(p)
    assert loaded.joint_q.shape == jq.shape
    assert loaded.meta["note"] == 'part,"A'

    for bad_key in ("bad\nkey", "bad\rkey", "bad:key", "#bad", "   "):
        with pytest.raises(ValueError, match="invalid CSV metadata key"):
            save_robot_csv(
                tmp_path / "bad.csv", robot=toy, joint_q=jq, sample_rate=30.0, meta={bad_key: "v"}
            )

    # Invalid key must NOT truncate or alter an existing CSV on disk!
    before_bytes = p.read_bytes()
    with pytest.raises(ValueError, match="invalid CSV metadata key"):
        save_robot_csv(
            p, robot=toy, joint_q=jq, sample_rate=30.0, meta={"aa": "ok", "zz:bad": "boom"}
        )
    assert p.read_bytes() == before_bytes


def test_short_object_track_without_mapped_hand_exports_aligned_frames(
    toy, calibration, synthetic_terrain_motion, tmp_path: Path
) -> None:
    """Even with no mapped hands and no time window, a 1-pose prop exports aligned frames."""
    frames = 24
    ik_no_hands = {
        k: v for k, v in toy.preset.ik_map.items() if "wrist" not in k and "hand" not in k
    }
    toy_no_hands = dataclasses.replace(
        toy, _preset=dataclasses.replace(toy.preset, ik_map=ik_no_hands)
    )
    prop = SceneObject(
        name="static_box",
        positions=np.array([[0.6, 0.0, 0.4]], dtype=np.float32),
        quaternions=np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32),
        extents=np.array([0.2, 0.2, 0.2], dtype=np.float32),
        mesh_path="",
        scale=1.0,
    )
    motion = _walk_motion(synthetic_terrain_motion, frames=frames, terrain=None, objects=[prop])
    pipe = FraxScenePipeline.from_calibration(
        toy_no_hands,
        motion,
        calibration,
        frax_config=FraxConfig.from_profile("emr"),
        scene_config=FraxSceneConfig.from_profile("emr"),
    )
    res = pipe.run(motion)

    def _identity_resample(ret, _fps):
        return np.asarray(ret.joint_q, dtype=np.float32), float(ret.sample_rate)

    # Test both WITH object_feedback metadata AND raw fallback WITHOUT object_feedback metadata!
    res_no_fb = dataclasses.replace(
        res, meta={k: v for k, v in res.meta.items() if k != "object_feedback"}
    )
    for tag, ret_obj, refined in (
        ("emr_ref", res, True),
        ("no_fb_raw", res_no_fb, False),
        ("no_fb_ref", res_no_fb, True),
    ):
        out_dir = write_retarget_export_bundle(
            ret_obj,
            toy_no_hands,
            motion,
            tmp_path / tag,
            stem=tag,
            fps=None,
            fmt="pkl",
            backend="frax",
            resample_fn=_identity_resample,
            pack_scene=False,
            use_refined_object_poses=refined,
        )
        with open(out_dir / f"{tag}.pkl", "rb") as fp:
            pkl = pickle.load(fp)
        assert pkl["objects"][0]["positions"].shape[0] == frames

    # Long raw object track (7 frames) with 4-frame robot & no feedback must export 4 frames,
    # AND bundle stem colliding with object sidecar ("object_0_box") must not overwrite robot!
    long_prop = SceneObject(
        name="box",
        positions=np.tile([0.6, 0.0, 0.4], (7, 1)).astype(np.float32),
        quaternions=np.tile([0.0, 0.0, 0.0, 1.0], (7, 1)).astype(np.float32),
        extents=np.array([0.2, 0.2, 0.2], dtype=np.float32),
        mesh_path="",
        scale=1.0,
    )
    motion_4 = _walk_motion(synthetic_terrain_motion, frames=4, terrain=None, objects=[long_prop])
    ret_4 = dataclasses.replace(res_no_fb, joint_q=res_no_fb.joint_q[:4].copy())
    for stem_chk in ("object_0_box", "OBJECT_0_BOX"):
        for fmt_chk in ("csv", "pkl"):
            out_col = write_retarget_export_bundle(
                ret_4,
                toy_no_hands,
                motion_4,
                tmp_path / f"collide_{stem_chk}_{fmt_chk}",
                stem=stem_chk,
                fps=None,
                fmt=fmt_chk,
                backend="frax",
                resample_fn=_identity_resample,
                pack_scene=False,
            )
            assert (out_col / f"{stem_chk}.{fmt_chk}").is_file()
            assert (out_col / f"track_object_0_box.{fmt_chk}").is_file()
            if fmt_chk == "pkl":
                with open(out_col / f"{stem_chk}.pkl", "rb") as fp:
                    pkl_c = pickle.load(fp)
                assert pkl_c["robot"]["joint_q"].shape[0] == 4
                assert pkl_c["objects"][0]["positions"].shape[0] == 4
            else:
                from hhtools.io.robot_csv import load_robot_csv

                assert load_robot_csv(out_col / f"{stem_chk}.csv").joint_q.shape[0] == 4

    # Unicode NFC/NFD alias collision check (e.g. "café" vs "OBJECT_0_CAFE\u0301" on macOS).
    cafe_prop = SceneObject(
        name="caf\u00e9",
        positions=np.tile([0.6, 0.0, 0.4], (4, 1)).astype(np.float32),
        quaternions=np.tile([0.0, 0.0, 0.0, 1.0], (4, 1)).astype(np.float32),
        extents=np.array([0.2, 0.2, 0.2], dtype=np.float32),
        mesh_path="",
        scale=1.0,
    )
    motion_cafe = _walk_motion(
        synthetic_terrain_motion, frames=4, terrain=None, objects=[cafe_prop]
    )
    out_cafe = write_retarget_export_bundle(
        ret_4,
        toy_no_hands,
        motion_cafe,
        tmp_path / "collide_unicode",
        stem="OBJECT_0_CAFE\u0301",
        fps=None,
        fmt="csv",
        backend="frax",
        resample_fn=_identity_resample,
        pack_scene=False,
    )
    from hhtools.io.robot_csv import load_robot_csv

    assert load_robot_csv(out_cafe / "OBJECT_0_CAFE\u0301.csv").joint_q.shape[0] == 4
    assert (out_cafe / "track_object_0_caf\u00e9.csv").is_file()

    # Pre-existing hard-linked primary/sidecar inside an existing bundle directory must
    # be rejected BEFORE shutil.rmtree(clip_dir) deletes the existing bundle.
    import os

    hl_bundle_root = tmp_path / "bundle_hardlink"
    hl_bundle_dir = hl_bundle_root / "clip"
    hl_bundle_dir.mkdir(parents=True)
    b_primary = hl_bundle_dir / "clip.csv"
    b_sidecar = hl_bundle_dir / "object_0_left.csv"
    b_primary.write_text("bundle-sentinel\n", encoding="utf-8")
    os.link(b_primary, b_sidecar)
    left_prop = SceneObject(
        name="left",
        positions=np.tile([0.6, 0.0, 0.4], (4, 1)).astype(np.float32),
        quaternions=np.tile([0.0, 0.0, 0.0, 1.0], (4, 1)).astype(np.float32),
        extents=np.array([0.2, 0.2, 0.2], dtype=np.float32),
        mesh_path="",
        scale=1.0,
    )
    motion_left = _walk_motion(
        synthetic_terrain_motion, frames=4, terrain=None, objects=[left_prop]
    )
    with pytest.raises(ValueError, match="collides"):
        write_retarget_export_bundle(
            ret_4,
            toy_no_hands,
            motion_left,
            hl_bundle_root,
            stem="clip",
            fps=None,
            fmt="csv",
            backend="frax",
            resample_fn=_identity_resample,
            pack_scene=False,
        )
    assert b_primary.read_text(encoding="utf-8") == "bundle-sentinel\n"
    assert b_sidecar.read_text(encoding="utf-8") == "bundle-sentinel\n"


def test_cli_refined_object_sidecars_isolated_and_collision_safe(
    toy, calibration, synthetic_terrain_motion, tmp_path: Path, monkeypatch
) -> None:
    """Batch CLI clips do not overwrite each other's sidecars, nor overwrite the robot CSV."""
    from hhtools.cli import retarget as retarget_cli
    from hhtools.io.robot_csv import load_robot_csv
    from hhtools.retarget import frax_backend
    from hhtools.robot import loader, registry

    monkeypatch.setattr(registry, "get", lambda _name: toy.preset)
    monkeypatch.setattr(loader, "load_robot", lambda _preset, **_kw: toy)
    monkeypatch.setattr(frax_backend, "missing_frax_dependencies", lambda: [])

    def _make_clip(name: str, x_shift: float):
        box = SceneObject(
            name="box",
            positions=np.tile([0.5 + x_shift, 0.0, 0.3], (8, 1)).astype(np.float32),
            quaternions=np.tile([0.0, 0.0, 0.0, 1.0], (8, 1)).astype(np.float32),
            extents=np.array([0.2, 0.2, 0.2], dtype=np.float32),
            mesh_path="",
            scale=1.0,
        )
        return dataclasses.replace(
            _walk_motion(synthetic_terrain_motion, frames=8, terrain=None, objects=[box]),
            name=name,
        )

    c1_path = tmp_path / "clip_a.npy"
    c2_path = tmp_path / "clip_b.npy"
    c1_path.write_bytes(b"a")
    c2_path.write_bytes(b"b")
    clips = {c1_path: _make_clip("clip_a", 0.0), c2_path: _make_clip("clip_b", 0.5)}
    monkeypatch.setattr(retarget_cli, "_load_motion_any", lambda p: clips[Path(p)])

    runner = CliRunner()
    # 1. Batch run into one output folder -> separate per-clip sidecar folders, no overwrite.
    out_dir = tmp_path / "batch_out"
    res_batch = runner.invoke(
        cli_app,
        [
            "retarget",
            "interaction-mesh",
            "run",
            str(c1_path),
            str(c2_path),
            "--robot",
            "toy",
            "--solver",
            "frax",
            "--frax-profile",
            "emr",
            "--use-refined-object-poses",
            "-o",
            str(out_dir),
        ],
    )
    assert res_batch.exit_code == 0, res_batch.output
    s_a = out_dir / "clip_a_objects" / "object_0_box.csv"
    s_b = out_dir / "clip_b_objects" / "object_0_box.csv"
    assert s_a.is_file() and s_b.is_file()
    assert s_a.read_text() != s_b.read_text()

    # 1b. Two batch inputs in different folders sharing identical or case-only-different
    #     motion names ("Take" vs "take") must NOT overwrite each other's CSV or sidecars.
    dir_a = tmp_path / "A"
    dir_b = tmp_path / "B"
    dir_a.mkdir()
    dir_b.mkdir()
    t1_path = dir_a / "Take.npy"
    t2_path = dir_b / "take.npy"
    t1_path.write_bytes(b"1")
    t2_path.write_bytes(b"2")
    clips[t1_path] = _make_clip("Take", 0.0)
    clips[t2_path] = _make_clip("take", 0.7)
    dup_dir = tmp_path / "dup_batch"
    res_dup = runner.invoke(
        cli_app,
        [
            "retarget",
            "interaction-mesh",
            "run",
            str(t1_path),
            str(t2_path),
            "--robot",
            "toy",
            "--solver",
            "frax",
            "--frax-profile",
            "emr",
            "--use-refined-object-poses",
            "-o",
            str(dup_dir),
        ],
    )
    assert res_dup.exit_code == 0, res_dup.output
    dup_csvs = sorted(dup_dir.glob("*.csv"))
    assert len(dup_csvs) == 2
    dup_obj_csvs = sorted(dup_dir.glob("*_objects/object_0_box.csv"))
    assert len(dup_obj_csvs) == 2
    assert dup_obj_csvs[0].read_text() != dup_obj_csvs[1].read_text()

    # 1c. Batch inputs whose motion names differ only by Unicode NFC vs NFD + case
    #     ("Café" vs "CAFE\u0301") must ALSO reserve distinct destinations.
    u1_path = dir_a / "u1.npy"
    u2_path = dir_b / "u2.npy"
    u1_path.write_bytes(b"u1")
    u2_path.write_bytes(b"u2")
    clips[u1_path] = _make_clip("Caf\u00e9", 0.0)
    clips[u2_path] = _make_clip("CAFE\u0301", 0.9)
    uni_dir = tmp_path / "uni_batch"
    res_uni = runner.invoke(
        cli_app,
        [
            "retarget",
            "interaction-mesh",
            "run",
            str(u1_path),
            str(u2_path),
            "--robot",
            "toy",
            "--solver",
            "frax",
            "--frax-profile",
            "emr",
            "--use-refined-object-poses",
            "-o",
            str(uni_dir),
        ],
    )
    assert res_uni.exit_code == 0, res_uni.output
    uni_csvs = sorted(uni_dir.glob("*.csv"))
    assert len(uni_csvs) == 2
    uni_obj_csvs = sorted(uni_dir.glob("*_objects/object_0_box.csv"))
    assert len(uni_obj_csvs) == 2
    assert uni_obj_csvs[0].read_text() != uni_obj_csvs[1].read_text()

    # 2. Single robot output named ``object_0_box.csv`` must NOT be overwritten by its sidecar.
    self_named = tmp_path / "single" / "object_0_box.csv"
    res_self = runner.invoke(
        cli_app,
        [
            "retarget",
            "interaction-mesh",
            "run",
            str(c1_path),
            "--robot",
            "toy",
            "--solver",
            "frax",
            "--frax-profile",
            "emr",
            "--use-refined-object-poses",
            "-o",
            str(self_named),
        ],
    )
    assert res_self.exit_code == 0, res_self.output
    loaded_robot = load_robot_csv(self_named)
    assert loaded_robot.joint_q.shape[0] == 8
    assert loaded_robot.meta["object_tracks_dir"] == "object_0_box_objects"
    assert (self_named.parent / "object_0_box_objects" / "object_0_box.csv").is_file()

    # 3. Without --use-refined-object-poses, no sidecars are written and CSV omits the key.
    plain_out = tmp_path / "plain.csv"
    res_plain = runner.invoke(
        cli_app,
        [
            "retarget",
            "interaction-mesh",
            "run",
            str(c1_path),
            "--robot",
            "toy",
            "--solver",
            "frax",
            "-o",
            str(plain_out),
        ],
    )
    assert res_plain.exit_code == 0, res_plain.output
    assert "object_poses_source" not in load_robot_csv(plain_out).meta

    # 4. Pre-existing hard-linked sidecar files in clip_objects must be rejected BEFORE
    #    either object track is overwritten.
    import os

    two_obj_path = tmp_path / "two_obj.npy"
    two_obj_path.write_bytes(b"2obj")
    left_ob = SceneObject(
        name="left",
        positions=np.tile([0.4, 0.2, 0.3], (8, 1)).astype(np.float32),
        quaternions=np.tile([0.0, 0.0, 0.0, 1.0], (8, 1)).astype(np.float32),
        extents=np.array([0.2, 0.2, 0.2], dtype=np.float32),
        mesh_path="",
        scale=1.0,
    )
    right_ob = SceneObject(
        name="right",
        positions=np.tile([0.4, -0.2, 0.3], (8, 1)).astype(np.float32),
        quaternions=np.tile([0.0, 0.0, 0.0, 1.0], (8, 1)).astype(np.float32),
        extents=np.array([0.2, 0.2, 0.2], dtype=np.float32),
        mesh_path="",
        scale=1.0,
    )
    clips[two_obj_path] = dataclasses.replace(
        _walk_motion(synthetic_terrain_motion, frames=8, terrain=None, objects=[left_ob, right_ob]),
        name="two_obj",
    )
    hl_dir = tmp_path / "hardlink_case"
    hl_sidecars = hl_dir / "clip_objects"
    hl_sidecars.mkdir(parents=True)
    p_left = hl_sidecars / "object_0_left.csv"
    p_right = hl_sidecars / "object_1_right.csv"
    p_left.write_text("sentinel\n", encoding="utf-8")
    os.link(p_left, p_right)
    res_hl = runner.invoke(
        cli_app,
        [
            "retarget",
            "interaction-mesh",
            "run",
            str(two_obj_path),
            "--robot",
            "toy",
            "--solver",
            "frax",
            "--frax-profile",
            "emr",
            "--use-refined-object-poses",
            "-o",
            str(hl_dir / "clip.csv"),
        ],
    )
    assert res_hl.exit_code != 0
    assert p_left.read_text(encoding="utf-8") == "sentinel\n"

    # 4b. Pre-existing hard link between primary clip.csv and clip_objects/object_0_left.csv
    #     must also be rejected BEFORE save_robot_csv opens or truncates clip.csv.
    hl2_dir = tmp_path / "hardlink_primary_case"
    hl2_sidecars = hl2_dir / "clip_objects"
    hl2_sidecars.mkdir(parents=True)
    p_primary = hl2_dir / "clip.csv"
    p_sidecar = hl2_sidecars / "object_0_left.csv"
    p_primary.write_text("primary-sentinel\n", encoding="utf-8")
    os.link(p_primary, p_sidecar)
    res_hl2 = runner.invoke(
        cli_app,
        [
            "retarget",
            "interaction-mesh",
            "run",
            str(two_obj_path),
            "--robot",
            "toy",
            "--solver",
            "frax",
            "--frax-profile",
            "emr",
            "--use-refined-object-poses",
            "-o",
            str(p_primary),
        ],
    )
    assert res_hl2.exit_code != 0
    assert p_primary.read_text(encoding="utf-8") == "primary-sentinel\n"
    assert p_sidecar.read_text(encoding="utf-8") == "primary-sentinel\n"

    # 4c. A pre-existing directory at a planned sidecar filename must fail during preflight
    #     BEFORE either the primary robot CSV or earlier object sidecars are written.
    dir_case = tmp_path / "dir_sidecar_case"
    dir_sidecars = dir_case / "clip_objects"
    (dir_sidecars / "object_1_right.csv").mkdir(parents=True)
    p_dir_primary = dir_case / "clip.csv"
    res_dir_col = runner.invoke(
        cli_app,
        [
            "retarget",
            "interaction-mesh",
            "run",
            str(two_obj_path),
            "--robot",
            "toy",
            "--solver",
            "frax",
            "--frax-profile",
            "emr",
            "--use-refined-object-poses",
            "-o",
            str(p_dir_primary),
        ],
    )
    assert res_dir_col.exit_code != 0
    assert not p_dir_primary.exists()
    assert not (dir_sidecars / "object_0_left.csv").exists()


def test_smoother_gate_enforces_configured_margins_and_legacy_skips_sole_stance(
    toy, calibration, synthetic_terrain_motion, monkeypatch
) -> None:
    """1) Legacy scene path skips sole-stance preprocessing; 2) stair-edge stance works;
    3) smoother gate enforces configured object/floor QP margins instead of raw physical gaps."""
    from hhtools.retarget.frax_backend import scene_pipeline as sp
    from hhtools.retarget.frax_backend.terrain import build_terrain_grid

    # 1. Legacy FRAX scene path must NOT call foot_sole_edge_points.
    called = []
    orig_sole = sp.foot_sole_edge_points

    def _spy_sole(*args, **kwargs):
        called.append(True)
        return orig_sole(*args, **kwargs)

    monkeypatch.setattr(sp, "foot_sole_edge_points", _spy_sole)
    motion_leg = _walk_motion(synthetic_terrain_motion, frames=8, terrain=_stair_terrain())
    pipe_leg = FraxScenePipeline.from_calibration(
        toy, motion_leg, calibration, scene_config=FraxSceneConfig.from_profile("legacy")
    )
    pipe_leg.run(motion_leg)
    assert not called, "legacy FRAX scene path must not run sole-edge stance preprocessing"
    monkeypatch.setattr(sp, "foot_sole_edge_points", orig_sole)

    # 2. Foot standing on an upper stair edge whose center cell (-0.02 m) is the 0.0 m
    #    lower floor stays stance (sees adjacent 0.25 m upper tread), while an airborne
    #    foot hovering at sole_z=0.10 next to the 0.25 m riser stays airborne.
    dx = 0.02
    hf = np.zeros((40, 40), dtype=np.float64)
    xs = -0.4 + dx * np.arange(40)
    hf[xs >= 0.0, :] = 0.25
    grid = build_terrain_grid(hf, np.array([-0.4, -0.4]), dx, shape_bucket=1)
    # Foot target above lower cell x=-0.02 (z=0.0) at upper tread altitude (0.25 + 0.04)
    t_edge = np.tile([[[-0.02, 0.0, 0.29]]], (10, 1, 1))
    m_edge = sp._terrain_stance_mask(
        t_edge, 30.0, grid, np.array([0.04]), velocity_threshold=0.01
    )
    assert m_edge.all()
    # Airborne foot hovering at z=0.14 (sole_z=0.10) at x=-0.02 next to 0.25 m wall
    t_air = np.tile([[[-0.02, 0.0, 0.14]]], (10, 1, 1))
    m_air = sp._terrain_stance_mask(
        t_air, 30.0, grid, np.array([0.04]), velocity_threshold=0.01
    )
    assert not m_air.any()

    # 3. Smoother guard checks active QP margins (floor_margin AND object_margin):
    #    a synthetic candidate that stays physically clear (+10 mm / +1 mm) yet consumes
    #    configured clearance must trigger violated_frames_before > 0 and restore clearance.
    motion_fl = _walk_motion(synthetic_terrain_motion, frames=12, terrain=None)

    def _dip_into_floor_margin(pre_sm, fps, **kwargs):
        cand = np.array(pre_sm, dtype=np.float32, copy=True)
        cand[4:8, 2] -= np.float32(0.04)  # consumes floor_margin while staying above z=0
        return cand, 1, 1

    monkeypatch.setattr(sp, "smooth_trajectory_banded", _dip_into_floor_margin)
    pipe_fl = FraxScenePipeline.from_calibration(
        toy,
        motion_fl,
        calibration,
        frax_config=FraxConfig.from_profile("emr", floor=True, floor_margin=0.05),
        scene_config=FraxSceneConfig.from_profile(
            "emr", smoother_acc_weight=0.2, smoother_cbf_project=True
        ),
    )
    res_fl = pipe_fl.run(motion_fl)
    assert res_fl.meta["frax"]["smoother"]["violated_frames_before"] >= 4
    assert res_fl.meta["frax"]["smoother"]["violated_frames_after"] == 0

    # Object margin check: place a large box close to the robot torso and nudge candidate
    # 9 mm toward the box (still physically outside, yet consuming 10 mm object_margin).
    hips_i = synthetic_terrain_motion.hierarchy.bone_names.index("hips")
    h0 = synthetic_terrain_motion.positions[0, hips_i].copy()
    box_pos = np.repeat((h0 + np.array([0.36, 0.0, 0.0]))[None, :], 12, axis=0)
    box_obj = SceneObject(
        name="margin_box",
        positions=box_pos.astype(np.float32),
        quaternions=np.tile([0.0, 0.0, 0.0, 1.0], (12, 1)).astype(np.float32),
        extents=np.array([0.30, 0.50, 0.50], dtype=np.float32),
        mesh_path="",
        scale=1.0,
    )
    motion_ob = _walk_motion(
        synthetic_terrain_motion, frames=12, step=0.0, terrain=None, objects=[box_obj]
    )

    def _nudge_into_object_margin(pre_sm, fps, **kwargs):
        cand = np.array(pre_sm, dtype=np.float32, copy=True)
        cand[4:8, 0] += np.float32(0.04)  # consumes object_margin along +X toward box
        return cand, 1, 1

    monkeypatch.setattr(sp, "smooth_trajectory_banded", _nudge_into_object_margin)
    pipe_ob = FraxScenePipeline.from_calibration(
        toy,
        motion_ob,
        calibration,
        frax_config=FraxConfig.from_profile("emr"),
        scene_config=FraxSceneConfig.from_profile(
            "emr", object_margin=0.05, object_hand_sphere_margin=0.05, smoother_cbf_project=True
        ),
    )
    res_ob = pipe_ob.run(motion_ob)
    assert res_ob.meta["frax"]["smoother"]["violated_frames_before"] >= 4
    assert res_ob.meta["frax"]["smoother"]["violated_frames_after"] == 0
