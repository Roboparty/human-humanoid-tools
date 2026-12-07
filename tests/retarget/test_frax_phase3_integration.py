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


def test_cli_exposes_frax_profile_option() -> None:
    runner = CliRunner()
    res = runner.invoke(cli_app, ["retarget", "interaction-mesh", "run", "--help"])
    assert res.exit_code == 0
    assert "--frax-profile" in res.output
