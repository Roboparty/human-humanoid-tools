"""Tests for Phase 0-3 EMR profile & refined object poses wiring in Web/application APIs."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from hhtools.application.previews import _compute_scaled_scene
from hhtools.application.retarget import _normalize_frax_profile, _retarget_single
from hhtools.core.hierarchy import Hierarchy
from hhtools.core.motion import Motion
from hhtools.core.scene import SceneObject, TerrainHeightfield
from hhtools.io.export_bundle import _object_track_blob
from hhtools.web.server.job_runtime import WebJobRuntime
from hhtools.web.server.routes.batch import register_batch_routes
from hhtools.web.server.routes.h2r import register_h2r_routes
from hhtools.web.server.routes.r2r import register_r2r_routes


class _RecordingJobs:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict]] = []

    def schedule(self, kind, request, target, *, args=(), **kwargs):
        self.calls.append((kind, dict(request)))
        return SimpleNamespace(id="queued-job")

    def reserve_slot(self):
        raise AssertionError("admission route must not reserve an upload slot")


class _UnusedUploads:
    async def store(self, *args, **kwargs):
        raise AssertionError("retarget route must not store uploads")


def _scene_motion_with_object(num_frames: int = 6) -> Motion:
    names = ("pelvis", "torso", "right_foot", "left_foot")
    parents = (-1, 0, 0, 0)
    hierarchy = Hierarchy(
        bone_names=list(names),
        parent_indices=list(parents),
        parent_names=[None, "pelvis", "pelvis", "pelvis"],
    )
    pos = np.zeros((num_frames, 4, 3), dtype=np.float32)
    pos[:, 0, 2] = 0.9
    pos[:, 1, 2] = 1.3
    quat = np.zeros((num_frames, 4, 4), dtype=np.float32)
    quat[..., 3] = 1.0
    obj_pos = np.zeros((num_frames, 3), dtype=np.float32)
    obj_pos[:, 0] = np.linspace(0.5, 1.0, num_frames, dtype=np.float32)
    obj_pos[:, 2] = 0.6
    obj_quat = np.zeros((num_frames, 4), dtype=np.float32)
    obj_quat[:, 3] = 1.0
    obj = SceneObject(
        name="box",
        positions=obj_pos,
        quaternions=obj_quat,
        extents=np.array([0.3, 0.3, 0.3], dtype=np.float32),
        scale=1.0,
    )
    hf = np.zeros((4, 4), dtype=np.float32)
    terrain = TerrainHeightfield(
        hf=hf,
        hf_maxmin=np.stack([hf, hf], axis=-1),
        min_point=np.array([-1.0, -1.0], dtype=np.float32),
        dx=0.5,
    )
    return Motion(
        name="hoi_clip",
        hierarchy=hierarchy,
        positions=pos,
        quaternions=quat,
        framerate=30.0,
        terrain=terrain,
        objects=[obj],
        meta={"dataset": "omomo"},
    )


def test_normalize_frax_profile_validation() -> None:
    assert _normalize_frax_profile(None) is None
    assert _normalize_frax_profile("  ") is None
    assert _normalize_frax_profile("EMR") == "emr"
    assert _normalize_frax_profile(" legacy ") == "legacy"
    with pytest.raises(ValueError, match="frax_profile"):
        _normalize_frax_profile("invalid")
    with pytest.raises(ValueError, match="string"):
        _normalize_frax_profile(123)  # type: ignore[arg-type]


def test_retarget_single_rejects_frax_profile_on_non_frax() -> None:
    motion = _scene_motion_with_object(4)
    model = SimpleNamespace(preset=SimpleNamespace(name="rp1"))
    with pytest.raises(ValueError, match="requires backend='frax'"):
        _retarget_single(
            model,
            "rp1",
            motion,
            "smpl",
            "newton",
            10,
            1.7,
            None,
            None,
            frax_profile="emr",
        )


def test_retarget_single_scene_forwards_frax_profile(monkeypatch, tmp_path: Path) -> None:
    pytest.importorskip("frax")
    captured: dict[str, object] = {}

    class _FakeScenePipeline:
        def __init__(self, *args, **kwargs) -> None:
            captured["kwargs"] = kwargs

        @classmethod
        def from_calibration(cls, *args, **kwargs):
            captured["from_calibration"] = kwargs
            return cls(**kwargs)

        def run(self, motion, *, progress_callback=None):
            return SimpleNamespace(name=motion.name, num_frames=motion.num_frames)

    from hhtools.retarget import frax_backend

    cal_file = tmp_path / "cal.yaml"
    cal_file.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(
        "hhtools.retarget.calibration.resolve_preset_calibration_file",
        lambda *args: cal_file,
    )
    monkeypatch.setitem(vars(frax_backend), "FraxScenePipeline", _FakeScenePipeline)
    monkeypatch.setitem(
        vars(frax_backend),
        "frax_config_for_preset",
        lambda preset, *, profile="legacy", scene=False: SimpleNamespace(
            profile=profile, scene=scene
        ),
    )

    motion = _scene_motion_with_object(4)
    model = SimpleNamespace(
        preset=SimpleNamespace(name="rp1", urdf_path=tmp_path / "rp1.urdf", ik_map={})
    )
    _retarget_single(
        model,
        "rp1",
        motion,
        "smpl",
        "frax",
        24,
        1.7,
        None,
        None,
        preset=model.preset,
        frax_profile="emr",
    )
    assert "from_calibration" in captured
    kw = captured["from_calibration"]
    assert isinstance(kw, dict)
    assert kw["frax_config"].profile == "emr"
    assert kw["frax_config"].scene is True
    assert kw["scene_config"].object_feedback is True
    assert kw["scene_config"].sole_edge_points is True
    assert kw["scene_config"].object_convex_parts is True


def test_h2r_route_accepts_and_rejects_emr_options(tmp_path: Path, monkeypatch) -> None:
    state = SimpleNamespace(
        motions={"loaded": {"motion": _scene_motion_with_object(4)}},
        robots={"robot": SimpleNamespace(preset=SimpleNamespace())},
    )
    jobs = _RecordingJobs()
    app = FastAPI()
    register_h2r_routes(app, state=state, jobs=jobs)
    monkeypatch.setattr(
        "hhtools.retarget.calibration.resolve_preset_calibration_file",
        lambda *args: tmp_path / "cal.yaml",
    )

    with TestClient(app) as client:
        ok = client.post(
            "/api/retarget",
            json={
                "robot": "robot",
                "motion_token": "loaded",
                "backend": "frax",
                "frax_profile": "EMR",
                "use_refined_object_poses": True,
            },
        )
        assert ok.status_code == 200
        assert jobs.calls[-1][1]["frax_profile"] == "emr"
        assert jobs.calls[-1][1]["use_refined_object_poses"] is True

        assert "window_repair" not in jobs.calls[-1][1]
        for toggle in (False, True):
            body = json.loads(ok.request.content)
            body["window_repair"] = toggle
            assert client.post(ok.request.url.path, json=body).status_code == 200
            assert jobs.calls[-1][1]["window_repair"] is toggle

        bad_backend = client.post(
            "/api/retarget",
            json={
                "robot": "robot",
                "motion_token": "loaded",
                "backend": "newton",
                "frax_profile": "emr",
            },
        )
        assert bad_backend.status_code == 422

        bad_refined = client.post(
            "/api/retarget",
            json={
                "robot": "robot",
                "motion_token": "loaded",
                "backend": "interaction_mesh",
                "use_refined_object_poses": True,
            },
        )
        assert bad_refined.status_code == 422

        bad_profile = client.post(
            "/api/retarget",
            json={
                "robot": "robot",
                "motion_token": "loaded",
                "backend": "frax",
                "frax_profile": "bogus",
            },
        )
        assert bad_profile.status_code == 422


def test_r2r_routes_accept_and_reject_frax_profile(tmp_path: Path, monkeypatch) -> None:
    target = SimpleNamespace(
        preset=SimpleNamespace(name="target", urdf_path=tmp_path / "target" / "robot.urdf")
    )
    state = SimpleNamespace(
        r2r_sources={"loaded": {"source_robot": "source"}},
        robots={"source": SimpleNamespace(), "target": target},
    )
    jobs = _RecordingJobs()
    app = FastAPI()
    register_r2r_routes(app, state=state, jobs=jobs, uploads=_UnusedUploads())
    monkeypatch.setattr(
        "hhtools.retarget.robot_to_robot.load_r2r_calibration",
        lambda *args, **kwargs: {"hip": 0.0},
    )

    with TestClient(app) as client:
        ok = client.post(
            "/api/r2r/retarget",
            json={
                "source": "source",
                "target": "target",
                "source_token": "loaded",
                "backend": "frax",
                "frax_profile": "EMR",
            },
        )
        assert ok.status_code == 200
        assert jobs.calls[-1][1]["frax_profile"] == "emr"

        assert "window_repair" not in jobs.calls[-1][1]
        for toggle in (False, True):
            body = json.loads(ok.request.content)
            body["window_repair"] = toggle
            assert client.post(ok.request.url.path, json=body).status_code == 200
            assert jobs.calls[-1][1]["window_repair"] is toggle

        bad = client.post(
            "/api/r2r/retarget",
            json={
                "source": "source",
                "target": "target",
                "source_token": "loaded",
                "backend": "newton",
                "frax_profile": "emr",
            },
        )
        assert bad.status_code == 422

        ok_batch = client.post(
            "/api/r2r/batch/retarget",
            json={
                "source": "source",
                "target": "target",
                "backend": " FRAX ",
                "window_repair": False,
                "frax_profile": "EMR",
            },
        )
        assert ok_batch.status_code == 200
        assert jobs.calls[-1][1]["window_repair"] is False
        assert jobs.calls[-1][1]["backend"] == "frax"
        assert jobs.calls[-1][1]["frax_profile"] == "emr"

        ok_batch_refined = client.post(
            "/api/r2r/batch/retarget",
            json={
                "source": "source",
                "target": "target",
                "backend": "frax",
                "use_refined_object_poses": True,
            },
        )
        assert ok_batch_refined.status_code == 200
        assert jobs.calls[-1][1]["use_refined_object_poses"] is True

        bad_batch_refined_newton = client.post(
            "/api/r2r/batch/retarget",
            json={
                "source": "source",
                "target": "target",
                "backend": "newton",
                "use_refined_object_poses": True,
            },
        )
        assert bad_batch_refined_newton.status_code == 422

        bad_batch = client.post(
            "/api/r2r/batch/retarget",
            json={
                "source": "source",
                "target": "target",
                "backend": "newton",
                "frax_profile": "emr",
            },
        )
        assert bad_batch.status_code == 422


def test_batch_and_export_routes_handle_emr_options(tmp_path: Path, monkeypatch) -> None:
    exported_calls: list[dict[str, object]] = []
    export_dirs: list[Path] = []

    def _fake_write_export(*args, **kwargs):
        dl_dir = Path(args[3])
        export_dirs.append(dl_dir)
        out_csv = dl_dir / "clip.csv"
        out_csv.write_text("0,0\n", encoding="utf-8")
        exported_calls.append(kwargs)
        return out_csv

    monkeypatch.setattr("hhtools.web.server.routes.batch._write_export", _fake_write_export)

    state = SimpleNamespace(
        motions={
            "export::frax_tok": {
                "retargeted": SimpleNamespace(),
                "robot": "rp1",
                "source_motion": SimpleNamespace(),
                "backend": "frax",
                "stem": "clip",
                "use_refined_object_poses": True,
            },
            "export::newton_tok": {
                "retargeted": SimpleNamespace(),
                "robot": "rp1",
                "source_motion": SimpleNamespace(),
                "backend": "newton",
                "stem": "clip",
            },
        },
        robots={"rp1": SimpleNamespace()},
        export_root=tmp_path,
    )
    jobs = _RecordingJobs()
    app = FastAPI()
    register_batch_routes(app, state=state, jobs=jobs)

    with TestClient(app) as client:
        ok = client.post(
            "/api/batch/retarget",
            json={
                "robot": "rp1",
                "backend": " FRAX ",
                "window_repair": False,
                "frax_profile": "EMR",
                "use_refined_object_poses": True,
            },
        )
        assert ok.status_code == 200
        assert jobs.calls[-1][1]["window_repair"] is False
        assert jobs.calls[-1][1]["backend"] == "frax"
        assert jobs.calls[-1][1]["frax_profile"] == "emr"
        assert jobs.calls[-1][1]["use_refined_object_poses"] is True

        bad_bool = client.post(
            "/api/batch/retarget",
            json={"robot": "rp1", "backend": "frax", "use_refined_object_poses": "false"},
        )
        assert bad_bool.status_code == 422

        bad_null_bool = client.post(
            "/api/batch/retarget",
            json={"robot": "rp1", "backend": "frax", "use_refined_object_poses": None},
        )
        assert bad_null_bool.status_code == 422

        bad_backend = client.post(
            "/api/batch/retarget",
            json={"robot": "rp1", "backend": "newton", "frax_profile": "emr"},
        )
        assert bad_backend.status_code == 422

        # Default export uses stored use_refined_object_poses=True in an isolated temp dir.
        r_def = client.get("/api/export/frax_tok")
        assert r_def.status_code == 200
        assert exported_calls[-1]["use_refined_object_poses"] is True

        # Query override to False gets its own distinct staging dir (no concurrent race).
        r_raw = client.get("/api/export/frax_tok?use_refined_object_poses=false")
        assert r_raw.status_code == 200
        assert exported_calls[-1]["use_refined_object_poses"] is False
        assert len(export_dirs) == 2
        assert export_dirs[0] != export_dirs[1]
        assert export_dirs[0] != tmp_path and export_dirs[1] != tmp_path
        assert not export_dirs[0].exists() and not export_dirs[1].exists()

        # Non-FRAX token rejects use_refined_object_poses=true
        r_bad = client.get("/api/export/newton_tok?use_refined_object_poses=true")
        assert r_bad.status_code == 422

        # Unsatisfiable Range header (416 early return in Starlette FileResponse) must still
        # clean up its temporary staging directory.
        r_range = client.get("/api/export/frax_tok", headers={"Range": "bytes=999999-"})
        assert r_range.status_code == 416
        assert not any(tmp_path.glob("dl-*"))


def test_compute_scaled_scene_applies_refined_poses_with_limit_frames(monkeypatch) -> None:
    from hhtools.retarget.newton_basic.config import ScalerConfig

    motion = _scene_motion_with_object(num_frames=6)
    scaler_cfg = ScalerConfig(
        model_height=1.7,
        human_height_assumption=1.7,
        root_joint="pelvis",
        joint_scales={"pelvis": 1.0},
    )
    monkeypatch.setattr(
        "hhtools.analysis.scaled_preview.resolve_web_scaler_config",
        lambda *args, **kwargs: scaler_cfg,
    )
    model = SimpleNamespace(preset=SimpleNamespace(name="rp1", ik_map={}))

    # Simulate limit_frames=4 (retargeted shorter than motion)
    raw_pos = np.zeros((4, 1, 3), dtype=np.float32)
    ref_pos = np.zeros((4, 1, 3), dtype=np.float32)
    ref_pos[:, 0, 0] = 0.05  # +5 cm refinement in X
    ref_quat = np.tile(np.array([[0.0, 0.0, 0.70710678, 0.70710678]], dtype=np.float32), (4, 1, 1))
    retargeted = SimpleNamespace(
        num_frames=4,
        meta={
            "object_feedback": {
                "raw_object_poses": {"positions": raw_pos},
                "refined_object_poses": {"positions": ref_pos, "quaternions_xyzw": ref_quat},
            }
        },
    )

    scene_raw = _compute_scaled_scene(
        model, "rp1", motion, "smpl", 1.7, retargeted=retargeted, use_refined_object_poses=False
    )
    scene_ref = _compute_scaled_scene(
        model, "rp1", motion, "smpl", 1.7, retargeted=retargeted, use_refined_object_poses=True
    )
    assert scene_raw is not None and scene_ref is not None
    assert scene_raw["object_poses_source"] == "raw"
    assert scene_ref["object_poses_source"] == "refined"
    assert len(scene_ref["objects"][0]["positions"]) == 4
    pos_raw = np.asarray(scene_raw["objects"][0]["positions"], dtype=np.float32)
    pos_ref = np.asarray(scene_ref["objects"][0]["positions"], dtype=np.float32)
    np.testing.assert_allclose(pos_ref[:, 0] - pos_raw[:, 0], 0.05, atol=1e-4)
    q_ref = np.asarray(scene_ref["objects"][0]["quaternions"], dtype=np.float32)
    np.testing.assert_allclose(q_ref[0], [0.0, 0.0, 0.70711, 0.70711], atol=1e-4)


def test_compute_scaled_scene_matches_export_under_root_trajectory_scale(monkeypatch) -> None:
    from hhtools.io.export_bundle import _object_track_blobs
    from hhtools.retarget.newton_basic.config import ScalerConfig
    from hhtools.retarget.newton_basic.scaler import HumanToRobotScaler

    motion = _scene_motion_with_object(num_frames=4)
    obj = motion.objects[0]
    cfg = ScalerConfig(
        model_height=1.7,
        human_height_assumption=1.7,
        root_joint="pelvis",
        joint_scales={"pelvis": 1.0},
        root_trajectory_scale=0.5,
    )
    scale = float(HumanToRobotScaler(motion.hierarchy, cfg, human_height=1.7).trajectory_scale)
    assert scale == pytest.approx(0.5)
    pos = (obj.positions[:, None, :] * scale).astype(np.float32)
    quat = obj.quaternions[:, None, :].astype(np.float32)
    delta = np.array([0.05, 0.0, 0.0], dtype=np.float32)
    fb = {
        "raw_object_poses": {"positions": pos, "quaternions_xyzw": quat},
        "refined_object_poses": {"positions": pos + delta, "quaternions_xyzw": quat},
    }
    ret = SimpleNamespace(
        num_frames=4,
        sample_rate=30.0,
        joint_q=np.zeros((4, 8), dtype=np.float32),
        meta={"object_feedback": fb, "smpl_scale": scale, "source_z_min": 0.0},
    )
    monkeypatch.setattr(
        "hhtools.analysis.scaled_preview.resolve_web_scaler_config",
        lambda *args, **kwargs: cfg,
    )
    model = SimpleNamespace(preset=SimpleNamespace(name="rp1", ik_map={}))

    for use_ref, expected_x0 in ((False, 0.25), (True, 0.30)):
        scene = _compute_scaled_scene(
            model,
            "rp1",
            motion,
            "smpl",
            1.7,
            retargeted=ret,
            use_refined_object_poses=use_ref,
        )
        blob = _object_track_blobs(
            ret,
            motion,
            smpl_scale=scale,
            z_offset=0.0,
            use_refined_object_poses=use_ref,
        )[0]
        assert scene is not None
        assert scene["scale_ratio"] == pytest.approx(0.5)
        assert float(scene["objects"][0]["positions"][0][0]) == pytest.approx(expected_x0, abs=1e-4)
        assert float(blob["positions"][0, 0]) == pytest.approx(expected_x0, abs=1e-4)
        np.testing.assert_allclose(
            np.asarray(scene["objects"][0]["positions"], dtype=np.float32),
            np.asarray(blob["positions"], dtype=np.float32),
            atol=1e-4,
        )
        np.testing.assert_allclose(
            np.asarray(scene["objects"][0]["extents"], dtype=np.float32),
            obj.extents * scale,
            atol=1e-4,
        )

    # Result skeleton preview must use the same solved scene scale so a wrist and prop
    # sharing source X=0.50 m remain co-located at 0.25 m (no 25 cm grasp drift).
    from hhtools.application.previews import _compute_scaled_preview

    motion_wrist = _scene_motion_with_object(num_frames=4)
    # Place bone 0 (pelvis) or a wrist bone at source X=0.50 m, same as prop X=0.50 m.
    motion_wrist.positions[:, 0, 0] = 0.50
    skel_preview = _compute_scaled_preview(
        model, "rp1", motion_wrist, "smpl", 1.7, retargeted=ret
    )
    scene_raw_w = _compute_scaled_scene(
        model, "rp1", motion_wrist, "smpl", 1.7, retargeted=ret, use_refined_object_poses=False
    )
    assert scene_raw_w is not None
    assert float(skel_preview["positions"][0][0][0]) == pytest.approx(0.25, abs=1e-4)
    assert float(scene_raw_w["objects"][0]["positions"][0][0]) == pytest.approx(0.25, abs=1e-4)

    # Dense (>=10 bones) skeleton preview + playback alignment must preserve BOTH X and Z
    # of the solver frame even when ankles sit at Z=0.40 m and robot sole differs.
    from hhtools.application.previews import (
        _align_scaled_preview_to_robot_playback,
        _anchor_scaled_preview_to_ik_root,
    )

    dense_names = [
        "pelvis", "spine", "chest", "neck", "head",
        "left_shoulder", "left_elbow", "left_wrist",
        "left_hip", "left_knee", "left_ankle", "right_ankle",
    ]
    dense_parents = [-1, 0, 1, 2, 3, 2, 5, 6, 0, 8, 9, 0]
    dense_pos = np.zeros((4, len(dense_names), 3), dtype=np.float32)
    dense_pos[:, 7, 0] = 0.50  # left_wrist at source (0.50, 0, 1.00)
    dense_pos[:, 7, 2] = 1.00
    dense_pos[:, 0, 2] = 0.90
    dense_pos[:, 10, 2] = 0.40  # elevated ankles at source Z=0.40 m (0.20 m after 0.5x scale)
    dense_pos[:, 11, 2] = 0.40
    dense_quat = np.zeros((4, len(dense_names), 4), dtype=np.float32)
    dense_quat[..., 3] = 1.0
    dense_obj = SceneObject(
        name="crate",
        positions=np.tile(np.array([[0.50, 0.0, 1.00]], dtype=np.float32), (4, 1)),
        quaternions=np.tile(np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32), (4, 1)),
        extents=np.array([0.2, 0.2, 0.2], dtype=np.float32),
    )
    dense_motion = Motion(
        name="dense_scene",
        hierarchy=Hierarchy.from_parent_indices(dense_names, dense_parents),
        positions=dense_pos,
        quaternions=dense_quat,
        framerate=30.0,
        up_axis="Z",
        objects=[dense_obj],
    )
    dense_model = SimpleNamespace(
        preset=SimpleNamespace(
            name="rp1",
            ik_map={"hips": "pelvis", "left_wrist": "left_wrist", "left_ankle": "left_ankle"},
        )
    )
    dense_cfg = ScalerConfig(
        model_height=1.7,
        human_height_assumption=1.7,
        root_joint="pelvis",
        joint_scales={n: 1.0 for n in dense_names},
        root_trajectory_scale=0.5,
    )
    dense_ret = SimpleNamespace(
        num_frames=4,
        sample_rate=30.0,
        joint_q=np.zeros((4, 8), dtype=np.float32),
        root_trajectory=np.tile(
            np.array([[0.0, 0.0, 0.9, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32), (4, 1)
        ),
        dof_trajectory=np.zeros((4, 1), dtype=np.float32),
        dof_names=("j0",),
        meta={
            "scene_solver": "frax",
            "objects_grounded": True,
            "smpl_scale": 0.5,
            "source_z_min": 0.0,
            "object_feedback": {
                "raw_object_poses": {
                    "positions": (dense_obj.positions[:, None, :] * 0.5).astype(np.float32),
                    "quaternions_xyzw": dense_obj.quaternions[:, None, :].astype(np.float32),
                },
            },
        },
    )
    monkeypatch.setattr(
        "hhtools.analysis.scaled_preview.resolve_web_scaler_config",
        lambda *args, **kwargs: dense_cfg,
    )
    dense_skel = _compute_scaled_preview(
        dense_model, "rp1", dense_motion, "smpl", 1.7, retargeted=dense_ret
    )
    dense_skel = _anchor_scaled_preview_to_ik_root(dense_skel, dense_ret, dense_motion)
    dense_skel = _align_scaled_preview_to_robot_playback(
        dense_model,
        dense_ret,
        dense_skel,
        {"frame_indices": [0, 1, 2, 3], "frames": [{"mesh_z_lift": 0.0}]},
    )
    dense_scene = _compute_scaled_scene(
        dense_model,
        "rp1",
        dense_motion,
        "smpl",
        1.7,
        retargeted=dense_ret,
        use_refined_object_poses=False,
    )
    assert dense_scene is not None
    wrist_idx = dense_skel["bone_names"].index("left_wrist")
    assert float(dense_skel["positions"][0][wrist_idx][0]) == pytest.approx(0.25, abs=1e-4)
    assert float(dense_skel["positions"][0][wrist_idx][2]) == pytest.approx(0.50, abs=1e-4)
    assert float(dense_scene["objects"][0]["positions"][0][0]) == pytest.approx(0.25, abs=1e-4)
    assert float(dense_scene["objects"][0]["positions"][0][2]) == pytest.approx(0.50, abs=1e-4)

    # Long (1200-frame) clip with a sharp turn run through the real preview bundle builder
    # used by both Web H2R routes and Agent H2R preview: skeleton, robot trajectory, and prop
    # previews must share one identical 600-row frame_indices array and stay co-located at
    # the exact same elapsed playback time.
    from hhtools.application.previews import _build_h2r_result_preview_bundle
    from hhtools.io.scene_serialize import serialize_scaled_preview

    n_long = 1200
    t_arr = np.linspace(0.0, 1.0, n_long, dtype=np.float32)
    long_pos = np.zeros((n_long, len(dense_names), 3), dtype=np.float32)
    # Sharp turn around mid-clip so turn-aware _downsample_indices(motion=motion) would differ
    # from uniform _downsample_indices(n_long, 600).
    long_pos[:, 0, 0] = np.where(t_arr < 0.5, t_arr * 2.0, 1.0)
    long_pos[:, 0, 1] = np.where(t_arr < 0.5, 0.0, (t_arr - 0.5) * 2.0)
    long_pos[:, 0, 2] = 0.90
    long_pos[:, 7, 0] = t_arr * 12.0  # wrist moves monotonically in X
    long_pos[:, 7, 2] = 1.00
    long_quat = np.zeros((n_long, len(dense_names), 4), dtype=np.float32)
    long_quat[..., 3] = 1.0
    long_obj = SceneObject(
        name="moving_box",
        positions=np.stack(
            [t_arr * 12.0, np.zeros_like(t_arr), np.full_like(t_arr, 1.0)], axis=-1
        ),
        quaternions=np.tile(np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32), (n_long, 1)),
        extents=np.array([0.2, 0.2, 0.2], dtype=np.float32),
    )
    long_motion = Motion(
        name="long_turn_scene",
        hierarchy=Hierarchy.from_parent_indices(dense_names, dense_parents),
        positions=long_pos,
        quaternions=long_quat,
        framerate=30.0,
        up_axis="Z",
        objects=[long_obj],
    )
    long_ret = SimpleNamespace(
        num_frames=n_long,
        sample_rate=30.0,
        joint_q=np.zeros((n_long, 8), dtype=np.float32),
        root_trajectory=np.tile(
            np.array([[0.0, 0.0, 0.9, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32), (n_long, 1)
        ),
        dof_trajectory=np.zeros((n_long, 1), dtype=np.float32),
        dof_names=("j0",),
        meta={
            "scene_solver": "frax",
            "objects_grounded": True,
            "smpl_scale": 0.5,
            "source_z_min": 0.0,
            "object_feedback": {
                "raw_object_poses": {
                    "positions": (long_obj.positions[:, None, :] * 0.5).astype(np.float32),
                    "quaternions_xyzw": long_obj.quaternions[:, None, :].astype(np.float32),
                },
            },
        },
    )

    class _StubURDF:
        def get_transform(self, _link: str):
            return np.eye(4, dtype=np.float64)

    long_model = SimpleNamespace(
        preset=SimpleNamespace(
            name="rp1",
            ik_map={"hips": "pelvis", "left_wrist": "left_wrist", "left_ankle": "left_ankle"},
            feet={},
        ),
        links=(SimpleNamespace(name="pelvis"),),
        urdf=_StubURDF(),
        dof_names=lambda: ["j0"],
        zero_configuration=lambda: {"j0": 0.0},
        apply_configuration=lambda _q: None,
        trimesh_scene=lambda *a, **kw: SimpleNamespace(
            graph=SimpleNamespace(nodes_geometry=[]), geometry={}
        ),
    )
    long_traj, long_skel, _diag, long_scene = _build_h2r_result_preview_bundle(
        long_model,
        "rp1",
        long_motion,
        "smpl",
        1.7,
        long_ret,
        max_frames=600,
        use_refined_object_poses=False,
    )
    assert long_scene is not None
    assert len(long_traj["frames"]) == 600
    assert long_skel["frame_indices"] == long_traj["frame_indices"]
    assert len(long_skel["positions"]) == 600
    assert len(long_scene["objects"][0]["positions"]) == 600
    # Verify exact playback parity at identical elapsed time (mirroring timelineFrameAtTime).
    elapsed = 0.685 * float(long_traj["duration"])
    row_robot = round((elapsed / float(long_traj["duration"])) * (len(long_traj["frames"]) - 1))
    row_skel = round((elapsed / float(long_skel["duration"])) * (len(long_skel["positions"]) - 1))
    assert row_skel == row_robot
    w_idx_long = long_skel["bone_names"].index("left_wrist")
    assert float(long_skel["positions"][row_skel][w_idx_long][0]) == pytest.approx(
        float(long_scene["objects"][0]["positions"][row_robot][0]), abs=1e-3
    )

    # Compact Newton scaled preview must preserve motion framerate and robot duration convention
    # (61 frames @ 60 Hz -> 1.000 s, not 61/30 = 2.033 s).
    compact_prev = SimpleNamespace(
        num_frames=61,
        joint_names=("hips", "left_wrist"),
        transforms=np.zeros((61, 2, 7), dtype=np.float32),
    )
    compact_doc = serialize_scaled_preview(compact_prev, framerate=60.0)
    assert compact_doc["framerate"] == pytest.approx(60.0)
    assert compact_doc["duration"] == pytest.approx(1.0, abs=1e-6)

    # Short (4-frame @ 60 Hz) clip through the shared builder: skeleton overlay must adopt the
    # robot trajectory's clamped 0.100 s playback duration so 50 ms lands at the same row.
    short_motion = Motion(
        name="short_60hz",
        hierarchy=Hierarchy.from_parent_indices(dense_names, dense_parents),
        positions=long_pos[:4].copy(),
        quaternions=long_quat[:4].copy(),
        framerate=60.0,
        up_axis="Z",
        objects=[
            SceneObject(
                name="moving_box",
                positions=long_obj.positions[:4].copy(),
                quaternions=long_obj.quaternions[:4].copy(),
                extents=long_obj.extents.copy(),
            )
        ],
    )
    short_ret = SimpleNamespace(
        num_frames=4,
        sample_rate=60.0,
        joint_q=np.zeros((4, 8), dtype=np.float32),
        root_trajectory=long_ret.root_trajectory[:4].copy(),
        dof_trajectory=long_ret.dof_trajectory[:4].copy(),
        dof_names=("j0",),
        meta={
            "scene_solver": "frax",
            "objects_grounded": True,
            "smpl_scale": 0.5,
            "source_z_min": 0.0,
            "object_feedback": {
                "raw_object_poses": {
                    "positions": (long_obj.positions[:4, None, :] * 0.5).astype(np.float32),
                    "quaternions_xyzw": long_obj.quaternions[:4, None, :].astype(np.float32),
                },
            },
        },
    )
    s_traj, s_skel, _s_diag, s_scene = _build_h2r_result_preview_bundle(
        long_model,
        "rp1",
        short_motion,
        "smpl",
        1.7,
        short_ret,
        max_frames=600,
        use_refined_object_poses=False,
    )
    assert s_scene is not None
    assert float(s_traj["duration"]) == pytest.approx(0.1, abs=1e-6)
    assert float(s_skel["duration"]) == pytest.approx(float(s_traj["duration"]), abs=1e-6)
    assert float(s_skel["playback_duration"]) == pytest.approx(0.1, abs=1e-6)
    t50 = 0.05
    r_robot_50 = (t50 / float(s_traj["duration"])) * (len(s_traj["frames"]) - 1)
    r_skel_50 = (t50 / float(s_skel["duration"])) * (len(s_skel["positions"]) - 1)
    assert r_skel_50 == pytest.approx(r_robot_50, abs=1e-6)

    # Solved PARC-MS terrain preview must match export height (no extra pre-solve 0.05*scale lift),
    # while pre-solve preview (retargeted=None) retains the viewer lift.
    from hhtools.core.scene import TerrainHeightfield
    from hhtools.io.export_bundle import _scaled_terrain

    flat_hf = TerrainHeightfield(
        hf=np.zeros((4, 4), dtype=np.float32),
        hf_maxmin=np.zeros((4, 4, 2), dtype=np.float32),
        min_point=np.array([0.0, 0.0], dtype=np.float32),
        dx=0.5,
    )
    parc_motion = _scene_motion_with_object(num_frames=4)
    parc_motion.objects = []
    parc_motion.terrain = flat_hf
    parc_motion.meta["dataset"] = "parc_ms"
    ret_parc = SimpleNamespace(
        num_frames=4,
        sample_rate=30.0,
        joint_q=np.zeros((4, 8), dtype=np.float32),
        meta={
            "terrain_grounded": True,
            "smpl_scale": 0.5,
            "source_z_min": 0.0,
            "source_terrain_z_offset": 0.0,
        },
    )
    monkeypatch.setattr(
        "hhtools.analysis.scaled_preview.resolve_web_scaler_config",
        lambda *args, **kwargs: cfg,
    )
    pre_scene = _compute_scaled_scene(
        model, "rp1", parc_motion, "smpl", 1.7, retargeted=None
    )
    post_scene = _compute_scaled_scene(
        model, "rp1", parc_motion, "smpl", 1.7, retargeted=ret_parc
    )
    exported_hf = _scaled_terrain(parc_motion, smpl_scale=0.5, z_terrain=0.0)
    assert pre_scene is not None and post_scene is not None and exported_hf is not None
    pre_z = float(np.asarray(pre_scene["terrain"]["vertices"], dtype=np.float32)[:, 2].mean())
    post_z = float(np.asarray(post_scene["terrain"]["vertices"], dtype=np.float32)[:, 2].mean())
    exp_verts, _ = exported_hf.triangulate()
    exp_z = float(np.asarray(exp_verts, dtype=np.float32)[:, 2].mean())
    assert pre_z == pytest.approx(0.05, abs=1e-4)
    assert post_z == pytest.approx(exp_z, abs=1e-5)
    assert post_z == pytest.approx(0.0, abs=1e-5)


def test_cli_reproduction_includes_emr_flags(tmp_path: Path) -> None:
    clip = tmp_path / "clip.npz"
    clip.write_bytes(b"npz")
    state = SimpleNamespace(upload_root=tmp_path / "uploads")
    runtime = WebJobRuntime(
        state=state, scheduler=SimpleNamespace(), max_retained_jobs=10, job_ttl_seconds=60.0
    )

    flat = runtime.cli_reproduction(
        "retarget",
        {
            "robot": "rp1",
            "backend": "frax",
            "source_path": str(clip),
            "frax_profile": "emr",
        },
    )
    assert flat["available"] is True
    assert "--backend frax --frax-profile emr" in str(flat["command"])
    assert "--window-repair" not in str(flat["command"])
    for toggle, flag in [(False, "--no-window-repair"), (True, "--window-repair")]:
        replay = runtime.cli_reproduction(
            "retarget",
            {"robot": "rp1", "backend": "frax", "source_path": str(clip), "window_repair": toggle},
        )
        assert flag in str(replay["command"])

    scene = runtime.cli_reproduction(
        "retarget",
        {
            "robot": "rp1",
            "backend": "frax",
            "has_scene": True,
            "source_path": str(clip),
            "frax_profile": "emr",
            "use_refined_object_poses": True,
        },
    )
    assert scene["available"] is True
    assert "--solver frax --frax-profile emr --use-refined-object-poses" in str(scene["command"])

    invalid = runtime.cli_reproduction(
        "retarget",
        {
            "robot": "rp1",
            "backend": "newton",
            "source_path": str(clip),
            "frax_profile": "emr",
        },
    )
    assert invalid["available"] is False

    mixed_batch = runtime.cli_reproduction(
        "batch",
        {
            "robot": "rp1",
            "backend": "frax",
            "frax_profile": "emr",
            "entries": [
                {"source_path": str(clip), "has_scene": False},
                {"source_path": str(clip), "has_scene": True},
            ],
        },
    )
    assert mixed_batch["available"] is False

    # Enriched entries carrying motion_category (without has_scene) must also block mixed routes.
    mixed_cat = runtime.cli_reproduction(
        "batch",
        {
            "robot": "rp1",
            "backend": "frax",
            "entries": [
                {"source_path": str(clip), "motion_category": "motion"},
                {"source_path": str(clip), "motion_category": "terrain"},
            ],
        },
    )
    assert mixed_cat["available"] is False

    # Persisted frax_routes from batch execution governs CLI reproduction.
    mixed_routes = runtime.cli_reproduction(
        "batch",
        {
            "robot": "rp1",
            "backend": "frax",
            "frax_routes": ["flat", "scene"],
            "entries": [{"source_path": str(clip)}],
        },
    )
    assert mixed_routes["available"] is False

    unknown_routes = runtime.cli_reproduction(
        "batch",
        {
            "robot": "rp1",
            "backend": "frax",
            "entries": [{"source_path": str(clip)}],
        },
    )
    assert unknown_routes["available"] is False

    all_flat = runtime.cli_reproduction(
        "batch",
        {
            "robot": "rp1",
            "backend": "frax",
            "frax_routes": ["flat"],
            "entries": [{"source_path": str(clip), "has_scene": False}],
        },
    )
    assert all_flat["available"] is True
    assert "hhtools retarget run" in str(all_flat["command"])

    # Partially failed batch: solver_log only recorded "flat", but a failed scene entry
    # is still in entries -> must NOT emit a flat command for both clips.
    partial_fail = runtime.cli_reproduction(
        "batch",
        {
            "robot": "rp1",
            "backend": "frax",
            "frax_routes": ["flat"],
            "entries": [
                {"source_path": str(clip), "has_scene": False},
                {"source_path": str(clip), "has_scene": True},
            ],
        },
    )
    assert partial_fail["available"] is False

    # Known scene entry + unknown entry when batch-level has_scene is False -> conflict.
    known_plus_unknown = runtime.cli_reproduction(
        "batch",
        {
            "robot": "rp1",
            "backend": "frax",
            "has_scene": False,
            "entries": [
                {"source_path": str(clip), "has_scene": True},
                {"source_path": str(clip)},
            ],
        },
    )
    assert known_plus_unknown["available"] is False

    # Single-route OMOMO batch where entries resolved to smplx (even with surrounding spaces)
    # while request fallback is smpl must emit --calibration-reference smplx, not ' smplx '.
    omomo_batch = runtime.cli_reproduction(
        "batch",
        {
            "robot": "rp1",
            "backend": "frax",
            "reference": "smpl",
            "entries": [
                {"source_path": str(clip), "motion_category": "object", "reference": " smplx "},
            ],
        },
    )
    assert omomo_batch["available"] is True
    assert "--calibration-reference smplx" in str(omomo_batch["command"])
    assert "' smplx '" not in str(omomo_batch["command"])

    # Missing source_path on any entry must mark reproduction unavailable rather than dropping it.
    missing_path = runtime.cli_reproduction(
        "batch",
        {
            "robot": "rp1",
            "backend": "frax",
            "entries": [
                {"source_path": str(clip), "has_scene": False},
                {"has_scene": False},
            ],
        },
    )
    assert missing_path["available"] is False

    # Non-string reference field must return available=False instead of raising AttributeError.
    bad_ref_type = runtime.cli_reproduction(
        "batch",
        {
            "robot": "rp1",
            "backend": "frax",
            "entries": [{"source_path": str(clip), "has_scene": False, "reference": 12}],
        },
    )
    assert bad_ref_type["available"] is False


def test_r2r_scene_forwards_frax_profile(monkeypatch, tmp_path: Path) -> None:
    pytest.importorskip("frax")
    from hhtools.retarget import robot_to_robot as r2r

    captured: dict[str, object] = {}

    class _FakeScenePipeline:
        def __init__(self, *args, **kwargs) -> None:
            captured["kwargs"] = kwargs

        def run(self, motion, *, progress_callback=None):
            return SimpleNamespace(name=motion.name, num_frames=motion.num_frames, meta={})

    from hhtools.retarget import frax_backend

    monkeypatch.setitem(vars(frax_backend), "FraxScenePipeline", _FakeScenePipeline)
    monkeypatch.setitem(
        vars(frax_backend),
        "frax_config_for_preset",
        lambda preset, *, profile="legacy", scene=False: SimpleNamespace(
            profile=profile, scene=scene
        ),
    )
    from hhtools.retarget.newton_basic.config import ScalerConfig

    monkeypatch.setattr(
        r2r,
        "_build_scaler_config",
        lambda *args, **kwargs: (
            ScalerConfig(
                model_height=1.7,
                human_height_assumption=1.7,
                root_joint="pelvis",
                joint_scales={"pelvis": 1.0},
            ),
            SimpleNamespace(height_m=1.7, joint_names=("pelvis",)),
        ),
    )

    motion = _scene_motion_with_object(4)
    src_model = SimpleNamespace(preset=SimpleNamespace(name="src"))
    tgt_model = SimpleNamespace(
        preset=SimpleNamespace(
            name="tgt",
            urdf_path=tmp_path / "tgt.urdf",
            ik_map={},
            feet={},
            meta={},
        )
    )
    r2r.retarget_robot_to_robot(
        src_model,
        tgt_model,
        source_motion=motion,
        calibrated_joint_q={"hip": 0.0},
        backend="frax",
        frax_profile="emr",
    )
    kw = captured["kwargs"]
    assert isinstance(kw, dict)
    assert kw["frax_config"].profile == "emr"
    assert kw["frax_config"].scene is True
    assert kw["scene_config"].object_feedback is True


def test_object_track_blob_resampled_without_source_num_frames() -> None:
    ob = SceneObject(
        name="box",
        positions=np.array([[0.0, 0.0, 0.5], [1.0, 0.0, 0.5], [2.0, 0.0, 0.5]], dtype=np.float32),
        quaternions=np.tile(np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32), (3, 1)),
        extents=np.array([0.2, 0.2, 0.2], dtype=np.float32),
        scale=1.0,
    )
    retargeted = SimpleNamespace(
        sample_rate=60.0,
        joint_q=np.zeros((5, 7), dtype=np.float32),
    )
    blob = _object_track_blob(
        ob,
        retargeted,
        smpl_scale=1.0,
        z_offset=0.0,
        source_rate=30.0,
        source_num_frames=None,
    )
    pos = np.asarray(blob["positions"], dtype=np.float32)
    assert pos.shape == (5, 3)
    np.testing.assert_allclose(pos[:, 0], [0.0, 0.5, 1.0, 1.5, 2.0], atol=1e-4)

    # Downsampling 6 frames @ 60 Hz -> 3 frames @ 30 Hz without source_num_frames
    # must preserve the terminal pose rather than truncating the last source frame.
    ob_down = SceneObject(
        name="box_down",
        positions=np.column_stack(
            [
                np.arange(6, dtype=np.float32),
                np.zeros(6, dtype=np.float32),
                np.full(6, 0.5, dtype=np.float32),
            ]
        ),
        quaternions=np.tile(np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32), (6, 1)),
        extents=np.array([0.2, 0.2, 0.2], dtype=np.float32),
        scale=1.0,
    )
    ret_down = SimpleNamespace(sample_rate=30.0, joint_q=np.zeros((3, 7), dtype=np.float32))
    blob_down = _object_track_blob(
        ob_down,
        ret_down,
        smpl_scale=1.0,
        z_offset=0.0,
        source_rate=60.0,
        source_num_frames=None,
    )
    pos_down = np.asarray(blob_down["positions"], dtype=np.float32)
    assert pos_down.shape == (3, 3)
    np.testing.assert_allclose(pos_down[:, 0], [0.0, 2.5, 5.0], atol=1e-4)


def test_compute_scaled_scene_static_prop_and_explicit_frame_indices(monkeypatch) -> None:
    from hhtools.retarget.newton_basic.config import ScalerConfig

    motion = _scene_motion_with_object(num_frames=6)
    # Single-pose static prop on a multi-frame clip (FRAX holds the single pose).
    motion.objects[0].positions = motion.objects[0].positions[:1].copy()
    motion.objects[0].quaternions = motion.objects[0].quaternions[:1].copy()
    scaler_cfg = ScalerConfig(
        model_height=1.7,
        human_height_assumption=1.7,
        root_joint="pelvis",
        joint_scales={"pelvis": 1.0},
    )
    monkeypatch.setattr(
        "hhtools.analysis.scaled_preview.resolve_web_scaler_config",
        lambda *args, **kwargs: scaler_cfg,
    )
    model = SimpleNamespace(preset=SimpleNamespace(name="rp1", ik_map={}))

    # Explicit frame_indices must sample the exact requested frames of a moving prop.
    moving_motion = _scene_motion_with_object(num_frames=6)
    scene_moving = _compute_scaled_scene(
        model,
        "rp1",
        moving_motion,
        "smpl",
        1.7,
        use_refined_object_poses=False,
        frame_indices=[0, 2, 5],
    )
    assert scene_moving is not None
    moving_pos = np.asarray(scene_moving["objects"][0]["positions"], dtype=np.float32)
    assert moving_pos.shape == (3, 3)
    np.testing.assert_allclose(moving_pos[:, 0], [0.5, 0.7, 1.0], atol=1e-4)

    # Default raw preview must hold-extend a 1-pose static prop instead of raising IndexError.
    scene_raw = _compute_scaled_scene(
        model,
        "rp1",
        motion,
        "smpl",
        1.7,
        use_refined_object_poses=False,
        frame_indices=[0, 2, 5],
    )
    assert scene_raw is not None
    static_pos = np.asarray(scene_raw["objects"][0]["positions"], dtype=np.float32)
    assert static_pos.shape == (3, 3)
    np.testing.assert_allclose(static_pos[:, 0], [0.5, 0.5, 0.5], atol=1e-4)


def test_r2r_public_api_rejects_frax_profile_on_non_frax(tmp_path: Path) -> None:
    from hhtools.retarget import robot_to_robot as r2r

    motion = _scene_motion_with_object(4)
    src_model = SimpleNamespace(preset=SimpleNamespace(name="src"))
    tgt_model = SimpleNamespace(
        preset=SimpleNamespace(
            name="tgt",
            urdf_path=tmp_path / "tgt.urdf",
            ik_map={},
            feet={},
            meta={},
        )
    )
    with pytest.raises(ValueError, match="frax_profile"):
        r2r.retarget_robot_to_robot(
            src_model,
            tgt_model,
            source_motion=motion,
            calibrated_joint_q={"hip": 0.0},
            backend="newton",
            frax_profile="emr",
        )


def test_legacy_job_spec_validation_rejects_string_bool_and_r2r_refined() -> None:
    from hhtools.contracts.legacy_jobs import JobSpecError, normalize_job_spec

    ok = normalize_job_spec(
        {
            "schema_version": 1,
            "kind": "retarget",
            "request": {
                "backend": " FRAX ",
                "frax_profile": "EMR",
                "use_refined_object_poses": False,
            },
        }
    )
    assert ok["request"]["backend"] == "frax"
    assert ok["request"]["frax_profile"] == "emr"
    assert ok["request"]["use_refined_object_poses"] is False

    with pytest.raises(JobSpecError, match="use_refined_object_poses"):
        normalize_job_spec(
            {
                "schema_version": 1,
                "kind": "retarget",
                "request": {
                    "backend": "frax",
                    "use_refined_object_poses": "false",
                },
            }
        )

    ok_r2r_batch = normalize_job_spec(
        {
            "schema_version": 1,
            "kind": "r2r_batch",
            "request": {
                "backend": "frax",
                "use_refined_object_poses": True,
            },
        }
    )
    assert ok_r2r_batch["request"]["use_refined_object_poses"] is True

    ok_r2r = normalize_job_spec(
        {
            "schema_version": 1,
            "kind": " r2r_retarget ",
            "request": {
                "backend": "frax",
                "use_refined_object_poses": True,
            },
        }
    )
    assert ok_r2r["request"]["use_refined_object_poses"] is True

    with pytest.raises(JobSpecError, match="use_refined_object_poses"):
        normalize_job_spec(
            {
                "schema_version": 1,
                "kind": "r2r_retarget",
                "request": {
                    "backend": "newton",
                    "use_refined_object_poses": True,
                },
            }
        )


def test_serialize_motion_handles_single_pose_prop() -> None:
    from hhtools.io.scene_serialize import serialize_motion

    motion = _scene_motion_with_object(num_frames=6)
    motion.objects[0].positions = motion.objects[0].positions[:1].copy()
    motion.objects[0].quaternions = motion.objects[0].quaternions[:1].copy()

    payload = serialize_motion(motion)
    objs = payload["objects"]
    assert len(objs) == 1
    assert len(objs[0]["positions"]) == 6
    np.testing.assert_allclose(objs[0]["positions"][-1], objs[0]["positions"][0], atol=1e-4)


def test_mesh_playback_z_lift_serializes_concurrent_model_mutations(monkeypatch) -> None:
    import dataclasses
    import gc
    import threading
    import time

    from hhtools.application.previews import _align_scaled_preview_to_robot_playback
    from hhtools.io import scene_serialize

    class _SharedModel:
        def __init__(self) -> None:
            self.active_dof = 0.0

        def apply_configuration(self, cfg: dict[str, float]) -> None:
            self.active_dof = float(cfg["j0"])

        def trimesh_scene(self):
            # Sleep BEFORE reading active_dof so an unprotected concurrent writer
            # reliably corrupts the pose between apply and mesh read.
            time.sleep(0.03)
            val = self.active_dof
            return SimpleNamespace(bounds=np.array([[0.0, 0.0, val], [0.0, 0.0, val + 1.0]]))

    model = _SharedModel()
    monkeypatch.setattr(
        scene_serialize,
        "apply_retarget_dof",
        lambda m, names, vals: setattr(m, "active_dof", float(vals[0])),
    )
    monkeypatch.setattr(
        scene_serialize,
        "scene_min_mesh_z",
        lambda scene, rot=None: float(scene.bounds[0, 2]),
    )
    monkeypatch.setattr(
        "hhtools.robot.foot_geometry.scene_min_mesh_z",
        lambda scene, rot=None: float(scene.bounds[0, 2]),
    )

    export_lifts: list[float] = []
    preview_z: list[float] = []
    preview_ready = threading.Event()

    def _export_worker() -> None:
        preview_ready.set()
        lift = scene_serialize._mesh_playback_z_lift(
            model,
            ["j0"],
            np.array([-0.25], dtype=np.float32),
            np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float32),
            sole_depth_ref=None,
            ik_map={},
        )
        export_lifts.append(lift)

    def _preview_worker() -> None:
        preview_ready.wait()
        time.sleep(0.005)
        scaled = {"bone_names": ["left_foot"], "positions": [[[0.0, 0.0, 0.0]]]}
        traj = {"frame_indices": [0], "frames": [{"mesh_z_lift": 0.0}]}
        ret = SimpleNamespace(
            root_trajectory=np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32),
            dof_names=["j0"],
            dof_trajectory=np.array([[-0.75]], dtype=np.float32),
        )
        out = _align_scaled_preview_to_robot_playback(model, ret, scaled, traj)
        preview_z.append(float(out["positions"][0][0][2]))

    t1 = threading.Thread(target=_export_worker)
    t2 = threading.Thread(target=_preview_worker)
    t1.start()
    t2.start()
    t1.join()
    t2.join()
    assert export_lifts == [pytest.approx(0.25)]
    assert preview_z == [pytest.approx(-0.75)]

    # Verify model-bound locks do not leak entries for either unhashable dataclasses
    # or slots-only non-weakrefable dataclasses.
    @dataclasses.dataclass
    class _UnhashableModel:
        x: list[int] = dataclasses.field(default_factory=list)

    @dataclasses.dataclass(slots=True)
    class _SlottedModel:
        x: int = 0

    before = len(scene_serialize._MODEL_LOCKS_BY_ID)
    for _ in range(20):
        m1 = _UnhashableModel()
        _ = scene_serialize._model_pose_lock(m1)
        m2 = _SlottedModel()
        _ = scene_serialize._model_pose_lock(m2)
    gc.collect()
    assert len(scene_serialize._MODEL_LOCKS_BY_ID) == before


def test_batch_sequential_resolver_failure_clears_stale_has_scene(
    monkeypatch, tmp_path: Path
) -> None:
    from hhtools.web.server.batch_runtime import _run_batch_entries_sequential

    entry_missing = {
        "dataset": "amass",
        "folder_label": "amass",
        "sequence_id": "gone.npz",
        "source_path": str(tmp_path / "gone.npz"),
        "stem": "gone",
        "has_scene": True,
    }
    monkeypatch.setattr(
        "hhtools.services.motion_library_links.library_entry_for_load",
        lambda **kwargs: (_ for _ in ()).throw(FileNotFoundError("gone.npz")),
    )
    errors: list[str] = []
    failures: list[dict] = []
    state = SimpleNamespace(export_root=tmp_path / "exp", save_dir=tmp_path / "save", cache={})
    job = SimpleNamespace(
        id="j-batch",
        message="",
        progress=0.0,
        clip_progress=0.0,
        eta_seconds=None,
    )
    _run_batch_entries_sequential(
        [entry_missing],
        SimpleNamespace(),
        "rp1",
        "smpl",
        "frax",
        24,
        1.7,
        None,
        None,
        None,
        "csv",
        True,
        tmp_path / "out",
        state,
        job=job,
        job_id="j-batch",
        out_name="out",
        written=[],
        errors=errors,
        failures=failures,
        failure_log=None,
        batch_t0=0.0,
    )
    assert "has_scene" not in entry_missing
    assert len(failures) == 1
    assert failures[0]["stage"] == "load"


def test_clip_ground_snap_acquires_model_pose_lock(monkeypatch) -> None:
    import threading

    from hhtools.retarget import clip_ground_snap as cgs
    from hhtools.robot.foot_geometry import model_pose_lock

    class _InstrumentedRLock:
        def __init__(self) -> None:
            self._lock = threading.RLock()
            self._owner: int | None = None
            self._depth = 0
            self.acquires = 0

        def acquire(self, blocking: bool = True, timeout: float = -1) -> bool:
            ok = self._lock.acquire(blocking, timeout)
            if ok:
                self._owner = threading.get_ident()
                self._depth += 1
                self.acquires += 1
            return ok

        def release(self) -> None:
            self._depth -= 1
            if self._depth == 0:
                self._owner = None
            self._lock.release()

        def __enter__(self) -> _InstrumentedRLock:
            self.acquire()
            return self

        def __exit__(self, exc_type, exc, tb) -> None:
            self.release()

        def owned_by_current_thread(self) -> bool:
            return self._depth > 0 and self._owner == threading.get_ident()

    lock = _InstrumentedRLock()
    seen_events: list[str] = []
    worker_errors: list[BaseException] = []

    class _FakeRobot:
        def __init__(self) -> None:
            self._hhtools_pose_lock = lock
            self.active_dof = 0.7

        def dof_names(self) -> list[str]:
            return ["j0"]

        def zero_configuration(self) -> dict[str, float]:
            return {"j0": 0.0}

        def apply_configuration(self, cfg: dict[str, float]) -> None:
            assert lock.owned_by_current_thread(), "apply_configuration called without pose lock"
            seen_events.append(f"apply:{cfg['j0']}")
            self.active_dof = float(cfg["j0"])

    robot = _FakeRobot()
    assert model_pose_lock(robot) is lock

    def _snap(r):
        assert lock.owned_by_current_thread(), "snapshot_configuration called without pose lock"
        seen_events.append("snapshot")
        return {"j0": r.active_dof}

    def _frame_z(r, root, foot_parts):
        assert lock.owned_by_current_thread(), "frame_min_foot_world_z called without pose lock"
        seen_events.append("frame_z")
        return 0.0

    monkeypatch.setattr(cgs, "_foot_link_parts", lambda r: [("left_foot", ())])
    monkeypatch.setattr(cgs, "snapshot_configuration", _snap)
    monkeypatch.setattr(cgs, "frame_min_foot_world_z", _frame_z)

    def _snap_worker() -> None:
        try:
            q = np.array([[0.0, 0.0, 0.9, 0.0, 0.0, 0.0, 1.0, -0.4]], dtype=np.float64)
            cgs._collect_clip_foot_world_zs(robot, q, root_coord_count=7, upright_only=False)
        except BaseException as exc:  # noqa: BLE001
            worker_errors.append(exc)

    t = threading.Thread(target=_snap_worker)
    t.start()
    t.join()
    assert not worker_errors, f"worker failed: {worker_errors[0]!r}"
    assert seen_events == ["snapshot", "apply:-0.4", "frame_z", "apply:0.7"]
    assert lock.acquires >= 1
    assert lock._depth == 0
    assert robot.active_dof == pytest.approx(0.7)


def test_calibration_builders_preserve_incoming_model_pose(tmp_path: Path) -> None:
    from hhtools.retarget.calibration.calibration import (
        RobotRetargetCalibration,
        build_scaler_config_soma_style,
        derive_calibration_params,
    )
    from hhtools.retarget.calibration.reference import load_reference_pose
    from hhtools.retarget.newton_basic.rest_pose import rest_pose_from_reference
    from hhtools.robot.foot_geometry import snapshot_configuration
    from tests.retarget.frax_toy_robot import toy_humanoid_urdf, write_toy_robot

    base_xml = toy_humanoid_urdf()
    ref = load_reference_pose("smplx")
    rest_pose = rest_pose_from_reference(ref)

    variants: list[tuple[str, str]] = [("fixed", base_xml)]
    for root_kind in ("floating", "planar"):
        patched = base_xml.replace(
            '<link name="pelvis">',
            '<link name="world"/>'
            f'<joint name="root_base_joint" type="{root_kind}">'
            '<parent link="world"/><child link="pelvis"/><axis xyz="0 0 1"/></joint>'
            '<link name="pelvis">',
            1,
        )
        variants.append((root_kind, patched))

    for tag, urdf_xml in variants:
        model = write_toy_robot(tmp_path / f"toy_cal_pose_{tag}", urdf=urdf_xml)
        dof_names = list(model.dof_names())
        assert dof_names
        first_joint = dof_names[0]
        incoming = dict(model.zero_configuration())
        incoming[first_joint] = 0.7
        model.apply_configuration(incoming)

        joint_slot = model.urdf.actuated_dof_indices[
            model.urdf.actuated_joint_names.index(first_joint)
        ][0]
        expected_cfg = np.asarray(model.urdf.cfg, dtype=np.float64).copy()
        assert expected_cfg[joint_slot] == pytest.approx(0.7)
        assert snapshot_configuration(model)[first_joint] == pytest.approx(0.7)

        cal = RobotRetargetCalibration(
            robot=model.preset.name,
            reference="smplx",
            calibrated_joint_q=model.zero_configuration(),
        )
        derive_calibration_params(cal, model)
        assert np.allclose(model.urdf.cfg, expected_cfg)
        assert float(model.urdf.cfg[joint_slot]) == pytest.approx(0.7)

        build_scaler_config_soma_style(cal, model, rest_pose)
        assert np.allclose(model.urdf.cfg, expected_cfg)
        assert float(model.urdf.cfg[joint_slot]) == pytest.approx(0.7)


def test_r2r_flat_whitespace_frax_profile_normalizes_to_none(monkeypatch, tmp_path: Path) -> None:
    from hhtools.retarget import frax_backend
    from hhtools.retarget import robot_to_robot as r2r
    from hhtools.retarget.newton_basic.config import ScalerConfig

    captured: dict[str, object] = {}

    class _FakeFlatPipeline:
        def __init__(self, *args, **kwargs) -> None:
            captured["frax_config"] = kwargs.get("frax_config")

        def run(self, motion, *, progress_callback=None):
            return SimpleNamespace(name=motion.name, num_frames=motion.num_frames, meta={})

    monkeypatch.setitem(vars(frax_backend), "FraxPipeline", _FakeFlatPipeline)
    monkeypatch.setitem(
        vars(frax_backend),
        "frax_config_for_preset",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("must not call with blank")),
    )
    monkeypatch.setattr(
        r2r,
        "_build_scaler_config",
        lambda *args, **kwargs: (
            ScalerConfig(
                model_height=1.7,
                human_height_assumption=1.7,
                root_joint="pelvis",
                joint_scales={"pelvis": 1.0},
            ),
            SimpleNamespace(height_m=1.7, joint_names=("pelvis",)),
        ),
    )

    motion = _scene_motion_with_object(4)
    motion.terrain = None
    motion.objects = []
    src_model = SimpleNamespace(preset=SimpleNamespace(name="src"))
    tgt_model = SimpleNamespace(
        preset=SimpleNamespace(
            name="tgt",
            urdf_path=tmp_path / "tgt.urdf",
            ik_map={},
            feet={},
            meta={},
        )
    )
    r2r.retarget_robot_to_robot(
        src_model,
        tgt_model,
        source_motion=motion,
        calibrated_joint_q={"hip": 0.0},
        backend="frax",
        frax_profile="   ",
    )
    assert captured["frax_config"] is None

    # Blank whitespace frax_profile must not conflict with an explicit frax_config.
    explicit_cfg = SimpleNamespace(profile="emr")
    r2r.retarget_robot_to_robot(
        src_model,
        tgt_model,
        source_motion=motion,
        calibrated_joint_q={"hip": 0.0},
        backend="frax",
        frax_config=explicit_cfg,
        frax_profile="   ",
    )
    assert captured["frax_config"] is explicit_cfg


@pytest.mark.parametrize("backend", ["newton", "frax"])
def test_replay_resolves_backend_before_recording_disabled_repair(
    tmp_path: Path, monkeypatch, backend: str
) -> None:
    from hhtools.application.state import Job
    from hhtools.web.server.routes import h2r

    motion = _scene_motion_with_object(4)
    motion.terrain = None
    motion.objects = []
    state = SimpleNamespace(
        motions={"loaded": {"motion": motion}},
        robots={"toy": SimpleNamespace(mujoco_model=object())},
        export_root=tmp_path,
    )
    ops = register_h2r_routes(FastAPI(), state=state, jobs=_RecordingJobs())
    monkeypatch.setattr("hhtools.robot.registry.get", lambda name: SimpleNamespace())
    monkeypatch.setattr(h2r, "default_backend_for_motion", lambda has_scene: backend)
    monkeypatch.setattr(
        h2r,
        "_retarget_single",
        lambda *a, **kw: SimpleNamespace(meta={}, sample_rate=30.0, num_frames=4),
    )
    monkeypatch.setattr(
        h2r, "_build_h2r_result_preview_bundle", lambda *a, **kw: (None, {}, None, None)
    )
    monkeypatch.setattr(h2r, "_write_export", lambda *a, **kw: tmp_path / "output.csv")
    job = Job(id="replay", kind="retarget")
    ops.run_retarget_job(
        job,
        {"robot": "toy", "motion_token": "loaded", "window_repair": False, "human_height": 1.7},
    )
    if backend == "newton":
        assert job.status == "error"
        assert job.error == "window_repair requires backend='frax', got 'newton'"
        assert "backend" not in job.request
    else:
        assert job.status == "done", job.error
        assert job.request["window_repair"] is False
        assert job.result["window_repair"] is False
