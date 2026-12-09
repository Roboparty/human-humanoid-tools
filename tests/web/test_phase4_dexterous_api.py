# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""Integration tests for EMR Phase 4 CLI, Web API, Agent/MCP, URDF mimic, and NPZ export."""

from __future__ import annotations

import json
import threading
import zipfile
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError
from typer.testing import CliRunner

from hhtools.agent.h2r_job_executor import (
    H2RExecutorBindings,
    H2RJobExecutor,
    H2RPreview,
    ResolvedMotion,
)
from hhtools.application.motions import _apply_limit_frames
from hhtools.application.retarget import _normalize_hand_retarget_mode, _retarget_single
from hhtools.cli.retarget import app as retarget_cli_app
from hhtools.contracts import (
    AgentH2RExecutionParameters,
    AgentR2RExecutionParameters,
    AssetCategory,
    AssetInspection,
    AssetKind,
    BackendCapability,
    CapabilityResponse,
    InspectionStatus,
    JobSpecInput,
    JobSpecKind,
    JobSpecProvenance,
    JobSpecRobot,
    JobSpecV2,
    OutputPolicy,
    RetargetPreflightRequest,
    SchedulerCapability,
    SchedulerMode,
)
from hhtools.contracts.legacy_jobs import JobSpecError, normalize_job_spec
from hhtools.core.anatomy import center_motion_root_xy, snap_motion_to_ground
from hhtools.core.coord import to_up_axis
from hhtools.core.hierarchy import Hierarchy
from hhtools.core.motion import Motion
from hhtools.core.resample import resample_motion_with_objects
from hhtools.core.scene import SceneObject
from hhtools.io.export_bundle import slice_motion_frames, write_retarget_export_bundle
from hhtools.io.r2r_export_bundle import write_r2r_export_bundle
from hhtools.retarget.dexterous.human_hand import HandContactAnchors
from hhtools.services.artifacts import ArtifactStore
from hhtools.services.capabilities import CapabilitiesService
from hhtools.services.job_scheduler import JobScheduler
from hhtools.services.jobs import JobExecutionContext
from hhtools.services.legacy_job_upgrade import LegacyJobUpgradeError
from hhtools.services.legacy_job_upgrade import _parameters as upgrade_parameters
from hhtools.services.preflight import (
    _normalize_parameters as normalize_h2r_parameters,
)
from hhtools.services.preflight import (
    _output_format as resolve_preflight_output_format,
)
from hhtools.services.preflight import _PreflightFailureError
from hhtools.services.robot_asset_inspection import (
    RobotAssetDiscoveryError,
    RobotAssetInspector,
    discover_robot_bundle,
)
from hhtools.web.server.job_runtime import WebJobRuntime
from hhtools.web.server.routes.batch import register_batch_routes
from hhtools.web.server.routes.h2r import register_h2r_routes
from hhtools.web.server.routes.r2r import register_r2r_routes

SHA_A = "a" * 64
SHA_B = "b" * 64
SHA_C = "c" * 64


@dataclass
class _FakeRetargeted:
    name: str
    joint_q: np.ndarray
    dof_names: list[str]
    sample_rate: float = 30.0
    root_coord_count: int = 7
    meta: dict[str, Any] = field(default_factory=dict)
    ik_targets: Any = None

    @property
    def num_frames(self) -> int:
        return int(self.joint_q.shape[0])


def _make_sample_motion(n_frames: int = 10, *, with_scene: bool = False) -> Motion:
    hier = Hierarchy(
        bone_names=["pelvis", "left_foot", "right_foot"],
        parent_indices=np.array([-1, 0, 0], dtype=np.int32),
        parent_names=[None, "pelvis", "pelvis"],
    )
    pos = np.zeros((n_frames, 3, 3), dtype=np.float32)
    pos[:, 0] = np.stack(
        [np.linspace(2.0, 2.5, n_frames), np.full(n_frames, -1.0), np.full(n_frames, 0.9)],
        axis=-1,
    )
    pos[:, 1] = pos[:, 0] + np.array([0.0, 0.1, -0.8], dtype=np.float32)
    pos[:, 2] = pos[:, 0] + np.array([0.0, -0.1, -0.8], dtype=np.float32)
    quats = np.zeros((n_frames, 3, 4), dtype=np.float32)
    quats[..., 3] = 1.0

    kp_r = np.zeros((n_frames, 21, 3), dtype=np.float32)
    kp_r[..., 0] = pos[:, 0:1, 0] + 0.2
    kp_r[..., 1] = pos[:, 0:1, 1] - 0.3
    kp_r[..., 2] = pos[:, 0:1, 2] + 0.1
    tips_l = kp_r[:, :5, :].copy()
    anchors = HandContactAnchors(
        region_names=("palm", "index_distal"),
        active=np.ones((n_frames, 2), dtype=bool),
        points=kp_r[:, :2, :].astype(np.float64),
        normals=np.broadcast_to(np.array([0.0, 0.0, -1.0]), (n_frames, 2, 3)).copy(),
    )
    objects: list[SceneObject] = []
    if with_scene:
        obj_pos = np.zeros((n_frames, 3), dtype=np.float32)
        obj_pos[:, 0] = np.linspace(0.4, 0.6, n_frames)
        obj_pos[:, 2] = 0.5
        obj_quat = np.zeros((n_frames, 4), dtype=np.float32)
        obj_quat[:, 3] = 1.0
        objects.append(
            SceneObject(
                name="box_prop",
                positions=obj_pos,
                quaternions=obj_quat,
                extents=np.array([0.2, 0.2, 0.2], dtype=np.float32),
            )
        )
    return Motion(
        name="hand_clip",
        hierarchy=hier,
        positions=pos,
        quaternions=quats,
        framerate=30.0,
        up_axis="Z",
        source_format="smplx",
        meta={
            "hand_keypoints_right": kp_r,
            "hand_tips_left": tips_l,
            "hand_contact_anchors_right": anchors,
        },
        objects=objects,
    )


def _backend(backend_id: str) -> BackendCapability:
    return BackendCapability(
        backend_id=backend_id,
        display_name=backend_id.upper(),
        available=True,
        supported_categories=[AssetCategory.PLAIN_MOTION, AssetCategory.OBJECT_INTERACTION],
        output_formats=["csv", "pkl", "npz"],
        features={},
        limits={"max_ik_iterations": 200, "max_retarget_fps": 1000.0, "max_human_height": 10.0},
    )


def _inspection(frame_count: int = 120, frame_rate_hz: float = 30.0) -> AssetInspection:
    return AssetInspection(
        asset_id=f"asset:sha256:{SHA_A}",
        kind=AssetKind.MOTION_BUNDLE,
        status=InspectionStatus.VALID,
        category=AssetCategory.OBJECT_INTERACTION,
        frame_count=frame_count,
        frame_rate_hz=frame_rate_hz,
    )


def test_contracts_preflight_capabilities_and_legacy_jobs_hand_mode_and_npz() -> None:
    assert _normalize_hand_retarget_mode(None) is None
    assert _normalize_hand_retarget_mode("   ") is None
    assert _normalize_hand_retarget_mode("TWO_STAGE") == "two_stage"
    with pytest.raises(ValueError, match="hand_retarget_mode"):
        _normalize_hand_retarget_mode("bogus")

    ok_h2r = AgentH2RExecutionParameters.model_validate(
        {
            "backend": "frax",
            "run_mode": "smoke",
            "limit_frames": 30,
            "human_height": 1.7,
            "foot_clamp_anti_penetration": False,
            "reference": "smplx",
            "retarget_profile": "user_overlay",
            "output_format": "npz",
            "frax_profile": "emr",
            "hand_retarget_mode": "TWO_STAGE",
        }
    )
    assert ok_h2r.hand_retarget_mode == "two_stage"
    assert ok_h2r.output_format == "npz"

    with pytest.raises(ValidationError):
        AgentH2RExecutionParameters.model_validate(
            {
                "backend": "newton",
                "run_mode": "smoke",
                "limit_frames": 30,
                "human_height": 1.7,
                "foot_clamp_anti_penetration": False,
                "reference": "smplx",
                "retarget_profile": "user_overlay",
                "output_format": "npz",
                "hand_retarget_mode": "kp",
            }
        )

    ok_r2r = AgentR2RExecutionParameters.model_validate(
        {
            "backend": "frax",
            "run_mode": "smoke",
            "limit_frames": 10,
            "output_format": "npz",
        }
    )
    assert ok_r2r.output_format == "npz"
    with pytest.raises(ValidationError):
        AgentR2RExecutionParameters.model_validate(
            {
                "backend": "frax",
                "run_mode": "smoke",
                "limit_frames": 10,
                "output_format": "npz",
                "hand_retarget_mode": "kp",
            }
        )

    caps = CapabilitiesService(
        robot_provider=lambda: [], device_probe=lambda: []
    ).get_capabilities()
    assert "npz" in caps.supported_output_formats
    frax_cap = next(b for b in caps.backends if b.backend_id == "frax")
    assert frax_cap.features.get("dexterous_hands") is True
    assert "npz" in frax_cap.output_formats

    req = RetargetPreflightRequest(
        motion_asset_id=f"asset:sha256:{SHA_A}",
        robot_id="g1",
        robot_asset_id=f"asset:sha256:{SHA_B}",
        backend="frax",
        output_format="npz",
        parameters={"hand_retarget_mode": "HM"},
    )
    norm = normalize_h2r_parameters(
        req,
        _inspection(),
        backend=_backend("frax"),
        reference="smplx",
        profile_source="calibration",
        default_human_height=1.7,
    )
    assert norm["hand_retarget_mode"] == "hm"
    cap_resp = CapabilityResponse(
        service_version="0.1.0",
        scheduler=SchedulerCapability(mode=SchedulerMode.UNLIMITED),
        backends=[_backend("frax")],
        supported_output_formats=["csv", "pkl", "npz"],
    )
    assert resolve_preflight_output_format(req, _backend("frax"), cap_resp) == "npz"

    with pytest.raises(_PreflightFailureError):
        normalize_h2r_parameters(
            req,
            _inspection(),
            backend=_backend("newton"),
            reference="smplx",
            profile_source="calibration",
            default_human_height=1.7,
        )

    upgraded = upgrade_parameters(
        {"backend": "frax", "hand_retarget_mode": "KP"},
        backend="frax",
        enforce_backend_options=True,
    )
    assert upgraded["hand_retarget_mode"] == "kp"
    with pytest.raises(LegacyJobUpgradeError):
        upgrade_parameters(
            {"backend": "newton", "hand_retarget_mode": "kp"},
            backend="newton",
            enforce_backend_options=True,
        )

    spec_ok = normalize_job_spec(
        {
            "schema_version": 1,
            "kind": "retarget",
            "request": {"backend": "frax", "hand_retarget_mode": "AUTO"},
        }
    )
    assert spec_ok["request"]["hand_retarget_mode"] == "auto"
    with pytest.raises(JobSpecError):
        normalize_job_spec(
            {
                "schema_version": 1,
                "kind": "retarget",
                "request": {"backend": "newton", "hand_retarget_mode": "auto"},
            }
        )
    with pytest.raises(JobSpecError):
        normalize_job_spec(
            {
                "schema_version": 1,
                "kind": "r2r_batch",
                "request": {"backend": "frax", "hand_retarget_mode": "auto"},
            }
        )


def test_robot_asset_inspection_reports_and_validates_mimic_joints(tmp_path: Path) -> None:
    bundle = tmp_path / "hand_bot"
    bundle.mkdir()
    urdf = bundle / "hand.urdf"
    urdf.write_text(
        """<?xml version="1.0"?>
<robot name="mimic_hand">
  <link name="palm"/>
  <link name="prox"/>
  <link name="dist"/>
  <joint name="j_prox" type="revolute">
    <parent link="palm"/>
    <child link="prox"/>
    <limit lower="0.0" upper="1.5" effort="5" velocity="2"/>
  </joint>
  <joint name="j_dist" type="revolute">
    <parent link="prox"/>
    <child link="dist"/>
    <limit lower="0.0" upper="1.5" effort="5" velocity="2"/>
    <mimic joint="j_prox" multiplier="0.8" offset="0.05"/>
  </joint>
</robot>
""",
        encoding="utf-8",
    )
    discovery = discover_robot_bundle(bundle)
    assert discovery.metadata["joint_count"] == 2
    assert discovery.metadata["mimic_joint_count"] == 1
    assert discovery.metadata["independent_joint_count"] == 1

    # Also test invalid mimic target rejection.
    bad_bundle = tmp_path / "bad_mimic"
    bad_bundle.mkdir()
    (bad_bundle / "bad.urdf").write_text(
        """<?xml version="1.0"?>
<robot name="bad_hand">
  <link name="palm"/>
  <link name="prox"/>
  <joint name="j_prox" type="revolute">
    <parent link="palm"/>
    <child link="prox"/>
    <limit lower="0.0" upper="1.5" effort="5" velocity="2"/>
    <mimic joint="does_not_exist" multiplier="1.0"/>
  </joint>
</robot>
""",
        encoding="utf-8",
    )
    with pytest.raises(RobotAssetDiscoveryError) as err_info:
        discover_robot_bundle(bad_bundle)
    assert err_info.value.code == "ROBOT_URDF_INVALID"
    assert RobotAssetInspector is not None


def test_hand_metadata_transforms_and_slicing_stay_synchronized() -> None:
    motion = _make_sample_motion(n_frames=10, with_scene=True)

    # 1. center_motion_root_xy shifts hand keypoints & contact anchor points identically to root.
    centered = center_motion_root_xy(motion)
    shift_xy = centered.positions[0, 0, :2] - motion.positions[0, 0, :2]
    np.testing.assert_allclose(
        centered.meta["hand_keypoints_right"][:, :, :2]
        - motion.meta["hand_keypoints_right"][:, :, :2],
        np.broadcast_to(shift_xy, (10, 21, 2)),
        atol=1e-5,
    )
    np.testing.assert_allclose(
        centered.meta["hand_contact_anchors_right"].points[:, :, :2]
        - motion.meta["hand_contact_anchors_right"].points[:, :, :2],
        np.broadcast_to(shift_xy, (10, 2, 2)),
        atol=1e-5,
    )
    # Normals are pure directions and must stay unchanged under translation.
    np.testing.assert_allclose(
        centered.meta["hand_contact_anchors_right"].normals,
        motion.meta["hand_contact_anchors_right"].normals,
        atol=1e-6,
    )

    # 2. snap_motion_to_ground translates Z identically.
    grounded = snap_motion_to_ground(centered, margin=0.0)
    dz = float(grounded.positions[0, 0, 2] - centered.positions[0, 0, 2])
    np.testing.assert_allclose(
        grounded.meta["hand_tips_left"][..., 2] - centered.meta["hand_tips_left"][..., 2],
        dz,
        atol=1e-5,
    )

    # 3. Up-axis rotation rotates both points and normals.
    y_up = to_up_axis(grounded, "Y")
    z_back = to_up_axis(y_up, "Z")
    np.testing.assert_allclose(
        z_back.meta["hand_keypoints_right"],
        grounded.meta["hand_keypoints_right"],
        atol=1e-5,
    )
    np.testing.assert_allclose(
        z_back.meta["hand_contact_anchors_right"].normals,
        grounded.meta["hand_contact_anchors_right"].normals,
        atol=1e-5,
    )

    # 4. Resampling keeps frame counts aligned across skeleton and hand metadata.
    resampled = resample_motion_with_objects(grounded, 15.0)
    n_res = resampled.num_frames
    assert resampled.meta["hand_keypoints_right"].shape == (n_res, 21, 3)
    assert resampled.meta["hand_tips_left"].shape == (n_res, 5, 3)
    assert resampled.meta["hand_contact_anchors_right"].num_frames == n_res

    # 5. Export time-window slicing & batch limit_frames keep hand metadata aligned.
    sliced = slice_motion_frames(grounded, 2, 6)
    assert sliced.meta["hand_keypoints_right"].shape == (4, 21, 3)
    assert sliced.meta["hand_contact_anchors_right"].num_frames == 4
    limited = _apply_limit_frames(grounded, 4)
    assert limited.meta["hand_keypoints_right"].shape == (4, 21, 3)
    assert limited.meta["hand_contact_anchors_right"].num_frames == 4


def test_export_bundle_npz_flat_scene_flight_preserved_and_r2r(tmp_path: Path) -> None:
    T = 6
    jq = np.zeros((T, 9), dtype=np.float32)
    jq[:, 2] = 0.85
    jq[:, 6] = 1.0
    jq[:, 7] = np.linspace(0.0, 0.5, T)
    jq[:, 8] = np.linspace(0.0, 0.4, T)

    flat_motion = _make_sample_motion(n_frames=T, with_scene=False)
    ret_flat = _FakeRetargeted(
        name="g1_hand",
        joint_q=jq,
        dof_names=["j_prox", "j_dist"],
        sample_rate=30.0,
        meta={
            "flight_preserved": True,
            "hand_retarget": {
                "status": "applied",
                "requested_mode": "two_stage",
                "sides": ["right"],
            },
        },
    )

    # NPZ preserves flight_preserved even with csv_header=False (only headerless CSV is blocked).
    flat_out = write_retarget_export_bundle(
        ret_flat,
        model=None,
        source_motion=flat_motion,
        out_root=tmp_path / "flat",
        stem="clip_flat",
        fps=None,
        fmt="npz",
        backend="frax",
        resample_fn=lambda r, _fps: (np.asarray(r.joint_q, dtype=np.float32), float(r.sample_rate)),
        csv_header=False,
        yellow_foot_z=0.0,
    )
    assert flat_out.suffix == ".npz"
    with np.load(flat_out, allow_pickle=False) as arc:
        assert str(arc["format"]) == "npz"
        assert str(arc["root_quat_format"]) == "xyzw"
        assert int(arc["root_coord_count"]) == 7
        assert list(arc["dof_names"]) == ["j_prox", "j_dist"]
        np.testing.assert_allclose(arc["joint_q"], jq, atol=1e-6)
        meta_loaded = json.loads(str(arc["meta_json"]))
        assert meta_loaded["flight_preserved"] is True
        assert meta_loaded["hand_retarget"]["status"] == "applied"
        assert meta_loaded["retarget_backend"] == "frax"

    # Scene NPZ bundle packages robot .npz + object .npz sidecar inside a ZIP.
    scene_motion = _make_sample_motion(n_frames=T, with_scene=True)
    ret_scene = _FakeRetargeted(
        name="g1_hoi",
        joint_q=jq,
        dof_names=["j_prox", "j_dist"],
        sample_rate=30.0,
        meta={
            "smpl_scale": 1.0,
            "source_z_min": 0.0,
            "object_feedback": {
                "changed": True,
                "grasp_feedback_frames": 3,
                "refined_object_poses": {
                    "positions": np.ones((T, 1, 3), dtype=np.float32) * 0.7,
                    "quaternions_xyzw": np.broadcast_to(
                        np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (T, 1, 4)
                    ).copy(),
                },
            },
        },
    )
    scene_zip = write_retarget_export_bundle(
        ret_scene,
        model=None,
        source_motion=scene_motion,
        out_root=tmp_path / "scene",
        stem="clip_hoi",
        fps=None,
        fmt="npz",
        backend="frax",
        resample_fn=lambda r, _fps: (np.asarray(r.joint_q, dtype=np.float32), float(r.sample_rate)),
        yellow_foot_z=0.0,
        use_refined_object_poses=True,
    )
    assert scene_zip.suffix == ".zip"
    with zipfile.ZipFile(scene_zip, "r") as zf:
        names = set(zf.namelist())
        assert "clip_hoi.npz" in names
        assert "object_0_box_prop.npz" in names
        extracted = tmp_path / "extracted"
        zf.extractall(extracted)
    with np.load(extracted / "clip_hoi.npz", allow_pickle=False) as arc:
        assert list(arc["object_names"]) == ["box_prop"]
        assert str(arc["object_poses_source"]) == "refined"
        np.testing.assert_allclose(arc["object_positions"], 0.7, atol=1e-5)
        meta_loaded = json.loads(str(arc["meta_json"]))
        assert "refined_object_poses" not in meta_loaded["object_feedback"]
        assert meta_loaded["object_feedback"]["changed"] is True
    with np.load(extracted / "object_0_box_prop.npz", allow_pickle=False) as ob_arc:
        assert str(ob_arc["name"]) == "box_prop"
        assert str(ob_arc["quat_format"]) == "xyzw"
        assert str(ob_arc["object_poses_source"]) == "refined"

    # R2R NPZ export also writes pickle-free archive with r2r_scale_ratio.
    r2r_out = write_r2r_export_bundle(
        ret_flat,
        target_model=None,
        source_motion=flat_motion,
        scene_scale_ratio=1.12,
        entry={"stem": "r2r_clip", "has_scene": False},
        out_root=tmp_path / "r2r",
        stem="r2r_clip",
        fps=None,
        fmt="npz",
        resample_fn=lambda r, _fps: (np.asarray(r.joint_q, dtype=np.float32), float(r.sample_rate)),
    )
    assert r2r_out.suffix == ".npz"
    with np.load(r2r_out, allow_pickle=False) as r2r_arc:
        assert str(r2r_arc["hhtools_export"]) == "r2r_v1"
        assert float(r2r_arc["r2r_scale_ratio"]) == pytest.approx(1.12, abs=1e-5)


def test_h2r_job_executor_forwards_hand_mode_and_allows_portable_npz_for_hoi(
    tmp_path: Path,
) -> None:
    calls: dict[str, Any] = {}
    ret = _FakeRetargeted(
        name="g1_hoi",
        joint_q=np.zeros((4, 9), dtype=np.float32),
        dof_names=["j0", "j1"],
        sample_rate=30.0,
    )

    def _run_retarget(
        model,
        robot_id,
        motion,
        reference,
        backend,
        ik_iterations,
        human_height,
        limit_frames,
        progress_job,
        *,
        foot_clamp_anti_penetration,
        frax_profile=None,
        hand_retarget_mode=None,
    ):
        calls["frax_profile"] = frax_profile
        calls["hand_retarget_mode"] = hand_retarget_mode
        return ret

    def _write_export(
        retargeted,
        model,
        source_motion,
        output_root,
        *,
        stem,
        output_format,
        backend,
        source_path,
        yellow_foot_z,
        use_refined_object_poses=False,
    ):
        calls["output_format"] = output_format
        dst = output_root / f"{stem}.{output_format}"
        np.savez_compressed(dst, joint_q=np.asarray(retargeted.joint_q, dtype=np.float32))
        return dst

    motion = _make_sample_motion(n_frames=4, with_scene=True)
    bindings = H2RExecutorBindings(
        validate_spec=lambda _spec: None,
        resolve_motion=lambda aid: ResolvedMotion(
            asset_id=aid,
            category=AssetCategory.OBJECT_INTERACTION,
            dataset="omomo",
            source_path=tmp_path / "box.pkl",
            stem="box_clip",
        ),
        load_motion=lambda _r: motion,
        ground_motion=lambda m: m,
        prepare_motion=lambda m, _fps: (m, 30.0),
        get_robot_model=lambda _spec: SimpleNamespace(name="g1"),
        run_retarget=_run_retarget,
        build_preview=lambda *_a, **_kw: H2RPreview(
            document={"frames": 4},
            diagnostics={"available": True, "tracking": {"p95_error_m": 0.02}},
            yellow_foot_z=0.0,
        ),
        write_export=_write_export,
    )
    spec = JobSpecV2(
        kind=JobSpecKind.RETARGET,
        plan_id=f"plan:sha256:{SHA_C}",
        inputs=[JobSpecInput(asset_id=f"asset:sha256:{SHA_A}", sha256=SHA_A)],
        robot=JobSpecRobot(
            robot_id="g1",
            asset_id=f"asset:sha256:{SHA_B}",
            config_sha256=SHA_B,
        ),
        backend="frax",
        effective_parameters={
            "run_mode": "smoke",
            "limit_frames": 4,
            "human_height": 1.7,
            "foot_clamp_anti_penetration": False,
            "reference": "smplx",
            "retarget_profile": "calibration",
            "output_format": "npz",
            "frax_profile": "emr",
            "hand_retarget_mode": "two_stage",
        },
        output_policy=OutputPolicy.CREATE_NEW,
        created_at=datetime.now(UTC),
        provenance=JobSpecProvenance(
            hhtools_git_commit="0" * 40,
            hhtools_dirty=False,
            python="3.12.0",
            platform="Darwin-arm64",
        ),
    )
    store = ArtifactStore(tmp_path / "artifacts")
    ctx = JobExecutionContext(
        job_id="job:phase4",
        spec=spec,
        artifact_store=store,
        cancellation_event=threading.Event(),
        progress_callback=lambda _item, _delay: None,
    )
    executor = H2RJobExecutor(bindings, temporary_root=tmp_path / "tmp")
    result = executor(spec, ctx)
    assert calls["frax_profile"] == "emr"
    assert calls["hand_retarget_mode"] == "two_stage"
    assert calls["output_format"] == "npz"
    assert result.summary["hand_retarget_mode"] == "two_stage"
    assert result.summary["output_format"] == "npz"
    artifacts = store.list_for_job("job:phase4")
    motion_art = next(a for a in artifacts if a.kind == "retargeted_motion")
    assert motion_art.format == "npz"
    assert motion_art.media_type == "application/octet-stream"


def test_retarget_single_rejects_hand_mode_on_non_frax_and_forwards_to_frax(
    monkeypatch,
) -> None:
    motion = _make_sample_motion(n_frames=6, with_scene=False)
    model = SimpleNamespace(preset=SimpleNamespace(name="rp1"))
    with pytest.raises(ValueError, match="hand_retarget_mode"):
        _retarget_single(
            model,
            "rp1",
            motion,
            "smplx",
            "newton",
            24,
            1.7,
            None,
            None,
            preset=model.preset,
            hand_retarget_mode="kp",
        )

    captured: dict[str, Any] = {}
    monkeypatch.setattr("hhtools.application.retarget._require_frax_package", lambda: None)
    monkeypatch.setattr(
        "hhtools.retarget.calibration.resolve_preset_calibration_file",
        lambda _p, _r: None,
    )
    monkeypatch.setattr(
        "hhtools.robot.retarget_profile.bundled_scaler_path",
        lambda _p, _r: Path("/fake/scaler.yaml"),
    )
    monkeypatch.setattr(
        "hhtools.robot.retarget_profile.resolve_retarget_scaler_config",
        lambda *_a, **_kw: SimpleNamespace(),
    )
    monkeypatch.setattr(
        "hhtools.robot.retarget_profile.build_feet_stabilizer_config",
        lambda *_a, **_kw: None,
    )
    monkeypatch.setattr(
        "hhtools.robot.retarget_profile.build_pipeline_config_for_preset",
        lambda *_a, **_kw: SimpleNamespace(),
    )

    def _fake_frax_cfg(_preset, **kwargs):
        captured.update(kwargs)
        return SimpleNamespace(**kwargs)

    class _DummyFraxPipeline:
        def __init__(self, *_a, **kwargs):
            captured["frax_config"] = kwargs.get("frax_config")

        def run(self, m, progress_callback=None):
            captured["solved_hand_kp_frames"] = m.meta["hand_keypoints_right"].shape[0]
            return _FakeRetargeted(
                name="ok", joint_q=np.zeros((m.num_frames, 7), dtype=np.float32), dof_names=[]
            )

    monkeypatch.setattr(
        "hhtools.retarget.frax_backend.frax_config_for_preset",
        _fake_frax_cfg,
    )
    monkeypatch.setattr(
        "hhtools.retarget.frax_backend.FraxPipeline",
        _DummyFraxPipeline,
    )
    _retarget_single(
        model,
        "rp1",
        motion,
        "smplx",
        "frax",
        24,
        1.7,
        3,
        None,
        preset=model.preset,
        frax_profile="emr",
        hand_retarget_mode="kp",
    )
    assert captured["profile"] == "emr"
    assert captured["hand_retarget_mode"] == "kp"
    assert captured["solved_hand_kp_frames"] == 3


def test_web_routes_cli_reproduction_and_cli_flags(tmp_path: Path, monkeypatch) -> None:
    app = FastAPI()

    class _FakeJobs:
        def __init__(self) -> None:
            self.calls: list[tuple[str, dict[str, Any]]] = []

        def schedule(self, kind: str, request: dict[str, Any], _fn, args=()):
            self.calls.append((kind, dict(request)))
            return SimpleNamespace(id=f"job_{len(self.calls)}")

        def reserve_slot(self):
            return SimpleNamespace(cancel=lambda: None)

    jobs = _FakeJobs()
    export_motion = _make_sample_motion(n_frames=4, with_scene=False)
    export_ret = _FakeRetargeted(
        name="g1_hand",
        joint_q=np.zeros((4, 9), dtype=np.float32),
        dof_names=["j0", "j1"],
        sample_rate=30.0,
    )
    state = SimpleNamespace(
        motions={
            "tok1": {"motion": export_motion, "source_path": str(tmp_path / "clip.npz")},
            "export::exp1": {
                "retargeted": export_ret,
                "robot": "rp1",
                "source_motion": export_motion,
                "backend": "frax",
                "stem": "clip_hand",
                "has_scene": False,
                "source_path": str(tmp_path / "clip.npz"),
                "yellow_foot_z": 0.0,
            },
        },
        robots={"rp1": SimpleNamespace(preset=SimpleNamespace(name="rp1", urdf_path=None))},
        basket=[],
        export_root=tmp_path / "exports",
        upload_root=tmp_path / "uploads",
        save_dir=tmp_path / "saves",
    )
    monkeypatch.setattr(
        "hhtools.retarget.calibration.resolve_preset_calibration_file",
        lambda _p, _r: tmp_path / "cal.yaml",
    )
    monkeypatch.setattr(
        "hhtools.robot.retarget_profile.bundled_scaler_path",
        lambda _p, _r: None,
    )
    register_h2r_routes(app, state=state, jobs=jobs)
    register_batch_routes(app, state=state, jobs=jobs)
    register_r2r_routes(
        app,
        state=state,
        jobs=jobs,
        uploads=SimpleNamespace(store=None),
    )

    client = TestClient(app)

    # 1. H2R /api/retarget accepts hand_retarget_mode on FRAX, rejects on Newton / invalid.
    ok_resp = client.post(
        "/api/retarget",
        json={
            "robot": "rp1",
            "motion_token": "tok1",
            "reference": "smplx",
            "backend": "frax",
            "hand_retarget_mode": "TWO_STAGE",
        },
    )
    assert ok_resp.status_code == 200
    assert jobs.calls[-1][1]["hand_retarget_mode"] == "two_stage"

    bad_backend = client.post(
        "/api/retarget",
        json={
            "robot": "rp1",
            "motion_token": "tok1",
            "reference": "smplx",
            "backend": "newton",
            "hand_retarget_mode": "kp",
        },
    )
    assert bad_backend.status_code == 422

    bad_mode = client.post(
        "/api/retarget",
        json={
            "robot": "rp1",
            "motion_token": "tok1",
            "reference": "smplx",
            "backend": "frax",
            "hand_retarget_mode": "invalid_mode",
        },
    )
    assert bad_mode.status_code == 422

    # 2. Batch H2R accepts hand_retarget_mode + format=npz; rejects invalid format & R2R hand mode.
    batch_ok = client.post(
        "/api/batch/retarget",
        json={
            "robot": "rp1",
            "backend": "frax",
            "format": "npz",
            "hand_retarget_mode": "HM",
        },
    )
    assert batch_ok.status_code == 200
    assert jobs.calls[-1][1]["format"] == "npz"
    assert jobs.calls[-1][1]["hand_retarget_mode"] == "hm"

    assert (
        client.post(
            "/api/batch/retarget",
            json={"robot": "rp1", "backend": "frax", "format": "yaml"},
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/api/batch/retarget",
            json={"robot": "rp1", "backend": "newton", "hand_retarget_mode": "kp"},
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/api/r2r/batch/retarget",
            json={"source": "a", "target": "b", "backend": "frax", "hand_retarget_mode": "kp"},
        ).status_code
        == 422
    )

    # 3. GET /api/export/exp1?fmt=npz serves a valid pickle-free NPZ stream.
    dl = client.get("/api/export/exp1?fmt=npz")
    assert dl.status_code == 200
    assert dl.headers["content-type"].startswith("application/octet-stream")
    dl_file = tmp_path / "downloaded.npz"
    dl_file.write_bytes(dl.content)
    with np.load(dl_file, allow_pickle=False) as arc:
        assert arc["joint_q"].shape == (4, 9)
        assert list(arc["dof_names"]) == ["j0", "j1"]

    # 4. WebJobRuntime.cli_reproduction emits --hand-retarget-mode and --format npz.
    src_npz = tmp_path / "clip.npz"
    src_npz.write_bytes(b"stub")
    runtime = WebJobRuntime(
        state=state,
        scheduler=JobScheduler(max_running_jobs=0, max_queued_jobs=0),
        max_retained_jobs=10,
        job_ttl_seconds=60.0,
    )
    flat_cli = runtime.cli_reproduction(
        "retarget",
        {
            "robot": "rp1",
            "backend": "frax",
            "source_path": str(src_npz),
            "hand_retarget_mode": "kp",
            "format": "npz",
        },
    )
    assert flat_cli["available"] is True
    assert "--hand-retarget-mode kp" in flat_cli["command"]
    assert "--format npz" in flat_cli["command"]

    scene_cli = runtime.cli_reproduction(
        "retarget",
        {
            "robot": "rp1",
            "backend": "frax",
            "has_scene": True,
            "source_path": str(src_npz),
            "hand_retarget_mode": "two_stage",
            "format": "npz",
        },
    )
    assert scene_cli["available"] is True
    assert "--solver frax" in scene_cli["command"]
    assert "--hand-retarget-mode two_stage" in scene_cli["command"]
    assert "--format npz" in scene_cli["command"]

    # 5. CLI rejects --hand-retarget-mode on non-FRAX backends cleanly.
    runner = CliRunner()
    res_flat_bad = runner.invoke(
        retarget_cli_app,
        [
            "run",
            str(src_npz),
            "--robot",
            "rp1",
            "-o",
            str(tmp_path / "out.npz"),
            "--backend",
            "newton",
            "--hand-retarget-mode",
            "kp",
        ],
    )
    assert res_flat_bad.exit_code != 0
    assert "frax" in res_flat_bad.output.lower()

    res_scene_bad = runner.invoke(
        retarget_cli_app,
        [
            "interaction-mesh",
            "run",
            str(src_npz),
            "--robot",
            "rp1",
            "-o",
            str(tmp_path / "out.npz"),
            "--solver",
            "osqp",
            "--hand-retarget-mode",
            "two_stage",
        ],
    )
    assert res_scene_bad.exit_code != 0
    assert "frax" in res_scene_bad.output.lower()
