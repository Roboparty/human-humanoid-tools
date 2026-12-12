"""Tests for EMR frax_profile and refined object poses across Agent/MCP services & executors."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import ValidationError

from hhtools.agent.h2r_job_executor import (
    H2RExecutorBindings,
    H2RJobExecutor,
    H2RPreview,
    ResolvedMotion,
)
from hhtools.agent.r2r_job_executor import (
    PreparedR2RSource,
    R2RExecutorBindings,
    R2RJobExecutor,
    R2RPreview,
    ResolvedR2RTrajectory,
)
from hhtools.contracts import (
    AgentH2RExecutionParameters,
    AgentR2RExecutionParameters,
    AssetCategory,
    AssetInspection,
    AssetKind,
    BackendCapability,
    InspectionStatus,
    JobSpecCalibration,
    JobSpecInput,
    JobSpecKind,
    JobSpecProvenance,
    JobSpecRobot,
    JobSpecV2,
    OutputPolicy,
    RetargetPreflightRequest,
)
from hhtools.services.artifacts import ArtifactStore
from hhtools.services.capabilities import CapabilitiesService
from hhtools.services.jobs import JobExecutionContext
from hhtools.services.legacy_job_upgrade import LegacyJobUpgradeError
from hhtools.services.legacy_job_upgrade import _parameters as upgrade_parameters
from hhtools.services.preflight import _normalize_parameters as normalize_h2r_parameters
from hhtools.services.preflight import _PreflightFailureError
from hhtools.services.r2r_preflight import _normalize_parameters as normalize_r2r_parameters

SHA_A = "a" * 64
SHA_B = "b" * 64
SHA_C = "c" * 64
SHA_D = "d" * 64


def _backend(backend_id: str) -> BackendCapability:
    return BackendCapability(
        backend_id=backend_id,
        display_name=backend_id.upper(),
        available=True,
        supported_categories=[AssetCategory.PLAIN_MOTION, AssetCategory.OBJECT_INTERACTION],
        output_formats=["csv", "pkl"],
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


def test_execution_parameter_contracts_validate_emr_options() -> None:
    ok_h2r = AgentH2RExecutionParameters.model_validate(
        {
            "backend": "frax",
            "run_mode": "smoke",
            "limit_frames": 30,
            "human_height": 1.7,
            "foot_clamp_anti_penetration": False,
            "reference": "smpl",
            "retarget_profile": "user_overlay",
            "output_format": "csv",
            "frax_profile": "emr",
            "use_refined_object_poses": True,
        }
    )
    assert ok_h2r.frax_profile == "emr"
    assert ok_h2r.use_refined_object_poses is True

    with pytest.raises(ValidationError):
        AgentH2RExecutionParameters.model_validate(
            {
                "backend": "newton",
                "run_mode": "smoke",
                "limit_frames": 30,
                "human_height": 1.7,
                "foot_clamp_anti_penetration": False,
                "reference": "smpl",
                "retarget_profile": "user_overlay",
                "output_format": "csv",
                "frax_profile": "emr",
            }
        )

    with pytest.raises(ValidationError):
        AgentH2RExecutionParameters.model_validate(
            {
                "backend": "interaction_mesh",
                "run_mode": "smoke",
                "limit_frames": 30,
                "human_height": 1.7,
                "foot_clamp_anti_penetration": False,
                "reference": "smpl",
                "retarget_profile": "user_overlay",
                "output_format": "csv",
                "use_refined_object_poses": True,
            }
        )

    ok_r2r = AgentR2RExecutionParameters.model_validate(
        {
            "backend": "frax",
            "run_mode": "smoke",
            "limit_frames": 30,
            "trajectory_profile": "mimic",
            "output_format": "csv",
            "frax_profile": "emr",
        }
    )
    assert ok_r2r.frax_profile == "emr"

    with pytest.raises(ValidationError):
        AgentR2RExecutionParameters.model_validate(
            {
                "backend": "newton",
                "run_mode": "smoke",
                "limit_frames": 30,
                "trajectory_profile": "mimic",
                "output_format": "csv",
                "frax_profile": "legacy",
            }
        )


def test_h2r_preflight_normalizes_and_validates_emr_parameters() -> None:
    insp = _inspection()
    frax = _backend("frax")
    newton = _backend("newton")

    req_default = RetargetPreflightRequest(
        motion_asset_id=f"asset:sha256:{SHA_A}",
        robot_id="rp1",
        backend="frax",
        parameters={"run_mode": "smoke", "limit_frames": 30},
    )
    norm_default = normalize_h2r_parameters(
        req_default,
        insp,
        backend=frax,
        reference="smpl",
        profile_source="user_overlay",
        default_human_height=1.7,
    )
    assert "frax_profile" not in norm_default
    assert "window_repair" not in norm_default
    assert "use_refined_object_poses" not in norm_default

    req_emr = RetargetPreflightRequest(
        motion_asset_id=f"asset:sha256:{SHA_A}",
        robot_id="rp1",
        backend="frax",
        parameters={
            "run_mode": "smoke",
            "limit_frames": 30,
            "frax_profile": "EMR",
            "window_repair": False,
            "use_refined_object_poses": True,
        },
    )
    norm_emr = normalize_h2r_parameters(
        req_emr,
        insp,
        backend=frax,
        reference="smpl",
        profile_source="user_overlay",
        default_human_height=1.7,
    )
    assert norm_emr["frax_profile"] == "emr"
    assert norm_emr["window_repair"] is False
    assert norm_emr["use_refined_object_poses"] is True

    with pytest.raises(_PreflightFailureError) as exc_backend:
        normalize_h2r_parameters(
            RetargetPreflightRequest(
                motion_asset_id=f"asset:sha256:{SHA_A}",
                robot_id="rp1",
                backend="newton",
                parameters={"frax_profile": "emr"},
            ),
            insp,
            backend=newton,
            reference="smpl",
            profile_source="user_overlay",
            default_human_height=1.7,
        )
    assert exc_backend.value.error.code == "INVALID_PARAMETER"

    with pytest.raises(_PreflightFailureError) as exc_refined:
        normalize_h2r_parameters(
            RetargetPreflightRequest(
                motion_asset_id=f"asset:sha256:{SHA_A}",
                robot_id="rp1",
                backend="newton",
                parameters={"use_refined_object_poses": True},
            ),
            insp,
            backend=newton,
            reference="smpl",
            profile_source="user_overlay",
            default_human_height=1.7,
        )
    assert exc_refined.value.error.code == "INVALID_PARAMETER"

    with pytest.raises(_PreflightFailureError) as exc_bad_val:
        normalize_h2r_parameters(
            RetargetPreflightRequest(
                motion_asset_id=f"asset:sha256:{SHA_A}",
                robot_id="rp1",
                backend="frax",
                parameters={"frax_profile": "unknown"},
            ),
            insp,
            backend=frax,
            reference="smpl",
            profile_source="user_overlay",
            default_human_height=1.7,
        )
    assert exc_bad_val.value.error.code == "INVALID_PARAMETER"


def test_r2r_preflight_normalizes_and_validates_frax_profile() -> None:
    insp = _inspection()
    limits = {"max_ik_iterations": 200, "max_retarget_fps": 1000.0}

    norm_default = normalize_r2r_parameters(
        SimpleNamespace(parameters={"run_mode": "smoke", "limit_frames": 20}),  # type: ignore[arg-type]
        insp,
        backend_id="frax",
        backend_limits=limits,
    )
    assert "frax_profile" not in norm_default
    assert "window_repair" not in norm_default

    norm_emr = normalize_r2r_parameters(
        SimpleNamespace(
            parameters={
                "run_mode": "smoke",
                "limit_frames": 20,
                "frax_profile": "EMR",
                "window_repair": False,
            }
        ),  # type: ignore[arg-type]
        insp,
        backend_id="frax",
        backend_limits=limits,
    )
    assert norm_emr["frax_profile"] == "emr"
    assert norm_emr["window_repair"] is False

    with pytest.raises(_PreflightFailureError):
        normalize_r2r_parameters(
            SimpleNamespace(parameters={"run_mode": "smoke", "frax_profile": "emr"}),  # type: ignore[arg-type]
            insp,
            backend_id="newton",
            backend_limits=limits,
        )


def test_capabilities_advertises_emr_profile_and_object_feedback() -> None:
    response = CapabilitiesService(robot_provider=lambda: []).get_capabilities()
    frax = next(b for b in response.backends if b.backend_id == "frax")
    assert frax.features["emr_profile"] is True
    assert frax.features["object_feedback"] is True


def test_legacy_job_upgrade_preserves_emr_parameters_on_frax() -> None:
    params = upgrade_parameters(
        {
            "limit_frames": 30,
            "frax_profile": "EMR",
            "window_repair": False,
            "use_refined_object_poses": True,
        },
        "frax",
    )
    assert params["frax_profile"] == "emr"
    assert params["window_repair"] is False
    assert params["use_refined_object_poses"] is True

    with pytest.raises(LegacyJobUpgradeError):
        upgrade_parameters({"frax_profile": "emr"}, "newton")

    with pytest.raises(LegacyJobUpgradeError):
        upgrade_parameters({"use_refined_object_poses": True}, "interaction_mesh")


@dataclass
class _StubMotion:
    framerate: float = 30.0
    terrain: Any = None
    objects: tuple[Any, ...] = ()


@dataclass
class _StubRetargeted:
    num_frames: int = 4
    sample_rate: float = 30.0
    meta: dict[str, Any] | None = None


def test_h2r_executor_forwards_frax_profile_and_refined_object_poses(tmp_path: Path) -> None:
    source_path = tmp_path / "clip.npz"
    source_path.write_bytes(b"npz")
    captured: dict[str, Any] = {}

    def _run_retarget(*args, **kwargs):
        captured["retarget_kwargs"] = kwargs
        return _StubRetargeted()

    def _build_preview(*args, **kwargs):
        captured["preview_kwargs"] = kwargs
        return H2RPreview(document={"ok": True}, diagnostics={"available": False})

    def _write_export(*args, **kwargs):
        captured["export_kwargs"] = kwargs
        out = args[3] / "clip.csv"
        out.write_text("0\n", encoding="utf-8")
        return out

    executor = H2RJobExecutor(
        H2RExecutorBindings(
            validate_spec=lambda spec: None,
            resolve_motion=lambda asset_id: ResolvedMotion(
                asset_id=asset_id,
                category=AssetCategory.OBJECT_INTERACTION,
                dataset="omomo",
                source_path=source_path,
                stem="clip",
            ),
            load_motion=lambda resolved: _StubMotion(),
            ground_motion=lambda motion: motion,
            prepare_motion=lambda motion, fps: (motion, 30.0),
            get_robot_model=lambda spec: object(),
            run_retarget=_run_retarget,
            build_preview=_build_preview,
            write_export=_write_export,
        ),
        temporary_root=tmp_path / "tmp",
    )
    spec = JobSpecV2(
        kind=JobSpecKind.RETARGET,
        plan_id=f"plan:sha256:{SHA_D}",
        inputs=[JobSpecInput(asset_id=f"asset:sha256:{SHA_A}", sha256=SHA_A)],
        robot=JobSpecRobot(robot_id="rp1", asset_id=f"asset:sha256:{SHA_B}", config_sha256=SHA_B),
        backend="frax",
        effective_parameters={
            "run_mode": "smoke",
            "limit_frames": 4,
            "human_height": 1.7,
            "foot_clamp_anti_penetration": False,
            "reference": "smpl",
            "retarget_profile": "user_overlay",
            "output_format": "csv",
            "frax_profile": "emr",
            "window_repair": False,
            "use_refined_object_poses": True,
        },
        output_policy=OutputPolicy.CREATE_NEW,
        provenance=JobSpecProvenance(hhtools_git_commit="test", hhtools_dirty=False, python="3.13"),
        created_at=datetime(2026, 12, 8, tzinfo=UTC),
    )
    store = ArtifactStore(tmp_path / "artifacts")
    context = JobExecutionContext(
        job_id="job:h2r-emr",
        spec=spec,
        artifact_store=store,
        cancellation_event=threading.Event(),
        progress_callback=lambda item, delay: None,
    )
    result = executor(spec, context)
    assert captured["retarget_kwargs"]["frax_profile"] == "emr"
    assert captured["retarget_kwargs"]["window_repair"] is False
    assert captured["preview_kwargs"]["use_refined_object_poses"] is True
    assert captured["export_kwargs"]["use_refined_object_poses"] is True
    assert result.summary["frax_profile"] == "emr"
    assert result.summary["use_refined_object_poses"] is True


def test_r2r_executor_forwards_frax_profile(tmp_path: Path) -> None:
    source_path = tmp_path / "traj.csv"
    source_path.write_text("0\n", encoding="utf-8")
    captured: dict[str, Any] = {}

    def _run_r2r(*args, **kwargs):
        captured["r2r_kwargs"] = kwargs
        return _StubRetargeted()

    def _write_export(*args, **kwargs):
        out = args[6] / "traj.csv"
        out.write_text("0\n", encoding="utf-8")
        return out

    executor = R2RJobExecutor(
        R2RExecutorBindings(
            validate_spec=lambda spec: None,
            resolve_trajectory=lambda asset_id: ResolvedR2RTrajectory(
                asset_id=asset_id,
                source_robot_id="src_bot",
                source_path=source_path,
                stem="traj",
                profile="mimic",
                has_scene=False,
            ),
            get_source_model=lambda spec: object(),
            get_target_model=lambda spec: object(),
            prepare_source=lambda resolved, model, **kwargs: PreparedR2RSource(
                motion=_StubMotion(),
                playback=object(),
                source_fps=30.0,
                num_frames=4,
                source_path=source_path,
                stem="traj",
            ),
            load_pair_calibration=lambda s, t: {"hip": 0.0},
            prepare_motion=lambda motion, fps: (motion, 30.0),
            run_r2r=_run_r2r,
            build_preview=lambda *args: R2RPreview(
                document={"ok": True}, diagnostics={"available": False}
            ),
            write_export=_write_export,
        ),
        temporary_root=tmp_path / "tmp",
    )
    spec = JobSpecV2(
        kind=JobSpecKind.R2R_RETARGET,
        plan_id=f"plan:sha256:{SHA_D}",
        inputs=[JobSpecInput(asset_id=f"asset:sha256:{SHA_A}", sha256=SHA_A)],
        source_robot=JobSpecRobot(
            robot_id="src_bot", asset_id=f"asset:sha256:{SHA_B}", config_sha256=SHA_B
        ),
        robot=JobSpecRobot(
            robot_id="tgt_bot", asset_id=f"asset:sha256:{SHA_C}", config_sha256=SHA_C
        ),
        calibration=JobSpecCalibration(calibration_id=f"cal:sha256:{SHA_D}", sha256=SHA_D),
        backend="frax",
        effective_parameters={
            "run_mode": "smoke",
            "limit_frames": 4,
            "source_fps": 30.0,
            "retarget_fps": None,
            "trajectory_profile": "mimic",
            "output_format": "csv",
            "frax_profile": "emr",
            "window_repair": False,
        },
        output_policy=OutputPolicy.CREATE_NEW,
        provenance=JobSpecProvenance(hhtools_git_commit="test", hhtools_dirty=False, python="3.13"),
        created_at=datetime(2026, 12, 8, tzinfo=UTC),
    )
    store = ArtifactStore(tmp_path / "artifacts")
    context = JobExecutionContext(
        job_id="job:r2r-emr",
        spec=spec,
        artifact_store=store,
        cancellation_event=threading.Event(),
        progress_callback=lambda item, delay: None,
    )
    result = executor(spec, context)
    assert captured["r2r_kwargs"]["frax_profile"] == "emr"
    assert captured["r2r_kwargs"]["window_repair"] is False
    assert result.summary["frax_profile"] == "emr"
