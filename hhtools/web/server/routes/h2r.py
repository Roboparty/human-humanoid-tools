"""Human-to-robot calibration, preview, and retarget routes."""

from __future__ import annotations

import logging
import shutil
import uuid
from collections.abc import Callable
from dataclasses import dataclass

from fastapi import HTTPException

from hhtools.application.export import _parse_optional_fps, _write_export
from hhtools.application.motions import _motion_for_retarget
from hhtools.application.previews import (
    _build_h2r_result_preview_bundle,
    _compute_scaled_preview,
    _compute_scaled_scene,
)
from hhtools.application.retarget import (
    _normalize_frax_profile,
    _normalize_hand_retarget_mode,
    _request_human_height,
    _retarget_single,
)
from hhtools.application.state import Job, _snapshot_job_request
from hhtools.io.export_bundle import ensure_export_path, sanitize_export_stem
from hhtools.services.routing import default_backend_for_motion, motion_has_scene
from hhtools.web.server.requests import HumanRetargetRequest

_log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class H2RRouteOperations:
    run_retarget_job: Callable


def _assess_calibration_for_web(
    model,
    reference: str,
    joint_q: dict[str, float],
    *,
    motion=None,
) -> dict | None:
    """Run MCP-equivalent geometric calibration validation for Web routes."""
    if not (
        hasattr(model, "actuated_joints")
        and hasattr(model, "urdf")
        and getattr(model, "preset", None) is not None
    ):
        return None
    if not getattr(model, "actuated_joints", None):
        return None
    if reference == "glb" and motion is None:
        return None
    from hhtools.io.scene_serialize import _model_pose_lock
    from hhtools.retarget.calibration.assistant import (
        assess_calibration_pose,
        serialize_calibration_assessment,
    )

    try:
        with _model_pose_lock(model):
            assessment = assess_calibration_pose(
                model,
                reference,
                joint_q,
                reference_motion=motion,
            )
    except (KeyError, TypeError, ValueError):
        return None
    return serialize_calibration_assessment(assessment)


def _format_alignment_rejection(validation: dict) -> str:
    score = float(validation.get("score", 0.0))
    errors = list(validation.get("alignment_errors") or ())
    edge_errors = validation.get("edge_errors_deg") or {}
    parts: list[str] = []
    for key in errors[:4]:
        angle = edge_errors.get(key)
        parts.append(f"{key} ({float(angle):.0f}°)" if isinstance(angle, int | float) else str(key))
    if parts:
        return (
            f"Calibration pose is not aligned with the reference pose "
            f"(score {score:.2f}; {', '.join(parts)}). "
            "Use Auto-propose pose before saving, or pass allow_invalid=true to override."
        )
    return (
        f"Calibration pose failed geometric validation (score {score:.2f}). "
        "Use Auto-propose pose before saving, or pass allow_invalid=true to override."
    )


def register_h2r_routes(app, *, state, jobs) -> H2RRouteOperations:
    _schedule_job = jobs.schedule

    @app.get("/api/calibration/references")
    def calibration_references() -> dict:
        from hhtools.retarget.calibration import list_reference_names

        return {"references": list(list_reference_names())}

    @app.get("/api/calibration/status")
    def calibration_status(robot: str, reference: str) -> dict:
        from hhtools.retarget.calibration import resolve_preset_calibration_file
        from hhtools.robot.registry import get as get_preset
        from hhtools.robot.retarget_profile import bundled_scaler_path

        try:
            preset = get_preset(robot)
        except Exception as err:  # noqa: BLE001
            raise HTTPException(status_code=404, detail=str(err)) from err
        if preset.urdf_path is None:
            return {"calibrated": False, "path": None}
        path = resolve_preset_calibration_file(preset, reference)
        bundled = bundled_scaler_path(preset, reference)
        joint_q: dict[str, float] | None = None
        validation: dict | None = None
        if path is not None:
            from hhtools.retarget.calibration import load_calibration

            cal = load_calibration(path)
            joint_q = {str(k): float(v) for k, v in cal.calibrated_joint_q.items()}
            if (
                reference != "glb"
                and preset.urdf_path.is_file()
                and getattr(preset, "ik_map", None)
            ):
                try:
                    from hhtools.robot.loader import load_robot

                    fresh_model = load_robot(preset, compile_mjcf=False)
                    validation = _assess_calibration_for_web(fresh_model, reference, joint_q)
                except Exception:  # noqa: BLE001 - status route degrades cleanly on minimal URDFs
                    validation = None
        # Optional per-robot bundled scaler (``robot.yaml`` → ``scaler_config``)
        # also counts as ready; otherwise calibration is required.
        payload: dict = {
            "calibrated": path is not None or bundled is not None,
            "bundled": bundled is not None,
            "path": str(path) if path else None,
            "joint_q": joint_q,
        }
        if validation is not None:
            payload["validation"] = validation
        return payload

    @app.post("/api/robot/fk_preview")
    async def robot_fk_preview(body: dict) -> dict:
        """Apply a calibration joint_q on the server and return link transforms."""
        import numpy as np

        from hhtools.web.analysis.calibration_session import joint_world_payload

        robot = body.get("robot")
        model = state.robots.get(robot)
        if model is None:
            raise HTTPException(status_code=404, detail="robot not loaded")
        from hhtools.io.scene_serialize import _model_pose_lock
        from hhtools.web.analysis.calibration_session import _robot_ground_offset_z

        joint_q = {str(k): float(v) for k, v in (body.get("joint_q") or {}).items()}
        with _model_pose_lock(model):
            try:
                model.apply_configuration(joint_q)
            except Exception as err:  # noqa: BLE001
                raise HTTPException(status_code=400, detail=str(err)) from err
            ground_z = _robot_ground_offset_z(model)
            links = [link.name for link in model.links]
            link_T: dict[str, list[float]] = {}
            for link in links:
                try:
                    T = model.urdf.get_transform(link)
                    link_T[link] = np.asarray(T, dtype=np.float32).flatten().tolist()
                except Exception:
                    link_T[link] = np.eye(4, dtype=np.float32).flatten().tolist()
            joint_world = joint_world_payload(model)
        payload: dict = {
            "links": links,
            "link_transforms": link_T,
            "joint_world": joint_world,
            "ground_offset_z": round(ground_z, 5),
        }
        reference = body.get("reference")
        if reference:
            motion = None
            token = body.get("motion_token")
            if token:
                rec = state.motions.get(token)
                if rec is not None:
                    motion = rec["motion"]
            validation = _assess_calibration_for_web(
                model,
                str(reference),
                joint_q,
                motion=motion,
            )
            if validation is not None:
                payload["validation"] = validation
        return payload

    @app.post("/api/calibration/save")
    async def calibration_save(body: dict) -> dict:
        from hhtools.retarget.calibration import (
            RobotRetargetCalibration,
            derive_calibration_params,
            save_calibration_for_preset,
        )
        from hhtools.robot.registry import get as get_preset

        robot = body["robot"]
        reference = body["reference"]
        joint_q = {str(k): float(v) for k, v in body.get("joint_q", {}).items()}
        allow_invalid = bool(body.get("allow_invalid", False))
        token = body.get("motion_token")
        model = state.robots.get(robot)
        motion = None
        if token:
            rec = state.motions.get(token)
            if rec is not None:
                motion = rec["motion"]
        try:
            preset = get_preset(robot)
            if model is None:
                from hhtools.robot.loader import load_robot

                model = load_robot(preset, compile_mjcf=False)
                state.robots[robot] = model
            validation = _assess_calibration_for_web(
                model,
                str(reference),
                joint_q,
                motion=motion,
            )
            if validation is not None and not validation["valid"] and not allow_invalid:
                message = _format_alignment_rejection(validation)
                raise HTTPException(
                    status_code=422,
                    detail={
                        "code": "CALIBRATION_VALIDATION_FAILED",
                        "msg": message,
                        "message": message,
                        "validation": validation,
                    },
                )
            cal = RobotRetargetCalibration(
                robot=robot,
                reference=reference,
                calibrated_joint_q=joint_q,
                notes="saved from web UI",
            )
            from hhtools.io.scene_serialize import _model_pose_lock

            with _model_pose_lock(model):
                derived = derive_calibration_params(
                    cal,
                    model,
                    reference_motion=motion,
                )
            path = save_calibration_for_preset(cal, preset, derived=derived)
            # Do not sync derived.scales into robot.yaml joint_scale_multipliers:
            # that global table is shared across references and would pollute
            # the next dataset's retarget (see active_joint_scale_overrides).
        except HTTPException:
            raise
        except Exception as err:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=f"calibration save failed: {err}") from err
        response: dict = {"ok": True, "path": str(path)}
        if validation is not None:
            response["validation"] = validation
        return response

    @app.post("/api/calibration/session")
    async def calibration_session(body: dict) -> dict:
        """Enter calibration mode: reference T-pose, joint limits, saved joint_q."""
        from hhtools.web.analysis.calibration_session import build_calibration_session

        robot = body.get("robot")
        reference = body.get("reference")
        token = body.get("motion_token")
        model = state.robots.get(robot)
        if model is None:
            raise HTTPException(status_code=404, detail="robot not loaded")
        motion = None
        if token:
            rec = state.motions.get(token)
            if rec is not None:
                motion = rec["motion"]
        try:
            return build_calibration_session(
                model,
                reference=str(reference),
                motion=motion,
            )
        except ValueError as err:
            raise HTTPException(status_code=400, detail=str(err)) from err
        except Exception as err:  # noqa: BLE001
            _log.exception("calibration session failed")
            raise HTTPException(status_code=500, detail=str(err)) from err

    @app.post("/api/calibration/propose")
    def calibration_proposal(body: dict) -> dict:
        """Generate a constrained editable pose without saving it."""

        from hhtools.retarget.calibration.assistant import (
            propose_calibration_pose,
            serialize_calibration_assessment,
        )

        robot = body.get("robot")
        reference = str(body.get("reference") or "")
        loaded_model = state.robots.get(robot)
        if loaded_model is None:
            raise HTTPException(status_code=404, detail="robot not loaded")
        from hhtools.robot.loader import load_robot

        model = load_robot(loaded_model.preset, compile_mjcf=False)
        motion = None
        token = body.get("motion_token")
        if token:
            record = state.motions.get(token)
            if record is not None:
                motion = record["motion"]
        try:
            seed = {str(name): float(value) for name, value in (body.get("joint_q") or {}).items()}
            locked = frozenset(str(name) for name in (body.get("locked_joints") or []))
            joint_q, assessment = propose_calibration_pose(
                model,
                reference,
                seed,
                locked_joints=locked,
                reference_motion=motion,
            )
        except (TypeError, ValueError) as err:
            raise HTTPException(status_code=400, detail=str(err)) from err
        return {
            "joint_q": joint_q,
            "validation": serialize_calibration_assessment(assessment),
        }

    # ----------------------------------------------------------------- retarget

    def _run_retarget_job(job: Job, body: dict) -> None:
        try:
            job.progress = 0.01
            job.message = "正在准备 retarget…"
            robot = body["robot"]
            token = body["motion_token"]
            reference = body.get("reference", "smpl")
            ik_iters = int(body.get("ik_iterations", 24))
            foot_clamp_anti_penetration = bool(body.get("foot_clamp_anti_penetration", False))
            frax_profile = _normalize_frax_profile(body.get("frax_profile"))
            hand_retarget_mode = _normalize_hand_retarget_mode(body.get("hand_retarget_mode"))
            if "use_refined_object_poses" in body:
                from hhtools.contracts.execution import parse_strict_bool

                use_refined_object_poses = parse_strict_bool(
                    body["use_refined_object_poses"], name="use_refined_object_poses"
                )
            else:
                use_refined_object_poses = False
            if "window_repair" in body:
                from hhtools.contracts.execution import parse_strict_bool

                window_repair = parse_strict_bool(body["window_repair"], name="window_repair")
            else:
                window_repair = None
            from hhtools.robot.registry import get as _get_preset

            human_height = _request_human_height(body, _get_preset(robot), reference)
            limit_frames = body.get("limit_frames")
            retarget_fps = _parse_optional_fps(body.get("retarget_fps"))

            rec = state.motions.get(token)
            if rec is None:
                raise ValueError("motion token expired; reload the clip")
            backend = body.get("backend") or default_backend_for_motion(
                motion_has_scene(rec["motion"])
            )
            if backend != "frax":
                if frax_profile is not None:
                    raise ValueError(
                        f"frax_profile={frax_profile!r} requires backend='frax', got {backend!r}"
                    )
                if use_refined_object_poses:
                    raise ValueError(
                        f"use_refined_object_poses requires backend='frax', got {backend!r}"
                    )
                if hand_retarget_mode is not None:
                    raise ValueError(
                        f"hand_retarget_mode={hand_retarget_mode!r} requires backend='frax', "
                        f"got {backend!r}"
                    )
                if window_repair:
                    raise ValueError(f"window_repair requires backend='frax', got {backend!r}")
            source_entry = rec.get("library_entry")
            snap_req = {
                **job.request,
                "source_path": rec.get("source_path"),
                "source_entry": source_entry,
                "robot": robot,
                "reference": reference,
                "backend": backend,
                "has_scene": motion_has_scene(rec["motion"]),
                "ik_iterations": ik_iters,
                "human_height": human_height,
                "limit_frames": limit_frames,
                "retarget_fps": retarget_fps,
            }
            if frax_profile is not None:
                snap_req["frax_profile"] = frax_profile
            if use_refined_object_poses:
                snap_req["use_refined_object_poses"] = True
            if hand_retarget_mode is not None:
                snap_req["hand_retarget_mode"] = hand_retarget_mode
            if window_repair is not None:
                snap_req["window_repair"] = window_repair
            job.request = _snapshot_job_request(snap_req)
            motion_src = rec["motion"]
            motion_source_fps = float(motion_src.framerate)
            motion, motion_retarget_fps = _motion_for_retarget(motion_src, retarget_fps)
            model = state.robots[robot]
            if getattr(model, "mujoco_model", None) is None:
                from hhtools.robot.loader import ensure_mujoco_model

                ensure_mujoco_model(model)
            ret = _retarget_single(
                model,
                robot,
                motion,
                reference,
                backend,
                ik_iters,
                human_height,
                limit_frames,
                job,
                state=state,
                foot_clamp_anti_penetration=foot_clamp_anti_penetration,
                frax_profile=frax_profile,
                hand_retarget_mode=hand_retarget_mode,
                window_repair=window_repair,
            )
            traj, scaled, diagnostics, scaled_scene = _build_h2r_result_preview_bundle(
                model,
                robot,
                motion,
                reference,
                human_height,
                ret,
                use_refined_object_poses=use_refined_object_poses,
            )
            from hhtools.io.scene_serialize import _scaled_overlay_foot_z

            ret_meta = getattr(ret, "meta", None) or {}
            fb_meta = ret_meta.get("object_feedback") if isinstance(ret_meta, dict) else None
            has_refined_object_poses = isinstance(fb_meta, dict) and isinstance(
                fb_meta.get("refined_object_poses"), dict
            )

            # Keep the retarget result + source motion in memory so the export
            # endpoint can render CSV or PKL at any target fps on demand.
            export_token = uuid.uuid4().hex[:10]
            stem = sanitize_export_stem(motion.name or token)
            yellow_foot_z = _scaled_overlay_foot_z(scaled, 0)
            state.motions[f"export::{export_token}"] = {
                "retargeted": ret,
                "robot": robot,
                "source_motion": motion,
                "backend": backend,
                "stem": stem,
                "has_scene": bool(motion.terrain is not None or motion.objects),
                "source_path": rec.get("source_path"),
                # Same yellow-foot Z the viewer used so CSV/PKL bake matches playback.
                "yellow_foot_z": yellow_foot_z,
                "use_refined_object_poses": use_refined_object_poses,
            }
            artifact_dir = ensure_export_path(
                state.export_root,
                state.export_root / job.id,
            )
            artifact_path = ensure_export_path(
                state.export_root,
                _write_export(
                    ret,
                    model,
                    motion,
                    artifact_dir,
                    stem=stem,
                    fps=None,
                    fmt="csv",
                    backend=backend,
                    csv_header=True,
                    source_path=rec.get("source_path"),
                    yellow_foot_z=yellow_foot_z,
                    use_refined_object_poses=use_refined_object_poses,
                ),
            )
            from hhtools.services.execution import build_execution_provenance

            job.result = {
                "trajectory": traj,
                "scaled_preview": scaled,
                "scaled_scene": scaled_scene,
                "diagnostics": diagnostics,
                "export_token": export_token,
                "stem": stem,
                "motion_source_fps": motion_source_fps,
                "retarget_fps": float(motion_retarget_fps),
                "source_fps": float(ret.sample_rate),
                "has_scene": bool(motion.terrain is not None or motion.objects),
                "has_refined_object_poses": has_refined_object_poses,
                "use_refined_object_poses": use_refined_object_poses,
                "num_frames": ret.num_frames,
                "format": "csv",
                "artifact_path": str(artifact_path),
                "download_name": (
                    f"{stem}_export.zip" if artifact_path.suffix == ".zip" else artifact_path.name
                ),
                "execution_provenance": build_execution_provenance(
                    ret,
                    executor="web_h2r_v1",
                    backend=backend,
                    reference=reference,
                ).model_dump(mode="json", exclude_none=True),
            }
            if frax_profile is not None:
                job.result["frax_profile"] = frax_profile
            if hand_retarget_mode is not None:
                job.result["hand_retarget_mode"] = hand_retarget_mode
            frax_meta = ret_meta.get("frax") if isinstance(ret_meta, dict) else None
            wr_meta = (
                ret_meta.get("window_repair")
                if isinstance(ret_meta, dict) and isinstance(ret_meta.get("window_repair"), dict)
                else (frax_meta.get("window_repair") if isinstance(frax_meta, dict) else None)
            )
            effective_window_repair = bool(
                isinstance(wr_meta, dict)
                and wr_meta.get("enabled")
                and not wr_meta.get("skipped_reason")
            )
            if effective_window_repair:
                job.result["window_repair"] = True
            elif window_repair:
                job.result["window_repair"] = False
            if isinstance(ret_meta, dict) and isinstance(ret_meta.get("hand_retarget"), dict):
                job.result["hand_retarget"] = ret_meta["hand_retarget"]
            job.progress = 1.0
            job.message = "done"
            job.mark_terminal("done")
        except Exception as err:  # noqa: BLE001
            artifact_dir = state.export_root / job.id
            if artifact_dir.is_symlink() or artifact_dir.is_file():
                artifact_dir.unlink(missing_ok=True)
            else:
                shutil.rmtree(artifact_dir, ignore_errors=True)
            _log.exception("retarget job failed")
            job.error = str(err)
            job.mark_terminal("error")

    @app.post("/api/retarget")
    async def retarget(request: HumanRetargetRequest) -> dict:
        from hhtools.retarget.calibration import resolve_preset_calibration_file
        from hhtools.robot.retarget_profile import bundled_scaler_path

        if request.motion_token not in state.motions:
            raise HTTPException(status_code=404, detail="motion token expired; reload the clip")
        model = state.robots.get(request.robot)
        if model is None:
            raise HTTPException(status_code=404, detail="robot not loaded")
        if (
            resolve_preset_calibration_file(model.preset, request.reference) is None
            and bundled_scaler_path(model.preset, request.reference) is None
        ):
            raise HTTPException(status_code=409, detail="robot is not calibrated; calibrate first")
        body = request.model_dump()
        # Record the backend the job will run, not ``None``, so history and the
        # reproduce-CLI command stay exact regardless of later installs.
        body["backend"] = body["backend"] or default_backend_for_motion(
            motion_has_scene(state.motions[request.motion_token]["motion"])
        )
        if body["backend"] != "frax":
            if body.get("frax_profile") is not None:
                raise HTTPException(
                    status_code=422,
                    detail="frax_profile requires backend='frax'",
                )
            if body.get("use_refined_object_poses"):
                raise HTTPException(
                    status_code=422,
                    detail="use_refined_object_poses requires backend='frax'",
                )
            if body.get("hand_retarget_mode") is not None:
                raise HTTPException(
                    status_code=422,
                    detail="hand_retarget_mode requires backend='frax'",
                )
            if "window_repair" in request.model_fields_set or body.get("window_repair"):
                raise HTTPException(
                    status_code=422,
                    detail="window_repair requires backend='frax'",
                )
        if body.get("frax_profile") is None:
            body.pop("frax_profile", None)
        if not body.get("use_refined_object_poses"):
            body.pop("use_refined_object_poses", None)
        if body.get("hand_retarget_mode") is None:
            body.pop("hand_retarget_mode", None)
        if "window_repair" not in request.model_fields_set:
            body.pop("window_repair", None)
        job = _schedule_job("retarget", body, _run_retarget_job, args=(body,))
        return {"job_id": job.id}

    @app.post("/api/scaled_preview")
    async def scaled_preview(body: dict) -> dict:
        """Scaled effector skeleton (robot calibration applied, before IK)."""
        robot = body.get("robot")
        token = body.get("motion_token")
        reference = body.get("reference", "smpl")
        rec = state.motions.get(token)
        if rec is None:
            raise HTTPException(status_code=404, detail="motion token expired; reload the clip")
        model = state.robots.get(robot)
        if model is None:
            raise HTTPException(status_code=404, detail="robot not loaded")
        human_height = _request_human_height(body, model.preset, reference)
        try:
            motion = rec["motion"]
            preview = _compute_scaled_preview(
                model,
                robot,
                motion,
                reference,
                human_height,
            )
            scaled_scene = _compute_scaled_scene(
                model,
                robot,
                motion,
                reference,
                human_height,
            )
            return {"preview": preview, "scaled_scene": scaled_scene}
        except ValueError as err:
            raise HTTPException(status_code=400, detail=str(err)) from err
        except Exception as err:  # noqa: BLE001
            _log.exception("scaled preview failed")
            raise HTTPException(status_code=500, detail=str(err)) from err

    return H2RRouteOperations(run_retarget_job=_run_retarget_job)
