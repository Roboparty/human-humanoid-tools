"""Robot-to-robot source, calibration, retarget, and batch routes."""

from __future__ import annotations

import logging
import shutil
import uuid
from pathlib import Path

from fastapi import File, HTTPException, UploadFile
from fastapi.responses import Response

from hhtools.application.export import _parse_optional_fps, _write_r2r_export
from hhtools.application.motions import _motion_for_retarget
from hhtools.application.previews import (
    _anchor_scaled_preview_to_ik_root,
    _compute_r2r_scaled_preview,
)
from hhtools.application.retarget import _normalize_frax_profile
from hhtools.application.robots import (
    _join_robot_prewarm,
    _require_frax_package,
    _require_newton_package,
)
from hhtools.application.state import Job, _snapshot_job_request
from hhtools.io.export_bundle import ensure_export_path, sanitize_export_stem
from hhtools.services.routing import default_backend_for_motion, default_ik_backend
from hhtools.web.server.r2r_runtime import (
    _build_r2r_calibration_session,
    _r2r_entry_from_upload,
    _r2r_prepare_retarget_motion,
    _r2r_retarget_progress_cb,
    _run_r2r_basket_upload_job,
    _run_r2r_batch_job,
    _run_r2r_source_upload_job,
)
from hhtools.web.server.requests import RobotRetargetRequest

_log = logging.getLogger(__name__)


def register_r2r_routes(app, *, state, jobs, uploads) -> None:
    _schedule_job = jobs.schedule
    _reserve_job_slot = jobs.reserve_slot
    _store_uploads = uploads.store

    def _r2r_get_model(name: str, *, compile_mjcf: bool = True):
        model = state.robots.get(name)
        if model is None:
            from hhtools.robot.loader import load_robot
            from hhtools.robot.registry import get as _get_preset

            model = load_robot(_get_preset(name), compile_mjcf=compile_mjcf)
            state.robots[name] = model
        elif compile_mjcf and getattr(model, "mujoco_model", None) is None:
            from hhtools.robot.loader import ensure_mujoco_model

            ensure_mujoco_model(model)
        return model

    @app.post("/api/r2r/source/upload")
    async def r2r_source_upload(
        files: list[UploadFile] = File(...),
        source_robot: str = "",
        profile: str = "auto",
        source_fps: float | None = None,
    ) -> dict:
        """Upload robot trajectory clip(s); FK runs in a background job with progress."""
        if not files:
            raise HTTPException(status_code=400, detail="no trajectory file uploaded")
        if not source_robot:
            raise HTTPException(status_code=400, detail="source_robot is required")
        src_fps = _parse_optional_fps(source_fps)
        admission = _reserve_job_slot()
        drop = state.upload_root / f"r2r_{uuid.uuid4().hex[:8]}"
        scheduled = False
        try:
            drop.mkdir(parents=True, exist_ok=True)
            stored = await _store_uploads(files, drop)
            if not stored:
                raise HTTPException(status_code=400, detail="empty upload")
            job = _schedule_job(
                "r2r_source_upload",
                {
                    "source_robot": source_robot,
                    "profile": profile,
                    "source_fps": src_fps,
                    "file_count": len(stored),
                    "files": [relative.as_posix() for relative, _path in stored],
                },
                _run_r2r_source_upload_job,
                args=(drop, source_robot, profile, state, src_fps),
                reservation=admission,
            )
            scheduled = True
            return {"job_id": job.id}
        finally:
            if not scheduled:
                admission.cancel()
                shutil.rmtree(drop, ignore_errors=True)

    @app.post("/api/r2r/source/library")
    async def r2r_source_library(body: dict) -> dict:
        """Load one existing robot trajectory without crossing into H2R data."""
        from hhtools.services.motion_library_links import library_entry_for_load
        from hhtools.services.r2r_upload_resolve import r2r_clip_ref_for_path

        source_robot = str(body.get("source_robot") or "").strip()
        if not source_robot:
            raise HTTPException(status_code=400, detail="source_robot is required")
        try:
            entry = library_entry_for_load(
                dataset=str(body.get("dataset") or "unknown"),
                folder_label=str(body.get("folder_label") or ""),
                sequence_id=str(body.get("sequence_id") or ""),
                source_path=str(body.get("source_path") or ""),
            )
            profile = str(body.get("upload_profile") or body.get("profile") or "auto")
            clip_ref = r2r_clip_ref_for_path(entry.source_path, profile)
            source_fps = _parse_optional_fps(body.get("source_fps"))
        except (FileNotFoundError, TypeError, ValueError) as err:
            raise HTTPException(status_code=422, detail=str(err)) from err

        job = _schedule_job(
            "r2r_source_library",
            {
                "source_robot": source_robot,
                "profile": clip_ref.profile,
                "source_fps": source_fps,
                "source_path": str(clip_ref.path),
            },
            _run_r2r_source_upload_job,
            args=(
                clip_ref.path.parent,
                source_robot,
                clip_ref.profile,
                state,
                source_fps,
                clip_ref.path,
            ),
        )
        return {"job_id": job.id}

    @app.get("/api/r2r/scene_glb")
    def r2r_scene_glb(token: str, mesh: str, scale: float | None = None) -> Response:
        """Serve an interaction-object mesh from an uploaded R2R clip folder."""
        from types import SimpleNamespace

        from hhtools.io.r2r_scene import _is_confined_mesh_file
        from hhtools.io.scene_serialize import object_mesh_glb

        rec = state.r2r_sources.get(token)
        if rec is None:
            raise HTTPException(status_code=404, detail="r2r source token not found")
        clip_dir = Path(rec.get("clip_dir") or Path(rec["source_path"]).parent)
        safe = Path(mesh).name
        if not safe or safe != mesh or "/" in mesh or "\\" in mesh or safe in {".", ".."}:
            raise HTTPException(status_code=404, detail="mesh not found")
        cand = clip_dir / safe
        if not _is_confined_mesh_file(clip_dir, cand):
            raise HTTPException(status_code=404, detail="mesh not found")
        path = cand.resolve()
        scale_override = float(scale) if scale is not None and scale > 0 else None
        glb = object_mesh_glb(
            SimpleNamespace(mesh_path=str(path), scale=scale_override or 1.0),
            scale=scale_override,
            confined=True,
        )
        if glb is None:
            raise HTTPException(status_code=404, detail="mesh export failed")
        return Response(content=glb, media_type="model/gltf-binary")

    @app.post("/api/r2r/calibration/session")
    async def r2r_calibration_session(body: dict) -> dict:
        target = body.get("target")
        source = body.get("source")
        if not target or not source:
            raise HTTPException(status_code=400, detail="target and source required")
        try:
            tgt = _r2r_get_model(target)
            src = _r2r_get_model(source, compile_mjcf=False)
            return _build_r2r_calibration_session(tgt, src)
        except ValueError as err:
            raise HTTPException(status_code=400, detail=str(err)) from err
        except Exception as err:  # noqa: BLE001
            _log.exception("r2r calibration session failed")
            raise HTTPException(status_code=500, detail=str(err)) from err

    @app.post("/api/r2r/calibration/save")
    async def r2r_calibration_save(body: dict) -> dict:
        from hhtools.retarget import robot_to_robot as r2r

        target = body.get("target")
        source = body.get("source")
        joint_q = {str(k): float(v) for k, v in body.get("joint_q", {}).items()}
        if not target or not source:
            raise HTTPException(status_code=400, detail="target and source required")
        try:
            tgt = _r2r_get_model(target, compile_mjcf=False)
            path = r2r.save_r2r_calibration(
                tgt.preset.urdf_path.parent,
                target_robot=tgt.preset.name,
                source_robot=source,
                calibrated_joint_q=joint_q,
            )
        except Exception as err:  # noqa: BLE001
            raise HTTPException(
                status_code=400,
                detail=f"calibration save failed: {err}",
            ) from err
        return {"ok": True, "path": str(path)}

    @app.get("/api/r2r/calibration/status")
    def r2r_calibration_status(target: str, source: str) -> dict:
        from hhtools.retarget import robot_to_robot as r2r
        from hhtools.robot.registry import get as _get_preset

        try:
            preset = _get_preset(target)
            saved = r2r.load_r2r_calibration(
                preset.urdf_path.parent,
                source,
                target_robot=preset.name,
            )
        except Exception:  # noqa: BLE001
            saved = None
        return {"calibrated": bool(saved)}

    def _run_r2r_retarget_job(job: Job, body: dict) -> None:
        try:
            job.progress = 0.01
            job.message = "正在准备 robot-to-robot retarget…"
            target = body["target"]
            source = body["source"]
            token = body["source_token"]
            ik_iters = int(body.get("ik_iterations", 24))
            retarget_fps = _parse_optional_fps(body.get("retarget_fps"))
            frax_profile = _normalize_frax_profile(body.get("frax_profile"))
            if "use_refined_object_poses" in body:
                from hhtools.contracts.execution import parse_strict_bool

                use_refined_object_poses = parse_strict_bool(
                    body["use_refined_object_poses"], name="use_refined_object_poses"
                )
            else:
                use_refined_object_poses = False
            window_repair_present = "window_repair" in body and body["window_repair"] is not None
            if window_repair_present:
                from hhtools.contracts.execution import parse_strict_bool

                window_repair = parse_strict_bool(body["window_repair"], name="window_repair")
            else:
                window_repair = None
            rec = state.r2r_sources.get(token)
            if rec is None:
                raise ValueError("source trajectory expired; re-upload the clip")
            backend = (
                (body.get("backend") or default_backend_for_motion(bool(rec.get("has_scene"))))
                .strip()
                .lower()
            )
            if frax_profile is not None and backend != "frax":
                raise ValueError(
                    f"frax_profile={frax_profile!r} requires backend='frax', got {backend!r}"
                )
            if use_refined_object_poses and backend != "frax":
                raise ValueError(
                    f"use_refined_object_poses requires backend='frax', got {backend!r}"
                )
            if window_repair_present and backend != "frax":
                raise ValueError(f"window_repair requires backend='frax', got {backend!r}")
            r2r_req = {
                **job.request,
                "target": target,
                "source": source,
                "source_path": rec.get("source_path"),
                "backend": backend,
                "ik_iterations": ik_iters,
                "retarget_fps": retarget_fps,
            }
            if frax_profile is not None:
                r2r_req["frax_profile"] = frax_profile
            if use_refined_object_poses:
                r2r_req["use_refined_object_poses"] = True
            if window_repair is not None:
                r2r_req["window_repair"] = window_repair
            job.request = _snapshot_job_request(r2r_req)

            from hhtools.retarget import robot_to_robot as r2r

            tgt = _r2r_get_model(target)
            src = _r2r_get_model(source, compile_mjcf=False)
            calib = r2r.load_r2r_calibration(
                tgt.preset.urdf_path.parent,
                source,
                target_robot=tgt.preset.name,
            )
            if not calib:
                raise ValueError(
                    "target robot is not calibrated against this source robot; "
                    "run the calibration step first"
                )

            if backend == "frax":
                _require_frax_package()
            elif backend != "interaction_mesh":
                _require_newton_package()
                _join_robot_prewarm(state, target, job)

            motion_src = rec["motion"]
            motion, _eff_fps = _motion_for_retarget(motion_src, retarget_fps)
            motion = _r2r_prepare_retarget_motion(
                motion,
                backend=backend,
                clip_dir=rec.get("clip_dir"),
                robot_path=rec.get("source_path"),
                profile=str(rec.get("upload_profile") or "mimic"),
                has_scene=bool(rec.get("has_scene")),
            )

            def _cb(done: int, total: int) -> None:
                _r2r_retarget_progress_cb(job, backend, done=done, total=total)

            ret = r2r.retarget_robot_to_robot(
                src,
                tgt,
                calibrated_joint_q=calib,
                source_motion=motion,
                backend=backend,
                ik_iterations=ik_iters,
                progress_callback=_cb,
                frax_profile=frax_profile,
                window_repair=window_repair,
            )
            from hhtools.io.r2r_export_bundle import r2r_entry_has_scene
            from hhtools.io.r2r_scene import compute_r2r_target_scaled_scene
            from hhtools.io.scene_serialize import serialize_robot_trajectory
            from hhtools.retarget.interaction_mesh.heightfield import obj_to_heightfield

            stem = sanitize_export_stem(rec.get("stem") or "r2r")
            raw_prof = str(rec.get("upload_profile") or "")
            scene_prof = raw_prof or "mimic"
            src_has_scene = r2r_entry_has_scene(
                rec,
                source_motion=motion,
                stem=stem,
                profile=raw_prof,
            )
            # Note: ``scaled_preview`` is a visual reference of the uniformly
            # scaled source skeleton; cross-stature target feet ground on the
            # target robot's own soles rather than aligning to yellow ankles.
            scaled = _anchor_scaled_preview_to_ik_root(
                _compute_r2r_scaled_preview(src, tgt, motion, calib),
                ret,
                motion,
            )
            traj = serialize_robot_trajectory(
                tgt,
                ret,
                scaled_preview=None,
                ground_follow=False,
                allow_playback_lift=not src_has_scene,
            )
            from hhtools.analysis.result_diagnostics import build_result_diagnostics

            diagnostics = build_result_diagnostics(
                traj,
                scaled,
                ik_map=tgt.preset.ik_map,
                feet=tgt.preset.feet,
                ik_targets=getattr(ret, "ik_targets", None),
            )
            ret_meta = getattr(ret, "meta", None)
            fb_meta = ret_meta.get("object_feedback") if isinstance(ret_meta, dict) else None
            has_refined_object_poses = isinstance(fb_meta, dict) and isinstance(
                fb_meta.get("refined_object_poses"), dict
            )
            tgt_scene = None
            if src_has_scene and rec.get("clip_dir") and rec.get("source_path"):
                tgt_scene = compute_r2r_target_scaled_scene(
                    motion,
                    scale_ratio=r2r.r2r_scene_scale_ratio(src, tgt, motion, calib),
                    terrain_loader=obj_to_heightfield,
                    clip_dir=Path(rec["clip_dir"]),
                    profile=scene_prof,
                    robot_path=Path(rec["source_path"]),
                    num_frames=int(ret.num_frames),
                    framerate=float(ret.sample_rate),
                    retargeted_meta=ret_meta,
                    use_refined_object_poses=use_refined_object_poses,
                )
            export_token = uuid.uuid4().hex[:10]
            has_scene = src_has_scene
            yellow_foot_z = None
            r2r_entry = {
                "source_path": rec.get("source_path"),
                "clip_dir": rec.get("clip_dir"),
                "stem": stem,
                "has_scene": has_scene,
                "upload_profile": scene_prof,
            }
            state.motions[f"export::{export_token}"] = {
                "retargeted": ret,
                "robot": target,
                "source_motion": motion,
                "backend": backend,
                "stem": stem,
                "has_scene": has_scene,
                "source_path": rec.get("source_path"),
                "r2r": True,
                "source_robot": source,
                "yellow_foot_z": yellow_foot_z,
                "r2r_entry": r2r_entry,
                "use_refined_object_poses": use_refined_object_poses,
            }
            artifact_dir = ensure_export_path(
                state.export_root,
                state.export_root / job.id,
            )
            artifact_path = ensure_export_path(
                state.export_root,
                _write_r2r_export(
                    ret,
                    tgt,
                    motion,
                    artifact_dir,
                    source_model=src,
                    calibrated_joint_q=calib,
                    entry=r2r_entry,
                    stem=stem,
                    fps=None,
                    fmt="csv",
                    csv_header=True,
                    yellow_foot_z=yellow_foot_z,
                    use_refined_object_poses=use_refined_object_poses,
                ),
            )
            from hhtools.services.execution import build_execution_provenance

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
            job.result = {
                "trajectory": traj,
                "export_token": export_token,
                "stem": stem,
                "num_frames": ret.num_frames,
                "source_fps": float(ret.sample_rate),
                "scaled_preview": scaled,
                "scaled_scene": tgt_scene,
                "diagnostics": diagnostics,
                "has_scene": has_scene,
                "has_refined_object_poses": has_refined_object_poses,
                "use_refined_object_poses": use_refined_object_poses,
                "format": "csv",
                "artifact_path": str(artifact_path),
                "download_name": (
                    f"{stem}_export.zip" if artifact_path.suffix == ".zip" else artifact_path.name
                ),
                "execution_provenance": build_execution_provenance(
                    ret,
                    executor="web_r2r_v1",
                    backend=backend,
                ).model_dump(mode="json", exclude_none=True),
            }
            if frax_profile is not None:
                job.result["frax_profile"] = frax_profile
            if effective_window_repair:
                job.result["window_repair"] = True
            elif window_repair:
                job.result["window_repair"] = False
            job.progress = 1.0
            job.message = "done"
            job.mark_terminal("done")
        except Exception as err:  # noqa: BLE001
            artifact_dir = state.export_root / job.id
            if artifact_dir.is_symlink() or artifact_dir.is_file():
                artifact_dir.unlink(missing_ok=True)
            else:
                shutil.rmtree(artifact_dir, ignore_errors=True)
            _log.exception("r2r retarget job failed")
            job.error = str(err)
            job.mark_terminal("error")

    @app.post("/api/r2r/retarget")
    async def r2r_retarget(request: RobotRetargetRequest) -> dict:
        from hhtools.retarget import robot_to_robot as r2r

        record = state.r2r_sources.get(request.source_token)
        if record is None:
            raise HTTPException(
                status_code=404,
                detail="source trajectory expired; reload the clip",
            )
        if record.get("source_robot") != request.source:
            raise HTTPException(
                status_code=422,
                detail="source robot does not match the trajectory",
            )
        try:
            target = _r2r_get_model(request.target, compile_mjcf=False)
            _r2r_get_model(request.source, compile_mjcf=False)
            calibration = r2r.load_r2r_calibration(
                target.preset.urdf_path.parent,
                request.source,
                target_robot=target.preset.name,
            )
        except (KeyError, FileNotFoundError) as error:
            raise HTTPException(status_code=404, detail="robot asset not found") from error
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error
        if not calibration:
            raise HTTPException(
                status_code=409,
                detail="target robot is not calibrated; calibrate first",
            )
        body = request.model_dump()
        # Record the backend the job will run, not ``None``, so history and the
        # reproduce-CLI command stay exact regardless of later installs.
        body["backend"] = body["backend"] or default_backend_for_motion(
            bool(record.get("has_scene"))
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
            if "window_repair" in request.model_fields_set or body.get("window_repair"):
                raise HTTPException(
                    status_code=422,
                    detail="window_repair requires backend='frax'",
                )
        if body.get("frax_profile") is None:
            body.pop("frax_profile", None)
        if not body.get("use_refined_object_poses"):
            body.pop("use_refined_object_poses", None)
        if "window_repair" not in request.model_fields_set:
            body.pop("window_repair", None)
        job = _schedule_job(
            "r2r_retarget",
            body,
            _run_r2r_retarget_job,
            args=(body,),
        )
        return {"job_id": job.id}

    @app.post("/api/r2r/basket/upload")
    async def r2r_basket_upload(
        files: list[UploadFile] = File(...),
        profile: str = "auto",
    ) -> dict:
        admission = _reserve_job_slot()
        drop = state.upload_root / uuid.uuid4().hex[:8]
        scheduled = False
        try:
            drop.mkdir(parents=True, exist_ok=True)
            stored = await _store_uploads(files, drop)
            if not stored:
                raise HTTPException(status_code=400, detail="empty upload")
            job = _schedule_job(
                "r2r_basket_upload",
                {
                    "profile": profile,
                    "file_count": len(stored),
                    "files": [relative.as_posix() for relative, _path in stored],
                },
                _run_r2r_basket_upload_job,
                args=(drop, profile),
                reservation=admission,
            )
            scheduled = True
            return {"job_id": job.id}
        finally:
            if not scheduled:
                admission.cancel()
                shutil.rmtree(drop, ignore_errors=True)

    @app.post("/api/r2r/basket/scan")
    def r2r_basket_scan(body: dict) -> dict:
        """Enumerate R2R clips on a server-local path (no copy)."""
        from hhtools.services.r2r_upload_resolve import enumerate_r2r_clips, validate_r2r_upload

        raw = str(body.get("source") or "").strip()
        profile = str(body.get("profile") or "auto").strip() or "auto"
        if not raw:
            raise HTTPException(status_code=400, detail="请填写本机目录路径")
        root = Path(raw).expanduser()
        if not root.is_dir():
            raise HTTPException(status_code=400, detail=f"目录不存在：{root}")
        root = root.resolve()
        try:
            validate_r2r_upload(root, profile)
        except ValueError as err:
            raise HTTPException(status_code=400, detail=str(err)) from err
        clips = enumerate_r2r_clips(root, profile)
        if not clips:
            raise HTTPException(status_code=400, detail="未找到可识别的机器人轨迹 clip")
        entries = [_r2r_entry_from_upload(root, ref) for ref in clips]
        return {
            "entries": entries,
            "clip_count": len(entries),
            "source": str(root),
            "profile": profile,
        }

    @app.post("/api/r2r/batch/retarget")
    async def r2r_batch_retarget(body: dict) -> dict:
        request = dict(body)
        if "hand_retarget_mode" in request:
            raise HTTPException(
                status_code=422,
                detail="hand_retarget_mode is only supported for H2R retargeting",
            )
        try:
            frax_profile = _normalize_frax_profile(request.get("frax_profile"))
        except ValueError as err:
            raise HTTPException(status_code=422, detail=str(err)) from err
        if "use_refined_object_poses" in request:
            from hhtools.contracts.execution import parse_strict_bool

            try:
                use_refined = parse_strict_bool(
                    request["use_refined_object_poses"], name="use_refined_object_poses"
                )
            except ValueError as err:
                raise HTTPException(status_code=422, detail=str(err)) from err
        else:
            use_refined = False
        window_repair_present = "window_repair" in request
        if window_repair_present:
            from hhtools.contracts.execution import parse_strict_bool

            try:
                window_repair = parse_strict_bool(request["window_repair"], name="window_repair")
            except ValueError as err:
                raise HTTPException(status_code=422, detail=str(err)) from err
        else:
            window_repair = None
        raw_backend = str(request.get("backend") or "").strip().lower()
        if raw_backend:
            request["backend"] = raw_backend
        effective_backend = raw_backend or default_ik_backend()
        if effective_backend != "frax":
            if frax_profile is not None:
                raise HTTPException(
                    status_code=422,
                    detail="frax_profile requires backend='frax'",
                )
            if use_refined:
                raise HTTPException(
                    status_code=422,
                    detail="use_refined_object_poses requires backend='frax'",
                )
            if window_repair_present:
                raise HTTPException(
                    status_code=422,
                    detail="window_repair requires backend='frax'",
                )
        if frax_profile is not None:
            request["frax_profile"] = frax_profile
        else:
            request.pop("frax_profile", None)
        if use_refined:
            request["use_refined_object_poses"] = True
        else:
            request.pop("use_refined_object_poses", None)
        if window_repair_present:
            request["window_repair"] = window_repair
        else:
            request.pop("window_repair", None)
        job = _schedule_job(
            "r2r_batch",
            request,
            _run_r2r_batch_job,
            args=(request, state),
        )
        return {"job_id": job.id}
