"""Basket, H2R batch retarget, and artifact export routes."""

from __future__ import annotations

import logging
import shutil
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from fastapi import HTTPException
from fastapi.responses import FileResponse

from hhtools.application.export import (
    _parse_csv_header,
    _parse_optional_fps,
    _parse_optional_time,
    _write_export,
    _write_r2r_export,
)
from hhtools.application.motions import _load_batch_motion
from hhtools.application.progress import _BATCH_ZIP_PROGRESS, _set_batch_job_progress
from hhtools.application.retarget import (
    _normalize_frax_profile,
    _normalize_hand_retarget_mode,
    _request_human_height,
)
from hhtools.application.state import Job, _snapshot_job_request
from hhtools.services.routing import default_ik_backend, motion_has_scene
from hhtools.web.server.batch_runtime import (
    _batch_export_retargeted_chunk,
    _record_batch_failure,
    _retarget_newton_batch_chunk,
    _run_batch_entries_sequential,
)
from hhtools.web.server.library_runtime import (
    _enrich_basket_entry,
    _entries_for_batch_source,
    _entry_reference,
    _normalise_batch_profile,
    _resolve_batch_source,
)

_log = logging.getLogger(__name__)


class _TempDirFileResponse(FileResponse):
    """FileResponse that always removes its staging directory after sending."""

    def __init__(self, *args, cleanup_dir: Path, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._cleanup_dir = cleanup_dir

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            shutil.rmtree(self._cleanup_dir, ignore_errors=True)


@dataclass(frozen=True, slots=True)
class BatchRouteOperations:
    run_batch_job: Callable


def _solver_mode_summary(solver_log: list[dict]) -> str:
    """Summarise the solvers that actually ran, from the per-entry records."""

    backends = {str(item["backend"]) for item in solver_log}
    if len(backends) > 1:
        return "mixed"
    if any(item.get("gpu_parallel") for item in solver_log):
        return "GPU-parallel Newton"
    return "per-clip"


def register_batch_routes(app, *, state, jobs) -> BatchRouteOperations:
    _schedule_job = jobs.schedule

    @app.get("/api/basket")
    def basket_get() -> dict:
        return {"basket": state.basket}

    @app.post("/api/basket/add")
    async def basket_add(body: dict) -> dict:
        fallback = (body.get("reference") or "smpl").strip()
        for e in body.get("entries", []):
            enriched = _enrich_basket_entry(e, fallback)
            if not any(x.get("source_path") == enriched.get("source_path") for x in state.basket):
                state.basket.append(enriched)
        return {"basket": state.basket}

    @app.post("/api/basket/clear")
    async def basket_clear() -> dict:
        state.basket.clear()
        return {"basket": state.basket}

    def _run_batch_job(job: Job, body: dict) -> None:
        try:
            robot = body["robot"]
            default_reference = body.get("reference", "smpl")
            explicit_backend = body.get("backend") or None
            # No backend named: the plain default for plain clips, the scene
            # default per scene clip (resolved from each entry's content).
            backend = explicit_backend or default_ik_backend()
            auto_backend = explicit_backend is None
            ik_iters = int(body.get("ik_iterations", 24))
            from hhtools.robot.registry import get as _get_preset

            human_height = _request_human_height(body, _get_preset(robot), default_reference)
            out_name = body.get("out_dir") or "batch_export"
            fmt = (body.get("format") or "csv").lower()
            csv_header = _parse_csv_header(body.get("csv_header", True))
            export_fps = _parse_optional_fps(body.get("export_fps", body.get("fps")))
            retarget_fps = _parse_optional_fps(body.get("retarget_fps"))
            export_t_start = _parse_optional_time(body.get("t_start"), name="t_start")
            export_t_end = _parse_optional_time(body.get("t_end"), name="t_end")
            limit_frames = body.get("limit_frames")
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
            window_repair_present = "window_repair" in body and body["window_repair"] is not None
            if window_repair_present:
                from hhtools.contracts.execution import parse_strict_bool

                window_repair = parse_strict_bool(body["window_repair"], name="window_repair")
            else:
                window_repair = False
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
                if window_repair_present:
                    raise ValueError(f"window_repair requires backend='frax', got {backend!r}")
            requested_batch = max(1, min(256, int(body.get("batch_size", 16))))
            batch_size = requested_batch
            source_root: Path | None = None
            source_profile: str | None = None
            if "source" in body:
                source_root, source_profile, entries = _entries_for_batch_source(
                    body.get("source"), body.get("profile")
                )
            else:
                entries = [
                    _enrich_basket_entry(e, default_reference)
                    for e in (body.get("entries") or state.basket)
                ]
            model = state.robots[robot]
            if getattr(model, "mujoco_model", None) is None:
                from hhtools.robot.loader import ensure_mujoco_model

                ensure_mujoco_model(model)
            if backend == "newton":
                from hhtools.retarget.newton_basic.batch_limits import clamp_gpu_batch_size

                batch_size = clamp_gpu_batch_size(model, requested_batch)
                if batch_size < requested_batch:
                    _log.info(
                        "GPU batch_size clamped %d → %d for robot %r",
                        requested_batch,
                        batch_size,
                        robot,
                    )

            effective_request = {
                **job.request,
                "robot": robot,
                "reference": default_reference,
                "backend": backend,
                "backend_auto": auto_backend,
                "ik_iterations": ik_iters,
                "human_height": human_height,
                "limit_frames": limit_frames,
                "batch_size": batch_size,
                "retarget_fps": retarget_fps,
                "export_fps": export_fps,
                "format": fmt,
                "csv_header": csv_header,
                "out_dir": out_name,
            }
            if frax_profile is not None:
                effective_request["frax_profile"] = frax_profile
            if use_refined_object_poses:
                effective_request["use_refined_object_poses"] = True
            if hand_retarget_mode is not None:
                effective_request["hand_retarget_mode"] = hand_retarget_mode
            if window_repair:
                effective_request["window_repair"] = True
            if source_root is None:
                effective_request["entries"] = entries
            else:
                # Keep large directory batches out of the persisted job JSON.
                effective_request.pop("entries", None)
                effective_request.update(
                    source=str(source_root),
                    profile=source_profile,
                    entry_count=len(entries),
                )
            job.request = _snapshot_job_request(effective_request)
            out_dir = state.export_root / job.id
            if out_dir.exists():
                shutil.rmtree(out_dir, ignore_errors=True)
            out_dir.mkdir(parents=True, exist_ok=True)

            total = len(entries)
            written: list[str] = []
            errors: list[str] = []
            failures: list[dict] = []
            failure_log = None
            done_clips = 0
            batch_t0 = time.monotonic()
            clamp_note = ""
            entry_warnings: list[dict] = []
            # One record per entry that was solved: the solver that really ran.
            solver_log: list[dict] = []
            if backend == "newton" and batch_size < requested_batch:
                clamp_note = f"（GPU 上限，批量 {requested_batch}→{batch_size}）"
            _set_batch_job_progress(
                job,
                f"批量开始 · 0/{total}{clamp_note}",
                0.0,
                batch_t0,
                clip_progress=0.0,
            )

            # FRAX reuses one compiled solver per robot and frame rate, so clips
            # run one after another through the same path as a single retarget.
            if backend in ("interaction_mesh", "frax"):
                failure_log = _run_batch_entries_sequential(
                    entries,
                    model,
                    robot,
                    default_reference,
                    explicit_backend,
                    ik_iters,
                    human_height,
                    limit_frames,
                    retarget_fps,
                    export_fps,
                    fmt,
                    csv_header,
                    out_dir,
                    state,
                    job=job,
                    job_id=job.id,
                    out_name=out_name,
                    written=written,
                    errors=errors,
                    failures=failures,
                    failure_log=failure_log,
                    batch_t0=batch_t0,
                    foot_clamp_anti_penetration=foot_clamp_anti_penetration,
                    t_start=export_t_start,
                    t_end=export_t_end,
                    solver_log=solver_log,
                    frax_profile=frax_profile,
                    use_refined_object_poses=use_refined_object_poses,
                    hand_retarget_mode=hand_retarget_mode,
                    window_repair=window_repair,
                )
            else:
                from collections import defaultdict

                # Scene clips found while loading (backend not named) run on
                # the scene solver after the plain chunks.
                scene_deferred: list[dict] = []
                by_ref: dict[str, list[dict]] = defaultdict(list)
                for e in entries:
                    by_ref[_entry_reference(e, default_reference)].append(e)

                ref_groups = list(by_ref.items())
                for reference, ref_entries in ref_groups:
                    for chunk_start in range(0, len(ref_entries), batch_size):
                        chunk = ref_entries[chunk_start : chunk_start + batch_size]
                        loaded_chunk: list[tuple[dict, object, object]] = []
                        for e in chunk:
                            # ``done_clips`` only advances on export/failure, so
                            # add the count already loaded in this chunk
                            # (``len(loaded_chunk)``) to keep the counter moving
                            # while a large chunk loads clip-by-clip.
                            loading_pos = done_clips + len(loaded_chunk) + 1
                            _set_batch_job_progress(
                                job,
                                f"加载 {e.get('stem', '?')} · {loading_pos}/{total}",
                                (done_clips + len(loaded_chunk)) / max(1, total),
                                batch_t0,
                                clip_progress=0.0,
                            )
                            try:
                                from hhtools.services.motion_library_links import (
                                    library_entry_for_load,
                                )

                                entry = library_entry_for_load(
                                    dataset=e["dataset"],
                                    folder_label=e["folder_label"],
                                    sequence_id=e["sequence_id"],
                                    source_path=e["source_path"],
                                    upload_drop=e.get("upload_drop"),
                                )
                                motion = _load_batch_motion(
                                    e,
                                    entry,
                                    state.cache,
                                    retarget_fps=retarget_fps,
                                    limit_frames=limit_frames,
                                )
                                if motion_has_scene(motion):
                                    # A scene never goes to the GPU chunks: it runs
                                    # after them, one clip at a time.  An explicit
                                    # Newton backend stays attached and warns.
                                    if not auto_backend:
                                        warning = (
                                            f"backend {backend!r} ignores the terrain/objects "
                                            "of this clip"
                                        )
                                        _log.warning("%s: %s", e.get("stem", "?"), warning)
                                        entry_warnings.append(
                                            {"stem": e.get("stem", "?"), "warning": warning}
                                        )
                                    scene_deferred.append(e)
                                    continue
                                loaded_chunk.append((e, motion, entry))
                            except Exception as err:  # noqa: BLE001
                                failure_log = _record_batch_failure(
                                    failure_log,
                                    state,
                                    job.id,
                                    out_name,
                                    e,
                                    stage="load",
                                    reason=str(err),
                                    reference=reference,
                                    errors=errors,
                                    failures=failures,
                                )
                                done_clips += 1
                                _set_batch_job_progress(
                                    job,
                                    f"加载失败 {e.get('stem', '?')} · {done_clips}/{total}",
                                    done_clips / max(1, total),
                                    batch_t0,
                                    clip_progress=1.0,
                                )
                        if not loaded_chunk:
                            continue

                        chunk_label = (
                            f"GPU×{len(loaded_chunk)}" if len(loaded_chunk) > 1 else "逐条"
                        )
                        _set_batch_job_progress(
                            job,
                            (
                                f"参考 {reference} · {chunk_label} · "
                                f"clip {done_clips + 1}–"
                                f"{min(done_clips + len(loaded_chunk), total)}/{total}"
                            ),
                            done_clips / max(1, total),
                            batch_t0,
                            clip_progress=0.0,
                        )
                        base_prog = done_clips / max(1, total)
                        span_prog = len(loaded_chunk) / max(1, total)
                        try:
                            exports, failure_log = _retarget_newton_batch_chunk(
                                loaded_chunk,
                                model=model,
                                robot_name=robot,
                                reference=reference,
                                ik_iters=ik_iters,
                                human_height=human_height,
                                state=state,
                                job=job,
                                job_id=job.id,
                                out_name=out_name,
                                failure_log=failure_log,
                                failures=failures,
                                errors=errors,
                                progress_base=base_prog,
                                progress_span=span_prog,
                                batch_t0=batch_t0,
                                chunk_label=chunk_label,
                                foot_clamp_anti_penetration=(foot_clamp_anti_penetration),
                            )
                            solver_log.extend(
                                {
                                    "stem": str(item[0].get("stem", "?")),
                                    "backend": "newton",
                                    "gpu_parallel": len(loaded_chunk) > 1,
                                }
                                for item in exports
                            )
                            done_clips, failure_log = _batch_export_retargeted_chunk(
                                exports,
                                model=model,
                                motion_out_dir=out_dir,
                                export_fps=export_fps,
                                fmt=fmt,
                                backend=backend,
                                csv_header=csv_header,
                                base_prog=base_prog,
                                span_prog=span_prog,
                                job=job,
                                batch_t0=batch_t0,
                                done_clips=done_clips,
                                total=total,
                                written=written,
                                failure_log=failure_log,
                                state=state,
                                job_id=job.id,
                                out_name=out_name,
                                reference=reference,
                                errors=errors,
                                failures=failures,
                                t_start=export_t_start,
                                t_end=export_t_end,
                            )
                        except Exception as err:  # noqa: BLE001
                            for e, _, _ in loaded_chunk:
                                failure_log = _record_batch_failure(
                                    failure_log,
                                    state,
                                    job.id,
                                    out_name,
                                    e,
                                    stage="retarget",
                                    reason=str(err),
                                    reference=reference,
                                    errors=errors,
                                    failures=failures,
                                )
                                done_clips += 1
                            _set_batch_job_progress(
                                job,
                                f"批量失败 · {done_clips}/{total}",
                                done_clips / max(1, total),
                                batch_t0,
                                clip_progress=1.0,
                            )

            if backend not in ("interaction_mesh", "frax") and scene_deferred:
                failure_log = _run_batch_entries_sequential(
                    scene_deferred,
                    model,
                    robot,
                    default_reference,
                    explicit_backend,
                    ik_iters,
                    human_height,
                    limit_frames,
                    retarget_fps,
                    export_fps,
                    fmt,
                    csv_header,
                    out_dir,
                    state,
                    job=job,
                    job_id=job.id,
                    out_name=out_name,
                    written=written,
                    errors=errors,
                    failures=failures,
                    failure_log=failure_log,
                    batch_t0=batch_t0,
                    foot_clamp_anti_penetration=foot_clamp_anti_penetration,
                    t_start=export_t_start,
                    t_end=export_t_end,
                    done_offset=total - len(scene_deferred),
                    total_override=total,
                    solver_log=solver_log,
                    frax_profile=frax_profile,
                    use_refined_object_poses=use_refined_object_poses,
                    hand_retarget_mode=hand_retarget_mode,
                    window_repair=window_repair,
                )

            if failure_log is not None:
                failure_log.finalize(job_id=job.id, out_name=out_name)

            _set_batch_job_progress(
                job,
                "正在打包 ZIP…",
                _BATCH_ZIP_PROGRESS,
                batch_t0,
                clip_progress=1.0,
            )
            from hhtools.io.export_bundle import zip_directory

            zip_path = zip_directory(out_dir, out_name, compress=False)
            gpu_note = _solver_mode_summary(solver_log)
            route_set: set[str] = {
                "scene" if bool(item.get("has_scene")) else "flat"
                for item in solver_log
                if item.get("backend") == "frax" and isinstance(item.get("has_scene"), bool)
            }
            if backend == "frax":
                for entry_dict in entries:
                    if isinstance(entry_dict, dict):
                        hs = entry_dict.get("has_scene")
                        if isinstance(hs, bool):
                            route_set.add("scene" if hs else "flat")
                        else:
                            route_set.add("unknown")
            frax_routes = sorted(route_set)
            if frax_routes or source_root is None:
                updated_request = dict(effective_request)
                if source_root is None:
                    updated_request["entries"] = entries
                if frax_routes:
                    updated_request["frax_routes"] = frax_routes
                job.request = _snapshot_job_request(updated_request)
            job.result = {
                "written": written,
                "errors": errors,
                "failures": failures,
                "failure_log": str(failure_log.root) if failure_log else None,
                "format": fmt,
                "download_name": f"{out_name}.zip",
                "artifact_path": str(zip_path),
                "clip_count": len(written),
                "batch_size": batch_size,
                "requested_batch_size": requested_batch,
                "solver_mode": gpu_note,
                "solvers": solver_log,
            }
            if entry_warnings:
                job.result["warnings"] = entry_warnings
            job.progress = 1.0
            job.clip_progress = 1.0
            fail_note = f"，{len(failures)} 失败" if failures else ""
            job.message = f"{len(written)} 成功{fail_note}" + (
                f" · {gpu_note}" if gpu_note != "per-clip" else ""
            )
            job.mark_terminal("done")
        except Exception as err:  # noqa: BLE001
            _log.exception("batch job failed")
            job.error = str(err)
            job.mark_terminal("error")

    @app.post("/api/batch/retarget")
    async def batch_retarget(body: dict) -> dict:
        request = dict(body)
        try:
            frax_profile = _normalize_frax_profile(request.get("frax_profile"))
        except ValueError as err:
            raise HTTPException(status_code=422, detail=str(err)) from err
        try:
            hand_retarget_mode = _normalize_hand_retarget_mode(request.get("hand_retarget_mode"))
        except ValueError as err:
            raise HTTPException(status_code=422, detail=str(err)) from err
        if "format" in request and request["format"] is not None:
            raw_fmt = str(request["format"]).strip().lower()
            if raw_fmt not in ("csv", "pkl", "npz"):
                raise HTTPException(
                    status_code=422,
                    detail=f"unsupported format {request['format']!r}; expected csv, pkl, or npz",
                )
            request["format"] = raw_fmt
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
        window_repair_present = "window_repair" in request and request["window_repair"] is not None
        if window_repair_present:
            from hhtools.contracts.execution import parse_strict_bool

            try:
                window_repair = parse_strict_bool(request["window_repair"], name="window_repair")
            except ValueError as err:
                raise HTTPException(status_code=422, detail=str(err)) from err
        else:
            window_repair = False
        raw_backend = str(request.get("backend") or "").strip().lower()
        if raw_backend:
            request["backend"] = raw_backend
        effective_backend = raw_backend or default_ik_backend()
        if effective_backend != "frax":
            if frax_profile is not None:
                raise HTTPException(status_code=422, detail="frax_profile requires backend='frax'")
            if use_refined:
                raise HTTPException(
                    status_code=422, detail="use_refined_object_poses requires backend='frax'"
                )
            if hand_retarget_mode is not None:
                raise HTTPException(
                    status_code=422, detail="hand_retarget_mode requires backend='frax'"
                )
            if window_repair_present:
                raise HTTPException(status_code=422, detail="window_repair requires backend='frax'")
        if frax_profile is not None:
            request["frax_profile"] = frax_profile
        else:
            request.pop("frax_profile", None)
        if hand_retarget_mode is not None:
            request["hand_retarget_mode"] = hand_retarget_mode
        else:
            request.pop("hand_retarget_mode", None)
        if not use_refined:
            request.pop("use_refined_object_poses", None)
        if window_repair:
            request["window_repair"] = True
        else:
            request.pop("window_repair", None)
        if "source" in request:
            try:
                request["source"] = str(_resolve_batch_source(request.get("source")))
            except ValueError as err:
                raise HTTPException(status_code=400, detail=str(err)) from err
            request["profile"] = _normalise_batch_profile(request.get("profile"))
            request.pop("entries", None)
        job = _schedule_job("batch", request, _run_batch_job, args=(request,))
        return {"job_id": job.id}

    # ----------------------------------------------------------------- export

    @app.get("/api/export/{export_token}")
    def export(
        export_token: str,
        fps: float | None = None,
        fmt: str = "csv",
        csv_header: bool = True,
        t_start: float | None = None,
        t_end: float | None = None,
        use_refined_object_poses: bool | None = None,
    ):
        rec = state.motions.get(f"export::{export_token}")
        if rec is None:
            raise HTTPException(status_code=404, detail="unknown export token")
        if "path" in rec:
            path = Path(rec["path"])
            suffix = path.suffix.lower()
            media = (
                "application/zip"
                if suffix == ".zip"
                else ("text/csv" if suffix == ".csv" else "application/octet-stream")
            )
            return FileResponse(path, filename=path.name, media_type=media)
        if use_refined_object_poses and rec.get("backend") != "frax":
            raise HTTPException(
                status_code=422,
                detail="use_refined_object_poses requires backend='frax'",
            )

        ret = rec["retargeted"]
        stem = rec["stem"]
        fmt = (fmt or "csv").lower()
        state.export_root.mkdir(parents=True, exist_ok=True)
        dl_dir = Path(tempfile.mkdtemp(prefix=f"dl-{export_token}-", dir=state.export_root))
        try:
            t0 = _parse_optional_time(t_start, name="t_start")
            t1 = _parse_optional_time(t_end, name="t_end")
            # The robot may have been unloaded/swapped since this clip was
            # retargeted (``/api/robot`` unload pops ``state.robots``).  A bare
            # ``state.robots[name]`` here used to raise KeyError *outside* this
            # try block → unhandled 500.  Reload the preset on demand; pkl
            # export does not need the model at all, so tolerate its absence.
            model = state.robots.get(rec["robot"])
            if model is None:
                try:
                    from hhtools.robot.loader import load_robot
                    from hhtools.robot.registry import get as _get_preset

                    model = load_robot(_get_preset(rec["robot"]), compile_mjcf=False)
                    state.robots[rec["robot"]] = model
                except Exception as load_err:  # noqa: BLE001
                    if fmt not in ("pkl", "npz"):
                        raise RuntimeError(
                            f"robot '{rec['robot']}' is no longer loaded and "
                            f"could not be reloaded for CSV export: {load_err}"
                        ) from load_err
                    model = None  # pkl/npz branches do not require the robot model
            if rec.get("r2r"):
                src_name = rec.get("source_robot")
                src_model = state.robots.get(src_name) if src_name else None
                if src_model is None and src_name:
                    from hhtools.robot.loader import load_robot
                    from hhtools.robot.registry import get as _get_preset

                    src_model = load_robot(_get_preset(src_name), compile_mjcf=False)
                    state.robots[src_name] = src_model
                calib = None
                if src_name and model is not None:
                    from hhtools.retarget import robot_to_robot as r2r

                    calib = r2r.load_r2r_calibration(
                        model.preset.urdf_path.parent,
                        src_name,
                        target_robot=model.preset.name,
                    )
                if src_model is None or not calib:
                    raise RuntimeError("R2R export needs source robot loaded and calibration saved")
                eff_refined = (
                    bool(rec.get("use_refined_object_poses", False))
                    if use_refined_object_poses is None
                    else bool(use_refined_object_poses)
                )
                path = _write_r2r_export(
                    ret,
                    model,
                    rec["source_motion"],
                    dl_dir,
                    source_model=src_model,
                    calibrated_joint_q=calib,
                    entry=rec.get("r2r_entry")
                    or {
                        "source_path": rec.get("source_path"),
                        "stem": stem,
                        "has_scene": rec.get("has_scene"),
                    },
                    stem=stem,
                    fps=fps,
                    fmt=fmt,
                    csv_header=_parse_csv_header(csv_header),
                    yellow_foot_z=rec.get("yellow_foot_z"),
                    t_start=t0,
                    t_end=t1,
                    use_refined_object_poses=eff_refined,
                )
            else:
                eff_refined = (
                    bool(rec.get("use_refined_object_poses", False))
                    if use_refined_object_poses is None
                    else bool(use_refined_object_poses)
                )
                path = _write_export(
                    ret,
                    model,
                    rec["source_motion"],
                    dl_dir,
                    stem=stem,
                    fps=fps,
                    fmt=fmt,
                    backend=rec["backend"],
                    csv_header=_parse_csv_header(csv_header),
                    source_path=rec.get("source_path"),
                    yellow_foot_z=rec.get("yellow_foot_z"),
                    t_start=t0,
                    t_end=t1,
                    use_refined_object_poses=eff_refined,
                )
        except HTTPException:
            shutil.rmtree(dl_dir, ignore_errors=True)
            raise
        except Exception as err:  # noqa: BLE001
            shutil.rmtree(dl_dir, ignore_errors=True)
            raise HTTPException(status_code=400, detail=f"export failed: {err}") from err
        if path.suffix == ".zip":
            return _TempDirFileResponse(
                path,
                filename=f"{stem}_export.zip",
                media_type="application/zip",
                cleanup_dir=dl_dir,
            )
        media_type = "text/csv" if path.suffix.lower() == ".csv" else "application/octet-stream"
        return _TempDirFileResponse(
            path,
            filename=path.name,
            media_type=media_type,
            cleanup_dir=dl_dir,
        )

    return BatchRouteOperations(run_batch_job=_run_batch_job)
