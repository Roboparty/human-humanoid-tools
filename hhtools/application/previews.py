"""Preview payload helpers used by the Web application factory."""

from __future__ import annotations

import logging
import uuid
from pathlib import Path
from typing import Any

_log = logging.getLogger(__name__)


def _compute_r2r_scaled_preview(
    source_model,
    target_model,
    motion,
    calibrated_joint_q,
) -> dict:
    """Yellow scaled skeleton for R2R - uniform source-to-target scale."""
    from hhtools.analysis.scaled_preview import (
        _uniform_scaled_preview_fallback,
        resolve_scaled_overlay_z_correction,
    )
    from hhtools.retarget import robot_to_robot as r2r
    from hhtools.retarget.calibration.calibration import uniform_overlay_scale_for_motion
    from hhtools.retarget.newton_basic.scaler import HumanToRobotScaler

    cfg, ref = r2r._build_scaler_config(source_model, target_model, calibrated_joint_q)
    human_height = float(ref.height_m)
    ik_canons = (
        frozenset(target_model.preset.ik_map.keys()) if target_model.preset.ik_map else frozenset()
    )
    scaler = HumanToRobotScaler(motion.hierarchy, cfg, human_height=human_height)
    ratio = float(
        uniform_overlay_scale_for_motion(
            cfg,
            human_height,
            motion,
            ik_map_keys=ik_canons,
        )
    )
    z_correction = resolve_scaled_overlay_z_correction(motion, scaler, ratio)
    # Keep R2R ankles at their source mesh-sole-relative height.
    return _uniform_scaled_preview_fallback(
        motion,
        cfg,
        human_height,
        ik_canons,
        z_correction=z_correction,
    )


def _anchor_scaled_preview_to_ik_root(
    scaled_preview: dict,
    retargeted,
    motion,
) -> dict:
    """Translate the yellow overlay so its hips follow the Newton IK root in XY.

    The overlay scales source XY about the world origin, but the Newton
    scaler keeps the root at its frame-0 position and scales only the root
    displacement (by ``trajectory_scale``).  Clips whose root does not start
    at the origin (R2R sources, rigs whose bone 0 is not the pelvis) then
    draw the overlay away from the robot.  A per-frame XY translation onto
    the recorded hips target keeps the overlay pose unchanged.

    Interaction-scene clips keep the origin anchor so the overlay stays
    co-aligned with the uniformly scaled terrain / props.
    """
    import numpy as np

    from hhtools.analysis.result_diagnostics import _canonical_name_to_index
    from hhtools.core.anatomy import motion_has_interaction_scene

    trace = getattr(retargeted, "ik_targets", None)
    if trace is None or motion_has_interaction_scene(motion):
        return scaled_preview
    canonical = tuple(trace.canonical_names)
    root_column = next(
        (canonical.index(name) for name in ("hips", "pelvis") if name in canonical),
        None,
    )
    bone_names = [str(name) for name in scaled_preview.get("bone_names") or []]
    bone_index = _canonical_name_to_index(bone_names)
    # Rigs the alias table cannot classify still name their root plainly.
    for index, name in enumerate(bone_names):
        bone_index.setdefault(name.lower(), index)
    root_bone = next(
        (bone_index[name] for name in ("hips", "pelvis") if name in bone_index),
        None,
    )
    positions = np.asarray(scaled_preview.get("positions") or [], dtype=np.float32)
    if root_column is None or root_bone is None or positions.ndim != 3:
        return scaled_preview

    targets = np.asarray(trace.positions, dtype=np.float32)
    frame_indices = scaled_preview.get("frame_indices") or list(range(positions.shape[0]))
    anchored = positions.copy()
    for row, frame_index in enumerate(frame_indices[: positions.shape[0]]):
        if not 0 <= int(frame_index) < targets.shape[0]:
            continue
        target_xy = targets[int(frame_index), root_column, :2]
        if np.all(np.isfinite(target_xy)):
            anchored[row, :, :2] += target_xy - positions[row, root_bone, :2]
    out = dict(scaled_preview)
    out["positions"] = np.round(anchored, 4).tolist()
    return out


def _align_scaled_preview_to_robot_playback(
    target_model,
    retargeted,
    scaled_preview: dict,
    trajectory: dict,
) -> dict:
    """Shift yellow overlay Z to the grounded robot sole at playback frame 0."""
    import numpy as np

    ret_meta = getattr(retargeted, "meta", None)
    if isinstance(ret_meta, dict) and (
        ret_meta.get("scene_solver")
        or ret_meta.get("terrain_grounded")
        or ret_meta.get("objects_grounded")
        or _extract_solver_scene_overrides(retargeted)[0] is not None
    ):
        # Solved interaction scenes share the solver's Z frame with terrain/props;
        # shifting only the skeleton overlay would separate contacts vertically.
        return scaled_preview

    from hhtools.io.scene_serialize import _scaled_overlay_foot_z
    from hhtools.robot.foot_geometry import quat_xyzw_to_rotmat, scene_min_mesh_z

    yellow_z = _scaled_overlay_foot_z(scaled_preview, 0)
    if yellow_z is None:
        return _ground_skeleton_preview(scaled_preview)

    frames = trajectory.get("frames") or []
    if not frames:
        return _ground_skeleton_preview(scaled_preview)

    idx = trajectory.get("frame_indices") or [0]
    f0 = int(idx[0]) if idx else 0
    root = np.asarray(retargeted.root_trajectory[f0], dtype=np.float64)
    mesh_lift = float(frames[0].get("mesh_z_lift") or 0.0)
    ret_dof_names = list(retargeted.dof_names)
    dof0 = np.asarray(retargeted.dof_trajectory[f0], dtype=np.float64)
    from hhtools.io.scene_serialize import _model_pose_lock

    cfg0 = {ret_dof_names[i]: float(dof0[i]) for i in range(len(ret_dof_names))}
    root_rot = quat_xyzw_to_rotmat(root[3:7])
    with _model_pose_lock(target_model):
        target_model.apply_configuration(cfg0)
        min_mesh_z = scene_min_mesh_z(target_model.trimesh_scene(), root_rot)
    robot_ref_z = float(root[2] + mesh_lift + min_mesh_z) if min_mesh_z is not None else 0.0

    dz = robot_ref_z - float(yellow_z)
    if abs(dz) < 1e-5:
        return scaled_preview

    positions = np.asarray(scaled_preview["positions"], dtype=np.float32).copy()
    positions[:, :, 2] += np.float32(dz)
    out = dict(scaled_preview)
    out["positions"] = np.round(positions, 4).tolist()
    return out


def _ground_skeleton_preview(payload: dict) -> dict:
    """Shift skeleton positions so the clip-wide lowest joint rests on z=0."""
    import numpy as np

    from hhtools.core.grounding import clip_floor_z_in_positions

    positions = np.asarray(payload.get("positions") or [], dtype=np.float32)
    if positions.size == 0:
        return payload
    z_ref = float(clip_floor_z_in_positions(positions))
    positions = positions.copy()
    positions[:, :, 2] -= np.float32(z_ref)
    out = dict(payload)
    out["positions"] = np.round(positions, 4).tolist()
    return out


def _compute_scaled_scene(
    model,
    robot_name: str,
    motion,
    reference: str,
    human_height: float,
    *,
    max_frames: int | None = None,
    retargeted=None,
    use_refined_object_poses: bool = False,
    frame_indices=None,
) -> dict | None:
    """Scale terrain and objects into the robot retarget frame."""
    import numpy as np

    if motion.terrain is None and not motion.objects:
        return None
    from hhtools.analysis.scaled_preview import (
        resolve_scaled_overlay_z_correction,
        resolve_web_scaler_config,
    )
    from hhtools.core.grounding import (
        human_source_floor_z_world,
        terrain_heightfield_z_offset_world,
    )
    from hhtools.core.scene import SceneObject
    from hhtools.io.scene_serialize import (
        _MAX_PLAYBACK_FRAMES,
        _downsample_indices,
        _serialize_object_meta,
        _serialize_terrain,
    )
    from hhtools.retarget.calibration.calibration import uniform_overlay_scale_for_motion
    from hhtools.retarget.newton_basic.scaler import HumanToRobotScaler

    try:
        scaler_cfg = resolve_web_scaler_config(
            model,
            motion,
            reference,
            float(human_height),
        )
    except ValueError:
        return None
    scaler = HumanToRobotScaler(
        motion.hierarchy,
        scaler_cfg,
        human_height=float(human_height),
    )
    from hhtools.robot.ik_map_policy import ik_map_canonicals_for_motion

    ik_canons = ik_map_canonicals_for_motion(
        model.preset.name,
        model.preset.ik_map,
        motion,
    )
    ret_meta = (getattr(retargeted, "meta", None) or {}) if retargeted is not None else {}
    solver_scale, solver_z_min = _extract_solver_scene_overrides(retargeted)
    if solver_scale is not None:
        ratio = solver_scale
    else:
        ratio = float(
            uniform_overlay_scale_for_motion(
                scaler_cfg,
                float(human_height),
                motion,
                ik_map_keys=ik_canons,
            )
        )

    z_min = solver_z_min if solver_z_min is not None else float(human_source_floor_z_world(motion))
    solver_z_terrain = (
        ret_meta.get("source_terrain_z_offset") if isinstance(ret_meta, dict) else None
    )
    if (
        isinstance(solver_z_terrain, (int, float))
        and not isinstance(solver_z_terrain, bool)
        and np.isfinite(float(solver_z_terrain))
    ):
        z_terrain = float(solver_z_terrain)
    else:
        z_terrain = float(terrain_heightfield_z_offset_world(motion, z_min))
    z_correction = float(resolve_scaled_overlay_z_correction(motion, scaler, ratio))
    ret_frames = (
        int(getattr(retargeted, "num_frames", 0) or 0) if retargeted is not None else 0
    )
    scene_frames = ret_frames if ret_frames > 0 else int(motion.num_frames)
    if frame_indices is not None and len(frame_indices) > 0 and scene_frames > 0:
        idx = np.clip(np.asarray(frame_indices, dtype=np.int64), 0, scene_frames - 1)
    else:
        idx = _downsample_indices(
            scene_frames,
            _MAX_PLAYBACK_FRAMES if max_frames is None else max_frames,
            motion=motion,
        )

    fb_meta = ret_meta.get("object_feedback") if isinstance(ret_meta, dict) else None
    pose_track_pos = None
    pose_track_quat = None
    pose_track_source = "raw"
    if isinstance(fb_meta, dict):
        selected_d = None
        if use_refined_object_poses and isinstance(fb_meta.get("refined_object_poses"), dict):
            selected_d = fb_meta["refined_object_poses"]
            pose_track_source = "refined"
        elif isinstance(fb_meta.get("raw_object_poses"), dict):
            selected_d = fb_meta["raw_object_poses"]
            pose_track_source = "raw"
        if isinstance(selected_d, dict) and "positions" in selected_d:
            pose_track_pos = np.asarray(selected_d["positions"], dtype=np.float32)
            if "quaternions_xyzw" in selected_d:
                pose_track_quat = np.asarray(selected_d["quaternions_xyzw"], dtype=np.float32)

    payload: dict = {
        "scale_ratio": round(ratio, 5),
        "objects": [],
        "terrain": None,
        "object_poses_source": "raw",
    }
    for i, ob in enumerate(motion.objects):
        op = ob.positions.astype(np.float32, copy=True)
        op[:, 2] -= z_min
        op *= ratio
        if abs(z_correction) > 1e-6:
            op[:, 2] += np.float32(z_correction)
        oq = ob.quaternions.astype(np.float32, copy=True)
        # Hold-extend any nonempty short / single-pose track onto ``scene_frames``
        # before selecting raw or refined poses so ``_serialize_object_meta``
        # never raises IndexError on static props.
        if scene_frames > 0 and op.shape[0] > 0 and op.shape[0] != scene_frames:
            align_i = np.minimum(np.arange(scene_frames), op.shape[0] - 1)
            op = op[align_i].copy()
        if scene_frames > 0 and oq.shape[0] > 0 and oq.shape[0] != scene_frames:
            align_q = np.minimum(np.arange(scene_frames), oq.shape[0] - 1)
            oq = oq[align_q].copy()
        obj_source = "raw"
        if (
            pose_track_pos is not None
            and pose_track_pos.ndim == 3
            and i < pose_track_pos.shape[1]
            and pose_track_pos.shape[0] > 0
            and scene_frames > 0
        ):
            src_pos = pose_track_pos[:, i]
            if src_pos.shape[0] >= scene_frames:
                op = src_pos[:scene_frames].astype(np.float32, copy=True)
            else:
                align_p = np.minimum(np.arange(scene_frames), src_pos.shape[0] - 1)
                op = src_pos[align_p].astype(np.float32, copy=True)
            if (
                pose_track_quat is not None
                and pose_track_quat.ndim == 3
                and pose_track_quat.shape[:2] == pose_track_pos.shape[:2]
            ):
                src_q = pose_track_quat[:, i]
                if src_q.shape[0] >= scene_frames:
                    oq = src_q[:scene_frames].astype(np.float32, copy=True)
                else:
                    align_q = np.minimum(np.arange(scene_frames), src_q.shape[0] - 1)
                    oq = src_q[align_q].astype(np.float32, copy=True)
            obj_source = pose_track_source
            if obj_source == "refined":
                payload["object_poses_source"] = "refined"
        scaled_ob = SceneObject(
            name=f"scaled_{ob.name}",
            positions=op,
            quaternions=oq,
            extents=ob.extents * ratio,
            mesh_path=ob.mesh_path,
            scale=ob.scale * ratio,
            opacity=ob.opacity,
            color=ob.color,
        )
        meta = _serialize_object_meta(scaled_ob, idx)
        meta["source_index"] = i
        meta["source_scale"] = float(ob.scale)
        meta["object_poses_source"] = obj_source
        payload["objects"].append(meta)

    if motion.terrain is not None:
        hf_robot = motion.terrain.scaled(ratio, z_offset=z_terrain)
        if abs(z_correction) > 1e-6:
            hf_robot = hf_robot.shifted(dz=z_correction)
        if (
            retargeted is None
            and isinstance(motion.meta, dict)
            and motion.meta.get("dataset") == "parc_ms"
        ):
            from hhtools.io.parc_ms_skeleton import PARC_MS_FOOT_CONTACT_OFFSET_M

            hf_robot = hf_robot.shifted(
                dz=float(PARC_MS_FOOT_CONTACT_OFFSET_M) * ratio,
            )
        payload["terrain"] = _serialize_terrain(hf_robot)
    return payload


def _extract_solver_scene_overrides(retargeted: Any) -> tuple[float | None, float | None]:
    """Return ``(smpl_scale, source_z_min)`` from ``retargeted.meta`` when valid."""
    import numpy as np

    ret_meta = (getattr(retargeted, "meta", None) or {}) if retargeted is not None else {}
    if not isinstance(ret_meta, dict):
        return None, None
    raw_scale = ret_meta.get("smpl_scale")
    scale: float | None = None
    if (
        isinstance(raw_scale, (int, float))
        and not isinstance(raw_scale, bool)
        and np.isfinite(float(raw_scale))
        and float(raw_scale) > 0.0
    ):
        scale = float(raw_scale)
    raw_z = ret_meta.get("source_z_min")
    z_min: float | None = None
    if (
        isinstance(raw_z, (int, float))
        and not isinstance(raw_z, bool)
        and np.isfinite(float(raw_z))
    ):
        z_min = float(raw_z)
    return scale, z_min


def _compute_scaled_preview(
    model,
    robot_name: str,
    motion,
    reference: str,
    human_height: float,
    *,
    max_frames: int = 0,
    retargeted: Any = None,
    frame_indices: Any = None,
) -> dict:
    """Dense uniform scaled skeleton for the browser."""
    from hhtools.analysis.scaled_preview import compute_web_scaled_preview

    scale_override, z_min_override = _extract_solver_scene_overrides(retargeted)
    return compute_web_scaled_preview(
        model,
        motion,
        reference,
        human_height,
        max_frames=max_frames,
        scale_override=scale_override,
        z_min_override=z_min_override,
        frame_indices=frame_indices,
    )


def _build_h2r_result_preview_bundle(
    model: Any,
    robot_id: str,
    motion: Any,
    reference: str,
    human_height: float,
    retargeted: Any,
    *,
    max_frames: int | None = None,
    use_refined_object_poses: bool = False,
) -> tuple[dict, dict, dict, dict | None]:
    """Build synchronized ``(trajectory, scaled_preview, diagnostics, scaled_scene)``."""
    from hhtools.analysis.result_diagnostics import build_result_diagnostics
    from hhtools.io.scene_serialize import (
        _MAX_PLAYBACK_FRAMES,
        _downsample_indices,
        serialize_robot_trajectory,
    )
    from hhtools.robot.kinematics import effective_ik_map

    cap = _MAX_PLAYBACK_FRAMES if max_frames is None else int(max_frames)
    ret_n = int(
        getattr(retargeted, "num_frames", 0)
        or len(getattr(retargeted, "root_trajectory", ()))
    )
    shared_indices = _downsample_indices(ret_n, cap).tolist() if ret_n > 0 else None
    scaled = _anchor_scaled_preview_to_ik_root(
        _compute_scaled_preview(
            model,
            robot_id,
            motion,
            reference,
            human_height,
            max_frames=cap,
            retargeted=retargeted,
            frame_indices=shared_indices,
        ),
        retargeted,
        motion,
    )
    trajectory = serialize_robot_trajectory(
        model,
        retargeted,
        scaled_preview=scaled,
        max_frames=cap,
    )
    scaled = _align_scaled_preview_to_robot_playback(
        model,
        retargeted,
        scaled,
        trajectory,
    )
    if "duration" in trajectory:
        scaled = {
            **scaled,
            "duration": trajectory["duration"],
            "framerate": trajectory.get("framerate", scaled.get("framerate")),
        }
        if "playback_duration" in trajectory:
            scaled["playback_duration"] = trajectory["playback_duration"]
    diagnostics = build_result_diagnostics(
        trajectory,
        scaled,
        ik_map=effective_ik_map(model.preset),
        feet=model.preset.feet,
        ik_targets=getattr(retargeted, "ik_targets", None),
    )
    scaled_scene = _compute_scaled_scene(
        model,
        robot_id,
        motion,
        reference,
        human_height,
        max_frames=cap,
        retargeted=retargeted,
        use_refined_object_poses=use_refined_object_poses,
        frame_indices=trajectory.get("frame_indices"),
    )
    return trajectory, scaled, diagnostics, scaled_scene


__all__ = [
    "_align_scaled_preview_to_robot_playback",
    "_anchor_scaled_preview_to_ik_root",
    "_build_h2r_result_preview_bundle",
    "_compute_r2r_scaled_preview",
    "_compute_scaled_preview",
    "_compute_scaled_scene",
    "_ground_skeleton_preview",
]


def _run_dataset_robot_preview_job(job: Any, body: dict[str, Any], state: Any) -> None:
    from hhtools.services.motion_progress import MotionLoadProgress

    try:
        source_path = Path(str(body["source_path"]))
        robot_name = body.get("robot") or None
        load_prog = MotionLoadProgress(job, base=0.05, span=0.9)
        job.message = "读取机器人轨迹…"
        result = _build_robot_export_playback(
            source_path,
            state,
            robot_name=str(robot_name) if robot_name else None,
            progress=load_prog,
        )
        job.result = result
        job.progress = 1.0
        job.message = "完成"
        job.mark_terminal("done")
    except Exception as err:  # noqa: BLE001
        _log.exception("dataset robot preview failed")
        job.error = str(err)
        job.mark_terminal("error")


def _ensure_robot_model(state: Any, robot_name: str | None):
    """Load a robot preset for FK preview (from CSV meta or G1 default)."""
    from hhtools.robot.loader import load_robot
    from hhtools.robot.registry import get as get_preset
    from hhtools.robot.registry import refresh

    refresh()
    candidates = [robot_name, "unitree_g1__g1_29dof", "unitree_g1"]
    for name in candidates:
        if not name:
            continue
        cached = state.robots.get(name)
        if cached is not None:
            return cached
        try:
            preset = get_preset(name)
            model = load_robot(preset, compile_mjcf=False)
            state.robots[preset.name] = model
            return model
        except Exception as err:  # noqa: BLE001
            _log.debug("robot preset %r unavailable: %s", name, err)
    raise ValueError("无法加载机器人模型以预览轨迹；请先在「机器人」面板加载对应机器人")


def _build_robot_export_playback(
    source_path: Path,
    state: Any,
    *,
    robot_name: str | None = None,
    progress: Any = None,
) -> dict[str, Any]:
    """Parse a robot export CSV and build mesh playback + optional scene payload."""
    from hhtools.io.r2r_scene import _parse_comment_meta, load_r2r_clip_scene
    from hhtools.io.scene_serialize import serialize_robot_trajectory
    from hhtools.retarget import robot_to_robot as r2r
    from hhtools.retarget.interaction_mesh.heightfield import obj_to_heightfield
    from hhtools.services.r2r_upload_resolve import detect_r2r_profile

    path = Path(source_path).resolve()
    clip_dir = path.parent
    inferred = str(_parse_comment_meta(path).get("robot") or "").strip()
    pick = robot_name or inferred or None
    model = _ensure_robot_model(state, pick)
    actual = model.preset.name

    cb = progress.as_callback() if progress is not None else None
    if cb is not None:
        cb(0.12, f"读取 {path.name}…")

    traj = r2r.load_source_trajectory(path, source_model=model)
    if cb is not None:
        cb(0.45, "生成机器人播放轨迹…")
    num_frames = int(traj.joint_q.shape[0])
    framerate = float(traj.framerate)
    prof = detect_r2r_profile(clip_dir)
    scaled_scene = load_r2r_clip_scene(
        clip_dir,
        profile=prof,
        robot_path=path,
        num_frames=num_frames,
        framerate=framerate,
        terrain_loader=obj_to_heightfield,
    )
    ret_play = r2r.trajectory_to_retargeted_motion(model, traj, name=path.stem)
    playback = serialize_robot_trajectory(
        model,
        ret_play,
        preserve_absolute_z=bool(scaled_scene and scaled_scene.get("terrain")),
    )

    preview_token = uuid.uuid4().hex[:10]
    state.dataset_previews[preview_token] = {
        "clip_dir": str(clip_dir),
        "source_path": str(path),
    }

    if cb is not None:
        cb(1.0, "就绪")

    return {
        "preview_token": preview_token,
        "trajectory": playback,
        "robot": actual,
        "inferred_robot": inferred or actual,
        "num_frames": num_frames,
        "framerate": framerate,
        "has_scene": bool(scaled_scene),
        "scaled_scene": scaled_scene,
        "name": path.stem,
    }


def _load_robot_export_for_web(
    source_path: Path,
    state: Any,
    *,
    progress: Any = None,
):
    """FK a retarget robot CSV export into a :class:`Motion` for 3D preview."""
    from hhtools.io.r2r_scene import (
        _parse_comment_meta,
        attach_r2r_clip_scene_to_motion,
    )
    from hhtools.retarget import robot_to_robot as r2r
    from hhtools.retarget.interaction_mesh.heightfield import obj_to_heightfield
    from hhtools.services.r2r_upload_resolve import detect_r2r_profile

    path = Path(source_path).resolve()
    clip_dir = path.parent
    cb = progress.as_callback() if progress is not None else None
    if cb is not None:
        cb(0.05, f"读取机器人轨迹 {path.name}…")

    robot_name = str(_parse_comment_meta(path).get("robot") or "").strip()
    model = _ensure_robot_model(state, robot_name or None)
    traj = r2r.load_source_trajectory(path, source_model=model)

    def _fk_progress(done: int, total: int) -> None:
        if cb is not None:
            cb(0.15 + 0.55 * (done / max(1, total)), f"正运动学 {done}/{total}")

    motion = r2r.source_trajectory_to_motion(
        model,
        traj.joint_q,
        traj.dof_names,
        framerate=traj.framerate,
        name=path.stem,
        progress_callback=_fk_progress if cb is not None else None,
    )

    prof = detect_r2r_profile(clip_dir)
    try:
        motion = attach_r2r_clip_scene_to_motion(
            motion,
            clip_dir,
            profile=prof,
            robot_path=path,
            terrain_loader=obj_to_heightfield,
        )
    except Exception as err:  # noqa: BLE001 - scene is optional for preview
        _log.warning("robot export scene attach skipped for %s: %s", path, err)

    if cb is not None:
        cb(1.0, "机器人轨迹就绪")
    return motion
