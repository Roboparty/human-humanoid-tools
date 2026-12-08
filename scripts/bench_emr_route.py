#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""Reproducible A/B benchmark runner for the EMR-in-hhtools development route.

Runs one or two FRAX configurations (``baseline`` vs optional ``candidate``)
across a matrix of robots and motion clips, evaluates every trajectory with the
geometry-independent :mod:`hhtools.analysis.emr_eval` suite, and writes paired
Markdown and JSON reports (median, p95, worst-N regressions, Pareto gate).

Example::

    uv run python scripts/bench_emr_route.py \\
        --robots rp1,issue15_unitree_h2 \\
        --clips path/to/lafan-dance-300frames.npz \\
        --baseline legacy \\
        --candidate phase1 \\
        --out-md /tmp/emr_ab.md --out-json /tmp/emr_ab.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from hhtools.analysis.emr_eval import (
    EMREvalResult,
    ParetoGateResult,
    check_pareto_gate,
    evaluate_retargeted_motion,
    summarize_ab_comparison,
)


def _preset_frax_overrides(label: str) -> dict[str, Any]:
    """Resolve a benchmark label to ``FraxConfig`` keyword overrides."""
    low = label.strip().lower()
    if low == "legacy":
        return {"profile": "legacy"}
    if low in ("phase1", "proxies", "emr-phase1"):
        return {
            "profile": "emr",
            "steps_per_frame": 1,
            "arm_frames": False,
            "stance_contact": False,
            "no_slip_weight": 0.0,
            "plant_weight": 0.0,
            "root_smooth_weight": 0.0,
            "sca_smooth_weight": 0.0,
            "accel_weight": 0.0,
            "scale_normalize_weights": False,
        }
    if low in ("phase2", "phase3", "emr-phase2", "emr-phase3", "emr"):
        return {"profile": "emr"}
    try:
        parsed = json.loads(label)
    except json.JSONDecodeError as err:
        raise ValueError(
            f"unknown benchmark profile {label!r} "
            "(expected legacy, phase1, phase2, emr, or JSON object)"
        ) from err
    if not isinstance(parsed, dict):
        raise ValueError("JSON profile override must be an object")
    return parsed


def _preset_scene_config(
    label: str,
    *,
    scene_overrides: dict[str, Any] | None = None,
    object_convex_parts: str = "auto",
):
    """Resolve a benchmark profile label into a ``FraxSceneConfig``."""
    from hhtools.retarget.frax_backend.scene_pipeline import FraxSceneConfig

    low = label.strip().lower()
    if low == "legacy":
        prof = "legacy"
    elif low in ("phase2", "phase3", "emr-phase2", "emr-phase3", "emr"):
        prof = "emr"
    elif low in ("phase1", "proxies", "emr-phase1"):
        prof = "legacy"
    else:
        parsed = _preset_frax_overrides(label)
        prof = str(parsed.get("profile", "legacy")).strip().lower()
        if prof not in ("legacy", "emr"):
            prof = "legacy"
    overrides: dict[str, Any] = dict(scene_overrides or {})
    mode = str(object_convex_parts or "auto").strip().lower()
    if mode == "true":
        overrides["object_convex_parts"] = True
    elif mode == "false":
        overrides["object_convex_parts"] = False
    elif mode != "auto":
        raise ValueError(f"--object-convex-parts must be auto|true|false, got {mode!r}")
    return FraxSceneConfig.from_profile(prof, **overrides)


def _parse_r2r_pairs(raw: str | None) -> list[tuple[str, str]]:
    """Parse comma-separated ``src:tgt`` R2R robot pairs."""
    if not raw or not raw.strip():
        return []
    pairs: list[tuple[str, str]] = []
    for token in raw.split(","):
        item = token.strip()
        if not item:
            continue
        if ":" not in item:
            raise ValueError(f"invalid --r2r-pairs entry {item!r} (expected 'src:tgt')")
        src, tgt = (part.strip() for part in item.split(":", 1))
        if not src or not tgt:
            raise ValueError(f"invalid --r2r-pairs entry {item!r} (expected 'src:tgt')")
        pairs.append((src, tgt))
    return pairs


def _extract_scene_telemetry(
    result: Any,
    *,
    robot_name: str,
    clip_name: str,
) -> dict[str, Any] | None:
    """Extract structured terrain/HOI telemetry from a ``FraxScenePipeline`` result."""
    meta = getattr(result, "meta", None)
    if not isinstance(meta, dict) or meta.get("scene_solver") != "frax":
        return None
    frax_m = meta.get("frax") if isinstance(meta.get("frax"), dict) else {}
    smoother = frax_m.get("smoother") if isinstance(frax_m.get("smoother"), dict) else None
    fb = meta.get("object_feedback") if isinstance(meta.get("object_feedback"), dict) else None
    fb_diag = fb.get("diagnostics") if isinstance(fb, dict) else None

    def _mm(val: Any) -> float | None:
        if val is None:
            return None
        try:
            fval = float(val)
        except (TypeError, ValueError):
            return None
        return round(fval * 1000.0, 2) if math.isfinite(fval) else None

    return {
        "robot_name": robot_name,
        "clip_name": clip_name,
        "profile": frax_m.get("profile"),
        "alignment_mean_mm": _mm(meta.get("alignment_mean_m")),
        "alignment_wrist_mm": _mm(meta.get("alignment_wrist_m")),
        "alignment_ankle_mm": _mm(meta.get("alignment_ankle_m")),
        "terrain_min_gap_mm": _mm(meta.get("terrain_signed_min_gap"))
        if meta.get("terrain_grounded")
        else None,
        "object_min_gap_mm": _mm(meta.get("object_signed_min_gap"))
        if meta.get("objects_grounded")
        else None,
        "qp_converged_ratio": frax_m.get("qp_converged_ratio"),
        "object_modes": list(frax_m.get("object_modes") or []),
        "object_sdf_build_s": frax_m.get("object_sdf_build_s"),
        "smoother_viol_before": smoother.get("violated_frames_before") if smoother else None,
        "smoother_viol_after": smoother.get("violated_frames_after") if smoother else None,
        "smoother_windows": smoother.get("windows_projected") if smoother else None,
        "object_feedback_active": bool(
            isinstance(fb, dict) and isinstance(fb.get("refined_object_poses"), dict)
        ),
        "object_feedback_max_pos_mm": (
            _mm(fb_diag.get("max_pos_correction_m")) if isinstance(fb_diag, dict) else None
        ),
    }


def _infer_calibration_reference(motion, requested: str = "auto") -> str:
    """Resolve an explicit calibration reference or infer one from ``motion``."""
    from hhtools.cli.retarget import _bvh_dialect_reference, _calibration_reference_for_motion
    from hhtools.io.bvh_detect import infer_bvh_dataset_from_joints

    req = str(requested or "auto").strip().lower()
    if req != "auto":
        return _calibration_reference_for_motion(motion, req)
    fmt = str(getattr(motion, "source_format", "") or "").lower()
    meta = getattr(motion, "meta", {}) or {}
    dataset = str(meta.get("dataset") or "").lower()
    if fmt == "smplx" or "smplx" in dataset:
        resolved = "smplx"
    elif fmt in ("smpl", "smplh") or dataset in ("amass", "omomo"):
        resolved = "smpl"
    elif fmt == "glb":
        resolved = "glb"
    elif dataset == "gvhmr":
        resolved = "gvhmr"
    elif (
        fmt == "bvh"
        or dataset in ("lafan", "lafan1", "soma", "omnicontact", "xsens", "mocap")
        or infer_bvh_dataset_from_joints(motion.hierarchy.bone_names)
    ):
        resolved = _bvh_dialect_reference(motion)
    else:
        resolved = "smpl"
    return resolved


def _load_clip(path: Path, max_frames: int | None, reference: str = "auto"):
    from hhtools.cli.retarget import _load_input_motion, _load_motion_any
    from hhtools.io.base import load_motion

    if max_frames is not None and int(max_frames) <= 0:
        raise ValueError(f"--max-frames must be a positive integer, got {max_frames!r}")
    try:
        motion = _load_motion_any(path)
    except Exception:
        suf = path.suffix.lower()
        if suf == ".npz":
            motion = _load_input_motion(path)
        elif suf == ".npy":
            from hhtools.io.mimic_detect import sniff_npy_dataset

            ds = sniff_npy_dataset(path)
            if ds == "motion_x":
                from hhtools.io.datasets.motion_x import MotionXAdapter

                motion = MotionXAdapter(root=path.parent).load_motion(path.name)
            elif ds == "phuma":
                from hhtools.io.datasets.phuma import PhumaAdapter

                motion = PhumaAdapter(root=path.parent).load_motion(path.name)
            else:
                raise
        else:
            motion = load_motion(path)
    if max_frames is not None and motion.num_frames > max_frames:
        motion.positions = motion.positions[:max_frames]
        motion.quaternions = motion.quaternions[:max_frames]
        for obj in getattr(motion, "objects", ()) or ():
            obj.positions = obj.positions[:max_frames]
            obj.quaternions = obj.quaternions[:max_frames]
    ref = _infer_calibration_reference(motion, reference)
    return motion, ref


def _git_fingerprint() -> dict[str, Any]:
    """Return pinned git revision and dirty status for benchmark provenance."""
    repo_dir = Path(__file__).resolve().parent.parent
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=repo_dir, text=True
        ).strip()
        full_sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo_dir, text=True
        ).strip()
        dirty = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain"], cwd=repo_dir, text=True
            ).strip()
        )
        return {"commit": sha, "commit_full": full_sha, "dirty": dirty}
    except Exception:  # noqa: BLE001
        return {"commit": "unknown", "commit_full": "unknown", "dirty": None}


def _resolve_robot_preset(robot_name: str, extra_robot_dirs: Sequence[Path] = ()):
    """Resolve a robot preset by registry name or by scanning ``extra_robot_dirs``."""
    from hhtools.robot.registry import get as get_preset
    from hhtools.robot.registry import preset_from_dir

    try:
        return get_preset(robot_name)
    except KeyError:
        pass
    for root in extra_robot_dirs:
        cand = root / robot_name
        if cand.is_dir() and (cand / "robot.yaml").is_file():
            return preset_from_dir(cand)
        if root.is_dir() and root.name == robot_name and (root / "robot.yaml").is_file():
            return preset_from_dir(root)
    raise KeyError(f"unknown robot preset {robot_name!r}")


def _run_one(
    robot_name: str,
    clip_path: Path,
    profile_label: str,
    *,
    max_frames: int | None,
    self_collision_stride: int,
    reference: str = "auto",
    raw_ik_targets=None,
    extra_robot_dirs: Sequence[Path] = (),
    scene_overrides: dict[str, Any] | None = None,
    object_convex_parts: str = "auto",
) -> tuple[EMREvalResult, Any, dict[str, Any], dict[str, Any] | None]:
    from hhtools.retarget.calibration import (
        RobotRetargetCalibration,
        load_calibration,
        resolve_preset_calibration_file,
    )
    from hhtools.retarget.frax_backend import FraxPipeline
    from hhtools.retarget.frax_backend.config import frax_config_for_preset
    from hhtools.retarget.frax_backend.scene_pipeline import FraxScenePipeline
    from hhtools.robot.loader import load_robot
    from hhtools.robot.retarget_profile import (
        build_feet_stabilizer_config,
        build_pipeline_config_for_preset,
        bundled_scaler_path,
        default_human_height,
        resolve_retarget_scaler_config,
    )

    preset = _resolve_robot_preset(robot_name, extra_robot_dirs)
    robot = load_robot(preset)
    motion, ref = _load_clip(clip_path, max_frames, reference=reference)
    human_height = default_human_height(preset, ref)
    cal_path = resolve_preset_calibration_file(preset, ref)
    calibration = load_calibration(cal_path) if cal_path is not None else None
    if calibration is None and bundled_scaler_path(preset, ref) is None:
        calibration = RobotRetargetCalibration(
            robot=preset.name,
            reference=ref,
            calibrated_joint_q=robot.zero_configuration(),
        )
    scaler_cfg = resolve_retarget_scaler_config(
        preset,
        ref,
        calibration=calibration,
        model=robot,
        motion=motion,
        human_height=human_height,
    )
    feet_cfg = build_feet_stabilizer_config(preset, ref)
    pipe_cfg = build_pipeline_config_for_preset(preset, ref, ik_iterations=24)
    overrides = _preset_frax_overrides(profile_label)
    frax_cfg = frax_config_for_preset(preset, **overrides)

    has_scene = bool(motion.terrain is not None or getattr(motion, "objects", None))
    if has_scene:
        from hhtools.retarget.newton_basic.scaler import HumanToRobotScaler

        scene_cfg = _preset_scene_config(
            profile_label,
            scene_overrides=scene_overrides,
            object_convex_parts=object_convex_parts,
        )
        scaler = HumanToRobotScaler(motion.hierarchy, scaler_cfg, human_height=human_height)
        pipe: Any = FraxScenePipeline(
            robot,
            scaler,
            frax_config=frax_cfg,
            scene_config=scene_cfg,
        )
    else:
        pipe = FraxPipeline(
            robot,
            scaler_config=scaler_cfg,
            feet_stabilizer_config=feet_cfg,
            pipeline_config=pipe_cfg,
            human_height=human_height,
            frax_config=frax_cfg,
        )

    # First run captures cold compile time; second timed run measures steady solve FPS.
    t0 = time.perf_counter()
    first = pipe.run(motion)
    cold_s = time.perf_counter() - t0
    compile_s = float(first.meta.get("frax", {}).get("compile_s", cold_s))

    t1 = time.perf_counter()
    result = pipe.run(motion)
    steady_s = float(result.meta.get("frax", {}).get("solve_s", time.perf_counter() - t1))

    ev = evaluate_retargeted_motion(
        robot,
        result,
        source_motion=motion,
        raw_ik_targets=raw_ik_targets if raw_ik_targets is not None else result.ik_targets,
        compile_s=compile_s,
        solve_s=steady_s,
        self_collision_stride=self_collision_stride,
    )
    cfg_dict = {
        f.name: getattr(frax_cfg, f.name)
        for f in dataclasses.fields(frax_cfg)
        if not f.name.startswith("_")
    }
    scene_tel = _extract_scene_telemetry(result, robot_name=robot_name, clip_name=ev.clip_name)
    return ev, result.ik_targets, cfg_dict, scene_tel


def _build_r2r_source_motion(
    src_robot_name: str,
    clip_path: Path,
    *,
    max_frames: int | None,
    reference: str,
    extra_robot_dirs: Sequence[Path],
):
    """Build a canonical source-robot Motion from a CSV trajectory or human clip."""
    from hhtools.retarget import robot_to_robot as r2r
    from hhtools.retarget.calibration import (
        RobotRetargetCalibration,
        load_calibration,
        resolve_preset_calibration_file,
    )
    from hhtools.retarget.frax_backend import FraxPipeline
    from hhtools.retarget.frax_backend.config import frax_config_for_preset
    from hhtools.robot.loader import load_robot
    from hhtools.robot.retarget_profile import (
        build_feet_stabilizer_config,
        build_pipeline_config_for_preset,
        bundled_scaler_path,
        default_human_height,
        resolve_retarget_scaler_config,
    )

    src_preset = _resolve_robot_preset(src_robot_name, extra_robot_dirs)
    src_robot = load_robot(src_preset)
    if clip_path.suffix.lower() == ".csv":
        traj = r2r.load_source_trajectory(clip_path, source_model=src_robot)
        if max_frames is not None and traj.joint_q.shape[0] > max_frames:
            traj = dataclasses.replace(traj, joint_q=traj.joint_q[:max_frames].copy())
        src_motion = r2r.source_trajectory_to_motion(
            src_robot,
            traj.joint_q,
            traj.dof_names,
            framerate=traj.framerate,
            name=clip_path.stem,
        )
        return src_robot, src_motion

    motion, ref = _load_clip(clip_path, max_frames, reference=reference)
    human_height = default_human_height(src_preset, ref)
    cal_path = resolve_preset_calibration_file(src_preset, ref)
    calibration = load_calibration(cal_path) if cal_path is not None else None
    if calibration is None and bundled_scaler_path(src_preset, ref) is None:
        calibration = RobotRetargetCalibration(
            robot=src_preset.name,
            reference=ref,
            calibrated_joint_q=src_robot.zero_configuration(),
        )
    scaler_cfg = resolve_retarget_scaler_config(
        src_preset,
        ref,
        calibration=calibration,
        model=src_robot,
        motion=motion,
        human_height=human_height,
    )
    pipe = FraxPipeline(
        src_robot,
        scaler_config=scaler_cfg,
        feet_stabilizer_config=build_feet_stabilizer_config(src_preset, ref),
        pipeline_config=build_pipeline_config_for_preset(src_preset, ref, ik_iterations=24),
        human_height=human_height,
        frax_config=frax_config_for_preset(src_preset, profile="legacy"),
    )
    src_ret = pipe.run(motion)
    src_motion = r2r.source_trajectory_to_motion(
        src_robot,
        src_ret.joint_q,
        src_ret.dof_names,
        framerate=float(src_ret.sample_rate),
        name=motion.name or clip_path.stem,
    )
    return src_robot, src_motion


def _run_one_r2r(
    src_robot: Any,
    src_motion: Any,
    tgt_robot_name: str,
    profile_label: str,
    *,
    self_collision_stride: int,
    raw_ik_targets=None,
    extra_robot_dirs: Sequence[Path] = (),
) -> tuple[EMREvalResult, Any, dict[str, Any]]:
    from hhtools.retarget import robot_to_robot as r2r
    from hhtools.retarget.frax_backend.config import frax_config_for_preset
    from hhtools.robot.loader import load_robot

    tgt_preset = _resolve_robot_preset(tgt_robot_name, extra_robot_dirs)
    tgt_robot = load_robot(tgt_preset)
    cal = (
        r2r.load_r2r_calibration(
            tgt_preset.urdf_path.parent,
            src_robot.preset.name,
            target_robot=tgt_preset.name,
        )
        if tgt_preset.urdf_path is not None
        else None
    )
    if not cal:
        cal = tgt_robot.zero_configuration()
    overrides = _preset_frax_overrides(profile_label)
    frax_cfg = frax_config_for_preset(tgt_preset, **overrides)

    t0 = time.perf_counter()
    first = r2r.retarget_robot_to_robot(
        src_robot,
        tgt_robot,
        calibrated_joint_q=cal,
        source_motion=src_motion,
        backend="frax",
        frax_config=frax_cfg,
    )
    cold_s = time.perf_counter() - t0
    compile_s = float(first.meta.get("frax", {}).get("compile_s", cold_s))

    t1 = time.perf_counter()
    result = r2r.retarget_robot_to_robot(
        src_robot,
        tgt_robot,
        calibrated_joint_q=cal,
        source_motion=src_motion,
        backend="frax",
        frax_config=frax_cfg,
    )
    steady_s = float(result.meta.get("frax", {}).get("solve_s", time.perf_counter() - t1))

    ev = evaluate_retargeted_motion(
        tgt_robot,
        result,
        source_motion=src_motion,
        raw_ik_targets=raw_ik_targets if raw_ik_targets is not None else result.ik_targets,
        compile_s=compile_s,
        solve_s=steady_s,
        self_collision_stride=self_collision_stride,
    )
    ev = dataclasses.replace(ev, robot_name=f"{src_robot.preset.name}->{tgt_preset.name}")
    cfg_dict = {
        f.name: getattr(frax_cfg, f.name)
        for f in dataclasses.fields(frax_cfg)
        if not f.name.startswith("_")
    }
    return ev, result.ik_targets, cfg_dict


def _format_markdown(
    baseline_label: str,
    baseline: Sequence[EMREvalResult],
    candidate_label: str | None = None,
    candidate: Sequence[EMREvalResult] | None = None,
    gate: ParetoGateResult | None = None,
    *,
    git_info: dict[str, Any] | None = None,
    resolved_configs: dict[str, dict[str, Any]] | None = None,
    scene_telemetry: dict[str, list[dict[str, Any]]] | None = None,
) -> str:
    title = (
        f"# EMR Route A/B Benchmark (`{baseline_label}` vs `{candidate_label}`)"
        if candidate_label
        else f"# EMR Route Baseline (`{baseline_label}`)"
    )
    lines: list[str] = [title, ""]
    if git_info:
        dirty_tag = " (dirty)" if git_info.get("dirty") else ""
        lines.append(f"- **Commit**: `{git_info.get('commit', 'unknown')}`{dirty_tag}")
    if resolved_configs:
        for cfg_label, per_robot in resolved_configs.items():
            sample_cfg = next(iter(per_robot.values()), None)
            if sample_cfg is not None:
                key_subset = {
                    k: sample_cfg[k]
                    for k in (
                        "profile",
                        "steps_per_frame",
                        "floor_mode",
                        "self_collision_mode",
                        "self_collision_rows",
                        "arm_frames",
                        "stance_contact",
                        "no_slip_weight",
                        "plant_weight",
                        "root_smooth_weight",
                        "sca_smooth_weight",
                        "accel_weight",
                        "scale_normalize_weights",
                    )
                    if k in sample_cfg
                }
                lines.append(f"- **Resolved `{cfg_label}` config**: `{json.dumps(key_subset)}`")
    if git_info or resolved_configs:
        lines.append("")

    def _table(label: str, rows: Sequence[EMREvalResult]) -> None:
        lines.append(f"## Per-Clip Results: `{label}`")
        lines.append("")
        lines.append(
            "| Robot | Clip | Frames | Floor@2mm | FloorMax(mm) | Self@10mm | SelfMax(mm) | "
            "Foot@2 | Float | Slide(mm) | MPJPE(mm) | gMPJPE(mm) | gMPJPE-Z(mm) | dZ*(mm) | "
            "Jerk | Compile(s) | SteadyFPS |"
        )
        lines.append(
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
        )
        for r in rows:
            mp = f"{r.mpjpe_mm:.1f}" if r.mpjpe_mm is not None else "N/A"
            gmp = f"{r.g_mpjpe_mm:.1f}" if r.g_mpjpe_mm is not None else "N/A"
            gmpz = f"{r.g_mpjpe_z_aligned_mm:.1f}" if r.g_mpjpe_z_aligned_mm is not None else "N/A"
            dzs = f"{r.g_mpjpe_z_shift_mm:+.1f}" if r.g_mpjpe_z_shift_mm is not None else "N/A"
            cs = f"{r.compile_s:.2f}" if r.compile_s is not None else "N/A"
            sfps = f"{r.steady_fps:.1f}" if r.steady_fps is not None else "N/A"
            lines.append(
                f"| {r.robot_name} | {r.clip_name} | {r.num_frames} | "
                f"{r.floor_pen_rate_2mm:.3f} | {r.floor_pen_max_mm:.2f} | "
                f"{r.self_pen_rate_10mm:.3f} | {r.self_pen_max_mm:.2f} | "
                f"{r.foot_contact_at_2cm:.3f} | {r.float_rate:.3f} | {r.foot_slide_mm:.2f} | "
                f"{mp} | {gmp} | {gmpz} | {dzs} | {r.joint_jerk:.1f} | {cs} | {sfps} |"
            )
        lines.append("")

    _table(baseline_label, baseline)
    if candidate_label and candidate:
        _table(candidate_label, candidate)
    if scene_telemetry and any(scene_telemetry.values()):
        lines.append("## Scene / HOI Solver Telemetry")
        lines.append("")
        lines.append(
            "| Profile | Robot | Clip | Align(mm) | Wrist(mm) | Ankle(mm) | "
            "TerrainGap(mm) | ObjGap(mm) | QPConv | ObjModes | Smoother(b->a) | FeedbackMax(mm) |"
        )
        lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---|---|---:|")
        for lbl, rows in scene_telemetry.items():
            for row in rows:
                tgap = (
                    f"{row['terrain_min_gap_mm']:.2f}"
                    if row.get("terrain_min_gap_mm") is not None
                    else "-"
                )
                ogap = (
                    f"{row['object_min_gap_mm']:.2f}"
                    if row.get("object_min_gap_mm") is not None
                    else "-"
                )
                align = (
                    f"{row['alignment_mean_mm']:.1f}"
                    if row.get("alignment_mean_mm") is not None
                    else "-"
                )
                wrist = (
                    f"{row['alignment_wrist_mm']:.1f}"
                    if row.get("alignment_wrist_mm") is not None
                    else "-"
                )
                ankle = (
                    f"{row['alignment_ankle_mm']:.1f}"
                    if row.get("alignment_ankle_mm") is not None
                    else "-"
                )
                qpc = (
                    f"{float(row['qp_converged_ratio']):.3f}"
                    if row.get("qp_converged_ratio") is not None
                    else "-"
                )
                modes = ",".join(str(m) for m in (row.get("object_modes") or ())) or "-"
                sm = (
                    f"{row['smoother_viol_before']}->{row['smoother_viol_after']}"
                    if row.get("smoother_viol_before") is not None
                    else "-"
                )
                fbm = (
                    f"{row['object_feedback_max_pos_mm']:.2f}"
                    if row.get("object_feedback_max_pos_mm") is not None
                    else "-"
                )
                lines.append(
                    f"| {lbl} | {row['robot_name']} | {row['clip_name']} | {align} | {wrist} | "
                    f"{ankle} | {tgap} | {ogap} | {qpc} | {modes} | {sm} | {fbm} |"
                )
        lines.append("")

    if candidate_label and candidate:
        summaries = summarize_ab_comparison(baseline, candidate)
        lines.append("## Paired A/B Summary (Median & p95)")
        lines.append("")
        lines.append(
            "| Metric | Base Med | Cand Med | Delta Med | Base p95 | Cand p95 | Delta p95 |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for s in summaries.values():
            lines.append(
                f"| `{s.metric}` | {s.baseline_median:.4g} | {s.candidate_median:.4g} | "
                f"{s.delta_median:+.4g} | {s.baseline_p95:.4g} | {s.candidate_p95:.4g} | "
                f"{s.delta_p95:+.4g} |"
            )
        lines.append("")
        lines.append("## Worst-3 Paired Regressions (per gated metric)")
        lines.append("")
        lines.append("| Metric | Worst-3 Pairs (delta) |")
        lines.append("|---|---|")
        for m in (
            "floor_pen_rate_2mm",
            "self_pen_rate_10mm",
            "foot_slide_mm",
            "mpjpe_mm",
            "g_mpjpe_mm",
            "g_mpjpe_z_aligned_mm",
            "joint_jerk",
            "steady_fps",
        ):
            s = summaries.get(m)
            if s is None or not s.worst_clips:
                continue
            desc = "; ".join(
                f"{label} ({bv:.4g}->{cv:.4g}, {delta:+.4g})"
                for label, bv, cv, delta in s.worst_clips[:3]
            )
            lines.append(f"| `{m}` | {desc} |")
        lines.append("")
        if gate is not None:
            status = "PASS" if gate.passed else "FAIL"
            lines.append(f"## Pareto Gate: **{status}**")
            lines.append("")
            if gate.hard_failures:
                lines.append("- **Hard failures**: " + "; ".join(gate.hard_failures))
            if gate.regressions:
                lines.append("- **Regressions**: " + "; ".join(gate.regressions))
            if gate.improvements:
                lines.append("- **Improvements**: " + "; ".join(gate.improvements))
            if gate.datum_adjusted_clips:
                lines.append(
                    "- **Underground-baseline datum-adjusted gMPJPE**: "
                    + "; ".join(gate.datum_adjusted_clips)
                )
            if gate.applied_rel_tols:
                tol_desc = ", ".join(
                    f"`{m}` rel={gate.applied_rel_tols[m]:.0%}"
                    f"/abs={gate.applied_abs_tols.get(m, 0.0):g}"
                    for m in sorted(gate.applied_rel_tols)
                )
                lines.append(f"- **Applied p95 tolerances**: {tol_desc}")
            lines.append("")

    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--robots",
        default="",
        help="Comma-separated robot preset names for H2R / scene benchmarks.",
    )
    parser.add_argument(
        "--r2r-pairs",
        default="",
        help="Optional comma-separated src:tgt robot pairs for cross-stature R2R benchmarks.",
    )
    parser.add_argument("--clips", required=True, nargs="+", help="Motion clip file path(s).")
    parser.add_argument("--baseline", default="legacy", help="Baseline profile label or JSON.")
    parser.add_argument("--candidate", default=None, help="Optional candidate profile or JSON.")
    parser.add_argument(
        "--object-convex-parts",
        default="auto",
        choices=("auto", "true", "false"),
        help="Override FraxSceneConfig.object_convex_parts on scene/HOI clips (default auto).",
    )
    parser.add_argument(
        "--scene-config-json",
        default=None,
        help="Optional JSON object of FraxSceneConfig overrides for candidate scene runs.",
    )
    parser.add_argument(
        "--reference",
        default="auto",
        help="Calibration reference (auto, smpl, smplx, lafan_bvh, soma_bvh, ...).",
    )
    parser.add_argument("--max-frames", type=int, default=None, help="Optional frame cap per clip.")
    parser.add_argument(
        "--sc-stride",
        type=int,
        default=2,
        help="Evaluate self-collision every N frames (default 2 for fast sweeps).",
    )
    parser.add_argument(
        "--steady-fps-rel-tol",
        type=float,
        default=0.50,
        help="Explicit relative p95 tolerance for steady_fps in check_pareto_gate (default 0.50).",
    )
    parser.add_argument(
        "--allow-underground-baseline-datum",
        action="store_true",
        help=(
            "Opt-in: for clips whose baseline sinks >5 mm underground, gate global tracking via "
            "Z-aligned gMPJPE plus a strict |dZ*| <= base_floor_pen + 5 mm cap."
        ),
    )
    parser.add_argument(
        "--extra-robots-dir",
        type=Path,
        action="append",
        default=[],
        help=(
            "Optional extra directory containing <robot>/robot.yaml presets "
            "(e.g. desktop/.builtin/robots)."
        ),
    )
    parser.add_argument(
        "--min-improvements",
        type=int,
        default=1,
        help=(
            "Minimum significant improvements required by check_pareto_gate "
            "(default 1; §2.3 default switch is 3)."
        ),
    )
    parser.add_argument(
        "--fail-on-gate",
        action="store_true",
        help="Return non-zero exit code when the Pareto gate fails.",
    )
    parser.add_argument("--out-md", type=Path, default=None, help="Write Markdown report here.")
    parser.add_argument("--out-json", type=Path, default=None, help="Write JSON report here.")
    args = parser.parse_args(argv)

    robots = [r.strip() for r in args.robots.split(",") if r.strip()]
    r2r_pairs = _parse_r2r_pairs(args.r2r_pairs)
    if not robots and not r2r_pairs:
        parser.error("provide at least one of --robots or --r2r-pairs")
    clips = [Path(c).expanduser().resolve() for c in args.clips]
    extra_dirs = [p.expanduser().resolve() for p in args.extra_robots_dir]
    cand_scene_overrides: dict[str, Any] | None = None
    if args.scene_config_json:
        parsed_scene = json.loads(args.scene_config_json)
        if not isinstance(parsed_scene, dict):
            parser.error("--scene-config-json must decode to a JSON object")
        cand_scene_overrides = parsed_scene
    git_info = _git_fingerprint()

    baseline_rows: list[EMREvalResult] = []
    candidate_rows: list[EMREvalResult] = []
    resolved_configs: dict[str, dict[str, Any]] = {args.baseline: {}}
    scene_telemetry: dict[str, list[dict[str, Any]]] = {args.baseline: []}
    if args.candidate:
        resolved_configs[args.candidate] = {}
        scene_telemetry[args.candidate] = []

    for rname in robots:
        for clip in clips:
            base_ev, base_raw_targets, base_cfg, base_tel = _run_one(
                rname,
                clip,
                args.baseline,
                max_frames=args.max_frames,
                self_collision_stride=args.sc_stride,
                reference=args.reference,
                extra_robot_dirs=extra_dirs,
                object_convex_parts=args.object_convex_parts,
            )
            baseline_rows.append(base_ev)
            resolved_configs[args.baseline][rname] = base_cfg
            if base_tel is not None:
                scene_telemetry[args.baseline].append(base_tel)
            if args.candidate:
                cand_ev, _, cand_cfg, cand_tel = _run_one(
                    rname,
                    clip,
                    args.candidate,
                    max_frames=args.max_frames,
                    self_collision_stride=args.sc_stride,
                    reference=args.reference,
                    raw_ik_targets=base_raw_targets,
                    extra_robot_dirs=extra_dirs,
                    scene_overrides=cand_scene_overrides,
                    object_convex_parts=args.object_convex_parts,
                )
                candidate_rows.append(cand_ev)
                resolved_configs[args.candidate][rname] = cand_cfg
                if cand_tel is not None:
                    scene_telemetry[args.candidate].append(cand_tel)

    for src_name, tgt_name in r2r_pairs:
        pair_key = f"{src_name}->{tgt_name}"
        for clip in clips:
            src_robot, src_motion = _build_r2r_source_motion(
                src_name,
                clip,
                max_frames=args.max_frames,
                reference=args.reference,
                extra_robot_dirs=extra_dirs,
            )
            base_ev, base_raw_targets, base_cfg = _run_one_r2r(
                src_robot,
                src_motion,
                tgt_name,
                args.baseline,
                self_collision_stride=args.sc_stride,
                extra_robot_dirs=extra_dirs,
            )
            baseline_rows.append(base_ev)
            resolved_configs[args.baseline][pair_key] = base_cfg
            if args.candidate:
                cand_ev, _, cand_cfg = _run_one_r2r(
                    src_robot,
                    src_motion,
                    tgt_name,
                    args.candidate,
                    self_collision_stride=args.sc_stride,
                    raw_ik_targets=base_raw_targets,
                    extra_robot_dirs=extra_dirs,
                )
                candidate_rows.append(cand_ev)
                resolved_configs[args.candidate][pair_key] = cand_cfg

    gate = (
        check_pareto_gate(
            baseline_rows,
            candidate_rows,
            p95_rel_tols={"steady_fps": float(args.steady_fps_rel_tol)},
            min_improvements=int(args.min_improvements),
            allow_underground_baseline_datum=bool(args.allow_underground_baseline_datum),
        )
        if candidate_rows
        else None
    )
    md = _format_markdown(
        args.baseline,
        baseline_rows,
        candidate_label=args.candidate,
        candidate=candidate_rows or None,
        gate=gate,
        git_info=git_info,
        resolved_configs=resolved_configs,
        scene_telemetry=scene_telemetry,
    )
    print(md)

    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md, encoding="utf-8")
    if args.out_json is not None:
        payload: dict[str, Any] = {
            "git": git_info,
            "resolved_configs": resolved_configs,
            "baseline_label": args.baseline,
            "baseline": [r.to_dict() for r in baseline_rows],
        }
        if any(scene_telemetry.values()):
            payload["scene_telemetry"] = scene_telemetry
        if args.candidate:
            payload["candidate_label"] = args.candidate
            payload["candidate"] = [r.to_dict() for r in candidate_rows]
        if gate is not None:
            payload["pareto_gate"] = {
                "passed": gate.passed,
                "hard_failures": list(gate.hard_failures),
                "regressions": list(gate.regressions),
                "improvements": list(gate.improvements),
                "datum_adjusted_clips": list(gate.datum_adjusted_clips),
                "applied_rel_tols": dict(gate.applied_rel_tols),
                "applied_abs_tols": dict(gate.applied_abs_tols),
                "worst_regressions": {
                    m: [
                        {"pair": label, "base": float(bv), "cand": float(cv), "delta": float(delta)}
                        for label, bv, cv, delta in s.worst_clips[:3]
                    ]
                    for m, s in gate.summaries.items()
                    if s.worst_clips
                },
            }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    if args.fail_on_gate and gate is not None and not gate.passed:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
