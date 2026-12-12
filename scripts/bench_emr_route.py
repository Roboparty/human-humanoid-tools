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
    resolved_profile: str | None = None,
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
        raw_prof = parsed.get("profile")
        if raw_prof is None and resolved_profile is not None:
            raw_prof = resolved_profile
        prof = str(raw_prof or "legacy").strip().lower()
        if prof not in ("legacy", "emr"):
            prof = "legacy"
    overrides: dict[str, Any] = dict(scene_overrides or {})
    if "profile" in overrides:
        override_prof = overrides.pop("profile")
        if not isinstance(override_prof, str) or not override_prof.strip():
            raise ValueError(
                f"scene override 'profile' must be a non-empty string, got {override_prof!r}"
            )
        prof = override_prof.strip().lower()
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
    role: str = "baseline",
    profile_label: str | None = None,
    qp_solve_s: float | None = None,
    route_solve_s: float | None = None,
) -> dict[str, Any] | None:
    """Extract structured terrain/HOI telemetry from a ``FraxScenePipeline`` result."""
    meta = getattr(result, "meta", None)
    if not isinstance(meta, dict) or meta.get("scene_solver") != "frax":
        return None
    frax_m = meta.get("frax") if isinstance(meta.get("frax"), dict) else {}
    smoother = frax_m.get("smoother") if isinstance(frax_m.get("smoother"), dict) else None
    fb = meta.get("object_feedback") if isinstance(meta.get("object_feedback"), dict) else None

    def _mm(val: Any) -> float | None:
        if val is None:
            return None
        try:
            fval = float(val)
        except (TypeError, ValueError):
            return None
        return round(fval * 1000.0, 2) if math.isfinite(fval) else None

    def _sec(val: Any) -> float | None:
        if val is None:
            return None
        try:
            fval = float(val)
        except (TypeError, ValueError):
            return None
        return round(fval, 4) if math.isfinite(fval) and fval >= 0.0 else None

    n_frames = int(getattr(result, "num_frames", 0) or 0)
    if n_frames <= 0:
        jq = getattr(result, "joint_q", None)
        if jq is not None and hasattr(jq, "shape") and len(jq.shape) >= 1:
            n_frames = int(jq.shape[0])
    eff_qp_s = _sec(qp_solve_s if qp_solve_s is not None else frax_m.get("solve_s"))
    eff_route_s = _sec(route_solve_s)
    qp_fps = round(n_frames / eff_qp_s, 1) if n_frames > 0 and eff_qp_s and eff_qp_s > 0 else None
    route_fps = (
        round(n_frames / eff_route_s, 1)
        if n_frames > 0 and eff_route_s and eff_route_s > 0
        else None
    )

    return {
        "role": role,
        "profile_label": profile_label or frax_m.get("profile") or role,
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
        "qp_solve_s": eff_qp_s,
        "route_solve_s": eff_route_s,
        "qp_fps": qp_fps,
        "route_fps": route_fps,
        "object_modes": list(frax_m.get("object_modes") or []),
        "object_sdf_build_s": frax_m.get("object_sdf_build_s"),
        "smoother_viol_before": smoother.get("violated_frames_before") if smoother else None,
        "smoother_viol_after": smoother.get("violated_frames_after") if smoother else None,
        "smoother_windows": smoother.get("projected_windows") if smoother else None,
        "object_feedback_active": bool(
            isinstance(fb, dict) and isinstance(fb.get("refined_object_poses"), dict)
        ),
        "object_feedback_max_pos_mm": (
            _mm(fb.get("max_pos_delta_m")) if isinstance(fb, dict) else None
        ),
    }


def _infer_calibration_reference(motion, requested: str = "auto") -> str:
    """Resolve an explicit calibration reference or infer one from ``motion``."""
    from hhtools.cli.retarget import _bvh_dialect_reference, _calibration_reference_for_motion
    from hhtools.io.bvh_detect import infer_bvh_dataset_from_joints
    from hhtools.io.dataset_naming import DATASET_DIR_TO_ADAPTER, normalize_dataset_dirname
    from hhtools.services.routing import DATASET_REFERENCE

    req = str(requested or "auto").strip().lower()
    if req != "auto":
        return _calibration_reference_for_motion(motion, req)
    fmt = str(getattr(motion, "source_format", "") or "").lower()
    meta = getattr(motion, "meta", {}) or {}
    dataset_raw = str(meta.get("dataset") or "").strip().lower()
    dataset = DATASET_DIR_TO_ADAPTER.get(normalize_dataset_dirname(dataset_raw), dataset_raw)
    resolved: str | None = None
    if dataset in DATASET_REFERENCE:
        mapped = DATASET_REFERENCE[dataset]
        if mapped.endswith("_bvh") or dataset in ("lafan", "soma", "omnicontact", "mocap"):
            resolved = _bvh_dialect_reference(motion)
        else:
            resolved = mapped
    elif "smplx" in fmt or "smplx" in dataset:
        resolved = "smplx"
    elif fmt in ("smpl", "smplh") or fmt.endswith("/smpl") or fmt.endswith("/smplh"):
        resolved = "smpl"
    elif fmt == "glb":
        resolved = "glb"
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
    from hhtools.io.mimic_detect import is_omomo_pkl, is_parc_ms_pkl, sniff_npy_dataset

    if max_frames is not None and int(max_frames) <= 0:
        raise ValueError(f"--max-frames must be a positive integer, got {max_frames!r}")
    suf = path.suffix.lower()
    if path.is_dir() or suf == ".bvh":
        # Dedicated OmniContact / BVH dispatch: never swallow scene-load errors into flat BVH.
        motion = _load_motion_any(path)
    elif suf == ".pkl":
        if is_omomo_pkl(path) or is_parc_ms_pkl(path):
            motion = _load_motion_any(path)
        else:
            motion = load_motion(path)
    elif suf == ".npy":
        ds = sniff_npy_dataset(path)
        if ds == "motion_x":
            from hhtools.io.datasets.motion_x import MotionXAdapter

            motion = MotionXAdapter(root=path.parent).load_motion(path.name)
        elif ds == "phuma":
            from hhtools.io.datasets.phuma import PhumaAdapter

            motion = PhumaAdapter(root=path.parent).load_motion(path.name)
        else:
            motion = _load_motion_any(path)
    elif suf == ".npz":
        motion = _load_input_motion(path)
    else:
        motion = load_motion(path)
    obj_errors = (getattr(motion, "meta", None) or {}).get("object_load_errors")
    if obj_errors:
        detail = (
            "; ".join(str(e) for e in obj_errors)
            if isinstance(obj_errors, (list, tuple))
            else str(obj_errors)
        )
        raise ValueError(f"failed to load object track(s) for {path}: {detail}")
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


def _unique_clip_labels(clips: Sequence[Path]) -> list[str]:
    """Assign a unique benchmark clip label per input path without stem collisions."""
    stems = [p.stem for p in clips]
    counts: dict[str, int] = {}
    for s in stems:
        counts[s] = counts.get(s, 0) + 1
    labels: list[str] = []
    seen: set[str] = set()
    for idx, path in enumerate(clips):
        if counts[path.stem] == 1:
            label = path.stem
        else:
            parts = [part for part in path.with_suffix("").parts if part not in ("", "/")]
            label = path.stem
            for depth in range(2, len(parts) + 1):
                cand = "/".join(parts[-depth:])
                # Check if this suffix is unique among colliding paths
                others = {
                    "/".join([pt for pt in o.with_suffix("").parts if pt not in ("", "/")][-depth:])
                    for j, o in enumerate(clips)
                    if j != idx and o.stem == path.stem
                }
                if cand not in others:
                    label = cand
                    break
            else:
                label = str(path)
        if label in seen:
            label = f"{label}#{idx}"
        seen.add(label)
        labels.append(label)
    return labels


def _run_one(
    robot_name: str,
    clip_path: Path,
    profile_label: str,
    *,
    role: str = "baseline",
    clip_label: str | None = None,
    max_frames: int | None,
    self_collision_stride: int,
    reference: str = "auto",
    raw_ik_targets=None,
    extra_robot_dirs: Sequence[Path] = (),
    scene_overrides: dict[str, Any] | None = None,
    object_convex_parts: str = "auto",
) -> tuple[EMREvalResult, Any, dict[str, Any], dict[str, Any] | None, dict[str, Any] | None]:
    from hhtools.core.coord import to_up_axis
    from hhtools.retarget.calibration import (
        RobotRetargetCalibration,
        load_calibration,
        resolve_preset_calibration_file,
    )
    from hhtools.retarget.frax_backend import FraxPipeline, motion_has_scene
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
    if getattr(motion, "up_axis", "Z") != "Z":
        motion = to_up_axis(motion, "Z")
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
    has_scene = motion_has_scene(motion)
    frax_cfg = frax_config_for_preset(preset, scene=has_scene, **overrides)

    scene_cfg_dict: dict[str, Any] | None = None
    if has_scene:
        from hhtools.retarget.interaction_mesh.config import InteractionMeshPipelineConfig
        from hhtools.retarget.newton_basic.scaler import HumanToRobotScaler

        scene_cfg = _preset_scene_config(
            profile_label,
            resolved_profile=getattr(frax_cfg, "profile", None),
            scene_overrides=scene_overrides,
            object_convex_parts=object_convex_parts,
        )
        scene_cfg_dict = {
            f.name: getattr(scene_cfg, f.name)
            for f in dataclasses.fields(scene_cfg)
            if not f.name.startswith("_")
        }
        # Mirror production H2R scene route (`hhtools/application/retarget.py`):
        # explicit InteractionMeshPipelineConfig() and from_calibration when available.
        front_cfg = InteractionMeshPipelineConfig()
        if cal_path is not None:
            pipe: Any = FraxScenePipeline.from_calibration(
                robot,
                motion,
                str(cal_path),
                human_height=human_height,
                front_config=front_cfg,
                frax_config=frax_cfg,
                scene_config=scene_cfg,
            )
        else:
            scaler = HumanToRobotScaler(motion.hierarchy, scaler_cfg, human_height=human_height)
            pipe = FraxScenePipeline(
                robot,
                scaler,
                front_config=front_cfg,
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
    route_wall_s = time.perf_counter() - t1
    qp_solve_raw = result.meta.get("frax", {}).get("solve_s")
    qp_solve_s = float(qp_solve_raw) if qp_solve_raw is not None else None
    # For scene routes, SteadyFPS must reflect the completed pipeline wall time
    # (including temporal smoothing and object feedback), while QP-only solve_s
    # is preserved separately in scene_telemetry.
    steady_s = (
        route_wall_s if has_scene else (qp_solve_s if qp_solve_s is not None else route_wall_s)
    )

    ev = evaluate_retargeted_motion(
        robot,
        result,
        source_motion=motion,
        raw_ik_targets=raw_ik_targets if raw_ik_targets is not None else result.ik_targets,
        compile_s=compile_s,
        solve_s=steady_s,
        self_collision_stride=self_collision_stride,
    )
    if clip_label:
        ev = dataclasses.replace(ev, clip_name=clip_label)
    cfg_dict = {
        f.name: getattr(frax_cfg, f.name)
        for f in dataclasses.fields(frax_cfg)
        if not f.name.startswith("_")
    }
    scene_tel = _extract_scene_telemetry(
        result,
        robot_name=robot_name,
        clip_name=ev.clip_name,
        role=role,
        profile_label=profile_label,
        qp_solve_s=qp_solve_s,
        route_solve_s=route_wall_s,
    )
    return ev, result.ik_targets, cfg_dict, scene_cfg_dict, scene_tel


def _has_matching_object_mesh(csv_path: Path) -> bool:
    """Return True only when a sibling ``.obj`` matches ``csv_path``'s object name."""
    import re

    folder = csv_path.parent
    stem = csv_path.stem
    m = re.match(r"^(?:track_)?object_\d+_(.+)$", stem, re.IGNORECASE)
    display = m.group(1) if m else stem
    expected_names = {
        f"{display}.obj".casefold(),
        f"{display}_cleaned_simplified.obj".casefold(),
        f"{stem}.obj".casefold(),
        f"{stem}_cleaned_simplified.obj".casefold(),
    }
    try:
        entries = list(folder.iterdir())
    except OSError:
        return False
    for p in entries:
        if not p.is_file():
            continue
        name_cf = p.name.casefold()
        if "_terrain" in name_cf:
            continue
        if name_cf in expected_names:
            return True
    return False


def _is_object_track_header(cols: Sequence[str]) -> bool:
    """Return True only when ``cols`` declares recognized object pose columns."""
    if len(cols) not in (8, 11):
        return False
    if any(c.startswith(("root_", "dof_")) for c in cols):
        return False
    col_set = set(cols)
    if len(col_set) != len(cols):
        return False
    has_pos = {"pos_x", "pos_y", "pos_z"}.issubset(col_set)
    has_quat = {"quat_x", "quat_y", "quat_z", "quat_w"}.issubset(col_set) or {
        "qx",
        "qy",
        "qz",
        "qw",
    }.issubset(col_set)
    if not (has_pos and has_quat):
        return False
    if len(cols) == 11 and not {"ext_x", "ext_y", "ext_z"}.issubset(col_set):
        return False
    return cols[0] in ("time", "t", "frame")


def _iter_object_csv_records(fh: Any):
    """Yield ``("comment", text)`` or ``("row", list[str])`` at physical record boundaries."""
    import csv

    while True:
        line = fh.readline()
        if not line:
            break
        if not line.strip():
            continue
        stripped = line.lstrip()
        if stripped.startswith("#"):
            yield "comment", stripped
            continue

        def _one_record_lines(first_line: str):
            yield first_line
            while True:
                nxt = fh.readline()
                if not nxt:
                    return
                yield nxt

        reader = csv.reader(_one_record_lines(line), strict=True)
        row = next(reader, None)
        if row is not None:
            yield "row", row


def _is_object_track_csv(path: Path) -> bool:
    """Return True when ``path`` looks like an exported object track CSV, not a robot CSV."""
    import csv
    import re

    indexed_sidecar = bool(re.match(r"^(?:track_)?object_\d+_", path.stem, re.IGNORECASE))
    known_object_sidecar = indexed_sidecar or _has_matching_object_mesh(path)
    seen_header = False
    valid = True
    width: int | None = None
    ext0: list[float] | None = None
    row_count = 0
    try:
        with path.open("r", encoding="utf-8-sig", errors="replace", newline="") as fh:
            for kind, payload in _iter_object_csv_records(fh):
                if kind == "comment":
                    if row_count == 0 and not seen_header:
                        body = payload.lstrip("#").strip()
                        key = body.split(":", 1)[0].split("=", 1)[0].strip().lower()
                        if key in ("object", "object_poses_source", "mesh_filename"):
                            known_object_sidecar = True
                    continue
                if payload and payload[0].lstrip().startswith("#"):
                    if row_count == 0 and not seen_header:
                        body = payload[0].lstrip().lstrip("#").strip()
                        key = body.split(":", 1)[0].split("=", 1)[0].strip().lower()
                        if key in ("object", "object_poses_source", "mesh_filename"):
                            known_object_sidecar = True
                    continue
                cols = [c.strip().lower() for c in payload]
                if row_count == 0 and not seen_header:
                    if any(c.startswith(("root_", "dof_")) for c in cols):
                        valid = False
                        break
                    if _is_object_track_header(cols):
                        known_object_sidecar = True
                        seen_header = True
                        width = len(cols)
                        continue
                if len(cols) not in (8, 11) or (width is not None and len(cols) != width):
                    valid = False
                    break
                try:
                    vals = [float(c) for c in cols]
                except ValueError:
                    valid = False
                    break
                if not all(math.isfinite(v) for v in vals):
                    valid = False
                    break
                width = len(vals)
                row_count += 1
                if known_object_sidecar:
                    # Keep streaming every row for consistent width and finite floats.
                    continue
                qnorm = math.sqrt(sum(v * v for v in vals[4:8]))
                if not (0.9 <= qnorm <= 1.1):
                    valid = False
                    break
                if width == 11:
                    ext = vals[8:11]
                    if not all(e > 0.0 for e in ext):
                        valid = False
                        break
                    if ext0 is None:
                        ext0 = ext
                    elif any(abs(ext[j] - ext0[j]) > 1e-5 for j in range(3)):
                        valid = False
                        break
    except (OSError, csv.Error):
        return False

    return valid and row_count > 0


def _csv_has_scene_sidecars(csv_path: Path) -> bool:
    """Detect terrain or object sidecars/headers for a robot CSV trajectory."""
    csv_resolved = csv_path.resolve()
    parent = csv_resolved.parent
    stem = csv_resolved.stem

    # 1. Inspect ALL leading `#` metadata comment lines (no arbitrary line cap).
    try:
        with csv_resolved.open("r", encoding="utf-8-sig", errors="replace") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                if not stripped.startswith("#"):
                    break
                body = stripped.lstrip("#").strip()
                if ":" in body:
                    key, val = body.split(":", 1)
                elif "=" in body:
                    key, val = body.split("=", 1)
                else:
                    continue
                k = key.strip().lower()
                v = val.strip().lower()
                if (
                    (k in ("object_tracks_dir", "object_poses_source", "scene_solver") and v)
                    or (k in ("terrain_grounded", "objects_grounded") and v in ("true", "1", "yes"))
                ):
                    return True
    except OSError:
        pass

    # 2. Check CLI object sidecar directory `<stem>_objects/` and sibling files (excluding self).
    sidecar_dir = parent / f"{stem}_objects"
    has_cli_sidecar = sidecar_dir.is_dir() and any(
        p.is_file() and p.suffix.lower() in (".csv", ".obj", ".glb")
        for p in sidecar_dir.iterdir()
    )
    try:
        siblings = [p for p in parent.iterdir() if p.is_file() and p.resolve() != csv_resolved]
    except OSError:
        siblings = []
    object_csv_candidates = [
        p
        for p in siblings
        if p.suffix.casefold() == ".csv"
        and p.name.casefold().startswith(("object_", "track_object_"))
    ]
    stem_cf = stem.casefold()
    has_sibling_sidecar = any(
        p.name.casefold().endswith("_terrain.obj")
        or p.name.casefold() == f"{stem_cf}_cleaned_simplified.obj"
        for p in siblings
    ) or any(_is_object_track_csv(p) for p in object_csv_candidates)
    return has_cli_sidecar or has_sibling_sidecar


def _build_r2r_source_motion(
    src_robot_name: str,
    clip_path: Path,
    *,
    clip_label: str | None = None,
    max_frames: int | None,
    reference: str,
    extra_robot_dirs: Sequence[Path],
):
    """Build a canonical source-robot Motion from a CSV trajectory or human clip."""
    from hhtools.retarget import robot_to_robot as r2r
    from hhtools.robot.loader import load_robot

    src_preset = _resolve_robot_preset(src_robot_name, extra_robot_dirs)
    src_robot = load_robot(src_preset)
    if clip_path.suffix.lower() == ".csv":
        if _csv_has_scene_sidecars(clip_path):
            raise ValueError(
                f"R2R benchmark does not support scene-bearing source CSV {clip_path} "
                "(terrain/object sidecars or headers detected); use scene-free R2R clips"
            )
        traj = r2r.load_source_trajectory(clip_path, source_model=src_robot)
        if max_frames is not None and traj.joint_q.shape[0] > max_frames:
            traj = dataclasses.replace(traj, joint_q=traj.joint_q[:max_frames].copy())
        src_motion = r2r.source_trajectory_to_motion(
            src_robot,
            traj.joint_q,
            traj.dof_names,
            framerate=traj.framerate,
            name=clip_label or clip_path.stem,
        )
        return src_robot, src_motion

    from hhtools.core.coord import to_up_axis
    from hhtools.retarget.calibration import (
        RobotRetargetCalibration,
        load_calibration,
        resolve_preset_calibration_file,
    )
    from hhtools.retarget.frax_backend import FraxPipeline
    from hhtools.retarget.frax_backend.config import frax_config_for_preset
    from hhtools.robot.retarget_profile import (
        build_feet_stabilizer_config,
        build_pipeline_config_for_preset,
        bundled_scaler_path,
        default_human_height,
        resolve_retarget_scaler_config,
    )

    motion, ref = _load_clip(clip_path, max_frames, reference=reference)
    if getattr(motion, "up_axis", "Z") != "Z":
        motion = to_up_axis(motion, "Z")
    if motion.terrain is not None or getattr(motion, "objects", None):
        raise ValueError(
            f"R2R benchmark does not support scene-bearing human clip {clip_path} "
            "(terrain/objects would be dropped by FK conversion); "
            "use flat human clips or source CSV trajectories"
        )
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
        name=clip_label or motion.name or clip_path.stem,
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
) -> tuple[EMREvalResult, Any, dict[str, Any], str]:
    from hhtools.core.coord import to_up_axis
    from hhtools.retarget import robot_to_robot as r2r
    from hhtools.retarget.frax_backend import motion_has_scene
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
    if cal:
        cal_source = "saved"
    else:
        cal = tgt_robot.zero_configuration()
        cal_source = "zero_pose_fallback"
    overrides = _preset_frax_overrides(profile_label)
    frax_cfg = frax_config_for_preset(tgt_preset, scene=motion_has_scene(src_motion), **overrides)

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

    eval_motion = (
        to_up_axis(src_motion, "Z") if getattr(src_motion, "up_axis", "Z") != "Z" else src_motion
    )
    ev = evaluate_retargeted_motion(
        tgt_robot,
        result,
        source_motion=eval_motion,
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
    return ev, result.ik_targets, cfg_dict, cal_source


def _format_markdown(
    baseline_label: str,
    baseline: Sequence[EMREvalResult],
    candidate_label: str | None = None,
    candidate: Sequence[EMREvalResult] | None = None,
    gate: ParetoGateResult | None = None,
    *,
    git_info: dict[str, Any] | None = None,
    resolved_configs: dict[str, dict[str, Any]] | None = None,
    resolved_scene_configs: dict[str, dict[str, Any]] | None = None,
    scene_telemetry: dict[str, list[dict[str, Any]]] | None = None,
    r2r_calibrations: dict[str, str] | None = None,
    gate_skip_reason: tuple[str, str] | None = None,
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
        for role_key, entry in resolved_configs.items():
            if isinstance(entry, dict) and "robots" in entry:
                display_lbl = f"{role_key} ({entry.get('label', role_key)})"
                per_robot = entry.get("robots") or {}
            else:
                display_lbl = role_key
                per_robot = entry if isinstance(entry, dict) else {}
            sample_cfg = next(iter(per_robot.values()), None)
            if isinstance(sample_cfg, dict):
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
                lines.append(f"- **Resolved `{display_lbl}` config**: `{json.dumps(key_subset)}`")
    if resolved_scene_configs:
        for role_key, entry in resolved_scene_configs.items():
            per_robot = entry.get("robots") if isinstance(entry, dict) else None
            if not isinstance(per_robot, dict) or not per_robot:
                continue
            display_lbl = f"{role_key} ({entry.get('label', role_key)})"
            sample_sc = next(iter(per_robot.values()), None)
            if isinstance(sample_sc, dict):
                lines.append(
                    f"- **Resolved `{display_lbl}` scene config**: "
                    f"`{json.dumps(sample_sc, sort_keys=True)}`"
                )
    if r2r_calibrations:
        for pair_key, cal_src in r2r_calibrations.items():
            lines.append(f"- **R2R calibration (`{pair_key}`)**: `{cal_src}`")
    if git_info or resolved_configs or resolved_scene_configs or r2r_calibrations:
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
            "| Role | Profile | Robot | Clip | Align(mm) | Wrist(mm) | Ankle(mm) | "
            "TerrainGap(mm) | ObjGap(mm) | QPConv | QPFPS | RouteFPS | ObjModes | "
            "Smoother(b->a,win) | FeedbackMax(mm) |"
        )
        lines.append("|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|")
        for role_key, rows in scene_telemetry.items():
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
                qpfps = f"{float(row['qp_fps']):.1f}" if row.get("qp_fps") is not None else "-"
                rtfps = (
                    f"{float(row['route_fps']):.1f}" if row.get("route_fps") is not None else "-"
                )
                modes = ",".join(str(m) for m in (row.get("object_modes") or ())) or "-"
                if row.get("smoother_viol_before") is not None:
                    win = row.get("smoother_windows")
                    win_s = f",{win}w" if win is not None else ""
                    sm = f"{row['smoother_viol_before']}->{row['smoother_viol_after']}{win_s}"
                else:
                    sm = "-"
                fbm = (
                    f"{row['object_feedback_max_pos_mm']:.2f}"
                    if row.get("object_feedback_max_pos_mm") is not None
                    else "-"
                )
                role_s = str(row.get("role") or role_key)
                prof_s = str(row.get("profile_label") or row.get("profile") or role_key)
                lines.append(
                    f"| {role_s} | {prof_s} | {row['robot_name']} | {row['clip_name']} | {align} | "
                    f"{wrist} | {ankle} | {tgap} | {ogap} | {qpc} | {qpfps} | {rtfps} | "
                    f"{modes} | {sm} | {fbm} |"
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
        elif gate_skip_reason is not None:
            reason_code, detail = gate_skip_reason
            lines.append("## Pareto Gate: **SKIPPED**")
            lines.append("")
            lines.append(f"- **Reason**: `{reason_code}` — {detail}")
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
        help="Return non-zero exit code when the Pareto gate fails or cannot be evaluated.",
    )
    parser.add_argument("--out-md", type=Path, default=None, help="Write Markdown report here.")
    parser.add_argument("--out-json", type=Path, default=None, help="Write JSON report here.")
    args = parser.parse_args(argv)

    if args.max_frames is not None and int(args.max_frames) <= 0:
        parser.error(f"--max-frames must be a positive integer, got {args.max_frames!r}")
    if args.fail_on_gate and not args.candidate:
        parser.error("--fail-on-gate requires --candidate")

    robots = [r.strip() for r in args.robots.split(",") if r.strip()]
    r2r_pairs = _parse_r2r_pairs(args.r2r_pairs)
    if not robots and not r2r_pairs:
        parser.error("provide at least one of --robots or --r2r-pairs")
    clips = [Path(c).expanduser().resolve() for c in args.clips]
    clip_labels = _unique_clip_labels(clips)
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
    resolved_configs: dict[str, dict[str, Any]] = {
        "baseline": {"label": args.baseline, "robots": {}},
    }
    resolved_scene_configs: dict[str, dict[str, Any]] = {
        "baseline": {"label": args.baseline, "robots": {}},
    }
    scene_telemetry: dict[str, list[dict[str, Any]]] = {"baseline": []}
    r2r_calibrations: dict[str, str] = {}
    if args.candidate:
        resolved_configs["candidate"] = {"label": args.candidate, "robots": {}}
        resolved_scene_configs["candidate"] = {"label": args.candidate, "robots": {}}
        scene_telemetry["candidate"] = []

    for rname in robots:
        for clip, clip_label in zip(clips, clip_labels, strict=True):
            base_ev, base_raw_targets, base_cfg, base_sc_cfg, base_tel = _run_one(
                rname,
                clip,
                args.baseline,
                role="baseline",
                clip_label=clip_label,
                max_frames=args.max_frames,
                self_collision_stride=args.sc_stride,
                reference=args.reference,
                extra_robot_dirs=extra_dirs,
                object_convex_parts=args.object_convex_parts,
            )
            baseline_rows.append(base_ev)
            resolved_configs["baseline"]["robots"][rname] = base_cfg
            if base_sc_cfg is not None:
                resolved_scene_configs["baseline"]["robots"][rname] = base_sc_cfg
            if base_tel is not None:
                scene_telemetry["baseline"].append(base_tel)
            if args.candidate:
                cand_ev, _, cand_cfg, cand_sc_cfg, cand_tel = _run_one(
                    rname,
                    clip,
                    args.candidate,
                    role="candidate",
                    clip_label=clip_label,
                    max_frames=args.max_frames,
                    self_collision_stride=args.sc_stride,
                    reference=args.reference,
                    raw_ik_targets=base_raw_targets,
                    extra_robot_dirs=extra_dirs,
                    scene_overrides=cand_scene_overrides,
                    object_convex_parts=args.object_convex_parts,
                )
                candidate_rows.append(cand_ev)
                resolved_configs["candidate"]["robots"][rname] = cand_cfg
                if cand_sc_cfg is not None:
                    resolved_scene_configs["candidate"]["robots"][rname] = cand_sc_cfg
                if cand_tel is not None:
                    scene_telemetry["candidate"].append(cand_tel)

    for src_name, tgt_name in r2r_pairs:
        pair_key = f"{src_name}->{tgt_name}"
        for clip, clip_label in zip(clips, clip_labels, strict=True):
            src_robot, src_motion = _build_r2r_source_motion(
                src_name,
                clip,
                clip_label=clip_label,
                max_frames=args.max_frames,
                reference=args.reference,
                extra_robot_dirs=extra_dirs,
            )
            base_ev, base_raw_targets, base_cfg, cal_src = _run_one_r2r(
                src_robot,
                src_motion,
                tgt_name,
                args.baseline,
                self_collision_stride=args.sc_stride,
                extra_robot_dirs=extra_dirs,
            )
            baseline_rows.append(base_ev)
            resolved_configs["baseline"]["robots"][pair_key] = base_cfg
            r2r_calibrations[pair_key] = cal_src
            if args.candidate:
                cand_ev, _, cand_cfg, _ = _run_one_r2r(
                    src_robot,
                    src_motion,
                    tgt_name,
                    args.candidate,
                    self_collision_stride=args.sc_stride,
                    raw_ik_targets=base_raw_targets,
                    extra_robot_dirs=extra_dirs,
                )
                candidate_rows.append(cand_ev)
                resolved_configs["candidate"]["robots"][pair_key] = cand_cfg

    has_scene_runs = any(scene_telemetry.values())
    missing_tracking = any(
        r.mpjpe_mm is None or r.g_mpjpe_mm is None for r in (*baseline_rows, *candidate_rows)
    )
    gate: ParetoGateResult | None = None
    gate_skip_reason: tuple[str, str] | None = None
    if candidate_rows:
        if has_scene_runs:
            gate_skip_reason = (
                "scene_tracking_and_terrain_datum_unmeasured",
                "FraxScenePipeline does not emit raw ik_targets (MPJPE/gMPJPE unmeasured) and "
                "flat evaluate_retargeted_motion evaluates support against ground_z=0 rather than "
                "terrain height; inspect Scene / HOI Solver Telemetry and self-collision/jerk "
                "deltas directly instead of a flat Pareto verdict.",
            )
        elif missing_tracking:
            gate_skip_reason = (
                "tracking_metrics_unmeasured",
                "One or more benchmark rows lack MPJPE/gMPJPE tracking targets; flat Pareto gate "
                "verdict withheld.",
            )
        else:
            gate = check_pareto_gate(
                baseline_rows,
                candidate_rows,
                p95_rel_tols={"steady_fps": float(args.steady_fps_rel_tol)},
                min_improvements=int(args.min_improvements),
                allow_underground_baseline_datum=bool(args.allow_underground_baseline_datum),
            )
    md = _format_markdown(
        args.baseline,
        baseline_rows,
        candidate_label=args.candidate,
        candidate=candidate_rows or None,
        gate=gate,
        git_info=git_info,
        resolved_configs=resolved_configs,
        resolved_scene_configs=resolved_scene_configs if has_scene_runs else None,
        scene_telemetry=scene_telemetry,
        r2r_calibrations=r2r_calibrations or None,
        gate_skip_reason=gate_skip_reason,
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
        if has_scene_runs:
            payload["resolved_scene_configs"] = resolved_scene_configs
            payload["scene_telemetry"] = scene_telemetry
        if r2r_calibrations:
            payload["r2r_calibrations"] = dict(r2r_calibrations)
        if args.candidate:
            payload["candidate_label"] = args.candidate
            payload["candidate"] = [r.to_dict() for r in candidate_rows]
        if gate is not None:
            payload["pareto_gate"] = {
                "status": "passed" if gate.passed else "failed",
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
        elif gate_skip_reason is not None:
            reason_code, detail = gate_skip_reason
            payload["pareto_gate"] = {
                "status": "skipped",
                "passed": None,
                "reason": reason_code,
                "detail": detail,
            }
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    if args.fail_on_gate and candidate_rows and (gate is None or not gate.passed):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
