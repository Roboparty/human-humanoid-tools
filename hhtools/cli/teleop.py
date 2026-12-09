# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""``hhtools teleop`` CLI: causal streaming motion replay and p99 latency benchmark."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import typer

from hhtools.retarget.teleop import (
    VALID_TRACKING_MODES,
    HandTeleopConfig,
    TeleopConfig,
    TeleopEngine,
    TeleopFrame,
    TeleopLocomotionConfig,
    TrackingMode,
)

app = typer.Typer(
    help="Strict-causal real-time streaming teleoperation replay and latency benchmark.",
    no_args_is_help=True,
)


def _load_robot_arg(robot_arg: str):
    from hhtools.robot.loader import load_robot
    from hhtools.robot.registry import get as get_preset, preset_from_dir
    from hhtools.robot.scaffold import scaffold_preset

    cand = Path(robot_arg).expanduser()
    if cand.is_file() and cand.suffix.lower() == ".urdf":
        preset = scaffold_preset(cand.parent, cand).preset
    elif cand.is_dir():
        try:
            preset = preset_from_dir(cand)
        except FileNotFoundError:
            urdfs = sorted(cand.glob("*.urdf"))
            if not urdfs:
                raise
            preset = scaffold_preset(cand, urdfs[0]).preset
    elif cand.is_file() and cand.suffix.lower() in (".yaml", ".yml"):
        from hhtools.robot.registry import preset_from_yaml

        preset = preset_from_yaml(cand)
    else:
        preset = get_preset(robot_arg)
    return load_robot(preset, compile_mjcf=False)


def _parse_modes_arg(modes_arg: str) -> tuple[TrackingMode, ...]:
    raw = str(modes_arg or "all").strip().lower()
    if raw == "all":
        return VALID_TRACKING_MODES
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise typer.BadParameter("modes cannot be empty")
    invalid = [p for p in parts if p not in VALID_TRACKING_MODES]
    if invalid:
        raise typer.BadParameter(
            f"unsupported mode(s) {invalid}; expected subset of {list(VALID_TRACKING_MODES)} or 'all'"
        )
    return tuple(dict.fromkeys(parts))  # type: ignore[return-value]


def _save_teleop_trajectory(
    retargeted: Any,
    robot_model: Any,
    out_path: Path,
    fmt: str,
) -> Path:
    fmt_l = fmt.lower().lstrip(".")
    if fmt_l not in ("csv", "npz", "pkl"):
        raise typer.BadParameter(f"unsupported export format {fmt!r}; expected csv, npz, or pkl")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if fmt_l == "npz":
        from hhtools.io.export_bundle import save_robot_npz

        save_robot_npz(
            out_path,
            retargeted,
            retargeted.joint_q,
            float(retargeted.sample_rate),
            dict(retargeted.meta or {}),
            robot_name=str(robot_model.preset.name),
        )
        return out_path
    if fmt_l == "csv":
        from hhtools.io.robot_csv import save_robot_csv

        csv_meta = dict(retargeted.meta or {})
        raw_times = csv_meta.pop("teleop_timestamps", None)
        times_arr = (
            np.asarray(raw_times, dtype=np.float64)
            if raw_times is not None and len(raw_times) == int(retargeted.joint_q.shape[0])
            else None
        )
        save_robot_csv(
            out_path,
            robot=robot_model,
            joint_q=retargeted.joint_q,
            sample_rate=float(retargeted.sample_rate),
            times=times_arr,
            meta=csv_meta,
            include_header=True,
        )
        return out_path
    import pickle

    payload = {
        "hhtools_export": True,
        "robot": {
            "name": str(robot_model.preset.name),
            "joint_q": np.asarray(retargeted.joint_q, dtype=np.float32),
            "dof_names": list(retargeted.dof_names),
            "sample_rate": float(retargeted.sample_rate),
            "meta": dict(retargeted.meta or {}),
        },
    }
    with out_path.open("wb") as fp:
        pickle.dump(payload, fp)
    return out_path


def _collect_robot_protected_paths(robot_arg: str, robot_model: Any) -> list[Path]:
    """Collect target robot URDF, preset YAML, and asset directory paths to guard from overwrite."""
    paths: list[Path] = []
    cand = Path(robot_arg).expanduser()
    if cand.exists():
        paths.append(cand)
    preset = getattr(robot_model, "preset", None)
    if preset is not None:
        urdf_path = getattr(preset, "urdf_path", None)
        if urdf_path is not None:
            up = Path(urdf_path)
            if up.exists():
                paths.append(up)
            if up.parent.is_dir():
                paths.append(up.parent)
        root_dir = getattr(preset, "root_dir", None)
        if root_dir is not None:
            rd = Path(root_dir)
            if rd.is_dir():
                paths.append(rd)
    return paths


def _check_distinct_outputs(first: Path, second: Path, first_flag: str, second_flag: str) -> None:
    """Reject distinct CLI output flags that resolve or symlink to the same file."""
    from hhtools.cli.retarget import _path_aliases_any
    from hhtools.io.export_bundle import _export_path_key

    ref_keys = {_export_path_key(first), _export_path_key(first.resolve())}
    if _path_aliases_any(second, [first, first.resolve()], ref_keys):
        raise typer.BadParameter(
            f"{second_flag} ({second}) aliases {first_flag} ({first}); choose distinct paths"
        )


@app.command("replay")
def replay_cmd(
    motion_path: Path = typer.Argument(
        ...,
        exists=True,
        help="Input motion file (BVH, NPZ, OmniContact dir, etc.) to stream causally.",
    ),
    robot: str = typer.Option(..., "--robot", "-r", help="Target robot preset name or folder."),
    mode: str = typer.Option(
        "four_point",
        "--mode",
        "-m",
        help="Tracking mode: full, five_point, or four_point.",
    ),
    hands: str = typer.Option(
        "auto",
        "--hands",
        help="Dexterous hand streaming mode: auto, on, or off.",
    ),
    fps: float | None = typer.Option(
        None,
        "--fps",
        help="Resample source motion to target FPS before replay (default: source motion FPS).",
    ),
    max_frames: int | None = typer.Option(
        None, "--max-frames", help="Optional limit on streamed frames."
    ),
    align_rotations: bool = typer.Option(
        True,
        "--align-rotations/--no-align-rotations",
        help="Align human bone orientations to robot rest link frames on frame 0 (default: on).",
    ),
    vary_dt: bool = typer.Option(
        False, "--vary-dt", help="Cycle variable 30/60/90/120 Hz dt during replay."
    ),
    freeze_gc: bool = typer.Option(
        False, "--freeze-gc", help="Freeze Python GC generation after warmup."
    ),
    output: Path | None = typer.Option(
        None, "--output", "-o", help="Optional destination path to export robot trajectory."
    ),
    fmt: str | None = typer.Option(
        None, "--format", "-f", help="Export format: csv, npz, or pkl (default: from suffix/npz)."
    ),
    report_json: Path | None = typer.Option(
        None, "--report-json", help="Optional JSON file to write latency and health report."
    ),
) -> None:
    """Stream an offline motion clip frame-by-frame through the strict-causal teleop engine."""
    mode_l = mode.strip().lower()
    if mode_l not in VALID_TRACKING_MODES:
        raise typer.BadParameter(
            f"unsupported mode {mode!r}; expected one of {list(VALID_TRACKING_MODES)}"
        )
    hands_l = hands.strip().lower()
    if hands_l not in ("auto", "on", "off"):
        raise typer.BadParameter(f"unsupported hands mode {hands!r}; expected auto, on, or off")

    from hhtools.cli.retarget import (
        _load_motion_any,
        _validate_cli_output_against_inputs,
    )

    out_is_existing_dir = output is not None and output.exists() and output.is_dir()
    inferred_ext = "" if (output is None or out_is_existing_dir) else output.suffix.lstrip(".")
    eff_fmt = (fmt or inferred_ext or "npz").lower()
    if eff_fmt not in ("csv", "npz", "pkl"):
        raise typer.BadParameter(
            f"unsupported export format {eff_fmt!r}; expected csv, npz, or pkl"
        )

    robot_model = _load_robot_arg(robot)
    protected_inputs = [motion_path, *_collect_robot_protected_paths(robot, robot_model)]

    dest: Path | None = None
    if output is not None:
        dest = (
            (output / f"{motion_path.stem}_teleop.{eff_fmt}")
            if (out_is_existing_dir or not output.suffix)
            else output
        )
        _validate_cli_output_against_inputs(
            protected_inputs,
            dest,
            eff_fmt,
            output_is_file=True,
        )
    if report_json is not None:
        _validate_cli_output_against_inputs(
            protected_inputs,
            report_json,
            "json",
            output_is_file=True,
        )
    if dest is not None and report_json is not None:
        _check_distinct_outputs(dest, report_json, "--output", "--report-json")

    motion = _load_motion_any(motion_path)
    nom_fps = float(fps) if fps is not None and fps > 0 else float(motion.framerate or 60.0)
    cfg = TeleopConfig(
        mode=mode_l,  # type: ignore[arg-type]
        nominal_fps=nom_fps,
        hands_mode=hands_l,  # type: ignore[arg-type]
        locomotion=TeleopLocomotionConfig(
            mode=mode_l,  # type: ignore[arg-type]
            nominal_fps=nom_fps,
            align_rotations_to_rest=align_rotations,
        ),
        hands=HandTeleopConfig(mode=hands_l, nominal_fps=nom_fps),  # type: ignore[arg-type]
        freeze_gc=freeze_gc,
    )
    engine = TeleopEngine(robot_model, cfg)
    vary_dts = [1.0 / 30.0, 1.0 / 60.0, 1.0 / 90.0, 1.0 / 120.0] if vary_dt else None
    ret, summary = engine.replay_motion(
        motion,
        mode=mode_l,  # type: ignore[arg-type]
        fps=nom_fps,
        max_frames=max_frames,
        vary_dts=vary_dts,
    )

    saved_to: str | None = None
    if dest is not None:
        saved_path = _save_teleop_trajectory(ret, robot_model, dest, eff_fmt)
        saved_to = str(saved_path)

    report = {
        "motion": str(motion_path),
        "robot": str(robot_model.preset.name),
        "mode": mode_l,
        "frames": int(ret.joint_q.shape[0]),
        "sample_rate": float(ret.sample_rate),
        "variable_dt": bool(vary_dt),
        "align_rotations": bool(align_rotations),
        "hand_sides": list(engine.available_hand_sides),
        "floor_active": bool(engine.locomotion.floor_active),
        "self_collision_active": bool(engine.locomotion.self_collision_active),
        "degraded_reasons": list(engine.locomotion.degraded_reasons),
        "output": saved_to,
        "latency": summary.to_dict(),
    }
    if report_json is not None:
        report_json.parent.mkdir(parents=True, exist_ok=True)
        report_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    typer.echo(
        f"[teleop replay] robot={report['robot']} mode={mode_l} frames={report['frames']} "
        f"p50={summary.p50_ms:.2f}ms p95={summary.p95_ms:.2f}ms p99={summary.p99_ms:.2f}ms "
        f"({summary.effective_p99_hz:.0f} Hz) recompiles={summary.recompiles_after_warmup} "
        f"fallbacks={summary.nonfinite_fallbacks}"
    )
    if saved_to:
        typer.echo(f"Saved trajectory to {saved_to}")


@app.command("bench")
def bench_cmd(
    robot: str = typer.Option(..., "--robot", "-r", help="Target robot preset name or folder."),
    modes: str = typer.Option(
        "all", "--modes", "-m", help="Comma-separated modes or 'all' (full,five_point,four_point)."
    ),
    hands: str = typer.Option("auto", "--hands", help="Hands mode: auto, on, or off."),
    frames: int = typer.Option(200, "--frames", "-n", min=10, help="Steady-state frames per mode."),
    fps: float = typer.Option(60.0, "--fps", help="Nominal framerate (Hz)."),
    vary_dt: bool = typer.Option(
        True, "--vary-dt/--fixed-dt", help="Cycle variable 30–120 Hz dt intervals."
    ),
    freeze_gc: bool = typer.Option(
        True, "--freeze-gc/--no-freeze-gc", help="Freeze Python GC after AOT warmup."
    ),
    p99_gate_ms: float | None = typer.Option(
        None,
        "--p99-gate-ms",
        help="Optional p99 single-frame latency gate (ms); exits non-zero if violated.",
    ),
    json_out: Path | None = typer.Option(
        None, "--json-out", help="Optional path to write structured JSON benchmark report."
    ),
) -> None:
    """Run AOT warmup and measure p50 / p95 / p99 single-frame latency and zero recompiles."""
    target_modes = _parse_modes_arg(modes)
    hands_l = hands.strip().lower()
    if hands_l not in ("auto", "on", "off"):
        raise typer.BadParameter(f"unsupported hands mode {hands!r}")

    robot_model = _load_robot_arg(robot)
    if json_out is not None:
        from hhtools.cli.retarget import _validate_cli_output_against_inputs

        _validate_cli_output_against_inputs(
            _collect_robot_protected_paths(robot, robot_model),
            json_out,
            "json",
            output_is_file=True,
        )
    cfg = TeleopConfig(
        mode=target_modes[0],
        nominal_fps=fps,
        hands_mode=hands_l,  # type: ignore[arg-type]
        freeze_gc=freeze_gc,
    )
    engine = TeleopEngine(robot_model, cfg)
    warm = engine.warmup(modes=target_modes, freeze_gc=freeze_gc, warmup_steps=5)
    geom = engine.locomotion.geometry
    dts = [1.0 / 30.0, 1.0 / 60.0, 1.0 / 90.0, 1.0 / 120.0] if vary_dt else [1.0 / max(fps, 1.0)]

    mode_results: dict[str, dict[str, Any]] = {}
    gate_failed = False

    for m in target_modes:
        engine.reset()
        for i in range(frames + 5):
            dt_i = dts[i % len(dts)]
            t = i * 0.04
            poses: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            for s, rp in geom.slot_rest_pos.items():
                if m == "four_point" and s not in ("head", "pelvis", "left_wrist", "right_wrist"):
                    continue
                if m == "five_point" and s not in (
                    "head",
                    "left_wrist",
                    "right_wrist",
                    "left_ankle",
                    "right_ankle",
                ):
                    continue
                p = rp.copy()
                if s == "right_wrist":
                    p += np.array([0.14 * math.sin(t), -0.05 * math.cos(t), 0.10 * math.cos(t)])
                elif s == "left_wrist":
                    p += np.array([0.12 * math.cos(t), 0.05 * math.sin(t), 0.08 * math.sin(t)])
                elif s == "head":
                    p += np.array([0.03 * math.sin(t), 0.0, -0.08 * (1.0 - math.cos(t)) * 0.5])
                poses[s] = (p, geom.slot_rest_rot_xyzw[s].copy())

            l_kp = (
                engine.hands._sides["left"].rest_kp
                if "left" in engine.hands._sides
                else None
            )
            r_kp = (
                engine.hands._sides["right"].rest_kp
                if "right" in engine.hands._sides
                else None
            )
            engine.step(
                TeleopFrame(
                    poses=poses,
                    dt=dt_i,
                    left_hand_kp=l_kp,
                    right_hand_kp=r_kp,
                    hands_in_palm_frame=True,
                    mode=m,
                    seq=i,
                )
            )
        summ = engine.latency_summary()
        mode_results[m] = summ.to_dict()
        typer.echo(
            f"{robot_model.preset.name:18s} [{m:10s}] "
            f"p50={summ.p50_ms:5.2f}ms  p95={summ.p95_ms:5.2f}ms  "
            f"p99={summ.p99_ms:5.2f}ms  max={summ.max_ms:5.2f}ms  "
            f"({summ.effective_p99_hz:6.0f} Hz)  recompiles={summ.recompiles_after_warmup}"
        )
        if summ.recompiles_after_warmup > 0:
            gate_failed = True
        if p99_gate_ms is not None and summ.p99_ms > float(p99_gate_ms):
            gate_failed = True

    payload = {
        "robot": str(robot_model.preset.name),
        "dofs": len(engine.dof_names),
        "hand_sides": list(engine.available_hand_sides),
        "vary_dt": vary_dt,
        "freeze_gc": freeze_gc,
        "warmup": warm,
        "results": mode_results,
    }
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if gate_failed:
        raise typer.Exit(code=1)
