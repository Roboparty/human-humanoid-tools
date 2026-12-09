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

        save_robot_csv(
            out_path,
            retargeted.joint_q,
            dof_names=list(retargeted.dof_names),
            sample_rate=float(retargeted.sample_rate),
            robot_name=str(robot_model.preset.name),
            meta=dict(retargeted.meta or {}),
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
        None, "--fps", help="Override nominal replay FPS (default: source motion FPS)."
    ),
    max_frames: int | None = typer.Option(
        None, "--max-frames", help="Optional limit on streamed frames."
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

    if output is not None:
        eff_fmt = (fmt or output.suffix.lstrip(".") or "npz").lower()
        out_is_file = bool(output.suffix)
        _validate_cli_output_against_inputs(
            [motion_path],
            output,
            eff_fmt,
            output_is_file=out_is_file,
        )
    else:
        eff_fmt = (fmt or "npz").lower()
    if report_json is not None:
        _validate_cli_output_against_inputs(
            [motion_path],
            report_json,
            "json",
            output_is_file=True,
        )

    robot_model = _load_robot_arg(robot)
    motion = _load_motion_any(motion_path)
    nom_fps = float(fps) if fps is not None and fps > 0 else float(motion.framerate or 60.0)
    cfg = TeleopConfig(
        mode=mode_l,  # type: ignore[arg-type]
        nominal_fps=nom_fps,
        hands_mode=hands_l,  # type: ignore[arg-type]
        locomotion=TeleopLocomotionConfig(mode=mode_l, nominal_fps=nom_fps),  # type: ignore[arg-type]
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
    if output is not None:
        dest = output if output.suffix else (output / f"{motion_path.stem}_teleop.{eff_fmt}")
        _validate_cli_output_against_inputs([motion_path], dest, eff_fmt, output_is_file=True)
        saved_path = _save_teleop_trajectory(ret, robot_model, dest, eff_fmt)
        saved_to = str(saved_path)

    report = {
        "motion": str(motion_path),
        "robot": str(robot_model.preset.name),
        "mode": mode_l,
        "frames": int(ret.joint_q.shape[0]),
        "sample_rate": float(ret.sample_rate),
        "hand_sides": list(engine.available_hand_sides),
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
