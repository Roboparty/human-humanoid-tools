#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""Cross-robot p50/p95/p99 real-time teleoperation latency benchmark.

Measures AOT compile time, steady-state single-frame latency (p50 / p95 / p99 / max),
effective p99 Hz, and post-warmup recompilation count across installed robots, all three
tracking modes (``full``, ``five_point``, ``four_point``), and both fixed 60 Hz and
variable 30–120 Hz ``dt`` streams.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from hhtools.retarget.teleop import (
    VALID_TRACKING_MODES,
    TeleopConfig,
    TeleopEngine,
    TeleopFrame,
)
from hhtools.robot.loader import load_robot
from hhtools.robot.registry import get as get_preset, list_presets


def _bench_one_robot(
    robot_model: Any,
    *,
    frames: int,
    vary_dt: bool,
    freeze_gc: bool,
) -> dict[str, Any]:
    engine = TeleopEngine(
        robot_model,
        TeleopConfig(mode="four_point", nominal_fps=60.0, hands_mode="auto", freeze_gc=freeze_gc),
    )
    warm = engine.warmup("all", freeze_gc=freeze_gc, warmup_steps=5)
    geom = engine.locomotion.geometry
    dts = [1.0 / 30.0, 1.0 / 60.0, 1.0 / 90.0, 1.0 / 120.0] if vary_dt else [1.0 / 60.0]

    per_mode: dict[str, Any] = {}
    for mode in VALID_TRACKING_MODES:
        engine.reset()
        for i in range(frames + 5):
            dt_i = dts[i % len(dts)]
            t = i * 0.04
            poses: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            for s, rp in geom.slot_rest_pos.items():
                if mode == "four_point" and s not in ("head", "pelvis", "left_wrist", "right_wrist"):
                    continue
                if mode == "five_point" and s not in (
                    "head",
                    "left_wrist",
                    "right_wrist",
                    "left_ankle",
                    "right_ankle",
                ):
                    continue
                p = rp.copy()
                if s == "right_wrist":
                    p += np.array([0.14 * math.sin(t), -0.04 * math.cos(t), 0.10 * math.cos(t)])
                elif s == "left_wrist":
                    p += np.array([0.12 * math.cos(t), 0.04 * math.sin(t), 0.08 * math.sin(t)])
                elif s == "head":
                    p += np.array([0.03 * math.sin(t), 0.0, -0.06 * (1.0 - math.cos(t)) * 0.5])
                poses[s] = (p, geom.slot_rest_rot_xyzw[s].copy())

            l_kp = engine.hands._sides["left"].rest_kp if "left" in engine.hands._sides else None
            r_kp = engine.hands._sides["right"].rest_kp if "right" in engine.hands._sides else None
            engine.step(
                TeleopFrame(
                    poses=poses,
                    dt=dt_i,
                    left_hand_kp=l_kp,
                    right_hand_kp=r_kp,
                    hands_in_palm_frame=True,
                    mode=mode,
                    seq=i,
                )
            )
        per_mode[mode] = engine.latency_summary().to_dict()

    return {
        "robot": str(robot_model.preset.name),
        "dofs": len(engine.dof_names),
        "hand_sides": list(engine.available_hand_sides),
        "vary_dt": vary_dt,
        "compile_ms": warm["locomotion"]["compile_ms"],
        "hand_compile_ms": warm["hands"]["compile_ms"],
        "modes": per_mode,
    }


def _render_markdown(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| Robot | DoFs | Hands | Mode | Stream | p50 (ms) | p95 (ms) | p99 (ms) | max (ms) | p99 Hz | Recompiles | Fallbacks |",
        "|---|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        hands_str = ",".join(r["hand_sides"]) if r["hand_sides"] else "none"
        stream_str = "30-120Hz" if r["vary_dt"] else "60Hz"
        for mode, m in r["modes"].items():
            lines.append(
                f"| `{r['robot']}` | {r['dofs']} | {hands_str} | `{mode}` | {stream_str} | "
                f"{m['p50_ms']:.2f} | {m['p95_ms']:.2f} | {m['p99_ms']:.2f} | {m['max_ms']:.2f} | "
                f"{m['effective_p99_hz']:.0f} | {m['recompiles_after_warmup']} | {m['nonfinite_fallbacks']} |"
            )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark Phase 5 teleop latency across robots.")
    parser.add_argument(
        "--robots",
        default="auto",
        help="Comma-separated robot preset names, or 'auto' for all installed presets.",
    )
    parser.add_argument("--frames", type=int, default=200, help="Steady-state frames per mode.")
    parser.add_argument(
        "--freeze-gc",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Freeze Python GC generation after AOT warmup (default: enabled).",
    )
    parser.add_argument(
        "--vary-dt",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Cycle variable 30–120 Hz dt intervals instead of fixed 60 Hz (default: enabled).",
    )
    parser.add_argument(
        "--include-synthetic-hands",
        action="store_true",
        help="Also benchmark synthetic bilateral coupled dexterous-hand humanoid.",
    )
    parser.add_argument("--p99-gate-ms", type=float, default=None, help="Fail if p99 exceeds ms.")
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--md-out", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.robots == "auto":
        presets = [p for p in list_presets() if p.has_urdf]
    else:
        presets = [get_preset(name.strip()) for name in args.robots.split(",") if name.strip()]

    results: list[dict[str, Any]] = []
    for preset in presets:
        rob = load_robot(preset, compile_mjcf=False)
        results.append(
            _bench_one_robot(
                rob, frames=args.frames, vary_dt=args.vary_dt, freeze_gc=args.freeze_gc
            )
        )

    if args.include_synthetic_hands:
        repo_root = Path(__file__).resolve().parents[1]
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        from tests.retarget.dexterous_fixtures import write_humanoid_with_hands_urdf

        with tempfile.TemporaryDirectory() as td:
            rob_h = write_humanoid_with_hands_urdf(
                Path(td), name="synthetic_dex_humanoid", coupled=True
            )
            results.append(
                _bench_one_robot(
                    rob_h, frames=args.frames, vary_dt=args.vary_dt, freeze_gc=args.freeze_gc
                )
            )

    md = _render_markdown(results)
    print(md)
    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md, encoding="utf-8")
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    failed = False
    for r in results:
        for m in r["modes"].values():
            if m["recompiles_after_warmup"] > 0 or m["nonfinite_fallbacks"] > 0:
                failed = True
            if args.p99_gate_ms is not None and m["p99_ms"] > args.p99_gate_ms:
                failed = True
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
