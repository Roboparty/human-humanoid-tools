# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""CLI tests for ``hhtools teleop replay`` and ``hhtools teleop bench``."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from hhtools.cli.teleop import app
from hhtools.retarget.frax_backend import missing_frax_dependencies


def _frax_available() -> bool:
    return not missing_frax_dependencies()


@pytest.mark.skipif(not _frax_available(), reason="JAX/FRAX not installed")
def test_teleop_cli_replay_bench_and_overwrite_guard(tmp_path: Path) -> None:
    """User CLI flow: replay exports valid NPZ + JSON report, rejects overwriting input, bench passes."""
    from hhtools.io.npz import save_npz
    from hhtools.retarget.robot_to_robot import load_source_trajectory
    from tests.retarget.dexterous_fixtures import (
        make_humanoid_with_hands_motion,
        write_humanoid_with_hands_urdf,
    )

    bot_dir = tmp_path / "bot"
    bot_dir.mkdir()
    robot = write_humanoid_with_hands_urdf(bot_dir, name="cli_dex", coupled=True)
    robot_dir = Path(robot.preset.urdf_path).parent
    motion = make_humanoid_with_hands_motion(num_frames=12, with_object=False)
    motion_npz = tmp_path / "sample_clip.npz"
    save_npz(motion, motion_npz)

    runner = CliRunner()

    # 1. Overwriting input motion must be rejected before running.
    res_bad = runner.invoke(
        app,
        ["replay", str(motion_npz), "--robot", str(robot_dir), "--output", str(motion_npz)],
    )
    assert res_bad.exit_code != 0

    # 2. Valid replay exports reloadable NPZ and JSON report with 0 recompiles.
    out_npz = tmp_path / "out" / "replayed.npz"
    rep_json = tmp_path / "out" / "report.json"
    res_ok = runner.invoke(
        app,
        [
            "replay",
            str(motion_npz),
            "--robot",
            str(robot_dir),
            "--mode",
            "four_point",
            "--vary-dt",
            "--output",
            str(out_npz),
            "--report-json",
            str(rep_json),
        ],
    )
    assert res_ok.exit_code == 0, res_ok.output
    assert out_npz.is_file() and rep_json.is_file()
    report = json.loads(rep_json.read_text(encoding="utf-8"))
    assert report["frames"] == 12
    assert report["latency"]["recompiles_after_warmup"] == 0
    assert set(report["hand_sides"]) == {"left", "right"}

    traj = load_source_trajectory(out_npz)
    assert traj.joint_q.shape[0] == 12
    assert np.all(np.isfinite(traj.joint_q))

    # 3. Bench command runs cleanly with p99 gate and JSON export.
    bench_json = tmp_path / "out" / "bench.json"
    res_bench = runner.invoke(
        app,
        [
            "bench",
            "--robot",
            str(robot_dir),
            "--modes",
            "four_point,five_point",
            "--frames",
            "20",
            "--no-freeze-gc",
            "--p99-gate-ms",
            "25.0",
            "--json-out",
            str(bench_json),
        ],
    )
    assert res_bench.exit_code == 0, res_bench.output
    bdata = json.loads(bench_json.read_text(encoding="utf-8"))
    assert set(bdata["results"].keys()) == {"four_point", "five_point"}
    assert all(r["recompiles_after_warmup"] == 0 for r in bdata["results"].values())
