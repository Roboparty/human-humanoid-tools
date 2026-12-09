# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""CLI tests for ``hhtools teleop replay`` and ``hhtools teleop bench``."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

_RETARGET_TESTS = str(Path(__file__).resolve().parents[1] / "retarget")
if _RETARGET_TESTS not in sys.path:
    sys.path.insert(0, _RETARGET_TESTS)

from hhtools.cli.teleop import app
from hhtools.retarget.frax_backend import missing_frax_dependencies


def _frax_available() -> bool:
    return not missing_frax_dependencies()


@pytest.mark.skipif(not _frax_available(), reason="JAX/FRAX not installed")
def test_teleop_cli_replay_bench_and_overwrite_guard(tmp_path: Path) -> None:
    """User CLI flow: replay exports valid NPZ + JSON report, rejects overwriting input, bench passes."""
    from hhtools.io.npz import save_npz
    from hhtools.retarget.robot_to_robot import load_source_trajectory
    from dexterous_fixtures import (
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

    # 1. Overwriting input motion, robot URDF/YAML, or aliasing output/report must be rejected.
    res_bad = runner.invoke(
        app,
        ["replay", str(motion_npz), "--robot", str(robot_dir), "--output", str(motion_npz)],
    )
    assert res_bad.exit_code != 0

    urdf_path = Path(robot.preset.urdf_path)
    urdf_before = urdf_path.read_bytes()
    res_bad_urdf = runner.invoke(
        app,
        ["replay", str(motion_npz), "--robot", str(robot_dir), "--report-json", str(urdf_path)],
    )
    assert res_bad_urdf.exit_code != 0
    assert urdf_path.read_bytes() == urdf_before

    yaml_path = robot_dir / "robot.yaml"
    if yaml_path.is_file():
        yaml_before = yaml_path.read_bytes()
        res_bad_yaml = runner.invoke(
            app,
            ["replay", str(motion_npz), "--robot", str(robot_dir), "--report-json", str(yaml_path)],
        )
        assert res_bad_yaml.exit_code != 0
        assert yaml_path.read_bytes() == yaml_before

    same_dest = tmp_path / "out" / "collision.npz"
    res_bad_alias = runner.invoke(
        app,
        [
            "replay",
            str(motion_npz),
            "--robot",
            str(robot_dir),
            "--output",
            str(same_dest),
            "--report-json",
            str(same_dest),
        ],
    )
    assert res_bad_alias.exit_code != 0

    res_bad_bench = runner.invoke(
        app,
        ["bench", "--robot", str(robot_dir), "--json-out", str(urdf_path)],
    )
    assert res_bad_bench.exit_code != 0
    assert urdf_path.read_bytes() == urdf_before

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

    # 2b. CSV and PKL export paths succeed and reload cleanly.
    from hhtools.io.robot_csv import load_robot_csv

    out_csv = tmp_path / "out" / "replayed.csv"
    res_csv = runner.invoke(
        app,
        [
            "replay",
            str(motion_npz),
            "--robot",
            str(robot_dir),
            "--mode",
            "four_point",
            "--max-frames",
            "6",
            "--vary-dt",
            "--format",
            "csv",
            "--output",
            str(out_csv),
        ],
    )
    assert res_csv.exit_code == 0, res_csv.output
    assert out_csv.is_file()
    loaded_csv = load_robot_csv(out_csv)
    assert loaded_csv.joint_q.shape[0] == 6
    assert loaded_csv.joint_q.shape[1] == 7 + len(robot.dof_names())
    assert np.all(np.isfinite(loaded_csv.joint_q))
    # --vary-dt writes actual non-uniform timestamps rather than falsely uniform ones.
    dts_csv = np.diff(loaded_csv.times)
    assert float(np.max(dts_csv) - np.min(dts_csv)) > 0.01

    # --fps resamples source motion instead of time-stretching the frame count.
    out_60 = tmp_path / "out" / "replayed_60.npz"
    rep_60 = tmp_path / "out" / "replayed_60.json"
    res_60 = runner.invoke(
        app,
        [
            "replay",
            str(motion_npz),
            "--robot",
            str(robot_dir),
            "--mode",
            "four_point",
            "--fps",
            "60",
            "--output",
            str(out_60),
            "--report-json",
            str(rep_60),
        ],
    )
    assert res_60.exit_code == 0, res_60.output
    rep_60_data = json.loads(rep_60.read_text(encoding="utf-8"))
    assert rep_60_data["frames"] > 12  # resampled from 30 Hz (12 frames) to 60 Hz (~23 frames)
    assert rep_60_data["align_rotations"] is True

    import pickle

    out_pkl = tmp_path / "out" / "replayed.pkl"
    res_pkl = runner.invoke(
        app,
        [
            "replay",
            str(motion_npz),
            "--robot",
            str(robot_dir),
            "--mode",
            "four_point",
            "--max-frames",
            "6",
            "--format",
            "pkl",
            "--output",
            str(out_pkl),
        ],
    )
    assert res_pkl.exit_code == 0, res_pkl.output
    with out_pkl.open("rb") as fp:
        pkl_data = pickle.load(fp)
    assert pkl_data["hhtools_export"] is True
    assert pkl_data["robot"]["joint_q"].shape[0] == 6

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
