# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""End-to-end tests for TeleopEngine (body + bilateral hands + wire schema + offline replay)."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

from hhtools.retarget.frax_backend import missing_frax_dependencies
from hhtools.retarget.teleop import (
    TeleopConfig,
    TeleopEngine,
    TeleopFrame,
)


def _frax_available() -> bool:
    return not missing_frax_dependencies()


def test_teleop_package_zero_heavy_top_level_imports() -> None:
    """Importing the entire hhtools.retarget.teleop package leaves heavy backends unloaded."""
    code = (
        "import importlib, pkgutil, sys, hhtools.retarget.teleop as pkg; "
        "mods = [m.name for m in pkgutil.iter_modules(pkg.__path__, pkg.__name__ + '.')]; "
        "[importlib.import_module(m) for m in mods]; "
        "heavy = [m for m in ('jax','frax','mujoco','torch','coacd','trimesh','elastiqp') "
        "if m in sys.modules]; assert not heavy, heavy"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr


def test_wire_config_and_frame_validation() -> None:
    cfg = TeleopConfig.from_wire_dict(
        {"mode": "five_point", "hands": "auto", "nominal_fps": 90.0, "human_height_m": 1.75}
    )
    assert cfg.mode == "five_point"
    assert cfg.resolved_locomotion().human_height_m == pytest.approx(1.75)

    with pytest.raises(ValueError, match="invalid teleop mode"):
        TeleopConfig.from_wire_dict({"mode": "ten_point"})
    with pytest.raises(ValueError, match="nominal_fps"):
        TeleopConfig.from_wire_dict({"nominal_fps": 5000.0})

    frame = TeleopFrame.from_wire_dict(
        {
            "seq": 7,
            "dt": 1.0 / 60.0,
            "poses": {
                "HMD": {"pos": [0.0, 0.0, 1.6], "quat": [0.0, 0.0, 0.0, 1.0]},
                "LeftController": [[0.2, 0.3, 1.2], [0.0, 0.0, 0.0, 1.0]],
            },
            "hands": {"right": np.zeros((21, 3)).tolist()},
        }
    )
    assert frame.seq == 7
    assert "head" in frame.poses
    assert "left_wrist" in frame.poses
    assert frame.right_hand_kp is not None and frame.right_hand_kp.shape == (21, 3)

    with pytest.raises(ValueError, match="length 3"):
        TeleopFrame.from_wire_dict({"poses": {"head": {"pos": [1.0, 2.0]}}})
    with pytest.raises(ValueError, match="shape"):
        TeleopFrame.from_wire_dict({"hands": {"left": [[0.0, 0.0, 0.0]]}})


@pytest.mark.skipif(not _frax_available(), reason="JAX/FRAX not installed")
def test_teleop_engine_body_and_bilateral_hands_replay_and_causality(tmp_path) -> None:
    """Full TeleopEngine runs body + bilateral coupled hands with 0 recompiles and causality."""
    from tests.retarget.dexterous_fixtures import (
        make_humanoid_with_hands_motion,
        write_humanoid_with_hands_urdf,
    )

    robot = write_humanoid_with_hands_urdf(tmp_path, name="eng_hands", coupled=True)
    motion = make_humanoid_with_hands_motion(num_frames=16, with_object=False)

    engine = TeleopEngine(robot, TeleopConfig(mode="four_point", hands_mode="auto", nominal_fps=60.0))
    warm = engine.warmup("all", warmup_steps=2)
    assert set(warm["hands"]["sides"]) == {"left", "right"}
    assert set(warm["locomotion"]["modes"]) == {"full", "five_point", "four_point"}

    ret, summary = engine.replay_motion(
        motion,
        mode="full",
        vary_dts=[1.0 / 30.0, 1.0 / 60.0, 1.0 / 90.0, 1.0 / 120.0],
    )
    assert ret.joint_q.shape == (16, 7 + len(engine.dof_names))
    assert np.all(np.isfinite(ret.joint_q))
    assert summary.recompiles_after_warmup == 0
    assert summary.nonfinite_fallbacks == 0
    assert summary.count == 15
    assert set(ret.meta["teleop_hands_sides"]) == {"left", "right"}

    # Wire-dict step roundtrip via timestamp deltas.
    engine.reset()
    r0 = engine.step(
        TeleopFrame.from_wire_dict(
            {
                "seq": 100,
                "timestamp": 10.000,
                "poses": {"head": {"pos": [0.0, 0.0, 1.6]}},
            }
        )
    )
    r1 = engine.step(
        TeleopFrame.from_wire_dict(
            {
                "seq": 101,
                "timestamp": 10.020,
                "poses": {"head": {"pos": [0.01, 0.0, 1.6]}},
            }
        )
    )
    wire = r1.to_wire_dict()
    assert wire["type"] == "pose"
    assert wire["seq"] == 101
    assert wire["dt"] == pytest.approx(0.02, abs=1e-4)
    assert len(wire["joint_q"]) == 7 + len(engine.dof_names)
    assert r0.compile_count == r1.compile_count
