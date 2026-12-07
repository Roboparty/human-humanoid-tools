# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""End-to-end Phase 2 integration tests (FraxPipeline EMR profile, R2R policy, batch, CLI)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from hhtools.core.hierarchy import Hierarchy
from hhtools.core.math import quaternion as Q
from hhtools.core.motion import Motion
from hhtools.retarget.frax_backend import FraxConfig, frax_available
from hhtools.retarget.ik_pipeline import PipelineConfig
from hhtools.retarget.newton_basic.config import ScalerConfig


def _make_walking_motion(n_frames: int = 24, fps: float = 30.0) -> Motion:
    bones = [
        "Hips",
        "Spine2",
        "Head",
        "LeftArm",
        "LeftForeArm",
        "LeftHand",
        "RightArm",
        "RightForeArm",
        "RightHand",
        "LeftUpLeg",
        "LeftLeg",
        "LeftFoot",
        "LeftToe",
        "RightUpLeg",
        "RightLeg",
        "RightFoot",
        "RightToe",
    ]
    parents = [
        None,
        "Hips",
        "Spine2",
        "Spine2",
        "LeftArm",
        "LeftForeArm",
        "Spine2",
        "RightArm",
        "RightForeArm",
        "Hips",
        "LeftUpLeg",
        "LeftLeg",
        "LeftFoot",
        "Hips",
        "RightUpLeg",
        "RightLeg",
        "RightFoot",
    ]
    hier = Hierarchy.from_parent_names(bones, parents)
    pos = np.zeros((n_frames, len(bones), 3), dtype=np.float32)
    quats = Q.identity(n_frames, len(bones), dtype=np.float32)

    # Rest-like standing coordinates with a gentle forward step and bent elbows.
    x_root = np.linspace(0.0, 0.12, n_frames, dtype=np.float32)
    pos[:, 0] = np.stack([x_root, np.zeros(n_frames), np.full(n_frames, 0.85)], axis=1)
    pos[:, 1] = pos[:, 0] + [0.0, 0.0, 0.30]
    pos[:, 2] = pos[:, 0] + [0.0, 0.0, 0.55]
    pos[:, 3] = pos[:, 1] + [0.0, 0.20, 0.15]
    pos[:, 4] = pos[:, 3] + [0.0, 0.0, -0.25]
    pos[:, 5] = pos[:, 4] + [0.15, 0.0, -0.15]  # bent elbow
    pos[:, 6] = pos[:, 1] + [0.0, -0.20, 0.15]
    pos[:, 7] = pos[:, 6] + [0.0, 0.0, -0.25]
    pos[:, 8] = pos[:, 7] + [0.15, 0.0, -0.15]

    pos[:, 9] = pos[:, 0] + [0.0, 0.10, -0.10]
    pos[:, 10] = pos[:, 9] + [0.0, 0.0, -0.35]
    # Left foot stays planted with 1 cm jitter; right foot lifts mid-clip.
    pos[:, 11] = np.stack(
        [
            0.01 * np.sin(np.linspace(0, 6.0, n_frames)),
            np.full(n_frames, 0.10),
            np.full(n_frames, 0.06),
        ],
        axis=1,
    )
    pos[:, 12] = pos[:, 11] + [0.10, 0.0, -0.04]

    pos[:, 13] = pos[:, 0] + [0.0, -0.10, -0.10]
    pos[:, 14] = pos[:, 13] + [0.0, 0.0, -0.35]
    s0, s1 = n_frames // 3, max(n_frames // 3 + 1, (2 * n_frames) // 3)
    z_r = np.full(n_frames, 0.06, dtype=np.float32)
    z_r[s0:s1] = 0.18
    x_r = np.zeros(n_frames, dtype=np.float32)
    x_r[s0:s1] = np.linspace(0.0, 0.12, s1 - s0, dtype=np.float32)
    x_r[s1:] = 0.12
    pos[:, 15] = np.stack([x_r, np.full(n_frames, -0.10), z_r], axis=1)
    pos[:, 16] = pos[:, 15] + [0.10, 0.0, -0.04]

    # Non-identity elbow rotations so motion is not treated as position-only.
    quats[:, 4] = np.array([0.0, -0.35, 0.0, np.sqrt(1.0 - 0.35**2)], dtype=np.float32)
    quats[:, 7] = np.array([0.0, -0.35, 0.0, np.sqrt(1.0 - 0.35**2)], dtype=np.float32)

    return Motion(name="walk_p2", hierarchy=hier, positions=pos, quaternions=quats, framerate=fps)


def _scaler_for_walk(motion: Motion) -> ScalerConfig:
    return ScalerConfig(
        human_height_assumption=1.7,
        model_height=1.5,
        root_trajectory_scale=1.0,
        joint_scales={b: 1.0 for b in motion.hierarchy.bone_names},
        joint_offsets={},
        root_joint="Hips",
    )


@pytest.mark.skipif(not frax_available(), reason="retarget-frax extra not installed")
def test_frax_pipeline_phase2_emr_single_batch_and_r2r_policies(tmp_path: Path):
    from hhtools.retarget.frax_backend import FraxPipeline
    from tests.retarget.frax_toy_robot import write_toy_robot

    toy = write_toy_robot(tmp_path, name="toy_p2_integration")
    motion = _make_walking_motion(n_frames=20, fps=30.0)
    scaler_cfg = _scaler_for_walk(motion)
    pipe_cfg = PipelineConfig(num_initialization_frames=0, num_stabilization_frames=0)

    # 1. Full Phase 2 EMR profile (H2R): 2-step QP + NoSlip+Plant + ArmFrames + SCA + weight norm.
    emr_cfg = FraxConfig.from_profile("emr", frame_bucket=32)
    pipe_emr = FraxPipeline(
        toy,
        scaler_config=scaler_cfg,
        pipeline_config=pipe_cfg,
        frax_config=emr_cfg,
    )
    res_single = pipe_emr.run(motion)
    meta = res_single.meta["frax"]
    assert res_single.joint_q.shape == (20, 7 + len(toy.dof_names()))
    assert np.all(np.isfinite(res_single.joint_q))
    assert meta["profile"] == "emr"
    assert meta["steps_per_frame"] == 2
    assert meta["is_r2r"] is False
    assert meta["nonfinite_fallback_frames"] == 0
    assert "no_slip+plant" in meta["constraints"]
    assert "resolved_qp_weights" in meta
    assert meta["preprocess_policy"]["enable_arm_frames"] is True
    assert meta["preprocess_policy"]["enable_stance_target_lock"] is True
    assert meta["preprocess_policy"]["enable_feet_stabilizer"] is False
    assert meta["postprocess_policy"]["enable_per_frame_foot_height_clamp"] is False
    assert "max_slack" in meta and meta["max_slack"] >= 0.0
    assert "mean_active_rows" in meta

    # 2. run_batch with SmoothState matches single-clip output cleanly.
    motion_short = _make_walking_motion(n_frames=12, fps=30.0)
    batch_res = pipe_emr.run_batch([motion, motion_short])
    assert len(batch_res) == 2
    assert batch_res[0].joint_q.shape == res_single.joint_q.shape
    assert batch_res[1].joint_q.shape == (12, 7 + len(toy.dof_names()))
    assert np.max(np.abs(batch_res[0].joint_q - res_single.joint_q)) < 1e-4

    # 3. R2R mode automatically disables arm_frames while keeping stance lock & NoSlip active.
    pipe_r2r = FraxPipeline(
        toy,
        scaler_config=scaler_cfg,
        pipeline_config=pipe_cfg,
        frax_config=emr_cfg,
        is_r2r=True,
    )
    res_r2r = pipe_r2r.run(motion)
    r2r_meta = res_r2r.meta["frax"]
    assert r2r_meta["is_r2r"] is True
    assert r2r_meta["preprocess_policy"]["enable_arm_frames"] is False
    assert r2r_meta["preprocess_policy"]["enable_stance_target_lock"] is True
    assert np.all(np.isfinite(res_r2r.joint_q))

    # 4. Default legacy config keeps steps_per_frame=1 and no EMR preprocess policy.
    pipe_leg = FraxPipeline(
        toy,
        scaler_config=scaler_cfg,
        pipeline_config=pipe_cfg,
        frax_config=FraxConfig(frame_bucket=32),
    )
    res_leg = pipe_leg.run(motion)
    leg_meta = res_leg.meta["frax"]
    assert leg_meta["profile"] == "legacy"
    assert leg_meta["steps_per_frame"] == 1
    assert "preprocess_policy" not in leg_meta
    assert "no_slip+plant" not in leg_meta["constraints"]


def test_cli_retarget_exposes_frax_profile_option():
    from typer.testing import CliRunner

    from hhtools.cli.retarget import app

    res = CliRunner().invoke(app, ["run", "--help"])
    assert res.exit_code == 0
    assert "--frax-profile" in res.output
