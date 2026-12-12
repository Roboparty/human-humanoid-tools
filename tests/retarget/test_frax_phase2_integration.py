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
def test_window_experiments_preserve_main_solve_inputs_and_ankle_mapping(tmp_path: Path):
    from hhtools.retarget.frax_backend import FraxPipeline
    from tests.retarget.frax_toy_robot import write_toy_robot

    toy = write_toy_robot(tmp_path, name="toy_swing_recovery")
    motion = _make_walking_motion(n_frames=30, fps=30.0)

    def prepare(**overrides):
        pipe = FraxPipeline(
            toy,
            scaler_config=_scaler_for_walk(motion),
            pipeline_config=PipelineConfig(num_initialization_frames=0, num_stabilization_frames=0),
            frax_config=FraxConfig.from_profile("emr", frame_bucket=32, **overrides),
        )
        m = pipe._preprocess_source_motion(motion)
        return pipe, pipe._clip_job(m, pipe._prepare_solver_targets(m), "")

    _, base = prepare(window_repair=False, support_liftoff_velocity_weight=0)
    pipe, swing = prepare(
        support_liftoff_velocity_weight=0,
        window_repair=True,
        window_repair_weak_support=True,
        window_repair_lazy_qp=True,
        window_repair_ankle_jerk_weight=12,
    )
    assert base.frames.keys() == swing.frames.keys()
    for key, arr in base.frames.items():
        np.testing.assert_array_equal(arr, swing.frames[key])
    result = pipe.run(motion)
    assert np.isfinite(result.joint_q).all()
    stats = result.meta["frax"]
    assert stats["nonfinite_fallback_frames"] == 0
    settings = stats["window_repair"]["settings"]
    assert settings["weak_support"] and settings["ankle_jerk_weight"] == 12
    assert settings["lazy_qp"]
    assert {a[0] for a in settings["ankle_frames"]} == {0, 1}

    pipe, lift = prepare()
    assert "liftoff_xy" not in base.frames
    for key, arr in base.frames.items():
        np.testing.assert_array_equal(arr, lift.frames[key])
    weights = lift.frames["liftoff_xy"][:, :, 2]
    assert weights.max() == pytest.approx(4.0)
    assert not weights[lift.frames["support_mode"][:, 1] != 0].any()
    assert not weights[motion.num_frames :].any()
    result = pipe.run(motion)
    assert np.isfinite(result.joint_q).all()
    assert result.meta["frax"]["nonfinite_fallback_frames"] == 0
    assert result.meta["frax"]["support_liftoff_velocity_weight"] == 4.0
    _, off = prepare(contact_mode="off", support_liftoff_velocity_weight=4.0)
    assert "liftoff_xy" not in off.frames


@pytest.mark.skipif(not frax_available(), reason="retarget-frax extra not installed")
@pytest.mark.parametrize("fps", [30, 60, 120, 240])
def test_liftoff_reference_respects_sides_duration_and_substeps(fps):
    from hhtools.retarget.frax_backend.pipeline import _liftoff_xy_reference

    pos = np.zeros((40, 3, 3))
    pos[:, 1] = np.arange(len(pos))[:, None] * np.array([1, -2, 9]) / fps
    modes = np.zeros((len(pos), 2), dtype=int)
    modes[1:3, 0] = [1, 2]  # A roll within stance is not a lift.
    modes[4, 0] = 1  # Interrupt the first swing after a single frame.
    ref = _liftoff_xy_reference(pos, modes, (1, 0), fps, steps=2, weight=4.0)
    n = round(0.1 * fps)
    assert not ref[:, [0, 2]].any()
    assert not ref[:3].any() and not ref[4].any() and not ref[5 + n :].any()
    np.testing.assert_allclose(ref[3, 1], [0.5, -1.0, 4.0 * (30 / fps) ** 2])
    np.testing.assert_allclose(ref[5, 1], ref[3, 1])
    assert np.all(np.diff(ref[5 : 6 + n, 1, 2]) < 0)


@pytest.mark.skipif(not frax_available(), reason="retarget-frax extra not installed")
@pytest.mark.parametrize("contact_mode", ["off", None], ids=["phase2", "default"])
def test_frax_pipeline_phase2_emr_single_batch_and_r2r_policies(
    tmp_path: Path, contact_mode: str | None
):
    from hhtools.retarget.frax_backend import FraxPipeline
    from tests.retarget.frax_toy_robot import write_toy_robot

    toy = write_toy_robot(tmp_path, name="toy_p2_integration")
    motion = _make_walking_motion(n_frames=20, fps=30.0)
    scaler_cfg = _scaler_for_walk(motion)
    pipe_cfg = PipelineConfig(num_initialization_frames=0, num_stabilization_frames=0)

    # 1. Full Phase 2 EMR profile (H2R): 2-step QP + NoSlip+Plant + ArmFrames + SCA + weight norm.
    emr_cfg = FraxConfig.from_profile("emr", frame_bucket=32, contact_mode=contact_mode)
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
    assert np.isfinite(meta["max_slack"])
    assert meta["safety_max_slack"] < 0.05
    assert meta["max_slack"] == max(meta["contact_max_slack"], meta["safety_max_slack"])
    if contact_mode == "off":
        # Preserve the Phase 2 bound for the original set of inequalities.
        assert "support_contact" not in meta["constraints"]
        assert meta["max_slack"] < 0.05
    else:
        # The maximum now includes the extra elastic contact velocity rows.
        assert meta["contact_mode"] == "support"
        assert "support_contact" in meta["constraints"]
        assert meta["qp_converged_ratio"] == 1.0
        assert meta["contact_max_slack"] < 0.13

    assert "mean_active_rows" in meta and meta["mean_active_rows"] >= 0.0
    # Astra P2-provenance: complete config & pre-solve datum provenance recorded.
    assert "floor_margin" in meta
    assert "self_collision_rows" in meta
    assert "floor_body_rows_per_link" in meta
    assert "joint_regularization" in meta
    assert "pre_solve_datum_shift_m" in meta
    assert meta["has_credible_foot_stance"] is True

    # 2. run_batch with SmoothState matches single-clip output AND carries rich diagnostics.
    motion_short = _make_walking_motion(n_frames=12, fps=30.0)
    batch_res = pipe_emr.run_batch([motion, motion_short])
    assert len(batch_res) == 2
    assert batch_res[0].joint_q.shape == res_single.joint_q.shape
    assert batch_res[1].joint_q.shape == (12, 7 + len(toy.dof_names()))
    assert np.max(np.abs(batch_res[0].joint_q - res_single.joint_q)) < 1e-4
    bmeta = batch_res[0].meta["frax"]
    assert "max_slack" in bmeta and np.isfinite(bmeta["max_slack"])
    assert "mean_active_rows" in bmeta
    assert bmeta["nonfinite_fallback_frames"] == 0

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
    import re

    from typer.testing import CliRunner

    from hhtools.cli.retarget import app

    cli_env = {"NO_COLOR": "1", "TERM": "dumb", "COLUMNS": "200"}
    res = CliRunner().invoke(app, ["run", "--help"], env=cli_env)
    assert res.exit_code == 0
    plain_help = re.sub(r"\x1b\[[0-9;]*m", "", res.output)
    assert "--frax-profile" in plain_help

    # Opus Nit: invalid --frax-profile fails cleanly with BadParameter (no uncaught traceback).
    bad = CliRunner().invoke(
        app,
        [
            "run",
            "dummy.npz",
            "--robot",
            "nonexistent",
            "-o",
            "out.csv",
            "--backend",
            "frax",
            "--frax-profile",
            "bogus_profile",
        ],
        env=cli_env,
    )
    assert bad.exit_code != 0
    plain_bad = re.sub(r"\x1b\[[0-9;]*m", "", bad.output)
    assert "bogus_profile" in plain_bad or "frax-profile" in plain_bad
    assert "Traceback" not in plain_bad


@pytest.mark.skipif(not frax_available(), reason="retarget-frax extra not installed")
def test_phase2_fixed_sole_link_ground_datum_and_spheres_fallback(tmp_path: Path):
    """Fixed sole child keeps NoSlip/datum; spheres+stance still computes sole datum."""
    from dataclasses import replace

    from hhtools.retarget.frax_backend import FraxPipeline
    from hhtools.retarget.frax_backend.pipeline import _foot_support_points_by_side
    from tests.retarget.frax_toy_robot import write_toy_robot

    # 1. Fixed child sole link merged into parent foot body (Astra P1-5).
    toy = write_toy_robot(tmp_path, name="toy_fixed_sole")
    urdf_path = Path(toy.preset.urdf_path)
    urdf_txt = urdf_path.read_text(encoding="utf-8")
    extra_soles = """
  <link name="left_sole_pad">
    <inertial><origin xyz="0 0 0"/><mass value="0.05"/>
      <inertia ixx="1e-4" ixy="0" ixz="0" iyy="1e-4" iyz="0" izz="1e-4"/>
    </inertial>
  </link>
  <joint name="left_sole_fixed" type="fixed">
    <parent link="left_foot_link"/><child link="left_sole_pad"/>
    <origin xyz="0 0 -0.02"/>
  </joint>
  <link name="right_sole_pad">
    <inertial><origin xyz="0 0 0"/><mass value="0.05"/>
      <inertia ixx="1e-4" ixy="0" ixz="0" iyy="1e-4" iyz="0" izz="1e-4"/>
    </inertial>
  </link>
  <joint name="right_sole_fixed" type="fixed">
    <parent link="right_foot_link"/><child link="right_sole_pad"/>
    <origin xyz="0 0 -0.02"/>
  </joint>
</robot>
"""
    urdf_path.write_text(urdf_txt.replace("</robot>", extra_soles), encoding="utf-8")

    from hhtools.robot.loader import load_robot

    preset_fixed = replace(
        toy.preset,
        feet={"left_contact_link": "left_sole_pad", "right_contact_link": "right_sole_pad"},
    )
    toy_fixed = load_robot(preset_fixed)
    motion = _make_walking_motion(n_frames=16, fps=30.0)
    scaler_cfg = _scaler_for_walk(motion)
    pipe_cfg = PipelineConfig(num_initialization_frames=0, num_stabilization_frames=0)

    emr_cfg = FraxConfig.from_profile("emr", frame_bucket=32)
    pipe = FraxPipeline(
        toy_fixed, scaler_config=scaler_cfg, pipeline_config=pipe_cfg, frax_config=emr_cfg
    )
    left_sup, right_sup = _foot_support_points_by_side(toy_fixed, pipe.frax_model)
    assert left_sup is not None and right_sup is not None
    assert pipe._ankle_target_to_sole_z_by_side[0] is not None
    assert pipe._ankle_target_to_sole_z_by_side[1] is not None
    res = pipe.run(motion)
    assert "no_slip+plant" in res.meta["frax"]["constraints"]

    # 2. Opus P1-2: emr + floor_mode="spheres" STILL computes ankle-to-sole datum!
    spheres_emr = FraxConfig.from_profile("emr", floor_mode="spheres", frame_bucket=32)
    pipe_sph = FraxPipeline(
        toy_fixed, scaler_config=scaler_cfg, pipeline_config=pipe_cfg, frax_config=spheres_emr
    )
    assert pipe_sph._ankle_target_to_sole_z_by_side[0] is not None
    assert pipe_sph._frax_preprocess_policy.enable_feet_stabilizer is False


@pytest.mark.skipif(not frax_available(), reason="retarget-frax extra not installed")
def test_phase2_flight_preservation_and_single_vs_batch_fallback_parity(tmp_path: Path):
    """Astra P1-3 & P1-7: airborne clip is not slammed to floor; batch detects injected NaN."""
    from hhtools.retarget.frax_backend import FraxPipeline
    from tests.retarget.frax_toy_robot import write_toy_robot

    toy = write_toy_robot(tmp_path, name="toy_flight_batch")
    motion_walk = _make_walking_motion(n_frames=16, fps=30.0)
    scaler_cfg = _scaler_for_walk(motion_walk)
    pipe_cfg = PipelineConfig(num_initialization_frames=0, num_stabilization_frames=0)
    emr_cfg = FraxConfig.from_profile("emr", frame_bucket=32)
    pipe = FraxPipeline(
        toy, scaler_config=scaler_cfg, pipeline_config=pipe_cfg, frax_config=emr_cfg
    )

    # 1. Pure flight clips via public run() with declared source_floor_z_world=0.0 (Astra R2 P1-3):
    # (a) +0.12 m hover under default EMR (points) preserves flight with zero downward shift.
    flight_12_pos = motion_walk.positions.copy()
    flight_12_pos[:, :, 2] += 0.12
    flight_12_motion = Motion(
        name="flight_12cm",
        hierarchy=motion_walk.hierarchy,
        positions=flight_12_pos,
        quaternions=motion_walk.quaternions.copy(),
        framerate=30.0,
        meta={"source_floor_z_world": 0.0},
    )
    res_ground = pipe.run(motion_walk)
    res_flight_12 = pipe.run(flight_12_motion)
    assert res_flight_12.meta["frax"]["has_credible_foot_stance"] is False
    assert res_flight_12.meta["frax"]["pre_solve_datum_shift_m"] == pytest.approx(0.0, abs=1e-6)
    assert float(res_flight_12.meta.get("clip_floor_snap_m", 0.0)) >= 0.0
    assert (
        float(np.mean(res_flight_12.joint_q[:, 2]))
        > float(np.mean(res_ground.joint_q[:, 2])) + 0.08
    )

    # (b) +0.65 m hover AND -0.03 m underground under EMR + floor_mode="spheres" using
    # visual foot meshes (toy_humanoid_urdf_with_visuals) so clip_ground_snap measures soles!
    from tests.retarget.frax_toy_robot import toy_humanoid_urdf_with_visuals

    toy_vis = write_toy_robot(
        tmp_path / "vis",
        urdf=toy_humanoid_urdf_with_visuals(),
        name="toy_flight_spheres_vis",
    )
    pipe_sph = FraxPipeline(
        toy_vis,
        scaler_config=scaler_cfg,
        pipeline_config=pipe_cfg,
        frax_config=FraxConfig.from_profile("emr", floor_mode="spheres", frame_bucket=32),
    )
    flight_65_pos = motion_walk.positions.copy()
    flight_65_pos[:, :, 2] += 0.65
    flight_65_motion = Motion(
        name="flight_65cm_spheres",
        hierarchy=motion_walk.hierarchy,
        positions=flight_65_pos,
        quaternions=motion_walk.quaternions.copy(),
        framerate=30.0,
        meta={"source_floor_z_world": 0.0},
    )
    res_flight_sph = pipe_sph.run(flight_65_motion)
    assert res_flight_sph.meta["frax"]["has_credible_foot_stance"] is False
    assert res_flight_sph.meta.get("flight_preserved") is True
    assert not res_ground.meta.get("flight_preserved")
    assert float(res_flight_sph.meta.get("clip_floor_snap_m", 0.0)) == pytest.approx(0.0, abs=1e-6)
    assert float(np.mean(res_flight_sph.joint_q[:, 2])) > 1.35

    # Astra R4/R5 P1: live export/playback AND CSV export -> reload -> playback round-trip
    # MUST preserve flight_preserved with zero downward shift!
    from hhtools.core.grounding import is_meta_flag_true
    from hhtools.io.export_bundle import bake_export_root_z, write_retarget_export_bundle
    from hhtools.io.r2r_export_bundle import write_r2r_export_bundle
    from hhtools.io.scene_serialize import (
        constant_playback_mesh_z_lift,
        serialize_robot_trajectory,
    )
    from hhtools.retarget.robot_to_robot import (
        load_source_trajectory,
        trajectory_to_retargeted_motion,
    )

    assert is_meta_flag_true({"flight_preserved": "True"}, "flight_preserved") is True
    assert is_meta_flag_true({"flight_preserved": "False"}, "flight_preserved") is False
    assert is_meta_flag_true({"flight_preserved": np.bool_(True)}, "flight_preserved") is True
    assert is_meta_flag_true({"flight_preserved": float("nan")}, "flight_preserved") is False
    baked_q_h2r, lift_h2r = bake_export_root_z(
        toy_vis, res_flight_sph, source_motion=flight_65_motion
    )
    assert lift_h2r == pytest.approx(0.0, abs=1e-9)
    assert np.array_equal(baked_q_h2r, res_flight_sph.joint_q)
    assert constant_playback_mesh_z_lift(toy_vis, res_flight_sph) == pytest.approx(0.0, abs=1e-9)
    pb_h2r = serialize_robot_trajectory(toy_vis, res_flight_sph)
    assert all(f["mesh_z_lift"] == pytest.approx(0.0, abs=1e-9) for f in pb_h2r["frames"])

    # H2R bundle CSV + PKL write -> reload -> default playback preserve exact flight altitude!
    for exp_fmt in ("csv", "pkl"):
        h2r_out = write_retarget_export_bundle(
            res_flight_sph,
            toy_vis,
            flight_65_motion,
            tmp_path / f"export_h2r_{exp_fmt}",
            stem="flight_h2r",
            fps=None,
            fmt=exp_fmt,
            backend="frax",
            resample_fn=lambda ret, _fps: (ret.joint_q, ret.sample_rate),
        )
        h2r_traj = load_source_trajectory(h2r_out, source_model=toy_vis)
        assert np.allclose(h2r_traj.joint_q[:, 2], res_flight_sph.joint_q[:, 2], atol=1e-5)
        h2r_reloaded = trajectory_to_retargeted_motion(toy_vis, h2r_traj, name="flight_h2r")
        assert h2r_reloaded.meta.get("flight_preserved") is True
        pb_h2r_reload = serialize_robot_trajectory(toy_vis, h2r_reloaded)
        assert all(
            f["mesh_z_lift"] == pytest.approx(0.0, abs=1e-9) for f in pb_h2r_reload["frames"]
        )

    # Astra R6 P1: headerless CSV export MUST reject flight_preserved clips (lossy on reopen),
    # while grounded clips still export cleanly with csv_header=False.
    from hhtools.io.robot_csv import save_robot_csv

    with pytest.raises(ValueError, match="flight_preserved"):
        write_retarget_export_bundle(
            res_flight_sph,
            toy_vis,
            flight_65_motion,
            tmp_path / "export_h2r_nohdr",
            stem="flight_h2r",
            fps=None,
            fmt="csv",
            backend="frax",
            csv_header=False,
            resample_fn=lambda ret, _fps: (ret.joint_q, ret.sample_rate),
        )
    assert not (tmp_path / "export_h2r_nohdr").exists()
    with pytest.raises(ValueError, match="flight_preserved"):
        save_robot_csv(
            tmp_path / "direct_nohdr.csv",
            robot=toy_vis,
            joint_q=res_flight_sph.joint_q,
            sample_rate=res_flight_sph.sample_rate,
            meta={"flight_preserved": True},
            include_header=False,
        )
    assert not (tmp_path / "direct_nohdr.csv").exists()
    grounded_nohdr = write_retarget_export_bundle(
        res_ground,
        toy,
        motion_walk,
        tmp_path / "export_ground_nohdr",
        stem="ground_h2r",
        fps=None,
        fmt="csv",
        backend="frax",
        csv_header=False,
        resample_fn=lambda ret, _fps: (ret.joint_q, ret.sample_rate),
    )
    assert grounded_nohdr.exists()

    # Astra R6 P2 & Opus R6 P2: numeric true flag (1.0) canonicalizes to "True" on export,
    # and string "False" for grounding flags is never treated as truthy.
    import dataclasses as _dc

    res_num_flight = _dc.replace(
        res_flight_sph, meta={**res_flight_sph.meta, "flight_preserved": 1.0}
    )
    h2r_num_pkl = write_retarget_export_bundle(
        res_num_flight,
        toy_vis,
        flight_65_motion,
        tmp_path / "export_h2r_num_pkl",
        stem="flight_h2r_num",
        fps=None,
        fmt="pkl",
        backend="frax",
        resample_fn=lambda ret, _fps: (ret.joint_q, ret.sample_rate),
    )
    h2r_num_traj = load_source_trajectory(h2r_num_pkl, source_model=toy_vis)
    assert h2r_num_traj.meta.get("flight_preserved") == "True"
    h2r_num_reloaded = trajectory_to_retargeted_motion(toy_vis, h2r_num_traj, name="flight_num")
    assert h2r_num_reloaded.meta.get("flight_preserved") is True
    pb_num = serialize_robot_trajectory(toy_vis, h2r_num_reloaded)
    assert all(f["mesh_z_lift"] == pytest.approx(0.0, abs=1e-9) for f in pb_num["frames"])

    res_str_false = _dc.replace(
        res_flight_sph,
        meta={"terrain_grounded": "False", "objects_grounded": "False", "sole_grounded": "False"},
    )
    _bq_sf, lift_sf = bake_export_root_z(toy_vis, res_str_false, source_motion=flight_65_motion)
    assert abs(lift_sf) > 0.1
    pb_sf = serialize_robot_trajectory(toy_vis, res_str_false)
    assert abs(pb_sf["frames"][0]["mesh_z_lift"]) > 0.1

    # Underground pose with no credible stance MUST still be lifted upward (delta < 0 allowed!).
    jq_under = res_flight_sph.joint_q[:4].copy()
    snapped_base, _delta_base, meas_base = pipe_sph._apply_clip_floor_snap(jq_under)
    assert meas_base is True
    jq_buried = snapped_base.copy()
    jq_buried[:, 2] -= 0.03  # push soles 30 mm below floor z=0
    pipe_sph._active_has_credible_foot_stance = False
    try:
        lifted, delta_up, meas_up = pipe_sph._apply_clip_floor_snap(jq_buried)
    finally:
        pipe_sph._active_has_credible_foot_stance = None
    assert meas_up is True
    assert delta_up < -0.02
    assert float(np.mean(lifted[:, 2] - jq_buried[:, 2])) > 0.02

    # (c) Tall-sole R2R source (d_src=0.16 m) detects stance grounded & rejects +0.12 m hover.
    r2r_pipe = FraxPipeline(
        toy_vis,
        scaler_config=scaler_cfg,
        pipeline_config=pipe_cfg,
        frax_config=emr_cfg,
        is_r2r=True,
    )
    tall_pos = motion_walk.positions.copy()
    tall_pos[:, :, 2] += 0.10  # ankles move from 0.06 m -> 0.16 m (matching d_src = 0.16 m)
    tall_grounded = Motion(
        name="r2r_tall_sole_grounded",
        hierarchy=motion_walk.hierarchy,
        positions=tall_pos,
        quaternions=motion_walk.quaternions.copy(),
        framerate=30.0,
        meta={
            "source_floor_z_world": 0.0,
            "robot_to_robot_source_sole_thickness_m": 0.16,
        },
    )
    res_tall_g = r2r_pipe.run(tall_grounded)
    assert res_tall_g.meta["frax"]["has_credible_foot_stance"] is True
    assert not res_tall_g.meta.get("flight_preserved")
    tall_air_pos = tall_pos.copy()
    tall_air_pos[:, :, 2] += 0.12  # hover 12 cm above declared floor (ankles at 0.28 m)
    tall_air = Motion(
        name="r2r_tall_sole_airborne",
        hierarchy=motion_walk.hierarchy,
        positions=tall_air_pos,
        quaternions=motion_walk.quaternions.copy(),
        framerate=30.0,
        meta={
            "source_floor_z_world": 0.0,
            "robot_to_robot_source_sole_thickness_m": 0.16,
        },
    )
    res_tall_air = r2r_pipe.run(tall_air)
    assert res_tall_air.meta["frax"]["has_credible_foot_stance"] is False
    assert res_tall_air.meta.get("flight_preserved") is True
    baked_q_r2r, lift_r2r = bake_export_root_z(toy_vis, res_tall_air, source_motion=tall_air)
    assert lift_r2r == pytest.approx(0.0, abs=1e-9)
    assert np.array_equal(baked_q_r2r, res_tall_air.joint_q)
    assert constant_playback_mesh_z_lift(toy_vis, res_tall_air) == pytest.approx(0.0, abs=1e-9)
    pb_r2r = serialize_robot_trajectory(toy_vis, res_tall_air)
    assert all(f["mesh_z_lift"] == pytest.approx(0.0, abs=1e-9) for f in pb_r2r["frames"])

    # R2R bundle CSV + PKL write -> reload -> default playback preserve exact flight altitude!
    for exp_fmt in ("csv", "pkl"):
        r2r_out = write_r2r_export_bundle(
            res_tall_air,
            toy_vis,
            tall_air,
            scene_scale_ratio=1.0,
            entry={"has_scene": False},
            out_root=tmp_path / f"export_r2r_{exp_fmt}",
            stem="r2r_air",
            fps=None,
            fmt=exp_fmt,
            resample_fn=lambda ret, _fps: (ret.joint_q, ret.sample_rate),
        )
        r2r_traj = load_source_trajectory(r2r_out, source_model=toy_vis)
        assert np.allclose(r2r_traj.joint_q[:, 2], res_tall_air.joint_q[:, 2], atol=1e-5)
        r2r_reloaded = trajectory_to_retargeted_motion(toy_vis, r2r_traj, name="r2r_air")
        assert r2r_reloaded.meta.get("flight_preserved") is True
        pb_r2r_reload = serialize_robot_trajectory(toy_vis, r2r_reloaded)
        assert all(
            f["mesh_z_lift"] == pytest.approx(0.0, abs=1e-9) for f in pb_r2r_reload["frames"]
        )

    # Astra R6 P1 & P2 on R2R bundle: reject csv_header=False on flight_preserved,
    # and canonicalize numeric 1.0 across both R2R CSV and R2R PKL exports.
    with pytest.raises(ValueError, match="flight_preserved"):
        write_r2r_export_bundle(
            res_tall_air,
            toy_vis,
            tall_air,
            scene_scale_ratio=1.0,
            entry={"has_scene": False},
            out_root=tmp_path / "export_r2r_nohdr",
            stem="r2r_air",
            fps=None,
            fmt="csv",
            csv_header=False,
            resample_fn=lambda ret, _fps: (ret.joint_q, ret.sample_rate),
        )
    assert not (tmp_path / "export_r2r_nohdr").exists()
    res_r2r_num = _dc.replace(res_tall_air, meta={**res_tall_air.meta, "flight_preserved": 1.0})
    for exp_fmt in ("csv", "pkl"):
        r2r_num_out = write_r2r_export_bundle(
            res_r2r_num,
            toy_vis,
            tall_air,
            scene_scale_ratio=1.0,
            entry={"has_scene": False},
            out_root=tmp_path / f"export_r2r_num_{exp_fmt}",
            stem="r2r_air_num",
            fps=None,
            fmt=exp_fmt,
            resample_fn=lambda ret, _fps: (ret.joint_q, ret.sample_rate),
        )
        r2r_num_traj = load_source_trajectory(r2r_num_out, source_model=toy_vis)
        assert r2r_num_traj.meta.get("flight_preserved") == "True"
        r2r_num_reloaded = trajectory_to_retargeted_motion(toy_vis, r2r_num_traj, name="r2r_num")
        assert r2r_num_reloaded.meta.get("flight_preserved") is True
        pb_r2r_num = serialize_robot_trajectory(toy_vis, r2r_num_reloaded)
        assert all(f["mesh_z_lift"] == pytest.approx(0.0, abs=1e-9) for f in pb_r2r_num["frames"])

    # 1c. Single NaN ankle sample inside a stationary stance does not freeze clip (Astra R2 P1-1).
    nan_ank_pos = motion_walk.positions.copy()
    nan_ank_pos[:, 11, 0] = 0.0  # hold left ankle stationary so gap-bridging covers frame 8
    nan_ank_pos[8, 11, 0] = np.nan
    motion_nan_ank = Motion(
        name="walk_one_nan_ankle",
        hierarchy=motion_walk.hierarchy,
        positions=nan_ank_pos,
        quaternions=motion_walk.quaternions.copy(),
        framerate=30.0,
    )
    res_nan_ank = pipe.run(motion_nan_ank)
    assert np.all(np.isfinite(res_nan_ank.joint_q))
    assert res_nan_ank.meta["frax"]["nonfinite_fallback_frames"] <= 2
    unique_poses = np.unique(np.round(res_nan_ank.joint_q, 4), axis=0)
    assert len(unique_poses) >= motion_walk.num_frames - 2

    # 1d. 1-frame clip with finite pelvis + NaN non-pelvis target reports init failure.
    one_pos = motion_walk.positions[:1].copy()
    one_pos[0, 5, 0] = np.nan  # LeftHand X is NaN while pelvis & rest stay finite
    motion_one_bad = Motion(
        name="one_frame_bad_hand",
        hierarchy=motion_walk.hierarchy,
        positions=one_pos,
        quaternions=motion_walk.quaternions[:1].copy(),
        framerate=30.0,
    )
    res_one_bad = pipe.run(motion_one_bad)
    assert np.all(np.isfinite(res_one_bad.joint_q))
    assert res_one_bad.meta["frax"]["init_fallback"] == 1
    assert res_one_bad.meta["frax"]["init_converged"] is False
    assert res_one_bad.meta["frax"]["nonfinite_fallback_frames"] >= 1

    # 2. Single-clip vs run_batch NaN fallback diagnostic parity (Astra P1-7).
    poison_pos = motion_walk.positions.copy()
    poison_pos[6, 0, :] = np.nan
    motion_poison = Motion(
        name="walk_poison",
        hierarchy=motion_walk.hierarchy,
        positions=poison_pos,
        quaternions=motion_walk.quaternions.copy(),
        framerate=30.0,
    )
    res_single_bad = pipe.run(motion_poison)
    batch_pair = pipe.run_batch([motion_walk, motion_poison])
    assert res_single_bad.meta["frax"]["nonfinite_fallback_frames"] >= 1
    assert batch_pair[0].meta["frax"]["nonfinite_fallback_frames"] == 0
    assert (
        batch_pair[1].meta["frax"]["nonfinite_fallback_frames"]
        == res_single_bad.meta["frax"]["nonfinite_fallback_frames"]
    )
    assert np.all(np.isfinite(batch_pair[1].joint_q))


@pytest.mark.skipif(not frax_available(), reason="retarget-frax extra not installed")
def test_phase2_calibrated_r_body_rest_rmat_and_r2r_mutual_exclusion(tmp_path: Path):
    """Astra P1-1 & P2-config: distinct r_body closes calibrated FK; R2R rejects dual args."""
    from dataclasses import replace

    from hhtools.retarget.calibration.calibration import (
        RobotRetargetCalibration,
        build_scaler_config_soma_style,
    )
    from hhtools.retarget.frax_backend import FraxPipeline
    from hhtools.retarget.newton_basic.rest_pose import rest_pose_from_motion
    from hhtools.retarget.robot_to_robot import retarget_robot_to_robot
    from hhtools.robot.loader import load_robot
    from tests.retarget.frax_toy_robot import write_toy_robot

    # Build toy robot with a fixed child link rotated 45 deg around Z as r_body != t_body!
    toy_base = write_toy_robot(tmp_path, name="toy_rbody")
    urdf_path = Path(toy_base.preset.urdf_path)
    urdf_txt = urdf_path.read_text(encoding="utf-8")
    rot_child = """
  <link name="left_upper_arm_rot_frame">
    <inertial><origin xyz="0 0 0"/><mass value="0.01"/>
      <inertia ixx="1e-5" ixy="0" ixz="0" iyy="1e-5" iyz="0" izz="1e-5"/>
    </inertial>
    <visual><geometry><sphere radius="0.01"/></geometry></visual>
  </link>
  <joint name="left_upper_arm_rot_fixed" type="fixed">
    <parent link="left_upper_arm_link"/><child link="left_upper_arm_rot_frame"/>
    <origin xyz="0 0 0" rpy="0.4 -0.3 0.8"/>
  </joint>
</robot>
"""
    urdf_path.write_text(urdf_txt.replace("</robot>", rot_child), encoding="utf-8")
    new_ik = dict(toy_base.preset.ik_map)
    new_ik["left_shoulder"] = {
        "t_body": "left_upper_arm_link",
        "r_body": "left_upper_arm_rot_frame",
        "t_offset": [0.10, 0.0, 0.0],
        "t_weight": 1.0,
        "r_weight": 1.0,
    }
    toy_r = load_robot(replace(toy_base.preset, ik_map=new_ik))

    motion = _make_walking_motion(n_frames=6, fps=30.0)
    # Construct calibrated SourceRestPose from frame 0 with heterogeneous shoulder/elbow frames.
    r_sh = np.array([0.2, -0.3, 0.4, 0.842615], dtype=np.float32)
    r_sh /= np.linalg.norm(r_sh)
    r_el = np.array([-0.4, 0.5, -0.2, 0.741620], dtype=np.float32)
    r_el /= np.linalg.norm(r_el)
    q_rest = motion.quaternions[0].copy()
    q_rest[3] = r_sh  # LeftArm
    q_rest[4] = r_el  # LeftForeArm
    motion.quaternions[:] = q_rest[None, :, :]
    rest_pose = rest_pose_from_motion(motion, frame=0, source_tag="test_rest")
    # Pronate forearm on frames 1..5 so rest != every frame (Opus P2-1).
    q_pron = np.array([0.0, 0.0, np.sin(np.pi / 4.0), np.cos(np.pi / 4.0)], dtype=np.float32)
    motion.quaternions[1:, 4] = Q.multiply(q_pron[None, :], motion.quaternions[1:, 4])
    cal = RobotRetargetCalibration(
        robot=toy_r.preset.name,
        reference="lafan_bvh",
        calibrated_joint_q=toy_r.zero_configuration(),
    )
    scaler_cfg = build_scaler_config_soma_style(cal, toy_r, rest_pose, reference_motion=motion)
    assert scaler_cfg.source_rest_pose is rest_pose
    from hhtools.retarget.newton_basic.scaler import adapt_scaler_config_for_hierarchy

    adapted = adapt_scaler_config_for_hierarchy(scaler_cfg, motion.hierarchy)
    assert adapted.source_rest_pose is rest_pose

    pipe = FraxPipeline(
        toy_r,
        scaler_config=scaler_cfg,
        human_height=scaler_cfg.human_height_assumption,
        pipeline_config=PipelineConfig(num_initialization_frames=0, num_stabilization_frames=0),
        frax_config=FraxConfig.from_profile("emr", frame_bucket=16),
    )
    # Run the actual production front half (_preprocess_source_motion -> scaler -> _clip_job).
    pre_m = pipe._preprocess_source_motion(motion)
    prepared = pipe._prepare_solver_targets(pre_m)
    job = pipe._clip_job(pre_m, prepared, "")
    ls_col = next(
        i for i, e in enumerate(pipe.ik_mapping.entries) if e.canonical_name == "left_shoulder"
    )
    # Compare emitted frames["rmat"] at rest against FRAX robot FK of r_body!
    import jax.numpy as jnp

    j_r, T_r = pipe.frax_model.link_frame("left_upper_arm_rot_frame")
    j_t, T_t = pipe.frax_model.link_frame("left_upper_arm_link")
    j_h, T_h = pipe.frax_model.link_frame(toy_r.base_link)
    q0 = jnp.asarray(pipe.frax_model.robot.default_configuration, dtype=jnp.float64)
    tfs0 = np.asarray(pipe.frax_model.robot.joint_to_world_transforms(q0), dtype=np.float64)
    expected_rmat = tfs0[j_r, :3, :3] @ T_r[:3, :3]
    actual_rmat = job.frames["rmat"][0, ls_col]
    assert np.allclose(actual_rmat, expected_rmat, atol=1e-3)
    # Astra P2-2: calibrated shoulder target includes t_offset = [0.10, 0, 0] in t_body frame.
    hips_col = next(i for i, e in enumerate(pipe.ik_mapping.entries) if e.canonical_name == "hips")
    world_t = tfs0[j_t] @ T_t
    world_h = tfs0[j_h] @ T_h
    expected_rel_pos = (
        world_t[:3, 3] + world_t[:3, :3] @ np.array([0.10, 0.0, 0.0]) - world_h[:3, 3]
    )
    actual_rel_pos = job.frames["pos"][0, ls_col] - job.frames["pos"][0, hips_col]
    assert np.allclose(actual_rel_pos, expected_rel_pos, atol=1e-4)

    # R2R rejects simultaneous frax_config and frax_profile.
    with pytest.raises(ValueError, match="not both"):
        retarget_robot_to_robot(
            source_model=toy_base,
            target_model=toy_base,
            calibrated_joint_q=toy_base.zero_configuration(),
            source_motion=motion,
            backend="frax",
            frax_config=FraxConfig(),
            frax_profile="emr",
        )

    # Astra P2-homogeneity (R1 & R2): scaling all configured task weights by alpha preserves
    # the full EMR pipeline solution even with smooth_joint_filter_weight > 0 AND lateral
    # shoulder narrowing overrides!
    narrow_yaml = tmp_path / "narrow_robot.yaml"
    narrow_yaml.write_text(
        "retarget:\n  joint_scale_multipliers:\n    left_shoulder: 0.25\n",
        encoding="utf-8",
    )

    def _run_scaled_pipeline(alpha: float) -> tuple[np.ndarray, np.ndarray]:
        ik_scaled = {}
        for canon, spec in toy_base.preset.ik_map.items():
            if isinstance(spec, dict):
                t_b = spec.get("t_body") or spec.get("link")
                r_b = spec.get("r_body") or t_b
                tw = float(spec.get("t_weight", 1.0)) * alpha
                rw = float(spec.get("r_weight", 1.0)) * alpha
            else:
                t_b = r_b = str(spec)
                tw = rw = float(alpha)
            ik_scaled[canon] = {"t_body": t_b, "r_body": r_b, "t_weight": tw, "r_weight": rw}
        toy_s = load_robot(
            replace(
                toy_base.preset,
                ik_map=ik_scaled,
                meta={**dict(toy_base.preset.meta), "yaml_path": str(narrow_yaml)},
            )
        )
        from hhtools.robot.retarget_profile import joint_scale_narrowing_ratios

        ratios = joint_scale_narrowing_ratios(toy_s.preset, robot_model=toy_s)
        assert ratios.get("left_shoulder", 1.0) < 1.0
        p_s = FraxPipeline(
            toy_s,
            scaler_config=_scaler_for_walk(motion),
            pipeline_config=PipelineConfig(
                num_initialization_frames=0,
                num_stabilization_frames=0,
                smooth_joint_filter_weight=5.5,
            ),
            frax_config=FraxConfig.from_profile("emr", frame_bucket=16),
        )
        from hhtools.retarget.frax_backend.pipeline import _configured_position_weights

        w_pos, _ = _configured_position_weights(p_s, p_s.ik_mapping.entries)
        return p_s.run(motion).joint_q, w_pos

    jq_1, w_1 = _run_scaled_pipeline(1.0)
    jq_3, w_3 = _run_scaled_pipeline(3.0)
    assert np.allclose(w_3, 3.0 * w_1, rtol=1e-9, atol=1e-9)
    assert np.max(np.abs(jq_3 - jq_1)) < 5e-4


@pytest.mark.skipif(not frax_available(), reason="retarget-frax extra not installed")
def test_phase2_emr_h2r_stamps_sole_grounded_and_avoids_export_double_shift(
    tmp_path: Path,
) -> None:
    """Flat-ground H2R EMR stamps sole_grounded=True so export/viewer do not double-shift Z."""
    from hhtools.io.export_bundle import bake_export_root_z, write_retarget_export_bundle
    from hhtools.io.scene_serialize import (
        constant_playback_mesh_z_lift,
        serialize_robot_trajectory,
    )
    from hhtools.retarget.frax_backend import FraxPipeline
    from hhtools.retarget.robot_to_robot import load_source_trajectory
    from tests.retarget.frax_toy_robot import toy_humanoid_urdf_with_visuals, write_toy_robot

    toy_vis = write_toy_robot(
        tmp_path / "toy_emr_sole_vis",
        urdf=toy_humanoid_urdf_with_visuals(),
        name="toy_emr_sole_vis",
    )
    # Build a flat-ground walking motion whose frame 0 sits slightly higher than mid-clip stance
    # (the exact pattern where frame-0 playback lift previously pushed exported clips underground).
    motion = _make_walking_motion(n_frames=20, fps=30.0)
    pos = motion.positions.copy()
    pos[0, :, 2] += 0.04
    motion_step0 = Motion(
        name="walk_frame0_elevated",
        hierarchy=motion.hierarchy,
        positions=pos,
        quaternions=motion.quaternions.copy(),
        framerate=motion.framerate,
    )
    scaler_cfg = _scaler_for_walk(motion_step0)
    pipe_cfg = PipelineConfig(num_initialization_frames=0, num_stabilization_frames=0)

    emr_pipe = FraxPipeline(
        toy_vis,
        scaler_config=scaler_cfg,
        pipeline_config=pipe_cfg,
        frax_config=FraxConfig.from_profile("emr", frame_bucket=16),
    )
    res_emr = emr_pipe.run(motion_step0)
    assert res_emr.meta.get("sole_grounded") is True
    assert res_emr.meta.get("clip_floor_snap_applied") is True
    assert not res_emr.meta.get("flight_preserved")

    # Export & viewer must preserve exact solver root Z without applying a frame-0 Z double-shift.
    baked_q, lift = bake_export_root_z(toy_vis, res_emr, source_motion=motion_step0)
    assert lift == pytest.approx(0.0, abs=1e-9)
    assert np.array_equal(baked_q, res_emr.joint_q)
    assert constant_playback_mesh_z_lift(toy_vis, res_emr) == pytest.approx(0.0, abs=1e-9)
    pb = serialize_robot_trajectory(toy_vis, res_emr)
    assert all(f["mesh_z_lift"] == pytest.approx(0.0, abs=1e-9) for f in pb["frames"])

    out_npz = write_retarget_export_bundle(
        res_emr,
        toy_vis,
        motion_step0,
        tmp_path / "export_emr_npz",
        stem="walk_emr",
        fps=None,
        fmt="npz",
        backend="frax",
        resample_fn=lambda ret, _fps: (ret.joint_q, ret.sample_rate),
    )
    reloaded = load_source_trajectory(out_npz, source_model=toy_vis)
    assert reloaded.meta.get("sole_grounded") is True
    assert np.allclose(reloaded.joint_q[:, 2], res_emr.joint_q[:, 2], atol=1e-5)

    # Negative case 1: legacy spheres profile does NOT stamp sole_grounded.
    legacy_pipe = FraxPipeline(
        toy_vis,
        scaler_config=scaler_cfg,
        pipeline_config=pipe_cfg,
        frax_config=FraxConfig.from_profile("legacy", frame_bucket=16),
    )
    res_legacy = legacy_pipe.run(motion_step0)
    assert not res_legacy.meta.get("sole_grounded")

    # Negative case 2: clip_floor_snap=False must NOT stamp sole_grounded (nor leak stale state).
    nosnap_pipe = FraxPipeline(
        toy_vis,
        scaler_config=scaler_cfg,
        pipeline_config=PipelineConfig(
            num_initialization_frames=0,
            num_stabilization_frames=0,
            clip_floor_snap=False,
        ),
        frax_config=FraxConfig.from_profile("emr", frame_bucket=16),
    )
    nosnap_pipe._last_proxy_sole_grounded = True  # synthetic stale flag must be cleared on run()
    res_nosnap = nosnap_pipe.run(motion_step0)
    assert not res_nosnap.meta.get("sole_grounded")

    # Negative case 3: batch with [grounded, airborne] stamps each clip independently.
    air_pos = motion.positions.copy()
    air_pos[:, :, 2] += 0.65
    motion_air = Motion(
        name="airborne_batch_clip",
        hierarchy=motion.hierarchy,
        positions=air_pos,
        quaternions=motion.quaternions.copy(),
        framerate=motion.framerate,
        meta={"source_floor_z_world": 0.0},
    )
    batch_res = emr_pipe.run_batch([motion_step0, motion_air])
    assert batch_res[0].meta.get("sole_grounded") is True
    assert not batch_res[0].meta.get("flight_preserved")
    assert batch_res[1].meta.get("flight_preserved") is True
    assert not batch_res[1].meta.get("sole_grounded")

    # Negative case 4: a floating prone clip (no upright frames, shift == 0) must NOT be
    # falsely stamped sole_grounded=True or applied=True.
    jq_prone = res_emr.joint_q[:4].copy()
    # Pitch root 90 deg onto its back (xyzw) and hover 0.50 m in the air so root_z - foot_z < 0.25.
    jq_prone[:, 3:7] = np.array([0.0, np.sin(np.pi / 4.0), 0.0, np.cos(np.pi / 4.0)], np.float32)
    jq_prone[:, 2] = 0.80
    emr_pipe._active_has_credible_foot_stance = None
    _snapped_p, shift_p, applied_p = emr_pipe._apply_clip_floor_snap(jq_prone)
    assert shift_p == pytest.approx(0.0, abs=1e-9)
    assert applied_p is False
    assert emr_pipe._last_proxy_sole_grounded is False


@pytest.mark.skipif(not frax_available(), reason="retarget-frax extra not installed")
def test_emr_without_sole_proxies_resolves_before_running(tmp_path: Path) -> None:
    import xml.etree.ElementTree as ET

    from hhtools.retarget.frax_backend import FraxPipeline, frax_config_for_preset
    from tests.retarget.frax_toy_robot import toy_humanoid_urdf, write_toy_robot

    root = ET.fromstring(toy_humanoid_urdf())
    for side in ("left", "right"):
        link = root.find(f"./link[@name='{side}_foot_link']")
        for collision in link.findall("collision"):
            link.remove(collision)
    toy = write_toy_robot(tmp_path, name="no_sole", urdf=ET.tostring(root, encoding="unicode"))
    cfg = frax_config_for_preset(toy.preset)
    assert cfg.contact_mode == "off" and cfg._sole_proxy_fallback
    with pytest.raises(ValueError, match="real sole proxies"):
        frax_config_for_preset(toy.preset, contact_mode="support")
    motion = _make_walking_motion(n_frames=20)
    pipe = FraxPipeline(
        toy,
        scaler_config=_scaler_for_walk(motion),
        pipeline_config=PipelineConfig(num_initialization_frames=0, num_stabilization_frames=0),
        frax_config=FraxConfig.from_profile("emr", frame_bucket=32),
    )
    result = pipe.run(motion)
    assert result.meta["frax"]["contact_mode"] == "off"
    assert np.all(np.isfinite(result.joint_q))


@pytest.mark.skipif(not frax_available(), reason="retarget-frax extra not installed")
def test_support_solver_cache_separates_preset_forward_axes(tmp_path: Path):
    from dataclasses import replace

    from hhtools.retarget.frax_backend import FraxPipeline
    from hhtools.retarget.frax_backend.pipeline import _solver_for
    from hhtools.retarget.frax_backend.support import SupportContactConstraint
    from hhtools.robot.loader import load_robot
    from tests.retarget.frax_toy_robot import write_toy_robot

    robot = write_toy_robot(tmp_path)

    def solve_for(axis):
        preset = replace(robot.preset, forward_axis=axis)
        pipe = FraxPipeline(load_robot(preset), scaler_config=ScalerConfig())
        return _solver_for(pipe, pipe.ik_mapping.entries, 30.0)

    x, y, neg_x = solve_for("X"), solve_for("Y"), solve_for("-X")
    assert x is not y and x is not neg_x
    assert solve_for("X") is x
    for solver, direction in ((x, [1, 0, 0]), (y, [0, 1, 0]), (neg_x, [-1, 0, 0])):
        support = next(
            getattr(c, "inner", c)
            for c in solver.retargeter.solver.inequalities
            if isinstance(getattr(c, "inner", c), SupportContactConstraint)
        )
        np.testing.assert_allclose(support.forward_dirs, [direction, direction], atol=1e-8)


@pytest.mark.skipif(not frax_available(), reason="retarget-frax extra not installed")
def test_scene_frames_do_not_inherit_flat_support_in_mixed_batch(tmp_path: Path):
    from dataclasses import replace

    from hhtools.core.scene import SceneObject
    from hhtools.retarget.frax_backend import FraxPipeline
    from tests.retarget.frax_toy_robot import write_toy_robot

    flat = _make_walking_motion(n_frames=20)
    pipe = FraxPipeline(
        write_toy_robot(tmp_path),
        scaler_config=_scaler_for_walk(flat),
        pipeline_config=PipelineConfig(num_initialization_frames=0, num_stabilization_frames=0),
        frax_config=FraxConfig.from_profile(frame_bucket=32),
    )
    platform = SceneObject("platform", np.zeros((20, 3)), np.tile([0.0, 0.0, 0.0, 1.0], (20, 1)))
    scene = replace(flat, objects=[platform], positions=flat.positions.copy())
    scene.positions[10:, :, 2] += 0.025

    def prepare(motion):
        motion = pipe._normalize_input_motion(motion)
        return pipe._clip_job(motion, pipe._prepare_solver_targets(motion), "")

    job = prepare(scene)
    assert prepare(flat).frames["plant_w"].any()
    for key in ("contact_w", "plant_w", "support_mode", "support_tangent_w", "liftoff_xy"):
        assert not job.frames[key].any(), key
    assert job.pre_solve_datum_shift_m == 0
    assert not job.flat_shank_axis_deg
    single = pipe.run(scene)
    scene_out, flat_out = pipe.run_batch([scene, flat])
    np.testing.assert_allclose(scene_out.joint_q, single.joint_q, atol=1e-4)
    for result in (single, scene_out):
        assert not result.meta["clip_floor_snap_applied"]
        assert result.meta["frax"]["contact_mode"] == "off"
        assert result.meta["frax"]["window_repair"]["skipped_reason"] == "scene"
    assert flat_out.meta["frax"]["contact_mode"] == "support"
    np.testing.assert_allclose(flat_out.joint_q, pipe.run(flat).joint_q, atol=1e-4)
