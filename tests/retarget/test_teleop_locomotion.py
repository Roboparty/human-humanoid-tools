# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""Unit and real-robot user-scenario tests for the 3-mode causal teleop locomotion solver."""

from __future__ import annotations

import math
import subprocess
import sys

import numpy as np
import pytest

from hhtools.retarget.frax_backend import missing_frax_dependencies
from hhtools.retarget.teleop.filters import ConditionedTrackerState
from hhtools.retarget.teleop.locomotion import (
    TeleopLocomotionConfig,
    TeleopLocomotionSolver,
    apply_spine_arc_displacement,
    canonicalize_tracker_name,
    project_hand_to_reach_sphere,
)


def _frax_available() -> bool:
    return not missing_frax_dependencies()


def test_locomotion_zero_heavy_top_level_imports() -> None:
    """Importing teleop.locomotion must keep jax/frax/mujoco/torch/trimesh unloaded."""
    code = (
        "import sys, hhtools.retarget.teleop.locomotion; "
        "heavy = [m for m in ('jax','frax','mujoco','torch','coacd','trimesh','elastiqp') "
        "if m in sys.modules]; assert not heavy, heavy"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr


def test_canonicalize_tracker_aliases_and_kinematic_conditioners() -> None:
    assert canonicalize_tracker_name("HMD") == "head"
    assert canonicalize_tracker_name("LeftController") == "left_wrist"
    assert canonicalize_tracker_name("r_hand") == "right_wrist"
    assert canonicalize_tracker_name("Waist") == "pelvis"

    # Reach sphere: inside soft_ratio unchanged; far outside smoothly clamped < max_ratio * R.
    sh = np.array([0.0, 0.2, 1.3])
    p_in, c_in = project_hand_to_reach_sphere(sh + np.array([0.3, 0.0, 0.0]), sh, 0.60)
    assert c_in is False
    assert np.allclose(p_in, sh + np.array([0.3, 0.0, 0.0]))

    p_far, c_far = project_hand_to_reach_sphere(sh + np.array([2.5, 0.0, 0.0]), sh, 0.60)
    assert c_far is True
    assert 0.92 * 0.60 < float(np.linalg.norm(p_far - sh)) <= 0.99 * 0.60 + 1e-12

    # Spine arc: 5-point synthesis on head squat shifts pelvis backward & down smoothly.
    id_q = np.array([0.0, 0.0, 0.0, 1.0])
    _, pel_stand, _ = apply_spine_arc_displacement(
        [0.0, 0.0, 1.60],
        id_q,
        standing_head_z=1.60,
        standing_pelvis_z=0.95,
        spine_length_m=0.65,
    )
    _, pel_squat, _ = apply_spine_arc_displacement(
        [0.0, 0.0, 1.25],
        id_q,
        standing_head_z=1.60,
        standing_pelvis_z=0.95,
        spine_length_m=0.65,
    )
    assert pel_squat[2] < pel_stand[2]
    assert pel_squat[0] < pel_stand[0]  # forward lean shifts pelvis behind head along -X

    # 4-point/full spine over-extension clamping bounds ||head - pelvis|| <= 1.08 * L.
    adj_h, _, _ = apply_spine_arc_displacement(
        [0.0, 0.0, 2.5],
        id_q,
        standing_head_z=1.60,
        standing_pelvis_z=0.95,
        spine_length_m=0.65,
        pelvis_pos=[0.0, 0.0, 0.95],
        pelvis_quat_xyzw=id_q,
    )
    assert float(np.linalg.norm(adj_h - np.array([0.0, 0.0, 0.95]))) <= 1.08 * 0.65 + 1e-6


@pytest.mark.skipif(not _frax_available(), reason="JAX/FRAX not installed")
def test_three_mode_warmup_zero_recompile_variable_dt_and_strict_causality(tmp_path) -> None:
    """All 3 modes AOT-compile once, stay 0-recompile on 30..120 Hz dt, and are strictly causal."""
    from tests.retarget.frax_toy_robot import write_toy_robot

    robot = write_toy_robot(tmp_path)
    cfg = TeleopLocomotionConfig(
        mode="four_point",
        nominal_fps=60.0,
        max_joint_accel=60.0,
        max_joint_velocity=8.0,
        scale_to_robot=False,
    )
    solver = TeleopLocomotionSolver(robot, cfg)
    warm = solver.warmup("all", warmup_steps=2)
    assert set(warm["modes"]) == {"full", "five_point", "four_point"}
    compiles_after_warmup = solver.compile_count
    assert compiles_after_warmup == 3

    geom = solver.geometry
    dts = [1.0 / 30.0, 1.0 / 60.0, 1.0 / 90.0, 1.0 / 120.0]

    def _make_obs(step_i: int, mode: str, *, overreach: bool = False) -> dict[str, ConditionedTrackerState]:
        slots = (
            ("head", "pelvis", "left_wrist", "right_wrist")
            if mode == "four_point"
            else (
                ("head", "left_wrist", "right_wrist", "left_ankle", "right_ankle")
                if mode == "five_point"
                else tuple(geom.slot_rest_pos.keys())
            )
        )
        obs: dict[str, ConditionedTrackerState] = {}
        t = step_i * 0.05
        for s in slots:
            if s not in geom.slot_rest_pos:
                continue
            p = geom.slot_rest_pos[s].copy()
            if s == "right_wrist":
                p = p + np.array([1.8 if overreach else 0.12 * math.sin(t), 0.0, 0.08 * math.cos(t)])
            elif s == "left_wrist":
                p = p + np.array([0.08 * math.cos(t), 0.0, 0.06 * math.sin(t)])
            elif s == "head":
                p = p + np.array([0.02 * math.sin(t), 0.0, -0.05 * (1.0 - math.cos(t))])
            obs[s] = ConditionedTrackerState(
                name=s,
                pos=p,
                quat_xyzw=geom.slot_rest_rot_xyzw[s].copy(),
                weight_scale=1.0,
                observed=True,
            )
        return obs

    # 1. Run all 3 modes across variable dt -> ZERO recompilations, finite outputs, limits held.
    j_lo = np.asarray(solver.frax_model.robot.actuated_joint_lower_limits, dtype=np.float64)
    j_hi = np.asarray(solver.frax_model.robot.actuated_joint_upper_limits, dtype=np.float64)
    for mode in ("full", "five_point", "four_point"):
        solver.set_mode(mode, reset_state=True)
        prev_q = None
        for i in range(16):
            dt = dts[i % len(dts)]
            out = solver.step(_make_obs(i, mode, overreach=(i == 10)), dt)
            assert np.all(np.isfinite(out.joint_q))
            assert out.nonfinite_fallback is False
            if i == 10:
                assert "right" in out.reach_clamped_sides
            # Joint limit check (tolerance <= 1e-3 rad).
            act_q = out.frax_q[7:]
            assert np.all(act_q >= j_lo - 1e-3)
            assert np.all(act_q <= j_hi + 1e-3)
            if prev_q is not None:
                # Joint velocity bounded by max_joint_velocity (+ small numerical margin).
                dq_rate = np.max(np.abs(act_q - prev_q)) / dt
                assert dq_rate <= cfg.max_joint_velocity + 0.25
            prev_q = act_q

    assert solver.compile_count == compiles_after_warmup, "variable dt triggered recompilation!"

    # 2. Strict causality: altering future frames >= 5 produces bit-identical joint_q for 0..4.
    solver.set_mode("four_point", reset_state=True)
    seq_a = []
    for i in range(10):
        seq_a.append(solver.step(_make_obs(i, "four_point"), 1.0 / 60.0).joint_q.copy())

    solver.set_mode("four_point", reset_state=True)
    seq_b = []
    for i in range(10):
        obs = _make_obs(i, "four_point", overreach=(i >= 5))
        if i >= 5:
            obs["head"] = ConditionedTrackerState(
                name="head",
                pos=obs["head"].pos + np.array([0.4, -0.3, -0.25]),
                quat_xyzw=obs["head"].quat_xyzw,
                weight_scale=1.0,
                observed=True,
            )
        seq_b.append(solver.step(obs, 1.0 / 60.0).joint_q.copy())

    for i in range(5):
        assert np.array_equal(seq_a[i], seq_b[i]), f"causality broken at frame {i}"
