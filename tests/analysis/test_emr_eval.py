# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""Analytical ground-truth tests for ``hhtools.analysis.emr_eval``."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from hhtools.analysis.emr_eval import (
    EMREvalResult,
    check_pareto_gate,
    detect_source_contacts,
    evaluate_retargeted_motion,
    summarize_ab_comparison,
)
from hhtools.core.hierarchy import Hierarchy
from hhtools.core.motion import Motion
from hhtools.retarget.retarget_result import IKTargetTrace, RetargetedMotion

mujoco = pytest.importorskip("mujoco")


_MINI_BIPED_URDF = """<?xml version="1.0"?>
<robot name="mini_biped">
  <link name="pelvis">
    <inertial>
      <origin xyz="0 0 0"/>
      <mass value="5.0"/>
      <inertia ixx="0.05" ixy="0" ixz="0" iyy="0.05" iyz="0" izz="0.05"/>
    </inertial>
    <collision>
      <origin xyz="0 0 0"/>
      <geometry><box size="0.16 0.24 0.16"/></geometry>
    </collision>
  </link>

  <link name="left_hip_link">
    <inertial><origin xyz="0 0 -0.15"/><mass value="2.0"/>
      <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/>
    </inertial>
    <collision>
      <origin xyz="0 0 -0.15"/>
      <geometry><box size="0.08 0.08 0.26"/></geometry>
    </collision>
  </link>
  <joint name="left_hip_pitch" type="revolute">
    <parent link="pelvis"/><child link="left_hip_link"/>
    <origin xyz="0 0.10 -0.08"/>
    <axis xyz="0 1 0"/>
    <limit lower="-1.5" upper="1.5" effort="50" velocity="10"/>
  </joint>

  <link name="left_foot_link">
    <inertial><origin xyz="0 0 -0.02"/><mass value="1.0"/>
      <inertia ixx="0.005" ixy="0" ixz="0" iyy="0.005" iyz="0" izz="0.005"/>
    </inertial>
    <collision>
      <origin xyz="0 0 -0.02"/>
      <geometry><box size="0.20 0.10 0.04"/></geometry>
    </collision>
  </link>
  <joint name="left_ankle_pitch" type="revolute">
    <parent link="left_hip_link"/><child link="left_foot_link"/>
    <origin xyz="0 0 -0.32"/>
    <axis xyz="0 1 0"/>
    <limit lower="-1.0" upper="1.0" effort="30" velocity="10"/>
  </joint>

  <link name="right_hip_link">
    <inertial><origin xyz="0 0 -0.15"/><mass value="2.0"/>
      <inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/>
    </inertial>
    <collision>
      <origin xyz="0 0 -0.15"/>
      <geometry><box size="0.08 0.08 0.26"/></geometry>
    </collision>
  </link>
  <joint name="right_hip_pitch" type="revolute">
    <parent link="pelvis"/><child link="right_hip_link"/>
    <origin xyz="0 -0.10 -0.08"/>
    <axis xyz="0 1 0"/>
    <limit lower="-1.5" upper="1.5" effort="50" velocity="10"/>
  </joint>

  <link name="right_foot_link">
    <inertial><origin xyz="0 0 -0.02"/><mass value="1.0"/>
      <inertia ixx="0.005" ixy="0" ixz="0" iyy="0.005" iyz="0" izz="0.005"/>
    </inertial>
    <collision>
      <origin xyz="0 0 -0.02"/>
      <geometry><box size="0.20 0.10 0.04"/></geometry>
    </collision>
  </link>
  <joint name="right_ankle_pitch" type="revolute">
    <parent link="right_hip_link"/><child link="right_foot_link"/>
    <origin xyz="0 0 -0.32"/>
    <axis xyz="0 1 0"/>
    <limit lower="-1.0" upper="1.0" effort="30" velocity="10"/>
  </joint>

  <link name="left_arm_link">
    <inertial><origin xyz="0 0 -0.12"/><mass value="1.0"/>
      <inertia ixx="0.005" ixy="0" ixz="0" iyy="0.005" iyz="0" izz="0.005"/>
    </inertial>
    <collision>
      <origin xyz="0 0 -0.12"/>
      <geometry><box size="0.06 0.06 0.20"/></geometry>
    </collision>
  </link>
  <joint name="left_shoulder_roll" type="revolute">
    <parent link="pelvis"/><child link="left_arm_link"/>
    <origin xyz="0 0.22 0.04"/>
    <axis xyz="1 0 0"/>
    <limit lower="-2.0" upper="2.0" effort="30" velocity="10"/>
  </joint>

  <link name="left_hand_link">
    <inertial><origin xyz="0 0 -0.04"/><mass value="0.5"/>
      <inertia ixx="0.002" ixy="0" ixz="0" iyy="0.002" iyz="0" izz="0.002"/>
    </inertial>
    <collision>
      <origin xyz="0 0 -0.04"/>
      <geometry><box size="0.06 0.06 0.08"/></geometry>
    </collision>
  </link>
  <joint name="left_elbow_roll" type="revolute">
    <parent link="left_arm_link"/><child link="left_hand_link"/>
    <origin xyz="0 0 -0.24"/>
    <axis xyz="1 0 0"/>
    <limit lower="-2.0" upper="2.0" effort="20" velocity="10"/>
  </joint>
</robot>
"""


@pytest.fixture()
def mini_biped(tmp_path: Path):
    from hhtools.robot.base import RobotPreset
    from hhtools.robot.loader import load_robot

    urdf_path = tmp_path / "mini_biped.urdf"
    urdf_path.write_text(_MINI_BIPED_URDF, encoding="utf-8")
    preset = RobotPreset(
        name="mini_biped",
        display_name="Mini Biped",
        root_dir=tmp_path,
        urdf_path=urdf_path,
        dof_order=[
            "left_hip_pitch",
            "left_ankle_pitch",
            "right_hip_pitch",
            "right_ankle_pitch",
            "left_shoulder_roll",
            "left_elbow_roll",
        ],
        ik_map={
            "hips": "pelvis",
            "left_hip": "left_hip_link",
            "left_ankle": "left_foot_link",
            "right_hip": "right_hip_link",
            "right_ankle": "right_foot_link",
            "left_shoulder": "left_arm_link",
            "left_elbow": "left_hand_link",
        },
        feet={
            "left_contact_link": "left_foot_link",
            "right_contact_link": "right_foot_link",
            "ground_z": 0.0,
            "foot_height": 0.04,
        },
    )
    return load_robot(preset)


def _standing_joint_q(n_frames: int, root_z: float = 0.44) -> np.ndarray:
    """At zero DOFs, foot box bottom sits at root_z - 0.08 - 0.32 - 0.04 = root_z - 0.44."""
    q = np.zeros((n_frames, 7 + 6), dtype=np.float32)
    q[:, 2] = root_z
    q[:, 6] = 1.0  # xyzw identity
    return q


def _wrap(q: np.ndarray, fps: float = 30.0, **kwargs) -> RetargetedMotion:
    return RetargetedMotion(
        name=kwargs.pop("name", "test_clip"),
        joint_q=q,
        sample_rate=fps,
        dof_names=(
            "left_hip_pitch",
            "left_ankle_pitch",
            "right_hip_pitch",
            "right_ankle_pitch",
            "left_shoulder_roll",
            "left_elbow_roll",
        ),
        **kwargs,
    )


def test_floor_penetration_float_and_slide_exact(mini_biped):
    n = 12
    contact = np.ones((n, 2), dtype=bool)

    # 1. Exact standing on z = 0: zero penetration, zero float, zero slide.
    res_ok = evaluate_retargeted_motion(
        mini_biped, _wrap(_standing_joint_q(n, root_z=0.44)), source_contact=contact
    )
    assert res_ok.floor_pen_max_mm == pytest.approx(0.0, abs=1e-4)
    assert res_ok.foot_contact_at_2cm == pytest.approx(1.0)
    assert res_ok.float_rate == pytest.approx(0.0)
    assert res_ok.foot_slide_mm == pytest.approx(0.0, abs=1e-4)

    # 2. Sink 10 mm into floor -> exact 10 mm penetration across all thresholds < 10 mm.
    res_pen = evaluate_retargeted_motion(
        mini_biped, _wrap(_standing_joint_q(n, root_z=0.43)), source_contact=contact
    )
    assert res_pen.foot_floor_pen_max_mm == pytest.approx(10.0, abs=0.05)
    assert res_pen.foot_floor_pen_rate_5mm == pytest.approx(1.0)
    assert res_pen.body_floor_pen_max_mm == pytest.approx(0.0, abs=1e-4)

    # 3. Float 50 mm above floor during contact -> float_rate = 1.0, Foot@2 = 0.0.
    res_flt = evaluate_retargeted_motion(
        mini_biped, _wrap(_standing_joint_q(n, root_z=0.49)), source_contact=contact
    )
    assert res_flt.float_rate == pytest.approx(1.0)
    assert res_flt.foot_contact_at_2cm == pytest.approx(0.0)

    # 4. Slide horizontally at 20 mm/frame (0.6 m/s at 30 fps) on z = 0.
    q_slide = _standing_joint_q(n, root_z=0.44)
    q_slide[:, 0] = np.arange(n, dtype=np.float32) * 0.02
    res_slide = evaluate_retargeted_motion(
        mini_biped, _wrap(q_slide, fps=30.0), source_contact=contact
    )
    assert res_slide.foot_slide_mm == pytest.approx(20.0, abs=0.1)
    assert res_slide.foot_slide_mps == pytest.approx(0.6, abs=1e-3)


def test_independent_self_collision_and_proxy_gap(mini_biped):
    n = 6
    q = _standing_joint_q(n, root_z=0.44)
    # Zero pose: non-adjacent links (hand vs pelvis/hip) are clear.
    res_clear = evaluate_retargeted_motion(mini_biped, _wrap(q))
    assert res_clear.eval_self_pair_count > 0
    assert res_clear.self_pen_max_mm == pytest.approx(0.0, abs=1e-4)

    # Swing left arm inward (-0.6 rad around +X moves -Z arm toward -Y into left_hip_link).
    q_hit = q.copy()
    q_hit[:, 7 + 4] = -0.6
    res_hit = evaluate_retargeted_motion(mini_biped, _wrap(q_hit))
    assert res_hit.self_pen_max_mm > 10.0
    assert res_hit.self_pen_rate_10mm == pytest.approx(1.0)

    # Proxy-vs-mesh floor gap: foot proxy points sit 5 mm above the real bottom (-0.035 vs -0.04).
    proxy_pts = {
        "left_foot_link": np.array([[0.0, 0.0, -0.035]]),
        "right_foot_link": np.array([[0.0, 0.0, -0.035]]),
    }
    res_proxy = evaluate_retargeted_motion(mini_biped, _wrap(q), proxy_floor_points=proxy_pts)
    assert res_proxy.proxy_diagnostic is not None
    assert res_proxy.proxy_diagnostic.proxy_vs_mesh_floor_max_gap_mm == pytest.approx(5.0, abs=0.05)


def test_jerk_jumps_limits_and_fidelity_exact(mini_biped):
    fps = 50.0
    dt = 1.0 / fps
    n = 20
    t = np.arange(n, dtype=np.float64) * dt

    # Cubic trajectory on joint 0: q(t) = (1/6) * J * t^3 => constant third derivative = J.
    jerk_true = 12.0
    q = _standing_joint_q(n, root_z=0.44).astype(np.float64)
    q[:, 7] = (1.0 / 6.0) * jerk_true * (t**3)
    res_smooth = evaluate_retargeted_motion(
        mini_biped,
        _wrap(q.astype(np.float32), fps=fps, meta={"frax": {"compile_s": 1.25, "solve_s": 0.1}}),
    )
    assert res_smooth.joint_jerk == pytest.approx(jerk_true, rel=1e-3)
    assert res_smooth.compile_s == pytest.approx(1.25)
    assert res_smooth.solve_s == pytest.approx(0.1)
    assert res_smooth.steady_fps == pytest.approx(200.0)

    # Inject a 0.8 rad unexplained single-frame jump on left_hip_pitch while source is stationary.
    q_jump = _standing_joint_q(n, root_z=0.44)
    q_jump[5:, 7] = 0.8
    # Also exceed upper limit (1.5 rad) on frame 10 by 0.2 rad.
    q_jump[10, 7] = 1.7
    hier = Hierarchy.from_parent_names(["hips", "left_hip"], [None, "hips"])
    src = Motion(
        name="static_src",
        hierarchy=hier,
        positions=np.zeros((n, 2, 3), dtype=np.float32),
        quaternions=np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (n, 2, 1)),
        framerate=fps,
    )
    res_jump = evaluate_retargeted_motion(mini_biped, _wrap(q_jump, fps=fps), source_motion=src)
    assert res_jump.unexplained_jump_rate > 0.0
    assert res_jump.limit_violation_rad == pytest.approx(0.2, abs=1e-4)
    assert res_jump.limit_violation_rate_1mrad == pytest.approx(1.0 / n)

    # Fidelity against raw IK targets: pelvis shifted by +30 mm in X relative to target.
    q_fid = _standing_joint_q(n, root_z=0.44)
    q_fid[:, 0] = 0.03
    tgt_pos = np.zeros((n, 2, 3), dtype=np.float32)
    tgt_pos[:, 0] = [0.0, 0.0, 0.44]  # pelvis target at x=0
    tgt_pos[:, 1] = [0.0, 0.10, 0.04]  # left_foot_link origin at x=0, z=0.04
    raw_trace = IKTargetTrace(
        canonical_names=("hips", "left_ankle"),
        t_body_links=("pelvis", "left_foot_link"),
        link_offsets=np.zeros((2, 3), dtype=np.float32),
        positions=tgt_pos,
    )
    res_fid = evaluate_retargeted_motion(
        mini_biped, _wrap(q_fid, fps=fps), raw_ik_targets=raw_trace
    )
    assert res_fid.raw_targets_provided is True
    assert res_fid.root_drift_mm == pytest.approx(30.0, abs=0.1)
    assert res_fid.g_mpjpe_mm == pytest.approx(30.0, abs=0.1)
    assert res_fid.g_mpjpe_z_aligned_mm == pytest.approx(30.0, abs=0.1)
    assert res_fid.mpjpe_mm == pytest.approx(0.0, abs=0.1)

    # Constant clip-wide vertical Z datum offset (+50 mm): raw g_mpjpe shows 50 mm while
    # Z-aligned g_mpjpe removes the constant vertical shift cleanly (~0 mm) with dZ* = +50 mm.
    q_z = _standing_joint_q(n, root_z=0.49)
    res_z = evaluate_retargeted_motion(mini_biped, _wrap(q_z, fps=fps), raw_ik_targets=raw_trace)
    assert res_z.g_mpjpe_mm == pytest.approx(50.0, abs=0.1)
    assert res_z.g_mpjpe_z_aligned_mm == pytest.approx(0.0, abs=0.1)
    assert res_z.g_mpjpe_z_aligned_mm <= res_z.g_mpjpe_mm + 1e-9
    assert res_z.g_mpjpe_z_shift_mm == pytest.approx(50.0, abs=0.1)
    assert res_z.mpjpe_mm == pytest.approx(0.0, abs=0.1)


def test_source_contact_detection_and_pareto_gate():
    n = 30
    pos = np.zeros((n, 2, 3), dtype=np.float64)
    # Foot 0 stays planted on ground; foot 1 lifts to 0.15 m for frames 10..20.
    pos[10:20, 1, 2] = 0.15
    mask = detect_source_contacts(pos, fps=30.0, ankle_indices=(0, 1), min_frames=3)
    assert mask[:, 0].all()
    assert not mask[10:20, 1].any()
    assert mask[:9, 1].all()

    base = [
        EMREvalResult(
            clip_name=f"c{i}",
            robot_name="rp1",
            num_frames=100,
            fps=30.0,
            contact_source="source_h2r",
            raw_targets_provided=True,
            floor_pen_rate_2mm=0.20,
            self_pen_rate_10mm=0.10,
            foot_slide_mm=10.0,
            float_rate=0.15,
            mpjpe_mm=30.0,
            g_mpjpe_mm=40.0,
            joint_jerk=500.0,
            steady_fps=200.0,
        )
        for i in range(4)
    ]
    good_cand = [
        EMREvalResult(
            clip_name=f"c{i}",
            robot_name="rp1",
            num_frames=100,
            fps=30.0,
            contact_source="source_h2r",
            raw_targets_provided=True,
            floor_pen_rate_2mm=0.02,
            self_pen_rate_10mm=0.02,
            foot_slide_mm=4.0,
            float_rate=0.05,
            mpjpe_mm=30.5,
            g_mpjpe_mm=40.5,
            joint_jerk=450.0,
            steady_fps=210.0,
        )
        for i in range(4)
    ]
    summary = summarize_ab_comparison(base, good_cand)
    assert summary["floor_pen_rate_2mm"].delta_p95 == pytest.approx(-0.18)

    gate_ok = check_pareto_gate(base, good_cand, min_improvements=3)
    assert gate_ok.passed is True
    assert len(gate_ok.improvements) >= 3

    # Regress mpjpe by 10 mm -> gate must fail.
    bad_cand = [
        EMREvalResult(**{**r.to_dict(), "mpjpe_mm": 45.0, "proxy_diagnostic": None})
        for r in good_cand
    ]
    gate_bad = check_pareto_gate(base, bad_cand, min_improvements=1)
    assert gate_bad.passed is False
    assert any("mpjpe_mm" in msg for msg in gate_bad.regressions)

    # Candidate with nonfinite_fallback_frames > 0 must hard-fail even if joint_q was sanitized.
    nan_fb_cand = [
        EMREvalResult(**{**r.to_dict(), "nonfinite_fallback_frames": 2, "proxy_diagnostic": None})
        for r in good_cand
    ]
    gate_fb = check_pareto_gate(base, nan_fb_cand, min_improvements=1)
    assert gate_fb.passed is False
    assert any("nonfinite_fallback_frames" in msg for msg in gate_fb.hard_failures)

    # Explicit per-metric relative tolerances: default steady_fps rel_tol is 0.05 (strict);
    # callers can pass p95_rel_tols={"steady_fps": 0.50} and inspect applied_rel_tols.
    slower_cand = [
        EMREvalResult(**{**r.to_dict(), "steady_fps": 140.0, "proxy_diagnostic": None})
        for r in good_cand
    ]
    gate_strict = check_pareto_gate(base, slower_cand, min_improvements=1)
    assert gate_strict.passed is False
    assert gate_strict.applied_rel_tols["steady_fps"] == pytest.approx(0.05)
    assert any("steady_fps" in msg for msg in gate_strict.regressions)

    gate_budgeted = check_pareto_gate(
        base, slower_cand, p95_rel_tols={"steady_fps": 0.50}, min_improvements=1
    )
    assert gate_budgeted.passed is True
    assert gate_budgeted.applied_rel_tols["steady_fps"] == pytest.approx(0.50)

    # Higher-is-better worst-tail check uses p05 (slowest 5%), catching slow outliers even
    # when the fastest clip stays fast (Neon Chunk 1 P1-2).
    tail_slow_cand = [
        EMREvalResult(
            **{
                **r.to_dict(),
                "steady_fps": 50.0 if idx == 0 else 220.0,
                "proxy_diagnostic": None,
            }
        )
        for idx, r in enumerate(good_cand)
    ]
    gate_tail = check_pareto_gate(
        base, tail_slow_cand, p95_rel_tols={"steady_fps": 0.20}, min_improvements=1
    )
    assert gate_tail.passed is False
    assert any("steady_fps p05" in msg for msg in gate_tail.regressions)

    # Zero-frame candidate hard-fails even with all-zero error metrics.
    empty_cand = [
        EMREvalResult(**{**r.to_dict(), "num_frames": 0, "proxy_diagnostic": None})
        for r in good_cand
    ]
    gate_empty = check_pareto_gate(base, empty_cand, min_improvements=1)
    assert gate_empty.passed is False
    assert any("0 frames" in msg for msg in gate_empty.hard_failures)

    # Dropping a baseline-present gated metric on candidate must hard-fail, never turn FAIL->PASS.
    dropped_cand = [
        EMREvalResult(**{**r.to_dict(), "g_mpjpe_mm": None, "proxy_diagnostic": None})
        for r in good_cand
    ]
    gate_dropped = check_pareto_gate(base, dropped_cand, min_improvements=1)
    assert gate_dropped.passed is False
    assert any(
        "missing/nonfinite" in msg and "g_mpjpe_mm" in msg for msg in gate_dropped.hard_failures
    )

    # Underground-baseline datum alignment: passes when |dZ*| <= base_floor_pen + 5 mm and
    # hard-fails when a candidate floats beyond that bound.
    sunken_base = [
        EMREvalResult(
            **{
                **r.to_dict(),
                "floor_pen_max_mm": 50.0,
                "g_mpjpe_mm": 50.0,
                "g_mpjpe_z_aligned_mm": 50.0,
                "proxy_diagnostic": None,
            }
        )
        for r in base
    ]
    lifted_ok = [
        EMREvalResult(
            **{
                **r.to_dict(),
                "g_mpjpe_mm": 80.0,
                "g_mpjpe_z_aligned_mm": 49.0,
                "g_mpjpe_z_shift_mm": 49.5,
                "proxy_diagnostic": None,
            }
        )
        for r in good_cand
    ]
    gate_datum_ok = check_pareto_gate(
        sunken_base, lifted_ok, min_improvements=1, allow_underground_baseline_datum=True
    )
    assert gate_datum_ok.passed is True
    assert len(gate_datum_ok.datum_adjusted_clips) == len(base)

    lifted_float = [
        EMREvalResult(**{**r.to_dict(), "g_mpjpe_z_shift_mm": 120.0, "proxy_diagnostic": None})
        for r in lifted_ok
    ]
    gate_datum_bad = check_pareto_gate(
        sunken_base, lifted_float, min_improvements=1, allow_underground_baseline_datum=True
    )
    assert gate_datum_bad.passed is False
    assert any("vertical datum shift" in msg for msg in gate_datum_bad.hard_failures)

    # NaN g_mpjpe_z_aligned_mm on a sunken clip MUST hard-fail, never mask another clip's 500 mm
    # regression via NaN percentile!
    mixed_base = [base[0], sunken_base[1]]
    mixed_cand = [
        EMREvalResult(**{**good_cand[0].to_dict(), "g_mpjpe_mm": 500.0, "proxy_diagnostic": None}),
        EMREvalResult(
            **{
                **lifted_ok[1].to_dict(),
                "g_mpjpe_z_aligned_mm": float("nan"),
                "proxy_diagnostic": None,
            }
        ),
    ]
    gate_nan_datum = check_pareto_gate(
        mixed_base, mixed_cand, min_improvements=1, allow_underground_baseline_datum=True
    )
    assert gate_nan_datum.passed is False
    assert any("g_mpjpe_z_aligned_mm" in msg for msg in gate_nan_datum.hard_failures)

    # Baseline invalid datum fields on sunken clips MUST hard-fail (never skip or substitute raw):
    # (a) baseline raw g_mpjpe_mm=None with invalid candidate aligned/shift or 500 mm shift;
    for bad_cand_overrides in (
        {"g_mpjpe_z_aligned_mm": None},
        {"g_mpjpe_z_shift_mm": float("nan")},
        {"g_mpjpe_z_shift_mm": 500.0},
    ):
        g_raw_none = check_pareto_gate(
            [
                EMREvalResult(
                    **{**sunken_base[0].to_dict(), "g_mpjpe_mm": None, "proxy_diagnostic": None}
                )
            ],
            [
                EMREvalResult(
                    **{**lifted_ok[0].to_dict(), **bad_cand_overrides, "proxy_diagnostic": None}
                )
            ],
            min_improvements=1,
            allow_underground_baseline_datum=True,
        )
        assert g_raw_none.passed is False
        assert g_raw_none.hard_failures

    # (b) baseline g_mpjpe_z_aligned_mm=None or NaN must hard-fail, never substitute raw g_mpjpe_mm;
    for bad_base_aligned in (None, float("nan")):
        g_base_aligned = check_pareto_gate(
            [
                EMREvalResult(
                    **{
                        **sunken_base[0].to_dict(),
                        "g_mpjpe_mm": 51.5,
                        "g_mpjpe_z_aligned_mm": bad_base_aligned,
                        "proxy_diagnostic": None,
                    }
                )
            ],
            [lifted_ok[0]],
            min_improvements=1,
            allow_underground_baseline_datum=True,
        )
        assert g_base_aligned.passed is False
        assert any("baseline g_mpjpe_z_aligned_mm" in msg for msg in g_base_aligned.hard_failures)

    # (c) baseline floor_pen_max_mm=+inf or NaN must hard-fail, never create an infinite shift cap.
    for bad_floor_pen in (float("inf"), float("nan")):
        g_inf_floor = check_pareto_gate(
            [
                EMREvalResult(
                    **{
                        **sunken_base[0].to_dict(),
                        "floor_pen_max_mm": bad_floor_pen,
                        "proxy_diagnostic": None,
                    }
                )
            ],
            [
                EMREvalResult(
                    **{
                        **lifted_ok[0].to_dict(),
                        "g_mpjpe_z_shift_mm": 500.0,
                        "proxy_diagnostic": None,
                    }
                )
            ],
            min_improvements=1,
            allow_underground_baseline_datum=True,
        )
        assert g_inf_floor.passed is False
        assert any("baseline floor_pen_max_mm" in msg for msg in g_inf_floor.hard_failures)

    # Dropping foot_slide_mm on one clip must NOT earn improvement credit from the remaining clip.
    base_slide_only = [
        EMREvalResult(
            **{
                **r.to_dict(),
                "floor_pen_rate_2mm": 0.0,
                "self_pen_rate_10mm": 0.0,
                "float_rate": 0.0,
                "proxy_diagnostic": None,
            }
        )
        for r in base[:2]
    ]
    cand_drop_slide = [
        EMREvalResult(
            **{
                **base_slide_only[0].to_dict(),
                "foot_slide_mm": 1.0,
                "proxy_diagnostic": None,
            }
        ),
        EMREvalResult(
            **{
                **base_slide_only[1].to_dict(),
                "foot_slide_mm": float("nan"),
                "proxy_diagnostic": None,
            }
        ),
    ]
    gate_drop_slide = check_pareto_gate(base_slide_only, cand_drop_slide, min_improvements=1)
    assert gate_drop_slide.passed is False
    assert not any("foot_slide_mm" in msg for msg in gate_drop_slide.improvements)


def test_analytic_sphere_floor_rest_overlap_differential_and_lafan_toes(tmp_path: Path):
    """Regression tests for Astra 6.2 P1-3 (rest overlap), P1-4 (analytic sphere), P1-5 (LAFAN)."""
    from hhtools.analysis.emr_eval import _prim_lowest_world_point, _resolve_contact_mask

    # 1. Analytic support of a 100 mm sphere rotated arbitrarily has 0.000 mm error (not 3.39 mm).
    ang = 0.73
    rot_diag = np.array(
        [
            [np.cos(ang), 0.0, np.sin(ang)],
            [0.0, 1.0, 0.0],
            [-np.sin(ang), 0.0, np.cos(ang)],
        ],
        dtype=np.float64,
    )
    z_min, p_w = _prim_lowest_world_point(
        "sphere",
        np.zeros(3),
        np.eye(3),
        np.array([0.10, 0.0, 0.0]),
        rot_diag,
        np.array([0.0, 0.0, 0.095]),
    )
    assert z_min == pytest.approx(-0.005, abs=1e-12)
    assert p_w[2] == pytest.approx(-0.005, abs=1e-12)

    # 2. Sliding sibling spheres starting at 10 mm rest overlap -> 50 mm overlap MUST report 40 mm.
    from hhtools.robot.base import RobotPreset
    from hhtools.robot.loader import load_robot

    urdf = tmp_path / "sliding_siblings.urdf"
    urdf.write_text(
        """<robot name="siblings">
  <link name="base">
    <inertial><mass value="1.0"/>
      <inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial>
    <collision><geometry><box size="0.02 0.02 0.02"/></geometry></collision>
  </link>
  <link name="s1">
    <inertial><mass value="0.5"/>
      <inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial>
    <collision><geometry><sphere radius="0.05"/></geometry></collision>
  </link>
  <link name="s2">
    <inertial><mass value="0.5"/>
      <inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial>
    <collision><geometry><sphere radius="0.05"/></geometry></collision>
  </link>
  <joint name="j1" type="prismatic">
    <parent link="base"/><child link="s1"/><origin xyz="-0.045 0 0.2"/><axis xyz="1 0 0"/>
    <limit lower="-0.1" upper="0.1" effort="10" velocity="5"/>
  </joint>
  <joint name="j2" type="prismatic">
    <parent link="base"/><child link="s2"/><origin xyz="0.045 0 0.2"/><axis xyz="1 0 0"/>
    <limit lower="-0.1" upper="0.1" effort="10" velocity="5"/>
  </joint>
</robot>""",
        encoding="utf-8",
    )
    preset = RobotPreset(
        name="siblings",
        display_name="Siblings",
        root_dir=tmp_path,
        urdf_path=urdf,
        dof_order=["j1", "j2"],
        ik_map={"hips": "base"},
    )
    rob = load_robot(preset)
    # At q=0 centers are 90 mm apart (radii sum 100 mm -> 10 mm rest overlap).
    # Move j1=+0.02, j2=-0.02 -> centers 50 mm apart (50 mm overlap -> 40 mm excess!).
    q = np.zeros((4, 9), dtype=np.float32)
    q[:, 6] = 1.0  # identity xyzw quat
    q[:, 7] = 0.02
    q[:, 8] = -0.02
    rm = RetargetedMotion(
        name="slide",
        joint_q=q,
        sample_rate=30.0,
        dof_names=("j1", "j2"),
        root_coord_count=7,
    )
    ev = evaluate_retargeted_motion(rob, rm)
    assert ev.eval_self_pair_count >= 1
    assert ev.self_pen_max_mm == pytest.approx(40.0, abs=0.5)

    # 2b. 3-body prismatic chain (base -> slider -> tool, 300 mm rest clearance -> 50 mm overlap)
    # MUST NOT be excluded as a rotary gimbal housing; must report 50 mm penetration.
    urdf_chain = tmp_path / "prismatic_chain.urdf"
    urdf_chain.write_text(
        """<robot name="pchain">
  <link name="base">
    <inertial><mass value="1.0"/>
      <inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial>
    <collision><geometry><sphere radius="0.05"/></geometry></collision>
  </link>
  <link name="slider">
    <inertial><mass value="0.5"/>
      <inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial>
    <collision><geometry><box size="0.02 0.02 0.02"/></geometry></collision>
  </link>
  <link name="tool">
    <inertial><mass value="0.5"/>
      <inertia ixx="0.01" iyy="0.01" izz="0.01" ixy="0" ixz="0" iyz="0"/></inertial>
    <collision><geometry><sphere radius="0.05"/></geometry></collision>
  </link>
  <joint name="j1" type="prismatic">
    <parent link="base"/><child link="slider"/><origin xyz="0.2 0 0"/><axis xyz="1 0 0"/>
    <limit lower="-0.5" upper="0.5" effort="10" velocity="5"/>
  </joint>
  <joint name="j2" type="prismatic">
    <parent link="slider"/><child link="tool"/><origin xyz="0.2 0 0"/><axis xyz="1 0 0"/>
    <limit lower="-0.5" upper="0.5" effort="10" velocity="5"/>
  </joint>
</robot>""",
        encoding="utf-8",
    )
    preset_c = RobotPreset(
        name="pchain",
        display_name="PChain",
        root_dir=tmp_path,
        urdf_path=urdf_chain,
        dof_order=["j1", "j2"],
        ik_map={"hips": "base"},
    )
    rob_c = load_robot(preset_c)
    # At q=0: tool at x=0.40 -> 300 mm clearance from base sphere (r=0.05 each).
    # Set j1=0, j2=-0.35 -> tool at x=0.05 -> 50 mm penetration with base sphere!
    qc = np.zeros((4, 9), dtype=np.float32)
    qc[:, 6] = 1.0
    qc[:, 8] = -0.35
    ev_c = evaluate_retargeted_motion(
        rob_c,
        RetargetedMotion(
            name="pchain_hit",
            joint_q=qc,
            sample_rate=30.0,
            dof_names=("j1", "j2"),
            root_coord_count=7,
        ),
    )
    assert ev_c.eval_self_pair_count >= 1
    assert ev_c.self_pen_max_mm == pytest.approx(50.0, abs=0.5)

    # 3. LAFAN LeftToe / RightToe bone names resolve as source_h2r (ankle+toe).
    hier = Hierarchy.from_parent_names(
        ["Hips", "LeftFoot", "LeftToe", "RightFoot", "RightToe"],
        [None, "Hips", "LeftFoot", "Hips", "RightFoot"],
    )
    pos = np.zeros((10, 5, 3), dtype=np.float32)
    quat = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (10, 5, 1))
    src = Motion(name="lafan_test", hierarchy=hier, positions=pos, quaternions=quat, framerate=30.0)
    _mask, src_kind = _resolve_contact_mask(
        n_frames=10,
        fps=30.0,
        foot_z_min=np.zeros((10, 2)),
        ground_z=0.0,
        source_motion=src,
        source_contact=None,
        is_r2r=False,
    )
    assert src_kind == "source_h2r"
