# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""Acceptance tests for Phase 6C (window-repair, H2 teleop fix, offline prep, WebUI/GUI SOTA)."""

from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from hhtools.core.math import quaternion as Q
from hhtools.retarget.frax_backend import FraxConfig, frax_available
from hhtools.retarget.frax_backend.arms import (
    _bone_arm_rotations_sequential,
    _infer_torso_forward,
    _infer_torso_forward_batch,
    _orthonormal_frame_batch,
    bone_arm_rotations_for_side,
    compute_dual_arm_rest_basis,
    orthonormal_frame,
)
from hhtools.retarget.frax_backend.window_repair import (
    DEFAULT_DETECT_DEG_PER_S3,
    DEFAULT_DETECT_MPS3,
    WindowRepairSettings,
    bspline_basis,
    link_jerks,
    plan_windows,
)
from hhtools.retarget.teleop.locomotion import TeleopLocomotionConfig


def test_window_repair_module_has_zero_heavy_top_level_imports() -> None:
    """Importing window_repair must not pull in JAX, frax, MuJoCo, or SciPy."""
    code = (
        "import sys; "
        "import hhtools.retarget.frax_backend.window_repair; "
        "banned = ('jax', 'frax', 'mujoco', 'torch', 'elastiqp', 'trimesh', 'coacd', 'scipy'); "
        "loaded = [m for m in banned if m in sys.modules]; "
        "assert not loaded, f'Heavy modules leaked: {loaded}'"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, res.stderr or res.stdout


def test_h2_teleop_default_qp_budget_and_config_validation() -> None:
    """Default TeleopLocomotionConfig raises qp_max_iter to 60 to avoid cold-start latch-up."""
    cfg = TeleopLocomotionConfig()
    assert cfg.qp_max_iter == 60
    assert cfg.fast_qp is True

    fcfg = FraxConfig.from_profile("emr")
    assert fcfg.window_repair is False
    assert fcfg.window_repair_causes == "constraint"
    assert fcfg.window_repair_detect_mps3 == DEFAULT_DETECT_MPS3
    assert fcfg.window_repair_detect_deg_per_s3 == DEFAULT_DETECT_DEG_PER_S3

    with pytest.raises(ValueError, match="qp_max_iter"):
        TeleopLocomotionConfig(qp_max_iter=0)
    with pytest.raises(ValueError, match="qp_max_iter"):
        TeleopLocomotionConfig(qp_max_iter=-5)
    with pytest.raises(ValueError, match="qp_max_iter"):
        TeleopLocomotionConfig(qp_max_iter="abc")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="qp_max_iter"):
        TeleopLocomotionConfig(qp_max_iter=True)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="window_repair must be a boolean"):
        FraxConfig(window_repair="true")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="window_repair_causes"):
        FraxConfig(window_repair_causes="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="window_repair_detect_mps3"):
        FraxConfig(window_repair_detect_mps3=0.0)


def test_ensure_continuous_vectorized_exact_parity() -> None:
    """Vectorized quaternion sign-continuity matches reference loop across dtypes and shapes."""
    rng = np.random.default_rng(7)
    for dtype in (np.float32, np.float64):
        q = rng.normal(size=(120, 9, 4)).astype(dtype)
        q /= np.linalg.norm(q, axis=-1, keepdims=True)
        # Inject random sign flips.
        flips = rng.choice([-1.0, 1.0], size=(120, 9, 1)).astype(dtype)
        q *= flips

        # Reference sequential loop.
        ref = q.copy()
        for f in range(1, ref.shape[0]):
            dots = np.sum(ref[f] * ref[f - 1], axis=-1)
            ref[f][dots < 0.0] *= -1.0

        got = Q.ensure_continuous(q)
        assert got.dtype == dtype
        np.testing.assert_array_equal(got, ref)

    # Edge lengths 0 and 1, plus 1D (4,) rejection matching base reshape semantics.
    empty = np.zeros((0, 3, 4), dtype=np.float64)
    assert Q.ensure_continuous(empty).shape == (0, 3, 4)
    one = np.array([[[0.0, 0.0, 0.0, 1.0]]], dtype=np.float64)
    np.testing.assert_array_equal(Q.ensure_continuous(one), one)
    with pytest.raises(ValueError, match="quaternion array"):
        Q.ensure_continuous(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64))


def test_arms_vectorized_exact_parity_with_sequential() -> None:
    """Vectorized arms.py matches sequential implementation to < 1e-13 across all bands."""
    n = 200
    t = np.linspace(0.0, 4.0 * math.pi, n)

    ps = np.stack([0.1 * np.sin(t), np.full(n, 0.2), np.full(n, 1.4)], axis=-1)
    u_dir = np.stack([0.2 * np.cos(t), np.full(n, 0.9), -0.3 * np.sin(t)], axis=-1)
    u_dir /= np.linalg.norm(u_dir, axis=-1, keepdims=True)
    pe = ps + 0.30 * u_dir

    # Sweep bend angle from 0° (straight) through transition band (8-22°) to 90° (bent).
    bend = np.deg2rad(np.concatenate([np.linspace(0.0, 45.0, 100), np.linspace(45.0, 0.0, 100)]))
    v_dir = np.cos(bend)[:, None] * u_dir + np.sin(bend)[:, None] * np.array([0.0, 0.0, 1.0])
    v_dir /= np.linalg.norm(v_dir, axis=-1, keepdims=True)
    pw = pe + 0.28 * v_dir

    # Build smooth valid SO(3) shoulder/elbow matrices via orthonormal_frame.
    rs = _orthonormal_frame_batch(u_dir, np.tile([0.0, 0.0, 1.0], (n, 1)))
    re = _orthonormal_frame_batch(v_dir, np.tile([0.0, 0.0, 1.0], (n, 1)))
    for i in (0, 17, 100, 199):
        np.testing.assert_allclose(rs[i], orthonormal_frame(u_dir[i], [0.0, 0.0, 1.0]), atol=1e-15)

    # Inject degenerate frame and check fallback equivalence.
    pw_deg = pw.copy()
    pw_deg[50] = pe[50]  # zero-length forearm

    basis = compute_dual_arm_rest_basis(ps[0], pe[0], pw[0], rs[0], re[0])
    fwd = _infer_torso_forward_batch(
        ps,
        ps - np.array([0.0, 0.4, 0.0]),
        ps - np.array([0.0, 0.2, 0.5]),
        ps - np.array([0.0, 0.2, 0.1]),
    )
    for i in (0, 42, 150):
        ref_f = _infer_torso_forward(
            ps[i],
            ps[i] - np.array([0.0, 0.4, 0.0]),
            ps[i] - np.array([0.0, 0.2, 0.5]),
            ps[i] - np.array([0.0, 0.2, 0.1]),
        )
        np.testing.assert_allclose(fwd[i], ref_f, atol=1e-15)

    ru_vec, rf_vec = bone_arm_rotations_for_side(
        ps, pe, pw_deg, rs, re, basis=basis, forward_world=fwd
    )
    ru_seq, rf_seq = _bone_arm_rotations_sequential(
        ps,
        pe,
        pw_deg,
        rs,
        re,
        basis.b_upper.T,
        basis.b_fore.T,
        basis.n_upper_local,
        fwd,
        math.sin(math.radians(8.0)),
        math.sin(math.radians(22.0)),
    )
    assert np.max(np.abs(ru_vec - ru_seq)) < 1e-13
    assert np.max(np.abs(rf_vec - rf_seq)) < 1e-13

    # M1 mutant killer: full_bend -> in_blend across the +/-pi twist branch cut needs phi seed.
    # Build 6 frames where u = +X, h_fb = +Y, and h_bend crosses from +170 deg (frame 1, full_bend)
    # to -170 deg (frame 2, in_blend).
    ps_m1 = np.zeros((6, 3), dtype=np.float64)
    u_m1 = np.tile([1.0, 0.0, 0.0], (6, 1))
    pe_m1 = ps_m1 + 0.30 * u_m1
    bends_m1 = np.deg2rad([35.0, 35.0, 15.0, 15.0, 15.0, 35.0])
    # Twist angle phi around u: cross(u, v) direction rotates from +170 deg to -170 deg.
    phis_m1 = np.deg2rad([170.0, 170.0, -170.0, -165.0, -160.0, 170.0])
    # If h_fb = +Y and e_b = u x h_fb = +Z, then h_bend = cos(phi)*Y + sin(phi)*Z,
    # so v_perp = h_bend x u = sin(phi)*Y - cos(phi)*Z gives cross(u, v_perp) = h_bend.
    v_m1 = np.stack(
        [
            np.cos(bends_m1),
            np.sin(bends_m1) * np.sin(phis_m1),
            -np.sin(bends_m1) * np.cos(phis_m1),
        ],
        axis=-1,
    )
    pw_m1 = pe_m1 + 0.28 * v_m1
    rs_m1 = np.broadcast_to(np.eye(3, dtype=np.float64), (6, 3, 3)).copy()
    re_m1 = rs_m1.copy()
    basis_m1 = compute_dual_arm_rest_basis(ps_m1[0], pe_m1[0], pw_m1[0], rs_m1[0], re_m1[0])
    # Force n_upper_local = +Y so raw_n = +Y = h_fb cleanly.
    from dataclasses import replace as _dc_replace

    basis_m1 = _dc_replace(
        basis_m1,
        n_upper_local=np.array([0.0, 1.0, 0.0], dtype=np.float64),
    )
    ru_m1_v, rf_m1_v = bone_arm_rotations_for_side(
        ps_m1, pe_m1, pw_m1, rs_m1, re_m1, basis=basis_m1
    )
    ru_m1_s, rf_m1_s = _bone_arm_rotations_sequential(
        ps_m1,
        pe_m1,
        pw_m1,
        rs_m1,
        re_m1,
        basis_m1.b_upper.T,
        basis_m1.b_fore.T,
        basis_m1.n_upper_local,
        None,
        math.sin(math.radians(8.0)),
        math.sin(math.radians(22.0)),
    )
    assert np.max(np.abs(ru_m1_v - ru_m1_s)) < 1e-13
    assert np.max(np.abs(rf_m1_v - rf_m1_s)) < 1e-13

    # M2 mutant killer: frame where rs @ n_upper_local is parallel to u triggers
    # the sequential fallback path.
    rs_m2 = rs_m1.copy()
    # Rotate frame 3 so column 1 (+Y) maps onto +X (parallel to u = +X -> nh_fb == 0!).
    rs_m2[3] = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    ru_m2_v, rf_m2_v = bone_arm_rotations_for_side(
        ps_m1, pe_m1, pw_m1, rs_m2, re_m1, basis=basis_m1
    )
    ru_m2_s, rf_m2_s = _bone_arm_rotations_sequential(
        ps_m1,
        pe_m1,
        pw_m1,
        rs_m2,
        re_m1,
        basis_m1.b_upper.T,
        basis_m1.b_fore.T,
        basis_m1.n_upper_local,
        None,
        math.sin(math.radians(8.0)),
        math.sin(math.radians(22.0)),
    )
    assert np.max(np.abs(ru_m2_v - ru_m2_s)) < 1e-13
    assert np.max(np.abs(rf_m2_v - rf_m2_s)) < 1e-13


def test_load_calibration_cache_content_invalidation_and_isolation(tmp_path: Path) -> None:
    """load_calibration caches by bytes, bounds LRU, isolates copies, and reports YAML paths."""
    import yaml

    from hhtools.retarget.calibration.calibration import (
        _CALIBRATION_LOAD_CACHE,
        _CALIBRATION_LOAD_CACHE_MAX,
        load_calibration,
    )

    cal_file = tmp_path / "retarget_calibration_smpl.yaml"
    content_a = "robot: rp1\nreference: smpl\ncalibrated_joint_q:\n  j1: 0.1000\n"
    content_b = "robot: rp1\nreference: smpl\ncalibrated_joint_q:\n  j1: 0.2500\n"
    assert len(content_a) == len(content_b)

    cal_file.write_text(content_a, encoding="utf-8")
    st_a = cal_file.stat()

    c1 = load_calibration(cal_file)
    assert c1.calibrated_joint_q["j1"] == pytest.approx(0.1)
    # Cache hit returns a distinct isolated instance and dict copy.
    c1.calibrated_joint_q["j1"] = 999.0
    c2 = load_calibration(cal_file)
    assert c2 is not c1
    assert c2.calibrated_joint_q is not c1.calibrated_joint_q
    assert c2.calibrated_joint_q["j1"] == pytest.approx(0.1)

    # Rewrite with different content, identical byte size, and identical mtime!
    cal_file.write_text(content_b, encoding="utf-8")
    os.utime(cal_file, ns=(st_a.st_atime_ns, st_a.st_mtime_ns))
    c3 = load_calibration(cal_file)
    assert c3.calibrated_joint_q["j1"] == pytest.approx(0.25)

    # Malformed YAML error preserves the file path (not "<unicode string>").
    bad_yaml = tmp_path / "broken_cal.yaml"
    bad_yaml.write_text("robot: [unclosed\n", encoding="utf-8")
    with pytest.raises(yaml.YAMLError) as exc_info:
        load_calibration(bad_yaml)
    assert str(bad_yaml) in str(exc_info.value)

    # LRU cache stays bounded at _CALIBRATION_LOAD_CACHE_MAX (64).
    for idx in range(_CALIBRATION_LOAD_CACHE_MAX + 6):
        f_i = tmp_path / f"cal_{idx}.yaml"
        f_i.write_text(
            f"robot: rp1\nreference: smpl\ncalibrated_joint_q:\n  j1: {idx * 0.001:.4f}\n",
            encoding="utf-8",
        )
        load_calibration(f_i)
    assert len(_CALIBRATION_LOAD_CACHE) <= _CALIBRATION_LOAD_CACHE_MAX


def test_window_repair_bspline_and_fps_normalized_physical_jerk() -> None:
    """B-spline clamps endpoints/slopes, 180-deg flip is visible, and jerk is fps-invariant."""
    from hhtools.retarget.frax_backend.window_repair import _smooth_start

    basis = bspline_basis(21, 2)
    assert basis.shape[0] == 21 and basis.shape[1] >= 1
    # P2-1: exact zero endpoint values AND zero endpoint first-step velocity changes!
    np.testing.assert_allclose(basis[0], 0.0, atol=0.0)
    np.testing.assert_allclose(basis[1] - basis[0], 0.0, atol=0.0)
    np.testing.assert_allclose(basis[-1], 0.0, atol=0.0)
    np.testing.assert_allclose(basis[-1] - basis[-2], 0.0, atol=0.0)
    assert float(np.max(basis)) > 0.5

    # P2-1: warm start leaves context + outer 2 free endpoint frames strictly unchanged.
    s_ws = WindowRepairSettings(context=2, half_window=10, smooth_start=7)
    q_win = np.zeros((25, 10), dtype=np.float64)
    q_win[:, 3] = 1.0  # unit wxyz root quat
    q_win[2, 7] = 1.0  # first free frame
    q_win[3, 7] = 0.8  # second free frame
    q_win[12, 7] = 2.0
    q_win[21, 7] = -0.5
    q_win[22, 7] = -1.0
    sm = _smooth_start(q_win, s_ws, nq_floating=7)
    np.testing.assert_allclose(sm[:4], q_win[:4], atol=0.0)
    np.testing.assert_allclose(sm[-4:], q_win[-4:], atol=0.0)

    # P1-4: exact 180-degree half-turn diag(-1, -1, 1) produces large non-zero angular jerk.
    r_flip = np.broadcast_to(np.eye(3, dtype=np.float64), (10, 1, 3, 3)).copy()
    r_flip[5, 0] = np.diag([-1.0, -1.0, 1.0])
    p_zero = np.zeros((10, 1, 3), dtype=np.float64)
    _, jr_flip = link_jerks(p_zero, r_flip, fps=30.0)
    assert float(jr_flip.max()) > 1_000_000.0

    # Cubic polynomial p(t) = (1/6) * a3 * t^3 has exact constant physical jerk a3 = 500 m/s^3.
    a3 = 500.0
    jerks_by_fps: dict[int, float] = {}
    for fps in (30, 60, 120):
        t = np.arange(fps * 2, dtype=np.float64) / float(fps)
        p = np.zeros((len(t), 1, 3), dtype=np.float64)
        p[:, 0, 0] = (a3 / 6.0) * (t**3)
        r = np.broadcast_to(np.eye(3, dtype=np.float64), (len(t), 1, 3, 3)).copy()
        jp, jr = link_jerks(p, r, fps=float(fps))
        # Interior frames match a3 = 500.0 m/s^3 across all frame rates (float64 3rd-diff tol).
        jerks_by_fps[fps] = float(np.median(jp[4:-4, 0]))
        assert float(np.max(np.abs(jp[2:-3, 0] - a3))) < 1e-4
        assert float(np.max(jr)) < 1e-12
    assert abs(jerks_by_fps[30] - jerks_by_fps[60]) < 1e-4
    assert abs(jerks_by_fps[30] - jerks_by_fps[120]) < 1e-4

    # Window clustering respects valid_lo / valid_hi and context margins.
    s = WindowRepairSettings()
    wins = plan_windows(np.array([30, 32, 90]), 120, s, valid_lo=5, valid_hi=115)
    assert len(wins) == 2
    for a, b, _, _ in wins:
        assert b - a == 2 * s.half_window + 1
        assert a >= 5 and b <= 115


@pytest.mark.skipif(not frax_available(), reason="retarget-frax extra not installed")
def test_window_repair_end_to_end_reduces_pop_preserves_cache_and_guard(tmp_path: Path) -> None:
    """Window repair lowers injected pop jerk, shares _SOLVER_CACHE, and guards regressions."""
    from hhtools.retarget.frax_backend.pipeline import (
        _SOLVER_CACHE,
        FraxPipeline,
        _solver_for,
    )
    from hhtools.retarget.frax_backend.window_repair import (
        _get_kernels,
        _guard,
        repair_solved_trajectory,
    )
    from hhtools.retarget.ik_pipeline import PipelineConfig
    from hhtools.retarget.newton_basic.config import ScalerConfig
    from tests.retarget.frax_toy_robot import write_toy_robot

    robot = write_toy_robot(tmp_path)
    cfg_off = FraxConfig.from_profile("emr").with_overrides(window_repair=False)
    cfg_on = FraxConfig.from_profile("emr").with_overrides(
        window_repair=True, window_repair_causes="all"
    )
    pcfg = PipelineConfig(num_initialization_frames=0, num_stabilization_frames=0)
    scfg = ScalerConfig()
    p_off = FraxPipeline(robot, scaler_config=scfg, pipeline_config=pcfg, frax_config=cfg_off)
    p_on = FraxPipeline(robot, scaler_config=scfg, pipeline_config=pcfg, frax_config=cfg_on)

    # 1. Toggling window_repair reuses the exact same cached _Solver (0 main-solver recompile).
    entries = p_off.ik_mapping.entries
    s_off = _solver_for(p_off, entries, 30.0)
    n_cache_before = len(_SOLVER_CACHE)
    s_on = _solver_for(p_on, entries, 30.0)
    assert s_off is s_on
    assert len(_SOLVER_CACHE) == n_cache_before

    # 2. Build a clean synthetic 60-frame trajectory in frax space and inject a single-frame pop.
    n_frames = 60
    fps = 30.0
    q0 = np.asarray(s_on.model.robot.default_configuration, dtype=np.float64).copy()
    q0[2] = 0.85
    q_clean = np.tile(q0, (n_frames, 1))
    # Smooth gentle motion on actuated joint 0.
    t = np.linspace(0.0, 2.0, n_frames)
    q_clean[:, 7] = 0.15 * np.sin(math.pi * t)

    # Evaluate FK targets on the clean trajectory so tracking targets are smooth.
    k = _get_kernels(s_on, WindowRepairSettings(causes="all"))
    import jax.numpy as jnp

    tfs_clean = np.stack(
        [
            np.asarray(s_on.model.robot.joint_to_world_transforms(jnp.asarray(q_clean[i])))
            for i in range(n_frames)
        ],
        axis=0,
    )
    t_joints = np.asarray(k.pos_task.joints, dtype=np.int64)
    r_joints = np.asarray(k.rot_task.joints, dtype=np.int64)
    frames = {
        "pos": tfs_clean[:, t_joints][..., :3, 3].copy(),
        "rmat": tfs_clean[:, r_joints][..., :3, :3].copy(),
        "w_pos": np.ones((n_frames, len(t_joints)), dtype=np.float64) * 10.0,
        "w_rot": np.ones((n_frames, len(r_joints)), dtype=np.float64) * 5.0,
    }
    if s_on.has_no_slip_task:
        frames["contact_w"] = np.zeros((n_frames, 2), dtype=np.float64)
        frames["plant_w"] = np.zeros((n_frames, 2), dtype=np.float64)

    # Inject a sharp 1-frame pop at frame 32 on actuated joint 0.
    q_popped = q_clean.copy()
    q_popped[32, 7] += 0.65

    q_rep, wr_stats = repair_solved_trajectory(
        s_on,
        q_popped,
        frames,
        fps,
        settings=WindowRepairSettings(causes="all", detect_mps3=500.0, detect_deg_per_s3=50_000.0),
    )
    assert wr_stats["pops"] >= 1
    assert wr_stats["kept"] >= 1
    assert wr_stats["changed_frames"] > 0

    # Peak normalized link jerk strictly dropped, and frames outside kept windows are bit-identical.
    tf_before = k.link_poses(q_popped)
    tf_after = k.link_poses(q_rep)
    jp_b, jr_b = link_jerks(tf_before[..., :3, 3], tf_before[..., :3, :3], fps=fps)
    jp_a, jr_a = link_jerks(tf_after[..., :3, 3], tf_after[..., :3, :3], fps=fps)
    s_eval = WindowRepairSettings(causes="all", detect_mps3=500.0, detect_deg_per_s3=50_000.0)
    norm_b = float(np.maximum(jp_b / s_eval.detect_mps3, jr_b / s_eval.detect_deg_per_s3).max())
    norm_a = float(np.maximum(jp_a / s_eval.detect_mps3, jr_a / s_eval.detect_deg_per_s3).max())
    assert norm_a < norm_b
    kept_mask = np.zeros(n_frames, dtype=bool)
    for a, b in wr_stats["kept_windows"]:
        kept_mask[a:b] = True
    np.testing.assert_array_equal(q_rep[~kept_mask], q_popped[~kept_mask])

    # P1-6: float32 references on the same solver reuse/compile cleanly without JAX TypeError,
    # and changing detector-only thresholds does NOT bloat _window_repair_kernels.
    frames_f32 = {kk: arr.astype(np.float32) for kk, arr in frames.items()}
    q_rep_f32, wr_stats_f32 = repair_solved_trajectory(
        s_on,
        q_popped,
        frames_f32,
        fps,
        settings=WindowRepairSettings(causes="all", detect_mps3=480.0, detect_deg_per_s3=48_000.0),
    )
    assert wr_stats_f32["kept"] >= 1
    assert np.all(np.isfinite(q_rep_f32))
    for thresh in (400.0, 410.0, 420.0, 430.0, 440.0, 450.0, 460.0, 470.0):
        _get_kernels(s_on, WindowRepairSettings(causes="all", detect_mps3=thresh))
    assert len(s_on._window_repair_kernels) == 1

    # P2-3: forced QP non-convergence (qp_max_iter=1) must NOT report kept >= 1.
    q_fail, wr_fail = repair_solved_trajectory(
        s_on,
        q_popped,
        frames,
        fps,
        settings=WindowRepairSettings(
            causes="all",
            detect_mps3=500.0,
            detect_deg_per_s3=50_000.0,
            qp_max_iter=1,
            qp_eps=1e-12,
        ),
    )
    assert wr_fail["qp_failed_windows"] >= 1 or wr_fail["kept"] == 0
    if wr_fail["qp_failed_windows"] >= 1:
        assert wr_fail["reasons"].get("qp_failed", 0) >= 1
        np.testing.assert_array_equal(q_fail, q_popped)

    # 3. Guard rejects NaN, 1e308 overflow (P1-4), degraded smoothness, and boundary root_cap.
    bad_cand = q_popped.copy()
    bad_cand[25, 0] = np.nan
    reason_nan, _ = _guard(
        k,
        bad_cand,
        q_popped,
        20,
        41,
        fps,
        k.values(q_popped[20:41]),
        WindowRepairSettings(),
        tf_before,
        frames=frames,
    )
    assert reason_nan == "nonfinite"

    huge_cand = q_popped.copy()
    huge_cand[25, 0] = 1e308
    reason_huge, _ = _guard(
        k,
        huge_cand,
        q_popped,
        20,
        41,
        fps,
        k.values(q_popped[20:41]),
        WindowRepairSettings(),
        tf_before,
        frames=frames,
    )
    assert reason_huge == "nonfinite"

    worse_cand = q_popped.copy()
    worse_cand[32, 7] += 0.30  # makes the pop even worse!
    reason_worse, _ = _guard(
        k,
        worse_cand,
        q_popped,
        20,
        41,
        fps,
        k.values(q_popped[20:41]),
        WindowRepairSettings(),
        tf_before,
        frames=frames,
    )
    assert reason_worse == "not_smoother"

    # P1-3: boundary root angular turn exceeding frames["root_cap"] is rejected as root_speed.
    frames_rc = {**frames, "root_cap": np.full(n_frames, 10.0, dtype=np.float64)}
    fast_root = q_popped.copy()
    half_ang = 0.5 * (30.0 / fps)  # 30 rad/s turn vs 10 rad/s cap on boundary step 19 -> 20
    fast_root[20:41, 3:7] = np.array([math.cos(half_ang), 0.0, 0.0, math.sin(half_ang)])
    orig_rc_key = k.root_cap_key
    k.root_cap_key = "root_cap"
    try:
        reason_rc, _ = _guard(
            k,
            fast_root,
            q_popped,
            20,
            41,
            fps,
            k.values(q_popped[20:41]),
            WindowRepairSettings(),
            tf_before,
            frames=frames_rc,
        )
        assert reason_rc == "root_speed"
    finally:
        k.root_cap_key = orig_rc_key


def test_contracts_and_legacy_job_spec_validate_window_repair() -> None:
    """Execution contracts and JobSpec accept window_repair on FRAX and reject on non-FRAX."""
    from hhtools.contracts.execution import (
        AgentH2RExecutionParameters,
        AgentR2RExecutionParameters,
    )
    from hhtools.contracts.legacy_jobs import JobSpecError, normalize_job_spec

    ok_h2r = AgentH2RExecutionParameters(
        backend="frax",
        frax_profile="emr",
        window_repair=True,
        run_mode="full",
        human_height=1.7,
        foot_clamp_anti_penetration=False,
        retarget_profile="mimic",
        output_format="csv",
    )
    assert ok_h2r.window_repair is True

    with pytest.raises(ValueError, match="window_repair"):
        AgentH2RExecutionParameters(
            backend="newton",
            window_repair=True,
            run_mode="full",
            human_height=1.7,
            foot_clamp_anti_penetration=False,
            retarget_profile="mimic",
            output_format="csv",
        )

    ok_r2r = AgentR2RExecutionParameters(
        backend="frax",
        frax_profile="emr",
        window_repair=True,
        run_mode="full",
        output_format="csv",
    )
    assert ok_r2r.window_repair is True

    with pytest.raises(ValueError, match="window_repair"):
        AgentR2RExecutionParameters(
            backend="newton",
            window_repair=True,
            run_mode="full",
            output_format="csv",
        )

    spec_ok = normalize_job_spec(
        {
            "kind": "retarget",
            "request": {"backend": "frax", "frax_profile": "emr", "window_repair": True},
        }
    )
    assert spec_ok["request"]["window_repair"] is True

    with pytest.raises(JobSpecError, match="window_repair"):
        normalize_job_spec(
            {"kind": "retarget", "request": {"backend": "newton", "window_repair": True}}
        )
    with pytest.raises(JobSpecError, match="window_repair"):
        normalize_job_spec(
            {"kind": "retarget", "request": {"backend": "frax", "window_repair": "true"}}
        )


def test_web_routes_and_reproduce_cli_handle_window_repair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Web routes and reproduce-CLI forward window_repair on FRAX and reject non-FRAX."""
    from types import SimpleNamespace

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from hhtools.web.server.job_runtime import WebJobRuntime
    from hhtools.web.server.routes.batch import register_batch_routes
    from hhtools.web.server.routes.h2r import register_h2r_routes
    from hhtools.web.server.routes.r2r import register_r2r_routes

    class _RecordingJobs:
        def __init__(self) -> None:
            self.calls: list[tuple[str, dict]] = []

        def schedule(self, kind: str, request: dict, fn, *, args=(), **kw):
            self.calls.append((kind, dict(request)))
            return SimpleNamespace(id=f"{kind}-{len(self.calls)}")

        def reserve_slot(self):
            return SimpleNamespace(cancel=lambda: None)

    target = SimpleNamespace(
        preset=SimpleNamespace(name="target", urdf_path=tmp_path / "target" / "robot.urdf")
    )
    motion_stub = SimpleNamespace(terrain=None, objects=[])
    state = SimpleNamespace(
        motions={"loaded": {"motion": motion_stub}},
        r2r_sources={"loaded": {"source_robot": "source", "has_scene": False}},
        robots={
            "robot": SimpleNamespace(preset=SimpleNamespace()),
            "source": SimpleNamespace(),
            "target": target,
        },
    )
    jobs = _RecordingJobs()
    uploads = SimpleNamespace(store=None)
    app = FastAPI()
    register_h2r_routes(app, state=state, jobs=jobs)
    register_r2r_routes(app, state=state, jobs=jobs, uploads=uploads)
    register_batch_routes(app, state=state, jobs=jobs)

    monkeypatch.setattr(
        "hhtools.retarget.calibration.resolve_preset_calibration_file",
        lambda *args: tmp_path / "cal.yaml",
    )
    monkeypatch.setattr(
        "hhtools.retarget.robot_to_robot.load_r2r_calibration",
        lambda *args, **kw: {"j0": 0.0},
    )

    with TestClient(app) as client:
        # H2R
        ok_h2r = client.post(
            "/api/retarget",
            json={
                "robot": "robot",
                "motion_token": "loaded",
                "backend": "frax",
                "frax_profile": "emr",
                "window_repair": True,
            },
        )
        assert ok_h2r.status_code == 200
        assert jobs.calls[-1][1]["window_repair"] is True

        bad_h2r = client.post(
            "/api/retarget",
            json={
                "robot": "robot",
                "motion_token": "loaded",
                "backend": "newton",
                "window_repair": True,
            },
        )
        assert bad_h2r.status_code == 422

        # R2R
        ok_r2r = client.post(
            "/api/r2r/retarget",
            json={
                "source": "source",
                "target": "target",
                "source_token": "loaded",
                "backend": "frax",
                "frax_profile": "emr",
                "window_repair": True,
            },
        )
        assert ok_r2r.status_code == 200
        assert jobs.calls[-1][1]["window_repair"] is True

        bad_r2r = client.post(
            "/api/r2r/retarget",
            json={
                "source": "source",
                "target": "target",
                "source_token": "loaded",
                "backend": "newton",
                "window_repair": True,
            },
        )
        assert bad_r2r.status_code == 422

        # H2R Batch
        ok_batch = client.post(
            "/api/batch/retarget",
            json={
                "robot": "robot",
                "backend": "frax",
                "frax_profile": "emr",
                "window_repair": True,
            },
        )
        assert ok_batch.status_code == 200
        assert jobs.calls[-1][1]["window_repair"] is True

        bad_batch = client.post(
            "/api/batch/retarget",
            json={"robot": "robot", "backend": "newton", "window_repair": True},
        )
        assert bad_batch.status_code == 422

        # R2R Batch
        ok_r2rb = client.post(
            "/api/r2r/batch/retarget",
            json={
                "source": "source",
                "target": "target",
                "backend": "frax",
                "frax_profile": "emr",
                "window_repair": True,
            },
        )
        assert ok_r2rb.status_code == 200
        assert jobs.calls[-1][1]["window_repair"] is True

        bad_r2rb = client.post(
            "/api/r2r/batch/retarget",
            json={
                "source": "source",
                "target": "target",
                "backend": "newton",
                "window_repair": True,
            },
        )
        assert bad_r2rb.status_code == 422

    # Reproduce CLI emits --window-repair for flat FRAX jobs, omits it on scene
    # jobs (which use the banded smoother), and rejects it on non-FRAX backends.
    clip_file = tmp_path / "walk.npz"
    clip_file.write_bytes(b"npz")
    runtime = WebJobRuntime(
        state=SimpleNamespace(upload_root=tmp_path / "uploads"),
        scheduler=SimpleNamespace(),
        max_retained_jobs=10,
        job_ttl_seconds=60.0,
    )
    repro = runtime.cli_reproduction(
        "retarget",
        {
            "robot": "rp1",
            "source_path": str(clip_file),
            "backend": "frax",
            "frax_profile": "emr",
            "window_repair": True,
            "reference": "smpl",
            "has_scene": False,
        },
    )
    assert repro["available"] is True
    assert "--frax-profile emr" in str(repro["command"])
    assert "--window-repair" in str(repro["command"])

    scene_repro = runtime.cli_reproduction(
        "retarget",
        {
            "robot": "rp1",
            "source_path": str(clip_file),
            "backend": "frax",
            "frax_profile": "emr",
            "window_repair": True,
            "has_scene": True,
        },
    )
    assert scene_repro["available"] is True
    assert "--window-repair" not in str(scene_repro["command"])

    bad_repro = runtime.cli_reproduction(
        "retarget",
        {
            "robot": "rp1",
            "source_path": str(clip_file),
            "backend": "newton",
            "window_repair": True,
            "has_scene": False,
        },
    )
    assert bad_repro["available"] is False


def test_ensure_continuous_ties_nan_and_noncontiguous_views() -> None:
    """P2-2: ensure_continuous matches sequential loop on ties, NaNs, and transposed views."""
    from hhtools.core.math.quaternion import ensure_continuous

    def _ref_loop(q: np.ndarray) -> np.ndarray:
        out = np.array(q, dtype=q.dtype, copy=True, order="C")
        flat = out.reshape(out.shape[0], -1, 4)
        for f in range(1, flat.shape[0]):
            dots = np.sum(flat[f] * flat[f - 1], axis=-1)
            flat[f][dots < 0.0] *= -1.0
        return out

    # Tie (dot == 0) and NaN dot after a negative flip must reset sign propagation.
    q_edge = np.array(
        [
            [[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]],
            [[0.0, 0.0, 0.0, -1.0], [0.0, 0.0, 0.0, -1.0]],  # flip -> +1
            [[1.0, 0.0, 0.0, 0.0], [np.nan, 0.0, 0.0, 1.0]],  # dot==0 / NaN -> reset!
            [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
            [[-1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, -1.0]],
        ],
        dtype=np.float64,
    )
    got_edge = ensure_continuous(q_edge)
    exp_edge = _ref_loop(q_edge)
    np.testing.assert_allclose(got_edge, exp_edge, equal_nan=True)

    # Non-contiguous transposed (5, 3, 2, 4) view must be flipped properly in output.
    rng = np.random.default_rng(7)
    base = rng.normal(size=(3, 5, 2, 4))
    base /= np.linalg.norm(base, axis=-1, keepdims=True)
    view = base.transpose(1, 0, 2, 3)
    assert not view.flags["C_CONTIGUOUS"]
    got_view = ensure_continuous(view)
    exp_view = _ref_loop(view)
    np.testing.assert_array_equal(got_view, exp_view)


@pytest.mark.skipif(not frax_available(), reason="retarget-frax extra not installed")
def test_window_repair_per_contact_guard_narrow_limits_legacy_and_yaml(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Covers Astra P1-1, P1-2, P1-3, P1-5, and P2-4 regressions directly."""
    from types import SimpleNamespace

    from hhtools.retarget.frax_backend.config import frax_config_for_preset
    from hhtools.retarget.frax_backend.pipeline import FraxPipeline, _solver_for
    from hhtools.retarget.frax_backend.window_repair import (
        _get_kernels,
        _guard,
        repair_solved_trajectory,
    )
    from hhtools.retarget.ik_pipeline import PipelineConfig
    from hhtools.retarget.newton_basic.config import ScalerConfig
    from tests.retarget.frax_toy_robot import write_toy_robot

    # P2-4: YAML preset parser reads all four window_repair* fields with zero warnings.
    preset_stub = SimpleNamespace(
        name="yaml_test",
        meta={
            "retarget": {
                "frax": {
                    "profile": "emr",
                    "window_repair": True,
                    "window_repair_causes": "all",
                    "window_repair_detect_mps3": 17.5,
                    "window_repair_detect_deg_per_s3": 12345.0,
                }
            }
        },
    )
    with caplog.at_level("WARNING"):
        cfg_yaml = frax_config_for_preset(preset_stub)
    assert cfg_yaml.window_repair is True
    assert cfg_yaml.window_repair_causes == "all"
    assert cfg_yaml.window_repair_detect_mps3 == pytest.approx(17.5)
    assert cfg_yaml.window_repair_detect_deg_per_s3 == pytest.approx(12345.0)
    assert "unknown" not in caplog.text.lower()

    robot = write_toy_robot(tmp_path)
    pcfg = PipelineConfig(num_initialization_frames=0, num_stabilization_frames=0)
    scfg = ScalerConfig()

    # P1-1 & P1-3 & P1-5 on EMR solver:
    p_emr = FraxPipeline(
        robot,
        scaler_config=scfg,
        pipeline_config=pcfg,
        frax_config=FraxConfig.from_profile("emr").with_overrides(window_repair=True),
    )
    s_emr = _solver_for(p_emr, p_emr.ik_mapping.entries, 30.0)
    k_emr = _get_kernels(s_emr, WindowRepairSettings(causes="all"))
    # P1-5: pelvis_index comes from wrapper (not None), and damping is not baked into reg.
    assert k_emr.pelvis_index == s_emr.pelvis_index
    assert k_emr.pelvis_index is not None
    assert k_emr.root_w > 0.0

    # P1-1: per-contact comparison rejects one floor point regressing even when another is deeper.
    q0 = np.asarray(s_emr.model.robot.default_configuration, dtype=np.float64).copy()
    q0[2] = 0.85
    q_base = np.tile(q0, (40, 1))
    tf_base = k_emr.link_poses(q_base)
    vals_base = k_emr.values_np(tf_base[10:31], q=q_base[10:31])
    assert "floor_points" in vals_base
    assert vals_base["floor_points"].ndim == 2 and vals_base["floor_points"].shape[1] >= 2
    # Simulate baseline where point 0 is at -20 mm and point 1 is at -43 mm, then candidate
    # lowers point 0 to -39.64 mm while point 1 stays at -43 mm: _guard MUST reject via per-point
    # comparison even though the per-frame min stays at -43 mm!
    fake_base = {kk: arr.copy() for kk, arr in vals_base.items()}
    fake_base["floor_points"][:, 0] = -0.020
    fake_base["floor_points"][:, 1] = -0.043
    fake_cand = {kk: arr.copy() for kk, arr in fake_base.items()}
    fake_cand["floor_points"][5, 0] = -0.03964
    orig_values_np = k_emr.values_np
    k_emr.values_np = lambda *_a, **_kw: fake_cand  # type: ignore[method-assign]
    try:
        reason_pc, _ = _guard(
            k_emr,
            q_base,
            q_base,
            10,
            31,
            30.0,
            fake_base,
            WindowRepairSettings(),
            tf_base,
        )
        assert reason_pc.startswith("floor_points:")
    finally:
        k_emr.values_np = orig_values_np

    # P1-3: narrow joint limit [-0.003, 0.003] must reject 0.030 rad in _guard.
    orig_lo, orig_hi = k_emr.q_min.copy(), k_emr.q_max.copy()
    orig_has_lo, orig_has_hi, orig_locked = (
        k_emr.has_lo.copy(),
        k_emr.has_hi.copy(),
        k_emr.locked.copy(),
    )
    try:
        k_emr.q_min[0] = -0.003
        k_emr.q_max[0] = 0.003
        k_emr.has_lo[0] = True
        k_emr.has_hi[0] = True
        k_emr.locked[0] = False
        q_narrow = q_base.copy()
        q_narrow[15, k_emr.nq_f] = 0.030
        reason_lim, _ = _guard(
            k_emr,
            q_narrow,
            q_base,
            10,
            31,
            30.0,
            vals_base,
            WindowRepairSettings(),
            tf_base,
        )
        assert reason_lim == "joint_limit"
    finally:
        k_emr.q_min[:] = orig_lo
        k_emr.q_max[:] = orig_hi
        k_emr.has_lo[:] = orig_has_lo
        k_emr.has_hi[:] = orig_has_hi
        k_emr.locked[:] = orig_locked

    # P1-2: Legacy sphere FloorConstraint & SelfCollisionConstraint are preserved in repair kernel!
    p_leg = FraxPipeline(
        robot,
        scaler_config=scfg,
        pipeline_config=pcfg,
        frax_config=FraxConfig.from_profile("legacy").with_overrides(window_repair=True),
    )
    s_leg = _solver_for(p_leg, p_leg.ik_mapping.entries, 30.0)
    k_leg = _get_kernels(s_leg, WindowRepairSettings(causes="all"))
    assert "floor_spheres" in k_leg.keys
    # Dropping root by 0.9 m below floor MUST be rejected by _guard on legacy sphere solver!
    q_leg_base = np.tile(q0, (40, 1))
    tf_leg_base = k_leg.link_poses(q_leg_base)
    vals_leg_base = k_leg.values_np(tf_leg_base[10:31], q=q_leg_base[10:31])
    q_leg_drop = q_leg_base.copy()
    q_leg_drop[10:31, 2] -= 0.9
    reason_leg, _ = _guard(
        k_leg,
        q_leg_drop,
        q_leg_base,
        10,
        31,
        30.0,
        vals_leg_base,
        WindowRepairSettings(),
        tf_leg_base,
    )
    assert reason_leg.startswith("floor_spheres:")

    # P1-2 fail-closed: an unrecognized constraint causes repair to skip cleanly without edits.
    k_leg.unsupported_constraints = ("CustomUnimplementedConstraint",)
    try:
        q_skip, skip_stats = repair_solved_trajectory(
            s_leg,
            q_leg_base,
            {"pos": np.zeros((40, 1, 3)), "rmat": np.broadcast_to(np.eye(3), (40, 1, 3, 3)).copy()},
            30.0,
            settings=WindowRepairSettings(causes="all"),
        )
        assert skip_stats.get("skipped_reason", "").startswith("unsupported_constraints:")
        np.testing.assert_array_equal(q_skip, q_leg_base)
    finally:
        k_leg.unsupported_constraints = ()


def test_agent_preflight_and_executors_forward_window_repair(tmp_path: Path) -> None:
    """P1-8: Agent H2R/R2R preflight, upgrade, and executors accept and forward window_repair."""
    import threading
    from datetime import UTC, datetime
    from types import SimpleNamespace

    from hhtools.agent.h2r_job_executor import (
        H2RExecutorBindings,
        H2RJobExecutor,
        H2RPreview,
        ResolvedMotion,
    )
    from hhtools.agent.r2r_job_executor import (
        PreparedR2RSource,
        R2RExecutorBindings,
        R2RJobExecutor,
        R2RPreview,
        ResolvedR2RTrajectory,
    )
    from hhtools.contracts import (
        AssetCategory,
        JobSpecCalibration,
        JobSpecInput,
        JobSpecKind,
        JobSpecProvenance,
        JobSpecRobot,
        JobSpecV2,
        OutputPolicy,
        R2RPreflightRequest,
        RetargetPreflightRequest,
    )
    from hhtools.services.artifacts import ArtifactStore
    from hhtools.services.jobs import JobExecutionContext
    from hhtools.services.legacy_job_upgrade import _parameters as upgrade_parameters
    from hhtools.services.preflight import _normalize_parameters as h2r_normalize
    from hhtools.services.r2r_preflight import _normalize_parameters as r2r_normalize
    from tests.agent.test_emr_agent_wiring import (
        SHA_A,
        SHA_B,
        SHA_C,
        SHA_D,
        _backend,
        _inspection,
    )

    insp = _inspection()
    frax = _backend("frax")
    newton = _backend("newton")

    norm_h2r = h2r_normalize(
        RetargetPreflightRequest(
            motion_asset_id=f"asset:sha256:{SHA_A}",
            robot_id="rp1",
            backend="frax",
            parameters={"frax_profile": "emr", "window_repair": True},
        ),
        insp,
        backend=frax,
        reference="smpl",
        profile_source="user_overlay",
        default_human_height=1.7,
    )
    assert norm_h2r["window_repair"] is True

    with pytest.raises(Exception):  # noqa: B017 - _PreflightFailureError
        h2r_normalize(
            RetargetPreflightRequest(
                motion_asset_id=f"asset:sha256:{SHA_A}",
                robot_id="rp1",
                backend="newton",
                parameters={"window_repair": True},
            ),
            insp,
            backend=newton,
            reference="smpl",
            profile_source="user_overlay",
            default_human_height=1.7,
        )

    norm_r2r = r2r_normalize(
        R2RPreflightRequest(
            trajectory_asset_id=f"asset:sha256:{SHA_A}",
            source_robot_id="rp1",
            target_robot_id="h2",
            backend="frax",
            parameters={"frax_profile": "emr", "window_repair": True},
        ),
        insp,
        backend_limits={"max_retarget_frames": 10000, "max_retarget_fps": 120.0},
        backend_id="frax",
    )
    assert norm_r2r["window_repair"] is True

    upgraded = upgrade_parameters(
        {"backend": "frax", "frax_profile": "emr", "window_repair": True},
        "frax",
    )
    assert upgraded["window_repair"] is True

    # Execute H2RJobExecutor and R2RJobExecutor and confirm solver receives window_repair=True.
    captured_h2r: dict[str, object] = {}
    src_file = tmp_path / "clip.csv"
    src_file.write_text("0\n", encoding="utf-8")

    def _run_h2r(*args, **kwargs):
        captured_h2r.update(kwargs)
        return SimpleNamespace(
            num_frames=4,
            sample_rate=30.0,
            meta={"frax": {"window_repair": {"enabled": True, "kept": 1}}},
            joint_q=np.zeros((4, 8), dtype=np.float32),
            dof_names=("j0",),
        )

    def _write_h2r(retargeted, model, source_motion, output_root, **kw):
        p = Path(output_root) / "clip.csv"
        p.write_text("0\n", encoding="utf-8")
        return p

    h2r_exec = H2RJobExecutor(
        H2RExecutorBindings(
            validate_spec=lambda spec: None,
            resolve_motion=lambda asset_id: ResolvedMotion(
                asset_id=asset_id,
                category=AssetCategory.PLAIN_MOTION,
                source_path=src_file,
                stem="clip",
                dataset="lafan",
            ),
            load_motion=lambda resolved: SimpleNamespace(framerate=30.0, terrain=None, objects=[]),
            ground_motion=lambda m: m,
            prepare_motion=lambda m, fps: (m, 30.0),
            get_robot_model=lambda spec: SimpleNamespace(preset=SimpleNamespace(name="rp1")),
            run_retarget=_run_h2r,
            build_preview=lambda *a, **kw: H2RPreview(
                document={"ok": True}, diagnostics={"available": False}
            ),
            write_export=_write_h2r,
        ),
        temporary_root=tmp_path / "tmp_h2r",
    )
    h2r_spec = JobSpecV2(
        kind=JobSpecKind.RETARGET,
        plan_id=f"plan:sha256:{SHA_D}",
        inputs=[JobSpecInput(asset_id=f"asset:sha256:{SHA_A}", sha256=SHA_A)],
        robot=JobSpecRobot(robot_id="rp1", asset_id=f"asset:sha256:{SHA_B}", config_sha256=SHA_B),
        backend="frax",
        effective_parameters={
            "run_mode": "smoke",
            "limit_frames": 4,
            "human_height": 1.7,
            "foot_clamp_anti_penetration": False,
            "reference": "smpl",
            "retarget_profile": "user_overlay",
            "output_format": "csv",
            "frax_profile": "emr",
            "window_repair": True,
        },
        output_policy=OutputPolicy.CREATE_NEW,
        provenance=JobSpecProvenance(hhtools_git_commit="test", hhtools_dirty=False, python="3.13"),
        created_at=datetime(2026, 12, 10, tzinfo=UTC),
    )
    store = ArtifactStore(tmp_path / "artifacts")
    h2r_ctx = JobExecutionContext(
        job_id="job:h2r-wr",
        spec=h2r_spec,
        artifact_store=store,
        cancellation_event=threading.Event(),
        progress_callback=lambda item, delay: None,
    )
    h2r_res = h2r_exec(h2r_spec, h2r_ctx)
    assert captured_h2r["window_repair"] is True
    assert h2r_res.summary.get("window_repair") is True

    captured_r2r: dict[str, object] = {}

    def _run_r2r(*args, **kwargs):
        captured_r2r.update(kwargs)
        return SimpleNamespace(
            num_frames=4,
            sample_rate=30.0,
            meta={"frax": {"window_repair": {"enabled": True, "kept": 1}}},
            joint_q=np.zeros((4, 8), dtype=np.float32),
            dof_names=("j0",),
        )

    def _write_r2r(*args, **kwargs):
        p = Path(args[6]) / "clip.csv"
        p.write_text("0\n", encoding="utf-8")
        return p

    r2r_exec = R2RJobExecutor(
        R2RExecutorBindings(
            validate_spec=lambda spec: None,
            resolve_trajectory=lambda asset_id: ResolvedR2RTrajectory(
                asset_id=asset_id,
                source_robot_id="rp1",
                source_path=src_file,
                stem="clip",
                profile="mimic",
                has_scene=False,
            ),
            get_source_model=lambda spec: SimpleNamespace(preset=SimpleNamespace(name="rp1")),
            get_target_model=lambda spec: SimpleNamespace(preset=SimpleNamespace(name="h2")),
            prepare_source=lambda *a, **kw: PreparedR2RSource(
                motion=SimpleNamespace(framerate=30.0, terrain=None, objects=()),
                playback=object(),
                source_fps=30.0,
                num_frames=4,
                source_path=src_file,
                stem="clip",
            ),
            load_pair_calibration=lambda s, t: {"j0": 0.0},
            prepare_motion=lambda m, fps: (m, 30.0),
            run_r2r=_run_r2r,
            build_preview=lambda *a, **kw: R2RPreview(
                document={"ok": True}, diagnostics={"available": False}
            ),
            write_export=_write_r2r,
        ),
        temporary_root=tmp_path / "tmp_r2r",
    )
    r2r_spec = JobSpecV2(
        kind=JobSpecKind.R2R_RETARGET,
        plan_id=f"plan:sha256:{SHA_D}",
        inputs=[JobSpecInput(asset_id=f"asset:sha256:{SHA_A}", sha256=SHA_A)],
        source_robot=JobSpecRobot(
            robot_id="rp1", asset_id=f"asset:sha256:{SHA_B}", config_sha256=SHA_B
        ),
        robot=JobSpecRobot(robot_id="h2", asset_id=f"asset:sha256:{SHA_C}", config_sha256=SHA_C),
        calibration=JobSpecCalibration(calibration_id=f"cal:sha256:{SHA_D}", sha256=SHA_D),
        backend="frax",
        effective_parameters={
            "run_mode": "smoke",
            "limit_frames": 4,
            "source_fps": 30.0,
            "retarget_fps": None,
            "trajectory_profile": "mimic",
            "output_format": "csv",
            "frax_profile": "emr",
            "window_repair": True,
        },
        output_policy=OutputPolicy.CREATE_NEW,
        provenance=JobSpecProvenance(hhtools_git_commit="test", hhtools_dirty=False, python="3.13"),
        created_at=datetime(2026, 12, 10, tzinfo=UTC),
    )
    r2r_ctx = JobExecutionContext(
        job_id="job:r2r-wr",
        spec=r2r_spec,
        artifact_store=store,
        cancellation_event=threading.Event(),
        progress_callback=lambda item, delay: None,
    )
    r2r_res = r2r_exec(r2r_spec, r2r_ctx)
    assert captured_r2r["window_repair"] is True
    assert r2r_res.summary.get("window_repair") is True


def test_r2r_refined_object_poses_preview_and_export(tmp_path: Path) -> None:
    """P1-7: R2R preview and export output solver-refined object coordinates when selected."""
    from types import SimpleNamespace

    from hhtools.core.hierarchy import Hierarchy
    from hhtools.core.motion import Motion
    from hhtools.io.r2r_export_bundle import write_r2r_export_bundle
    from hhtools.io.r2r_scene import compute_r2r_target_scaled_scene
    from hhtools.retarget.retarget_result import RetargetedMotion

    src_dir = tmp_path / "clip_src"
    src_dir.mkdir()
    robot_csv = src_dir / "demo.csv"
    robot_csv.write_text("time,x,y,z\n0,0,0,0.8\n", encoding="utf-8")

    # Source object CSV: stationary at (1.0, 0.0, 0.5) for 4 frames.
    obj_csv = src_dir / "object_0_box.csv"
    obj_lines = [
        "# name: box",
        "# framerate: 30.0",
        "time,pos_x,pos_y,pos_z,quat_w,quat_x,quat_y,quat_z",
    ]
    for f in range(4):
        obj_lines.append(f"{f / 30.0:.6f},1.0,0.0,0.5,1.0,0.0,0.0,0.0")
    obj_csv.write_text("\n".join(obj_lines) + "\n", encoding="utf-8")

    hierarchy = Hierarchy(
        bone_names=["pelvis"],
        parent_indices=np.array([-1], dtype=np.int32),
        parent_names=[None],
    )
    motion = Motion(
        name="demo",
        hierarchy=hierarchy,
        positions=np.zeros((4, 1, 3), dtype=np.float32),
        quaternions=np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (4, 1, 1)),
        framerate=30.0,
    )

    # Distinct solver-refined object track shifted by (+0.25, -0.10, +0.05) m.
    refined_pos = np.tile(np.array([1.25, -0.10, 0.55], dtype=np.float32), (4, 1, 1))
    refined_quat_xyzw = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (4, 1, 1))
    ret_meta = {
        "objects_grounded": True,
        "object_feedback": {
            "refined_object_poses": {
                "positions": refined_pos,
                "quaternions_xyzw": refined_quat_xyzw,
            }
        },
    }

    # Raw preview uses scaled (1.0, 0.0, 0.5); refined preview uses (1.25, -0.10, 0.55).
    raw_scene = compute_r2r_target_scaled_scene(
        motion,
        scale_ratio=1.0,
        terrain_loader=lambda p: None,
        clip_dir=src_dir,
        profile="intermimic",
        robot_path=robot_csv,
        num_frames=4,
        framerate=30.0,
        retargeted_meta=ret_meta,
        use_refined_object_poses=False,
    )
    ref_scene = compute_r2r_target_scaled_scene(
        motion,
        scale_ratio=1.0,
        terrain_loader=lambda p: None,
        clip_dir=src_dir,
        profile="intermimic",
        robot_path=robot_csv,
        num_frames=4,
        framerate=30.0,
        retargeted_meta=ret_meta,
        use_refined_object_poses=True,
    )
    assert raw_scene is not None and ref_scene is not None
    assert raw_scene["object_poses_source"] == "raw"
    assert ref_scene["object_poses_source"] == "refined"
    np.testing.assert_allclose(raw_scene["objects"][0]["positions"][0], [1.0, 0.0, 0.5], atol=1e-4)
    np.testing.assert_allclose(
        ref_scene["objects"][0]["positions"][0], [1.25, -0.10, 0.55], atol=1e-4
    )

    # Export bundle writes the refined object coordinates when use_refined_object_poses=True.
    ret = RetargetedMotion(
        name="demo",
        dof_names=("j0",),
        joint_q=np.tile(np.array([0, 0, 0.8, 0, 0, 0, 1, 0], dtype=np.float32), (4, 1)),
        sample_rate=30.0,
        meta=ret_meta,
    )
    out_dir = tmp_path / "export_out"
    target_stub = SimpleNamespace(
        preset=SimpleNamespace(name="h2"),
        dof_names=lambda: ("j0",),
    )
    exported_folder = write_r2r_export_bundle(
        ret,
        target_stub,
        motion,
        scene_scale_ratio=1.0,
        entry={
            "source_path": str(robot_csv),
            "clip_dir": str(src_dir),
            "stem": "demo",
            "has_scene": True,
            "upload_profile": "intermimic",
        },
        out_root=out_dir,
        stem="demo",
        fps=None,
        fmt="csv",
        resample_fn=lambda r, f: (r.joint_q, r.sample_rate),
        pack_scene=False,
        use_refined_object_poses=True,
    )
    exported_obj = exported_folder / "object_0_box.csv"
    assert exported_obj.is_file()
    data_lines = [
        ln
        for ln in exported_obj.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.startswith("#") and not ln.startswith("time")
    ]
    row0 = [float(x) for x in data_lines[0].split(",")]
    np.testing.assert_allclose(row0[1:4], [1.25, -0.10, 0.55], atol=1e-4)


def test_explicit_false_window_repair_and_cli_repro_strict_bool(
    tmp_path: Path, monkeypatch
) -> None:
    """P2-5 & P2-6: explicit false on non-FRAX returns 422; cli_reproduction rejects strings."""
    from types import SimpleNamespace

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from hhtools.web.server.job_runtime import WebJobRuntime
    from hhtools.web.server.routes.batch import register_batch_routes
    from hhtools.web.server.routes.h2r import register_h2r_routes
    from hhtools.web.server.routes.r2r import register_r2r_routes

    class _Jobs:
        def schedule(self, kind, request, fn, *, args=(), **kw):
            return SimpleNamespace(id="j1")

        def reserve_slot(self):
            return SimpleNamespace(cancel=lambda: None)

    target = SimpleNamespace(
        preset=SimpleNamespace(name="target", urdf_path=tmp_path / "target" / "robot.urdf")
    )
    state = SimpleNamespace(
        motions={"loaded": {"motion": SimpleNamespace(terrain=None, objects=[])}},
        r2r_sources={"loaded": {"source_robot": "source", "has_scene": False}},
        robots={
            "robot": SimpleNamespace(preset=SimpleNamespace()),
            "source": SimpleNamespace(),
            "target": target,
        },
    )
    app = FastAPI()
    register_h2r_routes(app, state=state, jobs=_Jobs())
    register_r2r_routes(app, state=state, jobs=_Jobs(), uploads=SimpleNamespace(store=None))
    register_batch_routes(app, state=state, jobs=_Jobs())
    monkeypatch.setattr(
        "hhtools.retarget.calibration.resolve_preset_calibration_file",
        lambda *args: tmp_path / "cal.yaml",
    )
    monkeypatch.setattr(
        "hhtools.retarget.robot_to_robot.load_r2r_calibration",
        lambda *args, **kw: {"j0": 0.0},
    )

    with TestClient(app) as client:
        for url, payload in (
            (
                "/api/retarget",
                {
                    "robot": "robot",
                    "motion_token": "loaded",
                    "backend": "newton",
                    "window_repair": False,
                },
            ),
            (
                "/api/r2r/retarget",
                {
                    "source": "source",
                    "target": "target",
                    "source_token": "loaded",
                    "backend": "newton",
                    "window_repair": False,
                },
            ),
            (
                "/api/batch/retarget",
                {"robot": "robot", "backend": "newton", "window_repair": False},
            ),
            (
                "/api/r2r/batch/retarget",
                {
                    "source": "source",
                    "target": "target",
                    "backend": "newton",
                    "window_repair": False,
                },
            ),
        ):
            resp = client.post(url, json=payload)
            assert resp.status_code == 422, (
                f"{url} should reject explicit window_repair=False on newton"
            )

    # Stored string "false" in history must NOT turn into --window-repair.
    clip_file = tmp_path / "walk.npz"
    clip_file.write_bytes(b"npz")
    runtime = WebJobRuntime(
        state=SimpleNamespace(upload_root=tmp_path / "uploads"),
        scheduler=SimpleNamespace(),
        max_retained_jobs=10,
        job_ttl_seconds=60.0,
    )
    bad_str = runtime.cli_reproduction(
        "retarget",
        {
            "robot": "rp1",
            "source_path": str(clip_file),
            "backend": "frax",
            "frax_profile": "emr",
            "window_repair": "false",
            "has_scene": False,
        },
    )
    assert bad_str["available"] is False


def test_window_repair_line_search_rejection_limit_envelope_and_guard_padding(
    tmp_path: Path,
) -> None:
    """Covers Carbon P1-1 (line-search fail revert) and P2-1 (limit envelope & 3-frame guard)."""
    import jax.numpy as jnp

    from hhtools.retarget.frax_backend.pipeline import FraxPipeline, _solver_for
    from hhtools.retarget.frax_backend.window_repair import (
        _get_kernels,
        _guard,
        link_jerks,
        repair_solved_trajectory,
    )
    from hhtools.retarget.ik_pipeline import PipelineConfig
    from hhtools.retarget.newton_basic.config import ScalerConfig
    from tests.retarget.frax_toy_robot import write_toy_robot

    robot = write_toy_robot(tmp_path)
    p = FraxPipeline(
        robot,
        scaler_config=ScalerConfig(),
        pipeline_config=PipelineConfig(num_initialization_frames=0, num_stabilization_frames=0),
        frax_config=FraxConfig.from_profile("emr").with_overrides(window_repair=True),
    )
    s = _solver_for(p, p.ik_mapping.entries, 30.0)
    q0 = np.asarray(s.model.robot.default_configuration, dtype=np.float64).copy()

    # --- P1-1: all SQP line searches fail (qp_ok=True, step_accepted=False) -> reject & revert ---
    s_ls = WindowRepairSettings(
        causes="all", detect_mps3=500.0, detect_deg_per_s3=50_000.0, penalty=1e-6
    )
    k_ls = _get_kernels(s, s_ls)
    q_floor = q0.copy()
    q_floor[2] = 0.85 - float(k_ls.values(q_floor[None])["floor_points"].min())
    q_popped = np.tile(q_floor, (60, 1))
    arm_j = next(
        j
        for j in range(k_ls.n_act)
        if float(
            k_ls.values(
                np.vstack(
                    [
                        q_floor,
                        np.r_[
                            q_floor[: k_ls.nq_f + j],
                            q_floor[k_ls.nq_f + j] + 0.65,
                            q_floor[k_ls.nq_f + j + 1 :],
                        ],
                    ]
                )
            )["floor_points"].min()
        )
        >= -1e-9
    )
    q_popped[30, k_ls.nq_f + arm_j] += 0.65
    tfs_ls = np.stack(
        [
            np.asarray(s.model.robot.joint_to_world_transforms(jnp.asarray(q_floor)))
            for _ in range(60)
        ]
    )
    tj, rj = np.asarray(k_ls.pos_task.joints), np.asarray(k_ls.rot_task.joints)
    pos_tgt = tfs_ls[:, tj][..., :3, 3].copy()
    pos_tgt[:, :, 2] -= 5.0
    frames_ls = {
        "pos": pos_tgt,
        "rmat": tfs_ls[:, rj][..., :3, :3].copy(),
        "w_pos": np.full((60, len(tj)), 100.0),
        "w_rot": np.full((60, len(rj)), 5.0),
        "contact_w": np.zeros((60, 2)),
        "plant_w": np.zeros((60, 2)),
    }
    observed_qp: list[np.ndarray] = []
    observed_step: list[np.ndarray] = []
    orig_sqp = k_ls.sqp

    def _spy_sqp(wl: int, args: tuple):
        fn, cs = orig_sqp(wl, args)

        def _wrapped(*a):
            out = fn(*a)
            observed_qp.append(np.asarray(out["qp_ok"], dtype=bool))
            observed_step.append(np.asarray(out["step_accepted"], dtype=bool))
            return out

        return _wrapped, cs

    k_ls.sqp = _spy_sqp
    try:
        q_rep_ls, st_ls = repair_solved_trajectory(s, q_popped, frames_ls, 30.0, settings=s_ls)
    finally:
        k_ls.sqp = orig_sqp
    assert observed_qp and np.all(observed_qp[0])
    assert observed_step and not np.any(observed_step[0])
    assert st_ls["kept"] == 0
    assert st_ls["line_search_failed_windows"] >= 1
    assert st_ls["reasons"].get("line_search_failed", 0) >= 1
    assert st_ls["changed_frames"] == 0
    np.testing.assert_array_equal(q_rep_ls, q_popped)

    # Mixed failure (qp_ok=[True, False, False], step_accepted=[False, False, False])
    # must also reject and revert.
    def _mixed_fail_sqp(wl: int, args: tuple):
        fn, cs = orig_sqp(wl, args)

        def _wrapped(*a):
            out = dict(fn(*a))
            b = out["qp_ok"].shape[0]
            n_it = out["qp_ok"].shape[1]
            qp_m = np.zeros((b, n_it), dtype=bool)
            qp_m[:, 0] = True
            out["qp_ok"] = qp_m
            out["step_accepted"] = np.zeros((b, n_it), dtype=bool)
            return out

        return _wrapped, cs

    k_ls.sqp = _mixed_fail_sqp
    try:
        q_rep_mix, st_mix = repair_solved_trajectory(s, q_popped, frames_ls, 30.0, settings=s_ls)
    finally:
        k_ls.sqp = orig_sqp
    assert st_mix["kept"] == 0
    assert st_mix["line_search_failed_windows"] >= 1
    np.testing.assert_array_equal(q_rep_mix, q_popped)

    # --- P2-1a: unselected joint with soft-limit slack stays bit-identical (zero boundary jerk) ---
    s_env = WindowRepairSettings(
        causes="all", joints=4, detect_mps3=500.0, detect_deg_per_s3=50_000.0
    )
    k_env = _get_kernels(s, s_env)
    q_hi = q0.copy()
    q_hi[2] = 1.10
    q_traj = np.tile(q_hi, (60, 1))
    tfs_env = np.stack(
        [np.asarray(s.model.robot.joint_to_world_transforms(jnp.asarray(q_hi))) for _ in range(60)]
    )
    frames_env = {
        "pos": tfs_env[:, tj][..., :3, 3].copy(),
        "rmat": tfs_env[:, rj][..., :3, :3].copy(),
        "w_pos": np.full((60, len(tj)), 10.0),
        "w_rot": np.full((60, len(rj)), 5.0),
        "contact_w": np.zeros((60, 2)),
        "plant_w": np.zeros((60, 2)),
    }
    q_traj[:, k_env.nq_f + 2] = k_env.q_max[2] + 0.015
    q_traj[32, k_env.nq_f + 0] += 0.65
    q_rep_env, st_env = repair_solved_trajectory(s, q_traj, frames_env, 30.0, settings=s_env)
    assert st_env["kept"] >= 1
    np.testing.assert_array_equal(q_rep_env[:, k_env.nq_f + 2], q_traj[:, k_env.nq_f + 2])
    _, jr_after = link_jerks(
        k_env.link_poses(q_rep_env)[..., :3, 3],
        k_env.link_poses(q_rep_env)[..., :3, :3],
        fps=30.0,
    )
    a_kept, b_kept = st_env["kept_windows"][0]
    assert st_env["changed_frames"] <= (b_kept - a_kept - 4)
    np.testing.assert_array_equal(q_rep_env[a_kept : a_kept + 2], q_traj[a_kept : a_kept + 2])
    np.testing.assert_array_equal(q_rep_env[b_kept - 2 : b_kept], q_traj[b_kept - 2 : b_kept])
    # Zero step jump at outer boundary frames a-3..a-1, and link 3 stays strictly rigid with root.
    np.testing.assert_allclose(jr_after[a_kept - 3 : a_kept, 3], 0.0, atol=1e-9)
    np.testing.assert_allclose(jr_after[:, 3], jr_after[:, 0], atol=1e-6)

    # --- P2-1b: _guard with default context=2 catches jerk spike at global index a - 2 ---
    a_g, b_g = 20, 41
    w_g = b_g - a_g
    q_g_base = np.tile(q_hi, (60, 1))
    # Small interior pop so baseline max |d3p| inside [a-2..b] is 3 * 0.005 = 0.015 m.
    q_g_base[a_g + 10, 0] += 0.005
    tf_g_base = k_env.link_poses(q_g_base)
    vals_g_base = k_env.values_np(tf_g_base[a_g:b_g], q=q_g_base[a_g:b_g])

    # Build a smooth interior candidate on [a_g, b_g) that removes the pop at a_g+10 and has
    # |d3p[a_g - 2]| == 0.030 > 0.015 while every |d3p[a_g - 1 .. b_g]| < 0.013 (so a 2-frame
    # guard window [a_g - 2, b_g + 2) would miss a_g - 2 and falsely accept!).
    # Solve min ||D3_rest @ u||_2 subject to u[0] = 0.030 (zero outside [a_g, b_g)).
    n_rows_rest = w_g + 2  # global indices a_g - 1 .. b_g
    d3_mat = np.zeros((n_rows_rest, w_g), dtype=np.float64)
    for row_i, g_idx in enumerate(range(a_g - 1, b_g + 1)):
        for coeff, t_g in ((-1.0, g_idx - 1), (3.0, g_idx), (-3.0, g_idx + 1), (1.0, g_idx + 2)):
            if a_g <= t_g < b_g:
                d3_mat[row_i, t_g - a_g] += coeff
    u_free, *_ = np.linalg.lstsq(d3_mat[:, 1:], -d3_mat[:, 0] * 0.030, rcond=None)
    u_cand = np.concatenate([[0.030], u_free])
    # Sanity-check our test fixture: old [a-1..b-1] slice looks much smoother, while a-2 spikes!
    x_full = np.zeros(60, dtype=np.float64)
    x_full[a_g:b_g] = u_cand
    d3_full = np.abs(x_full[3:] - 3.0 * x_full[2:-1] + 3.0 * x_full[1:-2] - x_full[:-3])
    assert d3_full[a_g - 3] == pytest.approx(0.030, abs=1e-9)  # global index a_g - 2
    assert float(d3_full[a_g - 2 : b_g - 1].max()) < 0.013  # global indices a_g - 1 .. b_g - 1

    q_g_cand = np.tile(q_hi, (60, 1))
    q_g_cand[a_g:b_g, 0] += u_cand
    reason_pad, _ = _guard(
        k_env,
        q_g_cand,
        q_g_base,
        a_g,
        b_g,
        30.0,
        vals_g_base,
        WindowRepairSettings(context=2, detect_mps3=10.0, detect_deg_per_s3=100_000.0),
        tf_g_base,
    )
    assert reason_pad == "not_smoother"


def test_opus_review_regressions(tmp_path: Path, monkeypatch) -> None:
    """Covers Opus P1-1 (too_short), P2-1 (yaml opt-out), P2-2 (null 422), P2-3 (mixed),
    P2-6 (_smooth_start endpoint preservation), and M9/M10 (teleop cold_max_iter budget)."""
    from types import SimpleNamespace

    import elastiqp.jax as eqp
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from hhtools.application.retarget import _retarget_single
    from hhtools.core.hierarchy import Hierarchy
    from hhtools.core.motion import Motion
    from hhtools.io.r2r_export_bundle import write_r2r_export_bundle
    from hhtools.io.r2r_scene import compute_r2r_target_scaled_scene
    from hhtools.retarget.frax_backend.pipeline import FraxPipeline, _solver_for
    from hhtools.retarget.frax_backend.window_repair import (
        _smooth_start,
        repair_solved_trajectory,
    )
    from hhtools.retarget.ik_pipeline import PipelineConfig
    from hhtools.retarget.newton_basic.config import ScalerConfig
    from hhtools.retarget.retarget_result import RetargetedMotion
    from hhtools.retarget.robot_to_robot import retarget_robot_to_robot
    from hhtools.retarget.teleop.locomotion import TeleopLocomotionSolver
    from hhtools.web.server.routes.batch import register_batch_routes
    from hhtools.web.server.routes.h2r import register_h2r_routes
    from hhtools.web.server.routes.r2r import register_r2r_routes
    from tests.retarget.frax_toy_robot import write_toy_robot

    # --- Opus P1-1: short clip (< win_len) sets skipped_reason="too_short" ---
    robot = write_toy_robot(tmp_path)
    p = FraxPipeline(
        robot,
        scaler_config=ScalerConfig(),
        pipeline_config=PipelineConfig(num_initialization_frames=0, num_stabilization_frames=0),
        frax_config=FraxConfig.from_profile("emr").with_overrides(window_repair=True),
    )
    s = _solver_for(p, p.ik_mapping.entries, 30.0)
    q0 = np.asarray(s.model.robot.default_configuration, dtype=np.float64).copy()
    q_short = np.tile(q0, (12, 1))
    q_rep_short, st_short = repair_solved_trajectory(s, q_short, {}, 30.0)
    assert st_short["skipped_reason"] == "too_short"
    assert not bool(st_short["enabled"] and not st_short.get("skipped_reason"))
    assert st_short["changed_frames"] == 0
    np.testing.assert_array_equal(q_rep_short, q_short)

    # --- Opus P2-6: _smooth_start leaves outer clamped non-unit quaternions bit-identical ---
    q_unnorm = np.tile(q0, (25, 1))
    q_unnorm[:, 3:7] = np.array([1.0 + 1e-7, 0.0, 0.0, 0.0], dtype=np.float64)
    q_unnorm[12, 7] += 0.5
    sm_out = _smooth_start(q_unnorm, WindowRepairSettings(), 7)
    # Outer context (2) + outer free edge (2) = first 4 and last 4 frames are strictly untouched.
    np.testing.assert_array_equal(sm_out[:4, 3:7], q_unnorm[:4, 3:7])
    np.testing.assert_array_equal(sm_out[-4:, 3:7], q_unnorm[-4:, 3:7])

    # --- Opus P2-1: explicit window_repair=False opts out of robot.yaml window_repair: true ---
    captured_h2r: list[FraxConfig | None] = []

    class _FakeH2RPipe:
        def __init__(self, *args, frax_config=None, **kwargs):
            captured_h2r.append(frax_config)

        def run(self, motion, progress_callback=None):
            return RetargetedMotion(
                name="demo",
                dof_names=("j0",),
                joint_q=np.zeros((4, 8), dtype=np.float32),
                sample_rate=30.0,
            )

    yaml_preset = SimpleNamespace(
        name="yaml_wr_on",
        meta={"retarget": {"frax": {"profile": "emr", "window_repair": True}}},
    )
    dummy_motion = Motion(
        name="demo",
        hierarchy=Hierarchy(
            bone_names=["pelvis"],
            parent_indices=np.array([-1], dtype=np.int32),
            parent_names=[None],
        ),
        positions=np.zeros((4, 1, 3), dtype=np.float32),
        quaternions=np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (4, 1, 1)),
        framerate=30.0,
    )
    with monkeypatch.context() as mp:
        mp.setattr("hhtools.retarget.frax_backend.FraxPipeline", _FakeH2RPipe)
        mp.setattr(
            "hhtools.retarget.calibration.resolve_preset_calibration_file",
            lambda *a, **k: tmp_path / "cal.yaml",
        )
        mp.setattr("hhtools.retarget.calibration.load_calibration", lambda *a, **k: None)
        mp.setattr(
            "hhtools.robot.retarget_profile.resolve_retarget_scaler_config",
            lambda *a, **k: ScalerConfig(),
        )
        mp.setattr(
            "hhtools.robot.retarget_profile.build_feet_stabilizer_config",
            lambda *a, **k: None,
        )
        mp.setattr(
            "hhtools.robot.retarget_profile.build_pipeline_config_for_preset",
            lambda *a, **k: PipelineConfig(),
        )
        _retarget_single(
            SimpleNamespace(preset=yaml_preset),
            "yaml_wr_on",
            dummy_motion,
            "smpl",
            "frax",
            10,
            1.7,
            None,
            None,
            preset=yaml_preset,
            window_repair=False,
        )
        _retarget_single(
            SimpleNamespace(preset=yaml_preset),
            "yaml_wr_on",
            dummy_motion,
            "smpl",
            "frax",
            10,
            1.7,
            None,
            None,
            preset=yaml_preset,
            window_repair=None,
        )
    assert captured_h2r[0] is not None and captured_h2r[0].window_repair is False
    assert captured_h2r[1] is None  # defers to preset YAML inside FraxPipeline

    captured_r2r: list[FraxConfig | None] = []

    class _FakeR2RPipe:
        def __init__(self, *args, frax_config=None, **kwargs):
            captured_r2r.append(frax_config)

        def run(self, motion, progress_callback=None):
            return RetargetedMotion(
                name="demo",
                dof_names=("j0",),
                joint_q=np.zeros((4, 8), dtype=np.float32),
                sample_rate=30.0,
            )

    with monkeypatch.context() as mp:
        mp.setattr("hhtools.retarget.frax_backend.FraxPipeline", _FakeR2RPipe)
        mp.setattr(
            "hhtools.retarget.robot_to_robot._ensure_r2r_source_geometry_meta",
            lambda _s, m: m,
        )
        mp.setattr(
            "hhtools.retarget.robot_to_robot._build_scaler_config",
            lambda *a, **k: (ScalerConfig(), SimpleNamespace(joint_names=("Hips",), height_m=1.0)),
        )
        mp.setattr(
            "hhtools.retarget.robot_to_robot._adjust_scaler_config_for_declared_sole_floor",
            lambda c, *a, **k: c,
        )
        mp.setattr(
            "hhtools.robot.retarget_profile.build_feet_stabilizer_config",
            lambda *a, **k: None,
        )
        mp.setattr(
            "hhtools.robot.retarget_profile.build_pipeline_config_for_preset",
            lambda *a, **k: PipelineConfig(),
        )
        retarget_robot_to_robot(
            SimpleNamespace(preset=SimpleNamespace(name="src")),
            SimpleNamespace(preset=yaml_preset),
            calibrated_joint_q={"j0": 0.0},
            source_motion=dummy_motion,
            backend="frax",
            window_repair=False,
        )
    assert captured_r2r[0] is not None and captured_r2r[0].window_repair is False

    # --- Opus P2-2: all 4 HTTP routes uniformly reject {"window_repair": None} with 422 ---
    class _Jobs:
        def schedule(self, kind, request, fn, *, args=(), **kw):
            return SimpleNamespace(id="j1")

        def reserve_slot(self):
            return SimpleNamespace(cancel=lambda: None)

    target_stub = SimpleNamespace(
        preset=SimpleNamespace(name="target", urdf_path=tmp_path / "target" / "robot.urdf")
    )
    state = SimpleNamespace(
        motions={"loaded": {"motion": SimpleNamespace(terrain=None, objects=[])}},
        r2r_sources={"loaded": {"source_robot": "source", "has_scene": False}},
        robots={
            "robot": SimpleNamespace(preset=SimpleNamespace()),
            "source": SimpleNamespace(),
            "target": target_stub,
        },
    )
    app = FastAPI()
    register_h2r_routes(app, state=state, jobs=_Jobs())
    register_r2r_routes(app, state=state, jobs=_Jobs(), uploads=SimpleNamespace(store=None))
    register_batch_routes(app, state=state, jobs=_Jobs())
    with monkeypatch.context() as mp:
        mp.setattr(
            "hhtools.retarget.calibration.resolve_preset_calibration_file",
            lambda *a: tmp_path / "cal.yaml",
        )
        mp.setattr(
            "hhtools.retarget.robot_to_robot.load_r2r_calibration",
            lambda *a, **k: {"j0": 0.0},
        )
        with TestClient(app) as client:
            for url, payload in (
                (
                    "/api/retarget",
                    {
                        "robot": "robot",
                        "motion_token": "loaded",
                        "backend": "frax",
                        "window_repair": None,
                    },
                ),
                (
                    "/api/r2r/retarget",
                    {
                        "source": "source",
                        "target": "target",
                        "source_token": "loaded",
                        "backend": "frax",
                        "window_repair": None,
                    },
                ),
                (
                    "/api/batch/retarget",
                    {"robot": "robot", "backend": "frax", "window_repair": None},
                ),
                (
                    "/api/r2r/batch/retarget",
                    {
                        "source": "source",
                        "target": "target",
                        "backend": "frax",
                        "window_repair": None,
                    },
                ),
            ):
                resp = client.post(url, json=payload)
                assert resp.status_code == 422, f"{url} should reject window_repair=null with 422"

    # --- Opus P2-3: partial refined objects label as "mixed" in preview & export ---
    src_dir = tmp_path / "r2r_mixed_clip"
    src_dir.mkdir()
    robot_csv = src_dir / "demo.csv"
    robot_csv.write_text(
        "# sample_rate: 30.0\ntime,root_x,root_y,root_z,root_qx,root_qy,root_qz,root_qw,j0\n"
        + "\n".join(f"{i / 30.0},0,0,0.8,0,0,0,1,0" for i in range(4))
        + "\n",
        encoding="utf-8",
    )
    for oid, oname, x0 in ((0, "box_a", 1.0), (1, "box_b", 2.0)):
        (src_dir / f"object_{oid}_{oname}.csv").write_text(
            f"# name: {oname}\n# scale: 1.0\n# framerate: 30.0\n"
            "time,pos_x,pos_y,pos_z,quat_w,quat_x,quat_y,quat_z\n"
            + "\n".join(f"{i / 30.0:.6f},{x0},0.0,0.5,1,0,0,0" for i in range(4))
            + "\n",
            encoding="utf-8",
        )
    # Only object 0 has refined poses (shape (4, 1, 3)); object 1 falls back to raw!
    mixed_meta = {
        "objects_grounded": True,
        "object_feedback": {
            "refined_object_poses": {
                "positions": np.tile(np.array([1.25, 0.0, 0.55], dtype=np.float32), (4, 1, 1)),
                "quaternions_xyzw": np.tile(
                    np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (4, 1, 1)
                ),
            }
        },
    }
    mixed_scene = compute_r2r_target_scaled_scene(
        dummy_motion,
        scale_ratio=1.0,
        terrain_loader=lambda _p: None,
        clip_dir=src_dir,
        profile="intermimic",
        robot_path=robot_csv,
        num_frames=4,
        framerate=30.0,
        retargeted_meta=mixed_meta,
        use_refined_object_poses=True,
    )
    assert mixed_scene is not None
    assert mixed_scene["object_poses_source"] == "mixed"

    ret_mixed = RetargetedMotion(
        name="demo",
        dof_names=("j0",),
        joint_q=np.tile(np.array([0, 0, 0.8, 0, 0, 0, 1, 0], dtype=np.float32), (4, 1)),
        sample_rate=30.0,
        meta=mixed_meta,
    )
    out_mixed = tmp_path / "mixed_export"
    folder_mixed = write_r2r_export_bundle(
        ret_mixed,
        SimpleNamespace(preset=SimpleNamespace(name="h2"), dof_names=lambda: ("j0",)),
        dummy_motion,
        scene_scale_ratio=1.0,
        entry={
            "source_path": str(robot_csv),
            "clip_dir": str(src_dir),
            "stem": "demo",
            "has_scene": True,
            "upload_profile": "intermimic",
        },
        out_root=out_mixed,
        stem="demo",
        fps=None,
        fmt="csv",
        resample_fn=lambda r, f: (r.joint_q, r.sample_rate),
        pack_scene=False,
        use_refined_object_poses=True,
    )
    primary_csv = (folder_mixed / "demo.csv").read_text(encoding="utf-8")
    assert "# object_poses_source: mixed" in primary_csv

    # --- Opus M9/M10: teleop cold-start budget is 2x for qp_max_iter>=8 and exact for <8 ---
    seen_budgets: list[int | None] = []
    orig_eqp_solve = eqp.solve

    def _spy_eqp_solve(*args, **kwargs):
        seen_budgets.append(kwargs.get("max_iter"))
        return orig_eqp_solve(*args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(eqp, "solve", _spy_eqp_solve)
        seen_budgets.clear()
        s_60 = TeleopLocomotionSolver(
            robot, TeleopLocomotionConfig(mode="full", qp_max_iter=60, enable_floor=False)
        )
        s_60.warmup()
        assert 60 in seen_budgets and 120 in seen_budgets

        seen_budgets.clear()
        s_4 = TeleopLocomotionSolver(
            robot, TeleopLocomotionConfig(mode="full", qp_max_iter=4, enable_floor=False)
        )
        s_4.warmup()
        assert 4 in seen_budgets and 8 not in seen_budgets
