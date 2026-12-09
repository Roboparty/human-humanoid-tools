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

    # Edge lengths 0 and 1.
    empty = np.zeros((0, 3, 4), dtype=np.float64)
    assert Q.ensure_continuous(empty).shape == (0, 3, 4)
    one = np.array([[[0.0, 0.0, 0.0, 1.0]]], dtype=np.float64)
    np.testing.assert_array_equal(Q.ensure_continuous(one), one)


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


def test_load_calibration_cache_content_invalidation_and_isolation(tmp_path: Path) -> None:
    """load_calibration caches by content bytes, isolates dicts, and catches same-mtime edits."""
    from hhtools.retarget.calibration.calibration import load_calibration

    cal_file = tmp_path / "retarget_calibration_smpl.yaml"
    content_a = "robot: rp1\nreference: smpl\ncalibrated_joint_q:\n  j1: 0.1000\n"
    content_b = "robot: rp1\nreference: smpl\ncalibrated_joint_q:\n  j1: 0.2500\n"
    assert len(content_a) == len(content_b)

    cal_file.write_text(content_a, encoding="utf-8")
    st_a = cal_file.stat()

    c1 = load_calibration(cal_file)
    assert c1.calibrated_joint_q["j1"] == pytest.approx(0.1)
    # Mutating returned dict must not corrupt cache.
    c1.calibrated_joint_q["j1"] = 999.0
    c2 = load_calibration(cal_file)
    assert c2.calibrated_joint_q["j1"] == pytest.approx(0.1)

    # Rewrite with different content, identical byte size, and identical mtime!
    cal_file.write_text(content_b, encoding="utf-8")
    os.utime(cal_file, ns=(st_a.st_atime_ns, st_a.st_mtime_ns))
    c3 = load_calibration(cal_file)
    assert c3.calibrated_joint_q["j1"] == pytest.approx(0.25)


def test_window_repair_bspline_and_fps_normalized_physical_jerk() -> None:
    """B-spline vanishes at boundaries and physical link_jerks are invariant across 30/60/120 Hz."""
    basis = bspline_basis(21, 2)
    assert basis.shape[0] == 21 and basis.shape[1] >= 1
    # Check smooth ramp-in/out near endpoints (small compared to interior peak).
    assert np.max(basis[0]) < 0.2
    assert np.max(basis[-1]) < 0.2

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

    # Peak link jerk strictly dropped, and frames outside kept windows remain bit-identical.
    tf_before = k.link_poses(q_popped)
    tf_after = k.link_poses(q_rep)
    jp_b, jr_b = link_jerks(tf_before[..., :3, 3], tf_before[..., :3, :3], fps=fps)
    jp_a, jr_a = link_jerks(tf_after[..., :3, 3], tf_after[..., :3, :3], fps=fps)
    assert max(float(jp_a.max()), float(jr_a.max())) < max(float(jp_b.max()), float(jr_b.max()))
    kept_mask = np.zeros(n_frames, dtype=bool)
    for a, b in wr_stats["kept_windows"]:
        kept_mask[a:b] = True
    np.testing.assert_array_equal(q_rep[~kept_mask], q_popped[~kept_mask])

    # 3. Guard explicitly rejects a candidate that degrades smoothness or goes non-finite.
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
    )
    assert reason_nan == "nonfinite"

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
    )
    assert reason_worse == "not_smoother"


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
