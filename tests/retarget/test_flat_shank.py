"""Focused tests for flat EMR knee shank-axis preprocessing."""

from __future__ import annotations

import logging
import math
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

from hhtools.retarget.frax_backend import FraxConfig, frax_config_for_preset
from hhtools.robot.base import RobotPreset


def _preset(tmp_path: Path, frax_block: dict) -> RobotPreset:
    yaml_path = tmp_path / "robot.yaml"
    yaml_path.write_text(yaml.safe_dump({"retarget": {"frax": frax_block}}), encoding="utf-8")
    return RobotPreset(
        name="bot",
        display_name="Bot",
        root_dir=tmp_path,
        urdf_path=None,
        meta={"yaml_path": str(yaml_path)},
    )


def _rot_axis(axis: tuple[float, float, float] | np.ndarray, angle_rad: float) -> np.ndarray:
    a = np.asarray(axis, dtype=np.float64)
    a = a / np.linalg.norm(a)
    return Rotation.from_rotvec(a * float(angle_rad)).as_matrix()


def _geodesic_deg(r1: np.ndarray, r2: np.ndarray) -> float:
    rel = r1.T @ r2
    cos_t = float(np.clip(0.5 * (np.trace(rel) - 1.0), -1.0, 1.0))
    return math.degrees(math.acos(cos_t))


def _import_toy_robot_helpers():
    try:
        from tests.retarget.frax_toy_robot import (
            DOF_ORDER,
            toy_humanoid_urdf,
            write_toy_robot,
        )
    except ImportError:  # pragma: no cover
        from frax_toy_robot import DOF_ORDER, toy_humanoid_urdf, write_toy_robot

    return DOF_ORDER, toy_humanoid_urdf, write_toy_robot


# ---------------------------------------------------------------------------
# Config & YAML validation (pure Python, no frax / JAX required)
# ---------------------------------------------------------------------------


def test_flat_shank_axis_blend_defaults_overrides_and_yaml_parse(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    assert FraxConfig().flat_shank_axis_blend == 0.0
    assert FraxConfig.from_profile("legacy").flat_shank_axis_blend == 0.0
    assert FraxConfig.from_profile("emr").flat_shank_axis_blend == 0.5
    assert frax_config_for_preset(None).flat_shank_axis_blend == 0.5

    for raw in (0, 0.0, 0.35, 1, 1.0):
        cfg = FraxConfig.from_profile("emr", flat_shank_axis_blend=raw)
        assert isinstance(cfg.flat_shank_axis_blend, float)
        assert cfg.flat_shank_axis_blend == float(raw)
        hash(cfg)

    with caplog.at_level(logging.WARNING):
        from_yaml = frax_config_for_preset(_preset(tmp_path, {"flat_shank_axis_blend": 0.4}))
    assert from_yaml.flat_shank_axis_blend == pytest.approx(0.4)
    assert "flat_shank_axis_blend" not in caplog.text

    overridden = frax_config_for_preset(
        _preset(tmp_path, {"flat_shank_axis_blend": 0.4}),
        flat_shank_axis_blend=0.75,
    )
    assert overridden.flat_shank_axis_blend == pytest.approx(0.75)
    assert from_yaml.with_overrides(flat_shank_axis_blend=0.0).flat_shank_axis_blend == 0.0


@pytest.mark.parametrize(
    "bad",
    [-0.01, 1.01, float("nan"), float("inf"), float("-inf"), True, False, "0.5", None],
)
def test_flat_shank_axis_blend_rejects_invalid_values(tmp_path: Path, bad) -> None:
    with pytest.raises(ValueError, match="flat_shank_axis_blend"):
        FraxConfig(flat_shank_axis_blend=bad)
    with pytest.raises(ValueError, match="flat_shank_axis_blend"):
        frax_config_for_preset(_preset(tmp_path, {"flat_shank_axis_blend": bad}))


# ---------------------------------------------------------------------------
# Pipeline preprocessing & URDF shank axis tests (requires frax)
# ---------------------------------------------------------------------------


def _two_dof_ankle_urdf(
    toy_urdf: str,
    *,
    left_knee_rpy: str = "0 0.2 0",
    left_pitch_xyz: str = "0.03 -0.02 -0.35",
    left_roll_xyz: str = "0.20 0.05 -0.05",
    left_pitch_type: str = "revolute",
) -> str:
    root = ET.fromstring(toy_urdf)
    for joint in root.findall("joint"):
        name = joint.get("name")
        if name == "left_knee_joint":
            origin = joint.find("origin")
            assert origin is not None
            origin.set("rpy", left_knee_rpy)
        elif name == "left_ankle_joint":
            joint.set("name", "left_ankle_pitch_joint")
            joint.set("type", left_pitch_type)
            child = joint.find("child")
            origin = joint.find("origin")
            assert child is not None and origin is not None
            child.set("link", "left_ankle_pitch_link")
            origin.set("xyz", left_pitch_xyz)

    pitch_link = ET.fromstring(
        '<link name="left_ankle_pitch_link">'
        '<inertial><origin xyz="0 0 0"/><mass value="0.2"/>'
        '<inertia ixx="0.001" ixy="0" ixz="0" iyy="0.001" iyz="0" izz="0.001"/></inertial>'
        '<collision><origin xyz="0 0 0"/><geometry><sphere radius="0.02"/></geometry></collision>'
        "</link>"
    )
    roll_joint = ET.fromstring(
        '<joint name="left_ankle_roll_joint" type="revolute">'
        '<parent link="left_ankle_pitch_link"/><child link="left_foot_link"/>'
        f'<origin xyz="{left_roll_xyz}" rpy="0 0 0"/>'
        '<axis xyz="1 0 0"/>'
        '<limit lower="-0.8" upper="0.8" effort="50" velocity="20"/>'
        "</joint>"
    )
    root.append(pitch_link)
    root.append(roll_joint)
    return ET.tostring(root, encoding="unicode")


def _build_bvh_clip(
    pipeline,
    *,
    n_real: int = 12,
    n_init: int = 2,
    n_stab: int = 2,
    source_body_quat: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
    left_err_deg: float = 22.0,
    right_err_deg: float = 14.0,
    step_bend: bool = False,
    left_outlier_frame: int | None = None,
    position_only: bool = False,
    terrain=None,
    objects=(),
    bone_names: tuple[str, ...] | None = None,
):
    from hhtools.retarget.ik_pipeline import PreparedIKTargets

    entries = pipeline.ik_mapping.entries
    names = [e.canonical_name for e in entries]
    lk_col = names.index("left_knee")
    rk_col = names.index("right_knee")
    r_sbq = Rotation.from_quat(np.asarray(source_body_quat, dtype=np.float64)).as_matrix()

    bones = bone_names or (
        "Hips",
        "LeftUpLeg",
        "LeftLeg",
        "LeftFoot",
        "RightUpLeg",
        "RightLeg",
        "RightFoot",
    )
    parents = (-1, 0, 1, 2, 0, 4, 5)
    pos_src = np.zeros((n_real, len(bones), 3), dtype=np.float64)
    quats_src = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (n_real, len(bones), 1))

    a_robot = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    r_err_l = _rot_axis((0.6, 0.8, 0.0), math.radians(left_err_deg))
    r_err_r = _rot_axis((-0.3, 0.95, 0.0), math.radians(right_err_deg))

    n_total = n_init + n_real + n_stab
    targets = np.zeros((n_total, len(entries), 7), dtype=np.float32)
    targets[:, :, 6] = 1.0
    # Seed non-knee target positions from zero-pose robot FK so any solve converges quickly.
    model = pipeline.frax_model
    q0 = np.zeros(7 + len(pipeline.robot.dof_names()), dtype=np.float64)
    q0[2], q0[6] = 0.92, 1.0
    tfs0 = np.asarray(model.robot.joint_to_world_transforms(model.frax_q_from_joint_q(q0)[0]))
    for col, entry in enumerate(entries):
        jt, ot = model.link_frame(entry.t_body_link)
        pt = tfs0[jt] @ ot @ np.r_[np.asarray(entry.t_offset, dtype=np.float64), 1.0]
        targets[:, col, :3] = pt[:3].astype(np.float32)

    u_solver_l = np.zeros((n_real, 3), dtype=np.float64)
    u_solver_r = np.zeros((n_real, 3), dtype=np.float64)
    r_true_l = np.zeros((n_real, 3, 3), dtype=np.float64)
    r_true_r = np.zeros((n_real, 3, 3), dtype=np.float64)

    for t in range(n_real):
        frac = t / max(1, n_real - 1)
        flex_l = math.radians(70.0 if (step_bend and t >= n_real // 2) else 60.0 * frac)
        flex_r = math.radians(50.0 * (1.0 - frac))
        twist_l = math.radians(-15.0 + 35.0 * frac)
        twist_r = math.radians(20.0 - 30.0 * frac)

        rl = _rot_axis((0.0, 1.0, 0.0), flex_l) @ _rot_axis((0.0, 0.0, -1.0), twist_l)
        rr = _rot_axis((0.0, 1.0, 0.0), flex_r) @ _rot_axis((0.0, 0.0, -1.0), twist_r)
        r_true_l[t] = rl
        r_true_r[t] = rr
        u_l = rl @ a_robot
        u_r = rr @ a_robot
        u_solver_l[t] = u_l
        u_solver_r[t] = u_r

        p_lk_sol = np.array([0.0, 0.10, 0.45], dtype=np.float64)
        p_rk_sol = np.array([0.0, -0.10, 0.45], dtype=np.float64)
        p_la_sol = p_lk_sol + 0.40 * u_l
        p_ra_sol = p_rk_sol + 0.40 * u_r

        if left_outlier_frame is not None and t == left_outlier_frame:
            u_out = _rot_axis((1.0, 0.0, 0.0), math.radians(45.0)) @ u_l
            p_la_sol = p_lk_sol + 0.40 * u_out

        pos_src[t, 0] = r_sbq.T @ np.array([0.0, 0.0, 0.90])
        pos_src[t, 1] = r_sbq.T @ np.array([0.0, 0.10, 0.80])
        pos_src[t, 2] = r_sbq.T @ p_lk_sol
        pos_src[t, 3] = r_sbq.T @ p_la_sol
        pos_src[t, 4] = r_sbq.T @ np.array([0.0, -0.10, 0.80])
        pos_src[t, 5] = r_sbq.T @ p_rk_sol
        pos_src[t, 6] = r_sbq.T @ p_ra_sol

        r_tgt_l = rl @ r_err_l.T
        r_tgt_r = rr @ r_err_r.T
        targets[n_init + t, lk_col, 3:7] = (
            Rotation.from_matrix(r_tgt_l).as_quat().astype(np.float32)
        )
        targets[n_init + t, rk_col, 3:7] = (
            Rotation.from_matrix(r_tgt_r).as_quat().astype(np.float32)
        )

    if n_init > 0:
        targets[:n_init] = targets[n_init : n_init + 1]
    if n_stab > 0:
        targets[n_init + n_real :] = targets[n_init + n_real - 1 : n_init + n_real]

    motion = SimpleNamespace(
        name="bvh_clip",
        framerate=30.0,
        num_frames=n_real,
        hierarchy=SimpleNamespace(bone_names=bones, parent_indices=parents),
        positions=pos_src.astype(np.float32),
        quaternions=quats_src,
        meta={},
        terrain=terrain,
        objects=objects,
        source_format="bvh",
    )
    prepared = PreparedIKTargets(
        ik_targets=targets,
        solved_target_positions=targets[n_init : n_init + n_real, :, :3].copy(),
        source_root_quat=None,
        hand_ground_drop=None,
        n_init=n_init,
        n_stab=n_stab,
        position_only=position_only,
        scaler=None,
    )
    return (
        motion,
        prepared,
        {
            "lk_col": lk_col,
            "rk_col": rk_col,
            "u_l": u_solver_l,
            "u_r": u_solver_r,
            "r_true_l": r_true_l,
            "r_true_r": r_true_r,
            "r_err_l": r_err_l,
            "r_err_r": r_err_r,
        },
    )


@pytest.fixture(scope="module")
def toy_robot(tmp_path_factory):
    pytest.importorskip("frax")
    pytest.importorskip("elastiqp")
    _, _, write_toy_robot = _import_toy_robot_helpers()
    return write_toy_robot(tmp_path_factory.mktemp("shank_toy") / "toy", name="shank_toy")


def test_discover_robot_shank_axis_uses_first_downstream_ankle_joint(tmp_path: Path) -> None:
    pytest.importorskip("frax")
    pytest.importorskip("elastiqp")
    from hhtools.retarget.frax_backend.pipeline import _discover_robot_shank_axes
    from hhtools.retarget.ik_mapping import resolve_ik_map

    dof_order, toy_urdf, write_toy_robot = _import_toy_robot_helpers()
    new_dof = tuple(
        item
        for name in dof_order
        for item in (
            ("left_ankle_pitch_joint", "left_ankle_roll_joint")
            if name == "left_ankle_joint"
            else (name,)
        )
    )
    robot = write_toy_robot(
        tmp_path / "two_dof_ankle",
        dof_order=new_dof,
        urdf=_two_dof_ankle_urdf(toy_urdf()),
        name="two_dof_ankle",
    )
    entries = resolve_ik_map(robot.preset, [lk.name for lk in robot.links]).entries
    axes = _discover_robot_shank_axes(robot, entries)

    expected_left = np.array([0.03, -0.02, -0.35], dtype=np.float64)
    expected_left /= np.linalg.norm(expected_left)
    np.testing.assert_allclose(axes["left"], expected_left, atol=1e-12)
    np.testing.assert_allclose(axes["right"], np.array([0.0, 0.0, -1.0]), atol=1e-12)

    # Degenerate zero-length first ankle joint -> left skipped, right still valid.
    degen_robot = write_toy_robot(
        tmp_path / "degen_ankle",
        dof_order=new_dof,
        urdf=_two_dof_ankle_urdf(toy_urdf(), left_pitch_xyz="0 0 0"),
        name="degen_ankle",
    )
    degen_entries = resolve_ik_map(
        degen_robot.preset, [lk.name for lk in degen_robot.links]
    ).entries
    degen_axes = _discover_robot_shank_axes(degen_robot, degen_entries)
    assert "left" not in degen_axes and "right" in degen_axes

    # Prismatic ankle joint -> left skipped.
    prism_robot = write_toy_robot(
        tmp_path / "prism_ankle",
        dof_order=new_dof,
        urdf=_two_dof_ankle_urdf(toy_urdf(), left_pitch_type="prismatic"),
        name="prism_ankle",
    )
    prism_entries = resolve_ik_map(
        prism_robot.preset, [lk.name for lk in prism_robot.links]
    ).entries
    prism_axes = _discover_robot_shank_axes(prism_robot, prism_entries)
    assert "left" not in prism_axes and "right" in prism_axes

    # Duplicate knee entry -> ambiguous left side skipped.
    lk_entry = next(e for e in entries if e.canonical_name == "left_knee")
    dup_axes = _discover_robot_shank_axes(robot, (*entries, lk_entry))
    assert "left" not in dup_axes and "right" in dup_axes


def test_clip_job_flat_shank_alignment_heading_blend_padding_twist_smoothing_and_cache(
    toy_robot,
) -> None:
    pytest.importorskip("frax")
    pytest.importorskip("elastiqp")
    from hhtools.retarget.frax_backend import FraxPipeline
    from hhtools.retarget.frax_backend.pipeline import _smooth_target_rotations_so3, _solver_for
    from hhtools.retarget.ik_pipeline import PipelineConfig

    sbq = (0.0, 0.0, math.sin(math.pi / 4.0), math.cos(math.pi / 4.0))  # +90 deg Z heading

    def make_pipe(**frax_overrides) -> FraxPipeline:
        return FraxPipeline(
            toy_robot,
            scaler_config=SimpleNamespace(source_body_quat=sbq),
            pipeline_config=PipelineConfig(apply_feet_stabilizer=False),
            frax_config=FraxConfig.from_profile("emr", frame_bucket=64, **frax_overrides),
        )

    pipe_off = make_pipe(flat_shank_axis_blend=0.0, input_rot_smooth_sigma_s=0.0)
    pipe_half = make_pipe(flat_shank_axis_blend=0.5, input_rot_smooth_sigma_s=0.0)
    pipe_full = make_pipe(flat_shank_axis_blend=1.0, input_rot_smooth_sigma_s=0.0)

    motion, prepared, info = _build_bvh_clip(
        pipe_off,
        n_real=12,
        n_init=2,
        n_stab=2,
        source_body_quat=sbq,
        left_err_deg=22.0,
        right_err_deg=14.0,
        left_outlier_frame=5,  # 1/12 outlier frame tests robust median+inlier estimation
    )
    lk_col, rk_col = info["lk_col"], info["rk_col"]
    sbq_before = pipe_full.scaler_config.source_body_quat

    job_off = pipe_off._clip_job(motion, prepared, "bvh")
    job_half = pipe_half._clip_job(motion, prepared, "bvh")
    job_full = pipe_full._clip_job(motion, prepared, "bvh")

    assert job_off.flat_shank_axis_deg == {}
    assert pipe_off.frax_summary()["flat_shank_axis_blend"] == 0.0
    assert pipe_full.scaler_config.source_body_quat == sbq_before  # no calibration mutation

    # Positions, weights, and all non-knee rotations stay identical.
    np.testing.assert_array_equal(job_full.frames["pos"], job_off.frames["pos"])
    np.testing.assert_array_equal(job_full.frames["w_pos"], job_off.frames["w_pos"])
    np.testing.assert_array_equal(job_full.frames["w_rot"], job_off.frames["w_rot"])
    other_cols = [c for c in range(job_off.frames["rmat"].shape[1]) if c not in (lk_col, rk_col)]
    np.testing.assert_array_equal(
        job_full.frames["rmat"][:, other_cols],
        job_off.frames["rmat"][:, other_cols],
    )

    # Full blend aligns robot shank axis [0, 0, -1] to source shank in solver heading,
    # recovers exact twist, and applies the same constant right-multiplied rotation to padding.
    a_robot = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    r_off_l = job_off.frames["rmat"][:, lk_col]
    r_full_l = job_full.frames["rmat"][:, lk_col]
    r_half_l = job_half.frames["rmat"][:, lk_col]
    r_off_r = job_off.frames["rmat"][:, rk_col]
    r_full_r = job_full.frames["rmat"][:, rk_col]

    # Constant right-multiplied delta across ALL frames including init + stab padding.
    delta_l0 = r_off_l[0].T @ r_full_l[0]
    delta_r0 = r_off_r[0].T @ r_full_r[0]
    for f in range(r_full_l.shape[0]):
        np.testing.assert_allclose(r_off_l[f].T @ r_full_l[f], delta_l0, atol=1e-12)
        np.testing.assert_allclose(r_off_r[f].T @ r_full_r[f], delta_r0, atol=1e-12)

    # Recovered knee rotations match true flexed+twisted orientation (ignoring outlier frame).
    for t in range(12):
        np.testing.assert_allclose(r_full_l[2 + t] @ a_robot, info["u_l"][t], atol=1e-5)
        np.testing.assert_allclose(r_full_r[2 + t] @ a_robot, info["u_r"][t], atol=1e-5)
        assert _geodesic_deg(r_full_l[2 + t], info["r_true_l"][t]) < 1e-3
        assert _geodesic_deg(r_full_r[2 + t], info["r_true_r"][t]) < 1e-3

    # World-space frame-to-frame relative rotations (including axial twist) are preserved.
    for t in range(11):
        np.testing.assert_allclose(
            r_full_l[2 + t + 1] @ r_full_l[2 + t].T,
            r_off_l[2 + t + 1] @ r_off_l[2 + t].T,
            atol=1e-12,
        )

    # Blend scaling: 0.5 applies half the geodesic angle of 1.0.
    assert job_full.flat_shank_axis_deg["left"] == pytest.approx(22.0, abs=1e-2)
    assert job_full.flat_shank_axis_deg["right"] == pytest.approx(14.0, abs=1e-2)
    assert job_half.flat_shank_axis_deg["left"] == pytest.approx(11.0, abs=1e-2)
    assert job_half.flat_shank_axis_deg["right"] == pytest.approx(7.0, abs=1e-2)
    assert _geodesic_deg(r_off_l[0], r_half_l[0]) == pytest.approx(11.0, abs=1e-2)

    # Runs BEFORE _smooth_target_rotations_so3 using un-smoothed target frames.
    pipe_smooth = make_pipe(flat_shank_axis_blend=1.0, input_rot_smooth_sigma_s=0.03)
    pipe_unsmooth = make_pipe(flat_shank_axis_blend=1.0, input_rot_smooth_sigma_s=0.0)
    m_step, p_step, _ = _build_bvh_clip(
        pipe_smooth, n_real=12, n_init=2, n_stab=2, source_body_quat=sbq, step_bend=True
    )
    job_smooth = pipe_smooth._clip_job(m_step, p_step, "bvh")
    job_unsmooth = pipe_unsmooth._clip_job(m_step, p_step, "bvh")
    assert job_smooth.flat_shank_axis_deg["left"] == pytest.approx(22.0, abs=1e-2)
    pelvis_col = next(
        i for i, e in enumerate(pipe_smooth.ik_mapping.entries) if e.canonical_name == "hips"
    )
    expected_smoothed = _smooth_target_rotations_so3(
        job_unsmooth.frames["rmat"],
        fps=30.0,
        sigma_s=0.03,
        n_init=2,
        n_real=12,
        pelvis_col=pelvis_col,
    )
    np.testing.assert_allclose(job_smooth.frames["rmat"], expected_smoothed, atol=1e-12)

    # Excluded from solver_cfg_key: changing blend reuses the exact same compiled solver.
    entries = pipe_off.ik_mapping.entries
    solver_off = _solver_for(pipe_off, entries, 30.0)
    assert _solver_for(pipe_half, entries, 30.0) is solver_off
    assert _solver_for(pipe_full, entries, 30.0) is solver_off

    # Metadata exposed through frax_summary() after solve.
    pipe_half._solve_clip(job_half)
    summary = pipe_half.frax_summary()
    assert summary["flat_shank_axis_blend"] == pytest.approx(0.5)
    assert summary["flat_shank_axis_deg"]["left"] == pytest.approx(11.0, abs=1e-2)
    assert summary["flat_shank_axis_deg"]["right"] == pytest.approx(7.0, abs=1e-2)


def test_clip_job_flat_shank_noops_on_excluded_modes_and_edge_cases(toy_robot) -> None:
    pytest.importorskip("frax")
    pytest.importorskip("elastiqp")
    from hhtools.retarget.frax_backend import FraxPipeline
    from hhtools.retarget.ik_mapping import IKMapping
    from hhtools.retarget.ik_pipeline import PipelineConfig

    def make_pipe(
        *,
        frax_cfg: FraxConfig | None = None,
        is_r2r: bool = False,
        disable_rot: bool = False,
        source_body_quat=(0.0, 0.0, 0.0, 1.0),
    ) -> FraxPipeline:
        cfg = (
            frax_cfg
            if frax_cfg is not None
            else FraxConfig.from_profile(
                "emr", frame_bucket=64, input_rot_smooth_sigma_s=0.0, flat_shank_axis_blend=1.0
            )
        )
        return FraxPipeline(
            toy_robot,
            scaler_config=SimpleNamespace(source_body_quat=source_body_quat),
            pipeline_config=PipelineConfig(
                apply_feet_stabilizer=False, disable_rotation_objectives=disable_rot
            ),
            frax_config=cfg,
            is_r2r=is_r2r,
        )

    pipe_on = make_pipe()
    pipe_off = make_pipe(
        frax_cfg=FraxConfig.from_profile(
            "emr", frame_bucket=64, input_rot_smooth_sigma_s=0.0, flat_shank_axis_blend=0.0
        )
    )
    motion, prepared, info = _build_bvh_clip(pipe_on, n_real=10, n_init=1, n_stab=1)
    base_rmat = pipe_off._clip_job(motion, prepared, "bvh").frames["rmat"]

    # Input format and source type do not decide whether a usable axis exists.
    expected = pipe_on._clip_job(motion, prepared, "bvh")
    assert set(expected.flat_shank_axis_deg) == {"left", "right"}
    for other, fmt in [
        (pipe_on, "glb"),
        (pipe_on, "smplx"),
        (pipe_on, "smpl"),
        (pipe_on, ""),
        (make_pipe(is_r2r=True), "robot"),
    ]:
        job = other._clip_job(motion, prepared, fmt)
        assert job.flat_shank_axis_deg == expected.flat_shank_axis_deg
        np.testing.assert_array_equal(job.frames["rmat"], expected.frames["rmat"])

    # Legacy profile, non-support modes and disabled rotation.
    for cfg_case in (
        FraxConfig(frame_bucket=64, flat_shank_axis_blend=1.0),
        FraxConfig.from_profile(
            "emr",
            frame_bucket=64,
            contact_mode="off",
            input_rot_smooth_sigma_s=0.0,
            flat_shank_axis_blend=1.0,
        ),
        FraxConfig.from_profile(
            "emr",
            frame_bucket=64,
            contact_mode="hierarchical",
            input_rot_smooth_sigma_s=0.0,
            flat_shank_axis_blend=1.0,
        ),
    ):
        job = make_pipe(frax_cfg=cfg_case)._clip_job(motion, prepared, "bvh")
        assert job.flat_shank_axis_deg == {}
        np.testing.assert_array_equal(job.frames["rmat"], base_rmat)

    job = make_pipe(disable_rot=True)._clip_job(motion, prepared, "bvh")
    assert job.flat_shank_axis_deg == {}
    np.testing.assert_array_equal(job.frames["rmat"], base_rmat)

    # 3. Position-only and scene motions (terrain / objects).
    for m_case, p_case in (
        (motion, replace(prepared, position_only=True)),
        (SimpleNamespace(**{**vars(motion), "terrain": object()}), prepared),
        (SimpleNamespace(**{**vars(motion), "objects": (object(),)}), prepared),
    ):
        job = pipe_on._clip_job(m_case, p_case, "bvh")
        if m_case.terrain is not None or m_case.objects:
            assert job.pre_solve_datum_shift_m == 0.0
            for key in ("contact_w", "plant_w", "support_mode", "support_tangent_w", "liftoff_xy"):
                assert not np.any(job.frames[key]), key
        assert job.flat_shank_axis_deg == {}
        np.testing.assert_array_equal(job.frames["rmat"], base_rmat)

    # 4. Per-side zero rotation weight skips only that side.
    zero_l_pipe = make_pipe()
    zero_l_pipe.ik_mapping = IKMapping(
        entries=tuple(
            replace(e, r_weight=0.0) if e.canonical_name == "left_knee" else e
            for e in zero_l_pipe.ik_mapping.entries
        )
    )
    job_zero_l = zero_l_pipe._clip_job(motion, prepared, "bvh")
    assert (
        "left" not in job_zero_l.flat_shank_axis_deg and "right" in job_zero_l.flat_shank_axis_deg
    )
    np.testing.assert_array_equal(
        job_zero_l.frames["rmat"][:, info["lk_col"]], base_rmat[:, info["lk_col"]]
    )

    # 5. Missing bone, duplicate/ambiguous bone name, degenerate zero-length shank, nonfinite pos.
    m_missing = SimpleNamespace(
        **{
            **vars(motion),
            "hierarchy": SimpleNamespace(
                bone_names=(
                    "Hips",
                    "LeftUpLeg",
                    "UnknownA",
                    "UnknownB",
                    "RightUpLeg",
                    "RightLeg",
                    "RightFoot",
                ),
                parent_indices=(-1, 0, 1, 2, 0, 4, 5),
            ),
        }
    )
    job_missing = pipe_on._clip_job(m_missing, prepared, "bvh")
    assert (
        "left" not in job_missing.flat_shank_axis_deg and "right" in job_missing.flat_shank_axis_deg
    )

    pos_dup = np.concatenate([motion.positions, motion.positions[:, 2:3, :]], axis=1)
    m_dup = SimpleNamespace(
        **{
            **vars(motion),
            "positions": pos_dup,
            "hierarchy": SimpleNamespace(
                bone_names=(
                    "Hips",
                    "LeftUpLeg",
                    "LeftLeg",
                    "LeftFoot",
                    "RightUpLeg",
                    "RightLeg",
                    "RightFoot",
                    "LeftLeg",
                ),
                parent_indices=(-1, 0, 1, 2, 0, 4, 5, 1),
            ),
        }
    )
    job_dup = pipe_on._clip_job(m_dup, prepared, "bvh")
    assert "left" not in job_dup.flat_shank_axis_deg and "right" in job_dup.flat_shank_axis_deg

    pos_degen = motion.positions.copy()
    pos_degen[:, 3] = pos_degen[:, 2]  # collapsed left knee -> ankle
    job_degen = pipe_on._clip_job(
        SimpleNamespace(**{**vars(motion), "positions": pos_degen}), prepared, "bvh"
    )
    assert "left" not in job_degen.flat_shank_axis_deg and "right" in job_degen.flat_shank_axis_deg

    pos_nan = motion.positions.copy()
    pos_nan[3, 3, 0] = np.nan
    job_nan = pipe_on._clip_job(
        SimpleNamespace(**{**vars(motion), "positions": pos_nan}), prepared, "bvh"
    )
    assert "left" not in job_nan.flat_shank_axis_deg and "right" in job_nan.flat_shank_axis_deg

    p_nan_q = replace(prepared, ik_targets=prepared.ik_targets.copy())
    p_nan_q.ik_targets[2, info["lk_col"], 3] = np.nan
    job_nan_q = pipe_on._clip_job(motion, p_nan_q, "bvh")
    assert "left" not in job_nan_q.flat_shank_axis_deg and "right" in job_nan_q.flat_shank_axis_deg

    job_bad_sbq = make_pipe(source_body_quat=(0.0, 0.0, 0.0, float("nan")))._clip_job(
        motion, prepared, "bvh"
    )
    assert job_bad_sbq.flat_shank_axis_deg == {}
    np.testing.assert_array_equal(job_bad_sbq.frames["rmat"], base_rmat)

    # 6. Near-opposite local axis (~175 deg) -> no-op on that side.
    m_opp, p_opp, _ = _build_bvh_clip(pipe_on, n_real=8, left_err_deg=175.0, right_err_deg=14.0)
    job_opp = pipe_on._clip_job(m_opp, p_opp, "bvh")
    base_opp_rmat = pipe_off._clip_job(m_opp, p_opp, "bvh").frames["rmat"]
    assert "left" not in job_opp.flat_shank_axis_deg and "right" in job_opp.flat_shank_axis_deg
    np.testing.assert_array_equal(
        job_opp.frames["rmat"][:, info["lk_col"]], base_opp_rmat[:, info["lk_col"]]
    )

    # 7. Inconsistent local direction across frames -> skipped on that side.
    p_incons = replace(prepared, ik_targets=prepared.ik_targets.copy())
    for t in range(10):
        drift = _rot_axis((1.0, 0.0, 0.0), math.radians(-20.0 + 4.5 * t))
        base_q = p_incons.ik_targets[1 + t, info["lk_col"], 3:7]
        r_drifted = Rotation.from_quat(base_q).as_matrix() @ drift
        p_incons.ik_targets[1 + t, info["lk_col"], 3:7] = (
            Rotation.from_matrix(r_drifted).as_quat().astype(np.float32)
        )
    job_incons = pipe_on._clip_job(motion, p_incons, "bvh")
    assert (
        "left" not in job_incons.flat_shank_axis_deg and "right" in job_incons.flat_shank_axis_deg
    )
    base_incons_rmat = pipe_off._clip_job(motion, p_incons, "bvh").frames["rmat"]
    np.testing.assert_array_equal(
        job_incons.frames["rmat"][:, info["lk_col"]], base_incons_rmat[:, info["lk_col"]]
    )
