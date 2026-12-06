# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""R2R source clips must ground on the source robot's soles, not its ankles."""

from __future__ import annotations

import numpy as np
import pytest

from hhtools.core.grounding import (
    SOURCE_FLOOR_META_KEY,
    foot_floor_z_in_positions,
    retarget_source_floor_z_world,
)
from hhtools.retarget.robot_to_robot import source_trajectory_to_motion


@pytest.fixture(scope="module")
def standing_g1(grounding_robot_pair):
    """Self-contained robot whose soles rest exactly on ``z=0``."""
    model = grounding_robot_pair[0]

    from hhtools.robot.standing_height import _trimesh_scene_z_bounds

    model.apply_configuration(model.zero_configuration())
    bounds = _trimesh_scene_z_bounds(model.trimesh_scene(collision=False))
    assert bounds is not None

    dof_names = tuple(model.dof_names())
    joint_q = np.zeros((4, 7 + len(dof_names)), dtype=np.float32)
    joint_q[:, 0] = np.linspace(0.0, 0.3, 4)  # translate so it is not a single pose
    joint_q[:, 2] = -bounds[0]
    joint_q[:, 6] = 1.0
    return model, joint_q, dof_names


def test_source_motion_declares_sole_contact_plane(standing_g1):
    model, joint_q, dof_names = standing_g1
    motion = source_trajectory_to_motion(model, joint_q, dof_names, framerate=50.0)

    declared = motion.meta.get(SOURCE_FLOOR_META_KEY)
    assert declared is not None, "R2R source motion must declare its contact plane"
    assert abs(float(declared)) < 1e-3, (
        f"soles were placed on z=0, so the declared plane should be ~0, got {declared}"
    )

    # The canonical skeleton ends at the ankles, which sit a foot thickness above
    # that plane.  Grounding on them is precisely the bug this guards against.
    ankle_floor = float(
        foot_floor_z_in_positions(motion.positions, tuple(motion.hierarchy.bone_names))
    )
    assert ankle_floor - float(declared) > 0.02, (
        "expected the ankle joints to sit clearly above the sole plane; "
        f"ankle floor={ankle_floor}, declared plane={declared}"
    )

    assert retarget_source_floor_z_world(motion) == pytest.approx(
        float(declared), abs=1e-6,
    ), "the declared plane must win over the ankle-minimum heuristic"


def test_declared_plane_survives_a_raised_source_clip(standing_g1):
    """A source hovering 25 cm up keeps that gap instead of being snapped down."""
    model, joint_q, dof_names = standing_g1
    raised = joint_q.copy()
    raised[:, 2] += 0.25

    motion = source_trajectory_to_motion(model, raised, dof_names, framerate=50.0)
    declared = motion.meta.get(SOURCE_FLOOR_META_KEY)
    assert declared is not None
    assert float(declared) == pytest.approx(0.25, abs=1e-3)


def test_r2r_defaults_disable_anti_float_root_pump() -> None:
    from hhtools.robot.retarget_profile import _reference_defaults

    r2r = _reference_defaults("robot_g1")
    human = _reference_defaults("lafan_bvh")
    assert r2r.get("foot_clamp_anti_float") is False
    assert human.get("foot_clamp_anti_float") is not False


def test_robust_floor_z_from_samples_handles_penetration_buried_and_floating() -> None:
    from hhtools.retarget.clip_ground_snap import robust_floor_z_from_samples

    # 95% airborne jump + 5% landing (large q - m > max_outlier_depth) -> exact min.
    assert robust_floor_z_from_samples([0.50] * 19 + [0.02]) == pytest.approx(0.02)
    assert robust_floor_z_from_samples([0.50] * 19 + [-0.01]) == pytest.approx(-0.01)
    assert robust_floor_z_from_samples([0.08, 0.12, 0.15]) == pytest.approx(0.08)

    # Mostly grounded with 5% shallow penetration (<= 8.5 cm) -> ignores dips.
    grounded_with_dips = [0.0] * 38 + [-0.06, -0.05]
    assert robust_floor_z_from_samples(grounded_with_dips) == pytest.approx(0.0)

    # Floating +6 cm with 1 slight dip (-1 mm) -> returns +0.06 so snap lowers it.
    floating_with_dip = [0.06] * 39 + [-0.001]
    assert robust_floor_z_from_samples(floating_with_dip) == pytest.approx(0.06)

    # Translation equivariance: shifting samples by +-1 m shifts the estimate identically.
    base = robust_floor_z_from_samples(grounded_with_dips)
    assert base is not None
    assert robust_floor_z_from_samples([z + 1.0 for z in grounded_with_dips]) == pytest.approx(
        base + 1.0
    )
    assert robust_floor_z_from_samples([z - 1.0 for z in grounded_with_dips]) == pytest.approx(
        base - 1.0
    )

    # Deep single-frame penetration (> max_outlier_depth) is NOT silently buried.
    deep_dip = [0.0] * 39 + [-0.12]
    assert robust_floor_z_from_samples(deep_dip) == pytest.approx(-0.12)

    # Uniformly buried clip -> lifts cleanly onto ground_z.
    buried = [-0.05] * 20
    assert robust_floor_z_from_samples(buried) == pytest.approx(-0.05)

    # Empty / non-finite -> None.
    assert robust_floor_z_from_samples([]) is None
    assert robust_floor_z_from_samples([float("nan"), float("inf")]) is None


def test_snap_joint_q_clip_floor_preserves_h2r_default_and_supports_robust_opt_in(
    standing_g1,
) -> None:
    from hhtools.retarget.clip_ground_snap import snap_joint_q_clip_floor
    from hhtools.robot.foot_geometry import snapshot_configuration

    model, base_q, _ = standing_g1
    # Leave model in a non-zero pose to verify configuration restoration.
    first_dof = model.dof_names()[0]
    model.apply_configuration({first_dof: 0.35})
    before = snapshot_configuration(model)

    # 38 grounded frames + 2 frames dipping 6 cm below z=0.
    q = np.repeat(base_q[:1], 40, axis=0)
    q[-2:, 2] -= 0.06

    # Default (robust=False) preserves exact-min H2R behavior (lifts by +0.06 m).
    h2r_snapped, h2r_delta = snap_joint_q_clip_floor(model, q, root_coord_count=7, ground_z=0.0)
    assert h2r_delta == pytest.approx(-0.06, abs=2e-3)
    assert float(h2r_snapped[0, 2]) == pytest.approx(float(q[0, 2]) + 0.06, abs=2e-3)
    assert snapshot_configuration(model)[first_dof] == pytest.approx(before[first_dof])

    # Opt-in robust=True ignores sparse shallow dips without lifting standing frames.
    snapped, delta = snap_joint_q_clip_floor(
        model, q, root_coord_count=7, ground_z=0.0, robust=True,
    )
    assert delta == pytest.approx(0.0, abs=1e-4)
    assert float(snapped[0, 2]) == pytest.approx(float(q[0, 2]), abs=1e-4)

    # Floating +6 cm with 1 slight dip (-1 mm) still lowers onto z=0 under robust=True.
    floating = np.repeat(base_q[:1], 40, axis=0)
    floating[:-1, 2] += 0.06
    floating[-1, 2] -= 0.001
    lowered, lower_delta = snap_joint_q_clip_floor(
        model, floating, root_coord_count=7, ground_z=0.0, robust=True,
    )
    assert lower_delta == pytest.approx(0.06, abs=2e-3)
    assert float(lowered[0, 2]) == pytest.approx(float(base_q[0, 2]), abs=2e-3)

    # Uniformly buried clip still lifts back onto z=0.
    buried = np.repeat(base_q[:1], 10, axis=0)
    buried[:, 2] -= 0.05
    lifted, lift_delta = snap_joint_q_clip_floor(
        model, buried, root_coord_count=7, ground_z=0.0, robust=True,
    )
    assert lift_delta == pytest.approx(-0.05, abs=2e-3)
    assert float(lifted[0, 2]) == pytest.approx(float(base_q[0, 2]), abs=2e-3)
    assert snapshot_configuration(model)[first_dof] == pytest.approx(before[first_dof])


def test_source_motion_ignores_transient_penetration_and_prone_dips(standing_g1) -> None:
    from hhtools.robot.foot_geometry import snapshot_configuration

    model, base_q, dof_names = standing_g1
    first_dof = model.dof_names()[0]
    model.apply_configuration({first_dof: -0.25})
    before = snapshot_configuration(model)

    # 38 upright standing frames on z=0 + 2 frames penetrating 8 cm (deep enough
    # that even the ankles dip below z=0).  The declared sole plane must stay
    # near 0.0 and must not be invalidated by the ankle sanity check.
    with_dips = np.repeat(base_q[:1], 40, axis=0)
    with_dips[-2:, 2] -= 0.08
    motion_dips = source_trajectory_to_motion(model, with_dips, dof_names, framerate=50.0)
    declared_dips = motion_dips.meta.get(SOURCE_FLOOR_META_KEY)
    assert declared_dips is not None
    assert float(declared_dips) == pytest.approx(0.0, abs=2e-3)
    assert snapshot_configuration(model)[first_dof] == pytest.approx(before[first_dof])

    # Translation equivariance: shifting the entire clip by +-1 m shifts the
    # declared sole floor by exactly +-1 m.
    for shift in (1.0, -1.0):
        shifted = with_dips.copy()
        shifted[:, 2] += shift
        m_shift = source_trajectory_to_motion(model, shifted, dof_names, framerate=50.0)
        assert float(m_shift.meta[SOURCE_FLOOR_META_KEY]) == pytest.approx(shift, abs=2e-3)

    # 16 upright frames on z=0 + 4 prone frames (root pitched 90 deg near z=0.08,
    # pushing foot geometry below z=0).  Upright filtering must ignore the prone dip.
    with_prone = np.repeat(base_q[:1], 20, axis=0)
    pitch_90_y = np.array([0.0, np.sin(np.pi / 4.0), 0.0, np.cos(np.pi / 4.0)], dtype=np.float32)
    with_prone[-4:, 2] = 0.08
    with_prone[-4:, 3:7] = pitch_90_y
    motion_prone = source_trajectory_to_motion(model, with_prone, dof_names, framerate=50.0)
    declared_prone = motion_prone.meta.get(SOURCE_FLOOR_META_KEY)
    assert declared_prone is not None
    assert float(declared_prone) == pytest.approx(0.0, abs=2e-3)
    assert snapshot_configuration(model)[first_dof] == pytest.approx(before[first_dof])


def _build_custom_sole_robot(
    root,
    *,
    name: str,
    stature_scale: float,
    sole_thickness: float,
):
    """Build a primitive-geometry humanoid with arbitrary stature and sole thickness."""
    from hhtools.robot.base import RobotPreset
    from hhtools.robot.loader import load_robot
    from tests.retarget.frax_toy_robot import DOF_ORDER, IK_MAP

    s = float(stature_scale)
    sole = float(sole_thickness)
    inertial = (
        '<inertial><origin xyz="0 0 0"/><mass value="1.0"/>'
        '<inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/></inertial>'
    )

    def link(lname: str, geom: str, origin: str = "0 0 0") -> str:
        vis = (
            f'<visual name="{lname}_visual"><origin xyz="{origin}"/>'
            f"<geometry>{geom}</geometry></visual>"
        )
        col = f'<collision><origin xyz="{origin}"/><geometry>{geom}</geometry></collision>'
        return f'<link name="{lname}">{inertial}{vis}{col}</link>'

    def joint(jname, parent, child, xyz, *, kind="revolute", axis="0 1 0", lower=-1.5, upper=1.5):
        lim = (
            f'<limit lower="{lower}" upper="{upper}" effort="50" velocity="20"/>'
            if kind != "fixed"
            else ""
        )
        ax = f'<axis xyz="{axis}"/>' if kind != "fixed" else ""
        return (
            f'<joint name="{jname}" type="{kind}"><parent link="{parent}"/><child link="{child}"/>'
            f'<origin xyz="{xyz}" rpy="0 0 0"/>{ax}{lim}</joint>'
        )

    parts = [
        link("pelvis", f'<box size="{0.2 * s} {0.25 * s} {0.15 * s}"/>'),
        link("torso", f'<box size="{0.2 * s} {0.3 * s} {0.3 * s}"/>', f"0 0 {0.2 * s}"),
        link("head", f'<sphere radius="{0.08 * s}"/>'),
        joint("waist_yaw_joint", "pelvis", "torso", f"0 0 {0.1 * s}", axis="0 0 1"),
        joint("head_joint", "torso", "head", f"0 0 {0.45 * s}", kind="fixed"),
    ]
    for side, sign in (("left", 1.0), ("right", -1.0)):
        parts += [
            link(f"{side}_shoulder_link", f'<sphere radius="{0.04 * s}"/>'),
            link(
                f"{side}_upper_arm_link",
                f'<cylinder radius="{0.04 * s}" length="{0.25 * s}"/>',
                f"0 0 {-0.125 * s}",
            ),
            link(
                f"{side}_forearm_link",
                f'<cylinder radius="{0.035 * s}" length="{0.22 * s}"/>',
                f"0 0 {-0.11 * s}",
            ),
            link(f"{side}_hand_link", f'<box size="{0.06 * s} {0.06 * s} {0.06 * s}"/>'),
            link(f"{side}_hip_link", f'<sphere radius="{0.05 * s}"/>'),
            link(
                f"{side}_thigh_link",
                f'<cylinder radius="{0.06 * s}" length="{0.35 * s}"/>',
                f"0 0 {-0.175 * s}",
            ),
            link(
                f"{side}_shin_link",
                f'<cylinder radius="{0.05 * s}" length="{0.35 * s}"/>',
                f"0 0 {-0.175 * s}",
            ),
            # Foot box bottom sits exactly at z = -sole in foot_link frame.
            link(
                f"{side}_foot_link",
                f'<box size="{0.20 * s} {0.08 * s} {sole}"/>',
                f"{0.04 * s} 0 {-0.5 * sole}",
            ),
            joint(
                f"{side}_shoulder_pitch_joint",
                "torso",
                f"{side}_shoulder_link",
                f"0 {0.2 * s * sign} {0.35 * s}",
            ),
            joint(
                f"{side}_shoulder_roll_joint",
                f"{side}_shoulder_link",
                f"{side}_upper_arm_link",
                "0 0 0",
                axis="1 0 0",
            ),
            joint(
                f"{side}_elbow_joint",
                f"{side}_upper_arm_link",
                f"{side}_forearm_link",
                f"0 0 {-0.25 * s}",
            ),
            joint(
                f"{side}_hand_joint",
                f"{side}_forearm_link",
                f"{side}_hand_link",
                f"0 0 {-0.22 * s}",
                kind="fixed",
            ),
            joint(
                f"{side}_hip_pitch_joint",
                "pelvis",
                f"{side}_hip_link",
                f"0 {0.1 * s * sign} {-0.1 * s}",
            ),
            joint(
                f"{side}_hip_roll_joint",
                f"{side}_hip_link",
                f"{side}_thigh_link",
                "0 0 0",
                axis="1 0 0",
            ),
            joint(
                f"{side}_knee_joint",
                f"{side}_thigh_link",
                f"{side}_shin_link",
                f"0 0 {-0.35 * s}",
                lower=0.0,
                upper=2.5,
            ),
            joint(
                f"{side}_ankle_joint",
                f"{side}_shin_link",
                f"{side}_foot_link",
                f"0 0 {-0.35 * s}",
            ),
        ]
    root.mkdir(parents=True, exist_ok=True)
    urdf_path = root / f"{name}.urdf"
    urdf_path.write_text(
        f'<?xml version="1.0"?>\n<robot name="{name}">' + "".join(parts) + "</robot>\n",
        encoding="utf-8",
    )
    preset = RobotPreset(
        name=name,
        display_name=name,
        root_dir=root,
        urdf_path=urdf_path,
        ik_map=dict(IK_MAP),
        feet={"left_contact_link": "left_foot_link", "right_contact_link": "right_foot_link"},
        dof_order=tuple(DOF_ORDER),
    )
    return load_robot(preset, compile_mjcf=False)


def test_cross_stature_nonuniform_sole_r2r_stays_grounded_end_to_end(tmp_path) -> None:
    """Short thick-sole source -> tall thin-sole target must stay grounded on z=0.

    Before this fix, post-solve ankle realignment and export baking lifted the
    target by ``d_src * ratio - d_tgt`` (~9 cm here) plus ``penetration * ratio``.
    """
    from hhtools.io.r2r_export_bundle import write_r2r_export_bundle
    from hhtools.io.robot_csv import load_robot_csv
    from hhtools.io.scene_serialize import serialize_robot_trajectory
    from hhtools.retarget.clip_ground_snap import _collect_clip_foot_world_zs
    from hhtools.retarget.frax_backend import missing_frax_dependencies
    from hhtools.retarget.robot_to_robot import (
        r2r_scene_scale_ratio,
        retarget_robot_to_robot,
    )
    from hhtools.robot.standing_height import _trimesh_scene_z_bounds
    from hhtools.web.server.preview_runtime import _compute_r2r_scaled_preview

    if missing_frax_dependencies():
        pytest.skip("frax dependencies not installed")

    src = _build_custom_sole_robot(
        tmp_path / "src", name="r2r_thick_src", stature_scale=1.0, sole_thickness=0.09,
    )
    tgt = _build_custom_sole_robot(
        tmp_path / "tgt", name="r2r_thin_tgt", stature_scale=1.35, sole_thickness=0.03,
    )
    src.apply_configuration(src.zero_configuration())
    src_bounds = _trimesh_scene_z_bounds(src.trimesh_scene(collision=False))
    assert src_bounds is not None

    # 20-frame standing+walking source clip: 19 frames grounded on z=0, 1 dip at -0.06 m.
    src_dofs = tuple(src.dof_names())
    src_q = np.zeros((20, 7 + len(src_dofs)), dtype=np.float32)
    src_q[:, 0] = np.linspace(0.0, 0.25, 20)
    src_q[:, 2] = -src_bounds[0]
    src_q[:, 6] = 1.0
    src_q[-1, 2] -= 0.06

    motion = source_trajectory_to_motion(src, src_q, src_dofs, framerate=50.0)
    assert float(motion.meta[SOURCE_FLOOR_META_KEY]) == pytest.approx(0.0, abs=2e-3)

    calib = {j.name: 0.0 for j in tgt.actuated_joints if j.joint_type != "fixed"}
    ret = retarget_robot_to_robot(
        src,
        tgt,
        calibrated_joint_q=calib,
        source_motion=motion,
        backend="frax",
        ik_iterations=12,
    )
    assert ret.meta.get("sole_grounded") is True
    assert "r2r_yellow_ankle_align_m" not in ret.meta

    _, solved_sole_zs = _collect_clip_foot_world_zs(tgt, ret.joint_q, upright_only=True)
    assert solved_sole_zs
    assert float(np.median(solved_sole_zs)) == pytest.approx(0.0, abs=5e-3)

    # Viewer serialization must NOT lift a sole-grounded R2R result onto the yellow ankle.
    scaled = _compute_r2r_scaled_preview(src, tgt, motion, calib)
    traj = serialize_robot_trajectory(
        tgt, ret, scaled_preview=scaled, ground_follow=False, yellow_align="ankle",
    )
    assert all(abs(float(frame.get("mesh_z_lift") or 0.0)) < 1e-6 for frame in traj["frames"])

    # Export (both CSV and PKL) must preserve the exact grounded root_z even when
    # callers pass a nonzero yellow_foot_z from the scaled overlay.
    ratio = r2r_scene_scale_ratio(src, tgt, motion, calib)
    src_csv = tmp_path / "source_clip.csv"
    src_csv.write_text("", encoding="utf-8")
    csv_out = write_r2r_export_bundle(
        ret,
        tgt,
        motion,
        scene_scale_ratio=ratio,
        entry={"source_path": str(src_csv)},
        out_root=tmp_path / "export_csv",
        stem="g1_to_t2_like",
        fps=None,
        fmt="csv",
        resample_fn=lambda r, _fps: (r.joint_q, r.sample_rate),
        yellow_foot_z=0.12,
    )
    loaded = load_robot_csv(csv_out)
    assert "playback_mesh_z_lift" not in loaded.meta
    np.testing.assert_allclose(loaded.joint_q[:, 2], ret.joint_q[:, 2], atol=1e-4)

    _, exported_sole_zs = _collect_clip_foot_world_zs(tgt, loaded.joint_q, upright_only=True)
    assert float(np.median(exported_sole_zs)) == pytest.approx(0.0, abs=5e-3)


def test_r2r_scaler_config_sole_compensation_is_gated_on_declared_floor(tmp_path) -> None:
    """R2R root_z_offset subtracts d_src only when SOURCE_FLOOR_META_KEY is declared."""
    import dataclasses

    from hhtools.core.grounding import R2R_SOURCE_SOLE_THICKNESS_META_KEY
    from hhtools.retarget.newton_basic.scaler import HumanToRobotScaler
    from hhtools.retarget.robot_to_robot import (
        _adjust_scaler_config_for_declared_sole_floor,
        _build_scaler_config,
    )
    from hhtools.robot.foot_geometry import robot_rest_sole_depth_m, snapshot_configuration
    from hhtools.robot.standing_height import _trimesh_scene_z_bounds

    src = _build_custom_sole_robot(
        tmp_path / "src", name="r2r_cfg_thick_src", stature_scale=1.0, sole_thickness=0.09,
    )
    tgt = _build_custom_sole_robot(
        tmp_path / "tgt", name="r2r_cfg_thin_tgt", stature_scale=1.35, sole_thickness=0.03,
    )
    src.apply_configuration(src.zero_configuration())
    src_bounds = _trimesh_scene_z_bounds(src.trimesh_scene(collision=False))
    assert src_bounds is not None

    src_dofs = tuple(src.dof_names())
    src_q = np.zeros((4, 7 + len(src_dofs)), dtype=np.float32)
    src_q[:, 2] = -src_bounds[0]
    src_q[:, 6] = 1.0
    motion = source_trajectory_to_motion(src, src_q, src_dofs, framerate=50.0)
    expected_d_src = robot_rest_sole_depth_m(src)
    assert expected_d_src == pytest.approx(0.09, abs=2e-3)
    assert float(motion.meta[R2R_SOURCE_SOLE_THICKNESS_META_KEY]) == pytest.approx(
        expected_d_src, abs=1e-6,
    )

    # Non-zero poses must be preserved across _build_scaler_config.
    src.apply_configuration({src.dof_names()[0]: 0.2})
    tgt.apply_configuration({tgt.dof_names()[0]: -0.3})
    calib = {j.name: 0.0 for j in tgt.actuated_joints if j.joint_type != "fixed"}
    raw_cfg, ref = _build_scaler_config(src, tgt, calib)
    assert snapshot_configuration(src)[src.dof_names()[0]] == pytest.approx(0.2)
    assert snapshot_configuration(tgt)[tgt.dof_names()[0]] == pytest.approx(-0.3)

    # Without SOURCE_FLOOR_META_KEY, root_z_offset stays unchanged (no sinking).
    undeclared = dataclasses.replace(motion, meta={"robot_to_robot_source": src.preset.name})
    untouched = _adjust_scaler_config_for_declared_sole_floor(raw_cfg, src, undeclared)
    assert untouched.root_z_offset == pytest.approx(raw_cfg.root_z_offset, abs=1e-7)

    # With SOURCE_FLOOR_META_KEY, target resting ankle lands at 0.03 m (sole at z=0).
    adj_cfg = _adjust_scaler_config_for_declared_sole_floor(raw_cfg, src, motion)
    scaler = HumanToRobotScaler(motion.hierarchy, adj_cfg, human_height=float(ref.height_m))
    eff = scaler.apply(motion)
    ankle_i = eff.joint_names.index("left_ankle")
    assert float(eff.transforms[0, ankle_i, 2]) == pytest.approx(0.03, abs=2e-3)


def test_r2r_ankle_sole_adjustment_handles_rotated_collision_only_and_prone(tmp_path) -> None:
    """Unified sole depth handles rotated collision-only ankles and upright gating."""
    from hhtools.core.grounding import R2R_SOURCE_SOLE_THICKNESS_META_KEY
    from hhtools.core.hierarchy import Hierarchy
    from hhtools.core.motion import Motion
    from hhtools.retarget.interaction_mesh.config import InteractionMeshPipelineConfig
    from hhtools.retarget.interaction_mesh.mpc_loop import RobotMpcPoint
    from hhtools.retarget.interaction_mesh.pipeline import InteractionMeshPipeline
    from hhtools.retarget.newton_basic.scaler import HumanToRobotScaler
    from hhtools.retarget.robot_to_robot import _build_scaler_config
    from hhtools.robot.base import RobotPreset
    from hhtools.robot.foot_geometry import robot_rest_sole_depths_by_side, snapshot_configuration
    from hhtools.robot.loader import load_robot
    from tests.retarget.frax_toy_robot import DOF_ORDER, IK_MAP

    # Build a collision-only URDF whose ankle link is rotated 90 deg about X
    # (so local Y — not local Z — points down in world space) with sole 4 cm below ankle.
    src = _build_custom_sole_robot(
        tmp_path / "src", name="r2r_rot_src", stature_scale=1.0, sole_thickness=0.09,
    )
    inertial = (
        '<inertial><origin xyz="0 0 0"/><mass value="1.0"/>'
        '<inertia ixx="0.01" ixy="0" ixz="0" iyy="0.01" iyz="0" izz="0.01"/></inertial>'
    )

    def col_link(lname: str, geom: str, origin: str = "0 0 0") -> str:
        col = f'<collision><origin xyz="{origin}"/><geometry>{geom}</geometry></collision>'
        return f'<link name="{lname}">{inertial}{col}</link>'

    def joint(jname, parent, child, xyz, *, kind="revolute", axis="0 1 0", rpy="0 0 0"):
        lim = (
            '<limit lower="-1.5" upper="1.5" effort="50" velocity="20"/>'
            if kind != "fixed"
            else ""
        )
        ax = f'<axis xyz="{axis}"/>' if kind != "fixed" else ""
        return (
            f'<joint name="{jname}" type="{kind}"><parent link="{parent}"/><child link="{child}"/>'
            f'<origin xyz="{xyz}" rpy="{rpy}"/>{ax}{lim}</joint>'
        )

    parts = [
        col_link("pelvis", '<box size="0.2 0.25 0.15"/>'),
        col_link("torso", '<box size="0.2 0.3 0.3"/>', "0 0 0.2"),
        col_link("head", '<sphere radius="0.08"/>'),
        joint("waist_yaw_joint", "pelvis", "torso", "0 0 0.1", axis="0 0 1"),
        joint("head_joint", "torso", "head", "0 0 0.45", kind="fixed"),
    ]
    for side, sign in (("left", 1.0), ("right", -1.0)):
        parts += [
            col_link(f"{side}_shoulder_link", '<sphere radius="0.04"/>'),
            col_link(f"{side}_upper_arm_link", '<cylinder radius="0.04" length="0.25"/>'),
            col_link(f"{side}_forearm_link", '<cylinder radius="0.035" length="0.22"/>'),
            col_link(f"{side}_hand_link", '<box size="0.06 0.06 0.06"/>'),
            col_link(f"{side}_hip_link", '<sphere radius="0.05"/>'),
            col_link(f"{side}_thigh_link", '<cylinder radius="0.06" length="0.35"/>'),
            col_link(f"{side}_shin_link", '<cylinder radius="0.05" length="0.35"/>'),
            # Rotated +90 deg about X: local +Y maps to world +Z, so local y=-0.02
            # with size_y=0.04 places world sole exactly 0.04 m below the ankle origin.
            col_link(f"{side}_foot_link", '<box size="0.20 0.04 0.08"/>', "0 -0.02 0"),
            joint(
                f"{side}_shoulder_pitch_joint",
                "torso",
                f"{side}_shoulder_link",
                f"0 {0.2 * sign} 0.35",
            ),
            joint(
                f"{side}_shoulder_roll_joint",
                f"{side}_shoulder_link",
                f"{side}_upper_arm_link",
                "0 0 0",
                axis="1 0 0",
            ),
            joint(
                f"{side}_elbow_joint",
                f"{side}_upper_arm_link",
                f"{side}_forearm_link",
                "0 0 -0.25",
            ),
            joint(
                f"{side}_hand_joint",
                f"{side}_forearm_link",
                f"{side}_hand_link",
                "0 0 -0.22",
                kind="fixed",
            ),
            joint(
                f"{side}_hip_pitch_joint",
                "pelvis",
                f"{side}_hip_link",
                f"0 {0.1 * sign} -0.1",
            ),
            joint(
                f"{side}_hip_roll_joint",
                f"{side}_hip_link",
                f"{side}_thigh_link",
                "0 0 0",
                axis="1 0 0",
            ),
            joint(f"{side}_knee_joint", f"{side}_thigh_link", f"{side}_shin_link", "0 0 -0.35"),
            joint(
                f"{side}_ankle_joint",
                f"{side}_shin_link",
                f"{side}_foot_link",
                "0 0 -0.35",
                rpy="1.5707963 0 0",
            ),
        ]
    rot_dir = tmp_path / "rot_tgt"
    rot_dir.mkdir()
    urdf_path = rot_dir / "rot_tgt.urdf"
    urdf_path.write_text(
        '<?xml version="1.0"?>\n<robot name="r2r_rot_col_tgt">' + "".join(parts) + "</robot>\n",
        encoding="utf-8",
    )
    tgt = load_robot(
        RobotPreset(
            name="r2r_rot_col_tgt",
            display_name="r2r_rot_col_tgt",
            root_dir=rot_dir,
            urdf_path=urdf_path,
            ik_map=dict(IK_MAP),
            feet={"left_contact_link": "left_foot_link", "right_contact_link": "right_foot_link"},
            dof_order=tuple(DOF_ORDER),
        ),
        compile_mjcf=False,
    )

    tgt.apply_configuration({tgt.dof_names()[0]: 0.4})
    depths = robot_rest_sole_depths_by_side(tgt)
    assert depths["left"] == pytest.approx(0.04, abs=2e-3)
    assert depths["right"] == pytest.approx(0.04, abs=2e-3)
    assert snapshot_configuration(tgt)[tgt.dof_names()[0]] == pytest.approx(0.4)

    # Semantic matching supports ankle/toe/heel/foot and l_/r_ prefixes.
    assert InteractionMeshPipeline._r2r_foot_point_side("left_ankle:toe") == "left"
    assert InteractionMeshPipeline._r2r_foot_point_side("right_ankle:heel") == "right"
    assert InteractionMeshPipeline._r2r_foot_point_side("l_toe") == "left"
    assert InteractionMeshPipeline._r2r_foot_point_side("r_heel") == "right"
    assert InteractionMeshPipeline._r2r_foot_point_side("left_wrist") is None

    # Upright gating: frame 0 upright gets full dz, frame 1 prone gets 0 shift.
    calib = {j.name: 0.0 for j in tgt.actuated_joints if j.joint_type != "fixed"}
    cfg, ref = _build_scaler_config(src, tgt, calib)
    names = list(ref.joint_names)
    hier = Hierarchy.from_parent_names(names, list(ref.parent_names))
    pos = np.zeros((2, len(names), 3), dtype=np.float32)
    pos[0, names.index("hips"), 2] = 0.89
    pos[0, names.index("left_hip"), 2] = 0.79
    pos[0, names.index("right_hip"), 2] = 0.79
    pos[0, names.index("left_ankle"), 2] = 0.09
    pos[1, names.index("hips"), 2] = 0.12
    pos[1, names.index("left_hip"), 2] = 0.12
    pos[1, names.index("right_hip"), 2] = 0.12
    pos[1, names.index("left_ankle"), 2] = 0.09
    quat = np.zeros((2, len(names), 4), dtype=np.float32)
    quat[..., 3] = 1.0
    motion = Motion(
        name="upright_and_prone",
        hierarchy=hier,
        positions=pos,
        quaternions=quat,
        framerate=50.0,
        meta={
            SOURCE_FLOOR_META_KEY: 0.0,
            R2R_SOURCE_SOLE_THICKNESS_META_KEY: 0.09,
        },
    )
    scaler = HumanToRobotScaler(hier, cfg, human_height=float(ref.height_m))
    pipe = InteractionMeshPipeline(robot=tgt, scaler=scaler, cfg=InteractionMeshPipelineConfig())
    pts = [
        RobotMpcPoint(
            body_name="left_foot_link",
            local_offset=np.zeros(3),
            semantic="left_ankle",
            source_index=names.index("left_ankle"),
        ),
        RobotMpcPoint(
            body_name="left_foot_link",
            local_offset=np.zeros(3),
            semantic="l_toe",
            source_index=names.index("left_ankle"),
        ),
    ]
    scaled_pts, _, smpl_scale = pipe._build_contact_scaled_positions(motion, pts)
    expected_upright = 0.09 * smpl_scale + (0.04 - 0.09 * smpl_scale)
    expected_prone = 0.09 * smpl_scale  # zero shift on prone frame
    assert float(scaled_pts[0, 0, 2]) == pytest.approx(expected_upright, abs=2e-3)
    assert float(scaled_pts[0, 1, 2]) == pytest.approx(expected_upright, abs=2e-3)
    assert float(scaled_pts[1, 0, 2]) == pytest.approx(expected_prone, abs=2e-3)
    assert snapshot_configuration(tgt)[tgt.dof_names()[0]] == pytest.approx(0.4)


def test_mark_r2r_sole_grounded_requires_clip_floor_snap_applied() -> None:
    from hhtools.core.grounding import SOLE_GROUNDED_META_KEY
    from hhtools.core.hierarchy import Hierarchy
    from hhtools.core.motion import Motion
    from hhtools.retarget.retarget_result import RetargetedMotion
    from hhtools.retarget.robot_to_robot import _mark_r2r_sole_grounded

    hier = Hierarchy.from_parent_names(["hips"], [None])
    motion = Motion(
        name="flat",
        hierarchy=hier,
        positions=np.zeros((2, 1, 3), dtype=np.float32),
        quaternions=np.tile(np.array([0, 0, 0, 1], dtype=np.float32), (2, 1, 1)),
        framerate=30.0,
    )
    q = np.zeros((2, 8), dtype=np.float32)
    q[:, 6] = 1.0

    # clip_floor_snap_m=0.0 WITHOUT clip_floor_snap_applied=True must NOT mark sole_grounded.
    unsnapped = RetargetedMotion(
        name="unsnapped",
        joint_q=q,
        sample_rate=30.0,
        dof_names=("j1",),
        meta={"clip_floor_snap_m": 0.0, "clip_floor_snap_applied": False},
    )
    assert not _mark_r2r_sole_grounded(unsnapped, motion).meta.get(SOLE_GROUNDED_META_KEY)

    snapped = RetargetedMotion(
        name="snapped",
        joint_q=q,
        sample_rate=30.0,
        dof_names=("j1",),
        meta={"clip_floor_snap_m": 0.0, "clip_floor_snap_applied": True},
    )
    assert _mark_r2r_sole_grounded(snapped, motion).meta.get(SOLE_GROUNDED_META_KEY) is True


@pytest.mark.parametrize("has_scene", [False, True])
@pytest.mark.parametrize("grounded_flag", [None, "sole_grounded", "objects_grounded"])
def test_r2r_viewer_and_export_root_z_parity(
    grounding_robot_pair,
    tmp_path,
    has_scene: bool,
    grounded_flag: str | None,
) -> None:
    """Viewer root_z + mesh_z_lift must match exported CSV root_z across all R2R modes."""
    from hhtools.core.hierarchy import Hierarchy
    from hhtools.core.motion import Motion
    from hhtools.io.r2r_export_bundle import write_r2r_export_bundle
    from hhtools.io.robot_csv import load_robot_csv
    from hhtools.io.scene_serialize import serialize_robot_trajectory
    from hhtools.retarget.retarget_result import RetargetedMotion

    _, tgt = grounding_robot_pair
    dofs = tuple(tgt.dof_names())
    q = np.zeros((4, 7 + len(dofs)), dtype=np.float32)
    q[:, 2] = 0.92
    q[:, 6] = 1.0
    meta = {grounded_flag: True} if grounded_flag is not None else {}
    ret = RetargetedMotion(
        name="parity",
        joint_q=q,
        sample_rate=30.0,
        dof_names=dofs,
        meta=meta,
    )
    hier = Hierarchy.from_parent_names(
        ["hips", "left_ankle", "right_ankle"], [None, "hips", "hips"],
    )
    motion = Motion(
        name="parity",
        hierarchy=hier,
        positions=np.zeros((4, 3, 3), dtype=np.float32),
        quaternions=np.tile(np.array([0, 0, 0, 1], dtype=np.float32), (4, 3, 1)),
        framerate=30.0,
    )

    traj = serialize_robot_trajectory(
        tgt,
        ret,
        scaled_preview=None,
        ground_follow=False,
        allow_playback_lift=not has_scene,
    )
    viewer_zs = np.array(
        [float(fr["root"][2]) + float(fr["mesh_z_lift"]) for fr in traj["frames"]],
        dtype=np.float64,
    )

    src_csv = tmp_path / "src.csv"
    src_csv.write_text("", encoding="utf-8")
    out = write_r2r_export_bundle(
        ret,
        tgt,
        motion,
        scene_scale_ratio=1.2,
        entry={"source_path": str(src_csv), "has_scene": has_scene},
        out_root=tmp_path / f"out_{has_scene}_{grounded_flag}",
        stem="parity",
        fps=None,
        fmt="csv",
        resample_fn=lambda r, _fps: (r.joint_q, r.sample_rate),
        pack_scene=False,
    )
    csv_path = out / "parity.csv" if out.is_dir() else out
    exported_zs = load_robot_csv(csv_path).joint_q[:, 2].astype(np.float64)
    np.testing.assert_allclose(viewer_zs, exported_zs, atol=1e-4)


def test_cross_stature_r2r_object_scene_stays_grounded_on_floor(tmp_path) -> None:
    """Cross-stature R2R through FraxScenePipeline must plant soles on z=0 with objects."""
    import dataclasses

    import trimesh

    from hhtools.core.scene import SceneObject
    from hhtools.retarget.clip_ground_snap import _collect_clip_foot_world_zs
    from hhtools.retarget.frax_backend import missing_frax_dependencies
    from hhtools.retarget.robot_to_robot import retarget_robot_to_robot
    from hhtools.robot.standing_height import _trimesh_scene_z_bounds

    if missing_frax_dependencies():
        pytest.skip("frax dependencies not installed")

    src = _build_custom_sole_robot(
        tmp_path / "src", name="r2r_obj_thick_src", stature_scale=1.0, sole_thickness=0.09,
    )
    tgt = _build_custom_sole_robot(
        tmp_path / "tgt", name="r2r_obj_thin_tgt", stature_scale=1.35, sole_thickness=0.03,
    )
    src.apply_configuration(src.zero_configuration())
    src_bounds = _trimesh_scene_z_bounds(src.trimesh_scene(collision=False))
    assert src_bounds is not None

    src_dofs = tuple(src.dof_names())
    src_q = np.zeros((20, 7 + len(src_dofs)), dtype=np.float32)
    src_q[:, 0] = np.linspace(0.0, 0.20, 20)
    src_q[:, 2] = -src_bounds[0]
    src_q[:, 6] = 1.0
    src_q[-1, 2] -= 0.06  # 1 penetration dip

    motion = source_trajectory_to_motion(src, src_q, src_dofs, framerate=50.0)
    mesh_path = tmp_path / "box.obj"
    trimesh.creation.box(extents=[0.4, 0.4, 0.4]).export(str(mesh_path))
    obj_pos = np.zeros((20, 3), dtype=np.float32)
    obj_pos[:, 0] = src_q[:, 0] + 0.55
    obj_pos[:, 2] = 0.20
    obj_quat = np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (20, 1))
    ob = SceneObject(
        name="largebox",
        positions=obj_pos,
        quaternions=obj_quat,
        extents=np.array([0.4, 0.4, 0.4], dtype=np.float32),
        mesh_path=str(mesh_path),
        scale=1.0,
    )
    motion_with_obj = dataclasses.replace(motion, objects=[ob])

    calib = {j.name: 0.0 for j in tgt.actuated_joints if j.joint_type != "fixed"}
    ret = retarget_robot_to_robot(
        src,
        tgt,
        calibrated_joint_q=calib,
        source_motion=motion_with_obj,
        backend="frax",
    )
    assert ret.meta.get("objects_grounded") is True
    _, solved_sole_zs = _collect_clip_foot_world_zs(tgt, ret.joint_q, upright_only=True)
    assert solved_sole_zs
    assert float(np.median(solved_sole_zs)) == pytest.approx(0.0, abs=5e-3)


def test_r2r_scene_preview_and_export_apply_source_z_offset(tmp_path) -> None:
    """R2R target scene preview and export must apply the solver's z_offset."""
    import trimesh

    from hhtools.core.hierarchy import Hierarchy
    from hhtools.core.motion import Motion
    from hhtools.core.scene import TerrainHeightfield
    from hhtools.io.r2r_export_bundle import write_r2r_export_bundle
    from hhtools.io.r2r_scene import _load_object_track_csv, compute_r2r_target_scaled_scene
    from hhtools.retarget.retarget_result import RetargetedMotion

    clip_dir = tmp_path / "src_clip"
    clip_dir.mkdir()
    src_robot_csv = clip_dir / "box_carry.csv"
    src_robot_csv.write_text("", encoding="utf-8")

    # Source clip rests on z = 0.20 (terrain at z = 0.20, object centre at z = 0.50).
    z_floor = 0.20
    ratio = 1.5
    terrain_src = clip_dir / "box_carry_terrain.obj"
    box_mesh = trimesh.Trimesh(
        vertices=np.array(
            [
                [0.0, 0.0, z_floor],
                [1.0, 0.0, z_floor],
                [0.0, 1.0, z_floor],
                [1.0, 1.0, z_floor],
            ],
            dtype=np.float32,
        ),
        faces=np.array([[0, 1, 2], [1, 3, 2]], dtype=np.int64),
        process=False,
    )
    box_mesh.export(str(terrain_src))

    obj_csv = clip_dir / "object_0_box.csv"
    obj_csv.write_text(
        "# object: box\n"
        "# sample_rate: 30.0\n"
        "time,pos_x,pos_y,pos_z,quat_x,quat_y,quat_z,quat_w,ext_x,ext_y,ext_z\n"
        "0.0,0.4,0.2,0.50,0.0,0.0,0.0,1.0,0.3,0.3,0.3\n"
        "0.033333,0.4,0.2,0.50,0.0,0.0,0.0,1.0,0.3,0.3,0.3\n",
        encoding="utf-8",
    )

    hier = Hierarchy.from_parent_names(
        ["hips", "left_ankle", "right_ankle"], [None, "hips", "hips"],
    )
    pos = np.zeros((2, 3, 3), dtype=np.float32)
    pos[:, 0, 2] = z_floor + 0.8
    pos[:, 1:, 2] = z_floor + 0.05
    quat = np.zeros((2, 3, 4), dtype=np.float32)
    quat[..., 3] = 1.0

    def _loader(_path):
        hf = np.full((3, 3), z_floor, dtype=np.float32)
        return TerrainHeightfield(
            hf=hf,
            hf_maxmin=np.stack([hf, hf], axis=-1),
            min_point=np.array([0.0, 0.0], dtype=np.float32),
            dx=0.5,
        )

    # Even when motion lacks SOURCE_FLOOR_META_KEY and scale_ratio differs from
    # solver smpl_scale, passing retargeted_meta aligns preview and export to
    # the solver's exact z_offset, z_terrain, and smpl_scale.
    solver_meta = {
        "source_z_min": z_floor,
        "source_terrain_z_offset": z_floor,
        "smpl_scale": ratio,
        "objects_grounded": True,
        "terrain_grounded": True,
    }
    motion_without_meta = Motion(
        name="box_carry",
        hierarchy=hier,
        positions=pos,
        quaternions=quat,
        framerate=30.0,
        meta={},
    )
    preview = compute_r2r_target_scaled_scene(
        motion_without_meta,
        scale_ratio=1.0,  # deliberately stale; solver smpl_scale=1.5 must win
        terrain_loader=_loader,
        clip_dir=clip_dir,
        profile="auto",
        robot_path=src_robot_csv,
        num_frames=2,
        framerate=30.0,
        retargeted_meta=solver_meta,
    )
    assert preview is not None
    expected_obj_z = (0.50 - z_floor) * ratio
    assert float(preview["objects"][0]["positions"][0][2]) == pytest.approx(
        expected_obj_z, abs=1e-4,
    )
    terrain_verts = np.asarray(preview["terrain"]["vertices"], dtype=np.float64)
    assert float(np.max(np.abs(terrain_verts[:, 2]))) == pytest.approx(0.0, abs=1e-4)

    class _DummyModel:
        preset = type("P", (), {"name": "dummy_tgt"})()

        def dof_names(self):
            return ("j1",)

    ret = RetargetedMotion(
        name="box_carry",
        joint_q=np.array(
            [
                [0.0, 0.0, 0.9, 0.0, 0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.9, 0.0, 0.0, 0.0, 1.0, 0.0],
            ],
            dtype=np.float32,
        ),
        sample_rate=30.0,
        dof_names=("j1",),
        meta=solver_meta,
    )
    export_dir = write_r2r_export_bundle(
        ret,
        _DummyModel(),
        motion_without_meta,
        scene_scale_ratio=1.0,  # deliberately stale; solver smpl_scale=1.5 must win
        entry={
            "source_path": str(src_robot_csv),
            "clip_dir": str(clip_dir),
            "has_scene": True,
            "upload_profile": "auto",
        },
        out_root=tmp_path / "out_scene",
        stem="box_carry",
        fps=None,
        fmt="csv",
        resample_fn=lambda r, _fps: (r.joint_q, r.sample_rate),
        pack_scene=False,
    )
    exported_ob = _load_object_track_csv(export_dir / "object_0_box.csv")
    assert exported_ob is not None
    assert float(exported_ob["positions"][0, 2]) == pytest.approx(expected_obj_z, abs=1e-4)

    exported_terrain = trimesh.load(
        str(export_dir / "box_carry_terrain.obj"), force="mesh", process=False,
    )
    exported_terrain_zs = np.asarray(exported_terrain.vertices)[:, 2]
    assert float(np.max(np.abs(exported_terrain_zs))) == pytest.approx(0.0, abs=1e-4)
    # Exported terrain OBJ vertex heights must match preview heightfield heights.
    assert float(exported_terrain_zs.mean()) == pytest.approx(
        float(terrain_verts[:, 2].mean()), abs=1e-4,
    )


def test_robust_floor_rejects_ramps_brief_jumps_and_lower_steps() -> None:
    """Frac and stance-support gates reject continuous tails and brief jump contacts."""
    from hhtools.retarget.clip_ground_snap import robust_floor_z_from_samples

    # Continuous linear ramp: tail fraction (~10%) > max_outlier_frac and low support -> exact min.
    ramp = np.linspace(0.0, 0.5, 100).tolist()
    assert robust_floor_z_from_samples(ramp) == pytest.approx(0.0)

    # Mostly-airborne jump/flip (n=100): 4% at 0.0, 8% transition at 0.05, 88% at 0.50.
    # Here q = 0.05 passes BOTH depth (0.05 <= 0.085) and outlier_frac (4% <= 6%),
    # so ONLY the stance-support gate (8% < 20%) rejects q and returns exact min 0.0.
    jump = [0.0] * 4 + [0.05] * 8 + [0.50] * 88
    assert robust_floor_z_from_samples(jump) == pytest.approx(0.0)
    assert robust_floor_z_from_samples(jump, min_floor_support_frac=0.0) == pytest.approx(0.05)

    # Sustained lower step (8% at 0.0, 92% at 0.06): 8% > 6% -> exact min 0.0.
    lower_step = [0.0] * 16 + [0.06] * 184
    assert robust_floor_z_from_samples(lower_step) == pytest.approx(0.0)

    # Grounded clip with +-1 mm floor noise + 4.4% transient penetration (-5 cm) -> ignores dip.
    noisy_with_dip = [0.0] * 38 + [-0.001] * 5 + [-0.05] * 2
    assert robust_floor_z_from_samples(noisy_with_dip) == pytest.approx(-0.001, abs=1e-6)

    # Translation equivariance holds across all regimes.
    for samples in (ramp, jump, lower_step, noisy_with_dip):
        base = robust_floor_z_from_samples(samples)
        assert base is not None
        assert robust_floor_z_from_samples([z + 1.5 for z in samples]) == pytest.approx(base + 1.5)
        assert robust_floor_z_from_samples([z - 1.5 for z in samples]) == pytest.approx(base - 1.5)


def test_foot_geometry_handles_missing_foot_links_without_raising(
    grounding_robot_pair,
    monkeypatch,
) -> None:
    """Robots with missing/non-2-tuple foot contact links never raise ValueError."""
    import dataclasses

    from hhtools.robot import foot_geometry as fg

    src, _ = grounding_robot_pair
    no_feet_preset = dataclasses.replace(
        src.preset,
        feet={},
        ik_map={
            k: v
            for k, v in dict(src.preset.ik_map or {}).items()
            if "ankle" not in k and "foot" not in k
        },
    )
    stub = type(
        "_StubModel",
        (),
        {
            "preset": no_feet_preset,
            "urdf": src.urdf,
            "zero_configuration": src.zero_configuration,
            "apply_configuration": src.apply_configuration,
        },
    )()
    assert fg.robot_rest_sole_depths_by_side(stub) == {}
    assert fg.robot_rest_sole_depth_m(stub) == 0.0
    assert fg.robot_rest_hip_above_ankle_m(stub) is None

    # Even if _foot_contact_links were overridden to return an empty or 1-tuple, no ValueError.
    # (On ``src``, ``ik_map`` still supplies ``*_ankle`` fallback links cleanly.)
    monkeypatch.setattr(fg, "_foot_contact_links", lambda _m: ())
    depths_empty = fg.robot_rest_sole_depths_by_side(src)
    assert isinstance(depths_empty, dict)
    assert fg.robot_rest_sole_depths_by_side(stub) == {}
    monkeypatch.setattr(fg, "_foot_contact_links", lambda _m: ("left_foot_link",))
    depths_one = fg.robot_rest_sole_depths_by_side(src)
    assert isinstance(depths_one, dict)


def test_proportional_upright_gate_handles_compact_source_robot() -> None:
    """Compact robots (0.30 m rest leg height) stay at weight 1.0 when standing or squatting."""
    from hhtools.core.grounding import R2R_SOURCE_REST_LEG_HEIGHT_META_KEY
    from hhtools.core.hierarchy import Hierarchy
    from hhtools.core.motion import Motion
    from hhtools.retarget.interaction_mesh.pipeline import InteractionMeshPipeline

    names = ["hips", "left_hip", "right_hip", "left_ankle"]
    hier = Hierarchy.from_parent_names(names, [None, "hips", "hips", "left_hip"])
    # Frame 0: standing (hip-ankle = 0.30 m); Frame 1: deep squat (0.18 m);
    # Frame 2: prone (0.03 m); Frame 3: inverted (-0.25 m).
    pos = np.zeros((4, 4, 3), dtype=np.float32)
    pos[:, 3, 2] = 0.04
    for frame, dz in enumerate((0.30, 0.18, 0.03, -0.25)):
        pos[frame, 0:3, 2] = 0.04 + dz
    quat = np.tile(np.array([0, 0, 0, 1], dtype=np.float32), (4, 4, 1))
    motion = Motion(
        name="compact",
        hierarchy=hier,
        positions=pos,
        quaternions=quat,
        framerate=50.0,
        meta={R2R_SOURCE_REST_LEG_HEIGHT_META_KEY: 0.30},
    )
    canonical_idx = {n: i for i, n in enumerate(names)}
    w = InteractionMeshPipeline._r2r_upright_foot_weights(motion, 3, canonical_idx)
    assert float(w[0]) == pytest.approx(1.0)
    assert float(w[1]) == pytest.approx(1.0)
    assert float(w[2]) == pytest.approx(0.0)
    assert float(w[3]) == pytest.approx(0.0)

    # All-prone clip lacking leg-height meta (hip-ankle ~ 0.06 m) must stay at weight 0.0.
    prone_pos = np.zeros((4, 4, 3), dtype=np.float32)
    prone_pos[:, 3, 2] = 0.04
    prone_pos[:, 0:3, 2] = 0.10
    prone_motion = Motion(
        name="all_prone_no_meta",
        hierarchy=hier,
        positions=prone_pos,
        quaternions=quat,
        framerate=50.0,
        meta={},
    )
    w_prone = InteractionMeshPipeline._r2r_upright_foot_weights(prone_motion, 3, canonical_idx)
    assert np.allclose(w_prone, 0.0)


def test_r2r_backfills_missing_sole_meta_and_enables_robust_target_snap(
    tmp_path,
    monkeypatch,
) -> None:
    """retarget_robot_to_robot backfills missing sole/leg meta and enables robust snap on R2R."""
    import dataclasses

    from hhtools.core.grounding import (
        R2R_SOURCE_REST_LEG_HEIGHT_META_KEY,
        R2R_SOURCE_SOLE_THICKNESS_META_KEY,
    )
    from hhtools.retarget.frax_backend import FraxPipeline, missing_frax_dependencies
    from hhtools.retarget.robot_to_robot import (
        _ensure_r2r_source_geometry_meta,
        retarget_robot_to_robot,
    )
    from hhtools.robot.standing_height import _trimesh_scene_z_bounds

    if missing_frax_dependencies():
        pytest.skip("frax dependencies not installed")

    src = _build_custom_sole_robot(
        tmp_path / "src", name="r2r_meta_src", stature_scale=1.0, sole_thickness=0.09,
    )
    tgt = _build_custom_sole_robot(
        tmp_path / "tgt", name="r2r_meta_tgt", stature_scale=1.35, sole_thickness=0.03,
    )
    src.apply_configuration(src.zero_configuration())
    bounds = _trimesh_scene_z_bounds(src.trimesh_scene(collision=False))
    assert bounds is not None
    src_dofs = tuple(src.dof_names())
    src_q = np.zeros((20, 7 + len(src_dofs)), dtype=np.float32)
    src_q[:, 2] = -bounds[0]
    src_q[:, 6] = 1.0
    motion = source_trajectory_to_motion(src, src_q, src_dofs, framerate=50.0)

    # Strip the derived geometry keys while keeping SOURCE_FLOOR_META_KEY.
    stripped = dataclasses.replace(motion, meta={SOURCE_FLOOR_META_KEY: 0.0})
    enriched = _ensure_r2r_source_geometry_meta(src, stripped)
    assert R2R_SOURCE_SOLE_THICKNESS_META_KEY not in stripped.meta
    assert float(enriched.meta[R2R_SOURCE_SOLE_THICKNESS_META_KEY]) == pytest.approx(
        0.09, abs=2e-3,
    )
    assert float(enriched.meta[R2R_SOURCE_REST_LEG_HEIGHT_META_KEY]) > 0.5

    seen_robust: list[bool] = []
    orig_init = FraxPipeline.__init__

    def _spy_init(self, *args, **kwargs):
        pcfg = kwargs.get("pipeline_config")
        seen_robust.append(bool(getattr(pcfg, "clip_floor_snap_robust", False)))
        return orig_init(self, *args, **kwargs)

    monkeypatch.setattr(FraxPipeline, "__init__", _spy_init)
    calib = {j.name: 0.0 for j in tgt.actuated_joints if j.joint_type != "fixed"}
    ret = retarget_robot_to_robot(
        src,
        tgt,
        calibrated_joint_q=calib,
        source_motion=stripped,
        backend="frax",
        ik_iterations=8,
    )
    assert seen_robust == [True]
    assert ret.meta.get("sole_grounded") is True


def test_snap_with_status_reports_false_when_all_frames_unmeasurable(
    standing_g1,
    monkeypatch,
) -> None:
    """When every frame fails sole measurement, snap reports measured=False (no sole_grounded)."""
    from hhtools.core.grounding import SOLE_GROUNDED_META_KEY
    from hhtools.core.hierarchy import Hierarchy
    from hhtools.core.motion import Motion
    from hhtools.retarget import clip_ground_snap as cgs
    from hhtools.retarget.retarget_result import RetargetedMotion
    from hhtools.retarget.robot_to_robot import _mark_r2r_sole_grounded

    model, q, dof_names = standing_g1
    monkeypatch.setattr(cgs, "frame_min_foot_world_z", lambda *a, **k: None)
    out, delta, measured = cgs.snap_joint_q_clip_floor_with_status(
        model, q, root_coord_count=7, ground_z=0.0,
    )
    assert measured is False
    assert delta == 0.0
    np.testing.assert_allclose(out, q)

    hier = Hierarchy.from_parent_names(["hips"], [None])
    motion = Motion(
        name="unmeasurable",
        hierarchy=hier,
        positions=np.zeros((q.shape[0], 1, 3), dtype=np.float32),
        quaternions=np.tile(np.array([0, 0, 0, 1], dtype=np.float32), (q.shape[0], 1, 1)),
        framerate=50.0,
    )
    ret = RetargetedMotion(
        name="unmeasurable",
        joint_q=out,
        sample_rate=50.0,
        dof_names=dof_names,
        meta={"clip_floor_snap_m": delta, "clip_floor_snap_applied": measured},
    )
    assert not _mark_r2r_sole_grounded(ret, motion).meta.get(SOLE_GROUNDED_META_KEY)


def test_r2r_entry_has_scene_unified_with_unattached_sidecar(
    grounding_robot_pair,
    tmp_path,
) -> None:
    """Agent preview and R2R export agree on has_scene when a sidecar sits in the clip folder."""
    from hhtools.core.hierarchy import Hierarchy
    from hhtools.core.motion import Motion
    from hhtools.io.r2r_export_bundle import r2r_entry_has_scene, write_r2r_export_bundle
    from hhtools.io.robot_csv import load_robot_csv
    from hhtools.io.scene_serialize import serialize_robot_trajectory
    from hhtools.retarget.retarget_result import RetargetedMotion

    _, tgt = grounding_robot_pair
    clip_dir = tmp_path / "sidecar_clip"
    clip_dir.mkdir()
    src_csv = clip_dir / "walk.csv"
    src_csv.write_text("", encoding="utf-8")
    (clip_dir / "object_0_box.csv").write_text(
        "time,pos_x,pos_y,pos_z,quat_x,quat_y,quat_z,quat_w,ext_x,ext_y,ext_z\n"
        "0.0,0.4,0.0,0.2,0.0,0.0,0.0,1.0,0.3,0.3,0.3\n",
        encoding="utf-8",
    )
    hier = Hierarchy.from_parent_names(
        ["hips", "left_ankle", "right_ankle"], [None, "hips", "hips"],
    )
    motion = Motion(
        name="walk",
        hierarchy=hier,
        positions=np.zeros((4, 3, 3), dtype=np.float32),
        quaternions=np.tile(np.array([0, 0, 0, 1], dtype=np.float32), (4, 3, 1)),
        framerate=30.0,
    )
    entry = {
        "source_path": str(src_csv),
        "clip_dir": str(clip_dir),
        "stem": "walk",
        "has_scene": False,
    }
    # Even when ``upload_profile`` is omitted, r2r_entry_has_scene resolves one
    # unified default across web preview, agent preview, and export.
    has_scene = r2r_entry_has_scene(entry, source_motion=motion, stem="walk")
    assert has_scene is True
    assert r2r_entry_has_scene(entry, source_motion=motion, stem="walk", profile="") is True
    assert r2r_entry_has_scene(entry, source_motion=motion, stem="walk", profile="mimic") is True

    dofs = tuple(tgt.dof_names())
    q = np.zeros((4, 7 + len(dofs)), dtype=np.float32)
    q[:, 2] = 0.95
    q[:, 6] = 1.0
    ret = RetargetedMotion(name="walk", joint_q=q, sample_rate=30.0, dof_names=dofs, meta={})
    traj = serialize_robot_trajectory(
        tgt, ret, scaled_preview=None, ground_follow=False, allow_playback_lift=not has_scene,
    )
    viewer_zs = np.array(
        [float(fr["root"][2]) + float(fr["mesh_z_lift"]) for fr in traj["frames"]],
        dtype=np.float64,
    )
    out = write_r2r_export_bundle(
        ret,
        tgt,
        motion,
        scene_scale_ratio=1.1,
        entry=entry,
        out_root=tmp_path / "export_sidecar",
        stem="walk",
        fps=None,
        fmt="csv",
        resample_fn=lambda r, _fps: (r.joint_q, r.sample_rate),
        pack_scene=False,
    )
    exported_zs = load_robot_csv(out / "walk.csv").joint_q[:, 2].astype(np.float64)
    np.testing.assert_allclose(viewer_zs, exported_zs, atol=1e-4)


def test_cross_stature_r2r_terrain_scene_stays_grounded(tmp_path) -> None:
    """Cross-stature R2R through FraxScenePipeline on terrain stays grounded without floating."""
    import dataclasses

    from hhtools.core.scene import TerrainHeightfield
    from hhtools.retarget.clip_ground_snap import _collect_clip_foot_world_zs
    from hhtools.retarget.frax_backend import missing_frax_dependencies
    from hhtools.retarget.robot_to_robot import retarget_robot_to_robot
    from hhtools.robot.standing_height import _trimesh_scene_z_bounds

    if missing_frax_dependencies():
        pytest.skip("frax dependencies not installed")

    src = _build_custom_sole_robot(
        tmp_path / "src", name="r2r_terr_thick_src", stature_scale=1.0, sole_thickness=0.09,
    )
    tgt = _build_custom_sole_robot(
        tmp_path / "tgt", name="r2r_terr_thin_tgt", stature_scale=1.35, sole_thickness=0.03,
    )
    src.apply_configuration(src.zero_configuration())
    src_bounds = _trimesh_scene_z_bounds(src.trimesh_scene(collision=False))
    assert src_bounds is not None

    src_dofs = tuple(src.dof_names())
    src_q = np.zeros((20, 7 + len(src_dofs)), dtype=np.float32)
    src_q[:, 0] = np.linspace(0.0, 0.25, 20)
    src_q[:, 2] = -src_bounds[0]
    src_q[:, 6] = 1.0
    src_q[-1, 2] -= 0.05  # 1 shallow dip

    motion = source_trajectory_to_motion(src, src_q, src_dofs, framerate=50.0)
    hf = np.zeros((21, 21), dtype=np.float32)
    hf[15:, :] = 0.25  # distant step so terrain constraint is active
    terrain = TerrainHeightfield(
        hf=hf,
        hf_maxmin=np.stack([hf, hf], axis=-1),
        min_point=np.array([-1.0, -1.0], dtype=np.float32),
        dx=0.1,
    )
    motion_with_terrain = dataclasses.replace(motion, terrain=terrain)

    calib = {j.name: 0.0 for j in tgt.actuated_joints if j.joint_type != "fixed"}
    ret = retarget_robot_to_robot(
        src,
        tgt,
        calibrated_joint_q=calib,
        source_motion=motion_with_terrain,
        backend="frax",
    )
    assert ret.meta.get("terrain_grounded") is True
    _, solved_sole_zs = _collect_clip_foot_world_zs(tgt, ret.joint_q, upright_only=True)
    assert solved_sole_zs
    assert abs(float(np.median(solved_sole_zs))) < 0.015


def test_h2r_frax_pipeline_invariant_to_initial_robot_pose(grounding_robot_pair) -> None:
    """Restoring robot configuration after clip floor snap preserves H2R downstream invariance."""
    import dataclasses

    from hhtools.core.hierarchy import Hierarchy
    from hhtools.core.motion import Motion
    from hhtools.io.scene_serialize import serialize_robot_trajectory
    from hhtools.retarget.clip_ground_snap import snap_joint_q_clip_floor
    from hhtools.retarget.frax_backend import FraxPipeline, missing_frax_dependencies
    from hhtools.retarget.robot_to_robot import _build_scaler_config
    from hhtools.robot.foot_geometry import snapshot_configuration
    from hhtools.robot.retarget_profile import (
        apply_upper_body_roll_narrowing_post_ik,
        build_feet_stabilizer_config,
        build_pipeline_config_for_preset,
    )

    if missing_frax_dependencies():
        pytest.skip("frax dependencies not installed")

    src, tgt = grounding_robot_pair
    calib = {j.name: 0.0 for j in tgt.actuated_joints if j.joint_type != "fixed"}
    cfg, ref = _build_scaler_config(src, tgt, calib)
    names = list(ref.joint_names)
    hier = Hierarchy.from_parent_names(names, list(ref.parent_names))
    pos = np.broadcast_to(ref.positions[None, :, :], (4, len(names), 3)).copy()
    pos[:, :, 2] -= float(pos[:, :, 2].min())
    quat = np.broadcast_to(ref.quaternions[None, :, :], (4, len(names), 4)).copy()
    motion = Motion(
        name="h2r_pose_inv",
        hierarchy=hier,
        positions=pos,
        quaternions=quat,
        framerate=30.0,
    )
    identity_map = {n: n for n in names}

    def _run_from(init_angle: float, *, post_ik_foot_clamps: bool):
        first = tgt.dof_names()[0]
        pcfg = dataclasses.replace(
            build_pipeline_config_for_preset(tgt.preset, "lafan_bvh", ik_iterations=8),
            post_ik_foot_clamps=post_ik_foot_clamps,
        )
        pipe = FraxPipeline(
            tgt,
            scaler_config=cfg,
            pipeline_config=pcfg,
            feet_stabilizer_config=build_feet_stabilizer_config(
                tgt.preset, "lafan_bvh", model=tgt,
            ),
            human_height=float(ref.height_m),
            source_to_canonical=identity_map,
        )
        tgt.apply_configuration({first: init_angle})
        return pipe.run(motion)

    for clamps in (True, False):
        res_zero = _run_from(0.0, post_ik_foot_clamps=clamps)
        res_bent = _run_from(0.35, post_ik_foot_clamps=clamps)
        np.testing.assert_allclose(res_zero.joint_q, res_bent.joint_q, atol=1e-6)

    # Directly verify downstream H2R steps after snap_joint_q_clip_floor do not
    # implicitly depend on the model being left at zero pose.
    first = tgt.dof_names()[0]
    tgt.apply_configuration({first: 0.0})
    snapped_z, dz_z = snap_joint_q_clip_floor(tgt, res_zero.joint_q, root_coord_count=7)
    narrow_z = apply_upper_body_roll_narrowing_post_ik(
        snapped_z, tgt.dof_names(), tgt.preset, root_coord_count=7, robot_model=tgt,
    )
    traj_z = serialize_robot_trajectory(tgt, res_zero, ground_follow=False)

    tgt.apply_configuration({first: 0.4})
    snapped_b, dz_b = snap_joint_q_clip_floor(tgt, res_zero.joint_q, root_coord_count=7)
    assert snapshot_configuration(tgt)[first] == pytest.approx(0.4)
    narrow_b = apply_upper_body_roll_narrowing_post_ik(
        snapped_b, tgt.dof_names(), tgt.preset, root_coord_count=7, robot_model=tgt,
    )
    traj_b = serialize_robot_trajectory(tgt, res_zero, ground_follow=False)

    assert dz_z == pytest.approx(dz_b, abs=1e-6)
    np.testing.assert_allclose(narrow_z, narrow_b, atol=1e-6)
    np.testing.assert_allclose(
        [fr["root"][2] + fr["mesh_z_lift"] for fr in traj_z["frames"]],
        [fr["root"][2] + fr["mesh_z_lift"] for fr in traj_b["frames"]],
        atol=1e-6,
    )


def test_public_resolve_r2r_scene_scale_and_deprecated_ankle_align(grounding_robot_pair) -> None:
    """Public resolve_r2r_scene_scale and deprecated align_retargeted_ankles_to_scaled_source."""
    from hhtools.core.grounding import resolve_r2r_scene_scale
    from hhtools.core.hierarchy import Hierarchy
    from hhtools.core.motion import Motion
    from hhtools.retarget.retarget_result import RetargetedMotion
    from hhtools.retarget.robot_to_robot import align_retargeted_ankles_to_scaled_source

    assert resolve_r2r_scene_scale(1.2, {"smpl_scale": 1.45}) == pytest.approx(1.45)
    assert resolve_r2r_scene_scale(1.2, {"smpl_scale": "bad"}) == pytest.approx(1.2)
    assert resolve_r2r_scene_scale(1.2, None) == pytest.approx(1.2)

    src, tgt = grounding_robot_pair
    hier = Hierarchy.from_parent_names(
        ["hips", "left_ankle", "right_ankle"], [None, "hips", "hips"],
    )
    pos = np.zeros((2, 3, 3), dtype=np.float32)
    pos[:, 0, 2] = 0.9
    pos[:, 1:, 2] = 0.05
    motion = Motion(
        name="dep",
        hierarchy=hier,
        positions=pos,
        quaternions=np.tile(np.array([0, 0, 0, 1], dtype=np.float32), (2, 3, 1)),
        framerate=30.0,
    )
    dofs = tuple(tgt.dof_names())
    q = np.zeros((2, 7 + len(dofs)), dtype=np.float32)
    q[:, 2] = 0.8
    q[:, 6] = 1.0
    ret = RetargetedMotion(name="dep", joint_q=q, sample_rate=30.0, dof_names=dofs)
    calib = {j.name: 0.0 for j in tgt.actuated_joints if j.joint_type != "fixed"}
    with pytest.warns(DeprecationWarning, match="deprecated"):
        align_retargeted_ankles_to_scaled_source(tgt, src, motion, ret, calib)


def test_flat_r2r_robust_snap_with_sparse_dip_skips_playback_lift_in_viewer_and_export(
    standing_g1,
    tmp_path,
) -> None:
    """Flat R2R with sparse dip + robust snap + sole_grounded keeps z=0 in viewer and export."""
    from hhtools.core.grounding import SOLE_GROUNDED_META_KEY
    from hhtools.io.r2r_export_bundle import write_r2r_export_bundle
    from hhtools.io.robot_csv import load_robot_csv
    from hhtools.io.scene_serialize import serialize_robot_trajectory
    from hhtools.retarget.clip_ground_snap import (
        _collect_clip_foot_world_zs,
        snap_joint_q_clip_floor_with_status,
    )
    from hhtools.retarget.retarget_result import RetargetedMotion
    from hhtools.retarget.robot_to_robot import _mark_r2r_sole_grounded

    model, base_q, dof_names = standing_g1
    # 38 grounded frames on z=0 + 2 shallow dipping frames (-5 cm).
    q = np.repeat(base_q[:1], 40, axis=0)
    q[-2:, 2] -= 0.05

    snapped, delta, measured = snap_joint_q_clip_floor_with_status(
        model, q, root_coord_count=7, ground_z=0.0, robust=True,
    )
    assert measured is True
    assert delta == pytest.approx(0.0, abs=1e-4)

    motion = source_trajectory_to_motion(model, q, dof_names, framerate=50.0)
    ret = _mark_r2r_sole_grounded(
        RetargetedMotion(
            name="flat_sparse_dip",
            joint_q=snapped,
            sample_rate=50.0,
            dof_names=dof_names,
            meta={"clip_floor_snap_m": delta, "clip_floor_snap_applied": measured},
        ),
        motion,
    )
    assert ret.meta.get(SOLE_GROUNDED_META_KEY) is True

    # Viewer serialization with allow_playback_lift=True must STILL skip lift because
    # sole_grounded=True, preserving standing frames at z=0 instead of lifting +5 cm.
    traj = serialize_robot_trajectory(
        model, ret, scaled_preview=None, ground_follow=False, allow_playback_lift=True,
    )
    assert all(abs(float(fr["mesh_z_lift"])) < 1e-6 for fr in traj["frames"])
    viewer_zs = np.array(
        [float(fr["root"][2]) + float(fr["mesh_z_lift"]) for fr in traj["frames"]],
        dtype=np.float64,
    )

    src_csv = tmp_path / "flat_dip.csv"
    src_csv.write_text("", encoding="utf-8")
    out_csv = write_r2r_export_bundle(
        ret,
        model,
        motion,
        scene_scale_ratio=1.0,
        entry={"source_path": str(src_csv)},
        out_root=tmp_path / "export_flat_dip",
        stem="flat_dip",
        fps=None,
        fmt="csv",
        resample_fn=lambda r, _fps: (r.joint_q, r.sample_rate),
    )
    loaded = load_robot_csv(out_csv)
    np.testing.assert_allclose(viewer_zs, loaded.joint_q[:, 2], atol=1e-4)
    _, exported_soles = _collect_clip_foot_world_zs(model, loaded.joint_q, upright_only=True)
    assert float(np.median(exported_soles)) == pytest.approx(0.0, abs=2e-3)
