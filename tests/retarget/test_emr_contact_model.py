"""Focused unit tests for Phase 7A EMR contact mode, contact plan, and flat pipeline wiring."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import pytest

from hhtools.core.hierarchy import Hierarchy
from hhtools.core.motion import Motion
from hhtools.retarget.frax_backend.config import FraxConfig, frax_config_for_preset
from hhtools.retarget.frax_backend.policies import preprocess_policy_for_profile
from hhtools.retarget.frax_backend.stance import (
    SUPPORT_FLAT,
    SUPPORT_HEEL,
    SUPPORT_SWING,
    SUPPORT_TOE,
    SUPPORT_UNKNOWN,
    FootContactResult,
    build_foot_contact_plan,
    detect_foot_contact_modes,
)
from hhtools.retarget.ik_mapping import IKMapping, IKMappingEntry
from hhtools.retarget.ik_pipeline import PipelineConfig, PreparedIKTargets
from hhtools.robot.base import RobotPreset

if TYPE_CHECKING:
    from hhtools.retarget.frax_backend.pipeline import FraxPipeline


def _preset_with_frax(frax_block: dict[str, object]) -> RobotPreset:
    return RobotPreset(
        name="dummy_robot",
        display_name="Dummy Robot",
        root_dir=Path("."),
        urdf_path=None,
        meta={"retarget": {"frax": frax_block}},
    )


def _make_motion(
    bone_names: list[str],
    positions: np.ndarray,
    *,
    fps: float = 30.0,
    name: str = "test_clip",
) -> Motion:
    n_frames, n_bones, _ = positions.shape
    parent_indices = np.array([-1] + [0] * (n_bones - 1), dtype=np.int32)
    parent_names: list[str | None] = [None] + [bone_names[0]] * (n_bones - 1)
    hierarchy = Hierarchy(
        bone_names=bone_names,
        parent_indices=parent_indices,
        parent_names=parent_names,
    )
    quats = np.zeros((n_frames, n_bones, 4), dtype=np.float32)
    quats[..., 3] = 1.0
    return Motion(
        name=name,
        hierarchy=hierarchy,
        positions=positions.astype(np.float32),
        quaternions=quats,
        framerate=fps,
    )


def _make_dummy_pipeline(
    cfg: FraxConfig,
    *,
    is_r2r: bool = False,
    hip_leg_reach: tuple[float | None, float | None] = (0.85, 0.85),
    max_leg_reach: tuple[float | None, float | None] = (0.95, 0.95),
) -> FraxPipeline:
    pytest.importorskip("frax")
    pytest.importorskip("elastiqp")
    from hhtools.retarget.frax_backend.pipeline import FraxPipeline

    pipe = object.__new__(FraxPipeline)
    entries = (
        IKMappingEntry("hips", "pelvis", "pelvis", 0, 0, 5.0, 2.0),
        IKMappingEntry("left_hip", "left_hip_link", "left_hip_link", 1, 1, 2.0, 0.0),
        IKMappingEntry("right_hip", "right_hip_link", "right_hip_link", 2, 2, 2.0, 0.0),
        IKMappingEntry("left_ankle", "left_ankle_link", "left_ankle_link", 3, 3, 4.0, 1.0),
        IKMappingEntry("right_ankle", "right_ankle_link", "right_ankle_link", 4, 4, 4.0, 1.0),
    )
    pipe.ik_mapping = IKMapping(entries=entries)
    pipe.scaler_config = SimpleNamespace(_calibrated_joint_q=None)
    pipe._shoulder_r_body_promotions = {}
    pipe.frax_config = cfg
    pipe._frax_preprocess_policy = preprocess_policy_for_profile(
        cfg.profile,
        is_r2r=is_r2r,
        contact_lock_enabled=bool(cfg.stance_contact),
        arm_frames_enabled=bool(cfg.arm_frames),
    )
    pipe._frax_postprocess_policy = None
    pipe._source_to_canonical_override = None
    pipe._is_r2r = is_r2r
    pipe._max_leg_reach = max_leg_reach
    pipe._hip_leg_reach = hip_leg_reach
    pipe._ankle_target_to_sole_z_by_side = (None, None)
    pipe._sole_radius_by_side = (0.16, 0.16)
    pipe._foot_ground_deficit_m = 0.0
    pipe._endpoint_entries = ()
    pipe.robot = SimpleNamespace(
        preset=RobotPreset(
            name="dummy_robot",
            display_name="Dummy Robot",
            root_dir=Path("."),
            urdf_path=None,
        )
    )
    pipe.config = PipelineConfig()
    pipe._last_stats = {}
    pipe._jax_state = {"device_count": 1}
    pipe.frax_model = SimpleNamespace(
        collision_source="none",
        num_collision_spheres=0,
        floor_sphere_idxs=(),
        num_self_collision_pairs=0,
        proxies=None,
        cache_key=("dummy",),
    )
    return pipe


# ---------------------------------------------------------------------------
# FraxConfig.contact_mode validation & YAML parsing
# ---------------------------------------------------------------------------


def test_contact_mode_defaults_and_direct_emr_use() -> None:
    assert FraxConfig().contact_mode == "off"
    assert FraxConfig.from_profile("legacy").contact_mode == "off"
    assert FraxConfig.from_profile().profile == "emr"
    assert FraxConfig.from_profile().contact_mode == "support"
    assert FraxConfig.from_profile("emr").contact_mode == "support"
    assert FraxConfig.from_profile("emr", contact_mode="off").contact_mode == "off"

    cfg_sup = FraxConfig.from_profile("emr", contact_mode="support")
    cfg_hier = FraxConfig.from_profile("emr", contact_mode="hierarchical")
    assert cfg_sup.contact_mode == "support"
    assert cfg_hier.contact_mode == "hierarchical"

    # Direct FraxConfig(profile="emr", ...) works when required EMR options are explicit,
    # matching existing config semantics while keeping unexpanded profile="emr" rejected.
    direct = FraxConfig(
        profile="emr",
        floor=True,
        floor_mode="points",
        stance_contact=True,
        contact_mode="support",
    )
    assert direct.contact_mode == "support"

    with pytest.raises(ValueError, match="from_profile"):
        FraxConfig(profile="emr", contact_mode="support")

    # No new profiles are added.
    with pytest.raises(ValueError, match="unknown FRAX profile"):
        FraxConfig.from_profile("support")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "overrides",
    [
        {"contact_mode": "invalid"},
        {"contact_mode": True},
        {"profile": "legacy", "contact_mode": "support"},
        {"profile": "emr", "contact_mode": "support", "floor": False},
        {"profile": "emr", "contact_mode": "support", "floor_mode": "spheres"},
        {"profile": "emr", "contact_mode": "support", "stance_contact": False},
        {"profile": "emr", "contact_mode": "hierarchical", "floor": False},
    ],
)
def test_contact_mode_rejects_invalid_and_missing_prerequisites(
    overrides: dict[str, object],
) -> None:
    profile = overrides.get("profile", "emr")
    rest = {k: v for k, v in overrides.items() if k != "profile"}
    with pytest.raises(ValueError):
        FraxConfig.from_profile(profile, **rest)  # type: ignore[arg-type]


def test_contact_mode_yaml_parsing_overrides_and_solver_cache_identity() -> None:
    preset_sup = _preset_with_frax({"profile": "emr", "contact_mode": "Support"})
    cfg_sup = frax_config_for_preset(preset_sup)
    assert cfg_sup.contact_mode == "support"

    cfg_hier = frax_config_for_preset(preset_sup, contact_mode="hierarchical")
    assert cfg_hier.contact_mode == "hierarchical"

    cfg_off = cfg_hier.with_overrides(contact_mode="off")
    assert cfg_off.contact_mode == "off"

    # Explicit contact_mode prevents silently switching back to legacy.
    with pytest.raises(ValueError, match="contact_mode"):
        cfg_sup.with_overrides(profile="legacy")

    # YAML contact_mode without profile resolves under default EMR; legacy + support fails loudly.
    cfg_yaml_default = frax_config_for_preset(_preset_with_frax({"contact_mode": "support"}))
    assert cfg_yaml_default.profile == "emr"
    assert cfg_yaml_default.contact_mode == "support"
    cfg_yaml_off = frax_config_for_preset(_preset_with_frax({"contact_mode": "off"}))
    assert cfg_yaml_off.profile == "emr"
    assert cfg_yaml_off.contact_mode == "off"

    # Invalid YAML values (including booleans) and legacy+support fail loudly.
    with pytest.raises(ValueError, match="contact_mode"):
        frax_config_for_preset(_preset_with_frax({"profile": "emr", "contact_mode": False}))
    with pytest.raises(ValueError, match="contact_mode"):
        frax_config_for_preset(_preset_with_frax({"profile": "emr", "contact_mode": "bad"}))
    with pytest.raises(ValueError, match="contact_mode"):
        frax_config_for_preset(_preset_with_frax({"profile": "legacy", "contact_mode": "support"}))

    # Solver cache identity distinguishes off / support / hierarchical after key normalization.
    def _solver_key(cfg: FraxConfig) -> FraxConfig:
        return replace(
            cfg,
            input_rot_smooth_sigma_s=0.0,
            window_repair=False,
            window_repair_causes="constraint",
            window_repair_detect_mps3=1350.0,
            window_repair_detect_deg_per_s3=270_000.0,
            _explicit_fields=frozenset(),
        )

    assert len({_solver_key(cfg_off), _solver_key(cfg_sup), _solver_key(cfg_hier)}) == 3


# ---------------------------------------------------------------------------
# Vectorized contact plan in stance.py
# ---------------------------------------------------------------------------


def test_contact_plan_derives_swing_heel_flat_toe_and_entry_exit_confidence() -> None:
    fps = 30.0
    n = 36
    ank = np.zeros((n, 2, 3), dtype=np.float64)
    toe = np.zeros((n, 2, 3), dtype=np.float64)
    # Default floor baseline: ankle at z=0.08, toe at z=0.02.
    ank[:, :, 2] = 0.08
    toe[:, :, 2] = 0.02
    toe[:, :, 0] = 0.14

    # Left foot: swing [0..5], heel [6..10], flat [11..20], toe-off [21..25], swing [26..35].
    ank[:6, 0, 2] = 0.22
    toe[:6, 0, 2] = 0.18
    ank[26:, 0, 2] = 0.22
    toe[26:, 0, 2] = 0.18
    # Heel strike: ankle grounded, toe lifted (+0.06 -> +0.03 m above toe baseline).
    toe[6:9, 0, 2] = 0.08
    toe[9:11, 0, 2] = 0.05
    # Toe-off: toe grounded, ankle lifted (+0.03 -> +0.06 m above ankle baseline).
    ank[21:23, 0, 2] = 0.11
    ank[23:26, 0, 2] = 0.15

    # Right foot stays flat throughout so pooled ground baseline stays anchored at 0.08 / 0.02.
    modes = detect_foot_contact_modes(ank, fps=fps, toe_pos=toe, floor_z=0.0)
    plan = build_foot_contact_plan(modes, fps=fps, ankle_pos=ank, toe_pos=toe, floor_z=0.0)

    assert plan.support_mode.shape == (n, 2)
    assert plan.support_mode.dtype == np.int32
    assert plan.normal_confidence.shape == (n, 2)
    assert plan.normal_confidence.dtype == np.float64
    assert plan.has_toe_signal is True

    # Swing is strictly preserved with zero confidence.
    swing_l = ~modes.any_contact[:, 0]
    assert np.all(plan.support_mode[swing_l, 0] == SUPPORT_SWING)
    assert np.all(plan.normal_confidence[swing_l, 0] == 0.0)

    # Distinct gait phases on the left foot while right foot remains flat (double support).
    assert np.all(plan.support_mode[6:11, 0] == SUPPORT_HEEL)
    assert np.all(plan.support_mode[11:21, 0] == SUPPORT_FLAT)
    assert np.all(plan.support_mode[21:26, 0] == SUPPORT_TOE)
    assert np.all(plan.support_mode[:, 1] == SUPPORT_FLAT)
    assert np.allclose(plan.normal_confidence[:, 1], 1.0)

    # Continuous entry and exit confidence ramps on left foot.
    assert 0.0 < plan.normal_confidence[6, 0] < plan.normal_confidence[7, 0] <= 1.0
    assert np.allclose(plan.normal_confidence[12:20, 0], 1.0)
    assert 1.0 >= plan.normal_confidence[24, 0] > plan.normal_confidence[25, 0] > 0.0

    # Exact mode/confidence consistency across all frames and feet.
    assert np.array_equal(plan.support_mode == SUPPORT_SWING, plan.normal_confidence == 0.0)
    assert np.all((plan.normal_confidence >= 0.0) & (plan.normal_confidence <= 1.0))


def test_contact_plan_ankle_only_mask_only_and_edge_cases() -> None:
    fps = 30.0
    n = 12
    ank = np.zeros((n, 2, 3), dtype=np.float64)
    ank[:, :, 2] = 0.08
    ank[:4, 0, 2] = 0.25  # left swing

    modes = detect_foot_contact_modes(ank, fps=fps, toe_pos=None, floor_z=0.0)
    plan = build_foot_contact_plan(modes, fps=fps, ankle_pos=ank, toe_pos=None, floor_z=0.0)

    # Ankle-only fallback must use conservative UNKNOWN, never FLAT.
    assert plan.has_toe_signal is False
    assert plan.toe_contact is None
    assert np.all(plan.support_mode[:4, 0] == SUPPORT_SWING)
    assert np.all(plan.support_mode[4:, 0] == SUPPORT_UNKNOWN)
    assert np.all(plan.support_mode[:, 1] == SUPPORT_UNKNOWN)
    assert not np.any(plan.support_mode == SUPPORT_FLAT)
    assert np.allclose(plan.normal_confidence[:, 1], 1.0)

    # Mask-only call classifies all five codes cleanly.
    mask_contacts = FootContactResult(
        any_contact=np.array(
            [
                [False, True],
                [True, True],
                [True, True],
                [True, True],
                [True, False],
            ],
            dtype=bool,
        ),
        ankle_contact=np.array(
            [
                [False, True],
                [True, True],
                [True, False],
                [False, False],
                [False, False],
            ],
            dtype=bool,
        ),
        toe_contact=np.array(
            [
                [False, False],
                [False, True],
                [True, True],
                [True, False],
                [False, False],
            ],
            dtype=bool,
        ),
    )
    mask_plan = build_foot_contact_plan(mask_contacts, fps=fps, fade_s=0.0)
    expected_modes = np.array(
        [
            [SUPPORT_SWING, SUPPORT_HEEL],
            [SUPPORT_HEEL, SUPPORT_FLAT],
            [SUPPORT_FLAT, SUPPORT_TOE],
            [SUPPORT_TOE, SUPPORT_UNKNOWN],
            [SUPPORT_UNKNOWN, SUPPORT_SWING],
        ],
        dtype=np.int32,
    )
    assert np.array_equal(mask_plan.support_mode, expected_modes)
    assert np.array_equal(mask_plan.normal_confidence, mask_contacts.any_contact.astype(np.float64))

    # Partial NaN in toe_pos degrades only that frame to UNKNOWN without NaN outputs.
    toe_nan = ank.copy()
    toe_nan[:, :, 2] = 0.02
    toe_nan[6, 1, :] = np.nan
    full_modes = FootContactResult(
        any_contact=np.ones((n, 2), dtype=bool),
        ankle_contact=np.ones((n, 2), dtype=bool),
        toe_contact=np.ones((n, 2), dtype=bool),
    )
    nan_plan = build_foot_contact_plan(full_modes, fps=fps, ankle_pos=ank, toe_pos=toe_nan)
    assert nan_plan.support_mode[6, 1] == SUPPORT_UNKNOWN
    assert np.all(np.isfinite(nan_plan.normal_confidence))

    # Single-frame and empty inputs.
    one_modes = FootContactResult(
        any_contact=np.array([[True, False]]),
        ankle_contact=np.array([[True, False]]),
        toe_contact=np.array([[True, False]]),
    )
    one_plan = build_foot_contact_plan(one_modes, fps=fps)
    assert np.array_equal(
        one_plan.support_mode, np.array([[SUPPORT_FLAT, SUPPORT_SWING]], np.int32)
    )
    assert np.allclose(one_plan.normal_confidence, np.array([[1.0, 0.0]]))

    empty_modes = FootContactResult(
        any_contact=np.zeros((0, 2), dtype=bool),
        ankle_contact=np.zeros((0, 2), dtype=bool),
        toe_contact=None,
    )
    empty_plan = build_foot_contact_plan(empty_modes, fps=fps)
    assert empty_plan.support_mode.shape == (0, 2)
    assert empty_plan.support_mode.dtype == np.int32
    assert empty_plan.normal_confidence.shape == (0, 2)


@pytest.mark.parametrize("fps", [30.0, 120.0])
@pytest.mark.parametrize("hop_height_m", [0.055, 0.032])
def test_contact_plan_avoids_latching_vertical_jumps(fps: float, hop_height_m: float) -> None:
    g = 9.81
    v0 = math.sqrt(2.0 * g * hop_height_m)
    flight_s = 2.0 * v0 / g
    t_takeoff = 0.5
    total_s = 1.4
    n = int(round(total_s * fps))
    t = np.arange(n, dtype=np.float64) / fps

    tau = t - t_takeoff
    hop_z = np.where(
        (tau > 0.0) & (tau < flight_s), np.maximum(0.0, v0 * tau - 0.5 * g * tau**2), 0.0
    )

    ank = np.zeros((n, 2, 3), dtype=np.float64)
    toe = np.zeros((n, 2, 3), dtype=np.float64)
    ank[:, :, 2] = 0.08 + hop_z[:, None]
    toe[:, :, 2] = 0.02 + hop_z[:, None]
    toe[:, :, 0] = 0.14

    # Purely vertical hop has v_xy == 0 and peak < exit_height (0.07 m), so baseline
    # horizontal hysteresis stays latched True across the apex.
    modes = detect_foot_contact_modes(ank, fps=fps, toe_pos=toe, floor_z=0.0)
    apex_idx = int(np.argmax(hop_z))
    assert bool(modes.any_contact[apex_idx, 0]) is True

    plan = build_foot_contact_plan(modes, fps=fps, ankle_pos=ank, toe_pos=toe, floor_z=0.0)
    assert plan.support_mode[apex_idx, 0] == SUPPORT_SWING
    assert plan.normal_confidence[apex_idx, 0] == 0.0
    # Grounded pre-takeoff and post-landing segments stay FLAT with full interior confidence.
    assert plan.support_mode[2, 0] == SUPPORT_FLAT
    assert plan.support_mode[-3, 0] == SUPPORT_FLAT
    assert plan.normal_confidence[2, 0] == pytest.approx(1.0)
    assert plan.normal_confidence[-3, 0] == pytest.approx(1.0)

    # Ankle-only vertical jump must also avoid latching.
    modes_ank = detect_foot_contact_modes(ank, fps=fps, toe_pos=None, floor_z=0.0)
    plan_ank = build_foot_contact_plan(modes_ank, fps=fps, ankle_pos=ank, toe_pos=None, floor_z=0.0)
    assert plan_ank.support_mode[apex_idx, 0] == SUPPORT_SWING
    assert plan_ank.normal_confidence[apex_idx, 0] == 0.0
    assert plan_ank.support_mode[2, 0] == SUPPORT_UNKNOWN

    # Small vertical jitter (+/- 2 mm) on flat ground must not trigger false dropouts.
    rng_sign = np.where((np.arange(n) % 2) == 0, 1.0, -1.0)
    ank_jit = np.zeros((n, 2, 3), dtype=np.float64)
    toe_jit = np.zeros((n, 2, 3), dtype=np.float64)
    ank_jit[:, :, 2] = 0.08 + 0.002 * rng_sign[:, None]
    toe_jit[:, :, 2] = 0.02 + 0.002 * rng_sign[:, None]
    toe_jit[:, :, 0] = 0.14
    modes_jit = detect_foot_contact_modes(ank_jit, fps=fps, toe_pos=toe_jit, floor_z=0.0)
    plan_jit = build_foot_contact_plan(
        modes_jit, fps=fps, ankle_pos=ank_jit, toe_pos=toe_jit, floor_z=0.0
    )
    assert np.all(plan_jit.support_mode == SUPPORT_FLAT)
    assert np.allclose(plan_jit.normal_confidence, 1.0)


# ---------------------------------------------------------------------------
# Flat pipeline._clip_job & summary integration
# ---------------------------------------------------------------------------


def test_pipeline_clip_job_decouples_plant_w_from_reach_and_preserves_off_path() -> None:
    n_real = 16
    n_init = 2
    n_stab = 3
    n_total = n_init + n_real + n_stab
    fps = 30.0

    # Source motion: static flat standing on both feet.
    src_bones = ["hips", "left_ankle", "right_ankle", "left_foot", "right_foot"]
    src_pos = np.zeros((n_real, len(src_bones), 3), dtype=np.float64)
    src_pos[:, 0] = (0.0, 0.0, 0.90)
    src_pos[:, 1] = (0.0, 0.10, 0.08)
    src_pos[:, 2] = (0.0, -0.10, 0.08)
    src_pos[:, 3] = (0.14, 0.10, 0.02)
    src_pos[:, 4] = (0.14, -0.10, 0.02)
    motion = _make_motion(src_bones, src_pos, fps=fps)

    # Left ankle at 1.35 m exceeds 0.85 m reach. The right ankle is in reach at 0.62 m.
    ik_targets = np.zeros((n_total, 5, 7), dtype=np.float64)
    ik_targets[..., 6] = 1.0
    ik_targets[:, 0, :3] = (0.0, 0.0, 0.75)
    ik_targets[:, 1, :3] = (0.0, 0.10, 0.70)
    ik_targets[:, 2, :3] = (0.0, -0.10, 0.70)
    ik_targets[:, 3, :3] = (-1.20, 0.10, 0.08)
    ik_targets[:, 4, :3] = (0.0, -0.10, 0.08)
    prepared = PreparedIKTargets(
        ik_targets=ik_targets,
        solved_target_positions=ik_targets[n_init : n_init + n_real, :, :3].astype(np.float32),
        source_root_quat=None,
        hand_ground_drop=None,
        n_init=n_init,
        n_stab=n_stab,
        position_only=False,
        scaler=SimpleNamespace(),  # type: ignore[arg-type]
    )

    pipe_off = _make_dummy_pipeline(FraxConfig.from_profile("emr", contact_mode="off"))
    job_off = pipe_off._clip_job(motion, prepared, "bvh")
    assert "support_mode" not in job_off.frames
    assert np.array_equal(job_off.frames["plant_w"], job_off.frames["contact_w"])
    assert np.allclose(job_off.frames["contact_w"][:, 0], 0.0)
    assert np.allclose(job_off.frames["contact_w"][:, 1], 1.0)
    assert pipe_off.frax_summary()["contact_mode"] == "off"

    for mode_name in ("support", "hierarchical"):
        pipe = _make_dummy_pipeline(FraxConfig.from_profile("emr", contact_mode=mode_name))
        job = pipe._clip_job(motion, prepared, "bvh")

        assert pipe.frax_summary()["contact_mode"] == mode_name
        assert job.frames["support_mode"].shape == (n_total, 2)
        assert job.frames["support_mode"].dtype == np.int32
        assert job.frames["plant_w"].shape == (n_total, 2)
        assert job.frames["plant_w"].dtype == np.float64

        # Mode and plant weight stay active on the over-stretched left foot.
        assert np.all(job.frames["support_mode"] == SUPPORT_FLAT)
        assert np.allclose(job.frames["plant_w"], 1.0)

        # contact_w preserves existing XY semantics including leg-reach attenuation.
        assert np.array_equal(job.frames["contact_w"], job_off.frames["contact_w"])
        assert np.allclose(job.frames["contact_w"][:, 0], 0.0)
        assert np.allclose(job.frames["contact_w"][:, 1], 1.0)

        # With the same horizontal anchor, only truly excessive height releases
        # both contact directions. Neither the other foot nor the input is changed.
        high_targets = ik_targets.copy()
        high_targets[:, 1, 2] = 1.10
        high = pipe._clip_job(motion, replace(prepared, ik_targets=high_targets), "bvh")
        for key in ("plant_w", "support_tangent_w"):
            np.testing.assert_allclose(high.frames[key][:, 0], 0.0)
            np.testing.assert_allclose(high.frames[key][:, 1], 1.0)

    # R2R / ankle-only fallback codes stance as SUPPORT_UNKNOWN and pads edges.
    pipe_r2r = _make_dummy_pipeline(
        FraxConfig.from_profile("emr", contact_mode="support"), is_r2r=True
    )
    job_r2r = pipe_r2r._clip_job(motion, prepared, "npz")
    assert np.all(job_r2r.frames["support_mode"] == SUPPORT_UNKNOWN)
    assert np.allclose(job_r2r.frames["plant_w"], 1.0)


def test_pipeline_clip_job_handles_padding_and_missing_source_ankles() -> None:
    n_real = 12
    n_init = 2
    n_stab = 3
    n_total = n_init + n_real + n_stab
    fps = 30.0

    # Check distinct padded boundaries from swing through landing to toe-off.
    src_bones = ["hips", "left_ankle", "right_ankle", "left_foot", "right_foot"]
    src_pos = np.zeros((n_real, len(src_bones), 3), dtype=np.float64)
    src_pos[:, 0] = (0.0, 0.0, 0.90)
    src_pos[:, 1] = (0.0, 0.10, 0.08)
    src_pos[:, 2] = (0.0, -0.10, 0.08)
    src_pos[:, 3] = (0.14, 0.10, 0.02)
    src_pos[:, 4] = (0.14, -0.10, 0.02)
    src_pos[:4, 1, 2] = 0.25  # left swing at clip start
    src_pos[:4, 3, 2] = 0.20
    src_pos[8:, 1, 2] = 0.15  # left toe-off at clip end
    motion = _make_motion(src_bones, src_pos, fps=fps)

    ik_targets = np.zeros((n_total, 5, 7), dtype=np.float64)
    ik_targets[..., 6] = 1.0
    ik_targets[:, 0, :3] = (0.0, 0.0, 0.75)
    ik_targets[:, 1, :3] = (0.0, 0.10, 0.70)
    ik_targets[:, 2, :3] = (0.0, -0.10, 0.70)
    ik_targets[:, 3, :3] = (0.0, 0.10, 0.08)
    ik_targets[:, 4, :3] = (0.0, -0.10, 0.08)
    prepared = PreparedIKTargets(
        ik_targets=ik_targets,
        solved_target_positions=ik_targets[n_init : n_init + n_real, :, :3].astype(np.float32),
        source_root_quat=None,
        hand_ground_drop=None,
        n_init=n_init,
        n_stab=n_stab,
        position_only=False,
        scaler=SimpleNamespace(),  # type: ignore[arg-type]
    )

    pipe = _make_dummy_pipeline(FraxConfig.from_profile("emr", contact_mode="support"))
    job = pipe._clip_job(motion, prepared, "bvh")
    sm = job.frames["support_mode"]
    pw = job.frames["plant_w"]
    assert np.all(sm[:n_init] == sm[n_init : n_init + 1])
    assert np.all(sm[n_init + n_real :] == sm[n_init + n_real - 1 : n_init + n_real])
    assert np.allclose(pw[:n_init], pw[n_init : n_init + 1])
    assert np.allclose(pw[n_init + n_real :], pw[n_init + n_real - 1 : n_init + n_real])
    assert sm[0, 0] == SUPPORT_SWING
    assert sm[-1, 0] == SUPPORT_TOE

    # Missing source ankle bones yield all-swing int32 and zero float64 weights.
    missing_motion = _make_motion(
        ["hips", "chest"],
        np.zeros((n_real, 2, 3), dtype=np.float64),
        fps=fps,
    )
    job_missing = pipe._clip_job(missing_motion, prepared, "bvh")
    assert job_missing.frames["support_mode"].shape == (n_total, 2)
    assert job_missing.frames["support_mode"].dtype == np.int32
    assert np.all(job_missing.frames["support_mode"] == SUPPORT_SWING)
    assert np.all(job_missing.frames["plant_w"] == 0.0)
    assert np.all(job_missing.frames["contact_w"] == 0.0)


@pytest.mark.parametrize(
    ("floor_declared", "height", "grounded"),
    [(True, 0.09, True), (False, 0.09, False), (True, 0.21, False)],
)
def test_r2r_sliding_sole_can_set_floor_without_locking_xy(
    floor_declared: bool, height: float, grounded: bool
) -> None:
    from hhtools.core.grounding import R2R_SOURCE_SOLE_THICKNESS_META_KEY, SOURCE_FLOOR_META_KEY

    pipe = _make_dummy_pipeline(FraxConfig.from_profile(), is_r2r=True)
    pipe._ankle_target_to_sole_z_by_side = (0.03, 0.03)
    positions = np.zeros((12, 3, 3))
    positions[..., 0] = np.arange(12)[:, None] * 0.02
    positions[:, 0, 2] = 0.9
    positions[:, 1:, 2] = height
    # A single low outlier cannot establish a ground plane on its own.
    positions[-1, 1:, 2] = 0.09
    motion = _make_motion(["hips", "left_ankle", "right_ankle"], positions)
    motion.meta[R2R_SOURCE_SOLE_THICKNESS_META_KEY] = 0.09
    if floor_declared:
        motion.meta[SOURCE_FLOOR_META_KEY] = 0.0

    targets = np.zeros((12, 5, 7))
    targets[..., 6] = 1.0
    targets[:, 3:, :3] = positions[:, 1:]
    prepared = PreparedIKTargets(
        ik_targets=targets,
        solved_target_positions=targets[..., :3].astype(np.float32),
        source_root_quat=None,
        hand_ground_drop=None,
        n_init=0,
        n_stab=0,
        position_only=False,
        scaler=SimpleNamespace(),  # type: ignore[arg-type]
    )
    job = pipe._clip_job(motion, prepared, "csv")
    assert job.has_credible_foot_stance is grounded
    assert np.all(job.frames["support_mode"] == SUPPORT_SWING)
    assert not np.any(job.frames["contact_w"])
    assert not np.any(job.frames["plant_w"])
