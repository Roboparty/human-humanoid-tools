# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for FRAX/EMR preprocess/postprocess policies and profile precedence."""

from __future__ import annotations

import numpy as np
import pytest

from hhtools.retarget.frax_backend.policies import (
    PostprocessPolicy,
    PreprocessPolicy,
    postprocess_policy_for_profile,
    preprocess_policy_for_profile,
    resolve_profile_settings,
)
from hhtools.retarget.ik_pipeline import IKPipelineBase


def test_profile_precedence_cli_over_yaml_over_profile_over_legacy():
    # Default -> legacy expansion.
    profile, vals = resolve_profile_settings()
    assert profile == "legacy"
    assert vals["floor_mode"] == "spheres"
    assert vals["self_collision_mode"] == "spheres"
    assert vals["self_collision_rows"] == 64

    # Profile="emr" in yaml expands EMR defaults, while explicit yaml key overrides it.
    profile, vals = resolve_profile_settings(
        yaml_block={"profile": "emr", "self_collision_rows": 40},
    )
    assert profile == "emr"
    assert vals["floor_mode"] == "points"
    assert vals["self_collision_mode"] == "capsules"
    assert vals["self_collision_rows"] == 40
    assert vals["cbf_gain_dt_cap"] == pytest.approx(0.8)

    # CLI/API overrides win over both yaml and profile.
    profile, vals = resolve_profile_settings(
        yaml_block={"profile": "legacy", "self_collision_rows": 32, "floor_margin": 0.002},
        overrides={"profile": "emr", "self_collision_rows": 56},
    )
    assert profile == "emr"
    assert vals["floor_mode"] == "points"
    assert vals["self_collision_rows"] == 56
    assert vals["floor_margin"] == pytest.approx(0.002)

    # None values in yaml_block fall back cleanly instead of clobbering profile presets.
    profile, vals = resolve_profile_settings(
        yaml_block={"profile": None, "floor_mode": None, "midpoint_weight": None},
        overrides={"profile": "emr"},
    )
    assert profile == "emr"
    assert vals["floor_mode"] == "points"
    assert vals["midpoint_weight"] is None

    profile_def, vals_def = resolve_profile_settings(yaml_block={"profile": None})
    assert profile_def == "legacy"
    assert vals_def["floor_mode"] == "spheres"

    with pytest.raises(ValueError, match="unknown FRAX profile"):
        resolve_profile_settings(overrides={"profile": "nonexistent"})


def test_preprocess_and_postprocess_policy_factories():
    pre_leg = preprocess_policy_for_profile("legacy", arm_frames_enabled=True)
    assert pre_leg == PreprocessPolicy(
        enable_feet_stabilizer=True,
        enable_arm_frames=False,
        enable_stance_target_lock=False,
    )

    pre_emr_h2r = preprocess_policy_for_profile(
        "emr", is_r2r=False, contact_lock_enabled=True, arm_frames_enabled=True
    )
    assert pre_emr_h2r.enable_feet_stabilizer is False
    assert pre_emr_h2r.enable_arm_frames is True
    assert pre_emr_h2r.enable_stance_target_lock is True

    # R2R must keep arm_frames OFF (robot source already has 1-DoF hinge elbows).
    pre_emr_r2r = preprocess_policy_for_profile(
        "emr", is_r2r=True, contact_lock_enabled=True, arm_frames_enabled=True
    )
    assert pre_emr_r2r.enable_arm_frames is False

    post_leg = postprocess_policy_for_profile("legacy")
    assert post_leg == PostprocessPolicy()

    post_emr = postprocess_policy_for_profile("emr")
    assert post_emr.enable_per_frame_foot_height_clamp is False
    assert post_emr.enable_per_frame_foot_lateral_clamp is False
    assert post_emr.enable_post_ik_roll_narrowing is False
    # Constant whole-clip rigid transforms remain enabled.
    assert post_emr.enable_root_heading_align is True
    assert post_emr.enable_clip_floor_snap is True


def test_ik_pipeline_base_hooks_default_noop_and_respect_policy(tmp_path, monkeypatch):
    """IKPipelineBase default hooks are no-ops; EMR policy skips per-frame edits."""
    calls: list[str] = []

    def _fake_roll_narrow(q, *args, **kwargs):
        calls.append("roll_narrow")
        return q

    monkeypatch.setattr(
        "hhtools.robot.retarget_profile.apply_upper_body_roll_narrowing_post_ik",
        _fake_roll_narrow,
    )

    class _DummyClamper:
        def apply(self, dof):
            calls.append("clamp")
            return dof

    class _DummyRobot:
        preset = type(
            "P",
            (),
            {"name": "dummy", "ik_map": {}, "retarget": {}, "root_dir": tmp_path},
        )()

        def dof_names(self):
            return ("j0",)

    class _DummyPipe(IKPipelineBase):
        _root_coord_count = 7
        _joint_coord_count = 8
        _ik_body_labels = ["pelvis"]
        _used_mjcf = False

        def __init__(self, policy: PostprocessPolicy | None):
            self._policy = policy
            self._ndof_actuated = 1
            self.robot = _DummyRobot()
            self.clamper = _DummyClamper()
            self.config = type(
                "C",
                (),
                {
                    "max_joint_velocity": 0.0,
                    "post_ik_foot_clamps": True,
                    "clip_floor_snap": False,
                    "clip_floor_snap_robust": False,
                },
            )()

        def _postprocess_policy(self):
            return self._policy

        def _align_root_to_source_heading(self, q):
            calls.append("heading")
            return q

        def _rescale_root_displacement(self, q):
            return q

        def _clamp_solved_foot_heights(self, q):
            calls.append("foot_height")
            return q

        def _clamp_solved_foot_lateral(self, q):
            calls.append("foot_lateral")
            return q

        def _result_meta(self, **kwargs):
            return dict(kwargs)

        def _ik_target_trace(self, pos):
            return None

    raw_q = np.array([[0, 0, 1, 0, 0, 0, 1, 0.2]], dtype=np.float32)
    motion = type("M", (), {"name": "c", "framerate": 30.0})()
    prep = type(
        "Prep",
        (),
        {
            "n_init": 0,
            "n_stab": 0,
            "solved_target_positions": np.zeros((1, 1, 3), dtype=np.float32),
        },
    )()

    # Default None policy executes full legacy chain.
    calls.clear()
    res_none = _DummyPipe(None)._finalize_solved_joint_q(raw_q.copy(), motion, prep)
    assert calls == ["clamp", "heading", "foot_height", "foot_lateral", "roll_narrow"]

    # Explicit legacy PostprocessPolicy produces bit-identical output & calls.
    calls.clear()
    res_leg = _DummyPipe(PostprocessPolicy())._finalize_solved_joint_q(raw_q.copy(), motion, prep)
    assert calls == ["clamp", "heading", "foot_height", "foot_lateral", "roll_narrow"]
    assert np.array_equal(res_none.joint_q, res_leg.joint_q)

    # EMR PostprocessPolicy skips per-frame clamps/narrowing while keeping heading + limit clamp.
    calls.clear()
    _DummyPipe(postprocess_policy_for_profile("emr"))._finalize_solved_joint_q(
        raw_q.copy(), motion, prep
    )
    assert calls == ["clamp", "heading"]


def test_phase2_frax_config_profile_expansion_and_validation(tmp_path):
    import yaml

    from hhtools.retarget.frax_backend.config import FraxConfig, frax_config_for_preset
    from hhtools.robot.base import RobotPreset

    leg = FraxConfig()
    assert leg.profile == "legacy"
    assert leg.steps_per_frame == 1
    assert leg.arm_frames is False
    assert leg.stance_contact is False
    assert leg.no_slip_weight == 0.0
    assert leg.plant_weight == 0.0
    assert leg.root_smooth_weight == 0.0
    assert leg.sca_smooth_weight == 0.0
    assert leg.scale_normalize_weights is False

    emr = FraxConfig.from_profile("emr")
    assert emr.profile == "emr"
    assert emr.steps_per_frame == 2
    assert emr.arm_frames is True
    assert emr.stance_contact is True
    assert emr.no_slip_weight > 0.0
    assert emr.plant_weight > 0.0
    assert emr.root_smooth_weight > 0.0
    assert emr.sca_smooth_weight > 0.0
    assert emr.scale_normalize_weights is True

    # Switching back to legacy resets Phase 2 keys as well.
    back = emr.with_overrides(profile="legacy")
    assert back == leg

    # Strict validation rejects bad Phase 2 scalars/booleans.
    with pytest.raises(ValueError, match="steps_per_frame"):
        FraxConfig(steps_per_frame=0)
    with pytest.raises(ValueError, match="steps_per_frame"):
        FraxConfig(steps_per_frame=True)
    with pytest.raises(ValueError, match="sca_decay"):
        FraxConfig(sca_decay=1.0)
    with pytest.raises(ValueError, match="no_slip_weight"):
        FraxConfig(no_slip_weight=-0.1)

    # robot.yaml retarget.frax precedence: overrides > yaml > profile > legacy.
    yaml_path = tmp_path / "robot.yaml"
    yaml_path.write_text(
        yaml.safe_dump(
            {
                "retarget": {
                    "frax": {
                        "profile": "emr",
                        "steps_per_frame": 3,
                        "no_slip_weight": 1.2,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    preset = RobotPreset(
        name="dummy",
        display_name="Dummy",
        root_dir=tmp_path,
        urdf_path=None,
        meta={"yaml_path": str(yaml_path)},
    )
    cfg_yaml = frax_config_for_preset(preset)
    assert cfg_yaml.steps_per_frame == 3
    assert cfg_yaml.no_slip_weight == pytest.approx(1.2)
    assert cfg_yaml.arm_frames is True

    cfg_cli = frax_config_for_preset(preset, steps_per_frame=1, arm_frames=False)
    assert cfg_cli.steps_per_frame == 1
    assert cfg_cli.arm_frames is False
    assert cfg_cli.no_slip_weight == pytest.approx(1.2)

    # Opus P2-7: with_overrides(profile=...) preserves yaml-explicit keys!
    yaml_path.write_text(
        yaml.safe_dump(
            {
                "retarget": {
                    "frax": {
                        "profile": "legacy",
                        "self_collision_rows": 36,
                        "floor_margin": 0.003,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    cfg_leg_yaml = frax_config_for_preset(preset)
    assert cfg_leg_yaml.profile == "legacy"
    assert cfg_leg_yaml.self_collision_rows == 36
    cfg_upgraded = cfg_leg_yaml.with_overrides(profile="emr")
    assert cfg_upgraded.profile == "emr"
    assert cfg_upgraded.floor_mode == "points"
    assert cfg_upgraded.self_collision_rows == 36  # preserved from yaml!
    assert cfg_upgraded.floor_margin == pytest.approx(0.003)

    # Astra P2-config: reject non-integral counts, non-boolean flags, and string floats!
    with pytest.raises(ValueError, match="steps_per_frame"):
        FraxConfig.from_profile("emr", steps_per_frame=1.9)
    with pytest.raises(ValueError, match="stance_contact"):
        FraxConfig.from_profile("emr", stance_contact="false")
    with pytest.raises(ValueError, match="accel_weight"):
        FraxConfig.from_profile("emr", accel_weight="0.12")
    with pytest.raises(ValueError, match="regularization"):
        FraxConfig(regularization=True)
    with pytest.raises(ValueError, match="floor"):
        FraxConfig(floor=1)

    # Normalized numeric storage & direct-constructor provenance (Astra R2/R3 P2).
    import pickle

    cfg_int_w = FraxConfig.from_profile("emr", accel_weight=1)
    assert isinstance(cfg_int_w.accel_weight, float) and cfg_int_w.accel_weight == 1.0
    cfg_np = FraxConfig(steps_per_frame=np.int64(2), accel_weight=np.float32(0.25))
    assert type(cfg_np.steps_per_frame) is int and cfg_np.steps_per_frame == 2
    assert type(cfg_np.accel_weight) is float and cfg_np.accel_weight == pytest.approx(0.25)
    cfg_direct = FraxConfig(steps_per_frame=4).with_overrides(profile="emr")
    assert cfg_direct.profile == "emr"
    assert cfg_direct.steps_per_frame == 4
    assert cfg_direct.floor_mode == "points"
    # Explicitly passing legacy-default values to direct constructor MUST survive profile expansion!
    cfg_def_k = FraxConfig(steps_per_frame=1).with_overrides(profile="emr")
    assert cfg_def_k.steps_per_frame == 1
    assert cfg_def_k.floor_mode == "points"
    cfg_def_arm = FraxConfig(arm_frames=False).with_overrides(profile="emr")
    assert cfg_def_arm.arm_frames is False
    assert cfg_def_arm.stance_contact is True
    # Pickle round-trip preserves exact equality and leaves no stray transient attributes.
    emr_rt = pickle.loads(pickle.dumps(FraxConfig.from_profile("emr")))
    assert emr_rt == FraxConfig.from_profile("emr")
    assert not hasattr(emr_rt, "_pending_explicit")

    yaml_path.write_text(
        yaml.safe_dump({"retarget": {"frax": {"steps_per_frame": 1.9}}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="steps_per_frame"):
        frax_config_for_preset(preset)
