# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""Preprocess/postprocess policies and profile precedence resolution for FRAX/EMR.

Design rules:

* ``profile`` (``"legacy"`` | ``"emr"``) is a thin preset expansion into
  explicit scalar/enum switches — never an opaque branch scattered through
  solvers.
* Strict override precedence:
  ``CLI / explicit overrides > robot.yaml (retarget.frax) > profile preset > legacy defaults``.
* :class:`PreprocessPolicy` and :class:`PostprocessPolicy` are injected into
  :class:`~hhtools.retarget.ik_pipeline.IKPipelineBase` via lightweight hooks so
  the Newton and Interaction-Mesh pipelines stay bit-for-bit untouched.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any, Literal

__all__ = [
    "FraxProfileName",
    "PostprocessPolicy",
    "PreprocessPolicy",
    "PROFILE_EXPANSIONS",
    "postprocess_policy_for_profile",
    "preprocess_policy_for_profile",
    "resolve_profile_settings",
]

FraxProfileName = Literal["legacy", "emr"]

# Applied only after the effective support mode is known. Keep explicit zeros
# and disabled switches from robot presets and per-request overrides.
FLAT_SUPPORT_DEFAULTS: dict[str, Any] = {
    "window_repair": True,
    "window_repair_weak_support": True,
    "window_repair_lazy_qp": True,
    "window_repair_ankle_jerk_weight": 12.0,
    "support_liftoff_velocity_weight": 4.0,
    "flat_shank_axis_blend": 0.5,
}

#: Explicit expansion of each named FRAX profile into concrete FraxConfig fields.
#: Includes Phase 1 geometry/collision switches, Phase 2 multi-step,
#: stance no-slip, arm frames, and SCA-local smoothing switches, and
#: Phase 8 default EMR foot-support contact mode.
PROFILE_EXPANSIONS: dict[str, dict[str, Any]] = {
    "legacy": {
        "floor_mode": "spheres",
        "floor_body_points": False,
        "floor_body_rows_per_link": 4,
        "self_collision_mode": "spheres",
        "self_collision_margin": 0.0,
        "self_collision_zero_pose_clearance": False,
        "self_collision_rows": 64,
        "cbf_gain_dt_cap": 1.0,
        "steps_per_frame": 1,
        "arm_frames": False,
        "stance_contact": False,
        "contact_mode": "off",
        "contact_speed_fade_mps": 0.0,
        "contact_speed_thresh_mps": 0.25,
        "self_collision_correction_steps": 0,
        "self_collision_correction_tol": 0.0005,
        "no_slip_weight": 0.0,
        "plant_weight": 0.0,
        "root_smooth_weight": 0.0,
        "sca_smooth_weight": 0.0,
        "accel_weight": 0.0,
        "sca_decay": 0.85,
        "scale_normalize_weights": False,
        "input_rot_smooth_sigma_s": 0.0,
        "promote_shoulder_r_body": False,
        "topology_joint_damping": False,
        "fast_qp": False,
        "packed_tape": False,
    },
    "emr": {
        "floor_mode": "points",
        "floor_body_points": True,
        "floor_body_rows_per_link": 4,
        "self_collision_mode": "capsules",
        "self_collision_margin": 0.002,
        "self_collision_zero_pose_clearance": True,
        "self_collision_rows": 48,
        "cbf_gain_dt_cap": 0.8,
        "steps_per_frame": 2,
        "arm_frames": True,
        "stance_contact": True,
        "contact_mode": "support",
        "contact_speed_fade_mps": 0.0,
        "contact_speed_thresh_mps": 0.25,
        "self_collision_correction_steps": 1,
        "self_collision_correction_tol": 0.0005,
        "no_slip_weight": 12.0,
        "plant_weight": 0.8,
        "root_smooth_weight": 0.05,
        "sca_smooth_weight": 0.5,
        "accel_weight": 0.0,
        "sca_decay": 0.85,
        "scale_normalize_weights": True,
        "input_rot_smooth_sigma_s": 0.03,
        "promote_shoulder_r_body": True,
        "topology_joint_damping": True,
        "fast_qp": True,
        "packed_tape": True,
    },
}


@dataclass(frozen=True)
class PreprocessPolicy:
    """Front-half target preprocessing switches for ``IKPipelineBase``."""

    enable_feet_stabilizer: bool = True
    enable_arm_frames: bool = False
    enable_stance_target_lock: bool = False

    def to_dict(self) -> dict[str, bool]:
        return asdict(self)


@dataclass(frozen=True)
class PostprocessPolicy:
    """Back-half post-IK switches for ``IKPipelineBase``.

    Under the EMR profile, per-frame edits that would break QP-enforced floor,
    no-slip, or self-collision invariants (per-frame foot height/lateral clamps
    and post-IK shoulder roll narrowing) are disabled, while whole-clip constant
    rigid transforms (heading undo and global clip floor snap) stay intact.
    """

    enable_joint_limit_clamp: bool = True
    enable_rate_limit: bool = True
    enable_root_heading_align: bool = True
    enable_per_frame_foot_height_clamp: bool = True
    enable_per_frame_foot_lateral_clamp: bool = True
    enable_clip_floor_snap: bool = True
    enable_post_ik_roll_narrowing: bool = True

    def to_dict(self) -> dict[str, bool]:
        return asdict(self)


def preprocess_policy_for_profile(
    profile: str,
    *,
    is_r2r: bool = False,
    contact_lock_enabled: bool = False,
    arm_frames_enabled: bool = False,
) -> PreprocessPolicy:
    """Build the front-half :class:`PreprocessPolicy` for a profile."""
    name = _validate_profile(profile)
    if name == "legacy":
        return PreprocessPolicy(
            enable_feet_stabilizer=True,
            enable_arm_frames=False,
            enable_stance_target_lock=False,
        )
    # EMR profile: disable FeetStabilizer only when QP stance control owns foot stability;
    # never run arm_frames on R2R (robot sources already have 1-DoF hinge elbows).
    return PreprocessPolicy(
        enable_feet_stabilizer=not contact_lock_enabled,
        enable_arm_frames=bool(arm_frames_enabled) and not is_r2r,
        enable_stance_target_lock=bool(contact_lock_enabled),
    )


def postprocess_policy_for_profile(
    profile: str,
    *,
    use_emr_constraints: bool = False,
) -> PostprocessPolicy:
    """Build the back-half :class:`PostprocessPolicy` for a profile.

    When ``profile == "emr"`` or ``use_emr_constraints`` is True (Phase 1+ floor
    points + capsule self-collision active), per-frame clamps that fight the QP
    are turned off while whole-clip constant rigid transforms remain enabled.
    """
    name = _validate_profile(profile)
    if name == "legacy" and not use_emr_constraints:
        return PostprocessPolicy()
    return PostprocessPolicy(
        enable_joint_limit_clamp=True,
        enable_rate_limit=True,
        enable_root_heading_align=True,
        enable_per_frame_foot_height_clamp=False,
        enable_per_frame_foot_lateral_clamp=False,
        enable_clip_floor_snap=True,
        enable_post_ik_roll_narrowing=False,
    )


def _validate_profile(profile: str) -> FraxProfileName:
    key = str(profile).strip().lower()
    if key not in PROFILE_EXPANSIONS:
        allowed = ", ".join(sorted(PROFILE_EXPANSIONS))
        raise ValueError(f"unknown FRAX profile {profile!r} (expected one of: {allowed})")
    return key  # type: ignore[return-value]


#: Optional FraxConfig fields for which an explicit ``None`` override is meaningful.
_NULLABLE_OVERRIDE_KEYS: frozenset[str] = frozenset({"midpoint_weight"})


def resolve_profile_settings(
    *,
    yaml_block: Mapping[str, Any] | None = None,
    overrides: Mapping[str, Any] | None = None,
    default_profile: FraxProfileName = "legacy",
) -> tuple[FraxProfileName, dict[str, Any]]:
    """Expand profile presets with strict precedence: ``overrides > yaml_block > profile > legacy``.

    Returns ``(resolved_profile, merged_values)`` where ``merged_values`` omits
    the ``"profile"`` key itself (it is returned explicitly) and contains every
    expanded field ready to feed into :class:`~hhtools.retarget.frax_backend.config.FraxConfig`.

    When ``contact_mode`` is not explicitly specified in ``yaml_block`` or
    ``overrides``, EMR's implicit ``contact_mode="support"`` is downgraded to
    ``"off"`` if an explicit setting disables a required prerequisite
    (``floor=False``, ``stance_contact=False``, or ``floor_mode="spheres"``).
    Explicit ``contact_mode`` values are never silently downgraded.
    """
    yaml_map = {
        k: v for k, v in (yaml_block or {}).items() if v is not None or k in _NULLABLE_OVERRIDE_KEYS
    }
    override_map = {
        k: v for k, v in (overrides or {}).items() if v is not None or k in _NULLABLE_OVERRIDE_KEYS
    }

    raw_profile = override_map.get("profile")
    if raw_profile is None:
        raw_profile = yaml_map.get("profile")
    if raw_profile is None:
        raw_profile = default_profile
    profile = _validate_profile(raw_profile)

    merged: dict[str, Any] = dict(PROFILE_EXPANSIONS["legacy"])
    merged.update(PROFILE_EXPANSIONS[profile])
    for key, val in yaml_map.items():
        if key != "profile":
            merged[key] = val
    for key, val in override_map.items():
        if key != "profile":
            merged[key] = val

    contact_mode_explicit = "contact_mode" in yaml_map or "contact_mode" in override_map
    if (
        not contact_mode_explicit
        and merged.get("contact_mode") == "support"
        and (
            profile != "emr"
            or merged.get("floor") is False
            or merged.get("stance_contact") is False
            or merged.get("floor_mode") == "spheres"
        )
    ):
        merged["contact_mode"] = "off"

    if merged["contact_mode"] == "support":
        for key, value in FLAT_SUPPORT_DEFAULTS.items():
            merged.setdefault(key, value)
    return profile, merged
