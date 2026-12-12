"""Focused unit tests for Phase 8 EMR default promotion and implicit contact_mode rules."""

from __future__ import annotations

from pathlib import Path

import pytest

from hhtools.retarget.frax_backend.config import FraxConfig, frax_config_for_preset
from hhtools.retarget.frax_backend.policies import (
    PROFILE_EXPANSIONS,
    resolve_profile_settings,
)
from hhtools.robot.base import RobotPreset


def _preset_with_frax(frax_block: dict[str, object]) -> RobotPreset:
    return RobotPreset(
        name="dummy_robot",
        display_name="Dummy Robot",
        root_dir=Path("."),
        urdf_path=None,
        meta={"retarget": {"frax": frax_block}},
    )


def _preset_without_frax() -> RobotPreset:
    return RobotPreset(
        name="bare_robot",
        display_name="Bare Robot",
        root_dir=Path("."),
        urdf_path=None,
        meta={},
    )


def test_profile_expansions_and_low_level_legacy_compat() -> None:
    assert PROFILE_EXPANSIONS["emr"]["contact_mode"] == "support"
    assert PROFILE_EXPANSIONS["legacy"]["contact_mode"] == "off"

    # Low-level FraxConfig() stays legacy with contact_mode="off".
    low = FraxConfig()
    assert low.profile == "legacy"
    assert low.contact_mode == "off"
    assert low.floor is True
    assert low.floor_mode == "spheres"
    assert low.stance_contact is False
    assert low._explicit_fields == frozenset()

    # Raw resolve_profile_settings() keeps legacy as its default_profile.
    prof_raw, merged_raw = resolve_profile_settings()
    assert prof_raw == "legacy"
    assert merged_raw["contact_mode"] == "off"

    prof_emr, merged_emr = resolve_profile_settings(default_profile="emr")
    assert prof_emr == "emr"
    assert merged_emr["contact_mode"] == "support"

    prof_override_emr, merged_override_emr = resolve_profile_settings(overrides={"profile": "emr"})
    assert prof_override_emr == "emr"
    assert merged_override_emr["contact_mode"] == "support"

    prof_override_legacy, merged_override_legacy = resolve_profile_settings(
        overrides={"profile": "legacy"},
        default_profile="emr",
    )
    assert prof_override_legacy == "legacy"
    assert merged_override_legacy["contact_mode"] == "off"


def test_production_defaults_promote_emr_support() -> None:
    cfg_default = FraxConfig.from_profile()
    cfg_emr = FraxConfig.from_profile("emr")
    assert cfg_default == cfg_emr
    assert cfg_default.profile == "emr"
    assert cfg_default.contact_mode == "support"
    assert cfg_default.floor is True
    assert cfg_default.floor_mode == "points"
    assert cfg_default.stance_contact is True
    assert cfg_default._explicit_fields == frozenset()

    cfg_legacy = FraxConfig.from_profile("legacy")
    assert cfg_legacy.profile == "legacy"
    assert cfg_legacy.contact_mode == "off"
    assert cfg_legacy._explicit_fields == frozenset()

    # frax_config_for_preset promotes default EMR even without YAML or preset.
    for cfg in (
        frax_config_for_preset(None),
        frax_config_for_preset(_preset_without_frax()),
        frax_config_for_preset(_preset_with_frax({})),
    ):
        assert cfg.profile == "emr"
        assert cfg.contact_mode == "support"
        assert cfg._explicit_fields == frozenset()

    cfg_yaml_partial = frax_config_for_preset(_preset_with_frax({"regularization": 0.25}))
    assert cfg_yaml_partial.profile == "emr"
    assert cfg_yaml_partial.contact_mode == "support"
    assert cfg_yaml_partial.regularization == 0.25
    assert cfg_yaml_partial._explicit_fields == frozenset({"regularization"})

    cfg_yaml_legacy = frax_config_for_preset(_preset_with_frax({"profile": "legacy"}))
    assert cfg_yaml_legacy.profile == "legacy"
    assert cfg_yaml_legacy.contact_mode == "off"
    assert cfg_yaml_legacy._explicit_fields == frozenset()

    # Unset None overrides must not falsely mark contact_mode as explicitly pinned.
    cfg_none_overrides = frax_config_for_preset(None, profile=None, contact_mode=None)
    assert cfg_none_overrides.profile == "emr"
    assert cfg_none_overrides.contact_mode == "support"
    assert cfg_none_overrides._explicit_fields == frozenset()
    assert cfg_none_overrides.with_overrides(floor=False).contact_mode == "off"

    cfg_from_profile_none = FraxConfig.from_profile("emr", contact_mode=None)
    assert cfg_from_profile_none.contact_mode == "support"
    assert cfg_from_profile_none._explicit_fields == frozenset()
    assert cfg_from_profile_none.with_overrides(floor=False).contact_mode == "off"


def test_strict_override_yaml_profile_precedence() -> None:
    # YAML string "off" (case-insensitive) overrides default EMR support.
    cfg_yaml_off = frax_config_for_preset(_preset_with_frax({"contact_mode": "off"}))
    assert cfg_yaml_off.profile == "emr"
    assert cfg_yaml_off.contact_mode == "off"
    assert cfg_yaml_off._explicit_fields == frozenset({"contact_mode"})

    cfg_yaml_off_case = frax_config_for_preset(_preset_with_frax({"contact_mode": "Off"}))
    assert cfg_yaml_off_case.contact_mode == "off"

    # Unquoted YAML 1.1 `off` parses as False and must be rejected as non-string.
    for bad_val in (False, True, None):
        with pytest.raises(ValueError, match="contact_mode"):
            frax_config_for_preset(_preset_with_frax({"contact_mode": bad_val}))

    # YAML support / hierarchical work under default EMR without repeating profile.
    cfg_yaml_sup = frax_config_for_preset(_preset_with_frax({"contact_mode": "support"}))
    assert cfg_yaml_sup.profile == "emr"
    assert cfg_yaml_sup.contact_mode == "support"
    assert cfg_yaml_sup._explicit_fields == frozenset({"contact_mode"})

    cfg_yaml_hier = frax_config_for_preset(_preset_with_frax({"contact_mode": "hierarchical"}))
    assert cfg_yaml_hier.profile == "emr"
    assert cfg_yaml_hier.contact_mode == "hierarchical"
    assert cfg_yaml_hier._explicit_fields == frozenset({"contact_mode"})

    # Overrides beat YAML, and YAML beats profile defaults.
    preset_off = _preset_with_frax({"contact_mode": "off"})
    assert frax_config_for_preset(preset_off, contact_mode="support").contact_mode == "support"
    assert (
        frax_config_for_preset(preset_off, contact_mode="hierarchical").contact_mode
        == "hierarchical"
    )
    assert frax_config_for_preset(preset_off, contact_mode=None).contact_mode == "off"

    preset_sup = _preset_with_frax({"contact_mode": "support"})
    assert frax_config_for_preset(preset_sup, contact_mode="off").contact_mode == "off"

    preset_legacy = _preset_with_frax({"profile": "legacy"})
    cfg_prom = frax_config_for_preset(preset_legacy, profile="emr")
    assert cfg_prom.profile == "emr"
    assert cfg_prom.contact_mode == "support"
    assert cfg_prom._explicit_fields == frozenset()

    preset_emr = _preset_with_frax({"profile": "emr"})
    cfg_dem = frax_config_for_preset(preset_emr, profile="legacy")
    assert cfg_dem.profile == "legacy"
    assert cfg_dem.contact_mode == "off"
    assert cfg_dem._explicit_fields == frozenset()

    # YAML explicit contact_mode="off" survives a profile override to emr.
    preset_legacy_off = _preset_with_frax({"profile": "legacy", "contact_mode": "off"})
    cfg_keep_off = frax_config_for_preset(preset_legacy_off, profile="emr")
    assert cfg_keep_off.profile == "emr"
    assert cfg_keep_off.contact_mode == "off"
    assert "contact_mode" in cfg_keep_off._explicit_fields

    # Incompatible combinations with explicit contact_mode raise.
    with pytest.raises(ValueError, match="contact_mode"):
        frax_config_for_preset(_preset_with_frax({"profile": "legacy", "contact_mode": "support"}))
    with pytest.raises(ValueError, match="contact_mode"):
        frax_config_for_preset(preset_legacy, contact_mode="support")
    with pytest.raises(ValueError, match="contact_mode"):
        frax_config_for_preset(preset_sup, profile="legacy")
    cfg_legacy_override = frax_config_for_preset(preset_sup, profile="legacy", contact_mode="off")
    assert cfg_legacy_override.profile == "legacy"
    assert cfg_legacy_override.contact_mode == "off"


@pytest.mark.parametrize(
    ("key", "disable_val", "restore_val"),
    [
        ("floor", False, True),
        ("stance_contact", False, True),
        ("floor_mode", "spheres", "points"),
    ],
)
def test_implicit_support_disables_and_reenables_on_prerequisite_changes(
    key: str,
    disable_val: object,
    restore_val: object,
) -> None:
    # FraxConfig.from_profile("emr", ...) and default FraxConfig.from_profile(...)
    for cfg_disabled in (
        FraxConfig.from_profile("emr", **{key: disable_val}),
        FraxConfig.from_profile(**{key: disable_val}),
    ):
        assert cfg_disabled.profile == "emr"
        assert getattr(cfg_disabled, key) == disable_val
        assert cfg_disabled.contact_mode == "off"
        assert key in cfg_disabled._explicit_fields
        assert "contact_mode" not in cfg_disabled._explicit_fields

        cfg_restored = cfg_disabled.with_overrides(**{key: restore_val})
        assert getattr(cfg_restored, key) == restore_val
        assert cfg_restored.contact_mode == "support"
        assert "contact_mode" not in cfg_restored._explicit_fields

    # frax_config_for_preset via YAML and overrides
    preset_disabled = _preset_with_frax({key: disable_val})
    cfg_yaml_disabled = frax_config_for_preset(preset_disabled)
    assert cfg_yaml_disabled.profile == "emr"
    assert cfg_yaml_disabled.contact_mode == "off"
    assert "contact_mode" not in cfg_yaml_disabled._explicit_fields

    cfg_yaml_restored = frax_config_for_preset(preset_disabled, **{key: restore_val})
    assert cfg_yaml_restored.contact_mode == "support"
    assert "contact_mode" not in cfg_yaml_restored._explicit_fields

    assert cfg_yaml_disabled.with_overrides(**{key: restore_val}).contact_mode == "support"

    # with_overrides toggle from default EMR
    base = FraxConfig.from_profile("emr")
    toggled_off = base.with_overrides(**{key: disable_val})
    assert toggled_off.contact_mode == "off"
    assert "contact_mode" not in toggled_off._explicit_fields
    toggled_on = toggled_off.with_overrides(**{key: restore_val})
    assert toggled_on.contact_mode == "support"
    assert "contact_mode" not in toggled_on._explicit_fields

    # resolve_profile_settings directly
    prof_d, merged_d = resolve_profile_settings(
        overrides={key: disable_val},
        default_profile="emr",
    )
    assert prof_d == "emr"
    assert merged_d["contact_mode"] == "off"

    prof_r, merged_r = resolve_profile_settings(
        yaml_block={key: disable_val},
        overrides={key: restore_val},
        default_profile="emr",
    )
    assert prof_r == "emr"
    assert merged_r["contact_mode"] == "support"


def test_implicit_support_requires_all_prerequisites_restored() -> None:
    cfg = FraxConfig.from_profile(
        "emr",
        floor=False,
        stance_contact=False,
        floor_mode="spheres",
    )
    assert cfg.contact_mode == "off"

    step1 = cfg.with_overrides(floor=True)
    assert step1.contact_mode == "off"

    step2 = step1.with_overrides(stance_contact=True)
    assert step2.contact_mode == "off"

    step3 = step2.with_overrides(floor_mode="points")
    assert step3.contact_mode == "support"
    assert "contact_mode" not in step3._explicit_fields


@pytest.mark.parametrize("mode", ["support", "hierarchical"])
def test_explicit_active_contact_mode_raises_on_incompatible_prerequisites(mode: str) -> None:
    bad_kws: tuple[dict[str, object], ...] = (
        {"floor": False},
        {"stance_contact": False},
        {"floor_mode": "spheres"},
    )
    for bad_kw in bad_kws:
        with pytest.raises(ValueError, match="contact_mode"):
            FraxConfig.from_profile("emr", contact_mode=mode, **bad_kw)

        pinned = FraxConfig.from_profile("emr", contact_mode=mode)
        with pytest.raises(ValueError, match="contact_mode"):
            pinned.with_overrides(**bad_kw)

        # Explicitly pinning via with_overrides also prevents silent auto-disable.
        pinned_via_override = FraxConfig.from_profile("emr").with_overrides(contact_mode=mode)
        with pytest.raises(ValueError, match="contact_mode"):
            pinned_via_override.with_overrides(**bad_kw)

        # YAML explicit pin vs override, and YAML disabled prereq vs explicit override.
        with pytest.raises(ValueError, match="contact_mode"):
            frax_config_for_preset(_preset_with_frax({"contact_mode": mode}), **bad_kw)
        with pytest.raises(ValueError, match="contact_mode"):
            frax_config_for_preset(_preset_with_frax(bad_kw), contact_mode=mode)

        # Explicit contact_mode="off" in the same call is allowed.
        cleared = pinned.with_overrides(contact_mode="off", **bad_kw)
        assert cleared.contact_mode == "off"

    # Explicit active mode cannot be added onto an already-disabled EMR config.
    disabled = FraxConfig.from_profile("emr", floor=False)
    with pytest.raises(ValueError, match="contact_mode"):
        disabled.with_overrides(contact_mode=mode)

    # Explicit active mode rejects switching to legacy unless also setting contact_mode="off".
    pinned = FraxConfig.from_profile("emr", contact_mode=mode)
    with pytest.raises(ValueError, match="contact_mode"):
        pinned.with_overrides(profile="legacy")
    switched = pinned.with_overrides(profile="legacy", contact_mode="off")
    assert switched.profile == "legacy"
    assert switched.contact_mode == "off"


def test_explicit_off_pinning_is_never_bypassed() -> None:
    pinned_off = FraxConfig.from_profile("emr", contact_mode="off")
    assert pinned_off._explicit_fields == frozenset({"contact_mode"})

    assert pinned_off.with_overrides(floor=False).with_overrides(floor=True).contact_mode == "off"
    assert (
        pinned_off.with_overrides(stance_contact=False)
        .with_overrides(stance_contact=True)
        .contact_mode
        == "off"
    )
    assert (
        pinned_off.with_overrides(floor_mode="spheres")
        .with_overrides(floor_mode="points")
        .contact_mode
        == "off"
    )
    assert (
        pinned_off.with_overrides(profile="legacy").with_overrides(profile="emr").contact_mode
        == "off"
    )

    # Pinning off after an implicit disable stays off after restore.
    re_pinned = (
        FraxConfig.from_profile("emr")
        .with_overrides(floor=False)
        .with_overrides(contact_mode="off")
        .with_overrides(floor=True)
    )
    assert re_pinned.contact_mode == "off"
    assert "contact_mode" in re_pinned._explicit_fields

    # YAML floor=False + contact_mode="off" stays off when floor=True is overridden.
    yaml_pinned = frax_config_for_preset(
        _preset_with_frax({"floor": False, "contact_mode": "off"}),
        floor=True,
    )
    assert yaml_pinned.floor is True
    assert yaml_pinned.contact_mode == "off"

    # Direct constructor explicit contact_mode="off" stays off on profile="emr" switch.
    direct_off = FraxConfig(contact_mode="off").with_overrides(profile="emr")
    assert direct_off.profile == "emr"
    assert direct_off.contact_mode == "off"


def test_with_overrides_profile_switches_and_legacy_non_promotion() -> None:
    # Implicit EMR -> legacy -> EMR round-trips support cleanly.
    emr = FraxConfig.from_profile("emr")
    leg = emr.with_overrides(profile="legacy")
    assert leg.profile == "legacy"
    assert leg.contact_mode == "off"
    assert leg._explicit_fields == frozenset()

    back = leg.with_overrides(profile="emr")
    assert back.profile == "emr"
    assert back.contact_mode == "support"
    assert back._explicit_fields == frozenset()

    # Low-level legacy switched to emr gets implicit support unless a prereq is pinned off.
    promoted = FraxConfig().with_overrides(profile="emr")
    assert promoted.profile == "emr"
    assert promoted.contact_mode == "support"

    promoted_no_floor = FraxConfig(floor=False).with_overrides(profile="emr")
    assert promoted_no_floor.profile == "emr"
    assert promoted_no_floor.floor is False
    assert promoted_no_floor.contact_mode == "off"
    assert promoted_no_floor.with_overrides(floor=True).contact_mode == "support"

    # Explicit floor=False preserved across EMR -> legacy -> EMR, then re-enables on restore.
    roundtrip = (
        FraxConfig.from_profile("emr", floor=False)
        .with_overrides(profile="legacy")
        .with_overrides(profile="emr")
    )
    assert roundtrip.profile == "emr"
    assert roundtrip.floor is False
    assert roundtrip.contact_mode == "off"
    assert roundtrip.with_overrides(floor=True).contact_mode == "support"

    # Enabling points/stance_contact on legacy never silently turns on support.
    leg_tweaked = FraxConfig.from_profile("legacy").with_overrides(
        floor_mode="points",
        stance_contact=True,
    )
    assert leg_tweaked.profile == "legacy"
    assert leg_tweaked.contact_mode == "off"

    # profile=None in with_overrides keeps the current profile rather than resetting to legacy.
    assert emr.with_overrides(profile=None) == emr
    kept_no_floor = emr.with_overrides(profile=None, floor=False)
    assert kept_no_floor.profile == "emr"
    assert kept_no_floor.floor is False
    assert kept_no_floor.contact_mode == "off"


def test_direct_constructors_validation_and_cache_equality() -> None:
    # Unexpanded direct FraxConfig(profile="emr", ...) still raises guiding to from_profile().
    with pytest.raises(ValueError, match="from_profile"):
        FraxConfig(profile="emr")
    with pytest.raises(ValueError, match="from_profile"):
        FraxConfig(profile="emr", contact_mode="support")
    with pytest.raises(ValueError, match="from_profile"):
        FraxConfig(profile="emr", contact_mode="hierarchical")
    with pytest.raises(ValueError, match="from_profile"):
        FraxConfig(profile="emr", contact_mode="off")

    with pytest.raises(ValueError, match="contact_mode"):
        FraxConfig(contact_mode="support")

    # Direct constructor with explicit prerequisites and contact_mode works and stays pinned.
    direct_sup = FraxConfig(
        profile="emr",
        floor=True,
        floor_mode="points",
        stance_contact=True,
        contact_mode="support",
    )
    assert direct_sup.contact_mode == "support"
    assert "contact_mode" in direct_sup._explicit_fields
    with pytest.raises(ValueError, match="contact_mode"):
        direct_sup.with_overrides(floor=False)

    # Direct constructor without contact_mode stays at its low-level "off" default across edits.
    direct_off = FraxConfig(
        profile="emr",
        floor=True,
        floor_mode="points",
        stance_contact=True,
    )
    assert direct_off.contact_mode == "off"
    assert direct_off.with_overrides(regularization=0.2).contact_mode == "off"
    assert (
        direct_off.with_overrides(floor=False).with_overrides(floor=True).contact_mode == "off"
    )

    # Private implicit-tracking metadata must not perturb equality or solver cache hashing.
    implicit_sup = FraxConfig.from_profile("emr")
    explicit_sup = FraxConfig.from_profile("emr", contact_mode="support")
    assert implicit_sup == explicit_sup
    assert hash(implicit_sup) == hash(explicit_sup)

    implicit_off = FraxConfig.from_profile("emr", floor=False)
    explicit_off = FraxConfig.from_profile("emr", floor=False, contact_mode="off")
    assert implicit_off == explicit_off
    assert hash(implicit_off) == hash(explicit_off)


def test_scene_presets_keep_their_own_contact_policy() -> None:
    assert frax_config_for_preset(None, scene=True) == FraxConfig.from_profile("legacy")
    preset = _preset_with_frax({"profile": "emr", "contact_mode": "support"})
    assert frax_config_for_preset(preset).contact_mode == "support"
    scene = frax_config_for_preset(preset, scene=True)
    assert scene.profile == "emr"
    assert scene.contact_mode == "off"
    assert not scene.window_repair
