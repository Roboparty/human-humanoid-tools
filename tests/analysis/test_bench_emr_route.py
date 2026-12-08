"""Unit tests for scripts/bench_emr_route.py scene/HOI & R2R helpers."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from hhtools.analysis.emr_eval import EMREvalResult


def _load_bench_module():
    path = Path(__file__).resolve().parents[2] / "scripts" / "bench_emr_route.py"
    spec = importlib.util.spec_from_file_location("bench_emr_route_testmod", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_parse_r2r_pairs() -> None:
    bench = _load_bench_module()
    assert bench._parse_r2r_pairs("") == []
    assert bench._parse_r2r_pairs("rp1:h2, g1:h2") == [("rp1", "h2"), ("g1", "h2")]
    with pytest.raises(ValueError, match="src:tgt"):
        bench._parse_r2r_pairs("rp1")
    with pytest.raises(ValueError, match="src:tgt"):
        bench._parse_r2r_pairs(":h2")


def test_preset_scene_config_and_convex_parts_override() -> None:
    bench = _load_bench_module()
    cfg_leg = bench._preset_scene_config("legacy")
    assert cfg_leg.profile == "legacy"
    assert cfg_leg.object_feedback is False
    assert cfg_leg.object_convex_parts is False

    cfg_emr = bench._preset_scene_config("emr")
    assert cfg_emr.profile == "emr"
    assert cfg_emr.object_feedback is True
    assert cfg_emr.object_convex_parts is True

    cfg_sdf = bench._preset_scene_config("phase3", object_convex_parts="false")
    assert cfg_sdf.profile == "emr"
    assert cfg_sdf.object_convex_parts is False

    with pytest.raises(ValueError, match="--object-convex-parts"):
        bench._preset_scene_config("emr", object_convex_parts="bogus")


def test_extract_scene_telemetry_and_markdown() -> None:
    bench = _load_bench_module()
    flat_res = SimpleNamespace(meta={"retarget_backend": "frax"})
    assert bench._extract_scene_telemetry(flat_res, robot_name="rp1", clip_name="walk") is None

    scene_res = SimpleNamespace(
        meta={
            "scene_solver": "frax",
            "terrain_grounded": True,
            "terrain_signed_min_gap": -0.0005,
            "objects_grounded": True,
            "object_signed_min_gap": -0.001,
            "alignment_mean_m": 0.048,
            "alignment_wrist_m": 0.014,
            "alignment_ankle_m": 0.034,
            "frax": {
                "profile": "emr",
                "qp_converged_ratio": 1.0,
                "object_modes": ["convex_parts"],
                "object_sdf_build_s": 0.42,
                "smoother": {
                    "violated_frames_before": 5,
                    "violated_frames_after": 0,
                    "windows_projected": 2,
                },
            },
            "object_feedback": {
                "refined_object_poses": {"positions": []},
                "diagnostics": {"max_pos_correction_m": 0.012},
            },
        }
    )
    tel = bench._extract_scene_telemetry(scene_res, robot_name="rp1", clip_name="box")
    assert tel is not None
    assert tel["terrain_min_gap_mm"] == pytest.approx(-0.5)
    assert tel["object_min_gap_mm"] == pytest.approx(-1.0)
    assert tel["object_modes"] == ["convex_parts"]
    assert tel["smoother_viol_before"] == 5
    assert tel["smoother_viol_after"] == 0
    assert tel["object_feedback_active"] is True
    assert tel["object_feedback_max_pos_mm"] == pytest.approx(12.0)

    ev = EMREvalResult(
        clip_name="box",
        robot_name="rp1",
        num_frames=120,
        fps=30.0,
        contact_source="source_h2r",
        raw_targets_provided=True,
    )
    md = bench._format_markdown("emr", [ev], scene_telemetry={"emr": [tel]})
    assert "## Scene / HOI Solver Telemetry" in md
    assert "convex_parts" in md
    assert "5->0" in md
