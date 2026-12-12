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
    pytest.importorskip("frax")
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

    # JSON override omitting "profile" inherits resolved_profile from the robot preset.
    cfg_json_emr = bench._preset_scene_config("{}", resolved_profile="emr")
    assert cfg_json_emr.profile == "emr"
    assert cfg_json_emr.object_feedback is True
    assert cfg_json_emr.object_convex_parts is True

    cfg_json_override = bench._preset_scene_config('{"profile": "legacy"}', resolved_profile="emr")
    assert cfg_json_override.profile == "legacy"
    assert cfg_json_override.object_feedback is False

    # Explicit "profile" inside --scene-config-json must not raise duplicate-kwarg TypeError.
    cfg_scene_prof = bench._preset_scene_config("emr", scene_overrides={"profile": "emr"})
    assert cfg_scene_prof.profile == "emr"
    assert cfg_scene_prof.object_feedback is True

    cfg_scene_prof_leg = bench._preset_scene_config("emr", scene_overrides={"profile": "legacy"})
    assert cfg_scene_prof_leg.profile == "legacy"
    assert cfg_scene_prof_leg.object_feedback is False

    with pytest.raises(ValueError, match="profile"):
        bench._preset_scene_config("emr", scene_overrides={"profile": None})

    with pytest.raises(ValueError, match="--object-convex-parts"):
        bench._preset_scene_config("emr", object_convex_parts="bogus")


def test_extract_scene_telemetry_and_markdown() -> None:
    bench = _load_bench_module()
    flat_res = SimpleNamespace(meta={"retarget_backend": "frax"})
    assert bench._extract_scene_telemetry(flat_res, robot_name="rp1", clip_name="walk") is None

    scene_res = SimpleNamespace(
        num_frames=120,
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
                "solve_s": 0.12,
                "qp_converged_ratio": 1.0,
                "object_modes": ["convex_parts"],
                "object_sdf_build_s": 0.42,
                "smoother": {
                    "violated_frames_before": 5,
                    "violated_frames_after": 0,
                    "projected_windows": 2,
                },
            },
            "object_feedback": {
                "changed": True,
                "max_pos_delta_m": 0.012,
                "max_rot_delta_rad": 0.02,
                "refined_object_poses": {"positions": []},
            },
        },
    )
    tel = bench._extract_scene_telemetry(
        scene_res,
        robot_name="rp1",
        clip_name="box",
        role="candidate",
        profile_label="emr",
        qp_solve_s=0.12,
        route_solve_s=0.24,
    )
    assert tel is not None
    assert tel["terrain_min_gap_mm"] == pytest.approx(-0.5)
    assert tel["object_min_gap_mm"] == pytest.approx(-1.0)
    assert tel["object_modes"] == ["convex_parts"]
    assert tel["smoother_viol_before"] == 5
    assert tel["smoother_viol_after"] == 0
    assert tel["smoother_windows"] == 2
    assert tel["object_feedback_active"] is True
    assert tel["object_feedback_max_pos_mm"] == pytest.approx(12.0)
    assert tel["qp_fps"] == pytest.approx(1000.0)
    assert tel["route_fps"] == pytest.approx(500.0)

    ev = EMREvalResult(
        clip_name="box",
        robot_name="rp1",
        num_frames=120,
        fps=30.0,
        contact_source="source_h2r",
        raw_targets_provided=False,
    )
    md = bench._format_markdown(
        "emr",
        [ev],
        candidate_label="emr",
        candidate=[ev],
        gate=None,
        resolved_configs={
            "baseline": {"label": "emr", "robots": {"rp1": {"profile": "emr"}}},
            "candidate": {"label": "emr", "robots": {"rp1": {"profile": "emr"}}},
        },
        resolved_scene_configs={
            "baseline": {"label": "emr", "robots": {"rp1": {"object_convex_parts": False}}},
            "candidate": {"label": "emr", "robots": {"rp1": {"object_convex_parts": True}}},
        },
        scene_telemetry={"baseline": [tel], "candidate": [tel]},
        r2r_calibrations={"rp1->h2": "zero_pose_fallback"},
        gate_skip_reason=("scene_tracking_and_terrain_datum_unmeasured", "unmeasured"),
    )
    assert "## Scene / HOI Solver Telemetry" in md
    assert "convex_parts" in md
    assert "5->0,2w" in md
    assert "12.00" in md
    assert "Resolved `candidate (emr)` scene config" in md
    assert "zero_pose_fallback" in md
    assert "## Pareto Gate: **SKIPPED**" in md


def test_infer_calibration_reference_uses_shared_dataset_mapping() -> None:
    bench = _load_bench_module()
    empty_h = SimpleNamespace(bone_names=("pelvis", "left_ankle", "right_ankle"))
    m_mx = SimpleNamespace(
        source_format="motion_x/smplx_322",
        meta={"dataset": "motion_x"},
        hierarchy=empty_h,
    )
    assert bench._infer_calibration_reference(m_mx) == "smplx"

    m_phuma = SimpleNamespace(
        source_format="phuma/smpl",
        meta={"dataset": "phuma"},
        hierarchy=empty_h,
    )
    assert bench._infer_calibration_reference(m_phuma) == "smpl"

    m_omomo = SimpleNamespace(
        source_format="smplx",
        meta={"dataset": "omomo"},
        hierarchy=empty_h,
    )
    assert bench._infer_calibration_reference(m_omomo) == "smplx"


def test_npy_loaders_reject_pickled_object_arrays(tmp_path: Path) -> None:
    import numpy as np

    from hhtools.io.datasets.motion_x import MotionXAdapter
    from hhtools.io.datasets.phuma import PhumaAdapter
    from hhtools.io.mimic_detect import sniff_npy_dataset

    evil = tmp_path / "evil.npy"
    np.save(evil, np.array([{"exploit": 1}], dtype=object), allow_pickle=True)

    # Sniffer must not deserialize pickled payloads.
    assert sniff_npy_dataset(evil) == "meshmimic_holosoma"
    with pytest.raises(ValueError):
        MotionXAdapter(root=tmp_path).load_motion("evil.npy")
    with pytest.raises(ValueError):
        PhumaAdapter(root=tmp_path).load_motion("evil.npy")

    # Non-coordinate integer-like dtypes (timedelta64) must also be rejected.
    td_mx = tmp_path / "td_mx.npy"
    np.save(td_mx, np.zeros((4, 322), dtype="timedelta64[ms]"))
    assert sniff_npy_dataset(td_mx) == "meshmimic_holosoma"
    with pytest.raises(ValueError, match="numeric"):
        MotionXAdapter(root=tmp_path).load_motion("td_mx.npy")

    td_ph = tmp_path / "td_ph.npy"
    np.save(td_ph, np.zeros((4, 69), dtype="timedelta64[ms]"))
    assert sniff_npy_dataset(td_ph) == "meshmimic_holosoma"
    with pytest.raises(ValueError, match="numeric"):
        PhumaAdapter(root=tmp_path).load_motion("td_ph.npy")


def test_bench_main_rejects_non_positive_max_frames_and_baseline_only_fail_on_gate(
    tmp_path: Path,
) -> None:
    bench = _load_bench_module()
    clip = tmp_path / "dummy.csv"
    clip.write_text("0\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        bench.main(["--r2r-pairs", "rp1:h2", "--clips", str(clip), "--max-frames", "-1"])
    with pytest.raises(SystemExit):
        bench.main(["--robots", "rp1", "--clips", str(clip), "--fail-on-gate"])


def test_unique_clip_labels_and_duplicate_key_rejection(tmp_path: Path) -> None:
    from hhtools.analysis.emr_eval import check_pareto_gate

    bench = _load_bench_module()
    a = tmp_path / "a" / "walk.csv"
    b = tmp_path / "b" / "walk.csv"
    labels = bench._unique_clip_labels([a, b])
    assert labels == ["a/walk", "b/walk"]

    dup = EMREvalResult(
        clip_name="walk",
        robot_name="rp1->h2",
        num_frames=10,
        fps=30.0,
        contact_source="source_r2r",
        raw_targets_provided=True,
    )
    with pytest.raises(ValueError, match="duplicate"):
        check_pareto_gate([dup, dup], [dup, dup])


def test_r2r_bench_rejects_scene_bearing_csv(monkeypatch, tmp_path: Path) -> None:
    bench = _load_bench_module()
    monkeypatch.setattr(
        bench, "_resolve_robot_preset", lambda *a, **kw: SimpleNamespace(name="rp1")
    )
    monkeypatch.setattr(
        "hhtools.robot.loader.load_robot", lambda preset: SimpleNamespace(preset=preset)
    )

    # 1. Sibling web-export object_*.csv (real object track CSV format) triggers rejection.
    web_dir = tmp_path / "web_export"
    web_dir.mkdir()
    csv_path = web_dir / "carry.csv"
    csv_path.write_text("root_x,root_y,root_z\n0,0,0\n", encoding="utf-8")
    (web_dir / "object_box.csv").write_text(
        "# object: box\nt,pos_x,pos_y,pos_z,qx,qy,qz,qw,ext_x,ext_y,ext_z\n"
        "0,0,0,0,0,0,0,1,0.2,0.2,0.2\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="scene-bearing source CSV"):
        bench._build_r2r_source_motion(
            "rp1", csv_path, max_frames=None, reference="auto", extra_robot_dirs=()
        )

    # 2. Collision-renamed web export: object_0_box.csv + track_object_0_box.csv
    #    (and headerless / object_poses_source header variants).
    col_dir = tmp_path / "collide_export"
    col_dir.mkdir()
    col_csv = col_dir / "object_0_box.csv"
    col_csv.write_text("0,0,0,0,0,0,1,0,0,0,0,0\n", encoding="utf-8")
    (col_dir / "track_object_0_box.csv").write_text(
        "0,0,0,0,0,0,0,1,0.2,0.2,0.2\n", encoding="utf-8"
    )
    assert bench._csv_has_scene_sidecars(col_csv) is True

    # 3. Long CSV header (>64 comment lines) with terrain_grounded on line 70.
    long_dir = tmp_path / "long_hdr"
    long_dir.mkdir()
    long_csv = long_dir / "parkour.csv"
    long_hdr = "".join(f"# meta_{i}: v{i}\n" for i in range(69))
    long_csv.write_text(long_hdr + "# terrain_grounded: True\n0,0,0\n", encoding="utf-8")
    assert bench._csv_has_scene_sidecars(long_csv) is True

    # 4. CLI scene export layout (<stem>_objects/object_*.csv + object_tracks_dir header).
    cli_dir = tmp_path / "cli_export"
    cli_dir.mkdir()
    cli_csv = cli_dir / "carry.csv"
    cli_csv.write_text("# object_tracks_dir: carry_objects\n0\n", encoding="utf-8")
    (cli_dir / "carry_objects").mkdir()
    (cli_dir / "carry_objects" / "object_0_box.csv").write_text("0\n", encoding="utf-8")
    assert bench._csv_has_scene_sidecars(cli_csv) is True
    with pytest.raises(ValueError, match="scene-bearing source CSV"):
        bench._build_r2r_source_motion(
            "rp1", cli_csv, max_frames=None, reference="auto", extra_robot_dirs=()
        )

    # 5. Canonical time,pos_x headered track (including quoted headers), 8-column headerless
    #    track, and unindexed meshless 11-column track with constant positive extents.
    canon_dir = tmp_path / "canon_hdr"
    canon_dir.mkdir()
    canon_csv = canon_dir / "carry.csv"
    canon_csv.write_text("root_x,root_y,root_z\n0,0,0\n", encoding="utf-8")
    (canon_dir / "object_box.csv").write_text(
        '"time","pos_x","pos_y","pos_z","quat_x","quat_y","quat_z","quat_w"\n'
        "0,0,0,0.5,0,0,0,1\n",
        encoding="utf-8",
    )
    assert bench._csv_has_scene_sidecars(canon_csv) is True

    hl8_dir = tmp_path / "hl8_dir"
    hl8_dir.mkdir()
    hl8_csv = hl8_dir / "carry.csv"
    hl8_csv.write_text("root_x,root_y,root_z\n0,0,0\n", encoding="utf-8")
    (hl8_dir / "object_box.csv").write_text("0,0,0,0.5,0,0,0,1\n", encoding="utf-8")
    assert bench._csv_has_scene_sidecars(hl8_csv) is True

    hl11_dir = tmp_path / "hl11_dir"
    hl11_dir.mkdir()
    hl11_csv = hl11_dir / "carry.csv"
    hl11_csv.write_text("root_x,root_y,root_z\n0,0,0\n", encoding="utf-8")
    (hl11_dir / "object_box.csv").write_text(
        "0,0,0,0.5,0,0,0,1,0.2,0.3,0.4\n0.033333,0.1,0,0.5,0,0,0,1,0.2,0.3,0.4\n",
        encoding="utf-8",
    )
    assert bench._csv_has_scene_sidecars(hl11_csv) is True

    # 6. Standalone flat trajectory named object_avoidance.csv (headerless 11-col time+root7+3dof
    #    that stays constant for 3 frames then moves on frame 4) sharing a directory with walk.csv
    #    AND unrelated robot_visual.obj / robot_visual_cleaned_simplified.obj must NOT trigger.
    flat_dir = tmp_path / "flat_export"
    flat_dir.mkdir()
    robot_csv_txt = "root_x,root_y,root_z,qx,qy,qz,qw,dof_0\n0,0,0,0,0,0,1,0\n"
    flat_csv = flat_dir / "object_avoidance.csv"
    flat_csv.write_text(
        "0.000,0,0,0,0,0,0,1,0.2,0.3,0.4\n"
        "0.033,0,0,0,0,0,0,1,0.2,0.3,0.4\n"
        "0.066,0,0,0,0,0,0,1,0.2,0.3,0.4\n"
        "0.100,0,0,0,0,0,0,1,0.25,0.35,0.45\n",
        encoding="utf-8",
    )
    walk_csv = flat_dir / "walk.csv"
    walk_csv.write_text(robot_csv_txt, encoding="utf-8")
    (flat_dir / "robot_visual.obj").write_text("v 0 0 0\n", encoding="utf-8")
    (flat_dir / "robot_visual_cleaned_simplified.obj").write_text("v 0 0 0\n", encoding="utf-8")
    assert bench._csv_has_scene_sidecars(flat_csv) is False
    assert bench._csv_has_scene_sidecars(walk_csv) is False

    # 7. Unindexed flat stem object_walk_left.csv (changing on frame 4) next to
    #    robot_left_foot_cleaned_simplified.obj must NOT match by substring.
    overlap_dir = tmp_path / "overlap_export"
    overlap_dir.mkdir()
    overlap_walk = overlap_dir / "walk.csv"
    overlap_walk.write_text(robot_csv_txt, encoding="utf-8")
    overlap_flat = overlap_dir / "object_walk_left.csv"
    overlap_flat.write_text(
        "0.000,0,0,0,0,0,0,1,0.2,0.3,0.4\n"
        "0.033,0,0,0,0,0,0,1,0.2,0.3,0.4\n"
        "0.066,0,0,0,0,0,0,1,0.2,0.3,0.4\n"
        "0.100,0,0,0,0,0,0,1,0.25,0.35,0.45\n",
        encoding="utf-8",
    )
    (overlap_dir / "robot_left_foot_cleaned_simplified.obj").write_text(
        "v 0 0 0\n", encoding="utf-8"
    )
    assert bench._has_matching_object_mesh(overlap_flat) is False
    assert bench._is_object_track_csv(overlap_flat) is False
    assert bench._csv_has_scene_sidecars(overlap_walk) is False

    # 8. Malformed indexed object_0_box.csv (11-col row 1, 3-col row 2) must be
    #    rejected even when the filename/mesh indicates an indexed sidecar.
    bad_dir = tmp_path / "malformed_indexed"
    bad_dir.mkdir()
    bad_walk = bad_dir / "walk.csv"
    bad_walk.write_text(robot_csv_txt, encoding="utf-8")
    bad_obj = bad_dir / "object_0_box.csv"
    bad_obj.write_text(
        "0.000,0,0,0.5,0,0,0,1,0.2,0.3,0.4\n"
        "0.033,0,0\n",
        encoding="utf-8",
    )
    (bad_dir / "box.obj").write_text("v 0 0 0\n", encoding="utf-8")
    assert bench._has_matching_object_mesh(bad_obj) is True
    assert bench._is_object_track_csv(bad_obj) is False
    assert bench._csv_has_scene_sidecars(bad_walk) is False

    # 9. Metadata comments or canonical headers must still validate all data rows and
    #    require >=1 valid row; csv.Error (oversized field) must return False cleanly.
    import csv as _csv

    valid_row = "0.000,0,0,0.5,0,0,0,1,0.2,0.3,0.4\n"
    canon_hdr = "time,pos_x,pos_y,pos_z,quat_x,quat_y,quat_z,quat_w,ext_x,ext_y,ext_z\n"
    for label, content in (
        ("meta_then_bad", "# object: box\n" + valid_row + "0.033,0,0\n"),
        ("header_then_bad", canon_hdr + valid_row + "0.033,0,0\n"),
        ("header_only", canon_hdr),
        ("meta_only", "# object: box\n"),
        ("parser_error", valid_row + ("x" * (_csv.field_size_limit() + 1)) + "\n"),
    ):
        case_dir = tmp_path / f"bad_{label}"
        case_dir.mkdir()
        w = case_dir / "walk.csv"
        w.write_text(robot_csv_txt, encoding="utf-8")
        s = case_dir / "object_0_box.csv"
        s.write_text(content, encoding="utf-8")
        assert bench._is_object_track_csv(s) is False, label
        assert bench._csv_has_scene_sidecars(w) is False, label

    # 10. Uppercase .OBJ extension is matched via case-folded sibling enumeration
    #     (never relying on case-sensitive Path.glob("*.obj")).
    upper_dir = tmp_path / "upper_obj"
    upper_dir.mkdir()
    upper_csv = upper_dir / "object_0_box.csv"
    upper_csv.write_text(valid_row, encoding="utf-8")
    (upper_dir / "BOX.OBJ").write_text("v 0 0 0\n", encoding="utf-8")
    monkeypatch.setattr(
        Path,
        "glob",
        lambda self, pat: (_ for _ in ()).throw(AssertionError(f"unexpected glob({pat!r})")),
    )
    assert bench._has_matching_object_mesh(upper_csv) is True
    assert bench._csv_has_scene_sidecars(upper_dir / "walk.csv") is True

    # 11. Metadata containing quotes after commas must not swallow header/data rows.
    quoted_meta_dir = tmp_path / "quoted_meta"
    quoted_meta_dir.mkdir()
    qm_walk = quoted_meta_dir / "walk.csv"
    qm_walk.write_text("0,0,0,0,0,0,1,0\n", encoding="utf-8")
    qm_obj = quoted_meta_dir / "object_0_crate.csv"
    qm_obj.write_text(
        '# object: crate,"blue\n' + canon_hdr + valid_row,
        encoding="utf-8",
    )
    assert bench._is_object_track_csv(qm_obj) is True
    assert bench._csv_has_scene_sidecars(qm_walk) is True

    # 11b. Mid-file comment lines (matching r2r_scene._load_object_track_csv) are skipped,
    #      while metadata key recognition stays restricted to leading comment lines.
    mid_dir = tmp_path / "mid_comment"
    mid_dir.mkdir()
    mid_walk = mid_dir / "walk.csv"
    mid_walk.write_text("0,0,0,0,0,0,1,0\n", encoding="utf-8")
    mid_obj = mid_dir / "object_0_box.csv"
    mid_obj.write_text(
        valid_row + "# metres\n0.033,0.1,0,0.5,0,0,0,1,0.2,0.3,0.4\n",
        encoding="utf-8",
    )
    assert bench._is_object_track_csv(mid_obj) is True
    assert bench._csv_has_scene_sidecars(mid_walk) is True

    # Mid-file `# object: box` after non-object changing extents must NOT bypass checks.
    spoof_dir = tmp_path / "spoof_meta"
    spoof_dir.mkdir()
    spoof_obj = spoof_dir / "object_walk_left.csv"
    spoof_obj.write_text(
        valid_row + "# object: box\n0.033,0,0,0.5,0,0,0,1,0.25,0.35,0.45\n",
        encoding="utf-8",
    )
    assert bench._is_object_track_csv(spoof_obj) is False

    # 11c. Quoted CSV comment rows (matching r2r_scene._load_object_track_csv) are skipped
    #      without bypassing leading-only metadata recognition.
    qcmt_dir = tmp_path / "quoted_comment"
    qcmt_dir.mkdir()
    qcmt_walk = qcmt_dir / "walk.csv"
    qcmt_walk.write_text("0,0,0,0,0,0,1,0\n", encoding="utf-8")
    qcmt_obj = qcmt_dir / "object_0_box.csv"
    qcmt_obj.write_text(
        valid_row
        + '"# coordinates in metres, xyzw"\n'
        + "0.033,0.1,0,0.5,0,0,0,1,0.2,0.3,0.4\n",
        encoding="utf-8",
    )
    assert bench._is_object_track_csv(qcmt_obj) is True
    assert bench._csv_has_scene_sidecars(qcmt_walk) is True

    # 11d. Multiline quoted CSV comment rows between poses are also skipped cleanly.
    ml_dir = tmp_path / "multiline_quoted_comment"
    ml_dir.mkdir()
    ml_walk = ml_dir / "walk.csv"
    ml_walk.write_text("0,0,0,0,0,0,1,0\n", encoding="utf-8")
    ml_obj = ml_dir / "object_0_box.csv"
    ml_obj.write_text(
        valid_row
        + '"# coordinates in metres\nxyzw"\n'
        + "0.033,0.1,0,0.5,0,0,0,1,0.2,0.3,0.4\n",
        encoding="utf-8",
    )
    assert bench._is_object_track_csv(ml_obj) is True
    assert bench._csv_has_scene_sidecars(ml_walk) is True

    # 12. Strict CSV parsing rejects unterminated quotes and delimiter-only rows,
    #     and a generic `time,a,b,...` header without pose columns is rejected.
    for label, fname, content in (
        ("unterminated_quote", "object_0_box.csv", '0,0,0,0.5,0,0,0,"1\n'),
        ("delimiter_row", "object_0_box.csv", valid_row + ",,,\n"),
        ("empty_fields_8", "object_0_box.csv", valid_row + ",,,,,,,\n"),
        (
            "generic_time_hdr",
            "object_stats.csv",
            "time,a,b,c,d,e,f,g\n0,2,3,4,99,99,99,99\n",
        ),
    ):
        cdir = tmp_path / f"strict_{label}"
        cdir.mkdir()
        w = cdir / "walk.csv"
        w.write_text(robot_csv_txt, encoding="utf-8")
        s = cdir / fname
        s.write_text(content, encoding="utf-8")
        assert bench._is_object_track_csv(s) is False, label
        assert bench._csv_has_scene_sidecars(w) is False, label


@pytest.mark.parametrize(("label", "expected"), [("emr", "emr"), ("{}", "legacy")])
def test_run_one_converts_y_up_scene_motion_before_pipeline_and_eval(
    monkeypatch, tmp_path: Path, label: str, expected: str
) -> None:
    import numpy as np

    from hhtools.core.hierarchy import Hierarchy
    from hhtools.core.motion import Motion
    from hhtools.core.scene import SceneObject
    from hhtools.retarget.frax_backend import scene_pipeline as sp
    from hhtools.robot import loader as robot_loader
    from hhtools.robot import retarget_profile as rprof

    bench = _load_bench_module()
    obj = SceneObject(
        "box",
        np.array([[0.0, 0.5, 0.0]], dtype=np.float32),
        np.array([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32),
    )
    y_motion = Motion(
        name="y_scene",
        hierarchy=Hierarchy.from_parent_indices(["pelvis", "ankle"], [-1, 0]),
        positions=np.array([[[0.0, 1.0, 0.0], [0.0, 0.0, 0.0]]], dtype=np.float32),
        quaternions=np.array([[[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]]], dtype=np.float32),
        framerate=30.0,
        up_axis="Y",
        objects=[obj],
    )

    seen: dict[str, list[Motion]] = {"scaler": [], "pipe_init": [], "pipe_run": [], "eval": []}
    preset = SimpleNamespace(name="toy", meta={}, urdf_path=None)
    robot = SimpleNamespace(preset=preset, zero_configuration=lambda: {})

    class _FakePipe:
        def __init__(self, *args, **kwargs) -> None:
            pass

        @classmethod
        def from_calibration(cls, _robot, motion, *args, **kwargs):
            assert kwargs["frax_config"].profile == expected
            assert kwargs["frax_config"].contact_mode == "off"
            assert kwargs["scene_config"].profile == expected
            seen["pipe_init"].append(motion)
            return cls()

        def run(self, motion):
            seen["pipe_run"].append(motion)
            return SimpleNamespace(
                num_frames=motion.num_frames,
                ik_targets=None,
                meta={"scene_solver": "frax", "frax": {"compile_s": 0.01, "solve_s": 0.02}},
            )

    monkeypatch.setattr(bench, "_resolve_robot_preset", lambda *a, **kw: preset)
    monkeypatch.setattr(robot_loader, "load_robot", lambda _p: robot)
    monkeypatch.setattr(bench, "_load_clip", lambda *a, **kw: (y_motion, "smplx"))
    monkeypatch.setattr(rprof, "default_human_height", lambda *a, **kw: 1.7)
    monkeypatch.setattr(rprof, "bundled_scaler_path", lambda *a, **kw: None)
    monkeypatch.setattr(
        rprof,
        "resolve_retarget_scaler_config",
        lambda *a, **kw: (seen["scaler"].append(kw["motion"]) or SimpleNamespace()),
    )
    monkeypatch.setattr(rprof, "build_feet_stabilizer_config", lambda *a, **kw: None)
    monkeypatch.setattr(rprof, "build_pipeline_config_for_preset", lambda *a, **kw: None)
    monkeypatch.setattr(
        "hhtools.retarget.calibration.resolve_preset_calibration_file",
        lambda *a, **kw: tmp_path / "cal.yaml",
    )
    monkeypatch.setattr(
        "hhtools.retarget.calibration.load_calibration", lambda *a, **kw: SimpleNamespace()
    )
    monkeypatch.setattr(sp, "FraxScenePipeline", _FakePipe)
    monkeypatch.setattr(
        bench,
        "evaluate_retargeted_motion",
        lambda *a, **kw: (
            seen["eval"].append(kw["source_motion"])
            or EMREvalResult(
                clip_name="y_scene",
                robot_name="toy",
                num_frames=1,
                fps=30.0,
                contact_source="source_h2r",
                raw_targets_provided=False,
            )
        ),
    )

    bench._run_one(
        "toy",
        tmp_path / "y_scene.pkl",
        label,
        max_frames=None,
        self_collision_stride=4,
    )

    assert len(seen["scaler"]) == 1
    assert len(seen["pipe_init"]) == 1
    assert len(seen["pipe_run"]) == 2
    assert len(seen["eval"]) == 1
    for m in (*seen["scaler"], *seen["pipe_init"], *seen["pipe_run"], *seen["eval"]):
        assert m.up_axis == "Z"
        assert float(m.positions[0, 0, 2]) == pytest.approx(1.0)
        assert float(m.objects[0].positions[0, 2]) == pytest.approx(0.5)


def test_load_clip_propagates_omnicontact_errors_instead_of_dropping_objects(
    monkeypatch, tmp_path: Path
) -> None:
    from hhtools.cli import retarget as cli_retarget
    from hhtools.io import base as io_base

    bench = _load_bench_module()
    cap_dir = tmp_path / "omni_cap"
    cap_dir.mkdir()
    actor_bvh = cap_dir / "motion_actor.bvh"
    actor_bvh.write_text("HIERARCHY\n", encoding="utf-8")

    monkeypatch.setattr(
        cli_retarget,
        "_load_motion_any",
        lambda _p: (_ for _ in ()).throw(ValueError("unsupported capture unit")),
    )
    monkeypatch.setattr(
        io_base,
        "load_motion",
        lambda _p: (_ for _ in ()).throw(AssertionError("must not fall back to generic BVH")),
    )
    with pytest.raises(ValueError, match="unsupported capture unit"):
        bench._load_clip(actor_bvh, max_frames=None)

    # Non-empty object_load_errors recorded by OmniContactAdapter must also raise
    # instead of silently falling through as a zero-object flat clip.
    err_motion = SimpleNamespace(
        num_frames=2,
        objects=[],
        terrain=None,
        meta={"object_load_errors": ["prop_Box_H_1.csv: no object positions found"]},
    )
    monkeypatch.setattr(cli_retarget, "_load_motion_any", lambda _p: err_motion)
    with pytest.raises(ValueError, match="prop_Box_H_1.csv"):
        bench._load_clip(actor_bvh, max_frames=None)


def test_omnicontact_missing_declared_object_track_is_recorded_and_rejected(tmp_path: Path) -> None:
    import json

    from hhtools.io.datasets.omnicontact import OmniContactAdapter, _object_entries

    cap_dir = tmp_path / "case1"
    cap_dir.mkdir()
    meta = {
        "objects": [
            {
                "object_name": "prop_Box_H_1",
                "published_file": "prop_Box_H_1.csv",
            }
        ]
    }
    missing: list[str] = []
    assert _object_entries(cap_dir, meta, missing_declared=missing) == []
    assert any("prop_Box_H_1.csv" in msg for msg in missing)

    # End-to-end check on a real bundled OmniContact capture with its prop CSV absent.
    bundled_root = (
        Path(__file__).resolve().parents[2] / "assets" / "motions" / "intermimic" / "OmniContact"
    )
    caps = sorted(bundled_root.glob("*/motion_actor.bvh"))
    if not caps:
        pytest.skip("bundled OmniContact capture not present")
    src_cap = caps[0].parent
    dst_cap = tmp_path / "incomplete_omni"
    dst_cap.mkdir()
    for name in ("motion_actor.bvh", "motion_actor.csv", "capture_meta.json"):
        src = src_cap / name
        if src.is_file():
            (dst_cap / name).write_bytes(src.read_bytes())
    raw_meta = json.loads((dst_cap / "capture_meta.json").read_text(encoding="utf-8"))
    declared_file = Path(raw_meta["objects"][0]["published_file"]).name
    assert not (dst_cap / declared_file).exists()

    loaded = OmniContactAdapter(root=dst_cap).load_motion("motion_actor.bvh")
    assert loaded.objects == []
    assert any(declared_file in err for err in (loaded.meta.get("object_load_errors") or []))

    bench = _load_bench_module()
    with pytest.raises(ValueError, match=declared_file):
        bench._load_clip(dst_cap / "motion_actor.bvh", max_frames=2)

    # Complete capture declaring name-only `objects` + matching `object_files` must load
    # cleanly with zero object_load_errors.
    complete_cap = tmp_path / "complete_name_only_omni"
    complete_cap.mkdir()
    for name in ("motion_actor.bvh", "motion_actor.csv", declared_file):
        src = src_cap / name
        if src.is_file():
            (complete_cap / name).write_bytes(src.read_bytes())
    (complete_cap / "capture_meta.json").write_text(
        json.dumps(
            {
                "objects": [{"object_name": "prop_Box_H_1"}],
                "object_files": [declared_file],
            }
        ),
        encoding="utf-8",
    )
    complete_motion, _ = bench._load_clip(complete_cap / "motion_actor.bvh", max_frames=2)
    assert len(complete_motion.objects) == 1
    assert not complete_motion.meta.get("object_load_errors")

    # Name-only `objects` declaration WITHOUT `object_files` must still resolve an
    # existing capture-local prop CSV (matching pre-branch glob discovery).
    (complete_cap / "capture_meta.json").write_text(
        json.dumps({"objects": [{"object_name": "prop_Box_H_1"}]}),
        encoding="utf-8",
    )
    local_motion, _ = bench._load_clip(complete_cap / "motion_actor.bvh", max_frames=2)
    assert len(local_motion.objects) == 1
    assert not local_motion.meta.get("object_load_errors")

    # Dotted object names (`Box.001` vs `prop_Box.001.csv`) must match without stem truncation,
    # and path-traversal labels (`../other/prop_Box_H_1`) must never escape capture_dir.
    dot_dir = tmp_path / "dot_cap"
    dot_dir.mkdir()
    dot_csv = dot_dir / "prop_Box.001.csv"
    dot_csv.write_text("0,0,0,0,0,0,0,1\n", encoding="utf-8")
    missing_dot: list[str] = []
    entries_dot = _object_entries(
        dot_dir,
        {"objects": [{"object_name": "Box.001"}]},
        missing_declared=missing_dot,
    )
    assert len(entries_dot) == 1
    assert entries_dot[0][0] == dot_csv
    assert missing_dot == []

    esc_dir = tmp_path / "empty_cap"
    esc_dir.mkdir()
    missing_esc: list[str] = []
    entries_esc = _object_entries(
        esc_dir,
        {"objects": [{"object_name": "../dot_cap/prop_Box.001"}]},
        missing_declared=missing_esc,
    )
    assert entries_esc == []
    assert any("prop_Box.001" in msg for msg in missing_esc)

    # Capture-local symlink pointing outside capture_dir must be rejected even when listed
    # in object_files and matched by name-only `objects`.
    sym_dir = tmp_path / "sym_cap"
    sym_dir.mkdir()
    sym_link = sym_dir / "prop_Box.001.csv"
    sym_link.symlink_to(dot_csv)
    missing_sym: list[str] = []
    entries_sym = _object_entries(
        sym_dir,
        {
            "objects": [{"object_name": "Box.001"}],
            "object_files": ["prop_Box.001.csv"],
        },
        missing_declared=missing_sym,
    )
    assert entries_sym == []
    assert any("prop_Box.001.csv" in msg for msg in missing_sym)

    # Capture-local alias symlink (`prop_Crate.csv -> prop_042.csv` in the SAME capture_dir)
    # must stay discoverable for name-only `Crate` declarations while pure globs still dedup.
    alias_dir = tmp_path / "alias_cap"
    alias_dir.mkdir()
    real_track = alias_dir / "prop_042.csv"
    real_track.write_text("0,0,0,0,0,0,0,1\n", encoding="utf-8")
    alias_track = alias_dir / "prop_Crate.csv"
    alias_track.symlink_to(real_track)
    missing_alias: list[str] = []
    entries_alias = _object_entries(
        alias_dir,
        {"objects": [{"object_name": "Crate"}]},
        missing_declared=missing_alias,
    )
    assert len(entries_alias) == 1
    assert entries_alias[0][0] == alias_track
    assert missing_alias == []
    assert len(_object_entries(alias_dir, {})) == 1

    # Bare string object name in `objects` paired with `object_files` must resolve without error.
    missing_str: list[str] = []
    entries_str = _object_entries(
        dot_dir,
        {"objects": ["Box.001"], "object_files": ["prop_Box.001.csv"]},
        missing_declared=missing_str,
    )
    assert len(entries_str) == 1
    assert entries_str[0][0] == dot_csv
    assert missing_str == []

    # Pure glob discovery (no metadata declaration) must report escaping symlinks as errors
    # rather than silently returning zero objects and zero errors.
    missing_glob_esc: list[str] = []
    entries_glob_esc = _object_entries(sym_dir, {}, missing_declared=missing_glob_esc)
    assert entries_glob_esc == []
    assert any("prop_Box.001.csv" in msg for msg in missing_glob_esc)

    # Pure glob discovery must also record dangling prop symlinks as errors.
    dang_dir = tmp_path / "dangling_cap"
    dang_dir.mkdir()
    (dang_dir / "prop_missing.csv").symlink_to(dang_dir / "does_not_exist.csv")
    missing_dang: list[str] = []
    entries_dang = _object_entries(dang_dir, {}, missing_declared=missing_dang)
    assert entries_dang == []
    assert any("prop_missing.csv" in msg for msg in missing_dang)

    # Explicit CSV strings in `objects` + `object_files` must deduplicate by resolved path,
    # never dropping a distinct case-sensitive sibling.
    from unittest.mock import patch

    cs_cap = Path("/case_sensitive_cap")
    upper_p = cs_cap / "prop_BOX.csv"
    lower_p = cs_cap / "prop_box.csv"
    missing_cs: list[str] = []
    with (
        patch.object(Path, "is_file", lambda p: p in (upper_p, lower_p)),
        patch.object(Path, "resolve", lambda p: p),
        patch.object(Path, "glob", lambda p, pat: iter(())),
    ):
        entries_cs = _object_entries(
            cs_cap,
            {"objects": ["prop_BOX.csv"], "object_files": ["prop_box.csv", "prop_BOX.csv"]},
            missing_declared=missing_cs,
        )
    assert [p.name for p, _ in entries_cs] == ["prop_BOX.csv", "prop_box.csv"]
    assert missing_cs == []

    # Same physical file referenced with mixed case on a case-insensitive volume must load ONCE.
    same_case_entries = _object_entries(
        dot_dir,
        {"objects": ["prop_Box.001.csv"], "object_files": ["prop_box.001.csv"]},
    )
    if (dot_dir / "prop_box.001.csv").is_file() and (dot_dir / "prop_box.001.csv").samefile(
        dot_csv
    ):
        assert len(same_case_entries) == 1

    # Name-only declarations prefer exact-case matches before case-insensitive fallback so
    # distinct case-sensitive siblings (`BOX` vs `box`) both resolve.
    missing_cs_named: list[str] = []
    with (
        patch.object(Path, "is_file", lambda p: p in (upper_p, lower_p)),
        patch.object(Path, "is_symlink", lambda p: False),
        patch.object(Path, "resolve", lambda p: p),
        patch.object(
            Path,
            "glob",
            lambda p, pat: iter((upper_p, lower_p)) if pat == "prop_*.csv" else iter(()),
        ),
    ):
        entries_cs_named = _object_entries(
            cs_cap,
            {"objects": ["BOX", "box"]},
            missing_declared=missing_cs_named,
        )
    assert [p.name for p, _ in entries_cs_named] == ["prop_BOX.csv", "prop_box.csv"]
    assert missing_cs_named == []

    # Mixed source: exact local match (`prop_BOX.csv`) must win over a case-insensitive
    # `object_files` match (`prop_box.csv`) so both `BOX` and `box` resolve distinctly.
    missing_cs_mixed: list[str] = []
    with (
        patch.object(Path, "is_file", lambda p: p in (upper_p, lower_p)),
        patch.object(Path, "is_symlink", lambda p: False),
        patch.object(Path, "resolve", lambda p: p),
        patch.object(
            Path,
            "glob",
            lambda p, pat: iter((upper_p, lower_p)) if pat == "prop_*.csv" else iter(()),
        ),
    ):
        entries_cs_mixed = _object_entries(
            cs_cap,
            {"objects": ["BOX", "box"], "object_files": ["prop_box.csv"]},
            missing_declared=missing_cs_mixed,
        )
    assert [(p.name, n) for p, n in entries_cs_mixed] == [
        ("prop_BOX.csv", "BOX"),
        ("prop_box.csv", "box"),
    ]
    assert missing_cs_mixed == []

    # Case-insensitive volume: direct lookup for `BOX.csv` hitting `box.csv` must not beat an
    # exact on-disk `prop_BOX.csv` during the exact-case pass.
    ci_dir = tmp_path / "ci_two_files"
    ci_dir.mkdir()
    (ci_dir / "box.csv").write_text("0,0,0,0,0,0,0,1\n", encoding="utf-8")
    (ci_dir / "prop_BOX.csv").write_text("0,0,0,0,0,0,0,1\n", encoding="utf-8")
    for declared_name in ("box.csv", "BOX.csv"):
        missing_ci_two: list[str] = []
        entries_ci_two = _object_entries(
            ci_dir,
            {"objects": ["BOX", "box"], "object_files": [declared_name]},
            missing_declared=missing_ci_two,
        )
        assert [(p.name, n) for p, n in entries_ci_two] == [
            ("prop_BOX.csv", "BOX"),
            ("box.csv", "box"),
        ], declared_name
        assert missing_ci_two == [], declared_name

    # Unconsumed case-mismatched `object_files` entry must still carry true on-disk spelling.
    missing_unconsumed: list[str] = []
    entries_unconsumed = _object_entries(
        ci_dir,
        {"objects": ["BOX"], "object_files": ["BOX.csv"]},
        missing_declared=missing_unconsumed,
    )
    assert [(p.name, n) for p, n in entries_unconsumed] == [
        ("prop_BOX.csv", "BOX"),
        ("box.csv", "box"),
    ]
    assert missing_unconsumed == []

    # Uppercase `.CSV` extension (`BOX.CSV` + `prop_box.csv`) must match stem-aware exact case.
    upper_ext_dir = tmp_path / "upper_ext_cap"
    upper_ext_dir.mkdir()
    (upper_ext_dir / "BOX.CSV").write_text("0,0,0,0,0,0,0,1\n", encoding="utf-8")
    (upper_ext_dir / "prop_box.csv").write_text("0,0,0,0,0,0,0,1\n", encoding="utf-8")
    missing_uext: list[str] = []
    entries_uext = _object_entries(
        upper_ext_dir,
        {"objects": ["BOX", "box"], "object_files": ["prop_box.csv"]},
        missing_declared=missing_uext,
    )
    assert [(p.name, n) for p, n in entries_uext] == [
        ("BOX.CSV", "BOX"),
        ("prop_box.csv", "box"),
    ]
    assert missing_uext == []

    # Case-sensitive dir with both `BOX.CSV` and `box.csv` (same lowercase key) AND
    # uppercase-extension prefixed `prop_BOX.CSV` + `prop_box.csv`.
    cs_uext = Path("/cs_uext_cap")
    box_upper = cs_uext / "BOX.CSV"
    box_lower = cs_uext / "box.csv"
    missing_cs_direct: list[str] = []
    with (
        patch.object(
            Path,
            "iterdir",
            lambda p: iter((box_upper, box_lower)) if p == cs_uext else iter(()),
        ),
        patch.object(Path, "is_file", lambda p: p in (box_upper, box_lower)),
        patch.object(Path, "is_symlink", lambda p: False),
        patch.object(Path, "resolve", lambda p: p),
    ):
        entries_cs_direct = _object_entries(
            cs_uext,
            {"objects": ["BOX", "box"]},
            missing_declared=missing_cs_direct,
        )
    assert [(p.name, n) for p, n in entries_cs_direct] == [
        ("BOX.CSV", "BOX"),
        ("box.csv", "box"),
    ]
    assert missing_cs_direct == []

    pbox_upper = cs_uext / "prop_BOX.CSV"
    pbox_lower = cs_uext / "prop_box.csv"
    missing_cs_pref: list[str] = []
    with (
        patch.object(
            Path,
            "iterdir",
            lambda p: iter((pbox_upper, pbox_lower)) if p == cs_uext else iter(()),
        ),
        patch.object(Path, "is_file", lambda p: p in (pbox_upper, pbox_lower)),
        patch.object(Path, "is_symlink", lambda p: False),
        patch.object(Path, "resolve", lambda p: p),
    ):
        entries_cs_pref = _object_entries(
            cs_uext,
            {"objects": ["BOX", "box"]},
            missing_declared=missing_cs_pref,
        )
    assert [(p.name, n) for p, n in entries_cs_pref] == [
        ("prop_BOX.CSV", "BOX"),
        ("prop_box.csv", "box"),
    ]
    assert missing_cs_pref == []

    # A directory `BOX.CSV` must not mask a valid file `box.csv` during case-insensitive fallback
    # for declared `object_files`, and prefix discovery must keep `prop_` ahead of `object_pose_`.
    missing_dir_mask: list[str] = []
    with (
        patch.object(
            Path,
            "iterdir",
            lambda p: iter((box_upper, box_lower)) if p == cs_uext else iter(()),
        ),
        patch.object(Path, "is_file", lambda p: p == box_lower),
        patch.object(Path, "is_symlink", lambda p: False),
        patch.object(Path, "resolve", lambda p: p),
    ):
        entries_dir_mask = _object_entries(
            cs_uext,
            {"object_files": ["BOX.csv"]},
            missing_declared=missing_dir_mask,
        )
    assert [(p.name, n) for p, n in entries_dir_mask] == [("box.csv", "box")]
    assert missing_dir_mask == []

    prop_crate = cs_uext / "prop_Crate.csv"
    pose_crate = cs_uext / "object_pose_Crate.csv"
    missing_pref_order: list[str] = []
    with (
        patch.object(
            Path,
            "iterdir",
            lambda p: iter((pose_crate, prop_crate)) if p == cs_uext else iter(()),
        ),
        patch.object(Path, "is_file", lambda p: p in (pose_crate, prop_crate)),
        patch.object(Path, "is_symlink", lambda p: False),
        patch.object(Path, "resolve", lambda p: p),
    ):
        entries_pref_order = _object_entries(
            cs_uext,
            {"objects": ["Crate"]},
            missing_declared=missing_pref_order,
        )
    assert [(p.name, n) for p, n in entries_pref_order] == [("prop_Crate.csv", "Crate")]
    assert missing_pref_order == []


@pytest.mark.parametrize(
    ("label", "expected"), [("{}", "legacy"), ("legacy", "legacy"), ("emr", "emr")]
)
def test_bench_r2r_scene_disables_preset_flat_support(monkeypatch, label, expected):
    from hhtools.retarget import robot_to_robot as r2r

    bench = _load_bench_module()
    preset = SimpleNamespace(
        name="target", urdf_path=None, meta={"retarget": {"frax": {"contact_mode": "support"}}}
    )
    target = SimpleNamespace(preset=preset, zero_configuration=lambda: {})
    monkeypatch.setattr(bench, "_resolve_robot_preset", lambda *args: preset)
    monkeypatch.setattr("hhtools.robot.loader.load_robot", lambda _: target)
    source = SimpleNamespace(preset=SimpleNamespace(name="source"))
    motion = SimpleNamespace(terrain=object(), objects=[])
    seen = []

    def solve(*args, frax_config, **kwargs):
        seen.append((frax_config.profile, frax_config.contact_mode))
        return SimpleNamespace(meta={}, ik_targets=None)

    monkeypatch.setattr(r2r, "retarget_robot_to_robot", solve)
    monkeypatch.setattr(
        bench,
        "evaluate_retargeted_motion",
        lambda *args, **kwargs: EMREvalResult("clip", "target", 1, 30, "source_r2r", False),
    )
    bench._run_one_r2r(source, motion, "target", label, self_collision_stride=4)
    assert seen == [(expected, "off")] * 2
