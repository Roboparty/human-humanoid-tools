# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for CLI NPZ overwrite safety, NPZ schema, R2R scene reload, and contracts."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import typer
from pydantic import ValidationError

from hhtools.cli.retarget import (
    _resolve_cli_output_path,
    _validate_cli_output_against_inputs,
)
from hhtools.contracts.execution import AgentH2RExecutionParameters
from hhtools.contracts.legacy_jobs import JobSpecError, normalize_job_spec
from hhtools.core.motion import Hierarchy, Motion
from hhtools.core.scene import TerrainHeightfield
from hhtools.io.export_bundle import (
    _save_object_track_npz,
    _select_csv_scalar_meta,
    save_robot_npz,
)
from hhtools.io.r2r_export_bundle import clip_has_export_scene, write_r2r_export_bundle
from hhtools.io.r2r_scene import attach_r2r_clip_scene_to_motion, load_r2r_clip_scene
from hhtools.retarget.ik_pipeline import RetargetedMotion
from hhtools.retarget.robot_to_robot import (
    load_source_trajectory,
    trajectory_to_retargeted_motion,
)


def _dummy_retargeted(
    name: str = "jump",
    *,
    meta: dict | None = None,
    n_frames: int = 5,
    n_dof: int = 3,
) -> RetargetedMotion:
    jq = np.zeros((n_frames, 7 + n_dof), dtype=np.float32)
    jq[:, 6] = 1.0  # identity quat xyzw
    return RetargetedMotion(
        name=name,
        joint_q=jq,
        sample_rate=30.0,
        dof_names=tuple(f"dof_{i}" for i in range(n_dof)),
        root_coord_count=7,
        meta=dict(meta or {}),
    )


# --------------------------------------------------------------------------- P0-1: CLI safety
def test_cli_npz_output_rejects_input_overwrite_and_disambiguates_duplicates(
    tmp_path: Path,
) -> None:
    """CLI destination planner rejects input aliases and disambiguates duplicate clip names."""
    src_walk = tmp_path / "walk.npz"
    sentinel = b"ORIGINAL_SOURCE_MOTION_BYTES"
    src_walk.write_bytes(sentinel)

    # Same directory with matching stem & format must be rejected BEFORE touching disk.
    with pytest.raises(typer.BadParameter, match="overwrite"):
        _validate_cli_output_against_inputs([src_walk], tmp_path, "npz", output_is_file=False)
    assert src_walk.read_bytes() == sentinel

    # Single output file pointing to input itself must be rejected.
    with pytest.raises(typer.BadParameter, match="aliases"):
        _validate_cli_output_against_inputs([src_walk], src_walk, "npz", output_is_file=True)
    assert src_walk.read_bytes() == sentinel

    # Symlink alias must also be rejected.
    sym = tmp_path / "alias.npz"
    sym.symlink_to(src_walk)
    with pytest.raises(typer.BadParameter, match="aliases"):
        _validate_cli_output_against_inputs([src_walk], sym, "npz", output_is_file=True)

    # Duplicate motion names from different input subdirectories must disambiguate cleanly.
    d1, d2, out = tmp_path / "d1", tmp_path / "d2", tmp_path / "out"
    d1.mkdir()
    d2.mkdir()
    out.mkdir()
    f1, f2 = d1 / "a.npz", d2 / "b.npz"
    f1.write_bytes(b"1")
    f2.write_bytes(b"2")
    in_paths, in_keys = _validate_cli_output_against_inputs(
        [f1, f2], out, "npz", output_is_file=False
    )
    used_dests: set[str] = set()
    used_paths: list[Path] = []
    p1 = _resolve_cli_output_path(
        out,
        f1,
        "walk",
        "npz",
        output_is_file=False,
        input_paths=in_paths,
        input_keys=in_keys,
        used_destinations=used_dests,
        used_paths=used_paths,
    )
    p2 = _resolve_cli_output_path(
        out,
        f2,
        "walk",
        "npz",
        output_is_file=False,
        input_paths=in_paths,
        input_keys=in_keys,
        used_destinations=used_dests,
        used_paths=used_paths,
    )
    assert p1 != p2
    assert p1.name == "walk.npz"
    assert p2.name == "walk_d2.npz"


# --------------------------------------------------------------------------- P1-20, P1-21, P2-3
def test_save_robot_npz_rejects_pickle_and_reserved_keys_and_writes_terrain_hf_and_robot_name(
    tmp_path: Path,
) -> None:
    """save_robot_npz rejects object/reserved extra_arrays, writes TerrainHeightfield.hf & robot."""
    ret = _dummy_retargeted(name="jump", meta={"robot": "unitree_g1", "flight_preserved": True})

    # P1-20: object dtype rejected BEFORE destination file is created.
    bad_obj_path = tmp_path / "bad_obj.npz"
    with pytest.raises(ValueError, match="object dtype"):
        save_robot_npz(
            bad_obj_path,
            ret,
            ret.joint_q,
            ret.sample_rate,
            ret.meta,
            extra_arrays={"bad": np.array(["a", {"x": 1}], dtype=object)},
        )
    assert not bad_obj_path.exists()

    # P1-20: reserved key collision rejected BEFORE destination file is created.
    bad_key_path = tmp_path / "bad_key.npz"
    with pytest.raises(ValueError, match="reserved"):
        save_robot_npz(
            bad_key_path,
            ret,
            ret.joint_q,
            ret.sample_rate,
            ret.meta,
            extra_arrays={"joint_q": np.zeros((2, 10), dtype=np.float32)},
        )
    assert not bad_key_path.exists()

    # P1-21 & P2-3: real TerrainHeightfield.hf written to terrain_heights; robot_name vs clip_name!
    hf = np.arange(12, dtype=np.float32).reshape(3, 4) * 0.1
    terrain = TerrainHeightfield(
        hf=hf,
        hf_maxmin=np.stack([hf, hf], axis=-1),
        min_point=np.array([-1.0, -2.0], dtype=np.float32),
        dx=0.05,
    )
    good_path = tmp_path / "jump_out.npz"
    save_robot_npz(
        good_path,
        ret,
        ret.joint_q,
        ret.sample_rate,
        ret.meta,
        robot_name="unitree_g1_dex3",
        terrain_robot=terrain,
    )
    with np.load(good_path, allow_pickle=False) as arc:
        assert str(arc["robot_name"]) == "unitree_g1_dex3"
        assert str(arc["clip_name"]) == "jump"
        assert "terrain_heights" in arc.files
        np.testing.assert_allclose(arc["terrain_heights"], hf, atol=1e-6)
        assert float(arc["terrain_dx"]) == pytest.approx(0.05)


# ----------------------------------------------------------------------- P1-22: flight_preserved
def test_npz_reload_preserves_flight_preserved_flag(tmp_path: Path) -> None:
    """Reloading an exported NPZ preserves flight_preserved and grounding flags."""
    ret = _dummy_retargeted(
        name="airborne_flip",
        meta={"robot": "unitree_g1", "flight_preserved": True, "sole_grounded": True},
    )
    out_npz = tmp_path / "airborne_flip.npz"
    save_robot_npz(out_npz, ret, ret.joint_q, ret.sample_rate, ret.meta, robot_name="unitree_g1")

    traj = load_source_trajectory(out_npz)
    assert traj.meta.get("flight_preserved") is True
    assert traj.meta.get("sole_grounded") is True

    fake_model = SimpleNamespace(preset=SimpleNamespace(name="unitree_g1"))
    reloaded = trajectory_to_retargeted_motion(fake_model, traj, name="airborne_flip")
    assert reloaded.meta.get("flight_preserved") is True
    assert reloaded.meta.get("sole_grounded") is True


# --------------------------------------------------------------------------- P1-23 & P1-24: R2R NPZ
def test_r2r_scene_reload_and_primary_collision_guard_for_npz_tracks(tmp_path: Path) -> None:
    """R2R loads object_*.npz sidecars AND prevents sidecars from overwriting primary trajectory."""
    src_dir = tmp_path / "src_clip"
    src_dir.mkdir()
    ret = _dummy_retargeted(name="object_0_box", meta={"robot": "src_bot", "sole_grounded": True})
    primary_src = src_dir / "object_0_box.npz"
    save_robot_npz(
        primary_src,
        ret,
        ret.joint_q,
        ret.sample_rate,
        ret.meta,
        robot_name="src_bot",
    )
    # Write a disambiguated NPZ object track sidecar (no CSV!).
    obj_track_src = src_dir / "track_object_0_box.npz"
    _save_object_track_npz(
        obj_track_src,
        {
            "name": "box",
            "positions": np.ones((5, 3), dtype=np.float32) * 0.5,
            "quaternions": np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (5, 1)),
            "extents": np.array([0.2, 0.2, 0.2], dtype=np.float32),
            "mesh_filename": "",
            "sample_rate": 30.0,
        },
    )

    # P1-24: scene detection, web preview, and motion attachment all load object_*.npz tracks.
    assert clip_has_export_scene(src_dir, stem="object_0_box", profile="intermimic") is True
    web_scene = load_r2r_clip_scene(
        src_dir,
        profile="intermimic",
        robot_path=primary_src,
        num_frames=5,
        framerate=30.0,
        terrain_loader=lambda p: None,
    )
    assert web_scene is not None and len(web_scene["objects"]) == 1
    assert web_scene["objects"][0]["name"] == "box"

    base_motion = Motion(
        name="object_0_box",
        hierarchy=Hierarchy(bone_names=["root"], parent_names=[None], parent_indices=[-1]),
        positions=np.zeros((5, 1, 3), dtype=np.float32),
        quaternions=np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (5, 1, 1)),
        framerate=30.0,
    )
    attached = attach_r2r_clip_scene_to_motion(
        base_motion,
        src_dir,
        profile="intermimic",
        robot_path=primary_src,
        terrain_loader=lambda p: None,
    )
    assert len(attached.objects) == 1
    assert attached.objects[0].name == "box"

    # P1-23: R2R bundle with stem="object_0_box" must not let sidecar overwrite primary.
    out_root = tmp_path / "r2r_out"
    fake_target = SimpleNamespace(preset=SimpleNamespace(name="tgt_bot"))
    out_dir = write_r2r_export_bundle(
        ret,
        fake_target,
        attached,
        scene_scale_ratio=1.2,
        entry={"source_path": str(primary_src), "upload_profile": "intermimic"},
        out_root=out_root,
        stem="object_0_box",
        fps=None,
        fmt="npz",
        resample_fn=lambda r, f: (r.joint_q, r.sample_rate),
        pack_scene=False,
    )
    assert out_dir.is_dir()
    primary_out = out_dir / "object_0_box.npz"
    sidecar_out = out_dir / "track_object_0_box.npz"
    assert primary_out.is_file()
    assert sidecar_out.is_file()
    with np.load(primary_out, allow_pickle=False) as arc:
        assert "joint_q" in arc.files
        assert str(arc["robot_name"]) == "tgt_bot"
        assert str(arc["clip_name"]) == "object_0_box"
    with np.load(sidecar_out, allow_pickle=False) as arc:
        assert "positions" in arc.files
        assert "joint_q" not in arc.files
        np.testing.assert_allclose(arc["positions"], 0.6, atol=1e-4)


# --------------------------------------------------------------------------- P2-1, P2-2, P2-6
def test_blank_hand_mode_rejected_and_csv_scalar_meta_and_core_imports() -> None:
    """Blank hand modes fail consistently; CSV meta strips nested dicts; slicing uses core."""
    # P2-1: whitespace hand_retarget_mode rejected in execution & legacy-job contracts.
    with pytest.raises(ValidationError):
        AgentH2RExecutionParameters(
            backend="newton",
            run_mode="smoke",
            human_height=1.7,
            foot_clamp_anti_penetration=False,
            retarget_profile="mimic",
            output_format="csv",
            hand_retarget_mode=" ",
        )
    with pytest.raises(JobSpecError):
        normalize_job_spec(
            {
                "kind": "retarget",
                "request": {"backend": "frax", "hand_retarget_mode": " "},
            }
        )

    # P2-2: _select_csv_scalar_meta never dumps nested dicts like frax or execution_provenance.
    csv_meta = _select_csv_scalar_meta(
        {
            "smpl_scale": 0.95,
            "flight_preserved": True,
            "frax": {"profile": "emr", "compile_s": 1.23},
            "execution_provenance": {"backend": "frax"},
            "hand_retarget": {
                "status": "applied",
                "requested_mode": "two_stage",
                "sides": ["right"],
            },
            "object_feedback": {"changed": True, "grasp_feedback_frames": 12},
        },
        backend="frax",
        extra_scalars={"source": "/tmp/a.npz"},
    )
    assert "frax" not in csv_meta
    assert "execution_provenance" not in csv_meta
    assert "hand_retarget" not in csv_meta
    assert "object_feedback" not in csv_meta
    assert csv_meta["hand_retarget_status"] == "applied"
    assert csv_meta["hand_retarget_mode"] == "two_stage"
    assert csv_meta["object_feedback_changed"] == "True"
    assert csv_meta["flight_preserved"] == "True"

    # P2-6: generic frame limiting imports slice_motion_hand_meta from hhtools.core.hand_meta.
    repo_root = Path(__file__).resolve().parents[2]
    for rel in (
        "hhtools/application/motions.py",
        "hhtools/application/retarget.py",
        "hhtools/cli/retarget.py",
    ):
        tree = ast.parse((repo_root / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith("hhtools.retarget.dexterous"), (
                    f"{rel} must not import hhtools.retarget.dexterous for generic frame slicing"
                )
