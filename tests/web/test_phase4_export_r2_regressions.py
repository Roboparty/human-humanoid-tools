# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""Round 2 regression tests for CLI capture protection, R2R safety/timing, NPZ & URDF."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import typer

from hhtools.cli.retarget import _validate_cli_output_against_inputs
from hhtools.core.motion import Hierarchy, Motion
from hhtools.io.export_bundle import (
    _save_object_track_npz,
    identity_resample,
    save_robot_npz,
    write_retarget_export_bundle,
)
from hhtools.io.r2r_export_bundle import (
    _plan_r2r_scene_meshes,
    write_r2r_export_bundle,
)
from hhtools.io.r2r_scene import (
    _is_confined_mesh_file,
    attach_r2r_clip_scene_to_motion,
    load_r2r_clip_scene,
    resolve_object_mesh_path,
)
from hhtools.retarget.ik_pipeline import RetargetedMotion
from hhtools.retarget.robot_to_robot import load_source_trajectory
from hhtools.services.r2r_upload_resolve import (
    detect_r2r_profile,
    enumerate_r2r_clips,
    r2r_clip_ref_for_path,
)
from hhtools.services.robot_asset_inspection import _analyse_urdf


def _dummy_retargeted(
    name: str = "walk",
    *,
    meta: dict | None = None,
    n_frames: int = 10,
    n_dof: int = 3,
    sample_rate: float = 30.0,
) -> RetargetedMotion:
    jq = np.zeros((n_frames, 7 + n_dof), dtype=np.float32)
    jq[:, 6] = 1.0  # xyzw identity quaternion
    jq[:, 0] = np.arange(n_frames, dtype=np.float32) * 0.05
    return RetargetedMotion(
        name=name,
        joint_q=jq,
        sample_rate=sample_rate,
        dof_names=tuple(f"dof_{i}" for i in range(n_dof)),
        root_coord_count=7,
        meta=dict(meta or {}),
    )


def _dummy_motion(name: str = "walk", n_frames: int = 10, fps: float = 30.0) -> Motion:
    return Motion(
        name=name,
        hierarchy=Hierarchy(bone_names=["root"], parent_names=[None], parent_indices=[-1]),
        positions=np.zeros((n_frames, 1, 3), dtype=np.float32),
        quaternions=np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (n_frames, 1, 1)),
        framerate=fps,
    )


def _write_unit_cube_obj(path: Path) -> None:
    path.write_text(
        "v -0.1 -0.1 -0.1\n"
        "v 0.1 -0.1 -0.1\n"
        "v 0.1 0.1 -0.1\n"
        "v -0.1 0.1 -0.1\n"
        "v -0.1 -0.1 0.1\n"
        "v 0.1 -0.1 0.1\n"
        "v 0.1 0.1 0.1\n"
        "v -0.1 0.1 0.1\n"
        "f 1 2 3\nf 1 3 4\nf 5 6 7\nf 5 7 8\n"
        "f 1 2 6\nf 1 6 5\nf 2 3 7\nf 2 7 6\n"
        "f 3 4 8\nf 3 8 7\nf 4 1 5\nf 4 5 8\n",
        encoding="utf-8",
    )


# --------------------------------------------------------------------------- R2 P0-1: OmniContact
def test_cli_protects_omnicontact_actor_bvh_and_prop_tracks(tmp_path: Path) -> None:
    """CLI rejects overwriting motion_actor.bvh or prop tracks inside an OmniContact directory."""
    cap_dir = tmp_path / "omni_clip"
    cap_dir.mkdir()
    actor_bvh = cap_dir / "motion_actor.bvh"
    prop_csv = cap_dir / "object_pose_box.csv"
    meta_json = cap_dir / "capture_meta.json"
    actor_sentinel = b"HIERARCHY\nROOT Hips\n"
    prop_sentinel = b"time,pos_x,pos_y,pos_z\n0,0,0,0\n"
    actor_bvh.write_bytes(actor_sentinel)
    prop_csv.write_bytes(prop_sentinel)
    meta_json.write_text("{}", encoding="utf-8")

    # Directory input: must protect every consumed child file (actor BVH + prop track + meta).
    with pytest.raises(typer.BadParameter, match="aliases"):
        _validate_cli_output_against_inputs([cap_dir], actor_bvh, "bvh", output_is_file=True)
    with pytest.raises(typer.BadParameter, match="aliases"):
        _validate_cli_output_against_inputs([cap_dir], prop_csv, "csv", output_is_file=True)

    # Actor BVH file input inside OmniContact capture: must also protect sibling prop tracks.
    with pytest.raises(typer.BadParameter, match="aliases"):
        _validate_cli_output_against_inputs([actor_bvh], prop_csv, "csv", output_is_file=True)

    # R3 P0-1: external timestamps/timestamp_file declared in capture_meta.json must be protected.
    shared_ts = tmp_path / "shared_timestamps.csv"
    ts_sentinel = b"time\n0.0\n0.033\n"
    shared_ts.write_bytes(ts_sentinel)
    meta_json.write_text('{"timestamp_file": "../shared_timestamps.csv"}', encoding="utf-8")
    with pytest.raises(typer.BadParameter, match="aliases"):
        _validate_cli_output_against_inputs([cap_dir], shared_ts, "csv", output_is_file=True)
    with pytest.raises(typer.BadParameter, match="aliases"):
        _validate_cli_output_against_inputs([actor_bvh], shared_ts, "csv", output_is_file=True)

    assert actor_bvh.read_bytes() == actor_sentinel
    assert prop_csv.read_bytes() == prop_sentinel
    assert shared_ts.read_bytes() == ts_sentinel

    # R4 P0-1: symlinked motion_actor.bvh resolves to target dir; protect target's timestamps too!
    sym_cap = tmp_path / "sym_omni_clip"
    sym_cap.mkdir()
    (sym_cap / "motion_actor.bvh").symlink_to(actor_bvh)
    with pytest.raises(typer.BadParameter, match="aliases"):
        _validate_cli_output_against_inputs([sym_cap], shared_ts, "csv", output_is_file=True)
    with pytest.raises(typer.BadParameter, match="aliases"):
        _validate_cli_output_against_inputs(
            [sym_cap / "motion_actor.bvh"], shared_ts, "csv", output_is_file=True
        )
    assert shared_ts.read_bytes() == ts_sentinel


# --------------------------------------------------------------------------- R2 P0-2: R2R overwrite
def test_r2r_scene_export_refuses_to_delete_or_overwrite_source_directory(tmp_path: Path) -> None:
    """R2R export rejects out_root resolving onto or enclosing the source clip folder."""
    src_dir = tmp_path / "walk"
    src_dir.mkdir()
    ret = _dummy_retargeted(name="walk", meta={"robot": "src_bot", "sole_grounded": True})
    src_npz = src_dir / "walk.npz"
    save_robot_npz(src_npz, ret, ret.joint_q, ret.sample_rate, ret.meta, robot_name="src_bot")
    obj_npz = src_dir / "object_0_box.npz"
    _save_object_track_npz(
        obj_npz,
        {
            "name": "box",
            "positions": np.ones((10, 3), dtype=np.float32) * 0.4,
            "quaternions": np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (10, 1)),
            "extents": np.array([0.2, 0.2, 0.2], dtype=np.float32),
            "mesh_filename": "box.obj",
            "sample_rate": 30.0,
        },
    )
    box_obj = src_dir / "box.obj"
    _write_unit_cube_obj(box_obj)
    orig_src_bytes = src_npz.read_bytes()
    orig_mesh_bytes = box_obj.read_bytes()

    attached = attach_r2r_clip_scene_to_motion(
        _dummy_motion("walk", 10),
        src_dir,
        profile="intermimic",
        robot_path=src_npz,
        terrain_loader=lambda p: None,
    )
    fake_target = SimpleNamespace(preset=SimpleNamespace(name="tgt_bot"))

    # Case 1a: out_root == src_dir with same fmt="npz" rejects before modifying source dir.
    with pytest.raises(ValueError, match="aliases source|overwrite or delete"):
        write_r2r_export_bundle(
            ret,
            fake_target,
            attached,
            scene_scale_ratio=1.0,
            entry={"source_path": str(src_npz), "upload_profile": "intermimic"},
            out_root=src_dir,
            stem="walk",
            fps=None,
            fmt="npz",
            resample_fn=identity_resample,
            pack_scene=False,
        )
    # Source clip directory and all its files must remain completely intact.
    assert src_npz.read_bytes() == orig_src_bytes
    assert obj_npz.is_file()
    assert box_obj.read_bytes() == orig_mesh_bytes

    # Case 1b: out_root == src_dir with DIFFERENT fmt="csv" (primary_path != src_npz) must
    # STILL refuse because shutil.rmtree(clip_dir) would delete the source folder!
    with pytest.raises(ValueError, match="overwrite or delete"):
        write_r2r_export_bundle(
            ret,
            fake_target,
            attached,
            scene_scale_ratio=1.0,
            entry={"source_path": str(src_npz), "upload_profile": "intermimic"},
            out_root=src_dir,
            stem="walk",
            fps=None,
            fmt="csv",
            resample_fn=identity_resample,
            pack_scene=False,
        )
    assert src_npz.read_bytes() == orig_src_bytes
    assert obj_npz.is_file()
    assert box_obj.read_bytes() == orig_mesh_bytes

    # Case 2: out_root == src_dir.parent with stem="walk" (clip_dir resolves to src_dir).
    with pytest.raises(ValueError, match="overwrite or delete"):
        write_r2r_export_bundle(
            ret,
            fake_target,
            attached,
            scene_scale_ratio=1.0,
            entry={"source_path": str(src_npz), "upload_profile": "intermimic"},
            out_root=tmp_path,
            stem="walk",
            fps=None,
            fmt="csv",
            resample_fn=identity_resample,
            pack_scene=False,
        )
    assert src_npz.read_bytes() == orig_src_bytes
    assert box_obj.read_bytes() == orig_mesh_bytes

    # Case 3: scene-free primary destination aliasing source file.
    flat_dir = tmp_path / "flat_only"
    flat_dir.mkdir()
    flat_src = flat_dir / "flat.npz"
    save_robot_npz(flat_src, ret, ret.joint_q, ret.sample_rate, ret.meta, robot_name="src_bot")
    flat_bytes = flat_src.read_bytes()
    with pytest.raises(ValueError, match="aliases source"):
        write_r2r_export_bundle(
            ret,
            fake_target,
            _dummy_motion("flat", 10),
            scene_scale_ratio=1.0,
            entry={"source_path": str(flat_src), "upload_profile": "mimic"},
            out_root=flat_dir,
            stem="flat",
            fps=None,
            fmt="npz",
            resample_fn=identity_resample,
            pack_scene=False,
        )
    assert flat_src.read_bytes() == flat_bytes

    # Case 4 (R3 P0-2): R2R upload_drop + sequence_id fallback without source_path protects primary.
    with pytest.raises(ValueError, match="aliases source"):
        write_r2r_export_bundle(
            ret,
            fake_target,
            _dummy_motion("flat", 10),
            scene_scale_ratio=1.0,
            entry={
                "upload_drop": str(tmp_path),
                "sequence_id": "flat_only/flat.npz",
                "upload_profile": "mimic",
            },
            out_root=flat_dir,
            stem="flat",
            fps=None,
            fmt="npz",
            resample_fn=identity_resample,
            pack_scene=False,
        )
    assert flat_src.read_bytes() == flat_bytes

    # Case 5 (R3 P0-2): H2R export protects source_motion.objects[*].mesh_path before rmtree.
    from hhtools.core.scene import SceneObject
    from hhtools.io.export_bundle import write_retarget_export_bundle

    shared_dir = tmp_path / "h2r_clip"
    shared_dir.mkdir()
    shared_mesh = shared_dir / "chair.obj"
    _write_unit_cube_obj(shared_mesh)
    mesh_bytes = shared_mesh.read_bytes()
    h2r_motion = _dummy_motion("h2r_clip", 10)
    h2r_motion.objects = [
        SceneObject(
            name="chair",
            positions=np.zeros((10, 3), dtype=np.float32),
            quaternions=np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (10, 1)),
            extents=np.array([0.2, 0.2, 0.2], dtype=np.float32),
            mesh_path=str(shared_mesh),
        )
    ]
    with pytest.raises(ValueError, match="overwrite or delete"):
        write_retarget_export_bundle(
            ret,
            fake_target,
            h2r_motion,
            out_root=tmp_path,
            stem="h2r_clip",
            fps=None,
            fmt="npz",
            backend="frax",
            resample_fn=identity_resample,
            pack_scene=False,
        )
    assert shared_mesh.read_bytes() == mesh_bytes

    # Case 6 (R4 P0-2): nested mesh 2 levels under wipe dir with case-differing ancestor!
    nested_dir = shared_dir / "nested" / "sub"
    nested_dir.mkdir(parents=True)
    nested_mesh = nested_dir / "nested_chair.obj"
    _write_unit_cube_obj(nested_mesh)
    nested_bytes = nested_mesh.read_bytes()
    # Reference the mesh through an uppercase alias of "h2r_clip" (two levels above the mesh).
    alias_nested_mesh = tmp_path / "H2R_CLIP" / "nested" / "sub" / "nested_chair.obj"
    h2r_motion.objects[0] = SceneObject(
        name="chair",
        positions=np.zeros((10, 3), dtype=np.float32),
        quaternions=np.tile(np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), (10, 1)),
        extents=np.array([0.2, 0.2, 0.2], dtype=np.float32),
        mesh_path=str(alias_nested_mesh),
    )
    with pytest.raises(ValueError, match="overwrite or delete"):
        write_retarget_export_bundle(
            ret,
            fake_target,
            h2r_motion,
            out_root=tmp_path,
            stem="h2r_clip",
            fps=None,
            fmt="npz",
            backend="frax",
            resample_fn=identity_resample,
            pack_scene=False,
        )
    assert nested_mesh.read_bytes() == nested_bytes


# --------------------------------------------------------------------------- R2 P0-3: mesh safety
def test_r2r_mesh_confinement_and_destination_reservation(tmp_path: Path) -> None:
    """NPZ mesh_filename traversal, non-mesh files, escaping symlinks, & collisions are blocked."""
    secret_file = tmp_path / "secret.txt"
    secret_file.write_text("TOP_SECRET_DATA", encoding="utf-8")
    outside_mesh = tmp_path / "outside.obj"
    _write_unit_cube_obj(outside_mesh)

    src_dir = tmp_path / "clip"
    src_dir.mkdir()
    ret = _dummy_retargeted(name="clip", meta={"robot": "src_bot", "sole_grounded": True})
    primary_src = src_dir / "clip.npz"
    save_robot_npz(primary_src, ret, ret.joint_q, ret.sample_rate, ret.meta, robot_name="src_bot")

    # Malicious NPZ object track trying path traversal to ../secret.txt.
    track_path = src_dir / "object_0_box.npz"
    _save_object_track_npz(
        track_path,
        {
            "name": "box",
            "positions": np.zeros((10, 3), dtype=np.float32),
            "quaternions": np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (10, 1)),
            "extents": np.array([0.2, 0.2, 0.2], dtype=np.float32),
            "mesh_filename": "../secret.txt",
            "sample_rate": 30.0,
        },
    )
    # Symlink inside src_dir escaping to outside.obj.
    escape_sym = src_dir / "escape_cleaned_simplified.obj"
    escape_sym.symlink_to(outside_mesh)

    assert resolve_object_mesh_path(track_path, {"mesh_filename": "../secret.txt"}) is None
    assert resolve_object_mesh_path(track_path, {"mesh_filename": "clip.npz"}) is None
    assert _is_confined_mesh_file(src_dir, escape_sym) is False

    # R3 P0-3: multi-file .gltf meshes are excluded (cannot read external buffers or emit .bin).
    gltf_file = src_dir / "box.gltf"
    gltf_file.write_text('{"asset":{"version":"2.0"}}', encoding="utf-8")
    assert _is_confined_mesh_file(src_dir, gltf_file) is False
    assert resolve_object_mesh_path(track_path, {"mesh_filename": "box.gltf"}) is None

    # R4 P0-3: GLB declaring external buffer URI is rejected; self-contained GLB is allowed.
    import json
    import struct

    import trimesh

    ext_glb_json = json.dumps(
        {"asset": {"version": "2.0"}, "buffers": [{"uri": "../secret.txt", "byteLength": 15}]}
    ).encode("utf-8")
    pad = (-len(ext_glb_json)) % 4
    ext_glb_json += b" " * pad
    ext_glb_bytes = (
        b"glTF"
        + struct.pack("<II", 2, 12 + 8 + len(ext_glb_json))
        + struct.pack("<II", len(ext_glb_json), 0x4E4F534A)
        + ext_glb_json
    )
    evil_glb = src_dir / "evil.glb"
    evil_glb.write_bytes(ext_glb_bytes)
    assert _is_confined_mesh_file(src_dir, evil_glb) is False
    assert resolve_object_mesh_path(track_path, {"mesh_filename": "evil.glb"}) is None

    good_glb = src_dir / "good.glb"
    good_glb.write_bytes(trimesh.creation.box(extents=[0.2, 0.2, 0.2]).export(file_type="glb"))
    assert _is_confined_mesh_file(src_dir, good_glb) is True

    web_scene = load_r2r_clip_scene(
        src_dir,
        profile="intermimic",
        robot_path=primary_src,
        num_frames=10,
        framerate=30.0,
        terrain_loader=lambda p: None,
    )
    assert web_scene is not None
    assert not web_scene["objects"][0].get("mesh_path")
    assert not web_scene["objects"][0].get("mesh_vertices")

    # Re-export must NEVER copy secret.txt or the escaping symlink into the bundle.
    out_root = tmp_path / "export_out"
    fake_target = SimpleNamespace(preset=SimpleNamespace(name="tgt_bot"))
    out_dir = write_r2r_export_bundle(
        ret,
        fake_target,
        _dummy_motion("clip", 10),
        scene_scale_ratio=1.0,
        entry={"source_path": str(primary_src), "upload_profile": "intermimic"},
        out_root=out_root,
        stem="clip",
        fps=None,
        fmt="npz",
        resample_fn=identity_resample,
        pack_scene=False,
    )
    names = {p.name for p in out_dir.iterdir()}
    assert "secret.txt" not in names
    assert "escape_cleaned_simplified.obj" not in names
    assert "outside.obj" not in names

    # Destination reservation: a mesh whose dst collides with a protected output path must raise.
    local_mesh = src_dir / "box.obj"
    _write_unit_cube_obj(local_mesh)
    plan_dir = tmp_path / "plan_test"
    with pytest.raises(ValueError, match="collides"):
        _plan_r2r_scene_meshes(
            plan_dir,
            src_dir,
            "clip",
            protected_paths=[plan_dir / "box.obj"],
            source_robot_path=primary_src,
        )


# --------------------------------------------------------------------------- R2 P1-19: dup mimic
def test_duplicate_mimic_declarations_rejected_and_first_declaration_cycle_caught() -> None:
    """Duplicate <mimic> tags are rejected and first-element cycles cannot be masked."""
    urdf_xml = """
    <robot name="dup_mimic_bot">
      <link name="base_link"/>
      <link name="l_a"/>
      <link name="l_b"/>
      <link name="l_ok"/>
      <joint name="j_ok" type="revolute">
        <parent link="base_link"/><child link="l_ok"/>
        <limit lower="-1.0" upper="1.0" effort="10" velocity="1"/>
      </joint>
      <joint name="j_a" type="revolute">
        <parent link="base_link"/><child link="l_a"/>
        <limit lower="-1.0" upper="1.0" effort="10" velocity="1"/>
        <mimic joint="j_b" multiplier="1.0" offset="0.0"/>
        <mimic joint="j_ok" multiplier="1.0" offset="0.0"/>
      </joint>
      <joint name="j_b" type="revolute">
        <parent link="l_a"/><child link="l_b"/>
        <limit lower="-1.0" upper="1.0" effort="10" velocity="1"/>
        <mimic joint="j_a" multiplier="1.0" offset="0.0"/>
      </joint>
    </robot>
    """
    facts = _analyse_urdf(ET.fromstring(urdf_xml))
    messages = [str(err.message) for err in facts.errors]
    assert any("multiple <mimic>" in m for m in messages), messages
    assert any("cycle" in m.lower() for m in messages), messages


# --------------------------------------------------------------------------- R2 P1-20: writer keys
def test_save_robot_npz_rejects_writer_kwargs_without_truncating_existing_file(
    tmp_path: Path,
) -> None:
    """extra_arrays matching np.savez kwargs fail atomically without truncating existing NPZ."""
    ret = _dummy_retargeted(name="safe", meta={"robot": "g1"})
    dst = tmp_path / "existing.npz"
    sentinel = b"EXISTING_GOOD_NPZ_CONTENT"
    dst.write_bytes(sentinel)

    for bad_key in ("file", "allow_pickle", "args", "kwds", "bad/slash", "../escape"):
        with pytest.raises(ValueError):
            save_robot_npz(
                dst,
                ret,
                ret.joint_q,
                ret.sample_rate,
                ret.meta,
                extra_arrays={bad_key: np.array([1.0], dtype=np.float32)},
            )
        assert dst.read_bytes() == sentinel, f"key {bad_key!r} corrupted existing file"


# --------------------------------------------------------------------------- R2 P1-22 & P2-3
def test_npz_large_meta_preserves_flight_flag_and_target_robot_is_authoritative(
    tmp_path: Path,
) -> None:
    """Oversized metadata preserves flight_preserved and explicit robot_name overrides meta."""
    big_blob = "X" * (1_300_000)
    ret = _dummy_retargeted(
        name="flip",
        meta={
            "robot": "stale_source_robot",
            "flight_preserved": True,
            "sole_grounded": True,
            "huge_custom_field": big_blob,
        },
    )
    out = tmp_path / "flip.npz"
    save_robot_npz(
        out,
        ret,
        ret.joint_q,
        ret.sample_rate,
        ret.meta,
        robot_name="target_robot",
    )

    with np.load(out, allow_pickle=False) as arc:
        assert bool(arc["flight_preserved"]) is True
        assert bool(arc["sole_grounded"]) is True
        assert str(arc["robot_name"]) == "target_robot"
        assert len(str(arc["meta_json"]).encode("utf-8")) <= 512 * 1024

    traj = load_source_trajectory(out)
    assert traj.meta.get("flight_preserved") is True
    assert traj.meta.get("sole_grounded") is True
    assert traj.meta.get("robot") == "target_robot"

    # Also test a hand-crafted archive whose meta_json.npy exceeds the reader's ZIP size cap:
    # reader must skip decompressing meta_json and STILL recover top-level flags + robot_name.
    handcrafted = tmp_path / "oversized_meta.npz"
    np.savez(
        handcrafted,
        hhtools_export=np.array("retarget_v1"),
        joint_q=ret.joint_q,
        dof_names=np.asarray(ret.dof_names, dtype=str),
        sample_rate=np.array(30.0, dtype=np.float64),
        root_quat_format=np.array("xyzw"),
        robot_name=np.array("authoritative_bot"),
        flight_preserved=np.array(True, dtype=np.bool_),
        meta_json=np.array('{"robot": "stale_bot", "pad": "' + ("Z" * 1_200_000) + '"}'),
    )
    traj2 = load_source_trajectory(handcrafted)
    assert traj2.meta.get("flight_preserved") is True
    assert traj2.meta.get("robot") == "authoritative_bot"

    # R3 P2-3: 2,049-char explicit robot_name survives compaction in BOTH robot_name & meta_json.
    import json

    long_robot = "r" * 2049
    out_long = tmp_path / "long_robot.npz"
    save_robot_npz(
        out_long,
        ret,
        ret.joint_q,
        ret.sample_rate,
        ret.meta,
        robot_name=long_robot,
    )
    with np.load(out_long, allow_pickle=False) as arc:
        assert str(arc["robot_name"]) == long_robot
        parsed = json.loads(str(arc["meta_json"]))
        assert parsed["robot"] == long_robot

    # R3 P1-22 & R4 P2-3: 400k ASCII robot_name + 400k clip_name keeps FULL robot_name in
    # BOTH robot_name and meta_json["robot"] while staying <= 524,288 bytes!
    huge_robot = "R" * 400_000
    ret_huge_name = _dummy_retargeted(name="C" * 400_000, meta=ret.meta)
    out_capped = tmp_path / "capped_meta.npz"
    save_robot_npz(
        out_capped,
        ret_huge_name,
        ret_huge_name.joint_q,
        ret_huge_name.sample_rate,
        ret_huge_name.meta,
        robot_name=huge_robot,
    )
    with np.load(out_capped, allow_pickle=False) as arc:
        mj_text = str(arc["meta_json"])
        assert len(mj_text.encode("utf-8")) <= 512 * 1024
        assert str(arc["robot_name"]) == huge_robot
        assert json.loads(mj_text)["robot"] == huge_robot

    # Even a 600k robot_name alone still caps meta_json <= 524,288 UTF-8 bytes unconditionally.
    too_big_robot = "R" * 600_000
    out_capped2 = tmp_path / "capped_meta_600k.npz"
    save_robot_npz(
        out_capped2,
        ret,
        ret.joint_q,
        ret.sample_rate,
        ret.meta,
        robot_name=too_big_robot,
    )
    with np.load(out_capped2, allow_pickle=False) as arc:
        assert len(str(arc["meta_json"]).encode("utf-8")) <= 512 * 1024

    # R4 P1-22: ZIP with small meta_json.npy AND oversized bare meta_json checks & skips the
    # exact bare member (never reading oversized bare member via tiny .npy size!).
    import io
    import zipfile

    dual_npz = tmp_path / "dual_member.npz"
    np.savez(
        dual_npz,
        hhtools_export=np.array("retarget_v1"),
        joint_q=ret.joint_q,
        dof_names=np.asarray(ret.dof_names, dtype=str),
        sample_rate=np.array(30.0, dtype=np.float64),
        root_quat_format=np.array("xyzw"),
        robot_name=np.array("dual_bot"),
        flight_preserved=np.array(True, dtype=np.bool_),
        meta_json=np.array('{"from_npy": "should_not_bypass"}'),
    )
    with zipfile.ZipFile(dual_npz, "a", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("meta_json", ('{"from_bare": "' + ("B" * 5_000_000) + '"}').encode("utf-8"))
    traj_dual = load_source_trajectory(dual_npz)
    assert traj_dual.meta.get("flight_preserved") is True
    assert traj_dual.meta.get("robot") == "dual_bot"
    assert "from_bare" not in traj_dual.meta
    assert "from_npy" not in traj_dual.meta
    del io

    # R3 P1-22 reader: string "False" / "0" grounding flags MUST reload as False, not True!
    str_false = tmp_path / "str_false_flags.npz"
    np.savez(
        str_false,
        hhtools_export=np.array("retarget_v1"),
        joint_q=ret.joint_q,
        dof_names=np.asarray(ret.dof_names, dtype=str),
        sample_rate=np.array(30.0, dtype=np.float64),
        root_quat_format=np.array("xyzw"),
        flight_preserved=np.array("False"),
        sole_grounded=np.array("0"),
        meta_json=np.array('{"flight_preserved": true, "sole_grounded": true}'),
    )
    traj3 = load_source_trajectory(str_false)
    assert traj3.meta.get("flight_preserved") is False
    assert traj3.meta.get("sole_grounded") is False


# --------------------------------------------------------------------------- R2 P1-24: auto upload
def test_r2r_auto_upload_classifies_npz_only_object_folder_as_intermimic(tmp_path: Path) -> None:
    """profile='auto' upload detects robot NPZ + object_*.npz without CSV/OBJ as intermimic."""
    drop = tmp_path / "upload_drop"
    clip = drop / "grasp_box"
    clip.mkdir(parents=True)
    ret = _dummy_retargeted(name="grasp_box", meta={"robot": "src_bot"})
    robot_npz = clip / "grasp_box.npz"
    save_robot_npz(robot_npz, ret, ret.joint_q, ret.sample_rate, ret.meta, robot_name="src_bot")
    _save_object_track_npz(
        clip / "object_0_box.npz",
        {
            "name": "box",
            "positions": np.ones((10, 3), dtype=np.float32) * 0.5,
            "quaternions": np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (10, 1)),
            "extents": np.array([0.2, 0.2, 0.2], dtype=np.float32),
            "mesh_filename": "",
            "sample_rate": 30.0,
        },
    )

    assert detect_r2r_profile(drop) == "intermimic"
    refs = enumerate_r2r_clips(drop, profile="auto")
    assert len(refs) == 1
    assert refs[0].path == robot_npz.resolve()
    assert refs[0].profile == "intermimic"
    assert refs[0].has_scene is True

    direct_ref = r2r_clip_ref_for_path(robot_npz, profile="auto")
    assert direct_ref.profile == "intermimic"
    assert direct_ref.has_scene is True

    # Negative check: a standalone robot trajectory named object_0_box.npz (no actual object track)
    # must still classify as mimic, NOT intermimic.
    solo_drop = tmp_path / "solo_drop"
    solo_drop.mkdir()
    solo_robot = solo_drop / "object_0_box.npz"
    save_robot_npz(solo_robot, ret, ret.joint_q, ret.sample_rate, ret.meta, robot_name="src_bot")
    assert detect_r2r_profile(solo_drop) == "mimic"

    # R3 P1-24: standalone robot CSV named track_object_grasp.csv must NOT turn a flat folder
    # into intermimic or hide sibling robot CSV primaries!
    csv_drop = tmp_path / "csv_flat_drop"
    csv_drop.mkdir()
    csv_body = (
        "# robot: g1\n"
        "time,root_x,root_y,root_z,quat_x,quat_y,quat_z,quat_w,dof_0,dof_1\n"
        "0.0,0,0,1,0,0,0,1,0.1,0.2\n"
    )
    (csv_drop / "walk.csv").write_text(csv_body, encoding="utf-8")
    (csv_drop / "track_object_grasp.csv").write_text(csv_body, encoding="utf-8")
    assert detect_r2r_profile(csv_drop) == "mimic"
    csv_refs = enumerate_r2r_clips(csv_drop, profile="auto")
    assert {r.path.name for r in csv_refs} == {"walk.csv", "track_object_grasp.csv"}
    assert all(r.profile == "mimic" for r in csv_refs)

    # R4 P1-24: discovery and clip_has_export_scene agree on BOTH:
    # (a) headered robot CSV named track_object_0_box.csv -> mimic (has_scene=False)
    # (b) headerless 11-col object track named track_object_0_box.csv -> intermimic (has_scene=True)
    from hhtools.io.r2r_export_bundle import clip_has_export_scene

    robot_named_drop = tmp_path / "robot_named_track_drop"
    robot_named_drop.mkdir()
    (robot_named_drop / "walk.csv").write_text(csv_body, encoding="utf-8")
    (robot_named_drop / "track_object_0_box.csv").write_text(csv_body, encoding="utf-8")
    assert detect_r2r_profile(robot_named_drop) == "mimic"
    assert clip_has_export_scene(robot_named_drop, stem="walk", profile="mimic") is False

    hdrless_obj_drop = tmp_path / "hdrless_obj_drop" / "clip_h"
    hdrless_obj_drop.mkdir(parents=True)
    (hdrless_obj_drop / "clip_h.csv").write_text(csv_body, encoding="utf-8")
    (hdrless_obj_drop / "track_object_0_box.csv").write_text(
        "0.0,0.5,0.5,0.5,0,0,0,1,0.2,0.2,0.2\n0.033333,0.6,0.5,0.5,0,0,0,1,0.2,0.2,0.2\n",
        encoding="utf-8",
    )
    assert detect_r2r_profile(hdrless_obj_drop.parent) == "intermimic"
    assert clip_has_export_scene(hdrless_obj_drop, stem="clip_h", profile="intermimic") is True
    h_refs = enumerate_r2r_clips(hdrless_obj_drop.parent, profile="auto")
    assert len(h_refs) == 1
    assert h_refs[0].path.name == "clip_h.csv"
    assert h_refs[0].profile == "intermimic"


# --------------------------------------------------------------------------- R2 P1-NEW: R2R timing
def test_r2r_export_time_window_and_fps_resample_aligns_object_tracks(tmp_path: Path) -> None:
    """R2R re-export with nonzero t_start and changed fps aligns object poses to exported times."""
    src_dir = tmp_path / "src_timed"
    src_dir.mkdir()
    n_src = 30
    src_fps = 30.0
    ret = _dummy_retargeted(
        name="timed",
        meta={"robot": "src_bot", "sole_grounded": True},
        n_frames=n_src,
        sample_rate=src_fps,
    )
    src_npz = src_dir / "timed.npz"
    save_robot_npz(src_npz, ret, ret.joint_q, ret.sample_rate, ret.meta, robot_name="src_bot")

    # Object x(k) = 0.1 * k at 30 Hz -> at t=0.5s (frame 15), x=1.5; at t=0.5+1/60s, x=1.55.
    obj_pos = np.zeros((n_src, 3), dtype=np.float32)
    obj_pos[:, 0] = np.arange(n_src, dtype=np.float32) * 0.1
    obj_quat = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (n_src, 1))
    _save_object_track_npz(
        src_dir / "object_0_box.npz",
        {
            "name": "box",
            "positions": obj_pos,
            "quaternions": obj_quat,
            "extents": np.array([0.2, 0.2, 0.2], dtype=np.float32),
            "mesh_filename": "",
            "sample_rate": src_fps,
        },
    )

    attached = attach_r2r_clip_scene_to_motion(
        _dummy_motion("timed", n_src, fps=src_fps),
        src_dir,
        profile="intermimic",
        robot_path=src_npz,
        terrain_loader=lambda p: None,
    )
    fake_target = SimpleNamespace(preset=SimpleNamespace(name="tgt_bot"))
    out_dir = write_r2r_export_bundle(
        ret,
        fake_target,
        attached,
        scene_scale_ratio=1.0,
        entry={"source_path": str(src_npz), "upload_profile": "intermimic"},
        out_root=tmp_path / "out_timed",
        stem="timed",
        fps=60.0,
        fmt="npz",
        resample_fn=identity_resample,
        pack_scene=False,
        t_start=0.5,
        t_end=1.0,
    )

    with np.load(out_dir / "timed.npz", allow_pickle=False) as r_arc:
        n_out = int(r_arc["joint_q"].shape[0])
        assert float(r_arc["sample_rate"]) == pytest.approx(60.0)
    with np.load(out_dir / "object_0_box.npz", allow_pickle=False) as o_arc:
        pos_out = np.asarray(o_arc["positions"], dtype=np.float64)
        assert pos_out.shape == (n_out, 3)
        assert float(o_arc["sample_rate"]) == pytest.approx(60.0)
        # Frame 0 corresponds to t_start = 0.5s (frame 15 -> x = 1.5), NOT frame 0 (x = 0.0).
        assert pos_out[0, 0] == pytest.approx(1.5, abs=1e-3)
        # Frame 1 corresponds to t = 0.5 + 1/60s -> linearly interpolated x = 1.55!
        assert pos_out[1, 0] == pytest.approx(1.55, abs=1e-2)
        # Final frame corresponds to the end of [15, 30) -> x = 2.9!
        assert pos_out[-1, 0] == pytest.approx(2.9, abs=1e-2)

    # R3 P1-2: mismatched native rates (30 Hz robot + 10 Hz object) with sub-frame windows!
    mm_dir = tmp_path / "src_mismatch"
    mm_dir.mkdir()
    mm_src = mm_dir / "mm.npz"
    save_robot_npz(mm_src, ret, ret.joint_q, 30.0, ret.meta, robot_name="src_bot")
    # 10 Hz object: frame k at t = 0.1 * k has pos_x = k (so pos_x(t) = 10 * t).
    n_ob = 10
    ob_pos_10 = np.zeros((n_ob, 3), dtype=np.float32)
    ob_pos_10[:, 0] = np.arange(n_ob, dtype=np.float32)
    ob_quat_10 = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (n_ob, 1))
    _save_object_track_npz(
        mm_dir / "object_0_box.npz",
        {
            "name": "box",
            "positions": ob_pos_10,
            "quaternions": ob_quat_10,
            "extents": np.array([0.2, 0.2, 0.2], dtype=np.float32),
            "mesh_filename": "",
            "sample_rate": 10.0,
        },
    )
    mm_attached = attach_r2r_clip_scene_to_motion(
        _dummy_motion("mm", n_src, fps=30.0),
        mm_dir,
        profile="intermimic",
        robot_path=mm_src,
        terrain_loader=lambda p: None,
    )
    # Valid 1-frame robot window [2/30, 3/30): must NOT raise empty window; pos_x = 10*(2/30) = 2/3!
    out_1f = write_r2r_export_bundle(
        ret,
        fake_target,
        mm_attached,
        scene_scale_ratio=1.0,
        entry={"source_path": str(mm_src), "upload_profile": "intermimic"},
        out_root=tmp_path / "out_mm_1f",
        stem="mm",
        fps=None,
        fmt="npz",
        resample_fn=identity_resample,
        pack_scene=False,
        t_start=2.0 / 30.0,
        t_end=3.0 / 30.0,
    )
    with np.load(out_1f / "object_0_box.npz", allow_pickle=False) as o1:
        assert o1["positions"].shape == (1, 3)
        assert float(o1["positions"][0, 0]) == pytest.approx(2.0 / 3.0, abs=1e-4)

    # Window starting at 1/30s: frame 0 must interpolate t=1/30 (pos_x = 1/3), NOT t=0 (pos_x = 0)!
    out_sub = write_r2r_export_bundle(
        ret,
        fake_target,
        mm_attached,
        scene_scale_ratio=1.0,
        entry={"source_path": str(mm_src), "upload_profile": "intermimic"},
        out_root=tmp_path / "out_mm_sub",
        stem="mm",
        fps=None,
        fmt="npz",
        resample_fn=identity_resample,
        pack_scene=False,
        t_start=1.0 / 30.0,
        t_end=10.0 / 30.0,
    )
    with np.load(out_sub / "object_0_box.npz", allow_pickle=False) as osb:
        assert float(osb["positions"][0, 0]) == pytest.approx(1.0 / 3.0, abs=1e-4)

    # R4 P1-2: non-uniform CSV timestamps [0.0, 0.1, 0.3] with pos_x [0, 1, 3] -> at 0.2s, x = 2.0!
    nu_dir = tmp_path / "src_nonuniform_csv"
    nu_dir.mkdir()
    nu_src = nu_dir / "nu.npz"
    save_robot_npz(nu_src, ret, ret.joint_q, 30.0, ret.meta, robot_name="src_bot")
    (nu_dir / "object_0_box.csv").write_text(
        "# object: box\n# frame: retarget_robot\n"
        "time,pos_x,pos_y,pos_z,quat_x,quat_y,quat_z,quat_w,ext_x,ext_y,ext_z\n"
        "0.0,0.0,0.0,0.0,0,0,0,1,0.2,0.2,0.2\n"
        "0.1,1.0,0.0,0.0,0,0,0,1,0.2,0.2,0.2\n"
        "0.3,3.0,0.0,0.0,0,0,0,1,0.2,0.2,0.2\n",
        encoding="utf-8",
    )
    nu_attached = attach_r2r_clip_scene_to_motion(
        _dummy_motion("nu", n_src, fps=30.0),
        nu_dir,
        profile="intermimic",
        robot_path=nu_src,
        terrain_loader=lambda p: None,
    )
    out_nu = write_r2r_export_bundle(
        ret,
        fake_target,
        nu_attached,
        scene_scale_ratio=1.0,
        entry={"source_path": str(nu_src), "upload_profile": "intermimic"},
        out_root=tmp_path / "out_nu",
        stem="nu",
        fps=None,
        fmt="npz",
        resample_fn=identity_resample,
        pack_scene=False,
        t_start=0.2,
        t_end=0.2 + 1.0 / 30.0,
    )
    with np.load(out_nu / "object_0_box.npz", allow_pickle=False) as onu:
        assert float(onu["positions"][0, 0]) == pytest.approx(2.0, abs=1e-4)


# --------------------------------------------------------------------------- R5 P0-1: OmniContact
def test_r5_omnicontact_visited_caps_uses_filesystem_identity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Case-distinct OmniContact symlink dirs (different inodes) must both be traversed."""
    from hhtools.cli.retarget import _collect_protected_input_files
    from hhtools.io import export_bundle as eb

    dir_a = tmp_path / "cap_a"
    dir_b = tmp_path / "cap_b"
    dir_a.mkdir()
    dir_b.mkdir()
    ext_ts = tmp_path / "external_timestamps.txt"
    ext_ts.write_text("0.0\n0.033\n", encoding="utf-8")

    bvh_b = dir_b / "motion_actor.bvh"
    bvh_b.write_text("HIERARCHY\n", encoding="utf-8")
    (dir_b / "capture_meta.json").write_text(
        json.dumps({"timestamps": "../external_timestamps.txt"}),
        encoding="utf-8",
    )
    (dir_a / "motion_actor.bvh").symlink_to(bvh_b)

    # Simulate case-sensitive filesystem collision in _export_path_key (Clip vs clip):
    # even if _export_path_key maps dir_a and dir_b to the same string, visited_caps
    # uses filesystem (st_dev, st_ino) so dir_b/capture_meta.json is still traversed!
    orig_key = eb._export_path_key

    def _folding_key(p: Path) -> str:
        return orig_key(p).replace("cap_b", "cap_a")

    monkeypatch.setattr(eb, "_export_path_key", _folding_key)
    protected, _ = _collect_protected_input_files([dir_a])
    resolved_protected = {p.resolve() for p in protected}
    assert ext_ts.resolve() in resolved_protected
    assert (dir_b / "capture_meta.json").resolve() in resolved_protected


# --------------------------------------------------------------------------- R5 P0-2: Mesh symlink
def test_r5_export_rejects_source_mesh_symlink_inside_clip_dir(tmp_path: Path) -> None:
    """Preflight rejects wiping clip_dir when a source mesh symlink lives inside clip_dir."""
    from hhtools.core.scene import SceneObject

    outside = tmp_path / "outside"
    outside.mkdir()
    real_mesh = outside / "chair.obj"
    real_mesh.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", encoding="utf-8")

    out_root = tmp_path / "exports"
    clip_dir = out_root / "clip_a"
    clip_dir.mkdir(parents=True)
    mesh_link = clip_dir / "chair_link.obj"
    mesh_link.symlink_to(real_mesh)

    sub_link = clip_dir / "meshes_link"
    sub_link.symlink_to(outside, target_is_directory=True)

    src_motion = _dummy_motion("clip_a", 4)
    src_motion.objects = [
        SceneObject(
            name="chair",
            positions=np.zeros((4, 3), dtype=np.float32),
            quaternions=np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (4, 1)),
            extents=np.array([0.2, 0.2, 0.2], dtype=np.float32),
            mesh_path=str(mesh_link),
            scale=1.0,
        )
    ]
    ret = _dummy_retargeted(name="clip_a", meta={"robot": "g1", "sole_grounded": True}, n_frames=4)
    fake_model = SimpleNamespace(preset=SimpleNamespace(name="g1"))

    with pytest.raises(ValueError, match="overwrite or delete"):
        write_retarget_export_bundle(
            ret,
            fake_model,
            src_motion,
            out_root,
            stem="clip_a",
            fps=None,
            fmt="npz",
            backend="frax",
            resample_fn=identity_resample,
            pack_scene=False,
        )
    # Symlink inside clip_dir must remain completely intact!
    assert mesh_link.is_symlink()
    assert mesh_link.resolve() == real_mesh.resolve()

    # Also test a source mesh accessed through a directory symlink inside clip_dir.
    src_motion.objects[0].mesh_path = str(sub_link / "chair.obj")
    with pytest.raises(ValueError, match="overwrite or delete"):
        write_retarget_export_bundle(
            ret,
            fake_model,
            src_motion,
            out_root,
            stem="clip_a",
            fps=None,
            fmt="npz",
            backend="frax",
            resample_fn=identity_resample,
            pack_scene=False,
        )
    assert sub_link.is_symlink()
    assert real_mesh.is_file()


# --------------------------------------------------------------------------- R5 P0-3: R2R preview
def test_r5_r2r_scene_glb_rejects_external_uri_glb_and_gltf(tmp_path: Path) -> None:
    """/api/r2r/scene_glb and object_mesh_glb(confined=True) reject external-URI GLB and .gltf."""
    import struct

    import trimesh
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from hhtools.io.scene_serialize import object_mesh_glb
    from hhtools.web.server.routes.r2r import register_r2r_routes

    clip_dir = tmp_path / "r2r_clip"
    clip_dir.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.bin").write_bytes(b"\x00" * 64)
    (outside / "secret.obj").write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", encoding="utf-8")

    # 1. Valid self-contained GLB.
    valid_glb = clip_dir / "valid_box.glb"
    trimesh.creation.box(extents=(0.2, 0.2, 0.2)).export(str(valid_glb))
    assert object_mesh_glb(SimpleNamespace(mesh_path=str(valid_glb), scale=1.0), confined=True)

    # 2. Malicious GLB referencing external buffer URI.
    evil_json = json.dumps(
        {
            "asset": {"version": "2.0"},
            "buffers": [{"uri": "../outside/secret.bin", "byteLength": 64}],
        }
    ).encode("utf-8")
    pad = (4 - (len(evil_json) % 4)) % 4
    evil_json_padded = evil_json + b" " * pad
    evil_glb = clip_dir / "evil_ext.glb"
    evil_glb.write_bytes(
        b"glTF"
        + struct.pack("<III", 2, 12 + 8 + len(evil_json_padded), len(evil_json_padded))
        + b"JSON"
        + evil_json_padded
    )
    assert (
        object_mesh_glb(SimpleNamespace(mesh_path=str(evil_glb), scale=1.0), confined=True)
        is None
    )

    # 3. Disallowed .gltf referencing external buffer.
    evil_gltf = clip_dir / "evil_ext.gltf"
    evil_gltf.write_bytes(evil_json)
    assert (
        object_mesh_glb(SimpleNamespace(mesh_path=str(evil_gltf), scale=1.0), confined=True)
        is None
    )

    # 4. Escaping symlink inside clip_dir.
    esc_link = clip_dir / "escape.obj"
    esc_link.symlink_to(outside / "secret.obj")

    app = FastAPI()
    fake_state = SimpleNamespace(
        r2r_sources={"tok1": {"clip_dir": str(clip_dir), "source_path": str(clip_dir / "r.npz")}}
    )
    fake_jobs = SimpleNamespace(schedule=lambda *a, **k: None, reserve_slot=lambda *a, **k: None)
    fake_uploads = SimpleNamespace(store=lambda *a, **k: None)
    register_r2r_routes(app, state=fake_state, jobs=fake_jobs, uploads=fake_uploads)
    client = TestClient(app)

    r_ok = client.get("/api/r2r/scene_glb", params={"token": "tok1", "mesh": "valid_box.glb"})
    assert r_ok.status_code == 200
    assert r_ok.content[:4] == b"glTF"

    for bad_name in ("evil_ext.glb", "evil_ext.gltf", "escape.obj", "../outside/secret.obj"):
        r_bad = client.get("/api/r2r/scene_glb", params={"token": "tok1", "mesh": bad_name})
        assert r_bad.status_code == 404, f"expected 404 for {bad_name}, got {r_bad.status_code}"


# --------------------------------------------------------------------------- R5 P1-22: Forged NPY
def test_r5_forged_huge_npy_shape_rejected_without_allocation(tmp_path: Path) -> None:
    """A tiny ZIP entry with a forged huge NPY shape/itemsize must be rejected pre-allocation."""
    import struct
    import zipfile

    from hhtools.retarget.robot_to_robot import (
        _decode_bounded_npy_scalar_str,
        load_source_trajectory,
    )

    def _forged_npy(descr: str, shape_repr: str) -> bytes:
        hdr = f"{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape_repr}, }}\n".encode(
            "latin1"
        )
        return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(hdr)) + hdr + b"\x00" * 16

    # Direct helper checks: forged huge shape, huge itemsize, and object dtype all return None.
    assert (
        _decode_bounded_npy_scalar_str(_forged_npy("<U1", "(1000000000,)"), max_utf8_bytes=4096)
        is None
    )
    assert (
        _decode_bounded_npy_scalar_str(_forged_npy("<U1000000000", "()"), max_utf8_bytes=4096)
        is None
    )
    assert _decode_bounded_npy_scalar_str(_forged_npy("|O", "(1,)"), max_utf8_bytes=4096) is None
    # Valid empty <U0 and valid v3.0 scalar string succeed cleanly.
    assert _decode_bounded_npy_scalar_str(_forged_npy("<U0", "()"), max_utf8_bytes=4096) == ""
    hdr3 = b"{'descr': '<U2', 'fortran_order': False, 'shape': (), }\n"
    raw3 = b"\x93NUMPY\x03\x00" + struct.pack("<I", len(hdr3)) + hdr3 + "ok".encode("utf-32-le")
    assert _decode_bounded_npy_scalar_str(raw3, max_utf8_bytes=4096) == "ok"

    # End-to-end NPZ: forged 1-billion-element meta_json.npy must not allocate and must still
    # recover top-level flight_preserved=True.
    base_npz = tmp_path / "base.npz"
    ret = _dummy_retargeted(
        name="forged",
        meta={"robot": "src_bot", "flight_preserved": True},
        n_frames=4,
    )
    save_robot_npz(base_npz, ret, ret.joint_q, ret.sample_rate, ret.meta, robot_name="src_bot")

    forged_npz = tmp_path / "forged.npz"
    with zipfile.ZipFile(base_npz, "r") as zin, zipfile.ZipFile(forged_npz, "w") as zout:
        for item in zin.infolist():
            if item.filename in {"meta_json", "meta_json.npy"}:
                continue
            zout.writestr(item, zin.read(item.filename))
        zout.writestr("meta_json.npy", _forged_npy("<U1", "(1000000000,)"))

    fake_src_model = SimpleNamespace(dof_names=lambda: list(ret.dof_names))
    traj = load_source_trajectory(forged_npz, source_model=fake_src_model)
    assert traj.joint_q.shape == ret.joint_q.shape
    assert traj.meta.get("flight_preserved") is True


# --------------------------------------------------------------------------- R5 P1-24: CSV comments
def test_r5_robot_csv_comment_precedence_and_corrupt_sidecar(tmp_path: Path) -> None:
    """Exact comment-key parsing preserves robot CSVs and survives non-UTF-8 sidecars."""
    from hhtools.io.r2r_export_bundle import clip_has_export_scene
    from hhtools.io.robot_trajectory_detect import is_robot_export_trajectory

    drop = tmp_path / "comment_drop"
    drop.mkdir()
    csv_body = (
        "\n"
        "# note: object: box\n"
        "# robot: g1\n"
        "time,root_x,root_y,root_z,quat_x,quat_y,quat_z,quat_w,dof_0,dof_1\n"
        "0.0,0,0,1,0,0,0,1,0.1,0.2\n"
    )
    robot_csv = drop / "track_object_0_box.csv"
    robot_csv.write_text(csv_body, encoding="utf-8")

    assert is_robot_export_trajectory(robot_csv) is True
    assert detect_r2r_profile(drop) == "mimic"
    assert clip_has_export_scene(drop, stem="track_object_0_box", profile="mimic") is False
    refs = enumerate_r2r_clips(drop, profile="auto")
    assert [r.path.name for r in refs] == ["track_object_0_box.csv"]

    # Corrupt non-UTF-8 object sidecar must NOT raise UnicodeDecodeError in clip_has_export_scene.
    bad_drop = tmp_path / "corrupt_sidecar_drop"
    bad_drop.mkdir()
    (bad_drop / "walk.csv").write_text(csv_body, encoding="utf-8")
    (bad_drop / "object_0_corrupt.csv").write_bytes(b"\xff\xfe\x00\x80\x81")
    assert detect_r2r_profile(bad_drop) == "mimic"
    assert clip_has_export_scene(bad_drop, stem="walk", profile="mimic") is False


# --------------------------------------------------------------------------- R6 P0-1: Adapter sidecars
def test_r6_cli_protects_holosoma_and_adapter_terrain_sidecars(tmp_path: Path) -> None:
    """CLI input guard must protect Holosoma/PARC/OMOMO terrain and object sidecars."""
    from hhtools.cli.retarget import _resolve_cli_output_path

    clip = tmp_path / "parkour_1"
    clip.mkdir()
    npy_p = clip / "parkour_1.npy"
    pkl_p = clip / "parkour_1.pkl"
    terr_p = clip / "terrain.obj"
    yaml_p = clip / "source.yaml"
    npy_p.write_bytes(b"\x93NUMPY")
    pkl_p.write_bytes(b"terrain-sidecar")
    terr_p.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", encoding="utf-8")
    yaml_p.write_text("clip_layout:\n  terrain_file: terrain.obj\n", encoding="utf-8")

    with pytest.raises(typer.BadParameter, match="aliases an input"):
        _validate_cli_output_against_inputs([npy_p], pkl_p, "pkl", output_is_file=True)

    with pytest.raises(typer.BadParameter, match="would overwrite input"):
        _validate_cli_output_against_inputs([npy_p], clip, "pkl", output_is_file=False)

    # Also verify _resolve_cli_output_path rejects pkl_p directly when given protected sets.
    ps, ks = _validate_cli_output_against_inputs(
        [npy_p], tmp_path / "safe.npz", "npz", output_is_file=True
    )
    assert pkl_p.resolve() in {p.resolve() for p in ps}
    assert terr_p.resolve() in {p.resolve() for p in ps}
    assert yaml_p.resolve() in {p.resolve() for p in ps}
    with pytest.raises(typer.BadParameter, match="aliases an input"):
        _resolve_cli_output_path(
            pkl_p,
            npy_p,
            npy_p.stem,
            "pkl",
            output_is_file=True,
            input_paths=ps,
            input_keys=ks,
            used_destinations=set(),
            used_paths=[],
        )


# --------------------------------------------------------------------------- R6 P0-2: R2R symlink/sidecar
def test_r6_r2r_export_preserves_unres_source_dir_symlink_and_sidecars(tmp_path: Path) -> None:
    """R2R preflight rejects wiping a source dir symlink inside clip_dir or linked sidecars."""
    outside = tmp_path / "outside_src"
    outside.mkdir()
    ret = _dummy_retargeted(name="clip_a", meta={"robot": "src_bot", "sole_grounded": True})
    src_npz = outside / "clip_a.npz"
    save_robot_npz(src_npz, ret, ret.joint_q, ret.sample_rate, ret.meta, robot_name="src_bot")
    obj_csv = outside / "object_0_box.csv"
    obj_csv.write_text(
        "# object: box\n# frame: retarget_robot\n"
        "time,pos_x,pos_y,pos_z,quat_x,quat_y,quat_z,quat_w,ext_x,ext_y,ext_z\n"
        "0.0,0,0,0.5,0,0,0,1,0.2,0.2,0.2\n",
        encoding="utf-8",
    )

    # Case A: entry["clip_dir"] is a directory symlink sitting INSIDE out_root/clip_a.
    out_root = tmp_path / "out_a"
    clip_dir = out_root / "clip_a"
    clip_dir.mkdir(parents=True)
    src_dir_link = clip_dir / "src_dir_link"
    src_dir_link.symlink_to(outside, target_is_directory=True)

    fake_target = SimpleNamespace(preset=SimpleNamespace(name="tgt_bot"))
    with pytest.raises(ValueError, match="overwrite or delete"):
        write_r2r_export_bundle(
            ret,
            fake_target,
            _dummy_motion("clip_a", 10),
            scene_scale_ratio=1.0,
            entry={
                "source_path": str(src_dir_link / "clip_a.npz"),
                "clip_dir": str(src_dir_link),
                "upload_profile": "intermimic",
            },
            out_root=out_root,
            stem="clip_a",
            fps=None,
            fmt="npz",
            resample_fn=identity_resample,
            pack_scene=False,
        )
    assert src_dir_link.is_symlink()

    # Case B: a source object track in outside2 is a symlink whose backing file lives inside clip_b.
    outside2 = tmp_path / "outside_src2"
    outside2.mkdir()
    src_npz2 = outside2 / "clip_b.npz"
    save_robot_npz(src_npz2, ret, ret.joint_q, ret.sample_rate, ret.meta, robot_name="src_bot")
    out_root2 = tmp_path / "out_b"
    clip_dir2 = out_root2 / "clip_b"
    clip_dir2.mkdir(parents=True)
    backing_track = clip_dir2 / "backing_box.csv"
    backing_track.write_text(obj_csv.read_text(encoding="utf-8"), encoding="utf-8")
    (outside2 / "object_0_box.csv").symlink_to(backing_track)

    with pytest.raises(ValueError, match="overwrite or delete"):
        write_r2r_export_bundle(
            ret,
            fake_target,
            _dummy_motion("clip_b", 10),
            scene_scale_ratio=1.0,
            entry={
                "source_path": str(src_npz2),
                "clip_dir": str(outside2),
                "upload_profile": "intermimic",
            },
            out_root=out_root2,
            stem="clip_b",
            fps=None,
            fmt="npz",
            resample_fn=identity_resample,
            pack_scene=False,
        )
    assert backing_track.is_file()


# --------------------------------------------------------------------------- R6 P1-1 & P1-2: CSV edge cases
def test_r6_robot_columns_beat_frame_comment_and_corrupt_sidecars_skipped(tmp_path: Path) -> None:
    """Robot columns beat '# frame: retarget_robot' and corrupt CSV tracks never raise."""
    from hhtools.io.r2r_export_bundle import clip_has_export_scene
    from hhtools.io.robot_trajectory_detect import is_robot_export_trajectory

    drop = tmp_path / "r6_csv"
    drop.mkdir()
    robot_csv = drop / "clip.csv"
    robot_csv.write_text(
        "# frame: retarget_robot\n"
        "time,root_x,root_y,root_z,quat_x,quat_y,quat_z,quat_w,dof_hip\n"
        "0.0,0,0,1,0,0,0,1,0.1\n",
        encoding="utf-8",
    )
    assert is_robot_export_trajectory(robot_csv) is True

    # Header declares ext_x/y/z, but data rows only have 8 columns -> skip without IndexError.
    (drop / "object_0_short.csv").write_text(
        "time,pos_x,pos_y,pos_z,quat_x,quat_y,quat_z,quat_w,ext_x,ext_y,ext_z\n"
        "0.0,0,0,0.5,0,0,0,1\n",
        encoding="utf-8",
    )
    # Single-frame track with invalid '# sample_rate: unknown' -> skip without ValueError.
    (drop / "object_1_badsr.csv").write_text(
        "# sample_rate: unknown\n"
        "time,pos_x,pos_y,pos_z,quat_x,quat_y,quat_z,quat_w\n"
        "0.0,0,0,0.5,0,0,0,1\n",
        encoding="utf-8",
    )
    assert clip_has_export_scene(drop, stem="clip", profile="mimic") is False


# --------------------------------------------------------------------------- R6 P1-4: NPZ scalar flags
def test_r6_npz_bounded_top_level_flags_and_empty_shape_rejected(tmp_path: Path) -> None:
    """Shape (0,) returns None and forged huge top-level flag/metadata headers do not allocate."""
    import struct
    import zipfile

    from hhtools.retarget.robot_to_robot import (
        _decode_bounded_npy_scalar_str,
        load_source_trajectory,
    )

    def _forged_npy(descr: str, shape_repr: str) -> bytes:
        hdr = f"{{'descr': '{descr}', 'fortran_order': False, 'shape': {shape_repr}, }}\n".encode(
            "latin1"
        )
        return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(hdr)) + hdr + b"\x00" * 16

    # Shape (0,) must be rejected (returns None, not "").
    assert _decode_bounded_npy_scalar_str(_forged_npy("<U4", "(0,)"), max_utf8_bytes=4096) is None

    # End-to-end NPZ with forged 1-billion-element flight_preserved/robot_name/sample_rate headers.
    base_npz = tmp_path / "base_r6.npz"
    ret = _dummy_retargeted(name="forged_flags", meta={"robot": "src_bot"}, n_frames=4)
    save_robot_npz(base_npz, ret, ret.joint_q, ret.sample_rate, ret.meta, robot_name="src_bot")

    forged_npz = tmp_path / "forged_flags.npz"
    with zipfile.ZipFile(base_npz, "r") as zin, zipfile.ZipFile(forged_npz, "w") as zout:
        for item in zin.infolist():
            if item.filename in {
                "flight_preserved.npy",
                "sole_grounded.npy",
                "robot_name.npy",
                "sample_rate.npy",
            }:
                continue
            zout.writestr(item, zin.read(item.filename))
        zout.writestr("flight_preserved.npy", _forged_npy("|b1", "(1000000000,)"))
        zout.writestr("sole_grounded.npy", _forged_npy("|b1", "(1000000000,)"))
        zout.writestr("robot_name.npy", _forged_npy("<U1", "(1000000000,)"))
        zout.writestr("sample_rate.npy", _forged_npy("<f8", "(1000000000,)"))

    fake_src_model = SimpleNamespace(dof_names=lambda: list(ret.dof_names))
    traj = load_source_trajectory(forged_npz, source_model=fake_src_model, source_fps=50.0)
    assert traj.joint_q.shape == ret.joint_q.shape
    assert traj.framerate == pytest.approx(50.0)
    assert "flight_preserved" not in traj.meta
