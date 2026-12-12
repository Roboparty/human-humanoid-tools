"""``hhtools retarget run`` must not silently flatten terrain/object clips."""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path

import pytest
from click import unstyle
from typer.testing import CliRunner

from hhtools.cli import retarget


def _invoke(tmp_path: Path, *extra: str, clips: tuple[str, ...] = ("clip.npz",)):
    paths = []
    for name in clips:
        clip = tmp_path / name
        clip.write_bytes(b"x")
        paths.append(str(clip))
    output = tmp_path / ("out.csv" if len(paths) == 1 else "out")
    return CliRunner().invoke(
        retarget.app,
        ["run", *paths, "--robot", "toy", "-o", str(output), *extra],
        env={"COLUMNS": "200"},
    )


def _install_toy_robot(tmp_path: Path, monkeypatch, loader, solver_runs: list):
    """A toy robot plus a stub Newton pipeline; the CLI guard itself is not mocked."""
    pytest.importorskip("yourdfpy")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "retarget"))
    from frax_toy_robot import write_toy_robot

    from hhtools.retarget import frax_backend, newton_basic
    from hhtools.retarget.calibration import RobotRetargetCalibration, save_calibration
    from hhtools.retarget.newton_basic import _warp_config
    from hhtools.robot import loader as robot_loader
    from hhtools.robot import registry

    toy = write_toy_robot(tmp_path / "robots" / "toy")
    save_calibration(
        RobotRetargetCalibration(
            robot=toy.preset.name,
            reference="smpl",
            calibrated_joint_q={name: 0.0 for name in toy.dof_names()},
            notes="cli guard fixture",
        ),
        toy.preset.root_dir / "retarget_calibration_smpl.yaml",
    )
    monkeypatch.setattr(frax_backend, "frax_available", lambda: False)
    monkeypatch.setattr(registry, "get", lambda name: toy.preset)
    monkeypatch.setattr(robot_loader, "load_robot", lambda preset, **kwargs: toy)
    monkeypatch.setattr(_warp_config, "configure", lambda *a, **k: None)
    monkeypatch.setattr(retarget, "_load_input_motion", loader)

    class StubPipeline:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def run(self, _motion):
            solver_runs.append(_motion.name)
            raise RuntimeError("stub solver")

    monkeypatch.setitem(newton_basic.__dict__, "NewtonBasicPipeline", StubPipeline)


def test_scene_clip_without_frax_points_to_interaction_mesh(
    tmp_path, monkeypatch, synthetic_terrain_motion
) -> None:
    solver_runs: list = []
    _install_toy_robot(tmp_path, monkeypatch, lambda path: synthetic_terrain_motion, solver_runs)

    result = _invoke(tmp_path)

    output = unstyle(result.output)
    assert result.exit_code == 2
    assert "hhtools retarget interaction-mesh run" in output
    assert solver_runs == []
    assert not (tmp_path / "out.csv").exists()


def test_guard_runs_when_the_scene_clip_is_solved_without_a_pre_scan(
    tmp_path, monkeypatch, synthetic_terrain_motion
) -> None:
    import dataclasses

    plain = dataclasses.replace(synthetic_terrain_motion, name="plain", terrain=None)
    loads: list[str] = []
    solver_runs: list = []

    def loader(path):
        loads.append(Path(path).name)
        return synthetic_terrain_motion if Path(path).name == "b_scene.npz" else plain

    _install_toy_robot(tmp_path, monkeypatch, loader, solver_runs)

    result = _invoke(tmp_path, clips=("a_plain.npz", "b_scene.npz"))

    assert result.exit_code == 2
    assert "hhtools retarget interaction-mesh run" in unstyle(result.output)
    # The plain clip was loaded and solved once; nothing was loaded twice.
    assert loads == ["a_plain.npz", "b_scene.npz"]
    assert solver_runs == ["plain"]


def test_explicit_newton_on_scene_clip_warns_that_the_scene_is_ignored(
    tmp_path, monkeypatch, synthetic_terrain_motion
) -> None:
    solver_runs: list = []
    motion = dataclasses.replace(synthetic_terrain_motion)
    _install_toy_robot(tmp_path, monkeypatch, lambda path: motion, solver_runs)

    result = _invoke(tmp_path, "--backend", "newton")

    output = unstyle(result.output)
    assert "terrain/objects" in output
    assert "ignores" in output
    assert result.exit_code != 2


def test_expand_inputs_scans_bvh_npz_glb_and_ignores_sidecars(
    tmp_path: Path, monkeypatch, synthetic_terrain_motion
) -> None:
    """``hhtools retarget run <dir>`` expands motion files and ignores non-motion sidecars."""
    clip_dir = tmp_path / "mixed_clips"
    clip_dir.mkdir()
    for name in (
        "a.bvh",
        "b.BVH",
        "c.npz",
        "d.glb",
        "e.gltf",
        "mesh.obj",
        "notes.yaml",
        "raw.pkl",
    ):
        (clip_dir / name).write_bytes(b"x")
    nested = clip_dir / "nested"
    nested.mkdir()
    (nested / "ignored.bvh").write_bytes(b"x")

    expanded = retarget._expand_inputs([clip_dir])
    assert [p.name for p in expanded] == ["a.bvh", "b.BVH", "c.npz", "d.glb", "e.gltf"]

    # Empty directory fails cleanly with exit code 2 and updated generic message.
    empty_dir = tmp_path / "empty_clips"
    empty_dir.mkdir()
    res_empty = CliRunner().invoke(
        retarget.app,
        ["run", str(empty_dir), "--robot", "toy", "-o", str(tmp_path / "out_empty")],
        env={"COLUMNS": "200"},
    )
    assert res_empty.exit_code == 2
    assert "No motion inputs to process." in unstyle(res_empty.output)

    # Directory containing only a .bvh file is discovered, passed to the loader, and warns
    # when default --calibration-reference='smpl' is active.
    bvh_dir = tmp_path / "bvh_only"
    bvh_dir.mkdir()
    (bvh_dir / "walk.bvh").write_bytes(b"HIERARCHY\n")
    plain = dataclasses.replace(synthetic_terrain_motion, name="walk", terrain=None)
    loaded: list[str] = []
    solver_runs: list[str] = []

    def loader(path: Path):
        loaded.append(Path(path).name)
        return plain

    _install_toy_robot(tmp_path, monkeypatch, loader, solver_runs)
    res_bvh = CliRunner().invoke(
        retarget.app,
        ["run", str(bvh_dir), "--robot", "toy", "-o", str(tmp_path / "out_bvh")],
        env={"COLUMNS": "200"},
    )
    assert loaded == ["walk.bvh"]
    assert solver_runs == ["walk"]
    assert "--calibration-reference" in unstyle(res_bvh.output)


def test_mixed_frax_run_keeps_flat_defaults_out_of_scenes(
    tmp_path, monkeypatch, synthetic_terrain_motion
) -> None:
    from hhtools.retarget import frax_backend

    flat = dataclasses.replace(synthetic_terrain_motion, name="plain", terrain=None)
    configs = []

    def load(path):
        return synthetic_terrain_motion if "scene" in Path(path).stem else flat

    class StubPipeline:
        def __init__(self, *args, frax_config, **kwargs):
            configs.append(frax_config)

        @classmethod
        def from_calibration(cls, *args, **kwargs):
            return cls(*args, **kwargs)

        def run(self, *args, **kwargs):
            raise RuntimeError("stop after configuration")

    _install_toy_robot(tmp_path, monkeypatch, load, [])
    monkeypatch.setattr(frax_backend, "frax_available", lambda: True)
    monkeypatch.setattr(frax_backend, "missing_frax_dependencies", lambda: ())
    for name in ("FraxPipeline", "FraxScenePipeline"):
        monkeypatch.setitem(vars(frax_backend), name, StubPipeline)
    result = _invoke(tmp_path, "--backend", "frax", clips=("a_scene.npz", "b_flat.npz"))
    assert len(configs) == 2, result.output
    scene, plain = configs
    assert scene.profile == "legacy" and scene.contact_mode == "off"
    assert not scene.window_repair and scene.flat_shank_axis_blend == 0
    assert plain.profile == "emr" and plain.contact_mode == "support"
    assert plain.window_repair and plain.flat_shank_axis_blend == 0.5
