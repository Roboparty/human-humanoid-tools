"""Scratch files the MuJoCo scene builders write must not pile up in the robot folder.

Interrupted interaction-mesh runs used to leave ``hhtools_terrain_hfield_*.bin`` and
``hhtools_im_free_*.xml`` files in the user's robot folder: the heightfield file lived there
for the whole solve and was only deleted after it.  Every scratch file now lives only for the
compile that reads it, whichever way the compile ends.
"""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from frax_toy_robot import write_toy_robot  # noqa: E402

from hhtools.core.scene import TerrainHeightfield  # noqa: E402
from hhtools.retarget.interaction_mesh.collision import (  # noqa: E402
    build_collision_model_with_hfield,
)
from hhtools.retarget.interaction_mesh.mujoco_scene import MujocoScene  # noqa: E402

_PROBE_XML = """
<mujoco model="probe">
  <worldbody>
    <body name="probe" pos="0 0 2">
      <freejoint/>
      <geom name="probe_geom" type="sphere" size="0.03" contype="1" conaffinity="1"/>
    </body>
  </worldbody>
</mujoco>
"""

# Valid until compile: the geom names a mesh asset that does not exist.
_BROKEN_XML = """
<mujoco model="broken">
  <worldbody>
    <body name="probe" pos="0 0 2">
      <freejoint/>
      <geom name="probe_geom" type="mesh" mesh="missing_mesh"/>
    </body>
  </worldbody>
</mujoco>
"""



def _terrain(nx: int = 6, ny: int = 5) -> TerrainHeightfield:
    hf = np.linspace(0.0, 0.3, nx * ny, dtype=np.float32).reshape(nx, ny)
    return TerrainHeightfield(
        hf=hf,
        hf_maxmin=np.stack([hf, hf], axis=-1),
        min_point=np.zeros(2, dtype=np.float32),
        dx=0.25,
    )




@pytest.fixture
def private_tempdir(tmp_path: Path, monkeypatch) -> Path:
    """Route ``tempfile`` defaults to an empty folder so stray files there are visible."""

    folder = tmp_path / "system-temp"
    folder.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(folder))
    return folder


# --- collision scene build ---------------------------------------------------------------------


def test_heightfield_scene_leaves_no_files_behind(tmp_path: Path, private_tempdir: Path) -> None:
    robot_dir = tmp_path / "robot"
    robot_dir.mkdir()
    base = mujoco.MjModel.from_xml_string(_PROBE_XML)

    model, tmp_files = build_collision_model_with_hfield(
        base, robot_dir, _terrain(), base_xml=_PROBE_XML, add_ground=True,
    )

    # Nothing survives the call, so nothing is left for the solve that follows.
    assert tmp_files == []
    assert list(robot_dir.iterdir()) == []
    assert list(private_tempdir.iterdir()) == []
    # The compiled model still carries the heights after the file is gone.
    assert model.nhfield == 1
    assert model.hfield_nrow[0] * model.hfield_ncol[0] == 6 * 5
    assert float(np.ptp(model.hfield_data)) > 0.0


def test_strippath_compiler_still_finds_the_heightfield(tmp_path: Path) -> None:
    """``strippath`` reduces the hfield path to its basename, resolved beside the scene XML."""

    robot_dir = tmp_path / "robot"
    robot_dir.mkdir()
    stripped_xml = '<mujoco><compiler strippath="true"/><worldbody/></mujoco>'
    plain_xml = "<mujoco><worldbody/></mujoco>"
    terrain = _terrain()

    stripped, _ = build_collision_model_with_hfield(
        mujoco.MjModel.from_xml_string(stripped_xml), robot_dir, terrain, base_xml=stripped_xml,
    )
    plain, _ = build_collision_model_with_hfield(
        mujoco.MjModel.from_xml_string(plain_xml), robot_dir, terrain, base_xml=plain_xml,
    )

    for field in ("hfield_nrow", "hfield_ncol", "hfield_data", "hfield_size", "geom_pos"):
        assert getattr(stripped, field).tobytes() == getattr(plain, field).tobytes(), field
    assert list(robot_dir.iterdir()) == []


def test_failed_compile_removes_the_heightfield_file(
    tmp_path: Path, private_tempdir: Path
) -> None:
    robot_dir = tmp_path / "robot"
    robot_dir.mkdir()
    base = mujoco.MjModel.from_xml_string(_PROBE_XML)

    with pytest.raises(Exception, match="missing_mesh"):
        build_collision_model_with_hfield(base, robot_dir, _terrain(), base_xml=_BROKEN_XML)

    assert list(robot_dir.iterdir()) == []
    assert list(private_tempdir.iterdir()) == []


def test_unwritable_robot_folder_leaves_nothing_anywhere(
    tmp_path: Path, private_tempdir: Path
) -> None:
    base = mujoco.MjModel.from_xml_string(_PROBE_XML)

    with pytest.raises(OSError):
        build_collision_model_with_hfield(
            base, tmp_path / "does-not-exist", _terrain(), base_xml=_PROBE_XML,
        )

    assert list(private_tempdir.iterdir()) == []


@pytest.mark.parametrize("suffix", [".xml", ".bin"])
def test_close_error_after_allocation_still_removes_the_file(
    tmp_path: Path, monkeypatch, suffix: str
) -> None:
    """If ``close`` releases the descriptor but reports an error, the file is still removed."""

    robot_dir = tmp_path / "robot"
    robot_dir.mkdir()
    base = mujoco.MjModel.from_xml_string(_PROBE_XML)
    make, close = tempfile.mkstemp, os.close
    tracked: set[int] = set()

    def mkstemp(*args, **kwargs):
        fd, name = make(*args, **kwargs)
        if name.endswith(suffix):
            tracked.add(fd)
        return fd, name

    def flaky_close(fd: int) -> None:
        close(fd)
        if fd in tracked:
            tracked.discard(fd)
            raise OSError("simulated close error after release")

    with monkeypatch.context() as patch:
        patch.setattr(tempfile, "mkstemp", mkstemp)
        patch.setattr(os, "close", flaky_close)
        with pytest.raises(OSError, match="simulated close error"):
            build_collision_model_with_hfield(base, robot_dir, _terrain(), base_xml=_PROBE_XML)

    assert list(robot_dir.iterdir()) == []


def test_freejoint_scene_build_leaves_the_robot_folder_unchanged(tmp_path: Path) -> None:
    robot = write_toy_robot(tmp_path / "toy_free", name="toy_free")
    robot_dir = robot.preset.urdf_path.parent
    before = sorted(path.name for path in robot_dir.iterdir())

    scene = MujocoScene.from_robot(robot)
    model, tmp_files = build_collision_model_with_hfield(
        scene.model, robot_dir, _terrain(), base_xml=scene.mjcf_xml, add_ground=True,
    )

    assert scene.model.jnt_type[0] == mujoco.mjtJoint.mjJNT_FREE
    assert model.nhfield == 1 and tmp_files == []
    assert sorted(path.name for path in robot_dir.iterdir()) == before
