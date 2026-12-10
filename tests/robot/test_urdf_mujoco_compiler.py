"""MuJoCo compiler block injection for vendor URDFs."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

from hhtools.robot.urdf_normalize import ensure_mujoco_compiler_block


def test_ensure_mujoco_compiler_block_inserts_mujoco(tmp_path: Path) -> None:
    urdf = tmp_path / "bot.urdf"
    urdf.write_text(
        """<?xml version="1.0"?>
<robot name="bot">
  <link name="base"/>
</robot>
""",
        encoding="utf-8",
    )
    (tmp_path / "meshes").mkdir()
    out = ensure_mujoco_compiler_block(urdf)
    root = ET.parse(out).getroot()
    mujoco = next(child for child in root if child.tag == "mujoco")
    compiler = mujoco.find("compiler")
    assert compiler is not None
    assert compiler.get("meshdir") == "meshes"
    assert compiler.get("discardvisual") == "false"


def test_compile_urdf_preserves_fixed_mount_origin_with_movable_children(tmp_path: Path) -> None:
    """Serialized MJCF XML must preserve non-identity fixed mount transforms for movable children."""
    import numpy as np
    import pytest

    mujoco = pytest.importorskip("mujoco")
    from hhtools.robot.loader import _compile_urdf_file

    inertia = (
        '<inertial><mass value="0.1"/>'
        '<inertia ixx="1e-4" ixy="0" ixz="0" iyy="1e-4" iyz="0" izz="1e-4"/>'
        "</inertial>"
    )
    urdf = tmp_path / "wrist_hand.urdf"
    urdf.write_text(
        f"""<?xml version="1.0"?>
<robot name="wrist_hand">
  <link name="forearm_link">{inertia}</link>
  <link name="wrist_link">{inertia}</link>
  <link name="hand_base">{inertia}</link>
  <link name="finger_link">{inertia}</link>
  <joint name="wrist_joint" type="revolute">
    <parent link="forearm_link"/><child link="wrist_link"/>
    <origin xyz="0 0 0" rpy="0 0 0"/>
    <axis xyz="0 1 0"/>
    <limit lower="-1.0" upper="1.0" effort="1" velocity="1"/>
  </joint>
  <joint name="hand_mount" type="fixed">
    <parent link="wrist_link"/><child link="hand_base"/>
    <origin xyz="0.066 -0.028 0.0" rpy="3.14159265 -1.57079633 0"/>
  </joint>
  <joint name="finger_joint" type="revolute">
    <parent link="hand_base"/><child link="finger_link"/>
    <origin xyz="0.02 0.01 0.03" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="0" upper="1.5" effort="1" velocity="1"/>
  </joint>
</robot>
""",
        encoding="utf-8",
    )

    mj_model, mjcf_xml = _compile_urdf_file(urdf)
    data_orig = mujoco.MjData(mj_model)
    mujoco.mj_forward(mj_model, data_orig)

    # Re-compiling the serialized MJCF XML (as MujocoScene does) must preserve
    # the exact downstream movable finger world pose despite the intermediate
    # fixed mount joint (which fails if spec.to_xml() is called after spec.compile()).
    reloaded = mujoco.MjModel.from_xml_string(mjcf_xml)
    data_reloaded = mujoco.MjData(reloaded)
    mujoco.mj_forward(reloaded, data_reloaded)

    bid_orig = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "finger_link")
    bid_reloaded = mujoco.mj_name2id(reloaded, mujoco.mjtObj.mjOBJ_BODY, "finger_link")
    assert bid_orig >= 0 and bid_reloaded >= 0
    # rpy=(pi, -pi/2, 0) maps local (0.02, 0.01, 0.03) -> wrist offset (0.03, -0.01, 0.02).
    expected_pos = np.array([0.096, -0.038, 0.02])
    np.testing.assert_allclose(data_orig.xpos[bid_orig], expected_pos, atol=1e-5)
    np.testing.assert_allclose(data_reloaded.xpos[bid_reloaded], expected_pos, atol=1e-5)
    np.testing.assert_allclose(data_reloaded.xmat[bid_reloaded], data_orig.xmat[bid_orig], atol=1e-5)
