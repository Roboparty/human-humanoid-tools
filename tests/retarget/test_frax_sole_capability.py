# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""Tests for lightweight stdlib sole-geometry capability preflight."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from hhtools.retarget.frax_backend.sole_capability import foot_seed_links, has_sole_geometry
from hhtools.robot.base import RobotPreset


def _write_urdf(tmp_path: Path, body: str, *, name: str = "bot.urdf", header: str = "") -> Path:
    path = tmp_path / name
    path.write_text(f'<?xml version="1.0"?><robot name="bot">{header}{body}</robot>', "utf-8")
    return path


def _preset(
    tmp_path: Path, urdf_path: Path | None, *, feet: dict | None = None, ik_map: dict | None = None
) -> RobotPreset:
    return RobotPreset(
        name="bot",
        display_name="Bot",
        root_dir=tmp_path,
        urdf_path=urdf_path,
        feet=dict(feet or {}),
        ik_map=dict(ik_map or {}),
    )


def test_import_uses_stdlib_only_without_jax() -> None:
    code = (
        "import sys, hhtools.retarget.frax_backend.sole_capability as m; "
        "assert hasattr(m, 'has_sole_geometry') and hasattr(m, 'foot_seed_links'); "
        "assert not ({'jax', 'frax', 'mujoco', 'numpy', 'scipy', 'yaml'} & set(sys.modules))"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_foot_seed_links_prefers_feet_and_falls_back_to_ik_map() -> None:
    preset = SimpleNamespace(
        feet={"left_contact_link": "l_sole"},
        ik_map={"left_ankle": "l_ankle", "right_ankle": {"t_body": "r_ankle"}},
    )
    assert foot_seed_links(preset) == ("l_sole", "r_ankle")
    nested = SimpleNamespace(
        feet={"left_contact_link": ""},
        ik_map={"left_ankle": {"link": "l_foot"}, "right_ankle": {"body": "l_foot"}},
    )
    assert foot_seed_links(nested) == ("l_foot",)
    assert foot_seed_links(None) == ()


def test_urdf_collision_visual_descendant_and_fixed_cluster_support(tmp_path: Path) -> None:
    box_urdf = _write_urdf(
        tmp_path,
        '<link name="pelvis"/><link name="l_foot">'
        '<collision><geometry><box size="0.2 0.1 0.04"/></geometry></collision></link>'
        '<joint name="j1" type="revolute"><parent link="pelvis"/><child link="l_foot"/></joint>',
        name="box.urdf",
    )
    assert has_sole_geometry(_preset(tmp_path, box_urdf, ik_map={"left_ankle": "l_foot"})) is True
    assert has_sole_geometry(_preset(tmp_path, box_urdf)) is False

    sphere_body = (
        '<link name="pelvis"/><link name="r_foot">'
        '<visual><geometry><sphere radius="0.02"/></geometry></visual></link>'
        '<joint name="j1" type="revolute"><parent link="pelvis"/><child link="r_foot"/></joint>'
    )
    vis_urdf = _write_urdf(tmp_path, sphere_body, name="vis.urdf")
    assert has_sole_geometry(_preset(tmp_path, vis_urdf, ik_map={"right_ankle": "r_foot"})) is True
    discard_urdf = _write_urdf(
        tmp_path,
        sphere_body,
        name="discard.urdf",
        header='<mujoco><compiler discardvisual="true"/></mujoco>',
    )
    p_discard = _preset(tmp_path, discard_urdf, ik_map={"right_ankle": "r_foot"})
    assert has_sole_geometry(p_discard) is False

    desc_urdf = _write_urdf(
        tmp_path,
        '<link name="pelvis"/><link name="l_ankle"/><link name="l_toe">'
        '<collision><geometry><mesh filename="toe.stl"/></geometry></collision></link>'
        '<joint name="j1" type="revolute"><parent link="pelvis"/><child link="l_ankle"/></joint>'
        '<joint name="j2" type="revolute"><parent link="l_ankle"/><child link="l_toe"/></joint>',
        name="desc.urdf",
    )
    assert has_sole_geometry(_preset(tmp_path, desc_urdf, ik_map={"left_ankle": "l_ankle"})) is True

    # Geometry on fixed sibling in the same rigid fixed cluster as geometry-less contact_link.
    fix = _write_urdf(
        tmp_path,
        '<link name="pelvis"/><link name="l_ankle"/><link name="l_site"/><link name="l_pad">'
        '<collision><geometry><box size="0.1 0.08 0.02"/></geometry></collision></link>'
        '<joint name="j1" type="revolute"><parent link="pelvis"/><child link="l_ankle"/></joint>'
        '<joint name="j2" type="fixed"><parent link="l_ankle"/><child link="l_site"/></joint>'
        '<joint name="j3" type="fixed"><parent link="l_ankle"/><child link="l_pad"/></joint>',
        name="fixed.urdf",
    )
    assert has_sole_geometry(_preset(tmp_path, fix, feet={"left_contact_link": "l_site"})) is True


def test_urdf_absence_across_revolute_or_degenerate_geometry(tmp_path: Path) -> None:
    urdf = _write_urdf(
        tmp_path,
        '<link name="shin"><collision><geometry><cylinder radius="0.04" length="0.3"/>'
        "</geometry></collision></link>"
        '<link name="l_ankle"><collision><geometry><box size="0 0 0"/></geometry></collision>'
        '</link><link name="l_toe"><collision><geometry><box size="0.1 0.05 0.02"/></geometry>'
        '</collision></link><link name="l_site"/>'
        '<joint name="j1" type="revolute"><parent link="shin"/><child link="l_ankle"/></joint>'
        '<joint name="j2" type="fixed"><parent link="l_ankle"/><child link="l_site"/></joint>'
        '<joint name="j3" type="revolute"><parent link="l_ankle"/><child link="l_toe"/></joint>',
    )
    # Fixed cluster is {l_ankle, l_site}; shin and revolute sibling l_toe stay excluded.
    p = _preset(tmp_path, urdf, feet={"left_contact_link": "l_site"})
    assert has_sole_geometry(p) is False


@pytest.mark.parametrize(
    ("yaml_text", "expected"),
    [
        ("sole_links: [l_ankle]\nfloor_points:\n  l_ankle: [[0.05, 0.0, -0.02]]\n", True),
        (
            "collision_spheres:\n  l_site:\n    - {center: [0, 0, 0], radius: 0.01}\n"
            "floor_points:\n  l_site: [[0.05, 0.0, -0.02]]\n",
            True,
        ),
        (
            "collision_spheres:\n  l_site:\n    - {center: [0, 0, 0], radius: 0.01}\n"
            "sole_links: [l_site]\n",
            False,
        ),
        ("floor_points:\n  l_site: [[0.05, 0.0, -0.02]]\n", False),
        ("sole_links: [pelvis]\nfloor_points:\n  pelvis: [[0.0, 0.0, 0.0]]\n", False),
        (":::[not valid yaml", None),
    ],
)
def test_collision_yaml_override_only_counts_when_used_for_feet(
    tmp_path: Path, yaml_text: str, expected: bool | None
) -> None:
    urdf = _write_urdf(
        tmp_path,
        '<link name="pelvis"/><link name="l_ankle"/><link name="l_site"/>'
        '<joint name="j1" type="revolute"><parent link="pelvis"/><child link="l_ankle"/></joint>'
        '<joint name="j2" type="fixed"><parent link="l_ankle"/><child link="l_site"/></joint>',
    )
    (tmp_path / "frax_collision.yaml").write_text(yaml_text, encoding="utf-8")
    p = _preset(tmp_path, urdf, feet={"left_contact_link": "l_site"})
    assert has_sole_geometry(p) is expected


def test_unknown_mock_missing_or_unreadable_urdf_returns_none(tmp_path: Path) -> None:
    valid_urdf = _write_urdf(tmp_path, '<link name="pelvis"/>')
    bad_xml = tmp_path / "bad.urdf"
    bad_xml.write_text("<robot><link", encoding="utf-8")
    non_robot = tmp_path / "other.urdf"
    non_robot.write_text("<mujoco/>", encoding="utf-8")
    for candidate in (
        None,
        object(),
        MagicMock(),
        MagicMock(urdf_path=valid_urdf),
        SimpleNamespace(urdf_path=valid_urdf),
        _preset(tmp_path, None),
        _preset(tmp_path, tmp_path / "missing.urdf"),
        _preset(tmp_path, tmp_path),
        _preset(tmp_path, bad_xml),
        _preset(tmp_path, non_robot),
    ):
        assert has_sole_geometry(candidate) is None
