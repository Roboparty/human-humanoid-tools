# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""Lightweight sole-geometry capability probe for FRAX/EMR contact preflight.

Inspects a robot preset's URDF XML (and any configured ``frax_collision.yaml``
override) without importing JAX, FRAX, MuJoCo, or NumPy.  Returns ``False``
only on known absence of usable mapped sole geometry; returns ``None`` when
the preset is an unknown mock or the URDF/override cannot be inspected.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from collections.abc import Mapping
from pathlib import Path
from typing import Any


def _link_name(spec: Any) -> str | None:
    if isinstance(spec, str):
        return spec if spec.strip() else None
    if isinstance(spec, Mapping):
        for key in ("t_body", "link", "body"):
            val = spec.get(key)
            if isinstance(val, str) and val.strip():
                return val
    return None


def foot_seed_links(preset: Any) -> tuple[str, ...]:
    """Return unique mapped left/right foot seed link names for ``preset``.

    Matches :func:`hhtools.retarget.frax_backend.proxies._foot_descendant_links`:
    prefers ``preset.feet.{side}_contact_link`` and falls back to
    ``preset.ik_map.{side}_ankle`` per side.
    """
    if preset is None:
        return ()
    raw_feet = getattr(preset, "feet", None)
    feet = raw_feet if isinstance(raw_feet, Mapping) else {}
    raw_ik = getattr(preset, "ik_map", None)
    ik_map = raw_ik if isinstance(raw_ik, Mapping) else {}

    out: list[str] = []
    seen: set[str] = set()
    for side in ("left", "right"):
        seed = _link_name(feet.get(f"{side}_contact_link")) or _link_name(
            ik_map.get(f"{side}_ankle")
        )
        if seed and seed not in seen:
            seen.add(seed)
            out.append(seed)
    return tuple(out)


def _reachable(seeds: set[str], graph: dict[str, list[str]]) -> set[str]:
    seen = set(seeds)
    stack = list(seeds)
    while stack:
        for link in graph.get(stack.pop(), ()):
            if link not in seen:
                seen.add(link)
                stack.append(link)
    return seen


def _usable(shape: ET.Element) -> bool:
    if shape.tag == "mesh":
        return bool(shape.get("filename", "").strip())
    if shape.tag == "box":
        attrs = shape.get("size", "").split()
        if len(attrs) != 3:
            return False
    elif shape.tag in ("cylinder", "capsule", "sphere"):
        attrs = [shape.get("radius", "")]
        if shape.tag == "cylinder":
            attrs.append(shape.get("length", ""))
    else:
        return False
    try:
        return all(math.isfinite(float(x)) and float(x) > 0.0 for x in attrs)
    except ValueError:
        return False


def _read_urdf(preset: Any) -> ET.Element | None:
    if not any(isinstance(getattr(preset, k, None), Mapping) for k in ("feet", "ik_map")):
        return None
    path = getattr(preset, "urdf_path", None)
    if not path:
        return None
    try:
        root = ET.parse(Path(path)).getroot()
    except (ET.ParseError, OSError, ValueError, TypeError):
        return None
    return root if root.tag == "robot" else None


def has_sole_geometry(preset: Any, *, scene: bool = False) -> bool | None:
    """Check mapped geometry without building the solver. Unknown assets defer to FK.

    Flat contact accepts one supported side. Scenes require every mapped foot and
    use body geometry directly, independent of flat floor-point YAML overrides.
    """
    root = _read_urdf(preset)
    if root is None:
        return None
    children: dict[str, list[str]] = {}
    welded: dict[str, list[str]] = {}
    for joint in root.findall("joint"):
        p, c = joint.find("parent"), joint.find("child")
        if p is None or c is None or not p.get("link") or not c.get("link"):
            continue
        parent, child = p.attrib["link"], c.attrib["link"]
        children.setdefault(parent, []).append(child)
        if joint.get("type") == "fixed":
            welded.setdefault(parent, []).append(child)
            welded.setdefault(child, []).append(parent)

    compiler = root.find("mujoco/compiler")
    discard = compiler is not None and compiler.get("discardvisual", "").lower() == "true"
    tags = ("collision",) if discard else ("collision", "visual")
    links = {link.attrib["name"]: link for link in root.findall("link") if link.get("name")}
    seeds = foot_seed_links(preset)
    supported = []
    candidates: set[str] = set()
    for seed in seeds:
        cluster = _reachable(_reachable({seed}, children), welded) & links.keys()
        candidates.update(cluster)
        supported.append(
            any(
                _usable(shape)
                for name in cluster
                for tag in tags
                for shape in links[name].findall(f"{tag}/geometry/*")
            )
        )
    if scene:
        return bool(supported) and all(supported)
    if any(supported):
        return True

    return _has_floor_override(preset, seeds, candidates)


def _has_floor_override(preset: Any, seeds: tuple[str, ...], candidates: set[str]) -> bool | None:
    # Reuse the solver's parser. Spheres alone never supply floor_points.
    folder = getattr(preset, "root_dir", None)
    if not folder or not candidates:
        return False
    from .collision import COLLISION_FILENAME, load_collision_spec

    override = Path(folder) / COLLISION_FILENAME
    if not override.is_file():
        return False
    import yaml

    try:
        spec = load_collision_spec(override)
    except (OSError, ValueError, TypeError, yaml.YAMLError):
        return None
    soles = set(spec.sole_links) or set(seeds).intersection(spec.spheres)
    return any(spec.floor_points.get(name) for name in soles & candidates)
