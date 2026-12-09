# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""Shared MuJoCo geometry surface sampling and URDF-to-body mapping helpers.

Lives in :mod:`hhtools.robot` (a lower package layer) so both
:mod:`hhtools.retarget` and :mod:`hhtools.analysis` share identical geometry
conventions without violating package dependency boundaries. All ``mujoco``
imports remain strictly lazy.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "mj_geom_surface_points",
    "urdf_link_to_mj_body",
    "urdf_origin_transform",
]


def _quat_xyzw_to_rotmat(q: NDArray[np.float64]) -> NDArray[np.float64]:
    arr = np.asarray(q, dtype=np.float64)
    norm = np.linalg.norm(arr, axis=-1, keepdims=True)
    safe = np.where(norm > 1e-12, arr / np.maximum(norm, 1e-12), np.array([0.0, 0.0, 0.0, 1.0]))
    x, y, z, w = safe[..., 0], safe[..., 1], safe[..., 2], safe[..., 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    row0 = np.stack([1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)], axis=-1)
    row1 = np.stack([2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)], axis=-1)
    row2 = np.stack([2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)], axis=-1)
    return np.stack([row0, row1, row2], axis=-2)


def _unit_sphere_points(n: int = 64) -> NDArray[np.float64]:
    idx = np.arange(n, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / n)
    theta = np.pi * (1.0 + math.sqrt(5.0)) * idx
    return np.c_[np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)]


def urdf_origin_transform(joint_el: ET.Element) -> NDArray[np.float64]:
    """4x4 homogeneous transform of a URDF ``<joint>``'s ``<origin xyz rpy>``."""
    tx = np.eye(4, dtype=np.float64)
    origin = joint_el.find("origin")
    if origin is None:
        return tx
    xyz_raw = origin.get("xyz")
    if xyz_raw:
        parts = [float(v) for v in xyz_raw.split()]
        if len(parts) == 3:
            tx[:3, 3] = parts
    rpy_raw = origin.get("rpy")
    if rpy_raw:
        parts = [float(v) for v in rpy_raw.split()]
        if len(parts) == 3:
            r, p, y = parts
            cr, sr = math.cos(r), math.sin(r)
            cp, sp = math.cos(p), math.sin(p)
            cy, sy = math.cos(y), math.sin(y)
            tx[:3, :3] = np.array(
                [
                    [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                    [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                    [-sp, cp * sr, cp * cr],
                ],
                dtype=np.float64,
            )
    return tx


def mj_geom_surface_points(mj_model: Any, gid: int) -> NDArray[np.float64]:
    """Surface points of one MuJoCo geom expressed in its owning body frame."""
    import mujoco

    gtype = int(mj_model.geom_type[gid])
    center = np.asarray(mj_model.geom_pos[gid], dtype=np.float64)
    qw, qx, qy, qz = (float(v) for v in mj_model.geom_quat[gid])
    rot = _quat_xyzw_to_rotmat(np.array([qx, qy, qz, qw], dtype=np.float64))
    size = np.asarray(mj_model.geom_size[gid], dtype=np.float64)

    if gtype == int(mujoco.mjtGeom.mjGEOM_MESH):
        mid = int(mj_model.geom_dataid[gid])
        if mid < 0:
            return np.zeros((0, 3), dtype=np.float64)
        start = int(mj_model.mesh_vertadr[mid])
        count = int(mj_model.mesh_vertnum[mid])
        local = np.asarray(mj_model.mesh_vert[start : start + count], dtype=np.float64)
    elif gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
        corners = np.array(
            [(sx, sy, sz) for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)],
            dtype=np.float64,
        )
        local = corners * size[:3]
    elif gtype in (int(mujoco.mjtGeom.mjGEOM_CAPSULE), int(mujoco.mjtGeom.mjGEOM_CYLINDER)):
        radius, half_len = float(size[0]), float(size[1])
        ang = np.linspace(0.0, 2.0 * np.pi, 24, endpoint=False)
        ring = np.c_[radius * np.cos(ang), radius * np.sin(ang)]
        parts = [
            np.c_[ring, np.full(len(ring), -half_len)],
            np.c_[ring, np.full(len(ring), half_len)],
        ]
        if gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            cap = _unit_sphere_points(64) * radius
            poles = np.array(
                [[0.0, 0.0, half_len + radius], [0.0, 0.0, -(half_len + radius)]],
                dtype=np.float64,
            )
            parts.append(cap[cap[:, 2] >= 0.0] + np.array([0.0, 0.0, half_len]))
            parts.append(cap[cap[:, 2] <= 0.0] - np.array([0.0, 0.0, half_len]))
            parts.append(poles)
        local = np.vstack(parts)
    elif gtype in (int(mujoco.mjtGeom.mjGEOM_SPHERE), int(mujoco.mjtGeom.mjGEOM_ELLIPSOID)):
        scale = size[:3] if gtype == int(mujoco.mjtGeom.mjGEOM_ELLIPSOID) else np.full(3, size[0])
        cardinals = np.array(
            [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
            dtype=np.float64,
        )
        local = np.vstack([_unit_sphere_points(96), cardinals]) * scale
    else:
        return np.zeros((0, 3), dtype=np.float64)

    if local.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float64)
    return center + local @ rot.T


def urdf_link_to_mj_body(
    mj_model: Any,
    urdf_path: Path | None,
) -> dict[str, tuple[int, NDArray[np.float64]]]:
    """Map every URDF link name to ``(mj_body_id, T_body_link)`` (handles fixed-joint merging)."""
    import mujoco

    has_free = any(
        int(mj_model.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE)
        for j in range(int(mj_model.njnt))
    )
    out: dict[str, tuple[int, NDArray[np.float64]]] = {}
    for bid in range(mj_model.nbody):
        name = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_BODY, bid)
        if name:
            out[name] = (bid, np.eye(4, dtype=np.float64))

    if urdf_path is None or not Path(urdf_path).is_file():
        return out

    urdf_root = ET.parse(urdf_path).getroot()
    parent_joint: dict[str, ET.Element] = {}
    child_links: set[str] = set()
    for joint in urdf_root.findall("joint"):
        c = joint.find("child")
        if c is not None and c.get("link"):
            cname = str(c.get("link"))
            parent_joint[cname] = joint
            child_links.add(cname)

    root_links = [
        str(el.get("name"))
        for el in urdf_root.findall("link")
        if el.get("name") and str(el.get("name")) not in child_links
    ]
    root_link = root_links[0] if len(root_links) == 1 else None

    for link_el in urdf_root.findall("link"):
        lname = link_el.get("name")
        if not lname or lname in out:
            continue
        cur = str(lname)
        tx = np.eye(4, dtype=np.float64)
        hops = 0
        found_bid = -1
        while hops < 64:
            bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, cur)
            if bid >= 0:
                found_bid = int(bid)
                break
            if cur == root_link and not has_free:
                found_bid = 0
                break
            joint = parent_joint.get(cur)
            if joint is None or str(joint.get("type", "fixed")).lower() != "fixed":
                break
            p = joint.find("parent")
            if p is None or not p.get("link"):
                break
            tx = urdf_origin_transform(joint) @ tx
            cur = str(p.get("link"))
            hops += 1
        if found_bid >= 0:
            out[str(lname)] = (found_bid, tx)
    return out
