"""Foot geometry helpers for retarget (lateral separation, contact links)."""

from __future__ import annotations

import logging
import threading
import weakref
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from hhtools.robot.loader import URDFRobotModel

_log = logging.getLogger(__name__)

_MODEL_LOCKS_GUARD = threading.Lock()
_MODEL_LOCKS_BY_ID: dict[int, Any] = {}
_FALLBACK_LOCK_STRIPES = tuple(threading.RLock() for _ in range(64))


def model_pose_lock(model: object):
    """Return a re-entrant lock with bounded/model-bound lifetime for URDF pose state."""
    lock = getattr(model, "_hhtools_pose_lock", None)
    if lock is not None:
        return lock
    with _MODEL_LOCKS_GUARD:
        lock = getattr(model, "_hhtools_pose_lock", None)
        if lock is not None:
            return lock
        lock = threading.RLock()
        try:
            model._hhtools_pose_lock = lock  # type: ignore[attr-defined]
            return lock
        except (AttributeError, TypeError):
            key = id(model)
            existing = _MODEL_LOCKS_BY_ID.get(key)
            if existing is not None:
                return existing
            try:
                weakref.finalize(model, _MODEL_LOCKS_BY_ID.pop, key, None)
            except TypeError:
                return _FALLBACK_LOCK_STRIPES[key % len(_FALLBACK_LOCK_STRIPES)]
            _MODEL_LOCKS_BY_ID[key] = lock
            return lock


@contextmanager
def model_pose_locks(*models: object) -> Iterator[None]:
    """Acquire ``model_pose_lock`` for multiple models in deterministic order (deadlock-free)."""
    unique: dict[int, Any] = {}
    for m in models:
        if m is None:
            continue
        lk = model_pose_lock(m)
        unique[id(lk)] = lk
    ordered = [unique[k] for k in sorted(unique)]
    acquired: list[Any] = []
    try:
        for lk in ordered:
            lk.acquire()
            acquired.append(lk)
        yield
    finally:
        for lk in reversed(acquired):
            lk.release()


__all__ = [
    "apply_retarget_dof",
    "estimate_min_lateral_foot_separation",
    "foot_mesh_lateral_inner_gap",
    "foot_sole_points_in_ankle_frames",
    "ground_contact_zs",
    "lowest_ankle_z",
    "model_pose_lock",
    "model_pose_locks",
    "pelvis_offset_from_link_transforms",
    "pelvis_offset_in_link_frame",
    "quat_xyzw_to_rotmat",
    "resolve_leg_abduction_joints",
    "robot_rest_hip_above_ankle_m",
    "robot_rest_sole_depth_m",
    "robot_rest_sole_depths_by_side",
    "scene_min_mesh_z",
    "snapshot_configuration",
    "clamp_joint_q_foot_lateral_clearance",
]

_AXIS_TO_IDX = {"X": 0, "Y": 1, "Z": 2}

# Per-robot foot mesh node lists — avoids scanning the full URDF scene each call.
_FOOT_MESH_NODE_CACHE: dict[tuple[str, str], tuple[tuple[str, str], ...]] = {}
_GEOM_VERTEX_CACHE: dict[tuple[str, str], np.ndarray] = {}


def quat_xyzw_to_rotmat(q: np.ndarray) -> np.ndarray:
    """Convert one unit ``xyzw`` quaternion to a float64 rotation matrix."""

    x, y, z, w = (float(q[0]), float(q[1]), float(q[2]), float(q[3]))
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _resolve_ik_link(ik_map: dict[str, Any], canonical: str) -> str | None:
    spec = ik_map.get(canonical)
    if spec is None:
        return None
    if isinstance(spec, str):
        return spec
    if isinstance(spec, dict):
        link = spec.get("link") or spec.get("body")
        return str(link) if link is not None else None
    return str(spec)


def scene_min_mesh_z(scene, root_rot: np.ndarray | None = None) -> float | None:
    """Return the lowest robot mesh Z after an optional root rotation."""

    try:
        import trimesh
    except Exception:
        return None
    rotation = (
        np.eye(3, dtype=np.float64)
        if root_rot is None
        else np.asarray(root_rot, dtype=np.float64)
    )
    root_transform = np.eye(4, dtype=np.float64)
    root_transform[:3, :3] = rotation
    min_z: float | None = None
    for node_name in scene.graph.nodes_geometry:
        mat, geom_name = scene.graph[node_name]
        if geom_name is None:
            continue
        geom = scene.geometry.get(geom_name)
        if not isinstance(geom, trimesh.Trimesh) or geom.is_empty:
            continue
        mat_world = root_transform @ np.asarray(mat, dtype=np.float64)
        vertices = np.asarray(geom.vertices, dtype=np.float64)
        z = (
            mat_world[2, 0] * vertices[:, 0]
            + mat_world[2, 1] * vertices[:, 1]
            + mat_world[2, 2] * vertices[:, 2]
            + mat_world[2, 3]
        ).min()
        if min_z is None or z < min_z:
            min_z = float(z)
    return min_z


def lowest_ankle_z(
    model: URDFRobotModel,
    ik_map: dict[str, Any],
    root_rot: np.ndarray,
) -> float | None:
    """Return the lowest ankle-link origin Z after the root rotation."""

    root_transform = np.eye(4, dtype=np.float64)
    root_transform[:3, :3] = np.asarray(root_rot, dtype=np.float64)
    ankle_zs: list[float] = []
    for canonical in ("left_ankle", "right_ankle"):
        link = _resolve_ik_link(ik_map, canonical)
        if not link:
            continue
        try:
            link_transform = np.asarray(model.urdf.get_transform(link), dtype=np.float64)
        except Exception:
            continue
        ankle_zs.append(float((root_transform @ link_transform)[2, 3]))
    return min(ankle_zs) if ankle_zs else None


def _lowest_ik_link_z(
    model: URDFRobotModel,
    ik_map: dict[str, Any],
    root_rot: np.ndarray,
    slots: tuple[str, ...],
) -> float | None:
    """Return the lowest requested IK link-origin Z after the root rotation."""

    root_transform = np.eye(4, dtype=np.float64)
    root_transform[:3, :3] = np.asarray(root_rot, dtype=np.float64)
    zs: list[float] = []
    for canonical in slots:
        link = _resolve_ik_link(ik_map, canonical)
        if not link:
            continue
        try:
            link_transform = np.asarray(model.urdf.get_transform(link), dtype=np.float64)
        except Exception:
            continue
        zs.append(float((root_transform @ link_transform)[2, 3]))
    return min(zs) if zs else None


def ground_contact_zs(
    model: URDFRobotModel,
    ik_map: dict[str, Any],
    root_rot: np.ndarray,
    *,
    include_mesh: bool = True,
) -> tuple[float | None, float | None]:
    """Return the lowest ``(limb_origin_z, mesh_z)`` in the root frame.

    Link origins and mesh surfaces stay separate because a planted ankle or
    knee origin normally sits above the actual contact surface.
    """

    limb_z = _lowest_ik_link_z(
        model,
        ik_map,
        root_rot,
        ("left_ankle", "right_ankle", "left_knee", "right_knee"),
    )
    mesh_z: float | None = None
    if include_mesh:
        mesh_z = scene_min_mesh_z(model.trimesh_scene(), root_rot)
    return limb_z, mesh_z


def pelvis_offset_in_link_frame(
    model: URDFRobotModel, link: str | None = None,
) -> np.ndarray | None:
    """Offset in ``link``'s frame from its origin up to the hips.

    ``link`` defaults to the URDF root link (the floating base).  Upright
    tests such as the clip floor snap, and the calibration's scale anchor,
    read that origin (or the ``hips`` ik_map link's) as the pelvis.  That
    holds when the URDF is rooted at the pelvis, which covers almost every
    humanoid.  A URDF can also be rooted at foot level: Berkeley Humanoid
    Lite's ``base`` origin sits at the soles with the hip joints ~0.54 m
    above it, so "root above the sole" reads ~0 on every standing frame and
    every joint scale is measured from the feet.

    Returns ``None`` when the link origin sits at or above mid-leg, so callers
    keep reading it exactly as before.  When it lies in the lower half of the
    hip-to-ankle span at the zero configuration, returns the midpoint of the
    ``left_hip`` / ``right_hip`` link origins expressed in ``link``'s frame.
    Leaves the model at the zero configuration.
    """

    ik = dict(model.preset.ik_map or {})
    if not ik:
        return None
    link = link or model.base_link
    with model_pose_lock(model):
        model.apply_configuration(model.zero_configuration())
        names = {link}
        for canonical in ("left_hip", "right_hip", "left_ankle", "right_ankle"):
            name = _resolve_ik_link(ik, canonical)
            if name:
                names.add(name)
        transforms: dict[str, np.ndarray] = {}
        for name in names:
            if name == model.base_link:
                transforms[name] = np.eye(4, dtype=np.float64)
                continue
            try:
                transforms[name] = np.asarray(model.urdf.get_transform(name), dtype=np.float64)
            except Exception:
                continue
    return pelvis_offset_from_link_transforms(transforms, ik, link)


def foot_sole_points_in_ankle_frames(
    model: URDFRobotModel,
) -> dict[str, np.ndarray]:
    """Each foot's mesh points in its ``*_ankle`` ik_map link frame.

    Keys are ``"left"`` / ``"right"``; values are ``(P, 3)`` arrays.  The
    meshes are the ones the clip floor snap measures: the
    ``feet.*_contact_link`` meshes (default: the ankle link).  Only the
    convex hull is kept, which has the same lowest point as the mesh in any
    orientation.  A side is left out when its link or meshes are missing.

    Adding the lowest rotated point to an ankle target's height gives the
    height of that foot's sole; at the zero pose the ankle origin of the
    bundled robots sits 3.5-6 cm above the sole.  Leaves the model at the
    zero configuration.
    """

    ik = dict(model.preset.ik_map or {})
    contact = _foot_contact_link_map(model)
    out: dict[str, np.ndarray] = {}
    with model_pose_lock(model):
        model.apply_configuration(model.zero_configuration())
        scene = model.urdf.scene
        try:
            parents = dict(scene.graph.transforms.parents)
        except Exception:
            parents = {}
        for side in ("left", "right"):
            ankle = _resolve_ik_link(ik, f"{side}_ankle")
            foot = contact.get(side) or ankle
            if not ankle or not foot:
                continue
            try:
                ankle_T = np.asarray(model.urdf.get_transform(ankle), dtype=np.float64)
            except Exception:
                continue
            to_ankle = np.linalg.inv(ankle_T)
            chunks: list[np.ndarray] = []
            # Geometry nodes hanging off the foot link.  Some URDF scenes name
            # their nodes after the mesh file (ASIMOV 1), which the name match in
            # ``_foot_mesh_node_parts`` misses; it stays the fallback.
            parts = [
                (node, scene.graph[node][1])
                for node in scene.graph.nodes_geometry
                if parents.get(node) == foot
            ] or list(_foot_mesh_node_parts(model, foot))
            for node, geom_name in parts:
                if not geom_name:
                    continue
                vertices = _cached_geom_vertices(model, geom_name)
                if vertices is None or vertices.shape[0] == 0:
                    continue
                node_T = to_ankle @ np.asarray(scene.graph.get(node)[0], dtype=np.float64)
                chunks.append(vertices @ node_T[:3, :3].T + node_T[:3, 3])
            if not chunks:
                continue
            points = np.concatenate(chunks, axis=0)
            try:
                import trimesh

                hull = trimesh.convex.convex_hull(points)
                if len(hull.vertices) >= 4:
                    points = np.asarray(hull.vertices, dtype=np.float64)
            except Exception:
                pass
            out[side] = points
    return out


def snapshot_configuration(model: URDFRobotModel) -> dict[str, float]:
    """Capture ``model``'s current actuated joint angles for later restoration."""
    urdf = getattr(model, "urdf", None)
    names = getattr(urdf, "actuated_joint_names", None)
    cfg = getattr(urdf, "cfg", None)
    if names is not None and cfg is not None:
        dof_indices = getattr(urdf, "actuated_dof_indices", None)
        if dof_indices is not None and len(dof_indices) == len(names):
            out: dict[str, float] = {}
            cfg_len = len(cfg)
            for name, idx_list in zip(names, dof_indices, strict=True):
                if isinstance(idx_list, (int, np.integer)):
                    i = int(idx_list)
                elif isinstance(idx_list, (list, tuple, np.ndarray)) and len(idx_list) == 1:
                    i = int(idx_list[0])
                else:
                    continue
                if 0 <= i < cfg_len:
                    out[str(name)] = float(cfg[i])
            if out:
                return out
        if len(names) == len(cfg):
            return {str(n): float(v) for n, v in zip(names, cfg, strict=True)}
    return model.zero_configuration()


def _scene_foot_world_min_z(
    model: URDFRobotModel,
    scene: Any,
    foot_link: str,
    *,
    use_visual_cache: bool,
) -> float | None:
    if scene is None:
        return None
    try:
        parents = dict(scene.graph.transforms.parents)
    except Exception:
        parents = {}
    parts = [
        (node, scene.graph[node][1])
        for node in scene.graph.nodes_geometry
        if parents.get(node) == foot_link
    ]
    if not parts and use_visual_cache:
        parts = list(_foot_mesh_node_parts(model, foot_link))
    if not parts:
        short = foot_link.replace("_link", "")
        parts = [
            (node, scene.graph[node][1])
            for node in scene.graph.nodes_geometry
            if foot_link in node or (short and short in node)
        ]
    min_z: float | None = None
    for node, geom_name in parts:
        if not geom_name:
            continue
        if use_visual_cache:
            vertices = _cached_geom_vertices(model, geom_name)
        else:
            geom = scene.geometry.get(geom_name)
            raw = getattr(geom, "vertices", None)
            vertices = np.asarray(raw, dtype=np.float64) if raw is not None else None
        if vertices is None or vertices.ndim != 2 or vertices.shape[0] == 0:
            continue
        mat = np.asarray(scene.graph.get(node)[0], dtype=np.float64)
        z = float(
            (
                mat[2, 0] * vertices[:, 0]
                + mat[2, 1] * vertices[:, 1]
                + mat[2, 2] * vertices[:, 2]
                + mat[2, 3]
            ).min()
        )
        if np.isfinite(z) and (min_z is None or z < min_z):
            min_z = z
    return min_z


def _urdf_link_collision_world_min_z(
    model: URDFRobotModel,
    foot_link: str,
) -> float | None:
    """Lowest world-Z of ``foot_link``'s URDF ``<collision>`` primitives."""
    link_map = getattr(model.urdf, "link_map", None) or {}
    link_obj = link_map.get(foot_link)
    collisions = getattr(link_obj, "collisions", None) or ()
    if not collisions:
        return None
    try:
        link_T = np.asarray(model.urdf.get_transform(foot_link), dtype=np.float64)
    except Exception:
        return None
    min_z: float | None = None
    for col in collisions:
        geom = getattr(col, "geometry", None)
        if geom is None:
            continue
        origin = getattr(col, "origin", None)
        T = link_T @ np.asarray(origin, dtype=np.float64) if origin is not None else link_T
        z: float | None = None
        if getattr(geom, "box", None) is not None and getattr(geom.box, "size", None) is not None:
            half = 0.5 * np.asarray(geom.box.size, dtype=np.float64).reshape(3)
            z = float(T[2, 3] - np.sum(np.abs(T[2, :3]) * half))
        elif getattr(geom, "sphere", None) is not None:
            z = float(T[2, 3] - abs(float(geom.sphere.radius)))
        elif getattr(geom, "cylinder", None) is not None:
            half_len = 0.5 * abs(float(geom.cylinder.length))
            rad = abs(float(geom.cylinder.radius))
            axis_z = abs(float(T[2, 2]))
            rad_z = float(np.sqrt(max(0.0, 1.0 - axis_z * axis_z)))
            z = float(T[2, 3] - half_len * axis_z - rad * rad_z)
        if z is not None and np.isfinite(z) and (min_z is None or z < min_z):
            min_z = z
    return min_z


def _foot_contact_link_map(model: URDFRobotModel) -> dict[str, str | None]:
    """Defensive left/right contact-link map tolerating non-2-tuple returns."""
    links = tuple(_foot_contact_links(model) or ())
    return {
        "left": links[0] if len(links) >= 1 else None,
        "right": links[1] if len(links) >= 2 else None,
    }


def robot_rest_sole_depths_by_side(
    model: URDFRobotModel,
    joint_q: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """World-Z vertical distance from each ``*_ankle`` link down to its foot sole.

    Evaluates FK at ``joint_q`` (default: zero configuration), restores the
    caller's prior joint configuration in ``finally``, prefers visual foot
    meshes and falls back to collision meshes/primitives for collision-only URDFs.
    """
    if (
        getattr(model, "urdf", None) is None
        or not callable(getattr(model, "apply_configuration", None))
        or not callable(getattr(model, "zero_configuration", None))
    ):
        return {}
    ik = dict(getattr(getattr(model, "preset", None), "ik_map", None) or {})
    out: dict[str, float] = {}
    with model_pose_lock(model):
        saved = snapshot_configuration(model)
        pose = dict(joint_q) if joint_q is not None else model.zero_configuration()
        try:
            contact = _foot_contact_link_map(model)
            model.apply_configuration(pose)
            vis_scene = getattr(model.urdf, "scene", None)
            col_scene = getattr(model.urdf, "collision_scene", None)
            for side in ("left", "right"):
                ankle = _resolve_ik_link(ik, f"{side}_ankle")
                foot = contact.get(side) or ankle
                if not ankle or not foot:
                    continue
                try:
                    ankle_T = np.asarray(model.urdf.get_transform(ankle), dtype=np.float64)
                except Exception as exc:
                    _log.debug(
                        "ankle transform lookup failed for %s (%s): %s", ankle, side, exc
                    )
                    continue
                ankle_z = float(ankle_T[2, 3])
                sole_z = _scene_foot_world_min_z(model, vis_scene, foot, use_visual_cache=True)
                if sole_z is None:
                    sole_z = _scene_foot_world_min_z(
                        model, col_scene, foot, use_visual_cache=False
                    )
                if sole_z is None:
                    sole_z = _urdf_link_collision_world_min_z(model, foot)
                if sole_z is None or sole_z > ankle_z + 1e-6:
                    continue
                out[side] = max(0.0, ankle_z - sole_z)
        finally:
            model.apply_configuration(saved)
    return out


def robot_rest_sole_depth_m(
    model: URDFRobotModel,
    joint_q: Mapping[str, float] | None = None,
) -> float:
    """Scalar rest sole depth (metres) below the ankle link origin."""
    depths = robot_rest_sole_depths_by_side(model, joint_q=joint_q)
    return float(max(depths.values())) if depths else 0.0


def robot_rest_hip_above_ankle_m(
    model: URDFRobotModel,
    joint_q: Mapping[str, float] | None = None,
) -> float | None:
    """Zero-pose vertical leg height (mean hip Z minus min ankle Z, metres).

    Restores the caller's prior joint configuration in ``finally``.  Returns
    ``None`` when hip/pelvis or ankle links cannot be resolved.
    """
    if (
        getattr(model, "urdf", None) is None
        or not callable(getattr(model, "apply_configuration", None))
        or not callable(getattr(model, "zero_configuration", None))
    ):
        return None
    ik = dict(getattr(getattr(model, "preset", None), "ik_map", None) or {})
    with model_pose_lock(model):
        saved = snapshot_configuration(model)
        pose = dict(joint_q) if joint_q is not None else model.zero_configuration()
        try:
            model.apply_configuration(pose)
            hip_zs: list[float] = []
            for canon in ("left_hip", "right_hip"):
                link = _resolve_ik_link(ik, canon)
                if not link:
                    continue
                try:
                    tf = np.asarray(model.urdf.get_transform(link), dtype=np.float64)
                    hip_zs.append(float(tf[2, 3]))
                except Exception:
                    continue
            if not hip_zs:
                pelvis = _resolve_ik_link(ik, "hips") or _resolve_ik_link(ik, "pelvis")
                if pelvis:
                    try:
                        hip_zs.append(
                            float(
                                np.asarray(model.urdf.get_transform(pelvis), dtype=np.float64)[
                                    2, 3
                                ]
                            )
                        )
                    except Exception:
                        pass
            ankle_zs: list[float] = []
            for canon in ("left_ankle", "right_ankle"):
                link = _resolve_ik_link(ik, canon)
                if not link:
                    continue
                try:
                    ankle_zs.append(
                        float(
                            np.asarray(model.urdf.get_transform(link), dtype=np.float64)[2, 3]
                        )
                    )
                except Exception:
                    continue
        finally:
            model.apply_configuration(saved)
    if not hip_zs or not ankle_zs:
        return None
    height = float(np.mean(hip_zs) - min(ankle_zs))
    return height if np.isfinite(height) and height > 0.05 else None


def pelvis_offset_from_link_transforms(
    transforms: dict[str, np.ndarray],
    ik_map: dict[str, Any],
    link: str,
) -> np.ndarray | None:
    """:func:`pelvis_offset_in_link_frame` from zero-pose link transforms.

    ``transforms`` maps link names to 4x4 transforms in the URDF root frame
    with every joint at zero.  Lets callers that only have the URDF file (the
    Newton ground-collision capsules) apply the same rule.
    """

    link_T = transforms.get(link)
    if link_T is None:
        return None
    hip_origins = [
        transforms[name][:3, 3]
        for name in (_resolve_ik_link(ik_map, c) for c in ("left_hip", "right_hip"))
        if name and name in transforms
    ]
    ankle_zs = [
        float(transforms[name][2, 3])
        for name in (_resolve_ik_link(ik_map, c) for c in ("left_ankle", "right_ankle"))
        if name and name in transforms
    ]
    if not hip_origins or not ankle_zs:
        return None
    hip_mid = np.mean(hip_origins, axis=0)
    mid_leg_z = 0.5 * (float(hip_mid[2]) + min(ankle_zs))
    if mid_leg_z <= float(link_T[2, 3]):
        # Link origin at or above mid-leg: it already marks the pelvis.
        return None
    return link_T[:3, :3].T @ (hip_mid - link_T[:3, 3])


def apply_retarget_dof(
    model: URDFRobotModel,
    dof_names: list[str] | tuple[str, ...],
    dof_values: np.ndarray,
) -> None:
    """Apply one retarget DOF row, tolerating generic ``dof_N`` placeholders."""

    names = list(dof_names)
    values = np.asarray(dof_values, dtype=np.float64).reshape(-1)
    if names and not any(str(name).startswith("dof_") for name in names):
        config = {
            str(names[i]): float(values[i])
            for i in range(min(len(names), len(values)))
        }
        model.apply_configuration(config)
        return
    model_dof = model.dof_names()
    config_values = np.zeros(len(model_dof), dtype=np.float64)
    count = min(len(values), len(config_values))
    config_values[:count] = values[:count]
    model.apply_configuration(config_values)


def _model_content_identity(model: URDFRobotModel) -> str:
    """Separate Agent caches by immutable RobotBundle when identity is known."""

    asset_id = model.preset.meta.get("_agent_asset_id")
    if isinstance(asset_id, str) and asset_id:
        return asset_id
    return f"preset:{model.preset.name}"


def _lateral_axis_idx(preset) -> int:
    up = str(getattr(preset, "up_axis", "Z") or "Z").upper()
    fwd = str(getattr(preset, "forward_axis", "X") or "X").upper()
    up_i = _AXIS_TO_IDX.get(up, 2)
    fwd_i = _AXIS_TO_IDX.get(fwd, 0)
    remaining = {0, 1, 2} - {up_i}
    if fwd_i in remaining:
        remaining.discard(fwd_i)
    return sorted(remaining)[0] if remaining else 1


def _foot_contact_links(model: "URDFRobotModel") -> tuple[str | None, str | None]:
    preset = model.preset
    feet = dict(getattr(preset, "feet", None) or {})
    left = feet.get("left_contact_link")
    right = feet.get("right_contact_link")
    ik = dict(preset.ik_map or {})
    if not left:
        left = ik.get("left_ankle")
    if not right:
        right = ik.get("right_ankle")
    return (
        str(left) if left else None,
        str(right) if right else None,
    )


def _root_transform(root_xyzw: np.ndarray | None) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    if root_xyzw is None:
        return T
    root = np.asarray(root_xyzw, dtype=np.float64).reshape(-1)
    if root.size >= 7:
        T[:3, 3] = root[:3]
        T[:3, :3] = quat_xyzw_to_rotmat(root[3:7])
    return T


def _root_lateral_direction(preset, root_xyzw: np.ndarray | None) -> np.ndarray:
    """World-space unit vector for the robot's coronal / lateral axis.

    When a floating-base orientation is supplied, the lateral axis follows
    the root frame so foot clearance stays correct after heading alignment.
    """
    lat_i = _lateral_axis_idx(preset)
    axis = np.zeros(3, dtype=np.float64)
    axis[lat_i] = 1.0
    root = np.asarray(root_xyzw, dtype=np.float64).reshape(-1) if root_xyzw is not None else None
    if root is not None and root.size >= 7:
        lat = quat_xyzw_to_rotmat(root[3:7]) @ axis
        norm = float(np.linalg.norm(lat))
        if norm > 1e-9:
            return lat / norm
    return axis


def _foot_mesh_node_parts(model: "URDFRobotModel", link: str) -> tuple[tuple[str, str], ...]:
    """Cached ``(scene_node, geom_name)`` pairs belonging to ``link``."""
    key = (_model_content_identity(model), link)
    cached = _FOOT_MESH_NODE_CACHE.get(key)
    if cached is not None:
        return cached

    needle = link.replace("_link", "")
    parts: list[tuple[str, str]] = []
    scene = model.urdf.scene
    for node in scene.graph.nodes_geometry:
        if link not in node and needle not in node:
            continue
        _mat, geom_name = scene.graph[node]
        if geom_name:
            parts.append((node, str(geom_name)))
    cached = tuple(parts)
    _FOOT_MESH_NODE_CACHE[key] = cached
    return cached


def _cached_geom_vertices(model: "URDFRobotModel", geom_name: str) -> np.ndarray | None:
    import trimesh

    key = (_model_content_identity(model), geom_name)
    if key in _GEOM_VERTEX_CACHE:
        return _GEOM_VERTEX_CACHE[key]
    geom = model.urdf.scene.geometry.get(geom_name)
    if not isinstance(geom, trimesh.Trimesh) or geom.is_empty:
        return None
    v = np.asarray(geom.vertices, dtype=np.float64)
    _GEOM_VERTEX_CACHE[key] = v
    return v


def _link_mesh_lateral_span(
    scene,
    link: str,
    *,
    lat_i: int | None = None,
    lat_vec: np.ndarray | None = None,
    T_world: np.ndarray | None = None,
    parts: tuple[tuple[str, str], ...] | None = None,
) -> tuple[float, float] | None:
    if lat_i is None and lat_vec is None:
        raise ValueError("lat_i or lat_vec is required")

    ys: list[float] = []
    T_world = np.eye(4, dtype=np.float64) if T_world is None else np.asarray(T_world, dtype=np.float64)
    lat_vec = None if lat_vec is None else np.asarray(lat_vec, dtype=np.float64).reshape(3)
    node_iter = parts if parts is not None else (
        (node, scene.graph[node][1])
        for node in scene.graph.nodes_geometry
        if link in node or link.replace("_link", "") in node
    )
    for node, geom_name in node_iter:
        if not geom_name:
            continue
        geom = scene.geometry.get(geom_name)
        if geom is None:
            continue
        v = np.asarray(getattr(geom, "vertices", ()), dtype=np.float64)
        if v.size == 0:
            continue
        mat = scene.graph.get(node)[0]
        ones = np.ones((v.shape[0], 1), dtype=np.float64)
        w = (T_world @ mat @ np.c_[v, ones].T).T[:, :3]
        if lat_vec is not None:
            ys.extend((w @ lat_vec).tolist())
        else:
            ys.extend(w[:, int(lat_i)].tolist())
    if not ys:
        return None
    return float(min(ys)), float(max(ys))


def _link_mesh_lateral_span_fast(
    model: "URDFRobotModel",
    link: str,
    *,
    lat_i: int | None = None,
    lat_vec: np.ndarray | None = None,
    T_world: np.ndarray | None = None,
) -> tuple[float, float] | None:
    """Like :func:`_link_mesh_lateral_span` but uses cached foot mesh nodes."""
    if lat_i is None and lat_vec is None:
        raise ValueError("lat_i or lat_vec is required")

    parts = _foot_mesh_node_parts(model, link)
    if not parts:
        return None

    ys: list[float] = []
    T_world = np.eye(4, dtype=np.float64) if T_world is None else np.asarray(T_world, dtype=np.float64)
    lat_vec = None if lat_vec is None else np.asarray(lat_vec, dtype=np.float64).reshape(3)
    scene = model.urdf.scene
    for node, geom_name in parts:
        v = _cached_geom_vertices(model, geom_name)
        if v is None:
            continue
        mat = scene.graph.get(node)[0]
        ones = np.ones((v.shape[0], 1), dtype=np.float64)
        w = (T_world @ mat @ np.c_[v, ones].T).T[:, :3]
        if lat_vec is not None:
            ys.extend((w @ lat_vec).tolist())
        else:
            ys.extend(w[:, int(lat_i)].tolist())
    if not ys:
        return None
    return float(min(ys)), float(max(ys))


def foot_mesh_lateral_inner_gap(
    model: "URDFRobotModel",
    joint_q: dict[str, float],
    root_xyzw: np.ndarray | None = None,
    *,
    lat_i: int | None = None,
) -> float | None:
    """Lateral inner clearance between foot meshes (left min − right max).

    Projects foot mesh vertices onto the robot's lateral axis.  When a
    floating-base orientation is provided the axis follows the root frame,
    so clearance stays meaningful after heading alignment.

    Positive values mean the feet are separated; negative values mean the
    inner edges overlap (penetration).
    """
    left_link, right_link = _foot_contact_links(model)
    if not left_link or not right_link:
        return None

    lat_vec = None
    if lat_i is None and root_xyzw is not None:
        lat_vec = _root_lateral_direction(model.preset, root_xyzw)
    if lat_i is None and lat_vec is None:
        lat_i = _lateral_axis_idx(model.preset)
    with model_pose_lock(model):
        saved = snapshot_configuration(model)
        try:
            model.apply_configuration(joint_q)
            T_world = _root_transform(root_xyzw)
            span_kw: dict = {"T_world": T_world}
            if lat_vec is not None:
                span_kw["lat_vec"] = lat_vec
            else:
                span_kw["lat_i"] = int(lat_i)
            l_span = _link_mesh_lateral_span_fast(model, left_link, **span_kw)
            r_span = _link_mesh_lateral_span_fast(model, right_link, **span_kw)
        except Exception as exc:
            _log.debug(
                "foot mesh inner gap failed for %r: %s",
                model.preset.name,
                exc,
            )
            return None
        finally:
            model.apply_configuration(saved)

    if l_span is None or r_span is None:
        return None
    return float(l_span[0] - r_span[1])


def _ankle_lateral_separation(
    model: "URDFRobotModel",
    joint_q: dict[str, float],
    root_xyzw: np.ndarray | None,
    lat_i: int,
) -> float | None:
    ik = dict(model.preset.ik_map or {})
    left = ik.get("left_ankle")
    right = ik.get("right_ankle")
    if not left or not right:
        return None
    with model_pose_lock(model):
        saved = snapshot_configuration(model)
        try:
            model.apply_configuration(joint_q)
            T_root = _root_transform(root_xyzw)
            lat_vec = _root_lateral_direction(model.preset, root_xyzw)
            ys: list[float] = []
            for link in (left, right):
                T = T_root @ np.asarray(model.urdf.get_transform(link), dtype=np.float64)
                ys.append(float(T[:3, 3] @ lat_vec))
            return float(ys[0] - ys[1])
        except Exception:
            return None
        finally:
            model.apply_configuration(saved)


def estimate_min_lateral_foot_separation(
    model: "URDFRobotModel",
    *,
    joint_q: dict[str, float] | None = None,
    margin_m: float = 0.015,
) -> float | None:
    """Minimum ankle-center lateral separation so foot meshes do not overlap.

    At ``joint_q`` (defaults to zero / T-pose), measure each foot link's
    mesh inner clearance and ankle separation, then return the smallest
    center-to-center distance that yields ``margin_m`` clearance between
    the inner foot edges.
    """
    q = dict(joint_q) if joint_q is not None else model.zero_configuration()
    lat_i = _lateral_axis_idx(model.preset)
    inner_gap = foot_mesh_lateral_inner_gap(model, q, lat_i=lat_i)
    ankle_sep = _ankle_lateral_separation(model, q, None, lat_i)
    if inner_gap is None or ankle_sep is None:
        return _estimate_min_lateral_foot_separation_legacy(model, q, margin_m=margin_m)

    ankle_span = float(abs(ankle_sep))

    # Feet already have clearance at ``joint_q``: use foot-width heuristic,
    # not hip-width ankle separation (which would over-constrain pre-IK).
    if float(inner_gap) >= float(margin_m):
        legacy = _estimate_min_lateral_foot_separation_legacy(
            model, q, margin_m=margin_m,
        )
        if legacy is not None:
            return legacy
        return ankle_span

    return float(ankle_span + (float(margin_m) - float(inner_gap)))


def _estimate_min_lateral_foot_separation_legacy(
    model: "URDFRobotModel",
    joint_q: dict[str, float],
    *,
    margin_m: float,
) -> float | None:
    left_link, right_link = _foot_contact_links(model)
    if not left_link or not right_link:
        return None

    lat_i = _lateral_axis_idx(model.preset)
    with model_pose_lock(model):
        saved = snapshot_configuration(model)
        try:
            model.apply_configuration(joint_q)
            scene = model.trimesh_scene(collision=False)
            l_span = _link_mesh_lateral_span(scene, left_link, lat_i=lat_i)
            r_span = _link_mesh_lateral_span(scene, right_link, lat_i=lat_i)
        except Exception as exc:
            _log.debug(
                "foot lateral span failed for %r: %s",
                model.preset.name,
                exc,
            )
            return None
        finally:
            model.apply_configuration(saved)

    if l_span is None or r_span is None:
        return None

    left_w = l_span[1] - l_span[0]
    right_w = r_span[1] - r_span[0]
    if left_w <= 1e-4 or right_w <= 1e-4:
        return None

    return float((left_w + right_w) * 0.5 + margin_m)


def _joint_leg_side(name: str) -> str | None:
    """Infer left/right leg side from joint name (not roll/yaw axis tokens)."""
    low = str(name).lower()
    if low.startswith("l_") or low.startswith("left"):
        return "left"
    if low.startswith("r_") or low.startswith("right"):
        return "right"
    if "left" in low and "right" not in low:
        return "left"
    if "right" in low:
        return "right"
    return None


def resolve_leg_abduction_joints(model: "URDFRobotModel") -> tuple[str, str] | None:
    """Return (left, right) hip abduction / roll DOF names when inferable."""

    def _pick(side: str) -> str | None:
        cands: list[tuple[int, int, str]] = []
        for idx, name in enumerate(model.dof_names()):
            if _joint_leg_side(name) != side:
                continue
            low = str(name).lower()
            if "hip" not in low and "leg" not in low:
                continue
            if "knee" in low or "ankle" in low or "wrist" in low:
                continue
            if "roll" in low or "_r_" in low or "hip_r" in low:
                rank = 0
            elif "yaw" in low or "_y_" in low or "hip_y" in low:
                rank = 2
            else:
                rank = 1
            cands.append((rank, idx, str(name)))
        if not cands:
            return None
        cands.sort(key=lambda t: (t[0], t[1]))
        return cands[0][2]

    left = _pick("left")
    right = _pick("right")
    if left is None or right is None or left == right:
        return None
    return left, right


def _joint_q_row_to_cfg(
    joint_q_row: np.ndarray,
    dof_names: tuple[str, ...],
    *,
    root_coord_count: int,
) -> tuple[dict[str, float], np.ndarray | None]:
    row = np.asarray(joint_q_row, dtype=np.float64).reshape(-1)
    root = row[:root_coord_count] if row.size >= root_coord_count else None
    cfg: dict[str, float] = {}
    base = int(root_coord_count)
    for i, name in enumerate(dof_names):
        if base + i >= row.size:
            break
        cfg[str(name)] = float(row[base + i])
    return cfg, root


def _apply_abduction_delta(
    cfg: dict[str, float],
    left_joint: str,
    right_joint: str,
    left_delta: float,
    right_delta: float,
) -> dict[str, float]:
    out = dict(cfg)
    out[left_joint] = float(out.get(left_joint, 0.0) + left_delta)
    out[right_joint] = float(out.get(right_joint, 0.0) + right_delta)
    return out


def _abduction_joint_limits(
    model: "URDFRobotModel",
    left_joint: str,
    right_joint: str,
) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """Return ((l_lo, l_hi), (r_lo, r_hi)) limits for the abduction joints."""
    lo_hi: dict[str, tuple[float, float]] = {}
    for j in getattr(model, "actuated_joints", ()):  # type: ignore[attr-defined]
        lo = getattr(j, "limit_lower", None)
        hi = getattr(j, "limit_upper", None)
        if lo is None or hi is None or hi <= lo:
            continue
        lo_hi[str(j.name)] = (float(lo), float(hi))
    if left_joint not in lo_hi or right_joint not in lo_hi:
        return None
    return lo_hi[left_joint], lo_hi[right_joint]


def clamp_joint_q_foot_lateral_clearance(
    model: "URDFRobotModel",
    joint_q_row: np.ndarray,
    dof_names: tuple[str, ...],
    *,
    root_coord_count: int = 7,
    min_clearance_m: float = 0.01,
    ankle_prefilter_m: float | None = None,
    max_iterations: int = 12,
    step_rad: float = 0.02,
    max_abduction_rad: float = 0.20,
    use_mesh: bool = True,
) -> np.ndarray:
    """Spread hip abduction until foot meshes have ``min_clearance_m`` inner gap.

    Triggered by foot-*mesh* interpenetration **or** anatomically crossed
    ankles (left ankle on the right side of the right ankle along the root
    lateral axis — typical after a ground-roll recovery).  Poses where the
    feet already clear with correct laterality are left untouched.

    Set ``use_mesh=False`` to correct crossed ankles via ankle separation
    only (no visual-STL vertex transforms).  Batch CSV export uses this
    when the user disables foot penetration correction.
    """
    if min_clearance_m <= 0.0:
        return np.asarray(joint_q_row, dtype=np.float32, copy=True)

    abduction = resolve_leg_abduction_joints(model)
    if abduction is None:
        return np.asarray(joint_q_row, dtype=np.float32, copy=True)

    left_joint, right_joint = abduction
    out = np.asarray(joint_q_row, dtype=np.float32, copy=True)
    cfg, root = _joint_q_row_to_cfg(out, dof_names, root_coord_count=root_coord_count)

    lat_i = _lateral_axis_idx(model.preset)
    ankle_sep = _ankle_lateral_separation(model, cfg, root, lat_i)

    if use_mesh and ankle_prefilter_m is not None and ankle_prefilter_m > 0.0:
        # Skip only when ankles are clearly separated *and* on the correct side.
        if (
            ankle_sep is not None
            and float(ankle_sep) >= float(ankle_prefilter_m)
        ):
            gap_quick = foot_mesh_lateral_inner_gap(model, cfg, root)
            if gap_quick is not None and gap_quick >= min_clearance_m:
                return out
    elif (
        not use_mesh
        and ankle_prefilter_m is not None
        and ankle_prefilter_m > 0.0
        and ankle_sep is not None
        and float(ankle_sep) >= float(ankle_prefilter_m)
    ):
        return out

    gap = foot_mesh_lateral_inner_gap(model, cfg, root) if use_mesh else None
    # Score: mesh clearance, and signed ankle laterality (left − right).
    # Crossed ankles make ankle_sep negative even when meshes no longer overlap.
    def _score(mesh_gap: float | None, sep: float | None) -> float:
        parts = []
        if mesh_gap is not None:
            parts.append(float(mesh_gap))
        if sep is not None:
            parts.append(float(sep))
        return min(parts) if parts else 0.0

    score0 = _score(gap, ankle_sep)
    if score0 >= min_clearance_m:
        return out

    limits = _abduction_joint_limits(model, left_joint, right_joint)
    l_lo, l_hi = limits[0] if limits else (-1e9, 1e9)
    r_lo, r_hi = limits[1] if limits else (-1e9, 1e9)

    l0 = float(cfg.get(left_joint, 0.0))
    r0 = float(cfg.get(right_joint, 0.0))
    step = abs(float(step_rad))
    cap = abs(float(max_abduction_rad))
    n_iter = max(1, int(max_iterations))

    best_cfg = cfg
    best_score = float(score0)
    for _ in range(n_iter):
        improved = False
        for l_delta, r_delta in ((step, -step), (-step, step)):
            l_new = best_cfg.get(left_joint, l0) + l_delta
            r_new = best_cfg.get(right_joint, r0) + r_delta
            if not (l_lo <= l_new <= l_hi and r_lo <= r_new <= r_hi):
                continue
            if abs(l_new - l0) > cap or abs(r_new - r0) > cap:
                continue
            trial = _apply_abduction_delta(best_cfg, left_joint, right_joint, l_delta, r_delta)
            trial_gap = (
                foot_mesh_lateral_inner_gap(model, trial, root) if use_mesh else None
            )
            trial_sep = _ankle_lateral_separation(model, trial, root, lat_i)
            trial_score = _score(trial_gap, trial_sep)
            if trial_score > best_score + 1e-5:
                best_score = float(trial_score)
                best_cfg = trial
                improved = True
                break
        if not improved or best_score >= min_clearance_m:
            break

    if best_cfg is cfg:
        return out

    base = int(root_coord_count)
    for i, name in enumerate(dof_names):
        if base + i >= out.size:
            break
        out[base + i] = np.float32(best_cfg.get(name, float(out[base + i])))

    return out
