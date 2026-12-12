# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""Robot-to-robot retargeting.

Convert an *existing robot trajectory* (joint-angle sequence, e.g. an exported
Unitree G1 clip) onto **another** robot.  The idea mirrors the human→robot
pipeline, but the "source motion" is a robot rather than a human:

1. Read the source robot's exported trajectory (``csv`` / ``pkl`` / ``npz`` in
   the hhtools export schema — with or without the ``# comment`` header).
2. Run the source robot's URDF **forward kinematics** per frame to recover the
   world-space positions / orientations of the canonical key joints (driven by
   the source ``robot.yaml:ik_map``).
3. Wrap those keypoints in a :class:`~hhtools.core.motion.Motion` whose bones
   are the *canonical* hhtools joint names — i.e. exactly what the existing
   retarget scaler + Newton IK pipeline already consumes when it processes a
   human clip.
4. Calibrate the target robot once against the source robot's rest pose (the
   source FK at its zero configuration acts as the "reference" skeleton), then
   run the normal Newton IK retarget.

This module is intentionally self-contained so the feature can live as an
independent Web panel without touching the human→robot code paths.  The only
shared hook is the optional ``reference_pose`` override on
:func:`hhtools.retarget.calibration.calibration.build_scaler_config_soma_style`
and :func:`~hhtools.retarget.calibration.calibration.derive_calibration_params`.
"""

from __future__ import annotations

import csv
import errno
import hashlib
import math
import os
import re
import tempfile
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

import numpy as np
from numpy.typing import NDArray

from hhtools.core.grounding import (
    R2R_SOURCE_REST_LEG_HEIGHT_META_KEY,
    R2R_SOURCE_SOLE_THICKNESS_META_KEY,
    SOLE_GROUNDED_META_KEY,
    SOURCE_FLOOR_META_KEY,
    declared_source_floor_z_world,
    foot_floor_z_in_positions,
    preferred_floor_contact_bone_indices,
)
from hhtools.core.hierarchy import Hierarchy
from hhtools.core.math import quaternion as Q
from hhtools.core.motion import Motion
from hhtools.io.isaaclab_trajectory import ISAACLAB_TRAINING_KEYS, decode_isaaclab_trajectory
from hhtools.io.safe_pickle import safe_pickle_load
from hhtools.retarget.calibration.calibration import (
    _collect_link_transforms_at_q,
    _ik_map_pairs,
    _rotmat_to_xyzw,
)
from hhtools.retarget.calibration.reference import HumanReferencePose
from hhtools.retarget.retarget_result import RetargetedMotion
from hhtools.robot.loader import URDFRobotModel

# Fallback when a foreign robot CSV/PKL/NPZ omits ``time`` / ``sample_rate``.
DEFAULT_SOURCE_FRAMERATE = 50.0

__all__ = [
    "DEFAULT_SOURCE_FRAMERATE",
    "SourceTrajectory",
    "build_source_reference_pose",
    "load_r2r_calibration",
    "load_r2r_calibration_file",
    "load_r2r_calibration_record_file",
    "load_source_trajectory",
    "r2r_calibration_path",
    "r2r_user_calibration_path",
    "resolve_r2r_calibration_file",
    "retarget_robot_to_robot",
    "save_r2r_calibration",
    "align_retargeted_ankles_to_scaled_source",
    "source_trajectory_to_motion",
    "suggested_r2r_backend",
    "trajectory_to_retargeted_motion",
]


# Canonical upper→lower body topology used to wrap FK keypoints in a Motion.
# Subset of ``configs/skeleton_presets/canonical_human.yaml`` (feet/toes are
# left to the pipeline's endpoint augmentation).
_CANONICAL_PARENTS: dict[str, str | None] = {
    "hips": None,
    "spine": "hips",
    "chest": "spine",
    "neck": "chest",
    "head": "neck",
    "left_shoulder": "chest",
    "left_elbow": "left_shoulder",
    "left_wrist": "left_elbow",
    "right_shoulder": "chest",
    "right_elbow": "right_shoulder",
    "right_wrist": "right_elbow",
    "left_hip": "hips",
    "left_knee": "left_hip",
    "left_ankle": "left_knee",
    "right_hip": "hips",
    "right_knee": "right_hip",
    "right_ankle": "right_knee",
}
_CANONICAL_ORDER: tuple[str, ...] = tuple(_CANONICAL_PARENTS.keys())

_IDENTITY_Q = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
_WORLD_UP = np.array([0.0, 0.0, 1.0], dtype=np.float32)


# ---------------------------------------------------------------------------
# Forward kinematics → canonical keypoints
# ---------------------------------------------------------------------------


def _root_matrix(root: NDArray) -> NDArray:
    """4x4 world transform from a ``(tx,ty,tz, qx,qy,qz,qw)`` floating base."""
    T = np.eye(4, dtype=np.float64)
    q = np.asarray(root[3:7], dtype=np.float32)
    n = float(np.linalg.norm(q))
    if n < 1e-8:
        q = _IDENTITY_Q
    else:
        q = q / n
    T[:3, :3] = Q.to_matrix(q.reshape(1, 4))[0].astype(np.float64)
    T[:3, 3] = np.asarray(root[:3], dtype=np.float64)
    return T


def _canonical_keypoints(
    link_tx: dict[str, NDArray],
    ik_pairs: list[tuple[str, str]],
    *,
    t_root: NDArray | None = None,
) -> dict[str, tuple[NDArray, NDArray]]:
    """Map ik-mapped links → ``{canonical: (pos(3), quat_xyzw(4))}`` (world)."""
    out: dict[str, tuple[NDArray, NDArray]] = {}
    for canonical, link in ik_pairs:
        T = link_tx.get(link)
        if T is None:
            continue
        T = np.asarray(T, dtype=np.float64)
        if t_root is not None:
            T = t_root @ T
        pos = T[:3, 3].astype(np.float32)
        quat = _rotmat_to_xyzw(T[:3, :3]).astype(np.float32)
        out[canonical] = (pos, quat)
    return out


def _augment_upper_chain(kp: dict[str, tuple[NDArray, NDArray]]) -> None:
    """Synthesise ``spine`` / ``neck`` / ``head`` from available keypoints.

    These canonical joints are rarely present in a humanoid's ``ik_map`` (G1's
    torso is a single ``chest`` target) but a *target* robot may map them.  We
    fill them with geometrically plausible positions so the pipeline's
    ``missing canonical`` guard never trips; their tracking weight is typically
    low, so the approximation does not meaningfully degrade the solve.
    """

    def pos(name: str) -> NDArray | None:
        return kp[name][0] if name in kp else None

    chest_q = kp["chest"][1] if "chest" in kp else (kp["hips"][1] if "hips" in kp else _IDENTITY_Q)
    hips_p = pos("hips")
    chest_p = pos("chest")
    lsh = pos("left_shoulder")
    rsh = pos("right_shoulder")

    if hips_p is not None and chest_p is not None and "spine" not in kp:
        kp["spine"] = ((0.5 * (hips_p + chest_p)).astype(np.float32), chest_q)

    if chest_p is not None and "neck" not in kp:
        if lsh is not None and rsh is not None:
            neck_p = (0.5 * (lsh + rsh)).astype(np.float32)
        else:
            neck_p = (chest_p + 0.12 * _WORLD_UP).astype(np.float32)
        kp["neck"] = (neck_p, chest_q)

    if "neck" in kp and "head" not in kp:
        kp["head"] = ((kp["neck"][0] + 0.16 * _WORLD_UP).astype(np.float32), chest_q)


def _build_canonical_hierarchy(available: list[str]) -> Hierarchy:
    """Pruned canonical hierarchy keeping ``available`` joints (reparented)."""
    avail = set(available)
    if "hips" not in avail:
        raise ValueError(
            "source robot ik_map does not provide a 'hips' canonical joint; "
            "cannot build a canonical skeleton for robot-to-robot retarget."
        )
    names = [n for n in _CANONICAL_ORDER if n in avail]

    def nearest_parent(name: str) -> str | None:
        p = _CANONICAL_PARENTS[name]
        while p is not None and p not in avail:
            p = _CANONICAL_PARENTS[p]
        return p

    parent_names = [nearest_parent(n) for n in names]
    return Hierarchy.from_parent_names(names, parent_names)


# ---------------------------------------------------------------------------
# Source reference pose (zero-config FK) + trajectory → Motion
# ---------------------------------------------------------------------------


def build_source_reference_pose(source_model: URDFRobotModel) -> HumanReferencePose:
    """Reference skeleton for calibration: source robot FK at zero config.

    Joint names are *canonical* and ``source_to_canonical`` is left empty so
    the calibration math indexes directly by canonical name.  Positions are
    hips-relative, matching the human reference convention.
    """
    from hhtools.robot.foot_geometry import model_pose_lock, snapshot_configuration

    ik_pairs = _ik_map_pairs(source_model)
    with model_pose_lock(source_model):
        saved = snapshot_configuration(source_model)
        zero_cfg = source_model.zero_configuration()
        try:
            link_tx = _collect_link_transforms_at_q(source_model, zero_cfg)
            kp = _canonical_keypoints(link_tx, ik_pairs)
            _augment_upper_chain(kp)
            hier = _build_canonical_hierarchy(list(kp.keys()))
            names = list(hier.bone_names)

            hips_world = kp["hips"][0]
            pos = np.stack([kp[n][0] - hips_world for n in names], axis=0).astype(np.float32)
            quat = np.stack([kp[n][1] for n in names], axis=0).astype(np.float32)

            # Use the mesh-based standing height so it sits on the *same measurement
            # basis* as the target robot's ``model_height`` inside the scaler — this
            # keeps the root-trajectory scale ≈ 1.0 when source and target are similar
            # in size (and a true robot-size ratio otherwise), instead of mixing a
            # joint-extent source height with a mesh-extent target height.
            from hhtools.robot.standing_height import estimate_robot_standing_height

            try:
                height = float(estimate_robot_standing_height(source_model, zero_cfg))
            except Exception:
                height = 0.0
        finally:
            source_model.apply_configuration(saved)
    if not np.isfinite(height) or height < 0.5:
        height = max(float(pos[:, 2].max() - pos[:, 2].min()), 0.5)
    return HumanReferencePose(
        name=f"robot_{source_model.preset.name}",
        root_joint="hips",
        joint_names=tuple(names),
        parent_names=tuple(hier.parent_names),
        positions=pos,
        quaternions=quat,
        source_to_canonical={},
        height_m=height,
    )


def source_trajectory_to_motion(
    source_model: URDFRobotModel,
    joint_q: NDArray,
    dof_names: tuple[str, ...],
    *,
    framerate: float,
    name: str = "robot_source",
    progress_callback=None,
) -> Motion:
    """Run source FK per frame → canonical-named :class:`Motion`.

    ``joint_q`` is ``(F, 7 + N)``: floating base ``(xyz + xyzw)`` then ``N``
    actuated DOFs aligned with ``dof_names``.
    """
    joint_q = np.asarray(joint_q, dtype=np.float32)
    if joint_q.ndim != 2 or joint_q.shape[1] < 8:
        raise ValueError(f"joint_q must be (F, 7+N); got {joint_q.shape}")
    num_frames = joint_q.shape[0]
    dof_names = tuple(dof_names)
    n_dof = len(dof_names)
    if joint_q.shape[1] != 7 + n_dof:
        raise ValueError(
            f"joint_q has {joint_q.shape[1]} columns but dof_names implies "
            f"{7 + n_dof} (7 root + {n_dof} dof)"
        )

    from hhtools.retarget.clip_ground_snap import (
        UPRIGHT_ROOT_ABOVE_SOLE_M,
        foot_link_parts,
        frame_min_foot_world_z,
        robust_floor_z_from_samples,
    )
    from hhtools.robot.foot_geometry import (
        model_pose_lock,
        pelvis_offset_in_link_frame,
        robot_rest_hip_above_ankle_m,
        robot_rest_sole_depth_m,
        snapshot_configuration,
    )

    ik_pairs = _ik_map_pairs(source_model)
    model_dof = set(source_model.dof_names())
    usable = [n for n in dof_names if n in model_dof]
    if not usable:
        raise ValueError(
            "none of the uploaded trajectory's DOF names match the source "
            f"robot {source_model.preset.name!r}; expected joints like "
            f"{sorted(model_dof)[:6]}…"
        )

    # Determine the canonical joint set / hierarchy from frame 0 (stable across
    # frames since the ik_map is fixed).
    with model_pose_lock(source_model):
        saved = snapshot_configuration(source_model)
        try:
            cfg0 = {n: float(joint_q[0, 7 + i]) for i, n in enumerate(dof_names) if n in model_dof}
            link_tx0 = _collect_link_transforms_at_q(source_model, cfg0)
            kp0 = _canonical_keypoints(link_tx0, ik_pairs, t_root=_root_matrix(joint_q[0]))
            _augment_upper_chain(kp0)
            hier = _build_canonical_hierarchy(list(kp0.keys()))
            names = list(hier.bone_names)

            n_bones = len(names)
            positions = np.zeros((num_frames, n_bones, 3), dtype=np.float32)
            quaternions = np.zeros((num_frames, n_bones, 4), dtype=np.float32)
            quaternions[..., 3] = 1.0

            # The canonical skeleton stops at the ankles, so the downstream floor
            # heuristics would read the ankle joints as the contact plane and bury
            # the source robot's soles by one foot thickness.  ``ik_map``-driven FK
            # already poses the model here, so measure the real sole plane in the
            # same pass and declare it on the Motion.  Filter to upright frames and
            # reject sparse shallow penetration outliers so brief prone/toe dips do
            # not elevate the entire scaled skeleton and scene objects.
            foot_parts = foot_link_parts(source_model)
            pelvis_offset = pelvis_offset_in_link_frame(source_model) if foot_parts else None
            sole_samples_all: list[tuple[int, float]] = []
            sole_samples_upright: list[tuple[int, float]] = []

            for f in range(num_frames):
                cfg = {
                    n: float(joint_q[f, 7 + i]) for i, n in enumerate(dof_names) if n in model_dof
                }
                link_tx = _collect_link_transforms_at_q(source_model, cfg)
                t_root = _root_matrix(joint_q[f])
                kp = _canonical_keypoints(link_tx, ik_pairs, t_root=t_root)
                _augment_upper_chain(kp)
                for j, nm in enumerate(names):
                    p, q = kp.get(nm, (positions[f, j], quaternions[f, j]))
                    positions[f, j] = p
                    quaternions[f, j] = q
                if foot_parts:
                    sole_z = frame_min_foot_world_z(
                        source_model,
                        joint_q[f, :7],
                        foot_parts=foot_parts,
                    )
                    if sole_z is not None and np.isfinite(sole_z):
                        zf = float(sole_z)
                        sole_samples_all.append((f, zf))
                        upright_ref_z = float(joint_q[f, 2])
                        if pelvis_offset is not None:
                            upright_ref_z += float((t_root[:3, :3] @ pelvis_offset)[2])
                        if upright_ref_z - zf >= float(UPRIGHT_ROOT_ABOVE_SOLE_M):
                            sole_samples_upright.append((f, zf))
                if progress_callback is not None and (f == 0 or f == num_frames - 1 or f % 20 == 0):
                    progress_callback(f + 1, num_frames)
        finally:
            source_model.apply_configuration(saved)

        meta: dict[str, object] = {"robot_to_robot_source": source_model.preset.name}
        rest_leg_h = robot_rest_hip_above_ankle_m(source_model)
        if rest_leg_h is not None:
            meta[R2R_SOURCE_REST_LEG_HEIGHT_META_KEY] = float(rest_leg_h)
        ref_samples = sole_samples_upright if sole_samples_upright else sole_samples_all
        sole_floor = (
            robust_floor_z_from_samples([z for _, z in ref_samples]) if ref_samples else None
        )
        if sole_floor is not None:
            # A sole can only ever sit below the ankles that carry it, so a reading
            # above the matching ankle reference means the foot-mesh lookup produced
            # garbage (corrupt geometry, unresolved scene node).  Evaluate the ankle
            # reference on the exact same frames with the same translation-equivariant
            # robust estimator so sparse dips cannot invalidate a valid sole plane.
            foot_i = preferred_floor_contact_bone_indices(tuple(names))
            ref_frames = np.asarray([f for f, _ in ref_samples], dtype=np.int64)
            if foot_i.size >= 2:
                ref_ankle_zs = positions[ref_frames][:, foot_i, 2].min(axis=1)
            else:
                ref_ankle_zs = positions[ref_frames, :, 2].min(axis=1)
            ankle_floor = robust_floor_z_from_samples(ref_ankle_zs.tolist())
            if ankle_floor is None:
                ankle_floor = float(foot_floor_z_in_positions(positions, tuple(names)))
            if sole_floor <= ankle_floor + 1e-6:
                meta[SOURCE_FLOOR_META_KEY] = float(sole_floor)
                # Zero-pose sole depth matches ``build_source_reference_pose`` (also
                # zero-pose) and preserves intentional tiptoe/ankle-pitch elevation.
                meta[R2R_SOURCE_SOLE_THICKNESS_META_KEY] = float(
                    robot_rest_sole_depth_m(source_model)
                )

    return Motion(
        name=name,
        hierarchy=hier,
        positions=positions,
        quaternions=quaternions,
        framerate=float(framerate),
        up_axis="Z",
        source_format="csv",
        meta=meta,
    )


# ---------------------------------------------------------------------------
# Trajectory IO (csv / pkl / npz, with or without comment header)
# ---------------------------------------------------------------------------


@dataclass
class SourceTrajectory:
    """Parsed source robot trajectory."""

    joint_q: NDArray  # (F, 7 + N) — root (xyz + xyzw) then actuated DOFs
    dof_names: tuple[str, ...]
    framerate: float
    meta: dict


def _wxyz_to_xyzw(joint_q: NDArray) -> NDArray:
    out = np.asarray(joint_q, dtype=np.float32).copy()
    # root quat columns 3:7 stored as (w, x, y, z) → (x, y, z, w)
    w = out[:, 3].copy()
    out[:, 3:6] = out[:, 4:7]
    out[:, 6] = w
    return out


def _align_trajectory_dof_names(
    n_dof_cols: int,
    fallback_dof_names: tuple[str, ...] | None,
) -> tuple[str, ...]:
    """Map numeric CSV columns to joint names when the header is missing.

    Exports occasionally omit one trailing DOF column (or the header row).
    When ``fallback_dof_names`` comes from the source robot preset, prefer a
    prefix of that order over generic ``dof_0`` placeholders so FK / playback
    can resolve real joint names.
    """
    if not fallback_dof_names:
        return tuple(f"dof_{i}" for i in range(n_dof_cols))
    if len(fallback_dof_names) == n_dof_cols:
        return fallback_dof_names
    if len(fallback_dof_names) > n_dof_cols:
        return fallback_dof_names[:n_dof_cols]
    extra = tuple(f"dof_{i}" for i in range(len(fallback_dof_names), n_dof_cols))
    return fallback_dof_names + extra


def _normalized_csv_column(name: str) -> str:
    text = str(name).strip().lower()
    for ch in (" ", "-", "(", ")", "[", "]", "{", "}"):
        text = text.replace(ch, "_")
    while "__" in text:
        text = text.replace("__", "_")
    return text.strip("_")


def _motiondecode_running_root_columns(header: list[str]) -> bool:
    return tuple(_normalized_csv_column(col) for col in header[:7]) == (
        "root_pos_x_m",
        "root_pos_y_m",
        "root_pos_z_m",
        "root_rot_w",
        "root_rot_x",
        "root_rot_y",
        "root_rot_z",
    )


def _resolve_source_framerate(
    declared: float | None,
    source_fps: float | None,
) -> float:
    """Prefer file metadata; otherwise use ``source_fps`` or the R2R default."""
    for value in (declared, source_fps):
        if value is None:
            continue
        fps = float(value)
        if not math.isfinite(fps):
            raise ValueError("source frame rate must be finite")
        if fps > 0:
            return fps
    return float(DEFAULT_SOURCE_FRAMERATE)


def _load_motiondecode_running_csv(
    path: Path,
    *,
    header: list[str],
    body_rows: list[list[str]],
    fallback_dof_names: tuple[str, ...] | None,
    source_fps: float | None = None,
) -> SourceTrajectory:
    """Convert MotionDecode-running CSV into the hhtools ``joint_q`` layout."""
    if body_rows:
        arr = np.asarray(body_rows, dtype=np.float64)
        joint_q = arr.astype(np.float32, copy=False)
        joint_q = _wxyz_to_xyzw(joint_q)
    else:
        joint_q = np.zeros((0, len(header)), dtype=np.float32)

    declared_dof_names = tuple(
        col[len("dof_") :].split("(", 1)[0].strip() for col in header[7:] if col.startswith("dof_")
    )
    n_dof_cols = max(joint_q.shape[1] - 7, 0)
    dof_names = (
        declared_dof_names
        if len(declared_dof_names) == n_dof_cols
        else _align_trajectory_dof_names(n_dof_cols, fallback_dof_names)
    )
    return SourceTrajectory(
        joint_q=joint_q,
        dof_names=dof_names,
        framerate=_resolve_source_framerate(None, source_fps),
        meta={"source_format": "motiondecode_running_csv", "root_quat_format": "wxyz"},
    )


def _load_header_only_robot_csv(
    path: Path,
    *,
    fallback_dof_names: tuple[str, ...] | None,
    source_fps: float | None = None,
) -> SourceTrajectory:
    """Load robot CSVs that include column names but omit ``time`` and comments."""
    with path.open("r", encoding="utf-8") as fp:
        reader = csv.reader(fp)
        rows = [row for row in reader if row and any(str(cell).strip() for cell in row)]
    if not rows:
        raise ValueError(f"{path}: no rows found")

    header = [str(cell).strip() for cell in rows[0]]
    norm = [_normalized_csv_column(col) for col in header]
    root_aliases = (
        "root_x",
        "root_y",
        "root_z",
        "root_qx",
        "root_qy",
        "root_qz",
        "root_qw",
    )
    if _motiondecode_running_root_columns(header):
        return _load_motiondecode_running_csv(
            path,
            header=header,
            body_rows=rows[1:],
            fallback_dof_names=fallback_dof_names,
            source_fps=source_fps,
        )

    if tuple(norm[:7]) != root_aliases:
        raise ValueError(f"{path}: unsupported CSV header layout {header[:8]!r}")

    body_rows = rows[1:]
    if not body_rows:
        joint_q = np.zeros((0, len(header)), dtype=np.float32)
    else:
        arr = np.asarray(body_rows, dtype=np.float64)
        joint_q = arr.astype(np.float32, copy=False)

    declared_dof_names = tuple(
        col[len("dof_") :].split("(", 1)[0].strip() for col in header[7:] if col.startswith("dof_")
    )
    n_dof_cols = max(joint_q.shape[1] - 7, 0)
    dof_names = (
        declared_dof_names
        if len(declared_dof_names) == n_dof_cols
        else _align_trajectory_dof_names(n_dof_cols, fallback_dof_names)
    )

    return SourceTrajectory(
        joint_q=joint_q,
        dof_names=dof_names,
        framerate=_resolve_source_framerate(None, source_fps),
        meta={"source_format": "header_only_csv"},
    )


def _load_csv_trajectory(
    path: Path,
    *,
    fallback_dof_names: tuple[str, ...] | None,
    source_fps: float | None = None,
) -> SourceTrajectory:
    from hhtools.io.robot_csv import load_robot_csv

    try:
        csv = load_robot_csv(path)
        # hhtools CSV carries ``# sample_rate`` and/or a ``time`` column.
        return SourceTrajectory(
            joint_q=np.asarray(csv.joint_q, dtype=np.float32),
            dof_names=tuple(csv.dof_names),
            framerate=float(csv.sample_rate),
            meta=dict(csv.meta),
        )
    except ValueError:
        try:
            return _load_header_only_robot_csv(
                path,
                fallback_dof_names=fallback_dof_names,
                source_fps=source_fps,
            )
        except ValueError:
            pass
        # Header-less, comment-less numeric CSV: assume the column layout is
        # time + 7 root + N dof in the source robot's dof_order.
        rows: list[list[str]] = []
        with path.open("r", encoding="utf-8") as fp:
            for raw in fp:
                raw = raw.strip()
                if not raw or raw.startswith("#"):
                    continue
                rows.append(raw.split(","))
        if not rows:
            raise ValueError(f"{path}: no numeric rows found") from None
        arr = np.asarray(rows, dtype=np.float64)
        times = arr[:, 0]
        joint_q = arr[:, 1:].astype(np.float32)
        n_dof_cols = joint_q.shape[1] - 7
        dof_names = _align_trajectory_dof_names(n_dof_cols, fallback_dof_names)
        declared = float(1.0 / max(times[1] - times[0], 1e-6)) if times.shape[0] > 1 else None
        fps = _resolve_source_framerate(declared, source_fps)
        return SourceTrajectory(
            joint_q=joint_q,
            dof_names=dof_names,
            framerate=fps,
            meta={},
        )


def _extract_robot_trajectory_block(blob: object, *, path: Path | None = None) -> dict:
    """Pull the ``joint_q`` record from an hhtools robot-export pickle."""
    label = str(path) if path is not None else "pkl"
    if not isinstance(blob, dict):
        raise ValueError(f"{label}: expected a dict at pickle root")
    robot = blob.get("robot")
    if isinstance(robot, dict) and "joint_q" in robot:
        return robot
    if "joint_q" in blob:
        return blob
    keys = sorted(str(k) for k in blob)
    raise ValueError(
        f"{label}: no robot joint_q trajectory (keys: {keys}); "
        "expected hhtools robot export with robot.joint_q"
    )


def _load_custom_robot_pkl_trajectory(
    robot: dict,
    *,
    path: Path,
    fallback_dof_names: tuple[str, ...] | None,
    source_fps: float | None = None,
) -> SourceTrajectory | None:
    """Parse lightweight robot clips with ``root_pos`` / ``root_rot`` / ``dof_pos``."""
    required = ("root_pos", "root_rot", "dof_pos")
    if not all(key in robot for key in required):
        return None
    root_pos = np.asarray(robot["root_pos"], dtype=np.float32)
    root_rot = np.asarray(robot["root_rot"], dtype=np.float32)
    dof_pos = np.asarray(robot["dof_pos"], dtype=np.float32)
    if root_pos.ndim != 2 or root_pos.shape[1] != 3:
        raise ValueError(f"{path}: root_pos shape {root_pos.shape} is not (F, 3)")
    if root_rot.ndim != 2 or root_rot.shape[1] != 4:
        raise ValueError(f"{path}: root_rot shape {root_rot.shape} is not (F, 4)")
    if dof_pos.ndim != 2:
        raise ValueError(f"{path}: dof_pos shape {dof_pos.shape} is not (F, N)")
    if root_pos.shape[0] != root_rot.shape[0] or root_pos.shape[0] != dof_pos.shape[0]:
        raise ValueError(
            f"{path}: root/dof frame counts differ "
            f"({root_pos.shape[0]}, {root_rot.shape[0]}, {dof_pos.shape[0]})"
        )
    dof_names = _align_trajectory_dof_names(dof_pos.shape[1], fallback_dof_names)
    joint_q = np.concatenate([root_pos, root_rot, dof_pos], axis=1).astype(np.float32, copy=False)
    declared = None
    for key in ("sample_rate", "fps", "framerate"):
        if key in robot and robot[key] is not None:
            declared = float(robot[key])
            break
    fps = _resolve_source_framerate(declared, source_fps)
    meta: dict[str, object] = {
        "source_format": "root_pos_root_rot_dof_pos",
    }
    link_body_list = robot.get("link_body_list")
    if isinstance(link_body_list, list):
        meta["link_body_list"] = [str(name) for name in link_body_list]
    return SourceTrajectory(
        joint_q=joint_q,
        dof_names=dof_names,
        framerate=fps,
        meta=meta,
    )


def _load_pkl_trajectory(
    path: Path,
    *,
    fallback_dof_names: tuple[str, ...] | None,
    source_fps: float | None = None,
) -> SourceTrajectory:
    blob = safe_pickle_load(path)
    if isinstance(blob, dict):
        custom = _load_custom_robot_pkl_trajectory(
            blob,
            path=path,
            fallback_dof_names=fallback_dof_names,
            source_fps=source_fps,
        )
        if custom is not None:
            return custom
    robot = _extract_robot_trajectory_block(blob, path=path)
    joint_q = np.asarray(robot["joint_q"], dtype=np.float32)
    dof_names = tuple(str(n) for n in robot.get("dof_names", ()))
    declared = None
    for key in ("sample_rate", "fps", "framerate"):
        if key in robot and robot[key] is not None:
            declared = float(robot[key])
            break
    fps = _resolve_source_framerate(declared, source_fps)
    if str(robot.get("root_quat_format", "xyzw")).lower() == "wxyz":
        joint_q = _wxyz_to_xyzw(joint_q)
    return SourceTrajectory(
        joint_q=joint_q,
        dof_names=dof_names,
        framerate=fps,
        meta=dict(robot.get("meta", {})),
    )


def _decode_bounded_npy_scalar(
    raw_bytes: bytes,
    *,
    allowed_kinds: tuple[str, ...],
    max_payload_bytes: int,
    allow_raw_utf8: bool = False,
) -> Any | None:
    """Decode a scalar ``()`` or singleton ``(1,)`` NPY value with strict pre-allocation checks."""
    import io

    if not raw_bytes.startswith(b"\x93NUMPY"):
        if allow_raw_utf8 and len(raw_bytes) <= int(max_payload_bytes):
            return raw_bytes.decode("utf-8", errors="ignore")
        return None
    bio = io.BytesIO(raw_bytes)
    try:
        version = np.lib.format.read_magic(bio)
        if version == (1, 0):
            shape, _fortran, dtype = np.lib.format.read_array_header_1_0(bio)
        elif version in {(2, 0), (3, 0)}:
            shape, _fortran, dtype = np.lib.format.read_array_header_2_0(bio)
        else:
            return None
    except Exception:  # noqa: BLE001
        return None
    if dtype.hasobject or dtype.kind not in allowed_kinds:
        return None
    # Strictly scalar () or 1-element 1D (1,); reject (0,), multi-element, or higher-rank shapes.
    if shape not in ((), (1,)):
        return None
    nbytes = int(dtype.itemsize)
    avail = len(raw_bytes) - bio.tell()
    if nbytes < 0 or nbytes > avail or nbytes > int(max_payload_bytes):
        return None
    if nbytes == 0:
        return "" if dtype.kind in ("U", "S") else None
    payload = raw_bytes[bio.tell() : bio.tell() + nbytes]
    return np.frombuffer(payload, dtype=dtype, count=1)[0]


def _decode_bounded_npy_scalar_str(raw_bytes: bytes, *, max_utf8_bytes: int) -> str | None:
    """Decode a scalar/singleton NPY string array with strict pre-allocation header validation."""
    val = _decode_bounded_npy_scalar(
        raw_bytes,
        allowed_kinds=("U", "S"),
        max_payload_bytes=int(max_utf8_bytes) * 4,
        allow_raw_utf8=True,
    )
    if val is None:
        return None
    if isinstance(val, (bytes, np.bytes_)):
        return bytes(val).decode("utf-8", errors="ignore")
    return str(val)


def _read_bounded_npz_scalar(
    zip_obj: Any,
    zip_names: set[str],
    key: str,
    *,
    allowed_kinds: tuple[str, ...],
    max_payload_bytes: int,
    allow_raw_utf8: bool = False,
) -> Any | None:
    """Read a scalar/singleton NPZ member using NpzFile precedence without oversized allocation."""
    if zip_obj is None:
        return None
    member_name = key if key in zip_names else (f"{key}.npy" if f"{key}.npy" in zip_names else None)
    if member_name is None:
        return None
    info = zip_obj.getinfo(member_name)
    max_raw_bytes = int(max_payload_bytes) + 4096
    if int(info.file_size) > max_raw_bytes:
        return None
    try:
        with zip_obj.open(info, "r") as zfp:
            raw_bytes = zfp.read(max_raw_bytes + 1)
    except Exception:  # noqa: BLE001
        return None
    if len(raw_bytes) > max_raw_bytes:
        return None
    return _decode_bounded_npy_scalar(
        raw_bytes,
        allowed_kinds=allowed_kinds,
        max_payload_bytes=max_payload_bytes,
        allow_raw_utf8=allow_raw_utf8,
    )


def _parse_npz_bool_scalar(val: Any) -> bool | None:
    """Strictly parse a scalar NPZ boolean value (rejects ``"False"`` / ``"0"`` as False)."""
    if val is None:
        return None
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, float, np.integer, np.floating)):
        return bool(val != 0) if np.isfinite(val) else None
    if isinstance(val, (bytes, np.bytes_)):
        text = bytes(val).decode("utf-8", errors="ignore").strip().lower()
    elif isinstance(val, (str, np.str_)):
        text = str(val).strip().lower()
    else:
        return None
    if text in {"1", "true", "yes", "on"}:
        return True
    if text in {"0", "false", "no", "off", ""}:
        return False
    return None


def _parse_npz_bool_flag(arr: np.ndarray) -> bool | None:
    """Strictly parse a scalar NPZ boolean flag array (rejects ``"False"`` / ``"0"`` as False)."""
    if arr.size < 1:
        return None
    return _parse_npz_bool_scalar(arr.reshape(-1)[0])


def _load_npz_trajectory(
    path: Path,
    *,
    fallback_dof_names: tuple[str, ...] | None,
    source_fps: float | None = None,
) -> SourceTrajectory:
    with np.load(path, allow_pickle=False) as data:
        keys = set(data.files)
        zip_obj = getattr(data, "zip", None)
        zip_names = set(zip_obj.namelist()) if zip_obj is not None else set()
        jq_key = next((k for k in ("joint_q", "qpos", "q") if k in keys), None)
        meta = {}
        if jq_key is None:
            if not ISAACLAB_TRAINING_KEYS.issubset(keys):
                raise ValueError(
                    f"{path}: npz has neither joint_q/qpos/q nor the IsaacLab "
                    f"training-convention schema (keys: {sorted(keys)})"
                )
            joint_q, dof_names = decode_isaaclab_trajectory(data)
            meta = {"source_format": "isaaclab_training_convention_npz"}
        else:
            joint_q = np.asarray(data[jq_key], dtype=np.float32)
            if "dof_names" in keys:
                dof_names = tuple(str(n) for n in data["dof_names"].tolist())
            else:
                dof_names = _align_trajectory_dof_names(
                    joint_q.shape[1] - 7,
                    fallback_dof_names,
                )
            if "hhtools_export" in keys and "meta_json" in keys:
                import json

                mj_raw = _read_bounded_npz_scalar(
                    zip_obj,
                    zip_names,
                    "meta_json",
                    allowed_kinds=("U", "S"),
                    max_payload_bytes=_MAX_R2R_CALIBRATION_BYTES * 4,
                    allow_raw_utf8=True,
                )
                mj_str: str | None = None
                if mj_raw is not None:
                    mj_str = (
                        bytes(mj_raw).decode("utf-8", errors="ignore")
                        if isinstance(mj_raw, (bytes, np.bytes_))
                        else str(mj_raw)
                    )
                if mj_str is not None and len(mj_str.encode("utf-8")) <= _MAX_R2R_CALIBRATION_BYTES:
                    try:
                        parsed_meta = json.loads(mj_str)
                    except json.JSONDecodeError:
                        parsed_meta = None
                    if isinstance(parsed_meta, dict):
                        for mk, mv in parsed_meta.items():
                            if isinstance(mv, (bool, int, float, str)):
                                meta[str(mk)] = mv
            # Dedicated top-level grounding flags are authoritative even if meta_json is large;
            # decode them with pre-allocation NPY header validation too.
            for flag_k in (
                "flight_preserved",
                "sole_grounded",
                "terrain_grounded",
                "objects_grounded",
            ):
                if flag_k in keys:
                    raw_flag = _read_bounded_npz_scalar(
                        zip_obj,
                        zip_names,
                        flag_k,
                        allowed_kinds=("b", "i", "u", "f", "U", "S"),
                        max_payload_bytes=256,
                    )
                    flag_val = _parse_npz_bool_scalar(raw_flag)
                    if flag_val is True:
                        meta[flag_k] = True
                    elif flag_val is False and flag_k in meta:
                        meta[flag_k] = False
            if "robot_name" in keys:
                rn_raw = _read_bounded_npz_scalar(
                    zip_obj,
                    zip_names,
                    "robot_name",
                    allowed_kinds=("U", "S"),
                    max_payload_bytes=_MAX_R2R_CALIBRATION_BYTES * 4,
                )
                if rn_raw is not None:
                    rn = (
                        bytes(rn_raw).decode("utf-8", errors="ignore")
                        if isinstance(rn_raw, (bytes, np.bytes_))
                        else str(rn_raw)
                    ).strip()
                    if rn and len(rn.encode("utf-8")) <= _MAX_R2R_CALIBRATION_BYTES:
                        meta["robot"] = rn
            if "retarget_backend" in keys and "retarget_backend" not in meta:
                rb_raw = _read_bounded_npz_scalar(
                    zip_obj,
                    zip_names,
                    "retarget_backend",
                    allowed_kinds=("U", "S"),
                    max_payload_bytes=1024,
                )
                if rb_raw is not None:
                    rb = (
                        bytes(rb_raw).decode("utf-8", errors="ignore")
                        if isinstance(rb_raw, (bytes, np.bytes_))
                        else str(rb_raw)
                    ).strip()
                    if rb:
                        meta["retarget_backend"] = rb
        declared = None
        for k in ("sample_rate", "fps", "framerate"):
            if k in keys:
                sr_raw = _read_bounded_npz_scalar(
                    zip_obj,
                    zip_names,
                    k,
                    allowed_kinds=("i", "u", "f", "U", "S"),
                    max_payload_bytes=256,
                )
                if sr_raw is not None:
                    try:
                        declared = float(
                            bytes(sr_raw).decode("utf-8", errors="ignore")
                            if isinstance(sr_raw, (bytes, np.bytes_))
                            else sr_raw
                        )
                    except (TypeError, ValueError):
                        declared = None
                break
        fps = _resolve_source_framerate(declared, source_fps)
        quat_fmt = "xyzw"
        if jq_key is not None and "root_quat_format" in keys:
            qf_raw = _read_bounded_npz_scalar(
                zip_obj,
                zip_names,
                "root_quat_format",
                allowed_kinds=("U", "S"),
                max_payload_bytes=256,
            )
            if qf_raw is not None:
                quat_fmt = (
                    bytes(qf_raw).decode("utf-8", errors="ignore")
                    if isinstance(qf_raw, (bytes, np.bytes_))
                    else str(qf_raw)
                ).lower()
    if quat_fmt == "wxyz":
        joint_q = _wxyz_to_xyzw(joint_q)
    return SourceTrajectory(joint_q=joint_q, dof_names=dof_names, framerate=fps, meta=meta)


def load_source_trajectory(
    path: str | Path,
    *,
    source_model: URDFRobotModel | None = None,
    source_fps: float | None = None,
) -> SourceTrajectory:
    """Load a robot trajectory in hhtools or IsaacLab training NPZ layout.

    Supports ``.csv`` (with comment header, with header-only, or pure numeric),
    ``.pkl``, and ``.npz``.  When the file omits DOF names, the source robot's
    ``dof_order`` is used as a fallback.  Pure numeric CSV (no ``#`` comments,
    no column header) infers ``sample_rate`` from the first two ``time`` values.

    ``source_fps`` is used only when the file has no ``time`` / ``sample_rate``
    metadata (e.g. MotionDecode header-only CSV).  Defaults to
    :data:`DEFAULT_SOURCE_FRAMERATE` (50).
    """
    path = Path(path)
    suffix = path.suffix.lower()
    fallback = tuple(source_model.dof_names()) if source_model is not None else None
    if suffix == ".csv":
        traj = _load_csv_trajectory(
            path,
            fallback_dof_names=fallback,
            source_fps=source_fps,
        )
    elif suffix in (".pkl", ".pickle"):
        traj = _load_pkl_trajectory(
            path,
            fallback_dof_names=fallback,
            source_fps=source_fps,
        )
    elif suffix == ".npz":
        traj = _load_npz_trajectory(
            path,
            fallback_dof_names=fallback,
            source_fps=source_fps,
        )
    else:
        raise ValueError(
            f"unsupported source trajectory format {suffix!r}; expected .csv / .pkl / .npz"
        )
    if traj.joint_q.ndim != 2 or traj.joint_q.shape[1] < 8:
        raise ValueError(f"{path}: parsed joint_q shape {traj.joint_q.shape} is not (F, 7+N)")
    return traj


def trajectory_to_retargeted_motion(
    source_model: URDFRobotModel,
    traj: SourceTrajectory,
    *,
    name: str = "source",
) -> RetargetedMotion:
    """Wrap a parsed source trajectory as a :class:`RetargetedMotion`.

    Used purely to *visualise / play back* the uploaded source clip through the
    existing ``serialize_robot_trajectory`` path (no retarget involved).
    """
    from hhtools.core.grounding import (
        FLIGHT_PRESERVED_META_KEY,
        SOLE_GROUNDED_META_KEY,
        is_meta_flag_true,
    )

    traj_meta = getattr(traj, "meta", None)
    meta_out: dict[str, object] = {"robot": source_model.preset.name}
    for flag_key in (
        FLIGHT_PRESERVED_META_KEY,
        SOLE_GROUNDED_META_KEY,
        "terrain_grounded",
        "objects_grounded",
    ):
        if is_meta_flag_true(traj_meta, flag_key):
            meta_out[flag_key] = True
    return RetargetedMotion(
        name=name,
        joint_q=np.asarray(traj.joint_q, dtype=np.float32),
        sample_rate=float(traj.framerate),
        dof_names=tuple(traj.dof_names),
        root_coord_count=7,
        meta=meta_out,
    )


# ---------------------------------------------------------------------------
# Calibration IO (independent of the validated human-reference machinery)
# ---------------------------------------------------------------------------


_R2R_CALIBRATION_PREFIX = "r2r_calibration_"
_R2R_CALIBRATION_SUFFIX = ".yaml"
_R2R_CALIBRATION_KIND = "robot_to_robot"
_MAX_R2R_CALIBRATION_BYTES = 1024 * 1024
_PORTABLE_CALIBRATION_COMPONENT = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,126}$")
_WINDOWS_RESERVED_COMPONENTS = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)


def _is_windows_reserved_component(value: str) -> bool:
    return value.rstrip(" .").split(".", 1)[0].upper() in _WINDOWS_RESERVED_COMPONENTS


def _validated_robot_identity(value: str, *, field: str) -> str:
    """Validate a logical robot id without turning it into a filesystem path."""

    if not isinstance(value, str) or not value or len(value) > 512:
        raise ValueError(f"{field} must be a non-empty string of at most 512 characters")
    if any(ord(char) < 32 or ord(char) == 127 for char in value):
        raise ValueError(f"{field} contains a control character")
    return value


def _portable_calibration_component(value: str) -> str:
    """Return a readable, collision-resistant filename component.

    Registry ids normally fit the portable subset, so names such as
    ``g1_29dof`` and ``rp1`` keep their historical filenames.  An id containing
    a separator, drive marker, Unicode, or a Windows device name is represented
    by a digest instead of lossy character replacement.
    """

    identity = _validated_robot_identity(value, field="robot identity")
    if (
        _PORTABLE_CALIBRATION_COMPONENT.fullmatch(identity)
        and identity not in {".", ".."}
        and not identity.endswith(".")
        and not _is_windows_reserved_component(identity)
    ):
        return identity
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()
    return f"id-{digest}"


def _safe_target_component(name: str) -> str:
    """Use the same per-preset directory convention as H2R calibration."""

    value = _validated_robot_identity(name, field="target_robot").strip()
    normalized = value.replace("\\", "/")
    posix = PurePosixPath(normalized)
    windows = PureWindowsPath(value)
    if (
        not value
        or posix.is_absolute()
        or windows.is_absolute()
        or bool(windows.drive)
        or len(posix.parts) != 1
        or posix.name in {"", ".", ".."}
        or _is_windows_reserved_component(value)
        or value.endswith((" ", "."))
        or any(char in '<>:"|?*' for char in value)
    ):
        raise ValueError(f"unsafe target_robot for calibration storage: {name!r}")
    return posix.name


def _calibration_filename(source_name: str) -> str:
    return (
        f"{_R2R_CALIBRATION_PREFIX}"
        f"{_portable_calibration_component(source_name)}"
        f"{_R2R_CALIBRATION_SUFFIX}"
    )


def _user_robot_root(user_root: str | Path | None) -> Path:
    if user_root is not None:
        return Path(user_root).expanduser()
    from hhtools.utils.paths import user_robot_dir

    return user_robot_dir()


def _path_below(root: Path, relative: str) -> Path:
    """Join one generated child and prove that it remains below ``root``."""

    resolved_root = root.expanduser().resolve(strict=False)
    candidate = (resolved_root / relative).resolve(strict=False)
    try:
        candidate.relative_to(resolved_root)
    except ValueError as err:  # defensive: components above are already encoded
        raise ValueError("calibration path escapes its storage root") from err
    return candidate


def r2r_calibration_path(target_dir: str | Path, source_name: str) -> Path:
    """Return the legacy/bundled calibration path beside a target URDF.

    Standard registry ids retain the historical filename.  Unsafe ids use a
    digest; :func:`resolve_r2r_calibration_file` still discovers old sanitized
    sibling files by inspecting and validating their payload.
    """

    # The generated filename is one portable component, so joining it cannot
    # escape ``target_dir``.  Keep the caller's relative/absolute path form for
    # backwards compatibility with the original public helper.
    return Path(target_dir).expanduser() / _calibration_filename(source_name)


def r2r_user_calibration_path(
    target_robot: str,
    source_name: str,
    *,
    user_root: str | Path | None = None,
) -> Path:
    """Return the writable per-user override path for one robot pair."""

    target_component = _safe_target_component(target_robot)
    root = _user_robot_root(user_root)
    target_root = _path_below(root, target_component)
    return _path_below(target_root, _calibration_filename(source_name))


def _validated_joint_q(value: object, *, path: Path | None = None) -> dict[str, float]:
    where = f"{path}: " if path is not None else ""
    if not isinstance(value, Mapping) or not value:
        raise ValueError(f"{where}calibrated_joint_q must be a non-empty mapping")
    out: dict[str, float] = {}
    for raw_name, raw_value in value.items():
        if not isinstance(raw_name, str) or not raw_name:
            raise ValueError(f"{where}calibrated_joint_q contains an invalid joint name")
        if any(ord(char) < 32 or ord(char) == 127 for char in raw_name):
            raise ValueError(
                f"{where}calibrated_joint_q joint {raw_name!r} contains a control character"
            )
        if isinstance(raw_value, bool) or not isinstance(raw_value, int | float):
            raise ValueError(f"{where}joint {raw_name!r} must contain a numeric angle")
        angle = float(raw_value)
        if not math.isfinite(angle):
            raise ValueError(f"{where}joint {raw_name!r} contains a non-finite angle")
        out[raw_name] = angle
    return out


def _validated_r2r_payload(
    value: object,
    *,
    source_robot: str,
    target_robot: str | None,
    path: Path,
) -> tuple[str, dict[str, float], str]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{path}: calibration yaml root must be a mapping")
    if value.get("kind") != _R2R_CALIBRATION_KIND:
        raise ValueError(f"{path}: calibration kind must be {_R2R_CALIBRATION_KIND!r}")
    stored_target = value.get("target_robot")
    stored_source = value.get("source_robot")
    if not isinstance(stored_target, str):
        raise ValueError(f"{path}: target_robot must be a string")
    if not isinstance(stored_source, str):
        raise ValueError(f"{path}: source_robot must be a string")
    _validated_robot_identity(stored_target, field="target_robot")
    _validated_robot_identity(stored_source, field="source_robot")
    if stored_source != source_robot:
        raise ValueError(
            f"{path}: calibration source {stored_source!r} does not match "
            f"requested source {source_robot!r}"
        )
    if target_robot is not None and stored_target != target_robot:
        raise ValueError(
            f"{path}: calibration target {stored_target!r} does not match "
            f"requested target {target_robot!r}"
        )
    notes = value.get("notes", "")
    if not isinstance(notes, str) or len(notes) > 8_192:
        raise ValueError(f"{path}: calibration notes must be a bounded string")
    return (
        stored_target,
        _validated_joint_q(
            value.get("calibrated_joint_q"),
            path=path,
        ),
        notes,
    )


def _read_r2r_payload(
    path: Path,
    *,
    source_robot: str,
    target_robot: str | None,
) -> tuple[str, dict[str, float], str]:
    import yaml

    try:
        stat = path.lstat()
    except FileNotFoundError:
        raise
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{path}: calibration must be a regular non-symlink file")
    if stat.st_size > _MAX_R2R_CALIBRATION_BYTES:
        raise ValueError(f"{path}: calibration exceeds {_MAX_R2R_CALIBRATION_BYTES} bytes")
    try:
        with path.open("r", encoding="utf-8") as fp:
            data = yaml.safe_load(fp)
    except (OSError, UnicodeError, yaml.YAMLError) as err:
        raise ValueError(f"{path}: calibration could not be parsed: {err}") from err
    return _validated_r2r_payload(
        data,
        source_robot=source_robot,
        target_robot=target_robot,
        path=path,
    )


def _legacy_r2r_candidates(directory: Path, *, canonical: Path) -> list[Path]:
    """Return contained old lossy filenames for read-only compatibility."""

    if not directory.is_dir():
        return []
    out: list[Path] = []
    resolved_directory = directory.resolve(strict=True)
    for candidate in sorted(directory.glob("r2r_calibration_*.yaml")):
        try:
            resolved = candidate.resolve(strict=True)
            resolved.relative_to(resolved_directory)
        except (OSError, ValueError):
            continue
        if resolved == canonical.resolve(strict=False) or candidate.is_symlink():
            continue
        out.append(resolved)
    return out


def _legacy_r2r_path(directory: Path, source_name: str) -> Path | None:
    """Recreate the historical lossy filename when it is still path-safe."""

    component = source_name.replace("/", "_").replace(":", "_")
    if _portable_calibration_component(component) != component:
        return None
    return directory.resolve(strict=False) / (
        f"{_R2R_CALIBRATION_PREFIX}{component}{_R2R_CALIBRATION_SUFFIX}"
    )


def _resolve_r2r_calibration(
    target_dir: str | Path,
    source_name: str,
    *,
    target_robot: str | None,
    user_root: str | Path | None,
) -> tuple[Path, dict[str, float]] | None:
    source = _validated_robot_identity(source_name, field="source_robot")
    expected_target = (
        _validated_robot_identity(target_robot, field="target_robot")
        if target_robot is not None
        else None
    )
    target_path = Path(target_dir).expanduser().resolve(strict=False)
    inferred_target = expected_target or target_path.name
    user_path = r2r_user_calibration_path(
        inferred_target,
        source,
        user_root=user_root,
    )
    bundled_path = r2r_calibration_path(target_path, source)
    from hhtools.utils.paths import user_calibration_overlay_dir

    overlay_directory = user_calibration_overlay_dir(
        _safe_target_component(inferred_target), user_root=user_root
    )
    overlay_path = _path_below(overlay_directory, _calibration_filename(source))
    if overlay_path.exists() or overlay_path.is_symlink():
        _stored_target, joint_q, _notes = _read_r2r_payload(
            overlay_path,
            source_robot=source,
            target_robot=expected_target,
        )
        return overlay_path, joint_q

    # A canonical user override is authoritative.  If it exists but is invalid,
    # surface that error rather than silently falling back to a bundled default.
    if user_path.exists() or user_path.is_symlink():
        _stored_target, joint_q, _notes = _read_r2r_payload(
            user_path,
            source_robot=source,
            target_robot=expected_target,
        )
        return user_path, joint_q

    user_legacy_path = _legacy_r2r_path(user_path.parent, source)
    if (
        user_legacy_path is not None
        and user_legacy_path != user_path
        and (user_legacy_path.exists() or user_legacy_path.is_symlink())
    ):
        _stored_target, joint_q, _notes = _read_r2r_payload(
            user_legacy_path,
            source_robot=source,
            target_robot=expected_target,
        )
        return user_legacy_path, joint_q

    user_legacy: list[tuple[Path, dict[str, float]]] = []
    for candidate in _legacy_r2r_candidates(user_path.parent, canonical=user_path):
        try:
            _stored_target, joint_q, _notes = _read_r2r_payload(
                candidate,
                source_robot=source,
                target_robot=expected_target,
            )
        except ValueError:
            continue
        user_legacy.append((candidate, joint_q))
    if len(user_legacy) > 1:
        raise ValueError(
            f"multiple user R2R calibrations match target={inferred_target!r}, source={source!r}"
        )
    if user_legacy:
        return user_legacy[0]

    if bundled_path.exists() or bundled_path.is_symlink():
        _stored_target, joint_q, _notes = _read_r2r_payload(
            bundled_path,
            source_robot=source,
            target_robot=expected_target,
        )
        return bundled_path, joint_q

    bundled_legacy_path = _legacy_r2r_path(target_path, source)
    if (
        bundled_legacy_path is not None
        and bundled_legacy_path != bundled_path
        and (bundled_legacy_path.exists() or bundled_legacy_path.is_symlink())
    ):
        _stored_target, joint_q, _notes = _read_r2r_payload(
            bundled_legacy_path,
            source_robot=source,
            target_robot=expected_target,
        )
        return bundled_legacy_path, joint_q

    bundled_legacy: list[tuple[Path, dict[str, float]]] = []
    for candidate in _legacy_r2r_candidates(target_path, canonical=bundled_path):
        try:
            _stored_target, joint_q, _notes = _read_r2r_payload(
                candidate,
                source_robot=source,
                target_robot=expected_target,
            )
        except ValueError:
            continue
        bundled_legacy.append((candidate, joint_q))
    if len(bundled_legacy) > 1:
        raise ValueError(
            f"multiple bundled R2R calibrations match target={inferred_target!r}, source={source!r}"
        )
    return bundled_legacy[0] if bundled_legacy else None


def resolve_r2r_calibration_file(
    target_dir: str | Path,
    source_name: str,
    *,
    target_robot: str | None = None,
    user_root: str | Path | None = None,
) -> Path | None:
    """Resolve a validated R2R calibration, preferring a user override."""

    resolved = _resolve_r2r_calibration(
        target_dir,
        source_name,
        target_robot=target_robot,
        user_root=user_root,
    )
    return resolved[0] if resolved is not None else None


def load_r2r_calibration_file(
    path: str | Path,
    *,
    source_robot: str,
    target_robot: str,
) -> dict[str, float]:
    """Load one exact pair-calibration file without performing path discovery."""

    _stored_target, joint_q, _notes = _read_r2r_payload(
        Path(path),
        source_robot=_validated_robot_identity(source_robot, field="source_robot"),
        target_robot=_validated_robot_identity(target_robot, field="target_robot"),
    )
    return dict(joint_q)


def load_r2r_calibration_record_file(
    path: str | Path,
    *,
    source_robot: str,
    target_robot: str,
) -> tuple[dict[str, float], str]:
    """Load one exact pair pose together with its optional audit note."""

    _stored_target, joint_q, notes = _read_r2r_payload(
        Path(path),
        source_robot=_validated_robot_identity(source_robot, field="source_robot"),
        target_robot=_validated_robot_identity(target_robot, field="target_robot"),
    )
    return dict(joint_q), notes


def _atomic_write_r2r_payload(path: Path, payload: Mapping[str, object]) -> None:
    import yaml

    path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix=f".{path.name}.",
            suffix=".tmp",
            dir=path.parent,
            delete=False,
        ) as fp:
            temporary = Path(fp.name)
            yaml.safe_dump(payload, fp, sort_keys=True, default_flow_style=False)
            fp.flush()
            os.fsync(fp.fileno())
        os.replace(temporary, path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _is_readonly_write_error(error: OSError) -> bool:
    return isinstance(error, PermissionError) or error.errno in {
        errno.EACCES,
        errno.EPERM,
        errno.EROFS,
    }


def _user_r2r_override_exists(user_path: Path) -> bool:
    """Whether this target preset has adopted user-layer R2R storage."""

    if user_path.exists() or user_path.is_symlink():
        return True
    try:
        return any(user_path.parent.glob("r2r_calibration_*.yaml"))
    except OSError:
        return False


def save_r2r_calibration(
    target_dir: str | Path,
    *,
    target_robot: str,
    source_robot: str,
    calibrated_joint_q: dict[str, float],
    user_root: str | Path | None = None,
    prefer_user_overlay: bool = False,
    notes: str = "",
) -> Path:
    """Atomically save a pair pose, optionally forcing managed user storage."""

    target = _validated_robot_identity(target_robot, field="target_robot")
    source = _validated_robot_identity(source_robot, field="source_robot")
    joint_q = _validated_joint_q(calibrated_joint_q)
    if not isinstance(notes, str) or len(notes) > 8_192:
        raise ValueError("calibration notes must be a bounded string")
    payload = {
        "kind": _R2R_CALIBRATION_KIND,
        "target_robot": target,
        "source_robot": source,
        "calibrated_joint_q": {k: joint_q[k] for k in sorted(joint_q)},
    }
    if notes:
        payload["notes"] = notes
    sibling = r2r_calibration_path(target_dir, source)
    user_path = r2r_user_calibration_path(target, source, user_root=user_root)
    from hhtools.utils.paths import (
        HHTOOLS_BUNDLED_ROBOT_PATH_ENV,
        is_bundled_asset_path,
        user_calibration_overlay_dir,
    )

    overlay_directory = user_calibration_overlay_dir(
        _safe_target_component(target), user_root=user_root
    )
    overlay_path = _path_below(overlay_directory, _calibration_filename(source))
    bundled_directory = Path(target_dir).expanduser().resolve(strict=False)
    use_user_overlay = prefer_user_overlay or is_bundled_asset_path(
        bundled_directory,
        env_var=HHTOOLS_BUNDLED_ROBOT_PATH_ENV,
    )
    overlaps_bundle = user_path.parent.is_relative_to(
        bundled_directory
    ) or bundled_directory.is_relative_to(user_path.parent)
    if _user_r2r_override_exists(overlay_path) or (use_user_overlay and overlaps_bundle):
        if overlay_directory.is_relative_to(bundled_directory):
            raise ValueError("calibration overlay must be outside the registered robot bundle")
        _atomic_write_r2r_payload(overlay_path, payload)
        return overlay_path

    # Once a user override exists it remains authoritative, even in a source
    # checkout whose sibling directory becomes writable again.
    same_storage_path = sibling.resolve(strict=False) == user_path.resolve(strict=False)
    if use_user_overlay or _user_r2r_override_exists(user_path) or same_storage_path:
        _atomic_write_r2r_payload(user_path, payload)
        return user_path

    try:
        _atomic_write_r2r_payload(sibling, payload)
        return sibling
    except OSError as err:
        if not _is_readonly_write_error(err):
            raise
    _atomic_write_r2r_payload(user_path, payload)
    return user_path


def load_r2r_calibration(
    target_dir: str | Path,
    source_name: str,
    *,
    target_robot: str | None = None,
    user_root: str | Path | None = None,
) -> dict[str, float] | None:
    """Load one validated R2R calibration with user-over-bundled precedence.

    ``target_robot`` remains optional for source compatibility.  New callers
    should pass it so a copied calibration cannot be applied to another target
    preset that happens to share the same directory.
    """

    resolved = _resolve_r2r_calibration(
        target_dir,
        source_name,
        target_robot=target_robot,
        user_root=user_root,
    )
    return dict(resolved[1]) if resolved is not None else None


# ---------------------------------------------------------------------------
# Scaler config + retarget
# ---------------------------------------------------------------------------


def _build_scaler_config(
    source_model: URDFRobotModel,
    target_model: URDFRobotModel,
    calibrated_joint_q: dict[str, float],
):
    from hhtools.retarget.calibration.calibration import (
        RobotRetargetCalibration,
        build_scaler_config_soma_style,
    )
    from hhtools.retarget.newton_basic.rest_pose import rest_pose_from_reference
    from hhtools.robot.foot_geometry import model_pose_locks, snapshot_configuration

    with model_pose_locks(source_model, target_model):
        saved_src = snapshot_configuration(source_model)
        saved_tgt = snapshot_configuration(target_model)
        try:
            ref = build_source_reference_pose(source_model)
            rest_pose = rest_pose_from_reference(ref)
            identity_map = {n: n for n in ref.joint_names}
            cal = RobotRetargetCalibration(
                robot=target_model.preset.name,
                reference=f"robot_{source_model.preset.name}",  # type: ignore[arg-type]
                calibrated_joint_q={str(k): float(v) for k, v in calibrated_joint_q.items()},
                notes="robot-to-robot calibration",
            )
            cfg = build_scaler_config_soma_style(
                cal,
                target_model,
                rest_pose,
                src_to_canonical=identity_map,
                reference_pose=ref,
            )
        finally:
            source_model.apply_configuration(saved_src)
            target_model.apply_configuration(saved_tgt)
    return cfg, ref


def _ensure_r2r_source_geometry_meta(
    source_model: URDFRobotModel,
    source_motion: Motion,
) -> Motion:
    """Ensure ``source_motion.meta`` carries consistent source sole/leg metrics.

    Returns a shallow copy when keys are backfilled (never mutating the caller's
    motion) so scaler calibration and Interaction-Mesh / FRAX-Scene share one
    identical ``d_src`` and upright leg-height reference even on motions built
    outside :func:`source_trajectory_to_motion`.
    """
    from hhtools.robot.foot_geometry import (
        model_pose_lock,
        robot_rest_hip_above_ankle_m,
        robot_rest_sole_depth_m,
    )

    raw_meta = getattr(source_motion, "meta", None)
    meta = dict(raw_meta) if isinstance(raw_meta, Mapping) else {}
    changed = False

    with model_pose_lock(source_model):
        if declared_source_floor_z_world(source_motion) is not None:
            has_sole = False
            if R2R_SOURCE_SOLE_THICKNESS_META_KEY in meta:
                try:
                    val = float(meta[R2R_SOURCE_SOLE_THICKNESS_META_KEY])
                    has_sole = np.isfinite(val) and val >= 0.0
                except (TypeError, ValueError):
                    has_sole = False
            if not has_sole:
                meta[R2R_SOURCE_SOLE_THICKNESS_META_KEY] = float(
                    robot_rest_sole_depth_m(source_model)
                )
                changed = True

        has_leg_h = False
        if R2R_SOURCE_REST_LEG_HEIGHT_META_KEY in meta:
            try:
                val = float(meta[R2R_SOURCE_REST_LEG_HEIGHT_META_KEY])
                has_leg_h = np.isfinite(val) and val > 0.05
            except (TypeError, ValueError):
                has_leg_h = False
        if not has_leg_h:
            rest_leg_h = robot_rest_hip_above_ankle_m(source_model)
            if rest_leg_h is not None:
                meta[R2R_SOURCE_REST_LEG_HEIGHT_META_KEY] = float(rest_leg_h)
                changed = True

    return replace(source_motion, meta=meta) if changed else source_motion


def _adjust_scaler_config_for_declared_sole_floor(
    cfg,
    source_model: URDFRobotModel,
    source_motion: Motion,
):
    """Compensate ``cfg.root_z_offset`` when ``source_motion`` declares a sole floor.

    ``build_scaler_config_soma_style`` computes ``root_z_offset`` against the
    ankle-only reference skeleton.  When ``source_motion`` declares
    :data:`SOURCE_FLOOR_META_KEY`, runtime floor normalization leaves standing
    source pelvis heights ``d_src`` higher than the ankle floor, so flat-IK
    targets float by ``+d_src`` unless ``root_z_offset`` subtracts
    ``d_src * scale_root``.  When the source motion does *not* declare a sole
    floor, ``cfg`` is returned untouched so ankle-grounded motions never sink.
    """
    from hhtools.retarget.newton_basic.config import ScalerConfig
    from hhtools.robot.foot_geometry import robot_rest_sole_depth_m

    if not isinstance(cfg, ScalerConfig) or declared_source_floor_z_world(source_motion) is None:
        return cfg

    meta = getattr(source_motion, "meta", None)
    d_src: float | None = None
    if isinstance(meta, Mapping) and R2R_SOURCE_SOLE_THICKNESS_META_KEY in meta:
        try:
            val = float(meta[R2R_SOURCE_SOLE_THICKNESS_META_KEY])
            if np.isfinite(val) and val >= 0.0:
                d_src = val
        except (TypeError, ValueError):
            d_src = None
    if d_src is None:
        d_src = robot_rest_sole_depth_m(source_model)
    if d_src <= 0.0:
        return cfg
    scale_root = float(cfg.joint_scales.get(cfg.root_joint, 1.0))
    return replace(
        cfg,
        root_z_offset=float(cfg.root_z_offset) - d_src * scale_root,
    )


def _lowest_canonical_foot_z(
    bone_names: list[str] | tuple[str, ...],
    positions_frame: NDArray,
) -> float | None:
    """Lowest ankle/foot Z in one skeleton frame (same keys as the yellow overlay)."""

    def _norm(name: str) -> str:
        return str(name).lower().replace("_", "").replace(" ", "")

    name_to_i = {_norm(n): i for i, n in enumerate(bone_names)}
    zs: list[float] = []
    pos = np.asarray(positions_frame, dtype=np.float64)
    for key in (
        "leftankle",
        "rightankle",
        "leftfoot",
        "rightfoot",
        "leftleg",
        "rightleg",
    ):
        idx = name_to_i.get(key)
        if idx is not None and idx < pos.shape[0]:
            zs.append(float(pos[idx, 2]))
    return min(zs) if zs else None


def align_retargeted_ankles_to_scaled_source(
    target_model: URDFRobotModel,
    source_model: URDFRobotModel,
    source_motion: Motion,
    retargeted: RetargetedMotion,
    calibrated_joint_q: dict[str, float],
    *,
    frame_index: int = 0,
) -> RetargetedMotion:
    """Deprecated opt-in root-Z shift matching target ankles to the yellow overlay.

    .. deprecated::
        :func:`retarget_robot_to_robot` now grounds target soles directly on
        ``z = 0`` (or the scaled scene frame).  Forcing target ankle height to
        ``source_ankle * ratio`` floats or sinks cross-stature target soles
        whenever source and target foot thicknesses do not scale identically.
    """
    warnings.warn(
        "align_retargeted_ankles_to_scaled_source is deprecated; R2R now grounds "
        "directly on target soles instead of matching scaled source ankles.",
        DeprecationWarning,
        stacklevel=2,
    )
    from hhtools.core.anatomy import motion_has_interaction_scene

    if motion_has_interaction_scene(source_motion):
        return retargeted

    q = np.asarray(retargeted.joint_q, dtype=np.float32)
    if q.ndim != 2 or q.shape[0] == 0 or q.shape[1] < 3:
        return retargeted

    from hhtools.core.grounding import retarget_source_floor_z_world
    from hhtools.retarget.calibration.calibration import uniform_overlay_scale_for_motion

    cfg, ref = _build_scaler_config(source_model, target_model, calibrated_joint_q)
    ik_canons = (
        frozenset(target_model.preset.ik_map.keys()) if target_model.preset.ik_map else frozenset()
    )
    ratio = float(
        uniform_overlay_scale_for_motion(
            cfg,
            float(ref.height_m),
            source_motion,
            ik_map_keys=ik_canons,
        )
    )
    names = list(source_motion.hierarchy.bone_names)
    src_pos = np.asarray(source_motion.positions, dtype=np.float64)
    f0 = int(np.clip(frame_index, 0, src_pos.shape[0] - 1))
    z_min = float(retarget_source_floor_z_world(source_motion))
    yellow_z = _lowest_canonical_foot_z(names, (src_pos[f0] - z_min) * ratio)
    if yellow_z is None:
        return retargeted

    from hhtools.robot.foot_geometry import (
        apply_retarget_dof,
        lowest_ankle_z,
        model_pose_lock,
        quat_xyzw_to_rotmat,
        snapshot_configuration,
    )

    f_ret = int(np.clip(f0, 0, q.shape[0] - 1))
    root = np.asarray(retargeted.root_trajectory[f_ret], dtype=np.float64)
    dof = np.asarray(retargeted.dof_trajectory[f_ret], dtype=np.float64)
    ik_map = dict(target_model.preset.ik_map) if target_model.preset.ik_map else {}
    with model_pose_lock(target_model):
        saved = snapshot_configuration(target_model)
        try:
            apply_retarget_dof(target_model, list(retargeted.dof_names), dof)
            ankle_local = lowest_ankle_z(
                target_model,
                ik_map,
                quat_xyzw_to_rotmat(root[3:7]),
            )
        finally:
            target_model.apply_configuration(saved)
    if ankle_local is None:
        return retargeted

    delta = float(yellow_z) - (float(root[2]) + float(ankle_local))
    if abs(delta) < 1e-4:
        return retargeted

    out = q.copy()
    out[:, 2] = out[:, 2] + np.float32(delta)
    meta = dict(getattr(retargeted, "meta", {}) or {})
    meta["r2r_yellow_ankle_align_m"] = float(delta)
    return replace(retargeted, joint_q=out, meta=meta)


def _mark_r2r_sole_grounded(
    retargeted: RetargetedMotion,
    source_motion: Motion,
) -> RetargetedMotion:
    """Stamp ``meta["sole_grounded"] = True`` on flat-ground R2R solver outputs.

    Every flat-ground R2R solver already plants the target robot's real mesh
    soles on ``z = 0`` (recording ``clip_floor_snap_m``).  Marking that state
    explicitly lets viewer serialization and CSV/PKL export preserve the
    solver's exact grounding instead of lifting the robot onto a scaled source
    ankle height.
    """
    from dataclasses import replace

    q = getattr(retargeted, "joint_q", None)
    meta = getattr(retargeted, "meta", None)
    if (
        getattr(source_motion, "terrain", None) is not None
        or q is None
        or not isinstance(meta, Mapping)
    ):
        return retargeted
    q_arr = np.asarray(q)
    from hhtools.core.grounding import FLIGHT_PRESERVED_META_KEY, is_meta_flag_true

    if (
        q_arr.ndim != 2
        or q_arr.shape[0] == 0
        or is_meta_flag_true(meta, "terrain_grounded")
        or is_meta_flag_true(meta, "objects_grounded")
        or is_meta_flag_true(meta, FLIGHT_PRESERVED_META_KEY)
        or meta.get("clip_floor_snap_applied") is not True
    ):
        return retargeted
    return replace(retargeted, meta={**meta, SOLE_GROUNDED_META_KEY: True})


def r2r_scene_scale_ratio(
    source_model,
    target_model,
    motion,
    calibrated_joint_q: dict[str, float],
) -> float:
    """Return the source-to-target scene scale used by R2R preview and export."""

    from hhtools.retarget.calibration.calibration import uniform_overlay_scale_for_motion

    config, reference = _build_scaler_config(
        source_model,
        target_model,
        calibrated_joint_q,
    )
    ik_canonicals = (
        frozenset(target_model.preset.ik_map.keys()) if target_model.preset.ik_map else frozenset()
    )
    return float(
        uniform_overlay_scale_for_motion(
            config,
            float(reference.height_m),
            motion,
            ik_map_keys=ik_canonicals,
        )
    )


def suggested_r2r_backend(profile: str, *, has_scene: bool = False) -> str:
    """Default retarget backend for an R2R upload profile.

    Scene profiles use the FRAX scene solver when FRAX is installed and
    interaction-mesh otherwise; plain trajectories use the default IK backend
    (FRAX when installed, otherwise Newton).
    """
    from hhtools.retarget.frax_backend import default_backend_for_motion

    prof = (profile or "mimic").strip().lower()
    return default_backend_for_motion(prof in ("intermimic", "meshmimic") or has_scene)


def retarget_robot_to_robot(
    source_model: URDFRobotModel,
    target_model: URDFRobotModel,
    *,
    calibrated_joint_q: dict[str, float],
    source_motion: Motion,
    backend: str | None = None,
    ik_iterations: int = 24,
    progress_callback=None,
    frax_config=None,
    frax_profile: str | None = None,
    window_repair: bool | None = None,
) -> RetargetedMotion:
    """Retarget a canonical ``source_motion`` (from source FK) onto the target.

    ``calibrated_joint_q`` is the target robot's hand-aligned pose matching the
    source robot's rest skeleton (saved by the R2R calibration step).

    ``backend`` is ``"frax"`` (CPU differential IK; the default when
    installed), ``"newton"`` (GPU IK; the fallback) or ``"interaction_mesh"``
    (MPC on terrain / interaction objects).  Terrain / objects attached to
    ``source_motion`` (see
    :func:`~hhtools.io.r2r_scene.attach_r2r_clip_scene_to_motion`) make
    ``"frax"`` run the FRAX scene solver and ``"interaction_mesh"`` the MPC.
    """
    norm_profile: str | None = None
    if frax_profile is not None:
        if not isinstance(frax_profile, str):
            raise ValueError(f"frax_profile must be a string, got {type(frax_profile).__name__}")
        cleaned = frax_profile.strip().lower()
        if cleaned:
            from hhtools.retarget.frax_backend.policies import PROFILE_EXPANSIONS

            if cleaned not in PROFILE_EXPANSIONS:
                raise ValueError(
                    f"frax_profile must be one of {sorted(PROFILE_EXPANSIONS)}, "
                    f"got {frax_profile!r}"
                )
            norm_profile = cleaned
    if frax_config is not None and norm_profile is not None:
        raise ValueError("pass either frax_config or frax_profile, not both")
    if not backend:
        from hhtools.retarget.frax_backend import default_ik_backend

        backend = default_ik_backend()
    backend = backend.strip().lower()
    if backend != "frax" and (
        norm_profile is not None or frax_config is not None or window_repair is True
    ):
        raise ValueError(
            f"frax_profile / frax_config / window_repair requires backend='frax', got {backend!r}"
        )
    effective_motion = _ensure_r2r_source_geometry_meta(source_model, source_motion)
    cfg, ref = _build_scaler_config(source_model, target_model, calibrated_joint_q)
    cfg = _adjust_scaler_config_for_declared_sole_floor(cfg, source_model, effective_motion)
    reference_key = f"robot_{source_model.preset.name}"
    identity_map = {n: n for n in ref.joint_names}

    if backend == "frax" and (
        effective_motion.terrain is not None or bool(effective_motion.objects)
    ):
        from hhtools.retarget.frax_backend import (
            FraxSceneConfig,
            FraxScenePipeline,
            frax_config_for_preset,
        )
        from hhtools.retarget.interaction_mesh.config import InteractionMeshPipelineConfig
        from hhtools.retarget.newton_basic.scaler import HumanToRobotScaler

        scaler = HumanToRobotScaler(
            effective_motion.hierarchy,
            cfg,
            human_height=float(ref.height_m),
        )
        eff_frax_cfg = frax_config
        eff_scene_cfg = None
        if eff_frax_cfg is not None:
            hmode = getattr(eff_frax_cfg, "hand_retarget_mode", "off")
            if hmode != "off":
                raise ValueError(
                    "hand_retarget_mode is only supported for H2R retargeting, not R2R "
                    f"(got {hmode!r})"
                )
            if window_repair is not None and bool(window_repair) != getattr(
                eff_frax_cfg, "window_repair", False
            ):
                eff_frax_cfg = eff_frax_cfg.with_overrides(window_repair=bool(window_repair))
        elif norm_profile is not None or window_repair is not None:
            r2r_overrides: dict[str, object] = {}
            if norm_profile is not None:
                r2r_overrides["profile"] = norm_profile
            if window_repair is not None:
                r2r_overrides["window_repair"] = bool(window_repair)
            eff_frax_cfg = frax_config_for_preset(target_model.preset, scene=True, **r2r_overrides)
            if getattr(eff_frax_cfg, "hand_retarget_mode", "off") != "off":
                eff_frax_cfg = eff_frax_cfg.with_overrides(hand_retarget_mode="off")
        if norm_profile is not None:
            eff_scene_cfg = FraxSceneConfig.from_profile(norm_profile)

        def _scene_cb(stage: str, cur: int, tot: int) -> None:
            if progress_callback is None:
                return
            tot = max(1, tot)
            cur = max(0, min(cur, tot))
            # precompute 0-30%, build 30-40%, solve (one compiled scan) 40-95%.
            if stage == "precompute":
                done = 0.3 * cur
            elif stage == "build":
                done = 0.3 * tot + 0.1 * cur
            elif stage == "mpc":
                done = 0.4 * tot + (0.55 * tot if cur >= tot else 0.0)
            else:
                done = 0.97 * tot
            progress_callback(max(0, min(tot - 1, int(round(done)))), tot)

        ret = FraxScenePipeline(
            target_model,
            scaler,
            front_config=InteractionMeshPipelineConfig(clip_floor_snap_robust=True),
            frax_config=eff_frax_cfg,
            scene_config=eff_scene_cfg,
            is_r2r=True,
        ).run(effective_motion, progress_callback=_scene_cb)
        return _mark_r2r_sole_grounded(ret, effective_motion)

    if backend == "interaction_mesh":
        from hhtools.retarget.interaction_mesh.config import InteractionMeshPipelineConfig
        from hhtools.retarget.interaction_mesh.pipeline import InteractionMeshPipeline
        from hhtools.retarget.newton_basic.scaler import HumanToRobotScaler

        scaler = HumanToRobotScaler(
            effective_motion.hierarchy,
            cfg,
            human_height=float(ref.height_m),
        )
        pipe = InteractionMeshPipeline(
            robot=target_model,
            scaler=scaler,
            cfg=InteractionMeshPipelineConfig(clip_floor_snap_robust=True),
        )

        def _im_cb(stage: str, cur: int, tot: int) -> None:
            if progress_callback is None:
                return
            tot = max(1, tot)
            cur = max(0, min(cur, tot))
            if stage == "precompute":
                done = max(1, int(round(0.3 * cur)))
            else:
                done = max(1, int(round(0.3 * tot + 0.7 * cur)))
            progress_callback(done, tot)

        try:
            try:
                ret = pipe.run(effective_motion, progress_callback=_im_cb)
            except TypeError:
                ret = pipe.run(effective_motion)
        except ModuleNotFoundError as err:
            if "osqp" in str(err).lower():
                raise ValueError(
                    "interaction-mesh retarget needs the OSQP solver. "
                    "Install it with `uv pip install osqp` (or re-run "
                    "`uv sync --extra web`)."
                ) from err
            raise
        return _mark_r2r_sole_grounded(ret, effective_motion)

    from hhtools.robot.retarget_profile import (
        build_feet_stabilizer_config,
        build_pipeline_config_for_preset,
    )

    feet_cfg = build_feet_stabilizer_config(
        target_model.preset,
        reference_key,
        model=target_model,
    )
    pipeline_cfg = replace(
        build_pipeline_config_for_preset(
            target_model.preset,
            reference_key,
            ik_iterations=ik_iterations,
        ),
        clip_floor_snap_robust=True,
    )
    if backend == "frax":
        from hhtools.retarget.frax_backend import FraxPipeline, frax_config_for_preset

        eff_frax_cfg = frax_config
        if eff_frax_cfg is not None:
            hmode = getattr(eff_frax_cfg, "hand_retarget_mode", "off")
            if hmode != "off":
                raise ValueError(
                    "hand_retarget_mode is only supported for H2R retargeting, not R2R "
                    f"(got {hmode!r})"
                )
            if window_repair is not None and bool(window_repair) != getattr(
                eff_frax_cfg, "window_repair", False
            ):
                eff_frax_cfg = eff_frax_cfg.with_overrides(window_repair=bool(window_repair))
        elif norm_profile is not None or window_repair is not None:
            r2r_overrides: dict[str, object] = {}
            if norm_profile is not None:
                r2r_overrides["profile"] = norm_profile
            if window_repair is not None:
                r2r_overrides["window_repair"] = bool(window_repair)
            eff_frax_cfg = frax_config_for_preset(target_model.preset, **r2r_overrides)
            if getattr(eff_frax_cfg, "hand_retarget_mode", "off") != "off":
                eff_frax_cfg = eff_frax_cfg.with_overrides(hand_retarget_mode="off")

        pipeline = FraxPipeline(
            target_model,
            scaler_config=cfg,
            pipeline_config=pipeline_cfg,
            feet_stabilizer_config=feet_cfg,
            human_height=float(ref.height_m),
            source_to_canonical=identity_map,
            frax_config=eff_frax_cfg,
            is_r2r=True,
        )
    else:
        from hhtools.retarget.newton_basic import NewtonBasicPipeline
        from hhtools.retarget.newton_basic._warp_config import configure as configure_warp

        configure_warp()
        pipeline = NewtonBasicPipeline(
            target_model,
            scaler_config=cfg,
            pipeline_config=pipeline_cfg,
            feet_stabilizer_config=feet_cfg,
            human_height=float(ref.height_m),
            source_to_canonical=identity_map,
            configure_warp=False,
        )
    try:
        ret = pipeline.run(effective_motion, progress_callback=progress_callback)
    except TypeError:
        ret = pipeline.run(effective_motion)
    return _mark_r2r_sole_grounded(ret, effective_motion)
