"""Lightweight identification of robot trajectory export files."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from hhtools.io.isaaclab_trajectory import ISAACLAB_TRAINING_KEYS, decode_isaaclab_trajectory

ROBOT_TRAJECTORY_EXTENSIONS = (".csv", ".pkl", ".npz")


def trajectory_robot_name(path: Path) -> str | None:
    """Return an embedded source-robot id when the trajectory declares one.

    Canonical hhtools CSV files carry ``# robot: <preset>`` before the column
    header.  Reading only that comment prefix keeps library discovery cheap and
    lets R2R hide trajectories known to belong to a different source robot.
    Foreign files without identity metadata remain selectable for compatibility.
    """

    path = Path(path)
    if path.suffix.casefold() != ".csv" or not path.is_file():
        return None
    try:
        with path.open(encoding="utf-8") as stream:
            for _index, line in zip(range(64), stream, strict=False):
                stripped = line.strip()
                if not stripped:
                    continue
                if not stripped.startswith("#"):
                    break
                key, separator, value = stripped.lstrip("#").strip().partition(":")
                if separator and key.strip().casefold() in {"robot", "source_robot"}:
                    robot = value.strip()
                    return robot or None
    except (OSError, UnicodeDecodeError):
        return None
    return None


def sniff_robot_csv(path: Path) -> bool:  # noqa: PLR0911 - each format exit is explicit
    """Return whether a CSV looks like a robot trajectory rather than an object track."""

    comment_meta: dict[str, str] = {}
    first_row: list[str] | None = None
    try:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                stripped = line.strip()
                if not stripped:
                    continue
                if stripped.startswith("#"):
                    body = stripped.lstrip("#").strip()
                    key, sep, val = body.partition(":")
                    if sep:
                        comment_meta[key.strip().lower()] = val.strip().lower()
                    continue
                first_row = [column.strip() for column in stripped.split(",")]
                break
    except (OSError, UnicodeDecodeError):
        return False
    if first_row is None:
        return False
    columns = [column.lower() for column in first_row]
    # Authoritative robot header columns always win (matches load_robot_csv).
    if "root_x" in columns or any(column.startswith("dof_") for column in columns):
        return True
    if "pos_x" in columns:
        return False
    has_robot_meta = bool(comment_meta.keys() & {"robot", "source_robot", "retarget_backend"})
    if not has_robot_meta and comment_meta.get("frame") == "retarget_robot":
        return False
    try:
        numbers = [float(column) for column in first_row]
    except ValueError:
        return False
    return len(numbers) >= 8


def joint_q_width_from_pkl(path: Path) -> int:  # noqa: PLR0911 - defensive format sniffer
    """Return joint-q column count for an hhtools robot-export pickle, else zero."""

    from hhtools.io.safe_pickle import safe_pickle_load

    if path.name.lower() == "terrain.pkl":
        return 0
    try:
        blob = safe_pickle_load(path)
    except Exception:  # noqa: BLE001 - format sniffer treats malformed inputs as non-matches
        return 0
    if not isinstance(blob, dict):
        return 0
    if "motion_data" in blob and not blob.get("hhtools_export"):
        robot = blob.get("robot")
        if not (isinstance(robot, dict) and "joint_q" in robot):
            return 0
    robot = blob.get("robot", blob)
    if not isinstance(robot, dict) or "joint_q" not in robot:
        return 0
    try:
        joint_q = np.asarray(robot["joint_q"])
    except Exception:  # noqa: BLE001 - format sniffer treats malformed inputs as non-matches
        return 0
    if joint_q.ndim != 2 or joint_q.shape[1] < 8:
        return 0
    return int(joint_q.shape[1])


def joint_q_width_from_npz(path: Path) -> int:
    """Return root-plus-DoF width for hhtools or IsaacLab training NPZ arrays."""

    try:
        archive = np.load(path, allow_pickle=False)
    except Exception:  # noqa: BLE001 - format sniffer treats malformed inputs as non-matches
        return 0
    try:
        with archive:
            keys = set(archive.files)
            joint_q_key = next(
                (key for key in ("joint_q", "qpos", "q") if key in keys),
                None,
            )
            if joint_q_key is None:
                if not ISAACLAB_TRAINING_KEYS.issubset(keys):
                    return 0
                joint_q, _ = decode_isaaclab_trajectory(archive)
                return int(joint_q.shape[1])
            joint_q = np.asarray(archive[joint_q_key])
            if joint_q.ndim != 2 or joint_q.shape[1] < 8:
                return 0
            return int(joint_q.shape[1])
    except Exception:  # noqa: BLE001 - format sniffer treats malformed inputs as non-matches
        return 0


_TRACK_OBJECT_SIDECAR_RE = re.compile(r"^track_(?:\d+_)?object_\d+_.*\.csv$", re.IGNORECASE)


def _is_headerless_track_object_sidecar(path: Path) -> bool:
    """True when ``track_[n_]object_<idx>_*.csv`` is an object sidecar rather than a robot CSV."""
    if not _TRACK_OBJECT_SIDECAR_RE.match(path.name):
        return False
    comment_meta: dict[str, str] = {}
    first_row: list[str] | None = None
    try:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                stripped = line.strip()
                if not stripped:
                    continue
                if stripped.startswith("#"):
                    body = stripped.lstrip("#").strip()
                    k, sep, v = body.partition(":")
                    if sep:
                        comment_meta[k.strip().lower()] = v.strip().lower()
                    continue
                first_row = [c.strip() for c in stripped.split(",")]
                break
    except (OSError, UnicodeDecodeError):
        return False
    # Authoritative robot comment metadata or robot header columns ALWAYS take precedence.
    if comment_meta.keys() & {"robot", "source_robot", "retarget_backend"}:
        return False
    if first_row is not None:
        cols_low = [c.lower() for c in first_row]
        if "root_x" in cols_low or any(c.startswith("dof_") for c in cols_low):
            return False
        if "pos_x" in cols_low:
            return True
    if "object" in comment_meta or comment_meta.get("frame") == "retarget_robot":
        return True
    if first_row is not None:
        try:
            nums = [float(c) for c in first_row]
        except ValueError:
            return False
        return 8 <= len(nums) <= 11
    return False


def is_human_sidecar_csv(path: Path) -> bool:
    """Return whether a CSV name is reserved for a human/object sidecar."""

    name = path.name.lower()
    if name == "motion_actor.csv" or (
        name.endswith(".csv") and name.startswith(("prop_", "object_"))
    ):
        return True
    return _is_headerless_track_object_sidecar(path)


def is_robot_export_trajectory(path: Path) -> bool:
    """Return whether a file has the structure of a supported robot trajectory export."""

    if not path.is_file():
        return False
    extension = path.suffix.lower()
    if extension not in ROBOT_TRAJECTORY_EXTENSIONS:
        return False
    if extension == ".csv":
        return not is_human_sidecar_csv(path) and sniff_robot_csv(path)
    if extension == ".pkl":
        return joint_q_width_from_pkl(path) > 0
    if extension == ".npz":
        return joint_q_width_from_npz(path) > 0
    return False


# Private compatibility aliases used by the existing service implementation.
_ROBOT_TRAJ_EXTS = ROBOT_TRAJECTORY_EXTENSIONS
_is_robot_export_trajectory = is_robot_export_trajectory
_joint_q_width_from_npz = joint_q_width_from_npz
_joint_q_width_from_pkl = joint_q_width_from_pkl
_sniff_robot_csv = sniff_robot_csv


__all__ = [
    "ROBOT_TRAJECTORY_EXTENSIONS",
    "is_robot_export_trajectory",
    "joint_q_width_from_npz",
    "joint_q_width_from_pkl",
    "sniff_robot_csv",
    "trajectory_robot_name",
]
