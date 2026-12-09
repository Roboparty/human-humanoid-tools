# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
# Adapted in part from Extreme Motion Retargeting (EMR, Apache-2.0).
"""High-level strict-causal :class:`TeleopEngine`, wire schema, and offline motion replay."""

from __future__ import annotations

import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from hhtools.core.motion import Motion
from hhtools.retarget.dexterous.human_hand import (
    FINGER_NAMES,
    HAND_FINGERTIP_INDICES,
    N_HAND_KEYPOINTS,
    Side,
)
from hhtools.retarget.ik_pipeline import RetargetedMotion
from hhtools.retarget.teleop.filters import (
    ConditionedTrackerState,
    JumpGateConfig,
    OneEuroConfig,
    PoseStreamConditioner,
    SE3FilterConfig,
    normalize_quat_xyzw,
)
from hhtools.retarget.teleop.hands import (
    HandTeleopConfig,
    HandTeleopMode,
    StreamingHandRetargeter,
)
from hhtools.retarget.teleop.locomotion import (
    VALID_TRACKING_MODES,
    TeleopLocomotionConfig,
    TeleopLocomotionSolver,
    TrackingMode,
    canonicalize_tracker_name,
)
from hhtools.robot.loader import URDFRobotModel

__all__ = [
    "LatencySummary",
    "TeleopConfig",
    "TeleopEngine",
    "TeleopFrame",
    "TeleopStepResult",
    "build_motion_slot_map",
    "extract_motion_teleop_frame",
]

_MAX_WIRE_TRACKERS = 64
_DEFAULT_QUAT_XYZW = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
_MIN_VALID_HAND_SPAN_M = 0.015
_DISTAL_TIP_RATIO = 0.65


def _parse_wire_bool(raw: Any, field_name: str, *, default: bool = False) -> bool:
    if raw is None:
        return default
    if isinstance(raw, (bool, np.bool_)):
        return bool(raw)
    if isinstance(raw, str):
        low = raw.strip().lower()
        if low in ("true", "1", "yes"):
            return True
        if low in ("false", "0", "no"):
            return False
    raise ValueError(f"{field_name!r} must be a boolean, got {raw!r}")


def _parse_wire_float(
    raw: Any,
    field_name: str,
    *,
    allow_nonfinite: bool = False,
) -> float:
    if isinstance(raw, (bool, np.bool_)):
        raise ValueError(f"{field_name!r} must be a number, got bool {raw!r}")
    try:
        val = float(raw)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field_name!r} must be a valid number, got {raw!r}") from exc
    if not allow_nonfinite and not math.isfinite(val):
        raise ValueError(f"{field_name!r} must be finite, got {raw!r}")
    return val


def _parse_wire_int(raw: Any, field_name: str) -> int:
    if isinstance(raw, (bool, np.bool_)):
        raise ValueError(f"{field_name!r} must be an integer, got bool {raw!r}")
    if isinstance(raw, (int, np.integer)):
        return int(raw)
    if isinstance(raw, (float, np.floating)):
        fval = float(raw)
        if not math.isfinite(fval) or not fval.is_integer():
            raise ValueError(f"{field_name!r} must be a finite integer, got {raw!r}")
        return int(fval)
    if isinstance(raw, str):
        try:
            return int(raw.strip())
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"{field_name!r} must be an integer, got {raw!r}") from exc
    raise ValueError(f"{field_name!r} must be an integer, got {raw!r}")


def _parse_wire_float_array(
    raw: Any,
    expected_shape: tuple[int, ...],
    field_name: str,
) -> NDArray[np.float64]:
    if isinstance(raw, (str, bytes, Mapping, bool, np.bool_)):
        raise ValueError(f"{field_name!r} must be a numeric array of shape {expected_shape}")
    try:
        arr = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{field_name!r} must contain numeric values") from exc
    if arr.shape != expected_shape:
        raise ValueError(f"{field_name!r} must have shape {expected_shape}, got {arr.shape}")
    return arr


@dataclass(frozen=True)
class _MotionHandSource:
    """Static (frame-independent) hand keypoint lookup metadata for strict-causal replay."""

    side: Side
    explicit_arr: Any | None = None
    wrist_idx: int | None = None
    finger_indices: tuple[tuple[int, int, int], ...] = ()
    tips_arr: Any | None = None


def _hand_frame_span_is_valid(kp_t: NDArray[np.float64]) -> bool:
    """Validate a single ``(21, 3)`` hand frame without inspecting any other frames."""
    if kp_t.shape != (N_HAND_KEYPOINTS, 3) or not bool(np.all(np.isfinite(kp_t))):
        return False
    wrist = kp_t[0:1, :]
    knuckles = kp_t[(5, 9, 13, 17), :]
    tips = kp_t[list(HAND_FINGERTIP_INDICES), :]
    knuckle_span = float(np.median(np.linalg.norm(knuckles - wrist, axis=-1)))
    tip_span = float(np.median(np.linalg.norm(tips - wrist, axis=-1)))
    return knuckle_span >= _MIN_VALID_HAND_SPAN_M and tip_span >= 1.2 * _MIN_VALID_HAND_SPAN_M


def _prepare_motion_hand_source(motion: Motion, side: Side) -> _MotionHandSource | None:
    """Inspect static skeleton/meta shape only (zero frame reads) for causal hand extraction."""
    meta = getattr(motion, "meta", None) or {}
    explicit = meta.get(f"hand_keypoints_{side}")
    explicit_arr = None
    if explicit is not None:
        arr_shape = getattr(explicit, "shape", None)
        if arr_shape is None:
            explicit = np.asarray(explicit, dtype=np.float64)
            arr_shape = explicit.shape
        if len(arr_shape) == 3 and tuple(arr_shape[1:]) == (N_HAND_KEYPOINTS, 3):
            explicit_arr = explicit

    hierarchy = getattr(motion, "hierarchy", None)
    raw_names = (
        getattr(hierarchy, "bone_names", None) or getattr(hierarchy, "joint_names", None) or ()
    )
    name_map = {str(n).lower(): i for i, n in enumerate(raw_names)}

    prefix = "left" if side == "left" else "right"
    short = "l" if side == "left" else "r"
    wrist_idx = None
    for cand in (f"{prefix}_wrist", f"{short}_wrist", f"{prefix}hand", f"{prefix}_hand"):
        if cand in name_map:
            wrist_idx = name_map[cand]
            break

    finger_indices: list[tuple[int, int, int]] = []
    if wrist_idx is not None:
        all_found = True
        for finger in FINGER_NAMES:
            f_alias = ("pinky", "little") if finger == "pinky" else (finger,)
            triple: list[int] = []
            for seg in (1, 2, 3):
                j_idx = None
                for fa in f_alias:
                    for cand in (
                        f"{prefix}_{fa}{seg}",
                        f"{short}_{fa}{seg}",
                        f"{prefix}{fa}{seg}",
                        f"{prefix}_hand_{fa}{seg}",
                    ):
                        if cand in name_map:
                            j_idx = name_map[cand]
                            break
                    if j_idx is not None:
                        break
                if j_idx is None:
                    all_found = False
                    break
                triple.append(j_idx)
            if not all_found:
                break
            finger_indices.append((triple[0], triple[1], triple[2]))
        if not all_found:
            wrist_idx = None
            finger_indices = []

    tips_raw = meta.get(f"hand_tips_{side}")
    tips_arr = None
    if tips_raw is not None:
        t_shape = getattr(tips_raw, "shape", None)
        if t_shape is None:
            tips_raw = np.asarray(tips_raw, dtype=np.float64)
            t_shape = tips_raw.shape
        if len(t_shape) == 3 and tuple(t_shape[1:]) == (5, 3):
            tips_arr = tips_raw

    if explicit_arr is None and wrist_idx is None:
        return None
    return _MotionHandSource(
        side=side,
        explicit_arr=explicit_arr,
        wrist_idx=wrist_idx,
        finger_indices=tuple(finger_indices),
        tips_arr=tips_arr,
    )


def _extract_motion_hand_kp_frame(
    motion: Motion,
    src: _MotionHandSource | None,
    frame_index: int,
) -> NDArray[np.float64] | None:
    """Strictly causal single-frame hand keypoint extractor (reads ONLY ``frame_index``)."""
    if src is None:
        return None

    if src.explicit_arr is not None and frame_index < len(src.explicit_arr):
        kp_t = np.asarray(src.explicit_arr[frame_index], dtype=np.float64)
        if _hand_frame_span_is_valid(kp_t):
            return kp_t

    if src.wrist_idx is None or not src.finger_indices:
        return None

    pos_t = np.asarray(motion.positions[frame_index], dtype=np.float64)
    tips_t: NDArray[np.float64] | None = None
    if src.tips_arr is not None and frame_index < len(src.tips_arr):
        cand_tips = np.asarray(src.tips_arr[frame_index], dtype=np.float64)
        if cand_tips.shape == (5, 3) and bool(np.all(np.isfinite(cand_tips))):
            tips_t = cand_tips

    kp_t = np.empty((N_HAND_KEYPOINTS, 3), dtype=np.float64)
    kp_t[0] = pos_t[src.wrist_idx]
    for fi, (j1, j2, j3) in enumerate(src.finger_indices):
        base = 1 + 4 * fi
        p1 = pos_t[j1]
        p2 = pos_t[j2]
        p3 = pos_t[j3]
        kp_t[base] = p1
        kp_t[base + 1] = p2
        kp_t[base + 2] = p3
        if tips_t is not None:
            kp_t[base + 3] = tips_t[fi]
        else:
            d23 = p3 - p2
            d12 = p2 - p1
            ext = d23 if float(np.linalg.norm(d23)) > 1e-5 else d12
            kp_t[base + 3] = p3 + _DISTAL_TIP_RATIO * ext

    if not _hand_frame_span_is_valid(kp_t):
        return None
    return kp_t


_FOOT_ROT_FILTER_SLOTS: tuple[str, ...] = (
    "left_ankle",
    "right_ankle",
    "left_foot",
    "right_foot",
)


def _resolve_foot_rot_cutoff(
    configured: float | None,
) -> dict[str, float] | None:
    if configured is None:
        return None
    val = float(configured)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(
            f"foot_rot_min_cutoff_hz must be None or a positive float, got {configured!r}"
        )
    return {slot: val for slot in _FOOT_ROT_FILTER_SLOTS}


@dataclass(frozen=True)
class TeleopConfig:
    """Unified configuration for :class:`TeleopEngine`."""

    mode: TrackingMode = "four_point"
    nominal_fps: float = 60.0
    hands_mode: HandTeleopMode = "auto"
    locomotion: TeleopLocomotionConfig | None = None
    hands: HandTeleopConfig | None = None
    filter: SE3FilterConfig = field(default_factory=SE3FilterConfig)
    gate: JumpGateConfig = field(default_factory=JumpGateConfig)
    #: Opt-in independent causal One-Euro SO(3) min_cutoff (Hz) for foot/ankle trackers
    #: (``None`` preserves the global ``filter.rot_min_cutoff`` on all trackers).
    foot_rot_min_cutoff_hz: float | None = None
    freeze_gc: bool = False
    #: Record per-step latencies up to this rolling window for p50/p95/p99 summaries.
    latency_history_limit: int = 2000

    def resolved_locomotion(self) -> TeleopLocomotionConfig:
        if self.locomotion is not None:
            return self.locomotion
        return TeleopLocomotionConfig(mode=self.mode, nominal_fps=self.nominal_fps)

    def resolved_hands(self) -> HandTeleopConfig:
        if self.hands is not None:
            return self.hands
        return HandTeleopConfig(mode=self.hands_mode, nominal_fps=self.nominal_fps)

    @classmethod
    def from_wire_dict(cls, raw: Mapping[str, Any]) -> TeleopConfig:
        """Strictly parse a wire/CLI config dictionary.

        Quaternion convention: by default ``align_rotations_to_rest=True`` aligns incoming
        world-space ``xyzw`` tracker/bone orientations to the target robot's rest link frames
        on first observation (or explicit ``calibrate``). Set ``align_rotations_to_rest=False``
        only when tracker quaternions are already expressed in URDF link frames.

        ``freeze_gc`` is ignored in wire payloads so remote/browser clients cannot mutate
        process-global GC state on a shared web server.
        """
        mode_raw = str(raw.get("mode", "four_point")).strip().lower()
        if mode_raw not in VALID_TRACKING_MODES:
            raise ValueError(
                f"invalid teleop mode {mode_raw!r}; expected one of {VALID_TRACKING_MODES}"
            )
        hands_raw = str(raw.get("hands", raw.get("hands_mode", "auto"))).strip().lower()
        if hands_raw not in ("auto", "on", "off"):
            raise ValueError(f"invalid hands mode {hands_raw!r}; expected 'auto', 'on', or 'off'")

        fps = _parse_wire_float(raw.get("nominal_fps", 60.0), "nominal_fps")
        if fps < 10.0 or fps > 240.0:
            raise ValueError(f"nominal_fps must be in [10, 240], got {fps!r}")

        human_h_raw = raw.get("human_height_m")
        human_h: float | None = None
        if human_h_raw is not None:
            human_h = _parse_wire_float(human_h_raw, "human_height_m")
            if not (0.5 <= human_h <= 2.5):
                raise ValueError(f"human_height_m must be in [0.5, 2.5], got {human_h_raw!r}")

        steps_pf = _parse_wire_int(raw.get("steps_per_frame", 1), "steps_per_frame")
        loco = TeleopLocomotionConfig(
            mode=mode_raw,  # type: ignore[arg-type]
            nominal_fps=fps,
            steps_per_frame=max(1, min(steps_pf, 4)),
            enable_floor=_parse_wire_bool(raw.get("enable_floor"), "enable_floor", default=True),
            enable_self_collision=_parse_wire_bool(
                raw.get("enable_self_collision"), "enable_self_collision", default=True
            ),
            enable_spine_arc=_parse_wire_bool(
                raw.get("enable_spine_arc"), "enable_spine_arc", default=True
            ),
            enable_reach_sphere=_parse_wire_bool(
                raw.get("enable_reach_sphere"), "enable_reach_sphere", default=True
            ),
            scale_to_robot=_parse_wire_bool(
                raw.get("scale_to_robot"), "scale_to_robot", default=True
            ),
            align_rotations_to_rest=_parse_wire_bool(
                raw.get("align_rotations_to_rest"),
                "align_rotations_to_rest",
                default=True,
            ),
            human_height_m=human_h,
        )
        hands_cfg = HandTeleopConfig(
            mode=hands_raw,  # type: ignore[arg-type]
            nominal_fps=fps,
        )
        min_cut = _parse_wire_float(raw.get("filter_min_cutoff", 2.5), "filter_min_cutoff")
        beta = _parse_wire_float(raw.get("filter_beta", 0.08), "filter_beta")
        filt_cfg = SE3FilterConfig(
            pos=OneEuroConfig(min_cutoff=min_cut, beta=beta),
            rot_min_cutoff=min_cut,
            rot_beta=beta,
        )
        gate_cfg = JumpGateConfig(
            enabled=_parse_wire_bool(
                raw.get("jump_gate_enabled"), "jump_gate_enabled", default=True
            ),
            max_pos_jump_m=_parse_wire_float(raw.get("max_pos_jump_m", 0.25), "max_pos_jump_m"),
            max_rot_jump_rad=_parse_wire_float(
                raw.get("max_rot_jump_rad", 0.85), "max_rot_jump_rad"
            ),
        )
        foot_rot_raw = raw.get("foot_rot_min_cutoff_hz")
        foot_rot_val: float | None = None
        if foot_rot_raw is not None:
            foot_rot_val = _parse_wire_float(foot_rot_raw, "foot_rot_min_cutoff_hz")
            if foot_rot_val <= 0.0:
                raise ValueError(f"foot_rot_min_cutoff_hz must be positive, got {foot_rot_val!r}")
        return cls(
            mode=mode_raw,  # type: ignore[arg-type]
            nominal_fps=fps,
            hands_mode=hands_raw,  # type: ignore[arg-type]
            locomotion=loco,
            hands=hands_cfg,
            filter=filt_cfg,
            gate=gate_cfg,
            foot_rot_min_cutoff_hz=foot_rot_val,
            freeze_gc=False,
        )


@dataclass(frozen=True)
class TeleopFrame:
    """Single causal input frame for :meth:`TeleopEngine.step`.

    Poses use right-handed Z-up world coordinates (meters) and ``xyzw`` quaternions.
    When ``align_rotations_to_rest=True`` (default), world-space bone/tracker orientations
    are automatically aligned to the robot's rest link frames on frame 0 or via
    :meth:`TeleopEngine.calibrate`.
    """

    poses: Mapping[str, tuple[ArrayLike, ArrayLike] | None] = field(default_factory=dict)
    dt: float | None = None
    timestamp: float | None = None
    left_hand_kp: ArrayLike | None = None
    right_hand_kp: ArrayLike | None = None
    hands_in_palm_frame: bool = False
    human_height_m: float | None = None
    mode: TrackingMode | None = None
    seq: int | None = None

    @classmethod
    def from_wire_dict(cls, msg: Mapping[str, Any]) -> TeleopFrame:
        """Parse and validate a JSON WebSocket ``frame`` or ``calibrate`` message."""
        raw_poses = msg.get("poses")
        if raw_poses is None:
            raw_poses = {}
        if not isinstance(raw_poses, Mapping):
            raise ValueError("'poses' must be an object mapping tracker names to poses")
        if len(raw_poses) > _MAX_WIRE_TRACKERS:
            raise ValueError(
                f"too many trackers in frame ({len(raw_poses)} > {_MAX_WIRE_TRACKERS})"
            )

        poses: dict[str, tuple[NDArray[np.float64], NDArray[np.float64]] | None] = {}
        for raw_name, val in raw_poses.items():
            cname = canonicalize_tracker_name(str(raw_name))
            if cname in poses:
                raise ValueError(
                    f"duplicate canonical tracker slot {cname!r} from key {raw_name!r}"
                )
            if val is None:
                poses[cname] = None
                continue
            if isinstance(val, Mapping):
                p_raw = val.get("pos", val.get("position"))
                q_raw = val.get("quat", val.get("quat_xyzw", val.get("orientation")))
                if p_raw is None:
                    raise ValueError(f"tracker {raw_name!r} missing 'pos'")
                p_arr = _parse_wire_float_array(p_raw, (3,), f"poses.{raw_name}.pos")
                if q_raw is None:
                    q_arr = _DEFAULT_QUAT_XYZW.copy()
                else:
                    q_arr = _parse_wire_float_array(q_raw, (4,), f"poses.{raw_name}.quat")
                poses[cname] = (p_arr, q_arr)
            elif isinstance(val, Sequence) and not isinstance(val, (str, bytes)) and len(val) == 2:
                p_arr = _parse_wire_float_array(val[0], (3,), f"poses.{raw_name}[0]")
                q_arr = _parse_wire_float_array(val[1], (4,), f"poses.{raw_name}[1]")
                poses[cname] = (p_arr, q_arr)
            else:
                raise ValueError(f"invalid pose payload for tracker {raw_name!r}")

        dt_val = None
        if msg.get("dt") is not None:
            dt_val = _parse_wire_float(msg["dt"], "dt")
            if dt_val <= 0.0:
                raise ValueError(f"'dt' must be positive, got {dt_val!r}")
        ts_val = None
        if msg.get("timestamp") is not None:
            ts_val = _parse_wire_float(msg["timestamp"], "timestamp")
        seq_val = _parse_wire_int(msg["seq"], "seq") if msg.get("seq") is not None else None
        hh_val = None
        if msg.get("human_height_m") is not None:
            hh_val = _parse_wire_float(msg["human_height_m"], "human_height_m")
            if not (0.5 <= hh_val <= 2.5):
                raise ValueError(f"human_height_m must be in [0.5, 2.5], got {hh_val!r}")

        mode_val: TrackingMode | None = None
        if msg.get("mode") is not None:
            if not isinstance(msg["mode"], str):
                raise ValueError(f"invalid frame mode {msg['mode']!r}")
            m_str = msg["mode"].strip().lower()
            if m_str not in VALID_TRACKING_MODES:
                raise ValueError(f"invalid frame mode {m_str!r}")
            mode_val = m_str  # type: ignore[assignment]

        left_kp = None
        right_kp = None
        raw_hands = msg.get("hands")
        if raw_hands is not None:
            if not isinstance(raw_hands, Mapping):
                raise ValueError("'hands' must be an object with optional 'left' / 'right' keys")
            for side_k in ("left", "right"):
                hk = raw_hands.get(side_k)
                if hk is None:
                    continue
                h_arr = _parse_wire_float_array(hk, (N_HAND_KEYPOINTS, 3), f"hands.{side_k}")
                if side_k == "left":
                    left_kp = h_arr
                else:
                    right_kp = h_arr

        return cls(
            poses=poses,
            dt=dt_val,
            timestamp=ts_val,
            left_hand_kp=left_kp,
            right_hand_kp=right_kp,
            hands_in_palm_frame=_parse_wire_bool(
                msg.get("hands_in_palm_frame"),
                "hands_in_palm_frame",
                default=False,
            ),
            human_height_m=hh_val,
            mode=mode_val,
            seq=seq_val,
        )


@dataclass(frozen=True)
class TeleopStepResult:
    """Single-step output returned by :meth:`TeleopEngine.step`."""

    joint_q: NDArray[np.float32]
    dof_names: tuple[str, ...]
    step_index: int
    seq: int | None
    mode: TrackingMode
    dt: float
    latency_ms: float
    body_ms: float
    hand_ms: float
    qp_converged: bool
    qp_iters: int
    max_slack: float
    nonfinite_fallback: bool
    qp_slack_rejected: bool = False
    qp_ruiz_fallback: bool = False
    gated_trackers: tuple[str, ...] = ()
    dropped_trackers: tuple[str, ...] = ()
    reach_clamped_sides: tuple[str, ...] = ()
    hand_sides_active: tuple[Side, ...] = ()
    compile_count: int = 0

    def to_wire_dict(self) -> dict[str, Any]:
        return {
            "type": "pose",
            "seq": self.seq,
            "step": self.step_index,
            "mode": self.mode,
            "dt": round(self.dt, 6),
            "joint_q": [round(float(x), 6) for x in self.joint_q.tolist()],
            "latency_ms": round(self.latency_ms, 3),
            "body_ms": round(self.body_ms, 3),
            "hand_ms": round(self.hand_ms, 3),
            "diagnostics": {
                "qp_converged": self.qp_converged,
                "qp_iters": self.qp_iters,
                "max_slack": round(self.max_slack, 6),
                "nonfinite_fallback": self.nonfinite_fallback,
                "qp_slack_rejected": self.qp_slack_rejected,
                "qp_ruiz_fallback": self.qp_ruiz_fallback,
                "gated_trackers": list(self.gated_trackers),
                "dropped_trackers": list(self.dropped_trackers),
                "reach_clamped_sides": list(self.reach_clamped_sides),
                "hand_sides_active": list(self.hand_sides_active),
                "compile_count": self.compile_count,
            },
        }


@dataclass(frozen=True)
class LatencySummary:
    """Steady-state single-frame latency and health summary."""

    count: int
    mean_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    max_ms: float
    effective_p99_hz: float
    compile_count: int
    recompiles_after_warmup: int
    nonfinite_fallbacks: int
    gated_frames: int
    qp_ruiz_fallbacks: int = 0
    qp_ruiz_fallback_rate: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "mean_ms": round(self.mean_ms, 3),
            "p50_ms": round(self.p50_ms, 3),
            "p95_ms": round(self.p95_ms, 3),
            "p99_ms": round(self.p99_ms, 3),
            "max_ms": round(self.max_ms, 3),
            "effective_p99_hz": round(self.effective_p99_hz, 1),
            "compile_count": self.compile_count,
            "recompiles_after_warmup": self.recompiles_after_warmup,
            "nonfinite_fallbacks": self.nonfinite_fallbacks,
            "gated_frames": self.gated_frames,
        }


def build_motion_slot_map(motion: Motion) -> dict[str, int]:
    """Map canonical teleop tracker slots to bone indices in ``motion.hierarchy``."""
    names = list(motion.hierarchy.bone_names)
    slot_to_idx: dict[str, int] = {}
    # Pass 1: exact canonical matches first (so e.g. 'Head' beats 'Neck', 'LeftArm' beats 'LeftShoulder').
    preferred_raw: dict[str, tuple[str, ...]] = {
        "pelvis": ("pelvis", "hips", "root"),
        "spine": ("spine", "spine1"),
        "chest": ("chest", "spine3", "spine2", "torso"),
        "head": ("head",),
        "left_shoulder": ("left_arm", "leftarm", "left_upper_arm", "left_shoulder", "l_shoulder"),
        "right_shoulder": (
            "right_arm",
            "rightarm",
            "right_upper_arm",
            "right_shoulder",
            "r_shoulder",
        ),
        "left_elbow": ("left_fore_arm", "left_forearm", "leftforearm", "left_elbow", "l_elbow"),
        "right_elbow": (
            "right_fore_arm",
            "right_forearm",
            "rightforearm",
            "right_elbow",
            "r_elbow",
        ),
        "left_wrist": ("left_wrist", "l_wrist", "left_hand", "l_hand", "lefthand"),
        "right_wrist": ("right_wrist", "r_wrist", "right_hand", "r_hand", "righthand"),
        "left_hip": ("left_up_leg", "leftupleg", "left_hip", "l_hip", "left_thigh"),
        "right_hip": ("right_up_leg", "rightupleg", "right_hip", "r_hip", "right_thigh"),
        "left_knee": ("left_leg", "leftleg", "left_knee", "l_knee", "left_shin"),
        "right_knee": ("right_leg", "rightleg", "right_knee", "r_knee", "right_shin"),
        "left_ankle": ("left_ankle", "l_ankle", "left_foot", "l_foot", "leftfoot"),
        "right_ankle": ("right_ankle", "r_ankle", "right_foot", "r_foot", "rightfoot"),
        "left_foot": ("left_toe", "left_toe_base"),
        "right_foot": ("right_toe", "right_toe_base"),
    }
    lower_snake_to_idx: dict[str, int] = {}
    for idx, bname in enumerate(names):
        import re

        sk = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", str(bname).strip()).lower().replace("-", "_")
        lower_snake_to_idx.setdefault(sk, idx)
        lower_snake_to_idx.setdefault(str(bname).strip().lower(), idx)

    for slot, prefs in preferred_raw.items():
        for p in prefs:
            if p in lower_snake_to_idx:
                slot_to_idx[slot] = lower_snake_to_idx[p]
                break

    # Pass 2: generic alias fallback for anything not already matched.
    for idx, bname in enumerate(names):
        c = canonicalize_tracker_name(bname)
        if c not in slot_to_idx:
            slot_to_idx[c] = idx
    return slot_to_idx


def extract_motion_teleop_frame(
    motion: Motion,
    frame_index: int,
    slot_map: Mapping[str, int],
    *,
    mode: TrackingMode = "full",
    dt: float | None = None,
    left_hand_kp: NDArray[np.float64] | None = None,
    right_hand_kp: NDArray[np.float64] | None = None,
    seq: int | None = None,
) -> TeleopFrame:
    """Extract a single causal :class:`TeleopFrame` from frame ``frame_index`` of ``motion``."""
    pos_t = np.asarray(motion.positions[frame_index], dtype=np.float64)
    quat_t = np.asarray(motion.quaternions[frame_index], dtype=np.float64)

    if mode == "four_point":
        allowed = {"head", "pelvis", "left_wrist", "right_wrist"}
    elif mode == "five_point":
        allowed = {"head", "left_wrist", "right_wrist"}
        allowed.add("left_ankle" if "left_ankle" in slot_map else "left_foot")
        allowed.add("right_ankle" if "right_ankle" in slot_map else "right_foot")
    else:
        allowed = set(slot_map.keys())

    poses: dict[str, tuple[NDArray[np.float64], NDArray[np.float64]]] = {}
    for slot, bidx in slot_map.items():
        if slot not in allowed:
            continue
        poses[slot] = (pos_t[bidx].copy(), quat_t[bidx].copy())

    eff_dt = float(dt) if dt is not None else 1.0 / max(float(motion.framerate or 30.0), 1.0)
    return TeleopFrame(
        poses=poses,
        dt=eff_dt,
        left_hand_kp=left_hand_kp,
        right_hand_kp=right_hand_kp,
        hands_in_palm_frame=False,
        mode=mode,
        seq=frame_index if seq is None else seq,
    )


class TeleopEngine:
    """Unified strict-causal streaming teleoperation engine (Body + Bilateral Dexterous Hands).

    Lifecycle::

        engine = TeleopEngine(robot_model, TeleopConfig(mode="four_point"))
        engine.warmup("all", freeze_gc=True)
        for frame in stream:
            result = engine.step(frame)
    """

    def __init__(
        self,
        robot_model: URDFRobotModel,
        config: TeleopConfig | None = None,
        *,
        hands_config: Mapping[str, Any] | None = None,
    ) -> None:
        self.robot_model = robot_model
        self.config = config or TeleopConfig()
        foot_rot_overrides = _resolve_foot_rot_cutoff(self.config.foot_rot_min_cutoff_hz)
        self.conditioner = PoseStreamConditioner(
            filter_config=self.config.filter,
            gate_config=self.config.gate,
            per_tracker_rot_min_cutoff=foot_rot_overrides,
        )
        self.hands = StreamingHandRetargeter(
            robot_model,
            self.config.resolved_hands(),
            hands_config=hands_config,
        )
        self.locomotion = TeleopLocomotionSolver(
            robot_model,
            self.config.resolved_locomotion(),
            locked_hand_joints=self.hands.locked_joint_names,
        )
        self._step_index: int = 0
        self._last_timestamp: float | None = None
        self._compile_baseline: int | None = None
        self._latencies_ms: list[float] = []
        self._nonfinite_fallbacks: int = 0
        self._gated_frames: int = 0
        self._qp_ruiz_fallbacks: int = 0

    @property
    def dof_names(self) -> tuple[str, ...]:
        return self.locomotion.dof_names

    @property
    def available_hand_sides(self) -> tuple[Side, ...]:
        return self.hands.available_sides

    @property
    def total_compile_count(self) -> int:
        return int(self.locomotion.compile_count + self.hands.compile_count)

    @property
    def recompiles_after_warmup(self) -> int:
        if self._compile_baseline is None:
            return 0
        return max(0, self.total_compile_count - self._compile_baseline)

    def warmup(
        self,
        modes: TrackingMode | Sequence[TrackingMode] | Literal["all"] | None = None,
        *,
        freeze_gc: bool | None = None,
        warmup_steps: int = 3,
    ) -> dict[str, Any]:
        """AOT-compile locomotion + hands and baseline compile count for 0-recompile checks."""
        do_gc = self.config.freeze_gc if freeze_gc is None else bool(freeze_gc)
        hand_info = self.hands.warmup(warmup_steps=warmup_steps)
        loco_info = self.locomotion.warmup(
            modes=modes,
            freeze_gc=do_gc,
            warmup_steps=warmup_steps,
        )
        self.reset()
        self._compile_baseline = self.total_compile_count
        return {
            "robot": str(self.robot_model.preset.name),
            "locomotion": loco_info,
            "hands": hand_info,
            "warmed_modes": list(self.locomotion.warmed_modes),
            "total_compile_count": self.total_compile_count,
            "floor_active": self.locomotion.floor_active,
            "self_collision_active": self.locomotion.self_collision_active,
            "degraded_reasons": list(self.locomotion.degraded_reasons),
        }

    def calibrate(self, frame: TeleopFrame) -> dict[str, Any]:
        """Explicitly calibrate rest-pose rotation offsets, heading, and stature from ``frame``."""
        obs: dict[str, ConditionedTrackerState] = {}
        for k, v in frame.poses.items():
            if v is None:
                continue
            cname = canonicalize_tracker_name(k)
            p_arr = np.asarray(v[0], dtype=np.float64).reshape(3)
            q_arr, ok_q = normalize_quat_xyzw(v[1])
            if not (bool(np.all(np.isfinite(p_arr))) and ok_q):
                continue
            obs[cname] = ConditionedTrackerState(
                name=cname,
                pos=p_arr,
                quat_xyzw=q_arr,
                weight_scale=1.0,
                observed=True,
            )
        return self.locomotion.calibrate(obs, human_height_m=frame.human_height_m)

    def reset(self) -> None:
        """Reset all streaming filter, solver, hand, and telemetry states (keeps XLA warm)."""
        self.conditioner.reset()
        self.locomotion.reset()
        self.hands.reset()
        self._step_index = 0
        self._last_timestamp = None
        self._latencies_ms.clear()
        self._nonfinite_fallbacks = 0
        self._gated_frames = 0
        self._qp_ruiz_fallbacks = 0

    def _resolve_dt(self, frame: TeleopFrame, dt_override: float | None) -> float:
        nom_dt = 1.0 / max(float(self.config.nominal_fps), 30.0)
        if dt_override is not None and math.isfinite(float(dt_override)) and float(dt_override) > 0:
            return float(dt_override)
        if frame.dt is not None and math.isfinite(float(frame.dt)) and float(frame.dt) > 0:
            return float(frame.dt)
        if frame.timestamp is not None and math.isfinite(float(frame.timestamp)):
            ts = float(frame.timestamp)
            if self._last_timestamp is not None and ts > self._last_timestamp:
                delta = ts - self._last_timestamp
                self._last_timestamp = ts
                return delta
            self._last_timestamp = ts
        return nom_dt

    def step(
        self,
        frame: TeleopFrame,
        dt: float | None = None,
        *,
        allow_lazy_compile: bool = True,
    ) -> TeleopStepResult:
        """Process one causal streaming frame and return robot ``joint_q`` + diagnostics."""
        t0 = time.perf_counter()
        dt_raw = self._resolve_dt(frame, dt)
        use_mode = frame.mode or self.locomotion.mode

        # Canonicalize incoming tracker keys cleanly.
        norm_poses: dict[str, tuple[ArrayLike, ArrayLike] | None] = {}
        for k, v in frame.poses.items():
            norm_poses[canonicalize_tracker_name(k)] = v

        conditioned = self.conditioner.update(norm_poses, dt_raw)
        gated = tuple(sorted(k for k, st in conditioned.items() if st.gated))
        dropped = tuple(sorted(k for k, st in conditioned.items() if st.dropped))

        body_out = self.locomotion.step(
            conditioned,
            dt_raw,
            mode=use_mode,
            human_height_m=frame.human_height_m,
            allow_lazy_compile=allow_lazy_compile,
        )

        # Optional bilateral dexterous hand solve + splice into full joint_q.
        hand_inputs: dict[Side, ArrayLike | None] = {}
        if frame.left_hand_kp is not None:
            hand_inputs["left"] = frame.left_hand_kp
        if frame.right_hand_kp is not None:
            hand_inputs["right"] = frame.right_hand_kp

        t_h0 = time.perf_counter()
        hand_outputs = self.hands.step(
            hand_inputs,
            body_out.dt,
            in_palm_frame=frame.hands_in_palm_frame,
            hold_missing=True,
        )
        hand_ms = (time.perf_counter() - t_h0) * 1000.0 if hand_inputs and hand_outputs else 0.0

        joint_q = self.hands.splice_into_joint_q(
            body_out.joint_q,
            self.dof_names,
            hand_outputs,
        )
        total_ms = (time.perf_counter() - t0) * 1000.0

        any_fb = body_out.nonfinite_fallback or any(
            ho.nonfinite_fallback for ho in hand_outputs.values()
        )
        step_idx = self._step_index
        self._step_index += 1
        if any_fb:
            self._nonfinite_fallbacks += 1
        if gated:
            self._gated_frames += 1
        if body_out.qp_ruiz_fallback:
            self._qp_ruiz_fallbacks += 1

        # Record steady-state latency (skip frame 0 init convergence for p99 telemetry).
        if step_idx >= 1:
            self._latencies_ms.append(total_ms)
            lim = max(1, int(self.config.latency_history_limit))
            if len(self._latencies_ms) > lim:
                del self._latencies_ms[: len(self._latencies_ms) - lim]

        return TeleopStepResult(
            joint_q=joint_q,
            dof_names=self.dof_names,
            step_index=step_idx,
            seq=frame.seq,
            mode=body_out.mode,
            dt=body_out.dt,
            latency_ms=total_ms,
            body_ms=body_out.solve_ms,
            hand_ms=hand_ms,
            qp_converged=body_out.qp_converged,
            qp_iters=body_out.qp_iters,
            max_slack=body_out.max_slack,
            nonfinite_fallback=any_fb,
            qp_slack_rejected=body_out.qp_slack_rejected,
            qp_ruiz_fallback=body_out.qp_ruiz_fallback,
            gated_trackers=gated,
            dropped_trackers=dropped,
            reach_clamped_sides=body_out.reach_clamped_sides,
            hand_sides_active=tuple(sorted(hand_outputs.keys())),  # type: ignore[arg-type]
            compile_count=self.total_compile_count,
        )

    def latency_summary(self) -> LatencySummary:
        """Compute steady-state p50 / p95 / p99 / max latency stats over recent steps."""
        ruiz_rate = (
            float(self._qp_ruiz_fallbacks) / float(self._step_index)
            if self._step_index > 0
            else 0.0
        )
        if not self._latencies_ms:
            return LatencySummary(
                count=0,
                mean_ms=0.0,
                p50_ms=0.0,
                p95_ms=0.0,
                p99_ms=0.0,
                max_ms=0.0,
                effective_p99_hz=0.0,
                compile_count=self.total_compile_count,
                recompiles_after_warmup=self.recompiles_after_warmup,
                nonfinite_fallbacks=self._nonfinite_fallbacks,
                gated_frames=self._gated_frames,
                qp_ruiz_fallbacks=self._qp_ruiz_fallbacks,
                qp_ruiz_fallback_rate=ruiz_rate,
            )
        arr = np.asarray(self._latencies_ms, dtype=np.float64)
        p99 = float(np.percentile(arr, 99))
        return LatencySummary(
            count=int(arr.size),
            mean_ms=float(np.mean(arr)),
            p50_ms=float(np.percentile(arr, 50)),
            p95_ms=float(np.percentile(arr, 95)),
            p99_ms=p99,
            max_ms=float(np.max(arr)),
            effective_p99_hz=1000.0 / max(p99, 1e-6),
            compile_count=self.total_compile_count,
            recompiles_after_warmup=self.recompiles_after_warmup,
            nonfinite_fallbacks=self._nonfinite_fallbacks,
            gated_frames=self._gated_frames,
            qp_ruiz_fallbacks=self._qp_ruiz_fallbacks,
            qp_ruiz_fallback_rate=ruiz_rate,
        )

    def replay_motion(
        self,
        motion: Motion,
        *,
        mode: TrackingMode | None = None,
        fps: float | None = None,
        max_frames: int | None = None,
        vary_dts: Sequence[float] | None = None,
    ) -> tuple[RetargetedMotion, LatencySummary]:
        """Causally stream an offline :class:`Motion` frame-by-frame into a robot trajectory."""
        use_mode = mode or self.locomotion.mode
        self.warmup(modes=use_mode, warmup_steps=3)
        self.reset()

        src_fps = float(motion.framerate or 30.0)
        eff_fps = float(fps) if fps is not None and fps > 0 else src_fps
        play_motion = motion
        if fps is not None and fps > 0 and abs(eff_fps - src_fps) > 1e-3:
            from hhtools.core.resample import resample_motion

            play_motion = resample_motion(motion, eff_fps)

        slot_map = build_motion_slot_map(play_motion)
        n_total = int(play_motion.num_frames)
        n_frames = (
            min(n_total, int(max_frames)) if max_frames is not None and max_frames > 0 else n_total
        )
        base_dt = 1.0 / max(eff_fps, 1.0)

        # Prepare strictly frame-local hand extractors (zero lookahead past frame i).
        hand_sources: dict[Side, _MotionHandSource | None] = {}
        if self.available_hand_sides:
            for side in self.available_hand_sides:
                hand_sources[side] = _prepare_motion_hand_source(play_motion, side)

        jq_list: list[NDArray[np.float32]] = []
        times_list: list[float] = []
        t_acc = 0.0
        hand_sides_seen: set[Side] = set()
        for i in range(n_frames):
            dt_i = float(vary_dts[i % len(vary_dts)]) if vary_dts else base_dt
            if i > 0:
                t_acc += dt_i
            times_list.append(t_acc)
            l_kp_i = (
                _extract_motion_hand_kp_frame(play_motion, hand_sources.get("left"), i)
                if "left" in hand_sources
                else None
            )
            r_kp_i = (
                _extract_motion_hand_kp_frame(play_motion, hand_sources.get("right"), i)
                if "right" in hand_sources
                else None
            )
            frame = extract_motion_teleop_frame(
                play_motion,
                i,
                slot_map,
                mode=use_mode,
                dt=dt_i,
                left_hand_kp=l_kp_i,
                right_hand_kp=r_kp_i,
                seq=i,
            )
            res = self.step(frame, dt=dt_i, allow_lazy_compile=False)
            hand_sides_seen.update(res.hand_sides_active)
            jq_list.append(res.joint_q)

        summary = self.latency_summary()
        joint_q = (
            np.stack(jq_list, axis=0).astype(np.float32)
            if jq_list
            else np.zeros((0, 7 + len(self.dof_names)), dtype=np.float32)
        )
        ret_meta: dict[str, Any] = {
            "robot": str(self.robot_model.preset.name),
            "retarget_backend": "teleop",
            "teleop_mode": use_mode,
            "teleop_hands_sides": sorted(hand_sides_seen),
            "teleop_latency": summary.to_dict(),
            # Causal floor CBF enforces z >= 0 unilaterally without offline clip-floor snap.
            "sole_grounded": False,
            "teleop_floor_active": bool(self.locomotion.floor_active),
            "teleop_self_collision_active": bool(self.locomotion.self_collision_active),
            "teleop_degraded_reasons": list(self.locomotion.degraded_reasons),
            "teleop_variable_dt": bool(vary_dts),
        }
        if vary_dts:
            ret_meta["teleop_timestamps"] = times_list
        ret = RetargetedMotion(
            name=str(play_motion.name or "teleop_replay"),
            joint_q=joint_q,
            sample_rate=eff_fps,
            dof_names=self.dof_names,
            root_coord_count=7,
            meta=ret_meta,
        )
        return ret, summary
