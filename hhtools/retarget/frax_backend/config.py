"""FRAX backend options and their ``robot.yaml`` source (``retarget.frax``)."""

from __future__ import annotations

import logging
import math
import numbers
from dataclasses import dataclass, field, fields, replace
from typing import TYPE_CHECKING, Any, Literal

from hhtools.retarget.frax_backend.policies import (
    FraxProfileName,
    resolve_profile_settings,
)

if TYPE_CHECKING:
    from hhtools.robot.base import RobotPreset

_log = logging.getLogger(__name__)

__all__ = ["FraxConfig", "HandRetargetMode", "frax_config_for_preset"]

FloorMode = Literal["spheres", "points"]
SelfCollisionMode = Literal["spheres", "links", "capsules"]
HandRetargetMode = Literal["off", "auto", "kp", "hm", "two_stage"]

_VALID_FLOOR_MODES: frozenset[str] = frozenset({"spheres", "points"})
_VALID_SC_MODES: frozenset[str] = frozenset({"spheres", "links", "capsules"})
_VALID_PROFILES: frozenset[str] = frozenset({"legacy", "emr"})
_VALID_HAND_MODES: frozenset[str] = frozenset({"off", "auto", "kp", "hm", "two_stage"})
_VALID_WINDOW_REPAIR_CAUSES: frozenset[str] = frozenset({"constraint", "all"})


@dataclass(frozen=True)
class FraxConfig:
    """Solver options for :class:`~hhtools.retarget.frax_backend.FraxPipeline`.

    Frozen and built from tuples so it can key the compiled-solver cache.

    Attributes:
        regularization: Tikhonov regularization on the joint velocity.  The
            frax default (1e-8) is too weak for hhtools' calibrated targets:
            the first-frame convergence can stall and joints chatter.
        damping: Levenberg-Marquardt damping per unit of task cost.
        joint_regularization: ``(joint, value)`` overrides of
            ``regularization`` for joints near a singular configuration.
        joint_limit_overrides: ``(joint, lower, upper)`` narrower position
            limits, e.g. to keep a shoulder off its second IK solution.
        velocity_limits: Also enforce the URDF joint velocity limits.  Off by
            default: mocap retargeting is not actuator-limited, and Newton
            does not apply them either.  The QP always bounds joint speed by
            ``PipelineConfig.max_joint_velocity`` (the cap the shared
            finalizer clips to); this adds the URDF limits on top.
        midpoint_weight: Weight of Newton's pull-to-mid-range joint filter.
            Off by default: the joint-limit constraints already keep joints
            in range, and on the built-in robots the filter raised the p95
            tracking error and slowed the first-frame convergence.  ``None``
            uses ``PipelineConfig.smooth_joint_filter_weight`` (Newton's
            value).
        floor: Keep the robot's collision spheres above ``z = 0``.
        floor_margin: Extra height kept above the floor (metres).
        self_collision: Avoid self-collision between the sphere pairs.  On the
            built-in robots it removed limb interpenetration for about 0.1 cm
            more tracking error and 10% more solve time.
        self_collision_rows: Closest self-collision pairs kept per step.
        converge_max_iters: Iterations allowed to converge on the first frame.
        solver_tol: ElastiQP tolerance.
        frame_bucket: Clips are padded to a multiple of this many frames so
            compiled solvers are reused across clip lengths.
        global_ik_init: Solve the first frame by sampled global IK before
            converging (slower start, avoids a poor local solution).
        global_ik_samples: Samples for ``global_ik_init``.
        profile: Named preset expansion (``"legacy"`` | ``"emr"``). Defaults to
            ``"legacy"`` for backwards compatibility.
        floor_mode: Floor barrier geometry: ``"spheres"`` (legacy) or
            ``"points"`` (EMR orientation-bounded convex-hull support points).
        floor_body_points: Also enforce per-link lowest-point floor barriers on
            non-foot links when ``floor_mode == "points"``.
        floor_body_rows_per_link: Lowest points retained per non-foot link.
        self_collision_mode: Self-collision geometry: ``"spheres"`` (legacy),
            ``"links"`` (dense link-pair reduction on spheres), or ``"capsules"``
            (EMR 1–2 fitted capsules per link).
        self_collision_margin: Extra clearance kept between self-collision
            pairs (metres).
        self_collision_zero_pose_clearance: Clamp per-pair margin by the pair's
            default-pose clearance ``min(margin, d0)`` so slight rest overlaps
            do not push limbs apart artificially.
        cbf_gain_dt_cap: Upper bound on barrier ``gain * dt`` in ``(0, 1]``
            (``1.0`` preserves legacy uncapped ``1/dt`` gain; ``0.8`` leaves
            margin against rotational linearization curvature).
        steps_per_frame: Re-linearized Semantic B QP substeps per frame
            (``1`` for legacy; ``2`` for EMR).
        arm_frames: Enable Invariant 4 dual rest-frame elbow-plane arm
            rotations in source space before scaling (auto-disabled for R2R).
        stance_contact: Enable foot contact detection, C^2 stance target
            locking with leg-reach attenuation, and QP ``NoSlipTask``.
        contact_speed_fade_mps: Push-off speed fade band (m/s) releasing foot
            stance target lock and ``NoSlipTask`` weights as a grounded foot
            accelerates into swing (``0.0`` disables push-off gating).
        contact_speed_thresh_mps: Upper speed threshold (m/s) at which the
            push-off speed gate reaches ``0.0`` (default ``0.25`` m/s, matching
            hhtools' stance exit hysteresis threshold).
        self_collision_correction_steps: Number of post-IK hold-in-place
            correction steps executed when any capsule self-collision pair
            remains overlapping past ``self_collision_correction_tol``
            (``0`` disables).
        self_collision_correction_tol: Capsule overlap threshold (metres) that
            triggers a post-IK self-collision correction step (default 0.5 mm).
        no_slip_weight: Relative (when ``scale_normalize_weights`` is True) or
            absolute ``NoSlipTask`` contact-centroid XY weight.
        plant_weight: Relative or absolute soft floor-planting weight pulling
            floating stance feet down toward ``floor_margin``.
        root_smooth_weight: Relative or absolute root translation acceleration
            smoothing weight around source root velocity (substep 0) / 0 (substep >= 1).
        sca_smooth_weight: Relative or absolute self-collision-aware local-chain
            damping weight applied only to DOFs driving active self-collision pairs.
        accel_weight: Relative or absolute baseline actuated-joint acceleration
            smoothing weight ``||v - v_prev[k]||^2`` (damps 2-step jerk without
            introducing constant-velocity tracking lag).
        sca_decay: Per-frame SCA activity decay at 30 Hz in ``[0, 1)``
            (fps-normalized via ``sca_decay ** (30 * dt)``).
        scale_normalize_weights: Normalize regularization, penalties, and Phase 2
            weights by active task weight RMS ``s_w / s_ref`` (Invariant 1).
        fast_qp: Use ``elastiqp`` without Ruiz equilibration
            (``ruiz=False, target_kappa=0.0``) and a conditional ``ruiz=True`` cold
            fallback when non-converged (``True`` on ``emr``; requires ``packed_tape=True``
            in offline pipelines to avoid unconditional vmap branch evaluation).
        packed_tape: Execute clips via single-compilation packed tape
            ``lax.scan`` (``TAPE_BLOCK <= 64``) with bounded multi-thread batch
            lanes instead of per-bucket ``device_vmap`` compilation (``True`` on
            ``emr``).
    """

    regularization: float = 0.1
    damping: float = 0.0
    joint_regularization: tuple[tuple[str, float], ...] = ()
    joint_limit_overrides: tuple[tuple[str, float, float], ...] = ()
    velocity_limits: bool = False
    midpoint_weight: float | None = 0.0
    floor: bool = True
    floor_margin: float = 0.0
    self_collision: bool = True
    self_collision_rows: int = 64
    converge_max_iters: int = 300
    solver_tol: float = 1e-5
    frame_bucket: int = 256
    global_ik_init: bool = False
    global_ik_samples: int = 32
    profile: FraxProfileName = "legacy"
    floor_mode: FloorMode = "spheres"
    floor_body_points: bool = False
    floor_body_rows_per_link: int = 4
    self_collision_mode: SelfCollisionMode = "spheres"
    self_collision_margin: float = 0.0
    self_collision_zero_pose_clearance: bool = False
    cbf_gain_dt_cap: float = 1.0
    steps_per_frame: int = 1
    arm_frames: bool = False
    stance_contact: bool = False
    contact_speed_fade_mps: float = 0.0
    contact_speed_thresh_mps: float = 0.25
    self_collision_correction_steps: int = 0
    self_collision_correction_tol: float = 0.0005
    no_slip_weight: float = 0.0
    plant_weight: float = 0.0
    root_smooth_weight: float = 0.0
    sca_smooth_weight: float = 0.0
    accel_weight: float = 0.0
    sca_decay: float = 0.85
    scale_normalize_weights: bool = False
    input_rot_smooth_sigma_s: float = 0.0
    promote_shoulder_r_body: bool = False
    topology_joint_damping: bool = False
    fast_qp: bool = False
    packed_tape: bool = False
    window_repair: bool = False
    window_repair_causes: Literal["constraint", "all"] = "constraint"
    window_repair_detect_mps3: float = 1350.0
    window_repair_detect_deg_per_s3: float = 270_000.0
    hand_retarget_mode: HandRetargetMode = "off"
    _explicit_fields: frozenset[str] = field(default=frozenset(), repr=False, compare=False)

    def __new__(cls, *args: Any, **kwargs: Any) -> FraxConfig:
        obj = super().__new__(cls)
        if (args or kwargs) and "_explicit_fields" not in kwargs:
            fnames = [f.name for f in fields(cls) if f.init]
            explicit: set[str] = set()
            for i in range(min(len(args), len(fnames))):
                name = fnames[i]
                if not name.startswith("_") and name != "profile":
                    explicit.add(name)
            for name in kwargs:
                if not name.startswith("_") and name != "profile":
                    explicit.add(name)
            object.__setattr__(obj, "_pending_explicit", frozenset(explicit))
        return obj

    def __post_init__(self) -> None:
        pending = getattr(self, "_pending_explicit", None)
        if pending is not None:
            object.__delattr__(self, "_pending_explicit")
            object.__setattr__(self, "_explicit_fields", pending)
        if not isinstance(self.profile, str) or self.profile not in _VALID_PROFILES:
            raise ValueError(f"retarget.frax.profile must be one of {sorted(_VALID_PROFILES)}")
        if not isinstance(self.floor_mode, str) or self.floor_mode not in _VALID_FLOOR_MODES:
            raise ValueError(
                f"retarget.frax.floor_mode must be one of {sorted(_VALID_FLOOR_MODES)}"
            )
        if (
            not isinstance(self.self_collision_mode, str)
            or self.self_collision_mode not in _VALID_SC_MODES
        ):
            raise ValueError(
                f"retarget.frax.self_collision_mode must be one of {sorted(_VALID_SC_MODES)}"
            )
        if (
            not isinstance(self.hand_retarget_mode, str)
            or self.hand_retarget_mode not in _VALID_HAND_MODES
        ):
            raise ValueError(
                f"retarget.frax.hand_retarget_mode must be one of {sorted(_VALID_HAND_MODES)}"
            )
        if not isinstance(self.window_repair_causes, str) or self.window_repair_causes not in (
            "constraint",
            "all",
        ):
            raise ValueError("retarget.frax.window_repair_causes must be 'constraint' or 'all'")
        for bname in (
            "velocity_limits",
            "floor",
            "floor_body_points",
            "self_collision",
            "self_collision_zero_pose_clearance",
            "global_ik_init",
            "arm_frames",
            "stance_contact",
            "scale_normalize_weights",
            "promote_shoulder_r_body",
            "topology_joint_damping",
            "fast_qp",
            "packed_tape",
            "window_repair",
        ):
            if not isinstance(getattr(self, bname), bool):
                raise ValueError(f"retarget.frax.{bname} must be a boolean")
        for iname in (
            "self_collision_rows",
            "floor_body_rows_per_link",
            "converge_max_iters",
            "frame_bucket",
            "global_ik_samples",
            "steps_per_frame",
        ):
            val = getattr(self, iname)
            if isinstance(val, bool) or not isinstance(val, numbers.Integral) or int(val) <= 0:
                raise ValueError(f"retarget.frax.{iname} must be a positive integer")
            object.__setattr__(self, iname, int(val))
        for fname, allow_zero in (
            ("regularization", False),
            ("damping", True),
            ("floor_margin", True),
            ("self_collision_margin", True),
            ("solver_tol", False),
            ("contact_speed_fade_mps", True),
            ("contact_speed_thresh_mps", False),
            ("self_collision_correction_tol", True),
            ("no_slip_weight", True),
            ("plant_weight", True),
            ("root_smooth_weight", True),
            ("sca_smooth_weight", True),
            ("accel_weight", True),
            ("input_rot_smooth_sigma_s", True),
            ("window_repair_detect_mps3", False),
            ("window_repair_detect_deg_per_s3", False),
        ):
            raw = getattr(self, fname)
            if isinstance(raw, bool) or not isinstance(raw, numbers.Real):
                raise ValueError(f"retarget.frax.{fname} must be a finite number")
            val = float(raw)
            if not math.isfinite(val) or val < 0.0 or (val == 0.0 and not allow_zero):
                cmp = ">= 0" if allow_zero else "> 0"
                raise ValueError(f"retarget.frax.{fname} must be finite and {cmp}")
            object.__setattr__(self, fname, val)
        if self.midpoint_weight is not None:
            if isinstance(self.midpoint_weight, bool) or not isinstance(
                self.midpoint_weight, numbers.Real
            ):
                raise ValueError("retarget.frax.midpoint_weight must be a finite number or None")
            mw = float(self.midpoint_weight)
            if not math.isfinite(mw) or mw < 0.0:
                raise ValueError("retarget.frax.midpoint_weight must be finite and >= 0")
            object.__setattr__(self, "midpoint_weight", mw)
        if (
            isinstance(self.cbf_gain_dt_cap, bool)
            or not isinstance(self.cbf_gain_dt_cap, numbers.Real)
            or not math.isfinite(float(self.cbf_gain_dt_cap))
            or not (0.0 < float(self.cbf_gain_dt_cap) <= 1.0)
        ):
            raise ValueError("retarget.frax.cbf_gain_dt_cap must lie in (0, 1]")
        object.__setattr__(self, "cbf_gain_dt_cap", float(self.cbf_gain_dt_cap))
        if (
            isinstance(self.sca_decay, bool)
            or not isinstance(self.sca_decay, numbers.Real)
            or not math.isfinite(float(self.sca_decay))
            or not (0.0 <= float(self.sca_decay) < 1.0)
        ):
            raise ValueError("retarget.frax.sca_decay must lie in [0, 1)")
        object.__setattr__(self, "sca_decay", float(self.sca_decay))
        if (
            isinstance(self.self_collision_correction_steps, bool)
            or not isinstance(self.self_collision_correction_steps, numbers.Integral)
            or int(self.self_collision_correction_steps) < 0
        ):
            raise ValueError(
                "retarget.frax.self_collision_correction_steps must be a non-negative integer"
            )
        object.__setattr__(
            self, "self_collision_correction_steps", int(self.self_collision_correction_steps)
        )
        if self.profile != "legacy":
            from hhtools.retarget.frax_backend.policies import PROFILE_EXPANSIONS

            legacy_exp = PROFILE_EXPANSIONS["legacy"]
            target_exp = PROFILE_EXPANSIONS[self.profile]
            diff_keys = [k for k, v in target_exp.items() if legacy_exp.get(k) != v]
            if diff_keys and all(getattr(self, k) == legacy_exp.get(k) for k in diff_keys):
                raise ValueError(
                    f"FraxConfig(profile={self.profile!r}) does not expand profile defaults; "
                    f"use FraxConfig.from_profile({self.profile!r})"
                )

    @classmethod
    def from_profile(cls, profile: FraxProfileName = "legacy", **overrides: Any) -> FraxConfig:
        """Build a :class:`FraxConfig` expanding a named profile with explicit overrides."""
        resolved, merged = resolve_profile_settings(
            yaml_block={}, overrides={"profile": profile, **overrides}
        )
        known = {f.name for f in fields(cls) if not f.name.startswith("_")}
        unknown = sorted(set(merged) - known)
        if unknown:
            raise ValueError(f"unknown FRAX option(s): {', '.join(unknown)}")
        explicit = frozenset(k for k in overrides if k != "profile")
        return cls(profile=resolved, _explicit_fields=explicit, **merged)

    def with_overrides(self, **overrides: Any) -> FraxConfig:
        """Return a copy with ``overrides`` applied (unknown keys rejected).

        When ``profile`` is supplied, expands that profile's preset fields while
        preserving any fields explicitly configured on ``self`` (e.g. from
        ``robot.yaml``) unless overridden here, obeying
        ``CLI/override > robot.yaml/explicit > profile > legacy``.
        """
        known = {f.name for f in fields(self) if not f.name.startswith("_")}
        unknown = sorted(set(overrides) - known)
        if unknown:
            raise ValueError(f"unknown FRAX option(s): {', '.join(unknown)}")
        if "profile" in overrides:
            preserved = {k: getattr(self, k) for k in self._explicit_fields if k in known}
            resolved, expanded = resolve_profile_settings(yaml_block=preserved, overrides=overrides)
            new_explicit = self._explicit_fields | frozenset(k for k in overrides if k != "profile")
            return replace(self, profile=resolved, _explicit_fields=new_explicit, **expanded)
        new_explicit = self._explicit_fields | frozenset(overrides.keys())
        return replace(self, _explicit_fields=new_explicit, **overrides)


def _positive(value: Any, name: str, *, allow_zero: bool = False) -> float:
    if isinstance(value, bool):
        raise ValueError(f"retarget.frax.{name} must be a positive number, got {value!r}")
    number = float(value)
    if not math.isfinite(number) or number < 0.0 or (number == 0.0 and not allow_zero):
        raise ValueError(f"retarget.frax.{name} must be a positive number, got {value!r}")
    return number


def frax_config_for_preset(preset: RobotPreset | None, **overrides: Any) -> FraxConfig:
    """Build a :class:`FraxConfig` from ``robot.yaml``'s ``retarget.frax`` block.

    Malformed entries raise :class:`ValueError` naming the key, so a typo is
    reported instead of silently ignored.  Keyword ``overrides`` (for example
    from a CLI flag) win over the yaml.
    """
    block: dict[str, Any] = {}
    if preset is not None:
        from hhtools.robot.retarget_profile import retarget_backend_block

        block = retarget_backend_block(preset, "frax")

    values: dict[str, Any] = {}
    scalar_floats = {
        "regularization": False,
        "damping": True,
        "floor_margin": True,
        "self_collision_margin": True,
        "solver_tol": False,
        "contact_speed_fade_mps": True,
        "contact_speed_thresh_mps": False,
        "self_collision_correction_tol": True,
        "no_slip_weight": True,
        "plant_weight": True,
        "root_smooth_weight": True,
        "sca_smooth_weight": True,
        "accel_weight": True,
        "input_rot_smooth_sigma_s": True,
        "window_repair_detect_mps3": False,
        "window_repair_detect_deg_per_s3": False,
    }
    for key, allow_zero in scalar_floats.items():
        if key in block:
            values[key] = _positive(block[key], key, allow_zero=allow_zero)
    if "cbf_gain_dt_cap" in block:
        cap = float(block["cbf_gain_dt_cap"])
        if not math.isfinite(cap) or not (0.0 < cap <= 1.0):
            raise ValueError(
                f"retarget.frax.cbf_gain_dt_cap must lie in (0, 1], "
                f"got {block['cbf_gain_dt_cap']!r}"
            )
        values["cbf_gain_dt_cap"] = cap
    if "sca_decay" in block:
        dec = float(block["sca_decay"])
        if not math.isfinite(dec) or not (0.0 <= dec < 1.0):
            raise ValueError(
                f"retarget.frax.sca_decay must lie in [0, 1), got {block['sca_decay']!r}"
            )
        values["sca_decay"] = dec
    if "midpoint_weight" in block:
        raw = block["midpoint_weight"]
        values["midpoint_weight"] = (
            None if raw is None else _positive(raw, "midpoint_weight", allow_zero=True)
        )
    for key in (
        "velocity_limits",
        "floor",
        "floor_body_points",
        "self_collision",
        "self_collision_zero_pose_clearance",
        "global_ik_init",
        "arm_frames",
        "stance_contact",
        "scale_normalize_weights",
        "promote_shoulder_r_body",
        "topology_joint_damping",
        "fast_qp",
        "packed_tape",
        "window_repair",
    ):
        if key in block:
            if not isinstance(block[key], bool):
                raise ValueError(f"retarget.frax.{key} must be true or false")
            values[key] = block[key]
    for key in (
        "self_collision_rows",
        "floor_body_rows_per_link",
        "converge_max_iters",
        "frame_bucket",
        "global_ik_samples",
        "steps_per_frame",
    ):
        if key in block:
            raw = block[key]
            if isinstance(raw, bool) or not isinstance(raw, int) or raw <= 0:
                raise ValueError(f"retarget.frax.{key} must be a positive integer")
            values[key] = raw
    if "self_collision_correction_steps" in block:
        raw = block["self_collision_correction_steps"]
        if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
            raise ValueError(
                "retarget.frax.self_collision_correction_steps must be a non-negative integer"
            )
        values["self_collision_correction_steps"] = raw
    if "profile" in block:
        prof = str(block["profile"]).strip().lower()
        if prof not in _VALID_PROFILES:
            raise ValueError(
                f"retarget.frax.profile must be one of {sorted(_VALID_PROFILES)}, "
                f"got {block['profile']!r}"
            )
        values["profile"] = prof
    if "floor_mode" in block:
        fm = str(block["floor_mode"]).strip().lower()
        if fm not in _VALID_FLOOR_MODES:
            raise ValueError(
                f"retarget.frax.floor_mode must be one of {sorted(_VALID_FLOOR_MODES)}, "
                f"got {block['floor_mode']!r}"
            )
        values["floor_mode"] = fm
    if "self_collision_mode" in block:
        scm = str(block["self_collision_mode"]).strip().lower()
        if scm not in _VALID_SC_MODES:
            raise ValueError(
                f"retarget.frax.self_collision_mode must be one of {sorted(_VALID_SC_MODES)}, "
                f"got {block['self_collision_mode']!r}"
            )
        values["self_collision_mode"] = scm
    if "hand_retarget_mode" in block:
        hm = str(block["hand_retarget_mode"]).strip().lower()
        if hm not in _VALID_HAND_MODES:
            raise ValueError(
                f"retarget.frax.hand_retarget_mode must be one of {sorted(_VALID_HAND_MODES)}, "
                f"got {block['hand_retarget_mode']!r}"
            )
        values["hand_retarget_mode"] = hm
    if "window_repair_causes" in block:
        wrc = str(block["window_repair_causes"]).strip().lower()
        if wrc not in _VALID_WINDOW_REPAIR_CAUSES:
            raise ValueError(
                "retarget.frax.window_repair_causes must be one of "
                f"{sorted(_VALID_WINDOW_REPAIR_CAUSES)}, got {block['window_repair_causes']!r}"
            )
        values["window_repair_causes"] = wrc

    if "joint_regularization" in block or "joint_damping" in block:
        joint_reg = block.get("joint_regularization") or block.get("joint_damping") or {}
        if not isinstance(joint_reg, dict):
            raise ValueError("retarget.frax.joint_regularization must map joint names to numbers")
        values["joint_regularization"] = tuple(
            sorted(
                (str(name), _positive(v, f"joint_regularization.{name}"))
                for name, v in joint_reg.items()
            )
        )

    if "joint_limit_overrides" in block:
        limits = block.get("joint_limit_overrides") or {}
        if not isinstance(limits, dict):
            raise ValueError(
                "retarget.frax.joint_limit_overrides must map joint names to [lower, upper]"
            )
        parsed_limits = []
        for name, pair in limits.items():
            if not isinstance(pair, list | tuple) or len(pair) != 2:
                raise ValueError(
                    f"retarget.frax.joint_limit_overrides.{name} must be [lower, upper]"
                )
            lower, upper = float(pair[0]), float(pair[1])
            if not (math.isfinite(lower) and math.isfinite(upper) and lower < upper):
                raise ValueError(
                    f"retarget.frax.joint_limit_overrides.{name} must satisfy lower < upper"
                )
            parsed_limits.append((str(name), lower, upper))
        values["joint_limit_overrides"] = tuple(sorted(parsed_limits))

    known_yaml_keys = set(scalar_floats) | {
        "cbf_gain_dt_cap",
        "sca_decay",
        "midpoint_weight",
        "velocity_limits",
        "floor",
        "floor_mode",
        "floor_body_points",
        "floor_body_rows_per_link",
        "self_collision",
        "self_collision_mode",
        "self_collision_zero_pose_clearance",
        "global_ik_init",
        "self_collision_rows",
        "self_collision_correction_steps",
        "converge_max_iters",
        "frame_bucket",
        "global_ik_samples",
        "steps_per_frame",
        "arm_frames",
        "stance_contact",
        "scale_normalize_weights",
        "promote_shoulder_r_body",
        "topology_joint_damping",
        "fast_qp",
        "packed_tape",
        "window_repair",
        "window_repair_causes",
        "joint_regularization",
        "joint_damping",
        "joint_limit_overrides",
        "profile",
        "hand_retarget_mode",
    }
    unknown = sorted(set(block) - known_yaml_keys)
    if unknown:
        pname = preset.name if preset is not None else "<none>"
        _log.warning("robot %r: ignoring unknown retarget.frax keys %s", pname, unknown)

    known_fields = {f.name for f in fields(FraxConfig) if not f.name.startswith("_")}
    unknown_overrides = sorted(set(overrides) - known_fields)
    if unknown_overrides:
        raise ValueError(f"unknown FRAX option(s): {', '.join(unknown_overrides)}")

    resolved_profile, merged = resolve_profile_settings(yaml_block=values, overrides=overrides)
    explicit = frozenset(k for k in values if k != "profile") | frozenset(
        k for k in overrides if k != "profile"
    )
    return FraxConfig(profile=resolved_profile, _explicit_fields=explicit, **merged)
