"""Shared retarget execution options and runtime provenance."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import Field, StringConstraints, field_validator, model_validator

from .common import AssetId, ContractModel, Sha256Hex

ExecutionIdentifier = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
FraxProfile = Literal["legacy", "emr"]
FRAX_PROFILES: frozenset[str] = frozenset({"legacy", "emr"})
HandRetargetMode = Literal["off", "auto", "kp", "hm", "two_stage"]
HAND_RETARGET_MODES: frozenset[str] = frozenset({"off", "auto", "kp", "hm", "two_stage"})
PositiveExecutionFloat = Annotated[float, Field(gt=0, allow_inf_nan=False)]
PositiveExecutionInt = Annotated[int, Field(gt=0, strict=True)]


def normalize_frax_profile(
    value: Any,
    *,
    allow_empty_as_none: bool = True,
) -> FraxProfile | None:
    """Validate and canonicalize an optional FRAX profile name without importing JAX."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"frax_profile must be a string, got {type(value).__name__}")
    norm = value.strip().lower()
    if not norm:
        if allow_empty_as_none:
            return None
        raise ValueError(f"frax_profile must be one of {sorted(FRAX_PROFILES)}, got {value!r}")
    if norm not in FRAX_PROFILES:
        raise ValueError(f"frax_profile must be one of {sorted(FRAX_PROFILES)}, got {value!r}")
    return norm  # type: ignore[return-value]


def normalize_hand_retarget_mode(
    value: Any,
    *,
    allow_empty_as_none: bool = True,
) -> HandRetargetMode | None:
    """Validate and canonicalize an optional dexterous hand retarget mode without importing JAX."""
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"hand_retarget_mode must be a string, got {type(value).__name__}")
    norm = value.strip().lower()
    if not norm:
        if allow_empty_as_none:
            return None
        raise ValueError(
            f"hand_retarget_mode must be one of {sorted(HAND_RETARGET_MODES)}, got {value!r}"
        )
    if norm not in HAND_RETARGET_MODES:
        raise ValueError(
            f"hand_retarget_mode must be one of {sorted(HAND_RETARGET_MODES)}, got {value!r}"
        )
    return norm  # type: ignore[return-value]


def parse_strict_bool(value: Any, *, name: str) -> bool:
    """Parse a strict JSON boolean (rejects strings like 'false', ints, and explicit None)."""
    if value is None:
        raise ValueError(f"{name} must be a boolean, got null")
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a boolean, got {type(value).__name__}")
    return value


class SolverExecutionOptions(ContractModel):
    """Parameters shared by browser and Agent solver entry points."""

    backend: Literal["newton", "interaction_mesh", "frax"] = "newton"
    ik_iterations: PositiveExecutionInt = 24
    retarget_fps: PositiveExecutionFloat | None = None
    frax_profile: FraxProfile | None = None
    window_repair: Annotated[bool, Field(strict=True)] = False

    @field_validator("frax_profile", mode="before")
    @classmethod
    def _normalize_profile_input(cls, value: Any) -> Any:
        if isinstance(value, str):
            norm = value.strip().lower()
            return norm or None
        return value


class HumanRetargetExecutionOptions(SolverExecutionOptions):
    """Stable H2R options independent of a browser motion token."""

    reference: ExecutionIdentifier = "smpl"
    human_height: Annotated[float, Field(gt=0.1, allow_inf_nan=False)] | None = None
    limit_frames: PositiveExecutionInt | None = None
    foot_clamp_anti_penetration: Annotated[bool, Field(strict=True)] = False
    use_refined_object_poses: Annotated[bool, Field(strict=True)] = False
    hand_retarget_mode: HandRetargetMode | None = None

    @field_validator("hand_retarget_mode", mode="before")
    @classmethod
    def _normalize_hand_mode_input(cls, value: Any) -> Any:
        if value is None:
            return None
        return normalize_hand_retarget_mode(value, allow_empty_as_none=False)


class AgentH2RExecutionParameters(HumanRetargetExecutionOptions):
    """Fully resolved H2R parameters persisted in an immutable Agent JobSpec."""

    run_mode: Literal["smoke", "full"]
    human_height: Annotated[float, Field(gt=0.1, allow_inf_nan=False)]
    foot_clamp_anti_penetration: Annotated[bool, Field(strict=True)]
    retarget_profile: ExecutionIdentifier
    output_format: Literal["csv", "pkl", "npz"]

    @model_validator(mode="after")
    def validate_run_scope(self) -> AgentH2RExecutionParameters:
        if self.run_mode == "full" and self.limit_frames is not None:
            raise ValueError("full execution cannot declare limit_frames")
        if self.backend != "newton" and "ik_iterations" in self.model_fields_set:
            raise ValueError(f"{self.backend} execution cannot declare ik_iterations")
        if self.backend != "frax" and self.frax_profile is not None:
            raise ValueError(f"{self.backend} execution cannot declare frax_profile")
        if self.backend != "frax" and self.window_repair:
            raise ValueError(f"{self.backend} execution cannot enable window_repair")
        if self.backend != "frax" and self.use_refined_object_poses:
            raise ValueError(f"{self.backend} execution cannot enable use_refined_object_poses")
        if self.backend != "frax" and self.hand_retarget_mode is not None:
            raise ValueError(f"{self.backend} execution cannot declare hand_retarget_mode")
        return self


class AgentR2RExecutionParameters(SolverExecutionOptions):
    """Fully resolved parameters for one plain robot-to-robot trajectory."""

    run_mode: Literal["smoke", "full"]
    limit_frames: PositiveExecutionInt | None = None
    source_fps: PositiveExecutionFloat | None = None
    output_format: Literal["csv", "pkl", "npz"]
    trajectory_profile: Literal["mimic"] = "mimic"

    @model_validator(mode="after")
    def validate_run_scope(self) -> AgentR2RExecutionParameters:
        if self.backend not in ("newton", "frax"):
            raise ValueError("the R2R Agent workflow supports newton and frax")
        if self.backend == "frax" and "ik_iterations" in self.model_fields_set:
            raise ValueError("frax execution cannot declare ik_iterations")
        if self.backend != "frax" and self.frax_profile is not None:
            raise ValueError(f"{self.backend} execution cannot declare frax_profile")
        if self.backend != "frax" and self.window_repair:
            raise ValueError(f"{self.backend} execution cannot enable window_repair")
        if self.run_mode == "full" and self.limit_frames is not None:
            raise ValueError("full execution cannot declare limit_frames")
        return self


class ExecutionProvenance(ContractModel):
    """Observed execution environment recorded after a solver actually runs."""

    executor: Annotated[str, Field(min_length=1, max_length=128)] = "unknown"
    backend: Annotated[str, Field(min_length=1, max_length=128)] = "unknown"
    device: Annotated[str, Field(min_length=1, max_length=256)] = "unknown"
    device_kind: Literal["cpu", "cuda", "mps", "unknown"] = "unknown"
    precision: Literal["float32", "float64", "mixed", "unknown"] = "unknown"
    runtime: Annotated[str | None, Field(default=None, max_length=128)]
    runtime_version: Annotated[str | None, Field(default=None, max_length=128)]
    solver: Annotated[str | None, Field(default=None, max_length=128)]
    cuda_runtime: Annotated[str | None, Field(default=None, max_length=128)]
    cuda_graph_requested: bool | None = None
    cuda_graph_used: bool | None = None
    fallback_used: bool = False
    fallback_reason: Annotated[str | None, Field(default=None, max_length=512)]
    dataset: Annotated[str | None, Field(default=None, max_length=128)]
    motion_asset_id: AssetId | None = None
    motion_sha256: Sha256Hex | None = None
    robot_asset_id: AssetId | None = None
    robot_config_sha256: Sha256Hex | None = None
    source_robot_asset_id: AssetId | None = None
    source_robot_config_sha256: Sha256Hex | None = None
    reference: Annotated[str | None, Field(default=None, max_length=128)]

    @model_validator(mode="after")
    def validate_fallback(self) -> ExecutionProvenance:
        if self.fallback_reason is not None and not self.fallback_used:
            raise ValueError("fallback_reason requires fallback_used")
        if self.cuda_graph_used and not self.cuda_graph_requested:
            raise ValueError("cuda_graph_used requires cuda_graph_requested")
        return self


__all__ = [
    "AgentH2RExecutionParameters",
    "AgentR2RExecutionParameters",
    "ExecutionIdentifier",
    "ExecutionProvenance",
    "FRAX_PROFILES",
    "FraxProfile",
    "HAND_RETARGET_MODES",
    "HandRetargetMode",
    "HumanRetargetExecutionOptions",
    "PositiveExecutionFloat",
    "PositiveExecutionInt",
    "SolverExecutionOptions",
    "normalize_frax_profile",
    "normalize_hand_retarget_mode",
    "parse_strict_bool",
]
