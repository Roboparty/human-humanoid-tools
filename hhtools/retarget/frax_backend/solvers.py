# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
#
# Multi-step and gain-capped solver formulations adapted from EMR (Apache-2.0):
# https://github.com/Beat-in-our-hearts/EMR
"""FRAX differential-IK mathematical contracts, weight normalization, and solver wrappers.

This module isolates all ``frax==0.2.0`` QP algebraic contracts in one place so
Phase 1/2/3 constraints and multi-step solvers share identical, test-verified
scaling semantics:

1. **Invariant 1 (QP weight & fps scaling)** — in ``frax==0.2.0``
   ``DiffIKSolver._qp``:

   .. math::

       P = (WJ)^\\top(WJ) + \\operatorname{diag}(\\text{reg} + \\text{damping}\\cdot E),
       \\qquad c = -(W v_{\\text{des}})^\\top (WJ),
       \\qquad E = \\|W v_{\\text{des}}\\|_2^2

   Because task weights enter *quadratically* ($w^2$) while diagonal
   regularization/acceleration weights and ElastiQP slack penalties enter
   *linearly*, scaling all active task weights by $\\alpha$ preserves the exact
   QP solution $v^*$ iff:

   * linear task weights (``NoSlipTask``, ``plant_weight``) scale with $s_w$,
   * diagonal terms (``regularization``, ``accel_weight``, ``sca_smooth``)
     scale with $s_w^2$,
   * ElastiQP ``penalty`` scales with $(s_w / s_{\\text{ref}})^2$,
   * Levenberg-Marquardt ``damping`` is **never** multiplied by $s_w^2$ (since
     $E \\propto s_w^2 \\cdot \\text{gain}^2$ already matches $WJ^\\top WJ$); for
     fps invariance, ``damping_eff = damping_0 / gain**2``.

2. **Invariant 3 (Semantic B multi-step conversion)** — each of the $K$
   substeps per frame integrates full $\\Delta t = 1/\\text{fps}$ (re-linearized
   Gauss-Newton steps). All per-frame velocity caps (joint speed, root angular
   speed, foot stick cap) divide by $K$; barrier gains do **not** divide by $K$
   and are capped at $\\eta / \\Delta t$ ($\\eta \\in (0, 1]$).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "DEFAULT_CBF_GAIN_DT_CAP",
    "DEFAULT_SCA_DECAY",
    "DEFAULT_SCA_DIST_THRESH",
    "REFERENCE_TASK_SCALE",
    "FraxGainPolicy",
    "ResolvedQPWeights",
    "SemanticBStepLimits",
    "compute_active_position_scale",
    "fps_gain_policy",
    "fps_scale_smoothing_weights",
    "make_accel_smooth_retargeter",
    "make_accel_smooth_solver",
    "make_capped_gain_constraint",
    "make_multi_step_retargeter",
    "resolve_emr_qp_weights",
    "semantic_b_step_limits",
]

#: Unit reference RMS position weight used by standalone :func:`resolve_emr_qp_weights`.
#: ``pipeline.py`` passes ``_HHTOOLS_REFERENCE_TASK_SCALE = 2.8`` (the typical RMS
#: position weight of built-in ``robot.yaml`` presets) so standard preset configs keep
#: intuitive weight magnitudes while preserving exact ``w -> alpha * w`` scale invariance.
REFERENCE_TASK_SCALE: float = 1.0
#: Default CBF gain * dt cap (below 1.0 to leave margin against rotational linearization curvature).
DEFAULT_CBF_GAIN_DT_CAP: float = 0.8
#: Default per-frame SCA activity decay at 30 Hz (fps-normalized via ``decay ** (30 * dt)``).
DEFAULT_SCA_DECAY: float = 0.85
#: Default self-collision proximity threshold (m) that activates SCA local-chain damping.
DEFAULT_SCA_DIST_THRESH: float = 0.015
#: Weak quadratic metric weight ``P1 = _HIER_STAGE1_REG * I`` for hierarchical Stage 1.
_HIER_STAGE1_REG: float = 0.01
#: Per-row feasibility margin added to Stage 2 protected bounds ``h2 = max(h, G @ x1) + margin``.
_HIER_H2_MARGIN: float = 1e-5
#: Maximum ``eps_abs`` used for protected Stage 1 / Stage 2 solves.
_HIER_MAX_EPS_ABS: float = 1e-6
#: Maximum allowed Stage 2 excess over ``h2`` before falling back to single-level ElastiQP.
_HIER_STAGE2_EXCESS_TOL: float = 3e-5
#: Maximum allowed equality residual ``||A x - b||_inf`` in Stage 1 / Stage 2 before fallback.
_HIER_EQ_RESIDUAL_TOL: float = 3e-5
#: Nonzero Jacobian threshold on final support normal rows that activates hierarchical mode.
_HIER_ACTIVE_G_TOL: float = 1e-12


@dataclass(frozen=True)
class ResolvedQPWeights:
    """Absolute QP weights resolved from dimensionless ratios and active task scale."""

    task_scale: float
    reference_scale: float
    regularization: float
    damping: float
    penalty: float
    no_slip_weight: float
    plant_weight: float
    root_smooth_weight: float
    sca_smooth_weight: float
    accel_weight: float = 0.0

    def to_dict(self) -> dict[str, float]:
        return {
            "task_scale": self.task_scale,
            "reference_scale": self.reference_scale,
            "regularization": self.regularization,
            "damping": self.damping,
            "penalty": self.penalty,
            "no_slip_weight": self.no_slip_weight,
            "plant_weight": self.plant_weight,
            "root_smooth_weight": self.root_smooth_weight,
            "sca_smooth_weight": self.sca_smooth_weight,
            "accel_weight": self.accel_weight,
        }


@dataclass(frozen=True)
class SemanticBStepLimits:
    """Converted per-substep limits under Semantic B (every substep integrates ``dt``)."""

    steps_per_frame: int
    fps: float
    dt: float
    cbf_gain_dt_cap: float
    cbf_gain_cap: float
    joint_v_max: NDArray[np.float64] | None
    root_angular_cap: NDArray[np.float64] | float | None
    foot_stick_cap: NDArray[np.float64] | float | None


def compute_active_position_scale(
    w_pos: ArrayLike,
    *,
    fallback: float = REFERENCE_TASK_SCALE,
) -> float:
    """RMS of all active (finite, positive) position task weights.

    Avoids fragility when a robot lacks ankle slots or sets ankle weight to 0.
    """
    arr = np.asarray(w_pos, dtype=np.float64).ravel()
    active = arr[np.isfinite(arr) & (arr > 1e-12)]
    if active.size == 0:
        return float(fallback)
    rms = float(np.sqrt(np.mean(active * active)))
    if not math.isfinite(rms) or rms <= 1e-12:
        return float(fallback)
    return rms


#: Physical-rate tracking gain cap (1/s) for EMR multi-substep DiffIK.
#: With ``steps_per_frame = 2`` full-``dt`` substeps, ``gain = 30.0`` matches upstream
#: EMR's ``smplx_to_roboparty_rp1`` / ``smplx_to_unitree_g1`` (~60 s^-1 effective bandwidth)
#: and keeps 30 Hz identical while preventing high-fps noise pass-through at 60–240 Hz.
EMR_TRACKING_GAIN_CAP: float = 30.0
#: Physical CBF barrier gain cap (1/s) for floor & self-collision barriers (EMR: 30.0).
EMR_CBF_GAIN_CAP: float = 30.0
#: Physical joint-limit barrier gain cap (1/s) matching upstream EMR (10.0).
EMR_JOINT_LIMIT_GAIN_CAP: float = 10.0
#: Physical soft floor-planting gain cap (1/s).
EMR_PLANT_GAIN_CAP: float = 24.0


@dataclass(frozen=True)
class FraxGainPolicy:
    """Physical clock (``dt``) and control gains decoupled by profile and frame rate."""

    fps: float
    dt: float
    tracking_gain: float
    cbf_gain: float
    joint_limit_gain: float
    plant_gain: float
    converge_dt: float


def fps_gain_policy(
    fps: float,
    *,
    profile: str = "legacy",
    cbf_gain_dt_cap: float = DEFAULT_CBF_GAIN_DT_CAP,
) -> FraxGainPolicy:
    """Resolve physical tracking/barrier gains cleanly decoupled from sampling ``fps``.

    * ``legacy`` preserves historical ``gain = fps`` (one full Gauss-Newton step per frame).
    * ``emr`` caps physical tracking and barrier gains to upstream EMR's continuous-time
      bandwidth (``tracking <= 30 s^-1``, ``cbf <= min(eta * fps, 30)``,
      ``joint_limits <= min(eta * fps, 10)``, ``plant <= min(eta * fps, 24)``) and sets
      ``converge_dt = 1 / tracking_gain`` so frame-0 convergence does not stall at 120–240 Hz.
    """
    safe_fps = float(fps)
    if not math.isfinite(safe_fps) or safe_fps <= 0.0:
        raise ValueError(f"fps must be positive and finite, got {fps!r}")
    eta = float(cbf_gain_dt_cap)
    if not math.isfinite(eta) or not (0.0 < eta <= 1.0):
        raise ValueError(f"cbf_gain_dt_cap must lie in (0, 1], got {cbf_gain_dt_cap!r}")
    dt = 1.0 / safe_fps
    if str(profile).strip().lower() == "emr":
        track_g = min(safe_fps, EMR_TRACKING_GAIN_CAP)
        cbf_g = min(eta * safe_fps, EMR_CBF_GAIN_CAP)
        jl_g = min(eta * safe_fps, EMR_JOINT_LIMIT_GAIN_CAP)
        plant_g = min(eta * safe_fps, EMR_PLANT_GAIN_CAP)
        conv_dt = 1.0 / max(track_g, 1.0)
        return FraxGainPolicy(
            fps=safe_fps,
            dt=dt,
            tracking_gain=track_g,
            cbf_gain=cbf_g,
            joint_limit_gain=jl_g,
            plant_gain=plant_g,
            converge_dt=conv_dt,
        )
    return FraxGainPolicy(
        fps=safe_fps,
        dt=dt,
        tracking_gain=safe_fps,
        cbf_gain=eta * safe_fps,
        joint_limit_gain=safe_fps,
        plant_gain=eta * safe_fps,
        converge_dt=1.0 / max(safe_fps, 1.0),
    )


def fps_scale_smoothing_weights(
    *,
    gain: float,
    root_smooth_weight: float = 0.0,
    sca_smooth_weight: float = 0.0,
    accel_weight: float = 0.0,
    scale_with_fps: bool = False,
) -> tuple[float, float, float]:
    """Return fps-safe smoothing weights without ``(fps/30)^2`` damping collapse.

    Under EMR's physical-gain capped multi-substep DiffIK (``tracking_gain <= 30 s^-1``
    with per-substep ``v_prev[k]`` semantics on ``k >= 1``), keeping smoothing weights
    constant across frame rates preserves overdamped closed-loop response across
    30 / 60 / 90 / 120 / 239 Hz without collapsing the damping ratio as ``1/fps``.

    When ``scale_with_fps=True`` (explicit backwards-compatibility opt-in for legacy
    unnormalized configs with non-zero smoothing), scales by ``(gain/30)`` / ``(gain/30)^2``.
    """
    safe_gain = float(gain)
    if not math.isfinite(safe_gain) or safe_gain <= 0.0:
        raise ValueError(f"gain must be positive and finite, got {gain!r}")
    if scale_with_fps:
        ratio = safe_gain / 30.0
        return (
            float(root_smooth_weight) * ratio,
            float(sca_smooth_weight) * (ratio**2),
            float(accel_weight) * (ratio**2),
        )
    return (
        float(root_smooth_weight),
        float(sca_smooth_weight),
        float(accel_weight),
    )


def resolve_emr_qp_weights(
    w_pos: ArrayLike,
    *,
    gain: float,
    reference_scale: float = REFERENCE_TASK_SCALE,
    base_penalty: float = 1e6,
    rel_regularization: float = 0.1,
    damping_unit: float = 0.0,
    rel_no_slip: float = 0.0,
    rel_plant: float = 0.0,
    rel_root_smooth: float = 0.0,
    rel_sca_smooth: float = 0.0,
    rel_accel_smooth: float = 0.0,
    abs_regularization: float | None = None,
    abs_damping: float | None = None,
    abs_penalty: float | None = None,
    abs_no_slip: float | None = None,
    abs_plant: float | None = None,
    abs_root_smooth: float | None = None,
    abs_sca_smooth: float | None = None,
    abs_accel_smooth: float | None = None,
) -> ResolvedQPWeights:
    """Resolve dimensionless EMR ratios to absolute ``frax.ik.DiffIKSolver`` QP values.

    Guarantees exact scale invariance under ``w_all -> alpha * w_all`` when
    absolute overrides are ``None`` and guarantees fps invariance for LM
    ``damping`` via ``damping_unit / gain**2``.
    """
    safe_gain = float(gain)
    if not math.isfinite(safe_gain) or safe_gain <= 0.0:
        raise ValueError(f"gain must be positive and finite, got {gain!r}")
    ref_s = float(reference_scale)
    if not math.isfinite(ref_s) or ref_s <= 0.0:
        raise ValueError(f"reference_scale must be positive and finite, got {reference_scale!r}")

    s_w = compute_active_position_scale(w_pos, fallback=ref_s)
    ratio = s_w / ref_s
    ratio2 = ratio * ratio

    reg = (
        float(abs_regularization)
        if abs_regularization is not None
        else float(rel_regularization) * ratio2
    )
    # LM damping multiplies task_error (~ s_w^2 * gain^2): never scale by s_w^2; divide by gain^2.
    damp = (
        float(abs_damping)
        if abs_damping is not None
        else float(damping_unit) / (safe_gain * safe_gain)
    )
    pen = float(abs_penalty) if abs_penalty is not None else float(base_penalty) * ratio2
    no_slip = float(abs_no_slip) if abs_no_slip is not None else float(rel_no_slip) * ratio
    plant = float(abs_plant) if abs_plant is not None else float(rel_plant) * ratio
    root_fps, sca_fps, acc_fps = fps_scale_smoothing_weights(
        gain=safe_gain,
        root_smooth_weight=float(rel_root_smooth),
        sca_smooth_weight=float(rel_sca_smooth),
        accel_weight=float(rel_accel_smooth),
    )
    root_sm = float(abs_root_smooth) if abs_root_smooth is not None else root_fps * ratio2
    sca_sm = float(abs_sca_smooth) if abs_sca_smooth is not None else sca_fps * ratio2
    acc_sm = float(abs_accel_smooth) if abs_accel_smooth is not None else acc_fps * ratio2

    for name, val in (
        ("regularization", reg),
        ("damping", damp),
        ("penalty", pen),
        ("no_slip_weight", no_slip),
        ("plant_weight", plant),
        ("root_smooth_weight", root_sm),
        ("sca_smooth_weight", sca_sm),
        ("accel_weight", acc_sm),
    ):
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"resolved {name} must be finite and non-negative, got {val!r}")
    if pen <= 0.0:
        raise ValueError(f"resolved penalty must be > 0, got {pen!r}")

    return ResolvedQPWeights(
        task_scale=s_w,
        reference_scale=ref_s,
        regularization=reg,
        damping=damp,
        penalty=pen,
        no_slip_weight=no_slip,
        plant_weight=plant,
        root_smooth_weight=root_sm,
        sca_smooth_weight=sca_sm,
        accel_weight=acc_sm,
    )


def semantic_b_step_limits(
    *,
    steps_per_frame: int,
    fps: float,
    cbf_gain_dt_cap: float = DEFAULT_CBF_GAIN_DT_CAP,
    joint_v_max: ArrayLike | None = None,
    root_angular_cap: ArrayLike | float | None = None,
    foot_stick_cap: ArrayLike | float | None = None,
) -> SemanticBStepLimits:
    """Convert per-frame velocity caps & CBF gains under Semantic B.

    Under Semantic B, each of the ``K = steps_per_frame`` substeps integrates
    full ``dt = 1 / fps``:

    * Every velocity-type bound divides by ``K`` so total frame displacement
      cannot exceed the per-frame limit.
    * Barrier gains are capped at ``cbf_gain_dt_cap / dt`` (never divided by ``K``).
    """
    k = int(steps_per_frame)
    if k < 1:
        raise ValueError(f"steps_per_frame must be >= 1, got {steps_per_frame!r}")
    safe_fps = float(fps)
    if not math.isfinite(safe_fps) or safe_fps <= 0.0:
        raise ValueError(f"fps must be positive and finite, got {fps!r}")
    eta = float(cbf_gain_dt_cap)
    if not math.isfinite(eta) or not (0.0 < eta <= 1.0):
        raise ValueError(f"cbf_gain_dt_cap must lie in (0, 1], got {cbf_gain_dt_cap!r}")

    dt = 1.0 / safe_fps
    cbf_cap = eta * safe_fps

    def _div_k(val: ArrayLike | float | None):
        if val is None:
            return None
        if np.ndim(val) == 0:
            return float(val) / float(k)
        return np.asarray(val, dtype=np.float64) / float(k)

    jv = None if joint_v_max is None else np.asarray(joint_v_max, dtype=np.float64) / float(k)
    return SemanticBStepLimits(
        steps_per_frame=k,
        fps=safe_fps,
        dt=dt,
        cbf_gain_dt_cap=eta,
        cbf_gain_cap=cbf_cap,
        joint_v_max=jv,
        root_angular_cap=_div_k(root_angular_cap),
        foot_stick_cap=_div_k(foot_stick_cap),
    )


_CAPPED_CONSTRAINT_CLS: Any = None


def _get_capped_constraint_cls() -> Any:
    global _CAPPED_CONSTRAINT_CLS  # noqa: PLW0603 - single JAX pytree class registration
    if _CAPPED_CONSTRAINT_CLS is not None:
        return _CAPPED_CONSTRAINT_CLS

    from hhtools.retarget.frax_backend._jax_env import import_frax

    import_frax()
    import jax
    import jax.numpy as jnp
    from frax.ik import InequalityConstraint

    @jax.tree_util.register_pytree_node_class
    class _CappedGainConstraint(InequalityConstraint):
        def __init__(self, wrapped: Any, fixed_dt: float | None, cap_eta: float) -> None:
            raw_gain_attr = getattr(wrapped, "gain", None)
            if raw_gain_attr is None:
                raise ValueError(
                    f"make_capped_gain_constraint requires {type(wrapped).__name__} "
                    "to expose a positive scalar .gain attribute"
                )
            raw_gain = float(raw_gain_attr)
            if not math.isfinite(raw_gain) or raw_gain <= 0.0:
                raise ValueError(
                    f"inner constraint gain must be positive and finite, got {raw_gain_attr!r}"
                )
            self.inner = wrapped
            self.robot = wrapped.robot
            self.num_rows = wrapped.num_rows
            self.fixed_dt = fixed_dt
            self.cap_eta = cap_eta
            self.inner_gain = raw_gain
            # Informational effective static gain; frax.ik.DiffIKSolver calls rows() directly
            # and never multiplies by .gain, so scaling happens in exactly one place (rows()).
            self.gain = (
                min(self.inner_gain, cap_eta / fixed_dt)
                if fixed_dt is not None
                else self.inner_gain
            )

        def tree_flatten(self):
            return (self.inner,), (self.fixed_dt, self.cap_eta)

        @classmethod
        def tree_unflatten(cls, aux_data, children):
            fixed_dt, cap_eta = aux_data
            return cls(children[0], fixed_dt, cap_eta)

        @property
        def penalty(self) -> Any:
            return self.inner.penalty

        def __getattr__(self, name: str) -> Any:
            if name.startswith("__") and name.endswith("__"):
                raise AttributeError(name)
            inner = self.__dict__.get("inner")
            if inner is None:
                raise AttributeError(name)
            return getattr(inner, name)

        def _scale_h(self, g: Any, h: Any, ref: Any):
            step_dt = None
            has_ref_dt = isinstance(ref, dict) and "dt" in ref
            if has_ref_dt and self.fixed_dt is not None:
                # Tighter cap wins: larger dt -> smaller cap_eta / dt.
                step_dt = jnp.maximum(
                    jnp.asarray(ref["dt"], dtype=h.dtype),
                    jnp.asarray(self.fixed_dt, dtype=h.dtype),
                )
            elif has_ref_dt:
                step_dt = jnp.asarray(ref["dt"], dtype=h.dtype)
            elif self.fixed_dt is not None:
                step_dt = jnp.asarray(self.fixed_dt, dtype=h.dtype)
            if step_dt is None:
                return g, h
            # Clamp step_dt > 0 so noisy/negative streaming timestamps can never invert h.
            safe_dt = jnp.maximum(step_dt, jnp.asarray(1e-12, dtype=h.dtype))
            scale = jnp.minimum(1.0, self.cap_eta / (self.inner_gain * safe_dt))
            return g, h * scale

        def rows(self, q: Any, ref: Any):
            g, h = self.inner.rows(q, ref)
            return self._scale_h(g, h, ref)

        def rows_with_fk(self, joint_tfs: Any, jv: Any, jw: Any, ref: Any):
            g, h = self.inner.rows_with_fk(joint_tfs, jv, jw, ref)
            return self._scale_h(g, h, ref)

        def rows_and_overflow_with_fk(self, joint_tfs: Any, jv: Any, jw: Any, ref: Any):
            g, h, ov = self.inner.rows_and_overflow_with_fk(joint_tfs, jv, jw, ref)
            g, h_s = self._scale_h(g, h, ref)
            return g, h_s, ov

    _CAPPED_CONSTRAINT_CLS = _CappedGainConstraint
    return _CAPPED_CONSTRAINT_CLS


def make_capped_gain_constraint(
    inner: Any,
    *,
    dt: float | None = None,
    max_gain_dt: float = DEFAULT_CBF_GAIN_DT_CAP,
) -> Any:
    """Wrap a ``frax`` barrier ``InequalityConstraint`` so ``gain * dt <= max_gain_dt``.

    When ``dt`` is fixed (offline retargeting), the cap is static; if ``ref``
    also supplies ``ref["dt"]`` (variable-rate streaming), the tighter cap wins.
    Lazily imports JAX/frax so this module stays safe to import on Python 3.14.
    """
    eta = float(max_gain_dt)
    if not math.isfinite(eta) or not (0.0 < eta <= 1.0):
        raise ValueError(f"max_gain_dt must lie in (0, 1], got {max_gain_dt!r}")
    static_dt = None if dt is None else float(dt)
    if static_dt is not None and (not math.isfinite(static_dt) or static_dt <= 0.0):
        raise ValueError(f"dt must be positive and finite, got {dt!r}")
    cls = _get_capped_constraint_cls()
    return cls(inner, static_dt, eta)


# ---------------------------------------------------------------------------
# Phase 2: Multi-step (Semantic B) and SCA-aware acceleration-smoothed solvers
# (lazily registered JAX / frax classes so Python 3.14 imports stay clean)
# ---------------------------------------------------------------------------

_PHASE2_SOLVER_CLASSES: dict[str, Any] | None = None


def _initial_contact_ref(ref: Any) -> Any:
    """Allow free XY convergence from rest, keeping active support normals."""
    if not isinstance(ref, dict):
        return ref
    import jax.numpy as jnp

    out = dict(ref)
    for key in ("contact_w", "support_tangent_w", "plant_w"):
        if key == "plant_w" and "support_mode" in ref:
            continue
        if key in ref:
            out[key] = jnp.zeros_like(ref[key])
    return out


def _get_phase2_solver_classes() -> dict[str, Any]:
    global _PHASE2_SOLVER_CLASSES  # noqa: PLW0603 - single JAX pytree class registration
    if _PHASE2_SOLVER_CLASSES is not None:
        return _PHASE2_SOLVER_CLASSES

    from collections.abc import Callable, Sequence
    from typing import NamedTuple

    from hhtools.retarget.frax_backend._jax_env import import_frax

    import_frax()
    import elastiqp.jax
    import jax
    import jax.numpy as jnp
    from frax.ik import DEFAULT_PENALTY, DiffIKSolver, FrameTask, Retargeter
    from frax.utils.spatial_utils import offset_transforms_and_jacobians

    class SmoothState(NamedTuple):
        """Static-shape scan carry for :class:`AccelSmoothRetargeter` (device_vmap-safe)."""

        q: Any  # (nq,)
        qp_warm_start: tuple[Any, Any, Any]  # (x, y, z)
        v_prev: Any  # (steps_per_frame, nv) previous frame's per-substep velocities
        act: Any  # (nv,) per-DOF SCA decaying activity in [0, 1]

    class SmoothSolverInfo(NamedTuple):
        """Per-frame diagnostics (drop-in superset of ``frax.ik.solver.SolverInfo``).

        Note: ``cost`` is the task + constraint violation merit from ``DiffIKSolver._qp``
        (excluding the quadratic velocity-smoothing penalty).
        """

        qp_iters: Any
        qp_converged: Any
        cost: Any
        max_slack: Any
        active_rows: Any
        nonfinite_fallback: Any
        overflow_count: Any
        qp_ruiz_fallback: Any = 0
        qp_hierarchy_attempts: Any = np.int32(0)
        qp_hierarchy_fallbacks: Any = np.int32(0)
        safety_max_slack: Any = np.float64(0)
        contact_max_slack: Any = np.float64(0)

    def _dummy_smooth_info() -> SmoothSolverInfo:
        return SmoothSolverInfo(
            qp_iters=jnp.asarray(0, dtype=jnp.int32),
            qp_converged=jnp.asarray(True, dtype=jnp.bool_),
            cost=jnp.asarray(0.0, dtype=jnp.float64),
            max_slack=jnp.asarray(0.0, dtype=jnp.float64),
            active_rows=jnp.asarray(0, dtype=jnp.int32),
            nonfinite_fallback=jnp.asarray(0, dtype=jnp.int32),
            overflow_count=jnp.asarray(0, dtype=jnp.int32),
            qp_ruiz_fallback=jnp.asarray(0, dtype=jnp.int32),
            qp_hierarchy_attempts=jnp.asarray(0, dtype=jnp.int32),
            qp_hierarchy_fallbacks=jnp.asarray(0, dtype=jnp.int32),
        )

    def _zero_warm_start(solver: Any) -> tuple[Any, Any, Any]:
        return (
            jnp.zeros(solver.robot.nv, dtype=jnp.float64),
            jnp.zeros(solver.n_eq, dtype=jnp.float64),
            jnp.zeros(solver.n_ineq, dtype=jnp.float64),
        )

    def _ws_is_finite(ws: tuple[Any, Any, Any]) -> Any:
        return (
            jnp.all(jnp.isfinite(ws[0]))
            & jnp.all(jnp.isfinite(ws[1]))
            & jnp.all(jnp.isfinite(ws[2]))
        )

    def _collect_overflow_constraints(solver: Any) -> tuple[Any, ...]:
        out = []
        for c in solver.inequalities:
            inner = getattr(c, "inner", c)
            if hasattr(inner, "overflow_count"):
                out.append(inner)
        return tuple(out)

    def _count_pose_overflow_from_tfs(overflow_constraints: tuple[Any, ...], tfs: Any) -> Any:
        if not overflow_constraints:
            return jnp.asarray(0, dtype=jnp.int32)
        total = jnp.asarray(0, dtype=jnp.int32)
        for c in overflow_constraints:
            total = total + jnp.asarray(c.overflow_count(tfs), dtype=jnp.int32)
        return total

    def _count_pose_overflow(robot: Any, overflow_constraints: tuple[Any, ...], q: Any) -> Any:
        if not overflow_constraints:
            return jnp.asarray(0, dtype=jnp.int32)
        tfs = robot.joint_to_world_transforms(q)
        return _count_pose_overflow_from_tfs(overflow_constraints, tfs)

    def _supports_fk_method(obj: Any, method: str) -> bool:
        inner = getattr(obj, "inner", obj)
        return hasattr(obj, method) and hasattr(inner, method)

    @jax.tree_util.register_static
    class AccelSmoothSolver(DiffIKSolver):
        """``DiffIKSolver`` subclass with shared-FK QP assembly, smoothing, and fast QP.

        Computes forward kinematics and joint Jacobians ``(tfs, jv, jw)`` once
        per QP call and shares them across all compatible tasks and constraints,
        matching :meth:`frax.ik.DiffIKSolver._qp` to machine precision.  When
        ``ref`` contains ``"_w_acc"`` ``(nv,)`` and ``"_v_ref"`` ``(nv,)``, adds
        ``diag(_w_acc)`` to ``P`` and ``-_w_acc * _v_ref`` to ``c``.

        When ``fast_qp=True``, solves via ``elastiqp.jax.solve(..., ruiz=False,
        target_kappa=0.0)`` with a ``jax.lax.cond`` fallback to
        ``ruiz=True, target_kappa=0.0, warm_start=None`` whenever the primary
        solve fails to converge or returns non-finite values.

        When the final inequality constraint sets ``hierarchical=True`` (e.g.
        ``SupportContactConstraint`` with ``len(con.slices)`` trailing normal
        rows), activates a compiled two-level ElastiQP solve on steps where any
        trailing normal row of ``G`` is nonzero, falling back to the original
        single-level solve on numerical, convergence, equality, or excess
        violations.
        """

        def __init__(
            self,
            robot: Any,
            tasks: Sequence[Any],
            constraints: Sequence[Any] = (),
            regularization: ArrayLike = 1e-8,
            damping: float = 0.0,
            solver_tol: float = 1e-5,
            warm_start: bool = True,
            *,
            root_smooth_weight: float = 0.0,
            sca_smooth_weight: float = 0.0,
            accel_weight: float = 0.0,
            fast_qp: bool = False,
        ) -> None:
            super().__init__(
                robot,
                tasks,
                constraints=constraints,
                regularization=regularization,
                damping=damping,
                solver_tol=solver_tol,
                warm_start=warm_start,
            )
            for name, val in (
                ("root_smooth_weight", root_smooth_weight),
                ("sca_smooth_weight", sca_smooth_weight),
                ("accel_weight", accel_weight),
            ):
                fv = float(val)
                if not math.isfinite(fv) or fv < 0.0:
                    raise ValueError(f"{name} must be finite and >= 0, got {val!r}")
            self.root_smooth_weight = float(root_smooth_weight)
            self.sca_smooth_weight = float(sca_smooth_weight)
            self.accel_weight = float(accel_weight)
            self.fast_qp = bool(fast_qp)
            self._needs_shared_fk = any(
                hasattr(t, "linearize_with_fk") or type(t) is FrameTask for t in self.tasks
            ) or any(
                _supports_fk_method(c, "rows_with_fk")
                or _supports_fk_method(c, "rows_and_overflow_with_fk")
                or hasattr(getattr(c, "inner", c), "overflow_count")
                for c in (*self.inequalities, *self.equalities)
            )
            self._contact_rows = 0
            hier_normal_rows = 0
            self._hier_tangent_rows = 0
            self._hier_scale_sq = 1.0
            if self.inequalities:
                last_con = self.inequalities[-1]
                if hasattr(last_con, "num_tangent_rows") and hasattr(last_con, "normal_slice"):
                    self._contact_rows = int(last_con.num_rows)
                if bool(getattr(last_con, "hierarchical", False)):
                    slices = getattr(last_con, "slices", None)
                    n_con_rows = int(getattr(last_con, "num_rows", 0))
                    n_normal = len(slices) if slices is not None else n_con_rows
                    if 0 < n_normal <= n_con_rows and n_normal <= int(self.n_ineq):
                        hier_normal_rows = int(n_normal)
                        self._hier_tangent_rows = int(getattr(last_con, "num_tangent_rows", 0))
                        self._hier_scale_sq = float(getattr(last_con, "scale_sq", 1.0))
            self._hier_normal_rows = hier_normal_rows
            self.hierarchical_qp = hier_normal_rows > 0

        def _qp_internal(self, q: Any, ref: Any, *, compute_overflow: bool = False):
            robot = self.robot
            assert q.shape == (robot.nq,), f"q has shape {q.shape}, expected ({robot.nq},)"
            if self._needs_shared_fk:
                joint_tfs = robot.joint_to_world_transforms(q)
                jv, jw = robot._joint_jacobians(joint_tfs)
            else:
                joint_tfs = jv = jw = None

            js_list = []
            v_des_list = []
            ws_list = []
            for task in self.tasks:
                if hasattr(task, "linearize_with_fk"):
                    j_t, v_t, w_t = task.linearize_with_fk(joint_tfs, jv, jw, ref)
                elif type(task) is FrameTask:
                    tfs_j = joint_tfs[task.joints]
                    jv_j = jv[task.joints]
                    jw_j = jw[task.joints]
                    if task.offsets is not None:
                        tfs_j, jv_j, jw_j = offset_transforms_and_jacobians(
                            tfs_j, jv_j, jw_j, task.offsets
                        )
                    j_t, v_t, w_t = task._pose_rows(
                        tfs_j, jnp.concatenate([jv_j, jw_j], axis=1), ref
                    )
                else:
                    j_t, v_t, w_t = task.linearize(q, ref)
                js_list.append(j_t)
                v_des_list.append(v_t)
                ws_list.append(w_t)

            w = jnp.concatenate(ws_list)
            wj = w[:, None] * jnp.concatenate(js_list)
            w_v_des = w * jnp.concatenate(v_des_list)
            task_error = jnp.sum(w_v_des**2)
            P = wj.T @ wj + jnp.diag(self.regularization + self.damping * task_error)
            c = -w_v_des @ wj

            gs_list = [jnp.zeros((0, robot.nv), dtype=P.dtype)]
            hs_list = [jnp.zeros((0,), dtype=P.dtype)]
            total_ov = jnp.asarray(0, dtype=jnp.int32)
            for con in self.inequalities:
                inner = getattr(con, "inner", con)
                if compute_overflow and _supports_fk_method(con, "rows_and_overflow_with_fk"):
                    g_c, h_c, ov_c = con.rows_and_overflow_with_fk(joint_tfs, jv, jw, ref)
                    total_ov = total_ov + jnp.asarray(ov_c, dtype=jnp.int32)
                elif _supports_fk_method(con, "rows_with_fk"):
                    g_c, h_c = con.rows_with_fk(joint_tfs, jv, jw, ref)
                    if compute_overflow and hasattr(inner, "overflow_count"):
                        total_ov = total_ov + jnp.asarray(
                            inner.overflow_count(joint_tfs), dtype=jnp.int32
                        )
                else:
                    g_c, h_c = con.rows(q, ref)
                    if compute_overflow and hasattr(inner, "overflow_count"):
                        total_ov = total_ov + jnp.asarray(
                            inner.overflow_count(joint_tfs), dtype=jnp.int32
                        )
                gs_list.append(g_c)
                hs_list.append(h_c)
            G = jnp.concatenate(gs_list)
            h = jnp.concatenate(hs_list)
            cost = task_error + jnp.maximum(-h, 0.0) @ self.penalty

            A = b = None
            if self.equalities:
                as_list = []
                bs_list = []
                for con in self.equalities:
                    if _supports_fk_method(con, "rows_with_fk"):
                        a_c, b_c = con.rows_with_fk(joint_tfs, jv, jw, ref)
                    else:
                        a_c, b_c = con.rows(q, ref)
                    as_list.append(a_c)
                    bs_list.append(b_c)
                A = jnp.concatenate(as_list)
                b = jnp.concatenate(bs_list)
                cost = cost + DEFAULT_PENALTY * jnp.sum(jnp.abs(b))

            if isinstance(ref, dict):
                if ref.get("_hold_in_place", False):
                    c = jnp.zeros_like(c)
                elif "_w_acc" in ref and "_v_ref" in ref:
                    w_acc = jnp.asarray(ref["_w_acc"], dtype=P.dtype)
                    v_ref = jnp.asarray(ref["_v_ref"], dtype=c.dtype)
                    P = P + jnp.diag(w_acc)
                    c = c - w_acc * v_ref
            return P, c, G, h, A, b, cost, total_ov

        def _qp(self, q: Any, ref: Any):
            P, c, G, h, A, b, cost, _ov = self._qp_internal(q, ref, compute_overflow=False)
            return P, c, G, h, A, b, cost

        def evaluate_qp(self, q: Any, ref: Any):
            """Public QP assembly returning ``(P, c, G, h, A, b, cost)``."""
            return self._qp(q, ref)

        def solve(self, q: Any, ref: Any, qp_warm_start: tuple[Any, Any, Any]):
            P, c, G, h, A, b, cost, ov = self._qp_internal(q, ref, compute_overflow=True)
            qp_ok = (
                jnp.all(jnp.isfinite(q))
                & jnp.all(jnp.isfinite(P))
                & jnp.all(jnp.isfinite(c))
                & jnp.all(jnp.isfinite(G))
                & jnp.all(jnp.isfinite(h))
            )
            if A is not None:
                qp_ok = qp_ok & jnp.all(jnp.isfinite(A)) & jnp.all(jnp.isfinite(b))

            eye_nv = jnp.eye(self.robot.nv, dtype=P.dtype)
            P_safe = jnp.where(qp_ok, P, eye_nv)
            c_safe = jnp.where(qp_ok, c, jnp.zeros_like(c))
            G_safe = jnp.where(qp_ok, G, jnp.zeros_like(G))
            h_safe = jnp.where(qp_ok, h, jnp.ones_like(h))
            A_safe = None if A is None else jnp.where(qp_ok, A, jnp.zeros_like(A))
            b_safe = None if b is None else jnp.where(qp_ok, b, jnp.zeros_like(b))
            ws_ok = (
                qp_ok
                & jnp.all(jnp.isfinite(qp_warm_start[0]))
                & jnp.all(jnp.isfinite(qp_warm_start[1]))
                & jnp.all(jnp.isfinite(qp_warm_start[2]))
            )
            zero_ws = _zero_warm_start(self)
            ws_in = (
                jax.tree.map(lambda a, z: jnp.where(ws_ok, a, z), qp_warm_start, zero_ws)
                if self.warm_start
                else None
            )

            zero_i32 = jnp.asarray(0, dtype=jnp.int32)
            one_i32 = jnp.asarray(1, dtype=jnp.int32)
            false_b = jnp.asarray(False, dtype=jnp.bool_)
            true_b = jnp.asarray(True, dtype=jnp.bool_)

            def _pack_stage(r: Any) -> tuple[Any, Any, Any, Any, Any]:
                return (
                    jnp.asarray(r.x, dtype=P_safe.dtype),
                    jnp.asarray(r.y, dtype=P_safe.dtype),
                    jnp.asarray(r.z, dtype=P_safe.dtype),
                    jnp.asarray(r.converged > 0, dtype=jnp.bool_),
                    jnp.asarray(r.iters, dtype=jnp.int32),
                )

            def _solve_single_level(ws_arg: Any) -> tuple[Any, Any, Any, Any, Any, Any, Any]:
                if self.fast_qp:
                    result = elastiqp.jax.solve(
                        P_safe,
                        c_safe,
                        G_safe,
                        h_safe,
                        penalty=self.penalty,
                        A=A_safe,
                        b=b_safe,
                        eps_abs=self.solver_tol,
                        ruiz=False,
                        target_kappa=0.0,
                        warm_start=ws_arg,
                    )
                    r_x, r_y, r_z, r_conv, r_iters = _pack_stage(result)
                    prim_finite = _ws_is_finite((r_x, r_y, r_z))
                    need_fb = qp_ok & (~(prim_finite & r_conv))

                    def _keep_primary(_):
                        return (
                            r_x,
                            r_y,
                            r_z,
                            r_conv,
                            r_iters,
                            zero_i32,
                        )

                    def _run_ruiz_fb(_):
                        r_fb = elastiqp.jax.solve(
                            P_safe,
                            c_safe,
                            G_safe,
                            h_safe,
                            penalty=self.penalty,
                            A=A_safe,
                            b=b_safe,
                            eps_abs=self.solver_tol,
                            ruiz=True,
                            target_kappa=0.0,
                            warm_start=None,
                        )
                        fb_x, fb_y, fb_z, fb_conv, fb_iters = _pack_stage(r_fb)
                        fb_finite = _ws_is_finite((fb_x, fb_y, fb_z))
                        if self.n_ineq > 0:
                            s_p = jnp.max(jnp.maximum(G_safe @ r_x - h_safe, 0.0))
                            s_fb = jnp.max(jnp.maximum(G_safe @ fb_x - h_safe, 0.0))
                            better_slack = s_fb <= s_p
                        else:
                            better_slack = true_b
                        pick_fb = fb_finite & ((~prim_finite) | fb_conv | better_slack)
                        return (
                            jnp.where(pick_fb, fb_x, r_x),
                            jnp.where(pick_fb, fb_y, r_y),
                            jnp.where(pick_fb, fb_z, r_z),
                            jnp.where(pick_fb, fb_conv, r_conv),
                            r_iters + fb_iters,
                            one_i32,
                        )

                    sx, sy, sz, sconv, siters, sruiz = jax.lax.cond(
                        need_fb, _run_ruiz_fb, _keep_primary, None
                    )
                    sol_ok_s = qp_ok & _ws_is_finite((sx, sy, sz))
                    ws_carry_s = jnp.asarray(sol_ok_s & sconv, dtype=jnp.bool_)
                    return sx, sy, sz, sconv, siters, sruiz, ws_carry_s

                result = elastiqp.jax.solve(
                    P_safe,
                    c_safe,
                    G_safe,
                    h_safe,
                    penalty=self.penalty,
                    A=A_safe,
                    b=b_safe,
                    eps_abs=self.solver_tol,
                    warm_start=ws_arg,
                )
                sx, sy, sz, sconv, siters = _pack_stage(result)
                sol_ok_s = qp_ok & _ws_is_finite((sx, sy, sz))
                ws_carry_s = jnp.asarray(sol_ok_s, dtype=jnp.bool_)
                return sx, sy, sz, sconv, siters, zero_i32, ws_carry_s

            if self._hier_normal_rows <= 0:
                res_x, res_y, res_z, res_conv, res_iters, ruiz_fb, ws_carry_ok = (
                    _solve_single_level(ws_in)
                )
                hier_att = zero_i32
                hier_fb = zero_i32
            else:
                hier_tol = min(float(self.solver_tol), _HIER_MAX_EPS_ABS)
                zero_x = jnp.zeros((self.robot.nv,), dtype=P_safe.dtype)
                zero_y = jnp.zeros((self.n_eq,), dtype=P_safe.dtype)
                zero_z = jnp.zeros((self.n_ineq,), dtype=P_safe.dtype)
                hier_rows = G_safe[-self._hier_normal_rows :]
                hier_active = qp_ok & jnp.any(jnp.abs(hier_rows) > _HIER_ACTIVE_G_TOL)
                # Keep finite-penalty single-level dual warm starts within [0, penalty]
                # after unbounded (penalty=inf) Stage 2 solves.
                ws_single = (
                    None
                    if ws_in is None
                    else (
                        ws_in[0],
                        ws_in[1],
                        jnp.clip(
                            ws_in[2],
                            jnp.asarray(0.0, dtype=ws_in[2].dtype),
                            jnp.asarray(self.penalty, dtype=ws_in[2].dtype),
                        ),
                    )
                )

                def _eq_ok(x_val: Any) -> Any:
                    if A_safe is None or self.n_eq <= 0:
                        return true_b
                    eq_err = jnp.max(jnp.abs(A_safe @ x_val - b_safe))
                    return jnp.asarray(
                        jnp.isfinite(eq_err)
                        & (eq_err <= jnp.asarray(_HIER_EQ_RESIDUAL_TOL, dtype=x_val.dtype)),
                        dtype=jnp.bool_,
                    )

                def _solve_protected(
                    p_m: Any,
                    c_v: Any,
                    g_m: Any,
                    h_v: Any,
                    penalty_val: Any,
                    ws_val: Any,
                    check_fn: Callable[[Any, Any, Any, Any], Any],
                ) -> tuple[Any, Any, Any, Any, Any, Any, Any]:
                    if self.fast_qp:
                        r_prim = elastiqp.jax.solve(
                            p_m,
                            c_v,
                            g_m,
                            h_v,
                            penalty=penalty_val,
                            A=A_safe,
                            b=b_safe,
                            eps_abs=hier_tol,
                            ruiz=False,
                            target_kappa=0.0,
                            warm_start=ws_val,
                        )
                        px, py, pz, pconv, piters = _pack_stage(r_prim)
                        p_ok = jnp.asarray(check_fn(px, py, pz, pconv), dtype=jnp.bool_)

                        def _keep_p(_):
                            return px, py, pz, pconv, piters, zero_i32, p_ok

                        def _retry_ruiz(_):
                            r_fb = elastiqp.jax.solve(
                                p_m,
                                c_v,
                                g_m,
                                h_v,
                                penalty=penalty_val,
                                A=A_safe,
                                b=b_safe,
                                eps_abs=hier_tol,
                                ruiz=True,
                                target_kappa=0.0,
                                warm_start=None,
                            )
                            fx, fy, fz, fconv, fiters = _pack_stage(r_fb)
                            f_ok = jnp.asarray(check_fn(fx, fy, fz, fconv), dtype=jnp.bool_)
                            return fx, fy, fz, fconv, piters + fiters, one_i32, f_ok

                        return jax.lax.cond(p_ok, _keep_p, _retry_ruiz, None)

                    r_std = elastiqp.jax.solve(
                        p_m,
                        c_v,
                        g_m,
                        h_v,
                        penalty=penalty_val,
                        A=A_safe,
                        b=b_safe,
                        eps_abs=hier_tol,
                        warm_start=ws_val,
                    )
                    sx, sy, sz, sconv, siters = _pack_stage(r_std)
                    s_ok = jnp.asarray(check_fn(sx, sy, sz, sconv), dtype=jnp.bool_)
                    return sx, sy, sz, sconv, siters, zero_i32, s_ok

                def _skip_hierarchy_stages(_):
                    return (
                        false_b,
                        zero_x,
                        zero_y,
                        zero_z,
                        false_b,
                        zero_i32,
                        zero_i32,
                        zero_i32,
                    )

                def _run_hierarchy_stages(_):
                    # Only safety and normal rows are protected. Keep the same
                    # dimensions for both stages; disable soft slip rows in stage 1.
                    n = self._hier_normal_rows
                    t = self._hier_tangent_rows
                    protected = jnp.ones_like(h_safe, dtype=jnp.bool_)
                    if t:
                        protected = protected.at[-n - t : -n].set(False)
                    G1 = jnp.where(protected[:, None], G_safe, 0.0)
                    h1 = jnp.where(protected, h_safe, 1.0)
                    P1 = (_HIER_STAGE1_REG * self._hier_scale_sq) * eye_nv
                    c1 = jnp.zeros_like(c_safe)

                    def _check_s1(x1: Any, y1: Any, z1: Any, conv1: Any) -> Any:
                        finite1 = _ws_is_finite((x1, y1, z1))
                        h2_cand = jnp.maximum(h_safe, G_safe @ x1) + jnp.asarray(
                            _HIER_H2_MARGIN, dtype=h_safe.dtype
                        )
                        return finite1 & conv1 & _eq_ok(x1) & jnp.all(jnp.isfinite(h2_cand))

                    x1, _y1, _z1, _conv1, iters1, ruiz1, s1_ok = _solve_protected(
                        P1, c1, G1, h1, self.penalty, None, _check_s1
                    )

                    def _skip_stage2(_):
                        return (
                            false_b,
                            zero_x,
                            zero_y,
                            zero_z,
                            false_b,
                            iters1,
                            ruiz1,
                            one_i32,
                        )

                    def _run_stage2(_):
                        # Stage 2: optimize original (P, c) on the same linearization while
                        # preserving finite slip penalties alongside the hard protected bounds.
                        x1_safe = jnp.where(s1_ok, x1, zero_x)
                        h2_raw = jnp.maximum(h_safe, G_safe @ x1_safe) + jnp.asarray(
                            _HIER_H2_MARGIN, dtype=h_safe.dtype
                        )
                        h2 = jnp.where(protected & jnp.isfinite(h2_raw), h2_raw, h_safe)
                        pen2 = jnp.where(protected, jnp.inf, self.penalty) if t else jnp.inf

                        def _check_s2(x2: Any, y2: Any, z2: Any, conv2: Any) -> Any:
                            finite2 = _ws_is_finite((x2, y2, z2))
                            excess2 = jnp.max(jnp.where(protected, G_safe @ x2 - h2, 0.0))
                            excess_ok = jnp.isfinite(excess2) & (
                                excess2 <= jnp.asarray(_HIER_STAGE2_EXCESS_TOL, dtype=h2.dtype)
                            )
                            return finite2 & conv2 & _eq_ok(x2) & excess_ok

                        x2, y2, z2, conv2, iters2, ruiz2, s2_ok = _solve_protected(
                            P_safe, c_safe, G_safe, h2, pen2, ws_in, _check_s2
                        )
                        return (
                            s2_ok,
                            x2,
                            y2,
                            z2,
                            conv2,
                            iters1 + iters2,
                            ruiz1 + ruiz2,
                            one_i32,
                        )

                    return jax.lax.cond(s1_ok, _run_stage2, _skip_stage2, None)

                h_ok, hx, hy, hz, hconv, hiters, hruiz, hier_att = jax.lax.cond(
                    hier_active, _run_hierarchy_stages, _skip_hierarchy_stages, None
                )

                def _accept_hierarchy(_):
                    return (
                        hx,
                        hy,
                        hz,
                        hconv,
                        hiters,
                        hruiz,
                        true_b,
                        hier_att,
                        zero_i32,
                    )

                def _run_single_or_fallback(_):
                    sx, sy, sz, sconv, siters, sruiz, sw_ok = _solve_single_level(ws_single)
                    return (
                        sx,
                        sy,
                        sz,
                        sconv,
                        hiters + siters,
                        hruiz + sruiz,
                        sw_ok,
                        hier_att,
                        hier_att,
                    )

                (
                    res_x,
                    res_y,
                    res_z,
                    res_conv,
                    res_iters,
                    ruiz_fb,
                    ws_carry_ok,
                    hier_att,
                    hier_fb,
                ) = jax.lax.cond(h_ok, _accept_hierarchy, _run_single_or_fallback, None)

            sol_ok = qp_ok & _ws_is_finite((res_x, res_y, res_z))

            v = res_x
            safety_slack = contact_slack = jnp.asarray(0.0, dtype=v.dtype)
            if self.n_ineq > 0:
                # These are velocity inequality residuals, not geometric distances.
                slack = jnp.where(sol_ok, jnp.maximum(G_safe @ v - h_safe, 0.0), 0.0)
                split = self.n_ineq - self._contact_rows
                safety_slack = jnp.max(slack[:split], initial=0.0)
                contact_slack = jnp.max(slack[split:], initial=0.0)
                max_slack = jnp.maximum(safety_slack, contact_slack)
                active_rows = jnp.where(
                    sol_ok,
                    jnp.sum(res_z > 1e-6).astype(jnp.int32),
                    jnp.asarray(0, dtype=jnp.int32),
                )
            else:
                max_slack = jnp.asarray(0.0, dtype=v.dtype)
                active_rows = jnp.asarray(0, dtype=jnp.int32)
            v_out = jnp.where(sol_ok, v, jnp.zeros_like(v))
            ws_out = jax.tree.map(
                lambda a, z: jnp.where(ws_carry_ok, a, z),
                (res_x, res_y, res_z),
                zero_ws,
            )
            info = SmoothSolverInfo(
                qp_iters=jnp.asarray(res_iters, dtype=jnp.int32),
                qp_converged=jnp.asarray(res_conv & sol_ok, dtype=jnp.bool_),
                cost=jnp.where(sol_ok, cost, jnp.asarray(jnp.inf, dtype=v.dtype)),
                max_slack=max_slack,
                safety_max_slack=safety_slack,
                contact_max_slack=contact_slack,
                active_rows=active_rows,
                nonfinite_fallback=jnp.where(
                    sol_ok, jnp.asarray(0, dtype=jnp.int32), jnp.asarray(1, dtype=jnp.int32)
                ),
                overflow_count=jnp.where(sol_ok, ov, jnp.asarray(0, dtype=jnp.int32)),
                qp_ruiz_fallback=jnp.asarray(ruiz_fb, dtype=jnp.int32),
                qp_hierarchy_attempts=jnp.asarray(hier_att, dtype=jnp.int32),
                qp_hierarchy_fallbacks=jnp.asarray(hier_fb, dtype=jnp.int32),
            )
            return v_out, ws_out, info

    def _converge_with_diagnostics(
        solver: Any,
        state: Any,
        ref: Any,
        max_iters: int,
        dt_max: float,
        tol: float,
        overflow_constraints: tuple[Any, ...],
    ):
        """Run differential IK convergence while preserving QP fallback & overflow diagnostics."""
        from frax.ik import solver as _frax_solver

        min_step_ratio = float(getattr(_frax_solver, "MIN_STEP_RATIO", 1e-3))
        state, ref = jax.lax.stop_gradient((state, ref))
        robot = solver.robot
        zero_ws = _zero_warm_start(solver)
        solver_tracks_ov = isinstance(solver, AccelSmoothSolver)
        v0, ws0, info0 = solver.solve(state.q, ref, state.qp_warm_start)
        ov0 = (
            jnp.asarray(info0.overflow_count, dtype=jnp.int32)
            if solver_tracks_ov
            else _count_pose_overflow(robot, overflow_constraints, state.q)
        )
        fb0 = getattr(info0, "nonfinite_fallback", jnp.asarray(0, dtype=jnp.int32))
        step0_ok = (
            (fb0 == 0) & jnp.all(jnp.isfinite(v0)) & _ws_is_finite(ws0) & jnp.isfinite(info0.cost)
        )
        dt_min = min_step_ratio * float(dt_max)
        cost_init = jnp.where(step0_ok, info0.cost, jnp.asarray(1.0, dtype=state.q.dtype))
        cost_floor = jnp.abs(cost_init) * 1e-12 + 1e-30

        def cond(carry):
            *_, i, done, any_fb, _max_ov, _p_streak = carry
            return (~done) & (~any_fb) & (i < max_iters)

        def body(carry):
            q, v, qp_warm_start, cost, dt, i, _, any_fb, max_ov, p_streak = carry
            q_new = robot.integrate(q, v, dt)
            v_new, qp_warm_start_new, info = solver.solve(q_new, ref, qp_warm_start)
            ov_new = (
                jnp.asarray(info.overflow_count, dtype=jnp.int32)
                if solver_tracks_ov
                else _count_pose_overflow(robot, overflow_constraints, q_new)
            )
            fb_new = getattr(info, "nonfinite_fallback", jnp.asarray(0, dtype=jnp.int32))
            step_ok = (
                (fb_new == 0)
                & jnp.all(jnp.isfinite(q_new))
                & jnp.all(jnp.isfinite(v_new))
                & _ws_is_finite(qp_warm_start_new)
                & jnp.isfinite(info.cost)
            )
            accept = step_ok & (info.cost < cost)
            # Measure tangent displacement of the actually accepted step (v * dt) and
            # normalize cost decrease against a scale-invariant floor so Invariant 1
            # (overall weight scaling) leaves stopping iterations identical.
            step_mag = jnp.max(jnp.abs(v)) * dt
            rel_cost_drop = (cost - info.cost) / jnp.maximum(jnp.abs(cost), cost_floor)
            is_plateau_step = (
                (dt >= 0.25 * float(dt_max)) & (step_mag <= 2e-4) & (rel_cost_drop <= 1e-6)
            )
            p_streak_new = jnp.where(
                accept,
                jnp.where(is_plateau_step, p_streak + 1, jnp.asarray(0, dtype=jnp.int32)),
                p_streak,
            )
            hit_plateau = accept & (p_streak_new >= 2)
            q, v, qp_warm_start, cost = jax.tree.map(
                lambda new, old: jnp.where(accept, new, old),
                (q_new, v_new, qp_warm_start_new, info.cost),
                (q, v, qp_warm_start, cost),
            )
            dt = jnp.where(accept, jnp.minimum(2.0 * dt, dt_max), 0.5 * dt)
            done = (
                (accept & (jnp.max(jnp.abs(v)) <= tol))
                | hit_plateau
                | (dt < dt_min)
                | (~step_ok)
            )
            return (
                q,
                v,
                qp_warm_start,
                cost,
                dt,
                i + 1,
                done,
                any_fb | (~step_ok),
                jnp.maximum(max_ov, ov_new),
                p_streak_new,
            )

        carry0 = (
            state.q,
            jnp.where(step0_ok, v0, jnp.zeros_like(v0)),
            jax.tree.map(lambda a, z: jnp.where(step0_ok, a, z), ws0, zero_ws),
            jnp.where(step0_ok, info0.cost, jnp.asarray(jnp.inf, dtype=state.q.dtype)),
            jnp.asarray(dt_max, dtype=state.q.dtype),
            jnp.asarray(0, dtype=jnp.int32),
            (~step0_ok) | (jnp.max(jnp.abs(v0)) <= tol),
            ~step0_ok,
            ov0,
            jnp.asarray(0, dtype=jnp.int32),
        )
        q, _, qp_warm_start, _, _, iters, _, any_fb, max_ov, _ = jax.lax.while_loop(
            cond, body, carry0
        )
        conv_ok = (~any_fb) & jnp.all(jnp.isfinite(q)) & _ws_is_finite(qp_warm_start)
        q_out = jnp.where(conv_ok, q, state.q)
        ws_out = jax.tree.map(lambda a, z: jnp.where(conv_ok, a, z), qp_warm_start, zero_ws)
        return type(state)(q=q_out, qp_warm_start=ws_out), iters, conv_ok, max_ov

    def _collect_capsule_sc_constraints(solver: Any) -> tuple[tuple[Any, float], ...]:
        """Collect ``(inner_capsule_constraint, effective_gain)`` pairs for post-IK correction."""
        out: list[tuple[Any, float]] = []
        for c in solver.inequalities:
            inner = getattr(c, "inner", c)
            if hasattr(inner, "distances") and hasattr(inner, "pairs"):
                eff_gain = float(getattr(c, "gain", getattr(inner, "gain", 1.0)))
                if math.isfinite(eff_gain) and eff_gain > 0.0:
                    out.append((inner, eff_gain))
        return tuple(out)

    def _run_sc_correction_steps(
        solver: Any,
        cap_constraints: tuple[tuple[Any, float], ...],
        q_cur: Any,
        ws_cur: tuple[Any, Any, Any],
        ref_base: Any,
        frame_ok: Any,
        *,
        steps: int,
        tol: float,
        dt: float | None = None,
        tfs_init: Any = None,
    ) -> tuple[Any, Any]:
        """Bounded ``lax.while_loop`` post-IK hold-in-place self-collision correction steps.

        Uses ``lax.while_loop`` rather than unrolled ``lax.cond`` so compile cost is
        independent of ``steps`` and ``vmap(batch=1)`` skips the QP on clear frames.
        Steps integrate by ``dt_corr = min(dt, 1 / max_constraint_gain)`` so no
        higher-gain CBF is overshot and high-fps frames never jump across multiple
        frame durations. Returns ``(q_out, tfs_out)``.
        """
        robot = solver.robot
        tfs0 = robot.joint_to_world_transforms(q_cur) if tfs_init is None else tfs_init
        if steps <= 0 or not cap_constraints:
            return q_cur, tfs0
        eff_gain = min(g for _, g in cap_constraints)
        all_gains = [eff_gain]
        for c in solver.inequalities:
            cg = getattr(c, "gain", getattr(getattr(c, "inner", c), "gain", None))
            if cg is not None:
                fg = float(cg)
                if math.isfinite(fg) and fg > 0.0:
                    all_gains.append(fg)
        dt_corr = jnp.asarray(1.0 / max(*all_gains, 1e-6), dtype=jnp.float64)
        if dt is not None:
            dt_arr = jnp.asarray(dt, dtype=jnp.float64)
            dt_corr = jnp.where(
                jnp.isfinite(dt_arr) & (dt_arr > 0.0),
                jnp.minimum(dt_corr, dt_arr),
                dt_corr,
            )
        # Correction drops the tracking drive, but a planted foot must still
        # resist separation and slip while the collision is being resolved.
        stripped = (
            ref_base
            if isinstance(ref_base, dict) and "support_mode" in ref_base
            else _initial_contact_ref(ref_base)
        )
        ref_corr = (
            {**stripped, "_hold_in_place": True}
            if isinstance(stripped, dict)
            else {"_raw": stripped, "_hold_in_place": True}
        )

        def _min_capsule_h(tfs_val: Any) -> Any:
            min_h = jnp.asarray(jnp.inf, dtype=q_cur.dtype)
            for cap_c, _ in cap_constraints:
                h_vals, _, _ = cap_c.distances(tfs_val)
                min_h = jnp.minimum(min_h, jnp.min(h_vals))
            return min_h

        # Intersect JointLimits bounds so integration never overshoots URDF limits.
        q_lo_bound: np.ndarray | None = None
        q_hi_bound: np.ndarray | None = None
        for c in solver.inequalities:
            inner_c = getattr(c, "inner", c)
            c_lo = getattr(inner_c, "q_min", None)
            c_hi = getattr(inner_c, "q_max", None)
            if c_lo is not None and c_hi is not None:
                lo_arr = np.asarray(c_lo, dtype=np.float64).reshape(-1)
                hi_arr = np.asarray(c_hi, dtype=np.float64).reshape(-1)
                if len(lo_arr) == robot.nq - robot.nq_floating:
                    q_lo_bound = lo_arr if q_lo_bound is None else np.maximum(q_lo_bound, lo_arr)
                    q_hi_bound = hi_arr if q_hi_bound is None else np.minimum(q_hi_bound, hi_arr)
        j_lo_j = jnp.asarray(q_lo_bound, dtype=q_cur.dtype) if q_lo_bound is not None else None
        j_hi_j = jnp.asarray(q_hi_bound, dtype=q_cur.dtype) if q_hi_bound is not None else None
        nq_f = int(robot.nq_floating)
        max_steps = jnp.asarray(int(steps), dtype=jnp.int32)
        neg_tol = jnp.asarray(-float(tol), dtype=q_cur.dtype)

        def _cond_fn(carry: tuple[Any, Any, Any, Any]) -> Any:
            idx, _q_val, tfs_val, keep_going = carry
            return keep_going & (idx < max_steps) & (_min_capsule_h(tfs_val) < neg_tol)

        def _body_fn(carry: tuple[Any, Any, Any, Any]) -> tuple[Any, Any, Any, Any]:
            idx, q_val, tfs_val, _keep_going = carry
            v_c, _ws_c, info_c = solver.solve(q_val, ref_corr, ws_cur)
            fb_c = getattr(info_c, "nonfinite_fallback", jnp.asarray(0, dtype=jnp.int32))
            q_n = robot.integrate(q_val, v_c, dt_corr)
            if j_lo_j is not None and j_hi_j is not None:
                q_n = q_n.at[nq_f:].set(jnp.clip(q_n[nq_f:], j_lo_j, j_hi_j))
            corr_ok = (fb_c == 0) & jnp.all(jnp.isfinite(v_c)) & jnp.all(jnp.isfinite(q_n))
            q_next = jnp.where(corr_ok, q_n, q_val)
            tfs_next = jnp.where(corr_ok, robot.joint_to_world_transforms(q_next), tfs_val)
            return idx + 1, q_next, tfs_next, corr_ok

        _, q_out, tfs_out, _ = jax.lax.while_loop(
            _cond_fn,
            _body_fn,
            (jnp.asarray(0, dtype=jnp.int32), q_cur, tfs0, jnp.asarray(frame_ok, dtype=jnp.bool_)),
        )
        return q_out, tfs_out

    @jax.tree_util.register_static
    class MultiStepRetargeter(Retargeter):
        """Semantic B multi-substep retargeter (``K`` re-linearized steps per frame).

        Each substep integrates full ``dt = 1 / fps`` (Invariant 3), guarded by
        pre/post ``isfinite`` checks so a single bad frame rolls back cleanly
        without poisoning the remainder of ``lax.scan``.
        """

        def __init__(
            self,
            solver: DiffIKSolver,
            preprocess: Callable[[Any], Any],
            initial_q: Callable[[Any], Any],
            *,
            steps_per_frame: int = 2,
            sc_correction_steps: int = 0,
            sc_correction_tol: float = 5e-4,
            converge_max_iters: int = 300,
            converge_dt: float | None = None,
            converge_tol: float = 1e-3,
            global_ik_init: Any = None,
            global_ik_seed: int = 0,
        ) -> None:
            k = int(steps_per_frame)
            if k < 1:
                raise ValueError(f"steps_per_frame must be >= 1, got {steps_per_frame!r}")
            c_steps = int(sc_correction_steps)
            if c_steps < 0:
                raise ValueError(f"sc_correction_steps must be >= 0, got {sc_correction_steps!r}")
            c_tol = float(sc_correction_tol)
            if not math.isfinite(c_tol) or c_tol < 0.0:
                raise ValueError(
                    f"sc_correction_tol must be finite and >= 0, got {sc_correction_tol!r}"
                )
            super().__init__(
                solver,
                preprocess,
                initial_q,
                converge_max_iters=converge_max_iters,
                converge_dt=converge_dt,
                converge_tol=converge_tol,
                global_ik_init=global_ik_init,
                global_ik_seed=global_ik_seed,
            )
            self.steps_per_frame = k
            self.sc_correction_steps = c_steps
            self.sc_correction_tol = c_tol
            self._cap_sc_constraints = _collect_capsule_sc_constraints(solver)
            self._overflow_constraints = _collect_overflow_constraints(solver)

        def _init_with_diagnostics(self, frame: Any):
            q_def = jnp.asarray(self.solver.robot.default_configuration, dtype=jnp.float64)
            q_guess = jnp.asarray(self.initial_q(frame), dtype=jnp.float64)
            guess_ok = jnp.all(jnp.isfinite(q_guess))
            q_safe = jnp.where(guess_ok, q_guess, q_def)
            ref = _initial_contact_ref(self.preprocess(frame))
            gik_ok = jnp.asarray(True)
            if self.global_ik_init is not None:
                key = jax.random.key(self.global_ik_seed)
                q_gik = self.global_ik_init.solve(q_safe, ref, key).q
                gik_ok = jnp.all(jnp.isfinite(q_gik))
                q_safe = jnp.where(gik_ok, q_gik, q_safe)
            state, iters, conv_ok, init_ov = _converge_with_diagnostics(
                self.solver,
                self.solver.init(q_safe),
                ref,
                self.converge_max_iters,
                self.converge_dt,
                self.converge_tol,
                self._overflow_constraints,
            )
            init_ok = guess_ok & gik_ok & conv_ok
            init_fb = jnp.where(
                init_ok, jnp.asarray(0, dtype=jnp.int32), jnp.asarray(1, dtype=jnp.int32)
            )
            end_ov = _count_pose_overflow(self.solver.robot, self._overflow_constraints, state.q)
            return state, iters, init_fb, jnp.maximum(init_ov, end_ov)

        def init(self, frame: Any):
            state, iters, _init_fb, _init_ov = self._init_with_diagnostics(frame)
            return state, iters

        def step(self, state: Any, frame: Any, dt: float):
            robot = self.solver.robot
            ref = self.preprocess(frame)
            q_cur = state.q
            ws_cur = state.qp_warm_start
            zero_ws = _zero_warm_start(self.solver)
            solver_tracks_ov = isinstance(self.solver, AccelSmoothSolver)

            max_iters = jnp.asarray(0, dtype=jnp.int32)
            all_conv = jnp.asarray(True)
            last_cost = jnp.asarray(0.0, dtype=jnp.float64)
            max_slack = jnp.asarray(0.0, dtype=jnp.float64)
            safety_slack = contact_slack = max_slack
            last_active = jnp.asarray(0, dtype=jnp.int32)
            max_ov = jnp.asarray(0, dtype=jnp.int32)
            ruiz_fb_total = jnp.asarray(0, dtype=jnp.int32)
            hier_att_total = jnp.asarray(0, dtype=jnp.int32)
            hier_fb_total = jnp.asarray(0, dtype=jnp.int32)
            frame_ok = jnp.asarray(True)

            ov_start = jnp.asarray(0, dtype=jnp.int32)
            for k_idx in range(self.steps_per_frame):
                v_k, ws_k, info_k = self.solver.solve(q_cur, ref, ws_cur)
                ov_k = (
                    jnp.asarray(info_k.overflow_count, dtype=jnp.int32)
                    if solver_tracks_ov
                    else _count_pose_overflow(robot, self._overflow_constraints, q_cur)
                )
                if k_idx == 0:
                    # Frame t-1 already counted state.q as its committed end pose; keep
                    # ov_start only for rollback frames where q_out restores state.q.
                    ov_start = ov_k
                fb_solve = getattr(info_k, "nonfinite_fallback", jnp.asarray(0, dtype=jnp.int32))
                q_next = robot.integrate(q_cur, v_k, dt)
                step_ok = (
                    (fb_solve == 0)
                    & jnp.all(jnp.isfinite(v_k))
                    & _ws_is_finite(ws_k)
                    & jnp.all(jnp.isfinite(q_next))
                )
                frame_ok = frame_ok & step_ok
                q_cur = jnp.where(step_ok, q_next, q_cur)
                ws_cur = jax.tree.map(lambda a, z, ok=step_ok: jnp.where(ok, a, z), ws_k, zero_ws)
                max_iters = jnp.maximum(max_iters, jnp.asarray(info_k.qp_iters, dtype=jnp.int32))
                all_conv = all_conv & jnp.asarray(info_k.qp_converged, dtype=jnp.bool_) & step_ok
                last_cost = jnp.asarray(info_k.cost, dtype=jnp.float64)
                slack_k = getattr(info_k, "max_slack", jnp.asarray(0.0, dtype=jnp.float64))
                max_slack = jnp.maximum(max_slack, jnp.asarray(slack_k, dtype=jnp.float64))
                safety_slack = jnp.maximum(
                    safety_slack, getattr(info_k, "safety_max_slack", slack_k)
                )
                contact_slack = jnp.maximum(
                    contact_slack, getattr(info_k, "contact_max_slack", 0.0)
                )
                last_active = jnp.asarray(
                    getattr(
                        info_k,
                        "active_rows",
                        jnp.sum(ws_cur[2] > 1e-6).astype(jnp.int32),
                    ),
                    dtype=jnp.int32,
                )
                if k_idx > 0:
                    max_ov = jnp.maximum(max_ov, ov_k)
                ruiz_fb_total = ruiz_fb_total + jnp.asarray(
                    getattr(info_k, "qp_ruiz_fallback", 0), dtype=jnp.int32
                )
                hier_att_total = hier_att_total + jnp.asarray(
                    getattr(info_k, "qp_hierarchy_attempts", 0), dtype=jnp.int32
                )
                hier_fb_total = hier_fb_total + jnp.asarray(
                    getattr(info_k, "qp_hierarchy_fallbacks", 0), dtype=jnp.int32
                )

            need_end_tfs = (
                self.sc_correction_steps > 0 and bool(self._cap_sc_constraints)
            ) or bool(self._overflow_constraints)
            tfs_end = robot.joint_to_world_transforms(q_cur) if need_end_tfs else None
            if self.sc_correction_steps > 0 and self._cap_sc_constraints:
                q_cur, tfs_end = _run_sc_correction_steps(
                    self.solver,
                    self._cap_sc_constraints,
                    q_cur,
                    ws_cur,
                    ref,
                    frame_ok,
                    steps=self.sc_correction_steps,
                    tol=self.sc_correction_tol,
                    dt=dt,
                    tfs_init=tfs_end,
                )
            if self._overflow_constraints and tfs_end is not None:
                end_ov = jnp.where(
                    frame_ok,
                    _count_pose_overflow_from_tfs(self._overflow_constraints, tfs_end),
                    ov_start,
                )
                max_ov = jnp.maximum(max_ov, end_ov)

            # Atomic whole-frame commit: if ANY substep failed, restore state.q verbatim.
            q_out = jnp.where(frame_ok, q_cur, state.q)
            ws_out = jax.tree.map(lambda a, z: jnp.where(frame_ok, a, z), ws_cur, zero_ws)
            agg = SmoothSolverInfo(
                qp_iters=max_iters,
                qp_converged=all_conv & frame_ok,
                cost=jnp.where(frame_ok, last_cost, jnp.asarray(jnp.inf, dtype=jnp.float64)),
                safety_max_slack=jnp.where(frame_ok, safety_slack, 0.0),
                contact_max_slack=jnp.where(frame_ok, contact_slack, 0.0),
                max_slack=jnp.where(frame_ok, max_slack, jnp.asarray(0.0, dtype=jnp.float64)),
                active_rows=jnp.where(frame_ok, last_active, jnp.asarray(0, dtype=jnp.int32)),
                nonfinite_fallback=jnp.where(
                    frame_ok, jnp.asarray(0, dtype=jnp.int32), jnp.asarray(1, dtype=jnp.int32)
                ),
                overflow_count=max_ov,
                qp_ruiz_fallback=ruiz_fb_total,
                qp_hierarchy_attempts=hier_att_total,
                qp_hierarchy_fallbacks=hier_fb_total,
            )
            return type(state)(q=q_out, qp_warm_start=ws_out), agg

        def init_frame_for_tape(self, frame0: Any):
            """Initialize frame 0 for single-compilation packed-tape execution."""
            return self._init_with_diagnostics(frame0)

        def run_tape_block(
            self,
            carry: Any,
            block_frames: Any,
            is_start: Any,
            is_valid: Any,
            block_init_states: Any,
            dt: float,
        ):
            """Execute one fixed-length tape block via a single ``lax.scan``.

            On ``is_start`` slots, loads the pre-converged ``block_init_states[t]``
            without running a QP step. On invalid tail slots (``~is_valid``),
            short-circuits with zero QP work. On valid continuation slots, invokes
            :meth:`step` verbatim.
            """
            dummy_info = _dummy_smooth_info()

            def _scan_body(state_carry, item):
                frame_t, start_t, valid_t, init_state_t = item
                run_step = valid_t & (~start_t)

                def _do_step(_):
                    nxt, info = self.step(state_carry, frame_t, dt)
                    return nxt, nxt.q, info

                def _no_step(_):
                    nxt = jax.tree.map(
                        lambda s_init, s_cur: jnp.where(start_t, s_init, s_cur),
                        init_state_t,
                        state_carry,
                    )
                    return nxt, nxt.q, dummy_info

                nxt_state, q_t, info_t = jax.lax.cond(run_step, _do_step, _no_step, None)
                return nxt_state, (q_t, info_t)

            end_carry, (qs_blk, infos_blk) = jax.lax.scan(
                _scan_body,
                carry,
                (block_frames, is_start, is_valid, block_init_states),
            )
            return end_carry, qs_blk, infos_blk

        def retarget_clip_with_diagnostics(self, frames: Any, dt: float):
            """Retarget a clip and return ``(q, infos, init_iters, init_fb, init_ov)``."""
            frame0 = jax.tree.map(lambda x: x[0], frames)
            rest = jax.tree.map(lambda x: x[1:], frames)
            state0, init_iters, init_fb, init_ov = self._init_with_diagnostics(frame0)

            def _scan_body(carry, frame):
                nxt, info = self.step(carry, frame, dt)
                return nxt, (nxt.q, info)

            _, (qs_rest, infos) = jax.lax.scan(_scan_body, state0, rest)
            q_all = jnp.concatenate([state0.q[None], qs_rest], axis=0)
            return q_all, infos, init_iters, init_fb, init_ov

    @jax.tree_util.register_static
    class AccelSmoothRetargeter(Retargeter):
        """Stateful multi-step retargeter with root-vel reference & SCA local damping.

        Carries static-shape :class:`SmoothState` ``(q, qp_warm_start, v_prev, act)``
        through ``lax.scan`` (fully compatible with ``frax.ik.OfflineRetargeter``'s
        ``device_vmap``):

        * Floating-base translation tracks residual velocity ``(root_vel_ref - v_sum[:3])``
          (or ``v_prev[:3] - v_sum[:3]``) across substeps ``k = 0..K-1``, where
          ``v_sum`` is the cumulative velocity applied in earlier substeps of the
          current frame so total frame velocity ``sum_k v_k`` matches the reference
          independently of ``K``.
        * Actuated DOFs receive local acceleration damping
          ``accel_weight + sca_smooth_weight * act`` against residual previous-frame
          net velocity ``v_prev[nv_f:] - v_sum[nv_f:]`` (shape ``(nv,)``), where
          ``act`` decays as ``sca_decay ** (30 * dt)`` (exact ``0.85`` at 30 Hz,
          time-invariant across 30 / 60 / 120 Hz) and triggers strictly on the
          kinematic chain ``velocity_mask[ja] ^ velocity_mask[jb]`` of active
          self-collision pairs (never touching unrelated limbs or floating base).
        """

        def __init__(
            self,
            solver: AccelSmoothSolver,
            preprocess: Callable[[Any], Any],
            initial_q: Callable[[Any], Any],
            *,
            steps_per_frame: int = 2,
            sca_decay: float = DEFAULT_SCA_DECAY,
            sca_dist_thresh: float = DEFAULT_SCA_DIST_THRESH,
            sc_constraints: Sequence[Any] = (),
            sc_correction_steps: int = 0,
            sc_correction_tol: float = 5e-4,
            converge_max_iters: int = 300,
            converge_dt: float | None = None,
            converge_tol: float = 1e-3,
            global_ik_init: Any = None,
            global_ik_seed: int = 0,
        ) -> None:
            k = int(steps_per_frame)
            if k < 1:
                raise ValueError(f"steps_per_frame must be >= 1, got {steps_per_frame!r}")
            dec = float(sca_decay)
            if not math.isfinite(dec) or not (0.0 <= dec < 1.0):
                raise ValueError(f"sca_decay must lie in [0, 1), got {sca_decay!r}")
            dth = float(sca_dist_thresh)
            if not math.isfinite(dth) or dth < 0.0:
                raise ValueError(
                    f"sca_dist_thresh must be finite and >= 0, got {sca_dist_thresh!r}"
                )
            c_steps = int(sc_correction_steps)
            if c_steps < 0:
                raise ValueError(f"sc_correction_steps must be >= 0, got {sc_correction_steps!r}")
            c_tol = float(sc_correction_tol)
            if not math.isfinite(c_tol) or c_tol < 0.0:
                raise ValueError(
                    f"sc_correction_tol must be finite and >= 0, got {sc_correction_tol!r}"
                )
            super().__init__(
                solver,
                preprocess,
                initial_q,
                converge_max_iters=converge_max_iters,
                converge_dt=converge_dt,
                converge_tol=converge_tol,
                global_ik_init=global_ik_init,
                global_ik_seed=global_ik_seed,
            )
            self.steps_per_frame = k
            self.sca_decay = dec
            self.sca_dist_thresh = dth
            self.sc_correction_steps = c_steps
            self.sc_correction_tol = c_tol
            self._cap_sc_constraints = _collect_capsule_sc_constraints(solver)
            # Auto-discover self-collision constraints with active_dof_mask if not supplied.
            if sc_constraints:
                self.sc_constraints = tuple(sc_constraints)
            else:
                self.sc_constraints = tuple(
                    c for c in solver.inequalities if hasattr(c, "active_dof_mask")
                )
            # Also record row slices for legacy SelfCollisionConstraint fallback.
            fallback_slices: list[tuple[int, int, Any]] = []
            offset = 0
            for c in solver.inequalities:
                nrows = int(c.num_rows)
                if (
                    not hasattr(c, "active_dof_mask")
                    and "selfcollision" in type(getattr(c, "inner", c)).__name__.lower()
                ):
                    fallback_slices.append((offset, offset + nrows, c))
                offset += nrows
            self._legacy_sc_slices = tuple(fallback_slices)
            self._overflow_constraints = _collect_overflow_constraints(solver)

        def _init_with_diagnostics(self, frame: Any):
            robot = self.solver.robot
            q_def = jnp.asarray(robot.default_configuration, dtype=jnp.float64)
            q_guess = jnp.asarray(self.initial_q(frame), dtype=jnp.float64)
            guess_ok = jnp.all(jnp.isfinite(q_guess))
            q_safe = jnp.where(guess_ok, q_guess, q_def)
            ref = _initial_contact_ref(self.preprocess(frame))
            gik_ok = jnp.asarray(True)
            if self.global_ik_init is not None:
                key = jax.random.key(self.global_ik_seed)
                q_gik = self.global_ik_init.solve(q_safe, ref, key).q
                gik_ok = jnp.all(jnp.isfinite(q_gik))
                q_safe = jnp.where(gik_ok, q_gik, q_safe)
            base_state, iters, conv_ok, init_ov = _converge_with_diagnostics(
                self.solver,
                self.solver.init(q_safe),
                ref,
                self.converge_max_iters,
                self.converge_dt,
                self.converge_tol,
                self._overflow_constraints,
            )
            init_ok = guess_ok & gik_ok & conv_ok
            init_fb = jnp.where(
                init_ok, jnp.asarray(0, dtype=jnp.int32), jnp.asarray(1, dtype=jnp.int32)
            )
            end_ov = _count_pose_overflow(robot, self._overflow_constraints, base_state.q)
            v_prev = jnp.zeros((self.steps_per_frame, robot.nv), dtype=jnp.float64)
            act = jnp.zeros((robot.nv,), dtype=jnp.float64)
            state0 = SmoothState(
                q=base_state.q, qp_warm_start=base_state.qp_warm_start, v_prev=v_prev, act=act
            )
            return state0, iters, init_fb, jnp.maximum(init_ov, end_ov)

        def init(self, frame: Any) -> tuple[SmoothState, Any]:
            state0, iters, _init_fb, _init_ov = self._init_with_diagnostics(frame)
            return state0, iters

        def _sca_activity(
            self, q: Any, ref: Any, ws: tuple[Any, Any, Any], *, joint_tfs: Any = None
        ) -> Any:
            robot = self.solver.robot
            nv = int(robot.nv)
            nv_f = int(robot.nv_floating)
            act = jnp.zeros((nv,), dtype=jnp.float64)
            if self.sc_constraints:
                tfs = robot.joint_to_world_transforms(q) if joint_tfs is None else joint_tfs
                for c in self.sc_constraints:
                    if hasattr(c, "active_dof_activity"):
                        c_act = jnp.asarray(
                            c.active_dof_activity(tfs, self.sca_dist_thresh), dtype=jnp.float64
                        )
                    else:
                        c_act = jnp.asarray(
                            c.active_dof_mask(tfs, self.sca_dist_thresh), dtype=jnp.float64
                        )
                    act = jnp.maximum(act, c_act)
            if self._legacy_sc_slices:
                z_dual = ws[2]
                for s0, s1, c in self._legacy_sc_slices:
                    g_sc, h_sc = c.rows(q, ref)
                    g_c = max(float(getattr(c, "gain", 1.0)), 1e-6)
                    if self.sca_dist_thresh > 0.0:
                        prox_row = jnp.clip(1.0 - h_sc / (g_c * self.sca_dist_thresh), 0.0, 1.0)
                    else:
                        prox_row = (h_sc <= 0.0).astype(jnp.float64)
                    dual_row = (z_dual[s0:s1] > 1e-6).astype(jnp.float64)
                    row_act = jnp.maximum(prox_row, dual_row)
                    c_act = jnp.max(
                        row_act[:, None] * (jnp.abs(g_sc) > 1e-9).astype(jnp.float64), axis=0
                    )
                    act = jnp.maximum(act, c_act)
            return act.at[:nv_f].set(0.0)

        def step(
            self, state: SmoothState, frame: Any, dt: float
        ) -> tuple[SmoothState, SmoothSolverInfo]:
            robot = self.solver.robot
            nv = int(robot.nv)
            nv_f = int(robot.nv_floating)
            ref_base = self.preprocess(frame)
            q_cur = state.q
            ws_cur = state.qp_warm_start
            zero_ws = _zero_warm_start(self.solver)
            solver_tracks_ov = isinstance(self.solver, AccelSmoothSolver)
            v_prev_raw = jnp.asarray(state.v_prev, dtype=jnp.float64)
            if v_prev_raw.ndim == 1:
                v_prev_raw = jnp.broadcast_to(v_prev_raw[None, :], (self.steps_per_frame, nv))
            v_prev_safe = jnp.where(
                jnp.isfinite(v_prev_raw),
                v_prev_raw,
                jnp.zeros((self.steps_per_frame, nv), dtype=jnp.float64),
            )
            act_safe = jnp.where(
                jnp.isfinite(state.act), state.act, jnp.zeros((nv,), dtype=jnp.float64)
            )

            has_root_vel_ref = isinstance(ref_base, dict) and "root_vel_ref" in ref_base
            root_vel_0 = (
                jnp.asarray(ref_base["root_vel_ref"], dtype=jnp.float64)
                if has_root_vel_ref
                else v_prev_safe[0, :3]
            )
            root_vel_0 = jnp.where(jnp.all(jnp.isfinite(root_vel_0)), root_vel_0, jnp.zeros(3))
            sca_dof_w = self.solver.sca_smooth_weight * act_safe[nv_f:]

            # EMR per-substep velocity-smoothing semantics:
            # * k == 0: root tracks source root_vel_0; actuated DOFs use baseline accel_weight
            #   only (never apply SCA second-order inertia on substep 0, even for K == 1).
            # * k >= 1: root eases toward 0; actuated DOFs apply accel_weight + SCA-local
            #   smoothing toward the previous frame's same substep velocity v_prev[k].
            vs_step: list[Any] = []
            max_iters = jnp.asarray(0, dtype=jnp.int32)
            all_conv = jnp.asarray(True)
            last_cost = jnp.asarray(0.0, dtype=jnp.float64)
            max_slack = jnp.asarray(0.0, dtype=jnp.float64)
            safety_slack = contact_slack = max_slack
            last_active = jnp.asarray(0, dtype=jnp.int32)
            max_ov = jnp.asarray(0, dtype=jnp.int32)
            ruiz_fb_total = jnp.asarray(0, dtype=jnp.int32)
            hier_att_total = jnp.asarray(0, dtype=jnp.int32)
            hier_fb_total = jnp.asarray(0, dtype=jnp.int32)
            frame_ok = jnp.asarray(True)

            ov_start = jnp.asarray(0, dtype=jnp.int32)
            for k_idx in range(self.steps_per_frame):
                apply_sca_k = k_idx > 0
                w_acc_k = jnp.zeros((nv,), dtype=jnp.float64)
                w_acc_k = w_acc_k.at[:3].set(self.solver.root_smooth_weight)
                act_w_k = self.solver.accel_weight + (
                    sca_dof_w if apply_sca_k else jnp.zeros_like(sca_dof_w)
                )
                w_acc_k = w_acc_k.at[nv_f:].set(act_w_k)

                v_ref = jnp.zeros((nv,), dtype=jnp.float64)
                root_ref_k = root_vel_0 if k_idx == 0 else jnp.zeros(3, dtype=jnp.float64)
                v_ref = v_ref.at[:3].set(root_ref_k)
                v_ref = v_ref.at[nv_f:].set(v_prev_safe[k_idx, nv_f:])
                ref_k = (
                    {**ref_base, "_w_acc": w_acc_k, "_v_ref": v_ref}
                    if isinstance(ref_base, dict)
                    else {"_raw": ref_base, "_w_acc": w_acc_k, "_v_ref": v_ref}
                )
                v_k, ws_k, info_k = self.solver.solve(q_cur, ref_k, ws_cur)
                ov_k = (
                    jnp.asarray(info_k.overflow_count, dtype=jnp.int32)
                    if solver_tracks_ov
                    else _count_pose_overflow(robot, self._overflow_constraints, q_cur)
                )
                if k_idx == 0:
                    # Frame t-1 already counted state.q as its committed end pose; keep
                    # ov_start only for rollback frames where q_out restores state.q.
                    ov_start = ov_k
                fb_solve = getattr(info_k, "nonfinite_fallback", jnp.asarray(0, dtype=jnp.int32))
                q_next = robot.integrate(q_cur, v_k, dt)
                step_ok = (
                    (fb_solve == 0)
                    & jnp.all(jnp.isfinite(v_k))
                    & _ws_is_finite(ws_k)
                    & jnp.all(jnp.isfinite(q_next))
                )
                frame_ok = frame_ok & step_ok
                q_cur = jnp.where(step_ok, q_next, q_cur)
                ws_cur = jax.tree.map(lambda a, z, ok=step_ok: jnp.where(ok, a, z), ws_k, zero_ws)
                vs_step.append(jnp.where(step_ok, v_k, jnp.zeros_like(v_k)))

                max_iters = jnp.maximum(max_iters, jnp.asarray(info_k.qp_iters, dtype=jnp.int32))
                all_conv = all_conv & jnp.asarray(info_k.qp_converged, dtype=jnp.bool_) & step_ok
                last_cost = jnp.asarray(info_k.cost, dtype=jnp.float64)
                slack_k = getattr(info_k, "max_slack", jnp.asarray(0.0, dtype=jnp.float64))
                max_slack = jnp.maximum(max_slack, jnp.asarray(slack_k, dtype=jnp.float64))
                safety_slack = jnp.maximum(
                    safety_slack, getattr(info_k, "safety_max_slack", slack_k)
                )
                contact_slack = jnp.maximum(
                    contact_slack, getattr(info_k, "contact_max_slack", 0.0)
                )
                last_active = jnp.asarray(
                    getattr(info_k, "active_rows", jnp.sum(ws_cur[2] > 1e-6).astype(jnp.int32)),
                    dtype=jnp.int32,
                )
                if k_idx > 0:
                    max_ov = jnp.maximum(max_ov, ov_k)
                ruiz_fb_total = ruiz_fb_total + jnp.asarray(
                    getattr(info_k, "qp_ruiz_fallback", 0), dtype=jnp.int32
                )
                hier_att_total = hier_att_total + jnp.asarray(
                    getattr(info_k, "qp_hierarchy_attempts", 0), dtype=jnp.int32
                )
                hier_fb_total = hier_fb_total + jnp.asarray(
                    getattr(info_k, "qp_hierarchy_fallbacks", 0), dtype=jnp.int32
                )

            v_stack = jnp.stack(vs_step, axis=0)

            need_end_tfs = (
                (self.sc_correction_steps > 0 and bool(self._cap_sc_constraints))
                or (self.solver.sca_smooth_weight > 0.0 and bool(self.sc_constraints))
                or bool(self._overflow_constraints)
            )
            tfs_end = robot.joint_to_world_transforms(q_cur) if need_end_tfs else None
            if self.sc_correction_steps > 0 and self._cap_sc_constraints:
                q_cur, tfs_end = _run_sc_correction_steps(
                    self.solver,
                    self._cap_sc_constraints,
                    q_cur,
                    ws_cur,
                    ref_base,
                    frame_ok,
                    steps=self.sc_correction_steps,
                    tol=self.sc_correction_tol,
                    dt=dt,
                    tfs_init=tfs_end,
                )

            # Update per-DOF graded SCA activity once per frame with fps-invariant decay.
            if self.solver.sca_smooth_weight > 0.0:
                act_now = self._sca_activity(q_cur, ref_base, ws_cur, joint_tfs=tfs_end)
                decay = (
                    jnp.asarray(self.sca_decay, dtype=jnp.float64) ** (30.0 * jnp.maximum(dt, 0.0))
                    if self.sca_decay > 0.0
                    else jnp.asarray(0.0, dtype=jnp.float64)
                )
                act_cand = jnp.maximum(act_now, decay * act_safe)
                act_cand = act_cand.at[:nv_f].set(0.0)
            else:
                act_cand = jnp.zeros_like(act_safe)

            frame_ok = frame_ok & jnp.all(jnp.isfinite(v_stack)) & jnp.all(jnp.isfinite(act_cand))
            if self._overflow_constraints and tfs_end is not None:
                end_ov = jnp.where(
                    frame_ok,
                    _count_pose_overflow_from_tfs(self._overflow_constraints, tfs_end),
                    ov_start,
                )
                max_ov = jnp.maximum(max_ov, end_ov)
            # Atomic whole-frame commit: on ANY substep failure, restore prior pose,
            # preserve prior v_prev (avoid braking the next frame toward zero), keep
            # prior SCA activity, and clear warm start cleanly.
            q_out = jnp.where(frame_ok, q_cur, state.q)
            ws_out = jax.tree.map(lambda a, z: jnp.where(frame_ok, a, z), ws_cur, zero_ws)
            v_prev_out = jnp.where(frame_ok, v_stack, v_prev_safe)
            act_out = jnp.where(frame_ok, act_cand, act_safe)

            next_state = SmoothState(
                q=q_out,
                qp_warm_start=ws_out,
                v_prev=v_prev_out,
                act=act_out,
            )
            agg = SmoothSolverInfo(
                qp_iters=max_iters,
                qp_converged=all_conv & frame_ok,
                cost=jnp.where(frame_ok, last_cost, jnp.asarray(jnp.inf, dtype=jnp.float64)),
                safety_max_slack=jnp.where(frame_ok, safety_slack, 0.0),
                contact_max_slack=jnp.where(frame_ok, contact_slack, 0.0),
                max_slack=jnp.where(frame_ok, max_slack, jnp.asarray(0.0, dtype=jnp.float64)),
                active_rows=jnp.where(frame_ok, last_active, jnp.asarray(0, dtype=jnp.int32)),
                nonfinite_fallback=jnp.where(
                    frame_ok, jnp.asarray(0, dtype=jnp.int32), jnp.asarray(1, dtype=jnp.int32)
                ),
                overflow_count=max_ov,
                qp_ruiz_fallback=ruiz_fb_total,
                qp_hierarchy_attempts=hier_att_total,
                qp_hierarchy_fallbacks=hier_fb_total,
            )
            return next_state, agg

        def init_frame_for_tape(self, frame0: Any):
            """Initialize frame 0 for single-compilation packed-tape execution."""
            return self._init_with_diagnostics(frame0)

        def run_tape_block(
            self,
            carry: SmoothState,
            block_frames: Any,
            is_start: Any,
            is_valid: Any,
            block_init_states: SmoothState,
            dt: float,
        ):
            """Execute one fixed-length tape block via a single ``lax.scan``."""
            dummy_info = _dummy_smooth_info()

            def _scan_body(state_carry, item):
                frame_t, start_t, valid_t, init_state_t = item
                run_step = valid_t & (~start_t)

                def _do_step(_):
                    nxt, info = self.step(state_carry, frame_t, dt)
                    return nxt, nxt.q, info

                def _no_step(_):
                    nxt = jax.tree.map(
                        lambda s_init, s_cur: jnp.where(start_t, s_init, s_cur),
                        init_state_t,
                        state_carry,
                    )
                    return nxt, nxt.q, dummy_info

                nxt_state, q_t, info_t = jax.lax.cond(run_step, _do_step, _no_step, None)
                return nxt_state, (q_t, info_t)

            end_carry, (qs_blk, infos_blk) = jax.lax.scan(
                _scan_body,
                carry,
                (block_frames, is_start, is_valid, block_init_states),
            )
            return end_carry, qs_blk, infos_blk

        def retarget_clip_with_diagnostics(self, frames: Any, dt: float):
            """Retarget a clip and return ``(q, infos, init_iters, init_fb, init_ov)``."""
            frame0 = jax.tree.map(lambda x: x[0], frames)
            rest = jax.tree.map(lambda x: x[1:], frames)
            state0, init_iters, init_fb, init_ov = self._init_with_diagnostics(frame0)

            def _scan_body(carry, frame):
                nxt, info = self.step(carry, frame, dt)
                return nxt, (nxt.q, info)

            _, (qs_rest, infos) = jax.lax.scan(_scan_body, state0, rest)
            q_all = jnp.concatenate([state0.q[None], qs_rest], axis=0)
            return q_all, infos, init_iters, init_fb, init_ov

    _PHASE2_SOLVER_CLASSES = {
        "SmoothState": SmoothState,
        "SmoothSolverInfo": SmoothSolverInfo,
        "AccelSmoothSolver": AccelSmoothSolver,
        "MultiStepRetargeter": MultiStepRetargeter,
        "AccelSmoothRetargeter": AccelSmoothRetargeter,
    }
    return _PHASE2_SOLVER_CLASSES


def make_accel_smooth_solver(
    robot: Any,
    tasks: Any,
    constraints: Any = (),
    *,
    regularization: ArrayLike = 1e-8,
    damping: float = 0.0,
    solver_tol: float = 1e-5,
    warm_start: bool = True,
    root_smooth_weight: float = 0.0,
    sca_smooth_weight: float = 0.0,
    accel_weight: float = 0.0,
    fast_qp: bool = False,
) -> Any:
    """Lazily construct an :class:`AccelSmoothSolver`."""
    cls = _get_phase2_solver_classes()["AccelSmoothSolver"]
    return cls(
        robot,
        tasks,
        constraints=constraints,
        regularization=regularization,
        damping=damping,
        solver_tol=solver_tol,
        warm_start=warm_start,
        root_smooth_weight=root_smooth_weight,
        sca_smooth_weight=sca_smooth_weight,
        accel_weight=accel_weight,
        fast_qp=fast_qp,
    )


def make_multi_step_retargeter(
    solver: Any,
    preprocess: Any,
    initial_q: Any,
    *,
    steps_per_frame: int = 2,
    sc_correction_steps: int = 0,
    sc_correction_tol: float = 5e-4,
    converge_max_iters: int = 300,
    converge_dt: float | None = None,
    converge_tol: float = 1e-3,
    global_ik_init: Any = None,
    global_ik_seed: int = 0,
) -> Any:
    """Lazily construct a Semantic B :class:`MultiStepRetargeter`."""
    cls = _get_phase2_solver_classes()["MultiStepRetargeter"]
    return cls(
        solver,
        preprocess,
        initial_q,
        steps_per_frame=steps_per_frame,
        sc_correction_steps=sc_correction_steps,
        sc_correction_tol=sc_correction_tol,
        converge_max_iters=converge_max_iters,
        converge_dt=converge_dt,
        converge_tol=converge_tol,
        global_ik_init=global_ik_init,
        global_ik_seed=global_ik_seed,
    )


def make_accel_smooth_retargeter(
    solver: Any,
    preprocess: Any,
    initial_q: Any,
    *,
    steps_per_frame: int = 2,
    sca_decay: float = DEFAULT_SCA_DECAY,
    sca_dist_thresh: float = DEFAULT_SCA_DIST_THRESH,
    sc_constraints: Any = (),
    sc_correction_steps: int = 0,
    sc_correction_tol: float = 5e-4,
    converge_max_iters: int = 300,
    converge_dt: float | None = None,
    converge_tol: float = 1e-3,
    global_ik_init: Any = None,
    global_ik_seed: int = 0,
) -> Any:
    """Lazily construct a stateful :class:`AccelSmoothRetargeter`."""
    cls = _get_phase2_solver_classes()["AccelSmoothRetargeter"]
    return cls(
        solver,
        preprocess,
        initial_q,
        steps_per_frame=steps_per_frame,
        sca_decay=sca_decay,
        sca_dist_thresh=sca_dist_thresh,
        sc_constraints=sc_constraints,
        sc_correction_steps=sc_correction_steps,
        sc_correction_tol=sc_correction_tol,
        converge_max_iters=converge_max_iters,
        converge_dt=converge_dt,
        converge_tol=converge_tol,
        global_ik_init=global_ik_init,
        global_ik_seed=global_ik_seed,
    )


def __getattr__(name: str) -> Any:
    if name in (
        "SmoothState",
        "SmoothSolverInfo",
        "AccelSmoothSolver",
        "MultiStepRetargeter",
        "AccelSmoothRetargeter",
    ):
        return _get_phase2_solver_classes()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
