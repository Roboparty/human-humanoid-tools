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
    "REFERENCE_TASK_SCALE",
    "ResolvedQPWeights",
    "SemanticBStepLimits",
    "compute_active_position_scale",
    "make_capped_gain_constraint",
    "resolve_emr_qp_weights",
    "semantic_b_step_limits",
]

#: Reference RMS position weight corresponding to ``hhtools`` default ``robot.yaml`` weights.
REFERENCE_TASK_SCALE: float = 1.0
#: Default CBF gain * dt cap (below 1.0 to leave margin against rotational linearization curvature).
DEFAULT_CBF_GAIN_DT_CAP: float = 0.8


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
    abs_regularization: float | None = None,
    abs_damping: float | None = None,
    abs_penalty: float | None = None,
    abs_no_slip: float | None = None,
    abs_plant: float | None = None,
    abs_root_smooth: float | None = None,
    abs_sca_smooth: float | None = None,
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
    root_sm = (
        float(abs_root_smooth)
        if abs_root_smooth is not None
        else float(rel_root_smooth) * ratio2
    )
    sca_sm = (
        float(abs_sca_smooth) if abs_sca_smooth is not None else float(rel_sca_smooth) * ratio2
    )

    for name, val in (
        ("regularization", reg),
        ("damping", damp),
        ("penalty", pen),
        ("no_slip_weight", no_slip),
        ("plant_weight", plant),
        ("root_smooth_weight", root_sm),
        ("sca_smooth_weight", sca_sm),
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

        def rows(self, q: Any, ref: Any):
            g, h = self.inner.rows(q, ref)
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
