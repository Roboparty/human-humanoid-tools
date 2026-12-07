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
    "ResolvedQPWeights",
    "SemanticBStepLimits",
    "compute_active_position_scale",
    "make_accel_smooth_retargeter",
    "make_accel_smooth_solver",
    "make_capped_gain_constraint",
    "make_multi_step_retargeter",
    "resolve_emr_qp_weights",
    "semantic_b_step_limits",
]

#: Reference RMS position weight corresponding to ``hhtools`` default ``robot.yaml`` weights.
REFERENCE_TASK_SCALE: float = 1.0
#: Default CBF gain * dt cap (below 1.0 to leave margin against rotational linearization curvature).
DEFAULT_CBF_GAIN_DT_CAP: float = 0.8
#: Default per-frame SCA activity decay at 30 Hz (fps-normalized via ``decay ** (30 * dt)``).
DEFAULT_SCA_DECAY: float = 0.85
#: Default self-collision proximity threshold (m) that activates SCA local-chain damping.
DEFAULT_SCA_DIST_THRESH: float = 0.015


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
    root_sm = (
        float(abs_root_smooth) if abs_root_smooth is not None else float(rel_root_smooth) * ratio2
    )
    sca_sm = float(abs_sca_smooth) if abs_sca_smooth is not None else float(rel_sca_smooth) * ratio2
    # Continuous-time variational scaling: integral lambda ||dv/dt||^2 dt = sum (lambda/dt)||dv||^2,
    # referenced to 30 Hz so rel_accel_smooth gives consistent physical jerk damping across fps.
    acc_sm = (
        float(abs_accel_smooth)
        if abs_accel_smooth is not None
        else float(rel_accel_smooth) * ratio2 * (safe_gain / 30.0)
    )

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


# ---------------------------------------------------------------------------
# Phase 2: Multi-step (Semantic B) and SCA-aware acceleration-smoothed solvers
# (lazily registered JAX / frax classes so Python 3.14 imports stay clean)
# ---------------------------------------------------------------------------

_PHASE2_SOLVER_CLASSES: dict[str, Any] | None = None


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
    from frax.ik import DiffIKSolver, Retargeter

    class SmoothState(NamedTuple):
        """Static-shape scan carry for :class:`AccelSmoothRetargeter` (device_vmap-safe)."""

        q: Any  # (nq,)
        qp_warm_start: tuple[Any, Any, Any]  # (x, y, z)
        v_prev: Any  # (K, nv) previous frame's per-substep velocities
        act: Any  # (nv,) per-DOF SCA decaying activity in [0, 1]

    class SmoothSolverInfo(NamedTuple):
        """Per-frame diagnostics (drop-in superset of ``frax.ik.solver.SolverInfo``)."""

        qp_iters: Any
        qp_converged: Any
        cost: Any
        max_slack: Any
        active_rows: Any
        nonfinite_fallback: Any

    def _zero_warm_start(solver: Any) -> tuple[Any, Any, Any]:
        return (
            jnp.zeros(solver.robot.nv, dtype=jnp.float64),
            jnp.zeros(solver.n_eq, dtype=jnp.float64),
            jnp.zeros(solver.n_ineq, dtype=jnp.float64),
        )

    def _strip_init_noslip(ref: Any) -> Any:
        if isinstance(ref, dict) and "contact_w" in ref:
            out = dict(ref)
            out["contact_w"] = jnp.zeros_like(jnp.asarray(ref["contact_w"], dtype=jnp.float64))
            return out
        return ref

    @jax.tree_util.register_static
    class AccelSmoothSolver(DiffIKSolver):
        """``DiffIKSolver`` subclass adding root-velocity & SCA local-chain acceleration terms.

        Overrides :meth:`_qp` cleanly (guarded by the Phase 0.5 ``DiffIKSolver._qp``
        golden contract): when ``ref`` contains ``"_w_acc"`` ``(nv,)`` and
        ``"_v_ref"`` ``(nv,)``, adds ``diag(_w_acc)`` to ``P`` and
        ``-_w_acc * _v_ref`` to ``c`` (exact for ``0.5 * sum_j w_acc[j] (v_j - v_ref_j)^2``).
        During frame-0 ``converge()`` (where ``_w_acc`` is absent), reduces
        bit-identically to :class:`frax.ik.DiffIKSolver`.

        Sanitizes non-finite QP inputs before calling ElastiQP so malformed
        frames never hang inside the QP loop and cleanly signal rollback.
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

        def _qp(self, q: Any, ref: Any):
            P, c, G, h, A, b, cost = super()._qp(q, ref)
            if isinstance(ref, dict) and "_w_acc" in ref and "_v_ref" in ref:
                w_acc = jnp.asarray(ref["_w_acc"], dtype=P.dtype)
                v_ref = jnp.asarray(ref["_v_ref"], dtype=c.dtype)
                P = P + jnp.diag(w_acc)
                c = c - w_acc * v_ref
            return P, c, G, h, A, b, cost

        def solve(self, q: Any, ref: Any, qp_warm_start: tuple[Any, Any, Any]):
            P, c, G, h, A, b, cost = self._qp(q, ref)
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

            result = elastiqp.jax.solve(
                P_safe,
                c_safe,
                G_safe,
                h_safe,
                penalty=self.penalty,
                A=A_safe,
                b=b_safe,
                eps_abs=self.solver_tol,
                warm_start=ws_in,
            )
            v = result.x
            sol_ok = qp_ok & jnp.all(jnp.isfinite(v))
            if self.n_ineq > 0:
                slack = jnp.maximum(G_safe @ v - h_safe, 0.0)
                max_slack = jnp.where(sol_ok, jnp.max(slack), jnp.asarray(0.0, dtype=v.dtype))
                active_rows = jnp.where(
                    sol_ok,
                    jnp.sum(result.z > 1e-6).astype(jnp.int32),
                    jnp.asarray(0, dtype=jnp.int32),
                )
            else:
                max_slack = jnp.asarray(0.0, dtype=v.dtype)
                active_rows = jnp.asarray(0, dtype=jnp.int32)
            v_out = jnp.where(sol_ok, v, jnp.zeros_like(v))
            ws_out = jax.tree.map(
                lambda a, z: jnp.where(sol_ok, a, z),
                (result.x, result.y, result.z),
                zero_ws,
            )
            info = SmoothSolverInfo(
                qp_iters=result.iters,
                qp_converged=result.converged & sol_ok,
                cost=jnp.where(sol_ok, cost, jnp.asarray(jnp.inf, dtype=v.dtype)),
                max_slack=max_slack,
                active_rows=active_rows,
                nonfinite_fallback=jnp.where(
                    sol_ok, jnp.asarray(0, dtype=jnp.int32), jnp.asarray(1, dtype=jnp.int32)
                ),
            )
            return v_out, ws_out, info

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
            converge_max_iters: int = 300,
            converge_dt: float | None = None,
            converge_tol: float = 1e-3,
            global_ik_init: Any = None,
            global_ik_seed: int = 0,
        ) -> None:
            k = int(steps_per_frame)
            if k < 1:
                raise ValueError(f"steps_per_frame must be >= 1, got {steps_per_frame!r}")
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

        def init(self, frame: Any):
            q_def = jnp.asarray(self.solver.robot.default_configuration, dtype=jnp.float64)
            q_guess = jnp.asarray(self.initial_q(frame), dtype=jnp.float64)
            q_safe = jnp.where(jnp.all(jnp.isfinite(q_guess)), q_guess, q_def)
            ref = _strip_init_noslip(self.preprocess(frame))
            if self.global_ik_init is not None:
                key = jax.random.key(self.global_ik_seed)
                q_gik = self.global_ik_init.solve(q_safe, ref, key).q
                q_safe = jnp.where(jnp.all(jnp.isfinite(q_gik)), q_gik, q_safe)
            state, iters = self.solver.converge(
                self.solver.init(q_safe),
                ref,
                self.converge_max_iters,
                self.converge_dt,
                self.converge_tol,
            )
            ok = jnp.all(jnp.isfinite(state.q))
            q_out = jnp.where(ok, state.q, q_safe)
            ws_out = jax.tree.map(
                lambda a, z: jnp.where(ok, a, z),
                state.qp_warm_start,
                _zero_warm_start(self.solver),
            )
            return type(state)(q=q_out, qp_warm_start=ws_out), iters

        def step(self, state: Any, frame: Any, dt: float):
            ref = self.preprocess(frame)
            q_cur = state.q
            ws_cur = state.qp_warm_start
            zero_ws = _zero_warm_start(self.solver)

            max_iters = jnp.asarray(0, dtype=jnp.int32)
            all_conv = jnp.asarray(True)
            last_cost = jnp.asarray(0.0, dtype=jnp.float64)
            max_slack = jnp.asarray(0.0, dtype=jnp.float64)
            last_active = jnp.asarray(0, dtype=jnp.int32)
            any_fb = jnp.asarray(0, dtype=jnp.int32)

            for _ in range(self.steps_per_frame):
                v_k, ws_k, info_k = self.solver.solve(q_cur, ref, ws_cur)
                fb_solve = getattr(info_k, "nonfinite_fallback", jnp.asarray(0, dtype=jnp.int32))
                q_next = self.solver.robot.integrate(q_cur, v_k, dt)
                step_ok = (
                    (fb_solve == 0) & jnp.all(jnp.isfinite(v_k)) & jnp.all(jnp.isfinite(q_next))
                )
                q_cur = jnp.where(step_ok, q_next, q_cur)
                ws_cur = jax.tree.map(lambda a, z, ok=step_ok: jnp.where(ok, a, z), ws_k, zero_ws)
                max_iters = jnp.maximum(max_iters, jnp.asarray(info_k.qp_iters, dtype=jnp.int32))
                all_conv = all_conv & jnp.asarray(info_k.qp_converged, dtype=jnp.bool_) & step_ok
                last_cost = jnp.asarray(info_k.cost, dtype=jnp.float64)
                slack_k = getattr(info_k, "max_slack", jnp.asarray(0.0, dtype=jnp.float64))
                max_slack = jnp.maximum(max_slack, jnp.asarray(slack_k, dtype=jnp.float64))
                last_active = jnp.asarray(
                    getattr(
                        info_k,
                        "active_rows",
                        jnp.sum(ws_cur[2] > 1e-6).astype(jnp.int32),
                    ),
                    dtype=jnp.int32,
                )
                any_fb = jnp.maximum(
                    any_fb,
                    jnp.where(
                        step_ok, jnp.asarray(0, dtype=jnp.int32), jnp.asarray(1, dtype=jnp.int32)
                    ),
                )

            agg = SmoothSolverInfo(
                qp_iters=max_iters,
                qp_converged=all_conv,
                cost=last_cost,
                max_slack=max_slack,
                active_rows=last_active,
                nonfinite_fallback=any_fb,
            )
            return type(state)(q=q_cur, qp_warm_start=ws_cur), agg

    @jax.tree_util.register_static
    class AccelSmoothRetargeter(Retargeter):
        """Stateful multi-step retargeter with root-vel reference & SCA local damping.

        Carries static-shape :class:`SmoothState` ``(q, qp_warm_start, v_prev, act)``
        through ``lax.scan`` (fully compatible with ``frax.ik.OfflineRetargeter``'s
        ``device_vmap``):

        * Substep ``k = 0`` tracks ``ref["root_vel_ref"]`` (or ``v_prev[0, :3]``) on
          floating-base translation; substeps ``k >= 1`` track ``0`` (pure correction,
          Invariant 3).
        * Actuated DOFs receive local acceleration damping
          ``accel_weight + sca_smooth_weight * act`` against ``v_prev[k]``, where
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

        def init(self, frame: Any) -> tuple[SmoothState, Any]:
            robot = self.solver.robot
            q_def = jnp.asarray(robot.default_configuration, dtype=jnp.float64)
            q_guess = jnp.asarray(self.initial_q(frame), dtype=jnp.float64)
            q_safe = jnp.where(jnp.all(jnp.isfinite(q_guess)), q_guess, q_def)
            ref = _strip_init_noslip(self.preprocess(frame))
            if self.global_ik_init is not None:
                key = jax.random.key(self.global_ik_seed)
                q_gik = self.global_ik_init.solve(q_safe, ref, key).q
                q_safe = jnp.where(jnp.all(jnp.isfinite(q_gik)), q_gik, q_safe)
            base_state, iters = self.solver.converge(
                self.solver.init(q_safe),
                ref,
                self.converge_max_iters,
                self.converge_dt,
                self.converge_tol,
            )
            ok = jnp.all(jnp.isfinite(base_state.q))
            q_out = jnp.where(ok, base_state.q, q_safe)
            ws_out = jax.tree.map(
                lambda a, z: jnp.where(ok, a, z),
                base_state.qp_warm_start,
                _zero_warm_start(self.solver),
            )
            v_prev = jnp.zeros((self.steps_per_frame, robot.nv), dtype=jnp.float64)
            act = jnp.zeros((robot.nv,), dtype=jnp.float64)
            return SmoothState(q=q_out, qp_warm_start=ws_out, v_prev=v_prev, act=act), iters

        def _sca_trigger(self, q: Any, ref: Any, ws: tuple[Any, Any, Any]) -> Any:
            robot = self.solver.robot
            nv = int(robot.nv)
            nv_f = int(robot.nv_floating)
            trig = jnp.zeros((nv,), dtype=jnp.bool_)
            if self.sc_constraints:
                joint_tfs = robot.joint_to_world_transforms(q)
                for c in self.sc_constraints:
                    trig = trig | jnp.asarray(
                        c.active_dof_mask(joint_tfs, self.sca_dist_thresh), dtype=jnp.bool_
                    )
            if self._legacy_sc_slices:
                z_dual = ws[2]
                for s0, s1, c in self._legacy_sc_slices:
                    g_sc, h_sc = c.rows(q, ref)
                    active_row = (z_dual[s0:s1] > 1e-6) | (
                        h_sc <= float(getattr(c, "gain", 1.0)) * self.sca_dist_thresh
                    )
                    trig = trig | jnp.any(active_row[:, None] & (jnp.abs(g_sc) > 1e-9), axis=0)
            return trig.at[:nv_f].set(False)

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

            has_root_vel_ref = isinstance(ref_base, dict) and "root_vel_ref" in ref_base
            root_vel_0 = (
                jnp.asarray(ref_base["root_vel_ref"], dtype=jnp.float64)
                if has_root_vel_ref
                else state.v_prev[0, :3]
            )
            root_vel_0 = jnp.where(jnp.all(jnp.isfinite(root_vel_0)), root_vel_0, jnp.zeros(3))
            act_dof_w = self.solver.accel_weight + self.solver.sca_smooth_weight * state.act[nv_f:]

            w_acc_base = jnp.zeros((nv,), dtype=jnp.float64)
            w_acc_base = w_acc_base.at[:3].set(self.solver.root_smooth_weight)
            w_acc_base = w_acc_base.at[nv_f:].set(act_dof_w)

            v_new = jnp.zeros((self.steps_per_frame, nv), dtype=jnp.float64)
            max_iters = jnp.asarray(0, dtype=jnp.int32)
            all_conv = jnp.asarray(True)
            last_cost = jnp.asarray(0.0, dtype=jnp.float64)
            max_slack = jnp.asarray(0.0, dtype=jnp.float64)
            last_active = jnp.asarray(0, dtype=jnp.int32)
            any_fb = jnp.asarray(0, dtype=jnp.int32)

            for k in range(self.steps_per_frame):
                v_ref = jnp.zeros((nv,), dtype=jnp.float64)
                if k == 0:
                    v_ref = v_ref.at[:3].set(root_vel_0)
                v_ref = v_ref.at[nv_f:].set(state.v_prev[k, nv_f:])
                ref_k = (
                    {**ref_base, "_w_acc": w_acc_base, "_v_ref": v_ref}
                    if isinstance(ref_base, dict)
                    else {"_raw": ref_base, "_w_acc": w_acc_base, "_v_ref": v_ref}
                )
                v_k, ws_k, info_k = self.solver.solve(q_cur, ref_k, ws_cur)
                fb_solve = getattr(info_k, "nonfinite_fallback", jnp.asarray(0, dtype=jnp.int32))
                q_next = robot.integrate(q_cur, v_k, dt)
                step_ok = (
                    (fb_solve == 0) & jnp.all(jnp.isfinite(v_k)) & jnp.all(jnp.isfinite(q_next))
                )
                q_cur = jnp.where(step_ok, q_next, q_cur)
                ws_cur = jax.tree.map(lambda a, z, ok=step_ok: jnp.where(ok, a, z), ws_k, zero_ws)
                v_safe = jnp.where(step_ok, v_k, jnp.zeros_like(v_k))
                v_new = v_new.at[k].set(v_safe)

                max_iters = jnp.maximum(max_iters, jnp.asarray(info_k.qp_iters, dtype=jnp.int32))
                all_conv = all_conv & jnp.asarray(info_k.qp_converged, dtype=jnp.bool_) & step_ok
                last_cost = jnp.asarray(info_k.cost, dtype=jnp.float64)
                slack_k = getattr(info_k, "max_slack", jnp.asarray(0.0, dtype=jnp.float64))
                max_slack = jnp.maximum(max_slack, jnp.asarray(slack_k, dtype=jnp.float64))
                last_active = jnp.asarray(
                    getattr(info_k, "active_rows", jnp.sum(ws_cur[2] > 1e-6).astype(jnp.int32)),
                    dtype=jnp.int32,
                )
                any_fb = jnp.maximum(
                    any_fb,
                    jnp.where(
                        step_ok,
                        jnp.asarray(0, dtype=jnp.int32),
                        jnp.asarray(1, dtype=jnp.int32),
                    ),
                )

            # Update per-DOF SCA activity once per frame with fps-invariant decay.
            if self.solver.sca_smooth_weight > 0.0:
                trig = self._sca_trigger(q_cur, ref_base, ws_cur)
                decay = (
                    jnp.asarray(self.sca_decay, dtype=jnp.float64) ** (30.0 * jnp.maximum(dt, 0.0))
                    if self.sca_decay > 0.0
                    else jnp.asarray(0.0, dtype=jnp.float64)
                )
                act_next = jnp.maximum(trig.astype(jnp.float64), decay * state.act)
                act_next = act_next.at[:nv_f].set(0.0)
            else:
                act_next = jnp.zeros_like(state.act)

            next_state = SmoothState(
                q=q_cur,
                qp_warm_start=ws_cur,
                v_prev=v_new,
                act=act_next,
            )
            agg = SmoothSolverInfo(
                qp_iters=max_iters,
                qp_converged=all_conv,
                cost=last_cost,
                max_slack=max_slack,
                active_rows=last_active,
                nonfinite_fallback=any_fb,
            )
            return next_state, agg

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
    )


def make_multi_step_retargeter(
    solver: Any,
    preprocess: Any,
    initial_q: Any,
    *,
    steps_per_frame: int = 2,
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
