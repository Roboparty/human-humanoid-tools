"""FRAX differential-IK retarget backend.

Same front and back halves as the Newton backend (:mod:`hhtools.retarget.ik_pipeline`):
scaled, floor-referenced IK targets go in; clamped, heading-aligned,
grounded ``joint_q`` comes out.  Only the solve differs:

* **Newton** runs ``ik_iterations`` Levenberg-Marquardt iterations per frame
  with soft joint-limit and ground penalties (Warp, float32).
* **FRAX** converges once on the first frame, then takes one differential-IK
  QP step per frame (frax + ElastiQP, JAX, float64).  Joint limits, the floor
  and (optionally) self-collision are inequality constraints, relaxed only
  when no feasible step exists.  A whole clip is one compiled ``lax.scan``,
  and batches spread clips over the CPU cores.

Objectives mirror Newton's: per-link position and rotation targets with the
same weights (including the position-only, GLB-chest and hands-on-ground
rules) and the same pull-to-midpoint joint filter.
"""

from __future__ import annotations

import hashlib
import logging
import math
import os
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from hhtools.retarget.frax_backend._jax_env import configure_jax, import_frax

frax = import_frax()

import jax  # noqa: E402  (configured by import_frax)
import jax.numpy as jnp  # noqa: E402
from frax.ik import (  # noqa: E402
    DEFAULT_PENALTY,
    DiffIKSolver,
    FloorConstraint,
    FrameTask,
    GlobalIKSolver,
    InequalityConstraint,
    JointLimits,
    OfflineRetargeter,
    Retargeter,
    SelfCollisionConstraint,
    Task,
)
from frax.utils.rotation_utils import rmat_to_quat_wxyz  # noqa: E402
from frax.utils.spatial_utils import offset_transforms_and_jacobians  # noqa: E402

from hhtools.core.motion import Motion  # noqa: E402
from hhtools.retarget.frax_backend import motion_has_scene  # noqa: E402
from hhtools.retarget.frax_backend.arms import (  # noqa: E402
    apply_bone_arm_rotations,
    shoulder_alias_collision_sides,
)
from hhtools.retarget.frax_backend.block_programs import (  # noqa: E402
    MAP_RESERVE,
    ProgramCache,
    RowProgram,
    map_count,
    map_limit,
)
from hhtools.retarget.frax_backend.collision import (  # noqa: E402
    CollisionSpec,
    collision_spec_for_robot,
)
from hhtools.retarget.frax_backend.config import FraxConfig, frax_config_for_preset  # noqa: E402
from hhtools.retarget.frax_backend.constraints import (  # noqa: E402
    CapsuleSelfCollision,
    LinkPairSelfCollision,
    LinkPointFloorConstraint,
    PointFloorConstraint,
    compute_capsule_zero_pose_margins,
)
from hhtools.retarget.frax_backend.model import FraxRobotModel, build_frax_robot_model  # noqa: E402
from hhtools.retarget.frax_backend.policies import (  # noqa: E402
    PreprocessPolicy,
    postprocess_policy_for_profile,
    preprocess_policy_for_profile,
)
from hhtools.retarget.frax_backend.proxies import (  # noqa: E402
    CapsuleSpec,
    RobotGeometryProxies,
    build_robot_geometry_proxies,
)
from hhtools.retarget.frax_backend.solvers import (  # noqa: E402
    ResolvedQPWeights,
    compute_active_position_scale,
    fps_gain_policy,
    fps_scale_smoothing_weights,
    make_accel_smooth_retargeter,
    make_accel_smooth_solver,
    make_capped_gain_constraint,
    make_multi_step_retargeter,
    resolve_emr_qp_weights,
    semantic_b_step_limits,
)
from hhtools.retarget.frax_backend.stance import (  # noqa: E402
    SUPPORT_SWING,
    build_foot_contact_plan,
    contact_weights,
    detect_foot_contact_modes,
    estimate_robot_hip_leg_reach,
    estimate_robot_max_leg_reach,
    extract_source_foot_positions,
    lock_stance_targets,
    make_no_slip_task,
    pushoff_speed_gate,
    r2r_floor_samples,
)
from hhtools.retarget.ik_mapping import IKMapping, IKMappingEntry, resolve_ik_map  # noqa: E402
from hhtools.retarget.ik_pipeline import (  # noqa: E402
    IKPipelineBase,
    PipelineConfig,
    PreparedIKTargets,
)
from hhtools.retarget.newton_basic.config import FeetStabilizerConfig, ScalerConfig  # noqa: E402
from hhtools.retarget.retarget_result import RetargetedMotion  # noqa: E402
from hhtools.robot.loader import URDFRobotModel  # noqa: E402

_log = logging.getLogger(__name__)

__all__ = ["FraxPipeline"]

#: Pelvis position weight while the hands carry the body (Newton's value).
_HIPS_REDUCED_WEIGHT = 3.0
#: Newton's position-only rule: the pelvis keeps at least this rotation weight.
_POSITION_ONLY_PELVIS_ROT_WEIGHT = 5.0
#: Floor rows kept per step (the lowest spheres).
_FLOOR_MAX_ROWS = 32
#: Reference active position-weight RMS matching standard hhtools ``robot.yaml`` weights
#: (rp1=2.87, h2=2.71) so ``scale_normalize_weights=True`` preserves calibrated weight scales
#: while guaranteeing exact invariance when all task weights are multiplied by ``alpha``.
_HHTOOLS_REFERENCE_TASK_SCALE = 2.8


def _root_speed_directions() -> NDArray:
    """The 26 unit vectors towards the faces, edges and corners of a cube."""
    grid = np.array(
        [(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if x or y or z],
        dtype=float,
    )
    return grid / np.linalg.norm(grid, axis=1, keepdims=True)


#: ``{w : n_k . w <= 1}`` over :func:`_root_speed_directions` reaches at most
#: this far from the origin (its inradius is 1).
_ROOT_SPEED_POLYTOPE_RADIUS = 1.1281


# ---------------------------------------------------------------------------
# Tasks
# ---------------------------------------------------------------------------


def _liftoff_xy_reference(
    pos: NDArray,
    modes: NDArray,
    ankle_cols: tuple[int | None, int | None],
    fps: float,
    steps: int,
    weight: float,
) -> NDArray[np.float64]:
    """Return (vx, vy, relative cost) on real frames of each new swing.

    Use the target displacement, not the previous solve velocity. Each
    relinearization integrates for a full frame, so split the displacement.
    No synthetic transition at a clip boundary or during heel/toe rolling.
    """
    out = np.zeros(pos.shape, dtype=np.float64)
    t = np.arange(len(pos))
    duration = max(1, round(0.1 * fps))
    # Match the position task's capped gain above its reference frame rate.
    # This is a squared residual coefficient, not a velocity multiplier.
    gain = fps_gain_policy(fps, profile="emr").tracking_gain
    weight *= (gain / fps) ** 2
    for side, col in enumerate(ankle_cols):
        if col is None:
            continue
        swing = modes[:, side] == SUPPORT_SWING
        last_stance = np.maximum.accumulate(np.where(swing, -1, t))
        age = t - last_stance - 1
        idx = np.flatnonzero(swing & (last_stance >= 0) & (age < duration))
        out[idx, col, :2] = (pos[idx, col, :2] - pos[idx - 1, col, :2]) * (fps / steps)
        out[idx, col, 2] = 0.5 * weight * (1.0 + np.cos(np.pi * age[idx] / duration))
    return out


@jax.tree_util.register_static
class _WeightedFrameTask(FrameTask):
    """Position-only or rotation-only :class:`FrameTask` with per-step weights.

    Weights come from ``ref[w_key]`` (one per frame), so motion-specific
    weighting (position-only sources, GLB chest, hands on the ground) changes
    no compiled code.
    """

    def __init__(self, robot, joints, *, gain: float, offsets, pos_key, rot_key, w_key: str):
        super().__init__(
            robot,
            joints,
            gain_pos=gain,
            gain_rot=gain,
            weight_pos=1.0,
            weight_rot=1.0,
            pos_key=pos_key,
            rot_key=rot_key,
            offsets=offsets,
        )
        assert (pos_key is None) != (rot_key is None)
        self.w_key = w_key

    def linearize_with_fk(self, tfs, jv, jw, ref):
        tfs_j = tfs[self.joints]
        jv_j = jv[self.joints]
        jw_j = jw[self.joints]
        if self.offsets is not None:
            tfs_j, jv_j, jw_j = offset_transforms_and_jacobians(tfs_j, jv_j, jw_j, self.offsets)
        J, v_des, _ = self._pose_rows(tfs_j, jnp.concatenate([jv_j, jw_j], axis=1), ref)
        if self.w_key == "w_pos" and "liftoff_xy" in ref:
            # Complete the square in w²[(Jv-u)² + r(Jv-v_target)²].
            # Preserve the position cost and the QP size. No floor anchor.
            extra = ref["liftoff_xy"]
            ratio = extra[:, 2:]
            base = v_des.reshape(-1, 3)
            xy = (base[:, :2] + ratio * extra[:, :2]) / (1.0 + ratio)
            w = ref[self.w_key][:, None]
            w_xy = jnp.repeat(w * jnp.sqrt(1.0 + ratio), 2, axis=1)
            velocity = jnp.concatenate([xy, base[:, 2:]], axis=1)
            return J, velocity.ravel(), jnp.concatenate([w_xy, w], axis=1).ravel()
        return J, v_des, jnp.repeat(ref[self.w_key], 3)

    def linearize(self, q, ref):
        tfs = self.robot.joint_to_world_transforms(q)
        jv, jw = self.robot._joint_jacobians(tfs)
        return self.linearize_with_fk(tfs, jv, jw, ref)


@jax.tree_util.register_static
class _SmoothJointFilterTask(Task):
    """Newton's ``IKSmoothJointFilter``: pull joints towards mid-range near their limits.

    Same residual ``(q - c) * s(q - c)`` and the same simplified identity
    Jacobian, so a full step at ``gain = 1 / dt`` matches one Gauss-Newton
    step of the Newton objective.
    """

    def __init__(self, robot, lower, upper, mask, weight: float, gain: float):
        self.robot = robot
        lower = np.asarray(lower, dtype=float)
        upper = np.asarray(upper, dtype=float)
        mask = np.asarray(mask, dtype=float)
        keep = np.flatnonzero((mask > 0) & np.isfinite(lower) & np.isfinite(upper))
        self.idxs = robot.nv_floating + keep
        self.q_idxs = robot.nq_floating + keep
        self.J = np.eye(robot.nv)[self.idxs]
        self.centre = 0.5 * (lower[keep] + upper[keep])
        self.lo = lower[keep] + 1.02 - self.centre
        self.hi = upper[keep] - 1.02 - self.centre
        self.weight = float(weight) * mask[keep]
        self.gain = float(gain)
        self.num_rows = len(keep)

    def linearize(self, q, ref):
        x = q[self.q_idxs] - self.centre
        inside = (self.lo < x) & (x <= self.hi)
        diff = jnp.maximum(jnp.where(x <= self.lo, self.lo - x, x - self.hi), 0.0)
        s = jnp.where(inside, 0.0, 1.0 - jnp.exp(-(diff**6.5)))
        return self.J, -self.gain * x * s, self.weight


@jax.tree_util.register_static
class _RootAngularSpeedLimit(InequalityConstraint):
    """Keep the floating base's angular speed under ``ref[cap_key]`` (rad/s).

    The shared finalizer caps the root's rotation per frame (see
    :meth:`IKPipelineBase._root_angular_speed_caps`).  A linear QP cannot
    bound a norm, so the ball is replaced by the 26-sided polytope
    ``n_k . w <= cap / R``, which lies inside it: the root then never turns
    faster than the finalizer allows, and at worst 11% slower.
    """

    def __init__(
        self,
        robot,
        gain: float,
        cap_key: str = "root_cap",
        penalty: float = DEFAULT_PENALTY,
        steps_per_frame: int = 1,
    ):
        self.robot = robot
        directions = _root_speed_directions()
        self.G = np.zeros((len(directions), robot.nv))
        self.G[:, 3:6] = directions  # frax floating-base velocity: (linear, angular)
        self.num_rows = len(directions)
        self.cap_key = cap_key
        self.penalty = float(penalty)
        # Semantic B: divide per-frame cap across K re-linearized substeps.
        self.steps_per_frame = max(1, int(steps_per_frame))
        # Not used by ``rows``: frax reads every term's gain to size the
        # first-frame convergence step.
        self.gain = float(gain)

    def rows(self, q, ref):
        cap = ref[self.cap_key] / (_ROOT_SPEED_POLYTOPE_RADIUS * float(self.steps_per_frame))
        return self.G, jnp.full((self.num_rows,), cap)


# ---------------------------------------------------------------------------
# Caches (process-wide: compiled solvers outlive pipeline instances)
# ---------------------------------------------------------------------------

# Keys are content-based (URDF bytes, DOF order, collision model, options), so
# Agent jobs that materialize the same robot into fresh temporary folders reuse
# one model and solver.  Both caches are LRU-bounded.
_CACHE_LOCK = threading.RLock()
_MODEL_CACHE: OrderedDict[tuple, FraxRobotModel] = OrderedDict()
_SOLVER_CACHE: OrderedDict[tuple, _Solver] = OrderedDict()
_MAX_CACHED_MODELS = 8
_MAX_CACHED_SOLVERS = 16
_MAX_COMPILED_PER_SOLVER = 8
_TAPE_POOL_LOCK = threading.Lock()
_TAPE_POOL: ThreadPoolExecutor | None = None
_TAPE_POOL_WORKERS: int = 0


def _tape_worker_limit() -> int:
    """Upper bound on packed-tape worker lanes, respecting ``HHTOOLS_FRAX_CPU_DEVICES``."""
    raw = os.environ.get("HHTOOLS_FRAX_CPU_DEVICES", "").strip()
    cap = os.cpu_count() or 1
    if raw:
        try:
            cap = min(cap, max(1, int(raw)))
        except ValueError:
            pass
    try:
        cap = min(cap, max(1, len(jax.devices())))
    except Exception:  # noqa: BLE001
        pass
    return max(1, min(cap, 8))


def _shared_tape_executor(workers: int) -> ThreadPoolExecutor:
    """Process-wide bounded thread pool preventing CPU oversubscription across batches."""
    global _TAPE_POOL, _TAPE_POOL_WORKERS  # noqa: PLW0603
    target = max(1, int(workers))
    with _TAPE_POOL_LOCK:
        if _TAPE_POOL is None or target > _TAPE_POOL_WORKERS:
            old = _TAPE_POOL
            _TAPE_POOL = ThreadPoolExecutor(max_workers=target, thread_name_prefix="frax-tape")
            _TAPE_POOL_WORKERS = target
            if old is not None:
                old.shutdown(wait=False)
        return _TAPE_POOL


def _release_evicted_executables() -> None:
    """Release JAX internal weakref/staging cache references to evicted executables.

    Dropping a ``Compiled`` object from our LRU dict does not free the underlying
    XLA ``LoadedExecutable`` while JAX's internal ``pxla`` cache still holds a
    reference.  Clearing JAX's caches frees evicted executables immediately while
    keeping every ``Compiled`` object still referenced by our dicts usable.
    """
    jax.clear_caches()


class _BoundedExecutableDict(OrderedDict):
    """LRU-bounded dict that enforces count & Linux map-budget eviction on insert."""

    def __init__(self, limit_fn: Callable[[], int]) -> None:
        super().__init__()
        self._limit_fn = limit_fn
        limit = map_limit()
        raw_limit = limit if limit is not None else 65_530
        self._map_budget = max(raw_limit - MAP_RESERVE, min(MAP_RESERVE, raw_limit // 2))

    def __getitem__(self, key):
        val = super().__getitem__(key)
        self.move_to_end(key)
        return val

    def __setitem__(self, key, value) -> None:
        super().__setitem__(key, value)
        self.move_to_end(key)
        self.trim()

    def trim(self) -> None:
        import gc

        limit = max(1, int(self._limit_fn()))
        evicted = False
        while len(self) > limit:
            self.popitem(last=False)
            evicted = True
        mc = map_count()
        if mc is not None and mc >= self._map_budget and len(self) > 2:
            n_drop = min(max(len(self) // 3, 1), len(self) - 2)
            for _ in range(n_drop):
                self.popitem(last=False)
                evicted = True
        if evicted:
            _release_evicted_executables()
            gc.collect()


def _file_digest(path: Path | None) -> str:
    if path is None:
        return ""
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()
    except OSError:
        return ""


def _apply_yaml_proxy_overrides(
    proxies: RobotGeometryProxies,
    spec: CollisionSpec | None,
) -> RobotGeometryProxies:
    """Apply optional user ``frax_collision.yaml`` floor_points/capsules/exclude_pairs overrides."""
    if spec is None or not (spec.floor_points or spec.capsules or spec.exclude_pairs):
        return proxies
    foot_pts = dict(proxies.foot_floor_points)
    body_pts = dict(proxies.body_floor_points)
    foot_set = set(proxies.foot_links) | set(spec.sole_links)
    for link, pts in spec.floor_points.items():
        arr = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
        if link in foot_set:
            foot_pts[link] = arr
            body_pts.pop(link, None)
        else:
            body_pts[link] = arr
    orig_cap_links = set(proxies.capsules)
    capsules = dict(proxies.capsules)
    for link, caps in spec.capsules.items():
        capsules[link] = tuple(CapsuleSpec(p0=p0, p1=p1, radius=r) for p0, p1, r in caps)
    excluded = {(a, b) if a < b else (b, a) for a, b in proxies.exclude_pairs} | {
        (a, b) if a < b else (b, a) for a, b in spec.exclude_pairs
    }
    base_pairs = {
        (a, b) if a < b else (b, a)
        for a, b in proxies.capsule_pairs
        if a in capsules and b in capsules
    }
    new_cap_links = set(capsules) - orig_cap_links
    if new_cap_links:
        if spec.self_collision_pairs:
            for a, b in spec.self_collision_pairs:
                if (
                    a != b
                    and a in capsules
                    and b in capsules
                    and (a in new_cap_links or b in new_cap_links)
                ):
                    base_pairs.add((a, b) if a < b else (b, a))
        else:
            all_cap_links = sorted(capsules)
            for nl in sorted(new_cap_links):
                for other in all_cap_links:
                    if other != nl:
                        base_pairs.add((nl, other) if nl < other else (other, nl))
    kept = tuple(sorted(p for p in base_pairs if p not in excluded))
    override_sig = hashlib.sha256(repr(spec.signature()).encode("utf-8")).hexdigest()[:12]
    return RobotGeometryProxies(
        robot_name=proxies.robot_name,
        content_hash=f"{proxies.content_hash}-{override_sig}",
        foot_links=tuple(sorted(foot_pts)),
        foot_floor_points=foot_pts,
        body_floor_points=body_pts,
        capsules=capsules,
        capsule_pairs=kept,
        exclude_pairs=tuple(sorted(excluded)),
        meta={**proxies.meta, "yaml_overrides": True},
    )


def _needs_proxies(config: FraxConfig) -> bool:
    return (
        (config.floor and config.floor_mode == "points")
        or (config.self_collision and config.self_collision_mode == "capsules")
        or bool(config.stance_contact)
    )


def _frax_model_for(
    robot: URDFRobotModel,
    config: FraxConfig,
    *,
    active_hand_sides: frozenset[str] | set[str] | tuple[str, ...] | None = None,
) -> FraxRobotModel:
    """Build (or reuse) the frax model, with collision spheres and/or EMR proxies.

    The key covers everything the model depends on: the URDF content, the
    exported DOF order (``dof_to_frax``), the collision model, and any
    content-addressed EMR geometry proxies.

    When ``active_hand_sides`` is provided, only finger descendants and moving joints
    for those sides are excluded/locked so skipped hands retain full collision geometry.
    """
    preset = robot.preset
    excl_hand_links: frozenset[str] = frozenset()
    hand_joint_names: frozenset[str] = frozenset()
    if config.hand_retarget_mode != "off":
        side_set = None if active_hand_sides is None else frozenset(active_hand_sides)
        if side_set is None or len(side_set) > 0:
            from hhtools.retarget.dexterous.model import discover_robot_hands, hand_descendant_links

            hand_specs = discover_robot_hands(robot)
            if hand_specs:
                matched = (
                    hand_specs
                    if side_set is None
                    else {s: sp for s, sp in hand_specs.items() if s in side_set}
                )
                if matched:
                    excl_hand_links = frozenset(
                        hand_descendant_links(robot, sides=frozenset(matched.keys()))
                    )
                    hand_joint_names = frozenset(
                        j for sp in matched.values() for j in sp.moving_joints
                    )

    spec = (
        collision_spec_for_robot(robot, exclude_links=excl_hand_links or None)
        if (config.floor or config.self_collision)
        else None
    )
    proxies: RobotGeometryProxies | None = None
    if _needs_proxies(config):
        proxies = _apply_yaml_proxy_overrides(
            build_robot_geometry_proxies(robot, exclude_links=excl_hand_links or None), spec
        )
    key: tuple[Any, ...] = (
        _file_digest(preset.urdf_path),
        tuple(robot.dof_names()),
        None if spec is None else (spec.source, spec.signature()),
        None if proxies is None else proxies.signature(),
    )
    if hand_joint_names:
        key = (*key, tuple(sorted(hand_joint_names)))
    with _CACHE_LOCK:
        model = _MODEL_CACHE.get(key)
        if model is not None:
            _MODEL_CACHE.move_to_end(key)
            return model
        model = build_frax_robot_model(
            robot,
            collision=spec,
            proxies=proxies,
            hand_joint_names=hand_joint_names or None,
        )
        model.cache_key = key
        _MODEL_CACHE[key] = model
        while len(_MODEL_CACHE) > _MAX_CACHED_MODELS:
            _MODEL_CACHE.popitem(last=False)
    return model


@dataclass
class _Solver:
    """A configured frax retargeter for one (robot, ik_map, config, frame rate)."""

    model: FraxRobotModel
    retargeter: Retargeter
    dt: float
    num_entries: int
    pelvis_index: int | None
    constraints: tuple[str, ...]
    single: Callable[..., Any]
    overflow_constraints: tuple[Any, ...] = ()
    resolved_qp_weights: ResolvedQPWeights | None = None
    has_no_slip_task: bool = False
    contact_mode: str = "off"
    has_rich_diagnostics: bool = False
    use_packed_tape: bool = False
    steps_per_frame: int = 1
    compiled: ProgramCache = field(
        default_factory=lambda: ProgramCache(max_droppable=_MAX_COMPILED_PER_SOLVER)
    )
    compile_seconds: float = 0.0
    offline: OfflineRetargeter | None = None
    offline_diag_compiled: ProgramCache = field(
        default_factory=lambda: ProgramCache(max_droppable=_MAX_COMPILED_PER_SOLVER)
    )
    offline_diag_fn: Callable[..., Any] | None = None
    offline_diag_devices: tuple[Any, ...] = ()
    tape_init_compiled: ProgramCache = field(
        default_factory=lambda: ProgramCache(max_droppable=_MAX_COMPILED_PER_SOLVER)
    )
    tape_block_compiled: ProgramCache = field(
        default_factory=lambda: ProgramCache(max_droppable=_MAX_COMPILED_PER_SOLVER)
    )
    tape_state_avals: dict[Any, Any] = field(default_factory=dict)
    tape_compile_count: int = 0
    overflow_prog: RowProgram | None = None
    lock: threading.Lock = field(default_factory=threading.Lock)
    offline_lock: threading.Lock = field(default_factory=threading.Lock)

    def compiled_for(self, frames: dict[str, NDArray]) -> tuple[Any, float]:
        """Compiled single-clip solve for these array shapes, and its compile time (0 if cached)."""
        leaves, tree = jax.tree.flatten(frames)
        key = (tree, tuple(x.shape for x in leaves))
        with self.lock:
            fn = self.compiled.get(key)
            if fn is not None:
                return fn, 0.0
            self.compiled.make_room(reserve=1)
            start = time.perf_counter()
            fn = self.single.lower(frames).compile()
            elapsed = time.perf_counter() - start
            self.compiled[key] = fn
            self.compiled.make_room(protect=(key,))
            self.compile_seconds += elapsed
            return fn, elapsed

    def count_constraint_overflows(self, q_traj: NDArray[np.float64]) -> int:
        """Total active-constraint rows truncated by ``max_rows`` across ``q_traj``."""
        if not self.overflow_constraints or q_traj.shape[0] == 0:
            return 0
        with self.lock:
            if self.overflow_prog is None:
                robot = self.model.robot
                over_cs = self.overflow_constraints

                def _frame_overflow(q_row):
                    tfs = robot.joint_to_world_transforms(q_row)
                    total = jnp.asarray(0, dtype=jnp.int32)
                    for c in over_cs:
                        total = total + c.overflow_count(tfs)
                    return total

                q_ex = np.zeros((self.model.nq,), dtype=np.float64)
                self.overflow_prog = RowProgram(_frame_overflow, (q_ex,), block=64)
            counts = self.overflow_prog(np.asarray(q_traj, dtype=np.float64))
        return int(np.sum(counts))

    def _ensure_offline(self, bucket: int) -> OfflineRetargeter:
        if self.offline is None:
            offline = OfflineRetargeter(self.retargeter, self.dt, bucket=bucket, devices="all")
            offline.compiled = _BoundedExecutableDict(lambda: _MAX_COMPILED_PER_SOLVER)
            self.offline = offline
        return self.offline

    def offline_retargeter(self, bucket: int) -> OfflineRetargeter:
        with self.offline_lock:
            return self._ensure_offline(bucket)

    def _ensure_offline_diag(self) -> tuple[Callable[..., Any], tuple[Any, ...]]:
        if self.offline_diag_fn is None:
            from frax.utils.parallel_utils import device_vmap

            devices = tuple(jax.devices())
            ret = self.retargeter
            dt = self.dt
            self.offline_diag_devices = devices
            self.offline_diag_fn = jax.jit(
                device_vmap(lambda clip: ret.retarget_clip_with_diagnostics(clip, dt), devices)
            )
        return self.offline_diag_fn, self.offline_diag_devices

    def run_offline(
        self, frames_list: list[dict[str, NDArray]], bucket: int
    ) -> tuple[list[NDArray], float, float]:
        """Run batched retargeting across CPU devices and return ``(qs, compile_s, elapsed)``."""
        qs, _diags, compile_s, elapsed = self.run_offline_with_diagnostics(frames_list, bucket)
        return qs, compile_s, elapsed

    def _ensure_tape_executables(
        self, sample_frames: dict[str, NDArray], tape_block: int
    ) -> tuple[Any, Any, Any, float]:
        """Compile (or reuse) the single-device tape init & block scan executables."""
        frame0 = {
            k: (np.ascontiguousarray(v[0]) if v.ndim > 1 else np.asarray(v[0]))
            for k, v in sample_frames.items()
        }
        leaves, tree = jax.tree.flatten(frame0)
        frame_sig = tuple((x.shape, str(x.dtype)) for x in leaves)
        init_key = (tree, frame_sig)
        block_key = (tree, frame_sig, int(tape_block))
        with self.lock:
            init_exec = self.tape_init_compiled.get(init_key)
            block_exec = self.tape_block_compiled.get(block_key)
            state_aval = self.tape_state_avals.get(init_key)
            if init_exec is not None and block_exec is not None and state_aval is not None:
                return init_exec, block_exec, state_aval, 0.0

            ret = self.retargeter
            dt = self.dt
            compile_s = 0.0
            if init_exec is None or state_aval is None:
                self.tape_init_compiled.make_room(reserve=1)
                c_start = time.perf_counter()
                state_aval, _, _, _ = jax.eval_shape(ret.init_frame_for_tape, frame0)
                init_exec = jax.jit(ret.init_frame_for_tape).lower(frame0).compile()
                compile_s += time.perf_counter() - c_start
                self.tape_init_compiled[init_key] = init_exec
                self.tape_state_avals[init_key] = state_aval
                self.tape_init_compiled.make_room(protect=(init_key,))
            if block_exec is None:
                self.tape_block_compiled.make_room(reserve=1)
                carry_spec = jax.tree.map(
                    lambda s: jax.ShapeDtypeStruct(s.shape, s.dtype), state_aval
                )
                block_init_spec = jax.tree.map(
                    lambda s: jax.ShapeDtypeStruct((tape_block, *s.shape), s.dtype),
                    state_aval,
                )
                block_frames_spec = jax.tree.map(
                    lambda a: jax.ShapeDtypeStruct((tape_block, *a.shape), a.dtype),
                    frame0,
                )
                is_start_spec = jax.ShapeDtypeStruct((tape_block,), jnp.bool_)
                is_valid_spec = jax.ShapeDtypeStruct((tape_block,), jnp.bool_)
                c_start = time.perf_counter()
                block_exec = (
                    jax.jit(lambda c, bf, st, vl, bi: ret.run_tape_block(c, bf, st, vl, bi, dt))
                    .lower(
                        carry_spec,
                        block_frames_spec,
                        is_start_spec,
                        is_valid_spec,
                        block_init_spec,
                    )
                    .compile()
                )
                compile_s += time.perf_counter() - c_start
                self.tape_block_compiled[block_key] = block_exec
                self.tape_block_compiled.make_room(protect=(block_key,))
                self.tape_compile_count += 1
            self.compile_seconds += compile_s
            return init_exec, block_exec, state_aval, compile_s

    def run_packed_tape(
        self,
        frames_list: list[dict[str, NDArray]],
        bucket: int,
        *,
        max_workers: int | None = None,
    ) -> tuple[list[NDArray], list[dict[str, object]], float, float]:
        """Solve 1 or more clips using one compiled fixed-block tape scan across lanes.

        Returns ``(qs, diags, compile_s, exec_s)`` where ``exec_s`` excludes compile time.
        """
        if not frames_list:
            return [], [], 0.0, 0.0
        lengths = [int(next(iter(c.values())).shape[0]) for c in frames_list]
        nonempty = [idx for idx, length in enumerate(lengths) if length > 0]
        if not nonempty:
            empty_q = [np.zeros((0, self.model.nq), dtype=np.float64) for _ in frames_list]
            empty_d: list[dict[str, object]] = [
                {
                    "padded_frames": 0,
                    "init_iterations": 0,
                    "init_fallback": 0,
                    "qp_converged_ratio": 1.0,
                    "qp_max_iterations": 0,
                    "qp_ruiz_fallbacks": 0,
                    "qp_ruiz_fallback_rate": 0.0,
                    "solver_fallback_frames": 0,
                    "solve_overflow_count": 0,
                    **dict.fromkeys(_SLACK_KEYS, 0.0),
                    "mean_active_rows": 0.0,
                    "packed_tape": True,
                    "tape_block": 0,
                }
                for _ in frames_list
            ]
            return empty_q, empty_d, 0.0, 0.0

        tape_block = min(64, max(1, int(bucket)))
        init_exec, block_exec, state_aval, compile_s = self._ensure_tape_executables(
            frames_list[nonempty[0]], tape_block
        )

        # LPT bin-packing into balanced lanes; single clip runs inline on calling thread.
        n_workers = max(1, int(max_workers)) if max_workers is not None else _tape_worker_limit()
        n_lanes = 1 if len(nonempty) == 1 else min(len(nonempty), n_workers)
        lanes: list[list[int]] = [[] for _ in range(n_lanes)]
        lane_loads = [0] * n_lanes
        for clip_idx in sorted(nonempty, key=lambda idx: -lengths[idx]):
            tgt = min(range(n_lanes), key=lambda lane_i: lane_loads[lane_i])
            lanes[tgt].append(clip_idx)
            lane_loads[tgt] += lengths[clip_idx]

        k_steps = max(1, int(self.steps_per_frame))

        def _execute_lane(
            lane_clips: list[int],
        ) -> list[tuple[int, NDArray[np.float64], dict[str, object]]]:
            if not lane_clips:
                return []
            # 1. Initialize frame 0 of every clip assigned to this lane.
            init_results: list[tuple[Any, list[NDArray], int, int, int]] = []
            for clip_idx in lane_clips:
                f0 = {
                    k: (np.ascontiguousarray(v[0]) if v.ndim > 1 else np.asarray(v[0]))
                    for k, v in frames_list[clip_idx].items()
                }
                st0, it0, fb0, ov0 = init_exec(f0)
                st0_leaves = [np.asarray(leaf) for leaf in jax.tree.leaves(st0)]
                init_results.append((st0, st0_leaves, int(it0), int(fb0), int(ov0)))

            # 2. Pack all clips in this lane into a single contiguous tape padded to tape_block.
            total_frames = sum(lengths[idx] for idx in lane_clips)
            n_blocks = (total_frames + tape_block - 1) // tape_block
            pad_total = n_blocks * tape_block
            pad_tail = pad_total - total_frames
            keys = list(frames_list[lane_clips[0]].keys())
            lane_frames: dict[str, NDArray] = {}
            for k in keys:
                parts = [np.asarray(frames_list[idx][k]) for idx in lane_clips]
                if pad_tail > 0:
                    parts.append(np.repeat(parts[-1][-1:], pad_tail, axis=0))
                lane_frames[k] = np.concatenate(parts, axis=0)

            lane_start = np.zeros((pad_total,), dtype=np.bool_)
            lane_valid = np.zeros((pad_total,), dtype=np.bool_)
            lane_valid[:total_frames] = True
            clip_spans: list[tuple[int, int, int, int]] = []
            start_map: dict[int, list[NDArray]] = {}
            off = 0
            for pos_in_lane, clip_idx in enumerate(lane_clips):
                t_len = lengths[clip_idx]
                lane_start[off] = True
                start_map[off] = init_results[pos_in_lane][1]
                clip_spans.append((clip_idx, off, t_len, pos_in_lane))
                off += t_len

            # 3. Execute fixed-size blocks sequentially on this lane.
            state_treedef = jax.tree.structure(state_aval)
            state_leaf_specs = jax.tree.leaves(state_aval)
            blk_init_bufs = [
                np.zeros((tape_block, *spec.shape), dtype=np.dtype(spec.dtype))
                for spec in state_leaf_specs
            ]
            carry = init_results[0][0]
            q_blocks: list[NDArray[np.float64]] = []
            conv_blocks: list[NDArray] = []
            iters_blocks: list[NDArray] = []
            fb_blocks: list[NDArray] = []
            ov_blocks: list[NDArray] = []
            slack_blocks: list[NDArray] = []
            active_blocks: list[NDArray] = []
            ruiz_blocks: list[NDArray] = []
            hierarchy_blocks: list[NDArray] = []

            for b in range(n_blocks):
                s0 = b * tape_block
                s1 = s0 + tape_block
                for slot_global, leaves_np in start_map.items():
                    if s0 <= slot_global < s1:
                        local_i = slot_global - s0
                        for buf, leaf_val in zip(blk_init_bufs, leaves_np, strict=True):
                            buf[local_i] = leaf_val
                blk_frames = {k: v[s0:s1] for k, v in lane_frames.items()}
                blk_init_tree = jax.tree.unflatten(state_treedef, blk_init_bufs)
                carry, q_blk, info_blk = block_exec(
                    carry,
                    blk_frames,
                    lane_start[s0:s1],
                    lane_valid[s0:s1],
                    blk_init_tree,
                )
                q_blocks.append(np.asarray(q_blk, dtype=np.float64))
                conv_blocks.append(np.asarray(info_blk.qp_converged))
                iters_blocks.append(np.asarray(info_blk.qp_iters))
                fb_blocks.append(np.asarray(info_blk.nonfinite_fallback))
                ov_blocks.append(np.asarray(info_blk.overflow_count))
                slack_blocks.append(_slack_values(info_blk))
                active_blocks.append(np.asarray(info_blk.active_rows))
                ruiz_blocks.append(np.asarray(info_blk.qp_ruiz_fallback))
                if self.contact_mode == "hierarchical":
                    hierarchy_blocks.append(_hierarchy_counts(info_blk))

            lane_q = np.concatenate(q_blocks, axis=0)
            lane_conv = np.concatenate(conv_blocks, axis=0)
            lane_iters = np.concatenate(iters_blocks, axis=0)
            lane_fb = np.concatenate(fb_blocks, axis=0)
            lane_ov = np.concatenate(ov_blocks, axis=0)
            lane_slack = np.concatenate(slack_blocks, axis=0)
            lane_active = np.concatenate(active_blocks, axis=0)
            lane_ruiz = np.concatenate(ruiz_blocks, axis=0)
            hierarchy = np.concatenate(hierarchy_blocks) if hierarchy_blocks else None

            out_lane: list[tuple[int, NDArray[np.float64], dict[str, object]]] = []
            for clip_idx, span_off, t_len, pos_in_lane in clip_spans:
                _, _, init_it, init_fb, init_ov = init_results[pos_in_lane]
                q_clip = lane_q[span_off : span_off + t_len].copy()
                real_steps = max(t_len - 1, 0)
                st_a = span_off + 1
                st_b = span_off + t_len
                conv_sl = lane_conv[st_a:st_b]
                ruiz_cnt = int(np.sum(lane_ruiz[st_a:st_b])) if real_steps > 0 else 0
                ruiz_rate = float(ruiz_cnt) / float(real_steps * k_steps) if real_steps > 0 else 0.0
                diag_clip: dict[str, object] = {
                    "padded_frames": int(
                        max(tape_block, ((t_len + tape_block - 1) // tape_block) * tape_block)
                    ),
                    "init_iterations": int(init_it),
                    "init_fallback": int(init_fb),
                    "qp_converged_ratio": float(conv_sl.mean()) if conv_sl.size else 1.0,
                    "qp_max_iterations": (
                        int(lane_iters[st_a:st_b].max(initial=0)) if real_steps > 0 else 0
                    ),
                    "qp_ruiz_fallbacks": ruiz_cnt,
                    "qp_ruiz_fallback_rate": ruiz_rate,
                    "solver_fallback_frames": int(init_fb)
                    + (int(np.sum(lane_fb[st_a:st_b])) if real_steps > 0 else 0),
                    "solve_overflow_count": int(init_ov)
                    + (int(np.sum(lane_ov[st_a:st_b])) if real_steps > 0 else 0),
                    **_slack_stats(lane_slack[st_a:st_b]),
                    "mean_active_rows": (
                        float(np.mean(lane_active[st_a:st_b])) if real_steps > 0 else 0.0
                    ),
                    "packed_tape": True,
                    "tape_block": int(tape_block),
                }
                if hierarchy is not None:
                    diag_clip.update(_hierarchy_stats(hierarchy[st_a:st_b]))
                out_lane.append((clip_idx, q_clip, diag_clip))
            return out_lane

        exec_start = time.perf_counter()
        qs_out: list[NDArray | None] = [None] * len(frames_list)
        diags_out: list[dict[str, object] | None] = [None] * len(frames_list)
        if n_lanes == 1:
            lane_outputs = [_execute_lane(lanes[0])]
        else:
            pool = _shared_tape_executor(n_workers)
            futures = [pool.submit(_execute_lane, lane) for lane in lanes]
            lane_outputs = [fut.result() for fut in futures]
        for lane_res in lane_outputs:
            for clip_idx, q_clip, diag_clip in lane_res:
                qs_out[clip_idx] = q_clip
                diags_out[clip_idx] = diag_clip
        for idx, length in enumerate(lengths):
            if length == 0:
                qs_out[idx] = np.zeros((0, self.model.nq), dtype=np.float64)
                diags_out[idx] = {
                    "padded_frames": 0,
                    "init_iterations": 0,
                    "init_fallback": 0,
                    "qp_converged_ratio": 1.0,
                    "qp_max_iterations": 0,
                    "qp_ruiz_fallbacks": 0,
                    "qp_ruiz_fallback_rate": 0.0,
                    "solver_fallback_frames": 0,
                    "solve_overflow_count": 0,
                    **dict.fromkeys(_SLACK_KEYS, 0.0),
                    "mean_active_rows": 0.0,
                    "packed_tape": True,
                    "tape_block": int(tape_block),
                }
        exec_s = time.perf_counter() - exec_start
        return (
            [q for q in qs_out if q is not None],
            [d for d in diags_out if d is not None],
            compile_s,
            exec_s,
        )

    def run_offline_with_diagnostics(
        self, frames_list: list[dict[str, NDArray]], bucket: int
    ) -> tuple[list[NDArray], list[dict[str, object] | None], float, float]:
        """Run batched retargeting across CPU devices with full per-clip diagnostics."""
        if not frames_list:
            return [], [], 0.0, 0.0
        if self.use_packed_tape and self.has_rich_diagnostics:
            qs_tape, diags_tape, compile_s, exec_s = self.run_packed_tape(frames_list, bucket)
            return qs_tape, list(diags_tape), compile_s, compile_s + exec_s
        if self.has_rich_diagnostics:
            with self.offline_lock:
                fn, devices = self._ensure_offline_diag()
                n_dev = min(len(devices), len(frames_list))
                lengths = [int(next(iter(c.values())).shape[0]) for c in frames_list]
                order = sorted(range(len(frames_list)), key=lambda idx: -lengths[idx])
                groups = [order[i : i + n_dev] for i in range(0, len(order), n_dev)]
                compile_s = 0.0
                start = time.perf_counter()
                pending: list[tuple[list[int], int, Any]] = []
                for group in groups:
                    padded_len = max(bucket, -(-lengths[group[0]] // bucket) * bucket)
                    members = [frames_list[idx] for idx in group] + [frames_list[group[0]]] * (
                        n_dev - len(group)
                    )
                    batch = jax.tree.map(
                        lambda *xs: np.stack(xs),
                        *[_pad_frames(c, padded_len) for c in members],
                    )
                    leaves, tree = jax.tree.flatten(batch)
                    key = (tree, tuple(x.shape for x in leaves))
                    compiled = self.offline_diag_compiled.get(key)
                    if compiled is None:
                        self.offline_diag_compiled.make_room(reserve=1)
                        c_start = time.perf_counter()
                        compiled = fn.lower(batch).compile()
                        compile_s += time.perf_counter() - c_start
                        self.offline_diag_compiled[key] = compiled
                        self.offline_diag_compiled.make_room(protect=(key,))
                    pending.append((group, padded_len, compiled(batch)))

                qs: list[NDArray | None] = [None] * len(frames_list)
                diags: list[dict[str, object] | None] = [None] * len(frames_list)
                for group, padded_len, res in pending:
                    q_b, infos_b, init_iters_b, init_fb_b, init_ov_b = res
                    q_np = np.asarray(jax.block_until_ready(q_b), dtype=np.float64)
                    iters_np = np.asarray(init_iters_b)
                    init_fb_np = np.asarray(init_fb_b)
                    init_ov_np = np.asarray(init_ov_b)
                    qp_conv_np = np.asarray(infos_b.qp_converged)
                    qp_iters_np = np.asarray(infos_b.qp_iters)
                    step_fb_np = np.asarray(infos_b.nonfinite_fallback)
                    slack_np = _slack_values(infos_b)
                    active_rows_np = np.asarray(infos_b.active_rows)
                    step_ov_np = np.asarray(infos_b.overflow_count)
                    step_ruiz_np = (
                        np.asarray(infos_b.qp_ruiz_fallback)
                        if hasattr(infos_b, "qp_ruiz_fallback")
                        else np.zeros_like(step_fb_np)
                    )
                    k_steps_b = max(1, int(self.steps_per_frame))
                    hierarchy = (
                        _hierarchy_counts(infos_b) if self.contact_mode == "hierarchical" else None
                    )
                    for slot, clip_idx in enumerate(group):
                        t_len = lengths[clip_idx]
                        real_steps = max(t_len - 1, 0)
                        qs[clip_idx] = q_np[slot, :t_len].copy()
                        conv_slice = qp_conv_np[slot, :real_steps]
                        ruiz_cnt = (
                            int(np.sum(step_ruiz_np[slot, :real_steps])) if real_steps > 0 else 0
                        )
                        diags[clip_idx] = {
                            "padded_frames": int(padded_len),
                            "init_iterations": int(iters_np[slot]),
                            "init_fallback": int(init_fb_np[slot]),
                            "qp_converged_ratio": (
                                float(conv_slice.mean()) if conv_slice.size else 1.0
                            ),
                            "qp_max_iterations": int(qp_iters_np[slot, :real_steps].max(initial=0)),
                            "qp_ruiz_fallbacks": ruiz_cnt,
                            "qp_ruiz_fallback_rate": (
                                float(ruiz_cnt) / float(real_steps * k_steps_b)
                                if real_steps > 0
                                else 0.0
                            ),
                            "solver_fallback_frames": int(init_fb_np[slot])
                            + int(np.sum(step_fb_np[slot, :real_steps])),
                            "solve_overflow_count": int(init_ov_np[slot])
                            + int(np.sum(step_ov_np[slot, :real_steps])),
                            **_slack_stats(slack_np[slot, :real_steps]),
                            "mean_active_rows": (
                                float(np.mean(active_rows_np[slot, :real_steps]))
                                if real_steps > 0
                                else 0.0
                            ),
                        }
                        if hierarchy is not None:
                            diags[clip_idx].update(_hierarchy_stats(hierarchy[slot, :real_steps]))
                elapsed = time.perf_counter() - start
                return [q for q in qs if q is not None], diags, compile_s, elapsed

        with self.offline_lock:
            offline = self._ensure_offline(bucket)
            compile_before = float(offline.compile_time)
            start = time.perf_counter()
            try:
                qs_legacy = offline(frames_list)
            finally:
                if isinstance(offline.compiled, _BoundedExecutableDict):
                    offline.compiled.trim()
                else:
                    evicted = False
                    while len(offline.compiled) > _MAX_COMPILED_PER_SOLVER:
                        offline.compiled.pop(next(iter(offline.compiled)))
                        evicted = True
                    if evicted:
                        _release_evicted_executables()
            elapsed = time.perf_counter() - start
            compile_s = max(0.0, float(offline.compile_time) - compile_before)
            return qs_legacy, [None] * len(qs_legacy), compile_s, elapsed


def _frame_offsets(model: FraxRobotModel, links, offsets) -> tuple[list[int], NDArray]:
    joints, transforms = [], []
    for link, offset in zip(links, offsets, strict=True):
        joint, T = model.link_frame(link)
        T = T.copy()
        T[:3, 3] = T[:3, 3] + T[:3, :3] @ np.asarray(offset, dtype=float)
        joints.append(joint)
        transforms.append(T)
    return joints, np.stack(transforms)


def _smooth_joint_mask(pipeline: FraxPipeline, model: FraxRobotModel) -> NDArray | None:
    """Per-actuated-joint (frax order) mask, resolved like Newton's coord masks."""
    preset = pipeline.robot.preset
    masks = pipeline.config.smooth_joint_filter_masks
    if masks is None:
        masks = dict(preset.smooth_joint_filter_masks or {})
    if not masks and preset.urdf_path is not None and preset.ik_map:
        from hhtools.robot.kinematics import infer_smooth_joint_filter_masks

        masks = infer_smooth_joint_filter_masks(preset.urdf_path, dict(preset.ik_map))
    n_act = model.nv - model.nv_floating
    if not masks:
        return np.ones(n_act)
    out = np.zeros(n_act)
    for link, value in masks.items():
        frame = model.link_frames.get(str(link))
        if frame is None:
            continue
        joint, T = frame
        # Only a joint's own child link drives it (fixed-attached links do not).
        if joint >= model.nv_floating and model.joint_link.get(joint) == str(link):
            out[joint - model.nv_floating] = float(value)
    return out


def _actuated_limits(model: FraxRobotModel, config: FraxConfig) -> tuple[NDArray, NDArray]:
    lower = np.asarray(model.robot.actuated_joint_lower_limits, dtype=float).copy()
    upper = np.asarray(model.robot.actuated_joint_upper_limits, dtype=float).copy()
    names = list(model.robot.joint_names[model.nv_floating :])
    for name, lo, hi in config.joint_limit_overrides:
        if name not in names:
            raise ValueError(f"retarget.frax.joint_limit_overrides: unknown joint {name!r}")
        k = names.index(name)
        lower[k], upper[k] = max(lower[k], lo), min(upper[k], hi)
        if lower[k] >= upper[k]:
            raise ValueError(
                f"retarget.frax.joint_limit_overrides.{name} lies outside the URDF limits"
            )
    # Joints outside dof_order are not exported; hold them where playback FK puts them.
    frozen = list(model.frozen_joints)
    lower[frozen] = 0.0
    upper[frozen] = 0.0
    # Dexterous finger joints stay neutral during Stage 2 body solve; Stage 3 fills them.
    if model.hand_moving_joints:
        hj = list(model.hand_moving_joints)
        neutral = np.clip(0.0, lower[hj], upper[hj])
        lower[hj] = neutral
        upper[hj] = neutral
    return lower, upper


def _velocity_limit(pipeline: FraxPipeline, model: FraxRobotModel) -> NDArray | None:
    """Per-joint speed bound (rad/s) for the QP; ``None`` when unbounded.

    ``PipelineConfig.max_joint_velocity`` is the cap the shared finalizer
    enforces by clipping each joint's per-frame change.  Clipping after the
    solve moves joints without rechecking the feet, so FRAX's floor contact
    is lost and the clip floor snap then lifts the whole clip.  Bounding the
    speed inside the QP lets the other joints compensate; the finalizer's
    clip is then a no-op that stays as a safety net.  ``velocity_limits``
    adds the URDF limits on top.
    """
    n = model.nv - model.nv_floating
    cap = float(pipeline.config.max_joint_velocity)
    limit = np.full(n, cap if cap > 0.0 else np.inf)
    if pipeline.frax_config.velocity_limits:
        urdf = np.asarray(model.robot.actuated_joint_max_velocities, dtype=float)
        limit = np.minimum(limit, np.where(urdf > 0.0, urdf, np.inf))
    if not np.isfinite(limit).any():
        return None
    return limit


def _urdf_actuated_chain_links(
    kin: Any,
    actuated: set[str],
    proximal_link: str,
    distal_link: str,
    *,
    include_proximal_joint: bool,
    include_distal_joint: bool,
) -> list[tuple[str, str]]:
    """Return ``[(link_name, joint_name), ...]`` of actuated joints from proximal to distal."""
    chain: list[tuple[str, str]] = []
    cur: str | None = distal_link
    seen: set[str] = set()
    reached = False
    while cur is not None and cur not in seen:
        seen.add(cur)
        is_distal = cur == distal_link
        is_proximal = cur == proximal_link
        j_name = kin.joint_for_child.get(cur)
        if (
            j_name in actuated
            and (not is_distal or include_distal_joint)
            and (not is_proximal or include_proximal_joint)
        ):
            chain.append((cur, j_name))
        if is_proximal:
            reached = True
            break
        cur = kin.parent_of.get(cur)
    if not reached:
        return []
    chain.reverse()
    return chain


def _discover_shoulder_r_body_promotions(
    robot: URDFRobotModel,
    model: FraxRobotModel,
    entries: tuple[IKMappingEntry, ...],
) -> dict[str, tuple[str, str]]:
    """Find ``{canonical_shoulder: (old_r_body, distal_humerus_r_body)}`` from URDF topology.

    Most humanoid ``robot.yaml`` files map ``left_shoulder.r_body`` to the proximal 1-DoF
    ``shoulder_pitch_link``, leaving ``shoulder_roll`` and ``shoulder_yaw`` completely
    unconstrained by the humerus orientation target.  Promoting ``r_body`` to the most distal
    actuated humerus link strictly upstream of ``*_elbow`` restores full 3-DoF shoulder
    orientation tracking (upstream EMR parity) without mutating ``robot.yaml`` or protected
    Newton configs.
    """
    urdf_path = robot.preset.urdf_path
    if urdf_path is None or not Path(urdf_path).is_file():
        return {}
    from hhtools.robot.kinematics import KinematicModel

    kin = KinematicModel.from_urdf(urdf_path)
    actuated = {j.name for j in robot.actuated_joints}
    by_canon = {e.canonical_name: e for e in entries}
    raw_ik_map = getattr(robot.preset, "ik_map", None) or {}
    promotions: dict[str, tuple[str, str]] = {}
    for side in ("left", "right"):
        s_canon = f"{side}_shoulder"
        e_canon = f"{side}_elbow"
        se = by_canon.get(s_canon)
        ee = by_canon.get(e_canon)
        if se is None or ee is None:
            continue
        # Respect explicit user r_body selections (both distinct r_body != t_body and
        # explicit nested dict {"r_body": ...} entries even when r_body == t_body).
        if se.r_body_link != se.t_body_link:
            continue
        raw_spec = raw_ik_map.get(s_canon)
        if isinstance(raw_spec, dict) and raw_spec.get("r_body"):
            continue
        # Walk from elbow's parent upward to se.r_body_link; find the most distal actuated link.
        chain = _urdf_actuated_chain_links(
            kin,
            actuated,
            se.r_body_link,
            ee.t_body_link,
            include_proximal_joint=False,
            include_distal_joint=False,
        )
        if not chain:
            continue
        distal_link = chain[-1][0]
        if distal_link != se.r_body_link and distal_link in model.link_frames:
            promotions[s_canon] = (se.r_body_link, distal_link)
    return promotions


def _urdf_lca(kin: Any, link_a: str, link_b: str) -> str | None:
    """Return the lowest common ancestor link of ``link_a`` and ``link_b`` in ``kin``."""
    anc_a: set[str] = set()
    cur: str | None = link_a
    while cur is not None and cur not in anc_a:
        anc_a.add(cur)
        cur = kin.parent_of.get(cur)
    cur = link_b
    seen_b: set[str] = set()
    while cur is not None and cur not in seen_b:
        if cur in anc_a:
            return cur
        seen_b.add(cur)
        cur = kin.parent_of.get(cur)
    return None


def _topology_joint_reg_multipliers(
    robot: URDFRobotModel,
    model: FraxRobotModel,
    entries: tuple[IKMappingEntry, ...],
) -> dict[str, float]:
    """Derive EMR per-joint regularization multipliers purely from URDF kinematic chains.

    * Distal shoulder axial twist joint (immediately upstream of elbow): ``4.0x``
    * Remaining shoulder spherical joints (pitch/roll): ``2.5x``
    * Hip cluster (between left/right-knee LCA and knee): ``3.0x``
    * Ankle cluster (after knee down to ankle): ``3.0x``
    * Wrist cluster (after elbow down to wrist): ``2.0x``
    """
    urdf_path = robot.preset.urdf_path
    if urdf_path is None or not Path(urdf_path).is_file() or not entries:
        return {}
    from hhtools.robot.kinematics import KinematicModel

    kin = KinematicModel.from_urdf(urdf_path)
    actuated = {j.name for j in robot.actuated_joints}
    by_canon = {e.canonical_name: e for e in entries}
    mults: dict[str, float] = {}

    def _set_max(joint_name: str, factor: float) -> None:
        if joint_name in model.robot.joint_name_to_index:
            prev = mults.get(joint_name, 1.0)
            if factor > prev:
                mults[joint_name] = factor

    le, re = by_canon.get("left_elbow"), by_canon.get("right_elbow")
    shoulder_lca = _urdf_lca(kin, le.t_body_link, re.t_body_link) if (le and re) else None
    lk, rk = by_canon.get("left_knee"), by_canon.get("right_knee")
    hip_lca = _urdf_lca(kin, lk.t_body_link, rk.t_body_link) if (lk and rk) else None
    hips_entry = by_canon.get("hips") or by_canon.get("pelvis")

    for side in ("left", "right"):
        se = by_canon.get(f"{side}_shoulder")
        ee = by_canon.get(f"{side}_elbow")
        we = by_canon.get(f"{side}_wrist")
        if ee is not None:
            if shoulder_lca is not None:
                sh_chain = _urdf_actuated_chain_links(
                    kin,
                    actuated,
                    shoulder_lca,
                    ee.t_body_link,
                    include_proximal_joint=False,
                    include_distal_joint=False,
                )
            elif se is not None:
                sh_chain = _urdf_actuated_chain_links(
                    kin,
                    actuated,
                    se.t_body_link,
                    ee.t_body_link,
                    include_proximal_joint=True,
                    include_distal_joint=False,
                )
            else:
                sh_chain = []
            if len(sh_chain) >= 2:
                for _ln, jn in sh_chain[:-1]:
                    _set_max(jn, 2.5)
                _set_max(sh_chain[-1][1], 4.0)
            elif len(sh_chain) == 1:
                _set_max(sh_chain[0][1], 2.5)
        if ee is not None and we is not None:
            wr_chain = _urdf_actuated_chain_links(
                kin,
                actuated,
                ee.t_body_link,
                we.t_body_link,
                include_proximal_joint=False,
                include_distal_joint=True,
            )
            for _ln, jn in wr_chain:
                _set_max(jn, 2.0)

        he = by_canon.get(f"{side}_hip")
        ke = by_canon.get(f"{side}_knee")
        ae = by_canon.get(f"{side}_ankle")
        if ke is not None:
            hip_root = hip_lca or (hips_entry.t_body_link if hips_entry is not None else None)
            if hip_root is not None:
                hip_chain = _urdf_actuated_chain_links(
                    kin,
                    actuated,
                    hip_root,
                    ke.t_body_link,
                    include_proximal_joint=False,
                    include_distal_joint=False,
                )
            elif he is not None:
                hip_chain = _urdf_actuated_chain_links(
                    kin,
                    actuated,
                    he.t_body_link,
                    ke.t_body_link,
                    include_proximal_joint=True,
                    include_distal_joint=False,
                )
            else:
                hip_chain = []
            for _ln, jn in hip_chain:
                _set_max(jn, 3.0)
        if ke is not None and ae is not None:
            ank_chain = _urdf_actuated_chain_links(
                kin,
                actuated,
                ke.t_body_link,
                ae.t_body_link,
                include_proximal_joint=False,
                include_distal_joint=True,
            )
            for _ln, jn in ank_chain:
                _set_max(jn, 3.0)

    return mults


def _regularization(
    model: FraxRobotModel,
    config: FraxConfig,
    *,
    scale_sq: float = 1.0,
    robot: URDFRobotModel | None = None,
    entries: tuple[IKMappingEntry, ...] = (),
) -> NDArray:
    base = float(config.regularization) * float(scale_sq)
    reg = np.full(model.nv, base, dtype=np.float64)
    index = model.robot.joint_name_to_index
    if config.topology_joint_damping and robot is not None and entries:
        for name, mult in _topology_joint_reg_multipliers(robot, model, entries).items():
            idx = index.get(name)
            if idx is not None and idx >= model.nv_floating:
                reg[idx] = base * float(mult)
    for name, value in config.joint_regularization:
        if name not in index:
            raise ValueError(f"retarget.frax.joint_regularization: unknown joint {name!r}")
        reg[index[name]] = float(value) * float(scale_sq)
    return reg


def _foot_support_points_by_side(
    robot: URDFRobotModel, model: FraxRobotModel
) -> tuple[
    tuple[NDArray[np.int64], NDArray[np.float64]] | None,
    tuple[NDArray[np.int64], NDArray[np.float64]] | None,
]:
    """Return ``(left_support, right_support)`` each ``(joint_idx_1d, pts_Px3)`` or ``None``.

    Retains each side independently and matches foot proxy links by BOTH URDF
    descendant membership AND resolved FRAX joint ownership, so fixed child sole
    links merged into their parent ankle body by proxy generation are never lost.
    """
    if model.proxies is None or not model.proxies.foot_floor_points:
        return None, None
    import xml.etree.ElementTree as ET

    preset = robot.preset
    feet = preset.feet if isinstance(getattr(preset, "feet", None), dict) else {}
    ik_map = dict(preset.ik_map or {})

    def _link_of(spec: Any) -> str | None:
        if isinstance(spec, str):
            return spec
        if isinstance(spec, dict):
            val = spec.get("t_body") or spec.get("link") or spec.get("body")
            return str(val) if val else None
        return None

    children_of: dict[str, list[str]] = {}
    if preset.urdf_path is not None and Path(preset.urdf_path).is_file():
        root = ET.parse(preset.urdf_path).getroot()
        for j_el in root.findall("joint"):
            p_el, c_el = j_el.find("parent"), j_el.find("child")
            if p_el is not None and c_el is not None:
                p_name, c_name = p_el.get("link"), c_el.get("link")
                if p_name and c_name:
                    children_of.setdefault(p_name, []).append(c_name)

    def _descendants(root_link: str | None) -> set[str]:
        if not root_link:
            return set()
        out = {root_link}
        stack = [root_link]
        while stack:
            cur = stack.pop()
            for ch in children_of.get(cur, ()):
                if ch not in out:
                    out.add(ch)
                    stack.append(ch)
        return out

    sides: list[tuple[NDArray[np.int64], NDArray[np.float64]] | None] = []
    nv_f = int(model.nv_floating)
    for side in ("left", "right"):
        contact_link = _link_of(feet.get(f"{side}_contact_link"))
        ankle_link = _link_of(ik_map.get(f"{side}_ankle"))
        side_links = _descendants(contact_link) | _descendants(ankle_link)
        side_joints: set[int] = set()
        for ln in side_links:
            fr = model.link_frames.get(ln)
            if fr is not None and fr[0] >= nv_f:
                side_joints.add(int(fr[0]))
        j_list: list[int] = []
        p_list: list[NDArray[np.float64]] = []
        for link, pts in sorted(model.proxies.foot_floor_points.items()):
            if len(pts) == 0:
                continue
            frame = model.link_frames.get(link)
            if frame is None:
                continue
            j_idx, T = frame
            if link not in side_links and int(j_idx) not in side_joints:
                continue
            pts_j = pts @ T[:3, :3].T + T[:3, 3]
            j_list.extend([j_idx] * len(pts_j))
            p_list.append(pts_j)
        if not p_list:
            sides.append(None)
        else:
            sides.append((np.asarray(j_list, dtype=np.int64), np.vstack(p_list)))
    return sides[0], sides[1]


def _configured_position_weights(
    pipeline: FraxPipeline,
    entries: tuple[IKMappingEntry, ...],
) -> tuple[NDArray[np.float64], float]:
    """Return ``(w_pos_raw, derived_scale)`` using configured (non-endpoint) task scale.

    Auto-augmented endpoint objectives (``left_foot``, ``right_foot``, ``*_hand_end``)
    carry fixed default weights rather than ``robot.yaml`` weights; computing ``s_w``
    over configured entries and scaling derived/auto-endpoint weights by
    ``s_w / _HHTOOLS_REFERENCE_TASK_SCALE`` guarantees exact homogeneity across the
    full pipeline whenever configured tracking weights are multiplied by ``alpha``.
    """
    from hhtools.robot.retarget_profile import (
        effective_ik_t_weight,
        joint_scale_narrowing_ratios,
    )

    preset = pipeline.robot.preset
    auto_canons = {e.canonical_name for e in getattr(pipeline, "_endpoint_entries", ())}
    if not pipeline.frax_config.scale_normalize_weights:
        w_raw = np.asarray(
            [
                effective_ik_t_weight(
                    e.canonical_name, e.t_weight, preset, robot_model=pipeline.robot
                )
                for e in entries
            ],
            dtype=np.float64,
        )
        return w_raw, 1.0

    # Under scale_normalize_weights, resolve narrowing floors proportionally to the
    # configured task-weight scale so multiplying every configured tracking weight by
    # alpha scales narrowed shoulders and all other objectives identically (Invariant 1).
    cfg_mask = np.asarray([e.canonical_name not in auto_canons for e in entries], dtype=bool)
    w_base = np.asarray([float(e.t_weight) for e in entries], dtype=np.float64)
    s_base = compute_active_position_scale(
        w_base[cfg_mask] if np.any(cfg_mask) else w_base,
        fallback=_HHTOOLS_REFERENCE_TASK_SCALE,
    )
    base_scale = s_base / _HHTOOLS_REFERENCE_TASK_SCALE
    narrowing = joint_scale_narrowing_ratios(preset, robot_model=pipeline.robot)
    w_eff = np.empty(len(entries), dtype=np.float64)
    for i, e in enumerate(entries):
        ratio = narrowing.get(e.canonical_name)
        if ratio is None or float(ratio) >= 1.0:
            w_eff[i] = float(e.t_weight)
        elif e.canonical_name in ("left_shoulder", "right_shoulder"):
            w_eff[i] = max(float(e.t_weight), 8.0 * base_scale) / max(float(ratio), 0.25)
        else:
            w_eff[i] = float(e.t_weight) * min(4.0, 1.0 / max(float(ratio), 0.25))

    w_for_scale = w_eff[cfg_mask] if np.any(cfg_mask) else w_eff
    s_w = compute_active_position_scale(w_for_scale, fallback=_HHTOOLS_REFERENCE_TASK_SCALE)
    derived_scale = s_w / _HHTOOLS_REFERENCE_TASK_SCALE
    if np.any(~cfg_mask):
        w_eff[~cfg_mask] *= derived_scale
    return w_eff, derived_scale


def _build_solver(
    pipeline: FraxPipeline,
    model: FraxRobotModel,
    entries: tuple[IKMappingEntry, ...],
    fps: float,
    smooth_weight: float,
    smooth_mask: NDArray | None,
) -> _Solver:
    config = pipeline.frax_config
    robot = model.robot
    k_steps = int(config.steps_per_frame)
    cap_eta = float(config.cbf_gain_dt_cap)
    gp = fps_gain_policy(fps, profile=config.profile, cbf_gain_dt_cap=cap_eta)
    dt = gp.dt
    gain = gp.tracking_gain
    cbf_gain = gp.cbf_gain
    jl_gain = gp.joint_limit_gain
    plant_gain = gp.plant_gain

    # Resolve QP weights & elastic penalties (Invariant 1).
    auto_canons = {e.canonical_name for e in getattr(pipeline, "_endpoint_entries", ())}
    w_pos_eff, derived_scale = _configured_position_weights(pipeline, entries)
    cfg_mask = np.asarray([e.canonical_name not in auto_canons for e in entries], dtype=bool)
    w_pos_nominal = w_pos_eff[cfg_mask] if np.any(cfg_mask) else w_pos_eff
    resolved_weights: ResolvedQPWeights | None = None
    scale_sq = 1.0
    if config.scale_normalize_weights:
        # Preserve exact config.damping at 30 Hz and scale as 1/gain^2 across frame rates.
        damping_unit = float(config.damping) * (30.0 * 30.0) if config.damping > 0.0 else 0.0
        resolved_weights = resolve_emr_qp_weights(
            w_pos_nominal,
            gain=gain,
            reference_scale=_HHTOOLS_REFERENCE_TASK_SCALE,
            base_penalty=float(DEFAULT_PENALTY),
            rel_regularization=float(config.regularization),
            damping_unit=damping_unit,
            rel_no_slip=float(config.no_slip_weight),
            rel_plant=float(config.plant_weight),
            rel_root_smooth=float(config.root_smooth_weight),
            rel_sca_smooth=float(config.sca_smooth_weight),
            rel_accel_smooth=float(config.accel_weight),
        )
        scale_ratio = resolved_weights.task_scale / resolved_weights.reference_scale
        scale_sq = scale_ratio * scale_ratio
        eff_reg = _regularization(
            model, config, scale_sq=scale_sq, robot=pipeline.robot, entries=entries
        )
        eff_damping = float(resolved_weights.damping)
        eff_penalty = float(resolved_weights.penalty)
        eff_no_slip = float(resolved_weights.no_slip_weight)
        eff_plant = float(resolved_weights.plant_weight)
        eff_root_smooth = float(resolved_weights.root_smooth_weight)
        eff_sca_smooth = float(resolved_weights.sca_smooth_weight)
        eff_accel = float(resolved_weights.accel_weight)
        eff_smooth_weight = float(smooth_weight) * scale_ratio
    else:
        eff_reg = _regularization(
            model, config, scale_sq=1.0, robot=pipeline.robot, entries=entries
        )
        eff_damping = float(config.damping)
        eff_penalty = float(DEFAULT_PENALTY)
        eff_no_slip = float(config.no_slip_weight)
        eff_plant = float(config.plant_weight)
        eff_root_smooth, eff_sca_smooth, eff_accel = fps_scale_smoothing_weights(
            gain=gain,
            root_smooth_weight=float(config.root_smooth_weight),
            sca_smooth_weight=float(config.sca_smooth_weight),
            accel_weight=float(config.accel_weight),
            scale_with_fps=(config.profile == "legacy"),
        )
        eff_smooth_weight = float(smooth_weight)

    t_joints, t_offsets = _frame_offsets(
        model, [e.t_body_link for e in entries], [e.t_offset for e in entries]
    )
    r_joints, r_offsets = _frame_offsets(
        model, [e.r_body_link for e in entries], [(0.0, 0.0, 0.0)] * len(entries)
    )
    tasks: list[Task] = [
        _WeightedFrameTask(
            robot,
            t_joints,
            gain=gain,
            offsets=t_offsets,
            pos_key="pos",
            rot_key=None,
            w_key="w_pos",
        ),
        _WeightedFrameTask(
            robot,
            r_joints,
            gain=gain,
            offsets=r_offsets,
            pos_key=None,
            rot_key="rmat",
            w_key="w_rot",
        ),
    ]
    names: list[str] = []
    has_no_slip_task = False
    contact_mode = config.contact_mode
    use_no_slip = config.stance_contact and (eff_no_slip > 0.0 or eff_plant > 0.0)
    if use_no_slip or contact_mode != "off":
        foot_by_side = _foot_support_points_by_side(pipeline.robot, model)
        active_support = [s for s in foot_by_side if s is not None]
        active_side_idxs = tuple(i for i, s in enumerate(foot_by_side) if s is not None)
        if active_support and use_no_slip:
            tasks.append(
                make_no_slip_task(
                    robot,
                    active_support,
                    weight=eff_no_slip,
                    plant_weight=eff_plant,
                    gain_plant=plant_gain,
                    sigma=0.015,
                    floor_z=float(config.floor_margin),
                    side_indices=active_side_idxs,
                )
            )
            has_no_slip_task = True
            names.append("no_slip+plant" if eff_plant > 0.0 else "no_slip")
        elif contact_mode == "off":
            _log.warning(
                "robot %r: stance_contact enabled but left/right foot proxies unavailable; "
                "skipping NoSlipTask",
                pipeline.robot.preset.name,
            )

    lower, upper = _actuated_limits(model, config)
    if eff_smooth_weight > 0.0 and smooth_mask is not None:
        smooth = _SmoothJointFilterTask(robot, lower, upper, smooth_mask, eff_smooth_weight, gain)
        if smooth.num_rows:
            tasks.append(smooth)

    # Constraint gains are decoupled from sampling fps under EMR (<= 10 s^-1 joint limits,
    # <= 30 s^-1 CBF barriers) while legacy preserves 1/dt (frax: keep gain * dt <= 1).
    # Semantic B (Invariant 3): divide velocity caps by steps_per_frame.
    v_max_raw = _velocity_limit(pipeline, model)
    if v_max_raw is not None and k_steps > 1:
        step_lim = semantic_b_step_limits(
            steps_per_frame=k_steps,
            fps=fps,
            cbf_gain_dt_cap=cap_eta,
            joint_v_max=v_max_raw,
        )
        v_max = step_lim.joint_v_max
    else:
        v_max = v_max_raw
    constraints: list[Any] = [
        JointLimits(
            robot,
            q_min=lower,
            q_max=upper,
            v_max=v_max,
            v_min=None if v_max is None else -v_max,
            gain=jl_gain,
            penalty=eff_penalty,
        )
    ]
    names.insert(0, "joint_limits" + ("" if v_max is None else "+velocity"))
    if float(pipeline.config.max_joint_velocity) > 0.0:
        # Same condition as the finalizer's rate limit, divided by steps_per_frame (Semantic B).
        constraints.append(
            _RootAngularSpeedLimit(
                robot,
                gain,
                penalty=eff_penalty,
                steps_per_frame=k_steps,
            )
        )
        names.append("root_angular_speed")
    overflow_constraints: list[Any] = []

    def _maybe_cap(c: Any) -> Any:
        if cap_eta < 1.0:
            return make_capped_gain_constraint(c, dt=dt, max_gain_dt=cap_eta)
        return c

    if config.floor:
        if config.floor_mode == "points" and model.proxies is not None:
            proxies = model.proxies
            foot_joints: list[int] = []
            foot_pts_list: list[NDArray[np.float64]] = []
            covered_joints: set[int] = set()
            for link, pts in sorted(proxies.foot_floor_points.items()):
                frame = model.link_frames.get(link)
                if frame is None or len(pts) == 0:
                    continue
                j_idx, T = frame
                pts_j = pts @ T[:3, :3].T + T[:3, 3]
                foot_joints.extend([j_idx] * len(pts_j))
                foot_pts_list.append(pts_j)
                covered_joints.add(j_idx)
            if foot_pts_list:
                # Keep all foot hull support points (EMR point_max_rows=None): truncating
                # a flat sole to only its lowest subset lets unconstrained toe/heel corners
                # pitch underground and causes heel-toe seesaw chatter.
                pfloor = PointFloorConstraint(
                    robot,
                    joint_idx=np.asarray(foot_joints, dtype=np.int64),
                    points=np.vstack(foot_pts_list),
                    max_rows=None,
                    gain=cbf_gain,
                    penalty=eff_penalty,
                    margin=float(config.floor_margin),
                )
                if pfloor.max_rows is not None:
                    overflow_constraints.append(pfloor)
                constraints.append(_maybe_cap(pfloor))
                names.append("floor_points")
            if config.floor_body_points:
                body_j_list: list[int] = []
                body_p_list: list[NDArray[np.float64]] = []
                for link, pts in sorted(proxies.body_floor_points.items()):
                    frame = model.link_frames.get(link)
                    if frame is None or len(pts) == 0:
                        continue
                    j_idx, T = frame
                    pts_j = pts @ T[:3, :3].T + T[:3, 3]
                    body_j_list.append(j_idx)
                    body_p_list.append(pts_j)
                    covered_joints.add(j_idx)
                if body_p_list:
                    bfloor = LinkPointFloorConstraint(
                        robot,
                        joint_idx=np.asarray(body_j_list, dtype=np.int64),
                        points=body_p_list,
                        rows_per_link=int(config.floor_body_rows_per_link),
                        gain=cbf_gain,
                        penalty=eff_penalty,
                        margin=float(config.floor_margin),
                    )
                    constraints.append(_maybe_cap(bfloor))
                    names.append("floor_body_points")
            if (
                (not config.floor_body_points or not foot_pts_list)
                and model.has_collision
                and model.floor_sphere_idxs
            ):
                # Cover links without point proxies (e.g. non-foot links when floor_body_points
                # is off, or feet when a URDF had no foot point proxies) with floor spheres.
                k_pad = np.asarray(robot.padded_collision_positions).shape[1]
                flat_idx = np.asarray(robot.collision_slice_indices)
                owners = flat_idx // k_pad
                rem = [i for i in model.floor_sphere_idxs if int(owners[i]) not in covered_joints]
                if rem:
                    constraints.append(
                        _maybe_cap(
                            FloorConstraint(
                                robot,
                                sphere_idxs=np.asarray(rem),
                                max_rows=_FLOOR_MAX_ROWS,
                                gain=cbf_gain,
                                penalty=eff_penalty,
                                margin=float(config.floor_margin),
                            )
                        )
                    )
                    names.append("floor_spheres_remainder")
        elif model.has_collision and model.floor_sphere_idxs:
            constraints.append(
                _maybe_cap(
                    FloorConstraint(
                        robot,
                        sphere_idxs=np.asarray(model.floor_sphere_idxs),
                        max_rows=_FLOOR_MAX_ROWS,
                        gain=cbf_gain,
                        penalty=eff_penalty,
                        margin=float(config.floor_margin),
                    )
                )
            )
            names.append("floor")

    if config.self_collision:
        if config.self_collision_mode == "capsules" and model.proxies is not None:
            proxies = model.proxies
            cap_joints: list[int] = []
            cap_p0: list[NDArray[np.float64]] = []
            cap_p1: list[NDArray[np.float64]] = []
            cap_r: list[float] = []
            link_cap_ids: dict[str, list[int]] = {}
            for link, clist in sorted(proxies.capsules.items()):
                frame = model.link_frames.get(link)
                if frame is None:
                    continue
                j_idx, T = frame
                for cap in clist:
                    link_cap_ids.setdefault(link, []).append(len(cap_joints))
                    cap_joints.append(j_idx)
                    cap_p0.append(T[:3, :3] @ np.asarray(cap.p0, dtype=np.float64) + T[:3, 3])
                    cap_p1.append(T[:3, :3] @ np.asarray(cap.p1, dtype=np.float64) + T[:3, 3])
                    cap_r.append(float(cap.radius))
            pair_idxs: list[tuple[int, int]] = []
            for la, lb in proxies.capsule_pairs:
                if la not in link_cap_ids or lb not in link_cap_ids:
                    continue
                for ia in link_cap_ids[la]:
                    for ib in link_cap_ids[lb]:
                        if cap_joints[ia] != cap_joints[ib]:
                            pair_idxs.append((ia, ib))
            if pair_idxs:
                sc_margin: Any = float(config.self_collision_margin)
                if config.self_collision_zero_pose_clearance:
                    sc_margin = compute_capsule_zero_pose_margins(
                        robot,
                        cap_joints,
                        cap_p0,
                        cap_p1,
                        cap_r,
                        pair_idxs,
                        margin=float(config.self_collision_margin),
                    )
                caps_c = CapsuleSelfCollision(
                    robot,
                    joint_idx=cap_joints,
                    p0=cap_p0,
                    p1=cap_p1,
                    radius=cap_r,
                    pairs=pair_idxs,
                    max_rows=int(config.self_collision_rows),
                    gain=cbf_gain,
                    penalty=eff_penalty,
                    margin=sc_margin,
                )
                overflow_constraints.append(caps_c)
                constraints.append(_maybe_cap(caps_c))
                names.append("self_collision_capsules")
        elif config.self_collision_mode == "links" and model.has_self_collision:
            sc_margin = float(config.self_collision_margin)
            if config.self_collision_zero_pose_clearance:
                q0 = jnp.asarray(robot.default_configuration, dtype=jnp.float64)
                d0 = np.asarray(robot.self_collision_distances(q0), dtype=np.float64)
                sc_margin = np.minimum(float(config.self_collision_margin), d0)
            lpsc = LinkPairSelfCollision(
                robot,
                max_rows=int(config.self_collision_rows),
                gain=cbf_gain,
                penalty=eff_penalty,
                margin=sc_margin,
            )
            overflow_constraints.append(lpsc)
            constraints.append(_maybe_cap(lpsc))
            names.append("self_collision_links")
        elif model.has_self_collision:
            constraints.append(
                _maybe_cap(
                    SelfCollisionConstraint(
                        robot,
                        max_rows=int(config.self_collision_rows),
                        gain=cbf_gain,
                        penalty=eff_penalty,
                        margin=float(config.self_collision_margin),
                    )
                )
            )
            names.append("self_collision")

    if contact_mode != "off":
        from .support import SupportContactConstraint, foot_forward

        if not active_support:
            raise ValueError(
                f"robot {pipeline.robot.preset.name!r}: contact_mode={contact_mode!r} "
                "requires real foot soles, but left/right foot proxies are unavailable"
            )
        constraint = SupportContactConstraint(
            robot,
            active_support,
            side_indices=active_side_idxs,
            forward_dirs=foot_forward(robot, active_support, pipeline.robot.preset.forward_axis),
            contact_key="support_tangent_w",
            rolling_tangent_scale=1.0,
            # Preserve the original two-step flat calibration for every K:
            # 2 * 0.60 m/s approach and 2 * 0.01 m/s tangential allowance.
            max_approach_speed=1.20,
            tangent_speed=0.02,
            steps_per_frame=k_steps,
            gain=plant_gain,
            dt=dt,
            gain_dt_cap=cap_eta,
            floor_z=float(config.floor_margin),
            scale_sq=scale_sq,
        )
        constraint.hierarchical = contact_mode == "hierarchical"
        constraints.append(constraint)
        names.append(
            "support_contact_hierarchical" if contact_mode == "hierarchical" else "support_contact"
        )

    eff_fast_qp = bool(config.fast_qp and config.packed_tape)
    if config.fast_qp and not config.packed_tape:
        _log.warning(
            "robot %r: fast_qp=True with packed_tape=False would evaluate the ruiz=True "
            "fallback unconditionally under device_vmap; disabling fast_qp when packed_tape=False",
            pipeline.robot.preset.name,
        )
    sc_corr_steps = int(config.self_collision_correction_steps)
    sc_corr_tol = float(config.self_collision_correction_tol)
    use_accel_solver = (
        k_steps > 1
        or eff_root_smooth > 0.0
        or eff_sca_smooth > 0.0
        or eff_accel > 0.0
        or has_no_slip_task
        or contact_mode != "off"
        or sc_corr_steps > 0
        or eff_fast_qp
        or bool(config.packed_tape)
    )
    if use_accel_solver:
        solver = make_accel_smooth_solver(
            robot,
            tasks,
            constraints,
            regularization=eff_reg,
            damping=eff_damping,
            solver_tol=float(config.solver_tol),
            root_smooth_weight=eff_root_smooth,
            sca_smooth_weight=eff_sca_smooth,
            accel_weight=eff_accel,
            fast_qp=eff_fast_qp,
        )
    else:
        solver = DiffIKSolver(
            robot,
            tasks,
            constraints,
            regularization=eff_reg,
            damping=eff_damping,
            solver_tol=float(config.solver_tol),
        )

    pelvis = next(
        (i for i, e in enumerate(entries) if e.canonical_name in ("hips", "pelvis")), None
    )
    q_default = np.asarray(robot.default_configuration, dtype=float).copy()
    q_default[:3] = 0.0
    q_default[3:7] = (1.0, 0.0, 0.0, 0.0)
    joints0 = np.zeros(len(lower))
    outside = (joints0 < lower) | (joints0 > upper)
    joints0[outside] = 0.5 * (lower[outside] + upper[outside])
    q_default[robot.nq_floating :] = joints0

    def initial_q(frame):
        q = jnp.asarray(q_default)
        if pelvis is None:
            return q.at[:3].set(jnp.mean(frame["pos"], axis=0))
        q = q.at[:3].set(frame["pos"][pelvis])
        return q.at[3:7].set(rmat_to_quat_wxyz(frame["rmat"][pelvis]))

    global_ik = (
        GlobalIKSolver(solver, num_samples=int(config.global_ik_samples))
        if config.global_ik_init
        else None
    )
    if eff_root_smooth > 0.0 or eff_sca_smooth > 0.0 or eff_accel > 0.0:
        retargeter = make_accel_smooth_retargeter(
            solver,
            lambda frame: frame,
            initial_q,
            steps_per_frame=k_steps,
            sca_decay=float(config.sca_decay),
            sc_correction_steps=sc_corr_steps,
            sc_correction_tol=sc_corr_tol,
            converge_max_iters=int(config.converge_max_iters),
            converge_dt=gp.converge_dt,
            global_ik_init=global_ik,
        )
    elif use_accel_solver:
        retargeter = make_multi_step_retargeter(
            solver,
            lambda frame: frame,
            initial_q,
            steps_per_frame=k_steps,
            sc_correction_steps=sc_corr_steps,
            sc_correction_tol=sc_corr_tol,
            converge_max_iters=int(config.converge_max_iters),
            converge_dt=gp.converge_dt,
            global_ik_init=global_ik,
        )
    else:
        retargeter = Retargeter(
            solver,
            lambda frame: frame,
            initial_q,
            converge_max_iters=int(config.converge_max_iters),
            global_ik_init=global_ik,
        )
    has_rich_diag = hasattr(retargeter, "retarget_clip_with_diagnostics")
    single_fn = (
        jax.jit(lambda frames: retargeter.retarget_clip_with_diagnostics(frames, dt))
        if has_rich_diag
        else jax.jit(lambda frames: retargeter.retarget_clip(frames, dt))
    )
    return _Solver(
        model=model,
        retargeter=retargeter,
        dt=dt,
        num_entries=len(entries),
        pelvis_index=pelvis,
        constraints=tuple(names),
        single=single_fn,
        overflow_constraints=tuple(overflow_constraints),
        resolved_qp_weights=resolved_weights,
        has_no_slip_task=has_no_slip_task,
        contact_mode=config.contact_mode,
        has_rich_diagnostics=has_rich_diag,
        use_packed_tape=bool(config.packed_tape and has_rich_diag),
        steps_per_frame=k_steps,
    )


def _smooth_settings(pipeline: FraxPipeline, model: FraxRobotModel) -> tuple[float, NDArray | None]:
    """Weight and per-joint mask of the mid-range filter (``(0, None)`` when off)."""
    config = pipeline.frax_config
    weight = (
        float(pipeline.config.smooth_joint_filter_weight)
        if config.midpoint_weight is None
        else float(config.midpoint_weight)
    )
    if weight <= 0.0:
        return 0.0, None
    return weight, _smooth_joint_mask(pipeline, model)


def _solver_for(pipeline: FraxPipeline, entries: tuple[IKMappingEntry, ...], fps: float) -> _Solver:
    model = pipeline.frax_model
    smooth_weight, smooth_mask = _smooth_settings(pipeline, model)
    task_scale_key: float | None = None
    if pipeline.frax_config.scale_normalize_weights:
        _, d_scale = _configured_position_weights(pipeline, entries)
        task_scale_key = round(d_scale * _HHTOOLS_REFERENCE_TASK_SCALE, 9)
    feet_cfg = (
        pipeline.robot.preset.feet
        if isinstance(getattr(pipeline.robot.preset, "feet", None), dict)
        else {}
    )
    foot_links_key = (
        (
            str(feet_cfg.get("left_contact_link") or ""),
            str(feet_cfg.get("right_contact_link") or ""),
        )
        if pipeline.frax_config.stance_contact
        else None
    )
    # Heel/toe selection bakes a world heading into each foot's rest frame.
    # Presets sharing a URDF need not agree about that heading.
    heading = None
    if pipeline.frax_config.contact_mode != "off":
        from .support import support_heading

        heading = support_heading(pipeline.robot.preset.forward_axis)
    # Post-solve window_repair and pre-solve target smoothing do not change the compiled
    # per-frame solver; exclude them from _SOLVER_CACHE key to avoid needless recompilation.
    solver_cfg_key = replace(
        pipeline.frax_config,
        input_rot_smooth_sigma_s=0.0,
        flat_shank_axis_blend=0.0,
        support_liftoff_velocity_weight=float(
            pipeline.frax_config.support_liftoff_velocity_weight > 0
        ),
        window_repair=False,
        window_repair_weak_support=False,
        window_repair_lazy_qp=False,
        window_repair_ankle_jerk_weight=0.0,
        window_repair_causes="constraint",
        window_repair_detect_mps3=1350.0,
        window_repair_detect_deg_per_s3=270_000.0,
        _explicit_fields=frozenset(),
    )
    key = (
        model.cache_key,
        solver_cfg_key,
        round(float(pipeline.config.max_joint_velocity), 9),
        round(float(fps), 6),
        tuple(
            (
                e.canonical_name,
                e.t_body_link,
                e.r_body_link,
                tuple(round(float(x), 9) for x in e.t_offset),
            )
            for e in entries
        ),
        smooth_weight,
        None if smooth_mask is None else tuple(round(float(x), 9) for x in smooth_mask),
        task_scale_key,
        foot_links_key,
        heading,
    )
    with _CACHE_LOCK:
        solver = _SOLVER_CACHE.get(key)
        if solver is not None:
            _SOLVER_CACHE.move_to_end(key)
            return solver
        solver = _build_solver(pipeline, model, entries, fps, smooth_weight, smooth_mask)
        _SOLVER_CACHE[key] = solver
        while len(_SOLVER_CACHE) > _MAX_CACHED_SOLVERS:
            _SOLVER_CACHE.popitem(last=False)
    return solver


def _rotation_matrices(quat_xyzw: NDArray) -> NDArray:
    from scipy.spatial.transform import Rotation

    q = np.asarray(quat_xyzw, dtype=float).reshape(-1, 4).copy()
    norms = np.linalg.norm(q, axis=1)
    bad = ~np.isfinite(norms) | (norms < 1e-9)
    q[bad] = (0.0, 0.0, 0.0, 1.0)
    return Rotation.from_quat(q).as_matrix().reshape(*quat_xyzw.shape[:-1], 3, 3)


def _discover_robot_shank_axes(
    robot: URDFRobotModel,
    entries: tuple[IKMappingEntry, ...],
) -> dict[str, NDArray[np.float64]]:
    """Return ``{side: unit_shank_axis}`` in each knee ``r_body_link`` frame from URDF topology.

    Walks the URDF actuated chain from each knee link to the **first** downstream actuated
    ankle joint (e.g. ``ankle_pitch``, not ``ankle_roll``) so the axis is strictly rigid in
    the knee link frame.
    """
    urdf_path = getattr(getattr(robot, "preset", None), "urdf_path", None)
    if urdf_path is None or not Path(urdf_path).is_file():
        return {}
    from hhtools.retarget.frax_backend.flat_shank import _SHANK_AXIS_MIN_LENGTH_M
    from hhtools.robot.kinematics import KinematicModel

    kin = KinematicModel.from_urdf(Path(urdf_path))
    actuated = {j.name for j in getattr(robot, "actuated_joints", ())}
    by_canon: dict[str, list[IKMappingEntry]] = {}
    for entry in entries:
        by_canon.setdefault(entry.canonical_name, []).append(entry)

    axes: dict[str, NDArray[np.float64]] = {}
    for side in ("left", "right"):
        k_entries = by_canon.get(f"{side}_knee", [])
        a_entries = by_canon.get(f"{side}_ankle", [])
        if len(k_entries) != 1 or len(a_entries) != 1:
            continue
        ke, ae = k_entries[0], a_entries[0]
        knee_r_link = ke.r_body_link
        knee_t_link = ke.t_body_link
        ankle_link = ae.t_body_link
        if not knee_r_link or not knee_t_link or not ankle_link:
            continue
        if ankle_link in (knee_r_link, knee_t_link):
            continue
        chain = _urdf_actuated_chain_links(
            kin,
            actuated,
            knee_r_link,
            ankle_link,
            include_proximal_joint=False,
            include_distal_joint=True,
        )
        if not chain:
            continue
        if knee_t_link != knee_r_link:
            chain_t = _urdf_actuated_chain_links(
                kin,
                actuated,
                knee_t_link,
                ankle_link,
                include_proximal_joint=False,
                include_distal_joint=True,
            )
            if not chain_t or chain_t[0] != chain[0]:
                continue
        first_link, _first_joint = chain[0]
        if kin.joint_type_for_child.get(first_link, "fixed") not in ("revolute", "continuous"):
            continue
        p_knee_raw = kin.rest_positions.get(knee_t_link)
        p_first_raw = kin.rest_positions.get(first_link)
        r_knee_raw = kin.rest_rotations.get(knee_r_link)
        if p_knee_raw is None or p_first_raw is None or r_knee_raw is None:
            continue
        p_knee = np.asarray(p_knee_raw, dtype=np.float64)
        p_first = np.asarray(p_first_raw, dtype=np.float64)
        r_knee = np.asarray(r_knee_raw, dtype=np.float64)
        if not (
            np.all(np.isfinite(p_knee))
            and np.all(np.isfinite(p_first))
            and np.all(np.isfinite(r_knee))
        ):
            continue
        v_local = r_knee.T @ (p_first - p_knee)
        norm = float(np.linalg.norm(v_local))
        if not math.isfinite(norm) or norm < _SHANK_AXIS_MIN_LENGTH_M:
            continue
        axes[side] = v_local / norm
    return axes


def _smooth_target_rotations_so3(
    rmat: NDArray[np.float64],
    *,
    fps: float,
    sigma_s: float,
    n_init: int,
    n_real: int,
    pelvis_col: int | None,
) -> NDArray[np.float64]:
    """Zero-phase physical-time Gaussian filter on target orientations in SO(3).

    Smooths only the real motion slice ``[n_init : n_init + n_real]`` in sign-continuous
    quaternion space (with pelvis capped at ``0.015 s`` so fast flips/spins never lag),
    then mirrors boundary frames into init/stabilization padding.
    """
    if sigma_s <= 0.0 or n_real < 5 or fps <= 0.0:
        return rmat
    sigma_body = float(sigma_s) * float(fps)
    if sigma_body < 0.25:
        return rmat
    from scipy.ndimage import gaussian_filter1d
    from scipy.spatial.transform import Rotation

    from hhtools.core.math import quaternion as Q

    out = np.asarray(rmat, dtype=np.float64).copy()
    sl = slice(n_init, n_init + n_real)
    n_joints = out.shape[1]
    pelvis_sigma_s = min(float(sigma_s), 0.015)

    for col in range(n_joints):
        sig_f = (pelvis_sigma_s if col == pelvis_col else float(sigma_s)) * float(fps)
        if sig_f < 0.25:
            continue
        mats = out[sl, col]
        if not np.all(np.isfinite(mats)):
            continue
        quats = Rotation.from_matrix(mats).as_quat()  # (T, 4) xyzw
        quats = np.asarray(Q.ensure_continuous(quats), dtype=np.float64)
        sm = gaussian_filter1d(quats, sigma=sig_f, axis=0, mode="nearest")
        norms = np.linalg.norm(sm, axis=1, keepdims=True)
        good = np.isfinite(norms[:, 0]) & (norms[:, 0] > 1e-9)
        if np.all(good):
            sm = sm / norms
            out[sl, col] = Rotation.from_quat(sm).as_matrix()
        elif np.any(good):
            sm_fixed = quats.copy()
            sm_fixed[good] = sm[good] / norms[good]
            out[sl, col] = Rotation.from_quat(sm_fixed).as_matrix()

    if n_init > 0:
        out[:n_init] = out[n_init : n_init + 1]
    if n_init + n_real < out.shape[0]:
        out[n_init + n_real :] = out[n_init + n_real - 1 : n_init + n_real]
    return out


def _pad_frames(frames: dict[str, NDArray], length: int) -> dict[str, NDArray]:
    n = next(iter(frames.values())).shape[0]
    if n >= length:
        return frames
    return {
        k: np.concatenate([v, np.repeat(v[-1:], length - n, axis=0)]) for k, v in frames.items()
    }


def _pad_real_clip_array(arr: NDArray, n_init: int, n_stab: int) -> NDArray:
    """Edge-repeat a real-frame array across ``n_init`` warm-up and ``n_stab`` tail frames."""
    if n_init <= 0 and n_stab <= 0:
        return arr
    pre_blk = np.repeat(arr[:1], n_init, axis=0) if n_init > 0 else arr[:0]
    post_blk = np.repeat(arr[-1:], n_stab, axis=0) if n_stab > 0 else arr[:0]
    return np.concatenate([pre_blk, arr, post_blk], axis=0)


@dataclass
class _ClipJob:
    """One clip between the shared front half and the shared back half."""

    motion: Motion
    prepared: PreparedIKTargets
    ik_mapping: IKMapping
    source_format: str
    frames: dict[str, NDArray]
    pre_solve_datum_shift_m: float = 0.0
    has_credible_foot_stance: bool | None = None
    promoted_shoulder_r_body: dict[str, tuple[str, str]] | None = None
    flat_shank_axis_deg: dict[str, float] | None = None


class FraxPipeline(IKPipelineBase):
    """Human → robot retarget with the FRAX differential-IK solver.

    Drop-in alternative to
    :class:`~hhtools.retarget.newton_basic.pipeline.NewtonBasicPipeline`:
    same constructor arguments plus ``frax_config``, same ``run`` /
    ``run_batch`` / ``scale_only`` results.  ``PipelineConfig.ik_iterations``,
    ``joint_limit_weight`` and the ground-collision options are Newton-only;
    FRAX enforces joint limits and the floor as constraints instead.

    Args:
        robot: Loaded robot.
        scaler_config / feet_stabilizer_config / pipeline_config /
            human_height / source_to_canonical: As for the Newton pipeline.
        frax_config: Solver options.  Defaults to the robot's
            ``retarget.frax`` block in ``robot.yaml``.
    """

    def __init__(
        self,
        robot: URDFRobotModel,
        *,
        scaler_config: ScalerConfig,
        feet_stabilizer_config: FeetStabilizerConfig | None = None,
        pipeline_config: PipelineConfig | None = None,
        human_height: float = 1.7,
        source_to_canonical: dict[str, str] | None = None,
        frax_config: FraxConfig | None = None,
        is_r2r: bool = False,
    ) -> None:
        self._jax_state = configure_jax()
        self._is_r2r = bool(is_r2r)
        self._init_shared(
            robot,
            scaler_config=scaler_config,
            feet_stabilizer_config=feet_stabilizer_config,
            pipeline_config=pipeline_config,
            human_height=human_height,
            source_to_canonical=source_to_canonical,
        )
        if self._is_r2r:
            if frax_config is not None:
                hmode = getattr(frax_config, "hand_retarget_mode", "off")
                if hmode != "off":
                    raise ValueError(
                        "hand_retarget_mode is only supported for H2R retargeting, not R2R "
                        f"(got {hmode!r})"
                    )
                self.frax_config = frax_config
            else:
                preset_cfg = frax_config_for_preset(robot.preset)
                self.frax_config = (
                    preset_cfg.with_overrides(hand_retarget_mode="off")
                    if preset_cfg.hand_retarget_mode != "off"
                    else preset_cfg
                )
        else:
            self.frax_config = (
                frax_config if frax_config is not None else frax_config_for_preset(robot.preset)
            )
        use_emr_constraints = (
            self.frax_config.floor and self.frax_config.floor_mode == "points"
        ) or (
            self.frax_config.self_collision and self.frax_config.self_collision_mode == "capsules"
        )
        use_phase2 = (
            self.frax_config.steps_per_frame > 1
            or self.frax_config.arm_frames
            or self.frax_config.stance_contact
            or self.frax_config.no_slip_weight > 0.0
            or self.frax_config.plant_weight > 0.0
            or self.frax_config.root_smooth_weight > 0.0
            or self.frax_config.sca_smooth_weight > 0.0
            or self.frax_config.accel_weight > 0.0
            or self.frax_config.scale_normalize_weights
        )
        self._frax_preprocess_policy = None
        self._frax_postprocess_policy = None
        if self.frax_config.profile != "legacy":
            self._frax_preprocess_policy = preprocess_policy_for_profile(
                self.frax_config.profile,
                is_r2r=self._is_r2r,
                contact_lock_enabled=bool(self.frax_config.stance_contact),
                arm_frames_enabled=bool(self.frax_config.arm_frames),
            )
            self._frax_postprocess_policy = postprocess_policy_for_profile(
                self.frax_config.profile,
                use_emr_constraints=use_emr_constraints,
            )
        elif use_emr_constraints or use_phase2:
            self._frax_preprocess_policy = PreprocessPolicy(
                enable_feet_stabilizer=not bool(self.frax_config.stance_contact),
                enable_arm_frames=bool(self.frax_config.arm_frames) and not self._is_r2r,
                enable_stance_target_lock=bool(self.frax_config.stance_contact),
            )
            self._frax_postprocess_policy = postprocess_policy_for_profile(
                "legacy",
                use_emr_constraints=use_emr_constraints,
            )
        self._body_labels = [link.name for link in robot.links]
        mapping = resolve_ik_map(robot.preset, self._body_labels)
        if not mapping.entries:
            raise ValueError(f"robot preset {robot.preset.name!r} has no usable ik_map")
        # Keep full body-collision geometry until a motion's actual active hand sides are known.
        self.frax_model = _frax_model_for(robot, self.frax_config, active_hand_sides=frozenset())
        self._last_active_frax_model = self.frax_model
        self._discovered_hand_specs: dict[str, Any] | None = None
        self._init_ik_mapping(mapping)
        self._shoulder_r_body_promotions: dict[str, tuple[str, str]] = (
            _discover_shoulder_r_body_promotions(
                self.robot, self.frax_model, self.ik_mapping.entries
            )
            if (self.frax_config.promote_shoulder_r_body and not self._is_r2r)
            else {}
        )
        used = {e.t_body_link for e in self.ik_mapping.entries}
        used |= {e.r_body_link for e in self.ik_mapping.entries}
        used |= {dst for _old, dst in self._shoulder_r_body_promotions.values()}
        missing = sorted(used - set(self.frax_model.link_frames))
        if missing:
            raise ValueError(
                f"robot {robot.preset.name!r}: ik_map links not in the URDF: {missing}"
            )
        self._last_stats: dict[str, object] = {}
        self._snap_lock = threading.Lock()
        self._active_has_credible_foot_stance: bool | None = None
        self._last_proxy_sole_grounded: bool = False
        self._foot_ground_deficit_m: float = _foot_descendant_ground_deficit_m(
            self.robot, self.frax_model, self.frax_config
        )
        foot_support_sides = _foot_support_points_by_side(self.robot, self.frax_model)
        self._ankle_target_to_sole_z_by_side, self._sole_radius_by_side = _sole_dimensions(
            self.frax_model, self.ik_mapping.entries, foot_support_sides
        )
        has_foot_support = any(s is not None for s in foot_support_sides)
        if not has_foot_support:
            self.frax_config = self.frax_config.without_sole_proxies(robot.preset.name)
        has_sole_datum = any(z is not None for z in self._ankle_target_to_sole_z_by_side)

        # Keep FeetStabilizer active if stance_contact was requested but foot proxies
        # or ankle-to-sole datum are unavailable (never leave a robot with neither
        # stabilizer nor proxy ground alignment).
        if (
            self._frax_preprocess_policy is not None
            and not self._frax_preprocess_policy.enable_feet_stabilizer
            and (not has_foot_support or not has_sole_datum)
        ):
            _log.warning(
                "robot %r: foot support proxies or ankle-to-sole datum unavailable; "
                "keeping FeetStabilizer enabled for ground alignment",
                robot.preset.name,
            )
            self._frax_preprocess_policy = replace(
                self._frax_preprocess_policy, enable_feet_stabilizer=True
            )

        self._max_leg_reach: tuple[float | None, float | None] = (
            estimate_robot_max_leg_reach(self.robot)
            if self.frax_config.stance_contact
            else (None, None)
        )
        self._hip_leg_reach: tuple[float | None, float | None] = (
            estimate_robot_hip_leg_reach(self.robot)
            if self.frax_config.stance_contact
            else (None, None)
        )

    # ---- IKPipelineBase contract ---------------------------------------------

    @property
    def _root_coord_count(self) -> int:
        return 7

    @property
    def _joint_coord_count(self) -> int:
        return 7 + len(self.robot.dof_names())

    @property
    def _ik_body_labels(self) -> list[str]:
        return self._body_labels

    @property
    def _used_mjcf(self) -> bool:
        return False

    def _preprocess_source_motion(self, motion: Motion) -> Motion:
        pre = self._frax_preprocess_policy
        if pre is not None and pre.enable_arm_frames:
            rest_pose = getattr(self.scaler_config, "source_rest_pose", None)
            if rest_pose is None and not getattr(self, "_warned_missing_arm_rest_pose", False):
                self._warned_missing_arm_rest_pose = True
                _log.warning(
                    "robot %r: arm_frames enabled without calibrated source_rest_pose "
                    "(e.g. bundled scaler YAML); falling back to clip-estimated rest basis",
                    self.robot.preset.name,
                )
            return apply_bone_arm_rotations(
                motion,
                source_to_canonical=self._source_to_canonical_override,
                rest_pose=rest_pose,
            )
        return motion

    def _preprocess_policy(self):
        return self._frax_preprocess_policy

    def _postprocess_policy(self):
        return self._frax_postprocess_policy

    def _skip_flat_support(self, motion: Motion) -> bool:
        # The low-level IK pipeline can be called directly with scene metadata.
        # Only FraxScenePipeline has the geometry to plan contact on these clips.
        return self.frax_config.contact_mode != "off" and motion_has_scene(motion)

    def _clip_floor_snap_enabled(self, motion: Motion) -> bool:
        return super()._clip_floor_snap_enabled(motion) and not self._skip_flat_support(motion)

    def _apply_clip_floor_snap(self, joint_q_out: NDArray) -> tuple[NDArray, float, bool]:
        """Snap whole clip by a constant Z shift using exact foot-descendant proxies."""
        self._last_proxy_sole_grounded = False
        if (
            not self.frax_config.floor
            or self.frax_config.floor_mode != "points"
            or self.frax_model.proxies is None
            or not self.frax_model.proxies.foot_floor_points
            or joint_q_out.shape[0] == 0
            or self._root_coord_count < 7
        ):
            snapped, delta, applied = super()._apply_clip_floor_snap(joint_q_out)
            # Base helper convention (clip_ground_snap.py): delta = ref_z - ground_z
            # and out[:, 2] = q[:, 2] - delta, so delta > 0 lowers the robot while
            # delta < 0 lifts it.  Preserve genuine flight clips in spheres mode too
            # when stance_contact explicitly determined there is no credible foot
            # stance: block downward shifts (delta > 0), while keeping upward lifts
            # (delta < 0) that resolve underground penetration.
            if (
                applied
                and delta > 0.0
                and self.frax_config.stance_contact
                and self._active_has_credible_foot_stance is False
            ):
                return np.asarray(joint_q_out, dtype=np.float32), 0.0, False
            return snapped, delta, applied

        from hhtools.retarget.clip_ground_snap import (
            UPRIGHT_ROOT_ABOVE_SOLE_M,
            robust_floor_z_from_samples,
        )

        model = self.frax_model
        q_frax = model.frax_q_from_joint_q(joint_q_out)
        with self._snap_lock:
            prog = getattr(self, "_proxy_floor_snap_prog", None)
            has_body = bool(getattr(self, "_proxy_floor_snap_has_body", False))
            if prog is None:
                foot_joints: list[int] = []
                foot_pts_list: list[NDArray[np.float64]] = []
                for link, pts in sorted(model.proxies.foot_floor_points.items()):
                    frame = model.link_frames.get(link)
                    if frame is None or len(pts) == 0:
                        continue
                    j_idx, T = frame
                    foot_joints.extend([j_idx] * len(pts))
                    foot_pts_list.append(pts @ T[:3, :3].T + T[:3, 3])
                if not foot_pts_list:
                    return super()._apply_clip_floor_snap(joint_q_out)

                body_joints: list[int] = []
                body_pts_list: list[NDArray[np.float64]] = []
                if self.frax_config.floor_body_points:
                    for link, pts in sorted(model.proxies.body_floor_points.items()):
                        frame = model.link_frames.get(link)
                        if frame is None or len(pts) == 0:
                            continue
                        j_idx, T = frame
                        body_joints.extend([j_idx] * len(pts))
                        body_pts_list.append(pts @ T[:3, :3].T + T[:3, 3])

                robot = model.robot
                fj = jnp.asarray(np.asarray(foot_joints, dtype=np.int64))
                fp = jnp.asarray(np.vstack(foot_pts_list), dtype=jnp.float64)
                has_body = len(body_pts_list) > 0
                bj = jnp.asarray(np.asarray(body_joints, dtype=np.int64)) if has_body else fj
                bp = jnp.asarray(np.vstack(body_pts_list), dtype=jnp.float64) if has_body else fp

                def _min_z(q_row):
                    tfs = robot.joint_to_world_transforms(q_row)
                    f_z = jnp.min(jnp.sum(tfs[fj, 2, :3] * fp, axis=1) + tfs[fj, 2, 3])
                    b_z = (
                        jnp.min(jnp.sum(tfs[bj, 2, :3] * bp, axis=1) + tfs[bj, 2, 3])
                        if has_body
                        else jnp.asarray(jnp.inf, dtype=f_z.dtype)
                    )
                    return jnp.stack([f_z, b_z])

                prog = RowProgram(_min_z, (np.zeros((model.nq,), dtype=np.float64),), block=64)
                self._proxy_floor_snap_prog = prog
                self._proxy_floor_snap_has_body = has_body
            min_zs = np.asarray(prog(np.asarray(q_frax, dtype=np.float64)), dtype=np.float64)
        foot_min_z = min_zs[:, 0]
        body_min_z = min_zs[:, 1]

        root_z = np.asarray(joint_q_out[:, 2], dtype=np.float64)
        upright = (root_z - foot_min_z) >= float(UPRIGHT_ROOT_ABOVE_SOLE_M)
        has_upright = bool(np.any(upright))
        credible_stance = self._active_has_credible_foot_stance
        target_z = float(self.frax_config.floor_margin)

        # Preserve genuine flight clips (no credible foot stance) and fully prone/lying
        # clips (no upright frames): never apply a downward snap that erases flight or
        # shoves a prone torso into the floor; only lift upward if geometry penetrates.
        if not has_upright or (self.frax_config.stance_contact and credible_stance is False):
            min_geom = float(np.min(foot_min_z))
            if has_body:
                body_floor = float(np.min(body_min_z))
                if np.isfinite(body_floor):
                    min_geom = min(min_geom, body_floor)
            shift = max(0.0, target_z - min_geom)
        else:
            samples = foot_min_z[upright]
            if bool(getattr(self.config, "clip_floor_snap_robust", False)):
                ref_z = float(robust_floor_z_from_samples(samples))
            else:
                ref_z = float(np.min(samples))
            shift = target_z - ref_z
            # Only guard downward foot shifts against pushing non-foot body links below
            # floor_margin, without ever overriding upright filtering or robust snapping.
            if has_body and shift < 0.0:
                body_floor = float(np.min(body_min_z))
                if np.isfinite(body_floor):
                    shift = max(shift, min(0.0, target_z - body_floor))
        out_f32 = np.asarray(joint_q_out, dtype=np.float32)
        if not np.isfinite(shift):
            return out_f32, 0.0, False
        is_flight = bool(self.frax_config.stance_contact and credible_stance is False)
        grounded = (not is_flight) and (has_upright or shift > 1e-6)
        if grounded:
            self._last_proxy_sole_grounded = True
        if abs(shift) < 1e-6:
            return out_f32, 0.0, grounded
        snapped = out_f32.copy()
        snapped[:, 2] = (np.asarray(joint_q_out[:, 2], dtype=np.float64) + shift).astype(np.float32)
        return snapped, float(shift), True

    def execution_provenance(self) -> dict[str, object]:
        return _execution_provenance(self._jax_state)

    def _result_meta(
        self,
        *,
        clip_floor_snap_m: float,
        clip_floor_snap_applied: bool = False,
    ) -> dict[str, object]:
        meta = super()._result_meta(
            clip_floor_snap_m=clip_floor_snap_m,
            clip_floor_snap_applied=clip_floor_snap_applied,
        )
        meta.pop("ik_iterations", None)
        meta["frax"] = self.frax_summary()
        from hhtools.core.grounding import FLIGHT_PRESERVED_META_KEY, SOLE_GROUNDED_META_KEY

        if (
            self.frax_config.stance_contact
            and self._last_stats.get("has_credible_foot_stance") is False
        ):
            meta[FLIGHT_PRESERVED_META_KEY] = True
        elif self._last_proxy_sole_grounded:
            meta[SOLE_GROUNDED_META_KEY] = True
        return meta

    def frax_summary(self) -> dict[str, object]:
        """Solver settings and the latest solve's timings, for ``RetargetedMotion.meta``."""
        model = self.frax_model
        cfg = self.frax_config
        summary: dict[str, object] = {
            "frax_version": _frax_version(),
            "profile": cfg.profile,
            "is_r2r": self._is_r2r,
            "regularization": cfg.regularization,
            "joint_regularization": dict(cfg.joint_regularization),
            "damping": cfg.damping,
            "floor": cfg.floor,
            "floor_margin": cfg.floor_margin,
            "floor_mode": cfg.floor_mode,
            "floor_body_points": cfg.floor_body_points,
            "floor_body_rows_per_link": cfg.floor_body_rows_per_link,
            "self_collision": cfg.self_collision,
            "self_collision_mode": cfg.self_collision_mode,
            "self_collision_rows": cfg.self_collision_rows,
            "self_collision_margin": cfg.self_collision_margin,
            "self_collision_zero_pose_clearance": cfg.self_collision_zero_pose_clearance,
            "cbf_gain_dt_cap": cfg.cbf_gain_dt_cap,
            "steps_per_frame": cfg.steps_per_frame,
            "arm_frames": cfg.arm_frames,
            "stance_contact": cfg.stance_contact,
            "contact_mode": cfg.contact_mode,
            "contact_speed_fade_mps": cfg.contact_speed_fade_mps,
            "support_liftoff_velocity_weight": cfg.support_liftoff_velocity_weight,
            "window_repair_weak_support": cfg.window_repair_weak_support,
            "window_repair_lazy_qp": cfg.window_repair_lazy_qp,
            "window_repair_ankle_jerk_weight": cfg.window_repair_ankle_jerk_weight,
            "flat_shank_axis_blend": cfg.flat_shank_axis_blend,
            "flat_shank_axis_deg": {},
            "contact_speed_thresh_mps": cfg.contact_speed_thresh_mps,
            "self_collision_correction_steps": cfg.self_collision_correction_steps,
            "self_collision_correction_tol": cfg.self_collision_correction_tol,
            "profile_rev": 2,
            "no_slip_weight": cfg.no_slip_weight,
            "plant_weight": cfg.plant_weight,
            "root_smooth_weight": cfg.root_smooth_weight,
            "sca_smooth_weight": cfg.sca_smooth_weight,
            "accel_weight": cfg.accel_weight,
            "sca_decay": cfg.sca_decay,
            "scale_normalize_weights": cfg.scale_normalize_weights,
            "input_rot_smooth_sigma_s": cfg.input_rot_smooth_sigma_s,
            "promote_shoulder_r_body": cfg.promote_shoulder_r_body,
            "topology_joint_damping": cfg.topology_joint_damping,
            "promoted_shoulder_r_body": {},
            "fast_qp": cfg.fast_qp,
            "packed_tape": cfg.packed_tape,
            "hand_retarget_mode": cfg.hand_retarget_mode,
            "constraints": list(self._last_stats.get("constraints", ())),
            "collision_source": model.collision_source,
            "collision_spheres": model.num_collision_spheres,
            "floor_spheres": len(model.floor_sphere_idxs),
            "self_collision_pairs": model.num_self_collision_pairs,
            "global_ik_init": cfg.global_ik_init,
            "cpu_devices": int(self._jax_state.get("device_count", 1)),
            **{k: v for k, v in self._last_stats.items() if k != "constraints"},
        }
        if self._frax_preprocess_policy is not None:
            summary["preprocess_policy"] = self._frax_preprocess_policy.to_dict()
        if self._frax_postprocess_policy is not None:
            summary["postprocess_policy"] = self._frax_postprocess_policy.to_dict()
        if model.proxies is not None:
            summary["proxy_meta"] = dict(model.proxies.meta)
        return summary

    # ---- solve -----------------------------------------------------------------

    def _objective_weights(
        self,
        entries: tuple[IKMappingEntry, ...],
        prepared: PreparedIKTargets,
        source_format: str,
        *,
        promoted_shoulder_canons: frozenset[str] = frozenset(),
    ) -> tuple[NDArray, NDArray]:
        """Per-frame ``(T, M)`` position and rotation weights, with Newton's rules."""
        T = prepared.ik_targets.shape[0]
        w_pos, derived_scale = _configured_position_weights(self, entries)
        disable_rot = prepared.position_only or self.config.disable_rotation_objectives
        pelvis_rot_floor = _POSITION_ONLY_PELVIS_ROT_WEIGHT * derived_scale
        hips_reduced_target = _HIPS_REDUCED_WEIGHT * derived_scale
        emr_shoulder_rot_floor = 0.5 * derived_scale
        emr_shoulder_min_eligible = 0.05 * derived_scale
        raw_ik_map = getattr(self.robot.preset, "ik_map", None) or {}

        w_rot = np.zeros(len(entries))
        for i, e in enumerate(entries):
            is_pelvis = e.canonical_name in ("hips", "pelvis")
            raw_spec = raw_ik_map.get(e.canonical_name)
            has_explicit_slot_r_weight = isinstance(raw_spec, dict) and "r_weight" in raw_spec
            if disable_rot:
                # Position-only sources: heading tracking rests on the pelvis.
                w_rot[i] = max(e.r_weight, pelvis_rot_floor) if is_pelvis else 0.0
            elif source_format == "glb" and e.canonical_name == "chest":
                # GLB spine maps to hips + chest; two rotation targets over-twist the waist.
                w_rot[i] = 0.0
            elif (
                e.canonical_name in promoted_shoulder_canons
                and not has_explicit_slot_r_weight
                and float(e.r_weight) >= emr_shoulder_min_eligible
                and self.frax_config.arm_frames
            ):
                # Distal 3-DoF shoulder r_body tracks humerus roll+yaw at elbow-matched weight
                # scaled by derived_scale to preserve Invariant 1 homogeneity, while respecting
                # explicit per-slot r_weight and small custom weights (< 0.05 * derived_scale).
                w_rot[i] = max(float(e.r_weight), emr_shoulder_rot_floor)
            else:
                w_rot[i] = e.r_weight
        W_pos = np.tile(w_pos, (T, 1))
        W_rot = np.tile(w_rot, (T, 1))
        pelvis = next(
            (i for i, e in enumerate(entries) if e.canonical_name in ("hips", "pelvis")), None
        )
        drop = prepared.hand_ground_drop
        if pelvis is not None and drop is not None and len(drop):
            n = min(len(drop), T)
            d = np.asarray(drop[:n], dtype=float)
            blend = np.clip(d / 0.10, 0.0, 1.0)
            # Let the hands carry the body: loosen the pelvis position target.
            W_pos[:n, pelvis] = np.where(
                d > 0.01,
                w_pos[pelvis] * (1.0 - blend) + hips_reduced_target * blend,
                w_pos[pelvis],
            )
        return W_pos, W_rot

    def _clip_job(
        self, motion: Motion, prepared: PreparedIKTargets, source_format: str
    ) -> _ClipJob:
        entries = self.ik_mapping.entries
        eff_mapping = self.ik_mapping
        shoulder_rebase: dict[int, NDArray[np.float64]] = {}
        promoted_canons: set[str] = set()
        applied_promotions: dict[str, tuple[str, str]] = {}
        cal_q = getattr(self.scaler_config, "_calibrated_joint_q", None)
        if self._shoulder_r_body_promotions and isinstance(cal_q, dict):
            # On rigs where first-wins scaler aliases map *_shoulder to a clavicle while the
            # elbow's parent is a distinct humerus bone (e.g. GLB b_l_shoulder vs b_l_arm),
            # skip distal r_body promotion on those colliding sides so the robot humerus does
            # not chase a clavicle orientation target.
            colliding_shoulders = shoulder_alias_collision_sides(
                motion, source_to_canonical=self._source_to_canonical_override
            )
            cal_rot_links = getattr(self.scaler_config, "_calibration_rot_links", None)
            if not isinstance(cal_rot_links, dict):
                cal_rot_links = {}
            body_to_idx = {name.split("/")[-1]: i for i, name in enumerate(self._body_labels)}
            model = self.frax_model
            robot_f = model.robot
            q_cal = np.asarray(robot_f.default_configuration, dtype=np.float64).copy()
            q_cal[:3] = 0.0
            q_cal[3:7] = (1.0, 0.0, 0.0, 0.0)
            for idx_a, jname in enumerate(robot_f.joint_names[model.nv_floating :]):
                if jname in cal_q:
                    val = float(cal_q[jname])
                    if np.isfinite(val):
                        q_cal[robot_f.nq_floating + idx_a] = val
            tfs_cal = np.asarray(
                robot_f.joint_to_world_transforms(jnp.asarray(q_cal, dtype=jnp.float64)),
                dtype=np.float64,
            )
            new_entries: list[IKMappingEntry] = []
            for col, entry in enumerate(entries):
                promo = self._shoulder_r_body_promotions.get(entry.canonical_name)
                if promo is None or entry.canonical_name in colliding_shoulders:
                    new_entries.append(entry)
                    continue
                old_link, new_link = promo
                src_link = str(cal_rot_links.get(entry.canonical_name) or old_link)
                if src_link not in model.link_frames:
                    src_link = old_link
                if src_link in model.link_frames and new_link in model.link_frames:
                    j_old, T_old = model.link_frames[src_link]
                    j_new, T_new = model.link_frames[new_link]
                    R_old = tfs_cal[j_old, :3, :3] @ T_old[:3, :3]
                    R_new = tfs_cal[j_new, :3, :3] @ T_new[:3, :3]
                    shoulder_rebase[col] = R_old.T @ R_new
                    new_r_idx = body_to_idx.get(new_link, entry.r_body_index)
                    new_entries.append(replace(entry, r_body_link=new_link, r_body_index=new_r_idx))
                    promoted_canons.add(entry.canonical_name)
                    applied_promotions[entry.canonical_name] = (old_link, new_link)
                else:
                    new_entries.append(entry)
            if promoted_canons:
                entries = tuple(new_entries)
                eff_mapping = replace(self.ik_mapping, entries=entries)

        targets = np.asarray(prepared.ik_targets, dtype=float).copy()
        W_pos, W_rot = self._objective_weights(
            entries,
            prepared,
            source_format,
            promoted_shoulder_canons=frozenset(promoted_canons),
        )
        n_total = targets.shape[0]
        n_init = int(prepared.n_init)
        n_stab = int(prepared.n_stab)
        n_real = n_total - n_init - n_stab
        cfg = self.frax_config
        pre = self._frax_preprocess_policy
        pelvis_col = next(
            (i for i, e in enumerate(entries) if e.canonical_name in ("hips", "pelvis")),
            None,
        )

        # Phase 2 stance contact detection & C^2 target locking (with leg-reach attenuation).
        contact_w_padded: NDArray[np.float64] | None = None
        plant_w_padded: NDArray[np.float64] | None = None
        support_mode_padded: NDArray[np.int32] | None = None
        tangent_w_padded: NDArray[np.float64] | None = None
        any_contacts_real: NDArray[np.bool_] | None = None
        ankle_contacts_real: NDArray[np.bool_] | None = None
        floor_samples: NDArray[np.bool_] | None = None
        targets_modified = False
        la_col = next(
            (i for i, e in enumerate(entries) if e.canonical_name == "left_ankle"),
            None,
        )
        ra_col = next(
            (i for i, e in enumerate(entries) if e.canonical_name == "right_ankle"),
            None,
        )
        lh_col = next(
            (i for i, e in enumerate(entries) if e.canonical_name == "left_hip"),
            None,
        )
        rh_col = next(
            (i for i, e in enumerate(entries) if e.canonical_name == "right_hip"),
            None,
        )
        skip_support = self._skip_flat_support(motion)
        if skip_support:
            # Keep the same frame fields as flat jobs in a packed batch, with
            # no stance locks, no tangential/normal rows and no lift-off edges.
            contact_w_padded = np.zeros((n_total, 2), dtype=np.float64)
            plant_w_padded = np.zeros_like(contact_w_padded)
            support_mode_padded = np.full((n_total, 2), SUPPORT_SWING, dtype=np.int32)
        elif cfg.stance_contact:
            use_contact_plan = cfg.contact_mode != "off"
            ankle_pos, toe_pos = extract_source_foot_positions(
                motion,
                source_to_canonical=self._source_to_canonical_override,
                is_r2r=self._is_r2r,
            )
            if ankle_pos is not None and n_real > 0 and ankle_pos.shape[0] == n_real:
                from hhtools.core.grounding import (
                    R2R_SOURCE_SOLE_THICKNESS_META_KEY,
                    declared_source_floor_z_world,
                )

                raw_d_src = (
                    motion.meta.get(R2R_SOURCE_SOLE_THICKNESS_META_KEY)
                    if isinstance(getattr(motion, "meta", None), dict)
                    else None
                )
                max_ank_cap = 0.11
                source_sole_depth = None
                if raw_d_src is not None:
                    try:
                        d_src_val = float(raw_d_src)
                    except (TypeError, ValueError):
                        d_src_val = float("nan")
                    if np.isfinite(d_src_val) and d_src_val >= 0.0:
                        # Respect measured source sole depth (e.g. tall-sole R2R robots)
                        # while retaining margin for legacy-floating source trajectories.
                        source_sole_depth = d_src_val
                        max_ank_cap = max(max_ank_cap, d_src_val + 0.06)
                modes = detect_foot_contact_modes(
                    ankle_pos,
                    fps=float(motion.framerate),
                    toe_pos=toe_pos,
                    floor_z=0.0,
                    max_ankle_above_floor=max_ank_cap,
                )
                any_contacts_real = modes.any_contact
                ankle_contacts_real = modes.ankle_contact
                if use_contact_plan:
                    # Build support mode and normal confidence before leg-reach attenuation so
                    # long strides can release XY anchors without losing vertical support.
                    contact_plan = build_foot_contact_plan(
                        modes,
                        fps=float(motion.framerate),
                        ankle_pos=ankle_pos,
                        toe_pos=toe_pos,
                        floor_z=0.0,
                        max_ankle_above_floor=max_ank_cap,
                    )
                    any_contacts_real = contact_plan.any_contact
                    ankle_contacts_real = contact_plan.ankle_contact
                    plant_w_padded = _pad_real_clip_array(
                        contact_plan.normal_confidence, n_init, n_stab
                    )
                    support_mode_padded = _pad_real_clip_array(
                        contact_plan.support_mode, n_init, n_stab
                    )
                if (
                    self._is_r2r
                    and source_sole_depth is not None
                    and not np.any(any_contacts_real)
                    and declared_source_floor_z_world(motion) is not None
                ):
                    floor_samples = r2r_floor_samples(
                        ankle_pos, sole_depth=source_sole_depth, fps=float(motion.framerate)
                    )
                pushoff_gate = (
                    pushoff_speed_gate(
                        ankle_pos,
                        fps=float(motion.framerate),
                        toe_pos=toe_pos,
                        speed_thresh=float(cfg.contact_speed_thresh_mps),
                        speed_fade=float(cfg.contact_speed_fade_mps),
                    )
                    if float(cfg.contact_speed_fade_mps) > 0.0
                    else None
                )
                cw_real = contact_weights(
                    any_contacts_real,
                    fps=float(motion.framerate),
                    gate=pushoff_gate,
                )

                if use_contact_plan:
                    # An unreachable ankle anchor can release while the local pivot stays still.
                    # Honour source push-off independently of the reach attenuation below.
                    tangent_w_padded = _pad_real_clip_array(cw_real, n_init, n_stab)
                if pre is not None and pre.enable_stance_target_lock:
                    locked_real, reach_w_real = lock_stance_targets(
                        targets[n_init : n_init + n_real],
                        foot_indices=(la_col, ra_col),
                        pelvis_index=pelvis_col,
                        hip_indices=(lh_col, rh_col),
                        contacts=ankle_contacts_real,
                        fps=float(motion.framerate),
                        max_leg_reach=self._max_leg_reach,
                        hip_leg_reach=self._hip_leg_reach,
                        gate=pushoff_gate,
                        return_reach_weights=True,
                    )
                    targets[n_init : n_init + n_real] = locked_real
                    if n_init > 0:
                        targets[:n_init] = locked_real[:1]
                    if n_stab > 0:
                        targets[n_init + n_real :] = locked_real[-1:]
                    targets_modified = True
                    # Release NoSlipTask in lockstep with reach attenuation so long strides
                    # or cross-height R2R never drag the pelvis.
                    cw_real = cw_real * reach_w_real

                contact_w_padded = _pad_real_clip_array(cw_real, n_init, n_stab)
            else:
                _log.warning(
                    "motion %r: stance_contact enabled but source ankle positions unavailable "
                    "(n_real=%d); skipping contact locking and NoSlip weights",
                    motion.name,
                    n_real,
                )
                contact_w_padded = np.zeros((n_total, 2), dtype=np.float64)
                if use_contact_plan:
                    plant_w_padded = np.zeros((n_total, 2), dtype=np.float64)
                    support_mode_padded = np.full((n_total, 2), SUPPORT_SWING, dtype=np.int32)

        # Ground-datum Z alignment:
        # * When FeetStabilizer is disabled (EMR Phase 2), align credible stance frames
        #   using each side's own zero-pose ankle-target-to-sole proxy offset so the true
        #   sole lands at ``z = floor_margin`` during the QP solve without erasing genuine
        #   airborne/flight clips (which keep z_shift = 0 and declared datum).
        # * When FeetStabilizer ran (Phase 1 / legacy), keep the Phase 1 sole-deficit lift.
        z_shift = 0.0
        has_credible_foot_stance: bool | None = None
        feet_stab_skipped = pre is not None and not pre.enable_feet_stabilizer
        sole_offsets = self._ankle_target_to_sole_z_by_side
        if (
            not skip_support
            and feet_stab_skipped
            and any(z is not None for z in sole_offsets)
            and n_real > 0
            and (la_col is not None or ra_col is not None)
        ):
            real_slice = targets[n_init : n_init + n_real]
            sole_z_samples: list[NDArray[np.float64]] = []
            # Stationary contacts take priority. A sliding R2R source may
            # still have measured soles on the declared ground plane.
            for mask_cand in (ankle_contacts_real, any_contacts_real, floor_samples):
                if mask_cand is None:
                    continue
                for side_idx, col in enumerate((la_col, ra_col)):
                    off_z = sole_offsets[side_idx]
                    if col is None or off_z is None:
                        continue
                    side_mask = mask_cand[:, side_idx]
                    if np.any(side_mask):
                        sole_z_samples.append(real_slice[side_mask, col, 2] - float(off_z))
                if sole_z_samples:
                    break
            if sole_z_samples:
                pooled_sole = np.concatenate(sole_z_samples)
                finite_sole = pooled_sole[np.isfinite(pooled_sole)]
                if finite_sole.size > 0:
                    z_sole_base = (
                        float(np.percentile(finite_sole, 5))
                        if finite_sole.size >= 5
                        else float(np.min(finite_sole))
                    )
                    z_shift = float(cfg.floor_margin) - z_sole_base
                    has_credible_foot_stance = True
                else:
                    has_credible_foot_stance = False
            else:
                has_credible_foot_stance = False
        elif not skip_support and not feet_stab_skipped and self._foot_ground_deficit_m > 1e-3:
            z_shift = float(self._foot_ground_deficit_m)

        pos = np.ascontiguousarray(targets[:, :, 0:3]).copy()
        eff_prepared = prepared
        if abs(z_shift) > 1e-4 or targets_modified:
            if abs(z_shift) > 1e-4:
                pos[:, :, 2] += z_shift
                targets[:, :, 2] += z_shift
            lifted_trace = (
                pos[n_init : n_init + n_real].astype(np.float32, copy=True)
                if prepared.solved_target_positions is not None and n_real > 0
                else None
            )
            eff_prepared = replace(
                prepared,
                ik_targets=targets,
                solved_target_positions=lifted_trace,
            )
        rmat = _rotation_matrices(targets[:, :, 3:7])
        if shoulder_rebase:
            for col, q_rebase in shoulder_rebase.items():
                rmat[:, col] = rmat[:, col] @ q_rebase
        flat_shank_axis_deg = {}
        if (
            cfg.flat_shank_axis_blend > 0
            and cfg.profile == "emr"
            and cfg.contact_mode == "support"
            and not skip_support
            and not prepared.position_only
            and not self.config.disable_rotation_objectives
        ):
            from hhtools.retarget.frax_backend.flat_shank import align_shank_targets

            rmat, flat_shank_axis_deg = align_shank_targets(
                rmat,
                targets=targets,
                weights=W_rot,
                entries=entries,
                motion=motion,
                n_init=n_init,
                n_real=n_real,
                source_quat=getattr(self.scaler_config, "source_body_quat", None),
                aliases=self._source_to_canonical_override,
                robot_axes=_discover_robot_shank_axes(self.robot, entries),
                blend=cfg.flat_shank_axis_blend,
            )
        if float(cfg.input_rot_smooth_sigma_s) > 0.0 and n_real >= 5:
            rmat = _smooth_target_rotations_so3(
                rmat,
                fps=float(motion.framerate),
                sigma_s=float(cfg.input_rot_smooth_sigma_s),
                n_init=n_init,
                n_real=n_real,
                pelvis_col=pelvis_col,
            )
        frames: dict[str, NDArray] = {
            "pos": pos,
            "rmat": rmat,
            "w_pos": W_pos,
            "w_rot": W_rot,
            "root_cap": self._root_caps(motion, prepared, n_total),
        }
        if contact_w_padded is not None:
            frames["contact_w"] = contact_w_padded
            frames["plant_w"] = plant_w_padded if plant_w_padded is not None else contact_w_padded
        if support_mode_padded is not None:
            if cfg.support_liftoff_velocity_weight > 0:
                real = slice(n_init, n_init + n_real)
                lift = np.zeros_like(pos, dtype=np.float64)
                lift[real] = _liftoff_xy_reference(
                    pos[real],
                    support_mode_padded[real],
                    (la_col, ra_col),
                    float(motion.framerate),
                    cfg.steps_per_frame,
                    cfg.support_liftoff_velocity_weight,
                )
                frames["liftoff_xy"] = lift
            # An unreachable horizontal anchor can still roll on a local pivot.
            # Release support only beyond vertical reach, after ground alignment.
            # Allow even a fully pointed toe by using the outer proxy radius.
            vertical_gate = np.ones((n_total, 2), dtype=np.float64)
            for side, hip in enumerate((lh_col, rh_col)):
                if hip is None:
                    continue
                reach = self._hip_leg_reach[side]
                radius = self._sole_radius_by_side[side]
                if reach is None or radius is None:
                    continue
                hip_offset = np.linalg.norm(entries[hip].t_offset)
                max_z = float(cfg.floor_margin) + reach + radius + hip_offset
                x = np.clip((pos[:, hip, 2] - max_z) / (0.05 * reach), 0.0, 1.0)
                vertical_gate[:, side] = 1.0 - x * x * (3.0 - 2.0 * x)
            frames["contact_w"] = frames["contact_w"] * vertical_gate
            frames["plant_w"] = frames["plant_w"] * vertical_gate
            frames["support_mode"] = support_mode_padded
            frames["support_tangent_w"] = (
                tangent_w_padded * vertical_gate
                if tangent_w_padded is not None
                else frames["contact_w"]
            )
        if cfg.root_smooth_weight > 0.0 or cfg.sca_smooth_weight > 0.0 or cfg.accel_weight > 0.0:
            root_vel_ref = np.zeros((n_total, 3), dtype=np.float64)
            if pelvis_col is not None and n_total > 1:
                pelvis_pos = pos[:, pelvis_col, :].copy()
                if cfg.profile == "emr" and n_real >= 5:
                    sig_p = 0.03 * float(motion.framerate)
                    if sig_p >= 0.25:
                        from scipy.ndimage import gaussian_filter1d

                        sl_real = slice(n_init, n_init + n_real)
                        pelvis_pos[sl_real] = gaussian_filter1d(
                            pelvis_pos[sl_real], sigma=sig_p, axis=0, mode="nearest"
                        )
                        if n_init > 0:
                            pelvis_pos[:n_init] = pelvis_pos[n_init : n_init + 1]
                        if n_init + n_real < n_total:
                            pelvis_pos[n_init + n_real :] = pelvis_pos[
                                n_init + n_real - 1 : n_init + n_real
                            ]
                root_vel_ref[1:] = np.diff(pelvis_pos, axis=0) * float(motion.framerate)
            frames["root_vel_ref"] = root_vel_ref
        return _ClipJob(
            motion=motion,
            prepared=eff_prepared,
            ik_mapping=eff_mapping,
            source_format=source_format,
            frames=frames,
            pre_solve_datum_shift_m=float(z_shift),
            has_credible_foot_stance=has_credible_foot_stance,
            promoted_shoulder_r_body=applied_promotions,
            flat_shank_axis_deg=flat_shank_axis_deg,
        )

    def _root_caps(self, motion: Motion, prepared: PreparedIKTargets, n: int) -> NDArray:
        """``(n,)`` root angular speed cap (rad/s) into each solver frame.

        The finalizer's per-frame caps on the real frames; its fixed floor on
        the warm-up and stabilisation frames, which repeat the first and last
        targets.
        """
        caps = np.full(n, self._root_angular_speed_floor(), dtype=float)
        n_init = int(prepared.n_init)
        real = n - n_init - int(prepared.n_stab)
        if real > 1:
            caps[n_init + 1 : n_init + real] = self._root_angular_speed_caps(
                real, float(motion.framerate), prepared.source_root_quat
            )
        return caps

    def _padded_length(self, n: int) -> int:
        bucket = max(1, int(self.frax_config.frame_bucket))
        return max(bucket, -(-n // bucket) * bucket)

    def _maybe_window_repair(
        self,
        solver: _Solver,
        q: NDArray[np.float64],
        job: _ClipJob,
        stats: dict[str, object],
    ) -> NDArray[np.float64]:
        """Run optional Phase 6C 21-frame B-spline SQP pop repair in solver space."""
        if self._skip_flat_support(job.motion):
            stats["contact_mode"] = "off"
            stats["stance_contact"] = False
            stats["window_repair"] = {"enabled": False, "skipped_reason": "scene"}
            return q
        if not self.frax_config.window_repair:
            return q
        from hhtools.retarget.frax_backend.window_repair import (
            WindowRepairSettings,
            repair_solved_trajectory,
        )

        n_total = int(q.shape[0])
        n_init = int(job.prepared.n_init)
        n_stab = int(job.prepared.n_stab)
        valid_range = (n_init, max(n_init, n_total - n_stab))
        ankle_weight = float(self.frax_config.window_repair_ankle_jerk_weight)
        ankle_frames = []
        if ankle_weight and solver.contact_mode != "off":
            # Measure the mapped link origin, independent of tracking offsets
            # and of the material point currently touching the floor.
            sides = {"left_ankle": 0, "right_ankle": 1}
            for entry in job.ik_mapping.entries:
                side = sides.get(entry.canonical_name)
                if side is not None:
                    joint, transform = solver.model.link_frame(entry.t_body_link)
                    origin = tuple(float(v) for v in transform[:3, 3])
                    ankle_frames.append((side, int(joint), origin))
        settings = WindowRepairSettings(
            causes=self.frax_config.window_repair_causes,
            weak_support=self.frax_config.window_repair_weak_support,
            lazy_qp=self.frax_config.window_repair_lazy_qp,
            ankle_jerk_weight=ankle_weight,
            ankle_frames=tuple(ankle_frames),
            detect_mps3=float(self.frax_config.window_repair_detect_mps3),
            detect_deg_per_s3=float(self.frax_config.window_repair_detect_deg_per_s3),
        )
        q_rep, wr_stats = repair_solved_trajectory(
            solver,
            q,
            job.frames,
            float(job.motion.framerate),
            settings=settings,
            valid_range=valid_range,
        )
        stats["window_repair"] = wr_stats
        return q_rep

    def _solve_clip(
        self,
        job: _ClipJob,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> NDArray:
        self._last_proxy_sole_grounded = False
        frames = job.frames
        n = frames["pos"].shape[0]
        _notify(progress_callback, 0, n)
        solver = _solver_for(self, job.ik_mapping.entries, job.motion.framerate)
        if solver.use_packed_tape and solver.has_rich_diagnostics:
            qs_t, diags_t, compile_s, solve_s = solver.run_packed_tape(
                [frames], int(self.frax_config.frame_bucket)
            )
            q = np.asarray(qs_t[0], dtype=np.float64).copy()
            diag = diags_t[0]
            nonfinite_frames = _sanitize_nonfinite_frames(
                q, self.frax_model.robot.default_configuration
            )
            post_overflow = 0 if nonfinite_frames == 0 else solver.count_constraint_overflows(q)
            overflow_count = max(int(diag["solve_overflow_count"]), post_overflow)
            total_nonfinite_fb = max(nonfinite_frames, int(diag["solver_fallback_frames"]))
            init_iters = int(diag["init_iterations"])
            init_fb_int = int(diag["init_fallback"])
            stats: dict[str, object] = {
                "constraints": solver.constraints,
                "compile_s": round(compile_s, 3),
                "solve_s": round(solve_s, 4),
                "solver_frames": n,
                "padded_frames": int(diag["padded_frames"]),
                "tape_block": int(diag["tape_block"]),
                "init_iterations": init_iters,
                "init_converged": (init_fb_int == 0)
                and (init_iters < int(self.frax_config.converge_max_iters)),
                "init_fallback": init_fb_int,
                "qp_converged_ratio": float(diag["qp_converged_ratio"]),
                "qp_max_iterations": int(diag["qp_max_iterations"]),
                "qp_ruiz_fallbacks": int(diag["qp_ruiz_fallbacks"]),
                "qp_ruiz_fallback_rate": float(diag["qp_ruiz_fallback_rate"]),
                "constraint_overflow_count": overflow_count,
                "nonfinite_fallback_frames": total_nonfinite_fb,
                "pre_solve_datum_shift_m": round(float(job.pre_solve_datum_shift_m), 6),
                "has_credible_foot_stance": job.has_credible_foot_stance,
                "promoted_shoulder_r_body": {
                    k: list(v) for k, v in sorted((job.promoted_shoulder_r_body or {}).items())
                },
                "flat_shank_axis_deg": dict(sorted((job.flat_shank_axis_deg or {}).items())),
                **{k: float(diag[k]) for k in _SLACK_KEYS},
                "mean_active_rows": float(diag["mean_active_rows"]),
            }
            if solver.contact_mode == "hierarchical":
                stats.update({k: diag.get(k, 0) for k in _HIERARCHY_COUNTERS})
            if solver.resolved_qp_weights is not None:
                stats["resolved_qp_weights"] = solver.resolved_qp_weights.to_dict()
            q = self._maybe_window_repair(solver, q, job, stats)
            self._last_stats = stats
            _notify(progress_callback, n, n)
            return self.frax_model.joint_q_from_frax_q(q)

        padded = _pad_frames(frames, self._padded_length(n))
        fn, compile_s = solver.compiled_for(padded)
        start = time.perf_counter()
        if solver.has_rich_diagnostics:
            q, infos, init_iters, init_fb, init_ov = fn(padded)
            init_fb_int = int(init_fb)
            init_ov_int = int(init_ov)
        else:
            q, infos, init_iters = fn(padded)
            init_fb_int = 0
            init_ov_int = 0
        q = np.asarray(jax.block_until_ready(q))[:n].copy()
        solve_s = time.perf_counter() - start
        nonfinite_frames = _sanitize_nonfinite_frames(
            q, self.frax_model.robot.default_configuration
        )
        post_overflow = (
            0
            if (solver.has_rich_diagnostics and nonfinite_frames == 0)
            else solver.count_constraint_overflows(q)
        )
        real_steps = max(n - 1, 0)
        converged = np.asarray(infos.qp_converged)[:real_steps]
        init_iters = int(init_iters)
        solver_step_fb = (
            int(np.sum(np.asarray(infos.nonfinite_fallback)[:real_steps]))
            if hasattr(infos, "nonfinite_fallback") and real_steps > 0
            else 0
        )
        solve_step_ov = (
            int(np.sum(np.asarray(infos.overflow_count)[:real_steps]))
            if hasattr(infos, "overflow_count") and real_steps > 0
            else 0
        )
        ruiz_fb_cnt = (
            int(np.sum(np.asarray(infos.qp_ruiz_fallback)[:real_steps]))
            if hasattr(infos, "qp_ruiz_fallback") and real_steps > 0
            else 0
        )
        overflow_count = max(init_ov_int + solve_step_ov, post_overflow)
        total_nonfinite_fb = max(nonfinite_frames, init_fb_int + solver_step_fb)
        stats = {
            "constraints": solver.constraints,
            "compile_s": round(compile_s, 3),
            "solve_s": round(solve_s, 4),
            "solver_frames": n,
            "padded_frames": int(padded["pos"].shape[0]),
            "init_iterations": init_iters,
            "init_converged": (init_fb_int == 0)
            and (init_iters < int(self.frax_config.converge_max_iters)),
            "init_fallback": init_fb_int,
            "qp_converged_ratio": float(converged.mean()) if converged.size else 1.0,
            "qp_max_iterations": int(np.asarray(infos.qp_iters)[:real_steps].max(initial=0)),
            "qp_ruiz_fallbacks": ruiz_fb_cnt,
            "qp_ruiz_fallback_rate": (
                float(ruiz_fb_cnt) / float(real_steps * max(1, solver.steps_per_frame))
                if real_steps > 0
                else 0.0
            ),
            "constraint_overflow_count": overflow_count,
            "nonfinite_fallback_frames": total_nonfinite_fb,
            "pre_solve_datum_shift_m": round(float(job.pre_solve_datum_shift_m), 6),
            "has_credible_foot_stance": job.has_credible_foot_stance,
            "promoted_shoulder_r_body": {
                k: list(v) for k, v in sorted((job.promoted_shoulder_r_body or {}).items())
            },
            "flat_shank_axis_deg": dict(sorted((job.flat_shank_axis_deg or {}).items())),
        }
        if solver.contact_mode == "hierarchical":
            stats.update(_hierarchy_stats(_hierarchy_counts(infos)[:real_steps]))
        if hasattr(infos, "max_slack"):
            stats.update(_slack_stats(_slack_values(infos)[:real_steps]))
        if hasattr(infos, "active_rows"):
            stats["mean_active_rows"] = (
                float(np.mean(np.asarray(infos.active_rows)[:real_steps]))
                if real_steps > 0
                else 0.0
            )
        if solver.resolved_qp_weights is not None:
            stats["resolved_qp_weights"] = solver.resolved_qp_weights.to_dict()
        q = self._maybe_window_repair(solver, q, job, stats)
        self._last_stats = stats
        _notify(progress_callback, n, n)
        return self.frax_model.joint_q_from_frax_q(q)

    def _active_hand_sides_for_motion(self, motion: Motion) -> frozenset[str]:
        """Return robot hand sides that also have valid human hand keypoints on ``motion``."""
        if self._is_r2r or self.frax_config.hand_retarget_mode == "off":
            return frozenset()
        from hhtools.retarget.dexterous.human_hand import extract_human_hand_keypoints
        from hhtools.retarget.dexterous.model import discover_robot_hands

        if self._discovered_hand_specs is None:
            self._discovered_hand_specs = discover_robot_hands(self.robot)
        if not self._discovered_hand_specs:
            return frozenset()
        active: list[str] = []
        for side in ("right", "left"):
            if side not in self._discovered_hand_specs:
                continue
            if extract_human_hand_keypoints(motion, side=side) is not None:
                active.append(side)
        return frozenset(active)

    def _finalize_solved_joint_q(
        self,
        joint_q_all: NDArray,
        motion: Motion,
        prepared: PreparedIKTargets,
    ) -> RetargetedMotion:
        result = super()._finalize_solved_joint_q(joint_q_all, motion, prepared)
        if (
            self._is_r2r
            or self.frax_config.hand_retarget_mode == "off"
            or result.joint_q.shape[0] == 0
        ):
            return result
        from hhtools.retarget.frax_backend.hoi_two_stage import (
            solve_and_merge_hands_for_body_motion,
        )

        merged_q, hand_diag = solve_and_merge_hands_for_body_motion(
            self.robot,
            self.frax_model,
            motion,
            result.joint_q,
            mode=self.frax_config.hand_retarget_mode,
        )
        meta = dict(result.meta)
        meta["hand_retarget"] = hand_diag
        return RetargetedMotion(
            name=result.name,
            joint_q=merged_q,
            sample_rate=result.sample_rate,
            dof_names=result.dof_names,
            root_coord_count=result.root_coord_count,
            meta=meta,
            ik_targets=result.ik_targets,
        )

    def _run_with_active_ik_map(
        self,
        motion: Motion,
        *,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> RetargetedMotion:
        active_sides = self._active_hand_sides_for_motion(motion)
        saved_model = self.frax_model
        saved_stance = self._active_has_credible_foot_stance
        saved_proxy_sole = self._last_proxy_sole_grounded
        self.frax_model = _frax_model_for(
            self.robot, self.frax_config, active_hand_sides=active_sides
        )
        self._last_active_frax_model = self.frax_model
        try:
            prepared = self._prepare_solver_targets(motion)
            job = self._clip_job(motion, prepared, self._active_motion_source_format)
            joint_q_all = self._solve_clip(job, progress_callback)
            self._active_has_credible_foot_stance = job.has_credible_foot_stance
            self._last_proxy_sole_grounded = False
            result = self._finalize_solved_joint_q(joint_q_all, motion, job.prepared)
            res_meta = getattr(result, "meta", None)
            if isinstance(res_meta, dict) and isinstance(res_meta.get("frax"), dict):
                res_meta["frax"]["hand_excluded_sides"] = sorted(active_sides)
            return result
        finally:
            self._active_has_credible_foot_stance = saved_stance
            self._last_proxy_sole_grounded = saved_proxy_sole
            self.frax_model = saved_model

    def run_many(self, motions) -> list[RetargetedMotion]:
        """Retarget motions one at a time (see :meth:`run_batch` for the parallel path)."""
        return [self.run(m) for m in motions]

    def run_batch(
        self,
        motions: list[Motion],
        *,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> list[RetargetedMotion]:
        """Retarget several motions, spreading clips across the CPU devices.

        Each clip gets the same front half, solve and back half as :meth:`run`
        (unlike the Newton batch path, hands-on-ground weighting and the
        per-clip IK policy are kept).  ``progress_callback(done, total)``
        counts clips.
        """
        if not motions:
            return []
        if len(motions) == 1:
            saved_format = self._active_motion_source_format
            try:
                return [self.run(motions[0], progress_callback=progress_callback)]
            finally:
                self._active_motion_source_format = saved_format

        total = len(motions)
        results: list[RetargetedMotion | None] = [None] * total
        jobs: list[tuple[int, _ClipJob]] = []
        _notify(progress_callback, 0, total)
        for i, raw in enumerate(motions):
            motion = self._normalize_input_motion(raw)
            source_format = str(getattr(motion, "source_format", "") or "").lower()
            if motion.num_frames == 0:
                results[i] = self._empty_result(motion)
                continue
            saved_format = self._active_motion_source_format
            restore = None
            try:
                self._active_motion_source_format = source_format
                restore = self._push_motion_ik_policy(motion)
                prepared = self._prepare_solver_targets(motion)
                jobs.append((i, self._clip_job(motion, prepared, source_format)))
            finally:
                self._active_motion_source_format = saved_format
                if restore is not None:
                    self.ik_mapping = restore

        groups: dict[tuple, list[tuple[int, _ClipJob, frozenset[str]]]] = {}
        for i, job in jobs:
            active_sides = self._active_hand_sides_for_motion(job.motion)
            key = (
                tuple((e.canonical_name, e.r_body_link) for e in job.ik_mapping.entries),
                round(job.motion.framerate, 6),
                tuple(sorted(active_sides)),
            )
            groups.setdefault(key, []).append((i, job, active_sides))

        done = total - len(jobs)
        for members in groups.values():
            first = members[0][1]
            group_sides = members[0][2]
            saved_model = self.frax_model
            self.frax_model = _frax_model_for(
                self.robot, self.frax_config, active_hand_sides=group_sides
            )
            self._last_active_frax_model = self.frax_model
            try:
                solver = _solver_for(self, first.ik_mapping.entries, first.motion.framerate)
                qs, clip_diags, compile_s, solve_s = solver.run_offline_with_diagnostics(
                    [job.frames for _, job, _ in members],
                    int(self.frax_config.frame_bucket),
                )
                for (i, job, _sides), q, diag in zip(members, qs, clip_diags, strict=True):
                    q_arr = np.asarray(q, dtype=np.float64).copy()
                    nonfinite_frames = _sanitize_nonfinite_frames(
                        q_arr, self.frax_model.robot.default_configuration
                    )
                    post_overflow = (
                        0
                        if (diag is not None and nonfinite_frames == 0)
                        else solver.count_constraint_overflows(q_arr)
                    )
                    if diag is not None:
                        overflow_count = max(int(diag["solve_overflow_count"]), post_overflow)
                        total_fb = max(nonfinite_frames, int(diag["solver_fallback_frames"]))
                    else:
                        overflow_count = post_overflow
                        total_fb = nonfinite_frames
                    batch_stats: dict[str, object] = {
                        "constraints": solver.constraints,
                        "compile_s": round(compile_s, 3),
                        "batch_solve_s": round(max(0.0, solve_s - compile_s), 4),
                        "batch_clips": len(members),
                        "solver_frames": int(job.frames["pos"].shape[0]),
                        "constraint_overflow_count": overflow_count,
                        "nonfinite_fallback_frames": total_fb,
                        "pre_solve_datum_shift_m": round(float(job.pre_solve_datum_shift_m), 6),
                        "has_credible_foot_stance": job.has_credible_foot_stance,
                        "promoted_shoulder_r_body": {
                            k: list(v)
                            for k, v in sorted((job.promoted_shoulder_r_body or {}).items())
                        },
                        "flat_shank_axis_deg": dict(
                            sorted((job.flat_shank_axis_deg or {}).items())
                        ),
                    }
                    if diag is not None:
                        batch_stats["padded_frames"] = diag["padded_frames"]
                        batch_stats["init_iterations"] = diag["init_iterations"]
                        batch_stats["init_converged"] = (int(diag["init_fallback"]) == 0) and (
                            int(diag["init_iterations"]) < int(self.frax_config.converge_max_iters)
                        )
                        batch_stats["init_fallback"] = diag["init_fallback"]
                        batch_stats["qp_converged_ratio"] = diag["qp_converged_ratio"]
                        batch_stats["qp_max_iterations"] = diag["qp_max_iterations"]
                        if solver.contact_mode == "hierarchical":
                            batch_stats.update({k: diag.get(k, 0) for k in _HIERARCHY_COUNTERS})
                        if "qp_ruiz_fallbacks" in diag:
                            batch_stats["qp_ruiz_fallbacks"] = diag["qp_ruiz_fallbacks"]
                        if "qp_ruiz_fallback_rate" in diag:
                            batch_stats["qp_ruiz_fallback_rate"] = diag["qp_ruiz_fallback_rate"]
                        if "tape_block" in diag:
                            batch_stats["tape_block"] = diag["tape_block"]
                        batch_stats.update({k: diag[k] for k in _SLACK_KEYS})
                        batch_stats["mean_active_rows"] = diag["mean_active_rows"]
                    if solver.resolved_qp_weights is not None:
                        batch_stats["resolved_qp_weights"] = solver.resolved_qp_weights.to_dict()
                    q_arr = self._maybe_window_repair(solver, q_arr, job, batch_stats)
                    self._last_stats = batch_stats
                    saved_mapping, saved_format = self.ik_mapping, self._active_motion_source_format
                    saved_stance = self._active_has_credible_foot_stance
                    saved_proxy_sole = self._last_proxy_sole_grounded
                    self.ik_mapping, self._active_motion_source_format = (
                        job.ik_mapping,
                        job.source_format,
                    )
                    self._active_has_credible_foot_stance = job.has_credible_foot_stance
                    self._last_proxy_sole_grounded = False
                    try:
                        res_i = self._finalize_solved_joint_q(
                            self.frax_model.joint_q_from_frax_q(q_arr), job.motion, job.prepared
                        )
                        res_meta = getattr(res_i, "meta", None)
                        if isinstance(res_meta, dict) and isinstance(res_meta.get("frax"), dict):
                            res_meta["frax"]["hand_excluded_sides"] = sorted(group_sides)
                        results[i] = res_i
                    finally:
                        self.ik_mapping, self._active_motion_source_format = (
                            saved_mapping,
                            saved_format,
                        )
                        self._active_has_credible_foot_stance = saved_stance
                        self._last_proxy_sole_grounded = saved_proxy_sole
                    done += 1
                    _notify(progress_callback, done, total)
            finally:
                self.frax_model = saved_model
        return [
            r if r is not None else self._empty_result(m)
            for r, m in zip(results, motions, strict=True)
        ]


def _sole_dimensions(
    model: FraxRobotModel,
    entries: tuple[IKMappingEntry, ...],
    sides: tuple[tuple[NDArray[np.int64], NDArray[np.float64]] | None, ...],
) -> tuple[tuple[float | None, float | None], tuple[float | None, float | None]]:
    """Per-side ankle height at rest and maximum ankle-to-proxy radius in metres."""
    if not any(side is not None for side in sides):
        return (None, None), (None, None)
    q0 = jnp.asarray(model.robot.default_configuration, dtype=jnp.float64)
    tfs0 = np.asarray(model.robot.joint_to_world_transforms(q0), dtype=np.float64)
    by_canon = {e.canonical_name: e for e in entries}
    offsets: list[float | None] = [None, None]
    radii: list[float | None] = [None, None]
    for side_idx, side in enumerate(("left", "right")):
        side_sup = sides[side_idx]
        if side_sup is None:
            continue
        entry = by_canon.get(f"{side}_ankle")
        if entry is None:
            continue
        frame = model.link_frames.get(entry.t_body_link)
        if frame is None:
            continue
        j_t, T_t = frame
        p_t_local = T_t[:3, :3] @ np.asarray(entry.t_offset, dtype=np.float64) + T_t[:3, 3]
        ankle = tfs0[j_t, :3, :3] @ p_t_local + tfs0[j_t, :3, 3]
        fj, fp = side_sup
        points = np.einsum("nab,nb->na", tfs0[fj, :3, :3], fp) + tfs0[fj, :3, 3]
        if np.isfinite(points).all() and np.isfinite(ankle).all():
            offsets[side_idx] = float(ankle[2] - np.min(points[:, 2]))
            radii[side_idx] = float(np.max(np.linalg.norm(points - ankle, axis=1)))
    return (offsets[0], offsets[1]), (radii[0], radii[1])


def _foot_descendant_ground_deficit_m(
    robot: URDFRobotModel,
    model: FraxRobotModel,
    config: FraxConfig,
) -> float:
    """Positive vertical gap (m) when a foot descendant sole sits below ``feet.*_contact_link``.

    ``HumanToRobotScaler`` references the floor to ``feet.*_contact_link`` (e.g.
    an ankle gimbal link on some auto-scaffolded URDFs such as Unitree H2 where
    ``ankle_pitch_link`` sits 5 cm below ``ankle_roll_link``). Lifting all IK
    targets uniformly by this constant deficit before solving keeps hips and feet
    aligned with the true descendant sole enforced by :class:`PointFloorConstraint`.
    """
    if not (config.floor and config.floor_mode == "points" and model.proxies is not None):
        return 0.0
    foot_pts = model.proxies.foot_floor_points
    if not foot_pts:
        return 0.0
    preset = robot.preset
    feet = preset.feet if isinstance(getattr(preset, "feet", None), dict) else {}
    ik_map = dict(preset.ik_map or {})
    contact_links: set[str] = set()
    for side in ("left", "right"):
        link = feet.get(f"{side}_contact_link") or ik_map.get(f"{side}_ankle")
        if isinstance(link, dict):
            link = link.get("t_body") or link.get("link") or link.get("body")
        if link:
            contact_links.add(str(link))
    if not contact_links:
        return 0.0

    q0 = jnp.asarray(model.robot.default_configuration, dtype=jnp.float64)
    tfs0 = np.asarray(model.robot.joint_to_world_transforms(q0), dtype=np.float64)

    def _link_min_z(lname: str, pts: NDArray[np.float64]) -> float | None:
        frame = model.link_frames.get(lname)
        if frame is None or len(pts) == 0:
            return None
        j_idx, T = frame
        pts_j = pts @ T[:3, :3].T + T[:3, 3]
        return float(np.min(pts_j @ tfs0[j_idx, 2, :3] + tfs0[j_idx, 2, 3]))

    all_zs = [z for ln, pts in foot_pts.items() if (z := _link_min_z(ln, pts)) is not None]
    origin = np.zeros((1, 3), dtype=np.float64)
    contact_zs = []
    for ln in contact_links:
        pts = foot_pts.get(ln)
        z = _link_min_z(ln, pts if pts is not None and len(pts) > 0 else origin)
        if z is not None:
            contact_zs.append(z)
    if not all_zs or not contact_zs:
        return 0.0
    deficit = min(contact_zs) - min(all_zs)
    return float(deficit) if np.isfinite(deficit) and deficit > 1e-3 else 0.0


def _sanitize_nonfinite_frames(q: NDArray[np.float64], q_default: Any) -> int:
    """Replace any non-finite solver frame in-place with the last finite frame."""
    bad = ~np.all(np.isfinite(q), axis=1)
    count = int(np.sum(bad))
    if count == 0:
        return 0
    fallback = np.asarray(q_default, dtype=np.float64)
    for t in np.flatnonzero(bad):
        q[t] = q[t - 1] if t > 0 else fallback
    _log.warning("FRAX solver produced %d non-finite frame(s); applied last-finite fallback", count)
    return count


_SLACK_KEYS = ("max_slack", "safety_max_slack", "contact_max_slack")


def _slack_values(infos: Any) -> NDArray:
    total = np.asarray(infos.max_slack)
    safety = getattr(infos, "safety_max_slack", total)
    contact = getattr(infos, "contact_max_slack", np.zeros_like(total))
    return np.stack((total, safety, contact), axis=-1)


def _slack_stats(values: NDArray) -> dict[str, float]:
    return dict(zip(_SLACK_KEYS, map(float, values.max(axis=0, initial=0.0)), strict=True))


_HIERARCHY_COUNTERS = ("qp_hierarchy_attempts", "qp_hierarchy_fallbacks")


def _hierarchy_counts(infos: Any) -> NDArray:
    return np.stack([np.asarray(getattr(infos, k)) for k in _HIERARCHY_COUNTERS], axis=-1)


def _hierarchy_stats(counts: NDArray) -> dict[str, int]:
    """Count substeps in the clip span, excluding tape padding and initialization."""
    return dict(zip(_HIERARCHY_COUNTERS, map(int, counts.sum(axis=0)), strict=True))


def _notify(callback: Callable[[int, int], None] | None, done: int, total: int) -> None:
    # Exceptions propagate on purpose: callers cancel a run by raising from the
    # callback (e.g. ``JobCancelledError``), matching ``FraxScenePipeline``.
    if callback is not None:
        callback(done, total)


def _execution_provenance(state: dict[str, Any]) -> dict[str, object]:
    """``meta["execution_provenance"]`` of a FRAX solve, from :func:`configure_jax`'s state."""
    platform = str(state.get("platform", "unknown"))
    return {
        "backend": "frax",
        "device": str(state.get("device", "unknown")),
        "device_kind": platform if platform in ("cpu", "cuda") else "unknown",
        "precision": "float64" if state.get("x64") else "float32",
        "runtime": "jax",
        "runtime_version": str(state.get("jax_version", "unknown")),
        "solver": f"frax-{_frax_version()}",
        "cuda_graph_requested": False,
        "cuda_graph_used": False,
        "fallback_used": False,
    }


def _frax_version() -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version("frax")
    except PackageNotFoundError:  # pragma: no cover
        return "unknown"
