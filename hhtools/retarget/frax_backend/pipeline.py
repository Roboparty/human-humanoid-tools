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
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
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

from hhtools.core.motion import Motion  # noqa: E402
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
    postprocess_policy_for_profile,
    preprocess_policy_for_profile,
)
from hhtools.retarget.frax_backend.proxies import (  # noqa: E402
    CapsuleSpec,
    RobotGeometryProxies,
    build_robot_geometry_proxies,
)
from hhtools.retarget.frax_backend.solvers import make_capped_gain_constraint  # noqa: E402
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

    def linearize(self, q, ref):
        J, v_des, _ = super().linearize(q, ref)
        return J, v_des, jnp.repeat(ref[self.w_key], 3)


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
    ):
        self.robot = robot
        directions = _root_speed_directions()
        self.G = np.zeros((len(directions), robot.nv))
        self.G[:, 3:6] = directions  # frax floating-base velocity: (linear, angular)
        self.num_rows = len(directions)
        self.cap_key = cap_key
        self.penalty = penalty
        # Not used by ``rows``: frax reads every term's gain to size the
        # first-frame convergence step.
        self.gain = float(gain)

    def rows(self, q, ref):
        cap = ref[self.cap_key] / _ROOT_SPEED_POLYTOPE_RADIUS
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
    return (config.floor and config.floor_mode == "points") or (
        config.self_collision and config.self_collision_mode == "capsules"
    )


def _frax_model_for(robot: URDFRobotModel, config: FraxConfig) -> FraxRobotModel:
    """Build (or reuse) the frax model, with collision spheres and/or EMR proxies.

    The key covers everything the model depends on: the URDF content, the
    exported DOF order (``dof_to_frax``), the collision model, and any
    content-addressed EMR geometry proxies.
    """
    preset = robot.preset
    spec = collision_spec_for_robot(robot) if (config.floor or config.self_collision) else None
    proxies: RobotGeometryProxies | None = None
    if _needs_proxies(config):
        proxies = _apply_yaml_proxy_overrides(build_robot_geometry_proxies(robot), spec)
    key = (
        _file_digest(preset.urdf_path),
        tuple(robot.dof_names()),
        None if spec is None else (spec.source, spec.signature()),
        None if proxies is None else proxies.signature(),
    )
    with _CACHE_LOCK:
        model = _MODEL_CACHE.get(key)
        if model is not None:
            _MODEL_CACHE.move_to_end(key)
            return model
        model = build_frax_robot_model(robot, collision=spec, proxies=proxies)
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
    compiled: ProgramCache = field(
        default_factory=lambda: ProgramCache(max_droppable=_MAX_COMPILED_PER_SOLVER)
    )
    compile_seconds: float = 0.0
    offline: OfflineRetargeter | None = None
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

    def run_offline(
        self, frames_list: list[dict[str, NDArray]], bucket: int
    ) -> tuple[list[NDArray], float, float]:
        """Run ``OfflineRetargeter`` under ``offline_lock`` with a bounded compile cache."""
        with self.offline_lock:
            offline = self._ensure_offline(bucket)
            compile_before = float(offline.compile_time)
            start = time.perf_counter()
            try:
                qs = offline(frames_list)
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
            return qs, compile_s, elapsed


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


def _regularization(model: FraxRobotModel, config: FraxConfig) -> NDArray:
    reg = np.full(model.nv, float(config.regularization))
    index = model.robot.joint_name_to_index
    for name, value in config.joint_regularization:
        if name not in index:
            raise ValueError(f"retarget.frax.joint_regularization: unknown joint {name!r}")
        reg[index[name]] = float(value)
    return reg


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
    gain = float(fps)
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
    lower, upper = _actuated_limits(model, config)
    if smooth_weight > 0.0 and smooth_mask is not None:
        smooth = _SmoothJointFilterTask(robot, lower, upper, smooth_mask, smooth_weight, gain)
        if smooth.num_rows:
            tasks.append(smooth)

    # Constraint gains of 1/dt let a joint (or sphere) reach its limit within
    # one frame without overshooting (frax: keep gain * dt <= 1).
    v_max = _velocity_limit(pipeline, model)
    constraints: list[Any] = [
        JointLimits(
            robot,
            q_min=lower,
            q_max=upper,
            v_max=v_max,
            v_min=None if v_max is None else -v_max,
            gain=gain,
        )
    ]
    names = ["joint_limits" + ("" if v_max is None else "+velocity")]
    if float(pipeline.config.max_joint_velocity) > 0.0:
        # Same condition as the finalizer's rate limit, same per-frame cap.
        constraints.append(_RootAngularSpeedLimit(robot, gain))
        names.append("root_angular_speed")
    dt = 1.0 / float(fps)
    cap_eta = float(config.cbf_gain_dt_cap)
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
                    gain=gain,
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
                        gain=gain,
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
                                gain=gain,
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
                        gain=gain,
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
                    gain=gain,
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
                gain=gain,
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
                        gain=gain,
                        margin=float(config.self_collision_margin),
                    )
                )
            )
            names.append("self_collision")

    solver = DiffIKSolver(
        robot,
        tasks,
        constraints,
        regularization=_regularization(model, config),
        damping=float(config.damping),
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
    retargeter = Retargeter(
        solver,
        lambda frame: frame,
        initial_q,
        converge_max_iters=int(config.converge_max_iters),
        global_ik_init=global_ik,
    )
    return _Solver(
        model=model,
        retargeter=retargeter,
        dt=dt,
        num_entries=len(entries),
        pelvis_index=pelvis,
        constraints=tuple(names),
        single=jax.jit(lambda frames: retargeter.retarget_clip(frames, dt)),
        overflow_constraints=tuple(overflow_constraints),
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
    key = (
        model.cache_key,
        pipeline.frax_config,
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


def _pad_frames(frames: dict[str, NDArray], length: int) -> dict[str, NDArray]:
    n = next(iter(frames.values())).shape[0]
    if n >= length:
        return frames
    return {
        k: np.concatenate([v, np.repeat(v[-1:], length - n, axis=0)]) for k, v in frames.items()
    }


@dataclass
class _ClipJob:
    """One clip between the shared front half and the shared back half."""

    motion: Motion
    prepared: PreparedIKTargets
    ik_mapping: IKMapping
    source_format: str
    frames: dict[str, NDArray]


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
    ) -> None:
        self._jax_state = configure_jax()
        self._init_shared(
            robot,
            scaler_config=scaler_config,
            feet_stabilizer_config=feet_stabilizer_config,
            pipeline_config=pipeline_config,
            human_height=human_height,
            source_to_canonical=source_to_canonical,
        )
        self.frax_config = (
            frax_config if frax_config is not None else frax_config_for_preset(robot.preset)
        )
        use_emr_constraints = (
            self.frax_config.floor and self.frax_config.floor_mode == "points"
        ) or (
            self.frax_config.self_collision and self.frax_config.self_collision_mode == "capsules"
        )
        self._frax_preprocess_policy = None
        self._frax_postprocess_policy = None
        if self.frax_config.profile != "legacy" or use_emr_constraints:
            self._frax_preprocess_policy = preprocess_policy_for_profile(
                self.frax_config.profile,
                is_r2r=False,
                contact_lock_enabled=False,
                arm_frames_enabled=False,
            )
            self._frax_postprocess_policy = postprocess_policy_for_profile(
                self.frax_config.profile,
                use_emr_constraints=use_emr_constraints,
            )
        self._body_labels = [link.name for link in robot.links]
        mapping = resolve_ik_map(robot.preset, self._body_labels)
        if not mapping.entries:
            raise ValueError(f"robot preset {robot.preset.name!r} has no usable ik_map")
        self.frax_model = _frax_model_for(robot, self.frax_config)
        self._init_ik_mapping(mapping)
        used = {e.t_body_link for e in self.ik_mapping.entries}
        used |= {e.r_body_link for e in self.ik_mapping.entries}
        missing = sorted(used - set(self.frax_model.link_frames))
        if missing:
            raise ValueError(
                f"robot {robot.preset.name!r}: ik_map links not in the URDF: {missing}"
            )
        self._last_stats: dict[str, object] = {}
        self._snap_lock = threading.Lock()
        self._foot_ground_deficit_m: float = _foot_descendant_ground_deficit_m(
            self.robot, self.frax_model, self.frax_config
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

    def _preprocess_policy(self):
        return self._frax_preprocess_policy

    def _postprocess_policy(self):
        return self._frax_postprocess_policy

    def _apply_clip_floor_snap(self, joint_q_out: NDArray) -> tuple[NDArray, float, bool]:
        """Snap whole clip by a constant Z shift using exact foot-descendant proxies."""
        if (
            not self.frax_config.floor
            or self.frax_config.floor_mode != "points"
            or self.frax_model.proxies is None
            or not self.frax_model.proxies.foot_floor_points
            or joint_q_out.shape[0] == 0
            or self._root_coord_count < 7
        ):
            return super()._apply_clip_floor_snap(joint_q_out)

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
        samples = foot_min_z[upright] if np.any(upright) else foot_min_z
        if bool(getattr(self.config, "clip_floor_snap_robust", False)):
            ref_z = float(robust_floor_z_from_samples(samples))
        else:
            ref_z = float(np.min(samples))
        target_z = float(self.frax_config.floor_margin)
        shift = target_z - ref_z
        # Only guard downward foot shifts against pushing non-foot body links below floor_margin,
        # without ever overriding upright filtering or clip_floor_snap_robust.
        if has_body and shift < 0.0:
            body_floor = float(np.min(body_min_z))
            if np.isfinite(body_floor):
                shift = max(shift, min(0.0, target_z - body_floor))
        out_f32 = np.asarray(joint_q_out, dtype=np.float32)
        if not np.isfinite(shift) or abs(shift) < 1e-6:
            return out_f32, 0.0, False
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
        return meta

    def frax_summary(self) -> dict[str, object]:
        """Solver settings and the latest solve's timings, for ``RetargetedMotion.meta``."""
        model = self.frax_model
        cfg = self.frax_config
        summary: dict[str, object] = {
            "frax_version": _frax_version(),
            "profile": cfg.profile,
            "regularization": cfg.regularization,
            "floor_mode": cfg.floor_mode,
            "floor_body_points": cfg.floor_body_points,
            "self_collision_mode": cfg.self_collision_mode,
            "self_collision_margin": cfg.self_collision_margin,
            "self_collision_zero_pose_clearance": cfg.self_collision_zero_pose_clearance,
            "cbf_gain_dt_cap": cfg.cbf_gain_dt_cap,
            "constraints": list(self._last_stats.get("constraints", ())),
            "collision_source": model.collision_source,
            "collision_spheres": model.num_collision_spheres,
            "floor_spheres": len(model.floor_sphere_idxs),
            "self_collision_pairs": model.num_self_collision_pairs,
            "global_ik_init": cfg.global_ik_init,
            "cpu_devices": int(self._jax_state.get("device_count", 1)),
            **{k: v for k, v in self._last_stats.items() if k != "constraints"},
        }
        if model.proxies is not None:
            summary["proxy_meta"] = dict(model.proxies.meta)
        return summary

    # ---- solve -----------------------------------------------------------------

    def _objective_weights(
        self,
        entries: tuple[IKMappingEntry, ...],
        prepared: PreparedIKTargets,
        source_format: str,
    ) -> tuple[NDArray, NDArray]:
        """Per-frame ``(T, M)`` position and rotation weights, with Newton's rules."""
        from hhtools.robot.retarget_profile import effective_ik_t_weight

        preset = self.robot.preset
        T = prepared.ik_targets.shape[0]
        w_pos = np.asarray(
            [
                effective_ik_t_weight(e.canonical_name, e.t_weight, preset, robot_model=self.robot)
                for e in entries
            ],
            dtype=float,
        )
        disable_rot = prepared.position_only or self.config.disable_rotation_objectives
        w_rot = np.zeros(len(entries))
        for i, e in enumerate(entries):
            is_pelvis = e.canonical_name in ("hips", "pelvis")
            if disable_rot:
                # Position-only sources: heading tracking rests on the pelvis.
                w_rot[i] = max(e.r_weight, _POSITION_ONLY_PELVIS_ROT_WEIGHT) if is_pelvis else 0.0
            elif source_format == "glb" and e.canonical_name == "chest":
                # GLB spine maps to hips + chest; two rotation targets over-twist the waist.
                w_rot[i] = 0.0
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
                w_pos[pelvis] * (1.0 - blend) + _HIPS_REDUCED_WEIGHT * blend,
                w_pos[pelvis],
            )
        return W_pos, W_rot

    def _clip_job(
        self, motion: Motion, prepared: PreparedIKTargets, source_format: str
    ) -> _ClipJob:
        entries = self.ik_mapping.entries
        targets = np.asarray(prepared.ik_targets, dtype=float)
        W_pos, W_rot = self._objective_weights(entries, prepared, source_format)
        pos = np.ascontiguousarray(targets[:, :, 0:3]).copy()
        eff_prepared = prepared
        if self._foot_ground_deficit_m > 1e-3:
            # Align all target heights uniformly with the true foot-descendant sole so the
            # floor barrier does not push feet upward against lower hip targets (leg folding),
            # and lift both solver targets and exported trace positions consistently.
            pos[:, :, 2] += self._foot_ground_deficit_m
            lifted = targets.copy()
            lifted[:, :, 2] += self._foot_ground_deficit_m
            lifted_trace = (
                np.asarray(prepared.solved_target_positions, dtype=np.float32).copy()
                if prepared.solved_target_positions is not None
                else None
            )
            if lifted_trace is not None:
                lifted_trace[:, :, 2] += np.float32(self._foot_ground_deficit_m)
            eff_prepared = replace(
                prepared,
                ik_targets=lifted,
                solved_target_positions=lifted_trace,
            )
        frames = {
            "pos": pos,
            "rmat": _rotation_matrices(targets[:, :, 3:7]),
            "w_pos": W_pos,
            "w_rot": W_rot,
            "root_cap": self._root_caps(motion, prepared, targets.shape[0]),
        }
        return _ClipJob(
            motion=motion,
            prepared=eff_prepared,
            ik_mapping=self.ik_mapping,
            source_format=source_format,
            frames=frames,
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

    def _solve_clip(
        self,
        job: _ClipJob,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> NDArray:
        frames = job.frames
        n = frames["pos"].shape[0]
        _notify(progress_callback, 0, n)
        solver = _solver_for(self, job.ik_mapping.entries, job.motion.framerate)
        padded = _pad_frames(frames, self._padded_length(n))
        fn, compile_s = solver.compiled_for(padded)
        start = time.perf_counter()
        q, infos, init_iters = fn(padded)
        q = np.asarray(jax.block_until_ready(q))[:n].copy()
        solve_s = time.perf_counter() - start
        nonfinite_frames = _sanitize_nonfinite_frames(
            q, self.frax_model.robot.default_configuration
        )
        overflow_count = solver.count_constraint_overflows(q)
        converged = np.asarray(infos.qp_converged)[: max(n - 1, 0)]
        init_iters = int(init_iters)
        self._last_stats = {
            "constraints": solver.constraints,
            "compile_s": round(compile_s, 3),
            "solve_s": round(solve_s, 4),
            "solver_frames": n,
            "padded_frames": int(padded["pos"].shape[0]),
            "init_iterations": init_iters,
            "init_converged": init_iters < int(self.frax_config.converge_max_iters),
            "qp_converged_ratio": float(converged.mean()) if converged.size else 1.0,
            "qp_max_iterations": int(np.asarray(infos.qp_iters)[: max(n - 1, 0)].max(initial=0)),
            "constraint_overflow_count": overflow_count,
            "nonfinite_fallback_frames": nonfinite_frames,
        }
        _notify(progress_callback, n, n)
        return self.frax_model.joint_q_from_frax_q(q)

    def _run_with_active_ik_map(
        self,
        motion: Motion,
        *,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> RetargetedMotion:
        prepared = self._prepare_solver_targets(motion)
        job = self._clip_job(motion, prepared, self._active_motion_source_format)
        joint_q_all = self._solve_clip(job, progress_callback)
        return self._finalize_solved_joint_q(joint_q_all, motion, job.prepared)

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

        groups: dict[tuple, list[tuple[int, _ClipJob]]] = {}
        for i, job in jobs:
            key = (
                tuple(e.canonical_name for e in job.ik_mapping.entries),
                round(job.motion.framerate, 6),
            )
            groups.setdefault(key, []).append((i, job))

        done = total - len(jobs)
        for members in groups.values():
            first = members[0][1]
            solver = _solver_for(self, first.ik_mapping.entries, first.motion.framerate)
            qs, compile_s, solve_s = solver.run_offline(
                [job.frames for _, job in members],
                int(self.frax_config.frame_bucket),
            )
            for (i, job), q in zip(members, qs, strict=True):
                q_arr = np.asarray(q, dtype=np.float64).copy()
                nonfinite_frames = _sanitize_nonfinite_frames(
                    q_arr, self.frax_model.robot.default_configuration
                )
                overflow_count = solver.count_constraint_overflows(q_arr)
                self._last_stats = {
                    "constraints": solver.constraints,
                    "compile_s": round(compile_s, 3),
                    "batch_solve_s": round(max(0.0, solve_s - compile_s), 4),
                    "batch_clips": len(members),
                    "solver_frames": int(job.frames["pos"].shape[0]),
                    "constraint_overflow_count": overflow_count,
                    "nonfinite_fallback_frames": nonfinite_frames,
                }
                saved_mapping, saved_format = self.ik_mapping, self._active_motion_source_format
                self.ik_mapping, self._active_motion_source_format = (
                    job.ik_mapping,
                    job.source_format,
                )
                try:
                    results[i] = self._finalize_solved_joint_q(
                        self.frax_model.joint_q_from_frax_q(q_arr), job.motion, job.prepared
                    )
                finally:
                    self.ik_mapping, self._active_motion_source_format = saved_mapping, saved_format
                done += 1
                _notify(progress_callback, done, total)
        return [
            r if r is not None else self._empty_result(m)
            for r, m in zip(results, motions, strict=True)
        ]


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
