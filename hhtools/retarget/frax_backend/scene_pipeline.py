"""FRAX scene retarget: terrain-aware differential IK on the interaction-mesh front half.

:class:`FraxScenePipeline` takes the scaled scene and robot contact points of
:class:`~hhtools.retarget.interaction_mesh.pipeline.InteractionMeshPipeline`
(:meth:`~InteractionMeshPipeline.prepare_scene_targets`) and solves the same kind of
tracking problem with the FRAX differential-IK QP instead of a Python SQP loop: position
targets for every point, the source pelvis orientation, joint limits, a heightfield
barrier for the collision spheres and foot sticking.  The whole clip is one compiled
``lax.scan``.  The output ``joint_q`` lives in the source world frame (uniformly scaled,
floor at z = 0), like the interaction-mesh result.
"""

from __future__ import annotations

import dataclasses
import logging
import math
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, fields, replace
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from hhtools.retarget.frax_backend._jax_env import configure_jax, import_frax

frax = import_frax()

import jax  # noqa: E402  (configured by import_frax)
import jax.numpy as jnp  # noqa: E402
from frax.ik import (  # noqa: E402
    DiffIKSolver,
    FloorConstraint,
    JointLimits,
    JointTask,
    SelfCollisionConstraint,
    Task,
)

from hhtools.core.motion import Motion  # noqa: E402
from hhtools.retarget.frax_backend.block_programs import (  # noqa: E402
    DEFAULT_MAX_SDF_PMAP_BYTES,
    max_pmap_devices_for_sdfs,
)
from hhtools.retarget.frax_backend.config import FraxConfig, frax_config_for_preset  # noqa: E402
from hhtools.retarget.frax_backend.hand_contact import (  # noqa: E402
    contact_mask,
    hand_body_joints,
    hand_surface_points,
    hand_target_groups,
    project_hand_targets,
)
from hhtools.retarget.frax_backend.head_clearance import head_clearance_points  # noqa: E402
from hhtools.retarget.frax_backend.model import FraxRobotModel  # noqa: E402
from hhtools.retarget.frax_backend.object_feedback import (  # noqa: E402
    ObjectFeedbackConfig,
    refine_grasped_object_poses,
)
from hhtools.retarget.frax_backend.objects import (  # noqa: E402
    ConvexPartObjectConstraint,
    ObjectConstraint,
    ObjectSDF,
    build_object_convex_parts,
    build_object_sdf,
    convex_parts_distance_rows,
    object_distance_rows,
    object_grid_pad,
)
from hhtools.retarget.frax_backend.pipeline import (  # noqa: E402
    _CACHE_LOCK,
    _FLOOR_MAX_ROWS,
    _actuated_limits,
    _execution_provenance,
    _frax_model_for,
    _frax_version,
    _pad_frames,
    _regularization,
    _release_evicted_executables,
    _rotation_matrices,
    _smooth_target_rotations_so3,
    _WeightedFrameTask,
)
from hhtools.retarget.frax_backend.proxies import foot_sole_edge_points  # noqa: E402
from hhtools.retarget.frax_backend.smoother import (  # noqa: E402
    gate_and_project_violated_windows,
    smooth_trajectory_banded,
)
from hhtools.retarget.frax_backend.solvers import fps_gain_policy  # noqa: E402
from hhtools.retarget.frax_backend.stance import contact_weights, make_no_slip_task  # noqa: E402
from hhtools.retarget.frax_backend.terrain import (  # noqa: E402
    FootStickConstraint,
    SoleTerrainNormalTask,
    TerrainConstraint,
    build_terrain_grid,
    column_distance_rows,
    terrain_support_normal_at,
)
from hhtools.retarget.interaction_mesh.config import InteractionMeshPipelineConfig  # noqa: E402
from hhtools.retarget.interaction_mesh.mpc_loop import (  # noqa: E402
    RobotMpcPoint,
    _current_robot_point_positions,
    resolve_foot_mpc_points,
)
from hhtools.retarget.interaction_mesh.mujoco_scene import MujocoScene  # noqa: E402
from hhtools.retarget.interaction_mesh.pipeline import InteractionMeshPipeline  # noqa: E402
from hhtools.retarget.retarget_result import RetargetedMotion  # noqa: E402
from hhtools.robot.loader import URDFRobotModel  # noqa: E402

__all__ = ["FraxSceneConfig", "FraxScenePipeline"]

#: Largest disagreement (m) between a MuJoCo point and its frax joint-frame image.
_POINT_FRAME_TOLERANCE = 1e-6
#: Random configurations used to find the frax joint frame of each robot point.
_POINT_FRAME_SAMPLES = 3
#: Same near-identity test as the interaction-mesh SQP uses for the source pelvis quaternion.
_IDENTITY_QUAT_TOL = 0.01

#: Horizontal speed cap (m/s) of a foot that is not planted: never binding.
_FREE_FOOT_SPEED = 1e3
#: Reference frame rate (Hz) for ``foot_sticking_velocity_threshold`` and
#: ``foot_sticking_tolerance`` so physical speed limits stay identical across frame rates.
_STICK_REF_FPS = 30.0
#: Frame-0 convergence line-search floor (matching ``frax.ik.solver.MIN_STEP_RATIO``)
#: and active-set plateau stopping tolerances:
#: - Single accepted step with ``step <= 1e-4`` rad and relative cost drop ``<= 1e-4``; or
#: - ``_CONVERGE_PLATEAU_STREAK`` consecutive accepted steps (preserved across rejected
#:   backtracking trials) with ``step <= 2e-3`` rad and relative cost drop ``<= 1e-4``
#:   (handles line-search ``dt`` oscillation along steep obstacle/terrain barriers).
_CONVERGE_MIN_STEP_RATIO = 1e-3
_CONVERGE_PLATEAU_STEP = 1e-4
_CONVERGE_PLATEAU_STREAK_STEP = 2e-3
_CONVERGE_PLATEAU_STREAK = 3
_CONVERGE_PLATEAU_REL_COST = 1e-4

_MAX_CACHED_SCENE_SOLVERS = 16
_MAX_COMPILED_PER_SCENE_SOLVER = 8
_MAX_CACHED_OBJECT_GAP_KERNELS = 64

_LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class FraxSceneConfig:
    """Scene-solve options of :class:`FraxScenePipeline` (frozen: part of the solver cache key).

    The terrain barrier is a local signed distance linearised at the current configuration; its
    obstacle rows see columns within ``terrain_reach`` (capped at 12 cells each side, so
    ``0.25 m`` at 1 cm cells sees only 12 cm), so one step per frame already holds a foot at a
    wall or step face (toy robot, up to 10 cm per frame: no sole sphere beyond 2 mm).
    ``substeps`` re-linearises within a frame: on the parkour clips 2 improved mean tracking by
    about 0.5 cm but made the joints jerkier and did not reduce penetration, so the default is 1.

    A foot is planted in a frame when its target moved less than
    ``foot_sticking_velocity_threshold`` in that frame; it is released in the first frame the
    target moves farther.  Holding it longer builds up a lag that is recovered in one frame
    (measured: a 3-frame release delay raised the largest joint acceleration by half).

    Attributes:
        position_weight: Multiplies ``sqrt(point.weight)`` of every tracked point; trades
            tracking against smoothness.  On the parkour clips 0.5 gave the joint
            accelerations of the interaction-mesh solver; 1.0 tracked 1.2 cm closer with
            1.5 times the acceleration.
        root_rotation_weight: Weight of the source pelvis orientation, when supplied.
        terrain_margin: Extra clearance kept between each terrain-constrained sphere's surface
            and the terrain (m).
        terrain_rows: Lowest-barrier *rows* kept per step, over all terrain-constrained spheres
            (each contributes ``ROWS_PER_SPHERE`` = 9: support plus up to 8 obstacle rows);
            a row dropped here is not enforced that step.
        terrain_reach: Horizontal distance (m) within which columns are seen, rounded up to
            cells and clipped to 2..12 cells each side; a sphere moving farther than that in one
            solver step could cross a wall unseen.
        foot_sticking: Hold planted feet in place horizontally.
        foot_sticking_tolerance: Allowed XY drift per 30 Hz frame of a planted foot (m);
            scaled to physical speed (``tolerance * 30`` m/s) so higher-framerate clips
            enforce the same drift rate.
        foot_sticking_velocity_threshold: Source foot XY move per 30 Hz frame below which
            the foot counts as planted (m); scaled to physical speed (``threshold * 30`` m/s)
            so higher-framerate captures (e.g. 90/120 fps) do not falsely pin swing feet.
        substeps: QP steps per frame, each re-linearised.
        terrain_snap: If every terrain-constrained sphere (feet, hands, knees, ...) stays clear
            of the terrain in every frame, lower the clip by the smallest straight-down
            clearance beyond ``terrain_margin`` (sphere surfaces stay ``terrain_margin`` from the
            terrain; Euclidean, not just vertical).  Never lifts: the terrain constraint already
            keeps the body out, so a sphere inside the terrain is a local violation that a
            global shift cannot fix.
        grid_bucket: ``build_terrain_grid(shape_bucket=...)``.
        objects: Keep every collision sphere out of the clip's interaction objects
            (``motion.objects``: boxes, chairs, ...) with a signed-distance barrier
            (:class:`~hhtools.retarget.frax_backend.objects.ObjectConstraint`).  The source
            wrist targets of a carried object lie inside it at the robot's proportions; without
            this the hands go several centimetres into it.
        object_margin: Clearance kept between a sphere's surface and an object (m).  The
            spheres underfill the collision meshes at their edges (on rp1 the wrist and elbow
            meshes reach 7-16 mm past them), so with 0 the hand spheres touch the object while
            the hand mesh is up to 1.3 cm inside it.  On the 4 bundled object clips 1 cm brought
            the worst mesh penetration from 10 to 3.6 mm (mean) and the share of contact frames
            with the hand mesh between 10 mm off and 5 mm into the object from 67% to 82%,
            for 0.4 cm more hand tracking error; 0.5 cm and 0.75 cm were in between.
        object_rows: Lowest-barrier rows kept per step *per object* (one row per sphere); a row
            dropped here is not enforced that step.
        object_grid_dx: Cell size (m) of the object signed distance fields.
        object_hand_points: Also keep ``object_points_per_body`` sampled surface points of every
            hand/wrist collision geometry (:func:`~hhtools.retarget.frax_backend.hand_contact.
            hand_surface_points`) ``object_point_margin`` out of the objects, and give the
            collision spheres of those bodies the margin ``object_hand_sphere_margin`` (the
            points cover the mesh the spheres underfill) instead of ``object_margin``.
        object_point_margin: Clearance kept between a hand surface point and an object (m).
        object_points_per_body: Surface points sampled per hand body.
        object_hand_sphere_margin: Clearance of the hand spheres when the hand points are on (m).
        object_snap_tolerance: How far inside an object (m) a final root snap (terrain snap,
            clip floor snap) may leave any robot-object pair; a pair that already penetrated by
            more must not get deeper.  A clear pair may approach the object freely up to that
            depth (requiring it to stay as far as before would block any snap that brings a
            hand closer to an object, however far away it starts).  With the hand points
            resting on an object at 0 margin, lifting a clip 1 cm out of the floor moves a point on
            a carried box's side about 0.1 mm deeper; a 0.1 mm tolerance blocked that lift and left
            the feet 5-9 mm in the floor on the OmniContact carries.
        object_contact_targets: While a source hand touches an object (its reference target, the
            ``hand_tip`` point, inside or within ``object_contact_distance`` of the surface;
            leaves at ``object_contact_release``, episodes of at least
            ``object_contact_min_frames``), move that hand's targets (rigidly, along the field
            gradient) so the reference target lies ``object_contact_depth`` inside the surface,
            ramped in and out over ``object_contact_ramp_s`` seconds.  A target already deeper
            is left where it is (it presses the hand against the object) unless
            ``object_contact_push_out``.  The hand tip of rp1 lies about 2 cm beyond the hand
            mesh, so a tip on the surface leaves the mesh that far off.
        terrain_hand_points: Also keep ``terrain_points_per_body`` sampled surface points of
            every hand/wrist collision geometry out of the terrain (same farthest-point sampling
            used for objects), eliminating hand-mesh penetration where wrist collision spheres
            underfill the mesh (e.g. vaults and climbs).
        terrain_point_margin: Extra clearance (m) added on top of ``terrain_margin`` for terrain
            hand surface points (must be non-negative).
        terrain_points_per_body: Surface points sampled per hand body for the terrain barrier.
        terrain_point_rows: Dedicated lowest-barrier row budget for terrain hand surface points,
            separate from ``terrain_rows`` so hand contacts on a block never evict foot or body
            sphere rows.
    """

    position_weight: float = 0.5
    root_rotation_weight: float = 5.0
    terrain_margin: float = 0.0
    terrain_rows: int = 32
    terrain_reach: float = 0.25
    foot_sticking: bool = True
    foot_sticking_tolerance: float = 1e-3
    foot_sticking_velocity_threshold: float = 0.01
    substeps: int = 1
    terrain_snap: bool = True
    grid_bucket: int = 64
    objects: bool = True
    object_margin: float = 0.01
    object_rows: int = 32
    object_grid_dx: float = 0.01
    object_hand_points: bool = True
    object_point_margin: float = 0.0
    object_points_per_body: int = 24
    object_hand_sphere_margin: float = 0.0
    object_contact_targets: bool = False
    object_contact_depth: float = 0.0
    object_contact_push_out: bool = False
    object_contact_distance: float = 0.03
    object_contact_release: float = 0.05
    object_contact_min_frames: int = 3
    object_contact_ramp_s: float = 0.15
    object_snap_tolerance: float = 0.002
    object_grid_bucket: int = 16
    terrain_hand_points: bool = True
    terrain_point_margin: float = 0.0
    terrain_points_per_body: int = 16
    terrain_point_rows: int = 16
    # ---- Phase 3 EMR scene upgrades (all off / legacy by default) ----
    profile: Literal["legacy", "emr"] = "legacy"
    sole_edge_points: bool = False
    sole_edge_max_points_per_foot: int = 24
    sole_edge_radius: float = 0.002
    sole_edge_rows: int = 24
    sole_normal_weight: float = 0.0
    foot_anti_slip_mode: Literal["stick", "no_slip", "none"] = "stick"
    terrain_no_slip_weight: float = 8.0
    terrain_plant_weight: float = 0.6
    arm_rotations: bool = False
    arm_rotation_weight: float = 0.15
    object_cavity_fill: bool = False
    object_cavity_ratio_threshold: float = 1.0
    object_cavity_hand_clearance: float = 0.02
    object_convex_parts: bool = False
    object_convex_max_parts: int = 16
    object_convex_max_planes: int = 32
    object_convex_contact_tolerance: float = 0.002
    object_convex_parts_force_hull: bool = False
    head_clearance: bool = False
    head_clearance_slices: int = 3
    head_clearance_points_per_slice: int = 8
    post_smoother: bool = False
    smoother_vel_weight: float = 0.0
    smoother_acc_weight: float = 0.08
    smoother_chunk_frames: int = 1024
    smoother_overlap_frames: int = 64
    smoother_cbf_project: bool = True
    smoother_window_bucket: int = 32
    object_feedback: bool = False
    object_feedback_rest_hold: bool = True
    object_feedback_max_pos_m: float = 0.08
    object_feedback_max_rot_rad: float = 0.35
    max_sdf_pmap_bytes: int = DEFAULT_MAX_SDF_PMAP_BYTES

    def __post_init__(self) -> None:
        if self.profile not in ("legacy", "emr"):
            raise ValueError(f"profile must be 'legacy' or 'emr', got {self.profile!r}")
        if self.foot_anti_slip_mode not in ("stick", "no_slip", "none"):
            raise ValueError(
                "foot_anti_slip_mode must be 'stick', 'no_slip', or 'none', "
                f"got {self.foot_anti_slip_mode!r}"
            )
        if self.substeps < 1:
            raise ValueError(f"substeps must be >= 1, got {self.substeps}")
        if self.terrain_margin < 0.0:
            raise ValueError(f"terrain_margin must be >= 0, got {self.terrain_margin}")
        if self.terrain_point_margin < 0.0:
            raise ValueError(f"terrain_point_margin must be >= 0, got {self.terrain_point_margin}")
        if self.terrain_rows < 1:
            raise ValueError(f"terrain_rows must be >= 1, got {self.terrain_rows}")
        if self.terrain_point_rows < 1:
            raise ValueError(f"terrain_point_rows must be >= 1, got {self.terrain_point_rows}")
        if self.terrain_points_per_body < 0:
            raise ValueError(
                f"terrain_points_per_body must be >= 0, got {self.terrain_points_per_body}"
            )
        if self.sole_edge_rows < 1 or self.sole_edge_max_points_per_foot < 4:
            raise ValueError("sole_edge_rows must be >= 1 and sole_edge_max_points_per_foot >= 4")
        if self.sole_edge_radius < 0.0 or self.sole_normal_weight < 0.0:
            raise ValueError("sole_edge_radius and sole_normal_weight must be >= 0")
        if self.terrain_no_slip_weight < 0.0 or self.terrain_plant_weight < 0.0:
            raise ValueError("terrain_no_slip_weight and terrain_plant_weight must be >= 0")
        if self.arm_rotation_weight < 0.0:
            raise ValueError("arm_rotation_weight must be >= 0")
        if (
            self.object_convex_max_parts < 1
            or self.object_convex_max_planes < 6
            or self.object_convex_max_planes > 32
        ):
            raise ValueError(
                "object_convex_max_parts must be >= 1 and object_convex_max_planes in [6, 32]"
            )
        if self.object_convex_contact_tolerance < 0.0:
            raise ValueError("object_convex_contact_tolerance must be >= 0")
        if self.head_clearance_slices < 1 or self.head_clearance_points_per_slice < 3:
            raise ValueError("head_clearance_slices >= 1 and head_clearance_points_per_slice >= 3")
        if self.smoother_vel_weight < 0.0 or self.smoother_acc_weight < 0.0:
            raise ValueError("smoother_vel_weight and smoother_acc_weight must be >= 0")
        if self.smoother_chunk_frames < 8 or self.smoother_window_bucket < 1:
            raise ValueError("smoother_chunk_frames >= 8 and smoother_window_bucket >= 1")
        if self.max_sdf_pmap_bytes < 1:
            raise ValueError("max_sdf_pmap_bytes must be >= 1")

    @classmethod
    def from_profile(
        cls,
        profile: Literal["legacy", "emr"] = "legacy",
        **overrides: Any,
    ) -> FraxSceneConfig:
        """Build a :class:`FraxSceneConfig` from a named profile with explicit overrides."""
        prof = str(profile).strip().lower()
        if prof == "legacy":
            base: dict[str, Any] = {"profile": "legacy"}
        elif prof == "emr":
            base = {
                "profile": "emr",
                "sole_edge_points": True,
                "sole_normal_weight": 0.2,
                "foot_anti_slip_mode": "no_slip",
                "arm_rotations": True,
                "object_cavity_fill": True,
                "object_convex_parts": True,
                "head_clearance": True,
                "post_smoother": True,
                "object_feedback": True,
            }
        else:
            raise ValueError(f"unknown FRAX scene profile: {profile!r}")
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(overrides) - known)
        if unknown:
            raise ValueError(f"unknown FRAX scene option(s): {', '.join(unknown)}")
        base.update(overrides)
        return cls(**base)

    def with_overrides(self, **overrides: Any) -> FraxSceneConfig:
        """Return a copy with ``overrides`` applied (unknown keys rejected)."""
        known = {f.name for f in fields(self)}
        unknown = sorted(set(overrides) - known)
        if unknown:
            raise ValueError(f"unknown FRAX scene option(s): {', '.join(unknown)}")
        return replace(self, **overrides)


# ---------------------------------------------------------------------------
# Robot points -> frax frames
# ---------------------------------------------------------------------------


def _frax_point_frames(
    model: FraxRobotModel, mj_model, robot_points: list[RobotMpcPoint]
) -> tuple[list[int], NDArray[np.float64]]:
    """Frax joint index and ``(4, 4)`` offset (identity rotation) of every robot point.

    MuJoCo body names need not be URDF link names and body frames need not equal URDF link
    frames, so the joint is found numerically: it is the one in whose frame the point's
    coordinates do not change across random actuated configurations.
    """
    import mujoco

    robot = model.robot
    if int(mj_model.jnt_type[0]) != int(mujoco.mjtJoint.mjJNT_FREE):
        raise ValueError("MuJoCo model's first joint is not a free joint")
    n_act = model.nv - model.nv_floating
    names = list(robot.joint_names[model.nv_floating :])
    jids = [mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in names]
    rng = np.random.default_rng(0)
    data = mujoco.MjData(mj_model)

    candidates = list(range(model.nv_floating - 1, model.nv))
    local = np.zeros((_POINT_FRAME_SAMPLES, len(candidates), len(robot_points), 3))
    for k in range(_POINT_FRAME_SAMPLES):
        values = rng.uniform(-0.4, 0.4, n_act)
        q = np.array(robot.default_configuration, dtype=np.float64)
        q[:7] = (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
        data.qpos[:] = 0.0
        data.qpos[:7] = (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
        for i, jid in enumerate(jids):
            if jid < 0:
                q[7 + i] = 0.0
            else:
                q[7 + i] = values[i]
                data.qpos[mj_model.jnt_qposadr[jid]] = values[i]
        mujoco.mj_forward(mj_model, data)
        world = _current_robot_point_positions(mj_model, data, robot_points)
        tfs = np.asarray(robot.joint_to_world_transforms(jnp.asarray(q)))[candidates]
        local[k] = np.einsum("jba,jpb->jpa", tfs[:, :3, :3], world[None] - tfs[:, None, :3, 3])

    deviation = np.abs(local - local[:1]).max(axis=(0, 3))  # (J, P)
    best = deviation.argmin(axis=0)
    joints: list[int] = []
    offsets = np.tile(np.eye(4), (len(robot_points), 1, 1))
    for p, point in enumerate(robot_points):
        if deviation[best[p], p] >= _POINT_FRAME_TOLERANCE:
            raise ValueError(
                f"robot point {point.body_name!r} ({point.semantic!r}) is not rigid in any "
                f"frax joint frame (best deviation {deviation[best[p], p]:.2e} m)"
            )
        joints.append(candidates[best[p]])
        offsets[p, :3, 3] = local[:, best[p], p].mean(axis=0)
    return joints, offsets


def _sphere_joints(robot) -> NDArray[np.int64]:
    """Frax joint index of every flat collision sphere."""
    per_joint = int(np.asarray(robot.padded_collision_positions).shape[1])
    return np.asarray(robot.collision_slice_indices) // per_joint


def _terrain_distance(grid, points: NDArray, window: int) -> NDArray[np.float64]:
    """Signed distance (m) of ``points`` (..., 3) to the terrain, as the solver's rows see it.

    Local (obstacles within ``window`` cells), so the cost is linear in the number of points;
    the brute-force :meth:`TerrainGrid.signed_distance` is points x columns.
    """
    flat = jnp.asarray(np.asarray(points, dtype=np.float64).reshape(-1, 3))
    d, _ = _distance_rows(grid.as_ref(), flat, window)
    return np.asarray(d).min(axis=1).reshape(np.shape(points)[:-1])


_distance_rows = jax.jit(column_distance_rows, static_argnums=2)


def _root_rotation_weights(quats_xyzw: NDArray, weight: float) -> NDArray[np.float64]:
    """Per-frame weight of the source pelvis orientation: ``weight``, or 0 for the whole clip.

    Position-only sources store identity rotations, which carry no orientation; a track with
    any real rotation is tracked in every frame, identity frames included.  ``q`` and ``-q``
    are the same rotation.
    """
    q = np.asarray(quats_xyzw, dtype=np.float64)
    identity = np.array([0.0, 0.0, 0.0, 1.0])
    off = np.minimum(np.abs(q - identity).max(axis=1), np.abs(q + identity).max(axis=1))
    informative = bool((off >= _IDENTITY_QUAT_TOL).any())
    return np.full(len(q), float(weight) if informative else 0.0)


def _terrain_snap_offset(min_clearance: float) -> float:
    """Downward root shift for the final terrain snap, given the lowest vertical clearance (m).

    Only a clip that floats everywhere is lowered.  A negative clearance is a local constraint
    violation (a foot grazing a wall, say); lifting the whole clip for it would make every
    other frame float.
    """
    return float(min_clearance) if np.isfinite(min_clearance) and min_clearance > 1e-4 else 0.0


def _returned_min_gap(grid, spheres: NDArray, radii: NDArray, drop: float, window: int) -> float:
    """Lowest terrain signed gap (m) of ``spheres`` (T, S, 3) after the clip is lowered by ``drop``.

    The distance is evaluated at the lowered centres: subtracting ``drop`` from a distance would
    be wrong whenever the nearest terrain feature is a side or an edge rather than the surface
    straight below.
    """
    lowered = np.array(spheres, dtype=np.float64)
    lowered[..., 2] -= drop
    return float((_terrain_distance(grid, lowered, window) - radii).min())


def _limit_edit_by_terrain(
    pre: NDArray,
    post: NDArray,
    gap_fn: Callable[[NDArray], NDArray],
    fps: float,
    *,
    root_coord_count: int = 7,
    tol: float = 1e-4,
    bisect_steps: int = 8,
) -> tuple[NDArray, int]:
    """Blend a post-IK joint edit ``pre -> post`` back where it creates terrain penetration.

    ``gap_fn(joint_q)`` returns the signed gaps (m) of the constrained pairs, shape ``(T, N)``
    (one column per sphere and obstacle; ``(T,)`` is one pair).  Pairs are compared one by one,
    never through a per-frame minimum, so a penetration that already existed cannot hide a new
    one in another sphere or another constraint.  A frame is *worse* when any pair's edited gap
    is below ``min(that pair's gap before, 0) - tol`` (the edit creates or deepens a
    penetration).  The floor is zero, not the clearance margin: the margin only compensates for
    the sphere model and a pair may legitimately sit inside it.  For worse frames the
    largest ``alpha`` in [0, 1] of ``pre + alpha * (post - pre)`` that is not worse is found by
    bisection; the alphas are then smoothed over ~0.2 s with a centred min filter and a centred
    moving average (never above a frame's own limit) and re-checked, a frame still worse falling
    back to ``alpha = 0``.  Returns the blended joint_q and the number of limited frames.
    """
    from scipy.ndimage import minimum_filter1d, uniform_filter1d

    pre = np.asarray(pre, dtype=np.float32)
    post = np.asarray(post, dtype=np.float32)
    if pre.shape != post.shape or np.array_equal(pre, post):
        return post, 0
    cols = slice(int(root_coord_count), None)
    delta = post - pre

    def blend(alpha: NDArray) -> NDArray:
        out = post.copy()
        out[:, cols] = pre[:, cols] + alpha[:, None].astype(np.float32) * delta[:, cols]
        return out

    gap_pre = np.asarray(gap_fn(pre), dtype=np.float64)
    floor = np.where(np.isnan(gap_pre), -tol, np.minimum(gap_pre, 0.0) - tol)

    def worse(alpha: NDArray) -> NDArray:
        gap = np.asarray(gap_fn(blend(alpha)), dtype=np.float64)
        # A NaN gap is a violation where the pair had a finite baseline, else ignored.
        below = (gap < floor) | (np.isnan(gap) & ~np.isnan(gap_pre))
        return below.reshape(len(below), -1).any(axis=1)

    alpha = np.ones(len(pre))
    bad = worse(alpha)
    if not bad.any():
        return post, 0
    lo, hi = np.zeros(len(pre)), np.ones(len(pre))
    for _ in range(bisect_steps):
        mid = 0.5 * (lo + hi)
        ok = ~worse(mid)
        lo, hi = np.where(ok, mid, lo), np.where(ok, hi, mid)
    alpha = np.where(bad, lo, 1.0)
    width = 2 * max(1, int(round(0.1 * fps))) + 1
    alpha = minimum_filter1d(alpha, width, mode="nearest")
    alpha = uniform_filter1d(alpha, width, mode="nearest")
    alpha = np.minimum(alpha, 1.0)
    alpha[worse(alpha)] = 0.0
    return blend(alpha), int((alpha < 1.0 - 1e-6).sum())


def _flat_floor_gaps(centres: NDArray, radii: NDArray) -> NDArray:
    """Signed gap (m) of sphere ``centres`` (T, S, 3) of ``radii`` (S,) to the plane ``z = 0``."""
    return np.asarray(centres, dtype=np.float64)[..., 2] - np.asarray(radii, dtype=np.float64)


_OBJECT_GAP_CACHE: OrderedDict[tuple, Any] = OrderedDict()
_OBJECT_GAP_INFLIGHT: dict[tuple, threading.Event] = {}


def _pad_axis0(arr: NDArray, length: int) -> NDArray:
    n = arr.shape[0]
    if n >= length:
        return arr
    return np.concatenate([arr, np.repeat(arr[-1:], length - n, axis=0)], axis=0)


def _compiled_object_dist_kernel(
    ref: dict[str, NDArray],
    sample: Any,
    pos: Any,
    rot: Any,
    *,
    kind: str = "sdf",
) -> Any:
    """Single-object distance kernel shared by spheres and hand points (single-flight LRU)."""
    args = (ref, sample, pos, rot)
    leaves, tree = jax.tree.flatten(args)
    key = (kind, tree, tuple((x.shape, x.dtype) for x in leaves))
    while True:
        with _CACHE_LOCK:
            fn = _OBJECT_GAP_CACHE.get(key)
            if fn is not None:
                _OBJECT_GAP_CACHE.move_to_end(key)
                return fn
            waiter = _OBJECT_GAP_INFLIGHT.get(key)
            if waiter is None:
                waiter = threading.Event()
                _OBJECT_GAP_INFLIGHT[key] = waiter
                break
        waiter.wait()
    try:
        row_fn = convex_parts_distance_rows if kind == "parts" else object_distance_rows

        def _scan_frames(r, pts, p, rot_m):
            def _step(_, frame_args):
                pt, pi, ri = frame_args
                return None, row_fn(r, pt, pi, ri)[0]

            _, dists = jax.lax.scan(_step, None, (pts, p, rot_m))
            return dists

        jitted = jax.jit(_scan_frames)
        compiled = jitted.lower(*args).compile()
        with _CACHE_LOCK:
            _OBJECT_GAP_CACHE[key] = compiled
            evicted = False
            while len(_OBJECT_GAP_CACHE) > _MAX_CACHED_OBJECT_GAP_KERNELS:
                _OBJECT_GAP_CACHE.popitem(last=False)
                evicted = True
            if evicted:
                _release_evicted_executables()
        return compiled
    finally:
        with _CACHE_LOCK:
            _OBJECT_GAP_INFLIGHT.pop(key, None)
            waiter.set()


def _object_gap_fn(
    sdfs: list[ObjectSDF],
    pos: NDArray,
    rot: NDArray,
    radii: NDArray,
    *,
    frame_bucket: int = 64,
    parts_refs: list[dict | None] | None = None,
) -> Callable[..., NDArray]:
    """``gap(centres, points=None)``: ``d - r`` (m) of every sphere and ``d`` of every point.

    ``centres`` is ``(T, S, 3)`` world sphere centres and ``points`` (optional) ``(T, P, 3)``
    world hand surface points; ``pos`` (T, K, 3) and ``rot`` (T, K, 3, 3) are the object poses
    of those frames.  Negative means penetration.  The columns, per object the spheres then the
    points, ``(T, K * (S + P))``, are the pairs the guards compare one by one; the per-frame
    minimum is for reporting.  When ``parts_refs[k]`` is not ``None``, object ``k`` is evaluated
    against its plane-reduced convex-parts decomposition instead of the SDF grid.
    """
    refs = [s.as_ref() for s in sdfs]
    p_refs = list(parts_refs) if parts_refs is not None else [None] * len(refs)
    pos_arr = np.asarray(pos, dtype=np.float64)
    rot_arr = np.asarray(rot, dtype=np.float64)
    radii_arr = np.asarray(radii, dtype=np.float64)
    T = int(pos_arr.shape[0])
    bucket = max(1, int(frame_bucket))
    padded_len = max(bucket, -(-T // bucket) * bucket) if T > 0 else 0
    if T > 0:
        padded_pos = _pad_axis0(pos_arr, padded_len)
        padded_rot = _pad_axis0(rot_arr, padded_len)
        pos_per_obj = [jnp.asarray(padded_pos[:, k], dtype=jnp.float64) for k in range(len(refs))]
        rot_per_obj = [jnp.asarray(padded_rot[:, k], dtype=jnp.float64) for k in range(len(refs))]
    else:
        pos_per_obj, rot_per_obj = [], []

    def call(centres, points=None):
        c_arr = np.asarray(centres, dtype=np.float64)
        p_arr = None if points is None else np.asarray(points, dtype=np.float64)
        if c_arr.shape[0] != T:
            raise ValueError(f"centres length {c_arr.shape[0]} != object track length {T}")
        if p_arr is not None and p_arr.shape[0] != T:
            raise ValueError(f"points length {p_arr.shape[0]} != object track length {T}")
        n_s = int(c_arr.shape[1]) if c_arr.ndim >= 2 else 0
        n_p = 0 if p_arr is None else int(p_arr.shape[1])
        if T == 0 or not refs or (n_s + n_p) == 0:
            return np.zeros((T, len(refs) * (n_s + n_p)), dtype=np.float64)
        combined = c_arr if (p_arr is None or n_p == 0) else np.concatenate([c_arr, p_arr], axis=1)
        pts_pad = jnp.asarray(_pad_axis0(combined, padded_len), dtype=jnp.float64)
        parts = []
        for k, ref in enumerate(refs):
            pr = p_refs[k]
            if pr is not None:
                fn = _compiled_object_dist_kernel(
                    pr, pts_pad, pos_per_obj[k], rot_per_obj[k], kind="parts"
                )
                dist = np.asarray(fn(pr, pts_pad, pos_per_obj[k], rot_per_obj[k]))[:T].copy()
            else:
                fn = _compiled_object_dist_kernel(
                    ref, pts_pad, pos_per_obj[k], rot_per_obj[k], kind="sdf"
                )
                dist = np.asarray(fn(ref, pts_pad, pos_per_obj[k], rot_per_obj[k]))[:T].copy()
            if n_s > 0:
                dist[:, :n_s] -= radii_arr
            parts.append(dist)
        return np.concatenate(parts, axis=1)

    return call


def _limit_root_shift(
    joint_q: NDArray,
    shift: float,
    gap_fn: Callable[[NDArray], NDArray],
    *,
    z_index: int = 2,
    tol: float = 1e-4,
    eps: float = 5e-5,
    pen_step: float = 0.002,
    max_iter: int = 500,
) -> tuple[float, bool]:
    """Largest certified clear prefix of a vertical root shift ``shift`` (m), by advancement.

    ``gap_fn(joint_q)`` gives the signed gaps of the pairs (``(T, N)``, or ``(T,)``).  A pair is
    *violated* when its gap is below ``min(its gap before, 0) - tol`` (its *floor*): pairs are
    compared one by one, so an existing penetration cannot hide a new one, and the floor is zero
    rather than the clearance margin.  The motion is a pure vertical translation and every gap is
    a distance, hence (about) 1-Lipschitz in the shift: from a fraction where all pairs are
    clear, the shift can advance by the smallest slack ``gap - floor`` (metres, taken at 90 %
    for numerical safety) without any pair reaching its floor, so no violation can hide between
    samples however thin the obstacle.  This repeats until the full shift is reached or the
    slack falls below ``eps``, with at most ``max_iter`` samples; the last certified fraction is
    returned, never a larger one.  A pair that already penetrates or has no finite baseline has
    no such certificate (its slack is only ``tol``): it is sampled at steps of at least
    ``pen_step`` instead.  A NaN gap is a violation when the pair's baseline was finite; a NaN
    baseline floors the pair at ``-tol`` and its NaN gaps are ignored.  Returns the shift to
    apply and whether it was reduced.
    """
    if shift == 0.0:
        return 0.0, False
    jq = np.asarray(joint_q, dtype=np.float32)
    base = np.asarray(gap_fn(jq), dtype=np.float64)
    floor = np.where(np.isnan(base), -tol, np.minimum(base, 0.0) - tol)
    certified = base >= 0.0  # False for penetrating and NaN pairs
    size = abs(float(shift))

    def check(fraction: float) -> tuple[bool, float]:
        moved = jq.copy()
        moved[:, z_index] -= np.float32(fraction * shift)
        gap = np.asarray(gap_fn(moved), dtype=np.float64)
        bad = (gap < floor) | (np.isnan(gap) & ~np.isnan(base))
        slack = np.where(np.isnan(gap), np.inf, gap - floor)
        advance = np.where(certified, slack, np.maximum(slack, pen_step))
        return bool(bad.any()), float(advance.min())

    good, fraction = 0.0, 0.0
    for _ in range(int(max_iter)):
        bad, advance = check(fraction)
        if bad:
            break
        good = fraction
        if fraction >= 1.0:
            return float(shift), False
        if advance < eps:
            break
        fraction = min(1.0, fraction + 0.9 * advance / size)
    return float(good * shift), True


def _point_key(points: list[RobotMpcPoint]) -> tuple:
    return tuple((p.body_name, tuple(float(x) for x in np.ravel(p.local_offset))) for p in points)


def _offset_key(offsets: NDArray) -> tuple:
    return tuple(np.round(np.asarray(offsets, dtype=float), 9).ravel().tolist())


def _fk_points(model: FraxRobotModel, q, joints, offsets) -> NDArray[np.float64]:
    """World positions of the frames ``(joints, offsets)`` at configuration ``q`` (NumPy)."""
    tfs = np.asarray(model.robot.joint_to_world_transforms(jnp.asarray(q)))[list(joints)]
    return np.einsum("pab,pb->pa", tfs[:, :3, :3], offsets[:, :3, 3]) + tfs[:, :3, 3]


def _rigid_fit(a: NDArray, b: NDArray) -> tuple[NDArray, NDArray]:
    """Kabsch: proper rotation ``R`` and ``t`` minimising ``sum ||R a_i + t - b_i||^2``."""
    ca, cb = a.mean(axis=0), b.mean(axis=0)
    U, _, Vt = np.linalg.svd((a - ca).T @ (b - cb))
    d = 1.0 if np.linalg.det(Vt.T @ U.T) >= 0.0 else -1.0
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R, cb - R @ ca


def _foot_sticking_schedule(
    target_xy: NDArray,
    fps: float,
    *,
    velocity_threshold: float,
    tolerance: float,
    substeps: int,
) -> tuple[NDArray[np.bool_], NDArray[np.float64]]:
    """Per-frame planted-foot mask and XY speed cap (m/s per substep), scaled to physical speed.

    ``velocity_threshold`` and ``tolerance`` are specified in metres per 30 Hz frame so a clip
    recorded at 60/90/120 fps uses the same physical speed limits as a 30 fps clip.  Above
    30 Hz, horizontal speed is evaluated over a ~1/30 s lookback window
    (``span = round(fps / 30)`` frames) so single-frame mocap jitter is not amplified by ``fps``.
    """
    t_len, n_feet = int(target_xy.shape[0]), int(target_xy.shape[1])
    planted = np.zeros((t_len, n_feet), dtype=bool)
    safe_fps = max(float(fps), 1e-6)
    if t_len > 1 and n_feet > 0:
        span = max(1, int(round(safe_fps / _STICK_REF_FPS)))
        thresh_mps = float(velocity_threshold) * _STICK_REF_FPS
        idx = np.arange(1, t_len, dtype=np.int64)
        prev = np.maximum(idx - span, 0)
        dt_window = (idx - prev).astype(np.float64)[:, None] / safe_fps
        speed_xy = np.linalg.norm(target_xy[idx] - target_xy[prev], axis=-1) / dt_window
        planted[1:] = speed_xy <= thresh_mps
    cap_mps = float(tolerance) * _STICK_REF_FPS / max(1, int(substeps))
    speed_cap = np.where(planted, cap_mps, _FREE_FOOT_SPEED)
    return planted, speed_cap


def _terrain_stance_mask(
    target_pos: NDArray[np.float64],
    fps: float,
    grid: Any | None,
    ankle_rest_heights: NDArray[np.float64],
    *,
    velocity_threshold: float,
    max_vz_mps: float = 0.15,
    clearance_tol_m: float = 0.08,
) -> NDArray[np.bool_]:
    """Terrain- and altitude-aware stance mask for ``NoSlipTask`` and ``SoleTerrainNormalTask``.

    Gates stance on three physical criteria so airborne vertical jumps at fixed XY
    never receive a downward plant command or sole-normal torque:
    1. Horizontal XY speed ``<= velocity_threshold * 30`` m/s (fps-invariant lookback).
    2. Vertical speed ``|v_z| <= max_vz_mps`` (rejects vertical ascent/descent).
    3. Target altitude near the local terrain/ground surface:
       ``target_z - surface_z(target_xy) <= ankle_rest_height + clearance_tol_m``.
    """
    t_len, n_feet = int(target_pos.shape[0]), int(target_pos.shape[1])
    if t_len == 0 or n_feet == 0:
        return np.zeros((t_len, n_feet), dtype=bool)
    safe_fps = max(float(fps), 1e-6)
    span = max(1, int(round(safe_fps / _STICK_REF_FPS)))
    xy_thresh_mps = float(velocity_threshold) * _STICK_REF_FPS

    speed_xy = np.zeros((t_len, n_feet), dtype=np.float64)
    speed_z = np.zeros((t_len, n_feet), dtype=np.float64)
    if t_len > 1:
        idx = np.arange(1, t_len, dtype=np.int64)
        prev = np.maximum(idx - span, 0)
        dt_win = (idx - prev).astype(np.float64)[:, None] / safe_fps
        dxy = target_pos[idx, :, :2] - target_pos[prev, :, :2]
        speed_xy[1:] = np.linalg.norm(dxy, axis=-1) / dt_win
        speed_z[1:] = np.abs(target_pos[idx, :, 2] - target_pos[prev, :, 2]) / dt_win
        speed_xy[0] = speed_xy[1]
        speed_z[0] = speed_z[1]

    rest_h = np.asarray(ankle_rest_heights, dtype=np.float64).reshape(1, n_feet)
    sole_z = target_pos[:, :, 2] - rest_h
    if grid is not None:
        nx, ny = int(grid.heights.shape[0]), int(grid.heights.shape[1])
        r_cells = max(1, min(3, int(math.ceil(0.06 / max(float(grid.dx), 1e-4)))))
        offs = np.arange(-r_cells, r_cells + 1, dtype=np.int64)
        near_surface = np.zeros((t_len, n_feet), dtype=bool)
        for f in range(n_feet):
            i0, j0, on_grid = grid._nodes(target_pos[:, f, :2])
            center_z = np.where(on_grid, grid.heights[i0, j0], grid.floor_z)
            # Check both the center cell (catches slightly penetrated targets) and the
            # local sole footprint stencil (so a foot standing on an upper stair tread
            # right next to a riser still sees the supporting upper tread).
            ni = np.clip(i0[:, None] + offs[None, :], 0, nx - 1)  # (T, W)
            nj = np.clip(j0[:, None] + offs[None, :], 0, ny - 1)  # (T, W)
            patch_z = grid.heights[ni[:, :, None], nj[:, None, :]].reshape(t_len, -1)
            min_abs_dz = np.min(np.abs(sole_z[:, f : f + 1] - patch_z), axis=1)
            foot_on_tread = on_grid & (min_abs_dz <= float(clearance_tol_m))
            near_surface[:, f] = ((sole_z[:, f] - center_z) <= float(clearance_tol_m)) | (
                foot_on_tread
            )
    else:
        near_surface = sole_z <= float(clearance_tol_m)
    return (speed_xy <= xy_thresh_mps) & (speed_z <= float(max_vz_mps)) & near_surface


def _converge_first_frame(solver: DiffIKSolver, q0, ref, max_iters: int, dt_max: float, tol: float):
    """Converge differential IK on frame 0, stopping cleanly on active-set plateaus.

    Mirrors ``DiffIKSolver.converge``'s backtracking line search and additionally stops once
    an accepted step moves less than ``_CONVERGE_PLATEAU_STEP`` rad with relative cost drop
    under ``_CONVERGE_PLATEAU_REL_COST``, or once ``_CONVERGE_PLATEAU_STREAK`` accepted steps
    in a row stay within ``_CONVERGE_PLATEAU_STREAK_STEP`` rad and relative cost drop
    ``_CONVERGE_PLATEAU_REL_COST`` (or reach a boundary minimum after entering that plateau).
    Returns ``(state, iters, converged)``, where ``converged`` is ``True`` only when
    stationarity (``tol``) or an active-set plateau is reached on a finite cost (never when
    line search stalls without entering a plateau or when cost is non-finite).
    """
    state0 = solver.init(q0)
    state0, ref = jax.lax.stop_gradient((state0, ref))
    robot = solver.robot
    v0, ws0, info0 = solver.solve(state0.q, ref, state0.qp_warm_start)
    dt0 = jnp.asarray(dt_max, dtype=state0.q.dtype)
    dt_min = _CONVERGE_MIN_STEP_RATIO * dt0

    def cond(carry):
        *_, i, _streak, done, _conv = carry
        return (~done) & (i < max_iters)

    def body(carry):
        q, v, ws, cost, dt, i, streak, _, _ = carry
        q_new = robot.integrate(q, v, dt)
        v_new, ws_new, info = solver.solve(q_new, ref, ws)
        finite = jnp.isfinite(info.cost) & jnp.isfinite(cost)
        accept = finite & (info.cost < cost)
        cost_drop = cost - info.cost
        step_mag = jnp.max(jnp.abs(v)) * dt
        small_drop = cost_drop <= _CONVERGE_PLATEAU_REL_COST * jnp.maximum(jnp.abs(cost), 1.0)
        hit_tol = accept & (jnp.max(jnp.abs(v_new)) <= tol)
        hit_single_plateau = accept & (step_mag <= _CONVERGE_PLATEAU_STEP) & small_drop
        streak_step = accept & (step_mag <= _CONVERGE_PLATEAU_STREAK_STEP) & small_drop
        next_streak = jnp.where(
            accept,
            jnp.where(streak_step, streak + 1, jnp.asarray(0, dtype=jnp.int32)),
            streak,
        )
        hit_streak_plateau = streak_step & (next_streak >= _CONVERGE_PLATEAU_STREAK)
        q, v, ws, cost = jax.tree.map(
            lambda new, old: jnp.where(accept, new, old),
            (q_new, v_new, ws_new, info.cost),
            (q, v, ws, cost),
        )
        dt = jnp.where(accept, jnp.minimum(2.0 * dt, dt0), 0.5 * dt)
        hit_boundary_min = (~accept) & finite & (streak >= 1) & (dt < dt_min)
        converged = hit_tol | hit_single_plateau | hit_streak_plateau | hit_boundary_min
        stalled = (~jnp.isfinite(cost)) | (dt < dt_min)
        done = converged | stalled
        return q, v, ws, cost, dt, i + 1, next_streak, done, converged

    init_finite = jnp.isfinite(info0.cost)
    init_conv = init_finite & (jnp.max(jnp.abs(v0)) <= tol)
    init_done = init_conv | (~init_finite)
    carry = (
        state0.q,
        v0,
        ws0,
        info0.cost,
        dt0,
        jnp.asarray(0, dtype=jnp.int32),
        jnp.asarray(0, dtype=jnp.int32),
        init_done,
        init_conv,
    )
    q, _, ws, _, _, iters, _streak, _done, converged = jax.lax.while_loop(cond, body, carry)
    return type(state0)(q=q, qp_warm_start=ws), iters, converged


# ---------------------------------------------------------------------------
# Compiled solver
# ---------------------------------------------------------------------------


@dataclass
class _SceneSolver:
    """A configured scene solver for one (robot, points, config, frame rate)."""

    ik: DiffIKSolver
    solve: Callable[..., Any]
    constraints: tuple[str, ...]
    points_fn: Callable[[Any], Any]
    floor_fn: Callable[[Any], Any] | None
    sphere_fn: Callable[[Any], Any] | None = None  # all collision spheres, (T, S, 3)
    hand_points_fn: Callable[[Any], Any] | None = None  # object hand/head surface points, (T, H, 3)
    terrain_hand_points_fn: Callable[[Any], Any] | None = None  # terrain hand/head points
    sole_points_fn: Callable[[Any], Any] | None = None  # dense stair-edge sole points
    self_collision_gap_fn: Callable[[Any], Any] | None = None  # active self-collision pairs (T, M)
    tasks: tuple[str, ...] = ()
    project_solve: Callable[..., Any] | None = None
    compiled: OrderedDict[tuple, Any] = field(default_factory=OrderedDict)
    project_compiled: OrderedDict[tuple, Any] = field(default_factory=OrderedDict)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def compiled_for(self, frames, static, q0) -> tuple[Any, float]:
        """Compiled solve for these argument shapes, and its compile time (0 if cached)."""
        leaves, tree = jax.tree.flatten((frames, static, q0))
        key = (tree, tuple(x.shape for x in leaves))
        with self.lock:
            fn = self.compiled.get(key)
            if fn is not None:
                self.compiled.move_to_end(key)
                return fn, 0.0
            start = time.perf_counter()
            fn = self.solve.lower(frames, static, q0).compile()
            elapsed = time.perf_counter() - start
            self.compiled[key] = fn
            evicted = False
            while len(self.compiled) > _MAX_COMPILED_PER_SCENE_SOLVER:
                self.compiled.popitem(last=False)
                evicted = True
            if evicted:
                _release_evicted_executables()
            return fn, elapsed

    def project_compiled_for(self, frames, static, q0) -> tuple[Any, float]:
        """Lazily compiled CBF posture-projector for violated smoother windows."""
        if self.project_solve is None:
            raise RuntimeError("CBF posture projector is not configured on this solver")
        leaves, tree = jax.tree.flatten((frames, static, q0))
        key = (tree, tuple(x.shape for x in leaves))
        with self.lock:
            fn = self.project_compiled.get(key)
            if fn is not None:
                self.project_compiled.move_to_end(key)
                return fn, 0.0
            start = time.perf_counter()
            fn = self.project_solve.lower(frames, static, q0).compile()
            elapsed = time.perf_counter() - start
            self.project_compiled[key] = fn
            evicted = False
            while len(self.project_compiled) > _MAX_COMPILED_PER_SCENE_SOLVER:
                self.project_compiled.popitem(last=False)
                evicted = True
            if evicted:
                _release_evicted_executables()
            return fn, elapsed


_SCENE_SOLVER_CACHE: OrderedDict[tuple, _SceneSolver] = OrderedDict()


def _build_scene_solver(
    model: FraxRobotModel,
    frax_config: FraxConfig,
    scene_config: FraxSceneConfig,
    fps: float,
    point_joints: list[int],
    point_offsets: NDArray,
    foot_joints: list[int],
    foot_offsets: NDArray,
    *,
    has_terrain: bool,
    has_stick: bool,
    terrain_window: int,
    n_objects: int = 0,
    hand_joints: list[int] | None = None,
    hand_offsets: NDArray | None = None,
    hand_sphere_joints: tuple[int, ...] = (),
    n_hand_obj_pts: int | None = None,
    terrain_hand_joints: list[int] | None = None,
    terrain_hand_offsets: NDArray | None = None,
    sole_point_joints: list[int] | None = None,
    sole_point_offsets: NDArray | None = None,
    sole_normal_joints: list[int] | None = None,
    sole_normal_local_ups: NDArray | None = None,
    has_no_slip: bool = False,
    no_slip_feet_support: tuple[tuple[NDArray, NDArray], ...] = (),
    arm_joints: list[int] | None = None,
    object_modes: tuple[str, ...] = (),
    extra_tasks: Sequence[Any] = (),
    extra_constraints: Sequence[Any] = (),
    extra_term_names: Sequence[str] = (),
    robot_model: URDFRobotModel | None = None,
    entries: Sequence[Any] | None = None,
) -> _SceneSolver:
    if has_stick and has_no_slip:
        raise ValueError("FootStickConstraint and NoSlipTask are mutually exclusive")
    robot = model.robot
    # Route scene barrier, joint-limit, and plant gains through the shared EMR gain policy
    # (honoring cbf_gain_dt_cap and high-fps caps); scene tracking retains its calibrated fps clock.
    gp = fps_gain_policy(
        fps,
        profile=frax_config.profile,
        cbf_gain_dt_cap=float(frax_config.cbf_gain_dt_cap),
    )
    gain = float(fps)
    dt = gp.dt
    cbf_gain = gp.cbf_gain
    jl_gain = gp.joint_limit_gain
    plant_gain = gp.plant_gain
    tasks: list[Task] = [
        _WeightedFrameTask(
            robot,
            point_joints,
            gain=gain,
            offsets=point_offsets,
            pos_key="pos",
            rot_key=None,
            w_key="w_pos",
        ),
        _WeightedFrameTask(
            robot,
            [model.nv_floating - 1],
            gain=gain,
            offsets=np.eye(4)[None],
            pos_key=None,
            rot_key="root_rmat",
            w_key="w_root",
        ),
    ]
    task_names = ["points", "root_rot"]
    sole_normal_joints = list(sole_normal_joints or [])
    if (
        has_terrain
        and scene_config.sole_normal_weight > 0.0
        and sole_normal_joints
        and sole_normal_local_ups is not None
    ):
        tasks.append(
            SoleTerrainNormalTask(
                robot,
                sole_normal_joints,
                sole_normal_local_ups,
                gain=gain,
                weight=float(scene_config.sole_normal_weight),
            )
        )
        task_names.append("sole_normal")
    if has_no_slip and no_slip_feet_support:
        tasks.append(
            make_no_slip_task(
                robot,
                no_slip_feet_support,
                weight=float(scene_config.terrain_no_slip_weight),
                plant_weight=float(scene_config.terrain_plant_weight),
                gain_plant=plant_gain,
                floor_z=(
                    float(scene_config.terrain_margin)
                    if has_terrain
                    else float(frax_config.floor_margin)
                ),
                terrain_key="terrain" if has_terrain else None,
            )
        )
        task_names.append("no_slip")
    arm_joints = list(arm_joints or [])
    if arm_joints and scene_config.arm_rotation_weight > 0.0:
        tasks.append(
            _WeightedFrameTask(
                robot,
                arm_joints,
                gain=gain,
                offsets=np.tile(np.eye(4), (len(arm_joints), 1, 1)),
                pos_key=None,
                rot_key="arm_rmat",
                w_key="w_arm",
            )
        )
        task_names.append("arm_rot")
    if extra_tasks:
        tasks.extend(extra_tasks)
        task_names.extend(str(n) for n in extra_term_names if n != "hand_spheres_body")

    lower, upper = _actuated_limits(model, frax_config)
    v_max = None
    if frax_config.velocity_limits:
        urdf = np.asarray(robot.actuated_joint_max_velocities, dtype=float)
        # Each substep integrates over a whole frame, so the frame's travel is the sum.
        limit = np.where(urdf > 0.0, urdf, np.inf) / float(scene_config.substeps)
        v_max = limit if np.isfinite(limit).any() else None
    constraints: list[Any] = [
        JointLimits(
            robot,
            q_min=lower,
            q_max=upper,
            v_max=v_max,
            v_min=None if v_max is None else -v_max,
            gain=jl_gain,
        )
    ]
    names = ["joint_limits" + ("" if v_max is None else "+velocity")]
    terrain_hand_joints = list(terrain_hand_joints or [])
    sole_point_joints = list(sole_point_joints or [])
    if has_terrain and model.has_collision and model.floor_sphere_idxs:
        terrain_extra_kwargs: dict[str, Any] = {}
        if terrain_hand_joints:
            terrain_extra_kwargs.update(
                {
                    "point_joints": terrain_hand_joints,
                    "point_offsets": terrain_hand_offsets,
                    "point_margin": float(scene_config.terrain_margin)
                    + float(scene_config.terrain_point_margin),
                    "point_max_rows": int(scene_config.terrain_point_rows),
                }
            )
        if sole_point_joints:
            terrain_extra_kwargs.update(
                {
                    "sole_point_joints": sole_point_joints,
                    "sole_point_offsets": sole_point_offsets,
                    "sole_point_radius": float(scene_config.sole_edge_radius),
                    "sole_point_margin": float(scene_config.terrain_margin),
                    "sole_point_max_rows": int(scene_config.sole_edge_rows),
                }
            )
        constraints.append(
            TerrainConstraint(
                robot,
                sphere_idxs=np.asarray(model.floor_sphere_idxs),
                max_rows=int(scene_config.terrain_rows),
                gain=cbf_gain,
                margin=float(scene_config.terrain_margin),
                window=terrain_window,
                **terrain_extra_kwargs,
            )
        )
        names.append("terrain")
    elif frax_config.floor and not has_terrain and model.has_collision and model.floor_sphere_idxs:
        constraints.append(
            FloorConstraint(
                robot,
                sphere_idxs=np.asarray(model.floor_sphere_idxs),
                max_rows=_FLOOR_MAX_ROWS,
                gain=cbf_gain,
                margin=float(frax_config.floor_margin),
            )
        )
        names.append("floor")
    hand_joints = list(hand_joints or [])
    modes = object_modes if len(object_modes) == n_objects else ("sdf",) * n_objects
    if n_objects and model.has_collision:
        hand_kwargs: dict[str, Any] = {}
        if hand_joints:
            # The hand points cover the hand meshes: their spheres need no extra clearance.
            hand_kwargs = {
                "sphere_margins": np.where(
                    np.isin(_sphere_joints(robot), hand_sphere_joints),
                    float(scene_config.object_hand_sphere_margin),
                    float(scene_config.object_margin),
                ),
                "point_joints": hand_joints,
                "point_offsets": hand_offsets,
                "point_margin": float(scene_config.object_point_margin),
            }
        for k in range(n_objects):
            if modes[k] == "convex_parts":
                pts_tol = None
                if hand_joints:
                    n_h = len(hand_joints) if n_hand_obj_pts is None else int(n_hand_obj_pts)
                    n_h = max(0, min(n_h, len(hand_joints)))
                    pts_tol = np.zeros(len(hand_joints), dtype=float)
                    pts_tol[:n_h] = float(scene_config.object_convex_contact_tolerance)
                constraints.append(
                    ConvexPartObjectConstraint(
                        robot,
                        index=k,
                        max_rows=int(scene_config.object_rows),
                        gain=cbf_gain,
                        margin=float(scene_config.object_margin),
                        contact_tolerance=float(scene_config.object_convex_contact_tolerance),
                        point_contact_tolerance=pts_tol,
                        **hand_kwargs,
                    )
                )
            else:
                constraints.append(
                    ObjectConstraint(
                        robot,
                        index=k,
                        max_rows=int(scene_config.object_rows),
                        gain=cbf_gain,
                        margin=float(scene_config.object_margin),
                        **hand_kwargs,
                    )
                )
        names.append("objects")
    if has_stick:
        constraints.append(
            FootStickConstraint(
                robot,
                foot_joints,
                foot_offsets,
                gain=gain,
            )
        )
        names.append("foot_stick")
    sc_gap_fn = None
    if frax_config.self_collision and model.has_self_collision:
        added_sc = False
        if frax_config.self_collision_mode == "capsules" and model.proxies is not None:
            from hhtools.retarget.frax_backend.constraints import (
                CapsuleSelfCollision,
                compute_capsule_zero_pose_margins,
            )

            cap_joints: list[int] = []
            cap_p0: list[NDArray[np.float64]] = []
            cap_p1: list[NDArray[np.float64]] = []
            cap_r: list[float] = []
            link_cap_ids: dict[str, list[int]] = {}
            for link, clist in sorted(model.proxies.capsules.items()):
                frame = model.link_frames.get(link)
                if frame is None:
                    continue
                j_idx, tf_l = frame
                for cap in clist:
                    link_cap_ids.setdefault(link, []).append(len(cap_joints))
                    cap_joints.append(j_idx)
                    cap_p0.append(tf_l[:3, :3] @ np.asarray(cap.p0, dtype=np.float64) + tf_l[:3, 3])
                    cap_p1.append(tf_l[:3, :3] @ np.asarray(cap.p1, dtype=np.float64) + tf_l[:3, 3])
                    cap_r.append(float(cap.radius))
            pair_idxs = [
                (ia, ib)
                for la, lb in model.proxies.capsule_pairs
                if la in link_cap_ids and lb in link_cap_ids
                for ia in link_cap_ids[la]
                for ib in link_cap_ids[lb]
                if cap_joints[ia] != cap_joints[ib]
            ]
            if pair_idxs:
                sc_margin: Any = float(frax_config.self_collision_margin)
                if frax_config.self_collision_zero_pose_clearance:
                    sc_margin = compute_capsule_zero_pose_margins(
                        robot,
                        cap_joints,
                        cap_p0,
                        cap_p1,
                        cap_r,
                        pair_idxs,
                        margin=float(frax_config.self_collision_margin),
                    )
                sc_cap = CapsuleSelfCollision(
                    robot,
                    joint_idx=cap_joints,
                    p0=cap_p0,
                    p1=cap_p1,
                    radius=cap_r,
                    pairs=pair_idxs,
                    max_rows=int(frax_config.self_collision_rows),
                    gain=cbf_gain,
                    margin=sc_margin,
                )
                constraints.append(sc_cap)
                names.append("self_collision_capsules")
                added_sc = True

                def _sc_cap_gap(q, _c=sc_cap):
                    return _c.distances(robot.joint_to_world_transforms(q))[0]

                sc_gap_fn = jax.jit(jax.vmap(_sc_cap_gap))
        if not added_sc:
            sc_sph = SelfCollisionConstraint(
                robot, max_rows=int(frax_config.self_collision_rows), gain=cbf_gain
            )
            constraints.append(sc_sph)
            names.append("self_collision")

            def _sc_sph_gap(q, _c=sc_sph):
                pos_s = robot._link_collision_positions(robot.joint_to_world_transforms(q))
                return robot._self_collision_distances_from_link_data(pos_s, _c.radii) - _c.margin

            sc_gap_fn = jax.jit(jax.vmap(_sc_sph_gap))

    if extra_constraints:
        constraints.extend(extra_constraints)
        if "hand_spheres_body" in extra_term_names:
            names.append("hand_spheres_body")

    eff_reg = _regularization(model, frax_config, robot=robot_model, entries=entries)
    solver = DiffIKSolver(
        robot,
        tasks,
        constraints,
        regularization=eff_reg,
        damping=float(frax_config.damping),
        solver_tol=float(frax_config.solver_tol),
    )
    max_iters = int(frax_config.converge_max_iters)
    substeps = int(scene_config.substeps)

    def solve(frames, static, q0):
        def ref_of(frame):
            return {**frame, **static}

        first = jax.tree.map(lambda x: x[0], frames)
        rest = jax.tree.map(lambda x: x[1:], frames)
        state, init_iters, init_converged = _converge_first_frame(
            solver, q0, ref_of(first), max_iters, dt, 1e-3 * fps
        )

        def body(state, frame):
            ref = ref_of(frame)
            for _ in range(substeps):  # each substep re-linearises at the new configuration
                state, _v, info = solver.step(state, ref, dt)
            return state, (state.q, info)

        _, (q, infos) = jax.lax.scan(body, state, rest)
        return jnp.concatenate([state.q[None], q]), infos, init_iters, init_converged

    # Lightweight posture-tracking CBF projector for gated smoother windows:
    # tracks smoothed root SE(3) + actuated DOFs under the exact same barrier constraints
    # (excluding FootStickConstraint) with NO frame-0 converge jump.
    proj_constraints = [c for c in constraints if not isinstance(c, FootStickConstraint)]
    proj_tasks: list[Task] = [
        _WeightedFrameTask(
            robot,
            [model.nv_floating - 1],
            gain=gain,
            offsets=np.eye(4)[None],
            pos_key="proj_root_pos",
            rot_key=None,
            w_key="proj_w_root",
        ),
        _WeightedFrameTask(
            robot,
            [model.nv_floating - 1],
            gain=gain,
            offsets=np.eye(4)[None],
            pos_key=None,
            rot_key="proj_root_rmat",
            w_key="proj_w_root",
        ),
    ]
    if model.nv > model.nv_floating:
        proj_tasks.append(
            JointTask(
                robot,
                idxs=np.arange(model.nv_floating, model.nv, dtype=int),
                ref_key="proj_q_act",
                gain=gain,
                weight=2.0,
            )
        )
    proj_solver = DiffIKSolver(
        robot,
        proj_tasks,
        proj_constraints,
        regularization=eff_reg,
        damping=float(frax_config.damping),
        solver_tol=float(frax_config.solver_tol),
    )

    def project_solve(proj_frames, static, q0):
        def ref_of(frame):
            return {**frame, **static}

        state0 = proj_solver.init(q0)

        def body(state, frame):
            ref = ref_of(frame)
            for _ in range(2):
                state, _v, _info = proj_solver.step(state, ref, dt)
            return state, state.q

        # Scan from frame 0: if q0 is feasible, task error is 0 so q[0] stays exact;
        # if a window begins at clip frame 0 and is violated, frame 0 is projected too.
        _, q_all = jax.lax.scan(body, state0, proj_frames)
        return q_all

    pj = np.asarray(point_joints)
    po = np.asarray(point_offsets, dtype=float)[:, :3, 3]

    def points(q):
        tfs = robot.joint_to_world_transforms(q)[pj]
        return jnp.einsum("pab,pb->pa", tfs[:, :3, :3], po) + tfs[:, :3, 3]

    floor_fn = None
    if model.has_collision and model.floor_sphere_idxs:
        floor = np.asarray(model.floor_sphere_idxs)

        def floor_fn(q):
            return robot._link_collision_positions(robot.joint_to_world_transforms(q))[floor]

        floor_fn = jax.jit(jax.vmap(floor_fn))

    sphere_fn = None
    if model.has_collision:

        def sphere_fn(q):
            return robot._link_collision_positions(robot.joint_to_world_transforms(q))

        sphere_fn = jax.jit(jax.vmap(sphere_fn))

    hand_points_fn = None
    if hand_joints:
        hj = np.asarray(hand_joints)
        ho = np.asarray(hand_offsets, dtype=float)[:, :3, 3]

        def hand_points(q):
            tfs = robot.joint_to_world_transforms(q)[hj]
            return jnp.einsum("pab,pb->pa", tfs[:, :3, :3], ho) + tfs[:, :3, 3]

        hand_points_fn = jax.jit(jax.vmap(hand_points))

    terrain_hand_points_fn = None
    if terrain_hand_joints:
        thj = np.asarray(terrain_hand_joints)
        tho = np.asarray(terrain_hand_offsets, dtype=float)[:, :3, 3]

        def terrain_hand_points(q):
            tfs = robot.joint_to_world_transforms(q)[thj]
            return jnp.einsum("pab,pb->pa", tfs[:, :3, :3], tho) + tfs[:, :3, 3]

        terrain_hand_points_fn = jax.jit(jax.vmap(terrain_hand_points))

    sole_points_fn = None
    if sole_point_joints:
        spj = np.asarray(sole_point_joints)
        spo = np.asarray(sole_point_offsets, dtype=float)[:, :3, 3]

        def sole_points(q):
            tfs = robot.joint_to_world_transforms(q)[spj]
            return jnp.einsum("pab,pb->pa", tfs[:, :3, :3], spo) + tfs[:, :3, 3]

        sole_points_fn = jax.jit(jax.vmap(sole_points))

    return _SceneSolver(
        ik=solver,
        solve=jax.jit(solve),
        constraints=tuple(names),
        points_fn=jax.jit(jax.vmap(points)),
        floor_fn=floor_fn,
        sphere_fn=sphere_fn,
        hand_points_fn=hand_points_fn,
        terrain_hand_points_fn=terrain_hand_points_fn,
        sole_points_fn=sole_points_fn,
        self_collision_gap_fn=sc_gap_fn,
        tasks=tuple(task_names),
        project_solve=jax.jit(project_solve),
    )


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


class FraxScenePipeline:
    """Terrain-aware FRAX retarget on the interaction-mesh front half.

    Args:
        robot: Loaded robot (with a MuJoCo model, as the interaction-mesh pipeline needs).
        scaler: Human-to-robot scaler.
        frax_config: Solver options; defaults to the robot's ``retarget.frax`` block.
        scene_config: Scene-solve options.
        front_config: Options of the composed interaction-mesh front half.
    """

    def __init__(
        self,
        robot: URDFRobotModel,
        scaler,
        *,
        frax_config: FraxConfig | None = None,
        scene_config: FraxSceneConfig | None = None,
        front_config: InteractionMeshPipelineConfig | None = None,
        is_r2r: bool = False,
    ) -> None:
        self._jax_state = configure_jax()
        self._is_r2r = bool(is_r2r)
        self.robot = robot
        # FRAX collides with the terrain columns, so its foot targets only need to clear those
        # (not the interpolated surface that the interaction-mesh solver uses).
        self.front = InteractionMeshPipeline(
            robot=robot,
            scaler=scaler,
            cfg=dataclasses.replace(
                front_config or InteractionMeshPipelineConfig(),
                terrain_foot_target_surface="columns",
            ),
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
                preset_cfg = frax_config_for_preset(robot.preset, scene=True)
                self.frax_config = (
                    preset_cfg.with_overrides(hand_retarget_mode="off")
                    if preset_cfg.hand_retarget_mode != "off"
                    else preset_cfg
                )
        else:
            self.frax_config = (
                frax_config
                if frax_config is not None
                else frax_config_for_preset(robot.preset, scene=True)
            )
        if scene_config is not None:
            self.scene_config = scene_config
        else:
            resolved_prof = (
                str(getattr(self.frax_config, "profile", "legacy") or "legacy").strip().lower()
            )
            self.scene_config = (
                FraxSceneConfig.from_profile("emr") if resolved_prof == "emr" else FraxSceneConfig()
            )
        # Collision spheres are needed for the terrain barrier even with the flat floor off.
        # Keep full finger collision geometry until a motion's actual planned hand sides are known.
        self.frax_model = _frax_model_for(
            robot,
            self.frax_config.with_overrides(floor=True),
            active_hand_sides=frozenset(),
        )
        self._last_active_frax_model = self.frax_model
        self._scene: MujocoScene | None = None
        self._point_frames: dict[tuple, tuple[list[int], NDArray]] = {}
        self._hand_stage: Any = None
        if self.frax_config.hand_retarget_mode != "off":
            from hhtools.retarget.frax_backend.hoi_two_stage import (
                HandStage,
                TwoStageHOIConfig,
            )

            self._hand_stage = HandStage(
                robot,
                TwoStageHOIConfig(mode=self.frax_config.hand_retarget_mode),
            )

    @classmethod
    def from_calibration(
        cls,
        robot: URDFRobotModel,
        motion: Motion,
        calibration_path: str,
        *,
        human_height: float = 1.7,
        frax_config: FraxConfig | None = None,
        scene_config: FraxSceneConfig | None = None,
        front_config: InteractionMeshPipelineConfig | None = None,
    ) -> FraxScenePipeline:
        front = InteractionMeshPipeline.from_calibration(
            robot, motion, calibration_path, human_height=human_height, cfg=front_config
        )
        return cls(
            robot,
            front.scaler,
            frax_config=frax_config,
            scene_config=scene_config,
            front_config=front.cfg,
        )

    def execution_provenance(self) -> dict[str, object]:
        return _execution_provenance(self._jax_state)

    # ---- helpers ---------------------------------------------------------------

    def _frames_for(self, scene: MujocoScene, points: list[RobotMpcPoint]):
        key = _point_key(points)
        cached = self._point_frames.get(key)
        if cached is None:
            cached = _frax_point_frames(self.frax_model, scene.model, points)
            self._point_frames[key] = cached
        return cached

    def _solver_for(
        self,
        fps,
        point_joints,
        point_offsets,
        foot_joints,
        foot_offsets,
        has_terrain,
        has_stick,
        terrain_window,
        n_objects=0,
        hand_joints=(),
        hand_offsets=None,
        hand_sphere_joints=(),
        n_hand_obj_pts=None,
        terrain_hand_joints=(),
        terrain_hand_offsets=None,
        sole_point_joints=(),
        sole_point_offsets=None,
        sole_normal_joints=(),
        sole_normal_local_ups=None,
        has_no_slip=False,
        no_slip_feet_support=(),
        arm_joints=(),
        object_modes=(),
        extra_tasks=(),
        extra_constraints=(),
        extra_term_names=(),
        extra_key=(),
        model: FraxRobotModel | None = None,
    ) -> _SceneSolver:
        model = self.frax_model if model is None else model
        ns_key = tuple((tuple(int(x) for x in j), _offset_key(p)) for j, p in no_slip_feet_support)
        key: tuple[Any, ...] = (
            model.cache_key,
            self.frax_config,
            self.scene_config,
            round(float(fps), 6),
            tuple(point_joints),
            _offset_key(point_offsets),
            tuple(foot_joints),
            _offset_key(foot_offsets),
            has_terrain,
            has_stick,
            terrain_window,
            n_objects,
            tuple(hand_joints),
            () if not len(hand_joints) else _offset_key(hand_offsets),
            tuple(hand_sphere_joints),
            n_hand_obj_pts,
            tuple(terrain_hand_joints),
            () if not len(terrain_hand_joints) else _offset_key(terrain_hand_offsets),
            tuple(sole_point_joints),
            () if not len(sole_point_joints) else _offset_key(sole_point_offsets),
            tuple(sole_normal_joints),
            () if sole_normal_local_ups is None else _offset_key(sole_normal_local_ups),
            bool(has_no_slip),
            ns_key,
            tuple(arm_joints),
            tuple(object_modes),
        )
        if extra_key:
            key = (*key, extra_key)
        with _CACHE_LOCK:
            solver = _SCENE_SOLVER_CACHE.get(key)
            if solver is not None:
                _SCENE_SOLVER_CACHE.move_to_end(key)
                return solver
            from hhtools.retarget.ik_mapping import resolve_ik_map

            scene_entries = resolve_ik_map(
                self.robot.preset, [link.name for link in self.robot.links]
            ).entries
            solver = _build_scene_solver(
                model,
                self.frax_config,
                self.scene_config,
                fps,
                point_joints,
                point_offsets,
                foot_joints,
                foot_offsets,
                has_terrain=has_terrain,
                has_stick=has_stick,
                terrain_window=terrain_window,
                n_objects=n_objects,
                hand_joints=list(hand_joints),
                hand_offsets=hand_offsets,
                hand_sphere_joints=tuple(hand_sphere_joints),
                n_hand_obj_pts=n_hand_obj_pts,
                terrain_hand_joints=list(terrain_hand_joints),
                terrain_hand_offsets=terrain_hand_offsets,
                sole_point_joints=list(sole_point_joints),
                sole_point_offsets=sole_point_offsets,
                sole_normal_joints=list(sole_normal_joints),
                sole_normal_local_ups=sole_normal_local_ups,
                has_no_slip=bool(has_no_slip),
                no_slip_feet_support=tuple(no_slip_feet_support),
                arm_joints=list(arm_joints),
                object_modes=tuple(object_modes),
                extra_tasks=extra_tasks,
                extra_constraints=extra_constraints,
                extra_term_names=extra_term_names,
                robot_model=self.robot,
                entries=scene_entries,
            )
            _SCENE_SOLVER_CACHE[key] = solver
            while len(_SCENE_SOLVER_CACHE) > _MAX_CACHED_SCENE_SOLVERS:
                _SCENE_SOLVER_CACHE.popitem(last=False)
        return solver

    def _scene_arm_rotation_targets(
        self,
        points: list[RobotMpcPoint],
        point_joints: list[int],
        point_offsets: NDArray[np.float64],
        targets: NDArray[np.float64],
    ) -> tuple[list[int], NDArray[np.float64] | None]:
        """Compute calibration-free elbow-plane arm rotations in the robot's URDF rest basis.

        Consumes :mod:`hhtools.retarget.frax_backend.arms` directly using the robot's own
        zero-pose upper-arm/forearm geometry and the scaled scene target positions
        ``(shoulder, elbow, wrist)``.  Targets the actual 3-DOF upper-arm joint
        (``parent_idxs[j_elbow]``) and forearm joint (``j_elbow``) so single-DOF
        shoulder-pitch links are never twisted and Y-up vs Z-up calibration offsets
        cannot misalign the scene world frame.
        """
        from hhtools.retarget.frax_backend.arms import (
            _infer_torso_forward,
            bone_arm_rotations_for_side,
            compute_dual_arm_rest_basis,
            orthonormal_frame,
        )

        T = int(targets.shape[0])
        if T == 0:
            return [], None
        sem_to_i = {str(p.semantic): i for i, p in enumerate(points)}
        ik_map = dict(self.robot.preset.ik_map or {})
        model = self.frax_model
        q_def = np.asarray(model.robot.default_configuration, dtype=np.float64)
        tfs_def = np.asarray(model.robot.joint_to_world_transforms(jnp.asarray(q_def)))
        parents = [int(p) for p in model.robot.parent_idxs]

        def _fk_pt(idx: int) -> NDArray[np.float64]:
            j = point_joints[idx]
            return tfs_def[j, :3, :3] @ point_offsets[idx, :3, 3] + tfs_def[j, :3, 3]

        i_ls = sem_to_i.get("left_shoulder")
        i_rs = sem_to_i.get("right_shoulder")
        i_hip = sem_to_i.get("hips", sem_to_i.get("pelvis"))
        i_ch = sem_to_i.get("chest", sem_to_i.get("torso"))
        if i_ls is None or i_rs is None or i_hip is None:
            return [], None

        p_ls0, p_rs0, p_hip0 = _fk_pt(i_ls), _fk_pt(i_rs), _fk_pt(i_hip)
        p_ch0 = _fk_pt(i_ch) if i_ch is not None else 0.5 * (p_ls0 + p_rs0)
        up0_raw = p_ch0 - p_hip0
        up0_n = float(np.linalg.norm(up0_raw))
        if up0_n < 1e-4 or float(np.linalg.norm(p_ls0 - p_rs0)) < 1e-4:
            return [], None
        fwd0 = _infer_torso_forward(p_ls0, p_rs0, p_hip0, p_ch0)
        up0 = up0_raw / up0_n
        R_torso0 = orthonormal_frame(fwd0, up0)

        fwd_t = np.empty((T, 3), dtype=np.float64)
        R_torso_t = np.empty((T, 3, 3), dtype=np.float64)
        for t in range(T):
            p_lst = targets[t, i_ls]
            p_rst = targets[t, i_rs]
            p_hipt = targets[t, i_hip]
            p_cht = targets[t, i_ch] if i_ch is not None else 0.5 * (p_lst + p_rst)
            ft = _infer_torso_forward(p_lst, p_rst, p_hipt, p_cht)
            ut_raw = p_cht - p_hipt
            ut_n = float(np.linalg.norm(ut_raw))
            ut = ut_raw / ut_n if ut_n > 1e-6 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
            fwd_t[t] = ft
            R_torso_t[t] = orthonormal_frame(ft, ut)
        # Delta torso rotation from robot rest frame to frame t: R_torso_t @ R_torso0^T
        dR_torso = np.einsum("tij,kj->tik", R_torso_t, R_torso0)

        torso_joints = {point_joints[idx] for idx in (i_hip, i_ch) if idx is not None} | set(
            range(model.nv_floating)
        )

        arm_joints: list[int] = []
        rmats_per_joint: list[NDArray[np.float64]] = []
        seen_j: set[int] = set()
        for side in ("left", "right"):
            ks, ke, kw = f"{side}_shoulder", f"{side}_elbow", f"{side}_wrist"
            if not (ks in sem_to_i and ke in sem_to_i and kw in sem_to_i):
                continue
            elb_entry = ik_map.get(ke)
            if isinstance(elb_entry, str):
                elb_link = elb_entry
            elif isinstance(elb_entry, dict):
                elb_link = str(
                    elb_entry.get("r_body") or elb_entry.get("body") or elb_entry.get("link") or ""
                )
            else:
                elb_link = str(
                    getattr(elb_entry, "r_body", "") or getattr(elb_entry, "body", "") or ""
                )
            if not elb_link or elb_link not in model.link_frames:
                continue
            j_elb = int(model.link_frames[elb_link][0])
            j_up = int(parents[j_elb]) if 0 <= j_elb < len(parents) else -1
            use_up = j_up >= model.nv_floating and j_up not in torso_joints and j_up != j_elb
            j_up_eff = j_up if use_up else j_elb
            p_s0 = _fk_pt(sem_to_i[ks])
            p_e0 = _fk_pt(sem_to_i[ke])
            p_w0 = _fk_pt(sem_to_i[kw])
            if float(np.linalg.norm(p_w0 - p_e0)) < 1e-3:
                tip_idx = sem_to_i.get(f"{kw}:hand_tip")
                if tip_idx is not None:
                    p_w0 = _fk_pt(tip_idx)
            if float(np.linalg.norm(p_w0 - p_e0)) < 1e-3:
                w_entry = ik_map.get(kw)
                w_link = w_entry if isinstance(w_entry, str) else ""
                if w_link and w_link in model.link_frames:
                    jw, T_jw = model.link_frames[w_link]
                    p_w0 = tfs_def[jw, :3, :3] @ T_jw[:3, 3] + tfs_def[jw, :3, 3]
            try:
                basis = compute_dual_arm_rest_basis(
                    p_s0,
                    p_e0,
                    p_w0,
                    tfs_def[j_up_eff, :3, :3],
                    tfs_def[j_elb, :3, :3],
                    forward_world_0=fwd0,
                )
            except ValueError:
                continue
            r_up_fb = np.einsum("tij,jk->tik", dR_torso, tfs_def[j_up_eff, :3, :3])
            r_fo_fb = np.einsum("tij,jk->tik", dR_torso, tfs_def[j_elb, :3, :3])
            r_up, r_fo = bone_arm_rotations_for_side(
                targets[:, sem_to_i[ks]],
                targets[:, sem_to_i[ke]],
                targets[:, sem_to_i[kw]],
                r_up_fb,
                r_fo_fb,
                basis=basis,
                forward_world=fwd_t,
            )
            if use_up and j_up not in seen_j:
                arm_joints.append(j_up)
                seen_j.add(j_up)
                rmats_per_joint.append(r_up)
            if j_elb not in seen_j:
                arm_joints.append(j_elb)
                seen_j.add(j_elb)
                rmats_per_joint.append(r_fo)

        if not arm_joints:
            return [], None
        return arm_joints, np.stack(rmats_per_joint, axis=1)  # (T, A, 3, 3)

    def _empty_result(self, motion: Motion) -> RetargetedMotion:
        return RetargetedMotion(
            name=motion.name or "frax_scene",
            joint_q=np.zeros((0, 7 + len(self.robot.dof_names())), dtype=np.float32),
            sample_rate=float(motion.framerate),
            dof_names=self.robot.dof_names(),
            root_coord_count=7,
            meta={
                "robot": self.robot.preset.name,
                "retarget_backend": "frax",
                "execution_provenance": self.execution_provenance(),
            },
        )

    def _initial_q(
        self,
        points,
        joints,
        offsets,
        pos0,
        root_rmat0,
        w_root0,
        *,
        model: FraxRobotModel | None = None,
    ) -> NDArray:
        """Frax ``q`` at the first frame: mid-range joints, root fitted to the first targets."""
        model = self.frax_model if model is None else model
        lower, upper = _actuated_limits(model, self.frax_config)
        joints0 = np.zeros(len(lower))
        outside = (joints0 < lower) | (joints0 > upper)
        joints0[outside] = 0.5 * (lower[outside] + upper[outside])
        q = np.array(model.robot.default_configuration, dtype=np.float64)
        q[:7] = (0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0)
        q[7:] = joints0
        a = _fk_points(model, q, joints, offsets)
        b = np.asarray(pos0, dtype=np.float64)
        if w_root0 > 0.0:
            R = np.asarray(root_rmat0, dtype=np.float64)
            t = b.mean(axis=0) - R @ a.mean(axis=0)
        else:
            R, t = _rigid_fit(a, b)
        from scipy.spatial.transform import Rotation

        x, y, z, w = Rotation.from_matrix(R).as_quat()
        q[:3] = t
        q[3:7] = (w, x, y, z)
        return q

    # ---- run -------------------------------------------------------------------

    def run(
        self,
        motion: Motion,
        *,
        progress_callback: Callable[[str, int, int], None] | None = None,
    ) -> RetargetedMotion:
        """Retarget ``motion`` (with its terrain, if any) in one compiled FRAX solve.

        ``progress_callback(stage, done, total)`` is called for the stages
        ``precompute`` (front half), ``build`` (terrain grid, object SDFs,
        solver build), ``mpc`` (the compiled scan, reported as 0/T then T/T)
        and ``post`` (back half).  An exception raised by the callback aborts
        the run, but only where the callback is called: before the front half,
        before building, before the solve, after the solve and before the
        back half.  It cannot interrupt the compiled scan (or its first-time
        compilation) once that has started; the solve of the bundled clips
        takes a few seconds.
        """
        from hhtools.retarget.clip_ground_snap import snap_joint_q_clip_floor_with_status
        from hhtools.robot.retarget_profile import apply_upper_body_roll_narrowing_post_ik

        def stage(name: str, done: int, total: int) -> None:
            # Exceptions propagate on purpose: callers cancel a run by raising
            # from the callback (e.g. ``JobCancelledError``).  Cancellation is
            # therefore honoured at these stage boundaries only, not inside
            # the compiled scan.
            if progress_callback is not None:
                progress_callback(name, done, total)

        if motion.num_frames == 0:
            return self._empty_result(motion)

        model = self.frax_model
        cfg = self.scene_config
        n = int(motion.num_frames)
        stage("precompute", 0, n)
        if self._scene is None:
            self._scene = MujocoScene.from_robot(self.robot)
        scene = self._scene
        st = self.front.prepare_scene_targets(motion, mj_model=scene.model)
        stage("precompute", n, n)
        stage("build", 0, n)
        points = st.robot_points
        T, P = st.positions.shape[0], len(points)
        point_joints, point_offsets = self._frames_for(scene, points)
        fps = float(motion.framerate)

        # ---- terrain ----
        terrain = self.front.scaled_terrain(motion, st.z_min, st.smpl_scale)
        static: dict[str, Any] = {}
        grid = None
        window = 0
        targets = np.asarray(st.positions, dtype=np.float64)
        if terrain is not None:
            grid = build_terrain_grid(
                terrain.hf,
                terrain.min_point,
                terrain.dx,
                shape_bucket=int(cfg.grid_bucket),
            )
            static["terrain"] = grid.as_ref()
            window = int(np.clip(np.ceil(cfg.terrain_reach / grid.dx), 2, 12))

        # ---- objects ----
        object_sdfs: list[ObjectSDF] = []
        object_parts_refs: list[dict | None] = []
        object_modes: list[str] = []
        object_build_s: list[float] = []
        object_pos = object_rot = None
        if cfg.objects and motion.objects and model.has_collision:
            # The solver frame of the front half: (p - [0, 0, z_min]) * smpl_scale.
            shift = np.array([0.0, 0.0, float(st.z_min)])
            tracks = []
            for k, ob in enumerate(motion.objects):
                p = np.asarray(ob.positions, dtype=np.float64)
                q_obj = np.asarray(ob.quaternions, dtype=np.float64)
                if len(p) == 0 or len(q_obj) == 0 or len(q_obj) < len(p):
                    raise ValueError(
                        f"object {k} ({getattr(ob, 'name', '')!r}) has empty or mismatched "
                        f"trajectory (positions={len(p)}, quaternions={len(q_obj)}); "
                        "fix or drop the object track before retargeting"
                    )
                if not (np.isfinite(p).all() and np.isfinite(q_obj).all()):
                    raise ValueError(
                        f"object {k} ({getattr(ob, 'name', '')!r}) has non-finite positions or "
                        "quaternions; fix or drop the object track before retargeting"
                    )
                idx = np.minimum(np.arange(T), len(p) - 1)
                tracks.append(((p[idx] - shift) * float(st.smpl_scale), q_obj[idx]))
            object_pos = np.stack([t[0] for t in tracks], axis=1)  # (T, K, 3)
            object_rot = np.stack(
                [_rotation_matrices(t[1]) for t in tracks], axis=1
            )  # (T, K, 3, 3)

            # Optional source hand points (world) for open-container hand_free_solid carving.
            src_hand_world: NDArray[np.float64] | None = None
            if cfg.object_cavity_fill:
                h_groups = hand_target_groups(points)
                h_cols = sorted({idx_i for idxs, _ in h_groups.values() for idx_i in idxs})
                if h_cols:
                    src_hand_world = np.asarray(targets[:, h_cols, :], dtype=np.float64)

            build_start = time.perf_counter()
            pad = object_grid_pad(
                float(np.max(np.asarray(model.robot.flat_collision_radii))),
                float(cfg.object_margin),
            )
            for k, ob in enumerate(motion.objects):
                tic = time.perf_counter()
                hand_local = None
                if cfg.object_cavity_fill and src_hand_world is not None:
                    # Transform source hand targets into object k's local frame: (p - pos) @ rot.
                    rel_h = src_hand_world - object_pos[:, k : k + 1, :]
                    hand_local = np.einsum("tpi,tij->tpj", rel_h, object_rot[:, k]).reshape(-1, 3)
                sdf = build_object_sdf(
                    ob,
                    st.smpl_scale,
                    dx=float(cfg.object_grid_dx),
                    pad=pad,
                    shape_bucket=int(cfg.object_grid_bucket),
                    cavity_fill=bool(cfg.object_cavity_fill),
                    cavity_ratio_threshold=float(cfg.object_cavity_ratio_threshold),
                    hand_local_points=hand_local,
                    hand_clearance=float(cfg.object_cavity_hand_clearance),
                )
                object_build_s.append(round(time.perf_counter() - tic, 3))
                object_sdfs.append(sdf)

                use_parts = False
                parts_ref = None
                if cfg.object_convex_parts and (
                    not sdf.cavity_applied or cfg.object_convex_parts_force_hull
                ):
                    from hhtools.retarget.frax_backend.convex_parts import coacd_available

                    if cfg.object_convex_parts_force_hull or coacd_available():
                        decomp = build_object_convex_parts(
                            ob,
                            st.smpl_scale,
                            max_parts=int(cfg.object_convex_max_parts),
                            max_planes=int(cfg.object_convex_max_planes),
                            contact_tolerance=float(cfg.object_convex_contact_tolerance),
                            use_coacd=True,
                        )
                        if decomp.source == "coacd" or cfg.object_convex_parts_force_hull:
                            parts_ref = decomp.as_ref(
                                pad_parts=int(cfg.object_convex_max_parts),
                                pad_planes=int(cfg.object_convex_max_planes),
                            )
                            static[f"object_parts_{k}"] = parts_ref
                            use_parts = True
                if not use_parts:
                    static[f"object_sdf_{k}"] = sdf.as_ref()
                object_parts_refs.append(parts_ref)
                object_modes.append("convex_parts" if use_parts else "sdf")
            _LOG.info(
                "FRAX object SDFs: %d object(s) in %.2fs",
                len(object_sdfs),
                time.perf_counter() - build_start,
            )

        max_pmap_devices, object_sdf_bytes = max_pmap_devices_for_sdfs(
            object_sdfs, max_total_bytes=int(cfg.max_sdf_pmap_bytes)
        )

        # ---- optional multi-slice head clearance points ----
        head_pts: list[RobotMpcPoint] = []
        if cfg.head_clearance and model.has_collision:
            ik_head = (self.robot.preset.ik_map or {}).get("head")
            head_links = (ik_head,) if isinstance(ik_head, str) and ik_head else ()
            head_pts = head_clearance_points(
                scene.model,
                head_links=head_links,
                n_slices=int(cfg.head_clearance_slices),
                points_per_slice=int(cfg.head_clearance_points_per_slice),
            )

        # ---- Phase 4 Stage 1: optional dexterous hand planning ----
        hand_plan: Any = None
        hand_extra_tasks: list[Any] = []
        hand_extra_constraints: list[Any] = []
        hand_extra_names: list[str] = []
        hand_extra_frames: dict[str, Any] = {}
        hand_extra_key: tuple[Any, ...] = ()
        active_hand_sides: frozenset[str] = frozenset()
        active_hand_descendants: frozenset[str] = frozenset()
        if self._hand_stage is not None:
            hand_plan = self._hand_stage.solve(
                motion,
                z_min=float(st.z_min),
                smpl_scale=float(st.smpl_scale),
                object_sdfs=object_sdfs,
                object_pos=object_pos,
                object_rot=object_rot,
            )
            if hand_plan is not None:
                from hhtools.retarget.dexterous.model import hand_descendant_links
                from hhtools.retarget.frax_backend.hoi_two_stage import make_two_stage_body_terms

                active_hand_sides = frozenset(hand_plan.sides)
                active_hand_descendants = frozenset(
                    hand_descendant_links(self.robot, sides=active_hand_sides)
                )
                model = _frax_model_for(
                    self.robot,
                    self.frax_config.with_overrides(floor=True),
                    active_hand_sides=active_hand_sides,
                )
                gp_hand = fps_gain_policy(
                    fps,
                    profile=self.frax_config.profile,
                    cbf_gain_dt_cap=float(self.frax_config.cbf_gain_dt_cap),
                )
                (
                    hand_extra_tasks,
                    hand_extra_constraints,
                    hand_extra_names,
                    hand_extra_frames,
                ) = make_two_stage_body_terms(
                    model,
                    hand_plan,
                    fps=fps,
                    config=self._hand_stage.config,
                    ik_map=self.robot.preset.ik_map,
                    barrier_gain=gp_hand.cbf_gain,
                )
                sph_s = (
                    int(hand_extra_frames["hand_sph_c"].shape[2])
                    if "hand_sph_c" in hand_extra_frames
                    else 0
                )
                hand_extra_key = (
                    tuple(hand_plan.sides),
                    tuple(hand_extra_names),
                    sph_s,
                    round(float(gp_hand.cbf_gain), 6),
                )
        self._last_active_frax_model = model
        hand_body_constraint = next(
            (c for c in hand_extra_constraints if hasattr(c, "gap_per_frame")),
            None,
        )

        hand_joints: list[int] = []
        hand_offsets = np.zeros((0, 4, 4))
        hand_sphere_joints: tuple[int, ...] = ()
        n_hand_obj_pts = 0
        object_contact: dict[str, dict] | None = None
        if object_sdfs:
            obj_surface_pts: list[RobotMpcPoint] = []
            hand_only_pts: list[RobotMpcPoint] = []
            if cfg.object_hand_points:
                hand_only_pts = hand_surface_points(
                    scene.model,
                    int(cfg.object_points_per_body),
                    exclude_bodies=active_hand_descendants or None,
                )
                obj_surface_pts.extend(hand_only_pts)
            n_hand_obj_pts = len(hand_only_pts)
            if head_pts:
                obj_surface_pts.extend(head_pts)
            if obj_surface_pts:
                hand_joints, hand_offsets = self._frames_for(scene, obj_surface_pts)
                if hand_only_pts:
                    hand_sphere_joints = hand_body_joints(
                        hand_only_pts, hand_joints[: len(hand_only_pts)]
                    )
            if cfg.object_contact_targets and not (
                hand_plan is not None and hand_plan.resolved_mode == "two_stage"
            ):
                targets, object_contact = project_hand_targets(
                    targets,
                    points,
                    object_sdfs,
                    object_pos,
                    object_rot,
                    depth=float(cfg.object_contact_depth),
                    push_out=bool(cfg.object_contact_push_out),
                    contact_distance=float(cfg.object_contact_distance),
                    release_distance=float(cfg.object_contact_release),
                    min_frames=int(cfg.object_contact_min_frames),
                    ramp_s=float(cfg.object_contact_ramp_s),
                    fps=fps,
                )

        terrain_hand_joints: list[int] = []
        terrain_hand_offsets = np.zeros((0, 4, 4))
        if grid is not None and model.has_collision and model.floor_sphere_idxs:
            t_surf_pts: list[RobotMpcPoint] = []
            if cfg.terrain_hand_points and int(cfg.terrain_points_per_body) > 0:
                t_surf_pts.extend(
                    hand_surface_points(
                        scene.model,
                        int(cfg.terrain_points_per_body),
                        exclude_bodies=active_hand_descendants or None,
                    )
                )
            if head_pts:
                t_surf_pts.extend(head_pts)
            if t_surf_pts:
                terrain_hand_joints, terrain_hand_offsets = self._frames_for(scene, t_surf_pts)

        # ---- dense stair-edge sole points ----
        left, right = resolve_foot_mpc_points(points, P)
        foot_pts_resolved = [pt for pt in (left, right) if pt]
        foot_idx = [next(i for i, p in enumerate(points) if p is pt) for pt in foot_pts_resolved]
        sole_point_joints: list[int] = []
        sole_point_offsets = np.zeros((0, 4, 4))
        sole_pts_by_body: dict[str, tuple[list[int], NDArray[np.float64]]] = {}
        if grid is not None and cfg.sole_edge_points and model.has_collision and foot_pts_resolved:
            foot_bodies = [pt.body_name for pt in foot_pts_resolved]
            sole_mpc_pts = foot_sole_edge_points(
                scene.model,
                foot_bodies,
                max_spacing=max(0.010, min(float(grid.dx), 0.025)),
                radius=float(cfg.sole_edge_radius),
                max_points_per_foot=int(cfg.sole_edge_max_points_per_foot),
                preserve_perimeter=True,
            )
            if sole_mpc_pts:
                sole_point_joints, sole_point_offsets = self._frames_for(scene, sole_mpc_pts)
                for bname in dict.fromkeys(foot_bodies):
                    sel = [i for i, pt in enumerate(sole_mpc_pts) if pt.body_name == bname]
                    if sel:
                        sole_pts_by_body[bname] = (
                            [sole_point_joints[i] for i in sel],
                            sole_point_offsets[sel, :3, 3],
                        )

        # ---- per-frame reference data ----
        frames: dict[str, NDArray] = {
            "pos": targets,
            "w_pos": np.tile(
                cfg.position_weight * np.sqrt([float(p.weight) for p in points]), (T, 1)
            ),
        }
        quats = st.source_root_quat_xyzw
        if quats is not None and self.front.cfg.lock_root_orientation_to_source:
            quats = np.asarray(quats, dtype=np.float64)[:T]
            frames["root_rmat"] = _rotation_matrices(quats).reshape(T, 1, 3, 3)
            frames["w_root"] = _root_rotation_weights(quats, cfg.root_rotation_weight)[:, None]
        else:
            frames["root_rmat"] = np.tile(np.eye(3), (T, 1, 1, 1))
            frames["w_root"] = np.zeros((T, 1))

        if object_sdfs:
            frames["object_pos"] = object_pos
            frames["object_rot"] = object_rot

        # ---- foot anti-slip (strictly mutually exclusive: stick vs no_slip vs none) ----
        planted = np.zeros((T, len(foot_idx)), dtype=bool)
        speed_cap_arr = None
        if foot_idx:
            planted, speed_cap_arr = _foot_sticking_schedule(
                targets[:, foot_idx, :2],
                fps,
                velocity_threshold=float(cfg.foot_sticking_velocity_threshold),
                tolerance=float(cfg.foot_sticking_tolerance),
                substeps=int(cfg.substeps),
            )
        anti_slip_mode = cfg.foot_anti_slip_mode
        has_stick = bool(anti_slip_mode == "stick" and cfg.foot_sticking and foot_idx)
        has_no_slip = bool(anti_slip_mode == "no_slip" and foot_idx)
        need_stance = bool(
            foot_idx and (has_no_slip or (grid is not None and float(cfg.sole_normal_weight) > 0.0))
        )
        no_slip_feet_support: list[tuple[NDArray, NDArray]] = []
        # Compute rest ankle heights above sole bottom ONLY when a consumer
        # (terrain NoSlip or SoleTerrainNormalTask) is enabled, keeping the legacy
        # FRAX scene path free of extra preprocessing.
        ankle_rest_h = np.zeros(len(foot_idx), dtype=np.float64)
        ns_by_body: dict[str, tuple[list[int], NDArray[np.float64]]] = {}
        if need_stance:
            q_def_stance = jnp.asarray(model.robot.default_configuration, dtype=jnp.float64)
            tfs_def_stance = np.asarray(model.robot.joint_to_world_transforms(q_def_stance))
            ns_foot_bodies = [pt.body_name for pt in foot_pts_resolved]
            ns_spacing = min(float(grid.dx), 0.04) if grid is not None else 0.04
            ns_mpc_pts = foot_sole_edge_points(
                scene.model,
                ns_foot_bodies,
                max_spacing=ns_spacing,
                radius=0.0,
                max_points_per_foot=12,
                preserve_perimeter=False,
            )
            if ns_mpc_pts:
                ns_j, ns_off = self._frames_for(scene, ns_mpc_pts)
                for bname in dict.fromkeys(ns_foot_bodies):
                    sel = [i for i, pt in enumerate(ns_mpc_pts) if pt.body_name == bname]
                    if sel:
                        ns_by_body[bname] = (
                            [ns_j[i] for i in sel],
                            ns_off[sel, :3, 3],
                        )
            for idx_f, (fi, pt) in enumerate(zip(foot_idx, foot_pts_resolved, strict=True)):
                jf = point_joints[fi]
                tf_jf = tfs_def_stance[jf]
                z_pt = float((tf_jf[:3, :3] @ point_offsets[fi, :3, 3] + tf_jf[:3, 3])[2])
                if pt.body_name in ns_by_body:
                    sj_list, sp_arr = ns_by_body[pt.body_name]
                    z_sole_pts = [
                        float((tfs_def_stance[sj, :3, :3] @ sp + tfs_def_stance[sj, :3, 3])[2])
                        for sj, sp in zip(sj_list, sp_arr, strict=True)
                    ]
                    ankle_rest_h[idx_f] = max(0.0, z_pt - min(z_sole_pts))
                else:
                    ankle_rest_h[idx_f] = 0.04

        stance_mask = (
            _terrain_stance_mask(
                targets[:, foot_idx, :],
                fps,
                grid,
                ankle_rest_h,
                velocity_threshold=float(cfg.foot_sticking_velocity_threshold),
            )
            if need_stance
            else np.zeros((T, len(foot_idx)), dtype=bool)
        )
        stick_frames = (
            int(planted.any(axis=1).sum())
            if has_stick
            else (int(stance_mask.any(axis=1).sum()) if has_no_slip else 0)
        )
        if has_stick and speed_cap_arr is not None:
            frames["foot_speed_cap"] = speed_cap_arr
        elif has_no_slip:
            for fi, pt in zip(foot_idx, foot_pts_resolved, strict=True):
                if pt.body_name in ns_by_body:
                    sj_list, sp_arr = ns_by_body[pt.body_name]
                    no_slip_feet_support.append(
                        (np.asarray(sj_list, dtype=np.int64), np.asarray(sp_arr, dtype=np.float64))
                    )
                else:
                    no_slip_feet_support.append(
                        (
                            np.asarray([point_joints[fi]], dtype=np.int64),
                            np.asarray(point_offsets[fi, :3, 3], dtype=np.float64)[None, :],
                        )
                    )
            cw = contact_weights(stance_mask, fps=fps)
            frames["contact_w"] = cw
            frames["plant_w"] = cw

        # ---- stance sole-normal terrain alignment task ----
        sole_normal_joints: list[int] = []
        sole_normal_local_ups: NDArray[np.float64] | None = None
        if grid is not None and cfg.sole_normal_weight > 0.0 and foot_idx:
            sole_normal_joints = [point_joints[i] for i in foot_idx]
            world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
            sole_normal_local_ups = np.stack(
                [tfs_def_stance[j, :3, :3].T @ world_up for j in sole_normal_joints], axis=0
            )
            frames["sole_target_normal"] = terrain_support_normal_at(grid, targets[:, foot_idx, :2])
            frames["sole_normal_w"] = contact_weights(stance_mask, fps=fps)

        # ---- optional scene arm rotations consuming arms.py ----
        arm_joints: list[int] = []
        if cfg.arm_rotations and cfg.arm_rotation_weight > 0.0:
            arm_joints, arm_rmat = self._scene_arm_rotation_targets(
                points, point_joints, point_offsets, targets
            )
            if arm_joints and arm_rmat is not None:
                if float(self.frax_config.input_rot_smooth_sigma_s) > 0.0 and T >= 5:
                    arm_rmat = _smooth_target_rotations_so3(
                        arm_rmat,
                        fps=float(fps),
                        sigma_s=float(self.frax_config.input_rot_smooth_sigma_s),
                        n_init=0,
                        n_real=T,
                        pelvis_col=None,
                    )
                frames["arm_rmat"] = arm_rmat
                frames["w_arm"] = np.full(
                    (T, len(arm_joints)), float(cfg.arm_rotation_weight), dtype=np.float64
                )

        if hand_extra_frames:
            frames.update(hand_extra_frames)

        bucket = max(1, int(self.frax_config.frame_bucket))
        padded_len = max(bucket, -(-T // bucket) * bucket)
        padded = _pad_frames(frames, padded_len)
        if has_stick:
            padded["foot_speed_cap"][T:] = _FREE_FOOT_SPEED

        foot_joints = [point_joints[i] for i in foot_idx] if has_stick else []
        foot_offsets = point_offsets[foot_idx] if has_stick else np.zeros((0, 4, 4))
        solver = self._solver_for(
            fps,
            point_joints,
            point_offsets,
            foot_joints,
            foot_offsets,
            grid is not None,
            has_stick,
            window,
            len(object_sdfs),
            hand_joints,
            hand_offsets,
            hand_sphere_joints,
            n_hand_obj_pts,
            terrain_hand_joints,
            terrain_hand_offsets,
            sole_point_joints,
            sole_point_offsets,
            sole_normal_joints,
            sole_normal_local_ups,
            has_no_slip,
            tuple(no_slip_feet_support),
            arm_joints,
            tuple(object_modes),
            tuple(hand_extra_tasks),
            tuple(hand_extra_constraints),
            tuple(hand_extra_names),
            hand_extra_key,
            model=model,
        )
        q0 = self._initial_q(
            points,
            point_joints,
            point_offsets,
            frames["pos"][0],
            frames["root_rmat"][0, 0],
            float(frames["w_root"][0, 0]),
            model=model,
        )

        stage("build", n, n)

        # ---- solve ----
        stage("mpc", 0, T)
        fn, compile_s = solver.compiled_for(padded, static, q0)
        start = time.perf_counter()
        q_all, infos, init_iters, init_converged = fn(padded, static, q0)
        q_all = np.asarray(jax.block_until_ready(q_all))
        solve_s = time.perf_counter() - start
        q = q_all[:T]
        init_iters = int(init_iters)
        init_converged = bool(init_converged)
        converged = np.asarray(infos.qp_converged)[: max(T - 1, 0)]
        qp_iters = np.asarray(infos.qp_iters)[: max(T - 1, 0)]
        stage("mpc", T, T)

        # ---- back half ----
        stage("post", 0, T)
        # Joint edits first, so the snap and the reported numbers describe the returned motion.
        joint_q = model.joint_q_from_frax_q(q)
        lower, upper = _actuated_limits(model, self.frax_config)
        dof_lo, dof_hi = lower[model.dof_to_frax], upper[model.dof_to_frax]
        joint_q[:, 7:] = np.clip(joint_q[:, 7:], dof_lo, dof_hi).astype(np.float32)
        dof_names = self.robot.dof_names()
        radii = np.asarray(model.robot.flat_collision_radii)[list(model.floor_sphere_idxs)]
        terrain_spheres = grid is not None and solver.floor_fn is not None
        flat_floor_spheres = (
            grid is None and "floor" in solver.constraints and solver.floor_fn is not None
        )

        def sphere_centres(jq: NDArray) -> NDArray:
            return np.asarray(solver.floor_fn(jnp.asarray(model.frax_q_from_joint_q(jq))))

        def terrain_gaps(jq: NDArray) -> NDArray:
            """Signed gap of every (frame, sphere/hand-point/sole-edge-point) to the terrain."""
            q_frax = jnp.asarray(model.frax_q_from_joint_q(jq))
            gap_parts = [
                _terrain_distance(grid, np.asarray(solver.floor_fn(q_frax)), window) - radii
            ]
            if solver.terrain_hand_points_fn is not None:
                gap_parts.append(
                    _terrain_distance(
                        grid, np.asarray(solver.terrain_hand_points_fn(q_frax)), window
                    )
                )
            if solver.sole_points_fn is not None:
                gap_parts.append(
                    _terrain_distance(grid, np.asarray(solver.sole_points_fn(q_frax)), window)
                    - float(cfg.sole_edge_radius)
                )
            return gap_parts[0] if len(gap_parts) == 1 else np.concatenate(gap_parts, axis=1)

        object_gaps = None
        object_gap_per_frame = None
        if object_sdfs:
            all_radii = np.asarray(model.robot.flat_collision_radii)
            object_gap = _object_gap_fn(
                object_sdfs,
                object_pos,
                object_rot,
                all_radii,
                parts_refs=object_parts_refs,
            )

            def object_gaps(jq: NDArray) -> NDArray:
                """Signed gap of every (frame, object, sphere), ``(T, K * S)``."""
                q_frax = jnp.asarray(model.frax_q_from_joint_q(jq))
                hand = solver.hand_points_fn(q_frax) if hand_joints else None
                return object_gap(solver.sphere_fn(q_frax), hand)

            def object_gap_per_frame(jq: NDArray) -> NDArray:
                return object_gaps(jq).min(axis=1)

        urdf_vmax = None
        if self.frax_config.velocity_limits and len(dof_lo) > 0:
            raw_v = np.asarray(model.robot.actuated_joint_max_velocities, dtype=np.float64)[
                model.dof_to_frax
            ]
            if np.any(np.isfinite(raw_v) & (raw_v > 0.0)):
                urdf_vmax = np.where((raw_v > 0.0) & np.isfinite(raw_v), raw_v, np.inf)

        # Active QP clearance offsets matching _build_scene_solver so the smoother
        # gate enforces configured margins (while physical gaps above stay for reporting).
        terrain_qp_margins: NDArray[np.float64] | None = None
        if terrain_spheres:
            t_m_parts = [np.full(len(radii), float(cfg.terrain_margin), dtype=np.float64)]
            if solver.terrain_hand_points_fn is not None:
                t_m_parts.append(
                    np.full(
                        len(terrain_hand_joints),
                        float(cfg.terrain_margin) + float(cfg.terrain_point_margin),
                        dtype=np.float64,
                    )
                )
            if solver.sole_points_fn is not None:
                t_m_parts.append(
                    np.full(len(sole_point_joints), float(cfg.terrain_margin), dtype=np.float64)
                )
            terrain_qp_margins = np.concatenate(t_m_parts, axis=0)

        obj_qp_margins: NDArray[np.float64] | None = None
        if object_gaps is not None:
            n_s_obj = len(model.robot.flat_collision_radii)
            n_p_obj = len(hand_joints)
            if n_p_obj > 0:
                sph_m = np.where(
                    np.isin(_sphere_joints(model.robot), hand_sphere_joints),
                    float(cfg.object_hand_sphere_margin),
                    float(cfg.object_margin),
                )
            else:
                sph_m = np.full(n_s_obj, float(cfg.object_margin), dtype=np.float64)
            o_m_parts = []
            for k in range(len(object_sdfs)):
                o_m_parts.append(sph_m)
                if n_p_obj > 0:
                    if k < len(object_modes) and object_modes[k] == "convex_parts":
                        n_h = max(0, min(int(n_hand_obj_pts), n_p_obj))
                        pts_tol = np.zeros(n_p_obj, dtype=np.float64)
                        pts_tol[:n_h] = float(cfg.object_convex_contact_tolerance)
                        o_m_parts.append(float(cfg.object_point_margin) - pts_tol)
                    else:
                        o_m_parts.append(
                            np.full(n_p_obj, float(cfg.object_point_margin), dtype=np.float64)
                        )
            obj_qp_margins = np.concatenate(o_m_parts, axis=0)

        hand_body_pre_frax: list[NDArray | None] = [None]

        def guard_gaps(jq: NDArray) -> NDArray:
            """Active QP residuals for floor, terrain, object, self-collision, and velocity."""
            parts = []
            if terrain_spheres:
                t_g = terrain_gaps(jq)
                if terrain_qp_margins is not None:
                    t_g = t_g - terrain_qp_margins[None, :]
                parts.append(t_g)
            if flat_floor_spheres:
                floor_m = float(self.frax_config.floor_margin)
                parts.append(_flat_floor_gaps(sphere_centres(jq), radii) - floor_m)
            if object_gaps is not None:
                o_g = object_gaps(jq)
                if obj_qp_margins is not None:
                    o_g = o_g - obj_qp_margins[None, :]
                parts.append(o_g)
            if solver.self_collision_gap_fn is not None:
                q_sc = jnp.asarray(model.frax_q_from_joint_q(jq))
                parts.append(np.asarray(solver.self_collision_gap_fn(q_sc), dtype=np.float64))
            if hand_body_constraint is not None and "hand_sph_c" in frames:
                q_hb_cur = model.frax_q_from_joint_q(jq)
                if hand_body_pre_frax[0] is not None and hasattr(
                    hand_body_constraint, "pair_violation_margin_per_frame"
                ):
                    parts.append(
                        hand_body_constraint.pair_violation_margin_per_frame(
                            hand_body_pre_frax[0],
                            q_hb_cur,
                            frames["hand_sph_c"],
                            frames["hand_sph_r"],
                        )
                    )
                else:
                    parts.append(
                        hand_body_constraint.gap_per_frame(
                            q_hb_cur,
                            frames["hand_sph_c"],
                            frames["hand_sph_r"],
                        )
                    )
            if urdf_vmax is not None and len(jq) >= 2:
                finite_cols = np.isfinite(urdf_vmax)
                lim = urdf_vmax[finite_cols]
                dof_f64 = jq[:, 7:].astype(np.float64)
                dq_rate = np.abs(np.diff(dof_f64, axis=0))[:, finite_cols] * fps
                margin_tr = lim[None, :] - dq_rate  # (T-1, D_lim); negative = exceeds v_max
                n_lim = int(finite_cols.sum())
                # Keep incoming (t-1 -> t) and outgoing (t -> t+1) transitions in separate
                # columns so a pre-existing violation on one side cannot mask a new
                # violation on the opposite side of frame t.
                v_in = np.full((len(jq), n_lim), np.inf, dtype=np.float64)
                v_out = np.full((len(jq), n_lim), np.inf, dtype=np.float64)
                v_in[1:] = margin_tr
                v_out[:-1] = margin_tr
                parts.append(v_in)
                parts.append(v_out)
            return np.concatenate(parts, axis=1)

        def edit_guard_gaps(jq: NDArray) -> NDArray:
            """Floor/terrain/object guard for legacy shoulder-narrowing edit limiter."""
            parts = []
            if terrain_spheres:
                parts.append(terrain_gaps(jq))
            if flat_floor_spheres:
                parts.append(_flat_floor_gaps(sphere_centres(jq), radii))
            if object_gaps is not None:
                parts.append(object_gaps(jq))
            return np.concatenate(parts, axis=1)

        limited_frames = 0
        if not arm_joints:
            pre_edit = joint_q
            joint_q = apply_upper_body_roll_narrowing_post_ik(
                joint_q, dof_names, self.robot.preset, root_coord_count=7, robot_model=self.robot
            )
            # The narrowing edits shoulder joints without regard to their limits.
            joint_q[:, 7:] = np.clip(joint_q[:, 7:], dof_lo, dof_hi)
            if terrain_spheres or object_gap_per_frame is not None:
                # The edit must not create or deepen a penetration the solve had avoided.
                joint_q, limited_frames = _limit_edit_by_terrain(
                    pre_edit, joint_q, edit_guard_gaps, fps
                )
                if limited_frames:
                    _LOG.info(
                        "FRAX shoulder edit limited in %d of %d frames (terrain/object)",
                        limited_frames,
                        T,
                    )

        # ---- Phase 3 banded Cholesky Gauss-Newton smoother + gated CBF projection ----
        smoother_meta: dict[str, Any] | None = None
        if cfg.post_smoother and T > 2:
            pre_sm = joint_q.copy()
            if hand_body_constraint is not None and "hand_sph_c" in frames:
                hand_body_pre_frax[0] = model.frax_q_from_joint_q(pre_sm)
            stance_active = stance_mask if has_no_slip else planted
            track_w = np.where(stance_active.any(axis=1), 2.0, 1.0) if foot_idx else np.ones(T)
            q_sm, sm_chunks, sm_gn = smooth_trajectory_banded(
                pre_sm,
                fps,
                vel_weight=float(cfg.smoother_vel_weight),
                acc_weight=float(cfg.smoother_acc_weight),
                track_weights=track_w,
                dof_lower=dof_lo,
                dof_upper=dof_hi,
                chunk_frames=int(cfg.smoother_chunk_frames),
                overlap_frames=int(cfg.smoother_overlap_frames),
            )
            has_guard = bool(
                terrain_spheres
                or flat_floor_spheres
                or object_gap_per_frame is not None
                or solver.self_collision_gap_fn is not None
                or (hand_body_constraint is not None and "hand_sph_c" in frames)
                or urdf_vmax is not None
            )
            if has_guard:
                project_cb = None
                if cfg.smoother_cbf_project:

                    def _project_win(
                        q_win: NDArray, a: int, b: int, win_padded_len: int
                    ) -> NDArray:
                        w_len = b - a
                        q_frax_win = model.frax_q_from_joint_q(q_win)
                        proj_frames: dict[str, NDArray] = {
                            "proj_root_pos": q_win[:, :3].astype(np.float64)[:, None, :],
                            "proj_root_rmat": _rotation_matrices(q_win[:, 3:7])[:, None, :, :],
                            "proj_w_root": np.full((w_len, 1), 5.0, dtype=np.float64),
                        }
                        if model.nv > model.nv_floating:
                            proj_frames["proj_q_act"] = np.asarray(
                                q_frax_win[:, 7:], dtype=np.float64
                            )
                        if object_sdfs:
                            proj_frames["object_pos"] = frames["object_pos"][a:b]
                            proj_frames["object_rot"] = frames["object_rot"][a:b]
                        if "hand_sph_c" in frames:
                            proj_frames["hand_sph_c"] = frames["hand_sph_c"][a:b]
                            proj_frames["hand_sph_r"] = frames["hand_sph_r"][a:b]
                        win_pad = _pad_frames(proj_frames, win_padded_len)
                        q0_w = np.asarray(q_frax_win[0], dtype=np.float64)
                        fn_w, _ = solver.project_compiled_for(win_pad, static, q0_w)
                        q_w_all = fn_w(win_pad, static, q0_w)
                        q_w_np = np.asarray(jax.block_until_ready(q_w_all))[:w_len]
                        q_w_out = model.joint_q_from_frax_q(q_w_np)
                        q_w_out[:, 7:] = np.clip(q_w_out[:, 7:], dof_lo, dof_hi).astype(np.float32)
                        return q_w_out

                    project_cb = _project_win

                sm_res = gate_and_project_violated_windows(
                    pre_sm,
                    q_sm,
                    guard_gaps,
                    project_cb,
                    window_bucket=int(cfg.smoother_window_bucket),
                    chunks=sm_chunks,
                    gn_iters=sm_gn,
                )
                joint_q = sm_res.joint_q
                smoother_meta = {
                    "applied": sm_res.applied,
                    "chunks": sm_res.chunks,
                    "gn_iters": sm_res.gn_iters,
                    "violated_frames_before": sm_res.violated_frames_before,
                    "projected_windows": sm_res.projected_windows,
                    "projected_frames": sm_res.projected_frames,
                    "retracted_windows": sm_res.retracted_windows,
                    "retracted_frames": sm_res.retracted_frames,
                    "full_retraction_fallback": sm_res.full_retraction_fallback,
                    "violated_frames_after": sm_res.violated_frames_after,
                    "window_buckets_used": list(sm_res.window_buckets_used),
                }
            else:
                joint_q = q_sm
                smoother_meta = {
                    "applied": True,
                    "chunks": sm_chunks,
                    "gn_iters": sm_gn,
                    "violated_frames_before": 0,
                    "projected_windows": 0,
                    "projected_frames": 0,
                    "retracted_windows": 0,
                    "retracted_frames": 0,
                    "violated_frames_after": 0,
                    "window_buckets_used": [],
                }

        q_out = jnp.asarray(model.frax_q_from_joint_q(joint_q))

        floor_offset = 0.0
        if terrain_spheres and cfg.terrain_snap:
            # The constraint keeps sphere centres r + margin from the terrain.
            margin = float(cfg.terrain_margin)
            spheres = np.asarray(solver.floor_fn(q_out))  # (T, S, 3)
            drop = float(grid.vertical_clearance(spheres, radii + margin).min())
            if solver.terrain_hand_points_fn is not None:
                th_pts = np.asarray(solver.terrain_hand_points_fn(q_out))
                th_margin = margin + float(cfg.terrain_point_margin)
                th_drop = float(
                    grid.vertical_clearance(th_pts, np.full(th_pts.shape[:-1], th_margin)).min()
                )
                drop = min(drop, th_drop)
            if solver.sole_points_fn is not None:
                sp_pts = np.asarray(solver.sole_points_fn(q_out))
                sp_rad = float(cfg.sole_edge_radius) + margin
                sp_drop = float(
                    grid.vertical_clearance(sp_pts, np.full(sp_pts.shape[:-1], sp_rad)).min()
                )
                drop = min(drop, sp_drop)
            floor_offset = _terrain_snap_offset(drop)
            if object_gap_per_frame is not None:
                floor_offset, reduced = _limit_root_shift(
                    joint_q, floor_offset, object_gaps, tol=float(cfg.object_snap_tolerance)
                )
                if reduced:
                    _LOG.info(
                        "FRAX terrain snap reduced to %.4f m to avoid object penetration",
                        floor_offset,
                    )
            joint_q[:, 2] -= np.float32(floor_offset)
        signed_min_gap = float("nan")
        if terrain_spheres:
            # The gap of the returned motion: the snap only translates the root vertically.
            signed_min_gap = _returned_min_gap(
                grid, solver.floor_fn(q_out), radii, floor_offset, window
            )
            if solver.terrain_hand_points_fn is not None:
                th_gap = _returned_min_gap(
                    grid,
                    solver.terrain_hand_points_fn(q_out),
                    np.zeros(len(terrain_hand_joints), dtype=np.float64),
                    floor_offset,
                    window,
                )
                signed_min_gap = min(signed_min_gap, th_gap)
            if solver.sole_points_fn is not None:
                sp_gap = _returned_min_gap(
                    grid,
                    solver.sole_points_fn(q_out),
                    np.full(len(sole_point_joints), float(cfg.sole_edge_radius), dtype=np.float64),
                    floor_offset,
                    window,
                )
                signed_min_gap = min(signed_min_gap, sp_gap)
        clip_floor_snap = 0.0
        clip_floor_snap_applied = False
        if terrain is None and self.front.cfg.clip_floor_snap:
            unsnapped = joint_q
            joint_q, clip_floor_snap, measured = snap_joint_q_clip_floor_with_status(
                self.robot,
                joint_q,
                root_coord_count=7,
                ground_z=0.0,
                robust=bool(getattr(self.front.cfg, "clip_floor_snap_robust", False)),
            )
            reduced = False
            if object_gap_per_frame is not None and clip_floor_snap != 0.0:
                # The snap must not create or deepen object penetration.
                clip_floor_snap, reduced = _limit_root_shift(
                    unsnapped, clip_floor_snap, object_gaps, tol=float(cfg.object_snap_tolerance)
                )
                if reduced:
                    _LOG.info(
                        "FRAX clip floor snap reduced to %.4f m to avoid object penetration",
                        clip_floor_snap,
                    )
                    joint_q = np.array(unsnapped, dtype=np.float32, copy=True)
                    joint_q[:, 2] -= np.float32(clip_floor_snap)
            clip_floor_snap_applied = bool(measured and not reduced)
            floor_offset = clip_floor_snap
        object_min_gap = float("nan")
        if object_gap_per_frame is not None:
            object_min_gap = float(object_gap_per_frame(joint_q).min())

        # ---- Phase 3 optional rigid grasp object feedback + rest_hold ----
        object_feedback_meta: dict[str, Any] | None = None
        if (
            cfg.object_feedback
            and object_sdfs
            and object_pos is not None
            and object_rot is not None
        ):
            h_groups = hand_target_groups(points)
            h_ref_indices = [ref_i for _, ref_i in sorted(h_groups.values())]
            H_cnt = len(h_ref_indices)
            K_cnt = len(object_sdfs)
            if H_cnt > 0:
                # Evaluate hand poses in the pre-snap solver frame (`q_out`), matching
                # `object_pos`, so floor snaps never skew grasp detection or offset poses.
                h_j_ids = [point_joints[i] for i in h_ref_indices]
                h_off_t = np.asarray(
                    [point_offsets[i, :3, 3] for i in h_ref_indices], dtype=np.float64
                )
                tfs_h_all = np.asarray(jax.vmap(model.robot.joint_to_world_transforms)(q_out))[
                    :, h_j_ids
                ]  # (T, H, 4, 4)
                h_rot = tfs_h_all[:, :, :3, :3]
                h_pos = np.einsum("thij,hj->thi", h_rot, h_off_t) + tfs_h_all[:, :, :3, 3]
                grasp_mask = np.zeros((T, H_cnt, K_cnt), dtype=bool)
                for hi in range(H_cnt):
                    for ko, sdf_o in enumerate(object_sdfs):
                        loc_h = np.einsum(
                            "tji,tj->ti",
                            object_rot[:, ko],
                            h_pos[:, hi] - object_pos[:, ko],
                        )
                        d_h = sdf_o.signed_distance(loc_h)
                        grasp_mask[:, hi, ko] = contact_mask(
                            d_h,
                            enter=float(cfg.object_contact_distance),
                            leave=float(cfg.object_contact_release),
                            min_frames=int(cfg.object_contact_min_frames),
                        )
            else:
                h_pos = np.zeros((T, 0, 3), dtype=np.float64)
                h_rot = np.zeros((T, 0, 3, 3), dtype=np.float64)
                grasp_mask = np.zeros((T, 0, K_cnt), dtype=bool)
            fb_res = refine_grasped_object_poses(
                object_pos,
                object_rot,
                h_pos,
                h_rot,
                grasp_mask,
                fps,
                config=ObjectFeedbackConfig(
                    rest_hold=bool(cfg.object_feedback_rest_hold),
                    max_pos_correction_m=float(cfg.object_feedback_max_pos_m),
                    max_rot_correction_rad=float(cfg.object_feedback_max_rot_rad),
                ),
            )
            object_feedback_meta = fb_res.to_meta_dict(
                object_names=[
                    str(getattr(ob, "name", f"obj_{i}")) for i, ob in enumerate(motion.objects)
                ]
            )

        # ---- Phase 4 Stage 3: fixed-palm finger refit + merge into joint_q ----
        # Recompute FRAX FK from the FINAL snapped joint_q so palm-miss masks, refits,
        # and reported diagnostics match the exported robot pose.
        hand_retarget_meta: dict[str, Any] | None = None
        if hand_plan is not None and self._hand_stage is not None:
            q_frax_final = np.asarray(model.frax_q_from_joint_q(joint_q), dtype=np.float64)
            joint_q, hand_retarget_meta = self._hand_stage.refit_and_merge(
                hand_plan,
                model,
                q_frax_final,
                joint_q,
                dof_names,
                object_pos=object_pos,
                object_rot=object_rot,
            )
            hand_retarget_meta["status"] = "applied"
            hand_retarget_meta["requested_mode"] = self.frax_config.hand_retarget_mode
        elif self.frax_config.hand_retarget_mode != "off" and self._hand_stage is not None:
            hand_retarget_meta = {
                "status": (
                    "no_robot_hands"
                    if not self._hand_stage.hand_specs
                    else "no_human_hand_keypoints"
                ),
                "requested_mode": self.frax_config.hand_retarget_mode,
            }

        robot_pts = np.array(solver.points_fn(q_out))
        robot_pts[..., 2] -= floor_offset  # the snaps only translate the root vertically
        # ``alignment_*``: against the solver targets (foot targets moved out of the terrain and
        # hand targets moved onto objects when those ran); ``alignment_source_*``: against the
        # scaled source before either (``st.source_positions``, the yellow overlay).
        err = np.linalg.norm(robot_pts - frames["pos"], axis=-1)  # (T, P)
        err_source = np.linalg.norm(
            robot_pts - np.asarray(st.source_positions, dtype=robot_pts.dtype), axis=-1
        )

        def group_mean(*keys: str) -> float:
            cols = [
                i for i, p in enumerate(points) if any(k in str(p.semantic).lower() for k in keys)
            ]
            return float(err[:, cols].mean()) if cols else float("nan")

        meta: dict[str, object] = {
            "robot": self.robot.preset.name,
            "retarget_backend": "frax",
            "scene_solver": "frax",
            "contact_points": P,
            "smpl_scale": float(st.smpl_scale),
            "source_z_min": float(st.z_min),
            "source_terrain_z_offset": self._terrain_z_offset(motion, st.z_min),
            "terrain_floor_offset": float(floor_offset),
            # Solved against the terrain, so the root height is absolute in its frame.
            "terrain_grounded": "terrain" in solver.constraints,
            "terrain_signed_min_gap": float(signed_min_gap),
            # Solved against the objects, so the root height is absolute in their frame.
            "objects_grounded": "objects" in solver.constraints,
            "object_signed_min_gap": object_min_gap,
            "clip_floor_snap_m": float(clip_floor_snap),
            "clip_floor_snap_applied": bool(clip_floor_snap_applied),
            "alignment_mean_m": float(err.mean()),
            "alignment_max_m": float(err.max()),
            "alignment_pelvis_m": group_mean("pelvis", "hips"),
            "alignment_wrist_m": group_mean("wrist"),
            "alignment_ankle_m": group_mean("ankle"),
            "alignment_source_mean_m": float(err_source.mean()),
            "alignment_source_max_m": float(err_source.max()),
            "execution_provenance": self.execution_provenance(),
            "frax": {
                "frax_version": _frax_version(),
                "profile": cfg.profile,
                "regularization": self.frax_config.regularization,
                "constraints": list(solver.constraints),
                "tasks": list(solver.tasks),
                "anti_slip_mode": anti_slip_mode,
                "collision_source": model.collision_source,
                "collision_spheres": model.num_collision_spheres,
                "floor_spheres": len(model.floor_sphere_idxs),
                "sole_spheres": len(model.sole_sphere_idxs),
                "sole_edge_points": len(sole_point_joints),
                "sole_normal_weight": float(cfg.sole_normal_weight) if sole_normal_joints else 0.0,
                "arm_rotations_links": len(arm_joints),
                "head_clearance_points": len(head_pts),
                "self_collision_pairs": model.num_self_collision_pairs,
                "substeps": cfg.substeps,
                "objects": len(object_sdfs),
                "object_modes": list(object_modes),
                "object_cavity_applied": [bool(s.cavity_applied) for s in object_sdfs],
                "object_sdf_bytes": int(object_sdf_bytes),
                "scene_devices_used": 1,
                "max_pmap_devices": int(max_pmap_devices),
                "max_pmap_devices_for_sdfs": int(max_pmap_devices),
                "object_rows": int(cfg.object_rows) if object_sdfs else 0,
                "object_sdf_shapes": [tuple(s.values.shape) for s in object_sdfs],
                "object_sdf_build_s": object_build_s,
                "terrain_grid_shape": None if grid is None else tuple(grid.heights.shape),
                "terrain_window": None if grid is None else window,
                "terrain_floor_z": None if grid is None else grid.floor_z,
                "compile_s": round(compile_s, 3),
                "solve_s": round(solve_s, 4),
                "solver_frames": T,
                "padded_frames": padded_len,
                "init_iterations": init_iters,
                "init_converged": init_converged,
                "qp_converged_ratio": float(converged.mean()) if converged.size else 1.0,
                "qp_max_iterations": int(qp_iters.max(initial=0)),
                "stick_frames": stick_frames,
                "shoulder_edit_limited_frames": limited_frames,
                "foot_target_projection": st.foot_target_projection,
            },
        }
        if smoother_meta is not None:
            meta["frax"]["smoother"] = smoother_meta
        if object_feedback_meta is not None:
            meta["object_feedback"] = object_feedback_meta
        if hand_retarget_meta is not None:
            meta["hand_retarget"] = hand_retarget_meta
            meta["frax"]["hand_retarget_mode"] = self.frax_config.hand_retarget_mode
            meta["frax"]["hand_excluded_sides"] = sorted(active_hand_sides)
        if grid is not None:
            meta["frax"]["terrain_hand_points"] = len(terrain_hand_joints)
        if object_sdfs:
            meta["frax"]["object_hand_points"] = len(hand_joints)
            meta["frax"]["object_contact"] = object_contact or {}
        return RetargetedMotion(
            name=motion.name or "frax_scene",
            joint_q=np.asarray(joint_q, dtype=np.float32),
            sample_rate=fps,
            dof_names=dof_names,
            root_coord_count=7,
            meta=meta,
        )

    @staticmethod
    def _terrain_z_offset(motion: Motion, z_min: float) -> float:
        if motion.terrain is None:
            return float("nan")
        from hhtools.core.grounding import terrain_heightfield_z_offset_world

        return float(terrain_heightfield_z_offset_world(motion, z_min))
