"""FRAX backend: robot model mapping, solver behaviour and batch orchestration."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("frax")
pytest.importorskip("elastiqp")

from frax_toy_robot import write_toy_robot  # noqa: E402

from hhtools.retarget.frax_backend import FraxConfig  # noqa: E402
from hhtools.retarget.frax_backend.collision import collision_spec_for_robot  # noqa: E402
from hhtools.retarget.frax_backend.model import build_frax_robot_model  # noqa: E402
from hhtools.retarget.ik_pipeline import PipelineConfig, PreparedIKTargets  # noqa: E402


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    return write_toy_robot(tmp_path_factory.mktemp("robots") / "toy")


@pytest.fixture(scope="module")
def pipeline_factory(toy):
    from hhtools.retarget.frax_backend import FraxPipeline

    def make(**overrides) -> FraxPipeline:
        return FraxPipeline(
            toy,
            scaler_config=SimpleNamespace(source_body_quat=(0.0, 0.0, 0.0, 1.0)),
            pipeline_config=PipelineConfig(apply_feet_stabilizer=False),
            frax_config=FraxConfig(frame_bucket=64).with_overrides(**overrides),
        )

    return make


def _link_world(robot, link: str) -> np.ndarray:
    base = np.asarray(robot.urdf.get_transform(robot.base_link))
    return np.linalg.inv(base) @ np.asarray(robot.urdf.get_transform(link))


def test_model_matches_urdf_forward_kinematics(toy) -> None:
    model = build_frax_robot_model(toy)
    rng = np.random.default_rng(3)
    dof = toy.dof_names()
    for _ in range(3):
        values = rng.uniform(-0.6, 0.6, len(dof))
        values[[i for i, n in enumerate(dof) if "knee" in n]] = 0.4
        toy.apply_configuration({n: float(v) for n, v in zip(dof, values, strict=True)})
        joint_q = np.zeros(7 + len(dof))
        joint_q[6] = 1.0
        joint_q[7:] = values
        tfs = np.asarray(
            model.robot.joint_to_world_transforms(model.frax_q_from_joint_q(joint_q)[0])
        )
        # Includes links merged into their parent by fixed joints (head, hands).
        for link in ("torso", "head", "left_hand_link", "right_foot_link", "left_shin_link"):
            joint, offset = model.link_frame(link)
            np.testing.assert_allclose(tfs[joint] @ offset, _link_world(toy, link), atol=1e-9)
    toy.apply_configuration({n: 0.0 for n in dof})


def test_joint_q_round_trip_keeps_dof_order_and_quaternion_convention(toy) -> None:
    model = build_frax_robot_model(toy)
    rng = np.random.default_rng(0)
    joint_q = rng.normal(size=(4, 7 + len(toy.dof_names())))
    joint_q[:, 3:7] /= np.linalg.norm(joint_q[:, 3:7], axis=1, keepdims=True)
    q = model.frax_q_from_joint_q(joint_q)
    np.testing.assert_allclose(q[:, 3], joint_q[:, 6])  # frax stores w first
    back = model.joint_q_from_frax_q(q)
    np.testing.assert_allclose(back, joint_q.astype(np.float32), atol=1e-6)


def _entry_poses(pipeline, joint_q: np.ndarray) -> np.ndarray:
    """IK-target layout (xyz + xyzw per entry) of the robot at ``joint_q`` frames."""
    from scipy.spatial.transform import Rotation

    model = pipeline.frax_model
    entries = pipeline.ik_mapping.entries
    out = np.zeros((len(joint_q), len(entries), 7))
    for f, row in enumerate(joint_q):
        tfs = np.asarray(model.robot.joint_to_world_transforms(model.frax_q_from_joint_q(row)[0]))
        for i, e in enumerate(entries):
            jt, ot = model.link_frame(e.t_body_link)
            jr, orr = model.link_frame(e.r_body_link)
            point = tfs[jt] @ ot @ np.r_[np.asarray(e.t_offset), 1.0]
            out[f, i, :3] = point[:3]
            out[f, i, 3:] = Rotation.from_matrix((tfs[jr] @ orr)[:3, :3]).as_quat()
    return out


def _reachable_targets(pipeline, joint_traj: np.ndarray, root_z: float = 0.92) -> np.ndarray:
    """IK targets produced by a known joint trajectory with the root upright at ``root_z``."""
    joint_q = np.zeros((len(joint_traj), 7 + joint_traj.shape[1]))
    joint_q[:, 2], joint_q[:, 6] = root_z, 1.0
    joint_q[:, 7:] = joint_traj
    return _entry_poses(pipeline, joint_q)


def _prepared(targets: np.ndarray) -> PreparedIKTargets:
    return PreparedIKTargets(
        ik_targets=targets.astype(np.float32),
        solved_target_positions=targets[:, :, :3].astype(np.float32),
        source_root_quat=None,
        hand_ground_drop=None,
        n_init=0,
        n_stab=0,
        position_only=False,
        scaler=None,
    )


def _wave(pipeline, frames: int = 40) -> np.ndarray:
    dof = pipeline.robot.dof_names()
    t = np.linspace(0.0, 1.0, frames)[:, None]
    amp = np.array([0.4 if "shoulder" in n or "elbow" in n else 0.15 for n in dof])
    traj = amp * np.sin(2 * np.pi * t + np.arange(len(dof)))
    knees = [i for i, n in enumerate(dof) if "knee" in n]
    traj[:, knees] = 0.3 + 0.2 * np.sin(2 * np.pi * t)
    return traj


def _solve(pipeline, targets: np.ndarray, fps: float = 30.0) -> np.ndarray:
    motion = SimpleNamespace(framerate=fps, name="clip")
    job = pipeline._clip_job(motion, _prepared(targets), "")
    return pipeline._solve_clip(job)


def test_solver_tracks_reachable_targets_within_limits(pipeline_factory) -> None:
    pipeline = pipeline_factory(floor=False, self_collision=False)
    targets = _reachable_targets(pipeline, _wave(pipeline))
    joint_q = _solve(pipeline, targets)

    solved = _entry_poses(pipeline, joint_q.astype(float))
    err = np.linalg.norm(solved[:, :, :3] - targets[:, :, :3], axis=-1)
    assert float(err[1:].mean()) < 0.005
    assert float(err[1:].max()) < 0.03
    lower = np.array([j.limit_lower for j in pipeline.robot.actuated_joints])
    upper = np.array([j.limit_upper for j in pipeline.robot.actuated_joints])
    assert np.all(joint_q[:, 7:] >= lower - 1e-6) and np.all(joint_q[:, 7:] <= upper + 1e-6)
    stats = pipeline.frax_summary()
    assert stats["solver_frames"] == len(targets) and stats["padded_frames"] == 64
    assert stats["init_converged"] is True


def test_floor_constraint_keeps_soles_above_ground(pipeline_factory) -> None:
    pipeline = pipeline_factory(floor=True)
    model = pipeline.frax_model
    assert model.has_collision and model.floor_sphere_idxs
    targets = _reachable_targets(pipeline, np.tile(_wave(pipeline)[:1], (20, 1)))
    targets[:, :, 2] -= 0.15  # ask for the feet well below the floor
    joint_q = _solve(pipeline, targets)

    q = model.frax_q_from_joint_q(joint_q)
    radii = np.asarray(model.robot.flat_collision_radii)
    idx = np.asarray(model.floor_sphere_idxs)
    bottoms = [
        (np.asarray(model.robot.link_collision_positions(qi))[idx, 2] - radii[idx]).min()
        for qi in q[2:]
    ]
    assert min(bottoms) > -0.005
    assert "floor" in pipeline.frax_summary()["constraints"]


def test_self_collision_constraint_keeps_hands_apart(pipeline_factory) -> None:
    def min_gap(pipeline) -> float:
        targets = _reachable_targets(pipeline, np.tile(_wave(pipeline)[:1], (20, 1)))
        names = [e.canonical_name for e in pipeline.ik_mapping.entries]
        meet = 0.5 * (
            targets[:, names.index("left_wrist"), :3] + targets[:, names.index("right_wrist"), :3]
        )
        for side in ("left", "right"):  # ask both hands for the same point
            targets[:, names.index(f"{side}_wrist"), :3] = meet
        joint_q = _solve(pipeline, targets)
        model = pipeline.frax_model
        q = model.frax_q_from_joint_q(joint_q)
        return min(
            float(np.asarray(model.robot.self_collision_distances(qi)).min()) for qi in q[2:]
        )

    # floor=True keeps the sphere model (and its distance query) in both runs.
    assert min_gap(pipeline_factory(floor=True, self_collision=False)) < -0.02
    assert min_gap(pipeline_factory(floor=True, self_collision=True)) > -0.005


def test_position_only_and_glb_weights_follow_newton_rules(pipeline_factory) -> None:
    pipeline = pipeline_factory(floor=False)
    entries = pipeline.ik_mapping.entries
    prepared = _prepared(np.zeros((3, len(entries), 7)))
    names = [e.canonical_name for e in entries]

    _, w_rot = pipeline._objective_weights(entries, prepared, "glb")
    assert w_rot[0, names.index("chest")] == 0.0
    assert w_rot[0, names.index("hips")] == entries[names.index("hips")].r_weight

    prepared.position_only = True
    _, w_rot = pipeline._objective_weights(entries, prepared, "")
    assert w_rot[0, names.index("hips")] >= 5.0
    assert np.count_nonzero(w_rot[0]) == 1

    prepared.position_only = False
    prepared.hand_ground_drop = np.array([0.0, 0.05, 0.2], dtype=np.float32)
    w_pos, _ = pipeline._objective_weights(entries, prepared, "")
    hips = names.index("hips")
    base = entries[hips].t_weight
    # Newton blends the pelvis weight towards 3.0 over a 10 cm hands-on-ground drop.
    np.testing.assert_allclose(w_pos[:, hips], [base, 0.5 * base + 1.5, 3.0], rtol=1e-6)


def test_run_batch_solves_each_clip_like_run(pipeline_factory, monkeypatch) -> None:
    pipeline = pipeline_factory(floor=False, self_collision=False)
    wave = _wave(pipeline, 30)
    clips = {
        "a": _reachable_targets(pipeline, wave),
        "b": _reachable_targets(pipeline, wave[::-1][:23]),
    }
    motions = [
        SimpleNamespace(name="a", num_frames=30, framerate=30.0),
        SimpleNamespace(name="empty", num_frames=0, framerate=30.0),
        SimpleNamespace(name="b", num_frames=23, framerate=30.0),
    ]
    monkeypatch.setattr(pipeline, "_normalize_input_motion", lambda m: m)
    monkeypatch.setattr(pipeline, "_push_motion_ik_policy", lambda m: None)
    monkeypatch.setattr(pipeline, "_prepare_solver_targets", lambda m: _prepared(clips[m.name]))
    monkeypatch.setattr(pipeline, "_empty_result", lambda m: ("empty", m.name))
    monkeypatch.setattr(pipeline, "_finalize_solved_joint_q", lambda jq, m, p: (m.name, jq))
    progress: list[tuple[int, int]] = []

    results = pipeline.run_batch(motions, progress_callback=lambda d, t: progress.append((d, t)))

    assert [r[0] for r in results] == ["a", "empty", "b"]
    assert results[0][1].shape == (30, 7 + len(pipeline.robot.dof_names()))
    assert results[2][1].shape[0] == 23
    single = _solve(pipeline, clips["b"])
    np.testing.assert_allclose(results[2][1], single, atol=1e-4)
    assert progress[0] == (0, 3) and progress[-1] == (3, 3)


def test_collision_spec_for_toy_robot_has_soles_and_limb_pairs(toy) -> None:
    spec = collision_spec_for_robot(toy)
    assert spec.source == "auto"
    assert set(spec.sole_links) == {"left_foot_link", "right_foot_link"}
    assert len(spec.spheres["left_foot_link"]) == 4
    assert ("left_forearm_link", "pelvis") in spec.self_collision_pairs


def test_override_file_replaces_the_automatic_model(toy, tmp_path: Path) -> None:
    path = Path(toy.preset.root_dir) / "frax_collision.yaml"
    path.write_text(
        "collision_spheres:\n  pelvis:\n    - {center: [0, 0, 0], radius: 0.1}\n",
        encoding="utf-8",
    )
    try:
        spec = collision_spec_for_robot(toy)
    finally:
        path.unlink()
    assert spec.source == "file:frax_collision.yaml"
    assert list(spec.spheres) == ["pelvis"]


def test_robot_to_robot_runs_through_frax(toy) -> None:
    from hhtools.retarget import robot_to_robot as r2r

    dof = toy.dof_names()
    frames = 40
    joint_q = np.zeros((frames, 7 + len(dof)), dtype=np.float32)
    joint_q[:, 2], joint_q[:, 6] = 0.92, 1.0
    t = np.linspace(0.0, 1.0, frames)
    for i, name in enumerate(dof):
        joint_q[:, 7 + i] = (0.3 if "knee" in name else 0.0) + 0.2 * np.sin(2 * np.pi * t + i)
    motion = r2r.source_trajectory_to_motion(toy, joint_q, dof, framerate=30.0, name="toy")

    result = r2r.retarget_robot_to_robot(
        toy, toy, calibrated_joint_q={}, source_motion=motion, backend="frax"
    )

    assert result.joint_q.shape == joint_q.shape
    assert result.meta["execution_provenance"]["backend"] == "frax"
    # Same robot on both sides: the joints come back close to the source.
    assert float(np.abs(result.joint_q[:, 7:] - joint_q[:, 7:]).mean()) < 0.1


def _pipeline_for(robot, **overrides):
    from hhtools.retarget.frax_backend import FraxPipeline

    return FraxPipeline(
        robot,
        scaler_config=SimpleNamespace(source_body_quat=(0.0, 0.0, 0.0, 1.0)),
        pipeline_config=PipelineConfig(apply_feet_stabilizer=False),
        frax_config=FraxConfig(frame_bucket=64).with_overrides(**overrides),
    )


def test_model_cache_is_keyed_by_content_and_dof_order(tmp_path: Path, monkeypatch) -> None:
    import hhtools.retarget.frax_backend.pipeline as fp
    from frax_toy_robot import DOF_ORDER

    monkeypatch.setattr(fp, "_MODEL_CACHE", type(fp._MODEL_CACHE)())
    monkeypatch.setattr(fp, "_SOLVER_CACHE", type(fp._SOLVER_CACHE)())
    # Agent jobs copy the same robot into a fresh temporary folder each time.
    first = _pipeline_for(
        write_toy_robot(tmp_path / "job-a" / "toy"), floor=False, self_collision=False
    )
    second = _pipeline_for(
        write_toy_robot(tmp_path / "job-b" / "toy"), floor=False, self_collision=False
    )
    assert second.frax_model is first.frax_model
    entries = first.ik_mapping.entries
    assert fp._solver_for(second, entries, 30.0) is fp._solver_for(first, entries, 30.0)

    # Same URDF, different dof_order: the column mapping must follow the new order.
    reordered = write_toy_robot(tmp_path / "job-c" / "toy", dof_order=tuple(reversed(DOF_ORDER)))
    third = _pipeline_for(reordered, floor=False, self_collision=False)
    assert third.frax_model is not first.frax_model
    assert third.frax_model.dof_names == tuple(reordered.dof_names())
    names = list(third.frax_model.robot.joint_names[third.frax_model.robot.nv_floating :])
    assert [names[i] for i in third.frax_model.dof_to_frax] == list(reordered.dof_names())


def test_model_cache_is_bounded(tmp_path: Path, monkeypatch) -> None:
    import hhtools.retarget.frax_backend.pipeline as fp
    from frax_toy_robot import DOF_ORDER

    monkeypatch.setattr(fp, "_MODEL_CACHE", type(fp._MODEL_CACHE)())
    monkeypatch.setattr(fp, "_MAX_CACHED_MODELS", 2)
    for k in range(3):
        order = DOF_ORDER[k:] + DOF_ORDER[:k]
        _pipeline_for(
            write_toy_robot(tmp_path / f"r{k}" / "toy", dof_order=order),
            floor=False,
            self_collision=False,
        )
    assert len(fp._MODEL_CACHE) == 2


def test_collision_signature_covers_sole_links() -> None:
    from hhtools.retarget.frax_backend.collision import CollisionSpec

    spheres = {"a": [((0.0, 0.0, 0.0), 0.01)], "b": [((0.0, 0.0, 0.1), 0.01)]}
    assert (
        CollisionSpec(spheres=spheres, sole_links=("a",)).signature()
        != CollisionSpec(spheres=spheres, sole_links=("b",)).signature()
    )


def _fixed_feet_urdf() -> str:
    """Toy humanoid whose feet hang off small ankle links by fixed joints."""
    from frax_toy_robot import _joint, _link, toy_humanoid_urdf

    urdf = toy_humanoid_urdf()
    extra = []
    for side in ("left", "right"):
        urdf = urdf.replace(
            f'<joint name="{side}_ankle_joint" type="revolute"><parent link="{side}_shin_link"/>'
            f'<child link="{side}_foot_link"/>',
            f'<joint name="{side}_ankle_joint" type="revolute"><parent link="{side}_shin_link"/>'
            f'<child link="{side}_ankle_link"/>',
        )
        extra.append(_link(f"{side}_ankle_link", '<sphere radius="0.02"/>'))
        extra.append(
            _joint(
                f"{side}_foot_fixed",
                f"{side}_ankle_link",
                f"{side}_foot_link",
                "0.02 0 -0.03",
                kind="fixed",
            )
        )
    return urdf.replace("</robot>", "".join(extra) + "</robot>")


def test_fixed_foot_links_still_get_sole_spheres_at_the_real_sole(tmp_path: Path) -> None:
    import mujoco

    from hhtools.retarget.frax_backend._urdf import zero_pose_link_transforms
    from hhtools.retarget.frax_backend.collision import _body_points, auto_collision_spec

    robot = write_toy_robot(tmp_path / "fixed-feet" / "toy", urdf=_fixed_feet_urdf())
    m = robot.mujoco_model
    assert mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "left_foot_link") < 0  # merged by MuJoCo

    spec = auto_collision_spec(robot)

    assert set(spec.sole_links) == {"left_foot_link", "right_foot_link"}
    assert len(spec.spheres["left_foot_link"]) == 4
    zero = zero_pose_link_transforms(Path(robot.preset.urdf_path))
    sole_z = min(
        float((p @ zero["left_ankle_link"][:3, :3].T + zero["left_ankle_link"][:3, 3])[:, 2].min())
        for p in [_body_points(m, "left_ankle_link")]
    )
    T = zero["left_foot_link"]
    bottoms = [
        float((T[:3, :3] @ np.asarray(c) + T[:3, 3])[2] - r)
        for c, r in spec.spheres["left_foot_link"]
    ]
    np.testing.assert_allclose(bottoms, sole_z, atol=1e-6)


def test_joints_outside_dof_order_are_held_at_zero(tmp_path: Path) -> None:
    from frax_toy_robot import DOF_ORDER

    full = _pipeline_for(
        write_toy_robot(tmp_path / "full" / "toy"), floor=False, self_collision=False
    )
    wave = _wave(full)
    wave[:, list(full.robot.dof_names()).index("waist_yaw_joint")] = 0.5
    targets = _reachable_targets(full, wave)

    partial_order = tuple(n for n in DOF_ORDER if n != "waist_yaw_joint")
    partial = _pipeline_for(
        write_toy_robot(tmp_path / "partial" / "toy", dof_order=partial_order),
        floor=False,
        self_collision=False,
    )
    assert [e.canonical_name for e in partial.ik_mapping.entries] == [
        e.canonical_name for e in full.ik_mapping.entries
    ]
    model = partial.frax_model
    waist = list(model.robot.joint_names[model.nv_floating :]).index("waist_yaw_joint")
    assert model.frozen_joints == (waist,)
    captured = {}
    original = model.joint_q_from_frax_q

    def capture(q):
        captured["q"] = np.asarray(q)
        return original(q)

    model.joint_q_from_frax_q = capture
    try:
        _solve(partial, targets)
    finally:
        del model.joint_q_from_frax_q
    # The solver could have rotated the waist towards the targets, but must not.
    np.testing.assert_allclose(captured["q"][:, model.robot.nq_floating + waist], 0.0, atol=1e-9)


def test_frax_g1_model_requires_matching_dimensions_and_soles() -> None:
    import xml.etree.ElementTree as ET

    from frax.assets import G1_ASSETS_DIR
    from frax.robots import unitree_g1

    from hhtools.retarget.frax_backend.collision import (
        _movable_joint_origins_match,
        _sole_spheres_match,
    )

    reference = ET.parse(G1_ASSETS_DIR / "g1_29dof_rev_1_0.urdf").getroot()
    names = list(unitree_g1.joint_to_child_mapping)
    assert _movable_joint_origins_match(reference, reference, names)
    longer = ET.parse(G1_ASSETS_DIR / "g1_29dof_rev_1_0.urdf").getroot()
    knee = longer.find("joint[@name='left_knee_joint']/origin")
    xyz = [float(v) for v in knee.get("xyz").split()]
    knee.set("xyz", f"{xyz[0]} {xyz[1]} {xyz[2] - 0.05}")  # 5 cm longer thigh
    assert not _movable_joint_origins_match(longer, reference, names)

    # A 20 x 8 cm sole at z = 0 with sole spheres on its corners matches; the
    # same spheres on a foot 6 cm longer do not.
    r = 0.01
    spheres = [((x, y, r), r) for x in (-0.05 + r, 0.15 - r) for y in (-0.04 + r, 0.04 - r)]
    grid = np.array(
        [[x, y, z] for x in np.linspace(-0.05, 0.15, 9) for y in (-0.04, 0.04) for z in (0.0, 0.03)]
    )
    assert _sole_spheres_match(spheres, np.eye(4), grid)
    enlarged = grid.copy()
    enlarged[:, 0] = np.where(enlarged[:, 0] > 0.1, enlarged[:, 0] + 0.06, enlarged[:, 0])
    assert not _sole_spheres_match(spheres, np.eye(4), enlarged)


def _stepped_wave(pipeline, frames: int = 40) -> np.ndarray:
    """``_wave`` with both legs bending 0.6 rad more in one frame halfway."""
    traj = _wave(pipeline, frames)
    dof = pipeline.robot.dof_names()
    legs = [i for i, n in enumerate(dof) if "hip_pitch" in n or "knee" in n]
    traj[frames // 2 :, legs] += 0.6
    return traj


def _capped_pipeline(robot, max_joint_velocity: float, **overrides):
    from hhtools.retarget.frax_backend import FraxPipeline

    return FraxPipeline(
        robot,
        scaler_config=SimpleNamespace(source_body_quat=(0.0, 0.0, 0.0, 1.0)),
        pipeline_config=PipelineConfig(
            apply_feet_stabilizer=False,
            max_joint_velocity=max_joint_velocity,
            post_ik_foot_clamps=False,
        ),
        frax_config=FraxConfig(frame_bucket=64).with_overrides(**overrides),
    )


def test_qp_bounds_joint_speed_so_the_finalizer_clips_nothing(toy) -> None:
    pipeline = _capped_pipeline(toy, 3.0, floor=False, self_collision=False)
    joint_q = _solve(pipeline, _reachable_targets(pipeline, _stepped_wave(pipeline)))

    speed = np.abs(np.diff(joint_q[:, 7:], axis=0)) * 30.0
    assert float(speed.max()) <= 3.0 + 1e-3
    limited = pipeline._rate_limit(root7=joint_q[:, :7], dof=joint_q[:, 7:], framerate=30.0)
    np.testing.assert_allclose(limited[:, 7:], joint_q[:, 7:], atol=1e-5)
    assert "joint_limits+velocity" in pipeline.frax_summary()["constraints"]


@pytest.fixture(scope="module")
def toy_with_visuals(tmp_path_factory):
    from frax_toy_robot import toy_humanoid_urdf_with_visuals

    return write_toy_robot(
        tmp_path_factory.mktemp("robots") / "toy_visual",
        urdf=toy_humanoid_urdf_with_visuals(),
        name="toy_visual",
    )


def test_finalized_clip_keeps_the_solved_floor_contact(toy_with_visuals) -> None:
    """The whole back half, not just the solve: the speed cap and the clip
    floor snap must not lift a clip whose solved soles are on the floor."""
    from hhtools.retarget.clip_ground_snap import measure_clip_min_foot_world_z

    robot = toy_with_visuals
    pipeline = _capped_pipeline(robot, 3.0)
    targets = _reachable_targets(pipeline, _stepped_wave(pipeline))
    # A squat in one frame: the body drops so the ankles stay 2 cm below their
    # standing height (sole 6 cm under the ankle), pressing the feet into the
    # floor.  Clipping the leg joints after the solve, while the root drops,
    # would push the straighter legs through the floor.
    names = [e.canonical_name for e in pipeline.ik_mapping.entries]
    ankles = [names.index("left_ankle"), names.index("right_ankle")]
    lowest = targets[:, ankles, 2].min(axis=1)
    targets[:, :, 2] -= (lowest - (0.06 - 0.02))[:, None]
    prepared = _prepared(targets)
    motion = SimpleNamespace(framerate=30.0, name="clip")
    raw = pipeline._solve_clip(pipeline._clip_job(motion, prepared, ""))
    assert measure_clip_min_foot_world_z(robot, raw) > -0.01

    result = pipeline._finalize_solved_joint_q(raw, motion, prepared)
    assert abs(result.meta["clip_floor_snap_m"]) < 0.01
    assert measure_clip_min_foot_world_z(robot, result.joint_q) > -0.01


def test_collision_spec_and_scene_pipeline_compile_deferred_mujoco_model(tmp_path: Path) -> None:
    from hhtools.retarget.frax_backend.scene_pipeline import FraxScenePipeline
    from hhtools.robot.loader import load_robot

    compiled_ref = write_toy_robot(tmp_path / "ref" / "toy")
    deferred = load_robot(compiled_ref.preset, compile_mjcf=False)
    assert deferred.mujoco_model is None
    assert deferred.mjcf_xml == ""

    spec = collision_spec_for_robot(deferred)
    assert deferred.mujoco_model is not None
    assert deferred.mjcf_xml != ""
    assert set(spec.sole_links) == {"left_foot_link", "right_foot_link"}
    assert len(spec.spheres["left_foot_link"]) == 4

    deferred2 = load_robot(compiled_ref.preset, compile_mjcf=False)
    assert deferred2.mujoco_model is None
    pipe = FraxScenePipeline(deferred2, SimpleNamespace())
    assert deferred2.mujoco_model is not None
    assert len(pipe.frax_model.sole_sphere_idxs) == 8
    assert pipe.scene_config.profile == "legacy"

    # A robot preset configured with ``retarget.frax.profile: emr`` must also
    # default ``FraxScenePipeline.scene_config`` to the EMR scene profile when
    # ``scene_config`` is omitted (e.g. UI "Auto (robot preset)").
    from dataclasses import replace

    emr_preset = replace(
        compiled_ref.preset,
        meta={**compiled_ref.preset.meta, "retarget": {"frax": {"profile": "emr"}}},
    )
    emr_robot = load_robot(emr_preset, compile_mjcf=False)
    emr_pipe = FraxScenePipeline(emr_robot, SimpleNamespace())
    assert emr_pipe.frax_config.profile == "emr"
    assert emr_pipe.scene_config.profile == "emr"
    assert emr_pipe.scene_config.object_feedback is True
    assert emr_pipe.scene_config.sole_edge_points is True


def test_solver_run_offline_serializes_concurrent_calls_and_bounds_cache(monkeypatch) -> None:
    import threading
    import time

    import hhtools.retarget.frax_backend.pipeline as fp

    active = 0
    overlapped = False
    guard = threading.Lock()
    call_idx = 0

    class FakeOffline:
        def __init__(self, *_args, **_kwargs) -> None:
            self.compiled: dict[object, object] = {}
            self.compile_time = 0.0

        def __call__(self, clips):
            nonlocal active, overlapped, call_idx
            with guard:
                active += 1
                if active > 1:
                    overlapped = True
                idx = call_idx
                call_idx += 1
            time.sleep(0.02)
            self.compiled[f"key-{idx}"] = object()
            self.compile_time += 0.1 * (idx + 1)
            with guard:
                active -= 1
            return [np.zeros((1, 1)) for _ in clips]

    monkeypatch.setattr(fp, "_MAX_COMPILED_PER_SOLVER", 2)
    solver = fp._Solver(
        model=SimpleNamespace(),
        retargeter=SimpleNamespace(),
        dt=1.0 / 30.0,
        num_entries=1,
        pelvis_index=None,
        constraints=(),
        single=lambda x: x,
        offline=FakeOffline(),
    )

    compile_times: list[float] = []
    errors: list[Exception] = []
    barrier = threading.Barrier(4)

    def worker() -> None:
        try:
            barrier.wait()
            _qs, compile_s, _elapsed = solver.run_offline([{"pos": np.zeros((2, 1, 3))}], 64)
            with guard:
                compile_times.append(compile_s)
        except Exception as err:  # noqa: BLE001
            with guard:
                errors.append(err)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    assert not overlapped
    assert sorted(round(t, 2) for t in compile_times) == [0.1, 0.2, 0.3, 0.4]
    assert len(solver.offline.compiled) <= 2


def test_compiled_executable_caches_are_lru_bounded(monkeypatch) -> None:
    import hhtools.retarget.frax_backend.pipeline as fp
    import hhtools.retarget.frax_backend.scene_pipeline as sp

    class FakeLowered:
        def __init__(self, token) -> None:
            self.token = token

        def compile(self):
            return self.token

    class FakeJit:
        def __init__(self) -> None:
            self.calls = 0

        def lower(self, *args):
            self.calls += 1
            return FakeLowered(f"compiled-{self.calls}")

    monkeypatch.setattr(fp, "_MAX_COMPILED_PER_SOLVER", 2)
    monkeypatch.setattr(sp, "_MAX_COMPILED_PER_SCENE_SOLVER", 2)

    plain_jit = FakeJit()
    solver = fp._Solver(
        model=SimpleNamespace(),
        retargeter=SimpleNamespace(),
        dt=1.0 / 30.0,
        num_entries=1,
        pelvis_index=None,
        constraints=(),
        single=plain_jit,
    )
    f1 = {"pos": np.zeros((4, 1, 3))}
    f2 = {"pos": np.zeros((8, 1, 3))}
    f3 = {"pos": np.zeros((12, 1, 3))}
    fn1, _ = solver.compiled_for(f1)
    solver.compiled_for(f2)
    assert solver.compiled_for(f1)[0] is fn1  # refreshes f1 as MRU
    solver.compiled_for(f3)  # evicts f2, keeping f1 and f3
    assert len(solver.compiled) == 2
    assert solver.compiled_for(f1)[0] is fn1
    assert plain_jit.calls == 3

    scene_jit = FakeJit()
    scene_solver = sp._SceneSolver(
        ik=SimpleNamespace(),
        solve=scene_jit,
        constraints=(),
        points_fn=lambda q: q,
        floor_fn=None,
    )
    q0 = np.zeros((7,))
    s1, _ = scene_solver.compiled_for(f1, {}, q0)
    scene_solver.compiled_for(f2, {}, q0)
    assert scene_solver.compiled_for(f1, {}, q0)[0] is s1
    scene_solver.compiled_for(f3, {}, q0)
    assert len(scene_solver.compiled) == 2
    assert scene_solver.compiled_for(f1, {}, q0)[0] is s1
    assert scene_jit.calls == 3


def test_frax_pipeline_propagates_progress_callback_cancellation(toy, monkeypatch) -> None:
    import hhtools.retarget.frax_backend.pipeline as fp
    from hhtools.services.jobs import JobCancelledError

    pipeline = _pipeline_for(toy, floor=False, self_collision=False)
    targets = _reachable_targets(pipeline, _wave(pipeline, frames=8))
    prepared = _prepared(targets)
    motion = SimpleNamespace(framerate=30.0, name="clip")
    job = pipeline._clip_job(motion, prepared, "")

    compiled_called = False

    def fail_if_called(*_args, **_kwargs):
        nonlocal compiled_called
        compiled_called = True
        raise AssertionError("solver should not be fetched after cancellation")

    monkeypatch.setattr(fp, "_solver_for", fail_if_called)

    def cancel_immediately(_done: int, _total: int) -> None:
        raise JobCancelledError("job cancelled")

    with pytest.raises(JobCancelledError, match="job cancelled"):
        pipeline._solve_clip(job, progress_callback=cancel_immediately)
    assert not compiled_called

    pipeline._active_motion_source_format = "sentinel"
    with pytest.raises(JobCancelledError, match="job cancelled"):
        pipeline.run_batch(
            [SimpleNamespace(num_frames=4), SimpleNamespace(num_frames=4)],
            progress_callback=cancel_immediately,
        )
    assert pipeline._active_motion_source_format == "sentinel"


def test_build_frax_robot_model_accepts_urdf_without_inertial_blocks(tmp_path: Path) -> None:
    import xml.etree.ElementTree as ET

    from frax_toy_robot import toy_humanoid_urdf

    from hhtools.retarget.frax_backend.model import build_frax_robot_model

    root = ET.fromstring(toy_humanoid_urdf())
    for link in root.findall("link"):
        name = link.get("name")
        inertial = link.find("inertial")
        if name in ("pelvis", "left_thigh_link", "right_foot_link") and inertial is not None:
            link.remove(inertial)
        elif name == "torso" and inertial is not None:
            # Keep <inertial><mass/></inertial> but strip <inertia> to verify partial repair.
            inertia = inertial.find("inertia")
            if inertia is not None:
                inertial.remove(inertia)
    patched_xml = ET.tostring(root, encoding="unicode")

    robot_dir = tmp_path / "no_inertial" / "toy"
    robot = write_toy_robot(robot_dir, urdf=patched_xml)
    original_bytes = Path(robot.preset.urdf_path).read_bytes()

    model = build_frax_robot_model(robot)
    assert model.dof_names == tuple(robot.dof_names())
    assert len(model.dof_to_frax) == len(robot.dof_names())
    assert Path(robot.preset.urdf_path).read_bytes() == original_bytes
    assert not list(robot_dir.glob("hhtools_frax_*.urdf"))


def test_compile_mjcf_isolated_from_concurrent_unlocked_mujoco_compile(tmp_path: Path) -> None:
    """Concurrent MuJoCo compiles on another thread must never corrupt ``mjcf_xml``."""
    import threading

    import mujoco

    from hhtools.robot.loader import _compile_mjcf, _resolve_mesh_search_paths

    robot = write_toy_robot(tmp_path / "iso" / "toy")
    urdf = Path(robot.preset.urdf_path)
    search = _resolve_mesh_search_paths(robot.preset)
    other_xml = tmp_path / "other.xml"
    other_xml.write_text(
        "<mujoco model='OTHER_THREAD_MODEL'>"
        "<worldbody><geom name='other_floor_marker' type='plane' size='5 5 .1'/></worldbody>"
        "</mujoco>",
        encoding="utf-8",
    )

    stop = threading.Event()

    def noise() -> None:
        while not stop.is_set():
            mujoco.MjModel.from_xml_path(str(other_xml))

    worker = threading.Thread(target=noise)
    worker.start()
    try:
        for _ in range(15):
            model, xml = _compile_mjcf(urdf, search)
            assert model.nbody > 1
            assert "OTHER_THREAD_MODEL" not in xml
            assert "other_floor_marker" not in xml
    finally:
        stop.set()
        worker.join()


def test_collision_spec_first_call_matches_second_call_with_floating_anchor(
    tmp_path: Path,
) -> None:
    """On-demand compile normalises a redundant floating anchor before topology parsing."""
    import xml.etree.ElementTree as ET

    from frax_toy_robot import DOF_ORDER, IK_MAP, toy_humanoid_urdf

    from hhtools.robot.base import RobotPreset
    from hhtools.robot.loader import load_robot

    d = tmp_path / "anchored"
    d.mkdir()
    urdf_path = d / "robot.urdf"
    root = ET.fromstring(toy_humanoid_urdf())
    ET.SubElement(root, "link", name="world")
    joint = ET.SubElement(root, "joint", name="floating", type="floating")
    ET.SubElement(joint, "parent", link="world")
    ET.SubElement(joint, "child", link="pelvis")
    ET.ElementTree(root).write(urdf_path, encoding="utf-8", xml_declaration=True)

    preset = RobotPreset(
        name="anchored",
        display_name="anchored",
        root_dir=d,
        urdf_path=urdf_path,
        ik_map=dict(IK_MAP),
        dof_order=DOF_ORDER,
        feet={"left_contact_link": "left_foot_link", "right_contact_link": "right_foot_link"},
    )
    robot = load_robot(preset, compile_mjcf=False)
    first = collision_spec_for_robot(robot)
    second = collision_spec_for_robot(robot)
    assert len(first.spheres.get("pelvis", [])) >= 1
    assert sum(len(v) for v in first.spheres.values()) == sum(
        len(v) for v in second.spheres.values()
    )


def test_ensure_mujoco_model_handles_readonly_dir_and_transient_oserror(
    tmp_path: Path, monkeypatch
) -> None:
    """Read-only dirs compile via tempdir and transient OSErrors are never permanently latched."""
    from frax_toy_robot import toy_humanoid_urdf

    import hhtools.robot.loader as loader_mod

    ref = write_toy_robot(tmp_path / "ro_source" / "toy")
    ro_dir = Path(ref.preset.root_dir)
    urdf_path = Path(ref.preset.urdf_path)
    # Write back the raw URDF without <mujoco><compiler> so urdf_needs_persisted_fixes() is True.
    urdf_path.write_text(toy_humanoid_urdf(), encoding="utf-8")
    assert "<mujoco" not in urdf_path.read_text(encoding="utf-8")

    deferred = loader_mod.load_robot(ref.preset, compile_mjcf=False)
    ro_dir.chmod(0o555)
    try:
        mj = loader_mod.ensure_mujoco_model(deferred)
        assert mj is not None
        assert deferred.mjcf_xml != ""
    finally:
        ro_dir.chmod(0o755)

    # A transient OSError on the first attempt must not block retry on the next call.
    deferred2 = loader_mod.load_robot(ref.preset, compile_mjcf=False)
    real_compile = loader_mod._compile_mjcf
    calls = {"n": 0}

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError("transient I/O failure")
        return real_compile(*args, **kwargs)

    monkeypatch.setattr(loader_mod, "_compile_mjcf", flaky)
    assert loader_mod.ensure_mujoco_model(deferred2) is None
    assert loader_mod.ensure_mujoco_model(deferred2) is not None
    assert calls["n"] == 2


def test_build_frax_robot_model_handles_readonly_floating_anchor_and_missing_inertial(
    tmp_path: Path,
) -> None:
    """Read-only dirs with both floating anchor and missing <inertial> build cleanly."""
    import xml.etree.ElementTree as ET

    from frax_toy_robot import DOF_ORDER, IK_MAP, toy_humanoid_urdf

    from hhtools.retarget.frax_backend.model import build_frax_robot_model
    from hhtools.robot.base import RobotPreset
    from hhtools.robot.loader import load_robot

    root = ET.fromstring(toy_humanoid_urdf())
    for link in root.findall("link"):
        if link.get("name") in ("pelvis", "left_thigh_link"):
            inertial = link.find("inertial")
            if inertial is not None:
                link.remove(inertial)
    ET.SubElement(root, "link", name="world")
    joint = ET.SubElement(root, "joint", name="floating", type="floating")
    ET.SubElement(joint, "parent", link="world")
    ET.SubElement(joint, "child", link="pelvis")

    ro_dir = tmp_path / "ro_combo"
    ro_dir.mkdir()
    urdf_path = ro_dir / "robot.urdf"
    ET.ElementTree(root).write(urdf_path, encoding="utf-8", xml_declaration=True)
    original_bytes = urdf_path.read_bytes()

    preset = RobotPreset(
        name="ro_combo",
        display_name="ro_combo",
        root_dir=ro_dir,
        urdf_path=urdf_path,
        ik_map=dict(IK_MAP),
        dof_order=DOF_ORDER,
    )
    robot = load_robot(preset, compile_mjcf=False)
    ro_dir.chmod(0o555)
    try:
        model = build_frax_robot_model(robot)
        assert model.dof_names == tuple(robot.dof_names())
        assert urdf_path.read_bytes() == original_bytes
    finally:
        ro_dir.chmod(0o755)


def test_eviction_releases_jax_live_executables_and_bounds_offline_on_error(monkeypatch) -> None:
    """Evicting from compiled caches frees JAX live executables and survives mid-batch errors."""
    import gc

    import jax

    import hhtools.retarget.frax_backend.pipeline as fp
    import hhtools.retarget.frax_backend.scene_pipeline as sp

    client = jax.devices()[0].client
    monkeypatch.setattr(fp, "_MAX_COMPILED_PER_SOLVER", 4)
    monkeypatch.setattr(sp, "_MAX_COMPILED_PER_SCENE_SOLVER", 4)

    jax.clear_caches()
    gc.collect()
    base = len(client.live_executables())
    solver = fp._Solver(
        model=SimpleNamespace(),
        retargeter=SimpleNamespace(),
        dt=1.0 / 30.0,
        num_entries=1,
        pelvis_index=None,
        constraints=(),
        single=jax.jit(lambda f: f["p"] * 2),
    )
    for n in range(1, 13):
        solver.compiled_for({"p": np.zeros((n, 3))})
    gc.collect()
    assert len(solver.compiled) == 4
    assert len(client.live_executables()) - base <= 4

    # _BoundedExecutableDict trims immediately during execution and on exceptions.
    bounded = fp._BoundedExecutableDict(lambda: 3)
    for i in range(6):
        bounded[f"k{i}"] = object()
    assert len(bounded) == 3

    class FailingOffline:
        def __init__(self) -> None:
            self.compiled = fp._BoundedExecutableDict(lambda: 2)
            self.compile_time = 0.0

        def __call__(self, _clips):
            for i in range(5):
                self.compiled[f"b{i}"] = object()
                assert len(self.compiled) <= 2
            raise RuntimeError("boom on last bucket")

    solver.offline = FailingOffline()
    with pytest.raises(RuntimeError, match="boom"):
        solver.run_offline([{"p": np.zeros((2, 3))}], 64)
    assert len(solver.offline.compiled) <= 2


def test_run_batch_restores_source_format_on_singleton_cancel_and_policy_error(
    toy, monkeypatch
) -> None:
    from hhtools.services.jobs import JobCancelledError

    pipeline = _pipeline_for(toy, floor=False, self_collision=False)
    pipeline._active_motion_source_format = "sentinel"

    def cancel_run(_motion, *, progress_callback=None):
        pipeline._active_motion_source_format = "unknown"
        raise JobCancelledError("cancelled")

    monkeypatch.setattr(pipeline, "run", cancel_run)
    with pytest.raises(JobCancelledError, match="cancelled"):
        pipeline.run_batch([SimpleNamespace(num_frames=4)])
    assert pipeline._active_motion_source_format == "sentinel"

    monkeypatch.setattr(pipeline, "_normalize_input_motion", lambda m: m)
    monkeypatch.setattr(
        pipeline,
        "_push_motion_ik_policy",
        lambda _m: (_ for _ in ()).throw(ValueError("policy failed")),
    )
    m = SimpleNamespace(num_frames=4, source_format="bvh")
    with pytest.raises(ValueError, match="policy failed"):
        pipeline.run_batch([m, m])
    assert pipeline._active_motion_source_format == "sentinel"


def test_auto_collision_pairs_include_legs_against_chest(toy) -> None:
    from hhtools.retarget.frax_backend.collision import auto_collision_spec
    from hhtools.retarget.frax_backend.model import build_frax_robot_model

    spec = auto_collision_spec(toy)
    ik_map = toy.preset.ik_map
    chest_link = ik_map["chest"]
    assert chest_link in spec.spheres
    pairs = {tuple(sorted(p)) for p in spec.self_collision_pairs}

    # Unconditionally verify both left and right thigh/knee/ankle links pair against chest.
    checked = 0
    for side in ("left", "right"):
        for slot in ("hip", "knee", "ankle"):
            leg_link = ik_map[f"{side}_{slot}"]
            assert leg_link in spec.spheres, f"{leg_link} missing from auto spheres"
            assert tuple(sorted((leg_link, chest_link))) in pairs
            checked += 1
    assert checked == 6

    # Verify the leg-chest pairs also survive zero-pose rest-clearance filtering in the FRAX model.
    model = build_frax_robot_model(toy, collision=spec)
    jnames = list(model.robot.joint_names)
    s_jnt = np.asarray(model.robot.flat_collision_parent_idxs)
    chest_jnt, _ = model.link_frame(chest_link)
    chest_jname = jnames[chest_jnt]
    active_joint_pairs = {
        tuple(sorted((jnames[int(s_jnt[int(a)])], jnames[int(s_jnt[int(b)])])))
        for a, b in np.asarray(model.robot.sc_pairs)
    }
    for side in ("left", "right"):
        knee_jnt, _ = model.link_frame(ik_map[f"{side}_knee"])
        assert tuple(sorted((jnames[knee_jnt], chest_jname))) in active_joint_pairs


def test_sole_spheres_cover_oval_midfoot_edges_at_any_heading() -> None:
    from hhtools.retarget.frax_backend.collision import _SOLE_SPHERE_RADIUS, _sole_spheres

    # Rectangular sole: diagonal corners already span the full width -> 4 spheres unchanged.
    rect = np.array(
        [
            [x, y, z]
            for x in np.linspace(-0.08, 0.12, 7)
            for y in (-0.04, 0.0, 0.04)
            for z in (-0.045, -0.025)
        ]
    )
    rect_spheres = _sole_spheres(None, "foot", np.eye(4), points=rect)
    assert len(rect_spheres) == 4

    # Oval shoe sole (wide at midfoot y=+-0.045, narrow at toe/heel y=+-0.015):
    # adds 2 flush lateral midfoot spheres at any yaw orientation (0 deg and 90 deg).
    angles = np.linspace(0.0, 2.0 * np.pi, 64, endpoint=False)
    oval_bottom = np.c_[0.02 + 0.10 * np.cos(angles), 0.045 * np.sin(angles), np.full(64, -0.045)]
    oval_top = oval_bottom + np.array([0.0, 0.0, 0.02])
    oval = np.vstack([oval_bottom, oval_top])

    for yaw in (0.0, 0.5 * np.pi, 0.3):
        c, s = np.cos(yaw), np.sin(yaw)
        T = np.eye(4)
        T[:2, :2] = [[c, -s], [s, c]]
        spheres = _sole_spheres(None, "foot", T, points=oval)
        assert len(spheres) == 6
        R = T[:3, :3]
        world_centers = np.asarray([R @ np.asarray(ctr) for ctr, _ in spheres])
        radii = np.asarray([rad for _, rad in spheres])
        np.testing.assert_allclose(radii, _SOLE_SPHERE_RADIUS, atol=1e-12)
        np.testing.assert_allclose(world_centers[:, 2] - radii, -0.045, atol=1e-9)
        # In the foot's own lateral axis, sphere outer surfaces sit flush with +-0.045 m.
        local_y = np.asarray([ctr[1] for ctr, _ in spheres])
        assert (local_y + radii).max() == pytest.approx(0.045, abs=1e-3)
        assert (local_y - radii).min() == pytest.approx(-0.045, abs=1e-3)
