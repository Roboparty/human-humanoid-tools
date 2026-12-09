# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""Round 2 regression tests for dexterous hand solvers, model bounds/cache, collision, and HOI."""

from __future__ import annotations

import dataclasses
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dexterous_fixtures import (  # noqa: E402
    make_humanoid_with_hands_motion,
    write_dexterous_hand_urdf,
    write_humanoid_with_hands_urdf,
)

from hhtools.core.hand_meta import resample_motion_hand_meta  # noqa: E402
from hhtools.retarget.dexterous import (  # noqa: E402
    ContactAnchoredRetargeter,
    ContactSolverSettings,
    DexterousHandModel,
    HandContactAnchors,
    InteractionMeshRetargeter,
    ObjectConvexParts,
    discover_robot_hands,
    hand_gap_mm,
    map_anchors_to_pads,
)
from hhtools.retarget.dexterous.model import (  # noqa: E402
    JointCoupling,
    _hand_geometry_hash,
    _intersect_coupled_driver_bounds,
)
from hhtools.retarget.dexterous.parts_collision import (  # noqa: E402
    bidirectional_hull_rows,
    ensure_object_part_geometry,
)
from hhtools.retarget.frax_backend import FraxConfig, frax_available  # noqa: E402
from hhtools.retarget.frax_backend.hoi_two_stage import (  # noqa: E402
    FULL_TARGET,
    HandPlan,
    HandStage,
    TwoStageHOIConfig,
    _active_pad_targets_for_episode,
    _align_keypoints_to_achieved_palms,
    _q_from_palms_and_fingers,
    make_two_stage_body_terms,
    merge_hand_joints_into_q,
)
from hhtools.retarget.frax_backend.pipeline import _frax_model_for  # noqa: E402
from hhtools.robot.base import JointInfo  # noqa: E402
from hhtools.robot.loader import load_robot  # noqa: E402


# --------------------------------------------------------------------------- R2 P1-4: coupling
def test_coupling_bounds_preserve_exact_single_point_intersection() -> None:
    """Two linear followers intersecting at 0.123 yield exact driver bounds [0.123, 0.123]."""
    joint_by_name = {
        "drv": JointInfo(
            name="drv",
            joint_type="revolute",
            parent_link="palm",
            child_link="l1",
            limit_lower=-1.0,
            limit_upper=1.0,
        ),
        "fol1": JointInfo(
            name="fol1",
            joint_type="revolute",
            parent_link="l1",
            child_link="l2",
            limit_lower=0.123,
            limit_upper=1.0,
        ),
        "fol2": JointInfo(
            name="fol2",
            joint_type="revolute",
            parent_link="l2",
            child_link="l3",
            limit_lower=-1.0,
            limit_upper=0.123,
        ),
    }
    couplings = {
        "fol1": JointCoupling(source="drv", polycoef=(0.0, 1.0)),
        "fol2": JointCoupling(source="drv", polycoef=(0.0, 1.0)),
    }
    lo, hi = _intersect_coupled_driver_bounds(
        ("drv",),
        couplings,
        joint_by_name,
        np.array([-1.0], dtype=np.float64),
        np.array([1.0], dtype=np.float64),
    )
    assert lo[0] == pytest.approx(0.123, abs=1e-12)
    assert hi[0] == pytest.approx(0.123, abs=1e-12)

    # R3 P1-4: continuous follower with placeholder numeric limit lower=0 upper=0 must stay free!
    cont_joints = {
        "drv": JointInfo(
            name="drv",
            joint_type="revolute",
            parent_link="palm",
            child_link="l1",
            limit_lower=-1.0,
            limit_upper=1.0,
        ),
        "fol_cont": JointInfo(
            name="fol_cont",
            joint_type="continuous",
            parent_link="l1",
            child_link="l2",
            limit_lower=0.0,
            limit_upper=0.0,
        ),
    }
    lo_c, hi_c = _intersect_coupled_driver_bounds(
        ("drv",),
        {"fol_cont": JointCoupling(source="drv", polycoef=(0.0, 1.0))},
        cont_joints,
        np.array([-1.0], dtype=np.float64),
        np.array([1.0], dtype=np.float64),
    )
    assert lo_c[0] == pytest.approx(-1.0, abs=1e-12)
    assert hi_c[0] == pytest.approx(1.0, abs=1e-12)


def test_continuous_coupled_follower_not_rejected_at_pi_during_merge(tmp_path: Path) -> None:
    """Continuous (unbounded) coupled followers keep ±inf moving bounds and merge cleanly > pi."""
    import xml.etree.ElementTree as ET

    robot = write_dexterous_hand_urdf(tmp_path, name="cont_fol", side="right", coupled=True)
    urdf_path = Path(robot.preset.urdf_path)
    root = ET.fromstring(urdf_path.read_text(encoding="utf-8"))
    # Convert rh_index_dip_joint to continuous with multiplier=3.0 (driver=1.4 -> follower=4.2 > pi)
    target_j = next(j for j in root.findall("joint") if j.get("name") == "rh_index_dip_joint")
    target_j.set("type", "continuous")
    for lim in list(target_j.findall("limit")):
        target_j.remove(lim)
    mimic_el = target_j.find("mimic")
    assert mimic_el is not None
    driver_name = str(mimic_el.get("joint"))
    mimic_el.set("multiplier", "3.0")
    mimic_el.set("offset", "0.0")

    cont_path = tmp_path / "cont_fol_patched.urdf"
    cont_path.write_text(ET.tostring(root, encoding="unicode"), encoding="utf-8")
    preset = dataclasses.replace(
        robot.preset,
        name="cont_fol_patched",
        display_name="cont_fol_patched",
        urdf_path=cont_path,
    )
    robot2 = load_robot(preset)
    spec = discover_robot_hands(robot2)["right"]
    dip_idx = spec.moving_joints.index("rh_index_dip_joint")
    assert spec.moving_lower is not None and spec.moving_upper is not None
    assert spec.moving_lower[dip_idx] == -np.inf
    assert spec.moving_upper[dip_idx] == np.inf

    # Driver=1.4 -> continuous follower dip=4.2 > pi: merge must succeed without clamping to pi!
    dof_names = robot2.dof_names()
    jq = np.zeros((3, 7 + len(dof_names)), dtype=np.float32)
    jq[:, 6] = 1.0
    th = np.zeros((3, spec.n_actuated), dtype=np.float64)
    drv_act_i = spec.actuated_joints.index(driver_name)
    th[:, drv_act_i] = 1.4
    merged = merge_hand_joints_into_q(jq, dof_names, {"right": spec}, {"right": th})
    dip_col = 7 + dof_names.index("rh_index_dip_joint")
    np.testing.assert_allclose(merged[:, dip_col], 4.2, atol=1e-5)


# --------------------------------------------------------------------------- R2 P1-6: cache hash
def test_hand_geometry_hash_uses_filename_handler_and_palm_links(tmp_path: Path) -> None:
    """Geometry hash invalidates on edits under custom filename_handler roots and palm_links."""
    robot = write_dexterous_hand_urdf(tmp_path, name="hash_bot", side="right", coupled=True)
    spec = discover_robot_hands(robot)["right"]

    # Put an external mesh file in a separate custom directory resolved ONLY via _filename_handler.
    ext_root = tmp_path / "external_mesh_store"
    ext_root.mkdir()
    ext_mesh = ext_root / "custom_palm.stl"
    ext_mesh.write_bytes(b"MESH_BYTES_VERSION_1")

    fake_link = SimpleNamespace(
        collisions=[
            SimpleNamespace(
                origin=np.eye(4),
                geometry=SimpleNamespace(
                    mesh=SimpleNamespace(filename="package://ext_pkg/custom_palm.stl", scale=None)
                ),
            )
        ],
        visuals=[],
    )
    fake_urdf = SimpleNamespace(
        link_map={spec.palm_link: fake_link},
        _filename_handler=lambda fn: str(ext_root / Path(fn).name),
    )
    fake_robot = SimpleNamespace(urdf=fake_urdf)

    h1 = _hand_geometry_hash(spec, robot_model=fake_robot)
    ext_mesh.write_bytes(b"MESH_BYTES_VERSION_2_EDITED")
    h2 = _hand_geometry_hash(spec, robot_model=fake_robot)
    assert h1 != h2, "cache hash must change when mesh under custom filename_handler root changes"

    # Mutating palm_links (which determines pad orientation) must also change the cache hash.
    alt_kmap = dataclasses.replace(
        spec.keypoint_map,
        palm_links=(spec.keypoint_map.palm_links[1], spec.keypoint_map.palm_links[0]),
    )
    alt_spec = dataclasses.replace(spec, keypoint_map=alt_kmap)
    h3 = _hand_geometry_hash(alt_spec, robot_model=fake_robot)
    assert h3 != h2, "cache hash must include keypoint_map.palm_links"

    # R3 P1-6: editing external .bin buffer of a .gltf hand link invalidates cache hash!
    gltf_bin = ext_root / "palm_geo.bin"
    gltf_bin.write_bytes(b"\x01\x02\x03\x04")
    gltf_manifest = ext_root / "custom_palm.gltf"
    gltf_manifest.write_text(
        '{"asset":{"version":"2.0"},"buffers":[{"uri":"palm_geo.bin","byteLength":4}]}',
        encoding="utf-8",
    )
    gltf_link = SimpleNamespace(
        collisions=[
            SimpleNamespace(
                origin=np.eye(4),
                geometry=SimpleNamespace(
                    mesh=SimpleNamespace(filename="package://ext_pkg/custom_palm.gltf", scale=None)
                ),
            )
        ],
        visuals=[],
    )
    gltf_robot = SimpleNamespace(
        urdf=SimpleNamespace(
            link_map={spec.palm_link: gltf_link},
            _filename_handler=lambda fn: str(ext_root / Path(fn).name),
        )
    )
    hg1 = _hand_geometry_hash(spec, robot_model=gltf_robot)
    gltf_bin.write_bytes(b"\xff\xfe\xfd\xfc")
    hg2 = _hand_geometry_hash(spec, robot_model=gltf_robot)
    assert hg1 != hg2, "cache hash must invalidate when external glTF .bin buffer changes"

    # R4 P1-6: editing external .bin buffer of a .glb hand link also invalidates cache hash!
    import json
    import struct

    glb_bin = ext_root / "glb_ext.bin"
    glb_bin.write_bytes(b"\x10\x20\x30\x40")
    glb_json = json.dumps(
        {"asset": {"version": "2.0"}, "buffers": [{"uri": "glb_ext.bin", "byteLength": 4}]}
    ).encode("utf-8")
    glb_json += b" " * ((-len(glb_json)) % 4)
    glb_bytes = (
        b"glTF"
        + struct.pack("<II", 2, 12 + 8 + len(glb_json))
        + struct.pack("<II", len(glb_json), 0x4E4F534A)
        + glb_json
    )
    glb_manifest = ext_root / "custom_palm.glb"
    glb_manifest.write_bytes(glb_bytes)
    glb_link = SimpleNamespace(
        collisions=[
            SimpleNamespace(
                origin=np.eye(4),
                geometry=SimpleNamespace(
                    mesh=SimpleNamespace(filename="package://ext_pkg/custom_palm.glb", scale=None)
                ),
            )
        ],
        visuals=[],
    )
    glb_robot = SimpleNamespace(
        urdf=SimpleNamespace(
            link_map={spec.palm_link: glb_link},
            _filename_handler=lambda fn: str(ext_root / Path(fn).name),
        )
    )
    hgb1 = _hand_geometry_hash(spec, robot_model=glb_robot)
    glb_bin.write_bytes(b"\xaa\xbb\xcc\xdd")
    hgb2 = _hand_geometry_hash(spec, robot_model=glb_robot)
    assert hgb1 != hgb2, "cache hash must invalidate when external GLB .bin buffer changes"


# --------------------------------------------------------------------------- R2 P1-16: NaN anchors
def test_resampling_anchors_ignores_inactive_nans_in_dataclass_and_dict() -> None:
    """2-frame 30->60 Hz resampling with inactive NaNs yields 100% finite active frames."""
    pts = np.array(
        [
            [[0.1, 0.2, 0.3]],
            [[np.nan, np.nan, np.nan]],
        ],
        dtype=np.float64,
    )
    nrm = np.array(
        [
            [[1.0, 0.0, 0.0]],
            [[np.nan, np.nan, np.nan]],
        ],
        dtype=np.float64,
    )
    weights = np.array([[1.0], [np.nan]], dtype=np.float64)
    u_frac = np.array([[0.75], [np.nan]], dtype=np.float64)
    active = np.array([[True], [False]], dtype=bool)

    anc = HandContactAnchors(
        region_names=("index_distal",),
        active=active,
        points=pts,
        normals=nrm,
        weights=weights,
        u_frac=u_frac,
    )
    meta = {
        "hand_contact_anchors_right": anc,
        "hand_contact_anchors_left": {
            "region_names": ("index_distal",),
            "active": active.copy(),
            "points": pts.copy(),
            "normals": nrm.copy(),
            "weights": weights.copy(),
            "u_frac": u_frac.copy(),
        },
    }
    # 2 frames @ 30 Hz -> 3 frames @ 60 Hz (t = 0, 1/60, 2/60); middle frame inherits active=True.
    res = resample_motion_hand_meta(meta, src_fps=30.0, dst_fps=60.0, num_dst=3, expected_frames=2)

    anc_r = res["hand_contact_anchors_right"]
    assert isinstance(anc_r, HandContactAnchors)
    assert anc_r.active.shape == (3, 1)
    assert bool(anc_r.active[0, 0]) is True
    assert bool(anc_r.active[1, 0]) is True
    assert bool(anc_r.active[2, 0]) is False
    assert np.all(np.isfinite(anc_r.points))
    assert np.all(np.isfinite(anc_r.normals))
    assert anc_r.weights is not None and np.all(np.isfinite(anc_r.weights))
    assert anc_r.u_frac is not None and np.all(np.isfinite(anc_r.u_frac))
    np.testing.assert_allclose(anc_r.points[1, 0], [0.1, 0.2, 0.3], atol=1e-12)
    np.testing.assert_allclose(anc_r.normals[1, 0], [1.0, 0.0, 0.0], atol=1e-12)
    assert anc_r.u_frac[1, 0] == pytest.approx(0.75)

    anc_l = res["hand_contact_anchors_left"]
    assert isinstance(anc_l, dict)
    assert np.all(np.isfinite(anc_l["points"]))
    assert np.all(np.isfinite(anc_l["normals"]))
    np.testing.assert_allclose(anc_l["points"][1, 0], [0.1, 0.2, 0.3], atol=1e-12)


# --------------------------------------------------------------------------- R2 P1-17: partial cube
@pytest.mark.skipif(not frax_available(), reason="JAX/FRAX not installed")
def test_partial_boundary_samples_never_prune_opposite_face_penetration(tmp_path: Path) -> None:
    """Cube with samples only on +x face still encloses -x face and detects -x penetration."""
    import jax.numpy as jnp

    # Unit cube [-0.05, 0.05]^3 in local frame.
    eq = np.array(
        [
            [1.0, 0.0, 0.0, -0.05],
            [-1.0, 0.0, 0.0, -0.05],
            [0.0, 1.0, 0.0, -0.05],
            [0.0, -1.0, 0.0, -0.05],
            [0.0, 0.0, 1.0, -0.05],
            [0.0, 0.0, -1.0, -0.05],
        ],
        dtype=np.float64,
    )[None, :, :]
    # Samples ONLY on the +x exposed face (x = +0.05).
    ys, zs = np.meshgrid(np.linspace(-0.04, 0.04, 4), np.linspace(-0.04, 0.04, 4))
    pos_x_pts = np.stack([np.full(16, 0.05), ys.ravel(), zs.ravel()], axis=-1)[None, :, :]
    parts = ObjectConvexParts(
        planes_local=eq,
        valid_parts=np.array([True]),
        part_poses=np.eye(4, dtype=np.float64)[None, None, :, :],
        part_samples_local=pos_x_pts,
        part_samples_mask=np.ones((1, 16), dtype=bool),
    )
    og = ensure_object_part_geometry(parts)
    # Enclosing sphere MUST cover the opposite corner (-0.05, -0.05, -0.05)!
    opp_corner = np.array([-0.05, -0.05, -0.05])
    assert float(np.linalg.norm(opp_corner - og["o_cen"][0])) <= float(og["o_rad"][0]) + 1e-9

    # Unbounded 3-plane set must disable b2 with o_rad = inf so Direction 1 is never pruned.
    unbounded_parts = ObjectConvexParts(
        planes_local=eq[:, :3, :],
        valid_parts=np.array([True]),
        part_poses=np.eye(4, dtype=np.float64)[None, None, :, :],
        part_samples_local=pos_x_pts,
        part_samples_mask=np.ones((1, 16), dtype=bool),
    )
    og_unb = ensure_object_part_geometry(unbounded_parts)
    assert np.isinf(og_unb["o_rad"][0])

    # Place a real hand palm penetrating the -x face (x = -0.045) and verify bidirectional_hull_rows
    # detects negative clearance instead of discarding the pair via b2.
    robot = write_dexterous_hand_urdf(tmp_path, name="part_cube", side="right", coupled=True)
    dhm = DexterousHandModel.from_robot_model(
        robot, discover_robot_hands(robot)["right"], cache_dir=tmp_path / "cache"
    )
    x = np.zeros(dhm.coupled.nq, dtype=np.float64)
    x[:3] = [-0.045, 0.0, 0.0]
    x[3] = 1.0
    _, _, _, _, min_phi = bidirectional_hull_rows(
        dhm,
        jnp.asarray(x, dtype=jnp.float64),
        jnp.asarray(np.eye(3, dtype=np.float64)[None, :, :]),
        jnp.asarray(np.zeros((1, 3), dtype=np.float64)),
        jnp.asarray(og["part_ok"]),
        jnp.asarray(og["o_pts"]),
        jnp.asarray(og["o_mask"]),
        jnp.asarray(og["o_eq"]),
        jnp.asarray(og["o_outer"]),
        jnp.asarray(og["o_cen"]),
        jnp.asarray(og["o_rad"]),
    )
    assert float(min_phi) < 0.0


# --------------------------------------------------------------------------- R2 P1-3: HM metrics
@pytest.mark.skipif(not frax_available(), reason="JAX/FRAX not installed")
def test_hm_contact_diagnostics_match_final_sg_filtered_trajectory(tmp_path: Path) -> None:
    """HM contact_err_mm and diagnostics match the FINAL returned Savitzky-Golay filtered q_out."""
    import jax
    import jax.numpy as jnp

    robot = write_dexterous_hand_urdf(tmp_path, name="hm_diag", side="right", coupled=True)
    dhm = DexterousHandModel.from_robot_model(
        robot, discover_robot_hands(robot)["right"], cache_dir=tmp_path / "cache"
    )
    T = 9
    rest_kp = dhm.rest_keypoints()
    kp = np.tile(rest_kp[None, :, :], (T, 1, 1))
    # Give frame 4 a sudden jump in contact target so SG filtering strictly changes q_out vs q_raw!
    anc_pts = np.tile(rest_kp[8:9, :], (T, 1, 1))
    anc_pts[4, 0, 2] -= 0.025
    anc = HandContactAnchors(
        region_names=("index_distal",),
        active=np.ones((T, 1), dtype=bool),
        points=anc_pts,
        normals=np.tile(np.array([0.0, 0.0, -1.0]), (T, 1, 1)),
    )
    from hhtools.retarget.dexterous.human_hand import HumanHandData

    hdata = HumanHandData(side="right", keypoints=kp, fps=30.0, source="test", anchors=anc)
    st = ContactSolverSettings(output_sg_window=7, output_sg_order=2)
    ret = ContactAnchoredRetargeter(dhm, st)
    res = ret.retarget(hdata, fixed_palm=True)
    assert np.max(np.abs(res.q - res.q_raw)) > 1e-4, "expected SG filter to alter finger angles"

    # Independently evaluate contact error on returned res.q.
    pad_data = map_anchors_to_pads(dhm, anc, st)
    rot_xyzw = Rotation.from_rotvec(res.q[:, 3:6]).as_quat()
    x_out = np.concatenate([res.q[:, :3], rot_xyzw[:, [3, 0, 1, 2]], res.q[:, 6:]], axis=1)
    P_all = np.asarray(
        jax.vmap(dhm.coupled.link_poses)(jnp.asarray(x_out, dtype=jnp.float64)),
        dtype=np.float64,
    )
    pad_pts = dhm.geometry.pad_points
    pad_pts_sq = np.sum(pad_pts * pad_pts, axis=-1)
    pad_valid = dhm.geometry.pad_valid
    expected_err = np.zeros(T, dtype=np.float64)
    for t in range(T):
        Tp = P_all[t, dhm.pad_link_index]
        Rp, pp = Tp[:, :3, :3], Tp[:, :3, 3]
        c_tgt = pad_data["c"][t]
        c_loc = np.einsum("fji,fj->fi", Rp, c_tgt - pp)
        a = pad_data["alpha"][t, :, None]
        aim = (c_loc + a * pad_data["psi"][t]) / (1.0 + a)
        score = pad_pts_sq - 2.0 * np.einsum("fk,fsk->fs", aim, pad_pts)
        score = np.where(pad_valid, score, np.inf)
        idx_s = np.argmin(score, axis=-1)
        s_w = np.einsum("fij,fj->fi", Rp, pad_pts[np.arange(len(dhm.pad_links)), idx_s]) + pp
        err_per = np.linalg.norm(s_w - c_tgt, axis=-1) * 1000.0
        act = pad_data["active"][t]
        expected_err[t] = float(np.sum(err_per * act) / max(float(act.sum()), 1.0))

    np.testing.assert_allclose(res.contact_err_mm, expected_err, atol=1e-5)
    assert res.diagnostics["mean_contact_err_mm"] == pytest.approx(
        float(expected_err.mean()), abs=1e-5
    )


# --------------------------------------------------------------------------- R2 P1-9: episode
@pytest.mark.skipif(not frax_available(), reason="JAX/FRAX not installed")
def test_stage3_refit_smoothing_is_isolated_per_object_episode(tmp_path: Path) -> None:
    """Stage 3 Gaussian smoothing on Object A must have zero bleed onto Object B's first frame."""
    robot = write_humanoid_with_hands_urdf(tmp_path, name="iso_ep", coupled=True)
    motion = make_humanoid_with_hands_motion(num_frames=12, with_object=False)
    spec_r = discover_robot_hands(robot)["right"]
    dhm_r = DexterousHandModel.from_robot_model(robot, spec_r, cache_dir=tmp_path / "cache")

    model = _frax_model_for(
        robot,
        FraxConfig.from_profile("emr", hand_retarget_mode="kp"),
        active_hand_sides=frozenset({"right"}),
    )
    q_frax = np.tile(model.robot.default_configuration[None, :], (12, 1))
    jq = model.joint_q_from_frax_q(q_frax)
    from hhtools.retarget.frax_backend.hoi_two_stage import _achieved_palms_from_frax_q

    ach_palms = _achieved_palms_from_frax_q(model, q_frax, {"right": spec_r}, ("right",))["right"]

    # Target palms: Object A [0:6] has a large miss on frame 5; Object B [6:12] matches exactly.
    target_p = ach_palms.copy()
    target_p[5, :3, 3] += np.array([0.05, 0.0, 0.0])  # 50 mm miss on A's last frame

    # Deterministic stub retargeter returning plan_f + 1.0 rad on any called episode.
    class _StubRetargeter:
        hand = dhm_r

        def refit_fixed_palm(self, keypoints, fixed_palm_poses, **kwargs):
            return np.full((len(keypoints), spec_r.n_actuated), 1.0, dtype=np.float64)

    from hhtools.retarget.dexterous.human_hand import HumanHandData

    kp_r = np.asarray(motion.meta["hand_keypoints_right"], dtype=np.float64)
    dummy_eq = np.array(
        [
            [1, 0, 0, -0.05],
            [-1, 0, 0, -0.05],
            [0, 1, 0, -0.05],
            [0, -1, 0, -0.05],
            [0, 0, 1, -0.05],
            [0, 0, -1, -0.05],
        ],
        dtype=np.float64,
    )[None, :, :]
    dummy_parts = ObjectConvexParts(
        planes_local=dummy_eq,
        valid_parts=np.array([True]),
        part_poses=np.broadcast_to(np.eye(4, dtype=np.float64), (12, 1, 4, 4)).copy(),
    )
    obj_idx = np.array([0] * 6 + [1] * 6, dtype=np.int64)
    plan_fingers = np.zeros((12, spec_r.n_actuated), dtype=np.float64)
    plan = HandPlan(
        sides=("right",),
        resolved_mode="kp",
        hand_specs={"right": spec_r},
        hand_models={"right": dhm_r},
        retargeters={"right": _StubRetargeter()},  # type: ignore[dict-item]
        human_hands={
            "right": HumanHandData(side="right", keypoints=kp_r, fps=30.0, source="test")
        },
        fingers={"right": plan_fingers},
        palm_poses={"right": target_p},
        palm_in_obj={"right": target_p},
        object_idx={"right": obj_idx},
        palm_free={"right": target_p},
        palm_target={"right": target_p},
        blend={"right": np.ones(12, dtype=np.float64)},
        contact={"right": np.ones(12, dtype=np.float64)},
        hand_spheres_palm={"right": np.zeros((12, 1, 4), dtype=np.float64)},
        object_parts_by_obj=[dummy_parts, dummy_parts],
        object_meshes_by_obj=[None, None],
        object_sdfs_by_obj=[],
    )
    stage = HandStage(
        robot,
        TwoStageHOIConfig(
            mode="kp",
            enable_bimanual=False,
            enable_refit=True,
            refit_mm=5.0,
            refit_sigma_frames=1.0,
        ),
    )
    merged, diag = stage.refit_and_merge(plan, model, q_frax, jq, robot.dof_names())
    assert diag["right_refit_frames"] == 1
    # Check Object A got refit on frame 5, while Object B frames [6:12] have EXACTLY zero bleed!
    dof_names = robot.dof_names()
    act_cols = [7 + dof_names.index(j) for j in spec_r.actuated_joints]
    assert np.max(np.abs(merged[5, act_cols])) > 0.1
    np.testing.assert_array_equal(merged[6:12, act_cols], 0.0)


# --------------------------------------------------------------------------- R2 P1-10: bimanual
@pytest.mark.skipif(not frax_available(), reason="JAX/FRAX not installed")
def test_stage3_bimanual_correction_runs_on_overlap_improves_gap_and_retains_contact(
    tmp_path: Path,
) -> None:
    """Overlapping hands run Stage 3 bimanual fixed-palm correction without error & retain pads."""
    robot = write_humanoid_with_hands_urdf(tmp_path, name="bi_overlap", coupled=True)
    specs = discover_robot_hands(robot)
    dhm_r = DexterousHandModel.from_robot_model(robot, specs["right"], cache_dir=tmp_path / "c")
    dhm_l = DexterousHandModel.from_robot_model(robot, specs["left"], cache_dir=tmp_path / "c")

    T = 4
    # Place palms facing each other along X so extended fingertips (local x ~ 0.14m) collide!
    p_r = np.broadcast_to(np.eye(4, dtype=np.float64), (T, 4, 4)).copy()
    p_l = np.broadcast_to(np.eye(4, dtype=np.float64), (T, 4, 4)).copy()
    p_r[:, :3, 3] = [0.0, 0.0, 0.8]
    p_l[:, :3, 3] = [0.26, 0.0, 0.805]
    p_l[:, :3, :3] = Rotation.from_euler("z", np.pi).as_matrix()

    rest_r = dhm_r.rest_keypoints()
    rest_l = dhm_l.rest_keypoints()
    kp_r = np.einsum("tij,kj->tki", p_r[:, :3, :3], rest_r) + p_r[:, None, :3, 3]
    kp_l = np.einsum("tij,kj->tki", p_l[:, :3, :3], rest_l) + p_l[:, None, :3, 3]

    f_zero_r = np.zeros((T, specs["right"].n_actuated), dtype=np.float64)
    f_zero_l = np.zeros((T, specs["left"].n_actuated), dtype=np.float64)
    q_r0 = _q_from_palms_and_fingers(p_r, f_zero_r)
    q_l0 = _q_from_palms_and_fingers(p_l, f_zero_l)
    gap_before = float(hand_gap_mm(dhm_r, q_r0, dhm_l, q_l0).min())
    assert gap_before < 0.0, f"test setup must start overlapping, got {gap_before:.2f} mm"

    # Build active pad contact anchor on right thumb tip so pad_active/pad_target_pts are exercised.
    thumb_tip_r = kp_r[:, 4:5, :].copy()
    anc_r = HandContactAnchors(
        region_names=("thumb_distal",),
        active=np.ones((T, 1), dtype=bool),
        points=thumb_tip_r,
        normals=np.tile(np.array([0.0, 0.0, -1.0]), (T, 1, 1)),
    )

    # First verify refit_fixed_palm accepts BOTH other_hand_capsules AND pad_active/pad_target_pts.
    ret_r = InteractionMeshRetargeter(dhm_r)
    ret_l = InteractionMeshRetargeter(dhm_l)
    mapped_r = map_anchors_to_pads(dhm_r, anc_r, ContactSolverSettings())
    from hhtools.retarget.dexterous.bimanual import other_hand_capsules

    obs_r = other_hand_capsules(dhm_r, q_r0, dhm_l, q_l0, margin_mm=4.0, overlap_split=0.5)
    f_refit = ret_r.refit_fixed_palm(
        kp_r,
        p_r,
        fps=30.0,
        other_hand_capsules=obs_r,
        init_fingers=f_zero_r[0],
        pad_active=mapped_r["active"] > 0.5,
        pad_target_pts=mapped_r["c"],
    )
    assert f_refit.shape == f_zero_r.shape
    assert np.all(np.isfinite(f_refit))

    # Now exercise Stage 3 refit_and_merge with overlapping achieved palms and assert
    # bimanual_stage3_corrected is True and gap strictly improves!
    from hhtools.retarget.dexterous.human_hand import HumanHandData
    from hhtools.retarget.frax_backend import hoi_two_stage as h2s

    plan = HandPlan(
        sides=("right", "left"),
        resolved_mode="kp",
        hand_specs={"right": specs["right"], "left": specs["left"]},
        hand_models={"right": dhm_r, "left": dhm_l},
        retargeters={"right": ret_r, "left": ret_l},
        human_hands={
            "right": HumanHandData(
                side="right", keypoints=kp_r, fps=30.0, source="test", anchors=anc_r
            ),
            "left": HumanHandData(side="left", keypoints=kp_l, fps=30.0, source="test"),
        },
        fingers={"right": f_zero_r, "left": f_zero_l},
        palm_poses={"right": p_r, "left": p_l},
        palm_in_obj={"right": p_r, "left": p_l},
        object_idx={"right": np.zeros(T, dtype=np.int64), "left": np.zeros(T, dtype=np.int64)},
        palm_free={"right": p_r, "left": p_l},
        palm_target={"right": p_r, "left": p_l},
        blend={"right": np.zeros(T, dtype=np.float64), "left": np.zeros(T, dtype=np.float64)},
        contact={"right": np.ones(T, dtype=np.float64), "left": np.ones(T, dtype=np.float64)},
        hand_spheres_palm={
            "right": np.zeros((T, 1, 4), dtype=np.float64),
            "left": np.zeros((T, 1, 4), dtype=np.float64),
        },
    )
    model = _frax_model_for(
        robot,
        FraxConfig.from_profile("emr", hand_retarget_mode="kp"),
        active_hand_sides=frozenset({"right", "left"}),
    )
    q_frax = np.tile(model.robot.default_configuration[None, :], (T, 1))
    jq = model.joint_q_from_frax_q(q_frax)
    stage = HandStage(
        robot,
        TwoStageHOIConfig(
            mode="kp",
            enable_bimanual=True,
            enable_refit=False,
            bimanual_margin_mm=4.0,
            bimanual_max_rounds=2,
        ),
    )

    orig_fn = h2s._achieved_palms_from_frax_q
    h2s._achieved_palms_from_frax_q = lambda *a, **kw: {"right": p_r, "left": p_l}
    try:
        merged, diag = stage.refit_and_merge(plan, model, q_frax, jq, robot.dof_names())
    finally:
        h2s._achieved_palms_from_frax_q = orig_fn

    assert merged.shape == jq.shape
    assert diag["bimanual_stage3_corrected"] is True
    assert float(diag["min_inter_hand_gap_mm"]) > gap_before + 0.5

    # R3 P2-2: verify the final active right-thumb pad stayed near its contact anchor (no drop)!
    import jax
    import jax.numpy as jnp

    dof_names = robot.dof_names()
    r_act_cols = [7 + dof_names.index(j) for j in specs["right"].actuated_joints]
    final_r_fingers = np.asarray(merged[:, r_act_cols], dtype=np.float64)
    q_r_fin = _q_from_palms_and_fingers(p_r, final_r_fingers)
    rot_xyzw = Rotation.from_rotvec(q_r_fin[:, 3:6]).as_quat()
    x_r_fin = np.concatenate([q_r_fin[:, :3], rot_xyzw[:, [3, 0, 1, 2]], q_r_fin[:, 6:]], axis=1)
    P_fin = np.asarray(
        jax.vmap(dhm_r.coupled.link_poses)(jnp.asarray(x_r_fin, dtype=jnp.float64)),
        dtype=np.float64,
    )
    thumb_pad_idx = int(np.flatnonzero(mapped_r["active"][0] > 0.5)[0])
    Tp = P_fin[:, dhm_r.pad_link_index[thumb_pad_idx]]
    pts_loc = dhm_r.geometry.pad_points[thumb_pad_idx][dhm_r.geometry.pad_valid[thumb_pad_idx]]
    pts_w = np.einsum("tij,sj->tsi", Tp[:, :3, :3], pts_loc) + Tp[:, None, :3, 3]
    anchor_c = mapped_r["c"][:, thumb_pad_idx : thumb_pad_idx + 1, :]
    pad_err_mm = np.linalg.norm(pts_w - anchor_c, axis=-1).min(axis=1) * 1000.0
    assert float(pad_err_mm.max()) < 15.0, f"active grasp pad drifted too far: {pad_err_mm}"


# --------------------------------------------------------------------------- R2 P1-18: memory
@pytest.mark.skipif(not frax_available(), reason="JAX/FRAX not installed")
def test_pad_target_pass_is_skipped_when_disabled_and_chunked_when_enabled(tmp_path: Path) -> None:
    """Pad-target SDF pass skips when polish/proj disabled and chunks <= 32,768 pts when enabled."""
    robot = write_dexterous_hand_urdf(tmp_path, name="mem_chunk", side="right", coupled=True)
    spec = discover_robot_hands(robot)["right"]
    dhm = DexterousHandModel.from_robot_model(robot, spec, cache_dir=tmp_path / "cache")

    max_batch = 0
    calls = 0

    class _CountingSdf:
        def signed_distance(self, pts: np.ndarray) -> np.ndarray:
            nonlocal max_batch, calls
            calls += 1
            max_batch = max(max_batch, int(pts.shape[0]))
            return np.full(pts.shape[0], 0.002, dtype=np.float64)

        def distance_and_normal(self, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            n = pts.shape[0]
            return np.full(n, 0.002, dtype=np.float64), np.tile(np.array([0.0, 0.0, 1.0]), (n, 1))

    T = 80
    q_seg = np.zeros((T, 6 + spec.n_actuated), dtype=np.float64)
    poses_seg = np.broadcast_to(np.eye(4, dtype=np.float64), (T, 4, 4)).copy()
    from hhtools.retarget.dexterous.human_hand import HumanHandData

    h_seg = HumanHandData(
        side="right",
        keypoints=np.tile(dhm.rest_keypoints()[None, :, :], (T, 1, 1)),
        fps=30.0,
        source="test",
    )
    pad_act, pad_tgt = _active_pad_targets_for_episode(
        dhm,
        q_seg,
        h_seg,
        ContactSolverSettings(),
        _CountingSdf(),
        poses_seg,
        np.full(T, FULL_TARGET, dtype=np.float64),
        reach_mm=10.0,
    )
    assert pad_act.shape == (T, len(dhm.pad_links))
    assert pad_tgt.shape == (T, len(dhm.pad_links), 3)
    assert calls >= 2, "80-frame episode should be chunked across multiple bounded SDF calls"
    assert max_batch <= 32_768, f"SDF batch exceeded 32,768 points: {max_batch}"

    # Zero active frames must short-circuit with zero SDF calls.
    calls = 0
    _active_pad_targets_for_episode(
        dhm,
        q_seg,
        h_seg,
        ContactSolverSettings(),
        _CountingSdf(),
        poses_seg,
        np.zeros(T, dtype=np.float64),
        reach_mm=10.0,
    )
    assert calls == 0

    # R3 P1-3: even 1 single frame with > 32,768 total pad samples MUST split into <= 32,768 calls!
    big_geom = dataclasses.replace(
        dhm.geometry,
        pad_points=np.zeros((16, 2049, 3), dtype=np.float64),
        pad_valid=np.ones((16, 2049), dtype=bool),
    )
    big_dhm = SimpleNamespace(
        pad_links=tuple(f"p{i}" for i in range(16)),
        pad_link_index=np.zeros(16, dtype=np.int64),
        geometry=big_geom,
        coupled=dhm.coupled,
    )
    calls = 0
    max_batch = 0
    _active_pad_targets_for_episode(
        big_dhm,  # type: ignore[arg-type]
        q_seg[:1],
        SimpleNamespace(anchors=None),  # type: ignore[arg-type]
        ContactSolverSettings(),
        _CountingSdf(),
        poses_seg[:1],
        np.array([FULL_TARGET], dtype=np.float64),
        reach_mm=10.0,
    )
    assert calls >= 2, "16x2049=32784 samples on 1 frame must split across >= 2 SDF calls"
    assert max_batch <= 32_768, f"single-frame SDF batch exceeded 32,768: {max_batch}"

    # Verify HandStage.solve skips _active_pad_targets_for_episode when polish & proj disabled.
    from hhtools.retarget.frax_backend import hoi_two_stage as h2s

    hum_robot = write_humanoid_with_hands_urdf(tmp_path, name="hb_mem", coupled=True)
    hum_motion = make_humanoid_with_hands_motion(num_frames=4, with_object=True)
    stage = HandStage(
        hum_robot,
        TwoStageHOIConfig(
            mode="kp",
            enable_surface_polish=False,
            enable_parts_projection=False,
            enable_bimanual=False,
        ),
    )
    pad_target_calls = 0
    orig_pad_fn = h2s._active_pad_targets_for_episode

    def _spy_pad_fn(*args, **kwargs):
        nonlocal pad_target_calls
        pad_target_calls += 1
        return orig_pad_fn(*args, **kwargs)

    h2s._active_pad_targets_for_episode = _spy_pad_fn
    try:
        plan = stage.solve(hum_motion)
    finally:
        h2s._active_pad_targets_for_episode = orig_pad_fn
    assert plan is not None
    assert pad_target_calls == 0, "pad target pass must not run when polish and proj are disabled"

    model = _frax_model_for(
        hum_robot,
        FraxConfig.from_profile("emr", hand_retarget_mode="kp"),
        active_hand_sides=frozenset(plan.sides),
    )
    _, extra_con, _, extra_fr = make_two_stage_body_terms(
        model, plan, fps=30.0, config=stage.config
    )
    hb = next(c for c in extra_con if hasattr(c, "gap_per_frame"))
    # Tile to 150 frames (> 64-frame chunk) and verify exact per-pair (T, HS*B) + (T, 1) margin!
    q_big = np.tile(model.robot.default_configuration[None, :], (150, 1))
    hc_big = np.repeat(extra_fr["hand_sph_c"][:1], 150, axis=0)
    hr_big = np.repeat(extra_fr["hand_sph_r"][:1], 150, axis=0)
    gaps = hb.gap_per_frame(q_big, hc_big, hr_big)
    hs_n = int(hc_big.shape[1] * hc_big.shape[2])
    b_n = len(hb.b_frames)
    assert gaps.shape == (150, hs_n * b_n)
    assert np.all(np.isfinite(gaps))

    # R3 P1-3: _chunk_dims unconditionally caps temp diff tensor to <= 8 MiB even for 1000x1000!
    f_c, h_c, b_c = hb._chunk_dims(1000, 1000)
    assert f_c * h_c * b_c * 3 * 8 <= 8 * 1024 * 1024

    # R3 P1-1: pair-identity guard catches a new pair penetration even when both spheres already
    # have deeper pre-existing overlaps with OTHER partners!
    from hhtools.retarget.frax_backend.smoother import _worse_frame_mask

    # Construct 2 hand spheres & 2 body spheres via direct monkeypatch on _world_spheres_chunk:
    # Pre: (h0,b0)=-10mm, (h1,b1)=-10mm, (h0,b1)=+20mm, (h1,b0)=+20mm
    # Cur: (h0,b0)=-10mm, (h1,b1)=-10mm, (h0,b1)=-5mm (NEW PEN!), (h1,b0)=+20mm
    hb_tiny = type(hb)(
        model.robot,
        np.array([0], dtype=np.int32),
        np.array([0, 1], dtype=np.int32),
        np.zeros((2, 3), dtype=np.float64),
        np.array([0.05, 0.05], dtype=np.float64),
        4,
        1.0,
        0.0,
        1e5,
    )
    hc_2 = np.zeros((1, 1, 2, 3), dtype=np.float64)
    hr_2 = np.full((1, 1, 2), 0.05, dtype=np.float64)
    q_dummy_pre = np.zeros((1, 1), dtype=np.float64)
    q_dummy_cur = np.ones((1, 1), dtype=np.float64)

    def _fake_world(_fn, q_sl, _hc, _hr):
        # Sum of radii = 0.10 m.
        if float(q_sl[0, 0]) == 0.0:
            # Pre: h0-b0=-10mm and h1-b1=-10mm; h0-b1=+400mm.
            hw = np.array([[[0.0, 0.0, 0.0], [0.0, 0.5, 0.0]]])
            bw = np.array([[[0.09, 0.0, 0.0], [0.09, 0.5, 0.0]]])
        else:
            # Cur: move b1 close to h0 (0.095m away -> -5mm!), keep h0-b0=-10mm & h1-b1=-10mm!
            hw = np.array([[[0.0, 0.0, 0.0], [0.095, 0.09, 0.0]]])
            bw = np.array([[[0.09, 0.0, 0.0], [0.095, 0.0, 0.0]]])
        return hw, np.array([[0.05, 0.05]]), bw

    hb_tiny._world_spheres_chunk = _fake_world
    g_pre = hb_tiny.gap_per_frame(q_dummy_pre, hc_2, hr_2)
    g_cur = hb_tiny.gap_per_frame(q_dummy_cur, hc_2, hr_2)
    assert bool(_worse_frame_mask(g_pre, g_cur, 1e-4)[0]) is True
    m_pre = hb_tiny.pair_violation_margin_per_frame(q_dummy_pre, q_dummy_pre, hc_2, hr_2)
    m_cur = hb_tiny.pair_violation_margin_per_frame(q_dummy_pre, q_dummy_cur, hc_2, hr_2)
    assert m_pre.shape == (1, 1) and m_cur.shape == (1, 1)
    assert bool(_worse_frame_mask(m_pre, m_cur, 1e-4)[0]) is True


# --------------------------------------------------------------------------- R2 P2-2: helper
@pytest.mark.skipif(not frax_available(), reason="JAX/FRAX not installed")
def test_align_keypoints_to_achieved_palms_helper_succeeds(tmp_path: Path) -> None:
    """_align_keypoints_to_achieved_palms passes required HumanHandData.source cleanly."""
    robot = write_dexterous_hand_urdf(tmp_path, name="align_hlp", side="right", coupled=True)
    dhm = DexterousHandModel.from_robot_model(
        robot, discover_robot_hands(robot)["right"], cache_dir=tmp_path / "cache"
    )
    kp = np.tile(dhm.rest_keypoints()[None, :, :], (3, 1, 1))
    palms = np.broadcast_to(np.eye(4, dtype=np.float64), (3, 4, 4)).copy()
    palms[:, :3, 3] = [0.2, -0.1, 0.9]
    aligned = _align_keypoints_to_achieved_palms(kp, palms, dhm)
    assert aligned.shape == (3, 21, 3)
    assert np.all(np.isfinite(aligned))


# --------------------------------------------------------------------------- R5 P1-6: glTF symlink
def test_r5_hand_geometry_hash_tracks_symlink_parent_gltf_buffer(tmp_path: Path) -> None:
    """Editing the external .bin beside a symlinked .gltf invalidates the geometry cache hash."""
    import json

    from hhtools.retarget.dexterous.model import _hand_geometry_hash

    robot = write_dexterous_hand_urdf(tmp_path, name="sym_gltf", side="right", coupled=True)
    spec = discover_robot_hands(robot)["right"]

    real_dir = tmp_path / "real_meshes"
    link_dir = tmp_path / "link_meshes"
    real_dir.mkdir()
    link_dir.mkdir()

    real_gltf = real_dir / "palm.gltf"
    gltf_doc = {"asset": {"version": "2.0"}, "buffers": [{"uri": "buf.bin", "byteLength": 16}]}
    real_gltf.write_text(json.dumps(gltf_doc), encoding="utf-8")
    (real_dir / "buf.bin").write_bytes(b"\x01" * 16)
    link_gltf = link_dir / "palm.gltf"
    link_gltf.symlink_to(real_gltf)
    link_buf = link_dir / "buf.bin"
    link_buf.write_bytes(b"\x02" * 16)

    # Wire palm link mesh to the symlink pathname returned by _filename_handler.
    palm_link = spec.palm_link
    fake_geom = SimpleNamespace(
        origin=None,
        geometry=SimpleNamespace(mesh=SimpleNamespace(filename="palm.gltf", scale=None)),
    )
    fake_urdf = SimpleNamespace(
        _filename_handler=lambda fn: str(link_dir / fn),
        link_map={palm_link: SimpleNamespace(collisions=[fake_geom], visuals=[])},
    )
    fake_robot = SimpleNamespace(urdf=fake_urdf)

    h1 = _hand_geometry_hash(
        spec,
        robot_model=fake_robot,
        pad_samples=64,
        centerline_nodes=8,
        hull_samples=64,
        hull_planes=16,
    )
    # Editing link_dir/buf.bin (which trimesh.load(link_dir/palm.gltf) reads) MUST change hash!
    link_buf.write_bytes(b"\x09" * 16)
    h2 = _hand_geometry_hash(
        spec,
        robot_model=fake_robot,
        pad_samples=64,
        centerline_nodes=8,
        hull_samples=64,
        hull_planes=16,
    )
    assert h1 != h2, "hand geometry cache hash failed to track buffer beside symlinked .gltf"


# --------------------------------------------------------------------------- R6 P1-3: symlink/.. URI
def test_r6_hand_geometry_hash_matches_trimesh_symlink_dotdot_buffer(tmp_path: Path) -> None:
    """Buffer URI 'sublink/../buf.bin' hashes the OS-traversed file that trimesh actually reads."""
    import json

    from hhtools.retarget.dexterous.model import _hand_geometry_hash

    robot = write_dexterous_hand_urdf(tmp_path, name="sym_dotdot", side="right", coupled=True)
    spec = discover_robot_hands(robot)["right"]

    tgt_parent = tmp_path / "tgt_parent"
    tgt_sub = tgt_parent / "sub"
    tgt_sub.mkdir(parents=True)
    tgt_buf = tgt_parent / "buf.bin"
    tgt_buf.write_bytes(b"\x01" * 16)

    mesh_dir = tmp_path / "mesh_dir"
    mesh_dir.mkdir()
    (mesh_dir / "sublink").symlink_to(tgt_sub, target_is_directory=True)
    lexical_buf = mesh_dir / "buf.bin"
    lexical_buf.write_bytes(b"\xaa" * 16)

    gltf_p = mesh_dir / "palm.gltf"
    gltf_p.write_text(
        json.dumps(
            {
                "asset": {"version": "2.0"},
                "buffers": [{"uri": "sublink/../buf.bin", "byteLength": 16}],
            }
        ),
        encoding="utf-8",
    )

    palm_link = spec.palm_link
    fake_geom = SimpleNamespace(
        origin=None,
        geometry=SimpleNamespace(mesh=SimpleNamespace(filename="palm.gltf", scale=None)),
    )
    fake_urdf = SimpleNamespace(
        _filename_handler=lambda fn: str(mesh_dir / fn),
        link_map={palm_link: SimpleNamespace(collisions=[fake_geom], visuals=[])},
    )
    fake_robot = SimpleNamespace(urdf=fake_urdf)

    h1 = _hand_geometry_hash(spec, robot_model=fake_robot)
    # Editing the lexical abspath target (mesh_dir/buf.bin, NOT read by trimesh) keeps hash same.
    lexical_buf.write_bytes(b"\xbb" * 16)
    h_lex = _hand_geometry_hash(spec, robot_model=fake_robot)
    assert h_lex == h1
    # Editing tgt_parent/buf.bin (what trimesh FilePathResolver actually loads) MUST change hash!
    tgt_buf.write_bytes(b"\x09" * 16)
    h2 = _hand_geometry_hash(spec, robot_model=fake_robot)
    assert h2 != h1
