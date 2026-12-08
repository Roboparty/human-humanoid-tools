"""Unit tests for open-container cavity_fill and hand_free_solid (Phase 3)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh

from hhtools.core.scene import SceneObject
from hhtools.retarget.frax_backend.cavity import (
    cavity_fill_mesh,
    detect_open_cavity_voxels,
    hand_free_solid,
)


def _open_cup_mesh(
    *,
    outer_r: float = 0.055,
    wall: float = 0.005,
    height: float = 0.11,
    sections: int = 32,
) -> trimesh.Trimesh:
    """Thin-walled open-top cylindrical cup centered around the origin."""
    inner_r = outer_r - wall
    z_bot = -0.5 * height
    z_top = 0.5 * height
    z_in = z_bot + wall
    angles = np.linspace(0.0, 2.0 * np.pi, sections, endpoint=False)
    ca, sa = np.cos(angles), np.sin(angles)

    # Four rings: 0=outer_bot, 1=outer_top, 2=inner_top, 3=inner_bot + 2 centers
    r0 = np.column_stack([outer_r * ca, outer_r * sa, np.full(sections, z_bot)])
    r1 = np.column_stack([outer_r * ca, outer_r * sa, np.full(sections, z_top)])
    r2 = np.column_stack([inner_r * ca, inner_r * sa, np.full(sections, z_top)])
    r3 = np.column_stack([inner_r * ca, inner_r * sa, np.full(sections, z_in)])
    c_bot = np.array([[0.0, 0.0, z_bot]])
    c_in = np.array([[0.0, 0.0, z_in]])
    verts = np.vstack([r0, r1, r2, r3, c_bot, c_in])
    idx_c_bot = 4 * sections
    idx_c_in = 4 * sections + 1

    faces: list[tuple[int, int, int]] = []
    for i in range(sections):
        j = (i + 1) % sections
        # Outer wall
        faces.append((i, j, sections + j))
        faces.append((i, sections + j, sections + i))
        # Rim annulus
        faces.append((sections + i, sections + j, 2 * sections + j))
        faces.append((sections + i, 2 * sections + j, 2 * sections + i))
        # Inner wall
        faces.append((2 * sections + i, 2 * sections + j, 3 * sections + j))
        faces.append((2 * sections + i, 3 * sections + j, 3 * sections + i))
        # Outer bottom cap
        faces.append((idx_c_bot, j, i))
        # Inner floor cap
        faces.append((idx_c_in, 3 * sections + i, 3 * sections + j))

    mesh = trimesh.Trimesh(vertices=verts, faces=np.asarray(faces, dtype=np.int64), process=True)
    trimesh.repair.fix_normals(mesh)
    return mesh


def _mug_with_handle_mesh() -> trimesh.Trimesh:
    """Open cup with a closed D-shaped handle loop along +X (open through +-Y)."""
    cup = _open_cup_mesh(outer_r=0.055, wall=0.005, height=0.12)
    # Build handle out of 3 thin boxes: top bar, bottom bar, vertical outer bar on +X.
    # Hole center sits at x ~ 0.075, y = 0, z = 0 with +-Y completely unobstructed.
    top_bar = trimesh.creation.box(extents=(0.045, 0.014, 0.010))
    top_bar.apply_translation([0.072, 0.0, 0.032])
    bot_bar = trimesh.creation.box(extents=(0.045, 0.014, 0.010))
    bot_bar.apply_translation([0.072, 0.0, -0.032])
    out_bar = trimesh.creation.box(extents=(0.012, 0.014, 0.074))
    out_bar.apply_translation([0.092, 0.0, 0.0])
    return trimesh.util.concatenate([cup, top_bar, bot_bar, out_bar])


def _armchair_mesh() -> trimesh.Trimesh:
    """Chair with seat, backrest, and two armrests (4 blocked axial rays, NOT a cup)."""
    seat = trimesh.creation.box(extents=(0.45, 0.45, 0.05))
    seat.apply_translation([0.0, 0.0, 0.0])
    back = trimesh.creation.box(extents=(0.05, 0.45, 0.50))
    back.apply_translation([-0.20, 0.0, 0.25])
    arm_l = trimesh.creation.box(extents=(0.45, 0.05, 0.22))
    arm_l.apply_translation([0.0, 0.20, 0.11])
    arm_r = trimesh.creation.box(extents=(0.45, 0.05, 0.22))
    arm_r.apply_translation([0.0, -0.20, 0.11])
    return trimesh.util.concatenate([seat, back, arm_l, arm_r])


def _thick_block_with_small_dent() -> trimesh.Trimesh:
    """Thick solid block with a small shallow top pocket (cavity_ratio << 1.0)."""
    base = trimesh.creation.box(extents=(0.20, 0.20, 0.16))
    base.apply_translation([0.0, 0.0, -0.02])
    # Four thick rim blocks around a tiny 4x4x3 cm top dent
    r1 = trimesh.creation.box(extents=(0.20, 0.08, 0.04))
    r1.apply_translation([0.0, 0.06, 0.08])
    r2 = trimesh.creation.box(extents=(0.20, 0.08, 0.04))
    r2.apply_translation([0.0, -0.06, 0.08])
    r3 = trimesh.creation.box(extents=(0.08, 0.04, 0.04))
    r3.apply_translation([0.06, 0.0, 0.08])
    r4 = trimesh.creation.box(extents=(0.08, 0.04, 0.04))
    r4.apply_translation([-0.06, 0.0, 0.08])
    return trimesh.util.concatenate([base, r1, r2, r3, r4])


def _voxel_at(res, point: tuple[float, float, float]) -> tuple[int, int, int]:
    idx = np.round((np.asarray(point, dtype=np.float64) - res.origin) / res.voxel).astype(int)
    return int(idx[0]), int(idx[1]), int(idx[2])


def test_cavity_module_has_zero_heavy_top_level_imports() -> None:
    code = (
        "import sys; import hhtools.retarget.frax_backend.cavity; "
        "heavy = {'jax', 'frax', 'mujoco', 'torch', 'coacd'}; "
        "loaded = sorted(heavy.intersection(sys.modules)); "
        "assert not loaded, loaded"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_detect_open_cavity_preserves_through_hole_and_armchair() -> None:
    # Hollow tube open on both +z and -z: 2-ray pass-through -> 0 cavity voxels.
    tube = np.zeros((11, 11, 11), dtype=bool)
    tube[2:9, 2:9, 2:9] = True
    tube[4:7, 4:7, 2:9] = False
    assert not detect_open_cavity_voxels(tube).any()

    # Cap the bottom (-z) -> open-top cup -> interior (4:7, 4:7, 3:9) filled.
    cup = tube.copy()
    cup[2:9, 2:9, 2] = True
    cav = detect_open_cavity_voxels(cup)
    assert cav[5, 5, 5]
    assert not cav[0, 0, 0]
    assert not (cav & cup).any()


def test_mug_with_handle_fills_cup_but_preserves_handle_hole(tmp_path: Path) -> None:
    mug = _mug_with_handle_mesh()
    res = cavity_fill_mesh(
        np.asarray(mug.vertices),
        np.asarray(mug.faces),
        voxel=0.004,
        pad=0.04,
        cache_dir=tmp_path / "cache",
    )
    assert res.applied is True
    assert res.cavity_ratio >= 1.0

    # Center of cup interior is filled; center of handle loop (x=0.072, y=0, z=0) stays open!
    ic, jc, kc = _voxel_at(res, (0.0, 0.0, 0.0))
    assert res.cavity_mask[ic, jc, kc]
    assert res.filled_solid[ic, jc, kc]
    ih, jh, kh = _voxel_at(res, (0.072, 0.0, 0.0))
    assert not res.raw_solid[ih, jh, kh]
    assert not res.cavity_mask[ih, jh, kh]
    assert not res.filled_solid[ih, jh, kh]

    # Cache hit returns identical geometry on second call.
    npz_files = list((tmp_path / "cache").glob("*.npz"))
    json_files = list((tmp_path / "cache").glob("*.json"))
    assert len(npz_files) == 1 and len(json_files) == 1
    res2 = cavity_fill_mesh(
        np.asarray(mug.vertices),
        np.asarray(mug.faces),
        voxel=0.004,
        pad=0.04,
        cache_dir=tmp_path / "cache",
    )
    assert res2.content_hash == res.content_hash
    assert np.array_equal(res2.filled_solid, res.filled_solid)


def test_cavity_ratio_gate_skips_solid_box_armchair_and_dented_block(tmp_path: Path) -> None:
    box = trimesh.creation.box(extents=(0.25, 0.20, 0.15))
    r_box = cavity_fill_mesh(
        np.asarray(box.vertices), np.asarray(box.faces), voxel=0.006, use_cache=False
    )
    assert r_box.applied is False
    assert r_box.cavity_ratio == 0.0

    chair = _armchair_mesh()
    r_chair = cavity_fill_mesh(
        np.asarray(chair.vertices), np.asarray(chair.faces), voxel=0.01, use_cache=False
    )
    assert r_chair.applied is False
    assert r_chair.cavity_ratio < 0.1

    dent = _thick_block_with_small_dent()
    r_dent = cavity_fill_mesh(
        np.asarray(dent.vertices), np.asarray(dent.faces), voxel=0.005, use_cache=False
    )
    assert r_dent.cavity_ratio > 0.0
    assert r_dent.cavity_ratio < 1.0
    assert r_dent.applied is False


def test_hand_free_solid_carves_pocket_without_touching_walls() -> None:
    cup = _open_cup_mesh(outer_r=0.06, wall=0.006, height=0.12)
    cf = cavity_fill_mesh(
        np.asarray(cup.vertices), np.asarray(cup.faces), voxel=0.004, pad=0.04, use_cache=False
    )
    assert cf.applied is True

    # Source hand reaches down into the top half of the cup interior (near rim & center).
    hand_pts = np.array([[0.0, 0.0, 0.035], [0.0, 0.0, 0.020], [0.0, 0.0, 0.010]])
    carved = hand_free_solid(cf, hand_pts, hand_clearance=0.022)
    assert carved.pocket_carved_voxels > 0
    # Physical wall voxels are NEVER carved.
    assert np.array_equal(carved.filled_solid & carved.raw_solid, carved.raw_solid)
    # Pocket at (0, 0, 0.025) is free space; deeper bottom at (0, 0, -0.035) stays solid.
    ip, jp, kp = _voxel_at(carved, (0.0, 0.0, 0.025))
    assert not carved.filled_solid[ip, jp, kp]
    ib, jb, kb = _voxel_at(carved, (0.0, 0.0, -0.035))
    assert carved.filled_solid[ib, jb, kb]


def test_build_object_sdf_with_cavity_fill_and_hand_pocket(tmp_path: Path) -> None:
    pytest.importorskip("frax")
    from hhtools.retarget.frax_backend.objects import build_object_sdf

    mug = _mug_with_handle_mesh()
    obj_path = tmp_path / "mug.obj"
    mug.export(obj_path)
    obj = SceneObject(
        name="mug",
        positions=np.zeros((2, 3), dtype=np.float32),
        quaternions=np.tile([0.0, 0.0, 0.0, 1.0], (2, 1)).astype(np.float32),
        extents=np.asarray(mug.extents, dtype=np.float32),
        mesh_path=str(obj_path),
        scale=1.0,
    )
    # Note: build_object_sdf centers mesh vertices on their mean!
    raw_mean = np.asarray(mug.vertices, dtype=np.float64).mean(axis=0)
    cup_center = np.array([0.0, 0.0, 0.0]) - raw_mean
    handle_hole = np.array([0.072, 0.0, 0.0]) - raw_mean
    outside_pt = np.array([-0.09, 0.0, 0.0]) - raw_mean

    sdf_legacy = build_object_sdf(obj, 1.0, dx=0.008, pad=0.06, voxel=0.004, cavity_fill=False)
    assert sdf_legacy.cavity_applied is False
    # Without cavity_fill, hollow cup center has positive signed distance (hollow!).
    assert float(sdf_legacy.signed_distance(cup_center)) > 0.01

    sdf_filled = build_object_sdf(
        obj,
        1.0,
        dx=0.008,
        pad=0.06,
        voxel=0.004,
        cavity_fill=True,
        cavity_cache_dir=tmp_path / "cav_cache",
    )
    assert sdf_filled.cavity_applied is True
    assert sdf_filled.cavity_ratio >= 1.0
    # Filled cup center is solid (< -0.01 m); handle hole and outside stay positive.
    assert float(sdf_filled.signed_distance(cup_center)) < -0.01
    assert float(sdf_filled.signed_distance(handle_hole)) > 0.003
    assert float(sdf_filled.signed_distance(outside_pt)) > 0.02

    # With hand reaching into cup top, grasp pocket becomes positive free space!
    pocket_pt = np.array([0.0, 0.0, 0.030]) - raw_mean
    sdf_pocket = build_object_sdf(
        obj,
        1.0,
        dx=0.008,
        pad=0.06,
        voxel=0.004,
        cavity_fill=True,
        hand_local_points=pocket_pt[None, :],
        hand_clearance=0.025,
        cavity_cache_dir=tmp_path / "cav_cache",
    )
    assert sdf_pocket.pocket_carved_voxels > 0
    assert float(sdf_pocket.signed_distance(pocket_pt)) > 0.005


def test_solid_mask_bypasses_trimesh_default_contains_ray_pyembree_bug(monkeypatch) -> None:
    """_solid_mask must use exact ray_triangle containment rather than mesh.contains."""
    from hhtools.retarget.frax_backend.objects import _solid_mask

    mug = _mug_with_handle_mesh()
    raw_mean = np.asarray(mug.vertices, dtype=np.float64).mean(axis=0)
    mesh = trimesh.Trimesh(vertices=mug.vertices - raw_mean, faces=mug.faces, process=True)
    cup_center = np.array([[0.0, 0.0, 0.0]]) - raw_mean
    wall_pt = np.array([[0.0525, 0.0, 0.0]]) - raw_mean

    def _poison_contains(self, points):
        raise AssertionError("Trimesh.contains must not be called by _solid_mask")

    monkeypatch.setattr(trimesh.Trimesh, "contains", _poison_contains)
    mask = _solid_mask(mesh, np.vstack([cup_center, wall_pt]))
    assert mask.tolist() == [False, True]


def test_rotated_open_ended_tube_is_never_filled(tmp_path: Path) -> None:
    """An open-ended hollow tube rotated 45° or at arbitrary Euler angles stays hollow."""
    from scipy.spatial.transform import Rotation

    outer_r, wall, height, sections = 0.055, 0.006, 0.14, 32
    inner_r = outer_r - wall
    z_bot, z_top = -0.5 * height, 0.5 * height
    angles = np.linspace(0.0, 2.0 * np.pi, sections, endpoint=False)
    ca, sa = np.cos(angles), np.sin(angles)
    r0 = np.column_stack([outer_r * ca, outer_r * sa, np.full(sections, z_bot)])
    r1 = np.column_stack([outer_r * ca, outer_r * sa, np.full(sections, z_top)])
    r2 = np.column_stack([inner_r * ca, inner_r * sa, np.full(sections, z_top)])
    r3 = np.column_stack([inner_r * ca, inner_r * sa, np.full(sections, z_bot)])
    verts = np.vstack([r0, r1, r2, r3])
    faces = []
    for i in range(sections):
        j = (i + 1) % sections
        faces.extend(
            [
                (i, j, sections + j),
                (i, sections + j, sections + i),
                (sections + i, sections + j, 2 * sections + j),
                (sections + i, 2 * sections + j, 2 * sections + i),
                (2 * sections + i, 2 * sections + j, 3 * sections + j),
                (2 * sections + i, 3 * sections + j, 3 * sections + i),
                (3 * sections + i, 3 * sections + j, j),
                (3 * sections + i, j, i),
            ]
        )
    tube = trimesh.Trimesh(vertices=verts, faces=np.asarray(faces, dtype=np.int64), process=True)
    trimesh.repair.fix_normals(tube)

    for euler_deg in ((0.0, 0.0, 0.0), (45.0, 0.0, 0.0), (35.0, 40.0, 25.0)):
        rot = Rotation.from_euler("xyz", euler_deg, degrees=True).as_matrix()
        v_rot = np.asarray(tube.vertices, dtype=np.float64) @ rot.T
        res = cavity_fill_mesh(
            v_rot,
            np.asarray(tube.faces, dtype=np.int64),
            voxel=0.004,
            use_cache=False,
        )
        assert res.applied is False, f"open tube at {euler_deg} deg must not be filled"
        assert res.cavity_ratio < 0.05
        # Verify the tube's center bore stays open air.
        ci, cj, ck = np.round((np.zeros(3) - res.origin) / res.voxel).astype(int)
        assert not res.filled_solid[ci, cj, ck]

    # A closed-bottom cup rotated 45 deg still has strictly 1 mouth and IS filled.
    cup = _open_cup_mesh()
    rot45 = Rotation.from_euler("x", 45.0, degrees=True).as_matrix()
    res_cup = cavity_fill_mesh(
        np.asarray(cup.vertices, dtype=np.float64) @ rot45.T,
        np.asarray(cup.faces, dtype=np.int64),
        voxel=0.004,
        use_cache=False,
    )
    assert res_cup.applied is True and res_cup.cavity_ratio >= 1.0


def test_sdf_hand_points_digest_preserves_full_precision() -> None:
    pytest.importorskip("frax")
    from hhtools.retarget.frax_backend.objects import _hand_points_digest

    p1 = np.array([[0.010000, 0.0, 0.0]], dtype=np.float64)
    p2 = np.array([[0.010002, 0.0, 0.0]], dtype=np.float64)
    assert _hand_points_digest(p1) != _hand_points_digest(p2)


def test_tapered_tilted_open_tube_is_never_filled_while_closed_tapered_cup_fills() -> None:
    """A 140 mm open tapered tube tilted 15° or 45° stays hollow at default 4 mm pitch."""
    from scipy.spatial.transform import Rotation

    def _make_tapered_cone(
        r0_in: float, r1_in: float, height: float, wall: float, tilt_deg: float, closed_bottom: bool
    ) -> tuple[np.ndarray, np.ndarray]:
        n_seg = 64
        ang = np.linspace(0.0, 2.0 * np.pi, n_seg, endpoint=False)
        ca, sa = np.cos(ang), np.sin(ang)

        def ring(r: float, z: float) -> np.ndarray:
            return np.column_stack([r * ca, r * sa, np.full(n_seg, z)])

        verts = [
            ring(r0_in, -0.5 * height),
            ring(r1_in, 0.5 * height),
            ring(r0_in + wall, -0.5 * height),
            ring(r1_in + wall, 0.5 * height),
        ]
        faces = []
        for a0, b0, flip in (
            (0, n_seg, True),
            (2 * n_seg, 3 * n_seg, False),
            (n_seg, 3 * n_seg, True),
        ):
            for i in range(n_seg):
                j = (i + 1) % n_seg
                if flip:
                    faces.append((a0 + i, b0 + j, a0 + j))
                    faces.append((a0 + i, b0 + i, b0 + j))
                else:
                    faces.append((a0 + i, a0 + j, b0 + j))
                    faces.append((a0 + i, b0 + j, b0 + i))
        if closed_bottom:
            c_in = 4 * n_seg
            c_out = c_in + 1
            verts_arr = np.vstack(
                [*verts, np.array([[0.0, 0.0, -0.5 * height + wall], [0.0, 0.0, -0.5 * height]])]
            )
            for i in range(n_seg):
                j = (i + 1) % n_seg
                faces.append((c_in, i, j))
                faces.append((c_out, 2 * n_seg + j, 2 * n_seg + i))
        else:
            verts_arr = np.vstack(verts)
            for i in range(n_seg):
                j = (i + 1) % n_seg
                faces.append((i, j, 2 * n_seg + j))
                faces.append((i, 2 * n_seg + j, 2 * n_seg + i))
        R = Rotation.from_euler("x", tilt_deg, degrees=True).as_matrix()
        return verts_arr @ R.T, np.asarray(faces, dtype=np.int64)

    for tilt_deg in (0.0, 15.0, 45.0, 90.0):
        v_tube, f_tube = _make_tapered_cone(0.014, 0.055, 0.140, 0.004, tilt_deg, False)
        res_tube = cavity_fill_mesh(v_tube, f_tube, voxel=0.004, use_cache=False)
        assert res_tube.applied is False
        assert res_tube.cavity_ratio < 0.15
        ci, cj, ck = _voxel_at(res_tube, (0.0, 0.0, 0.0))
        assert not res_tube.filled_solid[ci, cj, ck]

    for cup_tilt in (15.0, 45.0):
        v_cup, f_cup = _make_tapered_cone(0.014, 0.055, 0.140, 0.004, cup_tilt, True)
        res_cup = cavity_fill_mesh(v_cup, f_cup, voxel=0.004, use_cache=False)
        assert res_cup.applied is True
        assert res_cup.cavity_ratio >= 1.0
        ci, cj, ck = _voxel_at(res_cup, (0.0, 0.0, 0.0))
        assert res_cup.filled_solid[ci, cj, ck]


def test_open_crate_with_arch_handle_still_fills_upright_and_tilted() -> None:
    """A mouth-bridging arch handle (low or tall, upright or 30° tilted) must NOT suppress fill."""
    from scipy.spatial.transform import Rotation

    def _make_crate(arch_h: float, tilt_deg: float) -> trimesh.Trimesh:
        s, h, w, bar_r = 0.12, 0.10, 0.003, 0.003
        tmat = trimesh.transformations.translation_matrix
        parts = [
            trimesh.creation.box([s, s, w], transform=tmat([0, 0, -h / 2 + w / 2])),
            trimesh.creation.box([w, s, h], transform=tmat([-s / 2 + w / 2, 0, 0])),
            trimesh.creation.box([w, s, h], transform=tmat([s / 2 - w / 2, 0, 0])),
            trimesh.creation.box([s, w, h], transform=tmat([0, -s / 2 + w / 2, 0])),
            trimesh.creation.box([s, w, h], transform=tmat([0, s / 2 - w / 2, 0])),
            trimesh.creation.box(
                [2 * bar_r, 2 * bar_r, arch_h],
                transform=tmat([-s / 2 + w / 2, 0, h / 2 + arch_h / 2]),
            ),
            trimesh.creation.box(
                [2 * bar_r, 2 * bar_r, arch_h],
                transform=tmat([s / 2 - w / 2, 0, h / 2 + arch_h / 2]),
            ),
            trimesh.creation.box([s, 2 * bar_r, 2 * bar_r], transform=tmat([0, 0, h / 2 + arch_h])),
        ]
        mesh = trimesh.util.concatenate(parts)
        if abs(tilt_deg) > 1e-6:
            R = Rotation.from_euler("x", tilt_deg, degrees=True).as_matrix()
            mesh = trimesh.Trimesh(
                vertices=np.asarray(mesh.vertices, dtype=np.float64) @ R.T,
                faces=np.asarray(mesh.faces, dtype=np.int64),
                process=False,
            )
        return mesh

    for arch_h, tilt_deg in ((0.006, 0.0), (0.040, 0.0), (0.006, 30.0), (0.040, 30.0)):
        crate = _make_crate(arch_h, tilt_deg)
        res = cavity_fill_mesh(
            np.asarray(crate.vertices, dtype=np.float64),
            np.asarray(crate.faces, dtype=np.int64),
            voxel=0.004,
            use_cache=False,
        )
        assert res.applied is True, f"crate (arch_h={arch_h}, tilt={tilt_deg}) must fill"
        assert res.cavity_ratio >= 1.5
        R_tilt = Rotation.from_euler("x", tilt_deg, degrees=True).as_matrix()
        for local_pt in ((0.0, 0.0, 0.0), (0.0, 0.0, 0.025)):
            wp = R_tilt @ np.asarray(local_pt, dtype=np.float64)
            ci, cj, ck = _voxel_at(res, tuple(wp))
            assert res.filled_solid[ci, cj, ck]
        if arch_h >= 0.03 and tilt_deg == 0.0:
            # Air directly beneath the tall handle arch stays open for grasping.
            hi, hj, hk = _voxel_at(res, (0.0, 0.0, 0.07))
            assert not res.filled_solid[hi, hj, hk]


def test_u_shaped_tube_with_two_upward_openings_is_never_filled() -> None:
    """A U-shaped open tube with two co-directional upward openings must stay completely open."""
    r_in, wall, bend_r, leg_h, n_u, n_circ = 0.032, 0.004, 0.055, 0.09, 32, 24
    r_out = r_in + wall
    pts_c, tangs = [], []
    for z in np.linspace(leg_h, 0.0, 10, endpoint=False):
        pts_c.append([-bend_r, 0.0, z])
        tangs.append([0.0, 0.0, -1.0])
    for th in np.linspace(np.pi, 2.0 * np.pi, n_u, endpoint=False):
        pts_c.append([bend_r * np.cos(th), 0.0, bend_r * np.sin(th)])
        tangs.append([-np.sin(th), 0.0, np.cos(th)])
    for z in np.linspace(0.0, leg_h, 11):
        pts_c.append([bend_r, 0.0, z])
        tangs.append([0.0, 0.0, 1.0])
    pts_c_arr = np.asarray(pts_c, dtype=np.float64)
    tangs_arr = np.asarray(tangs, dtype=np.float64)
    tangs_arr /= np.linalg.norm(tangs_arr, axis=1, keepdims=True)
    phi = np.linspace(0.0, 2.0 * np.pi, n_circ, endpoint=False)
    n_r = len(pts_c_arr)
    in_rings, out_rings = [], []
    for c, t in zip(pts_c_arr, tangs_arr, strict=True):
        b1 = np.array([0.0, 1.0, 0.0])
        b2 = np.cross(t, b1)
        b2 /= np.linalg.norm(b2)
        ring_dir = np.cos(phi)[:, None] * b1 + np.sin(phi)[:, None] * b2
        in_rings.append(c + r_in * ring_dir)
        out_rings.append(c + r_out * ring_dir)
    verts = np.vstack([*in_rings, *out_rings])
    faces = []
    for k in range(n_r - 1):
        for i in range(n_circ):
            j = (i + 1) % n_circ
            a0, a1 = k * n_circ, (k + 1) * n_circ
            b0, b1 = (n_r + k) * n_circ, (n_r + k + 1) * n_circ
            faces.extend(
                [
                    (a0 + i, a1 + j, a0 + j),
                    (a0 + i, a1 + i, a1 + j),
                    (b0 + i, b0 + j, b1 + j),
                    (b0 + i, b1 + j, b1 + i),
                ]
            )
    for k, flip in ((0, False), (n_r - 1, True)):
        a0, b0 = k * n_circ, (n_r + k) * n_circ
        for i in range(n_circ):
            j = (i + 1) % n_circ
            if flip:
                faces.extend([(a0 + i, b0 + j, a0 + j), (a0 + i, b0 + i, b0 + j)])
            else:
                faces.extend([(a0 + i, a0 + j, b0 + j), (a0 + i, b0 + j, b0 + i)])

    res = cavity_fill_mesh(verts, np.asarray(faces, dtype=np.int64), voxel=0.004, use_cache=False)
    assert res.applied is False
    assert res.cavity_ratio == 0.0
    for probe in ((-bend_r, 0.0, 0.04), (0.0, 0.0, -bend_r), (bend_r, 0.0, 0.04)):
        pi, pj, pk = _voxel_at(res, probe)
        assert not res.filled_solid[pi, pj, pk]


def test_symmetric_open_tray_fills_centerline_when_tilted_30_deg() -> None:
    """A 160x160x84 mm open square tray (equal eigenvalues) fills all center probes at 30°."""
    from scipy.spatial.transform import Rotation

    s, h, w = 0.160, 0.084, 0.004
    tmat = trimesh.transformations.translation_matrix
    tray = trimesh.util.concatenate(
        [
            trimesh.creation.box([s, s, w], transform=tmat([0, 0, -h / 2 + w / 2])),
            trimesh.creation.box([w, s, h], transform=tmat([-s / 2 + w / 2, 0, 0])),
            trimesh.creation.box([w, s, h], transform=tmat([s / 2 - w / 2, 0, 0])),
            trimesh.creation.box([s, w, h], transform=tmat([0, -s / 2 + w / 2, 0])),
            trimesh.creation.box([s, w, h], transform=tmat([0, s / 2 - w / 2, 0])),
        ]
    )
    R30 = Rotation.from_euler("x", 30.0, degrees=True).as_matrix()
    verts_rot = np.asarray(tray.vertices, dtype=np.float64) @ R30.T
    res = cavity_fill_mesh(
        verts_rot, np.asarray(tray.faces, dtype=np.int64), voxel=0.004, use_cache=False
    )
    assert res.applied is True
    for z_loc in (-0.030, -0.015, 0.0, 0.015, 0.030):
        wp = R30 @ np.array([0.0, 0.0, z_loc])
        ci, cj, ck = _voxel_at(res, tuple(wp))
        assert res.filled_solid[ci, cj, ck], f"tray centerline z={z_loc} must stay filled at 30°"


def test_revolved_tapered_cup_near_three_way_eigenvalue_tie_stays_filled() -> None:
    """Revolved tapered cups whose normal eigenvalues nearly tie keep their symmetry axis."""
    from scipy.spatial.transform import Rotation

    R_tilt = Rotation.from_euler("xyz", [24.0, 17.0, 38.0], degrees=True).as_matrix()
    for rt, sections in ((0.090, 64), (0.093, 64), (0.0983, 64), (0.0999, 16)):
        profile = [
            [0.0, 0.0],
            [0.019, 0.0],
            [rt, 0.12],
            [rt - 0.003, 0.12],
            [0.016, 0.003],
            [0.0, 0.003],
        ]
        cup = trimesh.creation.revolve(profile, sections=sections)
        for rot in (np.eye(3), R_tilt):
            verts = np.asarray(cup.vertices, dtype=np.float64) @ rot.T
            res = cavity_fill_mesh(
                verts, np.asarray(cup.faces, dtype=np.int64), voxel=0.004, use_cache=False
            )
            assert res.applied is True, f"cup rt={rt} sec={sections} failed to apply"
            assert res.cavity_ratio > 2.0
            mid = _voxel_at(res, tuple(rot @ np.array([0.0, 0.0, 0.06])))
            assert res.filled_solid[mid[0], mid[1], mid[2]]
