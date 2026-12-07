"""Unit tests for plane-reduced convex parts and ConvexPartObjectConstraint (Phase 3)."""

from __future__ import annotations

import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import trimesh

from hhtools.retarget.frax_backend.convex_parts import (
    ConvexPartDecomposition,
    decompose_convex_parts,
    mark_internal_seam_planes,
    reduce_convex_hull_planes,
)


def test_convex_parts_module_has_zero_heavy_top_level_imports() -> None:
    code = (
        "import sys; import hhtools.retarget.frax_backend.convex_parts; "
        "heavy = {'jax', 'frax', 'mujoco', 'torch', 'coacd'}; "
        "loaded = sorted(heavy.intersection(sys.modules)); "
        "assert not loaded, loaded"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_plane_reduction_encloses_dense_sphere_conservatively() -> None:
    sphere = trimesh.creation.icosphere(subdivisions=3, radius=0.12)
    verts = np.asarray(sphere.vertices, dtype=np.float64)
    part = reduce_convex_hull_planes(verts, max_planes=32)
    assert part.num_planes <= 32
    assert part.num_planes >= 6
    # Strict conservative outer enclosure: every vertex lies inside all half-spaces.
    residuals = verts @ part.normals.T - part.offsets[None, :]
    assert float(residuals.max()) <= 1e-9
    # Normals are unit vectors.
    norms = np.linalg.norm(part.normals, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-12)


def test_supporting_distance_exact_on_box_face_edge_and_corner() -> None:
    decomp = decompose_convex_parts(None, box_half_extents=(0.5, 0.5, 0.5))
    assert decomp.source == "box"
    pts = np.array(
        [
            [1.0, 0.0, 0.0],  # face
            [1.0, 1.0, 0.0],  # edge
            [1.0, 1.0, 1.0],  # corner
            [0.2, 0.0, 0.0],  # inside nearest +x face
        ],
        dtype=np.float64,
    )
    d, n = decomp.signed_distance_and_normal(pts)
    assert d[0] == pytest.approx(0.5, abs=1e-12)
    assert np.allclose(n[0], [1.0, 0.0, 0.0], atol=1e-12)
    assert d[1] == pytest.approx(np.sqrt(0.5**2 + 0.5**2), abs=1e-12)
    assert np.allclose(n[1], [1.0 / np.sqrt(2), 1.0 / np.sqrt(2), 0.0], atol=1e-12)
    assert d[2] == pytest.approx(np.sqrt(3.0 * 0.5**2), abs=1e-12)
    assert np.allclose(n[2], np.full(3, 1.0 / np.sqrt(3.0)), atol=1e-12)
    assert d[3] == pytest.approx(-0.3, abs=1e-12)
    assert np.allclose(n[3], [1.0, 0.0, 0.0], atol=1e-12)


def test_internal_seam_planes_marked_and_never_chosen_as_inside_exit() -> None:
    # Two adjacent boxes meeting along x = 0: [-0.2, 0] and [0, 0.2] on y, z in [-0.1, 0.1].
    left_box = trimesh.creation.box(extents=(0.2, 0.2, 0.2))
    left_box.apply_translation([-0.1, 0.0, 0.0])
    right_box = trimesh.creation.box(extents=(0.2, 0.2, 0.2))
    right_box.apply_translation([0.1, 0.0, 0.0])

    vl = np.asarray(left_box.vertices, dtype=np.float64)
    vr = np.asarray(right_box.vertices, dtype=np.float64)
    pl = reduce_convex_hull_planes(vl, max_planes=32)
    pr = reduce_convex_hull_planes(vr, max_planes=32)
    marked, seam_count = mark_internal_seam_planes([pl, pr], [vl, vr])
    assert seam_count == 2
    assert int(marked[0].exterior_mask.sum()) == 5
    assert int(marked[1].exterior_mask.sum()) == 5

    decomp = ConvexPartDecomposition(
        parts=marked,
        source="coacd",
        max_planes_per_part=32,
        seam_planes_marked=seam_count,
    )
    # Point at (-0.005, 0.0, 0.06) is 5 mm from internal seam x=0, 40 mm from exterior +z face.
    # It MUST exit through +z (exterior), NOT through +x (seam into right_box)!
    pt_near_seam = np.array([[-0.005, 0.0, 0.06]], dtype=np.float64)
    d_in, n_in = decomp.signed_distance_and_normal(pt_near_seam)
    assert float(d_in[0]) == pytest.approx(-0.04, abs=1e-9)
    assert np.allclose(n_in[0], [0.0, 0.0, 1.0], atol=1e-9)

    # Exterior point above the union sees exact positive distance.
    pt_out = np.array([[0.0, 0.0, 0.15]], dtype=np.float64)
    d_out, n_out = decomp.signed_distance_and_normal(pt_out)
    assert float(d_out[0]) == pytest.approx(0.05, abs=1e-9)
    assert np.allclose(n_out[0], [0.0, 0.0, 1.0], atol=1e-9)


def test_decompose_fallback_mock_coacd_and_disk_cache(tmp_path: Path, monkeypatch) -> None:
    box_l = trimesh.creation.box(extents=(0.16, 0.12, 0.12))
    box_l.apply_translation([-0.08, 0.0, 0.0])
    box_r = trimesh.creation.box(extents=(0.16, 0.12, 0.12))
    box_r.apply_translation([0.08, 0.0, 0.0])
    merged = trimesh.util.concatenate([box_l, box_r])
    verts = np.asarray(merged.vertices, dtype=np.float64)
    faces = np.asarray(merged.faces, dtype=np.int64)

    # Without coacd -> graceful single_hull fallback + disk cache round-trip.
    decomp_fb = decompose_convex_parts(
        verts, faces, use_coacd=False, cache_dir=tmp_path / "c1", contact_tolerance=0.003
    )
    assert decomp_fb.source == "single_hull"
    assert len(decomp_fb.parts) == 1
    assert decomp_fb.contact_tolerance == pytest.approx(0.003)
    decomp_fb2 = decompose_convex_parts(
        verts, faces, use_coacd=False, cache_dir=tmp_path / "c1", contact_tolerance=0.003
    )
    assert decomp_fb2.content_hash == decomp_fb.content_hash
    assert np.allclose(decomp_fb2.parts[0].normals, decomp_fb.parts[0].normals)

    # Mocked coacd module -> multi-part decomposition with internal seams + cache hit.
    fake_coacd = types.SimpleNamespace(
        __version__="1.0.0-test",
        Mesh=lambda v, f: (v, f),
        run_coacd=lambda mesh, **_kw: [
            (np.asarray(box_l.vertices), np.asarray(box_l.faces)),
            (np.asarray(box_r.vertices), np.asarray(box_r.faces)),
        ],
    )
    monkeypatch.setitem(sys.modules, "coacd", fake_coacd)
    monkeypatch.setattr("hhtools.retarget.frax_backend.convex_parts.coacd_available", lambda: True)
    decomp_co = decompose_convex_parts(
        verts, faces, use_coacd=True, cache_dir=tmp_path / "c2", seed=7
    )
    assert decomp_co.source == "coacd"
    assert len(decomp_co.parts) == 2
    assert decomp_co.seam_planes_marked == 2


def test_jax_convex_part_constraint_matches_numpy_and_finite_diff(tmp_path: Path) -> None:
    pytest.importorskip("frax")
    import jax  # noqa: I001
    import jax.numpy as jnp
    from frax_toy_robot import write_toy_robot

    from hhtools.retarget.frax_backend.collision import collision_spec_for_robot
    from hhtools.retarget.frax_backend.model import build_frax_robot_model

    # Import objects first so configure_jax() runs before jax/jnp.
    from hhtools.retarget.frax_backend.objects import (
        ConvexPartObjectConstraint,
        convex_parts_distance_rows,
    )

    toy = write_toy_robot(tmp_path / "toy_cvx")
    model = build_frax_robot_model(toy, collision=collision_spec_for_robot(toy))
    decomp = decompose_convex_parts(None, box_half_extents=(0.15, 0.12, 0.10))
    ref_parts = decomp.as_ref()

    pos = np.array([0.35, 0.05, 0.85], dtype=np.float64)
    rot = np.eye(3, dtype=np.float64)
    rng = np.random.default_rng(42)
    pts = rng.uniform(-0.4, 0.4, size=(20, 3)) + pos

    d_np, n_np = decomp.signed_distance_and_normal((pts - pos) @ rot)
    d_jax, n_jax = convex_parts_distance_rows(ref_parts, pts, pos, rot)
    assert np.allclose(np.asarray(d_jax), d_np, atol=1e-12)
    assert np.allclose(np.asarray(n_jax), n_np @ rot.T, atol=1e-12)

    # Verify ConvexPartObjectConstraint Jacobian matches central finite differences via h(q).
    c = ConvexPartObjectConstraint(
        model.robot,
        index=0,
        max_rows=None,
        gain=10.0,
        margin=0.005,
        point_joints=[model.nv_floating],
        point_offsets=np.eye(4)[None],
        point_margin=0.004,
        contact_tolerance=0.002,
    )
    q = jnp.asarray(model.robot.default_configuration, dtype=jnp.float64)
    ref = {
        "object_parts_0": ref_parts,
        "object_pos": jnp.asarray(pos[None, :], dtype=jnp.float64),
        "object_rot": jnp.asarray(rot[None, :, :], dtype=jnp.float64),
    }
    G, h_scaled = c.rows(q, ref)
    assert G.shape[0] == c.num_rows
    assert np.all(np.isfinite(np.asarray(G)))
    assert np.all(np.isfinite(np.asarray(h_scaled)))

    # Check directional derivative of h = h_scaled / gain along a random tangent vector v.
    v = jnp.asarray(rng.normal(scale=0.1, size=(model.nv,)), dtype=jnp.float64)
    eps = 1e-6
    _, hp = c.rows(model.robot.integrate(q, v, eps), ref)
    _, hm = c.rows(model.robot.integrate(q, v, -eps), ref)
    dh_fd = np.asarray((hp - hm) / (2.0 * eps * c.gain))
    dh_analytic = -np.asarray(G @ v)
    assert np.allclose(dh_analytic, dh_fd, atol=1e-5, rtol=1e-4)

    # Verify contact_tolerance increases the allowed hand-point barrier h by exactly +0.002 m.
    c_notol = ConvexPartObjectConstraint(
        model.robot,
        index=0,
        max_rows=None,
        gain=10.0,
        margin=0.005,
        point_joints=[model.nv_floating],
        point_offsets=np.eye(4)[None],
        point_margin=0.004,
        contact_tolerance=0.0,
    )
    _, h_notol = c_notol.rows(q, ref)
    assert float((h_scaled[-1] - h_notol[-1]) / c.gain) == pytest.approx(0.002, abs=1e-12)
    assert jax.jit(c.rows)(q, ref)[0].shape == G.shape

    # Point-only constraint (empty sphere_idxs) and per-point contact tolerance mask.
    c_pts = ConvexPartObjectConstraint(
        model.robot,
        index=0,
        sphere_idxs=[],
        max_rows=None,
        gain=10.0,
        margin=0.005,
        point_joints=[model.nv_floating, model.nv_floating],
        point_offsets=np.tile(np.eye(4), (2, 1, 1)),
        point_margin=0.004,
        point_contact_tolerance=[0.02, 0.0],
    )
    G_p, h_p = c_pts.rows(q, ref)
    assert G_p.shape == (2, model.nv)
    assert np.all(np.isfinite(np.asarray(G_p)))
    # Point 0 (hand) gets +0.02 tolerance while point 1 (head) stays at 0.0 tolerance.
    assert float((h_p[0] - h_p[1]) / c_pts.gain) == pytest.approx(0.02, abs=1e-12)


def test_oblique_triangular_prism_cbf_gradient_matches_finite_differences() -> None:
    pytest.importorskip("frax")

    from hhtools.retarget.frax_backend.objects import convex_parts_distance_rows

    # Triangular prism with oblique dihedral angle at (1.3, -0.1, 0.4)
    tri_xy = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, 0.8660254]], dtype=np.float64)
    verts = np.vstack(
        [
            np.column_stack([tri_xy, np.zeros(3)]),
            np.column_stack([tri_xy, np.ones(3)]),
        ]
    )
    decomp = decompose_convex_parts(verts, use_coacd=False, use_cache=False)
    ref = decomp.as_ref()
    pos = np.zeros(3, dtype=np.float64)
    rot = np.eye(3, dtype=np.float64)

    for pt in (
        np.array([1.3, -0.1, 0.4]),
        np.array([1.15, 0.35, 1.2]),
        np.array([-0.2, -0.15, 0.5]),
    ):
        _, g_jax = convex_parts_distance_rows(ref, pt[None, :], pos, rot)
        g_ana = np.asarray(g_jax)[0]
        eps = 1e-6
        g_fd = np.zeros(3, dtype=np.float64)
        for ax in range(3):
            e = np.zeros(3)
            e[ax] = eps
            dp = float(convex_parts_distance_rows(ref, (pt + e)[None, :], pos, rot)[0][0])
            dm = float(convex_parts_distance_rows(ref, (pt - e)[None, :], pos, rot)[0][0])
            g_fd[ax] = (dp - dm) / (2.0 * eps)
        np.testing.assert_allclose(g_ana, g_fd, atol=1e-6, rtol=1e-5)


def test_partial_face_contact_preserves_exposed_exterior_face() -> None:
    """A small box attached to one strip of a larger box must not suppress the exposed face."""
    big = trimesh.creation.box(extents=(1.0, 1.0, 1.0))  # [-0.5, 0.5]^3
    small = trimesh.creation.box(extents=(0.2, 1.0, 0.2))
    small.apply_translation([0.4, 0.0, 0.6])  # covers only x in [0.3, 0.5] of big's z=+0.5 face
    p_big = reduce_convex_hull_planes(np.asarray(big.vertices, dtype=np.float64))
    p_small = reduce_convex_hull_planes(np.asarray(small.vertices, dtype=np.float64))
    marked, _ = mark_internal_seam_planes(
        [p_big, p_small],
        [np.asarray(big.vertices, dtype=np.float64), np.asarray(small.vertices, dtype=np.float64)],
    )
    decomp = ConvexPartDecomposition(
        parts=marked, source="coacd", max_planes_per_part=32, seam_planes_marked=0
    )
    # 1 mm inside the EXPOSED portion of big's top face (x = -0.2, y = 0, z = 0.499)
    d_exp, n_exp = decomp.signed_distance_and_normal(np.array([[-0.2, 0.0, 0.499]]))
    assert float(d_exp[0]) == pytest.approx(-0.001, abs=1e-6)
    np.testing.assert_allclose(n_exp[0], [0.0, 0.0, 1.0], atol=1e-6)

    # 1 mm below the COVERED strip (x = 0.4, y = 0, z = 0.499) must NOT push up into small box
    d_cov, n_cov = decomp.signed_distance_and_normal(np.array([[0.4, 0.0, 0.499]]))
    assert float(d_cov[0]) < -0.05
    assert float(n_cov[0, 2]) < 0.5


def test_coplanar_square_is_bounded_and_max_planes_ceiling_is_enforced() -> None:
    sq = np.array(
        [[-0.1, -0.1, 0.0], [0.1, -0.1, 0.0], [0.1, 0.1, 0.0], [-0.1, 0.1, 0.0]],
        dtype=np.float64,
    )
    part = reduce_convex_hull_planes(sq)
    decomp = ConvexPartDecomposition(
        parts=(part,), source="single_hull", max_planes_per_part=32, seam_planes_marked=0
    )
    d_far, _ = decomp.signed_distance_and_normal(np.array([[20.0, 0.0, 0.0]]))
    assert float(d_far[0]) >= 19.7

    with pytest.raises(ValueError, match="max_planes"):
        reduce_convex_hull_planes(sq, max_planes=64)
    with pytest.raises(ValueError, match="max_planes"):
        decompose_convex_parts(sq, max_planes=64, use_coacd=False, use_cache=False)
