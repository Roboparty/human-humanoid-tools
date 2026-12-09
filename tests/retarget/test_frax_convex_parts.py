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


def test_exact_boundedness_check_rejects_oblique_recession_ray() -> None:
    """Exact origin-in-hull check rejects unbounded normal sets missed by 26-axis probes."""
    from hhtools.retarget.frax_backend.convex_parts import _normals_are_bounded

    ray = np.array([-0.4410, -0.8924, -0.0954], dtype=np.float64)
    ray /= np.linalg.norm(ray)
    rng = np.random.default_rng(7)
    ns = rng.normal(size=(16, 3))
    ns /= np.linalg.norm(ns, axis=1, keepdims=True)
    # Force every normal to have negative dot product with ``ray`` (unbounded polytope!).
    ns = np.where((ns @ ray)[:, None] > -0.02, -ns, ns)
    assert float((ns @ ray).max()) < 0.0
    assert _normals_are_bounded(ns) is False

    # Regular 6-face axis normals are strictly bounded.
    box_n = np.vstack([np.eye(3), -np.eye(3)])
    assert _normals_are_bounded(box_n) is True


def test_two_box_partial_coverage_with_80mm_strip_keeps_exposed_face() -> None:
    """Two boxes leaving an 80 mm gap on a 1 m cube top must NOT suppress the top face."""
    big = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    big.apply_translation([0.5, 0.5, 0.5])
    left_box = trimesh.creation.box(extents=(0.46, 1.0, 0.3))
    left_box.apply_translation([0.23, 0.5, 1.15])
    right_box = trimesh.creation.box(extents=(0.46, 1.0, 0.3))
    right_box.apply_translation([0.77, 0.5, 1.15])

    p_big = reduce_convex_hull_planes(np.asarray(big.vertices, dtype=np.float64))
    p_l = reduce_convex_hull_planes(np.asarray(left_box.vertices, dtype=np.float64))
    p_r = reduce_convex_hull_planes(np.asarray(right_box.vertices, dtype=np.float64))
    marked, _ = mark_internal_seam_planes(
        [p_big, p_l, p_r],
        [
            np.asarray(big.vertices, dtype=np.float64),
            np.asarray(left_box.vertices, dtype=np.float64),
            np.asarray(right_box.vertices, dtype=np.float64),
        ],
    )
    decomp = ConvexPartDecomposition(
        parts=marked, source="coacd", max_planes_per_part=32, seam_planes_marked=0
    )
    # 1 mm below the 80 mm exposed center strip [0.46, 0.54] returns exact -1 mm and +Z normal.
    d_exp, n_exp = decomp.signed_distance_and_normal(np.array([[0.50, 0.50, 0.999]]))
    assert float(d_exp[0]) == pytest.approx(-0.001, abs=1e-6)
    np.testing.assert_allclose(n_exp[0], [0.0, 0.0, 1.0], atol=1e-6)

    # 1 mm below the covered region (x = 0.20) exits sideways, not up into left_box.
    d_cov, n_cov = decomp.signed_distance_and_normal(np.array([[0.20, 0.50, 0.999]]))
    assert float(d_cov[0]) < -0.05
    assert float(n_cov[0, 2]) < 0.5

    # Flush 0 mm cover (two halves [0, 0.5] and [0.5, 1.0]) IS proven 100% covered.
    h1 = trimesh.creation.box(extents=(0.5, 1.0, 0.3))
    h1.apply_translation([0.25, 0.5, 1.15])
    h2 = trimesh.creation.box(extents=(0.5, 1.0, 0.3))
    h2.apply_translation([0.75, 0.5, 1.15])
    p_h1 = reduce_convex_hull_planes(np.asarray(h1.vertices, dtype=np.float64))
    p_h2 = reduce_convex_hull_planes(np.asarray(h2.vertices, dtype=np.float64))
    marked_flush, n_flush = mark_internal_seam_planes(
        [p_big, p_h1, p_h2],
        [
            np.asarray(big.vertices, dtype=np.float64),
            np.asarray(h1.vertices, dtype=np.float64),
            np.asarray(h2.vertices, dtype=np.float64),
        ],
    )
    top_idx = int(np.argmax(marked_flush[0].normals[:, 2]))
    assert bool(marked_flush[0].exterior_mask[top_idx]) is False
    assert n_flush >= 3

    # Narrow 4 mm exposed strip [0.498, 0.502] must STILL stay exterior (not closed by inflation).
    l4 = trimesh.creation.box(extents=(0.498, 1.0, 0.3))
    l4.apply_translation([0.249, 0.5, 1.15])
    r4 = trimesh.creation.box(extents=(0.498, 1.0, 0.3))
    r4.apply_translation([0.751, 0.5, 1.15])
    marked_4mm, _ = mark_internal_seam_planes(
        [
            p_big,
            reduce_convex_hull_planes(np.asarray(l4.vertices, dtype=np.float64)),
            reduce_convex_hull_planes(np.asarray(r4.vertices, dtype=np.float64)),
        ],
        [np.zeros((1, 3))] * 3,
    )
    decomp_4mm = ConvexPartDecomposition(
        parts=marked_4mm, source="coacd", max_planes_per_part=32, seam_planes_marked=0
    )
    d4, n4 = decomp_4mm.signed_distance_and_normal(np.array([[0.50, 0.50, 0.999]]))
    assert float(d4[0]) == pytest.approx(-0.001, abs=1e-6)
    np.testing.assert_allclose(n4[0], [0.0, 0.0, 1.0], atol=1e-6)

    # A second box lying entirely INSIDE the cube and sharing z=1.0 must NOT suppress z=1.0.
    inner = trimesh.creation.box(extents=(1.0, 1.0, 0.5))
    inner.apply_translation([0.5, 0.5, 0.75])
    marked_inner, _ = mark_internal_seam_planes(
        [p_big, reduce_convex_hull_planes(np.asarray(inner.vertices, dtype=np.float64))],
        [np.zeros((1, 3))] * 2,
    )
    top_idx_in = int(np.argmax(marked_inner[0].normals[:, 2]))
    assert bool(marked_inner[0].exterior_mask[top_idx_in]) is True
    decomp_in = ConvexPartDecomposition(
        parts=marked_inner, source="coacd", max_planes_per_part=32, seam_planes_marked=0
    )
    d_in, n_in = decomp_in.signed_distance_and_normal(np.array([[0.50, 0.50, 0.999]]))
    assert float(d_in[0]) == pytest.approx(-0.001, abs=1e-6)
    np.testing.assert_allclose(n_in[0], [0.0, 0.0, 1.0], atol=1e-6)

    # Two aligned boxes separated by 0.5 mm OR 1.5 mm air gaps must keep facing planes exterior
    # in BOTH preprocessing AND runtime (NumPy + JAX) queries!
    for air_gap_m in (0.0005, 0.0015):
        gap_top = trimesh.creation.box(extents=(1.0, 1.0, 0.3))
        gap_top.apply_translation([0.5, 0.5, 1.15 + air_gap_m])
        marked_gap, _ = mark_internal_seam_planes(
            [p_big, reduce_convex_hull_planes(np.asarray(gap_top.vertices, dtype=np.float64))],
            [np.zeros((1, 3))] * 2,
        )
        top_idx_gap = int(np.argmax(marked_gap[0].normals[:, 2]))
        assert bool(marked_gap[0].exterior_mask[top_idx_gap]) is True
        decomp_gap = ConvexPartDecomposition(
            parts=marked_gap, source="coacd", max_planes_per_part=32, seam_planes_marked=0
        )
        q_pt = np.array([[0.50, 0.50, 0.999]])
        d_gap, n_gap = decomp_gap.signed_distance_and_normal(q_pt)
        assert float(d_gap[0]) == pytest.approx(-0.001, abs=1e-6)
        np.testing.assert_allclose(n_gap[0], [0.0, 0.0, 1.0], atol=1e-6)
        try:
            from hhtools.retarget.frax_backend.objects import convex_parts_distance_rows
        except ImportError:
            continue
        d_jx, g_jx = convex_parts_distance_rows(
            decomp_gap.as_ref(pad_parts=4, pad_planes=8), q_pt, np.zeros(3), np.eye(3)
        )
        assert float(d_jx[0]) == pytest.approx(-0.001, abs=1e-6)
        np.testing.assert_allclose(np.asarray(g_jx[0]), [0.0, 0.0, 1.0], atol=1e-6)

    # Multi-part T-junction seam: base [-80,80]x[-80,80]x[-40,0] mm topped by two touching
    # boxes [-50,0] and [0,50] x [-60,60] x [0,30] mm. Query at (0,0,-1 mm) sits directly
    # beneath the shared vertical seam between the two upper boxes -> must suppress +Z seam
    # in BOTH NumPy and JAX (exit through bottom -39 mm, -Z), while a 0.5 mm vertical slit
    # or a single-box cliff edge at x=0 stays exposed (-1 mm, +Z).
    base_t = trimesh.creation.box(extents=(0.160, 0.160, 0.040))
    base_t.apply_translation([0.0, 0.0, -0.020])
    p_base = reduce_convex_hull_planes(np.asarray(base_t.vertices, dtype=np.float64))

    def _upper_box(x0: float, x1: float):
        b = trimesh.creation.box(extents=(x1 - x0, 0.120, 0.030))
        b.apply_translation([0.5 * (x0 + x1), 0.0, 0.015])
        return reduce_convex_hull_planes(np.asarray(b.vertices, dtype=np.float64))

    # Inclined internal partition x = z (identical occupied volume to vertical x = 0 split).
    v_incl_l = np.array(
        [[-0.050, y, 0.0] for y in (-0.060, 0.060)]
        + [[0.0, y, 0.0] for y in (-0.060, 0.060)]
        + [[-0.050, y, 0.030] for y in (-0.060, 0.060)]
        + [[0.030, y, 0.030] for y in (-0.060, 0.060)],
        dtype=np.float64,
    )
    v_incl_r = np.array(
        [[0.0, y, 0.0] for y in (-0.060, 0.060)]
        + [[0.050, y, 0.0] for y in (-0.060, 0.060)]
        + [[0.030, y, 0.030] for y in (-0.060, 0.060)]
        + [[0.050, y, 0.030] for y in (-0.060, 0.060)],
        dtype=np.float64,
    )
    p_incl_l = reduce_convex_hull_planes(v_incl_l)
    p_incl_r = reduce_convex_hull_planes(v_incl_r)

    def _slab(z0: float, z1: float):
        b = trimesh.creation.box(extents=(0.100, 0.120, z1 - z0))
        b.apply_translation([0.0, 0.0, 0.5 * (z0 + z1)])
        return reduce_convex_hull_planes(np.asarray(b.vertices, dtype=np.float64))

    q_tj = np.array([[0.0, 0.0, -0.001]], dtype=np.float64)
    for case_parts, expect_exposed in (
        ([p_base, _upper_box(-0.050, 0.0), _upper_box(0.0, 0.050)], False),
        ([p_base, p_incl_l, p_incl_r], False),
        ([p_base, _slab(0.0, 0.0005), _slab(0.0005, 0.030)], False),
        ([p_base, _slab(0.0005, 0.030), _slab(-0.00025, 0.0)], True),
        ([p_base, _slab(0.0, 0.00020), _slab(0.00025, 0.030)], True),
        ([p_base, _slab(0.0, 0.00020), _slab(0.0002200005, 0.030)], True),
        ([p_base, _slab(0.0, 0.00020), _slab(0.0002199995, 0.030)], False),
        ([p_base, _upper_box(-0.050, -0.00025), _upper_box(0.00025, 0.050)], True),
        ([p_base, _upper_box(-0.050, 0.0)], True),
    ):
        marked_t, _ = mark_internal_seam_planes(case_parts, [np.zeros((1, 3))] * len(case_parts))
        decomp_t = ConvexPartDecomposition(
            parts=marked_t, source="coacd", max_planes_per_part=32, seam_planes_marked=0
        )
        d_np_t, n_np_t = decomp_t.signed_distance_and_normal(q_tj)
        exp_d, exp_n = (-0.001, [0.0, 0.0, 1.0]) if expect_exposed else (-0.039, [0.0, 0.0, -1.0])
        assert float(d_np_t[0]) == pytest.approx(exp_d, abs=1e-6)
        np.testing.assert_allclose(n_np_t[0], exp_n, atol=1e-6)
        try:
            from hhtools.retarget.frax_backend.objects import convex_parts_distance_rows
        except ImportError:
            continue
        d_jx_t, g_jx_t = convex_parts_distance_rows(
            decomp_t.as_ref(pad_parts=4, pad_planes=8), q_tj, np.zeros(3), np.eye(3)
        )
        assert float(d_jx_t[0]) == pytest.approx(exp_d, abs=1e-6)
        np.testing.assert_allclose(np.asarray(g_jx_t[0]), exp_n, atol=1e-6)

    # Query inside the wafer (0, 0, 0.199 mm) with (a) a 50 um air pocket, (b) a cap 0.5 pm
    # beyond the 10 um tolerance (0.2100000005 mm), and (c) four boxes tiled around a 0.1x0.1 mm
    # centered square hole: preprocessing must keep the wafer top exterior in all three cases.
    def _box(x0: float, x1: float, y0: float, y1: float, z0: float, z1: float):
        b = trimesh.creation.box(extents=(x1 - x0, y1 - y0, z1 - z0))
        b.apply_translation([0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)])
        return reduce_convex_hull_planes(np.asarray(b.vertices, dtype=np.float64))

    wafer = _slab(0.0, 0.00020)
    hole_h = 0.00005  # 0.1 x 0.1 mm centered hole
    tiled_hole_parts = [
        p_base,
        wafer,
        _box(-0.050, -hole_h, -0.060, 0.060, 0.00020, 0.030),
        _box(hole_h, 0.050, -0.060, 0.060, 0.00020, 0.030),
        _box(-hole_h, hole_h, -0.060, -hole_h, 0.00020, 0.030),
        _box(-hole_h, hole_h, hole_h, 0.060, 0.00020, 0.030),
    ]
    q_w = np.array([[0.0, 0.0, 0.000199]], dtype=np.float64)
    for w_parts in (
        [p_base, wafer, _slab(0.00025, 0.030)],
        [p_base, wafer, _slab(0.0002100000005, 0.030)],
        tiled_hole_parts,
    ):
        marked_w, _ = mark_internal_seam_planes(w_parts, [np.zeros((1, 3))] * len(w_parts))
        decomp_w = ConvexPartDecomposition(
            parts=marked_w, source="coacd", max_planes_per_part=32, seam_planes_marked=0
        )
        d_w_np, n_w_np = decomp_w.signed_distance_and_normal(q_w)
        assert float(d_w_np[0]) == pytest.approx(-1e-6, abs=1e-9)
        np.testing.assert_allclose(n_w_np[0], [0.0, 0.0, 1.0], atol=1e-6)
        try:
            from hhtools.retarget.frax_backend.objects import convex_parts_distance_rows
        except ImportError:
            continue
        d_w_jx, g_w_jx = convex_parts_distance_rows(
            decomp_w.as_ref(pad_parts=8, pad_planes=8), q_w, np.zeros(3), np.eye(3)
        )
        assert float(d_w_jx[0]) == pytest.approx(-1e-6, abs=1e-9)
        np.testing.assert_allclose(np.asarray(g_w_jx[0]), [0.0, 0.0, 1.0], atol=1e-6)


def test_convex_parts_distance_kernel_bounded_memory_and_numpy_parity() -> None:
    """Padded 16x32 convex-part batch kernel uses < 20 MB temp memory and matches NumPy."""
    pytest.importorskip("frax")
    import jax.numpy as jnp

    from hhtools.retarget.frax_backend.objects import convex_parts_distance_rows
    from hhtools.retarget.frax_backend.scene_pipeline import _compiled_object_dist_kernel

    big = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    big.apply_translation([0.5, 0.5, 0.5])
    top = trimesh.creation.box(extents=(0.46, 1.0, 0.3))
    top.apply_translation([0.23, 0.5, 1.15])
    p0 = reduce_convex_hull_planes(np.asarray(big.vertices, dtype=np.float64))
    p1 = reduce_convex_hull_planes(np.asarray(top.vertices, dtype=np.float64))
    marked, n_s = mark_internal_seam_planes(
        [p0, p1],
        [np.asarray(big.vertices, dtype=np.float64), np.asarray(top.vertices, dtype=np.float64)],
    )
    decomp = ConvexPartDecomposition(
        parts=marked, source="coacd", max_planes_per_part=32, seam_planes_marked=n_s
    )
    ref_pad = decomp.as_ref(pad_parts=16, pad_planes=32)

    # Exact parity on mixed outside, exposed-inside, and covered-seam-inside points.
    pts = np.array(
        [
            [0.50, 0.50, 0.999],
            [0.20, 0.50, 0.999],
            [0.20, 0.50, 1.050],
            [1.30, 0.50, 0.500],
            [-0.20, -0.10, 0.40],
        ],
        dtype=np.float64,
    )
    d_np, _ = decomp.signed_distance_and_normal(pts)
    d_jx, _ = convex_parts_distance_rows(ref_pad, pts, np.zeros(3), np.eye(3))
    np.testing.assert_allclose(np.asarray(d_jx), d_np, atol=1e-12)

    # 640 frames x 64 query points x 16x32 padded parts must stay well under 20 MB temp memory.
    rng = np.random.default_rng(0)
    pts_640 = jnp.asarray(rng.uniform(-0.2, 1.2, size=(640, 64, 3)), dtype=jnp.float64)
    pos_640 = jnp.zeros((640, 3), dtype=jnp.float64)
    rot_640 = jnp.broadcast_to(jnp.eye(3, dtype=jnp.float64), (640, 3, 3))
    fn = _compiled_object_dist_kernel(ref_pad, pts_640, pos_640, rot_640, kind="parts")
    mem = fn.memory_analysis()
    assert mem.temp_size_in_bytes < 20_000_000


def test_convex_parts_distance_rows_handles_empty_point_batch() -> None:
    """Multi-part seam refinement must trace cleanly for empty (0, 3) point batches."""
    pytest.importorskip("frax")
    import jax
    import jax.numpy as jnp

    from hhtools.retarget.frax_backend.objects import convex_parts_distance_rows

    big = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    top = trimesh.creation.box(extents=(0.4, 1.0, 0.3))
    top.apply_translation([0.0, 0.0, 0.65])
    p0 = reduce_convex_hull_planes(np.asarray(big.vertices, dtype=np.float64))
    p1 = reduce_convex_hull_planes(np.asarray(top.vertices, dtype=np.float64))
    marked, n_s = mark_internal_seam_planes(
        [p0, p1],
        [np.asarray(big.vertices, dtype=np.float64), np.asarray(top.vertices, dtype=np.float64)],
    )
    decomp = ConvexPartDecomposition(
        parts=marked, source="coacd", max_planes_per_part=32, seam_planes_marked=n_s
    )
    ref = decomp.as_ref()
    empty = jnp.zeros((0, 3), dtype=jnp.float64)
    pos = jnp.zeros(3, dtype=jnp.float64)
    rot = jnp.eye(3, dtype=jnp.float64)

    d_eager, n_eager = convex_parts_distance_rows(ref, empty, pos, rot)
    assert tuple(d_eager.shape) == (0,)
    assert tuple(n_eager.shape) == (0, 3)

    d_jit, n_jit = jax.jit(convex_parts_distance_rows)(ref, empty, pos, rot)
    assert tuple(d_jit.shape) == (0,)
    assert tuple(n_jit.shape) == (0, 3)
