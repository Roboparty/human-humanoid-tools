# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
#
# Plane-reduced convex part decomposition and internal seam pruning adapted from
# EMR (Apache-2.0): https://github.com/Beat-in-our-hearts/EMR
"""Plane-reduced convex part decomposition for rigid HOI objects.

Decomposes an arbitrary object mesh into convex parts reduced to at most
``max_planes`` (default 32) conservative outer half-spaces per part, with
internal seam-plane identification so interior push-out normals never bounce
between adjacent parts across a shared cut plane:

* When the optional ``emr-hoi`` extra (``coacd``) is installed and enabled,
  runs fixed-seed CoACD decomposition and caches the reduced half-space parts
  to ``<hhtools_cache_dir>/frax-convex-parts/<hash>.npz`` + ``.json`` (no
  pickle, atomic write).
* When ``coacd`` is not installed (default base install), seamlessly falls back
  to a single plane-reduced convex hull (``source="single_hull"``) or analytic
  box (``source="box"``), letting ``FraxScenePipeline`` pair with
  ``cavity_fill``-enhanced :class:`~hhtools.retarget.frax_backend.objects.ObjectSDF`.

This module has zero top-level ``jax``, ``frax``, ``mujoco``, ``torch``, or
``coacd`` imports.
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import logging
import math
import os
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from numpy.typing import NDArray

_log = logging.getLogger(__name__)

__all__ = [
    "CONVEX_PARTS_SCHEMA_VERSION",
    "DEFAULT_CONTACT_TOLERANCE_M",
    "DEFAULT_MAX_PARTS",
    "DEFAULT_MAX_PLANES",
    "ConvexPart",
    "ConvexPartDecomposition",
    "coacd_available",
    "decompose_convex_parts",
    "mark_internal_seam_planes",
    "reduce_convex_hull_planes",
]

CONVEX_PARTS_SCHEMA_VERSION = 1
DEFAULT_MAX_PARTS = 16
DEFAULT_MAX_PLANES = 32
DEFAULT_CONTACT_TOLERANCE_M = 0.002
_INACTIVE_PLANE_OFFSET = 1e6
_COPLANAR_COS = float(math.cos(math.radians(2.0)))
_OPPOSITE_COS = -float(math.cos(math.radians(10.0)))
_TINY = 1e-12


@dataclass(frozen=True)
class ConvexPart:
    """One convex half-space polytope ``{x : normals @ x <= offsets}``."""

    #: ``(M, 3)`` outward unit plane normals (``M <= max_planes``).
    normals: NDArray[np.float64]
    #: ``(M,)`` plane offsets (metres).
    offsets: NDArray[np.float64]
    #: ``(M,)`` True for exterior faces, False for internal cut seams between parts.
    exterior_mask: NDArray[np.bool_]
    #: ``(3,)`` part vertex centroid.
    centroid: NDArray[np.float64]
    #: ``(3,)`` local lower AABB corner.
    bounds_min: NDArray[np.float64]
    #: ``(3,)`` local upper AABB corner.
    bounds_max: NDArray[np.float64]

    @property
    def num_planes(self) -> int:
        return int(self.normals.shape[0])


@dataclass(frozen=True)
class ConvexPartDecomposition:
    """Union of plane-reduced convex parts in the object's scaled local frame."""

    parts: tuple[ConvexPart, ...]
    source: Literal["coacd", "single_hull", "box"]
    max_planes_per_part: int
    seam_planes_marked: int
    contact_tolerance: float = DEFAULT_CONTACT_TOLERANCE_M
    content_hash: str = ""

    def as_ref(self, *, pad_parts: int | None = None, pad_planes: int | None = None) -> dict:
        """Pack parts into fixed-shape arrays for JAX/NumPy distance evaluation."""
        n_parts = len(self.parts)
        k_out = max(n_parts, int(pad_parts) if pad_parts is not None else n_parts, 1)
        m_max = max((p.num_planes for p in self.parts), default=6)
        p_out = max(m_max, int(pad_planes) if pad_planes is not None else m_max, 1)

        normals = np.zeros((k_out, p_out, 3), dtype=np.float64)
        offsets = np.full((k_out, p_out), _INACTIVE_PLANE_OFFSET, dtype=np.float64)
        exterior = np.zeros((k_out, p_out), dtype=np.bool_)
        part_active = np.zeros((k_out,), dtype=np.bool_)

        for k, part in enumerate(self.parts):
            m = part.num_planes
            normals[k, :m] = part.normals
            offsets[k, :m] = part.offsets
            exterior[k, :m] = part.exterior_mask
            part_active[k] = True

        return {
            "normals": normals,
            "offsets": offsets,
            "exterior": exterior,
            "part_active": part_active,
            "contact_tolerance": np.asarray(float(self.contact_tolerance), dtype=np.float64),
        }

    def signed_distance_and_normal(
        self, local_points: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Conservative signed distance and outward unit normal at ``local_points`` ``(..., 3)``.

        * Outside every part: smooth conservative supporting-plane distance
          ``sum(max(r, 0)^2) / ||sum(max(r, 0) n)|| <= dist(x, P_k)`` (exact on
          orthogonal faces, edges, and corners; C1-smooth everywhere outside).
        * Inside a part: exits strictly through the nearest *exterior* face
          (never across an internal seam plane into an adjacent part).
        """
        pts = np.asarray(local_points, dtype=np.float64)
        batch = pts.shape[:-1]
        flat = pts.reshape(-1, 3)
        d, n = _eval_parts_distance_numpy(self.as_ref(), flat)
        return d.reshape(batch), n.reshape(*batch, 3)


def coacd_available() -> bool:
    """Return True when the optional ``coacd`` package is importable."""
    return importlib.util.find_spec("coacd") is not None


def _box_part(lo: NDArray[np.float64], hi: NDArray[np.float64]) -> ConvexPart:
    lo = np.asarray(lo, dtype=np.float64).reshape(3)
    hi = np.asarray(hi, dtype=np.float64).reshape(3)
    normals = np.array(
        [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ],
        dtype=np.float64,
    )
    offsets = np.array([hi[0], -lo[0], hi[1], -lo[1], hi[2], -lo[2]], dtype=np.float64)
    return ConvexPart(
        normals=normals,
        offsets=offsets,
        exterior_mask=np.ones(6, dtype=np.bool_),
        centroid=0.5 * (lo + hi),
        bounds_min=lo.copy(),
        bounds_max=hi.copy(),
    )


def reduce_convex_hull_planes(
    vertices: NDArray[np.float64],
    *,
    max_planes: int = DEFAULT_MAX_PLANES,
) -> ConvexPart:
    """Build a conservative outer half-space polytope with ``<= max_planes`` faces.

    Every input vertex ``v`` satisfies ``normals @ v <= offsets + 1e-9``.
    """
    from scipy.spatial import ConvexHull, QhullError

    max_p = max(6, int(max_planes))
    verts = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    verts = verts[np.all(np.isfinite(verts), axis=1)]
    if verts.shape[0] == 0:
        raise ValueError("reduce_convex_hull_planes requires at least one finite vertex")

    lo = verts.min(axis=0)
    hi = verts.max(axis=0)
    span = hi - lo
    if verts.shape[0] < 4 or float(np.max(span)) < 1e-9:
        pad = np.maximum(0.5 * (1e-4 - span), 0.0)
        return _box_part(lo - pad, hi + pad)

    hull = None
    for opts in (None, "QJ"):
        try:
            hull = ConvexHull(verts, qhull_options=opts)
            break
        except QhullError:
            continue
    if hull is None or hull.equations.shape[0] == 0:
        pad = np.maximum(0.5 * (1e-4 - span), 0.0)
        return _box_part(lo - pad, hi + pad)

    hull_verts = verts[hull.vertices]
    eqs = np.asarray(hull.equations, dtype=np.float64)  # (F, 4): n . x + b <= 0
    raw_n = eqs[:, :3]
    norms = np.linalg.norm(raw_n, axis=1, keepdims=True)
    valid = norms[:, 0] > _TINY
    raw_n = raw_n[valid] / norms[valid]
    if raw_n.shape[0] == 0:
        return _box_part(lo, hi)

    # Deduplicate near-coplanar normals keeping outermost supporting offset max(n . v).
    kept_n: list[NDArray[np.float64]] = []
    for n in raw_n:
        if not kept_n:
            kept_n.append(n)
            continue
        dots = np.asarray(kept_n, dtype=np.float64) @ n
        if float(dots.max()) < _COPLANAR_COS:
            kept_n.append(n)

    n_arr = np.asarray(kept_n, dtype=np.float64)

    # Iteratively merge the most-parallel normal pair until len(n_arr) <= max_p.
    while n_arr.shape[0] > max_p:
        gram = n_arr @ n_arr.T
        np.fill_diagonal(gram, -2.0)
        flat_idx = int(np.argmax(gram))
        i, j = divmod(flat_idx, n_arr.shape[0])
        if i > j:
            i, j = j, i
        avg = n_arr[i] + n_arr[j]
        avg_norm = float(np.linalg.norm(avg))
        merged = avg / avg_norm if avg_norm > _TINY else n_arr[i]
        keep_mask = np.ones(n_arr.shape[0], dtype=bool)
        keep_mask[j] = False
        n_arr[i] = merged
        n_arr = n_arr[keep_mask]

    # Exact conservative outer offsets: max_{v in hull_verts} (n . v).
    offsets = np.max(hull_verts @ n_arr.T, axis=0)
    return ConvexPart(
        normals=np.ascontiguousarray(n_arr, dtype=np.float64),
        offsets=np.ascontiguousarray(offsets, dtype=np.float64),
        exterior_mask=np.ones(n_arr.shape[0], dtype=np.bool_),
        centroid=hull_verts.mean(axis=0),
        bounds_min=hull_verts.min(axis=0),
        bounds_max=hull_verts.max(axis=0),
    )


def mark_internal_seam_planes(
    parts: Sequence[ConvexPart],
    part_vertices: Sequence[NDArray[np.float64]],
    *,
    seam_probe_m: float = 0.002,
    plane_tol_m: float = 0.003,
) -> tuple[tuple[ConvexPart, ...], int]:
    """Identify internal cut-seam planes shared between adjacent convex parts.

    A plane ``(n_i, d_i)`` of part ``k`` is marked non-exterior (internal seam)
    when either:

    * Probing ``seam_probe_m`` outward from its face centroid (and face vertices)
      lands strictly inside another part ``m != k``; or
    * Part ``m != k`` has an opposite-facing coplanar face
      (``n_i . n_{m,j} <= _OPPOSITE_COS`` and ``|d_i + d_{m,j}| <= plane_tol_m``)
      whose vertex AABB overlaps face ``i``'s vertex AABB.

    All planes are retained in ``(normals, offsets)`` so every part stays a
    bounded convex polytope; only ``exterior_mask`` changes so interior push-out
    never exits through a cut seam into an adjacent part.
    """
    n_parts = len(parts)
    if n_parts <= 1:
        return tuple(parts), 0

    # Precompute per-part face centroids and face vertex AABBs.
    face_info: list[list[tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]]] = []
    for part, verts in zip(parts, part_vertices, strict=True):
        v = np.asarray(verts, dtype=np.float64).reshape(-1, 3)
        span = float(np.linalg.norm(part.bounds_max - part.bounds_min))
        tol = max(1e-4, 2e-3 * span)
        per_face = []
        proj = v @ part.normals.T  # (V, M)
        for i in range(part.num_planes):
            on_face = np.abs(proj[:, i] - part.offsets[i]) <= tol
            fv = v[on_face] if on_face.any() else v[np.argmax(proj[:, i])][None, :]
            per_face.append((fv.mean(axis=0), fv.min(axis=0), fv.max(axis=0)))
        face_info.append(per_face)

    updated: list[ConvexPart] = []
    total_seams = 0
    for k, part in enumerate(parts):
        ext_mask = np.ones(part.num_planes, dtype=np.bool_)
        for i in range(part.num_planes):
            ni = part.normals[i]
            di = float(part.offsets[i])
            c_face, f_lo, f_hi = face_info[k][i]
            probe = c_face + float(seam_probe_m) * ni
            is_seam = False
            for m, other in enumerate(parts):
                if m == k:
                    continue
                # Quick AABB rejection
                if np.any(f_hi + plane_tol_m < other.bounds_min) or np.any(
                    f_lo - plane_tol_m > other.bounds_max
                ):
                    continue
                # Test 1: outward probe point strictly inside neighbor part m
                if float(np.max(other.normals @ probe - other.offsets)) < -1e-4:
                    is_seam = True
                    break
                # Test 2: opposite coplanar face with overlapping face AABB
                dots = other.normals @ ni
                opp_idx = np.flatnonzero(dots <= _OPPOSITE_COS)
                for j in opp_idx:
                    if abs(di + float(other.offsets[j])) > plane_tol_m:
                        continue
                    _, o_lo, o_hi = face_info[m][int(j)]
                    if np.all(f_hi + plane_tol_m >= o_lo) and np.all(o_hi + plane_tol_m >= f_lo):
                        is_seam = True
                        break
                if is_seam:
                    break
            if is_seam:
                ext_mask[i] = False
                total_seams += 1
        updated.append(
            ConvexPart(
                normals=part.normals,
                offsets=part.offsets,
                exterior_mask=ext_mask,
                centroid=part.centroid,
                bounds_min=part.bounds_min,
                bounds_max=part.bounds_max,
            )
        )
    return tuple(updated), total_seams


def _eval_parts_distance_numpy(
    ref: dict, local: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Pure-NumPy evaluation of union-of-convex-parts signed distance and outward normal."""
    normals = np.asarray(ref["normals"], dtype=np.float64)  # (K, P, 3)
    offsets = np.asarray(ref["offsets"], dtype=np.float64)  # (K, P)
    exterior = np.asarray(ref["exterior"], dtype=bool)  # (K, P)
    part_active = np.asarray(ref["part_active"], dtype=bool)  # (K,)
    pts = np.asarray(local, dtype=np.float64).reshape(-1, 3)  # (N, 3)

    # Signed plane residuals: r[n, k, p] = normals[k, p] . pts[n] - offsets[k, p]
    r = np.einsum("ni,kpi->nkp", pts, normals) - offsets[None, :, :]  # (N, K, P)
    max_r = np.max(r, axis=-1)  # (N, K)
    outside_part = max_r > 0.0

    # Outside conservative supporting plane: d = sum(pos^2) / ||sum(pos * n)||
    pos = np.maximum(r, 0.0)
    w = np.einsum("nkp,kpi->nki", pos, normals)  # (N, K, 3)
    w_norm2 = np.sum(w * w, axis=-1)  # (N, K)
    w_ok = w_norm2 > _TINY
    w_norm = np.sqrt(np.where(w_ok, w_norm2, 1.0))
    sup_d = np.where(w_ok, np.sum(pos * pos, axis=-1) / w_norm, max_r)
    argmax_r = np.argmax(r, axis=-1)  # (N, K)
    k_idx = np.arange(normals.shape[0])[None, :]
    fallback_n = normals[k_idx, argmax_r]  # (N, K, 3)
    sup_n = np.where(w_ok[:, :, None], w / w_norm[:, :, None], fallback_n)

    # Inside: exit through nearest exterior plane (never an internal cut seam).
    has_ext = np.any(exterior, axis=-1)  # (K,)
    use_ext = np.where(has_ext[:, None], exterior, True)  # (K, P)
    r_exit = np.where(use_ext[None, :, :], r, -1e30)
    exit_idx = np.argmax(r_exit, axis=-1)  # (N, K)
    in_d = np.take_along_axis(r_exit, exit_idx[:, :, None], axis=-1)[..., 0]
    in_n = normals[k_idx, exit_idx]  # (N, K, 3)

    part_d = np.where(outside_part, sup_d, in_d)
    part_n = np.where(outside_part[:, :, None], sup_n, in_n)
    part_d = np.where(part_active[None, :], part_d, 1e30)

    best_k = np.argmin(part_d, axis=-1)  # (N,)
    n_idx = np.arange(pts.shape[0])
    return part_d[n_idx, best_k], part_n[n_idx, best_k]


def _convex_cache_dir(cache_dir: Path | None) -> Path | None:
    if cache_dir is not None:
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            return cache_dir
        except OSError:
            return None
    raw = os.environ.get("HHTOOLS_FRAX_PROXY_CACHE", "").strip()
    if raw.lower() in {"0", "false", "off", "no"}:
        return None
    if raw:
        path = Path(raw) / "convex-parts"
    else:
        try:
            from hhtools.utils.paths import hhtools_cache_dir

            path = hhtools_cache_dir() / "frax-convex-parts"
        except Exception:
            return None
    try:
        path.mkdir(parents=True, exist_ok=True)
        return path
    except OSError:
        return None


def _atomic_write_bytes(target: Path, payload: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent)
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        for attempt in range(5):
            try:
                os.replace(tmp_path, target)
                return
            except PermissionError:
                if attempt == 4:
                    raise
                time.sleep(0.02 * (attempt + 1))
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def _parts_hash(
    verts: NDArray[np.float64],
    faces: NDArray[np.int64],
    *,
    max_parts: int,
    max_planes: int,
    threshold: float,
    seed: int,
    use_coacd: bool,
    coacd_ver: str,
) -> str:
    h = hashlib.sha256()
    header = {
        "schema": CONVEX_PARTS_SCHEMA_VERSION,
        "max_parts": int(max_parts),
        "max_planes": int(max_planes),
        "threshold": round(float(threshold), 6),
        "seed": int(seed),
        "use_coacd": bool(use_coacd),
        "coacd_ver": coacd_ver,
        "n_verts": int(verts.shape[0]),
        "n_faces": int(faces.shape[0]),
    }
    h.update(json.dumps(header, sort_keys=True).encode("utf-8"))
    h.update(np.ascontiguousarray(verts, dtype=np.float64).tobytes())
    h.update(np.ascontiguousarray(faces, dtype=np.int64).tobytes())
    return h.hexdigest()[:32]


def _load_cached_parts(
    cdir: Path,
    content_hash: str,
    *,
    contact_tolerance: float,
) -> ConvexPartDecomposition | None:
    npz_path = cdir / f"{content_hash}.npz"
    meta_path = cdir / f"{content_hash}.json"
    if not (npz_path.is_file() and meta_path.is_file()):
        return None
    try:
        manifest = json.loads(meta_path.read_text(encoding="utf-8"))
        if (
            int(manifest.get("schema", -1)) != CONVEX_PARTS_SCHEMA_VERSION
            or str(manifest.get("content_hash", "")) != content_hash
        ):
            return None
        source = str(manifest["source"])
        if source not in ("coacd", "single_hull", "box"):
            return None
        n_parts = int(manifest["n_parts"])
        with np.load(npz_path, allow_pickle=False) as data:
            parts: list[ConvexPart] = []
            for k in range(n_parts):
                parts.append(
                    ConvexPart(
                        normals=np.asarray(data[f"n_{k}"], dtype=np.float64),
                        offsets=np.asarray(data[f"d_{k}"], dtype=np.float64),
                        exterior_mask=np.asarray(data[f"e_{k}"], dtype=np.bool_),
                        centroid=np.asarray(data[f"c_{k}"], dtype=np.float64),
                        bounds_min=np.asarray(data[f"lo_{k}"], dtype=np.float64),
                        bounds_max=np.asarray(data[f"hi_{k}"], dtype=np.float64),
                    )
                )
        return ConvexPartDecomposition(
            parts=tuple(parts),
            source=source,  # type: ignore[arg-type]
            max_planes_per_part=int(manifest["max_planes_per_part"]),
            seam_planes_marked=int(manifest["seam_planes_marked"]),
            contact_tolerance=float(contact_tolerance),
            content_hash=content_hash,
        )
    except Exception:
        _log.debug("ignoring corrupt convex-parts cache entry %s", content_hash, exc_info=True)
        return None


def _save_cached_parts(cdir: Path, decomp: ConvexPartDecomposition) -> None:
    arrays: dict[str, NDArray] = {}
    for k, part in enumerate(decomp.parts):
        arrays[f"n_{k}"] = part.normals
        arrays[f"d_{k}"] = part.offsets
        arrays[f"e_{k}"] = part.exterior_mask
        arrays[f"c_{k}"] = part.centroid
        arrays[f"lo_{k}"] = part.bounds_min
        arrays[f"hi_{k}"] = part.bounds_max
    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    manifest = {
        "schema": CONVEX_PARTS_SCHEMA_VERSION,
        "content_hash": decomp.content_hash,
        "source": decomp.source,
        "n_parts": len(decomp.parts),
        "max_planes_per_part": decomp.max_planes_per_part,
        "seam_planes_marked": decomp.seam_planes_marked,
    }
    try:
        _atomic_write_bytes(cdir / f"{decomp.content_hash}.npz", buf.getvalue())
        _atomic_write_bytes(
            cdir / f"{decomp.content_hash}.json",
            json.dumps(manifest, sort_keys=True).encode("utf-8"),
        )
    except OSError:
        _log.debug("could not write convex-parts cache %s", decomp.content_hash, exc_info=True)


def decompose_convex_parts(
    vertices: NDArray[np.float64] | None,
    faces: NDArray[np.int64] | None = None,
    *,
    box_half_extents: NDArray[np.float64] | Sequence[float] | None = None,
    max_parts: int = DEFAULT_MAX_PARTS,
    max_planes: int = DEFAULT_MAX_PLANES,
    threshold: float = 0.05,
    seed: int = 0,
    contact_tolerance: float = DEFAULT_CONTACT_TOLERANCE_M,
    use_coacd: bool = True,
    cache_dir: Path | None = None,
    use_cache: bool = True,
) -> ConvexPartDecomposition:
    """Decompose a scaled object mesh into plane-reduced convex parts.

    Uses optional ``coacd`` when available and ``use_coacd=True``; otherwise
    gracefully falls back to a single plane-reduced convex hull (or analytic
    box if ``vertices`` is ``None``).
    """
    max_p = max(6, int(max_planes))
    max_k = max(1, int(max_parts))
    tol = float(contact_tolerance)
    if not math.isfinite(tol) or tol < 0.0:
        raise ValueError(f"contact_tolerance must be finite and >= 0, got {contact_tolerance!r}")

    if vertices is None:
        if box_half_extents is None:
            raise ValueError("either vertices or box_half_extents must be provided")
        half = np.asarray(box_half_extents, dtype=np.float64).reshape(3)
        part = _box_part(-half, half)
        return ConvexPartDecomposition(
            parts=(part,),
            source="box",
            max_planes_per_part=max_p,
            seam_planes_marked=0,
            contact_tolerance=tol,
            content_hash="",
        )

    verts = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    tris = (
        np.zeros((0, 3), dtype=np.int64)
        if faces is None
        else np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    )
    if verts.shape[0] == 0:
        raise ValueError("decompose_convex_parts requires non-empty vertices")

    has_coacd = bool(use_coacd and tris.shape[0] > 0 and coacd_available())
    coacd_ver = ""
    if has_coacd:
        try:
            import coacd

            coacd_ver = str(getattr(coacd, "__version__", "unknown"))
        except Exception:
            has_coacd = False

    content_hash = _parts_hash(
        verts,
        tris,
        max_parts=max_k,
        max_planes=max_p,
        threshold=float(threshold),
        seed=int(seed),
        use_coacd=has_coacd,
        coacd_ver=coacd_ver,
    )
    cdir = _convex_cache_dir(cache_dir) if use_cache else None
    if cdir is not None:
        cached = _load_cached_parts(cdir, content_hash, contact_tolerance=tol)
        if cached is not None:
            return cached

    parts_list: list[ConvexPart] = []
    part_verts_list: list[NDArray[np.float64]] = []
    source: Literal["coacd", "single_hull", "box"] = "single_hull"

    if has_coacd:
        try:
            import coacd

            if hasattr(coacd, "set_log_level"):
                coacd.set_log_level("error")
            mesh_in = coacd.Mesh(verts, tris)
            raw_parts = coacd.run_coacd(
                mesh_in,
                threshold=float(threshold),
                max_convex_hull=max_k,
                seed=int(seed),
            )
            for pv, _pf in raw_parts:
                pv_arr = np.asarray(pv, dtype=np.float64).reshape(-1, 3)
                if pv_arr.shape[0] >= 4:
                    parts_list.append(reduce_convex_hull_planes(pv_arr, max_planes=max_p))
                    part_verts_list.append(pv_arr)
            if parts_list:
                source = "coacd"
        except Exception:
            _log.warning("coacd decomposition failed; falling back to single hull", exc_info=True)
            parts_list.clear()
            part_verts_list.clear()

    if not parts_list:
        parts_list = [reduce_convex_hull_planes(verts, max_planes=max_p)]
        part_verts_list = [verts]
        source = "single_hull"

    marked_parts, seams = mark_internal_seam_planes(parts_list, part_verts_list)
    decomp = ConvexPartDecomposition(
        parts=marked_parts,
        source=source,
        max_planes_per_part=max_p,
        seam_planes_marked=seams,
        contact_tolerance=tol,
        content_hash=content_hash,
    )
    if cdir is not None:
        _save_cached_parts(cdir, decomp)
    return decomp
