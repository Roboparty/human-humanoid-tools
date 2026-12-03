"""Multi-process and concurrent shared-cache regressions for EphemeralCache."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from hhtools.core.hierarchy import Hierarchy
from hhtools.core.motion import Motion
from hhtools.core.scene import TerrainHeightfield
from hhtools.io import npz as _npz
from hhtools.services.motion_cache import EphemeralCache
from hhtools.services.motion_library import LibraryEntry


def _sample_motion(name: str = "clip") -> Motion:
    hierarchy = Hierarchy.from_parent_names(["pelvis", "spine"], [None, "pelvis"])
    positions = np.zeros((4, 2, 3), dtype=np.float32)
    positions[:, 1, 2] = 0.5
    quaternions = np.zeros((4, 2, 4), dtype=np.float32)
    quaternions[..., 3] = 1.0
    terrain = TerrainHeightfield(
        hf=np.zeros((4, 4), dtype=np.float32),
        hf_maxmin=np.zeros((4, 4, 2), dtype=np.float32),
        min_point=np.array([0.0, 0.0], dtype=np.float32),
        dx=0.5,
    )
    return Motion(
        name=name,
        hierarchy=hierarchy,
        positions=positions,
        quaternions=quaternions,
        framerate=30.0,
        up_axis="Z",
        source_format="bvh",
        meta={"source": "test"},
        terrain=terrain,
    )


def _entry(tmp_path: Path, stem: str = "walk_clip") -> LibraryEntry:
    source = tmp_path / "source" / f"{stem}.bvh"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text("HIERARCHY\n", encoding="utf-8")
    return LibraryEntry(
        dataset="test_dataset",
        folder_label="test",
        sequence_id=source.name,
        source_path=source,
    )


def test_concurrent_shared_cache_conversions_always_yield_complete_npz_and_terrain(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_dir = tmp_path / "shared-cache"
    save_dir = tmp_path / "save"
    entry = _entry(tmp_path)
    motion = _sample_motion(entry.stem)

    def fake_convert(self, _entry: LibraryEntry, progress_callback=None) -> Motion:
        return motion

    monkeypatch.setattr(EphemeralCache, "_convert", fake_convert)

    def worker(_index: int) -> tuple[int, bool]:
        cache = EphemeralCache.create(cache_dir=cache_dir, save_dir=save_dir)
        loaded = cache.load_motion(entry)
        return loaded.num_frames, loaded.terrain is not None

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(worker, range(16)))

    assert results == [(4, True)] * 16
    # No leftover temporary files after atomic replace.
    assert [p.name for p in cache_dir.iterdir() if p.name.endswith(".tmp")] == []


def test_load_motion_reconverts_when_exiting_peer_cleans_shared_cache_entry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_dir = tmp_path / "shared-cache"
    save_dir = tmp_path / "save"
    entry = _entry(tmp_path, stem="peer_cleanup_clip")
    motion = _sample_motion(entry.stem)
    convert_calls = 0

    def fake_convert(self, _entry: LibraryEntry, progress_callback=None) -> Motion:
        nonlocal convert_calls
        convert_calls += 1
        return motion

    monkeypatch.setattr(EphemeralCache, "_convert", fake_convert)

    first = EphemeralCache.create(cache_dir=cache_dir, save_dir=save_dir)
    second = EphemeralCache.create(cache_dir=cache_dir, save_dir=save_dir)

    cached_path = first.get(entry)
    assert cached_path.is_file()
    assert cached_path.with_suffix(".pkl").is_file()
    assert convert_calls == 1

    # Simulate ``first`` cleaning up its shared cache files right between
    # ``second.get(entry)`` returning the path and ``_npz.load_npz`` opening it.
    real_load_npz = _npz.load_npz
    simulated_race = False

    def racing_load_npz(path: str | Path, *args, **kwargs):
        nonlocal simulated_race
        if not simulated_race:
            simulated_race = True
            first.cleanup()
            assert not Path(path).exists()
        return real_load_npz(path, *args, **kwargs)

    monkeypatch.setattr(_npz, "load_npz", racing_load_npz)

    loaded = second.load_motion(entry)
    assert loaded.num_frames == 4
    assert loaded.terrain is not None
    assert convert_calls == 2
    assert cached_path.is_file()
    assert cached_path.with_suffix(".pkl").is_file()

    second.cleanup()
    assert not cached_path.exists()
    assert not cached_path.with_suffix(".pkl").exists()


def test_load_motion_retries_when_peer_unlinks_terrain_sidecar_during_npz_read(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_dir = tmp_path / "shared-cache"
    save_dir = tmp_path / "save"
    entry = _entry(tmp_path, stem="sidecar_race_clip")
    motion = _sample_motion(entry.stem)
    convert_calls = 0

    def fake_convert(self, _entry: LibraryEntry, progress_callback=None) -> Motion:
        nonlocal convert_calls
        convert_calls += 1
        return motion

    monkeypatch.setattr(EphemeralCache, "_convert", fake_convert)

    first = EphemeralCache.create(cache_dir=cache_dir, save_dir=save_dir)
    second = EphemeralCache.create(cache_dir=cache_dir, save_dir=save_dir)

    cached_path = first.get(entry)
    assert cached_path.with_suffix(".pkl").is_file()
    assert convert_calls == 1

    real_load_npz = _npz.load_npz
    simulated_race = False

    def racing_load_npz(path: str | Path, *args, **kwargs):
        nonlocal simulated_race
        if not simulated_race:
            simulated_race = True
            # Simulate peer unlinking sidecar after NPZ was opened: load_npz
            # returns a Motion without terrain instead of raising FileNotFoundError.
            Path(path).with_suffix(".pkl").unlink()
            loaded = real_load_npz(path, *args, **kwargs)
            assert loaded.terrain is None
            Path(path).unlink(missing_ok=True)
            return loaded
        return real_load_npz(path, *args, **kwargs)

    monkeypatch.setattr(_npz, "load_npz", racing_load_npz)

    loaded = second.load_motion(entry)
    assert loaded.terrain is not None
    assert convert_calls == 2
    second.cleanup()


def test_cleanup_preserves_terrain_sidecar_when_npz_unlink_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_dir = tmp_path / "shared-cache"
    save_dir = tmp_path / "save"
    entry = _entry(tmp_path, stem="locked_npz_clip")
    motion = _sample_motion(entry.stem)

    monkeypatch.setattr(
        EphemeralCache,
        "_convert",
        lambda self, _entry, progress_callback=None: motion,
    )

    cache = EphemeralCache.create(cache_dir=cache_dir, save_dir=save_dir)
    cached_path = cache.get(entry)
    sidecar_path = cached_path.with_suffix(".pkl")
    assert cached_path.is_file()
    assert sidecar_path.is_file()

    real_unlink = Path.unlink

    def locked_npz_unlink(self: Path, missing_ok: bool = False) -> None:
        if self == cached_path:
            raise PermissionError("simulated Windows open-file lock on NPZ")
        real_unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", locked_npz_unlink)

    cache.cleanup()
    # Because the NPZ could not be deleted, its matching terrain sidecar must
    # remain on disk so subsequent reads never observe a terrain-less NPZ.
    assert cached_path.is_file()
    assert sidecar_path.is_file()


def test_cleanup_never_deletes_rebuilt_peer_terrain_sidecar_and_load_self_heals(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_dir = tmp_path / "shared-cache"
    save_dir = tmp_path / "save"
    entry = _entry(tmp_path, stem="rebuild_race_clip")
    motion = _sample_motion(entry.stem)

    monkeypatch.setattr(
        EphemeralCache,
        "_convert",
        lambda self, _entry, progress_callback=None: motion,
    )

    first = EphemeralCache.create(cache_dir=cache_dir, save_dir=save_dir)
    second = EphemeralCache.create(cache_dir=cache_dir, save_dir=save_dir)

    cached_path = first.get(entry)
    sidecar_path = cached_path.with_suffix(".pkl")
    assert cached_path.is_file()
    assert sidecar_path.is_file()

    # Peer B forces a rebuild (producing brand-new NPZ & PKL files/inodes).
    second.get(entry, force_rebuild=True)
    # Peer A exits and cleans up its stale written set; it must NOT delete B's
    # newer NPZ or PKL.
    first.cleanup()
    assert cached_path.is_file()
    assert sidecar_path.is_file()
    assert second.load_motion(entry).terrain is not None

    # Even if an external actor deletes only the sidecar while leaving the NPZ,
    # load_motion() detects the missing expected terrain sidecar and self-heals.
    sidecar_path.unlink()
    healed = second.load_motion(entry)
    assert healed.terrain is not None
    assert sidecar_path.is_file()
    second.cleanup()


def test_save_npz_overwrite_failure_preserves_prior_motion_and_terrain_pair(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "paired.npz"
    motion_a = _sample_motion("motion_a")
    motion_a.terrain.hf[:] = 1.25  # type: ignore[union-attr]
    _npz.save_npz(motion_a, target)

    motion_b = _sample_motion("motion_b")
    motion_b.terrain.hf[:] = 9.5  # type: ignore[union-attr]

    def fail_savez(*_args, **_kwargs):
        raise OSError("simulated disk full during NPZ write")

    monkeypatch.setattr(np, "savez_compressed", fail_savez)
    with pytest.raises(OSError, match="simulated disk full"):
        _npz.save_npz(motion_b, target)

    restored = _npz.load_npz(target)
    assert restored.name == "motion_a"
    assert restored.terrain is not None
    assert float(restored.terrain.hf[0, 0]) == pytest.approx(1.25)


def test_save_npz_preserves_extension_and_existing_file_permissions(tmp_path: Path) -> None:
    import os
    import stat

    motion = _sample_motion("ext_perm")
    stem_target = tmp_path / "clip"
    _npz.save_npz(motion, stem_target)
    assert not stem_target.exists()
    assert (tmp_path / "clip.npz").is_file()
    assert (tmp_path / "clip.pkl").is_file()

    other_ext = tmp_path / "clip.v1"
    _npz.save_npz(motion, other_ext)
    assert not other_ext.exists()
    assert (tmp_path / "clip.v1.npz").is_file()
    assert (tmp_path / "clip.v1.pkl").is_file()

    if os.name != "nt":
        npz_path = tmp_path / "clip.npz"
        pkl_path = tmp_path / "clip.pkl"
        npz_path.chmod(0o600)
        pkl_path.chmod(0o600)
        _npz.save_npz(motion, npz_path)
        assert stat.S_IMODE(npz_path.stat().st_mode) == 0o600
        assert stat.S_IMODE(pkl_path.stat().st_mode) == 0o600


def test_shared_cache_isolates_same_dataset_and_stem_from_distinct_source_dirs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache_dir = tmp_path / "shared-cache"
    save_dir = tmp_path / "save"
    src_a = tmp_path / "dir_a" / "walk.bvh"
    src_b = tmp_path / "dir_b" / "walk.bvh"
    src_a.parent.mkdir(parents=True)
    src_b.parent.mkdir(parents=True)
    src_a.write_text("A\n", encoding="utf-8")
    src_b.write_text("B\n", encoding="utf-8")
    entry_a = LibraryEntry(
        dataset="test_dataset",
        folder_label="test",
        sequence_id="walk.bvh",
        source_path=src_a,
    )
    entry_b = LibraryEntry(
        dataset="test_dataset",
        folder_label="test",
        sequence_id="walk.bvh",
        source_path=src_b,
    )
    assert entry_a.cache_name != entry_b.cache_name

    def fake_convert(self, entry: LibraryEntry, progress_callback=None) -> Motion:
        return _sample_motion(entry.source_path.parent.name)

    monkeypatch.setattr(EphemeralCache, "_convert", fake_convert)
    cache = EphemeralCache.create(cache_dir=cache_dir, save_dir=save_dir)
    try:
        assert cache.load_motion(entry_a).name == "dir_a"
        assert cache.load_motion(entry_b).name == "dir_b"
    finally:
        cache.cleanup()
