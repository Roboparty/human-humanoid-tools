from __future__ import annotations

import errno
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import BinaryIO

import pytest

from hhtools.contracts import ErrorStage
from hhtools.services import runtime_lease as lease_module
from hhtools.services.runtime_lease import (
    AgentRuntimeLease,
    RuntimeLeaseError,
    normalize_owner_id,
)


def _assert_sanitized_contention(error: RuntimeLeaseError, data_dir: Path) -> None:
    assert error.code == "RUNTIME_ALREADY_ACTIVE"
    assert error.api_error.stage is ErrorStage.ADMISSION
    assert error.api_error.retryable is True
    assert str(data_dir) not in str(error)
    assert str(data_dir) not in error.api_error.model_dump_json()


def _acquire_legacy_exclusive_lock(data_dir: Path) -> BinaryIO:
    """Acquire the pre-ownership exclusive lock on ``.agent-runtime.lock``."""

    stream = lease_module._open_compat_lock_file(data_dir)  # noqa: SLF001
    try:
        stream.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)  # type: ignore[attr-defined]
        else:
            fcntl = lease_module._fcntl_module()  # noqa: SLF001
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except Exception:
        stream.close()
        raise
    return stream


def _release_legacy_exclusive_lock(stream: BinaryIO) -> None:
    try:
        stream.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)  # type: ignore[attr-defined]
        else:
            fcntl = lease_module._fcntl_module()  # noqa: SLF001
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
    except OSError:
        pass
    finally:
        stream.close()


def test_compatible_runtimes_coexist_track_liveness_and_clean_up_owner_files(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "agent-data"
    first = AgentRuntimeLease.acquire(data_dir)
    second = AgentRuntimeLease.acquire(data_dir)
    try:
        assert first.held is True
        assert second.held is True
        assert first.owner_id != second.owner_id
        # Holding the shared compatibility lock proves no legacy exclusive
        # runtime is active, so both compatible runtimes can recover legacy
        # unowned jobs even if the first exits before recovery runs.
        assert first.can_recover_unowned is True
        assert second.can_recover_unowned is True
        assert first.is_owner_alive(first.owner_id) is True
        assert first.is_owner_alive(second.owner_id) is True
        assert second.is_owner_alive(first.owner_id) is True
        assert second.is_owner_alive(second.owner_id) is True

        # Owner lock filenames must avoid ':' so Windows NTFS accepts them.
        owner_files = list((data_dir / "owners").glob("*.lock"))
        assert len(owner_files) == 2
        assert all(":" not in path.name for path in owner_files)

        first.release()
        first.release()
        assert first.held is False
        assert first.can_recover_unowned is False
        assert second.can_recover_unowned is True
        assert second.is_owner_alive(first.owner_id) is False
        assert second.is_owner_alive(second.owner_id) is True
    finally:
        first.release()
        second.release()

    assert list((data_dir / "owners").glob("*.lock")) == []
    with AgentRuntimeLease.acquire(data_dir) as third:
        assert third.held is True
        assert third.can_recover_unowned is True
    assert third.held is False


def test_legacy_exclusive_lock_blocks_new_runtime_and_shared_lease_blocks_legacy(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "agent-data"

    # Direction 1: older runtime holding an exclusive lock blocks new runtimes.
    legacy_stream = _acquire_legacy_exclusive_lock(data_dir)
    try:
        with pytest.raises(RuntimeLeaseError) as captured:
            AgentRuntimeLease.acquire(data_dir, retry_timeout=0.05)
        _assert_sanitized_contention(captured.value, data_dir)
    finally:
        _release_legacy_exclusive_lock(legacy_stream)

    # Direction 2: a live compatible runtime holds a shared lock, blocking legacy EX.
    with AgentRuntimeLease.acquire(data_dir) as modern:
        assert modern.held is True
        with pytest.raises(OSError) as legacy_error:
            _acquire_legacy_exclusive_lock(data_dir)
        assert lease_module._is_contention(legacy_error.value)  # noqa: SLF001


def test_brief_exclusive_startup_lock_succeeds_within_retry_window(tmp_path: Path) -> None:
    data_dir = tmp_path / "agent-data"
    legacy_stream = _acquire_legacy_exclusive_lock(data_dir)

    def release_soon() -> None:
        time.sleep(0.12)
        _release_legacy_exclusive_lock(legacy_stream)

    releaser = threading.Thread(target=release_soon, daemon=True)
    releaser.start()
    try:
        with AgentRuntimeLease.acquire(data_dir, retry_timeout=2.0) as lease:
            assert lease.held is True
            assert lease.can_recover_unowned is True
    finally:
        releaser.join(timeout=2.0)


def test_child_process_crash_marks_owner_dead_and_removes_stale_lock_file(
    tmp_path: Path,
) -> None:
    data_dir = tmp_path / "agent-data"
    ready_file = tmp_path / "child-ready"
    child_program = """
import sys
import time
from pathlib import Path

from hhtools.services.runtime_lease import AgentRuntimeLease

lease = AgentRuntimeLease.acquire(Path(sys.argv[1]))
Path(sys.argv[2]).write_text(lease.owner_id, encoding="utf-8")
while True:
    time.sleep(1)
"""
    process = subprocess.Popen(
        [sys.executable, "-c", child_program, str(data_dir), str(ready_file)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        ready_deadline = time.monotonic() + 10.0
        while not ready_file.is_file():
            if process.poll() is not None:
                assert process.stderr is not None
                raise AssertionError(
                    f"lease child exited before readiness: {process.stderr.read()}"
                )
            if time.monotonic() >= ready_deadline:
                raise AssertionError("lease child did not become ready")
            time.sleep(0.05)

        child_owner_id = ready_file.read_text(encoding="utf-8").strip()

        # Parent runtime coexists with the live child and observes it as alive.
        with AgentRuntimeLease.acquire(data_dir) as parent:
            assert parent.can_recover_unowned is True
            assert parent.is_owner_alive(child_owner_id) is True

            process.kill()
            process.wait(timeout=10)

            deadline = time.monotonic() + 5.0
            while parent.is_owner_alive(child_owner_id):
                if time.monotonic() >= deadline:
                    raise AssertionError("killed child owner was still reported alive")
                time.sleep(0.05)

            stale_lock = (
                data_dir
                / "owners"
                / lease_module._owner_lock_filename(child_owner_id)  # noqa: SLF001
            )
            assert not stale_lock.exists()
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10)
        if process.stderr is not None:
            process.stderr.close()


def test_owner_id_validation_and_windows_lock_dispatch(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert normalize_owner_id("runtime:abc123_def-4") == "runtime:abc123_def-4"
    for invalid in ("", "other:abc", "runtime:../escape", "runtime:a/b", "runtime:a.b"):
        with pytest.raises(ValueError):
            normalize_owner_id(invalid)

    # Exercise the Win32 LockFileEx / UnlockFileEx dispatch without requiring Windows.
    calls: list[tuple[str, int]] = []

    def fake_lock_file_ex(_handle, flags, _reserved, _low, _high, _overlapped) -> int:
        calls.append(("lock", int(flags)))
        return 1

    def fake_unlock_file_ex(_handle, _reserved, _low, _high, _overlapped) -> int:
        calls.append(("unlock", 0))
        return 1

    fake_kernel32 = SimpleNamespace(
        LockFileEx=fake_lock_file_ex,
        UnlockFileEx=fake_unlock_file_ex,
    )

    monkeypatch.setattr(lease_module.os, "name", "nt")
    monkeypatch.setattr(lease_module, "_windows_kernel32", lambda: fake_kernel32)
    monkeypatch.setattr(lease_module, "_win_handle", lambda _stream: 12345)

    sample = tmp_path / "sample.lock"
    sample.write_bytes(b"")
    with sample.open("r+b", buffering=0) as stream:
        lease_module._lock_shared(stream)  # noqa: SLF001
        lease_module._lock_exclusive(stream)  # noqa: SLF001
        lease_module._unlock(stream)  # noqa: SLF001

    assert calls == [
        ("lock", lease_module._LOCKFILE_FAIL_IMMEDIATELY),
        (
            "lock",
            lease_module._LOCKFILE_EXCLUSIVE_LOCK | lease_module._LOCKFILE_FAIL_IMMEDIATELY,
        ),
        ("unlock", 0),
    ]


def test_probe_owner_lock_treats_unexpected_os_error_conservatively_as_alive(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir = tmp_path / "agent-data"
    with AgentRuntimeLease.acquire(data_dir) as lease:
        # Missing owner file is dead.
        assert lease.is_owner_alive("runtime:missing123") is False

        def fail_open(*_args, **_kwargs):
            raise OSError(errno.EIO, "simulated transient I/O error")

        monkeypatch.setattr(lease_module, "_open_file", fail_open)
        assert lease.is_owner_alive("runtime:transient123") is True


def test_probe_owner_lock_handles_owners_dir_permission_error_on_is_symlink(
    tmp_path: Path,
) -> None:
    if os.name == "nt" or os.geteuid() == 0:
        pytest.skip("POSIX non-root directory traversal permissions required")
    data_dir = tmp_path / "agent-data"
    with AgentRuntimeLease.acquire(data_dir) as lease:
        owners_dir = data_dir / "owners"
        owners_dir.chmod(0o000)
        try:
            # Python 3.12 raises PermissionError from owner_path.is_symlink()
            # when owners/ is not traversable; probe must treat owner as alive.
            assert lease.is_owner_alive("runtime:unreadable123") is True
        finally:
            owners_dir.chmod(0o700)


def test_stale_owner_sweep_only_removes_aged_runtime_lock_files(tmp_path: Path) -> None:
    data_dir = tmp_path / "agent-data"
    owners_dir = data_dir / "owners"
    owners_dir.mkdir(parents=True)
    unrelated = owners_dir / "download.lock"
    unrelated.write_bytes(b"")
    stale_runtime = owners_dir / "runtime-stale123.lock"
    stale_runtime.write_bytes(b"")
    fresh_runtime = owners_dir / "runtime-fresh456.lock"
    fresh_runtime.write_bytes(b"")

    old_time = time.time() - 300.0
    os.utime(unrelated, (old_time, old_time))
    os.utime(stale_runtime, (old_time, old_time))

    with AgentRuntimeLease.acquire(data_dir) as lease:
        assert lease.held is True
        assert unrelated.is_file()
        assert not stale_runtime.exists()
        assert fresh_runtime.is_file()


def test_slow_stale_owner_sweep_never_blocks_sibling_compatible_starter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir = tmp_path / "agent-data"
    sweep_started = threading.Event()
    release_sweep = threading.Event()
    real_sweep = lease_module._sweep_stale_owner_locks  # noqa: SLF001

    def slow_first_sweep(owners_dir: Path, **kwargs):
        if not sweep_started.is_set():
            sweep_started.set()
            assert release_sweep.wait(timeout=5.0)
        return real_sweep(owners_dir, **kwargs)

    monkeypatch.setattr(lease_module, "_sweep_stale_owner_locks", slow_first_sweep)
    first_holder: list[AgentRuntimeLease] = []

    def start_first() -> None:
        first_holder.append(AgentRuntimeLease.acquire(data_dir, retry_timeout=1.0))

    worker = threading.Thread(target=start_first, daemon=True)
    worker.start()
    try:
        assert sweep_started.wait(timeout=2.0)
        # Because compatible runtimes acquire a shared compatibility lock
        # directly, a slow startup sweep in the first runtime never causes a
        # sibling runtime to fail with RUNTIME_ALREADY_ACTIVE.
        with AgentRuntimeLease.acquire(data_dir, retry_timeout=0.05) as second:
            assert second.held is True
            assert second.can_recover_unowned is True
    finally:
        release_sweep.set()
        worker.join(timeout=5.0)
        for lease in first_holder:
            lease.release()


def test_symlinked_owners_directory_is_rejected(tmp_path: Path) -> None:
    if os.name == "nt":
        pytest.skip("symlink creation requires elevated privileges on Windows")
    data_dir = tmp_path / "agent-data"
    data_dir.mkdir(parents=True)
    outside = tmp_path / "outside"
    outside.mkdir()
    (data_dir / "owners").symlink_to(outside)

    with pytest.raises(RuntimeLeaseError) as captured:
        AgentRuntimeLease.acquire(data_dir, retry_timeout=0.05)
    assert captured.value.code == "RUNTIME_LEASE_UNAVAILABLE"


def test_owner_dir_permission_error_fails_fast_as_unavailable_not_already_active(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir = tmp_path / "agent-data"

    def deny_owner_lock(_data_dir: Path, _owner_id: str):
        raise PermissionError(errno.EACCES, "owners dir is read-only")

    monkeypatch.setattr(lease_module, "_acquire_owner_lock", deny_owner_lock)

    started = time.monotonic()
    with pytest.raises(RuntimeLeaseError) as captured:
        AgentRuntimeLease.acquire(data_dir, retry_timeout=5.0)
    elapsed = time.monotonic() - started

    assert captured.value.code == "RUNTIME_LEASE_UNAVAILABLE"
    assert captured.value.api_error.retryable is False
    assert elapsed < 1.0
