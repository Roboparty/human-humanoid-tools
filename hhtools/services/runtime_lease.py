"""Cross-process runtime membership and per-owner liveness leases for Agent data.

Multiple compatible HHTools runtimes (for example, several Codex MCP sessions
or an MCP server alongside the fallback WebUI) may share one Agent data
directory concurrently.  Coordination uses two advisory OS locks:

1. **Compatibility lock** (``.agent-runtime.lock``):
   Older HHTools versions take an exclusive lock and blindly mark every active
   job interrupted on startup.  Compatible runtimes acquire a shared lock for
   the entire process lifetime, retrying briefly if another process holds an
   exclusive lock.  Any legacy exclusive runtime is therefore blocked while
   compatible runtimes are active, and vice versa, while compatible sibling
   runtimes never block one another—and holding the shared compatibility lock
   proves no legacy exclusive runtime is alive.

2. **Per-runtime owner lock** (``owners/runtime-<id>.lock``):
   Each runtime allocates a unique ``owner_id`` (``runtime:<hex>``) and holds
   an exclusive OS lock on its own owner file for its entire lifetime.  Other
   runtimes probe that file non-blockingly to decide whether a job's owner is
   still alive.  POSIX uses ``flock`` (per open-file description) and Windows
   uses ``LockFileEx`` (per file handle), so even same-process probes observe
   live owners accurately and process crashes—including ``SIGKILL``—release the
   lock automatically.
"""

from __future__ import annotations

import ctypes
import errno
import importlib
import logging
import os
import re
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import TracebackType
from typing import Any, BinaryIO, Self

from hhtools.contracts import ApiError, ErrorStage

_log = logging.getLogger(__name__)

_LOCK_FILENAME = ".agent-runtime.lock"
_OWNERS_DIRNAME = "owners"
_DEFAULT_RETRY_TIMEOUT_SECONDS = 5.0
_STALE_OWNER_MIN_AGE_SECONDS = 60.0
_STALE_OWNER_SWEEP_BUDGET_SECONDS = 0.25
_OWNER_ID_PATTERN = re.compile(r"^runtime:[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
_OWNER_LOCK_FILENAME_PATTERN = re.compile(r"^runtime-[A-Za-z0-9][A-Za-z0-9_-]{0,127}\.lock$")
_SCOPED_OWNER_ID_PATTERN = re.compile(r"^[a-z][a-z0-9_-]{0,31}:[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
_CONTENTION_ERRNOS = frozenset({errno.EACCES, errno.EAGAIN, errno.EDEADLK})
_WINDOWS_CONTENTION_ERRORS = frozenset({32, 33})

# Win32 LockFileEx flags.
_LOCKFILE_FAIL_IMMEDIATELY = 0x00000001
_LOCKFILE_EXCLUSIVE_LOCK = 0x00000002

_IN_PROCESS_LOCKS_GUARD = threading.Lock()
_IN_PROCESS_LOCKS: dict[Path, threading.Lock] = {}


class RuntimeLeaseError(RuntimeError):
    """Expected, transport-neutral failure to acquire runtime ownership."""

    def __init__(self, error: ApiError) -> None:
        self.error = error
        super().__init__(f"{error.code}: {error.message}")

    @property
    def api_error(self) -> ApiError:
        """Return the versioned public error without exposing the lock path."""

        return self.error

    @property
    def code(self) -> str:
        """Return the stable machine code without requiring message parsing."""

        return self.error.code


def normalize_owner_id(value: str) -> str:
    """Validate and return a portable runtime owner identifier."""

    if not isinstance(value, str) or _OWNER_ID_PATTERN.fullmatch(value) is None:
        raise ValueError("invalid runtime owner identifier")
    return value


def _owner_lock_filename(owner_id: str) -> str:
    """Map a validated owner_id to a POSIX- and Windows-safe lock filename."""

    normalized = normalize_owner_id(owner_id)
    # Replace ':' with '-' because ':' is illegal in Windows NTFS filenames.
    return f"{normalized.replace(':', '-')}.lock"


def _error(code: str, message: str, *, retryable: bool) -> RuntimeLeaseError:
    return RuntimeLeaseError(
        ApiError(
            code=code,
            message=message,
            retryable=retryable,
            stage=ErrorStage.ADMISSION,
        )
    )


def _already_active_error() -> RuntimeLeaseError:
    return _error(
        "RUNTIME_ALREADY_ACTIVE",
        "An older HHTools runtime holds exclusive ownership of the Agent data directory.",
        retryable=True,
    )


def _unavailable_error() -> RuntimeLeaseError:
    return _error(
        "RUNTIME_LEASE_UNAVAILABLE",
        "HHTools could not establish runtime ownership for the Agent data directory.",
        retryable=False,
    )


def _is_contention(error: OSError) -> bool:
    return error.errno in _CONTENTION_ERRNOS or getattr(error, "winerror", None) in (
        _WINDOWS_CONTENTION_ERRORS
    )


def _fcntl_module() -> Any:
    """Load the POSIX-only module without applying Windows stub types."""

    return importlib.import_module("fcntl")


class _WinOverlapped(ctypes.Structure):
    """Minimal Win32 OVERLAPPED structure for byte-range LockFileEx calls."""

    _fields_ = [
        ("Internal", ctypes.c_void_p),
        ("InternalHigh", ctypes.c_void_p),
        ("Offset", ctypes.c_uint32),
        ("OffsetHigh", ctypes.c_uint32),
        ("hEvent", ctypes.c_void_p),
    ]


_win_kernel32: Any | None = None


def _windows_kernel32() -> Any:
    """Load kernel32 with 64-bit-safe prototypes for LockFileEx/UnlockFileEx."""

    global _win_kernel32  # noqa: PLW0603 - lazy singleton for Win32 DLL handle
    if _win_kernel32 is not None:
        return _win_kernel32
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    kernel32.LockFileEx.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(_WinOverlapped),
    ]
    kernel32.LockFileEx.restype = ctypes.c_int
    kernel32.UnlockFileEx.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(_WinOverlapped),
    ]
    kernel32.UnlockFileEx.restype = ctypes.c_int
    _win_kernel32 = kernel32
    return kernel32


def _win_handle(stream: BinaryIO) -> int:
    import msvcrt

    return int(msvcrt.get_osfhandle(stream.fileno()))  # type: ignore[attr-defined]


def _win_raise_last_error() -> None:
    winerror = ctypes.get_last_error()  # type: ignore[attr-defined]
    raise ctypes.WinError(winerror)  # type: ignore[attr-defined]


def _lock_exclusive(stream: BinaryIO) -> None:
    stream.seek(0)
    if os.name == "nt":
        kernel32 = _windows_kernel32()
        overlapped = _WinOverlapped()
        ok = kernel32.LockFileEx(
            _win_handle(stream),
            _LOCKFILE_EXCLUSIVE_LOCK | _LOCKFILE_FAIL_IMMEDIATELY,
            0,
            1,
            0,
            ctypes.byref(overlapped),
        )
        if not ok:
            _win_raise_last_error()
        return

    fcntl = _fcntl_module()
    fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)


def _lock_shared(stream: BinaryIO) -> None:
    stream.seek(0)
    if os.name == "nt":
        kernel32 = _windows_kernel32()
        overlapped = _WinOverlapped()
        ok = kernel32.LockFileEx(
            _win_handle(stream),
            _LOCKFILE_FAIL_IMMEDIATELY,
            0,
            1,
            0,
            ctypes.byref(overlapped),
        )
        if not ok:
            _win_raise_last_error()
        return

    fcntl = _fcntl_module()
    fcntl.flock(stream.fileno(), fcntl.LOCK_SH | fcntl.LOCK_NB)


def _unlock(stream: BinaryIO) -> None:
    stream.seek(0)
    if os.name == "nt":
        kernel32 = _windows_kernel32()
        overlapped = _WinOverlapped()
        ok = kernel32.UnlockFileEx(
            _win_handle(stream),
            0,
            1,
            0,
            ctypes.byref(overlapped),
        )
        if not ok:
            _win_raise_last_error()
        return

    fcntl = _fcntl_module()
    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _close_quietly(stream: BinaryIO | None) -> None:
    if stream is None:
        return
    try:
        stream.close()
    except OSError:
        pass


def _release_stream(stream: BinaryIO | None, *, unlink_path: Path | None = None) -> None:
    """Release an OS lock and close its stream, optionally unlinking its file."""

    if stream is None:
        return
    if os.name != "nt" and unlink_path is not None:
        # On POSIX, unlinking before releasing/closing while still holding the
        # exclusive lock prevents any peer from observing an unlocked file.
        try:
            unlink_path.unlink(missing_ok=True)
        except OSError:
            pass
    try:
        _unlock(stream)
    except OSError:
        # Closing the descriptor is the authoritative OS release path.
        pass
    finally:
        _close_quietly(stream)
    if os.name == "nt" and unlink_path is not None:
        try:
            unlink_path.unlink(missing_ok=True)
        except OSError:
            pass


def _open_file(path: Path, *, flags: int, mode: int = 0o600) -> BinaryIO:
    descriptor = os.open(path, flags, mode)
    try:
        return os.fdopen(descriptor, "r+b", buffering=0)
    except Exception:
        os.close(descriptor)
        raise


def _process_lock_for(path: Path) -> threading.Lock:
    key = path.resolve()
    with _IN_PROCESS_LOCKS_GUARD:
        lock = _IN_PROCESS_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _IN_PROCESS_LOCKS[key] = lock
        return lock


@contextmanager
def advisory_exclusive_lock(
    lock_path: str | os.PathLike[str],
    *,
    timeout: float | None = 30.0,
) -> Iterator[None]:
    """Serialize threads and processes on a non-symlink advisory lock file."""

    path = Path(lock_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        raise OSError(errno.ELOOP, "lock file cannot be a symlink")
    process_lock = _process_lock_for(path)
    deadline = None if timeout is None else time.monotonic() + max(0.0, float(timeout))
    acquired_local = (
        process_lock.acquire()
        if deadline is None
        else process_lock.acquire(timeout=max(0.0, deadline - time.monotonic()))
    )
    if not acquired_local:
        raise TimeoutError(f"timed out waiting for advisory lock {path.name}")

    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOINHERIT", 0) | getattr(os, "O_NOFOLLOW", 0)
    stream: BinaryIO | None = None
    try:
        stream = _open_file(path, flags=flags)
        delay = 0.005
        while True:
            try:
                _lock_exclusive(stream)
                break
            except OSError as error:
                if not _is_contention(error):
                    raise
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError(
                            f"timed out waiting for advisory lock {path.name}"
                        ) from error
                    time.sleep(min(delay, remaining))
                else:
                    time.sleep(delay)
                delay = min(delay * 1.5, 0.05)
        yield
    finally:
        try:
            _release_stream(stream)
        finally:
            process_lock.release()


@contextmanager
def try_advisory_exclusive_lock(lock_path: str | os.PathLike[str]) -> Iterator[bool]:
    """Non-blockingly try to acquire an exclusive lock; yield whether acquired."""

    path = Path(lock_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_symlink():
        yield False
        return
    process_lock = _process_lock_for(path)
    if not process_lock.acquire(blocking=False):
        yield False
        return

    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOINHERIT", 0) | getattr(os, "O_NOFOLLOW", 0)
    stream: BinaryIO | None = None
    acquired = False
    try:
        try:
            stream = _open_file(path, flags=flags)
            _lock_exclusive(stream)
            acquired = True
        except OSError as error:
            if not _is_contention(error):
                _log.warning("advisory try-lock failed for %s", path.name, exc_info=True)
            _close_quietly(stream)
            stream = None
        yield acquired
    finally:
        try:
            if acquired:
                _release_stream(stream)
            else:
                _close_quietly(stream)
        finally:
            process_lock.release()


def _open_compat_lock_file(data_dir: Path) -> BinaryIO:
    data_dir.mkdir(parents=True, exist_ok=True)
    flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOINHERIT", 0)
    # Refuse a pre-existing symlink where the platform can enforce this in the
    # same system call.  The file never contains host paths or process data.
    flags |= getattr(os, "O_NOFOLLOW", 0)
    return _open_file(data_dir / _LOCK_FILENAME, flags=flags)


def _ensure_owners_dir(owners_dir: Path) -> Path:
    if owners_dir.is_symlink():
        raise OSError(errno.ELOOP, "owners directory cannot be a symlink")
    owners_dir.mkdir(parents=True, exist_ok=True)
    if owners_dir.is_symlink():
        raise OSError(errno.ELOOP, "owners directory cannot be a symlink")
    return owners_dir


def _scoped_owner_lock_filename(owner_id: str) -> str:
    if not isinstance(owner_id, str) or _SCOPED_OWNER_ID_PATTERN.fullmatch(owner_id) is None:
        raise ValueError("invalid scoped owner identifier")
    return f"{owner_id.replace(':', '-')}.lock"


def _acquire_owner_lock_in_dir(owners_dir: Path, owner_id: str) -> tuple[BinaryIO, Path]:
    safe_dir = _ensure_owners_dir(owners_dir)
    owner_path = safe_dir / _scoped_owner_lock_filename(owner_id)
    flags = (
        os.O_RDWR
        | os.O_CREAT
        | os.O_EXCL
        | getattr(os, "O_NOINHERIT", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    stream = _open_file(owner_path, flags=flags)
    try:
        _lock_exclusive(stream)
        if os.name != "nt":
            fd_stat = os.fstat(stream.fileno())
            path_stat = owner_path.stat()
            if fd_stat.st_dev != path_stat.st_dev or fd_stat.st_ino != path_stat.st_ino:
                raise OSError(errno.EAGAIN, "owner lock file was replaced before locking")
    except Exception:
        _close_quietly(stream)
        try:
            owner_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return stream, owner_path


def _acquire_owner_lock(data_dir: Path, owner_id: str) -> tuple[BinaryIO, Path]:
    normalize_owner_id(owner_id)
    return _acquire_owner_lock_in_dir(data_dir / _OWNERS_DIRNAME, owner_id)


def _sweep_stale_owner_locks(
    owners_dir: Path,
    *,
    filename_pattern: re.Pattern[str] = _OWNER_LOCK_FILENAME_PATTERN,
    skip_name: str | None = None,
    min_age_seconds: float = _STALE_OWNER_MIN_AGE_SECONDS,
    max_duration: float = _STALE_OWNER_SWEEP_BUDGET_SECONDS,
) -> None:
    """Best-effort, bounded cleanup of abandoned owner lock files.

    Runs only while holding the shared compatibility lock (never blocking
    compatible sibling starters) and only touches files matching this module's
    exact owner-lock naming convention that are older than ``min_age_seconds``.
    """

    try:
        if owners_dir.is_symlink() or not owners_dir.is_dir():
            return
        scan_ctx = os.scandir(owners_dir)
    except OSError:
        return
    open_flags = os.O_RDWR | getattr(os, "O_NOINHERIT", 0) | getattr(os, "O_NOFOLLOW", 0)
    deadline = time.monotonic() + max(0.0, float(max_duration))
    now_wall = time.time()
    with scan_ctx as entries:
        for entry in entries:
            if time.monotonic() >= deadline:
                return
            name = entry.name
            if name == skip_name or filename_pattern.fullmatch(name) is None:
                continue
            try:
                if entry.is_symlink():
                    continue
                if min_age_seconds > 0:
                    age = now_wall - entry.stat(follow_symlinks=False).st_mtime
                    if age < min_age_seconds:
                        continue
                entry_path = Path(entry.path)
                stream = _open_file(entry_path, flags=open_flags)
            except OSError:
                continue
            try:
                _lock_exclusive(stream)
            except OSError:
                _close_quietly(stream)
                continue
            _release_stream(stream, unlink_path=entry_path)


def _probe_owner_lock_in_dir(owners_dir: Path, owner_id: str, *, strict_runtime: bool) -> bool:
    """Return True if ``owner_id`` still holds its OS lock, False if exited.

    Unexpected non-contention OS errors conservatively return ``True`` so a
    transient filesystem error never causes a live job to be marked interrupted.
    """

    try:
        filename = (
            _owner_lock_filename(owner_id)
            if strict_runtime
            else _scoped_owner_lock_filename(owner_id)
        )
    except ValueError:
        return False
    owner_path = owners_dir / filename
    open_flags = os.O_RDWR | getattr(os, "O_NOINHERIT", 0) | getattr(os, "O_NOFOLLOW", 0)
    try:
        if owners_dir.is_symlink() or owner_path.is_symlink():
            _log.warning("refusing to probe symlinked owner lock for %s", owner_id)
            return True
        stream = _open_file(owner_path, flags=open_flags)
    except FileNotFoundError:
        return False
    except OSError as error:
        if getattr(error, "winerror", None) != 32:
            _log.warning(
                "could not open owner lock for %s; assuming alive",
                owner_id,
                exc_info=True,
            )
        return True

    try:
        # Live owners hold an exclusive lock; probing with a shared lock fails
        # with contention while the owner lives without blocking sibling probers.
        _lock_shared(stream)
    except OSError as error:
        _close_quietly(stream)
        if not _is_contention(error):
            _log.warning(
                "could not probe owner lock for %s; assuming alive",
                owner_id,
                exc_info=True,
            )
        return True

    # Shared lock succeeded: the owner process has exited.  Clean up its stale
    # file (UUID-scoped owner ids are never reused).
    _release_stream(stream, unlink_path=owner_path)
    return False


def _probe_owner_lock(data_dir: Path, owner_id: str) -> bool:
    return _probe_owner_lock_in_dir(
        data_dir / _OWNERS_DIRNAME,
        owner_id,
        strict_runtime=True,
    )


class ScopedOwnerLock:
    """Per-instance exclusive owner liveness lock under one dedicated directory."""

    def __init__(
        self,
        *,
        owners_dir: Path,
        owner_id: str,
        owner_stream: BinaryIO,
        owner_lock_path: Path,
    ) -> None:
        self._owners_dir = Path(owners_dir)
        self._owner_id = owner_id
        self._owner_stream: BinaryIO | None = owner_stream
        self._owner_lock_path = owner_lock_path
        self._state_lock = threading.Lock()

    @classmethod
    def acquire(cls, owners_dir: str | os.PathLike[str], *, prefix: str = "history") -> Self:
        root = Path(owners_dir)
        pattern = re.compile(rf"^{re.escape(prefix)}-[A-Za-z0-9][A-Za-z0-9_-]{{0,127}}\.lock$")
        owner_id = f"{prefix}:{uuid.uuid4().hex}"
        owner_stream, owner_lock_path = _acquire_owner_lock_in_dir(root, owner_id)
        _sweep_stale_owner_locks(root, filename_pattern=pattern, skip_name=owner_lock_path.name)
        return cls(
            owners_dir=root,
            owner_id=owner_id,
            owner_stream=owner_stream,
            owner_lock_path=owner_lock_path,
        )

    @property
    def owner_id(self) -> str:
        return self._owner_id

    def is_owner_alive(self, owner_id: str) -> bool:
        with self._state_lock:
            if owner_id == self._owner_id and self._owner_stream is not None:
                return True
        return _probe_owner_lock_in_dir(self._owners_dir, owner_id, strict_runtime=False)

    def release(self) -> None:
        with self._state_lock:
            stream = self._owner_stream
            self._owner_stream = None
        _release_stream(stream, unlink_path=self._owner_lock_path)


class AgentRuntimeLease:
    """Held runtime membership and per-owner liveness lease for one Agent dir.

    Acquire this before constructing ``JobManager`` so:

    * incompatible older runtimes holding an exclusive lock are rejected (and
      blocked from starting while this runtime lives),
    * compatible sibling runtimes can coexist over the same data directory
      without blocking each other during startup, and
    * jobs admitted by this runtime carry ``owner_id`` and can be probed for
      liveness via :meth:`is_owner_alive`.

    Instances are context managers and :meth:`release` is idempotent.
    """

    def __init__(
        self,
        *,
        data_dir: Path,
        compat_stream: BinaryIO,
        owner_stream: BinaryIO,
        owner_id: str,
        owner_lock_path: Path,
    ) -> None:
        self._data_dir = Path(data_dir)
        self._compat_stream: BinaryIO | None = compat_stream
        self._owner_stream: BinaryIO | None = owner_stream
        self._owner_id = owner_id
        self._owner_lock_path = owner_lock_path
        self._state_lock = threading.Lock()

    @classmethod
    def acquire(
        cls,
        data_dir: str | os.PathLike[str],
        *,
        retry_timeout: float = _DEFAULT_RETRY_TIMEOUT_SECONDS,
    ) -> Self:
        """Acquire runtime membership and owner liveness locks or raise."""

        root = Path(data_dir)
        timeout = max(0.0, float(retry_timeout))
        deadline = time.monotonic() + timeout
        delay = 0.02

        while True:
            try:
                compat_stream = _open_compat_lock_file(root)
            except OSError as error:
                raise _unavailable_error() from error

            try:
                _lock_shared(compat_stream)
            except OSError as shared_error:
                _close_quietly(compat_stream)
                if not _is_contention(shared_error):
                    raise _unavailable_error() from shared_error
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise _already_active_error() from shared_error
                time.sleep(min(delay, remaining))
                delay = min(delay * 1.5, 0.1)
                continue

            owner_id = f"runtime:{uuid.uuid4().hex}"
            owner_stream: BinaryIO | None = None
            owner_lock_path: Path | None = None
            try:
                owner_stream, owner_lock_path = _acquire_owner_lock(root, owner_id)
                _sweep_stale_owner_locks(
                    root / _OWNERS_DIRNAME,
                    skip_name=owner_lock_path.name,
                )
            except OSError as error:
                _release_stream(owner_stream, unlink_path=owner_lock_path)
                _release_stream(compat_stream)
                raise _unavailable_error() from error
            except BaseException:
                _release_stream(owner_stream, unlink_path=owner_lock_path)
                _release_stream(compat_stream)
                raise

            assert owner_stream is not None and owner_lock_path is not None
            return cls(
                data_dir=root,
                compat_stream=compat_stream,
                owner_stream=owner_stream,
                owner_id=owner_id,
                owner_lock_path=owner_lock_path,
            )

    @property
    def owner_id(self) -> str:
        """Return this runtime's unique owner identifier."""

        return self._owner_id

    @property
    def can_recover_unowned(self) -> bool:
        """Whether this runtime proves no legacy exclusive runtime is active.

        Holding the shared compatibility lock on ``.agent-runtime.lock`` is
        mutually exclusive with legacy pre-ownership runtimes (which hold an
        exclusive lock for their entire lifetime), so every held compatible
        lease proves unowned rows belong to exited legacy runtimes.
        """

        return self.held

    @property
    def held(self) -> bool:
        """Whether this object still holds its operating-system descriptors."""

        with self._state_lock:
            return self._compat_stream is not None and self._owner_stream is not None

    def is_owner_alive(self, owner_id: str) -> bool:
        """Return whether ``owner_id`` currently holds its live OS owner lock."""

        with self._state_lock:
            if owner_id == self._owner_id and self._owner_stream is not None:
                return True
        return _probe_owner_lock(self._data_dir, owner_id)

    def release(self) -> None:
        """Release owner and compatibility locks; repeated calls are safe."""

        with self._state_lock:
            owner_stream = self._owner_stream
            compat_stream = self._compat_stream
            self._owner_stream = None
            self._compat_stream = None
        try:
            _release_stream(owner_stream, unlink_path=self._owner_lock_path)
        finally:
            _release_stream(compat_stream)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.release()


__all__ = [
    "AgentRuntimeLease",
    "RuntimeLeaseError",
    "ScopedOwnerLock",
    "advisory_exclusive_lock",
    "normalize_owner_id",
    "try_advisory_exclusive_lock",
]
