"""Exactly-once cleanup for one Web application runtime."""

from __future__ import annotations

import atexit
import logging
import threading
from contextlib import asynccontextmanager

from hhtools.application.state import SessionState, _cleanup_session_state

_log = logging.getLogger(__name__)


class RuntimeLifecycle:
    """Drain jobs, release the Agent lease, and remove only temporary roots."""

    def __init__(
        self,
        state: SessionState,
        scheduler,
        job_settings_lock,
        agent_lease,
        *,
        job_manager=None,
    ) -> None:
        self.state = state
        self.scheduler = scheduler
        self.job_settings_lock = job_settings_lock
        self.agent_lease = agent_lease
        self.job_manager = job_manager
        self._cleanup_lock = threading.Lock()
        self._cleanup_complete = False
        atexit.register(self._cleanup_once)

    def _cleanup_once(self) -> None:
        with self._cleanup_lock:
            if self._cleanup_complete:
                return
            self._cleanup_complete = True
        _cleanup_session_state(self.state)
        atexit.unregister(self._cleanup_once)

    def _stop_job_monitor(self, *, timeout: float | None = 2.0) -> bool:
        if self.job_manager is None:
            return True
        return bool(self.job_manager.stop_background_monitor(timeout=timeout))

    def _deferred_cleanup(self) -> None:
        self.scheduler.shutdown(wait=True)
        try:
            try:
                self._stop_job_monitor(timeout=None)
            finally:
                self._cleanup_once()
        finally:
            self.agent_lease.release()

    @asynccontextmanager
    async def lifespan(self, _app):  # type: ignore[no-untyped-def]
        try:
            if self.job_manager is not None:
                self.job_manager.start_background_monitor()
            yield
        finally:
            # A saved admission setting and its live scheduler update form one
            # operation, so shutdown shares their lock.
            with self.job_settings_lock:
                drained = self.scheduler.shutdown(wait=True, timeout=5.0)
            if drained:
                try:
                    monitor_stopped = self._stop_job_monitor(timeout=2.0)
                except BaseException:
                    try:
                        self._cleanup_once()
                    finally:
                        self.agent_lease.release()
                    raise
                if monitor_stopped:
                    try:
                        self._cleanup_once()
                    finally:
                        self.agent_lease.release()
                else:
                    # Keep the runtime lease held until the monitor thread
                    # actually exits so it can never mutate the store after
                    # another incompatible runtime acquires ownership.
                    _log.warning(
                        "Job monitor shutdown timed out; deferring cleanup and lease release"
                    )
                    threading.Thread(
                        target=self._deferred_cleanup,
                        name="hhtools-web-deferred-cleanup",
                        daemon=True,
                    ).start()
            else:
                # Signal the monitor to stop immediately, then keep temporary
                # inputs and the lease alive until both worker and monitor exit.
                try:
                    self._stop_job_monitor(timeout=0.0)
                except Exception:  # noqa: BLE001 - deferred cleanup will retry
                    _log.exception("Failed signaling job monitor stop before deferred cleanup")
                _log.warning("Web shutdown timed out with active jobs; deferring session cleanup")
                threading.Thread(
                    target=self._deferred_cleanup,
                    name="hhtools-web-deferred-cleanup",
                    daemon=True,
                ).start()
