"""Composition-root coverage for multi-runtime Agent ownership leases."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from hhtools.services import RuntimeLeaseError
from hhtools.services import runtime_lease as lease_module
from hhtools.web import server
from hhtools.web.server import state as server_state


def _app(tmp_path: Path, *, cache_name: str, shared_history: bool = False):
    return server.create_app(
        source_root=tmp_path / "motions",
        save_dir=tmp_path / "save",
        cache_dir=tmp_path / cache_name,
        job_history_dir=(
            tmp_path / "shared-history" if shared_history else tmp_path / f"history-{cache_name}"
        ),
    )


def test_create_app_allows_concurrent_runtimes_and_blocks_legacy_exclusive_owner(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        "HHTOOLS_MOTION_LIBRARY_ROOT",
        str(tmp_path / "motion-library"),
    )
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setattr(server_state, "_robot_library_root", lambda: tmp_path / "robots")
    monkeypatch.setattr(lease_module, "_DEFAULT_RETRY_TIMEOUT_SECONDS", 0.05)

    first = _app(tmp_path, cache_name="cache-first", shared_history=True)
    first.state.session_state.job_history.put(
        {
            "id": "live-web-job",
            "kind": "retarget",
            "status": "running",
            "created_at": 100.0,
            "finished_at": None,
        }
    )
    second = _app(tmp_path, cache_name="cache-second", shared_history=True)
    assert first.state.agent_runtime_lease.held is True
    assert second.state.agent_runtime_lease.held is True
    assert first.state.agent_runtime_lease.owner_id != second.state.agent_runtime_lease.owner_id
    assert first.state.agent_runtime_lease.can_recover_unowned is True
    assert second.state.agent_runtime_lease.can_recover_unowned is True
    assert first.state.agent_job_manager.owner_id == first.state.agent_runtime_lease.owner_id
    assert second.state.agent_job_manager.owner_id == second.state.agent_runtime_lease.owner_id
    # Second Web runtime sharing the same job_history_dir must not clobber the
    # first live runtime's running job record.
    assert second.state.session_state.job_history.get("live-web-job")["status"] == "running"

    # TestClient drives the same lifespan used by Web, Electron, and the
    # in-process MCP composition bridge.  Each lease is released only after its
    # scheduler drains and background job monitor stops.
    with TestClient(first), TestClient(second):
        assert first.state.agent_runtime_lease.held is True
        assert second.state.agent_runtime_lease.held is True
    assert first.state.agent_runtime_lease.held is False
    assert second.state.agent_runtime_lease.held is False

    # A legacy exclusive lock still blocks new apps with RUNTIME_ALREADY_ACTIVE.
    data_dir = tmp_path / "save" / ".hhtools-agent"
    legacy_stream = lease_module._open_compat_lock_file(data_dir)  # noqa: SLF001
    lease_module._lock_exclusive(legacy_stream)  # noqa: SLF001
    try:
        with pytest.raises(RuntimeLeaseError) as captured:
            _app(tmp_path, cache_name="cache-blocked")
        assert captured.value.code == "RUNTIME_ALREADY_ACTIVE"
    finally:
        lease_module._release_stream(legacy_stream)  # noqa: SLF001

    third = _app(tmp_path, cache_name="cache-third", shared_history=True)
    # Once ``first`` exited cleanly and released its history owner lock, an
    # active record it left behind IS recovered by the restarted Web app.
    assert third.state.session_state.job_history.get("live-web-job")["status"] == "error"
    with TestClient(third):
        assert third.state.agent_runtime_lease.held is True
        assert third.state.agent_runtime_lease.can_recover_unowned is True
    assert third.state.agent_runtime_lease.held is False
