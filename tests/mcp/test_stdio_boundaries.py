"""Subprocess regressions for stdout framing and startup diagnostics."""

from __future__ import annotations

import importlib.util
import json
import os
import queue
import subprocess
import sys
import threading
from pathlib import Path
from typing import TextIO

import pytest

from hhtools.services import runtime_lease as lease_module

_REPOSITORY_ROOT = Path(__file__).parents[2]


def _readline_with_timeout(stream: TextIO, *, timeout: float = 30.0) -> str:
    result: queue.Queue[str | BaseException] = queue.Queue(maxsize=1)

    def _read() -> None:
        try:
            result.put(stream.readline())
        except BaseException as exc:  # pragma: no cover - defensive handoff
            result.put(exc)

    reader = threading.Thread(target=_read, daemon=True)
    reader.start()
    try:
        item = result.get(timeout=timeout)
    except queue.Empty as exc:
        raise TimeoutError(f"timed out after {timeout:.1f}s waiting for MCP stdio reply") from exc
    if isinstance(item, BaseException):
        raise item
    return item
_INITIALIZE = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2026-07-28",
        "capabilities": {},
        "clientInfo": {"name": "stdio-boundary-test", "version": "1"},
    },
}


def _wire_input(*extra_messages: dict[str, object]) -> str:
    messages = [
        _INITIALIZE,
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        *extra_messages,
    ]
    return "".join(json.dumps(message, separators=(",", ":")) + "\n" for message in messages)


@pytest.mark.skipif(importlib.util.find_spec("warp") is None, reason="Warp is optional")
def test_first_warp_initialization_never_writes_into_stdio_frames() -> None:
    fixture = Path(__file__).with_name("stdio_warp_fixture_server.py")
    result = subprocess.run(
        [sys.executable, str(fixture)],
        input=_wire_input({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
        text=True,
        capture_output=True,
        timeout=120,
        cwd=_REPOSITORY_ROOT,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    # Validate every physical stdout line.  A tolerant MCP client can recover
    # after a prose line, so a successful client round-trip alone is not proof
    # that the stdio wire stayed clean.
    documents = [json.loads(line) for line in result.stdout.splitlines()]
    # Lifespan (and therefore the real ``wp.init()`` above) completes before
    # the initialize response is emitted.  Do not require the pipelined
    # ``tools/list`` response: stdin reaches EOF immediately after the request,
    # so the stdio transport may close cleanly before dispatching that second
    # frame.  The boundary under test is that every frame which *is* emitted is
    # JSON and that first Warp initialization never inserts a prose line.
    assert 1 in {document.get("id") for document in documents}
    assert "Warp " not in result.stdout


def test_legacy_runtime_lease_conflict_has_one_sanitized_actionable_stderr_line(
    tmp_path: Path,
) -> None:
    fixture = Path(__file__).with_name("stdio_lease_fixture_server.py")
    save_dir = tmp_path / "private-save-directory"
    legacy_stream = lease_module._open_compat_lock_file(save_dir / ".hhtools-agent")  # noqa: SLF001
    lease_module._lock_exclusive(legacy_stream)  # noqa: SLF001
    try:
        result = subprocess.run(
            [
                sys.executable,
                str(fixture),
                "--save-dir",
                str(save_dir),
            ],
            input=_wire_input(),
            text=True,
            capture_output=True,
            timeout=30,
            cwd=_REPOSITORY_ROOT,
            check=False,
        )
    finally:
        lease_module._release_stream(legacy_stream)  # noqa: SLF001

    assert result.returncode == 3
    assert result.stdout == ""
    lines = result.stderr.splitlines()
    assert len(lines) == 1
    assert "RUNTIME_ALREADY_ACTIVE" in lines[0]
    assert "older HHTools runtime" in lines[0]
    assert "Close the existing WebUI" in lines[0]
    assert "same --save-dir" in lines[0]
    assert str(save_dir) not in result.stderr
    assert "Traceback" not in result.stderr
    assert "ExceptionGroup" not in result.stderr


def test_two_stdio_servers_complete_initialize_concurrently_on_same_save_dir(
    tmp_path: Path,
) -> None:
    fixture = Path(__file__).with_name("stdio_lease_fixture_server.py")
    save_dir = tmp_path / "shared-save-dir"
    cache_dir = tmp_path / "shared-cache-dir"
    source_dir = tmp_path / "source-motions"
    source_dir.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "XDG_CONFIG_HOME": str(tmp_path / "xdg-config"),
        "HHTOOLS_CACHE_DIR": str(tmp_path / "hhtools-cache"),
        "HHTOOLS_ROBOT_DIR": str(tmp_path / "robots"),
        "HHTOOLS_MOTION_LIBRARY_ROOT": str(tmp_path / "motion-library"),
        "HHTOOLS_MOTION_LIBRARY_SETTINGS_PATH": str(tmp_path / "motion-library-settings.json"),
        "HHTOOLS_WEB_SETTINGS_PATH": str(tmp_path / "job-settings.json"),
    }
    command = [
        sys.executable,
        str(fixture),
        "--source",
        str(source_dir),
        "--save-dir",
        str(save_dir),
        "--cache",
        str(cache_dir),
        "--job-settings",
        str(tmp_path / "job-settings.json"),
    ]
    first = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=_REPOSITORY_ROOT,
        env=env,
    )
    second = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=_REPOSITORY_ROOT,
        env=env,
    )
    try:
        assert first.stdin is not None and first.stdout is not None
        assert second.stdin is not None and second.stdout is not None

        init_line = json.dumps(_INITIALIZE, separators=(",", ":")) + "\n"
        first.stdin.write(init_line)
        first.stdin.flush()
        second.stdin.write(init_line)
        second.stdin.flush()

        # Both servers must answer initialize while the other process is still
        # running and holding its runtime lease over the same save_dir.
        first_reply_line = _readline_with_timeout(first.stdout, timeout=30.0)
        second_reply_line = _readline_with_timeout(second.stdout, timeout=30.0)

        assert first_reply_line, first.stderr.read() if first.stderr else "empty stdout"
        assert second_reply_line, second.stderr.read() if second.stderr else "empty stdout"
        first_reply = json.loads(first_reply_line)
        second_reply = json.loads(second_reply_line)
        assert first_reply.get("id") == 1
        assert "result" in first_reply
        assert second_reply.get("id") == 1
        assert "result" in second_reply

        first.stdin.close()
        second.stdin.close()
        assert first.wait(timeout=30) == 0, first.stderr.read() if first.stderr else ""
        assert second.wait(timeout=30) == 0, second.stderr.read() if second.stderr else ""
    finally:
        for proc in (first, second):
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=10)
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    stream.close()
