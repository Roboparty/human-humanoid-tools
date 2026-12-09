# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""REST + WebSocket real-time teleoperation route tests (including security boundaries)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

_RETARGET_TESTS = str(Path(__file__).resolve().parents[1] / "retarget")
if _RETARGET_TESTS not in sys.path:
    sys.path.insert(0, _RETARGET_TESTS)

from hhtools.retarget.frax_backend import missing_frax_dependencies
from hhtools.web.server.routes.teleop import register_teleop_routes


def _frax_available() -> bool:
    return not missing_frax_dependencies()


def _make_teleop_app(
    robot_model=None,
    *,
    desktop_session_secret: str | None = None,
    desktop_allowed_host: str | None = None,
    desktop_allowed_origin: str | None = None,
    max_sessions: int = 4,
    max_message_bytes: int = 64 * 1024,
) -> FastAPI:
    app = FastAPI()
    robots = {robot_model.preset.name: robot_model} if robot_model is not None else {}
    state = SimpleNamespace(robots=robots)
    register_teleop_routes(
        app,
        state=state,
        desktop_session_secret=desktop_session_secret,
        desktop_allowed_host=desktop_allowed_host,
        desktop_allowed_origin=desktop_allowed_origin,
        max_sessions=max_sessions,
        max_message_bytes=max_message_bytes,
    )
    return app


def test_teleop_capabilities_and_ws_security_boundaries() -> None:
    """Capabilities endpoint works and WebSocket rejects non-loopback / bad Origin / bad desktop token."""
    app = _make_teleop_app()
    client = TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000))
    res = client.get("/api/teleop/capabilities")
    assert res.status_code == 200
    data = res.json()
    assert data["ws_path"] == "/ws/teleop"
    assert set(data["modes"]) == {"full", "five_point", "four_point"}
    assert data["active_sessions"] == 0

    # Non-loopback client rejected before accept.
    remote_client = TestClient(app, base_url="http://127.0.0.1", client=("203.0.113.5", 50000))
    with pytest.raises(WebSocketDisconnect) as exc_remote:
        with remote_client.websocket_connect("/ws/teleop", headers={"Host": "127.0.0.1"}):
            pass
    assert exc_remote.value.code == 1008

    # Non-loopback Host header rejected before accept.
    with pytest.raises(WebSocketDisconnect) as exc_host:
        with client.websocket_connect("/ws/teleop", headers={"Host": "evil.example"}):
            pass
    assert exc_host.value.code == 1008

    # Cross-origin browser request rejected before accept.
    with pytest.raises(WebSocketDisconnect) as exc_origin:
        with client.websocket_connect(
            "/ws/teleop",
            headers={"Host": "127.0.0.1", "Origin": "https://evil.example"},
        ):
            pass
    assert exc_origin.value.code == 1008

    # Desktop mode requires matching session secret and allowed host/origin.
    desk_app = _make_teleop_app(
        desktop_session_secret="top-secret-token",
        desktop_allowed_host="127.0.0.1",
        desktop_allowed_origin="http://127.0.0.1",
    )
    desk_client = TestClient(desk_app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000))
    with pytest.raises(WebSocketDisconnect) as exc_bad_tok:
        with desk_client.websocket_connect(
            "/ws/teleop",
            headers={"Host": "127.0.0.1", "x-hhtools-session": "wrong"},
        ):
            pass
    assert exc_bad_tok.value.code == 1008

    # Query-string session token MUST be rejected (never accept secrets in URL/logs).
    with pytest.raises(WebSocketDisconnect) as exc_query_tok:
        with desk_client.websocket_connect(
            "/ws/teleop?session=top-secret-token",
            headers={"Host": "127.0.0.1", "Origin": "http://127.0.0.1"},
        ):
            pass
    assert exc_query_tok.value.code == 1008

    # Non-ASCII session header rejects cleanly without TypeError in hmac.compare_digest.
    from hhtools.web.server.routes.teleop import _check_desktop_ws_boundary

    fake_ws = SimpleNamespace(
        headers={
            "host": "127.0.0.1",
            "origin": "http://127.0.0.1",
            "x-hhtools-session": "token-\u00e9",
        }
    )
    assert (
        _check_desktop_ws_boundary(
            fake_ws,
            desktop_session_secret="top-secret-token",
            desktop_allowed_host="127.0.0.1",
            desktop_allowed_origin="http://127.0.0.1",
        )
        == "Invalid desktop session"
    )

    # Header-based desktop session authentication succeeds.
    with desk_client.websocket_connect(
        "/ws/teleop",
        headers={
            "Host": "127.0.0.1",
            "Origin": "http://127.0.0.1",
            "x-hhtools-session": "top-secret-token",
        },
    ) as ws:
        ws.send_json({"type": "ping", "ts": 123})
        assert ws.receive_json() == {"type": "pong", "ts": 123}


@pytest.mark.skipif(not _frax_available(), reason="JAX/FRAX not installed")
def test_teleop_ws_end_to_end_stream_hands_errors_and_reconnect_cache(tmp_path) -> None:
    """User scenario: warmup -> WS configure -> stream body+hands -> malformed frames -> reconnect."""
    from dexterous_fixtures import write_humanoid_with_hands_urdf

    robot = write_humanoid_with_hands_urdf(tmp_path, name="ws_dex_bot", coupled=True)
    app = _make_teleop_app(robot, max_sessions=2, max_message_bytes=16 * 1024)
    client = TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000))

    # 1. REST warmup succeeds and populates compiled cache.
    w_res = client.post(
        "/api/teleop/warmup",
        json={"robot": "ws_dex_bot", "modes": ["four_point", "five_point"], "hands": "auto"},
    )
    assert w_res.status_code == 200
    w_data = w_res.json()
    assert w_data["ready"] is True
    assert set(w_data["hand_sides"]) == {"left", "right"}

    # 2. Live WebSocket session: malformed inputs return structured errors without disconnecting!
    with client.websocket_connect("/ws/teleop", headers={"Host": "127.0.0.1"}) as ws:
        # Frame before configure -> NOT_CONFIGURED.
        ws.send_json({"type": "frame", "seq": 1, "poses": {}})
        err0 = ws.receive_json()
        assert err0["type"] == "error" and err0["code"] == "NOT_CONFIGURED"

        # Invalid JSON -> INVALID_JSON.
        ws.send_text("{not valid json")
        err1 = ws.receive_json()
        assert err1["type"] == "error" and err1["code"] == "INVALID_JSON"

        # Binary frame -> UNSUPPORTED_FRAME.
        ws.send_bytes(b"\x00\x01\x02")
        err_bin = ws.receive_json()
        assert err_bin["type"] == "error" and err_bin["code"] == "UNSUPPORTED_FRAME"

        # Oversized message -> MESSAGE_TOO_LARGE.
        ws.send_text("x" * (17 * 1024))
        err_big = ws.receive_json()
        assert err_big["type"] == "error" and err_big["code"] == "MESSAGE_TOO_LARGE"

        # Traversal robot name -> CONFIGURE_FAILED.
        ws.send_json({"type": "configure", "robot": "../etc/passwd"})
        err_trav = ws.receive_json()
        assert err_trav["type"] == "error" and err_trav["code"] == "CONFIGURE_FAILED"

        # Valid configure (hits warmed cache!).
        ws.send_json(
            {
                "type": "configure",
                "seq": 10,
                "robot": "ws_dex_bot",
                "mode": "four_point",
                "hands": "auto",
                "nominal_fps": 60.0,
            }
        )
        cfg_ok = ws.receive_json()
        assert cfg_ok["type"] == "configured"
        assert cfg_ok["ready"] is True
        assert set(cfg_ok["hand_sides"]) == {"left", "right"}
        n_q = 7 + len(cfg_ok["dof_names"])

        # Stream 10 frames across variable dt with bilateral 21-kp hands!
        dts = [1.0 / 30.0, 1.0 / 60.0, 1.0 / 90.0, 1.0 / 120.0]
        hand_kp = np.zeros((21, 3), dtype=np.float64)
        hand_kp[9] = [0.09, 0.0, 0.0]
        hand_kp[5] = [0.08, 0.03, 0.0]
        hand_kp[17] = [0.08, -0.03, 0.0]
        for i in range(10):
            ws.send_json(
                {
                    "type": "frame",
                    "seq": 100 + i,
                    "dt": dts[i % len(dts)],
                    "poses": {
                        "HMD": {"pos": [0.0, 0.0, 1.55 - 0.01 * i], "quat": [0, 0, 0, 1]},
                        "Waist": {"pos": [0.0, 0.0, 0.95], "quat": [0, 0, 0, 1]},
                        "LeftController": {"pos": [0.25, 0.25, 1.15], "quat": [0, 0, 0, 1]},
                        "RightController": {"pos": [0.25, -0.25, 1.15], "quat": [0, 0, 0, 1]},
                    },
                    "hands": {"left": hand_kp.tolist(), "right": hand_kp.tolist()},
                }
            )
            pose_msg = ws.receive_json()
            assert pose_msg["type"] == "pose"
            assert pose_msg["seq"] == 100 + i
            assert len(pose_msg["joint_q"]) == n_q
            assert np.all(np.isfinite(pose_msg["joint_q"]))
            assert pose_msg["diagnostics"]["nonfinite_fallback"] is False
            assert set(pose_msg["diagnostics"]["hand_sides_active"]) == {"left", "right"}

        # Stats & reset work cleanly.
        ws.send_json({"type": "stats", "seq": 200})
        st_msg = ws.receive_json()
        assert st_msg["type"] == "stats"
        assert st_msg["latency"]["count"] == 9
        assert st_msg["latency"]["recompiles_after_warmup"] == 0

        # Malformed frame types (TypeError / OverflowError / RecursionError) must NOT drop WS!
        ws.send_json({"type": "frame", "seq": [1], "poses": {}})
        err_seq = ws.receive_json()
        assert err_seq["type"] == "error" and err_seq["code"] == "INVALID_FRAME"

        ws.send_json({"type": "frame", "seq": 202, "dt": {}, "poses": {}})
        err_dt = ws.receive_json()
        assert err_dt["type"] == "error" and err_dt["code"] == "INVALID_FRAME"

        ws.send_text('{"type":"frame","seq":1e400,"poses":{}}')
        err_ovf = ws.receive_json()
        assert err_ovf["type"] == "error" and err_ovf["code"] == "INVALID_FRAME"

        ws.send_text("[" * 5000 + "]" * 5000)
        err_rec = ws.receive_json()
        assert err_rec["type"] == "error" and err_rec["code"] in ("INVALID_JSON", "INVALID_MESSAGE")

        # Unwarmed mid-stream mode switch MUST be rejected (no lazy hot-path XLA compile!).
        ws.send_json(
            {
                "type": "frame",
                "seq": 205,
                "mode": "full",
                "poses": {"HMD": {"pos": [0.0, 0.0, 1.55], "quat": [0, 0, 0, 1]}},
            }
        )
        err_mode = ws.receive_json()
        assert err_mode["type"] == "error" and err_mode["code"] == "MODE_NOT_WARMED"

        # Explicit calibrate message succeeds cleanly.
        ws.send_json(
            {
                "type": "calibrate",
                "seq": 206,
                "poses": {
                    "HMD": {"pos": [0.0, 0.0, 1.60], "quat": [0, 0, 0, 1]},
                    "Waist": {"pos": [0.0, 0.0, 0.95], "quat": [0, 0, 0, 1]},
                },
            }
        )
        cal_msg = ws.receive_json()
        assert cal_msg["type"] == "calibrated" and cal_msg["seq"] == 206
        assert "head" in cal_msg["calibrated_slots"]

        # Confirm zero post-warmup compiles even after rejected mode switch, and session still alive!
        ws.send_json({"type": "stats", "seq": 207})
        st_after = ws.receive_json()
        assert st_after["latency"]["recompiles_after_warmup"] == 0

        ws.send_json({"type": "reset", "seq": 201})
        assert ws.receive_json() == {"type": "reset_ok", "seq": 201}

    # Active sessions counter returns cleanly to 0 after disconnect.
    assert client.get("/api/teleop/capabilities").json()["active_sessions"] == 0


def test_robot_cache_fingerprint_detects_dof_ik_map_and_mesh_edits(tmp_path) -> None:
    """Changing preset dof_order, ik_map, or referenced mesh bytes must invalidate cache key."""
    from dataclasses import replace

    from hhtools.robot.base import RobotPreset
    from hhtools.web.server.routes.teleop import _compute_robot_cache_fingerprint

    mesh_file = tmp_path / "foot.stl"
    mesh_file.write_bytes(b"solid v1\nendsolid v1\n")
    urdf_file = tmp_path / "bot.urdf"
    urdf_file.write_text(
        '<robot name="b"><link name="base">'
        '<collision><geometry><mesh filename="foot.stl"/></geometry></collision>'
        "</link></robot>",
        encoding="utf-8",
    )

    preset_a = RobotPreset(
        name="fp_bot",
        display_name="fp_bot",
        root_dir=tmp_path,
        urdf_path=urdf_file,
        ik_map={"pelvis": "base"},
        dof_order=("j1", "j2"),
    )
    model_a = SimpleNamespace(preset=preset_a, dof_names=lambda: list(preset_a.dof_order))
    fp_base = _compute_robot_cache_fingerprint(model_a)

    # 1. Reordered dof_order -> different fingerprint.
    preset_dof = replace(preset_a, dof_order=("j2", "j1"))
    model_dof = SimpleNamespace(preset=preset_dof, dof_names=lambda: list(preset_dof.dof_order))
    assert _compute_robot_cache_fingerprint(model_dof) != fp_base

    # 2. Changed ik_map -> different fingerprint.
    preset_ik = replace(preset_a, ik_map={"pelvis": "base", "head": "base"})
    model_ik = SimpleNamespace(preset=preset_ik, dof_names=lambda: list(preset_ik.dof_order))
    assert _compute_robot_cache_fingerprint(model_ik) != fp_base

    # 3. Modified mesh bytes with identical URDF bytes -> different fingerprint!
    mesh_file.write_bytes(b"solid v2_modified_mesh\nendsolid v2\n")
    assert _compute_robot_cache_fingerprint(model_a) != fp_base


@pytest.mark.skipif(not _frax_available(), reason="JAX/FRAX not installed")
def test_concurrent_rest_warmups_coalesce_single_compile_and_cap_overflow(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Concurrent cold warmups coalesce onto 1 XLA compile; excess concurrency returns HTTP 429."""
    from concurrent.futures import ThreadPoolExecutor
    import threading

    import hhtools.retarget.teleop.locomotion as loco_mod
    from frax_toy_robot import write_toy_robot

    robot = write_toy_robot(tmp_path)
    app = _make_teleop_app(robot, max_sessions=3)
    client = TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000))

    compile_calls = 0
    compile_lock = threading.Lock()
    orig_build = loco_mod._build_mode_bundle

    def _counting_build(*args, **kwargs):
        nonlocal compile_calls
        with compile_lock:
            compile_calls += 1
        return orig_build(*args, **kwargs)

    monkeypatch.setattr(loco_mod, "_build_mode_bundle", _counting_build)

    def _do_warmup(_idx: int):
        return client.post(
            "/api/teleop/warmup",
            json={"robot": robot.preset.name, "modes": ["four_point"], "hands": "off"},
        )

    with ThreadPoolExecutor(max_workers=3) as pool:
        responses = list(pool.map(_do_warmup, range(3)))

    assert all(r.status_code == 200 for r in responses)
    assert all(r.json()["ready"] is True for r in responses)
    assert compile_calls == 1, f"expected single coalesced compile, got {compile_calls}"

    # Admission cap: when max_warmups slots are busy, an extra warmup returns HTTP 429.
    gate_started = threading.Event()
    gate_release = threading.Event()
    app_cap = _make_teleop_app(robot, max_sessions=2)
    cap_client = TestClient(app_cap, base_url="http://127.0.0.1", client=("127.0.0.1", 50000))

    def _blocking_build(*args, **kwargs):
        gate_started.set()
        gate_release.wait(timeout=10.0)
        return orig_build(*args, **kwargs)

    monkeypatch.setattr(loco_mod, "_build_mode_bundle", _blocking_build)

    def _cap_req(fps: float):
        return cap_client.post(
            "/api/teleop/warmup",
            json={
                "robot": robot.preset.name,
                "modes": ["four_point"],
                "hands": "off",
                "nominal_fps": fps,
            },
        )

    with ThreadPoolExecutor(max_workers=3) as pool:
        f1 = pool.submit(_cap_req, 60.0)
        assert gate_started.wait(timeout=5.0)
        f2 = pool.submit(_cap_req, 60.0)
        # Wait briefly so f2 enters active_warmups and queues on key_lock.
        import time

        time.sleep(0.15)
        r3 = _cap_req(90.0)
        gate_release.set()
        r1 = f1.result(timeout=30.0)
        r2 = f2.result(timeout=30.0)

    assert r3.status_code == 429
    assert r1.status_code == 200 and r2.status_code == 200


@pytest.mark.skipif(not _frax_available(), reason="JAX/FRAX not installed")
def test_server_ignores_client_freeze_gc_flag(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Clients must NEVER be able to trigger process-global gc.freeze() over REST or WS."""
    import gc

    from frax_toy_robot import write_toy_robot

    def _forbid_gc_freeze() -> None:
        raise AssertionError("gc.freeze() must never be triggered by HTTP/WS clients")

    monkeypatch.setattr(gc, "freeze", _forbid_gc_freeze)
    robot = write_toy_robot(tmp_path)
    app = _make_teleop_app(robot)
    client = TestClient(app, base_url="http://127.0.0.1", client=("127.0.0.1", 50000))

    w_res = client.post(
        "/api/teleop/warmup",
        json={"robot": robot.preset.name, "modes": ["four_point"], "hands": "off", "freeze_gc": True},
    )
    assert w_res.status_code == 200
    assert w_res.json()["warmup"]["locomotion"]["gc_frozen"] is False

    with client.websocket_connect("/ws/teleop", headers={"Host": "127.0.0.1"}) as ws:
        ws.send_json(
            {
                "type": "configure",
                "seq": 1,
                "robot": robot.preset.name,
                "mode": "four_point",
                "hands": "off",
                "freeze_gc": True,
            }
        )
        cfg = ws.receive_json()
        assert cfg["type"] == "configured"
        assert cfg["warmup"]["locomotion"]["gc_frozen"] is False
