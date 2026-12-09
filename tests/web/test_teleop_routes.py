# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""REST + WebSocket real-time teleoperation route tests (including security boundaries)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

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

    with desk_client.websocket_connect(
        "/ws/teleop?session=top-secret-token",
        headers={"Host": "127.0.0.1", "Origin": "http://127.0.0.1"},
    ) as ws:
        ws.send_json({"type": "ping", "ts": 123})
        assert ws.receive_json() == {"type": "pong", "ts": 123}


@pytest.mark.skipif(not _frax_available(), reason="JAX/FRAX not installed")
def test_teleop_ws_end_to_end_stream_hands_errors_and_reconnect_cache(tmp_path) -> None:
    """User scenario: warmup -> WS configure -> stream body+hands -> malformed frames -> reconnect."""
    from tests.retarget.dexterous_fixtures import write_humanoid_with_hands_urdf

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

        ws.send_json({"type": "reset", "seq": 201})
        assert ws.receive_json() == {"type": "reset_ok", "seq": 201}

    # Active sessions counter returns cleanly to 0 after disconnect.
    assert client.get("/api/teleop/capabilities").json()["active_sessions"] == 0
