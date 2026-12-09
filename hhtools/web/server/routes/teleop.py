# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""REST & WebSocket real-time streaming teleoperation routes."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any

import anyio
from fastapi import HTTPException, WebSocket, WebSocketDisconnect

from hhtools.agent.boundary import (
    _is_loopback_literal,
    _loopback_host,
    _loopback_origin,
)

_log = logging.getLogger(__name__)

_MAX_WS_MESSAGE_BYTES = 256 * 1024
_MAX_CONCURRENT_SESSIONS = 4
_MAX_CACHED_WARM_ENGINES = 4


def _resolve_registered_robot(robot_name: str, state: Any):
    """Load a registered robot preset by name (rejecting path traversal / unknown names)."""
    from hhtools.robot.loader import load_robot
    from hhtools.robot.registry import get as get_preset

    clean = str(robot_name or "").strip()
    if not clean or "/" in clean or "\\" in clean or ".." in clean:
        raise ValueError(f"invalid robot preset name: {robot_name!r}")
    cached = getattr(state, "robots", None)
    if isinstance(cached, dict) and clean in cached:
        return cached[clean]
    preset = get_preset(clean)
    return load_robot(preset, compile_mjcf=False)


def _check_desktop_ws_boundary(
    websocket: WebSocket,
    *,
    desktop_session_secret: str,
    desktop_allowed_host: str | None,
    desktop_allowed_origin: str | None,
) -> str | None:
    host = websocket.headers.get("host", "")
    if desktop_allowed_host is not None and host.lower() != desktop_allowed_host.lower():
        return "Invalid desktop host"
    supplied = websocket.headers.get("x-hhtools-session") or websocket.query_params.get(
        "session", ""
    )
    if not hmac.compare_digest(supplied, desktop_session_secret):
        return "Invalid desktop session"
    origin = websocket.headers.get("origin")
    if (
        origin is not None
        and desktop_allowed_origin is not None
        and origin != desktop_allowed_origin
    ):
        return "Invalid desktop origin"
    return None


def _check_ws_trust_boundary(
    websocket: WebSocket,
    *,
    desktop_session_secret: str | None,
    desktop_allowed_host: str | None,
    desktop_allowed_origin: str | None,
) -> str | None:
    """Validate local loopback / Electron desktop trust boundary for WebSocket upgrades."""
    if desktop_session_secret is not None:
        return _check_desktop_ws_boundary(
            websocket,
            desktop_session_secret=desktop_session_secret,
            desktop_allowed_host=desktop_allowed_host,
            desktop_allowed_origin=desktop_allowed_origin,
        )
    headers = list(websocket.scope.get("headers", []))
    if websocket.client is None or not _is_loopback_literal(websocket.client.host):
        return "Loopback connection required"
    if not _loopback_host(headers):
        return "Invalid localhost Host"
    if not _loopback_origin(headers):
        return "Origin forbidden"
    return None


def register_teleop_routes(
    app,
    *,
    state: Any,
    desktop_session_secret: str | None = None,
    desktop_allowed_host: str | None = None,
    desktop_allowed_origin: str | None = None,
    max_sessions: int = _MAX_CONCURRENT_SESSIONS,
    max_message_bytes: int = _MAX_WS_MESSAGE_BYTES,
) -> None:
    """Register REST warmup/capabilities endpoints and ``/ws/teleop`` streaming socket."""
    lock = threading.Lock()
    active_sessions = 0
    # Cache compiled XLA bundles keyed by (robot_name, config_key) so reconnects start warm
    # while every WebSocket session retains completely isolated filter/solver state.
    compiled_cache: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()

    def _build_session_engine(robot_name: str, raw_cfg: dict[str, Any]):
        from hhtools.retarget.teleop import TeleopConfig, TeleopEngine

        cfg = TeleopConfig.from_wire_dict(raw_cfg)
        robot_model = _resolve_registered_robot(robot_name, state)
        loco_cfg = cfg.resolved_locomotion()
        hand_cfg = cfg.resolved_hands()
        urdf_path = Path(robot_model.preset.urdf_path)
        try:
            urdf_sig = hashlib.sha256(urdf_path.read_bytes()).hexdigest()[:16]
        except OSError:
            urdf_sig = str(urdf_path)
        cache_key = (
            str(robot_model.preset.name),
            urdf_sig,
            loco_cfg.nominal_fps,
            loco_cfg.steps_per_frame,
            loco_cfg.enable_floor,
            loco_cfg.enable_self_collision,
            loco_cfg.enable_spine_arc,
            loco_cfg.enable_reach_sphere,
            loco_cfg.scale_to_robot,
            loco_cfg.align_rotations_to_rest,
            hand_cfg.mode,
        )
        engine = TeleopEngine(robot_model, cfg)
        with lock:
            cached = compiled_cache.get(cache_key)
            if cached is not None:
                compiled_cache.move_to_end(cache_key)
                engine.locomotion._frax_model = cached["frax_model"]
                engine.locomotion._geometry = cached["geometry"]
                engine.locomotion._locked_frax_joints = cached["locked_frax_joints"]
                engine.locomotion._bundles = dict(cached["bundles"])
                engine.locomotion._compile_count = len(engine.locomotion._bundles)

        warmup_modes = raw_cfg.get("warmup_modes", cfg.mode)
        warm = engine.warmup(
            modes=warmup_modes,
            freeze_gc=cfg.freeze_gc,
            warmup_steps=2,
        )

        with lock:
            compiled_cache[cache_key] = {
                "frax_model": engine.locomotion._frax_model,
                "geometry": engine.locomotion._geometry,
                "locked_frax_joints": engine.locomotion._locked_frax_joints,
                "bundles": dict(engine.locomotion._bundles),
            }
            compiled_cache.move_to_end(cache_key)
            while len(compiled_cache) > _MAX_CACHED_WARM_ENGINES:
                compiled_cache.popitem(last=False)

        return engine, warm

    @app.get("/api/teleop/capabilities")
    def teleop_capabilities() -> dict[str, Any]:
        from hhtools.retarget.frax_backend import missing_frax_dependencies
        from hhtools.retarget.teleop.locomotion import VALID_TRACKING_MODES

        missing = missing_frax_dependencies()
        with lock:
            cur_sessions = active_sessions
        return {
            "available": len(missing) == 0,
            "missing_dependencies": list(missing),
            "modes": list(VALID_TRACKING_MODES),
            "hands_modes": ["auto", "on", "off"],
            "ws_path": "/ws/teleop",
            "max_message_bytes": int(max_message_bytes),
            "max_sessions": int(max_sessions),
            "active_sessions": cur_sessions,
        }

    @app.post("/api/teleop/warmup")
    async def teleop_warmup(body: dict[str, Any]) -> dict[str, Any]:
        robot_name = str(body.get("robot") or "").strip()
        if not robot_name:
            raise HTTPException(status_code=400, detail="robot is required")
        raw_cfg = dict(body)
        raw_cfg.setdefault("warmup_modes", body.get("modes", "all"))
        try:
            engine, warm = await anyio.to_thread.run_sync(
                _build_session_engine,
                robot_name,
                raw_cfg,
            )
        except Exception as err:  # noqa: BLE001
            raise HTTPException(status_code=400, detail=f"teleop warmup failed: {err}") from err
        return {
            "ready": True,
            "robot": str(engine.robot_model.preset.name),
            "dof_names": list(engine.dof_names),
            "hand_sides": list(engine.available_hand_sides),
            "warmup": warm,
        }

    @app.websocket("/ws/teleop")
    async def teleop_websocket(websocket: WebSocket) -> None:
        nonlocal active_sessions

        boundary_err = _check_ws_trust_boundary(
            websocket,
            desktop_session_secret=desktop_session_secret,
            desktop_allowed_host=desktop_allowed_host,
            desktop_allowed_origin=desktop_allowed_origin,
        )
        if boundary_err is not None:
            await websocket.close(code=1008, reason=boundary_err)
            return

        with lock:
            if active_sessions >= int(max_sessions):
                await websocket.close(code=1013, reason="Too many active teleop sessions")
                return
            active_sessions += 1

        await websocket.accept()
        engine: Any | None = None
        step_lock = anyio.Lock()

        async def _send_error(code: str, detail: str, seq: Any = None) -> None:
            payload: dict[str, Any] = {"type": "error", "code": code, "detail": detail}
            if seq is not None:
                payload["seq"] = seq
            await websocket.send_json(payload)

        try:
            while True:
                event = await websocket.receive()
                if event.get("type") == "websocket.disconnect":
                    break
                raw_text = event.get("text")
                if raw_text is None:
                    await _send_error(
                        "UNSUPPORTED_FRAME", "only UTF-8 JSON text frames are supported"
                    )
                    continue
                if len(raw_text.encode("utf-8")) > int(max_message_bytes):
                    await _send_error(
                        "MESSAGE_TOO_LARGE",
                        f"frame exceeds {max_message_bytes} byte limit",
                    )
                    continue
                try:
                    msg = json.loads(raw_text)
                except json.JSONDecodeError:
                    await _send_error("INVALID_JSON", "message must be valid JSON")
                    continue
                if not isinstance(msg, dict):
                    await _send_error("INVALID_MESSAGE", "message must be a JSON object")
                    continue

                mtype = str(msg.get("type") or "").strip().lower()
                seq = msg.get("seq")

                if mtype == "ping":
                    await websocket.send_json({"type": "pong", "ts": msg.get("ts")})
                    continue

                if mtype == "configure":
                    robot_name = str(msg.get("robot") or "").strip()
                    if not robot_name:
                        await _send_error("INVALID_CONFIG", "robot is required", seq=seq)
                        continue
                    try:
                        async with step_lock:
                            engine, warm = await anyio.to_thread.run_sync(
                                _build_session_engine,
                                robot_name,
                                msg,
                            )
                    except Exception as err:  # noqa: BLE001
                        await _send_error("CONFIGURE_FAILED", str(err), seq=seq)
                        continue
                    await websocket.send_json(
                        {
                            "type": "configured",
                            "seq": seq,
                            "ready": True,
                            "robot": str(engine.robot_model.preset.name),
                            "mode": engine.locomotion.mode,
                            "dof_names": list(engine.dof_names),
                            "hand_sides": list(engine.available_hand_sides),
                            "warmup": warm,
                        }
                    )
                    continue

                if mtype == "reset":
                    if engine is None:
                        await _send_error("NOT_CONFIGURED", "send 'configure' first", seq=seq)
                        continue
                    async with step_lock:
                        await anyio.to_thread.run_sync(engine.reset)
                    await websocket.send_json({"type": "reset_ok", "seq": seq})
                    continue

                if mtype == "stats":
                    if engine is None:
                        await _send_error("NOT_CONFIGURED", "send 'configure' first", seq=seq)
                        continue
                    async with step_lock:
                        summ = await anyio.to_thread.run_sync(engine.latency_summary)
                    await websocket.send_json(
                        {
                            "type": "stats",
                            "seq": seq,
                            "latency": summ.to_dict(),
                        }
                    )
                    continue

                if mtype == "frame":
                    if engine is None:
                        await _send_error("NOT_CONFIGURED", "send 'configure' first", seq=seq)
                        continue
                    from hhtools.retarget.teleop import TeleopFrame

                    try:
                        frame = TeleopFrame.from_wire_dict(msg)
                    except ValueError as err:
                        await _send_error("INVALID_FRAME", str(err), seq=seq)
                        continue
                    try:
                        async with step_lock:
                            res = await anyio.to_thread.run_sync(engine.step, frame)
                    except Exception as err:  # noqa: BLE001
                        _log.exception("teleop step failed")
                        await _send_error("STEP_FAILED", str(err), seq=seq)
                        continue
                    await websocket.send_json(res.to_wire_dict())
                    continue

                await _send_error(
                    "UNKNOWN_TYPE",
                    f"unsupported message type {mtype!r}",
                    seq=seq,
                )
        except WebSocketDisconnect:
            pass
        finally:
            with lock:
                active_sessions = max(0, active_sessions - 1)
