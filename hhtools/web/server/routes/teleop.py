# SPDX-FileCopyrightText: Copyright (c) 2026 hhtools contributors
# SPDX-License-Identifier: Apache-2.0
"""REST & WebSocket real-time streaming teleoperation routes."""

from __future__ import annotations

import functools
import hashlib
import hmac
import json
import logging
import math
import threading
import xml.etree.ElementTree as ET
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
_MESH_HASH_CACHE_THRESHOLD_BYTES = 64 * 1024
_MAX_MESH_HASH_CACHE_ENTRIES = 1024
_MESH_HASH_LOCK = threading.Lock()
_MESH_HASH_CACHE: OrderedDict[tuple[str, int, int], bytes] = OrderedDict()


def _hash_mesh_file_bytes(canon: Path) -> bytes:
    st = canon.stat()
    if st.st_size < _MESH_HASH_CACHE_THRESHOLD_BYTES:
        return hashlib.sha256(canon.read_bytes()).digest()
    key = (str(canon), int(st.st_mtime_ns), int(st.st_size))
    with _MESH_HASH_LOCK:
        cached = _MESH_HASH_CACHE.get(key)
        if cached is not None:
            _MESH_HASH_CACHE.move_to_end(key)
            return cached
    digest = hashlib.sha256(canon.read_bytes()).digest()
    with _MESH_HASH_LOCK:
        _MESH_HASH_CACHE[key] = digest
        _MESH_HASH_CACHE.move_to_end(key)
        while len(_MESH_HASH_CACHE) > _MAX_MESH_HASH_CACHE_ENTRIES:
            _MESH_HASH_CACHE.popitem(last=False)
    return digest


def _resolve_urdf_mesh_path(raw_filename: str, search_dirs: list[Path]) -> Path | None:
    cleaned = str(raw_filename or "").strip()
    if not cleaned:
        return None
    if cleaned.startswith("package://"):
        parts = cleaned[len("package://") :].split("/", 1)
        cleaned = parts[1] if len(parts) > 1 else parts[0]
    elif cleaned.startswith("file://"):
        cleaned = cleaned[len("file://") :]
    cand = Path(cleaned)
    if cand.is_absolute() and cand.is_file():
        return cand
    for base in search_dirs:
        p = base / cleaned
        if p.is_file():
            return p
    return None


def _compute_robot_cache_fingerprint(robot_model: Any) -> str:
    """Hash preset topology (DOF order, IK map, feet, YAML) + URDF + referenced mesh bytes."""
    preset = robot_model.preset
    hasher = hashlib.sha256()

    dof_names = (
        list(robot_model.dof_names())
        if callable(getattr(robot_model, "dof_names", None))
        else list(getattr(preset, "dof_order", ()) or ())
    )
    meta_payload = {
        "name": str(preset.name),
        "dof_order": dof_names,
        "preset_dof_order": list(getattr(preset, "dof_order", ()) or ()),
        "ik_map": dict(getattr(preset, "ik_map", None) or {}),
        "feet": dict(getattr(preset, "feet", None) or {}),
        "rest_offsets": dict(getattr(preset, "rest_offsets", None) or {}),
        "length_scale": float(getattr(preset, "length_scale", 1.0)),
        "up_axis": str(getattr(preset, "up_axis", "Z")),
        "forward_axis": str(getattr(preset, "forward_axis", "X")),
        "meta": dict(getattr(preset, "meta", None) or {}),
    }
    hasher.update(json.dumps(meta_payload, sort_keys=True, default=str).encode("utf-8"))

    root_dir = getattr(preset, "root_dir", None)
    if root_dir is not None:
        for yname in ("robot.yaml", "robot.yml"):
            yp = Path(root_dir) / yname
            if yp.is_file():
                try:
                    hasher.update(yname.encode("utf-8"))
                    hasher.update(yp.read_bytes())
                except OSError:
                    pass

    urdf_raw = getattr(preset, "urdf_path", None)
    if urdf_raw is None:
        hasher.update(b"no-urdf")
        return hasher.hexdigest()[:24]

    urdf_path = Path(urdf_raw)
    try:
        urdf_bytes = urdf_path.read_bytes()
    except OSError:
        hasher.update(str(urdf_path).encode("utf-8"))
        return hasher.hexdigest()[:24]

    hasher.update(urdf_bytes)

    search_dirs: list[Path] = [urdf_path.parent, urdf_path.parent.parent]
    for sp in getattr(preset, "mesh_search_paths", ()) or ():
        search_dirs.append(Path(sp))
    if root_dir is not None:
        search_dirs.append(Path(root_dir))

    try:
        root_elem = ET.fromstring(urdf_bytes)
    except ET.ParseError:
        return hasher.hexdigest()[:24]

    mesh_refs = sorted(
        {
            str(elem.attrib.get("filename", "")).strip()
            for elem in root_elem.iter("mesh")
            if elem.attrib.get("filename")
        }
    )
    hashed_files: set[Path] = set()
    for ref in mesh_refs:
        hasher.update(ref.encode("utf-8"))
        resolved = _resolve_urdf_mesh_path(ref, search_dirs)
        if resolved is None:
            hasher.update(b":missing")
            continue
        canon = resolved.resolve()
        if canon in hashed_files:
            continue
        hashed_files.add(canon)
        try:
            hasher.update(_hash_mesh_file_bytes(canon))
        except OSError:
            hasher.update(str(canon).encode("utf-8"))

    return hasher.hexdigest()[:24]


def _normalize_warmup_modes(raw_modes: Any, default_mode: str) -> tuple[str, ...]:
    from hhtools.retarget.teleop.locomotion import VALID_TRACKING_MODES

    if raw_modes is None:
        return (default_mode,)
    if isinstance(raw_modes, str):
        low = raw_modes.strip().lower()
        if low == "all":
            return tuple(VALID_TRACKING_MODES)
        if low not in VALID_TRACKING_MODES:
            raise ValueError(f"unsupported warmup mode {raw_modes!r}")
        return (low,)
    if isinstance(raw_modes, (list, tuple)):
        out: list[str] = []
        for item in raw_modes:
            if not isinstance(item, str):
                raise ValueError(f"warmup_modes entries must be strings, got {item!r}")
            low = item.strip().lower()
            if low not in VALID_TRACKING_MODES:
                raise ValueError(f"unsupported warmup mode {item!r}")
            if low not in out:
                out.append(low)
        if not out:
            raise ValueError("warmup_modes cannot be empty")
        return tuple(out)
    raise ValueError(f"invalid warmup_modes {raw_modes!r}")


def _hydrate_engine_from_cache(engine: Any, cached: dict[str, Any]) -> None:
    """Inject shared immutable compiled XLA executables while keeping session state isolated."""
    from hhtools.retarget.teleop.filters import OneEuroConfig, OneEuroFilter
    from hhtools.retarget.teleop.hands import _CompiledHandSide

    engine.locomotion._frax_model = cached["frax_model"]
    engine.locomotion._geometry = cached["geometry"]
    engine.locomotion._locked_frax_joints = cached["locked_frax_joints"]
    engine.locomotion._proxy_error = cached["proxy_error"]
    engine.locomotion._bundles = dict(cached["bundles"])
    engine.locomotion._compile_count = len(engine.locomotion._bundles)
    if cached["bundles"]:
        active_b = cached["bundles"].get(engine.locomotion.mode) or next(
            iter(cached["bundles"].values())
        )
        engine.locomotion._floor_active = bool(active_b.floor_active)
        engine.locomotion._self_collision_active = bool(active_b.self_collision_active)

    hcfg = engine.hands.config
    cached_hands: dict[str, dict[str, Any]] = cached.get("hands") or {}
    for side, hdata in cached_hands.items():
        engine.hands._sides[side] = _CompiledHandSide(
            side=side,
            dhm=hdata["dhm"],
            rest_kp=hdata["rest_kp"],
            moving_joint_names=hdata["moving_joint_names"],
            actuated_joint_names=hdata["actuated_joint_names"],
            compiled_step=hdata["compiled_step"],
            compile_ms=hdata["compile_ms"],
            kp_filter=OneEuroFilter(
                OneEuroConfig(
                    min_cutoff=hcfg.kp_filter_min_cutoff,
                    beta=hcfg.kp_filter_beta,
                    dt_min=hcfg.dt_min,
                    dt_max=hcfg.dt_max,
                )
            ),
        )
    engine.hands._compile_count = len(engine.hands._sides)


def _snapshot_engine_for_cache(engine: Any) -> dict[str, Any]:
    """Snapshot immutable compiled XLA bundles and hand step executables for reuse."""
    hands_snap: dict[str, dict[str, Any]] = {}
    for side, cs in engine.hands._sides.items():
        hands_snap[side] = {
            "dhm": cs.dhm,
            "rest_kp": cs.rest_kp,
            "moving_joint_names": cs.moving_joint_names,
            "actuated_joint_names": cs.actuated_joint_names,
            "compiled_step": cs.compiled_step,
            "compile_ms": cs.compile_ms,
        }
    return {
        "frax_model": engine.locomotion._frax_model,
        "geometry": engine.locomotion._geometry,
        "locked_frax_joints": engine.locomotion._locked_frax_joints,
        "proxy_error": engine.locomotion._proxy_error,
        "bundles": dict(engine.locomotion._bundles),
        "hands": hands_snap,
    }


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
    supplied = websocket.headers.get("x-hhtools-session", "")
    if not hmac.compare_digest(
        supplied.encode("utf-8"),
        desktop_session_secret.encode("utf-8"),
    ):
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
    active_warmups = 0
    max_warmups = max(2, int(max_sessions))
    compile_semaphore = threading.Semaphore(1)
    # Per-cache-key single-flight locks: concurrent cold requests for the same config coalesce
    # onto one XLA compilation instead of launching duplicate compiles.
    key_locks: dict[tuple[Any, ...], list[Any]] = {}
    # Cache compiled XLA bundles keyed by full robot fingerprint + solver config so reconnects
    # start warm while every WebSocket session retains completely isolated filter/solver state.
    compiled_cache: OrderedDict[tuple[Any, ...], dict[str, Any]] = OrderedDict()

    def _acquire_key_lock(cache_key: tuple[Any, ...]) -> threading.Lock:
        with lock:
            entry = key_locks.get(cache_key)
            if entry is None:
                entry = [threading.Lock(), 0]
                key_locks[cache_key] = entry
            entry[1] += 1
            return entry[0]

    def _release_key_lock(cache_key: tuple[Any, ...]) -> None:
        with lock:
            entry = key_locks.get(cache_key)
            if entry is not None:
                entry[1] -= 1
                if entry[1] <= 0:
                    key_locks.pop(cache_key, None)

    def _build_session_engine(robot_name: str, raw_cfg: dict[str, Any]):
        from hhtools.retarget.teleop import TeleopConfig, TeleopEngine

        cfg = TeleopConfig.from_wire_dict(raw_cfg)
        robot_model = _resolve_registered_robot(robot_name, state)
        loco_cfg = cfg.resolved_locomotion()
        hand_cfg = cfg.resolved_hands()
        robot_fp = _compute_robot_cache_fingerprint(robot_model)
        cache_key = (
            str(robot_model.preset.name),
            robot_fp,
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
        warmup_modes = raw_cfg.get("warmup_modes", cfg.mode)
        req_modes = _normalize_warmup_modes(warmup_modes, cfg.mode)

        engine = TeleopEngine(robot_model, cfg)
        req_hands = tuple(engine.available_hand_sides)

        k_lock = _acquire_key_lock(cache_key)
        try:
            with k_lock:
                with lock:
                    cached = compiled_cache.get(cache_key)
                    if cached is not None:
                        compiled_cache.move_to_end(cache_key)
                if cached is not None:
                    _hydrate_engine_from_cache(engine, cached)

                needs_compile = any(m not in engine.locomotion._bundles for m in req_modes) or any(
                    s not in engine.hands._sides for s in req_hands
                )
                # Never allow remote clients to trigger process-global gc.collect()/gc.freeze().
                if needs_compile:
                    with compile_semaphore:
                        warm = engine.warmup(
                            modes=req_modes,
                            freeze_gc=False,
                            warmup_steps=2,
                        )
                else:
                    warm = engine.warmup(
                        modes=req_modes,
                        freeze_gc=False,
                        warmup_steps=2,
                    )

                with lock:
                    compiled_cache[cache_key] = _snapshot_engine_for_cache(engine)
                    compiled_cache.move_to_end(cache_key)
                    while len(compiled_cache) > _MAX_CACHED_WARM_ENGINES:
                        compiled_cache.popitem(last=False)
        finally:
            _release_key_lock(cache_key)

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
        nonlocal active_warmups
        robot_name = str(body.get("robot") or "").strip()
        if not robot_name:
            raise HTTPException(status_code=400, detail="robot is required")
        with lock:
            if active_warmups >= max_warmups:
                raise HTTPException(
                    status_code=429,
                    detail="Too many concurrent teleop warmup requests",
                )
            active_warmups += 1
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
        finally:
            with lock:
                active_warmups = max(0, active_warmups - 1)
        return {
            "ready": True,
            "robot": str(engine.robot_model.preset.name),
            "dof_names": list(engine.dof_names),
            "hand_sides": list(engine.available_hand_sides),
            "warmed_modes": list(engine.locomotion.warmed_modes),
            "floor_active": bool(engine.locomotion.floor_active),
            "self_collision_active": bool(engine.locomotion.self_collision_active),
            "degraded_reasons": list(engine.locomotion.degraded_reasons),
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

        admitted = False
        with lock:
            if active_sessions < int(max_sessions):
                active_sessions += 1
                admitted = True
        if not admitted:
            await websocket.close(code=1013, reason="Too many active teleop sessions")
            return

        engine: Any | None = None
        step_lock = anyio.Lock()

        def _safe_seq(raw_seq: Any) -> Any:
            if isinstance(raw_seq, bool):
                return None
            if isinstance(raw_seq, (int, str)):
                return raw_seq
            if isinstance(raw_seq, float) and math.isfinite(raw_seq):
                return raw_seq
            return None

        async def _send_error(code: str, detail: str, seq: Any = None) -> None:
            payload: dict[str, Any] = {"type": "error", "code": code, "detail": detail}
            clean_seq = _safe_seq(seq)
            if clean_seq is not None:
                payload["seq"] = clean_seq
            await websocket.send_json(payload)

        try:
            await websocket.accept()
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
                except (json.JSONDecodeError, RecursionError):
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
                            "seq": _safe_seq(seq),
                            "ready": True,
                            "robot": str(engine.robot_model.preset.name),
                            "mode": engine.locomotion.mode,
                            "warmed_modes": list(engine.locomotion.warmed_modes),
                            "dof_names": list(engine.dof_names),
                            "hand_sides": list(engine.available_hand_sides),
                            "floor_active": bool(engine.locomotion.floor_active),
                            "self_collision_active": bool(engine.locomotion.self_collision_active),
                            "degraded_reasons": list(engine.locomotion.degraded_reasons),
                            "warmup": warm,
                        }
                    )
                    continue

                if mtype == "calibrate":
                    if engine is None:
                        await _send_error("NOT_CONFIGURED", "send 'configure' first", seq=seq)
                        continue
                    from hhtools.retarget.teleop import TeleopFrame

                    try:
                        frame = TeleopFrame.from_wire_dict(msg)
                    except (ValueError, TypeError, OverflowError, RecursionError) as err:
                        await _send_error("INVALID_FRAME", str(err), seq=seq)
                        continue
                    try:
                        async with step_lock:
                            cal = await anyio.to_thread.run_sync(engine.calibrate, frame)
                    except Exception as err:  # noqa: BLE001
                        await _send_error("CALIBRATE_FAILED", str(err), seq=seq)
                        continue
                    await websocket.send_json(
                        {
                            "type": "calibrated",
                            "seq": _safe_seq(seq),
                            **cal,
                        }
                    )
                    continue

                if mtype == "reset":
                    if engine is None:
                        await _send_error("NOT_CONFIGURED", "send 'configure' first", seq=seq)
                        continue
                    async with step_lock:
                        await anyio.to_thread.run_sync(engine.reset)
                    await websocket.send_json({"type": "reset_ok", "seq": _safe_seq(seq)})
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
                            "seq": _safe_seq(seq),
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
                    except (ValueError, TypeError, OverflowError, RecursionError) as err:
                        await _send_error("INVALID_FRAME", str(err), seq=seq)
                        continue
                    if frame.mode is not None and frame.mode not in engine.locomotion.warmed_modes:
                        await _send_error(
                            "MODE_NOT_WARMED",
                            f"mode {frame.mode!r} is not warmed for this session "
                            f"(warmed: {list(engine.locomotion.warmed_modes)}); "
                            "reconfigure with warmup_modes including this mode",
                            seq=seq,
                        )
                        continue
                    try:
                        async with step_lock:
                            res = await anyio.to_thread.run_sync(
                                functools.partial(engine.step, frame, allow_lazy_compile=False)
                            )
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
