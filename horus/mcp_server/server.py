"""Authenticated MCP streamable-HTTP API for HORUS flight moves and observations."""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import os
from collections.abc import Callable, Mapping
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from horus.config import ExecutorSettings, HorusConfig
from horus.event_log import JsonlEventLog, event_log_path_from_environment
from horus.events import EventBus
from horus.executor import HorusExecutor
from horus.flight import FlightLink
from horus.logging import add_logging_arguments, configure_logging, install_unhandled_exception_hooks
from horus.paths import default_runs_dir
from horus.mcp_server import flight as flight_tools
from horus.mcp_server import guidance, maps, scene, tasks
from horus.mcp_server import perception as perception_tools
from horus.mcp_server import autonomy as autonomy_tools
from horus.mcp_server.context import CLIENT_SCOPE_KEY, ToolContext
from horus.mcp_server.roles import (
    MAIN_ROLE,
    ROLE_SCOPE_KEY,
    create_role_gated_mcp,
    policy_for,
    role_tokens,
    roles_summary,
)


def _client_label_from_headers(headers: Mapping[bytes, bytes], scope: Mapping[str, Any]) -> dict[str, Any]:
    x_client = headers.get(b"x-horus-client", b"").decode("latin-1", errors="replace").strip()
    sid = headers.get(b"mcp-session-id", b"").decode("latin-1", errors="replace").strip()
    if x_client:
        return {"internal": True, "label": x_client, "session_id": sid}
    ua = headers.get(b"user-agent", b"").decode("latin-1", errors="replace").strip()
    short_ua = ua.split()[0].split("/")[0] if ua else ""
    if not short_ua or short_ua.lower() in {"python-httpx", "python", "aiohttp", "mozilla", "curl"}:
        short_ua = "external-mcp"
    client_addr = scope.get("client")
    fallback_id = f"{short_ua}:{client_addr[0]}" if isinstance(client_addr, (tuple, list)) and client_addr else short_ua
    return {"internal": False, "label": short_ua, "session_id": sid or fallback_id}


class BearerTokenASGI:
    """Small ASGI gate that protects the MCP endpoint before request parsing and tells the
    request's role (``horus.mcp_server.roles``) from its bearer token."""

    def __init__(
        self,
        app: Any,
        tokens: Mapping[str, str],
        *,
        settings_handler: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None,
        mcp_clients: Any | None = None,
    ):
        if not tokens or not all(tokens.values()):
            raise ValueError("MCP bearer tokens must not be empty")
        self.app = app
        self._settings_handler = settings_handler
        self._mcp_clients = mcp_clients
        self._expected = [(role, f"Bearer {token}".encode("utf-8")) for role, token in tokens.items()]

    @staticmethod
    async def _send_json(send: Any, status: int, payload: Mapping[str, Any], headers: list[tuple[bytes, bytes]] | None = None) -> None:
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": status,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode("ascii")),
                    *(headers or []),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = {key.lower(): value for key, value in scope.get("headers", [])}
        supplied = headers.get(b"authorization", b"")
        # Every token is compared, in constant time, whichever matches.
        role = None
        for name, expected in self._expected:
            if hmac.compare_digest(supplied, expected):
                role = name
        if role is None:
            await self._send_json(send, 401, {"error": "unauthorized"}, [(b"www-authenticate", b"Bearer")])
            return
        if (
            self._settings_handler is not None
            and scope.get("path") in {"/horus/settings", "/horus/autonomy", "/horus/oracle", "/horus/molmo3"}
            and scope.get("method", "GET").upper() in {"GET", "POST"}
        ):
            if role != MAIN_ROLE:
                await self._send_json(send, 403, {"error": "forbidden"})
                return
            path = scope.get("path")
            is_oracle = path == "/horus/oracle"
            is_molmo3 = path == "/horus/molmo3"
            if scope.get("method", "GET").upper() == "GET":
                action = "oracle_status" if is_oracle else ("molmo3_status" if is_molmo3 else "status")
                res = await asyncio.to_thread(self._settings_handler, {"_action": action})
                await self._send_json(send, 200, res)
                return
            chunks: list[bytes] = []
            total = 0
            max_body = 4 * 1024 * 1024 if is_molmo3 else 65536
            while True:
                msg = await receive()
                if msg.get("type") == "http.request":
                    part = msg.get("body", b"")
                    total += len(part)
                    if total > max_body:
                        await self._send_json(send, 413, {"error": "payload too large"})
                        return
                    chunks.append(part)
                    if not msg.get("more_body", False):
                        break
                elif msg.get("type") == "http.disconnect":
                    return
            try:
                payload = json.loads(b"".join(chunks).decode("utf-8"))
                if not isinstance(payload, Mapping):
                    raise ValueError("settings payload must be a JSON object")
                if is_oracle:
                    payload = {"_action": "oracle_set", **payload}
                elif is_molmo3:
                    if "action" in payload:
                        m_action = "molmo3_lifecycle"
                    elif "messages" in payload:
                        m_action = "molmo3_chat"
                    else:
                        m_action = "molmo3_query"
                    payload = {"_action": m_action, **payload}
                result = await asyncio.to_thread(self._settings_handler, payload)
            except ValueError as exc:
                await self._send_json(send, 400, {"error": str(exc)})
                return
            except RuntimeError as exc:
                await self._send_json(send, 503, {"error": str(exc)})
                return
            await self._send_json(send, 200, result)
            return
        client_info = _client_label_from_headers(headers, scope)
        if not client_info["internal"] and self._mcp_clients is not None:
            self._mcp_clients.note_request(client_info)
        await self.app({**scope, ROLE_SCOPE_KEY: role, CLIENT_SCOPE_KEY: client_info}, receive, send)


def _write_current_run_pointer(run_dir: Path) -> None:
    pointer = default_runs_dir() / "horus" / "current-run"
    pointer.parent.mkdir(parents=True, exist_ok=True)
    temporary = pointer.with_name(f".{pointer.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(str(run_dir.resolve()), encoding="utf-8")
        os.replace(temporary, pointer)
    finally:
        temporary.unlink(missing_ok=True)


def create_mcp(
    config: HorusConfig,
    executor: HorusExecutor,
    flight: FlightLink,
    perception: Any,
    *,
    perception_unavailable_reason: str | None = None,
    event_log: JsonlEventLog | None = None,
    image_publisher: Any = None,
    event_bus: EventBus | None = None,
    control_mode_manager: Any = None,
) -> Any:
    """Build the pinned MCP SDK server and register the complete must-have tool set; each
    caller sees and calls only its role's tools (``horus.mcp_server.roles``)."""
    cs = (
        getattr(control_mode_manager, "control_system", "classic")
        if control_mode_manager is not None
        else "classic"
    )
    mcp = create_role_gated_mcp(
        "HORUS",
        instructions=guidance.mcp_server_instructions(cs, config.executor.link_loss_rth_delay_s),
    )
    ctx = ToolContext(
        mcp,
        config,
        executor,
        flight,
        perception,
        perception_unavailable_reason=perception_unavailable_reason,
        event_log=event_log,
        image_publisher=image_publisher,
        event_bus=event_bus or EventBus(),
        control_mode_manager=control_mode_manager,
    )
    # A call refused for its role reaches no tool, but the event log records it.
    mcp.on_refused = ctx.log_refused_call
    mcp._tool_ctx = ctx
    for module in (guidance, flight_tools, perception_tools, scene, tasks, maps, autonomy_tools):
        module.register(mcp, ctx)
    return mcp


def _apply_live_settings(ctx: ToolContext, payload: Mapping[str, Any]) -> dict[str, Any]:
    """Apply runtime executor, perception, and Autonomous Vision settings to the running Drone board."""
    action = payload.get("_action")
    mgr = getattr(ctx, "control_mode_manager", None)
    if action == "status":
        status_payload = mgr.status() if mgr is not None else {"control_system": "classic"}
        if status_payload.get("tracker") == "oracle":
            status_payload["readiness"] = mgr.readiness()
        if ctx is not None and hasattr(ctx, "mcp_clients"):
            status_payload = {**status_payload, "mcp_clients": ctx.mcp_clients.status()}
        return status_payload
    if action == "stop_and_hover":
        return mgr.stop_and_hover() if mgr is not None else {"status": "stopped"}
    if action == "oracle_status":
        feed = getattr(ctx.perception, "oracle_feed", None) if ctx.perception is not None else None
        return feed.ray_trace_status() if feed is not None else {"available": False}
    if action == "oracle_set":
        feed = getattr(ctx.perception, "oracle_feed", None) if ctx.perception is not None else None
        if feed is None:
            return {"available": False}
        if payload.get("forget") is True:
            feed.forget()
        if any(k in payload for k in ("classes", "hidden", "picked")):
            classes = payload.get("classes")
            if classes is not None and (isinstance(classes, (str, bytes)) or not isinstance(classes, (list, tuple))):
                raise ValueError("classes must be a list of class names")
            picked = payload.get("picked")
            if picked is not None:
                if isinstance(picked, (str, bytes)) or not isinstance(picked, (list, tuple)):
                    raise ValueError("picked must be a list of entity IDs")
                if any(isinstance(item, bool) for item in picked):
                    raise ValueError("picked entity IDs must be integers")
            hidden = payload.get("hidden")
            if hidden is not None and not isinstance(hidden, bool):
                raise ValueError("hidden must be a boolean")
            try:
                feed.set_ray_trace(classes=classes, hidden=hidden, picked=picked)
            except TypeError as exc:
                raise ValueError(str(exc)) from exc
        return feed.ray_trace_status()
    if action == "set_gimbal_lock":
        if mgr is None:
            return {"status": "no_lock", "message": "No Autonomous Vision manager.", "gimbal_lock": False}
        return mgr.set_gimbal_lock(bool(payload.get("enabled")))
    if action == "molmo3_status":
        if mgr is None:
            from horus.autonomy.models import molmo3_readiness

            return {"loaded": False, "readiness": molmo3_readiness(), "video_buffer": {"buffered_frames": 0}}
        return mgr.molmo3_status()
    if action == "molmo3_lifecycle":
        if mgr is None:
            raise RuntimeError("No ControlModeManager active on Drone board.")
        return mgr.molmo3_lifecycle(str(payload.get("action") or ""))
    if action == "molmo3_query":
        if mgr is None:
            raise RuntimeError("No ControlModeManager active on Drone board.")
        return mgr.molmo3_query(payload)
    if action == "molmo3_chat":
        if mgr is None:
            raise RuntimeError("No ControlModeManager active on Drone board.")
        return mgr.molmo3_chat(payload)

    applied: list[str] = []

    if "camera_hfov_deg" in payload and payload["camera_hfov_deg"] is not None and mgr is not None:
        try:
            hfov = float(payload["camera_hfov_deg"])
        except (TypeError, ValueError):
            hfov = None
        if hfov is not None:
            mgr.set_camera_hfov_deg(hfov)
            # Keep the executor camera model in step: it shares the same HFOV for
            # bearing math, so a live Camera HFOV change must not leave it stale.
            try:
                new_executor = replace(
                    ctx.config.executor, camera_horizontal_fov_deg=float(hfov)
                )
                ctx.config = replace(ctx.config, executor=new_executor)
                if ctx.executor is not None:
                    if hasattr(ctx.executor, "update_settings"):
                        ctx.executor.update_settings(new_executor)
                    else:
                        ctx.executor.settings = new_executor
            except Exception:
                pass
            applied.append("camera_hfov_deg")

    autonomy_patch = payload.get("autonomy") if "autonomy" in payload else payload.get("robotics")
    if isinstance(autonomy_patch, Mapping) and mgr is not None:
        if "environment_mode" in autonomy_patch and autonomy_patch["environment_mode"]:
            mgr.set_environment_mode(str(autonomy_patch["environment_mode"]))
            applied.append("autonomy.environment_mode")
        if any(
            k in autonomy_patch
            for k in (
                "local_mode",
                "local_model_dir",
                "local_base_url",
                "local_model",
                "local_coord_format",
                "local_api_key",
            )
        ):
            mgr.configure_local_vlm(
                local_mode=autonomy_patch.get("local_mode"),
                local_model_dir=autonomy_patch.get("local_model_dir"),
                local_base_url=autonomy_patch.get("local_base_url"),
                local_model=autonomy_patch.get("local_model"),
                local_coord_format=autonomy_patch.get("local_coord_format"),
                local_api_key=autonomy_patch.get("local_api_key"),
            )
            applied.append("autonomy.local_vlm")
        if "grounding_provider" in autonomy_patch and autonomy_patch["grounding_provider"]:
            mgr.set_grounding_provider(str(autonomy_patch["grounding_provider"]))
            applied.append("autonomy.grounding_provider")
        if any(k in autonomy_patch for k in ("molmo3_max_crops", "molmo3_vram_policy")):
            mgr.configure_molmo3(
                max_crops=(
                    int(autonomy_patch["molmo3_max_crops"])
                    if autonomy_patch.get("molmo3_max_crops") is not None
                    else None
                ),
                vram_policy=(
                    str(autonomy_patch["molmo3_vram_policy"])
                    if autonomy_patch.get("molmo3_vram_policy") is not None
                    else None
                ),
            )
            applied.append("autonomy.molmo3")
        if "sam2_size" in autonomy_patch and autonomy_patch["sam2_size"]:
            mgr.set_sam2_size(str(autonomy_patch["sam2_size"]))
            applied.append("autonomy.sam2_size")
        if "control_system" in autonomy_patch and autonomy_patch["control_system"]:
            sw_res = mgr.switch_mode(str(autonomy_patch["control_system"]))
            if not sw_res.get("ok"):
                raise ValueError(sw_res.get("error") or "Failed to switch control_system")
            applied.append("autonomy.control_system")
        if autonomy_patch.get("reload_api_key"):
            mgr.reload_api_key(autonomy_patch.get("api_key"))
            applied.append("autonomy.api_key")
        if any(
            k in autonomy_patch
            for k in ("max_calls_per_skill", "max_calls_per_mission", "verify_interval_s", "reanchor_cooldown_s")
        ):
            mgr.update_limits(
                max_calls_per_skill=autonomy_patch.get("max_calls_per_skill"),
                max_calls_per_mission=autonomy_patch.get("max_calls_per_mission"),
                verify_interval_s=autonomy_patch.get("verify_interval_s"),
                reanchor_cooldown_s=autonomy_patch.get("reanchor_cooldown_s"),
            )
            applied.append("autonomy.limits")

    prompt_patch = payload.get("system_prompts")
    if isinstance(prompt_patch, Mapping):
        if "classic" in prompt_patch:
            val = prompt_patch.get("classic")
            ctx.custom_system_prompt_classic = str(val).strip() if isinstance(val, str) and val.strip() else None
            applied.append("system_prompts.classic")
        if "autonomy" in prompt_patch or "robotics" in prompt_patch:
            val = prompt_patch.get("autonomy") if "autonomy" in prompt_patch else prompt_patch.get("robotics")
            ctx.custom_system_prompt_autonomy = str(val).strip() if isinstance(val, str) and val.strip() else None
            applied.append("system_prompts.autonomy")

    ex_patch = payload.get("executor")
    if isinstance(ex_patch, Mapping) and ctx.executor is not None:
        cur = ctx.executor.settings
        allowed_ex = {
            "control_hz",
            "speed_m_s",
            "vertical_speed_m_s",
            "turn_rate_deg_s",
            "arrival_tolerance_m",
            "command_ttl_s",
            "default_gimbal_pitch_deg",
            "link_loss_rth_delay_s",
            "telemetry_max_age_s",
            "precision_landing_stall_s",
        }
        updates = {k: v for k, v in ex_patch.items() if k in allowed_ex and v is not None}
        if updates:
            new_ex = replace(cur, **updates)
            if hasattr(ctx.executor, "update_settings"):
                ctx.executor.update_settings(new_ex)
            else:
                ctx.executor.settings = new_ex
            applied.extend(f"executor.{k}" for k in updates)

    perc_patch = payload.get("perception")
    if isinstance(perc_patch, Mapping):
        cur_p = ctx.config.perception
        cfg_updates: dict[str, Any] = {}
        for key in ("point_compensation", "render_width_px", "max_fps", "detector_max_fps", "open_vocab_hz", "ring_buffer_s"):
            if key in perc_patch and perc_patch[key] is not None:
                cfg_updates[key] = perc_patch[key]
        new_p = replace(cur_p, **cfg_updates) if cfg_updates else cur_p
        ctx.config = replace(ctx.config, perception=new_p)
        if ctx.perception is not None:
            if hasattr(ctx.perception, "update_runtime_settings"):
                ctx.perception.update_runtime_settings(
                    max_fps=perc_patch.get("max_fps"),
                    detector_max_fps=perc_patch.get("detector_max_fps"),
                    open_vocab_hz=perc_patch.get("open_vocab_hz"),
                    ring_buffer_s=perc_patch.get("ring_buffer_s"),
                )
            if "yolo_enabled" in perc_patch and perc_patch["yolo_enabled"] is not None:
                if hasattr(ctx.perception, "set_yolo_enabled"):
                    ctx.perception.set_yolo_enabled(bool(perc_patch["yolo_enabled"]))
                applied.append("perception.yolo_enabled")
        applied.extend(f"perception.{k}" for k in cfg_updates)

    return {
        "ok": True,
        "applied": applied,
        "autonomy": mgr.status() if mgr is not None else None,
    }


def create_application(mcp: Any, token: str | None = None) -> Any:
    """Wrap the SDK's MCP streamable HTTP ASGI app with mandatory bearer auth: the main token, plus
    each crew role's token and its helper slots, set in the environment
    (``horus.mcp_server.roles.CREW_ROLES``)."""

    credential = token or os.environ.get("HORUS_MCP_TOKEN")
    if not credential:
        raise RuntimeError("HORUS_MCP_TOKEN must be set before starting the MCP server")
    tokens = role_tokens(credential, os.environ)
    policy = policy_for(tokens)
    logging.getLogger(__name__).info("Drone board roles: %s", roles_summary(tokens))
    logging.getLogger(__name__).info(
        "Drone board flight authority: %s (%s)",
        policy.flight_authority,
        "the commander keeps no flight tool" if policy.flight_authority == "pilot"
        else "no pilot configured: the main token flies",
    )
    # The role gate reads who may fly and point from here (horus.mcp_server.roles).
    mcp.policy = policy
    app = mcp.streamable_http_app()
    ctx = getattr(mcp, "_tool_ctx", None)
    handler = (lambda payload: _apply_live_settings(ctx, payload)) if ctx is not None else None
    mcp_clients = ctx.mcp_clients if ctx is not None and hasattr(ctx, "mcp_clients") else None
    return BearerTokenASGI(app, tokens, settings_handler=handler, mcp_clients=mcp_clients)


def main(argv: list[str] | None = None) -> None:
    import argparse

    import uvicorn

    from horus.config import load_config
    from horus.executor import HorusExecutor
    from horus.flight import MavlinkFlightLink
    from horus.gimbal import MavlinkGimbal
    from horus.mcp_server.gz_image import LIVE_IMAGE_TOPIC, GazeboImagePublisher

    from dotenv import load_dotenv

    load_dotenv(override=False)

    parser = argparse.ArgumentParser(description="Run the authenticated HORUS MCP server.")
    parser.add_argument(
        "--no-perception",
        action="store_true",
        help="run flight, emergency, and state tools without initializing the camera",
    )
    add_logging_arguments(parser)
    args = parser.parse_args(argv)
    config = load_config()
    token = os.environ.get(config.server.auth_token_env)
    from horus.autonomy.key_manager import resolve_gemini_key

    resolved_gemini = resolve_gemini_key().api_key
    configure_logging(
        level=args.log_level,
        fmt=args.log_format,
        log_file=args.log_file,
        component="mcp",
        extra_secrets=[token, resolved_gemini],
    )
    install_unhandled_exception_hooks("horus.mcp_server")
    logging.getLogger(__name__).info(
        "HORUS config %s (perception.source %s)",
        os.environ.get("HORUS_CONFIG", "config/horus.yaml"), config.perception.source,
    )
    if not token:
        raise SystemExit(f"{config.server.auth_token_env} must be set before starting HORUS MCP")

    run_dir_override = os.environ.get("HORUS_RUN_DIR")
    run_dir = (
        Path(run_dir_override).expanduser()
        if run_dir_override
        else default_runs_dir() / "horus"
        / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S.%fZ}_{uuid4().hex[:8]}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    _write_current_run_pointer(run_dir)
    event_log_path = event_log_path_from_environment()
    print(f"HORUS MCP run directory: {run_dir}")
    event_log = JsonlEventLog(event_log_path)
    event_bus = EventBus()

    flight = MavlinkFlightLink(
        config.flight,
        gimbal_active=config.gimbal.connection is not None,
    )
    gimbal = (
        None if config.gimbal.connection is None
        else MavlinkGimbal(config.gimbal, flight.telemetry)
    )
    perception = None
    executor = None
    unavailable_reason: str | None = None
    image_publisher = None
    live_publisher = None
    # GTA V and Built-in 3D draw the camera view themselves and no Gazebo GUI watches them:
    # rendering and converting every frame for a gz topic there would only cost CPU.
    gazebo_images = not config.perception.source.startswith(("gta://", "sim://"))
    if not gazebo_images:
        logging.getLogger(__name__).info("External/3D frame source: Gazebo image publishers are off")
    try:
        flight.connect()
        if gimbal is not None:
            gimbal.connect()
        if args.no_perception:
            unavailable_reason = "disabled by --no-perception"
        elif not config.perception.enabled:
            unavailable_reason = "disabled by perception.enabled=false"
        else:
            try:
                # Vision dependencies (NumPy, OpenCV, ONNX Runtime) are needed only here, so a
                # flight-only install with the server extra can run --help and --no-perception.
                from horus.mcp_server.live_view import LivePerceptionView
                from horus.perception import create_perception_system

                perception = create_perception_system(
                    config.perception,
                    flight,
                    gimbal=gimbal,
                    camera_horizontal_fov_deg=config.executor.camera_horizontal_fov_deg,
                    event_bus=event_bus,
                )
                live_publisher = GazeboImagePublisher(LIVE_IMAGE_TOPIC) if gazebo_images else None
                perception.start(
                    LivePerceptionView(
                        perception,
                        live_publisher,
                        ignore_regions=config.perception.ignore_regions,
                        detector_name=Path(config.perception.detector_model).stem,
                    )
                )
            except Exception as exc:
                unavailable_reason = f"camera initialization failed: {exc}"
                logging.getLogger(__name__).warning(
                    "Perception unavailable; continuing with flight and state tools: %s",
                    exc,
                )
                if perception is not None:
                    perception.close()
                    perception = None

        image_publisher = GazeboImagePublisher() if gazebo_images else None
        executor = HorusExecutor(flight, config.executor, perception, event_bus=event_bus, gimbal=gimbal)
        from horus.autonomy.control_mode_manager import ControlModeManager

        control_mode_manager = ControlModeManager(
            flight,
            executor=executor,
            perception=perception,
            event_bus=event_bus,
            hfov_deg=config.executor.camera_horizontal_fov_deg,
        )
        mcp = create_mcp(
            config,
            executor,
            flight,
            perception,
            perception_unavailable_reason=unavailable_reason,
            event_log=event_log,
            image_publisher=image_publisher,
            event_bus=event_bus,
            control_mode_manager=control_mode_manager,
        )
        raw_pc = os.environ.get("HORUS_CUSTOM_PROMPT_CLASSIC", "").strip()
        raw_pr = (
            os.environ.get("HORUS_CUSTOM_PROMPT_AUTONOMY")
            or os.environ.get("HORUS_CUSTOM_PROMPT_ROBOTICS")
            or ""
        ).strip()
        if hasattr(mcp, "_tool_ctx"):
            mcp._tool_ctx.custom_system_prompt_classic = raw_pc or None
            mcp._tool_ctx.custom_system_prompt_autonomy = raw_pr or None
        app = create_application(mcp, token)
        uvicorn.run(
            app,
            host=config.server.host,
            port=config.server.port,
            log_level="info",
            log_config=None,
            access_log=False,
        )
    finally:
        if "control_mode_manager" in locals() and control_mode_manager is not None:
            control_mode_manager.close()
        if live_publisher is not None:
            live_publisher.close()
        if image_publisher is not None:
            image_publisher.close()
        if executor is not None:
            executor.close()
        if perception is not None:
            perception.close()
        if gimbal is not None:
            gimbal.close()
        flight.close()


if __name__ == "__main__":
    main()
