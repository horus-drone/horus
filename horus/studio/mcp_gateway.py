"""Persistent Studio MCP HTTP gateway (`http://127.0.0.1:8000/mcp`).

Keeps external AI agents (Claude Code, Codex CLI, OMP/Pi, Cursor, generic HTTP/SSE MCP clients)
connected continuously across HORUS Studio idle state and simulation/hardware restarts without
requiring the user to refresh or re-register HORUS MCP.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from functools import update_wrapper
import hmac
import inspect
import json
import logging
from typing import Any, Callable, Mapping
from uuid import uuid4

import httpx
import uvicorn

from horus.config import HorusConfig
from horus.mcp_server.roles import (
    AUTONOMY_TOOLS,
    CLASSIC_ONLY_TOOLS,
    MAIN_ROLE,
    RolePolicy,
    may_call,
)
from horus.studio.settings import StudioSettingsStore
from horus.worlds.base import DEFAULT_MCP_PORT

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class _GatewaySession:
    gw_sid: str
    init_params: dict[str, Any] = field(default_factory=dict)
    protocol_version: str = "2025-03-26"
    client_headers: dict[str, str] = field(default_factory=dict)
    upstream_url: str | None = None
    upstream_sid: str | None = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    sse_queues: set[asyncio.Queue[str | None]] = field(default_factory=set)


async def _build_idle_tools(
    control_system: str,
    link_loss_rth_delay_s: float,
) -> list[dict[str, Any]]:
    """Build exact MCP tool schemas offline for idle `tools/list` when no board is running."""
    from mcp.server.fastmcp import FastMCP

    from horus.mcp_server import autonomy as autonomy_tools
    from horus.mcp_server import flight as flight_tools
    from horus.mcp_server import maps, perception as perception_tools, scene, tasks

    mcp = FastMCP("HORUS")

    def _register_fn(fn: Callable[..., Any], **opts: Any) -> None:
        async def _stub(*_args: Any, **_kwargs: Any) -> str:
            return "{}"

        update_wrapper(_stub, fn)
        sig = inspect.signature(fn, eval_str=True)
        ctx_param, *params = sig.parameters
        _stub.__signature__ = sig.replace(parameters=[sig.parameters[p] for p in params])  # type: ignore[attr-defined]
        _stub.__annotations__ = {k: v for k, v in fn.__annotations__.items() if k != ctx_param}
        # Match the live board (horus.mcp_server.context.ToolContext.tool): JSON tools deliver
        # one text envelope instead of FastMCP's {"result": "<json>"} structured wrapping.
        opts.setdefault("structured_output", False)
        mcp.tool(**opts)(_stub)

    for fn in (
        flight_tools.get_state,
        flight_tools.get_map,
        flight_tools.get_link_status,
        flight_tools.take_off,
        flight_tools.goto,
        flight_tools.move,
        flight_tools.turn,
        flight_tools.look,
        flight_tools.set_camera_owner,
        flight_tools.hold,
        flight_tools.rth,
        flight_tools.land,
        flight_tools.operator_emergency,
        flight_tools.operator_release,
        flight_tools.operator_command,
        maps.find_place,
        maps.get_area_map,
        maps.mark_place,
        maps.plan_route,
        maps.get_map_index,
        maps.get_map_tile,
        maps.get_live_map,
        tasks.get_task_status,
        tasks.wait_for_task,
        tasks.wait_events,
        tasks.wait_for_event,
        tasks.cancel,
        perception_tools.point,
        perception_tools.set_vocabulary,
        perception_tools.set_mode,
        scene.get_candidate_motion,
        scene.watch_region,
        scene.list_region_watches,
        scene.remove_region_watch,
        autonomy_tools.set_environment_mode,
        autonomy_tools.stop_and_hover,
        autonomy_tools.clear_target_lock,
        autonomy_tools.get_drone_state,
    ):
        _register_fn(fn)

    for fn in (
        perception_tools.get_frame,
        perception_tools.get_raw_frame,
        perception_tools.list_candidates,
        autonomy_tools.look_around,
        autonomy_tools.lock_target,
        autonomy_tools.locate_and_lock,
        autonomy_tools.approach_target,
        autonomy_tools.follow_target,
        autonomy_tools.orbit_target,
        autonomy_tools.scan_candidates,
        autonomy_tools.yaw_and_scan,
        autonomy_tools.capture_snapshot,
    ):
        _register_fn(fn)

    policy = RolePolicy()
    cs = "autonomy" if control_system == "autonomy" else "classic"
    result: list[dict[str, Any]] = []
    for tool in await mcp.list_tools():
        if not may_call(MAIN_ROLE, tool.name, policy):
            continue
        if cs == "classic" and tool.name in AUTONOMY_TOOLS:
            continue
        if cs == "autonomy" and tool.name in CLASSIC_ONLY_TOOLS:
            continue
        result.append(tool.model_dump(by_alias=True, mode="json", exclude_none=True))
    _ = link_loss_rth_delay_s
    return result


def _parse_upstream_json(resp: httpx.Response) -> dict[str, Any] | list[Any] | None:
    ct = resp.headers.get("content-type", "").lower()
    if ct.startswith("text/event-stream"):
        for line in resp.text.splitlines():
            if line.startswith("data:"):
                raw = line[5:].strip()
                if raw:
                    return json.loads(raw)
        return None
    if not resp.content:
        return None
    return resp.json()


class StudioMcpGateway:
    """Long-lived HTTP/SSE MCP proxy owned by HORUS Studio."""

    def __init__(
        self,
        *,
        settings_store: StudioSettingsStore,
        host: str = "127.0.0.1",
        port: int = DEFAULT_MCP_PORT,
    ) -> None:
        self._settings_store = settings_store
        self.host = str(host)
        self.port = int(port)
        self._bound_port: int | None = None

        self._backend_url: str | None = None
        self._backend_token: str | None = None
        self._sessions: dict[str, _GatewaySession] = {}
        self._cached_tools_by_mode: dict[str, list[dict[str, Any]]] = {}
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(120.0, connect=5.0),
            trust_env=False,
        )
        self._server: uvicorn.Server | None = None
        self._serve_task: asyncio.Task[None] | None = None
        self._closing = False

    @property
    def running(self) -> bool:
        return self._server is not None and self._serve_task is not None and not self._serve_task.done()

    @property
    def bound_port(self) -> int | None:
        return self._bound_port

    @property
    def public_url(self) -> str:
        port = self._bound_port if self._bound_port is not None else self.port
        return f"http://{self.host}:{port}/mcp"

    @property
    def has_backend(self) -> bool:
        return bool(self._backend_url and self._backend_token)

    async def start(self) -> bool:
        """Start the persistent Studio MCP gateway server; returns False if port is busy."""
        if self.running:
            return True
        self._closing = False
        async def _app(scope: dict[str, Any], receive: Any, send: Any) -> None:
            await self._asgi_app(scope, receive, send)

        config = uvicorn.Config(
            _app,
            host=self.host,
            port=self.port,
            interface="asgi3",
            log_level="warning",
            log_config=None,
            access_log=False,
        )
        server = uvicorn.Server(config)
        self._server = server
        self._serve_task = asyncio.create_task(server.serve(), name="horus-studio-mcp-gateway")
        while not server.started:
            if self._serve_task.done():
                exc = self._serve_task.exception()
                logger.warning(
                    "Studio MCP gateway could not bind %s:%d (%s); external MCP clients will use direct session ports.",
                    self.host,
                    self.port,
                    exc or "startup exited",
                )
                self._server = None
                self._serve_task = None
                self._bound_port = None
                return False
            await asyncio.sleep(0.02)

        actual_port = self.port
        if server.servers:
            for srv in server.servers:
                if srv.sockets:
                    try:
                        actual_port = int(srv.sockets[0].getsockname()[1])
                        break
                    except Exception:
                        pass
        self._bound_port = actual_port
        logger.info("Persistent Studio MCP gateway listening on http://%s:%d/mcp", self.host, actual_port)
        return True

    async def close(self) -> None:
        """Stop the persistent MCP gateway cleanly when Studio shuts down."""
        self._closing = True
        self._backend_url = None
        self._backend_token = None
        for sess in tuple(self._sessions.values()):
            for q in tuple(sess.sse_queues):
                try:
                    q.put_nowait(None)
                except asyncio.QueueFull:
                    pass
        if self._server is not None:
            self._server.should_exit = True
        if self._serve_task is not None:
            try:
                await asyncio.wait_for(self._serve_task, timeout=4.0)
            except (asyncio.TimeoutError, asyncio.CancelledError):
                self._serve_task.cancel()
                await asyncio.gather(self._serve_task, return_exceptions=True)
            except Exception:
                pass
        self._server = None
        self._serve_task = None
        self._bound_port = None
        self._sessions.clear()
        await self._client.aclose()

    async def set_backend(self, url: str, token: str) -> None:
        """Bind a newly started Drone board backend while keeping all client sessions alive."""
        self._backend_url = url.rstrip("/")
        self._backend_token = token
        for sess in self._sessions.values():
            sess.upstream_sid = None
            sess.upstream_url = None
        await self.notify_tools_changed()

    async def clear_backend(self) -> None:
        """Detach the current Drone board backend while keeping client sessions & SSE alive."""
        self._backend_url = None
        self._backend_token = None
        for sess in self._sessions.values():
            sess.upstream_sid = None
            sess.upstream_url = None
        await self.notify_tools_changed()

    async def notify_tools_changed(self) -> None:
        """Notify connected MCP clients on open GET SSE streams that tool/session state updated."""
        msg = json.dumps(
            {"jsonrpc": "2.0", "method": "notifications/tools/list_changed"},
            separators=(",", ":"),
        )
        frame = f"event: message\ndata: {msg}\n\n"
        for sess in tuple(self._sessions.values()):
            for q in tuple(sess.sse_queues):
                try:
                    q.put_nowait(frame)
                except asyncio.QueueFull:
                    pass

    def _authorized(self, headers: Mapping[bytes, bytes]) -> bool:
        supplied = headers.get(b"authorization", b"")
        candidates: list[str] = []
        tok = self._settings_store.peek_mcp_token() or self._settings_store.get_or_create_mcp_token()
        if tok:
            candidates.append(tok)
        if self._backend_token and self._backend_token not in candidates:
            candidates.append(self._backend_token)
        matched = False
        for candidate in candidates:
            expected = f"Bearer {candidate}".encode("utf-8")
            if hmac.compare_digest(supplied, expected):
                matched = True
        return matched

    @staticmethod
    async def _send_json(
        send: Any,
        status: int,
        payload: Any,
        *,
        headers: list[tuple[bytes, bytes]] | None = None,
    ) -> None:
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

    @staticmethod
    async def _read_body(receive: Any) -> bytes:
        chunks: list[bytes] = []
        while True:
            msg = await receive()
            mtype = msg.get("type")
            if mtype == "http.request":
                part = msg.get("body", b"")
                if part:
                    chunks.append(part)
                if not msg.get("more_body", False):
                    return b"".join(chunks)
            elif mtype == "http.disconnect":
                return b"".join(chunks)

    def _extract_client_headers(self, headers: Mapping[bytes, bytes]) -> dict[str, str]:
        out: dict[str, str] = {}
        for key in (b"user-agent", b"x-horus-client"):
            val = headers.get(key, b"").decode("latin-1", errors="replace").strip()
            if val:
                out[key.decode("ascii")] = val
        return out

    def _get_or_create_session(
        self,
        gw_sid: str | None,
        client_headers: Mapping[str, str] | None = None,
    ) -> _GatewaySession:
        sid = gw_sid.strip() if gw_sid and gw_sid.strip() else uuid4().hex
        sess = self._sessions.get(sid)
        if sess is None:
            sess = _GatewaySession(gw_sid=sid, client_headers=dict(client_headers or {}))
            self._sessions[sid] = sess
        elif client_headers:
            sess.client_headers.update(client_headers)
        return sess

    async def _ensure_upstream_session(
        self,
        sess: _GatewaySession,
        backend_url: str,
        backend_token: str,
    ) -> str | None:
        if sess.upstream_url == backend_url and sess.upstream_sid:
            return sess.upstream_sid
        sess.upstream_sid = None
        sess.upstream_url = backend_url
        init_params = sess.init_params or {
            "protocolVersion": sess.protocol_version or "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "horus-gateway-proxy", "version": "1.0"},
        }
        headers = {
            "Authorization": f"Bearer {backend_token}",
            "Accept": "application/json, text/event-stream",
            "Content-Type": "application/json",
            **sess.client_headers,
        }
        init_payload = {
            "jsonrpc": "2.0",
            "id": f"gw-init-{uuid4().hex[:8]}",
            "method": "initialize",
            "params": init_params,
        }
        resp = await self._client.post(backend_url, headers=headers, json=init_payload)
        resp.raise_for_status()
        upstream_sid = resp.headers.get("mcp-session-id")
        if not upstream_sid:
            raise RuntimeError("Upstream Drone board did not return mcp-session-id on initialize")
        notif_headers = {**headers, "Mcp-Session-Id": upstream_sid}
        await self._client.post(
            backend_url,
            headers=notif_headers,
            json={"jsonrpc": "2.0", "method": "notifications/initialized"},
        )
        sess.upstream_sid = upstream_sid
        return upstream_sid

    async def _forward_to_backend(
        self,
        sess: _GatewaySession,
        payload: dict[str, Any],
    ) -> tuple[int, Any] | None:
        for _attempt in range(2):
            backend_url = self._backend_url
            backend_token = self._backend_token
            if not backend_url or not backend_token:
                return None
            async with sess.lock:
                if not self._backend_url or not self._backend_token:
                    return None
                try:
                    up_sid = await self._ensure_upstream_session(sess, backend_url, backend_token)
                except Exception as exc:
                    logger.debug("Gateway upstream init failed: %s", exc)
                    sess.upstream_sid = None
                    sess.upstream_url = None
                    continue
                if not up_sid:
                    continue
                headers = {
                    "Authorization": f"Bearer {backend_token}",
                    "Accept": "application/json, text/event-stream",
                    "Content-Type": "application/json",
                    "Mcp-Session-Id": up_sid,
                    **sess.client_headers,
                }
                try:
                    resp = await self._client.post(backend_url, headers=headers, json=payload)
                except Exception as exc:
                    logger.debug("Gateway upstream request error: %s", exc)
                    sess.upstream_sid = None
                    continue
                if resp.status_code in {400, 404}:
                    sess.upstream_sid = None
                    continue
                if resp.status_code == 202:
                    return (202, None)
                if resp.status_code >= 500:
                    sess.upstream_sid = None
                    continue
                parsed = _parse_upstream_json(resp)
                if (
                    payload.get("method") == "tools/list"
                    and isinstance(parsed, dict)
                    and isinstance(parsed.get("result"), dict)
                    and isinstance(parsed["result"].get("tools"), list)
                ):
                    cs = self._settings_store.load_settings().control_system
                    self._cached_tools_by_mode[cs] = list(parsed["result"]["tools"])
                return (resp.status_code, parsed)
        return None

    async def _idle_response(self, sess: _GatewaySession, payload: dict[str, Any]) -> tuple[int, Any]:
        method = str(payload.get("method") or "")
        req_id = payload.get("id")
        if req_id is None:
            return (202, None)

        if method == "initialize":
            from horus.mcp_server.guidance import mcp_server_instructions

            params = payload.get("params")
            if isinstance(params, dict):
                sess.init_params = dict(params)
                if params.get("protocolVersion"):
                    sess.protocol_version = str(params["protocolVersion"])
            st = self._settings_store.load_settings()
            return (
                200,
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": sess.protocol_version,
                        "capabilities": {
                            "experimental": {},
                            "prompts": {"listChanged": False},
                            "resources": {"subscribe": False, "listChanged": False},
                            "tools": {"listChanged": True},
                        },
                        "serverInfo": {"name": "HORUS", "version": "studio-gateway"},
                        "instructions": mcp_server_instructions(
                            st.control_system, st.link_loss_rth_delay_s
                        ),
                    },
                },
            )

        if method == "ping":
            return (200, {"jsonrpc": "2.0", "id": req_id, "result": {}})

        if method == "tools/list":
            st = self._settings_store.load_settings()
            cs = "autonomy" if st.control_system == "autonomy" else "classic"
            tools = self._cached_tools_by_mode.get(cs)
            if tools is None:
                tools = await _build_idle_tools(cs, st.link_loss_rth_delay_s)
                self._cached_tools_by_mode[cs] = tools
            return (200, {"jsonrpc": "2.0", "id": req_id, "result": {"tools": tools}})

        if method == "tools/call":
            return (
                200,
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps(
                                    {
                                        "status": "no_active_session",
                                        "message": (
                                            "No drone session is currently running in HORUS Studio. "
                                            "Start a simulation or hardware session in HORUS Studio and retry."
                                        ),
                                    },
                                    separators=(",", ":"),
                                ),
                            }
                        ],
                        "isError": True,
                    },
                },
            )

        if method == "prompts/list":
            return (
                200,
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "prompts": [
                            {
                                "name": "horus_flight_guide",
                                "description": "One-page control contract: find recipe, coordinates, tool map and status handling.",
                                "arguments": [],
                            },
                            {
                                "name": "horus_commander",
                                "description": "Safety and observation-handling instructions for an external HORUS commander.",
                                "arguments": [{"name": "crew", "required": False}],
                            },
                        ]
                    },
                },
            )

        if method == "prompts/get":
            from horus.mcp_server.guidance import (
                autonomy_commander_guidance,
                commander_guidance,
                flight_guide,
            )

            st = self._settings_store.load_settings()
            params = payload.get("params")
            wanted = str(params.get("name") or "") if isinstance(params, dict) else ""
            if wanted == "horus_flight_guide":
                text = flight_guide()
            elif st.control_system == "autonomy":
                text = (
                    st.custom_system_prompt_autonomy.strip()
                    if isinstance(st.custom_system_prompt_autonomy, str) and st.custom_system_prompt_autonomy.strip()
                    else autonomy_commander_guidance(st.link_loss_rth_delay_s)
                )
            else:
                text = (
                    st.custom_system_prompt_classic.strip()
                    if isinstance(st.custom_system_prompt_classic, str) and st.custom_system_prompt_classic.strip()
                    else commander_guidance(st.link_loss_rth_delay_s)
                )
            return (
                200,
                {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "description": "HORUS commander instructions",
                        "messages": [
                            {"role": "user", "content": {"type": "text", "text": text}}
                        ],
                    },
                },
            )

        if method in {"resources/list", "resources/templates/list"}:
            key = "resources" if method == "resources/list" else "resourceTemplates"
            return (200, {"jsonrpc": "2.0", "id": req_id, "result": {key: []}})

        return (
            200,
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {
                    "code": -32002,
                    "message": "No drone session is currently running in HORUS Studio.",
                },
            },
        )

    async def _handle_post_mcp(
        self,
        headers: Mapping[bytes, bytes],
        receive: Any,
        send: Any,
    ) -> None:
        raw = await self._read_body(receive)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except Exception as exc:
            await self._send_json(
                send,
                400,
                {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Parse error: {exc}"}},
            )
            return

        if not isinstance(payload, dict):
            await self._send_json(
                send,
                400,
                {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Expected JSON-RPC object"}},
            )
            return

        client_headers = self._extract_client_headers(headers)
        raw_sid = headers.get(b"mcp-session-id", b"").decode("latin-1", errors="replace").strip() or None
        method = str(payload.get("method") or "")

        if method == "initialize":
            sess = self._get_or_create_session(None, client_headers=client_headers)
            params = payload.get("params")
            if isinstance(params, dict):
                sess.init_params = dict(params)
                if params.get("protocolVersion"):
                    sess.protocol_version = str(params["protocolVersion"])
        else:
            sess = self._get_or_create_session(raw_sid, client_headers=client_headers)

        sid_headers = [(b"mcp-session-id", sess.gw_sid.encode("ascii"))]

        # Notifications do not wait on a JSON-RPC result
        if "id" not in payload or payload.get("id") is None:
            if self.has_backend and method != "notifications/initialized":
                await self._forward_to_backend(sess, payload)
            await send({"type": "http.response.start", "status": 202, "headers": sid_headers})
            await send({"type": "http.response.body", "body": b""})
            return

        if method == "ping":
            await self._send_json(
                send,
                200,
                {"jsonrpc": "2.0", "id": payload.get("id"), "result": {}},
                headers=sid_headers,
            )
            return

        if self.has_backend:
            forwarded = await self._forward_to_backend(sess, payload)
            if forwarded is not None:
                status_code, body = forwarded
                if status_code == 202 or body is None:
                    await send({"type": "http.response.start", "status": 202, "headers": sid_headers})
                    await send({"type": "http.response.body", "body": b""})
                else:
                    await self._send_json(send, status_code, body, headers=sid_headers)
                return

        status_code, idle_body = await self._idle_response(sess, payload)
        if status_code == 202 or idle_body is None:
            await send({"type": "http.response.start", "status": 202, "headers": sid_headers})
            await send({"type": "http.response.body", "body": b""})
        else:
            await self._send_json(send, status_code, idle_body, headers=sid_headers)

    async def _handle_get_mcp(
        self,
        headers: Mapping[bytes, bytes],
        receive: Any,
        send: Any,
    ) -> None:
        raw_sid = headers.get(b"mcp-session-id", b"").decode("latin-1", errors="replace").strip() or None
        sess = self._get_or_create_session(raw_sid, client_headers=self._extract_client_headers(headers))
        queue: asyncio.Queue[str | None] = asyncio.Queue(maxsize=64)
        sess.sse_queues.add(queue)
        resp_headers = [
            (b"content-type", b"text/event-stream"),
            (b"cache-control", b"no-cache"),
            (b"mcp-session-id", sess.gw_sid.encode("ascii")),
        ]
        await send({"type": "http.response.start", "status": 200, "headers": resp_headers})
        await send({"type": "http.response.body", "body": b": connected\n\n", "more_body": True})

        async def _watch_disconnect() -> None:
            while not self._closing:
                msg = await receive()
                if msg.get("type") == "http.disconnect":
                    return

        disc_task = asyncio.create_task(_watch_disconnect())
        try:
            while not self._closing and not disc_task.done():
                get_task = asyncio.create_task(queue.get())
                done, _ = await asyncio.wait(
                    {get_task, disc_task},
                    timeout=15.0,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if disc_task in done or self._closing:
                    if not get_task.done():
                        get_task.cancel()
                        await asyncio.gather(get_task, return_exceptions=True)
                    break
                if not done:
                    get_task.cancel()
                    await asyncio.gather(get_task, return_exceptions=True)
                    await send({"type": "http.response.body", "body": b": keepalive\n\n", "more_body": True})
                    continue
                item = get_task.result()
                if item is None:
                    break
                await send({"type": "http.response.body", "body": item.encode("utf-8"), "more_body": True})
        except (OSError, asyncio.CancelledError):
            pass
        finally:
            sess.sse_queues.discard(queue)
            if not disc_task.done():
                disc_task.cancel()
                await asyncio.gather(disc_task, return_exceptions=True)
            try:
                await send({"type": "http.response.body", "body": b"", "more_body": False})
            except Exception:
                pass

    async def _handle_delete_mcp(self, headers: Mapping[bytes, bytes], send: Any) -> None:
        raw_sid = headers.get(b"mcp-session-id", b"").decode("latin-1", errors="replace").strip()
        if raw_sid:
            sess = self._sessions.pop(raw_sid, None)
            if sess is not None:
                for q in tuple(sess.sse_queues):
                    try:
                        q.put_nowait(None)
                    except asyncio.QueueFull:
                        pass
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b""})

    async def _proxy_backend_admin(self, path: str, method: str, receive: Any, send: Any) -> None:
        backend_url = self._backend_url
        backend_token = self._backend_token
        if not backend_url or not backend_token:
            await self._send_json(send, 503, {"error": "no active drone session"})
            return
        base = backend_url[:-4] if backend_url.endswith("/mcp") else backend_url.rstrip("/")
        target_url = base + path
        headers = {"Authorization": f"Bearer {backend_token}"}
        try:
            if method == "GET":
                resp = await self._client.get(target_url, headers=headers)
            else:
                body = await self._read_body(receive)
                resp = await self._client.post(
                    target_url,
                    headers={**headers, "Content-Type": "application/json"},
                    content=body,
                )
            await send(
                {
                    "type": "http.response.start",
                    "status": resp.status_code,
                    "headers": [
                        (b"content-type", b"application/json"),
                        (b"content-length", str(len(resp.content)).encode("ascii")),
                    ],
                }
            )
            await send({"type": "http.response.body", "body": resp.content})
        except Exception as exc:
            await self._send_json(send, 502, {"error": f"backend unreachable: {exc}"})

    async def _asgi_app(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            return
        headers = {k.lower(): v for k, v in scope.get("headers", [])}
        if not self._authorized(headers):
            await self._send_json(
                send,
                401,
                {"error": "unauthorized"},
                headers=[(b"www-authenticate", b"Bearer")],
            )
            return

        path = str(scope.get("path") or "")
        method = str(scope.get("method") or "GET").upper()
        if path in {"/horus/settings", "/horus/autonomy"} and method in {"GET", "POST"}:
            await self._proxy_backend_admin(path, method, receive, send)
            return
        if path != "/mcp":
            await self._send_json(send, 404, {"error": "not found"})
            return
        if method == "POST":
            await self._handle_post_mcp(headers, receive, send)
        elif method == "GET":
            await self._handle_get_mcp(headers, receive, send)
        elif method == "DELETE":
            await self._handle_delete_mcp(headers, send)
        else:
            await self._send_json(send, 405, {"error": "method not allowed"})


__all__ = ["StudioMcpGateway"]
