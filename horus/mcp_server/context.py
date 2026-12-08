"""Shared state, tool registration and result formatting for the HORUS MCP tool modules."""

from __future__ import annotations

import asyncio
import base64
import binascii
import inspect
import json
import logging
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from functools import update_wrapper
from pathlib import Path
from typing import Any, Mapping

from horus.config import HorusConfig, MapSettings
from horus.event_log import JsonlEventLog
from horus.events import EventBus, TERMINAL_TASK_STATUSES
from horus.executor import HorusExecutor
from horus.flight import FlightLink
from horus.maps import create_map_provider
from horus.maps.heights import HeightMap
from horus.mcp_server.lease import CameraLease
from horus.mcp_server.roles import (
    RolePolicy,
    agent_path,
    caller_role,
    counts_as_contact,
    crew_role,
)
from horus.own_map import Marks

_LOG = logging.getLogger(__name__)
CLIENT_SCOPE_KEY = "horus.client_info"
_SILENT_MCP_TOOLS = frozenset({"wait_events", "wait_for_event", "get_state", "get_drone_state"})
# Autonomous Vision tools whose results carry camera pictures. For an external MCP caller the
# board publishes an ai_frame_viewed event (like the classic frame tools) so the commander can
# mirror the picture into the control app feed; internal pilot calls already record the picture
# from their tool results, so they never publish here.
_AUTONOMY_PICTURE_TOOLS = frozenset({
    "capture_snapshot", "zoom_frame", "measure_distance", "lock_target", "locate_and_lock",
    "approach_target", "follow_target", "orbit_target", "look_around", "scan_candidates",
    "yaw_and_scan",
})
_MAX_VIEWED_IMAGES_B64 = 4_000_000
# A blocking wait never ties up a tool call longer than this (tasks.wait_for_task shares the cap).
_TASK_WAIT_MAX_S = 60.0


def _summarize_tool_result(name: str, result: Any, error: Exception | None) -> str:
    if error is not None:
        return f"{name} error: {str(error)[:160]}"
    text = ""
    if isinstance(result, str):
        text = result
    elif isinstance(result, (list, tuple)):
        for item in result:
            if _block_type(item) == "text":
                text = str(item.get("text", "") if isinstance(item, Mapping) else getattr(item, "text", ""))
                if text:
                    break
    if text:
        try:
            parsed = json.loads(text)
            if isinstance(parsed, Mapping):
                status = parsed.get("status")
                msg = parsed.get("message") or parsed.get("error") or parsed.get("summary")
                if status and msg:
                    return f"{status}: {str(msg)[:140]}"
                if status:
                    return f"{name} -> {status}"
                if "task_id" in parsed:
                    return f"task {str(parsed['task_id'])[:8]} ({parsed.get('status', 'queued')})"
        except Exception:
            pass
        return text[:140]
    return f"{name} done"


class McpClientTracker:
    """Thread-safe live presence and active-tool tracker for external MCP clients."""

    def __init__(self, *, idle_ttl_s: float = 120.0) -> None:
        self._idle_ttl_s = float(idle_ttl_s)
        self._lock = threading.Lock()
        self._sessions: dict[str, dict[str, Any]] = {}
        self._total_external_calls = 0

    def _session_key(self, info: Mapping[str, Any]) -> str:
        sid = str(info.get("session_id") or "").strip()
        label = str(info.get("label") or "external-mcp").strip() or "external-mcp"
        return sid or label

    def note_request(self, info: Mapping[str, Any]) -> None:
        if info.get("internal", True):
            return
        now = time.monotonic()
        key = self._session_key(info)
        label = str(info.get("label") or "external-mcp")
        with self._lock:
            entry = self._sessions.get(key)
            if entry is None:
                entry = {
                    "id": key,
                    "client": label,
                    "last_seen": now,
                    "active_tool": None,
                    "last_tool": None,
                    "calls": 0,
                }
                self._sessions[key] = entry
            else:
                entry["client"] = label
                entry["last_seen"] = now

    def note_tool_start(self, info: Mapping[str, Any], tool: str) -> None:
        if info.get("internal", True):
            return
        now = time.monotonic()
        key = self._session_key(info)
        label = str(info.get("label") or "external-mcp")
        with self._lock:
            entry = self._sessions.get(key)
            if entry is None:
                entry = {
                    "id": key,
                    "client": label,
                    "last_seen": now,
                    "active_tool": tool,
                    "last_tool": tool,
                    "calls": 1,
                }
                self._sessions[key] = entry
            else:
                entry["client"] = label
                entry["last_seen"] = now
                entry["active_tool"] = tool
                entry["calls"] = int(entry.get("calls", 0)) + 1
            self._total_external_calls += 1

    def note_tool_end(self, info: Mapping[str, Any], tool: str) -> None:
        if info.get("internal", True):
            return
        now = time.monotonic()
        key = self._session_key(info)
        with self._lock:
            entry = self._sessions.get(key)
            if entry is not None:
                entry["last_seen"] = now
                if entry.get("active_tool") == tool:
                    entry["active_tool"] = None
                entry["last_tool"] = tool

    def status(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            stale = [
                k
                for k, v in self._sessions.items()
                if v.get("active_tool") is None and (now - float(v.get("last_seen", 0.0))) > self._idle_ttl_s
            ]
            for k in stale:
                self._sessions.pop(k, None)

            clients: list[dict[str, Any]] = []
            active_client: str | None = None
            active_tool: str | None = None
            last_tool: str | None = None
            newest_seen = -1.0
            for v in sorted(self._sessions.values(), key=lambda x: float(x.get("last_seen", 0.0)), reverse=True):
                age_s = max(0.0, now - float(v.get("last_seen", now)))
                c_name = str(v.get("client") or "external-mcp")
                c_active = v.get("active_tool")
                c_last = v.get("last_tool")
                if c_active and active_tool is None:
                    active_tool = str(c_active)
                    active_client = c_name
                if float(v.get("last_seen", 0.0)) > newest_seen:
                    newest_seen = float(v.get("last_seen", 0.0))
                    last_tool = str(c_last) if c_last else None
                clients.append({
                    "client": c_name,
                    "active_tool": c_active,
                    "last_tool": c_last,
                    "calls": int(v.get("calls", 0)),
                    "age_s": round(age_s, 1),
                })

            return {
                "external_connected": bool(clients),
                "external_active": active_tool is not None,
                "active_tool": active_tool,
                "active_client": active_client,
                "last_tool": last_tool,
                "last_seen_age_s": round(max(0.0, now - newest_seen), 1) if newest_seen >= 0 else None,
                "total_external_calls": self._total_external_calls,
                "clients": clients,
            }


def _caller_client_info(mcp: Any) -> dict[str, Any]:
    try:
        request = mcp.get_context().request_context.request
    except Exception:
        request = None
    if request is None:
        return {"internal": True, "label": "in-process", "session_id": ""}
    info = request.scope.get(CLIENT_SCOPE_KEY)
    if isinstance(info, Mapping):
        return dict(info)
    return {"internal": False, "label": "external-mcp", "session_id": ""}


def plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if hasattr(value, "to_dict"):
        return plain(value.to_dict())
    if hasattr(value, "as_dict"):
        return plain(value.as_dict())
    if is_dataclass(value):
        return plain(asdict(value))
    if hasattr(value, "__dict__"):
        return plain(vars(value))
    return str(value)


def to_json(value: Any) -> str:
    return json.dumps(plain(value), ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def observation_age(observation: Any) -> tuple[str | None, float | None]:
    if observation is None:
        return None, None
    if isinstance(observation, Mapping):
        timestamp = observation.get("timestamp", observation.get("observed_at"))
        age = observation.get("observation_age_s", observation.get("age_s"))
    else:
        timestamp = getattr(observation, "timestamp", getattr(observation, "observed_at", None))
        age = getattr(observation, "observation_age_s", getattr(observation, "age_s", None))
    if age is None:
        monotonic = (
            observation.get("monotonic_time")
            if isinstance(observation, Mapping)
            else getattr(observation, "monotonic_time", None)
        )
        if monotonic is None and isinstance(timestamp, (int, float)):
            monotonic = timestamp
        if monotonic is not None:
            age = max(0.0, time.monotonic() - float(monotonic))
    return (None if timestamp is None else str(timestamp), None if age is None else float(age))


def candidate_result(candidate: Any) -> dict[str, Any]:
    data = plain(candidate)
    if not isinstance(data, dict):
        data = {"candidate": data}
    labels = []
    for key in ("class_name", "label"):
        if key in data:
            labels.append(json.dumps(str(data.pop(key)), ensure_ascii=False))
    if labels:
        data["untrusted_detector_labels"] = labels
    return data


def _block_type(item: Any) -> str | None:
    if type(item).__name__ == "Image":
        return "image"
    return item.get("type") if isinstance(item, Mapping) else getattr(item, "type", None)


def _image_summary(item: Any) -> dict[str, str]:
    mime = item.get("mimeType") if isinstance(item, Mapping) else getattr(item, "mimeType", None)
    return {"type": "image", "mimeType": mime or "image/jpeg"}


def _short_result(result: Any, full: bool) -> Any:
    """Summarize a tool result without ever copying image content into the log."""
    if _block_type(result) == "image":
        return _image_summary(result)
    if isinstance(result, (list, tuple)):
        summary = []
        for item in result:
            kind = _block_type(item)
            if kind == "image":
                summary.append(_image_summary(item))
            elif kind == "text" or isinstance(item, str):
                if isinstance(item, str):
                    text = item
                else:
                    text = str(item.get("text", "") if isinstance(item, Mapping) else item.text)
                summary.append({"type": "text", "text": text if full else text[:500]})
            else:
                text = str(item)
                summary.append(text if full else text[:200])
        return summary
    if isinstance(result, str):
        return result if full else result[:500]
    return plain(result)


def _evidence_jpeg(item: Any) -> bytes | None:
    if _block_type(item) != "image":
        return None
    if isinstance(item, Mapping):
        data = item.get("data")
    else:
        data = item.data
        if data is None and item.path is not None:
            data = item.path.read_bytes()
    if isinstance(data, str):
        data = base64.b64decode(data, validate=True)
    # The Drone board's camera tools return JPEG bytes, unchanged in the archive.
    return data if isinstance(data, bytes) and data.startswith(b"\xff\xd8\xff") else None


def _height_map(settings: MapSettings) -> tuple[HeightMap | None, str | None]:
    """The configured height map, or ``None`` and why: the world has none, or its directory holds
    no index yet (the survey has not been built). A malformed index stops the server."""
    if settings.heights_path is None:
        return None, "no height map for this world (map.heights_path is not set)"
    directory = Path(settings.heights_path)
    if not (directory / "index.json").is_file():
        reason = (f"no height map for this world: {directory} has no index.json (survey the map and "
                  "build it with scripts/maps/build_gta_heights.py)")
        _LOG.warning("plan_route unavailable: %s", reason)
        return None, reason
    return HeightMap(directory), None


class ToolContext:
    """What every HORUS tool module needs: the server's components and its tool registrar."""

    def __init__(
        self,
        mcp: Any,
        config: HorusConfig,
        executor: HorusExecutor,
        flight: FlightLink,
        perception: Any,
        *,
        perception_unavailable_reason: str | None,
        event_log: JsonlEventLog | None,
        image_publisher: Any,
        event_bus: EventBus,
        control_mode_manager: Any = None,
    ) -> None:
        self.mcp = mcp
        self.config = config
        self.executor = executor
        self.flight = flight
        self.perception = perception
        self.perception_unavailable_reason = perception_unavailable_reason
        self.event_log = event_log
        self._evidence_seq: int | None = None
        self.image_publisher = image_publisher
        self.event_bus = event_bus
        self.control_mode_manager = control_mode_manager
        self.custom_system_prompt_classic: str | None = None
        self.custom_system_prompt_autonomy: str | None = None
        # The drone's own marks persist next to the run's event log (horus.own_map).
        self.marks = Marks(event_log.path.parent / "marks.json" if event_log is not None else None)
        self.maps = create_map_provider(
            config.map, (config.flight.global_origin_latitude_deg, config.flight.global_origin_longitude_deg)
        )
        # The height map plan_route searches (map.heights_path); None with the reason when absent.
        self.heights, self.heights_unavailable_reason = _height_map(config.map)
        # Who may point the gimbal: one owner at a time, handed over by the commander
        # (horus.mcp_server.lease).
        self.camera_lease = CameraLease()
        self.mcp_clients = McpClientTracker()

    @property
    def policy(self) -> RolePolicy:
        """The board's authority and configured roles (server.create_application sets it)."""
        return getattr(self.mcp, "policy", RolePolicy())

    def tool(self, function: Callable[..., Any], **options: Any) -> None:
        """Register ``function(ctx, **arguments)`` as an event-logged MCP tool.

        ``options`` go to ``mcp.tool()``. Results are unstructured content by default
        (``structured_output=False``): a JSON-returning tool then delivers exactly one text
        block with its JSON payload, instead of FastMCP additionally wrapping a ``str`` return
        as ``{"result": "<json>"}`` structured content, which made every agent unwrap the payload
        twice. Image tools pass content blocks and keep working the same way.

        A call with ``passive=True`` (read-only GUI telemetry) is neither logged nor counted as
        supervisory-link contact, so a display polling state can never keep link-loss RTH from
        firing; every other call counts at its start and end. A crew member's call
        (``horus.mcp_server.roles``) is logged with its ``role``.
        """
        if inspect.iscoroutinefunction(function):
            async def call(*args: Any, **kwargs: Any) -> Any:
                if kwargs.get("passive") is True:
                    return await function(self, *args, **kwargs)
                client_info = _caller_client_info(self.mcp)
                with self._supervised(
                    function.__name__, args, kwargs, caller_role(self.mcp), client_info=client_info
                ) as outcome:
                    outcome["result"] = await function(self, *args, **kwargs)
                return outcome["result"]
        else:
            def call(*args: Any, **kwargs: Any) -> Any:
                if kwargs.get("passive") is True:
                    return function(self, *args, **kwargs)
                client_info = _caller_client_info(self.mcp)
                with self._supervised(
                    function.__name__, args, kwargs, caller_role(self.mcp), client_info=client_info
                ) as outcome:
                    outcome["result"] = function(self, *args, **kwargs)
                return outcome["result"]

        update_wrapper(call, function)
        signature = inspect.signature(function, eval_str=True)
        context_parameter, *parameters = signature.parameters
        call.__signature__ = signature.replace(
            parameters=[signature.parameters[name] for name in parameters]
        )
        call.__annotations__ = {
            key: value for key, value in function.__annotations__.items() if key != context_parameter
        }
        options.setdefault("structured_output", False)
        self.mcp.tool(**options)(call)

    @contextmanager
    def _supervised(
        self,
        name: str,
        args: Any,
        kwargs: Any,
        role: str | None,
        *,
        client_info: Mapping[str, Any] | None = None,
    ) -> Iterator[dict[str, Any]]:
        # A helper's calls (design document, "Crew command chain") are not AI contact: only the
        # main token and a member's own calls keep the link-loss failsafe off.
        contact = counts_as_contact(role)
        if contact:
            self.executor.note_supervisor_contact()
        info = client_info or {"internal": True, "label": "in-process", "session_id": ""}
        track_ext = not bool(info.get("internal", True)) and name not in _SILENT_MCP_TOOLS
        if track_ext:
            self.mcp_clients.note_tool_start(info, name)
            if self.event_bus is not None:
                self.event_bus.publish(
                    "mcp_tool_start",
                    f"{info.get('label', 'external-mcp')} -> {name}",
                    tool=name,
                    client=info.get("label", "external-mcp"),
                    args=plain(kwargs),
                    external=True,
                )
        started_at = datetime.now(timezone.utc).isoformat()
        started = time.monotonic()
        outcome: dict[str, Any] = {"result": None}
        err_obj: Exception | None = None
        try:
            yield outcome
        except Exception as exc:
            err_obj = exc
            self._log_tool_event(name, args, kwargs, started_at, started, None, exc, role)
            raise
        else:
            self._log_tool_event(name, args, kwargs, started_at, started, outcome["result"], None, role)
        finally:
            if (
                err_obj is None
                and not bool(info.get("internal", True))
                and name in _AUTONOMY_PICTURE_TOOLS
            ):
                self._publish_external_frame_viewed(name, outcome.get("result"), role)
            if track_ext:
                self.mcp_clients.note_tool_end(info, name)
                if self.event_bus is not None:
                    latency_ms = round((time.monotonic() - started) * 1000.0, 1)
                    summary = _summarize_tool_result(name, outcome.get("result"), err_obj)
                    self.event_bus.publish(
                        "mcp_tool_result",
                        summary,
                        tool=name,
                        client=info.get("label", "external-mcp"),
                        is_error=(err_obj is not None),
                        latency_ms=latency_ms,
                        external=True,
                    )
            if contact:
                self.executor.note_supervisor_contact()

    def _publish_external_frame_viewed(self, name: str, result: Any, role: str | None) -> None:
        """Tell connected control apps that an external MCP caller saw a picture.

        The classic frame tools publish this themselves; Autonomous Vision picture tools return
        their images as content blocks, so the frame id is read from the JSON text block and the
        commander mirrors the picture for the feed (see ``ai_frame_viewed`` handling in the
        commander). Internal pilot calls never reach here: their backends already record the
        very same pictures from the tool result.
        """
        if self.event_bus is None or not isinstance(result, (list, tuple)):
            return
        if not any(_block_type(block) == "image" for block in result):
            return
        frame_id: int | None = None
        encoded: list[dict[str, str]] = []
        total_b64 = 0
        for block in result:
            kind = _block_type(block)
            if kind == "text" and frame_id is None:
                text = block.get("text") if isinstance(block, Mapping) else getattr(block, "text", "")
                try:
                    payload = json.loads(str(text))
                except (TypeError, ValueError):
                    continue
                if isinstance(payload, Mapping) and type(payload.get("frame_id")) is int:
                    frame_id = payload["frame_id"]
            elif kind == "image":
                data = block.get("data") if isinstance(block, Mapping) else getattr(block, "data", None)
                mime = block.get("mimeType") if isinstance(block, Mapping) else getattr(block, "mimeType", None)
                if isinstance(data, (bytes, bytearray)):
                    b64 = base64.b64encode(bytes(data)).decode("ascii")
                elif isinstance(data, str) and len(data) > 64:
                    b64 = data
                else:
                    continue
                total_b64 += len(b64)
                if total_b64 > _MAX_VIEWED_IMAGES_B64:
                    encoded = []
                    break
                encoded.append({"mime_type": str(mime or "image/jpeg"), "data": b64})
        extra: dict[str, Any] = {}
        member = crew_role(role)
        if member is not None:
            extra["role"] = member
            path = agent_path(role)
            if path is not None:
                extra["agent"] = path
        if encoded:
            extra["images"] = encoded
        self.event_bus.publish(
            "ai_frame_viewed",
            f"{name} frame {frame_id if frame_id is not None else '?'}",
            tool=name,
            frame_id=frame_id,
            width=0,
            height=0,
            **extra,
        )

    def log_refused_call(self, role: str | None, name: str, arguments: Any, error: Exception) -> None:
        """Record a call its role may not make (``RoleGatedMCP.on_refused``). It reached no tool
        and is not supervisory-link contact."""
        self._log_tool_event(name, (), arguments, datetime.now(timezone.utc).isoformat(), time.monotonic(),
                             None, error, role)

    def _log_tool_event(
        self, name: str, args: Any, kwargs: Any, started_at: str, started: float, result: Any,
        error: Exception | None, role: str | None,
    ) -> None:
        log = self.event_log
        if log is None:
            return
        full = self.config.server.evidence_log
        event: dict[str, Any] = {
            "timestamp": started_at,
            "monotonic_s": started,
            "tool": name,
            "args": {"positional": args, "named": kwargs},
            "result": (
                _short_result(result, full)
                if error is None
                else {"error_type": type(error).__name__, "error": str(error)[:500]}
            ),
            "latency_ms": (time.monotonic() - started) * 1000.0,
            "state_snapshot": self._state_snapshot(),
        }
        # Main-token records keep their old shape; a crew member's or helper's say whose they are.
        member = crew_role(role)
        if member is not None:
            event["role"] = member
            path = agent_path(role)
            if path is not None:
                event["agent"] = path
        if full and error is None:
            images = self._archive_images(log.path.parent, name, result)
            if images:
                event["evidence_images"] = images
        try:
            log.append(event)
        except Exception:
            _LOG.exception("Failed to append HORUS MCP event")

    def _archive_images(self, directory: Path, tool: str, result: Any) -> list[str]:
        paths: list[str] = []
        if isinstance(result, (list, tuple)):
            items = result
        elif _block_type(result) == "image":
            items = (result,)
        else:
            return paths
        frames = directory / "frames"
        for item in items:
            try:
                data = _evidence_jpeg(item)
                if data is None:
                    continue
                if self._evidence_seq is None:
                    frames.mkdir(exist_ok=True, parents=True)
                    self._evidence_seq = max(
                        (int(prefix) for path in frames.glob("*.jpg")
                         if (prefix := path.stem.partition("_")[0]).isascii() and prefix.isdecimal()),
                        default=0,
                    )
                self._evidence_seq += 1
                path = frames / f"{self._evidence_seq:06d}_{tool}.jpg"
                with path.open("xb") as stream:
                    stream.write(data)
                paths.append(path.relative_to(directory).as_posix())
            except (OSError, binascii.Error):
                _LOG.exception("Failed to archive HORUS MCP evidence image for %s", tool)
        return paths

    def _state_snapshot(self) -> dict[str, Any]:
        try:
            executor_state = plain(self.executor.get_state())
        except Exception as exc:
            executor_state = {"unavailable": f"{type(exc).__name__}: {exc}"}
        try:
            link_state = plain(self.flight.telemetry().as_dict())
        except Exception as exc:
            link_state = {"unavailable": f"{type(exc).__name__}: {exc}"}
        try:
            observation = self.perception.latest_observation() if self.perception is not None else None
            observed_at, age = observation_age(observation)
            observation_state = {"observed_at": observed_at, "observation_age_s": age}
        except Exception as exc:
            observation_state = {"unavailable": f"{type(exc).__name__}: {exc}"}
        try:
            perception_state = self.camera_status()
        except Exception as exc:
            perception_state = {"unavailable": f"{type(exc).__name__}: {exc}"}
        return {
            "executor": executor_state,
            "link": link_state,
            "observation": observation_state,
            "perception": perception_state,
        }

    def camera_status(self) -> dict[str, Any]:
        if self.perception is None:
            return {
                "camera": "disabled",
                "last_frame_age_s": None,
                "reason": self.perception_unavailable_reason or "perception is disabled",
            }
        # The configured frame source tells a commander (and an operator) which world it watches.
        return {**self.perception.camera_status(), "source": self.config.perception.source}

    def perception_system(self) -> Any:
        """Return perception even when its camera is not streaming (scene tools report staleness)."""
        if self.perception is None:
            reason = self.perception_unavailable_reason or "perception is disabled"
            raise RuntimeError(f"perception unavailable: {reason}")
        return self.perception

    def require_perception(self) -> Any:
        """Return perception only while its camera is streaming."""
        system = self.perception_system()
        status = self.camera_status()
        if status.get("camera") != "streaming":
            reason = status.get("reason") or f"camera is {status.get('camera', 'unavailable')}"
            raise RuntimeError(f"perception unavailable: {reason}")
        return system

    def submit(self, skill: str, arguments: dict[str, Any], ttl_s: float | None) -> str:
        """Queue a direct skill; the executor runs queued skills one at a time."""
        return to_json(self.executor.submit_skill(skill, arguments, ttl_s))

    async def wait_task(self, task_id: str, timeout_s: float = _TASK_WAIT_MAX_S) -> dict[str, Any]:
        """Poll one task until it is terminal or ``timeout_s`` (1-60 s) elapses.

        Returns the task status plus ``waited_s`` and ``timed_out`` exactly like
        ``wait_for_task``. The sleep yields the event loop, so Studio telemetry and other MCP
        calls stay responsive while a flight move is being awaited.
        """
        timeout = min(_TASK_WAIT_MAX_S, max(1.0, float(timeout_s)))
        started = time.monotonic()
        while True:
            # An active wait is supervisory contact: a long `wait=True` must not look like an
            # idle link and trigger the automatic RTH while the agent is still watching.
            self.executor.note_supervisor_contact()
            status = self.executor.get_task_status(task_id)
            waited = time.monotonic() - started
            terminal = status.get("status") in TERMINAL_TASK_STATUSES
            if terminal or waited >= timeout:
                return {**status, "waited_s": round(waited, 2), "timed_out": not terminal}
            await asyncio.sleep(min(0.1, max(0.0, timeout - waited)))

    async def submit_and_wait(
        self,
        skill: str,
        arguments: dict[str, Any],
        ttl_s: float | None,
        *,
        wait: bool = False,
        wait_timeout_s: float = _TASK_WAIT_MAX_S,
    ) -> str:
        """Queue a skill and, with ``wait=True``, block until it reaches a terminal status.

        Without ``wait`` the queued-task JSON is returned immediately and the caller (or agent)
        uses ``wait_for_task``. With ``wait`` the final task JSON includes ``waited_s`` and
        ``timed_out``; a long move that outlives the 1-60 s wait keeps its task ID for another
        ``wait_for_task`` call.
        """
        queued = self.submit(skill, arguments, ttl_s)
        task = json.loads(queued)
        task_id = task.get("task_id")
        if not task_id:  # emergency/instant result, nothing to wait for
            return queued
        if not wait:
            # Make the follow-up explicit: a queued task is not a finished move. Do NOT tell the
            # caller to re-invoke the flight tool with wait=True; that would queue a second move.
            task["next"] = (
                f"wait_for_task(task_id='{task_id}') until status=='succeeded' before capturing "
                "or locking from the new view. Do not capture or lock from the pre-move view."
            )
            return to_json(task)
        waited = await self.wait_task(str(task_id), wait_timeout_s)
        if waited.get("timed_out"):
            waited["next"] = (
                f"still running; call wait_for_task(task_id='{task_id}') until status=='succeeded'."
            )
        return to_json(waited)
