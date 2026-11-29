"""Shared state, tool registration and result formatting for the HORUS MCP tool modules."""

from __future__ import annotations

import base64
import binascii
import inspect
import json
import logging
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
from horus.events import EventBus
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

    @property
    def policy(self) -> RolePolicy:
        """The board's authority and configured roles (server.create_application sets it)."""
        return getattr(self.mcp, "policy", RolePolicy())

    def tool(self, function: Callable[..., Any], **options: Any) -> None:
        """Register ``function(ctx, **arguments)`` as an event-logged MCP tool.

        ``options`` go to ``mcp.tool()``. A call with ``passive=True`` (read-only GUI telemetry)
        is neither logged nor counted as supervisory-link contact, so a display polling state can
        never keep link-loss RTH from firing; every other call counts at its start and end. A
        crew member's call (``horus.mcp_server.roles``) is logged with its ``role``.
        """
        if inspect.iscoroutinefunction(function):
            async def call(*args: Any, **kwargs: Any) -> Any:
                if kwargs.get("passive") is True:
                    return await function(self, *args, **kwargs)
                with self._supervised(function.__name__, args, kwargs, caller_role(self.mcp)) as outcome:
                    outcome["result"] = await function(self, *args, **kwargs)
                return outcome["result"]
        else:
            def call(*args: Any, **kwargs: Any) -> Any:
                if kwargs.get("passive") is True:
                    return function(self, *args, **kwargs)
                with self._supervised(function.__name__, args, kwargs, caller_role(self.mcp)) as outcome:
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
        self.mcp.tool(**options)(call)

    @contextmanager
    def _supervised(self, name: str, args: Any, kwargs: Any, role: str | None) -> Iterator[dict[str, Any]]:
        # A helper's calls (design document, "Crew command chain") are not AI contact: only the
        # main token and a member's own calls keep the link-loss failsafe off.
        contact = counts_as_contact(role)
        if contact:
            self.executor.note_supervisor_contact()
        started_at = datetime.now(timezone.utc).isoformat()
        started = time.monotonic()
        outcome: dict[str, Any] = {"result": None}
        try:
            yield outcome
        except Exception as exc:
            self._log_tool_event(name, args, kwargs, started_at, started, None, exc, role)
            raise
        else:
            self._log_tool_event(name, args, kwargs, started_at, started, outcome["result"], None, role)
        finally:
            if contact:
                self.executor.note_supervisor_contact()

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
