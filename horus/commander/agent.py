"""Mission-scoped HORUS commander: dispatches operator intent and executor events through one
backend from :mod:`horus.commander.backends` (omp, Claude Code session or provider API), with its
optional crew (:mod:`horus.commander.crew`), whose members it asks and whose records it tags."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Mapping

from horus.commander.ai_views import AIView, AIViewStore, decode_image
from horus.commander.backends import AI_PILOT_CLIENT, CommanderBackend, create_backend, redact_secret
from horus.commander.intents import is_reset_command
from horus.config import CommanderSettings
from horus.event_log import JsonlEventLog, _safe_value, event_log_from_environment
from horus.events import EVENT_KINDS, REGION_TRANSITION_KINDS, AUTONOMY_EVENT_KINDS
from horus.mcp_client import call_json, open_session, raise_for_error, tool_text

if TYPE_CHECKING:
    from horus.commander.crew import Crew
logger = logging.getLogger(__name__)


@dataclass(slots=True)
class CommanderEvent:
    text: str
    response: asyncio.Future[str]
    # Emergency generation at submission; an emergency discards requests not yet sent.
    generation: int = 0
    stopped: bool = False


# Kinds that can repeat in bursts (flaky link): wake the commander at most once per cooldown and
# report the suppressed count with the next forwarded batch.
_REPEAT_LIMITED_KINDS = frozenset({"link_lost", "link_restored"})
# Emergency events whose requester already informs the model; mirrored to the log/GUI only:
# the model's own (MCP) emergencies. This commander's operator emergencies are skipped by action
# (`_own_operator_emergencies`) because it sends its own notice; another control app's are not.
_ECHOED_EMERGENCY_SOURCES = frozenset({"mcp"})


def _event_source(event: Mapping[str, Any]) -> Any:
    data = event.get("data")
    return data.get("source") if isinstance(data, Mapping) else None


class _EventWakePolicy:
    """Decide which executor events wake the commander; every event still reaches the GUI log."""

    COOLDOWN_S = 30.0
    REGION_COOLDOWN_S = 10.0

    def __init__(self) -> None:
        self._last_sent: dict[str, float] = {}
        self._suppressed: dict[str, int] = {}
        self._labels_seen: set[str] = set()

    def admit(self, event: Mapping[str, Any], now: float) -> bool:
        kind = str(event.get("kind", ""))
        if kind == "task_waiting" or kind in AUTONOMY_EVENT_KINDS:
            return False
        if kind == "object_detected":
            data = event.get("data")
            label = str(data.get("label", "")).casefold() if isinstance(data, Mapping) else ""
            if label in self._labels_seen:
                self._suppress(kind)
                return False
            self._labels_seen.add(label)
            return True
        if kind in _REPEAT_LIMITED_KINDS:
            return self._admit_after_cooldown(kind, now, self.COOLDOWN_S)
        # Region transitions wake at most once per kind and watch per REGION_COOLDOWN_S (a busy
        # scene otherwise costs a model turn per batch); list_region_watches shows the occupancy.
        # Watch pause/resume/expiry always wake: they change what the watch can report and are
        # already rate-bounded by the camera-settling hysteresis and the per-watch event budget.
        if kind in REGION_TRANSITION_KINDS:
            data = event.get("data")
            watch_id = str(data.get("watch_id", "")) if isinstance(data, Mapping) else ""
            return self._admit_after_cooldown(f"{kind}[{watch_id}]", now, self.REGION_COOLDOWN_S)
        return True

    def _admit_after_cooldown(self, key: str, now: float, cooldown_s: float) -> bool:
        last = self._last_sent.get(key)
        if last is not None and now - last < cooldown_s:
            self._suppress(key)
            return False
        self._last_sent[key] = now
        return True

    def drain_suppressed(self) -> str | None:
        if not self._suppressed:
            return None
        counts = ", ".join(f"{kind} x{count}" for kind, count in sorted(self._suppressed.items()))
        self._suppressed.clear()
        return f"[HORUS events suppressed as repeats since the last message: {counts}]"

    def reset(self) -> None:
        self._last_sent.clear()
        self._suppressed.clear()
        self._labels_seen.clear()

    def _suppress(self, kind: str) -> None:
        self._suppressed[kind] = self._suppressed.get(kind, 0) + 1


class HorusCommander:
    """Dispatch operator intent and MCP events through one mission-scoped backend."""

    def __init__(
        self,
        server_url: str,
        bearer_token: str,
        settings: CommanderSettings,
        *,
        api_key: str | None = None,
        event_log: JsonlEventLog | None = None,
        event_callback: Callable[[Mapping[str, Any]], None] | None = None,
        ai_views: AIViewStore | None = None,
        crew: Crew | None = None,
        link_shaper: Any = None,
    ) -> None:
        self.server_url = server_url.rstrip("/")
        self.bearer_token = bearer_token
        self.settings = settings
        self.link_shaper = link_shaper
        self.api_key = (
            (api_key or os.environ.get(settings.api_key_env))
            if settings.provider in {"anthropic", "openai"}
            else None
        )
        if settings.provider in {"anthropic", "openai"} and not self.api_key:
            raise RuntimeError(
                f"API commander provider {settings.provider!r} requires {settings.api_key_env}"
            )
        self.event_log = event_log or event_log_from_environment()
        self.event_callback = event_callback
        # The camera images the model received, kept for the control app; outlives missions.
        self.ai_views = ai_views if ai_views is not None else AIViewStore()
        # The members the commander asks (horus.commander.crew); None: no crew, no ask_* tools.
        self.crew = crew
        self._events: asyncio.Queue[CommanderEvent | None] = asyncio.Queue()
        self._failure: Exception | None = None
        self._stopped = asyncio.Event()
        self._session_ready = asyncio.Event()
        self._session_ready.set()
        self.backend: CommanderBackend | None = None
        self._mcp_session: Any = None
        self._mission_active = False
        self._message_tasks: set[asyncio.Task[None]] = set()
        self._active_events: dict[asyncio.Task[None], CommanderEvent] = {}
        self._event_message_tasks: set[asyncio.Task[None]] = set()
        # Records of helpers opened mid-mission (tagged with their agent path), forwarded as the
        # members' are and cancelled with the mission's run.
        self._crew_record_tasks: set[asyncio.Task[None]] = set()
        self._wake_policy = _EventWakePolicy()
        self._emergency_generation = 0
        # Actions of operator_emergency calls this commander made whose event the pump has not
        # seen yet; their notice already tells the model, so the event must not wake it again.
        self._own_operator_emergencies: list[str] = []
        self._last_event_error = ""
        self._last_event_error_at = 0.0
        self._bound_event = asyncio.Event()
        if self.server_url and self.bearer_token:
            self._bound_event.set()
        self._rebind_event = asyncio.Event()
        self._session_closed = asyncio.Event()
        self._session_closed.set()
        self._session_task: asyncio.Task[None] | None = None
        self._recent_backend_views: dict[tuple[str, int], float] = {}

    async def submit_task(self, text: str) -> str:
        """Queue a free-text operator request for the current mission."""
        if is_reset_command(text):
            await self.reset()
            return "Mission reset."
        if self._failure is not None:
            raise RuntimeError("commander MCP session failed") from self._failure
        if self._stopped.is_set():
            raise RuntimeError("commander has been stopped")
        loop = asyncio.get_running_loop()
        response: asyncio.Future[str] = loop.create_future()
        await self._events.put(
            CommanderEvent(text=text, response=response, generation=self._emergency_generation)
        )
        return await response

    async def stop_turn(self) -> dict[str, Any]:
        """Interrupt active AI generation & hover active drone motion while preserving chat history."""
        self._emergency_generation += 1
        self._wake_policy.drain_suppressed()
        current = asyncio.current_task()
        for ev in self._active_events.values():
            ev.stopped = True
        active_tasks = self._message_tasks | self._event_message_tasks
        for task in tuple(active_tasks):
            if task is not current:
                task.cancel()
        while True:
            try:
                pending = self._events.get_nowait()
            except asyncio.QueueEmpty:
                break
            if pending is None:
                await self._events.put(None)
                break
            pending.stopped = True
            if not pending.response.done():
                pending.response.cancel()
        await self._interrupt_models(self.backend)
        if active_tasks:
            await asyncio.gather(
                *(task for task in active_tasks if task is not current),
                return_exceptions=True,
            )

        drone_halted = False
        session = self._mcp_session
        if session is not None:
            try:
                res = await session.call_tool("stop_and_hover", {})
                if not getattr(res, "isError", False):
                    drone_halted = True
            except Exception:
                pass
            try:
                st = await call_json(session, "get_state", {"passive": True})
                if isinstance(st, Mapping):
                    active_task_id = st.get("active_task_id")
                    if isinstance(active_task_id, str) and active_task_id:
                        await session.call_tool("cancel", {"task_id": active_task_id})
                        drone_halted = True
                    elif st.get("state") == "EXECUTING":
                        await session.call_tool("hold", {})
                        drone_halted = True
            except Exception:
                pass
        return {"drone_halted": drone_halted}

    async def reset(self) -> None:
        """End the mission and discard queued, active, and backend conversation state."""
        self._session_ready.clear()
        self._mission_active = False
        self._wake_policy.reset()
        self._recent_backend_views.clear()
        current = asyncio.current_task()
        active_tasks = self._message_tasks | self._event_message_tasks
        for task in tuple(active_tasks):
            if task is not current:
                task.cancel()
        if active_tasks:
            await asyncio.gather(
                *(task for task in active_tasks if task is not current),
                return_exceptions=True,
            )
        while True:
            try:
                pending = self._events.get_nowait()
            except asyncio.QueueEmpty:
                break
            if pending is None:
                await self._events.put(None)
                break
            if not pending.response.done():
                pending.response.set_exception(RuntimeError("operator task was discarded by mission reset"))
        try:
            if self.backend is not None:
                await self.backend.reset()
            if self.crew is not None:
                # The members' conversations belong to the mission too.
                await self.crew.reset()
            # A new mission gives the AI its flight tools back after an operator emergency.
            await self._release_operator_lock()
        finally:
            self._session_ready.set()

    async def _release_operator_lock(self) -> None:
        session = self._mcp_session
        if session is not None:
            raise_for_error(await session.call_tool("operator_release", {}), "operator_release")

    async def emergency(self, action: str, *, session: Any = None) -> str:
        """Execute an operator emergency MCP tool directly, independently of Claude/API work.

        It goes through ``operator_emergency``, which also locks out the AI's own flight tools
        until the operator's next mission (``submit_task`` or ``reset`` release it), so the model
        cannot undo it. ``session`` is the caller's own MCP session, used until the commander's is
        connected, so an emergency never waits for commander startup.
        """
        if action not in {"hold", "land", "rth"}:
            raise ValueError("emergency action must be hold, land, or rth")
        mcp_session = self._mcp_session if self._mcp_session is not None else session
        if mcp_session is None:
            raise RuntimeError("commander MCP session is not ready")
        # Operator requests, event batches and notices not yet sent to the model are now stale.
        self._emergency_generation += 1
        generation = self._emergency_generation
        backend = self.backend
        # Interrupt the active model turns (the commander's and its crew's) alongside, never ahead
        # of, the emergency tool call.
        interrupting = asyncio.create_task(self._interrupt_models(backend))
        # Before the call: the executor publishes the event while the tool runs.
        self._own_operator_emergencies.append(action)
        try:
            result = await mcp_session.call_tool("operator_emergency", {"action": action})
        except BaseException:
            if action in self._own_operator_emergencies:  # the pump may have seen its event
                self._own_operator_emergencies.remove(action)
            await asyncio.gather(interrupting, return_exceptions=True)
            raise
        await interrupting
        raise_for_error(result, action)
        result_text = tool_text(result) or "completed"
        if backend is not None and self._mission_active:
            notice = (
                f"[operator emergency] {action} executed: {result_text}. The operator has the "
                "drone: your flight tools (take_off, goto, move, turn, hold, rth, land) are refused "
                "until the operator's next message. Do not try to undo it."
            )
            task = asyncio.create_task(self._send_emergency_notice(backend, notice, generation))
            self._track_task(task, self._event_message_tasks)
        return result_text

    async def _interrupt_models(self, backend: CommanderBackend | None) -> None:
        stops = [] if backend is None else [backend.interrupt()]
        if self.crew is not None:
            stops.append(self.crew.interrupt())
        await asyncio.gather(*stops)

    async def _send_emergency_notice(
        self, backend: CommanderBackend, text: str, generation: int
    ) -> None:
        try:
            await self._session_ready.wait()
            if (
                not self._mission_active
                or self.backend is not backend
                or generation != self._emergency_generation
            ):
                return
            await backend.send(text)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._append_event({"kind": "session_message_error", "error": str(exc)})

    async def stop(self) -> None:
        self._stopped.set()
        self._bound_event.set()
        self._rebind_event.set()
        await self._events.put(None)

    async def rebind(
        self,
        server_url: str,
        bearer_token: str,
        settings: CommanderSettings,
        *,
        api_key: str | None = None,
    ) -> None:
        """Hot-rebind the commander to a newly started Drone board session."""
        await self.reset()
        self.server_url = server_url.rstrip("/")
        self.bearer_token = bearer_token
        self.settings = settings
        self.api_key = api_key
        self._failure = None
        self._bound_event.set()
        self._rebind_event.set()
        try:
            await asyncio.wait_for(self._session_closed.wait(), timeout=3.0)
        except asyncio.TimeoutError:
            pass

    async def unbind(self) -> None:
        """Detach from the current Drone board session and wait cleanly until closed."""
        await self.reset()
        self._bound_event.clear()
        self.server_url = ""
        self.bearer_token = ""
        self._rebind_event.set()
        try:
            await asyncio.wait_for(self._session_closed.wait(), timeout=3.0)
        except asyncio.TimeoutError:
            pass

    async def run(self) -> None:
        """Serve one MCP connection (or rebindable Studio sessions) until stopped."""
        while not self._stopped.is_set():
            await self._bound_event.wait()
            if self._stopped.is_set():
                return
            self._rebind_event.clear()
            url, token = self.server_url, self.bearer_token
            if not url or not token:
                await asyncio.sleep(0.05)
                continue
            self._session_closed.clear()
            try:
                await self._run_session(url, token)
            except Exception as exc:
                if self._rebind_event.is_set():
                    continue
                self._failure = exc
                while True:
                    try:
                        pending = self._events.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                    if pending is not None and not pending.response.done():
                        pending.response.set_exception(
                            RuntimeError("commander MCP session failed before processing the request")
                        )
                raise
            finally:
                self._session_closed.set()
            if not self._rebind_event.is_set():
                return

    async def _yield_to_external_mcp(self, client: str, tool: str) -> None:
        """Pause any running built-in AI Pilot turn when an external MCP agent takes flight control."""
        if not self._mission_active:
            return
        self._emergency_generation += 1
        self._wake_policy.drain_suppressed()
        current = asyncio.current_task()
        for ev in self._active_events.values():
            ev.stopped = True
        active_tasks = self._message_tasks | self._event_message_tasks
        for task in tuple(active_tasks):
            if task is not current:
                task.cancel()
        await self._interrupt_models(self.backend)
        if active_tasks:
            await asyncio.gather(
                *(task for task in active_tasks if task is not current),
                return_exceptions=True,
            )
        self._mission_active = False
        self._append_event({
            "kind": "mcp_handover",
            "source": "commander",
            "client": client,
            "tool": tool,
            "summary": f"External MCP ({client}) took control via {tool}; built-in AI Pilot paused to avoid conflict.",
        })

    async def _run_session(self, server_url: str, bearer_token: str) -> None:
        """Serve one MCP connection and mission backend until stopped or rebound."""
        async with open_session(server_url, bearer_token, client_name=AI_PILOT_CLIENT) as raw_session:
            session: Any = raw_session
            if self.link_shaper is not None:
                from horus.studio.link_shaper import ShapedMCPSession

                session = ShapedMCPSession(raw_session, self.link_shaper)
            # With a crew the commander's prompt also says how to use each member.
            prompt = await (
                raw_session.get_prompt("horus_commander")
                if self.crew is None
                else raw_session.get_prompt("horus_commander", {"crew": ",".join(self.crew.roles)})
            )
            system_prompt = mcp_prompt_text(prompt, "horus_commander")
            crew_server = None
            if self.crew is not None:
                crew_server = await self.crew.start(
                    session, self._append_event, api_key=self.api_key or "",
                    forward=self._forward_crew_records,
                )
            record_tasks: list[asyncio.Task[None]] = []
            event_task: asyncio.Task[None] | None = None
            rebind_wait = asyncio.create_task(self._rebind_event.wait())
            try:
                self.backend = await create_backend(
                    self.settings, server_url, bearer_token, system_prompt,
                    api_key=self.api_key or "", session=session, crew=crew_server,
                )
                self._mcp_session = session
                record_tasks.append(asyncio.create_task(self._forward_backend_records(self.backend)))
                if self.crew is not None:
                    record_tasks += [
                        asyncio.create_task(self._forward_backend_records(member, role=role))
                        for role, member in self.crew.backends().items()
                    ]
                event_task = asyncio.create_task(self._pump_events(session, raw_session=raw_session))
                while not self._stopped.is_set() and not self._rebind_event.is_set():
                    get_event = asyncio.create_task(self._events.get())
                    done, _ = await asyncio.wait(
                        {get_event, rebind_wait}, return_when=asyncio.FIRST_COMPLETED
                    )
                    if rebind_wait in done:
                        if not get_event.done():
                            get_event.cancel()
                            await asyncio.gather(get_event, return_exceptions=True)
                        else:
                            ev = get_event.result()
                            if ev is not None and not ev.response.done():
                                ev.response.set_exception(RuntimeError("commander session switched"))
                        break
                    event = get_event.result()
                    if event is None or self._stopped.is_set():
                        break
                    task = asyncio.create_task(self._process_message(event))
                    self._active_events[task] = event
                    task.add_done_callback(lambda t: self._active_events.pop(t, None))
                    self._track_task(task, self._message_tasks)
            finally:
                rebind_wait.cancel()
                if event_task is not None:
                    event_task.cancel()
                for task in tuple(self._message_tasks | self._event_message_tasks):
                    task.cancel()
                await asyncio.gather(
                    rebind_wait,
                    *([event_task] if event_task is not None else []),
                    *self._message_tasks,
                    *self._event_message_tasks,
                    return_exceptions=True,
                )
                for task in record_tasks:
                    task.cancel()
                await asyncio.gather(*record_tasks, return_exceptions=True)
                for task in tuple(self._crew_record_tasks):
                    task.cancel()
                await asyncio.gather(*self._crew_record_tasks, return_exceptions=True)
                if self.backend is not None:
                    await self.backend.close()
                if self.crew is not None:
                    await self.crew.close()
                self.backend = None
                self._mcp_session = None

    async def _process_message(self, event: CommanderEvent) -> None:
        try:
            await self._session_ready.wait()
            if event.generation != self._emergency_generation:
                # Queued before an operator emergency (e.g. during commander startup): never send it.
                raise RuntimeError("operator task was interrupted by an emergency")
            backend = self.backend
            if backend is None:
                raise RuntimeError("commander backend is not ready")
            # The operator's next mission ends an operator emergency's lock on the AI.
            await self._release_operator_lock()
            self._mission_active = True
            result = await backend.send(f"[operator] {event.text.strip()}")
            if not event.response.done():
                event.response.set_result(result)
        except asyncio.CancelledError:
            if not event.response.done():
                if event.stopped:
                    event.response.cancel()
                else:
                    event.response.set_exception(RuntimeError("operator task was interrupted"))
            raise
        except Exception as exc:
            if not event.response.done():
                event.response.set_exception(exc)

    def _forward_crew_records(
        self, backend: CommanderBackend, role: str, agent: str, agent_id: str
    ) -> None:
        """Follow one helper's records while its session lives (the Crew calls this)."""
        task = asyncio.create_task(
            self._forward_backend_records(backend, role=role, agent=agent, agent_id=agent_id))
        self._crew_record_tasks.add(task)
        task.add_done_callback(self._crew_record_tasks.discard)

    async def _forward_backend_records(
        self, backend: CommanderBackend, *, role: str | None = None, agent: str | None = None,
        agent_id: str | None = None,
    ) -> None:
        """Log and publish a backend's records; a crew member's or helper's carry their tags."""
        tag: dict[str, Any] = {}
        if role is not None:
            tag["role"] = role
        if agent is not None:
            tag["agent"] = agent
        if agent_id is not None:
            tag["agent_id"] = agent_id
        async for event in backend.stream_records():
            if event.get("kind") == "ai_view":
                kept = self._keep_ai_view(event, role, agent, agent_id)
                if kept is not None:
                    self._append_event(kept)
                continue
            self._append_event({**dict(event), **tag})

    def _keep_ai_view(
        self, event: Mapping[str, Any], role: str | None = None, agent: str | None = None,
        agent_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Store an image the model received; the event keeps only its id and size."""
        image = event.get("image")
        if not isinstance(image, bytes):
            return None
        tool_use_id = event.get("tool_use_id")
        frame_id = event.get("frame_id")
        tool = str(event.get("tool") or "")
        short_tool = tool.removeprefix("mcp__horus__")
        if event.get("source") != "mcp-event" and type(frame_id) is int:
            now = time.monotonic()
            self._recent_backend_views[(short_tool, frame_id)] = now
            stale = [k for k, ts in self._recent_backend_views.items() if now - ts > 10.0]
            for k in stale:
                self._recent_backend_views.pop(k, None)
        view = self.ai_views.add(
            image,
            str(event.get("mime_type") or "image/jpeg"),
            tool,
            tool_use_id if isinstance(tool_use_id, str) else None,
            role=role,
            agent=agent,
            agent_id=agent_id,
            frame_id=frame_id if type(frame_id) is int else None,
            archive=self._archive_ai_view if self.settings.evidence_log and self.event_log else None,
        )
        if view is None:
            return None
        kept = {"kind": "ai_view", **view.metadata()}
        if event.get("source"):
            kept["source"] = event["source"]
        return kept

    async def _mirror_external_ai_view(self, session: Any, event: Mapping[str, Any]) -> None:
        """Mirror an external MCP client's frame read into `ai_views` and the SSE feed."""
        data = event.get("data")
        if not isinstance(data, Mapping):
            return
        tool = str(data.get("tool") or "get_frame").removeprefix("mcp__horus__")
        frame_id = data.get("frame_id")
        now = time.monotonic()
        if type(frame_id) is int:
            seen_at = self._recent_backend_views.get((tool, frame_id))
            if seen_at is not None and now - seen_at <= 5.0:
                return
        # The board attaches the exact picture bytes for external calls (the classic
        # frame tools and the Autonomous Vision picture tools), so the feed shows
        # precisely what the caller received, panorama tiles and zoom crops included.
        payload_images = data.get("images")
        if isinstance(payload_images, list) and payload_images:
            role = data.get("role") if isinstance(data.get("role"), str) else None
            agent = data.get("agent") if isinstance(data.get("agent"), str) else None
            kept_any = False
            for entry in payload_images:
                if not isinstance(entry, Mapping):
                    continue
                image_bytes = decode_image(entry.get("data"))
                if image_bytes is None:
                    continue
                kept = self._keep_ai_view(
                    {
                        "source": "mcp-event",
                        "tool": tool,
                        "frame_id": frame_id if type(frame_id) is int else None,
                        "mime_type": str(entry.get("mime_type") or "image/jpeg"),
                        "image": image_bytes,
                    },
                    role=role,
                    agent=agent,
                )
                if kept is not None:
                    self._append_event(kept)
                    kept_any = True
            if kept_any:
                return
        if session is None:
            return
        fetch_tool = "get_raw_frame" if tool == "get_raw_frame" else "get_frame"
        try:
            args: dict[str, Any] = {"passive": True}
            if type(frame_id) is int:
                args["frame_id"] = frame_id
            result = await session.call_tool(fetch_tool, args)
            if getattr(result, "isError", False) and "frame_id" in args:
                result = await session.call_tool(fetch_tool, {"passive": True})
            if getattr(result, "isError", False):
                return
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug("External AI view fetch skipped (%s): %s", fetch_tool, exc)
            return
        image_block = next(
            (block for block in getattr(result, "content", []) if getattr(block, "type", None) == "image"),
            None,
        )
        if image_block is None:
            return
        image_bytes = decode_image(getattr(image_block, "data", None))
        if image_bytes is None:
            return
        role = data.get("role") if isinstance(data.get("role"), str) else None
        agent = data.get("agent") if isinstance(data.get("agent"), str) else None
        kept = self._keep_ai_view(
            {
                "source": "mcp-event",
                "tool": tool,
                "frame_id": frame_id if type(frame_id) is int else None,
                "mime_type": getattr(image_block, "mimeType", None) or "image/jpeg",
                "image": image_bytes,
            },
            role=role,
            agent=agent,
        )
        if kept is not None:
            self._append_event(kept)

    def _archive_ai_view(self, view: AIView) -> None:
        log = self.event_log
        if log is None:
            return
        directory = log.path.parent
        images = directory / "ai_views"
        # Camera vision returns JPEG. Keep original bytes for other supported image types too.
        image_type = view.mime_type.removeprefix("image/")
        suffix = "jpg" if image_type == "jpeg" else image_type
        entry = {
            "view_id": view.view_id,
            "time": view.time,
            "tool": view.tool,
            "tool_use_id": view.tool_use_id,
            "role": view.role,
            "agent": view.agent,
            "agent_id": view.agent_id,
            "frame_id": view.frame_id,
        }
        line = json.dumps(_safe_value(self._redact_event(entry)), ensure_ascii=False, separators=(",", ":"))
        try:
            images.mkdir(parents=True, exist_ok=True)
            with (images / f"{view.view_id}.{suffix}").open("xb") as stream:
                stream.write(view.data)
            with (directory / "ai_views.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(line + "\n")
        except OSError as exc:
            print(f"warning: could not archive commander AI view: {exc}", file=sys.stderr)

    async def _pump_events(self, session: Any, *, raw_session: Any = None) -> None:
        cursor = 0
        pending: list[Mapping[str, Any]] = []
        last_flush = float("-inf")
        loop = asyncio.get_running_loop()
        while True:
            timeout_s = 25.0
            if pending:
                timeout_s = min(timeout_s, max(0.0, last_flush + 1.0 - loop.time()))
                if timeout_s == 0:
                    self._forward_event_batch(pending)
                    pending.clear()
                    last_flush = loop.time()
                    continue
            try:
                payload = await call_json(
                    session, "wait_events", {"after_id": cursor, "timeout_s": timeout_s}
                )
                if not isinstance(payload, Mapping):
                    raise ValueError("MCP wait_events response must be a JSON object")
                for event in payload.get("events", []):
                    if not isinstance(event, Mapping):
                        continue
                    event_id = event.get("id")
                    if isinstance(event_id, int):
                        cursor = max(cursor, event_id)
                    kind = event.get("kind")
                    if kind == "ai_frame_viewed":
                        await self._mirror_external_ai_view(raw_session or session, event)
                        continue
                    if kind not in EVENT_KINDS:
                        continue
                    mirrored = {
                        "kind": kind,
                        "source": "mcp-event",
                        "mcp_event_id": event_id,
                        "time": event.get("time"),
                        "summary": event.get("summary", ""),
                        "data": event.get("data", {}),
                    }
                    self._append_event(mirrored)
                    if kind in {"mcp_tool_start", "mcp_tool_result"}:
                        data_map = event.get("data")
                        tool_name = str(data_map.get("tool") or "") if isinstance(data_map, Mapping) else ""
                        client_label = str(data_map.get("client") or "external-mcp") if isinstance(data_map, Mapping) else "external-mcp"
                        _control_tools = {
                            "take_off",
                            "goto",
                            "move",
                            "turn",
                            "look",
                            "hold",
                            "land",
                            "rth",
                            "locate_and_lock",
                            "approach_target",
                            "follow_target",
                            "orbit_target",
                            "look_around",
                            "yaw_and_scan",
                            "stop_and_hover",
                            "clear_target_lock",
                            "set_vocabulary",
                        }
                        if kind == "mcp_tool_start" and tool_name in _control_tools and self._mission_active:
                            asyncio.create_task(self._yield_to_external_mcp(client_label, tool_name))
                        continue
                    if kind == "emergency" and _event_source(event) in _ECHOED_EMERGENCY_SOURCES:
                        # The model's own emergency: it knows. Waking it would cost a turn.
                        continue
                    data = event.get("data")
                    action = data.get("action") if isinstance(data, Mapping) else None
                    if (
                        kind == "emergency"
                        and _event_source(event) == "operator"
                        and action in self._own_operator_emergencies
                    ):
                        # This commander's operator emergency: its notice tells the model.
                        self._own_operator_emergencies.remove(action)
                        continue
                    if self._wake_policy.admit(event, loop.time()):
                        pending.append(event)
                next_id = payload.get("last_id")
                if isinstance(next_id, int):
                    cursor = max(cursor, next_id)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self._append_event({"kind": "event_pump_error", "error": str(exc)})
                await asyncio.sleep(1.0)
                continue
            if pending and loop.time() - last_flush >= 1.0:
                self._forward_event_batch(pending)
                pending.clear()
                last_flush = loop.time()

    def _forward_event_batch(self, events: list[Mapping[str, Any]]) -> None:
        if not self._mission_active or self.backend is None:
            return
        lines = [
            f"[HORUS event #{event.get('id')} {event.get('time', '')}] "
            f"{event.get('kind', '')}: {event.get('summary', '')}"
            for event in events
        ]
        suppressed = self._wake_policy.drain_suppressed()
        if suppressed:
            lines.append(suppressed)
        task = asyncio.create_task(self._send_event_message("\n".join(lines)))
        self._track_task(task, self._event_message_tasks)

    async def _send_event_message(self, text: str) -> None:
        try:
            await self._session_ready.wait()
            backend = self.backend
            if not self._mission_active or backend is None:
                return
            await backend.send(text)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # Event batches folded into one failed turn all fail with the same error at once: the
            # feed gets it once, not once per batch.
            error, now = str(exc), asyncio.get_running_loop().time()
            if self._last_event_error == error and now - self._last_event_error_at < 5.0:
                return
            self._last_event_error, self._last_event_error_at = error, now
            self._append_event({"kind": "event_message_error", "error": error})

    @staticmethod
    def _track_task(task: asyncio.Task[None], tasks: set[asyncio.Task[None]]) -> None:
        tasks.add(task)
        task.add_done_callback(tasks.discard)

    def _append_event(self, event: Mapping[str, Any]) -> None:
        if self.event_log is None and self.event_callback is None:
            return
        record = self._redact_event({"source": self.settings.provider, **event})
        if self.event_log is not None:
            try:
                self.event_log.append(record)
            except (OSError, TypeError) as exc:
                logger.warning("Could not append commander event log: %s", exc)
        if self.event_callback is not None:
            try:
                self.event_callback(_safe_value(record))
            except Exception as exc:
                logger.warning("Commander event callback failed: %s", exc)

    def _redact_event(self, event: Mapping[str, Any]) -> dict[str, Any]:
        record = redact_secret(event, self.bearer_token)
        for secret in self.crew.credentials if self.crew is not None else ():
            record = redact_secret(record, secret)
        return record


def mcp_prompt_text(result: Any, name: str) -> str:
    """The text of an MCP prompt result (``name`` for the error)."""
    texts: list[str] = []
    for message in getattr(result, "messages", []):
        content = getattr(message, "content", None)
        blocks = content if isinstance(content, list) else [content]
        for block in blocks:
            text = block if isinstance(block, str) else getattr(block, "text", None)
            if isinstance(text, str) and text:
                texts.append(text)
    if not texts:
        raise RuntimeError(f"MCP prompt {name} returned no text instructions")
    return "\n".join(texts)

