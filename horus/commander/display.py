"""The control app's own drone board session, for read-only display calls.

It is separate from the AI pilot's session (``HorusCommander``), so a slow or failing page never
delays the model or an emergency, and every call it makes is ``passive``: it never counts as AI
contact (the hold-then-home failsafe still fires when the AI goes quiet) and never replaces the
model's last set-of-mark view.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
from typing import Any

from horus.mcp_client import open_session, tool_json, tool_text

_RECONNECT_DELAY_S = 1.0


class DisplayUnavailable(Exception):
    """The drone board cannot answer a display read right now (HTTP 503 for the page)."""


class DisplayReader:
    """One self-reconnecting MCP session that only ever calls passive read tools."""

    def __init__(
        self,
        url: str | None = None,
        token: str | None = None,
        *,
        timeout_s: float = 5.0,
        opener: Callable[[str, str], Any] | None = None,
    ) -> None:
        self._url = url
        self._token = token
        self._timeout_s = timeout_s
        self._opener = opener or (lambda u, t: open_session(u, t, client_name="horus-display"))
        self._session: Any = None
        self._reconnect = asyncio.Event()
        self._bound = asyncio.Event()
        self._session_closed = asyncio.Event()
        self._session_closed.set()
        self._inflight: set[asyncio.Task[Any]] = set()
        self._aborted_calls: set[asyncio.Task[Any]] = set()
        if url and token:
            self._bound.set()
        self._last_error = "drone board not connected yet"

    def _abort_inflight(self) -> None:
        for task in tuple(self._inflight):
            if not task.done():
                self._aborted_calls.add(task)
                task.cancel()

    async def _drain_inflight(self, timeout_s: float = 0.75) -> None:
        """Let in-flight passive reads finish before the MCP transport closes.

        Cancelling a tool call after the transport has started reading its response
        can close the session's read stream first, which the MCP client reports as a
        benign ``ClosedResourceError``. Waiting for the read to complete avoids it.
        """
        tasks = tuple(task for task in self._inflight if not task.done())
        if not tasks:
            return
        _, pending = await asyncio.wait(tasks, timeout=timeout_s)
        for task in pending:
            self._aborted_calls.add(task)
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)

    async def rebind(self, url: str, token: str) -> None:
        """Switch this passive display reader to a new Drone board endpoint."""
        self._url = url
        self._token = token
        self._last_error = "connecting to drone board"
        self._bound.set()
        self._reconnect.set()

    async def unbind(self) -> None:
        """Detach from the current Drone board and wait cleanly until session teardown completes."""
        self._bound.clear()
        self._url = None
        self._token = None
        self._session = None
        self._last_error = "no active drone session"
        # Let the run loop drain in-flight reads before it closes the transport.
        self._reconnect.set()
        try:
            await asyncio.wait_for(self._session_closed.wait(), timeout=3.0)
        except asyncio.TimeoutError:
            self._abort_inflight()

    async def run(self) -> None:
        """Hold the session open, reopening it after a failure, until cancelled."""
        while True:
            await self._bound.wait()
            url, token = self._url, self._token
            if not url or not token:
                await asyncio.sleep(0.1)
                continue
            self._session_closed.clear()
            try:
                async with self._opener(url, token) as session:
                    self._reconnect.clear()
                    if not self._bound.is_set() or self._url != url:
                        continue
                    self._session = session
                    await self._reconnect.wait()
                    await self._drain_inflight()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if self._bound.is_set():
                    self._last_error = f"drone board unavailable: {_reason(exc)}"
            finally:
                self._session = None
                self._abort_inflight()
                self._session_closed.set()
            if self._bound.is_set():
                await asyncio.sleep(_RECONNECT_DELAY_S)

    async def _call(self, name: str, arguments: Mapping[str, Any]) -> Any:
        session = self._session
        if session is None or not self._bound.is_set():
            raise DisplayUnavailable(self._last_error)
        call_task = asyncio.create_task(session.call_tool(name, {**arguments, "passive": True}))
        self._inflight.add(call_task)
        try:
            result = await asyncio.wait_for(call_task, self._timeout_s)
        except asyncio.CancelledError:
            if call_task in self._aborted_calls or not self._bound.is_set():
                raise DisplayUnavailable(self._last_error or "no active drone session") from None
            raise
        except asyncio.TimeoutError:
            self._last_error = f"drone board did not answer {name} within {self._timeout_s:g} s"
            if self._bound.is_set():
                self._reconnect.set()
            raise DisplayUnavailable(self._last_error) from None
        except Exception as exc:
            self._last_error = f"drone board unavailable: {_reason(exc)}"
            if self._bound.is_set():
                self._reconnect.set()
            raise DisplayUnavailable(self._last_error) from exc
        finally:
            self._inflight.discard(call_task)
            self._aborted_calls.discard(call_task)
        if getattr(result, "isError", False):
            # A tool-level error (e.g. no camera frames yet): the session itself is fine.
            raise DisplayUnavailable(tool_text(result) or f"{name} failed")
        return result

    async def _json(self, name: str, arguments: Mapping[str, Any] | None = None) -> Any:
        result = await self._call(name, arguments or {})
        try:
            return tool_json(result, name)
        except ValueError as exc:
            raise DisplayUnavailable(str(exc)) from exc

    async def state(self) -> Any:
        return await self._json("get_state")

    async def frame(self) -> dict[str, Any]:
        """The latest set-of-mark frame: base64 JPEG plus its frame metadata and candidates."""
        result = await self._call("list_candidates", {})
        image = next(
            (block for block in result.content if getattr(block, "type", None) == "image"), None
        )
        if image is None:
            raise DisplayUnavailable("list_candidates returned no image")
        try:
            metadata = tool_json(result, "list_candidates")
        except ValueError as exc:
            raise DisplayUnavailable(str(exc)) from exc
        return {**metadata, "image_base64": image.data, "mime_type": image.mimeType}

    async def depth_frame(self) -> dict[str, Any]:
        """The latest colorized Depth Anything map: base64 JPEG plus its depth metadata.

        Only Autonomous Vision Mode produces a depth map. The board renders it on demand, so
        this call does no work while no depth view is connected.
        """
        result = await self._call("get_depth_frame", {})
        image = next(
            (block for block in result.content if getattr(block, "type", None) == "image"), None
        )
        if image is None:
            raise DisplayUnavailable("get_depth_frame returned no image")
        try:
            metadata = tool_json(result, "get_depth_frame")
        except ValueError as exc:
            raise DisplayUnavailable(str(exc)) from exc
        return {**metadata, "image_base64": image.data, "mime_type": image.mimeType}

    async def map_index(self, known_version: str = "") -> dict[str, Any]:
        """The map's tile index, or only ``{"version", "unchanged": True}`` while it is still
        ``known_version``, so a cached copy costs the drone link almost nothing."""
        return await self._json("get_map_index", {"known_version": known_version} if known_version else {})

    async def map_tile(self, level: int, x: int, y: int, known_version: str = "") -> dict[str, Any]:
        """One map tile; ``{"version", "unchanged": True}`` while the map is still
        ``known_version``, ``{"version", "missing": True}`` where the map has nothing."""
        arguments = {"level": level, "x": x, "y": y, **({"known_version": known_version} if known_version else {})}
        return await self._json("get_map_tile", arguments)

    async def live_map(self) -> Any:
        """Pose, heading, marks and positioned candidates: the small, changing part of the map."""
        return await self._json("get_live_map")


def _reason(exc: BaseException) -> str:
    """The innermost error, not anyio's "unhandled errors in a TaskGroup" wrapper around it.

    Exception groups are matched by their ``exceptions`` list, so the ``exceptiongroup`` backport
    used on Python 3.10 is unwrapped too.
    """
    inner = getattr(exc, "exceptions", None)
    while isinstance(inner, (list, tuple)) and inner and isinstance(inner[0], BaseException):
        exc = inner[0]
        inner = getattr(exc, "exceptions", None)
    text = str(exc)
    return f"{type(exc).__name__}: {text}" if text else type(exc).__name__
