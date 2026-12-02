"""Tests verifying DisplayReader and HorusCommander wait for MCP session close on unbind."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import Any

from horus.commander.agent import CommanderSettings, HorusCommander
from horus.commander.display import DisplayReader, DisplayUnavailable


def test_display_reader_unbind_waits_for_clean_session_teardown() -> None:
    events: list[str] = []

    class _FakeSession:
        async def call_tool(self, name: str, args: dict[str, Any]) -> Any:
            await asyncio.sleep(5.0)
            return None

    @asynccontextmanager
    async def _opener(url: str, token: str):
        events.append(f"open:{url}")
        try:
            yield _FakeSession()
        finally:
            await asyncio.sleep(0.05)
            events.append("closed")

    async def _run() -> None:
        reader = DisplayReader("http://127.0.0.1:9999/mcp", "tok", opener=_opener)
        task = asyncio.create_task(reader.run())
        try:
            for _ in range(30):
                if reader._session is not None:
                    break
                await asyncio.sleep(0.01)
            assert reader._session is not None

            # Start an in-flight call and trigger unbind() concurrently
            call_task = asyncio.create_task(reader.state())
            await asyncio.sleep(0.01)
            await reader.unbind()
            assert "closed" in events
            try:
                await call_task
                assert False, "expected DisplayUnavailable"
            except DisplayUnavailable:
                pass
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    asyncio.run(_run())


def test_commander_unbind_waits_for_session_closed_event() -> None:
    events: list[str] = []

    async def _run() -> None:
        cmd = HorusCommander("http://127.0.0.1:9999/mcp", "tok", CommanderSettings())

        async def _fake_run_session(url: str, token: str) -> None:
            events.append("started")
            try:
                await cmd._rebind_event.wait()
            finally:
                await asyncio.sleep(0.05)
                events.append("closed")

        cmd._run_session = _fake_run_session  # type: ignore[method-assign]
        run_task = asyncio.create_task(cmd.run())
        try:
            for _ in range(30):
                if "started" in events:
                    break
                await asyncio.sleep(0.01)
            await cmd.unbind()
            assert "closed" in events
        finally:
            await cmd.stop()
            run_task.cancel()
            await asyncio.gather(run_task, return_exceptions=True)

    asyncio.run(_run())
