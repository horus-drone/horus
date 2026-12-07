from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

from horus.commander.agent import HorusCommander
from horus.config import CommanderSettings, ExecutorSettings, HorusConfig
from horus.events import EventBus
from horus.executor import HorusExecutor
from horus.mcp_server.context import McpClientTracker, ToolContext
from horus.mcp_server.server import _client_label_from_headers
from tests.fakes import FakeFlight


def test_client_header_classification_and_external_tool_events() -> None:
    internal = _client_label_from_headers(
        {b"x-horus-client": b"horus-commander", b"mcp-session-id": b"sess-1"},
        {"client": ("127.0.0.1", 50000)},
    )
    assert internal["internal"] is True
    assert internal["label"] == "horus-commander"

    external = _client_label_from_headers(
        {b"user-agent": b"claude-code/1.2.3", b"mcp-session-id": b"sess-2"},
        {"client": ("127.0.0.1", 50001)},
    )
    assert external["internal"] is False
    assert external["label"] == "claude-code"

    bus = EventBus()
    flight = FakeFlight()
    cfg = HorusConfig()
    ex = HorusExecutor(flight, ExecutorSettings(), None, event_bus=bus)
    try:
        ctx = ToolContext(
            mcp=SimpleNamespace(),
            config=cfg,
            executor=ex,
            flight=flight,
            perception=None,
            perception_unavailable_reason="test",
            event_log=None,
            image_publisher=None,
            event_bus=bus,
        )

        # Internal caller must NOT emit mcp_tool_start/result or mark external_connected
        with ctx._supervised("take_off", (), {"altitude_m": 2.0}, None, client_info=internal) as out:
            out["result"] = json.dumps({"status": "queued", "task_id": "t-int"})
        assert ctx.mcp_clients.status()["external_connected"] is False

        # External caller updates tracker and publishes mcp_tool_start + mcp_tool_result
        ctx.mcp_clients.note_request(external)
        assert ctx.mcp_clients.status()["external_connected"] is True

        with ctx._supervised("take_off", (), {"altitude_m": 2.0}, None, client_info=external) as out:
            assert ctx.mcp_clients.status()["external_active"] is True
            assert ctx.mcp_clients.status()["active_tool"] == "take_off"
            out["result"] = json.dumps({"status": "queued", "task_id": "t-ext-1234"})

        st = ctx.mcp_clients.status()
        assert st["external_active"] is False
        assert st["total_external_calls"] == 1
        assert st["last_tool"] == "take_off"

        events = asyncio.run(bus.wait(0, 0.1))
        kinds = [e["kind"] for e in events]
        assert "mcp_tool_start" in kinds and "mcp_tool_result" in kinds
    finally:
        ex.close()


def test_commander_mirrors_external_mcp_and_yields_on_conflict() -> None:
    mirrored: list[dict] = []
    interrupted: list[bool] = []
    woke_backend: list[str] = []

    class _FakeBackend:
        async def interrupt(self):
            interrupted.append(True)

        async def send(self, text: str):
            woke_backend.append(text)

    cmdr = HorusCommander(
        "http://127.0.0.1:8000/mcp",
        "tok",
        CommanderSettings(provider="openai"),
        api_key="dummy-key",
        event_callback=mirrored.append,
    )
    cmdr.backend = _FakeBackend()  # type: ignore[assignment]
    cmdr._mission_active = True

    batches = [
        {
            "last_id": 2,
            "events": [
                {
                    "id": 1,
                    "kind": "mcp_tool_start",
                    "time": "2026-12-01T20:00:00Z",
                    "summary": "claude-code -> take_off",
                    "data": {"tool": "take_off", "client": "claude-code", "external": True},
                },
                {
                    "id": 2,
                    "kind": "mcp_tool_result",
                    "time": "2026-12-01T20:00:01Z",
                    "summary": "queued: task 1",
                    "data": {"tool": "take_off", "client": "claude-code", "is_error": False, "latency_ms": 4.2, "external": True},
                },
            ],
        },
    ]

    class _FakeSession:
        async def call_tool(self, name: str, args: dict):
            assert name == "wait_events"
            if batches:
                payload = batches.pop(0)
                return SimpleNamespace(
                    isError=False,
                    content=[SimpleNamespace(type="text", text=json.dumps(payload))],
                )
            await asyncio.sleep(5.0)

    async def _run():
        pump = asyncio.create_task(cmdr._pump_events(_FakeSession()))
        await asyncio.sleep(0.12)
        pump.cancel()
        try:
            await pump
        except asyncio.CancelledError:
            pass

    asyncio.run(_run())

    kinds = [e["kind"] for e in mirrored]
    assert "mcp_tool_start" in kinds
    assert "mcp_tool_result" in kinds
    assert "mcp_handover" in kinds
    assert interrupted == [True]
    assert woke_backend == []
    assert cmdr._mission_active is False
