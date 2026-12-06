"""Tests for persistent StudioMcpGateway across idle, start, stop, and restart transitions."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import httpx
import uvicorn

from horus.config import HorusConfig
from horus.flight import Pose
from horus.mcp_client import call_json, open_session
from horus.mcp_server.guidance import mcp_server_instructions
from horus.mcp_server.roles import create_role_gated_mcp
from horus.mcp_server.server import create_application, create_mcp
from horus.studio.mcp_gateway import StudioMcpGateway
from horus.studio.settings import StudioSettingsStore
from horus.worlds.base import allocate_loopback_port
from tests.fakes import FakeFlight


class _FakeExecutor:
    def __init__(self, flight: FakeFlight) -> None:
        self._flight = flight

    def note_supervisor_contact(self) -> None:
        pass

    def get_state(self) -> dict[str, Any]:
        return {
            "state": "IDLE",
            "active_task_id": None,
            "active_skill": None,
            "camera_pitch_deg": -15.0,
            "camera_yaw_deg": 0.0,
            "vehicle": self._flight.telemetry().as_dict(),
        }


async def _start_backend(token: str, north_m: float) -> tuple[str, uvicorn.Server, asyncio.Task[None]]:
    port = allocate_loopback_port()
    flight = FakeFlight(Pose(north_m, 0.0, 2.5), armed=True, mode="GUIDED")
    mcp = create_mcp(HorusConfig(), _FakeExecutor(flight), flight, None)  # type: ignore[arg-type]
    app = create_application(mcp, token)
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", log_config=None, access_log=False)
    )
    task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.02)
    return f"http://127.0.0.1:{port}/mcp", server, task


async def _stop_backend(server: uvicorn.Server, task: asyncio.Task[None]) -> None:
    server.should_exit = True
    try:
        await asyncio.wait_for(task, timeout=3.0)
    except asyncio.TimeoutError:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


def test_persistent_mcp_gateway_survives_idle_and_session_restarts(tmp_path: Path) -> None:
    store = StudioSettingsStore(tmp_path)
    token = store.get_or_create_mcp_token()
    gw_port = allocate_loopback_port()

    async def _run() -> None:
        gw = StudioMcpGateway(settings_store=store, port=gw_port)
        assert await gw.start() is True
        try:
            # Unauthorized request rejected cleanly
            async with httpx.AsyncClient(trust_env=False) as client:
                unauth = await client.post(gw.public_url, json={"jsonrpc": "2.0", "id": 1, "method": "ping"})
                assert unauth.status_code == 401
                init_resp = await client.post(
                    gw.public_url,
                    headers={"Authorization": f"Bearer {token}", "Accept": "application/json, text/event-stream"},
                    json={"jsonrpc": "2.0", "id": 2, "method": "initialize", "params": {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "test", "version": "1"}}},
                )
                assert init_resp.status_code == 200
                instr = init_resp.json()["result"].get("instructions", "")
                # The gateway serves the manual for the configured control system (classic by default).
                st = store.load_settings()
                assert instr == mcp_server_instructions(st.control_system, st.link_loss_rth_delay_s)
                assert "take_off" in instr and "wait_for_task" in instr

            # External client connects ONCE while no world is running (idle)
            async with open_session(gw.public_url, token, client_name="claude-code") as session:
                tools_idle = await session.list_tools()
                assert any(t.name == "take_off" for t in tools_idle.tools)

                prompt = await session.get_prompt("horus_commander")
                assert "HORUS" in str(prompt.messages[0].content.text)

                idle_call = await session.call_tool("get_state", {})
                assert idle_call.isError is True
                assert "no_active_session" in str(idle_call.content[0].text)

                # Attach backend #1 (north_m=1.25) -> SAME session gets live state!
                url1, srv1, task1 = await _start_backend(token, north_m=1.25)
                try:
                    await gw.set_backend(url1, token)
                    st1 = await call_json(session, "get_state", {})
                    assert st1["vehicle"]["pose"]["north_m"] == 1.25
                finally:
                    await gw.clear_backend()
                    await _stop_backend(srv1, task1)

                # Stop backend #1 -> SAME session cleanly returns idle without 404/disconnect
                idle_again = await session.call_tool("get_state", {})
                assert idle_again.isError is True
                assert "no_active_session" in str(idle_again.content[0].text)

                # Start backend #2 on a new port (north_m=7.5) -> SAME session keeps working!
                url2, srv2, task2 = await _start_backend(token, north_m=7.5)
                try:
                    await gw.set_backend(url2, token)
                    st2 = await call_json(session, "get_state", {})
                    assert st2["vehicle"]["pose"]["north_m"] == 7.5
                finally:
                    await gw.clear_backend()
                    await _stop_backend(srv2, task2)
        finally:
            await gw.close()

    asyncio.run(_run())
