"""Unit tests for the unified WorldAdapter interface and StudioSupervisor delegation."""

from __future__ import annotations

import asyncio
from pathlib import Path
import sys
from typing import Any, Mapping

import pytest

from horus.studio.link_shaper import LinkShaper
from horus.studio.proc import ProcessGroup
from horus.studio.settings import StudioSettingsStore
from horus.studio.supervisor import StudioSupervisor
from horus.worlds import (
    BuiltinMuJoCoAdapter,
    GazeboAdapter,
    GtaAdapter,
    RealDroneAdapter,
    WorldAdapter,
    WorldAdapterRegistry,
    WorldCapabilities,
    WorldContext,
    WorldEndpoints,
    WorldHealth,
    default_world_registry,
)


class _FakeCommander:
    def __init__(self) -> None:
        self.bound: tuple[str, str] | None = None

    async def rebind(self, url: str, token: str, *args: Any, **kwargs: Any) -> None:
        self.bound = (url, token)

    async def unbind(self) -> None:
        self.bound = None


class _FakeDisplay:
    def __init__(self) -> None:
        self.bound: tuple[str, str] | None = None

    async def rebind(self, url: str, token: str) -> None:
        self.bound = (url, token)

    async def unbind(self) -> None:
        self.bound = None


class _CustomSimAdapter(WorldAdapter):
    mode = "msfs_test"

    def __init__(self, log: list[str]) -> None:
        super().__init__()
        self._log = log

    def capabilities(self) -> WorldCapabilities:
        return WorldCapabilities(
            mode=self.mode,
            title="MSFS Test Adapter",
            supports_spectator_3d=True,
            supports_gimbal=True,
            supports_tof=False,
            supports_tiled_map=False,
            supports_local_launch=True,
            supports_remote_attach=True,
        )

    async def start(self, ctx: WorldContext, params: Mapping[str, Any]) -> WorldEndpoints:
        self._log.append(f"start:{ctx.run_id}:{params.get('airport', 'KJFK')}")
        self._endpoints = WorldEndpoints(
            mcp_url="http://127.0.0.1:8123/mcp",
            mcp_token="custom-token",
            target_label="MSFS Test · KJFK",
            spectator_url="http://127.0.0.1:8124/frame.jpg",
            mavlink_url="udp:127.0.0.1:14550",
        )
        return self._endpoints

    async def stop(self, ctx: WorldContext) -> None:
        self._log.append(f"stop:{ctx.run_id}")
        await super().stop(ctx)

    def health(self, ctx: WorldContext) -> WorldHealth:
        if self._endpoints is None:
            return WorldHealth(ok=False, status="stopped", detail="Custom adapter stopped")
        return WorldHealth(ok=True, status="running", detail="Custom adapter healthy")


def _make_ctx(tmp_path: Path) -> tuple[WorldContext, ProcessGroup]:
    procs = ProcessGroup()
    ctx = WorldContext(
        run_id="test_run",
        run_dir=tmp_path / "run",
        procs=procs,
        settings_store=StudioSettingsStore(tmp_path / "cfg"),
        cwd=tmp_path,
    )
    return ctx, procs


def test_default_world_registry_lists_expected_adapters_and_capabilities() -> None:
    registry = default_world_registry()
    assert registry.modes() == ["builtin_sim", "gazebo", "gta", "real_drone"]

    caps = {c.mode: c for c in registry.list_capabilities()}
    assert caps["builtin_sim"].supports_spectator_3d is True
    assert caps["builtin_sim"].supports_remote_attach is False
    assert caps["gazebo"].supports_remote_attach is True
    assert caps["gazebo"].supports_tiled_map is True
    assert caps["gta"].supports_local_launch is True
    assert caps["real_drone"].supports_tiled_map is False

    with pytest.raises(ValueError, match="unsupported session mode"):
        registry.create("unknown_world")


def test_supervisor_delegates_to_custom_registered_adapter(tmp_path: Path) -> None:
    async def run() -> None:
        log: list[str] = []
        registry = WorldAdapterRegistry()
        registry.register("msfs_test", lambda: _CustomSimAdapter(log))

        commander = _FakeCommander()
        display = _FakeDisplay()
        supervisor = StudioSupervisor(
            settings_store=StudioSettingsStore(tmp_path / "cfg"),
            link_shaper=LinkShaper(),
            runs_root=tmp_path / "runs",
            commander=commander,
            display=display,
            adapter_registry=registry,
        )

        listed = supervisor.list_world_adapters()
        assert [item["mode"] for item in listed] == ["msfs_test"]
        assert supervisor.world_health()["status"] == "stopped"

        status = await supervisor.start_session({"mode": "msfs_test", "airport": "KSEA"})
        assert status["lifecycle"] == "running"
        assert status["mcp_url"] == "http://127.0.0.1:8123/mcp"
        assert status["spectator_url"] == "http://127.0.0.1:8124/frame.jpg"
        assert status["target_label"] == "MSFS Test · KJFK"
        assert commander.bound == ("http://127.0.0.1:8123/mcp", "custom-token")
        assert display.bound == ("http://127.0.0.1:8123/mcp", "custom-token")
        assert supervisor.world_health() == {"ok": True, "status": "running", "detail": "Custom adapter healthy"}

        stopped = await supervisor.stop_session()
        assert stopped["lifecycle"] == "idle"
        assert commander.bound is None
        assert display.bound is None
        assert supervisor.world_health()["status"] == "stopped"
        assert len(log) == 2
        assert log[0].endswith(":KSEA")
        assert log[1].startswith("stop:")

        await supervisor.close()

    asyncio.run(run())


def test_builtin_mujoco_adapter_validates_scene_and_sitl(tmp_path: Path, monkeypatch) -> None:
    ctx, procs = _make_ctx(tmp_path)
    adapter = BuiltinMuJoCoAdapter()

    async def run() -> None:
        with pytest.raises(ValueError, match="unknown 3D scene"):
            await adapter.start(ctx, {"scene": "does_not_exist"})

        monkeypatch.setattr(
            "horus.worlds.builtin.check_assets",
            lambda: {"sitl": type("Asset", (), {"available": False})()},
        )
        with pytest.raises(RuntimeError, match="ArduCopter SITL binary is not installed"):
            await adapter.start(ctx, {"scene": "indoor_sar"})

    try:
        asyncio.run(run())
    finally:
        procs.close()


def test_real_drone_adapter_remote_and_validation(tmp_path: Path) -> None:
    ctx, procs = _make_ctx(tmp_path)
    adapter = RealDroneAdapter()

    async def run() -> None:
        with pytest.raises(ValueError, match="requires mcp_url and mcp_token"):
            await adapter.start(ctx, {"submode": "remote"})

        with pytest.raises(ValueError, match="requires a serial or UDP MAVLink endpoint"):
            await adapter.start(ctx, {"submode": "direct"})

        with pytest.raises(ValueError, match="unknown real_drone submode"):
            await adapter.start(ctx, {"submode": "bluetooth"})

        ctx.settings_store.update_secrets({"REMOTE_MCP_TOKEN": "stored-secret"})
        endpoints = await adapter.start(ctx, {"submode": "remote", "mcp_url": "http://10.0.0.5:8000/mcp"})
        assert endpoints.mcp_url == "http://10.0.0.5:8000/mcp"
        assert endpoints.mcp_token == "stored-secret"
        assert adapter.endpoints() == endpoints
        assert adapter.health(ctx).status == "attached"

        await adapter.stop(ctx)
        assert adapter.endpoints() is None
        assert adapter.health(ctx).status == "stopped"

    try:
        asyncio.run(run())
    finally:
        procs.close()


def test_gazebo_and_gta_adapters_attach_and_health(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("HORUS_MCP_TOKEN", raising=False)
    ctx, procs = _make_ctx(tmp_path)

    async def run() -> None:
        for adapter, prefix in [(GazeboAdapter(), "GAZEBO"), (GtaAdapter(), "GTA")]:
            with pytest.raises(ValueError, match="attach requires mcp_token"):
                await adapter.start(ctx, {"action": "attach"})

            with pytest.raises(ValueError, match="unsupported external sim action"):
                await adapter.start(ctx, {"action": "explode"})

            endpoints = await adapter.start(
                ctx,
                {"action": "attach", "mcp_url": "http://127.0.0.1:8000/mcp", "mcp_token": "tok-1"},
            )
            assert endpoints.mcp_url == "http://127.0.0.1:8000/mcp"
            assert endpoints.mcp_token == "tok-1"
            assert endpoints.target_label.startswith(prefix)
            assert adapter.health(ctx).status == "attached"
            await adapter.stop(ctx)

        # Verify health() detects exited managed child processes as degraded.
        gz = GazeboAdapter()
        procs.spawn("quick_exit", [sys.executable, "-c", "import sys; sys.exit(2)"])
        await asyncio.sleep(0.2)
        health = gz.health(ctx)
        assert health.ok is False
        assert health.status == "degraded"
        assert "quick_exit=2" in health.detail

    try:
        asyncio.run(run())
    finally:
        procs.close()
