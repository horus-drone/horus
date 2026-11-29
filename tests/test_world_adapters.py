"""Unit tests for the unified WorldAdapter interface and StudioSupervisor delegation."""

from __future__ import annotations

import asyncio
import os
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


def test_gazebo_and_gta_container_launch_starts_board_via_env_and_stops_cleanly(tmp_path: Path, monkeypatch) -> None:
    if sys.platform == "win32":
        pytest.skip("POSIX bash container launch test")

    sim_dir = tmp_path / "sim"
    scripts_dir = sim_dir / "scripts"
    bin_dir = tmp_path / "bin"
    scripts_dir.mkdir(parents=True)
    bin_dir.mkdir(parents=True)

    calls_log = tmp_path / "calls.log"
    run_sh = sim_dir / "run.sh"
    run_sh.write_text(
        f"#!/usr/bin/env bash\necho \"run.sh:$*\" >> '{calls_log}'\n",
        encoding="utf-8",
    )
    run_sh.chmod(0o755)

    cam_sh = scripts_dir / "enable_camera_stream.sh"
    cam_sh.write_text(
        f"#!/usr/bin/env bash\necho \"cam:$*\" >> '{calls_log}'\n",
        encoding="utf-8",
    )
    cam_sh.chmod(0o755)

    docker_bin = bin_dir / "docker"
    docker_bin.write_text(
        f"#!/usr/bin/env bash\necho \"docker:$*:TOKEN=${{HORUS_MCP_TOKEN:-}}\" >> '{calls_log}'\nsleep 5\n",
        encoding="utf-8",
    )
    docker_bin.chmod(0o755)

    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ.get('PATH', '')}")
    monkeypatch.setenv("HORUS_SIM_CONTAINER_NAME", "custom-sim")
    monkeypatch.setattr(
        "horus.worlds.base.wait_for_process_port",
        lambda proc, host, port, timeout_s, log_path, label: None,
    )

    ctx, procs = _make_ctx(tmp_path)

    async def run() -> None:
        gz = GazeboAdapter()
        ep = await gz.start(
            ctx,
            {"action": "launch", "world": "horus_indoor.sdf", "mcp_token": "secret-gz-tok"},
        )
        assert ep.mcp_url == "http://127.0.0.1:8000/mcp"
        assert ep.mcp_token == "secret-gz-tok"
        await asyncio.sleep(0.1)
        await gz.stop(ctx)

        gta = GtaAdapter()
        ep_gta = await gta.start(
            ctx,
            {"action": "launch", "mcp_token": "secret-gta-tok"},
        )
        assert ep_gta.mcp_url == "http://127.0.0.1:8000/mcp"
        assert ep_gta.mcp_token == "secret-gta-tok"
        await asyncio.sleep(0.1)
        await gta.stop(ctx)

    try:
        asyncio.run(run())
    finally:
        procs.close()

    lines = calls_log.read_text(encoding="utf-8").splitlines()
    assert "run.sh:start horus_indoor.sdf" in lines
    assert "run.sh:start --gta" in lines
    assert lines.count("run.sh:stop") == 2
    assert any("cam:custom-sim" == line for line in lines)
    assert sum(1 for line in lines if line.startswith("cam:")) == 1

    docker_lines = [line for line in lines if line.startswith("docker:")]
    assert len(docker_lines) == 2
    assert "PYTHONPATH=/horus" in docker_lines[0]
    assert "custom-sim /opt/horus-venv/bin/horus-mcp" in docker_lines[0]
    assert docker_lines[0].endswith(":TOKEN=secret-gz-tok")
    assert "secret-gz-tok" not in docker_lines[0].split(":TOKEN=")[0]
    assert docker_lines[1].endswith(":TOKEN=secret-gta-tok")


def test_resolve_mcp_port_and_token_precedence(tmp_path: Path, monkeypatch) -> None:
    import socket

    from horus.worlds.base import (
        DEFAULT_MCP_PORT,
        allocate_loopback_port,
        preferred_mcp_port,
        resolve_mcp_port,
        resolve_mcp_token,
    )

    monkeypatch.delenv("HORUS_MCP_PORT", raising=False)
    monkeypatch.delenv("HORUS_MCP_TOKEN", raising=False)

    assert preferred_mcp_port() == (DEFAULT_MCP_PORT, False)
    monkeypatch.setattr("horus.worlds.base.is_loopback_port_available", lambda port: port == DEFAULT_MCP_PORT)
    assert resolve_mcp_port() == DEFAULT_MCP_PORT

    # Default port busy -> falls back to ephemeral port.
    monkeypatch.setattr("horus.worlds.base.is_loopback_port_available", lambda _port: False)
    fallback = resolve_mcp_port()
    assert fallback != DEFAULT_MCP_PORT
    assert 1 <= fallback <= 65535

    # Explicit HORUS_MCP_PORT or params["mcp_port"] overrides default and fails if busy.
    monkeypatch.undo()
    monkeypatch.delenv("HORUS_MCP_PORT", raising=False)
    monkeypatch.delenv("HORUS_MCP_TOKEN", raising=False)
    free_port = allocate_loopback_port()
    monkeypatch.setenv("HORUS_MCP_PORT", str(free_port))
    assert preferred_mcp_port() == (free_port, True)
    assert resolve_mcp_port() == free_port

    other_free = allocate_loopback_port()
    assert resolve_mcp_port({"mcp_port": other_free}) == other_free

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as busy_sock:
        busy_sock.bind(("127.0.0.1", 0))
        busy_sock.listen(1)
        busy_port = int(busy_sock.getsockname()[1])
        monkeypatch.setenv("HORUS_MCP_PORT", str(busy_port))
        with pytest.raises(RuntimeError, match=f"Requested MCP port {busy_port} is already in use"):
            resolve_mcp_port()

    with pytest.raises(ValueError, match="HORUS_MCP_PORT must be an integer TCP port"):
        monkeypatch.setenv("HORUS_MCP_PORT", "not-a-port")
        resolve_mcp_port()
    with pytest.raises(ValueError, match="mcp_port must be an integer TCP port"):
        resolve_mcp_port({"mcp_port": 70000})

    # Token precedence: params["mcp_token"] > HORUS_MCP_TOKEN env > persisted Studio secret.
    ctx, procs = _make_ctx(tmp_path)
    try:
        persisted = resolve_mcp_token(ctx)
        assert persisted
        assert resolve_mcp_token(ctx) == persisted
        monkeypatch.setenv("HORUS_MCP_TOKEN", "env-tok")
        assert resolve_mcp_token(ctx) == "env-tok"
        assert resolve_mcp_token(ctx, {"mcp_token": "param-tok"}) == "param-tok"
    finally:
        procs.close()


def test_builtin_and_direct_real_drone_reuse_stable_mcp_url_and_token(tmp_path: Path, monkeypatch) -> None:
    import yaml

    from horus.worlds.base import allocate_loopback_port

    monkeypatch.delenv("HORUS_MCP_TOKEN", raising=False)
    fixed_port = allocate_loopback_port()
    monkeypatch.setenv("HORUS_MCP_PORT", str(fixed_port))

    spawned: list[tuple[str, list[str], dict[str, str] | None]] = []

    class _FakeProc:
        def poll(self) -> None:
            return None

    def fake_spawn(name: str, cmd: list[str], *, cwd=None, env=None, log_path=None):
        spawned.append((name, list(cmd), dict(env) if env is not None else None))
        return _FakeProc()

    # BuiltinMuJoCoAdapter mocks
    sitl_bin = tmp_path / "arducopter"
    sitl_bin.write_text("", encoding="utf-8")
    parm_file = tmp_path / "copter.parm"
    parm_file.write_text("", encoding="utf-8")
    monkeypatch.setattr(
        "horus.worlds.builtin.check_assets",
        lambda: {"sitl": type("Asset", (), {"available": True})()},
    )
    monkeypatch.setattr("horus.worlds.builtin.assets_ready", lambda _a: True)
    monkeypatch.setattr("horus.worlds.builtin.resolve_sitl_binary", lambda: (sitl_bin, parm_file))
    monkeypatch.setattr("horus.worlds.builtin.resolve_default_parm", lambda _b, d: d / "default.parm")
    monkeypatch.setattr("horus.worlds.builtin.compose_sitl_parms", lambda _s, p: p)
    monkeypatch.setattr(
        "horus.worlds.builtin.resolve_model_paths",
        lambda: {"yolov8n": None, "reid": None},
    )
    monkeypatch.setattr("horus.worlds.builtin.wait_for_process_port", lambda *a, **k: None)
    monkeypatch.setattr("horus.worlds.real_drone.wait_for_tcp_port", lambda *a, **k: True)

    async def run() -> None:
        store = StudioSettingsStore(tmp_path / "cfg")

        procs1 = ProcessGroup()
        monkeypatch.setattr(procs1, "spawn", fake_spawn)
        ctx1 = WorldContext(
            run_id="run_1",
            run_dir=tmp_path / "run_1",
            procs=procs1,
            settings_store=store,
            cwd=tmp_path,
        )
        ep1 = await BuiltinMuJoCoAdapter().start(ctx1, {"scene": "indoor_sar"})
        assert ep1.mcp_url == f"http://127.0.0.1:{fixed_port}/mcp"
        cfg1 = yaml.safe_load((ctx1.run_dir / "horus_studio.yaml").read_text(encoding="utf-8"))
        assert cfg1["server"]["port"] == fixed_port
        mcp_spawn1 = next(item for item in spawned if item[0] == "mcp")
        assert mcp_spawn1[2] is not None
        assert mcp_spawn1[2]["HORUS_MCP_TOKEN"] == ep1.mcp_token

        # Second BuiltinMuJoCoAdapter start reuses exact same URL and token.
        procs2 = ProcessGroup()
        monkeypatch.setattr(procs2, "spawn", fake_spawn)
        ctx2 = WorldContext(
            run_id="run_2",
            run_dir=tmp_path / "run_2",
            procs=procs2,
            settings_store=store,
            cwd=tmp_path,
        )
        ep2 = await BuiltinMuJoCoAdapter().start(ctx2, {"scene": "indoor_sar"})
        assert ep2.mcp_url == ep1.mcp_url
        assert ep2.mcp_token == ep1.mcp_token

        # Direct real_drone submode also binds the same fixed port and token.
        procs3 = ProcessGroup()
        monkeypatch.setattr(procs3, "spawn", fake_spawn)
        ctx3 = WorldContext(
            run_id="run_3",
            run_dir=tmp_path / "run_3",
            procs=procs3,
            settings_store=store,
            cwd=tmp_path,
        )
        ep3 = await RealDroneAdapter().start(
            ctx3,
            {"submode": "direct", "mavlink_connection": "udp:127.0.0.1:14550"},
        )
        assert ep3.mcp_url == ep1.mcp_url
        assert ep3.mcp_token == ep1.mcp_token
        cfg3 = yaml.safe_load((ctx3.run_dir / "horus_real.yaml").read_text(encoding="utf-8"))
        assert cfg3["server"]["port"] == fixed_port

        # Disabling YOLO and ReID writes detector_model="none" and embedding_model="color_histogram".
        from horus.studio.settings import StudioSettings

        store.save_settings(
            StudioSettings(perception_yolo_enabled=False, perception_reid_enabled=False)
        )
        monkeypatch.setattr(
            "horus.worlds.builtin.resolve_model_paths",
            lambda: {"yolov8n": tmp_path / "yolov8n.onnx", "reid": tmp_path / "reid.onnx"},
        )
        monkeypatch.setattr(
            "horus.worlds.real_drone.resolve_model_paths",
            lambda: {"yolov8n": tmp_path / "yolov8n.onnx", "reid": tmp_path / "reid.onnx"},
        )
        procs4 = ProcessGroup()
        monkeypatch.setattr(procs4, "spawn", fake_spawn)
        ctx4 = WorldContext(
            run_id="run_4",
            run_dir=tmp_path / "run_4",
            procs=procs4,
            settings_store=store,
            cwd=tmp_path,
        )
        await BuiltinMuJoCoAdapter().start(ctx4, {"scene": "indoor_sar"})
        cfg4 = yaml.safe_load((ctx4.run_dir / "horus_studio.yaml").read_text(encoding="utf-8"))
        assert cfg4["perception"]["detector_model"] == "none"
        assert cfg4["perception"]["embedding_model"] == "color_histogram"

    asyncio.run(run())


def test_gazebo_and_gta_launch_reuse_persisted_mcp_token(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("HORUS_MCP_TOKEN", raising=False)
    captured_tokens: list[str] = []

    async def fake_launch(ctx: WorldContext, run_args, mcp_token: str, *, camera_stream: bool):
        captured_tokens.append(mcp_token)
        return ["echo", "stop"]

    monkeypatch.setattr("horus.worlds.gazebo.launch_sim_container", fake_launch)
    monkeypatch.setattr("horus.worlds.gta.launch_sim_container", fake_launch)
    monkeypatch.setattr(os, "name", "posix")

    ctx, procs = _make_ctx(tmp_path)

    async def run() -> None:
        ep_gz = await GazeboAdapter().start(ctx, {"action": "launch"})
        ep_gta = await GtaAdapter().start(ctx, {"action": "launch"})
        assert ep_gz.mcp_token
        assert ep_gta.mcp_token == ep_gz.mcp_token
        assert captured_tokens == [ep_gz.mcp_token, ep_gz.mcp_token]

    try:
        asyncio.run(run())
    finally:
        procs.close()
