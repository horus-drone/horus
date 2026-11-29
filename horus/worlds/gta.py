"""GTA V + HorusGta.dll JSON physics world adapter."""

from __future__ import annotations

import asyncio
import os
import secrets
import shutil
import sys
from typing import Any, Mapping

from horus.bootstrap import resolve_sitl_binary
from horus.world.sitl import compose_sitl_parms, resolve_default_parm, wait_for_tcp_port
from horus.worlds.base import (
    WorldAdapter,
    WorldCapabilities,
    WorldContext,
    WorldEndpoints,
    child_log_env,
    run_external_stop_command,
)


class GtaAdapter(WorldAdapter):
    """Adapter for attaching to or launching GTA V (Windows native or Linux container)."""

    mode = "gta"

    def __init__(self) -> None:
        super().__init__()
        self._stop_cmd: list[str] | None = None

    def capabilities(self) -> WorldCapabilities:
        return WorldCapabilities(
            mode=self.mode,
            title="GTA V (Physical Collisions)",
            supports_spectator_3d=False,
            supports_gimbal=True,
            supports_tof=True,
            supports_tiled_map=True,
            supports_local_launch=True,
            supports_remote_attach=True,
        )

    async def start(self, ctx: WorldContext, params: Mapping[str, Any]) -> WorldEndpoints:
        action = str(params.get("action") or "attach").strip().lower()
        if action == "attach":
            mcp_url = str(params.get("mcp_url") or "http://127.0.0.1:8000/mcp").strip()
            token = str(params.get("mcp_token") or os.environ.get("HORUS_MCP_TOKEN") or "").strip()
            if not token:
                raise ValueError("GTA attach requires mcp_token or HORUS_MCP_TOKEN")
            self._stop_cmd = None
            self._endpoints = WorldEndpoints(
                mcp_url=mcp_url,
                mcp_token=token,
                target_label=f"GTA · {mcp_url}",
            )
            return self._endpoints

        if action != "launch":
            raise ValueError(f"unsupported external sim action {action!r}")

        ctx.run_dir.mkdir(parents=True, exist_ok=True)
        mcp_token = str(params.get("mcp_token") or os.environ.get("HORUS_MCP_TOKEN") or secrets.token_urlsafe(24))
        self._stop_cmd = None

        if os.name == "nt":
            sitl_bin, bundle_parm = resolve_sitl_binary()
            sitl_dir = ctx.run_dir / "sitl"
            sitl_dir.mkdir(parents=True, exist_ok=True)
            default_parm = resolve_default_parm(bundle_parm, sitl_dir)
            overrides = compose_sitl_parms("outdoor", sitl_dir / "sitl-overrides.parm")
            gta_addr = str(params.get("gta_host") or "127.0.0.1").strip()
            ctx.procs.spawn(
                "gta_sitl",
                [
                    str(sitl_bin),
                    "-S",
                    "-I0",
                    "--model",
                    f"JSON:{gta_addr}",
                    "--defaults",
                    f"{default_parm},{overrides}",
                    "--serial0",
                    "tcp:127.0.0.1:5760:wait",
                    "--serial2",
                    "tcp:127.0.0.1:5763",
                ],
                cwd=str(sitl_dir),
                log_path=str(ctx.run_dir / "sitl.log"),
            )
            if not await asyncio.to_thread(wait_for_tcp_port, "127.0.0.1", 5760, 25.0):
                raise RuntimeError("GTA ArduCopter.exe did not open tcp:127.0.0.1:5760")
            ctx.procs.spawn(
                "gta_gimbal",
                [
                    sys.executable,
                    "-m",
                    "horus.gimbal.gta",
                    "--mavlink",
                    "udpout:127.0.0.1:14600",
                    "--mod",
                    f"{gta_addr}:5613",
                    "--listen",
                    "127.0.0.1:5614",
                ],
                cwd=str(ctx.cwd),
                env=child_log_env(os.environ),
                log_path=str(ctx.run_dir / "gimbal.log"),
            )
            ctx.procs.spawn(
                "gta_tof",
                [
                    sys.executable,
                    "-m",
                    "horus.tof_bridge.gta",
                    "--listen",
                    "127.0.0.1:5612",
                    "--mavlink",
                    "tcp:127.0.0.1:5763",
                ],
                cwd=str(ctx.cwd),
                env=child_log_env(os.environ),
                log_path=str(ctx.run_dir / "tof.log"),
            )
            cfg_path = ctx.cwd / "config" / "horus_gta.yaml"
            env = child_log_env({**os.environ, "HORUS_CONFIG": str(cfg_path), "HORUS_MCP_TOKEN": mcp_token})
            ctx.procs.spawn(
                "gta_mcp",
                [sys.executable, "-m", "horus.mcp_server.server"],
                cwd=str(ctx.cwd),
                env=env,
                log_path=str(ctx.run_dir / "mcp.log"),
            )
            if not await asyncio.to_thread(wait_for_tcp_port, "127.0.0.1", 8000, 30.0):
                raise RuntimeError("GTA Drone board did not open tcp:127.0.0.1:8000")
        else:
            run_sh = ctx.cwd / "sim" / "run.sh"
            if not run_sh.is_file() or shutil.which("docker") is None:
                raise RuntimeError("Linux GTA launch requires Docker + sim/run.sh (or use Attach mode).")
            env = {**os.environ, "HORUS_MCP_TOKEN": mcp_token}
            self._stop_cmd = ["bash", str(run_sh), "stop"]
            ctx.procs.spawn(
                "gta_sim",
                ["bash", str(run_sh), "start", "--gta"],
                cwd=str(ctx.cwd),
                env=env,
                log_path=str(ctx.run_dir / "gta.log"),
            )
            if not await asyncio.to_thread(wait_for_tcp_port, "127.0.0.1", 8000, 60.0):
                raise RuntimeError("GTA Drone board did not open tcp:127.0.0.1:8000 within 60s")

        self._endpoints = WorldEndpoints(
            mcp_url="http://127.0.0.1:8000/mcp",
            mcp_token=mcp_token,
            target_label="GTA V · Physical Collisions",
        )
        return self._endpoints

    async def stop(self, ctx: WorldContext) -> None:
        await super().stop(ctx)
        if self._stop_cmd is not None:
            cmd, self._stop_cmd = self._stop_cmd, None
            await run_external_stop_command(cmd, ctx.cwd)
