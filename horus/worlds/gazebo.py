"""Gazebo Harmonic + Docker SITL world adapter."""

from __future__ import annotations

import asyncio
import os
import secrets
import shutil
from typing import Any, Mapping

from horus.world.sitl import wait_for_tcp_port
from horus.worlds.base import (
    WorldAdapter,
    WorldCapabilities,
    WorldContext,
    WorldEndpoints,
    run_external_stop_command,
)


class GazeboAdapter(WorldAdapter):
    """Adapter for attaching to or launching the Gazebo Harmonic simulation container."""

    mode = "gazebo"

    def __init__(self) -> None:
        super().__init__()
        self._stop_cmd: list[str] | None = None

    def capabilities(self) -> WorldCapabilities:
        return WorldCapabilities(
            mode=self.mode,
            title="Gazebo Harmonic",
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
                raise ValueError("GAZEBO attach requires mcp_token or HORUS_MCP_TOKEN")
            self._stop_cmd = None
            self._endpoints = WorldEndpoints(
                mcp_url=mcp_url,
                mcp_token=token,
                target_label=f"GAZEBO · {mcp_url}",
            )
            return self._endpoints

        if action != "launch":
            raise ValueError(f"unsupported external sim action {action!r}")

        run_sh = ctx.cwd / "sim" / "run.sh"
        if not run_sh.is_file():
            raise RuntimeError("sim/run.sh not found; run HORUS from the repo checkout or use Attach mode.")
        if shutil.which("docker") is None:
            raise RuntimeError("Docker CLI not found on PATH; cannot launch local Gazebo container.")

        argv = ["bash", str(run_sh), "start"]
        if params.get("gui"):
            argv.append("--gui")
        if params.get("procedural"):
            argv.append("--procedural")
            if params.get("kind") in {"forest", "urban"}:
                argv.extend(["--kind", str(params["kind"])])
            if params.get("seed") is not None:
                argv.extend(["--seed", str(int(params["seed"]))])
        elif params.get("world"):
            argv.append(str(params["world"]))

        ctx.run_dir.mkdir(parents=True, exist_ok=True)
        mcp_token = str(params.get("mcp_token") or os.environ.get("HORUS_MCP_TOKEN") or secrets.token_urlsafe(24))
        env = {**os.environ, "HORUS_MCP_TOKEN": mcp_token}
        self._stop_cmd = ["bash", str(run_sh), "stop"]
        ctx.procs.spawn("gazebo_sim", argv, cwd=str(ctx.cwd), env=env, log_path=str(ctx.run_dir / "gazebo.log"))
        if not await asyncio.to_thread(wait_for_tcp_port, "127.0.0.1", 8000, 60.0):
            raise RuntimeError("Gazebo Drone board did not open tcp:127.0.0.1:8000 within 60s (check gazebo.log)")

        self._endpoints = WorldEndpoints(
            mcp_url="http://127.0.0.1:8000/mcp",
            mcp_token=mcp_token,
            target_label=f"Gazebo · {params.get('world') or 'default'}",
        )
        return self._endpoints

    async def stop(self, ctx: WorldContext) -> None:
        await super().stop(ctx)
        if self._stop_cmd is not None:
            cmd, self._stop_cmd = self._stop_cmd, None
            await run_external_stop_command(cmd, ctx.cwd)
