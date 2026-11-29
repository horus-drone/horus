"""Gazebo Harmonic + Docker SITL world adapter."""

from __future__ import annotations

import os
import secrets
from typing import Any, Mapping

from horus.worlds.base import (
    WorldAdapter,
    WorldCapabilities,
    WorldContext,
    WorldEndpoints,
    launch_sim_container,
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

        run_args: list[str] = []
        if params.get("gui"):
            run_args.append("--gui")
        if params.get("procedural"):
            run_args.append("--procedural")
            if params.get("kind") in {"forest", "urban"}:
                run_args.extend(["--kind", str(params["kind"])])
            if params.get("seed") is not None:
                run_args.extend(["--seed", str(int(params["seed"]))])
        elif params.get("world"):
            run_args.append(str(params["world"]))

        mcp_token = str(params.get("mcp_token") or os.environ.get("HORUS_MCP_TOKEN") or secrets.token_urlsafe(24))
        self._stop_cmd = ["bash", str(ctx.cwd / "sim" / "run.sh"), "stop"]
        self._stop_cmd = await launch_sim_container(ctx, run_args, mcp_token, camera_stream=True)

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
