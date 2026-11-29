"""Real-drone hardware world adapter (remote companion board or direct FC link)."""

from __future__ import annotations

import asyncio
import os
import sys
from typing import Any, Mapping

import yaml

from horus.world.sitl import wait_for_tcp_port
from horus.worlds.base import (
    WorldAdapter,
    WorldCapabilities,
    WorldContext,
    WorldEndpoints,
    child_log_env,
    resolve_mcp_port,
    resolve_mcp_token,
)


class RealDroneAdapter(WorldAdapter):
    """Adapter for connecting Studio to a real companion board or direct flight controller."""

    mode = "real_drone"

    def capabilities(self) -> WorldCapabilities:
        return WorldCapabilities(
            mode=self.mode,
            title="Real Drone (Companion / Direct FC)",
            supports_spectator_3d=False,
            supports_gimbal=True,
            supports_tof=True,
            supports_tiled_map=False,
            supports_local_launch=True,
            supports_remote_attach=True,
        )

    async def start(self, ctx: WorldContext, params: Mapping[str, Any]) -> WorldEndpoints:
        submode = str(params.get("submode") or "remote").strip().lower()
        if submode == "remote":
            mcp_url = str(params.get("mcp_url") or "").strip()
            token = (
                str(params.get("mcp_token") or "").strip()
                or ctx.settings_store.get_secret("REMOTE_MCP_TOKEN")
                or ""
            )
            if not mcp_url or not token:
                raise ValueError("Remote companion board requires mcp_url and mcp_token")
            self._endpoints = WorldEndpoints(
                mcp_url=mcp_url,
                mcp_token=token,
                target_label=f"Companion · {mcp_url}",
            )
            return self._endpoints

        if submode == "direct":
            endpoint = str(params.get("mavlink_connection") or "").strip()
            if not endpoint:
                raise ValueError("Direct flight controller requires a serial or UDP MAVLink endpoint")
            baud = int(params.get("baud", 115200))
            camera_source = params.get("camera_source")
            gimbal_conn = params.get("gimbal_connection") or None
            mcp_port = resolve_mcp_port(params)
            mcp_token = resolve_mcp_token(ctx, params)
            ctx.run_dir.mkdir(parents=True, exist_ok=True)
            cfg_data: dict[str, Any] = {
                "flight": {"connection": endpoint, "baud": baud},
                "gimbal": {"connection": gimbal_conn},
                "perception": {"enabled": bool(camera_source), "source": str(camera_source or "0")},
                "server": {"host": "127.0.0.1", "port": mcp_port, "auth_token_env": "HORUS_MCP_TOKEN"},
            }
            cfg_path = ctx.run_dir / "horus_real.yaml"
            cfg_path.write_text(yaml.safe_dump(cfg_data, sort_keys=False), encoding="utf-8")
            env = child_log_env({**os.environ, "HORUS_CONFIG": str(cfg_path), "HORUS_MCP_TOKEN": mcp_token})
            cmd = [sys.executable, "-m", "horus.mcp_server.server"]
            if not camera_source:
                cmd.append("--no-perception")
            ctx.procs.spawn("mcp", cmd, cwd=str(ctx.cwd), env=env, log_path=str(ctx.run_dir / "mcp.log"))
            if not await asyncio.to_thread(wait_for_tcp_port, "127.0.0.1", mcp_port, 30.0):
                raise RuntimeError("Local Drone board failed to connect to flight controller")
            mcp_url = f"http://127.0.0.1:{mcp_port}/mcp"
            self._endpoints = WorldEndpoints(
                mcp_url=mcp_url,
                mcp_token=mcp_token,
                target_label=f"Direct FC · {endpoint}",
                mavlink_url=endpoint,
                camera_url=str(camera_source) if camera_source else None,
                gimbal_url=str(gimbal_conn) if gimbal_conn else None,
            )
            return self._endpoints

        raise ValueError(f"unknown real_drone submode {submode!r}")
