"""Real-drone hardware world adapter (remote companion board or direct FC link)."""

from __future__ import annotations

import asyncio
import os
import sys
from typing import Any, Mapping

import yaml

from horus.bootstrap import resolve_model_paths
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
            st = ctx.settings_store.load_settings()
            models = resolve_model_paths()
            yolo_path = str(models["yolov8n"]) if (st.perception_yolo_enabled and models["yolov8n"]) else "none"
            reid_path = str(models["reid"]) if (st.perception_reid_enabled and models["reid"]) else "color_histogram"
            cfg_data: dict[str, Any] = {
                "flight": {"connection": endpoint, "baud": baud},
                "gimbal": {"connection": gimbal_conn},
                "executor": {
                    "control_hz": st.executor_control_hz,
                    "speed_m_s": st.flight_speed_m_s,
                    "vertical_speed_m_s": st.vertical_speed_m_s,
                    "turn_rate_deg_s": st.turn_rate_deg_s,
                    "arrival_tolerance_m": st.arrival_tolerance_m,
                    "command_ttl_s": st.command_ttl_s,
                    "default_gimbal_pitch_deg": st.default_gimbal_pitch_deg,
                    "camera_horizontal_fov_deg": st.camera_hfov_deg,
                    "link_loss_rth_delay_s": st.link_loss_rth_delay_s,
                    "telemetry_max_age_s": st.telemetry_max_age_s,
                    "precision_landing_stall_s": st.precision_landing_stall_s,
                },
                "perception": {
                    "enabled": bool(camera_source),
                    "point_compensation": "full" if st.perception_point_compensation else "none",
                    "source": str(camera_source or "0"),
                    "detector_model": yolo_path,
                    "embedding_model": reid_path,
                    "max_fps": st.camera_max_fps,
                    "detector_max_fps": st.detector_max_fps,
                    "open_vocab_hz": st.open_vocab_hz,
                    "ring_buffer_s": st.perception_ring_buffer_s,
                    "render_width_px": st.perception_render_width_px,
                    "grounder_url": st.grounder_url or None,
                },
                "server": {"host": "127.0.0.1", "port": mcp_port, "auth_token_env": "HORUS_MCP_TOKEN"},
            }
            cfg_path = ctx.run_dir / "horus_real.yaml"
            cfg_path.write_text(yaml.safe_dump(cfg_data, sort_keys=False), encoding="utf-8")
            from horus.autonomy.key_manager import resolve_gemini_key, resolve_moondream_key

            resolved_gemini = resolve_gemini_key(ctx.settings_store).api_key
            resolved_moondream = resolve_moondream_key(ctx.settings_store).api_key
            secrets_map = ctx.settings_store.load_secrets()
            resolved_local_key = (
                secrets_map.get("AUTONOMY_LOCAL_API_KEY")
                or secrets_map.get("ROBOTICS_LOCAL_API_KEY")
                or ""
            ).strip()
            env = child_log_env({
                **os.environ,
                "HORUS_CONFIG": str(cfg_path),
                "HORUS_MCP_TOKEN": mcp_token,
                "HORUS_CONTROL_SYSTEM": st.control_system,
                "HORUS_GROUNDING_PROVIDER": st.autonomy_grounding_provider,
                "HORUS_SAM2_SIZE": st.autonomy_sam2_size,
                "HORUS_DEPTH_PROCESS_RES": str(st.depth_process_res),
                "HORUS_AUTONOMY_LOCAL_MODE": st.autonomy_local_mode,
                "HORUS_AUTONOMY_LOCAL_MODEL_DIR": st.autonomy_local_model_dir,
                "HORUS_AUTONOMY_LOCAL_BASE_URL": st.autonomy_local_base_url,
                "HORUS_AUTONOMY_LOCAL_MODEL": st.autonomy_local_model,
                "HORUS_AUTONOMY_LOCAL_COORD_FORMAT": st.autonomy_local_coord_format,
                "HORUS_GEMINI_MAX_CALLS_SKILL": str(st.autonomy_max_calls_per_skill),
                "HORUS_GEMINI_MAX_CALLS_MISSION": str(st.autonomy_max_calls_per_mission),
                "HORUS_REANCHOR_COOLDOWN_S": str(st.autonomy_reanchor_cooldown_s),
                "HORUS_VERIFY_INTERVAL_S": str(st.autonomy_verify_interval_s),
                **({"HORUS_CUSTOM_PROMPT_CLASSIC": st.custom_system_prompt_classic} if st.custom_system_prompt_classic else {}),
                **({"HORUS_CUSTOM_PROMPT_AUTONOMY": st.custom_system_prompt_autonomy} if st.custom_system_prompt_autonomy else {}),
                **({"GEMINI_API_KEY": resolved_gemini} if resolved_gemini else {}),
                **({"MOONDREAM_API_KEY": resolved_moondream} if resolved_moondream else {}),
                **({"AUTONOMY_LOCAL_API_KEY": resolved_local_key} if resolved_local_key else {}),
            })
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
