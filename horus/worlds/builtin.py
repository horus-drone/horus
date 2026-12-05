"""Built-in Python/MuJoCo 3D + ArduCopter SITL world adapter."""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
import sys
from typing import Any, Mapping

import yaml

from horus.bootstrap import (
    assets_ready,
    check_assets,
    preferred_linux_mujoco_gl,
    resolve_model_paths,
    resolve_sitl_binary,
)
from horus.studio.settings import StudioSettings
from horus.world.scenes import DRONE_CAMERA_HFOV_DEG, SCENE_NAMES, SCENE_SPECS
from horus.world.sitl import compose_sitl_parms, resolve_default_parm
from horus.worlds.base import (
    WorldAdapter,
    WorldCapabilities,
    WorldContext,
    WorldEndpoints,
    allocate_loopback_port,
    allocate_udp_port,
    child_log_env,
    resolve_mcp_port,
    resolve_mcp_token,
    wait_for_process_port,
)

# Autonomous Vision Mode loads SAM 2.1 + Depth Anything 3 before the Drone board binds its
# HTTP port, and a cold CUDA load can take well over a minute. Classic mode binds in a few
# seconds, so this only affects the autonomy path.
MCP_BOARD_START_TIMEOUT_S = 150.0


def builtin_sim_config(
    st: StudioSettings,
    *,
    scene: str,
    mavlink_port: int,
    gimbal_port: int,
    camera_port: int,
    mcp_port: int,
    map_dir: Path,
    yolo_path: str,
    reid_path: str,
) -> dict[str, Any]:
    """The Drone board config of a Built-in 3D session; `load_config` must accept every key."""
    return {
        "flight": {"connection": f"tcp:127.0.0.1:{mavlink_port}"},
        "gimbal": {"connection": f"udpin:127.0.0.1:{gimbal_port}"},
        "executor": {
            "control_hz": st.executor_control_hz,
            "speed_m_s": st.flight_speed_m_s if scene != "indoor_sar" else min(st.flight_speed_m_s, 2.0),
            "vertical_speed_m_s": st.vertical_speed_m_s,
            "turn_rate_deg_s": st.turn_rate_deg_s,
            "arrival_tolerance_m": st.arrival_tolerance_m,
            "command_ttl_s": st.command_ttl_s,
            "default_gimbal_pitch_deg": st.default_gimbal_pitch_deg,
            "camera_horizontal_fov_deg": DRONE_CAMERA_HFOV_DEG,
            "link_loss_rth_delay_s": st.link_loss_rth_delay_s,
            "telemetry_max_age_s": st.telemetry_max_age_s,
            "precision_landing_stall_s": st.precision_landing_stall_s,
        },
        "perception": {
            "enabled": True,
            # Studio's switch is on/off; the board's modes are full, track_only and none.
            "point_compensation": "full" if st.perception_point_compensation else "none",
            "source": f"sim://127.0.0.1:{camera_port}",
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
        "map": {"provider": "gta", "data_path": str(map_dir)},
    }


class BuiltinMuJoCoAdapter(WorldAdapter):
    """Adapter for HORUS's cross-platform Built-in 3D MuJoCo + ArduCopter SITL world."""

    mode = "builtin_sim"

    def capabilities(self) -> WorldCapabilities:
        return WorldCapabilities(
            mode=self.mode,
            title="Built-in 3D (MuJoCo)",
            supports_spectator_3d=True,
            supports_gimbal=True,
            supports_tof=True,
            supports_tiled_map=True,
            supports_local_launch=True,
            supports_remote_attach=False,
        )

    async def start(self, ctx: WorldContext, params: Mapping[str, Any]) -> WorldEndpoints:
        scene = str(params.get("scene") or "indoor_sar").strip()
        if scene not in SCENE_NAMES:
            raise ValueError(f"unknown 3D scene {scene!r}")
        seed = int(params.get("seed", 42))

        assets = check_assets()
        if not assets["sitl"].available:
            raise RuntimeError(
                "ArduCopter SITL binary is not installed yet. Click 'Download Assets' or run `horus setup`."
            )
        _ = assets_ready(assets)

        ctx.run_dir.mkdir(parents=True, exist_ok=True)
        map_dir = ctx.run_dir / "map_tiles"

        mavlink_port = allocate_loopback_port()
        range_port = allocate_loopback_port()
        camera_port = allocate_loopback_port()
        spectator_port = allocate_loopback_port()
        mcp_port = resolve_mcp_port(params)
        json_port = allocate_udp_port()
        json_in_port = allocate_udp_port()
        while json_in_port == json_port:
            json_in_port = allocate_udp_port()
        gimbal_port = allocate_udp_port()
        mcp_token = resolve_mcp_token(ctx, params)

        world_env = child_log_env(os.environ)
        gl = preferred_linux_mujoco_gl()
        if gl is not None:
            world_env.setdefault("MUJOCO_GL", gl)

        world_cmd = [
            sys.executable,
            "-m",
            "horus.world",
            "--scene",
            scene,
            "--seed",
            str(seed),
            "--run-dir",
            str(ctx.run_dir),
            "--json-port",
            str(json_port),
            "--camera-port",
            str(camera_port),
            "--spectator-port",
            str(spectator_port),
            "--gimbal-port",
            str(gimbal_port),
            "--range-port",
            str(range_port),
            "--map-dir",
            str(map_dir),
        ]
        world_log = ctx.run_dir / "world.log"
        world_proc = ctx.procs.spawn(
            "world",
            world_cmd,
            cwd=str(ctx.cwd),
            env=world_env,
            log_path=str(world_log),
        )
        await asyncio.to_thread(
            wait_for_process_port,
            world_proc,
            "127.0.0.1",
            camera_port,
            25.0,
            world_log,
            "Built-in 3D world camera stream",
        )

        sitl_bin, bundle_parm = resolve_sitl_binary()
        sitl_dir = ctx.run_dir / "sitl"
        sitl_dir.mkdir(parents=True, exist_ok=True)
        default_parm = resolve_default_parm(bundle_parm, sitl_dir)
        overrides_parm = compose_sitl_parms(scene, sitl_dir / "sitl-overrides.parm")
        sitl_cmd = [
            str(sitl_bin),
            "-S",
            "-I0",
            "--home",
            "-35.363262,149.165237,584.0,0.0",
            "--model",
            "JSON:127.0.0.1",
            "--sim-port-out",
            str(json_port),
            "--sim-port-in",
            str(json_in_port),
            "--speedup",
            "1",
            "--slave",
            "0",
            "--defaults",
            f"{default_parm},{overrides_parm}",
            "--serial0",
            f"tcp:{mavlink_port}:wait",
            "--serial2",
            f"tcp:{range_port}",
        ]
        sitl_log = ctx.run_dir / "sitl.log"
        sitl_proc = ctx.procs.spawn("sitl", sitl_cmd, cwd=str(sitl_dir), log_path=str(sitl_log))
        await asyncio.to_thread(
            wait_for_process_port,
            sitl_proc,
            "127.0.0.1",
            mavlink_port,
            25.0,
            sitl_log,
            "ArduCopter SITL",
            sitl_serial=True,
        )

        st = ctx.settings_store.load_settings()
        models = resolve_model_paths()
        yolo_path = str(models["yolov8n"]) if (st.perception_yolo_enabled and models["yolov8n"]) else "none"
        reid_path = str(models["reid"]) if (st.perception_reid_enabled and models["reid"]) else "color_histogram"
        cfg_data = builtin_sim_config(
            st,
            scene=scene,
            mavlink_port=mavlink_port,
            gimbal_port=gimbal_port,
            camera_port=camera_port,
            mcp_port=mcp_port,
            map_dir=map_dir,
            yolo_path=yolo_path,
            reid_path=reid_path,
        )
        cfg_path = ctx.run_dir / "horus_studio.yaml"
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
        env = child_log_env(
            {
                **os.environ,
                "HORUS_CONFIG": str(cfg_path),
                "HORUS_MCP_TOKEN": mcp_token,
                "HORUS_RUN_DIR": str(ctx.run_dir / "mcp_run"),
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
            }
        )
        mcp_cmd = [sys.executable, "-m", "horus.mcp_server.server"]
        mcp_log = ctx.run_dir / "mcp.log"
        mcp_proc = ctx.procs.spawn("mcp", mcp_cmd, cwd=str(ctx.cwd), env=env, log_path=str(mcp_log))
        await asyncio.to_thread(
            wait_for_process_port,
            mcp_proc,
            "127.0.0.1",
            mcp_port,
            MCP_BOARD_START_TIMEOUT_S,
            mcp_log,
            "Drone board (horus-mcp)",
        )

        self._endpoints = WorldEndpoints(
            mcp_url=f"http://127.0.0.1:{mcp_port}/mcp",
            mcp_token=mcp_token,
            target_label=f"Built-in 3D · {SCENE_SPECS[scene].title}",
            scene=scene,
            spectator_url=f"http://127.0.0.1:{spectator_port}/frame.jpg",
            mavlink_url=f"tcp:127.0.0.1:{mavlink_port}",
            camera_url=f"sim://127.0.0.1:{camera_port}",
            gimbal_url=f"udpin:127.0.0.1:{gimbal_port}",
        )
        return self._endpoints
