"""Operator Studio session supervisor: manages one active drone world or hardware link."""

from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import logging
import os
from pathlib import Path
import shutil
import sys
from typing import Any, Callable, Mapping
from uuid import uuid4

import httpx

from horus.bootstrap import assets_ready, check_assets, ensure_assets
from horus.logging import unwrap_exception
from horus.mcp_client import open_session
from horus.paths import default_grounder_hf_dir, default_runs_dir, detect_project_root
from horus.studio.benchmarks import BenchmarkStudio
from horus.studio.capabilities import check_capabilities
from horus.studio.link_shaper import LinkShaper
from horus.studio.mcp_configs import generate_mcp_configs
from horus.studio.preflight import list_serial_ports, run_preflight
from horus.studio.proc import ProcessGroup
from horus.studio.settings import StudioSettings, StudioSettingsStore, test_ai_connection
from horus.world.scenes import SCENE_SPECS
from horus.worlds import (
    WorldAdapter,
    WorldAdapterRegistry,
    WorldContext,
    WorldHealth,
    builtin_sim_config,
    default_world_registry,
)
from horus.worlds.base import child_log_env, preferred_mcp_port

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class StudioState:
    lifecycle: str = "idle"  # idle | bootstrapping | starting | running | stopping | error
    mode: str = "none"  # none | builtin_sim | real_drone | gazebo | gta
    scene: str | None = None
    target_label: str = "No active drone session"
    run_id: str | None = None
    mcp_url: str | None = None
    spectator_url: str | None = None
    error: str | None = None
    rtf: float | None = None


class StudioSupervisor:
    """Supervises at most one active HORUS session and hot-binds `HorusCommander` + `DisplayReader`."""

    def __init__(
        self,
        *,
        settings_store: StudioSettingsStore | None = None,
        link_shaper: LinkShaper | None = None,
        runs_root: Path | None = None,
        publish_event: Callable[[Mapping[str, Any]], Any] | None = None,
        commander: Any = None,
        display: Any = None,
        session_opener: Callable[[str, str], Any] = open_session,
        adapter_registry: WorldAdapterRegistry | None = None,
        bench_studio: BenchmarkStudio | None = None,
    ) -> None:
        self.settings_store = settings_store or StudioSettingsStore()
        self.link_shaper = link_shaper or LinkShaper()
        self.bench = bench_studio or BenchmarkStudio(
            publish=self._emit_event,
            session_active=lambda: self._state.lifecycle != "idle",
        )
        self.runs_root = Path(runs_root) if runs_root is not None else default_runs_dir()
        self.publish_event = publish_event
        self.commander = commander
        self.display = display
        self._session_opener = session_opener
        self._adapters = adapter_registry or default_world_registry()

        self._lock = asyncio.Lock()
        self._procs = ProcessGroup()
        self._grounder_procs = ProcessGroup()
        self._grounder_url: str | None = None
        self._grounder_backend: str | None = None
        self._active_adapter: WorldAdapter | None = None
        self._active_world_ctx: WorldContext | None = None
        self._state = StudioState()
        self._active_mcp_token: str | None = None
        self._last_start_params: dict[str, Any] | None = None
        self._bootstrap_task: asyncio.Task[Any] | None = None
        self._http_client = httpx.AsyncClient(timeout=3.0)
        self._studio_port: int = 8765
        self._phone_token: str | None = None
        self._lan_ip: str | None = None
        self._tls_enabled: bool = False

    def set_control_endpoint(
        self,
        port: int,
        phone_token: str | None,
        *,
        lan_ip: str | None = None,
        tls_enabled: bool = False,
    ) -> None:
        self._studio_port = int(port)
        self._phone_token = phone_token
        self._lan_ip = lan_ip
        self._tls_enabled = bool(tls_enabled)

    def bind_commander_and_display(self, commander: Any, display: Any) -> None:
        self.commander = commander
        self.display = display

    def _emit_event(self, event: Mapping[str, Any]) -> None:
        if self.publish_event is not None:
            try:
                self.publish_event(dict(event))
            except Exception:
                pass

    def _emit_status(self) -> None:
        self._emit_event({"kind": "studio_status", **self.status()})

    def status(self) -> dict[str, Any]:
        raw_assets = check_assets()
        assets = {
            name: {
                "available": st.available,
                "optional": st.optional,
                "path": str(st.path) if st.path else None,
                "source": st.source,
                "detail": st.detail,
            }
            for name, st in raw_assets.items()
        }
        ai_public = self.settings_store.public_view()["ai_status"]
        return {
            **asdict(self._state),
            "assets": assets,
            "assets_ready": assets_ready(raw_assets),
            "ai_status": ai_public,
            "link_shaper": self.link_shaper.to_dict(),
            "scenes": [
                {
                    "name": spec.name,
                    "title": spec.title,
                    "subtitle": spec.subtitle,
                    "indoor": spec.indoor,
                    "prompts": list(spec.default_prompts),
                }
                for spec in SCENE_SPECS.values()
            ],
        }

    async def bootstrap_assets(self, *, include_models: bool = True, include_sitl: bool = True) -> dict[str, Any]:
        loop = asyncio.get_running_loop()

        def on_progress(name: str, done: int, total: int | None, state: str) -> None:
            if self.publish_event is not None:
                loop.call_soon_threadsafe(
                    self.publish_event,
                    {
                        "kind": "bootstrap_progress",
                        "asset": name,
                        "bytes_done": done,
                        "bytes_total": total,
                        "state": state,
                    },
                )

        prev = self._state.lifecycle
        if prev == "idle":
            self._state.lifecycle = "bootstrapping"
            self._emit_status()
        try:
            statuses = await asyncio.to_thread(
                ensure_assets,
                progress_cb=on_progress,
                include_models=include_models,
                include_sitl=include_sitl,
            )
            return {
                "ready": assets_ready(statuses),
                "assets": {
                    name: {
                        "available": st.available,
                        "optional": st.optional,
                        "detail": st.detail,
                        "source": st.source,
                    }
                    for name, st in statuses.items()
                },
            }
        finally:
            if self._state.lifecycle == "bootstrapping":
                self._state.lifecycle = "idle"
                self._emit_status()

    async def start_session(self, params: Mapping[str, Any]) -> dict[str, Any]:
        async with self._lock:
            await self._stop_unlocked()
            mode = str(params.get("mode") or "builtin_sim").strip().lower()
            self._last_start_params = dict(params)
            run_id = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{uuid4().hex[:6]}"
            self._state = StudioState(
                lifecycle="starting",
                mode=mode,
                scene=str(params.get("scene") or "indoor_sar") if mode == "builtin_sim" else None,
                target_label=f"Starting {mode}…",
                run_id=run_id,
            )
            self._emit_status()
            try:
                logger.info("Starting Studio session (%s, run_id=%s)", mode, run_id)
                adapter = self._adapters.create(mode)
                ctx = WorldContext(
                    run_id=run_id,
                    run_dir=(self.runs_root / "studio" / run_id).resolve(),
                    procs=self._procs,
                    settings_store=self.settings_store,
                    cwd=Path.cwd(),
                )
                self._active_adapter = adapter
                self._active_world_ctx = ctx
                endpoints = await adapter.start(ctx, params)
                self._active_mcp_token = endpoints.mcp_token
                self._state.mcp_url = endpoints.mcp_url
                self._state.spectator_url = endpoints.spectator_url
                self._state.target_label = endpoints.target_label
                if endpoints.scene is not None:
                    self._state.scene = endpoints.scene
                await self._rebind_clients(endpoints.mcp_url, endpoints.mcp_token)
                self._state.lifecycle = "running"
                self._state.error = None
                self._emit_status()
                logger.info("Studio session ready (%s: %s)", mode, self._state.target_label)
                return self.status()
            except Exception as exc:
                logger.exception("Studio failed to start session (%s)", mode)
                await self._stop_unlocked(keep_error=str(exc))
                self._state.lifecycle = "error"
                self._state.error = str(exc)
                self._emit_status()
                raise

    def list_world_adapters(self) -> list[dict[str, Any]]:
        """Return capability dictionaries for every registered world adapter."""
        return [cap.as_dict() for cap in self._adapters.list_capabilities()]

    def world_health(self) -> dict[str, Any]:
        """Return runtime health for the active world adapter."""
        if self._active_adapter is None or self._active_world_ctx is None:
            return WorldHealth(ok=False, status="stopped", detail="No active world session").as_dict()
        return self._active_adapter.health(self._active_world_ctx).as_dict()

    async def _rebind_clients(self, mcp_url: str, token: str) -> None:
        if self.display is not None and hasattr(self.display, "rebind"):
            await self.display.rebind(mcp_url, token)
        if self.commander is not None and hasattr(self.commander, "rebind"):
            cs, api_key, _ = self.settings_store.commander_settings()
            await self.commander.rebind(mcp_url, token, cs, api_key=api_key)

    async def stop_session(self) -> dict[str, Any]:
        async with self._lock:
            await self._stop_unlocked()
            self._emit_status()
            return self.status()

    async def restart_session(self) -> dict[str, Any]:
        params = dict(self._last_start_params or {"mode": "builtin_sim", "scene": "indoor_sar"})
        return await self.start_session(params)

    async def _stop_unlocked(self, *, keep_error: str | None = None) -> None:
        if (
            self._state.lifecycle == "idle"
            and self._active_adapter is None
            and not self._procs.processes()
        ):
            return
        self._state.lifecycle = "stopping"
        self._emit_status()
        logger.info("Stopping Studio session (%s)", self._state.mode)
        if self.commander is not None and hasattr(self.commander, "unbind"):
            try:
                await self.commander.unbind()
            except Exception as exc:
                logger.debug("commander unbind note: %s", exc)
        if self.display is not None and hasattr(self.display, "unbind"):
            try:
                await self.display.unbind()
            except Exception as exc:
                logger.debug("display unbind note: %s", exc)
        adapter, ctx = self._active_adapter, self._active_world_ctx
        self._active_adapter = None
        self._active_world_ctx = None
        if adapter is not None and ctx is not None:
            await adapter.stop(ctx)
        else:
            await asyncio.to_thread(self._procs.stop_all)
        self._active_mcp_token = None
        self._state = StudioState(
            lifecycle="error" if keep_error else "idle",
            mode="none",
            target_label="No active drone session",
            error=keep_error,
        )

    async def close(self) -> None:
        self.bench.close()
        async with self._lock:
            await self._stop_unlocked()
        self._procs.close()
        self._grounder_procs.close()
        await self._http_client.aclose()

    def capabilities(self, *, probe_external_tools: bool = True) -> list[dict[str, Any]]:
        return check_capabilities(self.settings_store, probe_external_tools=probe_external_tools)

    def mcp_configs(self, *, include_token: bool = False) -> dict[str, Any]:
        default_port, _ = preferred_mcp_port()
        default_url = f"http://127.0.0.1:{default_port}/mcp"
        token = self._active_mcp_token
        if token is None and include_token:
            token = self.settings_store.get_or_create_mcp_token()
        return generate_mcp_configs(
            self._state.mcp_url,
            default_url=default_url,
            bearer_token=token,
            include_token=include_token,
        )

    def grounder_status(self) -> dict[str, Any]:
        procs = self._grounder_procs.processes()
        running = any(p.poll() is None for p in procs)
        st = self.settings_store.load_settings()
        return {
            "running": running,
            "url": self._grounder_url or st.grounder_url,
            "pid": procs[0].pid if running and procs else None,
            "backend": self._grounder_backend if running else None,
        }

    def start_grounder(self, *, backend: str = "auto", port: int = 8100) -> dict[str, Any]:
        import importlib.util

        from horus.grounder.backends import resolve_cloud_vlm_config

        self.stop_grounder()
        project_root = detect_project_root() or Path.cwd()
        venv_py = (
            project_root
            / "models"
            / "grounder-venv"
            / ("Scripts" if os.name == "nt" else "bin")
            / ("python.exe" if os.name == "nt" else "python")
        )
        local_torch = (
            importlib.util.find_spec("torch") is not None
            and importlib.util.find_spec("transformers") is not None
        )
        cloud_cfg = resolve_cloud_vlm_config(self.settings_store)

        chosen = (backend or "auto").strip().lower()
        if chosen == "auto":
            saved_backend = (self.settings_store.load_settings().grounder_backend or "auto").strip().lower()
            if saved_backend != "auto":
                chosen = saved_backend
        if chosen == "auto":
            chosen = "cloud-vlm" if (cloud_cfg is not None and not venv_py.is_file() and not local_torch) else "grounding-dino-tiny"

        env = child_log_env(os.environ)
        if chosen == "cloud-vlm":
            if cloud_cfg is None:
                raise RuntimeError(
                    "Cloud VLM grounder requires GEMINI_API_KEY, OPENAI_API_KEY, or OPENROUTER_API_KEY in AI & MCP."
                )
            api_key, base_url, model_name = cloud_cfg
            env["HORUS_GROUNDER_API_KEY"] = api_key
            env["HORUS_GROUNDER_BASE_URL"] = base_url
            env["HORUS_GROUNDER_MODEL"] = model_name
            py = sys.executable
        else:
            if not venv_py.is_file() and not local_torch:
                raise RuntimeError(
                    "Local PyTorch grounder requires `horus-drone[grounder]` or `models/grounder-venv` (or choose Cloud VLM)."
                )
            if "HF_HOME" not in env and "HORUS_GROUNDER_HF_CACHE" not in env:
                env["HF_HOME"] = str(default_grounder_hf_dir())
            py = str(venv_py) if venv_py.is_file() else sys.executable

        log_path = self.runs_root / "studio" / "grounder.log"
        self._grounder_procs.spawn(
            "grounder",
            [py, "-m", "horus.grounder.server", "--model", chosen, "--port", str(int(port))],
            cwd=str(Path.cwd()),
            env=env,
            log_path=str(log_path),
        )
        self._grounder_url = f"http://127.0.0.1:{int(port)}"
        self._grounder_backend = chosen
        return self.grounder_status()

    def stop_grounder(self) -> dict[str, Any]:
        self._grounder_procs.stop_all()
        self._grounder_url = None
        self._grounder_backend = None
        return self.grounder_status()

    def phone_status(self) -> dict[str, Any]:
        import json as _json
        import subprocess

        local_tok = self._phone_token or ""
        frag = f"#token={local_tok}" if local_tok else ""
        scheme = "https" if self._tls_enabled else "http"
        local_url = f"{scheme}://127.0.0.1:{self._studio_port}/?view=phone{frag}"
        lan_url = (
            f"{scheme}://{self._lan_ip}:{self._studio_port}/?view=phone{frag}"
            if (self._tls_enabled and self._lan_ip)
            else None
        )
        ts_bin = shutil.which("tailscale")
        dns_name = ""
        certs = False
        serve_active = False
        if ts_bin:
            try:
                res = subprocess.run([ts_bin, "status", "--json"], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=1.5, check=False)
                if res.returncode == 0 and res.stdout.strip():
                    data = _json.loads(res.stdout)
                    dns_name = str((data.get("Self") or {}).get("DNSName", "")).rstrip(".")
                    certs = bool(data.get("CertDomains"))
                sres = subprocess.run([ts_bin, "serve", "status", "--json"], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=1.5, check=False)
                if sres.returncode == 0 and sres.stdout.strip():
                    scfg = _json.loads(sres.stdout)
                    serve_active = bool(scfg.get("Web") or scfg.get("TCP"))
            except (OSError, subprocess.TimeoutExpired, ValueError):
                pass
        tailnet_url = f"https://{dns_name}/?view=phone{frag}" if (dns_name and serve_active) else None
        return {
            "local_url": local_url,
            "lan_url": lan_url,
            "lan_ip": self._lan_ip,
            "tls_enabled": self._tls_enabled,
            "tailnet_url": tailnet_url,
            "phone_token_active": bool(local_tok),
            "tailscale_installed": ts_bin is not None,
            "tailscale_dns": dns_name or None,
            "tailscale_certs": certs,
            "serve_active": serve_active,
        }

    def phone_serve_action(self, action: str) -> dict[str, Any]:
        import subprocess

        if action not in {"start", "stop", "check"}:
            raise ValueError("action must be start, stop, or check")
        script = Path.cwd() / "scripts" / "phone_serve.sh"
        if os.name != "posix" or not script.is_file():
            raise RuntimeError("scripts/phone_serve.sh is only available on Linux/macOS repo checkouts; run `tailscale serve` manually on Windows.")
        env = {
            **os.environ,
            "HORUS_COMMANDER_URL": f"http://127.0.0.1:{self._studio_port}",
            **({"HORUS_COMMANDER_PHONE_TOKEN": self._phone_token} if self._phone_token else {}),
        }
        res = subprocess.run(["bash", str(script), action], stdin=subprocess.DEVNULL, capture_output=True, text=True, env=env, timeout=10, check=False)
        if res.returncode != 0:
            raise RuntimeError((res.stderr or res.stdout or f"phone_serve.sh {action} failed").strip())
        return {**self.phone_status(), "output": (res.stdout or "").strip()}

    async def spectator_frame(self, *, preset: str = "follow", show_tof: bool = True, view: str = "") -> bytes:
        url = self._state.spectator_url
        if not url:
            raise RuntimeError("No 3D spectator stream is active")
        params = {"preset": preset, "tof": "1" if show_tof else "0"}
        if view:
            params["view"] = view
        resp = await self._http_client.get(url, params=params)
        if resp.status_code != 200:
            raise RuntimeError(f"Spectator frame unavailable (HTTP {resp.status_code})")
        return resp.content

    async def spectator_view(self, view: str, payload: dict[str, Any], *, bench: bool = False) -> dict[str, Any]:
        url = self.bench.spectator_url() if bench else self._state.spectator_url
        if not url:
            raise RuntimeError("No 3D spectator stream is active")
        response = await self._http_client.post(
            url.rsplit("/", 1)[0] + "/view", params={"view": view}, json=payload,
        )
        if response.status_code == 400:
            raise ValueError("Invalid spectator view update")
        response.raise_for_status()
        return response.json()

    async def stream_spectator_mjpeg(
        self,
        *,
        preset: str = "follow",
        show_tof: bool = True,
        fps: int = 25,
        view: str = "",
    ):
        """Yield raw multipart MJPEG chunks from the active WorldCameraServer."""
        url = self._state.spectator_url
        if not url:
            raise RuntimeError("No 3D spectator stream is active")
        stream_url = url.rsplit("/", 1)[0] + "/stream.mjpg"
        clamped_fps = max(1, min(30, int(fps)))
        params = {"preset": preset, "tof": "1" if show_tof else "0", "fps": str(clamped_fps)}
        if view:
            params["view"] = view
        async with self._http_client.stream(
            "GET",
            stream_url,
            params=params,
            timeout=8.0,
        ) as resp:
            if resp.status_code != 200:
                raise RuntimeError(f"Spectator stream unavailable (HTTP {resp.status_code})")
            async for chunk in resp.aiter_bytes():
                if chunk:
                    yield chunk

    async def manual_move(self, action: str, params: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Execute an authenticated operator manual move or vision command (never waits on AI)."""
        base_moves = {"take_off", "move", "turn", "goto"}
        allowed = base_moves | {"look", "set_vocabulary", "point", "set_mode"}
        if action not in allowed:
            raise ValueError(f"manual action must be one of {sorted(allowed)}")
        if not self._state.mcp_url or not self._active_mcp_token:
            raise RuntimeError("No active Drone board session")
        from horus.mcp_client import call_json

        args = dict(params or {})
        try:
            async with self._session_opener(self._state.mcp_url, self._active_mcp_token) as session:
                if action in base_moves or action == "look":
                    await call_json(session, "operator_release")
                if action in base_moves:
                    ttl_s = args.pop("ttl_s", None)
                    result = await call_json(session, "operator_command", {
                        "action": action, "arguments": args, "ttl_s": ttl_s,
                    })
                else:
                    result = await call_json(session, action, args)
        except asyncio.CancelledError:
            raise
        except BaseException as exc:
            inner = unwrap_exception(exc)
            if inner is not exc:
                raise RuntimeError(str(inner)) from inner
            raise
        return {"action": action, "result": result}

    async def preflight(self) -> list[dict[str, str]]:
        state_payload: Mapping[str, Any] | None = None
        if self.display is not None and self._state.lifecycle == "running":
            try:
                state_payload = await self.display.state()
            except Exception:
                state_payload = None
        ai_status = self.settings_store.public_view()["ai_status"]
        return run_preflight(state_payload, ai_status=ai_status, session_mode=self._state.mode)

    def hardware_ports(self) -> list[dict[str, str]]:
        return list_serial_ports()

    def list_runs(self) -> list[dict[str, Any]]:
        if not self.runs_root.exists():
            return []
        entries: list[dict[str, Any]] = []
        for path in sorted(self.runs_root.rglob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)[:50]:
            stat_res = path.stat()
            entries.append({
                "name": path.relative_to(self.runs_root).as_posix(),
                "bytes": stat_res.st_size,
                "modified_utc": datetime.fromtimestamp(stat_res.st_mtime, tz=timezone.utc).isoformat(),
            })
        return entries

    def update_settings(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        current = self.settings_store.load_settings()
        merged = {
            "ai_provider": payload.get("ai_provider", current.ai_provider),
            "model": payload.get("model", current.model),
            "base_url": payload.get("base_url", current.base_url),
            "reasoning_effort": payload.get("reasoning_effort", current.reasoning_effort),
            "claude_command": payload.get("claude_command", current.claude_command),
            "claude_effort": payload.get("claude_effort", current.claude_effort),
            "omp_command": payload.get("omp_command", current.omp_command),
            "omp_model": payload.get("omp_model", current.omp_model),
            "omp_thinking": payload.get("omp_thinking", current.omp_thinking),
            "default_scene": payload.get("default_scene", current.default_scene),
            "prefer_3d_view": payload.get("prefer_3d_view", current.prefer_3d_view),
            "theme": payload.get("theme", current.theme),
            "flight_speed_m_s": payload.get("flight_speed_m_s", current.flight_speed_m_s),
            "vertical_speed_m_s": payload.get("vertical_speed_m_s", current.vertical_speed_m_s),
            "turn_rate_deg_s": payload.get("turn_rate_deg_s", current.turn_rate_deg_s),
            "arrival_tolerance_m": payload.get("arrival_tolerance_m", current.arrival_tolerance_m),
            "command_ttl_s": payload.get("command_ttl_s", current.command_ttl_s),
            "link_loss_rth_delay_s": payload.get("link_loss_rth_delay_s", current.link_loss_rth_delay_s),
            "default_gimbal_pitch_deg": payload.get("default_gimbal_pitch_deg", current.default_gimbal_pitch_deg),
            "camera_max_fps": payload.get("camera_max_fps", current.camera_max_fps),
            "detector_max_fps": payload.get("detector_max_fps", current.detector_max_fps),
            "open_vocab_hz": payload.get("open_vocab_hz", current.open_vocab_hz),
            "perception_render_width_px": payload.get(
                "perception_render_width_px", current.perception_render_width_px
            ),
            "perception_point_compensation": payload.get(
                "perception_point_compensation", current.perception_point_compensation
            ),
            "perception_yolo_enabled": payload.get(
                "perception_yolo_enabled", current.perception_yolo_enabled
            ),
            "perception_reid_enabled": payload.get(
                "perception_reid_enabled", current.perception_reid_enabled
            ),
            "perception_ring_buffer_s": payload.get(
                "perception_ring_buffer_s", current.perception_ring_buffer_s
            ),
            "executor_control_hz": payload.get("executor_control_hz", current.executor_control_hz),
            "telemetry_max_age_s": payload.get("telemetry_max_age_s", current.telemetry_max_age_s),
            "precision_landing_stall_s": payload.get(
                "precision_landing_stall_s", current.precision_landing_stall_s
            ),
            "ai_max_tokens": payload.get("ai_max_tokens", current.ai_max_tokens),
            "ai_timeout_s": payload.get("ai_timeout_s", current.ai_timeout_s),
            "ai_max_turns": payload.get("ai_max_turns", current.ai_max_turns),
            "grounder_url": payload.get("grounder_url", current.grounder_url),
            "grounder_backend": payload.get("grounder_backend", current.grounder_backend),
            "recent_hardware": payload.get("recent_hardware", current.recent_hardware),
        }
        self.settings_store.save_settings(StudioSettings.from_dict(merged))
        secrets_patch = payload.get("secrets")
        if isinstance(secrets_patch, Mapping):
            self.settings_store.update_secrets(secrets_patch)
        if self.commander is not None and hasattr(self.commander, "settings"):
            from dataclasses import replace as _dc_replace

            st = self.settings_store.load_settings()
            try:
                new_cs = _dc_replace(
                    self.commander.settings,
                    max_tokens=st.ai_max_tokens,
                    timeout_s=st.ai_timeout_s,
                    max_turns=st.ai_max_turns,
                )
                self.commander.settings = new_cs
                backend = getattr(self.commander, "backend", None)
                if backend is not None and hasattr(backend, "settings"):
                    backend.settings = new_cs
            except Exception as exc:
                logger.debug("commander live settings note: %s", exc)
        return self.settings_store.public_view()

    async def apply_live_settings(self) -> dict[str, Any] | None:
        """Push updated executor & perception tuning to the active Drone board without restarting."""
        if self._state.lifecycle != "running" or not self._state.mcp_url or not self._active_mcp_token:
            return None
        st = self.settings_store.load_settings()
        speed = (
            min(st.flight_speed_m_s, 2.0)
            if (self._state.mode == "builtin_sim" and self._state.scene == "indoor_sar")
            else st.flight_speed_m_s
        )
        body = {
            "executor": {
                "control_hz": st.executor_control_hz,
                "speed_m_s": speed,
                "vertical_speed_m_s": st.vertical_speed_m_s,
                "turn_rate_deg_s": st.turn_rate_deg_s,
                "arrival_tolerance_m": st.arrival_tolerance_m,
                "command_ttl_s": st.command_ttl_s,
                "default_gimbal_pitch_deg": st.default_gimbal_pitch_deg,
                "link_loss_rth_delay_s": st.link_loss_rth_delay_s,
                "telemetry_max_age_s": st.telemetry_max_age_s,
                "precision_landing_stall_s": st.precision_landing_stall_s,
            },
            "perception": {
                "point_compensation": "full" if st.perception_point_compensation else "none",
                "render_width_px": st.perception_render_width_px,
                "max_fps": st.camera_max_fps,
                "detector_max_fps": st.detector_max_fps,
                "open_vocab_hz": st.open_vocab_hz,
                "ring_buffer_s": st.perception_ring_buffer_s,
                "yolo_enabled": st.perception_yolo_enabled,
            },
        }
        base = self._state.mcp_url.rstrip("/")
        settings_url = (base[:-4] if base.endswith("/mcp") else base) + "/horus/settings"
        try:
            resp = await self._http_client.post(
                settings_url,
                headers={"Authorization": f"Bearer {self._active_mcp_token}"},
                json=body,
            )
            if resp.status_code == 200:
                return resp.json()
        except Exception as exc:
            logger.debug("live board settings push skipped: %s", exc)
        return None

    async def test_ai(self) -> dict[str, Any]:
        return await asyncio.to_thread(test_ai_connection, self.settings_store)
