"""Safe dual-architecture runtime mode manager (Classic Agent Mode <-> Autonomous Vision Mode)."""

from __future__ import annotations

import gc

import inspect
import logging
import os
import threading
import time
from typing import Any, Callable, Literal

from horus.accelerator import release_accelerator_memory
from horus.autonomy.event_logger import AutonomyEventLogger
from horus.autonomy.flight_controller import AutonomyFlightController
from horus.autonomy.grounding_service import (
    AgentGroundingProvider,
    GeminiRoboticsGroundingProvider,
    GroundingProvider,
    LocalOpenAIGroundingProvider,
    Molmo3GroundingProvider,
    MoondreamCloudGroundingProvider,
)
from horus.autonomy.key_manager import (
    get_gemini_key_status,
    get_moondream_key_status,
    resolve_gemini_key,
    resolve_moondream_key,
)
from horus.autonomy.local_models import discover_local_vlm_models
from horus.autonomy.local_vlm_server import LocalVlmServerManager
from horus.autonomy.models import check_autonomy_readiness, cuda_vram_mb, normalize_sam2_size
from horus.autonomy.molmo3_engine import LiveVideoBuffer, Molmo3Engine
from horus.autonomy.skills import AutonomySkills
from horus.autonomy.vision_engine import (
    VisionEngine,
    VisionSnapshot,
    render_target_snapshot_jpeg,
    sample_point_depth,
)

logger = logging.getLogger(__name__)


class ControlModeManager:
    """Coordinates safe switching between Classic Agent Mode and Autonomous Vision Mode."""

    def __init__(
        self,
        flight: Any,
        *,
        executor: Any | None = None,
        perception: Any | None = None,
        event_bus: Any | None = None,
        settings_store: Any | None = None,
        initial_mode: str | None = None,
        initial_environment: str | None = None,
        initial_grounding_provider: str | None = None,
        initial_sam2_size: str | None = None,
        grounding_provider: GroundingProvider | None = None,
        vision_factory: Callable[..., VisionEngine] | None = None,
        hfov_deg: float = 114.6,
    ) -> None:
        self.flight = flight
        self.executor = executor
        self.perception = perception
        self.event_bus = event_bus
        self.settings_store = settings_store
        self._hfov_deg = float(hfov_deg)

        raw_mode = (initial_mode or os.environ.get("HORUS_CONTROL_SYSTEM", "classic") or "classic").strip().lower()
        self._control_system: Literal["classic", "autonomy"] = (
            "autonomy" if raw_mode in {"autonomy", "autonomous", "robotics", "gemini_robotics"} else "classic"
        )
        raw_env = (initial_environment or os.environ.get("HORUS_ENVIRONMENT_MODE", "indoor") or "indoor").strip().lower()
        self._environment_mode: Literal["indoor", "outdoor"] = (
            "outdoor" if raw_env == "outdoor" else "indoor"
        )
        raw_gp = (
            initial_grounding_provider or os.environ.get("HORUS_GROUNDING_PROVIDER", "agent") or "agent"
        ).strip().lower()
        self._grounding_provider_name: Literal["agent", "moondream", "gemini", "local", "molmo3"] = (
            raw_gp if raw_gp in {"agent", "moondream", "gemini", "local", "molmo3"} else "agent"
        )  # type: ignore[assignment]
        self._sam2_size: str = normalize_sam2_size(initial_sam2_size or os.environ.get("HORUS_SAM2_SIZE"))
        self._local_mode = (
            os.environ.get("HORUS_AUTONOMY_LOCAL_MODE")
            or os.environ.get("HORUS_ROBOTICS_LOCAL_MODE")
            or "managed"
        ).strip().lower()
        self._local_model_dir = (
            os.environ.get("HORUS_AUTONOMY_LOCAL_MODEL_DIR")
            or os.environ.get("HORUS_ROBOTICS_LOCAL_MODEL_DIR")
            or "qwen3.5-4b"
        ).strip()
        self._local_base_url = (
            os.environ.get("HORUS_AUTONOMY_LOCAL_BASE_URL")
            or os.environ.get("HORUS_ROBOTICS_LOCAL_BASE_URL")
            or "http://127.0.0.1:11434/v1"
        ).strip()
        self._local_model = (
            os.environ.get("HORUS_AUTONOMY_LOCAL_MODEL")
            or os.environ.get("HORUS_ROBOTICS_LOCAL_MODEL")
            or "qwen3.5:4b"
        ).strip()
        self._local_coord_format = (
            os.environ.get("HORUS_AUTONOMY_LOCAL_COORD_FORMAT")
            or os.environ.get("HORUS_ROBOTICS_LOCAL_COORD_FORMAT")
            or "auto"
        ).strip().lower()
        self._local_api_key: str | None = (
            os.environ.get("AUTONOMY_LOCAL_API_KEY")
            or os.environ.get("ROBOTICS_LOCAL_API_KEY")
            or ""
        ).strip() or None

        self._verify_interval_s = float(os.environ.get("HORUS_VERIFY_INTERVAL_S", "10.0"))
        self._reanchor_cooldown_s = float(os.environ.get("HORUS_REANCHOR_COOLDOWN_S", "6.0"))

        self._lock = threading.RLock()
        self.event_logger = AutonomyEventLogger(event_bus=event_bus)
        self._vision_factory = vision_factory
        self._injected_grounding = grounding_provider
        self._local_server = LocalVlmServerManager()

        self._vision: VisionEngine | None = None
        self._grounding: GroundingProvider | None = grounding_provider
        self._controller: AutonomyFlightController | None = None
        self._skills: AutonomySkills | None = None
        self._last_error: str | None = None
        self._callback_attached = False
        self._video_buffer = LiveVideoBuffer()
        self._molmo3 = Molmo3Engine(
            before_load_hook=self._on_molmo3_before_load,
            after_unload_hook=self._on_molmo3_after_unload,
        )

        if self.perception is not None and hasattr(self.perception, "set_raw_frame_callback"):
            self.perception.set_raw_frame_callback(self._on_raw_camera_frame)
            self._callback_attached = True

        if self._control_system == "autonomy":
            res = self.switch_mode("autonomy")
            if not res.get("ok"):
                logger.warning("Initial switch to autonomy degraded/failed: %s", res.get("error"))

    @property
    def control_system(self) -> Literal["classic", "autonomy"]:
        with self._lock:
            return self._control_system

    @property
    def environment_mode(self) -> Literal["indoor", "outdoor"]:
        with self._lock:
            return self._environment_mode

    @property
    def grounding_provider_name(self) -> Literal["agent", "moondream", "gemini", "local", "molmo3"]:
        with self._lock:
            return self._grounding_provider_name

    @property
    def sam2_size(self) -> str:
        with self._lock:
            return self._sam2_size

    @property
    def vision(self) -> VisionEngine | None:
        with self._lock:
            return self._vision

    @property
    def grounding(self) -> GroundingProvider | None:
        with self._lock:
            return self._grounding

    @property
    def controller(self) -> AutonomyFlightController | None:
        with self._lock:
            return self._controller

    @property
    def skills(self) -> AutonomySkills | None:
        with self._lock:
            return self._skills

    def _emit(self, kind: str, summary: str, data: dict[str, Any] | None = None) -> None:
        self.event_logger.emit(kind, summary, data)

    def _sample_capture_attitude(self) -> tuple[float | None, float | None, float | None]:
        hdg: float | None = None
        gp: float | None = None
        gy: float | None = None
        try:
            telem = self.flight.telemetry()
            raw_h = getattr(telem, "heading_deg", None)
            if isinstance(raw_h, (int, float)) and not isinstance(raw_h, bool):
                hdg = float(raw_h)
        except Exception:
            pass
        gimbal_obj = getattr(self.executor, "gimbal", None) if self.executor is not None else None
        if gimbal_obj is not None and hasattr(gimbal_obj, "attitude"):
            try:
                att = gimbal_obj.attitude()
                if att is not None:
                    gp = float(att.pitch_deg)
                    gy = float(att.yaw_deg)
            except Exception:
                pass
        return (hdg, gp, gy)

    def _sample_capture_pose(self) -> tuple[float, float, float] | None:
        try:
            telem = self.flight.telemetry()
            pose = getattr(telem, "pose", None)
            if pose is None:
                return None
            return (
                float(getattr(pose, "north_m", 0.0)),
                float(getattr(pose, "east_m", 0.0)),
                float(getattr(pose, "up_m", 0.0)),
            )
        except Exception:
            return None

    def _on_vision_event(self, kind: str, summary: str, data: dict[str, Any]) -> None:
        self._emit(kind, summary, data)

    def _on_raw_camera_frame(
        self,
        frame_id: int,
        capture_monotonic: float,
        bgr_frame: Any,
        game_frame: int | None = None,
    ) -> None:
        try:
            self._video_buffer.push_frame(int(frame_id), float(capture_monotonic), bgr_frame)
        except Exception:
            pass
        vision = self._vision
        if self._control_system == "autonomy" and vision is not None:
            if game_frame is None:
                vision.push_frame(frame_id, capture_monotonic, bgr_frame)
            else:
                vision.push_frame(frame_id, capture_monotonic, bgr_frame, game_frame)

    def _on_molmo3_before_load(self, policy: str) -> None:
        if policy == "offload" and self._vision is not None and hasattr(self._vision, "suspend_gpu_models"):
            self._vision.suspend_gpu_models()

    def _on_molmo3_after_unload(self, policy: str) -> None:
        if (
            policy == "offload"
            and self._control_system == "autonomy"
            and self._vision is not None
            and hasattr(self._vision, "resume_gpu_models")
        ):
            self._vision.resume_gpu_models()

    def _attach_camera_hook(self, active: bool) -> None:
        if self.perception is None:
            return
        if hasattr(self.perception, "set_raw_frame_callback"):
            self.perception.set_raw_frame_callback(self._on_raw_camera_frame)
            self._callback_attached = True
        if hasattr(self.perception, "set_mode"):
            try:
                self.perception.set_mode("paused" if active else "active")
            except Exception:
                pass

    def _resolve_local_secret(self) -> str | None:
        if self._local_api_key:
            return self._local_api_key
        if self.settings_store is not None and hasattr(self.settings_store, "load_secrets"):
            try:
                sec = self.settings_store.load_secrets()
                val = (sec.get("AUTONOMY_LOCAL_API_KEY") or sec.get("ROBOTICS_LOCAL_API_KEY") or "").strip()
                if val:
                    return val
            except Exception:
                pass
        return (os.environ.get("AUTONOMY_LOCAL_API_KEY") or os.environ.get("ROBOTICS_LOCAL_API_KEY") or "").strip() or None

    def _build_grounding_provider(
        self,
        *,
        start_managed_server: bool = False,
        wait_server_ready: bool = False,
    ) -> GroundingProvider:
        md_key = resolve_moondream_key(self.settings_store).api_key
        gm_key = resolve_gemini_key(self.settings_store).api_key
        loc_key = self._resolve_local_secret()
        self.event_logger.set_redacted_secrets(md_key, gm_key, loc_key)
        max_skill = int(os.environ.get("HORUS_GEMINI_MAX_CALLS_SKILL", "8"))
        max_mission = int(os.environ.get("HORUS_GEMINI_MAX_CALLS_MISSION", "25"))

        if self._grounding_provider_name == "local":
            ready_waiter = None
            if self._local_mode == "managed":
                discovered = discover_local_vlm_models()
                chosen = next((m for m in discovered if m["folder"] == self._local_model_dir), None)
                if chosen is None and discovered:
                    chosen = discovered[0]
                if start_managed_server:
                    if chosen is None or not chosen.get("ready"):
                        raise FileNotFoundError(
                            f"Local VLM model + mmproj not ready for `{self._local_model_dir}` in ./models/local_vlm/."
                        )
                    self._local_server.start(
                        chosen["model_path"],
                        chosen["mmproj_path"],
                        wait_ready=wait_server_ready,
                    )
                    ready_waiter = self._local_server.wait_ready
                eff_url = self._local_server.base_url
                eff_model = chosen["model_file"] if chosen else self._local_model_dir
                eff_fmt = (
                    chosen["coord_format"]
                    if chosen and self._local_coord_format == "auto"
                    else self._local_coord_format
                )
            else:
                self._local_server.stop()
                eff_url = self._local_base_url
                eff_model = self._local_model
                eff_fmt = self._local_coord_format

            return LocalOpenAIGroundingProvider(
                base_url=eff_url,
                model=eff_model,
                coord_format=eff_fmt,
                api_key=loc_key,
                event_callback=self._emit,
                ready_waiter=ready_waiter,
            )

        self._local_server.stop()
        if self._grounding_provider_name == "molmo3":
            return Molmo3GroundingProvider(self._molmo3, event_callback=self._emit)
        if self._grounding_provider_name == "agent":
            return AgentGroundingProvider()
        if self._grounding_provider_name == "gemini":
            return GeminiRoboticsGroundingProvider(
                api_key=gm_key,
                max_calls_per_skill=max_skill,
                max_calls_per_mission=max_mission,
                event_callback=self._emit,
            )
        return MoondreamCloudGroundingProvider(
            api_key=md_key,
            max_calls_per_skill=max_skill,
            max_calls_per_mission=max_mission,
            event_callback=self._emit,
        )

    def set_grounding_provider(self, provider: str) -> Literal["agent", "moondream", "gemini", "local", "molmo3"]:
        norm = str(provider or "").strip().lower()
        target: Literal["agent", "moondream", "gemini", "local", "molmo3"] = (
            norm if norm in {"agent", "moondream", "gemini", "local", "molmo3"} else "agent"  # type: ignore[assignment]
        )
        with self._lock:
            changed = target != self._grounding_provider_name
            self._grounding_provider_name = target
            if target != "local":
                self._local_server.stop()
            if self._injected_grounding is not None:
                return target
            if changed or self._grounding is None:
                prev_limits = None
                if self._grounding is not None:
                    s = self._grounding.stats()
                    prev_limits = (s.get("max_calls_per_skill"), s.get("max_calls_per_mission"))
                self._grounding = self._build_grounding_provider(
                    start_managed_server=(self._control_system == "autonomy" and target == "local"),
                    wait_server_ready=False,
                )
                if prev_limits is not None and hasattr(self._grounding, "update_limits"):
                    self._grounding.update_limits(
                        max_calls_per_skill=prev_limits[0],
                        max_calls_per_mission=prev_limits[1],
                    )
                if self._skills is not None:
                    self._skills.grounding = self._grounding
            return target

    def set_sam2_size(self, sam2_size: str) -> str:
        target = normalize_sam2_size(sam2_size)
        with self._lock:
            self._sam2_size = target
            if self._vision is not None and hasattr(self._vision, "set_sam2_size"):
                self._vision.set_sam2_size(target)
            return target

    def configure_local_vlm(
        self,
        *,
        local_mode: str | None = None,
        local_model_dir: str | None = None,
        local_base_url: str | None = None,
        local_model: str | None = None,
        local_coord_format: str | None = None,
        local_api_key: str | None = None,
    ) -> None:
        with self._lock:
            if local_mode in {"managed", "external"}:
                self._local_mode = local_mode
            if local_model_dir is not None and local_model_dir.strip():
                self._local_model_dir = local_model_dir.strip()
            if local_base_url is not None and local_base_url.strip():
                self._local_base_url = local_base_url.strip()
            if local_model is not None and local_model.strip():
                self._local_model = local_model.strip()
            if local_coord_format in {"auto", "xyxy", "yxyx"}:
                self._local_coord_format = local_coord_format
            if local_api_key is not None:
                self._local_api_key = local_api_key.strip() or None

            if self._local_mode != "managed" or self._grounding_provider_name != "local":
                self._local_server.stop()
            if self._injected_grounding is None and self._grounding_provider_name == "local":
                self._grounding = self._build_grounding_provider(
                    start_managed_server=(self._control_system == "autonomy"),
                    wait_server_ready=False,
                )
                if self._skills is not None:
                    self._skills.grounding = self._grounding

    def set_hud_phase(self, phase: str, note: str = "") -> None:
        with self._lock:
            if self._vision is not None:
                self._vision.set_hud_state(phase, note)

    def stop_and_hover(self, *, clear_lock: bool = False) -> dict[str, Any]:
        """Immediately halt any active Autonomous Vision skill/controller (safe in any mode)."""
        skills = self.skills
        ctrl = self.controller
        if skills is not None:
            res = skills.stop_and_hover(clear_lock=clear_lock)
        elif ctrl is not None:
            ctrl.stop_and_hover()
            if clear_lock and self._vision is not None:
                self._vision.clear_lock()
            if self._vision is not None:
                locked = self._vision.locked_target()
                if locked is not None and not clear_lock:
                    self._vision.set_hud_state("locked", locked.description)
                else:
                    self._vision.set_hud_state("idle")
            res = {"status": "stopped", "message": "Controller stopped and hovering."}
        else:
            res = {"status": "stopped", "message": "Idle."}
        return res

    def set_gimbal_lock(self, enabled: bool) -> dict[str, Any]:
        """Keep the gimbal on the locked target during manual flight, until released here."""
        skills = self.skills
        if skills is not None and hasattr(skills, "set_gimbal_lock"):
            return skills.set_gimbal_lock(bool(enabled))
        if enabled:
            return {
                "status": "no_lock",
                "message": "No visible target lock for the gimbal to follow.",
                "gimbal_lock": False,
            }
        return {
            "status": "cleared",
            "message": "Gimbal lock released.",
            "gimbal_lock": False,
        }

    def clear_target_lock(self) -> dict[str, Any]:
        """Clear the active target lock without disrupting hover."""
        skills = self.skills
        if skills is not None:
            return skills.clear_target_lock()
        if self._vision is not None:
            self._vision.clear_lock()
            self._vision.set_hud_state("idle")
        return {"status": "cleared", "message": "Target lock cleared."}

    def readiness(self) -> dict[str, Any]:
        with self._lock:
            return check_autonomy_readiness(
                sam2_size=self._sam2_size,
                grounding_provider=self._grounding_provider_name if self._injected_grounding is None else None,
                local_mode=self._local_mode,
                local_model_dir=self._local_model_dir,
                local_base_url=self._local_base_url,
                oracle=getattr(self.perception, "oracle_feed", None) is not None,
            )

    def switch_mode(self, target_mode: str) -> dict[str, Any]:
        """Safely switch between `classic` and `autonomy`, hovering first and managing CUDA VRAM."""
        mode_raw = str(target_mode or "").strip().lower()
        mode_norm = (
            "autonomy"
            if mode_raw in {"autonomy", "autonomous", "robotics", "gemini_robotics"}
            else mode_raw
        )
        if mode_norm not in {"classic", "autonomy"}:
            raise ValueError(f"control_system must be 'classic' or 'autonomy', got {target_mode!r}")

        with self._lock:
            oracle_feed = getattr(self.perception, "oracle_feed", None)
            self.stop_and_hover(clear_lock=(mode_norm == "classic"))
            if self.executor is not None and hasattr(self.executor, "hold"):
                try:
                    if self._control_system == "classic" and mode_norm == "autonomy":
                        st = self.executor.get_state() if hasattr(self.executor, "get_state") else {}
                        if st.get("state") == "EXECUTING":
                            self.executor.hold(source="mcp")
                except Exception:
                    pass

            if mode_norm == "classic":
                self._attach_camera_hook(False)
                self._local_server.stop()
                vram_drop: dict[str, float] = {"vram_before_mb": 0.0, "vram_after_mb": 0.0}
                if self._controller is not None:
                    self._controller.close()
                    self._controller = None
                if self._vision is not None:
                    vram_drop = self._vision.unload()
                    self._vision = None
                self._skills = None
                if oracle_feed is None:
                    release_accelerator_memory()
                else:
                    gc.collect()
                self._control_system = "classic"
                self._last_error = None
                return {
                    "ok": True,
                    "control_system": "classic",
                    "vram_before_mb": vram_drop["vram_before_mb"],
                    "vram_after_mb": vram_drop["vram_after_mb"],
                    "vram": cuda_vram_mb(enabled=oracle_feed is None),
                }

            readiness = self.readiness()
            if not readiness["ready"]:
                missing = [i["label"] for i in readiness["items"] if not i["ok"]]
                msg = f"Autonomous Vision Mode prerequisites missing: {', '.join(missing)}"
                self._last_error = msg
                return {
                    "ok": False,
                    "control_system": self._control_system,
                    "error": msg,
                    "readiness": readiness,
                }

            if self._injected_grounding is not None:
                self._grounding = self._injected_grounding
            else:
                try:
                    self._grounding = self._build_grounding_provider(
                        start_managed_server=True,
                        wait_server_ready=False,
                    )
                except Exception as exc:
                    self._last_error = str(exc)
                    return {
                        "ok": False,
                        "control_system": self._control_system,
                        "error": str(exc),
                        "readiness": readiness,
                    }

            if self._vision is None:
                tracker_kwargs: dict[str, Any] = {}
                if oracle_feed is not None:
                    tracker_kwargs = {"oracle_feed": oracle_feed, "load_depth": readiness.get("depth_ready", False)}
                if self._vision_factory is not None:
                    vf_kwargs: dict[str, Any] = {
                        "environment_mode": self._environment_mode,
                        "hfov_deg": self._hfov_deg,
                        "event_callback": self._on_vision_event,
                        **tracker_kwargs,
                    }
                    try:
                        sig = inspect.signature(self._vision_factory)
                        has_var_kw = any(
                            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                        )
                        if "sam2_size" in sig.parameters or has_var_kw:
                            vf_kwargs["sam2_size"] = self._sam2_size
                        if "attitude_provider" in sig.parameters or has_var_kw:
                            vf_kwargs["attitude_provider"] = self._sample_capture_attitude
                        if "pose_provider" in sig.parameters or has_var_kw:
                            vf_kwargs["pose_provider"] = self._sample_capture_pose
                    except (TypeError, ValueError):
                        pass
                    vision = self._vision_factory(**vf_kwargs)
                else:
                    vision = VisionEngine(
                        environment_mode=self._environment_mode,
                        hfov_deg=self._hfov_deg,
                        sam2_size=self._sam2_size,
                        event_callback=self._on_vision_event,
                        attitude_provider=self._sample_capture_attitude,
                        pose_provider=self._sample_capture_pose,
                        video_buffer=self._video_buffer,
                        **tracker_kwargs,
                    )
                try:
                    vision.start()
                except Exception as exc:
                    vision.unload()
                    self._last_error = str(exc)
                    return {
                        "ok": False,
                        "control_system": self._control_system,
                        "error": str(exc),
                        "readiness": readiness,
                    }
                self._vision = vision
            else:
                self._vision.set_environment_mode(self._environment_mode)

            if self._controller is None:
                ctrl = AutonomyFlightController(
                    self.flight,
                    executor=self.executor,
                    environment_mode=self._environment_mode,
                    event_callback=self._emit,
                )
                ctrl.start()
                self._controller = ctrl
            else:
                self._controller.set_environment_mode(self._environment_mode)

            self._skills = AutonomySkills(
                self._vision,
                self._grounding,
                self._controller,
                executor=self.executor,
                gimbal=getattr(self.executor, "gimbal", None) if self.executor is not None else None,
                hfov_deg=self._hfov_deg,
                event_callback=self._emit,
                verify_interval_s=self._verify_interval_s,
                reanchor_cooldown_s=self._reanchor_cooldown_s,
            )
            self._attach_camera_hook(True)
            self._control_system = "autonomy"
            self._last_error = None
            return {
                "ok": True,
                "control_system": "autonomy",
                "environment_mode": self._environment_mode,
                "grounding_provider": self._grounding_provider_name,
                "tracker": "oracle" if oracle_feed is not None else f"DAM4SAM ({self._sam2_size})",
                "sam2_size": self._sam2_size,
                "moondream_key": get_moondream_key_status(self.settings_store),
                "gemini_key": get_gemini_key_status(self.settings_store),
                "readiness": readiness,
                "vram": cuda_vram_mb(enabled=oracle_feed is None or self._vision.depth_residency_mode != "disabled"),
            }

    def set_environment_mode(self, mode: str) -> Literal["indoor", "outdoor"]:
        target: Literal["indoor", "outdoor"] = (
            "outdoor" if str(mode).strip().lower() == "outdoor" else "indoor"
        )
        with self._lock:
            self._environment_mode = target
            if self._vision is not None:
                self._vision.set_environment_mode(target)
            if self._controller is not None:
                self._controller.set_environment_mode(target)
            return target

    def set_camera_hfov_deg(self, hfov_deg: float) -> float:
        """Update the camera horizontal FOV used by depth scale and bearings."""
        value = max(1.0, min(179.0, float(hfov_deg)))
        with self._lock:
            self._hfov_deg = value
            if self._vision is not None and hasattr(self._vision, "set_hfov_deg"):
                self._vision.set_hfov_deg(value)
            if self._skills is not None and hasattr(self._skills, "set_hfov_deg"):
                self._skills.set_hfov_deg(value)
            return value

    def reload_api_key(self, api_key: str | None = None) -> dict[str, Any]:
        with self._lock:
            md_key = resolve_moondream_key(self.settings_store).api_key
            gm_key = resolve_gemini_key(self.settings_store).api_key
            if isinstance(api_key, str) and api_key.strip():
                if self._grounding_provider_name == "gemini":
                    gm_key = api_key.strip()
                else:
                    md_key = api_key.strip()
            self.event_logger.set_redacted_secrets(md_key, gm_key)
            if self._grounding is not None:
                active_key = gm_key if self._grounding_provider_name == "gemini" else md_key
                self._grounding.reload_api_key(active_key)
            return get_gemini_key_status(self.settings_store)

    def update_limits(
        self,
        *,
        max_calls_per_skill: int | None = None,
        max_calls_per_mission: int | None = None,
        verify_interval_s: float | None = None,
        reanchor_cooldown_s: float | None = None,
    ) -> None:
        with self._lock:
            if verify_interval_s is not None:
                self._verify_interval_s = max(0.0, float(verify_interval_s))
            if reanchor_cooldown_s is not None:
                self._reanchor_cooldown_s = max(1.0, float(reanchor_cooldown_s))
            if self._grounding is not None and hasattr(self._grounding, "update_limits"):
                self._grounding.update_limits(
                    max_calls_per_skill=max_calls_per_skill,
                    max_calls_per_mission=max_calls_per_mission,
                )
            if self._skills is not None:
                if verify_interval_s is not None:
                    self._skills.set_verify_interval(self._verify_interval_s)
                if reanchor_cooldown_s is not None and hasattr(self._skills, "set_reanchor_cooldown"):
                    self._skills.set_reanchor_cooldown(self._reanchor_cooldown_s)

    def render_latest_frame(
        self,
        *,
        hud: bool = True,
        coord_grid: bool = False,
        snapshot: VisionSnapshot | None = None,
    ) -> tuple[bytes, dict[str, Any]] | None:
        """Return `(jpeg_bytes, metadata)` from System 1 VisionEngine when active.

        The live HUD uses the newest raw camera frame so the video stream
        keeps the source frame rate while DAM4SAM tracks. An agent snapshot
        (``hud=False``) uses the last SAM processed frame, so its box and
        pixels always belong together.
        """
        with self._lock:
            if self._control_system != "autonomy" or self._vision is None:
                return None
            vision = self._vision
            live_getter = getattr(vision, "latest_live_frame", None)
            live = live_getter() if hud and snapshot is None and callable(live_getter) else None
            snap = snapshot if snapshot is not None else vision.latest_snapshot()
            if live is not None and (snap is None or snap.oracle_candidates is None):
                frame = live.bgr_frame
                target = live.locked_target
                frame_id = live.frame_id
                timestamp = live.timestamp
            elif snap is not None:
                frame = snap.bgr_frame
                target = snap.locked_target
                frame_id = snap.frame_id
                timestamp = snap.timestamp
            else:
                return None
            if hud:
                spotter_badge = (
                    f"Local | {self._local_model_dir if self._local_mode == 'managed' else self._local_model}"
                    if self._grounding_provider_name == "local"
                    else ""
                )
                if snapshot is not None or (snap is not None and snap.oracle_candidates is not None):
                    jpeg = vision.render_hud_snapshot_jpeg(
                        spotter_label=spotter_badge,
                        coord_grid=coord_grid,
                        snapshot=snap,
                    )
                else:
                    jpeg = vision.render_hud_snapshot_jpeg(
                        spotter_label=spotter_badge,
                        coord_grid=coord_grid,
                        live_frame=live,
                    )
            else:
                # For AI inspection: show the exact processed frame and box together.
                phase = "locked" if target is not None else "idle"
                jpeg = render_target_snapshot_jpeg(frame, target, phase=phase)
            if jpeg is None:
                return None

        meta = {
            "frame_id": frame_id,
            "timestamp": timestamp,
            "observation_age_s": max(0.0, time.monotonic() - timestamp),
            "width": int(frame.shape[1]),
            "height": int(frame.shape[0]),
            "clearance_m": None if (snap is None or snap.clearance_m is None) else round(snap.clearance_m, 2),
            "locked_target": target.to_dict() if target is not None else None,
            "candidates": (
                snap.candidate_dicts()
                if snap is not None
                else ([target.to_candidate_dict()] if target is not None else [])
            ),
            **({"game_frame": snap.game_frame} if (snap is not None and snap.oracle_candidates is not None) else {}),
        }
        return jpeg, meta

    def render_latest_depth(self) -> tuple[bytes, dict[str, Any]] | None:
        """Return `(jpeg_bytes, metadata)` for the latest Depth Anything map, or None.

        Only Autonomous Vision Mode produces a depth map. The board renders the JPEG on
        demand, so no work happens while no depth view is connected.
        """
        with self._lock:
            if self._control_system != "autonomy" or self._vision is None:
                return None
            vision = self._vision
        return vision.render_depth_snapshot_jpeg()

    def status(self) -> dict[str, Any]:
        with self._lock:
            v_stats = self._vision.stats() if self._vision is not None else {}
            uses_oracle = getattr(self.perception, "oracle_feed", None) is not None
            vram = (
                {"allocated_mb": v_stats.get("vram_mb", 0.0), "peak_mb": v_stats.get("vram_peak_mb", 0.0)}
                if uses_oracle else cuda_vram_mb()
            )
            c_status = self._controller.status() if self._controller is not None else {}
            g_stats = self._grounding.stats() if self._grounding is not None else {}
            lock = self._skills.lock_info() if self._skills is not None else None
            active_skill = self._skills.active_skill() if self._skills is not None else None
            gimbal_lock = (
                bool(self._skills.gimbal_lock_enabled())
                if self._skills is not None and hasattr(self._skills, "gimbal_lock_enabled")
                else False
            )
            preflight = (
                self._controller.autopilot_preflight_check()
                if self._controller is not None
                else {"status": "unavailable", "detail": "Not running"}
            )
            gimbal_att = None
            gimbal_obj = getattr(self.executor, "gimbal", None) if self.executor is not None else None
            if gimbal_obj is not None and hasattr(gimbal_obj, "attitude"):
                try:
                    att = gimbal_obj.attitude()
                    if att is not None:
                        gimbal_att = {
                            "pitch_deg": round(float(att.pitch_deg), 1),
                            "yaw_deg": round(float(att.yaw_deg), 1),
                        }
                except Exception:
                    gimbal_att = None
            return {
                "tracker": "oracle" if uses_oracle else f"DAM4SAM ({self._sam2_size})",
                "control_system": self._control_system,
                "environment_mode": self._environment_mode,
                "grounding_provider": self._grounding_provider_name,
                "sam2_size": self._sam2_size,
                "active": self._control_system == "autonomy",
                "ready": bool(self._vision is not None) if self._control_system == "autonomy" else True,
                "error": self._last_error,
                "vision_fps": v_stats.get("vision_fps", 0.0),
                "tracker_fps": v_stats.get("tracker_fps", 0.0),
                "depth_fps": v_stats.get("depth_fps", 0.0),
                "perception_latency_ms": v_stats.get("perception_latency_ms", 0.0),
                "loop_hz": c_status.get("loop_hz", 0.0),
                "vram_mb": vram.get("allocated_mb", 0.0),
                "vram_peak_mb": vram.get("peak_mb", 0.0),
                "depth_residency_mode": v_stats.get("depth_residency_mode", "unloaded"),
                "camera_hfov_deg": v_stats.get("camera_hfov_deg", round(self._hfov_deg, 2)),
                "depth_scale": v_stats.get("depth_scale", 1.0),
                "active_skill": active_skill,
                "gimbal_lock": gimbal_lock,
                "locked_target": lock,
                "tracker_score": v_stats.get("tracking_score"),
                "tracking_health": v_stats.get("tracking_health"),
                "tracker_state": v_stats.get("tracker_state", "idle"),
                "sam2_ram_slots": v_stats.get("sam2_ram_slots", 0),
                "sam2_drm_slots": v_stats.get("sam2_drm_slots", 0),
                "hud_phase": v_stats.get("hud_phase", "idle"),
                "hud_note": v_stats.get("hud_note", ""),
                "gimbal": gimbal_att,
                "obstacle_distance_m": c_status.get("obstacle_distance_m", v_stats.get("advisory_obstacle_m")),
                "obstacle_source": c_status.get("obstacle_source", "none"),
                "obstacle_braking": c_status.get("obstacle_braking", False),
                "pilot_override": c_status.get("pilot_override", False),
                "reanchor_cooldown_s": self._reanchor_cooldown_s,
                "verify_interval_s": self._verify_interval_s,
                "grounding": g_stats,
                "gemini": g_stats,
                "local_vlm": {
                    "mode": self._local_mode,
                    "model_dir": self._local_model_dir,
                    "base_url": self._local_base_url,
                    "model": self._local_model,
                    "coord_format": self._local_coord_format,
                    "server": self._local_server.status(),
                },
                "moondream_key": get_moondream_key_status(self.settings_store),
                "gemini_key": get_gemini_key_status(self.settings_store),
                "molmo3": {
                    **self._molmo3.status(),
                    "video_buffer": self._video_buffer.stats(),
                },
                "autopilot_preflight": preflight,
            }

    def configure_molmo3(
        self,
        *,
        max_crops: int | None = None,
        vram_policy: str | None = None,
        precision: str | None = None,
    ) -> dict[str, Any]:
        return self._molmo3.configure(
            max_crops=max_crops,
            vram_policy=vram_policy,
            precision=precision,
        )

    def molmo3_status(self) -> dict[str, Any]:
        st = self._molmo3.status()
        st["video_buffer"] = self._video_buffer.stats()
        return st

    def molmo3_lifecycle(self, action: str) -> dict[str, Any]:
        act = str(action or "").strip().lower()
        if act == "load":
            st = self._molmo3.load()
        elif act == "unload":
            st = self._molmo3.unload()
        else:
            raise ValueError(f"Unsupported Molmo3 lifecycle action: {action!r} (expected 'load' or 'unload')")
        st["video_buffer"] = self._video_buffer.stats()
        return st

    def _grab_latest_clean_frame(self) -> tuple[Any, int | None]:
        vision = self._vision
        if vision is not None:
            live_getter = getattr(vision, "latest_live_frame", None)
            live = live_getter() if callable(live_getter) else None
            if live is not None:
                return live.bgr_frame, int(live.frame_id)
            snap = vision.latest_snapshot()
            if snap is not None:
                return snap.bgr_frame, int(snap.frame_id)
        if self.perception is not None and hasattr(self.perception, "get_frame"):
            frm = self.perception.get_frame(None)
            if frm is not None:
                return frm.image, int(frm.frame_id)
        buf_latest = self._video_buffer.latest_frame()
        if buf_latest is not None:
            return buf_latest.bgr_frame, int(buf_latest.frame_id)
        raise RuntimeError("No camera frame is available yet. Start a flight session or push frames first.")

    def _enrich_molmo3_depths(self, res: dict[str, Any]) -> dict[str, Any]:
        """Fill unmeasurable (`None`) Molmo3 depths using live Depth Anything V2 map when active."""
        vision = self._vision
        if vision is None:
            return res
        snap = vision.latest_snapshot()
        depth_map = getattr(snap, "depth_map_m", None) if snap is not None else None
        if depth_map is None:
            return res
        for el in res.get("elements") or []:
            el_type = str(el.get("type") or "")
            if el_type not in {"points", "points_3d", "points_normal", "bounding_boxes_3d"}:
                continue
            for coord in el.get("coordinates") or []:
                if coord.get("depth") is not None:
                    continue
                xn, yn = coord.get("x_norm"), coord.get("y_norm")
                if isinstance(xn, (int, float)) and isinstance(yn, (int, float)):
                    sampled = sample_point_depth(depth_map, (float(xn), float(yn)))
                    if sampled is not None:
                        coord["depth"] = round(float(sampled["median_m"]), 2)
                        coord["depth_source"] = "depth_anything_v2"
        return res

    def _prepare_molmo3_vram(self) -> bool:
        """Suspend VisionEngine GPU models before Molmo3 inference when offload policy is active."""
        runtime = getattr(self._molmo3, "_runtime", {}) or {}
        policy = str(runtime.get("vram_policy") or "auto").strip().lower()
        if policy == "offload" and self._vision is not None and hasattr(self._vision, "suspend_gpu_models"):
            suspended = self._vision.suspend_gpu_models()
            return suspended is not None or bool(getattr(self._vision, "_suspended_for_offload", False))
        return False

    def _restore_molmo3_vram(self, should_resume: bool) -> None:
        if (
            should_resume
            and self._control_system == "autonomy"
            and self._vision is not None
            and hasattr(self._vision, "resume_gpu_models")
        ):
            self._vision.resume_gpu_models()

    def molmo3_query(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        prompt = str(payload.get("prompt") or "").strip()
        if not prompt:
            raise ValueError("Molmo3 query prompt must be non-empty.")
        mode = str(payload.get("mode") or "image").strip().lower()
        max_new_tokens = int(payload.get("max_new_tokens") or 512)

        if "max_crops" in payload or "vram_policy" in payload or "precision" in payload:
            self._molmo3.configure(
                max_crops=int(payload["max_crops"]) if payload.get("max_crops") is not None else None,
                vram_policy=str(payload["vram_policy"]) if payload.get("vram_policy") is not None else None,
                precision=str(payload["precision"]) if payload.get("precision") is not None else None,
            )

        should_resume = self._prepare_molmo3_vram()
        try:
            if mode == "video":
                fps = float(payload.get("fps") or 2.0)
                duration_s = float(payload.get("duration_s") or 6.0)
                max_frames = int(payload.get("max_frames") or 8)
                clip = self._video_buffer.sample_clip(
                    fps=fps,
                    duration_s=duration_s,
                    max_frames=max_frames,
                )
                res = self._molmo3.query_video(
                    clip,
                    prompt,
                    fps=fps,
                    max_frames=max_frames,
                    max_new_tokens=max_new_tokens,
                )
                res["video_buffer"] = self._video_buffer.stats()
                return res

            if mode != "image":
                raise ValueError(f"Unsupported Molmo3 query mode {mode!r} (expected 'image' or 'video').")

            bgr_frame, frame_id = self._grab_latest_clean_frame()
            max_crops = int(payload["max_crops"]) if payload.get("max_crops") is not None else None
            input_points = payload.get("input_points")
            res = self._molmo3.query_image(
                bgr_frame,
                prompt,
                max_new_tokens=max_new_tokens,
                max_crops=max_crops,
                input_points=input_points if isinstance(input_points, list) else None,
                frame_id=frame_id,
            )
            self._enrich_molmo3_depths(res)
            res["video_buffer"] = self._video_buffer.stats()
            return res
        finally:
            self._restore_molmo3_vram(should_resume)

    def molmo3_chat(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Run an agentic Mission chat turn on Molmo3 with live drone video or frame context."""
        import base64

        messages = payload.get("messages")
        if not isinstance(messages, list):
            raise ValueError("Molmo3 chat requires a `messages` list.")
        system_prompt = str(payload.get("system_prompt") or "")
        vision_mode = str(payload.get("vision_mode") or "video").strip().lower()
        max_new_tokens = int(payload.get("max_new_tokens") or 512)
        max_crops = int(payload["max_crops"]) if payload.get("max_crops") is not None else None

        if "max_crops" in payload or "vram_policy" in payload or "precision" in payload:
            self._molmo3.configure(
                max_crops=max_crops,
                vram_policy=str(payload["vram_policy"]) if payload.get("vram_policy") is not None else None,
                precision=str(payload["precision"]) if payload.get("precision") is not None else None,
            )

        extra_images: list[bytes] = []
        raw_b64_list = payload.get("images_base64")
        if isinstance(raw_b64_list, list):
            for item in raw_b64_list[:4]:
                if not isinstance(item, str) or not item.strip():
                    continue
                b64 = item.split(",", 1)[-1] if item.startswith("data:") else item
                try:
                    extra_images.append(base64.b64decode(b64))
                except Exception:
                    continue

        images_arg: list[Any] | None = None
        video_arg: dict[str, Any] | None = None
        frame_id: int | None = None

        if extra_images:
            images_arg = extra_images
            try:
                _, frame_id = self._grab_latest_clean_frame()
            except Exception:
                frame_id = None
        elif vision_mode == "video":
            buf_stats = self._video_buffer.stats()
            if int(buf_stats.get("buffered_frames") or 0) >= 2:
                fps = float(payload.get("fps") or 2.0)
                duration_s = float(payload.get("duration_s") or 6.0)
                max_frames = int(payload.get("max_frames") or 8)
                video_arg = self._video_buffer.sample_clip(
                    fps=fps,
                    duration_s=duration_s,
                    max_frames=max_frames,
                )
                fids = video_arg.get("frame_ids") or []
                if fids:
                    frame_id = int(fids[-1])
            else:
                try:
                    bgr, frame_id = self._grab_latest_clean_frame()
                    images_arg = [bgr]
                except Exception:
                    pass
        elif vision_mode == "image":
            try:
                bgr, frame_id = self._grab_latest_clean_frame()
                images_arg = [bgr]
            except Exception:
                pass

        should_resume = self._prepare_molmo3_vram()
        try:
            res = self._molmo3.chat_turn(
                messages,
                system_prompt=system_prompt,
                images=images_arg,
                video=video_arg,
                max_new_tokens=max_new_tokens,
                max_crops=max_crops,
                frame_id=frame_id,
            )
            self._enrich_molmo3_depths(res)
            res["video_buffer"] = self._video_buffer.stats()
            return res
        finally:
            self._restore_molmo3_vram(should_resume)

    def close(self) -> None:
        self._local_server.stop()
        self._molmo3.unload()
        self.switch_mode("classic")
