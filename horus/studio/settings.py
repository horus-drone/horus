"""Persistent Studio settings and write-only secret store with provider auto-detection."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import secrets
import shutil
import stat
from typing import Any, Mapping

import httpx

from horus.config import CommanderSettings
from horus.paths import default_config_dir

SECRET_KEYS = (
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GEMINI_API_KEY",
    "GEMINI_ROBOTICS_API_KEY",
    "MOONDREAM_API_KEY",
    "AUTONOMY_LOCAL_API_KEY",
    "ROBOTICS_LOCAL_API_KEY",
    "OPENROUTER_API_KEY",
    "GROQ_API_KEY",
    "CUSTOM_API_KEY",
    "REMOTE_MCP_TOKEN",
    "HORUS_MCP_TOKEN",
)

GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"

DEFAULT_MODELS = {
    "openai": "gpt-4.1",
    "anthropic": "claude-sonnet-4-20250514",
    "gemini": "gemini-3.8-flash",
    "openrouter": "openai/gpt-4.1",
    "groq": "meta-llama/llama-4-scout-17b-16e-instruct",
    "custom": "qwen2.5:14b",
    "claude-code": "sonnet",
    "omp": "default",
    "molmo3": "Imaginare/Molmo3-4B-bnb-4bit",
}

FALLBACK_PROVIDER_MODELS: dict[str, list[dict[str, str]]] = {
    "gemini": [
        {"id": "gemini-3.8-flash", "label": "Gemini 3.8 Flash (recommended)"},
        {"id": "gemini-flash-latest", "label": "Gemini Flash Latest"},
        {"id": "gemini-3.5-flash", "label": "Gemini 3.5 Flash"},
        {"id": "gemini-3.5-flash-lite", "label": "Gemini 3.5 Flash-Lite"},
        {"id": "gemini-3-flash-preview", "label": "Gemini 3 Flash Preview"},
        {"id": "gemini-3.1-pro-preview", "label": "Gemini 3.1 Pro Preview"},
        {"id": "gemini-pro-latest", "label": "Gemini Pro Latest"},
    ],
    "groq": [
        {"id": "meta-llama/llama-4-scout-17b-16e-instruct", "label": "Llama 4 Scout 17B"},
        {"id": "meta-llama/llama-4-maverick-17b-128e-instruct", "label": "Llama 4 Maverick 17B"},
        {"id": "qwen/qwen3-32b", "label": "Qwen 3 32B"},
        {"id": "llama-3.3-70b-versatile", "label": "Llama 3.3 70B Versatile"},
    ],
    "openrouter": [
        {"id": "openai/gpt-4.1", "label": "OpenAI GPT-4.1"},
        {"id": "anthropic/claude-sonnet-4", "label": "Anthropic Claude Sonnet 4"},
        {"id": "google/gemini-2.5-flash", "label": "Google Gemini 2.5 Flash"},
    ],
    "openai": [
        {"id": "gpt-4.1", "label": "GPT-4.1"},
        {"id": "gpt-4.1-mini", "label": "GPT-4.1 Mini"},
        {"id": "gpt-4o", "label": "GPT-4o"},
        {"id": "o3-mini", "label": "o3-mini"},
    ],
    "anthropic": [
        {"id": "claude-sonnet-4-20250514", "label": "Claude Sonnet 4"},
        {"id": "claude-3-7-sonnet-latest", "label": "Claude 3.7 Sonnet"},
        {"id": "claude-3-5-haiku-latest", "label": "Claude 3.5 Haiku"},
    ],
    "custom": [
        {"id": "qwen2.5:14b", "label": "Qwen 2.5 14B"},
        {"id": "qwen3.5:4b", "label": "Qwen 3.5 4B"},
    ],
    "molmo3": [
        {"id": "Imaginare/Molmo3-4B-bnb-4bit", "label": "Molmo3-4B 4-bit (Local Vision + Grounding + Video)"},
    ],
}


def mask_secret(value: str | None) -> str | None:
    """Return a non-recoverable masked hint for UI display, never the raw secret."""
    if not value or not value.strip():
        return None
    stripped = value.strip()
    if len(stripped) <= 8:
        return "****"
    return f"{stripped[:3]}...{stripped[-4:]}"


@dataclass(slots=True)
class StudioSettings:
    """Operator-editable non-secret HORUS Studio preferences."""

    ai_provider: str = "auto"  # auto | openai | anthropic | gemini | openrouter | groq | custom | claude-code | omp
    model: str = ""
    base_url: str = ""
    reasoning_effort: str = ""  # "" | low | medium | high | xhigh | max
    claude_command: str = "claude"
    claude_effort: str = ""
    omp_command: str = "omp"  # users can set "omp", "pi", or a custom path
    omp_model: str = ""
    omp_thinking: str = ""
    default_scene: str = "indoor_sar"
    prefer_3d_view: bool = False
    theme: str = "dark"
    # Flight & Vision tuning applied to Studio-launched sessions
    flight_speed_m_s: float = 2.5
    vertical_speed_m_s: float = 1.5
    turn_rate_deg_s: float = 45.0
    arrival_tolerance_m: float = 0.25
    command_ttl_s: float = 30.0
    link_loss_rth_delay_s: float = 30.0
    default_gimbal_pitch_deg: float = -15.0
    camera_max_fps: float = 30.0
    camera_hfov_deg: float = 114.6
    detector_max_fps: float = 5.0
    open_vocab_hz: float = 0.5
    perception_render_width_px: int = 640
    perception_point_compensation: bool = True
    perception_yolo_enabled: bool = True
    perception_reid_enabled: bool = True
    perception_ring_buffer_s: float = 5.0
    executor_control_hz: float = 15.0
    telemetry_max_age_s: float = 1.5
    precision_landing_stall_s: float = 12.0
    ai_max_tokens: int = 8000
    ai_timeout_s: float = 180.0
    ai_max_turns: int = 40
    grounder_url: str = "http://127.0.0.1:8100"
    grounder_backend: str = "auto"  # auto | cloud-vlm | grounding-dino-tiny | owlv2-base-patch16-ensemble
    # Layer 2 Flight Control Engine ("classic" | "autonomy")
    control_system: str = "classic"
    environment_mode: str = "indoor"
    autonomy_grounding_provider: str = "agent"  # agent | moondream | gemini | local | molmo3
    autonomy_sam2_size: str = "sam2.1-hiera-small"  # sam2.1-hiera-tiny | sam2.1-hiera-small | sam2.1-hiera-base-plus
    molmo3_repo_id: str = "Imaginare/Molmo3-4B-bnb-4bit"
    molmo3_vision_mode: str = "video"
    molmo3_max_crops: int = 0
    molmo3_vram_policy: str = "auto"
    molmo3_video_fps: float = 2.0
    molmo3_video_duration_s: float = 6.0
    molmo3_video_max_frames: int = 8
    autonomy_local_mode: str = "managed"  # managed | external
    autonomy_local_model_dir: str = "qwen3.5-4b"
    autonomy_local_base_url: str = "http://127.0.0.1:11434/v1"
    autonomy_local_model: str = "qwen3.5:4b"
    autonomy_local_coord_format: str = "auto"  # auto | xyxy | yxyx
    autonomy_max_calls_per_skill: int = 8
    autonomy_max_calls_per_mission: int = 25
    autonomy_reanchor_cooldown_s: float = 6.0
    autonomy_verify_interval_s: float = 10.0
    custom_system_prompt_classic: str | None = None
    custom_system_prompt_autonomy: str | None = None
    recent_hardware: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "StudioSettings":
        def _pick(key: str, legacy_key: str, default: Any = None) -> Any:
            return data[key] if key in data else data.get(legacy_key, default)

        def _num(key: str, default: float, lo: float, hi: float, *, legacy_key: str | None = None) -> float:
            raw = data[key] if key in data else (data.get(legacy_key, default) if legacy_key else default)
            try:
                val = float(raw)
            except (TypeError, ValueError):
                return default
            return max(lo, min(hi, val))

        def _int(key: str, default: int, lo: int, hi: int, *, legacy_key: str | None = None) -> int:
            raw = data[key] if key in data else (data.get(legacy_key, default) if legacy_key else default)
            try:
                val = int(round(float(raw)))
            except (TypeError, ValueError):
                return default
            return max(lo, min(hi, val))

        raw_gb = str(data.get("grounder_backend", "auto") or "auto").strip().lower()
        grounder_backend = (
            raw_gb
            if raw_gb in {"auto", "cloud-vlm", "grounding-dino-tiny", "owlv2-base-patch16-ensemble"}
            else "auto"
        )
        raw_cs = str(data.get("control_system", "classic") or "classic").strip().lower()
        control_system = (
            "autonomy"
            if raw_cs in {"autonomy", "autonomous", "robotics", "gemini_robotics"}
            else "classic"
        )
        raw_env = str(data.get("environment_mode", "indoor") or "indoor").strip().lower()
        environment_mode = raw_env if raw_env in {"indoor", "outdoor"} else "indoor"
        raw_gp = str(_pick("autonomy_grounding_provider", "robotics_grounding_provider", "agent") or "agent").strip().lower()
        grounding_provider = raw_gp if raw_gp in {"agent", "moondream", "gemini", "local", "molmo3"} else "agent"
        molmo3_repo_id = str(data.get("molmo3_repo_id", "Imaginare/Molmo3-4B-bnb-4bit") or "Imaginare/Molmo3-4B-bnb-4bit").strip()
        raw_mvis = str(data.get("molmo3_vision_mode", "video") or "video").strip().lower()
        molmo3_vision_mode = raw_mvis if raw_mvis in {"video", "image"} else "video"
        raw_mpol = str(data.get("molmo3_vram_policy", "auto") or "auto").strip().lower()
        molmo3_vram_policy = raw_mpol if raw_mpol in {"auto", "coexist", "offload"} else "auto"
        from horus.autonomy.models import normalize_sam2_size

        sam2_size = normalize_sam2_size(_pick("autonomy_sam2_size", "robotics_sam2_size"))
        raw_lm = str(_pick("autonomy_local_mode", "robotics_local_mode", "managed") or "managed").strip().lower()
        local_mode = raw_lm if raw_lm in {"managed", "external"} else "managed"
        local_model_dir = str(_pick("autonomy_local_model_dir", "robotics_local_model_dir", "qwen3.5-4b") or "qwen3.5-4b").strip()
        local_base_url = str(_pick("autonomy_local_base_url", "robotics_local_base_url", "http://127.0.0.1:11434/v1") or "http://127.0.0.1:11434/v1").strip()
        local_model = str(_pick("autonomy_local_model", "robotics_local_model", "qwen3.5:4b") or "qwen3.5:4b").strip()
        raw_cf = str(_pick("autonomy_local_coord_format", "robotics_local_coord_format", "auto") or "auto").strip().lower()
        local_coord_format = raw_cf if raw_cf in {"auto", "xyxy", "yxyx"} else "auto"
        raw_pc = data.get("custom_system_prompt_classic")
        prompt_classic = str(raw_pc).strip() if isinstance(raw_pc, str) and raw_pc.strip() else None
        raw_pa = _pick("custom_system_prompt_autonomy", "custom_system_prompt_robotics")
        prompt_autonomy = str(raw_pa).strip() if isinstance(raw_pa, str) and raw_pa.strip() else None

        return cls(
            ai_provider=str(data.get("ai_provider", "auto") or "auto"),
            model=str(data.get("model", "") or ""),
            base_url=str(data.get("base_url", "") or ""),
            reasoning_effort=str(data.get("reasoning_effort", "") or ""),
            claude_command=str(data.get("claude_command", "claude") or "claude").strip() or "claude",
            claude_effort=str(data.get("claude_effort", "") or ""),
            omp_command=str(data.get("omp_command", "omp") or "omp").strip() or "omp",
            omp_model=str(data.get("omp_model", "") or ""),
            omp_thinking=str(data.get("omp_thinking", "") or ""),
            default_scene=str(data.get("default_scene", "indoor_sar") or "indoor_sar"),
            prefer_3d_view=bool(data.get("prefer_3d_view", False)),
            theme="light" if data.get("theme") == "light" else "dark",
            flight_speed_m_s=_num("flight_speed_m_s", 2.5, 0.3, 12.0),
            vertical_speed_m_s=_num("vertical_speed_m_s", 1.5, 0.2, 3.0),
            turn_rate_deg_s=_num("turn_rate_deg_s", 45.0, 10.0, 120.0),
            arrival_tolerance_m=_num("arrival_tolerance_m", 0.25, 0.1, 2.0),
            command_ttl_s=_num("command_ttl_s", 30.0, 5.0, 120.0),
            link_loss_rth_delay_s=_num("link_loss_rth_delay_s", 30.0, 3.0, 300.0),
            default_gimbal_pitch_deg=_num("default_gimbal_pitch_deg", -15.0, -90.0, 45.0),
            camera_max_fps=_num("camera_max_fps", 30.0, 1.0, 30.0),
            camera_hfov_deg=_num("camera_hfov_deg", 114.6, 1.0, 179.0),
            detector_max_fps=_num("detector_max_fps", 5.0, 1.0, 15.0),
            open_vocab_hz=_num("open_vocab_hz", 0.5, 0.1, 5.0),
            perception_render_width_px=_int("perception_render_width_px", 640, 160, 640),
            perception_point_compensation=bool(data.get("perception_point_compensation", True)),
            perception_yolo_enabled=bool(data.get("perception_yolo_enabled", True)),
            perception_reid_enabled=bool(data.get("perception_reid_enabled", True)),
            perception_ring_buffer_s=_num("perception_ring_buffer_s", 5.0, 1.0, 15.0),
            executor_control_hz=_num("executor_control_hz", 15.0, 10.0, 20.0),
            telemetry_max_age_s=_num("telemetry_max_age_s", 1.5, 0.5, 10.0),
            precision_landing_stall_s=_num("precision_landing_stall_s", 12.0, 3.0, 60.0),
            ai_max_tokens=_int("ai_max_tokens", 8000, 1000, 32000),
            ai_timeout_s=_num("ai_timeout_s", 180.0, 30.0, 600.0),
            ai_max_turns=_int("ai_max_turns", 40, 5, 100),
            grounder_url=str(data.get("grounder_url", "http://127.0.0.1:8100") or "").strip(),
            grounder_backend=grounder_backend,
            control_system=control_system,
            environment_mode=environment_mode,
            autonomy_grounding_provider=grounding_provider,
            autonomy_sam2_size=sam2_size,
            molmo3_repo_id=molmo3_repo_id,
            molmo3_vision_mode=molmo3_vision_mode,
            molmo3_max_crops=_int("molmo3_max_crops", 0, 0, 24),
            molmo3_vram_policy=molmo3_vram_policy,
            molmo3_video_fps=_num("molmo3_video_fps", 2.0, 0.25, 4.0),
            molmo3_video_duration_s=_num("molmo3_video_duration_s", 6.0, 1.0, 30.0),
            molmo3_video_max_frames=_int("molmo3_video_max_frames", 8, 2, 32),
            autonomy_local_mode=local_mode,
            autonomy_local_model_dir=local_model_dir,
            autonomy_local_base_url=local_base_url,
            autonomy_local_model=local_model,
            autonomy_local_coord_format=local_coord_format,
            autonomy_max_calls_per_skill=_int("autonomy_max_calls_per_skill", 8, 1, 50, legacy_key="robotics_max_calls_per_skill"),
            autonomy_max_calls_per_mission=_int("autonomy_max_calls_per_mission", 25, 1, 200, legacy_key="robotics_max_calls_per_mission"),
            autonomy_reanchor_cooldown_s=_num("autonomy_reanchor_cooldown_s", 6.0, 1.0, 60.0, legacy_key="robotics_reanchor_cooldown_s"),
            autonomy_verify_interval_s=_num("autonomy_verify_interval_s", 10.0, 0.0, 120.0, legacy_key="robotics_verify_interval_s"),
            custom_system_prompt_classic=prompt_classic,
            custom_system_prompt_autonomy=prompt_autonomy,
            recent_hardware=list(data.get("recent_hardware") or [])[:8],
        )


def _atomic_write_json(path: Path, payload: Mapping[str, Any], *, secret: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if secret and os.name == "posix":
        tmp.chmod(stat.S_IRUSR | stat.S_IWUSR)
    os.replace(tmp, path)
    if secret and os.name == "posix":
        path.chmod(stat.S_IRUSR | stat.S_IWUSR)


class StudioSettingsStore:
    """Loads/saves ``settings.json`` and write-only ``secrets.json`` (0600)."""

    def __init__(self, config_dir: Path | None = None) -> None:
        self.config_dir = Path(config_dir) if config_dir is not None else default_config_dir()
        self.settings_path = self.config_dir / "settings.json"
        self.secrets_path = self.config_dir / "secrets.json"

    def load_settings(self) -> StudioSettings:
        if not self.settings_path.is_file():
            return StudioSettings()
        try:
            raw = json.loads(self.settings_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return StudioSettings()
        if not isinstance(raw, Mapping):
            return StudioSettings()
        return StudioSettings.from_dict(raw)

    def save_settings(self, settings: StudioSettings) -> StudioSettings:
        _atomic_write_json(self.settings_path, asdict(settings), secret=False)
        return settings

    def load_secrets(self) -> dict[str, str]:
        if not self.secrets_path.is_file():
            return {}
        try:
            raw = json.loads(self.secrets_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        if not isinstance(raw, Mapping):
            return {}
        return {
            key: str(val).strip()
            for key, val in raw.items()
            if key in SECRET_KEYS and isinstance(val, str) and val.strip()
        }

    def update_secrets(self, updates: Mapping[str, str | None]) -> None:
        current = self.load_secrets()
        for key, value in updates.items():
            if key not in SECRET_KEYS:
                continue
            if value is None or not str(value).strip():
                current.pop(key, None)
            else:
                current[key] = str(value).strip()
        _atomic_write_json(self.secrets_path, current, secret=True)

    def get_secret(self, key: str) -> str | None:
        stored = self.load_secrets().get(key)
        if stored:
            return stored
        env_val = os.environ.get(key)
        return env_val.strip() if env_val and env_val.strip() else None

    def peek_mcp_token(self) -> str | None:
        """Return the configured Drone board MCP token (env override first, then persisted secret)."""
        env_val = os.environ.get("HORUS_MCP_TOKEN")
        if env_val and env_val.strip():
            return env_val.strip()
        stored = self.load_secrets().get("HORUS_MCP_TOKEN")
        return stored.strip() if stored and stored.strip() else None

    def get_or_create_mcp_token(self) -> str:
        """Return the stable Drone board MCP token, generating and persisting one if absent."""
        existing = self.peek_mcp_token()
        if existing:
            return existing
        token = secrets.token_urlsafe(24)
        self.update_secrets({"HORUS_MCP_TOKEN": token})
        return token

    def resolve_ai_config(self) -> dict[str, Any]:
        """Resolve effective AI provider, model, base_url, api_key, and configuration status."""
        settings = self.load_settings()
        provider = settings.ai_provider.strip().lower() or "auto"

        if provider == "auto":
            if self.get_secret("OPENAI_API_KEY"):
                provider = "openai"
            elif self.get_secret("ANTHROPIC_API_KEY"):
                provider = "anthropic"
            elif self.get_secret("GEMINI_API_KEY"):
                provider = "gemini"
            elif self.get_secret("OPENROUTER_API_KEY"):
                provider = "openrouter"
            elif self.get_secret("GROQ_API_KEY"):
                provider = "groq"
            elif shutil.which(settings.claude_command or "claude"):
                provider = "claude-code"
            elif shutil.which(settings.omp_command or "omp") or shutil.which("pi"):
                provider = "omp"
            else:
                return {
                    "configured": False,
                    "provider": "unconfigured",
                    "effective_provider": "claude-code",
                    "model": "",
                    "base_url": None,
                    "api_key": None,
                    "reasoning_effort": settings.reasoning_effort or None,
                    "detail": "No AI key or CLI detected yet. Add one in Settings or fly manually.",
                }

        model = settings.model.strip() or DEFAULT_MODELS.get(provider, "")
        effort = settings.reasoning_effort.strip() or None

        if provider == "openai":
            key = self.get_secret("OPENAI_API_KEY")
            return {
                "configured": bool(key),
                "provider": "openai",
                "effective_provider": "openai",
                "model": model,
                "base_url": settings.base_url.strip() or None,
                "api_key": key,
                "reasoning_effort": effort,
                "detail": "OpenAI API ready" if key else "OPENAI_API_KEY missing",
            }
        if provider == "anthropic":
            key = self.get_secret("ANTHROPIC_API_KEY")
            return {
                "configured": bool(key),
                "provider": "anthropic",
                "effective_provider": "anthropic",
                "model": model,
                "base_url": settings.base_url.strip() or None,
                "api_key": key,
                "reasoning_effort": None,
                "detail": "Anthropic API ready" if key else "ANTHROPIC_API_KEY missing",
            }
        if provider == "gemini":
            key = self.get_secret("GEMINI_API_KEY")
            return {
                "configured": bool(key),
                "provider": "gemini",
                "effective_provider": "openai",
                "model": model,
                "base_url": GEMINI_OPENAI_BASE_URL,
                "api_key": key,
                "reasoning_effort": effort,
                "detail": "Google Gemini API ready" if key else "GEMINI_API_KEY missing",
            }
        if provider == "openrouter":
            key = self.get_secret("OPENROUTER_API_KEY")
            return {
                "configured": bool(key),
                "provider": "openrouter",
                "effective_provider": "openai",
                "model": model,
                "base_url": OPENROUTER_BASE_URL,
                "api_key": key,
                "reasoning_effort": effort,
                "detail": "OpenRouter API ready" if key else "OPENROUTER_API_KEY missing",
            }
        if provider == "groq":
            key = self.get_secret("GROQ_API_KEY")
            return {
                "configured": bool(key),
                "provider": "groq",
                "effective_provider": "openai",
                "model": model,
                "base_url": GROQ_BASE_URL,
                "api_key": key,
                "reasoning_effort": effort,
                "detail": "Groq API ready" if key else "GROQ_API_KEY missing",
            }
        if provider == "custom":
            base_url = settings.base_url.strip() or "http://127.0.0.1:11434/v1"
            key = self.get_secret("CUSTOM_API_KEY") or "local"
            return {
                "configured": True,
                "provider": "custom",
                "effective_provider": "openai",
                "model": model,
                "base_url": base_url,
                "api_key": key,
                "reasoning_effort": effort,
                "detail": f"Custom OpenAI endpoint ({base_url})",
            }
        if provider == "claude-code":
            cmd = settings.claude_command or "claude"
            found = shutil.which(cmd) is not None
            return {
                "configured": found,
                "provider": "claude-code",
                "effective_provider": "claude-code",
                "model": model,
                "base_url": None,
                "api_key": None,
                "reasoning_effort": settings.claude_effort or effort,
                "detail": f"Claude Code CLI ready ({cmd})" if found else f"`{cmd}` CLI not found on PATH",
            }
        if provider == "omp":
            cmd = settings.omp_command or "omp"
            found = shutil.which(cmd) is not None
            return {
                "configured": found,
                "provider": "omp",
                "effective_provider": "omp",
                "model": settings.omp_model or model,
                "base_url": None,
                "api_key": None,
                "reasoning_effort": settings.omp_thinking or effort,
                "detail": f"OMP/Pi CLI ready ({cmd})" if found else f"`{cmd}` CLI not found on PATH",
            }
        if provider == "molmo3":
            from horus.autonomy.models import molmo3_readiness

            r = molmo3_readiness()
            return {
                "configured": bool(r["ready"]),
                "provider": "molmo3",
                "effective_provider": "molmo3",
                "model": settings.molmo3_repo_id,
                "base_url": None,
                "api_key": None,
                "reasoning_effort": None,
                "detail": (
                    f"Molmo3-4B ready ({r['path']})"
                    if r["ready"]
                    else str(r.get("fix_hint") or "Run `horus setup --molmo3`")
                ),
            }
        raise ValueError(f"unsupported ai_provider {provider!r}")

    def commander_settings(self) -> tuple[CommanderSettings, str | None, dict[str, Any]]:
        """Build a ``CommanderSettings`` and API key from current Studio settings."""
        settings = self.load_settings()
        resolved = self.resolve_ai_config()
        eff = resolved["effective_provider"]
        effort = resolved["reasoning_effort"]
        model = resolved["model"] or "claude-3-5-sonnet-latest"
        if eff == "claude-code":
            c_model = model if model not in {"default", ""} else None
            c_effort = settings.claude_effort or effort
            cs = CommanderSettings(
                provider="claude-code",
                claude_command=settings.claude_command or "claude",
                claude_model=c_model,
                claude_effort=c_effort if c_effort in {"low", "medium", "high", "xhigh", "max"} else None,
                max_tokens=settings.ai_max_tokens,
                timeout_s=settings.ai_timeout_s,
                max_turns=settings.ai_max_turns,
            )
            return cs, None, resolved
        if eff == "omp":
            o_model = settings.omp_model or (model if model not in {"default", ""} else None)
            o_think = settings.omp_thinking or effort
            cs = CommanderSettings(
                provider="omp",
                omp_command=settings.omp_command or "omp",
                omp_model=o_model,
                omp_thinking=o_think if o_think in {"off", "minimal", "low", "medium", "high", "xhigh", "max"} else None,
                max_tokens=settings.ai_max_tokens,
                timeout_s=settings.ai_timeout_s,
                max_turns=settings.ai_max_turns,
            )
            return cs, None, resolved
        if eff == "molmo3":
            cs = CommanderSettings(
                provider="molmo3",
                model=settings.molmo3_repo_id,
                max_tokens=settings.ai_max_tokens,
                timeout_s=settings.ai_timeout_s,
                max_turns=settings.ai_max_turns,
                molmo3_vision_mode=settings.molmo3_vision_mode,
                molmo3_video_fps=settings.molmo3_video_fps,
                molmo3_video_duration_s=settings.molmo3_video_duration_s,
                molmo3_video_max_frames=settings.molmo3_video_max_frames,
                molmo3_max_crops=settings.molmo3_max_crops,
                molmo3_vram_policy=settings.molmo3_vram_policy,
            )
            return cs, None, resolved
        cs = CommanderSettings(
            provider=eff,
            model=model,
            base_url=resolved["base_url"],
            reasoning_effort=effort if eff == "openai" else None,
            max_tokens=settings.ai_max_tokens,
            timeout_s=settings.ai_timeout_s,
            max_turns=settings.ai_max_turns,
        )
        return cs, resolved["api_key"], resolved

    def public_view(self, *, board_autonomy: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Return settings + masked secret hints (never raw keys) for HTTP responses."""
        from horus.autonomy.key_manager import get_gemini_key_status, get_moondream_key_status
        from horus.autonomy.models import check_autonomy_readiness

        settings = self.load_settings()
        oracle = board_autonomy is not None and board_autonomy.get("tracker") == "oracle"
        board_readiness = board_autonomy.get("readiness") if oracle and board_autonomy is not None else None
        secrets = self.load_secrets()
        resolved = self.resolve_ai_config()
        configured_flags = {}
        hints = {}
        for key in SECRET_KEYS:
            val = secrets.get(key) or os.environ.get(key) or ""
            val = val.strip()
            configured_flags[key] = bool(val)
            hints[key] = mask_secret(val)
        return {
            "settings": asdict(settings),
            "secrets_configured": configured_flags,
            "secrets_hints": hints,
            "ai_status": {
                "configured": resolved["configured"],
                "provider": resolved["provider"],
                "effective_provider": resolved["effective_provider"],
                "model": resolved["model"],
                "detail": resolved["detail"],
            },
            "autonomy": {
                "control_system": settings.control_system,
                "environment_mode": settings.environment_mode,
                "grounding_provider": settings.autonomy_grounding_provider,
                "sam2_size": settings.autonomy_sam2_size,
                "tracker": "oracle" if oracle else f"DAM4SAM ({settings.autonomy_sam2_size})",
                "moondream_key": get_moondream_key_status(self),
                "gemini_key": get_gemini_key_status(self),
                "local_vlm": {
                    "mode": settings.autonomy_local_mode,
                    "model_dir": settings.autonomy_local_model_dir,
                    "base_url": settings.autonomy_local_base_url,
                    "model": settings.autonomy_local_model,
                    "coord_format": settings.autonomy_local_coord_format,
                    "api_key_configured": configured_flags.get("AUTONOMY_LOCAL_API_KEY", False) or configured_flags.get("ROBOTICS_LOCAL_API_KEY", False),
                    "api_key_hint": hints.get("AUTONOMY_LOCAL_API_KEY") or hints.get("ROBOTICS_LOCAL_API_KEY"),
                },
                "readiness": board_readiness or check_autonomy_readiness(
                    sam2_size=settings.autonomy_sam2_size,
                    grounding_provider=settings.autonomy_grounding_provider,
                    local_mode=settings.autonomy_local_mode,
                    local_model_dir=settings.autonomy_local_model_dir,
                    local_base_url=settings.autonomy_local_base_url,
                    oracle=oracle,
                ),
                "limits": {
                    "max_calls_per_skill": settings.autonomy_max_calls_per_skill,
                    "max_calls_per_mission": settings.autonomy_max_calls_per_mission,
                    "reanchor_cooldown_s": settings.autonomy_reanchor_cooldown_s,
                    "verify_interval_s": settings.autonomy_verify_interval_s,
                },
            },
        }


def test_ai_connection(
    store: StudioSettingsStore,
    *,
    http_client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Verify the currently configured AI provider credentials or CLI availability."""
    resolved = store.resolve_ai_config()
    if not resolved["configured"]:
        return {"ok": False, "provider": resolved["provider"], "detail": resolved["detail"]}
    provider = resolved["provider"]
    if provider in {"claude-code", "omp", "molmo3"}:
        return {"ok": True, "provider": provider, "detail": resolved["detail"]}

    api_key = resolved["api_key"] or ""
    base_url = (resolved["base_url"] or (
        "https://api.anthropic.com" if provider == "anthropic" else "https://api.openai.com/v1"
    )).rstrip("/")

    owns = http_client is None
    client = http_client or httpx.Client(timeout=10.0)
    try:
        if provider == "anthropic":
            resp = client.get(
                f"{base_url}/v1/models",
                headers={"x-api-key": api_key, "anthropic-version": "2023-06-01"},
            )
        else:
            resp = client.get(
                f"{base_url}/models",
                headers={"Authorization": f"Bearer {api_key}"},
            )
        if 200 <= resp.status_code < 300:
            return {"ok": True, "provider": provider, "detail": f"Connected ({resp.status_code})"}
        return {"ok": False, "provider": provider, "detail": f"HTTP {resp.status_code} from {base_url}"}
    except httpx.HTTPError as exc:
        return {"ok": False, "provider": provider, "detail": f"Connection error: {exc}"}
    finally:
        if owns:
            client.close()


test_ai_connection.__test__ = False  # type: ignore[attr-defined]


def list_ai_provider_models(
    store: StudioSettingsStore,
    provider: str | None = None,
    *,
    base_url_override: str | None = None,
    api_key_override: str | None = None,
    http_client: httpx.Client | None = None,
    timeout_s: float = 10.0,
) -> dict[str, Any]:
    """Fetch live model catalog for the requested (or active) AI Pilot provider with graceful fallback."""
    settings = store.load_settings()
    raw_provider = (provider or settings.ai_provider or "auto").strip().lower()
    if raw_provider == "auto":
        eff_provider = str(store.resolve_ai_config().get("provider") or "unconfigured")
    else:
        eff_provider = raw_provider

    default_model = DEFAULT_MODELS.get(eff_provider, "")
    fallback_models = list(FALLBACK_PROVIDER_MODELS.get(eff_provider, ()))

    if eff_provider in {"claude-code", "omp", "molmo3", "unconfigured"}:
        return {
            "ok": eff_provider != "unconfigured",
            "provider": eff_provider,
            "models": fallback_models if eff_provider == "molmo3" else [],
            "default_model": default_model,
            "source": "fallback",
            "error": None if eff_provider != "unconfigured" else "No active AI provider configured.",
        }

    custom_url = (
        (base_url_override if base_url_override is not None else settings.base_url).strip()
        if eff_provider in {"openai", "anthropic", "custom"}
        else ""
    )
    secret_map = {
        "openai": "OPENAI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
        "gemini": "GEMINI_API_KEY",
        "openrouter": "OPENROUTER_API_KEY",
        "groq": "GROQ_API_KEY",
        "custom": "CUSTOM_API_KEY",
    }
    secret_name = secret_map.get(eff_provider)
    api_key = (api_key_override or "").strip() or (store.get_secret(secret_name) if secret_name else None) or ""

    if eff_provider not in {"openrouter", "custom"} and not api_key:
        return {
            "ok": False,
            "provider": eff_provider,
            "models": fallback_models,
            "default_model": default_model,
            "source": "fallback",
            "error": f"Save {secret_name} to load live {eff_provider} models.",
        }

    headers: dict[str, str] = {}
    if eff_provider == "anthropic":
        url = f"{(custom_url or 'https://api.anthropic.com').rstrip('/')}/v1/models"
        headers = {"x-api-key": api_key, "anthropic-version": "2023-06-01"}
    else:
        default_urls = {
            "openai": "https://api.openai.com/v1",
            "gemini": GEMINI_OPENAI_BASE_URL.rstrip("/"),
            "openrouter": OPENROUTER_BASE_URL,
            "groq": GROQ_BASE_URL,
            "custom": "http://127.0.0.1:11434/v1",
        }
        root = (custom_url or default_urls.get(eff_provider, "https://api.openai.com/v1")).rstrip("/")
        url = f"{root}/models"
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

    owns = http_client is None
    client = http_client or httpx.Client(timeout=timeout_s, follow_redirects=True)
    try:
        resp = client.get(url, headers=headers, timeout=timeout_s)
        if not (200 <= resp.status_code < 300):
            return {
                "ok": False,
                "provider": eff_provider,
                "models": fallback_models,
                "default_model": default_model,
                "source": "fallback",
                "error": f"HTTP {resp.status_code} from {eff_provider} /models",
            }
        body = resp.json()
        raw_items = body.get("data") if isinstance(body, Mapping) else None
        if not isinstance(raw_items, list) and isinstance(body, Mapping):
            raw_items = body.get("models")
        if not isinstance(raw_items, list):
            raw_items = []

        non_chat_tokens = ("whisper", "tts", "embedding", "moderation", "dall-e", "playai-tts", "orpheus")
        seen: set[str] = set()
        models: list[dict[str, str]] = []
        for item in raw_items:
            if not isinstance(item, Mapping):
                continue
            mid = str(item.get("id") or item.get("name") or "").strip()
            if not mid:
                continue
            if eff_provider == "gemini" and mid.startswith("models/"):
                mid = mid[len("models/") :]
            mid_low = mid.lower()
            if any(tok in mid_low for tok in non_chat_tokens):
                continue
            if mid in seen:
                continue
            seen.add(mid)
            disp = str(item.get("display_name") or item.get("name") or "").strip()
            label = f"{disp} ({mid})" if disp and disp != mid else mid
            models.append({"id": mid, "label": label})

        models.sort(key=lambda m: (m["id"].lower() != default_model.lower(), m["id"].lower()))
        return {
            "ok": True,
            "provider": eff_provider,
            "models": models,
            "default_model": default_model,
            "source": "live",
            "error": None,
        }
    except Exception as exc:
        return {
            "ok": False,
            "provider": eff_provider,
            "models": fallback_models,
            "default_model": default_model,
            "source": "fallback",
            "error": f"Could not fetch live models: {exc}",
        }
    finally:
        if owns:
            client.close()
