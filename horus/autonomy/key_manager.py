"""Shared Moondream and Gemini API key resolution, masking, redaction, safe .env updates, and connection tests."""

from __future__ import annotations

import base64
from dataclasses import dataclass
import os
from pathlib import Path
import re
import stat
import time
from typing import Any, Callable, Mapping

import cv2
from dotenv import dotenv_values
import httpx
import numpy as np

from horus.paths import detect_project_root

GEMINI_ROBOTICS_MODEL = "gemini-robotics-er-2-preview"
GEMINI_ROBOTICS_API_VERSION = "v1beta"

MOONDREAM_BASE_URL = "https://api.moondream.ai/v1"
MOONDREAM_MODEL = "moondream3.1-9B-A2B"

_KEY_PATTERN = re.compile(
    r"(?:AIza[0-9A-Za-z_\-]{20,}|AQ\.[0-9A-Za-z_\-]{20,}|md_[0-9A-Za-z_\-]{12,}|eyJ[0-9A-Za-z_\-]{10,}\.[0-9A-Za-z_\-]{10,}\.[0-9A-Za-z_\-]{10,})"
)


def default_env_path(env_path: Path | str | None = None) -> Path:
    if env_path is not None:
        return Path(env_path).expanduser()
    root = detect_project_root()
    if root is not None:
        return root / ".env"
    return Path.cwd() / ".env"


def mask_key_4x4(value: str | None) -> str | None:
    """Return a non-recoverable 4...4 masked hint like `AIza...oEfw`, never the raw secret."""
    if not value or not str(value).strip():
        return None
    stripped = str(value).strip()
    if len(stripped) <= 8:
        return "****"
    return f"{stripped[:4]}...{stripped[-4:]}"


def mask_gemini_key(value: str | None) -> str | None:
    """Return a non-recoverable masked hint like `AIza...oEfw`, never the raw secret."""
    return mask_key_4x4(value)


def mask_moondream_key(value: str | None) -> str | None:
    """Return a non-recoverable masked hint for Moondream API keys, never the raw secret."""
    return mask_key_4x4(value)


def redact_secrets(value: Any, *extra_keys: str | None) -> Any:
    """Redact any Google/Gemini or Moondream API keys from strings, mappings, and sequences."""
    keys = [str(k).strip() for k in extra_keys if k and str(k).strip()]
    if isinstance(value, str):
        out = value
        for k in keys:
            out = out.replace(k, "[REDACTED]")
        out = _KEY_PATTERN.sub("[REDACTED]", out)
        return out
    if isinstance(value, Mapping):
        return {k: redact_secrets(v, *keys) for k, v in value.items()}
    if isinstance(value, list):
        return [redact_secrets(v, *keys) for v in value]
    if isinstance(value, tuple):
        return tuple(redact_secrets(v, *keys) for v in value)
    return value


def redact_gemini_key(value: Any, *extra_keys: str | None) -> Any:
    """Backward-compatible alias for `redact_secrets`."""
    return redact_secrets(value, *extra_keys)


def _read_env_key(env_file: Path, key_name: str) -> str | None:
    if not env_file.is_file():
        return None
    try:
        vals = dotenv_values(env_file)
    except Exception:
        return None
    raw = vals.get(key_name)
    return str(raw).strip() if raw and str(raw).strip() else None


@dataclass(frozen=True, slots=True)
class ResolvedGroundingKey:
    api_key: str | None
    source: str  # "autonomy_settings" | "ai_pilot" | "env" | "none"

    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    @property
    def masked_key(self) -> str | None:
        return mask_key_4x4(self.api_key)

    def to_status_dict(self) -> dict[str, Any]:
        return {
            "configured": self.configured,
            "source": self.source,
            "masked_key": self.masked_key,
        }


ResolvedGeminiKey = ResolvedGroundingKey


def resolve_gemini_key(
    store: Any | None = None,
    *,
    env_path: Path | str | None = None,
    environ: Mapping[str, str] | None = None,
) -> ResolvedGroundingKey:
    """Resolve Gemini API key in priority order:
    1. Dedicated Robotics override (`GEMINI_ROBOTICS_API_KEY` secret or `HORUS_GEMINI_ROBOTICS_API_KEY` env)
    2. Existing Gemini provider key saved in AI Pilot (`GEMINI_API_KEY` in `secrets.json`)
    3. `GEMINI_API_KEY` in `.env` or process environment
    4. None
    """
    env_map = os.environ if environ is None else environ
    secrets: dict[str, str] = {}
    if store is not None and hasattr(store, "load_secrets"):
        try:
            secrets = dict(store.load_secrets())
        except Exception:
            secrets = {}

    rob_secret = (secrets.get("GEMINI_ROBOTICS_API_KEY") or "").strip()
    if rob_secret:
        return ResolvedGroundingKey(api_key=rob_secret, source="autonomy_settings")
    rob_env = (env_map.get("HORUS_GEMINI_ROBOTICS_API_KEY") or "").strip()
    if rob_env:
        return ResolvedGroundingKey(api_key=rob_env, source="autonomy_settings")

    pilot_secret = (secrets.get("GEMINI_API_KEY") or "").strip()
    if pilot_secret:
        return ResolvedGroundingKey(api_key=pilot_secret, source="ai_pilot")

    env_file = default_env_path(env_path)
    file_val = _read_env_key(env_file, "GEMINI_API_KEY")
    proc_val = (env_map.get("GEMINI_API_KEY") or "").strip() or None
    if proc_val or file_val:
        return ResolvedGroundingKey(api_key=proc_val or file_val, source="env")

    return ResolvedGroundingKey(api_key=None, source="none")


def resolve_moondream_key(
    store: Any | None = None,
    *,
    env_path: Path | str | None = None,
    environ: Mapping[str, str] | None = None,
) -> ResolvedGroundingKey:
    """Resolve Moondream Cloud API key from Studio secrets, process env, or `.env`."""
    env_map = os.environ if environ is None else environ
    secrets: dict[str, str] = {}
    if store is not None and hasattr(store, "load_secrets"):
        try:
            secrets = dict(store.load_secrets())
        except Exception:
            secrets = {}

    secret_val = (secrets.get("MOONDREAM_API_KEY") or "").strip()
    if secret_val:
        return ResolvedGroundingKey(api_key=secret_val, source="autonomy_settings")

    proc_val = (env_map.get("MOONDREAM_API_KEY") or "").strip() or None
    if proc_val:
        return ResolvedGroundingKey(api_key=proc_val, source="env")

    env_file = default_env_path(env_path)
    file_val = _read_env_key(env_file, "MOONDREAM_API_KEY")
    if file_val:
        return ResolvedGroundingKey(api_key=file_val, source="env")

    return ResolvedGroundingKey(api_key=None, source="none")


def get_gemini_key_status(
    store: Any | None = None,
    *,
    env_path: Path | str | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Return `{configured, source, masked_key}` without ever exposing the raw key."""
    return resolve_gemini_key(store, env_path=env_path, environ=environ).to_status_dict()


def get_moondream_key_status(
    store: Any | None = None,
    *,
    env_path: Path | str | None = None,
    environ: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Return `{configured, source, masked_key}` for Moondream without exposing the raw key."""
    return resolve_moondream_key(store, env_path=env_path, environ=environ).to_status_dict()


def update_env_key(
    key_name: str,
    value: str | None,
    *,
    env_path: Path | str | None = None,
) -> Path:
    """Safely update or remove `key_name` in `.env` without disturbing other entries or comments."""
    target = default_env_path(env_path)
    cleaned = str(value).strip() if value is not None else ""
    existing_lines: list[str] = []
    if target.is_file():
        existing_lines = target.read_text(encoding="utf-8").splitlines(keepends=True)

    pattern = re.compile(rf"^\s*(?:export\s+)?{re.escape(key_name)}\s*=")
    new_lines: list[str] = []
    replaced = False

    if cleaned:
        needs_quotes = any(ch in cleaned for ch in (" ", "#", '"', "'"))
        rendered_val = f'"{cleaned}"' if needs_quotes else cleaned
        replacement_line = f"{key_name}={rendered_val}\n"
        for line in existing_lines:
            if pattern.match(line):
                if not replaced:
                    new_lines.append(replacement_line)
                    replaced = True
            else:
                new_lines.append(line)
        if not replaced:
            if new_lines and not new_lines[-1].endswith("\n"):
                new_lines[-1] = new_lines[-1] + "\n"
            new_lines.append(replacement_line)
    else:
        for line in existing_lines:
            if pattern.match(line):
                if not replaced:
                    new_lines.append(f"{key_name}=\n")
                    replaced = True
            else:
                new_lines.append(line)

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.tmp")
    tmp.write_text("".join(new_lines), encoding="utf-8")
    if os.name == "posix":
        tmp.chmod(stat.S_IRUSR | stat.S_IWUSR)
    os.replace(tmp, target)
    if os.name == "posix":
        target.chmod(stat.S_IRUSR | stat.S_IWUSR)
    return target


def save_gemini_key(
    api_key: str,
    *,
    store: Any | None = None,
    env_path: Path | str | None = None,
    environ: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Save Gemini API key cleanly to `.env`, process env, and Studio secret store."""
    cleaned = str(api_key or "").strip()
    if not cleaned:
        raise ValueError("API key must not be empty")
    update_env_key("GEMINI_API_KEY", cleaned, env_path=env_path)
    target_env = os.environ if environ is None else environ
    target_env["GEMINI_API_KEY"] = cleaned
    if store is not None and hasattr(store, "update_secrets"):
        store.update_secrets({"GEMINI_ROBOTICS_API_KEY": cleaned})
    return get_gemini_key_status(store, env_path=env_path, environ=target_env)


def clear_gemini_key(
    *,
    store: Any | None = None,
    env_path: Path | str | None = None,
    environ: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Clear saved Gemini key from Autonomous Vision settings, AI Pilot secret store, `.env`, and process env."""
    target_env = os.environ if environ is None else environ
    target_env.pop("GEMINI_API_KEY", None)
    target_env.pop("HORUS_GEMINI_ROBOTICS_API_KEY", None)
    update_env_key("GEMINI_API_KEY", None, env_path=env_path)
    if store is not None and hasattr(store, "update_secrets"):
        store.update_secrets({"GEMINI_ROBOTICS_API_KEY": None, "GEMINI_API_KEY": None})
    return get_gemini_key_status(store, env_path=env_path, environ=target_env)


def save_moondream_key(
    api_key: str,
    *,
    store: Any | None = None,
    env_path: Path | str | None = None,
    environ: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Save Moondream Cloud API key cleanly to `.env`, process env, and Studio secret store."""
    cleaned = str(api_key or "").strip()
    if not cleaned:
        raise ValueError("API key must not be empty")
    update_env_key("MOONDREAM_API_KEY", cleaned, env_path=env_path)
    target_env = os.environ if environ is None else environ
    target_env["MOONDREAM_API_KEY"] = cleaned
    if store is not None and hasattr(store, "update_secrets"):
        store.update_secrets({"MOONDREAM_API_KEY": cleaned})
    return get_moondream_key_status(store, env_path=env_path, environ=target_env)


def clear_moondream_key(
    *,
    store: Any | None = None,
    env_path: Path | str | None = None,
    environ: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Clear saved Moondream key from Studio secret store, `.env`, and process env."""
    target_env = os.environ if environ is None else environ
    target_env.pop("MOONDREAM_API_KEY", None)
    update_env_key("MOONDREAM_API_KEY", None, env_path=env_path)
    if store is not None and hasattr(store, "update_secrets"):
        store.update_secrets({"MOONDREAM_API_KEY": None})
    return get_moondream_key_status(store, env_path=env_path, environ=target_env)


def classify_gemini_error(exc: BaseException, *secret_keys: str | None) -> tuple[str, str]:
    """Classify a Gemini SDK / HTTP exception into `error_kind` and a redacted user-facing message."""
    raw = redact_secrets(f"{type(exc).__name__}: {exc}", *secret_keys)
    low = raw.lower()

    status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if status_code is None:
        resp = getattr(exc, "response", None)
        if resp is not None:
            status_code = getattr(resp, "status_code", None)

    if status_code == 403 or "403" in low or "permission_denied" in low or "forbidden" in low:
        return (
            "restricted_key",
            "HTTP 403: Access denied for gemini-robotics-er-2-preview. "
            "If you are using an older imported Google Cloud key, add an API restriction to "
            "Generative Language API in Google Cloud Console, or create a new key in Google AI Studio.",
        )
    if status_code == 401 or "401" in low or "unauthenticated" in low or "api key not valid" in low or "invalid api key" in low:
        return (
            "auth",
            "Authentication failed (invalid or unauthorized Gemini API key). Check your key in Settings.",
        )
    if status_code == 429 or "429" in low or "resource_exhausted" in low or "quota" in low or "rate limit" in low:
        return (
            "quota",
            "Gemini API quota or rate limit exceeded. Wait briefly or review your AI Studio quota.",
        )
    if status_code == 503 or "503" in low or "unavailable" in low:
        return ("transient", f"Gemini API temporarily unavailable (503): {raw}")
    if (
        isinstance(exc, (TimeoutError, ConnectionError, OSError, httpx.TimeoutException, httpx.ConnectError))
        or "timeout" in low
        or "timed out" in low
        or "connect" in low
        or "dns" in low
        or "network" in low
    ):
        return ("network", f"Network or timeout error reaching Gemini API: {raw}")
    return ("other", raw)


def classify_moondream_http_error(
    status_code: int | None,
    body_text: str,
    *secret_keys: str | None,
) -> tuple[str, str]:
    """Classify a Moondream Cloud HTTP error status into `(error_kind, redacted_message)`."""
    cleaned = redact_secrets((body_text or "").strip(), *secret_keys)[:240]
    if status_code in (401, 403):
        return (
            "invalid_key",
            "Moondream Cloud rejected the API key (HTTP 401/403). Check your key at console.moondream.ai.",
        )
    if status_code == 429:
        return (
            "quota",
            "Moondream Cloud rate limit or quota exceeded (HTTP 429). Wait briefly or check your plan.",
        )
    if status_code == 404:
        return (
            "model_not_found",
            f"Moondream endpoint or model `{MOONDREAM_MODEL}` not found (HTTP 404). {cleaned}",
        )
    if status_code == 503:
        return ("transient", f"Moondream Cloud temporarily unavailable (HTTP 503). {cleaned}")
    if status_code == 400:
        return ("bad_request", f"Moondream Cloud rejected the request (HTTP 400). {cleaned}")
    return ("other", f"Moondream Cloud HTTP {status_code}: {cleaned}".strip())


def _tiny_test_jpeg_data_url() -> str:
    img = np.zeros((16, 16, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        raise RuntimeError("Failed to generate 16x16 JPEG")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def test_gemini_connection(
    store: Any | None = None,
    *,
    api_key_override: str | None = None,
    env_path: Path | str | None = None,
    client_factory: Callable[[str], Any] | None = None,
    timeout_s: float = 8.0,
) -> dict[str, Any]:
    """Send a minimal text ping to `gemini-robotics-er-2-preview` via Interactions API."""
    key = (api_key_override or "").strip() or resolve_gemini_key(store, env_path=env_path).api_key
    if not key:
        return {
            "ok": False,
            "provider": "gemini",
            "latency_ms": 0,
            "model": GEMINI_ROBOTICS_MODEL,
            "error": "No Gemini API key configured. Paste a key and save it, or set GEMINI_API_KEY in .env.",
            "error_kind": "auth",
        }

    api_version = (os.environ.get("HORUS_GEMINI_API_VERSION") or GEMINI_ROBOTICS_API_VERSION).strip() or "v1beta"
    if client_factory is None:
        from google import genai

        def client_factory(k: str) -> Any:
            return genai.Client(api_key=k, http_options={"api_version": api_version})

    started = time.perf_counter()
    try:
        client = client_factory(key)
        client.interactions.create(
            model=GEMINI_ROBOTICS_MODEL,
            api_version=api_version,
            input="Reply with OK.",
            generation_config={"thinking_level": "minimal", "max_output_tokens": 16},
            timeout=timeout_s,
        )
        latency_ms = int(round((time.perf_counter() - started) * 1000.0))
        return {
            "ok": True,
            "provider": "gemini",
            "latency_ms": latency_ms,
            "model": GEMINI_ROBOTICS_MODEL,
            "error": None,
            "error_kind": None,
        }
    except Exception as exc:
        latency_ms = int(round((time.perf_counter() - started) * 1000.0))
        kind, msg = classify_gemini_error(exc, key)
        return {
            "ok": False,
            "provider": "gemini",
            "latency_ms": latency_ms,
            "model": GEMINI_ROBOTICS_MODEL,
            "error": msg,
            "error_kind": kind,
        }


test_gemini_connection.__test__ = False  # type: ignore[attr-defined]


def test_moondream_connection(
    store: Any | None = None,
    *,
    api_key_override: str | None = None,
    env_path: Path | str | None = None,
    http_client: httpx.Client | None = None,
    base_url: str | None = None,
    model: str | None = None,
    timeout_s: float = 8.0,
) -> dict[str, Any]:
    """Send a tiny 16x16 JPEG query to Moondream Cloud `/v1/query` to validate credentials."""
    key = (api_key_override or "").strip() or resolve_moondream_key(store, env_path=env_path).api_key
    target_model = (model or os.environ.get("HORUS_MOONDREAM_MODEL") or MOONDREAM_MODEL).strip()
    root_url = (base_url or os.environ.get("HORUS_MOONDREAM_BASE_URL") or MOONDREAM_BASE_URL).rstrip("/")
    if not key:
        return {
            "ok": False,
            "provider": "moondream",
            "latency_ms": 0,
            "model": target_model,
            "error": "No Moondream API key configured. Paste a key and save it, or set MOONDREAM_API_KEY in .env.",
            "error_kind": "invalid_key",
        }

    owns_client = http_client is None
    client = http_client or httpx.Client(timeout=timeout_s)
    started = time.perf_counter()
    try:
        resp = client.post(
            f"{root_url}/query",
            headers={"X-Moondream-Auth": key, "Content-Type": "application/json"},
            json={
                "image_url": _tiny_test_jpeg_data_url(),
                "question": "Reply with ok.",
                "model": target_model,
                "reasoning": False,
                "settings": {"temperature": 0.0, "max_tokens": 4},
            },
            timeout=timeout_s,
        )
        latency_ms = int(round((time.perf_counter() - started) * 1000.0))
        if 200 <= resp.status_code < 300:
            return {
                "ok": True,
                "provider": "moondream",
                "latency_ms": latency_ms,
                "model": target_model,
                "error": None,
                "error_kind": None,
            }
        kind, msg = classify_moondream_http_error(resp.status_code, resp.text, key)
        return {
            "ok": False,
            "provider": "moondream",
            "latency_ms": latency_ms,
            "model": target_model,
            "error": msg,
            "error_kind": kind,
        }
    except Exception as exc:
        latency_ms = int(round((time.perf_counter() - started) * 1000.0))
        msg = redact_secrets(f"Network or timeout error reaching Moondream Cloud: {exc}", key)
        return {
            "ok": False,
            "provider": "moondream",
            "latency_ms": latency_ms,
            "model": target_model,
            "error": msg,
            "error_kind": "network",
        }
    finally:
        if owns_client:
            client.close()


test_moondream_connection.__test__ = False  # type: ignore[attr-defined]


def test_local_connection(
    store: Any | None = None,
    *,
    base_url: str | None = None,
    model: str | None = None,
    coord_format: str | None = None,
    api_key_override: str | None = None,
    local_mode: str | None = None,
    local_model_dir: str | None = None,
    http_client: httpx.Client | None = None,
    timeout_s: float = 15.0,
) -> dict[str, Any]:
    """Validate reachability + minimal vision ping for the configured local VLM spotter."""
    from horus.autonomy.grounding_service import LocalOpenAIGroundingProvider
    from horus.autonomy.local_models import discover_local_vlm_models, find_llama_server_binary

    st = store.load_settings() if store is not None and hasattr(store, "load_settings") else None
    sec = dict(store.load_secrets()) if store is not None and hasattr(store, "load_secrets") else {}

    eff_mode = (local_mode or (getattr(st, "autonomy_local_mode", "managed") if st else "managed")).strip().lower()
    eff_dir = (local_model_dir or (getattr(st, "autonomy_local_model_dir", "qwen3.5-4b") if st else "qwen3.5-4b")).strip()
    eff_url = (base_url or (getattr(st, "autonomy_local_base_url", "") if st else "") or "http://127.0.0.1:11434/v1").strip()
    eff_model = (model or (getattr(st, "autonomy_local_model", "") if st else "") or "qwen3.5:4b").strip()
    eff_fmt = (coord_format or (getattr(st, "autonomy_local_coord_format", "auto") if st else "auto")).strip()
    eff_key = (
        (api_key_override or "").strip()
        or (sec.get("AUTONOMY_LOCAL_API_KEY") or sec.get("ROBOTICS_LOCAL_API_KEY") or "").strip()
        or None
    )

    if eff_mode == "managed" and not base_url:
        discovered = discover_local_vlm_models()
        chosen = next((m for m in discovered if m["folder"] == eff_dir), None)
        if chosen is None:
            return {
                "ok": False,
                "provider": "local",
                "latency_ms": 0,
                "model": eff_dir or "local_vlm",
                "error": f"Local VLM folder `{eff_dir}` not found in ./models/local_vlm/. Run `horus setup --local-vlm {eff_dir or 'qwen3.5-4b'}`.",
                "error_kind": "model_not_found",
            }
        if chosen.get("mmproj_missing"):
            return {
                "ok": False,
                "provider": "local",
                "latency_ms": 0,
                "model": chosen["model_file"],
                "error": f"Missing mmproj*.gguf alongside {chosen['model_file']} in ./models/local_vlm/{chosen['folder']}/.",
                "error_kind": "missing_mmproj",
            }
        if find_llama_server_binary() is None:
            return {
                "ok": False,
                "provider": "local",
                "latency_ms": 0,
                "model": chosen["model_file"],
                "error": "llama-server binary not found in ./models/bin/ or on PATH.",
                "error_kind": "connection_refused",
            }
        # Test against managed port if already running, or validate binary + files ready
        eff_url = f"http://127.0.0.1:{int(os.environ.get('HORUS_LOCAL_VLM_PORT', '8081'))}/v1"
        eff_model = chosen["model_file"]

    provider = LocalOpenAIGroundingProvider(
        base_url=eff_url,
        model=eff_model,
        coord_format=eff_fmt,
        api_key=eff_key,
        timeout_s=timeout_s,
        http_client=http_client,
    )
    res = provider.test_connection()
    if eff_mode == "managed" and res.get("error_kind") == "connection_refused" and not base_url:
        return {
            "ok": True,
            "provider": "local",
            "latency_ms": res.get("latency_ms", 0),
            "model": eff_model,
            "error": None,
            "error_kind": None,
            "detail": f"Built-in GGUF + mmproj + llama-server ready ({eff_dir}); starts automatically with Autonomous Vision Mode.",
        }
    return res


test_local_connection.__test__ = False  # type: ignore[attr-defined]


def test_grounding_connection(
    provider: str,
    store: Any | None = None,
    *,
    api_key_override: str | None = None,
    env_path: Path | str | None = None,
    http_client: httpx.Client | None = None,
    client_factory: Callable[[str], Any] | None = None,
    timeout_s: float = 8.0,
    **local_kwargs: Any,
) -> dict[str, Any]:
    """Dispatch connection check to the selected grounding provider (`agent`, `moondream`, `gemini`, or `local`)."""
    norm = str(provider or "agent").strip().lower()
    if norm == "agent":
        from horus.autonomy.grounding_service import AgentGroundingProvider

        return AgentGroundingProvider().test_connection()
    if norm == "molmo3":
        from horus.autonomy.models import molmo3_readiness

        r = molmo3_readiness()
        return {
            "ok": bool(r["ready"]),
            "provider": "molmo3",
            "model": r["repo_id"],
            "latency_ms": 0,
            "detail": f"Ready at {r['path']} ({r['dependencies']['detail']})" if r["ready"] else r["fix_hint"],
            "error": None if r["ready"] else r["fix_hint"],
            "error_kind": None if r["ready"] else "missing_model",
        }
    if norm == "gemini":
        return test_gemini_connection(
            store,
            api_key_override=api_key_override,
            env_path=env_path,
            client_factory=client_factory,
            timeout_s=timeout_s,
        )
    if norm == "local":
        return test_local_connection(
            store,
            api_key_override=api_key_override,
            http_client=http_client,
            timeout_s=max(timeout_s, 15.0),
            **local_kwargs,
        )
    return test_moondream_connection(
        store,
        api_key_override=api_key_override,
        env_path=env_path,
        http_client=http_client,
        timeout_s=timeout_s,
    )


test_grounding_connection.__test__ = False  # type: ignore[attr-defined]
