"""Visual grounding providers (Moondream Cloud & Gemini Robotics-ER 2) with anti-spam CloudGroundingGuard."""

from __future__ import annotations

import base64
from dataclasses import dataclass
import json
import logging
import os
import re
import threading
import time
from typing import Any, Callable, Mapping, Protocol

import cv2
import httpx
import numpy as np
from pydantic import BaseModel, ValidationError

from horus.autonomy.key_manager import (
    GEMINI_ROBOTICS_API_VERSION,
    GEMINI_ROBOTICS_MODEL,
    MOONDREAM_BASE_URL,
    MOONDREAM_MODEL,
    classify_gemini_error,
    classify_moondream_http_error,
    redact_secrets,
)

logger = logging.getLogger(__name__)

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_SYNTHETIC_BOX_HALF = 0.07  # 14% width/height box around a /point or [y, x] fallback


@dataclass(frozen=True, slots=True)
class LocateTargetResult:
    """Normalized localization output from Moondream Cloud, Gemini Robotics-ER 2, or Local VLM."""

    found: bool
    bbox_norm: tuple[float, float, float, float] | None = None  # (x1, y1, x2, y2) in [0, 1]
    point_norm: tuple[float, float] | None = None  # (x, y) in [0, 1]
    confidence: float = 0.0
    reason: str = ""
    provider: str = ""
    latency_ms: int = 0
    error_kind: str | None = None
    error_message: str | None = None
    used_point_fallback: bool = False
    cached: bool = False
    request_id: str | None = None
    metrics: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class VerifyTargetResult:
    """Target identity verification result from a full-frame spatial-ref or cropped region query."""

    match: bool | None
    confidence: float = 0.0
    reason: str = ""
    provider: str = ""
    latency_ms: int = 0
    error_kind: str | None = None
    error_message: str | None = None
    cached: bool = False
    request_id: str | None = None
    metrics: dict[str, Any] | None = None


class _GeminiLocatePayload(BaseModel):
    found: bool = False
    box_2d: list[float] | None = None
    point: list[float] | None = None
    confidence: float = 0.0
    reason: str = ""


class _GeminiVerifyPayload(BaseModel):
    match: bool | None = None
    confidence: float = 0.0
    reason: str = ""


class GroundingProvider(Protocol):
    """Protocol implemented by MoondreamCloudGroundingProvider, GeminiRoboticsGroundingProvider, and MockGroundingProvider."""

    def locate_target(
        self,
        raw_jpeg_bytes: bytes,
        description: str,
        *,
        allow_point_fallback: bool = True,
    ) -> LocateTargetResult: ...

    def verify_target(
        self,
        crop_jpeg_bytes: bytes,
        description: str,
        *,
        full_frame_jpeg_bytes: bytes | None = None,
        bbox_norm: tuple[float, float, float, float] | None = None,
    ) -> VerifyTargetResult: ...

    def test_connection(self) -> dict[str, Any]: ...

    def begin_skill(self) -> None: ...

    def reset_mission(self) -> None: ...

    def reset_skill_budget(self) -> None: ...

    def reset_mission_budget(self) -> None: ...

    def reload_api_key(self, api_key: str | None) -> None: ...

    def update_limits(
        self,
        *,
        max_calls_per_skill: int | None = None,
        max_calls_per_mission: int | None = None,
    ) -> None: ...

    def is_available(self) -> bool: ...

    def stats(self) -> dict[str, Any]: ...


def prepare_image_jpeg(
    image_or_bytes: bytes | np.ndarray,
    *,
    max_dim: int | None = None,
    quality: int = 80,
) -> tuple[bytes, np.ndarray | None]:
    """Resize longest edge to `<= max_dim` (`HORUS_GROUNDING_MAX_DIM`, default 756) and compute 64x64 gray thumb."""
    target_dim = int(max_dim if max_dim is not None else os.environ.get("HORUS_GROUNDING_MAX_DIM", "756"))
    if isinstance(image_or_bytes, (bytes, bytearray)):
        arr = np.frombuffer(image_or_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            return bytes(image_or_bytes), None
    else:
        bgr = image_or_bytes

    h, w = bgr.shape[:2]
    long_side = max(h, w)
    if target_dim > 0 and long_side > target_dim:
        scale = float(target_dim) / float(long_side)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        bgr = cv2.resize(bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    thumb = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)

    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("Failed to encode JPEG for cloud grounding")
    return buf.tobytes(), thumb


def resize_and_encode_jpeg(
    image_or_bytes: bytes | np.ndarray,
    *,
    max_side_px: int = 756,
    quality: int = 80,
) -> bytes:
    """Resize and encode JPEG helper (defaults to 756 px longest edge, quality 80)."""
    jpeg, _ = prepare_image_jpeg(image_or_bytes, max_dim=max_side_px, quality=quality)
    return jpeg


def extract_json_text(raw_text: str) -> str:
    """Strip markdown code fences and isolate the JSON object substring."""
    text = (raw_text or "").strip()
    m = _FENCE_RE.search(text)
    if m:
        text = m.group(1).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


def clamp_norm_bbox(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
) -> tuple[float, float, float, float] | None:
    """Clamp `(x1, y1, x2, y2)` to `[0, 1]` and ensure positive area."""
    cx1 = max(0.0, min(1.0, float(x1)))
    cy1 = max(0.0, min(1.0, float(y1)))
    cx2 = max(0.0, min(1.0, float(x2)))
    cy2 = max(0.0, min(1.0, float(y2)))
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    if (cx2 - cx1) < 0.005 or (cy2 - cy1) < 0.005:
        return None
    return (cx1, cy1, cx2, cy2)


def synthetic_box_from_point(px: float, py: float, half_size: float = _SYNTHETIC_BOX_HALF) -> tuple[float, float, float, float]:
    """Create a symmetric `[0, 1]` normalized box centered at `(px, py)` clamped inside image bounds."""
    cx = max(0.0, min(1.0, float(px)))
    cy = max(0.0, min(1.0, float(py)))
    x1 = max(0.0, min(1.0 - 0.04, cx - half_size))
    y1 = max(0.0, min(1.0 - 0.04, cy - half_size))
    x2 = min(1.0, max(x1 + 0.04, cx + half_size))
    y2 = min(1.0, max(y1 + 0.04, cy + half_size))
    return (x1, y1, x2, y2)


class CloudGroundingGuard:
    """Thread-safe anti-spam guard for cloud grounding calls: spacing, caps, dedupe, and stats."""

    def __init__(
        self,
        *,
        provider: str,
        model: str,
        min_interval_s: float,
        max_calls_per_skill: int = 8,
        max_calls_per_mission: int = 25,
        timeout_s: float = 8.0,
        dedupe_window_s: float = 3.0,
        dedupe_pixel_thresh: float = 4.0,
        retry_backoff_s: float = 1.5,
        max_retries: int = 1,
        enforce_caps: bool = True,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
        event_callback: Callable[[str, str, dict[str, Any]], None] | None = None,
    ) -> None:
        self.provider = provider
        self.model = model
        env_interval = os.environ.get("HORUS_GROUNDING_MIN_INTERVAL_S", "").strip()
        self.min_interval_s = float(env_interval) if env_interval else float(min_interval_s)
        self.max_calls_per_skill = max(1, int(max_calls_per_skill))
        self.max_calls_per_mission = max(1, int(max_calls_per_mission))
        self.enforce_caps = bool(enforce_caps)
        self.timeout_s = float(timeout_s)
        self.dedupe_window_s = float(dedupe_window_s)
        self.dedupe_pixel_thresh = float(dedupe_pixel_thresh)
        self.retry_backoff_s = float(retry_backoff_s)
        self.max_retries = max(0, int(max_retries))
        self._sleep = sleep_fn
        self._clock = clock_fn
        self._event_callback = event_callback

        self._lock = threading.Lock()
        self._last_call_mono: float | None = None
        self._calls_skill = 0
        self._calls_mission = 0
        self._dedupe_hits = 0
        self._last_latency_ms = 0
        self._last_error: str | None = None
        self._last_error_kind: str | None = None
        self._last_decision: dict[str, Any] | None = None
        self._cache: dict[tuple[str, str], tuple[float, np.ndarray, Any]] = {}

    def begin_skill(self) -> None:
        with self._lock:
            self._calls_skill = 0

    def reset_mission(self) -> None:
        with self._lock:
            self._calls_skill = 0
            self._calls_mission = 0
            self._dedupe_hits = 0
            self._cache.clear()
            self._last_error = None
            self._last_error_kind = None

    def update_limits(
        self,
        *,
        max_calls_per_skill: int | None = None,
        max_calls_per_mission: int | None = None,
    ) -> None:
        with self._lock:
            if max_calls_per_skill is not None:
                self.max_calls_per_skill = max(1, int(max_calls_per_skill))
            if max_calls_per_mission is not None:
                self.max_calls_per_mission = max(1, int(max_calls_per_mission))

    def lookup_dedupe(self, op: str, description: str, thumb: np.ndarray | None) -> Any | None:
        if thumb is None:
            return None
        key = (op, description.strip().lower())
        now = self._clock()
        with self._lock:
            entry = self._cache.get(key)
            if entry is None:
                return None
            ts, prev_thumb, cached_result = entry
            if (now - ts) > self.dedupe_window_s:
                self._cache.pop(key, None)
                return None
            diff = float(np.mean(np.abs(thumb.astype(np.float32) - prev_thumb.astype(np.float32))))
            if diff < self.dedupe_pixel_thresh:
                self._dedupe_hits += 1
                return cached_result
            return None

    def store_dedupe(self, op: str, description: str, thumb: np.ndarray | None, result: Any) -> None:
        if thumb is None:
            return
        key = (op, description.strip().lower())
        with self._lock:
            self._cache[key] = (self._clock(), thumb, result)

    def acquire_slot(self, *, configured: bool) -> tuple[bool, str | None, str | None]:
        """Enforce API key presence, skill/mission call caps, and minimum spacing between calls."""
        wait_s = 0.0
        with self._lock:
            if not configured:
                msg = f"{self.provider} API key is not configured"
                self._last_error = msg
                self._last_error_kind = "invalid_key" if self.provider == "moondream" else "auth"
                return False, self._last_error_kind, msg
            if self.enforce_caps and self._calls_skill >= self.max_calls_per_skill:
                msg = f"Per-skill {self.provider} call cap reached ({self.max_calls_per_skill})"
                self._last_error = msg
                self._last_error_kind = "quota"
                return False, "quota", msg
            if self.enforce_caps and self._calls_mission >= self.max_calls_per_mission:
                msg = f"Per-mission {self.provider} call cap reached ({self.max_calls_per_mission})"
                self._last_error = msg
                self._last_error_kind = "quota"
                return False, "quota", msg
            now = self._clock()
            if self._last_call_mono is not None and self.min_interval_s > 0.0:
                elapsed = now - self._last_call_mono
                if elapsed < self.min_interval_s:
                    wait_s = self.min_interval_s - elapsed
            self._calls_skill += 1
            self._calls_mission += 1
            self._last_call_mono = now + wait_s
        if wait_s > 0.0:
            self._sleep(wait_s)
        return True, None, None

    def record_outcome(
        self,
        *,
        op: str,
        latency_ms: int,
        ok: bool,
        decision: dict[str, Any] | None = None,
        error_kind: str | None = None,
        error_message: str | None = None,
        secret_keys: tuple[str | None, ...] = (),
    ) -> None:
        clean_err = redact_secrets(error_message, *secret_keys) if error_message else None
        with self._lock:
            self._last_latency_ms = int(latency_ms)
            if ok:
                self._last_error = None
                self._last_error_kind = None
                if decision is not None:
                    self._last_decision = decision
            else:
                self._last_error = clean_err
                self._last_error_kind = error_kind
        if self._event_callback is not None:
            try:
                safe = redact_secrets(decision or {}, *secret_keys)
                self._event_callback(
                    "grounding_call",
                    f"{self.provider}.{op} ({latency_ms} ms, {'ok' if ok else error_kind or 'err'})",
                    {
                        "provider": self.provider,
                        "model": self.model,
                        "operation": op,
                        "latency_ms": latency_ms,
                        "ok": ok,
                        "error_kind": error_kind,
                        **safe,
                    },
                )
            except Exception:
                pass

    def stats(self, *, configured: bool) -> dict[str, Any]:
        with self._lock:
            return {
                "provider": self.provider,
                "model": self.model,
                "configured": configured,
                "calls_skill": self._calls_skill,
                "calls_mission": self._calls_mission,
                "max_calls_per_skill": self.max_calls_per_skill,
                "max_calls_per_mission": self.max_calls_per_mission,
                "min_interval_s": self.min_interval_s,
                "dedupe_hits": self._dedupe_hits,
                "last_latency_ms": self._last_latency_ms,
                "last_decision": dict(self._last_decision) if self._last_decision else None,
                "last_error": self._last_error,
                "last_error_kind": self._last_error_kind,
            }


def _to_data_url(jpeg_bytes: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(jpeg_bytes).decode("ascii")


def _extract_interaction_text(interaction: Any) -> str:
    outputs = getattr(interaction, "outputs", None)
    if outputs is None and isinstance(interaction, Mapping):
        outputs = interaction.get("outputs")
    if isinstance(outputs, (list, tuple)):
        parts: list[str] = []
        for item in outputs:
            txt = getattr(item, "text", None)
            if txt is None and isinstance(item, Mapping):
                txt = item.get("text")
            if isinstance(txt, str) and txt.strip():
                parts.append(txt)
        if parts:
            return "\n".join(parts)
    for attr in ("text", "output_text"):
        val = getattr(interaction, attr, None)
        if isinstance(val, str) and val.strip():
            return val
    return ""


def _extract_moondream_telemetry(data: Mapping[str, Any] | None) -> tuple[str | None, dict[str, Any] | None]:
    if not isinstance(data, Mapping):
        return None, None
    req_id_raw = data.get("request_id")
    req_id = str(req_id_raw).strip() if isinstance(req_id_raw, str) and req_id_raw.strip() else None
    raw_metrics = data.get("metrics")
    if not isinstance(raw_metrics, Mapping) or not raw_metrics:
        return req_id, None
    metrics: dict[str, Any] = {}
    for k in ("input_tokens", "output_tokens", "prefill_time_ms", "decode_time_ms", "ttft_ms"):
        if k in raw_metrics and raw_metrics[k] is not None:
            metrics[k] = raw_metrics[k]
    for k, v in raw_metrics.items():
        if k not in metrics and v is not None:
            metrics[str(k)] = v
    return req_id, (metrics or None)


class MoondreamCloudGroundingProvider:
    """Visual grounding via Moondream Cloud (`/v1/detect`, `/v1/point`, `/v1/query`)."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        base_url: str | None = None,
        model: str | None = None,
        max_calls_per_skill: int = 8,
        max_calls_per_mission: int = 25,
        min_interval_s: float = 1.0,
        timeout_s: float = 8.0,
        retry_backoff_s: float = 1.5,
        http_client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
        event_callback: Callable[[str, str, dict[str, Any]], None] | None = None,
    ) -> None:
        self._api_key = (api_key or "").strip() or None
        self.base_url = (base_url or os.environ.get("HORUS_MOONDREAM_BASE_URL") or MOONDREAM_BASE_URL).rstrip("/")
        self.model = (model or os.environ.get("HORUS_MOONDREAM_MODEL") or MOONDREAM_MODEL).strip()
        self._injected_client = http_client
        self._client = http_client or httpx.Client(timeout=timeout_s)
        self._lock = threading.Lock()
        self.guard = CloudGroundingGuard(
            provider="moondream",
            model=self.model,
            min_interval_s=min_interval_s,
            max_calls_per_skill=max_calls_per_skill,
            max_calls_per_mission=max_calls_per_mission,
            timeout_s=timeout_s,
            retry_backoff_s=retry_backoff_s,
            max_retries=1,
            sleep_fn=sleep_fn,
            clock_fn=clock_fn,
            event_callback=event_callback,
        )

    def reload_api_key(self, api_key: str | None) -> None:
        with self._lock:
            self._api_key = (api_key or "").strip() or None

    def is_available(self) -> bool:
        with self._lock:
            return bool(self._api_key)

    def begin_skill(self) -> None:
        self.guard.begin_skill()

    def reset_mission(self) -> None:
        self.guard.reset_mission()

    def reset_skill_budget(self) -> None:
        self.begin_skill()

    def reset_mission_budget(self) -> None:
        self.reset_mission()

    def update_limits(
        self,
        *,
        max_calls_per_skill: int | None = None,
        max_calls_per_mission: int | None = None,
    ) -> None:
        self.guard.update_limits(
            max_calls_per_skill=max_calls_per_skill,
            max_calls_per_mission=max_calls_per_mission,
        )

    def stats(self) -> dict[str, Any]:
        return self.guard.stats(configured=self.is_available())

    def _post_json(
        self,
        endpoint: str,
        payload: dict[str, Any],
    ) -> tuple[dict[str, Any] | None, str | None, str | None, int, int | None]:
        key = self._api_key
        allowed, err_kind, err_msg = self.guard.acquire_slot(configured=bool(key))
        if not allowed:
            return None, err_kind, err_msg, 0, None

        started = time.perf_counter()
        url = f"{self.base_url}/{endpoint.lstrip('/')}"
        headers = {"X-Moondream-Auth": str(key), "Content-Type": "application/json"}

        for attempt in range(self.guard.max_retries + 1):
            try:
                resp = self._client.post(url, headers=headers, json=payload, timeout=self.guard.timeout_s)
                latency_ms = int(round((time.perf_counter() - started) * 1000.0))
                if 200 <= resp.status_code < 300:
                    try:
                        data = resp.json()
                    except Exception:
                        return None, "parse", "Invalid JSON returned by Moondream Cloud", latency_ms, resp.status_code
                    return (data if isinstance(data, dict) else {}), None, None, latency_ms, resp.status_code

                kind, msg = classify_moondream_http_error(resp.status_code, resp.text, key)
                if resp.status_code in (429, 503) and attempt < self.guard.max_retries:
                    self.guard._sleep(self.guard.retry_backoff_s)
                    continue
                return None, kind, msg, latency_ms, resp.status_code
            except Exception as exc:
                latency_ms = int(round((time.perf_counter() - started) * 1000.0))
                msg = redact_secrets(f"Network or timeout error reaching Moondream Cloud: {exc}", key)
                return None, "network", msg, latency_ms, None
        return None, "other", "Moondream Cloud request failed", int(round((time.perf_counter() - started) * 1000.0)), None

    def locate_target(
        self,
        raw_jpeg_bytes: bytes,
        description: str,
        *,
        allow_point_fallback: bool = True,
    ) -> LocateTargetResult:
        resized_jpeg, thumb = prepare_image_jpeg(raw_jpeg_bytes)
        cached = self.guard.lookup_dedupe("locate_target", description, thumb)
        if isinstance(cached, LocateTargetResult):
            return LocateTargetResult(
                found=cached.found,
                bbox_norm=cached.bbox_norm,
                point_norm=cached.point_norm,
                confidence=cached.confidence,
                reason=cached.reason,
                provider="moondream",
                latency_ms=0,
                used_point_fallback=cached.used_point_fallback,
                cached=True,
                request_id=cached.request_id,
                metrics=cached.metrics,
            )

        data_url = _to_data_url(resized_jpeg)
        data, err_kind, err_msg, latency_ms, _ = self._post_json(
            "/detect",
            {
                "image_url": data_url,
                "object": description,
                "model": self.model,
                "settings": {"max_objects": 5, "temperature": 0.0},
            },
        )
        if data is None:
            self.guard.record_outcome(
                op="locate_target",
                latency_ms=latency_ms,
                ok=False,
                error_kind=err_kind,
                error_message=err_msg,
                secret_keys=(self._api_key,),
            )
            return LocateTargetResult(
                found=False,
                confidence=0.0,
                reason=err_msg or "Moondream /detect failed",
                provider="moondream",
                latency_ms=latency_ms,
                error_kind=err_kind,
                error_message=err_msg,
            )

        req_id, metrics = _extract_moondream_telemetry(data)
        objects = data.get("objects") if isinstance(data.get("objects"), list) else []
        for obj in objects:
            if not isinstance(obj, Mapping):
                continue
            try:
                box = clamp_norm_bbox(
                    float(obj["x_min"]),
                    float(obj["y_min"]),
                    float(obj["x_max"]),
                    float(obj["y_max"]),
                )
            except (KeyError, TypeError, ValueError):
                box = None
            if box is not None:
                cx = 0.5 * (box[0] + box[2])
                cy = 0.5 * (box[1] + box[3])
                result = LocateTargetResult(
                    found=True,
                    bbox_norm=box,
                    point_norm=(cx, cy),
                    confidence=float(obj.get("confidence", 0.90) or 0.90),
                    reason=f"Detected `{description}` via Moondream /detect",
                    provider="moondream",
                    latency_ms=latency_ms,
                    used_point_fallback=False,
                    request_id=req_id,
                    metrics=metrics,
                )
                self.guard.store_dedupe("locate_target", description, thumb, result)
                decision: dict[str, Any] = {"found": True, "bbox_norm": list(box), "fallback": "detect"}
                if req_id:
                    decision["request_id"] = req_id
                if metrics:
                    decision["metrics"] = metrics
                self.guard.record_outcome(
                    op="locate_target",
                    latency_ms=latency_ms,
                    ok=True,
                    decision=decision,
                    secret_keys=(self._api_key,),
                )
                return result

        # /detect returned empty: try /point if permitted
        if allow_point_fallback:
            pt_data, pt_err_kind, pt_err_msg, pt_latency, _ = self._post_json(
                "/point",
                {
                    "image_url": data_url,
                    "object": description,
                    "model": self.model,
                    "settings": {"temperature": 0.0},
                },
            )
            total_ms = latency_ms + pt_latency
            if pt_data is not None:
                pt_req_id, pt_metrics = _extract_moondream_telemetry(pt_data)
                req_id = pt_req_id or req_id
                metrics = pt_metrics or metrics
                points = pt_data.get("points") if isinstance(pt_data.get("points"), list) else []
                for pt in points:
                    if not isinstance(pt, Mapping):
                        continue
                    try:
                        px = max(0.0, min(1.0, float(pt["x"])))
                        py = max(0.0, min(1.0, float(pt["y"])))
                    except (KeyError, TypeError, ValueError):
                        continue
                    box = synthetic_box_from_point(px, py)
                    result = LocateTargetResult(
                        found=True,
                        bbox_norm=box,
                        point_norm=(px, py),
                        confidence=0.78,
                        reason=f"Pointed to `{description}` via Moondream /point",
                        provider="moondream",
                        latency_ms=total_ms,
                        used_point_fallback=True,
                        request_id=req_id,
                        metrics=metrics,
                    )
                    self.guard.store_dedupe("locate_target", description, thumb, result)
                    decision = {"found": True, "point_norm": [px, py], "fallback": "point"}
                    if req_id:
                        decision["request_id"] = req_id
                    if metrics:
                        decision["metrics"] = metrics
                    self.guard.record_outcome(
                        op="locate_target",
                        latency_ms=total_ms,
                        ok=True,
                        decision=decision,
                        secret_keys=(self._api_key,),
                    )
                    return result
            elif pt_err_kind is not None:
                self.guard.record_outcome(
                    op="locate_target_point",
                    latency_ms=total_ms,
                    ok=False,
                    error_kind=pt_err_kind,
                    error_message=pt_err_msg,
                    secret_keys=(self._api_key,),
                )
                return LocateTargetResult(
                    found=False,
                    confidence=0.0,
                    reason=pt_err_msg or "Moondream /point failed",
                    provider="moondream",
                    latency_ms=total_ms,
                    error_kind=pt_err_kind,
                    error_message=pt_err_msg,
                )
            latency_ms = total_ms

        miss = LocateTargetResult(
            found=False,
            bbox_norm=None,
            point_norm=None,
            confidence=0.0,
            reason=f"Target `{description}` not visible in frame",
            provider="moondream",
            latency_ms=latency_ms,
            request_id=req_id,
            metrics=metrics,
        )
        self.guard.store_dedupe("locate_target", description, thumb, miss)
        decision = {"found": False}
        if req_id:
            decision["request_id"] = req_id
        if metrics:
            decision["metrics"] = metrics
        self.guard.record_outcome(
            op="locate_target",
            latency_ms=latency_ms,
            ok=True,
            decision=decision,
            secret_keys=(self._api_key,),
        )
        return miss

    def verify_target(
        self,
        crop_jpeg_bytes: bytes,
        description: str,
        *,
        full_frame_jpeg_bytes: bytes | None = None,
        bbox_norm: tuple[float, float, float, float] | None = None,
    ) -> VerifyTargetResult:
        use_spatial = full_frame_jpeg_bytes is not None and bbox_norm is not None
        if use_spatial and full_frame_jpeg_bytes is not None:
            img_jpeg, thumb = prepare_image_jpeg(full_frame_jpeg_bytes, quality=80)
        else:
            img_jpeg, thumb = prepare_image_jpeg(crop_jpeg_bytes, max_dim=512, quality=80)

        cached = self.guard.lookup_dedupe("verify_target", description, thumb)
        if isinstance(cached, VerifyTargetResult):
            return VerifyTargetResult(
                match=cached.match,
                confidence=cached.confidence,
                reason=cached.reason,
                provider="moondream",
                latency_ms=0,
                cached=True,
                request_id=cached.request_id,
                metrics=cached.metrics,
            )

        if use_spatial and bbox_norm is not None:
            x1, y1, x2, y2 = (round(max(0.0, min(1.0, float(v))), 4) for v in bbox_norm)
            question = (
                f"Does the highlighted object match: {json.dumps(description)}? "
                'Reply ONLY YES or NO.'
            )
            payload: dict[str, Any] = {
                "image_url": _to_data_url(img_jpeg),
                "question": question,
                "model": self.model,
                "spatial_refs": [[x1, y1, x2, y2]],
                "reasoning": False,
                "settings": {"temperature": 0.0, "max_tokens": 24},
            }
            data, err_kind, err_msg, latency_ms, status_code = self._post_json("/query", payload)
            # Fall back to 1.5x padded crop if server/model rejects spatial_refs (HTTP 400 or 422)
            if data is None and status_code in (400, 422):
                crop_jpeg, _ = prepare_image_jpeg(crop_jpeg_bytes, max_dim=512, quality=80)
                fallback_q = (
                    f"Is the primary object in this cropped drone image matching: {json.dumps(description)}? "
                    'Reply ONLY YES or NO.'
                )
                data, err_kind, err_msg, fb_ms, _ = self._post_json(
                    "/query",
                    {
                        "image_url": _to_data_url(crop_jpeg),
                        "question": fallback_q,
                        "model": self.model,
                        "reasoning": False,
                        "settings": {"temperature": 0.0, "max_tokens": 24},
                    },
                )
                latency_ms += fb_ms
        else:
            question = (
                f"Is the primary object shown in this cropped drone camera view matching: {json.dumps(description)}? "
                'Reply ONLY YES or NO.'
            )
            data, err_kind, err_msg, latency_ms, _ = self._post_json(
                "/query",
                {
                    "image_url": _to_data_url(img_jpeg),
                    "question": question,
                    "model": self.model,
                    "reasoning": False,
                    "settings": {"temperature": 0.0, "max_tokens": 24},
                },
            )

        if data is None:
            self.guard.record_outcome(
                op="verify_target",
                latency_ms=latency_ms,
                ok=False,
                error_kind=err_kind,
                error_message=err_msg,
                secret_keys=(self._api_key,),
            )
            return VerifyTargetResult(
                match=None,
                confidence=0.0,
                reason=err_msg or "Moondream /query failed",
                provider="moondream",
                latency_ms=latency_ms,
                error_kind=err_kind,
                error_message=err_msg,
            )

        req_id, metrics = _extract_moondream_telemetry(data)
        answer = str(data.get("answer") or "").strip()
        match_val: bool | None = None
        conf = 0.85
        reason = answer or "Moondream verification response"
        try:
            parsed = json.loads(extract_json_text(answer))
            if isinstance(parsed, Mapping) and "match" in parsed:
                match_val = bool(parsed["match"])
                conf = max(0.0, min(1.0, float(parsed.get("confidence", 0.85))))
                reason = str(parsed.get("reason") or reason)
        except Exception:
            low = answer.lower()
            if low.startswith("yes") or "yes," in low or "matches" in low or low == "true":
                match_val = True
            elif low.startswith("no") or "not match" in low or "no," in low or low == "false":
                match_val = False
                conf = 0.80

        res = VerifyTargetResult(
            match=match_val,
            confidence=conf,
            reason=reason[:200],
            provider="moondream",
            latency_ms=latency_ms,
            request_id=req_id,
            metrics=metrics,
        )
        self.guard.store_dedupe("verify_target", description, thumb, res)
        decision: dict[str, Any] = {"match": res.match, "confidence": res.confidence, "spatial_refs": bool(use_spatial)}
        if req_id:
            decision["request_id"] = req_id
        if metrics:
            decision["metrics"] = metrics
        self.guard.record_outcome(
            op="verify_target",
            latency_ms=latency_ms,
            ok=True,
            decision=decision,
            secret_keys=(self._api_key,),
        )
        return res

    def test_connection(self) -> dict[str, Any]:
        from horus.autonomy.key_manager import test_moondream_connection

        return test_moondream_connection(
            api_key_override=self._api_key,
            http_client=self._injected_client,
            base_url=self.base_url,
            model=self.model,
            timeout_s=self.guard.timeout_s,
        )


class GeminiRoboticsGroundingProvider:
    """Visual grounding via `gemini-robotics-er-2-preview` (`google-genai` Interactions API on `v1beta`)."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        model: str = GEMINI_ROBOTICS_MODEL,
        api_version: str | None = None,
        max_calls_per_skill: int | None = None,
        max_calls_per_mission: int | None = None,
        min_interval_s: float = 2.0,
        timeout_s: float = 8.0,
        retry_backoff_s: float = 1.5,
        thinking_default: str | None = None,
        client: Any | None = None,
        client_factory: Callable[[str], Any] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
        event_callback: Callable[[str, str, dict[str, Any]], None] | None = None,
    ) -> None:
        self._api_key = (api_key or "").strip() or None
        self.model = model
        self.api_version = (
            (api_version or os.environ.get("HORUS_GEMINI_API_VERSION", GEMINI_ROBOTICS_API_VERSION)).strip()
            or "v1beta"
        )
        self.thinking_default = (
            thinking_default
            or os.environ.get("HORUS_GEMINI_THINKING_DEFAULT", "low")
            or "low"
        ).strip().lower()
        if self.thinking_default not in {"minimal", "low", "medium", "high"}:
            self.thinking_default = "low"

        self._injected_client = client
        self._client_factory = client_factory
        self._client = client
        self._lock = threading.Lock()
        self.guard = CloudGroundingGuard(
            provider="gemini",
            model=self.model,
            min_interval_s=min_interval_s,
            max_calls_per_skill=int(
                max_calls_per_skill
                if max_calls_per_skill is not None
                else os.environ.get("HORUS_GEMINI_MAX_CALLS_SKILL", "8")
            ),
            max_calls_per_mission=int(
                max_calls_per_mission
                if max_calls_per_mission is not None
                else os.environ.get("HORUS_GEMINI_MAX_CALLS_MISSION", "25")
            ),
            timeout_s=timeout_s,
            retry_backoff_s=retry_backoff_s,
            max_retries=1,
            sleep_fn=sleep_fn,
            clock_fn=clock_fn,
            event_callback=event_callback,
        )

    def _ensure_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self._api_key:
            raise PermissionError("Gemini API key is not configured")
        if self._client_factory is not None:
            self._client = self._client_factory(self._api_key)
        else:
            from google import genai

            self._client = genai.Client(
                api_key=self._api_key,
                http_options={"api_version": self.api_version},
            )
        return self._client

    def reload_api_key(self, api_key: str | None) -> None:
        with self._lock:
            cleaned = (api_key or "").strip() or None
            if cleaned != self._api_key:
                self._api_key = cleaned
                if self._injected_client is None:
                    self._client = None

    def is_available(self) -> bool:
        with self._lock:
            return bool(self._api_key or self._injected_client is not None)

    def begin_skill(self) -> None:
        self.guard.begin_skill()

    def reset_mission(self) -> None:
        self.guard.reset_mission()

    def reset_skill_budget(self) -> None:
        self.begin_skill()

    def reset_mission_budget(self) -> None:
        self.reset_mission()

    def update_limits(
        self,
        *,
        max_calls_per_skill: int | None = None,
        max_calls_per_mission: int | None = None,
    ) -> None:
        self.guard.update_limits(
            max_calls_per_skill=max_calls_per_skill,
            max_calls_per_mission=max_calls_per_mission,
        )

    def stats(self) -> dict[str, Any]:
        return self.guard.stats(configured=self.is_available())

    def _invoke(
        self,
        *,
        op: str,
        prompt: str,
        jpeg_bytes: bytes,
        schema_cls: type[BaseModel],
        thinking_level: str,
        max_output_tokens: int = 384,
    ) -> tuple[BaseModel | None, str | None, str | None, int]:
        configured = self.is_available()
        allowed, err_kind, err_msg = self.guard.acquire_slot(configured=configured)
        if not allowed:
            return None, err_kind, err_msg, 0

        try:
            client = self._ensure_client()
        except Exception as exc:
            kind, msg = classify_gemini_error(exc, self._api_key)
            return None, kind, msg, 0

        b64 = base64.b64encode(jpeg_bytes).decode("ascii")
        blocks: list[dict[str, Any]] = [
            {"type": "text", "text": prompt},
            {"type": "image", "data": b64, "mime_type": "image/jpeg"},
        ]
        started = time.perf_counter()
        raw_text = ""

        for attempt in range(self.guard.max_retries + 1):
            try:
                interaction = client.interactions.create(
                    model=self.model,
                    api_version=self.api_version,
                    input=blocks,
                    generation_config={
                        "thinking_level": thinking_level,
                        "max_output_tokens": max_output_tokens,
                    },
                    response_mime_type="application/json",
                    response_format=schema_cls.model_json_schema(),
                    timeout=self.guard.timeout_s,
                )
                raw_text = _extract_interaction_text(interaction)
                break
            except TypeError:
                try:
                    interaction = client.interactions.create(
                        model=self.model,
                        api_version=self.api_version,
                        input=blocks,
                        generation_config={
                            "thinking_level": thinking_level,
                            "max_output_tokens": max_output_tokens,
                        },
                        timeout=self.guard.timeout_s,
                    )
                    raw_text = _extract_interaction_text(interaction)
                    break
                except Exception as exc2:
                    last_exc: Exception = exc2
            except Exception as exc:
                last_exc = exc

            kind, msg = classify_gemini_error(last_exc, self._api_key)
            if kind in {"quota", "transient"} and attempt < self.guard.max_retries:
                self.guard._sleep(self.guard.retry_backoff_s)
                continue
            latency_ms = int(round((time.perf_counter() - started) * 1000.0))
            return None, kind, msg, latency_ms

        latency_ms = int(round((time.perf_counter() - started) * 1000.0))
        try:
            data = json.loads(extract_json_text(raw_text))
            parsed = schema_cls.model_validate(data)
            return parsed, None, None, latency_ms
        except (json.JSONDecodeError, ValidationError):
            return None, "parse", "Malformed JSON response from Gemini Robotics-ER 2", latency_ms

    def locate_target(
        self,
        raw_jpeg_bytes: bytes,
        description: str,
        *,
        allow_point_fallback: bool = True,
    ) -> LocateTargetResult:
        resized_jpeg, thumb = prepare_image_jpeg(raw_jpeg_bytes)
        cached = self.guard.lookup_dedupe("locate_target", description, thumb)
        if isinstance(cached, LocateTargetResult):
            return LocateTargetResult(
                found=cached.found,
                bbox_norm=cached.bbox_norm,
                point_norm=cached.point_norm,
                confidence=cached.confidence,
                reason=cached.reason,
                provider="gemini",
                latency_ms=0,
                used_point_fallback=cached.used_point_fallback,
                cached=True,
            )

        prompt = (
            "Locate the target described below in this raw drone camera image.\n"
            f"Target description: {json.dumps(description)}.\n"
            "Return coordinates on a normalized 0..1000 scale where [ymin, xmin, ymax, xmax] is the "
            "tight bounding box and [y, x] is the target center point.\n"
            'Return ONLY JSON: {"found": bool, "box_2d": [ymin, xmin, ymax, xmax]|null, '
            '"point": [y, x]|null, "confidence": float(0..1), "reason": str}.'
        )
        parsed, err_kind, err_msg, latency_ms = self._invoke(
            op="locate_target",
            prompt=prompt,
            jpeg_bytes=resized_jpeg,
            schema_cls=_GeminiLocatePayload,
            thinking_level=self.thinking_default,
        )
        if parsed is None or not isinstance(parsed, _GeminiLocatePayload):
            self.guard.record_outcome(
                op="locate_target",
                latency_ms=latency_ms,
                ok=False,
                error_kind=err_kind,
                error_message=err_msg,
                secret_keys=(self._api_key,),
            )
            return LocateTargetResult(
                found=False,
                confidence=0.0,
                reason=err_msg or "Gemini locate_target failed",
                provider="gemini",
                latency_ms=latency_ms,
                error_kind=err_kind,
                error_message=err_msg,
            )

        bbox_norm: tuple[float, float, float, float] | None = None
        point_norm: tuple[float, float] | None = None
        used_point = False

        if parsed.point and len(parsed.point) == 2:
            py = max(0.0, min(1.0, float(parsed.point[0]) / 1000.0))
            px = max(0.0, min(1.0, float(parsed.point[1]) / 1000.0))
            point_norm = (px, py)

        if parsed.found and parsed.box_2d and len(parsed.box_2d) == 4:
            ymin, xmin, ymax, xmax = [float(v) / 1000.0 for v in parsed.box_2d]
            bbox_norm = clamp_norm_bbox(xmin, ymin, xmax, ymax)
            if bbox_norm is not None and point_norm is None:
                point_norm = (0.5 * (bbox_norm[0] + bbox_norm[2]), 0.5 * (bbox_norm[1] + bbox_norm[3]))

        if parsed.found and bbox_norm is None and point_norm is not None and allow_point_fallback:
            bbox_norm = synthetic_box_from_point(point_norm[0], point_norm[1])
            used_point = True

        found = bool(parsed.found and bbox_norm is not None)
        res = LocateTargetResult(
            found=found,
            bbox_norm=bbox_norm if found else None,
            point_norm=point_norm if found else None,
            confidence=max(0.0, min(1.0, float(parsed.confidence))) if found else 0.0,
            reason=str(parsed.reason or ""),
            provider="gemini",
            latency_ms=latency_ms,
            used_point_fallback=used_point,
        )
        self.guard.store_dedupe("locate_target", description, thumb, res)
        self.guard.record_outcome(
            op="locate_target",
            latency_ms=latency_ms,
            ok=True,
            decision={"found": found, "bbox_norm": list(bbox_norm) if bbox_norm else None, "point_fallback": used_point},
            secret_keys=(self._api_key,),
        )
        return res

    def verify_target(
        self,
        crop_jpeg_bytes: bytes,
        description: str,
        *,
        full_frame_jpeg_bytes: bytes | None = None,
        bbox_norm: tuple[float, float, float, float] | None = None,
    ) -> VerifyTargetResult:
        resized_jpeg, thumb = prepare_image_jpeg(crop_jpeg_bytes, max_dim=512, quality=80)
        cached = self.guard.lookup_dedupe("verify_target", description, thumb)
        if isinstance(cached, VerifyTargetResult):
            return VerifyTargetResult(
                match=cached.match,
                confidence=cached.confidence,
                reason=cached.reason,
                provider="gemini",
                latency_ms=0,
                cached=True,
            )

        prompt = (
            "Verify whether the object inside this drone crop matches the target description.\n"
            f"Target description: {json.dumps(description)}.\n"
            'Return ONLY JSON: {"match": true|false|null, "confidence": float(0..1), "reason": str}.'
        )
        parsed, err_kind, err_msg, latency_ms = self._invoke(
            op="verify_target",
            prompt=prompt,
            jpeg_bytes=resized_jpeg,
            schema_cls=_GeminiVerifyPayload,
            thinking_level="minimal",
            max_output_tokens=200,
        )
        if parsed is None or not isinstance(parsed, _GeminiVerifyPayload):
            self.guard.record_outcome(
                op="verify_target",
                latency_ms=latency_ms,
                ok=False,
                error_kind=err_kind,
                error_message=err_msg,
                secret_keys=(self._api_key,),
            )
            return VerifyTargetResult(
                match=None,
                confidence=0.0,
                reason=err_msg or "Gemini verify_target failed",
                provider="gemini",
                latency_ms=latency_ms,
                error_kind=err_kind,
                error_message=err_msg,
            )

        res = VerifyTargetResult(
            match=parsed.match,
            confidence=max(0.0, min(1.0, float(parsed.confidence))),
            reason=str(parsed.reason or ""),
            provider="gemini",
            latency_ms=latency_ms,
        )
        self.guard.store_dedupe("verify_target", description, thumb, res)
        self.guard.record_outcome(
            op="verify_target",
            latency_ms=latency_ms,
            ok=True,
            decision={"match": res.match, "confidence": res.confidence},
            secret_keys=(self._api_key,),
        )
        return res

    def test_connection(self) -> dict[str, Any]:
        from horus.autonomy.key_manager import test_gemini_connection

        return test_gemini_connection(
            api_key_override=self._api_key,
            client_factory=self._client_factory,
            timeout_s=self.guard.timeout_s,
        )


_TAG_NUM_RE = re.compile(r"<(?:loc_?)?(\d+(?:\.\d+)?)>", re.IGNORECASE)


def _parse_local_coord_values(raw_val: Any, expected_len: int) -> list[float] | None:
    """Parse `[a, b, c, d]` or `<0>..<1000>` / string-formatted numbers into a float list."""
    if isinstance(raw_val, (list, tuple)) and len(raw_val) == expected_len:
        try:
            return [float(v) for v in raw_val]
        except (TypeError, ValueError):
            return None
    if isinstance(raw_val, str):
        tag_nums = _TAG_NUM_RE.findall(raw_val)
        if len(tag_nums) == expected_len:
            return [float(v) for v in tag_nums]
        plain = re.findall(r"-?\d+(?:\.\d+)?", raw_val)
        if len(plain) == expected_len:
            return [float(v) for v in plain]
    return None


def _scale_coord_list(vals: list[float]) -> list[float]:
    """Convert `0..1000` (or `0..1`) coordinates cleanly into `[0.0, 1.0]`."""
    if any(v > 1.05 for v in vals):
        return [max(0.0, min(1.0, v / 1000.0)) for v in vals]
    return [max(0.0, min(1.0, v)) for v in vals]


class LocalOpenAIGroundingProvider:
    """Local OpenAI-compatible VLM spotter (managed `llama-server`, Ollama, LM Studio, vLLM)."""

    def __init__(
        self,
        *,
        base_url: str | None = None,
        model: str | None = None,
        coord_format: str = "auto",
        api_key: str | None = None,
        min_interval_s: float = 0.25,
        timeout_s: float = 60.0,
        http_client: httpx.Client | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        clock_fn: Callable[[], float] = time.monotonic,
        event_callback: Callable[[str, str, dict[str, Any]], None] | None = None,
        ready_waiter: Callable[[float], tuple[bool, str]] | None = None,
    ) -> None:
        self.base_url = (
            base_url
            or os.environ.get("HORUS_AUTONOMY_LOCAL_BASE_URL")
            or os.environ.get("HORUS_ROBOTICS_LOCAL_BASE_URL")
            or "http://127.0.0.1:11434/v1"
        ).rstrip("/")
        self.model = (
            model
            or os.environ.get("HORUS_AUTONOMY_LOCAL_MODEL")
            or os.environ.get("HORUS_ROBOTICS_LOCAL_MODEL")
            or "qwen3.5:4b"
        ).strip()
        self.coord_format = (coord_format or "auto").strip().lower()
        self._api_key = (api_key or "").strip() or None
        self._injected_client = http_client
        self._client = http_client or httpx.Client(
            timeout=httpx.Timeout(connect=5.0, read=float(timeout_s), write=15.0, pool=5.0)
        )
        self._ready_waiter = ready_waiter
        self._lock = threading.Lock()
        self.guard = CloudGroundingGuard(
            provider="local",
            model=self.model,
            min_interval_s=min_interval_s,
            max_calls_per_skill=999,
            max_calls_per_mission=9999,
            timeout_s=timeout_s,
            retry_backoff_s=0.0,
            max_retries=0,
            enforce_caps=False,
            sleep_fn=sleep_fn,
            clock_fn=clock_fn,
            event_callback=event_callback,
        )

    def configure(
        self,
        *,
        base_url: str | None = None,
        model: str | None = None,
        coord_format: str | None = None,
        api_key: str | None = None,
    ) -> None:
        with self._lock:
            if base_url is not None and base_url.strip():
                self.base_url = base_url.strip().rstrip("/")
            if model is not None and model.strip():
                self.model = model.strip()
                self.guard.model = self.model
            if coord_format is not None and coord_format.strip():
                self.coord_format = coord_format.strip().lower()
            if api_key is not None:
                self._api_key = api_key.strip() or None

    def reload_api_key(self, api_key: str | None) -> None:
        with self._lock:
            self._api_key = (api_key or "").strip() or None

    def is_available(self) -> bool:
        with self._lock:
            return bool(self.base_url and self.model)

    def begin_skill(self) -> None:
        self.guard.begin_skill()

    def reset_mission(self) -> None:
        self.guard.reset_mission()

    def reset_skill_budget(self) -> None:
        self.begin_skill()

    def reset_mission_budget(self) -> None:
        self.reset_mission()

    def update_limits(
        self,
        *,
        max_calls_per_skill: int | None = None,
        max_calls_per_mission: int | None = None,
    ) -> None:
        self.guard.update_limits(
            max_calls_per_skill=max_calls_per_skill,
            max_calls_per_mission=max_calls_per_mission,
        )

    def stats(self) -> dict[str, Any]:
        st = self.guard.stats(configured=self.is_available())
        st["base_url"] = self.base_url
        st["coord_format"] = self._effective_coord_format()
        return st

    def _effective_coord_format(self) -> str:
        from horus.autonomy.local_models import infer_coord_format

        return infer_coord_format(self.model, self.coord_format)

    def _headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self._api_key:
            h["Authorization"] = f"Bearer {self._api_key}"
        return h

    def _chat_completion(
        self,
        messages: list[dict[str, Any]],
        *,
        max_tokens: int,
    ) -> tuple[str | None, str | None, str | None, int]:
        if self._ready_waiter is not None:
            ready_ok, ready_err = self._ready_waiter(max(self.guard.timeout_s, 120.0))
            if not ready_ok:
                return None, "connection_refused", ready_err, 0

        allowed, err_kind, err_msg = self.guard.acquire_slot(configured=self.is_available())
        if not allowed:
            return None, err_kind, err_msg, 0

        url = f"{self.base_url}/chat/completions"
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": int(max_tokens),
        }
        started = time.perf_counter()
        try:
            resp = self._client.post(url, headers=self._headers(), json=payload, timeout=self.guard.timeout_s)
            latency_ms = int(round((time.perf_counter() - started) * 1000.0))
            if 200 <= resp.status_code < 300:
                body = resp.json()
                choices = body.get("choices") if isinstance(body, Mapping) else None
                if isinstance(choices, list) and choices:
                    msg = choices[0].get("message") or {}
                    text = str(msg.get("content") or "")
                    return text, None, None, latency_ms
                return None, "parse", "Empty completion response from local VLM", latency_ms

            txt = redact_secrets(resp.text[:240], self._api_key)
            low = txt.lower()
            if resp.status_code == 404 or "not found" in low or "does not exist" in low:
                return None, "model_not_found", f"Local model `{self.model}` not found: {txt}", latency_ms
            if "mmproj" in low:
                return None, "missing_mmproj", f"Missing mmproj projector on local server: {txt}", latency_ms
            if any(tok in low for tok in ("vision", "image_url", "multimodal", "unsupported content")):
                return None, "vision_unsupported", f"Model does not accept vision image_url input: {txt}", latency_ms
            return None, "other", f"Local server HTTP {resp.status_code}: {txt}", latency_ms
        except httpx.TimeoutException as exc:
            latency_ms = int(round((time.perf_counter() - started) * 1000.0))
            return None, "timeout", f"Local VLM request timed out ({exc})", latency_ms
        except httpx.ConnectError as exc:
            latency_ms = int(round((time.perf_counter() - started) * 1000.0))
            return None, "connection_refused", f"Cannot reach local VLM at {self.base_url}: {exc}", latency_ms
        except Exception as exc:
            latency_ms = int(round((time.perf_counter() - started) * 1000.0))
            return None, "other", redact_secrets(f"Local VLM error: {exc}", self._api_key), latency_ms

    def locate_target(
        self,
        raw_jpeg_bytes: bytes,
        description: str,
        *,
        allow_point_fallback: bool = True,
    ) -> LocateTargetResult:
        resized_jpeg, thumb = prepare_image_jpeg(raw_jpeg_bytes)
        cached = self.guard.lookup_dedupe("locate_target", description, thumb)
        if isinstance(cached, LocateTargetResult):
            return LocateTargetResult(
                found=cached.found,
                bbox_norm=cached.bbox_norm,
                point_norm=cached.point_norm,
                confidence=cached.confidence,
                reason=cached.reason,
                provider="local",
                latency_ms=0,
                used_point_fallback=cached.used_point_fallback,
                cached=True,
            )

        fmt = self._effective_coord_format()
        order_label = "[ymin, xmin, ymax, xmax]" if fmt == "yxyx" else "[xmin, ymin, xmax, ymax]"
        pt_label = "[y, x]" if fmt == "yxyx" else "[x, y]"
        prompt = (
            "Locate the target described below in this drone camera frame.\n"
            f"Target: {json.dumps(description)}.\n"
            f"Use 0..1000 normalized coordinates with bbox format {order_label} and point format {pt_label}.\n"
            'Return ONLY JSON: {"found": bool, "bbox": [a, b, c, d]|null, "point": [p1, p2]|null, "confidence": float(0..1), "reason": str}.'
        )
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": _to_data_url(resized_jpeg)}},
                ],
            }
        ]
        raw_text, err_kind, err_msg, latency_ms = self._chat_completion(messages, max_tokens=180)
        if raw_text is None:
            self.guard.record_outcome(
                op="locate_target",
                latency_ms=latency_ms,
                ok=False,
                error_kind=err_kind,
                error_message=err_msg,
                secret_keys=(self._api_key,),
            )
            return LocateTargetResult(
                found=False,
                confidence=0.0,
                reason=err_msg or "Local VLM locate_target failed",
                provider="local",
                latency_ms=latency_ms,
                error_kind=err_kind,
                error_message=err_msg,
            )

        # Tolerate markdown fences and tag-wrapped numbers
        cleaned_text = _TAG_NUM_RE.sub(lambda m: m.group(1), raw_text)
        try:
            data = json.loads(extract_json_text(cleaned_text))
        except Exception:
            data = None

        if not isinstance(data, Mapping):
            self.guard.record_outcome(
                op="locate_target",
                latency_ms=latency_ms,
                ok=False,
                error_kind="parse",
                error_message="Malformed JSON from local VLM",
            )
            return LocateTargetResult(
                found=False,
                confidence=0.0,
                reason="Malformed JSON from local VLM",
                provider="local",
                latency_ms=latency_ms,
                error_kind="parse",
                error_message="Malformed JSON from local VLM",
            )

        raw_box = data.get("bbox") or data.get("bbox_2d") or data.get("box_2d")
        raw_pt = data.get("point")

        bbox_norm: tuple[float, float, float, float] | None = None
        point_norm: tuple[float, float] | None = None
        used_point = False

        box_vals = _parse_local_coord_values(raw_box, 4)
        if box_vals is not None:
            s = _scale_coord_list(box_vals)
            if fmt == "yxyx":
                bbox_norm = clamp_norm_bbox(s[1], s[0], s[3], s[2])
            else:
                bbox_norm = clamp_norm_bbox(s[0], s[1], s[2], s[3])

        pt_vals = _parse_local_coord_values(raw_pt, 2)
        if pt_vals is not None:
            ps = _scale_coord_list(pt_vals)
            point_norm = (ps[1], ps[0]) if fmt == "yxyx" else (ps[0], ps[1])

        if bbox_norm is not None and point_norm is None:
            point_norm = (0.5 * (bbox_norm[0] + bbox_norm[2]), 0.5 * (bbox_norm[1] + bbox_norm[3]))

        found_flag = bool(data.get("found", bbox_norm is not None or point_norm is not None))
        if found_flag and bbox_norm is None and point_norm is not None and allow_point_fallback:
            bbox_norm = synthetic_box_from_point(point_norm[0], point_norm[1])
            used_point = True

        found = bool(found_flag and bbox_norm is not None)
        res = LocateTargetResult(
            found=found,
            bbox_norm=bbox_norm if found else None,
            point_norm=point_norm if found else None,
            confidence=max(0.0, min(1.0, float(data.get("confidence", 0.85) or 0.85))) if found else 0.0,
            reason=str(data.get("reason") or ""),
            provider="local",
            latency_ms=latency_ms,
            used_point_fallback=used_point,
        )
        self.guard.store_dedupe("locate_target", description, thumb, res)
        self.guard.record_outcome(
            op="locate_target",
            latency_ms=latency_ms,
            ok=True,
            decision={"found": found, "bbox_norm": list(bbox_norm) if bbox_norm else None, "coord_format": fmt},
            secret_keys=(self._api_key,),
        )
        return res

    def verify_target(
        self,
        crop_jpeg_bytes: bytes,
        description: str,
        *,
        full_frame_jpeg_bytes: bytes | None = None,
        bbox_norm: tuple[float, float, float, float] | None = None,
    ) -> VerifyTargetResult:
        resized_jpeg, thumb = prepare_image_jpeg(crop_jpeg_bytes, max_dim=512, quality=80)
        cached = self.guard.lookup_dedupe("verify_target", description, thumb)
        if isinstance(cached, VerifyTargetResult):
            return VerifyTargetResult(
                match=cached.match,
                confidence=cached.confidence,
                reason=cached.reason,
                provider="local",
                latency_ms=0,
                cached=True,
            )

        prompt = (
            f"Does the main object in this cropped drone camera image match: {json.dumps(description)}? "
            "Start your reply with YES or NO followed by a short reason."
        )
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": _to_data_url(resized_jpeg)}},
                ],
            }
        ]
        raw_text, err_kind, err_msg, latency_ms = self._chat_completion(messages, max_tokens=32)
        if raw_text is None:
            self.guard.record_outcome(
                op="verify_target",
                latency_ms=latency_ms,
                ok=False,
                error_kind=err_kind,
                error_message=err_msg,
                secret_keys=(self._api_key,),
            )
            return VerifyTargetResult(
                match=None,
                confidence=0.0,
                reason=err_msg or "Local VLM verify_target failed",
                provider="local",
                latency_ms=latency_ms,
                error_kind=err_kind,
                error_message=err_msg,
            )

        low = raw_text.strip().lower()
        match_val: bool | None = None
        if low.startswith("yes") or " yes" in low or '"match": true' in low:
            match_val = True
        elif low.startswith("no") or "not match" in low or '"match": false' in low:
            match_val = False

        res = VerifyTargetResult(
            match=match_val,
            confidence=0.85 if match_val is not None else 0.0,
            reason=raw_text.strip()[:200],
            provider="local",
            latency_ms=latency_ms,
        )
        self.guard.store_dedupe("verify_target", description, thumb, res)
        self.guard.record_outcome(
            op="verify_target",
            latency_ms=latency_ms,
            ok=True,
            decision={"match": res.match, "confidence": res.confidence},
            secret_keys=(self._api_key,),
        )
        return res

    def test_connection(self) -> dict[str, Any]:
        started = time.perf_counter()
        if not self.is_available():
            return {
                "ok": False,
                "provider": "local",
                "latency_ms": 0,
                "model": self.model,
                "error": "Local server URL or model name is missing.",
                "error_kind": "other",
            }
        # 1. Check /models reachability
        try:
            models_resp = self._client.get(
                f"{self.base_url}/models",
                headers=self._headers(),
                timeout=min(5.0, self.guard.timeout_s),
            )
            if models_resp.status_code == 404:
                pass
            elif models_resp.status_code >= 400:
                return {
                    "ok": False,
                    "provider": "local",
                    "latency_ms": int(round((time.perf_counter() - started) * 1000.0)),
                    "model": self.model,
                    "error": f"HTTP {models_resp.status_code} from {self.base_url}/models",
                    "error_kind": "other",
                }
        except httpx.TimeoutException as exc:
            return {
                "ok": False,
                "provider": "local",
                "latency_ms": int(round((time.perf_counter() - started) * 1000.0)),
                "model": self.model,
                "error": f"Timed out reaching {self.base_url}: {exc}",
                "error_kind": "timeout",
            }
        except httpx.ConnectError as exc:
            return {
                "ok": False,
                "provider": "local",
                "latency_ms": int(round((time.perf_counter() - started) * 1000.0)),
                "model": self.model,
                "error": f"Connection refused at {self.base_url}: {exc}",
                "error_kind": "connection_refused",
            }
        except Exception as exc:
            return {
                "ok": False,
                "provider": "local",
                "latency_ms": int(round((time.perf_counter() - started) * 1000.0)),
                "model": self.model,
                "error": redact_secrets(str(exc), self._api_key),
                "error_kind": "other",
            }

        # 2. Minimal 32x32 vision ping
        tiny = np.zeros((32, 32, 3), dtype=np.uint8)
        ok_enc, buf = cv2.imencode(".jpg", tiny, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok_enc:
            raise RuntimeError("Failed to generate 32x32 test JPEG")
        raw_text, err_kind, err_msg, _ = self._chat_completion(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Reply with ok."},
                        {"type": "image_url", "image_url": {"url": _to_data_url(buf.tobytes())}},
                    ],
                }
            ],
            max_tokens=8,
        )
        latency_ms = int(round((time.perf_counter() - started) * 1000.0))
        if raw_text is not None:
            return {
                "ok": True,
                "provider": "local",
                "latency_ms": latency_ms,
                "model": self.model,
                "error": None,
                "error_kind": None,
            }
        return {
            "ok": False,
            "provider": "local",
            "latency_ms": latency_ms,
            "model": self.model,
            "error": err_msg,
            "error_kind": err_kind,
        }


class MockGroundingProvider:
    """Deterministic offline GroundingProvider for unit tests and local SITL smoke runs."""

    def __init__(
        self,
        *,
        locate_fn: Callable[[bytes, str], LocateTargetResult] | None = None,
        verify_fn: Callable[[bytes, str], VerifyTargetResult] | None = None,
        available: bool = True,
        provider_name: str = "moondream",
        max_calls_per_skill: int = 8,
        max_calls_per_mission: int = 25,
    ) -> None:
        self._locate_fn = locate_fn
        self._verify_fn = verify_fn
        self._available = available
        self.provider_name = provider_name
        self.max_calls_per_skill = max_calls_per_skill
        self.max_calls_per_mission = max_calls_per_mission
        self.calls_skill = 0
        self.calls_mission = 0
        self.locate_calls: list[dict[str, Any]] = []
        self.verify_calls: list[dict[str, Any]] = []

    def is_available(self) -> bool:
        return self._available

    def reload_api_key(self, api_key: str | None) -> None:
        self._available = bool(api_key)

    def begin_skill(self) -> None:
        self.calls_skill = 0

    def reset_mission(self) -> None:
        self.calls_skill = 0
        self.calls_mission = 0

    def reset_skill_budget(self) -> None:
        self.begin_skill()

    def reset_mission_budget(self) -> None:
        self.reset_mission()

    def update_limits(
        self,
        *,
        max_calls_per_skill: int | None = None,
        max_calls_per_mission: int | None = None,
    ) -> None:
        if max_calls_per_skill is not None:
            self.max_calls_per_skill = max(1, int(max_calls_per_skill))
        if max_calls_per_mission is not None:
            self.max_calls_per_mission = max(1, int(max_calls_per_mission))

    def locate_target(
        self,
        raw_jpeg_bytes: bytes,
        description: str,
        *,
        allow_point_fallback: bool = True,
    ) -> LocateTargetResult:
        self.calls_skill += 1
        self.calls_mission += 1
        self.locate_calls.append({"description": description, "bytes": len(raw_jpeg_bytes)})
        if self._locate_fn is not None:
            return self._locate_fn(raw_jpeg_bytes, description)
        return LocateTargetResult(
            found=True,
            bbox_norm=(0.35, 0.25, 0.65, 0.80),
            point_norm=(0.50, 0.525),
            confidence=0.92,
            reason="Mock localized target",
            provider=self.provider_name,
            latency_ms=2,
        )

    def verify_target(
        self,
        crop_jpeg_bytes: bytes,
        description: str,
        *,
        full_frame_jpeg_bytes: bytes | None = None,
        bbox_norm: tuple[float, float, float, float] | None = None,
    ) -> VerifyTargetResult:
        self.calls_skill += 1
        self.calls_mission += 1
        self.verify_calls.append({"description": description, "bytes": len(crop_jpeg_bytes)})
        if self._verify_fn is not None:
            return self._verify_fn(crop_jpeg_bytes, description)
        return VerifyTargetResult(
            match=True,
            confidence=0.95,
            reason="Mock verified",
            provider=self.provider_name,
            latency_ms=1,
        )

    def test_connection(self) -> dict[str, Any]:
        return {
            "ok": self._available,
            "provider": self.provider_name,
            "latency_ms": 1,
            "model": "mock-grounding",
            "error": None if self._available else "Unavailable",
            "error_kind": None if self._available else "invalid_key",
        }

    def stats(self) -> dict[str, Any]:
        return {
            "provider": self.provider_name,
            "model": "mock-grounding",
            "configured": self._available,
            "calls_skill": self.calls_skill,
            "calls_mission": self.calls_mission,
            "max_calls_per_skill": self.max_calls_per_skill,
            "max_calls_per_mission": self.max_calls_per_mission,
            "min_interval_s": 0.0,
            "dedupe_hits": 0,
            "last_latency_ms": 1,
            "last_decision": None,
            "last_error": None,
            "last_error_kind": None,
        }


class AgentGroundingProvider:
    """Direct multimodal agent grounding mode (AI Pilot / MCP agent supplies coordinates directly)."""

    provider_name = "agent"

    def is_available(self) -> bool:
        return False

    def reload_api_key(self, api_key: str | None) -> None:
        return None

    def begin_skill(self) -> None:
        return None

    def reset_mission(self) -> None:
        return None

    def reset_skill_budget(self) -> None:
        return None

    def reset_mission_budget(self) -> None:
        return None

    def update_limits(
        self,
        *,
        max_calls_per_skill: int | None = None,
        max_calls_per_mission: int | None = None,
    ) -> None:
        return None

    def locate_target(
        self,
        raw_jpeg_bytes: bytes,
        description: str,
        *,
        allow_point_fallback: bool = True,
    ) -> LocateTargetResult:
        return LocateTargetResult(
            found=False,
            provider="agent",
            reason=(
                "Direct Agent Vision mode is active; inspect the camera frame "
                "and call lock_target(point=[x, y], description=...)."
            ),
        )

    def verify_target(
        self,
        crop_jpeg_bytes: bytes,
        description: str,
        *,
        full_frame_jpeg_bytes: bytes | None = None,
        bbox_norm: tuple[float, float, float, float] | None = None,
    ) -> VerifyTargetResult:
        return VerifyTargetResult(
            match=None,
            provider="agent",
            reason="Agent vision verifies targets directly.",
        )

    def test_connection(self) -> dict[str, Any]:
        return {
            "ok": True,
            "provider": "agent",
            "model": "direct-agent-vision",
            "latency_ms": 0,
            "detail": "AI Pilot / MCP agent supplies coordinates directly (0 external spotter calls).",
        }

    def stats(self) -> dict[str, Any]:
        return {
            "provider": "agent",
            "model": "direct-agent-vision",
            "configured": True,
            "available": True,
            "calls_skill": 0,
            "calls_mission": 0,
            "max_calls_per_skill": 0,
            "max_calls_per_mission": 0,
            "last_latency_ms": 0,
        }


class Molmo3GroundingProvider:
    """In-process GroundingProvider backed by `Molmo3Engine` (4-bit quantized Molmo3-4B)."""

    provider_name = "molmo3"

    def __init__(
        self,
        engine: Any | None = None,
        *,
        event_callback: Callable[[str, str, dict[str, Any]], None] | None = None,
    ) -> None:
        if engine is None:
            from horus.autonomy.molmo3_engine import Molmo3Engine

            engine = Molmo3Engine()
        self.engine = engine
        self._event_callback = event_callback
        self.calls_skill = 0
        self.calls_mission = 0
        self._last_latency_ms = 0
        self._last_error: str | None = None

    def is_available(self) -> bool:
        from horus.autonomy.models import molmo3_readiness

        if self.engine.is_loaded():
            return True
        return bool(molmo3_readiness().get("ready"))

    def reload_api_key(self, api_key: str | None) -> None:
        del api_key
        return None

    def begin_skill(self) -> None:
        self.calls_skill = 0

    def reset_mission(self) -> None:
        self.calls_skill = 0
        self.calls_mission = 0
        self._last_error = None

    def reset_skill_budget(self) -> None:
        self.begin_skill()

    def reset_mission_budget(self) -> None:
        self.reset_mission()

    def update_limits(
        self,
        *,
        max_calls_per_skill: int | None = None,
        max_calls_per_mission: int | None = None,
    ) -> None:
        del max_calls_per_skill, max_calls_per_mission
        return None

    def locate_target(
        self,
        raw_jpeg_bytes: bytes,
        description: str,
        *,
        allow_point_fallback: bool = True,
    ) -> LocateTargetResult:
        self.calls_skill += 1
        self.calls_mission += 1
        prompt = (
            f"Point to {description} and tell me how far it is from the camera."
            if allow_point_fallback
            else f"Segment {description}."
        )
        try:
            res = self.engine.query_image(raw_jpeg_bytes, prompt, max_new_tokens=256)
            self._last_latency_ms = int(res.get("latency_ms", 0))
            self._last_error = None
            point_norm: tuple[float, float] | None = None
            bbox_norm: tuple[float, float, float, float] | None = None
            confidence = 0.0
            used_point = False

            for el in res.get("elements") or []:
                el_conf = el.get("confidence")
                if isinstance(el_conf, (int, float)):
                    confidence = max(confidence, float(el_conf))
                for m in el.get("masks") or []:
                    mb = m.get("bbox_norm")
                    mc = m.get("center_norm")
                    if isinstance(mb, list) and len(mb) == 4:
                        bbox_norm = clamp_norm_bbox(mb[0], mb[1], mb[2], mb[3])
                    if isinstance(mc, list) and len(mc) == 2:
                        point_norm = (float(mc[0]), float(mc[1]))
                    if bbox_norm is not None:
                        break
                for c in el.get("coordinates") or []:
                    if "x_norm" in c and "y_norm" in c:
                        point_norm = (
                            max(0.0, min(1.0, float(c["x_norm"]))),
                            max(0.0, min(1.0, float(c["y_norm"]))),
                        )
                        break
                if point_norm is not None and bbox_norm is not None:
                    break

            if point_norm is not None and bbox_norm is None and allow_point_fallback:
                bbox_norm = synthetic_box_from_point(point_norm[0], point_norm[1])
                used_point = True
            elif bbox_norm is not None and point_norm is None:
                point_norm = (0.5 * (bbox_norm[0] + bbox_norm[2]), 0.5 * (bbox_norm[1] + bbox_norm[3]))

            found = point_norm is not None and bbox_norm is not None
            if found and confidence <= 0.0:
                confidence = 0.85

            if self._event_callback is not None:
                try:
                    self._event_callback(
                        "grounding_call",
                        f"molmo3.locate_target ({self._last_latency_ms} ms, {'found' if found else 'miss'})",
                        {
                            "provider": "molmo3",
                            "model": self.engine.repo_id,
                            "operation": "locate_target",
                            "latency_ms": self._last_latency_ms,
                            "ok": True,
                            "found": found,
                        },
                    )
                except Exception:
                    pass

            return LocateTargetResult(
                found=found,
                bbox_norm=bbox_norm if found else None,
                point_norm=point_norm if found else None,
                confidence=round(confidence, 3) if found else 0.0,
                reason=str(res.get("text") or "").strip()[:200] or ("Molmo3 located target" if found else "Not found"),
                provider="molmo3",
                latency_ms=self._last_latency_ms,
                used_point_fallback=used_point,
                metrics={"elements": res.get("elements") or []},
            )
        except Exception as exc:
            self._last_error = f"{type(exc).__name__}: {exc}"
            return LocateTargetResult(
                found=False,
                confidence=0.0,
                reason=self._last_error,
                provider="molmo3",
                latency_ms=0,
                error_kind="other",
                error_message=self._last_error,
            )

    def verify_target(
        self,
        crop_jpeg_bytes: bytes,
        description: str,
        *,
        full_frame_jpeg_bytes: bytes | None = None,
        bbox_norm: tuple[float, float, float, float] | None = None,
    ) -> VerifyTargetResult:
        del full_frame_jpeg_bytes, bbox_norm
        self.calls_skill += 1
        self.calls_mission += 1
        prompt = (
            f"Does the main object in this cropped drone camera image match: {json.dumps(description)}? "
            "Start your reply with YES or NO followed by a short reason."
        )
        try:
            res = self.engine.query_image(crop_jpeg_bytes, prompt, max_new_tokens=48, max_crops=1)
            self._last_latency_ms = int(res.get("latency_ms", 0))
            self._last_error = None
            text = str(res.get("text") or "").strip()
            low = text.lower()
            match_val: bool | None = None
            if low.startswith("yes") or " yes" in low:
                match_val = True
            elif low.startswith("no") or "not match" in low:
                match_val = False
            return VerifyTargetResult(
                match=match_val,
                confidence=0.85 if match_val is not None else 0.0,
                reason=text[:200],
                provider="molmo3",
                latency_ms=self._last_latency_ms,
            )
        except Exception as exc:
            self._last_error = f"{type(exc).__name__}: {exc}"
            return VerifyTargetResult(
                match=None,
                confidence=0.0,
                reason=self._last_error,
                provider="molmo3",
                latency_ms=0,
                error_kind="other",
                error_message=self._last_error,
            )

    def test_connection(self) -> dict[str, Any]:
        st = self.engine.status()
        readiness = st.get("readiness") or {}
        ready = bool(readiness.get("ready")) or bool(st.get("loaded"))
        return {
            "ok": ready,
            "provider": "molmo3",
            "model": self.engine.repo_id,
            "latency_ms": self._last_latency_ms,
            "detail": (
                f"Loaded on {st['runtime']['device']} ({st['runtime']['precision']})"
                if st.get("loaded")
                else (
                    f"Ready ({readiness.get('path')})"
                    if ready
                    else str(readiness.get("fix_hint") or "Molmo3 weights or dependencies missing")
                )
            ),
            "error": None if ready else str(readiness.get("fix_hint") or "Molmo3 not ready"),
            "error_kind": None if ready else "missing_model",
        }

    def stats(self) -> dict[str, Any]:
        st = self.engine.status()
        return {
            "provider": "molmo3",
            "model": self.engine.repo_id,
            "configured": self.is_available(),
            "loaded": bool(st.get("loaded")),
            "calls_skill": self.calls_skill,
            "calls_mission": self.calls_mission,
            "max_calls_per_skill": 0,
            "max_calls_per_mission": 0,
            "last_latency_ms": self._last_latency_ms,
            "last_error": self._last_error or st.get("last_error"),
            "runtime": st.get("runtime"),
        }
