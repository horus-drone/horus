"""Hardware-agnostic Molmo3-4B (4-bit) runtime, live drone video buffer, and grounding decoder."""

from __future__ import annotations

import base64
from collections import deque
from dataclasses import dataclass
import functools
import io
import logging
import os
import re
import threading
import time
from typing import Any, Callable, Literal, Mapping, Sequence

import cv2
import numpy as np

from horus.accelerator import (
    bf16_is_native,
    configure_accelerator,
    device_type,
    is_oom_error,
    memory_stats,
    release_accelerator_memory,
    reset_peak_memory,
    select_device,
)
from horus.autonomy.models import (
    MOLMO3_DEFAULT_REPO_ID,
    molmo3_readiness,
    resolve_molmo3_model_path,
)

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class BufferedVideoFrame:
    """Single downscaled BGR frame retained in the rolling drone video buffer."""

    frame_id: int
    timestamp_s: float
    bgr_frame: np.ndarray


class LiveVideoBuffer:
    """Thread-safe rolling buffer of live drone frames for Molmo3 video inference.

    Ingests raw camera frames from the drone/simulator at up to `ingest_fps` Hz,
    keeps up to `max_duration_s` seconds (capped at `max_stored_frames`), and
    produces `{frames, timestamps}` dicts formatted for `Molmo3Processor`.
    """

    def __init__(
        self,
        *,
        max_duration_s: float = 30.0,
        ingest_fps: float = 4.0,
        max_stored_frames: int = 120,
        max_edge_px: int = 640,
    ) -> None:
        self._max_duration_s = max(2.0, float(max_duration_s))
        self._ingest_fps = max(0.5, min(15.0, float(ingest_fps)))
        self._max_stored_frames = max(8, int(max_stored_frames))
        self._max_edge_px = max(160, int(max_edge_px))
        self._lock = threading.Lock()
        self._frames: deque[BufferedVideoFrame] = deque()
        self._last_stored_ts: float | None = None
        self._last_pushed_frame_id: int | None = None

    def push_frame(self, frame_id: int, timestamp_s: float, bgr_frame: np.ndarray) -> bool:
        """Store a frame if the ingest interval has elapsed; returns True if stored."""
        if bgr_frame is None or bgr_frame.size == 0:
            return False
        ts = float(timestamp_s)
        min_dt = 1.0 / self._ingest_fps
        with self._lock:
            if self._last_stored_ts is not None and (ts - self._last_stored_ts) < (min_dt - 1e-4):
                return False
            # Downscale oversized frames on ingest to bound RAM and keep RGB conversion fast.
            h, w = bgr_frame.shape[:2]
            long_side = max(h, w)
            if self._max_edge_px > 0 and long_side > self._max_edge_px:
                scale = float(self._max_edge_px) / float(long_side)
                new_w = max(2, int(round(w * scale)))
                new_h = max(2, int(round(h * scale)))
                stored = cv2.resize(bgr_frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
            else:
                stored = bgr_frame.copy()

            self._frames.append(BufferedVideoFrame(frame_id=int(frame_id), timestamp_s=ts, bgr_frame=stored))
            self._last_stored_ts = ts
            self._last_pushed_frame_id = int(frame_id)

            cutoff = ts - self._max_duration_s
            while len(self._frames) > self._max_stored_frames or (
                len(self._frames) > 2 and self._frames[0].timestamp_s < cutoff
            ):
                self._frames.popleft()
            return True

    def clear(self) -> None:
        with self._lock:
            self._frames.clear()
            self._last_stored_ts = None
            self._last_pushed_frame_id = None

    def latest_frame(self) -> BufferedVideoFrame | None:
        with self._lock:
            return self._frames[-1] if self._frames else None

    def stats(self) -> dict[str, Any]:
        with self._lock:
            count = len(self._frames)
            if count == 0:
                return {
                    "buffered_frames": 0,
                    "span_s": 0.0,
                    "latest_frame_id": self._last_pushed_frame_id,
                    "width": 0,
                    "height": 0,
                    "ingest_fps": self._ingest_fps,
                    "max_duration_s": self._max_duration_s,
                }
            span = max(0.0, float(self._frames[-1].timestamp_s - self._frames[0].timestamp_s))
            h, w = self._frames[-1].bgr_frame.shape[:2]
            return {
                "buffered_frames": count,
                "span_s": round(span, 2),
                "latest_frame_id": self._frames[-1].frame_id,
                "width": int(w),
                "height": int(h),
                "ingest_fps": self._ingest_fps,
                "max_duration_s": self._max_duration_s,
            }

    def sample_clip(
        self,
        *,
        fps: float = 2.0,
        duration_s: float = 6.0,
        max_frames: int = 8,
    ) -> dict[str, Any]:
        """Sample up to `max_frames` RGB frames from the trailing `duration_s` at `fps`."""
        eff_fps = max(0.25, min(4.0, float(fps)))
        eff_dur = max(1.0, min(self._max_duration_s, float(duration_s)))
        eff_max = max(2, min(64, int(max_frames)))

        with self._lock:
            if not self._frames:
                raise RuntimeError(
                    "No live video frames buffered yet. Start a flight session or push frames first."
                )
            end_ts = self._frames[-1].timestamp_s
            start_ts = end_ts - eff_dur
            window = [item for item in self._frames if item.timestamp_s >= start_ts]
            if not window:
                window = [self._frames[-1]]

        # Walk backward from newest or forward from oldest stepping by 1/eff_fps.
        t0 = window[0].timestamp_s
        step = 1.0 / eff_fps
        selected: list[BufferedVideoFrame] = []
        next_t = t0
        for item in window:
            if item.timestamp_s + 1e-6 >= next_t:
                selected.append(item)
                next_t = item.timestamp_s + step

        if not selected:
            selected = [window[-1]]
        elif selected[-1].frame_id != window[-1].frame_id and (window[-1].timestamp_s - selected[-1].timestamp_s) >= (0.35 * step):
            selected.append(window[-1])

        if len(selected) > eff_max:
            indices = np.linspace(0, len(selected) - 1, eff_max, dtype=int)
            selected = [selected[int(idx)] for idx in indices]

        # Ensure uniform frame shapes (in case stream resized mid-flight).
        target_h, target_w = selected[-1].bgr_frame.shape[:2]
        rgb_list: list[np.ndarray] = []
        frame_ids: list[int] = []
        ts_list: list[float] = []
        origin_ts = selected[0].timestamp_s
        for item in selected:
            bgr = item.bgr_frame
            if bgr.shape[:2] != (target_h, target_w):
                bgr = cv2.resize(bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)
            rgb_list.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            frame_ids.append(item.frame_id)
            ts_list.append(round(max(0.0, float(item.timestamp_s - origin_ts)), 3))

        frames_arr = np.stack(rgb_list, axis=0).astype(np.uint8, copy=False)
        ts_arr = np.asarray(ts_list, dtype=np.float64)
        span_s = float(ts_arr[-1] - ts_arr[0]) if ts_arr.size > 1 else 0.0
        actual_fps = round((len(selected) - 1) / span_s, 2) if span_s > 0.05 and len(selected) > 1 else eff_fps
        return {
            "frames": frames_arr,
            "timestamps": ts_arr,
            "frame_ids": frame_ids,
            "requested_fps": eff_fps,
            "effective_fps": actual_fps,
            "duration_s": round(span_s, 2),
            "frame_count": int(frames_arr.shape[0]),
            "width": int(target_w),
            "height": int(target_h),
        }


def recommend_runtime_config(
    requested_device: str | None = None,
    *,
    precision: str = "auto",
    max_crops: int = 0,
    vram_policy: str = "auto",
) -> dict[str, Any]:
    """Compute hardware-agnostic Molmo3 runtime configuration for this host."""
    try:
        configure_accelerator()
        dev = select_device(requested_device)
        kind = device_type(dev)
    except Exception:
        dev = "cpu"
        kind = "cpu"

    # bitsandbytes 4-bit NF4 kernels require CUDA or CPU (MPS is unsupported by bitsandbytes).
    if kind == "mps":
        dev_str = "cpu"
        kind = "cpu"
    else:
        dev_str = str(dev)
        if dev_str == "cuda":
            dev_str = "cuda:0"

    native_bf16 = False
    cuda_bf16_supported = False
    total_mb = 0.0
    if kind == "cuda":
        try:
            import torch

            native_bf16 = bf16_is_native(dev_str)
            cuda_bf16_supported = bool(torch.cuda.is_bf16_supported())
        except Exception:
            native_bf16 = False
            cuda_bf16_supported = False
        total_mb = float(memory_stats(dev_str).get("total_mb") or 0.0)

    req_prec = (precision or "auto").strip().lower()
    if req_prec not in {"auto", "bf16", "fp16", "fp32"}:
        req_prec = "auto"

    if kind == "cpu":
        eff_prec = "fp32" if req_prec == "auto" else req_prec
    elif req_prec != "auto":
        eff_prec = req_prec
    elif native_bf16:
        eff_prec = "bf16"
    elif cuda_bf16_supported:
        # Turing (cc 7.5) supports emulated bf16 in PyTorch >= 2.x and keeps 100% parity
        # with the checkpoint's bf16 vision tower + subpatch_pos_embed; fp16 can also be
        # selected explicitly if desired.
        eff_prec = "bf16"
    else:
        eff_prec = "fp16"

    req_crops = int(max_crops or 0)
    if req_crops > 0:
        eff_crops = max(1, min(24, req_crops))
    elif kind == "cpu" or (0.0 < total_mb <= 6500.0):
        eff_crops = 4
    elif total_mb <= 12500.0:
        eff_crops = 8
    else:
        eff_crops = 12

    req_policy = (vram_policy or "auto").strip().lower()
    if req_policy not in {"auto", "coexist", "offload"}:
        req_policy = "auto"
    if req_policy == "auto":
        eff_policy = "offload" if (kind == "cuda" and 0.0 < total_mb < 10000.0) else "coexist"
    else:
        eff_policy = req_policy

    if kind == "cuda" and 0.0 < total_mb <= 6500.0:
        max_video_frames = 4
    elif kind == "cuda" and total_mb <= 12500.0:
        max_video_frames = 8
    else:
        max_video_frames = 16

    return {
        "device": dev_str,
        "device_type": kind,
        "precision": eff_prec,
        "native_bf16": native_bf16,
        "cuda_bf16_supported": cuda_bf16_supported,
        "total_vram_mb": round(total_mb, 1),
        "max_crops": eff_crops,
        "max_video_frames": max_video_frames,
        "vram_policy": eff_policy,
    }


def _to_json_scalar(val: Any) -> Any:
    if val is None or isinstance(val, (bool, int, str)):
        return val
    if isinstance(val, float):
        return None if (np.isnan(val) or np.isinf(val)) else round(float(val), 4)
    if hasattr(val, "item"):
        try:
            return _to_json_scalar(val.item())
        except Exception:
            pass
    if isinstance(val, np.ndarray):
        return [_to_json_scalar(x) for x in val.tolist()]
    if isinstance(val, (list, tuple)):
        return [_to_json_scalar(x) for x in val]
    if isinstance(val, Mapping):
        return {str(k): _to_json_scalar(v) for k, v in val.items()}
    return str(val)


def _encode_mask_overlay_png(mask: np.ndarray, *, max_width: int = 360) -> str | None:
    """Encode a boolean `[H, W]` mask into a lightweight translucent RGBA PNG data URL."""
    if mask is None or mask.size == 0 or not np.any(mask):
        return None
    h, w = mask.shape[:2]
    if w > max_width > 0:
        scale = float(max_width) / float(w)
        nw = max_width
        nh = max(1, int(round(h * scale)))
        m_u8 = cv2.resize(mask.astype(np.uint8), (nw, nh), interpolation=cv2.INTER_NEAREST) > 0
    else:
        nh, nw = h, w
        m_u8 = mask.astype(bool, copy=False)

    rgba = np.zeros((nh, nw, 4), dtype=np.uint8)
    # Bright cyan-teal mask fill with crisp contour highlight.
    rgba[m_u8] = (40, 210, 180, 96)
    contours, _ = cv2.findContours(m_u8.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cv2.drawContours(rgba, contours, -1, (80, 245, 210, 225), 2)

    # cv2.imencode uses BGRA channel order.
    bgra = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)
    ok, buf = cv2.imencode(".png", bgra)
    if not ok:
        return None
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _patch_molmo3_cache_compat(model: Any) -> None:
    """Bridge transformers >= 5.20 `cache` kwarg/output with Molmo3's `past_key_values`.

    Newer `transformers` (`5.20+`) passes `cache=` into `forward()` and reads
    `outputs["cache"]`, whereas upstream `modeling_molmo3.py` expects
    `past_key_values=`. Without this bridge, decode steps see `past_key_values=None`,
    treat every step as prefill, and fail once grounding tokens appear.
    """
    if getattr(model, "_horus_cache_patched", False):
        return
    orig_forward = model.forward

    @functools.wraps(orig_forward)
    def _compat_forward(*args: Any, **kwargs: Any) -> Any:
        if "cache" in kwargs:
            cache_val = kwargs.pop("cache")
            if kwargs.get("past_key_values") is None:
                kwargs["past_key_values"] = cache_val
        out = orig_forward(*args, **kwargs)
        if hasattr(out, "get") and out.get("cache") is None:
            pkv = getattr(out, "past_key_values", None)
            if pkv is not None:
                out["cache"] = pkv
        return out

    model.forward = _compat_forward
    model._horus_cache_patched = True


def _normalize_decoded_elements(
    decoded: Mapping[str, Any],
    *,
    processor: Any,
    width: int,
    height: int,
) -> list[dict[str, Any]]:
    """Convert Molmo3 `multi_modal` elements into JSON-safe HORUS structures."""
    raw_elements = decoded.get("multi_modal")
    if not isinstance(raw_elements, list):
        return []

    out: list[dict[str, Any]] = []
    for raw in raw_elements:
        if not isinstance(raw, Mapping):
            continue
        el_type = str(raw.get("type") or "unknown")
        entry: dict[str, Any] = {
            "grounding_id": raw.get("grounding_id"),
            "type": el_type,
            "label": raw.get("label"),
            "confidence": _to_json_scalar(raw.get("confidence")),
        }

        coords = raw.get("coordinates")
        if isinstance(coords, list):
            norm_coords: list[dict[str, Any]] = []
            for item in coords:
                if not isinstance(item, Mapping):
                    continue
                clean = {str(k): _to_json_scalar(v) for k, v in item.items()}
                if "depth" in clean:
                    dval = clean["depth"]
                    if not isinstance(dval, (int, float)) or float(dval) <= 0.0:
                        clean["depth"] = None
                if "x" in clean and "x_norm" not in clean and width > 0 and isinstance(clean["x"], (int, float)):
                    clean["x_norm"] = round(max(0.0, min(1.0, float(clean["x"]) / float(width))), 4)
                if "y" in clean and "y_norm" not in clean and height > 0 and isinstance(clean["y"], (int, float)):
                    clean["y_norm"] = round(max(0.0, min(1.0, float(clean["y"]) / float(height))), 4)
                c2d = clean.get("center_2d_norm")
                if (
                    "x_norm" not in clean
                    and isinstance(c2d, list)
                    and len(c2d) >= 2
                    and isinstance(c2d[0], (int, float))
                    and isinstance(c2d[1], (int, float))
                ):
                    clean["x_norm"] = round(max(0.0, min(1.0, float(c2d[0]))), 4)
                    clean["y_norm"] = round(max(0.0, min(1.0, float(c2d[1]))), 4)
                c2d_px = clean.get("center_2d")
                if (
                    "x_norm" not in clean
                    and isinstance(c2d_px, list)
                    and len(c2d_px) >= 2
                    and isinstance(c2d_px[0], (int, float))
                    and isinstance(c2d_px[1], (int, float))
                    and width > 0
                    and height > 0
                ):
                    px_x, px_y = float(c2d_px[0]), float(c2d_px[1])
                    nx = px_x / float(width) if px_x > 1.0 else px_x
                    ny = px_y / float(height) if px_y > 1.0 else px_y
                    clean["x_norm"] = round(max(0.0, min(1.0, nx)), 4)
                    clean["y_norm"] = round(max(0.0, min(1.0, ny)), 4)
                b2d = clean.get("bbox_2d")
                if (
                    isinstance(b2d, list)
                    and len(b2d) >= 4
                    and all(isinstance(v, (int, float)) for v in b2d[:4])
                    and width > 0
                    and height > 0
                ):
                    bx1, by1, bx2, by2 = (float(b2d[0]), float(b2d[1]), float(b2d[2]), float(b2d[3]))
                    if max(bx1, bx2) > 1.0 or max(by1, by2) > 1.0:
                        bx1, bx2 = bx1 / float(width), bx2 / float(width)
                        by1, by2 = by1 / float(height), by2 / float(height)
                    clean["bbox_2d_norm"] = [
                        round(max(0.0, min(1.0, bx1)), 4),
                        round(max(0.0, min(1.0, by1)), 4),
                        round(max(0.0, min(1.0, bx2)), 4),
                        round(max(0.0, min(1.0, by2)), 4),
                    ]
                    if "x_norm" not in clean:
                        clean["x_norm"] = round((clean["bbox_2d_norm"][0] + clean["bbox_2d_norm"][2]) * 0.5, 4)
                        clean["y_norm"] = round((clean["bbox_2d_norm"][1] + clean["bbox_2d_norm"][3]) * 0.5, 4)
                center_3d = clean.get("center")
                if (
                    clean.get("depth") is None
                    and isinstance(center_3d, list)
                    and len(center_3d) >= 3
                    and isinstance(center_3d[2], (int, float))
                    and float(center_3d[2]) > 0.0
                ):
                    clean["depth"] = round(float(center_3d[2]), 2)
                norm_coords.append(clean)
            entry["coordinates"] = norm_coords

        masks = raw.get("masks")
        if isinstance(masks, list) and masks:
            decoded_masks: list[dict[str, Any]] = []
            for rle in masks:
                if not isinstance(rle, Mapping):
                    continue
                try:
                    mask_bool = np.asarray(processor.rle_to_mask(dict(rle)), dtype=bool)
                    mh, mw = mask_bool.shape[:2]
                    ys, xs = np.nonzero(mask_bool)
                    pixel_count = int(xs.size)
                    area_frac = round(float(pixel_count) / float(max(1, mh * mw)), 4)
                    bbox_norm: list[float] | None = None
                    center_norm: list[float] | None = None
                    if pixel_count > 0:
                        x1 = max(0.0, min(1.0, float(xs.min()) / float(max(1, mw))))
                        y1 = max(0.0, min(1.0, float(ys.min()) / float(max(1, mh))))
                        x2 = max(0.0, min(1.0, float(xs.max() + 1) / float(max(1, mw))))
                        y2 = max(0.0, min(1.0, float(ys.max() + 1) / float(max(1, mh))))
                        bbox_norm = [round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)]
                        center_norm = [
                            round(float(xs.mean()) / float(max(1, mw)), 4),
                            round(float(ys.mean()) / float(max(1, mh)), 4),
                        ]
                    decoded_masks.append({
                        "width": int(mw),
                        "height": int(mh),
                        "pixel_count": pixel_count,
                        "area_frac": area_frac,
                        "bbox_norm": bbox_norm,
                        "center_norm": center_norm,
                        "overlay_data_url": _encode_mask_overlay_png(mask_bool),
                    })
                except Exception as exc:
                    decoded_masks.append({"error": str(exc)})
            entry["masks"] = decoded_masks

        out.append(entry)
    return out


_MOLMO3_SPECIAL_TOKEN_RE = re.compile(r"<\|[^|>]+\|>")


def _strip_molmo3_special_tokens(text: str) -> str:
    return _MOLMO3_SPECIAL_TOKEN_RE.sub("", str(text or "")).strip()


class Molmo3Engine:
    """Lazy-loading, hardware-agnostic runtime for `Imaginare/Molmo3-4B-bnb-4bit`."""

    def __init__(
        self,
        *,
        repo_id: str | None = None,
        models_dir: str | None = None,
        device: str | None = None,
        precision: str = "auto",
        max_crops: int = 0,
        vram_policy: str = "auto",
        before_load_hook: Callable[[str], None] | None = None,
        after_unload_hook: Callable[[str], None] | None = None,
    ) -> None:
        self.repo_id = (repo_id or os.environ.get("HORUS_MOLMO3_REPO") or MOLMO3_DEFAULT_REPO_ID).strip()
        self._models_dir = models_dir
        self._requested_device = device or os.environ.get("HORUS_MOLMO3_DEVICE") or None
        self._precision = (precision or os.environ.get("HORUS_MOLMO3_PRECISION") or "auto").strip().lower()
        env_crops = os.environ.get("HORUS_MOLMO3_MAX_CROPS", "").strip()
        self._configured_max_crops = int(env_crops) if env_crops.isdigit() else int(max_crops or 0)
        self._vram_policy = (vram_policy or os.environ.get("HORUS_MOLMO3_VRAM_POLICY") or "auto").strip().lower()
        self._before_load_hook = before_load_hook
        self._after_unload_hook = after_unload_hook

        self._lock = threading.RLock()
        self._model: Any = None
        self._processor: Any = None
        self._runtime_cache: dict[str, Any] | None = None
        self._loaded_from: str | None = None
        self._load_time_ms: int = 0
        self._last_latency_ms: int = 0
        self._last_error: str | None = None
        self._queries_count: int = 0

    @property
    def _runtime(self) -> dict[str, Any]:
        if self._runtime_cache is None:
            self._runtime_cache = recommend_runtime_config(
                self._requested_device,
                precision=self._precision,
                max_crops=self._configured_max_crops,
                vram_policy=self._vram_policy,
            )
        return self._runtime_cache

    @_runtime.setter
    def _runtime(self, value: dict[str, Any]) -> None:
        self._runtime_cache = value

    def configure(
        self,
        *,
        max_crops: int | None = None,
        vram_policy: str | None = None,
        precision: str | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            if max_crops is not None:
                self._configured_max_crops = max(0, min(24, int(max_crops)))
            if vram_policy is not None:
                self._vram_policy = str(vram_policy).strip().lower() or "auto"
            if precision is not None:
                self._precision = str(precision).strip().lower() or "auto"
            self._runtime = recommend_runtime_config(
                self._requested_device,
                precision=self._precision,
                max_crops=self._configured_max_crops,
                vram_policy=self._vram_policy,
            )
            if self._processor is not None:
                self._processor.max_crops = int(self._runtime["max_crops"])
            return dict(self._runtime)

    def is_loaded(self) -> bool:
        with self._lock:
            return self._model is not None and self._processor is not None

    def status(self) -> dict[str, Any]:
        with self._lock:
            ready_info = molmo3_readiness(self._models_dir)
            mem = memory_stats(self._runtime["device"]) if self._model is not None else memory_stats()
            return {
                "loaded": self._model is not None,
                "repo_id": self.repo_id,
                "loaded_from": self._loaded_from,
                "runtime": dict(self._runtime),
                "configured_max_crops": self._configured_max_crops,
                "configured_vram_policy": self._vram_policy,
                "load_time_ms": self._load_time_ms,
                "last_latency_ms": self._last_latency_ms,
                "last_error": self._last_error,
                "queries_count": self._queries_count,
                "vram": mem,
                "readiness": ready_info,
            }

    def _resolve_load_source(self) -> tuple[str, bool]:
        local_dir = resolve_molmo3_model_path(self._models_dir)
        has_cfg = (local_dir / "config.json").is_file()
        has_weights = (local_dir / "model.safetensors").is_file() or any(local_dir.glob("model-*.safetensors"))
        if has_cfg and has_weights:
            return str(local_dir), True
        return self.repo_id, False

    def load(self) -> dict[str, Any]:
        """Load `Imaginare/Molmo3-4B-bnb-4bit` with `attn_implementation='sdpa'`."""
        with self._lock:
            if self._model is not None and self._processor is not None:
                return self.status()

            self._runtime = recommend_runtime_config(
                self._requested_device,
                precision=self._precision,
                max_crops=self._configured_max_crops,
                vram_policy=self._vram_policy,
            )
            eff_policy = str(self._runtime["vram_policy"])
            if self._before_load_hook is not None:
                try:
                    self._before_load_hook(eff_policy)
                except Exception as exc:
                    logger.warning("Molmo3 before_load_hook failed: %s", exc)

            os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor

            source, local_only = self._resolve_load_source()
            dev_str = str(self._runtime["device"])
            kind = str(self._runtime["device_type"])
            eff_prec = str(self._runtime["precision"])
            max_crops = int(self._runtime["max_crops"])

            started = time.perf_counter()
            if kind == "cuda":
                reset_peak_memory(dev_str)

            try:
                processor = AutoProcessor.from_pretrained(
                    source,
                    trust_remote_code=True,
                    local_files_only=local_only,
                    max_crops=max_crops,
                )

                load_kwargs: dict[str, Any] = {
                    "trust_remote_code": True,
                    "local_files_only": local_only,
                    "attn_implementation": "sdpa",
                    "use_kernels": False,
                }
                if kind == "cuda":
                    load_kwargs["device_map"] = {"": dev_str}
                    if eff_prec == "fp16":
                        from transformers import BitsAndBytesConfig

                        load_kwargs["quantization_config"] = BitsAndBytesConfig(
                            load_in_4bit=True,
                            bnb_4bit_quant_type="nf4",
                            bnb_4bit_use_double_quant=True,
                            bnb_4bit_compute_dtype=torch.float16,
                            llm_int8_skip_modules=["model.vit", "model.subpatch_pos_embed"],
                        )
                        load_kwargs["dtype"] = torch.float16
                else:
                    load_kwargs["device_map"] = {"": "cpu"}

                model = AutoModelForImageTextToText.from_pretrained(source, **load_kwargs).eval()
                _patch_molmo3_cache_compat(model)

                # On GPUs explicitly configured for fp16, ensure skipped bf16 modules match fp16.
                if kind == "cuda" and eff_prec == "fp16":
                    for mod in model.modules():
                        for p in mod.parameters(recurse=False):
                            if p.dtype == torch.bfloat16:
                                p.data = p.data.to(torch.float16)
                        for b_name, buf in list(mod.named_buffers(recurse=False)):
                            if buf is not None and buf.dtype == torch.bfloat16:
                                mod.register_buffer(b_name, buf.to(torch.float16))

                self._processor = processor
                self._model = model
                self._loaded_from = source
                self._load_time_ms = int(round((time.perf_counter() - started) * 1000.0))
                self._last_error = None
                logger.info(
                    "Molmo3 loaded from %s on %s (precision=%s, max_crops=%d, policy=%s) in %d ms",
                    source,
                    dev_str,
                    eff_prec,
                    max_crops,
                    eff_policy,
                    self._load_time_ms,
                )
                return self.status()
            except Exception as exc:
                self._model = None
                self._processor = None
                self._last_error = f"{type(exc).__name__}: {exc}"
                if is_oom_error(exc):
                    release_accelerator_memory(dev_str)
                raise

    def unload(self) -> dict[str, Any]:
        """Release Molmo3 model and processor from memory/VRAM."""
        with self._lock:
            dev_str = str(self._runtime["device"])
            eff_policy = str(self._runtime["vram_policy"])
            self._model = None
            self._processor = None
            self._loaded_from = None
            release_accelerator_memory(dev_str)
            if self._after_unload_hook is not None:
                try:
                    self._after_unload_hook(eff_policy)
                except Exception as exc:
                    logger.warning("Molmo3 after_unload_hook failed: %s", exc)
            return self.status()

    def _to_pil_rgb(self, image_input: Any) -> Any:
        from PIL import Image

        if isinstance(image_input, Image.Image):
            return image_input.convert("RGB")
        if isinstance(image_input, (bytes, bytearray)):
            arr = np.frombuffer(image_input, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError("Invalid image bytes")
            return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if isinstance(image_input, np.ndarray):
            if image_input.ndim != 3 or image_input.shape[2] < 3:
                raise ValueError(f"Expected HxWx3 image array, got {image_input.shape}")
            rgb = cv2.cvtColor(image_input[:, :, :3], cv2.COLOR_BGR2RGB)
            return Image.fromarray(rgb)
        if isinstance(image_input, str):
            return Image.open(image_input).convert("RGB")
        raise TypeError(f"Unsupported image input type: {type(image_input).__name__}")

    def query_image(
        self,
        image_input: Any,
        prompt: str,
        *,
        max_new_tokens: int = 512,
        max_crops: int | None = None,
        input_points: Sequence[Sequence[float]] | None = None,
        intrinsics: Any = None,
        frame_id: int | None = None,
    ) -> dict[str, Any]:
        """Run Molmo3 inference + full grounding decode on a single image."""
        with self._lock:
            if not self.is_loaded():
                self.load()
            assert self._model is not None and self._processor is not None

            pil_img = self._to_pil_rgb(image_input)
            width, height = pil_img.size

            prev_crops = getattr(self._processor, "max_crops", int(self._runtime["max_crops"]))
            eff_crops = int(max_crops) if max_crops and max_crops > 0 else int(self._runtime["max_crops"])
            eff_crops = max(1, min(24, eff_crops))
            self._processor.max_crops = eff_crops

            dev_str = str(self._runtime["device"])
            kind = str(self._runtime["device_type"])
            if kind == "cuda":
                reset_peak_memory(dev_str)

            started = time.perf_counter()
            try:
                import torch

                if input_points:
                    coords = [
                        {"mm_ix": 0, "x_norm": float(pt[0]), "y_norm": float(pt[1])}
                        for pt in input_points
                        if len(pt) >= 2
                    ]
                    tag, grounding = self._processor.encode_document(
                        {"type": "points", "coordinates": coords},
                        images=[pil_img],
                    )
                    full_prompt = f"{prompt.strip()} {tag}".strip()
                    messages = [
                        {
                            "role": "user",
                            "content": [{"type": "image"}, {"type": "text", "text": full_prompt}],
                            "grounding": grounding,
                        }
                    ]
                else:
                    messages = [
                        {
                            "role": "user",
                            "content": [{"type": "image"}, {"type": "text", "text": str(prompt).strip()}],
                        }
                    ]

                inputs = self._processor.apply_chat_template(
                    messages,
                    images=[pil_img],
                    tokenize=True,
                    return_tensors="pt",
                )
                inputs = inputs.to(dev_str)

                with torch.inference_mode():
                    out = self._model.generate(
                        **inputs,
                        max_new_tokens=max(16, min(2048, int(max_new_tokens))),
                        do_sample=False,
                        use_cache=True,
                        return_dict_in_generate=True,
                    )

                prompt_len = int(inputs["input_ids"].shape[1])
                gen_ids = out.sequences[0, prompt_len:]
                grounding_out = out.grounding[0] if getattr(out, "grounding", None) else None
                decoded = self._processor.decode(
                    gen_ids,
                    grounding_out,
                    images=[pil_img],
                    intrinsics=intrinsics,
                )
                latency_ms = int(round((time.perf_counter() - started) * 1000.0))
                self._last_latency_ms = latency_ms
                self._queries_count += 1
                self._last_error = None

                elements = _normalize_decoded_elements(
                    decoded,
                    processor=self._processor,
                    width=width,
                    height=height,
                )
                return {
                    "ok": True,
                    "mode": "image",
                    "prompt": str(prompt).strip(),
                    "text": str(decoded.get("text") or ""),
                    "elements": elements,
                    "frame_id": frame_id,
                    "width": int(width),
                    "height": int(height),
                    "max_crops": eff_crops,
                    "latency_ms": latency_ms,
                    "vram": memory_stats(dev_str),
                    "runtime": dict(self._runtime),
                }
            except Exception as exc:
                self._last_error = f"{type(exc).__name__}: {exc}"
                if is_oom_error(exc):
                    release_accelerator_memory(dev_str)
                raise
            finally:
                self._processor.max_crops = prev_crops

    def query_video(
        self,
        video_source: str | Mapping[str, Any],
        prompt: str,
        *,
        fps: float = 2.0,
        max_frames: int = 8,
        max_new_tokens: int = 512,
    ) -> dict[str, Any]:
        """Run Molmo3 inference + video grounding decode on a clip dict or video file path."""
        with self._lock:
            if not self.is_loaded():
                self.load()
            assert self._model is not None and self._processor is not None

            eff_fps = max(0.25, min(4.0, float(fps)))
            rt_max_vid = int(self._runtime.get("max_video_frames") or 16)
            eff_max_frames = max(2, min(rt_max_vid, int(max_frames)))
            prev_fps = getattr(self._processor, "max_fps", 2.0)
            prev_frames = getattr(self._processor, "max_frames", 128)

            dev_str = str(self._runtime["device"])
            kind = str(self._runtime["device_type"])
            if kind == "cuda":
                reset_peak_memory(dev_str)

            started = time.perf_counter()
            try:
                import torch

                if isinstance(video_source, str):
                    self._processor.max_fps = eff_fps
                    self._processor.max_frames = eff_max_frames
                    video_dict = self._processor.load_video(video_source)
                    clip_meta = {
                        "frame_ids": [],
                        "requested_fps": eff_fps,
                        "effective_fps": eff_fps,
                        "duration_s": round(float(video_dict["timestamps"][-1]), 2)
                        if len(video_dict.get("timestamps", [])) > 0
                        else 0.0,
                    }
                else:
                    frames_arr = np.asarray(video_source["frames"], dtype=np.uint8)
                    ts_arr = np.asarray(video_source["timestamps"], dtype=np.float64)
                    if frames_arr.shape[0] > eff_max_frames:
                        idxs = np.linspace(0, frames_arr.shape[0] - 1, eff_max_frames, dtype=int)
                        frames_arr = frames_arr[idxs]
                        ts_arr = ts_arr[idxs]
                    video_dict = {"frames": frames_arr, "timestamps": ts_arr}
                    clip_meta = {
                        "frame_ids": list(video_source.get("frame_ids") or []),
                        "requested_fps": float(video_source.get("requested_fps", eff_fps)),
                        "effective_fps": float(video_source.get("effective_fps", eff_fps)),
                        "duration_s": float(
                            video_source.get("duration_s", float(ts_arr[-1]) if ts_arr.size else 0.0)
                        ),
                    }

                frames_arr = np.asarray(video_dict["frames"])
                t_count, height, width = int(frames_arr.shape[0]), int(frames_arr.shape[1]), int(frames_arr.shape[2])
                messages = [
                    {
                        "role": "user",
                        "content": [{"type": "video"}, {"type": "text", "text": str(prompt).strip()}],
                    }
                ]
                inputs = self._processor.apply_chat_template(
                    messages,
                    videos=[video_dict],
                    tokenize=True,
                    return_tensors="pt",
                )
                inputs = inputs.to(dev_str)

                with torch.inference_mode():
                    out = self._model.generate(
                        **inputs,
                        max_new_tokens=max(16, min(2048, int(max_new_tokens))),
                        do_sample=False,
                        use_cache=True,
                        return_dict_in_generate=True,
                    )

                prompt_len = int(inputs["input_ids"].shape[1])
                gen_ids = out.sequences[0, prompt_len:]
                grounding_out = out.grounding[0] if getattr(out, "grounding", None) else None
                decoded = self._processor.decode(
                    gen_ids,
                    grounding_out,
                    video=video_dict,
                )
                latency_ms = int(round((time.perf_counter() - started) * 1000.0))
                self._last_latency_ms = latency_ms
                self._queries_count += 1
                self._last_error = None

                elements = _normalize_decoded_elements(
                    decoded,
                    processor=self._processor,
                    width=width,
                    height=height,
                )
                return {
                    "ok": True,
                    "mode": "video",
                    "prompt": str(prompt).strip(),
                    "text": str(decoded.get("text") or ""),
                    "elements": elements,
                    "frame_count": t_count,
                    "width": width,
                    "height": height,
                    "timestamps": [round(float(t), 3) for t in np.asarray(video_dict["timestamps"]).tolist()],
                    **clip_meta,
                    "latency_ms": latency_ms,
                    "vram": memory_stats(dev_str),
                    "runtime": dict(self._runtime),
                }
            except Exception as exc:
                self._last_error = f"{type(exc).__name__}: {exc}"
                if is_oom_error(exc):
                    release_accelerator_memory(dev_str)
                raise
            finally:
                self._processor.max_fps = prev_fps
                self._processor.max_frames = prev_frames

    def chat_turn(
        self,
        messages: Sequence[Mapping[str, Any]],
        *,
        system_prompt: str = "",
        images: Sequence[Any] | None = None,
        video: Mapping[str, Any] | None = None,
        max_new_tokens: int = 512,
        max_crops: int | None = None,
        frame_id: int | None = None,
    ) -> dict[str, Any]:
        """Run a multi-turn agentic chat turn with optional live video or image context.

        Molmo3Processor requires strictly alternating `user` / `assistant` turns starting
        with `user` (no `system` role). We normalize the incoming conversation, fold
        `system_prompt` into the first user message, and attach the current `video` or
        `images` to the final user turn so only the newest visual context uses vision tokens.
        """
        with self._lock:
            if not self.is_loaded():
                self.load()
            assert self._model is not None and self._processor is not None

            # Normalize into alternating user/assistant turns.
            norm_msgs: list[dict[str, str]] = []
            sys_prefix = str(system_prompt or "").strip()
            for raw in messages:
                role = str(raw.get("role") or "user").strip().lower()
                text = _strip_molmo3_special_tokens(str(raw.get("content") or raw.get("text") or ""))
                if role == "system":
                    sys_prefix = (sys_prefix + "\n\n" + text).strip() if sys_prefix else text
                    continue
                if role not in {"user", "assistant"}:
                    role = "user"
                if not text:
                    continue
                if not norm_msgs:
                    if role == "assistant":
                        norm_msgs.append({"role": "user", "content": "Mission start."})
                    norm_msgs.append({"role": role, "content": text})
                elif norm_msgs[-1]["role"] == role:
                    norm_msgs[-1]["content"] = (norm_msgs[-1]["content"] + "\n\n" + text).strip()
                else:
                    norm_msgs.append({"role": role, "content": text})

            if not norm_msgs:
                norm_msgs = [{"role": "user", "content": "Inspect the current view and report."}]
            elif norm_msgs[-1]["role"] != "user":
                norm_msgs.append({"role": "user", "content": "Continue."})

            if sys_prefix:
                norm_msgs[0]["content"] = f"{sys_prefix}\n\n{norm_msgs[0]['content']}"

            pil_images = [self._to_pil_rgb(img) for img in (images or [])]
            video_dict: dict[str, Any] | None = None
            width, height = 0, 0
            frame_count = 0
            clip_meta: dict[str, Any] = {}
            if video is not None:
                frames_arr = np.asarray(video["frames"], dtype=np.uint8)
                ts_arr = np.asarray(video["timestamps"], dtype=np.float64)
                rt_max_vid = int(self._runtime.get("max_video_frames") or 16)
                if frames_arr.shape[0] > rt_max_vid:
                    idxs = np.linspace(0, frames_arr.shape[0] - 1, rt_max_vid, dtype=int)
                    frames_arr = frames_arr[idxs]
                    ts_arr = ts_arr[idxs]
                video_dict = {"frames": frames_arr, "timestamps": ts_arr}
                frame_count, height, width = (
                    int(frames_arr.shape[0]),
                    int(frames_arr.shape[1]),
                    int(frames_arr.shape[2]),
                )
                clip_meta = {
                    "frame_ids": list(video.get("frame_ids") or []),
                    "requested_fps": float(video.get("requested_fps", 2.0)),
                    "effective_fps": float(video.get("effective_fps", 2.0)),
                    "duration_s": float(
                        video.get("duration_s", float(ts_arr[-1]) if ts_arr.size else 0.0)
                    ),
                }
            elif pil_images:
                width, height = pil_images[-1].size

            formatted: list[dict[str, Any]] = []
            for idx, m in enumerate(norm_msgs):
                if idx == len(norm_msgs) - 1:
                    content_items: list[dict[str, Any]] = []
                    if video_dict is not None:
                        content_items.append({"type": "video"})
                    for _ in pil_images:
                        content_items.append({"type": "image"})
                    content_items.append({"type": "text", "text": m["content"]})
                    formatted.append({"role": "user", "content": content_items})
                else:
                    formatted.append({"role": m["role"], "content": m["content"]})

            prev_crops = getattr(self._processor, "max_crops", int(self._runtime["max_crops"]))
            eff_crops = int(max_crops) if max_crops and max_crops > 0 else int(self._runtime["max_crops"])
            eff_crops = max(1, min(24, eff_crops))
            self._processor.max_crops = eff_crops

            dev_str = str(self._runtime["device"])
            kind = str(self._runtime["device_type"])
            if kind == "cuda":
                try:
                    import torch

                    torch.cuda.empty_cache()
                except Exception:
                    pass
                reset_peak_memory(dev_str)

            started = time.perf_counter()

            def _run_once(cur_formatted: list[dict[str, Any]], cur_images: list[Any], cur_video: dict[str, Any] | None):
                import torch

                inputs = self._processor.apply_chat_template(
                    cur_formatted,
                    images=cur_images or None,
                    videos=[cur_video] if cur_video is not None else None,
                    tokenize=True,
                    return_tensors="pt",
                )
                inputs = inputs.to(dev_str)

                with torch.inference_mode():
                    out = self._model.generate(
                        **inputs,
                        max_new_tokens=max(16, min(2048, int(max_new_tokens))),
                        do_sample=False,
                        use_cache=True,
                        return_dict_in_generate=True,
                    )

                prompt_len = int(inputs["input_ids"].shape[1])
                gen_ids = out.sequences[0, prompt_len:]
                grounding_out = out.grounding[0] if getattr(out, "grounding", None) else None
                return self._processor.decode(
                    gen_ids,
                    grounding_out,
                    images=cur_images or None,
                    video=cur_video,
                )

            try:
                try:
                    decoded = _run_once(formatted, pil_images, video_dict)
                except Exception as exc:
                    if is_oom_error(exc) and video_dict is not None:
                        logger.warning("Molmo3 chat_turn hit OOM in video mode; retrying on latest single frame.")
                        release_accelerator_memory(dev_str)
                        from PIL import Image

                        last_rgb = np.asarray(video_dict["frames"][-1], dtype=np.uint8)
                        pil_images = [Image.fromarray(last_rgb)]
                        width, height = pil_images[-1].size
                        frame_count = 1
                        video_dict = None
                        clip_meta = {}
                        formatted[-1] = {
                            "role": "user",
                            "content": [{"type": "image"}, {"type": "text", "text": norm_msgs[-1]["content"]}],
                        }
                        decoded = _run_once(formatted, pil_images, None)
                    else:
                        raise
                latency_ms = int(round((time.perf_counter() - started) * 1000.0))
                self._last_latency_ms = latency_ms
                self._queries_count += 1
                self._last_error = None

                elements = _normalize_decoded_elements(
                    decoded,
                    processor=self._processor,
                    width=width,
                    height=height,
                )
                mode_label = "video" if video_dict is not None else ("image" if pil_images else "text")
                return {
                    "ok": True,
                    "mode": mode_label,
                    "text": _strip_molmo3_special_tokens(str(decoded.get("text") or "")),
                    "elements": elements,
                    "frame_id": frame_id,
                    "width": int(width),
                    "height": int(height),
                    "frame_count": frame_count,
                    "max_crops": eff_crops,
                    **clip_meta,
                    "latency_ms": latency_ms,
                    "vram": memory_stats(dev_str),
                    "runtime": dict(self._runtime),
                }
            except Exception as exc:
                self._last_error = f"{type(exc).__name__}: {exc}"
                if is_oom_error(exc):
                    release_accelerator_memory(dev_str)
                raise
            finally:
                self._processor.max_crops = prev_crops
                if kind == "cuda":
                    try:
                        import torch

                        torch.cuda.empty_cache()
                    except Exception:
                        pass
