"""Depth Anything 3 Metric Large backend and metric-depth conversion helpers.

The model predicts canonical depth plus a sky mask. Canonical depth assumes a
virtual focal length of 300 px, so HORUS converts it to metres as
``raw * focal_px / 300`` where ``focal_px`` is the camera focal length at the
DA3 processing resolution (derived from the configured horizontal FOV and the
canonical map width), marks sky pixels as ``inf``, and resizes the metric map
back to the source frame without creating NaN borders. Device, precision,
autocast, and cache cleanup come from :mod:`horus.accelerator`.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
import importlib.metadata
import importlib.util
import io
import logging
import math
import os
from pathlib import Path
from typing import Any
import warnings

import cv2
import numpy as np

from horus.accelerator import (
    autocast_context,
    device_type,
    dtype_name,
    is_oom_error,
    release_accelerator_memory,
    select_device,
    select_dtype,
)
from horus.autonomy.models import resolve_autonomy_models_dir

logger = logging.getLogger(__name__)

DEPTH_MODEL_ID = "depth-anything/DA3METRIC-LARGE"
DEPTH_MODEL_DIRNAME = "da3metric-large"
DEPTH_MODEL_REPO_ID = DEPTH_MODEL_ID
DEPTH_MODEL_LABEL = "Depth Anything 3 Metric Large"
# DA3 was trained at 504. That is the default because lower resolutions look soft
# after the map is resized back to the source frame. Depth is demand-driven and
# throttled while a target is locked, so idle cost is zero. Lower the Studio
# "Depth Resolution" setting (or HORUS_DEPTH_PROCESS_RES) on slower GPUs.
DA3_NATIVE_PROCESS_RES = 504
DA3_PROCESS_RES = 504
DA3_METRIC_SCALE = 300.0
DA3_SKY_THRESHOLD = 0.5
DA3_MIN_DEPTH_M = 0.5
DA3_MAX_DEPTH_M = 20.0

# Modules imported by ``depth_anything_3.api`` at import time. Checking specs is
# enough for readiness and avoids importing the package (and its startup warnings)
# on every Studio launch.
DEPTH_RUNTIME_MODULES: tuple[str, ...] = (
    "depth_anything_3",
    "depth_anything_3.api",
    "omegaconf",
    "einops",
    "addict",
    "evo",
    "imageio",
    "trimesh",
    "moviepy",
    "pycolmap",
    "plyfile",
    "matplotlib",
    "tqdm",
)


@contextlib.contextmanager
def _quiet_depth_import():
    """Silence DA3's import-time deprecation and optional-gsplat notices."""
    with (
        warnings.catch_warnings(),
        contextlib.redirect_stdout(io.StringIO()),
        contextlib.redirect_stderr(io.StringIO()),
    ):
        warnings.simplefilter("ignore")
        yield


# Backwards-compatible names used by the autonomy package and existing callers.
select_torch_device = select_device
select_torch_dtype = select_dtype


@dataclass(slots=True)
class DepthPrediction:
    """One metric depth result at source-frame resolution."""

    depth_m: np.ndarray
    is_metric: bool = True
    model_id: str = DEPTH_MODEL_ID
    max_depth_m: float = DA3_MAX_DEPTH_M


def resolve_depth_process_res(value: int | str | None = None) -> int:
    """Resolve the DA3 processing resolution, clamped to a usable range.

    ``HORUS_DEPTH_PROCESS_RES`` overrides the default. Higher values improve small
    detail; lower values run faster. 504 is DA3's native training resolution.
    """
    raw: int | str | None = value
    if raw is None:
        raw = os.environ.get("HORUS_DEPTH_PROCESS_RES")
    if raw is None or raw == "":
        return DA3_PROCESS_RES
    try:
        res = int(raw)
    except (TypeError, ValueError):
        return DA3_PROCESS_RES
    return max(112, min(DA3_NATIVE_PROCESS_RES, res))


def resolve_depth_model_path(models_dir: Path | str | None = None) -> Path:
    """Resolve ``./models/da3metric-large`` (or the configured models directory)."""
    return resolve_autonomy_models_dir(models_dir) / DEPTH_MODEL_DIRNAME


def depth_model_files_ready(path: Path | str | None = None) -> bool:
    """Return True when a local Hugging Face snapshot has both config and weights."""
    model_dir = Path(path) if path is not None else resolve_depth_model_path()
    return (model_dir / "config.json").is_file() and (model_dir / "model.safetensors").is_file()


def check_depth_available() -> tuple[bool, str]:
    """Verify that the DA3 package and the modules its API imports are installed."""
    missing: list[str] = []
    for module in DEPTH_RUNTIME_MODULES:
        try:
            spec = importlib.util.find_spec(module)
        except Exception as exc:
            return False, f"depth-anything-3 unavailable ({type(exc).__name__}: {exc})"
        if spec is None:
            missing.append(module)
    if missing:
        if "depth_anything_3" in missing:
            return (
                False,
                "depth-anything-3 unavailable "
                "(ModuleNotFoundError: No module named 'depth_anything_3')",
            )
        return (
            False,
            f"depth-anything-3 unavailable (missing runtime modules: {', '.join(missing)})",
        )
    try:
        version = importlib.metadata.version("depth-anything-3")
    except Exception:
        version = "unknown"
    return True, f"depth-anything-3 {version} ready"


def device_dtype_label(device: Any, dtype: Any) -> str:
    """Human-readable device and precision label for readiness and logs."""
    return f"{device} ({dtype_name(dtype)})"


def _log_optional_accelerators() -> None:
    """Mention optional acceleration packages without failing when they are absent."""
    try:
        import importlib.util

        if importlib.util.find_spec("xformers") is None:
            logger.info(
                "xformers is not installed; Depth Anything 3 uses native PyTorch attention."
            )
    except Exception:
        pass


def load_depth_model_offline(
    path: Path | str,
    *,
    device: Any,
    dtype: Any,
) -> Any:
    """Load a local DA3METRIC-LARGE snapshot with ``DepthAnything3.from_pretrained``."""
    import torch

    with _quiet_depth_import():
        from depth_anything_3.api import DepthAnything3

    model_dir = Path(path)
    if not depth_model_files_ready(model_dir):
        raise FileNotFoundError(
            f"Depth Anything 3 weights are missing in {model_dir}; run `horus setup`."
        )
    _log_optional_accelerators()
    try:
        model = DepthAnything3.from_pretrained(str(model_dir), local_files_only=True)
    except TypeError:
        # Older PyTorchModelHubMixin versions do not accept local_files_only.
        model = DepthAnything3.from_pretrained(str(model_dir))
    try:
        # DA3's depth head explicitly disables autocast and expects float32 weights;
        # casting the whole model to bfloat16/float16 makes that head fail on float32
        # feature maps. Keep the weights in float32 and let the backbone use autocast.
        model = model.to(device=device)
        model.eval()
    except Exception as exc:
        if is_oom_error(exc):
            logger.error(
                "Depth Anything 3 could not fit on %s; releasing the accelerator cache.",
                device_type(device),
            )
            release_accelerator_memory(device)
        raise
    return model


def focal_px_from_hfov(hfov_deg: float, width: int) -> float:
    """Pinhole focal length in pixels for a horizontal FOV at image width ``width``."""
    safe_hfov = max(1.0, min(179.0, float(hfov_deg)))
    safe_width = max(1.0, float(width))
    return float(0.5 * safe_width / math.tan(math.radians(safe_hfov) / 2.0))


def canonical_to_metric_depth(canonical_depth: np.ndarray, hfov_deg: float) -> np.ndarray:
    """Convert DA3 canonical depth to metres with ``focal_px / 300.0``.

    ``focal_px`` is taken at the canonical (DA3-processed) image width, matching
    upstream ``apply_metric_scaling``: the network output lives at processing
    resolution, so the 300 px canonical focal must be compared against the
    focal length of the camera as seen at that same resolution.
    """
    canonical = np.asarray(canonical_depth, dtype=np.float32)
    if canonical.ndim != 2 or canonical.size == 0:
        raise ValueError("canonical depth must be a non-empty HxW array")
    focal_px = focal_px_from_hfov(hfov_deg, canonical.shape[1])
    return (canonical * (focal_px / DA3_METRIC_SCALE)).astype(np.float32)


def _to_numpy(value: Any) -> Any:
    """Move a torch tensor to CPU once; pass NumPy arrays through unchanged."""
    if value is None:
        return None
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        tensor = value.detach()
        # NumPy has no bfloat16 dtype; float16 and bool convert directly.
        if str(getattr(tensor, "dtype", "")) == "torch.bfloat16":
            tensor = tensor.float()
        return tensor.cpu().numpy()
    return value


def sky_mask_from_prediction(sky: Any) -> np.ndarray | None:
    """Normalize a DA3 sky prediction to a boolean HxW mask."""
    if sky is None:
        return None
    arr = np.asarray(_to_numpy(sky))
    if arr.ndim == 3:
        arr = arr[0]
    if arr.ndim != 2 or arr.size == 0:
        return None
    if arr.dtype == np.bool_:
        return arr.astype(bool, copy=False)
    return arr >= DA3_SKY_THRESHOLD


def resize_metric_depth(
    depth_m: np.ndarray,
    sky: np.ndarray | None,
    size: tuple[int, int],
) -> np.ndarray:
    """Resize metric depth to ``(width, height)`` without NaN halos around ``inf`` sky."""
    depth = np.asarray(depth_m, dtype=np.float32)
    if depth.ndim != 2 or depth.size == 0:
        raise ValueError("depth_m must be a non-empty HxW array")
    dst_w, dst_h = max(1, int(size[0])), max(1, int(size[1]))
    finite = np.isfinite(depth) & (depth > 0.0)
    if np.any(finite):
        fill = float(np.max(depth[finite]))
    else:
        fill = 1.0
    safe = np.where(finite, depth, fill).astype(np.float32)
    resized = cv2.resize(safe, (dst_w, dst_h), interpolation=cv2.INTER_LINEAR)
    resized = np.nan_to_num(resized, nan=0.0, posinf=0.0, neginf=0.0)
    resized = np.maximum(resized, 0.0).astype(np.float32)
    if sky is not None:
        sky_arr = np.asarray(_to_numpy(sky), dtype=bool)
        if sky_arr.ndim == 3:
            sky_arr = sky_arr[0]
        if sky_arr.ndim == 2 and sky_arr.size > 0:
            sky_resized = cv2.resize(
                sky_arr.astype(np.uint8),
                (dst_w, dst_h),
                interpolation=cv2.INTER_NEAREST,
            ) > 0
            resized[sky_resized] = np.inf
    return resized


def predict_depth_meters(
    model: Any,
    bgr_frame: np.ndarray,
    *,
    hfov_deg: float,
    device: Any,
    dtype: Any,
    process_res: int = DA3_PROCESS_RES,
) -> DepthPrediction:
    """Run one DA3 inference and return source-resolution metric depth in metres."""
    import torch

    if bgr_frame.ndim != 3 or bgr_frame.shape[2] != 3:
        raise ValueError("bgr_frame must be an HxWx3 BGR image")
    rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
    kind = device_type(device)
    with torch.inference_mode():
        try:
            with autocast_context(device, dtype):
                prediction = model.inference(
                    [rgb],
                    process_res=int(process_res),
                    process_res_method="upper_bound_resize",
                )
        except Exception as exc:
            if is_oom_error(exc):
                logger.error(
                    "Depth Anything 3 ran out of memory on %s; releasing the accelerator cache.",
                    kind,
                )
                release_accelerator_memory(device)
                raise
            if kind in {"cuda", "mps"} and dtype != torch.float32:
                logger.warning(
                    "Depth Anything 3 autocast failed on %s; retrying without autocast",
                    kind,
                    exc_info=True,
                )
                prediction = model.inference(
                    [rgb],
                    process_res=int(process_res),
                    process_res_method="upper_bound_resize",
                )
            else:
                raise

    canonical = np.asarray(_to_numpy(getattr(prediction, "depth")), dtype=np.float32)
    if canonical.ndim == 3:
        canonical = canonical[0]
    sky = sky_mask_from_prediction(getattr(prediction, "sky", None))
    depth_m = canonical_to_metric_depth(canonical, hfov_deg)
    if sky is not None:
        if sky.shape[:2] != depth_m.shape[:2]:
            sky = cv2.resize(
                sky.astype(np.uint8),
                (depth_m.shape[1], depth_m.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            ) > 0
        depth_m[sky] = np.inf
    source_h, source_w = bgr_frame.shape[:2]
    resized = resize_metric_depth(depth_m, sky, (source_w, source_h))
    return DepthPrediction(
        depth_m=resized,
        is_metric=True,
        model_id=DEPTH_MODEL_ID,
        max_depth_m=DA3_MAX_DEPTH_M,
    )
