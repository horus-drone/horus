"""HORUS Autonomous Vision dual-system autonomous flight package."""

from __future__ import annotations

from horus.autonomy.depth_models import (
    DEPTH_MODEL_ID,
    DEPTH_MODEL_LABEL,
    check_depth_available,
    load_depth_model_offline,
    resolve_depth_model_path,
    select_torch_device,
    select_torch_dtype,
)
from horus.autonomy.models import (
    DEFAULT_SAM2_SIZE,
    SAM2_MODEL_SPECS,
    autonomy_models_ready,
    check_autonomy_model_files,
    check_autonomy_readiness,
    check_sam2_available,
    cuda_vram_mb,
    normalize_sam2_size,
    resolve_autonomy_models_dir,
    resolve_sam2_model_path,
)

__all__ = [
    "DEFAULT_SAM2_SIZE",
    "DEPTH_MODEL_ID",
    "DEPTH_MODEL_LABEL",
    "SAM2_MODEL_SPECS",
    "autonomy_models_ready",
    "check_autonomy_model_files",
    "check_autonomy_readiness",
    "check_depth_available",
    "check_sam2_available",
    "cuda_vram_mb",
    "load_depth_model_offline",
    "normalize_sam2_size",
    "resolve_autonomy_models_dir",
    "resolve_depth_model_path",
    "resolve_sam2_model_path",
    "select_torch_device",
    "select_torch_dtype",
]
