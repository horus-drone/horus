"""Offline model resolution, accelerator inspection, and DAM4SAM / Depth Anything 3 readiness."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from horus.accelerator import (
    accelerator_info,
    cuda_mismatch_warning,
    describe_accelerator,
    memory_stats,
)
from horus.paths import default_assets_dir, detect_project_root

logger = logging.getLogger(__name__)
_READINESS_WARNINGS_LOGGED: set[str] = set()

DEFAULT_SAM2_SIZE = "sam2.1-hiera-small"
SAM2_MODEL_SPECS: dict[str, dict[str, str]] = {
    "sam2.1-hiera-tiny": {
        "repo_id": "facebook/sam2.1-hiera-tiny",
        "label": "SAM 2.1 Tiny (Fastest)",
    },
    "sam2.1-hiera-small": {
        "repo_id": "facebook/sam2.1-hiera-small",
        "label": "SAM 2.1 Small (Recommended)",
    },
    "sam2.1-hiera-base-plus": {
        "repo_id": "facebook/sam2.1-hiera-base-plus",
        "label": "SAM 2.1 Base+ (Highest Accuracy)",
    },
}


def normalize_sam2_size(sam2_size: str | None = None) -> str:
    raw = str(sam2_size or os.environ.get("HORUS_SAM2_SIZE") or DEFAULT_SAM2_SIZE).strip().lower()
    aliases = {
        "tiny": "sam2.1-hiera-tiny",
        "sam2.1-hiera-tiny": "sam2.1-hiera-tiny",
        "small": "sam2.1-hiera-small",
        "sam2.1-hiera-small": "sam2.1-hiera-small",
        "base": "sam2.1-hiera-base-plus",
        "base-plus": "sam2.1-hiera-base-plus",
        "base_plus": "sam2.1-hiera-base-plus",
        "sam2.1-hiera-base-plus": "sam2.1-hiera-base-plus",
    }
    return aliases.get(raw, DEFAULT_SAM2_SIZE)


def resolve_autonomy_models_dir(models_dir: Path | str | None = None) -> Path:
    """Resolve models directory (`HORUS_AUTONOMY_MODELS_DIR`, `./models/` in repo, or user cache dir)."""
    if models_dir is not None:
        return Path(models_dir).expanduser().resolve()
    env_override = (
        os.environ.get("HORUS_AUTONOMY_MODELS_DIR")
        or os.environ.get("HORUS_MODELS_DIR")
        or os.environ.get("HORUS_ROBOTICS_MODELS_DIR")
        or ""
    ).strip()
    if env_override:
        return Path(env_override).expanduser().resolve()
    root = detect_project_root(include_package_root=False)
    if root is not None:
        return (root / "models").resolve()
    cwd_models = Path.cwd() / "models"
    if cwd_models.is_dir():
        return cwd_models.resolve()
    return (default_assets_dir() / "models").resolve()


def resolve_sam2_model_path(
    sam2_size: str | None = None,
    models_dir: Path | str | None = None,
) -> Path:
    """Resolve local `./models/sam2.1-hiera-<size>/` directory (or `HORUS_SAM2_MODEL` override)."""
    env_override = os.environ.get("HORUS_SAM2_MODEL", "").strip()
    if env_override:
        candidate = Path(env_override).expanduser()
        if candidate.is_absolute():
            return candidate
        base = resolve_autonomy_models_dir(models_dir)
        return (base / candidate).resolve() if (base / candidate).exists() else candidate.resolve()
    size_key = normalize_sam2_size(sam2_size)
    return resolve_autonomy_models_dir(models_dir) / size_key


def check_sam2_available() -> tuple[bool, str]:
    """Verify `transformers.Sam2VideoModel` and `Sam2VideoProcessor` are importable."""
    try:
        import transformers
        from transformers import Sam2VideoModel, Sam2VideoProcessor  # noqa: F401

        return True, f"transformers {transformers.__version__} Sam2VideoModel ready"
    except Exception as exc:
        return False, f"Sam2VideoModel unavailable ({type(exc).__name__}: {exc}); install transformers>=4.56.0"


def cuda_vram_mb() -> dict[str, float]:
    """Return current and peak CUDA VRAM metrics in MiB (zeros when CUDA is unavailable)."""
    return memory_stats("cuda")


def check_autonomy_readiness(
    models_dir: Path | str | None = None,
    *,
    sam2_size: str | None = None,
    grounding_provider: str | None = None,
    local_mode: str | None = None,
    local_model_dir: str | None = None,
    local_base_url: str | None = None,
) -> dict[str, Any]:
    """Inspect the PyTorch accelerator, DAM4SAM (SAM 2.1), Depth Anything 3, and optional Local VLM."""
    from horus.autonomy.depth_models import (
        DEPTH_MODEL_ID,
        DEPTH_MODEL_LABEL,
        check_depth_available,
        depth_model_files_ready,
        resolve_depth_model_path,
    )

    base = resolve_autonomy_models_dir(models_dir)
    items: list[dict[str, Any]] = []
    warnings: list[str] = []

    # 1. PyTorch accelerator and precision (CUDA, MPS, or CPU).
    accelerator = accelerator_info()
    device_ok = "error" not in accelerator
    device_detail = describe_accelerator(accelerator)
    mismatch = cuda_mismatch_warning(accelerator)
    if mismatch:
        warnings.append(mismatch)
        device_detail = f"{device_detail} | WARNING: {mismatch}"
        if mismatch not in _READINESS_WARNINGS_LOGGED:
            _READINESS_WARNINGS_LOGGED.add(mismatch)
            logger.warning("%s", mismatch)
    if not device_ok:
        device_detail = f"PyTorch unavailable ({accelerator.get('error', 'unknown error')})"
    items.append({
        "id": "torch_device",
        "label": "PyTorch Device",
        "ok": device_ok,
        "detail": device_detail,
        "fix_hint": (
            "Run `horus setup` to install a CUDA-enabled PyTorch wheel, or update the NVIDIA driver."
            if mismatch
            else "Install PyTorch (CUDA, MPS, or CPU build) for Depth Anything 3."
        ),
    })

    # 2. DAM4SAM (SAM 2.1 Video Model in ./models/sam2.1-hiera-*/)
    eff_sam2_size = normalize_sam2_size(sam2_size)
    sam2_path = resolve_sam2_model_path(eff_sam2_size, base)
    sam2_api_ok, sam2_api_detail = check_sam2_available()
    sam2_files_ok = (sam2_path / "config.json").is_file() and (
        (sam2_path / "model.safetensors").is_file() or (sam2_path / "pytorch_model.bin").is_file()
    )
    items.append({
        "id": "sam2",
        "label": "DAM4SAM (SAM 2.1)",
        "ok": sam2_files_ok and sam2_api_ok,
        "detail": (
            f"{sam2_path.name} ({sam2_api_detail})"
            if sam2_files_ok and sam2_api_ok
            else (sam2_api_detail if not sam2_api_ok else f"Missing weights at {sam2_path}")
        ),
        "fix_hint": f"Run `horus setup --sam2-size {eff_sam2_size}` or place {eff_sam2_size} in {base}.",
    })

    # 3. Depth Anything 3 Metric Large weights and Python package.
    depth_path = resolve_depth_model_path(base)
    depth_files_ok = depth_model_files_ready(depth_path)
    depth_api_ok, depth_api_detail = check_depth_available()
    items.append({
        "id": "depth",
        "label": DEPTH_MODEL_LABEL,
        "ok": depth_files_ok and depth_api_ok,
        "detail": (
            f"{depth_path.name} ({depth_api_detail})"
            if depth_files_ok and depth_api_ok
            else (
                depth_api_detail
                if not depth_api_ok
                else f"Missing {DEPTH_MODEL_ID} weights at {depth_path}"
            )
        ),
        "fix_hint": (
            "Run `horus setup` to download "
            f"{DEPTH_MODEL_ID} into {depth_path} and install depth-anything-3."
        ),
    })

    # 4. Optional Local VLM checks when grounding_provider == "local"
    if str(grounding_provider or "").strip().lower() == "local":
        from horus.autonomy.local_models import discover_local_vlm_models, find_llama_server_binary

        lmode = (local_mode or "managed").strip().lower()
        if lmode == "external":
            url_ok = bool((local_base_url or "").strip())
            items.append({
                "id": "local_external",
                "label": "External Local Server",
                "ok": url_ok,
                "detail": (local_base_url or "").strip() if url_ok else "Server URL not configured",
                "fix_hint": "Set an OpenAI-compatible server URL (e.g. http://127.0.0.1:11434/v1).",
            })
        else:
            discovered = discover_local_vlm_models(base)
            chosen = next((m for m in discovered if m["folder"] == local_model_dir), None)
            if chosen is None and not (local_model_dir or "").strip() and discovered:
                chosen = discovered[0]
            model_ok = bool(chosen and chosen.get("ready"))
            if chosen is None:
                m_detail = f"No model found in {base / 'local_vlm'}"
            elif chosen.get("mmproj_missing"):
                m_detail = f"{chosen['folder']}: missing mmproj*.gguf"
            else:
                m_detail = f"{chosen['folder']}: {chosen['model_file']} + {chosen['mmproj_file']}"
            items.append({
                "id": "local_vlm_model",
                "label": "Local VLM Model + mmproj",
                "ok": model_ok,
                "detail": m_detail,
                "fix_hint": "Run `horus setup --local-vlm qwen3.5-4b` to install model + mmproj.",
            })

            llama_bin = find_llama_server_binary(base)
            items.append({
                "id": "llama_server",
                "label": "llama-server binary",
                "ok": llama_bin is not None,
                "detail": str(llama_bin) if llama_bin is not None else "Missing in ./models/bin/ or PATH",
                "fix_hint": "Run `horus setup --local-vlm qwen3.5-4b` or install llama.cpp.",
            })

    all_ok = all(item["ok"] for item in items)
    return {
        "ready": all_ok,
        "models_dir": str(base),
        "items": items,
        "warnings": warnings,
        "accelerator": accelerator,
    }


def check_autonomy_model_files(
    models_dir: Path | str | None = None,
    *,
    sam2_size: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Fast disk-only check for SAM 2.1 and Depth Anything 3 Metric Large weights."""
    from horus.autonomy.depth_models import (
        DEPTH_MODEL_ID,
        depth_model_files_ready,
        resolve_depth_model_path,
    )

    base = resolve_autonomy_models_dir(models_dir)
    eff_sam2_size = normalize_sam2_size(sam2_size)
    sam2_path = resolve_sam2_model_path(eff_sam2_size, base)
    sam2_ok = (sam2_path / "config.json").is_file() and (
        (sam2_path / "model.safetensors").is_file() or (sam2_path / "pytorch_model.bin").is_file()
    )
    depth_path = resolve_depth_model_path(base)
    depth_ok = depth_model_files_ready(depth_path)
    return {
        "sam2": {
            "available": sam2_ok,
            "path": str(sam2_path) if sam2_ok else None,
            "detail": f"{sam2_path.name} ({sam2_path})" if sam2_ok else f"Missing {eff_sam2_size} in {base}",
        },
        "depth": {
            "available": depth_ok,
            "path": str(depth_path) if depth_ok else None,
            "detail": (
                f"{depth_path.name} ({depth_path})"
                if depth_ok
                else f"Missing {DEPTH_MODEL_ID} in {base}"
            ),
        },
    }


def autonomy_models_ready(
    models_dir: Path | str | None = None,
    *,
    sam2_size: str | None = None,
) -> bool:
    """Return True when SAM 2.1 and Depth Anything 3 Metric Large are present on disk."""
    statuses = check_autonomy_model_files(models_dir, sam2_size=sam2_size)
    return all(bool(entry.get("available")) for entry in statuses.values())
