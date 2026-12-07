"""Offline model resolution, CUDA VRAM inspection, and DAM4SAM (SAM 2.1) / Depth readiness."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

from horus.paths import default_assets_dir, detect_project_root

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


def resolve_depth_model_path(
    environment: Literal["indoor", "outdoor"],
    models_dir: Path | str | None = None,
) -> Path | None:
    """Auto-detect Indoor or Outdoor Depth-Anything-V2-Metric-*-Small model inside `./models/`."""
    base = resolve_autonomy_models_dir(models_dir)
    if not base.is_dir():
        return None
    target_token = "indoor" if str(environment).strip().lower() == "indoor" else "outdoor"
    # Prefer HF directories containing config.json + model.safetensors.
    dirs = sorted(
        p for p in base.iterdir()
        if p.is_dir()
        and "depth-anything" in p.name.lower()
        and target_token in p.name.lower()
        and (p / "config.json").is_file()
    )
    if dirs:
        return dirs[0]
    # Fallback to any matching folder or standalone safetensors file.
    any_dirs = sorted(
        p for p in base.iterdir()
        if p.is_dir() and "depth-anything" in p.name.lower() and target_token in p.name.lower()
    )
    if any_dirs:
        return any_dirs[0]
    files = sorted(
        p for p in base.iterdir()
        if p.is_file()
        and "depth-anything" in p.name.lower()
        and target_token in p.name.lower()
        and p.suffix.lower() in {".safetensors", ".bin", ".pt"}
    )
    return files[0] if files else None


def check_sam2_available() -> tuple[bool, str]:
    """Verify `transformers.Sam2VideoModel` and `Sam2VideoProcessor` are importable."""
    try:
        import transformers
        from transformers import Sam2VideoModel, Sam2VideoProcessor  # noqa: F401

        return True, f"transformers {transformers.__version__} Sam2VideoModel ready"
    except Exception as exc:
        return False, f"Sam2VideoModel unavailable ({type(exc).__name__}: {exc}); install transformers>=4.56.0"


def build_depth_anything_config(environment: Literal["indoor", "outdoor"]):
    """Build exact offline DepthAnythingConfig for Metric Small (20m indoor / 80m outdoor)."""
    from transformers import DepthAnythingConfig, Dinov2Config

    max_depth = 20 if str(environment).strip().lower() == "indoor" else 80
    backbone_cfg = Dinov2Config(
        hidden_size=384,
        num_hidden_layers=12,
        num_attention_heads=6,
        mlp_ratio=4,
        image_size=518,
        patch_size=14,
        out_features=["stage3", "stage6", "stage9", "stage12"],
        reshape_hidden_states=False,
    )
    return DepthAnythingConfig(
        backbone_config=backbone_cfg,
        reassemble_hidden_size=384,
        reassemble_factors=[4, 2, 1, 0.5],
        neck_hidden_sizes=[48, 96, 192, 384],
        fusion_hidden_size=64,
        head_in_index=-1,
        head_hidden_size=32,
        depth_estimation_type="metric",
        max_depth=max_depth,
    )


def load_depth_model_offline(
    path: Path,
    environment: Literal["indoor", "outdoor"],
    device: str = "cuda:0",
    *,
    fp16: bool = True,
) -> tuple[Any, float]:
    """Load Depth Anything V2 Metric Small completely offline (`local_files_only=True`)."""
    import torch
    from transformers import DepthAnythingConfig, DepthAnythingForDepthEstimation

    max_depth = 20.0 if str(environment).strip().lower() == "indoor" else 80.0
    if path.is_dir() and (path / "config.json").is_file():
        import json as _json

        cfg_obj = None
        try:
            raw_cfg = _json.loads((path / "config.json").read_text(encoding="utf-8"))
            if isinstance(raw_cfg, dict):
                raw_md = raw_cfg.get("max_depth")
                if isinstance(raw_md, (int, float)) and raw_md > 0:
                    max_depth = float(raw_md)
                    raw_cfg["max_depth"] = int(round(max_depth))
                cfg_obj = DepthAnythingConfig.from_dict(raw_cfg)
        except Exception:
            cfg_obj = None
        fp_kwargs: dict[str, Any] = {"local_files_only": True}
        if cfg_obj is not None:
            fp_kwargs["config"] = cfg_obj
        model = DepthAnythingForDepthEstimation.from_pretrained(str(path), **fp_kwargs)
        cfg_max = getattr(model.config, "max_depth", None)
        if isinstance(cfg_max, (int, float)) and cfg_max > 0:
            max_depth = float(cfg_max)
    elif path.is_file() and path.suffix.lower() == ".safetensors":
        from safetensors.torch import load_file

        cfg = build_depth_anything_config(environment)
        model = DepthAnythingForDepthEstimation(cfg)
        sd = load_file(str(path))
        model.load_state_dict(sd, strict=True)
    else:
        raise FileNotFoundError(f"Unsupported or incomplete depth model path: {path}")

    model.eval()
    if fp16 and str(device).startswith("cuda"):
        model = model.to(device=device, dtype=torch.float16)
    else:
        model = model.to(device=device)
    return model, max_depth


def cuda_vram_mb(*, enabled: bool = True) -> dict[str, float]:
    """Return current and peak CUDA VRAM metrics in MiB (zeros when CUDA is unavailable)."""
    if not enabled:
        return {"allocated_mb": 0.0, "reserved_mb": 0.0, "peak_mb": 0.0, "total_mb": 0.0}
    try:
        import torch

        if not torch.cuda.is_available():
            return {"allocated_mb": 0.0, "reserved_mb": 0.0, "peak_mb": 0.0, "total_mb": 0.0}
        mib = 1024.0 * 1024.0
        total = torch.cuda.get_device_properties(0).total_memory / mib
        return {
            "allocated_mb": round(torch.cuda.memory_allocated(0) / mib, 1),
            "reserved_mb": round(torch.cuda.memory_reserved(0) / mib, 1),
            "peak_mb": round(torch.cuda.max_memory_allocated(0) / mib, 1),
            "total_mb": round(total, 1),
        }
    except Exception:
        return {"allocated_mb": 0.0, "reserved_mb": 0.0, "peak_mb": 0.0, "total_mb": 0.0}


def _cuda_readiness() -> dict[str, Any]:
    cuda_ok = False
    cuda_detail = "PyTorch CUDA unavailable"
    try:
        import torch

        cuda_ok = bool(torch.cuda.is_available())
        if cuda_ok:
            name = torch.cuda.get_device_name(0)
            total_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            cuda_detail = f"{name} ({total_gb:.1f} GB VRAM)"
    except Exception as exc:
        cuda_detail = f"PyTorch unavailable ({type(exc).__name__})"
    return {
        "id": "cuda",
        "label": "CUDA GPU",
        "ok": cuda_ok,
        "detail": cuda_detail,
        "fix_hint": "Install CUDA-enabled PyTorch and NVIDIA drivers.",
    }


def _depth_readiness(base: Path) -> list[dict[str, Any]]:
    items = []
    for env_name, label in (("indoor", "Indoor depth model"), ("outdoor", "Outdoor depth model")):
        dpath = resolve_depth_model_path(env_name, base)  # type: ignore[arg-type]
        d_ok = dpath is not None and dpath.exists()
        items.append({
            "id": f"depth_{env_name}",
            "label": label,
            "ok": d_ok,
            "detail": dpath.name if d_ok and dpath is not None else f"Missing in {base}",
            "fix_hint": f"Run `horus setup` or place Depth-Anything-V2-Metric-{env_name.capitalize()}-Small-hf in {base}",
        })
    return items


def _oracle_depth_ready(depth_items: list[dict[str, Any]]) -> bool:
    if not all(item["ok"] for item in depth_items) or not _cuda_readiness()["ok"]:
        return False
    try:
        from transformers import DepthAnythingConfig, DepthAnythingForDepthEstimation  # noqa: F401
    except Exception:
        return False
    return True


def check_autonomy_readiness(
    models_dir: Path | str | None = None,
    *,
    sam2_size: str | None = None,
    grounding_provider: str | None = None,
    local_mode: str | None = None,
    local_model_dir: str | None = None,
    local_base_url: str | None = None,
    oracle: bool = False,
) -> dict[str, Any]:
    """Check tracking and spotter requirements. Depth is optional with GTA game truth."""
    base = resolve_autonomy_models_dir(models_dir)
    depth_items = _depth_readiness(base)
    items = [
        {"id": "oracle", "label": "Game truth (GTA)", "ok": True, "detail": "Uses GTA's visible objects"}
    ] if oracle else [_cuda_readiness(), _sam2_readiness(base, sam2_size), *depth_items]

    # Optional Local VLM checks when grounding_provider == "local"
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

    return {
        "ready": all(item["ok"] for item in items),
        "models_dir": str(base),
        "items": items,
        **({"depth_ready": _oracle_depth_ready(depth_items)} if oracle else {}),
    }


def _sam2_readiness(base: Path, sam2_size: str | None) -> dict[str, Any]:
    eff_sam2_size = normalize_sam2_size(sam2_size)
    sam2_path = resolve_sam2_model_path(eff_sam2_size, base)
    sam2_api_ok, sam2_api_detail = check_sam2_available()
    sam2_files_ok = (sam2_path / "config.json").is_file() and (
        (sam2_path / "model.safetensors").is_file() or (sam2_path / "pytorch_model.bin").is_file()
    )
    return {
        "id": "sam2",
        "label": "DAM4SAM (SAM 2.1)",
        "ok": sam2_files_ok and sam2_api_ok,
        "detail": (
            f"{sam2_path.name} ({sam2_api_detail})"
            if sam2_files_ok and sam2_api_ok
            else (sam2_api_detail if not sam2_api_ok else f"Missing weights at {sam2_path}")
        ),
        "fix_hint": f"Run `horus setup --sam2-size {eff_sam2_size}` or place {eff_sam2_size} in {base}.",
    }


def check_autonomy_model_files(
    models_dir: Path | str | None = None,
    *,
    sam2_size: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Fast disk-only check for SAM 2.1 and Depth Anything V2 Metric Indoor/Outdoor Small weights."""
    base = resolve_autonomy_models_dir(models_dir)
    eff_sam2_size = normalize_sam2_size(sam2_size)
    sam2_path = resolve_sam2_model_path(eff_sam2_size, base)
    sam2_ok = (sam2_path / "config.json").is_file() and (
        (sam2_path / "model.safetensors").is_file() or (sam2_path / "pytorch_model.bin").is_file()
    )
    statuses: dict[str, dict[str, Any]] = {
        "sam2": {
            "available": sam2_ok,
            "path": str(sam2_path) if sam2_ok else None,
            "detail": f"{sam2_path.name} ({sam2_path})" if sam2_ok else f"Missing {eff_sam2_size} in {base}",
        }
    }
    for env_name in ("indoor", "outdoor"):
        dpath = resolve_depth_model_path(env_name, base)  # type: ignore[arg-type]
        d_ok = bool(
            dpath is not None
            and dpath.is_dir()
            and (dpath / "config.json").is_file()
            and ((dpath / "model.safetensors").is_file() or (dpath / "pytorch_model.bin").is_file())
        )
        statuses[f"depth_{env_name}"] = {
            "available": d_ok,
            "path": str(dpath) if d_ok and dpath is not None else None,
            "detail": f"{dpath.name} ({dpath})" if d_ok and dpath is not None else f"Missing Depth V2 {env_name} in {base}",
        }
    return statuses


def autonomy_models_ready(
    models_dir: Path | str | None = None,
    *,
    sam2_size: str | None = None,
) -> bool:
    """Return True when SAM 2.1 and both Depth Anything V2 Metric Small models are present on disk."""
    statuses = check_autonomy_model_files(models_dir, sam2_size=sam2_size)
    return all(bool(entry.get("available")) for entry in statuses.values())
