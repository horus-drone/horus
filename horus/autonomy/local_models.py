"""Local VLM preset registry, discovery (`./models/local_vlm/`), and cross-platform `horus setup` installers."""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import logging
import os
from pathlib import Path
import platform
import re
import shutil
import stat
import subprocess
import sys
import tarfile
from typing import Any, Callable, Literal, Mapping, Sequence
import zipfile

import httpx

from horus.accelerator import nvidia_smi_info, select_device
from horus.autonomy.depth_models import (
    DEPTH_MODEL_DIRNAME,
    DEPTH_MODEL_ID,
    depth_model_files_ready,
    resolve_depth_model_path,
)
from horus.autonomy.models import (
    DEFAULT_SAM2_SIZE,
    SAM2_MODEL_SPECS,
    normalize_sam2_size,
    resolve_autonomy_models_dir,
    resolve_sam2_model_path,
)

logger = logging.getLogger(__name__)

DEPTH_PACKAGE_SPEC = (
    "depth-anything-3 @ git+https://github.com/ByteDance-Seed/depth-anything-3"
)
# The DA3 API imports its export and pose modules at import time. These are the
# minimal runtime packages those modules need; skipping the upstream xformers,
# open3d, and gsplat extras keeps the install small and avoids touching torch.
DEPTH_PACKAGE_MINIMAL_DEPS: tuple[str, ...] = (
    "numpy<2",
    "scipy<1.15",
    "pandas<3",
    "omegaconf",
    "einops",
    "addict",
    "evo",
    "imageio",
    "trimesh",
    "moviepy==1.0.3",
    "pycolmap",
    "plyfile",
    "matplotlib",
    "tqdm",
)

LLAMA_CPP_PINNED_TAG = "b12900"
LLAMA_CPP_RELEASE_BASE_URL = (
    f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_CPP_PINNED_TAG}"
)
LLAMA_CPP_RELEASES_API = (
    f"https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/{LLAMA_CPP_PINNED_TAG}"
)
LLAMA_CPP_PINNED_ASSET_NAMES: tuple[str, ...] = (
    # Linux
    "llama-b12900-bin-ubuntu-x64.tar.gz",
    "llama-b12900-bin-ubuntu-arm64.tar.gz",
    "llama-b12900-bin-ubuntu-vulkan-x64.tar.gz",
    "llama-b12900-bin-ubuntu-vulkan-arm64.tar.gz",
    "llama-b12900-bin-ubuntu-cuda-12.8-x64.tar.gz",
    "cudart-llama-b12900-bin-ubuntu-cuda-12.8-x64.tar.gz",
    "llama-b12900-bin-ubuntu-cuda-13.5-x64.tar.gz",
    "cudart-llama-b12900-bin-ubuntu-cuda-13.5-x64.tar.gz",
    "llama-b12900-bin-ubuntu-cuda-13.5-arm64.tar.gz",
    "cudart-llama-b12900-bin-ubuntu-cuda-13.5-arm64.tar.gz",
    "llama-b12900-bin-ubuntu-rocm-10.0-x64.tar.gz",
    "llama-b12900-bin-ubuntu-openvino-2026.4.1-x64.tar.gz",
    "llama-b12900-bin-ubuntu-sycl-fp32-x64.tar.gz",
    "llama-b12900-bin-ubuntu-sycl-fp16-x64.tar.gz",
    "llama-b12900-bin-linux-arm64-snapdragon.tar.gz",
    # Windows
    "llama-b12900-bin-win-cpu-x64.zip",
    "llama-b12900-bin-win-cpu-arm64.zip",
    "llama-b12900-bin-win-opencl-adreno-arm64.zip",
    "llama-b12900-bin-win-cuda-12.4-x64.zip",
    "cudart-llama-bin-win-cuda-12.4-x64.zip",
    "llama-b12900-bin-win-cuda-13.5-x64.zip",
    "cudart-llama-bin-win-cuda-13.5-x64.zip",
    "llama-b12900-bin-win-cuda-13.5-arm64.zip",
    "cudart-llama-bin-win-cuda-13.5-arm64.zip",
    "llama-b12900-bin-win-vulkan-x64.zip",
    "llama-b12900-bin-win-vulkan-arm64.zip",
    "llama-b12900-bin-win-openvino-2026.4.1-x64.zip",
    "llama-b12900-bin-win-sycl-x64.zip",
    "llama-b12900-bin-win-rocm-10.0-x64.zip",
)
LLAMA_CPP_PINNED_ASSETS: list[dict[str, str]] = [
    {"name": name, "browser_download_url": f"{LLAMA_CPP_RELEASE_BASE_URL}/{name}"}
    for name in LLAMA_CPP_PINNED_ASSET_NAMES
]


@dataclass(frozen=True, slots=True)
class LocalVlmPreset:
    key: str
    label: str
    repo_id: str
    model_file: str
    mmproj_file: str
    coord_format: Literal["xyxy", "yxyx"]
    notes: str


LOCAL_VLM_PRESETS: dict[str, LocalVlmPreset] = {
    "qwen3.5-4b": LocalVlmPreset(
        key="qwen3.5-4b",
        label="Qwen 3.5 4B (Recommended)",
        repo_id="unsloth/Qwen3.5-4B-GGUF",
        model_file="Qwen3.5-4B-UD-Q4_K_XL.gguf",
        mmproj_file="mmproj-F16.gguf",
        coord_format="xyxy",
        notes="Default local visual spotter (~3.5 GB GGUF+mmproj).",
    ),
    "qwen3.5-2b": LocalVlmPreset(
        key="qwen3.5-2b",
        label="Qwen 3.5 2B (Light)",
        repo_id="unsloth/Qwen3.5-2B-GGUF",
        model_file="Qwen3.5-2B-UD-Q4_K_XL.gguf",
        mmproj_file="mmproj-F16.gguf",
        coord_format="xyxy",
        notes="Lighter footprint when sharing VRAM with Gazebo or MuJoCo.",
    ),
    "gemma-4-e2b": LocalVlmPreset(
        key="gemma-4-e2b",
        label="Gemma 4 E2B IT",
        repo_id="unsloth/gemma-4-E2B-it-GGUF",
        model_file="gemma-4-E2B-it-UD-Q4_K_XL.gguf",
        mmproj_file="mmproj-F16.gguf",
        coord_format="yxyx",
        notes="Alternative edge VLM using YXYX normalized coordinates.",
    ),
}


def resolve_local_vlm_root(models_root: Path | str | None = None) -> Path:
    return resolve_autonomy_models_dir(models_root) / "local_vlm"


def resolve_bin_dir(models_root: Path | str | None = None) -> Path:
    return resolve_autonomy_models_dir(models_root) / "bin"


def infer_coord_format(model_name: str, explicit: str = "auto") -> Literal["xyxy", "yxyx"]:
    raw = str(explicit or "auto").strip().lower()
    if raw in {"xyxy", "yxyx"}:
        return raw  # type: ignore[return-value]
    low = str(model_name or "").lower()
    if "gemma" in low or "gemini" in low or "molmo" in low:
        return "yxyx"
    return "xyxy"


def discover_local_vlm_models(models_root: Path | str | None = None) -> list[dict[str, Any]]:
    """Scan `./models/local_vlm/*/` and pair any non-mmproj `.gguf` with sibling `mmproj*.gguf`."""
    root = resolve_local_vlm_root(models_root)
    if not root.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for sub in sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.name.lower()):
        ggufs = sorted(p for p in sub.iterdir() if p.is_file() and p.suffix.lower() == ".gguf")
        if not ggufs:
            continue
        mmprojs = [p for p in ggufs if p.name.lower().startswith("mmproj")]
        weights = [p for p in ggufs if not p.name.lower().startswith("mmproj")]
        if not weights:
            continue
        model_path = weights[0]
        mmproj_path = mmprojs[0] if mmprojs else None
        preset = LOCAL_VLM_PRESETS.get(sub.name)
        coord_fmt = preset.coord_format if preset else infer_coord_format(sub.name + " " + model_path.name)
        model_mb = round(model_path.stat().st_size / (1024 * 1024), 1)
        mmproj_mb = round(mmproj_path.stat().st_size / (1024 * 1024), 1) if mmproj_path else 0.0
        out.append({
            "folder": sub.name,
            "label": preset.label if preset else sub.name,
            "model_file": model_path.name,
            "model_path": str(model_path),
            "mmproj_file": mmproj_path.name if mmproj_path else None,
            "mmproj_path": str(mmproj_path) if mmproj_path else None,
            "mmproj_missing": mmproj_path is None,
            "ready": mmproj_path is not None,
            "coord_format": coord_fmt,
            "size_mb": round(model_mb + mmproj_mb, 1),
        })
    return out


def find_llama_server_binary(models_root: Path | str | None = None) -> Path | None:
    """Locate `llama-server` inside `./models/bin/` first, then on system PATH."""
    bin_dir = resolve_bin_dir(models_root)
    exe_names = ("llama-server.exe", "llama-server") if platform.system().lower().startswith("win") else ("llama-server",)
    if bin_dir.is_dir():
        for name in exe_names:
            direct = bin_dir / name
            if direct.is_file():
                return direct
        # Also allow nested extraction directories inside ./models/bin/
        for name in exe_names:
            for found in sorted(bin_dir.rglob(name)):
                if found.is_file():
                    return found
    for name in exe_names:
        on_path = shutil.which(name)
        if on_path:
            return Path(on_path)
    return None


def detect_gpu_backend() -> Literal["cuda", "vulkan", "cpu"]:
    """Detect whether CUDA GPU, Vulkan, or CPU build of llama.cpp should be selected."""
    try:
        if str(select_device().type) == "cuda":
            return "cuda"
    except Exception:
        pass
    if nvidia_smi_info().present:
        return "cuda"
    if shutil.which("vulkaninfo"):
        return "vulkan"
    return "cpu"


def detect_cuda_major_version() -> int | None:
    """Detect the host CUDA major version via `nvidia-smi` or `torch.version.cuda`."""
    info = nvidia_smi_info()
    if info.cuda_version:
        try:
            return int(str(info.cuda_version).split(".", 1)[0])
        except ValueError:
            pass
    try:
        import torch

        ver = getattr(torch.version, "cuda", None)
        if ver:
            return int(str(ver).split(".", 1)[0])
    except Exception:
        pass
    return None


def _extract_cuda_tag(name: str) -> str | None:
    match = re.search(r"(cuda-(?:cu)?\d+\.\d+)", name.lower())
    return match.group(1) if match else None


def select_llama_cpp_release_assets(
    assets: Sequence[Mapping[str, Any]],
    *,
    system: str | None = None,
    machine: str | None = None,
    gpu_backend: str | None = None,
    cuda_major: int | None = None,
) -> list[dict[str, Any]]:
    """Select the matching official `ggml-org/llama.cpp` release archive(s) for Windows or Linux."""
    sys_low = (system or platform.system()).strip().lower()
    mach_low = (machine or platform.machine()).strip().lower()
    is_arm = "arm64" in mach_low or "aarch64" in mach_low
    arch_tok = "arm64" if is_arm else "x64"
    backend = (gpu_backend or detect_gpu_backend()).strip().lower()
    effective_cuda_major = (
        cuda_major if cuda_major is not None else (detect_cuda_major_version() if backend == "cuda" else None)
    )

    parsed = [
        {
            "name": str(a.get("name") or ""),
            "browser_download_url": str(a.get("browser_download_url") or ""),
        }
        for a in assets
        if a.get("name") and a.get("browser_download_url")
    ]

    def _pick_first(predicates: Sequence[Callable[[str], bool]]) -> dict[str, Any] | None:
        for pred in predicates:
            matches = [a for a in parsed if pred(a["name"].lower())]
            if matches:
                matches.sort(key=lambda a: a["name"].lower(), reverse=True)
                return matches[0]
        return None

    def _cuda_predicates(plat_tok: str, is_arch_fn: Callable[[str], bool]) -> list[Callable[[str], bool]]:
        def _is_main_cuda(n: str) -> bool:
            return plat_tok in n and f"-{arch_tok}" in n and "cuda-" in n and "cudart" not in n and is_arch_fn(n)

        has_13 = lambda n: _is_main_cuda(n) and "cuda-13." in n
        has_12 = lambda n: _is_main_cuda(n) and ("cuda-12." in n or "cuda-cu12." in n)
        if effective_cuda_major is not None and effective_cuda_major >= 13:
            return [has_13, has_12, _is_main_cuda]
        return [has_12, has_13, _is_main_cuda]

    def _match_cudart(
        main_name: str, plat_tok: str, is_arch_fn: Callable[[str], bool]
    ) -> dict[str, Any] | None:
        tag = _extract_cuda_tag(main_name)
        preds: list[Callable[[str], bool]] = []
        if tag is not None:
            preds.append(
                lambda n: n.startswith("cudart-llama-")
                and plat_tok in n
                and f"-{arch_tok}" in n
                and tag in n
                and is_arch_fn(n)
            )
        preds.append(
            lambda n: n.startswith("cudart-llama-")
            and plat_tok in n
            and f"-{arch_tok}" in n
            and is_arch_fn(n)
        )
        return _pick_first(preds)

    if sys_low.startswith("win"):
        is_zip = lambda n: n.endswith(".zip")
        if backend == "cuda":
            main = _pick_first(_cuda_predicates("win-cuda-", is_zip))
            if main is not None:
                cudart = _match_cudart(main["name"], "win-cuda-", is_zip)
                return [main, cudart] if cudart is not None else [main]
        if backend in {"cuda", "vulkan"}:
            vk = _pick_first([
                lambda n: "win-vulkan-" in n and f"-{arch_tok}" in n and is_zip(n),
            ])
            if vk is not None:
                return [vk]
        win_excluded = ("cuda", "cudart", "vulkan", "rocm", "openvino", "sycl", "opencl")
        cpu = _pick_first([
            lambda n: "win-cpu-" in n and f"-{arch_tok}" in n and is_zip(n),
            lambda n: "bin-win-" in n
            and f"-{arch_tok}" in n
            and is_zip(n)
            and not any(tok in n for tok in win_excluded),
        ])
        return [cpu] if cpu is not None else []

    if sys_low.startswith("linux"):
        is_archive = lambda n: n.endswith(".tar.gz") or n.endswith(".tgz") or n.endswith(".zip")
        if backend == "cuda":
            cuda_pkg = _pick_first(_cuda_predicates("ubuntu-cuda-", is_archive))
            if cuda_pkg is not None:
                cudart = _match_cudart(cuda_pkg["name"], "ubuntu-cuda-", is_archive)
                return [cuda_pkg, cudart] if cudart is not None else [cuda_pkg]
        if backend in {"cuda", "vulkan"}:
            vk_pkg = _pick_first([
                lambda n: "ubuntu-vulkan-" in n and f"-{arch_tok}" in n and is_archive(n),
            ])
            if vk_pkg is not None:
                return [vk_pkg]
        linux_excluded = (
            "cuda",
            "cudart",
            "vulkan",
            "rocm",
            "openvino",
            "sycl",
            "zdnn",
            "s390x",
            "snapdragon",
        )
        cpu_pkg = _pick_first([
            lambda n: "ubuntu" in n
            and f"-{arch_tok}" in n
            and not any(tok in n for tok in linux_excluded)
            and is_archive(n),
            lambda n: "linux" in n
            and f"-{arch_tok}" in n
            and not any(tok in n for tok in linux_excluded)
            and is_archive(n),
        ])
        return [cpu_pkg] if cpu_pkg is not None else []

    return []


def _extract_archive(archive_path: Path, dest_dir: Path, *, flatten_libs: bool = False) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    name_low = archive_path.name.lower()
    if name_low.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(dest_dir)
    elif name_low.endswith((".tar.gz", ".tgz")):
        with tarfile.open(archive_path, "r:gz") as tf:
            tf.extractall(dest_dir)
    else:
        raise ValueError(f"Unsupported archive format: {archive_path.name}")

    if flatten_libs:
        for ext_pat in ("*.dll", "*.so", "*.so.*"):
            for item in dest_dir.rglob(ext_pat):
                if (item.is_file() or item.is_symlink()) and item.parent != dest_dir:
                    target = dest_dir / item.name
                    if not target.exists():
                        shutil.copy2(item, target)

    # Ensure POSIX executables are runnable
    if os.name == "posix":
        for candidate in dest_dir.rglob("llama-server"):
            if candidate.is_file():
                candidate.chmod(candidate.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def depth_package_ready() -> tuple[bool, str]:
    """Return whether the DA3 Python package and its runtime dependencies import."""
    if importlib.util.find_spec("depth_anything_3") is None:
        return False, "depth-anything-3 is not installed"
    from horus.autonomy.depth_models import check_depth_available

    return check_depth_available()


def ensure_depth_package(
    *,
    runner: Callable[..., Any] | None = None,
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Install the DA3 Python package and the minimal deps its API imports."""
    ok, detail = depth_package_ready()
    if ok:
        return {"ok": True, "action": "none", "detail": detail}

    log = progress_cb or (lambda message: logger.info("%s", message))
    uv = shutil.which("uv")
    if uv:
        base = [uv, "pip", "install", "--python", sys.executable]
    else:
        base = [sys.executable, "-m", "pip", "install"]
    commands = [
        [*base, *DEPTH_PACKAGE_MINIMAL_DEPS],
        [*base, "--no-deps", DEPTH_PACKAGE_SPEC],
    ]
    run = runner or subprocess.run
    log("[depth] Installing the Depth Anything 3 Python package and runtime dependencies...")
    for command in commands:
        log(f"[depth] {' '.join(command)}")
        try:
            proc = run(command, check=False)
        except Exception as exc:
            return {
                "ok": False,
                "action": "install_failed",
                "detail": (
                    "Depth Anything 3 package install failed "
                    f"({type(exc).__name__}: {exc})"
                ),
                "command": command,
            }
        returncode = int(getattr(proc, "returncode", 1))
        if returncode != 0:
            return {
                "ok": False,
                "action": "install_failed",
                "detail": f"Depth Anything 3 package install exited with code {returncode}",
                "command": command,
            }
    importlib.invalidate_caches()
    ok, detail = depth_package_ready()
    return {
        "ok": ok,
        "action": "installed" if ok else "install_failed",
        "detail": detail,
    }


def setup_autonomy_models(
    *,
    models_root: Path | str | None = None,
    sam2_size: str = DEFAULT_SAM2_SIZE,
    http_client: httpx.Client | None = None,
    hf_snapshot_fn: Callable[..., str] | None = None,
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Ensure DAM4SAM (SAM 2.1) and Depth Anything 3 Metric Large exist in `./models/`."""
    del http_client  # kept optional for caller compatibility; SAM 2.1 and DA3 fetch via Hugging Face
    log = progress_cb or (lambda msg: logger.info("%s", msg))
    base = resolve_autonomy_models_dir(models_root)
    base.mkdir(parents=True, exist_ok=True)
    downloaded: list[str] = []
    skipped: list[str] = []

    size_key = normalize_sam2_size(sam2_size)
    sam2_spec = SAM2_MODEL_SPECS[size_key]
    sam2_dir = resolve_sam2_model_path(size_key, base)
    if (sam2_dir / "config.json").is_file() and (
        (sam2_dir / "model.safetensors").is_file() or (sam2_dir / "pytorch_model.bin").is_file()
    ):
        skipped.append(sam2_dir.name)
        log(f"[skip] {sam2_dir.name} already exists")
    else:
        if hf_snapshot_fn is None:
            from huggingface_hub import snapshot_download

            hf_snapshot_fn = snapshot_download
        log(f"[download] Fetching {sam2_spec['repo_id']} -> {sam2_dir}...")
        hf_snapshot_fn(repo_id=sam2_spec["repo_id"], local_dir=str(sam2_dir))
        downloaded.append(sam2_dir.name)

    depth_dir = resolve_depth_model_path(base)
    if depth_model_files_ready(depth_dir):
        skipped.append(depth_dir.name)
        log(f"[skip] {depth_dir.name} already exists")
    else:
        if hf_snapshot_fn is None:
            from huggingface_hub import snapshot_download

            hf_snapshot_fn = snapshot_download
        log(f"[download] Fetching {DEPTH_MODEL_ID} -> {depth_dir}...")
        hf_snapshot_fn(repo_id=DEPTH_MODEL_ID, local_dir=str(depth_dir))
        downloaded.append(DEPTH_MODEL_DIRNAME)

    return {
        "models_dir": str(base),
        "downloaded": downloaded,
        "skipped": skipped,
    }


def setup_local_vlm(
    preset_name: str = "qwen3.5-4b",
    *,
    models_root: Path | str | None = None,
    hf_download_fn: Callable[..., str] | None = None,
    http_client: httpx.Client | None = None,
    system: str | None = None,
    machine: str | None = None,
    gpu_backend: str | None = None,
    cuda_major: int | None = None,
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Download preset GGUF + mmproj into `./models/local_vlm/<preset>/` and `llama-server` into `./models/bin/`."""
    log = progress_cb or (lambda msg: logger.info("%s", msg))
    key = (preset_name or "qwen3.5-4b").strip().lower()
    if key not in LOCAL_VLM_PRESETS:
        raise ValueError(
            f"Unknown local VLM preset {preset_name!r}. Choose from: {', '.join(sorted(LOCAL_VLM_PRESETS))}"
        )
    preset = LOCAL_VLM_PRESETS[key]
    base = resolve_autonomy_models_dir(models_root)
    target_dir = resolve_local_vlm_root(base) / preset.key
    target_dir.mkdir(parents=True, exist_ok=True)

    downloaded: list[str] = []
    skipped: list[str] = []
    warnings: list[str] = []

    if hf_download_fn is None:
        from huggingface_hub import hf_hub_download

        hf_download_fn = hf_hub_download

    for fname in (preset.model_file, preset.mmproj_file):
        fpath = target_dir / fname
        if fpath.is_file() and fpath.stat().st_size > 0:
            skipped.append(fname)
            log(f"[skip] {preset.key}/{fname} already exists")
        else:
            log(f"[download] {preset.repo_id}/{fname} -> {target_dir}...")
            hf_download_fn(
                repo_id=preset.repo_id,
                filename=fname,
                local_dir=str(target_dir),
            )
            downloaded.append(fname)
        if not fpath.is_file() or fpath.stat().st_size <= 0:
            raise RuntimeError(
                f"Downloaded local VLM asset `{fname}` is missing or empty in {target_dir}."
            )

    # Locate or download llama-server into ./models/bin/
    llama_bin = find_llama_server_binary(base)
    if llama_bin is not None:
        skipped.append(llama_bin.name)
        log(f"[skip] {llama_bin.name} already installed at {llama_bin}")
    else:
        bin_dir = resolve_bin_dir(base)
        bin_dir.mkdir(parents=True, exist_ok=True)
        owns = http_client is None
        client = http_client or httpx.Client(timeout=120.0, follow_redirects=True)
        try:
            log(f"[download] Using pinned ggml-org/llama.cpp release {LLAMA_CPP_PINNED_TAG}...")
            chosen = select_llama_cpp_release_assets(
                LLAMA_CPP_PINNED_ASSETS,
                system=system,
                machine=machine,
                gpu_backend=gpu_backend,
                cuda_major=cuda_major,
            )
            if not chosen:
                warnings.append(
                    "No matching prebuilt llama.cpp archive found for this platform. "
                    "Built-in mode requires llama.cpp (`llama-server`). Install llama.cpp manually "
                    "(Windows: `winget install llama.cpp`) or switch to External Server mode."
                )
            extract_dest = bin_dir
            for idx, asset in enumerate(chosen):
                arch_path = bin_dir / asset["name"]
                log(f"[download] Fetching {asset['name']}...")
                dl = client.get(asset["browser_download_url"])
                dl.raise_for_status()
                arch_path.write_bytes(dl.content)
                if idx > 0:
                    detected_bin = find_llama_server_binary(base)
                    extract_dest = detected_bin.parent if detected_bin is not None else bin_dir
                _extract_archive(arch_path, extract_dest, flatten_libs=(idx > 0))
                arch_path.unlink(missing_ok=True)
                downloaded.append(asset["name"])
            llama_bin = find_llama_server_binary(base)
        except Exception as exc:
            warnings.append(
                f"Could not download llama.cpp llama-server ({exc}). "
                "Built-in mode requires llama.cpp (`llama-server`): install manually "
                "(Windows: `winget install llama.cpp`, Linux: place `llama-server` on PATH) "
                "or switch to External Server mode."
            )
        finally:
            if owns:
                client.close()

    return {
        "preset": preset.key,
        "model_dir": str(target_dir),
        "model_file": preset.model_file,
        "mmproj_file": preset.mmproj_file,
        "ready": True,
        "coord_format": preset.coord_format,
        "llama_server": str(llama_bin) if llama_bin else None,
        "downloaded": downloaded,
        "skipped": skipped,
        "warnings": warnings,
    }
