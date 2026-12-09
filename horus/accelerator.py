"""Hardware-agnostic PyTorch accelerator selection, precision, and cleanup.

Every HORUS PyTorch component uses this module so CUDA, Apple MPS, and CPU machines
follow the same rules: pick the fastest available device, use bfloat16 or float16
autocast on accelerators, enable safe NVIDIA throughput flags once, and release
accelerator memory on teardown. Torch is imported lazily so ONNX-only board installs
never pay for it.
"""

from __future__ import annotations

import contextlib
import gc
import logging
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from typing import Any, Callable

logger = logging.getLogger(__name__)

TORCH_INDEX_BASE = "https://download.pytorch.org/whl"
DEFAULT_TORCH_CUDA_INDEX = "cu128"
# Highest first. A driver reports the newest CUDA runtime it can run, so pick the
# newest PyTorch wheel index that is not newer than the driver. cu132 is the Windows
# torch source in pyproject.toml ([tool.uv.sources]) and the only index with the newest
# torch; older drivers get cu128, which carries older torch releases.
_TORCH_CUDA_INDEXES: tuple[tuple[tuple[int, int], str], ...] = (
    ((13, 2), "cu132"),
    ((12, 8), "cu128"),
    ((12, 6), "cu126"),
    ((12, 4), "cu124"),
    ((12, 1), "cu121"),
)

_BACKENDS_CONFIGURED = False


@dataclass(frozen=True, slots=True)
class GpuInfo:
    """What the host NVIDIA driver reports, independent of the torch build."""

    present: bool
    name: str | None = None
    driver_version: str | None = None
    cuda_version: str | None = None


def _import_torch() -> Any:
    import torch

    return torch


def _run_capture(argv: list[str], *, timeout_s: float = 2.0) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(
            argv,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None


def nvidia_smi_info() -> GpuInfo:
    """Return the host NVIDIA GPU name, driver, and driver CUDA version.

    This is a local command only. It is used to explain a CPU-only torch wheel and
    to choose a CUDA wheel index during ``horus setup``; it never contacts a network.
    """
    if shutil.which("nvidia-smi") is None:
        return GpuInfo(False)
    query = _run_capture(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"])
    name: str | None = None
    driver: str | None = None
    if query is not None and query.returncode == 0 and (query.stdout or "").strip():
        first = (query.stdout or "").strip().splitlines()[0]
        parts = [part.strip() for part in first.split(",")]
        name = parts[0] or None
        driver = parts[1] if len(parts) > 1 and parts[1] else None
    else:
        listing = _run_capture(["nvidia-smi", "-L"])
        if listing is None or listing.returncode != 0 or "GPU" not in (listing.stdout or ""):
            return GpuInfo(False)
        first = (listing.stdout or "").strip().splitlines()[0]
        name = first.split(":", 1)[-1].strip() or None
    header = _run_capture(["nvidia-smi"])
    cuda_version: str | None = None
    # Newer drivers can exit non-zero (for example 255) after printing a complete header,
    # so read the CUDA version from whatever was printed instead of trusting the exit code.
    if header is not None:
        text = (header.stdout or "") + "\n" + (header.stderr or "")
        match = re.search(r"CUDA(?:\s+UMD)?\s+Version:\s*([0-9]+(?:\.[0-9]+)?)", text, re.IGNORECASE)
        if match:
            cuda_version = match.group(1)
    return GpuInfo(True, name, driver, cuda_version)


def mps_available() -> bool:
    try:
        torch = _import_torch()
        mps = getattr(torch.backends, "mps", None)
        return bool(mps is not None and mps.is_available())
    except Exception:
        return False


def device_type(device: Any) -> str:
    """Normalize a torch device or device string (including ``cuda:1``) to its type."""
    kind = getattr(device, "type", None)
    if kind:
        return str(kind).strip().lower()
    return str(device).split(":", 1)[0].strip().lower()


def dtype_name(dtype: Any) -> str:
    if dtype is None:
        return "none"
    return str(getattr(dtype, "__repr__", lambda: dtype)()).replace("torch.", "")


def configure_accelerator() -> None:
    """Enable safe NVIDIA throughput flags once per process."""
    global _BACKENDS_CONFIGURED
    if _BACKENDS_CONFIGURED:
        return
    _BACKENDS_CONFIGURED = True
    try:
        torch = _import_torch()
        if not torch.cuda.is_available():
            return
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        # Keep cuDNN's deterministic heuristics. benchmark=True re-tunes kernels for every
        # new shape and, with two models sharing a small-VRAM GPU, made the depth worker
        # take seconds instead of milliseconds. Measured serial throughput is equal or
        # better with the heuristics on this project's model mix.
        torch.backends.cudnn.benchmark = False
        logger.debug("CUDA TF32 enabled; cuDNN benchmark left off")
    except Exception:
        logger.debug("Could not configure CUDA throughput flags", exc_info=True)


def select_device(requested: str | None = None) -> Any:
    """Pick the best available PyTorch device: requested, CUDA, MPS, then CPU."""
    torch = _import_torch()
    configure_accelerator()
    if requested:
        try:
            candidate = torch.device(str(requested))
        except Exception:
            candidate = None
        if candidate is not None:
            if candidate.type == "cuda" and torch.cuda.is_available():
                return candidate
            if candidate.type == "mps" and mps_available():
                return candidate
            if candidate.type == "cpu":
                return candidate
    if torch.cuda.is_available():
        return torch.device("cuda")
    if mps_available():
        return torch.device("mps")
    return torch.device("cpu")


def bf16_is_native(device: Any) -> bool:
    """Return True only when the GPU has native bfloat16 tensor-core support.

    ``torch.cuda.is_bf16_supported()`` also returns True on pre-Ampere cards (for
    example Turing / compute capability 7.5), where bfloat16 math is emulated and
    noticeably slower than float16. Ampere and newer (8.0+) have native bf16.
    """
    torch = _import_torch()
    if device_type(device) != "cuda":
        return False
    try:
        index = int(torch.device(str(device)).index or 0)
        major, _minor = torch.cuda.get_device_capability(index)
        return major >= 8 and bool(torch.cuda.is_bf16_supported())
    except Exception:
        return bool(torch.cuda.is_bf16_supported())


def select_dtype(device: Any) -> Any:
    """Pick bfloat16 on native-bf16 CUDA, float16 on other CUDA/MPS, else float32."""
    torch = _import_torch()
    kind = device_type(device)
    if kind == "cuda":
        return torch.bfloat16 if bf16_is_native(device) else torch.float16
    if kind == "mps":
        return torch.float16
    return torch.float32


def autocast_context(device: Any, dtype: Any) -> Any:
    """Return GPU autocast or a null context on CPU and full-precision paths."""
    torch = _import_torch()
    kind = device_type(device)
    if kind in {"cuda", "mps"} and dtype != torch.float32:
        return torch.autocast(device_type=kind, dtype=dtype)
    return contextlib.nullcontext()


def is_oom_error(exc: BaseException) -> bool:
    """Return True for CUDA or MPS out-of-memory failures."""
    try:
        torch = _import_torch()
        cuda_oom = getattr(torch.cuda, "OutOfMemoryError", None)
        if cuda_oom is not None and isinstance(exc, cuda_oom):
            return True
    except Exception:
        pass
    text = str(exc).lower()
    return "out of memory" in text or "outofmemoryerror" in text


def release_accelerator_memory(device: Any | None = None) -> None:
    """Drop Python references and release CUDA or MPS cache without raising."""
    gc.collect()
    try:
        torch = _import_torch()
        kind = device_type(device) if device is not None else ""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if kind in {"", "mps"} and mps_available():
            mps = getattr(torch, "mps", None)
            empty = getattr(mps, "empty_cache", None)
            if callable(empty):
                empty()
    except Exception:
        logger.debug("Could not release accelerator memory", exc_info=True)


def reset_peak_memory(device: Any | None = None) -> None:
    """Reset CUDA peak-memory counters when CUDA is active."""
    try:
        torch = _import_torch()
        if torch.cuda.is_available():
            target = device if device is not None else 0
            torch.cuda.reset_peak_memory_stats(target)
    except Exception:
        logger.debug("Could not reset CUDA peak memory", exc_info=True)


def memory_stats(device: Any | None = None) -> dict[str, float]:
    """Return allocated, reserved, peak, and total accelerator memory in MiB."""
    zeros = {"allocated_mb": 0.0, "reserved_mb": 0.0, "peak_mb": 0.0, "total_mb": 0.0}
    try:
        torch = _import_torch()
        kind = device_type(device) if device is not None else ""
        if kind in {"", "cuda"} and torch.cuda.is_available():
            index = 0
            if device is not None:
                try:
                    index = int(torch.device(str(device)).index or 0)
                except Exception:
                    index = 0
            mib = 1024.0 * 1024.0
            total = torch.cuda.get_device_properties(index).total_memory / mib
            return {
                "allocated_mb": round(torch.cuda.memory_allocated(index) / mib, 1),
                "reserved_mb": round(torch.cuda.memory_reserved(index) / mib, 1),
                "peak_mb": round(torch.cuda.max_memory_allocated(index) / mib, 1),
                "total_mb": round(total, 1),
            }
        if kind in {"", "mps"} and mps_available():
            mps = getattr(torch, "mps", None)
            allocated = getattr(mps, "current_allocated_memory", None)
            if callable(allocated):
                mib = 1024.0 * 1024.0
                used = float(allocated()) / mib
                return {"allocated_mb": round(used, 1), "reserved_mb": 0.0, "peak_mb": 0.0, "total_mb": 0.0}
    except Exception:
        logger.debug("Could not read accelerator memory", exc_info=True)
    return zeros


def _torch_cuda_version() -> str | None:
    try:
        torch = _import_torch()
        value = getattr(torch.version, "cuda", None)
        return str(value) if value else None
    except Exception:
        return None


def accelerator_info(device: Any | None = None, dtype: Any | None = None) -> dict[str, Any]:
    """Describe the active device, precision, torch build, and driver for logs and readiness."""
    info: dict[str, Any] = {
        "device": "cpu",
        "device_type": "cpu",
        "dtype": "float32",
        "torch_version": None,
        "torch_cuda_version": None,
        "cuda_available": False,
        "mps_available": False,
        "gpu_name": None,
        "gpu_total_mb": None,
        "driver_version": None,
        "driver_cuda_version": None,
        "nvidia_gpu_detected": False,
    }
    try:
        torch = _import_torch()
        info["torch_version"] = str(getattr(torch, "__version__", "") or "") or None
        info["torch_cuda_version"] = _torch_cuda_version()
        info["cuda_available"] = bool(torch.cuda.is_available())
        info["mps_available"] = mps_available()
        dev = select_device(str(device) if device is not None else None)
        dt = dtype if dtype is not None else select_dtype(dev)
        info["device"] = str(dev)
        info["device_type"] = device_type(dev)
        info["dtype"] = dtype_name(dt)
        if info["cuda_available"]:
            index = 0
            try:
                index = int(torch.device(str(dev)).index or 0)
            except Exception:
                index = 0
            info["gpu_name"] = str(torch.cuda.get_device_name(index))
            info["gpu_total_mb"] = round(
                torch.cuda.get_device_properties(index).total_memory / (1024.0 * 1024.0), 1
            )
            info["nvidia_gpu_detected"] = True
            info["driver_cuda_version"] = info["torch_cuda_version"]
    except Exception as exc:
        info["error"] = f"{type(exc).__name__}: {exc}"
    if not info["cuda_available"]:
        gpu = nvidia_smi_info()
        info["nvidia_gpu_detected"] = gpu.present
        info["driver_version"] = gpu.driver_version
        info["driver_cuda_version"] = gpu.cuda_version
        if gpu.present and not info["gpu_name"]:
            info["gpu_name"] = gpu.name
    return info


def describe_accelerator(info: dict[str, Any] | None = None) -> str:
    """One-line device, GPU, torch, CUDA, and precision summary."""
    data = info if info is not None else accelerator_info()
    parts = [str(data.get("device") or "cpu")]
    if data.get("gpu_name"):
        parts.append(str(data["gpu_name"]))
    if data.get("gpu_total_mb"):
        parts.append(f"{float(data['gpu_total_mb']) / 1024.0:.1f} GB")
    if data.get("torch_version"):
        parts.append(f"torch {data['torch_version']}")
    if data.get("torch_cuda_version"):
        parts.append(f"CUDA {data['torch_cuda_version']}")
    parts.append(str(data.get("dtype") or "float32"))
    return " | ".join(parts)


def cuda_mismatch_warning(info: dict[str, Any] | None = None) -> str | None:
    """Explain an NVIDIA GPU that torch cannot use, or return None."""
    data = info if info is not None else accelerator_info()
    if not data.get("nvidia_gpu_detected") or data.get("cuda_available"):
        return None
    gpu = str(data.get("gpu_name") or "NVIDIA GPU")
    driver = str(data.get("driver_cuda_version") or "unknown")
    torch_cuda = data.get("torch_cuda_version")
    if torch_cuda:
        reason = (
            f"PyTorch was built for CUDA {torch_cuda} but torch.cuda.is_available() is False. "
            "Update the NVIDIA driver or check `nvidia-smi`."
        )
    else:
        reason = (
            "A CPU-only PyTorch wheel is installed. Run `horus setup` to install a "
            "CUDA-enabled PyTorch wheel."
        )
    return (
        f"{gpu} detected by nvidia-smi (driver CUDA {driver}) but CUDA is unavailable. "
        f"{reason}"
    )


def torch_index_for_driver(cuda_version: str | None) -> str | None:
    """Choose the newest PyTorch CUDA wheel index the driver can run."""
    override = os.environ.get("HORUS_TORCH_INDEX_URL", "").strip()
    if override:
        if override.startswith("http://") or override.startswith("https://"):
            return override
        return f"{TORCH_INDEX_BASE}/{override}"
    if not cuda_version:
        return f"{TORCH_INDEX_BASE}/{DEFAULT_TORCH_CUDA_INDEX}"
    match = re.match(r"\s*(\d+)\.(\d+)", str(cuda_version))
    if not match:
        return f"{TORCH_INDEX_BASE}/{DEFAULT_TORCH_CUDA_INDEX}"
    driver = (int(match.group(1)), int(match.group(2)))
    for minimum, tag in _TORCH_CUDA_INDEXES:
        if driver >= minimum:
            return f"{TORCH_INDEX_BASE}/{tag}"
    return None


TORCH_COMPANION_PACKAGES: tuple[str, ...] = ("torchvision", "torchaudio")


def installed_torch_companions() -> list[str]:
    """The torch companion packages (torchvision, torchaudio) installed in this environment.

    Each is built against one torch build, so a CUDA torch install must replace them from
    the same wheel index: a CPU torch next to a CUDA torchvision (or the reverse) breaks
    ``torchvision`` operators, and with them SAM 2.1 and other vision models.
    """
    from importlib import metadata

    found: list[str] = []
    for name in TORCH_COMPANION_PACKAGES:
        try:
            metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
        found.append(name)
    return found


def torch_install_command(
    index_url: str,
    *,
    installer: str | None = None,
    companions: list[str] | tuple[str, ...] = (),
) -> list[str]:
    """Build a uv or pip command that installs a CUDA-enabled torch wheel.

    ``companions`` (for example ``torchvision``) are installed from the same index in the
    same command so every package matches the new torch build. The packages are
    reinstalled even when the same version is present, because a CPU wheel
    (``2.15.0+cpu``) already satisfies a plain ``torch`` requirement.
    """
    packages = ["torch", *[name for name in companions if name != "torch"]]
    if installer is None:
        installer = "uv" if shutil.which("uv") else "pip"
    if installer == "uv":
        uv = shutil.which("uv") or "uv"
        reinstall: list[str] = []
        for name in packages:
            reinstall += ["--reinstall-package", name]
        return [
            uv,
            "pip",
            "install",
            "--python",
            sys.executable,
            "--index-url",
            index_url,
            "--upgrade",
            *reinstall,
            *packages,
        ]
    return [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--index-url",
        index_url,
        "--upgrade",
        *packages,
    ]


def ensure_cuda_torch(
    *,
    runner: Callable[..., Any] | None = None,
    installer: str | None = None,
    progress_cb: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Install a CUDA torch wheel when an NVIDIA GPU is present but torch is CPU-only.

    Returns a small status dict. It never raises for a missing GPU, an unavailable
    installer, or a failed install; the caller reports the detail and continues.
    """
    if os.environ.get("HORUS_SKIP_TORCH_INSTALL", "").strip().lower() in {"1", "true", "yes"}:
        return {"ok": True, "action": "skipped", "detail": "HORUS_SKIP_TORCH_INSTALL is set"}
    gpu = nvidia_smi_info()
    if not gpu.present:
        return {"ok": True, "action": "none", "detail": "No NVIDIA GPU detected"}
    torch = None
    try:
        torch = _import_torch()
    except Exception:
        torch = None
    if torch is not None:
        try:
            if torch.cuda.is_available():
                name = "CUDA GPU"
                try:
                    name = str(torch.cuda.get_device_name(0))
                except Exception:
                    pass
                return {"ok": True, "action": "none", "detail": f"CUDA ready ({name})"}
        except Exception:
            pass
    torch_cuda = _torch_cuda_version()
    if torch_cuda:
        return {
            "ok": False,
            "action": "driver",
            "detail": (
                f"PyTorch is built for CUDA {torch_cuda} but torch.cuda.is_available() is False. "
                "Update the NVIDIA driver instead of reinstalling torch."
            ),
        }
    index_url = torch_index_for_driver(gpu.cuda_version)
    if index_url is None:
        return {
            "ok": False,
            "action": "unsupported",
            "detail": (
                f"NVIDIA driver reports CUDA {gpu.cuda_version or 'unknown'}, which is too old "
                "for a prebuilt PyTorch CUDA wheel. Update the driver."
            ),
        }
    command = torch_install_command(
        index_url,
        installer=installer,
        companions=installed_torch_companions(),
    )
    if progress_cb is not None:
        progress_cb(f"[torch] Installing CUDA-enabled PyTorch from {index_url}...")
    log = progress_cb or (lambda message: logger.info("%s", message))
    log(f"[torch] {' '.join(command)}")
    try:
        proc = (runner or subprocess.run)(command, check=False)
    except Exception as exc:
        return {
            "ok": False,
            "action": "install_failed",
            "detail": f"PyTorch CUDA install failed ({type(exc).__name__}: {exc})",
            "command": command,
        }
    returncode = int(getattr(proc, "returncode", 1))
    if returncode != 0:
        return {
            "ok": False,
            "action": "install_failed",
            "detail": f"PyTorch CUDA install exited with code {returncode}",
            "command": command,
        }
    return {
        "ok": True,
        "action": "installed",
        "detail": f"Installed CUDA-enabled PyTorch from {index_url}; restart HORUS to use it.",
        "command": command,
        "restart_required": True,
    }
