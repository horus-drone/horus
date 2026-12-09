from __future__ import annotations

import contextlib
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from horus import accelerator
from horus.autonomy.models import check_autonomy_readiness


@pytest.fixture(autouse=True)
def _reset_accelerator_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(accelerator, "_BACKENDS_CONFIGURED", False)


def test_select_device_prefers_cuda_then_mps_then_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(accelerator, "mps_available", lambda: True)
    assert accelerator.select_device() == torch.device("cuda")
    assert accelerator.select_device("cuda:1") == torch.device("cuda:1")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert accelerator.select_device() == torch.device("mps")

    monkeypatch.setattr(accelerator, "mps_available", lambda: False)
    assert accelerator.select_device() == torch.device("cpu")
    assert accelerator.select_device("cuda") == torch.device("cpu")
    assert accelerator.select_device("mps") == torch.device("cpu")
    assert accelerator.select_device("cpu") == torch.device("cpu")


def test_select_dtype_uses_bf16_only_on_native_ampere_or_newer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index=0: (8, 0))
    assert accelerator.select_dtype("cuda") == torch.bfloat16
    assert accelerator.select_dtype(torch.device("cuda:1")) == torch.bfloat16

    # Turing (7.5) reports bf16 support but emulates it; float16 is much faster.
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index=0: (7, 5))
    assert accelerator.bf16_is_native("cuda") is False
    assert accelerator.select_dtype("cuda") == torch.float16
    assert accelerator.select_dtype(torch.device("cuda:1")) == torch.float16

    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index=0: (8, 0))
    assert accelerator.select_dtype("cuda") == torch.float16

    assert accelerator.select_dtype("mps") == torch.float16
    assert accelerator.select_dtype("cpu") == torch.float32


def test_autocast_context_is_gpu_only() -> None:
    cpu_ctx = accelerator.autocast_context("cpu", torch.float32)
    assert isinstance(cpu_ctx, contextlib.nullcontext)

    fp32_cuda = accelerator.autocast_context("cuda", torch.float32)
    assert isinstance(fp32_cuda, contextlib.nullcontext)

    cuda_ctx = accelerator.autocast_context("cuda", torch.float16)
    assert isinstance(cuda_ctx, torch.autocast)

    mps_ctx = accelerator.autocast_context("mps", torch.float16)
    assert isinstance(mps_ctx, torch.autocast)


def test_configure_accelerator_sets_safe_cuda_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(accelerator, "_BACKENDS_CONFIGURED", False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "allow_tf32", False)
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", True)

    accelerator.configure_accelerator()

    assert torch.backends.cuda.matmul.allow_tf32 is True
    assert torch.backends.cudnn.allow_tf32 is True
    # benchmark=True re-tunes for each shape and starves a second model sharing the
    # GPU, so the shared accelerator keeps cuDNN's deterministic heuristics.
    assert torch.backends.cudnn.benchmark is False


def test_release_accelerator_memory_clears_cuda_and_mps(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("cuda"))
    monkeypatch.setattr(accelerator, "mps_available", lambda: True)
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: calls.append("mps"))

    accelerator.release_accelerator_memory("cuda")
    assert calls == ["cuda"]

    accelerator.release_accelerator_memory("mps")
    assert calls == ["cuda", "cuda", "mps"]


def test_nvidia_smi_info_parses_name_driver_and_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(accelerator.shutil, "which", lambda name: "/usr/bin/nvidia-smi")

    def fake_capture(argv: list[str], *, timeout_s: float = 2.0):
        del timeout_s
        if any(arg.startswith("--query-gpu") for arg in argv):
            return SimpleNamespace(
                returncode=0,
                stdout="NVIDIA GeForce RTX 4090, 580.65.06\n",
                stderr="",
            )
        return SimpleNamespace(
            returncode=0,
            stdout="| NVIDIA-SMI 580.65.06  Driver Version: 580.65.06  CUDA Version: 13.0 |\n",
            stderr="",
        )

    monkeypatch.setattr(accelerator, "_run_capture", fake_capture)
    info = accelerator.nvidia_smi_info()
    assert info == accelerator.GpuInfo(
        True,
        "NVIDIA GeForce RTX 4090",
        "580.65.06",
        "13.0",
    )


def test_nvidia_smi_info_reads_cuda_umd_version_despite_nonzero_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Newer drivers print "CUDA UMD Version" and can exit 255 after a complete header.
    monkeypatch.setattr(accelerator.shutil, "which", lambda name: "C:/Windows/System32/nvidia-smi.exe")

    def fake_capture(argv: list[str], *, timeout_s: float = 2.0):
        del timeout_s
        if any(arg.startswith("--query-gpu") for arg in argv):
            return SimpleNamespace(
                returncode=0,
                stdout="NVIDIA GeForce RTX 3060 Laptop GPU, 621.01\n",
                stderr="",
            )
        return SimpleNamespace(
            returncode=255,
            stdout="| NVIDIA-SMI 621.01    KMD Version: 621.01    CUDA UMD Version: 13.5 |\n",
            stderr="",
        )

    monkeypatch.setattr(accelerator, "_run_capture", fake_capture)
    info = accelerator.nvidia_smi_info()
    assert info == accelerator.GpuInfo(True, "NVIDIA GeForce RTX 3060 Laptop GPU", "621.01", "13.5")


def test_torch_install_command_reinstalls_torch_with_its_companions() -> None:
    index = "https://download.pytorch.org/whl/cu128"
    uv_cmd = accelerator.torch_install_command(index, installer="uv", companions=["torchvision"])
    assert uv_cmd[uv_cmd.index("--index-url") + 1] == index
    # Same-version CPU wheels (2.15.0+cpu) satisfy a plain requirement, so force the swap.
    for name in ("torch", "torchvision"):
        assert uv_cmd[uv_cmd.index(name) - 1] == "--reinstall-package"
    assert uv_cmd[-2:] == ["torch", "torchvision"]

    pip_cmd = accelerator.torch_install_command(index, installer="pip", companions=["torchvision"])
    assert pip_cmd[pip_cmd.index("--index-url") + 1] == index
    assert pip_cmd[-2:] == ["torch", "torchvision"]

    alone = accelerator.torch_install_command(index, installer="pip")
    assert alone[-1] == "torch" and "torchvision" not in alone


def test_ensure_cuda_torch_installs_companions_from_the_same_index(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HORUS_TORCH_INDEX_URL", raising=False)
    monkeypatch.delenv("HORUS_SKIP_TORCH_INSTALL", raising=False)
    monkeypatch.setattr(
        accelerator,
        "nvidia_smi_info",
        lambda: accelerator.GpuInfo(True, "NVIDIA GeForce RTX 3060 Laptop GPU", "621.01", "13.5"),
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(accelerator, "_torch_cuda_version", lambda: None)
    monkeypatch.setattr(accelerator, "installed_torch_companions", lambda: ["torchvision"])
    commands: list[list[str]] = []

    def runner(command: list[str], *, check: bool = False):
        del check
        commands.append(command)
        return SimpleNamespace(returncode=0)

    result = accelerator.ensure_cuda_torch(runner=runner, installer="pip")
    assert result["action"] == "installed"
    assert len(commands) == 1
    assert "https://download.pytorch.org/whl/cu132" in commands[0]
    assert commands[0][-2:] == ["torch", "torchvision"]


def test_torch_index_tracks_the_driver_cuda_version(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HORUS_TORCH_INDEX_URL", raising=False)
    assert accelerator.torch_index_for_driver("12.8").endswith("/cu128")
    assert accelerator.torch_index_for_driver("12.9").endswith("/cu128")
    assert accelerator.torch_index_for_driver("13.0").endswith("/cu128")
    assert accelerator.torch_index_for_driver("13.2").endswith("/cu132")
    assert accelerator.torch_index_for_driver("13.5").endswith("/cu132")
    assert accelerator.torch_index_for_driver("12.0") is None
    assert accelerator.torch_index_for_driver(None).endswith("/cu128")

    monkeypatch.setenv("HORUS_TORCH_INDEX_URL", "cu126")
    assert accelerator.torch_index_for_driver("12.8").endswith("/cu126")


def test_pyproject_pins_windows_torch_to_the_newest_setup_index() -> None:
    # PyPI's Windows torch is CPU-only: without a uv source every `uv run horus` swapped a
    # CUDA torch back to the CPU build. Windows torch and torchvision must come from the
    # same index `horus setup` picks for a current driver.
    tomllib = pytest.importorskip("tomllib")
    pyproject = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text("utf-8"))
    uv = pyproject["tool"]["uv"]
    index_urls = {entry["name"]: entry["url"] for entry in uv["index"]}
    newest = f"{accelerator.TORCH_INDEX_BASE}/{accelerator._TORCH_CUDA_INDEXES[0][1]}"
    for package in ("torch", "torchvision"):
        sources = uv["sources"][package]
        windows = [source for source in sources if source.get("marker") == "sys_platform == 'win32'"]
        assert len(windows) == 1, package
        assert index_urls[windows[0]["index"]] == newest, package


def test_ensure_cuda_torch_installs_when_torch_is_cpu_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        accelerator,
        "nvidia_smi_info",
        lambda: accelerator.GpuInfo(True, "NVIDIA RTX 4090", "580.65.06", "12.8"),
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(accelerator, "_torch_cuda_version", lambda: None)
    commands: list[list[str]] = []

    def runner(command: list[str], *, check: bool = False):
        del check
        commands.append(command)
        return SimpleNamespace(returncode=0)

    result = accelerator.ensure_cuda_torch(runner=runner, installer="pip")
    assert result["ok"] is True
    assert result["action"] == "installed"
    assert result["restart_required"] is True
    assert commands
    assert "torch" in commands[0]
    assert "https://download.pytorch.org/whl/cu128" in commands[0]


def test_ensure_cuda_torch_skips_ready_gpu_and_reports_driver_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        accelerator,
        "nvidia_smi_info",
        lambda: accelerator.GpuInfo(True, "NVIDIA RTX 4090", "580.65.06", "12.8"),
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: "NVIDIA RTX 4090")
    commands: list[list[str]] = []

    def runner(command: list[str], *, check: bool = False):
        del check
        commands.append(command)
        return SimpleNamespace(returncode=0)

    ready = accelerator.ensure_cuda_torch(runner=runner, installer="pip")
    assert ready["action"] == "none"
    assert commands == []

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(accelerator, "_torch_cuda_version", lambda: "12.8")
    mismatch = accelerator.ensure_cuda_torch(runner=runner, installer="pip")
    assert mismatch["ok"] is False
    assert mismatch["action"] == "driver"
    assert commands == []


def test_ensure_cuda_torch_respects_the_skip_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HORUS_SKIP_TORCH_INSTALL", "1")
    result = accelerator.ensure_cuda_torch(installer="pip")
    assert result["action"] == "skipped"


def test_cuda_mismatch_warning_explains_cpu_only_wheel(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HORUS_TORCH_INDEX_URL", raising=False)
    info = {
        "nvidia_gpu_detected": True,
        "cuda_available": False,
        "gpu_name": "NVIDIA RTX 4090",
        "driver_cuda_version": "12.8",
        "torch_cuda_version": None,
    }
    warning = accelerator.cuda_mismatch_warning(info)
    assert warning is not None
    assert "CPU-only PyTorch wheel" in warning
    assert "horus setup" in warning

    info["torch_cuda_version"] = "12.8"
    warning = accelerator.cuda_mismatch_warning(info)
    assert warning is not None
    assert "Update the NVIDIA driver" in warning


def test_readiness_reports_da2_depth_and_cpu_fallback_warns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sam2_dir = tmp_path / "sam2.1-hiera-small"
    sam2_dir.mkdir(parents=True)
    (sam2_dir / "config.json").write_text("{}", encoding="utf-8")
    (sam2_dir / "model.safetensors").write_bytes(b"weights")
    for env in ("Indoor", "Outdoor"):
        depth_dir = tmp_path / f"Depth-Anything-V2-Metric-{env}-Small-hf"
        depth_dir.mkdir(parents=True)
        (depth_dir / "config.json").write_text("{}", encoding="utf-8")
        (depth_dir / "model.safetensors").write_bytes(b"weights")

    monkeypatch.setattr("horus.autonomy.models.check_sam2_available", lambda: (True, "sam2 ready"))
    readiness = check_autonomy_readiness(tmp_path)
    by_id = {item["id"]: item for item in readiness["items"]}
    assert by_id["sam2"]["ok"] is True
    assert by_id["depth_indoor"]["ok"] is True
    assert by_id["depth_outdoor"]["ok"] is True

    # Accelerator still falls back to CPU with a warning when an NVIDIA GPU
    # is present but torch cannot use CUDA.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(accelerator, "mps_available", lambda: False)
    monkeypatch.setattr(
        accelerator,
        "nvidia_smi_info",
        lambda: accelerator.GpuInfo(True, "NVIDIA RTX 4090", "580.65.06", "12.8"),
    )
    info = accelerator.accelerator_info()
    assert info["device_type"] == "cpu"
    assert info["nvidia_gpu_detected"] is True
    warning = accelerator.cuda_mismatch_warning(info)
    assert warning is not None
    assert "NVIDIA RTX 4090" in warning


def test_dam4sam_tracker_auto_selects_instead_of_hardcoding_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from horus.autonomy.dam4sam_tracker import Dam4SamTracker

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert Dam4SamTracker()._device == "cuda"

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(accelerator, "mps_available", lambda: False)
    assert Dam4SamTracker()._device == "cpu"
