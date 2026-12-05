from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path
import tarfile
from types import SimpleNamespace
import zipfile

import cv2
import httpx
import numpy as np
import pytest

from horus.commander.server import create_app
from horus.events import EventBus
from horus.autonomy.control_mode_manager import ControlModeManager
from horus.autonomy.grounding_service import LocalOpenAIGroundingProvider
from horus.autonomy.local_models import (
    LLAMA_CPP_PINNED_ASSETS,
    LOCAL_VLM_PRESETS,
    discover_local_vlm_models,
    select_llama_cpp_release_assets,
    setup_local_vlm,
    setup_autonomy_models,
)
from horus.autonomy.local_vlm_server import LocalVlmServerManager, _collect_posix_lib_dirs
from horus.autonomy.models import check_autonomy_readiness
from horus.studio.settings import StudioSettingsStore
from horus.studio.supervisor import StudioSupervisor
from tests.fakes import FakeFlight


def _make_jpeg(w: int = 640, h: int = 480, color=(0, 0, 255)) -> bytes:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    cv2.rectangle(img, (100, 80), (260, 320), color, -1)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def test_discover_local_vlm_models_pairs_gguf_and_flags_missing_mmproj(tmp_path: Path) -> None:
    root = tmp_path / "models"
    ok_dir = root / "local_vlm" / "qwen3.5-4b"
    ok_dir.mkdir(parents=True)
    (ok_dir / "Qwen3.5-4B-UD-Q4_K_XL.gguf").write_bytes(b"gguf" * 100)
    (ok_dir / "mmproj-F16.gguf").write_bytes(b"mm" * 50)

    bad_dir = root / "local_vlm" / "gemma-4-e2b"
    bad_dir.mkdir(parents=True)
    (bad_dir / "gemma-4-E2B-it-UD-Q4_K_XL.gguf").write_bytes(b"gguf" * 80)

    found = discover_local_vlm_models(root)
    by_name = {d["folder"]: d for d in found}
    assert by_name["qwen3.5-4b"]["ready"] is True
    assert by_name["qwen3.5-4b"]["mmproj_missing"] is False
    assert by_name["qwen3.5-4b"]["coord_format"] == "xyxy"

    assert by_name["gemma-4-e2b"]["ready"] is False
    assert by_name["gemma-4-e2b"]["mmproj_missing"] is True
    assert by_name["gemma-4-e2b"]["coord_format"] == "yxyx"

    # Also confirm real repo ./models/local_vlm/qwen3.5-4b is detected cleanly if present on disk
    repo_found = discover_local_vlm_models()
    if repo_found:
        q = next((m for m in repo_found if m["folder"] == "qwen3.5-4b"), None)
        assert q is not None and q["ready"] is True and q["mmproj_file"] == "mmproj-F16.gguf"


def test_select_llama_cpp_release_assets_windows_and_linux() -> None:
    l_cuda13 = select_llama_cpp_release_assets(
        LLAMA_CPP_PINNED_ASSETS, system="Linux", machine="x86_64", gpu_backend="cuda", cuda_major=13
    )
    assert [a["name"] for a in l_cuda13] == [
        "llama-b12900-bin-ubuntu-cuda-13.5-x64.tar.gz",
        "cudart-llama-b12900-bin-ubuntu-cuda-13.5-x64.tar.gz",
    ]

    l_cuda12 = select_llama_cpp_release_assets(
        LLAMA_CPP_PINNED_ASSETS, system="Linux", machine="x86_64", gpu_backend="cuda", cuda_major=12
    )
    assert [a["name"] for a in l_cuda12] == [
        "llama-b12900-bin-ubuntu-cuda-12.8-x64.tar.gz",
        "cudart-llama-b12900-bin-ubuntu-cuda-12.8-x64.tar.gz",
    ]

    l_arm_cuda13 = select_llama_cpp_release_assets(
        LLAMA_CPP_PINNED_ASSETS, system="Linux", machine="aarch64", gpu_backend="cuda", cuda_major=13
    )
    assert [a["name"] for a in l_arm_cuda13] == [
        "llama-b12900-bin-ubuntu-cuda-13.5-arm64.tar.gz",
        "cudart-llama-b12900-bin-ubuntu-cuda-13.5-arm64.tar.gz",
    ]

    l_vk = select_llama_cpp_release_assets(
        LLAMA_CPP_PINNED_ASSETS, system="Linux", machine="x86_64", gpu_backend="vulkan"
    )
    assert [a["name"] for a in l_vk] == ["llama-b12900-bin-ubuntu-vulkan-x64.tar.gz"]

    l_cpu = select_llama_cpp_release_assets(
        LLAMA_CPP_PINNED_ASSETS, system="Linux", machine="x86_64", gpu_backend="cpu"
    )
    assert [a["name"] for a in l_cpu] == ["llama-b12900-bin-ubuntu-x64.tar.gz"]

    w_cuda12 = select_llama_cpp_release_assets(
        LLAMA_CPP_PINNED_ASSETS, system="Windows", machine="AMD64", gpu_backend="cuda", cuda_major=12
    )
    assert [a["name"] for a in w_cuda12] == [
        "llama-b12900-bin-win-cuda-12.4-x64.zip",
        "cudart-llama-bin-win-cuda-12.4-x64.zip",
    ]

    w_cuda13 = select_llama_cpp_release_assets(
        LLAMA_CPP_PINNED_ASSETS, system="Windows", machine="AMD64", gpu_backend="cuda", cuda_major=13
    )
    assert [a["name"] for a in w_cuda13] == [
        "llama-b12900-bin-win-cuda-13.5-x64.zip",
        "cudart-llama-bin-win-cuda-13.5-x64.zip",
    ]

    w_vk = select_llama_cpp_release_assets(
        LLAMA_CPP_PINNED_ASSETS, system="Windows", machine="AMD64", gpu_backend="vulkan"
    )
    assert [a["name"] for a in w_vk] == ["llama-b12900-bin-win-vulkan-x64.zip"]

    w_cpu = select_llama_cpp_release_assets(
        LLAMA_CPP_PINNED_ASSETS, system="Windows", machine="AMD64", gpu_backend="cpu"
    )
    assert [a["name"] for a in w_cpu] == ["llama-b12900-bin-win-cpu-x64.zip"]


def _make_tar_gz(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for rel_path, content in entries.items():
            info = tarfile.TarInfo(name=rel_path)
            info.size = len(content)
            tf.addfile(info, io.BytesIO(content))
    return buf.getvalue()


def test_setup_robotics_and_local_vlm_offline_mocked(tmp_path: Path) -> None:
    root = tmp_path / "models"

    def _fake_hf_snapshot(repo_id: str, local_dir: str) -> str:
        d = Path(local_dir)
        d.mkdir(parents=True, exist_ok=True)
        (d / "config.json").write_text("{}", encoding="utf-8")
        (d / "model.safetensors").write_bytes(b"safetensors")
        return local_dir

    def _fake_hf_file(repo_id: str, filename: str, local_dir: str) -> str:
        p = Path(local_dir) / filename
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"gguf-bytes")
        return str(p)

    cpu_tgz = _make_tar_gz({"build/bin/llama-server": b"#!/bin/sh\necho ok\n"})
    cuda_tgz = _make_tar_gz({"build/bin/llama-server": b"#!/bin/sh\necho cuda\n"})
    cudart_tgz = _make_tar_gz({"cudart-subdir/libcudart.so.13": b"fake-cudart"})

    def _handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        if "cudart-llama-b12900" in url:
            return httpx.Response(200, content=cudart_tgz)
        if "cuda-13.5" in url:
            return httpx.Response(200, content=cuda_tgz)
        if url.endswith(".tar.gz"):
            return httpx.Response(200, content=cpu_tgz)
        raise AssertionError(f"Unexpected network request: {url}")

    client = httpx.Client(transport=httpx.MockTransport(_handler))

    r1 = setup_autonomy_models(models_root=root, http_client=client, hf_snapshot_fn=_fake_hf_snapshot)
    assert "sam2.1-hiera-small" in r1["downloaded"]
    r2 = setup_autonomy_models(models_root=root, http_client=client, hf_snapshot_fn=_fake_hf_snapshot)
    assert len(r2["downloaded"]) == 0 and len(r2["skipped"]) == 2

    lv = setup_local_vlm(
        "qwen3.5-4b",
        models_root=root,
        hf_download_fn=_fake_hf_file,
        http_client=client,
        system="Linux",
        machine="x86_64",
        gpu_backend="cpu",
    )
    assert lv["preset"] == "qwen3.5-4b"
    assert (root / "local_vlm" / "qwen3.5-4b" / LOCAL_VLM_PRESETS["qwen3.5-4b"].model_file).is_file()
    assert (root / "local_vlm" / "qwen3.5-4b" / "mmproj-F16.gguf").is_file()
    assert (root / "bin" / "build" / "bin" / "llama-server").is_file()

    # Also verify CUDA 2-archive (main + cudart) extraction places libcudart alongside llama-server
    cuda_root = tmp_path / "models_cuda"
    lv_cuda = setup_local_vlm(
        "qwen3.5-4b",
        models_root=cuda_root,
        hf_download_fn=_fake_hf_file,
        http_client=client,
        system="Linux",
        machine="x86_64",
        gpu_backend="cuda",
        cuda_major=13,
    )
    assert lv_cuda["ready"] is True
    assert lv_cuda["model_file"] == "Qwen3.5-4B-UD-Q4_K_XL.gguf"
    assert lv_cuda["mmproj_file"] == "mmproj-F16.gguf"
    assert lv_cuda["downloaded"] == [
        "Qwen3.5-4B-UD-Q4_K_XL.gguf",
        "mmproj-F16.gguf",
        "llama-b12900-bin-ubuntu-cuda-13.5-x64.tar.gz",
        "cudart-llama-b12900-bin-ubuntu-cuda-13.5-x64.tar.gz",
    ]
    llama_bin = cuda_root / "bin" / "build" / "bin" / "llama-server"
    assert llama_bin.is_file()
    assert (llama_bin.parent / "libcudart.so.13").is_file()
    lib_dirs = _collect_posix_lib_dirs(llama_bin, cuda_root / "bin")
    assert str(llama_bin.parent / "cudart-subdir") in lib_dirs


def test_local_openai_provider_coord_formats_verify_and_errors() -> None:
    # 1. Auto coord_format: xyxy for Qwen, yxyx for Gemma; plus <loc_...> tags, code fences, 0..1 scale, and /point fallback
    seen_headers: list[dict] = []
    responses = [
        {"choices": [{"message": {"content": '```json\n{"found": true, "bbox": [100, 200, 400, 600], "confidence": 0.91, "reason": "qwen"}\n```'}}]},
        {"choices": [{"message": {"content": '{"found": true, "bbox_2d": ["<loc_200>", "<loc_100>", "<loc_600>", "<loc_400>"], "confidence": 0.88}'}}]},
        {"choices": [{"message": {"content": '{"found": true, "bbox": null, "point": [0.5, 0.3], "confidence": 0.8}'}}]},
        {"choices": [{"message": {"content": "YES matches red backpack"}}]},
    ]

    def _handler(req: httpx.Request) -> httpx.Response:
        seen_headers.append(dict(req.headers))
        if req.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "qwen3.5:4b"}]})
        return httpx.Response(200, json=responses.pop(0))

    client = httpx.Client(transport=httpx.MockTransport(_handler))

    qwen = LocalOpenAIGroundingProvider(
        base_url="http://127.0.0.1:11434/v1",
        model="qwen3.5:4b",
        api_key="local-secret-tok",
        min_interval_s=0.0,
        http_client=client,
    )
    res_q = qwen.locate_target(_make_jpeg(), "red box")
    assert res_q.found is True
    assert res_q.bbox_norm == (0.1, 0.2, 0.4, 0.6)
    assert seen_headers[-1].get("authorization") == "Bearer local-secret-tok"

    # Gemma auto switches to yxyx ([ymin, xmin, ymax, xmax]) -> (0.1, 0.2, 0.4, 0.6)
    gemma = LocalOpenAIGroundingProvider(
        base_url="http://127.0.0.1:8081/v1",
        model="gemma-4-E2B-it",
        min_interval_s=0.0,
        http_client=client,
    )
    res_g = gemma.locate_target(_make_jpeg(color=(0, 255, 0)), "green box")
    assert res_g.found is True
    assert res_g.bbox_norm == (0.1, 0.2, 0.4, 0.6)

    # 0..1 float point fallback produces 14% synthetic box
    res_pt = qwen.locate_target(_make_jpeg(color=(255, 0, 0)), "marker")
    assert res_pt.found is True and res_pt.used_point_fallback is True
    assert res_pt.point_norm == (0.5, 0.3)

    # Verify target
    vr = qwen.verify_target(_make_jpeg(320, 240), "red backpack")
    assert vr.match is True

    # 2. test_connection classifications (ok + connection_refused + vision_unsupported)
    def _ok_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "qwen3.5:4b"}]})
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    ok_test = LocalOpenAIGroundingProvider(
        base_url="http://127.0.0.1:11434/v1",
        model="qwen3.5:4b",
        min_interval_s=0.0,
        http_client=httpx.Client(transport=httpx.MockTransport(_ok_handler)),
    ).test_connection()
    assert ok_test["ok"] is True

    def _refused(_req: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    ref_test = LocalOpenAIGroundingProvider(
        base_url="http://127.0.0.1:11434/v1",
        model="qwen3.5:4b",
        http_client=httpx.Client(transport=httpx.MockTransport(_refused)),
    ).test_connection()
    assert ref_test["ok"] is False and ref_test["error_kind"] == "connection_refused"


def test_managed_llama_server_command_and_lifecycle_cleanup(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "models"
    bin_dir = root / "bin"
    bin_dir.mkdir(parents=True)
    fake_bin = bin_dir / "llama-server"
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")

    mgr = LocalVlmServerManager(models_root=root)
    cmd = mgr.build_command(
        fake_bin,
        root / "model.gguf",
        root / "mmproj.gguf",
        port=8081,
        ctx_size=4096,
        gpu_layers=99,
        include_reasoning_budget=True,
    )
    assert "--mmproj" in cmd and "--jinja" in cmd and "--reasoning-budget" in cmd and "-ngl" in cmd
    assert "-np" in cmd and cmd[cmd.index("-np") + 1] == "1"
    assert "--image-min-tokens" in cmd and cmd[cmd.index("--image-min-tokens") + 1] == "1024"

    cmd_default = mgr.build_command(fake_bin, root / "model.gguf", root / "mmproj.gguf")
    assert cmd_default[cmd_default.index("--ctx-size") + 1] == "2048"
    assert LocalOpenAIGroundingProvider(base_url="http://127.0.0.1:8081/v1", model="qwen").guard.timeout_s == 60.0

    stopped_calls = 0

    class _FakeProc:
        def poll(self):
            return None

        def terminate(self):
            nonlocal stopped_calls
            stopped_calls += 1

        def wait(self, timeout=None):
            return 0

    mgr._proc = _FakeProc()  # type: ignore[assignment]
    cmm = ControlModeManager(FakeFlight(), event_bus=EventBus(), initial_mode="classic", initial_grounding_provider="local")
    cmm._local_server = mgr
    cmm.set_grounding_provider("moondream")
    assert stopped_calls >= 1
    cmm.close()

    # Non-blocking background startup + ready_waiter gating in LocalOpenAIGroundingProvider
    import threading
    import time

    model_file = root / "model.gguf"
    mmproj_file = root / "mmproj.gguf"
    model_file.write_bytes(b"m")
    mmproj_file.write_bytes(b"p")

    mgr2 = LocalVlmServerManager(models_root=root)

    def _fake_launch(cmd, *, port, timeout_s):
        time.sleep(0.05)
        with mgr2._lock:
            mgr2._proc = _FakeProc()  # type: ignore[assignment]
        return True, ""

    monkeypatch.setattr(mgr2, "_launch_once", _fake_launch)
    t0 = time.monotonic()
    st = mgr2.start(model_file, mmproj_file, wait_ready=False)
    elapsed = time.monotonic() - t0
    assert elapsed < 0.2
    assert st["ready"] is False
    ok, err = mgr2.wait_ready(timeout_s=2.0)
    assert ok is True and err == ""

    # If llama-server stopped after an earlier boot, wait_ready(auto_start=True) automatically recovers
    mgr2.stop()
    assert mgr2.is_running() is False
    ok2, err2 = mgr2.wait_ready(timeout_s=2.0)
    assert ok2 is True and err2 == ""
    assert mgr2.is_running() is True

    # Provider respects failing ready_waiter before touching HTTP
    fail_provider = LocalOpenAIGroundingProvider(
        base_url="http://127.0.0.1:8081/v1",
        model="model.gguf",
        min_interval_s=0.0,
        ready_waiter=lambda _t: (False, "server still booting"),
    )
    res_wait = fail_provider.locate_target(_make_jpeg(), "person")
    assert res_wait.found is False
    assert res_wait.error_kind == "connection_refused"
    assert "server still booting" in (res_wait.error_message or "")
    mgr2.stop()


def test_local_models_http_endpoint_and_readiness_when_local_selected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        "horus.autonomy.models.accelerator_info",
        lambda: {
            "device": "cpu",
            "device_type": "cpu",
            "dtype": "float32",
            "torch_version": "2.8.0",
            "torch_cuda_version": None,
            "cuda_available": False,
            "mps_available": False,
            "gpu_name": None,
            "gpu_total_mb": None,
            "driver_version": None,
            "driver_cuda_version": None,
            "nvidia_gpu_detected": False,
        },
    )
    store = StudioSettingsStore(tmp_path)
    supervisor = StudioSupervisor(settings_store=store, runs_root=tmp_path / "runs")
    supervisor.update_settings({"autonomy_grounding_provider": "local", "autonomy_local_mode": "external"})

    class _DummyCommander:
        settings = None
        event_callback = None
        crew = None

        def bind(self, *a, **kw):
            pass

    app = create_app(_DummyCommander(), token="laptop-tok", studio=supervisor)

    async def _check():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r = await client.get("/api/studio/autonomy/local-models", headers={"Authorization": "Bearer laptop-tok"})
            assert r.status_code == 200
            data = r.json()
            assert "discovered_local_dirs" in data and "presets" in data

            rs = await client.get("/api/studio/settings", headers={"Authorization": "Bearer laptop-tok"})
            assert rs.status_code == 200
            rob = rs.json()["autonomy"]
            assert rob["grounding_provider"] == "local"
            ids = {i["id"] for i in rob["readiness"]["items"]}
            assert "local_external" in ids

    asyncio.run(_check())
    # External local readiness needs no cloud API key
    rd = check_autonomy_readiness(grounding_provider="local", local_mode="external", local_base_url="http://127.0.0.1:11434/v1")
    assert any(i["id"] == "local_external" and i["ok"] for i in rd["items"])
