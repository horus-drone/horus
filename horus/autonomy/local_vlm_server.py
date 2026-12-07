"""Managed local OpenAI-compatible `llama-server` lifecycle for built-in VLM spotting."""

from __future__ import annotations

import atexit
import logging
import os
import subprocess
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import httpx

from horus.autonomy.local_models import find_llama_server_binary, resolve_bin_dir

logger = logging.getLogger(__name__)


def _collect_posix_lib_dirs(binary: Path, bin_dir: Path) -> list[str]:
    """Collect `binary.parent`, `bin_dir`, and any nested directories containing `.so` files."""
    seen: set[str] = set()
    ordered: list[str] = []

    def _add(p: Path) -> None:
        key = str(p)
        if key not in seen:
            seen.add(key)
            ordered.append(key)

    _add(binary.parent)
    _add(bin_dir)
    for root in (binary.parent, bin_dir):
        if not root.is_dir():
            continue
        extra_dirs: set[Path] = set()
        for pattern in ("*.so", "*.so.*"):
            for match in root.rglob(pattern):
                if match.is_file() or match.is_symlink():
                    extra_dirs.add(match.parent)
        for d in sorted(extra_dirs, key=lambda p: str(p)):
            _add(d)
    return ordered


class LocalVlmServerManager:
    """Starts, health-checks, and cleanly terminates a managed `llama-server` subprocess."""

    def __init__(self, models_root: Path | str | None = None) -> None:
        self._models_root = models_root
        self._lock = threading.RLock()
        self._proc: subprocess.Popen[str] | None = None
        self._port: int = 8081
        self._model_path: str | None = None
        self._mmproj_path: str | None = None
        self._binary_path: str | None = None
        self._logs: deque[str] = deque(maxlen=120)
        self._log_thread: threading.Thread | None = None
        self._ready_event = threading.Event()
        self._startup_error: str | None = None
        self._startup_thread: threading.Thread | None = None
        atexit.register(self.stop)

    @property
    def base_url(self) -> str:
        with self._lock:
            return f"http://127.0.0.1:{self._port}/v1"

    def is_running(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    def _drain_logs(self, proc: subprocess.Popen[str]) -> None:
        if proc.stdout is None:
            return
        try:
            for line in proc.stdout:
                cleaned = line.rstrip()
                if cleaned:
                    with self._lock:
                        self._logs.append(cleaned)
        except Exception:
            pass

    def build_command(
        self,
        binary: Path,
        model_path: Path,
        mmproj_path: Path,
        *,
        port: int = 8081,
        ctx_size: int = 2048,
        gpu_layers: int = 99,
        include_reasoning_budget: bool = True,
        include_image_min_tokens: bool = True,
    ) -> list[str]:
        cmd = [
            str(binary),
            "-m",
            str(model_path),
            "--mmproj",
            str(mmproj_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(int(port)),
            "--ctx-size",
            str(int(ctx_size)),
            "-np",
            "1",
            "--jinja",
        ]
        if include_image_min_tokens:
            cmd.extend(["--image-min-tokens", "1024"])
        if include_reasoning_budget:
            cmd.extend(["--reasoning-budget", "0"])
        cmd.extend(["-ngl", str(int(gpu_layers))])
        return cmd

    def _launch_once(
        self,
        cmd: list[str],
        *,
        port: int,
        timeout_s: float,
    ) -> tuple[bool, str]:
        env = os.environ.copy()
        if os.name == "posix":
            lib_dirs = _collect_posix_lib_dirs(Path(cmd[0]), resolve_bin_dir(self._models_root))
            existing_ld = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = os.pathsep.join(
                [*lib_dirs, existing_ld] if existing_ld else lib_dirs
            )

        with self._lock:
            self._logs.clear()
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=env,
            )
            self._proc = proc
            self._log_thread = threading.Thread(
                target=self._drain_logs, args=(proc,), name="horus-llama-server-logs", daemon=True
            )
            self._log_thread.start()

        health_url = f"http://127.0.0.1:{int(port)}/health"
        deadline = time.monotonic() + float(timeout_s)
        with httpx.Client(timeout=1.5) as client:
            while time.monotonic() < deadline:
                with self._lock:
                    if self._proc is not proc:
                        return False, "llama-server stopped during startup"
                if proc.poll() is not None:
                    time.sleep(0.05)
                    tail = "\n".join(self._logs)
                    return False, tail
                try:
                    resp = client.get(health_url)
                    if resp.status_code == 200:
                        return True, ""
                except Exception:
                    pass
                time.sleep(0.2)
        return False, "Timed out waiting for llama-server /health"

    def _boot_and_probe(
        self,
        binary: Path,
        m_path: Path,
        mm_path: Path,
        *,
        port: int,
        gpu_layers: int,
        ctx_size: int,
        timeout_s: float,
    ) -> tuple[bool, str]:
        use_reasoning_budget = True
        use_image_min_tokens = True
        cmd = self.build_command(
            binary,
            m_path,
            mm_path,
            port=port,
            ctx_size=ctx_size,
            gpu_layers=gpu_layers,
            include_reasoning_budget=use_reasoning_budget,
            include_image_min_tokens=use_image_min_tokens,
        )
        ok, err_detail = self._launch_once(cmd, port=port, timeout_s=timeout_s)
        if not ok and ("reasoning-budget" in err_detail.lower() or "image-min-tokens" in err_detail.lower()):
            if "reasoning-budget" in err_detail.lower():
                use_reasoning_budget = False
            if "image-min-tokens" in err_detail.lower():
                use_image_min_tokens = False
            logger.info(
                "Retrying llama-server without unsupported flags (reasoning_budget=%s, image_min_tokens=%s).",
                use_reasoning_budget,
                use_image_min_tokens,
            )
            self.stop()
            cmd_compat = self.build_command(
                binary,
                m_path,
                mm_path,
                port=port,
                ctx_size=ctx_size,
                gpu_layers=gpu_layers,
                include_reasoning_budget=use_reasoning_budget,
                include_image_min_tokens=use_image_min_tokens,
            )
            ok, err_detail = self._launch_once(cmd_compat, port=port, timeout_s=timeout_s)

        if ok:
            with self._lock:
                self._startup_error = None
                self._ready_event.set()
            return True, ""

        msg = f"Failed to start llama-server: {err_detail[-400:] if err_detail else 'unknown error'}"
        with self._lock:
            self._startup_error = msg
            self._ready_event.clear()
        self.stop()
        with self._lock:
            self._startup_error = msg
        logger.warning("%s", msg)
        return False, msg

    def start(
        self,
        model_path: Path | str,
        mmproj_path: Path | str,
        *,
        port: int = 8081,
        gpu_layers: int = 99,
        ctx_size: int | None = None,
        timeout_s: float = 120.0,
        wait_ready: bool = True,
    ) -> dict[str, Any]:
        eff_ctx = int(ctx_size if ctx_size is not None else (os.environ.get("HORUS_LOCAL_VLM_CTX_SIZE") or "2048"))
        m_path = Path(model_path)
        mm_path = Path(mmproj_path)
        if not m_path.is_file():
            raise FileNotFoundError(f"Local VLM model file not found: {m_path}")
        if not mm_path.is_file():
            raise FileNotFoundError(f"Local VLM multimodal projector (`mmproj`) missing: {mm_path}")

        binary = find_llama_server_binary(self._models_root)
        if binary is None:
            raise FileNotFoundError(
                "llama-server executable not found in ./models/bin/ or on PATH. Run `horus setup --local-vlm`."
            )

        with self._lock:
            already_booting = self._startup_thread is not None and self._startup_thread.is_alive()
            if (
                (self.is_running() or already_booting)
                and self._model_path == str(m_path)
                and self._mmproj_path == str(mm_path)
                and self._port == int(port)
            ):
                if wait_ready:
                    boot_thread = self._startup_thread
                else:
                    return self.status()
            else:
                boot_thread = None
                self.stop()
                self._port = int(port)
                self._model_path = str(m_path)
                self._mmproj_path = str(mm_path)
                self._binary_path = str(binary)
                self._startup_error = None
                self._ready_event.clear()

        if wait_ready and boot_thread is not None:
            ok, err = self.wait_ready(timeout_s=timeout_s, auto_start=False)
            if not ok:
                raise RuntimeError(err)
            return self.status()

        if wait_ready:
            ok, err = self._boot_and_probe(
                binary,
                m_path,
                mm_path,
                port=port,
                gpu_layers=gpu_layers,
                ctx_size=eff_ctx,
                timeout_s=timeout_s,
            )
            if not ok:
                raise RuntimeError(err)
            return self.status()

        logger.info("Starting managed llama.cpp server in background on 127.0.0.1:%s...", int(port))
        t = threading.Thread(
            target=self._boot_and_probe,
            args=(binary, m_path, mm_path),
            kwargs={
                "port": port,
                "gpu_layers": gpu_layers,
                "ctx_size": eff_ctx,
                "timeout_s": timeout_s,
            },
            name="horus-llama-server-boot",
            daemon=True,
        )
        with self._lock:
            self._startup_thread = t
        t.start()
        return self.status()

    def wait_ready(self, timeout_s: float = 120.0, *, auto_start: bool = True) -> tuple[bool, str]:
        with self._lock:
            if self._ready_event.is_set() and self.is_running():
                return True, ""
            boot_thread = self._startup_thread
            err = self._startup_error
            m_path = self._model_path
            mm_path = self._mmproj_path
            port = self._port

        if (boot_thread is None or not boot_thread.is_alive()) and auto_start and m_path and mm_path:
            if find_llama_server_binary(self._models_root) is not None and Path(m_path).is_file() and Path(mm_path).is_file():
                try:
                    self.start(
                        m_path,
                        mm_path,
                        port=port,
                        timeout_s=max(float(timeout_s), 120.0),
                        wait_ready=False,
                    )
                except Exception as exc:
                    return False, str(exc)
                with self._lock:
                    boot_thread = self._startup_thread

        if boot_thread is not None and boot_thread.is_alive():
            self._ready_event.wait(timeout=max(0.1, float(timeout_s)))

        with self._lock:
            if self._ready_event.is_set() and self.is_running():
                return True, ""
            return False, self._startup_error or err or "Managed llama-server is not ready"

    def stop(self) -> None:
        with self._lock:
            proc = self._proc
            self._proc = None
            self._ready_event.clear()
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=2.0)
        except Exception:
            pass

    def status(self) -> dict[str, Any]:
        with self._lock:
            running = self._proc is not None and self._proc.poll() is None
            return {
                "running": running,
                "ready": self._ready_event.is_set() and running,
                "startup_error": self._startup_error,
                "port": self._port,
                "base_url": f"http://127.0.0.1:{self._port}/v1",
                "binary_path": self._binary_path,
                "model_path": self._model_path,
                "mmproj_path": self._mmproj_path,
                "log_tail": list(self._logs)[-8:],
            }
