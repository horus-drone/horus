"""Unified WorldAdapter protocol, lifecycle context, and shared helpers for HORUS backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
import asyncio
from dataclasses import asdict, dataclass
import logging
import os
from pathlib import Path
import socket
import subprocess
import time
from typing import Any, Mapping

from horus.studio.proc import ManagedProcess, ProcessGroup
from horus.studio.settings import StudioSettingsStore
from horus.world.sitl import probe_tcp_port

logger = logging.getLogger(__name__)


def allocate_loopback_port() -> int:
    """Bind an ephemeral TCP port on 127.0.0.1 and return its port number."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def allocate_udp_port() -> int:
    """Bind an ephemeral UDP port on 127.0.0.1 and return its port number."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def child_log_env(base_env: Mapping[str, str]) -> dict[str, str]:
    """Ensure child processes writing to `.log` files emit plain or JSON logs without ANSI escapes."""
    env = dict(base_env)
    fmt = env.get("HORUS_LOG_FORMAT", "").strip().lower()
    if fmt != "json":
        env["HORUS_LOG_FORMAT"] = "plain"
    return env


def tail_log_lines(log_path: Path, max_lines: int = 15) -> str:
    """Return the last `max_lines` from `log_path`, or an empty string if unreadable."""
    if not log_path.is_file():
        return ""
    try:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(lines[-max_lines:]) if lines else ""


def wait_for_process_port(
    proc: ManagedProcess,
    host: str,
    port: int,
    timeout_s: float,
    log_path: Path,
    label: str,
) -> None:
    """Wait for `proc` to accept TCP connections on `host:port`, failing early if `proc` exits."""
    deadline = time.monotonic() + timeout_s
    last_err: str | None = None
    while True:
        rc = proc.poll()
        if rc is not None:
            tail = tail_log_lines(log_path)
            detail = f"\n{tail}" if tail else ""
            raise RuntimeError(f"{label} exited early with code {rc}.{detail}")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            tail = tail_log_lines(log_path)
            err_note = f" (last probe error: {last_err})" if last_err else ""
            detail = f"\n{tail}" if tail else ""
            raise RuntimeError(f"{label} did not open {host}:{port} within {timeout_s:g}s{err_note}.{detail}")
        ok, err = probe_tcp_port(host, port, timeout_s=min(0.4, remaining))
        if ok:
            return
        last_err = err
        time.sleep(min(0.1, max(0.0, deadline - time.monotonic())))


async def run_external_stop_command(cmd: list[str], cwd: Path) -> None:
    """Run an external simulator teardown command safely with a bounded timeout."""
    try:
        await asyncio.to_thread(
            subprocess.run,
            cmd,
            cwd=str(cwd),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=15,
        )
    except Exception as exc:
        logger.debug("external sim stop note: %s", exc)


@dataclass(frozen=True, slots=True)
class WorldCapabilities:
    """Feature capabilities exposed by a simulator or hardware world backend."""

    mode: str
    title: str
    supports_spectator_3d: bool = False
    supports_gimbal: bool = True
    supports_tof: bool = True
    supports_tiled_map: bool = False
    supports_local_launch: bool = True
    supports_remote_attach: bool = False

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class WorldEndpoints:
    """Standardized connection endpoints returned when a world starts or attaches."""

    mcp_url: str
    mcp_token: str
    target_label: str
    scene: str | None = None
    spectator_url: str | None = None
    mavlink_url: str | None = None
    camera_url: str | None = None
    gimbal_url: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class WorldHealth:
    """Runtime health status reported by an active `WorldAdapter`."""

    ok: bool
    status: str  # running | attached | degraded | stopped
    detail: str = ""

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(slots=True)
class WorldContext:
    """Execution context passed to `WorldAdapter` lifecycle methods."""

    run_id: str
    run_dir: Path
    procs: ProcessGroup
    settings_store: StudioSettingsStore
    cwd: Path


class WorldAdapter(ABC):
    """Unified lifecycle and capability interface for HORUS simulation and hardware worlds."""

    mode: str = ""

    def __init__(self) -> None:
        self._endpoints: WorldEndpoints | None = None

    @abstractmethod
    def capabilities(self) -> WorldCapabilities:
        """Declare supported features for this world backend."""

    @abstractmethod
    async def start(self, ctx: WorldContext, params: Mapping[str, Any]) -> WorldEndpoints:
        """Start or attach to this world and return standardized endpoints."""

    async def stop(self, ctx: WorldContext) -> None:
        """Stop all processes managed for this world and release resources."""
        await asyncio.to_thread(ctx.procs.stop_all)
        self._endpoints = None

    def health(self, ctx: WorldContext) -> WorldHealth:
        """Check whether the world's managed processes are healthy."""
        procs = ctx.procs.processes()
        if not procs:
            if self._endpoints is not None:
                return WorldHealth(ok=True, status="attached", detail="Attached to external Drone board")
            return WorldHealth(ok=False, status="stopped", detail="No active world session")
        exited = [(p.name, p.poll()) for p in procs if p.poll() is not None]
        if exited:
            summary = ", ".join(f"{name}={code}" for name, code in exited)
            return WorldHealth(ok=False, status="degraded", detail=f"Process exited: {summary}")
        return WorldHealth(ok=True, status="running", detail=f"{len(procs)} managed process(es) active")

    def endpoints(self) -> WorldEndpoints | None:
        """Return the last active endpoints for this world, or `None` when stopped."""
        return self._endpoints
