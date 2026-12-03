"""Unified WorldAdapter protocol, lifecycle context, and shared helpers for HORUS backends."""

from __future__ import annotations

from abc import ABC, abstractmethod
import asyncio
from dataclasses import asdict, dataclass
import logging
import os
from pathlib import Path
import shutil
import socket
import subprocess
import time
from typing import Any, Mapping, Sequence

from horus.studio.proc import ManagedProcess, ProcessGroup
from horus.studio.settings import StudioSettingsStore
from horus.world.sitl import probe_tcp_port, sitl_serial_ready

logger = logging.getLogger(__name__)

# Same container name and override as sim/run.sh.
SIM_START_TIMEOUT_S = 900.0
SIM_STOP_TIMEOUT_S = 120.0
DEFAULT_MCP_PORT = 8000


def sim_container_name() -> str:
    """Return the external simulation Docker container name."""
    return os.environ.get("HORUS_SIM_CONTAINER_NAME", "horus-sim")


def allocate_loopback_port() -> int:
    """Bind an ephemeral TCP port on 127.0.0.1 and return its port number."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def is_loopback_port_available(port: int) -> bool:
    """Return True if TCP `127.0.0.1:port` can be bound right now."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        if os.name != "nt":
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            return False
        return True


def _parse_mcp_port(raw: Any, *, source: str) -> int:
    if isinstance(raw, bool):
        raise ValueError(f"{source} must be an integer TCP port between 1 and 65535")
    try:
        port = int(str(raw).strip())
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{source} must be an integer TCP port between 1 and 65535") from exc
    if not (1 <= port <= 65535):
        raise ValueError(f"{source} must be an integer TCP port between 1 and 65535")
    return port


def preferred_mcp_port(params: Mapping[str, Any] | None = None) -> tuple[int, bool]:
    """Return `(port, explicit)` from `params['mcp_port']`, `HORUS_MCP_PORT`, or `DEFAULT_MCP_PORT`."""
    if params is not None:
        raw_param = params.get("mcp_port")
        if raw_param is not None and str(raw_param).strip() != "":
            return _parse_mcp_port(raw_param, source="mcp_port"), True
    env_val = os.environ.get("HORUS_MCP_PORT", "").strip()
    if env_val:
        return _parse_mcp_port(env_val, source="HORUS_MCP_PORT"), True
    return DEFAULT_MCP_PORT, False


def resolve_mcp_port(params: Mapping[str, Any] | None = None) -> int:
    """Resolve a stable loopback TCP port for the Drone board, falling back only if default is busy."""
    port, explicit = preferred_mcp_port(params)
    if is_loopback_port_available(port):
        return port
    if explicit:
        raise RuntimeError(f"Requested MCP port {port} is already in use on 127.0.0.1")
    fallback = allocate_loopback_port()
    logger.warning(
        "Default MCP port %d is already in use; falling back to ephemeral port %d "
        "(set HORUS_MCP_PORT to choose another fixed port).",
        port,
        fallback,
    )
    return fallback


def resolve_mcp_token(ctx: WorldContext, params: Mapping[str, Any] | None = None) -> str:
    """Resolve the Drone board MCP token from params, `HORUS_MCP_TOKEN`, or persisted Studio secrets."""
    raw = str((params or {}).get("mcp_token") or "").strip()
    if raw:
        return raw
    return ctx.settings_store.get_or_create_mcp_token()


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
    *,
    sitl_serial: bool = False,
) -> None:
    """Wait for `proc` to accept TCP connections on `host:port`, failing early if `proc` exits.

    `sitl_serial` marks an ArduPilot SITL `--serialN tcp:<port>:wait` port: on Windows it is
    checked without connecting, because Cygwin SITL exits when that first connection closes (#48).
    """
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
        if sitl_serial:
            ok, err = sitl_serial_ready(host, port, proc.pid, timeout_s=min(0.4, remaining))
        else:
            ok, err = probe_tcp_port(host, port, timeout_s=min(0.4, remaining))
        if ok:
            return
        last_err = err
        time.sleep(min(0.1, max(0.0, deadline - time.monotonic())))


def wait_for_process_exit(proc: ManagedProcess, timeout_s: float) -> int | None:
    """Wait for a short-lived child to exit; `None` when still running at the deadline."""
    deadline = time.monotonic() + timeout_s
    while (code := proc.poll()) is None and time.monotonic() < deadline:
        time.sleep(0.5)
    return code


async def run_external_stop_command(
    cmd: list[str],
    cwd: Path,
    *,
    timeout_s: float = SIM_STOP_TIMEOUT_S,
) -> None:
    """Run an external simulator teardown command safely with a bounded timeout."""
    # run.sh stop waits up to 20 s in `docker stop` alone (~10.7 s on Koko with the board
    # connected); cutting it short leaves an exited horus-sim that blocks the next launch.
    try:
        res = await asyncio.to_thread(
            subprocess.run,
            cmd,
            cwd=str(cwd),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if res.returncode != 0:
            output = ((res.stdout or "") + (res.stderr or ""))[-800:]
            logger.warning("sim/run.sh stop exited with code %s: %s", res.returncode, output)
    except Exception as exc:
        logger.warning("sim/run.sh stop failed: %s", exc)


async def launch_sim_container(
    ctx: WorldContext,
    run_args: Sequence[str],
    mcp_token: str,
    *,
    camera_stream: bool,
) -> list[str]:
    """Start the `horus-sim` world with `sim/run.sh start`, then its Drone board.

    `run.sh start` brings up the world and SITL only: the board is a separate
    `docker exec ... horus-mcp` with the session token (as `scripts/demo.sh` does). The
    Gazebo camera stream starts once the board holds SITL's link, since the lockstep world
    only runs then.
    """
    run_sh = ctx.cwd / "sim" / "run.sh"
    if not run_sh.is_file():
        raise RuntimeError("sim/run.sh not found; run HORUS from the repo checkout or use Attach mode.")
    if shutil.which("docker") is None:
        raise RuntimeError("Docker CLI not found on PATH; build the image with ./sim/run.sh build or use Attach mode.")

    ctx.run_dir.mkdir(parents=True, exist_ok=True)
    stop_cmd = ["bash", str(run_sh), "stop"]
    start_log = ctx.run_dir / "sim_start.log"
    start = ctx.procs.spawn(
        "sim_start",
        ["bash", str(run_sh), "start", *run_args],
        cwd=str(ctx.cwd),
        log_path=str(start_log),
    )
    # A generated 1.2 km world takes minutes before run.sh returns.
    code = await asyncio.to_thread(wait_for_process_exit, start, SIM_START_TIMEOUT_S)
    if code is None:
        raise RuntimeError(
            f"sim/run.sh start did not finish within {SIM_START_TIMEOUT_S:.0f}s\n{tail_log_lines(start_log)}"
        )
    if code != 0:
        raise RuntimeError(f"sim/run.sh start exited with code {code}\n{tail_log_lines(start_log)}")

    container = sim_container_name()
    board_log = ctx.run_dir / "mcp.log"
    # The token reaches the container through the environment, never the command line.
    # PYTHONPATH=/horus runs the mounted checkout, not the copy baked into the image.
    board = ctx.procs.spawn(
        "sim_mcp",
        [
            "docker",
            "exec",
            "--workdir",
            "/horus",
            "--env",
            "PYTHONPATH=/horus",
            "--env",
            "PYTHONDONTWRITEBYTECODE=1",
            "--env",
            "HORUS_MCP_TOKEN",
            container,
            "/opt/horus-venv/bin/horus-mcp",
        ],
        cwd=str(ctx.cwd),
        env=child_log_env({**os.environ, "HORUS_MCP_TOKEN": mcp_token}),
        log_path=str(board_log),
    )
    await asyncio.to_thread(
        wait_for_process_port,
        board,
        "127.0.0.1",
        8000,
        120.0,
        board_log,
        f"Drone board (horus-mcp in {container})",
    )
    if camera_stream:
        ctx.procs.spawn(
            "sim_camera",
            ["bash", str(ctx.cwd / "sim" / "scripts" / "enable_camera_stream.sh"), container],
            cwd=str(ctx.cwd),
            log_path=str(ctx.run_dir / "camera_stream.log"),
        )
    return stop_cmd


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
