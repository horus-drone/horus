"""Direct cross-platform ArduCopter SITL launcher (no sim_vehicle.py / MAVProxy)."""

from __future__ import annotations

import importlib.resources
import os
from pathlib import Path
import shutil
import socket
import struct
import subprocess
import time
from typing import Sequence

from horus.bootstrap import resolve_sitl_binary

_INDOOR_OR_OUTDOOR = {
    "indoor_sar": "indoor",
    "indoor": "indoor",
    "forest_sar": "outdoor",
    "urban_plaza": "outdoor",
    "procedural": "outdoor",
    "outdoor": "outdoor",
}


def _packaged_parm(name: str) -> str:
    """Read a packaged ArduPilot ``.parm`` fragment (falling back to repo config/ardupilot)."""
    try:
        resource = importlib.resources.files("horus.world").joinpath("data", "ardupilot", name)
        if resource.is_file():
            return resource.read_text(encoding="utf-8")
    except Exception:
        pass
    repo_fallback = Path(__file__).resolve().parents[2] / "config" / "ardupilot" / name
    if repo_fallback.is_file():
        return repo_fallback.read_text(encoding="utf-8")
    raise FileNotFoundError(f"ArduPilot parameter fragment {name!r} not found")


def resolve_default_parm(sitl_default_parm: Path | None, output_dir: Path) -> Path:
    """Return ``copter-default.parm`` path (from bundle or packaged fallback copied into ``output_dir``)."""
    if sitl_default_parm is not None and sitl_default_parm.is_file():
        return sitl_default_parm
    target = output_dir / "copter-default.parm"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(_packaged_parm("copter-default.parm"), encoding="utf-8")
    return target


def compose_sitl_parms(
    profile: str,
    output_path: Path,
    *,
    extra_lines: Sequence[str] = (),
) -> Path:
    """Compose ``sitl-overrides.parm`` from packaged fragments plus JSON-physics defaults."""
    slot = _INDOOR_OR_OUTDOOR.get(profile, "outdoor")
    parts = [
        _packaged_parm("common.parm").rstrip(),
        "",
        _packaged_parm(f"{slot}.parm").rstrip(),
        "",
        "# Built-in 3D JSON lockstep defaults",
        "LOG_DISARMED 0",
        "FRAME_CLASS 1",
        "FRAME_TYPE 1",
        "SIM_RATE_HZ 800",
        "PRX_FILT 0",
    ]
    if extra_lines:
        parts.extend(["", *extra_lines])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(parts) + "\n", encoding="utf-8")
    return output_path


def probe_tcp_port(host: str, port: int, timeout_s: float = 0.5) -> tuple[bool, str | None]:
    """Attempt one TCP connect to ``host:port`` and return ``(ok, error_detail)``."""
    connect_timeout = min(1.0, max(0.2, float(timeout_s)))
    try:
        # Use direct AF_INET socket for IPv4 literals to bypass getaddrinfo / IPv6 ambiguity.
        socket.inet_aton(host)
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.settimeout(connect_timeout)
            sock.connect((host, int(port)))
            return True, None
        finally:
            sock.close()
    except OSError as exc:
        if exc.errno is None:
            # inet_aton rejected a hostname; fall back to create_connection
            try:
                with socket.create_connection((host, int(port)), timeout=connect_timeout):
                    return True, None
            except OSError as conn_exc:
                return False, f"{type(conn_exc).__name__}: {conn_exc}"
        return False, f"{type(exc).__name__}: {exc}"


def _windows_tcp_listeners() -> set[tuple[int, int]]:
    """``(port, pid)`` of every listening IPv4/IPv6 TCP socket, from the Windows listener table."""
    import ctypes
    from ctypes import wintypes

    get_table = ctypes.WinDLL("iphlpapi").GetExtendedTcpTable
    listener_table = 3  # TCP_TABLE_OWNER_PID_LISTENER
    insufficient_buffer = 122
    # (address family, row size, offset of the port, offset of the owning pid) of
    # MIB_TCPROW_OWNER_PID and MIB_TCP6ROW_OWNER_PID.
    layouts = ((socket.AF_INET, 24, 8, 20), (socket.AF_INET6, 56, 20, 52))
    listeners: set[tuple[int, int]] = set()
    for family, row_size, port_at, pid_at in layouts:
        size = wintypes.DWORD(0)
        buffer = ctypes.create_string_buffer(0)
        for _ in range(4):
            result = get_table(buffer, ctypes.byref(size), False, int(family), listener_table, 0)
            if result != insufficient_buffer:
                break
            buffer = ctypes.create_string_buffer(size.value)
        if result != 0:
            raise OSError(f"GetExtendedTcpTable failed with {result}")
        (count,) = struct.unpack_from("<I", buffer, 0)
        for row in range(count):
            base = 4 + row * row_size
            (port_word,) = struct.unpack_from("<I", buffer, base + port_at)
            (pid,) = struct.unpack_from("<I", buffer, base + pid_at)
            listeners.add((socket.ntohs(port_word & 0xFFFF), pid))
    return listeners


def sitl_serial_args(mavlink_port: int, range_port: int) -> list[str]:
    """SITL serial ports: the Drone board on SERIAL1, the range bridge on SERIAL2, SERIAL0 off.

    Cygwin ArduCopter SITL (Windows) calls ``exit(0)`` when a TCP client on SERIAL0 disconnects
    (ArduPilot ``AP_HAL_SITL/UARTDriver.cpp``), so a Drone board reconnect would end SITL (#53).
    Other ports have no such exit. SERIAL1 defaults to MAVLink2; it is only taken over when
    ``SIM_ADSB_COUNT`` is 0 or more (default -1), which HORUS never sets.
    """
    return [
        "--serial0",
        "none:serial0",
        "--serial1",
        f"tcp:{int(mavlink_port)}:wait",
        "--serial2",
        f"tcp:{int(range_port)}",
    ]


def sitl_serial_ready(host: str, port: int, pid: int | None, timeout_s: float = 0.25) -> tuple[bool, str | None]:
    """Whether SITL process ``pid`` accepts connections on its ``--serialN tcp:<port>:wait`` port.

    On Windows this reads the TCP listener table and never connects: Cygwin SITL exits when a
    SERIAL0 client disconnects (#48, #53), and the check should not depend on which port the
    Drone board uses. Elsewhere it is one connect probe.
    """
    if os.name != "nt":
        return probe_tcp_port(host, port, timeout_s=timeout_s)
    if pid is None:
        return False, "SITL has no process id yet"
    try:
        listening = (int(port), int(pid)) in _windows_tcp_listeners()
    except OSError as exc:
        return False, f"{type(exc).__name__}: {exc}"
    return (True, None) if listening else (False, f"pid {pid} is not listening on tcp:{port}")


def wait_for_tcp_port(host: str, port: int, timeout_s: float = 30.0) -> bool:
    """Poll until ``host:port`` accepts a TCP connection or ``timeout_s`` expires."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        ok, _ = probe_tcp_port(host, port, timeout_s=0.25)
        if ok:
            return True
        time.sleep(0.1)
    return False


class SitlProcess:
    """Managed direct ``arducopter`` / ``ArduCopter.exe`` subprocess in an isolated directory."""

    def __init__(
        self,
        run_dir: Path,
        *,
        scene: str = "indoor_sar",
        mavlink_port: int = 5760,
        range_port: int = 5763,
        json_address: str = "127.0.0.1",
        json_port_out: int | None = None,
        json_port_in: int | None = None,
        home: tuple[float, float, float, float] = (-35.363262, 149.165237, 584.0, 0.0),
        sitl_binary: Path | None = None,
        default_parm: Path | None = None,
        new_session: bool = True,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.sitl_dir = self.run_dir / "sitl"
        self.scene = scene
        self.mavlink_port = int(mavlink_port)
        self.range_port = int(range_port)
        self.json_address = json_address
        self.json_port_out = int(json_port_out) if json_port_out is not None else None
        self.json_port_in = int(json_port_in) if json_port_in is not None else None
        self.home = home
        self._sitl_binary = sitl_binary
        self._default_parm = default_parm
        self._new_session = bool(new_session)
        self._process: subprocess.Popen[bytes] | None = None
        self._log_handle: object | None = None

    def build_command(self) -> tuple[list[str], Path]:
        """Prepare parameters in ``sitl_dir`` and return ``(argv, cwd)``."""
        self.sitl_dir.mkdir(parents=True, exist_ok=True)
        if self._sitl_binary is None:
            binary, bundle_parm = resolve_sitl_binary()
        else:
            binary = self._sitl_binary
            bundle_parm = self._default_parm or (binary.parent / "copter-default.parm")
        default_parm = resolve_default_parm(
            self._default_parm if self._default_parm is not None else bundle_parm,
            self.sitl_dir,
        )
        overrides = compose_sitl_parms(self.scene, self.sitl_dir / "sitl-overrides.parm")
        home_str = f"{self.home[0]},{self.home[1]},{self.home[2]},{self.home[3]}"
        argv = [
            str(binary),
            "-S",
            "-I0",
            "--home",
            home_str,
            "--model",
            f"JSON:{self.json_address}",
        ]
        if self.json_port_out is not None:
            argv.extend(["--sim-port-out", str(self.json_port_out)])
        if self.json_port_in is not None:
            argv.extend(["--sim-port-in", str(self.json_port_in)])
        argv.extend([
            "--speedup",
            "1",
            "--slave",
            "0",
            "--defaults",
            f"{default_parm},{overrides}",
            *sitl_serial_args(self.mavlink_port, self.range_port),
        ])
        return argv, self.sitl_dir

    def start(self, *, wait_ready: bool = True, timeout_s: float = 30.0) -> subprocess.Popen[bytes]:
        if self._process is not None and self._process.poll() is None:
            return self._process
        argv, cwd = self.build_command()
        log_path = self.sitl_dir / "sitl.log"
        log_file = log_path.open("wb")
        self._log_handle = log_file
        popen_kwargs: dict[str, object] = {}
        if os.name == "posix" and self._new_session:
            popen_kwargs["start_new_session"] = True
        self._process = subprocess.Popen(
            argv,
            cwd=str(cwd),
            stdout=log_file,
            stderr=subprocess.STDOUT,
            **popen_kwargs,  # type: ignore[arg-type]
        )
        if wait_ready:
            self._wait_for_mavlink_port(self._process, timeout_s)
        return self._process

    def _wait_for_mavlink_port(self, process: subprocess.Popen[bytes], timeout_s: float) -> None:
        """Wait until SITL listens on the Drone board's MAVLink port (without connecting on Windows); fail fast if it exits."""
        deadline = time.monotonic() + timeout_s
        while True:
            code = process.poll()
            if code is not None:
                self.stop()
                raise RuntimeError(f"SITL exited early with code {code}; see {self.sitl_dir / 'sitl.log'}")
            if sitl_serial_ready("127.0.0.1", self.mavlink_port, process.pid)[0]:
                return
            if time.monotonic() >= deadline:
                self.stop()
                raise RuntimeError(
                    f"SITL did not open MAVLink tcp:127.0.0.1:{self.mavlink_port} within {timeout_s:g}s"
                )
            time.sleep(0.1)

    def poll(self) -> int | None:
        return None if self._process is None else self._process.poll()

    def stop(self, timeout_s: float = 5.0) -> None:
        proc, self._process = self._process, None
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=2.0)
        handle, self._log_handle = self._log_handle, None
        if handle is not None:
            try:
                handle.close()  # type: ignore[attr-defined]
            except Exception:
                pass
