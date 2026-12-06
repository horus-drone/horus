"""SITL readiness checks must not connect to SERIAL0 on Windows (#48).

Cygwin ArduCopter SITL exits as soon as its first SERIAL0 client disconnects, so a
connect-and-close probe kills it. On Windows HORUS reads the TCP listener table instead.
"""

from __future__ import annotations

import os
from pathlib import Path
import socket
import sys
import textwrap
import time

import pytest

from horus.world.sitl import SitlProcess, sitl_serial_ready
import horus.studio  # noqa: F401  (first: horus.worlds.base alone imports in a circle through it)
from horus.worlds.base import wait_for_process_port

windows_only = pytest.mark.skipif(os.name != "nt", reason="the listener-table check is Windows-only")


def _listener() -> socket.socket:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    sock.listen(1)
    sock.settimeout(0.5)
    return sock


def _was_connected_to(sock: socket.socket) -> bool:
    try:
        conn, _ = sock.accept()
    except (socket.timeout, TimeoutError):
        return False
    conn.close()
    return True


class _Proc:
    """The part of ManagedProcess that wait_for_process_port uses: a live process with a pid."""

    def __init__(self, pid: int | None) -> None:
        self.pid = pid

    def poll(self) -> int | None:
        return None


@windows_only
def test_sitl_serial_ready_reads_the_listener_table_of_the_given_process() -> None:
    with _listener() as sock:
        port = sock.getsockname()[1]
        assert sitl_serial_ready("127.0.0.1", port, os.getpid())[0] is True
        assert sitl_serial_ready("127.0.0.1", port, os.getpid() + 4)[0] is False
        assert not _was_connected_to(sock)
    assert sitl_serial_ready("127.0.0.1", port, os.getpid())[0] is False


@windows_only
def test_waiting_for_sitl_serial0_never_connects_to_it(tmp_path: Path) -> None:
    with _listener() as sock:
        port = sock.getsockname()[1]
        wait_for_process_port(
            _Proc(os.getpid()), "127.0.0.1", port, 3.0, tmp_path / "sitl.log", "ArduCopter SITL", sitl_serial=True
        )
        assert not _was_connected_to(sock)


def _fake_sitl(tmp_path: Path, body: str) -> list[str]:
    script = tmp_path / "fake_sitl.py"
    script.write_text(textwrap.dedent(body), encoding="utf-8")
    # The base interpreter: a Windows venv's python.exe is a launcher whose child owns the sockets,
    # while the readiness check looks for the started process's own pid, as with ArduCopter.exe.
    return [getattr(sys, "_base_executable", sys.executable), str(script)]


def _sitl(tmp_path: Path, argv: list[str], monkeypatch: pytest.MonkeyPatch, port: int) -> SitlProcess:
    proc = SitlProcess(tmp_path / "run", sitl_binary=Path(sys.executable), mavlink_port=port)
    proc.sitl_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(proc, "build_command", lambda: (argv, proc.sitl_dir))
    return proc


def test_sitl_process_start_fails_fast_when_sitl_exits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    proc = _sitl(tmp_path, _fake_sitl(tmp_path, "raise SystemExit(3)\n"), monkeypatch, port=1)
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="exited early with code 3"):
        proc.start(timeout_s=20.0)
    assert time.monotonic() - started < 10.0


@windows_only
def test_sitl_process_start_waits_without_connecting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    with socket.socket() as free:
        free.bind(("127.0.0.1", 0))
        port = free.getsockname()[1]
    seen = tmp_path / "seen.txt"
    argv = _fake_sitl(
        tmp_path,
        f"""
        import socket
        sock = socket.socket()
        sock.bind(("127.0.0.1", {port}))
        sock.listen(1)
        sock.settimeout(3.0)
        try:
            sock.accept()
            result = "connected"
        except OSError:
            result = "untouched"
        open({str(seen)!r}, "w").write(result)
        """,
    )
    proc = _sitl(tmp_path, argv, monkeypatch, port=port)
    try:
        proc.start(timeout_s=10.0)
        deadline = time.monotonic() + 8.0
        while not seen.exists() and time.monotonic() < deadline:
            time.sleep(0.1)
        assert seen.read_text() == "untouched"
    finally:
        proc.stop()
