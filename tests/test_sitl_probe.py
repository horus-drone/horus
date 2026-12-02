"""SITL readiness probes that must not connect to SERIAL0 on Windows (issue #48)."""

from __future__ import annotations

import os
from pathlib import Path
import socket

import pytest

from horus.studio.proc import ManagedProcess  # imports horus.studio before horus.worlds (import cycle)
from horus.world import sitl
from horus.world.sitl import probe_tcp_listener, wait_for_tcp_port
from horus.worlds.base import wait_for_process_port


def _listener() -> socket.socket:
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind(("0.0.0.0", 0))
    server.listen(1)
    return server


def _free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def test_listener_probe_finds_open_port() -> None:
    server = _listener()
    try:
        ok, err = probe_tcp_listener("127.0.0.1", server.getsockname()[1])
        assert ok, err
    finally:
        server.close()


def test_listener_probe_reports_free_port() -> None:
    ok, err = probe_tcp_listener("127.0.0.1", _free_port())
    assert not ok
    assert err


@pytest.mark.skipif(os.name != "nt", reason="the no-connect probe is Windows-only")
def test_listener_probe_never_connects_on_windows() -> None:
    server = _listener()
    try:
        assert probe_tcp_listener("127.0.0.1", server.getsockname()[1])[0]
        server.setblocking(False)
        with pytest.raises(BlockingIOError):
            server.accept()
    finally:
        server.close()


def test_listener_probe_connects_elsewhere(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, int]] = []

    def fake_probe(host: str, port: int, timeout_s: float = 0.5) -> tuple[bool, str | None]:
        calls.append((host, port))
        return True, None

    monkeypatch.setattr(sitl, "probe_tcp_port", fake_probe)
    monkeypatch.setattr(sitl.os, "name", "posix")
    assert probe_tcp_listener("127.0.0.1", 5760) == (True, None)
    assert calls == [("127.0.0.1", 5760)]


def test_wait_helpers_use_the_given_probe(tmp_path: Path) -> None:
    answers = iter([(False, "not yet"), (True, None)])
    seen: list[int] = []

    def probe(host: str, port: int, timeout_s: float = 0.5) -> tuple[bool, str | None]:
        seen.append(port)
        return next(answers)

    assert wait_for_tcp_port("127.0.0.1", 1234, timeout_s=5.0, probe=probe)
    assert seen == [1234, 1234]

    class RunningProc:
        def poll(self) -> int | None:
            return None

    answers = iter([(False, "not yet"), (True, None)])
    seen.clear()
    proc: ManagedProcess = RunningProc()  # type: ignore[assignment]
    wait_for_process_port(proc, "127.0.0.1", 4321, 5.0, tmp_path / "x.log", "SITL", probe=probe)
    assert seen == [4321, 4321]
