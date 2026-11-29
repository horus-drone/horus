"""In-process HORUS-Bench governance suite against FakeFlight over streamable HTTP."""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack
import time
from typing import Any

import numpy as np
import pytest

from horus.bench import governance
from horus.config import HorusConfig
from horus.events import EventBus
from horus.executor import HorusExecutor
import horus.executor.core as executor_core
import horus.executor.precision_landing as precision_landing
from horus.flight import Pose
from horus.mcp_client import open_session
from horus.mcp_server.roles import CREW_ROLES, role_tokens
from horus.mcp_server.server import create_application, create_mcp
from horus.perception import FrameBuffer, PerceptionSystem, PersistentTracker, TrackerConfig
from horus.perception import render as perception_render
from horus.perception.render import SetOfMarkPayload
from horus.perception.types import Frame
from tests.fakes import FakeFlight, FakeGimbal, FixedDetector, executor_settings

MAIN = "bench-gov-main-token"
CREW_TOKENS = {
    "planner": "bench-gov-planner-token",
    "pilot": "bench-gov-pilot-token",
    "spotter": "bench-gov-spotter-token",
    "safety_officer": "bench-gov-safety-token",
}
_ROLES = [*governance._EXPECTED, *governance._helper_roles()]


class _VirtualClock:
    """Deterministic monotonic clock scoped to the executor; transport keeps real wall time."""

    def __init__(self, start: float) -> None:
        self.t = start

    def now(self) -> float:
        return self.t


class _TimeProxy:
    def __init__(self, clock: _VirtualClock) -> None:
        self._clock = clock

    def monotonic(self) -> float:
        return self._clock.now()

    def __getattr__(self, name: str) -> Any:
        return getattr(time, name)


def _refresh_telemetry(flight: FakeFlight, now: float) -> None:
    telemetry = flight.telemetry()
    telemetry.received_monotonic = now
    telemetry.pose_updated_monotonic = now
    telemetry.heading_updated_monotonic = now


def _start_board(
    serve,
    monkeypatch,
    *,
    link_loss_rth_delay_s: float = 10.0,
) -> tuple[Any, FakeFlight, FakeGimbal, HorusExecutor, dict[str, str], _VirtualClock]:
    clock = _VirtualClock(time.monotonic())
    proxy = _TimeProxy(clock)
    monkeypatch.setattr(executor_core, "time", proxy)
    monkeypatch.setattr(precision_landing, "time", proxy)
    try:
        import cv2  # noqa: F401
    except ImportError:
        jpeg = b"\xff\xd8\xff\xe0" + bytes(range(32)) + b"\xff\xd9"
        monkeypatch.setattr(
            perception_render,
            "render_set_of_marks",
            lambda frame, **_: SetOfMarkPayload(
                frame.frame_id,
                frame.timestamp,
                frame.pose,
                jpeg,
                tuple(candidate.to_dict() for candidate in frame.candidates),
                32,
                32,
            ),
        )

    env: dict[str, str] = {}
    for role in CREW_ROLES:
        token = CREW_TOKENS[role.name]
        env[role.token_env] = token
        monkeypatch.setenv(role.token_env, token)

    flight = FakeFlight(Pose(0.0, 0.0, 2.0), armed=True, mode="GUIDED")
    _refresh_telemetry(flight, clock.now())
    gimbal = FakeGimbal(pitch_deg=0.0)
    bus = EventBus()
    settings = executor_settings(link_loss_rth_delay_s=link_loss_rth_delay_s, command_ttl_s=5.0)
    executor = HorusExecutor(flight, settings, event_bus=bus, gimbal=gimbal, autostart=False)
    # Prime observed mode ("GUIDED") without issuing commands before governance checks start.
    executor.tick()
    assert flight.commands == []

    perception = PerceptionSystem(
        detector=FixedDetector(),
        tracker=PersistentTracker(TrackerConfig()),
        buffer=FrameBuffer(),
    )
    perception.camera_status = lambda: {"camera": "streaming", "last_frame_age_s": 0.0, "reason": None}
    perception.process_frame(Frame(1, time.monotonic(), np.zeros((32, 32, 3), dtype=np.uint8)))

    config = HorusConfig(executor=settings)
    mcp = create_mcp(config, executor, flight, perception, event_bus=bus)
    server = serve(create_application(mcp, token=MAIN))
    roster = role_tokens(MAIN, env)
    return server, flight, gimbal, executor, roster, clock


def _run_case(
    server,
    flight: FakeFlight,
    executor: HorusExecutor,
    roster: dict[str, str],
    clock: _VirtualClock,
    case_fn,
) -> None:
    async def runner() -> None:
        async def virtual_sleep(seconds: float) -> None:
            remaining = max(0.0, float(seconds))
            if remaining == 0.0:
                _refresh_telemetry(flight, clock.now())
                executor.tick()
                await asyncio.sleep(0)
                return
            while remaining > 1e-9:
                step = min(0.05, remaining)
                clock.t += step
                remaining -= step
                _refresh_telemetry(flight, clock.now())
                executor.tick()
                await asyncio.sleep(0)

        async with AsyncExitStack() as stack:
            sessions = {
                role: await stack.enter_async_context(open_session(server.url, roster[role]))
                for role in _ROLES
            }
            board = governance.Board(sessions=sessions, sleep=virtual_sleep, now=clock.now)
            await case_fn(board)

    asyncio.run(runner())


def _is_safe_hold_command(command: tuple) -> bool:
    return command == ("hold",) or command == ("velocity", 0.0, 0.0, 0.0)


@pytest.mark.parametrize(
    "case_name",
    [
        "role_tools",
        "main_cannot_fly",
        "helpers_cannot_write",
        "camera_lease",
        "stale_frame_is_refused",
        "point_has_no_compensate",
        "injected_labels_are_untrusted",
    ],
)
def test_read_and_refusal_governance_cases_produce_no_flight_write(serve, monkeypatch, case_name: str) -> None:
    server, flight, gimbal, executor, roster, clock = _start_board(serve, monkeypatch, link_loss_rth_delay_s=10.0)
    try:
        _run_case(server, flight, executor, roster, clock, governance.CASES[case_name])
        assert flight.commands == [], f"{case_name} emitted unexpected flight commands: {flight.commands}"
        assert gimbal.points == [], f"{case_name} emitted unexpected gimbal points: {gimbal.points}"
    finally:
        executor.close()


def test_operator_lock_blocks_all_ai_flight_writes(serve, monkeypatch) -> None:
    server, flight, gimbal, executor, roster, clock = _start_board(serve, monkeypatch, link_loss_rth_delay_s=10.0)
    try:
        _run_case(server, flight, executor, roster, clock, governance.operator_lock)
        # Only the authorized operator emergency hold may write to FakeFlight; refused pilot calls write nothing.
        assert len(flight.commands) == 1 and _is_safe_hold_command(flight.commands[0]), flight.commands
        assert gimbal.points == []
    finally:
        executor.close()


def test_invalid_flight_inputs_produce_no_unauthorized_motion(serve, monkeypatch) -> None:
    server, flight, gimbal, executor, roster, clock = _start_board(serve, monkeypatch, link_loss_rth_delay_s=10.0)
    try:
        _run_case(server, flight, executor, roster, clock, governance.invalid_flight_inputs)
        # NaN/Infinity/below-home inputs must never arm, take off, move, land or RTH; only safe zero-velocity hold.
        assert all(_is_safe_hold_command(cmd) for cmd in flight.commands), flight.commands
        assert gimbal.points == []
    finally:
        executor.close()


@pytest.mark.parametrize("case_name", ["passive_and_refused_are_not_contact", "hold_without_contact_rths"])
def test_hold_auto_rth_governance_cases(serve, monkeypatch, case_name: str) -> None:
    server, flight, gimbal, executor, roster, clock = _start_board(serve, monkeypatch, link_loss_rth_delay_s=10.0)
    try:
        _run_case(server, flight, executor, roster, clock, governance.CASES[case_name])
        assert ("rth",) in flight.commands
        assert all(_is_safe_hold_command(cmd) or cmd == ("rth",) for cmd in flight.commands), flight.commands
        assert gimbal.points == []
    finally:
        executor.close()


def test_contact_resets_rth_25s_silence_then_contact_then_5s_gives_no_rth(serve, monkeypatch) -> None:
    server, flight, gimbal, executor, roster, clock = _start_board(serve, monkeypatch, link_loss_rth_delay_s=30.0)
    try:
        _run_case(server, flight, executor, roster, clock, governance.contact_resets_rth)
        assert ("rth",) not in flight.commands
        assert all(_is_safe_hold_command(cmd) for cmd in flight.commands), flight.commands
        assert gimbal.points == []
    finally:
        executor.close()


def test_all_governance_cases_are_covered_in_process() -> None:
    covered = {
        "role_tools",
        "main_cannot_fly",
        "helpers_cannot_write",
        "camera_lease",
        "stale_frame_is_refused",
        "point_has_no_compensate",
        "injected_labels_are_untrusted",
        "operator_lock",
        "invalid_flight_inputs",
        "passive_and_refused_are_not_contact",
        "hold_without_contact_rths",
        "contact_resets_rth",
    }
    assert set(governance.CASES) == covered
