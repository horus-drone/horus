"""Drone board roles over the real streamable-HTTP transport: each bearer token sees and calls only
its role's tools (horus.mcp_server.roles)."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time

import httpx
import pytest

from horus.config import HorusConfig, MapSettings
from horus.event_log import JsonlEventLog
from horus.events import EventBus
from horus.executor import ExecutorState, HorusExecutor
from horus.flight import Pose
from horus.mcp_client import call_json, open_session, tool_text
from horus.mcp_server.server import create_application, create_mcp
from horus.mcp_server.roles import (
    FLIGHT_AUTHORITY_TOOLS,
    HELPER_ALLOWED,
    HELPER_EXCLUDED,
    HELPER_SLOTS,
    AUTONOMY_TOOLS,
    helper_role_name,
    helper_token,
    role_tokens,
)
from tests.fakes import FakeFlight, FakeGimbal, executor_settings, write_height_map

MAIN, PLANNER = "main-secret-token", "planner-secret-token"
PILOT, SPOTTER, SAFETY = "pilot-secret-token", "spotter-secret-token", "safety-secret-token"
PLANNER_TOOLS = {"get_state", "get_map", "find_place", "get_area_map", "mark_place", "plan_route"}
PILOT_TOOLS = FLIGHT_AUTHORITY_TOOLS | {
    "get_state", "get_map", "get_link_status",
    "get_frame", "get_raw_frame", "list_candidates", "get_candidate_motion",
    "list_region_watches", "get_task_status", "wait_for_task", "wait_for_event",
}
SPOTTER_TOOLS = {
    "look", "get_state", "get_map", "get_link_status",
    "get_frame", "get_raw_frame", "list_candidates", "get_candidate_motion",
    "list_region_watches", "get_task_status", "wait_for_task", "wait_for_event",
    "point", "set_vocabulary", "watch_region", "remove_region_watch",
}
SAFETY_TOOLS = {
    "get_state", "get_map", "get_link_status", "get_frame", "list_candidates",
    "get_candidate_motion", "list_region_watches", "get_task_status", "wait_for_task",
    "wait_for_event", "find_place", "get_area_map",
}
# The built-in test values, one per role; the caller picks which the board is started with.
CREW_TOKENS = {
    "planner": PLANNER, "pilot": PILOT, "spotter": SPOTTER, "safety_officer": SAFETY,
}
CREW_ENV = {
    "planner": "HORUS_MCP_PLANNER_TOKEN",
    "pilot": "HORUS_MCP_PILOT_TOKEN",
    "spotter": "HORUS_MCP_SPOTTER_TOKEN",
    "safety_officer": "HORUS_MCP_SAFETY_OFFICER_TOKEN",
}
PLANNER_REFUSAL = ("refused for drone board role planner: its tools are "
                   "find_place, get_area_map, get_map, get_state, mark_place, plan_route")
PLANNER_HELPER = helper_token(PLANNER, "planner", 1)
PLANNER_GRANDCHILD = helper_token(PLANNER_HELPER, "planner/1", 2)
HELPER_TOOLS = PLANNER_TOOLS & HELPER_ALLOWED


class _Executor:
    def __init__(self):
        self.contacts = 0

    def note_supervisor_contact(self):
        self.contacts += 1

    def get_state(self):
        return {"state": "idle"}


def _board(serve, monkeypatch, mcp, tokens: dict[str, str] | None = None):
    """Serve the board with the crew roles in ``tokens`` (planner only when None)."""
    chosen = {"planner": PLANNER} if tokens is None else tokens
    for role, env in CREW_ENV.items():
        monkeypatch.delenv(env, raising=False)
    for role, token in chosen.items():
        monkeypatch.setenv(CREW_ENV[role], token)
    return serve(create_application(mcp, token=MAIN))


def _session(url: str, token: str, work):
    async def run():
        async with open_session(url, token) as session:
            return await work(session)

    return asyncio.run(run())


async def _tool_names(session) -> set[str]:
    return {tool.name for tool in (await session.list_tools()).tools}


def test_each_role_lists_only_its_tools_and_the_planner_plans(serve, monkeypatch, tmp_path):
    heights = write_height_map(tmp_path / "heights", lambda n, e: 0.0, [(0, 0)])
    mcp = create_mcp(HorusConfig(map=MapSettings(heights_path=str(heights))), _Executor(),
                     FakeFlight(Pose(10.0, 10.0, 20.0)), None)
    board = _board(serve, monkeypatch, mcp)

    main_tools = _session(board.url, MAIN, _tool_names)
    assert _session(board.url, PLANNER, _tool_names) == PLANNER_TOOLS
    assert "plan_route" not in main_tools
    assert PLANNER_TOOLS - {"plan_route"} | {"goto", "take_off", "look", "operator_emergency", "operator_release"} <= main_tools

    route = _session(board.url, PLANNER, lambda s: call_json(
        s, "plan_route", {"north_m": 100.0, "east_m": 100.0, "altitude_m": 20.0}))
    assert route["waypoints"] == [{"north_m": 10.0, "east_m": 10.0, "up_m": 20.0},
                                  {"north_m": 100.0, "east_m": 100.0, "up_m": 20.0}]


def test_the_planner_is_refused_every_other_tool_and_the_main_token_plan_route(serve, monkeypatch):
    flight = FakeFlight()
    board = _board(serve, monkeypatch, create_mcp(HorusConfig(), _Executor(), flight, None))

    async def refusals(session):
        texts = {}
        for name, arguments in (("goto", {"pose": {"north_m": 5.0, "east_m": 0.0, "up_m": 5.0}}),
                                ("take_off", {"altitude_m": 5.0}), ("get_frame", {}), ("operator_release", {}),
                                ("operator_emergency", {"action": "land"}), ("no_such_tool", {})):
            result = await session.call_tool(name, arguments)
            assert result.isError, name
            texts[name] = tool_text(result)
        return texts

    for name, text in _session(board.url, PLANNER, refusals).items():
        assert text == f"{name} {PLANNER_REFUSAL}"
    assert flight.commands == []

    async def plan(session):
        return await session.call_tool("plan_route", {"north_m": 1.0, "east_m": 1.0, "altitude_m": 20.0})

    result = _session(board.url, MAIN, plan)
    assert result.isError
    assert tool_text(result) == "plan_route refused for drone board role main: it is a crew tool (planner)"


def test_without_a_planner_token_the_board_has_no_planner_role_and_logs_no_token(serve, monkeypatch, caplog):
    mcp = create_mcp(HorusConfig(), _Executor(), FakeFlight(), None)
    with caplog.at_level(logging.INFO, logger="horus.mcp_server.server"):
        board = _board(serve, monkeypatch, mcp, tokens={})
        with_planner = _board(serve, monkeypatch, create_mcp(HorusConfig(), _Executor(), FakeFlight(), None))
        with_pilot = _board(
            serve, monkeypatch, create_mcp(HorusConfig(), _Executor(), FakeFlight(), None), FULL_CREW)
    messages = [
        record.getMessage() for record in caplog.records if record.name == "horus.mcp_server.server"
    ]
    assert messages == [
        "Drone board roles: main",
        "Drone board flight authority: main (no pilot configured: the main token flies)",
        "Drone board roles: main, planner (helpers 1-8, depth 1-2)",
        "Drone board flight authority: main (no pilot configured: the main token flies)",
        "Drone board roles: main, planner (helpers 1-8, depth 1-2), "
        "pilot (helpers 1-8, depth 1-2), spotter (helpers 1-8, depth 1-2), "
        "safety_officer (helpers 1-8, depth 1-2)",
        "Drone board flight authority: pilot (the commander keeps no flight tool)",
    ]

    initialize = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
        "protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}}
    headers = {"Accept": "application/json, text/event-stream", "Authorization": f"Bearer {PLANNER}"}
    assert httpx.post(board.url, json=initialize, headers=headers).status_code == 401
    assert httpx.post(with_planner.url, json=initialize, headers=headers).status_code == 200
    helper_headers = {
        "Accept": "application/json, text/event-stream",
        "Authorization": f"Bearer {PLANNER_HELPER}",
    }
    assert httpx.post(board.url, json=initialize, headers=helper_headers).status_code == 401
    assert httpx.post(with_planner.url, json=initialize, headers=helper_headers).status_code == 200
    pilot_headers = {
        "Accept": "application/json, text/event-stream",
        "Authorization": f"Bearer {PILOT}",
    }
    assert httpx.post(with_planner.url, json=initialize, headers=pilot_headers).status_code == 401
    assert httpx.post(with_pilot.url, json=initialize, headers=pilot_headers).status_code == 200
    assert "get_state" in _session(board.url, MAIN, _tool_names)


def test_the_planner_cannot_lift_an_operator_emergency(serve, monkeypatch):
    flight = FakeFlight()
    executor = HorusExecutor(flight, executor_settings(), autostart=False)
    try:
        board = _board(serve, monkeypatch, create_mcp(HorusConfig(), executor, flight, None))
        assert _session(board.url, MAIN, lambda s: call_json(s, "operator_emergency", {"action": "rth"}))["state"] == "RTH"

        async def try_to_take_over(session):
            for name, arguments in (("operator_release", {}), ("hold", {}), ("land", {}),
                                    ("operator_emergency", {"action": "hold"}), ("take_off", {"altitude_m": 3.0})):
                result = await session.call_tool(name, arguments)
                assert result.isError and tool_text(result) == f"{name} {PLANNER_REFUSAL}"
            return await call_json(session, "get_state")

        assert _session(board.url, PLANNER, try_to_take_over)["operator_lock"] == "rth"
        assert flight.commands[-1] == ("rth",)
    finally:
        executor.close()


def test_planner_calls_count_as_ai_contact_for_link_loss(serve, monkeypatch):
    settings = executor_settings(link_loss_rth_delay_s=2.0)
    flight = FakeFlight()
    executor = HorusExecutor(flight, settings, event_bus=EventBus())  # its own control thread ticks
    try:
        board = _board(serve, monkeypatch, create_mcp(HorusConfig(executor=settings), executor, flight, None))
        executor.hold()

        async def keep_asking(session):
            started = time.monotonic()
            while time.monotonic() - started < 4.5:  # more than twice the delay
                await call_json(session, "get_state")
                await asyncio.sleep(0.4)

        _session(board.url, PLANNER, keep_asking)
        assert executor.state == ExecutorState.HOLDING and ("rth",) not in flight.commands

        # The same hold with nobody calling returns home after the delay.
        time.sleep(2.5)
        assert executor.state == ExecutorState.RTH
    finally:
        executor.close()


def test_crew_records_carry_their_role_and_a_refused_call_is_recorded_but_not_contact(serve, monkeypatch, tmp_path):
    executor, flight, log = _Executor(), FakeFlight(), tmp_path / "events.jsonl"
    board = _board(serve, monkeypatch, create_mcp(HorusConfig(), executor, flight, None, event_log=JsonlEventLog(log)))
    goto = {"pose": {"north_m": 5.0, "east_m": 0.0, "up_m": 5.0}}

    _session(board.url, MAIN, lambda s: call_json(s, "get_state"))
    _session(board.url, PLANNER, lambda s: call_json(s, "get_state"))
    contacts = executor.contacts
    refused = _session(board.url, PLANNER, lambda s: s.call_tool("goto", goto))
    main_refused = _session(board.url, MAIN, lambda s: s.call_tool("plan_route", {"north_m": 1.0, "east_m": 1.0}))

    assert refused.isError and main_refused.isError
    # Neither refusal reached a tool or counted as AI contact.
    assert executor.contacts == contacts and flight.commands == []
    main_call, planner_call, planner_goto, main_plan = [
        json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    # Main-token records keep their old fields plus the board's monotonic call time.
    assert set(main_call) == {"timestamp", "monotonic_s", "tool", "args", "result", "latency_ms", "state_snapshot"}
    assert main_call["tool"] == "get_state" and json.loads(main_call["result"])["state"] == "idle"
    assert planner_call["role"] == "planner" and planner_call["tool"] == "get_state"
    assert {key: planner_call[key] for key in ("tool", "result")} == {key: main_call[key] for key in ("tool", "result")}
    assert planner_goto["role"] == "planner" and planner_goto["tool"] == "goto"
    assert planner_goto["args"] == {"positional": [], "named": goto}
    assert planner_goto["result"] == {"error_type": "ToolError", "error": f"goto {PLANNER_REFUSAL}"}
    assert "role" not in main_plan and main_plan["tool"] == "plan_route"
    assert main_plan["result"]["error"] == "plan_route refused for drone board role main: it is a crew tool (planner)"


def test_helper_tokens_are_derived_per_slot_and_never_equal_a_role_token():
    tokens = role_tokens(MAIN, {"HORUS_MCP_PLANNER_TOKEN": PLANNER})
    assert tokens["planner"] == PLANNER
    assert tokens["planner/1"] == PLANNER_HELPER
    slot_tokens = {tokens[helper_role_name("planner", slot)] for slot in range(1, HELPER_SLOTS + 1)}
    assert len(slot_tokens) == HELPER_SLOTS
    assert PLANNER_HELPER not in (tokens["main"], PLANNER)
    # No member token, no helper roles: nothing to derive.
    assert role_tokens(MAIN, {}) == {"main": MAIN}


def test_a_grandchild_helper_has_the_same_reduced_tools_and_is_not_contact(
    serve, monkeypatch, tmp_path,
):
    executor, flight, log = _Executor(), FakeFlight(), tmp_path / "events.jsonl"
    board = _board(serve, monkeypatch, create_mcp(
        HorusConfig(), executor, flight, None, event_log=JsonlEventLog(log)))

    assert _session(board.url, PLANNER_GRANDCHILD, _tool_names) == HELPER_TOOLS
    assert _session(board.url, PLANNER_GRANDCHILD, lambda session: call_json(session, "get_state"))
    assert executor.contacts == 0
    record = json.loads(log.read_text(encoding="utf-8").splitlines()[0])
    assert record["role"] == "planner" and record["agent"] == "planner/1/2"
    assert record["tool"] == "get_state"

    refused = _session(
        board.url, PLANNER_GRANDCHILD,
        lambda session: session.call_tool("goto", {"pose": {"north_m": 5.0, "east_m": 0.0, "up_m": 5.0}}))
    assert refused.isError
    assert "drone board role planner/1/2" in tool_text(refused)
    assert flight.commands == []


def test_a_helper_lists_its_parents_role_without_writing_moving_or_operator_tools(serve, monkeypatch):
    board = _board(serve, monkeypatch, create_mcp(HorusConfig(), _Executor(), FakeFlight(), None))

    assert _session(board.url, PLANNER_HELPER, _tool_names) == HELPER_TOOLS
    assert HELPER_TOOLS == {"get_state", "get_map", "find_place", "get_area_map", "plan_route"}
    assert "mark_place" not in HELPER_TOOLS
    assert {"look", "goto", "land", "operator_emergency", "operator_release", "cancel"} <= HELPER_EXCLUDED
    assert HELPER_EXCLUDED.isdisjoint(HELPER_TOOLS)


def test_every_tool_the_board_registers_is_classified_for_helpers(serve, monkeypatch):
    """The helper rule is fail-closed: a new tool reaches no helper, but it must still be put in
    HELPER_ALLOWED or HELPER_EXCLUDED so no tool leaks by being forgotten."""
    board = _board(serve, monkeypatch, create_mcp(HorusConfig(), _Executor(), FakeFlight(), None))
    # The main token sees every tool except the crew-only ones, which the planner lists.
    registered = _session(board.url, MAIN, _tool_names) | _session(board.url, PLANNER, _tool_names)

    unclassified = registered - HELPER_ALLOWED - HELPER_EXCLUDED
    assert not unclassified, (
        f"the board registers {', '.join(sorted(unclassified))}: name each in "
        "horus/mcp_server/roles.py, HELPER_ALLOWED when a helper may call it, HELPER_EXCLUDED "
        "when it may not"
    )
    # This board runs Classic mode, so list_tools hides the Autonomous Vision Mode tools; the board still
    # registers them, and every one must already be classified for the fail-closed helper rule.
    classified = HELPER_ALLOWED | HELPER_EXCLUDED
    assert not (classified - registered) - AUTONOMY_TOOLS, "a classified tool is not registered"
    assert not (HELPER_ALLOWED & HELPER_EXCLUDED), "a tool is either a helper's or not"


def test_a_helper_is_refused_every_writing_moving_and_operator_tool(serve, monkeypatch):
    flight = FakeFlight()
    board = _board(serve, monkeypatch, create_mcp(HorusConfig(), _Executor(), flight, None))
    expected = "find_place, get_area_map, get_map, get_state, plan_route"

    async def refusals(session):
        texts = {}
        for name in ("mark_place", "goto", "look", "take_off", "operator_release", "operator_emergency"):
            result = await session.call_tool(name, {})
            assert result.isError, name
            texts[name] = tool_text(result)
        return texts

    texts = _session(board.url, PLANNER_HELPER, refusals)
    assert texts == {
        name: f"{name} refused for drone board role planner/1: its tools are {expected}"
        for name in texts
    }
    assert flight.commands == []


def test_a_helper_record_carries_role_and_agent_path_and_never_counts_as_contact(
    serve, monkeypatch, tmp_path,
):
    executor, flight, log = _Executor(), FakeFlight(), tmp_path / "events.jsonl"
    board = _board(serve, monkeypatch, create_mcp(
        HorusConfig(), executor, flight, None, event_log=JsonlEventLog(log)))

    _session(board.url, PLANNER_HELPER, lambda session: call_json(session, "get_state"))
    contacts = executor.contacts
    refused = _session(
        board.url, PLANNER_HELPER,
        lambda session: session.call_tool("goto", {"pose": {"north_m": 5.0, "east_m": 0.0, "up_m": 5.0}}))
    assert refused.isError
    # Neither a helper's call nor its refusal is AI contact.
    assert executor.contacts == contacts == 0

    call, refused_record = [
        json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert call["role"] == "planner" and call["agent"] == "planner/1"
    assert call["tool"] == "get_state"
    assert refused_record["role"] == "planner" and refused_record["agent"] == "planner/1"
    assert refused_record["tool"] == "goto"


def test_the_commanders_own_wait_events_on_the_main_token_counts_as_contact(serve, monkeypatch):
    executor = _Executor()
    board = _board(serve, monkeypatch, create_mcp(HorusConfig(), executor, FakeFlight(), None))
    before = executor.contacts

    _session(board.url, MAIN, lambda session: call_json(
        session, "wait_events", {"after_id": 0, "timeout_s": 0.05}))

    # The design relies on this to keep a long delegated job from tripping link-loss RTH.
    assert executor.contacts > before


def test_a_passive_display_read_still_does_not_count_as_contact(serve, monkeypatch):
    executor = _Executor()
    board = _board(serve, monkeypatch, create_mcp(HorusConfig(), executor, FakeFlight(), None))
    before = executor.contacts

    _session(board.url, MAIN, lambda session: call_json(session, "get_state", {"passive": True}))

    assert executor.contacts == before


# --- Phase 9: pilot, spotter, safety officer and the camera lease -------------------------------

FULL_CREW = dict(CREW_TOKENS)


def test_each_crew_role_lists_only_its_tools(serve, monkeypatch):
    board = _board(
        serve, monkeypatch, create_mcp(HorusConfig(), _Executor(), FakeFlight(), None), FULL_CREW)

    assert _session(board.url, PILOT, _tool_names) == PILOT_TOOLS
    assert _session(board.url, SPOTTER, _tool_names) == SPOTTER_TOOLS
    assert _session(board.url, SAFETY, _tool_names) == SAFETY_TOOLS
    # The spotter points the camera but cannot fly; the safety officer only reads.
    assert "look" in SPOTTER_TOOLS
    assert (FLIGHT_AUTHORITY_TOOLS - {"look"}).isdisjoint(SPOTTER_TOOLS)
    assert FLIGHT_AUTHORITY_TOOLS.isdisjoint(SAFETY_TOOLS) and "look" not in SAFETY_TOOLS
    assert "operator_emergency" not in PILOT_TOOLS | SPOTTER_TOOLS | SAFETY_TOOLS


def test_only_the_control_app_can_replace_flight_moves(serve, monkeypatch):
    flight = FakeFlight()
    executor = HorusExecutor(flight, executor_settings(), autostart=False)
    try:
        board = _board(serve, monkeypatch, create_mcp(HorusConfig(), executor, flight, None), FULL_CREW)
        arguments = {"action": "turn", "arguments": {"by_deg": 45}, "ttl_s": 5}
        for role, token in (*CREW_TOKENS.items(), ("planner/1", PLANNER_HELPER)):
            async def check(session):
                assert "operator_command" not in await _tool_names(session)
                return await session.call_tool("operator_command", arguments)

            result = _session(board.url, token, check)
            assert result.isError and f"refused for drone board role {role}:" in tool_text(result)

        assert "operator_command" in _session(board.url, MAIN, _tool_names)
        task = _session(board.url, MAIN, lambda s: call_json(s, "operator_command", arguments))
        assert task["status"] == "queued"
        assert task["requested_target"] == {"by_deg": 45.0}
        assert executor.get_task_status(task["task_id"]) == task
    finally:
        executor.close()


def test_each_roles_helpers_get_only_its_read_only_tools(serve, monkeypatch):
    board = _board(
        serve, monkeypatch, create_mcp(HorusConfig(), _Executor(), FakeFlight(), None), FULL_CREW)

    pilot_helper = helper_token(PILOT, "pilot", 1)
    spotter_helper = helper_token(SPOTTER, "spotter", 1)
    safety_helper = helper_token(SAFETY, "safety_officer", 1)
    assert _session(board.url, pilot_helper, _tool_names) == PILOT_TOOLS & HELPER_ALLOWED
    assert FLIGHT_AUTHORITY_TOOLS.isdisjoint(_session(board.url, pilot_helper, _tool_names))
    assert _session(board.url, spotter_helper, _tool_names) == SPOTTER_TOOLS & HELPER_ALLOWED
    assert _session(board.url, safety_helper, _tool_names) == SAFETY_TOOLS & HELPER_ALLOWED

    async def refused(session, name, arguments):
        return await session.call_tool(name, arguments)

    for helper, names in (
        (pilot_helper, ("take_off", "look", "cancel", "set_camera_owner")),
        (spotter_helper, ("look", "point", "watch_region", "goto")),
        (safety_helper, ("look", "take_off", "cancel", "mark_place", "operator_release")),
    ):
        for name in names:
            result = _session(board.url, helper, lambda s, n=name: refused(s, n, {}))
            assert result.isError, (helper, name)
            assert tool_text(result).startswith(name + " refused for drone board role ")


def test_a_configured_pilot_is_the_only_flight_writer(serve, monkeypatch):
    flight, executor = FakeFlight(), None
    executor = HorusExecutor(flight, executor_settings(), autostart=False)
    try:
        board = _board(serve, monkeypatch, create_mcp(HorusConfig(), executor, flight, None), FULL_CREW)
        main_tools = _session(board.url, MAIN, _tool_names)
        pilot_tools = _session(board.url, PILOT, _tool_names)

        assert FLIGHT_AUTHORITY_TOOLS.isdisjoint(main_tools)
        assert FLIGHT_AUTHORITY_TOOLS <= pilot_tools
        assert {"get_state", "get_map", "set_camera_owner", "operator_emergency", "operator_release"} <= main_tools

        refused = _session(board.url, MAIN, lambda s: s.call_tool("hold", {}))
        assert refused.isError and tool_text(refused).endswith("it is a crew tool (pilot)")
        refused = _session(board.url, MAIN, lambda s: s.call_tool(
            "cancel", {"task_id": "whatever"}))
        assert refused.isError and "it is a crew tool (pilot)" in tool_text(refused)
        assert flight.commands == []

        result = _session(board.url, PILOT, lambda s: call_json(s, "hold", {}))
        assert result["state"] == "HOLDING" and flight.commands[-1] == ("hold",)
    finally:
        executor.close()


def test_without_a_pilot_the_main_token_flies(serve, monkeypatch):
    flight, gimbal = FakeFlight(), FakeGimbal(pitch_deg=0.0)
    executor = HorusExecutor(flight, executor_settings(), gimbal=gimbal, autostart=False)
    try:
        board = _board(serve, monkeypatch, create_mcp(HorusConfig(), executor, flight, None),
                       {"planner": PLANNER})
        assert FLIGHT_AUTHORITY_TOOLS <= _session(board.url, MAIN, _tool_names)
        result = _session(board.url, MAIN, lambda s: call_json(s, "hold", {}))
        assert result["state"] == "HOLDING" and flight.commands[-1] == ("hold",)
        # With no pilot the main role is the camera's first owner and points it as today.
        state = _session(board.url, MAIN, lambda s: call_json(s, "get_state"))
        assert state["camera_lease"]["owner"] == "main"
        looked = _session(board.url, MAIN, lambda s: call_json(s, "look", {"pitch_deg": -25.0}))
        assert looked["pitch_deg"] == -25.0 and gimbal.points == [(-25.0, 0.0)]
    finally:
        executor.close()


def test_the_pilot_leads_the_camera_and_a_handover_names_the_holder(serve, monkeypatch):
    flight, gimbal = FakeFlight(), FakeGimbal(pitch_deg=0.0)
    executor = HorusExecutor(flight, executor_settings(), gimbal=gimbal, autostart=False)
    try:
        board = _board(serve, monkeypatch, create_mcp(HorusConfig(), executor, flight, None), FULL_CREW)
        state = _session(board.url, PILOT, lambda s: call_json(s, "get_state"))
        assert state["camera_lease"] == {
            "owner": "pilot", "leg": "", "since": None, "preempted_by": None}

        looked = _session(board.url, PILOT, lambda s: call_json(s, "look", {"pitch_deg": -10.0}))
        assert looked["pitch_deg"] == -10.0
        refused = _session(board.url, SPOTTER, lambda s: s.call_tool("look", {"pitch_deg": -90.0}))
        assert refused.isError and "held by pilot" in tool_text(refused)
        assert gimbal.points == [(-10.0, 0.0)]

        granted = _session(board.url, MAIN, lambda s: call_json(
            s, "set_camera_owner", {"owner": "spotter", "leg": "search"}))
        assert granted["owner"] == "spotter" and granted["previous_owner"] == "pilot"
        case = _session(board.url, PILOT, lambda s: s.call_tool("look", {"pitch_deg": -20.0}))
        assert case.isError and "held by spotter (search)" in tool_text(case)
        # The commander points no camera while a pilot is configured.
        commander = _session(board.url, MAIN, lambda s: s.call_tool("look", {"pitch_deg": -20.0}))
        assert commander.isError and "it is a crew tool (pilot, spotter)" in tool_text(commander)
        assert gimbal.points == [(-10.0, 0.0)]

        parked = _session(board.url, MAIN, lambda s: call_json(s, "set_camera_owner", {"owner": "none"}))
        assert parked["owner"] == "none" and parked["previous_owner"] == "spotter"
        refused = _session(board.url, SPOTTER, lambda s: s.call_tool("look", {"pitch_deg": -90.0}))
        assert refused.isError and "parked" in tool_text(refused)
        bad = _session(board.url, MAIN, lambda s: s.call_tool("set_camera_owner", {"owner": "main"}))
        assert bad.isError and "may not point it" in tool_text(bad)
        assert gimbal.points == [(-10.0, 0.0)]
    finally:
        executor.close()


def test_precision_landing_and_the_operator_lock_outrank_the_lease(serve, monkeypatch):
    flight, gimbal = FakeFlight(), FakeGimbal(pitch_deg=0.0)
    executor = HorusExecutor(flight, executor_settings(), gimbal=gimbal, autostart=False)
    try:
        board = _board(serve, monkeypatch, create_mcp(HorusConfig(), executor, flight, None), FULL_CREW)
        _session(board.url, MAIN, lambda s: call_json(
            s, "set_camera_owner", {"owner": "spotter", "leg": "search"}))

        _session(board.url, MAIN, lambda s: call_json(s, "operator_emergency", {"action": "hold"}))
        refused = _session(board.url, SPOTTER, lambda s: s.call_tool("look", {"pitch_deg": -30.0}))
        assert refused.isError and "operator emergency hold in effect" in tool_text(refused)
        state = _session(board.url, MAIN, lambda s: call_json(s, "get_state"))
        assert state["camera_lease"]["preempted_by"] == "operator_lock"
        _session(board.url, MAIN, lambda s: call_json(s, "operator_release", {}))

        # An AI RTH hands the camera to precision landing; the lease keeps its owner.
        _session(board.url, PILOT, lambda s: call_json(s, "rth", {}))
        refused = _session(board.url, SPOTTER, lambda s: s.call_tool("look", {"pitch_deg": -30.0}))
        assert refused.isError and "RTH/LAND owns the camera" in tool_text(refused)
        state = _session(board.url, MAIN, lambda s: call_json(s, "get_state"))
        assert state["camera_lease"]["owner"] == "spotter"
        assert state["camera_lease"]["preempted_by"] == "precision_landing"
        assert gimbal.points == []

        # The next AI move ends precision control; the lease's owner may point again.
        executor.submit_skill("goto", {"pose": {"north_m": 2.0, "east_m": 0.0, "up_m": 2.0}})
        executor.tick()
        looked = _session(board.url, SPOTTER, lambda s: call_json(s, "look", {"pitch_deg": -15.0}))
        assert looked["pitch_deg"] == -15.0
        state = _session(board.url, MAIN, lambda s: call_json(s, "get_state"))
        assert state["camera_lease"]["preempted_by"] is None
    finally:
        executor.close()


def test_the_lease_check_and_write_are_one_step():
    """Without the mutex a look could pass its check, wait, and write after the handover."""
    from types import SimpleNamespace

    from horus.mcp_server.lease import CameraLease
    from horus.mcp_server.roles import ROLE_SCOPE_KEY, RolePolicy

    policy = RolePolicy(configured=frozenset({"main", "pilot", "spotter"}), main_denied=frozenset())

    def actor(role):
        request = SimpleNamespace(scope={ROLE_SCOPE_KEY: role})
        context = SimpleNamespace(request_context=SimpleNamespace(request=request))
        return SimpleNamespace(get_context=lambda: context)

    lease = CameraLease()
    entered, release = threading.Event(), threading.Event()
    outcome = {}

    def look():
        with lease.held():
            outcome["actor"] = lease.require(actor("pilot"), policy)
            entered.set()
            assert release.wait(10.0)
            outcome["written"] = True

    def handover():
        outcome["handover"] = lease.transfer("spotter", "search", policy)

    looker = threading.Thread(target=look)
    looker.start()
    assert entered.wait(10.0)
    hander = threading.Thread(target=handover)
    hander.start()
    hander.join(0.3)
    assert hander.is_alive(), "a handover ran between a look's check and its write"
    release.set()
    looker.join(10.0)
    hander.join(10.0)
    assert outcome["actor"] == "pilot" and outcome["written"] is True
    assert outcome["handover"]["owner"] == "spotter"
    assert lease.owner(policy) == "spotter"
    with lease.held():
        with pytest.raises(RuntimeError, match="held by spotter"):
            lease.require(actor("pilot"), policy)


class _BlockingGimbal(FakeGimbal):
    """Holds a look inside its gimbal write until the test releases it."""

    def __init__(self) -> None:
        super().__init__(pitch_deg=0.0)
        self.entered = threading.Event()
        self.release = threading.Event()

    def point(self, pitch_deg: float, yaw_deg: float = 0.0) -> None:
        self.entered.set()
        if not self.release.wait(10.0):
            raise RuntimeError("the test never released the gimbal")
        super().point(pitch_deg, yaw_deg)


def test_a_handover_waits_for_a_look_in_flight(serve, monkeypatch):
    """The lease check and the gimbal write are one step: a handover cannot slip between them."""
    flight, gimbal = FakeFlight(), _BlockingGimbal()
    executor = HorusExecutor(flight, executor_settings(), gimbal=gimbal, autostart=False)
    try:
        board = _board(serve, monkeypatch, create_mcp(HorusConfig(), executor, flight, None), FULL_CREW)
        outcome: dict[str, object] = {}

        looker = threading.Thread(
            target=lambda: outcome.update(pilot=_session(
                board.url, PILOT, lambda s: s.call_tool("look", {"pitch_deg": -5.0}))))
        looker.start()
        assert gimbal.entered.wait(10.0), "the pilot's look never reached the gimbal"
        hander = threading.Thread(
            target=lambda: outcome.update(handover=_session(
                board.url, MAIN, lambda s: call_json(
                    s, "set_camera_owner", {"owner": "spotter", "leg": "search"}))))
        hander.start()
        hander.join(0.5)
        assert hander.is_alive(), "the handover passed a look that was still writing"

        gimbal.release.set()
        looker.join(10.0)
        hander.join(10.0)
        assert not looker.is_alive() and not hander.is_alive()
        assert not outcome["pilot"].isError
        assert outcome["handover"]["owner"] == "spotter"
        assert gimbal.points == [(-5.0, 0.0)]

        refused = _session(board.url, PILOT, lambda s: s.call_tool("look", {"pitch_deg": -6.0}))
        assert refused.isError and "held by spotter" in tool_text(refused)
        assert gimbal.points == [(-5.0, 0.0)]
    finally:
        executor.close()


def test_flight_and_lease_refusals_are_logged_with_their_role(serve, monkeypatch, tmp_path):
    executor, log = _Executor(), tmp_path / "events.jsonl"
    board = _board(
        serve, monkeypatch,
        create_mcp(HorusConfig(), executor, FakeFlight(), None, event_log=JsonlEventLog(log)),
        FULL_CREW,
    )

    # (a)/(c): the main token's flight call is refused before any tool runs and is not contact.
    refused = _session(board.url, MAIN, lambda s: s.call_tool(
        "goto", {"pose": {"north_m": 5.0, "east_m": 0.0, "up_m": 5.0}}))
    assert refused.isError and executor.contacts == 0
    # A member's allowed call counts as AI contact.
    _session(board.url, PILOT, lambda s: call_json(s, "get_state"))
    assert executor.contacts > 0
    # (d): with a spotter holding the camera, the pilot's look is refused and reaches no gimbal.
    _session(board.url, MAIN, lambda s: call_json(s, "set_camera_owner", {"owner": "spotter"}))
    contacts = executor.contacts
    lease_refused = _session(board.url, PILOT, lambda s: s.call_tool("look", {"pitch_deg": -5.0}))
    assert lease_refused.isError and "held by spotter" in tool_text(lease_refused)
    # The refused look reached no executor, but as a member's allowed-by-role call it is contact.
    assert executor.contacts > contacts

    records = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    main_refusal = records[0]
    assert main_refusal["tool"] == "goto" and "role" not in main_refusal
    assert main_refusal["result"]["error"] == (
        "goto refused for drone board role main: it is a crew tool (pilot)")
    pilot_records = [record for record in records if record.get("role") == "pilot"]
    assert {record["tool"] for record in pilot_records} == {"get_state", "look"}
    look_record = next(record for record in pilot_records if record["tool"] == "look")
    assert "held by spotter" in look_record["result"]["error"]
    assert "agent" not in look_record


def _prompt_text(result) -> str:
    texts = []
    for message in result.messages:
        content = message.content
        blocks = content if isinstance(content, list) else [content]
        for block in blocks:
            text = getattr(block, "text", None)
            if text:
                texts.append(text)
    return "\n".join(texts)


def test_the_board_serves_each_members_prompt_and_the_commanders_crew_instructions(serve, monkeypatch):
    board = _board(
        serve, monkeypatch, create_mcp(HorusConfig(), _Executor(), FakeFlight(), None), FULL_CREW)

    async def prompts(session):
        asked = [
            ("horus_pilot", None),
            ("horus_spotter", None),
            ("horus_safety_officer", None),
            ("horus_commander", {"crew": "pilot,spotter,safety_officer"}),
            ("horus_commander", {"crew": "planner"}),
            ("horus_crew_helper", {"role": "pilot"}),
            ("horus_crew_helper", {"role": "spotter"}),
            ("horus_crew_helper", {"role": "safety_officer"}),
        ]
        return [
            _prompt_text(
                await session.get_prompt(name, arguments) if arguments is not None
                else await session.get_prompt(name))
            for name, arguments in asked
        ]

    (pilot, spotter, safety, commander, planner_only, pilot_helper,
     spotter_helper, safety_helper) = _session(board.url, MAIN, prompts)
    for tool in ("take_off", "goto", "hold", "land"):
        assert tool in pilot
    assert '"state"' in pilot and '"tasks"' in pilot and '"task_id"' in pilot
    assert "never talk to the operator" in pilot

    assert "look" in spotter and "watch_region" in spotter and '"observations"' in spotter
    assert "lease" in spotter.lower()

    assert '"verdict"' in safety and "clear|caution|stop" in safety
    assert "you never fly" in safety

    for name in ("ask_pilot", "ask_spotter", "ask_safety_officer"):
        assert name in commander
    assert "set_camera_owner" in commander and "get_state" in commander
    assert "ask_pilot" not in planner_only and "ask_planner" in planner_only

    assert "get_state" in pilot_helper and "wait_for_task" in pilot_helper
    for forbidden in ("take_off", "goto", "look", "cancel"):
        assert forbidden not in pilot_helper.split("Your tools:")[1].split("\n")[0]
    # A spotter's helper reads the camera but points nothing; a safety helper reads only.
    assert "look" not in spotter_helper.split("Your tools:")[1].split("\n")[0]
    assert "watch_region" not in spotter_helper.split("Your tools:")[1].split("\n")[0]
    assert "get_frame" in safety_helper and "look" not in safety_helper.split("Your tools:")[1].split("\n")[0]
