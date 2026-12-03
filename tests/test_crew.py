"""The commander's crew (horus/commander/crew.py): the planner member, its tool ask_planner on the
AI pilot service's crew endpoint and in the API backends, and the role tag on its records."""

from __future__ import annotations

import asyncio
import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from types import ModuleType, SimpleNamespace

import httpx
import pytest

from horus.commander import agent as agent_module
from horus.commander import backends
from horus.commander import crew as crew_module
from horus.commander.agent import HorusCommander
from horus.commander.backends import ClaudeCodeSession, OmpSession
from horus.commander.crew import CREW_PATH, Crew, CrewError
from horus.commander.server import create_app
from horus.config import CommanderSettings, HorusConfig
from horus.event_log import JsonlEventLog
from horus.mcp_client import open_session
from horus.mcp_server import guidance
from horus.mcp_server.roles import helper_token

_MCP_URL = "http://127.0.0.1:8000/mcp"
_MAIN_TOKEN = "main-drone-board-token"
_PLANNER_TOKEN = "planner-role-token"
_COMMANDER_TOKEN = "control-app-token"
_ENDPOINT = f"http://127.0.0.1:8766{CREW_PATH}"
# plan_route's success answer as the drone board builds it; waypoints[0] is the vehicle's own
# north/east at the route's first altitude.
_ROUTE = {
    "mode": "fixed",
    "waypoints": [
        {"north_m": 0.0, "east_m": 0.0, "up_m": 40.0},
        {"north_m": 120.0, "east_m": 35.0, "up_m": 40.0},
    ],
    "length_m": 125.0,
    "smallest_clearance_m": 7.5,
    "horizontal_margin_m": 5.0,
    "vertical_margin_m": 5.0,
    "height_map_version": "v1",
}
_ANSWER = json.dumps({"summary": "home to the kiosk at 40 m, 125 m", "route": _ROUTE})


def _text(text: str, *, error: bool = False) -> SimpleNamespace:
    return SimpleNamespace(
        isError=error, content=[SimpleNamespace(type="text", text=text)], structuredContent=None
    )


def _prompt(text: str) -> SimpleNamespace:
    return SimpleNamespace(messages=[SimpleNamespace(content=SimpleNamespace(type="text", text=text))])


class _PromptSession:
    """The commander's drone board session as far as the crew uses it: the members' prompts."""

    def __init__(self):
        self.prompts = []

    async def get_prompt(self, name, arguments=None):
        self.prompts.append((name, arguments))
        return _prompt(f"{name} instructions")


class _Member:
    """A member's backend: answers ``answer``, raises ``error`` or holds its turn forever."""

    def __init__(self, answer=_ANSWER, *, error=None, hold=False, interrupt_s=0.0, load=None):
        self.answer, self.error, self.hold, self.interrupt_s = answer, error, hold, interrupt_s
        self.load = load or {"source": "proxy", "tokens": None, "chars": 0}
        self.sent, self.interrupted, self.resets, self.closed = [], [], 0, False

    def conversation_load(self):
        return dict(self.load)

    async def send(self, text):
        self.sent.append(text)
        if self.hold:
            await asyncio.Event().wait()
        if self.error is not None:
            raise self.error
        return self.answer

    async def interrupt(self):
        await asyncio.sleep(self.interrupt_s)
        self.interrupted.append(asyncio.get_running_loop().time())

    async def reset(self):
        self.resets += 1

    async def close(self):
        self.closed = True

    async def stream_records(self):
        return
        yield


def _settings(**crew):
    return CommanderSettings(
        timeout_s=180.0, crew={"planner_timeout_s": 2.0, "depth": 1, **crew})


def _crew(settings=None) -> Crew:
    return Crew(
        _MCP_URL, settings or _settings(), {"planner": _PLANNER_TOKEN}, _ENDPOINT,
        commander_token=_MAIN_TOKEN,
    )


def _backend_factory(member):
    async def create_backend(settings, server_url, token, prompt, **kwargs):
        return member
    return create_backend


def _started(monkeypatch, member, settings=None, events=None, *, helpers=(), forward=None):
    """A crew started on a fake prompt session; the planner's backend is ``member`` and the
    helpers' backends come from ``helpers`` in order."""
    built: list[dict] = []
    pending_helpers = list(helpers)

    async def create_backend(settings, server_url, token, prompt, **kwargs):
        built.append({"settings": settings, "url": server_url, "token": token, "prompt": prompt, **kwargs})
        if prompt.startswith("horus_crew_helper"):
            if not pending_helpers:
                raise AssertionError("more helper backends were opened than the test provides")
            return pending_helpers.pop(0)
        return member

    monkeypatch.setattr(crew_module, "create_backend", create_backend)
    crew = _crew(settings)
    server = asyncio.run(crew.start(
        _PromptSession(), (events if events is not None else []).append, forward=forward))
    # Tests that call delegate directly stand in for a member answering an active ask; production
    # _run sets its deadline. Idle/load tests clear it explicitly.
    for active in crew._members.values():
        active.deadline = float("inf")
    return crew, server, built


def test_ask_round_trip_returns_the_planners_checked_route(monkeypatch):
    member = _Member()
    crew, server, built = _started(monkeypatch, member, _settings(planner_model="opus"))

    answer = json.loads(asyncio.run(crew.ask("planner", "  route to the kiosk at 40 m ")))

    assert answer == {"summary": "home to the kiosk at 40 m, 125 m", "route": _ROUTE}
    assert member.sent == ["[commander] route to the kiosk at 40 m"]
    # The member is its own chat with the planner's role token and prompt; it reaches only its
    # helper tool, over its own crew endpoint, and its model is the override.
    (made,) = built
    assert made["token"] == _PLANNER_TOKEN and made["url"] == _MCP_URL
    assert made["prompt"] == "horus_planner instructions"
    member_server = made["crew"]
    assert [tool.name for tool in member_server.tools] == ["delegate"]
    assert member_server.url == f"{_ENDPOINT}/planner"
    assert member_server.token not in (crew.token, made["token"])
    assert made["settings"].claude_model == "opus"
    assert [tool.name for tool in server.tools] == ["ask_planner"]
    assert server.url == _ENDPOINT and server.call_timeout_s > made["settings"].crew.planner_timeout_s


class _BothStarted:
    """A barrier for two helpers: each waits until the other has started."""

    def __init__(self, expected: int):
        self.expected = expected
        self.count = 0
        self.both = asyncio.Event()

    async def reach(self) -> None:
        self.count += 1
        if self.count >= self.expected:
            self.both.set()
            return
        await asyncio.wait_for(self.both.wait(), 3.0)


class _HelperBackend:
    """A helper's backend: answers, fails, waits on a barrier, and records its close."""

    def __init__(self, answer="part answer", error=None, barrier=None, load=None):
        self.answer, self.error, self.barrier = answer, error, barrier
        self.load = load or {"source": "proxy", "tokens": None, "chars": 0}
        self.sent: list[str] = []
        self.closed = False

    def conversation_load(self):
        return dict(self.load)

    async def send(self, text):
        self.sent.append(text)
        if self.barrier is not None:
            await self.barrier.reach()
        if self.error is not None:
            raise self.error
        return self.answer

    async def interrupt(self):
        pass

    async def reset(self):
        pass

    async def close(self):
        self.closed = True

    async def stream_records(self):
        return
        yield


def test_delegate_runs_one_helper_per_part_in_parallel_and_closes_them(monkeypatch):
    barrier = _BothStarted(2)
    helpers = [
        _HelperBackend("first", barrier=barrier),
        _HelperBackend("second", barrier=barrier),
    ]
    forwarded = []
    crew, _, built = _started(
        monkeypatch, _Member(), _settings(planner_timeout_s=10.0, helper_timeout_s=5.0),
        helpers=helpers,
        forward=lambda backend, role, agent, agent_id: forwarded.append(
            (backend, role, agent, agent_id)),
    )

    answer = json.loads(asyncio.run(crew.delegate("planner", ["find the kiosk", "route to the van"])))

    assert answer == {"parts": [{"part": 1, "answer": "first"}, {"part": 2, "answer": "second"}]}
    assert helpers[0].sent == ["[planner/1] find the kiosk"]
    assert helpers[1].sent == ["[planner/2] route to the van"]
    # Both helpers ran before either answered: a serial call would time one out.
    assert barrier.count == 2
    helper_backends = [made for made in built if made["prompt"].startswith("horus_crew_helper")]
    assert [made["token"] for made in helper_backends] == [
        helper_token(_PLANNER_TOKEN, "planner", 1),
        helper_token(_PLANNER_TOKEN, "planner", 2),
    ]
    assert all("crew" not in made for made in helper_backends)
    # The commander's record forwarder saw them, tagged with the member's role, the path and the
    # per-session identity.
    assert forwarded == [
        (helpers[0], "planner", "planner/1", "planner/1#1"),
        (helpers[1], "planner", "planner/2", "planner/2#2"),
    ]
    assert all(helper.closed for helper in helpers)
    assert crew._helpers == {}


def test_a_failed_part_is_an_error_entry_while_the_other_answers(monkeypatch):
    helpers = [_HelperBackend(error=RuntimeError("rate limited")), _HelperBackend("ok")]
    crew, _, _ = _started(
        monkeypatch, _Member(), _settings(planner_timeout_s=10.0, helper_timeout_s=5.0),
        helpers=helpers,
    )

    answer = json.loads(asyncio.run(crew.delegate("planner", ["a", "b"])))

    assert answer["parts"][0] == {"part": 1, "error": "the helper failed: rate limited"}
    assert answer["parts"][1] == {"part": 2, "answer": "ok"}
    assert all(helper.closed for helper in helpers)


def test_member_endpoints_take_only_their_own_token_and_offer_only_delegate(monkeypatch, serve):
    crew, _, _ = _started(monkeypatch, _Member())
    commander = HorusCommander(_MCP_URL, _MAIN_TOKEN, CommanderSettings(timeout_s=900), crew=crew)
    running = serve(create_app(commander, _COMMANDER_TOKEN))
    base = f"http://127.0.0.1:{running.port}"
    member = crew.member_server("planner")
    request = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
    headers = {"accept": "application/json, text/event-stream"}

    def post(path, token):
        return httpx.post(
            f"{base}{path}", json=request,
            headers={**headers, "authorization": f"Bearer {token}"})

    assert post("/crew/mcp/planner", crew.token).status_code == 401
    assert post("/crew/mcp/planner", _COMMANDER_TOKEN).status_code == 401
    assert post(CREW_PATH, member.token).status_code == 401
    assert post("/crew/mcp/planner", member.token).status_code == 200
    assert post(CREW_PATH, crew.token).status_code == 200

    async def tools(path, token):
        async with open_session(f"{base}{path}", token) as session:
            return await session.list_tools()

    assert [tool.name for tool in asyncio.run(tools("/crew/mcp/planner", member.token)).tools] == [
        "delegate"]


def test_delegate_over_a_member_endpoint_returns_every_part(monkeypatch, serve):
    helpers = [_HelperBackend("first"), _HelperBackend("second")]
    crew, _, _ = _started(
        monkeypatch, _Member(), _settings(planner_timeout_s=10.0, helper_timeout_s=5.0),
        helpers=helpers,
    )
    commander = HorusCommander(_MCP_URL, _MAIN_TOKEN, CommanderSettings(timeout_s=900), crew=crew)
    running = serve(create_app(commander, _COMMANDER_TOKEN))
    member = crew.member_server("planner")

    async def call():
        async with open_session(
            f"http://127.0.0.1:{running.port}/crew/mcp/planner", member.token
        ) as session:
            return await session.call_tool("delegate", {"parts": ["one", "two"]})

    result = asyncio.run(call())

    assert result.isError is False
    assert json.loads(result.content[0].text) == {
        "parts": [{"part": 1, "answer": "first"}, {"part": 2, "answer": "second"}],
    }
    assert all(helper.closed for helper in helpers)


def test_delegate_refuses_more_parts_than_the_parent_has_helper_slots(monkeypatch):
    crew, _, _ = _started(
        monkeypatch, _Member(),
        _settings(planner_timeout_s=10.0, helper_timeout_s=5.0, max_helpers=2),
        helpers=[_HelperBackend()],
    )

    with pytest.raises(CrewError, match=r"3 parts but the planner has 2 helper slot\(s\) free"):
        asyncio.run(crew.delegate("planner", ["a", "b", "c"]))
    assert crew._helpers == {}


def test_delegate_refuses_when_no_agent_slot_is_free(monkeypatch):
    # max_agents 2 covers exactly the commander and the planner: a helper would be a third agent.
    crew, _, _ = _started(
        monkeypatch, _Member(),
        _settings(planner_timeout_s=10.0, helper_timeout_s=5.0, max_agents=2),
        helpers=[_HelperBackend()],
    )

    with pytest.raises(CrewError, match=r"only 0 agent slot\(s\) are free \(commander.crew.max_agents 2\)"):
        asyncio.run(crew.delegate("planner", ["a"]))


def test_a_closed_helper_frees_its_slot_for_a_later_delegate(monkeypatch):
    helpers = [_HelperBackend("one"), _HelperBackend("two")]
    crew, _, _ = _started(
        monkeypatch, _Member(),
        _settings(planner_timeout_s=10.0, helper_timeout_s=5.0, max_agents=3),
        helpers=helpers,
    )

    first = json.loads(asyncio.run(crew.delegate("planner", ["a"])))
    second = json.loads(asyncio.run(crew.delegate("planner", ["b"])))

    assert first["parts"][0]["answer"] == "one"
    assert second["parts"][0]["answer"] == "two"
    assert all(helper.closed for helper in helpers)


def test_a_helpers_time_stays_inside_the_parents_remaining_question_time(monkeypatch):
    class SlowHelper(_HelperBackend):
        async def send(self, text):
            self.sent.append(text)
            await asyncio.sleep(30)
            return "late"

    helper = SlowHelper()
    crew, _, _ = _started(
        monkeypatch, _Member(),
        _settings(planner_timeout_s=12.0, helper_timeout_s=120.0),
        helpers=[helper],
    )

    async def scenario():
        # Three seconds left in the parent's question: the helper gets at most one.
        crew._members["planner"].deadline = asyncio.get_running_loop().time() + 3.0
        return await crew.delegate("planner", ["a part"])

    answer = json.loads(asyncio.run(scenario()))

    error = answer["parts"][0]["error"]
    assert error.startswith("the helper gave no answer within ") and error.endswith(
        " s (commander.crew.helper_timeout_s)")
    seconds = float(error.removeprefix("the helper gave no answer within ").split(" s ")[0])
    assert 0.5 < seconds <= 1.0
    assert helper.closed


class _SlowOpen:
    """A backend factory whose helper sessions take ``open_s`` to start, like Claude Code or omp.

    ``answers`` supplies each helper's backend in order; ``fail_on`` fails the n-th open (1-based)
    with a RuntimeError instead. ``events`` records when each open started and ended.
    """

    def __init__(self, answers=(), *, open_s=0.0, fail_on=(), member=None):
        self.answers = list(answers)
        self.open_s = open_s
        self.fail_on = set(fail_on)
        self.member = member or _Member()
        self.opened = 0
        self.spans: list[tuple[float, float]] = []

    async def __call__(self, settings, server_url, token, prompt, **kwargs):
        if not prompt.startswith("horus_crew_helper"):
            return self.member
        self.opened += 1
        number = self.opened
        loop = asyncio.get_running_loop()
        started = loop.time()
        try:
            await asyncio.sleep(self.open_s)
            if number in self.fail_on:
                raise RuntimeError("model unavailable")
            return self.answers.pop(0)
        finally:
            self.spans.append((started, loop.time()))


def test_a_helper_below_the_maximum_delegates_to_a_grandchild(monkeypatch):
    events: list[dict] = []
    forwarded = []
    box: dict[str, Crew] = {}

    class NestedHelper(_HelperBackend):
        async def send(self, text):
            self.sent.append(text)
            self.timeout_s_seen = box["crew"]._helpers["planner/1"].timeout_s
            self.nested = await box["crew"].delegate("planner/1", ["grand part"])
            return "root answer"

    class RecordingGrandchild(_HelperBackend):
        async def send(self, text):
            self.timeout_s_seen = box["crew"]._helpers["planner/1/1"].timeout_s
            return await super().send(text)

    root, grand = NestedHelper(), RecordingGrandchild("grand answer")
    crew, _, built = _started(
        monkeypatch, _Member(),
        _settings(planner_timeout_s=10.0, helper_timeout_s=5.0, depth=2,
                  max_agents=8, max_helpers=2),
        helpers=[root, grand],
        events=events,
        forward=lambda backend, role, agent, agent_id: forwarded.append(
            (backend, role, agent, agent_id)),
    )
    box["crew"] = crew

    answer = json.loads(asyncio.run(crew.delegate("planner", ["root part"])))

    assert answer == {"parts": [{"part": 1, "answer": "root answer"}]}
    assert root.sent == ["[planner/1] root part"]
    assert grand.sent == ["[planner/1/1] grand part"]
    assert json.loads(root.nested) == {"parts": [{"part": 1, "answer": "grand answer"}]}
    assert 4.0 < root.timeout_s_seen <= 5.0
    assert 0 < grand.timeout_s_seen <= 3.0
    root_build = next(made for made in built if made["token"] == helper_token(
        _PLANNER_TOKEN, "planner", 1))
    grand_build = next(made for made in built if made["token"] == helper_token(
        root_build["token"], "planner/1", 1))
    assert root_build["crew"] is not None
    assert root_build["crew"].url == f"{_ENDPOINT}/planner/1"
    assert root_build["crew"].token not in (crew.token, root_build["token"])
    assert "crew" not in grand_build
    assert root_build["crew"].token in crew.credentials
    assert forwarded == [
        (root, "planner", "planner/1", "planner/1#1"),
        (grand, "planner", "planner/1/1", "planner/1/1#2"),
    ]
    assert [event["parent"] for event in events if event.get("kind") == "crew_delegate"] == [
        "planner", "planner/1"]
    assert root.closed and grand.closed
    assert crew._helpers == {} and crew._helper_apps == {} and crew._delegate_tasks == {}


def test_a_reused_helper_path_gets_a_new_endpoint_token(monkeypatch):
    class HeldHelper(_HelperBackend):
        def __init__(self):
            super().__init__("held answer")
            self.started = asyncio.Event()
            self.release = asyncio.Event()

        async def send(self, text):
            self.sent.append(text)
            self.started.set()
            await self.release.wait()
            return self.answer

    held, second = HeldHelper(), HeldHelper()
    crew, _, _ = _started(
        monkeypatch, _Member(),
        _settings(planner_timeout_s=10.0, helper_timeout_s=5.0, depth=2),
        helpers=[held, second],
    )

    async def first_call():
        task = asyncio.create_task(crew.delegate("planner", ["a"]))
        await asyncio.wait_for(held.started.wait(), 3.0)
        old = crew._helper_endpoints["planner/1"]
        assert crew.authorized(f"Bearer {old}".encode(), "planner/1")
        assert crew.endpoint("/crew/mcp/planner/1") is not None
        assert crew.endpoint("/crew/mcp/planner/2") is None
        held.release.set()
        await asyncio.wait_for(task, 5.0)
        return old

    old = asyncio.run(first_call())
    # The closed incarnation's endpoint token is gone, even before the path is reused.
    assert not crew.authorized(f"Bearer {old}".encode(), "planner/1")

    async def second_call():
        task = asyncio.create_task(crew.delegate("planner", ["b"]))
        await asyncio.wait_for(second.started.wait(), 3.0)
        new = crew._helper_endpoints["planner/1"]
        assert new != old
        assert not crew.authorized(f"Bearer {old}".encode(), "planner/1")
        assert crew.authorized(f"Bearer {new}".encode(), "planner/1")
        second.release.set()
        await asyncio.wait_for(task, 5.0)
        return new

    new = asyncio.run(second_call())
    assert new != old
    assert crew._helper_endpoints == {}
    assert not crew.authorized(f"Bearer {new}".encode(), "planner/1")


def test_member_endpoint_refuses_delegate_after_its_question_ended(monkeypatch, serve):
    crew, _, built = _started(monkeypatch, _Member())
    commander = HorusCommander(_MCP_URL, _MAIN_TOKEN, CommanderSettings(timeout_s=900), crew=crew)
    running = serve(create_app(commander, _COMMANDER_TOKEN))
    member = crew.member_server("planner")

    async def scenario():
        answer = await crew.ask("planner", "route north")
        assert json.loads(answer)["summary"]
        async with open_session(
            f"http://127.0.0.1:{running.port}/crew/mcp/planner", member.token
        ) as session:
            return await session.call_tool("delegate", {"parts": ["late part"]})

    result = asyncio.run(scenario())

    assert result.isError is True
    assert "no active question" in result.content[0].text
    assert not any(
        record["prompt"].startswith("horus_crew_helper") for record in built)


def test_a_reused_helper_endpoint_refuses_its_old_http_token(monkeypatch, serve):
    class HeldHelper(_HelperBackend):
        def __init__(self):
            super().__init__("held")
            self.started = asyncio.Event()
            self.release = asyncio.Event()

        async def send(self, text):
            self.sent.append(text)
            self.started.set()
            await self.release.wait()
            return self.answer

    helper = HeldHelper()
    crew, _, _ = _started(
        monkeypatch, _Member(),
        _settings(planner_timeout_s=10.0, helper_timeout_s=5.0, depth=2),
        helpers=[helper],
    )
    commander = HorusCommander(_MCP_URL, _MAIN_TOKEN, CommanderSettings(timeout_s=900), crew=crew)
    running = serve(create_app(commander, _COMMANDER_TOKEN))
    base = f"http://127.0.0.1:{running.port}"
    request = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
    headers = {"accept": "application/json, text/event-stream"}

    async def scenario():
        task = asyncio.create_task(crew.delegate("planner", ["a"]))
        await asyncio.wait_for(helper.started.wait(), 3.0)
        token = crew._helper_endpoints["planner/1"]
        async with httpx.AsyncClient() as client:
            live = await client.post(
                f"{base}/crew/mcp/planner/1", json=request,
                headers={**headers, "authorization": f"Bearer {token}"})
            sibling = await client.post(
                f"{base}/crew/mcp/planner/2", json=request,
                headers={**headers, "authorization": f"Bearer {token}"})
            helper.release.set()
            await asyncio.wait_for(task, 5.0)
            stale = await client.post(
                f"{base}/crew/mcp/planner/1", json=request,
                headers={**headers, "authorization": f"Bearer {token}"})
        return live.status_code, sibling.status_code, stale.status_code

    assert asyncio.run(scenario()) == (200, 401, 401)
    assert crew._helper_endpoints == {}


def _crew_with(factory, monkeypatch, **crew):
    monkeypatch.setattr(crew_module, "create_backend", factory)
    settings = {"planner_timeout_s": 10.0, "helper_timeout_s": 5.0, **crew}
    crew = _crew(CommanderSettings(timeout_s=180.0, crew=settings))
    # The test drives delegate as if the planner were inside an active ask; runtime _run sets it.
    crew._members["planner"].deadline = float("inf")
    return crew


def test_helper_sessions_open_in_parallel_so_their_start_up_is_paid_once(monkeypatch):
    events: list[dict] = []
    helpers = [_HelperBackend("one"), _HelperBackend("two"), _HelperBackend("three")]
    factory = _SlowOpen(helpers, open_s=0.3)
    crew = _crew_with(factory, monkeypatch)

    async def scenario():
        await crew.start(_PromptSession(), events.append)
        loop = asyncio.get_running_loop()
        started = loop.time()
        answer = await crew.delegate("planner", ["a", "b", "c"])
        return loop.time() - started, answer

    elapsed, answer = asyncio.run(scenario())

    assert [part["answer"] for part in json.loads(answer)["parts"]] == ["one", "two", "three"]
    # Three sessions took about one start-up, not three: the spans overlap.
    assert max(end for _, end in factory.spans) - min(start for start, _ in factory.spans) < 0.6
    assert factory.opened == 3
    (delegate,) = [event for event in events if event["kind"] == "crew_delegate"]
    assert delegate["parts"] == 3
    assert delegate["agents"] == ["planner/1", "planner/2", "planner/3"]
    # open_ms is milliseconds: about one 300 ms start-up, not three.
    assert 250 <= delegate["open_ms"] < 600 and elapsed < 0.9


def test_a_slow_start_up_is_charged_to_the_helpers(monkeypatch):
    class HeldHelper(_HelperBackend):
        async def send(self, text):
            self.sent.append(text)
            await asyncio.sleep(30)
            return "late"

    factory = _SlowOpen([HeldHelper(), HeldHelper()], open_s=0.6)
    crew = _crew_with(factory, monkeypatch, planner_timeout_s=10.0, helper_timeout_s=120.0)

    async def scenario():
        await crew.start(_PromptSession(), [].append)
        # 3.5 s left: 1.5 s before opening, about 0.9 s once the 0.6 s start-up is paid.
        crew._members["planner"].deadline = asyncio.get_running_loop().time() + 3.5
        return await crew.delegate("planner", ["a", "b"])

    parts = json.loads(asyncio.run(scenario()))["parts"]

    errors = [part["error"] for part in parts]
    assert errors[0] == errors[1]
    assert errors[0].startswith("the helper gave no answer within ")
    seconds = float(errors[0].removeprefix("the helper gave no answer within ").split(" s ")[0])
    assert 0.2 < seconds <= 1.3
    assert all(helper.closed for helper in factory.answers)
    assert crew._helpers == {}


def test_a_failed_helper_open_closes_the_others_and_frees_their_slots(monkeypatch):
    first = _HelperBackend("one")
    factory = _SlowOpen([first, _HelperBackend("two"), _HelperBackend("three")],
                        open_s=0.05, fail_on={2})
    crew = _crew_with(factory, monkeypatch)

    async def scenario():
        await crew.start(_PromptSession(), [].append)
        failed = await crew.delegate("planner", ["a", "b"])
        factory.fail_on = set()  # the model is back: the freed slots must work again
        return failed, await crew.delegate("planner", ["x", "y"])

    failed, retried = [json.loads(answer) for answer in asyncio.run(scenario())]

    assert failed["parts"][0]["error"] == "the helper was not asked: another helper could not start"
    assert failed["parts"][1]["error"] == "the helper could not start: model unavailable"
    assert first.closed  # the session that did open was closed with the call
    assert [part["answer"] for part in retried["parts"]] == ["two", "three"]
    assert crew._helpers == {}


def test_two_delegates_cannot_reserve_the_same_parent_slot(monkeypatch):
    first = _HelperBackend("one")
    factory = _SlowOpen([first], open_s=0.2)
    crew = _crew_with(factory, monkeypatch, max_helpers=1)

    async def scenario():
        await crew.start(_PromptSession(), [].append)
        running = asyncio.create_task(crew.delegate("planner", ["a"]))
        await asyncio.sleep(0.05)  # the first call has reserved its slot and is opening
        with pytest.raises(CrewError, match=r"0 helper slot\(s\) free"):
            await crew.delegate("planner", ["b"])
        return await asyncio.wait_for(running, 3.0)

    answer = json.loads(asyncio.run(scenario()))
    assert answer["parts"][0]["answer"] == "one"
    assert first.closed and crew._helpers == {}


def test_delegates_across_members_share_the_live_agent_budget(monkeypatch):
    class HeldHelper(_HelperBackend):
        def __init__(self):
            super().__init__("held")
            self.started = asyncio.Event()
            self.release = asyncio.Event()

        async def send(self, text):
            self.sent.append(text)
            self.started.set()
            await self.release.wait()
            return self.answer

    helper = HeldHelper()
    crew, _, _ = _started_four(
        monkeypatch, {role: _Member() for role in _MEMBER_PROMPTS},
        _settings(max_agents=6, planner_timeout_s=10.0), helpers=[helper],
    )

    async def scenario():
        running = asyncio.create_task(crew.delegate("planner", ["a"]))
        await asyncio.wait_for(helper.started.wait(), 3.0)
        with pytest.raises(CrewError, match=r"only 0 agent slot\(s\) are free"):
            await crew.delegate("pilot", ["b"])
        helper.release.set()
        return await asyncio.wait_for(running, 3.0)

    answer = json.loads(asyncio.run(scenario()))
    assert answer["parts"][0]["answer"] == "held"
    assert helper.closed and crew._helpers == {}


def test_a_start_up_longer_than_the_remaining_time_ends_as_error_entries(monkeypatch):
    holders = [_HelperBackend(), _HelperBackend()]
    factory = _SlowOpen(holders, open_s=0.4)
    crew = _crew_with(factory, monkeypatch, planner_timeout_s=10.0, helper_timeout_s=120.0)

    async def scenario():
        await crew.start(_PromptSession(), [].append)
        # Just over the margin when the call starts: the start-up itself uses the rest.
        crew._members["planner"].deadline = asyncio.get_running_loop().time() + 2.3
        return await crew.delegate("planner", ["a", "b"])

    parts = json.loads(asyncio.run(scenario()))["parts"]

    assert [part["error"] for part in parts] == [crew_module._LATE_START_ERROR] * 2
    # Both sessions were opened and are closed again; no part was ever asked.
    assert factory.opened == 2
    assert holders[0].sent == [] and holders[1].sent == []
    assert all(helper.closed for helper in holders) and crew._helpers == {}


@pytest.mark.parametrize("stop", ["reset", "emergency"])
def test_a_stop_closes_a_held_helper_at_once(monkeypatch, stop):
    class HeldHelper(_HelperBackend):
        async def send(self, text):
            self.sent.append(text)
            await asyncio.Event().wait()

    helper = HeldHelper()
    crew, _, _ = _started(
        monkeypatch, _Member(),
        _settings(planner_timeout_s=30.0, helper_timeout_s=20.0),
        helpers=[helper],
    )

    async def scenario():
        running = asyncio.create_task(crew.delegate("planner", ["a"]))
        await asyncio.sleep(0.05)
        loop = asyncio.get_running_loop()
        started = loop.time()
        if stop == "reset":
            await crew.reset()
        else:
            await crew.interrupt("an operator emergency")
        elapsed = loop.time() - started
        return elapsed, await asyncio.wait_for(
            asyncio.gather(running, return_exceptions=True), 2.0)

    elapsed, outcome = asyncio.run(scenario())

    assert elapsed < 1.0
    assert helper.closed and crew._helpers == {}
    result = outcome[0]
    assert isinstance(result, asyncio.CancelledError) or (
        json.loads(result)["parts"][0]["error"] == "the helper was stopped by the AI pilot"
    )


def test_a_closing_helper_keeps_its_slot_until_teardown_finishes(monkeypatch):
    class BlockingClose(_HelperBackend):
        def __init__(self):
            super().__init__("first")
            self.started = asyncio.Event()
            self.close_started = asyncio.Event()
            self.close_release = asyncio.Event()

        async def send(self, text):
            self.sent.append(text)
            self.started.set()
            await asyncio.Event().wait()

        async def close(self):
            self.close_started.set()
            await self.close_release.wait()
            self.closed = True

    first, second = BlockingClose(), _HelperBackend("second")
    crew, _, _ = _started(
        monkeypatch, _Member(),
        _settings(planner_timeout_s=10.0, helper_timeout_s=5.0, max_agents=3, max_helpers=2),
        helpers=[first, second],
    )

    async def scenario():
        running = asyncio.create_task(crew.delegate("planner", ["a"]))
        await asyncio.wait_for(first.started.wait(), 3.0)
        closing = asyncio.create_task(crew.interrupt("an operator emergency"))
        await asyncio.wait_for(first.close_started.wait(), 3.0)
        # The helper is still in _helpers while its backend close is blocked: its slot and agent
        # room stay counted.
        try:
            await crew.delegate("planner", ["b"])
        except CrewError as exc:
            refused = str(exc)
        else:
            refused = ""
        assert "only 0 agent slot(s) are free" in refused
        first.close_release.set()
        await asyncio.wait_for(closing, 3.0)
        await asyncio.gather(running, return_exceptions=True)
        assert crew._helpers == {}
        assert first.closed
        answer = await crew.delegate("planner", ["c"])
        return answer

    answer = json.loads(asyncio.run(scenario()))
    assert answer["parts"][0]["answer"] == "second"
    assert second.closed


def test_interrupt_closes_a_held_grandchild_and_both_parents(monkeypatch):
    box: dict[str, Crew] = {}

    class RootHelper(_HelperBackend):
        async def send(self, text):
            self.sent.append(text)
            self.nested = await box["crew"].delegate("planner/1", ["grand part"])
            return "root answer"

    class HeldGrandchild(_HelperBackend):
        def __init__(self):
            super().__init__("never")
            self.started = asyncio.Event()

        async def send(self, text):
            self.sent.append(text)
            self.started.set()
            await asyncio.Event().wait()

    root, grand = RootHelper(), HeldGrandchild()
    crew, _, _ = _started(
        monkeypatch, _Member(),
        _settings(planner_timeout_s=30.0, helper_timeout_s=20.0, depth=2),
        helpers=[root, grand],
    )
    box["crew"] = crew

    async def scenario():
        running = asyncio.create_task(crew.delegate("planner", ["root part"]))
        await asyncio.wait_for(grand.started.wait(), 3.0)
        assert "planner/1/1" in crew._helpers
        loop = asyncio.get_running_loop()
        started = loop.time()
        await crew.interrupt("an operator emergency")
        elapsed = loop.time() - started
        outcome = await asyncio.wait_for(
            asyncio.gather(running, return_exceptions=True), 2.0)
        return elapsed, outcome[0]

    elapsed, outcome = asyncio.run(scenario())

    assert elapsed < 1.0
    assert isinstance(outcome, asyncio.CancelledError)
    assert root.closed and grand.closed
    assert crew._helpers == {} and crew._helper_apps == {} and crew._helper_endpoints == {}
    assert crew._delegate_tasks == {}


def test_helper_settings_are_validated():
    assert CommanderSettings(crew={"depth": 2}).crew.depth == 2
    with pytest.raises(ValueError, match="commander crew depth must be 1 or 2"):
        CommanderSettings(crew={"depth": 3})
    with pytest.raises(ValueError, match="commander crew max_helpers must be a positive integer"):
        CommanderSettings(crew={"max_helpers": 0})
    with pytest.raises(ValueError, match="commander crew max_agents must cover the commander"):
        CommanderSettings(crew={"max_agents": 1})
    with pytest.raises(ValueError, match="commander crew helper_timeout_s must be a finite positive"):
        CommanderSettings(crew={"helper_timeout_s": 0})
    with pytest.raises(ValueError, match=r"max_helpers \(9\) must be at most 8"):
        Crew(_MCP_URL, _settings(max_helpers=9), {"planner": _PLANNER_TOKEN}, _ENDPOINT,
             commander_token=_MAIN_TOKEN)
    with pytest.raises(
        ValueError, match=r"helper_timeout_s \(180\) must be below commander\.timeout_s \(180\)"
    ):
        Crew(_MCP_URL, _settings(helper_timeout_s=180.0), {"planner": _PLANNER_TOKEN}, _ENDPOINT,
             commander_token=_MAIN_TOKEN)


def test_load_watch_publishes_the_chat_ratio_and_never_wakes_an_idle_agent(monkeypatch):
    events: list[dict] = []
    member = _Member(load={"source": "usage", "tokens": 160000, "chars": 0})
    crew = _crew(_settings(load_check_s=0.02))
    monkeypatch.setattr(crew_module, "create_backend", _backend_factory(member))

    async def scenario():
        await crew.start(_PromptSession(), events.append)
        internal = crew._members["planner"]
        await asyncio.sleep(0.1)
        held, sent_before = list(internal.notices), list(member.sent)
        await crew.ask("planner", "route north")
        sent_after = list(member.sent)
        watch = crew._watch
        await crew.close()
        return held, sent_before, sent_after, watch

    held, sent_before, sent_after, watch = asyncio.run(scenario())

    loads = [event for event in events if event.get("kind") == "crew_load"]
    assert loads and loads[0] == {
        "kind": "crew_load", "role": "planner", "signal": "chat",
        "ratio": 0.8, "limit": 200000.0, "source": "usage",
        "agent_depth": 0, "can_delegate": True,
    }
    # An idle agent is never started by a notice; it is prepended to its next question.
    assert held and held[0].startswith("[load]")
    assert sent_before == []
    assert sent_after[0].startswith("[commander] [load]")
    assert watch is not None and watch.done()


def test_load_watch_marks_a_character_count_as_a_proxy(monkeypatch):
    events: list[dict] = []
    member = _Member(load={"source": "proxy", "tokens": None, "chars": 640000})
    crew = _crew(_settings(load_check_s=0.02))
    monkeypatch.setattr(crew_module, "create_backend", _backend_factory(member))

    async def scenario():
        await crew.start(_PromptSession(), events.append)
        await asyncio.sleep(0.08)
        await crew.close()

    asyncio.run(scenario())

    (load,) = [event for event in events if event.get("kind") == "crew_load"]
    assert load["source"] == "proxy" and load["ratio"] == 0.8 and load["signal"] == "chat"


def test_one_agent_is_told_at_most_once_per_interval(monkeypatch):
    events: list[dict] = []
    member = _Member(load={"source": "usage", "tokens": 160000, "chars": 0})
    crew = _crew(_settings(load_check_s=0.01, load_notice_every_s=60.0))
    monkeypatch.setattr(crew_module, "create_backend", _backend_factory(member))

    async def scenario():
        await crew.start(_PromptSession(), events.append)
        await asyncio.sleep(0.12)
        await crew.close()

    asyncio.run(scenario())

    assert len([event for event in events if event.get("kind") == "crew_load"]) == 1


def test_a_running_omp_agent_gets_the_notice_with_its_next_question(monkeypatch):
    events: list[dict] = []
    member = _Member()
    settings = CommanderSettings(
        provider="omp", timeout_s=180.0,
        crew={"planner_timeout_s": 2.0, "load_check_s": 0.02},
    )
    crew = _crew(settings)
    monkeypatch.setattr(crew_module, "create_backend", _backend_factory(member))

    async def scenario():
        await crew.start(_PromptSession(), events.append)
        internal = crew._members["planner"]
        loop = asyncio.get_running_loop()
        internal.started_at = loop.time() - 1.6
        internal.deadline = loop.time() + 0.4
        await asyncio.sleep(0.06)
        held, sent = list(internal.notices), list(member.sent)
        await crew.close()
        return held, sent

    held, sent = asyncio.run(scenario())

    (load,) = [event for event in events if event.get("kind") == "crew_load"]
    assert load["signal"] == "turn" and load["role"] == "planner"
    assert held and held[0].startswith("[load]") and "delegate(parts)" in held[0]
    assert sent == []  # a running omp turn is never interrupted by a notice


def test_a_running_claude_agent_is_told_inside_its_turn(monkeypatch):
    events: list[dict] = []
    member = _Member()
    crew = _crew(_settings(load_check_s=0.02))
    monkeypatch.setattr(crew_module, "create_backend", _backend_factory(member))

    async def scenario():
        await crew.start(_PromptSession(), events.append)
        internal = crew._members["planner"]
        loop = asyncio.get_running_loop()
        internal.started_at = loop.time() - 1.6
        internal.deadline = loop.time() + 0.4
        await asyncio.sleep(0.08)  # the watch's check plus its notice task
        await crew.close()

    asyncio.run(scenario())

    assert any(text.startswith("[load]") for text in member.sent)


def test_a_slow_helper_is_watched_with_its_agent_path(monkeypatch):
    events: list[dict] = []

    class SlowHelper(_HelperBackend):
        async def send(self, text):
            self.sent.append(text)
            if len(self.sent) == 1:
                await asyncio.sleep(0.5)
                return "late"
            return "notice ack"

    member, helper = _Member(), SlowHelper()
    pending = [helper]

    async def create_backend(settings, server_url, token, prompt, **kwargs):
        if prompt.startswith("horus_planner"):
            return member
        return pending.pop(0)

    crew = _crew(_settings(planner_timeout_s=10.0, helper_timeout_s=0.6, load_check_s=0.01))
    monkeypatch.setattr(crew_module, "create_backend", create_backend)

    async def scenario():
        await crew.start(_PromptSession(), events.append)
        crew._members["planner"].deadline = float("inf")
        answer = await crew.delegate("planner", ["a slow part"])
        await crew.close()
        return answer

    answer = json.loads(asyncio.run(scenario()))

    (load,) = [
        event for event in events
        if event.get("kind") == "crew_load" and event.get("agent") == "planner/1"
    ]
    assert load["signal"] == "turn"
    assert load["agent_depth"] == 1 and load["can_delegate"] is False
    assert len(helper.sent) == 2 and "delegate(parts)" not in helper.sent[1]
    assert answer["parts"][0]["answer"] == "late"


def test_helper_records_and_views_carry_their_agent_path(tmp_path):
    log_path = tmp_path / "events.jsonl"
    published = []
    commander = HorusCommander(
        _MCP_URL, _MAIN_TOKEN, CommanderSettings(timeout_s=900),
        event_log=JsonlEventLog(log_path),
    )
    commander.event_callback = published.append
    picture = b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 4

    class HelperBackend:
        async def stream_records(self):
            yield {"kind": "assistant_text", "text": "part done"}
            yield {"kind": "ai_view", "image": picture, "mime_type": "image/png",
                   "tool": "get_frame", "tool_use_id": "t1"}

    asyncio.run(commander._forward_backend_records(
        HelperBackend(), role="planner", agent="planner/1", agent_id="planner/1#7"))

    records = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines()]
    assert records[0]["role"] == "planner" and records[0]["agent"] == "planner/1"
    assert records[0]["agent_id"] == "planner/1#7"
    view = records[1]
    assert view["kind"] == "ai_view" and view["role"] == "planner"
    assert view["agent"] == "planner/1" and view["agent_id"] == "planner/1#7"
    assert published and published[0]["agent"] == "planner/1"
    assert published[0]["agent_id"] == "planner/1#7"
    stored = commander.ai_views.get(view["view_id"])
    assert stored is not None
    assert stored.metadata()["role"] == "planner" and stored.metadata()["agent"] == "planner/1"
    assert stored.metadata()["agent_id"] == "planner/1#7"


def test_member_runs_the_commanders_model_unless_planner_model_is_set(monkeypatch):
    settings = CommanderSettings(provider="omp", omp_model="opencode-go/deepseek-v4.1-flash", timeout_s=900)
    _, _, built = _started(monkeypatch, _Member(), settings)
    assert built[0]["settings"].omp_model == "opencode-go/deepseek-v4.1-flash"

    override = CommanderSettings(
        provider="omp", omp_model="opencode-go/deepseek-v4.1-flash", timeout_s=900,
        crew={"planner_model": "anthropic/claude-opus"},
    )
    _, _, built = _started(monkeypatch, _Member(), override)
    assert built[0]["settings"].omp_model == "anthropic/claude-opus"


def test_ask_times_out_with_a_tool_error_and_stops_the_members_turn(monkeypatch):
    events = []
    member = _Member(hold=True)
    crew, _, _ = _started(monkeypatch, member, _settings(planner_timeout_s=0.2), events)

    async def scenario():
        loop = asyncio.get_running_loop()
        started = loop.time()
        with pytest.raises(CrewError, match=r"no answer within 0\.2 s") as caught:
            await crew.ask("planner", "route north")
        return loop.time() - started, caught.value

    elapsed, error = asyncio.run(scenario())

    assert elapsed < 2.0
    assert "commander.crew.planner_timeout_s" in str(error)
    assert member.interrupted  # its turn is aborted, so a late answer cannot leak into the next
    assert events == [{"kind": "crew_error", "role": "planner", "error": str(error)}]


@pytest.mark.parametrize(
    ("member", "message"),
    [
        (_Member(error=RuntimeError("OMP turn failed: rate limited")), "the planner failed: OMP turn failed: rate limited"),
        (_Member(answer="Route: go north 120 m then east."), "did not answer with one JSON object"),
        (_Member(answer=json.dumps({"summary": "x", "route": {"waypoints": [{"north_m": 1}]}})), "no waypoints"),
        (_Member(answer=json.dumps({"route": _ROUTE})), "no one-line summary"),
    ],
)
def test_member_failure_comes_back_as_a_tool_error(monkeypatch, member, message):
    crew, server, _ = _started(monkeypatch, member)

    result = asyncio.run(server.call_tool("ask_planner", {"request": "route north"}))

    assert result.isError is True
    assert message in result.content[0].text
    assert member.resets == 0  # the member's (and the mission's) conversation goes on


def test_planner_without_a_route_answers_its_reason(monkeypatch):
    member = _Member(answer='```json\n{"summary": "no height map here", "reason": "no height map for this world"}\n```')
    crew, _, _ = _started(monkeypatch, member)

    answer = json.loads(asyncio.run(crew.ask("planner", "route north")))

    assert answer == {"summary": "no height map here", "reason": "no height map for this world"}


def test_reset_ends_the_members_session_and_its_running_question(monkeypatch):
    member = _Member(hold=True)
    crew, _, _ = _started(monkeypatch, member)

    async def scenario():
        asking = asyncio.create_task(crew.ask("planner", "route north"))
        await asyncio.sleep(0.05)
        await crew.reset()
        return await asyncio.gather(asking, return_exceptions=True)

    (error,) = asyncio.run(scenario())

    assert isinstance(error, CrewError) and "stopped by a mission reset" in str(error)
    assert member.resets == 1


def test_operator_emergency_interrupts_a_running_ask_and_never_waits_for_the_member(monkeypatch):
    calls = []

    class Session:
        async def call_tool(self, name, arguments):
            calls.append((name, dict(arguments), asyncio.get_running_loop().time()))
            return _text('{"state":"HOLDING"}')

    class Commander:
        async def interrupt(self):
            pass

    # A member whose turn never ends and whose abort is slow.
    member = _Member(hold=True, interrupt_s=0.3)
    crew, _, _ = _started(monkeypatch, member)
    commander = HorusCommander(_MCP_URL, _MAIN_TOKEN, _settings(), crew=crew)
    commander._mcp_session = Session()
    commander.backend = Commander()

    async def scenario():
        asking = asyncio.create_task(crew.ask("planner", "route north"))
        await asyncio.sleep(0.05)
        result = await asyncio.wait_for(commander.emergency("hold"), 2.0)
        error = (await asyncio.gather(asking, return_exceptions=True))[0]
        return result, error

    result, error = asyncio.run(scenario())

    assert '"state":"HOLDING"' in result
    assert isinstance(error, CrewError) and "stopped by an operator emergency" in str(error)
    ((name, arguments, called_at),) = calls
    assert (name, arguments) == ("operator_emergency", {"action": "hold"})
    # The hold reached the drone board before the member's slow abort finished.
    assert called_at < member.interrupted[0]


def test_crew_refuses_unsafe_settings():
    with pytest.raises(ValueError, match="must differ from the commander's drone board token"):
        Crew(_MCP_URL, _settings(), {"planner": _MAIN_TOKEN}, _ENDPOINT, commander_token=_MAIN_TOKEN)
    # The commander's model waits for the planner; it must answer before the commander gives up.
    with pytest.raises(ValueError, match=r"planner_timeout_s \(180\) must be below commander.timeout_s \(180\)"):
        Crew(_MCP_URL, CommanderSettings(), {"planner": _PLANNER_TOKEN}, _ENDPOINT, commander_token=_MAIN_TOKEN)


def test_no_planner_token_means_no_crew():
    settings = CommanderSettings(timeout_s=900)
    assert Crew.from_environment(_MCP_URL, settings, _ENDPOINT, commander_token=_MAIN_TOKEN, environ={}) is None
    assert Crew.from_environment(
        _MCP_URL, settings, _ENDPOINT, commander_token=_MAIN_TOKEN,
        environ={"HORUS_MCP_PLANNER_TOKEN": "  "},
    ) is None
    crew = Crew.from_environment(
        _MCP_URL, settings, _ENDPOINT, commander_token=_MAIN_TOKEN,
        environ={"HORUS_MCP_PLANNER_TOKEN": _PLANNER_TOKEN},
    )
    assert crew is not None and crew.roles == ("planner",)


def test_commander_prompt_names_the_planner_only_with_a_crew():
    from mcp.server.fastmcp import FastMCP

    mcp = FastMCP("test")
    guidance.register(mcp, SimpleNamespace(config=HorusConfig()))

    async def read():
        plain = await mcp.get_prompt("horus_commander")
        crewed = await mcp.get_prompt("horus_commander", {"crew": "planner"})
        planner = await mcp.get_prompt("horus_planner")
        helper = await mcp.get_prompt("horus_crew_helper", {"role": "planner"})
        brief = list(await mcp.read_resource("horus://mission/brief"))
        return plain, crewed, planner, helper, brief

    plain, crewed, planner, helper, brief = asyncio.run(read())
    plain_text = plain.messages[0].content.text
    crewed_text = crewed.messages[0].content.text
    # Without a crew the commander gets exactly today's instructions.
    assert plain_text == brief[0].content and "ask_planner" not in plain_text
    assert crewed_text.startswith(plain_text) and "ask_planner" in crewed_text
    planner_text = planner.messages[0].content.text
    assert "delegate(parts)" in planner_text and "mark_place" in planner_text
    helper_text = helper.messages[0].content.text
    assert "get_state" in helper_text and "plan_route" in helper_text
    assert "mark_place" not in helper_text
    assert "never fly" in helper_text and "never talk to the commander" in helper_text


# --- The crew endpoint on the AI pilot service. --------------------------------------------------


def test_control_app_event_hub_redacts_crew_credentials(monkeypatch):
    crew, _, _ = _started(monkeypatch, _Member())
    commander = HorusCommander(_MCP_URL, _MAIN_TOKEN, CommanderSettings(timeout_s=900), crew=crew)
    app = create_app(commander, _COMMANDER_TOKEN)

    published = app.event_hub.publish({"kind": "test", "text": crew.token})

    assert published["text"] == "[REDACTED]"


def test_crew_endpoint_refuses_a_wrong_token_and_answers_ask_planner_over_mcp(monkeypatch, serve):
    member = _Member()
    crew, _, _ = _started(monkeypatch, member, CommanderSettings(timeout_s=900))
    commander = HorusCommander(_MCP_URL, _MAIN_TOKEN, CommanderSettings(timeout_s=900), crew=crew)
    running = serve(create_app(commander, _COMMANDER_TOKEN))
    base = f"http://127.0.0.1:{running.port}"
    request = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
    headers = {"accept": "application/json, text/event-stream"}

    def post(path, token):
        return httpx.post(f"{base}{path}", json=request, headers={**headers, "authorization": f"Bearer {token}"})

    # Neither a wrong token nor a control app token opens the crew endpoint, and the crew's token
    # opens nothing else.
    assert post(CREW_PATH, "wrong").status_code == 401
    assert post(CREW_PATH, _COMMANDER_TOKEN).status_code == 401
    assert post(CREW_PATH, _MAIN_TOKEN).status_code == 401
    assert httpx.post(f"{base}/task", json={"text": "x"}, headers={"authorization": f"Bearer {crew.token}"}).status_code == 401

    async def ask():
        async with open_session(f"{base}{CREW_PATH}", crew.token) as session:
            tools = await session.list_tools()
            result = await session.call_tool("ask_planner", {"request": "route to the kiosk"})
            empty = await session.call_tool("ask_planner", {"request": " "})
            return tools, result, empty

    tools, result, empty = asyncio.run(ask())

    assert [tool.name for tool in tools.tools] == ["ask_planner"]
    assert result.isError is False
    assert json.loads(result.content[0].text)["route"] == _ROUTE
    assert member.sent == ["[commander] route to the kiosk"]
    assert empty.isError is True and "needs a request" in empty.content[0].text


def test_without_a_crew_the_service_has_no_crew_endpoint():
    commander = HorusCommander(_MCP_URL, _MAIN_TOKEN, CommanderSettings())
    app = create_app(commander, _COMMANDER_TOKEN)
    transport = httpx.ASGITransport(app=app)

    async def post(token):
        async with httpx.AsyncClient(transport=transport, base_url="http://127.0.0.1:8766") as client:
            return await client.post(CREW_PATH, json={}, headers={"authorization": f"Bearer {token}"})

    assert asyncio.run(post(_COMMANDER_TOKEN)).status_code == 404
    assert asyncio.run(post("anything")).status_code == 401


# --- The commander's backends name the crew server. ----------------------------------------------


_FAKE_CLAUDE = r'''
import json, os, sys
from pathlib import Path
args = sys.argv[1:]
Path(os.environ["HORUS_FAKE_ARGS"]).write_text(json.dumps(args))
config = json.loads(Path(args[args.index("--mcp-config") + 1]).read_text())
Path(os.environ["HORUS_FAKE_CONFIG"]).write_text(json.dumps(config))
servers = [{"name": name} for name in os.environ["HORUS_FAKE_SERVERS"].split(",")]
print(json.dumps({"type": "system", "subtype": "init", "mcp_servers": servers}), flush=True)
for line in sys.stdin:
    message = json.loads(line)
    if message.get("type") == "control_request":
        continue
    print(json.dumps({"type": "result", "subtype": "success", "result": "ok",
                      "usage": {"input_tokens": 1000, "cache_read_input_tokens": 200,
                                "output_tokens": 5}}), flush=True)
'''


def _crew_server(monkeypatch):
    _, server, _ = _started(monkeypatch, _Member())
    return server


def _fake_claude(tmp_path, monkeypatch, servers):
    executable = tmp_path / "fake-claude"
    executable.write_text(f"#!{sys.executable}\n{_FAKE_CLAUDE}", encoding="utf-8")
    executable.chmod(0o755)
    monkeypatch.setenv("HORUS_FAKE_ARGS", str(tmp_path / "args.json"))
    monkeypatch.setenv("HORUS_FAKE_CONFIG", str(tmp_path / "config.json"))
    monkeypatch.setenv("HORUS_FAKE_SERVERS", servers)
    return executable


def test_claude_code_command_line_names_the_crew_server(tmp_path, monkeypatch):
    server = _crew_server(monkeypatch)
    executable = _fake_claude(tmp_path, monkeypatch, "horus,crew")
    session = ClaudeCodeSession(
        _MCP_URL, _MAIN_TOKEN, CommanderSettings(claude_command=str(executable), timeout_s=5.0),
        "prompt", crew=server,
    )

    async def scenario():
        answer = await session.send("[operator] go")
        await session.close()
        return answer

    assert asyncio.run(scenario()) == "ok"
    config = json.loads((tmp_path / "config.json").read_text())
    assert config["mcpServers"]["crew"] == {
        "type": "http",
        "url": _ENDPOINT,
        "headers": {"Authorization": f"Bearer {server.token}"},
        "timeout": int(server.call_timeout_s * 1000),
    }
    assert config["mcpServers"]["horus"]["headers"] == {"Authorization": f"Bearer {_MAIN_TOKEN}"}
    args = json.loads((tmp_path / "args.json").read_text())
    allowed = args[args.index("--allowedTools") + 1 : args.index("--disallowedTools")]
    assert allowed == ["mcp__horus__*", "mcp__crew__*"]


def test_claude_code_reports_the_prompt_tokens_of_its_last_turn(tmp_path, monkeypatch):
    server = _crew_server(monkeypatch)
    executable = _fake_claude(tmp_path, monkeypatch, "horus,crew")
    session = ClaudeCodeSession(
        _MCP_URL, _MAIN_TOKEN, CommanderSettings(claude_command=str(executable), timeout_s=5.0),
        "prompt", crew=server,
    )

    async def scenario():
        await session.send("[operator] go")
        load = session.conversation_load()
        await session.close()
        return load

    load = asyncio.run(scenario())

    assert load["source"] == "usage" and load["tokens"] == 1200
    assert load["chars"] > 0


def test_claude_code_session_without_the_crew_server_is_refused(tmp_path, monkeypatch):
    server = _crew_server(monkeypatch)
    executable = _fake_claude(tmp_path, monkeypatch, "horus")
    session = ClaudeCodeSession(
        _MCP_URL, _MAIN_TOKEN, CommanderSettings(claude_command=str(executable), timeout_s=5.0),
        "prompt", crew=server,
    )

    async def scenario():
        try:
            with pytest.raises(RuntimeError, match=r"MCP servers \['crew', 'horus'\]"):
                await session.send("[operator] go")
        finally:
            await session.close()

    asyncio.run(scenario())


_FAKE_OMP = r'''
import json, os, sys
from pathlib import Path
Path(os.environ["HORUS_FAKE_CONFIG"]).write_text(Path(".omp/mcp.json").read_text())
def emit(frame):
    print(json.dumps(frame), flush=True)
emit({"type": "ready", "protocolVersion": 1, "supportedProtocolVersions": [1]})
for line in sys.stdin:
    message = json.loads(line)
    kind = message.get("type")
    if kind == "get_state":
        tools = [{"name": name} for name in os.environ["HORUS_FAKE_TOOLS"].split(",")]
        emit({"id": message["id"], "type": "response", "success": True, "data": {"dumpTools": tools}})
    elif kind == "prompt":
        emit({"id": message["id"], "type": "response", "command": "prompt", "success": True})
        emit({"type": "tool_execution_start", "toolCallId": "c1", "toolName": "mcp__crew_ask_planner",
              "args": {"i": "intent", "request": "route north"}})
        emit({"type": "tool_execution_end", "toolCallId": "c1", "toolName": "mcp__crew_ask_planner",
              "result": {"content": [{"type": "text", "text": "{}"}]}, "isError": False})
        emit({"type": "message_end", "message": {"role": "assistant",
              "content": [{"type": "text", "text": "ok"}], "stopReason": "stop"}})
        emit({"type": "prompt_result", "id": message["id"], "status": "completed"})
'''


def _fake_omp(tmp_path, monkeypatch, tools):
    executable = tmp_path / "fake-omp"
    executable.write_text(f"#!{sys.executable}\n{_FAKE_OMP}", encoding="utf-8")
    executable.chmod(0o755)
    monkeypatch.setenv("HORUS_FAKE_CONFIG", str(tmp_path / "mcp.json"))
    monkeypatch.setenv("HORUS_FAKE_TOOLS", tools)
    return executable


def test_omp_session_config_names_the_crew_server(tmp_path, monkeypatch):
    server = _crew_server(monkeypatch)
    executable = _fake_omp(tmp_path, monkeypatch, "mcp__horus_get_state,mcp__crew_ask_planner")
    session = OmpSession(
        _MCP_URL, _MAIN_TOKEN, CommanderSettings(provider="omp", omp_command=str(executable), timeout_s=5.0),
        "prompt", crew=server,
    )

    async def scenario():
        records = asyncio.create_task(_records(session))
        answer = await session.send("[operator] go")
        await session.close()
        return answer, await records

    answer, records = asyncio.run(scenario())

    assert answer == "ok"
    config = json.loads((tmp_path / "mcp.json").read_text())
    assert config["mcpServers"]["crew"] == server.mcp_config()
    assert config["mcpServers"]["crew"]["headers"] == {"Authorization": f"Bearer {server.token}"}
    # The crew's per-call deadline replaces omp's 30 s default, which a planner question outlasts.
    assert config["mcpServers"]["crew"]["timeout"] == int(server.call_timeout_s * 1000)
    tool_use = next(record for record in records if record["kind"] == "tool_use")
    assert tool_use["tool"] == "ask_planner" and tool_use["args"] == {"request": "route north"}
    assert server.token not in json.dumps([{k: v for k, v in r.items() if k != "image"} for r in records])


def test_omp_reports_a_character_proxy_because_it_has_no_usage(tmp_path, monkeypatch):
    server = _crew_server(monkeypatch)
    executable = _fake_omp(tmp_path, monkeypatch, "mcp__horus_get_state,mcp__crew_ask_planner")
    session = OmpSession(
        _MCP_URL, _MAIN_TOKEN,
        CommanderSettings(provider="omp", omp_command=str(executable), timeout_s=5.0),
        "prompt", crew=server,
    )

    async def scenario():
        records = asyncio.create_task(_records(session))
        await session.send("[operator] go")
        load = session.conversation_load()
        await session.close()
        return load, await records

    load, _ = asyncio.run(scenario())

    assert load["source"] == "proxy" and load["tokens"] is None
    assert load["chars"] > 0


def test_omp_session_refuses_to_start_without_the_crew_tools(tmp_path, monkeypatch):
    server = _crew_server(monkeypatch)
    monkeypatch.setattr(backends, "_OMP_TOOL_SURFACE_TIMEOUT_S", 0.5)
    executable = _fake_omp(tmp_path, monkeypatch, "mcp__horus_get_state")
    session = OmpSession(
        _MCP_URL, _MAIN_TOKEN, CommanderSettings(provider="omp", omp_command=str(executable), timeout_s=5.0),
        "prompt", crew=server,
    )

    async def scenario():
        try:
            with pytest.raises(RuntimeError, match="did not load the crew tools mcp__crew_ask_planner"):
                await session.send("[operator] go")
        finally:
            await session.close()

    asyncio.run(scenario())


async def _records(session):
    return [dict(record) async for record in session.stream_records()]


# --- The whole AI pilot: commander and planner on an API provider. -------------------------------


def _install_openai(monkeypatch, requests):
    """A fake OpenAI SDK: the commander asks the planner once, the planner calls plan_route once."""

    def reply(arguments):
        messages = arguments["messages"]
        planner = messages[0]["content"].startswith("horus_planner")
        answered = any(message.get("role") == "tool" for message in messages)
        if planner:
            call = None if answered else ("plan_route", {"north_m": 120, "east_m": 35, "mode": "fixed", "altitude_m": 40})
            text = _ANSWER
        else:
            call = None if answered else ("ask_planner", {"request": "route to the kiosk at 40 m"})
            text = "Flying the planner's route."
        if call is None:
            message = SimpleNamespace(content=text, tool_calls=None)
            message.model_dump = lambda exclude_none=False: {"role": "assistant", "content": text}
        else:
            tool_call = SimpleNamespace(id="call-1", function=SimpleNamespace(name=call[0], arguments=json.dumps(call[1])))
            message = SimpleNamespace(content=None, tool_calls=[tool_call])
            message.model_dump = lambda exclude_none=False: {
                "role": "assistant",
                "tool_calls": [{"id": "call-1", "type": "function",
                                "function": {"name": call[0], "arguments": json.dumps(call[1])}}],
            }
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    class Completions:
        async def create(self, **arguments):
            requests.append(arguments)
            return reply(arguments)

    module = ModuleType("openai")
    module.AsyncOpenAI = lambda **kwargs: SimpleNamespace(chat=SimpleNamespace(completions=Completions()))
    monkeypatch.setitem(sys.modules, "openai", module)


class _DroneBoard:
    """One drone board session per token: the main token's or the planner role's."""

    def __init__(self, token, log):
        self.token, self.log = token, log

    async def get_prompt(self, name, arguments=None):
        self.log.append(("get_prompt", self.token, name, arguments))
        return _prompt(f"{name} instructions")

    async def list_tools(self):
        names = ["get_state", "plan_route"] if self.token == _PLANNER_TOKEN else ["get_state", "goto"]
        return SimpleNamespace(tools=[
            SimpleNamespace(name=name, description=name, inputSchema={"type": "object"}) for name in names
        ])

    async def call_tool(self, name, arguments):
        self.log.append(("call_tool", self.token, name))
        if name == "wait_events":
            await asyncio.sleep(0.05)
            return _text('{"events": [], "last_id": 0}')
        if name == "plan_route":
            return _text(json.dumps(_ROUTE))
        return _text("{}")


@pytest.mark.parametrize("with_crew", [True, False])
def test_commander_asks_the_planner_and_member_records_carry_its_role(monkeypatch, tmp_path, with_crew):
    monkeypatch.delenv("HORUS_EVENT_LOG", raising=False)
    requests, log = [], []
    _install_openai(monkeypatch, requests)

    @asynccontextmanager
    async def fake_open_session(url, token, *, client_name=None):
        yield _DroneBoard(token, log)

    monkeypatch.setattr(agent_module, "open_session", fake_open_session)
    monkeypatch.setattr(crew_module, "open_session", fake_open_session)
    settings = CommanderSettings(provider="openai", model="m", timeout_s=900)
    crew = _crew(settings) if with_crew else None
    events_path = tmp_path / "events.jsonl"
    published = []
    commander = HorusCommander(
        _MCP_URL, _MAIN_TOKEN, settings, api_key="key", crew=crew,
        event_log=JsonlEventLog(events_path), event_callback=published.append,
    )

    async def scenario():
        running = asyncio.create_task(commander.run())
        result = await asyncio.wait_for(commander.submit_task("fly to the kiosk at 40 m"), 5)
        await asyncio.sleep(0.2)  # the last records reach the log
        await commander.stop()
        await asyncio.wait_for(running, 5)
        return result

    result = asyncio.run(scenario())

    assert result == "Flying the planner's route."
    commander_tools = {tool["function"]["name"] for tool in requests[0]["tools"]}
    logged = [json.loads(line) for line in events_path.read_text().splitlines()]
    if not with_crew:
        # No crew: no ask_planner, and the commander's prompt is requested exactly as before.
        assert "ask_planner" not in commander_tools
        assert ("get_prompt", _MAIN_TOKEN, "horus_commander", None) in log
        assert all("role" not in record for record in logged)
        return
    assert "ask_planner" in commander_tools
    assert ("get_prompt", _MAIN_TOKEN, "horus_commander", {"crew": "planner"}) in log
    # The planner ran in its own chat with its own token and tools, and never got ask_planner.
    planner_requests = [r for r in requests if r["messages"][0]["content"].startswith("horus_planner")]
    assert planner_requests
    assert {tool["function"]["name"] for tool in planner_requests[0]["tools"]} == {
        "get_state", "plan_route", "delegate"}
    assert ("call_tool", _PLANNER_TOKEN, "plan_route") in log
    assert not any(entry[:2] == ("call_tool", _MAIN_TOKEN) and entry[2] == "plan_route" for entry in log)
    # The commander's tool result is the planner's route.
    commander_result = next(
        record for record in logged if record["kind"] == "tool_result" and "role" not in record
        and "waypoints" in record["summary"]
    )
    assert json.loads(commander_result["summary"])["route"] == _ROUTE
    # Every planner record is tagged, on the event log and on what /events publishes.
    for records in (logged, published):
        planner_records = [record for record in records if record.get("role") == "planner"]
        assert {"tool_use", "tool_result", "final_result"} <= {record["kind"] for record in planner_records}
        assert any(record.get("tool") == "plan_route" for record in planner_records)
        commander_uses = [r for r in records if r["kind"] == "tool_use" and "role" not in r]
        assert [r["tool"] for r in commander_uses] == ["ask_planner"]
    assert _PLANNER_TOKEN not in events_path.read_text()


def test_member_pictures_are_kept_with_the_members_role(monkeypatch):
    monkeypatch.delenv("HORUS_EVENT_LOG", raising=False)
    class Pictures:
        async def stream_records(self):
            yield {"source": "omp", "kind": "ai_view", "tool": "get_frame", "tool_use_id": "c1",
                   "mime_type": "image/jpeg", "image": b"\xff\xd8picture"}
            yield {"source": "omp", "kind": "tool_use", "tool": "get_frame", "args": {}}

    published = []
    commander = HorusCommander(_MCP_URL, _MAIN_TOKEN, CommanderSettings(), event_callback=published.append)
    app = create_app(commander, _COMMANDER_TOKEN)

    asyncio.run(commander._forward_backend_records(Pictures(), role="planner"))

    view = commander.ai_views.latest()
    assert view.metadata()["role"] == "planner"
    assert published[0]["kind"] == "ai_view" and published[0]["role"] == "planner"
    assert published[1]["role"] == "planner"
    replay = app.event_hub.events_after(0)
    assert [event.get("role") for event in replay] == ["planner", "planner"]


# --- The seam: the real drone board and the real AI pilot, only the model scripted. --------------


def _scripted_openai(monkeypatch, commander_turn, planner_turn, requests):
    """A fake OpenAI SDK: each chat's next step comes from its script, by the chat's system prompt
    (the drone board's horus_planner text starts with "You are the planner")."""

    def message(step, index):
        if step[0] == "text":
            text = step[1]
            reply = SimpleNamespace(content=text, tool_calls=None)
            reply.model_dump = lambda exclude_none=False: {"role": "assistant", "content": text}
            return reply
        name, arguments = step[1], json.dumps(step[2])
        call_id = f"call-{index}"
        reply = SimpleNamespace(content=None, tool_calls=[
            SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=arguments))
        ])
        reply.model_dump = lambda exclude_none=False: {"role": "assistant", "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}
        ]}
        return reply

    class Completions:
        async def create(self, **arguments):
            messages = [dict(item) for item in arguments["messages"]]
            planner = messages[0]["content"].startswith("You are the planner")
            results = [item["content"] for item in messages if item.get("role") == "tool"]
            requests.append({"planner": planner, "tools": arguments["tools"], "results": results})
            step = (planner_turn if planner else commander_turn)(results)
            return SimpleNamespace(choices=[SimpleNamespace(message=message(step, len(results)))])

    module = ModuleType("openai")
    module.AsyncOpenAI = lambda **kwargs: SimpleNamespace(chat=SimpleNamespace(completions=Completions()))
    monkeypatch.setitem(sys.modules, "openai", module)


def test_real_drone_board_and_ai_pilot_agree_on_the_planner_contract(serve, monkeypatch, tmp_path):
    from horus.config import MapSettings
    from horus.executor import HorusExecutor
    from horus.flight import Pose
    from horus.mcp_server.server import create_application, create_mcp
    from tests.fakes import FakeFlight, executor_settings, write_height_map

    monkeypatch.delenv("HORUS_EVENT_LOG", raising=False)
    # One 60 m block across the straight line from the vehicle (10, 10) to the goal (150, 50).
    heights = write_height_map(
        tmp_path / "heights", lambda n, e: 60.0 if 70.0 <= n <= 90.0 and e <= 120.0 else 0.0, [(0, 0)]
    )
    flight = FakeFlight(Pose(10.0, 10.0, 20.0))
    executor = HorusExecutor(flight, executor_settings(), autostart=False)
    board_log = tmp_path / "board-events.jsonl"
    monkeypatch.setenv("HORUS_MCP_PLANNER_TOKEN", _PLANNER_TOKEN)
    board = serve(create_application(
        create_mcp(HorusConfig(map=MapSettings(heights_path=str(heights))), executor, flight, None,
                   event_log=JsonlEventLog(board_log)),
        token=_MAIN_TOKEN,
    ))
    goal = {"north_m": 150.0, "east_m": 50.0, "mode": "fixed", "altitude_m": 20.0}
    goto = {"pose": {"north_m": 150.0, "east_m": 50.0, "up_m": 20.0}}

    def commander_turn(results):
        # The commander tries the crew tool itself, then asks its planner, then reports.
        return [("tool", "plan_route", goal),
                ("tool", "ask_planner", {"request": "route to north 150 east 50 at 20 m"}),
                ("text", "Route received; not flying it.")][len(results)]

    def planner_turn(results):
        # The planner plans, tries to fly, then answers plan_route's result unchanged.
        if len(results) < 2:
            return [("tool", "plan_route", goal), ("tool", "goto", goto)][len(results)]
        return ("text", json.dumps({"summary": "around the block at 20 m", "route": json.loads(results[0])}))

    requests = []
    _scripted_openai(monkeypatch, commander_turn, planner_turn, requests)
    settings = CommanderSettings(provider="openai", model="m", base_url="http://fake.invalid/v1", timeout_s=900)
    crew = Crew(board.url, settings, {"planner": _PLANNER_TOKEN}, _ENDPOINT, commander_token=_MAIN_TOKEN)
    ai_log = tmp_path / "ai-pilot-events.jsonl"
    commander = HorusCommander(
        board.url, _MAIN_TOKEN, settings, api_key="key", crew=crew, event_log=JsonlEventLog(ai_log)
    )

    async def scenario():
        running = asyncio.create_task(commander.run())
        result = await asyncio.wait_for(commander.submit_task("plan a route to north 150 east 50"), 30)
        await asyncio.sleep(0.2)  # the last records reach the log
        await commander.stop()
        await asyncio.wait_for(running, 30)
        return result

    try:
        assert asyncio.run(scenario()) == "Route received; not flying it."
    finally:
        executor.close()

    board_records = [json.loads(line) for line in board_log.read_text(encoding="utf-8").splitlines()]
    (board_plan,) = [r for r in board_records if r["tool"] == "plan_route" and r.get("role") == "planner"]
    produced = board_plan["result"]
    produced = json.loads(produced) if isinstance(produced, str) else produced
    # The board really planned around the block: more than the straight line, every leg at 20 m.
    assert len(produced["waypoints"]) > 2
    assert produced["waypoints"][0] == {"north_m": 10.0, "east_m": 10.0, "up_m": 20.0}
    assert produced["waypoints"][-1] == {"north_m": 150.0, "east_m": 50.0, "up_m": 20.0}

    commander_requests = [r for r in requests if not r["planner"]]
    planner_requests = [r for r in requests if r["planner"]]
    # Main token: plan_route is refused by the board with its own text.
    assert commander_requests[1]["results"][0] == (
        "plan_route refused for drone board role main: it is a crew tool (planner)"
    )
    # The commander's ask_planner answer carries plan_route's route unchanged, and the crew's answer
    # check accepts the board's real schema as it is.
    asked = json.loads(commander_requests[2]["results"][1])
    assert asked == {"summary": "around the block at 20 m", "route": produced}
    assert crew_module._planner_answer(json.dumps(asked)) == asked
    # The planner chat sees only its role's tools, and its goto is refused by the board.
    assert {tool["function"]["name"] for tool in planner_requests[0]["tools"]} == {
        "get_state", "get_map", "find_place", "get_area_map", "mark_place", "plan_route",
        "delegate",
    }
    assert planner_requests[2]["results"][1] == (
        "goto refused for drone board role planner: its tools are "
        "find_place, get_area_map, get_map, get_state, mark_place, plan_route"
    )
    assert flight.commands == []
    # Both sides tag the planner's calls with its role; the commander's carry none.
    (board_goto,) = [r for r in board_records if r["tool"] == "goto"]
    assert board_goto["role"] == "planner" and "error" in board_goto["result"]
    (board_main_plan,) = [r for r in board_records if r["tool"] == "plan_route" and "role" not in r]
    assert "crew tool" in board_main_plan["result"]["error"]
    ai_records = [json.loads(line) for line in ai_log.read_text(encoding="utf-8").splitlines()]
    uses = [(r.get("role"), r["tool"]) for r in ai_records if r["kind"] == "tool_use"]
    assert uses == [(None, "plan_route"), (None, "ask_planner"), ("planner", "plan_route"), ("planner", "goto")]
    planner_results = [r for r in ai_records if r["kind"] == "tool_result" and r.get("role") == "planner"]
    assert [r["is_error"] for r in planner_results] == [False, True]
    for log in (ai_log, board_log):
        text = log.read_text(encoding="utf-8")
        assert _PLANNER_TOKEN not in text and _MAIN_TOKEN not in text


# --- Phase 9: the pilot, spotter and safety officer members -------------------------------------

_PILOT_TOKEN = "pilot-role-token"
_SPOTTER_TOKEN = "spotter-role-token"
_SAFETY_TOKEN = "safety-officer-role-token"
_CREW_TOKENS = {
    "planner": _PLANNER_TOKEN,
    "pilot": _PILOT_TOKEN,
    "spotter": _SPOTTER_TOKEN,
    "safety_officer": _SAFETY_TOKEN,
}
_MEMBER_PROMPTS = {
    "planner": "horus_planner",
    "pilot": "horus_pilot",
    "spotter": "horus_spotter",
    "safety_officer": "horus_safety_officer",
}
_ASK_TOOLS = {
    "planner": "ask_planner",
    "pilot": "ask_pilot",
    "spotter": "ask_spotter",
    "safety_officer": "ask_safety_officer",
}
_MEMBER_REPLIES = {
    "planner": _ANSWER,
    "pilot": json.dumps({
        "summary": "took off and flew to 2 m north, now holding",
        "state": "held",
        "tasks": [{"task_id": "abc123", "tool": "goto", "status": "succeeded"}],
        "next": "land if the operator says so",
    }),
    "spotter": json.dumps({
        "summary": "a crate beside the pad",
        "observations": [{"text": "wooden crate", "candidate_id": 3,
                          "north_m": 4.0, "east_m": -2.0}],
        "hazards": [],
        "camera": {"looked": True, "pitch_deg": -20.0, "yaw_deg": 30.0},
    }),
    "safety_officer": json.dumps({
        "summary": "clear to climb, one caution",
        "verdict": "caution",
        "hazards": [{"text": "tree near the route", "severity": "caution",
                     "evidence": "proximity 3.0 m, 0.4 s old"}],
        "advice": "climb 2 m before the turn",
    }),
}


def _four_crew(settings=None) -> Crew:
    return Crew(
        _MCP_URL, settings or _settings(), dict(_CREW_TOKENS), _ENDPOINT,
        commander_token=_MAIN_TOKEN,
    )


def _started_four(monkeypatch, backends, settings=None, events=None, *, helpers=()):
    """A four-member crew started on a fake prompt session; ``backends`` maps role to backend and
    the helper backends come from ``helpers`` in order."""
    built: list[dict] = []
    pending_helpers = list(helpers)

    async def create_backend(settings, server_url, token, prompt, **kwargs):
        record = {"token": token, "prompt": prompt, **kwargs}
        built.append(record)
        if prompt.startswith("horus_crew_helper"):
            if not pending_helpers:
                raise AssertionError("more helper backends were opened than the test provides")
            return pending_helpers.pop(0)
        role = next(role for role, name in _MEMBER_PROMPTS.items() if prompt.startswith(name))
        record["role"] = role
        return backends[role]

    monkeypatch.setattr(crew_module, "create_backend", create_backend)
    crew = _four_crew(settings)
    server = asyncio.run(crew.start(
        _PromptSession(), (events if events is not None else []).append))
    # Direct delegate tests stand in for an active member ask; production _run owns the deadline.
    for active in crew._members.values():
        active.deadline = float("inf")
    return crew, server, built


def test_four_members_start_each_with_its_own_chat_token_and_prompt(monkeypatch):
    backends = {role: _Member() for role in _MEMBER_PROMPTS}
    crew, server, built = _started_four(monkeypatch, backends)

    assert crew.roles == ("planner", "pilot", "spotter", "safety_officer")
    assert [tool.name for tool in server.tools] == [
        "ask_planner", "ask_pilot", "ask_spotter", "ask_safety_officer"]
    assert {record["role"]: record["token"] for record in built} == _CREW_TOKENS
    assert {record["role"]: record["prompt"] for record in built} == {
        role: f"{name} instructions" for role, name in _MEMBER_PROMPTS.items()}
    member_servers = {record["role"]: record["crew"] for record in built}
    assert all([tool.name for tool in entry.tools] == ["delegate"] for entry in member_servers.values())
    assert len({entry.token for entry in member_servers.values()}) == 4
    for role, entry in member_servers.items():
        assert entry.url == f"{_ENDPOINT}/{role}"


def test_each_member_answers_its_contract(monkeypatch):
    backends = {role: _Member(_MEMBER_REPLIES[role]) for role in _MEMBER_PROMPTS}
    crew, _, _ = _started_four(monkeypatch, backends)

    answers = {
        role: json.loads(asyncio.run(crew.ask(role, "go ahead")))
        for role in _MEMBER_PROMPTS
    }

    assert answers["pilot"] == {
        "summary": "took off and flew to 2 m north, now holding",
        "state": "held",
        "tasks": [{"task_id": "abc123", "tool": "goto", "status": "succeeded"}],
        "next": "land if the operator says so",
    }
    assert answers["spotter"]["observations"] == [
        {"text": "wooden crate", "candidate_id": 3, "north_m": 4.0, "east_m": -2.0}]
    assert answers["spotter"]["camera"] == {"looked": True, "pitch_deg": -20.0, "yaw_deg": 30.0}
    assert answers["safety_officer"]["verdict"] == "caution"
    assert answers["safety_officer"]["hazards"] == [{
        "text": "tree near the route", "severity": "caution",
        "evidence": "proximity 3.0 m, 0.4 s old"}]
    assert answers["planner"] == {"summary": "home to the kiosk at 40 m, 125 m", "route": _ROUTE}


@pytest.mark.parametrize(
    ("role", "answer", "message"),
    [
        ("pilot", json.dumps({"summary": "x", "state": "cruising", "tasks": []}),
         "state must be one of"),
        ("pilot", json.dumps({"summary": "x", "state": "flying",
                              "tasks": [{"tool": "goto", "status": "running"}]}),
         "task_id"),
        ("spotter", json.dumps({"summary": "x", "observations": [{"candidate_id": 4}]}),
         "needs a text"),
        ("spotter", json.dumps({"summary": "x", "observations": [], "camera": {"pitch_deg": "down"}}),
         "must be finite"),
        ("safety_officer", json.dumps({"summary": "x", "verdict": "maybe"}), "verdict must be one of"),
        ("safety_officer", json.dumps({"summary": "x", "verdict": "stop",
                                       "hazards": [{"text": "wall", "severity": "bad"}]}),
         "severity must be one of"),
    ],
)
def test_a_members_invalid_answer_is_a_tool_error(monkeypatch, role, answer, message):
    backends = {name: _Member() for name in _MEMBER_PROMPTS}
    backends[role] = _Member(answer)
    crew, _, _ = _started_four(monkeypatch, backends)

    with pytest.raises(CrewError, match=message):
        asyncio.run(crew.ask(role, "check this"))


def test_every_member_has_its_settings_and_the_agent_cap_covers_them():
    from horus.commander.crew import MEMBERS
    from horus.config import CrewSettings

    settings = CrewSettings()
    for spec in MEMBERS:
        assert hasattr(settings, f"{spec.role}_model")
        assert spec.timeout_s(CommanderSettings(timeout_s=900, crew={})) > 0
    assert settings.max_agents == 8
    assert settings.depth == 2
    with pytest.raises(ValueError, match="must cover the commander"):
        _four_crew(_settings(max_agents=4))


def test_a_member_without_its_settings_fails_clearly():
    from horus.commander.crew import PILOT

    with pytest.raises(ValueError, match="commander.crew.pilot_timeout_s is missing"):
        PILOT.timeout_s(SimpleNamespace(crew=SimpleNamespace()))
    with pytest.raises(ValueError, match="commander.crew.pilot_model is missing"):
        PILOT.settings(SimpleNamespace(crew=SimpleNamespace(), provider="omp"))


def test_credentials_cover_every_derived_helper_token(monkeypatch):
    from horus.commander.backends import redact_secret
    from horus.mcp_server.roles import HELPER_SLOTS

    members = {role: _Member() for role in _MEMBER_PROMPTS}
    crew, _, _ = _started_four(monkeypatch, members)

    credentials = set(crew.credentials)
    for role, token in _CREW_TOKENS.items():
        for slot in range(1, HELPER_SLOTS + 1):
            assert helper_token(token, role, slot) in credentials
    # The redaction the commander applies to every record really removes them.
    for credential in crew.credentials:
        assert redact_secret(f"x{credential}y", credential) == "x[REDACTED]y"


def test_emergency_and_reset_cover_every_member_and_helper(monkeypatch):
    helper = _Member(hold=True)
    backends = {role: _Member(hold=True) for role in _MEMBER_PROMPTS}
    crew, _, _ = _started_four(monkeypatch, backends, helpers=[helper])

    async def scenario():
        delegate = asyncio.create_task(crew.delegate("pilot", ["watch the corner"]))
        await asyncio.sleep(0.05)
        asks = [asyncio.create_task(crew.ask(role, "go")) for role in _MEMBER_PROMPTS]
        await asyncio.sleep(0.05)
        await crew.interrupt("an operator emergency")
        results = await asyncio.gather(*asks, return_exceptions=True)
        delegate_result = await asyncio.gather(delegate, return_exceptions=True)
        await crew.reset()
        return results, delegate_result

    results, delegate_result = asyncio.run(scenario())

    assert all(isinstance(result, CrewError) for result in results)
    assert all(backends[role].interrupted for role in _MEMBER_PROMPTS)
    assert all(backends[role].resets == 1 for role in _MEMBER_PROMPTS)
    # The delegate's helper session was closed with the rest of the tree, not left running.
    assert helper.closed and not helper.interrupted
    stopped = delegate_result[0]
    assert isinstance(stopped, (CrewError, asyncio.CancelledError)) or (
        "stopped by the AI pilot" in json.loads(stopped)["parts"][0]["error"]
    )


def test_a_pilot_question_times_out_with_its_own_setting_and_stops_its_turn(monkeypatch):
    backends = {role: _Member() for role in _MEMBER_PROMPTS}
    backends["pilot"] = _Member(hold=True)
    crew, _, _ = _started_four(monkeypatch, backends, _settings(pilot_timeout_s=0.2))

    with pytest.raises(CrewError) as caught:
        asyncio.run(crew.ask("pilot", "take off to 2 m and go north"))

    assert "commander.crew.pilot_timeout_s" in str(caught.value)
    assert backends["pilot"].interrupted


def test_a_pilot_helper_gets_its_derived_token_and_the_reduced_prompt(monkeypatch):
    helper = _Member("the corner is clear")
    backends = {role: _Member() for role in _MEMBER_PROMPTS}
    crew, _, built = _started_four(monkeypatch, backends, helpers=[helper])

    answer = json.loads(asyncio.run(crew.delegate("pilot", ["watch the corner"])))

    assert answer == {"parts": [{"part": 1, "answer": "the corner is clear"}]}
    helper_build = next(record for record in built if record["prompt"].startswith("horus_crew_helper"))
    assert helper_build["token"] == helper_token(_PILOT_TOKEN, "pilot", 1)
    assert helper_build["token"] != _PILOT_TOKEN


def test_a_pilot_answer_names_a_task_the_commander_reads_itself(serve, monkeypatch):
    """The pilot's report is data; the commander's own token reads the real task status."""
    from horus.executor import HorusExecutor
    from horus.mcp_client import call_json
    from horus.mcp_server.server import create_application, create_mcp
    from tests.fakes import FakeFlight, executor_settings

    flight = FakeFlight()
    executor = HorusExecutor(flight, executor_settings(), autostart=False)
    monkeypatch.delenv("HORUS_EVENT_LOG", raising=False)
    for env in crew_module_roles_env().values():
        monkeypatch.delenv(env, raising=False)
    for role, token in _CREW_TOKENS.items():
        monkeypatch.setenv(crew_module_roles_env()[role], token)
    board = serve(create_application(create_mcp(HorusConfig(), executor, flight, None), token=_MAIN_TOKEN))

    def board_call(token, tool, arguments=None):
        async def run():
            async with open_session(board.url, token) as session:
                return await call_json(session, tool, arguments or {})
        return asyncio.run(run())

    placed = board_call(_PILOT_TOKEN, "goto", {"pose": {"north_m": 3.0, "east_m": 0.0, "up_m": 2.0}})
    executor.tick()  # the executor picks the move up: the task is running now
    assert board_call(_PILOT_TOKEN, "get_task_status", {"task_id": placed["task_id"]})["status"] == "running"

    answer = json.dumps({
        "summary": "flying to 3 m north",
        "state": "flying",
        "tasks": [{"task_id": placed["task_id"], "tool": "goto", "status": "running"}],
        "next": "hold when it arrives",
    })
    monkeypatch.setattr(crew_module, "create_backend", _backend_factory(_Member(answer)))
    crew = Crew(board.url, _settings(), {"pilot": _PILOT_TOKEN}, _ENDPOINT, commander_token=_MAIN_TOKEN)
    asyncio.run(crew.start(_PromptSession(), lambda event: None))

    reported = json.loads(asyncio.run(crew.ask("pilot", "fly to 3 m north")))
    read = board_call(_MAIN_TOKEN, "get_task_status", {"task_id": reported["tasks"][0]["task_id"]})
    assert reported["state"] == "flying" and read["status"] == "running"
    assert read["task_id"] == placed["task_id"]
    executor.close()


def crew_module_roles_env():
    from horus.mcp_server.roles import CREW_ROLES
    return {role.name: role.token_env for role in CREW_ROLES}


@pytest.mark.parametrize(
    ("provider", "field"),
    [("omp", "omp_model"), ("claude-code", "claude_model"), ("openai", "model")],
)
def test_each_member_runs_the_commanders_provider_with_its_own_model_and_crew_server(
    monkeypatch, provider, field
):
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def _member_session(url, token, *, client_name=None):
        yield None

    # The API providers open a member session on the drone board; this test checks the wiring only.
    monkeypatch.setattr(crew_module, "open_session", _member_session)
    built: list[dict] = []

    async def create_backend(settings, server_url, token, prompt, **kwargs):
        built.append({"settings": settings, "token": token, "prompt": prompt, **kwargs})
        return _Member()

    monkeypatch.setattr(crew_module, "create_backend", create_backend)
    crew = _four_crew(CommanderSettings(
        provider=provider, timeout_s=900, **{field: "base-model"},
        crew={"planner_timeout_s": 10.0, "pilot_model": "pilot-model"},
    ))

    asyncio.run(crew.start(_PromptSession(), lambda event: None))

    by_role = {
        next(role for role, name in _MEMBER_PROMPTS.items() if record["prompt"].startswith(name)): record
        for record in built
    }
    assert getattr(by_role["pilot"]["settings"], field) == "pilot-model"
    for role in ("planner", "spotter", "safety_officer"):
        assert getattr(by_role[role]["settings"], field) == "base-model"
    for role, record in by_role.items():
        assert record["crew"].url == f"{_ENDPOINT}/{role}"
        assert record["token"] == _CREW_TOKENS[role]
    assert len({record["crew"].token for record in by_role.values()}) == 4
