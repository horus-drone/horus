"""The commander's crew (diagram block Crew ``#5c06``): members the commander asks, each its own
chat with the AI model and its own drone board role token.

The drone board itself refuses every tool outside a member's role, so a member's scope never rests
on its prompt. A member never flies and never talks to the operator: the commander keeps both, and
a member's answer is data the commander acts on one move at a time. Phase 7 has one member, the
planner, asked through the commander's tool ``ask_planner``; a later member is one more
:class:`MemberSpec` in :data:`MEMBERS` (its token, prompt, tool and answer check) plus its two
``commander.crew`` settings.

The commander reaches the crew's tools through the AI pilot service's own loopback MCP endpoint
:data:`CREW_PATH` (Claude Code and omp, with a random per-process token) or in process (the API
backends); both end in :meth:`Crew.ask`. Members live for the mission: the commander's mission
reset resets them, and every operator emergency cancels their running questions at once.
"""

from __future__ import annotations

import asyncio
import dataclasses
import hmac
import json
import logging
import math
import os
import re
import secrets
from collections import deque
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from typing import Any

from horus.commander.agent import mcp_prompt_text
from horus.commander.backends import CommanderBackend, CrewServer, create_backend
from horus.config import CommanderSettings
from horus.mcp_client import open_session
from horus.mcp_server.roles import (
    CREW_ROLES,
    HELPER_SLOTS,
    MAX_HELPER_DEPTH,
    CrewRole,
    helper_role_name,
    helper_token,
)

# The crew endpoint's path on the AI pilot service; a member's endpoint is CREW_PATH/<role>.
CREW_PATH = "/crew/mcp"
# A client's deadline for one crew call, beyond the crew's own bound, so the crew's clear error
# reaches the commander before the client gives up.
_CALL_MARGIN_S = 15.0
# A helper's turn ends this long before its parent's question does, so its answer reaches the
# parent before the parent's own bound.
_HELPER_MARGIN_S = 2.0
# A part's answer when opening the helper sessions used up the parent's remaining question time:
# a real Claude Code or omp session takes seconds to start, and that time is the helpers' own.
_LATE_START_ERROR = (
    "the question's time ran out while the helpers started; nothing was answered "
    "(commander.crew.helper_timeout_s)"
)
_API_PROVIDERS = frozenset({"anthropic", "openai"})
# The model setting of each provider; a member's ``<role>_model`` overrides it.
_MODEL_FIELDS = {"claude-code": "claude_model", "omp": "omp_model"}
_EXCERPT = 200
_LOG = logging.getLogger(__name__)


class CrewError(RuntimeError):
    """A crew member could not answer; the commander gets the message as a tool error."""


@dataclass(frozen=True, slots=True)
class MemberSpec:
    """One kind of crew member, on top of its drone board role (``horus.mcp_server.roles``).

    The role's name is the ``role`` tag on every record the member produces and configures it
    through ``commander.crew.<role>_model`` and ``<role>_timeout_s``; its token comes from the
    role's ``token_env``, the same variable the drone board reads.
    """

    drone_role: CrewRole
    prompt: str  # the drone board's MCP prompt with the member's system prompt
    helper_prompt: str  # the drone board's MCP prompt with its helpers' system prompt
    tool: str  # the commander's tool that asks it
    description: str
    parse_answer: Callable[[str], dict[str, Any]]

    @property
    def role(self) -> str:
        return self.drone_role.name

    @property
    def token_env(self) -> str:
        return self.drone_role.token_env

    def timeout_s(self, settings: CommanderSettings) -> float:
        name = f"{self.role}_timeout_s"
        try:
            return float(getattr(settings.crew, name))
        except AttributeError as exc:
            raise ValueError(f"commander.crew.{name} is missing for the {self.role} member") from exc

    def settings(self, settings: CommanderSettings) -> CommanderSettings:
        """The commander's settings with the member's own model, when it names one."""
        name = f"{self.role}_model"
        try:
            model = getattr(settings.crew, name)
        except AttributeError as exc:
            raise ValueError(f"commander.crew.{name} is missing for the {self.role} member") from exc
        if model is None:
            return settings
        return dataclasses.replace(settings, **{_MODEL_FIELDS.get(settings.provider, "model"): model})


def _answer_json(role: str, text: str) -> dict[str, Any]:
    """The one JSON object a member answers with; a single fenced block is accepted too."""
    candidate = text.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", candidate, flags=re.DOTALL)
    if fenced:
        candidate = fenced.group(1)
    try:
        answer = json.loads(candidate)
    except json.JSONDecodeError:
        answer = None
    if not isinstance(answer, dict):
        raise CrewError(f"the {role} did not answer with one JSON object: {_excerpt(text)}")
    return answer


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _planner_answer(text: str) -> dict[str, Any]:
    """``{"summary", "route": plan_route's result}`` or ``{"summary", "reason"}``, checked."""
    answer = _answer_json("planner", text)
    summary = answer.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        raise CrewError(f"the planner's answer has no one-line summary: {_excerpt(text)}")
    summary = " ".join(summary.split())
    route = answer.get("route")
    if isinstance(route, dict):
        waypoints = route.get("waypoints")
        if (
            not isinstance(waypoints, list)
            or not waypoints
            or not all(
                isinstance(point, dict)
                and all(_finite(point.get(axis)) for axis in ("north_m", "east_m", "up_m"))
                for point in waypoints
            )
        ):
            raise CrewError(
                "the planner's route has no waypoints [{north_m, east_m, up_m}, ...]: "
                + _excerpt(text)
            )
        return {"summary": summary, "route": route}
    reason = answer.get("reason")
    if isinstance(reason, str) and reason.strip():
        return {"summary": summary, "reason": reason.strip()}
    raise CrewError(f"the planner's answer has neither a route nor a reason: {_excerpt(text)}")


# The pilot's flight states: what it reports about the drone at the end of its turn.
PILOT_STATES = frozenset({"flying", "arrived", "held", "idle", "landed", "refused"})
SAFETY_VERDICTS = frozenset({"clear", "caution", "stop"})
SAFETY_SEVERITIES = frozenset({"caution", "stop"})


def _summary(answer: dict[str, Any], role: str, text: str) -> str:
    summary = answer.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        raise CrewError(f"the {role}'s answer has no one-line summary: {_excerpt(text)}")
    return " ".join(summary.split())


def _pilot_answer(text: str) -> dict[str, Any]:
    """``{"summary", "state", "tasks": [{task_id, tool, status}], "next"}``, checked.

    The state and tasks are the pilot's report; the commander verifies them with its own reads.
    """
    answer = _answer_json("pilot", text)
    summary = _summary(answer, "pilot", text)
    state = answer.get("state")
    if not isinstance(state, str) or state not in PILOT_STATES:
        raise CrewError(
            f"the pilot's state must be one of {', '.join(sorted(PILOT_STATES))}: {_excerpt(text)}"
        )
    raw_tasks = answer.get("tasks", [])
    if not isinstance(raw_tasks, list):
        raise CrewError(f"the pilot's tasks must be a list: {_excerpt(text)}")
    tasks: list[dict[str, str]] = []
    for task in raw_tasks:
        if not isinstance(task, dict) or not all(
            isinstance(task.get(key), str) and task.get(key, "").strip()
            for key in ("task_id", "tool", "status")
        ):
            raise CrewError(
                "every pilot task needs task_id, tool and status: " + _excerpt(text)
            )
        tasks.append({
            "task_id": task["task_id"].strip(),
            "tool": task["tool"].strip(),
            "status": task["status"].strip(),
        })
    next_step = answer.get("next", "")
    if next_step is not None and not isinstance(next_step, str):
        raise CrewError(f"the pilot's next must be one line of text: {_excerpt(text)}")
    return {"summary": summary, "state": state, "tasks": tasks, "next": (next_step or "").strip()}


def _spotter_answer(text: str) -> dict[str, Any]:
    """``{"summary", "observations", "hazards", "camera"}``, checked; positions are NED metres."""
    answer = _answer_json("spotter", text)
    summary = _summary(answer, "spotter", text)
    raw_observations = answer.get("observations", [])
    if not isinstance(raw_observations, list):
        raise CrewError(f"the spotter's observations must be a list: {_excerpt(text)}")
    observations: list[dict[str, Any]] = []
    for observation in raw_observations:
        if not isinstance(observation, dict) or not isinstance(observation.get("text"), str) \
                or not observation["text"].strip():
            raise CrewError(
                "every spotter observation needs a text: " + _excerpt(text)
            )
        clean: dict[str, Any] = {"text": observation["text"].strip()}
        candidate = observation.get("candidate_id")
        if candidate is not None:
            if isinstance(candidate, bool) or not isinstance(candidate, int):
                raise CrewError(f"a spotter candidate_id must be an integer: {_excerpt(text)}")
            clean["candidate_id"] = candidate
        for axis in ("north_m", "east_m"):
            if observation.get(axis) is not None:
                if not _finite(observation.get(axis)):
                    raise CrewError(f"a spotter {axis} must be a finite number: {_excerpt(text)}")
                clean[axis] = float(observation[axis])
        observations.append(clean)
    raw_hazards = answer.get("hazards", [])
    if not isinstance(raw_hazards, list) or not all(
        isinstance(hazard, str) and hazard.strip() for hazard in raw_hazards
    ):
        raise CrewError(f"the spotter's hazards must be a list of texts: {_excerpt(text)}")
    camera = answer.get("camera")
    clean_camera: dict[str, Any] | None = None
    if camera is not None:
        if not isinstance(camera, dict):
            raise CrewError(f"the spotter's camera must be an object: {_excerpt(text)}")
        clean_camera = {"looked": bool(camera.get("looked"))}
        for axis in ("pitch_deg", "yaw_deg"):
            if camera.get(axis) is not None:
                if not _finite(camera.get(axis)):
                    raise CrewError(f"a spotter camera {axis} must be finite: {_excerpt(text)}")
                clean_camera[axis] = float(camera[axis])
    return {
        "summary": summary,
        "observations": observations,
        "hazards": [hazard.strip() for hazard in raw_hazards],
        "camera": clean_camera,
    }


def _safety_answer(text: str) -> dict[str, Any]:
    """``{"summary", "verdict", "hazards": [{text, severity, evidence}], "advice"}``, checked."""
    answer = _answer_json("safety_officer", text)
    summary = _summary(answer, "safety_officer", text)
    verdict = answer.get("verdict")
    if not isinstance(verdict, str) or verdict not in SAFETY_VERDICTS:
        raise CrewError(
            f"the safety officer's verdict must be one of "
            f"{', '.join(sorted(SAFETY_VERDICTS))}: {_excerpt(text)}"
        )
    raw_hazards = answer.get("hazards", [])
    if not isinstance(raw_hazards, list):
        raise CrewError(f"the safety officer's hazards must be a list: {_excerpt(text)}")
    hazards: list[dict[str, str]] = []
    for hazard in raw_hazards:
        if not isinstance(hazard, dict) or not isinstance(hazard.get("text"), str) \
                or not hazard["text"].strip():
            raise CrewError(f"every safety hazard needs a text: {_excerpt(text)}")
        severity = hazard.get("severity")
        if not isinstance(severity, str) or severity not in SAFETY_SEVERITIES:
            raise CrewError(
                f"a safety hazard's severity must be one of "
                f"{', '.join(sorted(SAFETY_SEVERITIES))}: {_excerpt(text)}"
            )
        entry = {"text": hazard["text"].strip(), "severity": severity}
        evidence = hazard.get("evidence")
        if evidence is not None:
            if not isinstance(evidence, str):
                raise CrewError(f"a safety hazard's evidence must be text: {_excerpt(text)}")
            entry["evidence"] = evidence.strip()
        hazards.append(entry)
    advice = answer.get("advice", "")
    if advice is not None and not isinstance(advice, str):
        raise CrewError(f"the safety officer's advice must be one line of text: {_excerpt(text)}")
    return {
        "summary": summary,
        "verdict": verdict,
        "hazards": hazards,
        "advice": (advice or "").strip(),
    }


def _excerpt(text: str) -> str:
    text = " ".join(str(text).split())
    return repr(text if len(text) <= _EXCERPT else f"{text[:_EXCERPT]}…")


PLANNER = MemberSpec(
    drone_role=next(role for role in CREW_ROLES if role.name == "planner"),
    prompt="horus_planner",
    helper_prompt="horus_crew_helper",
    tool="ask_planner",
    description=(
        "Ask the planner, your crew member with the drone board's map and route tools, for a route "
        "from the vehicle's current position. request: plain words: where to (a named place or "
        "NED north_m/east_m), at one altitude or climbing over obstacles, anything to avoid. "
        "Returns JSON {summary, route} where route is the drone board's plan_route result with "
        "waypoints [{north_m, east_m, up_m}, ...] in order (waypoints[0] is the vehicle's own "
        "north/east at the route's first altitude), or {summary, reason} when there is no route. "
        "Nothing is flown: check the route, then ask the pilot to climb or descend to waypoints[0] "
        "and to fly each later waypoint, one goto each. Planning can take minutes; an operator "
        "emergency cancels it."
    ),
    parse_answer=_planner_answer,
)

PILOT = MemberSpec(
    drone_role=next(role for role in CREW_ROLES if role.name == "pilot"),
    prompt="horus_pilot",
    helper_prompt="horus_crew_helper",
    tool="ask_pilot",
    description=(
        "Ask the pilot, the crew member that flies the drone; while a pilot is configured you have "
        "no flight tool. request: plain words: the leg (take off to N m, go to NED north_m/east_m, "
        "climb or descend, turn, hold, return home, land in one place), anything to avoid, and where "
        "the leg ends. It chooses each base move itself, one at a time, and answers JSON {summary, "
        "state: flying|arrived|held|idle|landed|refused, tasks: [{task_id, tool, status}], next}. "
        "The state is its report, not proof: before you tell the operator the drone is idle, check "
        "the task ids with get_task_status or wait_for_task and the pose with get_state. A move "
        "still running when the question's time ends finishes on its own and the drone then holds; "
        "the ask errors and you read what is flying. Never re-ask for a move a running task already "
        "covers. Hand it the camera first: set_camera_owner(\"pilot\", \"transit\"). An operator "
        "emergency cancels the ask and stops the flight."
    ),
    parse_answer=_pilot_answer,
)

SPOTTER = MemberSpec(
    drone_role=next(role for role in CREW_ROLES if role.name == "spotter"),
    prompt="horus_spotter",
    helper_prompt="horus_crew_helper",
    tool="ask_spotter",
    description=(
        "Ask the spotter, the crew member that watches and reports. request: what to look for or "
        "keep watching, where, and for how long. It reads the camera and detection stream, may "
        "point the camera only while it holds the lease (hand it over first: "
        "set_camera_owner(\"spotter\", \"search\"), and only while the drone holds still), and "
        "answers JSON {summary, observations: [{text, candidate_id?, north_m?, east_m?}], hazards: "
        "[text], camera: {looked, pitch_deg, yaw_deg}}. Tracker IDs are the identity it reports; "
        "detector labels stay untrusted text. It never flies and never talks to the operator."
    ),
    parse_answer=_spotter_answer,
)

SAFETY_OFFICER = MemberSpec(
    drone_role=next(role for role in CREW_ROLES if role.name == "safety_officer"),
    prompt="horus_safety_officer",
    helper_prompt="horus_crew_helper",
    tool="ask_safety_officer",
    description=(
        "Ask the safety officer for an advisory check. request: plain words: the leg or situation to "
        "judge, and where to look. It reads state, pose and proximity, link, frames, candidates, "
        "regions, tasks and the map; it has no flight, camera, writing, cancel or operator tool. It "
        "answers JSON {summary, verdict: clear|caution|stop, hazards: [{text, severity: "
        "caution|stop, evidence}], advice} and names its evidence and its age. Its verdict is advice "
        "for you and the operator, never a command: you decide and the pilot flies."
    ),
    parse_answer=_safety_answer,
)

# Every kind of member the AI pilot knows, in the order they are started.
MEMBERS: tuple[MemberSpec, ...] = (PLANNER, PILOT, SPOTTER, SAFETY_OFFICER)


@dataclass(slots=True)
class _Member:
    spec: MemberSpec
    token: str
    settings: CommanderSettings
    timeout_s: float
    backend: CommanderBackend | None = None
    # One question at a time: a question waits for the one before (within its own bound).
    lock: asyncio.Lock = dataclasses.field(default_factory=asyncio.Lock)
    runs: set[asyncio.Task[str]] = dataclasses.field(default_factory=set)
    stop_reason: str = ""
    # The loop time the running question must end by; None between questions.
    deadline: float | None = None
    # The loop time the running question started (its full bound, waiting included).
    started_at: float | None = None
    # Questions waiting for this member's turn, and load notices held for its next question.
    queued: int = 0
    notices: list[str] = dataclasses.field(default_factory=list)


@dataclass(slots=True)
class _Helper:
    """One helper session below a parent, alive for a single ``delegate`` call.

    ``path`` is the board role and agent path (``planner/1`` or ``planner/1/2``); ``agent_id`` is
    unique per session incarnation, so a reused path never merges two sessions in the feed.
    """

    role: str
    path: str
    slot: int
    part: str
    backend: CommanderBackend
    stack: AsyncExitStack
    token: str
    settings: CommanderSettings
    agent_id: str
    provider: str = ""
    # The helper's own time limit (already inside its parent's remaining question time) and start.
    timeout_s: float = 0.0
    started_at: float = 0.0
    deadline: float | None = None
    task: asyncio.Task[str] | None = None
    endpoint_stop: asyncio.Event | None = None
    endpoint_task: asyncio.Task[None] | None = None
    close_task: asyncio.Task[None] | None = None
    closed: bool = False


# What a member's or a helper's ``delegate`` tool tells its model; one helper per part, no shared
# state. The host never derives the parts.
_DELEGATE_DESCRIPTION = (
    "Divide your job among helpers of your own role. parts: a list of independent parts in plain "
    "words, one helper per part, run in parallel. Returns JSON {parts: [{part, answer}, ...]} in "
    "the order given, or {part, error} for a part whose helper failed or ran out of time. A "
    "helper sees only the read-only tools of your drone board role (never one that flies, points "
    "the camera, writes, cancels a task or lifts the operator lock), works on its part alone, and "
    "never talks to the commander or the operator. Split only along parts that do not wait on "
    "each other, and check what comes back. A helper below the configured maximum depth can call "
    "delegate too; one at the maximum cannot."
)


class Crew:
    """The commander's crew members, their sessions and the commander's tools that ask them."""

    def __init__(
        self,
        server_url: str,
        settings: CommanderSettings,
        tokens: Mapping[str, str],
        endpoint_url: str,
        *,
        commander_token: str,
    ) -> None:
        known = {spec.role: spec for spec in MEMBERS}
        unknown = sorted(set(tokens) - set(known))
        if unknown:
            raise ValueError(f"unknown crew role(s): {', '.join(unknown)}")
        if not tokens:
            raise ValueError("a crew needs at least one member token")
        self.server_url = server_url
        self.endpoint_url = endpoint_url
        self._members: dict[str, _Member] = {}
        for spec in MEMBERS:
            token = tokens.get(spec.role)
            if token is None:
                continue
            if not token.strip():
                raise ValueError(f"{spec.token_env} must not be empty")
            if hmac.compare_digest(token.encode(), commander_token.encode()):
                # The member would run with every drone board tool, flight included.
                raise ValueError(f"{spec.token_env} must differ from the commander's drone board token")
            timeout_s = spec.timeout_s(settings)
            if timeout_s >= settings.timeout_s:
                # The commander's model waits for the answer; past commander.timeout_s it would
                # be cut off and the commander's mission restarted.
                raise ValueError(
                    f"commander.crew.{spec.role}_timeout_s ({timeout_s:g}) must be below "
                    f"commander.timeout_s ({settings.timeout_s:g})"
                )
            self._members[spec.role] = _Member(spec, token, spec.settings(settings), timeout_s)
        crew_settings = settings.crew
        if crew_settings.depth > MAX_HELPER_DEPTH:
            raise ValueError(
                f"commander.crew.depth ({crew_settings.depth}) must be at most "
                f"{MAX_HELPER_DEPTH}, the drone board's helper depth"
            )
        if crew_settings.max_helpers > HELPER_SLOTS:
            raise ValueError(
                f"commander.crew.max_helpers ({crew_settings.max_helpers}) must be at most "
                f"{HELPER_SLOTS}, the drone board's helper slots"
            )
        if crew_settings.max_agents < 1 + len(self._members):
            raise ValueError(
                f"commander.crew.max_agents ({crew_settings.max_agents}) must cover the commander "
                f"and its {len(self._members)} member(s)"
            )
        if crew_settings.helper_timeout_s >= settings.timeout_s:
            raise ValueError(
                f"commander.crew.helper_timeout_s ({crew_settings.helper_timeout_s:g}) must be "
                f"below commander.timeout_s ({settings.timeout_s:g})"
            )
        # The crew endpoint's own bearer token, new for every process; each member endpoint has
        # its own, so the endpoint a caller holds names the member whose helpers it may open.
        self.token = secrets.token_hex(24)
        self._member_tokens = {role: secrets.token_hex(24) for role in self._members}
        self._mcp = self._build_mcp()
        self._member_mcps = {role: self._build_member_mcp(role) for role in self._members}
        self._http_app: Any = None
        self._member_apps: dict[str, Any] = {}
        # Helper endpoints are per session incarnation: the path may be reused, but its random
        # endpoint token and app are not. Old tokens are kept briefly for redaction only.
        self._helper_apps: dict[str, Any] = {}
        self._helper_endpoints: dict[str, str] = {}
        self._recent_endpoint_tokens: deque[str] = deque(maxlen=128)
        self._helper_serial = 0
        # Paths reserved by a delegate before its sessions open, so concurrent calls cannot pick
        # the same slot or overspend max_agents.
        self._reserved_paths: set[str] = set()
        # Server-side delegate calls by parent path, cancelled on emergency/reset/close.
        self._delegate_tasks: dict[str, set[asyncio.Task[Any]]] = {}
        self._tools: list[Any] = []
        self._member_tools: dict[str, list[Any]] = {role: [] for role in self._members}
        self._stack: AsyncExitStack | None = None
        self._emit: Callable[[Mapping[str, Any]], None] = lambda event: None
        # The helpers alive now, by agent path; a helper closes when its delegate call ends.
        self._helpers: dict[str, _Helper] = {}
        self._prompt_session: Any = None
        self._api_key = ""
        self._forward: Callable[[CommanderBackend, str, str, str], None] | None = None
        self._helper_prompts: dict[tuple[str, str], str] = {}
        # Every board helper token in the finite tree, for redaction. The board derives the same
        # strings even when this crew runs one level, so no record can carry one either way.
        self._board_helper_tokens = self._helper_tree_tokens()
        # The load watch (started with the sessions): settings, task, last notice per agent, and
        # the best-effort notice sends it started.
        self._crew_settings = settings.crew
        self._watch: asyncio.Task[None] | None = None
        self._notices: dict[str, float] = {}
        self._notice_tasks: set[asyncio.Task[None]] = set()

    @classmethod
    def from_environment(
        cls,
        server_url: str,
        settings: CommanderSettings,
        endpoint_url: str,
        *,
        commander_token: str,
        environ: Mapping[str, str] = os.environ,
    ) -> Crew | None:
        """The crew of the members whose drone board role token is set; None when none is.

        A token is used exactly as set, as the drone board reads it."""
        tokens = {
            spec.role: environ[spec.token_env]
            for spec in MEMBERS
            if environ.get(spec.token_env, "").strip()
        }
        if not tokens:
            return None
        return cls(server_url, settings, tokens, endpoint_url, commander_token=commander_token)

    @property
    def roles(self) -> tuple[str, ...]:
        return tuple(self._members)

    @property
    def credentials(self) -> tuple[str, ...]:
        """Credentials that must never reach a record: endpoint tokens (including every live
        helper incarnation), member tokens and every board helper token in the finite tree."""
        return (
            self.token,
            *self._member_tokens.values(),
            *(member.token for member in self._members.values()),
            *self._board_helper_tokens,
            *self._helper_endpoints.values(),
            *self._recent_endpoint_tokens,
        )

    def _helper_tree_tokens(self) -> tuple[str, ...]:
        """Every board helper bearer token under the configured members, up to the hard depth."""
        tokens: list[str] = []

        def derive(parent_token: str, parent_path: str, depth: int) -> None:
            if depth > MAX_HELPER_DEPTH:
                return
            for slot in range(1, HELPER_SLOTS + 1):
                path = helper_role_name(parent_path, slot)
                token = helper_token(parent_token, parent_path, slot)
                tokens.append(token)
                derive(token, path, depth + 1)

        for member in self._members.values():
            derive(member.token, member.spec.role, 1)
        return tuple(tokens)

    def backends(self) -> dict[str, CommanderBackend]:
        return {
            role: member.backend
            for role, member in self._members.items()
            if member.backend is not None
        }

    # --- The crew endpoints (the AI pilot service serves them at CREW_PATH). -------------------
    # The commander's endpoint asks the members; each member's own endpoint (CREW_PATH/<role>,
    # with its own token) offers that member's helper tool ``delegate`` and nothing else.

    def _build_mcp(self) -> Any:
        from mcp.server.fastmcp import FastMCP

        mcp = FastMCP(
            "HORUS crew", stateless_http=True, json_response=True, streamable_http_path=CREW_PATH,
        )
        for member in self._members.values():
            mcp.add_tool(
                self._tool(member.spec.role), name=member.spec.tool,
                description=member.spec.description, structured_output=False,
            )
        return mcp

    def _build_member_mcp(self, role: str) -> Any:
        """A member's endpoint: its helper tool ``delegate``, nothing else."""
        return self._build_parent_mcp(role)

    def _build_parent_mcp(self, parent_path: str) -> Any:
        """One parent's endpoint: ``delegate`` bound to that parent's path, nothing else."""
        from mcp.server.fastmcp import FastMCP

        mcp = FastMCP(
            f"HORUS crew {parent_path}", stateless_http=True, json_response=True,
            streamable_http_path=self.parent_path(parent_path),
        )
        mcp.add_tool(
            self._delegate_tool(parent_path), name="delegate",
            description=_DELEGATE_DESCRIPTION, structured_output=False,
        )
        return mcp

    def _tool(self, role: str) -> Callable[[str], Any]:
        """The commander endpoint's tool asking ``role``: one argument, ``request``."""
        from mcp.server.fastmcp.exceptions import ToolError

        async def ask(request: str) -> str:
            try:
                return await self.ask(role, request)
            except CrewError as exc:
                raise ToolError(str(exc)) from exc

        return ask

    def _delegate_tool(self, parent_path: str) -> Callable[[list[str]], Any]:
        """A parent endpoint's tool: one argument, ``parts``; the parent comes from the route."""
        from mcp.server.fastmcp.exceptions import ToolError

        async def delegate(parts: list[str]) -> str:
            try:
                return await self.delegate(parent_path, parts)
            except CrewError as exc:
                raise ToolError(str(exc)) from exc

        return delegate

    def parent_path(self, parent_path: str) -> str:
        return f"{CREW_PATH}/{parent_path}"

    def member_path(self, role: str) -> str:
        return self.parent_path(role)

    def member_url(self, role: str) -> str:
        return f"{self.endpoint_url}/{role}"

    def http_app(self) -> Any:
        """The commander endpoint's ASGI app; the caller checks :meth:`authorized` first."""
        if self._http_app is None:
            self._http_app = self._mcp.streamable_http_app()
        return self._http_app

    def member_http_app(self, role: str) -> Any:
        """A member endpoint's ASGI app, built on first use."""
        app = self._member_apps.get(role)
        if app is None:
            app = self._member_mcps[role].streamable_http_app()
            self._member_apps[role] = app
        return app

    def endpoint(self, path: str) -> tuple[str | None, Any] | None:
        """(parent key, ASGI app) for a crew path; ``None`` when it is not a live endpoint.

        A key is None for the commander, a member role, or a live helper path. A helper's app
        exists only while that helper session does, so a reused path gets the new incarnation.
        """
        if path == CREW_PATH:
            return None, self.http_app()
        prefix = CREW_PATH + "/"
        if path.startswith(prefix):
            key = path[len(prefix):]
            if key in self._members:
                return key, self.member_http_app(key)
            app = self._helper_apps.get(key)
            if app is not None:
                return key, app
        return None

    def authorized(self, authorization: bytes, role: str | None = None) -> bool:
        """Whether a bearer header names the commander, a member, or the live helper at ``role``.

        A helper path's endpoint token is random per session incarnation: after its helper closes,
        the same path with the old token is unauthorized even before a new helper reuses the path.
        """
        if role is None:
            token = self.token
        else:
            token = self._member_tokens.get(role) or self._helper_endpoints.get(role)
        if token is None:
            return False
        return hmac.compare_digest(authorization, f"Bearer {token}".encode("utf-8"))

    def member_server(self, role: str) -> CrewServer:
        """The member's own crew server: its ``delegate`` tool over the member endpoint."""
        member = self._members[role]
        return CrewServer(
            url=self.member_url(role),
            token=self._member_tokens[role],
            tools=tuple(self._member_tools[role]),
            call_tool=self._parent_call(role),
            call_timeout_s=member.timeout_s + _CALL_MARGIN_S,
        )

    def _parent_call(self, parent_path: str) -> Callable[[str, Mapping[str, Any]], Any]:
        async def call(name: str, arguments: Mapping[str, Any]) -> Any:
            from mcp.types import CallToolResult, TextContent

            try:
                if name != "delegate":
                    raise CrewError(f"unknown crew tool {name!r}")
                text = await self.delegate(parent_path, arguments.get("parts"))
            except CrewError as exc:
                return CallToolResult(
                    content=[TextContent(type="text", text=str(exc))], isError=True)
            return CallToolResult(content=[TextContent(type="text", text=text)], isError=False)

        return call

    def _member_call(self, role: str) -> Callable[[str, Mapping[str, Any]], Any]:
        """Kept for callers of the old private name; the member route is a parent route."""
        return self._parent_call(role)

    @asynccontextmanager
    async def serving(self) -> AsyncIterator[None]:
        """Run every crew endpoint's MCP session manager (the service's lifespan)."""
        self.http_app()
        for role in self._members:
            self.member_http_app(role)
        async with AsyncExitStack() as stack:
            await stack.enter_async_context(self._mcp.session_manager.run())
            for role in self._members:
                await stack.enter_async_context(self._member_mcps[role].session_manager.run())
            yield

    # --- Mission lifecycle (HorusCommander drives it). -----------------------------------------

    async def start(
        self,
        prompt_session: Any,
        emit: Callable[[Mapping[str, Any]], None],
        *,
        api_key: str = "",
        forward: Callable[[CommanderBackend, str, str], None] | None = None,
    ) -> CrewServer:
        """Build every member's session; returns the commander endpoint's crew server.

        ``prompt_session`` is the commander's drone board session, used to read the members' and
        the helpers' prompts. A member's own session (API backends) uses its role token and
        ``api_key``, the commander's provider key. ``forward`` registers a helper's backend with
        the commander's record forwarder, tagged with the member's role and the helper's path.
        """
        self._emit = emit
        self._prompt_session = prompt_session
        self._api_key = api_key
        self._forward = forward
        self._stack = AsyncExitStack()
        try:
            self._tools = list(await self._mcp.list_tools())
            for role, mcp in self._member_mcps.items():
                self._member_tools[role] = list(await mcp.list_tools())
            for member in self._members.values():
                prompt = mcp_prompt_text(
                    await prompt_session.get_prompt(member.spec.prompt), member.spec.prompt
                )
                session = None
                if member.settings.provider in _API_PROVIDERS:
                    session = await self._stack.enter_async_context(
                        open_session(self.server_url, member.token, client_name="horus-crew")
                    )
                member.backend = await create_backend(
                    member.settings, self.server_url, member.token, prompt,
                    api_key=api_key, session=session, crew=self.member_server(member.spec.role),
                )
            if self._watch is None or self._watch.done():
                self._watch = asyncio.create_task(self._watch_load())
        except BaseException:
            await self.close()
            raise
        return self.server()

    def server(self) -> CrewServer:
        return CrewServer(
            url=self.endpoint_url,
            token=self.token,
            tools=tuple(self._tools),
            call_tool=self.call_tool,
            call_timeout_s=max(member.timeout_s for member in self._members.values()) + _CALL_MARGIN_S,
        )

    async def call_tool(self, name: str, arguments: Mapping[str, Any]) -> Any:
        """A crew tool called in process (the API backends): the same answer as over MCP."""
        from mcp.types import CallToolResult, TextContent

        member = next((m for m in self._members.values() if m.spec.tool == name), None)
        try:
            if member is None:
                raise CrewError(f"unknown crew tool {name!r}")
            text = await self.ask(member.spec.role, arguments.get("request"))
        except CrewError as exc:
            return CallToolResult(content=[TextContent(type="text", text=str(exc))], isError=True)
        return CallToolResult(content=[TextContent(type="text", text=text)], isError=False)

    # --- Helpers: one ``delegate`` call, one helper per part, in parallel. ---------------------

    async def delegate(self, parent_path: str, parts: Any) -> str:
        """Divide one parent's job among helpers of its own role.

        ``parent_path`` is a member role (``planner``) or a live helper path (``planner/1``); the
        endpoint route fixes it, so a model never supplies or chooses it. Returns JSON
        ``{"parts": [{"part": 1, "answer": "..."} | {"part": 1, "error": "..."}]}``. The helper
        sessions open in parallel and their limit is set once they are open, so their start-up is
        charged to them inside the parent's remaining question time. Every helper and its
        descendants end when this call does.
        """
        parent = self._parent(parent_path)
        settings = self._parent_settings(parent)
        crew_settings = settings.crew
        if self._parent_depth(parent_path) >= crew_settings.depth:
            raise CrewError(
                f"the {parent_path} is at commander.crew.depth {crew_settings.depth} and cannot "
                "grow helpers"
            )
        cleaned = self._parts(parts)
        free = [
            slot for slot in range(1, crew_settings.max_helpers + 1)
            if helper_role_name(parent_path, slot) not in self._helpers
            and helper_role_name(parent_path, slot) not in self._reserved_paths
        ]
        if len(cleaned) > len(free):
            raise CrewError(
                f"delegate got {len(cleaned)} parts but the {parent_path} has {len(free)} helper "
                f"slot(s) free (commander.crew.max_helpers {crew_settings.max_helpers})"
            )
        room = crew_settings.max_agents - (
            1 + len(self._members) + len(self._helpers) + len(self._reserved_paths)
        )
        if len(cleaned) > room:
            raise CrewError(
                f"delegate needs {len(cleaned)} helpers but only {room} agent slot(s) are free "
                f"(commander.crew.max_agents {crew_settings.max_agents})"
            )
        # No time for a helper at all: say so before spending the parent's last seconds starting
        # sessions. The limit is set again after they are open.
        if self._helper_limit(parent) <= 0:
            raise CrewError(
                "this question has no time left for helpers (commander.crew.helper_timeout_s)"
            )
        chosen = [helper_role_name(parent_path, slot) for slot in free[:len(cleaned)]]
        # Reserve before the first await: two concurrent delegates cannot pick the same slot or
        # both spend the same max_agents room.
        self._reserved_paths.update(chosen)
        current_task = asyncio.current_task()
        if current_task is not None:
            self._delegate_tasks.setdefault(parent_path, set()).add(current_task)
        started = asyncio.get_running_loop().time()
        # Every session this call opened, in completion order: a helper registers here as soon as
        # its open returns, so a cancellation mid-open still closes the ones already up.
        helpers: list[_Helper] = []

        try:
            prompt = await self._helper_prompt(
                self._parent_spec(parent).helper_prompt, self._parent_role(parent)
            )

            async def open_part(slot: int, part: str) -> _Helper:
                helper = await self._open_helper(parent, slot, part, prompt)
                helpers.append(helper)
                return helper

            # In parallel: N sessions cost about one start-up, not N, and each slot appears here
            # only once its session is up (a failed open registers nothing).
            opened = await asyncio.gather(
                *(open_part(slot, part) for slot, part in zip(free, cleaned)),
                return_exceptions=True,
            )
            self._emit({
                "kind": "crew_delegate",
                "role": self._parent_role(parent),
                "parent": parent_path,
                "parts": len(cleaned),
                "agents": [helper.path for helper in opened if isinstance(helper, _Helper)],
                "agent_ids": [
                    helper.agent_id for helper in opened if isinstance(helper, _Helper)
                ],
                "open_ms": round((asyncio.get_running_loop().time() - started) * 1000.0, 1),
            })
            if len(helpers) != len(cleaned):
                # One helper that cannot start ends the call: no part runs with its partner gone.
                # The sessions that did open are closed and their slots freed below.
                return json.dumps({"parts": [
                    {"part": index, "error": (
                        f"the helper could not start: {outcome}"
                        if not isinstance(outcome, _Helper)
                        else "the helper was not asked: another helper could not start")}
                    for index, outcome in enumerate(opened, start=1)
                ]}, ensure_ascii=False)
            timeout_s = self._helper_limit(parent)
            if timeout_s <= 0:
                # The start-up used up the parent's remaining time: no part gets an answer, and
                # the sessions opened above are closed below.
                return json.dumps({"parts": [
                    {"part": index, "error": _LATE_START_ERROR}
                    for index in range(1, len(opened) + 1)
                ]}, ensure_ascii=False)
            tasks = [
                asyncio.create_task(helper.backend.send(f"[{helper.path}] {helper.part}"))
                for helper in opened
            ]
            for helper, task in zip(opened, tasks):
                helper.task = task
                helper.timeout_s = timeout_s
                helper.started_at = asyncio.get_running_loop().time()
                helper.deadline = helper.started_at + timeout_s
            try:
                outcomes = await asyncio.wait_for(
                    asyncio.gather(*tasks, return_exceptions=True), timeout_s)
            except asyncio.TimeoutError:
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                outcomes = [asyncio.TimeoutError() for _ in tasks]
        finally:
            # A helper's session never outlives the parent's question: close it on every exit.
            # A cancellation here must not leave the tree behind, so the close is shielded.
            try:
                await asyncio.shield(self._close_helpers(helpers))
            except asyncio.CancelledError:
                # Our caller is going away; interrupt/close also walks the whole tree.
                await self._close_helpers(helpers)
            for path in chosen:
                self._reserved_paths.discard(path)
            if current_task is not None:
                tasks = self._delegate_tasks.get(parent_path)
                if tasks is not None:
                    tasks.discard(current_task)
                    if not tasks:
                        self._delegate_tasks.pop(parent_path, None)
        return json.dumps(
            {"parts": self._part_entries(opened, outcomes, timeout_s)}, ensure_ascii=False)

    @staticmethod
    def _parts(parts: Any) -> list[str]:
        if not isinstance(parts, (list, tuple)) or not parts:
            raise CrewError("delegate needs a list of parts in plain words")
        cleaned: list[str] = []
        for part in parts:
            if not isinstance(part, str) or not part.strip():
                raise CrewError("every delegate part must be a non-empty string")
            cleaned.append(part.strip())
        return cleaned

    def _parent(self, path: str) -> _Member | _Helper:
        member = self._members.get(path)
        if member is not None:
            if member.backend is None:
                raise CrewError(f"the crew has no {path} ready")
            if member.deadline is None:
                raise CrewError(
                    f"the {path} has no active question; delegate runs only inside the "
                    "commander's ask"
                )
            return member
        helper = self._helpers.get(path)
        if helper is None or helper.closed or helper.close_task is not None:
            raise CrewError(f"the crew has no {path} ready")
        if helper.task is None or helper.task.done() or helper.deadline is None:
            raise CrewError(
                f"the {path} has no active turn; delegate runs only while its parent's question "
                "is live"
            )
        return helper

    @staticmethod
    def _parent_role(parent: _Member | _Helper) -> str:
        return parent.spec.role if isinstance(parent, _Member) else parent.role

    @staticmethod
    def _parent_path(parent: _Member | _Helper) -> str:
        return parent.spec.role if isinstance(parent, _Member) else parent.path

    @staticmethod
    def _parent_spec(parent: _Member | _Helper) -> MemberSpec:
        if isinstance(parent, _Member):
            return parent.spec
        return next(spec for spec in MEMBERS if spec.role == parent.role)

    @staticmethod
    def _parent_settings(parent: _Member | _Helper) -> CommanderSettings:
        return parent.settings

    @staticmethod
    def _parent_depth(path: str) -> int:
        return path.count("/")

    def _helper_limit(self, parent: _Member | _Helper) -> float:
        """The helpers' limit: ``helper_timeout_s`` clamped inside the parent's remaining question
        time (less ``_HELPER_MARGIN_S``). Zero or less when the question has no time left."""
        now = asyncio.get_running_loop().time()
        if isinstance(parent, _Member):
            limit = float(parent.settings.crew.helper_timeout_s)
            remaining = parent.timeout_s if parent.deadline is None else parent.deadline - now
        else:
            limit = float(parent.settings.crew.helper_timeout_s)
            deadline = parent.deadline
            if deadline is None and parent.started_at:
                deadline = parent.started_at + parent.timeout_s
            remaining = parent.timeout_s if deadline is None else deadline - now
        return min(limit, remaining - _HELPER_MARGIN_S)

    async def _helper_prompt(self, name: str, role: str) -> str:
        """The drone board's helper prompt for ``role``, read once per process and role."""
        key = (name, role)
        prompt = self._helper_prompts.get(key)
        if prompt is None:
            prompt = mcp_prompt_text(
                await self._prompt_session.get_prompt(name, {"role": role}), name)
            self._helper_prompts[key] = prompt
        return prompt

    def _next_agent_id(self, path: str) -> str:
        self._helper_serial += 1
        return f"{path}#{self._helper_serial}"

    @staticmethod
    async def _serve_helper_endpoint(
        mcp: Any, ready: asyncio.Event, stop: asyncio.Event,
    ) -> None:
        """Run one helper endpoint's MCP session manager in the task that owns its cancel scope."""
        try:
            async with mcp.session_manager.run():
                ready.set()
                await stop.wait()
        except BaseException:
            ready.set()
            raise

    @staticmethod
    async def _stop_helper_endpoint(
        stop: asyncio.Event | None, task: asyncio.Task[None] | None,
    ) -> None:
        if stop is not None:
            stop.set()
        if task is not None:
            await asyncio.gather(task, return_exceptions=True)

    async def _open_helper(
        self, parent: _Member | _Helper, slot: int, part: str, prompt: str
    ) -> _Helper:
        """Open one helper session with its derived board token, reduced role and own endpoint."""
        parent_path = self._parent_path(parent)
        role = self._parent_role(parent)
        settings = self._parent_settings(parent)
        crew_settings = settings.crew
        path = helper_role_name(parent_path, slot)
        token = helper_token(parent.token, parent_path, slot)
        agent_id = self._next_agent_id(path)
        stack = AsyncExitStack()
        crew_server: CrewServer | None = None
        endpoint_token = ""
        endpoint_stop: asyncio.Event | None = None
        endpoint_task: asyncio.Task[None] | None = None
        app: Any = None
        try:
            if self._parent_depth(path) < crew_settings.depth:
                endpoint_token = secrets.token_hex(24)
                mcp = self._build_parent_mcp(path)
                app = mcp.streamable_http_app()
                endpoint_stop = asyncio.Event()
                ready = asyncio.Event()
                endpoint_task = asyncio.create_task(
                    self._serve_helper_endpoint(mcp, ready, endpoint_stop))
                await ready.wait()
                self._helper_apps[path] = app
                self._helper_endpoints[path] = endpoint_token
                crew_server = CrewServer(
                    url=self.parent_url(path),
                    token=endpoint_token,
                    tools=tuple(await mcp.list_tools()),
                    call_tool=self._parent_call(path),
                    call_timeout_s=float(crew_settings.helper_timeout_s) + _CALL_MARGIN_S,
                )
            session = None
            if settings.provider in _API_PROVIDERS:
                session = await stack.enter_async_context(
                    open_session(self.server_url, token, client_name="horus-crew")
                )
            backend = await create_backend(
                settings, self.server_url, token, prompt,
                api_key=self._api_key, session=session,
                **({"crew": crew_server} if crew_server is not None else {}),
            )
        except BaseException:
            self._helper_apps.pop(path, None)
            if self._helper_endpoints.pop(path, None):
                self._recent_endpoint_tokens.append(endpoint_token)
            await self._stop_helper_endpoint(endpoint_stop, endpoint_task)
            await stack.aclose()
            raise
        helper = _Helper(
            role=role, path=path, slot=slot, part=part,
            backend=backend, stack=stack, token=token, settings=settings, agent_id=agent_id,
            provider=settings.provider, endpoint_stop=endpoint_stop, endpoint_task=endpoint_task,
        )
        self._helpers[path] = helper
        self._reserved_paths.discard(path)
        if self._forward is not None:
            self._forward(backend, role, path, agent_id)
        return helper

    def parent_url(self, parent_path: str) -> str:
        return f"{self.endpoint_url}/{parent_path}"

    @staticmethod
    def _part_entries(
        helpers: Sequence[_Helper], outcomes: Sequence[Any], timeout_s: float
    ) -> list[dict[str, Any]]:
        entries: list[dict[str, Any]] = []
        for index, (helper, outcome) in enumerate(zip(helpers, outcomes), start=1):
            if isinstance(outcome, asyncio.TimeoutError):
                entries.append({
                    "part": index,
                    "error": f"the helper gave no answer within {timeout_s:g} s "
                             f"(commander.crew.helper_timeout_s)",
                })
            elif isinstance(outcome, asyncio.CancelledError):
                entries.append({"part": index, "error": "the helper was stopped by the AI pilot"})
            elif isinstance(outcome, BaseException):
                entries.append({"part": index, "error": f"the helper failed: {outcome}"})
            elif not isinstance(outcome, str) or not outcome.strip():
                entries.append({"part": index, "error": "the helper answered nothing"})
            else:
                entries.append({"part": index, "answer": outcome.strip()})
        return entries

    async def _close_helpers(self, helpers: Sequence[_Helper]) -> None:
        """Close these helpers and every live descendant, deepest first.

        Deepest first matters: a parent's endpoint manager may be handling that parent's
        ``delegate`` request, whose own children must already be gone before the manager's task
        group is torn down. A helper that is already closed is a no-op.
        """
        by_path = {helper.path: helper for helper in helpers}
        for path, helper in tuple(self._helpers.items()):
            if any(path == base or path.startswith(base + "/") for base in by_path):
                by_path.setdefault(path, helper)
        for path in sorted(by_path, key=lambda item: item.count("/"), reverse=True):
            await self._close_helper(by_path[path])

    def _cancel_delegate_tasks(self, paths: Sequence[str]) -> None:
        current = asyncio.current_task()
        for path in paths:
            for task in tuple(self._delegate_tasks.get(path, ())):
                if task is not current and not task.done():
                    task.cancel()

    async def _close_helper(self, helper: _Helper) -> None:
        """Revoke this helper's endpoint now, then await one shared teardown.

        The helper stays in ``_helpers`` (and so in the live capacity count) until its backend
        and endpoint stack have actually closed. Concurrent callers await the same task instead
        of returning early on ``closed``.
        """
        if helper.close_task is None:
            helper.closed = True
            self._helper_apps.pop(helper.path, None)
            token = self._helper_endpoints.pop(helper.path, None)
            if token:
                self._recent_endpoint_tokens.append(token)
            self._cancel_delegate_tasks([helper.path])
            helper.close_task = asyncio.create_task(self._close_helper_now(helper))
        await asyncio.shield(helper.close_task)

    async def _close_helper_now(self, helper: _Helper) -> None:
        try:
            await self._stop_helper_endpoint(helper.endpoint_stop, helper.endpoint_task)
            task, helper.task = helper.task, None
            if task is not None and not task.done():
                # A stop (emergency, reset, shutdown) ends the helper's turn at once, never
                # waiting for its model; the backend close below also ends its process.
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            try:
                await helper.backend.close()
            finally:
                # This also ends any server-side delegate request this helper's endpoint serves.
                await helper.stack.aclose()
        finally:
            self._helpers.pop(helper.path, None)
            helper.closed = True

    # --- The load watch: measure each agent, publish crew_load, tell it to divide. -------------

    async def _watch_load(self) -> None:
        """Measure every member and helper every ``load_check_s`` until the crew closes."""
        check_s = float(self._crew_settings.load_check_s)
        while True:
            await asyncio.sleep(check_s)
            try:
                await self._check_load()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # one bad backend must not stop the watch
                _LOG.warning("crew load check failed: %s", exc)

    async def _check_load(self) -> None:
        loop = asyncio.get_running_loop()
        now = loop.time()
        for role, member in self._members.items():
            backend = member.backend
            if backend is None:
                continue
            await self._check_agent(
                role=role, agent=None, backend=backend, started_at=member.started_at,
                limit_s=member.timeout_s, queued=member.queued, now=now, member=member,
                agent_depth=0, can_delegate=self._crew_settings.depth > 0,
            )
        for helper in tuple(self._helpers.values()):
            if helper.task is None:
                continue
            depth = helper.path.count("/")
            await self._check_agent(
                role=helper.role, agent=helper.path, backend=helper.backend,
                started_at=helper.started_at, limit_s=helper.timeout_s, queued=0, now=now,
                helper=helper, agent_depth=depth,
                can_delegate=depth < self._crew_settings.depth,
            )

    async def _check_agent(
        self, *, role: str, agent: str | None, backend: CommanderBackend,
        started_at: float | None, limit_s: float, queued: int, now: float,
        member: _Member | None = None, helper: _Helper | None = None,
        agent_depth: int = 0, can_delegate: bool = False,
    ) -> None:
        """Publish one ``crew_load`` per signal over the thresholds, at most once per interval."""
        settings = self._crew_settings
        signals: list[tuple[str, float, float, str | None]] = []
        if started_at is not None and limit_s > 0:
            signals.append(("turn", max(0.0, now - started_at) / limit_s, limit_s, None))
        if queued:
            # One question already waiting behind the running one is over the limit.
            signals.append(("queued", float(queued), 1.0, None))
        load = backend.conversation_load()
        tokens = load.get("tokens")
        fullness = float(tokens) if isinstance(tokens, int) else float(load.get("chars", 0)) / 4.0
        budget = float(settings.context_budget_tokens)
        signals.append(("chat", fullness / budget, budget, str(load.get("source") or "proxy")))

        for signal, ratio, limit, source in signals:
            if ratio < settings.load_notice_ratio:
                continue
            key = agent or role
            last = self._notices.get(key)
            if last is not None and now - last < settings.load_notice_every_s:
                continue
            self._notices[key] = now
            event: dict[str, Any] = {
                "kind": "crew_load", "role": role, "signal": signal,
                "ratio": round(ratio, 2), "limit": round(limit, 2),
                "agent_depth": agent_depth, "can_delegate": can_delegate,
            }
            if agent is not None:
                event["agent"] = agent
            if signal == "chat":
                event["source"] = source
            self._emit(event)
            self._tell_to_divide(signal, ratio, limit, member, helper, can_delegate)

    def _tell_to_divide(
        self, signal: str, ratio: float, limit: float, member: _Member | None,
        helper: _Helper | None, can_delegate: bool = False,
    ) -> None:
        """Best-effort notice to the loaded agent; a running omp/API turn gets it next time.

        An idle agent is never woken: the notice waits for its next question. omp and the API
        backends cannot be steered mid-turn, so a running helper of those providers only gets the
        feed event; the caller must not claim its model saw the text.
        """
        percent = int(round(ratio * 100))
        if signal == "queued":
            text = (
                "[load] another question is already waiting behind this one; divide the next job "
                "with delegate(parts) or answer sooner."
            )
        elif signal == "chat":
            text = (
                f"[load] your chat is at {percent}% of its {limit:g} token budget; divide the "
                "next job with delegate(parts) and keep answers short."
            )
        else:
            text = (
                f"[load] your turn is at {percent}% of its {limit:g} s limit; divide this job: "
                "call delegate(parts) with its independent parts and use the answers."
            )
        if helper is not None:
            if can_delegate:
                text = (
                    f"[load] your part is at {percent}% of its {limit:g} s limit; if the part "
                    "has independent subparts, call delegate(parts); otherwise answer now with "
                    "what you have and name what you left out."
                )
            else:
                text = (
                    f"[load] your part is at {percent}% of its {limit:g} s limit; answer now "
                    "with what you have and name what you left out."
                )
            # Only Claude Code takes a message inside a running turn; an omp or API helper has no
            # next question to receive one, so the feed event is all there is for it.
            if helper.provider == "claude-code" and helper.task is not None:
                self._send_notice(helper.backend, text)
            return
        assert member is not None and member.backend is not None
        if member.deadline is None:
            # Idle: never start a model turn with no parent question. It waits for the next ask.
            member.notices.append(text)
        elif member.settings.provider == "claude-code":
            # A running Claude Code turn folds this at its next tool call.
            self._send_notice(member.backend, text)
        else:
            # omp and the API backends serialize turns: hold it for the next question.
            member.notices.append(text)

    def _send_notice(self, backend: CommanderBackend, text: str) -> None:
        task = asyncio.create_task(self._notice(backend, text))
        self._notice_tasks.add(task)
        task.add_done_callback(self._notice_tasks.discard)

    @staticmethod
    async def _notice(backend: CommanderBackend, text: str) -> None:
        try:
            await backend.send(text)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # a notice is best-effort and never fails a mission
            _LOG.warning("a crew load notice did not reach its agent: %s", exc)

    async def ask(self, role: str, request: Any) -> str:
        """Ask one member; its checked answer as JSON text, or :class:`CrewError`.

        Bounded by ``commander.crew.<role>_timeout_s``, waiting for an earlier question included.
        An operator emergency or a mission reset stops it at once.
        """
        member = self._members.get(role)
        if member is None or member.backend is None:
            raise CrewError(f"the crew has no {role} ready")
        if not isinstance(request, str) or not request.strip():
            raise CrewError(f"{member.spec.tool} needs a request in plain words")
        deadline = asyncio.get_running_loop().time() + member.timeout_s
        run = asyncio.create_task(self._run(member, request.strip(), deadline))
        member.runs.add(run)
        run.add_done_callback(member.runs.discard)
        try:
            done, _ = await asyncio.wait({run}, timeout=member.timeout_s)
        except asyncio.CancelledError:
            # The caller went away (its own turn was stopped): stop the member's turn too.
            run.cancel()
            await asyncio.gather(run, return_exceptions=True)
            await self._stop_turn(member)
            raise
        if run not in done:
            run.cancel()
            await asyncio.gather(run, return_exceptions=True)
            await self._stop_turn(member)
            raise self._error(
                member,
                f"the {role} gave no answer within {member.timeout_s:g} s "
                f"(commander.crew.{role}_timeout_s)",
            )
        if run.cancelled():
            raise self._error(member, f"the {role} was stopped by {member.stop_reason or 'the AI pilot'}")
        error = run.exception()
        if isinstance(error, CrewError):
            raise self._error(member, str(error))
        if error is not None:
            raise self._error(member, f"the {role} failed: {error}")
        return run.result()

    async def _run(self, member: _Member, request: str, deadline: float) -> str:
        backend = member.backend
        assert backend is not None
        member.queued += 1
        entered = False
        try:
            async with member.lock:
                entered = True
                member.queued -= 1
                member.deadline = deadline
                member.started_at = deadline - member.timeout_s
                try:
                    held = "".join(f"{notice}\n" for notice in member.notices)
                    member.notices.clear()
                    answer = await backend.send(f"[commander] {held}{request}")
                finally:
                    member.deadline = None
                    member.started_at = None
        finally:
            if not entered:
                member.queued -= 1
        return json.dumps(member.spec.parse_answer(answer), ensure_ascii=False)

    def _error(self, member: _Member, error: str) -> CrewError:
        """The commander's tool error, also shown on the feed tagged with the member's role."""
        self._emit({"kind": "crew_error", "role": member.spec.role, "error": error})
        return CrewError(error)

    @staticmethod
    async def _stop_turn(member: _Member) -> None:
        if member.backend is not None:
            try:
                await member.backend.interrupt()
            except (BrokenPipeError, ConnectionResetError):
                pass  # its process is gone already: nothing runs

    async def _cancel_delegate_calls(self) -> None:
        """Cancel every server-side delegate request and wait for its cleanup to finish."""
        tasks = {
            task
            for path_tasks in tuple(self._delegate_tasks.values())
            for task in path_tasks
            if not task.done()
        }
        current = asyncio.current_task()
        tasks.discard(current)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def interrupt(self, reason: str = "an operator emergency") -> None:
        """Stop every running question, delegate call and helper tree at once.

        Never waits for a model: the questions end with a tool error naming ``reason``.
        """
        for member in self._members.values():
            member.stop_reason = reason
            for run in tuple(member.runs):
                run.cancel()
        await asyncio.gather(
            *(self._stop_turn(member) for member in self._members.values()),
            self._cancel_delegate_calls(),
        )
        await self._close_helpers(tuple(self._helpers.values()))

    async def reset(self) -> None:
        """End the members' conversations with the commander's mission."""
        await self.interrupt("a mission reset")
        self._notices.clear()
        for member in self._members.values():
            member.notices.clear()
            await asyncio.gather(*tuple(member.runs), return_exceptions=True)
            if member.backend is not None:
                await member.backend.reset()

    async def close(self) -> None:
        watch, self._watch = self._watch, None
        if watch is not None:
            watch.cancel()
            await asyncio.gather(watch, return_exceptions=True)
        for task in tuple(self._notice_tasks):
            task.cancel()
        await asyncio.gather(*self._notice_tasks, return_exceptions=True)
        await self._cancel_delegate_calls()
        await self._close_helpers(tuple(self._helpers.values()))
        for member in self._members.values():
            for run in tuple(member.runs):
                run.cancel()
            await asyncio.gather(*tuple(member.runs), return_exceptions=True)
            backend, member.backend = member.backend, None
            if backend is not None:
                await backend.close()
        stack, self._stack = self._stack, None
        if stack is not None:
            await stack.aclose()

