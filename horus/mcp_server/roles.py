"""Drone board roles: which caller may call which tool, told apart by its bearer token.

The main token (``server.auth_token_env``, ``HORUS_MCP_TOKEN``) belongs to the AI pilot's commander,
the control apps and MCP clients by hand: every tool except the crew-only ones. Each crew member
(design document, "Crew") has its own token and only its own tools. The drone board enforces this
on every ``tools/list`` and ``tools/call`` (``create_role_gated_mcp``); a prompt never does. A new
member is one more ``CREW_ROLES`` entry.

Crew roles reach no flight tool and no operator tool, so nothing a member calls can fly the drone
or lift an operator emergency's lock; their calls count as AI contact like the main token's
(``ToolContext.tool``).

A member's helpers (design document, "Crew command chain") are more roles with derived tokens: a
helper's bearer token is an HMAC of its parent's role token under a fixed label, so the drone board
and the AI pilot derive the same string with no new environment variable. A helper's tools are its
parent's tools that only read (``role.tools & HELPER_ALLOWED``), so a tool that flies, points the
camera, writes a map, lifts the operator lock or cancels a task reaches no helper whatever its
parent's role. The rule is fail-closed: a new tool reaches a helper only once ``HELPER_ALLOWED``
names it. A helper's calls are not AI contact.
"""

from __future__ import annotations

import hashlib
import hmac
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

MAIN_ROLE = "main"
# The ASGI scope key the bearer gate (server.BearerTokenASGI) sets to the request's role.
ROLE_SCOPE_KEY = "horus.role"
# The AI flight tools, and the one more tool that stops a running move: while a pilot is configured
# every one of these belongs to the pilot role alone, and the main token loses it (the no-pilot mode
# keeps them there).
FLIGHT_TOOLS = frozenset({
    "take_off", "goto", "move", "turn", "look", "hold", "rth", "land",
})
FLIGHT_AUTHORITY_TOOLS = FLIGHT_TOOLS | {"cancel"}
# Autonomous Vision Mode tools (exposed on MAIN_ROLE only when control_system == "autonomy").
AUTONOMY_TOOLS = frozenset({
    "set_environment_mode",
    "look_around",
    "lock_target",
    "locate_and_lock",
    "approach_target",
    "follow_target",
    "orbit_target",
    "scan_candidates",
    "yaw_and_scan",
    "stop_and_hover",
    "clear_target_lock",
    "get_drone_state",
    "measure_distance",
    "zoom_frame",
    "capture_snapshot",
    "get_depth_frame",
})
# Classic-only discrete perception/grounding tools hidden from list_tools() in Autonomous Vision Mode.
# Navigation & camera tools (`goto`, `move`, `turn`, `look`, map tools) remain unlocked.
CLASSIC_ONLY_TOOLS = frozenset({
    "point",
    "set_vocabulary",
    "watch_region",
    "remove_region_watch",
    "get_candidate_motion",
    "list_region_watches",
})
# The roles a camera lease may name besides MAIN_ROLE and ``none`` (horus.mcp_server.lease).
CAMERA_ROLES = frozenset({"pilot", "spotter"})
# The helpers a member may grow: slots 1..HELPER_SLOTS below each parent, their bearer tokens
# derived recursively from the parent token with HELPER_TOKEN_LABEL. MAX_HELPER_DEPTH bounds the
# tree: a helper below that depth may grow helpers, one at the maximum may not.
HELPER_SLOTS = 8
MAX_HELPER_DEPTH = 2
HELPER_TOKEN_LABEL = "horus-helper-v1"
# The tools a helper of any member may call: reads only (pose, link, maps and routes, task status,
# camera frames and already-seen motion). Fail-closed: a helper gets its parent's role tools from
# this set alone, so a tool nobody classified reaches no helper.
HELPER_ALLOWED = frozenset({
    "get_state", "get_map", "get_link_status",
    "get_frame", "get_raw_frame", "list_candidates",
    "get_candidate_motion", "list_region_watches",
    "get_task_status", "wait_for_task", "wait_events", "wait_for_event",
    "find_place", "get_area_map", "get_map_index", "get_map_tile", "get_live_map", "plan_route",
})
# The tools no helper may call, whatever its parent's role: flight, camera pointing, the operator
# lock, every tool that writes and ``cancel`` (it stops a running task). HELPER_ALLOWED alone
# decides what a helper gets; this set exists so every registered tool is classified, and
# tests/test_mcp_server_roles.py fails while a new tool is in neither set.
HELPER_EXCLUDED = frozenset({
    "take_off", "goto", "move", "turn", "look", "hold", "rth", "land",
    "operator_emergency", "operator_release", "operator_command", "set_camera_owner",
    "point", "lock_target", "set_vocabulary", "set_mode", "watch_region", "remove_region_watch",
    "mark_place", "cancel",
}) | AUTONOMY_TOOLS


@dataclass(frozen=True)
class CrewRole:
    name: str
    # The environment variable holding the member's bearer token; unset: no such member.
    token_env: str
    tools: frozenset[str]


CREW_ROLES: tuple[CrewRole, ...] = (
    CrewRole("planner", "HORUS_MCP_PLANNER_TOKEN",
             frozenset({"get_state", "get_map", "find_place", "get_area_map", "mark_place", "plan_route"})),
    CrewRole("pilot", "HORUS_MCP_PILOT_TOKEN", FLIGHT_TOOLS | {
        "cancel", "get_state", "get_map", "get_link_status",
        "get_frame", "get_raw_frame", "list_candidates", "get_candidate_motion",
        "list_region_watches", "get_task_status", "wait_for_task", "wait_for_event",
    }),
    CrewRole("spotter", "HORUS_MCP_SPOTTER_TOKEN", frozenset({
        "look", "get_state", "get_map", "get_link_status",
        "get_frame", "get_raw_frame", "list_candidates", "get_candidate_motion",
        "list_region_watches", "get_task_status", "wait_for_task", "wait_for_event",
        "point", "set_vocabulary", "watch_region", "remove_region_watch",
    })),
    CrewRole("safety_officer", "HORUS_MCP_SAFETY_OFFICER_TOKEN", frozenset({
        "get_state", "get_map", "get_link_status", "get_frame", "list_candidates",
        "get_candidate_motion", "list_region_watches", "get_task_status", "wait_for_task",
        "wait_for_event", "find_place", "get_area_map",
    })),
)
_CREW = {role.name: role for role in CREW_ROLES}
# Tools only the crew roles listing them may call; the main token has every other tool.
CREW_ONLY_TOOLS = frozenset({"plan_route"})


@dataclass(frozen=True)
class RolePolicy:
    """Who may fly and point, resolved once per board from the tokens it was started with.

    ``configured`` holds the role names with a token (main and any crew role); ``main_denied`` the
    tools the main token loses because a pilot flies. A camera lease may name only a role in
    ``pointing_roles`` (or ``none``), and its default owner is the first of main, pilot that may.
    """

    configured: frozenset[str] = frozenset({MAIN_ROLE})
    main_denied: frozenset[str] = frozenset()

    @property
    def flight_authority(self) -> str:
        return "pilot" if "pilot" in self.configured else MAIN_ROLE

    @property
    def pointing_roles(self) -> frozenset[str]:
        roles = {role for role in CAMERA_ROLES if role in self.configured}
        if "pilot" not in self.configured:
            roles.add(MAIN_ROLE)
        return frozenset(roles)

    @property
    def default_camera_owner(self) -> str:
        return "pilot" if "pilot" in self.configured else MAIN_ROLE

    def may_point(self, role: str | None) -> bool:
        return role in self.pointing_roles

    def may_hold_camera(self, owner: str) -> bool:
        return owner == "none" or owner in self.pointing_roles


def policy_for(tokens: Mapping[str, str]) -> RolePolicy:
    """The board's authority: the roles the bearer map has, and the main token's denial with a pilot."""
    configured = frozenset(name for name in tokens if "/" not in name)
    denied = FLIGHT_AUTHORITY_TOOLS if "pilot" in configured else frozenset()
    return RolePolicy(configured=configured, main_denied=frozenset(denied))


def helper_role_name(parent_path: str, slot: int) -> str:
    """``planner`` and 1 -> ``planner/1``; ``planner/1`` and 2 -> ``planner/1/2``. The name is also
    the agent path."""
    return f"{parent_path}/{slot}"


def helper_token(parent_token: str, parent_path: str, slot: int) -> str:
    """A helper's bearer token, derived recursively from its parent's token on both sides.

    The root call passes a member role token and its role name; a child passes the helper token of
    ``parent_path`` and that path. The depth-1 values therefore stay exactly as they were.
    """
    message = f"{HELPER_TOKEN_LABEL}:{parent_path}/{slot}".encode("utf-8")
    return hmac.new(parent_token.encode("utf-8"), message, hashlib.sha256).hexdigest()


def helper_tools(role: CrewRole) -> frozenset[str]:
    """The tools a helper of ``role`` may call: its parent's tools that only read
    (``role.tools & HELPER_ALLOWED``). A tool outside ``HELPER_ALLOWED`` reaches no helper."""
    return role.tools & HELPER_ALLOWED


def _parse_role(role: str | None) -> tuple[CrewRole, tuple[int, ...] | None] | None:
    """The member role and helper path of a role name; ``None`` for a name the board does not know.

    A member name has no slots (``planner``); a helper has one or two (``planner/1``,
    ``planner/1/2``). A deeper path, a zero, a leading zero, a non-number or a trailing slash is
    unknown, so no new authority reaches an uncanonical name.
    """
    parts = (role or "").split("/")
    crew = _CREW.get(parts[0])
    if crew is None:
        return None
    if len(parts) == 1:
        return crew, None
    if len(parts) - 1 > MAX_HELPER_DEPTH:
        return None
    slots: list[int] = []
    for slot_text in parts[1:]:
        if not slot_text.isdigit():
            return None
        slot = int(slot_text)
        if not 1 <= slot <= HELPER_SLOTS or slot_text != str(slot):
            return None
        slots.append(slot)
    return crew, tuple(slots)


def agent_path(role: str | None) -> str | None:
    """The agent path of a helper role (``planner/1`` or ``planner/1/2``); ``None`` for the main
    role and a member."""
    parsed = _parse_role(role)
    if parsed is None or parsed[1] is None:
        return None
    return role


def counts_as_contact(role: str | None) -> bool:
    """Whether a call by ``role`` is AI contact: main and members are, helpers are not."""
    return role is None or role == MAIN_ROLE or role in _CREW


def role_tokens(main_token: str, environ: Mapping[str, str]) -> dict[str, str]:
    """Role name -> bearer token: the main role, every crew role whose token is set, and the
    finite helper tree below it (derived from the role token, never read from the environment)."""
    tokens = {MAIN_ROLE: main_token}

    def add(name: str, token: str, source: str, slot: int | None = None) -> None:
        if any(
            hmac.compare_digest(token.encode("utf-8"), other.encode("utf-8"))
            for other in tokens.values()
        ):
            if slot is None:
                raise RuntimeError(f"{source} must differ from every other drone board token")
            raise RuntimeError(
                f"{source}'s helper slot {slot} token collides with another drone board token"
            )
        tokens[name] = token

    def derive(parent_token: str, parent_path: str, depth: int) -> None:
        if depth > MAX_HELPER_DEPTH:
            return
        for slot in range(1, HELPER_SLOTS + 1):
            path = helper_role_name(parent_path, slot)
            derived = helper_token(parent_token, parent_path, slot)
            add(path, derived, parent_path, slot)
            derive(derived, path, depth + 1)

    for role in CREW_ROLES:
        token = environ.get(role.token_env, "")
        if not token:
            continue
        add(role.name, token, role.token_env)
        derive(token, role.name, 1)
    return tokens


def roles_summary(tokens: Mapping[str, str]) -> str:
    """The start-up log's role list: members once, with their helper slot range and depth."""
    parts = [MAIN_ROLE] if MAIN_ROLE in tokens else []
    for role in CREW_ROLES:
        if role.name not in tokens:
            continue
        slots = sum(
            1 for slot in range(1, HELPER_SLOTS + 1) if helper_role_name(role.name, slot) in tokens
        )
        parts.append(
            f"{role.name} (helpers 1-{slots}, depth 1-{MAX_HELPER_DEPTH})" if slots else role.name
        )
    return ", ".join(parts)


def may_call(role: str | None, tool: str, policy: RolePolicy | None = None) -> bool:
    policy = policy or RolePolicy()
    if role == MAIN_ROLE:
        return tool not in CREW_ONLY_TOOLS and tool not in policy.main_denied
    parsed = _parse_role(role)
    if parsed is None:
        return False
    crew, slots = parsed
    return tool in (crew.tools if slots is None else helper_tools(crew))


def refusal(role: str | None, tool: str, policy: RolePolicy | None = None) -> str:
    """The error a caller gets for a tool outside its role: ``<tool> refused for drone board role
    <role>: ...``. A flight tool the commander lost names the crew roles that hold it."""
    if role == MAIN_ROLE:
        owners = ", ".join(crew.name for crew in CREW_ROLES if tool in crew.tools)
        return f"{tool} refused for drone board role {MAIN_ROLE}: it is a crew tool ({owners})"
    parsed = _parse_role(role)
    if parsed is None:
        return f"{tool} refused: the drone board knows no role for this caller"
    crew, slots = parsed
    allowed = crew.tools if slots is None else helper_tools(crew)
    return f"{tool} refused for drone board role {role}: its tools are {', '.join(sorted(allowed))}"


def caller_role(mcp: Any) -> str | None:
    """The role the bearer gate put in the current request's scope; ``None`` outside an HTTP
    request through the gate."""
    try:
        request = mcp.get_context().request_context.request
    except ValueError:  # outside a request
        return None
    scope = getattr(request, "scope", None)
    return scope.get(ROLE_SCOPE_KEY) if isinstance(scope, Mapping) else None


def crew_role(role: str | None) -> str | None:
    """The member role behind ``role`` (a member's or its helper's), else ``None``."""
    parsed = _parse_role(role)
    return parsed[0].name if parsed is not None else None


def create_role_gated_mcp(name: str, *, instructions: str | None = None) -> Any:
    """A FastMCP server whose tool list and tool calls follow the role the bearer gate put in the
    request's scope. A call without one (no HTTP request through the gate) gets no tool. A refused
    call reaches no tool; ``on_refused(role, tool, arguments, error)``, when set, records it."""
    from mcp.server.fastmcp import FastMCP
    from mcp.server.fastmcp.exceptions import ToolError

    class RoleGatedMCP(FastMCP):
        on_refused: Callable[[str | None, str, dict[str, Any], Exception], None] | None = None
        # Set by server.create_application from the token map: who may fly and point.
        policy: RolePolicy = RolePolicy()

        async def list_tools(self) -> list[Any]:
            role = caller_role(self)
            ctx = getattr(self, "_tool_ctx", None)
            mgr = getattr(ctx, "control_mode_manager", None) if ctx is not None else None
            control_system = mgr.control_system if mgr is not None else "classic"
            tools = []
            for tool in await super().list_tools():
                if not may_call(role, tool.name, self.policy):
                    continue
                if control_system == "classic" and tool.name in AUTONOMY_TOOLS:
                    continue
                if control_system == "autonomy" and role == MAIN_ROLE and tool.name in CLASSIC_ONLY_TOOLS:
                    continue
                tools.append(tool)
            return tools

        async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any:
            role = caller_role(self)
            if name in AUTONOMY_TOOLS and role != MAIN_ROLE:
                error = ToolError(refusal(role, name, self.policy))
                if self.on_refused is not None:
                    self.on_refused(role, name, arguments, error)
                raise error
            if not may_call(role, name, self.policy):
                error = ToolError(refusal(role, name, self.policy))
                if self.on_refused is not None:
                    self.on_refused(role, name, arguments, error)
                raise error
            return await super().call_tool(name, arguments)

    # JSON responses, as the crew server uses: an SSE response stream is closed before it ends,
    # so the HTTP client drops that connection and every call pays a fresh TCP handshake. Under
    # a shaped link that doubled each call's round trip (HORUS-Bench H1). No board tool streams
    # progress or log notifications inside a call.
    return RoleGatedMCP(name, instructions=instructions, json_response=True)
