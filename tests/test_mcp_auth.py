from __future__ import annotations

import asyncio

import pytest

from horus.mcp_server.roles import HELPER_SLOTS, ROLE_SCOPE_KEY, role_tokens
from horus.mcp_server.server import BearerTokenASGI


def _gate(tokens):
    seen = []

    async def downstream(scope, receive, send):
        seen.append(scope)

    app = BearerTokenASGI(downstream, tokens)

    async def request(headers, extra=None):
        messages = []

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(message):
            messages.append(message)

        await app({"type": "http", "headers": headers, **(extra or {})}, receive, send)
        return messages

    return request, seen


def test_mcp_rejects_missing_or_invalid_bearer_token_before_dispatch():
    request, seen = _gate({"main": "correct-secret", "planner": "planner-secret"})

    missing = asyncio.run(request([]))
    wrong = asyncio.run(request([(b"authorization", b"Bearer wrong-secret")]))
    bare = asyncio.run(request([(b"authorization", b"planner-secret")]))

    assert missing[0]["status"] == 401
    assert wrong[0]["status"] == 401
    assert bare[0]["status"] == 401
    assert (b"www-authenticate", b"Bearer") in missing[0]["headers"]
    assert not seen


def test_each_token_reaches_the_tools_as_its_own_role_and_a_client_cannot_claim_one():
    request, seen = _gate({"main": "correct-secret", "planner": "planner-secret"})

    asyncio.run(request([(b"authorization", b"Bearer planner-secret")], {ROLE_SCOPE_KEY: "main"}))
    asyncio.run(request([(b"authorization", b"Bearer correct-secret")]))

    assert [scope[ROLE_SCOPE_KEY] for scope in seen] == ["planner", "main"]


def test_crew_tokens_come_from_the_environment_and_must_differ_from_the_others():
    assert role_tokens("main-secret", {}) == {"main": "main-secret"}
    assert role_tokens("main-secret", {"HORUS_MCP_PLANNER_TOKEN": ""}) == {"main": "main-secret"}
    tokens = role_tokens("main-secret", {"HORUS_MCP_PLANNER_TOKEN": "p"})
    assert tokens["planner"] == "p"
    assert tokens["planner/1"] == roles_helper_token("p", 1)
    assert len(tokens) == 2 + HELPER_SLOTS + HELPER_SLOTS * HELPER_SLOTS
    with pytest.raises(RuntimeError, match="HORUS_MCP_PLANNER_TOKEN must differ") as refused:
        role_tokens("s3cret-token", {"HORUS_MCP_PLANNER_TOKEN": "s3cret-token"})
    assert "s3cret" not in str(refused.value)
    with pytest.raises(ValueError, match="must not be empty"):
        BearerTokenASGI(lambda *a: None, {"main": ""})


def test_nested_helper_tokens_are_recursive_and_depth_is_capped():
    from horus.mcp_server.roles import helper_token

    tokens = role_tokens("main-secret", {"HORUS_MCP_PLANNER_TOKEN": "planner-secret"})
    root = tokens["planner/1"]
    assert tokens["planner/1/2"] == helper_token(root, "planner/1", 2)
    assert tokens["planner/1/2"] != tokens["planner/2/1"]
    assert "planner/1/2/1" not in tokens
    assert len(tokens) == 2 + HELPER_SLOTS + HELPER_SLOTS * HELPER_SLOTS


def roles_helper_token(role_token: str, slot: int) -> str:
    from horus.mcp_server.roles import helper_token

    return helper_token(role_token, "planner", slot)


def test_token_collision_checks_use_constant_time_comparison(monkeypatch):
    from horus.mcp_server import roles

    compare = roles.hmac.compare_digest
    compared = []

    def tracked(left, right):
        compared.append((left, right))
        return compare(left, right)

    monkeypatch.setattr(roles.hmac, "compare_digest", tracked)
    assert role_tokens("main-secret", {"HORUS_MCP_PLANNER_TOKEN": "planner-secret"})["planner"] == "planner-secret"
    # The role token and every derived helper token went through the constant-time comparison.
    assert (b"planner-secret", b"main-secret") in compared
    assert len(compared) >= 1 + HELPER_SLOTS + HELPER_SLOTS * HELPER_SLOTS
    assert all(isinstance(left, bytes) and isinstance(right, bytes) for left, right in compared)
