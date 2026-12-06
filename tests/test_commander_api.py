"""Anthropic/OpenAI tools backends driven by fake provider clients (no network)."""

from __future__ import annotations

import asyncio
import base64
import json
import sys
from types import ModuleType, SimpleNamespace

import pytest

from horus.commander.backends import MODEL_DISALLOWED_TOOLS, APICommanderBackend
from horus.config import CommanderSettings


_MCP_TOOLS = [
    SimpleNamespace(name=name, description=f"{name} tool", inputSchema={"type": "object"})
    for name in ("get_state", "wait_events", "wait_for_event", "hold",
                 "operator_emergency", "operator_release", "operator_command")
]


class _OpenAIMessage:
    """Shape of ``openai.types.chat.ChatCompletionMessage`` the backend relies on."""

    def __init__(self, content=None, tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls

    def model_dump(self, exclude_none=False):
        payload = {"role": "assistant", "content": self.content, "tool_calls": None}
        if self.tool_calls:
            payload["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.function.name, "arguments": call.function.arguments},
                }
                for call in self.tool_calls
            ]
        return {key: value for key, value in payload.items() if value is not None or not exclude_none}


def _install_fake_provider(monkeypatch, provider, script, requests, client_kwargs):
    """Install a fake SDK module whose model answers ``script(round)``.

    ``script`` returns ``("tool", name, arguments)`` or ``("text", text)``.
    """

    def reply(index):
        step = script(index)
        if provider == "openai":
            if step[0] == "tool":
                call = SimpleNamespace(
                    id=f"call-{index}",
                    function=SimpleNamespace(name=step[1], arguments=json.dumps(step[2])),
                )
                message = _OpenAIMessage(tool_calls=[call])
            else:
                message = _OpenAIMessage(content=step[1])
            return SimpleNamespace(
                choices=[SimpleNamespace(message=message)],
                usage=SimpleNamespace(prompt_tokens=1234, total_tokens=1300),
            )
        if step[0] == "tool":
            content = [SimpleNamespace(type="tool_use", id=f"call-{index}", name=step[1], input=step[2])]
        else:
            content = [SimpleNamespace(type="text", text=step[1])]
        return SimpleNamespace(
            content=content,
            usage=SimpleNamespace(input_tokens=800, cache_read_input_tokens=100, output_tokens=5),
        )

    class Endpoint:
        async def create(self, **arguments):
            requests.append({**arguments, "messages": [dict(message) for message in arguments["messages"]]})
            return reply(len(requests) - 1)

    def make_client(**kwargs):
        client_kwargs.append(kwargs)
        if provider == "openai":
            return SimpleNamespace(chat=SimpleNamespace(completions=Endpoint()))
        return SimpleNamespace(messages=Endpoint())

    module = ModuleType(provider)
    if provider == "openai":
        module.AsyncOpenAI = make_client
    else:
        module.AsyncAnthropic = make_client
    monkeypatch.setitem(sys.modules, provider, module)


class _Session:
    def __init__(self):
        self.calls = []

    async def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        return SimpleNamespace(isError=False, content=[SimpleNamespace(type="text", text='{"ok": true}')])


def _backend(provider, session, **settings):
    return APICommanderBackend(
        provider,
        CommanderSettings(provider=provider, base_url="http://fake.invalid/v1", **settings),
        "api-key",
        session=session,
        mcp_tools=list(_MCP_TOOLS),
        system_prompt="HORUS safety prompt",
    )


async def _drain(backend):
    await backend.close()
    return [record async for record in backend.stream_records()]


def test_openai_backend_completes_a_tool_call_round_trip(monkeypatch):
    requests, client_kwargs = [], []
    _install_fake_provider(
        monkeypatch,
        "openai",
        lambda index: ("tool", "get_state", {"verbose": True}) if index == 0 else ("text", "drone is idle"),
        requests,
        client_kwargs,
    )
    session = _Session()
    backend = _backend("openai", session)

    async def scenario():
        result = await backend.send("[operator] report state")
        return result, await _drain(backend)

    result, records = asyncio.run(scenario())

    assert result == "drone is idle"
    assert client_kwargs == [{"api_key": "api-key", "base_url": "http://fake.invalid/v1"}]
    assert session.calls == [("get_state", {"verbose": True})]
    assert len(requests) == 2
    system, user, assistant, tool = requests[1]["messages"]
    assert system == {"role": "system", "content": "HORUS safety prompt"}
    assert user == {"role": "user", "content": "[operator] report state"}
    assert assistant["tool_calls"][0]["id"] == "call-0"
    assert assistant["tool_calls"][0]["function"]["name"] == "get_state"
    assert tool == {"role": "tool", "tool_call_id": "call-0", "content": '{"ok": true}'}
    assert [record["kind"] for record in records] == [
        "tool_use",
        "tool_result",
        "assistant_text",
        "final_result",
    ]
    assert all(record["source"] == "openai" for record in records)
    assert records[0]["args"] == {"verbose": True}
    assert records[-1]["text"] == "drone is idle"


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_api_backend_offers_only_the_tools_claude_code_allows(monkeypatch, provider):
    requests = []
    _install_fake_provider(monkeypatch, provider, lambda _index: ("text", "ok"), requests, [])
    backend = _backend(provider, _Session())

    assert asyncio.run(backend.send("[operator] hello")) == "ok"

    tools = requests[0]["tools"]
    names = [tool["function"]["name"] if provider == "openai" else tool["name"] for tool in tools]
    assert {"wait_events", "operator_emergency", "operator_release", "operator_command", "get_map_index", "get_map_tile",
            "get_live_map"} <= MODEL_DISALLOWED_TOOLS
    assert names == ["get_state", "wait_for_event", "hold"]


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_api_backend_refuses_unadvertised_operator_commands(monkeypatch, provider):
    requests = []
    arguments = {"action": "move", "arguments": {"forward_m": 1.0}}
    _install_fake_provider(
        monkeypatch, provider,
        lambda index: ("tool", "operator_command", arguments) if index == 0 else ("text", "ok"),
        requests, [],
    )
    session = _Session()
    backend = _backend(provider, session)

    assert asyncio.run(backend.send("[operator] hello")) == "ok"
    assert session.calls == []
    assert "operator_command is reserved for the Control app" in json.dumps(requests[1]["messages"][-1])


@pytest.mark.parametrize("provider", ["openai", "anthropic"])
def test_api_backend_stops_after_max_turns_tool_call_rounds(monkeypatch, provider):
    requests = []
    _install_fake_provider(
        monkeypatch, provider, lambda _index: ("tool", "get_state", {}), requests, []
    )
    session = _Session()
    backend = _backend(provider, session, max_turns=3)

    with pytest.raises(RuntimeError, match=r"max_turns \(3\)"):
        asyncio.run(backend.send("[operator] loop forever"))

    assert len(requests) == 3
    assert len(session.calls) == 3
    assert backend._history == []  # the failed turn is rolled back entirely


def test_openai_backend_reports_the_images_it_gives_the_model_as_ai_views(monkeypatch):
    picture = b"\x89PNG\r\n\x1a\n" + bytes(range(256)) * 4
    encoded = base64.b64encode(picture).decode("ascii")
    requests = []
    _install_fake_provider(
        monkeypatch, "openai",
        lambda index: ("tool", "get_frame", {}) if index == 0 else ("text", "a plaza"),
        requests, [],
    )

    class Session:
        async def call_tool(self, name, arguments):
            return SimpleNamespace(isError=False, content=[
                SimpleNamespace(type="text", text='{"frame_id": 3}'),
                SimpleNamespace(type="image", mimeType="image/png", data=encoded),
            ])

    backend = _backend("openai", Session())

    async def scenario():
        result = await backend.send("[operator] look")
        return result, await _drain(backend)

    result, records = asyncio.run(scenario())

    assert result == "a plaza"
    image_message = requests[1]["messages"][-1]
    assert image_message["content"][1]["image_url"]["url"] == f"data:image/png;base64,{encoded}"
    assert [record for record in records if record["kind"] == "ai_view"] == [{
        "source": "openai", "kind": "ai_view", "tool": "get_frame", "tool_use_id": "call-0",
        "frame_id": 3,
        "mime_type": "image/png", "image": picture,
    }]


@pytest.mark.parametrize(("provider", "tokens"), [("openai", 1234), ("anthropic", 900)])
def test_a_backend_reports_the_prompt_tokens_of_its_last_call(monkeypatch, provider, tokens):
    requests, client_kwargs = [], []
    _install_fake_provider(
        monkeypatch, provider, lambda index: ("text", "drone is idle"), requests, client_kwargs)
    backend = _backend(provider, _Session())

    asyncio.run(backend.send("[operator] state"))

    load = backend.conversation_load()
    assert load["source"] == "usage" and load["tokens"] == tokens
    assert load["chars"] > 0


def test_openai_streaming_emits_assistant_delta_and_handles_streamed_tool_calls(monkeypatch):
    rounds = {"count": 0}

    class _StreamingCompletions:
        async def create(self, **kwargs):
            assert kwargs.get("stream") is True
            idx = rounds["count"]
            rounds["count"] += 1

            async def _gen():
                if idx == 0:
                    yield SimpleNamespace(
                        usage=None,
                        choices=[SimpleNamespace(delta=SimpleNamespace(
                            content="Checking state ",
                            tool_calls=[SimpleNamespace(index=0, id="call-s1", function=SimpleNamespace(name="get_", arguments="{"))],
                        ))],
                    )
                    yield SimpleNamespace(
                        usage=SimpleNamespace(prompt_tokens=321),
                        choices=[SimpleNamespace(delta=SimpleNamespace(
                            content=None,
                            tool_calls=[SimpleNamespace(index=0, id=None, function=SimpleNamespace(name="state", arguments="}"))],
                        ))],
                    )
                else:
                    yield SimpleNamespace(
                        usage=None,
                        choices=[SimpleNamespace(delta=SimpleNamespace(content="Drone ", tool_calls=None))],
                    )
                    yield SimpleNamespace(
                        usage=SimpleNamespace(prompt_tokens=456),
                        choices=[SimpleNamespace(delta=SimpleNamespace(content="is ready.", tool_calls=None))],
                    )

            return _gen()

    module = ModuleType("openai")
    module.AsyncOpenAI = lambda **_kw: SimpleNamespace(chat=SimpleNamespace(completions=_StreamingCompletions()))
    monkeypatch.setitem(sys.modules, "openai", module)

    session = _Session()
    backend = _backend("openai", session)

    async def scenario():
        res = await backend.send("[operator] check")
        return res, await _drain(backend)

    result, records = asyncio.run(scenario())
    assert result == "Drone is ready."
    assert session.calls == [("get_state", {})]
    deltas = [r["text"] for r in records if r["kind"] == "assistant_delta"]
    assert deltas == ["Checking state ", "Drone ", "is ready."]
    assert backend.conversation_load()["tokens"] == 456


def test_anthropic_streaming_emits_assistant_delta(monkeypatch):
    class _AnthropicStream:
        def __init__(self):
            self._events = [
                SimpleNamespace(type="content_block_delta", delta=SimpleNamespace(type="text_delta", text="Hello ")),
                SimpleNamespace(type="content_block_delta", delta=SimpleNamespace(type="text_delta", text="pilot.")),
            ]

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        def __aiter__(self):
            self._it = iter(self._events)
            return self

        async def __anext__(self):
            try:
                return next(self._it)
            except StopIteration:
                raise StopAsyncIteration

        async def get_final_message(self):
            return SimpleNamespace(
                content=[SimpleNamespace(type="text", text="Hello pilot.")],
                usage=SimpleNamespace(input_tokens=200),
            )

    class _Messages:
        def stream(self, **_kw):
            return _AnthropicStream()

    module = ModuleType("anthropic")
    module.AsyncAnthropic = lambda **_kw: SimpleNamespace(messages=_Messages())
    monkeypatch.setitem(sys.modules, "anthropic", module)

    backend = _backend("anthropic", _Session())

    async def scenario():
        res = await backend.send("[operator] hi")
        return res, await _drain(backend)

    result, records = asyncio.run(scenario())
    assert result == "Hello pilot."
    assert [r["text"] for r in records if r["kind"] == "assistant_delta"] == ["Hello ", "pilot."]


def test_openai_backend_retries_transient_503_without_switching_models(monkeypatch):
    # Case A: transient 503 followed by retry success
    attempts_a = {"count": 0}

    class _RetryCompletions:
        async def create(self, **kwargs):
            attempts_a["count"] += 1
            if attempts_a["count"] == 1:
                err = RuntimeError("Error code: 503 - [{'error': {'code': 503, 'message': 'high demand', 'status': 'UNAVAILABLE'}}]")
                err.status_code = 503
                raise err
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(
                    content="Recovered after retry.",
                    tool_calls=None,
                    model_dump=lambda exclude_none=True: {"role": "assistant", "content": "Recovered after retry."},
                ))],
                usage=SimpleNamespace(prompt_tokens=100),
            )

    module = ModuleType("openai")
    module.AsyncOpenAI = lambda **_kw: SimpleNamespace(chat=SimpleNamespace(completions=_RetryCompletions()))
    monkeypatch.setitem(sys.modules, "openai", module)
    monkeypatch.setattr(APICommanderBackend, "_retry_backoff_base_s", 0.0)

    backend_a = _backend("openai", _Session(), model="gemini-3.8-flash")
    res_a = asyncio.run(backend_a.send("[operator] status"))
    assert res_a == "Recovered after retry."
    assert attempts_a["count"] == 2

    # Case B: persistent 503 retries the configured model 3 times and raises without switching models
    seen_models: list[str] = []

    class _OverloadCompletions:
        async def create(self, **kwargs):
            seen_models.append(kwargs["model"])
            err = RuntimeError("503 UNAVAILABLE high demand")
            err.status_code = 503
            raise err

    module.AsyncOpenAI = lambda **_kw: SimpleNamespace(chat=SimpleNamespace(completions=_OverloadCompletions()))
    backend_b = APICommanderBackend(
        "openai",
        CommanderSettings(
            provider="openai",
            model="gemini-3.8-flash",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        ),
        "api-key",
        session=_Session(),
        mcp_tools=list(_MCP_TOOLS),
        system_prompt="HORUS safety prompt",
    )

    try:
        asyncio.run(backend_b.send("[operator] status"))
        raise AssertionError("Expected persistent 503 error to propagate")
    except RuntimeError as exc:
        assert "503" in str(exc)

    assert seen_models == ["gemini-3.8-flash", "gemini-3.8-flash", "gemini-3.8-flash"]


def test_openai_backend_streaming_preserves_gemini_thought_signature(monkeypatch):
    import copy
    from openai.types.chat.chat_completion_chunk import ChatCompletionChunk

    captured_messages: list[list[dict]] = []

    class _StreamingSignatureCompletions:
        async def create(self, **kwargs):
            captured_messages.append(copy.deepcopy(kwargs["messages"]))
            turn = len(captured_messages)

            async def stream_turn_1():
                yield ChatCompletionChunk.model_validate({
                    "id": "chunk-1",
                    "object": "chat.completion.chunk",
                    "created": 1,
                    "model": "gemini-3.8-flash",
                    "choices": [{
                        "index": 0,
                        "delta": {
                            "role": "assistant",
                            "extra_content": {"google": {"thought_signature": "msg-sig-abc"}},
                            "tool_calls": [{
                                "index": 0,
                                "id": "call-state-1",
                                "type": "function",
                                "function": {"name": "get_state", "arguments": "{}"},
                                "extra_content": {"google": {"thought_signature": "sig-xyz-123"}},
                            }],
                        },
                    }],
                })

            async def stream_turn_2():
                yield ChatCompletionChunk.model_validate({
                    "id": "chunk-2",
                    "object": "chat.completion.chunk",
                    "created": 2,
                    "model": "gemini-3.8-flash",
                    "choices": [{
                        "index": 0,
                        "delta": {"content": "Drone is IDLE."},
                    }],
                })

            return stream_turn_1() if turn == 1 else stream_turn_2()

    module = ModuleType("openai")
    module.AsyncOpenAI = lambda **_kw: SimpleNamespace(chat=SimpleNamespace(completions=_StreamingSignatureCompletions()))
    monkeypatch.setitem(sys.modules, "openai", module)

    backend = APICommanderBackend(
        "openai",
        CommanderSettings(
            provider="openai",
            model="gemini-3.8-flash",
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        ),
        "api-key",
        session=_Session(),
        mcp_tools=list(_MCP_TOOLS),
        system_prompt="HORUS safety prompt",
    )

    result = asyncio.run(backend.send("[operator] check state"))
    assert result == "Drone is IDLE."
    assert len(captured_messages) == 2

    turn_2_msgs = captured_messages[1]
    assistant_msgs = [m for m in turn_2_msgs if m.get("role") == "assistant"]
    assert len(assistant_msgs) == 1
    assert assistant_msgs[0]["extra_content"] == {"google": {"thought_signature": "msg-sig-abc"}}
    assert assistant_msgs[0]["tool_calls"][0]["extra_content"] == {
        "google": {"thought_signature": "sig-xyz-123"}
    }
