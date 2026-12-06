from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import httpx

from horus.commander.server import create_app
from horus.autonomy.key_manager import (
    clear_gemini_key,
    clear_moondream_key,
    get_gemini_key_status,
    get_moondream_key_status,
    mask_gemini_key,
    mask_moondream_key,
    redact_gemini_key,
    redact_secrets,
    resolve_gemini_key,
    resolve_moondream_key,
    save_gemini_key,
    save_moondream_key,
    test_gemini_connection,
    test_grounding_connection,
    test_moondream_connection,
    update_env_key,
)
from horus.studio.settings import StudioSettingsStore
from horus.studio.supervisor import StudioSupervisor


class _DummyCommander:
    settings = None
    event_callback = None
    crew = None

    def bind(self, *a, **kw):
        pass


def test_shared_key_resolution_priority_and_masking(tmp_path: Path, monkeypatch) -> None:
    for k in ("GEMINI_API_KEY", "HORUS_GEMINI_ROBOTICS_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    env_file = tmp_path / ".env"
    env_file.write_text("# comment\nFOO=bar\nGEMINI_API_KEY=AIzaSyEnvKey123456789oEfw\n", encoding="utf-8")
    store = StudioSettingsStore(tmp_path / "cfg")

    # 3. .env fallback
    res = resolve_gemini_key(store, env_path=env_file, environ={})
    assert res.configured is True
    assert res.source == "env"
    assert res.masked_key == "AIza...oEfw"
    assert res.api_key == "AIzaSyEnvKey123456789oEfw"

    # 2. AI Pilot key overrides .env
    store.update_secrets({"GEMINI_API_KEY": "AIzaSyPilotKey9999999abcd"})
    res2 = resolve_gemini_key(store, env_path=env_file, environ={})
    assert res2.source == "ai_pilot"
    assert res2.masked_key == "AIza...abcd"

    # 1. Dedicated Robotics settings override overrides AI Pilot
    store.update_secrets({"GEMINI_ROBOTICS_API_KEY": "AIzaSyRoboticsOverride123wxyz"})
    res3 = resolve_gemini_key(store, env_path=env_file, environ={})
    assert res3.source == "autonomy_settings"
    assert res3.masked_key == "AIza...wxyz"

    # None when cleared everywhere
    empty_env = tmp_path / "empty.env"
    empty_store = StudioSettingsStore(tmp_path / "empty_cfg")
    res4 = resolve_gemini_key(empty_store, env_path=empty_env, environ={})
    assert res4.configured is False
    assert res4.source == "none"
    assert res4.masked_key is None
    assert mask_gemini_key("short") == "****"


def test_safe_env_updates_preserve_comments_and_other_vars(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "# HORUS config\nOTHER_VAR=keep_me\n# Second comment\nGEMINI_API_KEY=old_key\nTAIL_VAR=stay\n",
        encoding="utf-8",
    )
    update_env_key("GEMINI_API_KEY", "AIzaSyFreshKey00001111", env_path=env_file)
    content = env_file.read_text(encoding="utf-8")
    assert "# HORUS config\n" in content
    assert "OTHER_VAR=keep_me\n" in content
    assert "# Second comment\n" in content
    assert "GEMINI_API_KEY=AIzaSyFreshKey00001111\n" in content
    assert "TAIL_VAR=stay\n" in content
    assert "old_key" not in content

    store = StudioSettingsStore(tmp_path / "cfg")
    env_dict: dict[str, str] = {}
    status = save_gemini_key("AIzaSySavedKey1234567899", store=store, env_path=env_file, environ=env_dict)
    assert status["configured"] is True
    assert status["masked_key"] == "AIza...7899"
    assert env_dict["GEMINI_API_KEY"] == "AIzaSySavedKey1234567899"

    cleared = clear_gemini_key(store=store, env_path=env_file, environ=env_dict)
    assert cleared["configured"] is False
    assert "AIzaSySavedKey1234567899" not in env_file.read_text(encoding="utf-8")


def test_redaction_strips_secrets() -> None:
    secret = "AIzaSyVerySecretTokenValue123456"
    payload = {"error": f"Failed using key {secret}", "nested": [secret]}
    redacted = redact_gemini_key(payload, secret)
    serialized = json.dumps(redacted)
    assert secret not in serialized
    assert "[REDACTED]" in serialized


def test_test_gemini_connection_error_classifications(tmp_path: Path) -> None:
    store = StudioSettingsStore(tmp_path)
    store.update_secrets({"GEMINI_API_KEY": "AIzaSyTestSecretKey123456"})

    # 1. Success
    seen_kwargs: list[dict] = []

    class _OkClient:
        class interactions:
            @staticmethod
            def create(**kwargs):
                seen_kwargs.append(kwargs)
                return SimpleNamespace(outputs=[SimpleNamespace(text="OK")])

    ok_res = test_gemini_connection(store, client_factory=lambda _k: _OkClient())
    assert ok_res["ok"] is True
    assert ok_res["error_kind"] is None
    assert ok_res["model"] == "gemini-robotics-er-2-preview"
    assert seen_kwargs[0]["api_version"] == "v1beta"

    # 2. 401 auth error
    class _Err401(Exception):
        status_code = 401

    class _Client401:
        class interactions:
            @staticmethod
            def create(**kwargs):
                raise _Err401("401 Unauthorized AIzaSyTestSecretKey123456")

    r401 = test_gemini_connection(store, client_factory=lambda _k: _Client401())
    assert r401["ok"] is False
    assert r401["error_kind"] == "auth"
    assert "AIzaSyTestSecretKey123456" not in json.dumps(r401)

    # 3. 403 restricted_key error
    class _Err403(Exception):
        status_code = 403

    class _Client403:
        class interactions:
            @staticmethod
            def create(**kwargs):
                raise _Err403("403 PERMISSION_DENIED")

    r403 = test_gemini_connection(store, client_factory=lambda _k: _Client403())
    assert r403["ok"] is False
    assert r403["error_kind"] == "restricted_key"
    assert "Generative Language API" in (r403["error"] or "")

    # 4. 429 quota
    class _Err429(Exception):
        status_code = 429

    class _Client429:
        class interactions:
            @staticmethod
            def create(**kwargs):
                raise _Err429("429 RESOURCE_EXHAUSTED")

    r429 = test_gemini_connection(store, client_factory=lambda _k: _Client429())
    assert r429["ok"] is False
    assert r429["error_kind"] == "quota"

    # 5. Network error
    class _ClientNet:
        class interactions:
            @staticmethod
            def create(**kwargs):
                raise TimeoutError("timed out")

    rnet = test_gemini_connection(store, client_factory=lambda _k: _ClientNet())
    assert rnet["ok"] is False
    assert rnet["error_kind"] == "network"


def test_http_test_gemini_key_endpoint_and_no_secret_leak(tmp_path: Path, monkeypatch) -> None:
    secret = "AIzaSyHttpEndpointSecretKey9988"
    store = StudioSettingsStore(tmp_path)
    store.update_secrets({"GEMINI_API_KEY": secret})
    supervisor = StudioSupervisor(settings_store=store, runs_root=tmp_path / "runs")
    app = create_app(_DummyCommander(), token="laptop-tok", studio=supervisor)

    monkeypatch.setattr(
        "horus.autonomy.key_manager.test_gemini_connection",
        lambda _store, api_key_override=None: {
            "ok": False,
            "latency_ms": 12,
            "model": "gemini-robotics-er-2-preview",
            "error": f"Bad request with {api_key_override or secret}",
            "error_kind": "restricted_key",
        },
    )

    async def _run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r1 = await client.get(
                "/api/studio/settings",
                headers={"Authorization": "Bearer laptop-tok"},
            )
            assert r1.status_code == 200
            assert secret not in r1.text
            assert r1.json()["autonomy"]["gemini_key"]["configured"] is True

            r2 = await client.post(
                "/api/settings/test-gemini-key",
                headers={"Authorization": "Bearer laptop-tok"},
                json={"api_key": secret},
            )
            assert r2.status_code == 200
            body = r2.json()
            assert body["ok"] is False
            assert body["error_kind"] == "restricted_key"
            assert secret not in r2.text

    asyncio.run(_run())
    assert get_gemini_key_status(store)["masked_key"] == "AIza...9988"


def test_moondream_key_lifecycle_redaction_and_mocked_connection(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("MOONDREAM_API_KEY", raising=False)
    env_file = tmp_path / ".env"
    store = StudioSettingsStore(tmp_path / "cfg")
    env_dict: dict[str, str] = {}

    md_secret = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiJ0ZXN0In0.sig1234abcd"
    st = save_moondream_key(md_secret, store=store, env_path=env_file, environ=env_dict)
    assert st["configured"] is True
    assert st["masked_key"] == "eyJh...abcd"
    assert mask_moondream_key(md_secret) == "eyJh...abcd"
    assert env_dict["MOONDREAM_API_KEY"] == md_secret
    assert resolve_moondream_key(store, env_path=env_file, environ=env_dict).api_key == md_secret

    # Redaction strips Moondream tokens as well
    red = redact_secrets(f"Unauthorized header {md_secret} / md_testsecretkey123456")
    assert md_secret not in red
    assert "md_testsecretkey123456" not in red
    assert "[REDACTED]" in red

    # Mocked HTTP tests (200, 401, 404, 429, TimeoutError)
    def _mock_client(status_code: int, body: str = "{}") -> httpx.Client:
        def _handler(req: httpx.Request) -> httpx.Response:
            assert req.headers.get("X-Moondream-Auth") == md_secret
            return httpx.Response(status_code, text=body)

        return httpx.Client(transport=httpx.MockTransport(_handler))

    ok_res = test_moondream_connection(store, env_path=env_file, http_client=_mock_client(200, '{"answer":"ok"}'))
    assert ok_res["ok"] is True
    assert ok_res["provider"] == "moondream"
    assert ok_res["model"] == "moondream3.1-9B-A2B"

    assert test_moondream_connection(api_key_override=md_secret, http_client=_mock_client(401, "nope"))["error_kind"] == "invalid_key"
    assert test_moondream_connection(api_key_override=md_secret, http_client=_mock_client(404, "missing"))["error_kind"] == "model_not_found"
    assert test_moondream_connection(api_key_override=md_secret, http_client=_mock_client(429, "limit"))["error_kind"] == "quota"

    def _timeout(_req: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    net_res = test_grounding_connection(
        "moondream",
        api_key_override=md_secret,
        http_client=httpx.Client(transport=httpx.MockTransport(_timeout)),
    )
    assert net_res["ok"] is False
    assert net_res["error_kind"] == "network"
    assert md_secret not in json.dumps(net_res)

    # /api/settings/test-grounding-key HTTP endpoint
    supervisor = StudioSupervisor(settings_store=store, runs_root=tmp_path / "runs")
    app = create_app(_DummyCommander(), token="laptop-tok", studio=supervisor)
    monkeypatch.setattr(
        "horus.autonomy.key_manager.test_grounding_connection",
        lambda prov, _store, api_key_override=None: {
            "ok": True,
            "provider": prov,
            "latency_ms": 9,
            "model": "moondream3.1-9B-A2B",
            "error": None,
            "error_kind": None,
        },
    )

    async def _http_check():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            r = await client.post(
                "/api/settings/test-grounding-key",
                headers={"Authorization": "Bearer laptop-tok"},
                json={"provider": "moondream"},
            )
            assert r.status_code == 200
            assert r.json()["ok"] is True
            assert r.json()["provider"] == "moondream"

            rs = await client.get("/api/studio/settings", headers={"Authorization": "Bearer laptop-tok"})
            assert rs.status_code == 200
            assert rs.json()["autonomy"]["moondream_key"]["configured"] is True
            assert md_secret not in rs.text

    asyncio.run(_http_check())

    cleared = clear_moondream_key(store=store, env_path=env_file, environ=env_dict)
    assert cleared["configured"] is False
    assert get_moondream_key_status(store, env_path=env_file, environ=env_dict)["configured"] is False
    assert md_secret not in env_file.read_text(encoding="utf-8")
