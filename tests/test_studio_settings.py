from __future__ import annotations

import json
import os
from pathlib import Path
import stat

import httpx

from horus.studio.settings import StudioSettings, StudioSettingsStore, mask_secret, test_ai_connection


def test_settings_store_persists_settings_and_0600_masked_secrets(tmp_path: Path, monkeypatch) -> None:
    for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(key, raising=False)

    store = StudioSettingsStore(tmp_path)
    store.save_settings(
        StudioSettings(
            ai_provider="gemini",
            model="gemini-2.5-flash",
            theme="light",
            grounder_backend="cloud-vlm",
            autonomy_sam2_size="sam2.1-hiera-base-plus",
        )
    )
    assert store.load_settings().grounder_backend == "cloud-vlm"
    assert store.load_settings().autonomy_sam2_size == "sam2.1-hiera-base-plus"
    assert StudioSettings.from_dict({"grounder_backend": "invalid-choice"}).grounder_backend == "auto"
    assert StudioSettings.from_dict({"autonomy_sam2_size": "unknown"}).autonomy_sam2_size == "sam2.1-hiera-small"
    store.update_secrets({"GEMINI_API_KEY": "AIzaSySecretKey9876"})

    if os.name == "posix":
        mode = stat.S_IMODE(store.secrets_path.stat().st_mode)
        assert mode == 0o600

    view = store.public_view()
    serialized = json.dumps(view)
    assert "AIzaSySecretKey9876" not in serialized
    assert view["secrets_configured"]["GEMINI_API_KEY"] is True
    assert view["secrets_hints"]["GEMINI_API_KEY"] == "AIz...9876"
    assert view["ai_status"]["configured"] is True
    assert view["ai_status"]["effective_provider"] == "openai"

    cs, api_key, resolved = store.commander_settings()
    assert cs.provider == "openai"
    assert cs.base_url == "https://generativelanguage.googleapis.com/v1beta/openai/"
    assert api_key == "AIzaSySecretKey9876"
    assert resolved["model"] == "gemini-2.5-flash"
    assert mask_secret("short") == "****"


def test_theme_mode_defaults_to_system_and_roundtrips() -> None:
    assert StudioSettings().theme == "system"
    assert StudioSettings.from_dict({"theme": "system"}).theme == "system"
    assert StudioSettings.from_dict({"theme": "dark"}).theme == "dark"
    assert StudioSettings.from_dict({"theme": "light"}).theme == "light"
    assert StudioSettings.from_dict({"theme": "invalid-choice"}).theme == "system"
    assert StudioSettings.from_dict({}).theme == "system"


def test_auto_provider_detection_falls_back_cleanly(tmp_path: Path, monkeypatch) -> None:
    for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY", "OPENROUTER_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr("shutil.which", lambda _: None)

    store = StudioSettingsStore(tmp_path)
    resolved = store.resolve_ai_config()
    assert resolved["configured"] is False
    assert resolved["provider"] == "unconfigured"

    monkeypatch.setenv("OPENAI_API_KEY", "sk-env-openai-123456")
    resolved_env = store.resolve_ai_config()
    assert resolved_env["configured"] is True
    assert resolved_env["provider"] == "openai"


def test_ai_connection_check_uses_provider_endpoint(tmp_path: Path) -> None:
    store = StudioSettingsStore(tmp_path)
    store.save_settings(StudioSettings(ai_provider="openai"))
    store.update_secrets({"OPENAI_API_KEY": "sk-test-key-1234"})

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer sk-test-key-1234"
        return httpx.Response(200, json={"data": []})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        res = test_ai_connection(store, http_client=client)
    assert res["ok"] is True


def test_mcp_token_persists_with_0600_and_respects_env_override(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("HORUS_MCP_TOKEN", raising=False)
    store = StudioSettingsStore(tmp_path)

    assert store.peek_mcp_token() is None
    tok1 = store.get_or_create_mcp_token()
    assert len(tok1) >= 16
    assert store.peek_mcp_token() == tok1
    assert store.get_or_create_mcp_token() == tok1

    if os.name == "posix":
        assert stat.S_IMODE(store.secrets_path.stat().st_mode) == 0o600

    # Reload from a fresh store instance -> same persisted token.
    reloaded = StudioSettingsStore(tmp_path)
    assert reloaded.get_or_create_mcp_token() == tok1

    # Explicit HORUS_MCP_TOKEN env var takes precedence without overwriting secrets.json.
    monkeypatch.setenv("HORUS_MCP_TOKEN", "env-override-token")
    assert reloaded.peek_mcp_token() == "env-override-token"
    assert reloaded.get_or_create_mcp_token() == "env-override-token"

    monkeypatch.delenv("HORUS_MCP_TOKEN", raising=False)
    assert reloaded.get_or_create_mcp_token() == tok1


def test_flight_and_perception_settings_roundtrip_and_clamp(tmp_path: Path) -> None:
    store = StudioSettingsStore(tmp_path)
    st = StudioSettings.from_dict(
        {
            "perception_yolo_enabled": False,
            "perception_reid_enabled": False,
            "perception_ring_buffer_s": 99.0,
            "executor_control_hz": 5.0,
            "telemetry_max_age_s": 0.0,
            "precision_landing_stall_s": 200.0,
        }
    )
    assert st.perception_yolo_enabled is False
    assert st.perception_reid_enabled is False
    assert st.perception_ring_buffer_s == 15.0
    assert st.executor_control_hz == 10.0
    assert st.telemetry_max_age_s == 0.5
    assert st.precision_landing_stall_s == 60.0
    store.save_settings(st)
    reloaded = store.load_settings()
    assert reloaded.perception_yolo_enabled is False
    assert reloaded.perception_reid_enabled is False
    assert reloaded.perception_ring_buffer_s == 15.0


def test_groq_provider_and_live_ai_model_listing_offline_mocked(tmp_path: Path, monkeypatch) -> None:
    import asyncio
    import httpx
    from horus.commander.server import create_app
    from horus.studio.settings import GROQ_BASE_URL, list_ai_provider_models
    from horus.studio.supervisor import StudioSupervisor

    for k in (
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "GEMINI_API_KEY",
        "OPENROUTER_API_KEY",
        "GROQ_API_KEY",
    ):
        monkeypatch.delenv(k, raising=False)

    store = StudioSettingsStore(tmp_path)
    store.save_settings(StudioSettings(ai_provider="auto"))
    store.update_secrets({"GROQ_API_KEY": "gsk_test_12345"})
    resolved = store.resolve_ai_config()
    assert resolved["configured"] is True
    assert resolved["provider"] == "groq"
    assert resolved["effective_provider"] == "openai"
    assert resolved["base_url"] == GROQ_BASE_URL

    # Live model listing across providers using MockTransport (no network)
    seen_urls: list[str] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        seen_urls.append(url)
        if "openrouter.ai" in url:
            return httpx.Response(200, json={
                "data": [
                    {"id": "anthropic/claude-sonnet-4", "name": "Claude Sonnet 4"},
                    {"id": "openai/gpt-4.1", "name": "GPT-4.1"},
                ]
            })
        if "api.groq.com" in url:
            assert req.headers.get("authorization") == "Bearer gsk_test_12345"
            return httpx.Response(200, json={"data": [{"id": "meta-llama/llama-4-scout-17b-16e-instruct"}]})
        if "api.anthropic.com" in url:
            assert req.headers.get("x-api-key") == "ant_key"
            return httpx.Response(200, json={"data": [{"id": "claude-sonnet-4-20250514", "display_name": "Claude Sonnet 4"}]})
        if "generativelanguage.googleapis.com" in url:
            return httpx.Response(200, json={"data": [{"id": "models/gemini-3.8-flash"}]})
        if "api.openai.com" in url:
            return httpx.Response(200, json={"data": [{"id": "gpt-4.1"}]})
        return httpx.Response(200, json={"data": [{"id": "qwen2.5:14b"}]})

    client = httpx.Client(transport=httpx.MockTransport(_handler))

    # OpenRouter works even without OPENROUTER_API_KEY set
    res_or = list_ai_provider_models(store, "openrouter", http_client=client)
    assert res_or["ok"] is True and res_or["source"] == "live"
    assert [m["id"] for m in res_or["models"]] == ["openai/gpt-4.1", "anthropic/claude-sonnet-4"]

    res_groq = list_ai_provider_models(store, "groq", http_client=client)
    assert res_groq["ok"] is True and res_groq["models"][0]["id"] == "meta-llama/llama-4-scout-17b-16e-instruct"

    store.update_secrets({"ANTHROPIC_API_KEY": "ant_key", "GEMINI_API_KEY": "gem_key", "OPENAI_API_KEY": "oa_key"})
    res_ant = list_ai_provider_models(store, "anthropic", http_client=client)
    assert res_ant["ok"] is True and res_ant["models"][0]["label"] == "Claude Sonnet 4 (claude-sonnet-4-20250514)"

    res_gem = list_ai_provider_models(store, "gemini", http_client=client)
    assert res_gem["ok"] is True and res_gem["models"][0]["id"] == "gemini-3.8-flash"

    res_oa = list_ai_provider_models(store, "openai", http_client=client)
    assert res_oa["ok"] is True and res_oa["models"][0]["id"] == "gpt-4.1"

    res_cust = list_ai_provider_models(store, "custom", base_url_override="http://127.0.0.1:11434/v1", http_client=client)
    assert res_cust["ok"] is True and res_cust["models"][0]["id"] == "qwen2.5:14b"

    # Missing key returns curated fallback without crashing
    store.update_secrets({"GEMINI_API_KEY": None})
    res_miss = list_ai_provider_models(store, "gemini", http_client=client)
    assert res_miss["ok"] is False and res_miss["source"] == "fallback" and len(res_miss["models"]) >= 3

    # HTTP route /api/studio/ai-models delegates cleanly
    sup = StudioSupervisor(settings_store=store, runs_root=tmp_path / "runs")

    class _DummyCmdr:
        settings = None
        event_callback = None
        crew = None
        def bind(self, *a, **kw):
            pass

    monkeypatch.setattr(
        "horus.studio.supervisor.list_ai_provider_models",
        lambda _s, provider=None, base_url_override=None, api_key_override=None: {
            "ok": True,
            "provider": provider or "openrouter",
            "models": [{"id": f"unsaved:{api_key_override}" if api_key_override else "openai/gpt-4.1", "label": "GPT-4.1"}],
            "default_model": "openai/gpt-4.1",
            "source": "live",
            "error": None,
        },
    )
    app = create_app(_DummyCmdr(), token="tok-ai", studio=sup)

    async def _check():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
            r = await ac.get("/api/studio/ai-models?provider=openrouter", headers={"Authorization": "Bearer tok-ai"})
            assert r.status_code == 200
            assert r.json()["models"][0]["id"] == "openai/gpt-4.1"

            r_post = await ac.post(
                "/api/studio/ai-models",
                headers={"Authorization": "Bearer tok-ai"},
                json={"provider": "groq", "api_key": "gsk_unsaved"},
            )
            assert r_post.status_code == 200
            assert r_post.json()["models"][0]["id"] == "unsaved:gsk_unsaved"

    asyncio.run(_check())


def test_stale_base_url_isolated_and_live_settings_rebinds_commander(tmp_path: Path) -> None:
    import asyncio
    from horus.studio.settings import GROQ_BASE_URL, OPENROUTER_BASE_URL, GEMINI_OPENAI_BASE_URL
    from horus.studio.supervisor import StudioSupervisor

    store = StudioSettingsStore(tmp_path)
    store.update_secrets({"GROQ_API_KEY": "gsk_a", "OPENROUTER_API_KEY": "or_a", "GEMINI_API_KEY": "gem_a"})
    for prov, expected_url in (
        ("groq", GROQ_BASE_URL),
        ("openrouter", OPENROUTER_BASE_URL),
        ("gemini", GEMINI_OPENAI_BASE_URL),
    ):
        store.save_settings(StudioSettings(ai_provider=prov, base_url="http://127.0.0.1:11434/v1"))
        cfg = store.resolve_ai_config()
        assert cfg["base_url"] == expected_url

    rebound: list[tuple[str, str, str | None, str | None]] = []

    class _FakeCommander:
        def __init__(self, cs, api_key):
            self.settings = cs
            self.api_key = api_key

        async def rebind(self, url, tok, cs, *, api_key=None):
            rebound.append((cs.provider, cs.model, cs.base_url, api_key))
            self.settings = cs
            self.api_key = api_key

    store.save_settings(StudioSettings(ai_provider="gemini", model="gemini-3.8-flash"))
    cs0, key0, _ = store.commander_settings()
    cmdr = _FakeCommander(cs0, key0)
    sup = StudioSupervisor(settings_store=store, runs_root=tmp_path / "runs", commander=cmdr)
    sup._state.lifecycle = "running"
    sup._state.mcp_url = "http://127.0.0.1:8000/mcp"
    sup._active_mcp_token = "mcp-tok"

    async def _run():
        # Updating flight speed only must NOT trigger commander rebind
        sup.update_settings({"flight_speed_m_s": 1.8})
        await sup.apply_live_settings()
        assert len(rebound) == 0

        # Switching to Groq + model triggers live commander rebind immediately
        sup.update_settings({"ai_provider": "groq", "model": "qwen/qwen3-32b"})
        await sup.apply_live_settings()
        assert len(rebound) == 1
        assert rebound[0] == ("openai", "qwen/qwen3-32b", GROQ_BASE_URL, "gsk_a")

    asyncio.run(_run())


def test_legacy_robotics_settings_migrate_to_autonomy() -> None:
    migrated = StudioSettings.from_dict({
        "control_system": "gemini_robotics",
        "environment_mode": "outdoor",
        "robotics_grounding_provider": "moondream",
        "robotics_sam2_size": "tiny",
        "robotics_local_mode": "external",
        "robotics_local_model_dir": "qwen3.5-2b",
        "robotics_local_base_url": "http://127.0.0.1:11434/v1",
        "robotics_local_model": "qwen3.5:2b",
        "robotics_local_coord_format": "xyxy",
        "robotics_max_calls_per_skill": 12,
        "robotics_max_calls_per_mission": 40,
        "robotics_reanchor_cooldown_s": 8.0,
        "robotics_verify_interval_s": 5.0,
        "custom_system_prompt_robotics": "Follow carefully",
    })
    assert migrated.control_system == "autonomy"
    assert migrated.environment_mode == "outdoor"
    assert migrated.autonomy_grounding_provider == "moondream"
    assert migrated.autonomy_sam2_size == "sam2.1-hiera-tiny"
    assert migrated.autonomy_local_mode == "external"
    assert migrated.autonomy_local_model_dir == "qwen3.5-2b"
    assert migrated.autonomy_local_coord_format == "xyxy"
    assert migrated.autonomy_max_calls_per_skill == 12
    assert migrated.autonomy_max_calls_per_mission == 40
    assert migrated.autonomy_reanchor_cooldown_s == 8.0
    assert migrated.autonomy_verify_interval_s == 5.0
    assert migrated.custom_system_prompt_autonomy == "Follow carefully"


def test_manual_move_operator_release_never_triggers_take_off(tmp_path: Path) -> None:
    import asyncio
    from contextlib import asynccontextmanager
    from types import SimpleNamespace
    from horus.studio.supervisor import StudioSupervisor

    calls: list[tuple[str, dict]] = []

    class _FakeSession:
        async def call_tool(self, name: str, arguments: dict):
            calls.append((name, dict(arguments)))
            return SimpleNamespace(
                isError=False,
                content=[SimpleNamespace(type="text", text='{"released": "land"}')],
            )

    @asynccontextmanager
    async def _opener(_url: str, _token: str):
        yield _FakeSession()

    store = StudioSettingsStore(tmp_path)
    sup = StudioSupervisor(settings_store=store, runs_root=tmp_path / "runs", session_opener=_opener)
    sup._state.mcp_url = "http://127.0.0.1:8000/mcp"
    sup._active_mcp_token = "mcp-tok"

    out = asyncio.run(sup.manual_move("operator_release", {}))
    assert out == {"action": "operator_release", "result": {"released": "land"}}
    assert calls == [("operator_release", {})]


def test_manual_move_set_gimbal_lock_posts_board_settings_action(tmp_path: Path) -> None:
    import asyncio
    from types import SimpleNamespace
    from horus.studio.supervisor import StudioSupervisor

    posts: list[dict] = []

    class _FakeResponse:
        status_code = 200

        def json(self) -> dict:
            return {"status": "success", "gimbal_lock": True}

    class _FakeHttp:
        async def post(self, url, headers=None, json=None):  # noqa: A002 - mirrors httpx
            posts.append({"url": url, "headers": headers, "json": json})
            return _FakeResponse()

    store = StudioSettingsStore(tmp_path)
    sup = StudioSupervisor(settings_store=store, runs_root=tmp_path / "runs")
    sup._state.lifecycle = "running"
    sup._state.mcp_url = "http://127.0.0.1:8000/mcp"
    sup._active_mcp_token = "mcp-tok"
    sup._http_client = _FakeHttp()  # type: ignore[assignment]

    out = asyncio.run(sup.manual_move("set_gimbal_lock", {"enabled": True}))
    assert out == {
        "action": "set_gimbal_lock",
        "result": {"status": "success", "gimbal_lock": True},
    }
    assert len(posts) == 1
    assert posts[0]["url"].endswith("/horus/settings")
    assert posts[0]["headers"] == {"Authorization": "Bearer mcp-tok"}
    assert posts[0]["json"] == {"_action": "set_gimbal_lock", "enabled": True}
