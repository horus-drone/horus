"""Unit and API tests for Imaginare/Molmo3-4B-bnb-4bit integration."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
import pytest

from horus.autonomy.control_mode_manager import ControlModeManager
from horus.autonomy.grounding_service import Molmo3GroundingProvider
from horus.autonomy.local_models import setup_molmo3_model
from horus.autonomy.models import (
    MOLMO3_DEFAULT_REPO_ID,
    check_autonomy_readiness,
    check_molmo3_dependencies,
    molmo3_readiness,
    resolve_molmo3_model_path,
)
from horus.autonomy.molmo3_engine import LiveVideoBuffer, Molmo3Engine, recommend_runtime_config
from horus.studio.settings import StudioSettings, StudioSettingsStore


def _make_bgr(w: int = 320, h: int = 240) -> np.ndarray:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    cv2.rectangle(img, (80, 60), (200, 180), (40, 40, 220), -1)
    return img


def test_molmo3_model_path_and_setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HORUS_MOLMO3_MODEL", raising=False)
    models_dir = tmp_path / "models"
    resolved = resolve_molmo3_model_path(models_dir)
    assert resolved == (models_dir / "Molmo3-4B-bnb-4bit").resolve()

    calls: list[tuple[str, str]] = []

    def fake_snapshot(*, repo_id: str, local_dir: str) -> str:
        calls.append((repo_id, local_dir))
        p = Path(local_dir)
        p.mkdir(parents=True, exist_ok=True)
        (p / "config.json").write_text("{}", encoding="utf-8")
        (p / "model.safetensors").write_bytes(b"stub")
        (p / "processing_molmo3.py").write_text("# stub", encoding="utf-8")
        return local_dir

    first = setup_molmo3_model(models_root=models_dir, hf_snapshot_fn=fake_snapshot)
    assert first["repo_id"] == MOLMO3_DEFAULT_REPO_ID
    assert first["downloaded"] == ["Molmo3-4B-bnb-4bit"]
    assert len(calls) == 1

    # Second call skips when files are already present.
    second = setup_molmo3_model(models_root=models_dir, hf_snapshot_fn=fake_snapshot)
    assert second["skipped"] == ["Molmo3-4B-bnb-4bit"]
    assert len(calls) == 1

    r = molmo3_readiness(models_dir)
    assert r["weights_ready"] is True
    deps = check_molmo3_dependencies()
    assert "video_backend" in deps

    ar = check_autonomy_readiness(models_dir, grounding_provider="molmo3")
    assert any(item["id"] == "molmo3_weights" and item["ok"] for item in ar["items"])


def test_recommend_runtime_config_handles_cpu_and_low_vram(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("horus.autonomy.molmo3_engine.configure_accelerator", lambda: None)
    monkeypatch.setattr("horus.autonomy.molmo3_engine.select_device", lambda _req=None: "cpu")
    monkeypatch.setattr("horus.autonomy.molmo3_engine.device_type", lambda _dev: "cpu")

    cpu_cfg = recommend_runtime_config()
    assert cpu_cfg["device"] == "cpu"
    assert cpu_cfg["precision"] == "fp32"
    assert cpu_cfg["max_crops"] == 4
    assert cpu_cfg["vram_policy"] == "coexist"

    monkeypatch.setattr("horus.autonomy.molmo3_engine.select_device", lambda _req=None: "cuda:0")
    monkeypatch.setattr("horus.autonomy.molmo3_engine.device_type", lambda _dev: "cuda")
    monkeypatch.setattr("horus.autonomy.molmo3_engine.bf16_is_native", lambda _dev: False)
    monkeypatch.setattr(
        "horus.autonomy.molmo3_engine.memory_stats",
        lambda _dev=None: {"allocated_mb": 0.0, "reserved_mb": 0.0, "peak_mb": 0.0, "total_mb": 6144.0},
    )
    low_cfg = recommend_runtime_config()
    assert low_cfg["device"] == "cuda:0"
    assert low_cfg["max_crops"] == 4
    assert low_cfg["vram_policy"] == "offload"


def test_live_video_buffer_fps_and_duration_sampling() -> None:
    buf = LiveVideoBuffer(max_duration_s=20.0, ingest_fps=5.0, max_stored_frames=100, max_edge_px=320)
    bgr = _make_bgr(640, 480)
    t0 = 100.0
    stored = 0
    for i in range(40):
        # Push at 10 Hz -> buffer throttles to ~5 Hz.
        if buf.push_frame(i + 1, t0 + i * 0.1, bgr):
            stored += 1
    assert 18 <= stored <= 21

    clip_1fps = buf.sample_clip(fps=1.0, duration_s=3.5, max_frames=8)
    assert clip_1fps["frames"].ndim == 4
    assert clip_1fps["frames"].shape[1:] == (240, 320, 3)  # resized from 640x480 to max_edge 320
    assert 3 <= clip_1fps["frame_count"] <= 5
    assert clip_1fps["timestamps"][0] == 0.0
    assert clip_1fps["requested_fps"] == 1.0

    clip_2fps = buf.sample_clip(fps=2.0, duration_s=3.5, max_frames=12)
    assert clip_2fps["frame_count"] >= clip_1fps["frame_count"]


class _FakeBatch(dict):
    def to(self, _device: str) -> "_FakeBatch":
        return self


class _FakeMolmo3Processor:
    def __init__(self) -> None:
        self.max_crops = 4
        self.max_fps = 2.0
        self.max_frames = 128

    def apply_chat_template(self, messages, images=None, videos=None, tokenize=True, return_tensors="pt"):
        del messages, images, videos, tokenize, return_tensors
        return _FakeBatch({"input_ids": np.zeros((1, 4), dtype=np.int64)})

    def rle_to_mask(self, rle: dict[str, Any]) -> np.ndarray:
        h, w = rle["size"]
        mask = np.zeros((h, w), dtype=bool)
        mask[20:80, 30:100] = True
        return mask

    def decode(self, ids, grounding, images=None, video=None, intrinsics=None):
        del ids, grounding, intrinsics
        if video is not None:
            return {
                "text": "Tracked the object.",
                "multi_modal": [
                    {
                        "grounding_id": 1,
                        "type": "video_tracks",
                        "label": "car",
                        "confidence": 0.91,
                        "coordinates": [
                            {"mm_ix": 0, "object_id": 0, "time": 0.0, "x": 80.0, "y": 120.0},
                            {"mm_ix": 0, "object_id": 0, "time": 1.0, "x": 160.0, "y": 120.0},
                        ],
                    }
                ],
            }
        return {
            "text": "Pointed and segmented the red crate.",
            "multi_modal": [
                {
                    "grounding_id": 1,
                    "type": "points_3d",
                    "label": "red crate",
                    "confidence": 0.94,
                    "coordinates": [{"mm_ix": 0, "x": 160.0, "y": 120.0, "depth": 3.45}],
                },
                {
                    "grounding_id": 2,
                    "type": "segmentation",
                    "label": "red crate",
                    "confidence": 0.92,
                    "masks": [{"size": [240, 320], "counts": "stub"}],
                },
                {
                    "grounding_id": 3,
                    "type": "camera_intrinsics",
                    "label": None,
                    "coordinates": [{"mm_ix": 0, "hfov": 95.0, "vfov": 72.0}],
                },
            ],
        }


class _FakeMolmo3Model:
    def generate(self, **kwargs):
        del kwargs
        return SimpleNamespace(sequences=np.zeros((1, 8), dtype=np.int64), grounding=["fake_grounding"])


def test_molmo3_engine_decodes_all_grounding_types_and_provider() -> None:
    engine = Molmo3Engine(device="cpu", precision="fp32")
    engine._processor = _FakeMolmo3Processor()
    engine._model = _FakeMolmo3Model()
    engine._loaded_from = "stub"

    bgr = _make_bgr(320, 240)
    img_res = engine.query_image(bgr, "Point and segment the red crate.")
    assert img_res["ok"] is True
    assert img_res["mode"] == "image"
    types = [e["type"] for e in img_res["elements"]]
    assert types == ["points_3d", "segmentation", "camera_intrinsics"]
    pt = img_res["elements"][0]["coordinates"][0]
    assert pt["x_norm"] == 0.5 and pt["y_norm"] == 0.5 and pt["depth"] == 3.45
    seg_mask = img_res["elements"][1]["masks"][0]
    assert seg_mask["pixel_count"] == 60 * 70
    assert seg_mask["overlay_data_url"].startswith("data:image/png;base64,")

    buf = LiveVideoBuffer()
    buf.push_frame(1, 1.0, bgr)
    buf.push_frame(2, 2.0, bgr)
    clip = buf.sample_clip(fps=1.0, duration_s=5.0, max_frames=4)
    vid_res = engine.query_video(clip, "Track the car.", fps=1.0, max_frames=4)
    assert vid_res["ok"] is True
    assert vid_res["mode"] == "video"
    assert vid_res["elements"][0]["type"] == "video_tracks"
    assert len(vid_res["elements"][0]["coordinates"]) == 2

    provider = Molmo3GroundingProvider(engine)
    ok, jpeg_buf = cv2.imencode(".jpg", bgr)
    assert ok
    loc = provider.locate_target(jpeg_buf.tobytes(), "red crate")
    assert loc.found is True
    assert loc.provider == "molmo3"
    assert loc.bbox_norm is not None
    assert loc.point_norm is not None


def test_control_mode_manager_molmo3_query_and_offload_hooks() -> None:
    events: list[str] = []

    class _StubPerception:
        def __init__(self) -> None:
            self.cb = None
            self.mode = "active"

        def set_raw_frame_callback(self, cb) -> None:
            self.cb = cb

        def set_mode(self, mode: str) -> None:
            self.mode = mode

        def get_frame(self, _fid=None):
            return SimpleNamespace(frame_id=7, image=_make_bgr(320, 240))

    class _StubVision:
        def __init__(self) -> None:
            self.suspended = False

        def suspend_gpu_models(self):
            self.suspended = True
            events.append("suspend")

        def resume_gpu_models(self):
            self.suspended = False
            events.append("resume")

        def unload(self):
            return {"vram_before_mb": 0.0, "vram_after_mb": 0.0}

        def stats(self):
            return {}

    perc = _StubPerception()
    mgr = ControlModeManager(SimpleNamespace(), perception=perc, initial_mode="classic", initial_grounding_provider="molmo3")
    try:
        assert mgr.grounding_provider_name == "molmo3"
        assert perc.cb is not None
        # Push live frames in classic mode into the rolling video buffer.
        perc.cb(1, 10.0, _make_bgr())
        perc.cb(2, 11.0, _make_bgr())
        perc.cb(3, 12.0, _make_bgr())

        mgr._molmo3._processor = _FakeMolmo3Processor()
        mgr._molmo3._model = _FakeMolmo3Model()
        mgr._molmo3._loaded_from = "stub"

        img_out = mgr.molmo3_query({"mode": "image", "prompt": "Point to red crate"})
        assert img_out["ok"] is True and img_out["mode"] == "image"

        vid_out = mgr.molmo3_query({"mode": "video", "prompt": "Track car", "fps": 1.0, "duration_s": 5.0, "max_frames": 4})
        assert vid_out["ok"] is True and vid_out["mode"] == "video"
        assert vid_out["video_buffer"]["buffered_frames"] == 3

        # Verify cooperative offload hooks call VisionEngine suspend/resume.
        stub_vis = _StubVision()
        mgr._vision = stub_vis
        mgr._control_system = "autonomy"
        mgr._on_molmo3_before_load("offload")
        mgr._on_molmo3_after_unload("offload")
        assert events == ["suspend", "resume"]
    finally:
        mgr.close()


def test_studio_settings_molmo3_roundtrip(tmp_path: Path) -> None:
    store = StudioSettingsStore(tmp_path)
    st = StudioSettings.from_dict({
        "autonomy_grounding_provider": "molmo3",
        "molmo3_max_crops": 8,
        "molmo3_vram_policy": "offload",
        "molmo3_video_fps": 1.5,
        "molmo3_video_duration_s": 10.0,
        "molmo3_video_max_frames": 12,
    })
    store.save_settings(st)
    reloaded = store.load_settings()
    assert reloaded.autonomy_grounding_provider == "molmo3"
    assert reloaded.molmo3_max_crops == 8
    assert reloaded.molmo3_vram_policy == "offload"
    assert reloaded.molmo3_video_fps == 1.5
    assert reloaded.molmo3_video_duration_s == 10.0
    assert reloaded.molmo3_video_max_frames == 12


def test_horus_molmo3_asgi_endpoint() -> None:
    from horus.mcp_server.server import BearerTokenASGI

    seen: list[dict[str, Any]] = []

    def handler(payload: dict[str, Any]) -> dict[str, Any]:
        seen.append(payload)
        if payload.get("_action") == "molmo3_status":
            return {"loaded": False, "video_buffer": {"buffered_frames": 2}}
        if payload.get("_action") == "molmo3_query":
            return {"ok": True, "mode": payload.get("mode"), "text": "ok", "elements": []}
        return {"ok": True}

    async def noop_app(scope, receive, send):
        del scope, receive, send

    asgi = BearerTokenASGI(noop_app, {"main": "tok"}, settings_handler=handler)

    async def _call(method: str, path: str, body: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
        sent: list[dict[str, Any]] = []
        raw_body = json.dumps(body).encode("utf-8") if body is not None else b""

        async def receive():
            nonlocal raw_body
            chunk, raw_body = raw_body, b""
            return {"type": "http.request", "body": chunk, "more_body": False}

        async def send(msg):
            sent.append(msg)

        scope = {
            "type": "http",
            "method": method,
            "path": path,
            "headers": [(b"authorization", b"Bearer tok")],
        }
        await asgi(scope, receive, send)
        status = sent[0]["status"]
        data = json.loads(sent[1]["body"].decode("utf-8"))
        return status, data

    st_code, st_data = asyncio.run(_call("GET", "/horus/molmo3"))
    assert st_code == 200 and st_data["video_buffer"]["buffered_frames"] == 2

    q_code, q_data = asyncio.run(_call("POST", "/horus/molmo3", {"mode": "video", "prompt": "Describe", "fps": 1.0}))
    assert q_code == 200 and q_data["mode"] == "video"
    assert seen[-1]["_action"] == "molmo3_query"


def test_molmo3_normalize_negative_depth_and_bbox3d_and_depth_enrichment() -> None:
    from horus.autonomy.molmo3_engine import _normalize_decoded_elements

    decoded = {
        "text": "Found man in red and person.",
        "multi_modal": [
            {
                "grounding_id": 1,
                "type": "points_3d",
                "label": "man in red",
                "confidence": 0.95,
                "coordinates": [{"mm_ix": 0, "x": 320.0, "y": 240.0, "depth": -1.0}],
            },
            {
                "grounding_id": 2,
                "type": "bounding_boxes_3d",
                "label": "person",
                "confidence": 0.88,
                "coordinates": [
                    {
                        "mm_ix": 0,
                        "center": [0.1, 0.2, 8.5],
                        "size": [0.8, 1.7, 0.6],
                        "orientation": [0.0, 0.0, 0.0, 1.0],
                        "center_2d_norm": [0.42, 0.61],
                    }
                ],
            },
        ],
    }
    norm = _normalize_decoded_elements(decoded, processor=None, width=640, height=480)
    assert norm[0]["coordinates"][0]["depth"] is None
    assert norm[1]["coordinates"][0]["x_norm"] == pytest.approx(0.42, abs=1e-4)
    assert norm[1]["coordinates"][0]["y_norm"] == pytest.approx(0.61, abs=1e-4)

    depth_map = np.full((480, 640), 7.25, dtype=np.float32)
    fake_snap = SimpleNamespace(depth_map_m=depth_map, bgr_frame=_make_bgr(640, 480), frame_id=12)

    class _FakeVision:
        def latest_snapshot(self):
            return fake_snap

    mgr = ControlModeManager.__new__(ControlModeManager)
    mgr._vision = _FakeVision()
    res = {"elements": norm}
    mgr._enrich_molmo3_depths(res)
    assert res["elements"][0]["coordinates"][0]["depth"] == pytest.approx(7.25, abs=0.05)
    assert res["elements"][0]["coordinates"][0]["depth_source"] == "depth_anything_v2"


def test_molmo3_default_fps_2_and_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from horus.config import CommanderSettings

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("HORUS_STUDIO_SETTINGS", raising=False)
    assert CommanderSettings().molmo3_video_fps == 2.0
    assert StudioSettings().molmo3_video_fps == 2.0

    buf = LiveVideoBuffer()
    for idx in range(10):
        buf.push_frame(idx, float(idx) * 0.25, _make_bgr(160, 120))
    clip = buf.sample_clip()
    assert clip["requested_fps"] == pytest.approx(2.0, abs=1e-6)
    assert clip["effective_fps"] == pytest.approx(2.0, abs=0.35)

    store = StudioSettingsStore(tmp_path)
    st = StudioSettings.from_dict({
        "ai_provider": "molmo3",
        "molmo3_vision_mode": "video",
        "molmo3_video_fps": 2.0,
        "molmo3_max_crops": 4,
    })
    store.save_settings(st)
    resolved = store.resolve_ai_config()
    assert resolved["provider"] == "molmo3"
    assert resolved["effective_provider"] == "molmo3"
    assert isinstance(resolved["configured"], bool)
    assert resolved["api_key"] is None
    cmd_cfg, api_key, _info = store.commander_settings()
    assert api_key is None
    assert cmd_cfg.provider == "molmo3"
    assert cmd_cfg.molmo3_vision_mode == "video"
    assert cmd_cfg.molmo3_video_fps == 2.0
    assert cmd_cfg.molmo3_max_crops == 4


def test_molmo3_engine_chat_turn_and_manager_chat() -> None:
    engine = Molmo3Engine(device="cpu", precision="fp32")
    captured: dict[str, Any] = {}

    class _FakeProc:
        def apply_chat_template(self, messages, images=None, videos=None, tokenize=True, return_tensors="pt"):
            del images, videos, tokenize, return_tensors
            captured["messages"] = messages
            return _FakeBatch({"input_ids": np.zeros((1, 4), dtype=np.int64)})

        def decode(self, gen_ids, grounding_out, images=None, video=None):
            del gen_ids, grounding_out, images, video
            return {
                "text": '<points id="1">target</points>\n<tool_call>\n{"name": "lock_target", "arguments": {"point": [0.5, 0.4]}}\n</tool_call>',
                "multi_modal": [
                    {
                        "grounding_id": 1,
                        "type": "points",
                        "label": "target",
                        "confidence": 0.92,
                        "coordinates": [{"mm_ix": 0, "x": 160.0, "y": 120.0}],
                    }
                ],
            }

    engine._processor = _FakeProc()
    engine._model = _FakeMolmo3Model()
    engine._loaded_from = "stub"

    res = engine.chat_turn(
        [
            {"role": "assistant", "content": "prior assistant note"},
            {"role": "user", "content": "Take off and find target"},
            {"role": "user", "content": "Focus near path"},
        ],
        system_prompt="You are HORUS pilot.",
        images=[_make_bgr(320, 240)],
        frame_id=55,
    )
    roles = [m["role"] for m in captured["messages"]]
    assert roles == ["user", "assistant", "user"]
    assert "You are HORUS pilot." in captured["messages"][0]["content"]
    assert "Take off and find target" in captured["messages"][-1]["content"][-1]["text"]
    assert "Focus near path" in captured["messages"][-1]["content"][-1]["text"]
    assert captured["messages"][-1]["content"][0]["type"] == "image"
    assert res["frame_id"] == 55
    assert res["elements"][0]["type"] == "points"

    class _FakeBuffer:
        def stats(self):
            return {"buffered_frames": 3, "fps_estimate": 2.0}

        def sample_clip(self, **kwargs):
            return {
                "frames": [_make_bgr(320, 240), _make_bgr(320, 240)],
                "timestamps": [0.0, 0.5],
                "frame_ids": [10, 11],
                "duration_s": 0.5,
                "effective_fps": 2.0,
                "width": 320,
                "height": 240,
            }

    mgr = ControlModeManager.__new__(ControlModeManager)
    mgr._molmo3 = SimpleNamespace(
        configure=lambda **kw: None,
        chat_turn=lambda msgs, **kw: {
            "text": "ok",
            "mode": "video",
            "elements": [],
            "frame_id": kw.get("frame_id"),
            "width": 320,
            "height": 240,
        },
    )
    mgr._video_buffer = _FakeBuffer()
    mgr._vision = None
    out = mgr.molmo3_chat({"messages": [{"role": "user", "content": "Follow person"}], "vision_mode": "video"})
    assert out["frame_id"] == 11
    assert out["video_buffer"]["buffered_frames"] == 3


def test_molmo3_tool_call_parser_and_commander_backend() -> None:
    from mcp.types import CallToolResult, TextContent

    from horus.commander.backends import Molmo3CommanderBackend, _parse_molmo3_tool_calls
    from horus.config import CommanderSettings

    raw_emoji = 'Yes, I can control the drone. Here is my action:\n\n✈️\n{"name": "take_off", "arguments": {"altitude_m": 2}}\n✈️'
    cleaned, calls = _parse_molmo3_tool_calls(raw_emoji, allowed_names={"take_off", "lock_target"})
    assert calls == [("take_off", {"altitude_m": 2})]
    assert "{" not in cleaned

    _, filtered = _parse_molmo3_tool_calls('{"name": "unknown_tool", "arguments": {}}', allowed_names={"take_off"})
    assert filtered == []

    _, xml_calls = _parse_molmo3_tool_calls(
        'Going in.\n<tool_call>\n{"name": "lock_target", "arguments": {"point": [0.56, 0.53], "frame_id": 12}}\n</tool_call>'
    )
    assert xml_calls == [("lock_target", {"point": [0.56, 0.53], "frame_id": 12})]

    executed: list[tuple[str, dict[str, Any]]] = []

    class _FakeSession:
        async def call_tool(self, name: str, arguments: dict[str, Any]):
            executed.append((name, dict(arguments)))
            return CallToolResult(content=[TextContent(type="text", text=f"{name} ok")])

    fake_tools = [
        SimpleNamespace(name="take_off", description="Take off to altitude", inputSchema={"properties": {"altitude_m": {"type": "number"}}, "required": []}),
        SimpleNamespace(name="lock_target", description="Lock DAM4SAM target", inputSchema={"properties": {"point": {"type": "array"}, "frame_id": {"type": "integer"}}, "required": ["point"]}),
    ]
    backend = Molmo3CommanderBackend(
        settings=CommanderSettings(provider="molmo3"),
        server_url="http://127.0.0.1:8765/mcp",
        bearer_token="tok",
        session=_FakeSession(),
        mcp_tools=fake_tools,
        system_prompt="Fly safely.",
    )

    replies = iter([
        {
            "text": 'Taking off.\n<tool_call>\n{"name": "take_off", "arguments": {"altitude_m": 2.0}}\n</tool_call>',
            "mode": "video",
            "frame_id": 42,
            "width": 640,
            "height": 480,
            "elements": [{"grounding_id": 1, "type": "points", "label": "person", "coordinates": [{"x_norm": 0.5, "y_norm": 0.4}]}],
        },
        {
            "text": "Airborne at 2m and watching the person.",
            "mode": "video",
            "frame_id": 43,
            "width": 640,
            "height": 480,
            "elements": [],
        },
    ])

    async def _fake_post(messages, *, images_base64=None):
        return next(replies)

    backend._post_molmo3_chat = _fake_post  # type: ignore[method-assign]

    async def _run():
        final = await backend.send("Start mission and inspect the area")
        await backend.close()
        events = [rec async for rec in backend.stream_records()]
        return final, events

    final_text, events = asyncio.run(_run())
    assert final_text == "Airborne at 2m and watching the person."
    assert executed == [("take_off", {"altitude_m": 2.0, "wait": True})]
    kinds = [e["kind"] for e in events]
    assert "molmo3_grounding" in kinds
    assert "tool_use" in kinds
    assert "tool_result" in kinds
    assert kinds[-1] == "final_result"


def test_molmo3_fly_to_target_and_measure_distance_and_func_parser() -> None:
    from mcp.types import CallToolResult, TextContent

    from horus.commander.backends import Molmo3CommanderBackend, _parse_molmo3_tool_calls
    from horus.config import CommanderSettings

    # Python-style calls with real args parse cleanly; `?` signature echoes are rejected.
    _, py_calls = _parse_molmo3_tool_calls(
        'move(forward_m=3.5, right_m=0)', allowed_names={"move", "goto"}
    )
    assert py_calls == [("move", {"forward_m": 3.5, "right_m": 0})]
    _, bad_echo = _parse_molmo3_tool_calls(
        "goto(pose?, heading_deg?, north_m?)", allowed_names={"move", "goto"}
    )
    assert bad_echo == []

    executed: list[tuple[str, dict[str, Any]]] = []

    class _FakeSession:
        async def call_tool(self, name: str, arguments: dict[str, Any]):
            executed.append((name, dict(arguments)))
            if name == "get_state":
                return CallToolResult(
                    content=[TextContent(type="text", text=json.dumps({"vehicle": {"pose": {"up_m": 0.1}, "heading_deg": 0.0}}))]
                )
            return CallToolResult(content=[TextContent(type="text", text=f"{name} ok")])

    fake_tools = [
        SimpleNamespace(name=n, description=n, inputSchema={"properties": {}})
        for n in ("get_state", "take_off", "turn", "move", "land")
    ]
    backend = Molmo3CommanderBackend(
        settings=CommanderSettings(provider="molmo3"),
        server_url="http://127.0.0.1:8765/mcp",
        bearer_token="tok",
        session=_FakeSession(),
        mcp_tools=fake_tools,
        system_prompt="Ignored huge cloud prompt",
    )

    async def _fake_grounding(prompt: str, *, mode: str = "image"):
        if prompt.startswith("Point to"):
            return {
                "ok": True,
                "mode": "image",
                "frame_id": 98,
                "width": 640,
                "height": 480,
                "elements": [
                    {
                        "grounding_id": 1,
                        "type": "points",
                        "label": "person wearing yellow",
                        "confidence": 0.91,
                        "coordinates": [{"x_norm": 0.32, "y_norm": 0.51}],
                    }
                ],
            }
        return {
            "ok": True,
            "mode": "image",
            "frame_id": 99,
            "width": 640,
            "height": 480,
            "elements": [
                {
                    "grounding_id": 1,
                    "type": "bounding_boxes_3d",
                    "label": "person wearing yellow",
                    "confidence": 0.96,
                    "coordinates": [{"center": [1.5, 0.2, 8.0], "x_norm": 0.62, "y_norm": 0.52}],
                },
                {
                    "grounding_id": 2,
                    "type": "camera_intrinsics",
                    "coordinates": [{"hfov": 90.0, "vfov": 70.0}],
                },
            ],
        }

    async def _fake_chat(messages, *, images_base64=None):
        assert all("<|POINT_PATCH|>" not in m["content"] for m in messages)
        return {"text": "I see a dirt path with trees and two people.", "elements": []}

    backend._post_molmo3_chat = _fake_chat  # type: ignore[method-assign]
    backend._post_molmo3_grounding = _fake_grounding  # type: ignore[method-assign]

    async def _run():
        r0 = await backend.send("[operator] find the person wearing yellow")
        r1 = await backend.send("[operator] measure the distane of him")
        r2 = await backend.send("[operator] fly to him")
        r3 = await backend.send("[operator] take off")
        r4 = await backend.send("[operator] what do you see")
        await backend.close()
        return r0, r1, r2, r3, r4

    r0, r1, r2, r3, r4 = asyncio.run(_run())
    assert "0.32, 0.51" in r0
    assert "person wearing yellow" in r1 and "8.14m" in r1
    assert "person wearing yellow" in r2 and "took off to 2.0m" in r2
    assert "turned +10.6°" in r2
    assert "flew forward 5.1m" in r2
    assert "take_off" in r3
    assert "dirt path" in r4
    flight_calls = [(n, a) for n, a in executed if n != "get_state"]
    assert flight_calls[0] == ("take_off", {"altitude_m": 2.0, "wait": True})
    assert flight_calls[1] == ("turn", {"by_deg": 10.6, "wait": True})
    assert flight_calls[2] == ("move", {"forward_m": 5.14, "right_m": 0.0, "up_m": 0.0, "wait": True})
    assert flight_calls[3] == ("take_off", {"altitude_m": 2.0, "wait": True})


def test_molmo3_grounding_connection_endpoint_accepted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from horus.autonomy.key_manager import test_grounding_connection
    from horus.commander.server import CommanderASGI

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HORUS_MOLMO3_MODEL", str(tmp_path / "missing-molmo3"))
    res = test_grounding_connection("molmo3")
    assert res["provider"] == "molmo3"
    assert res["ok"] is False  # explicit missing HORUS_MOLMO3_MODEL dir

    called: list[str] = []

    class _FakeStudio:
        async def test_grounding_key(self, provider: str, override: str | None = None, **kwargs):
            called.append(provider)
            return {"ok": True, "provider": provider, "message": "Molmo3 ready."}

    asgi = CommanderASGI(commander=SimpleNamespace(event_callback=None), token="tok", history_size=10, display=None, studio=_FakeStudio())
    sent: list[tuple[int, dict[str, Any]]] = []

    async def _fake_receive():
        return {"type": "http.request", "body": b'{"provider": "molmo3"}', "more_body": False}

    async def _fake_send(msg):
        if msg["type"] == "http.response.start":
            sent.append((msg["status"], {}))
        elif msg["type"] == "http.response.body":
            sent[-1] = (sent[-1][0], json.loads(msg["body"].decode("utf-8")))

    asyncio.run(asgi._studio_test_grounding_key({"method": "POST"}, _fake_receive, _fake_send))

    assert called == ["molmo3"]
    assert sent[0][0] == 200
    assert sent[0][1]["ok"] is True
    assert sent[0][1]["provider"] == "molmo3"

