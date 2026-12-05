from __future__ import annotations

import base64
import json
from types import SimpleNamespace

import cv2
import httpx
import numpy as np

from horus.autonomy.grounding_service import (
    GeminiRoboticsGroundingProvider,
    MoondreamCloudGroundingProvider,
    resize_and_encode_jpeg,
)


def _make_jpeg(w: int = 1600, h: int = 900, *, rect_color=(0, 0, 255)) -> bytes:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    cv2.rectangle(img, (100, 100), (400, 500), rect_color, -1)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def test_moondream_detect_point_fallback_query_and_guard_retry() -> None:
    calls: list[tuple[str, dict]] = []
    sleeps: list[float] = []
    clock_val = [100.0]

    def _clock() -> float:
        return clock_val[0]

    def _sleep(sec: float) -> None:
        sleeps.append(sec)
        clock_val[0] += sec

    # Scenario: /detect succeeds after one 503 retry, second /detect on different frame returns empty -> /point fallback,
    # and /query verifies spatial_refs on full frame then falls back on 422 to padded crop.
    responses = [
        (503, {"error": "overloaded"}),
        (200, {
            "request_id": "req_detect_1",
            "metrics": {"input_tokens": 420, "output_tokens": 12, "ttft_ms": 95},
            "objects": [{"x_min": 0.20, "y_min": 0.15, "x_max": 0.45, "y_max": 0.65, "confidence": 0.91}],
        }),
        (200, {"objects": []}),
        (200, {"request_id": "req_point_2", "points": [{"x": 0.60, "y": 0.40}]}),
        (422, {"error": "spatial_refs not supported on this checkpoint"}),
        (200, {
            "request_id": "req_verify_3",
            "metrics": {"input_tokens": 210, "output_tokens": 2, "decode_time_ms": 18},
            "answer": "YES",
        }),
    ]

    events: list[tuple[str, str, dict]] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        assert req.headers.get("X-Moondream-Auth") == "md_dummy_secret_key"
        body = json.loads(req.content.decode("utf-8"))
        calls.append((req.url.path, body))
        code, payload = responses.pop(0)
        return httpx.Response(code, json=payload)

    provider = MoondreamCloudGroundingProvider(
        api_key="md_dummy_secret_key",
        model="moondream3.1-9B-A2B/ft_abc123@400",
        min_interval_s=1.0,
        retry_backoff_s=1.5,
        http_client=httpx.Client(transport=httpx.MockTransport(_handler)),
        sleep_fn=_sleep,
        clock_fn=_clock,
        event_callback=lambda k, s, d: events.append((k, s, d)),
    )

    # 1. Detect (resized <= 756px, 503 -> 1 retry, explicit settings + metrics parsed)
    r1 = provider.locate_target(_make_jpeg(1920, 1080), "person in red jacket")
    assert r1.found is True
    assert r1.used_point_fallback is False
    assert r1.bbox_norm == (0.20, 0.15, 0.45, 0.65)
    assert r1.request_id == "req_detect_1"
    assert r1.metrics == {"input_tokens": 420, "output_tokens": 12, "ttft_ms": 95}
    assert sleeps == [1.5]
    assert calls[0][1]["model"] == "moondream3.1-9B-A2B/ft_abc123@400"
    assert calls[0][1]["settings"] == {"max_objects": 5, "temperature": 0.0}
    assert any(ev[2].get("request_id") == "req_detect_1" for ev in events)

    # Check image in request was resized to <= 756px longest edge
    b64_part = calls[0][1]["image_url"].split(",", 1)[1]
    decoded = cv2.imdecode(np.frombuffer(base64.b64decode(b64_part), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert max(decoded.shape[:2]) <= 756

    # 2. Frame dedupe within 3.0s for identical frame + description costs 0 API calls
    before_count = len(calls)
    r_dup = provider.locate_target(_make_jpeg(1920, 1080), "person in red jacket")
    assert r_dup.cached is True
    assert len(calls) == before_count

    # 3. Different frame triggers /detect -> empty -> /point fallback synthetic 14% box
    clock_val[0] += 0.2
    r2 = provider.locate_target(_make_jpeg(1280, 720, rect_color=(255, 255, 0)), "yellow backpack")
    assert r2.found is True
    assert r2.used_point_fallback is True
    assert r2.point_norm == (0.60, 0.40)
    assert r2.bbox_norm is not None
    assert abs((r2.bbox_norm[2] - r2.bbox_norm[0]) - 0.14) < 0.01
    pt_call = [b for path, b in calls if path.endswith("/point")][0]
    assert pt_call["settings"] == {"temperature": 0.0}

    # 4. /query verification sends spatial_refs + reasoning=False on full frame, falls back to crop on 422
    clock_val[0] += 2.0
    vr = provider.verify_target(
        _make_jpeg(320, 240),
        "person in red jacket",
        full_frame_jpeg_bytes=_make_jpeg(1280, 720),
        bbox_norm=(0.20, 0.15, 0.45, 0.65),
    )
    assert vr.match is True
    assert vr.request_id == "req_verify_3"
    query_calls = [b for path, b in calls if path.endswith("/query")]
    assert len(query_calls) == 2
    assert query_calls[0]["spatial_refs"] == [[0.2, 0.15, 0.45, 0.65]]
    assert query_calls[0]["reasoning"] is False
    assert query_calls[0]["settings"] == {"temperature": 0.0, "max_tokens": 24}
    assert "spatial_refs" not in query_calls[1]


def test_cloud_guard_no_retry_on_401_and_caps() -> None:
    http_calls = 0

    def _handler(_req: httpx.Request) -> httpx.Response:
        nonlocal http_calls
        http_calls += 1
        return httpx.Response(401, text="invalid key")

    provider = MoondreamCloudGroundingProvider(
        api_key="md_bad_key_value",
        min_interval_s=0.0,
        http_client=httpx.Client(transport=httpx.MockTransport(_handler)),
    )
    res = provider.locate_target(_make_jpeg(640, 480), "person")
    assert res.found is False
    assert res.error_kind == "invalid_key"
    assert http_calls == 1  # never retries 401/403/404/400

    # Test per-skill & per-mission caps on OK responses
    ok_provider = MoondreamCloudGroundingProvider(
        api_key="md_good_key_value",
        min_interval_s=0.0,
        max_calls_per_skill=2,
        max_calls_per_mission=3,
        http_client=httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={"objects": []}))),
    )
    ok_provider.locate_target(_make_jpeg(640, 480), "a", allow_point_fallback=False)
    ok_provider.locate_target(_make_jpeg(640, 480), "b", allow_point_fallback=False)
    capped_skill = ok_provider.locate_target(_make_jpeg(640, 480), "c", allow_point_fallback=False)
    assert capped_skill.error_kind == "quota"

    ok_provider.begin_skill()
    ok_provider.locate_target(_make_jpeg(640, 480), "d", allow_point_fallback=False)
    capped_mission = ok_provider.locate_target(_make_jpeg(640, 480), "e", allow_point_fallback=False)
    assert capped_mission.error_kind == "quota"


def test_gemini_direct_locate_verify_and_403_classification() -> None:
    calls: list[dict] = []

    class _FakeClient:
        class interactions:
            @staticmethod
            def create(**kwargs):
                calls.append(kwargs)
                if "Verify whether" in kwargs["input"][0]["text"]:
                    return SimpleNamespace(outputs=[SimpleNamespace(text='{"match": false, "confidence": 0.9, "reason": "wrong shirt"}')])
                return SimpleNamespace(
                    outputs=[
                        SimpleNamespace(
                            text=json.dumps({
                                "found": True,
                                "box_2d": [200, 300, 800, 600],
                                "point": [500, 450],
                                "confidence": 0.93,
                                "reason": "Person found directly",
                            })
                        )
                    ]
                )

    provider = GeminiRoboticsGroundingProvider(
        api_key="AIzaDummyOfflineTestKey",
        client=_FakeClient(),
        min_interval_s=0.0,
    )
    loc = provider.locate_target(_make_jpeg(1600, 900), "person in blue hoodie")
    assert loc.found is True
    assert loc.bbox_norm == (0.3, 0.2, 0.6, 0.8)  # [ymin,xmin,ymax,xmax]/1000 -> (x1,y1,x2,y2)
    assert loc.point_norm == (0.45, 0.5)
    assert calls[0]["api_version"] == "v1beta"

    img_block = [b for b in calls[0]["input"] if b.get("type") == "image"][0]
    decoded = cv2.imdecode(np.frombuffer(base64.b64decode(img_block["data"]), dtype=np.uint8), cv2.IMREAD_COLOR)
    assert max(decoded.shape[:2]) <= 768

    vr = provider.verify_target(_make_jpeg(320, 240), "person in blue hoodie")
    assert vr.match is False

    # 403 -> restricted_key without retry
    class _Err403(Exception):
        status_code = 403

    class _Client403:
        class interactions:
            @staticmethod
            def create(**kwargs):
                raise _Err403("403 PERMISSION_DENIED")

    p403 = GeminiRoboticsGroundingProvider(api_key="AIzaOldKey", client=_Client403(), min_interval_s=0.0)
    r403 = p403.locate_target(_make_jpeg(320, 240), "person")
    assert r403.error_kind == "restricted_key"


def test_resize_and_encode_jpeg_respects_bounds() -> None:
    out = resize_and_encode_jpeg(_make_jpeg(1280, 960), max_side_px=756, quality=80)
    decoded = cv2.imdecode(np.frombuffer(out, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert max(decoded.shape[:2]) <= 756
