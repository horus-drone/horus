from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pytest

from horus.autonomy.dam4sam_tracker import (
    Dam4SamMemoryManager,
    Dam4SamStepResult,
    compute_multimask_divergence,
)
from horus.autonomy.models import check_autonomy_readiness
from horus.autonomy.vision_engine import (
    TrackedTarget,
    VisionEngine,
    build_compass_panorama,
    compute_advisory_corridor_depth,
    compute_vfov_deg,
    draw_coord_grid,
    estimate_clearance_m,
    pixel_offset_to_angles_deg,
    relocalize_target_template,
    render_hud_frame,
    render_hud_jpeg,
    sample_mask_depth,
    wrap_angle_deg,
)


def _synthetic_scene(cx: int, cy: int, radius: int = 24, color=(30, 50, 220)) -> np.ndarray:
    img = np.full((240, 320, 3), 42, dtype=np.uint8)
    for x in range(0, 320, 32):
        cv2.line(img, (x, 0), (x, 240), (55, 60, 65), 1)
    for y in range(0, 240, 32):
        cv2.line(img, (0, y), (320, y), (55, 60, 65), 1)
    cv2.rectangle(img, (cx - radius, cy - radius), (cx + radius, cy + radius), color, -1)
    return img


def test_pinned_agent_frame_survives_live_ring_eviction() -> None:
    # The live ring holds only 12 frames (<1 s at 30 fps); an agent's inspected frame must
    # remain addressable by frame_id after it has been evicted from that ring.
    engine = VisionEngine(load_depth=False, tracker_factory=lambda: None)
    frame = _synthetic_scene(160, 120)
    depth = np.ones((240, 320), dtype=np.float32)
    now = time.monotonic()
    with engine._lock:
        engine._recent_frames.append((7, now, frame, depth))
    assert engine.pin_frame(7) is True
    with engine._lock:
        engine._recent_frames.clear()
    got = engine.get_frame_by_id(7)
    assert got is not None
    assert np.array_equal(got[0], frame)
    assert got[1] is depth
    assert engine.get_frame_by_id(8) is None


def _template_scene(bg: int, x: int, y: int, w: int, h: int) -> np.ndarray:
    img = np.full((360, 640, 3), bg, dtype=np.uint8)
    cv2.rectangle(img, (x, y), (x + w, y + h), (20, 30, 200), -1)
    cv2.line(img, (x + 4, y + 6), (x + w - 6, y + h - 8), (240, 240, 240), 4)
    cv2.circle(img, (x + w // 2, y + h // 2), max(3, w // 8), (0, 200, 255), -1)
    return img


def test_template_relocalization_finds_the_agent_crop_after_movement() -> None:
    seed = _template_scene(40, 100, 80, 40, 60)
    latest = _template_scene(70, 260, 160, 48, 72)  # moved and 1.2x larger
    res = relocalize_target_template(seed, latest, bbox_xyxy=(100, 80, 140, 140))
    assert res is not None
    center, box, score = res
    assert score > 0.7
    assert abs(center[0] - 284 / 640) < 0.02
    assert abs(center[1] - 196 / 360) < 0.02
    assert abs(box[0] - 260 / 640) < 0.02
    assert abs(box[2] - 308 / 640) < 0.02

    # A frame without the target must not produce a confident match.
    empty = np.full_like(latest, 70)
    cv2.rectangle(empty, (500, 20), (540, 60), (10, 10, 10), -1)
    assert relocalize_target_template(seed, empty, bbox_xyxy=(100, 80, 140, 140)) is None


def test_lock_target_reports_a_ballooned_forward_mask() -> None:
    class _GrowingTracker:
        def _result(self, mask: np.ndarray) -> Dam4SamStepResult:
            h, w = mask.shape[:2]
            ys, xs = np.where(mask)
            bbox = None
            if len(xs):
                bbox = (float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1))
            return Dam4SamStepResult(
                frame_idx=0,
                visible=True,
                state="tracking",
                object_score_logit=12.0,
                tracking_score=1.0,
                mask=mask,
                bbox_xyxy=bbox,
                area_frac=float(np.count_nonzero(mask)) / float(h * w),
                ram_slots=0,
                drm_slots=0,
            )

        def init_track(self, bgr_frame: np.ndarray, *, point_norm=None, bbox_norm=None):
            h, w = bgr_frame.shape[:2]
            mask = np.zeros((h, w), dtype=bool)
            mask[100:120, 100:120] = True
            return self._result(mask)

        def track_frame(self, bgr_frame: np.ndarray):
            h, w = bgr_frame.shape[:2]
            mask = np.zeros((h, w), dtype=bool)
            mask[20 : h - 20, 20 : w - 20] = True
            return self._result(mask)

        def reset(self) -> None:
            pass

        def unload(self) -> None:
            pass

    seed = _template_scene(40, 100, 80, 40, 60)
    latest = np.full((360, 640, 3), 70, dtype=np.uint8)
    engine = VisionEngine(load_depth=False, tracker_factory=lambda: _GrowingTracker())
    target = engine.lock_target(
        "red sign",
        bbox_norm=(100 / 640, 80 / 360, 140 / 640, 140 / 360),
        bgr_frame=latest,
        init_frame_bgr=seed,
    )
    assert target.seed_source == "forward"
    assert target.seed_area_ratio is not None and target.seed_area_ratio > 20.0


def test_lock_target_marks_a_stale_prompt_fallback() -> None:
    class _LostTracker:
        def _result(self, frame: np.ndarray, *, visible: bool) -> Dam4SamStepResult:
            h, w = frame.shape[:2]
            mask = np.zeros((h, w), dtype=bool)
            if visible:
                mask[100:120, 100:120] = True
            return Dam4SamStepResult(
                frame_idx=0,
                visible=visible,
                state="tracking" if visible else "out_of_view",
                object_score_logit=12.0 if visible else -4.0,
                tracking_score=1.0 if visible else 0.0,
                mask=mask if visible else None,
                bbox_xyxy=(100.0, 100.0, 120.0, 120.0) if visible else None,
                area_frac=float(np.count_nonzero(mask)) / float(h * w) if visible else 0.0,
                ram_slots=0,
                drm_slots=0,
            )

        def init_track(self, bgr_frame: np.ndarray, *, point_norm=None, bbox_norm=None):
            return self._result(bgr_frame, visible=True)

        def track_frame(self, bgr_frame: np.ndarray):
            return self._result(bgr_frame, visible=False)

        def reset(self) -> None:
            pass

        def unload(self) -> None:
            pass

    seed = _template_scene(40, 100, 80, 40, 60)
    latest = np.full((360, 640, 3), 70, dtype=np.uint8)
    engine = VisionEngine(load_depth=False, tracker_factory=lambda: _LostTracker())
    target = engine.lock_target(
        "red sign",
        bbox_norm=(100 / 640, 80 / 360, 140 / 640, 140 / 360),
        bgr_frame=latest,
        init_frame_bgr=seed,
    )
    assert target.seed_source == "prompt_fallback"
    assert target.seed_stale is True


def test_lock_target_uses_the_template_when_sam_memory_loses_the_jump() -> None:
    class _TemplateTracker:
        def __init__(self) -> None:
            self.failed_forward = False
            self.init_boxes: list[tuple[float, float, float, float] | None] = []

        def _step(self, frame: np.ndarray, box: tuple[float, float, float, float] | None):
            h, w = frame.shape[:2]
            if box is None:
                box = (0.12, 0.18, 0.22, 0.32)
            x1 = max(0, min(w - 2, int(round(box[0] * w))))
            y1 = max(0, min(h - 2, int(round(box[1] * h))))
            x2 = max(x1 + 2, min(w, int(round(box[2] * w))))
            y2 = max(y1 + 2, min(h, int(round(box[3] * h))))
            mask = np.zeros((h, w), dtype=bool)
            mask[y1:y2, x1:x2] = True
            return Dam4SamStepResult(
                frame_idx=0,
                visible=True,
                state="tracking",
                object_score_logit=12.0,
                tracking_score=1.0,
                mask=mask,
                bbox_xyxy=(float(x1), float(y1), float(x2), float(y2)),
                area_frac=float(np.count_nonzero(mask)) / float(h * w),
                ram_slots=0,
                drm_slots=0,
            )

        def init_track(self, bgr_frame: np.ndarray, *, point_norm=None, bbox_norm=None):
            self.init_boxes.append(bbox_norm)
            return self._step(bgr_frame, bbox_norm)

        def track_frame(self, bgr_frame: np.ndarray):
            if not self.failed_forward:
                self.failed_forward = True
                h, w = bgr_frame.shape[:2]
                return Dam4SamStepResult(
                    frame_idx=1,
                    visible=False,
                    state="out_of_view",
                    object_score_logit=-4.0,
                    tracking_score=0.0,
                    mask=None,
                    bbox_xyxy=None,
                    area_frac=0.0,
                    ram_slots=1,
                    drm_slots=1,
                )
            return self._step(bgr_frame, None)

        def reset(self) -> None:
            pass

        def unload(self) -> None:
            pass

    seed = _template_scene(40, 100, 80, 40, 60)
    latest = _template_scene(70, 260, 160, 48, 72)
    tracker = _TemplateTracker()
    engine = VisionEngine(load_depth=False, tracker_factory=lambda: tracker)
    target = engine.lock_target(
        "red sign",
        bbox_norm=(100 / 640, 80 / 360, 140 / 640, 140 / 360),
        bgr_frame=latest,
        init_frame_bgr=seed,
    )
    assert target.seed_source == "template"
    assert target.seed_match_score is not None and target.seed_match_score > 0.7
    assert abs(target.center_norm[0] - 284 / 640) < 0.03
    assert abs(target.center_norm[1] - 196 / 360) < 0.03
    assert len(tracker.init_boxes) == 2  # seed frame + template re-seed


def test_eroded_mask_depth_sampling_clearance_and_readiness(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "horus.autonomy.models.accelerator_info",
        lambda: {
            "device": "cpu",
            "device_type": "cpu",
            "dtype": "float32",
            "torch_version": "2.8.0",
            "torch_cuda_version": None,
            "cuda_available": False,
            "mps_available": False,
            "gpu_name": None,
            "gpu_total_mb": None,
            "driver_version": None,
            "driver_cuda_version": None,
            "nvidia_gpu_detected": False,
        },
    )
    h, w = 200, 200
    depth = np.full((h, w), 12.0, dtype=np.float32)
    # Interior of the target is at 2.4m; its 1-pixel rim bleeds background (12.0m).
    mask = np.zeros((h, w), dtype=bool)
    mask[50:150, 50:150] = True
    depth[50:150, 50:150] = 2.4
    depth[50, 50:150] = 12.0
    depth[149, 50:150] = 12.0
    depth[50:150, 50] = 12.0
    depth[50:150, 149] = 12.0

    sampled = sample_mask_depth(depth, mask)
    assert sampled is not None and abs(sampled - 2.4) < 1e-4
    assert abs((compute_advisory_corridor_depth(depth) or 0.0) - 2.4) < 1e-4
    assert abs((estimate_clearance_m(depth) or 0.0) - 2.4) < 1e-4

    readiness = check_autonomy_readiness()
    ids = {i["id"] for i in readiness["items"]}
    assert {"torch_device", "sam2", "depth"} <= ids
    assert not {"cuda", "depth_indoor", "depth_outdoor"} & ids


def test_dam4sam_memory_manager_ram_drm_scale_growth_and_oov_isolation() -> None:
    mgr = Dam4SamMemoryManager(ram_stride=5, max_ram_slots=3, max_drm_slots=3, area_window_size=12)
    assert mgr.update(0, visible=True, object_score_logit=6.0, area_frac=0.05, alt_mask_divergence=0.0) == (False, False)

    # Gradual scale growth (+6% per frame over 25 frames, >3x cumulative area growth):
    # short 12-frame rolling window accepts every frame cleanly and updates RAM every 5 visible frames.
    area = 0.05
    ram_updates = 0
    drm_updates = 0
    for fidx in range(1, 26):
        area *= 1.06
        div = 0.42 if fidx == 7 else 0.05
        add_ram, add_drm = mgr.update(
            fidx,
            visible=True,
            object_score_logit=5.5,
            area_frac=area,
            alt_mask_divergence=div,
        )
        ram_updates += int(add_ram)
        drm_updates += int(add_drm)

    assert ram_updates == 5
    assert len(mgr.ram_frames) == 3  # deque(maxlen=3)
    assert drm_updates == 1
    assert list(mgr.drm_frames) == [7]

    # Out-of-view frame must NEVER pollute RAM or DRM
    before_ram = list(mgr.ram_frames)
    before_drm = list(mgr.drm_frames)
    assert mgr.update(26, visible=False, object_score_logit=-3.0, area_frac=0.0, alt_mask_divergence=0.8) == (
        False,
        False,
    )
    assert mgr.update(27, visible=True, object_score_logit=-0.5, area_frac=0.02, alt_mask_divergence=0.9) == (
        False,
        False,
    )
    assert list(mgr.ram_frames) == before_ram
    assert list(mgr.drm_frames) == before_drm
    assert 0 in mgr.keep_frame_indices()

    # Multimask divergence score calculation
    m = np.full((3, 16, 16), -5.0, dtype=np.float32)
    m[0, 2:10, 2:10] = 5.0
    m[1, 6:14, 6:14] = 5.0  # distractor overlaps only partially
    m[2, 2:10, 2:10] = 5.0
    div = compute_multimask_divergence(m, np.array([0.92, 0.70, 0.40], dtype=np.float32))
    assert div > 0.5


def test_vision_engine_dam4sam_lock_out_of_view_and_auto_reacquire() -> None:
    class _FakeDam4Sam:
        def __init__(self) -> None:
            self.mode = "tracking"
            self.cx = 160
            self.cy = 120
            self.radius = 22
            self.frame_idx = 0
            self.reset_calls = 0

        def init_track(self, bgr_frame: np.ndarray, *, point_norm=None, bbox_norm=None) -> Dam4SamStepResult:
            h, w = bgr_frame.shape[:2]
            self.frame_idx = 0
            mask = np.zeros((h, w), dtype=bool)
            x1 = max(0, self.cx - self.radius)
            y1 = max(0, self.cy - self.radius)
            x2 = min(w, self.cx + self.radius)
            y2 = min(h, self.cy + self.radius)
            mask[y1:y2, x1:x2] = True
            return Dam4SamStepResult(
                frame_idx=0,
                visible=True,
                state="tracking",
                object_score_logit=12.0,
                tracking_score=1.0,
                mask=mask,
                bbox_xyxy=(float(x1), float(y1), float(x2), float(y2)),
                area_frac=float(np.count_nonzero(mask)) / float(h * w),
                ram_slots=0,
                drm_slots=0,
            )

        def track_frame(self, bgr_frame: np.ndarray) -> Dam4SamStepResult:
            self.frame_idx += 1
            h, w = bgr_frame.shape[:2]
            if self.mode == "out_of_view":
                return Dam4SamStepResult(
                    frame_idx=self.frame_idx,
                    visible=False,
                    state="out_of_view",
                    object_score_logit=-4.2,
                    tracking_score=0.015,
                    mask=None,
                    bbox_xyxy=None,
                    area_frac=0.0,
                    ram_slots=1,
                    drm_slots=1,
                )
            mask = np.zeros((h, w), dtype=bool)
            x1 = max(0, self.cx - self.radius)
            y1 = max(0, self.cy - self.radius)
            x2 = min(w, self.cx + self.radius)
            y2 = min(h, self.cy + self.radius)
            mask[y1:y2, x1:x2] = True
            return Dam4SamStepResult(
                frame_idx=self.frame_idx,
                visible=True,
                state="tracking",
                object_score_logit=9.5,
                tracking_score=0.99,
                mask=mask,
                bbox_xyxy=(float(x1), float(y1), float(x2), float(y2)),
                area_frac=float(np.count_nonzero(mask)) / float(h * w),
                ram_slots=1,
                drm_slots=1,
            )

        def reset(self) -> None:
            self.reset_calls += 1

        def unload(self) -> None:
            pass

    fake = _FakeDam4Sam()
    engine = VisionEngine(load_depth=False, tracker_factory=lambda: fake)
    engine.load_models()

    f1 = _synthetic_scene(160, 120)
    snap1 = engine.process_frame_sync(1, time.monotonic(), f1)
    assert snap1.locked_target is None
    assert np.array_equal(snap1.bgr_frame, f1)

    target = engine.lock_target("red square", point_norm=(0.5, 0.5))
    assert target.track_id == 1
    assert target.visible is True
    assert target.tracker_state == "tracking"
    assert target.health == "healthy"
    assert target.mask is not None

    # Inject depth map and confirm mask-eroded sampling
    engine._last_depth_map = np.full((240, 320), 3.25, dtype=np.float32)
    fake.cx, fake.cy = 200, 118
    snap2 = engine.process_frame_sync(2, time.monotonic(), _synthetic_scene(200, 118))
    assert snap2.locked_target is not None
    assert snap2.locked_target.visible is True
    assert snap2.locked_target.center_norm[0] > 0.58
    assert snap2.locked_target.distance_m == 3.25

    # Target goes out of view: keeps track_id, hides box/mask, sets tracker_state="out_of_view"
    # and records last known off-screen direction
    fake.mode = "out_of_view"
    snap_oov = engine.process_frame_sync(3, time.monotonic(), _synthetic_scene(0, 0, radius=0))
    assert snap_oov.locked_target is not None
    assert snap_oov.locked_target.track_id == 1
    assert snap_oov.locked_target.visible is False
    assert snap_oov.locked_target.tracker_state == "out_of_view"
    assert snap_oov.locked_target.health == "out_of_view"
    assert snap_oov.locked_target.mask is None
    assert snap_oov.locked_target.offscreen_direction == "right"
    assert snap_oov.locked_target.last_seen_center_norm is not None
    assert snap_oov.locked_target.last_seen_center_norm[0] > 0.58
    assert snap_oov.locked_target.last_seen_bearing_deg is not None
    assert snap_oov.locked_target.last_seen_bearing_deg > 0.0
    assert snap_oov.locked_target.to_dict()["offscreen_direction"] == "right"

    # Target re-enters on the opposite side of the frame: auto-reacquires seamlessly with same track_id
    fake.mode = "tracking"
    fake.cx, fake.cy = 72, 140
    snap_back = engine.process_frame_sync(4, time.monotonic(), _synthetic_scene(72, 140))
    assert snap_back.locked_target is not None
    assert snap_back.locked_target.track_id == 1
    assert snap_back.locked_target.visible is True
    assert snap_back.locked_target.tracker_state == "tracking"
    assert snap_back.locked_target.center_norm[0] < 0.30
    assert snap_back.locked_target.offscreen_direction is None
    assert snap_back.locked_target.last_seen_center_norm is None

    engine.clear_lock()
    assert engine.locked_target() is None
    assert fake.reset_calls == 1


def test_agent_snapshot_marks_stay_outside_the_subject() -> None:
    """An agent snapshot may mark the lock but must not paint over the subject."""
    raw = np.full((240, 320, 3), 40, dtype=np.uint8)
    raw[80:160, 120:200] = (0, 200, 255)
    mask = np.zeros((240, 320), dtype=bool)
    mask[80:160, 120:200] = True
    target = TrackedTarget(
        track_id=7,
        description="person in yellow shirt",
        bbox_norm=(0.375, 0.333, 0.625, 0.667),
        bbox_xyxy=(120.0, 80.0, 200.0, 160.0),
        center_norm=(0.5, 0.5),
        area_frac=0.1,
        tracking_score=0.93,
        distance_m=3.2,
        bearing_deg=0.0,
        mask=mask,
        lock_anim_frame=2,
    )
    snap = render_hud_frame(raw, target, phase="locked", show_status=False)
    # No mask tint, center dot, tether or filled box over the body.
    assert np.array_equal(snap[100:140, 140:180], raw[100:140, 140:180])
    # Thin corner marks are still drawn outside the body.
    assert not np.array_equal(snap, raw)


def test_modern_hud_tracking_out_of_view_coord_grid_and_panorama() -> None:
    raw = _synthetic_scene(160, 120)

    # Idle & unlocked -> completely clean raw pixels (0 overlays)
    idle_img = render_hud_frame(raw, None, phase="idle")
    assert np.array_equal(idle_img, raw)

    mask = np.zeros((240, 320), dtype=bool)
    mask[60:168, 112:176] = True
    target = TrackedTarget(
        track_id=3,
        description="person in red shirt",
        bbox_norm=(0.35, 0.25, 0.55, 0.70),
        bbox_xyxy=(112.0, 60.0, 176.0, 168.0),
        center_norm=(0.45, 0.475),
        area_frac=0.09,
        tracking_score=0.91,
        distance_m=4.2,
        bearing_deg=-5.0,
        mask=mask,
        lock_anim_frame=2,
    )
    hud_jpeg = render_hud_jpeg(raw, target, phase="approaching")
    assert hud_jpeg.startswith(b"\xff\xd8\xff")
    hud_img = cv2.imdecode(np.frombuffer(hud_jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert hud_img.shape == raw.shape
    assert not np.array_equal(hud_img, raw)

    # Out-of-view target renders a status line without drawing a fake box over the raw scene
    oov_target = TrackedTarget(
        track_id=3,
        description="person in red shirt",
        bbox_norm=(0.0, 0.0, 0.0, 0.0),
        bbox_xyxy=(0.0, 0.0, 0.0, 0.0),
        center_norm=(0.5, 0.5),
        area_frac=0.0,
        tracking_score=0.02,
        health="out_of_view",
        tracker_state="out_of_view",
        visible=False,
        object_score_logit=-3.5,
        mask=None,
        tracking_ok=False,
    )
    oov_frame = render_hud_frame(raw, oov_target, phase="out_of_view")
    assert oov_frame.shape == raw.shape
    # The bottom status line is drawn, while the scene away from the box stays untouched
    assert not np.array_equal(oov_frame[-42:, :], raw[-42:, :])
    assert np.array_equal(oov_frame[40:95, 200:310], raw[40:95, 200:310])

    # Out-of-view target with last-seen exit direction draws an edge pointer toward that edge
    oov_right_target = TrackedTarget(
        track_id=3,
        description="person in red shirt",
        bbox_norm=(0.0, 0.0, 0.0, 0.0),
        bbox_xyxy=(0.0, 0.0, 0.0, 0.0),
        center_norm=(0.5, 0.5),
        area_frac=0.0,
        tracking_score=0.02,
        health="out_of_view",
        tracker_state="out_of_view",
        visible=False,
        object_score_logit=-3.5,
        mask=None,
        tracking_ok=False,
        last_seen_center_norm=(0.92, 0.50),
        last_seen_bearing_deg=42.0,
        offscreen_direction="right",
    )
    oov_arrow_frame = render_hud_frame(raw, oov_right_target, phase="out_of_view")
    assert oov_arrow_frame.shape == raw.shape
    # Right edge region contains the directional pointer, while opposite left edge stays clean
    assert not np.array_equal(oov_arrow_frame[90:150, -45:], raw[90:150, -45:])
    assert np.array_equal(oov_arrow_frame[90:150, :45], raw[90:150, :45])

    # The grid overlay keeps exact image dimensions and preserves the input buffer
    grid_img = draw_coord_grid(raw.copy())
    assert grid_img.shape == raw.shape
    assert not np.array_equal(grid_img, raw)

    # 2x2 compass panorama -> 1280x960 JPEG, with each tile kept at camera resolution
    views = [
        (0.0, 0.0, _synthetic_scene(160, 120), 12.4),
        (90.0, 90.0, _synthetic_scene(100, 120), 1.1),
        (180.0, 180.0, _synthetic_scene(200, 120), 8.2),
        (270.0, 270.0, _synthetic_scene(160, 80), 6.5),
    ]
    pano = build_compass_panorama(views)
    assert pano.startswith(b"\xff\xd8\xff")
    pano_img = cv2.imdecode(np.frombuffer(pano, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert pano_img.shape[:2] == (960, 1280)


def test_pinhole_angles_and_capture_attitude() -> None:
    vfov = compute_vfov_deg(101.4, 640, 480)
    assert abs(vfov - 85.0) < 0.2
    dx, dy = pixel_offset_to_angles_deg(0.5, -0.5, 101.4, 640, 480)
    assert abs(dx - 50.7) < 0.2
    assert abs(dy + 42.5) < 0.2
    assert wrap_angle_deg(355.0 - 5.0) == -10.0

    class _MinTracker:
        def init_track(self, bgr, **_kw):
            return Dam4SamStepResult(0, True, "tracking", 5.0, 1.0, np.ones((10, 10), bool), (0, 0, 10, 10), 0.1, 0, 0)

        def track_frame(self, bgr):
            return Dam4SamStepResult(1, True, "tracking", 5.0, 1.0, np.ones((10, 10), bool), (0, 0, 10, 10), 0.1, 0, 0)

        def reset(self):
            pass

        def unload(self):
            pass

    att_seq = [(12.5, -18.0, 4.0)]
    eng = VisionEngine(
        load_depth=False,
        tracker_factory=_MinTracker,
        attitude_provider=lambda: att_seq[0],
    )
    eng.load_models()
    snap = eng.process_frame_sync(1, time.monotonic(), _synthetic_scene(160, 120))
    assert snap.capture_heading_deg == 12.5
    assert snap.capture_gimbal_pitch_deg == -18.0
    assert snap.capture_gimbal_yaw_deg == 4.0


def test_offscreen_pointer_tracks_gimbal_and_drone_motion() -> None:
    class _SyncTracker:
        def __init__(self) -> None:
            self.visible = True
            self.cx = 260  # right side of 320px frame -> positive bearing (~+40 deg)
            self.cy = 120

        def init_track(self, bgr, **_kw):
            h, w = bgr.shape[:2]
            m = np.zeros((h, w), dtype=bool)
            m[self.cy - 20 : self.cy + 20, self.cx - 15 : self.cx + 15] = True
            return Dam4SamStepResult(
                0,
                True,
                "tracking",
                6.0,
                0.98,
                m,
                (self.cx - 15, self.cy - 20, self.cx + 15, self.cy + 20),
                0.02,
                0,
                0,
            )

        def track_frame(self, bgr):
            h, w = bgr.shape[:2]
            if not self.visible:
                return Dam4SamStepResult(1, False, "out_of_view", -4.0, 0.01, None, None, 0.0, 0, 0)
            m = np.zeros((h, w), dtype=bool)
            m[self.cy - 20 : self.cy + 20, self.cx - 15 : self.cx + 15] = True
            return Dam4SamStepResult(
                1,
                True,
                "tracking",
                6.0,
                0.98,
                m,
                (self.cx - 15, self.cy - 20, self.cx + 15, self.cy + 20),
                0.02,
                0,
                0,
            )

        def reset(self):
            pass

        def unload(self):
            pass

    state = {"att": (0.0, 0.0, 0.0), "pose": (0.0, 0.0, 5.0)}
    tracker = _SyncTracker()
    eng = VisionEngine(
        load_depth=False,
        hfov_deg=100.0,
        tracker_factory=lambda: tracker,
        attitude_provider=lambda: state["att"],
        pose_provider=lambda: state["pose"],
    )
    eng.load_models()
    raw = _synthetic_scene(260, 120)
    # Seed depth map at 6.0 m so 3D world position is anchored
    eng._last_depth_map = np.full((240, 320), 6.0, dtype=np.float32)
    eng.lock_target("target", point_norm=(260 / 320.0, 120 / 240.0), bgr_frame=raw)

    # 1. Target goes out of view at heading=0, gimbal=(0, 0) -> points RIGHT
    tracker.visible = False
    snap1 = eng.process_frame_sync(1, time.monotonic(), raw)
    assert snap1.locked_target is not None
    assert snap1.locked_target.offscreen_direction == "right"
    assert snap1.locked_target.last_seen_bearing_deg is not None
    assert snap1.locked_target.last_seen_bearing_deg > 20.0

    # 2. Gimbal pans right past the target (+65 deg) -> arrow flips LEFT
    state["att"] = (0.0, 0.0, 65.0)
    snap2 = eng.process_frame_sync(2, time.monotonic(), raw)
    assert snap2.locked_target is not None
    assert snap2.locked_target.offscreen_direction == "left"
    assert snap2.locked_target.last_seen_bearing_deg is not None
    assert snap2.locked_target.last_seen_bearing_deg < -10.0

    # 3. Gimbal tilts down (-45 deg) while still panned right -> arrow points UP-LEFT
    state["att"] = (0.0, -45.0, 65.0)
    snap3 = eng.process_frame_sync(3, time.monotonic(), raw)
    assert snap3.locked_target is not None
    assert snap3.locked_target.offscreen_direction in {"up-left", "up"}

    # 4. Gimbal returns to 0,0 but drone yaws right to 90 deg -> target (world ~+38 deg) is now LEFT
    state["att"] = (90.0, 0.0, 0.0)
    snap4 = eng.process_frame_sync(4, time.monotonic(), raw)
    assert snap4.locked_target is not None
    assert snap4.locked_target.offscreen_direction == "left"
    assert snap4.locked_target.last_seen_bearing_deg is not None
    assert snap4.locked_target.last_seen_bearing_deg < -30.0

    # 5. Drone faces North (0 deg) and flies 10 m North past the target (at ~4.7m N, 3.7m E)
    state["att"] = (0.0, 0.0, 0.0)
    state["pose"] = (10.0, 0.0, 5.0)
    snap5 = eng.process_frame_sync(5, time.monotonic(), raw)
    assert snap5.locked_target is not None
    assert snap5.locked_target.offscreen_direction == "right"
    assert snap5.locked_target.last_seen_bearing_deg is not None
    assert snap5.locked_target.last_seen_bearing_deg > 110.0


def test_depth_inference_runs_off_the_frame_loop() -> None:
    # Depth Anything 3 takes tens of milliseconds. It used to run inline in the frame loop,
    # so the live snapshot advanced in bursts (70-95 ms gaps) and the camera stream sampled
    # down to roughly 20 fps. It must now be queued on a background worker.
    engine = VisionEngine(load_depth=False, tracker_factory=lambda: None)
    engine._models_loaded = True
    engine._load_depth_enabled = True
    engine._depth_model = object()
    engine._depth_executor = ThreadPoolExecutor(max_workers=1)
    # Depth is demand-driven now; a measurement or the depth view turns it on.
    engine.request_depth(hold_s=10.0)
    started = threading.Event()
    release = threading.Event()

    def slow_infer(bgr):
        started.set()
        assert release.wait(timeout=2.0)
        return np.full(bgr.shape[:2], 2.0, dtype=np.float32)

    engine._infer_depth = slow_infer  # type: ignore[assignment]
    try:
        frame = _synthetic_scene(160, 120)
        t0 = time.perf_counter()
        snap1 = engine.process_frame_sync(1, time.monotonic(), frame)
        elapsed = time.perf_counter() - t0

        # The frame returns without waiting for the slow depth inference.
        assert elapsed < 0.2
        assert started.wait(timeout=1.0)
        assert snap1.depth_map_m is None

        # Once the worker finishes, the next frame harvests the map without blocking.
        release.set()
        engine._depth_future.result(timeout=2.0)  # type: ignore[union-attr]
        snap2 = engine.process_frame_sync(2, time.monotonic(), frame)
        assert snap2.depth_map_m is not None
        assert np.allclose(snap2.depth_map_m, 2.0)
    finally:
        release.set()
        executor, engine._depth_executor = engine._depth_executor, None
        if executor is not None:
            executor.shutdown(wait=True)


def _wait_until(predicate, timeout_s: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return bool(predicate())


def test_depth_inference_is_demand_driven() -> None:
    engine = VisionEngine(load_depth=False, tracker_factory=lambda: None)
    engine._models_loaded = True
    engine._load_depth_enabled = True
    engine._depth_model = object()
    engine._depth_executor = ThreadPoolExecutor(max_workers=1)
    submitted: list[np.ndarray] = []

    def infer(bgr):
        submitted.append(bgr)
        return np.full(bgr.shape[:2], 2.0, dtype=np.float32)

    engine._infer_depth = infer  # type: ignore[assignment]
    frame = _synthetic_scene(160, 120)
    try:
        # Idle: no lock, no measurement, depth tab closed. The GPU stays with DAM4SAM.
        engine.process_frame_sync(1, time.monotonic(), frame)
        assert submitted == []

        # The Studio depth view (or get_depth_frame) turns inference on.
        engine.request_depth_view()
        engine.process_frame_sync(2, time.monotonic(), frame)
        assert _wait_until(lambda: bool(submitted))
        assert _wait_until(lambda: engine._last_depth_map is not None)
        engine.process_frame_sync(3, time.monotonic(), frame)
        assert engine.latest_snapshot().depth_map_m is not None

        # Once the view stops polling, the stale map is dropped and inference idles.
        with engine._lock:
            engine._depth_view_until = 0.0
            engine._depth_demand_until = 0.0
        assert _wait_until(lambda: engine._depth_future is None)
        # Let any callback that already saw the old deadline finish before counting.
        time.sleep(0.15)
        before = len(submitted)
        engine.process_frame_sync(4, time.monotonic(), frame)
        engine.process_frame_sync(5, time.monotonic(), frame)
        assert len(submitted) == before
        assert engine.latest_snapshot().depth_map_m is None

        # A one-shot agent measurement turns it back on.
        engine.request_depth(hold_s=5.0)
        engine.process_frame_sync(6, time.monotonic(), frame)
        assert _wait_until(lambda: len(submitted) > before)
    finally:
        executor, engine._depth_executor = engine._depth_executor, None
        if executor is not None:
            executor.shutdown(wait=True)


def test_live_camera_frame_is_published_before_sam_processes() -> None:
    # The live view must advance at the camera rate even when DAM4SAM is still busy,
    # while latest_snapshot() stays the last SAM processed frame for agent reads.
    engine = VisionEngine(load_depth=False, tracker_factory=lambda: None)
    engine._models_loaded = True
    frame = _synthetic_scene(160, 120)

    engine.push_frame(1, time.monotonic(), frame)
    live = engine.latest_live_frame()
    assert live is not None and live.frame_id == 1
    assert engine.latest_snapshot() is None

    engine.push_frame(2, time.monotonic(), frame)
    assert engine.latest_live_frame().frame_id == 2

    engine.process_frame_sync(1, time.monotonic(), frame)
    assert engine.latest_snapshot().frame_id == 1
    assert engine.latest_live_frame().frame_id == 2


def test_live_bbox_follows_gimbal_motion_between_sam_updates() -> None:
    # SAM updates slowly; the live overlay must still move the box when the gimbal pans.
    attitude = [0.0, 0.0, 0.0]
    engine = VisionEngine(
        load_depth=False,
        tracker_factory=lambda: None,
        attitude_provider=lambda: (attitude[0], attitude[1], attitude[2]),
    )
    engine._models_loaded = True
    engine._hfov_deg = 90.0
    engine._locked_target = TrackedTarget(
        track_id=1,
        description="box",
        bbox_norm=(0.4, 0.4, 0.6, 0.6),
        bbox_xyxy=(128.0, 96.0, 192.0, 144.0),
        center_norm=(0.5, 0.5),
        area_frac=0.04,
    )
    engine._ema_bbox = (128.0, 96.0, 192.0, 144.0)
    engine._last_visible_world_yaw = 0.0
    engine._last_visible_world_pitch = 0.0
    frame = _synthetic_scene(160, 120)

    engine.push_frame(1, time.monotonic(), frame)
    live = engine.latest_live_frame()
    assert live is not None and live.bbox_xyxy is not None
    assert live.bbox_xyxy == pytest.approx((128.0, 96.0, 192.0, 144.0), abs=2.0)

    attitude[2] = 20.0  # gimbal pans right, so the target moves left in the image
    engine.push_frame(2, time.monotonic(), frame)
    live = engine.latest_live_frame()
    assert live is not None and live.bbox_xyxy is not None
    center_x = 0.5 * (live.bbox_xyxy[0] + live.bbox_xyxy[2])
    assert center_x < 120.0


def test_depth_failure_backs_off_instead_of_spinning() -> None:
    engine = VisionEngine(load_depth=False, tracker_factory=lambda: None)
    engine._models_loaded = True
    engine._load_depth_enabled = True
    engine._depth_model = object()
    engine._depth_executor = ThreadPoolExecutor(max_workers=1)
    calls: list[float] = []

    def infer(bgr):
        calls.append(time.monotonic())
        return None

    engine._infer_depth = infer  # type: ignore[assignment]
    frame = _synthetic_scene(160, 120)
    try:
        engine.request_depth(hold_s=5.0)
        engine.process_frame_sync(1, time.monotonic(), frame)
        assert _wait_until(lambda: len(calls) == 1)
        time.sleep(0.15)
        engine.process_frame_sync(2, time.monotonic(), frame)
        assert len(calls) == 1
        assert engine._depth_failure_until > time.monotonic()
    finally:
        executor, engine._depth_executor = engine._depth_executor, None
        if executor is not None:
            executor.shutdown(wait=True)


def test_ensure_depth_snapshot_waits_for_a_fresh_map() -> None:
    engine = VisionEngine(load_depth=False, tracker_factory=lambda: None)
    engine._models_loaded = True
    engine._load_depth_enabled = True
    engine._depth_model = object()
    engine._depth_executor = ThreadPoolExecutor(max_workers=1)
    engine._infer_depth = lambda bgr: np.full(bgr.shape[:2], 3.0, dtype=np.float32)  # type: ignore[assignment]
    frame = _synthetic_scene(160, 120)
    engine.process_frame_sync(1, time.monotonic(), frame)
    assert engine.latest_snapshot().depth_map_m is None

    def pump() -> None:
        for frame_id in range(2, 40):
            engine.process_frame_sync(frame_id, time.monotonic(), frame)
            time.sleep(0.01)

    worker = threading.Thread(target=pump, daemon=True)
    worker.start()
    try:
        snap = engine.ensure_depth_snapshot(max_age_s=0.0, timeout_s=2.0)
        assert snap is not None
        assert snap.depth_map_m is not None
        assert np.allclose(snap.depth_map_m, 3.0)
    finally:
        worker.join(timeout=3.0)
        executor, engine._depth_executor = engine._depth_executor, None
        if executor is not None:
            executor.shutdown(wait=True)


def test_depth_view_renders_only_on_demand_and_caches_each_depth_update(monkeypatch) -> None:
    # The depth tab polls faster than Depth Anything 3 completes. Rendering is on demand (no
    # connection, no work) and the same depth map must not be colorized and encoded twice.
    engine = VisionEngine(load_depth=False, tracker_factory=lambda: None)
    assert engine.render_depth_snapshot_jpeg() is None

    depth = np.linspace(0.5, 9.0, 240 * 320, dtype=np.float32).reshape(240, 320)
    depth[0:20, 0:20] = np.inf
    with engine._lock:
        engine._last_depth_map = depth
        engine._last_raw_depth_map = depth
        engine._depth_times.append(1000.0)

    jpeg, meta = engine.render_depth_snapshot_jpeg()
    assert jpeg.startswith(b"\xff\xd8")
    assert meta["range_m"] == [0.5, 20.0]
    assert meta["inverse_depth"] is True
    assert meta["depth_model"] == "depth-anything/DA3METRIC-LARGE"
    assert "environment_mode" not in meta
    decoded = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert decoded is not None and decoded.shape[:2] == depth.shape

    cached_jpeg, cached_meta = engine.render_depth_snapshot_jpeg()
    assert cached_jpeg is jpeg
    assert cached_meta["frame_id"] == meta["frame_id"]

    # A new depth update invalidates the JPEG cache and paints sky / inf pixels dark.
    with engine._lock:
        engine._last_depth_map = np.full_like(depth, 4.0)
        engine._depth_times.append(1001.0)
    refreshed_jpeg, refreshed_meta = engine.render_depth_snapshot_jpeg()
    assert refreshed_jpeg is not jpeg
    assert refreshed_meta["depth_seq"] == meta["depth_seq"]
