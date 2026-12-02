"""Integrated perception API joining frames, proposals, tracking, and latency recovery."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
import logging
import math
import statistics
import threading
import time
from typing import Any, NamedTuple

from horus.events import EventBus
from .camera import CameraSupervisor, OpenCVCameraReader
from .frame_buffer import FrameBuffer
from .geometry import in_ignore_region
from .grounding import Grounder, GrounderConfig, GroundingPointer
from .open_vocab import OpenVocabSeeder
from .scene import SceneMonitor
from .tracker import PersistentTracker
from .types import Candidate, Frame, FrameObservation, PointResult


class _FrameStats(NamedTuple):
    finished_at: float
    detector_ms: float
    tracker_ms: float
    detections: int
    ignored: int
    candidates: int


_STATS_WINDOW = 30


class PerceptionSystem:
    """Public perception facade for processing frames and serving tracker-ID observations.

    Construct with a detector exposing ``detect(image)`` (or ``detect_frame(frame)``, which is
    called synchronously with the whole frame, e.g. the GTA oracle), a ``PersistentTracker``, and
    optionally an OpenCV camera. Camera/model dependencies remain lazy until first use.
    """

    def __init__(
        self,
        detector: Any,
        tracker: PersistentTracker,
        *,
        camera: OpenCVCameraReader | None = None,
        buffer: FrameBuffer | None = None,
        grounder: Grounder | None = None,
        grounder_config: GrounderConfig | None = None,
        open_vocab_hz: float = 0.5,
        vocabulary: Sequence[str] = (),
        event_bus: EventBus | None = None,
        ignore_regions: Sequence[Sequence[float]] = (),
        yolo_detector: Any = None,
        detector_max_fps: float | None = None,
        oracle_feed: Any = None,
    ) -> None:
        # The GTA oracle's detection feed (horus.perception.oracle.OracleFeed), shared with
        # Autonomous Vision Mode; None when perception.detector_model is not "oracle".
        self.oracle_feed = oracle_feed
        self.detector = detector
        self._enabled_detector = yolo_detector if yolo_detector is not None else (
            None if type(detector).__name__ == "_NullDetector" else detector
        )
        self._detector_max_fps: float | None = (
            float(detector_max_fps) if detector_max_fps is not None else None
        )
        self._detector_executor: ThreadPoolExecutor | None = (
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="horus-detector")
            if self._detector_max_fps is not None
            else None
        )
        self._detector_future: Future[tuple[tuple[Any, ...], float, int]] | None = None
        self._latest_detections: tuple[Any, ...] = ()
        self._last_detect_at: float = 0.0
        self.tracker = tracker
        self.ignore_regions = tuple(tuple(region) for region in ignore_regions)
        self.camera = camera
        self.buffer = buffer if buffer is not None else FrameBuffer()
        self._lock = threading.RLock()
        grounder_config = grounder_config or GrounderConfig()
        self._pointer = GroundingPointer(
            self.buffer,
            tracker,
            grounder,
            grounder_config=grounder_config,
            state_lock=self._lock,
        )
        self.mode = "active"
        self._stop_event = threading.Event()
        # Camera-relative motion history and region watches; region events go to the shared bus.
        self._scene = SceneMonitor(event_bus.publish if event_bus is not None else None)
        # The watchdog keeps running while capture stalls or backs off, so region-watch TTLs
        # expire on time even when no frame arrives and nobody queries the watches.
        self.camera_supervisor = CameraSupervisor(
            camera,
            self.process_frame,
            stop_event=self._stop_event,
            on_watchdog_tick=self._scene.expire_watches,
        )
        self.open_vocab = OpenVocabSeeder(
            grounder,
            grounder_config,
            buffer=self.buffer,
            tracker=tracker,
            state_lock=self._lock,
            stop_event=self._stop_event,
            hz=open_vocab_hz,
            vocabulary=vocabulary,
            event_bus=event_bus,
            ignore_regions=self.ignore_regions,
        )
        self._stats_lock = threading.Lock()
        self._frame_stats: deque[_FrameStats] = deque(maxlen=_STATS_WINDOW)
        self._raw_frame_callback: Callable[[int, float, Any, int | None], None] | None = None

    def set_raw_frame_callback(self, callback: Callable[[int, float, Any, int | None], None] | None) -> None:
        """Attach or detach an external zero-lag raw-frame consumer (used by Autonomous Vision Mode).

        It is called with the frame id, capture timestamp, image and GTA game frame (None outside GTA).
        """
        self._raw_frame_callback = callback

    @staticmethod
    def _run_detector_once(detector: Any, image: Any) -> tuple[tuple[Any, ...], float, int]:
        started = time.perf_counter()
        raw = tuple(detector.detect(image))
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return raw, elapsed_ms, len(raw)

    def _filter_ignored(self, detections: Sequence[Any], image: Any) -> tuple[Any, ...]:
        if not self.ignore_regions or not detections:
            return tuple(detections)
        height, width = image.shape[:2]
        return tuple(
            detection
            for detection in detections
            if not in_ignore_region(detection.bbox, width, height, self.ignore_regions)
        )

    def process_frame(self, frame: Frame) -> FrameObservation:
        """Detect/track and buffer a camera ``Frame``."""
        cb = self._raw_frame_callback
        if cb is not None:
            try:
                cb(frame.frame_id, float(frame.timestamp), frame.image, frame.game_frame)
            except Exception:
                pass
        with self._lock:
            image = frame.image
            processed = Frame(
                frame_id=frame.frame_id,
                timestamp=frame.timestamp,
                image=image,
                pose=frame.pose,
                game_frame=frame.game_frame,
            )
            detector_ms = 0.0
            detected_count = 0
            detect_frame = getattr(self.detector, "detect_frame", None)
            if self._detector_max_fps is None or detect_frame is not None:
                started = time.perf_counter()
                if self.mode != "active":
                    detections = ()
                elif detect_frame is not None:
                    detections = detect_frame(processed)
                else:
                    detections = self.detector.detect(image)
                detected_count = len(detections)
                detections = self._filter_ignored(detections, image)
                detector_ms = (time.perf_counter() - started) * 1000.0
            else:
                if self._detector_future is not None and self._detector_future.done():
                    try:
                        raw_dets, detector_ms, detected_count = self._detector_future.result()
                        self._latest_detections = self._filter_ignored(raw_dets, image)
                    except Exception:
                        logging.getLogger(__name__).warning("Background detector failed", exc_info=True)
                    finally:
                        self._detector_future = None

                is_active = self.mode == "active" and type(self.detector).__name__ != "_NullDetector"
                if not is_active:
                    self._latest_detections = ()
                    detections = ()
                else:
                    now = time.monotonic()
                    if (
                        self._detector_future is None
                        and self._detector_executor is not None
                        and (now - self._last_detect_at) >= (1.0 / self._detector_max_fps)
                    ):
                        self._last_detect_at = now
                        self._detector_future = self._detector_executor.submit(
                            self._run_detector_once, self.detector, image.copy()
                        )
                    detections = self._latest_detections
                    if detected_count == 0:
                        detected_count = len(detections)

            track_started = time.perf_counter()
            processed.candidates = self.tracker.update(detections, processed)
            if self.oracle_feed is not None and processed.game_frame is not None and image is not None:
                height, width = image.shape[:2]
                processed.oracle_marks = self.oracle_feed.marks(
                    processed.game_frame,
                    int(width),
                    int(height),
                    (c.attributes["entity_id"] for c in processed.candidates if "entity_id" in c.attributes),
                )
            finished = time.perf_counter()
            self.buffer.append(processed)
            shape = getattr(image, "shape", None)
            if shape is not None and len(shape) >= 2:
                self._scene.observe(
                    processed.frame_id,
                    processed.timestamp,
                    shape[1],
                    shape[0],
                    processed.candidates,
                    processed.pose,
                )
            with self._stats_lock:
                self._frame_stats.append(
                    _FrameStats(
                        finished_at=finished,
                        detector_ms=detector_ms,
                        tracker_ms=(finished - track_started) * 1000.0,
                        detections=detected_count,
                        ignored=max(0, detected_count - len(detections)),
                        candidates=len(processed.candidates),
                    )
                )
            return _observation(processed)

    def latest_observation(self) -> FrameObservation | None:
        """Return the newest buffered observation, including image and candidate metadata."""
        frame = self.buffer.latest()
        return _observation(frame) if frame is not None else None

    def list_candidates(self) -> list[dict[str, Any]]:
        """Return current candidates as dict-friendly records with stable integer IDs."""
        frame = self.buffer.latest()
        return [self._candidate_dict(candidate) for candidate in frame.candidates] if frame else []

    def candidate_motion(self, candidate_id: int) -> dict[str, Any]:
        """Recent normalized image motion of a tracker ID (camera-relative, never metric speed)."""
        return self._scene.candidate_motion(candidate_id)

    def watch_region(
        self,
        name: str,
        box: Sequence[float],
        *,
        class_name: str | None = None,
        dwell_s: float | None = None,
        absence_s: float = 1.0,
        ttl_s: float | None = None,
    ) -> dict[str, Any]:
        """Create/replace a fixed-camera image-region watch emitting region events on the bus."""
        return self._scene.watch_region(
            name, box, class_name=class_name, dwell_s=dwell_s, absence_s=absence_s, ttl_s=ttl_s
        )

    def list_region_watches(self) -> dict[str, Any]:
        """Active region watches with status, camera reference, occupancy and timers."""
        return self._scene.list_region_watches()

    def remove_region_watch(self, watch_id: str) -> dict[str, Any]:
        """Remove a region watch; unknown IDs raise ``LookupError``."""
        return self._scene.remove_region_watch(watch_id)

    def get_frame(self, frame_id: int | None = None) -> Frame | None:
        """Return the newest frame or a retained frame by ID; expired IDs raise ``StaleFrameError``."""
        if frame_id is None:
            return self.buffer.latest()
        return self.buffer.get(frame_id)

    def point(
        self,
        frame_id: int,
        description: str | Sequence[float] | None = None,
        *,
        box: Sequence[float] | None = None,
        mode: str = "full",
    ) -> PointResult:
        """Resolve an old-frame description or box to a current revalidated candidate."""
        return self._pointer.point(frame_id, description, box=box, mode=mode)

    def set_vocabulary(self, terms: list[str]) -> dict[str, Any]:
        """Replace up to sixteen open-vocabulary terms and wake the detection loop."""
        return self.open_vocab.set_vocabulary(terms)

    def set_mode(self, name: str) -> str:
        """Run (``active``) or pause (``paused``) detection."""
        selected = name.strip().lower()
        if selected not in {"active", "paused"}:
            raise ValueError("mode must be active or paused")
        self.mode = selected
        return self.mode

    def set_yolo_enabled(self, enabled: bool) -> bool:
        """Toggle YOLO object detection live between the configured detector and a no-op detector.

        GTA game truth (``oracle_feed``) is not YOLO, so the toggle leaves it on and returns False.
        """
        if self.oracle_feed is not None:
            return False
        with self._lock:
            if enabled:
                if self._enabled_detector is not None:
                    self.detector = self._enabled_detector
                    self._last_detect_at = 0.0
                    return True
                return False
            from .factory import _NullDetector

            self.detector = _NullDetector()
            self._latest_detections = ()
            return True

    def update_runtime_settings(
        self,
        *,
        max_fps: float | None = None,
        detector_max_fps: float | None = None,
        open_vocab_hz: float | None = None,
        ring_buffer_s: float | None = None,
    ) -> None:
        """Apply camera/detector/grounder/buffer settings live without restarting perception."""
        with self._lock:
            if max_fps is not None and self.camera is not None:
                self.camera.config = replace(self.camera.config, fps_cap=float(max_fps))
            if detector_max_fps is not None:
                self._detector_max_fps = float(detector_max_fps)
                if self._detector_executor is None:
                    self._detector_executor = ThreadPoolExecutor(
                        max_workers=1, thread_name_prefix="horus-detector"
                    )
            if open_vocab_hz is not None:
                self.open_vocab.set_hz(float(open_vocab_hz))
            if ring_buffer_s is not None:
                seconds = float(ring_buffer_s)
                fps = float(self.camera.config.fps_cap) if self.camera is not None else 30.0
                self.buffer.max_seconds = seconds
                self.buffer.max_frames = max(1, math.ceil(fps * seconds))

    def start(
        self,
        on_observation: Callable[[FrameObservation], Any] | None = None,
    ) -> "PerceptionSystem":
        """Start camera capture and its watchdog in background threads."""
        if self.camera is None:
            raise RuntimeError("start() requires an OpenCVCameraReader")
        with self._lock:
            if self.camera_supervisor.running():
                return self
            self._stop_event.clear()
            self.camera_supervisor.start(on_observation)
            self.open_vocab.start()
        return self

    def close(self) -> None:
        """Stop camera and open-vocabulary processing without waiting indefinitely."""
        self._stop_event.set()
        self.open_vocab.wake()
        self.camera_supervisor.release_async()
        for thread in (*self.camera_supervisor.threads(), self.open_vocab.thread):
            if thread is not None and thread is not threading.current_thread():
                thread.join(timeout=1.0)
        with self._lock:
            self.camera_supervisor.stop()
            self.open_vocab.forget_finished_thread()
            if self._detector_executor is not None:
                self._detector_executor.shutdown(wait=False, cancel_futures=True)
                self._detector_executor = None
        if self.oracle_feed is not None:
            self.oracle_feed.close()

    def camera_status(self) -> dict[str, Any]:
        """Return capture state and monotonic age of the latest camera frame."""
        return {**self.camera_supervisor.status(), "grounder": self.open_vocab.status()}

    def processing_stats(self) -> dict[str, Any]:
        """Median detector/tracker cost and recent grounder availability."""
        with self._stats_lock:
            samples = tuple(self._frame_stats)
        grounder_status = self.open_vocab.status()
        if not samples:
            return {"frames": 0, "grounder": grounder_status}
        span = samples[-1].finished_at - samples[0].finished_at
        latest = samples[-1]
        return {
            "frames": len(samples),
            "fps": round((len(samples) - 1) / span, 2) if span > 0 else None,
            "detector_ms": round(statistics.median(s.detector_ms for s in samples), 1),
            "tracker_ms": round(statistics.median(s.tracker_ms for s in samples), 1),
            "detections": latest.detections,
            "ignored": latest.ignored,
            "candidates": latest.candidates,
            "grounder": grounder_status,
        }

    def _candidate_dict(self, candidate: Candidate) -> dict[str, Any]:
        result = candidate.to_dict()
        # The candidate object is a per-frame snapshot; report the track's current gallery size so
        # a consumer sees views admitted after the frame was processed.
        result["reference_views"] = max(1, len(self.tracker.reference_embeddings(candidate.id)))
        return result


def _observation(frame: Frame) -> FrameObservation:
    return FrameObservation(
        frame_id=frame.frame_id,
        timestamp=frame.timestamp,
        pose=frame.pose,
        candidates=frame.candidates,
        frame=frame,
    )
