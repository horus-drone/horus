"""Local tracking and the vision HUD, with optional metric depth."""

from __future__ import annotations

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, replace
import gc
import logging
import math
import os
import threading
import time
from typing import TYPE_CHECKING, Any, Callable, Literal, Mapping, Sequence

import cv2
import numpy as np

from horus.autonomy.models import (
    DEFAULT_SAM2_SIZE,
    cuda_vram_mb,
    load_depth_model_offline,
    normalize_sam2_size,
    resolve_depth_model_path,
    resolve_autonomy_models_dir,
)
from horus.autonomy.oracle_tracker import OracleCandidate, OracleTracker

if TYPE_CHECKING:
    from horus.perception.oracle import OracleFeed

logger = logging.getLogger(__name__)

_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
_VRAM_BUDGET_MB = 3000.0
_ERODE_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

# BGR palette for modern clean HUD states
_COLOR_EMERALD = (110, 210, 60)    # locked / healthy / tracking
_COLOR_SKY = (235, 180, 50)        # scanning / spotting / exploring
_COLOR_AMBER = (45, 180, 245)      # out of view / waiting / re-anchoring
_COLOR_CYAN = (220, 210, 60)       # arrived
_COLOR_ROSE = (95, 75, 240)        # blocked / stalled / override


@dataclass(slots=True)
class TrackedTarget:
    """State of the single active target lock."""

    track_id: int
    description: str
    bbox_norm: tuple[float, float, float, float] | None  # (x1, y1, x2, y2) in [0, 1]
    bbox_xyxy: tuple[float, float, float, float] | None  # pixel coords
    center_norm: tuple[float, float]
    area_frac: float
    tracking_score: float = 1.0
    distance_m: float | None = None
    raw_distance_m: float | None = None
    bearing_deg: float = 0.0
    locked_at: float = 0.0
    health: str = "healthy"  # healthy | out_of_view
    tracker_state: Literal["tracking", "out_of_view"] = "tracking"
    visible: bool = True
    object_score_logit: float | None = 5.0
    out_of_view_since: float | None = None
    mask: np.ndarray | None = None
    lock_anim_frame: int = 1
    tracking_ok: bool = True
    last_seen_center_norm: tuple[float, float] | None = None
    last_seen_bearing_deg: float | None = None
    offscreen_direction: str | None = None
    entity_id: int | None = None
    # How the seed reached the current frame: prompt | forward | template | prompt_fallback
    seed_source: str = "prompt"
    seed_match_score: float | None = None
    seed_area_ratio: float | None = None
    seed_stale: bool = False

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "track_id": self.track_id,
            "description": self.description,
            "bbox_norm": [round(float(v), 4) for v in self.bbox_norm] if self.bbox_norm is not None else None,
            "bbox": [round(float(x), 1) for x in self.bbox_xyxy] if self.bbox_xyxy is not None else None,
            "center_norm": [round(float(self.center_norm[0]), 4), round(float(self.center_norm[1]), 4)],
            "area_frac": round(float(self.area_frac), 4),
            "tracking_score": round(float(self.tracking_score), 3),
            "object_score_logit": round(self.object_score_logit, 2) if self.object_score_logit is not None else None,
            "distance_m": None if self.distance_m is None else round(float(self.distance_m), 2),
            "slant_distance_m": None if self.distance_m is None else round(float(self.distance_m), 2),
            "distance_m_meaning": (
                "slant: direct camera-to-target-centre distance; distance_m is its "
                "compatibility alias. Stop bands use horizontal distance (see approach results)."
            ),
            "bearing_deg": round(float(self.bearing_deg), 1),
            "tracker_state": self.tracker_state,
            "visible": self.visible,
            "health": self.health,
            "tracking_ok": self.tracking_ok,
            "seed_source": self.seed_source,
            "seed_stale": self.seed_stale,
        }
        if self.entity_id is not None:
            d["entity_id"] = self.entity_id
        if self.seed_match_score is not None:
            d["seed_match_score"] = round(float(self.seed_match_score), 3)
        if self.seed_area_ratio is not None:
            d["seed_area_ratio"] = round(float(self.seed_area_ratio), 2)
        if self.last_seen_center_norm is not None:
            d["last_seen_center_norm"] = [
                round(float(self.last_seen_center_norm[0]), 4),
                round(float(self.last_seen_center_norm[1]), 4),
            ]
        if self.last_seen_bearing_deg is not None:
            d["last_seen_bearing_deg"] = round(float(self.last_seen_bearing_deg), 1)
        if self.offscreen_direction is not None:
            d["offscreen_direction"] = self.offscreen_direction
        return d

    def to_candidate_dict(self) -> dict[str, Any]:
        d = self.to_dict()
        d["class_name"] = self.description[:32]
        d["confidence"] = round(float(self.tracking_score), 3)
        return d


# Lightweight alias kept for callers expecting TrackedObject.
TrackedObject = TrackedTarget


@dataclass(slots=True)
class VisionSnapshot:
    frame_id: int
    timestamp: float
    bgr_frame: np.ndarray  # Always the CLEAN raw frame (never HUD-annotated)
    locked_target: TrackedTarget | None
    advisory_obstacle_m: float | None
    clearance_m: float | None
    depth_map_m: np.ndarray | None
    perception_latency_ms: float
    vision_fps: float
    depth_fps: float
    environment_mode: Literal["indoor", "outdoor"]
    capture_heading_deg: float | None = None
    capture_gimbal_pitch_deg: float | None = None
    capture_gimbal_yaw_deg: float | None = None
    depth_scale: float = 1.0
    game_frame: int | None = None
    oracle_candidates: tuple[OracleCandidate, ...] | None = None
    # NED vehicle pose at the instant this frame was captured (north_m, east_m, up_m).
    # Pinned snapshots retain it so measure_distance/zoom_frame project the inspected
    # frame's rays from where the drone WAS, not from wherever it has since moved to.
    capture_pose: tuple[float, float, float] | None = None

    def candidate_dicts(self) -> list[dict[str, Any]]:
        if self.oracle_candidates is not None:
            return [candidate.to_dict() for candidate in self.oracle_candidates]
        return [self.locked_target.to_candidate_dict()] if self.locked_target is not None else []

    @property
    def objects(self) -> tuple[TrackedTarget, ...]:
        return (self.locked_target,) if self.locked_target is not None else ()


@dataclass(slots=True)
class LiveFrame:
    """Newest raw camera frame for the 30 fps display path (display only).

    Published on every ``push_frame`` before SAM processes anything. The
    gimbal follower never reads this: aim comes only from SAM snapshots.
    """

    frame_id: int
    timestamp: float
    bgr_frame: np.ndarray
    locked_target: TrackedTarget | None = None
    bbox_xyxy: tuple[float, float, float, float] | None = None


def wrap_angle_deg(deg: float) -> float:
    """Wrap angle in degrees to `(-180.0, 180.0]`."""
    wrapped = (float(deg) + 180.0) % 360.0 - 180.0
    return 180.0 if wrapped == -180.0 else wrapped


def compute_vfov_deg(hfov_deg: float, width: int, height: int) -> float:
    """Compute exact pinhole vertical FOV in degrees from horizontal FOV and image aspect."""
    w = max(1.0, float(width))
    h = max(1.0, float(height))
    half_h_rad = math.radians(max(1.0, min(179.0, float(hfov_deg))) * 0.5)
    return float(2.0 * math.degrees(math.atan(math.tan(half_h_rad) * (h / w))))


def pixel_offset_to_angles_deg(
    err_x: float,
    err_y: float,
    hfov_deg: float,
    width: int,
    height: int,
) -> tuple[float, float]:
    """Convert normalized image-center offset `(err_x, err_y)` in `[-0.5, 0.5]` to pinhole `(dx_deg, dy_deg)`.

    Positive `dx_deg` is target right of image center; positive `dy_deg` is target below image center.
    """
    half_h_tan = math.tan(math.radians(max(1.0, min(179.0, float(hfov_deg))) * 0.5))
    half_v_tan = half_h_tan * (max(1.0, float(height)) / max(1.0, float(width)))
    dx_deg = math.degrees(math.atan(2.0 * float(err_x) * half_h_tan))
    dy_deg = math.degrees(math.atan(2.0 * float(err_y) * half_v_tan))
    return float(dx_deg), float(dy_deg)


class DepthScaleCalibrator:
    """Calibrates monocular Depth Anything V2 scale against camera FOV, ToF hits, and EKF motion."""

    def __init__(self) -> None:
        env_override = os.environ.get("HORUS_DEPTH_SCALE", "").strip()
        self._override: float | None = None
        if env_override:
            try:
                val = float(env_override)
                if math.isfinite(val) and 0.15 <= val <= 2.0:
                    self._override = val
            except ValueError:
                self._override = None
        self._scales: dict[str, float] = {}
        self._observations: dict[str, int] = {"indoor": 0, "outdoor": 0}

    def optical_prior(self, environment: str, *, width: int, height: int, hfov_deg: float) -> float:
        if self._override is not None:
            return self._override
        if str(environment).strip().lower() != "outdoor":
            return 1.0
        vfov_deg = compute_vfov_deg(hfov_deg, width, height)
        if vfov_deg <= 50.0:
            return 1.0
        # Outdoor Virtual KITTI metric depth was trained near ~44 deg vFOV (~22 deg half-angle);
        # wide-angle drone cameras over-estimate metric depth roughly linearly with tan(vfov/2).
        ref_tan = math.tan(math.radians(22.0))
        cam_tan = math.tan(math.radians(vfov_deg * 0.5))
        return max(0.35, min(1.0, ref_tan / max(1e-4, cam_tan)))

    def scale_for(self, environment: str, *, width: int = 640, height: int = 480, hfov_deg: float = 101.4) -> float:
        if self._override is not None:
            return self._override
        env = "outdoor" if str(environment).strip().lower() == "outdoor" else "indoor"
        if env not in self._scales:
            self._scales[env] = self.optical_prior(env, width=width, height=height, hfov_deg=hfov_deg)
        return self._scales[env]

    def reset(self, environment: str | None = None) -> None:
        if environment is None:
            self._scales.clear()
            self._observations = {"indoor": 0, "outdoor": 0}
        else:
            env = "outdoor" if str(environment).strip().lower() == "outdoor" else "indoor"
            self._scales.pop(env, None)
            self._observations[env] = 0

    def update_from_rangefinder(
        self,
        environment: str,
        rf_m: float,
        *,
        raw_depth_map: np.ndarray,
        g_pitch_deg: float,
        g_yaw_deg: float,
        hfov_deg: float,
    ) -> float:
        env = "outdoor" if str(environment).strip().lower() == "outdoor" else "indoor"
        h, w = raw_depth_map.shape[:2]
        scale = self.scale_for(env, width=w, height=h, hfov_deg=hfov_deg)
        if self._override is not None:
            return scale
        if not (0.25 <= float(rf_m) <= 3.80):
            return scale
        if abs(float(g_yaw_deg)) > 22.0 or not (-25.0 <= float(g_pitch_deg) <= 15.0):
            return scale

        vfov_deg = compute_vfov_deg(hfov_deg, w, h)
        u = 0.5 + math.tan(math.radians(-float(g_yaw_deg))) / (2.0 * math.tan(math.radians(hfov_deg * 0.5)))
        v = 0.5 - math.tan(math.radians(-float(g_pitch_deg))) / (2.0 * math.tan(math.radians(vfov_deg * 0.5)))
        if not (0.15 <= u <= 0.85 and 0.15 <= v <= 0.85):
            return scale

        cx = int(round(u * w))
        cy = int(round(v * h))
        rx = max(4, int(round(0.05 * w)))
        ry = max(4, int(round(0.05 * h)))
        patch = raw_depth_map[max(0, cy - ry) : min(h, cy + ry), max(0, cx - rx) : min(w, cx + rx)]
        vals = patch[np.isfinite(patch) & (patch > 0.2)]
        if vals.size < 10:
            return scale
        raw_m = float(np.median(vals))
        sample_scale = float(rf_m) / max(0.2, raw_m)
        if not (0.20 <= sample_scale <= 1.50):
            return scale
        alpha = 0.28 if self._observations.get(env, 0) < 4 else 0.18
        new_scale = max(0.20, min(1.50, (1.0 - alpha) * scale + alpha * sample_scale))
        self._scales[env] = new_scale
        self._observations[env] = self._observations.get(env, 0) + 1
        return new_scale

    def update_from_motion_parallax(
        self,
        environment: str,
        delta_along_ray_m: float,
        delta_raw_depth_m: float,
        *,
        width: int = 640,
        height: int = 480,
        hfov_deg: float = 101.4,
    ) -> float:
        env = "outdoor" if str(environment).strip().lower() == "outdoor" else "indoor"
        scale = self.scale_for(env, width=width, height=height, hfov_deg=hfov_deg)
        if self._override is not None:
            return scale
        if delta_along_ray_m < 1.0 or delta_raw_depth_m < 0.4:
            return scale
        sample_scale = float(delta_along_ray_m) / float(delta_raw_depth_m)
        if not (0.20 <= sample_scale <= 1.50):
            return scale
        alpha = 0.32 if self._observations.get(env, 0) < 4 else 0.22
        new_scale = max(0.20, min(1.50, (1.0 - alpha) * scale + alpha * sample_scale))
        self._scales[env] = new_scale
        self._observations[env] = self._observations.get(env, 0) + 1
        return new_scale


def sample_region_depth(depth_map_m: np.ndarray | None, mask: np.ndarray | None) -> float | None:
    """Sample median metric depth over boolean `mask`."""
    if depth_map_m is None or mask is None:
        return None
    dh, dw = depth_map_m.shape[:2]
    if mask.shape[:2] != (dh, dw):
        resized = cv2.resize(mask.astype(np.uint8), (dw, dh), interpolation=cv2.INTER_NEAREST) > 0
    else:
        resized = mask.astype(bool, copy=False)
    vals = depth_map_m[resized]
    vals = vals[np.isfinite(vals) & (vals > 0.05)]
    if vals.size == 0:
        return None
    return float(np.median(vals))


def sample_mask_depth(depth_map_m: np.ndarray | None, mask: np.ndarray | None) -> float | None:
    """Sample median Depth Anything V2 distance strictly inside the eroded SAM 2.1 target mask."""
    if depth_map_m is None or mask is None:
        return None
    bool_mask = np.asarray(mask, dtype=bool)
    if not np.any(bool_mask):
        return None
    eroded_u8 = cv2.erode(bool_mask.astype(np.uint8) * 255, _ERODE_KERNEL, iterations=1)
    eroded = eroded_u8 > 0
    sample_mask = eroded if np.any(eroded) else bool_mask
    return sample_region_depth(depth_map_m, sample_mask)


def compute_advisory_corridor_depth(depth_map_m: np.ndarray | None) -> float | None:
    """Conservative 10th-percentile depth inside central forward safety corridor."""
    if depth_map_m is None or depth_map_m.size == 0:
        return None
    h, w = depth_map_m.shape[:2]
    y1, y2 = int(0.30 * h), max(int(0.30 * h) + 1, int(0.70 * h))
    x1, x2 = int(0.30 * w), max(int(0.30 * w) + 1, int(0.70 * w))
    roi = depth_map_m[y1:y2, x1:x2]
    vals = roi[np.isfinite(roi) & (roi > 0.05)]
    if vals.size == 0:
        return None
    return float(np.percentile(vals, 10))


def estimate_clearance_m(depth_map_m: np.ndarray | None) -> float | None:
    """Median open-space clearance over central 50% of Depth Anything V2 output."""
    if depth_map_m is None or depth_map_m.size == 0:
        return None
    h, w = depth_map_m.shape[:2]
    y1, y2 = int(0.25 * h), max(int(0.25 * h) + 1, int(0.75 * h))
    x1, x2 = int(0.25 * w), max(int(0.25 * w) + 1, int(0.75 * w))
    roi = depth_map_m[y1:y2, x1:x2]
    vals = roi[np.isfinite(roi) & (roi > 0.05)]
    if vals.size == 0:
        return None
    return float(np.median(vals))


def sample_point_depth(
    depth_map_m: np.ndarray | None,
    point_norm: tuple[float, float],
    patch_radius_frac: float = 0.015,
) -> dict[str, float | int] | None:
    """Sample Depth Anything V2 distance statistics around a normalized `(x, y)` point."""
    if depth_map_m is None or depth_map_m.size == 0:
        return None
    h, w = depth_map_m.shape[:2]
    px = max(0, min(w - 1, int(round(float(point_norm[0]) * max(1, w - 1)))))
    py = max(0, min(h - 1, int(round(float(point_norm[1]) * max(1, h - 1)))))
    rad = max(1, int(round(min(h, w) * float(patch_radius_frac))))
    x1, x2 = max(0, px - rad), min(w, px + rad + 1)
    y1, y2 = max(0, py - rad), min(h, py + rad + 1)
    roi = depth_map_m[y1:y2, x1:x2]
    vals = roi[np.isfinite(roi) & (roi > 0.05)]
    if vals.size == 0:
        return None
    return {
        "median_m": float(np.median(vals)),
        "min_m": float(np.percentile(vals, 10)),
        "max_m": float(np.percentile(vals, 90)),
        "samples": int(vals.size),
    }


def sample_bbox_depth(
    depth_map_m: np.ndarray | None,
    bbox_norm: tuple[float, float, float, float],
) -> dict[str, float | int] | None:
    """Sample Depth Anything V2 distance statistics inside the eroded core of a normalized bbox."""
    if depth_map_m is None or depth_map_m.size == 0:
        return None
    h, w = depth_map_m.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in bbox_norm)
    if x1 > x2:
        x1, x2 = x2, x1
    if y1 > y2:
        y1, y2 = y2, y1
    px1 = max(0, min(w - 1, int(math.floor(x1 * w))))
    py1 = max(0, min(h - 1, int(math.floor(y1 * h))))
    px2 = max(px1 + 1, min(w, int(math.ceil(x2 * w))))
    py2 = max(py1 + 1, min(h, int(math.ceil(y2 * h))))

    bw, bh = px2 - px1, py2 - py1
    pad_x = int(round(0.15 * bw))
    pad_y = int(round(0.15 * bh))
    ix1, ix2 = px1 + pad_x, px2 - pad_x
    iy1, iy2 = py1 + pad_y, py2 - pad_y
    if (ix2 - ix1) >= 2 and (iy2 - iy1) >= 2:
        roi = depth_map_m[iy1:iy2, ix1:ix2]
    else:
        roi = depth_map_m[py1:py2, px1:px2]

    vals = roi[np.isfinite(roi) & (roi > 0.05)]
    if vals.size == 0:
        return None
    return {
        "median_m": float(np.median(vals)),
        "min_m": float(np.percentile(vals, 10)),
        "max_m": float(np.percentile(vals, 90)),
        "samples": int(vals.size),
    }


def project_image_point_3d(
    point_norm: tuple[float, float],
    optical_depth_m: float,
    *,
    hfov_deg: float,
    width: int,
    height: int,
    drone_pose: tuple[float, float, float] | None = None,
    heading_deg: float | None = None,
    gimbal_pitch_deg: float | None = None,
    gimbal_yaw_deg: float | None = None,
) -> dict[str, Any]:
    """Project a normalized image point + optical depth into camera 3D and world NED coordinates."""
    err_x = float(point_norm[0]) - 0.5
    err_y = float(point_norm[1]) - 0.5
    half_h_tan = math.tan(math.radians(max(1.0, min(179.0, float(hfov_deg))) * 0.5))
    half_v_tan = half_h_tan * (max(1.0, float(height)) / max(1.0, float(width)))
    rx = 2.0 * err_x * half_h_tan
    ry = 2.0 * err_y * half_v_tan

    z_cam = float(optical_depth_m)
    x_cam = z_cam * rx
    y_cam = z_cam * ry
    distance_m = math.sqrt(x_cam * x_cam + y_cam * y_cam + z_cam * z_cam)
    dx_deg, dy_deg = pixel_offset_to_angles_deg(err_x, err_y, hfov_deg, width, height)

    out: dict[str, Any] = {
        "point_norm": [round(float(point_norm[0]), 4), round(float(point_norm[1]), 4)],
        # distance_m is the direct (slant) camera-to-point distance, kept as a
        # compatibility alias of slant_distance_m; optical_depth_m is the
        # along-axis depth the caller sampled. horizontal_distance_m (below,
        # when a world pose is available) is the ground/stop-band distance.
        "distance_m": round(distance_m, 2),
        "slant_distance_m": round(distance_m, 2),
        "optical_depth_m": round(z_cam, 2),
        "bearing_deg": round(dx_deg, 1),
        "elevation_deg": round(-dy_deg, 1),
        "camera_xyz_m": [round(x_cam, 3), round(y_cam, 3), round(z_cam, 3)],
    }

    if drone_pose is not None and heading_deg is not None:
        pitch_rad = math.radians(float(gimbal_pitch_deg or 0.0))
        cam_yaw_deg = wrap_angle_deg(float(heading_deg) + float(gimbal_yaw_deg or 0.0))
        yaw_rad = math.radians(cam_yaw_deg)

        fwd_horiz = z_cam * math.cos(pitch_rad) + y_cam * math.sin(pitch_rad)
        d_up = z_cam * math.sin(pitch_rad) - y_cam * math.cos(pitch_rad)
        d_north = fwd_horiz * math.cos(yaw_rad) - x_cam * math.sin(yaw_rad)
        d_east = fwd_horiz * math.sin(yaw_rad) + x_cam * math.cos(yaw_rad)
        horiz_dist = math.hypot(d_north, d_east)
        world_bearing = wrap_angle_deg(math.degrees(math.atan2(d_east, d_north)))

        out["horizontal_distance_m"] = round(horiz_dist, 2)
        out["vertical_delta_m"] = round(d_up, 2)
        out["world_bearing_deg"] = round(world_bearing, 1)
        out["world_pose"] = {
            "north_m": round(float(drone_pose[0]) + d_north, 2),
            "east_m": round(float(drone_pose[1]) + d_east, 2),
            "up_m": round(float(drone_pose[2]) + d_up, 2),
        }

    return out


def _state_color(phase: str, health: str = "healthy") -> tuple[int, int, int]:
    p = (phase or "idle").strip().lower()
    if p in {"blocked", "stalled", "override", "error", "no_lock"}:
        return _COLOR_ROSE
    if p in {"arrived"}:
        return _COLOR_CYAN
    if p in {"reanchoring", "out_of_view"} or health in {"out_of_view"}:
        return _COLOR_AMBER
    if p in {"scanning", "spotting", "exploring"}:
        return _COLOR_SKY
    return _COLOR_EMERALD


def _draw_corner_brackets(
    canvas: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    color: tuple[int, int, int],
    *,
    thickness: int = 1,
    tint_alpha: float = 0.0,
    arm_px: int | None = None,
) -> None:
    """Draw four small L-shaped corner marks with no fill over the target."""
    h, w = canvas.shape[:2]
    x1 = max(1, min(w - 3, x1))
    y1 = max(1, min(h - 3, y1))
    x2 = max(x1 + 4, min(w - 2, x2))
    y2 = max(y1 + 4, min(h - 2, y2))

    if tint_alpha > 0.0:
        roi = canvas[y1:y2, x1:x2]
        if roi.size > 0:
            tint = np.full_like(roi, color, dtype=np.uint8)
            cv2.addWeighted(tint, tint_alpha, roi, 1.0 - tint_alpha, 0.0, roi)

    arm = arm_px or max(8, min(14, int(round(0.18 * min(x2 - x1, y2 - y1)))))
    arm = max(4, min(arm, (x2 - x1) // 2, (y2 - y1) // 2))
    cv2.line(canvas, (x1, y1), (x1 + arm, y1), color, thickness, cv2.LINE_AA)
    cv2.line(canvas, (x1, y1), (x1, y1 + arm), color, thickness, cv2.LINE_AA)
    cv2.line(canvas, (x2, y1), (x2 - arm, y1), color, thickness, cv2.LINE_AA)
    cv2.line(canvas, (x2, y1), (x2, y1 + arm), color, thickness, cv2.LINE_AA)
    cv2.line(canvas, (x1, y2), (x1 + arm, y2), color, thickness, cv2.LINE_AA)
    cv2.line(canvas, (x1, y2), (x1, y2 - arm), color, thickness, cv2.LINE_AA)
    cv2.line(canvas, (x2, y2), (x2 - arm, y2), color, thickness, cv2.LINE_AA)
    cv2.line(canvas, (x2, y2), (x2, y2 - arm), color, thickness, cv2.LINE_AA)


def _draw_outlined_text(
    canvas: np.ndarray,
    text: str,
    x: int,
    y: int,
    color: tuple[int, int, int],
    *,
    font_scale: float = 0.44,
) -> tuple[int, int, int, int]:
    """Draw small text with a thin dark outline; no filled background over the scene."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(canvas, text, (int(x), int(y)), font, font_scale, (15, 23, 42), 3, cv2.LINE_AA)
    cv2.putText(canvas, text, (int(x), int(y)), font, font_scale, color, 1, cv2.LINE_AA)
    (tw, th), base = cv2.getTextSize(text, font, font_scale, 1)
    return (int(x) - 3, int(y) - th - 3, int(x) + tw + 3, int(y) + base + 3)


def _draw_status_line(
    canvas: np.ndarray,
    text: str,
    color: tuple[int, int, int],
    *,
    avoid: tuple[int, int, int, int] | None = None,
    prefer: str = "top_left",
) -> None:
    """Place one compact status line in a corner that does not cover the target box."""
    h, w = canvas.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.44
    (tw, th), base = cv2.getTextSize(text, font, font_scale, 1)
    pad = 8
    y_top = pad + th
    y_bottom = h - pad - base
    candidates = {
        "top_left": (pad, y_top),
        "top_right": (w - tw - pad, y_top),
        "bottom_left": (pad, y_bottom),
        "bottom_right": (w - tw - pad, y_bottom),
    }
    order = [prefer] + [k for k in candidates if k != prefer]
    if avoid is None:
        score = {k: 0 for k in candidates}
    else:
        ax1, ay1, ax2, ay2 = avoid
        score = {}
        for key, (x, y) in candidates.items():
            tx1, ty1, tx2, ty2 = x - 3, y - th - 3, x + tw + 3, y + base + 3
            overlap = max(0, min(tx2, ax2) - max(tx1, ax1)) * max(
                0, min(ty2, ay2) - max(ty1, ay1)
            )
            score[key] = overlap
    key = min(order, key=lambda k: (score[k], order.index(k)))
    x, y = candidates[key]
    _draw_outlined_text(canvas, text, x, y, color, font_scale=font_scale)


def _draw_dashed_line(
    img: np.ndarray,
    p1: tuple[int, int],
    p2: tuple[int, int],
    color: tuple[int, int, int],
    *,
    thickness: int = 1,
    dash_px: int = 5,
    gap_px: int = 5,
) -> None:
    """Draw a clean axis-aligned or general dashed line without mutating outside bounds."""
    x1, y1 = p1
    x2, y2 = p2
    length = math.hypot(x2 - x1, y2 - y1)
    if length < 1.0:
        return
    dx = (x2 - x1) / length
    dy = (y2 - y1) / length
    step = float(max(2, dash_px + gap_px))
    pos = 0.0
    while pos < length:
        end = min(length, pos + float(dash_px))
        sx = int(round(x1 + dx * pos))
        sy = int(round(y1 + dy * pos))
        ex = int(round(x1 + dx * end))
        ey = int(round(y1 + dy * end))
        cv2.line(img, (sx, sy), (ex, ey), color, thickness, cv2.LINE_AA)
        pos += step


def relocalize_target_template(
    seed_frame: np.ndarray,
    latest_frame: np.ndarray,
    *,
    bbox_xyxy: Sequence[float] | None = None,
    bbox_norm: Sequence[float] | None = None,
    point_norm: Sequence[float] | None = None,
    min_score: float = 0.80,
    min_box_px: float = 24.0,
) -> tuple[tuple[float, float], tuple[float, float, float, float], float] | None:
    """Find the seed target's appearance in `latest_frame` by normalized template matching.

    This is the crop idea used as a *fallback*: cut the target patch (plus context) from the
    clean seed frame the agent inspected, search for it in the clean current frame, and return
    a fresh normalized center/box for SAM 2.1. SAM 2.1's `input_masks` can seed a mask at a
    frame, but it cannot search a new frame for that appearance; the crop has to be matched
    first, then SAM is re-seeded on the matched box. It only runs when SAM's forward memory step
    from the pinned frame to the current frame fails, so it never overrides a healthy track.
    Tiny crops are rejected (`min_box_px`) because they are mostly background and match road or
    sky at moderate scores; a false re-localization is worse than asking the agent to re-capture.
    """
    sh, sw = seed_frame.shape[:2]
    lh, lw = latest_frame.shape[:2]
    if (sh, sw) != (lh, lw):
        return None

    x1 = y1 = x2 = y2 = None
    if bbox_xyxy is not None and len(bbox_xyxy) == 4:
        x1, y1, x2, y2 = (float(v) for v in bbox_xyxy)
    elif bbox_norm is not None and len(bbox_norm) == 4:
        x1, y1, x2, y2 = (
            float(bbox_norm[0]) * sw,
            float(bbox_norm[1]) * sh,
            float(bbox_norm[2]) * sw,
            float(bbox_norm[3]) * sh,
        )
    elif point_norm is not None and len(point_norm) == 2:
        cx, cy = float(point_norm[0]) * sw, float(point_norm[1]) * sh
        bw, bh = max(12.0, 0.12 * sw), max(12.0, 0.18 * sh)
        x1, y1, x2, y2 = cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2
    else:
        return None

    x1 = max(0.0, min(float(sw - 2), x1))
    y1 = max(0.0, min(float(sh - 2), y1))
    x2 = max(x1 + 2.0, min(float(sw), x2))
    y2 = max(y1 + 2.0, min(float(sh), y2))
    bw, bh = x2 - x1, y2 - y1
    # Tiny crops are mostly background/context, so a normalized template match is not
    # trustworthy: a 20 px person can "match" an empty patch of road. Let SAM's own
    # memory handle those and report the failure instead of re-localizing a false box.
    if bw < float(min_box_px) or bh < float(min_box_px):
        return None

    pad_x, pad_y = max(4.0, 0.25 * bw), max(4.0, 0.25 * bh)
    cx1 = max(0, int(round(x1 - pad_x)))
    cy1 = max(0, int(round(y1 - pad_y)))
    cx2 = min(sw, int(round(x2 + pad_x)))
    cy2 = min(sh, int(round(y2 + pad_y)))
    template = seed_frame[cy1:cy2, cx1:cx2]
    if template.shape[0] < 10 or template.shape[1] < 10:
        return None

    crop_w = float(cx2 - cx1)
    crop_h = float(cy2 - cy1)
    rel_x1 = (x1 - cx1) / crop_w
    rel_y1 = (y1 - cy1) / crop_h
    rel_x2 = (x2 - cx1) / crop_w
    rel_y2 = (y2 - cy1) / crop_h

    best: tuple[float, int, int, int, int] | None = None
    for scale in (0.65, 0.8, 0.95, 1.1, 1.3, 1.55, 1.85):
        tw = int(round(template.shape[1] * scale))
        th = int(round(template.shape[0] * scale))
        if tw < 10 or th < 10 or tw > lw or th > lh:
            continue
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        tpl = cv2.resize(template, (tw, th), interpolation=interp)
        try:
            res = cv2.matchTemplate(latest_frame, tpl, cv2.TM_CCOEFF_NORMED)
        except cv2.error:
            continue
        res = np.nan_to_num(res, nan=-1.0, posinf=-1.0, neginf=-1.0)
        _, score, _, loc = cv2.minMaxLoc(res)
        if best is None or float(score) > best[0]:
            best = (float(score), int(loc[0]), int(loc[1]), tw, th)

    if best is None or best[0] < float(min_score):
        return None
    score, mx, my, tw, th = best
    tx1 = max(0.0, min(float(lw - 2), mx + rel_x1 * tw))
    ty1 = max(0.0, min(float(lh - 2), my + rel_y1 * th))
    tx2 = max(tx1 + 2.0, min(float(lw), mx + rel_x2 * tw))
    ty2 = max(ty1 + 2.0, min(float(lh), my + rel_y2 * th))
    center = (0.5 * (tx1 + tx2) / lw, 0.5 * (ty1 + ty2) / lh)
    box = (tx1 / lw, ty1 / lh, tx2 / lw, ty2 / lh)
    return center, box, score


def draw_coord_grid(canvas: np.ndarray) -> np.ndarray:
    """Draw a subtle normalized [0.0..1.0] grid directly on the image.

    The image itself is the coordinate frame: there is no padding and no border, so a
    normalized point maps directly to the pixels the agent sees. No numbers are drawn;
    computer-use style agents localize against the same frame they receive.
    - Solid lines every 0.2, dashed lines every 0.1, short ticks every 0.05.
    """
    h, w = canvas.shape[:2]
    if h < 32 or w < 32:
        return canvas

    dark_overlay = canvas.copy()
    light_overlay = canvas.copy()
    dark_color = (15, 23, 42)
    major_color = (248, 250, 252)
    minor_color = (226, 234, 244)
    major = (0.2, 0.4, 0.6, 0.8)
    minor = (0.1, 0.3, 0.5, 0.7, 0.9)

    for frac in minor:
        px = max(1, min(w - 2, int(round(frac * w))))
        py = max(1, min(h - 2, int(round(frac * h))))
        _draw_dashed_line(dark_overlay, (px, 0), (px, h - 1), dark_color, thickness=2, dash_px=6, gap_px=5)
        _draw_dashed_line(dark_overlay, (0, py), (w - 1, py), dark_color, thickness=2, dash_px=6, gap_px=5)
        _draw_dashed_line(light_overlay, (px, 0), (px, h - 1), minor_color, thickness=1, dash_px=6, gap_px=5)
        _draw_dashed_line(light_overlay, (0, py), (w - 1, py), minor_color, thickness=1, dash_px=6, gap_px=5)

    for frac in major:
        px = max(1, min(w - 2, int(round(frac * w))))
        py = max(1, min(h - 2, int(round(frac * h))))
        cv2.line(dark_overlay, (px, 0), (px, h - 1), dark_color, 2, cv2.LINE_AA)
        cv2.line(dark_overlay, (0, py), (w - 1, py), dark_color, 2, cv2.LINE_AA)
        cv2.line(light_overlay, (px, 0), (px, h - 1), major_color, 1, cv2.LINE_AA)
        cv2.line(light_overlay, (0, py), (w - 1, py), major_color, 1, cv2.LINE_AA)

    # Edge ticks every 0.05, longer on the 0.1 lines.
    for step in range(1, 20):
        frac = step * 0.05
        px = max(1, min(w - 2, int(round(frac * w))))
        py = max(1, min(h - 2, int(round(frac * h))))
        tlen = 10 if step % 2 == 0 else 5
        cv2.line(light_overlay, (px, 0), (px, min(h - 1, tlen)), major_color, 1, cv2.LINE_AA)
        cv2.line(light_overlay, (px, max(0, h - 1 - tlen)), (px, h - 1), major_color, 1, cv2.LINE_AA)
        cv2.line(light_overlay, (0, py), (min(w - 1, tlen), py), major_color, 1, cv2.LINE_AA)
        cv2.line(light_overlay, (max(0, w - 1 - tlen), py), (w - 1, py), major_color, 1, cv2.LINE_AA)

    # Center (0.5, 0.5) cross, the visual symmetry anchor.
    cx, cy = w // 2, h // 2
    cv2.line(dark_overlay, (cx - 8, cy), (cx + 8, cy), dark_color, 2, cv2.LINE_AA)
    cv2.line(dark_overlay, (cx, cy - 8), (cx, cy + 8), dark_color, 2, cv2.LINE_AA)
    cv2.line(light_overlay, (cx - 8, cy), (cx + 8, cy), major_color, 1, cv2.LINE_AA)
    cv2.line(light_overlay, (cx, cy - 8), (cx, cy + 8), major_color, 1, cv2.LINE_AA)

    cv2.addWeighted(dark_overlay, 0.22, canvas, 0.78, 0.0, canvas)
    cv2.addWeighted(light_overlay, 0.40, canvas, 0.60, 0.0, canvas)
    return canvas


def _classify_offscreen_direction(dx: float, dy: float) -> str | None:
    """Map a normalized offset from frame center `(dx, dy)` to an 8-way screen direction."""
    if math.hypot(dx, dy) < 0.04:
        return None
    ang = math.degrees(math.atan2(dy, dx))
    if -22.5 <= ang < 22.5:
        return "right"
    if 22.5 <= ang < 67.5:
        return "down-right"
    if 67.5 <= ang < 112.5:
        return "down"
    if 112.5 <= ang < 157.5:
        return "down-left"
    if ang >= 157.5 or ang < -157.5:
        return "left"
    if -157.5 <= ang < -112.5:
        return "up-left"
    if -112.5 <= ang < -67.5:
        return "up"
    return "up-right"


def _draw_offscreen_pointer(
    canvas: np.ndarray,
    last_seen_center_norm: tuple[float, float],
    color: tuple[int, int, int],
) -> None:
    """Draw a directional edge arrow pointing toward where a tracked target went off-screen."""
    h, w = canvas.shape[:2]
    cx, cy = 0.5 * float(w), 0.5 * float(h)
    dx = float(last_seen_center_norm[0]) - 0.5
    dy = float(last_seen_center_norm[1]) - 0.5
    mag = math.hypot(dx, dy)
    if mag < 0.04:
        return
    ux, uy = dx / mag, dy / mag

    # Keep the arrow inside the frame and clear of the top/bottom status pills.
    pad_x = max(24.0, 0.06 * float(w))
    pad_top = max(46.0, 0.12 * float(h))
    pad_bot = max(50.0, 0.14 * float(h))

    tx = ((float(w) - pad_x - cx) / ux) if ux > 1e-6 else ((pad_x - cx) / ux) if ux < -1e-6 else 1e9
    ty = ((float(h) - pad_bot - cy) / uy) if uy > 1e-6 else ((pad_top - cy) / uy) if uy < -1e-6 else 1e9
    t = max(0.0, min(tx, ty))
    tip_x = cx + ux * t
    tip_y = cy + uy * t

    # Subtle dashed guide from center toward the edge arrow
    tail_dist = max(0.0, t - 26.0)
    if tail_dist > 22.0:
        tether = canvas.copy()
        _draw_dashed_line(
            tether,
            (int(round(cx + ux * 16.0)), int(round(cy + uy * 16.0))),
            (int(round(cx + ux * tail_dist)), int(round(cy + uy * tail_dist))),
            color,
            thickness=1,
            dash_px=6,
            gap_px=6,
        )
        cv2.addWeighted(tether, 0.48, canvas, 0.52, 0.0, canvas)

    # Crisp chevron/arrow polygon pointing along (ux, uy)
    px, py = -uy, ux  # perpendicular unit vector
    arrow_len = 20.0
    wing_half = 11.0
    notch_len = 13.0
    pts = np.array(
        [
            [int(round(tip_x)), int(round(tip_y))],
            [int(round(tip_x - ux * arrow_len + px * wing_half)), int(round(tip_y - uy * arrow_len + py * wing_half))],
            [int(round(tip_x - ux * notch_len)), int(round(tip_y - uy * notch_len))],
            [int(round(tip_x - ux * arrow_len - px * wing_half)), int(round(tip_y - uy * arrow_len - py * wing_half))],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(canvas, [pts], color, cv2.LINE_AA)
    cv2.polylines(canvas, [pts], True, (15, 23, 42), 2, cv2.LINE_AA)


def render_hud_frame(
    bgr_frame: np.ndarray,
    target: TrackedTarget | None = None,
    *,
    phase: str = "idle",
    note: str = "",
    spotter_label: str = "",
    smoothed_bbox_xyxy: Sequence[float] | None = None,
    lock_anim_frame: int = 8,
    coord_grid: bool = False,
    show_status: bool = True,
) -> np.ndarray:
    """Render a minimal HUD: thin corner marks on the target and one small status line.

    The subject is never covered by a filled box, mask tint, center dot or tether. Agent
    snapshots pass ``show_status=False`` and keep only the thin corner marks, because the
    metadata already carries the track id, distance and confidence. The live video overlay
    keeps one compact corner status line; it moves to another corner if it would cover the box.
    Completely clean raw video when ``phase == 'idle'``, ``target is None`` and ``coord_grid`` is
    False. An out-of-view target hides the box and draws only an edge pointer plus, for the live
    overlay, one status line.
    """
    norm_phase = (phase or "idle").strip().lower()
    if norm_phase == "idle" and target is None and not coord_grid:
        return bgr_frame.copy()

    canvas = bgr_frame.copy()
    if coord_grid:
        draw_coord_grid(canvas)

    h, w = canvas.shape[:2]
    target_health = target.health if target is not None else "healthy"
    eff_phase = (
        "out_of_view"
        if (target is not None and not target.visible and norm_phase not in {"blocked", "stalled", "override"})
        else norm_phase
    )
    color = _state_color(eff_phase, target_health)

    if target is not None and target.visible and (smoothed_bbox_xyxy is not None or target.bbox_xyxy is not None):
        raw_box = smoothed_bbox_xyxy if smoothed_bbox_xyxy is not None else target.bbox_xyxy
        x1, y1, x2, y2 = (float(raw_box[0]), float(raw_box[1]), float(raw_box[2]), float(raw_box[3]))
        margin = 2
        ax1 = max(1, int(round(x1)) - margin)
        ay1 = max(1, int(round(y1)) - margin)
        ax2 = min(w - 2, int(round(x2)) + margin)
        ay2 = min(h - 2, int(round(y2)) + margin)
        _draw_corner_brackets(
            canvas,
            ax1,
            ay1,
            ax2,
            ay2,
            color,
            thickness=1,
            tint_alpha=0.0,
            arm_px=10,
        )

        if show_status:
            desc_short = target.description.strip()
            if len(desc_short) > 20:
                desc_short = desc_short[:17] + "..."
            parts = [norm_phase.upper() if norm_phase != "idle" else "LOCKED"]
            parts.append(f"#{target.track_id} {desc_short}".strip())
            if target.distance_m is not None:
                parts.append(f"{target.distance_m:.1f}m")
            parts.append(f"{int(round(max(0.0, min(1.0, target.tracking_score)) * 100))}%")
            status = "  ".join(parts)
            if note:
                status += f"  · {note[:24]}"
            _draw_status_line(
                canvas,
                status,
                color,
                avoid=(ax1, ay1, ax2, ay2),
                prefer="top_left",
            )
    elif target is not None and not target.visible:
        lsc = getattr(target, "last_seen_center_norm", None)
        off_dir = getattr(target, "offscreen_direction", None)
        lsb = getattr(target, "last_seen_bearing_deg", None)
        if lsc is not None:
            _draw_offscreen_pointer(canvas, lsc, _COLOR_AMBER)
        if show_status:
            if off_dir:
                dir_lbl = str(off_dir).upper()
                if lsb is not None:
                    oov_text = f"TARGET OUT OF VIEW  ·  {dir_lbl} ({float(lsb):+.0f}°)"
                else:
                    oov_text = f"TARGET OUT OF VIEW  ·  {dir_lbl}"
            else:
                oov_text = "TARGET OUT OF VIEW  ·  WAITING"
            _draw_status_line(canvas, oov_text, _COLOR_AMBER, prefer="bottom_left")
    elif show_status and norm_phase != "idle":
        status = norm_phase.upper()
        if spotter_label:
            status += f"  ·  {spotter_label[:26]}"
        _draw_status_line(canvas, status, color, prefer="top_left")

    return canvas


def draw_oracle_marks(canvas: np.ndarray, marks: Sequence[Any], *, skip_entity: int | None = None) -> None:
    """Thin GTA game-truth boxes in their state colour (seen, unseen, cached, lost), labelled
    with class and state; ``skip_entity`` (the locked target, which the HUD draws) is left out."""
    from horus.perception.oracle import STATE_BGR

    h, w = canvas.shape[:2]
    for mark in marks:
        if mark.bbox is None or mark.entity_id == skip_entity:
            continue
        x1, y1, x2, y2 = (int(round(v)) for v in mark.bbox)
        x1, x2 = max(0, min(w - 1, x1)), max(0, min(w - 1, x2))
        y1, y2 = max(0, min(h - 1, y1)), max(0, min(h - 1, y2))
        color = STATE_BGR[mark.state]
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
        cv2.putText(
            canvas, f"{mark.class_name} {mark.state}", (x1 + 2, max(10, y1 - 3)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA,
        )


def render_hud_jpeg(
    bgr_frame: np.ndarray,
    target_or_objects: TrackedTarget | Sequence[TrackedTarget] | None = None,
    *,
    phase: str = "idle",
    note: str = "",
    spotter_label: str = "",
    smoothed_bbox_xyxy: Sequence[float] | None = None,
    lock_anim_frame: int = 8,
    coord_grid: bool = False,
    show_status: bool = True,
    quality: int = 85,
    **_: Any,
) -> bytes:
    """Render the live HUD onto `bgr_frame` and encode JPEG."""
    target: TrackedTarget | None
    if isinstance(target_or_objects, TrackedTarget):
        target = target_or_objects
    elif isinstance(target_or_objects, (list, tuple)):
        target = target_or_objects[0] if target_or_objects else None
    else:
        target = None

    canvas = render_hud_frame(
        bgr_frame,
        target,
        phase=phase,
        note=note,
        spotter_label=spotter_label,
        smoothed_bbox_xyxy=smoothed_bbox_xyxy,
        lock_anim_frame=target.lock_anim_frame if target is not None and smoothed_bbox_xyxy is None else lock_anim_frame,
        coord_grid=coord_grid,
        show_status=show_status,
    )
    ok, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("Failed to encode HUD JPEG")
    return buf.tobytes()


def render_target_snapshot_jpeg(
    bgr_frame: np.ndarray,
    target: TrackedTarget | None,
    *,
    phase: str = "locked",
    note: str = "",
    coord_grid: bool = False,
    show_status: bool = False,
    quality: int = 85,
) -> bytes:
    """Render an agent snapshot with only thin target marks and no text over the subject."""
    eff_phase = phase if target is not None or phase != "idle" else "idle"
    if target is not None and not target.visible and eff_phase == "locked":
        eff_phase = "out_of_view"
    return render_hud_jpeg(
        bgr_frame,
        target,
        phase=eff_phase,
        note=note,
        lock_anim_frame=8,
        coord_grid=coord_grid,
        show_status=show_status,
        quality=quality,
    )


def render_depth_measurements_jpeg(
    bgr_frame: np.ndarray,
    measurements: Sequence[Mapping[str, Any]],
    *,
    bbox_measurement: Mapping[str, Any] | None = None,
    between_points: Mapping[str, Any] | None = None,
    coord_grid: bool = False,
    quality: int = 85,
) -> bytes:
    """Render Depth Anything V2 point/bbox distance markers and optional 3D separation overlay."""
    canvas = bgr_frame.copy()
    if coord_grid:
        draw_coord_grid(canvas)
    h, w = canvas.shape[:2]

    if isinstance(bbox_measurement, Mapping):
        bbox_norm = bbox_measurement.get("bbox_norm")
        dist_m = bbox_measurement.get("distance_m")
        if isinstance(bbox_norm, (list, tuple)) and len(bbox_norm) == 4 and dist_m is not None:
            bx1 = max(1, min(w - 2, int(round(float(bbox_norm[0]) * w))))
            by1 = max(1, min(h - 2, int(round(float(bbox_norm[1]) * h))))
            bx2 = max(bx1 + 2, min(w - 1, int(round(float(bbox_norm[2]) * w))))
            by2 = max(by1 + 2, min(h - 1, int(round(float(bbox_norm[3]) * h))))
            _draw_corner_brackets(
                canvas, bx1, by1, bx2, by2, _COLOR_CYAN, thickness=1, arm_px=10
            )
            _draw_outlined_text(
                canvas,
                f"BOX {float(dist_m):.2f}m",
                bx1,
                max(12, by1 - 6),
                _COLOR_CYAN,
                font_scale=0.42,
            )

    if (
        isinstance(between_points, Mapping)
        and between_points.get("distance_3d_m") is not None
        and len(measurements) >= 2
    ):
        pt0 = measurements[0].get("point_norm")
        pt1 = measurements[1].get("point_norm")
        if isinstance(pt0, (list, tuple)) and isinstance(pt1, (list, tuple)) and len(pt0) == 2 and len(pt1) == 2:
            p0 = (max(0, min(w - 1, int(round(float(pt0[0]) * (w - 1))))), max(0, min(h - 1, int(round(float(pt0[1]) * (h - 1))))))
            p1 = (max(0, min(w - 1, int(round(float(pt1[0]) * (w - 1))))), max(0, min(h - 1, int(round(float(pt1[1]) * (h - 1))))))
            cv2.line(canvas, p0, p1, _COLOR_SKY, 1, cv2.LINE_AA)
            mx = int(round(0.5 * (p0[0] + p1[0])))
            my = int(round(0.5 * (p0[1] + p1[1])))
            _draw_outlined_text(
                canvas,
                f"{float(between_points['distance_3d_m']):.2f}m",
                mx + 6,
                max(12, my - 6),
                _COLOR_SKY,
                font_scale=0.42,
            )

    for m in measurements:
        if not isinstance(m, Mapping):
            continue
        pt = m.get("point_norm")
        if not isinstance(pt, (list, tuple)) or len(pt) != 2:
            continue
        px = max(0, min(w - 1, int(round(float(pt[0]) * (w - 1)))))
        py = max(0, min(h - 1, int(round(float(pt[1]) * (h - 1)))))
        color = _COLOR_EMERALD if m.get("distance_m") is not None else _COLOR_ROSE
        cv2.circle(canvas, (px, py), 3, color, 1, cv2.LINE_AA)
        cv2.line(canvas, (max(0, px - 7), py), (min(w - 1, px + 7), py), color, 1, cv2.LINE_AA)
        cv2.line(canvas, (px, max(0, py - 7)), (px, min(h - 1, py + 7)), color, 1, cv2.LINE_AA)
        label = str(m.get("label") or "P")
        dist_val = m.get("distance_m")
        pill_text = f"{label}: {float(dist_val):.2f}m" if dist_val is not None else f"{label}: N/A"
        _draw_outlined_text(
            canvas,
            pill_text,
            px + 9,
            max(12, py - 6),
            color,
            font_scale=0.42,
        )

    ok, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("Failed to encode depth measurement JPEG")
    return buf.tobytes()


def _heading_cardinal(heading_deg: float) -> str:
    dirs = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
    idx = int(round((heading_deg % 360.0) / 45.0)) % 8
    return dirs[idx]


def build_compass_panorama(
    views: Sequence[tuple[float, float, np.ndarray, float | None]],
    *,
    quality: int = 85,
) -> bytes:
    """Stitch up to 4 `(heading_deg, rel_deg, bgr_frame, clearance_m)` frames into a 1280x960 2x2 JPEG grid.

    The tiles stay at the camera's 640x480 resolution (instead of 480x270) so a person or object
    that is small in a wide frame is still recognizable when the agent inspects the panorama.
    """
    tile_w, tile_h = 640, 480
    canvas = np.full((tile_h * 2, tile_w * 2, 3), 18, dtype=np.uint8)

    for idx in range(min(4, len(views))):
        heading_deg, rel_deg, bgr, clearance_m = views[idx]
        row, col = divmod(idx, 2)
        y0, x0 = row * tile_h, col * tile_w
        if bgr is not None and bgr.size > 0:
            tile = cv2.resize(bgr, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        else:
            tile = np.full((tile_h, tile_w, 3), 24, dtype=np.uint8)

        clear_txt = f"{clearance_m:.1f}m" if clearance_m is not None else "clear n/a"
        border = _COLOR_ROSE if (clearance_m is not None and clearance_m < 1.8) else _COLOR_SKY
        card = _heading_cardinal(heading_deg)
        badge = f"{rel_deg:+.0f}° ({heading_deg % 360:.0f} {card})  {clear_txt}"
        _draw_outlined_text(tile, badge, 10, 22, border, font_scale=0.42)
        canvas[y0 : y0 + tile_h, x0 : x0 + tile_w] = tile

    cv2.line(canvas, (tile_w, 0), (tile_w, tile_h * 2), (51, 65, 85), 1)
    cv2.line(canvas, (0, tile_h), (tile_w * 2, tile_h), (51, 65, 85), 1)

    ok, buf = cv2.imencode(".jpg", canvas, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("Failed to encode 2x2 compass panorama JPEG")
    return buf.tobytes()


def preprocess_depth_tensor(bgr_frame: np.ndarray, *, target_size: int = 518) -> Any:
    """Fast offline image preprocessing matching DepthAnythingV2 DPTImageProcessor."""
    import torch

    h, w = bgr_frame.shape[:2]
    scale = float(target_size) / float(min(h, w))
    new_h = max(14, int(round(h * scale / 14.0)) * 14)
    new_w = max(14, int(round(w * scale / 14.0)) * 14)
    if max(new_h, new_w) > int(target_size * 1.4):
        s2 = float(target_size) / float(max(h, w))
        new_h = max(14, int(round(h * s2 / 14.0)) * 14)
        new_w = max(14, int(round(w * s2 / 14.0)) * 14)
    rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    arr = resized.astype(np.float32) / 255.0
    arr = (arr - _IMAGENET_MEAN) / _IMAGENET_STD
    tensor = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0)
    return tensor


class VisionEngine:
    """Track a target from camera images or GTA game truth and estimate clearance, when available."""

    def __init__(
        self,
        *,
        environment_mode: Literal["indoor", "outdoor"] = "indoor",
        models_dir: str | None = None,
        sam2_size: str = DEFAULT_SAM2_SIZE,
        depth_stride: int | None = None,
        keep_both_depth: bool | None = None,
        hfov_deg: float = 114.6,
        device: str | None = None,
        tracker_factory: Callable[[], Any] | None = None,
        oracle_feed: OracleFeed | None = None,
        load_depth: bool | None = None,
        event_callback: Callable[[str, str, dict[str, Any]], None] | None = None,
        attitude_provider: Callable[[], tuple[float | None, float | None, float | None]] | None = None,
        pose_provider: Callable[[], tuple[float, float, float] | None] | None = None,
        video_buffer: Any | None = None,
    ) -> None:
        self._models_dir = resolve_autonomy_models_dir(models_dir)
        self._sam2_size = normalize_sam2_size(sam2_size)
        self._environment: Literal["indoor", "outdoor"] = (
            "outdoor" if str(environment_mode).strip().lower() == "outdoor" else "indoor"
        )
        self._depth_stride = max(
            1,
            int(depth_stride if depth_stride is not None else os.environ.get("HORUS_DEPTH_STRIDE", "3")),
        )
        # Depth view color range in metres. 0 means the loaded model's configured max_depth
        # (20 m indoor / 80 m outdoor by default), so the label always matches the model.
        view_range_env = os.environ.get("HORUS_DEPTH_VIEW_RANGE_M", "").strip()
        try:
            self._depth_view_range_m = max(0.0, float(view_range_env)) if view_range_env else 0.0
        except ValueError:
            self._depth_view_range_m = 0.0
        env_keep_both = os.environ.get("HORUS_DEPTH_KEEP_BOTH", "true").strip().lower()
        self._keep_both = (
            bool(keep_both_depth)
            if keep_both_depth is not None
            else env_keep_both not in {"0", "false", "no"}
        )
        self._hfov_deg = float(hfov_deg)
        self._device = device or "cuda:0"
        self.uses_oracle = oracle_feed is not None
        self._oracle_feed = oracle_feed
        self._tracker_factory = tracker_factory
        if oracle_feed is not None and tracker_factory is None:
            self._tracker_factory = lambda: OracleTracker(oracle_feed)
        self._load_depth_enabled = not self.uses_oracle if load_depth is None else bool(load_depth)
        self._event_callback = event_callback
        self._attitude_provider = attitude_provider
        self._pose_provider = pose_provider
        self._video_buffer = video_buffer
        self._suspended_for_offload = False
        self._depth_calibrator = DepthScaleCalibrator()

        self._lock = threading.RLock()
        self._model_lock = threading.RLock()
        self._depth_lock = threading.RLock()
        self._frame_lock = threading.Lock()
        self._frame_event = threading.Event()
        self._pending_frame: tuple[
            int,
            float,
            np.ndarray,
            int | None,
            tuple[float | None, float | None, float | None] | None,
            tuple[float, float, float] | None,
        ] | None = None

        self._depth_models: dict[str, tuple[Any, float]] = {}
        self._depth_residency_mode = "unloaded"
        self._depth_executor: ThreadPoolExecutor | None = None
        self._depth_future: Future[tuple[str, np.ndarray | None, np.ndarray | None]] | None = None
        self._models_loaded = False

        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None
        self._latest_snapshot: VisionSnapshot | None = None
        self._latest_live_frame: LiveFrame | None = None
        self._live_times: deque[float] = deque(maxlen=30)
        self._last_raw_depth_map: np.ndarray | None = None
        self._last_depth_map: np.ndarray | None = None
        self._recent_frames: deque[VisionSnapshot] = deque(maxlen=12)
        # Frames actually returned to an agent. The live ring holds <1 s at 30 fps, while an
        # agent needs the exact inspected frame seconds later when it calls lock_target.
        # Each entry also retains the full snapshot when the frame was pinned while it was
        # the latest snapshot, so its capture attitude/pose/oracle candidates survive alongside the pixels.
        self._pinned_frames: deque[
            tuple[int, float, np.ndarray, np.ndarray | None, VisionSnapshot | None]
        ] = deque(maxlen=8)
        self._frame_counter = 0

        self._vision_times: deque[float] = deque(maxlen=30)
        self._depth_times: deque[float] = deque(maxlen=20)
        self._last_latency_ms = 0.0
        # One rendered depth JPEG per depth update: the depth view polls faster than depth
        # inference completes, so the same map is never colorized and encoded twice.
        self._depth_jpeg_cache: tuple[float, bytes, dict[str, Any]] | None = None
        # Bumped for every harvested depth map, so the depth stream can skip identical frames.
        self._depth_seq = 0

        # Single-target tracking state
        self._tracker: Any | None = None
        self._track_seq = 0
        self._locked_target: TrackedTarget | None = None
        self._out_of_view_since: float | None = None
        self._last_visible_center_norm: tuple[float, float] | None = None
        self._last_visible_bearing_deg: float | None = None
        self._last_visible_vel_norm: tuple[float, float] | None = None
        self._last_visible_ts: float | None = None
        self._last_visible_world_yaw: float | None = None
        self._last_visible_nose_yaw: float | None = None
        self._last_visible_world_pitch: float | None = None
        self._last_visible_world_pos: tuple[float, float, float] | None = None
        self._last_ram_slots = 0
        self._last_drm_slots = 0

        # HUD animation & EMA smoothing state
        self._hud_phase: str = "idle"
        self._hud_note: str = ""
        self._ema_bbox: tuple[float, float, float, float] | None = None
        self._lock_anim_frame: int = 1

    @property
    def environment_mode(self) -> Literal["indoor", "outdoor"]:
        with self._lock:
            return self._environment

    @property
    def sam2_size(self) -> str:
        with self._lock:
            return self._sam2_size

    @property
    def depth_residency_mode(self) -> str:
        with self._lock:
            return self._depth_residency_mode

    @property
    def tracker_name(self) -> str:
        return "oracle" if self.uses_oracle else f"DAM4SAM ({self._sam2_size})"

    def _build_tracker(self) -> Any:
        if self._tracker_factory is not None:
            return self._tracker_factory()
        from horus.autonomy.dam4sam_tracker import Dam4SamTracker

        return Dam4SamTracker(
            models_dir=self._models_dir,
            sam2_size=self._sam2_size,
            device=self._device,
        )

    def load_models(self) -> dict[str, Any]:
        """Load the tracker and, if enabled, offline Depth Anything V2 models."""
        with self._model_lock:
            if self._tracker is None:
                self._tracker = self._build_tracker()
            if hasattr(self._tracker, "load"):
                self._tracker.load()

            self._depth_models.clear()
            if self._load_depth_enabled:
                try:
                    self._load_depth_models()
                except Exception as exc:
                    self._disable_optional_depth(exc)
            else:
                self._depth_residency_mode = "disabled"

            if self._load_depth_enabled and self._depth_executor is None:
                self._depth_executor = ThreadPoolExecutor(
                    max_workers=1, thread_name_prefix="horus-autonomy-depth"
                )

            self._models_loaded = True
            return {
                "device": self._device,
                "tracker": self.tracker_name,
                "sam2_size": self._sam2_size,
                "depth_residency_mode": self._depth_residency_mode,
                "loaded_depth_envs": sorted(self._depth_models.keys()),
                "vram": cuda_vram_mb(enabled=not self.uses_oracle or self._load_depth_enabled),
            }

    def _load_depth_models(self) -> None:
        import torch

        if not torch.cuda.is_available() and str(self._device).startswith("cuda"):
            raise RuntimeError("CUDA GPU is required for Depth Anything V2 Metric Small")
        if str(self._device).startswith("cuda"):
            torch.cuda.init()
            torch.cuda.reset_peak_memory_stats(0)

        envs_to_load = ("indoor", "outdoor") if self._keep_both else (self._environment,)
        for env in envs_to_load:
            self._load_depth_for_environment(env)

        vram = cuda_vram_mb()
        if self._keep_both and len(self._depth_models) > 1 and vram["peak_mb"] >= _VRAM_BUDGET_MB:
            other = "outdoor" if self._environment == "indoor" else "indoor"
            logger.warning(
                "Peak CUDA VRAM %.1f MB exceeded %.1f MB with both depth models; falling back to swap-on-switch",
                vram["peak_mb"],
                _VRAM_BUDGET_MB,
            )
            self._depth_models.pop(other, None)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self._keep_both = False
        self._depth_residency_mode = "both_resident" if len(self._depth_models) > 1 else "swap_on_switch"

    def _load_depth_for_environment(self, env: Literal["indoor", "outdoor"]) -> None:
        path = resolve_depth_model_path(env, self._models_dir)
        if path is None:
            raise FileNotFoundError(f"{env} Depth Anything V2 model missing in {self._models_dir}")
        self._depth_models[env] = load_depth_model_offline(
            path, env, self._device, fp16=str(self._device).startswith("cuda")
        )

    def _disable_optional_depth(self, exc: Exception) -> None:
        if not self.uses_oracle:
            raise exc
        logger.warning("Depth unavailable; continuing with GTA game truth: %s", exc)
        self._load_depth_enabled = False
        self._depth_models.clear()
        self._last_depth_map = self._last_raw_depth_map = None
        self._depth_residency_mode = "disabled"

    def start(self) -> None:
        if self._worker is not None and self._worker.is_alive():
            return
        if not self._models_loaded:
            self.load_models()
        self._stop_event.clear()
        self._worker = threading.Thread(target=self._vision_loop, name="horus-autonomy-vision", daemon=True)
        self._worker.start()

    def unload(self) -> dict[str, float]:
        """Stop worker thread and unload CUDA tracker + depth models, verifying VRAM drop."""
        uses_cuda = not self.uses_oracle or self._load_depth_enabled
        before = cuda_vram_mb(enabled=uses_cuda)
        self._stop_event.set()
        self._frame_event.set()
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=2.0)
        self._worker = None

        executor, self._depth_executor = self._depth_executor, None
        if executor is not None:
            executor.shutdown(wait=True)
        self._depth_future = None

        with self._model_lock:
            self.clear_lock()
            if self._tracker is not None and hasattr(self._tracker, "unload"):
                try:
                    self._tracker.unload()
                except Exception:
                    pass
            self._tracker = None
            with self._depth_lock:
                self._depth_models.clear()
            self._depth_residency_mode = "unloaded"
            self._models_loaded = False
            self._last_raw_depth_map = None
            self._last_depth_map = None
            self._depth_jpeg_cache = None
            self._latest_snapshot = None
            self._recent_frames.clear()
            self._pinned_frames.clear()
            self._latest_live_frame = None
            self._live_times.clear()

        gc.collect()
        if uses_cuda:
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(0)
            except Exception:
                pass
        after = cuda_vram_mb(enabled=uses_cuda)
        return {
            "vram_before_mb": before["allocated_mb"],
            "vram_after_mb": after["allocated_mb"],
        }

    def suspend_gpu_models(self) -> dict[str, float] | None:
        """Unload GPU models temporarily for cooperative VRAM sharing (e.g. Molmo3 offload)."""
        if self.uses_oracle and not self._load_depth_enabled:
            return None
        if not self._models_loaded and self._worker is None:
            return None
        self._suspended_for_offload = True
        return self.unload()

    def resume_gpu_models(self) -> bool:
        """Reload GPU models after a cooperative VRAM offload if previously suspended."""
        if not self._suspended_for_offload:
            return False
        self._suspended_for_offload = False
        self.start()
        return True

    def set_sam2_size(self, sam2_size: str) -> str:
        """Switch SAM 2.1 tracker size (hot-swaps tracker cleanly if models are loaded)."""
        norm = normalize_sam2_size(sam2_size)
        with self._model_lock:
            if norm == self._sam2_size:
                return norm
            if self.uses_oracle:
                self._sam2_size = norm
                return norm
            self.clear_lock()
            if self._tracker is not None and hasattr(self._tracker, "unload"):
                try:
                    self._tracker.unload()
                except Exception:
                    pass
            self._tracker = None
            self._sam2_size = norm
            if self._models_loaded:
                self._tracker = self._build_tracker()
                if hasattr(self._tracker, "load"):
                    self._tracker.load()
            return norm

    def set_environment_mode(self, mode: Literal["indoor", "outdoor"]) -> str:
        target: Literal["indoor", "outdoor"] = (
            "outdoor" if str(mode).strip().lower() == "outdoor" else "indoor"
        )
        with self._model_lock:
            changed = target != self._environment
            self._environment = target
            if changed:
                self._last_raw_depth_map = None
                self._last_depth_map = None
                self._depth_jpeg_cache = None
            if not self._models_loaded or not self._load_depth_enabled:
                return target
            if target not in self._depth_models:
                with self._depth_lock:
                    for k in list(self._depth_models.keys()):
                        if k != target:
                            self._depth_models.pop(k, None)
                    gc.collect()
                    try:
                        import torch

                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                    except Exception:
                        pass
                    try:
                        self._load_depth_for_environment(target)
                    except Exception as exc:
                        self._disable_optional_depth(exc)
                    else:
                        self._depth_residency_mode = "swap_on_switch"
        return target

    def set_hud_state(self, phase: str, note: str = "") -> None:
        with self._lock:
            self._hud_phase = str(phase or "idle").strip().lower()
            self._hud_note = str(note or "").strip()

    def get_hud_state(self) -> tuple[str, str]:
        with self._lock:
            return self._hud_phase, self._hud_note

    def set_classes(self, base_classes: Sequence[str] | None) -> tuple[str, ...]:
        """No-op compatibility helper."""
        return tuple(str(c).strip().lower() for c in (base_classes or ()) if str(c).strip())

    def pin_frame(self, frame_id: int) -> bool:
        """Retain the frame an agent is inspecting so a later `lock_target(frame_id=...)` is exact."""
        fid = int(frame_id)
        now = time.monotonic()
        with self._lock:
            if any(p[0] == fid for p in self._pinned_frames):
                return True
            snap = self._latest_snapshot
            if snap is not None and int(snap.frame_id) == fid:
                self._pinned_frames.append((fid, now, snap.bgr_frame, snap.depth_map_m, snap))
                return True
            for recent in reversed(self._recent_frames):
                if isinstance(recent, VisionSnapshot):
                    if int(recent.frame_id) == fid:
                        self._pinned_frames.append((fid, now, recent.bgr_frame, recent.depth_map_m, recent))
                        return True
                else:
                    recent_id, _ts, bgr, depth = recent
                    if int(recent_id) == fid:
                        self._pinned_frames.append((fid, now, bgr, depth, None))
                        return True
        return False

    def get_frame_by_id(
        self, frame_id: int, max_age_s: float = 8.0, *, pinned_max_age_s: float = 90.0
    ) -> tuple[np.ndarray, np.ndarray | None] | None:
        """Look up a retained frame by `frame_id` (pinned agent snapshots first, then the live ring)."""
        fid = int(frame_id)
        now = time.monotonic()
        with self._lock:
            for recent_id, ts, bgr, depth, _snap in reversed(self._pinned_frames):
                if recent_id == fid and (now - ts) <= pinned_max_age_s:
                    return bgr, depth
            for recent in reversed(self._recent_frames):
                if isinstance(recent, VisionSnapshot):
                    if int(recent.frame_id) == fid and (now - recent.timestamp) <= max_age_s:
                        return recent.bgr_frame, recent.depth_map_m
                else:
                    recent_id, ts, bgr, depth = recent
                    if int(recent_id) == fid and (now - ts) <= max_age_s:
                        return bgr, depth
        return None

    def get_snapshot_by_id(
        self, frame_id: int, max_age_s: float = 8.0, *, pinned_max_age_s: float = 90.0
    ) -> VisionSnapshot | None:
        """Return the retained snapshot for `frame_id`, or None when it has expired."""
        fid = int(frame_id)
        now = time.monotonic()
        with self._lock:
            snap = self._latest_snapshot
            if snap is not None and int(snap.frame_id) == fid:
                return snap

            def _rebuild(ts: float, bgr: Any, depth: Any) -> VisionSnapshot:
                return VisionSnapshot(
                    frame_id=fid,
                    timestamp=float(ts),
                    bgr_frame=bgr,
                    locked_target=self._locked_target,
                    advisory_obstacle_m=None,
                    clearance_m=None,
                    depth_map_m=depth,
                    perception_latency_ms=0.0,
                    vision_fps=0.0,
                    depth_fps=0.0,
                    environment_mode=self._environment,
                )

            for recent_id, ts, bgr, depth, pinned_snap in reversed(self._pinned_frames):
                if recent_id == fid and (now - ts) <= pinned_max_age_s:
                    return pinned_snap if pinned_snap is not None else _rebuild(ts, bgr, depth)
            for recent in reversed(self._recent_frames):
                if isinstance(recent, VisionSnapshot):
                    if int(recent.frame_id) == fid and (now - recent.timestamp) <= max_age_s:
                        return recent
                else:
                    recent_id, ts, bgr, depth = recent
                    if int(recent_id) == fid and (now - ts) <= max_age_s:
                        return _rebuild(ts, bgr, depth)
        return None

    def calibrate_depth_from_rangefinder(
        self,
        rf_m: float,
        g_pitch_deg: float = 0.0,
        g_yaw_deg: float = 0.0,
    ) -> float:
        with self._lock:
            raw_map = self._last_raw_depth_map
            env = self._environment
        if raw_map is None:
            return self._depth_calibrator.scale_for(env, hfov_deg=self._hfov_deg)
        return self._depth_calibrator.update_from_rangefinder(
            env,
            rf_m,
            raw_depth_map=raw_map,
            g_pitch_deg=g_pitch_deg,
            g_yaw_deg=g_yaw_deg,
            hfov_deg=self._hfov_deg,
        )

    def calibrate_depth_from_motion(
        self,
        delta_along_ray_m: float,
        delta_raw_depth_m: float,
    ) -> float:
        with self._lock:
            snap = self._latest_snapshot
            env = self._environment
        h, w = snap.bgr_frame.shape[:2] if snap is not None else (480, 640)
        return self._depth_calibrator.update_from_motion_parallax(
            env,
            delta_along_ray_m,
            delta_raw_depth_m,
            width=w,
            height=h,
            hfov_deg=self._hfov_deg,
        )

    def _sample_capture_attitude(self) -> tuple[float | None, float | None, float | None]:
        if self._attitude_provider is None:
            return (None, None, None)
        try:
            att = self._attitude_provider()
            if att is None or len(att) != 3:
                return (None, None, None)
            return (
                None if att[0] is None else float(att[0]),
                None if att[1] is None else float(att[1]),
                None if att[2] is None else float(att[2]),
            )
        except Exception:
            return (None, None, None)

    def _sample_capture_pose(self) -> tuple[float, float, float] | None:
        if self._pose_provider is None:
            return None
        try:
            pose = self._pose_provider()
            if pose is None or len(pose) != 3:
                return None
            return (float(pose[0]), float(pose[1]), float(pose[2]))
        except Exception:
            return None

    def _project_world_target_to_screen(
        self,
        *,
        w: int,
        h: int,
        capture_attitude: tuple[float | None, float | None, float | None] | None,
        capture_pose: tuple[float, float, float] | None,
        only_offscreen: bool = True,
    ) -> tuple[tuple[float, float], float, str | None] | None:
        """Project last-seen world/gimbal target direction into the current camera frame.

        ``only_offscreen`` keeps the out-of-view pointer contract; the live
        HUD passes False to move the box between SAM updates (display only).
        """
        att = capture_attitude or (None, None, None)
        cur_hdg, cur_gp, cur_gy = att

        tgt_world_yaw: float | None = None
        tgt_nose_yaw: float | None = None
        tgt_world_pitch: float | None = None

        if self._last_visible_world_pos is not None and capture_pose is not None:
            tn, te, tu = self._last_visible_world_pos
            dn = tn - capture_pose[0]
            de = te - capture_pose[1]
            du = tu - capture_pose[2]
            rh = math.hypot(dn, de)
            if math.hypot(rh, du) > 0.15:
                tgt_world_yaw = wrap_angle_deg(math.degrees(math.atan2(de, dn)))
                tgt_world_pitch = math.degrees(math.atan2(du, rh))

        if tgt_world_yaw is None and self._last_visible_world_yaw is not None:
            tgt_world_yaw = self._last_visible_world_yaw
            tgt_world_pitch = self._last_visible_world_pitch if self._last_visible_world_pitch is not None else 0.0
        elif tgt_world_yaw is None and self._last_visible_nose_yaw is not None:
            tgt_nose_yaw = self._last_visible_nose_yaw
            tgt_world_pitch = self._last_visible_world_pitch if self._last_visible_world_pitch is not None else 0.0

        cam_gy = float(cur_gy) if cur_gy is not None else 0.0
        cam_pitch = float(cur_gp) if cur_gp is not None else 0.0

        rel_yaw_deg: float | None = None
        if tgt_world_yaw is not None and cur_hdg is not None:
            rel_yaw_deg = wrap_angle_deg(tgt_world_yaw - (float(cur_hdg) + cam_gy))
        elif tgt_nose_yaw is not None and (cur_gy is not None or cur_gp is not None):
            rel_yaw_deg = wrap_angle_deg(tgt_nose_yaw - cam_gy)

        if rel_yaw_deg is not None and tgt_world_pitch is not None:
            alpha = math.radians(rel_yaw_deg)
            theta_t = math.radians(tgt_world_pitch)
            theta_c = math.radians(cam_pitch)
            fwd_h = math.cos(theta_t) * math.cos(alpha)
            cam_right = math.cos(theta_t) * math.sin(alpha)
            up = math.sin(theta_t)
            cam_down = -(up * math.cos(theta_c) - fwd_h * math.sin(theta_c))
            cam_fwd = up * math.sin(theta_c) + fwd_h * math.cos(theta_c)

            tan_hx = max(1e-3, math.tan(math.radians(self._hfov_deg) * 0.5))
            tan_hy = max(1e-3, tan_hx * (float(h) / max(1.0, float(w))))
            if cam_fwd > 0.15:
                dx_norm = (cam_right / cam_fwd) / (2.0 * tan_hx)
                dy_norm = (cam_down / cam_fwd) / (2.0 * tan_hy)
            else:
                # Target is >= ~81 deg off-axis or behind camera; push strongly to the turn edge.
                rx = cam_right / tan_hx
                ry = cam_down / tan_hy
                rmag = math.hypot(rx, ry)
                if rmag < 1e-4:
                    dx_norm = 0.5 if rel_yaw_deg >= 0.0 else -0.5
                    dy_norm = 0.0
                else:
                    dx_norm = 0.5 * (rx / rmag)
                    dy_norm = 0.5 * (ry / rmag)

            cand = (
                max(-1.0, min(2.0, 0.5 + dx_norm)),
                max(-1.0, min(2.0, 0.5 + dy_norm)),
            )
            off_dir = _classify_offscreen_direction(cand[0] - 0.5, cand[1] - 0.5)
            if off_dir is not None or not only_offscreen:
                return (cand, rel_yaw_deg, off_dir)
            return None

        # Fallback when attitude/gimbal telemetry is unavailable: screen-space + velocity
        if self._last_visible_center_norm is not None:
            lx, ly = self._last_visible_center_norm
            if self._last_visible_vel_norm is not None:
                proj_x = max(0.0, min(1.0, lx + 0.25 * self._last_visible_vel_norm[0]))
                proj_y = max(0.0, min(1.0, ly + 0.25 * self._last_visible_vel_norm[1]))
                cand = (proj_x, proj_y)
            else:
                cand = (lx, ly)
            dx = cand[0] - 0.5
            dy = cand[1] - 0.5
            off_dir = _classify_offscreen_direction(dx, dy)
            if off_dir is not None or not only_offscreen:
                bearing, _ = pixel_offset_to_angles_deg(dx, dy, self._hfov_deg, w, h)
                return (cand, bearing, off_dir)
        return None

    def _build_target_from_step(
        self,
        *,
        track_id: int,
        description: str,
        step: Any,
        frame_shape: tuple[int, ...],
        depth_map: np.ndarray | None,
        raw_depth_map: np.ndarray | None = None,
        now: float,
        locked_at: float,
        lock_anim_frame: int,
        capture_attitude: tuple[float | None, float | None, float | None] | None = None,
        capture_pose: tuple[float, float, float] | None = None,
    ) -> TrackedTarget:
        h, w = max(1, int(frame_shape[0])), max(1, int(frame_shape[1]))
        self._last_ram_slots = int(getattr(step, "ram_slots", 0))
        self._last_drm_slots = int(getattr(step, "drm_slots", 0))
        obj_logit = None if self.uses_oracle else float(getattr(step, "object_score_logit", 0.0))
        entity_id = getattr(step, "entity_id", None) if self.uses_oracle else None
        visible = bool(getattr(step, "visible", False)) and getattr(step, "bbox_xyxy", None) is not None

        if visible:
            self._out_of_view_since = None
            raw_box = step.bbox_xyxy
            if self.uses_oracle:
                x1, y1, x2, y2 = raw_box
            else:
                x1 = max(0.0, min(float(w - 2), float(raw_box[0])))
                y1 = max(0.0, min(float(h - 2), float(raw_box[1])))
                x2 = max(x1 + 2.0, min(float(w), float(raw_box[2])))
                y2 = max(y1 + 2.0, min(float(h), float(raw_box[3])))
            cx_norm = 0.5 * (x1 + x2) / float(w)
            cy_norm = 0.5 * (y1 + y2) / float(h)
            area_frac = float(getattr(step, "area_frac", 0.0))
            if area_frac <= 0.0:
                area_frac = max(0.0, (x2 - x1) * (y2 - y1)) / max(1.0, float(w * h))
            bearing_deg, dy_deg = pixel_offset_to_angles_deg(cx_norm - 0.5, cy_norm - 0.5, self._hfov_deg, w, h)
            if self._last_visible_center_norm is not None and self._last_visible_ts is not None:
                dt = now - self._last_visible_ts
                if 1e-3 < dt < 1.0:
                    raw_vx = (cx_norm - self._last_visible_center_norm[0]) / dt
                    raw_vy = (cy_norm - self._last_visible_center_norm[1]) / dt
                    if self._last_visible_vel_norm is None:
                        self._last_visible_vel_norm = (raw_vx, raw_vy)
                    else:
                        self._last_visible_vel_norm = (
                            0.5 * raw_vx + 0.5 * self._last_visible_vel_norm[0],
                            0.5 * raw_vy + 0.5 * self._last_visible_vel_norm[1],
                        )
            else:
                self._last_visible_vel_norm = None
            self._last_visible_center_norm = (cx_norm, cy_norm)
            self._last_visible_bearing_deg = bearing_deg
            self._last_visible_ts = now
            mask = getattr(step, "mask", None)
            if self.uses_oracle:
                dist_m = step.distance_m
                raw_dist_m = None  # This range is not a depth-model reading.
            else:
                dist_m = sample_mask_depth(depth_map, mask)
                raw_dist_m = sample_mask_depth(raw_depth_map, mask) if raw_depth_map is not None else dist_m

            att = capture_attitude or (None, None, None)
            cap_hdg, cap_gp, cap_gy = att
            base_gy = float(cap_gy) if cap_gy is not None else 0.0
            base_gp = float(cap_gp) if cap_gp is not None else 0.0
            world_pitch = base_gp - dy_deg
            self._last_visible_world_pitch = world_pitch
            if cap_hdg is not None:
                world_yaw = wrap_angle_deg(float(cap_hdg) + base_gy + bearing_deg)
                self._last_visible_world_yaw = world_yaw
                self._last_visible_nose_yaw = None
                if dist_m is not None and dist_m > 0.2 and capture_pose is not None:
                    r_h = dist_m * math.cos(math.radians(world_pitch))
                    self._last_visible_world_pos = (
                        capture_pose[0] + r_h * math.cos(math.radians(world_yaw)),
                        capture_pose[1] + r_h * math.sin(math.radians(world_yaw)),
                        capture_pose[2] + dist_m * math.sin(math.radians(world_pitch)),
                    )
                else:
                    self._last_visible_world_pos = None
            else:
                self._last_visible_world_yaw = None
                self._last_visible_nose_yaw = wrap_angle_deg(base_gy + bearing_deg)
                self._last_visible_world_pos = None
            return TrackedTarget(
                track_id=track_id,
                description=description,
                bbox_norm=(x1 / float(w), y1 / float(h), x2 / float(w), y2 / float(h)),
                bbox_xyxy=(x1, y1, x2, y2),
                center_norm=(cx_norm, cy_norm),
                area_frac=area_frac,
                tracking_score=float(getattr(step, "tracking_score", 1.0)),
                distance_m=dist_m,
                raw_distance_m=raw_dist_m,
                bearing_deg=bearing_deg,
                locked_at=locked_at,
                health="healthy",
                tracker_state="tracking",
                visible=True,
                object_score_logit=obj_logit,
                out_of_view_since=None,
                mask=getattr(step, "mask", None),
                lock_anim_frame=lock_anim_frame,
                tracking_ok=True,
                entity_id=entity_id,
            )

        if self._out_of_view_since is None:
            self._out_of_view_since = now
        self._ema_bbox = None

        eff_center: tuple[float, float] | None = None
        off_dir: str | None = None
        last_bearing: float | None = None
        projected = self._project_world_target_to_screen(
            w=w,
            h=h,
            capture_attitude=capture_attitude,
            capture_pose=capture_pose,
        )
        if projected is not None:
            eff_center, last_bearing, off_dir = projected

        return TrackedTarget(
            track_id=track_id,
            description=description,
            bbox_norm=None if self.uses_oracle else (0.0, 0.0, 0.0, 0.0),
            bbox_xyxy=None if self.uses_oracle else (0.0, 0.0, 0.0, 0.0),
            center_norm=(0.5, 0.5),
            area_frac=0.0,
            tracking_score=0.0,
            distance_m=None,
            bearing_deg=0.0,
            locked_at=locked_at,
            health="out_of_view",
            tracker_state="out_of_view",
            visible=False,
            object_score_logit=obj_logit,
            out_of_view_since=self._out_of_view_since,
            mask=None,
            lock_anim_frame=lock_anim_frame,
            tracking_ok=False,
            last_seen_center_norm=eff_center,
            last_seen_bearing_deg=last_bearing,
            offscreen_direction=off_dir,
            entity_id=entity_id,
        )

    def lock_target(
        self,
        description: str,
        *,
        point_norm: tuple[float, float] | None = None,
        bbox_norm: tuple[float, float, float, float] | None = None,
        bgr_frame: np.ndarray | None = None,
        init_frame_bgr: np.ndarray | None = None,
        seed_snapshot: VisionSnapshot | None = None,
        candidate_id: int | None = None,
    ) -> TrackedTarget:
        """Lock using normalized coordinates, or a GTA candidate id from the seed image."""
        if candidate_id is not None and not self.uses_oracle:
            raise ValueError("Candidate ids are only available with Game truth (GTA)")
        if point_norm is None and bbox_norm is None and candidate_id is None:
            raise ValueError("Provide `point_norm` or `bbox_norm` to lock target")
        with self._model_lock, self._lock:
            snap = self._latest_snapshot
            latest_frame = snap.bgr_frame if snap is not None else None
            if bgr_frame is not None and not self.uses_oracle:
                latest_frame = bgr_frame
            if latest_frame is None:
                raise RuntimeError("No camera frame available to lock a target")

            if self._tracker is None:
                self._tracker = self._build_tracker()

            oracle_class = None
            seed_source = "prompt"
            seed_match_score: float | None = None
            seed_area_ratio: float | None = None
            seed_stale = False
            if self.uses_oracle:
                seed_frame = init_frame_bgr if init_frame_bgr is not None else bgr_frame
                if seed_snapshot is None:
                    if seed_frame is None or seed_frame is latest_frame:
                        seed_snapshot = snap
                    else:
                        seed_snapshot = next(
                            (s for s in reversed(self._recent_frames) if s.bgr_frame is seed_frame), None
                        )
                candidates = seed_snapshot.oracle_candidates if seed_snapshot is not None else None
                step = self._tracker.init_track(
                    candidates or (), point_norm=point_norm, bbox_norm=bbox_norm, candidate_id=candidate_id,
                )
                if step.entity_id is not None:
                    oracle_class = next(c.class_name for c in candidates or () if c.entity_id == step.entity_id)
                    if seed_snapshot is not None and seed_snapshot.bgr_frame is not latest_frame and snap is not None:
                        # Advance the same entity to the newest image; never re-seed at old coordinates.
                        step = self._tracker.track_frame(snap.oracle_candidates or ())
                        seed_source = "forward"
            else:
                seed_frame = init_frame_bgr if init_frame_bgr is not None else latest_frame
                step = self._tracker.init_track(
                    seed_frame,
                    point_norm=point_norm,
                    bbox_norm=bbox_norm,
                )
                init_area = float(getattr(step, "area_frac", 0.0) or 0.0)
                seed_bbox_xyxy = getattr(step, "bbox_xyxy", None)
                if init_frame_bgr is not None and init_frame_bgr is not latest_frame:
                    fwd_step = self._tracker.track_frame(latest_frame)
                    if getattr(fwd_step, "visible", False):
                        step = fwd_step
                        seed_source = "forward"
                        if init_area > 0.0:
                            seed_area_ratio = float(fwd_step.area_frac) / init_area
                            if seed_area_ratio >= 20.0 and float(fwd_step.area_frac) >= 0.02:
                                reloc = relocalize_target_template(
                                    seed_frame,
                                    latest_frame,
                                    bbox_xyxy=seed_bbox_xyxy,
                                    bbox_norm=bbox_norm,
                                    point_norm=point_norm,
                                    min_score=0.80,
                                )
                                if reloc is not None:
                                    rel_point, rel_bbox, rel_score = reloc
                                    re_step = self._tracker.init_track(
                                        latest_frame,
                                        point_norm=rel_point,
                                        bbox_norm=rel_bbox,
                                    )
                                    if getattr(re_step, "visible", False):
                                        step = re_step
                                        seed_source = "template"
                                        seed_match_score = rel_score
                                        seed_area_ratio = None
                    elif getattr(step, "visible", False):
                        reloc = relocalize_target_template(
                            seed_frame,
                            latest_frame,
                            bbox_xyxy=getattr(step, "bbox_xyxy", None),
                            bbox_norm=bbox_norm,
                            point_norm=point_norm,
                        )
                        if reloc is not None:
                            rel_point, rel_bbox, rel_score = reloc
                            re_step = self._tracker.init_track(
                                latest_frame,
                                point_norm=rel_point,
                                bbox_norm=rel_bbox,
                            )
                            if getattr(re_step, "visible", False):
                                step = re_step
                                seed_source = "template"
                                seed_match_score = rel_score
                        if seed_source != "template":
                            step = self._tracker.init_track(
                                latest_frame,
                                point_norm=point_norm,
                                bbox_norm=bbox_norm,
                            )
                            seed_source = "prompt_fallback"
                            seed_stale = True

            now = time.monotonic()
            self._track_seq += 1
            self._out_of_view_since = None if getattr(step, "visible", False) else now
            self._last_visible_center_norm = None
            self._last_visible_bearing_deg = None
            self._last_visible_vel_norm = None
            self._last_visible_ts = None
            self._last_visible_world_yaw = None
            self._last_visible_nose_yaw = None
            self._last_visible_world_pitch = None
            self._last_visible_world_pos = None
            self._lock_anim_frame = 1
            desc = str(description or "target").strip() or "target"
            if oracle_class is not None and desc == "target":
                desc = oracle_class
            cap_att = (
                (snap.capture_heading_deg, snap.capture_gimbal_pitch_deg, snap.capture_gimbal_yaw_deg)
                if snap is not None and (self.uses_oracle or (init_frame_bgr is None and bgr_frame is None))
                else self._sample_capture_attitude()
            )
            cap_pose = snap.capture_pose if self.uses_oracle and snap is not None else self._sample_capture_pose()
            target = self._build_target_from_step(
                track_id=(step.entity_id if step.entity_id is not None else 0) if self.uses_oracle else self._track_seq,
                description=desc,
                step=step,
                frame_shape=latest_frame.shape,
                depth_map=self._last_depth_map,
                raw_depth_map=self._last_raw_depth_map,
                now=now,
                locked_at=now,
                lock_anim_frame=1,
                capture_attitude=cap_att,
                capture_pose=cap_pose,
            )
            target.seed_source = seed_source
            target.seed_match_score = seed_match_score
            target.seed_area_ratio = seed_area_ratio
            target.seed_stale = seed_stale
            self._locked_target = target if not self.uses_oracle or target.entity_id is not None else None
            self._ema_bbox = target.bbox_xyxy if target.visible and not self.uses_oracle else None

            if snap is not None:
                self._latest_snapshot = replace(snap, locked_target=self._locked_target)
            return target

    def lock_oracle_target(
        self, description: str, seed_snapshot: VisionSnapshot, **kwargs: Any,
    ) -> tuple[TrackedTarget, VisionSnapshot]:
        """Return the lock and the exact image to which its output box belongs."""
        with self._model_lock, self._lock:
            target = self.lock_target(description, seed_snapshot=seed_snapshot, **kwargs)
            return target, self._latest_snapshot or seed_snapshot

    def lock_bbox(
        self,
        bbox_norm: tuple[float, float, float, float],
        description: str,
        *,
        point_norm: tuple[float, float] | None = None,
        bgr_frame: np.ndarray | None = None,
        init_frame_bgr: np.ndarray | None = None,
    ) -> TrackedTarget:
        """Lock DAM4SAM (SAM 2.1) from a bounding box `[0, 1]` (or optional point refinement)."""
        return self.lock_target(
            description,
            point_norm=point_norm,
            bbox_norm=bbox_norm,
            bgr_frame=bgr_frame,
            init_frame_bgr=init_frame_bgr,
        )

    def clear_lock(self) -> None:
        with self._lock:
            if self._tracker is not None and hasattr(self._tracker, "reset"):
                try:
                    self._tracker.reset()
                except Exception:
                    pass
            self._locked_target = None
            if self.uses_oracle and self._latest_snapshot is not None:
                self._latest_snapshot = replace(self._latest_snapshot, locked_target=None)
            self._out_of_view_since = None
            self._last_visible_center_norm = None
            self._last_visible_bearing_deg = None
            self._last_visible_vel_norm = None
            self._last_visible_ts = None
            self._last_visible_world_yaw = None
            self._last_visible_nose_yaw = None
            self._last_visible_world_pitch = None
            self._last_visible_world_pos = None
            self._last_ram_slots = 0
            self._last_drm_slots = 0
            self._ema_bbox = None
            self._lock_anim_frame = 1

    def locked_target(self) -> TrackedTarget | None:
        with self._lock:
            return self._locked_target

    def locked_track_id(self) -> int | None:
        with self._lock:
            return self._locked_target.track_id if self._locked_target is not None else None

    def latest_raw_frame(self) -> np.ndarray | None:
        with self._lock:
            return None if self._latest_snapshot is None else self._latest_snapshot.bgr_frame.copy()

    def latest_raw_jpeg(self, quality: int = 85) -> bytes | None:
        raw = self.latest_raw_frame()
        if raw is None:
            return None
        ok, buf = cv2.imencode(".jpg", raw, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        return buf.tobytes() if ok else None

    def latest_snapshot(self) -> VisionSnapshot | None:
        with self._lock:
            return self._latest_snapshot

    def push_frame(
        self,
        frame_id: int,
        capture_monotonic: float,
        bgr_frame: np.ndarray,
        game_frame: int | None = None,
    ) -> None:
        """Zero-lag frame reader: publish the live view, then wake the vision thread."""
        cap_att = self._sample_capture_attitude()
        cap_pose = self._sample_capture_pose()
        frame = bgr_frame.copy()
        if self._video_buffer is not None:
            try:
                self._video_buffer.push_frame(int(frame_id), float(capture_monotonic), frame)
            except Exception:
                pass
        self._publish_live_frame(int(frame_id), frame, cap_att, cap_pose)
        with self._frame_lock:
            self._pending_frame = (int(frame_id), float(capture_monotonic), frame, game_frame, cap_att, cap_pose)
        self._frame_event.set()

    def _publish_live_frame(
        self,
        frame_id: int,
        bgr_frame: np.ndarray,
        capture_attitude: tuple[float | None, float | None, float | None] | None,
        capture_pose: tuple[float, float, float] | None,
    ) -> None:
        """Publish one raw frame with the target box moved to the current camera attitude."""
        now = time.monotonic()
        h, w = bgr_frame.shape[:2]
        with self._lock:
            target = self._locked_target
            bbox: tuple[float, float, float, float] | None = None
            if target is not None and target.visible:
                base = self._ema_bbox or target.bbox_xyxy
                projected = self._project_world_target_to_screen(
                    w=w,
                    h=h,
                    capture_attitude=capture_attitude,
                    capture_pose=capture_pose,
                    only_offscreen=False,
                )
                if projected is not None and base is not None:
                    px = float(projected[0][0]) * float(w)
                    py = float(projected[0][1]) * float(h)
                    bcx = 0.5 * (float(base[0]) + float(base[2]))
                    bcy = 0.5 * (float(base[1]) + float(base[3]))
                    dx = px - bcx
                    dy = py - bcy
                    bbox = (
                        float(base[0]) + dx,
                        float(base[1]) + dy,
                        float(base[2]) + dx,
                        float(base[3]) + dy,
                    )
                else:
                    bbox = base
                # Smooth display-only box motion: SAM/projection jumps must not
                # teleport the overlay between video frames either.
                prev_live = self._latest_live_frame
                if bbox is not None and prev_live is not None and prev_live.bbox_xyxy is not None:
                    prev_box = prev_live.bbox_xyxy
                    blended = tuple(
                        float(prev_box[i]) + 0.4 * (float(bbox[i]) - float(prev_box[i]))
                        for i in range(4)
                    )
                    pcx = 0.5 * (blended[0] + blended[2])
                    pcy = 0.5 * (blended[1] + blended[3])
                    ocx = 0.5 * (float(prev_box[0]) + float(prev_box[2]))
                    ocy = 0.5 * (float(prev_box[1]) + float(prev_box[3]))
                    move_x = max(-24.0, min(24.0, pcx - ocx))
                    move_y = max(-24.0, min(24.0, pcy - ocy))
                    shift_x = (ocx + move_x) - pcx
                    shift_y = (ocy + move_y) - pcy
                    bbox = (
                        float(blended[0]) + shift_x,
                        float(blended[1]) + shift_y,
                        float(blended[2]) + shift_x,
                        float(blended[3]) + shift_y,
                    )
            self._latest_live_frame = LiveFrame(
                frame_id=frame_id,
                timestamp=now,
                bgr_frame=bgr_frame,
                locked_target=target,
                bbox_xyxy=bbox,
            )
            self._live_times.append(now)

    def latest_live_frame(self) -> LiveFrame | None:
        with self._lock:
            return self._latest_live_frame

    def set_hfov_deg(self, hfov_deg: float) -> float:
        """Update the horizontal FOV used for bearings, depth scale, and projections."""
        value = max(1.0, min(179.0, float(hfov_deg)))
        with self._lock:
            self._hfov_deg = value
        return value

    def _live_vision_fps(self) -> float:
        with self._lock:
            times = list(self._live_times)
        return _calc_fps(times)

    def _vision_loop(self) -> None:
        while not self._stop_event.is_set():
            self._frame_event.wait(timeout=0.1)
            self._frame_event.clear()
            if self._stop_event.is_set():
                break
            with self._frame_lock:
                item = self._pending_frame
                self._pending_frame = None
            if item is None:
                continue
            frame_id, cap_ts, bgr, game_frame, cap_att, cap_pose = item
            try:
                self.process_frame_sync(
                    frame_id,
                    cap_ts,
                    bgr,
                    game_frame=game_frame,
                    capture_attitude=cap_att,
                    capture_pose=cap_pose,
                )
            except Exception as exc:
                logger.warning("Autonomous Vision frame processing error: %s", exc)

    def _harvest_depth_result(self) -> None:
        """Apply a finished background depth inference; never blocks the frame loop."""
        future = self._depth_future
        if future is None or not future.done():
            return
        self._depth_future = None
        try:
            env, raw_depth_np, scaled_depth_np = future.result()
        except Exception:
            logger.warning("Background depth inference failed", exc_info=True)
            return
        if env != self._environment or raw_depth_np is None or scaled_depth_np is None:
            return
        self._last_raw_depth_map = raw_depth_np
        self._last_depth_map = scaled_depth_np
        self._depth_times.append(time.monotonic())
        self._depth_seq += 1

    def _depth_maps_now(self, width: int, height: int) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Return the newest completed depth map, rescaled for the current environment."""
        raw = self._last_raw_depth_map
        entry = self._depth_models.get(self._environment)
        if raw is None or entry is None:
            return self._last_depth_map, raw
        _, max_depth = entry
        scale = self._depth_calibrator.scale_for(
            self._environment, width=width, height=height, hfov_deg=self._hfov_deg
        )
        clamp_hi = 20.0 if self._environment == "indoor" else min(80.0, float(max_depth))
        self._last_depth_map = np.clip(raw * scale, 0.1, clamp_hi).astype(np.float32)
        return self._last_depth_map, raw

    def _queue_depth_if_due(self, bgr: np.ndarray) -> None:
        """Queue Depth Anything V2 on a background worker; the frame loop never waits for it.

        The model takes tens of milliseconds per inference. Running it inline used to stall the
        vision loop every ``depth_stride`` frames, so the live snapshot advanced in bursts and
        the camera stream sampled it down to roughly 20 fps. It is submitted after the tracker
        has enqueued its work, so the current frame is never blocked on depth.
        """
        if not self._load_depth_enabled or self._environment not in self._depth_models:
            return
        if self._depth_executor is None or self._depth_future is not None:
            return
        due = (self._frame_counter % self._depth_stride == 1) or (self._last_raw_depth_map is None)
        if not due:
            return
        h, w = bgr.shape[:2]
        env = self._environment
        scale = self._depth_calibrator.scale_for(env, width=w, height=h, hfov_deg=self._hfov_deg)
        try:
            self._depth_future = self._depth_executor.submit(
                self._infer_depth, bgr.copy(), env, scale
            )
        except RuntimeError:
            # The executor was shut down while the vision worker finished a frame.
            self._depth_future = None

    def _infer_depth(
        self, bgr: np.ndarray, env: Literal["indoor", "outdoor"], scale: float
    ) -> tuple[str, np.ndarray | None, np.ndarray | None]:
        """Background worker: one Depth Anything V2 inference under the depth-model lock."""
        import torch

        with self._depth_lock:
            entry = self._depth_models.get(env)
            if entry is None:
                return env, None, None
            depth_model, max_depth = entry
            h, w = bgr.shape[:2]
            with torch.inference_mode():
                inp = preprocess_depth_tensor(bgr).to(self._device)
                if str(self._device).startswith("cuda"):
                    inp = inp.half()
                out = depth_model(pixel_values=inp)
                pred = out.predicted_depth
                pred = torch.nn.functional.interpolate(
                    pred.unsqueeze(1), size=(h, w), mode="bilinear", align_corners=False
                ).squeeze()
                raw_depth_np = pred.float().detach().cpu().numpy()
        clamp_hi = 20.0 if env == "indoor" else min(80.0, float(max_depth))
        raw_depth_np = np.clip(raw_depth_np, 0.1, clamp_hi).astype(np.float32)
        scaled_depth_np = np.clip(raw_depth_np * scale, 0.1, clamp_hi).astype(np.float32)
        return env, raw_depth_np, scaled_depth_np

    def _update_tracker(
        self,
        raw_bgr: np.ndarray,
        depth_map: np.ndarray | None,
        raw_depth_map: np.ndarray | None,
        now: float,
        *,
        oracle_candidates: tuple[OracleCandidate, ...] | None = None,
        capture_attitude: tuple[float | None, float | None, float | None] | None = None,
        capture_pose: tuple[float, float, float] | None = None,
    ) -> TrackedTarget | None:
        with self._lock:
            tracker = self._tracker
            prev = self._locked_target
        if tracker is None or prev is None:
            return None

        step = tracker.track_frame(oracle_candidates) if oracle_candidates is not None else tracker.track_frame(raw_bgr)
        with self._lock:
            if self._locked_target is None or self._locked_target.track_id != prev.track_id:
                return self._locked_target
            self._lock_anim_frame = min(8, self._lock_anim_frame + 1)
            updated = self._build_target_from_step(
                track_id=prev.track_id,
                description=prev.description,
                step=step,
                frame_shape=raw_bgr.shape,
                depth_map=depth_map,
                raw_depth_map=raw_depth_map,
                now=now,
                locked_at=prev.locked_at,
                lock_anim_frame=self._lock_anim_frame,
                capture_attitude=capture_attitude,
                capture_pose=capture_pose,
            )
            if not self.uses_oracle and updated.visible and updated.bbox_xyxy is not None:
                if self._ema_bbox is None:
                    self._ema_bbox = updated.bbox_xyxy
                else:
                    alpha = 0.55
                    self._ema_bbox = tuple(
                        alpha * n + (1.0 - alpha) * o
                        for n, o in zip(updated.bbox_xyxy, self._ema_bbox)
                    )  # type: ignore[assignment]
            self._locked_target = updated
            return updated

    def process_frame_sync(
        self,
        frame_id: int,
        capture_monotonic: float,
        bgr: np.ndarray,
        *,
        game_frame: int | None = None,
        capture_attitude: tuple[float | None, float | None, float | None] | None = None,
        capture_pose: tuple[float, float, float] | None = None,
    ) -> VisionSnapshot:
        """Process a camera image and its matching GTA data, if enabled."""
        raw_bgr = bgr.copy()
        cap_att = capture_attitude if capture_attitude is not None else self._sample_capture_attitude()
        cap_pose = capture_pose if capture_pose is not None else self._sample_capture_pose()
        with self._model_lock:
            if not self._models_loaded:
                raise RuntimeError("VisionEngine models are not loaded")
            self._frame_counter += 1
            self._harvest_depth_result()
            h, w = raw_bgr.shape[:2]
            depth_map, raw_depth_map = self._depth_maps_now(w, h)
            oracle_candidates = None
            if self.uses_oracle:
                oracle_candidates = self._tracker.candidates(game_frame, w, h)
            target = self._update_tracker(
                raw_bgr,
                depth_map,
                raw_depth_map,
                time.monotonic(),
                oracle_candidates=oracle_candidates,
                capture_attitude=cap_att,
                capture_pose=cap_pose,
            )
            self._queue_depth_if_due(raw_bgr)

        now = time.monotonic()
        advisory_obs_m = compute_advisory_corridor_depth(depth_map)
        clearance_m = estimate_clearance_m(depth_map)
        cur_scale = self._depth_calibrator.scale_for(
            self._environment, width=w, height=h, hfov_deg=self._hfov_deg
        )

        self._vision_times.append(now)
        latency_ms = max(0.0, (now - capture_monotonic) * 1000.0)
        self._last_latency_ms = latency_ms
        vis_fps = _calc_fps(self._vision_times)
        dep_fps = _calc_fps(self._depth_times)

        snap = VisionSnapshot(
            frame_id=frame_id,
            timestamp=now,
            bgr_frame=raw_bgr,
            locked_target=target,
            advisory_obstacle_m=advisory_obs_m,
            clearance_m=clearance_m,
            depth_map_m=depth_map,
            perception_latency_ms=latency_ms,
            vision_fps=vis_fps,
            depth_fps=dep_fps,
            environment_mode=self._environment,
            capture_heading_deg=cap_att[0],
            capture_gimbal_pitch_deg=cap_att[1],
            capture_gimbal_yaw_deg=cap_att[2],
            depth_scale=cur_scale,
            game_frame=game_frame,
            oracle_candidates=oracle_candidates,
            capture_pose=cap_pose,
        )
        with self._lock:
            if self.uses_oracle or (snap.locked_target is None and self._locked_target is not None):
                snap.locked_target = self._locked_target
            self._latest_snapshot = snap
            self._recent_frames.append(replace(snap, locked_target=None))
        return snap

    def render_hud_snapshot_jpeg(
        self,
        *,
        phase: str | None = None,
        note: str | None = None,
        spotter_label: str = "",
        quality: int = 85,
        snapshot: VisionSnapshot | None = None,
        coord_grid: bool = False,
        live_frame: LiveFrame | None = None,
    ) -> bytes | None:
        """Render the live camera frame with the latest target overlay."""
        with self._lock:
            snap = snapshot if snapshot is not None else self._latest_snapshot
            live = live_frame if live_frame is not None else self._latest_live_frame
            use_snap = snapshot is not None or (self.uses_oracle and snap is not None)
            if not use_snap and live is not None:
                frame = live.bgr_frame
                target = live.locked_target
                ema = live.bbox_xyxy
                anim = self._lock_anim_frame
            elif snap is not None:
                frame = snap.bgr_frame
                target = snap.locked_target
                ema = self._ema_bbox if snap is self._latest_snapshot else None
                anim = target.lock_anim_frame if target is not None else 1
            else:
                return None
            eff_phase = phase if phase is not None else self._hud_phase
            eff_note = note if note is not None else self._hud_note
        if (
            snap is not None
            and use_snap
            and self._oracle_feed is not None
            and snap.game_frame is not None
            and hasattr(self._oracle_feed, "marks")
        ):
            h, w = frame.shape[:2]
            locked = getattr(target, "entity_id", None)
            # The HUD draws a visible lock itself; a blocked one keeps its (lost) state box.
            skip = locked if target is not None and target.visible else None
            marks = self._oracle_feed.marks(snap.game_frame, int(w), int(h), () if locked is None else (locked,))
            if marks:
                frame = frame.copy()
                draw_oracle_marks(frame, marks, skip_entity=skip)
        return render_hud_jpeg(
            frame,
            target,
            phase=eff_phase,
            note=eff_note,
            spotter_label=spotter_label,
            smoothed_bbox_xyxy=ema,
            lock_anim_frame=anim,
            coord_grid=coord_grid,
            quality=quality,
        )

    def render_depth_snapshot_jpeg(self, *, quality: int = 80) -> tuple[bytes, dict[str, Any]] | None:
        """Render the latest Depth Anything map as a colorized JPEG plus its metadata.

        Warm colors are near and cool colors are far. The JPEG is only built when the depth
        view asks for it, so the background depth model alone never spends time on encoding.
        """
        with self._lock:
            snap = self._latest_snapshot
            depth = snap.depth_map_m if snap is not None else self._last_depth_map
            if depth is None:
                depth = self._last_raw_depth_map
            if depth is None:
                return None
            frame_id = int(snap.frame_id) if snap is not None else 0
            timestamp = float(snap.timestamp) if snap is not None else time.monotonic()
            environment = self._environment
            depth_fps = _calc_fps(self._depth_times)
            depth_at = self._depth_times[-1] if self._depth_times else 0.0
            depth_seq = self._depth_seq
            max_range_m = self._depth_view_range_m
            if max_range_m <= 0:
                entry = self._depth_models.get(environment)
                configured = float(entry[1]) if entry is not None else 0.0
                max_range_m = configured if configured > 0 else (20.0 if environment == "indoor" else 80.0)
            cached = self._depth_jpeg_cache
            if cached is not None and cached[0] == depth_at and cached[2].get("_quality") == quality:
                meta = {key: value for key, value in cached[2].items() if key != "_quality"}
                meta["frame_id"] = frame_id
                return cached[1], meta
        depth_array = np.asarray(depth, dtype=np.float32)
        if depth_array.ndim != 2 or depth_array.size == 0:
            return None
        safe = np.nan_to_num(
            depth_array, nan=max_range_m, posinf=max_range_m, neginf=max_range_m
        )
        normalized = np.clip(safe / max_range_m, 0.0, 1.0)
        colored = cv2.applyColorMap(
            (255.0 - normalized * 255.0).astype(np.uint8), cv2.COLORMAP_TURBO
        )
        height, width = colored.shape[:2]
        label = f"DEPTH 0-{max_range_m:.0f} m  |  {depth_fps:.1f} fps"
        cv2.rectangle(colored, (0, 0), (min(width, 340), 30), (18, 20, 24), -1)
        cv2.putText(
            colored,
            label,
            (10, 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (235, 240, 245),
            1,
            cv2.LINE_AA,
        )
        ok, buf = cv2.imencode(".jpg", colored, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        if not ok:
            raise RuntimeError("Failed to encode depth JPEG")
        meta = {
            "frame_id": frame_id,
            "depth_seq": depth_seq,
            "timestamp": timestamp,
            "width": width,
            "height": height,
            "depth_fps": round(depth_fps, 1),
            "max_range_m": max_range_m,
            "environment_mode": environment,
            "_quality": quality,
        }
        jpeg = buf.tobytes()
        with self._lock:
            self._depth_jpeg_cache = (depth_at, jpeg, meta)
        public = {key: value for key, value in meta.items() if key != "_quality"}
        return jpeg, public

    def stats(self) -> dict[str, Any]:
        with self._lock:
            snap = self._latest_snapshot
            vram = cuda_vram_mb(enabled=not self.uses_oracle or self._load_depth_enabled)
            t = self._locked_target
            return {
                "vision_fps": round(self._live_vision_fps(), 1),
                "tracker_fps": round(snap.vision_fps, 1) if snap else 0.0,
                "depth_fps": round(snap.depth_fps, 1) if snap else 0.0,
                "perception_latency_ms": round(snap.perception_latency_ms, 1) if snap else 0.0,
                "vram_mb": vram["allocated_mb"],
                "vram_peak_mb": vram["peak_mb"],
                "depth_residency_mode": self._depth_residency_mode,
                "camera_hfov_deg": round(self._hfov_deg, 2),
                "environment_mode": self._environment,
                "tracker": self.tracker_name,
                "sam2_size": self._sam2_size,
                "tracker_state": t.tracker_state if t else "idle",
                "locked_track_id": t.track_id if t else None,
                "tracking_score": round(t.tracking_score, 3) if t else None,
                "object_score_logit": round(t.object_score_logit, 2) if t and t.object_score_logit is not None else None,
                "tracking_health": t.health if t else None,
                "ram_slots": self._last_ram_slots,
                "drm_slots": self._last_drm_slots,
                "hud_phase": self._hud_phase,
                "hud_note": self._hud_note,
                "advisory_obstacle_m": (
                    round(snap.advisory_obstacle_m, 2)
                    if snap and snap.advisory_obstacle_m is not None
                    else None
                ),
                "depth_scale": round(snap.depth_scale, 3) if snap else round(
                    self._depth_calibrator.scale_for(self._environment, hfov_deg=self._hfov_deg), 3
                ),
                "clearance_m": (
                    round(snap.clearance_m, 2)
                    if snap and snap.clearance_m is not None
                    else None
                ),
            }


def _calc_fps(times: deque[float]) -> float:
    if len(times) < 2:
        return 0.0
    span = times[-1] - times[0]
    if span <= 1e-6:
        return 0.0
    return float(len(times) - 1) / span
