"""Grounded Autonomous Vision flight skills."""

from __future__ import annotations

import logging
import math
import os
import threading
import time
from typing import Any, Callable, Literal, Mapping, Sequence

import cv2
import numpy as np

from horus.autonomy.flight_controller import (
    AutonomyFlightController,
    clamp_person_standoff,
    resolve_forward_rangefinder_m,
    resolve_obstacle_distance,
    resolve_target_distance_bounds,
)
from horus.autonomy.grounding_service import (
    GroundingProvider,
    LocateTargetResult,
    VerifyTargetResult,
)
from horus.autonomy.vision_engine import (
    TrackedTarget,
    VisionEngine,
    VisionSnapshot,
    build_compass_panorama,
    pixel_offset_to_angles_deg,
    project_image_point_3d,
    render_depth_measurements_jpeg,
    render_target_snapshot_jpeg,
    sample_bbox_depth,
    sample_point_depth,
    wrap_angle_deg,
)

logger = logging.getLogger(__name__)

COORD_GUIDE_TEXT = (
    "Picture coordinates: the clean picture you were given IS the frame (no grid, numbers, "
    "border or padding). x 0.0 at the left edge to 1.0 at the right, y 0.0 at the top to "
    "1.0 at the bottom. Aim [x, y] at the CENTER of the target's visible body. Send "
    "coord_space='norm' (values are never guessed; use '0_1000' or 'pixels' only when "
    "that is what your picture values are) and the frame_id of this picture: captured "
    "pictures stay available for 90 s for zoom_frame, measure_distance and lock_target. "
    "Being sure matters more than being close: the tracker can lock from far away and "
    "distance_m at range is only approximate - approach_target corrects it as it flies. "
    "Lock and fly only when you are SURE this is the target (enlarge it with zoom_frame "
    "first when small or unclear). If the returned box also covers something else, do NOT "
    "approach on it: fly closer and lock again. measure_distance(point=[x, y], "
    "frame_id=<id>) measures this picture without flying."
)

ZOOM_COORD_GUIDE_TEXT = (
    "This picture is an enlargement of part of one camera picture, not a new view. "
    "crop_norm [x0, y0, x1, y1] is that part in the original picture: a point [u, v] in "
    "this enlargement is [x0 + u*(x1-x0), y0 + v*(y1-y0)] in the original. lock_point is "
    "only the point you asked to enlarge (and where distance_m/world_pose were measured), "
    "not automatically the target: unless the target is actually at lock_point, convert "
    "the target's center in this enlargement with crop_norm and lock THAT point. Lock "
    "only when this enlargement makes you certain what the target is; if it is still "
    "unclear or merged with a neighbouring object, do not lock it - measure_distance on "
    "its exact body center in this frame, then either lock from here or fly closer only "
    "to a standoff point well short of that estimate (never goto the estimated target "
    "place itself, which can put you over the target), then enlarge and lock again. "
    "Never send a point read "
    "from this enlargement to lock_target without converting it first."
)

# Default timeout before an out-of-view DAM4SAM track escalates to VLM re-anchor or target_lost.
OUT_OF_VIEW_TIMEOUT_S = 6.0

# How long an approach may command forward motion without EKF travel or visual closure before
# it reports `stalled`. Tests shorten this; flight keeps the conservative five seconds.
APPROACH_STALL_WINDOW_S = 5.0

class _OracleTargetNotFound(LookupError):
    """The requested target could not be matched to its camera image."""


# Visual-servo tuning, re-checked for the faster GUIDED loop (PSC_NE_JERK 20, 40 Hz pose/attitude).
# The yaw loop keeps a small center deadband and bounded integral/derivative terms so camera
# jitter cannot hunt the nose now that ArduPilot tracks yaw rate crisply. The approach braking
# envelope stays conservative, and the final creep is slow enough not to overfly the 0.3 m
# arrival band.
YAW_KP = 0.85
YAW_KI = 0.12
YAW_KD = 0.12
YAW_DEADBAND_DEG = 0.8
APPROACH_KP = 0.42
APPROACH_DECEL_M_S2 = 0.35
APPROACH_FINE_KP = 0.25
APPROACH_FINE_MAX_M_S = 0.20

# SAM 2.1 drifts to a similar-coloured patch when the seed mask is only a few pixels, which is
# worse than a loud no_lock: the agent would fly to the wrong place and still see status=success.
# Reject seeds below these bounds and tell the agent to move closer first.
MIN_SEED_AREA_FRAC = 0.0005
MIN_SEED_BOX_PX = 6.0


def _world_pose_from_ray(
    pose: Any,
    distance_m: float | None,
    world_yaw_deg: float | None,
    pitch_deg: float | None,
) -> dict[str, float] | None:
    """Estimated target NED pose from the drone pose, fused distance and target ray angles.

    This is the same projection ``measure_distance`` uses, so an approach result can report the
    target's world position without a second tool call.
    """
    if pose is None or distance_m is None or world_yaw_deg is None:
        return None
    pitch = math.radians(max(-85.0, min(45.0, float(pitch_deg or 0.0))))
    horizontal = float(distance_m) * math.cos(pitch)
    yaw = math.radians(float(world_yaw_deg))
    return {
        "north_m": round(float(pose.north_m) + horizontal * math.cos(yaw), 2),
        "east_m": round(float(pose.east_m) + horizontal * math.sin(yaw), 2),
        "up_m": round(float(pose.up_m) + float(distance_m) * math.sin(pitch), 2),
    }


def _inactive_lock(lock: Mapping[str, Any]) -> dict[str, Any]:
    """Copy a rejected seed's lock dict without anything that looks like an active track.

    A `no_lock` result used to carry the seed target's real track_id, tracker_state
    "tracking" and a near-perfect tracking score, so an agent (or a downstream reader)
    could mistake it for a usable lock and try to approach it. The diagnostics that
    explain the rejection (seed box, size, estimated range) stay; the identity does not.
    """
    out = dict(lock)
    out["track_id"] = None
    out["tracker_state"] = "no_lock"
    out["active"] = False
    return out


def _servo_axis_deg(
    cmd_deg: float,
    vel_deg_s: float,
    desired_deg: float,
    dt_s: float,
    *,
    max_vel_deg_s: float,
    max_acc_deg_s2: float,
    wrap: bool = False,
) -> tuple[float, float]:
    """Advance one gimbal axis like a real motor servo.

    Velocity is proportional to error, limited by velocity and by the braking
    curve ``sqrt(2 * accel * |err|)`` so the axis decelerates into the target
    without overshoot, and velocity itself is acceleration limited. A real
    gimbal cannot teleport: large moves ramp up, cruise, and ramp down.
    """
    dt = max(0.005, min(0.10, float(dt_s)))
    err = wrap_angle_deg(desired_deg - cmd_deg) if wrap else desired_deg - cmd_deg
    if abs(err) < 0.05 and abs(vel_deg_s) < 1.0:
        return desired_deg, 0.0
    brake = math.sqrt(2.0 * max_acc_deg_s2 * abs(err))
    vel_des = max(-brake, min(brake, 3.0 * err))
    vel_des = max(-max_vel_deg_s, min(max_vel_deg_s, vel_des))
    vel = vel_deg_s + max(-max_acc_deg_s2 * dt, min(max_acc_deg_s2 * dt, vel_des - vel_deg_s))
    nxt = cmd_deg + vel * dt
    if wrap:
        nxt = wrap_angle_deg(nxt)
        step = wrap_angle_deg(nxt - cmd_deg)
        if (err > 0 and vel > 0 and step >= err) or (err < 0 and vel < 0 and step <= err):
            return desired_deg, 0.0
        return nxt, vel
    if (err > 0 and nxt >= desired_deg) or (err < 0 and nxt <= desired_deg):
        return desired_deg, 0.0
    return nxt, vel


def _normalize_agent_coords_ex(
    point: Sequence[float] | None,
    bbox: Sequence[float] | None,
    frame_shape: tuple[int, ...],
    coord_space: str = "norm",
) -> tuple[
    tuple[float, float] | None,
    tuple[float, float, float, float] | None,
    str,
]:
    """Validate agent coordinates and return ``(point_norm, bbox_norm, space_used)``.

    The image is the coordinate frame: no border and no padding, so ``norm`` maps ``[0, 1]``
    to the exact image the agent saw. ``0_1000`` and ``pixels`` are explicit alternatives for
    models that emit those conventions. There is deliberately no auto-detection: pixel values
    and 0..1000 values overlap on small images, so guessing can silently lock the wrong object.
    """
    h, w = max(1, int(frame_shape[0])), max(1, int(frame_shape[1]))
    space = str(coord_space or "norm").strip().lower()
    if space == "auto":
        raise ValueError(
            "coord_space='auto' is ambiguous (pixel and 0..1000 values overlap); pass "
            "'norm' (default), '0_1000', or 'pixels' explicitly."
        )
    if space not in {"norm", "0_1000", "pixels"}:
        raise ValueError(
            f"coord_space must be 'norm', '0_1000', or 'pixels', got {coord_space!r}"
        )

    p_vals: tuple[float, float] | None = None
    b_vals: tuple[float, float, float, float] | None = None
    all_vals: list[float] = []

    if point is not None:
        if len(point) != 2:
            raise ValueError(f"point must have 2 coordinates [x, y], got {len(point)}")
        px, py = float(point[0]), float(point[1])
        if not (math.isfinite(px) and math.isfinite(py)):
            raise ValueError("point coordinates must be finite numbers")
        p_vals = (px, py)
        all_vals.extend((px, py))

    if bbox is not None:
        if len(bbox) != 4:
            raise ValueError(f"bbox must have 4 coordinates [x1, y1, x2, y2], got {len(bbox)}")
        bx1, by1, bx2, by2 = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
        if not all(math.isfinite(v) for v in (bx1, by1, bx2, by2)):
            raise ValueError("bbox coordinates must be finite numbers")
        b_vals = (bx1, by1, bx2, by2)
        all_vals.extend((bx1, by1, bx2, by2))

    if not all_vals:
        return None, None, space

    def _check_range(values: Sequence[float], lo: float, hi: float, name: str) -> None:
        for v in values:
            if v < lo or v > hi:
                raise ValueError(
                    f"coord_space={name!r} expects values in [{lo:g}, {hi:g}] for a "
                    f"{w}x{h} image; got {v:g}. Pass 'norm' for [0,1], '0_1000' for the "
                    "0..1000 convention, or 'pixels' for image pixels."
                )

    if space == "norm":
        _check_range(all_vals, -0.05, 1.05, "norm")
    elif space == "0_1000":
        _check_range(all_vals, -50.0, 1050.0, "0_1000")
    else:
        if p_vals is not None:
            _check_range((p_vals[0],), -2.0, float(w) + 2.0, "pixels")
            _check_range((p_vals[1],), -2.0, float(h) + 2.0, "pixels")
        if b_vals is not None:
            _check_range((b_vals[0], b_vals[2]), -2.0, float(w) + 2.0, "pixels")
            _check_range((b_vals[1], b_vals[3]), -2.0, float(h) + 2.0, "pixels")

    def _scale_xy(xv: float, yv: float) -> tuple[float, float]:
        if space == "norm":
            return max(0.0, min(1.0, xv)), max(0.0, min(1.0, yv))
        if space == "0_1000":
            return max(0.0, min(1.0, xv / 1000.0)), max(0.0, min(1.0, yv / 1000.0))
        return max(0.0, min(1.0, xv / float(w))), max(0.0, min(1.0, yv / float(h)))

    norm_pt = _scale_xy(p_vals[0], p_vals[1]) if p_vals is not None else None
    norm_box: tuple[float, float, float, float] | None = None
    if b_vals is not None:
        nx1, ny1 = _scale_xy(b_vals[0], b_vals[1])
        nx2, ny2 = _scale_xy(b_vals[2], b_vals[3])
        if nx1 > nx2:
            nx1, nx2 = nx2, nx1
        if ny1 > ny2:
            ny1, ny2 = ny2, ny1
        if (nx2 - nx1) < 0.02:
            cx = 0.5 * (nx1 + nx2)
            nx1 = max(0.0, min(0.98, cx - 0.01))
            nx2 = min(1.0, nx1 + 0.02)
        if (ny2 - ny1) < 0.02:
            cy = 0.5 * (ny1 + ny2)
            ny1 = max(0.0, min(0.98, cy - 0.01))
            ny2 = min(1.0, ny1 + 0.02)
        norm_box = (nx1, ny1, nx2, ny2)

    return norm_pt, norm_box, space


def _normalize_agent_coords(
    point: Sequence[float] | None,
    bbox: Sequence[float] | None,
    frame_shape: tuple[int, ...],
    coord_space: str = "norm",
) -> tuple[tuple[float, float] | None, tuple[float, float, float, float] | None]:
    """Validate and normalize agent-supplied `point=[x, y]` and/or `bbox=[x1, y1, x2, y2]` into `[0, 1]`."""
    norm_pt, norm_box, _space = _normalize_agent_coords_ex(point, bbox, frame_shape, coord_space)
    return norm_pt, norm_box


def _crop_candidate_jpeg(bgr: np.ndarray, bbox_xyxy: Sequence[float], pad_frac: float = 0.15) -> bytes:
    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = (float(v) for v in bbox_xyxy)
    bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
    px1 = max(0, int(round(x1 - bw * pad_frac)))
    py1 = max(0, int(round(y1 - bh * pad_frac)))
    px2 = min(w, int(round(x2 + bw * pad_frac)))
    py2 = min(h, int(round(y2 + bh * pad_frac)))
    crop = bgr[py1:py2, px1:px2]
    if crop.size == 0:
        crop = bgr
    ok, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return buf.tobytes() if ok else b""


def _raw_jpeg(bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return buf.tobytes() if ok else b""


def _result(
    status: str,
    message: str,
    *,
    lock: dict[str, Any] | None = None,
    snapshot_jpeg: bytes | None = None,
    cloud_calls: int = 0,
    error_kind: str | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    # Disambiguate the lock distance in every skill result in one place:
    # distance_m has historically meant the slant (direct camera-to-target)
    # distance in lock/approach dicts, while stop bands are horizontal. Keep
    # distance_m for compatibility and add the explicit slant name plus meaning.
    if isinstance(lock, Mapping) and "distance_m" in lock:
        lock = dict(lock)
        lock.setdefault("slant_distance_m", lock.get("distance_m"))
        lock.setdefault(
            "distance_m_meaning",
            "slant: direct camera-to-target distance; distance_m is its compatibility "
            "alias. Stop bands use horizontal_distance_m.",
        )
    out: dict[str, Any] = {
        "status": status,
        "message": message,
        "lock": lock,
        "cloud_calls": int(cloud_calls),
        "gemini_calls": int(cloud_calls),
    }
    if error_kind:
        out["error_kind"] = error_kind
    if snapshot_jpeg is not None:
        out["snapshot_jpeg"] = snapshot_jpeg
    if extra:
        out.update(extra)
    return out


class AutonomySkills:
    """Single-active-skill autonomous execution layer for Autonomous Vision Mode."""

    def __init__(
        self,
        vision: VisionEngine,
        grounding: GroundingProvider,
        controller: AutonomyFlightController,
        *,
        executor: Any | None = None,
        gimbal: Any | None = None,
        hfov_deg: float = 114.6,
        event_callback: Callable[[str, str, dict[str, Any]], None] | None = None,
        verify_interval_s: float | None = None,
        reanchor_cooldown_s: float | None = None,
        out_of_view_timeout_s: float | None = None,
    ) -> None:
        self.vision = vision
        self.grounding = grounding
        self.controller = controller
        self.executor = executor
        self.gimbal = gimbal if gimbal is not None else (getattr(executor, "gimbal", None) if executor is not None else None)
        self._hfov_deg = float(hfov_deg)
        self._event_callback = event_callback
        self._verify_interval_s = (
            float(verify_interval_s)
            if verify_interval_s is not None
            else float(os.environ.get("HORUS_VERIFY_INTERVAL_S", "10.0"))
        )
        self._reanchor_cooldown_s = (
            float(reanchor_cooldown_s)
            if reanchor_cooldown_s is not None
            else float(os.environ.get("HORUS_REANCHOR_COOLDOWN_S", "6.0"))
        )
        self._out_of_view_timeout_s = max(
            0.5,
            float(
                out_of_view_timeout_s
                if out_of_view_timeout_s is not None
                else os.environ.get("HORUS_OUT_OF_VIEW_TIMEOUT_S", str(OUT_OF_VIEW_TIMEOUT_S))
            ),
        )
        self._skill_lock = threading.Lock()
        self._active_cancel: threading.Event | None = None
        self._active_thread_id: int | None = None
        self._active_skill_name: str | None = None
        self._active_description: str | None = None
        self._lock_info: dict[str, Any] | None = None
        self._gimbal_last_cmd: tuple[float, float] | None = None
        self._state_lock = threading.RLock()
        # Coordinate guides are long and identical on every picture result; sending
        # them on every capture/lock/zoom buries the useful fields. Each guide kind
        # is sent once per skills instance (one drone-board session), afterwards a
        # short omitted-note replaces it. capture_snapshot(include_coord_guide=True)
        # forces a resend for an agent that joined mid-session.
        self._guides_sent: set[str] = set()
        self._gimbal_lock_enabled = False
        self._gimbal_lock_thread: threading.Thread | None = None
        self._gimbal_lock_stop = threading.Event()
        # Gimbal-lock follower servo state: low-pass target estimates (updated only on new
        # SAM frames) plus the acceleration-limited governor output, mirroring the approach
        # loop so the camera moves like a real gimbal instead of stepping per focus frame.
        self._gl_est_world_yaw: float | None = None
        self._gl_est_rel_yaw: float | None = None
        self._gl_est_pitch: float | None = None
        self._gl_last_frame_id: int | None = None
        self._gl_gov_p: float | None = None
        self._gl_gov_y: float | None = None
        self._gl_gov_vp: float = 0.0
        self._gl_gov_vy: float = 0.0
        self._gl_last_ts: float | None = None
        # World-position anchor for the target (NED metres): while the drone translates, the
        # line of sight to a fixed point moves continuously, whereas a world *bearing* anchor
        # goes stale the moment the drone moves sideways - the follower then drifts off the
        # target and snaps back on the next frame, which reads as swingy stepping. The anchor
        # is corrected slowly (tau 0.8 s, outlier-gated) from new SAM frames only.
        self._gl_anchor_pos: tuple[float, float, float] | None = None
        self._gl_anchor_ts: float | None = None
        self._gl_heading_f: float | None = None
        self._gl_heading_ts: float | None = None

    def _use_agent_coord_guide(self) -> bool:
        """Whether to attach the normalized coordinate guide text for agent grounding."""
        return str(getattr(self.grounding, "provider_name", "") or "").strip().lower() == "agent"

    def coord_guide_once(self, kind: str, text: str, *, force: bool = False) -> str | None:
        """Return `text` the first time this guide kind is sent in this session, else None.

        `force=True` resends (and re-marks) the guide, for an agent that joined a
        running board session after the first pictures were already served.
        """
        with self._state_lock:
            if force or kind not in self._guides_sent:
                self._guides_sent.add(kind)
                return text
            return None

    def reset_coord_guides(self) -> None:
        """Forget which guides were sent, so the next picture result sends them again."""
        with self._state_lock:
            self._guides_sent.clear()

    def _attach_coord_guide(
        self, extra: dict[str, Any], kind: str, text: str, *, force: bool = False
    ) -> None:
        """Attach a coordinate guide to a result `extra` dict, once per session.

        First send carries the full `coord_guide` text; later sends carry a short
        omitted-note instead of repeating ~900 chars on every picture result.
        """
        guide = self.coord_guide_once(kind, text, force=force)
        if guide is not None:
            extra["coord_guide"] = guide
        else:
            extra["coord_guide_omitted"] = True
            extra["coord_guide_note"] = (
                "Full coordinate guide already sent this session (see the first "
                "capture_snapshot result); points are norm fractions in the returned "
                "picture - send that picture's frame_id with coord_space='norm'. "
                "capture_snapshot(include_coord_guide=True) resends the full guide."
            )

    def set_hfov_deg(self, hfov_deg: float) -> float:
        """Update the camera horizontal FOV used for bearings and metric projections."""
        self._hfov_deg = max(1.0, min(179.0, float(hfov_deg)))
        return self._hfov_deg

    def set_verify_interval(self, interval_s: float) -> None:
        with self._state_lock:
            self._verify_interval_s = max(0.0, float(interval_s))

    def set_reanchor_cooldown(self, cooldown_s: float) -> None:
        with self._state_lock:
            self._reanchor_cooldown_s = max(1.0, float(cooldown_s))

    def active_skill(self) -> str | None:
        with self._state_lock:
            return self._active_skill_name

    @property
    def _uses_oracle(self) -> bool:
        return getattr(self.vision, "uses_oracle", False)

    def lock_info(self) -> dict[str, Any] | None:
        with self._state_lock:
            cur = self.vision.locked_target()
            if cur is not None and self._lock_info is not None:
                info = dict(self._lock_info)
                info.update({
                    "track_id": cur.track_id,
                    "tracker_state": cur.tracker_state,
                    "bbox_norm": [round(float(v), 4) for v in cur.bbox_norm] if cur.bbox_norm is not None else None,
                    "center_norm": [round(float(cur.center_norm[0]), 4), round(float(cur.center_norm[1]), 4)],
                    "distance_m": None if cur.distance_m is None else round(cur.distance_m, 2),
                    "bearing_deg": round(cur.bearing_deg, 1),
                    "tracking_score": round(cur.tracking_score, 3),
                    "health": cur.health,
                })
                if cur.entity_id is not None:
                    info["visible"] = cur.visible
                return info
            return dict(self._lock_info) if self._lock_info else None

    def gimbal_lock_enabled(self) -> bool:
        with self._state_lock:
            return bool(self._gimbal_lock_enabled)

    def _disable_gimbal_lock(self) -> None:
        with self._state_lock:
            self._gimbal_lock_enabled = False
            self._gimbal_lock_stop.set()

    def _reset_gimbal_lock_servo(self) -> None:
        """Forget follower estimates/governor; the next step re-seeds from the live gimbal."""
        with self._state_lock:
            self._gl_est_world_yaw = None
            self._gl_est_rel_yaw = None
            self._gl_est_pitch = None
            self._gl_last_frame_id = None
            self._gl_gov_p = None
            self._gl_gov_y = None
            self._gl_gov_vp = 0.0
            self._gl_gov_vy = 0.0
            self._gl_last_ts = None
            self._gl_anchor_pos = None
            self._gl_anchor_ts = None
            self._gl_heading_f = None
            self._gl_heading_ts = None

    def set_gimbal_lock(self, enabled: bool) -> dict[str, Any]:
        """Keep the gimbal pointed at the locked target until explicitly released here.

        Independent of the DAM4SAM target lock: releasing the gimbal lock leaves the target lock
        untouched. Manual moves stop the flying skill but never clear this flag, so the camera
        stays on the target while the operator flies by hand; while a flying skill runs, the
        skill's own servo owns the gimbal and this follower pauses. Only an explicit release,
        clearing the target lock, an operator emergency (`clear_lock=True` stop), or a mode
        switch turns it off.
        """
        if enabled:
            target = self.vision.locked_target()
            if target is None or not getattr(target, "visible", False):
                return _result(
                    "no_lock",
                    "No visible target lock for the gimbal to follow. Lock a target with "
                    "`lock_target` first, then enable Gimbal lock.",
                    extra={"gimbal_lock": False},
                )
            self._reset_gimbal_lock_servo()
            with self._state_lock:
                self._gimbal_lock_enabled = True
                self._gimbal_lock_stop.clear()
                thread = self._gimbal_lock_thread
            if thread is None or not thread.is_alive():
                thread = threading.Thread(
                    target=self._gimbal_lock_loop, name="horus-gimbal-lock", daemon=True
                )
                with self._state_lock:
                    self._gimbal_lock_thread = thread
                thread.start()
            self._emit(
                "gimbal_lock",
                f"Gimbal lock on #{target.track_id} ({target.description})",
                {"track_id": target.track_id},
            )
            return _result(
                "success",
                f"Gimbal lock on `#{target.track_id} {target.description}`: the camera will stay "
                "pointed at it during manual moves until Gimbal lock is released in the Manual tab.",
                extra={"gimbal_lock": True},
            )
        self._disable_gimbal_lock()
        self._emit("gimbal_lock_released", "Gimbal lock released; target lock kept.", {})
        return _result(
            "cleared",
            "Gimbal lock released. The target lock is kept; use Clear in the Lock section to drop it.",
            extra={"gimbal_lock": False},
        )

    def _gimbal_lock_step(self, target: TrackedTarget, snap: VisionSnapshot) -> None:
        """One follower tick: update the target estimate on a new frame, then govern the servo.

        Mirrors the approach loop's aim chain: low-pass world-bearing/pitch estimates (so SAM
        mask jitter never becomes camera motion) feed an acceleration-limited servo governor
        whose output is the only thing ever commanded. Aiming straight at each frame's mask
        centre instead steps the camera in visible jumps per focus frame - motion no real
        gimbal can make, since a real servo ramps velocity up and brakes into the target.
        """
        cur = self._current_gimbal_angles()
        if cur is None:
            return
        now = time.monotonic()
        # Filtered heading + current pose, once per tick: the world->nose conversion uses the
        # filtered heading so nose sway/hunting is not fed straight into the gimbal demand
        # (which coupled the two servos into a visible swing), and the anchor line of sight
        # below uses the live pose so translation moves the aim continuously.
        heading_f = self._gl_heading_f
        pose_now: tuple[float, float, float] | None = None
        try:
            telem = self.controller.flight.telemetry()
        except Exception:
            telem = None
        if telem is not None:
            raw_hdg = getattr(telem, "heading_deg", None)
            if isinstance(raw_hdg, (int, float)) and not isinstance(raw_hdg, bool):
                if heading_f is None:
                    heading_f = float(raw_hdg)
                else:
                    dt_h = (
                        0.05
                        if self._gl_heading_ts is None
                        else max(0.005, min(0.30, now - self._gl_heading_ts))
                    )
                    heading_f = wrap_angle_deg(
                        heading_f
                        + (1.0 - math.exp(-dt_h / 0.30)) * wrap_angle_deg(float(raw_hdg) - heading_f)
                    )
                self._gl_heading_ts = now
            pose = getattr(telem, "pose", None)
            if pose is not None:
                try:
                    pose_now = (float(pose.north_m), float(pose.east_m), float(pose.up_m))
                except (AttributeError, TypeError, ValueError):
                    pose_now = None
        self._gl_heading_f = heading_f
        if int(snap.frame_id) != self._gl_last_frame_id:
            self._gl_last_frame_id = int(snap.frame_id)
            h_px, w_px = snap.bgr_frame.shape[:2]
            dx_deg, dy_deg = pixel_offset_to_angles_deg(
                target.center_norm[0] - 0.5,
                target.center_norm[1] - 0.5,
                self._hfov_deg,
                w_px,
                h_px,
            )
            cap_pitch = getattr(snap, "capture_gimbal_pitch_deg", None)
            cap_yaw = getattr(snap, "capture_gimbal_yaw_deg", None)
            cap_heading = getattr(snap, "capture_heading_deg", None)
            raw_pitch = (float(cap_pitch) if cap_pitch is not None else cur[0]) - dy_deg
            raw_yaw_world: float | None = None
            if cap_heading is not None and cap_yaw is not None:
                raw_yaw_world = wrap_angle_deg(float(cap_heading) + float(cap_yaw) + dx_deg)
                # World-bearing of the target at capture time, re-expressed against the
                # nose each tick, so a heading-holding (or turning) manual move keeps aim.
                raw_world = wrap_angle_deg(float(cap_heading) + float(cap_yaw) + dx_deg)
                if self._gl_est_world_yaw is None:
                    self._gl_est_world_yaw = raw_world
                else:
                    self._gl_est_world_yaw = wrap_angle_deg(
                        self._gl_est_world_yaw
                        + 0.25 * wrap_angle_deg(raw_world - self._gl_est_world_yaw)
                    )
                self._gl_est_rel_yaw = None
            else:
                raw_rel = (float(cap_yaw) if cap_yaw is not None else cur[1]) + dx_deg
                if heading_f is not None:
                    raw_yaw_world = wrap_angle_deg(heading_f + raw_rel)
                if self._gl_est_rel_yaw is None:
                    self._gl_est_rel_yaw = raw_rel
                else:
                    self._gl_est_rel_yaw += 0.25 * (raw_rel - self._gl_est_rel_yaw)
                self._gl_est_world_yaw = None
            if self._gl_est_pitch is None:
                self._gl_est_pitch = raw_pitch
            else:
                self._gl_est_pitch += 0.25 * (raw_pitch - self._gl_est_pitch)
            # World-position anchor correction (slow, outlier-gated): a fixed point the line
            # of sight is recomputed from the live pose every tick, so translating or turning
            # slews the camera continuously instead of drifting off and snapping back.
            dist_m = getattr(target, "distance_m", None)
            if (
                pose_now is not None
                and raw_yaw_world is not None
                and isinstance(dist_m, (int, float))
                and not isinstance(dist_m, bool)
                and math.isfinite(float(dist_m))
                and float(dist_m) > 0.5
            ):
                yaw_r = math.radians(raw_yaw_world)
                pitch_r = math.radians(raw_pitch)
                dist_f = float(dist_m)
                meas = (
                    pose_now[0] + dist_f * math.cos(pitch_r) * math.cos(yaw_r),
                    pose_now[1] + dist_f * math.cos(pitch_r) * math.sin(yaw_r),
                    pose_now[2] + dist_f * math.sin(pitch_r),
                )
                if self._gl_anchor_pos is None:
                    self._gl_anchor_pos = meas
                    self._gl_anchor_ts = now
                else:
                    dh = math.hypot(
                        meas[0] - self._gl_anchor_pos[0], meas[1] - self._gl_anchor_pos[1]
                    )
                    if dh <= max(1.5, 0.6 * dist_f):
                        dt_a = (
                            0.05
                            if self._gl_anchor_ts is None
                            else max(0.005, min(1.0, now - self._gl_anchor_ts))
                        )
                        alpha_a = 1.0 - math.exp(-dt_a / 0.8)
                        self._gl_anchor_pos = tuple(
                            a + alpha_a * (m - a) for a, m in zip(self._gl_anchor_pos, meas)
                        )  # type: ignore[assignment]
                        self._gl_anchor_ts = now
        desired_pitch: float | None = None
        desired_yaw: float | None = None
        if self._gl_anchor_pos is not None and pose_now is not None:
            rel_n = self._gl_anchor_pos[0] - pose_now[0]
            rel_e = self._gl_anchor_pos[1] - pose_now[1]
            rel_u = self._gl_anchor_pos[2] - pose_now[2]
            horiz = math.hypot(rel_n, rel_e)
            if horiz > 0.05 or abs(rel_u) > 0.05:
                if heading_f is not None:
                    desired_yaw = wrap_angle_deg(
                        math.degrees(math.atan2(rel_e, rel_n)) - heading_f
                    )
                if horiz > 0.05:
                    desired_pitch = math.degrees(math.atan2(rel_u, horiz))
        if desired_pitch is None:
            if self._gl_est_pitch is None:
                return
            desired_pitch = self._gl_est_pitch
        if desired_yaw is None:
            if self._gl_est_world_yaw is not None and heading_f is not None:
                desired_yaw = wrap_angle_deg(self._gl_est_world_yaw - heading_f)
            elif self._gl_est_rel_yaw is not None:
                desired_yaw = self._gl_est_rel_yaw
            else:
                return
        p_min, p_max, y_lim = self._gimbal_limits()
        desired_pitch = max(p_min, min(p_max, self._gl_est_pitch))
        desired_yaw = max(-y_lim, min(y_lim, desired_yaw))

        if self._gl_gov_p is None or self._gl_gov_y is None:
            self._gl_gov_p, self._gl_gov_y = cur
            self._gl_gov_vp = 0.0
            self._gl_gov_vy = 0.0
            self._gl_last_ts = now
        dt_s = 0.05 if self._gl_last_ts is None else max(0.001, min(0.25, now - self._gl_last_ts))
        self._gl_last_ts = now
        gimbal_settings = getattr(self.gimbal, "settings", None)
        try:
            servo_max_vel = float(getattr(gimbal_settings, "default_slew_rate_deg_s", 45.0))
        except (TypeError, ValueError):
            servo_max_vel = 45.0
        servo_max_vel = max(15.0, min(45.0, servo_max_vel))
        self._gl_gov_p, self._gl_gov_vp = _servo_axis_deg(
            self._gl_gov_p, self._gl_gov_vp, desired_pitch, dt_s,
            max_vel_deg_s=servo_max_vel, max_acc_deg_s2=90.0,
        )
        self._gl_gov_y, self._gl_gov_vy = _servo_axis_deg(
            self._gl_gov_y, self._gl_gov_vy, desired_yaw, dt_s,
            max_vel_deg_s=servo_max_vel, max_acc_deg_s2=90.0, wrap=True,
        )
        self._gl_gov_p = max(p_min, min(p_max, self._gl_gov_p))
        self._gl_gov_y = max(-y_lim, min(y_lim, self._gl_gov_y))
        self._point_gimbal_smooth(
            self._gl_gov_p, self._gl_gov_y, speed_deg_s=servo_max_vel, min_delta_deg=0.1
        )

    def _gimbal_lock_loop(self) -> None:
        """Background gimbal follower for manual flight; pauses while a flying skill owns aim."""
        try:
            while not self._gimbal_lock_stop.is_set():
                if not self.gimbal_lock_enabled():
                    break
                with self._state_lock:
                    skill_active = self._active_skill_name is not None
                if skill_active:
                    # The flying skill's servo owns the gimbal; forget our estimates so
                    # resuming later re-seeds from the live gimbal instead of jumping.
                    self._reset_gimbal_lock_servo()
                    self._gimbal_lock_stop.wait(timeout=0.05)
                    continue
                target = self.vision.locked_target()
                if target is None:
                    # The target lock itself went away (Clear, emergency, mode switch):
                    # there is nothing left for the gimbal to follow.
                    self._disable_gimbal_lock()
                    break
                try:
                    snap = self.vision.latest_snapshot()
                except Exception:
                    snap = None
                if (
                    snap is not None
                    and getattr(target, "visible", False)
                    and getattr(target, "tracker_state", "tracking") != "out_of_view"
                ):
                    self._gimbal_lock_step(target, snap)
                self._gimbal_lock_stop.wait(timeout=0.05)
        finally:
            with self._state_lock:
                if self._gimbal_lock_thread is threading.current_thread():
                    self._gimbal_lock_thread = None

    def notify_reid_switch(self) -> None:
        """Kept for event-hook compatibility."""
        return None

    def _emit(self, kind: str, summary: str, data: dict[str, Any] | None = None) -> None:
        if self._event_callback is None:
            return
        try:
            self._event_callback(kind, summary, dict(data or {}))
        except Exception:
            pass

    def _begin_skill(
        self,
        skill_name: str,
        environment: Literal["indoor", "outdoor"] | None,
    ) -> threading.Event:
        """Cancel any active skill cleanly and acquire exclusive skill token."""
        with self._skill_lock:
            prev_cancel = self._active_cancel
            if prev_cancel is not None:
                prev_cancel.set()
            self.controller.stop_and_hover()

            deadline = time.monotonic() + 1.5
            while self._active_thread_id is not None and time.monotonic() < deadline:
                time.sleep(0.02)

            if environment is not None:
                self.vision.set_environment_mode(environment)
                self.controller.set_environment_mode(environment)

            cancel = threading.Event()
            self._active_cancel = cancel
            self._active_thread_id = threading.get_ident()
            with self._state_lock:
                self._active_skill_name = skill_name
                self._gimbal_last_cmd = None
            if hasattr(self.grounding, "begin_skill"):
                self.grounding.begin_skill()
            else:
                self.grounding.reset_skill_budget()
            self._emit("skill_started", f"Started {skill_name}", {"skill": skill_name})
            return cancel

    def _end_skill(self, cancel: threading.Event, skill_name: str, status: str) -> None:
        self.controller.stop_and_hover()
        with self._state_lock:
            if self._active_skill_name == skill_name:
                self._active_skill_name = None
        if self._active_cancel is cancel:
            self._active_thread_id = None
        self._emit("skill_finished", f"Finished {skill_name}: {status}", {"skill": skill_name, "status": status})

    def stop_and_hover(self, *, clear_lock: bool = False) -> dict[str, Any]:
        """Cancel any active skill immediately and command zero velocity hover."""
        cancel = self._active_cancel
        if cancel is not None:
            cancel.set()
        self.controller.stop_and_hover()
        with self._state_lock:
            self._active_skill_name = None
            self._gimbal_last_cmd = None
            if clear_lock:
                self._lock_info = None
                self._active_description = None
        if clear_lock:
            # An emergency/mode-switch stop drops the target lock, so the gimbal follower
            # goes with it. A plain stop (manual move) keeps both locks.
            self._disable_gimbal_lock()
            self.vision.clear_lock()
            self.vision.set_hud_state("idle")
        else:
            locked = self.vision.locked_target()
            if locked is not None:
                self.vision.set_hud_state("locked", locked.description)
            else:
                self.vision.set_hud_state("idle")
        return _result("stopped", "Active skill cancelled; hovering in place.")

    def clear_target_lock(self) -> dict[str, Any]:
        """Explicitly drop the current DAM4SAM (SAM 2.1) target lock and return HUD to idle."""
        self._disable_gimbal_lock()
        with self._state_lock:
            self._lock_info = None
            self._active_description = None
        self.vision.clear_lock()
        self.vision.set_hud_state("idle")
        self._emit("target_lock_cleared", "Visual target lock cleared.", {})
        return _result("cleared", "Target lock cleared.")

    def _current_heading_deg(self) -> float:
        """Current compass heading (0 = north, clockwise).

        Telemetry ``heading_deg`` is authoritative; the local NED ``Pose`` carries only
        north/east/up, so using ``pose.yaw_deg`` here silently returned 0 and mislabeled every
        panorama tile's compass heading.
        """
        telem = self.controller.flight.telemetry()
        heading = getattr(telem, "heading_deg", None)
        if isinstance(heading, (int, float)) and not isinstance(heading, bool):
            return float(heading) % 360.0
        pose = getattr(telem, "pose", None)
        yaw = getattr(pose, "yaw_deg", None) if pose is not None else None
        return float(yaw) % 360.0 if isinstance(yaw, (int, float)) and not isinstance(yaw, bool) else 0.0

    def _current_gimbal_angles(self) -> tuple[float, float] | None:
        if self.gimbal is None:
            return None
        try:
            att = self.gimbal.attitude()
        except Exception:
            return None
        if att is None:
            return None
        return float(att.pitch_deg), float(att.yaw_deg)

    def _aim_gimbal_at_target(self, target: TrackedTarget, frame_shape: Sequence[int]) -> None:
        """Point the gimbal at an accepted lock's center (never called for a rejected seed)."""
        cur_g = self._current_gimbal_angles()
        if cur_g is None or not target.visible:
            return
        h, w = int(frame_shape[0]), int(frame_shape[1])
        dx_deg, dy_deg = pixel_offset_to_angles_deg(
            target.center_norm[0] - 0.5,
            target.center_norm[1] - 0.5,
            self._hfov_deg,
            w,
            h,
        )
        p_min, p_max, y_lim = self._gimbal_limits()
        self._point_gimbal_smooth(
            max(p_min, min(p_max, cur_g[0] - dy_deg)),
            max(-y_lim, min(y_lim, cur_g[1] + dx_deg)),
            speed_deg_s=55.0,
            min_delta_deg=0.5,
        )

    def _fly_closer_hint(
        self, target: TrackedTarget, snap: VisionSnapshot
    ) -> dict[str, Any] | None:
        """Concrete bounded fly-closer leg for a too-small seed, or None without an estimate.

        Halving the horizontal distance roughly quadruples the mask area, which is what a
        too-small seed needs; the leg is capped at 8 m (the bounded-leg guidance) and holds
        altitude. The estimate projects the seed ray from the inspected frame's capture
        pose/attitude when retained, else from live telemetry (noted in `basis`). This is
        advice for the agent's own goto - nothing flies on a rejected seed by itself.
        """
        dist = getattr(target, "distance_m", None)
        if not isinstance(dist, (int, float)) or isinstance(dist, bool) or not math.isfinite(float(dist)) or float(dist) <= 0.2:
            return None
        dist = float(dist)
        h_f, w_f = snap.bgr_frame.shape[:2]
        dx_deg, dy_deg = pixel_offset_to_angles_deg(
            float(target.center_norm[0]) - 0.5,
            float(target.center_norm[1]) - 0.5,
            self._hfov_deg,
            w_f,
            h_f,
        )
        heading = getattr(snap, "capture_heading_deg", None)
        if not isinstance(heading, (int, float)) or isinstance(heading, bool):
            heading = self._current_heading_deg()
        pitch = getattr(snap, "capture_gimbal_pitch_deg", None)
        yaw = getattr(snap, "capture_gimbal_yaw_deg", None)
        if not isinstance(pitch, (int, float)) or not isinstance(yaw, (int, float)):
            cur_g = self._current_gimbal_angles()
            if cur_g is not None:
                pitch = pitch if isinstance(pitch, (int, float)) else cur_g[0]
                yaw = yaw if isinstance(yaw, (int, float)) else cur_g[1]
            else:
                pitch = pitch if isinstance(pitch, (int, float)) else 0.0
                yaw = yaw if isinstance(yaw, (int, float)) else 0.0
        capture_pose = getattr(snap, "capture_pose", None)
        if capture_pose is not None:
            pose_n, pose_e, pose_u = (float(v) for v in capture_pose[:3])
            basis = f"capture pose and attitude of frame {snap.frame_id}"
        else:
            pose = getattr(self.controller.flight.telemetry(), "pose", None)
            if pose is None:
                return None
            pose_n = float(getattr(pose, "north_m", 0.0))
            pose_e = float(getattr(pose, "east_m", 0.0))
            pose_u = float(getattr(pose, "up_m", 0.0))
            basis = f"live pose and attitude; inspected frame {snap.frame_id} retained, vehicle may have moved since"
        world_yaw = wrap_angle_deg(float(heading) + float(yaw) + dx_deg)
        ray_pitch = max(-85.0, min(45.0, float(pitch) - dy_deg))
        horizontal = dist * math.cos(math.radians(ray_pitch))
        yaw_rad = math.radians(world_yaw)
        world_pose = {
            "north_m": round(pose_n + horizontal * math.cos(yaw_rad), 2),
            "east_m": round(pose_e + horizontal * math.sin(yaw_rad), 2),
            "up_m": round(pose_u + dist * math.sin(math.radians(ray_pitch)), 2),
        }
        hint: dict[str, Any] = {
            "estimated_distance_m": round(dist, 2),
            "estimated_horizontal_distance_m": round(horizontal, 2),
            "estimated_world_bearing_deg": round(world_yaw, 1),
            "estimated_world_pose": world_pose,
            "basis": basis,
        }
        travel = horizontal - max(5.0, 0.5 * horizontal)
        if travel < 1.0:
            hint["suggested_goto"] = None
            hint["suggested_travel_m"] = 0.0
            return hint
        travel = min(8.0, travel)
        hint["suggested_travel_m"] = round(travel, 2)
        hint["suggested_goto"] = {
            "north_m": round(pose_n + travel * math.cos(yaw_rad), 2),
            "east_m": round(pose_e + travel * math.sin(yaw_rad), 2),
            "up_m": round(pose_u, 2),
        }
        return hint

    def _gimbal_limits(self) -> tuple[float, float, float]:
        """(pitch_min, pitch_max, yaw_limit) of the mounted gimbal, in degrees."""
        settings = getattr(self.gimbal, "settings", None)
        return (
            float(getattr(settings, "pitch_min_deg", -90.0)),
            float(getattr(settings, "pitch_max_deg", 45.0)),
            float(getattr(settings, "yaw_limit_deg", 160.0)),
        )

    def _point_gimbal_smooth(
        self,
        pitch_deg: float,
        yaw_deg: float,
        *,
        speed_deg_s: float = 55.0,
        min_delta_deg: float = 0.4,
        immediate: bool = False,
    ) -> tuple[float, float] | None:
        """Command gimbal to clamped `(pitch_deg, yaw_deg)` if available and unlocked."""
        if self.gimbal is None:
            return None
        try:
            if self.gimbal.attitude() is None:
                return None
        except Exception:
            return None
        if self.executor is not None and hasattr(self.executor, "get_state"):
            try:
                st = self.executor.get_state()
                pl = st.get("precision_landing") if isinstance(st, Mapping) else None
                if (
                    st.get("pilot_override")
                    or st.get("operator_lock")
                    or (isinstance(pl, Mapping) and pl.get("camera_lock"))
                ):
                    return None
            except Exception:
                pass
        p_min, p_max, y_lim = self._gimbal_limits()
        pitch = max(p_min, min(p_max, float(pitch_deg)))
        yaw = max(-y_lim, min(y_lim, float(yaw_deg)))

        last = self._gimbal_last_cmd
        if (
            min_delta_deg > 0.0
            and last is not None
            and abs(pitch - last[0]) < min_delta_deg
            and abs(yaw - last[1]) < min_delta_deg
        ):
            return last

        self._gimbal_last_cmd = (pitch, yaw)
        if self.executor is not None and hasattr(self.executor, "_look_pitch_deg"):
            try:
                with self.executor._lock:
                    self.executor._look_pitch_deg = pitch
                    self.executor._look_yaw_deg = yaw
            except Exception:
                pass
        try:
            if immediate:
                self.gimbal.point(pitch, yaw, immediate=True)
            else:
                self.gimbal.point(pitch, yaw, speed_deg_s=speed_deg_s)
        except TypeError:
            try:
                self.gimbal.point(pitch, yaw, speed_deg_s=speed_deg_s)
            except TypeError:
                try:
                    self.gimbal.point(pitch, yaw)
                except Exception:
                    return None
            except Exception:
                return None
        except Exception:
            return None
        return (pitch, yaw)

    def _hold_gimbal_current(self) -> None:
        """Cancel any pending gimbal slew by holding the current measured attitude."""
        is_slewing = getattr(self.gimbal, "is_slewing", None) if self.gimbal is not None else None
        if not callable(is_slewing):
            return
        try:
            if not is_slewing():
                return
        except Exception:
            return
        cur = self._current_gimbal_angles()
        if cur is not None:
            self._gimbal_last_cmd = None
            self._point_gimbal_smooth(cur[0], cur[1], immediate=True, min_delta_deg=0.0)

    def _prepare_airborne_flight(self, cancel: threading.Event) -> dict[str, Any] | None:
        """Wait for any running executor `take_off` task and verify vehicle is ready to fly."""
        if self.executor is not None and hasattr(self.executor, "get_state"):
            deadline = time.monotonic() + 35.0
            while not cancel.is_set() and time.monotonic() < deadline:
                try:
                    st = self.executor.get_state()
                except Exception:
                    break
                if st.get("active_skill") != "take_off":
                    break
                cancel.wait(timeout=0.1)
            if cancel.is_set():
                return _result("stopped", "Skill cancelled while waiting for takeoff.")

        telem = self.controller.flight.telemetry()
        pose = getattr(telem, "pose", None)
        up_m = float(getattr(pose, "up_m", 0.0)) if pose is not None else 0.0
        if not getattr(telem, "armed", False) and (pose is None or up_m < 0.25):
            return _result(
                "not_airborne",
                "Vehicle is disarmed on the ground. Call take_off and wait_for_task until airborne first.",
                error_kind="not_airborne",
            )
        return None

    def _wait_snapshot(self, cancel: threading.Event, timeout_s: float = 1.5) -> VisionSnapshot | None:
        deadline = time.monotonic() + timeout_s
        while not cancel.is_set():
            snap = self.vision.latest_snapshot()
            if snap is not None and (time.monotonic() - snap.timestamp) <= 1.0:
                return snap
            if time.monotonic() >= deadline:
                return self.vision.latest_snapshot()
            cancel.wait(timeout=0.03)
        return None

    def _apply_env_and_standoff(
        self,
        distance_m: float,
        description: str | None,
        base_classes: Sequence[str] | None,
    ) -> tuple[float, bool]:
        env = self.controller.environment_mode
        return clamp_person_standoff(
            distance_m,
            environment=env,
            description=description,
            base_classes=base_classes,
            locked_class_name=None,
        )

    def _apply_env_and_bounds(
        self,
        distance_m: float,
        max_distance_m: float | None,
        description: str | None,
        base_classes: Sequence[str] | None,
    ) -> tuple[float, float, bool]:
        env = self.controller.environment_mode
        return resolve_target_distance_bounds(
            distance_m,
            max_distance_m=max_distance_m,
            environment=env,
            description=description,
            base_classes=base_classes,
        )

    def _yaw_step(self, cancel: threading.Event, step_deg: float) -> str | None:
        """Rotate by `step_deg` degrees, closed-loop on the compass heading.

        The old implementation commanded a fixed yaw rate for a timed duration
        and never read the heading back, so every step under- or over-rotated by
        several degrees and the errors accumulated (a full panorama could end
        well off its start heading with nothing in the result showing it). This
        version commands a rate proportional to the remaining heading error
        (capped, with a small minimum rate) and stops within 2 degrees of the
        target heading, with a bounded deadline so a heading that never updates
        still ends the step instead of spinning forever.
        """
        yaw_rate_cap = min(self.controller.profile.max_yaw_rate_deg_s, 30.0)
        target_deg = wrap_angle_deg(self._current_heading_deg() + float(step_deg))
        nominal_s = abs(float(step_deg)) / max(5.0, yaw_rate_cap)
        deadline = time.monotonic() + max(2.0, nominal_s * 2.0 + 1.0)
        self.controller.begin_streaming(require_perception=False)
        while time.monotonic() < deadline and not cancel.is_set():
            if self.controller.pilot_override_triggered:
                self.controller.stop_and_hover()
                return "pilot_override"
            err_deg = float(wrap_angle_deg(target_deg - self._current_heading_deg()))
            if abs(err_deg) <= 2.0:
                break
            rate = max(-yaw_rate_cap, min(yaw_rate_cap, 1.2 * err_deg))
            if abs(rate) < 6.0:
                rate = 6.0 if err_deg > 0 else -6.0
            self.controller.set_command(0.0, 0.0, 0.0, rate)
            cancel.wait(timeout=0.04)
        self.controller.stop_and_hover()
        if cancel.is_set():
            return "stopped"
        cancel.wait(timeout=0.12)
        return None

    def _summarize_compass_views(
        self,
        raw_views: Sequence[tuple[float, float, int, np.ndarray, float | None]],
    ) -> tuple[bytes | None, list[dict[str, Any]], float | None]:
        """Downsample to up to 4 evenly spaced views, render 2x2 panorama JPEG, and find best open heading."""
        if not raw_views:
            return None, [], None
        if len(raw_views) > 4:
            idxs = [0, len(raw_views) // 4, len(raw_views) // 2, (3 * len(raw_views)) // 4]
            chosen = [raw_views[i] for i in idxs]
        else:
            chosen = list(raw_views)

        panorama = build_compass_panorama([(hdg, rel, bgr, clr) for hdg, rel, _fid, bgr, clr in chosen])
        # build_compass_panorama always renders four 640x480 tiles into a 1280x960 2x2 JPEG,
        # resizing each source frame to that tile size.
        tile_w, tile_h = 640, 480
        tile_origins = [(0, 0), (tile_w, 0), (0, tile_h), (tile_w, tile_h)]
        summary: list[dict[str, Any]] = []
        best_heading: float | None = None
        best_clear = -1.0
        for idx, (hdg, rel, frame_id, _, clr) in enumerate(chosen):
            origin = tile_origins[idx] if idx < len(tile_origins) else (0, 0)
            summary.append({
                "heading_deg": round(hdg, 1),
                "relative_deg": round(rel, 1),
                "frame_id": int(frame_id),
                "tile_origin_px": [int(origin[0]), int(origin[1])],
                "tile_size_px": [int(tile_w), int(tile_h)],
                "clearance_m": None if clr is None else round(clr, 2),
            })
            if clr is not None and clr > best_clear:
                best_clear = clr
                best_heading = round(hdg, 1)
        return panorama, summary, best_heading

    def look_around(
        self,
        num_views: int = 4,
        pitch_deg: float = -15.0,
        environment: Literal["indoor", "outdoor"] | None = None,
        include_tiles: bool = True,
    ) -> dict[str, Any]:
        """Capture an annotated 2x2 compass panorama (0 cloud spotter calls) with Depth Anything V2 clearances.

        Each view's source frame is pinned and reported as ``frame_id``, so an agent can call
        ``zoom_frame(point=[x, y], frame_id=<view frame_id>, zoom=4)`` on a tile without turning
        the drone back. The stitched panorama JPEG itself is not a camera frame and has no frame_id.
        With `include_tiles` (default) the result also carries each view as its own JPEG
        (`tile_jpegs`, in `views` order): reading a point in a single tile picture is far
        more reliable than estimating tile-local coordinates inside the stitched panorama.
        """
        cancel = self._begin_skill("look_around", environment)
        try:
            not_ready = self._prepare_airborne_flight(cancel)
            if not_ready is not None:
                return not_ready

            n = max(1, min(4, int(num_views)))
            self.vision.set_hud_state("scanning", f"{n}-view look around")
            self._point_gimbal_smooth(float(pitch_deg), 0.0, speed_deg_s=60.0)

            views: list[tuple[float, float, int, np.ndarray, float | None]] = []
            start_hdg = self._current_heading_deg()
            step_deg = 360.0 / float(n)

            for i in range(n):
                if cancel.is_set():
                    return _result("stopped", "look_around cancelled.")
                if self.controller.pilot_override_triggered:
                    return _result("pilot_override", "Pilot override active; yielded control.")
                snap = self._wait_snapshot(cancel, timeout_s=1.2)
                if snap is None:
                    return _result("error", "No camera frames available from VisionEngine.")
                hdg = self._current_heading_deg()
                rel = round(i * step_deg, 1)
                if hdg == start_hdg and i > 0:
                    hdg = (start_hdg + rel) % 360.0
                # Keep each tile's source frame so an agent can zoom that view later without
                # turning the drone back; the stitched panorama itself is not a camera frame.
                self.vision.pin_frame(snap.frame_id)
                self._emit(
                    "view_captured",
                    f"Captured view {i + 1}/{n}",
                    {"view_index": i + 1, "num_views": n, "frame_id": int(snap.frame_id), "tool": "look_around"},
                )
                views.append((hdg, rel, int(snap.frame_id), snap.bgr_frame.copy(), snap.clearance_m))
                if i + 1 < n:
                    err = self._yaw_step(cancel, step_deg)
                    if err == "pilot_override":
                        return _result("pilot_override", "Pilot override active; yielded control.")
                    if err == "stopped":
                        return _result("stopped", "look_around cancelled.")

            # Turn back to the START heading itself (not one more relative step):
            # the measured remainder absorbs whatever error the sweep accumulated.
            if n > 1:
                _remaining = float(wrap_angle_deg(start_hdg - self._current_heading_deg()))
                self._yaw_step(cancel, _remaining)
            end_hdg = self._current_heading_deg()
            heading_drift_deg = round(float(wrap_angle_deg(end_hdg - start_hdg)), 1)

            panorama, view_summary, best_heading = self._summarize_compass_views(views)
            self._emit(
                "look_around_complete",
                f"Captured {len(views)}-view compass panorama (best open heading: {best_heading})",
                {"views": view_summary, "best_open_heading_deg": best_heading},
            )
            _panorama_extra: dict[str, Any] = {
                "views": view_summary,
                "best_open_heading_deg": best_heading,
                "start_heading_deg": round(float(start_hdg), 1),
                "end_heading_deg": round(float(end_hdg), 1),
                "heading_drift_deg": heading_drift_deg,
                "next": (
                    "views[] is in panorama order and reports tile_origin_px/tile_size_px: "
                    "top-left (0,0), top-right (640,0), bottom-left (0,480), bottom-right "
                    "(640,480) for 640x480 tiles. To zoom a tile, subtract its origin from the "
                    "panorama pixel, divide by its tile size to get [x, y] within that tile, and "
                    "call zoom_frame(point=[x, y], frame_id=<views[i].frame_id>, zoom=4). "
                    "The stitched panorama itself has no frame_id. A target in one tile is not in "
                    "the live picture after the panorama turns back: easiest is "
                    "look(pitch_deg=-25, heading_deg=<that view's heading_deg>), then "
                    "capture_snapshot() and lock in that normal picture. "
                    f"The drone now faces {round(float(end_hdg), 1)} deg "
                    f"(heading_drift_deg={heading_drift_deg:+} from the start heading); before any "
                    "nose-relative move (forward/right) check heading_deg, or use a goto "
                    "measured from home (north_m/east_m) for a leg to a place."
                ),
            }
            if include_tiles:
                _panorama_extra["tile_jpegs"] = [_raw_jpeg(_bgr) for _hdg, _rel, _fid, _bgr, _clr in views]
                _panorama_extra["tile_image_count"] = len(views)
                _panorama_extra["next"] += (
                    " Tile pictures follow the panorama in views[] order (tile_jpegs / "
                    "separate image blocks): each tile is its own picture with "
                    "frame_id=views[i].frame_id, so read a point directly in that tile "
                    "picture instead of converting stitched-panorama coordinates."
                )
            return _result(
                "success",
                f"Captured {len(views)}-view 360 compass panorama (0 cloud calls). Best open heading: {best_heading} deg.",
                snapshot_jpeg=panorama,
                cloud_calls=0,
                extra=_panorama_extra,
            )
        finally:
            self.vision.set_hud_state("idle")
            self._end_skill(cancel, "look_around", "done")

    def _lock_from_locate_result(
        self,
        res: LocateTargetResult,
        snap: VisionSnapshot,
        description: str,
        *,
        hud_phase: str = "locked",
        init_frame_bgr: np.ndarray | None = None,
        seed_snapshot: VisionSnapshot | None = None,
        candidate_id: int | None = None,
        coord_grid: bool = False,
        aim_gimbal: bool = True,
    ) -> tuple[TrackedTarget, dict[str, Any], bytes, VisionSnapshot]:
        if res.bbox_norm is None and res.point_norm is None and candidate_id is None:
            raise ValueError("Provide a point, box, or candidate id")
        coords = {"point_norm": res.point_norm, "bbox_norm": res.bbox_norm}
        if self._uses_oracle:
            target, snap = self.vision.lock_oracle_target(
                description, seed_snapshot or snap, candidate_id=candidate_id, **coords
            )
            if target.entity_id is None:
                with self._state_lock:
                    self._lock_info = None
                    self._active_description = None
                raise _OracleTargetNotFound("No GTA object matched the target in that image.")
        else:
            if candidate_id is not None:
                raise ValueError("Candidate ids are only available with Game truth (GTA)")
            lock_kwargs: dict[str, Any] = {**coords, "bgr_frame": snap.bgr_frame}
            if init_frame_bgr is not None:
                lock_kwargs["init_frame_bgr"] = init_frame_bgr
            target = self.vision.lock_target(description, **lock_kwargs)
        raw_bgr = snap.bgr_frame
        self.vision.set_hud_state(hud_phase)
        if aim_gimbal:
            self._aim_gimbal_at_target(target, raw_bgr.shape)
        lock = {
            "lock_kind": "track",
            "track_id": target.track_id,
            "description": target.description,
            "provider": res.provider,
            "tracker_state": target.tracker_state,
            "bbox_norm": [round(float(v), 4) for v in target.bbox_norm] if target.bbox_norm is not None else None,
            "point_norm": [round(float(v), 4) for v in res.point_norm] if res.point_norm else None,
            "distance_m": None if target.distance_m is None else round(target.distance_m, 2),
            "bearing_deg": round(target.bearing_deg, 1),
            "tracking_score": round(target.tracking_score, 3),
            "confidence": round(res.confidence, 3),
            "used_point_fallback": res.used_point_fallback,
            "reason": res.reason,
            "identity_unverified": False,
            "seed_source": getattr(target, "seed_source", "prompt"),
            "seed_match_score": getattr(target, "seed_match_score", None),
            "seed_area_ratio": getattr(target, "seed_area_ratio", None),
            "seed_stale": bool(getattr(target, "seed_stale", False)),
        }
        if target.entity_id is not None:
            lock["entity_id"] = target.entity_id
            lock["visible"] = target.visible
        with self._state_lock:
            self._lock_info = lock
            self._active_description = target.description
        snap_jpeg = render_target_snapshot_jpeg(raw_bgr, target, phase=hud_phase, coord_grid=coord_grid)
        return target, lock, snap_jpeg, snap

    def _seed_agent_lock(
        self,
        snap: VisionSnapshot,
        *,
        point: Sequence[float] | None,
        bbox: Sequence[float] | None,
        description: str,
        box_size: float | None = None,
        coord_space: str = "norm",
        frame_id: int | None = None,
        candidate_id: int | None = None,
        hud_phase: str = "locked",
        coord_grid: bool = False,
        aim_gimbal: bool = True,
    ) -> tuple[TrackedTarget, dict[str, Any], bytes, VisionSnapshot]:
        desc = str(description or "target").strip() or "target"
        init_frame_bgr = None
        seed_snapshot = snap
        seed_frame_id = int(snap.frame_id)
        seed_frame_expired = False
        if frame_id is not None and int(frame_id) != int(snap.frame_id):
            if self._uses_oracle:
                historical = self.vision.get_snapshot_by_id(int(frame_id))
                if historical is None:
                    raise _OracleTargetNotFound("That camera image is no longer available. Capture a new one.")
                seed_snapshot = historical
                seed_frame_id = int(frame_id)
            elif hasattr(self.vision, "get_frame_by_id"):
                found = self.vision.get_frame_by_id(int(frame_id))
                if found is not None:
                    init_frame_bgr, _hist_depth = found
                    seed_frame_id = int(frame_id)
                else:
                    seed_frame_expired = True
            else:
                seed_frame_expired = True

        coord_frame = init_frame_bgr if init_frame_bgr is not None else seed_snapshot.bgr_frame
        norm_pt, norm_box, space_used = _normalize_agent_coords_ex(
            point, bbox, coord_frame.shape, coord_space=coord_space
        )
        if not self._uses_oracle and norm_box is None and norm_pt is not None and box_size is not None and math.isfinite(float(box_size)):
            half = max(0.04, min(0.80, float(box_size))) * 0.5
            x1 = max(0.0, min(0.96, norm_pt[0] - half))
            y1 = max(0.0, min(0.96, norm_pt[1] - half))
            norm_box = (x1, y1, max(x1 + 0.03, min(1.0, norm_pt[0] + half)), max(y1 + 0.03, min(1.0, norm_pt[1] + half)))

        if not self._uses_oracle and norm_pt is None and norm_box is not None:
            norm_pt = (0.5 * (norm_box[0] + norm_box[2]), 0.5 * (norm_box[1] + norm_box[3]))

        res = LocateTargetResult(
            found=True,
            bbox_norm=norm_box,
            point_norm=norm_pt,
            confidence=1.0,
            reason=f"Game truth match for {desc}" if self._uses_oracle else f"Agent coordinate lock for {desc}",
            provider="oracle" if self._uses_oracle else "agent",
            used_point_fallback=(norm_box is None and candidate_id is None),
        )
        target, lock, snap_jpeg, snap = self._lock_from_locate_result(
            res,
            snap,
            desc,
            hud_phase=hud_phase,
            init_frame_bgr=init_frame_bgr,
            seed_snapshot=seed_snapshot,
            candidate_id=candidate_id,
            coord_grid=coord_grid,
            aim_gimbal=False,  # aimed below only if the seed is accepted
        )
        lock["coord_space_used"] = space_used
        lock["seed_frame_id"] = seed_frame_id
        lock["seed_frame_expired"] = seed_frame_expired
        lock["seed_area_frac"] = round(float(target.area_frac), 4)
        seed_h, seed_w = coord_frame.shape[:2]
        if target.bbox_norm is not None:
            box_w = max(0.0, (target.bbox_norm[2] - target.bbox_norm[0]) * seed_w)
            box_h = max(0.0, (target.bbox_norm[3] - target.bbox_norm[1]) * seed_h)
        else:
            box_w = box_h = 0.0
        too_small = bool(
            target.visible
            and (
                target.area_frac < MIN_SEED_AREA_FRAC
                or min(box_w, box_h) < MIN_SEED_BOX_PX
            )
        )
        lock["seed_too_small"] = too_small
        lock["seed_box_px"] = [round(box_w, 1), round(box_h, 1)]
        # Transparency about which picture the returned box belongs to. When the
        # agent seeds from an older inspected frame (for example a panorama tile),
        # DAM4SAM propagates the seed to the live frame and the returned picture
        # is the LIVE frame, not the inspected one. Say so in structured fields
        # (and in the message) instead of leaving the agent to guess from two
        # different frame ids.
        lock["live_frame_id"] = int(snap.frame_id)
        lock["returned_image_is_seed_frame"] = seed_frame_id == int(snap.frame_id)

        def _camera_bearing(_snap: Any) -> float | None:
            if _snap is None:
                return None
            _hdg = getattr(_snap, "capture_heading_deg", None)
            _yaw = getattr(_snap, "capture_gimbal_yaw_deg", None)
            if isinstance(_hdg, (int, float)) and not isinstance(_hdg, bool) and isinstance(_yaw, (int, float)) and not isinstance(_yaw, bool):
                return round(float(wrap_angle_deg(float(_hdg) + float(_yaw))), 1)
            return None

        _seed_snap = None
        _snap_getter = getattr(self.vision, "get_snapshot_by_id", None)
        if callable(_snap_getter):
            try:
                _seed_snap = _snap_getter(seed_frame_id)
            except Exception:
                _seed_snap = None
        _seed_bearing = _camera_bearing(_seed_snap if _seed_snap is not None else (snap if seed_frame_id == int(snap.frame_id) else None))
        _live_bearing = _camera_bearing(snap)
        if _seed_bearing is not None:
            lock["seed_camera_world_bearing_deg"] = _seed_bearing
        if _live_bearing is not None:
            lock["live_camera_world_bearing_deg"] = _live_bearing
        if _seed_bearing is not None and _live_bearing is not None:
            lock["seed_camera_bearing_delta_deg"] = round(float(wrap_angle_deg(_live_bearing - _seed_bearing)), 1)
        # A forward-propagated seed whose mask area changed by 4x or more between
        # the inspected frame and the live frame has almost certainly leaked onto
        # a neighbouring object or drifted to a different one (the classic case:
        # seeding from an older frame taken facing another direction, so the
        # target is not in the live picture at all). SAM reporting "visible" in
        # the live frame is not verification. Reject these as no_lock instead of
        # returning a confident wrong track for approach_target to fly to.
        _ratio_raw = getattr(target, "seed_area_ratio", None)
        try:
            _ratio_f = float(_ratio_raw) if _ratio_raw is not None else None
        except (TypeError, ValueError):
            _ratio_f = None
        suspect_forward = bool(
            getattr(target, "seed_source", "") == "forward"
            and _ratio_f is not None
            and math.isfinite(_ratio_f)
            and (_ratio_f >= 4.0 or _ratio_f <= 0.25)
        )
        lock["seed_suspect_forward"] = suspect_forward
        warning: str | None = None
        if not target.visible:
            warning = (
                "The tracker did not confirm a clear outline at that point; re-read the target's body center from a "
                "fresh capture_snapshot (zoom_frame first if you are not sure the sighting is the target)"
            )
        elif too_small:
            warning = (
                f"the confirmed mask is only {box_w:.0f}x{box_h:.0f} px "
                f"({target.area_frac:.3%} of the frame); it is too small for reliable tracking - "
                "fly closer with goto/move until the mask resolves, then lock again. Locking from far "
                "away is fine once SAM confirms a mask; approach_target closes the distance"
            )
        elif suspect_forward:
            _bearing_hint = (
                f"Point the camera back at the inspected picture first: look(pitch_deg=-25, heading_deg={_seed_bearing:g}), "
                "then capture_snapshot() and lock the target in that fresh picture. "
                if _seed_bearing is not None
                else "Point the camera at the target again, capture_snapshot(), and lock it in that fresh picture. "
            )
            warning = (
                f"SAM's mask area changed {_ratio_f:.1f}x between the inspected frame {seed_frame_id} and the live "
                f"frame {int(snap.frame_id)}, so the live mask is not verified to be the same object (the camera may "
                "have turned away from the inspected picture, and the tracker may have latched onto a neighbouring "
                f"object). Nothing is locked on this seed. {_bearing_hint}"
                "Locking directly on a panorama tile frame is allowed, but only while that view is still the live "
                "view; after the camera has turned away, re-capture facing the target and lock there."
            )
        elif target.area_frac > 0.35:
            warning = (
                "the seed mask covers more than 35% of the frame; the point may be on the background, "
                "a tree or a large structure - verify the returned image shows ONLY the target, and if "
                "the box also covers a neighbour, do not approach on this lock: fly closer and re-lock"
            )
        elif float(getattr(target, "seed_area_ratio", 0.0) or 0.0) >= 20.0:
            warning = (
                f"SAM's mask grew {float(target.seed_area_ratio):.0f}x between the seed frame and the "
                "current frame, so it may include background or a neighbouring object; verify the "
                "returned image shows ONLY the target, and if the mask merged with a neighbour, do "
                "not approach on this lock - fly closer and re-lock"
            )
        elif getattr(target, "seed_source", "") == "prompt_fallback":
            warning = (
                "SAM's memory could not follow the target to the current frame and the appearance "
                "search was not confident; the original point was re-checked only to show what SAM "
                "saw. Nothing is locked - re-capture and lock again."
            )
        elif seed_frame_expired:
            warning = "frame_id expired in the ring buffer; seeded on the current frame instead"
        lock["seed_warning"] = warning
        # Aim the gimbal only now that the seed is accepted: aiming during the seed used
        # to swing the camera even for a rejected (too-small/stale) lock, silently
        # invalidating every image point the agent had read from the inspected frame.
        accepted = bool(
            (self._uses_oracle and target.visible)
            or (target.visible and not too_small and not lock.get("seed_stale") and not suspect_forward)
        )
        if aim_gimbal and accepted:
            self._aim_gimbal_at_target(target, snap.bgr_frame.shape)
        return target, lock, snap_jpeg, snap

    def lock_target(
        self,
        point: Sequence[float] | None = None,
        bbox: Sequence[float] | None = None,
        description: str = "target",
        box_size: float | None = None,
        coord_space: str = "norm",
        frame_id: int | None = None,
        environment: Literal["indoor", "outdoor"] | None = None,
        candidate_id: int | None = None,
    ) -> dict[str, Any]:
        """Hold a target lock using a point, box, or GTA candidate id."""
        cancel = self._begin_skill("lock_target", environment)
        locked_ok = False
        try:
            if point is None and bbox is None and candidate_id is None:
                return _result(
                    "error",
                    "Provide `point=[x, y]`, `bbox=[x1, y1, x2, y2]`, or a GTA `candidate_id`.",
                )
            snap = self._wait_snapshot(cancel, timeout_s=1.2)
            if snap is None:
                return _result("error", "No camera frames available from VisionEngine.")
            if candidate_id is not None and not self._uses_oracle:
                return _result("error", "Candidate ids are only available with Game truth (GTA).")
            self.vision.pin_frame(snap.frame_id)
            h, w = snap.bgr_frame.shape[:2]
            desc = str(description or "target").strip() or "target"
            try:
                target, lock, confirm_jpeg, snap = self._seed_agent_lock(
                    snap,
                    point=point,
                    bbox=bbox,
                    description=desc,
                    box_size=box_size,
                    coord_space=coord_space,
                    frame_id=frame_id,
                    candidate_id=candidate_id,
                    hud_phase="locked",
                    coord_grid=False,
                )
            except _OracleTargetNotFound as exc:
                return _result("not_found", str(exc))
            except ValueError as exc:
                return _result("error", str(exc))

            extra = {
                "airborne": None,
                "image_size": [w, h],
                "frame_id": snap.frame_id,
                "live_frame_id": lock.get("live_frame_id", snap.frame_id),
                "seed_frame_id": lock.get("seed_frame_id"),
                "returned_image_is_seed_frame": lock.get("returned_image_is_seed_frame"),
                "coord_space": lock.get("coord_space_used", "norm"),
            }
            self._attach_coord_guide(extra, "coord", COORD_GUIDE_TEXT)
            if "seed_camera_world_bearing_deg" in lock:
                extra["seed_camera_world_bearing_deg"] = lock["seed_camera_world_bearing_deg"]
            if "seed_camera_bearing_delta_deg" in lock:
                extra["seed_camera_bearing_delta_deg"] = lock["seed_camera_bearing_delta_deg"]
            telem = self.controller.flight.telemetry()
            pose = getattr(telem, "pose", None)
            up_m = float(getattr(pose, "up_m", 0.0)) if pose is not None else 0.0
            airborne = bool(getattr(telem, "armed", False) or (pose is not None and up_m >= 0.35))
            extra["airborne"] = airborne
            if not self._uses_oracle and (
                not target.visible or lock.get("seed_too_small") or lock.get("seed_stale") or lock.get("seed_suspect_forward")
            ):
                self.vision.clear_lock()
                with self._state_lock:
                    self._lock_info = None
                    self._active_description = None
                if lock.get("seed_suspect_forward"):
                    no_lock_msg = (
                        f"Nothing was locked for `{desc}` and nothing will fly. {lock.get('seed_warning') or ''} "
                        "Do not approach on this seed: a mask that changes size that much between the inspected "
                        "picture and the live picture is on a different object in the live picture."
                    )
                elif lock.get("seed_stale"):
                    no_lock_msg = (
                        f"The tracker could not follow `{desc}` from the inspected frame to the current "
                        f"frame, and the appearance search was not confident (frame "
                        f"{lock.get('seed_frame_id')}, coord_space={lock.get('coord_space_used')}). "
                        "The lock would be on a stale point, so nothing was locked and nothing will "
                        "fly. Call `capture_snapshot()` again and lock on the target's current position."
                    )
                elif lock.get("seed_too_small"):
                    no_lock_msg = (
                        f"The confirmed mask for `{desc}` is only {lock.get('seed_box_px')} px "
                        f"(frame {lock.get('seed_frame_id')}, coord_space={lock.get('coord_space_used')}). "
                        "It is too small for the tracker to follow reliably, so nothing was locked and nothing "
                        "will fly. This is a mask-size limit, not a distance limit: zoom to confirm the "
                        "sighting is the target, then fly closer until the mask resolves, then "
                        "`capture_snapshot()` and lock again. `fly_closer` below estimates the seed from "
                        "its depth ray and suggests one bounded goto leg (about half the estimated "
                        "horizontal distance, capped at 8 m, altitude held) - fly it only when the zoom "
                        "confirmed the identity, and re-check with `measure_distance(point=[x, y], "
                        "frame_id=<inspected frame>)` if you want an independent estimate first."
                    )
                else:
                    no_lock_msg = (
                        f"The tracker could not confirm `{desc}` at point=[{lock.get('point_norm')}] "
                        f"(frame {lock.get('seed_frame_id')}, coord_space={lock.get('coord_space_used')}). "
                        "Nothing was locked and nothing will fly. Inspect the returned image and put the "
                        "point on the target's body center; if you are not sure the sighting is the "
                        "target, `zoom_frame` first (or fly closer) before locking again."
                    )
                fly_closer = self._fly_closer_hint(target, snap) if lock.get("seed_too_small") else None
                if fly_closer is not None:
                    extra["fly_closer"] = fly_closer
                    suggested = fly_closer.get("suggested_goto")
                    if isinstance(suggested, Mapping):
                        no_lock_msg += (
                            f" Suggested leg: goto(north_m={suggested['north_m']}, "
                            f"east_m={suggested['east_m']}, up_m={suggested['up_m']}) travels "
                            f"~{fly_closer['suggested_travel_m']} m toward the estimated target "
                            f"(~{fly_closer['estimated_horizontal_distance_m']} m horizontal, estimate "
                            f"basis: {fly_closer['basis']})."
                        )
                return _result(
                    "no_lock",
                    no_lock_msg,
                    lock=_inactive_lock(lock),
                    snapshot_jpeg=render_target_snapshot_jpeg(
                        snap.bgr_frame, target, phase="no_lock", coord_grid=False
                    ),
                    cloud_calls=0,
                    extra=extra,
                )
            locked_ok = True
            desc = target.description
            h, w = snap.bgr_frame.shape[:2]
            extra["image_size"] = [w, h]
            if target.distance_m is not None:
                _pitch_raw = getattr(snap, "capture_gimbal_pitch_deg", None)
                if _pitch_raw is None:
                    _cur_g = self._current_gimbal_angles()
                    _pitch_raw = _cur_g[0] if _cur_g is not None else 0.0
                try:
                    _pitch_f = float(_pitch_raw)
                except (TypeError, ValueError):
                    _pitch_f = 0.0
                lock["horizontal_distance_m"] = round(
                    float(target.distance_m) * math.cos(math.radians(max(-85.0, min(45.0, _pitch_f)))), 2
                )
                lock["slant_distance_m"] = round(float(target.distance_m), 2)
            self._emit(
                "target_locked",
                f"Agent locked #{target.track_id} ({desc})",
                lock,
            )
            dist_txt = (
                f"{target.distance_m:.2f}m line of sight" if target.distance_m is not None else "unknown depth"
            )
            if lock.get("seed_warning"):
                verify = (
                    f"Verify the returned image first: the box must contain ONLY `{desc}`. If it also "
                    "covers a neighbour or structure, do NOT approach on this lock - fly closer "
                    "(`goto`/`move`) and lock again. If the box is only the target, call "
                )
            else:
                verify = "If the returned box is only the target, call "
            _frame_note = ""
            if not lock.get("returned_image_is_seed_frame", True):
                _frame_note = (
                    f"The returned picture is the LIVE frame {lock.get('live_frame_id')}, not your inspected "
                    f"frame {lock.get('seed_frame_id')}; the box is drawn in the live picture. "
                )
            if self._uses_oracle and not target.visible:
                msg = (
                    f"Locked `{desc}` (#{target.track_id}); it is now out of view. "
                    + (
                        f"Call `approach_target(track_id={target.track_id})`, `follow_target()`, or `orbit_target()`."
                        if airborne
                        else "Vehicle is still disarmed on the ground; call `take_off()` and `wait_for_task()` before flying."
                    )
                )
            else:
                msg = (
                    f"Locked `{desc}` (#{target.track_id}) at {dist_txt}, bearing {target.bearing_deg:+.1f} deg "
                    f"on frame {lock.get('seed_frame_id')} (coord_space={lock.get('coord_space_used')}). "
                    + _frame_note
                    + verify
                    + (
                        f"`approach_target(track_id={target.track_id}, stop_distance_m=3.0, "
                        "max_distance_m=4.5)` to fly to it. The distance at range is approximate; the "
                        "approach servo closes it as it flies."
                        if airborne
                        else "Vehicle is still disarmed on the ground; call `take_off()` and `wait_for_task()` "
                        "before calling `approach_target(track_id=...)`."
                    )
                )
            if lock.get("seed_source") == "template":
                msg += (
                    " Re-localized the target by appearance after drone movement "
                    f"(match {float(lock.get('seed_match_score') or 0.0):.2f})."
                )
            if lock.get("seed_warning"):
                msg += f" Note: {lock['seed_warning']}."
            return _result(
                "success",
                msg,
                lock=lock,
                snapshot_jpeg=confirm_jpeg,
                cloud_calls=0,
                extra=extra,
            )
        finally:
            if not locked_ok:
                self.vision.set_hud_state("idle")
            self._end_skill(cancel, "lock_target", "done")

    def locate_and_lock(
        self,
        description: str,
        base_classes: Sequence[str] | None = None,
        scan_360: bool = True,
        environment: Literal["indoor", "outdoor"] | None = None,
    ) -> dict[str, Any]:
        """Find a description with the Visual Spotter and lock the matching target."""
        cancel = self._begin_skill("locate_and_lock", environment)
        calls = 0
        locked_ok = False
        try:
            if getattr(self.grounding, "provider_name", "") == "agent":
                snap = self._wait_snapshot(cancel, timeout_s=1.2)
                if snap is None:
                    return _result("error", "No camera frames available from VisionEngine.")
                h, w = snap.bgr_frame.shape[:2]
                _agent_extra: dict[str, Any] = {
                    "image_size": [w, h],
                    "frame_id": snap.frame_id,
                }
                self._attach_coord_guide(_agent_extra, "coord", COORD_GUIDE_TEXT)
                if self._uses_oracle:
                    _agent_extra["candidates"] = snap.candidate_dicts()
                    _agent_extra["game_frame"] = snap.game_frame
                return _result(
                    "needs_agent_point",
                    (
                        "Direct Agent Vision mode is active (no external Visual Spotter). "
                        f"Inspect the attached image for {description!r}, read one "
                        f"`point=[x, y]` at its body center, then call "
                        f"`lock_target(point=[x, y], description={description!r}, "
                        f"frame_id={snap.frame_id}, coord_space='norm')` and, after status='success', "
                        f"`approach_target(track_id=<lock.track_id>, stop_distance_m=...)`. "
                        "If it is not in view, call `look_around()` / `yaw_and_scan()`."
                    ),
                    snapshot_jpeg=render_target_snapshot_jpeg(
                        snap.bgr_frame, snap.locked_target, phase="idle", coord_grid=False
                    ),
                    cloud_calls=0,
                    extra=_agent_extra,
                )

            if not self.grounding.is_available():
                self._emit(
                    "grounding_unavailable",
                    "Visual Spotter API key missing; cannot run locate_and_lock",
                    {"error_kind": "auth"},
                )
                return _result(
                    "grounding_unavailable",
                    "Visual Spotter API key is not configured. Add a Moondream or Gemini key in Settings -> Flight Control Engine.",
                    error_kind="auth",
                )

            if scan_360:
                not_ready = self._prepare_airborne_flight(cancel)
                if not_ready is not None:
                    return not_ready
                cur_g = self._current_gimbal_angles()
                if cur_g is not None and abs(cur_g[1]) > 2.0:
                    self._point_gimbal_smooth(cur_g[0], 0.0, speed_deg_s=60.0)

            sector_steps = 6 if scan_360 else 1
            step_yaw_deg = 60.0
            views: list[tuple[float, float, int, np.ndarray, float | None]] = []
            start_hdg = self._current_heading_deg()

            for step in range(sector_steps):
                if cancel.is_set():
                    return _result("stopped", "locate_and_lock cancelled.", cloud_calls=calls)
                if self.controller.pilot_override_triggered:
                    return _result("pilot_override", "Pilot override active; yielded control.", cloud_calls=calls)

                snap = self._wait_snapshot(cancel, timeout_s=1.2)
                if snap is None:
                    return _result("error", "No camera frames available from VisionEngine.", cloud_calls=calls)

                rel = step * step_yaw_deg
                hdg = self._current_heading_deg()
                if step > 0 and hdg == start_hdg:
                    hdg = (start_hdg + rel) % 360.0
                self.vision.pin_frame(snap.frame_id)
                views.append((hdg, rel, int(snap.frame_id), snap.bgr_frame.copy(), snap.clearance_m))

                # Skip calling the cloud spotter if facing a close blank wall outdoors
                if (
                    scan_360
                    and step > 0
                    and self.controller.environment_mode == "outdoor"
                    and snap.clearance_m is not None
                    and snap.clearance_m < 1.5
                ):
                    self._emit(
                        "wall_skip",
                        f"Skipped cloud spotter on close wall (clearance {snap.clearance_m:.2f}m)",
                        {"step": step, "clearance_m": snap.clearance_m},
                    )
                else:
                    self.vision.set_hud_state("spotting" if step == 0 else "scanning", f"sector {step + 1}/{sector_steps}")
                    raw_jpeg = _raw_jpeg(snap.bgr_frame)
                    res = self.grounding.locate_target(raw_jpeg, description)
                    if not res.cached:
                        calls += 1

                    if res.error_kind is not None:
                        self.controller.stop_and_hover()
                        self._emit("grounding_unavailable", res.error_message or res.reason, {"error_kind": res.error_kind})
                        return _result(
                            "grounding_unavailable",
                            res.error_message or res.reason,
                            snapshot_jpeg=raw_jpeg,
                            cloud_calls=calls,
                            error_kind=res.error_kind,
                        )

                    if res.found and (res.bbox_norm is not None or (self._uses_oracle and res.point_norm is not None)):
                        self.controller.stop_and_hover()
                        try:
                            target, lock, confirm_jpeg, _ = self._lock_from_locate_result(
                                res, snap, description, hud_phase="locked"
                            )
                        except _OracleTargetNotFound:
                            pass  # The visual guess did not match a visible GTA object in this sector.
                        else:
                            locked_ok = True
                            self._emit(
                                "target_locked",
                                f"Locked #{target.track_id} ({description}): {res.reason}",
                                lock,
                            )
                            return _result(
                                "success",
                                f"Locked `{description}` (#{target.track_id}). {res.reason}",
                                lock=lock,
                                snapshot_jpeg=confirm_jpeg,
                                cloud_calls=calls,
                            )

                if step + 1 < sector_steps:
                    self.vision.set_hud_state("scanning", f"rotating {(step + 1) * int(step_yaw_deg)} deg")
                    err = self._yaw_step(cancel, step_yaw_deg)
                    if err == "pilot_override":
                        return _result("pilot_override", "Pilot override active; yielded control.", cloud_calls=calls)
                    if err == "stopped":
                        return _result("stopped", "locate_and_lock cancelled.", cloud_calls=calls)

            self.controller.stop_and_hover()
            panorama, view_summary, best_heading = self._summarize_compass_views(views)
            self._emit("target_lost", f"No match found for: {description}", {"best_open_heading_deg": best_heading})
            return _result(
                "not_found",
                (
                    f"Target matching {description!r} not visible across {sector_steps} sector(s). "
                    f"Best open heading: {best_heading} deg. Review the 2x2 compass panorama and use "
                    "move/goto/turn/look to explore further."
                ),
                snapshot_jpeg=panorama,
                cloud_calls=calls,
                extra={
                    "views": view_summary,
                    "best_open_heading_deg": best_heading,
                    "next": (
                        "views[] is in panorama order and reports tile_origin_px/tile_size_px: "
                        "top-left (0,0), top-right (640,0), bottom-left (0,480), bottom-right "
                        "(640,480) for 640x480 tiles. To zoom a tile, subtract its origin from the "
                        "panorama pixel, divide by its tile size to get [x, y] within that tile, and "
                        "call zoom_frame(point=[x, y], frame_id=<views[i].frame_id>, zoom=4). "
                        "The stitched panorama itself has no frame_id. A target in one tile is not in "
                        "the live picture after the sweep turns back: look(pitch_deg=-25, "
                        "heading_deg=<that view's heading_deg>), then capture_snapshot() and lock "
                        "in that normal picture."
                    ),
                },
            )
        finally:
            if not locked_ok:
                self.vision.set_hud_state("idle")
            self._end_skill(cancel, "locate_and_lock", "done")

    def _run_pid_loop(
        self,
        *,
        skill_name: str,
        cancel: threading.Event,
        description: str | None,
        target_distance_m: float,
        duration_s: float,
        mode: Literal["approach", "follow", "orbit"],
        orbit_direction: Literal["cw", "ccw"] = "cw",
        base_classes: Sequence[str] | None = None,
        initial_standoff_clamped: bool = False,
        max_distance_m: float | None = None,
        max_travel_m: float | None = None,
    ) -> dict[str, Any]:
        calls = 0
        now0 = time.monotonic()
        last_verify_ts = now0
        last_cloud_call_ts = now0
        arrived_since: float | None = None
        blocked_since: float | None = None
        unblocked_since: float | None = None
        stall_window_start: float | None = None
        stall_start_dist: float | None = None
        stall_start_pose: tuple[float, float] | None = None
        travel_start_ne: tuple[float, float] | None = None
        last_traveled_m: float | None = None
        last_dist_m: float | None = None
        last_horiz_dist_m: float | None = None
        eff_max_travel_m = (
            float(max_travel_m)
            if max_travel_m is not None
            and not isinstance(max_travel_m, bool)
            and math.isfinite(float(max_travel_m))
            and float(max_travel_m) > 0.0
            else None
        )
        oov_since: float | None = None
        reanchor_tried = False
        verify_mismatch_streak = 0
        use_guide = self._use_agent_coord_guide()

        last_vision_frame_id: int | None = None
        prev_snap_ts: float | None = None
        prev_dist_ts: float | None = None
        est_world_yaw: float | None = None
        est_nose_yaw: float | None = None
        est_pitch: float | None = None
        cur_hdg_f: float | None = None
        prev_hdg_ts: float | None = None
        # Final output governor state (real motor limits, last stage before
        # the device): every upstream jump is slew/accel limited here.
        gov_p: float | None = None
        gov_y: float | None = None
        gov_vp = 0.0
        gov_vy = 0.0
        prev_gimbal_ts: float | None = None
        parallax_anchor: tuple[float, float, float, float] | None = None

        err_x_f: float | None = None
        err_y_f: float | None = None
        dist_f: float | None = None
        prev_bearing: float | None = None
        prev_bearing_ts: float | None = None
        d_bearing_f = 0.0
        int_bearing = 0.0
        started_ts = now0
        active_phase = {"approach": "approaching", "follow": "following", "orbit": "orbiting"}[mode]

        self.vision.set_hud_state(active_phase)
        self.controller.begin_streaming(require_perception=True)
        init_snap = self.vision.latest_snapshot()
        if init_snap is not None:
            self.controller.update_perception(time.monotonic(), init_snap.advisory_obstacle_m)

        try:
          while not cancel.is_set():
            now = time.monotonic()
            if self.controller.pilot_override_triggered:
                self.vision.set_hud_state("override")
                return _result("pilot_override", "Pilot RC override detected; yielded control.", cloud_calls=calls)

            snap = self.vision.latest_snapshot()
            target = (
                snap.locked_target
                if (snap is not None and snap.locked_target is not None)
                else self.vision.locked_target()
            )

            if (now - started_ts) >= duration_s:
                if mode == "approach":
                    self.controller.stop_and_hover()
                jpeg = (
                    render_target_snapshot_jpeg(
                        snap.bgr_frame,
                        target,
                        phase="arrived" if mode in {"follow", "orbit"} else active_phase,
                        coord_grid=False,
                    )
                    if snap is not None
                    else None
                )
                if mode in {"follow", "orbit"}:
                    return _result(
                        "success",
                        f"Completed {mode} duration ({duration_s:.0f}s).",
                        lock=self.lock_info(),
                        snapshot_jpeg=jpeg,
                        cloud_calls=calls,
                    )
                timeout_extra: dict[str, Any] = {
                    "traveled_m": None if last_traveled_m is None else round(last_traveled_m, 2),
                    "distance_m": None if last_dist_m is None else round(last_dist_m, 2),
                    "horizontal_distance_m": (
                        None if last_horiz_dist_m is None else round(last_horiz_dist_m, 2)
                    ),
                }
                if snap is not None:
                    h_to, w_to = snap.bgr_frame.shape[:2]
                    timeout_extra["image_size"] = [w_to, h_to]
                    timeout_extra["frame_id"] = snap.frame_id
                    if use_guide:
                        self._attach_coord_guide(timeout_extra, "coord", COORD_GUIDE_TEXT)
                return _result(
                    "timeout",
                    f"{skill_name} timed out after {duration_s:.0f}s.",
                    lock=self.lock_info(),
                    snapshot_jpeg=jpeg,
                    cloud_calls=calls,
                    extra=timeout_extra,
                )

            if snap is None:
                cancel.wait(timeout=0.05)
                continue

            if target is None:
                self.controller.stop_and_hover()
                self.vision.set_hud_state("idle")
                return _result(
                    "target_lost",
                    "No active target lock; run locate_and_lock or lock_target first.",
                    snapshot_jpeg=_raw_jpeg(snap.bgr_frame),
                    cloud_calls=calls,
                )

            with self._state_lock:
                interval_s = self._verify_interval_s
                cooldown_s = self._reanchor_cooldown_s

            # Hold hover and let the tracker reacquire without a spotter call.
            is_oov = (
                getattr(target, "tracker_state", "tracking") == "out_of_view"
                or not getattr(target, "visible", True)
                or getattr(target, "health", "healthy") == "out_of_view"
            )
            if is_oov:
                if oov_since is None:
                    oov_since = float(getattr(target, "out_of_view_since", None) or now)
                    reanchor_tried = False
                    prev_bearing = None
                    prev_bearing_ts = None
                    d_bearing_f = 0.0
                    int_bearing = 0.0
                    err_x_f = None
                    err_y_f = None
                    dist_f = None
                    est_world_yaw = None
                    est_nose_yaw = None
                    est_pitch = None
                    gov_p = None
                    gov_y = None
                    gov_vp = 0.0
                    gov_vy = 0.0
                    prev_gimbal_ts = None
                    parallax_anchor = None
                    stall_start_pose = None
                    last_vision_frame_id = None
                    prev_snap_ts = None
                    prev_dist_ts = None
                    self._hold_gimbal_current()
                    self.controller.brake()
                    self.vision.set_hud_state("out_of_view", "Waiting")
                    score_logit = getattr(target, "object_score_logit", None)
                    self._emit(
                        "target_out_of_view",
                        f"Target `{target.description}` out of view; holding while waiting",
                        {"object_score_logit": round(float(score_logit), 3)} if score_logit is not None else {},
                    )
                self.controller.set_command(
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    perception_ts=snap.timestamp,
                    advisory_depth_m=snap.advisory_obstacle_m,
                )
                desc_lbl = description or target.description
                elapsed_oov = max(0.0, now - oov_since)
                if elapsed_oov >= self._out_of_view_timeout_s:
                    if not self._uses_oracle and desc_lbl and self.grounding.is_available() and not reanchor_tried:
                        reanchor_tried = True
                        re_res = self.grounding.locate_target(_raw_jpeg(snap.bgr_frame), desc_lbl)
                        last_cloud_call_ts = time.monotonic()
                        last_verify_ts = last_cloud_call_ts
                        if not re_res.cached:
                            calls += 1
                        if re_res.error_kind is not None:
                            self._emit(
                                "grounding_unavailable",
                                re_res.error_message or re_res.reason,
                                {"error_kind": re_res.error_kind},
                            )
                            return _result(
                                "grounding_unavailable",
                                re_res.error_message or re_res.reason,
                                snapshot_jpeg=render_target_snapshot_jpeg(
                                    snap.bgr_frame, target, phase="out_of_view"
                                ),
                                cloud_calls=calls,
                                error_kind=re_res.error_kind,
                            )
                        if re_res.found and (
                            re_res.bbox_norm is not None or re_res.point_norm is not None
                        ):
                            target, _, _, _ = self._lock_from_locate_result(
                                re_res, snap, desc_lbl, hud_phase=active_phase
                            )
                            oov_since = None
                            reanchor_tried = False
                            stall_window_start = None
                            self._emit(
                                "reanchor_success",
                                f"Re-anchored `{desc_lbl}` (#{target.track_id})",
                                self.lock_info(),
                            )
                            cancel.wait(timeout=0.05)
                            continue

                    self.controller.stop_and_hover()
                    if not self._uses_oracle:
                        self.vision.clear_lock()
                    self.vision.set_hud_state("idle")
                    h_f, w_f = snap.bgr_frame.shape[:2]
                    self._emit(
                        "target_lost",
                        f"Target `{desc_lbl}` remained out of view",
                        {},
                    )
                    lost_msg = (
                        f"Target `{desc_lbl}` remained out of view for "
                        f"{self._out_of_view_timeout_s:g} s. The vehicle is holding."
                    )
                    self.vision.pin_frame(snap.frame_id)
                    lost_extra: dict[str, Any] = {
                        "image_size": [w_f, h_f],
                        "frame_id": snap.frame_id,
                    }
                    if use_guide:
                        lost_msg += (
                            f" Inspect the attached image (frame {snap.frame_id}): "
                            "if the target is still there, call `lock_target(point=[x, y], "
                            f"frame_id={snap.frame_id}, coord_space='norm')` and then "
                            "`approach_target(track_id=<id>)`."
                        )
                        self._attach_coord_guide(lost_extra, "coord", COORD_GUIDE_TEXT)
                    return _result(
                        "target_lost",
                        lost_msg,
                        snapshot_jpeg=render_target_snapshot_jpeg(
                            snap.bgr_frame, None, phase="idle", coord_grid=False
                        ),
                        cloud_calls=calls,
                        extra=lost_extra,
                    )
                cancel.wait(timeout=0.05)
                continue

            if oov_since is not None:
                oov_since = None
                reanchor_tried = False
                self.vision.set_hud_state(active_phase)
                self._emit(
                    "target_reacquired",
                    f"Target `{target.description}` is back in view (#{target.track_id})",
                    self.lock_info(),
                )

            # 2. Periodic accuracy verify during active motion
            if (
                not self._uses_oracle
                and interval_s > 0.0
                and target.bbox_xyxy is not None
                and (now - last_verify_ts) >= interval_s
                and (now - last_cloud_call_ts) >= cooldown_s
                and description
                and self.grounding.is_available()
            ):
                crop = _crop_candidate_jpeg(snap.bgr_frame, target.bbox_xyxy, pad_frac=0.25)
                vres: VerifyTargetResult = self.grounding.verify_target(
                    crop,
                    description,
                    full_frame_jpeg_bytes=_raw_jpeg(snap.bgr_frame),
                    bbox_norm=target.bbox_norm,
                )
                last_verify_ts = time.monotonic()
                last_cloud_call_ts = last_verify_ts
                if not vres.cached:
                    calls += 1
                if vres.error_kind is not None:
                    # A cloud verifier that is rate-limited, offline or returns malformed JSON is
                    # not evidence that the SAM 2.1 track is wrong: keep flying on the lock.
                    self._emit(
                        "verify_unavailable",
                        vres.error_message or vres.reason,
                        {"error_kind": vres.error_kind, "track_id": target.track_id},
                    )
                elif vres.match is False:
                    verify_mismatch_streak += 1
                    self._emit(
                        "verify_mismatch",
                        f"Verifier disagreed with track #{target.track_id} "
                        f"({verify_mismatch_streak}/3); keeping the DAM4SAM lock",
                        {"track_id": target.track_id, "streak": verify_mismatch_streak},
                    )
                    # One VLM verdict is weak evidence on small/low-poly targets. Only after three
                    # consecutive mismatches do we pause and ask the spotter for a better box; a
                    # failed re-anchor keeps the existing lock instead of ending the mission.
                    if verify_mismatch_streak >= 3:
                        self.controller.stop_and_hover()
                        self.vision.set_hud_state("reanchoring", "verify mismatch")
                        re_res = self.grounding.locate_target(_raw_jpeg(snap.bgr_frame), description)
                        last_cloud_call_ts = time.monotonic()
                        last_verify_ts = last_cloud_call_ts
                        if not re_res.cached:
                            calls += 1
                        if re_res.found and (re_res.bbox_norm is not None or re_res.point_norm is not None):
                            target, _, _, _ = self._lock_from_locate_result(
                                re_res, snap, description, hud_phase=active_phase
                            )
                            stall_window_start = None
                            self.controller.begin_streaming(require_perception=True)
                            self._emit(
                                "reanchor_success",
                                f"Re-anchored `{description}` (#{target.track_id})",
                                self.lock_info(),
                            )
                        else:
                            self._emit(
                                "verify_inconclusive",
                                f"Re-anchor found no better box for `{description}`; keeping track "
                                f"#{target.track_id}",
                                {"track_id": target.track_id},
                            )
                            self.vision.set_hud_state(active_phase)
                            self.controller.begin_streaming(require_perception=True)
                        verify_mismatch_streak = 0
                else:
                    verify_mismatch_streak = 0

            effective_stop_m, effective_max_m, clamped = self._apply_env_and_bounds(
                target_distance_m, max_distance_m, description or target.description, base_classes
            )
            effective_min_m = max(1.0, effective_stop_m - 0.35)

            # Dual-loop visual servoing: world-frame target ray estimator (gated to new frames)
            # + critically-damped zero-shake gimbal follower + rangefinder target fusion.
            raw_err_x = target.center_norm[0] - 0.5
            raw_err_y = target.center_norm[1] - 0.5
            h_px, w_px = snap.bgr_frame.shape[:2]
            telem = self.controller.flight.telemetry()
            cur_hdg_raw = getattr(telem, "heading_deg", None)
            cur_hdg = (
                float(cur_hdg_raw)
                if isinstance(cur_hdg_raw, (int, float)) and not isinstance(cur_hdg_raw, bool)
                else None
            )
            if cur_hdg is not None:
                if cur_hdg_f is None:
                    cur_hdg_f = cur_hdg
                    prev_hdg_ts = now
                else:
                    # Time-based smoothing with no deadband: a deadband made the
                    # heading estimate stick-slip during slow turns.
                    dt_h = now - prev_hdg_ts if prev_hdg_ts is not None else 0.05
                    dt_h = max(0.005, min(0.30, dt_h))
                    prev_hdg_ts = now
                    alpha_h = 1.0 - math.exp(-dt_h / 0.25)
                    cur_hdg_f = wrap_angle_deg(cur_hdg_f + alpha_h * wrap_angle_deg(cur_hdg - cur_hdg_f))
            cur_g = self._current_gimbal_angles()

            on_new_frame = snap.frame_id != last_vision_frame_id
            if on_new_frame:
                last_vision_frame_id = snap.frame_id
                # Time-based estimator alphas: a fixed per-frame blend makes the bandwidth
                # follow the SAM frame rate, so at high frame rates mask jitter passes
                # straight into both the nose yaw PID and the gimbal governor (coupled
                # hunting while heading + gimbal + translation all move at once).
                dt_frame = (
                    0.05
                    if prev_snap_ts is None
                    else min(0.5, max(0.005, float(snap.timestamp) - prev_snap_ts))
                )
                prev_snap_ts = float(snap.timestamp)
                alpha_err = 1.0 - math.exp(-dt_frame / 0.20)
                alpha_est = 1.0 - math.exp(-dt_frame / 0.35)
                err_x_f = raw_err_x if err_x_f is None else (alpha_err * raw_err_x + (1.0 - alpha_err) * err_x_f)
                err_y_f = raw_err_y if err_y_f is None else (alpha_err * raw_err_y + (1.0 - alpha_err) * err_y_f)

                dx_deg, dy_deg = pixel_offset_to_angles_deg(
                    raw_err_x, raw_err_y, self._hfov_deg, w_px, h_px
                )
                eff_dx = 0.0 if abs(dx_deg) < 2.0 else dx_deg
                eff_dy = 0.0 if abs(dy_deg) < 2.0 else dy_deg

                cap_hdg = getattr(snap, "capture_heading_deg", None)
                if cap_hdg is None:
                    cap_hdg = cur_hdg
                cap_gp = getattr(snap, "capture_gimbal_pitch_deg", None)
                cap_gy = getattr(snap, "capture_gimbal_yaw_deg", None)
                if cap_gp is None and cur_g is not None:
                    cap_gp = cur_g[0]
                if cap_gy is None and cur_g is not None:
                    cap_gy = cur_g[1]
                base_cap_gy = float(cap_gy) if cap_gy is not None else 0.0

                if cap_hdg is not None:
                    meas_wy = wrap_angle_deg(float(cap_hdg) + base_cap_gy + eff_dx)
                    if est_world_yaw is None:
                        est_world_yaw = wrap_angle_deg(float(cap_hdg) + base_cap_gy + dx_deg)
                    elif eff_dx != 0.0:
                        diff_wy = wrap_angle_deg(meas_wy - est_world_yaw)
                        est_world_yaw = wrap_angle_deg(est_world_yaw + alpha_est * diff_wy)
                else:
                    meas_ny = base_cap_gy + eff_dx
                    if est_nose_yaw is None:
                        est_nose_yaw = base_cap_gy + dx_deg
                    elif eff_dx != 0.0:
                        est_nose_yaw = est_nose_yaw + alpha_est * (meas_ny - est_nose_yaw)

                if cap_gp is not None:
                    meas_p = float(cap_gp) - eff_dy
                    if est_pitch is None:
                        est_pitch = float(cap_gp) - dy_deg
                    elif eff_dy != 0.0:
                        est_pitch = est_pitch + alpha_est * (meas_p - est_pitch)
            else:
                if err_x_f is None:
                    err_x_f = raw_err_x
                if err_y_f is None:
                    err_y_f = raw_err_y

            hdg_for_gimbal = cur_hdg_f if cur_hdg_f is not None else cur_hdg
            if est_world_yaw is not None and hdg_for_gimbal is not None:
                # Both servos share the filtered heading: feeding raw heading to the nose PID
                # while the gimbal used the filtered one coupled their hunting.
                total_bearing_deg = wrap_angle_deg(est_world_yaw - float(hdg_for_gimbal))
                gimbal_bearing_deg = wrap_angle_deg(est_world_yaw - float(hdg_for_gimbal))
            elif est_nose_yaw is not None:
                total_bearing_deg = float(est_nose_yaw)
                gimbal_bearing_deg = float(est_nose_yaw)
            else:
                total_bearing_deg = (
                    float(cur_g[1]) + err_x_f * self._hfov_deg
                    if cur_g is not None
                    else err_x_f * self._hfov_deg
                )
                gimbal_bearing_deg = total_bearing_deg

            if cur_g is not None:
                p_min, p_max, y_lim = self._gimbal_limits()
                desired_g_pitch = max(
                    p_min,
                    min(p_max, float(est_pitch) if est_pitch is not None else cur_g[0]),
                )
                desired_g_yaw = max(-y_lim, min(y_lim, float(gimbal_bearing_deg)))
                if gov_p is None or gov_y is None:
                    gov_p, gov_y = float(cur_g[0]), float(cur_g[1])
                    gov_vp = 0.0
                    gov_vy = 0.0
                dt_g = (now - prev_gimbal_ts) if (prev_gimbal_ts is not None and (now - prev_gimbal_ts) > 1e-3) else 0.05
                dt_g = max(0.005, min(0.10, dt_g))
                prev_gimbal_ts = now

                # Output governor: the gimbal itself only ever receives
                # motor-realistic motion. Whatever the estimator, heading
                # feedforward, or body motion asks for, the sent setpoint
                # ramps at the configured slew rate with limited acceleration
                # and a braking curve into the target. No instant jumps.
                gimbal_settings = getattr(self.gimbal, "settings", None)
                try:
                    servo_max_vel = float(getattr(gimbal_settings, "default_slew_rate_deg_s", 45.0))
                except (TypeError, ValueError):
                    servo_max_vel = 45.0
                servo_max_vel = max(20.0, min(45.0, servo_max_vel))
                servo_max_acc = 90.0

                gov_p, gov_vp = _servo_axis_deg(
                    gov_p,
                    gov_vp,
                    desired_g_pitch,
                    dt_g,
                    max_vel_deg_s=servo_max_vel,
                    max_acc_deg_s2=servo_max_acc,
                )
                gov_p = max(p_min, min(p_max, gov_p))

                gov_y, gov_vy = _servo_axis_deg(
                    gov_y,
                    gov_vy,
                    desired_g_yaw,
                    dt_g,
                    max_vel_deg_s=servo_max_vel,
                    max_acc_deg_s2=servo_max_acc,
                    wrap=True,
                )
                gov_y = max(-y_lim, min(y_lim, gov_y))

                self._point_gimbal_smooth(
                    gov_p,
                    gov_y,
                    speed_deg_s=servo_max_vel,
                    immediate=False,
                    min_delta_deg=0.1,
                )

            dt = (now - prev_bearing_ts) if (prev_bearing_ts is not None and (now - prev_bearing_ts) > 1e-3) else 0.05
            if prev_bearing is not None and prev_bearing_ts is not None and (now - prev_bearing_ts) > 1e-3:
                raw_db = (total_bearing_deg - prev_bearing) / dt
                d_bearing_f = 0.30 * raw_db + 0.70 * d_bearing_f
            prev_bearing = total_bearing_deg
            prev_bearing_ts = now

            if abs(total_bearing_deg) < 25.0:
                int_bearing = max(-10.0, min(10.0, int_bearing + total_bearing_deg * dt))

            max_yaw_rate = float(self.controller.profile.max_yaw_rate_deg_s)
            yaw_rate = (
                YAW_KP * total_bearing_deg
                + YAW_KI * int_bearing
                + YAW_KD * d_bearing_f
            )
            if abs(total_bearing_deg) <= YAW_DEADBAND_DEG:
                # Hold the nose still through the center band and bleed off integral windup,
                # so a crisp yaw loop does not hunt on frame quantization.
                yaw_rate = 0.0
                int_bearing = 0.0
            yaw_rate = max(-max_yaw_rate, min(max_yaw_rate, yaw_rate))
            align_scale = max(0.0, 1.0 - abs(total_bearing_deg) / 30.0)

            # Online depth calibration + forward ToF target distance fusion
            rf_center = resolve_forward_rangefinder_m(telem, direct_only=True, now=now)
            if rf_center is not None and hasattr(self.vision, "calibrate_depth_from_rangefinder"):
                gp_cal = cur_g[0] if cur_g is not None else 0.0
                gy_cal = cur_g[1] if cur_g is not None else 0.0
                self.vision.calibrate_depth_from_rangefinder(rf_center, gp_cal, gy_cal)

            t_pose = getattr(telem, "pose", None)
            raw_mono = getattr(target, "raw_distance_m", None)
            if (
                on_new_frame
                and mode == "approach"
                and t_pose is not None
                and est_world_yaw is not None
                and isinstance(raw_mono, (int, float))
                and raw_mono > 0.5
                and hasattr(self.vision, "calibrate_depth_from_motion")
            ):
                n_now = float(getattr(t_pose, "north_m", 0.0))
                e_now = float(getattr(t_pose, "east_m", 0.0))
                if parallax_anchor is None:
                    parallax_anchor = (n_now, e_now, float(est_world_yaw), float(raw_mono))
                else:
                    an, ae, awy, araw = parallax_anchor
                    ray_rad = math.radians(awy)
                    d_along = (n_now - an) * math.cos(ray_rad) + (e_now - ae) * math.sin(ray_rad)
                    d_raw = araw - float(raw_mono)
                    if d_along >= 1.2 and d_raw >= 0.4:
                        self.vision.calibrate_depth_from_motion(d_along, d_raw)
                        parallax_anchor = (n_now, e_now, float(est_world_yaw), float(raw_mono))

            target_dist_m = target.distance_m
            if self._uses_oracle:
                raw_dist = target_dist_m
            else:
                rf_target = (
                    resolve_forward_rangefinder_m(
                        telem, direct_only=(abs(total_bearing_deg) <= 18.0), now=now
                    )
                    if abs(total_bearing_deg) <= 28.0
                    else None
                )
                if rf_target is not None:
                    raw_dist = rf_target if target_dist_m is None else min(target_dist_m, rf_target)
                else:
                    raw_dist = target_dist_m if target_dist_m is not None else snap.advisory_obstacle_m
            if raw_dist is not None:
                # Time-based distance filter (tau 0.30 s): blending a fixed 0.45 every loop
                # tick made the bandwidth tick-rate dependent (~0.04 s at 20 Hz), feeding
                # depth/rangefinder jitter straight into surge commands and arrival checks.
                if dist_f is None:
                    dist_f = float(raw_dist)
                else:
                    dt_d = (
                        0.05
                        if prev_dist_ts is None
                        else max(0.005, min(0.25, now - prev_dist_ts))
                    )
                    alpha_d = 1.0 - math.exp(-dt_d / 0.30)
                    dist_f = alpha_d * float(raw_dist) + (1.0 - alpha_d) * dist_f
                prev_dist_ts = now
            dist_m = dist_f
            ray_pitch_deg = (
                float(est_pitch)
                if est_pitch is not None
                else (float(cur_g[0]) if cur_g is not None else 0.0)
            )
            horiz_dist_m = (
                dist_m * math.cos(math.radians(max(-85.0, min(45.0, ray_pitch_deg))))
                if dist_m is not None
                else None
            )
            pitch_scale = (
                max(0.0, min(1.0, (ray_pitch_deg + 55.0) / 13.0))
                if cur_g is not None and ray_pitch_deg < -42.0
                else 1.0
            )

            if horiz_dist_m is not None:
                if horiz_dist_m > effective_max_m:
                    horiz_err = horiz_dist_m - effective_stop_m
                    v_mag = min(
                        self.controller.profile.max_vx_m_s,
                        APPROACH_KP * abs(horiz_err),
                        math.sqrt(2.0 * APPROACH_DECEL_M_S2 * abs(horiz_err)),
                    )
                    vx = v_mag * align_scale * pitch_scale
                elif horiz_dist_m < max(1.0, effective_stop_m - 0.15):
                    back_err = effective_stop_m - horiz_dist_m
                    vx = -min(self.controller.profile.max_vx_m_s * 0.6, 0.45 * back_err)
                elif horiz_dist_m > effective_stop_m + 0.15:
                    vx = min(
                        APPROACH_FINE_MAX_M_S,
                        APPROACH_FINE_KP * (horiz_dist_m - effective_stop_m),
                    ) * align_scale * pitch_scale
                else:
                    vx = 0.0
            else:
                vx = 0.0

            vy = 0.0
            if mode == "orbit":
                sign = 1.0 if orbit_direction == "cw" else -1.0
                vy = sign * min(0.5, self.controller.profile.max_vy_m_s * 0.6) * align_scale
            elif (
                abs(total_bearing_deg) < 15.0
                and not self.controller.obstacle_braking
                and (horiz_dist_m is None or horiz_dist_m > effective_stop_m + 0.6)
            ):
                vy = max(-0.20, min(0.20, 0.012 * total_bearing_deg))

            alt_m = getattr(t_pose, "up_m", None) if t_pose is not None else None
            if cur_g is not None:
                vz = 0.0
                safe_floor = max(
                    self.controller.profile.min_alt_m + 0.8,
                    1.8 if self.controller.environment_mode == "outdoor" else 1.2,
                )
                if (
                    not self.controller.obstacle_braking
                    and ray_pitch_deg < -30.0
                    and (alt_m is None or alt_m > safe_floor)
                ):
                    vz = min(0.45, 0.025 * (-30.0 - ray_pitch_deg))
                elif ray_pitch_deg > 8.0 and (alt_m is None or alt_m < self.controller.profile.max_alt_m - 0.5):
                    vz = -0.20
            else:
                vz = max(-0.3, min(0.3, 0.35 * err_y_f))

            self.controller.set_command(
                vx,
                vy,
                vz,
                yaw_rate,
                perception_ts=snap.timestamp,
                advisory_depth_m=snap.advisory_obstacle_m,
            )

            # Real-world obstacle-brake guard (> 3.0s, immune to alignment pauses or near-target stops)
            far_from_stop = dist_m is None or dist_m > max(effective_max_m, effective_stop_m + 1.0)
            if self.controller.obstacle_braking and far_from_stop:
                unblocked_since = None
                stall_window_start = None
                stall_start_pose = None
                if blocked_since is None:
                    blocked_since = now
                elif (now - blocked_since) >= 3.0:
                    self.controller.stop_and_hover()
                    self.vision.set_hud_state("blocked")
                    snap_jpeg = render_target_snapshot_jpeg(snap.bgr_frame, target, phase="blocked")
                    self._emit("obstacle_blocked", f"Blocked during {skill_name}", {"distance_m": dist_m})
                    return _result(
                        "blocked",
                        f"Forward motion blocked by obstacle safety bubble during {skill_name}.",
                        lock=self.lock_info(),
                        snapshot_jpeg=snap_jpeg,
                        cloud_calls=calls,
                    )
            else:
                if unblocked_since is None:
                    unblocked_since = now
                elif (now - unblocked_since) >= 0.5:
                    blocked_since = None

            # Real-world forward progress stall guard (> 5.0s with NEITHER EKF motion >= 0.5m
            # NOR visual closure >= 0.4m while commanding vx > 0.15).
            cur_ne = (
                (float(getattr(t_pose, "north_m", 0.0)), float(getattr(t_pose, "east_m", 0.0)))
                if t_pose is not None
                else None
            )
            if cur_ne is not None:
                if travel_start_ne is None:
                    travel_start_ne = cur_ne
                last_traveled_m = math.hypot(
                    cur_ne[0] - travel_start_ne[0], cur_ne[1] - travel_start_ne[1]
                )
            if dist_m is not None:
                last_dist_m = dist_m
            if horiz_dist_m is not None:
                last_horiz_dist_m = horiz_dist_m
            if mode == "approach" and vx > 0.15 and dist_m is not None and not self.controller.obstacle_braking:
                if stall_window_start is None or stall_start_dist is None:
                    stall_window_start = now
                    stall_start_dist = dist_m
                    stall_start_pose = cur_ne
                else:
                    closed_visual = dist_m <= stall_start_dist - 0.40
                    moved_ekf = (
                        cur_ne is not None
                        and stall_start_pose is not None
                        and math.hypot(cur_ne[0] - stall_start_pose[0], cur_ne[1] - stall_start_pose[1]) >= 0.50
                    )
                    if closed_visual or moved_ekf:
                        stall_window_start = now
                        stall_start_dist = dist_m
                        stall_start_pose = cur_ne
                    elif (now - stall_window_start) > APPROACH_STALL_WINDOW_S:
                        self.controller.stop_and_hover()
                        self.vision.set_hud_state("stalled")
                        snap_jpeg = render_target_snapshot_jpeg(snap.bgr_frame, target, phase="stalled")
                        self._emit("forward_stalled", f"Forward progress stalled at {dist_m:.2f}m", {"distance_m": dist_m})
                        return _result(
                            "stalled",
                            f"ArduCopter failed to close distance toward `{target.description}` (<0.5m EKF motion and <0.4m closure over {APPROACH_STALL_WINDOW_S:g}s; currently {dist_m:.2f}m away). Inspect the snapshot and reroute.",
                            lock=self.lock_info(),
                            snapshot_jpeg=snap_jpeg,
                            cloud_calls=calls,
                        )
            else:
                stall_window_start = None
                stall_start_dist = None
                stall_start_pose = None

            # Local arrival & travel-checkpoint decision for approach_target (uses horizontal ground
            # distance so high-altitude starts stop in front rather than overflying the target).
            in_arrival_zone = False
            if mode == "approach" and dist_m is not None and horiz_dist_m is not None:
                in_target_band = (effective_min_m <= horiz_dist_m <= effective_max_m) and abs(total_bearing_deg) <= 14.0
                safe_obstacle_stop = (
                    self.controller.obstacle_braking
                    and effective_min_m <= horiz_dist_m <= max(effective_max_m, effective_stop_m + 1.0)
                    and abs(total_bearing_deg) <= 20.0
                )
                in_arrival_zone = in_target_band or safe_obstacle_stop
                if in_arrival_zone:
                    if arrived_since is None:
                        arrived_since = now
                    elif (now - arrived_since) >= 0.6:
                        self.controller.stop_and_hover()
                        self.vision.set_hud_state("arrived")
                        lock = {
                            "lock_kind": "track",
                            "track_id": target.track_id,
                            "description": target.description,
                            "distance_m": round(dist_m, 2),
                            "horizontal_distance_m": round(horiz_dist_m, 2),
                            "bbox_norm": [round(float(v), 4) for v in target.bbox_norm],
                            "traveled_m": None if last_traveled_m is None else round(last_traveled_m, 2),
                            "effective_stop_distance_m": round(effective_stop_m, 2),
                            "effective_max_distance_m": round(effective_max_m, 2),
                            "tracking_score": round(target.tracking_score, 3),
                            "standoff_clamped": bool(initial_standoff_clamped or clamped),
                            "world_pose": _world_pose_from_ray(
                                t_pose, dist_m, est_world_yaw, ray_pitch_deg
                            ),
                        }
                        with self._state_lock:
                            self._lock_info = lock
                        self.vision.pin_frame(snap.frame_id)
                        self._emit(
                            "arrived",
                            f"Arrived {dist_m:.2f}m from #{target.track_id} ({target.description})",
                            lock,
                        )
                        confirm_jpeg = render_target_snapshot_jpeg(snap.bgr_frame, target, phase="arrived")
                        msg = (
                            f"Stopped safely at {dist_m:.2f}m line of sight ({horiz_dist_m:.2f}m horizontal) near `{target.description}` (#{target.track_id}) ahead of obstacle buffer."
                            if safe_obstacle_stop and not in_target_band
                            else f"Arrived at {dist_m:.2f}m line of sight ({horiz_dist_m:.2f}m horizontal) from `{target.description}` (#{target.track_id}); stop_distance_m bands horizontal distance."
                        )
                        return _result(
                            "success",
                            msg,
                            lock=lock,
                            snapshot_jpeg=confirm_jpeg,
                            cloud_calls=calls,
                            extra={
                                "traveled_m": lock["traveled_m"],
                                "distance_m": lock["distance_m"],
                                "slant_distance_m": lock["distance_m"],
                                "horizontal_distance_m": lock["horizontal_distance_m"],
                                "frame_id": snap.frame_id,
                                "image_size": [int(w_px), int(h_px)],
                                "next": (
                                    "Find complete. Do NOT fly a new search leg. If the lock box "
                                    "looks small or partly hidden, call "
                                    f"zoom_frame(bbox={[round(float(v), 4) for v in target.bbox_norm]}, "
                                    f"frame_id={snap.frame_id}, zoom=4) once to confirm identity, then report."
                                ),
                            },
                        )
                else:
                    arrived_since = None

            if (
                mode == "approach"
                and not in_arrival_zone
                and eff_max_travel_m is not None
                and last_traveled_m is not None
                and last_traveled_m >= eff_max_travel_m
            ):
                self.controller.stop_and_hover()
                self.vision.set_hud_state("locked", f"Checkpoint {last_traveled_m:.1f}m")
                h_chk, w_chk = snap.bgr_frame.shape[:2]
                lock = {
                    "lock_kind": "track",
                    "track_id": target.track_id,
                    "description": target.description,
                    "distance_m": None if dist_m is None else round(dist_m, 2),
                    "horizontal_distance_m": None if horiz_dist_m is None else round(horiz_dist_m, 2),
                    "bbox_norm": [round(float(v), 4) for v in target.bbox_norm],
                    "traveled_m": round(last_traveled_m, 2),
                    "effective_stop_distance_m": round(effective_stop_m, 2),
                    "effective_max_distance_m": round(effective_max_m, 2),
                    "tracking_score": round(target.tracking_score, 3),
                    "standoff_clamped": bool(initial_standoff_clamped or clamped),
                    "world_pose": _world_pose_from_ray(
                        t_pose, dist_m, est_world_yaw, ray_pitch_deg
                    ),
                }
                with self._state_lock:
                    self._lock_info = lock
                self._emit(
                    "travel_checkpoint",
                    f"Checkpoint after {last_traveled_m:.2f}m toward #{target.track_id} ({target.description})",
                    lock,
                )
                self.vision.pin_frame(snap.frame_id)
                chk_jpeg = render_target_snapshot_jpeg(
                    snap.bgr_frame, target, phase="locked", coord_grid=False
                )
                chk_extra: dict[str, Any] = {
                    "traveled_m": round(last_traveled_m, 2),
                    "max_travel_m": round(eff_max_travel_m, 2),
                    "distance_m": lock["distance_m"],
                    "slant_distance_m": lock["distance_m"],
                    "horizontal_distance_m": lock["horizontal_distance_m"],
                    "image_size": [w_chk, h_chk],
                    "frame_id": snap.frame_id,
                }
                if use_guide:
                    self._attach_coord_guide(chk_extra, "coord", COORD_GUIDE_TEXT)
                dist_note = (
                    f" (~{dist_m:.2f}m from target)"
                    if dist_m is not None
                    else ""
                )
                msg = (
                    f"Travel checkpoint reached after {last_traveled_m:.2f}m toward `{target.description}` "
                    f"(#{target.track_id}){dist_note}. Hovering with lock active. Inspect the attached frame "
                    "to verify course, call `approach_target(...)` to continue, pick a new `point=[x, y]`, or "
                    "call `clear_target_lock()` to stop."
                )
                return _result(
                    "checkpoint",
                    msg,
                    lock=lock,
                    snapshot_jpeg=chk_jpeg,
                    cloud_calls=calls,
                    extra=chk_extra,
                )

            cancel.wait(timeout=0.05)

          self.vision.set_hud_state("idle")
          return _result("stopped", f"{skill_name} cancelled.", lock=self.lock_info(), cloud_calls=calls)
        finally:
          self._hold_gimbal_current()

    def _ensure_lock_for_motion(
        self,
        *,
        description: str | None,
        track_id: int | None,
        cancel: threading.Event,
        point: Sequence[float] | None = None,
        bbox: Sequence[float] | None = None,
        coord_space: str = "norm",
        frame_id: int | None = None,
        candidate_id: int | None = None,
    ) -> tuple[int, dict[str, Any] | None]:
        """Reuse a target lock, use an explicit selection, or ask the spotter."""
        norm_desc = (description or "").strip()
        use_guide = self._use_agent_coord_guide()
        if point is not None or bbox is not None or candidate_id is not None:
            if candidate_id is not None and not self._uses_oracle:
                return 0, _result("error", "Candidate ids are only available with Game truth (GTA).")
            snap = self._wait_snapshot(cancel, timeout_s=1.2)
            if snap is None:
                return 0, _result("error", "No camera frames available from VisionEngine.")
            self.vision.pin_frame(snap.frame_id)
            desc = norm_desc or "target"
            try:
                target, lock, _, _ = self._seed_agent_lock(
                    snap,
                    point=point,
                    bbox=bbox,
                    description=desc,
                    coord_space=coord_space,
                    frame_id=frame_id,
                    candidate_id=candidate_id,
                    hud_phase="locked",
                    coord_grid=False,
                    aim_gimbal=False,
                )
            except _OracleTargetNotFound as exc:
                return 0, _result("not_found", str(exc))
            except ValueError as exc:
                return 0, _result("error", str(exc))
            if not self._uses_oracle and (
                not target.visible or lock.get("seed_too_small") or lock.get("seed_stale") or lock.get("seed_suspect_forward")
            ):
                self.vision.clear_lock()
                with self._state_lock:
                    self._lock_info = None
                    self._active_description = None
                if lock.get("seed_suspect_forward"):
                    no_lock_msg = (
                        f"Nothing was locked for `{desc}` and nothing will fly. {lock.get('seed_warning') or ''} "
                        "Do not approach on this seed: a mask that changes size that much between the inspected "
                        "picture and the live picture is on a different object in the live picture."
                    )
                elif lock.get("seed_stale"):
                    no_lock_msg = (
                        f"The tracker could not follow `{desc}` from the inspected frame to the current "
                        f"frame, and the appearance search was not confident (frame "
                        f"{lock.get('seed_frame_id')}, coord_space={lock.get('coord_space_used')}). "
                        "The lock would be on a stale point, so nothing is flying. Call "
                        "`capture_snapshot()` again and lock on the target's current position."
                    )
                elif lock.get("seed_too_small"):
                    no_lock_msg = (
                        f"The confirmed mask for `{desc}` is only {lock.get('seed_box_px')} px "
                        f"(frame {lock.get('seed_frame_id')}, coord_space={lock.get('coord_space_used')}). "
                        "It is too small for the tracker to follow reliably, so nothing is flying. Zoom to "
                        "confirm the sighting is the target, then fly closer until the mask resolves "
                        "(`fly_closer` below suggests one bounded goto leg from the seed estimate), "
                        "then `capture_snapshot()` and lock again."
                    )
                else:
                    no_lock_msg = (
                        f"The tracker could not confirm `{desc}` at point=[{lock.get('point_norm')}] "
                        f"(frame {lock.get('seed_frame_id')}, coord_space={lock.get('coord_space_used')}). "
                        "Nothing is flying. Inspect the returned image and pass the target's body-center "
                        "point again; if you are not sure it is the target, `zoom_frame` first."
                    )
                fly_closer = self._fly_closer_hint(target, snap) if lock.get("seed_too_small") else None
                extra_no_lock: dict[str, Any] = {
                    "image_size": [int(snap.bgr_frame.shape[1]), int(snap.bgr_frame.shape[0])],
                    "frame_id": snap.frame_id,
                    "live_frame_id": lock.get("live_frame_id", snap.frame_id),
                    "seed_frame_id": lock.get("seed_frame_id"),
                    "returned_image_is_seed_frame": lock.get("returned_image_is_seed_frame"),
                    "coord_space": lock.get("coord_space_used", "norm"),
                }
                self._attach_coord_guide(extra_no_lock, "coord", COORD_GUIDE_TEXT)
                if fly_closer is not None:
                    extra_no_lock["fly_closer"] = fly_closer
                    suggested = fly_closer.get("suggested_goto")
                    if isinstance(suggested, Mapping):
                        no_lock_msg += (
                            f" Suggested leg: goto(north_m={suggested['north_m']}, "
                            f"east_m={suggested['east_m']}, up_m={suggested['up_m']}) travels "
                            f"~{fly_closer['suggested_travel_m']} m toward the estimated target "
                            f"(~{fly_closer['estimated_horizontal_distance_m']} m horizontal, estimate "
                            f"basis: {fly_closer['basis']})."
                        )
                return 0, _result(
                    "no_lock",
                    no_lock_msg,
                    lock=_inactive_lock(lock),
                    snapshot_jpeg=render_target_snapshot_jpeg(
                        snap.bgr_frame, None, phase="idle", coord_grid=False
                    ),
                    extra=extra_no_lock,
                )
            self._emit("target_locked", f"Agent locked #{target.track_id} ({target.description})", lock)
            return 0, None

        cur = self.vision.locked_target()
        if self._uses_oracle and track_id is not None:
            if cur is not None and int(track_id) == cur.track_id:
                return 0, None
            return 0, _result("not_found", "That target is not locked. Use its candidate id to lock it.")
        if cur is not None:
            if self._uses_oracle and (not norm_desc or cur.description.strip().lower() == norm_desc.lower()):
                return 0, None
            if track_id is not None and int(track_id) == cur.track_id and cur.health == "healthy":
                return 0, None
            if norm_desc and cur.description.strip().lower() == norm_desc.lower() and cur.health == "healthy":
                return 0, None
            if not norm_desc and cur.health == "healthy":
                return 0, None

        if not self.grounding.is_available():
            snap = self._wait_snapshot(cancel, timeout_s=0.6)
            if getattr(self.grounding, "provider_name", "") == "agent":
                if snap is not None:
                    self.vision.pin_frame(snap.frame_id)
                    h_f, w_f = snap.bgr_frame.shape[:2]
                    _agent_extra = {
                        "image_size": [w_f, h_f],
                        "frame_id": snap.frame_id,
                    }
                    self._attach_coord_guide(_agent_extra, "coord", COORD_GUIDE_TEXT)
                    return 0, _result(
                        "no_lock",
                        (
                            "No active target lock. Inspect the attached image, read the "
                            "target's body-center `point=[x, y]`, and call "
                            f"`lock_target(point=[x, y], frame_id={snap.frame_id}, coord_space='norm')`. "
                            "After status='success', call `approach_target(track_id=<lock.track_id>)`. "
                            "(You may also pass the point and frame_id straight to `approach_target`.)"
                        ),
                        snapshot_jpeg=render_target_snapshot_jpeg(
                            snap.bgr_frame, None, phase="idle", coord_grid=False
                        ),
                        extra=_agent_extra,
                    )
                return 0, _result(
                    "no_lock",
                    "No active target lock. Call `capture_snapshot()` and pass `point=[x, y]` to `lock_target(...)`.",
                )
            if not norm_desc:
                return 0, _result("error", "Provide `description` (or call `locate_and_lock` / `lock_target` first).")
            self._emit("grounding_unavailable", "Visual Spotter API key missing for grounded skill", {"error_kind": "auth"})
            return 0, _result(
                "grounding_unavailable",
                "Visual Spotter API key is not configured. Switch to AI Agent Vision or add a Moondream/Gemini key in Settings -> Flight Control Engine.",
                error_kind="auth",
            )

        if not norm_desc:
            return 0, _result("error", "Provide `description` (or call `locate_and_lock` / `lock_target` first).")

        snap = self._wait_snapshot(cancel, timeout_s=1.2)
        if snap is None:
            return 0, _result("error", "No camera frames available from VisionEngine.")

        self.vision.set_hud_state("spotting")
        raw_jpeg = _raw_jpeg(snap.bgr_frame)
        res = self.grounding.locate_target(raw_jpeg, norm_desc)
        calls = 0 if res.cached else 1
        if res.error_kind is not None:
            self.vision.set_hud_state("idle")
            self._emit("grounding_unavailable", res.error_message or res.reason, {"error_kind": res.error_kind})
            return calls, _result(
                "grounding_unavailable",
                res.error_message or res.reason,
                snapshot_jpeg=raw_jpeg,
                cloud_calls=calls,
                error_kind=res.error_kind,
            )
        if res.found and (res.bbox_norm is not None or (self._uses_oracle and res.point_norm is not None)):
            try:
                target, lock, _, _ = self._lock_from_locate_result(
                    res, snap, norm_desc, hud_phase="locked", aim_gimbal=False
                )
            except _OracleTargetNotFound:
                pass
            else:
                self._emit("target_locked", f"Locked #{target.track_id} ({norm_desc})", lock)
                return calls, None

        self.vision.set_hud_state("idle")
        return calls, _result(
            "not_found",
            f"Target matching {norm_desc!r} is not currently visible; call `locate_and_lock` or `look_around` to search.",
            snapshot_jpeg=raw_jpeg,
            cloud_calls=calls,
        )

    def _already_in_approach_band(
        self,
        effective_stop_m: float,
        effective_max_m: float,
        *,
        initial_standoff_clamped: bool,
    ) -> dict[str, Any] | None:
        """Return a success result without flying when the lock is already inside the stop band.

        ``approach_target`` promises to stop anywhere in ``[stop_distance_m, max_distance_m]``. If
        the lock is already there (the common case after ``lock_target``), flying another leg can
        only move the drone away from the target or make a partially hidden target look different.
        """
        snap = self.vision.latest_snapshot()
        target = snap.locked_target if snap is not None and snap.locked_target is not None else self.vision.locked_target()
        if snap is None or target is None or target.distance_m is None:
            return None
        if (
            getattr(target, "tracker_state", "tracking") == "out_of_view"
            or not getattr(target, "visible", True)
            or getattr(target, "health", "healthy") == "out_of_view"
        ):
            return None
        try:
            dist = float(target.distance_m)
        except (TypeError, ValueError):
            return None
        if not math.isfinite(dist) or dist <= 0.0:
            return None
        cur_g = self._current_gimbal_angles()
        pitch_raw = getattr(snap, "capture_gimbal_pitch_deg", None)
        if pitch_raw is None and cur_g is not None:
            pitch_raw = cur_g[0]
        try:
            pitch = float(pitch_raw) if pitch_raw is not None else 0.0
        except (TypeError, ValueError):
            pitch = 0.0
        horiz = dist * math.cos(math.radians(max(-85.0, min(45.0, pitch))))
        effective_min_m = max(1.0, effective_stop_m - 0.35)
        if not (effective_min_m <= horiz <= effective_max_m):
            return None

        telem = self.controller.flight.telemetry()
        t_pose = getattr(telem, "pose", None)
        heading = getattr(snap, "capture_heading_deg", None)
        if heading is None:
            heading = getattr(telem, "heading_deg", None)
        gimbal_yaw = getattr(snap, "capture_gimbal_yaw_deg", None)
        if gimbal_yaw is None:
            gimbal_yaw = cur_g[1] if cur_g is not None else 0.0
        h_f, w_f = snap.bgr_frame.shape[:2]
        dx_deg, dy_deg = pixel_offset_to_angles_deg(
            target.center_norm[0] - 0.5,
            target.center_norm[1] - 0.5,
            self._hfov_deg,
            w_f,
            h_f,
        )
        world_yaw = (
            wrap_angle_deg(float(heading) + float(gimbal_yaw) + dx_deg)
            if isinstance(heading, (int, float)) and not isinstance(heading, bool)
            else None
        )
        lock = {
            "lock_kind": "track",
            "track_id": target.track_id,
            "description": target.description,
            "distance_m": round(dist, 2),
            "horizontal_distance_m": round(horiz, 2),
            "bbox_norm": [round(float(v), 4) for v in target.bbox_norm],
            "traveled_m": 0.0,
            "effective_stop_distance_m": round(effective_stop_m, 2),
            "effective_max_distance_m": round(effective_max_m, 2),
            "tracking_score": round(target.tracking_score, 3),
            "standoff_clamped": bool(initial_standoff_clamped),
            "world_pose": _world_pose_from_ray(t_pose, dist, world_yaw, pitch - dy_deg),
            "already_in_range": True,
        }
        with self._state_lock:
            self._lock_info = lock
        self.vision.pin_frame(snap.frame_id)
        self.controller.stop_and_hover()
        self.vision.set_hud_state("arrived")
        self._emit(
            "arrived",
            f"Already {horiz:.2f}m from #{target.track_id} ({target.description}); no flight needed",
            lock,
        )
        msg = (
            f"Already at {horiz:.2f}m horizontal ({dist:.2f}m line of sight) from "
            f"`{target.description}` (#{target.track_id}); inside the stop band, so no flight was needed."
        )
        return _result(
            "success",
            msg,
            lock=lock,
            snapshot_jpeg=render_target_snapshot_jpeg(snap.bgr_frame, target, phase="arrived"),
            extra={
                "traveled_m": 0.0,
                "distance_m": lock["distance_m"],
                "slant_distance_m": lock["distance_m"],
                "horizontal_distance_m": lock["horizontal_distance_m"],
                "already_in_range": True,
                "frame_id": snap.frame_id,
                "image_size": [int(w_f), int(h_f)],
                "next": (
                    "Find complete. Do NOT fly a new search leg. If the lock box looks small or "
                    f"partly hidden, call zoom_frame(bbox={[round(float(v), 4) for v in target.bbox_norm]}, "
                    f"frame_id={snap.frame_id}, zoom=4) once to confirm identity, then report."
                ),
            },
        )

    def approach_target(
        self,
        description: str | None = None,
        track_id: int | None = None,
        base_classes: Sequence[str] | None = None,
        stop_distance_m: float = 3.0,
        timeout_s: float = 45.0,
        environment: Literal["indoor", "outdoor"] | None = None,
        point: Sequence[float] | None = None,
        bbox: Sequence[float] | None = None,
        coord_space: str = "norm",
        frame_id: int | None = None,
        max_distance_m: float | None = None,
        max_travel_m: float | None = None,
    ) -> dict[str, Any]:
        cancel = self._begin_skill("approach_target", environment)
        calls = 0
        try:
            not_ready = self._prepare_airborne_flight(cancel)
            if not_ready is not None:
                return not_ready
            eff_dist, eff_max, initial_clamped = self._apply_env_and_bounds(
                stop_distance_m, max_distance_m, description, base_classes
            )
            c, err_res = self._ensure_lock_for_motion(
                description=description,
                track_id=track_id,
                cancel=cancel,
                point=point,
                bbox=bbox,
                coord_space=coord_space,
                frame_id=frame_id,
            )
            calls += c
            if err_res is not None:
                return err_res
            early = self._already_in_approach_band(
                eff_dist,
                eff_max,
                initial_standoff_clamped=initial_clamped,
            )
            if early is not None:
                early["cloud_calls"] = calls
                early["gemini_calls"] = calls
                return early
            active_desc = (description or (self.vision.locked_target().description if self.vision.locked_target() else "") or None)
            res = self._run_pid_loop(
                skill_name="approach_target",
                cancel=cancel,
                description=active_desc,
                target_distance_m=eff_dist,
                duration_s=float(timeout_s),
                mode="approach",
                base_classes=base_classes,
                initial_standoff_clamped=initial_clamped,
                max_distance_m=max_distance_m,
                max_travel_m=max_travel_m,
            )
            res["cloud_calls"] = calls + int(res.get("cloud_calls", 0))
            res["gemini_calls"] = res["cloud_calls"]
            return res
        finally:
            self._end_skill(cancel, "approach_target", "done")

    def follow_target(
        self,
        description: str | None = None,
        track_id: int | None = None,
        base_classes: Sequence[str] | None = None,
        follow_distance_m: float = 3.0,
        duration_s: float = 30.0,
        environment: Literal["indoor", "outdoor"] | None = None,
        point: Sequence[float] | None = None,
        bbox: Sequence[float] | None = None,
        coord_space: str = "norm",
        candidate_id: int | None = None,
        frame_id: int | None = None,
    ) -> dict[str, Any]:
        cancel = self._begin_skill("follow_target", environment)
        calls = 0
        try:
            not_ready = self._prepare_airborne_flight(cancel)
            if not_ready is not None:
                return not_ready
            eff_dist, _ = self._apply_env_and_standoff(follow_distance_m, description, base_classes)
            c, err_res = self._ensure_lock_for_motion(
                description=description,
                track_id=track_id,
                cancel=cancel,
                point=point,
                bbox=bbox,
                coord_space=coord_space,
                candidate_id=candidate_id,
                frame_id=frame_id,
            )
            calls += c
            if err_res is not None:
                return err_res
            active_desc = (description or (self.vision.locked_target().description if self.vision.locked_target() else "") or None)
            res = self._run_pid_loop(
                skill_name="follow_target",
                cancel=cancel,
                description=active_desc,
                target_distance_m=eff_dist,
                duration_s=float(duration_s),
                mode="follow",
                base_classes=base_classes,
            )
            res["cloud_calls"] = calls + int(res.get("cloud_calls", 0))
            res["gemini_calls"] = res["cloud_calls"]
            return res
        finally:
            self._end_skill(cancel, "follow_target", "done")

    def orbit_target(
        self,
        description: str | None = None,
        track_id: int | None = None,
        base_classes: Sequence[str] | None = None,
        orbit_radius_m: float = 3.0,
        duration_s: float = 25.0,
        direction: Literal["cw", "ccw"] = "cw",
        environment: Literal["indoor", "outdoor"] | None = None,
        point: Sequence[float] | None = None,
        bbox: Sequence[float] | None = None,
        coord_space: str = "norm",
        frame_id: int | None = None,
    ) -> dict[str, Any]:
        cancel = self._begin_skill("orbit_target", environment)
        calls = 0
        try:
            not_ready = self._prepare_airborne_flight(cancel)
            if not_ready is not None:
                return not_ready
            eff_dist, _ = self._apply_env_and_standoff(orbit_radius_m, description, base_classes)
            c, err_res = self._ensure_lock_for_motion(
                description=description,
                track_id=track_id,
                cancel=cancel,
                point=point,
                bbox=bbox,
                coord_space=coord_space,
                frame_id=frame_id,
            )
            calls += c
            if err_res is not None:
                return err_res
            active_desc = (description or (self.vision.locked_target().description if self.vision.locked_target() else "") or None)
            res = self._run_pid_loop(
                skill_name="orbit_target",
                cancel=cancel,
                description=active_desc,
                target_distance_m=eff_dist,
                duration_s=float(duration_s),
                mode="orbit",
                orbit_direction="ccw" if str(direction).lower() == "ccw" else "cw",
                base_classes=base_classes,
            )
            res["cloud_calls"] = calls + int(res.get("cloud_calls", 0))
            res["gemini_calls"] = res["cloud_calls"]
            return res
        finally:
            self._end_skill(cancel, "orbit_target", "done")

    def yaw_and_scan(
        self,
        description: str = "",
        delta_yaw_deg: float = 45.0,
        environment: Literal["indoor", "outdoor"] | None = None,
    ) -> dict[str, Any]:
        """Smoothly yaw by `delta_yaw_deg` and capture an annotated or raw frame with Depth clearance."""
        cancel = self._begin_skill("yaw_and_scan", environment)
        try:
            not_ready = self._prepare_airborne_flight(cancel)
            if not_ready is not None:
                return not_ready
            self.vision.set_hud_state("scanning", f"yaw {delta_yaw_deg:+.0f} deg")
            err = self._yaw_step(cancel, delta_yaw_deg)
            if err == "pilot_override":
                return _result("pilot_override", "Pilot override active; yielded control.")
            if err == "stopped":
                return _result("stopped", "yaw_and_scan cancelled.")

            snap = self._wait_snapshot(cancel, timeout_s=1.0)
            if snap is None:
                return _result("error", "No camera frames available from VisionEngine.")
            self.vision.pin_frame(snap.frame_id)
            self._emit(
                "view_captured",
                "Captured view 1/1",
                {"view_index": 1, "num_views": 1, "frame_id": int(snap.frame_id), "tool": "yaw_and_scan"},
            )
            clr = None if snap.clearance_m is None else round(snap.clearance_m, 2)
            h_f, w_f = snap.bgr_frame.shape[:2]
            use_guide = self._use_agent_coord_guide()
            extra_scan: dict[str, Any] = {
                "clearance_m": clr,
                "image_size": [w_f, h_f],
                "frame_id": snap.frame_id,
            }
            if use_guide:
                self._attach_coord_guide(extra_scan, "coord", COORD_GUIDE_TEXT)
            return _result(
                "success",
                f"Yawed {delta_yaw_deg:+.0f} deg. Forward open clearance: {clr}m.",
                snapshot_jpeg=render_target_snapshot_jpeg(
                    snap.bgr_frame, snap.locked_target, phase="idle", coord_grid=False
                ),
                extra=extra_scan,
            )
        finally:
            self.vision.set_hud_state("idle")
            self._end_skill(cancel, "yaw_and_scan", "done")

    def scan_candidates(
        self,
        classes: Sequence[str] | None = None,
        scan_if_empty: bool = False,
        ignore_track_ids: Sequence[int] | None = None,
        environment: Literal["indoor", "outdoor"] | None = None,
    ) -> dict[str, Any]:
        """Return the current image, visible candidates, and any measured clearance."""
        cancel = self._begin_skill("scan_candidates", environment)
        try:
            snap = self._wait_snapshot(cancel, timeout_s=1.2)
            if snap is None:
                return _result("error", "No camera frames available from VisionEngine.")
            self.vision.pin_frame(snap.frame_id)
            target = snap.locked_target
            clr = None if snap.clearance_m is None else round(snap.clearance_m, 2)
            h_f, w_f = snap.bgr_frame.shape[:2]
            use_guide = self._use_agent_coord_guide()
            extra_cands: dict[str, Any] = {
                "candidates": snap.candidate_dicts(),
                "clearance_m": clr,
                "image_size": [w_f, h_f],
                "frame_id": snap.frame_id,
                **({"game_frame": snap.game_frame} if snap.oracle_candidates is not None else {}),
            }
            if use_guide:
                self._attach_coord_guide(extra_cands, "coord", COORD_GUIDE_TEXT)
            return _result(
                "success",
                "Snapshot captured." if clr is None else f"Snapshot captured (clearance: {clr}m).",
                snapshot_jpeg=render_target_snapshot_jpeg(
                    snap.bgr_frame,
                    target,
                    phase="locked" if target is not None else "idle",
                    coord_grid=False,
                ),
                extra=extra_cands,
            )
        finally:
            self._end_skill(cancel, "scan_candidates", "done")

    def measure_distance(
        self,
        point: Sequence[float] | None = None,
        point_b: Sequence[float] | None = None,
        points: Sequence[Sequence[float]] | None = None,
        bbox: Sequence[float] | None = None,
        coord_space: str = "norm",
        include_image: bool = True,
        frame_id: int | None = None,
    ) -> dict[str, Any]:
        """Measure calibrated Depth Anything V2 metric distance to point(s), a bbox, or between two points.

        Purely read-only: does not move the drone or disturb any active target lock. With
        `frame_id` (the inspected snapshot's id, as in zoom_frame/lock_target) the retained
        pinned frame is measured with its capture pose/attitude; `stale_frame` is returned
        only when that frame is no longer retained.
        """
        snap = self.vision.latest_snapshot()
        if snap is None:
            return _result("error", "Waiting for camera frame.", error_kind="no_frame")
        if frame_id is not None:
            resolved: Any = None
            getter = getattr(self.vision, "get_snapshot_by_id", None)
            if callable(getter):
                try:
                    resolved = getter(int(frame_id))
                except Exception:
                    resolved = None
            elif int(frame_id) == int(snap.frame_id):
                resolved = snap
            else:
                finder = getattr(self.vision, "get_frame_by_id", None)
                found = finder(int(frame_id)) if callable(finder) else None
                if found is not None:
                    pinned_bgr, pinned_depth = found
                    resolved = VisionSnapshot(
                        frame_id=int(frame_id),
                        timestamp=snap.timestamp,
                        bgr_frame=pinned_bgr,
                        locked_target=snap.locked_target,
                        advisory_obstacle_m=snap.advisory_obstacle_m,
                        clearance_m=snap.clearance_m,
                        depth_map_m=pinned_depth,
                        perception_latency_ms=snap.perception_latency_ms,
                        vision_fps=snap.vision_fps,
                        depth_fps=snap.depth_fps,
                        environment_mode=snap.environment_mode,
                    )
            if resolved is None:
                return _result(
                    "stale_frame",
                    (
                        "The inspected frame is no longer retained (pinned frames expire after "
                        "90 s); capture_snapshot() again and measure the new frame_id."
                    ),
                    error_kind="stale_frame",
                    extra={
                        "requested_frame_id": int(frame_id),
                        "current_frame_id": int(snap.frame_id),
                    },
                )
            snap = resolved
        if snap.depth_map_m is None:
            return _result(
                "depth_unavailable",
                "Depth Anything V2 depth map is not available yet.",
                error_kind="depth_unavailable",
            )
        self.vision.pin_frame(snap.frame_id)

        h_f, w_f = snap.bgr_frame.shape[:2]
        telem = self.controller.flight.telemetry()
        pose = getattr(telem, "pose", None)
        drone_pose: tuple[float, float, float] | None = None
        capture_pose = getattr(snap, "capture_pose", None)
        if capture_pose is not None:
            drone_pose = tuple(float(v) for v in capture_pose[:3])  # type: ignore[assignment]
        elif pose is not None:
            drone_pose = (
                float(getattr(pose, "north_m", 0.0)),
                float(getattr(pose, "east_m", 0.0)),
                float(getattr(pose, "up_m", 0.0)),
            )

        heading_deg = getattr(snap, "capture_heading_deg", None)
        if heading_deg is None:
            hdg_raw = getattr(telem, "heading_deg", None)
            heading_deg = (
                float(hdg_raw)
                if isinstance(hdg_raw, (int, float)) and not isinstance(hdg_raw, bool)
                else self._current_heading_deg()
            )
        cur_g = self._current_gimbal_angles()
        gimbal_pitch_deg = getattr(snap, "capture_gimbal_pitch_deg", None)
        if gimbal_pitch_deg is None:
            gimbal_pitch_deg = cur_g[0] if cur_g is not None else 0.0
        gimbal_yaw_deg = getattr(snap, "capture_gimbal_yaw_deg", None)
        if gimbal_yaw_deg is None:
            gimbal_yaw_deg = cur_g[1] if cur_g is not None else 0.0

        norm_points: list[tuple[str, tuple[float, float]]] = []
        norm_bbox: tuple[float, float, float, float] | None = None
        space_used = "norm"
        try:
            if point is not None:
                npt, _, space_used = _normalize_agent_coords_ex(point, None, snap.bgr_frame.shape, coord_space)
                if npt is not None:
                    norm_points.append(("A" if point_b is not None else "P1", npt))
            if point_b is not None:
                npt_b, _, space_used = _normalize_agent_coords_ex(
                    point_b, None, snap.bgr_frame.shape, coord_space
                )
                if npt_b is not None:
                    norm_points.append(("B", npt_b))
            if points is not None:
                for idx, raw_pt in enumerate(list(points)[:16]):
                    npt_i, _, space_used = _normalize_agent_coords_ex(
                        raw_pt, None, snap.bgr_frame.shape, coord_space
                    )
                    if npt_i is not None:
                        norm_points.append((f"P{idx + 1}", npt_i))
            if bbox is not None:
                _, nbx, space_used = _normalize_agent_coords_ex(
                    None, bbox, snap.bgr_frame.shape, coord_space
                )
                norm_bbox = nbx
        except ValueError as exc:
            return _result("error", str(exc), error_kind="invalid_coords")

        if not norm_points and norm_bbox is None:
            norm_points = [("center", (0.5, 0.5))]

        measurements: list[dict[str, Any]] = []
        for label, pt_norm in norm_points:
            stats = sample_point_depth(snap.depth_map_m, pt_norm)
            if stats is None:
                measurements.append({
                    "label": label,
                    "point_norm": [round(float(pt_norm[0]), 4), round(float(pt_norm[1]), 4)],
                    "distance_m": None,
                    "slant_distance_m": None,
                    "error": "no_valid_depth",
                })
                continue
            proj = project_image_point_3d(
                pt_norm,
                float(stats["median_m"]),
                hfov_deg=self._hfov_deg,
                width=w_f,
                height=h_f,
                drone_pose=drone_pose,
                heading_deg=float(heading_deg),
                gimbal_pitch_deg=float(gimbal_pitch_deg),
                gimbal_yaw_deg=float(gimbal_yaw_deg),
            )
            proj["label"] = label
            proj["min_m"] = round(float(stats["min_m"]), 2)
            proj["max_m"] = round(float(stats["max_m"]), 2)
            proj["samples"] = int(stats["samples"])
            measurements.append(proj)

        bbox_measurement: dict[str, Any] | None = None
        if norm_bbox is not None:
            bstats = sample_bbox_depth(snap.depth_map_m, norm_bbox)
            if bstats is None:
                bbox_measurement = {
                    "bbox_norm": [round(float(v), 4) for v in norm_bbox],
                    "distance_m": None,
                    "slant_distance_m": None,
                    "error": "no_valid_depth",
                }
            else:
                cx = 0.5 * (norm_bbox[0] + norm_bbox[2])
                cy = 0.5 * (norm_bbox[1] + norm_bbox[3])
                bproj = project_image_point_3d(
                    (cx, cy),
                    float(bstats["median_m"]),
                    hfov_deg=self._hfov_deg,
                    width=w_f,
                    height=h_f,
                    drone_pose=drone_pose,
                    heading_deg=float(heading_deg),
                    gimbal_pitch_deg=float(gimbal_pitch_deg),
                    gimbal_yaw_deg=float(gimbal_yaw_deg),
                )
                bproj["bbox_norm"] = [round(float(v), 4) for v in norm_bbox]
                bproj["min_m"] = round(float(bstats["min_m"]), 2)
                bproj["max_m"] = round(float(bstats["max_m"]), 2)
                bproj["samples"] = int(bstats["samples"])
                bbox_measurement = bproj

        between_points: dict[str, Any] | None = None
        valid_pts = [m for m in measurements if m.get("distance_m") is not None and isinstance(m.get("camera_xyz_m"), list)]
        if len(valid_pts) == 2:
            m0, m1 = valid_pts[0], valid_pts[1]
            xyz0 = tuple(float(v) for v in m0["camera_xyz_m"])
            xyz1 = tuple(float(v) for v in m1["camera_xyz_m"])
            between: dict[str, Any] = {
                "from": m0["label"],
                "to": m1["label"],
                "distance_3d_m": round(math.dist(xyz0, xyz1), 2),
            }
            w0 = m0.get("world_pose")
            w1 = m1.get("world_pose")
            if isinstance(w0, Mapping) and isinstance(w1, Mapping):
                dn = float(w1["north_m"]) - float(w0["north_m"])
                de = float(w1["east_m"]) - float(w0["east_m"])
                du = float(w1["up_m"]) - float(w0["up_m"])
                between["horizontal_distance_m"] = round(math.hypot(dn, de), 2)
                between["vertical_delta_m"] = round(du, 2)
            between_points = between

        parts: list[str] = []
        for m in measurements:
            if m.get("distance_m") is not None:
                parts.append(f"{m['label']}={m['distance_m']:.2f}m")
            else:
                parts.append(f"{m['label']}=N/A")
        if bbox_measurement is not None:
            if bbox_measurement.get("distance_m") is not None:
                parts.append(f"bbox={bbox_measurement['distance_m']:.2f}m")
            else:
                parts.append("bbox=N/A")
        if between_points is not None:
            parts.append(f"span({between_points['from']}->{between_points['to']})={between_points['distance_3d_m']:.2f}m")

        jpeg: bytes | None = None
        if include_image:
            jpeg = render_depth_measurements_jpeg(
                snap.bgr_frame,
                measurements,
                bbox_measurement=bbox_measurement,
                between_points=between_points,
                coord_grid=False,
            )

        clr = None if snap.clearance_m is None else round(float(snap.clearance_m), 2)
        adv = None if snap.advisory_obstacle_m is None else round(float(snap.advisory_obstacle_m), 2)
        extra: dict[str, Any] = {
            "frame_id": snap.frame_id,
            "image_size": [w_f, h_f],
            "environment_mode": snap.environment_mode,
            "coord_space": space_used,
            "depth_scale": round(float(getattr(snap, "depth_scale", 1.0)), 4),
            "clearance_m": clr,
            "advisory_obstacle_m": adv,
            "measurements": measurements,
            "distance_m_meaning": (
                "measurements[].distance_m is the slant (direct camera-to-measured-point) "
                "distance, kept for compatibility with slant_distance_m; optical_depth_m "
                "is the along-axis depth sampled, and horizontal_distance_m (when present) "
                "is the ground distance. bbox_measurement follows the same meanings."
            ),
            "world_pose_basis": (
                f"capture pose and attitude of frame {snap.frame_id}"
                if capture_pose is not None
                else "live pose/attitude; the measured frame is retained but its capture pose was not recorded"
            ),
        }
        if bbox_measurement is not None:
            extra["bbox_measurement"] = bbox_measurement
        if between_points is not None:
            extra["between_points"] = between_points

        return _result(
            "success",
            "Depth measurements: " + (", ".join(parts) if parts else "ok") + ".",
            snapshot_jpeg=jpeg,
            extra=extra,
        )

    def zoom_frame(
        self,
        point: Sequence[float] | None = None,
        bbox: Sequence[float] | None = None,
        frame_id: int | None = None,
        zoom: float = 4.0,
        coord_space: str = "norm",
        include_image: bool = True,
    ) -> dict[str, Any]:
        """Digitally magnify part of a camera frame without flying.

        A person at 10-20 m is only a few tens of pixels in the wide 640x480 view, so colour and
        posture are ambiguous. This crops the requested point/bbox from the inspected frame (or
        the live frame), upscales it to 640x480 and returns the original-frame mapping. It is
        read-only and keeps the frame pinned for a following ``lock_target``.
        """
        latest = self.vision.latest_snapshot()
        if latest is None:
            return _result("error", "Waiting for camera frame.", error_kind="no_frame")

        capture: VisionSnapshot | None = latest
        bgr = latest.bgr_frame
        depth = latest.depth_map_m
        resolved_frame_id = int(latest.frame_id)
        if frame_id is not None:
            resolved_frame_id = int(frame_id)
            # Prefer the retained snapshot: its capture attitude/pose describe this exact
            # frame, whereas live values may have changed (e.g. gimbal aimed) since.
            pinned_snap = None
            snap_getter = getattr(self.vision, "get_snapshot_by_id", None)
            if callable(snap_getter):
                try:
                    pinned_snap = snap_getter(resolved_frame_id)
                except Exception:
                    pinned_snap = None
            if pinned_snap is not None:
                frame = (pinned_snap.bgr_frame, pinned_snap.depth_map_m)
            else:
                finder = getattr(self.vision, "get_frame_by_id", None)
                frame = finder(resolved_frame_id) if callable(finder) else None
            if frame is None:
                return _result(
                    "stale_frame",
                    (
                        "The inspected frame is no longer retained; capture_snapshot() again "
                        "and zoom the new frame."
                    ),
                    error_kind="stale_frame",
                    extra={
                        "requested_frame_id": resolved_frame_id,
                        "current_frame_id": int(latest.frame_id),
                    },
                )
            bgr, depth = frame
            capture = pinned_snap
        self.vision.pin_frame(resolved_frame_id)
        if getattr(bgr, "size", 0) == 0:
            return _result("error", "The requested frame has no image.", error_kind="no_frame")

        try:
            norm_point, norm_bbox, space_used = _normalize_agent_coords_ex(
                point, bbox, bgr.shape, coord_space
            )
        except ValueError as exc:
            return _result("error", str(exc), error_kind="invalid_coords")

        h_f, w_f = bgr.shape[:2]
        if norm_bbox is not None:
            target_x = 0.5 * (norm_bbox[0] + norm_bbox[2])
            target_y = 0.5 * (norm_bbox[1] + norm_bbox[3])
            half = max(norm_bbox[2] - norm_bbox[0], norm_bbox[3] - norm_bbox[1]) * 0.5
            half = max(half * 1.25, 0.5 / 8.0)
        elif norm_point is not None:
            target_x, target_y = norm_point
            half = 0.5 / max(1.0, min(8.0, float(zoom)))
        else:
            target_x, target_y = 0.5, 0.5
            half = 0.5 / max(1.0, min(8.0, float(zoom)))
        half = max(0.5 / 8.0, min(0.5, half))
        # Keep a 4:3 crop (equal normalized halves) and slide it inside the frame at an edge.
        # ``lock_point`` stays the point the agent asked to inspect, which may sit off-centre
        # after that slide; ``crop_norm`` maps any point in the zoomed image back.
        center_x = max(half, min(1.0 - half, target_x))
        center_y = max(half, min(1.0 - half, target_y))
        x0, y0, x1, y1 = center_x - half, center_y - half, center_x + half, center_y + half
        px0, py0 = max(0, int(round(x0 * w_f))), max(0, int(round(y0 * h_f)))
        px1, py1 = min(w_f, int(round(x1 * w_f))), min(h_f, int(round(y1 * h_f)))
        if px1 - px0 < 8 or py1 - py0 < 8:
            return _result(
                "error",
                "Zoom crop is smaller than 8 px; choose a larger bbox or a lower zoom.",
                error_kind="invalid_zoom",
            )
        crop = bgr[py0:py1, px0:px1]
        zoomed = cv2.resize(crop, (640, 480), interpolation=cv2.INTER_CUBIC)
        actual_zoom = round(0.5 / half, 2)

        lock_point = [round(float(target_x), 4), round(float(target_y), 4)]
        distance_m: float | None = None
        depth_stats = None
        if depth is not None:
            depth_stats = (
                sample_bbox_depth(depth, norm_bbox)
                if norm_bbox is not None
                else sample_point_depth(depth, (target_x, target_y))
            )
            if depth_stats is not None:
                distance_m = round(float(depth_stats["median_m"]), 2)

        world_pose: dict[str, Any] | None = None
        inspected_slant_m: float | None = None
        if distance_m is not None:
            telem = self.controller.flight.telemetry()
            pose = getattr(telem, "pose", None)
            drone_pose = None
            capture_pose = getattr(capture, "capture_pose", None) if capture else None
            if capture_pose is not None:
                drone_pose = tuple(float(v) for v in capture_pose[:3])
            elif pose is not None:
                drone_pose = (
                    float(getattr(pose, "north_m", 0.0)),
                    float(getattr(pose, "east_m", 0.0)),
                    float(getattr(pose, "up_m", 0.0)),
                )
            heading_deg = getattr(capture, "capture_heading_deg", None) if capture else None
            if heading_deg is None:
                heading_deg = self._current_heading_deg()
            current_gimbal = self._current_gimbal_angles()
            pitch_deg = (
                getattr(capture, "capture_gimbal_pitch_deg", None) if capture else None
            )
            if pitch_deg is None:
                pitch_deg = current_gimbal[0] if current_gimbal is not None else 0.0
            yaw_deg = getattr(capture, "capture_gimbal_yaw_deg", None) if capture else None
            if yaw_deg is None:
                yaw_deg = current_gimbal[1] if current_gimbal is not None else 0.0
            projected = project_image_point_3d(
                (target_x, target_y),
                distance_m,
                hfov_deg=self._hfov_deg,
                width=w_f,
                height=h_f,
                drone_pose=drone_pose,
                heading_deg=float(heading_deg),
                gimbal_pitch_deg=float(pitch_deg),
                gimbal_yaw_deg=float(yaw_deg),
            )
            world_pose = projected.get("world_pose")
            _slant_raw = projected.get("slant_distance_m", projected.get("distance_m"))
            inspected_slant_m = float(_slant_raw) if isinstance(_slant_raw, (int, float)) and not isinstance(_slant_raw, bool) else None

        jpeg: bytes | None = None
        if include_image:
            ok, buffer = cv2.imencode(".jpg", zoomed, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            if not ok:
                return _result("error", "Failed to encode the zoom image.", error_kind="encode_failed")
            jpeg = buffer.tobytes()

        extra: dict[str, Any] = {
            "frame_id": resolved_frame_id,
            "zoom": actual_zoom,
            "requested_zoom": float(zoom),
            "crop_norm": [round(float(v), 4) for v in (x0, y0, x1, y1)],
            "lock_point": lock_point,
            "crop_center": [round(float(center_x), 4), round(float(center_y), 4)],
            "crop_px": [int(px1 - px0), int(py1 - py0)],
            "image_size": [int(w_f), int(h_f)],
            "zoom_image_size": [640, 480],
            "coord_space": space_used,
            "distance_m": distance_m,
            "depth_at_inspected_point_m": distance_m,
            "inspected_point_slant_distance_m": inspected_slant_m,
            "distance_m_meaning": (
                "distance_m (kept for compatibility) is the optical depth at "
                "measured_point_norm, the point you inspected - not automatically the "
                "target's distance. inspected_point_slant_distance_m is the direct "
                "camera-to-that-point distance."
            ),
            "measured_point_norm": lock_point,
            "depth_sample": (
                "median depth over the requested bbox (around its center)"
                if norm_bbox is not None
                else "median depth in a window around measured_point_norm (lock_point); "
                "it describes that point/region, not automatically the target in the crop"
            ),
            "world_pose": world_pose,
            "next": (
                "ONLY if this zoom makes the target's identity certain, lock the target's own "
                f"point (map its zoomed-image center through crop_norm; use lock_point only "
                f"when the target is at lock_point) with lock_target(point=[x, y], "
                f"frame_id={resolved_frame_id}, coord_space='norm') - locking from far away "
                "is fine and approach_target closes the distance. If it is still ambiguous or "
                "merged with a neighbouring object, do not lock it. Never goto this result's "
                "world_pose itself: it is the estimated place of the inspected point (it can be "
                "ground behind the target), and flying there can put you over the target. "
                "Measure the exact body center with measure_distance(point=[x, y], "
                f"frame_id={resolved_frame_id}) on this frame if you need a position, then "
                "either lock from here, or fly closer only to a standoff point that stays at "
                "least the stop distance (3 m to a person outdoors) short of that estimate "
                "along the bearing from your current pose, and zoom again."
            ),
        }
        if norm_point is not None and float(zoom) > actual_zoom + 1e-6:
            extra["zoom_clamped"] = (
                f"requested zoom {float(zoom):g} was limited to the maximum {actual_zoom:g}"
            )
        if norm_bbox is not None and abs(actual_zoom - float(zoom)) > 1e-6:
            extra["zoom_note"] = (
                f"requested zoom {float(zoom):g}x, but the bbox is smaller than that crop, "
                f"so the minimum crop size gave {actual_zoom:g}x"
            )
        if world_pose is not None:
            if capture is not None and getattr(capture, "capture_pose", None) is not None:
                extra["world_pose_basis"] = (
                    f"capture pose and attitude of frame {resolved_frame_id}"
                )
            else:
                extra["world_pose_basis"] = (
                    "live vehicle pose/attitude; re-measure with measure_distance(frame_id=...) "
                    "on the pinned frame if the drone has moved since this frame"
                )
        if depth_stats is not None:
            extra["min_m"] = round(float(depth_stats["min_m"]), 2)
            extra["max_m"] = round(float(depth_stats["max_m"]), 2)
            extra["samples"] = int(depth_stats["samples"])
        self._attach_coord_guide(extra, "zoom", ZOOM_COORD_GUIDE_TEXT)
        return _result(
            "success",
            f"Zoomed {actual_zoom:.1f}x around [{lock_point[0]:.2f}, {lock_point[1]:.2f}].",
            snapshot_jpeg=jpeg,
            extra=extra,
        )
