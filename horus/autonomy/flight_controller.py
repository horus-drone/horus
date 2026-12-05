"""20 Hz ArduCopter GUIDED velocity controller, safety guardrails, and autopilot preflight checks."""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
import threading
import time
from typing import Any, Callable, Literal, Sequence

logger = logging.getLogger(__name__) if False else __import__("logging").getLogger(__name__)

_PERSON_TOKENS = frozenset({
    "person",
    "people",
    "human",
    "man",
    "woman",
    "boy",
    "girl",
    "pedestrian",
    "hiker",
    "worker",
    "runner",
    "child",
    "adult",
})


@dataclass(frozen=True, slots=True)
class SafetyProfile:
    environment: Literal["indoor", "outdoor"]
    max_vx_m_s: float
    max_vy_m_s: float
    max_vz_m_s: float
    max_yaw_rate_deg_s: float
    obstacle_brake_m: float
    hard_min_bubble_m: float
    min_alt_m: float
    max_alt_m: float
    min_person_standoff_m: float


def get_safety_profile(environment: Literal["indoor", "outdoor"]) -> SafetyProfile:
    env = "outdoor" if str(environment).strip().lower() == "outdoor" else "indoor"
    indoor_standoff = float(os.environ.get("HORUS_MIN_PERSON_STANDOFF_INDOOR", "1.8"))
    outdoor_standoff = float(os.environ.get("HORUS_MIN_PERSON_STANDOFF_OUTDOOR", "2.5"))
    if env == "indoor":
        return SafetyProfile(
            environment="indoor",
            max_vx_m_s=0.9,
            max_vy_m_s=0.8,
            max_vz_m_s=0.6,
            max_yaw_rate_deg_s=35.0,
            obstacle_brake_m=1.2,
            hard_min_bubble_m=0.9,
            min_alt_m=0.5,
            max_alt_m=3.5,
            min_person_standoff_m=max(0.5, indoor_standoff),
        )
    return SafetyProfile(
        environment="outdoor",
        max_vx_m_s=2.2,
        max_vy_m_s=1.8,
        max_vz_m_s=1.2,
        max_yaw_rate_deg_s=45.0,
        obstacle_brake_m=2.0,
        hard_min_bubble_m=1.5,
        min_alt_m=0.8,
        max_alt_m=30.0,
        min_person_standoff_m=max(0.5, outdoor_standoff),
    )


def is_person_target(
    description: str | None = None,
    base_classes: Sequence[str] | None = None,
    locked_class_name: str | None = None,
) -> bool:
    parts: list[str] = []
    if locked_class_name:
        parts.extend(str(locked_class_name).lower().split())
    if base_classes:
        for item in base_classes:
            parts.extend(str(item).lower().split())
    if description:
        cleaned = "".join(ch if ch.isalnum() else " " for ch in str(description).lower())
        parts.extend(cleaned.split())
    return any(tok in _PERSON_TOKENS for tok in parts)


MIN_TARGET_DISTANCE_M = 1.0


def _ramp_axis(current: float, target: float, max_accel: float, max_decel: float, dt: float) -> float:
    """Rate-limit velocity/yaw-rate transitions smoothly (asymmetric accel vs brisk decel)."""
    delta = float(target) - float(current)
    if abs(delta) <= 1e-6 or dt <= 0.0:
        return float(target)
    reducing = (abs(target) < abs(current)) or (current * target < 0.0)
    limit = (max_decel if reducing else max_accel) * dt
    if abs(delta) <= limit:
        return float(target)
    return float(current) + math.copysign(limit, delta)


def clamp_person_standoff(
    requested_distance_m: float,
    *,
    environment: Literal["indoor", "outdoor"],
    description: str | None = None,
    base_classes: Sequence[str] | None = None,
    locked_class_name: str | None = None,
) -> tuple[float, bool]:
    """Clamp stop/follow/orbit distance up to configurable person standoff and >= 1.0 m floor."""
    raw = float(requested_distance_m)
    dist = max(MIN_TARGET_DISTANCE_M, raw)
    floor_clamped = raw < MIN_TARGET_DISTANCE_M
    if not is_person_target(description, base_classes, locked_class_name):
        return dist, floor_clamped
    profile = get_safety_profile(environment)
    if dist < profile.min_person_standoff_m:
        return profile.min_person_standoff_m, True
    return dist, floor_clamped


def resolve_target_distance_bounds(
    stop_distance_m: float,
    *,
    max_distance_m: float | None = None,
    environment: Literal["indoor", "outdoor"],
    description: str | None = None,
    base_classes: Sequence[str] | None = None,
) -> tuple[float, float, bool]:
    """Resolve `(effective_stop_m, effective_max_m, clamped)` respecting the 1.0 m floor."""
    eff_stop, clamped = clamp_person_standoff(
        stop_distance_m,
        environment=environment,
        description=description,
        base_classes=base_classes,
    )
    if max_distance_m is None or not math.isfinite(float(max_distance_m)):
        return eff_stop, eff_stop + 0.45, clamped
    req_max = max(MIN_TARGET_DISTANCE_M, float(max_distance_m))
    if not is_person_target(description, base_classes) and req_max < eff_stop:
        eff_stop = req_max
    eff_max = max(eff_stop + 0.45, req_max)
    return eff_stop, eff_max, clamped


def _fresh_sensor_distance_m(
    sensor: Any,
    mono: float,
    max_sensor_age_s: float,
) -> float | None:
    ts = getattr(sensor, "updated_monotonic", None)
    dist = getattr(sensor, "distance_m", None)
    if (
        not isinstance(dist, (int, float))
        or isinstance(dist, bool)
        or not math.isfinite(dist)
        or ts is None
        or (mono - float(ts)) > max_sensor_age_s
    ):
        return None
    max_range = getattr(sensor, "max_range_m", None)
    if isinstance(max_range, (int, float)) and not isinstance(max_range, bool) and max_range > 0.1:
        if float(dist) >= float(max_range) - 0.08:
            return None
    return float(dist)


def resolve_forward_rangefinder_m(
    telemetry: Any,
    *,
    max_sensor_age_s: float = 1.0,
    now: float | None = None,
    direct_only: bool = False,
) -> float | None:
    """Return nearest fresh, non-saturated forward ToF distance in meters (or None)."""
    mono = time.monotonic() if now is None else float(now)
    candidates: list[float] = []

    obs_m = getattr(telemetry, "obstacle_distance_m", None)
    obs_ts = getattr(telemetry, "obstacle_distance_updated_monotonic", None)
    if (
        isinstance(obs_m, (int, float))
        and not isinstance(obs_m, bool)
        and math.isfinite(obs_m)
        and obs_ts is not None
        and (mono - float(obs_ts)) <= max_sensor_age_s
    ):
        candidates.append(float(obs_m))

    allowed = (0,) if direct_only else (0, 1, 7)
    for sensor in getattr(telemetry, "proximity", ()) or ():
        orient = int(getattr(sensor, "orientation", -1))
        if orient not in allowed:
            continue
        dist = _fresh_sensor_distance_m(sensor, mono, max_sensor_age_s)
        if dist is not None:
            candidates.append(dist)

    return min(candidates) if candidates else None


def resolve_directional_proximity(
    telemetry: Any,
    *,
    max_sensor_age_s: float = 1.0,
    now: float | None = None,
) -> dict[str, float | None]:
    """Return non-saturated nearest ToF distance per body direction (`front/right/left/back/down`)."""
    mono = time.monotonic() if now is None else float(now)
    buckets: dict[str, list[float]] = {
        "front": [],
        "right": [],
        "left": [],
        "back": [],
        "down": [],
    }
    obs_m = getattr(telemetry, "obstacle_distance_m", None)
    obs_ts = getattr(telemetry, "obstacle_distance_updated_monotonic", None)
    if (
        isinstance(obs_m, (int, float))
        and not isinstance(obs_m, bool)
        and math.isfinite(obs_m)
        and obs_ts is not None
        and (mono - float(obs_ts)) <= max_sensor_age_s
    ):
        buckets["front"].append(float(obs_m))

    for sensor in getattr(telemetry, "proximity", ()) or ():
        dist = _fresh_sensor_distance_m(sensor, mono, max_sensor_age_s)
        if dist is None:
            continue
        orient = int(getattr(sensor, "orientation", -1))
        if orient in (0, 1, 7):
            buckets["front"].append(dist)
        if orient in (1, 2, 3):
            buckets["right"].append(dist)
        if orient in (5, 6, 7):
            buckets["left"].append(dist)
        if orient in (3, 4, 5):
            buckets["back"].append(dist)
        if orient == 25:
            buckets["down"].append(dist)

    return {k: (min(v) if v else None) for k, v in buckets.items()}


def resolve_obstacle_distance(
    telemetry: Any,
    advisory_depth_m: float | None,
    *,
    max_sensor_age_s: float = 1.0,
    now: float | None = None,
) -> tuple[float | None, Literal["rangefinder", "depth_only", "none"]]:
    """Prefer fresh non-saturated MAVLink DISTANCE_SENSOR / OBSTACLE_DISTANCE over monocular depth."""
    rf_front = resolve_forward_rangefinder_m(
        telemetry, max_sensor_age_s=max_sensor_age_s, now=now, direct_only=False
    )
    if rf_front is not None:
        return rf_front, "rangefinder"

    if advisory_depth_m is not None and math.isfinite(float(advisory_depth_m)):
        return float(advisory_depth_m), "depth_only"

    return None, "none"


def _send_body_or_ned(
    flight: Any,
    vx: float,
    vy: float,
    vz: float,
    yaw_rate_deg_s: float,
    heading_deg: float | None,
    dt_s: float,
) -> None:
    if hasattr(flight, "set_velocity_body"):
        flight.set_velocity_body(vx, vy, vz, yaw_rate_deg_s)
        return
    # Fallback for simple test fakes exposing only set_velocity_ned
    hdg_rad = math.radians(float(heading_deg or 0.0))
    vn = vx * math.cos(hdg_rad) - vy * math.sin(hdg_rad)
    ve = vx * math.sin(hdg_rad) + vy * math.cos(hdg_rad)
    yaw_cmd = None
    if heading_deg is not None and abs(yaw_rate_deg_s) > 1e-3:
        yaw_cmd = (float(heading_deg) + yaw_rate_deg_s * dt_s) % 360.0
    flight.set_velocity_ned(vn, ve, vz, yaw_deg=yaw_cmd)


class AutonomyFlightController:
    """20 Hz GUIDED body-velocity controller with watchdogs, obstacle braking, and pilot override yield."""

    def __init__(
        self,
        flight: Any,
        *,
        executor: Any | None = None,
        environment_mode: Literal["indoor", "outdoor"] = "indoor",
        loop_hz: float = 20.0,
        perception_stale_ms: float | None = None,
        cmd_stale_ms: float | None = None,
        smooth_motion: bool | None = None,
        event_callback: Callable[[str, str, dict[str, Any]], None] | None = None,
    ) -> None:
        self.flight = flight
        self.executor = executor
        self._environment: Literal["indoor", "outdoor"] = (
            "outdoor" if str(environment_mode).strip().lower() == "outdoor" else "indoor"
        )
        self._profile = get_safety_profile(self._environment)
        self._loop_hz = max(5.0, float(loop_hz))
        self._perception_stale_s = (
            float(
                perception_stale_ms
                if perception_stale_ms is not None
                else os.environ.get("HORUS_PERCEPTION_STALE_MS", "1500")
            )
            / 1000.0
        )
        self._cmd_stale_s = (
            float(cmd_stale_ms if cmd_stale_ms is not None else os.environ.get("HORUS_CMD_STALE_MS", "500"))
            / 1000.0
        )
        self._smooth_motion_override = smooth_motion
        self._event_callback = event_callback

        self._lock = threading.RLock()
        self._active = False
        self._require_perception = True
        self._pilot_override_triggered = False
        self._pilot_mode_seen: str | None = None

        self._cmd_vx = 0.0
        self._cmd_vy = 0.0
        self._cmd_vz = 0.0
        self._cmd_yaw_rate = 0.0
        self._out_vx = 0.0
        self._out_vy = 0.0
        self._out_vz = 0.0
        self._out_yaw_rate = 0.0
        self._last_shape_ts = 0.0
        self._last_cmd_ts = 0.0
        self._last_perception_ts = 0.0
        self._advisory_depth_m: float | None = None
        self._last_obstacle_m: float | None = None
        self._last_obstacle_source: Literal["rangefinder", "depth_only", "none"] = "none"

        self._watchdog_active = False
        self._obstacle_braking = False
        self._last_watchdog_emit = 0.0
        self._last_brake_emit = 0.0
        self._measured_loop_hz = 0.0
        self._last_tick_ts = 0.0

        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    @property
    def profile(self) -> SafetyProfile:
        with self._lock:
            return self._profile

    @property
    def environment_mode(self) -> Literal["indoor", "outdoor"]:
        with self._lock:
            return self._environment

    @property
    def pilot_override_triggered(self) -> bool:
        with self._lock:
            return self._pilot_override_triggered

    @property
    def obstacle_braking(self) -> bool:
        with self._lock:
            return self._obstacle_braking

    def set_environment_mode(self, mode: Literal["indoor", "outdoor"]) -> SafetyProfile:
        target: Literal["indoor", "outdoor"] = (
            "outdoor" if str(mode).strip().lower() == "outdoor" else "indoor"
        )
        with self._lock:
            self._environment = target
            self._profile = get_safety_profile(target)
            return self._profile

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, name="horus-autonomy-ctrl", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self.stop_and_hover()
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None

    def _set_executor_external_control(self, active: bool) -> None:
        if self.executor is not None and hasattr(self.executor, "set_external_control"):
            try:
                self.executor.set_external_control(active)
            except Exception:
                pass

    def begin_streaming(self, *, require_perception: bool = True) -> None:
        self._set_executor_external_control(True)
        now = time.monotonic()
        with self._lock:
            self._active = True
            self._require_perception = require_perception
            self._pilot_override_triggered = False
            self._pilot_mode_seen = None
            self._watchdog_active = False
            self._obstacle_braking = False
            self._cmd_vx = 0.0
            self._cmd_vy = 0.0
            self._cmd_vz = 0.0
            self._cmd_yaw_rate = 0.0
            self._out_vx = 0.0
            self._out_vy = 0.0
            self._out_vz = 0.0
            self._out_yaw_rate = 0.0
            self._last_shape_ts = now
            self._last_cmd_ts = now
            self._last_perception_ts = now

    def set_command(
        self,
        vx_m_s: float,
        vy_m_s: float,
        vz_m_s: float,
        yaw_rate_deg_s: float,
        *,
        perception_ts: float | None = None,
        advisory_depth_m: float | None = None,
    ) -> None:
        now = time.monotonic()
        with self._lock:
            self._cmd_vx = float(vx_m_s)
            self._cmd_vy = float(vy_m_s)
            self._cmd_vz = float(vz_m_s)
            self._cmd_yaw_rate = float(yaw_rate_deg_s)
            self._last_cmd_ts = now
            if perception_ts is not None:
                self._last_perception_ts = float(perception_ts)
            if advisory_depth_m is not None or perception_ts is not None:
                self._advisory_depth_m = advisory_depth_m

    def update_perception(self, perception_ts: float, advisory_depth_m: float | None) -> None:
        with self._lock:
            self._last_perception_ts = float(perception_ts)
            self._advisory_depth_m = advisory_depth_m

    def brake(self) -> None:
        """Send one explicit zero body-velocity setpoint now (stop, hold or obstacle brake).

        This is the immediate packet that stops the vehicle on the new short GUID_TIMEOUT; the
        regular 20 Hz loop keeps sending the same zero while a skill holds.
        """
        with self._lock:
            self._cmd_vx = 0.0
            self._cmd_vy = 0.0
            self._cmd_vz = 0.0
            self._cmd_yaw_rate = 0.0
            self._out_vx = 0.0
            self._out_vy = 0.0
            self._out_vz = 0.0
            self._out_yaw_rate = 0.0
        _send_body_or_ned(
            self.flight,
            0.0,
            0.0,
            0.0,
            0.0,
            None,
            1.0 / self._loop_hz,
        )

    def stop_and_hover(self) -> None:
        """Immediately stop active velocity streaming and command zero velocity if still in GUIDED."""
        with self._lock:
            was_active = self._active
            override = self._pilot_override_triggered
            self._active = False
            self._cmd_vx = 0.0
            self._cmd_vy = 0.0
            self._cmd_vz = 0.0
            self._cmd_yaw_rate = 0.0
            self._out_vx = 0.0
            self._out_vy = 0.0
            self._out_vz = 0.0
            self._out_yaw_rate = 0.0
            self._last_shape_ts = 0.0
            self._measured_loop_hz = 0.0

        if not override:
            try:
                telem = self.flight.telemetry()
                mode = str(getattr(telem, "mode", "GUIDED") or "GUIDED").upper()
                if mode == "GUIDED" or was_active:
                    if mode == "GUIDED":
                        self.brake()
            except Exception:
                pass
        self._set_executor_external_control(False)

    def _emit(self, kind: str, summary: str, data: dict[str, Any]) -> None:
        if self._event_callback is None:
            return
        try:
            self._event_callback(kind, summary, data)
        except Exception:
            pass

    def _loop(self) -> None:
        period = 1.0 / self._loop_hz
        while not self._stop_event.is_set():
            started = time.monotonic()
            try:
                self.tick_once(now=started)
            except Exception as exc:
                logger.warning("Autonomous flight controller tick error: %s", exc)
            elapsed = time.monotonic() - started
            sleep_s = period - elapsed
            if sleep_s > 0:
                self._stop_event.wait(timeout=sleep_s)

    def tick_once(self, *, now: float | None = None) -> dict[str, Any]:
        """Run one deterministic 20 Hz safety + setpoint tick (exposed for unit tests too)."""
        ts = time.monotonic() if now is None else float(now)
        with self._lock:
            if not self._active:
                return {"active": False}
            if self._last_tick_ts > 0.0:
                dt = ts - self._last_tick_ts
                if dt > 1e-4:
                    self._measured_loop_hz = 1.0 / dt
            self._last_tick_ts = ts

            profile = self._profile
            require_perc = self._require_perception
            last_cmd = self._last_cmd_ts
            last_perc = self._last_perception_ts
            advisory_depth = self._advisory_depth_m
            raw_vx = self._cmd_vx
            raw_vy = self._cmd_vy
            raw_vz = self._cmd_vz
            raw_yaw_rate = self._cmd_yaw_rate

        telem = self.flight.telemetry()
        mode = str(getattr(telem, "mode", "UNKNOWN") or "UNKNOWN").upper()

        # 1. Pilot RC override yield: never fight a pilot or autopilot failsafe
        if mode != "GUIDED":
            with self._lock:
                self._active = False
                self._pilot_override_triggered = True
                self._pilot_mode_seen = mode
                self._measured_loop_hz = 0.0
            self._set_executor_external_control(False)
            self._emit("pilot_override", f"Pilot/autopilot mode {mode} took control; yielding", {"mode": mode})
            return {"active": False, "pilot_override": True, "mode": mode}

        # 2. Dead-man watchdogs (> 500 ms stale perception or command)
        cmd_stale = (ts - last_cmd) > self._cmd_stale_s
        perc_stale = require_perc and ((ts - last_perc) > self._perception_stale_s)
        if cmd_stale or perc_stale:
            reason = "perception_stale" if perc_stale else "command_stale"
            with self._lock:
                self._watchdog_active = True
                should_emit = (ts - self._last_watchdog_emit) >= 2.0
                if should_emit:
                    self._last_watchdog_emit = ts
            _send_body_or_ned(
                self.flight,
                0.0,
                0.0,
                0.0,
                0.0,
                getattr(telem, "heading_deg", None),
                1.0 / self._loop_hz,
            )
            if should_emit:
                self._emit("watchdog_hover", f"Watchdog hover ({reason})", {"reason": reason})
            return {"active": True, "watchdog_hover": True, "reason": reason, "sent": (0.0, 0.0, 0.0, 0.0)}

        with self._lock:
            self._watchdog_active = False

        # 3. Profile clamps
        vx = max(-profile.max_vx_m_s, min(profile.max_vx_m_s, raw_vx))
        vy = max(-profile.max_vy_m_s, min(profile.max_vy_m_s, raw_vy))
        vz = max(-profile.max_vz_m_s, min(profile.max_vz_m_s, raw_vz))
        yaw_rate = max(-profile.max_yaw_rate_deg_s, min(profile.max_yaw_rate_deg_s, raw_yaw_rate))

        # 4. Altitude & downward rangefinder floor bounds (NED vz < 0 is climb, vz > 0 is descend)
        pose = getattr(telem, "pose", None)
        alt_m = getattr(pose, "up_m", None) if pose is not None else None
        prox = resolve_directional_proximity(telem, now=ts)
        down_m = prox["down"]
        if isinstance(alt_m, (int, float)) and math.isfinite(alt_m):
            if alt_m >= profile.max_alt_m and vz < 0.0:
                vz = 0.0
            if alt_m <= profile.min_alt_m and vz > 0.0:
                vz = 0.0
        if down_m is not None and down_m <= profile.min_alt_m and vz > 0.0:
            vz = 0.0

        # 5. 360-degree proximity & monocular obstacle safety envelope
        obs_m, obs_src = resolve_obstacle_distance(telem, advisory_depth, now=ts)
        braking = False
        if obs_m is not None:
            if obs_m <= profile.hard_min_bubble_m:
                braking = True
                pushback = min(0.60, max(0.25, 0.60 * (profile.hard_min_bubble_m - obs_m)))
                vx = min(vx, -pushback)
                vy = 0.0
                vz = min(vz, 0.0)
            elif obs_m <= profile.obstacle_brake_m:
                braking = True
                vx = min(vx, 0.0)
            elif obs_m <= profile.obstacle_brake_m + 1.5 and vx > 0.0:
                margin = max(0.0, (obs_m - profile.obstacle_brake_m) / 1.5)
                vx = min(vx, profile.max_vx_m_s * margin)

        if prox["right"] is not None and prox["right"] <= profile.obstacle_brake_m and vy > 0.0:
            vy = 0.0
        if prox["left"] is not None and prox["left"] <= profile.obstacle_brake_m and vy < 0.0:
            vy = 0.0
        if prox["back"] is not None and prox["back"] <= profile.obstacle_brake_m and vx < 0.0:
            vx = 0.0

        with self._lock:
            self._last_obstacle_m = obs_m
            self._last_obstacle_source = obs_src
            self._obstacle_braking = braking
            should_emit_brake = braking and ((ts - self._last_brake_emit) >= 2.0)
            if should_emit_brake:
                self._last_brake_emit = ts

        if should_emit_brake:
            self._emit(
                "obstacle_brake",
                f"Obstacle brake at {obs_m:.2f}m ({obs_src})",
                {"distance_m": round(obs_m or 0.0, 2), "source": obs_src},
            )

        with self._lock:
            use_smooth = (
                bool(self._smooth_motion_override)
                if self._smooth_motion_override is not None
                else (self._thread is not None and self._thread.is_alive())
            )
            instant_hold = (
                abs(raw_vx) <= 1e-6
                and abs(raw_vy) <= 1e-6
                and abs(raw_vz) <= 1e-6
                and abs(raw_yaw_rate) <= 1e-6
            )
            dt_shape = min(0.25, max(0.0, ts - self._last_shape_ts)) if self._last_shape_ts > 0.0 else (1.0 / self._loop_hz)
            self._last_shape_ts = ts
            if use_smooth and not braking and not instant_hold and dt_shape > 0.0:
                accel_xy = 1.20 if profile.environment == "indoor" else 2.00
                decel_xy = 2.50
                vx = _ramp_axis(self._out_vx, vx, accel_xy, decel_xy, dt_shape)
                vy = _ramp_axis(self._out_vy, vy, accel_xy, decel_xy, dt_shape)
                vz = _ramp_axis(self._out_vz, vz, 1.20, 2.00, dt_shape)
                yaw_rate = _ramp_axis(self._out_yaw_rate, yaw_rate, 90.0, 140.0, dt_shape)
            self._out_vx = vx
            self._out_vy = vy
            self._out_vz = vz
            self._out_yaw_rate = yaw_rate

        _send_body_or_ned(
            self.flight,
            vx,
            vy,
            vz,
            yaw_rate,
            getattr(telem, "heading_deg", None),
            1.0 / self._loop_hz,
        )
        return {
            "active": True,
            "watchdog_hover": False,
            "obstacle_braking": braking,
            "obstacle_m": obs_m,
            "obstacle_source": obs_src,
            "sent": (vx, vy, vz, yaw_rate),
        }

    def autopilot_preflight_check(self) -> dict[str, Any]:
        """Read ArduCopter geofence & GCS failsafe parameters without modifying any parameter."""
        param_names = ("FENCE_ENABLE", "FENCE_RADIUS", "FENCE_ALT_MAX", "FS_GCS_ENABLE")
        params: dict[str, float | None] = {n: None for n in param_names}
        if hasattr(self.flight, "read_parameters"):
            try:
                params = self.flight.read_parameters(param_names, timeout_s=1.2)
            except Exception:
                pass

        fence_enable = params.get("FENCE_ENABLE")
        fence_radius = params.get("FENCE_RADIUS")
        fence_alt = params.get("FENCE_ALT_MAX")
        fs_gcs = params.get("FS_GCS_ENABLE")

        if all(v is None for v in params.values()):
            return {
                "status": "unavailable",
                "fence_enable": None,
                "fence_radius_m": None,
                "fence_alt_max_m": None,
                "fs_gcs_enable": None,
                "detail": "Autopilot parameters unavailable (connect SITL or FC to inspect).",
                "recommendations": [
                    "Recommended SITL/field backstops: FENCE_ENABLE=1, FENCE_RADIUS=60, FENCE_ALT_MAX=30, FS_GCS_ENABLE=1",
                ],
            }

        recs: list[str] = []
        if not fence_enable or float(fence_enable) < 1.0:
            recs.append("Enable FENCE_ENABLE=1 (with FENCE_RADIUS and FENCE_ALT_MAX) as an autopilot geofence backstop.")
        if not fs_gcs or float(fs_gcs) < 1.0:
            recs.append("Enable FS_GCS_ENABLE=1 (or 2) so GCS link loss triggers autopilot failsafe.")

        return {
            "status": "ok" if not recs else "warn",
            "fence_enable": None if fence_enable is None else bool(float(fence_enable) >= 1.0),
            "fence_radius_m": None if fence_radius is None else round(float(fence_radius), 1),
            "fence_alt_max_m": None if fence_alt is None else round(float(fence_alt), 1),
            "fs_gcs_enable": None if fs_gcs is None else int(round(float(fs_gcs))),
            "detail": (
                "Autopilot geofence and GCS failsafe active"
                if not recs
                else "; ".join(recs)
            ),
            "recommendations": recs,
        }

    def status(self) -> dict[str, Any]:
        with self._lock:
            telem = None
            try:
                telem = self.flight.telemetry()
            except Exception:
                telem = None
            obs_m, obs_src = (
                resolve_obstacle_distance(telem, self._advisory_depth_m)
                if telem is not None
                else (self._last_obstacle_m, self._last_obstacle_source)
            )
            return {
                "environment_mode": self._environment,
                "active": self._active,
                "loop_hz": round(self._measured_loop_hz if self._active else self._loop_hz, 1),
                "watchdog_active": self._watchdog_active,
                "obstacle_braking": self._obstacle_braking,
                "obstacle_distance_m": None if obs_m is None else round(obs_m, 2),
                "obstacle_source": obs_src,
                "pilot_override": self._pilot_override_triggered,
                "pilot_mode_seen": self._pilot_mode_seen,
                "profile": {
                    "max_vx_m_s": self._profile.max_vx_m_s,
                    "max_vz_m_s": self._profile.max_vz_m_s,
                    "max_yaw_rate_deg_s": self._profile.max_yaw_rate_deg_s,
                    "obstacle_brake_m": self._profile.obstacle_brake_m,
                    "hard_min_bubble_m": self._profile.hard_min_bubble_m,
                    "min_person_standoff_m": self._profile.min_person_standoff_m,
                },
            }
