from __future__ import annotations

import time

from horus.flight.link import DistanceSensor, Pose, Telemetry
from horus.autonomy.flight_controller import (
    MIN_TARGET_DISTANCE_M,
    AutonomyFlightController,
    clamp_person_standoff,
    resolve_obstacle_distance,
    resolve_target_distance_bounds,
)


class _MockFlightLink:
    def __init__(self, *, mode: str = "GUIDED", alt_m: float = 2.0) -> None:
        self.mode = mode
        self.alt_m = alt_m
        self.proximity: tuple[DistanceSensor, ...] = ()
        self.obstacle_distance_m: float | None = None
        self.obstacle_distance_ts: float | None = None
        self.body_cmds: list[tuple[float, float, float, float]] = []
        self.params_read: list[tuple[str, ...]] = []
        self.param_set_called = False
        self.params: dict[str, float | None] = {
            "FENCE_ENABLE": 1.0,
            "FENCE_RADIUS": 60.0,
            "FENCE_ALT_MAX": 30.0,
            "FS_GCS_ENABLE": 1.0,
        }

    def telemetry(self) -> Telemetry:
        now = time.monotonic()
        return Telemetry(
            observed_at="2026-01-01T00:00:00Z",
            received_monotonic=now,
            pose=Pose(0.0, 0.0, self.alt_m),
            mode=self.mode,
            armed=True,
            heading_deg=0.0,
            proximity=self.proximity,
            obstacle_distance_m=self.obstacle_distance_m,
            obstacle_distance_updated_monotonic=self.obstacle_distance_ts,
        )

    def set_velocity_body(self, vx: float, vy: float, vz: float, yaw_rate_deg_s: float = 0.0) -> None:
        self.body_cmds.append((vx, vy, vz, yaw_rate_deg_s))

    def read_parameters(self, names, timeout_s: float = 1.0):
        self.params_read.append(tuple(names))
        return {n: self.params.get(n) for n in names}


def test_indoor_outdoor_profiles_and_clamping() -> None:
    flight = _MockFlightLink(alt_m=2.0)
    ctrl = AutonomyFlightController(flight, environment_mode="indoor")
    ctrl.begin_streaming(require_perception=True)
    now = time.monotonic()
    ctrl.set_command(5.0, -5.0, -3.0, 90.0, perception_ts=now, advisory_depth_m=10.0)
    res = ctrl.tick_once(now=now + 0.05)
    assert res["sent"] == (0.9, -0.8, -0.6, 35.0)

    ctrl.set_environment_mode("outdoor")
    ctrl.set_command(5.0, -5.0, -3.0, 90.0, perception_ts=now + 0.05, advisory_depth_m=10.0)
    res_out = ctrl.tick_once(now=now + 0.1)
    assert res_out["sent"] == (2.2, -1.8, -1.2, 45.0)


def test_altitude_bounds_and_obstacle_brake_and_rangefinder_priority() -> None:
    flight = _MockFlightLink(alt_m=3.6)
    ctrl = AutonomyFlightController(flight, environment_mode="indoor")
    ctrl.begin_streaming(require_perception=True)
    now = time.monotonic()

    # Above indoor max_alt_m (3.5), climbing (vz < 0) clamped to 0
    ctrl.set_command(0.5, 0.0, -0.3, 0.0, perception_ts=now, advisory_depth_m=5.0)
    res_top = ctrl.tick_once(now=now + 0.02)
    assert res_top["sent"][2] == 0.0

    # Below min_alt_m (0.5), descending (vz > 0) clamped to 0
    flight.alt_m = 0.4
    ctrl.set_command(0.5, 0.0, 0.3, 0.0, perception_ts=now + 0.03, advisory_depth_m=5.0)
    res_bot = ctrl.tick_once(now=now + 0.04)
    assert res_bot["sent"][2] == 0.0

    # Rangefinder overrides advisory monocular depth (monocular says 5.0m, rangefinder says 1.0m < 1.2m brake)
    flight.alt_m = 1.5
    flight.obstacle_distance_m = 1.0
    flight.obstacle_distance_ts = now + 0.05
    ctrl.set_command(0.6, 0.0, 0.0, 0.0, perception_ts=now + 0.05, advisory_depth_m=5.0)
    res_rf = ctrl.tick_once(now=now + 0.06)
    assert res_rf["obstacle_source"] == "rangefinder"
    assert res_rf["obstacle_braking"] is True
    assert res_rf["sent"][0] <= 0.0

    # Stale rangefinder falls back to depth_only
    telem = Telemetry(
        observed_at="t",
        received_monotonic=now,
        obstacle_distance_m=0.8,
        obstacle_distance_updated_monotonic=now - 5.0,
    )
    obs, src = resolve_obstacle_distance(telem, 4.2, now=now)
    assert obs == 4.2 and src == "depth_only"


def test_500ms_dead_man_watchdogs_and_pilot_override_yield() -> None:
    events: list[tuple[str, str, dict]] = []
    flight = _MockFlightLink(alt_m=2.0)
    ctrl = AutonomyFlightController(
        flight,
        environment_mode="indoor",
        perception_stale_ms=500.0,
        cmd_stale_ms=500.0,
        event_callback=lambda k, s, d: events.append((k, s, d)),
    )
    ctrl.begin_streaming(require_perception=True)
    t0 = time.monotonic()
    ctrl.set_command(0.5, 0.0, 0.0, 0.0, perception_ts=t0, advisory_depth_m=5.0)

    # Stale perception (> 500 ms) triggers watchdog hover
    res_stale = ctrl.tick_once(now=t0 + 0.6)
    assert res_stale["watchdog_hover"] is True
    assert res_stale["sent"] == (0.0, 0.0, 0.0, 0.0)
    assert any(k == "watchdog_hover" for k, _, _ in events)

    # Pilot mode change out of GUIDED yields immediately and stops sending
    flight.mode = "LOITER"
    res_ovr = ctrl.tick_once(now=t0 + 0.65)
    assert res_ovr["pilot_override"] is True
    assert ctrl.pilot_override_triggered is True
    assert any(k == "pilot_override" for k, _, _ in events)
    count_before = len(flight.body_cmds)
    res_idle = ctrl.tick_once(now=t0 + 0.7)
    assert res_idle["active"] is False
    assert len(flight.body_cmds) == count_before


def test_person_standoff_clamp_and_readonly_autopilot_preflight(monkeypatch) -> None:
    d_in, clamped_in = clamp_person_standoff(0.8, environment="indoor", description="man in red shirt")
    assert d_in == 1.8 and clamped_in is True

    d_out, clamped_out = clamp_person_standoff(1.9, environment="outdoor", base_classes=["person"])
    assert d_out == 2.5 and clamped_out is True

    d_car, clamped_car = clamp_person_standoff(1.2, environment="outdoor", description="red sedan", base_classes=["car"])
    assert d_car == 1.2 and clamped_car is False

    monkeypatch.setenv("HORUS_MIN_PERSON_STANDOFF_OUTDOOR", "3.2")
    d_env, clamped_env = clamp_person_standoff(2.5, environment="outdoor", description="hiker")
    assert d_env == 3.2 and clamped_env is True

    flight = _MockFlightLink()
    ctrl = AutonomyFlightController(flight, environment_mode="outdoor")
    pre = ctrl.autopilot_preflight_check()
    assert pre["status"] == "ok"
    assert pre["fence_enable"] is True
    assert pre["fs_gcs_enable"] == 1
    assert flight.param_set_called is False


def test_obstacle_brake_sends_an_explicit_zero_velocity_packet() -> None:
    now = time.monotonic()
    flight = _MockFlightLink(alt_m=2.0)
    flight.proximity = (DistanceSensor(0, 1.0, 0.05, 4.0, "", now),)
    ctrl = AutonomyFlightController(flight, environment_mode="indoor")
    ctrl.begin_streaming(require_perception=True)
    ctrl.set_command(0.8, 0.0, 0.0, 0.0, perception_ts=now, advisory_depth_m=5.0)

    res = ctrl.tick_once(now=now + 0.05)

    assert res["obstacle_braking"] is True
    # Inside the brake envelope the forward command is explicitly zero, so ArduPilot does not
    # coast until GUID_TIMEOUT.
    assert flight.body_cmds[-1] == (0.0, 0.0, 0.0, 0.0)


def test_controller_coordinates_executor_external_control() -> None:
    class _StubExecutor:
        def __init__(self) -> None:
            self.calls: list[bool] = []

        def set_external_control(self, active: bool) -> None:
            self.calls.append(active)

    flight = _MockFlightLink(alt_m=2.0)
    ex = _StubExecutor()
    ctrl = AutonomyFlightController(flight, executor=ex, environment_mode="indoor")
    ctrl.begin_streaming(require_perception=False)
    assert ex.calls[-1] is True

    ctrl.stop_and_hover()
    assert ex.calls[-1] is False
    # The stop is an explicit zero-velocity packet, not a silent end of streaming.
    assert flight.body_cmds[-1] == (0.0, 0.0, 0.0, 0.0)

    ctrl.begin_streaming(require_perception=False)
    flight.mode = "LOITER"
    ctrl.tick_once(now=time.monotonic())
    assert ex.calls[-1] is False


def test_saturated_tof_ignored_deceleration_envelope_and_360_protection() -> None:
    now = time.monotonic()
    flight = _MockFlightLink(alt_m=2.0)
    # Saturated 4.0m max-range reading must NOT override calibrated monocular depth
    flight.proximity = (
        DistanceSensor(0, 4.0, 0.05, 4.0, "", now),
        DistanceSensor(25, 2.0, 0.05, 4.0, "", now),
    )
    obs, src = resolve_obstacle_distance(flight.telemetry(), 8.5, now=now)
    assert obs == 8.5 and src == "depth_only"

    ctrl = AutonomyFlightController(flight, environment_mode="outdoor", perception_stale_ms=1500.0)
    ctrl.begin_streaming(require_perception=True)

    # Deceleration envelope: between obstacle_brake_m (2.0) and 3.5m, max forward vx scales down smoothly
    flight.proximity = (
        DistanceSensor(0, 2.75, 0.05, 4.0, "", now),
    )
    ctrl.set_command(1.5, 0.0, 0.0, 0.0, perception_ts=now, advisory_depth_m=6.0)
    res_env = ctrl.tick_once(now=now + 0.05)
    assert res_env["obstacle_braking"] is False
    assert 1.05 <= res_env["sent"][0] <= 1.15  # 2.2 * ((2.75 - 2.0) / 1.5) = 1.10

    # Hard bubble (<1.5m outdoor) + side obstacles: pushes back, stops vy, blocks descent
    flight.proximity = (
        DistanceSensor(0, 1.0, 0.05, 4.0, "", now),
        DistanceSensor(2, 1.4, 0.05, 4.0, "", now),
        DistanceSensor(25, 0.4, 0.05, 4.0, "", now),
    )
    ctrl.set_command(1.0, 0.8, 0.5, 0.0, perception_ts=now + 0.05, advisory_depth_m=6.0)
    res_hard = ctrl.tick_once(now=now + 0.1)
    assert res_hard["obstacle_braking"] is True
    assert res_hard["sent"][0] <= -0.25
    assert res_hard["sent"][1] == 0.0
    assert res_hard["sent"][2] <= 0.0

    # Default perception watchdog (1500 ms) tolerates an 850 ms init pause when commands stay fresh
    ctrl_default = AutonomyFlightController(flight, environment_mode="outdoor")
    assert ctrl_default._perception_stale_s == 1.5
    ctrl_default.begin_streaming(require_perception=True)
    fresh = time.monotonic()
    ctrl_default.set_command(0.4, 0.0, 0.0, 0.0, perception_ts=fresh - 0.85, advisory_depth_m=6.0)
    res_wait = ctrl_default.tick_once(now=fresh)
    assert res_wait["watchdog_hover"] is False


def test_minimum_1m_standoff_max_distance_bounds_and_smooth_motion() -> None:
    assert MIN_TARGET_DISTANCE_M == 1.0
    assert clamp_person_standoff(0.4, environment="indoor", description="rock") == (1.0, True)
    assert resolve_target_distance_bounds(
        0.5, max_distance_m=5.0, environment="outdoor", description="person sitting"
    ) == (2.5, 5.0, True)
    assert resolve_target_distance_bounds(
        1.2, max_distance_m=4.5, environment="outdoor", description="car"
    ) == (1.2, 4.5, False)

    now = time.monotonic()
    flight = _MockFlightLink(alt_m=3.0)
    ctrl = AutonomyFlightController(flight, environment_mode="outdoor", smooth_motion=True)
    ctrl.begin_streaming(require_perception=True)
    ctrl.set_command(1.5, 0.0, 0.0, 30.0, perception_ts=now, advisory_depth_m=15.0)
    r1 = ctrl.tick_once(now=now + 0.05)
    # 2.00 m/s^2 * 0.05s = 0.10 m/s increment, not instant jump to 1.5 m/s; yaw 90 deg/s^2 * 0.05s = 4.5
    assert 0.08 <= r1["sent"][0] <= 0.12
    assert 4.0 <= r1["sent"][3] <= 5.0

    # Emergency obstacle braking bypasses smoothing immediately
    flight.proximity = (DistanceSensor(0, 1.8, 0.05, 4.0, "", now + 0.1),)
    r2 = ctrl.tick_once(now=now + 0.10)
    assert r2["obstacle_braking"] is True
    assert r2["sent"][0] <= 0.0
