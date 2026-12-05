from __future__ import annotations

import time
from types import SimpleNamespace

import pytest
from pymavlink import mavutil
from pymavlink.dialects.v20 import ardupilotmega
from pymavlink.dialects.v20 import common as mavlink2

from horus.config import FlightSettings
from horus.flight.link import MavlinkFlightLink


class FakeMav:
    def __init__(self) -> None:
        self.global_origin_messages: list[tuple[int, ...]] = []
        self.command_calls: list[tuple[object, ...]] = []
        self.position_target_calls: list[tuple[object, ...]] = []
        self.param_set_calls: list[tuple[object, ...]] = []

    def set_gps_global_origin_send(self, *fields: int) -> None:
        self.global_origin_messages.append(fields)

    def command_long_send(self, *fields: object) -> None:
        self.command_calls.append(fields)

    def set_position_target_local_ned_send(self, *fields: object) -> None:
        self.position_target_calls.append(fields)

    def param_set_send(self, *fields: object) -> None:
        self.param_set_calls.append(fields)


class FakeConnection:
    target_system = 1
    target_component = 1
    flightmode = "STABILIZE"

    def __init__(self) -> None:
        self.mav = FakeMav()
        self.closed = False

    def wait_heartbeat(self, timeout: float) -> SimpleNamespace:
        return SimpleNamespace(base_mode=0)

    def recv_match(self, blocking: bool, timeout: float) -> None:
        time.sleep(min(timeout, 0.01))
        return None

    def close(self) -> None:
        self.closed = True


@pytest.mark.parametrize(
    ("gps_free_mode", "expected_origin"),
    [
        (True, [(1, -353632620, 1491652370, 584000)]),
        (False, []),
    ],
)
def test_connect_sends_global_origin_only_in_gps_free_mode(
    monkeypatch: pytest.MonkeyPatch,
    gps_free_mode: bool,
    expected_origin: list[tuple[int, ...]],
) -> None:
    connection = FakeConnection()
    monkeypatch.setattr(
        mavutil,
        "mavlink_connection",
        lambda *args, **kwargs: connection,
    )
    settings = FlightSettings(
        gps_free_mode=gps_free_mode,
        global_origin_latitude_deg=-35.363262,
        global_origin_longitude_deg=149.165237,
        global_origin_altitude_m=584.0,
    )
    link = MavlinkFlightLink(settings)
    try:
        link.connect()
        assert connection.mav.global_origin_messages == expected_origin
        assert link.telemetry().pose is None
    finally:
        link.close()


@pytest.mark.parametrize(
    "origin",
    [
        (91.0, 149.165237, 584.0),
        (-35.363262, 181.0, 584.0),
        (-35.363262, 149.165237, float("inf")),
        (-35.363262, 149.165237, 2_147_484.0),
    ],
)
def test_invalid_gps_free_origin_is_rejected_before_connecting(
    monkeypatch: pytest.MonkeyPatch,
    origin: tuple[float, float, float],
) -> None:
    monkeypatch.setattr(
        mavutil,
        "mavlink_connection",
        lambda *args, **kwargs: pytest.fail("invalid origin opened a MAVLink connection"),
    )
    settings = FlightSettings(
        gps_free_mode=True,
        global_origin_latitude_deg=origin[0],
        global_origin_longitude_deg=origin[1],
        global_origin_altitude_m=origin[2],
    )
    with pytest.raises(ValueError):
        MavlinkFlightLink(settings).connect()


def test_guided_velocity_setpoint_is_a_velocity_only_local_ned_target() -> None:
    # A descent must reach the autopilot as a velocity-only LOCAL_NED target with vz positive
    # (down). ArduPilot ignores position/accel/yaw fields flagged in type_mask and drops the
    # whole message outside GUIDED, so the frame and mask have to be exact.
    import math

    connection = FakeConnection()
    link = MavlinkFlightLink(FlightSettings(), connection=connection)

    link.set_velocity_ned(0.0, 0.0, 0.15)
    link.set_velocity_ned(1.0, -2.0, -0.5, yaw_deg=30.0)

    first, second = connection.mav.position_target_calls
    assert first[3] == mavutil.mavlink.MAV_FRAME_LOCAL_NED
    assert first[4] == (1 | 2 | 4 | 64 | 128 | 256 | 1024 | 2048)  # ignore pos/accel/yaw only
    assert first[5:8] == (0.0, 0.0, 0.0)  # position ignored
    assert first[8:11] == (0.0, 0.0, 0.15)  # vx, vy, vz: positive vz is descent
    assert second[3] == mavutil.mavlink.MAV_FRAME_LOCAL_NED
    assert second[4] == (1 | 2 | 4 | 64 | 128 | 256 | 2048)  # yaw is used now
    assert second[8:11] == (1.0, -2.0, -0.5)
    assert second[14] == pytest.approx(math.radians(30.0))
    assert second[15] == 0.0


def test_control_messages_are_requested_fast_enough_for_low_real_time_factors() -> None:
    # SET_MESSAGE_INTERVAL is autopilot time: at RTF ~0.18 a 5 Hz request delivers a pose sample
    # only every ~1.1 s of wall time, past the executor's 1.5 s wall staleness guard once jitter
    # adds up. Pose and attitude are requested at 40 Hz so the wall gap stays ~0.14 s at RTF 0.18
    # and ~0.25 s at RTF 0.1; the clock and global position stay at 20 Hz.
    connection = FakeConnection()
    command_calls: list[tuple[object, ...]] = []
    connection.mav.command_long_send = lambda *fields: command_calls.append(fields)
    link = MavlinkFlightLink(FlightSettings(), connection=connection)

    link._request_telemetry()

    intervals = {
        call[4]: call[5]
        for call in command_calls
        if call[2] == mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL
    }
    assert intervals[mavutil.mavlink.MAVLINK_MSG_ID_SYSTEM_TIME] == 50_000
    assert intervals[mavutil.mavlink.MAVLINK_MSG_ID_EKF_STATUS_REPORT] == 200_000
    assert intervals[mavutil.mavlink.MAVLINK_MSG_ID_ATTITUDE] == 25_000
    assert intervals[mavutil.mavlink.MAVLINK_MSG_ID_LOCAL_POSITION_NED] == 25_000
    assert intervals[mavutil.mavlink.MAVLINK_MSG_ID_GLOBAL_POSITION_INT] == 50_000
    assert intervals[mavutil.mavlink.MAVLINK_MSG_ID_STATUSTEXT] == 200_000
    # The gimbal is HORUS's own link now; the autopilot is never asked for mount reports.
    assert mavutil.mavlink.MAVLINK_MSG_ID_MOUNT_STATUS not in intervals
    assert mavlink2.MAVLINK_MSG_ID_GIMBAL_DEVICE_ATTITUDE_STATUS not in intervals


def test_gimbal_status_is_requested_at_40_hz_only_when_a_gimbal_is_active() -> None:
    connection = FakeConnection()
    command_calls: list[tuple[object, ...]] = []
    connection.mav.command_long_send = lambda *fields: command_calls.append(fields)
    link = MavlinkFlightLink(FlightSettings(), connection=connection, gimbal_active=True)

    link._request_telemetry()

    intervals = {
        call[4]: call[5]
        for call in command_calls
        if call[2] == mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL
    }
    assert intervals[mavlink2.MAVLINK_MSG_ID_GIMBAL_DEVICE_ATTITUDE_STATUS] == 25_000


def test_connect_applies_tuning_and_requests_40_hz_pose_streams(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connection = FakeConnection()
    monkeypatch.setattr(mavutil, "mavlink_connection", lambda *args, **kwargs: connection)
    link = MavlinkFlightLink(FlightSettings())
    link.connect()
    try:
        sent = {
            call[2].decode("ascii"): (call[3], call[4])
            for call in connection.mav.param_set_calls
        }
        intervals = {
            call[4]: call[5]
            for call in connection.mav.command_calls
            if call[2] == mavutil.mavlink.MAV_CMD_SET_MESSAGE_INTERVAL
        }
    finally:
        link.close()

    assert sent == {
        "WP_JERK": (7.0, mavutil.mavlink.MAV_PARAM_TYPE_REAL32),
        "PSC_NE_JERK": (20.0, mavutil.mavlink.MAV_PARAM_TYPE_REAL32),
        "PSC_D_JERK": (20.0, mavutil.mavlink.MAV_PARAM_TYPE_REAL32),
        "WP_ACC": (3.5, mavutil.mavlink.MAV_PARAM_TYPE_REAL32),
        "WP_ACC_Z": (3.0, mavutil.mavlink.MAV_PARAM_TYPE_REAL32),
        "WP_YAW_BEHAVIOR": (0.0, mavutil.mavlink.MAV_PARAM_TYPE_REAL32),
        "GUID_TIMEOUT": (0.8, mavutil.mavlink.MAV_PARAM_TYPE_REAL32),
    }
    assert intervals[mavutil.mavlink.MAVLINK_MSG_ID_ATTITUDE] == 25_000
    assert intervals[mavutil.mavlink.MAVLINK_MSG_ID_LOCAL_POSITION_NED] == 25_000


def test_mock_connection_without_param_set_still_connects(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _NoParamMav:
        def __init__(self) -> None:
            self.command_calls: list[tuple[object, ...]] = []

        def set_gps_global_origin_send(self, *fields: int) -> None:
            pass

        def command_long_send(self, *fields: object) -> None:
            self.command_calls.append(fields)

    connection = FakeConnection()
    connection.mav = _NoParamMav()
    monkeypatch.setattr(mavutil, "mavlink_connection", lambda *args, **kwargs: connection)
    link = MavlinkFlightLink(FlightSettings())
    link.connect()
    try:
        assert link.telemetry().pose is None
        assert connection.mav.command_calls
    finally:
        link.close()


def test_body_velocity_setpoint_is_pure_velocity_plus_yaw_rate() -> None:
    import math

    connection = FakeConnection()
    link = MavlinkFlightLink(FlightSettings(), connection=connection)

    link.set_velocity_body(1.0, -0.5, 0.25, yaw_rate_deg_s=20.0)

    (call,) = connection.mav.position_target_calls
    assert call[3] == mavutil.mavlink.MAV_FRAME_BODY_OFFSET_NED
    assert call[4] == 1479  # 0x05C7: ignore position, acceleration and absolute yaw
    assert call[5:8] == (0.0, 0.0, 0.0)  # position ignored
    assert call[8:11] == (1.0, -0.5, 0.25)  # vx forward, vy right, vz down
    assert call[11:14] == (0.0, 0.0, 0.0)  # acceleration ignored
    assert call[14] == 0.0  # absolute yaw ignored
    assert call[15] == pytest.approx(math.radians(20.0))  # yaw rate used


def test_system_time_exposes_sitl_boot_clock():
    link = MavlinkFlightLink(FlightSettings(), connection=FakeConnection())

    link._consume(
        SimpleNamespace(get_type=lambda: "SYSTEM_TIME", time_boot_ms=12345)
    )

    assert link.telemetry().time_boot_ms == 12345
    assert link.telemetry().as_dict()["time_boot_ms"] == 12345


@pytest.mark.parametrize(
    ("flags", "expected"),
    [
        (ardupilotmega.EKF_POS_VERT_ABS, False),
        (ardupilotmega.EKF_POS_HORIZ_ABS, True),
        (ardupilotmega.EKF_PRED_POS_HORIZ_ABS, True),
        (ardupilotmega.EKF_PRED_POS_HORIZ_REL, True),
    ],
)
def test_ekf_position_readiness(flags, expected):
    link = MavlinkFlightLink(FlightSettings(), connection=FakeConnection())
    link._consume(SimpleNamespace(get_type=lambda: "EKF_STATUS_REPORT", flags=flags))
    assert link.telemetry().as_dict()["ekf_position_ok"] is expected


def test_prearm_readiness_and_independent_sample_ages(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    link = MavlinkFlightLink(FlightSettings(), connection=FakeConnection())
    initial = link.telemetry().as_dict()
    assert initial["ekf_position_ok"] is initial["prearm_ok"] is None
    assert initial["ekf_position_age_s"] is initial["prearm_age_s"] is None

    bit = ardupilotmega.MAV_SYS_STATUS_PREARM_CHECK
    status = SimpleNamespace(
        get_type=lambda: "SYS_STATUS", battery_remaining=93, voltage_battery=12_000,
        onboard_control_sensors_present=0, onboard_control_sensors_health=bit,
    )
    link._consume(status)
    assert link.telemetry().prearm_ok is None
    status.onboard_control_sensors_present = bit
    status.onboard_control_sensors_health = 0
    link._consume(status)
    link._consume(SimpleNamespace(get_type=lambda: "STATUSTEXT", text=b"Arm: Need Position Estimate\x00"))
    assert link.telemetry().prearm_ok is False

    clock[0] += 1.0
    link._consume(SimpleNamespace(get_type=lambda: "EKF_STATUS_REPORT", flags=0))
    assert link.telemetry().as_dict()["prearm_age_s"] == 1.0
    status.onboard_control_sensors_health = bit
    clock[0] += 2.0
    link._consume(status)
    snapshot = link.telemetry().as_dict()
    assert snapshot["prearm_ok"] is True
    assert snapshot["prearm_age_s"] == 0.0
    assert snapshot["ekf_position_age_s"] == 2.0
    assert snapshot["statustext"] == ["Arm: Need Position Estimate"]
    assert snapshot["statustext_age_s"] == [3.0]
    assert snapshot["battery_remaining_pct"] == 93


def test_downward_rangefinder_is_exposed_as_ground_distance():
    link = MavlinkFlightLink(FlightSettings(), connection=FakeConnection())

    link._consume(
        SimpleNamespace(
            get_type=lambda: "DISTANCE_SENSOR",
            current_distance=615,
            min_distance=10,
            max_distance=4000,
            orientation=25,
        )
    )

    telemetry = link.telemetry()

    # Orientation 25 is the downward rangefinder, not a horizontal proximity sector.
    assert telemetry.proximity == ()
    assert telemetry.ground_distance is not None
    assert telemetry.ground_distance.distance_m == pytest.approx(6.15)
    assert telemetry.ground_distance.orientation == 25
    assert telemetry.as_dict()["ground_distance"]["distance_m"] == pytest.approx(6.15)


def test_heading_and_range_ages_are_not_refreshed_by_other_telemetry(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    link = MavlinkFlightLink(FlightSettings(), connection=FakeConnection())
    link._consume(SimpleNamespace(get_type=lambda: "ATTITUDE", roll=0.0, pitch=0.0, yaw=0.5))
    link._consume(
        SimpleNamespace(
            get_type=lambda: "DISTANCE_SENSOR",
            current_distance=250,
            min_distance=10,
            max_distance=600,
            orientation=0,
        )
    )

    # The heading source and range bridge stall while the autopilot keeps streaming other data.
    clock[0] = 105.0
    link._consume(SimpleNamespace(get_type=lambda: "SYSTEM_TIME", time_boot_ms=5000))
    telemetry = link.telemetry()

    assert telemetry.received_monotonic == 105.0
    assert telemetry.heading_updated_monotonic == 100.0
    assert telemetry.proximity[0].updated_monotonic == 100.0

    clock[0] = 106.0
    link._consume(SimpleNamespace(get_type=lambda: "ATTITUDE", roll=0.0, pitch=0.0, yaw=0.6))
    assert link.telemetry().heading_updated_monotonic == 106.0


def test_attitude_roll_pitch_and_gimbal_samples_carry_their_own_freshness(monkeypatch):
    import math

    from horus.gimbal import GimbalAttitude
    from horus.perception.factory import camera_pose_from_telemetry

    clock = [100.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])
    link = MavlinkFlightLink(FlightSettings(), connection=FakeConnection())
    link._consume(SimpleNamespace(get_type=lambda: "ATTITUDE", roll=math.radians(4.0), pitch=math.radians(-2.0), yaw=0.0))
    gimbal = GimbalAttitude(-45.0, 1.5, 0.0, "2026-09-24T00:00:00+00:00", 100.0)
    link._consume(SimpleNamespace(get_type=lambda: "SYSTEM_TIME", time_boot_ms=42_000))
    # GPS keeps refreshing heading while ATTITUDE and gimbal status stop arriving.
    clock[0] = 103.0
    link._consume(
        SimpleNamespace(
            get_type=lambda: "GLOBAL_POSITION_INT", vx=0, vy=0, vz=0, hdg=9000,
            lat=-353632620, lon=1491652370, relative_alt=5000,
        )
    )
    telemetry = link.telemetry()
    assert telemetry.vehicle_roll_deg == pytest.approx(4.0)
    assert telemetry.vehicle_pitch_deg == pytest.approx(-2.0)
    assert telemetry.as_dict()["attitude_age_s"] == pytest.approx(3.0)

    pose = camera_pose_from_telemetry(telemetry, gimbal)
    assert pose["heading_age_s"] == 0.0
    assert pose["attitude_age_s"] == pytest.approx(3.0)
    assert pose["gimbal_age_s"] == pytest.approx(3.0)
    assert pose["gimbal_roll_deg"] == pytest.approx(1.5)
    assert (pose["vehicle_roll_deg"], pose["gimbal_pitch_deg"]) == (pytest.approx(4.0), -45.0)
    # The autopilot clock sample keeps its own age, so a frame's autopilot time can be estimated.
    assert (pose["time_boot_ms"], pose["time_boot_age_s"]) == (42_000, pytest.approx(3.0))
    # Without a gimbal the pose carries no gimbal group.
    assert "gimbal_pitch_deg" not in camera_pose_from_telemetry(telemetry, None)


def test_velocity_comes_from_the_message_that_supplies_the_pose():
    link = MavlinkFlightLink(FlightSettings(), connection=FakeConnection())

    def global_position(vx_cm_s: int) -> SimpleNamespace:
        return SimpleNamespace(
            get_type=lambda: "GLOBAL_POSITION_INT", vx=vx_cm_s, vy=-50, vz=20, hdg=0,
            lat=-353632620, lon=1491652370, relative_alt=2000,
        )

    # Without LOCAL_POSITION_NED the GLOBAL_POSITION_INT fallback supplies pose and velocity.
    link._consume(global_position(150))
    assert link.telemetry().velocity.as_dict() == {"north_m_s": 1.5, "east_m_s": -0.5, "down_m_s": 0.2}

    # Once local NED arrives it alone feeds pose and velocity.
    link._consume(SimpleNamespace(
        get_type=lambda: "LOCAL_POSITION_NED", x=1.0, y=2.0, z=-3.0, vx=0.25, vy=0.5, vz=-0.125))
    link._consume(global_position(900))
    telemetry = link.telemetry()
    assert telemetry.pose.as_dict() == {"north_m": 1.0, "east_m": 2.0, "up_m": 3.0}
    assert telemetry.velocity.as_dict() == {"north_m_s": 0.25, "east_m_s": 0.5, "down_m_s": -0.125}


def test_global_position_without_a_fix_is_neither_pose_nor_origin():
    link = MavlinkFlightLink(FlightSettings(), connection=FakeConnection())

    def global_position(lat: int, lon: int, relative_alt: int) -> SimpleNamespace:
        return SimpleNamespace(
            get_type=lambda: "GLOBAL_POSITION_INT", vx=0, vy=0, vz=0, hdg=0,
            lat=lat, lon=lon, relative_alt=relative_alt,
        )

    # Before its EKF has a position ArduPilot reports lat = lon = 0: no pose yet.
    link._consume(global_position(0, 0, 0))
    assert link.telemetry().pose is None
    # The first real fix becomes the origin, so the pose starts at (0, 0), not 4000 km away.
    link._consume(global_position(-353632620, 1491652370, 100))
    assert link.telemetry().pose.as_dict() == {"north_m": 0.0, "east_m": 0.0, "up_m": 0.1}
    link._consume(global_position(-353631720, 1491652370, 100))
    assert link.telemetry().pose.north_m == pytest.approx(10.0, abs=0.05)
