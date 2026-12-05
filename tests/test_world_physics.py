from __future__ import annotations

import json
import math
from pathlib import Path
import socket
import struct
import threading

import numpy as np
import pytest

from horus.world.physics import (
    MAGIC_16,
    MAGIC_32,
    Airframe,
    MuJoCoQuadWorld,
    SpectatorPose,
    SpectatorView,
    decode_servo_frame,
    encode_sitl_state,
)
from horus.world.scenes import build_scene_bundle
from horus.world.sensors import rangefinders_to_distance_readings


def test_spectator_camera_pose_and_heading(tmp_path: Path) -> None:
    world = MuJoCoQuadWorld(build_scene_bundle("indoor_sar", tmp_path / "assets"))
    world.set_pose([2.0, 3.0, 1.0])
    camera_id = world._spectator_cam_id
    cases = [
        (SpectatorView("follow"), 0.0, [-2.6, -3.0, 1.8], math.degrees(math.atan2(2.6, 3.0))),
        (SpectatorView("overhead"), 0.0, [0.0, -0.5, 10.0], 0.0),
        (SpectatorView("orbit"), 0.0, [4.2, 0.0, 2.4], 270.0),
        (SpectatorView("orbit"), 2 * math.pi, [0.0, 4.2, 2.4], 180.0),
        (SpectatorView("free", free_pose=SpectatorPose(90.0, 30.0, 6.0)),
         0.0, [3 * math.sqrt(3), 0.0, 3.0], 270.0),
    ]
    for view, sim_time, offset, heading in cases:
        world.data.time = sim_time
        _, pose = world.render_spectator_camera(None, view)
        np.testing.assert_allclose(world.data.cam_xpos[camera_id], offset + np.array([2, 3, 1]), atol=1e-9)
        axes = world.data.cam_xmat[camera_id].reshape(3, 3)
        np.testing.assert_allclose(-axes[:, 2], -np.array(offset) / np.linalg.norm(offset), atol=1e-9)
        assert math.isclose(pose.heading_deg, heading, abs_tol=1e-9)

    world.set_pose([-2.0, 5.0, 2.0])
    world.render_spectator_camera(None, cases[-1][0])
    np.testing.assert_allclose(world.data.cam_xpos[camera_id], [3 * math.sqrt(3) - 2, 5, 5], atol=1e-9)


def test_gimbal_advances_continuously_on_camera_pose(tmp_path: Path) -> None:
    import time as _time

    world = MuJoCoQuadWorld(build_scene_bundle("indoor_sar", tmp_path / "assets"))
    world.set_gimbal(-15.0, 0.0)
    world.set_gimbal_target(-15.0, 30.0)
    world.advance_gimbal(0.1)
    _p, yaw_after_step = world.gimbal_angles()
    assert 0.0 < yaw_after_step <= 12.0

    # Simulate time passing until the next rendered camera pose: applying the
    # camera pose must advance the servo by the elapsed interval, not reuse
    # the stale angle from the last sensor tick.
    world._gimbal_last_advance_ts = _time.monotonic() - 0.1
    world._apply_camera_poses()
    _p2, yaw_after_apply = world.gimbal_angles()
    assert yaw_after_step < yaw_after_apply <= 30.0


def test_gimbal_servo_ramps_velocity_and_brakes_without_overshoot(tmp_path: Path) -> None:
    """A real gimbal servo accelerates from rest and brakes into its target; it never jumps
    its velocity or steps instantly to a new focus-frame setpoint."""
    world = MuJoCoQuadWorld(build_scene_bundle("indoor_sar", tmp_path / "assets"))
    world.set_gimbal(-15.0, 0.0)
    world.set_gimbal_target(-15.0, 30.0)
    yaws: list[float] = []
    for _ in range(200):
        world.advance_gimbal(0.05)
        yaws.append(world.gimbal_angles()[1])
        if yaws[-1] >= 29.99:
            break
    # First 0.05 s step: velocity ramps from rest (240 deg/s^2), well under the 45 deg/s slew cap.
    assert 0.0 < yaws[0] < 45.0 * 0.05
    # Monotonic approach, settling exactly on the target with no overshoot past it.
    assert all(b >= a for a, b in zip(yaws, yaws[1:]))
    assert yaws[-1] == pytest.approx(30.0, abs=0.05)


def test_servo_frame_decode_and_sitl_state_encode(tmp_path: Path) -> None:
    pwms16 = [1500] * 16
    pkt16 = struct.pack("<HHI16H", MAGIC_16, 800, 42, *pwms16)
    decoded16 = decode_servo_frame(pkt16)
    assert decoded16 is not None
    assert decoded16.frame_rate == 800 and decoded16.frame_count == 42 and len(decoded16.pwm) == 16

    pwms32 = [1200] * 32
    pkt32 = struct.pack("<HHI32H", MAGIC_32, 400, 99, *pwms32)
    decoded32 = decode_servo_frame(pkt32)
    assert decoded32 is not None and len(decoded32.pwm) == 32

    assert decode_servo_frame(b"bad") is None

    bundle = build_scene_bundle("indoor_sar", tmp_path / "assets")
    world = MuJoCoQuadWorld(bundle)
    raw = encode_sitl_state(world.last_state)
    assert raw.startswith(b"\n{") and raw.endswith(b"}\n")
    parsed = json.loads(raw.decode("utf-8").strip())
    assert set(parsed) == {"timestamp", "imu", "position", "velocity", "attitude"}


def test_airframe_hover_throttle_and_mujoco_takeoff_and_collision(tmp_path: Path) -> None:
    airframe = Airframe()
    hover = airframe.hover_throttle()
    assert 0.25 < hover < 0.65
    total_hover_n = 4.0 * airframe.thrust(hover * airframe.max_rpm, 0.0)
    assert abs(total_hover_n - airframe.mass_kg * 9.80665) < 0.05

    bundle = build_scene_bundle("indoor_sar", tmp_path / "assets")
    world = MuJoCoQuadWorld(bundle)

    # Resting on the floor pad: downward rangefinder should read ~0.05..0.15 m and north wall ~11 m? No, <=4 m cap.
    rf_rest = world.read_rangefinders_m()
    assert 0.05 <= rf_rest["range_down"] <= 0.20

    # Climb with above-hover throttle for 0.6 s.
    climb = min(1.0, hover + 0.18)
    for _ in range(480):
        state = world.step_throttles((climb, climb, climb, climb), 0.00125)
    assert -state.pos_ned[2] > 0.35  # altitude climbed above start

    # Rangefinders must return 7 valid MAVLink DISTANCE_SENSOR readings (cm).
    readings = rangefinders_to_distance_readings(world.read_rangefinders_m(), 1000)
    assert len(readings) == 7
    assert {r.orientation for r in readings} == {0, 1, 3, 4, 5, 7, 25}

    # Place quad just south of the west partition wall (y=4.0, x=-3.5) with initial northward velocity
    # and confirm MuJoCo contact physics stops it before the wall face (y=3.85).
    world.set_pose([-3.5, 3.60, 1.0])
    world.set_linear_velocity([0.0, 2.5, 0.0])
    for _ in range(400):
        world.step_throttles((hover, hover, hover, hover), 0.00125)
    assert world.data.xpos[world._quad_body_id][1] < 3.85
    assert world.read_rangefinders_m()["range_front"] < 0.6


def test_gimbal_setpoint_updates_nadir_camera_orientation(tmp_path: Path) -> None:
    bundle = build_scene_bundle("indoor_sar", tmp_path / "assets")
    world = MuJoCoQuadWorld(bundle)
    world.set_gimbal(-90.0, 0.0)
    world._apply_camera_poses()
    cam_mat = world.data.cam_xmat[world._drone_cam_id].reshape(3, 3)
    # MuJoCo camera looks along -Z axis of cam_xmat; at pitch=-90 deg, -cam_z should point straight down (0,0,-1).
    look_dir = -cam_mat[:, 2]
    assert look_dir[2] < -0.99
    assert math.hypot(look_dir[0], look_dir[1]) < 0.05


def test_udp_lockstep_roundtrip(tmp_path: Path) -> None:
    bundle = build_scene_bundle("indoor_sar", tmp_path / "assets")
    world = MuJoCoQuadWorld(bundle)
    pkt = struct.pack("<HHI16H", MAGIC_16, 800, 1, *([1000] * 16))
    count, reply = world.handle_servo_packet(pkt)
    assert count == 1 and reply is not None
    parsed = json.loads(reply.decode("utf-8").strip())
    assert parsed["timestamp"] > 0.0

    # Duplicate frame_count returns cached reply without advancing simulation time.
    count2, reply2 = world.handle_servo_packet(pkt, last_count=count, last_reply=reply)
    assert count2 == 1 and reply2 == reply
