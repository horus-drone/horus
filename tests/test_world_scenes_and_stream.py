from __future__ import annotations

import json
from pathlib import Path

import mujoco
import pytest

from horus.config import PerceptionSettings
from horus.maps import TiledMap
from horus.maps.tiles import write_tile_directory
from horus.perception import CameraConfig, OpenCVCameraReader
from horus.perception.gta_stream import parse_frame_stream_uri
from horus.world.camera_server import MAX_SPECTATOR_VIEWS, WorldCameraServer
from horus.world.physics import MuJoCoQuadWorld, SpectatorPose, SpectatorView
from horus.world.scenes import SCENE_NAMES, build_scene_bundle
from horus.world.sitl import SitlProcess, compose_sitl_parms, sitl_serial_args


def test_all_built_in_3d_scenes_compile_and_build_maps(tmp_path: Path) -> None:
    for name in SCENE_NAMES:
        bundle = build_scene_bundle(name, tmp_path / name / "assets", seed=7)
        model = mujoco.MjModel.from_xml_string(bundle.xml)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        assert model.nsensor == 7
        assert (tmp_path / name / "assets" / "apriltag_id0.png").is_file()
        assert any((tmp_path / name / "assets").glob("sky_*.png"))

        map_dir = tmp_path / name / "map"
        write_tile_directory(bundle.map_data, map_dir, "builtin_3d")
        tiled = TiledMap("builtin_3d", map_dir)
        matches = tiled.searchable.find_places("Home", limit=2)
        assert matches


def test_sim_uri_streams_frames_through_opencvcambereader_and_spectator_http(tmp_path: Path) -> None:
    assert parse_frame_stream_uri("sim://127.0.0.1:5610") == ("127.0.0.1", 5610)
    assert parse_frame_stream_uri("gta://127.0.0.1") == ("127.0.0.1", 5610)

    import socket
    import threading
    import numpy as np
    from horus.executor.precision_landing import AprilTag36h11Detector
    from horus.perception.gta_stream import GtaFrameStream

    bundle = build_scene_bundle("indoor_sar", tmp_path / "assets")
    world = MuJoCoQuadWorld(bundle)
    # Hover 1.5 m directly above the AprilTag pad with nadir camera (-90 deg) and verify detection.
    world.set_pose([0.0, -0.08, 1.5])
    world.set_gimbal(-90.0, 0.0)
    world._apply_camera_poses()

    server = WorldCameraServer(world, camera_port=0, spectator_port=None)
    try:
        bgr = server.render_drone_bgr()
        assert bgr.shape == (480, 640, 3)
        if server._render_error is None:
            tag = AprilTag36h11Detector().detect(bgr)
            assert tag is not None
            assert abs(tag.center_x - 320.0) < 40.0
            assert abs(tag.center_y - 240.0) < 40.0

        jpeg = server.render_spectator_jpeg(preset="overhead", show_tof=True)
        assert jpeg.startswith(b"\xff\xd8\xff")

        # Exercise the exact HGTA pull-TCP wire protocol over socketpair.
        srv_sock, cli_sock = socket.socketpair()
        srv_thread = threading.Thread(target=server._serve_client, args=(srv_sock,), daemon=True)
        srv_thread.start()
        try:
            stream = GtaFrameStream.__new__(GtaFrameStream)
            stream.last_header = None
            stream.inactive_skipped = 0
            stream._timeout_s = 2.0
            stream._require_active = True
            stream._allow_legacy_header = False
            stream._socket = cli_sock
            ok, frame = stream.read()
            assert ok and frame.shape == (480, 640, 3)
            assert stream.last_header is not None and stream.last_header.camera_active
        finally:
            server._stop.set()
            cli_sock.close()
            srv_thread.join(timeout=2.0)
    finally:
        server.close()


def test_sitl_process_composes_parms_and_direct_command(tmp_path: Path) -> None:
    fake_bin = tmp_path / "arducopter"
    fake_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    parm_path = compose_sitl_parms("indoor_sar", tmp_path / "sitl-overrides.parm")
    text = parm_path.read_text(encoding="utf-8")
    assert "PRX1_TYPE 2" in text
    assert "RTL_ALT_M 2" in text
    assert "SIM_RATE_HZ 800" in text
    assert "WP_JERK 7.0" in text
    assert "PSC_NE_JERK 20.0" in text
    assert "WP_ACC 3.5" in text
    assert "WP_YAW_BEHAVIOR 0" in text
    assert "GUID_TIMEOUT 0.8" in text

    proc = SitlProcess(
        tmp_path / "run",
        scene="urban_plaza",
        sitl_binary=fake_bin,
        mavlink_port=15760,
        range_port=15763,
        json_port_out=19002,
        json_port_in=19003,
    )
    argv, cwd = proc.build_command()
    assert argv[0] == str(fake_bin)
    assert "--model" in argv and "JSON:127.0.0.1" in argv
    assert "--sim-port-out" in argv and "19002" in argv
    assert "--sim-port-in" in argv and "19003" in argv
    serial = argv[argv.index("--serial0"):]
    assert serial == sitl_serial_args(15760, 15763)
    assert cwd == tmp_path / "run" / "sitl"
    assert (cwd / "copter-default.parm").is_file()


def test_sitl_serial_args_keep_the_drone_board_off_serial0() -> None:
    # Cygwin SITL (Windows) calls exit(0) when a TCP client on SERIAL0 disconnects (#53), so
    # SERIAL0 is switched off and the Drone board connects to SERIAL1; SERIAL2 is the range bridge.
    assert sitl_serial_args(15760, 15763) == [
        "--serial0", "none:serial0",
        "--serial1", "tcp:15760:wait",
        "--serial2", "tcp:15763",
    ]


def test_world_camera_server_updates_live_mjpeg_view_in_place(tmp_path: Path) -> None:
    import io

    bundle = build_scene_bundle("indoor_sar", tmp_path / "assets")
    world = MuJoCoQuadWorld(bundle)
    server = WorldCameraServer(world, camera_port=0, spectator_port=0)
    try:
        server.start()
        assert server._http_server is not None
        handler_cls = server._http_server.RequestHandlerClass

        class _FakeSock:
            def __init__(self, req_bytes: bytes, on_frame=None) -> None:
                self._rfile = io.BytesIO(req_bytes)
                self._wfile = io.BytesIO()
                self._on_frame = on_frame
                self._frames = []

            def makefile(self, mode: str, *args, **kwargs):
                return self._rfile if "r" in mode else self._wfile

            def settimeout(self, _timeout: float) -> None:
                pass

            def sendall(self, data: bytes) -> None:
                if data.startswith(b"--horusframe"):
                    if len(self._frames) == 2:
                        raise BrokenPipeError
                    self._frames.append(data)
                    if len(self._frames) == 1 and self._on_frame:
                        self._on_frame()
                self._wfile.write(data)

        def request(wire: bytes, on_frame=None):
            sock = _FakeSock(wire, on_frame)
            handler_cls(sock, ("127.0.0.1", 12345), server._http_server)
            return sock._wfile.getvalue(), sock._frames

        def post_view(view: str, body: bytes) -> bytes:
            reply, _ = request(
                f"POST /view?view={view} HTTP/1.1\r\nContent-Length: {len(body)}\r\n\r\n".encode() + body
            )
            return reply

        def request_stream(view: str, on_frame=None):
            return request(f"GET /stream.mjpg?view={view}&preset=overhead HTTP/1.1\r\n\r\n".encode(), on_frame)

        def update_view():
            reply = post_view("viewer-a", b'{"preset":"free","azimuth_deg":450,"elevation_deg":120,"distance_m":0}')
            assert b" 200 " in reply.split(b"\r\n", 1)[0]
            assert json.loads(reply.split(b"\r\n\r\n", 1)[1]) == {"heading_deg": 270.0}

        def pose(part: bytes):
            assert part.split(b"\r\n\r\n", 1)[1].startswith(b"\xff\xd8\xff")
            header = next(line for line in part.split(b"\r\n") if line.startswith(b"X-Horus-Meta: "))
            return json.loads(header.split(b": ", 1)[1])["spectator"]

        assert b" 400 " in post_view("bad%20id", b"{}")
        assert b" 400 " in post_view("viewer-a", b'{"preset":"free","azimuth_deg":NaN}')
        assert b" 400 " in post_view("viewer-a", b"[]")
        out, frames = request_stream("viewer-a", update_view)
        assert b"multipart/x-mixed-replace; boundary=horusframe" in out
        assert len(frames) == 2
        assert pose(frames[0])["heading_deg"] == 0
        assert pose(frames[1]) == pytest.approx(
            {"azimuth_deg": 90, "elevation_deg": 89, "distance_m": 1.5, "heading_deg": 270}
        )
        _, other_frames = request_stream("viewer-b")
        assert all(pose(part)["heading_deg"] == 0 for part in other_frames)
    finally:
        server.close()


def test_spectator_view_store_clamps_and_evicts_least_recently_used(tmp_path: Path) -> None:
    server = WorldCameraServer(MuJoCoQuadWorld(build_scene_bundle("indoor_sar", tmp_path / "assets")))
    fallback = SpectatorView()
    payload = {"preset": "free", "azimuth_deg": -10, "elevation_deg": -1, "distance_m": 99, "show_tof": False}
    try:
        for index in range(MAX_SPECTATOR_VIEWS):
            server.update_spectator_view(f"viewer-{index}", payload)
        with pytest.raises(ValueError):
            server.update_spectator_view("a" * 65, payload)
        with pytest.raises(ValueError):
            server.update_spectator_view("invalid-number", {**payload, "distance_m": True})
        expected = SpectatorView("free", False, SpectatorPose(350, 5, 40))
        assert server._get_spectator_view("viewer-0", fallback) == expected
        server.update_spectator_view("new-viewer", {"preset": "orbit"})
        assert len(server._views) == MAX_SPECTATOR_VIEWS
        assert server._get_spectator_view("viewer-1", fallback) == fallback
        assert server._get_spectator_view("viewer-0", fallback) == expected
        assert server._get_spectator_view("new-viewer", fallback).preset == "orbit"
    finally:
        server.close()
