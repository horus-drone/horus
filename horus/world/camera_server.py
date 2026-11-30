"""Pull-TCP drone camera server (sim:// / HGTA protocol) + 3D spectator JPEG endpoint."""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import math
import os
import re
import socket
import sys
import threading
import time
from typing import Any
from urllib.parse import parse_qs, urlsplit

import cv2
import mujoco
import numpy as np

from horus.perception.gta_stream import HEADER, MAGIC, PIXEL_FORMAT_BGR8, REQUEST
from horus.world.physics import SPECTATOR_PRESETS, MuJoCoQuadWorld, SpectatorPose, SpectatorView

logger = logging.getLogger(__name__)

DEFAULT_CAMERA_WIDTH = 640
DEFAULT_CAMERA_HEIGHT = 480
MAX_SPECTATOR_VIEWS = 32
_VIEW_ID = re.compile(r"[a-zA-Z0-9_-]{1,64}")


def _spectator_view(payload: Any) -> SpectatorView:
    if not isinstance(payload, dict):
        raise ValueError("view update must be a JSON object")
    preset = payload.get("preset", "follow")
    if not isinstance(preset, str) or preset not in SPECTATOR_PRESETS:
        raise ValueError("invalid spectator preset")
    show_tof = payload.get("show_tof", True)
    if not isinstance(show_tof, bool):
        raise ValueError("show_tof must be a boolean")
    if preset != "free":
        return SpectatorView(preset, show_tof)

    numbers = []
    for key in ("azimuth_deg", "elevation_deg", "distance_m"):
        value = payload.get(key)
        try:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"{key} must be a finite number")
        except OverflowError:
            raise ValueError(f"{key} must be a finite number") from None
        numbers.append(float(value))
    azimuth, elevation, distance = numbers
    return SpectatorView(preset, show_tof, SpectatorPose(
        azimuth % 360.0, max(5.0, min(89.0, elevation)), max(1.5, min(40.0, distance)),
    ))


def _draw_spectator_overlay(
    bgr: np.ndarray,
    world: MuJoCoQuadWorld,
    *,
    show_tof: bool = True,
) -> np.ndarray:
    """Annotate the 3D spectator view with mini ToF radar and altitude/attitude HUD."""
    if not show_tof:
        return bgr
    out = bgr.copy()
    h, w, _ = out.shape
    cx, cy = w - 62, 62
    radius = 42
    cv2.circle(out, (cx, cy), radius, (20, 26, 34), -1)
    cv2.circle(out, (cx, cy), radius, (90, 120, 150), 1)
    readings = world.read_rangefinders_m()
    sector_angles = [
        ("range_front", -90.0),
        ("range_front_right", -45.0),
        ("range_back_right", 45.0),
        ("range_back", 90.0),
        ("range_back_left", 135.0),
        ("range_front_left", -135.0),
    ]
    for name, deg in sector_angles:
        dist = readings.get(name, 4.0)
        frac = max(0.1, min(1.0, dist / 4.0))
        rad = math.radians(deg)
        ex = int(cx + math.cos(rad) * radius * frac)
        ey = int(cy + math.sin(rad) * radius * frac)
        color = (70, 80, 240) if dist < 1.2 else (60, 200, 240) if dist < 2.2 else (90, 220, 130)
        cv2.line(out, (cx, cy), (ex, ey), color, 2)
    cv2.circle(out, (cx, cy), 4, (240, 240, 240), -1)
    down = readings.get("range_down", 0.0)
    alt = -world.last_state.pos_ned[2]
    cv2.putText(
        out,
        f"ALT {alt:4.2f}m  RNG {down:4.2f}m",
        (12, h - 14),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (230, 240, 250),
        1,
        cv2.LINE_AA,
    )
    return out


class WorldCameraServer:
    """Serves 640x480 BGR8 drone camera frames via pull-TCP and 3D spectator JPEG frames via HTTP."""

    def __init__(
        self,
        world: MuJoCoQuadWorld,
        *,
        host: str = "127.0.0.1",
        camera_port: int = 5610,
        spectator_port: int | None = None,
        width: int = DEFAULT_CAMERA_WIDTH,
        height: int = DEFAULT_CAMERA_HEIGHT,
    ) -> None:
        self.world = world
        self.host = host
        self.camera_port = int(camera_port)
        self.spectator_port = int(spectator_port) if spectator_port is not None else None
        self.width = int(width)
        self.height = int(height)

        self._render_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="horus-world-render")
        self._renderer: mujoco.Renderer | None = None
        self._render_error: str | None = None
        self._present_index = 0
        self._stop = threading.Event()
        self._tcp_server: socket.socket | None = None
        self._tcp_thread: threading.Thread | None = None
        self._client_threads: list[threading.Thread] = []
        self._http_server: ThreadingHTTPServer | None = None
        self._http_thread: threading.Thread | None = None
        self._views: OrderedDict[str, SpectatorView] = OrderedDict()
        self._views_lock = threading.Lock()

    def update_spectator_view(self, view_id: str, payload: Any) -> SpectatorView:
        if not _VIEW_ID.fullmatch(view_id):
            raise ValueError("view must be a 1–64 character ID (letters, digits, _ or -)")
        view = _spectator_view(payload)
        with self._views_lock:
            self._views[view_id] = view
            self._views.move_to_end(view_id)
            if len(self._views) > MAX_SPECTATOR_VIEWS:
                self._views.popitem(last=False)
        return view

    def _get_spectator_view(self, view_id: str, fallback: SpectatorView) -> SpectatorView:
        with self._views_lock:
            view = self._views.get(view_id)
            if view is None:
                return fallback
            self._views.move_to_end(view_id)
            return view

    def _ensure_renderer(self) -> mujoco.Renderer | None:
        if self._renderer is not None:
            return self._renderer
        if self._render_error is not None:
            return None
        try:
            self._renderer = mujoco.Renderer(self.world.model, height=self.height, width=self.width)
            logger.info("MuJoCo offscreen renderer ready (MUJOCO_GL=%s)", os.environ.get("MUJOCO_GL", "default"))
            return self._renderer
        except Exception as exc:
            if sys.platform.startswith("linux") and os.environ.get("MUJOCO_GL") == "egl":
                try:
                    os.environ["MUJOCO_GL"] = "osmesa"
                    self._renderer = mujoco.Renderer(self.world.model, height=self.height, width=self.width)
                    logger.warning("EGL offscreen failed (%s); using OSMesa fallback", exc)
                    return self._renderer
                except Exception as fallback_exc:
                    exc = fallback_exc
            self._render_error = str(exc)
            logger.warning("MuJoCo offscreen renderer unavailable, using synthetic frame fallback: %s", exc)
            return None

    def _render_on_gl_thread(self, camera: str) -> np.ndarray | None:
        renderer = self._ensure_renderer()
        if renderer is None:
            return None
        return self.world.render_camera(renderer, camera)

    def render_drone_bgr(self) -> np.ndarray:
        """Render the drone camera as HxWx3 uint8 BGR."""
        rgb: np.ndarray | None = None
        try:
            rgb = self._render_executor.submit(self._render_on_gl_thread, "drone_cam").result()
        except RuntimeError:
            rgb = None
        if rgb is not None:
            return np.ascontiguousarray(rgb[:, :, ::-1])
        # Fallback synthetic frame if headless GL is missing on restricted runners.
        frame = np.full((self.height, self.width, 3), 28, dtype=np.uint8)
        cv2.putText(frame, "HORUS 3D (no GL)", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (220, 220, 220), 2)
        return frame

    def render_spectator_jpeg(self, *, preset: str = "follow", show_tof: bool = True) -> bytes:
        """Render the 3D spectator camera as JPEG bytes."""
        jpeg, _ = self._render_spectator_frame(SpectatorView(preset, show_tof))
        return jpeg

    def _render_spectator_on_gl_thread(self, view: SpectatorView) -> tuple[np.ndarray | None, SpectatorPose]:
        return self.world.render_spectator_camera(self._ensure_renderer(), view)

    def _render_spectator_frame(self, view: SpectatorView) -> tuple[bytes, SpectatorPose]:
        rgb, pose = self._render_executor.submit(self._render_spectator_on_gl_thread, view).result()
        if rgb is not None:
            bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        else:
            bgr = np.full((self.height, self.width, 3), 24, dtype=np.uint8)
        bgr = _draw_spectator_overlay(bgr, self.world, show_tof=view.show_tof)
        ok, encoded = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
        if not ok:
            raise RuntimeError("failed to encode spectator JPEG")
        return encoded.tobytes(), pose

    def start(self) -> None:
        self._stop.clear()
        tcp_sock = socket.create_server((self.host, self.camera_port), backlog=16)
        tcp_sock.settimeout(0.2)
        self.camera_port = int(tcp_sock.getsockname()[1])
        self._tcp_server = tcp_sock
        self._tcp_thread = threading.Thread(target=self._accept_loop, name="horus-world-cam-tcp", daemon=True)
        self._tcp_thread.start()

        if self.spectator_port is not None:
            cam_server = self

            class _SpectatorHandler(BaseHTTPRequestHandler):
                def do_POST(self) -> None:  # noqa: N802
                    parsed = urlsplit(self.path)
                    if parsed.path != "/view":
                        self.send_error(404)
                        return
                    view_id = parse_qs(parsed.query).get("view", [""])[0]
                    try:
                        size = int(self.headers.get("Content-Length", "0"))
                        if not 0 < size <= 1024:
                            raise ValueError("view update body must be 1–1024 bytes")
                        self.connection.settimeout(5.0)
                        payload = json.loads(self.rfile.read(size))
                        view = cam_server.update_spectator_view(view_id, payload)
                    except (ValueError, OSError):
                        self.send_error(400, "Invalid spectator view update")
                        return
                    pose = cam_server.world.spectator_pose(view)
                    body = json.dumps({"heading_deg": pose.heading_deg}).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(body)

                def do_GET(self) -> None:  # noqa: N802
                    parsed = urlsplit(self.path)
                    qs = parse_qs(parsed.query)
                    preset = (qs.get("preset") or ["follow"])[0]
                    show_tof = (qs.get("tof") or ["1"])[0] not in {"0", "false", "no"}
                    view_id = qs.get("view", [""])[0]
                    fallback = SpectatorView(preset, show_tof)
                    if parsed.path == "/stream.mjpg":
                        try:
                            fps = max(1, min(30, int((qs.get("fps") or ["25"])[0])))
                        except ValueError:
                            fps = 25
                        period = 1.0 / fps
                        self.connection.settimeout(5.0)
                        self.send_response(200)
                        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=horusframe")
                        self.send_header("Cache-Control", "no-store")
                        self.end_headers()
                        while not cam_server._stop.is_set():
                            started = time.monotonic()
                            try:
                                view = cam_server._get_spectator_view(view_id, fallback)
                                jpeg, pose = cam_server._render_spectator_frame(view)
                                meta = json.dumps({"spectator": {**asdict(pose), "heading_deg": pose.heading_deg}})
                                part = (
                                    b"--horusframe\r\n"
                                    b"Content-Type: image/jpeg\r\n"
                                    + f"X-Horus-Meta: {meta}\r\nContent-Length: {len(jpeg)}\r\n\r\n".encode("ascii")
                                    + jpeg
                                    + b"\r\n"
                                )
                                self.wfile.write(part)
                                self.wfile.flush()
                            except (BrokenPipeError, ConnectionResetError, OSError):
                                break
                            except Exception:
                                break
                            remaining = period - (time.monotonic() - started)
                            if remaining > 0 and cam_server._stop.wait(remaining):
                                break
                        return
                    if parsed.path != "/frame.jpg":
                        if parsed.path == "/state.json":
                            names = tuple(
                                name.strip() for raw in qs.get("names", [])
                                for name in raw.split(",") if name.strip()
                            )
                            try:
                                body = json.dumps(cam_server.world.state_payload(names),
                                                  separators=(",", ":"), allow_nan=False).encode("utf-8")
                            except Exception as exc:
                                self.send_response(500)
                                self.end_headers()
                                self.wfile.write(str(exc).encode("utf-8"))
                                return
                            self.send_response(200)
                            self.send_header("Content-Type", "application/json")
                            self.send_header("Content-Length", str(len(body)))
                            self.send_header("Cache-Control", "no-store")
                            self.end_headers()
                            self.wfile.write(body)
                            return
                        self.send_response(404)
                        self.end_headers()
                        return
                    try:
                        view = cam_server._get_spectator_view(view_id, fallback)
                        jpeg, _ = cam_server._render_spectator_frame(view)
                    except Exception as exc:
                        self.send_response(500)
                        self.end_headers()
                        self.wfile.write(str(exc).encode("utf-8"))
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(jpeg)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(jpeg)

                def log_message(self, format: str, *args: Any) -> None:
                    return

            httpd = ThreadingHTTPServer((self.host, self.spectator_port), _SpectatorHandler)
            self.spectator_port = int(httpd.server_address[1])
            self._http_server = httpd
            self._http_thread = threading.Thread(
                target=httpd.serve_forever, name="horus-world-spectator", daemon=True
            )
            self._http_thread.start()

    def _accept_loop(self) -> None:
        assert self._tcp_server is not None
        while not self._stop.is_set():
            try:
                client, _ = self._tcp_server.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            t = threading.Thread(target=self._serve_client, args=(client,), daemon=True)
            t.start()
            self._client_threads.append(t)

    def _serve_client(self, client: socket.socket) -> None:
        client.settimeout(1.0)
        try:
            client.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
        with client:
            while not self._stop.is_set():
                try:
                    req = client.recv(1)
                except socket.timeout:
                    continue
                except OSError:
                    return
                if not req:
                    return
                if req != REQUEST:
                    continue
                bgr = self.render_drone_bgr()
                self._present_index += 1
                header = HEADER.pack(
                    MAGIC,
                    HEADER.size,
                    self._present_index,
                    time.time_ns(),
                    self.width,
                    self.height,
                    PIXEL_FORMAT_BGR8,
                    bgr.nbytes,
                    1,
                    0,
                    self._present_index,
                    self._present_index,
                )
                try:
                    client.sendall(header + bgr.tobytes())
                except OSError:
                    return

    def close(self) -> None:
        self._stop.set()
        if self._tcp_server is not None:
            try:
                self._tcp_server.close()
            except OSError:
                pass
            self._tcp_server = None
        if self._tcp_thread is not None and self._tcp_thread.is_alive():
            self._tcp_thread.join(timeout=2.0)
        if self._http_server is not None:
            self._http_server.shutdown()
            self._http_server.server_close()
            self._http_server = None
        if self._http_thread is not None and self._http_thread.is_alive():
            self._http_thread.join(timeout=2.0)
        def _close_renderer() -> None:
            if self._renderer is not None:
                try:
                    self._renderer.close()
                except Exception:
                    pass
                self._renderer = None

        try:
            self._render_executor.submit(_close_renderer).result(timeout=2.0)
        except Exception:
            pass
        self._render_executor.shutdown(wait=True)
