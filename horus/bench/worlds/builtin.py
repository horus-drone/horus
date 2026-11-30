"""Built-in MuJoCo 3D Test world backend: local, Docker-free bench trials.

The built-in world already ships as ``python -m horus.world`` plus ArduCopter SITL. This backend
starts those two processes on loopback ports, boots the Drone board locally on port 8000, and
records truth through the world's ``/state.json`` endpoint. It intentionally supports fixed scenes
only for now: the existing Gazebo/GTA actor-spawn contract does not map onto authored MJCF bodies.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
from math import atan, degrees, pi, tan
from pathlib import Path
from typing import Any, Mapping, Sequence

from horus.bench.spec import Instance
from horus.bench.worlds.base import ROOT, write_world_meta
from horus.bootstrap import (
    assets_ready,
    check_assets,
    preferred_linux_mujoco_gl,
    resolve_model_paths,
    resolve_sitl_binary,
)
from horus.mcp_client import DEFAULT_MCP_URL, call_json, open_session
from horus.studio.settings import StudioSettings
from horus.world.scenes import SCENE_NAMES
from horus.world.sitl import SitlProcess
from horus.worlds.base import allocate_loopback_port, allocate_udp_port, child_log_env
from horus.worlds.builtin import builtin_sim_config

BOARD_PORT = 8000
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FOVY_DEG = 85.0
CAMERA_HFOV_DEG = degrees(2 * atan(tan(CAMERA_FOVY_DEG * pi / 360.0) * CAMERA_WIDTH / CAMERA_HEIGHT))


class _Child:
    """A logged child process that stays in the bench process group for group teardown."""

    def __init__(self, name: str, argv: Sequence[str], *, cwd: Path, env: Mapping[str, str],
                 log_path: Path) -> None:
        self.name = name
        self.argv = list(argv)
        self.cwd = cwd
        self.env = dict(env)
        self.log_path = log_path
        self._process: subprocess.Popen[bytes] | None = None
        self._log: Any = None

    def start(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = self.log_path.open("wb")
        self._process = subprocess.Popen(
            self.argv, cwd=str(self.cwd), env=self.env, stdout=self._log, stderr=subprocess.STDOUT
        )

    def poll(self) -> int | None:
        return None if self._process is None else self._process.poll()

    def tail(self, lines: int = 12) -> str:
        try:
            text = self.log_path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return ""
        return "\n".join(text.splitlines()[-lines:])

    def stop(self, timeout_s: float = 8.0) -> None:
        process, self._process = self._process, None
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                process.kill()
                try:
                    process.wait(timeout=3.0)
                except subprocess.TimeoutExpired:
                    pass
        log, self._log = self._log, None
        if log is not None:
            log.close()


class BuiltinWorld:
    """Local fixed-scene built-in 3D backend with a real spectator and truth stream."""

    uses_docker = False
    supports_netem = False

    def __init__(self, world: dict):
        self.spec = world
        self.scene = str(world["scene"])
        self.seed = int(world["seed"])
        self.world = f"builtin_{self.scene}_p{self.seed}"
        self.mavlink_port = allocate_loopback_port()
        self.range_port = allocate_loopback_port()
        self.camera_port = allocate_loopback_port()
        self.spectator_port = allocate_loopback_port()
        self.gimbal_port = allocate_udp_port()
        self.json_port = allocate_udp_port()
        self.json_in_port = allocate_udp_port()
        while len({self.mavlink_port, self.range_port, self.camera_port, self.spectator_port}) != 4:
            self.range_port = allocate_loopback_port()
        while self.json_in_port in {self.json_port, self.gimbal_port}:
            self.json_in_port = allocate_udp_port()
        self.map_dir = Path()
        self._world: _Child | None = None
        self._sitl: SitlProcess | None = None
        self._board: _Child | None = None

    def preflight(self) -> None:
        if self.scene not in SCENE_NAMES:
            raise ValueError(f"unknown built-in scene {self.scene!r}; expected one of {', '.join(SCENE_NAMES)}")
        assets = check_assets()
        if not assets["sitl"].available:
            raise RuntimeError("ArduCopter SITL is not installed; run `horus setup` first")
        assets_ready(assets)

    def start(self, instance: Instance, trial: Path, placement: int | None) -> None:
        trial = Path(trial)
        self.map_dir = trial / "maps" / "tiles"
        world_dir = trial / "world"
        world_dir.mkdir(parents=True, exist_ok=True)
        env = child_log_env(os.environ)
        gl = preferred_linux_mujoco_gl()
        if gl is not None:
            env.setdefault("MUJOCO_GL", gl)
        self._world = _Child(
            "world",
            [sys.executable, "-m", "horus.world", "--scene", self.scene, "--seed", str(self.seed),
             "--run-dir", str(world_dir), "--json-port", str(self.json_port),
             "--camera-port", str(self.camera_port), "--spectator-port", str(self.spectator_port),
             "--gimbal-port", str(self.gimbal_port), "--range-port", str(self.range_port),
             "--map-dir", str(self.map_dir)],
            cwd=ROOT, env=env, log_path=trial / "world.log",
        )
        self._world.start()
        self._wait_port(self._world, "camera stream", self.camera_port, 30.0)

        sitl_bin, bundle_parm = resolve_sitl_binary()
        self._sitl = SitlProcess(
            world_dir, scene=self.scene, mavlink_port=self.mavlink_port, range_port=self.range_port,
            json_port_out=self.json_port, json_port_in=self.json_in_port,
            sitl_binary=sitl_bin, default_parm=bundle_parm, new_session=False,
        )
        try:
            self._sitl.start(wait_ready=True, timeout_s=30.0)
        except Exception:
            self.stop()
            raise
        (trial / "spectator.json").write_text(json.dumps({
            "url": f"http://127.0.0.1:{self.spectator_port}/stream.mjpg",
            "frame_url": f"http://127.0.0.1:{self.spectator_port}/frame.jpg",
            "state_url": f"http://127.0.0.1:{self.spectator_port}/state.json",
            "scene": self.scene,
        }, indent=2) + "\n", encoding="utf-8")

    def _wait_port(self, child: _Child, label: str, port: int, timeout_s: float) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            code = child.poll()
            if code is not None:
                tail = child.tail()
                raise RuntimeError(f"built-in {label} exited {code}" + (f":\n{tail}" if tail else ""))
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.3):
                    return
            except OSError:
                pass
            time.sleep(0.1)
        tail = child.tail()
        raise TimeoutError(f"built-in {label} did not open 127.0.0.1:{port} within {timeout_s:g}s"
                           + (f":\n{tail}" if tail else ""))

    def stop(self) -> None:
        if self._board is not None:
            self._board.stop()
            self._board = None
        if self._sitl is not None:
            self._sitl.stop()
            self._sitl = None
        if self._world is not None:
            self._world.stop()
            self._world = None

    def base_config(self) -> dict:
        models = resolve_model_paths()
        yolo = str(models["yolov8n"]) if models.get("yolov8n") else "none"
        reid = str(models["reid"]) if models.get("reid") else "color_histogram"
        return builtin_sim_config(
            StudioSettings(), scene=self.scene, mavlink_port=self.mavlink_port,
            gimbal_port=self.gimbal_port, camera_port=self.camera_port, mcp_port=BOARD_PORT,
            map_dir=self.map_dir, yolo_path=yolo, reid_path=reid,
        )

    def build_maps(self, instance: Instance, trial: Path, config: dict) -> dict:
        return {}

    def boot_board(self, trial: Path, tokens: dict[str, str], role_env: dict[str, str] | None = None,
                   sut_tree: str | None = None) -> None:
        board_dir = trial / "board"
        board_dir.mkdir(exist_ok=True)
        env = child_log_env({
            **os.environ,
            **(role_env or {}),
            "HORUS_CONFIG": str(trial / "config.yaml"),
            "HORUS_MCP_TOKEN": tokens["main"],
            "HORUS_RUN_DIR": str(board_dir),
        })
        cwd = Path(sut_tree) if sut_tree is not None else ROOT
        if sut_tree is not None:
            env["PYTHONPATH"] = sut_tree
        self._board = _Child("board", [sys.executable, "-m", "horus.mcp_server.server"],
                             cwd=cwd, env=env, log_path=trial / "board.log")
        self._board.start()
        self._wait_port(self._board, "Drone board", BOARD_PORT, 180.0)
        self._wait_vehicle_ready(tokens["main"])

    def _wait_vehicle_ready(self, token: str) -> None:
        """Wait for SITL's EKF position estimate before the mission clock starts.

        A locally booted board is ready in seconds, while ArduPilot still needs its simulated GPS
        lock. Waiting here keeps the trial budget focused on the mission instead of a failed arm.
        """
        import asyncio

        async def wait() -> None:
            deadline = time.monotonic() + 150.0
            while time.monotonic() < deadline:
                try:
                    async with open_session(DEFAULT_MCP_URL, token) as session:
                        state = await call_json(session, "get_state", {"passive": True})
                except Exception:
                    await asyncio.sleep(1.0)
                    continue
                vehicle = state.get("vehicle") if isinstance(state, dict) else None
                text_items = (vehicle or {}).get("untrusted_statustext") or (vehicle or {}).get("statustext") or []
                texts = " ".join(str(item) for item in text_items)
                if (isinstance(vehicle, dict) and vehicle.get("pose") is not None
                        and "EKF3 IMU0 is using GPS" in texts
                        and "Need Position Estimate" not in texts):
                    return
                await asyncio.sleep(1.0)
            tail = self._board.tail() if self._board is not None else ""
            raise TimeoutError("built-in SITL never reached a position estimate"
                               + (f":\n{tail}" if tail else ""))

        asyncio.run(wait())

    def stop_board(self) -> None:
        if self._board is not None:
            self._board.stop()
            self._board = None

    def spawn(self, instance: Instance, trial: Path, placement: int | None) -> None:
        if instance.actors:
            raise ValueError("built-in scenes are fixed: actor spawning is not implemented for this backend yet")

    def remove(self) -> None:
        return

    def start_recorder(self, instance: Instance, trial: Path, config: dict) -> tuple[str, ...]:
        write_world_meta(trial, self.world_meta(instance, trial, config))
        names = ["horus_iris", "pitch_link", *(actor.name for actor in instance.actors)]
        return (sys.executable, "-m", "horus.bench.worlds.builtin_recorder",
                "--state-url", f"http://127.0.0.1:{self.spectator_port}",
                "--out", str(trial), "--names", ",".join(names))

    def health(self, trial: Path) -> str | None:
        if self._world is not None and self._world.poll() is not None:
            return "world_crash"
        if self._sitl is not None and self._sitl.poll() is not None:
            return "world_crash"
        return None

    def world_meta(self, instance: Instance, trial: Path, config: dict) -> dict:
        return {
            "backend": "builtin",
            "world": self.world,
            "frame": "enu_from_home",
            "actors": {},
            "camera": {
                "hfov_deg": CAMERA_HFOV_DEG,
                "width": CAMERA_WIDTH,
                "height": CAMERA_HEIGHT,
                "link": "pitch_link",
                "sensor_xyz": [0.0, 0.0, 0.0],
                "sensor_rpy": [0.0, 0.0, 0.0],
                "near": 0.05,
            },
        }
