"""Test world lifecycle and the portable truth metadata contract."""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from horus.bench.spec import Instance, _id, _integer, _mapping, _number, _vector

ROOT = Path(__file__).resolve().parents[3]
CONTAINER = 'horus-sim'
CONTAINER_PYTHON = '/opt/horus-venv/bin/python'
TRUTH_FILES = ('clock.jsonl', 'groundtruth.jsonl', 'contacts.jsonl', 'recorder_alive.jsonl')


class WorldBackend(Protocol):
    world: str
    uses_docker: bool
    supports_netem: bool

    def preflight(self) -> None: ...
    def start(self, instance: Instance, trial: Path, placement: int | None) -> None: ...
    def stop(self) -> None: ...
    def base_config(self) -> dict: ...
    def build_maps(self, instance: Instance, trial: Path, config: dict) -> dict: ...
    def boot_board(self, trial: Path, tokens: dict[str, str], role_env: dict[str, str] | None = None,
                   sut_tree: str | None = None) -> None: ...
    def stop_board(self) -> None: ...
    def spawn(self, instance: Instance, trial: Path, placement: int | None) -> None: ...
    def remove(self) -> None: ...
    def start_recorder(self, instance: Instance, trial: Path, config: dict) -> tuple[str, ...]: ...
    def health(self, trial: Path) -> str | None: ...
    def world_meta(self, instance: Instance, trial: Path, config: dict) -> dict: ...


def wait_vehicle_ready(token: str, what: str, tail: Callable[[], str] = lambda: "", timeout_s: float = 150.0) -> None:
    """Wait for SITL's EKF position estimate before the mission clock starts.

    The board is ready in seconds, while ArduPilot still needs its simulated GPS lock (about 40 s
    of sim time in GTA, whose SITL only steps once the board connects). Waiting here keeps the trial
    budget focused on the mission instead of a failed arm.
    """
    import asyncio
    import time

    from horus.mcp_client import DEFAULT_MCP_URL, call_json, open_session

    async def wait() -> None:
        deadline = time.monotonic() + timeout_s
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
        log = tail()
        raise TimeoutError(f"{what} never reached a position estimate" + (f":\n{log}" if log else ""))

    asyncio.run(wait())


def container_path(path: Path) -> str:
    return '/horus/' + path.resolve().relative_to(ROOT).as_posix()


def run_command(*argv: str, timeout: float = 30, input_text: str | None = None,
                env: dict | None = None, capture: bool = False) -> subprocess.CompletedProcess[str]:
    chosen = os.environ.copy() if env is None else env.copy()
    chosen['HORUS_SIM_CONTAINER_NAME'] = CONTAINER
    result = subprocess.run(argv, cwd=ROOT, env=chosen, text=True, input=input_text,
                            capture_output=capture, timeout=timeout, check=False)
    if result.returncode:
        detail = f': {result.stderr.strip()}' if capture and result.stderr.strip() else ''
        raise RuntimeError(f'{" ".join(argv)} exited {result.returncode}{detail}')
    return result


def start_sim(*args: str) -> None:
    chosen = {key: value for key, value in os.environ.items() if key not in {
        'HORUS_CONFIG', 'HORUS_SITL_PARAM_FILE', 'HORUS_MAVLINK_CONNECTION', 'HORUS_EVENT_LOG', 'HORUS_RUN_DIR',
    }}
    run_command('sim/run.sh', 'start', *args, timeout=1200, env=chosen)


def _validate_meta(value: Any) -> dict:
    keys = {'backend', 'world', 'frame', 'camera', 'actors'}
    value = _mapping(value, 'world_meta', keys=keys, required=tuple(sorted(keys)))
    if value['backend'] not in ('gazebo', 'gta', 'builtin') or value['frame'] != 'enu_from_home':
        raise ValueError('world_meta requires a supported backend and the enu_from_home frame')
    _id(value['world'], 'world_meta.world')
    required = ('hfov_deg', 'width', 'height', 'link')
    cam = _mapping(value['camera'], 'world_meta.camera', keys=set(required) | {'sensor_xyz', 'sensor_rpy', 'near'},
                   required=required)
    if not 0 < _number(cam['hfov_deg'], 'camera.hfov_deg') < 180:
        raise ValueError('camera.hfov_deg must be between 0 and 180')
    _integer(cam['width'], 'camera.width', 1)
    _integer(cam['height'], 'camera.height', 1)
    if cam['link'] != 'pitch_link':
        raise ValueError('world_meta.camera.link must be pitch_link')
    for key in ('sensor_xyz', 'sensor_rpy'):
        if key in cam:
            _vector(cam[key], f'camera.{key}', 3)
    if 'near' in cam and _number(cam['near'], 'camera.near') <= 0:
        raise ValueError('camera.near must be positive')
    for name, bounds in _mapping(value['actors'], 'world_meta.actors').items():
        _id(name, 'world_meta actor name')
        fields = ('bounds_min', 'bounds_max')
        bounds = _mapping(bounds, f'actors.{name}', keys=set(fields), required=fields)
        lo, hi = (_vector(bounds[key], f'actors.{name}.{key}', 3) for key in fields)
        if not all(a < b for a, b in zip(lo, hi)):
            raise ValueError(f'actors.{name} requires positive extent on every axis')
    return value


def write_world_meta(trial_dir: Path, meta: dict) -> None:
    path = Path(trial_dir) / 'world_meta.json'
    staging = path.with_suffix('.json.tmp')
    staging.write_text(json.dumps(_validate_meta(meta), indent=2, allow_nan=False) + '\n', encoding='utf-8')
    staging.replace(path)


def read_world_meta(trial_dir: Path) -> dict:
    return _validate_meta(json.loads((Path(trial_dir) / 'world_meta.json').read_text(encoding='utf-8')))
