"""GTA V story-mode bench lifecycle using the mod's request/progress files."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import secrets
import shutil
import subprocess
import sys
import time
from pathlib import Path
from xml.etree import ElementTree as ET

import yaml

from horus.bench.catalog import Spot, load_catalog, load_spots
from horus.bench.spec import Instance
from horus.bench.worlds.base import ROOT, container_path, run_command, start_sim, wait_vehicle_ready

STEAM = Path.home() / '.steam/steam/steamapps'
PROTON_SCRIPTS = STEAM / 'common/Grand Theft Auto V Enhanced/scripts'
GAME_SETTINGS = (STEAM / 'compatdata/3240220/pfx/drive_c/users/steamuser/Documents'
                 / 'Rockstar Games/GTAV Enhanced/settings.xml')
MAPS = Path('data/maps/gta/spots')
PROGRESS_TIMEOUT_S = 120
LIVENESS_TIMEOUT_S = 5


def _game_running() -> bool:
    return subprocess.run(('pgrep', '-f', r'[G]TA5_Enhanced\.exe'), stdout=subprocess.DEVNULL,
                          timeout=5, check=False).returncode == 0


def _game(action: str) -> None:
    run_command('bash', 'scripts/koko/gta_game.sh', action, timeout=1200,
                env={**os.environ, 'HORUS_KOKO_LOCAL': '1'})


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding='utf-8'))


def _write_request(path: Path, request: dict) -> None:
    tmp = path.with_name(path.name + '.tmp')
    try:
        tmp.write_text(json.dumps(request, allow_nan=False) + '\n', encoding='utf-8')
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _metadata(world: str, camera: dict, source: Path, names: list[str]) -> dict:
    raw = _read_json(source / 'actors.json')
    if raw.keys() != set(names):
        raise ValueError('GTA actors.json actor names do not match the request')
    actors = {name: {key: raw[name][key] for key in ('bounds_min', 'bounds_max')} for name in names}
    return {'backend': 'gta', 'world': world, 'frame': 'enu_from_home', 'camera': camera, 'actors': actors}


class GtaWorld:
    uses_docker = True
    supports_netem = True

    def __init__(self, world: dict, *, scripts_dir: Path = PROTON_SCRIPTS):
        if 'spot' in world:
            self.world = world['spot']
            self.spot = load_spots()[self.world]
            self._custom_origin = False
        elif 'origin' in world:
            origin = world['origin']
            x, y = float(origin['x']), float(origin['y'])
            heading = float(origin.get('heading_deg', 0.0))
            z = None if origin.get('z') is None else float(origin['z'])
            radius = float(world.get('radius_m', origin.get('radius_m', 100.0)))
            self.world = str(world.get('name') or f'custom_{int(round(x))}_{int(round(y))}')
            self.spot = Spot(x, y, heading, z, 'objective', str(world.get('description') or self.world), radius)
            self._custom_origin = True
        else:
            raise ValueError('world.gta requires either spot or origin')
        self.ambient = world['ambient']
        self.scene = dict(world['scene']) if world.get('scene') is not None else None
        self.scripts_dir = scripts_dir
        self.request = scripts_dir / 'HorusGtaBench.request.json'
        self.progress = scripts_dir / 'HorusGtaBench.progress.json'
        self.truth: Path | None = None
        self._trial_id: str | None = None
        self._started = False
        self._board: str | None = None
        self.crashed = False
        self._next_process_check = 0.
        self._deadline = 0.

    @property
    def map_dir(self) -> Path:
        spot_dir = ROOT / MAPS / self.world
        if self._custom_origin and not (spot_dir / 'tiles' / 'index.json').is_file():
            return ROOT / 'data/maps/gta'
        return spot_dir

    def preflight(self) -> None:
        for layer in ('tiles', 'heights'):
            if not (self.map_dir / layer / 'index.json').is_file():
                raise FileNotFoundError(f'{self.map_dir / layer}: run scripts/koko/gta_spot_maps.sh {self.world}')
        if not self.scripts_dir.is_dir():
            raise FileNotFoundError(f'{self.scripts_dir}: install GTA mods first (scripts/koko/gta_mods.sh install)')
        if self.request.exists():
            raise RuntimeError(f'another GTA bench request exists: {self.request}')
        if (self.scripts_dir / 'HorusGtaSurvey.request.json').exists():
            raise RuntimeError('stop the GTA height survey before starting the benchmark')
        if not _game_running():
            _game('status')

    def start(self, instance: Instance, trial: Path, placement: int | None) -> None:
        if not _game_running():
            try:
                _game('start')
            except Exception:
                # A launch that never reached story mode is a game failure (gta_crash): the trial is
                # excluded and replaced, and the replacement must launch a fresh game, not this one.
                self.crashed = True
                if _game_running():
                    _game('stop')
                raise
        self.spawn(instance, trial, placement)
        self._started = True
        start_sim('--gta')
        self._deadline = time.monotonic() + LIVENESS_TIMEOUT_S

    def stop(self) -> None:
        if self._started:
            self._started = False
            run_command('sim/run.sh', 'stop', timeout=90)

    def base_config(self) -> dict:
        return yaml.safe_load((ROOT / 'config/horus_gta.yaml').read_text(encoding='utf-8'))

    def build_maps(self, instance: Instance, trial: Path, config: dict) -> dict:
        heights = trial / 'maps' / 'heights'
        shutil.copytree(self.map_dir / 'heights', heights)
        tiles_rel = self.map_dir.relative_to(ROOT) / 'tiles' if self.map_dir.is_relative_to(ROOT) else self.map_dir / 'tiles'
        return {'provider': 'gta', 'data_path': str(tiles_rel),
                'heights_path': container_path(heights)}

    def boot_board(self, trial: Path, tokens: dict[str, str], role_env: dict[str, str] | None = None,
                   sut_tree: str | None = None) -> None:
        from horus.bench.run import boot_container_board

        self._board = f"horus-board-{Path(sut_tree).name}" if sut_tree else None
        boot_container_board(trial, tokens, sut_tree)
        wait_vehicle_ready(tokens['main'], 'GTA SITL')

    def stop_board(self) -> None:
        if self._board is not None:
            run_command("docker", "rm", "--force", self._board, timeout=90)
            self._board = None

    def _actor_requests(self, instance: Instance, placement: int | None) -> list[dict]:
        seeded = instance.setup.get('seeded_actors') if isinstance(instance.setup, dict) else None
        if seeded is not None:
            return [dict(item) for item in seeded]
        from horus.maps.tiles import TiledMap
        from sim.scripts.bench_world import Area, _route_waypoints, place_actors

        if not instance.actors:
            return []
        catalog = load_catalog()
        walkable = TiledMap('gta', self.map_dir / 'tiles').area(0, 0, self.spot.radius_m).walkable
        areas = []
        for index, area in enumerate(walkable):
            polygon = tuple((east, north) for north, east in area.outline)
            holes = tuple(tuple((east, north) for north, east in hole) for hole in area.holes)
            areas.append(Area(str(index), area.kind, polygon, polygon[0], holes=holes))
        radius = self.spot.radius_m
        if not areas:
            areas = [Area(self.world, 'square', ((-radius, -radius), (radius, -radius),
                                                 (radius, radius), (-radius, radius)), (0., 0.))]
        # Independent of process hash randomization and paired across campaign conditions.
        seed = placement if placement is not None else int.from_bytes(
            hashlib.sha256(instance.id.encode()).digest()[:8], 'big')
        placed, _ = place_actors(instance.actors, {'home': (0, 0)}, seed, spawn_areas=areas)
        rng = random.Random(seed)
        requests = []
        for actor in placed:
            asset = catalog[actor.model].gta
            behavior = 'idle' if actor.model == 'person_sitting' and actor.behavior == 'static' else actor.behavior
            item = {'name': actor.name, 'kind': asset.kind, 'model': asset.model,
                    'n': actor.y, 'e': actor.x, 'heading_deg': (90 - math.degrees(actor.yaw_rad)) % 360,
                    'behavior': behavior}
            if asset.components is not None:
                item['components'] = asset.components
            if asset.color is not None:
                item['color'] = asset.color
            if behavior == 'route':
                route = _route_waypoints(actor, areas[actor.area_index], rng, vehicle=asset.kind == 'vehicle')
                item['route'] = [[row['y'], row['x']] for row in route]
            requests.append(item)
        return requests

    def spawn(self, instance: Instance, trial: Path, placement: int | None) -> None:
        # GTA actor creation must precede SITL connection. The common post-boot spawn step is then done.
        if self._trial_id is not None:
            return
        actors = self._actor_requests(instance, placement)
        trial_id = f'{trial.name}-{secrets.token_hex(8)}'
        request = {'trial': trial_id, 'ambient': self.ambient, 'clear_radius_m': self.spot.radius_m,
                   'origin': {name: getattr(self.spot, name) for name in ('x', 'y', 'heading_deg', 'z')},
                   'actors': actors}
        if self.scene is not None:
            request['scene'] = self.scene
        (trial / 'gta_request.json').write_text(json.dumps(request, indent=2) + '\n', encoding='utf-8')
        self.truth = self.scripts_dir / 'HorusGtaBench' / trial_id
        _write_request(self.request, request)
        self._trial_id = trial_id
        self._wait_progress({'ready'})

    def _wait_progress(self, states: set[str]) -> None:
        deadline = time.monotonic() + PROGRESS_TIMEOUT_S
        while time.monotonic() < deadline:
            if not _game_running():
                self.crashed = True
                raise RuntimeError('GTA process exited while waiting for the bench mod')
            try:
                progress = _read_json(self.progress)
            except (FileNotFoundError, json.JSONDecodeError):
                progress = {}
            if progress.get('trial') == self._trial_id:
                state = progress.get('state')
                if state in states:
                    return
                if state == 'error':
                    raise RuntimeError(f'GTA bench mod: {progress.get("error")}; actors: {progress.get("actors")}')
            time.sleep(.5)
        raise TimeoutError(f'GTA bench mod did not reach {", ".join(sorted(states))}')

    def remove(self) -> None:
        if self._trial_id is None:
            return
        self.request.unlink(missing_ok=True)
        if self.crashed:
            if _game_running():
                _game('stop')  # A hung game must be restarted as well as an already-exited game.
        elif _game_running():
            # The mod keeps the bench origin while SITL frames arrive, so SITL must stop first.
            self.stop()
            self._wait_progress({'stopped'})

    def _camera(self, config: dict) -> dict:
        settings = ET.parse(GAME_SETTINGS)
        return {'hfov_deg': config['executor']['camera_horizontal_fov_deg'],
                'width': int(settings.find('.//ScreenWidth').attrib['value']),
                'height': int(settings.find('.//ScreenHeight').attrib['value']), 'link': 'pitch_link'}

    def start_recorder(self, instance: Instance, trial: Path, config: dict) -> tuple[str, ...]:
        return (sys.executable, 'sim/scripts/bench_gta_tail.py', str(self.truth), str(trial),
                '--world', self.world, '--camera', json.dumps(self._camera(config)),
                '--actors', *(actor.name for actor in instance.actors))

    def health(self, trial: Path) -> str | None:
        now = time.monotonic()
        if not self.crashed and now >= self._next_process_check:
            self._next_process_check = now + 1
            self.crashed = not _game_running()
        if not self.crashed and self.truth is not None and now > self._deadline:
            # The mod owns this heartbeat, separate from the tail process and the mission clock.
            try:
                heartbeat = (self.truth / 'recorder_alive.jsonl').stat()
                self.crashed = not heartbeat.st_size or time.time() - heartbeat.st_mtime > LIVENESS_TIMEOUT_S
            except FileNotFoundError:
                self.crashed = True
        return 'gta_crash' if self.crashed else None

    def world_meta(self, instance: Instance, trial: Path, config: dict) -> dict:
        return _metadata(self.world, self._camera(config), self.truth, [actor.name for actor in instance.actors])
