"""Gazebo-backed trials and SDF truth metadata."""

from __future__ import annotations

import sys
from functools import lru_cache
from math import degrees
from pathlib import Path
from xml.etree import ElementTree as ET

import yaml

from horus.bench.geometry import Bounds, Camera, _bounds, _corners, _offset, _quaternion, _rotate
from horus.bench.catalog import load_catalog
from horus.bench.spec import Instance
from horus.bench.worlds.base import (
    CONTAINER, CONTAINER_PYTHON, ROOT, container_path, run_command, start_sim, write_world_meta,
)

_MODELS = ROOT / 'sim/models'


@lru_cache(maxsize=3)
def _camera(model: str) -> Camera:
    if model == 'gimbal_small_3d':
        # Upstream model pinned by sim/docker/Dockerfile (082a0fe), unchanged indoors.
        return Camera(2., 640, 480, sensor_rpy=(-1.57, -1.57, 0.))
    sensor = ET.parse(_MODELS / model / 'model.sdf').find(".//link[@name='pitch_link']/sensor[@type='camera']")
    xyzrpy = tuple(map(float, sensor.findtext('pose').split()))
    return Camera(float(sensor.findtext('camera/horizontal_fov')), int(sensor.findtext('camera/image/width')),
                  int(sensor.findtext('camera/image/height')), xyzrpy[:3], xyzrpy[3:],
                  float(sensor.findtext('camera/clip/near')))


def camera_for_world(world: dict) -> Camera:
    canonical = world.get('canonical')
    model = ('gimbal_small_3d' if canonical == 'horus_indoor' else
             'horus_gimbal_small_3d_outdoor' if canonical else 'horus_gimbal_small_3d_procedural')
    return _camera(model)


@lru_cache(maxsize=None)
def asset_bounds(model: str) -> Bounds | None:
    """Read the union of authored collision envelopes in model-local coordinates."""
    if Path(model).name != model:
        return None
    directory = _MODELS / model
    try:
        manifest = ET.parse(directory / 'model.config')
        root = ET.parse(directory / manifest.findtext('sdf', 'model.sdf'))
    except (OSError, ET.ParseError):
        return None
    points = []
    for link in root.findall('./model/link'):
        link_xyzrpy = tuple(map(float, link.findtext('pose', '0 0 0 0 0 0').split()))
        link_q = _quaternion(link_xyzrpy[3:])
        for collision in link.findall('collision'):
            box = collision.findtext('geometry/box/size')
            cylinder = collision.find('geometry/cylinder')
            sphere = collision.findtext('geometry/sphere/radius')
            if box:
                radii = tuple(float(x)/2 for x in box.split())
            elif cylinder is not None:
                radius = float(cylinder.findtext('radius'))
                radii = (radius, radius, float(cylinder.findtext('length'))/2)
            elif sphere:
                radii = (float(sphere),) * 3
            else:
                continue
            xyzrpy = tuple(map(float, collision.findtext('pose', '0 0 0 0 0 0').split()))
            q = _quaternion(xyzrpy[3:])
            for corner in _corners(tuple(-r for r in radii) + radii):
                local = _offset(_rotate(corner, q), xyzrpy)
                points.append(_offset(_rotate(local, link_q), link_xyzrpy))
    return _bounds(points) if points else None


def _sim_argv(script: str, *args: str) -> tuple[str, ...]:
    return ('docker', 'exec', '--workdir', '/horus', CONTAINER, CONTAINER_PYTHON,
            f'/horus/sim/scripts/{script}', *args)


class GazeboWorld:
    uses_docker = True
    supports_netem = True

    def __init__(self, world: dict):
        self.spec = world
        self._actor_args: tuple[str, ...] | None = None
        self._started = False
        self._board: str | None = None
        if 'canonical' in world:
            self.world = world['canonical']
            self._launch_args = (f'{self.world}.sdf',)
        else:
            kind, seed, stratum = world['kind'], str(world['seed']), world['stratum']
            self.world = f'horus_{kind}_p{seed}'
            self._launch_args = ('--procedural', '--seed', seed, '--kind', kind, '--stratum', stratum)

    def preflight(self) -> None:
        pass  # The simulator launcher enforces host/backend exclusivity.

    def start(self, instance: Instance, trial: Path, placement: int | None) -> None:
        self._started = True
        start_sim(*self._launch_args)

    def stop(self) -> None:
        if self._started:
            run_command('sim/run.sh', 'stop', timeout=90)

    def base_config(self) -> dict:
        profile = run_command(sys.executable, 'sim/scripts/world_profiles.py', self.world, capture=True).stdout.split()
        if not profile:
            raise ValueError(f'no flight profile for {self.world}')
        return yaml.safe_load((ROOT / profile[0].removeprefix('/horus/')).read_text(encoding='utf-8'))

    def build_maps(self, instance: Instance, trial: Path, config: dict) -> dict:
        if instance.family not in {'F4', 'F6'} or 'canonical' in self.spec:
            return {}
        maps = trial / 'maps'
        layout = ROOT / 'sim/generated' / self.world / f'{self.world}.layout.json'
        flight = config.get('flight', {})
        run_command(sys.executable, 'sim/scripts/bench_maps.py', str(layout), '--out', str(maps), timeout=300)
        return {'provider': 'osm', 'data_path': container_path(maps / 'places.json'),
                'heights_path': container_path(maps / 'heights'),
                'origin_latitude_deg': flight.get('global_origin_latitude_deg', -35.363262),
                'origin_longitude_deg': flight.get('global_origin_longitude_deg', 149.165237)}

    def boot_board(self, trial: Path, tokens: dict[str, str], role_env: dict[str, str] | None = None,
                   sut_tree: str | None = None) -> None:
        from horus.bench.run import boot_container_board

        self._board = f"horus-board-{Path(sut_tree).name}" if sut_tree else None
        boot_container_board(trial, tokens, sut_tree)

    def stop_board(self) -> None:
        if self._board is not None:
            run_command("docker", "rm", "--force", self._board, timeout=90)
            self._board = None

    def spawn(self, instance: Instance, trial: Path, placement: int | None) -> None:
        # Spawn runs after the Drone board has attached to SITL, which the lockstep camera needs
        # before its RTP stream (UDP 5600) can be enabled; without it the board gets no frames.
        run_command('sim/scripts/enable_camera_stream.sh', CONTAINER, timeout=240)
        if not instance.actors:
            return
        self._actor_args = ('--world', self.world, '--instance', container_path(trial / 'instance.yaml'),
                            '--out', container_path(trial))
        placement_args = () if placement is None else ('--placement-seed', str(placement))
        run_command(*_sim_argv('bench_world.py', 'spawn', *self._actor_args, *placement_args), timeout=90)

    def remove(self) -> None:
        if self._actor_args is not None:
            run_command(*_sim_argv('bench_world.py', 'remove', *self._actor_args), timeout=90)

    def start_recorder(self, instance: Instance, trial: Path, config: dict) -> tuple[str, ...]:
        write_world_meta(trial, self.world_meta(instance, trial, config))
        names = ('horus_iris', 'pitch_link', *(actor.name for actor in instance.actors))
        return _sim_argv('bench_recorder.py', '--world', self.world, '--out', container_path(trial),
                         '--names', ','.join(names))

    def health(self, trial: Path) -> str | None:
        # The runner checks the recorder process and simulation clock for both backends.
        return None

    def world_meta(self, instance: Instance, trial: Path, config: dict) -> dict:
        camera = camera_for_world(self.spec)
        catalog = load_catalog()
        actors = {}
        for actor in instance.actors:
            bounds = asset_bounds(catalog[actor.model].gazebo)
            if bounds is None:
                raise ValueError(f'Gazebo actor {actor.name!r} has no authored collision envelope')
            actors[actor.name] = {'bounds_min': list(bounds[:3]), 'bounds_max': list(bounds[3:])}
        return {'backend': 'gazebo', 'world': self.world, 'frame': 'enu_from_home', 'actors': actors,
                'camera': {'hfov_deg': degrees(camera.hfov), 'width': camera.width, 'height': camera.height,
                           'link': 'pitch_link', 'sensor_xyz': list(camera.sensor_xyz),
                           'sensor_rpy': list(camera.sensor_rpy), 'near': camera.near}}
