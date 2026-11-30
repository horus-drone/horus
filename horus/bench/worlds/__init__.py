"""HORUS-Bench Test world backends."""

from horus.bench.spec import Instance
from horus.bench.worlds.base import WorldBackend


def backend_for(instance: Instance) -> WorldBackend:
    if instance.backend == 'gta':
        from horus.bench.worlds.gta import GtaWorld

        return GtaWorld(instance.world['gta'])
    if instance.backend == 'builtin':
        from horus.bench.worlds.builtin import BuiltinWorld

        return BuiltinWorld(instance.world['builtin'])
    from horus.bench.worlds.gazebo import GazeboWorld

    return GazeboWorld(instance.world)
