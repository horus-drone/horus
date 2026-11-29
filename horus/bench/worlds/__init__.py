"""HORUS-Bench Test world backends."""

from horus.bench.spec import Instance
from horus.bench.worlds.base import WorldBackend


def backend_for(instance: Instance) -> WorldBackend:
    if instance.backend == 'gta':
        from horus.bench.worlds.gta import GtaWorld

        return GtaWorld(instance.world['gta'])
    from horus.bench.worlds.gazebo import GazeboWorld

    return GazeboWorld(instance.world)
