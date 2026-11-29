"""WorldAdapter registry and built-in simulator/hardware adapters."""

from __future__ import annotations

from typing import Callable

from horus.worlds.base import (
    WorldAdapter,
    WorldCapabilities,
    WorldContext,
    WorldEndpoints,
    WorldHealth,
)
from horus.worlds.builtin import BuiltinMuJoCoAdapter, builtin_sim_config
from horus.worlds.gazebo import GazeboAdapter
from horus.worlds.gta import GtaAdapter
from horus.worlds.real_drone import RealDroneAdapter

AdapterFactory = Callable[[], WorldAdapter]


class WorldAdapterRegistry:
    """Registry mapping session mode keys to `WorldAdapter` factories."""

    def __init__(self) -> None:
        self._factories: dict[str, AdapterFactory] = {}

    def register(self, mode: str, factory: AdapterFactory) -> None:
        """Register or override a `WorldAdapter` factory for `mode`."""
        key = str(mode).strip().lower()
        if not key:
            raise ValueError("adapter mode must be a non-empty string")
        self._factories[key] = factory

    def get(self, mode: str) -> AdapterFactory | None:
        return self._factories.get(str(mode).strip().lower())

    def create(self, mode: str) -> WorldAdapter:
        key = str(mode).strip().lower()
        factory = self._factories.get(key)
        if factory is None:
            raise ValueError(f"unsupported session mode {mode!r}")
        return factory()

    def modes(self) -> list[str]:
        return sorted(self._factories)

    def list_capabilities(self) -> list[WorldCapabilities]:
        return [self._factories[m]().capabilities() for m in self.modes()]


def default_world_registry() -> WorldAdapterRegistry:
    """Build a fresh registry populated with HORUS's standard world adapters."""
    registry = WorldAdapterRegistry()
    registry.register("builtin_sim", BuiltinMuJoCoAdapter)
    registry.register("gazebo", GazeboAdapter)
    registry.register("gta", GtaAdapter)
    registry.register("real_drone", RealDroneAdapter)
    return registry


_DEFAULT_REGISTRY = default_world_registry()


def register_adapter(mode: str, factory: AdapterFactory) -> None:
    _DEFAULT_REGISTRY.register(mode, factory)


def get_adapter(mode: str) -> AdapterFactory | None:
    return _DEFAULT_REGISTRY.get(mode)


def create_adapter(mode: str) -> WorldAdapter:
    return _DEFAULT_REGISTRY.create(mode)


def list_adapters() -> list[WorldCapabilities]:
    return _DEFAULT_REGISTRY.list_capabilities()


__all__ = [
    "AdapterFactory",
    "BuiltinMuJoCoAdapter",
    "GazeboAdapter",
    "GtaAdapter",
    "RealDroneAdapter",
    "WorldAdapter",
    "WorldAdapterRegistry",
    "WorldCapabilities",
    "WorldContext",
    "WorldEndpoints",
    "WorldHealth",
    "builtin_sim_config",
    "create_adapter",
    "default_world_registry",
    "get_adapter",
    "list_adapters",
    "register_adapter",
]
