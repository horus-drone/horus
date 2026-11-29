"""Backend-neutral actor assets and origin-aligned GTA bench spots."""

from dataclasses import dataclass
from pathlib import Path

from horus.bench.spec import _id, _integer, _mapping, _number, _read, _sequence, _text

BENCH = Path(__file__).resolve().parents[2] / 'bench'
SURVEY_ORIGIN = (195, -933, 0)


@dataclass(frozen=True, slots=True)
class GtaAsset:
    kind: str
    model: str
    components: tuple[tuple[int, int, int], ...] | None = None
    color: tuple[int, int] | None = None


@dataclass(frozen=True, slots=True)
class CatalogEntry:
    gazebo: str | None
    gta: GtaAsset | None
    description: str


@dataclass(frozen=True, slots=True)
class Spot:
    x: float
    y: float
    heading_deg: float
    z: float | None
    split: str
    description: str
    radius_m: float


def _integers(raw, field: str, count: int) -> tuple[int, ...]:
    parts = _sequence(raw, field)
    if len(parts) != count:
        raise ValueError(f'{field} must have {count} entries')
    return tuple(_integer(part, field) for part in parts)


def _gta_asset(raw, field: str) -> GtaAsset:
    raw = _mapping(raw, field, keys={'kind', 'model', 'components', 'color'}, required=('kind', 'model'))
    kind = _text(raw['kind'], f'{field}.kind', ('ped', 'vehicle', 'prop'))
    components = color = None
    if 'components' in raw:
        if kind != 'ped':
            raise ValueError(f'{field}.components requires a ped')
        components = tuple(_integers(row, f'{field}.components', 3)
                           for row in _sequence(raw['components'], f'{field}.components'))
        if any(component > 11 for component, _, _ in components) or len({row[0] for row in components}) != len(components):
            raise ValueError(f'{field}.components requires distinct component ids from 0 to 11')
    if 'color' in raw:
        if kind != 'vehicle':
            raise ValueError(f'{field}.color requires a vehicle')
        color = _integers(raw['color'], f'{field}.color', 2)
        if any(index > 159 for index in color):
            raise ValueError(f'{field}.color indices must be 0 to 159')
    return GtaAsset(kind, _id(raw['model'], f'{field}.model'), components, color)


def load_catalog(path: Path | None = None) -> dict[str, CatalogEntry]:
    result = {}
    for ident, value in _read(Path(path) if path is not None else BENCH / 'actors.yaml').items():
        _id(ident, 'catalog id')
        value = _mapping(value, ident, keys={'gazebo', 'gta', 'description'}, required=('description',))
        if 'gazebo' not in value and 'gta' not in value:
            raise ValueError(f'{ident} requires at least one backend')
        result[ident] = CatalogEntry(
            _id(value['gazebo'], f'{ident}.gazebo') if 'gazebo' in value else None,
            _gta_asset(value['gta'], f'{ident}.gta') if 'gta' in value else None,
            _text(value['description'], f'{ident}.description'),
        )
    return result


def load_spots(path: Path | None = None) -> dict[str, Spot]:
    result = {}
    origins = set()
    keys = {'x', 'y', 'heading_deg', 'z', 'split', 'description', 'radius_m'}
    for ident, value in _read(Path(path) if path is not None else BENCH / 'gta_spots.yaml').items():
        _id(ident, 'spot id')
        value = _mapping(value, ident, keys=keys, required=tuple(sorted(keys)))
        x, y, heading = (_number(value[key], f'{ident}.{key}') for key in ('x', 'y', 'heading_deg'))
        if heading or (x - SURVEY_ORIGIN[0]) % 5 or (y - SURVEY_ORIGIN[1]) % 5:
            raise ValueError(f'{ident} requires heading 0 and 5 m offsets from the survey origin')
        if (x, y) in origins:
            raise ValueError(f'{ident} repeats a spot origin')
        origins.add((x, y))
        result[ident] = Spot(x, y, heading, None if value['z'] is None else _number(value['z'], f'{ident}.z'),
                            _text(value['split'], f'{ident}.split', ('smoke', 'dev', 'calibration', 'test')),
                            _text(value['description'], f'{ident}.description'),
                            _number(value['radius_m'], f'{ident}.radius_m', low=60))
    return result
