"""Build the GTA height map into data/maps/gta/heights/ from a HorusGta survey (map.heights_path).

The survey comes from the mod (``gta/horus_mod/README.md`` "Survey"), fetched to this machine:
    scripts/koko/gta_survey.sh fetch SURVEY_DIR
    python scripts/maps/build_gta_heights.py SURVEY_DIR [--out DIR]

``horus.maps.heights.build_height_directory`` checks every tile and writes ``index.json`` and
gzipped ``<x>_<y>.bin.gz`` tiles. With ``--origin X,Y,0`` the same survey cells are re-tiled
around a new origin aligned with the original 5 m grid. data/ is gitignored and
rsync to Koko leaves it out: copy the directory to Koko's checkout by hand. The heights are measured
in Rockstar's game: local research use only, never committed or redistributed.
"""

from __future__ import annotations

import argparse
import configparser
import json
import math
import sys
import tempfile
from array import array
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from horus.maps.heights import (  # noqa: E402
    HEADER, MAGIC, NO_HIT, SURVEY_FORMAT, TILE_M, TILE_VERSION, UNSURVEYED, HeightError,
    build_height_directory, decode_survey_tile,
)


def read_origin(ini: Path) -> tuple[float, float, float]:
    """``HorusGta.ini [origin]`` x, y, heading_deg (comments after ';' ignored)."""
    parser = configparser.ConfigParser(inline_comment_prefixes=(";", "#"))
    parser.read(ini, encoding="utf-8")
    section = parser["origin"]
    return float(section["x"]), float(section["y"]), float(section.get("heading_deg", "0") or 0)


def parse_origin(value: str) -> tuple[float, float, float]:
    try:
        x, y, heading = map(float, value.split(','))
        if not all(map(math.isfinite, (x, y, heading))):
            raise ValueError
    except ValueError as exc:
        raise argparse.ArgumentTypeError('expected finite X,Y,HEADING') from exc
    return x, y, heading


def build_rebased_heights(survey: Path, out: Path, origin: tuple[float, float, float]) -> dict:
    """Translate checked GTA survey cells, retaining their absolute measured elevations."""
    try:
        meta = json.loads((survey / 'survey.json').read_text(encoding='utf-8'))
        old = tuple(float(meta['origin'][key]) for key in ('x', 'y', 'heading_deg'))
        cell_m, n = float(meta['cell_m']), int(meta['cells_per_side'])
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise HeightError(f'{survey / "survey.json"}: {exc}') from exc
    if meta.get('format') != SURVEY_FORMAT or meta.get('version') != 1:
        raise HeightError('expected a version 1 GTA height survey')
    if (cell_m != 5 or n <= 0 or n * cell_m != TILE_M or float(meta['tile_m']) != TILE_M
            or origin[2] or old[2] or (origin[0] - old[0]) % 5 or (origin[1] - old[1]) % 5):
        raise HeightError('spot height origin requires heading 0 and offsets aligned with the survey 5 m grid')
    if origin == old:
        return build_height_directory(survey, out, origin)
    dx, dy = int((origin[0] - old[0]) / cell_m), int((origin[1] - old[1]) / cell_m)
    tiles: dict[tuple[int, int], array] = {}
    for path in sorted(survey.glob('*.bin')):
        (x, y), tile_n, tile_cell, heights = decode_survey_tile(path.read_bytes())
        if path.name != f'{x}_{y}.bin' or (tile_n, tile_cell) != (n, cell_m):
            raise HeightError(f'{path.name} does not belong to this survey')
        x0, x_local = divmod(x * n - dx, n)
        parts = ((x0, x_local, n - x_local), (x0 + 1, 0, x_local)) if x_local else ((x0, 0, n),)
        for row in range(n):
            yy, local_row = divmod(y * n + row - dy, n)
            start = row * n
            for xx, col, length in parts:
                key = (xx, yy)
                if key not in tiles:
                    tiles[key] = array('h', [UNSURVEYED]) * (n * n)
                dest = local_row * n + col
                tiles[key][dest:dest + length] = heights[start:start + length]
                start += length
    if (0, 0) not in tiles or tiles[0, 0][0] in (NO_HIT, UNSURVEYED):
        raise HeightError('new origin has no measured height; survey the spot before building its maps')
    meta['origin'] = dict(zip(('x', 'y', 'heading_deg'), origin))
    meta['home_ground_z'] = tiles[0, 0][0] / 10.0
    meta['box'] = [float(value) - (dy if i % 2 == 0 else dx) * cell_m
                   for i, value in enumerate(meta['box'])]
    with tempfile.TemporaryDirectory() as staging:
        folder = Path(staging)
        (folder / 'survey.json').write_text(json.dumps(meta), encoding='utf-8')
        for (x, y), cells in tiles.items():
            missing = cells.count(UNSURVEYED)
            if missing == len(cells):
                continue
            hits = len(cells) - cells.count(NO_HIT) - missing
            raw = HEADER.pack(MAGIC, TILE_VERSION, n, x, y, cell_m, hits)
            if sys.byteorder != 'little':
                cells.byteswap()
            (folder / f'{x}_{y}.bin').write_bytes(raw + cells.tobytes())
        return build_height_directory(folder, out, origin)


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("survey", type=Path, help="survey folder (survey.json, <x>_<y>.bin, optional progress.json)")
    parser.add_argument("--out", type=Path, default=root / "data/maps/gta/heights", help="height directory")
    parser.add_argument("--ini", type=Path, default=root / "gta/horus_mod/HorusGta.ini", help="HorusGta.ini with [origin]")
    parser.add_argument("--origin", type=parse_origin, metavar="X,Y,HEADING", help="rebase onto the 5 m survey grid")
    args = parser.parse_args()
    try:
        index = (build_height_directory(args.survey, args.out, read_origin(args.ini)) if args.origin is None
                 else build_rebased_heights(args.survey, args.out, args.origin))
    except HeightError as exc:
        sys.exit(f"build_gta_heights: {exc}")
    summary = {key: index[key] for key in ("version", "cell_m", "bounds", "home_ground_z", "coverage", "bytes")}
    print(json.dumps(summary, indent=1))
    print(f"wrote {len(index['tiles'])} tiles to {args.out}")


if __name__ == "__main__":
    main()
