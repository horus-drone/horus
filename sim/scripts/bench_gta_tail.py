#!/usr/bin/env python3
"""Mirror complete GTA mod truth rows into a rescorable bench trial."""

from __future__ import annotations

import argparse
import json
import signal
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from horus.bench.worlds.base import TRUTH_FILES, write_world_meta
from horus.bench.worlds.gta import _metadata


def copy_lines(source: Path, dest: Path, offset: int) -> int:
    try:
        infile = source.open('rb')
    except FileNotFoundError:
        return offset  # The contacts stream can initially be absent.
    with infile:
        if infile.seek(0, 2) < offset:
            raise ValueError(f'append-only GTA truth stream was truncated: {source}')
        infile.seek(offset)
        with dest.open('ab') as outfile:
            while chunk := infile.read(256 * 1024):
                end = chunk.rfind(b'\n') + 1
                if not end:
                    if len(chunk) == 256 * 1024:
                        raise ValueError(f'GTA truth line exceeds 256 KiB: {source}')
                    break
                outfile.write(memoryview(chunk)[:end])
                offset += end
                if end < len(chunk):
                    infile.seek(offset)
    return offset


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('trial', type=Path)
    parser.add_argument('--world', required=True)
    parser.add_argument('--camera', required=True, type=json.loads)
    parser.add_argument('--actors', nargs='*', default=[])
    args = parser.parse_args(argv)
    running = True

    def stop(_signal, _frame) -> None:
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    write_world_meta(args.trial, _metadata(args.world, args.camera, args.source, args.actors))
    offsets = {name: 0 for name in TRUTH_FILES}
    for name in offsets:
        (args.trial / name).touch(exist_ok=False)
    while True:
        for name, offset in offsets.items():
            offsets[name] = copy_lines(args.source / name, args.trial / name, offset)
        if not running:
            return 0
        time.sleep(.1)


if __name__ == '__main__':
    raise SystemExit(main())
