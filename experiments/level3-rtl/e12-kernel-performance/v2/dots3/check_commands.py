#!/usr/bin/env python3
"""Check exact direct BF16 command words in all linked consumer images."""

import argparse
from itertools import zip_longest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[5] / 'test/openbpu4_v2/kernel'))
from check_issuer import commands


def expected(tiles):
    for tile in range(tiles):
        yield (1, 4, 8, tile % 2)
        for t in (0, 16):
            for d in range(0, 576, 16):
                x = (((2 << 7) | (9 << 1)) << 40) | (t << 24) | (16 * d)
                y = 0x4800 + 1152 * t + 2 * d
                yield (0, 0, x, y | (1 << 16) | (int(d > 0) << 21))
        yield (0, 1, 9, 0)
        yield (1, 4, 11, tile % 2)
        for t in (0, 16):
            for d in range(0, 512, 32):
                x = (((4 << 7) | (9 << 1)) << 40) | (2 << 33) | (d << 24) | (128 + t // 2)
                y = 0x4800 + 1152 * t + 2 * d
                yield (0, 0, x, y | (2 << 16) | (1 << 20) | (int(t > 0) << 21))
        yield (0, 1, 3, 0)


def check(directory):
    for name in ('nativeA', 'nativeB', 'attendA', 'attendB', 'mixed'):
        tiles = 64 if name.startswith('native') else 128
        for i, (got, want) in enumerate(zip_longest(commands(directory / name, tiles),
                                                   expected(tiles))):
            if got is None or got[1] != want:
                raise ValueError(f'{name} command {i}, observed {got}, expected {want}')
        print(f'PASS {name}, {tiles} BF16 slabs, {tiles * 104} Main MMA commands')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    check(parser.parse_args().directory)
