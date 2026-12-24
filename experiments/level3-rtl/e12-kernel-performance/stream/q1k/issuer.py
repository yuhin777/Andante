"""Apply E8/E12 command checks to linked Q1K programs with successful waits."""

import re
import struct
import sys
from itertools import zip_longest
from pathlib import Path

repo, *cases = map(Path, sys.argv[1:])
sys.path.insert(0, str(repo / 'openbpu4/test/kernel'))
sys.path.insert(0, str(repo / 'experiments/level3-rtl/e12-kernel-performance/stream/fp8'))
from check_commands import expected as token
from check_issuer import commands
from check_issuer_fp8 import expected as fp8
from check_schedule import issuer, owner, split_contract, trace


def compare(actual, expected):
    for i, (event, goal) in enumerate(zip_longest(actual, expected)):
        if event is None or event[1] != goal:
            raise ValueError(f'Event {i} observed {event}, expected {goal}')


def check(case):
    fields = re.findall(r'^#define\s+(\w+)\s+(\d+)\s*$', (case / 'layout.h').read_text(), re.MULTILINE)
    layout = {k: int(v) for k, v in fields}
    batches = layout['HEAD_BATCHES']
    for mode in ('one_serial', 'one_mixed'):
        image = case / mode
        if layout['Q1K_CSA']:
            tiles = 10 * batches
            words = struct.unpack('<8192I', (image / 'code.bin').read_bytes())
            labels = {
                p[2]: int(p[0], 16)
                for line in (image / 'kernel.nm').read_text().splitlines()
                if len(p := line.split()) == 3 and p[1] == 'T'
            }
            qk, pv0, pv1 = split_contract()
            compare(trace(words, labels, tiles), issuer(tiles, qk, pv1))
            for tile in range(10):
                compare(trace(words, labels, tiles, tile), owner(tile, pv0, True))
        elif layout['Q1K_FP8']:
            glm = layout['GLM']
            tiles = (34 if glm else 32) * 2 * batches
            compare(commands(image, tiles), fp8(tiles, glm))
        else:
            tiles = (2048 + layout['WINDOW']) // 32 * 2 * batches
            compare(commands(image, tiles), token(tiles))
        print(f'PASS {case.name} {mode} issuer for {tiles} slabs per CTA', flush=True)


if not cases:
    raise SystemExit('usage: issuer.py REPO_ROOT CASE_DIR [CASE_DIR...]')
for case in cases:
    check(case)
