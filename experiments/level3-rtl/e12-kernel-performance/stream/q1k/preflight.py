"""Audit a single-request U250 case before loading it. No oracle code is imported."""

import argparse
import csv
import hashlib
import json
import math
import mmap
import re
import struct
import sys
from itertools import pairwise
from pathlib import Path

# E8 full-head Main and index widths, K, physical stride and index exclusion.
PROFILES = {
    'csa': (64, 64, 512, 37376, 0),
    'glm': (64, 32, 512, 528, 0),
    'mistral': (64, 32, 2048, 656, 0),
    'axk2': (64, 64, 2048, 656, 0),
    'ernie': (64, 64, 2048, 1152, 128),
    'kimi': (96, 32, 2048, 1152, 0),
    'dots3': (128, 64, 2048, 1152, 0),
}
BASE = 1 << 32
TILE = 2 << 20
ADDR = {
    'INDEX_Q': 0x1000,
    'INDEX_IDS': 0x8000,
    'QUERY': 0x10000,
    'OUTPUT': 0xB0000,
    'LSE': 0x140000,
    'INDEX_K': 0x20000000,
    'LOCAL_MAP': 0x22800000,
    'GLOBAL_MAP': 0x22900000,
    'SINK': 0x22B00000,
    'LOCAL_KV': 0x22C00000,
    'GLOBAL_KV': 0x23000000,
}
GUARD = b'\xa5'
CSV_FIELDS = ['row', 'context', 'live', 'first', 'last', 'cutoff_rank', 'cutoff_id']


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def layout(path, tiles, profile=None, history=None):
    # Accept numeric definitions only. The one function macro is audited literally.
    d = {}
    for line in path.read_text().splitlines():
        if not line.strip() or line.strip() == '#pragma once':
            continue
        m = re.fullmatch(r'#define\s+(\w+(?:\(n\))?)\s+(.+)', line)
        require(m is not None, f'unknown layout syntax {line!r}')
        name, value = m.groups()
        require(name not in d, f'duplicate {name}')
        d[name] = value.replace(' ', '') if name == 'INDEX_KEYS(n)' else int(value, 0)
    h, q = d['HISTORY'], 4 * tiles
    require(2 <= tiles <= 256, 'expected 2..256 four-row tiles')
    require(8192 <= h <= 1048576 and h & (h - 1) == 0, 'invalid context')
    require(history is None or h == history, 'case history differs from plan')
    signature = tuple(
        d[name] for name in ('MAIN_HEADS', 'INDEX_HEADS', 'INDEX_TOPK', 'KV_STRIDE', 'WINDOW')
    )
    match = [name for name, spec in PROFILES.items() if spec == signature]
    require(len(match) == 1, f'unknown full-head profile {signature}')
    p = match[0]
    require(profile is None or p == profile, 'case profile differs from plan')
    heads, index, k, stride, window = signature
    csa, token = p == 'csa', stride == 1152
    fp8 = not csa and not token
    width = 512 if k == 512 else 576
    slots = 128 if token else heads
    keys = h // 4 if k == 512 else h - window
    pages = h // 256 if csa else h
    addr = ADDR.copy()
    if h == 1048576:
        addr.update(
            LOCAL_MAP=0x24400000,
            GLOBAL_MAP=0x24500000,
            SINK=0x24900000,
            LOCAL_KV=0x24A00000,
            GLOBAL_KV=0x25000000,
        )
    size = (addr['GLOBAL_KV'] + stride * pages + 0xFFFFF) & ~0xFFFFF
    want = dict(
        addr,
        DDR_BASE=BASE,
        IMAGE_BYTES=size,
        REQUEST_BYTES=TILE,
        SUFFIX_ROWS=4,
        REQUEST_COUNT=tiles,
        Q_ROWS=q,
        HEAD_BATCHES=heads // 8,
        Q1K_CSA=int(csa),
        Q1K_TOKEN=int(token),
        Q1K_FP8=int(fp8),
        QUERY_STRIDE=2 * width * slots,
        ROW_STRIDE=1024 * slots,
        GLOBAL_BYTES=pages * stride,
        LIST=0x0800E000,
        LIVE_LIST=0x0800D800,
    )
    want['INDEX_KEYS(n)'] = '((n)/4)' if k == 512 else '((n)-WINDOW)'
    if csa:
        want.update(LOCAL_PAGES=32, LOCAL_BYTES=32 * stride, GLOBAL_PAGES=pages)
    elif fp8:
        scale = {'glm': 0x3D800000, 'mistral': 0x3DB504F3, 'axk2': 0x3D93CD3A}[p]
        want.update(
            GLM=int(p == 'glm'),
            MISTRAL=int(p == 'mistral'),
            QUERY_WIDTH=width,
            TILES=34 if k == 512 else 32,
            LIST_SHIFT=11 if k == 512 else 13,
            SCALE_BITS=scale,
            TOKEN_MASSES_64=1,
            CSA_K=k,
        )
    else:
        hidden, rank, nope = {
            'dots3': (5120, 1024, 128),
            'kimi': (7168, 1536, 128),
            'ernie': (4096, 1024, 192),
        }[p]
        want.update(VISITS=k + window, HIDDEN_WIDTH=hidden, Q_RANK=rank, NOPE=nope)
    for name, value in want.items():
        require(d.get(name) == value, f'{name} = {d.get(name)!r}, expected {value!r}')
    require(tiles * TILE <= d['INDEX_K'] and size <= BASE, 'DDR aperture overflow')
    # Physical copy ranges include head padding in the token profiles.
    regions = [
        (0, 256),
        (512, 128),
        (d['INDEX_Q'], 4 * 72 * index),
        (d['INDEX_IDS'], 16 * k),
        (d['QUERY'], 4 * d['QUERY_STRIDE']),
        (d['OUTPUT'], 4 * d['ROW_STRIDE']),
        (d['LSE'], 1024),
        (TILE, 0),
        (d['INDEX_K'], 1088 * (keys // 16)),
        (d['LOCAL_MAP'], h // 16),
        (d['GLOBAL_MAP'], 4 * pages),
        (d['SINK'], heads * 4),
        (d['LOCAL_KV'], d.get('LOCAL_BYTES', 0)),
        (d['GLOBAL_KV'], d['GLOBAL_BYTES']),
        (size, 0),
    ]
    for (start, length), (limit, _) in pairwise(regions):
        require(start % 64 == 0 and start + length <= limit, f'layout overlap at {start:#x}')
    return p, d


def programs(path):
    mains, boots, hashes = [], [], {}
    for mode in ('serial', 'mixed'):
        folder = path / ('one_' + mode)
        code = (folder / 'code.bin').read_bytes()
        main = (folder / 'main.bin').read_bytes()
        require(len(code) == 32768 and any(code[:0x4000]), f'{mode} invalid boot')
        require(code[0x4000:0x4004] == struct.pack('<I', 0x6F), f'{mode} invalid done PC')
        require(0 < len(main) <= 0x3FFC and len(main) % 4 == 0 and any(main), f'{mode} invalid Main extent')
        require(code[0x4004:] == main.ljust(0x3FFC, b'\0'), f'{mode} invalid Main placement')
        mains.append(main)
        boots.append(code[:0x4000])
        hashes[mode] = sha(code)
    require(mains[0] == mains[1], 'different Main programs')
    require(boots[0] != boots[1], 'identical schedule programs')
    return {'code_sha256': hashes, 'main_sha256': sha(mains[0]), 'main_bytes': len(mains[0])}


def maps(data, d):
    h, q = d['HISTORY'], d['Q_ROWS']
    csa = d['Q1K_CSA']
    count = h // 256 if csa else h
    start = d['GLOBAL_MAP']
    for i, (v,) in enumerate(struct.iter_unpack('<I', data[start : start + 4 * count])):
        require(v == (i ^ (i >> 1) if csa else i), f'global map entry {i}')
    if csa:
        # Check the union of every causal local window, including both partial pages.
        active = set()
        for i in range((h - q - 127) // 64, h // 64):
            (v,) = struct.unpack_from('<I', data, d['LOCAL_MAP'] + 4 * i)
            require(v == (5 * i + 3) % d['LOCAL_PAGES'] and v not in active, f'local page alias at {i}')
            active.add(v)
    if csa or d['WINDOW']:
        sink = data[d['SINK'] : d['SINK'] + d['MAIN_HEADS'] * 4]
        require(
            sink != GUARD * len(sink) and all(math.isfinite(x) for (x,) in struct.iter_unpack('<f', sink)),
            'uninitialized sink',
        )
    # Every physical page / token in this fixture has non-padding payload.
    base, stride = d['GLOBAL_KV'], d['KV_STRIDE']
    for i in range(base, base + d['GLOBAL_BYTES'], stride):
        if data[i : i + 64] == GUARD * 64:
            raise ValueError(f'empty global KV payload at {i:#x}')


def selections(path, rows):
    with path.open(newline='') as f:
        reader = csv.reader(f)
        require(next(reader, None) == CSV_FIELDS, 'unexpected selection CSV header')
        table = [tuple(map(int, record)) for record in reader]
    require(len(table) == rows, 'selection CSV row count')
    return table


def guard(data, offset, length):
    require(data[offset : offset + length] == GUARD * length, f'expected guard at {offset:#x}')


def unchanged(data, expected, changes):
    cursor = 0
    # Restrict temporary storage while comparing every byte outside the write set.
    for offset, length in sorted(changes) + [(len(data), 0)]:
        require(cursor <= offset, f'overlapping result spans at {offset:#x}')
        while cursor < offset:
            end = min(cursor + (4 << 20), offset)
            require(
                data[cursor:end] == expected[cursor:end],
                f'unexpected DDR mutation in [{cursor:#x}, {end:#x})',
            )
            cursor = end
        cursor += length


def rows(data, expected, table, d):
    h, q, k = d['HISTORY'], d['Q_ROWS'], d['INDEX_TOPK']
    heads, idx = d['MAIN_HEADS'], d['INDEX_HEADS']
    query_bytes = heads * (1024 if k == 512 else 1152)
    index_bytes = 72 * idx
    output_bytes = 1024 * heads
    ids_struct = struct.Struct(f'<{k}I')
    flags = 8 | (2 if idx == 64 else 0) | (1 if k == 2048 else 0)
    contexts = range(h - q + 1, h + 1)
    live = [(s // 4 if k == 512 else s - d['WINDOW']) for s in contexts]
    require(k <= live[0] and live[-1] <= (262144 if k == 512 else 1048576), 'invalid key count')
    pool = (live[-1] + 15) // 16
    require(pool <= 65536, 'key pool width')
    for block in range(pool):
        pos = d['INDEX_K'] + 1088 * block
        require(data[pos : pos + 64] != GUARD * 64, f'empty K group {block}')
    index_queries, queries, changes = set(), set(), []
    reads = 0
    for r in range(q):
        tile, local = divmod(r, 4)
        base = tile * TILE
        iq = base + d['INDEX_Q'] + local * index_bytes
        dest = base + d['INDEX_IDS'] + local * 4 * k
        mq = base + d['QUERY'] + local * d['QUERY_STRIDE']
        out = base + d['OUTPUT'] + local * d['ROW_STRIDE']
        if local == 0:
            guard(data, base + 512, 128)
        if local % 2 == 0:
            addr = base + 128 * (local // 2)
            desc = struct.pack(
                '<QQQIIII88x',
                BASE + iq,
                BASE + d['INDEX_K'],
                BASE + dest,
                pool,
                flags,
                live[r],
                live[r + 1],
            )
            require(data[addr : addr + 128] == desc, f'descriptor mismatch at rows {r}/{r + 1}')
            # 18 Q lines per 16 heads per row, 17 K lines per 16-key group.
            reads += 2 * 18 * (idx // 16) + 17 * ((max(live[r : r + 2]) + 15) // 16)
        for pos, length, seen in ((iq, index_bytes, index_queries), (mq, query_bytes, queries)):
            payload = data[pos : pos + length]
            require(GUARD * 64 not in payload, f'uninitialized query at {pos:#x}')
            seen.add(sha(payload))
        guard(data, dest, 4 * k)
        ids = ids_struct.unpack_from(expected, dest)
        require(
            ids[-1] < live[r] and all(a < b for a, b in pairwise(ids)),
            f'unordered or noncausal IDs, row {r}',
        )
        record = table[r]
        require(
            len(record) == 7 and record[:5] == (r, contexts[r], live[r], ids[0], ids[-1]),
            f'selection CSV disagreement, row {r}',
        )
        rank, cutoff = record[5:]
        require(
            0x00800000 <= rank <= 0xFF7FFFFF and rank != 0x7FFFFFFF and cutoff in ids,
            f'invalid cutoff, row {r}',
        )
        changes.append((dest, 4 * k))
        guard(data, out, d['ROW_STRIDE'])
        require(
            GUARD * 64 not in expected[out : out + output_bytes], f'unwritten active Main output, row {r}'
        )
        changes.append((out, output_bytes))
        if d['Q1K_CSA']:
            lse = base + d['LSE'] + local * 256
            guard(data, lse, 256)
            words = struct.unpack_from('<64I', expected, lse)
            require(
                all(w != 0xA5A5A5A5 and (w & 0x7F800000) != 0x7F800000 for w in words),
                f'missing or nonfinite LSE, row {r}',
            )
            changes.append((lse, 256))
    require(len(index_queries) == q and len(queries) == q, 'repeated query payloads')
    unchanged(data, expected, changes)
    return {
        'rows': q,
        'descriptors': q // 2,
        'first_context': contexts[0],
        'last_context': contexts[-1],
        'first_live': live[0],
        'last_live': live[-1],
        'unique_index_queries': len(index_queries),
        'unique_main_queries': len(queries),
        'expected_index_reads': reads,
        'pool_groups': pool,
        'expected_id_bytes': q * k * 4,
        'expected_output_bytes': q * output_bytes,
        'expected_lse_bytes': q * 256 if d['Q1K_CSA'] else 0,
    }


def audit(path, tiles, profile=None, history=None):
    name, d = layout(path / 'layout.h', tiles, profile, history)
    summary = programs(path)
    table = selections(path / 'selections.csv', d['Q_ROWS'])
    n = d['IMAGE_BYTES']
    for fn in ('input.bin', 'expected.bin'):
        require((path / fn).stat().st_size == n, f'{fn} byte count')
    with (
        (path / 'input.bin').open('rb') as inp,
        (path / 'expected.bin').open('rb') as exp,
        mmap.mmap(inp.fileno(), n, access=mmap.ACCESS_READ) as data,
        mmap.mmap(exp.fileno(), n, access=mmap.ACCESS_READ) as expected,
    ):
        maps(data, d)
        summary.update(rows(data, expected, table, d))
        summary.update(input_sha256=sha(data), expected_sha256=sha(expected))
    return dict(
        summary,
        profile=name,
        history=d['HISTORY'],
        tiles=tiles,
        batch=1,
        image_bytes=n,
        expected_ctas={'serial': 3 * tiles - 1, 'mixed': tiles + 1},
        main_heads=d['MAIN_HEADS'],
        index_heads=d['INDEX_HEADS'],
        k=d['INDEX_TOPK'],
    )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', type=Path)
    parser.add_argument('--tiles', type=int, default=256)
    parser.add_argument('--profile', choices=PROFILES)
    parser.add_argument('--history', type=int)
    args = parser.parse_args()
    try:
        print(json.dumps(audit(args.case, args.tiles, args.profile, args.history), sort_keys=True))
    except (ValueError, KeyError, OSError, csv.Error, struct.error) as exc:
        sys.exit(f'preflight failed for {args.case}: {exc}')
