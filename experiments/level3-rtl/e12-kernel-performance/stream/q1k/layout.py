"""Compile-time layout for one suffix split into four-row tiles."""

import math
import struct

# Main heads, index heads, K, KV stride and excluded trailing window.
PROFILES = {
    'csa': (64, 64, 512, 37376, 0),
    'glm': (64, 32, 512, 528, 0),
    'mistral': (64, 32, 2048, 656, 0),
    'axk2': (64, 64, 2048, 656, 0),
    'ernie': (64, 64, 2048, 1152, 128),
    'kimi': (96, 32, 2048, 1152, 0),
    'dots3': (128, 64, 2048, 1152, 0),
}


def layout(profile, history, tiles=256):
    if not 8192 <= history <= 1048576 or history & (history - 1):
        raise ValueError('expected a power of two from 8 Ki through 1 Mi')
    if not 2 <= tiles <= 256:
        raise ValueError('expected 2..256 tiles for the overlapping schedules')
    heads, index, topk, stride, window = PROFILES[profile]
    csa = profile == 'csa'
    fp8 = profile in ('glm', 'mistral', 'axk2')
    token = not (csa or fp8)
    total = history // 256 if csa else history

    # Keep every prior case byte-compatible. At 1 Mi reserve 68 MiB for the
    # full K plane and 4 MiB for the shared token map, including the suffix.
    if history == 1048576:
        local, mapping, sink, local_kv, kv = 0x24400000, 0x24500000, 0x24900000, 0x24A00000, 0x25000000
    else:
        local, mapping, sink, local_kv, kv = 0x22800000, 0x22900000, 0x22B00000, 0x22C00000, 0x23000000
    image_bytes = (kv + total * stride + 0xFFFFF) & ~0xFFFFF
    qwidth = 512 if topk == 512 else 576
    slots = 128 if token else heads
    defs = {
        'HISTORY': history,
        'MAIN_HEADS': heads,
        'INDEX_HEADS': index,
        'INDEX_TOPK': topk,
        'HEAD_BATCHES': heads // 8,
        'REQUEST_COUNT': tiles,
        'SUFFIX_ROWS': 4,
        'Q_ROWS': 4 * tiles,
        'REQUEST_BYTES': '0x200000',
        'IMAGE_BYTES': hex(image_bytes),
        'DDR_BASE': '0x100000000',
        'INDEX_Q': '0x1000',
        'INDEX_IDS': '0x8000',
        'QUERY': '0x10000',
        'OUTPUT': '0xb0000',
        'LSE': '0x140000',
        'INDEX_K': '0x20000000',
        'LOCAL_MAP': hex(local),
        'GLOBAL_MAP': hex(mapping),
        'SINK': hex(sink),
        'LOCAL_KV': hex(local_kv),
        'GLOBAL_KV': hex(kv),
        'KV_STRIDE': stride,
        'GLOBAL_BYTES': stride * total,
        'QUERY_STRIDE': slots * qwidth * 2,
        'ROW_STRIDE': slots * 1024,
        'LIST': '0x0800e000',
        'LIVE_LIST': '0x0800d800',
        'WINDOW': window,
        'Q1K_CSA': int(csa),
        'Q1K_TOKEN': int(token),
        'Q1K_FP8': int(fp8),
    }
    if csa:
        defs.update(LOCAL_PAGES=32, LOCAL_BYTES=32 * stride, GLOBAL_PAGES=total)
    elif fp8:
        scale = 1 / math.sqrt({'glm': 256, 'mistral': 128, 'axk2': 192}[profile])
        defs.update(
            GLM=int(profile == 'glm'),
            MISTRAL=int(profile == 'mistral'),
            SCALE_BITS=hex(struct.unpack('<I', struct.pack('<f', scale))[0]),
            QUERY_WIDTH=qwidth,
            TILES=34 if profile == 'glm' else 32,
            LIST_SHIFT=11 if profile == 'glm' else 13,
            TOKEN_MASSES_64=1,
            CSA_K=topk,
        )
    else:
        hidden, rank, nope = {
            'dots3': (5120, 1024, 128),
            'kimi': (7168, 1536, 128),
            'ernie': (4096, 1024, 192),
        }[profile]
        defs.update(HIDDEN_WIDTH=hidden, Q_RANK=rank, NOPE=nope, VISITS=topk + window)
    defs['INDEX_KEYS(n)'] = '((n)/4)' if topk == 512 else '((n)-WINDOW)'
    return '#pragma once\n' + ''.join(f'#define {key} {value}\n' for key, value in defs.items())
