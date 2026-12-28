"""Interpret a linked Q1K shell on both harts with successful waits.

Each descriptor lane executes the shell independently. The simulator models
single-lane control stores and joins by checking their complete address/value
trace, with the peer flag available on the first poll. Main and the issuer
are ABI stubs. This check covers scheduling and addresses, not timing or data.
"""

import re
import struct
import sys
from pathlib import Path

repo, root = map(Path, sys.argv[1:])
sys.path.insert(0, str(repo / 'openbpu4/test/kernel'))
from check_issuer import signed
from kernel_contract import BASE, MAIN, decode

if not __debug__:
    raise RuntimeError('Run with assertions enabled')
fields = re.findall(
    r'^#define\s+(\w+)\s+(0x[\da-fA-F]+|\d+)\s*$', (root / 'layout.h').read_text(), re.MULTILINE
)
layout = {k: int(v, 0) for k, v in fields}
tiles = layout['REQUEST_COUNT']
topk = layout['INDEX_TOPK']
ddr, stride = layout['DDR_BASE'], layout['REQUEST_BYTES']
dest = layout['LIST' if layout['Q1K_CSA'] else 'LIVE_LIST']
if layout['Q1K_CSA']:
    slots, slabs = [3, 8, 9, 10, 11, 13, 14, 15, 12], 10 * layout['HEAD_BATCHES']
else:
    visits = layout['TILES'] if layout['Q1K_FP8'] else layout['VISITS'] // 32
    slots, slabs = [3, 8, 9, 11, 14, 12], 2 * visits * layout['HEAD_BATCHES']


def expected(mixed, hart, lane):
    def scan(j, warp):
        base = ddr + stride * j + 128 * hart
        return [('sd', 0x0800FF80 + d, base + d) for d in (lane * 8, lane * 8 + 64)] + [
            ('smem',),
            ('submit', warp, 0x0800FF80, 2 * j + hart),
        ]

    for j in range(tiles):
        base = ddr + j * stride
        if not mixed or j == 0:
            yield [('start', 1)] + scan(j, 0)
        overlap = mixed and j + 1 < tiles
        events = [('start', 2 + int(overlap))]
        if mixed:
            events.extend([('sw', 0x0800FF00, j * stride), ('smem',)])
        events.extend(('init', slot, 1) for slot in slots)
        events.append(('desc', base + layout['INDEX_IDS'], (topk // 4 << 16) | (topk // 32 << 6) | 6))
        for row in (2 * hart, 2 * hart + 1):
            events.extend(
                [('load', 6 << 16 | (dest & 65535), row * 4 * topk), ('wait',), ('main', base, row, lane)]
            )
        events.extend([('ready', 1, 12), ('issuer', slabs)])
        if overlap:
            events.extend([('ready', 2, 12), ('lwu', 0x0800FF00)] + scan(j + 1, 2))
        yield events
        if not mixed and j + 1 < tiles:
            line = base + 512 + 64 * hart
            yield [
                ('start', 1),
                ('gmem',),
                ('sw', line, 1),
                ('gmem',),
                ('lw', line ^ 64),
                ('sw', line ^ 64, 0xA5A5A5A5),
                ('gmem',),
            ]


def interpret(words, labels, hart, lane):
    events = []
    smem = {}

    def warp(wid, pc):
        regs = {0: 0}
        mask = 255
        for _ in range(512 * tiles):
            if pc == labels['done']:
                assert wid == 0 and not events
                return
            if pc == labels['csa_attention']:
                assert wid == 0 and regs[1] == labels['csa_row_done'] and mask == 255
                events.append(('main', regs[10], regs[11], regs[12]))
                pc, regs = regs[1], {0: 0, 8: regs[10], 9: regs[11]}
                continue
            if pc == labels['csa_issuer']:
                assert wid == 1
                events.append(('issuer', regs[10]))
                return
            assert BASE <= pc < BASE + MAIN - 4 and pc % 4 == 0
            word = words[(pc - BASE) // 4]
            op, _ = decode(word)
            rd, a, b = (word >> x & 31 for x in (7, 15, 20))
            imm, sh = signed(word >> 20, 12), word >> 20 & 63
            next_pc, value = pc + 4, None
            if op == 'LUI':
                value = signed(word & ~4095, 32)
            elif op == 'ADDI':
                value = regs[a] + imm
            elif op == 'ADDIW':
                value = signed(regs[a] + imm, 32)
            elif op == 'SLLI':
                value = regs[a] << sh
            elif op == 'SRLI':
                value = regs[a] >> sh
            elif op == 'ANDI':
                value = regs[a] & imm
            elif op == 'XORI':
                value = regs[a] ^ imm
            elif op == 'ADD':
                value = regs[a] + regs[b]
            elif op == 'SUB':
                value = regs[a] - regs[b]
            elif op == 'JAL':
                offset = (
                    (word & 0xFF000) | (word >> 9 & 0x800) | (word >> 20 & 0x7FE) | (word >> 11 & 0x100000)
                )
                value, next_pc = pc + 4, pc + signed(offset, 21)
            elif op == 'JALR':
                value, next_pc = pc + 4, (regs[a] + imm) & ~1
            elif op in ('BEQ', 'BNE'):
                offset = (word << 4 & 0x800) | (word >> 20 & 0x7E0) | (word >> 7 & 30) | (word >> 19 & 4096)
                if (regs[a] == regs[b]) == (op == 'BEQ'):
                    next_pc = pc + signed(offset, 13)
            elif op == 'LANE_ID':
                value = lane
            elif op == 'CSRR.MHARTID':
                value = hart
            elif op == 'CSRR.THREAD_BASEID':
                value = 8 * wid
            elif op == 'CSRW.SIMTMASK':
                mask = regs[a]
            elif op == 'START_WARP':
                assert wid == 0 and not events
                start, count = next_pc, max(1, regs[a])
                events.append(('start', count))
            elif op == 'END_WARP':
                assert mask == 255
                if wid:
                    return
                for helper in range(1, count):
                    yield from warp(helper, start)
                yield events.copy()
                smem.clear()
                events.clear()
                regs = {0: 0, 8: regs[8]}
            elif op == 'LD':
                value = regs[a] + imm  # use the DDR address as the data tag
            elif op in ('SW', 'SD'):
                addr = regs[a] + signed((word >> 25 << 5) | rd, 12)
                assert mask == (1 if op == 'SW' else 255)
                smem[addr] = regs[b] & (0xFFFFFFFF if op == 'SW' else (1 << 64) - 1)
                events.append((op.lower(), addr, smem[addr]))
            elif op in ('LW', 'LWU'):
                addr = regs[a] + imm
                events.append((op.lower(), addr))
                value = smem[addr] if op == 'LWU' else 1
            else:
                value = 0
                if op == 'BAR_INIT':
                    event = ('init', regs[a], regs[b])
                elif op == 'PHASE_TEST':
                    event = ('ready', wid, regs[a])
                elif op == 'TMA_DESC':
                    event = ('desc', regs[a], regs[b])
                elif op == 'TMA_ISSUE_1D':
                    event = ('load', regs[a], regs[b])
                elif op == 'WAIT_TMA':
                    event = ('wait',)
                elif op == 'FENCE.ASYNC.SMEM':
                    event = ('smem',)
                elif op == 'FENCE.GMEM':
                    event = ('gmem',)
                elif op == 'AIDX_TRY_SUBMIT':
                    event = ('submit', wid, regs[a], regs[b])
                else:
                    raise ValueError((hex(pc), op))
                events.append(event)
            if value is not None and rd:
                regs[rd] = value & ((1 << 64) - 1)
            pc = next_pc
        raise ValueError('Shell did not return')

    return list(warp(0, BASE))


main = (root / 'one_serial/main.bin').read_bytes()
for mode in ('serial', 'mixed'):
    directory = root / ('one_' + mode)
    code = (directory / 'code.bin').read_bytes()
    assert len(code) == 32768 and main == (directory / 'main.bin').read_bytes()
    assert code[MAIN - 4 :] == b'\x6f\0\0\0' + main.ljust(32768 - MAIN, b'\0')
    labels = {
        p[2]: int(p[0], 16)
        for line in (directory / 'kernel.nm').read_text().splitlines()
        if len(p := line.split()) == 3 and p[1] == 'T'
    }
    words = struct.unpack('<8192I', code)
    for i, word in enumerate(words):
        if word:
            _, roles = decode(word)
            if (
                BASE + MAIN <= BASE + 4 * i < labels['csa_issuer']
                and roles.startswith('x')
                and word >> 7 & 31 in (8, 9)
            ):
                assert (i * 4 - MAIN, word) in ((0, 0x50413), (4, 0x58493)), (
                    'Unexpected owner overwrite of s0 or s1'
                )
    for hart in range(2):
        for lane in range(8):
            got, want = interpret(words, labels, hart, lane), list(expected(mode == 'mixed', hart, lane))
            assert len(got) == len(want), (len(got), len(want))
            for i, pair in enumerate(zip(got, want)):
                assert pair[0] == pair[1], (mode, hart, lane, i, pair)
    print(
        f'PASS {mode} {len(got)} CTAs/hart, {2 * tiles} ordinals, {4 * tiles} rows, both harts and all descriptor lanes'
    )
