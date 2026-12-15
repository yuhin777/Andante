#!/usr/bin/env python3
"""Check the assembled warp-1 control flow against the V2 CSA descriptor contract.

Run after openbpu4/kernels/csa/assemble.sh, e.g. python3 check_issuer.py OUT 2. The interpreter
starts at the wrapper's tile-count load. It supplies successful phase waits
and command admission. No RTL timing, owner execution or data is simulated.
"""

import argparse
from itertools import zip_longest
from pathlib import Path
from struct import unpack


def mma(layout, a, b, d, *, accum, footer=0, scale=0):
    # References here are absolute TMEM columns. A is a byte offset for QK.
    ext = (layout << 18) | (5 << 12) | (footer << 3) | scale
    pv = layout in (4, 5)
    if pv:
        a = (a // 512 << 16) | (a % 512)
    rs1 = a | (d << 24) | ((ext >> 11) << 40)
    rs2 = b | ((2 if pv else 1) << 16) | ((3 if layout == 5 else 0) << 18)
    rs2 |= (int(pv) << 20) | (int(accum) << 21) | ((ext & 2047) << 40)
    return (0, 0, rs1, rs2)


def expected(tiles):
    for tile in range(tiles):
        yield (1, 4, 8, tile & 1)
        for batch in range(2):
            for t in range(0, 64, 16):
                for d in range(0, 512, 16):
                    a = 8192 * batch + 16 * d
                    row = 0x4000 + 640 * t
                    dst = 1536 * batch + t
                    if d < 448:
                        yield mma(1, a, row + d, dst, accum=d != 0,
                                  footer=(0xfa00 + 8 * t) // 128, scale=d // 64)
                    else:
                        yield mma(2, a, row + 512 + 2 * (d - 448), dst, accum=True)
            yield (0, 1, 9 + batch, 0)
        for batch in range(2):
            scratch = 1536 * batch
            for group in range(8):
                slot = group % 2
                yield (1, 4, (11, 13)[slot], group // 2 % 2)
                for t in range(0, 64, 32 if group < 7 else 16):
                    row = 0x4000 + 640 * t
                    for half in range(2):
                        if group < 7:
                            yield mma(5, scratch + 192 + 32 * slot + t // 4,
                                      row + 64 * group + 32 * half,
                                      scratch + 256 + 64 * slot + 32 * half, accum=t != 0)
                        else:
                            yield mma(4, scratch + 224 + t // 2,
                                      row + 512 + 64 * half,
                                      512 * (batch + 1) + 448 + 32 * half, accum=True)
                yield (0, 1, (3, 15)[slot], 0)


def signed(value, bits):
    sign = 1 << (bits - 1)
    return (value & (sign - 1)) - (value & sign)


def commands(image, tiles):
    iram = 0x80000000
    code = unpack('<8192I', (image / 'code.bin').read_bytes())
    syms = {s[2]: int(s[0], 16) for line in (image / 'kernel.nm').read_text().splitlines()
            if len(s := line.split()) == 3 and s[1] == 'T'}
    pc = syms['v2_issuer_entry']
    regs = {0: 0}  # No warp inherits the owner's GPRs.
    for _ in range(4096 * tiles):
        if not iram <= pc < iram + 32768 or pc % 4:
            raise ValueError(f'off-image PC {pc:#x}')
        insn = code[(pc - iram) // 4]
        op, rd, fn = insn & 127, (insn >> 7) & 31, (insn >> 12) & 7
        x, y, f7 = (insn >> 15) & 31, (insn >> 20) & 31, insn >> 25
        step, result = 4, None
        if op == 0x37:
            result = signed(insn & ~4095, 32)
        elif op == 0x6f:
            imm = (insn & 0xff000) | ((insn >> 20 & 1) << 11)
            imm |= ((insn >> 21 & 1023) << 1) | ((insn >> 31) << 20)
            step, result = signed(imm, 21), pc + 4
        elif op == 0x63 and fn in (0, 1):
            imm = ((insn >> 7 & 1) << 11) | (insn >> 7 & 30)
            imm |= ((insn >> 25 & 63) << 5) | ((insn >> 31) << 12)
            if (regs[x] != regs[y]) == fn:
                step = signed(imm, 13)
        elif op == 0x1b and fn == 0:
            result = signed(regs[x] + signed(insn >> 20, 12), 32)
        elif op == 0x13:
            a, b, sh = regs[x], signed(insn >> 20, 12), (insn >> 20) & 63
            result = {0: a + b, 1: a << sh, 4: a ^ b, 5: a >> sh, 6: a | b, 7: a & b}[fn]
        elif op == 0x33:
            a, b = regs[x], regs[y]
            result = {(0, 0): a + b, (0, 4): a ^ b, (0, 6): a | b, (1, 0): a * b}[f7, fn]
        elif op == 0x5b:
            if not rd:
                raise ValueError(f'unchecked command at {pc:#x}')
            yield pc, (f7, fn, regs[x], regs[y])
            result = int((f7, fn) == (1, 4))
        elif insn == 0x00e0007b and pc == syms['csa_issuer_done']:
            return
        else:
            raise ValueError(f'unexpected instruction {insn:#010x} at {pc:#x}')
        if result is not None and rd:
            regs[rd] = result & ((1 << 64) - 1)
        pc += step
    raise ValueError('issuer failed to exit')


def check(directory, batches):
    for name in ('nativeA', 'nativeB', 'attendA', 'attendB', 'mixed'):
        tiles = 10 * (batches // 2) * (1 if name.startswith('native') else 2)
        trace = commands(directory / name, tiles)
        for i, (got, want) in enumerate(zip_longest(trace, expected(tiles))):
            if got is None or got[1] != want:
                raise ValueError(f'{name} command {i}, observed {got}, expected {want}')
        print(f'PASS {name}, {tiles} tiles, {tiles * 328} Main MMA commands')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('head_batches', type=int, choices=(2, 4, 8))
    args = parser.parse_args()
    check(args.directory, args.head_batches)
