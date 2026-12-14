#!/usr/bin/env python3
"""Check assembled two-warp overlap schedules with successful command responses.

Run python3 -B check_schedule.py OUT HEAD_BATCHES after assembling overlap or
combined. Follow W1 for its entire CTA and W0 from tile publication through
both PV batches for each tile of one cohort. Omit data, timing, translation
and the body of softmax. RTL replay checks their behavior and progress.
"""

import argparse
from itertools import zip_longest
from pathlib import Path
from struct import unpack

from check_issuer import expected, signed


def split_contract():
    """Each old issuer segment ends in a commit, including the two QKs."""
    parts, part = [], []
    for command in expected(1):
        part.append(command)
        if command[:2] == (0, 1):
            parts.append(part)
            part = []
    if part or len(parts) != 18 or parts[0][0] != (1, 4, 8, 0):
        raise ValueError('unexpected issuer contract')
    return parts[0][1:] + parts[1], [g[1:] for g in parts[2:10]], parts[10:]


def issuer(tiles, qk, pv1):
    for tile in range(tiles):
        p = tile & 1
        yield (1, 4, 8, p)
        yield from qk
        yield (1, 4, 10, p)
        yield (1, 4, 8, p ^ 1)
        yield ('softmax', 1536, 0x0800fe80)
        yield (1, 2, 8, 0)
        for group in pv1:
            yield from group


def owner(tile, pv0, ahead):
    p = tile & 1
    yield (1, 2, 8, 0)
    if ahead and tile < 9:
        yield ('map', tile+1)
    yield (1, 4, 9, p)
    yield ('softmax', 0, 0x0800fd00)
    for b in range(2):
        scratch, num, alpha = 1536*b, 512*(1+b), 0xfd20 + 384*b

        def prepare(g):
            yield (3, 2, (scratch+64) | ((scratch+128)<<11) | ((scratch+384)<<22),
                   (0x2edbe6ff<<32) | (g<<16) | 0xfa00)
            yield (0, 3, (3*b<<16) | 384, 0)

        def pack(g):
            yield (1, 6, 0, 0)
            yield (3, 3, (scratch+128) | ((scratch+192+32*(g%2))<<11),
                   (alpha+32) | ((g%2)<<20))

        def release(g):
            if b:
                yield (1, 2, (11, 13)[g%2], 0)
            else:
                yield ('self', g)
                yield from pv0[g]
                yield ('return', g)

        def done(g):
            return (1, 4, (3, 15)[g%2], g//2 % 2)

        def update(g):
            return (3, 4, (num+64*g) | ((scratch+256+64*(g%2))<<11), alpha | ((g%2)<<20))

        yield from prepare(0)
        yield from pack(0)
        if b:
            yield done(7)
            yield from release(0)
        yield from prepare(1)
        yield from pack(1)
        if not b:
            yield from prepare(2)
            yield ('init',)
            yield ('ready',)
            yield (1, 2, 8, 0)
            yield (1, 4, 10, p)
            yield from release(0)
        yield from release(1)
        for g in range(2, 7):
            if b or g > 2:
                yield from prepare(g)
            yield done(g-2)
            yield update(g-2)
            yield from pack(g)
            yield from release(g)
        yield (3, 4, num+448, alpha | (1<<19))
        yield done(5)
        yield update(5)
        yield (3, 3, (scratch+64) | ((scratch+224)<<11), 1<<19)
        yield done(6)
        yield from release(7)
        yield update(6)
        yield done(7) if b else (1, 4, 8, p)


def trace(code, syms, tiles, tile=None):
    """Run the integer subset of check_issuer plus lane ID and local returns."""
    w0 = tile is not None
    pc = syms['csa_tile_ready' if w0 else 'v2_issuer_entry']
    regs, parity = {0: 0}, {}
    if w0:
        regs.update({4: 0, 18: tile, 19: tile & 1})  # tp (lane 0), s2, s3
        parity[8] = tile & 1
    for _ in range(4096 if w0 else 4096*tiles):
        if not 0x80000000 <= pc < 0x80008000 or pc % 4:
            raise ValueError(f'off-image PC {pc:#x}')
        insn = code[(pc - 0x80000000)//4]
        if w0 and pc in (syms['csa_gather'], syms['csa_output']):
            target = syms['csa_gather' if tile < 9 else 'csa_output']
            if pc != target or regs[18] != tile+1 or regs[19] != ((tile & 1) ^ 1) or parity[8] != regs[19]:
                raise ValueError(f'bad next tile or slot-8 parity at {pc:#x}')
            return
        if w0 and pc == syms['csa_owner_begin']:
            yield pc, ('init',)
        if w0 and pc == syms['csa_owner_ready']:
            yield pc, ('ready',)
        if w0 and pc == syms['csa_self_issue']:
            yield pc, ('self', regs[20])
        if w0 and pc == syms['csa_self_return']:
            if insn != 0x000f0067:
                raise ValueError(f'expected jr t5 at {pc:#x}')
            yield pc, ('return', regs[20])
        op, rd, fn = insn & 127, (insn >> 7) & 31, (insn >> 12) & 7
        x, y, f7 = (insn >> 15) & 31, (insn >> 20) & 31, insn >> 25
        step, result = 4, None
        if op == 0x37:
            result = signed(insn & ~4095, 32)
        elif op == 0x6f:
            imm = (insn & 0xff000) | ((insn >> 20 & 1) << 11)
            imm |= ((insn >> 21 & 1023) << 1) | ((insn >> 31) << 20)
            step, result = signed(imm, 21), pc + 4
            if rd == 29 and pc + step == syms['csa_softmax']:
                yield pc, ('softmax', regs[23], regs[2])
                for clobber in (5, 6, 7, 10, 11, 12, 13, 20, 21, 22, 26, 28, 30, 31):
                    regs.pop(clobber, None)
                step = 4
            elif w0 and rd == 30 and pc + 4 == syms.get('csa_next_ready'):
                # The non-relaxed gather starts with a conditional branch,
                # jal t5 to the translator, and a jump over its body.
                gather = syms['csa_gather']
                first_call = code[(gather-0x80000000)//4+1]
                if pc + step != gather + 12 or first_call != 0x00800f6f:  # jal t5, +8
                    raise ValueError(f'wrong translation target at {pc:#x}')
                yield pc, ('map', regs[18])
                step = 4  # Opaque optional map translation in the combined image.
        elif insn in (0x000e8067, 0x000f0067):  # jr t4 or jr t5
            step = regs[x] - pc
        elif op == 0x63 and fn in (0, 1):
            imm = ((insn >> 7 & 1) << 11) | (insn >> 7 & 30)
            imm |= ((insn >> 25 & 63) << 5) | ((insn >> 31) << 12)
            if (regs[x] != regs[y]) == fn:
                step = signed(imm, 13)
        elif op == 0x1b and fn == 0:
            result = signed(regs[x] + signed(insn >> 20, 12), 32)
        elif op == 0x13:
            a, b, sh = regs[x], signed(insn >> 20, 12), (insn >> 20) & 63
            result = {0: a+b, 1: a<<sh, 4: a^b, 5: a>>sh, 6: a|b, 7: a&b}[fn]
        elif insn == 0xc0000233:  # lane ID into tp
            result = 0
        elif op == 0x33:
            a, b = regs[x], regs[y]
            result = {(0, 0): a+b, (32, 0): a-b, (0, 4): a^b, (0, 6): a|b, (1, 0): a*b}[f7, fn]
        elif op == 0x5b:
            if not rd:
                raise ValueError(f'unchecked command at {pc:#x}')
            a, b = regs[x], regs[y]
            yield pc, (f7, fn, a, b)
            result = 0
            if (f7, fn) == (1, 4):
                result, parity[a] = 1, b ^ 1  # successful wait observes a flip
            elif (f7, fn) == (1, 2):
                result = parity.get(a, 0)  # successful arrival returns old parity
                parity[a] = result ^ 1
        elif w0 and ((op == 0x53 and f7 in (0x78, 0x0c)) or (op == 0x27 and fn == 2)):
            pass  # FMV.W.X, FDIV.S and FSW cannot write descriptor GPRs.
        elif not w0 and insn == 0x00e0007b and pc == syms['csa_issuer_done']:
            return
        else:
            raise ValueError(f'unexpected instruction {insn:#010x} at {pc:#x}')
        if result is not None and rd:
            regs[rd] = result & ((1 << 64) - 1)
        pc += step
    raise ValueError('schedule failed to exit')


def check(directory, batches):
    qk, pv0, pv1 = split_contract()
    for name in ('nativeA', 'nativeB', 'attendA', 'attendB', 'mixed'):
        folder = directory / name
        code = unpack('<8192I', (folder / 'code.bin').read_bytes())
        syms = {s[2]: int(s[0], 16) for line in (folder / 'kernel.nm').read_text().splitlines()
                if len(s := line.split()) == 3 and s[1] == 'T'}
        tiles = 10 * (batches // 2) * (1 if name.startswith('native') else 2)
        for tile in [None, *range(10)]:
            target = issuer(tiles, qk, pv1) if tile is None else owner(tile, pv0, 'csa_next_map' in syms)
            actual = trace(code, syms, tiles, tile)
            for i, (got, want) in enumerate(zip_longest(actual, target)):
                if got is None or got[1] != want:
                    who = 'W1' if tile is None else f'W0 tile {tile}'
                    info = f'{got[1]} at {got[0]:#x}' if got else 'end of stream'
                    raise ValueError(f'{name} {who} event {i}, observed {info}, expected {want}')
        print(f'PASS {name}, W1 {tiles} tiles, W0 10 tile positions, '
              'per tile 256 QK + 36 self PV + 36 peer PV')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('head_batches', type=int, choices=(2, 4, 8))
    args = parser.parse_args()
    check(args.directory, args.head_batches)
