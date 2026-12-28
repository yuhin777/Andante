"""Audit the three single-launch images and prepared input before simulation."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[4] / 'openbpu4/test/kernel'))
from kernel_contract import BASE, MAIN, decode, require

IRAM = 32768
DONE = MAIN-4
LOOP = b'\x6f\0\0\0'
JOIN_LINES = (0x200, 0x240)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fixture(root, family, count):
    # Evaluate the selected branch of layout.h, including extended FP8 arenas.
    defs = subprocess.check_output(['cc', '-E', '-dM', '-x', 'c', '-'], cwd=root,
                                   input='#include "layout.h"\n', text=True)
    macros = dict(re.findall(r'^#define[ \t]+(\w+)[ \t]+(\S+)', defs, re.M))

    def number(key):
        return int(macros[key].rstrip('uUlL'), 0)

    kind = 'token' if 'WINDOW' in macros else 'fp8' if 'TILES' in macros else 'csa'
    paired = 'STREAM_RB' in macros
    require(family == kind and (not paired or family == 'csa'), 'Wrong layout family')
    size = number('REQUEST_BYTES')
    require(1 <= count <= 26 and count == number('REQUEST_COUNT') and number('SUFFIX_ROWS') == 4
            and number('DDR_BASE') == 1 << 32 and 640 <= number('INDEX_Q') < size
            and size % 128 == 0 and size*count <= 1 << 32, 'Invalid request layout')
    image = root / 'input.bin'
    require(image.stat().st_size == count*size, 'Input size does not match layout')
    poison = bytes([0xa5])*64
    digest = hashlib.sha256()
    with image.open('rb') as f:
        for req in range(count):
            for line in JOIN_LINES:
                f.seek(req*size + line)
                require(f.read(64) == poison, f'Unreserved join line request={req} at {line:#x}')
        f.seek(0)
        for data in iter(lambda: f.read(1 << 20), b''):
            digest.update(data)
    return dict(family=family, batch=count, stream_rb=paired, request_bytes=size,
                history=number('HISTORY'), heads=8*number('HEAD_BATCHES'),
                index_topk=number('INDEX_TOPK'), input_sha256=digest.hexdigest(),
                layout_sha256=sha((root/'layout.h').read_bytes()),
                join=dict(offsets=list(JOIN_LINES), checked_lines=2*count, line_sha256=sha(poison)))


def linked_text(elf, code, main):
    # Use the actual section length. A final intentional trap encodes as zero
    # and must still count towards the producer's 16 KiB capacity.
    require(elf[:6] == b'\x7fELF\x02\x01' and struct.unpack_from('<H', elf, 18)[0] == 243 and
            struct.unpack_from('<Q', elf, 24)[0] == BASE, 'Expected RV64 entry point')
    start, = struct.unpack_from('<Q', elf, 40)
    stride, n, names = struct.unpack_from('<HHH', elf, 58)
    sections = [struct.unpack_from('<IIQQQQIIQQ', elf, start+i*stride) for i in range(n)]
    symbols = sections[names][4]
    images = {}
    for offset, kind, flags, address, pos, length, *_ in sections:
        if flags & 2 and length:
            name = elf[symbols+offset:].split(b'\0', 1)[0].decode()
            require(kind == 1 and name not in images, f'Invalid allocated section {name}')
            images[name] = (address, elf[pos:pos+length])
    require(images.keys() == {'.text', '.done', '.attention'} and
            images['.done'] == (BASE+DONE, LOOP) and images['.attention'] == (BASE+MAIN, main),
            'Unexpected IRAM sections or completion loop')
    entry, text = images['.text']
    require(entry == BASE and 0 < len(text) <= DONE and len(text) % 4 == 0 and
            0 < len(main) <= IRAM-MAIN and len(main) % 4 == 0 and
            code == text.ljust(DONE, b'\0') + LOOP + main.ljust(IRAM-MAIN, b'\0'),
            'ELF overflow or IRAM contents differ from linked sections')
    return len(text)


def plan(arm, shape):
    b = shape['batch']
    if arm == 'mixed':
        return [1] + [3]*(b-1) + [2], b+1
    if arm == 'serial':
        return ([1, 2, 1]*b)[:-1], 3*b-1
    # Paired CSA consumes both rows in one CTA. Token re-enters a single
    # three-warp START site. The other Native shells unroll both row CTAs.
    sites = [3] if shape['stream_rb'] or shape['family'] == 'token' else [3, 3]
    return ((sites+[1])*b)[:-1], (2 if shape['stream_rb'] else 3)*b-1


def token_loop(words, site):
    targets = []
    for i, w in enumerate(words):
        if (w & 0x01fff07f) != 0x005de063:  # bltu s11,t0
            continue
        imm = ((w >> 7) & 30) | ((w >> 20) & 0x7e0) | ((w << 4) & 0x800)
        if w >> 31:
            imm -= 4096
        if words[i-1] == 0x00e0007b and 4*i+imm == 4*(site-1):
            targets.append(i)
    require(len(targets) == 1, f'Missing Native token row back edge at {site*4:#x}')


def audit_image(root, shape, name, main):
    directory = root / name
    files = {k: (directory/k).read_bytes() for k in ('kernel.elf', 'kernel.nm', 'main.bin', 'code.bin')}
    code = files['code.bin']
    require(files['main.bin'] == main, f'{name} differs from nativeA Main')
    used = linked_text(files['kernel.elf'], code, main)
    labels = {p[2]: int(p[0], 16)-BASE for l in files['kernel.nm'].decode().splitlines()
              if len(p := l.split()) == 3 and p[1] == 'T'}
    require(labels['_start'] == 0 and labels['done'] == DONE and
            all(0 <= labels[k] < used for k in ('v2_issuer_entry', 'csa_row_done')),
            f'{name} bad symbols')
    words = struct.unpack('<8192I', code)
    counts, sites, warps = Counter(), [], []
    for i, w in enumerate(words):
        if not w:
            continue
        try:
            op, _ = decode(w)
        except KeyError as e:
            raise ValueError(f'{name} unsupported instruction {w:#010x} at {BASE+4*i:#x}') from e
        counts[op] += 1
        if op == 'START_WARP':
            sites.append(i)
            if w == 0x00c0007b:
                warps.append(1)
            else:
                require(i and words[i-1] & 0xfffff == 0x293, f'{name} missing warp-count load')
                warps.append(words[i-1] >> 20)
    arm = name.removeprefix('one_')
    static, runtime = plan(arm, shape)
    require(warps == static and counts['END_WARP'] >= len(sites) and
            counts['AIDX_TRY_SUBMIT'] == int(arm != 'native'), f'{name} unexpected CTA plan {warps}')
    if arm == 'native' and shape['family'] == 'token':
        for site, n in zip(sites, warps):
            if n == 3:
                token_loop(words, site)
    return dict(sha256=sha(code), hashes={f: sha(data) for f, data in files.items()},
                producer_bytes=used, producer_free_bytes=DONE-used, main_bytes=len(main),
                main_free_bytes=IRAM-MAIN-len(main), static=counts, start_warps=warps,
                expected_ctas_per_hart=runtime, scan_rows=0 if arm == 'native' else 4*shape['batch'])


def audit(root, family, count):
    shape = fixture(root, family, count)
    main = (root/'nativeA/main.bin').read_bytes()
    reference = (root/'nativeA/code.bin').read_bytes()
    require(len(reference) == IRAM and main and reference[DONE:] == LOOP+main.ljust(IRAM-MAIN, b'\0'),
            'Invalid frozen Native reference')
    records = {n: audit_image(root, shape, n, main)
               for n in ('one_native', 'one_serial', 'one_mixed')}
    return dict(images=records, main=sha(main), nativeA_sha256=sha(reference), **shape)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('family', choices=('csa', 'token', 'fp8'))
    parser.add_argument('batch', type=int)
    args = parser.parse_args()
    print(json.dumps(audit(args.input, args.family, args.batch), indent=2, sort_keys=True))
