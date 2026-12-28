"""Add one-launch token programs to a fixture produced by stream/token/build.sh."""
import argparse
from itertools import zip_longest
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE = Path(__file__).resolve().parent
DEVICE = HERE.parents[5] / 'openbpu4'
COMMON = DEVICE / 'kernels/common'
sys.path.insert(0, str(DEVICE / 'test/kernel'))
from kernel_contract import MAIN, decode, require
from check_commands import commands, expected


def producer():
    """Rebase the original Native producer's three addresses on the CTA's gp."""
    source = (COMMON / 'producer.S').read_text()
    for reg, offset in (('s2', 'INDEX_K + 1024'), ('t1', 'INDEX_Q'), ('t1', 'INDEX_K')):
        before = f'    li {reg}, (ddr + {offset})'
        require(source.count(before) == 1, f'unexpected producer address for {offset}')
        source = source.replace(before, f'    li {reg}, ({offset})\n    add {reg}, {reg}, gp')
    source = source.replace('.equ ddr, (DDR_BASE + REQUEST*REQUEST_BYTES)', '')
    require(not re.search(r'\bddr\b', source), 'unexpected static producer address')
    return source


def verify(out, count, slabs, reference):
    native = out.name == 'one_native'
    mixed = out.name == 'one_mixed'
    code = (out / 'code.bin').read_bytes()
    main = (out / 'main.bin').read_bytes()
    require(len(code) == 32768 and code[MAIN-4:MAIN] == b'\x6f\0\0\0',
            'invalid IRAM image or completion loop')
    require(main and main == reference and code[MAIN:] == main.ljust(32768-MAIN, b'\0'),
            'different Main from the original Native fixture')
    words = struct.unpack('<8192I', code)
    starts, submits = [], 0
    for i, word in enumerate(words):
        if not word:
            continue
        name, _ = decode(word)
        if name == 'START_WARP':
            if word == 0x00c0007b:
                starts.append(1)
            else:
                require(i and words[i-1] & 0xfffff == 0x293, 'missing warp-count load')
                starts.append(words[i-1] >> 20)
        submits += name == 'AIDX_TRY_SUBMIT'
    # Each Native three-warp site loops over two rows. The two Folded
    # programs share one descriptor submission routine across all scans.
    if native:
        plan = [3, 1] * (count-1) + [3]
    elif mixed:
        plan = [1] + [3] * (count-1) + [2]
    else:
        plan = [1, 2, 1] * (count-1) + [1, 2]
    require(starts == plan and submits == int(not native), f'unexpected CTA sites {starts}')
    tiles = slabs if native else 2 * slabs
    for i, (got, want) in enumerate(zip_longest(commands(out, tiles), expected(tiles))):
        require(got is not None and got[1] == want, f'wrong BF16 issuer command {i}')
    print(f'PASS {out.name} shared Main, {len(starts)} CTA sites, {tiles} BF16 slabs per Main CTA')


def build(root):
    layout = root / 'layout.h'
    text = layout.read_text()

    def value(macro):
        field, = re.findall(rf'^#define\s+{macro}\s+(\d+)\s*$', text, re.M)
        return int(field)

    count = value('REQUEST_COUNT')
    slabs = (value('INDEX_TOPK') + value('WINDOW')) // 32 * value('HEAD_BATCHES')
    local = int('#define LOCAL_SCORE_OFFSET ' in text)
    src = root / 'src'
    reference = (root / 'nativeA/main.bin').read_bytes()
    prefix = os.environ.get('CROSS_COMPILE', 'riscv64-unknown-elf-')
    flags = ['-march=rv64imafd_zicsr', '-mabi=lp64d', '-mcmodel=medany', '-mno-relax',
             '-nostdlib', '-nostartfiles', '-fno-pie', '-no-pie', '-static',
             '-DCSA_K=2048', '-DWORKERS=2', '-I', HERE, '-I', root, '-include', layout,
             f'-DCSA_TOPK_12K={local}', f'-DCSA_SMEM_SCORES={local}', f'-DCSA_HIST4={local}',
             f'-Wl,--build-id=none,--no-relax,-T,{COMMON / "kernel.ld"}']
    with TemporaryDirectory() as temp:
        rebased = Path(temp) / 'producer.S'
        rebased.write_text(producer())
        for arm in ('native', 'serial', 'mixed'):
            native = arm == 'native'
            out = root / ('one_' + arm)
            out.mkdir()
            files = [HERE / 'boot.S', src / 'attention.S']
            if native:
                files.extend([rebased, src / 'topk.S'])
            elf = out / 'kernel.elf'
            subprocess.run([prefix + 'gcc', *flags, f'-DNATIVE={int(native)}',
                            f'-DMIXED={int(arm == "mixed")}', *files, '-o', elf], check=True)
            with (out / 'kernel.nm').open('w') as nm:
                subprocess.run([prefix + 'nm', '-n', elf], stdout=nm, check=True)
            subprocess.run([prefix + 'objcopy', '-O', 'binary', '--pad-to', '0x80008000',
                            elf, out / 'code.bin'], check=True)
            subprocess.run([prefix + 'objcopy', '-O', 'binary', '--only-section=.attention',
                            elf, out / 'main.bin'], check=True)
            verify(out, count, slabs, reference)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    build(parser.parse_args().directory.resolve())
