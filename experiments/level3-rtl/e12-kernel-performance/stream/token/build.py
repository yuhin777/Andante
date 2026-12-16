"""Generate BF16 stream fixtures from unchanged E12 kernel and oracle sources."""
import argparse
from itertools import zip_longest
from os import environ
from pathlib import Path
from shutil import copyfile
from string import ascii_uppercase
from subprocess import run
import sys

HERE = Path(__file__).resolve().parent
DEVICE = HERE.parents[4] / 'openbpu4'
COMMON = DEVICE / 'kernels/common'
BASE = DEVICE / 'sim/dots3'
sys.path.insert(0, str(DEVICE / 'test/kernel'))
import kernel_contract
from check_commands import expected, commands

# Hidden, rank, nonrotary Q, index heads, Main heads, separate local window.
SHAPES = {
    'dots3': (5120, 1024, 128, 64, 128, 0),
    'kimi': (7168, 1536, 128, 32, 96, 0),
    'ernie': (4096, 1024, 192, 64, 64, 128),
}


def regions(history, requests):
    # Keep the established addresses through 32 Ki. Longer histories use
    # dense, disjoint allocations in one XRT aperture for all requests.
    if history <= 32768:
        wide = int(history > 16384)
        return (0x2000000 << wide, 0x120000 << wide, 16 + wide, 0x160000 << wide,
                0x180000 << wide, 0x200000 << wide, 0x1500000 << wide, 0x1600000 << wide)

    def align(n, size=65536):
        return (n + size - 1) // size * size

    scores = align(0x10000 + history * 68)
    log2 = (history * 4 - 1).bit_length()
    ids = scores + (4 << log2)
    mapping = ids + 4 * 2048 * 4
    kv = align(mapping + history * 4 + 128 * 4)
    query = align(kv + history * 1152)
    output = query + 0x100000
    arena = align(output + 4 * 128 * 1024, 2 << 20)
    if requests * arena > 1 << 32:
        raise ValueError('Independent requests exceed one 4 GiB DDR aperture')
    return arena, scores, log2, ids, mapping, kv, query, output


def setup(out, profile, history, requests, heads, scores='auto'):
    hidden, rank, nope, index, total, window = SHAPES[profile]
    if not (2048 + window < history <= 524288 and history % 64 == 0):
        raise ValueError('Expected a multiple of 64 with a genuine Top-2048 cutoff, at most 512 Ki')
    board = environ.get('OB4_BOARD', '0')
    if board not in ('0', '1'):
        raise ValueError('OB4_BOARD must be 0 or 1')
    if not (0 < heads <= total and heads % 8 == 0 and 1 <= requests <= 26):
        raise ValueError('Expected complete M8 groups and 1 through 26 requests')
    if scores == 'auto':
        scores = 'smem' if history - window <= 8192 else 'ddr'
    if scores not in ('ddr', 'smem') or (scores == 'smem' and history - window > 8192):
        raise ValueError('TOKEN_SCORES must be auto, ddr or a fitting smem profile')
    arena, score_base, log2, ids, mapping, kv, query, output = regions(history, requests)
    out.mkdir(parents=True, exist_ok=True)
    src = out / 'src'
    src.mkdir()
    for name in ('main.S', 'attention.S'):
        copyfile(DEVICE / 'kernels/dots3' / name, src / name)
    for name in ('prepare.h', 'fixture.cpp'):
        copyfile(BASE / name, src / name)
    run(['patch', '-F', '0', '-p1', '-i', HERE / 'stream.patch'], cwd=src, check=True)
    # Padding all Q/O rows to 128 slots retains the checked shift-add
    # expansions. Only live M8 groups are transferred. Guard the rest.
    layout = f"""#pragma once
#define HISTORY {history}
#define REQUEST_COUNT {requests}
#define REQUEST_BYTES {arena:#x}
#define SUFFIX_ROWS 4
#define HIDDEN_WIDTH {hidden}
#define Q_RANK {rank}
#define NOPE {nope}
#define INDEX_HEADS {index}
#define INDEX_TOPK 2048
#define MAIN_HEADS {total}
#define HEAD_BATCHES {heads // 8}
#define WINDOW {window}
#define VISITS (INDEX_TOPK + WINDOW)
#define INDEX_KEYS(n) ((n) - WINDOW)
#define DDR_BASE 0x100000000
#define INDEX_Q 0x001000
#define INDEX_K 0x010000
#define SCORES {score_base:#x}
#define SCORE_LOG2 {log2}
#define INDEX_IDS {ids:#x}
#define GLOBAL_MAP {mapping:#x}
#define SINK (GLOBAL_MAP + 4*HISTORY)
#define GLOBAL_KV {kv:#x}
#define KV_STRIDE 1152
#define GLOBAL_BYTES (HISTORY * KV_STRIDE)
#define QUERY {query:#x}
#define OUTPUT {output:#x}
#define QUERY_STRIDE (128 * KV_STRIDE)
#define ROW_STRIDE (128 * 1024)
#define LIST 0x0800e000
#define LIVE_LIST 0x0800d800
#define LOCAL_MAP GLOBAL_MAP
#define LOCAL_KV GLOBAL_KV
"""
    if scores == 'smem':
        layout += '#define LOCAL_SCORE_OFFSET 0x4000\n'
        run([sys.executable, '-B', HERE.parent / 'index/selector.py', COMMON / 'topk.S',
             src / 'topk.S'], check=True)
    else:
        copyfile(COMMON / 'topk.S', src / 'topk.S')
    (out / 'layout.h').write_text(layout)
    with (out / 'common.inc').open('w') as include:
        run(['sed', '-n', '/^\\.macro /,/^\\.endm/p', COMMON / 'scalar.inc'],
            stdout=include, check=True)
    run([environ.get('CXX', 'c++'), '-std=c++17', '-ffp-contract=off', '-O3', '-pthread',
         f'-DOB4_BOARD={board}', '-Wall', '-Wextra', '-Werror', '-I', out, '-I', BASE,
         src / 'fixture.cpp', '-o', out / 'fixture'], check=True)
    return scores == 'smem'


def assemble(out, requests, slabs, smem):
    prefix = environ.get('CROSS_COMPILE', 'riscv64-unknown-elf-')
    src = out / 'src'
    labels = ascii_uppercase[:requests]
    flags = ['-march=rv64imafd_zicsr', '-mabi=lp64d', '-mcmodel=medany', '-mno-relax',
             '-nostdlib', '-nostartfiles', '-fno-pie', '-no-pie', '-static',
             '-DCSA_K=2048', '-DWORKERS=2', '-I', out,
             '-include', out / 'layout.h', f'-DCSA_TOPK_12K={int(smem)}',
             f'-DCSA_SMEM_SCORES={int(smem)}', f'-DCSA_HIST4={int(smem)}',
             f'-Wl,--build-id=none,--no-relax,-T,{COMMON / "kernel.ld"}']
    checked = set()
    for j, suffix in enumerate(labels):
        modes = ['native', 'scan', 'attend'] + (['mixed'] if j+1 < requests else [])
        for mode in modes:
            name = mode + suffix
            subdir = out / name
            subdir.mkdir()
            native, mixed = mode == 'native', mode == 'mixed'
            files = [src / 'main.S', src / 'attention.S']
            if mode == 'scan':
                files = [COMMON / 'scan.S']
            if native:
                files.extend([COMMON / 'producer.S', src / 'topk.S'])
            elf = subdir / 'kernel.elf'
            run([prefix + 'gcc', *flags, f'-DREQUEST={j}', f'-DNATIVE={int(native)}',
                 f'-DMIXED={int(mixed)}', *files, '-o', elf], check=True)
            with (subdir / 'kernel.nm').open('w') as nm:
                run([prefix + 'nm', '-n', elf], stdout=nm, check=True)
            binary = subdir / 'code.bin'
            run([prefix + 'objcopy', '-O', 'binary', '--pad-to', '0x80008000', elf, binary], check=True)
            code = binary.read_bytes()
            warps = 1 if mode == 'scan' else 2 + int(native or mixed)
            kernel_contract.scan(mode, code, warps)
            if mode == 'scan':
                continue
            path = subdir / 'main.bin'
            run([prefix + 'objcopy', '-O', 'binary', '--only-section=.attention', elf, path], check=True)
            main = path.read_bytes()
            if not main or main != (out / 'nativeA/main.bin').read_bytes() or (
                    code[kernel_contract.MAIN:] != main.ljust(32768-kernel_contract.MAIN, b'\0')):
                raise ValueError(f'Divergent or incomplete Main in {name}')
            # Interpret each distinct linked issuer once, including its
            # caller-provided trip count. All streams check live K16 results.
            symbols = {line.split()[2]: int(line.split()[0], 16)
                       for line in (subdir / 'kernel.nm').read_text().splitlines()
                       if len(line.split()) == 3 and line.split()[1] == 'T'}
            entry = symbols['v2_issuer_entry'] - kernel_contract.BASE
            if symbols['csa_issuer'] < kernel_contract.BASE + kernel_contract.MAIN:
                raise ValueError('Issuer outside shared Main')
            tiles = slabs * (1 if native else 2)
            key = (entry, code[entry:entry+8], tiles)
            if key not in checked:
                for i, (got, want) in enumerate(zip_longest(commands(subdir, tiles), expected(tiles))):
                    if got is None or got[1] != want:
                        raise ValueError(f'{name} command {i}, observed {got}, expected {want}')
                checked.add(key)
            print(f'PASS {name} ISA and shared BF16 Main, {tiles} slabs per CTA')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('profile', choices=SHAPES)
    parser.add_argument('history', type=int)
    parser.add_argument('requests', type=int)
    parser.add_argument('heads', type=int)
    args = parser.parse_args()
    output = args.directory.resolve()
    local = setup(output, args.profile, args.history, args.requests, args.heads,
                  environ.get('TOKEN_SCORES', 'auto'))
    tiles = (2048 + SHAPES[args.profile][-1]) // 32 * (args.heads // 8)
    assemble(output, args.requests, tiles, local)
    run([output / 'fixture', 'prepare', output], check=True)
    paths = ['layout.h', 'input.bin', 'common.inc']
    for pattern in ('src/*', 'expected/*', '*/code.bin', '*/kernel.nm', '*/main.bin'):
        paths.extend(str(p.relative_to(output)) for p in sorted(output.glob(pattern)))
    with (output / 'SHA256SUMS').open('w') as manifest:
        run(['sha256sum', *paths], cwd=output, stdout=manifest, check=True)
