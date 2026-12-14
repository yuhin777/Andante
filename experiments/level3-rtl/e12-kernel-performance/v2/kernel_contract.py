#!/usr/bin/env python3
"""Check the selected E12 binaries against the compact SIMT instruction contract.

Scan all aligned IRAM words including cold paths. Optionally relate E12 issue
markers and core-0 schedule samples to the same image. This is an ISA inventory,
not a proof of control flow, descriptor contents or dynamic coverage.
"""
import argparse
from collections import Counter
from functools import lru_cache
import gzip
from hashlib import sha256
import json
from pathlib import Path
from struct import unpack
import tarfile

BASE = 0x80000000
MAIN = 0x4004
V2 = dict(nativeA=3, nativeB=3, attendA=2, attendB=2, mixed=3, scanA=1, scanB=1)
INDEX = dict(nativeA=3, nativeB=3, singleA=1, singleB=1, scanA=1, scanB=1)
CUSTOM = (
    ('MMA', 'MMA_COMMIT', 'WAIT_MMA', 'READ', 'TMA_DESC', 'TMA_ISSUE_1D', 'LD16', 'ST16'),
    ('BAR_INIT', None, 'ARRIVE_EXPECT_TX', 'PHASE_TEST', 'PHASE_WAIT', 'WAIT_TMA',
     'FENCE.ASYNC.SMEM', 'FENCE.GMEM'),
    ('SHFL.UP', None, 'SHFL.BFLY', 'SHFL.IDX', None, None, None, None),
    (None, 'AIDX_TRY_SUBMIT', 'MULMAX', 'PACK', 'UPDATE', None, None, None),
)
# Register roles in order of rd, rs1, rs2, rs3. A dash means a non-register field.
INT = {
    0x33: {(0, 0): 'ADD', (32, 0): 'SUB', (0, 1): 'SLL', (0, 3): 'SLTU',
           (0, 4): 'XOR', (0, 6): 'OR', (0, 7): 'AND', (1, 0): 'MUL'},
    0x3b: {(32, 0): 'SUBW', (0, 1): 'SLLW', (0, 5): 'SRLW'},
}
REG = {
    0x03: ({2: 'LW', 3: 'LD', 6: 'LWU'}, 'xx'),
    0x07: ({2: 'FLW'}, 'fx'),
    0x23: ({2: 'SW', 3: 'SD'}, '-xx'),
    0x27: ({2: 'FSW'}, '-xf'),
    0x63: ({0: 'BEQ', 1: 'BNE', 4: 'BLT', 5: 'BGE', 6: 'BLTU', 7: 'BGEU'}, '-xx'),
    0x67: ({0: 'JALR'}, 'xx'),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


@lru_cache(maxsize=16384)
def decode(word):
    op, f3, f7 = word & 127, word >> 12 & 7, word >> 25
    rd, a, b = word >> 7 & 31, word >> 15 & 31, word >> 20 & 31
    if op in REG:
        names, roles = REG[op]
        return names[f3], roles
    if op in (0x37, 0x17, 0x6f):
        return {0x37: 'LUI', 0x17: 'AUIPC', 0x6f: 'JAL'}[op], 'x'
    if op == 0x13:
        if f3 in (1, 5):
            return {(0, 1): 'SLLI', (0, 5): 'SRLI'}[f7 >> 1, f3], 'xx'
        return {0: 'ADDI', 3: 'SLTIU', 4: 'XORI', 7: 'ANDI'}[f3], 'xx'
    if op == 0x1b:
        if f3 == 0:
            return 'ADDIW', 'xx'
        return {(0, 5): 'SRLIW', (32, 5): 'SRAIW'}[f7, f3], 'xx'
    if op == 0x33 and f7 == 0x60 and a == b == f3 == 0:
        return 'LANE_ID', 'x'
    if op in INT:
        return INT[op][f7, f3], 'xxx'
    if op == 0x73:
        if word >> 20 == 0x00a and f3 == 1 and rd == 0:
            return 'CSRW.SIMTMASK', '-x'
        if f3 == 2 and a == 0:
            return {0x00e: 'CSRR.THREAD_BASEID', 0xf14: 'CSRR.MHARTID'}[word >> 20], 'x'
    if op == 0x7b:
        return {0x00c0007b: ('START_WARP', '-x'), 0x00c2807b: ('START_WARP', '-x'),
                0x00e0007b: ('END_WARP', '')}[word]
    if op == 0x5b and f7 < len(CUSTOM) and CUSTOM[f7][f3]:
        return CUSTOM[f7][f3], 'xxx'
    if op == 0x53:
        if f7 in (16, 20):
            return {(16, 1): 'FSGNJN.S', (16, 2): 'FSGNJX.S',
                    (20, 0): 'FMIN.S', (20, 1): 'FMAX.S'}[f7, f3], 'fff'
        if f7 in (112, 120) and b == f3 == 0:
            return {112: ('FMV.X.W', 'xf'), 120: ('FMV.W.X', 'fx')}[f7]
    if f3 in (0, 7):
        mode = '.RNE' if f3 == 0 else '.DYN'
        if op == 0x43 and f7 & 3 == 0:
            return 'FMADD.S' + mode, 'ffff'
        if op == 0x53:
            if f7 in (96, 104) and b == 0:
                name, roles = {96: ('FCVT.W.S', 'xf'), 104: ('FCVT.S.W', 'fx')}[f7]
                return name + mode, roles
            return {0: 'FADD.S', 4: 'FSUB.S', 8: 'FMUL.S', 12: 'FDIV.S'}[f7] + mode, 'fff'
    raise KeyError(word)


def scan(label, code, expected_warps):
    require(len(code) == 32768, f'{label} needs 32 KiB')
    words = unpack('<8192I', code)
    require(words[0x4000 // 4] == 0x6f, f'{label} missing done loop')
    regs = {k: set() for k in ('x_read', 'x_write', 'f_read', 'f_write')}
    ops, starts, pcs = Counter(), [], {}
    for i, word in enumerate(words):
        if not word:  # linker fill and the intentional .word 0 rejection traps
            continue
        pc = BASE + 4 * i
        try:
            name, roles = decode(word)
        except KeyError as exc:
            raise ValueError(f'{label} unsupported word 0x{word:08x} at 0x{pc:08x}') from exc
        if name == 'START_WARP':
            if word == 0x00c0007b:
                starts.append(1)
            else:
                require(i and (words[i - 1] & 0xfffff) == 0x293, f'{label} expected li t0')
                starts.append(words[i - 1] >> 20)
        if name == 'LD16':
            regs['f_write'].update(range(16))
        if name == 'ST16':
            regs['f_read'].update(range(16))
        for j, role in enumerate(roles):
            if role == '-':
                continue
            reg = word >> (7, 15, 20, 27)[j] & 31
            if not (role == 'x' and j == reg == 0):
                regs[role + ('_read' if j else '_write')].add(reg)
        ops[name] += 1
        pcs[pc] = name
    require(starts == [expected_warps] and ops['END_WARP'], f'{label} unexpected CTA {starts}')
    require(bool(ops['AIDX_TRY_SUBMIT']) == (label.startswith('scan') or label == 'mixed'),
            f'{label} unexpected Folded binding')
    return dict(sha256=sha256(code).hexdigest(), start_warps=starts[0], static=ops,
                zero_words=words.count(0), **{k: sorted(v) for k, v in regs.items()}), pcs


def programs(path, shape):
    keys = [label + '/code.bin' for label in shape]
    if shape == V2:
        keys.extend(label + '/main.bin' for label in shape if not label.startswith('scan'))
    if path.is_dir() and not (path / 'programs.tgz').exists():
        return {k: (path / k).read_bytes() for k in keys}
    data = {}
    with tarfile.open(path / 'programs.tgz' if path.is_dir() else path) as tar:
        for member in tar:
            key = str(Path(member.name))
            if key in keys:
                require(member.isfile() and key not in data and 0 < member.size <= 32768, key)
                data[key] = tar.extractfile(member).read()
    # Early dots3 archives retained code.bin but no standalone .attention.
    if shape == V2 and not any(k.endswith('/main.bin') for k in data):
        keys = [k for k in keys if k.endswith('/code.bin')]
    require(data.keys() == set(keys), f'{path} missing {set(keys) - data.keys()}')
    return data


def traces(path, shape, pcs):
    # PC events in *.log are named markers only. The optional *.txt.gz files
    # sample all cycles of a bounded core-0 interval, including non-issue cycles.
    result = {}
    for arm, launches in (('native', ('nativeA', 'nativeB')), ('mixed', ('scanA', 'mixed', 'attendB'))):
        markers, issued = Counter(), Counter()
        totals, by_warp = {}, {}
        keys = {f'{label}.c{core}' for label in launches for core in (0, 1)}
        with (path / f'{arm}.log').open() as stream:
            for line in stream:
                if line.startswith(('HART ', 'V2 ')):
                    fields = line.split()
                    key = fields[1] + '.c' + fields[2]
                    if fields[0] == 'HART':
                        require(key not in totals, line)
                        totals[key] = int(fields[13])
                    else:
                        require(len(fields) == 48 and key not in by_warp, line)
                        counts = list(map(int, fields[-8:]))
                        n = shape[fields[1]]
                        require(min(counts[:n]) > 0 and not any(counts[n:]), line)
                        by_warp[key] = counts
                    continue
                if not line.startswith('PC '):
                    continue
                fields = line.split()
                require(len(fields) == 14, line)
                launch, core, warp = fields[1], int(fields[2]), int(fields[12])
                require(launch in launches and core in (0, 1) and 0 <= warp < shape[launch], line)
                markers[f'{launch}.c{core}.w{warp}'] += 1
        require(markers, f'{path} missing {arm} markers')
        require(keys == totals.keys() == by_warp.keys() and
                all(sum(by_warp[k]) == totals[k] for k in keys), f'{path} incomplete warp accounting')
        sample = path / f'{arm}.txt.gz'
        if sample.exists():
            with gzip.open(sample, 'rt') as stream:
                for line in stream:
                    fields = line.split()
                    require(len(fields) == 11, line)
                    launch, pc, events = fields[0], int(fields[2]), int(fields[3])
                    if events & 512:
                        warp = events >> 6 & 7
                        require(launch in launches and warp < shape[launch] and pc in pcs[launch], line)
                        issued[f'{launch}.w{warp}.{pcs[launch][pc]}'] += 1
        result[arm] = dict(marker_counts=markers, warp_instructions=by_warp, sampled_issues=issued)
    return result


def audit(path, shape, dynamic):
    data = programs(path, shape)
    images, pcs = {}, {}
    main = data.get('nativeA/main.bin')
    for label, warps in shape.items():
        code = data[label + '/code.bin']
        images[label], pcs[label] = scan(label, code, warps)
        if shape == V2 and not label.startswith('scan'):
            suffix = code[MAIN:]
            require(any(suffix) and data['nativeA/code.bin'][MAIN:] == suffix,
                    f'{label} diverging Main image')
            if main is not None:
                require(main and data[label + '/main.bin'] == main and suffix.startswith(main)
                        and not any(suffix[len(main):]), f'{label} diverging Main section')
    result = dict(images=images)
    if shape == V2:
        result['main_with_padding_sha256'] = sha256(data['nativeA/code.bin'][MAIN:]).hexdigest()
    if main is not None:
        result['main_sha256'] = sha256(main).hexdigest()
    if dynamic:
        result['trace'] = traces(path, shape, pcs)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', type=Path, nargs='+', help='link directory, programs.tgz or E12 evidence')
    parser.add_argument('--index-only', action='store_true', help='folded/build.sh two-helper index matrix')
    parser.add_argument('--trace', action='store_true', help='read PC logs and optional E12 cycle samples')
    args = parser.parse_args()
    if args.trace and (args.index_only or any(not p.is_dir() for p in args.inputs)):
        parser.error('--trace requires V2 evidence directories')
    runs = {str(p): audit(p, INDEX if args.index_only else V2, args.trace) for p in args.inputs}
    images = [image for run in runs.values() for image in run['images'].values()]
    ops = sum((Counter(image['static']) for image in images), Counter())
    union = {key: sorted({reg for image in images for reg in image[key]})
             for key in ('x_read', 'x_write', 'f_read', 'f_write')}
    print(json.dumps(dict(runs=runs, union=dict(static=ops, **union)), indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
