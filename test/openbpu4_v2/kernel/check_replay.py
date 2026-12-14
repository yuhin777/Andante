#!/usr/bin/env python3
"""Exercise fail-closed checks on a retained paired CSA combined replay."""

import argparse
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
import struct
import sys
import tarfile
from unittest.mock import MagicMock, Mock

from check_schedule import trace

sys.path.insert(0, str(Path(__file__).resolve().parents[3] /
                       'experiments/level3-rtl/e12-kernel-performance/v2'))
import phases
import report


@contextmanager
def reject(reason):
    try:
        yield
    except ValueError as exc:
        if reason not in str(exc):
            raise
        print('PASS rejected', reason)
    else:
        raise AssertionError('accepted invalid evidence for ' + reason)


def check_service():
    directory = MagicMock()
    files = {"environment": Mock(), "native.log": Mock()}
    directory.__truediv__.side_effect = files.__getitem__
    metadata = files["environment"].read_text
    records = files["native.log"].read_text
    metadata.return_value = "HISTORY=24576"
    records.return_value = ""
    assert report.service(directory, "native") == ((8, 64), 5000)
    metadata.return_value += " OB4_CORE_PS=2000"
    with reject("incomplete service metadata"):
        report.service(directory, "native")
    metadata.return_value += " AXI_SLOT_PS=5000 RF_ADDR_BITS=7 F_WORD_BITS=32"
    with reject("missing or unexpected service record"):
        report.service(directory, "native")
    record = "SERVICE native core_ps=2000 slot_ps=5000 deadline_ticks=80000000"
    records.return_value = record
    assert report.service(directory, "native") == ((7, 32), 2000)
    for bad in (record[:-1], record + " extra", record.replace("native", "mixed"),
                record.replace("2000", "2500"), record.replace("5000", "2000")):
        records.return_value = bad
        with reject("clock metadata mismatch"):
            report.service(directory, "native")


def check(folder):
    check_service()
    # Start from a complete accepted pair. Mutate only in-memory copies.
    result = report.analyze(folder)
    env = result['environment']
    history, batches = int(env['HISTORY']), int(env['HEAD_BATCHES'])
    launches = result['arms']['mixed']['launches']
    pcs, _, _ = phases.read(folder / 'mixed.log', phases.symbol_aliases(folder))
    streams = result['arms']['mixed']['raw_sha256'].copy()
    duplicate = Mock()
    duplicate.read_text.return_value = f"{'0'*64}  output.bin\n{streams['output.bin']}  output.bin\n"
    with reject('bad digest entry output.bin'):
        report.hashes(duplicate)
    del streams['output.bin']
    with reject('raw stream manifest'):
        report.check_streams(streams)
    report.check_programs(folder, result['input_sha256'], 'combined')
    with reject('CSA schedule markers'):
        report.check_programs(folder, result['input_sha256'], 'overlap')

    scan, middle, last = (launches[k] for k in phases.ORDERS['mixed'])
    submits = pcs['scanA'][0][0, 'submit']
    original = submits[0]
    submits[0] = replace(original, tick=scan['join']['start'])
    with reject('Folded execution outside launch'):
        report.check_publication(scan, 'scanA', 0, history, pcs['scanA'][0])
    submits[0] = original
    hart = scan['cores'][0]['HART']
    for key in ('fold_start', 'fold_last'):
        hart[key] += scan['elapsed']
    with reject('Folded execution outside launch'):
        report.check_publication(scan, 'scanA', 0, history, pcs['scanA'][0])

    # The total and the per-launch write/retire comparisons can still agree.
    for launch, delta in ((scan, -1), (middle, 1)):
        launch['cores'][0]['HART']['fold_retire'] += delta
        launch['join']['fold0'] += delta
    with reject('Folded publication'):
        report.check_publication(middle, 'mixed', 0, history, pcs['mixed'][0])

    core = middle['cores'][0]
    core['HART']['mma_accept'] = core['V2']['accepted'] = 1
    with reject('MMA or commit count'):
        report.check_core(core, 'mixed', 0, history, batches)
    core = middle['cores'][1]
    core['V2']['commit'] = 1
    with reject('MMA or commit count'):
        report.check_core(core, 'mixed', 1, history, batches)

    for i, token, index, tick in ((0, 'reload', 0, middle['join']['status_end']-1),
                                  (1, 'row_done', -1, last['join']['done'])):
        markers = pcs['attendB'][i]
        events = markers[0, token]
        events[index] = replace(events[index], tick=tick)
        with reject(f'attendB core {i} consumer outside launch'):
            report.check_publication(last, 'attendB', i, history, markers)

    with tarfile.open(folder / 'programs.tgz', 'r:gz') as archive:
        table = archive.extractfile('mixed/kernel.nm').read().decode().splitlines()
        code = list(struct.unpack('<8192I', archive.extractfile('mixed/code.bin').read()))
        main = archive.extractfile('mixed/main.bin').read()
    syms = {s[2]: int(s[0], 16) for line in table if len(s := line.split()) == 3 and s[1] == 'T'}
    with reject('CSA exponent schedule'):
        report.check_schedule(main, [s for s in table if not s.endswith(' T csa_next_map')], 'overlap')
    list(trace(code, syms, 10*batches, 0))
    code[(syms['csa_next_ready']-0x80000000)//4-1] = 0x00400f6f  # jal t5, +4 skips translation
    with reject('wrong translation target'):
        list(trace(code, syms, 10*batches, 0))


def check_bf16(folder):
    result = report.analyze(folder)
    pair = result['arms']
    with reject('invalid workload profile'):
        report.profile(dict(result['environment'], HEAD_BATCHES='8'))
    for arm in pair.values():
        arm['raw_sha256']['main0.bin'] = '0'*64
    with reject('frozen BF16 main0.bin'):
        report.check_dots3(folder, result['input_sha256'], pair)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evidence', type=Path)
    parser.add_argument('--dots3', type=Path, help='also exercise a paired BF16 replay')
    args = parser.parse_args()
    check(args.evidence)
    if args.dots3:
        check_bf16(args.dots3)
