#!/usr/bin/env python3
"""Run bounded R=16 comparisons on previously built native and folded XRT images."""
import argparse
import concurrent.futures as cf
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile

import report

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
LENGTHS = (32768, 16384, 8192)


def plan(suite, profiles, tokens, controls):
    index = suite == 'index'
    if not index and (profiles and set(profiles) != {'CSA'}):
        raise ValueError('Only CSA has a qualified consumer in this benchmark')
    profiles = profiles or (['ERNIE', 'KIMI', 'MISTRAL', 'CSA', 'GLM'] if index else ['CSA'])
    modes = ['native', 'serial'] if index else ['native', 'idle', 'serial', 'mixed']
    if controls:
        modes = ['single', 'native', 'idle', 'serial'] if index else list(report.MODES)
    return [(f'{p}-{n}-{suite}', n, 'index' if index else 'full', p,
             8 if suite == 'csa64' else 1, modes)
            for n in tokens for p in profiles]


def manifest(dest, base, paths):
    with dest.open('w') as stream:
        for path in sorted(paths):
            h = hashlib.sha256()
            with (base/path).open('rb') as source:
                for chunk in iter(lambda: source.read(1024*1024), b''):
                    h.update(chunk)
            print(h.hexdigest(), path, sep='  ', file=stream)


def prepare(case, run):
    label, length, scope, profile, batches, _ = case
    data, out = run/'inputs'/label, run/'out'/label
    out.mkdir()
    env = dict(os.environ, MATRIX_PROFILE=profile, HEAD_BATCHES=str(batches),
               SINK_ONLY='0', TIES='0', WORKERS='2', OPT_PACK='1', OPT_TOPK='1')
    args = [HERE/'build.sh', data, str(length)]
    if scope == 'index':
        args.append('--index-only')
    subprocess.run(args, env=env, check=True)
    if scope == 'full':
        with (out/'preflight.log').open('w') as log:
            subprocess.run([data/'fixture', 'selftest', data, str(length)], stdout=log,
                           stderr=subprocess.STDOUT, check=True)
    with tarfile.open(out/'programs.tgz', 'w:gz') as archive:
        for name in ('code.bin', 'kernel.nm', 'kernel.dump'):
            for path in sorted(data.glob('*/' + name)):
                archive.add(path, arcname=path.relative_to(data))
    shutil.copyfile(data/'shape', out/'shape')
    manifest(out/'inputs.sha256', data, ['input.bin', 'fixture', 'shape'] +
             [str(path.relative_to(data)) for path in data.glob('*/code.bin')])


def execute(case, mode, run, build, keep_dots):
    label, length, scope, profile, batches, _ = case
    data, out = run/'inputs'/label, run/'out'/label
    folder = out/mode
    image = build/('obj0' if mode in ('single', 'native') else 'obj1')/'Vtb_folded'
    print('START', label, mode, flush=True)
    with (out/(mode+'.err')).open('w') as err:
        with (out/(mode+'.log')).open('w') as log:
            subprocess.run([image, data, folder, mode, scope, '500000000'],
                           check=True, stdout=log, stderr=err)
        with (out/(mode+'.check')).open('w') as check:
            action = 'index' if scope == 'index' else 'check'
            subprocess.run([data/'fixture', action, folder, str(length), mode],
                           check=True, stdout=check, stderr=err)
    row, _ = report.summarize(out, length, scope, mode, profile, batches)
    samples = sorted(folder.glob('*.bin'))
    manifest(folder/'samples.sha256', folder, [f.name for f in samples])
    for path in samples:
        if keep_dots or not path.name.startswith('dots'):
            with path.open('rb') as raw, gzip.open(str(path)+'.gz', 'wb', compresslevel=1) as packed:
                shutil.copyfileobj(raw, packed)
        path.unlink()
    print('PASS', label, mode, row['cycles'], 'cycles', flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('build', type=Path, help='sim.sh output with both XRT images')
    ap.add_argument('run', type=Path, help='new run directory')
    ap.add_argument('suite', choices=('index', 'csa8', 'csa64'))
    ap.add_argument('--profiles', nargs='+', choices=report.PROFILES)
    ap.add_argument('--tokens', nargs='+', type=int, choices=LENGTHS, default=LENGTHS)
    ap.add_argument('--controls', action='store_true', help='also run the single warp and idle controls')
    ap.add_argument('--keep-dots', action='store_true', help='retain checked K64 streams in addition to hashes')
    ap.add_argument('--jobs', type=int, default=1)
    ap.add_argument('--plan', action='store_true')
    args = ap.parse_args()
    cases = plan(args.suite, args.profiles, args.tokens, args.controls)
    if args.jobs < 1 or len({c[0] for c in cases}) != len(cases):
        ap.error('Need positive job count and distinct cases')
    text = json.dumps(cases, indent=2) + '\n'
    if args.plan:
        print(text, end='')
        return
    run, build = args.run.resolve(), args.build.resolve()
    run.mkdir(parents=True)
    out = run/'out'
    out.mkdir()
    (out/'cases.json').write_text(text)
    manifest(out/'design.sha256', build, ['VortexFPU.sv', 'obj0/Vtb_folded', 'obj1/Vtb_folded'])
    files = 'rtl/openbpu4/baseline/files.f'
    sources = [files] + (ROOT/files).read_text().splitlines()
    sources += [str(path.relative_to(ROOT)) for path in HERE.iterdir()
                if path.suffix in {'.cpp', '.h', '.S', '.sh', '.py', '.sv'}]
    sources += [str(HERE.parent.relative_to(ROOT)/name) for name in
                ('short/scan.S', 'csa/topk.S', 'csa/kernel.ld', 'csa/attention.h',
                 'csa/attention_ref.h', 'csa/stable_exp.h')]
    manifest(out/'source.sha256', ROOT, sources)
    with (out/'environment').open('w') as env:
        for command in ('verilator', os.getenv('CROSS_COMPILE', 'riscv64-unknown-elf-')+'gcc',
                        os.getenv('CXX', 'c++')):
            subprocess.run([command, '--version'], stdout=env, check=True)
    with cf.ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(lambda c: prepare(c, run), cases))
        tasks = [pool.submit(execute, c, m, run, build, args.keep_dots)
                 for c in cases for m in c[-1]]
        for t in cf.as_completed(tasks):
            t.result()
    report.report(out, cases)


if __name__ == '__main__':
    main()
