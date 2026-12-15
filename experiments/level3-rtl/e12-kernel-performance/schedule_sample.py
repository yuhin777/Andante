#!/usr/bin/env python3
"""Measure scheduled CTA windows from passive core-0 samples and linked images."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
from struct import unpack
import tarfile

from phases import read, require, symbol_aliases
from report import STATES, V2


def image(archive, label):
    def member(name):
        return archive.extractfile(label + '/' + name).read()
    words = unpack('<8192I', member('code.bin'))
    symbols = {int(x[0], 16): x[2][4:] for line in member('kernel.nm').decode().splitlines()
               if len(x := line.split()) == 3 and x[1] == 'T' and x[2].startswith('csa_')}
    # Derive PCs from real instructions. Cross-check disassembly against text.
    names = {v: k for k, v in symbols.items()}
    # Identify the dynamic tile front end by encodings, not fixed offsets.
    # Ignore the map subroutine while it runs for the next tile under QK.
    for word, role in [(0x0272abdb, 'bind'), (0x000a6383, 'entry'),
                       (0x000ae383, 'footer'), (0x0372cfdb, 'gather_wait')]:
        pc, = (pc for pc in range(names['gather'], names['tile_ready'], 4)
               if words[(pc-0x80000000)//4] == word)
        require(pc not in symbols, role)
        symbols[pc] = role
    start = names['softmax']
    ops = {}
    for line in member('kernel.dump').decode().splitlines():
        x = line.split()
        if len(x) < 3 or not x[0].endswith(':') or len(x[0]) != 9:
            continue
        pc = int(x[0][:-1], 16)
        if start <= pc < names['output']:
            word = int(x[1], 16)
            require(words[(pc-0x80000000)//4] == word, 'disassembly differs from image')
            ops[pc] = word
            if word == 0x000e8067:  # jr t4
                break
    loads = [pc for pc, w in ops.items() if w & 0xfe00707f == 0x605b]
    require(len(loads) == 2, 'expected two static LD16 instructions')
    alpha = next(pc for pc, w in ops.items() if w & 0xfe00007f == 0x08000053)
    exp = next(pc for pc, w in ops.items() if pc > loads[1] and w & 0xfe00707f == 0x28001053)
    store, = (pc for pc, w in ops.items() if w & 0xfe00707f == 0x705b)
    reduction = next(pc for pc, w in ops.items() if pc > store and w & 127 == 7)
    require(start < alpha < loads[1] < exp < store < reduction and ops[max(ops)] == 0x000e8067,
            'unknown softmax code')
    return symbols, {start: 'peak', alpha: 'alpha', loads[1]: 'load_and_scale',
                     exp: 'mass_exp', store: 'mass_store', reduction: 'reduction',
                     max(ops): 'return'}


def tile(rows, symbols, points):
    # Row 0 is the gather PC. Sample offsets are local to this paired tile.
    times = defaultdict(list)
    soft = []
    events, beats, readies = [], [], []
    coverage = Counter()
    flag_names = V2.split()[:32]
    states = STATES.split()
    portions = {}
    for t, (pc, ev, dot, sm_r, sm_w, tm_r, tm_w, d, sizes) in enumerate(rows):
        warp = (ev >> 6) & 7
        issue = (ev >> 9) & 1
        if issue:
            if pc in symbols:
                times[symbols[pc]].append(t)
            if pc in points:
                soft.append((t, warp, points[pc]))
        require(dot & 7 in (0, 1, 2), 'unknown Main issue')
        if dot & 3:
            beats.append((t, dot & 3))
        if dot & (1 << 30):  # vec_done
            readies.append(t)
        coverage[states[ev & 15]] += 1
        events.append((ev, dot))
        for role, value in zip(('sm_read', 'sm_write', 'tm_read', 'tm_write', 'D_grant'),
                               (sm_r, sm_w, tm_r, tm_w, d)):
            coverage[role] += value.bit_count()
        coverage['D_ack'] += sizes >> 18 & 63
    require(times['gather'] == [0] and len(beats) == 25600, 'tile extent or beat count')
    require(len(readies) == 46 and coverage['D_ack'] == coverage['D_grant'] == 12800,
            'terminal command accounting')

    def portion(name, a, b, warp=None):
        require(0 <= a < b <= len(rows), name)
        cost = portions.setdefault(name, Counter())
        cost['cycles'] += b-a
        for t in range(a, b):
            ev, dot = events[t]
            cost[states[ev & 15]] += 1
            if ev & 512:
                cost['issue_w'+str((ev >> 6) & 7)] += 1
            if warp is not None and (ev >> 6) & 7 == warp:
                if ev & 512:
                    cost['issuer_instructions'] += 1
                if ev & (1 << 21):
                    cost['issuer_hazard'] += 1
                if ev & (1 << 22):
                    cost['issuer_wb_stall'] += 1
            cost['window_active'] += ev >> 14 & 1
            cost['tma_live'] += ev >> 13 & 1
            cost['tma_wait'] += ev >> 28 & 1
            cost['gmem_blocked_flag'] += ev >> 18 & 1
            cost['smem_blocked_flag'] += ev >> 17 & 1
            cost['D_ack'] += rows[t][8] >> 18 & 63
            while dot:
                k = (dot & -dot).bit_length()-1
                cost[flag_names[k]] += 1
                dot &= dot-1

    # Intervals may contain service and stalls of the other warp. Do not
    # double-charge those clocks to two owners.
    expected = ['peak', 'alpha'] + ['load_and_scale', 'mass_exp', 'mass_store', 'reduction']*4
    require([x[2] for x in soft] == (expected + ['return'])*2, 'softmax PC sequence')
    for b in range(2):
        seq = soft[19*b:19*(b+1)]
        require(len(set(w for _, w, _ in seq)) == 1, 'softmax migration')
        for (a, w, name), (z, _, _) in zip(seq, seq[1:]):
            portion('soft'+str(b)+'_'+name, a, z, w)
        portion('soft'+str(b), seq[0][0], seq[-1][0], seq[0][1])
    release = times['release']
    require(len(release) == 16, 'missing PV releases')
    q = times['tile_ready'][0]
    join = times.get('qk_join', times['softmax'][1:])[0]
    portion('gather', 0, q)
    require(len(times['entry']) == 64, 'gather count')
    bind, entry, footer, wait = (times[k][0] for k in ('bind', 'entry', 'footer', 'gather_wait'))
    portion('offsets', 0, bind)
    portion('bind_and_setup', bind, entry)
    portion('entries', entry, footer)
    portion('footers', footer, wait)
    portion('gather_join', wait, q)
    portion('QK0', q, times['softmax'][0])
    portion('QK1_tail', times['pv'][0], join)
    portion('QK1', times['softmax'][0], join)
    portion('PV', times['pv'][0], len(rows))
    portion('release_to_end', release[0], len(rows))
    if times.get('next_map'):
        portion('next_map', times['next_map'][0], times['next_ready'][0])
    if times.get('wait_softmax'):
        portion('join_soft', times['wait_softmax'][0], times['pv'][1])
    for b in range(2):
        end = release[8] if b == 0 else len(rows)
        portion('ordinary'+str(b), release[8*b], release[8*b+7])
        portion('rotary'+str(b), release[8*b+7], end)

    # Use actual vector completions, not a PACK PC or an owner return.
    prep = []
    for b in range(2):
        start, pack = times['pv'][b], times['pack'][7*b]
        finish = next(t+1 for t in readies if t >= pack)
        require(start < pack < finish <= release[8*b], 'first PACK completion')
        prep.append(finish-start)
    spans, position, last = [], 0, q
    admissions = [t for t, (_, dot) in enumerate(events) if dot >> 16 & 1]
    require(len(admissions) == 2*(128+28+8), 'missing command')
    cmd = 0
    for name, count, fmt in [('QK0', 8192, 1), ('QK1', 8192, 1)] + [
            ('PV%d.%d' % (b, g), 1024 if g == 7 else 512, 1 if g == 7 else 2)
            for b in range(2) for g in range(8)]:
        chunk = beats[position:position+count]
        require(all(k == fmt for _, k in chunk), 'MMA format sequence')
        first, stop = chunk[0][0], chunk[-1][0]+1
        accept = admissions[cmd]
        cmd += count // (64 if name.startswith('QK') else 128)
        require(accept < first, 'MMA accepted too late')
        marker = times['qk'][int(name[-1])] if name.startswith('QK') else (
            release[8*int(name[2])+int(name[-1])])
        require(marker <= accept, 'admission before release')
        # This classification charges one reason per *empty array* edge.
        # Foreground labels are evidence of a condition, not causal latency.
        gap = Counter()
        for _, dot in events[last:first]:
            if not (dot >> 10 & 1):
                gap['not_executing'] += 1
            elif dot & (7 << 11):
                gap['missing_ABC'] += 1
            elif dot >> 14 & 1:
                gap['no_credit'] += 1
            elif dot >> 9 & 1:
                gap['guard'] += 1
            else:
                gap['other'] += 1
        require(sum(gap.values()) == first-last, 'gap closure')
        spans.append(dict(name=name, active=count, start=first, end=stop, gap=first-last,
                          internal=stop-first-count, release=marker, first_admission=accept,
                          release_minus_previous_end=marker-last, release_to_admission=accept-marker,
                          admission_to_beat=first-accept, gap_states=gap))
        position += count
        last = stop
    require(position == len(beats) and last == q + sum(
        x['gap'] + x['internal'] + x['active'] for x in spans), 'time closure')
    # Mark vector issue to terminal event, inclusive. UPDATE includes
    # prescale as the same opcode. All commands share one vector pipe.
    vec = [(t, flag_names[k]) for t, (_, dot) in enumerate(events)
           for k in (25, 26, 27) if dot >> k & 1]
    require(len(vec) == len(readies) and cmd == len(admissions), 'command accounting')
    commands = []
    for (a, name), z in zip(vec, readies):
        require(a <= z and (not commands or a >= commands[-1]['end']), 'vector overlap')
        commands.append(dict(op=name, start=a, end=z+1, cycles=z+1-a,
                             dot_work=sum(bool(dot & 3) for _, dot in events[a:z+1])))
    return dict(ticks=len(rows), first_prep_through_pack=prep, intervals=portions,
                vectors=commands,
                array=spans, after_last_beat=len(rows)-last, coverage=coverage)


def samples(path, mode):
    traces, _, _ = read(path/(mode+'.log'), symbol_aliases(path))
    current = None
    result = defaultdict(list)
    with tarfile.open(path/'programs.tgz', 'r:gz') as archive, gzip.open(path/(mode+'.txt.gz'), 'rt') as f:
        rows = []
        for line in f:
            launch, *values = line.split()
            t, *row = map(int, values)
            if current != launch:
                if rows:
                    result[current].append(tile(rows, syms, points))
                require(t == traces[launch][0][0, 'gather'][0].tick, 'wrong sample start')
                syms, points = image(archive, launch)
                current, prev, rows = launch, t-1, []
            require(t == prev+1, 'sample gap')
            prev = t
            if rows and row[1] & 512 and syms.get(row[0]) == 'gather':
                result[launch].append(tile(rows, syms, points))
                rows = []
            rows.append(row)
        result[current].append(tile(rows, syms, points))
    order = ('mixed', 'attendB') if mode == 'mixed' else ('nativeA', 'nativeB')
    require(tuple(result) == order and all(len(v) == 3 for v in result.values()), 'sample coverage')
    for name, records in result.items():
        # Guard the last tail as well. All beats can be present in a
        # truncated file that ends before the next gather.
        gathers = traces[name][0][0, 'gather']
        for i, record in enumerate(records):
            require(record['ticks'] == gathers[i+1].tick - gathers[i].tick,
                    f'{name} tile {i} sample extent')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evidence', type=Path)
    parser.add_argument('--arm', choices=('native', 'mixed'))
    args = parser.parse_args()
    modes = [args.arm] if args.arm else ['native', 'mixed']
    print(json.dumps({m: samples(args.evidence, m) for m in modes}, indent=2))
