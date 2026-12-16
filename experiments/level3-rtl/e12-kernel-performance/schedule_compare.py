#!/usr/bin/env python3
"""Compare matched CSA schedules. A variant may have just the Andante arm."""
import argparse
import json
from pathlib import Path
from statistics import mean

import balance
import phases
from phases import require
import report


# Useful issue beats for a pair of M8 batches.
QK = 2 * 128 * 64
PV = 2 * 8 * 128 + 2 * 7 * 4 * 128


def metrics(t):
    """Only the seven cuts in the first block form a time partition."""
    ready = t['tile_ready']
    join = t.get('qk_join', t['softmax'][1])
    rel = t['release']
    end = t['end']
    cuts = dict(gather=ready-t['gather'], qk=join-ready, before_release=rel[0]-join,
                ordinary0=rel[7]-rel[0], rotary0=rel[8]-rel[7],
                ordinary1=rel[15]-rel[8], rotary1=end-rel[15])
    require(min(cuts.values()) >= 0 and sum(cuts.values()) == end-t['gather'], 'bad cuts')
    first, second = t['pv_prepare']
    s0, s1 = t['softmax']
    v = dict(**cuts, tile=end-t['gather'], ready=end-ready, pv=end-first, service=end-rel[0],
             ready_to_soft0=s0-ready, soft0_to_prep=first-s0, prep_to_join=join-first,
             soft1_window=t.get('softmax_ready', rel[0])-s1,
             soft1_lag=s1-join, soft1_to_prep1=second-s1,
             first_update=t['update'][0]-rel[0], update0_to_release2=rel[2]-t['update'][0],
             last_update_to_end=end-t['update'][-1], prep1_to_release1=rel[8]-second,
             rotary0_to_second_prep=second-rel[7], lookahead=t.get('next_ready', 0)-t.get('next_map', 0))
    if 'qk_join' in t:
        v.update(join_soft=second-t['wait_softmax'],
                 ready_lead=t['wait_softmax']-t['softmax_ready'],
                 preparation_slack=join-t['owner_ready'])
    for b in (0, 1):
        for g in range(7):
            x = 8*b + g
            v[f'release_{b}_{g}'] = rel[x+1]-rel[x]
    return v


def intervals(records):
    require(len(records) > 0 and len(records) % 10 == 0, 'partial cohort')
    values = [metrics(x) for x in records]
    means = {k: mean(v[k] for v in values) for k in values[0]}
    lo = {k: min(v[k] for v in values) for k in means}
    hi = {k: max(v[k] for v in values) for k in means}
    positions = [mean(x['gather'] for x in values[i::10]) for i in range(10)]
    return dict(count=len(records), mean=means, minimum=lo, maximum=hi, gather_by_tile=positions,
                utilization=dict(qk=QK/means['qk'], pv=PV/means['pv'], service=PV/means['service'],
                                 ready=(QK+PV)/means['ready'], tile=(QK+PV)/means['tile']))


def one_arm(path, mode, history, batches):
    arm = report.arm(path, mode, history, batches)
    labels, joins, total = phases.read(path/(mode+'.log'), phases.symbol_aliases(path))
    require(total == arm['ticks'], 'time mismatch')
    pc, all_tiles, main, launch = {}, [], 0, {}
    for name, cores in labels.items():
        if name == 'scanA':
            continue
        states = [phases.summarize_core(c, name, i, False, batches//2, joins[name])
                  for i, c in enumerate(cores)]
        last = max(range(2), key=lambda i: states[i]['last_row_done'])
        pc[name] = dict(cores=states, critical_consumer_core=last)
        tiles = [[t for row in s['rows'] for h in row['cohorts'] for t in h['tiles']]
                 for s in states]
        for t in tiles:
            all_tiles.extend(t)
        duration = states[last]['overlapping_windows']['main']['cycles']
        main += duration
        launch[name] = dict(critical_core=last, main=duration,
                            elapsed=arm['launches'][name]['elapsed'],
                            tile_mean=mean(t['end']-t['gather'] for t in tiles[last]),
                            tile_mean_both_cores=mean(t['end']-t['gather'] for c in tiles for t in c))
    require(len(all_tiles) == 40*batches, 'wrong sample count')
    view = dict(ticks=total, main_sum=main, by_launch=launch, tiles=intervals(all_tiles),
                totals=arm['totals'], streams=len(arm['raw_sha256']))
    if mode == 'mixed':
        view['overlap'] = balance.overlap(arm['launches']['mixed'], dict(launches=pc))
        view['scanA'] = arm['launches']['scanA']['elapsed']
    else:
        view['partition'] = balance.native_partition(arm, phases.analyze(path))
        require(view['partition']['M'] == main, 'Native partition mismatch')
    return view, arm['raw_sha256']


def analyze(paths):
    result, baseline = {}, {}
    for i, path in enumerate(paths):
        name = path.parent.name if path.name == 'evidence' else path.name
        require(name not in result, 'duplicate variant')
        env = dict(x.split('=') for x in (path/'environment').read_text().splitlines()[-1].split())
        history, batches = report.profile(env)
        require(history != 14336, 'unexpected BF16 profile')
        files = report.hashes(path/'inputs.sha256')
        programs = report.check_programs(path, files, env.get('CSA_SCHEDULE'))
        image = {k: v for k, v in files.items() if k.endswith('.bin') and '/' not in k}
        require('input.bin' in image and not programs['padded'], 'missing inputs or Main section')
        if i == 0:
            fixed = (history, batches, image)
        require(fixed == (history, batches, image), 'different workload')
        entry = dict(main_sha256=programs['common_main_sha256'])
        for mode in phases.ORDERS:
            if not (path/(mode+'.log')).exists() and i and mode == 'native':
                continue
            view, hashes = one_arm(path, mode, history, batches)
            for c in (0, 1):
                for kind in ('main', 'masses'):
                    require(hashes[f'{kind}{c}.bin'] == image[f'{kind}_expected{c}.bin'],
                            f'{name} {mode} frozen {kind} mismatch')
            sim = (path/(mode+'.sha256')).read_text().split()[0]
            if i == 0:
                baseline[mode] = sim, hashes, view
            old_sim, expected, ref = baseline[mode]
            require(sim == old_sim and hashes == expected and hashes, f'{name} {mode} stream/build mismatch')
            for k in ('k16_positions', 'k32_positions', 'k64_useful_positions', 'k64_padded_positions',
                      'vector_commands', 'd_acks', 'direct_grants', 'direct_copies', 'physical_kv_visits'):
                require(ref['totals'][k] == view['totals'][k], 'mismatched work '+k)
            view['saved'] = dict(ticks=ref['ticks']-view['ticks'], main=ref['main_sum']-view['main_sum'],
                                 tile=ref['tiles']['mean']['tile']-view['tiles']['mean']['tile'],
                                 fraction=1-view['ticks']/ref['ticks'])
            entry[mode] = view
        if 'native' in entry:
            entry['native_over_andante'] = entry['native']['ticks']/entry['mixed']['ticks']
        result[name] = entry
    return dict(history=fixed[0], active_heads=fixed[1]*8, schedules=result, method=[
        'All variants use the reference simulator for each arm and identical input and raw stream hashes.',
        'Gather + QK + before_release + ordinary0 + rotary0 + ordinary1 + rotary1 = tile. '
        'Other intervals overlap. Rotary includes the following join or drain.',
        'Means weight all tiles on both cores equally. Main sums actual attention intervals on the '
        'last row_done core of each launch. Mixed Main is partly hidden by Folded and is not elapsed time.',
        'Soft1 window ends at the release in the reference and the peer ready marker in the split kernel. '
        'Use schedule_sample.py for exact common body boundaries.'
    ])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('variants', type=Path, nargs='+')
    args = parser.parse_args()
    print(json.dumps(analyze([args.reference, *args.variants]), indent=2))
