#!/usr/bin/env python3
"""Reconcile the three archived CSA pairs with the nominal paired-tile model."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import mean

import balance
import phases
from phases import require
import report


ARCHIVES = {16: 'ob4-v2-csa24-1214b', 32: 'ob4-v2-activity-csa32-1214a',
            64: 'ob4-v2-csa88-1214a'}
MODEL = '20261214-openbpu4-v2-pipeline'
QK = 2 * 128 * 64
PV16, PV32 = 2 * 8 * 128, 2 * 7 * 4 * 128
PV = PV16 + PV32


def nominal(root):
    folder = root / MODEL
    sums = report.hashes(folder / 'SHA256SUMS')

    def rows(name):
        key = f'model/{name}.csv'
        data = (folder / key).read_bytes()
        require(report.sha256(data) == sums[key], key)
        return [r for r in csv.DictReader(data.decode().splitlines())
                if (r['profile'], r['design']) == ('nominal', 'pipeline')]

    tile, = rows('tile')
    groups = rows('groups')
    q, prep, gross, visible, steady = (int(tile[k]) for k in
                                      ('qk', 'prep', 'pv_span', 'pv_pair', 'steady'))
    # source/pipeline.py tile() reserves 128 descriptor budgets and 32 controls.
    reserve = 128 * (8*2 + 1) + 2*32
    soft = q - reserve - int(tile['slack0'])
    rotary = int(groups[-1]['ready'])
    require(soft == 4935 and int(tile['prep0_hidden']) == int(tile['prep1_hidden']) == prep
            and visible == 2*(gross-prep) == 2*int(groups[-1]['done'])
            and PV/(2*gross) == float(tile['p_util']) and PV/visible == float(tile['p_visible']),
            'Unexpected nominal model')
    return dict(source=MODEL, profile='nominal/pipeline', ready_to_softmax0=q, qk=2*q, softmax0=soft,
                reserve=reserve, first_prep_per_batch=prep, logical_gross=2*gross,
                steady_release=steady, release_to_rotary=rotary, rotary_tail=visible//2-rotary,
                qk1_tail=q-soft, softmax1=soft, release_to_end=visible,
                pv_to_end=(q-soft)+soft+visible, ready_to_end=2*q+soft+visible,
                utilization=dict(qk=QK/(2*q), logical_gross=PV/(2*gross),
                                 release_to_end=PV/visible, pv_to_end=PV/(q+visible),
                                 ready_to_end=(QK+PV)/(2*q+soft+visible)))


def collect(samples, labels):
    """Compute new differences directly on the cumulative hardware counters."""
    def window(name, a, b):
        require(a.tick < b.tick, name)
        delta = dict(zip(phases.COUNTERS, (y-x for x, y in zip(a.counts, b.counts))))
        require(delta['k64'] == 0, 'Unexpected Main K64')
        samples[name].append(dict(cycles=b.tick-a.tick, **delta))
        return delta['k16'], delta['k32']

    def owner(name):
        return labels[0, name]

    for i, ready in enumerate(owner('tile_ready')):
        end = owner('gather')[i+1] if i % 10 != 9 else owner('output')[2*(i//10)]
        s0, s1 = owner('softmax')[2*i:2*i+2]
        p0, p1 = owner('pv')[2*i:2*i+2]
        r = owner('release')[16*i:16*i+16]
        pack = owner('pack')[14*i:14*i+14]
        update = owner('update')[14*i:14*i+14]
        window('gather', owner('gather')[i], ready)
        window('ready_to_softmax0', ready, s0)
        window('softmax0', s0, p0)
        window('qk1_tail', p0, s1)
        require(window('softmax1', s1, r[0]) == (0, 0), 'Work during softmax1')
        require(window('qk', ready, s1) == (QK, 0), 'QK beats')
        require(window('release_to_end', r[0], end) == (PV16, PV32), 'PV beats')
        require(window('ready_to_end', ready, end) == (QK+PV16, PV32), 'Main beats')
        window('pv_to_end', p0, end)
        window('release0_to_issuer0', r[0], labels[1, 'ordinary'][14*i])
        window('release0_to_release1', r[0], r[1])
        window('release0_to_update0', r[0], update[0])
        window('update0_to_release2', update[0], r[2])
        window('release0_to_release2', r[0], r[2])
        window('preload1_to_release', p1, r[8])
        window('last_update_to_end', update[-1], end)
        for b, (start, stop) in enumerate(((p0, r[8]), (p1, end))):
            k = 8*b
            window(f'prep{b}_to_mulmax', start, owner('prepare')[14*i+7*b])
            window(f'prep{b}_to_pack', start, pack[7*b])
            require(window(f'pv{b}_service', r[k], stop) == (PV16//2, PV32//2),
                    f'Batch {b} PV beats')
            window('release_to_rotary', r[k], r[k+7])
            window('rotary_tail', r[k+7], stop)
            for g in range(1, 7):
                window('later_pack_to_release', pack[7*b+g], r[k+g])
                if g < 6:
                    window('steady_release', r[k+g], r[k+g+1])


def summarize(samples, model):
    windows = {}
    for name, records in samples.items():
        cycles = [r['cycles'] for r in records]
        windows[name] = dict(n=len(records), minimum=min(cycles), maximum=max(cycles),
                             mean=mean(cycles), mean_events={
                                 k: mean(r[k] for r in records)
                                 for k in ('instructions', 'hazard', 'warp_waiting', 'k16', 'k32')})
    avg = {k: v['mean'] for k, v in windows.items()}
    service = avg['release_to_end']
    prefix = avg['prep0_to_pack'] + avg['prep1_to_pack']
    sensitivity = []
    for key in ('minimum', 'maximum'):
        suffix = windows['later_pack_to_release'][key]
        gross = service + prefix + 2*suffix
        sensitivity.append(dict(assumed_suffix_each=suffix, logical_gross=gross,
                                utilization=PV/gross))
    return dict(windows=windows,
                pc_utilization=dict(qk=QK/avg['qk'], pv_to_end=PV/avg['pv_to_end'],
                                    release_to_end=PV/service, ready_to_end=(QK+PV)/avg['ready_to_end']),
                logical_gross_sensitivity=sensitivity,
                measured_minus_nominal={k: round(avg[k]-model[k], 8) for k in avg if k in model})


def replay(folder, heads, model):
    def read(name):
        return json.loads((folder / name).read_bytes())

    manifest, run = read('artifact-manifest.json'), read('run.json')
    require(run['run_id'] == folder.name and run['state'] == 'succeeded'
            and manifest['status'] == 'verified' and run['archive'] == manifest, folder.name)
    pc = read('phases.json')
    measured = read('balance.json')['observed']
    require(pc['workload'] == dict(profile='CSA', active_main_heads=heads)
            and not pc['recovered_aliases'], 'Unexpected workload or PC aliases')
    result = dict(run=folder.name, source=read('provenance.json')['commit'], main_heads=heads)
    for mode in ('native', 'mixed'):
        key = f'replay/evidence/{mode}.log'
        path = folder / 'artifacts' / key
        digest = report.sha256(path.read_bytes())
        require(manifest['files'][key] == dict(sha256=digest, size=path.stat().st_size), key)
        labels, joins, total = phases.read(path, {})
        require(total == measured['T_'+mode], mode)
        samples = defaultdict(list)
        for name, cores in labels.items():
            for c, core in enumerate(cores):
                archived = pc['launches'][name]['cores'][c]
                actual = phases.summarize_core(core, name, c, False, heads//16, joins[name])
                require(actual == archived, f'{folder.name} {name} core {c} phases.json')
                if name != 'scanA':
                    collect(samples, core)
        require(len(samples['ready_to_end']) == 8*(heads//16)*10, 'Paired tile coverage')
        result[mode] = dict(ticks=total, log_sha256=digest, **summarize(samples, model))
        if mode == 'mixed':
            raw = report.parse(path, mode)[0]['mixed']
            overlap = balance.overlap(raw, pc)
            require(overlap == measured['concurrent'], 'Mixed join mismatch')
            gap = overlap['consumer_minus_busy']
            result['middle'] = dict(consumer_minus_busy=gap,
                                    later_marker='consumer' if gap > 0 else 'scan' if gap < 0 else 'tie',
                                    main_beat_live_fraction=overlap['main_beats_with_live_index_fraction'],
                                    status_tail=overlap['status_after_later_marker'])
    return result


def analyze(root):
    require(root.is_absolute(), 'Pass the absolute E12 results directory')
    model = nominal(root)
    return dict(model=model, beats_per_pair_of_batches=dict(qk_k16=QK, pv_k16=PV16, pv_k32=PV32),
                runs=[replay(root / name, heads, model) for heads, name in ARCHIVES.items()],
                method=[
                    'Run manifests and log SHA-256 checked. Every core phase record and mixed overlap '
                    'recomputed. Samples pool both requests and cores, with ten tiles per cohort.',
                    'One beat carries two positions. PC intervals span issue edges. Counter differences '
                    'count (start,end] across all warps. Hazard and waiting flags are not additive.',
                    'Ready is tile_ready. End is the next gather or first output. PV starts at csa_pv '
                    'for batch 0. Service starts at csa_release group 0. Prep 1 overlaps rotary 0.',
                    'PV utilization = (pv_k16 + pv_k32) / mean clocks. The contiguous PV window '
                    'contains QK1 beats before softmax1. These only count toward QK utilization.',
                    'Nominal alignment assumes softmax0 starts at QK1 start and PV follows softmax0. '
                    'For one-batch Q and S, PV span = (Q - S) + S + pv_pair. Ready span = 2*Q + S + pv_pair.',
                    'Logical gross = both first preparations + service. First PACK completion lacks a PC. '
                    'Use observed PACK-to-release extrema from ordinary groups 1 through 6 as suffix '
                    'scenarios after each first PACK entry. These are neither bounds nor measurements.',
                    'Mixed consumer_minus_busy subtracts the last Folded busy end from the latest '
                    'consumer row_done. An earlier consumer marker leaves scan B on the critical path.'
                ])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results_root', type=Path)
    print(json.dumps(analyze(parser.parse_args().results_root), indent=2))
