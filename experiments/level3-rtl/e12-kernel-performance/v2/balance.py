#!/usr/bin/env python3
"""Separate measured V2 time, observed overlap and a matched isolated-stage estimate."""

import argparse
import json
from pathlib import Path

import phases
import report
from phases import require


def critical(pc, label):
    view = pc['launches'][label]
    index = view['critical_consumer_core']
    return index, view['cores'][index]


def native_partition(native, pc):
    parts = {}
    for label, launch in native['launches'].items():
        index, core = critical(pc, label)
        score = core['warp0_disjoint']['score']['cycles']
        exact = core['warp0_disjoint']['selection']['cycles']
        # For BF16, readiness includes the fenced move into the consumer layout.
        n = core['N_q']
        main = core['overlapping_windows']['main']['cycles']
        other = launch['elapsed'] - n - main
        handoff = core['warp0_disjoint']['list_handoff']['cycles']
        moved = n - score - exact
        gaps = sum(core['outside_owner_rows'].values())
        require(0 <= moved <= handoff and
                other == gaps + core['warp0_disjoint']['return']['cycles'] + handoff - moved,
                label + ' Native partition')
        parts[label] = dict(critical_core=index, score=score, selection=exact,
                            list_move=moved, N=n, M=main, U=other)
    for field in ('N', 'M', 'U'):
        parts[field] = sum(parts[k][field] for k in native['launches'])
    require(parts['N'] + parts['M'] + parts['U'] + native['configuration'] == native['ticks'],
            'Native time closure')
    require(parts['N'] == pc['native_share']['N_A'] + pc['native_share']['N_B'],
            'critical core mismatch')
    parts['score_selection_share'] = parts['N']/native['ticks']
    parts['meets_half'] = 2*parts['N'] >= native['ticks']
    return parts


def overlap(launch, pc):
    """The counters observe accepted beats, not merely intersecting PC windows."""
    active = []
    for c, core in enumerate(launch['cores']):
        h, v = core['HART'], core['V2']
        main = v['k16'] + v['k32']
        busy, live = h['main_while_fold_busy'], launch['axi']['concurrent'+str(c)]
        require(0 <= live <= busy <= main and live <= h['fold_live'] and
                busy <= h['fold_busy'], 'mixed issue conservation')
        active.append(dict(core=c, main_beats=main, while_busy=busy, while_live=live,
                           busy_end=h['fold_last']+1, groups=h['groups'],
                           group_clocks=h['service'], merge_clocks=h['fold_merge']))
    last_busy = max(x['busy_end'] for x in active)
    last_consumer = max(c['last_row_done'] for c in pc['launches']['mixed']['cores'])
    end = launch['join']['status_end']
    require(max(last_busy, last_consumer) <= end, 'mixed join')
    return dict(cores=active, main_beats_with_live_index_fraction=(
                    sum(x['while_live'] for x in active)/sum(x['main_beats'] for x in active)),
                last_busy_end=last_busy, last_consumer_row_done_pc=last_consumer,
                consumer_minus_busy=last_consumer-last_busy,
                status_after_later_marker=end-max(last_busy, last_consumer))


def analyze(folder):
    data, pc = report.analyze(folder), phases.analyze(folder)
    native, mixed = (data['arms'][k] for k in ('native', 'mixed'))
    part = native_partition(native, pc)
    f = mixed['configuration']
    a, middle, b = (mixed['launches'][key] for key in ('scanA', 'mixed', 'attendB'))
    ia, both, cb = a['elapsed'], middle['elapsed'], b['elapsed']
    require(f + ia + both + cb == mixed['ticks'], 'Andante time closure')
    measured = dict(F=f, native=part, T_native=native['ticks'], I_A=ia, middle=both, C_B=cb,
                    T_mixed=mixed['ticks'], concurrent=overlap(middle, pc))
    # No extra launches in the timing pair. Reuse the residual from the observed
    # standalone launch and replace only the work specific to this request.
    def scan_work(launch):
        return max(c['HART']['service'] + c['HART']['fold_merge'] for c in launch['cores'])
    extras_i = ia - scan_work(a)
    extras_c = cb - part['nativeB']['M']
    ib = extras_i + scan_work(middle)
    ca = extras_c + part['nativeA']['M']
    require(ib > 0 and ca > 0, 'isolated stage estimate')
    ideal = f + ia + max(ib, ca) + cb
    model = dict(I_A_residual=extras_i, C_B_minus_native_M_B=extras_c, I_B=ib, C_A=ca,
                 ratio=ib/ca, within_target=0.8 <= ib/ca <= 1.25,
                 T_serial=f + ia + ca + ib + cb, T_ideal=ideal,
                 observed_minus_ideal=mixed['ticks'] - ideal)
    return dict(workload=pc['workload'], observed=measured, estimated=model, method=[
        'Ticks follow the continuous clock. F covers common setup. U, N and M are disjoint on '
        'the last row_done core for each Native launch. N includes the BF16 list move.',
        'I_A and C_B include their own preloads and status checks. Middle includes both jobs '
        'and their join once. Row_done PCs and writer retirement edges are internal markers.',
        'Live overlap counts core-clocks with an accepted Main K16 or K32 beat and a useful '
        'Folded issue on that same core. Busy also includes non-issue service.',
        'I_B and C_A were not run separately. Estimate I_B by replacing the maximum group plus '
        'merge cost in I_A with the one for B. Estimate C_A by replacing Native M_B in C_B '
        'with Native M_A. Assume unchanged remaining costs including launch and reload.',
        'Serial and ideal are estimates only. The signed observed-minus-ideal term mixes model '
        'error with differences in timing, locality and contention. It cannot isolate a stall.'
    ])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evidence', type=Path)
    print(json.dumps(analyze(parser.parse_args().evidence), indent=2))
