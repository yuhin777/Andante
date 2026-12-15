#!/usr/bin/env python3
"""Compare observed CSA group release intervals with the schedule model."""
import argparse
import json
from pathlib import Path

from phases import analyze as read_phases, require


def summary(values):
    ordered = sorted(values)
    return dict(count=len(values), minimum=ordered[0], maximum=ordered[-1],
                mean=sum(ordered)/len(ordered), median_low=ordered[(len(ordered)-1)//2],
                p95=ordered[(95*len(ordered)-1)//100])


def analyze(folder):
    p = read_phases(folder)
    require(p['workload']['profile'] == 'CSA', 'the BF16 path has no K32 groups')
    # One group issues four M8 x N32 commands with two positions per beat.
    resource_floor = 4*8*32//2
    nominal = 96+144+96+160+100-32
    isolated = 632
    first = p['launches']['nativeA']['cores'][0]['rows'][0]['cohorts'][0]['tiles'][0]
    issuer_note = ('Issue PCs are on warp 0 for PV0 and warp 1 for PV1.'
                   if 'qk_join' in first else 'Warp 1 starts are separate.')
    result = dict(active_beats_per_group=resource_floor, modeled_owner=nominal,
                  modeled_isolated=isolated, modeled_margin=isolated-nominal,
                  measurement=f'Warp 0 release PC to next release PC. {issuer_note} '
                              'The markers precede acceptance and include waits. The interval from '
                              'release 6 to rotary release 7 includes prescale and a final wait. '
                              'The steady ordinary comparison uses only intervals 1 through 5. '
                              'No group completion or isolated service is inferred from a marker.')
    for mode, launches in [('native', ['nativeA', 'nativeB']), ('mixed', ['mixed', 'attendB'])]:
        owner, issuer, lag = [[] for _ in range(7)], [[] for _ in range(6)], [[] for _ in range(7)]
        batches = delayed = 0
        for label in launches:
            for core in p['launches'][label]['cores']:
                for row in core['rows']:
                    for cohort in row['cohorts']:
                        for tile in cohort['tiles']:
                            for b in (0, 1):
                                r = tile['release'][8*b:8*b+8]
                                w = tile['ordinary'][7*b:7*b+7]
                                require(len(r) == 8 and len(w) == 7, 'missing release')
                                for i in range(7):
                                    require(r[i] <= w[i] and r[i] < r[i+1], 'group order')
                                    delayed += w[i] >= r[i+1]
                                    owner[i].append(r[i+1]-r[i])
                                    lag[i].append(w[i]-r[i])
                                    if i < 6:
                                        issuer[i].append(w[i+1]-w[i])
                                batches += 1
        require(batches == p['workload']['active_main_heads']*10, 'batch coverage')
        regular = [v for group in owner[1:6] for v in group]
        result[mode] = dict(batches=batches, owner_by_group=list(map(summary, owner)),
                            issuer_by_group=list(map(summary, issuer)), release_to_issuer=list(map(summary, lag)),
                            starts_at_or_after_next_release=delayed, steady_release=summary(regular),
                            mean_over_active_beats=sum(regular)/len(regular)-resource_floor,
                            mean_over_modeled_owner=sum(regular)/len(regular)-nominal,
                            samples_above_model=sum(v > nominal for v in regular),
                            samples_above_isolated=sum(v > isolated for v in regular))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evidence_dir', type=Path)
    print(json.dumps(analyze(parser.parse_args().evidence_dir), indent=2))
