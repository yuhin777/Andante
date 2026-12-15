#!/usr/bin/env python3
"""Reduce paired V2 PC issue traces. Usage: python3 phases.py EVIDENCE_DIR > phases.json"""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import tarfile


# sim.cpp samples these counters through the marker issue edge, per core.
COUNTERS = ('k64', 'k16', 'instructions', 'hazard', 'smem_blocked', 'gmem_blocked',
            'warp_waiting', 'k32')
ORDERS = {'native': ('nativeA', 'nativeB'), 'mixed': ('scanA', 'mixed', 'attendB')}


def require(ok, message):
    if not ok:
        raise ValueError(message)


@dataclass(frozen=True)
class Edge:
    tick: int
    counts: tuple


def launch_order(mode):
    # These controls use the Native launch protocol on either cluster.
    if mode in ('idle', 'resident', 'resident_idle'):
        return ORDERS['native']
    return ORDERS[mode]


def symbol_aliases(folder, archive_name='programs.tgz'):
    """sim.cpp keeps the last matching text symbol at a linked address."""
    aliases = {}
    path = folder / archive_name
    if path.exists():
        with tarfile.open(path, 'r:gz') as archive:
            for member in archive:
                name = Path(member.name)
                if not member.isfile() or name.name != 'kernel.nm':
                    continue
                at = defaultdict(list)
                for line in archive.extractfile(member):
                    fields = line.decode().split()
                    if len(fields) != 3 or fields[1] != 'T':
                        continue
                    pc, _, label = fields
                    if label == 'submit' or label.startswith('csa_') and label != 'csa_mma_block':
                        at[pc].append(label)
                for labels in at.values():
                    if len(labels) > 1:
                        aliases.setdefault(name.parent.name, {})[labels[-1]] = labels
    return aliases


def read(path, aliases):
    launches = defaultdict(lambda: [defaultdict(list), defaultdict(list)])
    total = None
    joins = {}
    previous = {}
    with path.open() as log:
        for line in log:
            words = line.split()
            if not words:
                continue
            if words[0] == 'TOTAL':
                require(total is None and words[1] == path.stem, line)
                total = int(words[2])
            elif words[0] == 'JOIN':
                joins[words[1]] = list(map(int, words[2:5]))
            elif words[0] == 'PC':
                require(len(words) == 14, f'Expected V2 PC record in {path}: {line}')
                _, launch, core, tick, token, *data = words
                core = int(core)
                warp = int(data.pop(7))
                edge = Edge(int(tick), tuple(map(int, data)))
                require(core in (0, 1) and warp in (0, 1, 2), line)
                old = previous.get((launch, core))
                if old:
                    require(old.tick < edge.tick and all(0 <= y-x <= edge.tick-old.tick
                            for x, y in zip(old.counts, edge.counts)), f'PC counter order: {line}')
                previous[launch, core] = edge
                for label in aliases.get(launch, {}).get(token, [token]):
                    launches[launch][core][warp, label.removeprefix('csa_')].append(edge)
    require(total and tuple(launches) == launch_order(path.stem), f'Incomplete pair in {path}')
    if joins:
        require(tuple(joins) == tuple(launches) and list(joins.values())[-1][2] == total,
                f'Incomplete timing in {path}')
    return launches, joins, total


class Windows:
    """Accumulate non-overlapping occurrences of each named window."""
    def __init__(self):
        self.cost = defaultdict(Counter)
        self.last = {}

    def add(self, name, a, b):
        require(self.last.get(name, 0) <= a.tick <= b.tick,
                f'Overlapping or reversed {name} at {a.tick}..{b.tick}')
        self.last[name] = b.tick
        cost = self.cost[name]
        cost.update(windows=1, cycles=b.tick-a.tick)
        for key, x, y in zip(COUNTERS, a.counts, b.counts):
            cost[key] += y-x

    def summary(self):
        result = {}
        for name, cost in self.cost.items():
            cycles = cost['cycles']
            beats = cost['k64'] + cost['k16'] + cost['k32']
            require(beats <= cycles, f'Conflicting tensor counts in {name}')
            result[name] = dict(cost, core_dot_issue_fraction=beats/cycles if cycles else None,
                                instructions_per_cycle=cost['instructions']/cycles if cycles else None)
        return result


def utilization(window, activity, padding=0):
    """Attribute only the requested work to its full elapsed window."""
    cycles = window['cycles']
    positions = {k: 2*activity[k] for k in ('k64', 'k16', 'k32')}
    useful = sum(positions.values()) - padding
    require(cycles > 0 and 0 <= useful <= 2*cycles, 'Invalid phase utilization')
    return dict(cycles=cycles, accepted_positions=positions, padding_positions=padding,
                useful_positions=useful, useful_fraction=useful/(2*cycles))


def ticks(edges):
    return [e.tick for e in edges]


def summarize_core(labels, launch, core, dots, cohorts, clock):
    native = launch.startswith('native')
    context = f'{launch} core {core}'
    assigned = set()

    def take(label, count, warp=0):
        events = labels.get((warp, label), [])
        require(len(events) == count,
                f'{context} warp {warp} {label}: expected {count}, got {len(events)}')
        assigned.add((warp, label))
        return events

    def ordered(*edges):
        require(all(a.tick <= b.tick for a, b in zip(edges, edges[1:])),
                f'{context} unexpected PC order {ticks(edges)}')

    result = {}
    if launch in ('scanA', 'mixed'):
        wid = 0 if launch == 'scanA' else 2
        attempts = labels.get((wid, 'submit'), [])
        require(attempts, f'{context} missing submit')
        result['submit'] = dict(warp=wid, request='A' if launch == 'scanA' else 'B',
                                issue_ticks=ticks(attempts))
        if launch == 'scanA':
            return result
        assigned.add((wid, 'submit'))

    # Warp 0 covers exactly two rows. Warp 1 stays alive across both in a
    # Folded launch. Slot 12 transfers one Native helper into the issuer.
    owner = Windows()
    overlap = Windows()
    roles = [Windows() for _ in range(3)]
    names = ['attention', 'attention_done', 'row_done']
    names += (['native', 'producer', 'producer_done', 'scores_ready', 'topk', 'selected']
              if native else ['reload'])
    boundary = {name: take(name, 2) for name in names}
    ctas = 2 if native else 1
    lifetimes = list(zip(take('issuer', ctas, 1), take('issuer_done', ctas, 1)))
    result['issuer_cta_ticks'] = [ticks(pair) for pair in lifetimes]
    for a, b in lifetimes:
        roles[1].add('issuer_entry_to_exit', a, b)
    if native:
        for w in (1, 2):
            for a, b in zip(take('worker', 2, w), take('worker_ready', 2, w)):
                roles[w].add('score_helper', a, b)

    tiles = 64 if dots else 10
    batches = 1 if dots else 2
    count = 2*cohorts*tiles
    groups = 1 if dots else 14
    cohort_starts = boundary['attention'] if dots else take('cohort', 2*cohorts)
    outputs = take('output', 2*cohorts*batches)
    gathers = take('gather', count)
    ready = take('tile_ready', count)
    qk = take('qk', count*batches, 1)
    qk_done = take('qk_done', count*batches, 1)
    split = (0, 'qk_join') in labels
    ahead = (0, 'next_map') in labels
    if ahead:
        next_map = take('next_map', count-2*cohorts)
        next_ready = take('next_ready', count-2*cohorts)
    if split:
        require(not dots, 'unexpected BF16 schedule')
        qk_join = take('qk_join', count)
        softmax = [x for pair in zip(take('softmax', count), take('softmax', count, 1))
                   for x in pair]
        setup = take('owner_begin', count)
        prepared = take('owner_ready', count)
        soft_wait = take('wait_softmax', count)
        soft_end = take('softmax_ready', count, 1)
    else:
        softmax = take('softmax', count*batches)
    packs = take('pack', count*groups)
    updates = take('update', count*groups)
    releases = take('release', count*(1 if dots else 16))
    if dots:
        pv_issue = take('pv', count, 1)
    else:
        pv = take('pv', count*2)
        prepare = take('prepare', count*14)
        prescale = take('prescale', count*2)
        if split:
            local = take('self_issue', count*8)
            returned = take('self_return', count*8)
            remote = take('ordinary', count*7, 1)
            ordinary = [x for i in range(count)
                        for x in local[8*i:8*i+7] + remote[7*i:7*i+7]]
            rotary = [x for pair in zip(take('self_rotary', count), take('rotary', count, 1))
                      for x in pair]
        else:
            ordinary = take('ordinary', count*14, 1)
            rotary = take('rotary', count*2, 1)

    def tile(i, end):
        start, publish = gathers[i], ready[i]
        j = i*batches
        q = qk[j:j+batches]
        done = qk_done[j:j+batches]
        soft = softmax[j:j+batches]
        last = updates[(i+1)*groups-1]
        ordered(start, publish, q[0], soft[0], soft[-1], last, end)
        for a, b in zip(q, done):
            roles[1].add('qk_issue_to_commit_return', a, b)
        ordered(done[-1], soft[-1])
        owner.add('gather', start, publish)
        owner.add('qk_wait', publish, soft[0])
        joined = qk_join[i] if split else soft[-1]
        overlap.add('qk_with_startup_and_drain', publish, joined)
        record = dict(gather=start.tick, tile_ready=publish.tick, qk=ticks(q),
                      qk_done=ticks(done), softmax=ticks(soft), final_update=last.tick, end=end.tick)
        if ahead and (i+1) % tiles:
            z = i-i//tiles
            ordered(publish, next_map[z], next_ready[z], soft[0])
            overlap.add('translate_next', next_map[z], next_ready[z])
            record.update(next_map=next_map[z].tick, next_ready=next_ready[z].tick)
        if dots:
            prep = packs[i]
            release = releases[i]
            issue = pv_issue[i]
            ordered(soft[0], prep, release, issue, last)
            owner.add('softmax', soft[0], prep)
            owner.add('pv_prepare', prep, release)
            roles[1].add('pv_issue_to_owner_observation', issue, last)
            record.update(pack=prep.tick, release=release.tick, pv_issue=issue.tick)
        else:
            p = 14*i
            prep, prep1 = pv[j:j+2]
            release, release1 = releases[16*i], releases[16*i+8]
            ordered(soft[0], prep, prepare[p], packs[p], release,
                    updates[p+6], prep1, release1, last)
            owner.add('softmax', soft[0], prep)
            overlap.add('qk_with_softmax_0', soft[0], prep)
            overlap.add('qk_with_pv_prepare_0', prep, joined)
            if split:
                ordered(packs[p], prepare[p+1], packs[p+1], prepare[p+2], setup[i],
                        prepared[i], joined, release)
                ordered(prepared[i], soft[1], soft_end[i], prep1)
                ordered(updates[p+6], soft_wait[i], prep1)
                for g in range(8):
                    k = i*8+g
                    ordered(releases[16*i+g], local[k], returned[k],
                            releases[16*i+g+1] if g < 7 else updates[p+6])
                    roles[0].add('self_issue_to_commit_return', local[k], returned[k])
                owner.add('pv_prepare', prep, release)
                roles[1].add('softmax', soft[1], soft_end[i])
                overlap.add('pv_with_softmax_1', soft[1], soft_end[i])
                overlap.add('softmax_join', soft_wait[i], prep1)
                record.update(qk_join=joined.tick, owner_begin=setup[i].tick,
                              owner_ready=prepared[i].tick, wait_softmax=soft_wait[i].tick,
                              softmax_ready=soft_end[i].tick,
                              self_return=ticks(returned[8*i:8*i+8]))
            else:
                ordered(packs[p], soft[1], release)
                owner.add('pv_prepare', prep, soft[1])
                owner.add('softmax', soft[1], release)
                overlap.add('pv_with_softmax_1', soft[1], release)
            for b, limit in enumerate((release1, end)):
                offset = p+7*b
                for g in range(7):
                    k = offset+g
                    ordered(prepare[k], packs[k], releases[16*i+8*b+g], ordinary[k],
                            updates[k], limit)
                ordered(prescale[j+b], releases[16*i+8*b+7], rotary[j+b], limit)
                issuer = roles[0 if split and b == 0 else 1]
                issuer.add('pv_issue_to_owner_observation', ordinary[offset], limit)
                issuer.add('ordinary_to_rotary_issue', ordinary[offset], rotary[j+b])
                issuer.add('rotary_issue_to_owner_observation', rotary[j+b], limit)
            record.update(pv_prepare=[prep.tick, prep1.tick], pack=ticks(packs[p:p+14]),
                          prepare=ticks(prepare[p:p+14]),
                          release=ticks(releases[16*i:16*i+16]), ordinary=ticks(ordinary[p:p+14]),
                          rotary=ticks(rotary[j:j+2]), prescale=ticks(prescale[j:j+2]),
                          update=ticks(updates[p:p+14]))
        owner.add('pv_until_final_update', release, last)
        owner.add('final_update_and_drain', last, end)
        overlap.add('pv_with_preparation_and_drain', prep, end)
        overlap.add('pv_from_first_release', release, end)
        return record

    rows = []
    for r in range(2):
        e = {k: markers[r] for k, markers in boundary.items()}
        first = e['native' if native else 'reload']
        row = dict(row=core+2*r, owner_ticks={k: v.tick for k, v in e.items()}, cohorts=[])
        rows.append(row)
        if native:
            ordered(first, e['producer'], e['producer_done'], e['scores_ready'], e['topk'],
                    e['selected'], e['attention'])
            owner.add('score', first, e['scores_ready'])
            owner.add('selection', e['scores_ready'], e['selected'])
            owner.add('list_handoff', e['selected'], e['attention'])
            roles[0].add('producer_body', e['producer'], e['producer_done'])
            roles[0].add('score_join', e['producer_done'], e['scores_ready'])
            roles[0].add('selector_body_and_fence', e['topk'], e['selected'])
            row['worker_ticks'] = {str(w): [labels[w, key][r].tick for key in ('worker', 'worker_ready')]
                                   for w in (1, 2)}
            row['list_ready'] = e['attention' if dots else 'selected'].tick
            row['N_q_contribution'] = row['list_ready'] - first.tick
        else:
            owner.add('reload', first, e['attention'])
            row['list_ready'] = e['attention'].tick
        overlap.add('row', first, e['row_done'])
        overlap.add('main', e['attention'], e['attention_done'])
        if not dots:
            owner.add('row_setup', e['attention'], cohort_starts[r*cohorts])
        for c in range(cohorts):
            h = r*cohorts+c
            out = outputs[h*batches:(h+1)*batches]
            finish = cohort_starts[h+1] if c+1 < cohorts else e['attention_done']
            ordered(*out, finish)
            owner.add('query_and_init', cohort_starts[h], gathers[h*tiles])
            work = []
            for i in range(h*tiles, (h+1)*tiles):
                ready_for_next = gathers[i+1] if (i+1) % tiles else out[0]
                work.append(tile(i, ready_for_next))
            owner.add('output', out[0], finish)
            row['cohorts'].append(dict(first_head=8*batches*c, start=cohort_starts[h].tick,
                                       tiles=work, output=ticks(out), end=finish.tick))
        owner.add('return', e['attention_done'], e['row_done'])
        issuer = lifetimes[r if native else 0]
        ordered(issuer[0], qk[r*cohorts*tiles*batches], qk_done[(r+1)*cohorts*tiles*batches-1],
                issuer[1])
    require(sum(x['cycles'] for x in owner.cost.values()) == overlap.cost['row']['cycles'],
            f'{context} disjoint owner partition')
    require(not set(labels)-assigned, f'{context} unassigned events {set(labels)-assigned}')
    # Batch 1 QK can continue during batch 0 PV preparation. The owner
    # releases the first packed PV operands only after all QK has drained.
    qk_full = overlap.cost['qk_with_startup_and_drain']
    pv_full = overlap.cost['pv_with_preparation_and_drain']
    pv_work = overlap.cost['pv_from_first_release']
    require(all(qk_full[k]+pv_work[k] == overlap.cost['main'][k]
                for k in ('k64', 'k16', 'k32')), f'{context} unattributed Main beats')
    result['phase_utilization'] = dict(qk=utilization(qk_full, qk_full),
                                       pv=utilization(pv_full, pv_work))
    result.update(rows=rows, last_row_done=boundary['row_done'][-1].tick,
                  warp0_disjoint=owner.summary(), overlapping_windows=overlap.summary(),
                  warp_windows={str(w): stages.summary() for w, stages in enumerate(roles)
                                if stages.cost})
    if native:
        result['N_q'] = sum(row['N_q_contribution'] for row in rows)
        # Both fixed histories end on a complete Native panel. The final
        # score panel computes padding, which the causal selector discards.
        padded = sum(3-r if dots else int(r < 3) for r in (core, core+2))
        score = owner.cost['score']
        result['phase_utilization']['score'] = utilization(score, score, padded*64*2)
    if clock:
        start, done, end = clock
        starts = boundary['native' if native else 'reload']
        gaps = dict(launch_to_first_row=starts[0].tick-start,
                    between_rows=starts[1].tick-boundary['row_done'][0].tick,
                    last_row_to_done=done-boundary['row_done'][1].tick,
                    readback=end-done)
        require(min(gaps.values()) >= 0 and sum(gaps.values())+overlap.cost['row']['cycles'] == end-start,
                f'{context} launch partition')
        result['outside_owner_rows'] = gaps
    return result


def analyze(folder):
    folder = Path(folder)
    aliases = symbol_aliases(folder)
    result = {'recovered_aliases': aliases, 'launches': {}}
    share = {}
    for mode in ORDERS:
        launches, joins, total = read(folder / f'{mode}.log', aliases)
        if mode == 'native':
            first = launches['nativeA'][0]
            dots = bool(first.get((1, 'pv')))
            cohorts = 1 if dots else len(first[0, 'cohort'])//2
            require(cohorts in (1, 2, 4), 'Unknown V2 cohort count')
            result['workload'] = dict(profile='dots3' if dots else 'CSA',
                                      active_main_heads=8 if dots else 16*cohorts)
            split = (0, 'qk_join') in first
            ahead = (0, 'next_map') in first
            share['T_native'] = total
        for name, labels in launches.items():
            cores = [summarize_core(x, name, c, dots, cohorts, joins.get(name))
                     for c, x in enumerate(labels)]
            launch = dict(cores=cores)
            result['launches'][name] = launch
            if name != 'scanA':
                critical = max(range(2), key=lambda c: cores[c]['last_row_done'])
                launch['critical_consumer_core'] = critical
                if mode == 'native':
                    share['N_'+name[-1]] = cores[critical]['N_q']
    share['fraction'] = (share['N_A'] + share['N_B']) / share['T_native']
    share['meets_half'] = share['fraction'] >= .5
    result['native_share'] = share
    result['method'] = [
        'All ticks use the continuous arm clock. Intervals are [start,end) between PC issue edges.',
        'Cumulative counters include the sampled edge. Differences count (start,end] and may shift '
        'a boundary event by one tick. Counts are core-wide, including work on peer warps.',
        'Only warp0_disjoint plus outside_owner_rows partitions a launch for a core. The latter '
        'includes any later completion on the other core or the independent Folded job.',
        'Warp 0 owns gather, softmax, preparation, correction and output. Warp 1 issues QK and PV. '
        'The warp windows and overlapping windows cannot be added to the partition.',
        'QK issue ends at the PC after commit returns. Its full window runs from tile_ready to the '
        'last softmax start. It includes startup, overlapping work and observation latency.',
        'PV runs from first preparation through the next gather or output, including the last '
        'correction. In CSA this overlaps softmax 1. Preparation of batch 1 can overlap rotary 0. '
        'The PV issuer has no per-group completion PC. The next release or owner boundary bounds '
        'completion from above. Dots3 observes completion at update.',
        'Core dot issue fraction counts all formats and stages within each window. Blocked and '
        'waiting flags can coincide with productive issue.',
        'Phase utilization divides useful positions by two times the full window in cycles. '
        'PV work counts only beats from first release, excluding QK during preparation. The '
        'denominator includes the entire preparation and correction span, including softmax 1. '
        'Score excludes the two K64 positions per head for each causal padding key.',
        'The critical consumer core issues the latest row_done, breaking ties toward core 0. '
        'N_q sums native to selected on that core. Dots3 extends to attention, the first observed '
        'PC after the overlapping list move and fence. T_native includes all launch costs.',
        'Folded submission PCs mark attempts only. Writer service, export, publication, join '
        'checks and oracle validation require independent evidence.'
    ]
    if split:
        result['method'][3:5] = [
            'Warp 1 computes QK and the second softmax, warp 0 issues PV0, warp 1 issues PV1. '
            'Warp 0 retains all sigma, preparation and update ownership. Use warp0_disjoint '
            'and outside_owner_rows for time. Peer intervals are non-additive.',
            'QK runs from tile_ready to the warp 0 qk_join PC after the slot 10 wait. '
            'PV0 ordinary markers are warp 0 self_issue. PV1 uses warp 1 ordinary as before. '
            'Both markers precede physical MMA admission. Softmax join includes setup and '
            'observation delay. It need not imply a blocked owner.'
        ]
    if ahead:
        result['method'].append('Gather excludes any earlier map lookahead, which is inside '
                                'the previous tile. Only full elapsed deltas measure gains.')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('evidence_dir', type=Path)
    print(json.dumps(analyze(parser.parse_args().evidence_dir), indent=2))
