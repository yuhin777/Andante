#!/usr/bin/env python3
"""Reduce verified XRT pin traces. All intervals use the same cycle counter."""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

JOIN = """begin done end code_bytes read_bytes write_bytes ar_wait aw_wait w_wait r_pending
b_pending tma0 tma1 load0 load1 store0 store1 idx_rd0 idx_rd1 idx_wr0 idx_wr1 wr_grants
hits misses coalesced installs fills mshr_full wr_full""".split()
HART = """start last busy issue live input_wait merge groups service simultaneous
instructions fp k16 k64 tma window mma parked smem gmem pending exec hazard wb_stall
fp_denied admitted mma_cmd store_wait load_wait tma_wait idx_rd_wait idx_wr_wait retired""".split()
STATE = """issued fp_retry dep_retry wb_retry other_retry fetch exit wait custom local global other""".split()
AXI = "payload r_wait b_wait concurrent0 concurrent1".split()
MODES = ('single', 'native', 'idle', 'serial', 'mixed')


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def fields(names, values):
    require(len(names) == len(values), (names, values))
    return dict(zip(names, map(int, values)))


def read(path):
    result = defaultdict(lambda: {"pc": [[], []], "hart": [None, None], "state": [None, None]})
    total = None
    for raw in path.read_text().splitlines():
        kind, launch, *rest = raw.split()
        if kind == "TOTAL":
            require(total is None, path)
            total = dict(mode=launch, cycles=int(rest[0]), wall_s=float(rest[1]))
        elif kind == "PC":
            core, tick, label = rest[:3]
            if label.startswith('csa_'):
                result[launch]['pc'][int(core)].append((label[4:], int(tick)))
        elif kind in ('JOIN', 'AXI'):
            data = fields(JOIN if kind == 'JOIN' else AXI, rest)
            result[launch].update(data)
        elif kind in ('HART', 'STATE'):
            data = fields(HART if kind == 'HART' else STATE, rest[1:])
            result[launch][kind.lower()][int(rest[0])] = data
        else:
            raise ValueError(raw)
    require(total and total['mode'] == path.stem, path)
    return result, total


def spans(events, full, native, owned_rows, batches):
    # Intervals belong to the instruction that opens them. No summation
    # across cores when measuring critical-path stage durations.
    edges = defaultdict(list)
    for label, tick in events:
        edges[label].append(tick)
    result = Counter()

    def cost(name, begin, end):
        a, b = edges[begin], edges[end]
        if end == 'attention':
            require(len(b) == owned_rows*batches, (name, b))
            b = b[::batches]
        require(len(a) == len(b) == owned_rows and all(x < y for x, y in zip(a, b))
                and all(y < x for y, x in zip(b, a[1:])), (name, a, b))
        result[name] = sum(y - x for x, y in zip(a, b))

    if native:
        cost('native_index', 'native', 'selected')
        cost('produce', 'native', 'scores_ready')
        cost('topk', 'scores_ready', 'selected')
    if full:
        cost('attention', 'selected' if native else 'reload', 'row_done')
        if not native:
            cost('reload', 'reload', 'attention')
        for label in ('gather', 'qk', 'softmax', 'pv'):
            require(len(edges[label]) == 10*owned_rows*batches, (label, len(edges[label])))
        for (label, start), (_, finish) in zip(events, events[1:]):
            if label in ('gather', 'qk', 'softmax', 'pv', 'attention', 'output'):
                result['phase_' + label] += finish - start
    result['last_row'] = max(edges['row_done'], default=0)
    return result


# Derive counters from the published causal bounds, independently of RV64
# preprocessor flags and the fixture's descriptor bytes.
PROFILES = {
    'CSA': (64, 512, lambda n: n//4),
    'GLM': (32, 512, lambda n: n//4),
    'ERNIE': (64, 2048, lambda n: max(0, n-128)),
    'KIMI': (32, 2048, lambda n: n),
    'MISTRAL': (32, 2048, lambda n: n),
}


def summarize(folder, n, scope, mode, profile=None, batches=1):
    heads, budget, bound = PROFILES[profile or 'CSA']
    rows = 16 if profile else 4
    requests = 1 if profile and scope == 'index' else 2
    count = rows*requests
    reqs = 'A' if requests == 1 else 'A+B'
    check = (folder / (mode + '.check')).read_text()
    work = f'{8*batches} attention heads + LSE' if scope == 'full' else 'index'
    require(f'PASS {mode} {n} {reqs} rows={count} H={heads} D=128 k={budget} {work}'
            in check.splitlines(), (folder, mode))
    if scope == 'full':
        require(check.count('tolerance_misses 0') == count*batches, 'dense reference')
    launches, total = read(folder / (mode + '.log'))
    native = mode in MODES[:3]
    full = scope == 'full'
    prefix = 'single' if mode == 'single' else 'native'
    order = ([prefix+'A', prefix+'B'] if native else
             ['scanA', 'scanB'] if not full else
             ['scanA', 'mixed', 'attendB'] if mode == 'mixed' else
             ['scanA', 'attendA', 'scanB', 'attendB'])
    if requests == 1:
        order = order[:1]
    require(list(launches) == order, list(launches))
    s = Counter()
    time = launches[order[0]]['begin']
    s['config'] = time
    for name, x in launches.items():
        require(time == x['begin'] < x['done'] <= x['end'], name)
        time = x['end']
        duration = time - x['begin']
        s[name] = duration
        scan = name.startswith('scan') or name == 'mixed'
        consume = full and not name.startswith('scan')
        require(x['code_bytes'] == 32768, name)
        require(x['read_bytes'] == 64*x['misses'] == 64*x['installs'], name)
        require(x['fills'] >= x['installs'], name)
        require(x['write_bytes'] == 64*x['wr_grants'], name)
        require(x['wr_grants'] == x['store0']+x['store1']+x['idx_wr0']+x['idx_wr1'], name)
        require(x['hits'] + x['misses'] + x['coalesced'] ==
                sum(x[p + str(i)] for p in ('tma','load','idx_rd') for i in range(2)), name)
        for key in JOIN[3:] + AXI:
            s[key] += x[key]
        stages = []
        for i, h in enumerate(x['hart']):
            state = x['state'][i]
            require(state['issued'] == h['instructions'], name)
            tiles = range(i, rows//2, 2) if scan else ()
            groups = sum((bound(n-rows+2*t+2)+15)//16 for t in tiles)
            live = sum(bound(n-rows+2*t+r+1) for t in tiles for r in (0, 1))
            require(h['groups'] == groups and h['service'] == groups*(16*(4+2*heads)+58), name)
            require(h['issue'] == 32*heads*groups and h['live'] == heads*live, name)
            require(x['idx_rd'+str(i)] == len(tiles)*36*(heads//16) + 17*groups, name)
            require(h['admitted'] == len(tiles), name)
            require(h['retired'] == len(tiles)*budget//8 == x['idx_wr'+str(i)], name)
            require(h['k16'] == consume*(rows//2)*batches*163840, name)
            require(h['k64'] == native*(rows//2)*heads*bound(n), name)
            interval = h['last'] - h['start'] + 1 if scan else 0
            require(h['service'] <= h['busy'] <= interval, name)
            require(len(tiles) > 1 or h['busy'] == interval, name)
            s.update({k: h[k] for k in HART[2:]})
            s.update({'state_'+k: v for k, v in state.items()})
            stages.append(spans(x['pc'][i], consume, native, rows//2, batches))
        x['stages'] = stages
        owner = max(range(2), key=lambda i: stages[i]['last_row'])
        x['timing_core'] = owner
        if native or consume:
            s.update({k: v for k, v in stages[owner].items() if k != 'last_row'})
        if scan:
            local = max(h['last'] for h in x['hart']) + 1 - x['begin']
            s['writer_end'] += local
            s['writer_join'] += duration
            s['scan'] += local if name == 'mixed' else duration
        if name == 'mixed':
            s['middle_consumer'] = stages[owner]['last_row'] - x['begin']
            s['middle_writer'] = local
        del x['pc']
    require(time == total['cycles'], mode)
    s['index'] = s['native_index'] if native else s['scan']
    if not native and full:
        s['consumer_launch'] = s['attendA'] + s['attendB'] + s['mixed']
    s['l2_bytes'] = 64*(s['hits'] + s['misses'] + s['coalesced'] + s['wr_grants'])
    s['ddr_bytes'] = s['code_bytes'] + s['read_bytes'] + s['write_bytes']
    s['launches'] = len(order)
    s['tc_beats'] = s['k16'] + s['k64']
    s['id_reload_bytes'] = int(full and not native) * count*budget*4
    s['id_export_bytes'] = (s['idx_wr0'] + s['idx_wr1'])*64
    for k in ('tc_beats', 'k16', 'k64', 'busy', 'issue', 'live', 'instructions'):
        total[k+'_pct'] = 100*s[k]/(2*time)
    total['live_while_busy_pct'] = 100*s['live']/s['busy'] if s['busy'] else 0.
    total['tc_and_live'] = s['concurrent0'] + s['concurrent1']
    total['index'] = s['index']
    total['simulation'] = scope
    total['tokens'] = n
    return {**total, **s}, launches


def report(base, cases=None):
    rows, detail = [], {}
    if cases is None:
        cases = [(f'{n}-{scope}', n, scope, None, 1,
                  MODES if scope == 'full' else ('native', 'serial'))
                 for n in (24576, 49152) for scope in ('full', 'index')
                 if (base / f'{n}-{scope}').exists()]
    for case, n, scope, profile, batches, modes in cases:
        folder = base / case
        group = {}
        for m in modes:
            row, detail[f'{case}-{m}'] = summarize(folder, n, scope, m, profile, batches)
            if profile:
                row.update(profile=profile, rows_per_request=16, requests=1 if scope == 'index' else 2,
                           consumer_heads=8*batches if scope == 'full' else 0)
            rows.append(row)
            group[m] = row
        best = min((group[m] for m in modes if m in ('native','single')), key=lambda r:r['cycles'])
        for m, r in group.items():
            r['baseline'] = best['mode']
            r['speedup'] = best['cycles']/r['cycles']
            if scope == 'index':
                r['index_speedup'] = r['speedup']

        def hashes(m):
            lines = (folder/m/'samples.sha256').read_text().splitlines()
            return {x.split()[1]: x.split()[0] for x in lines}

        for a, b in (('native', 'idle'), ('single', 'native'), ('serial', 'mixed')):
            if a in group and b in group:
                require(hashes(a) == hashes(b), f'{a} versus {b} samples differ')
        if 'idle' in group:
            require(group['idle']['cycles'] == group['native']['cycles'], 'idle drift')
        if scope == 'index':
            continue
        for i in range(2):
            key = f'loads{i}.bin'
            require(hashes('native')[key] == hashes('mixed')[key], key)
        serial, mixed = group['serial'], group['mixed']
        saved = serial['cycles'] - mixed['cycles']
        mixed['hidden_cycles'] = saved
        mixed['overlap_efficiency'] = saved / min(serial['scanB'], serial['attendA'])
        mixed['middle_efficiency'] = (serial['scanB']+serial['attendA']-mixed['mixed']) / min(
            serial['scanB'], serial['attendA'])
        mixed['over_serial'] = serial['cycles']/mixed['cycles']
        require(mixed['tc_and_live'] > 0, 'no simultaneous useful issue')
        # Independent workloads have the same number of complete consumer beats.
        require(len({r['k16'] for r in group.values()}) == 1, 'consumer volume')
    require(len(rows) > 0, base)
    with (base/'summary.csv').open('w', newline='') as out:
        writer = csv.DictWriter(out, list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    (base/'launches.json').write_text(json.dumps(detail, indent=2) + '\n')
    for r in rows:
        print(r['tokens'], r['simulation'], r['mode'], r['cycles'], f"{r['speedup']:.4f}x")


if __name__ == '__main__':
    report(Path(sys.argv[1]))
