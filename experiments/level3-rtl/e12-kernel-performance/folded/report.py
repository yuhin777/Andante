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


def spans(events, full, native):
    # Intervals belong to the instruction that opens them. No summation
    # across cores when measuring critical-path stage durations.
    edges = defaultdict(list)
    for label, tick in events:
        edges[label].append(tick)
    result = Counter()

    def cost(name, begin, end):
        a, b = edges[begin], edges[end]
        require(len(a) == len(b) == 2 and a[0] < b[0] < a[1] < b[1], (name, a, b))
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
            require(len(edges[label]) == 20, (label, len(edges[label])))
        for (label, start), (_, finish) in zip(events, events[1:]):
            if label in ('gather', 'qk', 'softmax', 'pv', 'attention', 'output'):
                result['phase_' + label] += finish - start
    result['last_row'] = max(edges['row_done'], default=0)
    return result


def summarize(folder, n, scope, mode):
    check = (folder / (mode + '.check')).read_text()
    require(f'PASS {mode} {n} A+B rows=8 H=64 D=128 k=512' in check, (folder, mode))
    if scope == 'full':
        require(check.count('tolerance_misses 0') == 8, 'dense reference')
    launches, total = read(folder / (mode + '.log'))
    native = mode in MODES[:3]
    full = scope == 'full'
    prefix = 'single' if mode == 'single' else 'native'
    order = ([prefix+'A', prefix+'B'] if native else
             ['scanA', 'scanB'] if not full else
             ['scanA', 'mixed', 'attendB'] if mode == 'mixed' else
             ['scanA', 'attendA', 'scanB', 'attendB'])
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
            require(h['groups'] == scan*(n//64) and h['service'] == h['groups']*2170, name)
            require(h['issue'] == scan*n*32 and h['live'] == scan*(n*32-128+64*i), name)
            require(x['idx_rd'+str(i)] == scan*(144+17*(n//64)), name)
            require(h['admitted'] == scan and h['retired'] == scan*64 == x['idx_wr'+str(i)], name)
            require(h['k16'] == consume*327680 and h['k64'] == native*n*32, name)
            require(h['busy'] == 0 or h['last'] - h['start'] + 1 == h['busy'], name)
            s.update({k: h[k] for k in HART[2:]})
            s.update({'state_'+k: v for k, v in state.items()})
            stages.append(spans(x['pc'][i], consume, native))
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
    s['id_reload_bytes'] = int(full and not native) * 8*512*4
    s['id_export_bytes'] = (s['idx_wr0'] + s['idx_wr1'])*64
    for k in ('tc_beats', 'k16', 'k64', 'busy', 'issue', 'live', 'instructions'):
        total[k+'_pct'] = 100*s[k]/(2*time)
    total['live_while_busy_pct'] = 100*s['live']/s['busy'] if s['busy'] else 0.
    total['tc_and_live'] = s['concurrent0'] + s['concurrent1']
    total['index'] = s['index']
    total['simulation'] = scope
    total['tokens'] = n
    return {**total, **s}, launches


def report(base):
    rows, detail = [], {}
    for n in (24576, 49152):
        for scope in ('full', 'index'):
            folder = base / f'{n}-{scope}'
            if not folder.exists():
                continue
            modes = MODES if scope == 'full' else ('native','serial')
            group = {}
            for m in modes:
                row, detail[f'{n}-{scope}-{m}'] = summarize(folder, n, scope, m)
                rows.append(row)
                group[m] = row
            best = min((group[m] for m in modes if m in ('native','single')), key=lambda r:r['cycles'])
            for m, r in group.items():
                r['baseline'] = best['mode']
                r['speedup'] = best['cycles']/r['cycles']
                if scope == 'index':
                    r['index_speedup'] = r['speedup']
            if scope == 'index':
                continue
            def hashes(m):
                lines = (folder/m/'samples.sha256').read_text().splitlines()
                return {x.split()[1]: x.split()[0] for x in lines}

            for a, b in (('native', 'idle'), ('single', 'native'), ('serial', 'mixed')):
                require(hashes(a) == hashes(b), f'{a} versus {b} samples differ')
            for i in range(2):
                key = f'loads{i}.bin'
                require(hashes('native')[key] == hashes('mixed')[key], key)
            require(group['idle']['cycles'] == group['native']['cycles'], 'idle drift')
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
