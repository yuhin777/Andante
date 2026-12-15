"""Bind a sealed C12 H16 pair to both final diagnostic graphs. No EDA execution."""
import argparse
from collections import Counter
import csv
import gzip
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

from activity import Bit, Window, bit_name, put, require, saif, sha, verify

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from c12_point import PERIOD, SLOT, verify_graph

# Frozen inputs only. No fallback to the unbuffered graph, old workload or another service point.
PAIR = 'f14fdac18a1a5dc584a28bb1b8306cfd7553887976863504d57592348c5619bb'
GRAPH = 'f6e7e6cfe31cf7066ddbb51bc49d1e524196d6c5e40450bd2ede6a5f7ab9fd4d'
PATCH = dict(zip(('root_repair.py', 'root_repair_graph.py', 'technology.py'), (
    '873e451bd187b7b1a50d40fdf67f06bdc8d3f92d5a092a9642744158f6dbcc70',
    '433554f612f22f077f76a3f1dd7d8402f5d93e6ffca7dcff36fb9bc8bcb5393b',
    'e3fd3c86afd5e9dbd7cbafe26020f7393649f79fde41fd3445d32bece26cbf67')))
STAGE = '1f3d10329159b346ed10ab2919458af7db4b1a1e61a5b9f39c8b5c08b2919942'
ADAPTER = {'drivers.py': '9a147e639893252247de38d8b52c3c580a808d5798589c7affc58319a40d9a2c',
           'saif.py': '476f3fca2596f4e8bfc285530ef409ec0fcb758e8d1744ad8ba429684bd9120b'}
RAW = {
    'native': ('3c3af50ea19a65bf91d86fd5502db8dc38944b68a7855fd7479437566a135d51',
               '10bd4a8b2eea981876255822964179b6696d383675978bc7a0cfe2532ead6710'),
    'andante': ('cc55a73274bcb160838814e51e44d45f60981d439563b8fb61f93111083d180a',
                '5781fc682ef119b0a0f45494314f28be7b19fe8d83e2065746f9e490ac8586d5')}


def check(path, digest):
    require(sha(path) == digest, 'Identity mismatch ' + str(path))
    return path


def read(path):
    return json.loads(path.read_bytes())


def save(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + '\n')


def paths(results):
    base = results/'20261214-v2-c12-integration'
    return base, results/'20261214-v2-ppa-method/pair.json', base/'driver-followup'


def certificates(results):
    base, inventory, prior = paths(results)
    pair = read(check(inventory, PAIR))
    graph = read(check(prior/'release.json', GRAPH))
    require(graph['parent'] == PAIR, 'Unmatched release')
    run = pair['replays']['c12-3333ps']
    require(dict(HISTORY='24576', HEAD_BATCHES='2', DOTS3='0', CSA_SCHEDULE='combined',
                 RF_ADDR_BITS='7', F_WORD_BITS='32', OB4_CORE_PS='3333', AXI_SLOT_PS='5000').items()
            <= run['env'].items(), 'Profile mismatch')
    for arm in RAW:
        verify_graph(pair, graph, arm)
        window(run['arms'][arm])
    return pair, graph, run


def helpers(results):
    folder = paths(results)[0]/'cluster-c12'
    adapter = results/'20261214-v2-physical-preflight/power88-qualified/helpers'
    seal = check(folder/'SHA256SUMS', STAGE)
    manifest = {name: digest for digest, name in (line.split(maxsplit=1)
                                                for line in seal.read_text().splitlines())}
    for source in [*folder.glob('*.py'), folder/'banks.json']:
        check(source, manifest[source.name])
    for name, value in ADAPTER.items():
        check(adapter/name, value)
    sys.path[:0] = [str(folder), str(adapter)]
    return folder


def window(row):
    w = Window(row['ticks'], PERIOD, SLOT)
    require(row['configuration'] == 26 and 26 < row['request_A'] < row['request_B'] == w.ticks
            and row['declared_service'] == [PERIOD, SLOT] and row['duration_ps'] == w.duration,
            'Incomplete window or stale period')
    return w


def taps(replay, run, fold):
    archive = check(replay/'12-3333ps/inputs.tgz', run['archive'])
    # The sealed replay's sampler materializes descending, zero-based packed words.
    name = 'experiments/level3-rtl/e12-kernel-performance/v2/taps.py'
    with tarfile.open(archive) as tar:
        source = tar.extractfile(name).read()
    ns = dict(__name__='sealed_taps')
    exec(compile(source, name, 'exec'), ns)
    return dict(ns['probes'](fold))


def samples(trace, row, widths):
    return histories(trace,window(row),widths,row['history_sha256'])


def histories(trace, w, widths, digest):
    from boundary import PREFIX
    seen, named = Counter(), {}
    check(trace,digest)
    with gzip.open(trace, 'rt') as f:
        reader = csv.reader(f, delimiter='\t')
        require(next(reader) == 'path packed_bit samples ones transitions first last'.split(), 'TSV fields')
        for path, *fields in reader:
            i, ticks, ones, tc, first, last = map(int, fields)
            require(i == seen[path] and ticks == w.ticks and path in widths, 'Scope or tick mismatch')
            seen[path] += 1
            val = Bit(ones, tc, first, last).check(ticks)
            if path.startswith(PREFIX):
                key = bit_name(path.removeprefix(PREFIX), widths[path]-1, 0, i)
                put(named, key, val)
    require(seen == widths, 'Wrong sampler width')
    return named


def domain(name):
    if not name.startswith('gen_core['):
        return 'ports'
    for block in ('u_smem_fabric', 'u_simt_core', 'u_tensor', 'gen_fold.engine'):
        if block in name:
            return block
    raise ValueError('Unclassified core signal ' + name)


def pin_map(out, w, named, stats, banks, net, receipt, inventory):
    from annotation import Pins, aliases
    from boundary import PINS
    from cluster import TOP
    from drivers import index
    from saif import instance_paths

    hierarchy = instance_paths(stats, TOP)
    pins = Pins({key:(b.ones, b.tc) for key,b in named.items()}, w.ticks)
    with net.open() as f:
        counts = index(f, hierarchy, TOP, pins)
    require(counts['cells'] == receipt['cell_count'] - len(banks), f'Cell count {counts}')
    expected = {bit_name(pin,n-1,0,i) for pin,n in PINS.items() for i in range(n)}
    require({pin for pin in pins.entries if '/' not in pin} == expected
            and counts['primary_inputs'] == len(expected) == 975, 'Primary coverage')
    for name, pin, role in aliases(banks, hierarchy):
        require('{' + pin.rsplit('/',1)[0] + '}' in inventory, 'Missing physical bank')
        pins.add(name, pin, role)
    require(pins.counts['smem'] == 2048 and pins.counts['tmem'] == 4096, 'Bank read coverage')
    signals = {}
    table = out/'pins.tsv'
    with table.open('w') as f:
        f.write('pin\tsource\trole\tinverted\tones\ttc\tfirst\tlast\n')
        for pin, (ones, tc, name, role, invert) in sorted(pins.entries.items()):
            b = named[name].invert(w.ticks) if invert else named[name]
            require((b.ones,b.tc) == (ones,tc), 'Pin polarity')
            put(signals,pin,b)
            print(pin,name,role,int(invert),ones,tc,b.first,b.last,sep='\t',file=f)
    activity = out/'activity.saif'
    activity.write_text(saif(w, signals))
    verify(activity.read_text(), w, signals)
    boundary = out/'boundary.saif'
    primary = {pin:b for pin,b in signals.items() if pin in expected}
    boundary.write_text(saif(w, primary))
    verify(boundary.read_text(), w, primary)
    missing = Counter(re.sub(r'\[\d+\]$', '', key) for key in named.keys() - pins.used)
    return dict(index=counts, cluster_bits=len(named), matched_bits=len(pins.used), by_role=pins.counts,
                unique_by_domain=Counter(map(domain,pins.used)), sampled_by_domain=Counter(map(domain,named)),
                selected_pins=len(signals), missing_by_bus=missing, pins_sha256=sha(table),
                saif_sha256=sha(activity), boundary_sha256=sha(boundary), duration_ps=w.duration)


def events(raw, arm, w, banks, model):
    from events import read_log, map_banks
    from storage import validate
    from window import price
    validate(model)
    ticks, bank, events = read_log(raw)
    require(w.ticks == ticks, 'Wrong counter interval')
    totals = map_banks(banks, arm, bank, ticks, events)
    require(not totals['unmet_collision_evidence'], 'Unpriced collision')
    totals.update(removed_banks=banks, cycles=ticks, service=dict(period_ps=PERIOD),
                  parameters=dict(ENABLE_FOLD=int(arm=='andante')))
    # H16 is a partial cohort. Keep the raw diagnostic cost components only.
    owner = {}
    for case in ('low', 'nominal', 'high'):
        costs = price(totals,model,case)
        owner[case] = {k:costs[k] for k in ('components_pj','roles_pj','scorer_wire_sensitivity')}
    return owner


def prepare(results, out, arm):
    folder = helpers(results)
    from cluster import census
    from estimate import clock_caps
    from technology import LIBRARIES

    pair, graph, run = certificates(results)
    row = run['arms'][arm]
    w = window(row)
    base, _, prior = paths(results)
    fold = int(arm == 'andante')
    tag = 'mixed' if fold else 'native'
    replay = results.parents[1]/'e12-kernel-performance/results/ob4-v2-c12-3333ps-ict32-1214a'
    widths = taps(replay, run, fold)
    named = samples(replay/'evidence'/tag/'activity.tsv.gz', row, widths)
    raw = check(replay/'evidence'/(tag+'.log'), row['log_sha256'])
    with raw.open() as f:
        require(f.readline().startswith(f'SERVICE {tag} core_ps={PERIOD} slot_ps={SLOT} '), 'Service')
    control = pair['arms'][arm]
    mapped = base/'ob4-c12-cluster-twin-1214a.reports/artifacts'/arm/'reports'/arm
    stats, logic = [read(check(mapped/name,h)) for name,h in zip(('area.json','logic.json'),RAW[arm])]
    banks = census(stats, fold)['banks']
    require(Counter(banks.values()) == control['bank_roles'], 'Bank census')
    costs = events(raw, arm, w, banks, read(check(folder/'banks.json', pair['model_sha256'])))
    extra = graph['arms'][arm]
    source = prior/extra['run']
    seq = check(results/'20261214-v2-timing-closure/t3-andante-map-a/work/SEQ.lib', LIBRARIES['SEQ'])
    ref = source/'reference'
    interface = check(ref/'interface.lib', control['bank_view_sha256'])
    clock = clock_caps(logic['cell_counts'], seq, interface)
    require(sum(clock['sinks'].values()) == logic['flops'] + len(banks), 'Clock ownership')
    check(ref/'plan.json', extra['plan'])
    check(ref/'allow.json', extra['selection_sha256'])
    for name,digest in PATCH.items():
        check(source/name,digest)
    out.mkdir()
    print('Binding',arm,w,flush=True)
    with tempfile.TemporaryDirectory(dir=out) as scratch:
        trial = Path(scratch)/'graph'
        shutil.copytree(source,trial)
        subprocess.run([sys.executable, '-B', 'root_repair.py', 'patch'], cwd=trial, check=True)
        receipt = read(check(trial/'reports/repair.json', extra['receipt']))
        net = check(trial/'work/netlist.v', extra['final_expanded_sha256'])
        require(receipt['netlist_sha256'] == extra['final_expanded_sha256']
                and receipt['collapsed_sha256'] == control['timed_graph_expanded'], 'Final graph')
        mapping = pin_map(out,w,named,stats,banks,net,receipt,(ref/'banks.tcl').read_text())
    print(arm, mapping['by_role'], mapping['index'], flush=True)
    data = dict(schema='C12-P0-binding-1', inventory=PAIR, release=GRAPH, arm=arm, row=row,
                mapped=control, repair=extra, physical=receipt, taps=sum(widths.values()), mapping=mapping,
                clock=clock, bank=costs, helpers=STAGE, adapter=ADAPTER,
                writer=sha(HERE/'activity.py'), binder=sha(HERE/'bind.py'), qualified_for_power=False)
    save(out/'binding.json', data)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path, help='Main E13 results directory')
    parser.add_argument('out', type=Path, help='Fresh directory')
    parser.add_argument('arm', choices=RAW)
    args = parser.parse_args()
    prepare(args.results.resolve(), args.out, args.arm)
