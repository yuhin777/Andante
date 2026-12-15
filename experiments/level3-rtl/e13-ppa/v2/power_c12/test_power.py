"""Local C12 history, owner, reader-input and legacy control regressions. No EDA."""
import argparse
from copy import deepcopy
import csv
import gzip
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from activity import Bit, Window, bit_name, clock_check, require, saif, sha, verify
from bind import RAW, certificates, check, helpers, read, save, window
from eligibility import interval, reader, source_pins, timing
from probe import checks, invalid, pieces
from segments import emit


def close(value, target):
    require(math.isclose(value,target,rel_tol=1e-9), f'{value} versus {target}')


def legacy(p, arm, model, tmp):
    """Replay the five-nanosecond controls under their original version and inventory."""
    from annotation import Pins, samples
    from power import integrate, power_values, saif_ps
    archive = p/'20261214-v2-physical-preflight'/f'v2-phys-power-{arm}-1214a/artifacts/reports'
    run = read(archive/'activity.json')
    tag = 'mixed' if arm == 'andante' else 'native'
    trace = p.parents[1]/'e12-kernel-performance/results/ob4-v2-csa88-1214a/artifacts/replay/evidence'/tag
    named,_ = samples(run, trace/'activity.tsv.gz')
    pins = Pins(named,run['cycles'])
    with gzip.open(archive/'pins.tsv.gz','rt') as f:
        for row in csv.DictReader(f,delimiter='\t'):
            pins.add(row['name'],row['pin'],row['role'],bool(int(row['inverted'])))
    old = tmp/'legacy.saif'
    pins.emit(old,tmp/'index.gz')
    check(old,run['artifacts']['activity.saif'])
    require(saif_ps(old) == run['saif_duration_ps'] == 5000*run['cycles'], 'Legacy duration')
    report = check(archive/'power.rpt',run['artifacts']['reports/power.rpt'])
    watts = power_values(report.read_text())
    coverage = {k:int(v) for k,v in map(str.split,(archive/'coverage.rpt').read_text().splitlines())}
    require(coverage['saif'] == len(pins.entries), 'Legacy coverage')
    for case,ref in read(archive/'ledger.json').items():
        data = integrate(run,watts,coverage,model,case)
        for owner,value in data['energy_pj'].items():
            close(value,ref['energy_pj'][owner])
        close(data['pair_pj'],ref['pair_pj'])
        close(data['energy_pj']['clock_pin'],run['external_clock_ff']*.70**2*run['cycles']/1000)
    rows = {r[0]:list(map(float,r[1:5])) for r in map(str.split,report.read_text().splitlines())
            if r and r[0] in {'Combinational','Sequential','Clock','Pad','Macro','Total'}}
    require(len(rows) == 6 and not any(rows['Clock']+rows['Macro']+rows['Pad']), 'Owner overlap')
    total = rows.pop('Total')
    residual = [math.fsum(values)-target for values,target in zip(zip(*rows.values()),total)]
    print('PASS legacy',arm,'byte-exact writer, all owners and models. Group minus Total W',residual)


def current(p,folder,arm,tmp):
    from boundary import PINS, PREFIX, write_inputs
    from power import saif_ps
    from c12_point import verify_graph
    pair, graph, run = certificates(p)
    b,w,bits = source_pins(p,folder,arm)
    m = b['mapping']
    clears = 2 if arm == 'native' else 3
    require(bits['rst_n'] == Bit(w.ticks,0,1,1) and 'clk' not in bits
            and bits['launch_clear_i'] == Bit(clears,2*clears,0,0), 'Reset or launch history')
    wrong = deepcopy(pair)
    wrong['arms'][arm]['parameters']['ATTENTION_ONLY'] = 0
    invalid(lambda: verify_graph(wrong,graph,arm))
    wrong = deepcopy(graph)
    wrong['arms'][arm]['baseline_expanded_sha256'] = graph['arms'][arm]['final_expanded_sha256']
    invalid(lambda: verify_graph(pair,wrong,arm))
    invalid(lambda: window(dict(b['row'],duration_ps=w.ticks*5000)))
    invalid(lambda: window(dict(b['row'],declared_service=[3333,3333])))
    invalid(lambda: window(dict(b['row'],request_B=w.ticks-1)))
    invalid(lambda: interval(w,dict(m,duration_ps=w.duration-1),1))
    incident = interval(w,m,b['physical']['total_um2'])
    require(incident['scenario_latency_ms'] == w.duration/1e9 and
            incident['active_main_heads'] < incident['required_main_heads'], 'Partial heads only')
    # Exercise the actual historical writer on the actual current primary histories.
    captures = {}
    for pin,n in PINS.items():
        bus = [bits[bit_name(pin,n-1,0,i)] for i in range(n)]
        captures[PREFIX+pin] = [(b.ones,b.tc) for b in bus]
    stale = tmp/'stale.saif'
    write_inputs(captures,w.ticks,stale)
    require(saif_ps(stale) == w.ticks*5000 != w.duration, 'Missed period hazard')
    primary = {pin:b for pin,b in bits.items() if '/' not in pin}
    invalid(lambda: verify(stale.read_text(),w,primary))
    invalid(lambda: verify(saif(Window(w.ticks,5000),primary),w,primary))
    invalid(lambda: verify((folder/'activity.saif').read_text().replace('(QN ','(Q '),w,bits))
    invalid(lambda: check(folder/'activity.saif',m['boundary_sha256']))
    # This checks units and owner partition only. The H16 fixture has no whole-power result.
    for scenario in b['bank'].values():
        totals = scenario['components_pj']
        require(set(totals) == {'read','write','standby','ungated_extra'}, 'Unexpected SRAM term')
        for key,total in totals.items():
            close(total,math.fsum(values[key] for values in scenario['roles_pj'].values()))
    clock = b['clock']
    close(clock['total_ff'],sum(clock['cap_ff'][k]*n for k,n in clock['sinks'].items()))
    require(b['qualified_for_power'] is False, 'Accidental promotion')
    print('PASS C12',arm,'ticks',w.ticks,'ps',w.duration,'legacy ps',saif_ps(stale),
          'mapped',m['matched_bits'],'cluster',m['cluster_bits'],'pins',m['selected_pins'])


def bounded(tmp):
    parts,expected = pieces()
    root = tmp/'split'
    root.mkdir()
    keys = list(expected[1])
    table = ['pin\tsource\tinverted'] + [f'{pin}\th[{i}]\t0' for i,pin in enumerate(keys)]
    (root/'pins.tsv').write_text('\n'.join(table)+'\n')
    records = []
    for i,(w,bits) in enumerate(parts):
        dest = root/f'part{i}.tsv.gz'
        with gzip.open(dest,'wt') as f:
            print('path\tpacked_bit\tsamples\tones\ttransitions\tfirst\tlast',file=f)
            for offset,pin in enumerate(keys):
                b = bits[pin]
                print('dut.kernel.cluster.h',offset,w.ticks,b.ones,b.tc,b.first,b.last,sep='\t',file=f)
        records.append(dict(file=dest.name,sha256=sha(dest),start=w.start,ticks=w.ticks,
                            core_ps=w.core_ps,slot_ps=w.slot_ps))
    manifest = root/'manifest.json'
    save(manifest,records)
    widths = {'dut.kernel.cluster.h':len(keys)}
    emit(root,manifest,widths,expected,root/'out')
    records[1]['start'] += 1
    save(manifest,records)
    invalid(lambda:emit(root,manifest,widths,expected,root/'bad'))
    print('PASS split histories, no overlaps or gaps')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results',type=Path)
    parser.add_argument('bindings',type=Path)
    parser.add_argument('--timing',nargs='+',choices=RAW)
    parser.add_argument('--reader',type=Path)
    args = parser.parse_args()
    p = args.results.resolve()
    model = read(helpers(p)/'banks.json')
    checks()
    invalid(lambda: clock_check('core 3333 0 1666\ntime 1ps\ncapacitance 1fF\nvoltage 1v',3333))
    if args.reader:
        print('PASS reader',reader(args.reader))
    for arm in RAW:
        with TemporaryDirectory() as tmp:
            legacy(p,arm,model,Path(tmp))
            current(p,args.bindings/arm,arm,Path(tmp))
            if arm in (args.timing or []):
                print('PASS timing',arm,timing(p,arm,*certificates(p)[:2]))
    with TemporaryDirectory() as tmp:
        bounded(Path(tmp))
