"""Recheck the complete pair without launching EDA. No full-chip power authorization."""
import argparse
from collections import Counter
import csv
import math
from pathlib import Path
import shutil
import tempfile

from activity import Bit, clock_check, put, require, sha, verify
from bind import (ADAPTER, GRAPH, HERE, PAIR, PATCH, PERIOD, RAW, SLOT, STAGE,
                  certificates, check, helpers, paths, prepare, read, samples, save, taps, window)
from c12_point_audit import audit
import probe

# The point is checked against this exact source on both graph rebuilds.
POWER = '''# Template for a separately released full-head experiment.
error "Partial H16 diagnostic is ineligible for E13 power"
source reports/screen.tcl
read_saif -scope dut activity.saif
report_activity_annotation > reports/coverage.rpt
report_activity_annotation -report_annotated > reports/annotated.rpt
report_power -digits 9 > reports/power.rpt
puts "C12_POWER_DONE"
'''


def reader(folder):
    receipt = read(folder/'reader.json')
    code = {name:sha(HERE/name) for name in ('monitor.lib','activity.py','probe.py')}
    require(receipt['schema'] == 'C12-reader-1' and receipt['validated'] is True
            and receipt['failures'] == {} and receipt['sha256'] == code
            and receipt['sta'] == probe.STA_HASH, 'Missing or stale reader proof')
    passed = {}
    with tempfile.TemporaryDirectory() as tmp:
        for label,w,bits,previous in probe.cases():
            trial = probe.prepare(Path(tmp), label, w, bits, previous)
            source = folder/label
            for file in trial.iterdir():
                check(source/file.name, sha(file))
            for name in ('coverage.rpt','cells.rpt','run.log'):
                shutil.copyfile(source/name, trial/name)
            passed[label] = probe.measure(trial,w,bits,previous)
            require(read(source/'readback.json') == read(trial/'readback.json'), 'Reader readback')
    require(receipt['switching_pj'] == passed, 'Unmatched reader measurements')
    for pin,pj in passed['whole'].items():
        require(math.isclose(pj, sum(passed[f'part{i}'][pin] for i in range(3)), rel_tol=2e-5),
                'Split integration')
    return sha(folder/'reader.json')


def timing(results, arm, pair, graph):
    _, inventory, prior = paths(results)
    base = results/'20261215-v2-p0-300mhz'
    stage = base/f'ob4-p0-300-{arm}-1215a'
    reports = base/(stage.name+'.reports')/'artifacts/reports'
    proof = base/(arm+'.json')
    actual = audit(prior, inventory, stage, reports, arm)
    require(actual == read(proof), 'Stored point audit mismatch')
    clock_check((reports/'sta.log').read_text(), PERIOD)
    control = pair['arms'][arm]
    tech = read(reports/'technology.json')
    require(tech['expected_image'] == pair['image'] and tech['sha256'] == control['executed_tech']
            and tech['tools'][str(probe.STA)] == probe.STA_HASH, 'Tool or technology mismatch')
    inputs = read(reports/'point.json')['inputs']
    require({**PATCH, 'c12_point.py':sha(HERE.parent/'c12_point.py'), 'pair.json':PAIR,
             'release.json':GRAPH, 'cross.v.gz':control['graph']['repaired_sha256']}.items()
            <= inputs.items(), 'Stale point inputs')
    check(reports/'interface.lib', control['bank_view_sha256'])
    receipt = read(reports/'repair.json')
    require(receipt['netlist_sha256'] == graph['arms'][arm]['final_expanded_sha256'] == actual['graph']
            and actual['banks'] == control['bank_roles'], 'Unmatched graph or banks')
    return dict(receipt_sha256=sha(proof), screen_sha256=sha(reports/'screen.tcl'),
                graph=actual['graph'], area_um2=actual['area_um2'])


def interval(w, mapping, area):
    require(w.start == 0 and w.core_ps == PERIOD and w.slot_ps == SLOT and
            mapping['duration_ps'] == w.duration and math.isfinite(area) and area > 0,
            'Stale service, activity or area')
    # The observed pair includes only the first H16 cohort. No full-row denominator.
    return dict(ticks=w.ticks, core_ps=w.core_ps, external_slot_ps=w.slot_ps, duration_ps=w.duration,
                requests=2, active_main_heads=16, required_main_heads=64,
                scenario_latency_ms=w.duration/1e9)


def source_pins(results, folder, arm):
    """Check even the unannotated source histories and the retained first/last values."""
    from boundary import PINS
    pair, graph, run = certificates(results)
    b = read(folder/'binding.json')
    row = run['arms'][arm]
    w = window(row)
    m = b['mapping']
    require(b['schema'] == 'C12-P0-binding-1' and b['qualified_for_power'] is False
            and b['inventory'] == PAIR and b['release'] == GRAPH and b['arm'] == arm
            and b['row'] == row and b['mapped'] == pair['arms'][arm]
            and b['repair'] == graph['arms'][arm] and b['helpers'] == STAGE and b['adapter'] == ADAPTER
            and b['writer'] == sha(HERE/'activity.py') and b['binder'] == sha(HERE/'bind.py'),
            'Wrong binding or release')
    fold = int(arm == 'andante')
    tag = 'mixed' if fold else 'native'
    replay = results.parents[1]/'e12-kernel-performance/results/ob4-v2-c12-3333ps-ict32-1214a'
    widths = taps(replay,run,fold)
    named = samples(replay/'evidence'/tag/'activity.tsv.gz', row, widths)
    selected, primary, names, roles = {}, {}, set(), Counter()
    with check(folder/'pins.tsv', m['pins_sha256']).open() as f:
        for line in csv.DictReader(f,delimiter='\t'):
            pin, name, role = (line[k] for k in ('pin','source','role'))
            inv = line['inverted'] == '1'
            require(line['inverted'] in ('0','1') and inv == (role == 'inverted_qn')
                    and (not inv or pin.endswith('/QN')), 'Wrong inversion')
            b0 = named[name]
            b1 = Bit(*(int(line[k]) for k in ('ones','tc','first','last'))).check(w.ticks)
            require(b1 == (b0.invert(w.ticks) if inv else b0), 'Wrong pin history')
            put(selected,pin,b1)
            names.add(name)
            roles[role] += 1
            if role == 'primary':
                require(pin == name and pin.split('[')[0] in PINS, 'Primary mapping')
                put(primary,pin,b1)
    require(roles == m['by_role'] and len(primary) == 975 and len(selected) == m['selected_pins']
            and len(named) == m['cluster_bits'] and len(names) == m['matched_bits']
            and sum(m['missing_by_bus'].values()) == len(named) - len(names), 'Pin coverage')
    for name,data,key in [('activity.saif',selected,'saif_sha256'),
                          ('boundary.saif',primary,'boundary_sha256')]:
        verify(check(folder/name,m[key]).read_text(), w, data)
    return b, w, selected


def evaluate(results, folders, proof, output):
    require(not output.exists(), 'Fresh output required')
    helpers(results)
    pair, graph, run = certificates(results)
    reader_id = reader(proof)
    arms = {}
    for arm in RAW:
        point = timing(results, arm, pair, graph)
        folder = folders/arm
        b,w,_ = source_pins(results,folder,arm)
        # A valid trace and correct SAIF can still have a stale or fabricated pin assignment.
        # Re-index the actual post-repair design and compare every serialized artifact.
        with tempfile.TemporaryDirectory(dir=folders) as tmp:
            trial = Path(tmp)/arm
            prepare(results,trial,arm)
            for file in trial.iterdir():
                check(folder/file.name,sha(file))
        m = b['mapping']
        require(b['physical']['netlist_sha256'] == point['graph']
                and b['physical']['total_um2'] == point['area_um2'], 'Mixed area and activity graphs')
        arms[arm] = dict(point=point, binding=sha(folder/'binding.json'),
                         window=interval(w,m,point['area_um2']), pins=m['selected_pins'],
                         mapped_bits=m['matched_bits'], sampled_cluster_bits=m['cluster_bits'],
                         saif=m['saif_sha256'], history=b['row']['history_sha256'],
                         unique_missing=m['cluster_bits']-m['matched_bits'])
    output.mkdir()
    script = output/'future-power.tcl'
    script.write_text(POWER)
    receipt = dict(schema='C12-P0-clock-activity-1', reader=reader_id, release=GRAPH, inventory=PAIR,
                   arms=arms, main=run['programs']['common_main_sha256'], template=sha(script),
                   diagnostic_binding_valid=True, qualified_for_power=False,
                   blockers=['Partial head cohort H16/64', 'Gate replay and held-out shape', 'Energy-weighted activity and propagation',
                             'Clock, SRAM and routing calibration', 'Group versus cell reconciliation'])
    save(output/'checks.json', receipt)
    print('PASS pair, graph, clock, reader and activity. Whole-power eligibility remains false.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('results','bindings','reader','output'):
        parser.add_argument(key,type=Path)
    args = parser.parse_args()
    evaluate(args.results.resolve(), args.bindings, args.reader, args.output)
