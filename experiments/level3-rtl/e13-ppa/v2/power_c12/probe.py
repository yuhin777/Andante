"""OpenSTA SAIF reader and energy-unit regression. No mapped design is needed."""
import argparse
import json
import math
from pathlib import Path
import re
import shutil
import subprocess

from activity import Window, Bit, bit_name, clock_check, put, require, saif, sha, stitch, verify

HERE = Path(__file__).resolve().parent
STA = Path('/OpenROAD-flow-scripts/tools/install/OpenROAD/bin/sta')
STA_HASH = '155233112c204676604c412cd256371dd5e3bab93ce3706c7b8618e4ef50e5d2'
PINS = [bit_name("data", 9, 6, i) for i in range(4)] + ["gated", "pair/Q", "pair/QN"]


def history(s):
    return Bit(s.count("1"), sum(a != b for a, b in zip(s, s[1:])), int(s[0]), int(s[-1]))


def pattern(length):
    # A Q annotation deliberately differing from the default propagated D.
    q = Bit(length//4, 2, 0, 0)
    return dict(zip(PINS, [Bit(0,0,0,0), Bit(length,0,1,1),
                           Bit(length//2, length-1, 0, (length-1) % 2),
                           Bit(2,4,0,0), Bit(length//8, 2*(length//8), 0, 0),
                           q, q.invert(length)]))


def pieces():
    values = ['0'*24, '1'*24, '01'*12, '000001000001' * 2, '01010000' * 3,
              '00100100' * 3, '11011011' * 3]
    def window(a,b):
        return Window(b-a, 3333, start=a), dict(zip(PINS, (history(s[a:b]) for s in values)))
    parts = [window(0,7), window(7,13), window(13,24)]
    full = window(0,24)
    require(stitch(parts) == full, "Window stitch mismatch")
    return parts, full


def invalid(fn):
    try:
        fn()
    except ValueError:
        return
    raise RuntimeError("Incorrectly accepted invalid test")


def checks():
    parts, full = pieces()
    invalid(lambda: stitch([parts[0], parts[2]]))
    invalid(lambda: stitch([parts[0], parts[0]]))
    invalid(lambda: saif(*parts[1]))
    invalid(lambda: saif(Window(11,3333), {'a': Bit(5,0,0,0)}))
    invalid(lambda: saif(Window(11,3333), {'a': Bit(1,2,0,1)}))
    invalid(lambda: Window(1,3333,3333))
    invalid(lambda: Window(1<<62,3333))
    invalid(lambda: bit_name('x', 1, 4, 0))
    invalid(lambda: put({'q': 1}, 'q', 1))
    raw = saif(*full)
    for source, other in [('dut','bad'),('1 ps','1 ns'), ('TX 0','TX 1'), ('data[9]','data[8]'),
                          ('79992','120000'),('T1 0','T1 1')]:
        invalid(lambda: verify(raw.replace(source,other),*full))
    require(Window(3736751,3333).duration == 12454591083, "3333 ps regression")
    require(PINS[:4] == ['data[6]', 'data[7]', 'data[8]', 'data[9]'], "Packed indexing")
    print('PASS negative controls and integer-window arithmetic')


def cases():
    for label,n,period in [('legacy_time', 32, 5000), ('e12_native',3736751,3333),
                           ('e12_mixed',2459672,3333), ('signed_tc',2**31+29,3333),
                           ('unsigned_tc',2**32+31,3333)]:
        yield label, Window(n,period), pattern(n), None
    parts, full = pieces()
    yield 'whole', *full, None
    previous = None
    for i,(w,pins) in enumerate(parts):
        yield f'part{i}', w, pins, previous
        previous = {k:v.last for k,v in pins.items()}


def prepare(out, label, w, bits, previous):
    dest = out/label
    dest.mkdir()
    shutil.copyfile(HERE/'monitor.lib', dest/'monitor.lib')
    ports = ', '.join(f'y{i}' for i in range(len(PINS)))
    netlist = [f'module probe(clk, data, gated, {ports});', '  input clk;', '  input [9:6] data;',
               '  input gated;', f'  output {ports};', '  wire q, qn;',
               '  DUAL pair (.D(data[6]), .CLK(clk), .Q(q), .QN(qn));']
    for i,source in enumerate(PINS[:-2]+['q','qn']):
        netlist.append(f'  MON check{i} (.A({source}), .Y(y{i}));')
    (dest/'top.v').write_text('\n'.join(netlist+['endmodule','']))
    blob = saif(w,bits,previous)
    verify(blob,w,bits,previous)
    (dest/'input.saif').write_text(blob)
    (dest/'test.tcl').write_text(f'''read_liberty monitor.lib
report_units
read_verilog top.v
link_design probe
create_clock -name core -period {w.core_ps} [get_ports clk]
set_clock_transition 20 [get_clocks core]
set_input_transition 20 [all_inputs -no_clock]
set_load 8 [all_outputs]
report_clock_properties
read_saif -scope dut input.saif
report_activity_annotation > coverage.rpt
report_activity_annotation -report_annotated > annotated.rpt
report_power -digits 9 > total.rpt
report_power -instances [get_cells *] -digits 9 > cells.rpt
puts "P0_PROBE_COMPLETE"
''')
    return dest


def measure(folder, w, bits, previous):
    log = (folder/'run.log').read_text()
    require('P0_PROBE_COMPLETE' in log and 'Error' not in log, 'OpenSTA failure')
    clock_check(log,w.core_ps)
    coverage = (folder/'coverage.rpt').read_text()
    require(re.search(r'^saif\s+7\s*$', coverage,re.M), 'Unexpected pin coverage')
    lines = (folder/'cells.rpt').read_text().splitlines()
    result = {}
    for i,name in enumerate(PINS):
        row, = [line for line in lines if f'check{i}' in line.split()]
        _,sw,leak,total = [float(s) for s in row.split() if re.fullmatch(r'[+-.\deE]+',s)]
        # All monitor outputs drive just 8 fF. MON has a linear two-state
        # leakage transfer, 1 nW at zero to 101 nW at one.
        density = 2*sw/(8e-15*0.70**2)
        duty = (leak*1e9-1)/100
        b = bits[name]
        tc = b.tc + (previous is not None and previous[name] != b.first)
        expect = tc*1e12/w.duration
        result[name] = dict(transitions=tc, per_second=density, expected=expect,
                            duty=duty, expected_duty=b.ones/w.ticks, switching_w=sw, total_w=total)
    (folder/'readback.json').write_text(json.dumps(result,indent=2)+'\n')
    for name,row in result.items():
        require(math.isclose(row['per_second'],row['expected'],rel_tol=2e-5,abs_tol=1e-9),
                f"Density mismatch {name}: {row}")
        require(math.isclose(row['duty'],row['expected_duty'],rel_tol=2e-5,abs_tol=5e-8),
                f"Duty mismatch {name}: {row}")
    return {pin:r['switching_w'] * w.duration for pin,r in result.items()}


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument('--prepare-only', action='store_true', help='Build local fixtures without running STA')
    args.add_argument('--output',type=Path,default=Path('reports'))
    args = args.parse_args()
    checks()
    args.output.mkdir()
    if not args.prepare_only:
        require(sha(STA) == STA_HASH, 'Unexpected OpenSTA binary')
    passed, failures = {}, {}
    for label, w, bits, previous in cases():
        folder = prepare(args.output,label,w,bits,previous)
        if args.prepare_only:
            continue
        try:
            with (folder/'run.log').open('w') as stream:
                subprocess.run([STA,'-no_init','-threads','1','-exit','test.tcl'],cwd=folder,
                               stdout=stream,stderr=subprocess.STDOUT,check=True)
            passed[label] = measure(folder,w,bits,previous)
            print('PASS',label, w.duration,'ps')
        except (ValueError, OSError, subprocess.CalledProcessError) as exc:
            failures[label] = str(exc)
            print('FAIL',label,exc)
    if args.prepare_only:
        return
    if not failures:
        for pin,pj in passed['whole'].items():
            require(math.isclose(pj,sum(passed[f'part{i}'][pin] for i in range(3)), rel_tol=2e-5),
                    'Split switching-energy mismatch')
    code = {name:sha(HERE/name) for name in ('monitor.lib','activity.py','probe.py')}
    receipt = dict(schema='C12-reader-1',sha256=code,sta=STA_HASH,failures=failures,
                   switching_pj=passed,validated=not failures)
    (args.output/'reader.json').write_text(json.dumps(receipt,indent=2)+'\n')
    require(not failures,'See reader.json and per-case reports')
    print('PASS reader and split integration')


if __name__ == '__main__':
    main()
