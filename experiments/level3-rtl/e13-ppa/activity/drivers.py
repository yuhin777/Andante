#!/usr/bin/env python3
"""Index simple mapped driver pins retained by the pinned Yosys backend."""
import argparse
import json
from pathlib import Path
import re

from saif import instance_paths


def index(netlist, paths, top, output):
    # OpenSTA's SAIF reader looks up pins. An RTL net by itself is not a
    # pin. Use only direct connections to matching primary inputs or named
    # one-bit cell outputs. The one allowed indirect case is an ASAP7 QN
    # connected to a single named inverter output through a private wire.
    start = re.compile(r"module \\?([^ (]+)")
    cell = re.compile(r"  (?:sky130_fd_sc_hd__\w+|\w+_ASAP7_75t_R) (\w+) \($")
    driver = re.compile(r"    \.(Q|QN|X|Y|Z)\(\\?([\w.$\[\]]+)(?: +(\[\d+\]))? *\),?$")
    primary = re.compile(r"  input (?:\[(\d+):0\] )?(\w+);$")
    temp = re.compile(r"_\d+_(?:\[\d+\])?$")
    modules = {}
    for name, parts in paths.items():
        modules[name] = ('/'.join(parts) + '/' if parts else '', name + '.' if name else '')
    active = None
    prefix = path = ""
    count = ports = ff = known = inverted = 0
    qn, inv = {}, {}
    wire = re.compile(r"    \.A\((_\d+_)\),$")
    inv_source = None
    inverter = False
    for line in netlist:
        if line.startswith("module "):
            module = start.match(line)[1]
            key = "" if module == top else module.partition('$' + top + '.')[2]
            if not key and module != top:
                raise ValueError(f"Unexpected module {module}")
            path, prefix = modules[key]
            active = None
            continue
        if line == "endmodule\n":
            for net, pin in qn.items():
                name = inv.get(net)
                if name is not None:
                    output.write(f"{name}\t{path}{pin}/QN\tinvert\n")
                    inverted += 1
            qn.clear()
            inv.clear()
        elif line.endswith(" (\n") and (line.startswith("  sky130_fd_sc_hd__") or "_ASAP7_75t_R " in line):
            count += 1
            match = cell.match(line)
            active = match[1] if match else None
            inverter = line.startswith("  INVx") and "_ASAP7_75t_R " in line
            inv_source = None
        elif line.startswith("  );"):
            active = None
        elif not prefix and line.startswith("  input "):
            inp = primary.match(line)
            if inp and inp[2] != "clk":
                for i in range(int(inp[1] or 0)+1):
                    name = inp[2] + (f"[{i}]" if inp[1] else "")
                    output.write(f"{name}\t{name}\n")
                    ports += 1
        elif active and inverter and (match := wire.match(line)):
            inv_source = match[1]
        elif active and (match := driver.match(line)):
            pin, base, bit = match.groups()
            if temp.fullmatch(base):
                if pin == "QN" and not bit:
                    if base in qn:
                        raise ValueError("Multiply driven QN")
                    qn[base] = active
                continue
            if pin == "Y" and inv_source:
                inv[inv_source] = None if inv_source in inv else f"{prefix}{base}{bit or ''}"
            known += 1
            ff += (pin in ('Q', 'QN'))
            output.write(f"{prefix}{base}{bit or ''}\t{path}{active}/{pin}\n")
    if not count or not (ff or inverted):
        raise ValueError("No mapped cells or named registers")
    return dict(cells=count, primary_inputs=ports, named_driver_pins=known, named_q=ff, inverted_qn=inverted)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('netlist', type=Path)
    ap.add_argument('area', type=Path)
    ap.add_argument('top')
    ap.add_argument('output', type=Path)
    args = ap.parse_args()
    paths = instance_paths(json.loads(args.area.read_text()), args.top)
    with args.netlist.open() as source, args.output.open('w') as out:
        print(json.dumps(index(source, paths, args.top, out)))
