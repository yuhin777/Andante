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
    # one-bit cell outputs. Do not guess after optimization or inversion.
    start = re.compile(r"module \\?([^ (]+)")
    cell = re.compile(r"  sky130_fd_sc_hd__\w+ (\w+) \($")
    driver = re.compile(r"    \.(Q|X|Y|Z)\(\\?([\w.$\[\]]+)(?: +(\[\d+\]))? *\),?$")
    primary = re.compile(r"  input (?:\[(\d+):0\] )?(\w+);$")
    temp = re.compile(r"_\d+_(?:\[\d+\])?$")
    modules = {}
    for name, parts in paths.items():
        modules[name] = ('/'.join(parts) + '/' if parts else '', name + '.' if name else '')
    active = None
    prefix = path = ""
    count, ports, ff, known = 0, 0, 0, 0
    for line in netlist:
        if line.startswith("module "):
            module = start.match(line)[1]
            key = "" if module == top else module.partition('$' + top + '.')[2]
            if not key and module != top:
                raise ValueError(f"Unexpected module {module}")
            path, prefix = modules[key]
            active = None
            continue
        if line.startswith('  sky130_fd_sc_hd__'):
            count += 1
            match = cell.match(line)
            active = match[1] if match else None
        elif line.startswith("  );"):
            active = None
        elif not prefix and line.startswith("  input "):
            inp = primary.match(line)
            if inp and inp[2] != "clk":
                for i in range(int(inp[1] or 0)+1):
                    name = inp[2] + (f"[{i}]" if inp[1] else "")
                    output.write(f"{name}\t{name}\n")
                    ports += 1
        elif active and (match := driver.match(line)):
            pin, base, bit = match.groups()
            if temp.fullmatch(base):
                continue
            known += 1
            ff += (pin == 'Q')
            output.write(f"{prefix}{base}{bit or ''}\t{path}{active}/{pin}\n")
    if not count or not ff:
        raise ValueError("No mapped cells or named registers")
    return dict(cells=count, primary_inputs=ports, named_driver_pins=known, named_q=ff)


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
