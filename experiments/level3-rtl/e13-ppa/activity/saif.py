#!/usr/bin/env python3
"""Convert adjacent-pair transition counts to a normalized SAIF window."""
import argparse
import gzip
import json
from pathlib import Path
import re


def instance_paths(stats, top):
    """Recover the hierarchy from read_slang's per-instance module names."""
    modules = {k.lstrip("\\"): v for k, v in stats["modules"].items()}
    paths = {}

    def walk(kind, prefix, parts):
        paths[prefix] = parts
        for child, count in modules[kind]["num_cells_by_type"].items():
            if child not in modules:
                continue
            if count != 1 or "$" not in child:
                raise ValueError(f"Non-unique instance {child}")
            full = child.split("$", 1)[1]
            stem = top + "." + (prefix + "." if prefix else "")
            if not full.startswith(stem):
                raise ValueError((full, stem))
            walk(child, full[len(top)+1:], parts + (full[len(stem):],))

    walk(top, "", ())
    return paths


def mapped(buses, drivers, pairs):
    samples = {}
    for path, leaf, width, values in buses:
        name = '.'.join(path + (leaf,))
        for i in range(width):
            bit = name if width == 1 else f"{name}[{i}]"
            if bit in samples:
                raise ValueError(f"Ambiguous name {bit}")
            samples[bit] = (values[2*i], values[2*i+1])
    emitted = set()
    with drivers.open() as source:
        for row in source:
            name, pin, *transform = row.rstrip().split('\t')
            if transform and (transform != ["invert"] or not pin.endswith("/QN")):
                raise ValueError(f"Invalid polarity for {pin}")
            if name in samples:
                if pin in emitted:
                    raise ValueError(f"Duplicate driver {pin}")
                emitted.add(pin)
                *path, leaf = pin.split('/')
                tc, ones = samples[name]
                yield tuple(path), leaf, 1, (tc, pairs - int(ones) if transform else ones)


def convert(activity, stats, stream, period, top, prefix, drivers=None, shared=None):
    paths = instance_paths(stats, top)
    stack = ()
    buses = []
    actual = set()
    excluded = 0
    with gzip.open(activity, "rt") as source:
        cycles, windows, pairs, bits = map(int, next(source).split())
        if not 0 < pairs <= windows * 8 or cycles <= pairs:
            raise ValueError("Incomplete sample metadata")
        seen = 0
        for line in source:
            name, width, *values = line.split()
            width = int(width)
            if len(values) != 2 * width or name in actual:
                raise ValueError(name)
            actual.add(name)
            seen += width
            # Exclude verification counters and behavioral RAM internals.
            if ".sram." in name or "_Vpast_" in name:
                excluded += width
                continue
            if shared is not None and (name, width) not in shared:
                continue
            if not name.startswith(prefix):
                continue
            name = name[len(prefix):]
            parent = name.rpartition(".")[0]
            while parent and parent not in paths:
                parent = parent.rpartition(".")[0]
            leaf = name[len(parent) + 1:] if parent else name
            if not re.fullmatch(r"[A-Za-z0-9_.$\[\]]+", leaf):
                raise ValueError(leaf)
            buses.append((paths[parent], leaf, width, values))
        if seen != bits or not buses:
            raise ValueError(f"Expected {bits} sampled bits, observed {seen}, selected {len(buses)} buses")
    unit = "ps"
    tick = period
    if period % 1000 == 0 and pairs * period >= (1 << 31):
        tick = period // 1000
        unit = "ns"
    stream.write(f'''(SAIFILE
(SAIFVERSION "2.0")
(DIRECTION "backward")
(DESIGN )
(VENDOR "Andante")
(PROGRAM_NAME "adjacent-pairs")
(VERSION "1.0")
(DIVIDER /)
(TIMESCALE 1 {unit})
(DURATION {pairs * tick})
(INSTANCE dut
''')
    net_open = False
    total = 0
    selected = mapped(buses, drivers, pairs) if drivers else sorted(buses)
    q_pins = primary = 0
    for path, leaf, width, values in selected:
        q_pins += leaf in ("Q", "QN") and bool(path)
        primary += not path
        if path != stack:
            if net_open:
                stream.write(")\n")
                net_open = False
            common = 0
            for a, b in zip(path, stack):
                if a != b:
                    break
                common += 1
            stream.write(")\n" * (len(stack) - common))
            for instance in path[common:]:
                stream.write(f"(INSTANCE {instance}\n")
            stack = path
        if not net_open:
            stream.write("(NET\n")
            net_open = True
        for i in range(width):
            tc, ones = int(values[2*i]), int(values[2*i+1])
            if not (0 <= tc <= pairs and 0 <= ones <= pairs):
                raise ValueError((leaf, i, tc, ones))
            net = leaf if width == 1 else f"{leaf}[{i}]"
            stream.write(f"({net} (T0 {(pairs-ones)*tick})(T1 {ones*tick})(TX 0)(TC {tc})(IG 0))\n")
            total += 1
    stream.write(")\n" * (len(stack) + int(net_open) + 2))
    if not total or (drivers and not q_pins):
        raise ValueError("No register pins matched")
    return dict(cycles=cycles, windows=windows, sampled_pairs=pairs, period_ps=period,
                rtl_bits=bits-excluded, excluded_model_bits=excluded, selected_bits=total, selected_buses=len(buses), mapped_q=q_pins, primary=primary)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("activity", type=Path)
    p.add_argument("area", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--period-ps", type=int, required=True)
    p.add_argument("--top", default="openbpu4_cluster_top")
    p.add_argument("--prefix", default="")
    p.add_argument("--drivers", type=Path, help="Map to standard-cell pins using drivers.py")
    a = p.parse_args()
    if a.period_ps < 1:
        p.error("Positive period required")
    stats = json.loads(a.area.read_text())
    with a.output.open("w") as stream:
        print(json.dumps(convert(a.activity, stats, stream, a.period_ps, a.top, a.prefix, a.drivers)))


if __name__ == "__main__":
    main()
