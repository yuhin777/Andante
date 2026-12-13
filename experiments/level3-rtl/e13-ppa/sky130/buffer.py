#!/usr/bin/env python3
"""Bound direct local data fanout in pinned Yosys structural Verilog.

Two streaming passes over the source. Only the current module has counters
for low-fanout nets. A separate read of the result follows actual buffer
connections and requires byte-exact recovery of the original Verilog.
This is an ideal-wire experiment. Hierarchical connections, clocks, aliases
and macro pins stay on their original nets.
"""

import argparse
from collections import Counter
import gzip
import hashlib
import io
import json
from pathlib import Path
import re

CELL = b"sky130_fd_sc_hd__buf_4"
PREFIX = b"__ob4_fanout_"
STD = b"sky130_fd_sc_hd__"
# Escaped names include their terminating space. In particular \a[1] and
# \a [1] denote different objects. Preserve that space when reconnecting.
IDENT = rb"(?:[A-Za-z_][A-Za-z0-9_$]*|\\\S+ )"
BIT = re.compile(rb"(" + IDENT + rb")(?:\[(\d+)\])?")
SLICE = re.compile(rb"(" + IDENT + rb")\[(\d+)(?::(\d+))?\]")
NAME = re.compile(IDENT)
PORT = re.compile(rb"  (input|output|inout) (?:\[\d+:\d+\] )?(" + IDENT + rb");\n")
PIN = re.compile(rb"    \.(\w+)\((.*)\),?\n")
CLOCK = re.compile(rb"(?:^|[.$_/\\])(?:clk|clock)(?:\d+|[.$_/ ]|$)", re.I)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def liberty(path):
    """Read pin roles from the actual SKY130 HD TT view, including Q and CLK."""
    data = path.read_bytes()
    roles = {}
    area = None
    for block in re.split(rb"\n    cell \(", data)[1:]:
        name = block.split(b'"', 2)[1]
        pins = {}
        for group in re.split(rb"\n        pin \(", block)[1:]:
            pin = group.split(b'"', 2)[1]
            direction = re.search(rb'\bdirection\s*:\s*"?(\w+)', group)
            if not direction:
                continue
            role = direction[1]
            if re.search(rb'\bclock\s*:\s*"?true\b', group) or CLOCK.search(pin):
                role = b"clock"
            pins[pin] = role
            if name == CELL and pin == b"X":
                func = re.search(rb'\bfunction\s*:\s*"([^"]+)"', group)
                require(func and func[1].strip(b" ()") == b"A", "expected noninverting A -> X")
        roles[name] = pins
        if name == CELL:
            require(pins == {b"A": b"input", b"X": b"output"}, "unexpected buffer pins")
            area = float(re.search(rb"\barea\s*:\s*([0-9.]+)", block)[1])
    require(area and area > 0, "missing buffer area")
    return roles, area, hashlib.sha256(data).hexdigest()


def source(path):
    return gzip.open(path, "rb") if path.suffix == ".gz" else path.open("rb")


def standard(line, roles):
    """Return the pin dictionary for a standard cell, or None for a child."""
    kind = line.split(None, 2)[0]
    if kind in roles:
        return roles[kind]
    if kind.startswith(STD) or kind.endswith(b"_ASAP7_75t_R"):
        raise ValueError(f"missing Liberty cell {kind!r}")
    return None


def connection(line, pins):
    m = PIN.fullmatch(line)
    if not m or m[1] not in pins:
        raise ValueError(f"unsupported standard-cell pin {line!r}")
    return pins[m[1]], m


def module_name(line):
    # A regular top may be followed immediately by '(' on the same line.
    name = line.split(None, 2)[1]
    return name if name.startswith(b"\\") else name.partition(b"(")[0]


def analyze(path, roles, limit):
    digest = hashlib.sha256()
    interfaces = {}
    plans = {}
    module = None
    with source(path) as f:
        for line in f:
            digest.update(line)
            if PREFIX in line:
                raise ValueError("reserved fanout name already present")
            if line.startswith(b"module "):
                name = module_name(line)
                require(module is None and name not in interfaces, "bad module boundary")
                module = name
                ports = interfaces[module] = {}
                loads, drivers = Counter(), Counter()
                forbidden, clocks, assigned = set(), set(), {}
                skipped = Counter()
                children = []
                kind = pins = None
            elif line == b"endmodule\n":
                require(module is not None and kind is None, "incomplete instance or module")
                # Keep only candidate roots. Discard the large tables before
                # moving to the next module. Resolve forward references later.
                roots = {}
                for net, n in loads.items():
                    if n <= limit:
                        continue
                    base, index = BIT.fullmatch(net).groups()
                    count = drivers[net] + (ports.get(base.rstrip()) == b"input")
                    if base in clocks or CLOCK.search(base):
                        skipped["clock"] += 1
                    elif count > 1 or base in forbidden or any(
                            index is None or lo <= int(index) <= hi
                            for lo, hi in assigned.get(base, ())):
                        skipped["ambiguous"] += 1
                    else:
                        roots[net] = (n, count, base)
                plans[module] = (roots, children, skipped)
                del loads, drivers
                module = None
            elif module is None:
                continue
            elif line.startswith(b"    ."):
                if pins is None:
                    m = PIN.fullmatch(line)
                    if not m or not kind:
                        raise ValueError(f"unsupported child connection {line[:120]!r}")
                    children.append((kind, m[1], m[2]))
                    continue
                role, m = connection(line, pins)
                sig = m[2]
                if not sig:
                    continue
                if role == b"input":
                    if BIT.fullmatch(sig):
                        loads[sig] += 1
                elif role == b"output" and BIT.fullmatch(sig):
                    drivers[sig] += 1
                elif role == b"clock":
                    clocks.update(NAME.findall(sig))
                else:
                    forbidden.update(NAME.findall(sig))
            elif line.endswith(b" (\n"):
                require(kind is None, "nested instance")
                kind = line.split(None, 2)[0]
                pins = standard(line, roles)
            elif line == b"  );\n":
                kind = pins = None
            elif line.startswith((b"  input ", b"  output ", b"  inout ")):
                m = PORT.fullmatch(line)
                if not m:
                    raise ValueError(f"unsupported port declaration {line!r}")
                ports[m[2].rstrip()] = m[1]
                if m[1] == b"inout":
                    forbidden.add(m[2])
            elif line.startswith(b"  assign "):
                # Protect only the affected bits. Yosys often assigns
                # unused slices while driving the rest with flip-flops.
                lhs, sep, rhs = line[9:].partition(b" = ")
                require(sep, "unsupported assignment")
                part = SLICE.fullmatch(lhs)
                if part:
                    bounds = sorted((int(part[2]), int(part[3] or part[2])))
                    assigned.setdefault(part[1], []).append(bounds)
                else:
                    forbidden.update(NAME.findall(lhs))
                if CLOCK.search(lhs):
                    forbidden.update(NAME.findall(rhs))
            elif kind is not None:
                raise ValueError(f"unsupported instance syntax {line[:120]!r}")
    require(module is None and plans, "empty or unterminated netlist")
    for name, (roots, children, skipped) in plans.items():
        # Track a single child output as a possible source. Never rewrite
        # any boundary pin. Skip opaque or compound output expressions.
        blocked, clocks = set(), set()
        drivers = Counter()
        for kind, pin, expr in children:
            role = interfaces.get(kind, {}).get(pin)
            if CLOCK.search(pin):
                clocks.update(NAME.findall(expr))
            elif role == b"output" and BIT.fullmatch(expr):
                drivers[expr] += 1
            elif role != b"input":
                blocked.update(NAME.findall(expr))
        eligible = {}
        for net in sorted(roots):
            n, count, base = roots[net]
            count += drivers[base] + (drivers[net] if base != net else 0)
            if base in clocks:
                skipped["clock"] += 1
            elif base in blocked:
                skipped["opaque"] += 1
            elif count != 1:
                skipped["ambiguous"] += 1
            else:
                eligible[net] = n
        plans[name] = (eligible, dict(skipped))
    return plans, digest.hexdigest()


def wire(number):
    return PREFIX + b"n%d" % number


def plant(out, roots, limit, cell=CELL, output=b"X"):
    """Build equal-depth trees and distribute remainders across siblings."""
    leaves = {}
    total = height = 0
    for root, loads in roots.items():
        levels = []
        n = loads
        while n > limit:
            n = (n + limit - 1) // limit
            levels.append(n)
        height = max(height, len(levels))
        width = 0
        for size in reversed(levels):
            start = total
            for i in range(size):
                parent = wire(start - width + i * width // size) if width else root
                child = wire(total)
                out.write(b"  wire " + child + b";\n")
                out.write(b"  " + cell + b" " + PREFIX + b"b%d (\n" % total
                          + b"    .A(" + parent + b"),\n    ." + output + b"(" + child + b")\n  );\n")
                total += 1
            width = size
        leaves[root] = (total - width, width, loads)
    return leaves, total, height


def rewrite(path, out, roles, plans, limit, area, cell=CELL, output=b"X"):
    stats = {}
    pins = None
    with source(path) as f:
        for line in f:
            if line.startswith(b"module "):
                module = module_name(line)
                roots, skipped = plans[module]
                count = depth = 0
                leaves = None
                seen = Counter()
            elif line.endswith(b" (\n"):
                if leaves is None:
                    leaves, count, depth = plant(out, roots, limit, cell, output)
                pins = standard(line, roles)
            elif line == b"  );\n":
                pins = None
            elif pins is not None and line.startswith(b"    ."):
                role, m = connection(line, pins)
                net = m[2]
                if role == b"input" and net in roots:
                    first, width, loads = leaves[net]
                    leaf = wire(first + seen[net] * width // loads)
                    seen[net] += 1
                    line = line[:m.start(2)] + leaf + line[m.end(2):]
            elif line == b"endmodule\n":
                require(dict(seen) == roots, "incomplete sink replacement")
                stats[module.decode().lstrip("\\")] = dict(
                    trees=len(roots), buffers=count, loads=sum(roots.values()),
                    largest_loads=max(roots.values(), default=0),
                    largest_root=max(roots, key=roots.get).decode() if roots else None,
                    depth=depth, area_um2=round(count * area, 6), skipped_high_fanout=skipped)
            out.write(line)
    return stats


def collapse(path, roles, expected_sha, limit=8, cell=CELL, output=b"X"):
    """Recover source by following physical buffer connections, without plans."""
    digest = hashlib.sha256()
    pins = None
    added = maximum = 0
    nodes, degrees, roots = {}, Counter(), set()
    with source(path) as f:
        for line in f:
            if line.startswith(b"  wire " + PREFIX):
                # Each inserted branch has one declaration and one driver.
                decl = re.fullmatch(rb"  wire " + PREFIX + rb"n(\d+);\n", line)
                require(decl is not None, "invalid branch declaration")
                index = decl[1]
                child = PREFIX + b"n" + index
                require(child not in nodes, "duplicate driver")
                require(f.readline() == b"  " + cell + b" " + PREFIX + b"b" + index + b" (\n",
                        "wrong buffer instance")
                src = re.fullmatch(rb"    \.A\((.*)\),\n", f.readline())
                require(src and BIT.fullmatch(src[1]), "invalid branch source")
                require(f.readline() == b"    ." + output + b"(" + child + b")\n" and f.readline() == b"  );\n",
                        "invalid branch output")
                parent = src[1]
                if parent.startswith(PREFIX):
                    require(parent in nodes, "undriven or cyclic branch")
                    nodes[child] = nodes[parent]
                else:
                    nodes[child] = parent
                    roots.add(parent)
                degrees[parent] += 1
                added += 1
                continue
            if line.endswith(b" (\n"):
                pins = standard(line, roles)
            elif line == b"  );\n":
                pins = None
            elif line == b"endmodule\n":
                require(all(degrees[n] for n in nodes), "unused branch")
                maximum = max(maximum, max(degrees.values(), default=0))
                require(maximum <= limit, "buffer fanout exceeded")
                nodes, degrees, roots = {}, Counter(), set()
            elif pins is not None and line.startswith(b"    ."):
                role, m = connection(line, pins)
                net = m[2]
                if net.startswith(PREFIX):
                    require(net in nodes and role == b"input", "invalid sink")
                    degrees[net] += 1
                    line = line[:m.start(2)] + nodes[net] + line[m.end(2):]
                elif role == b"input" and net in roots:
                    raise ValueError("unbuffered data sink on a tree root")
            if PREFIX in line:
                raise ValueError("unexpected use of generated name")
            digest.update(line)
    require(digest.hexdigest() == expected_sha, "collapsed netlist SHA-256 differs")
    return added, maximum


def run(path, dest, lib, limit=8):
    require(2 <= limit <= 8, "expected fanout limit from 2 to 8")
    roles, area, lib_sha = liberty(lib)
    return insert(path, dest, roles, area, lib_sha, limit, CELL, b"X")


def insert(path, dest, roles, area, lib_sha, limit, cell, output):
    require(2 <= limit <= 8, "expected fanout limit from 2 to 8")
    plans, original = analyze(path, roles, limit)
    # No overwriting a previous experiment, even on a validation failure.
    with dest.open("xb") as out:
        if dest.suffix == ".gz":
            gz = gzip.GzipFile(filename="", fileobj=out, mode="wb", compresslevel=1, mtime=0)
            with io.BufferedWriter(gz, buffer_size=1 << 20) as encoded:
                stats = rewrite(path, encoded, roles, plans, limit, area, cell, output)
        else:
            stats = rewrite(path, out, roles, plans, limit, area, cell, output)
    added, maximum = collapse(dest, roles, original, limit, cell, output)
    require(added == sum(m["buffers"] for m in stats.values()), "branch accounting")
    return dict(source_sha256=original, collapsed_sha256=original, liberty_sha256=lib_sha,
                buffer=cell.decode(), cell_area_um2=area, buffers=added,
                added_logic_mm2=round(added * area / 1e6, 12), limit=limit,
                max_branch_fanout=maximum, modules=stats)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("dest", type=Path)
    ap.add_argument("--lib", required=True, type=Path)
    ap.add_argument("--report", required=True, type=Path)
    ap.add_argument("--limit", type=int, default=8)
    args = ap.parse_args()
    require(not args.report.exists(), "report exists")
    result = run(args.source, args.dest, args.lib, args.limit)
    with args.report.open("x") as report:
        json.dump(result, report, sort_keys=True, indent=2)
        report.write("\n")
    print(json.dumps({k: v for k, v in result.items() if k != "modules"}, sort_keys=True))
