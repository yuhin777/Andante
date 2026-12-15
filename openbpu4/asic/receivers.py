"""Second pass for loads across module ports. Verify exact graph recovery."""
from collections import Counter
import hashlib
import re

from graph import CELL
from technology import LIBRARIES, digest

PREFIX = b"__v2_cross_"


def directions(work):
    roles = {}
    for group in LIBRARIES:
        content = (work / f"{group}.lib").read_bytes()
        for block in content.split(b"\n  cell (")[1:]:
            name = block.split(b")", 1)[0]
            pins = roles[name] = {}
            for part in block.split(b"\n    pin (")[1:]:
                pin = part.split(b")", 1)[0]
                role = re.search(rb"\bdirection\s*:\s*(\w+)", part)[1]
                if pin == b"CLK" or re.search(rb"\bclock\s*:\s*true\b", part):
                    role = b"clock"
                pins[pin] = role
                if name == CELL and pin == b"Y" and not re.search(rb'\bfunction\s*:\s*"A"', part):
                    raise ValueError("Review buffer polarity")
    if roles[CELL] != {b"A": b"input", b"Y": b"output"}:
        raise ValueError("Review buffer directions")
    return roles


def sinks(stream, graph, roles, limit):
    """Group by exact Verilog bit syntax in the receiving scope. Keep every source intact."""
    h = hashlib.sha256()
    plans = {}
    module = None
    pins = None
    for line in stream:
        h.update(line)
        if PREFIX in line:
            raise ValueError("Generated name collision")
        if line.startswith(b"module "):
            module = graph.module_name(line)
            loads, blocked = Counter(), set()
        elif module is None:
            continue
        elif line.endswith(b" (\n"):
            pins = graph.standard(line, roles)
        elif line == b"  );\n":
            pins = None
        elif line.startswith(b"    ."):
            if pins is None:
                m = graph.PIN.fullmatch(line)
                if m and graph.CLOCK.search(m[1]):
                    blocked.update(graph.NAME.findall(m[2]))
            else:
                role, m = graph.connection(line, pins)
                sig = m[2]
                if role == b"clock":
                    blocked.update(graph.NAME.findall(sig))
                if role == b"input" and graph.BIT.fullmatch(sig):
                    loads[sig] += 1
        elif line == b"endmodule\n":
            if module in plans:
                raise ValueError("Repeated definition")
            roots = {}
            for signal, count in loads.items():
                if count > limit:
                    base = graph.BIT.fullmatch(signal)[1]
                    if base not in blocked and not graph.CLOCK.search(base):
                        roots[signal] = count
            plans[module] = (dict(sorted(roots.items())), {})
            module = None
    if module is not None or not plans:
        raise ValueError("Incomplete graph")
    return plans, h.hexdigest()


def extend(path, dest, roles, expected, cell_area, limit=8):
    import graph
    with graph.source(path) as src:
        plans, original = sinks(src, graph, roles, limit)
    if original != expected:
        raise ValueError("Different buffered input")
    prior = graph.PREFIX
    try:
        graph.PREFIX = PREFIX
        with dest.open("xb") as f:
            stats = graph.rewrite(path, f, roles, plans, limit, cell_area, CELL, b"Y")
        added, degree = graph.collapse(dest, roles, expected, limit, CELL, b"Y")
    finally:
        graph.PREFIX = prior
    if added != sum(r["buffers"] for r in stats.values()) or degree > limit:
        raise ValueError("Branch count or degree mismatch")
    roots = {m.decode().lstrip("\\"): {k.decode(): v for k, v in r.items()}
             for m, (r, _) in plans.items() if r}
    return dict(buffer=CELL.decode(), buffers=added, added_um2=added*cell_area, limit=limit,
                collapsed_sha256=original, netlist_sha256=digest(dest), max_branch_degree=degree,
                modules={m: d for m, d in stats.items() if d["trees"]}, sinks=roots)
