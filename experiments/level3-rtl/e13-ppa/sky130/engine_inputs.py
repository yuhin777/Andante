#!/usr/bin/env python3
"""Buffer macro inputs on a mapped standalone folded engine.

The exact emitted structures are specific to the SKY130 overlay and Yosys
backend. The selector and key ports retain their bit order, control,
clock and latency. Re-read the result and require byte-exact recovery
after following each inserted BUF connection back to its source.
"""

from pathlib import Path
import argparse
import hashlib
import json
import re

CELL = "sky130_fd_sc_hd__buf_4"
TAG = "__ob4_cand_"
HEADER = re.compile(
    r"^module \\ob4_(packed_candidates|sky130_bank)\$openbpu4_fold_engine\.selector\.g_(bank|pair)\[(\d+)\]\.ram ",
    re.M,
)
SRAM = re.compile(r"^  sky130_sram_1rw1r_(64|128)x256_8 [^\n]+\n.*?^  \);\n", re.M | re.S)


def verify(ok, detail):
    if not ok:
        raise ValueError(detail)


def convert(module, packed, data):
    """Split shared lane masks by row and optionally isolate data and address."""
    decl = []
    cells = []

    def branch(stem, src, width=1):
        name = TAG + stem
        bus = f"[{width - 1}:0] " if width > 1 else ""
        decl.append(f"  wire {bus}{name};\n")
        for bit in range(width):
            tail = f"[{bit}]" if width > 1 else ""
            pin = src + tail
            wire = name + tail
            cells.append(f"  {CELL} {TAG}buf{len(cells)} (\n    .A({pin}),\n    .X({wire})\n  );\n")
        return name

    if packed:
        buffered = branch("lane", "lane")
        for pin in ["A", "A2"]:
            token = f".{pin}(lane)"
            verify(module.count(token) == 1, token)
            module = module.replace(token, f".{pin}({buffered})")
    if data:
        branch("wd", "wd", 51)
        for addr in ["addr"] if packed else ["wa", "ra"]:
            branch(addr, addr, 8)
    count = 0

    def route(m):
        nonlocal count
        verilog = m[0]
        verify(m[1] == ("128" if packed else "64"), m[0])
        if packed:
            match = re.search(r"    \.wmask0\(\{ (.+) \}\)", verilog)
            mask = match[1].split(", ")
            neg = mask[-1]
            verify(re.fullmatch(r"_\d+_\[0\]", neg), neg)
            verify(mask == ["1'b0"] + ["lane"] * 7 + ["1'b0"] + [neg] * 7, match[1])
            high = branch(f"hi{count}", buffered)
            low = branch(f"lo{count}", neg)
            expression = ["1'b0"] + [high] * 7 + ["1'b0"] + [low] * 7
            verilog = verilog.replace(match[1], ", ".join(expression))
        if data:
            verify(len(re.findall(r"\bwd\b", verilog)) == 1 + int(packed), verilog)
            verilog = re.sub(r"\bwd\b", TAG + "wd", verilog)
            for i, src in enumerate(["addr", "addr"] if packed else ["wa", "ra"]):
                old = f".addr{i}({src}[7:0])"
                verify(verilog.count(old) == 1, old)
                verilog = verilog.replace(old, f".addr{i}({TAG}{src}[7:0])")
        count += 1
        return verilog

    module = SRAM.sub(route, module)
    verify(count == 3, count)
    if not cells:
        return module, 0
    pos = module.index("\n  sky130_") + 1
    body = module[:pos] + "".join(decl + cells) + module[pos:]
    return body, len(cells)


def collapse(module):
    # Parse the emitted declarations and actual connections independently.
    signal = TAG + r"\w+"
    wires = re.findall(r"^  wire (?:\[(\d+):0\] )?(" + signal + r");\n", module, re.M)
    module = re.sub(r"^  wire (?:\[\d+:0\] )?" + signal + r";\n", "", module, flags=re.M)
    pat = re.compile(
        r"^  " + CELL + " " + TAG + r"buf\d+ \(\n    \.A\(([^\s)]+)\),\n    \.X\(([^\s)]+)\)\n  \);\n",
        re.M,
    )
    pins = pat.findall(module)
    module = pat.sub("", module)
    mapping = {}
    for p, q in pins:
        verify(q not in mapping, q)
        if p.startswith(TAG):
            verify(p in mapping, p)
            p = mapping[p]
        mapping[q] = p
    for high, name in wires:
        if high:
            high = int(high)
            base = mapping[name + "[0]"][:-3]
            for b in range(high + 1):
                verify(mapping.pop(f"{name}[{b}]") == f"{base}[{b}]", name)
            mapping[name] = base
    verify(len(mapping) == len(wires), "missing wire or branch")
    for q in sorted(mapping, key=len, reverse=True):
        verify(q in module, q)
        module = module.replace(q, mapping[q])
    verify(TAG not in module, "extra branch")
    return module


KEYS = re.compile(
    r"^module \\ob4_(?:packed_keys|sky130_bank)\$openbpu4_fold_engine\.fetch\.(?:g_key\[[01]\]\.)?ram ",
    re.M,
)


def key_loads(module):
    """One local read-address buffer per bit for seven K macro columns."""
    name = TAG + "key_ra"
    token = ", ra }),"
    verify(module.count(token) == 7, "seven key column read addresses")
    verify(len(re.findall(r"\.addr1\(\{ .+, ra \}\)", module)) == 7, "unexpected key select")
    decl = [f"  wire [4:0] {name};\n"]
    for bit in range(5):
        decl.append(f"  {CELL} {TAG}buf{bit} (\n    .A(ra[{bit}]),\n    .X({name}[{bit}])\n  );\n")
    pos = module.index("\n  sky130_") + 1
    module = module.replace(token, f", {name} }}),")
    return module[:pos] + "".join(decl) + module[pos:]


def run(src, dest, data, keys=False):
    original = src.read_text()
    verify(TAG not in original, "reserved name")
    heads = list(HEADER.finditer(original))
    verify(len(heads) in [4, 8], "expected four pairs or eight banks")
    packed = len(heads) == 4
    verify(sorted(int(m[3]) for m in heads) == list(range(len(heads))), "bank indices")
    bodies = []
    last = 0
    cnt = 0
    for m in heads:
        verify(
            (m[1], m[2]) == (("packed_candidates", "pair") if packed else ("sky130_bank", "bank")), m[0]
        )
        lastline = original.index("endmodule\n", m.end()) + len("endmodule\n")
        source = original[m.start() : lastline]
        result, n = convert(source, packed, data)
        verify(collapse(result) == source, "collapse mismatch")
        cnt += n
        bodies.extend([original[last : m.start()], result])
        last = lastline
    bodies.append(original[last:])
    updated = "".join(bodies)
    if keys:
        names = list(KEYS.finditer(updated))
        verify(len(names) == (1 if packed else 2), "key slots")
        for m in reversed(names):
            end = updated.index("endmodule\n", m.end()) + len("endmodule\n")
            before = updated[m.start() : end]
            after = key_loads(before)
            verify(collapse(after) == before, "key collapse")
            cnt += 5
            updated = updated[: m.start()] + after + updated[end:]
    with dest.open("x") as out:
        out.write(updated)
    rebuilt = dest.read_text()
    for m in sorted([*HEADER.finditer(rebuilt), *KEYS.finditer(rebuilt)], key=lambda m: -m.start()):
        end = rebuilt.index("endmodule\n", m.end()) + len("endmodule\n")
        rebuilt = rebuilt[: m.start()] + collapse(rebuilt[m.start() : end]) + rebuilt[end:]
    verify(rebuilt.encode() == src.read_bytes(), "output digest mismatch")
    verify(
        cnt == (28 if packed else 0) + data * (236 if packed else 536) + keys * (5 if packed else 10),
        "incorrect added count",
    )
    return dict(
        input_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
        output_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
        packed=packed,
        data=data,
        keys=keys,
        cell=CELL,
        count=cnt,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument(
        "--data", action="store_true", help="Also isolate selector address and write data inputs"
    )
    p.add_argument("--keys", action="store_true", help="Also isolate fetch read address inputs")
    a = p.parse_args()
    print(json.dumps(run(a.source, a.destination, a.data, a.keys), sort_keys=True))
