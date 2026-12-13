#!/usr/bin/env python3
"""Audit every $mem_v2 at the two sides of the Xilinx memory mapper."""
from collections import Counter
import csv
import json
from pathlib import Path
import re
import sys


def cells(path):
    """Read only cell identities and parameters from a Yosys dump."""
    with path.open() as stream:
        for line in stream:
            if line.startswith("module "):
                module = line.split()[1].lstrip("\\")
            if not line.startswith("  cell "):
                continue
            _, kind, name = line.split()
            params = {}
            for part in stream:
                if part.startswith(("    connect ", "  end")):
                    break
                if part.startswith("    parameter "):
                    _, param, value = part.replace("parameter signed ", "parameter ", 1).split(maxsplit=2)
                    params[param.lstrip("\\")] = value.strip().strip('"')
            yield module, kind.lstrip("\\"), name.lstrip("\\"), params


def inventory(path):
    rows = {}
    for module, kind, name, params in cells(path):
        if kind != "$mem_v2":
            raise ValueError(kind)
        key = f"{module}.{name}"
        if key in rows:
            raise ValueError(f"Ambiguous memory {key}")
        rows[key] = dict(
            module=module, name=name, words=int(params["SIZE"]), width=int(params["WIDTH"]),
            read_ports=int(params["RD_PORTS"]), write_ports=int(params["WR_PORTS"]),
            clocked_reads=params["RD_CLK_ENABLE"].split("'")[-1].count("1"))
    return rows


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def audit(out):
    before = inventory(out / "before.il")
    remaining = inventory(out / "remaining.il")
    decisions = {}
    with (out / "map.log").open() as stream:
        for line in stream:
            match = re.match(r"mapping memory (.+) via (\S+)", line)
            if match:
                key, choice = match.groups()
                if key in decisions:
                    raise ValueError(f"Duplicate mapping for {key}")
                decisions[key] = choice
    overlap = decisions.keys() & remaining.keys()
    unmatched = before.keys() ^ (decisions.keys() | remaining.keys())
    if overlap or unmatched:
        raise ValueError(f"Memory overlap {sorted(overlap)}, unmatched {sorted(unmatched)}")
    for key, row in before.items():
        if key in remaining and row != remaining[key]:
            raise ValueError(f"Changed residual memory {key}")
        row["destination"] = decisions.get(key, "pending FF mapping")
    write_csv(out / "arrays.csv", list(before.values()))
    fields = ("READ_WIDTH_A", "READ_WIDTH_B", "WRITE_WIDTH_A", "WRITE_WIDTH_B",
              "WRITE_MODE_A", "WRITE_MODE_B", "DOA_REG", "DOB_REG")
    rams = [dict(module=mod, cell=name, primitive=kind, **{p: params.get(p) for p in fields})
            for mod, kind, name, params in cells(out / "ram.il")]
    write_csv(out / "primitives.csv", rams)
    seen = Counter(row["primitive"] for row in rams)
    counts = json.loads((out / "memory.json").read_text())["design"]["num_cells_by_type"]
    expected = {k: n for k, n in counts.items() if k.startswith(("RAM", "URAM"))}
    if seen != expected or len(remaining) != counts.get("$mem_v2", 0):
        raise ValueError(f"Primitive or hierarchy count mismatch {seen} vs {expected}")
    print("RAM primitives before FF mapping", dict(sorted(seen.items())))
    print("Logical arrays", len(before), "pending FF mapping", len(remaining),
          "bits", sum(row["words"] * row["width"] for row in remaining.values()))
    if (out / "final.json").exists():
        report = json.loads((out / "final.json").read_text())
        design = report["design"]
        modules = {name.lstrip("\\") for name in report["modules"]}
        mapped = {k: n for k, n in design["num_cells_by_type"].items() if k not in modules}
        if sum(mapped.values()) != design["num_cells"]:
            raise ValueError("Final primitive total inconsistent with design count")
        if design["num_memories"] or mapped.get("$mem_v2") or not any(k.startswith("RAMB") for k in mapped):
            raise ValueError("Unexpected final memory mapping")
        print("Final primitives", dict(sorted(mapped.items())))


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
