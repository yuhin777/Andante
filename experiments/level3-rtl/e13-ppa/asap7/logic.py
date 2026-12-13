#!/usr/bin/env python3
"""Audit mapped ASAP7 leaves and optionally bound direct data-pin fanout."""

from argparse import ArgumentParser
from collections import Counter
import csv
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys

from banks import shapes
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sky130"))
from buffer import insert

DRIVER = b"BUFx4_ASAP7_75t_R"


def views(root):
    area, roles, hashes = {}, {}, {}
    for kind in ("AO", "INVBUF", "OA", "SIMPLE", "SEQ"):
        path, = root.glob(f"asap7sc7p5t_{kind}_RVT_TT_nldm_2*.lib*")
        data = path.read_bytes()
        hashes[path.name] = sha256(data).hexdigest()
        if path.suffix == ".gz":
            data = gzip.decompress(data)
        if not all(re.search(pattern, data) for pattern in (
            rb'nom_voltage\s*:\s*0.7;', rb'nom_temperature\s*:\s*25;',
            rb'time_unit\s*:\s*"1ps";', rb'capacitive_load_unit\s*\(1,\s*ff\);',
            rb'leakage_power_unit\s*:\s*"1pW";')):
            raise ValueError(path)
        for block in data.split(b"\n  cell (")[1:]:
            cell = block.partition(b")")[0]
            a = re.search(rb"\barea\s*:\s*([\d.]+)\s*(?:;|\n)", block)
            if not a or cell in roles:
                raise ValueError(cell)
            area[cell.decode()] = float(a[1])
            pins = roles[cell] = {}
            for part in block.split(b"\n    pin (")[1:]:
                name = part.partition(b")")[0]
                direction = re.search(rb"\bdirection\s*:\s*(\w+)", part)[1]
                if re.search(rb"\bclock\s*:\s*true\b", part) or name == b"CLK":
                    direction = b"clock"
                pins[name] = direction
                if cell == DRIVER and name == b"Y" and not re.search(rb'\bfunction\s*:\s*"A"', part):
                    raise ValueError("Expected a non-inverting buffer")
    if len(area) != 202 or roles[DRIVER] != {b"A": b"input", b"Y": b"output"}:
        raise ValueError("Check the RVT library selection")
    return area, roles, hashes


def audit(stats, area, top):
    modules = {m.lstrip("\\"): data for m, data in stats["modules"].items()}
    inventory, rows = Counter(), {}
    engines = 0

    def visit(key):
        nonlocal engines
        if key in rows:
            raise ValueError(f"Duplicate specialization {key}")
        if key.split("$")[0] == "openbpu4_fold_engine":
            engines += 1
        own, tree = Counter(), Counter()
        for name, n in modules[key]["num_cells_by_type"].items():
            if name in modules:
                if n != 1:
                    raise ValueError(name)
                tree.update(visit(name))
            elif name.startswith("OB4RAM_"):
                inventory[name.removeprefix("OB4RAM_")] += n
                own.update(banks=n)
            else:
                own.update(cells=n, area_um2=area[name]*n)
        tree.update(own)
        if not math.isclose(tree["area_um2"], modules[key].get("area", 0), abs_tol=0.001, rel_tol=1e-7):
            raise ValueError(f"Area mismatch in {key}")
        rows[key] = dict(module=key, direct_cells=own["cells"], cells=tree["cells"],
                         banks=tree["banks"], direct_um2=round(own["area_um2"], 6),
                         subtree_um2=round(tree["area_um2"], 6))
        return tree

    total = visit(top)
    if not (set(rows) == set(modules) and total["cells"] + total["banks"] == stats["design"]["num_cells"]):
        raise ValueError("Incomplete leaf ledger")
    common = top == "openbpu4_cluster_top"
    if engines not in ((0, 2) if common else (1,)):
        raise ValueError(engines)
    bits = 0
    for role, count, d, w, dual in shapes():
        factor = engines if role in ("metadata", "query", "candidate", "key", "masks") else int(common)
        if inventory[role] != factor*count:
            raise ValueError(role)
        bits += d*w*inventory[role]
    if bits != 8 * (int(common)*480*1024 + engines*44672):
        raise ValueError(bits)
    return rows, dict(logic_um2=round(total["area_um2"], 6), digital_cells=total["cells"],
                      engines=engines, logical_banks=inventory, logical_bytes=bits//8)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("mapped", type=Path)
    p.add_argument("views", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--buffered", type=Path, help="Write a checked, bounded fanout graph")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    area, roles, hashes = views(args.views)
    manifest = (args.mapped / "inputs.sha256").read_text()
    for name, h in hashes.items():
        if not any(line.startswith(h + " ") and line.endswith("/" + name) for line in manifest.splitlines()):
            raise ValueError(name)
    top = (args.mapped / "top").read_text().strip()
    rows, totals = audit(json.loads((args.mapped / "area.json").read_text()), area, top)
    if args.buffered:
        data = insert(args.mapped / "netlist.v.gz", args.buffered, roles, area[DRIVER.decode()],
                      hashes, 8, DRIVER, b"Y")
        if data["collapsed_sha256"] != (args.mapped / "netlist.sha256").read_text().split()[0]:
            raise ValueError("Digest mismatch")
        (args.out / "buffers.json").write_text(json.dumps(data, indent=2) + "\n")
        totals.update(buffers=data["buffers"], buffered_um2=round(
            totals["logic_um2"] + data["added_logic_mm2"]*1e6, 6))
    with (args.out / "modules.csv").open("w") as stream:
        csvout = csv.DictWriter(stream, fieldnames=list(rows[top]), lineterminator="\n")
        csvout.writeheader()
        csvout.writerows(rows.values())
    (args.out / "logic.json").write_text(json.dumps(totals, indent=2) + "\n")
    print(json.dumps(totals))


if __name__ == "__main__":
    main()
