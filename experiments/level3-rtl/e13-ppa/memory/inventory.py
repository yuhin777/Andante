#!/usr/bin/env python3
"""Audit Yosys memory inference, OpenRAM views and the mapped cluster census."""

import argparse
import csv
import gzip
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path

# (array, logical bank count, depth, width, macro width, macro depth,
#  instances per bank, port contract). Widths and counts are RTL parameters.
COMMON = (
    ("iram", 2, 4096, 64, 64, 256, 16, "1RW, instruction pair"),
    ("smem", 64, 512, 32, 64, 256, 2, "1R1W, separate rows, byte masks"),
    ("tmem", 32, 256, 128, 128, 256, 1, "1R1W, separate rows, cell masks"),
    ("l1d", 8, 64, 512, 80, 64, 7, "1RW, byte masks"),
    ("l2", 4, 512, 512, 128, 256, 8, "1RW, byte masks"),
)
ENGINE = (
    ("query", 4, 128, 128, 128, 256, 1, "1RW, live heads only"),
    ("metadata", 1, 128, 64, 64, 256, 1, "1RW, low or high half update"),
    ("key", 2, 17, 512, 80, 64, 7, "1RW per alternating slot"),
    ("candidate", 8, 640, 51, 64, 256, 3, "1RW, row offset 320"),
    ("masks", 1, 320, 16, 64, 256, 2, "1R1W, read n while writing n-1"),
)


def macro_name(width, words):
    return f"sky130_sram_1rw1r_{width}x{words}_8"


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def describe_macro(views, width, depth):
    """Read the specific ORFS TT views. Reject unexpected units or tables."""
    name = macro_name(width, depth)
    root = views / name
    path = root / (name + "_TT_1p8V_25C.lib")
    lib = path.read_text()
    lef = (root / (name + ".lef")).read_text()
    model = (root / (name + ".v")).read_text()
    for key, value in (("time_unit", '"1ns"'), ("voltage_unit", '"1V"'),
                       ("current_unit", '"1mA"'), ("leakage_power_unit", '"1mW"'),
                       ("nom_voltage", "1.8"), ("nom_temperature", "25"),
                       ("word_width", str(width)), ("address_width", str(depth.bit_length() - 1))):
        require(re.search(rf"\b{key}\s*:\s*{re.escape(value)}\s*;", lib), f"Unexpected {key} in {path}")
    require("capacitive_load_unit(1, pF)" in lib, f"Check capacitance unit in {path}")
    require(f"module {name}(" in model and f"MACRO {name}" in lef, name)
    require(re.search(rf"parameter NUM_WMASKS\s*=\s*{width//8}\s*;", model), f"Masks in {name}")
    size = re.search(r"\bSIZE\s+([\d.]+) BY ([\d.]+)", lef)
    dx, dy = map(float, size.groups())
    area = float(re.search(r"\barea\s*:\s*([\d.]+)", lib)[1])
    require(math.isclose(area, dx * dy, rel_tol=1e-8), f"LEF vs Liberty area in {name}")
    leakage = float(re.search(r"\bcell_leakage_power\s*:\s*([\d.]+)", lib)[1])
    edges = [float(x) for x in re.findall(
        r"(?:rise|fall)_power\(scalar\)\s*{\s*values\(\"([\d.e+\-]+)\"\)", lib)]
    require(len(edges) == 12 and len(set(edges)) == 1, f"Review per-mode clock energy for {name}")
    conditions = re.findall(r'\bwhen\s*:\s*"([^"]+)"', lib)
    require(set(conditions) == {"!csb0 & !web0", "csb0 & !web0", "!csb0 & web0",
                                "csb0 & web0", "!csb1", "csb1"}, f"Power modes for {name}")
    read = lib.split("bus(dout1)", 1)[1].split("bus(addr1)", 1)[0]
    require('related_pin : "clk1"' in read and "timing_type : falling_edge" in read, name)
    delays = []
    for table in ("cell_rise", "cell_fall"):
        rows = read.split(table + "(CELL_TABLE)", 1)[1].split("}", 1)[0]
        delays.extend(float(x) for x in re.findall(r"[\d]+\.[\d]+", rows))
    require(len(delays) == 18, f"Check clock-to-Q tables in {name}")
    return {
        "lef_width_um": dx, "lef_height_um": dy, "area_um2": area,
        "leakage_mW": leakage, "per_clock_edge_pJ": edges[0],
        "both_clocks_pJ_per_cycle": 4 * edges[0],
        "dout1_falling_edge_ns_table_range": [min(delays), max(delays)],
        "sha256": {f.name: digest(f) for f in (path, root / (name + ".lef"),
                                              root / (name + ".gds"), root / (name + ".v"))},
    }


def bank_costs(common, engines, models, packed=False):
    rows = []
    for arr, banks, depth, width, mw, md, copies, contract in (COMMON if common else ()) + (
            ENGINE if engines else ()):
        if arr in {item[0] for item in ENGINE}:
            banks *= engines
        groups, rows_per_group, bits_per_group = banks, depth, width
        if packed and arr == "key":
            groups, rows_per_group = banks // 2, 64
            contract = "1R1W, opposite slots only, row = 32 * slot + line"
        if packed and arr == "candidate":
            groups, bits_per_group = banks // 2, 128
            mw = 128
            contract = "1RW, split reads both, scalar writes byte lanes 0-6 or 8-14"
        nr, nc = math.ceil(rows_per_group / md), math.ceil(bits_per_group / mw)
        require(nr * nc == copies, arr)
        cell = macro_name(mw, md)
        model = models[cell]
        count = groups * copies
        rows.append(dict(array=arr, banks=banks, words=depth, width_bits=width, contract=contract,
                         depth_slices=nr, width_slices=nc,
                         cell=cell, instances=count, logical_bytes=banks * width * depth // 8,
                         installed_bytes=count * mw * md // 8,
                         area_mm2=count * model["area_um2"] / 1e6,
                         leakage_mW=count * model["leakage_mW"],
                         clock_internal_pJ_per_cycle=count * model["both_clocks_pJ_per_cycle"]))
        if packed:
            rows[-1].update(physical_groups=groups, group_rows=rows_per_group,
                            group_width_bits=bits_per_group)
    return rows


def coarse_audit(log, rows):
    """Match raw $mem_v2 cells and keep every unbound cell in the audit."""
    targets = {(r["words"], r["width_bits"]): r for r in rows}
    require(len(targets) == len(rows), "Ambiguous memory shapes")
    observed, entries = Counter(), []
    with gzip.open(log, "rt") as stream:
        for line in stream:
            if line.startswith("module "):
                module = line.split()[1].lstrip("\\")
            if not line.startswith("  cell $mem_v2 "):
                continue
            cell = line.split()[2].lstrip("\\")
            params = {}
            for detail in stream:
                if detail.startswith("    connect "):
                    break
                if detail.startswith("    parameter "):
                    _, key, value = detail.split(maxsplit=2)
                    params[key.lstrip("\\")] = value.strip()
            depth, width, reads, writes = (int(params[k]) for k in ("SIZE", "WIDTH", "RD_PORTS", "WR_PORTS"))
            role = targets.get((depth, width))
            sync_reads = params["RD_CLK_ENABLE"].split("'")[1].count("1")
            if role:
                require((reads, writes, sync_reads) == (1, 1, 1), f"Port mismatch on {module}.{cell}")
                observed[role["array"]] += 1
            entries.append(dict(module=module, cell=cell, words=depth, width_bits=width,
                                read_ports=reads, clocked_reads=sync_reads, write_ports=writes,
                                destination=role["array"] if role else "standard cells"))
    require(observed == Counter({r["array"]: r["banks"] for r in rows}), f"Coarse census mismatch in {log}")
    return entries


def mapped_audit(path, totals):
    report = json.loads(path.read_text())
    design = report["design"]
    modules = {k.lstrip("\\") for k in report["modules"]}
    cells = {k: v for k, v in design["num_cells_by_type"].items() if "sram_1rw1r" in k}
    require(cells == totals["cells"], f"Mapped census mismatch in {path}: {cells}")
    require(design["num_memories"] == 0, f"Unmapped memory in {path}")
    for module in report["modules"].values():
        for kind in module["num_cells_by_type"]:
            require(kind in cells or kind in modules or kind.startswith("sky130_fd_sc_hd__"),
                    f"Unpriced cell {kind} in {path}")
    totals["mapped_area_json_sha256"] = digest(path)
    totals["standard_cell_area_mm2"] = design["area"] / 1e6
    totals["macro_plus_cell_area_mm2"] = totals["area_mm2"] + totals["standard_cell_area_mm2"]


def write_csv(path, records):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--views", type=Path, required=True, help="ORFS sky130ram directory")
    ap.add_argument("--coarse", type=Path, required=True, help="Directory with coarse-{0,1}.log.gz")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--packed", action="store_true", help="Audit the optional packed binding")
    for target in ("native", "folded", "engine"):
        ap.add_argument("--" + target, type=Path, help="Mapped Yosys stat -json output")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    models = {macro_name(w, d): describe_macro(args.views, w, d)
              for w, d in sorted({(row[4], row[5]) for row in COMMON + ENGINE})}
    result = {"macros": models}
    if args.packed:
        result["binding"] = "packed"
    for name, nengine in (("native", 0), ("folded", 2), ("engine", 1)):
        rows = bank_costs(name != "engine", nengine, models, args.packed)
        write_csv(args.out / (name + "-banks.csv"), rows)
        cells = Counter()
        for row in rows:
            cells[row["cell"]] += row["instances"]
        totals = {k: sum(r[k] for r in rows) for k in ("instances", "logical_bytes", "installed_bytes",
                                                       "area_mm2", "leakage_mW", "clock_internal_pJ_per_cycle")}
        totals["cells"] = cells
        if name != "engine":
            log = args.coarse / f"coarse-{int(nengine > 0)}.log.gz"
            inferred = coarse_audit(log, rows)
            write_csv(args.out / (name + "-inferred.csv"), inferred)
            totals["coarse_sha256"] = digest(log)
            totals["inferred_arrays"] = len(inferred)
        if getattr(args, name):
            mapped_audit(getattr(args, name), totals)
        result[name] = totals
    (args.out / "memory.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
