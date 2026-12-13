#!/usr/bin/env python3
"""Join successful two-request E12 runs with mapped OpenSTA power screens."""
import argparse
import csv
import json
import math
from pathlib import Path
import sys


def need(ok, detail):
    if not ok:
        raise ValueError(detail)


def read_case(folder, point, inventory, netlist):
    name = f"{point['tokens']}-{point['mode']}"
    info = json.loads((folder / f"{name}.sample").read_text())
    for key in ("cycles", "windows", "sampled_pairs"):
        need(info[key] == point[key], (key, name))
    seen = {file: sha for sha, file in
            (r.split() for r in (folder / "inputs.sha256").read_text().splitlines())}
    extra_area = 0.0
    if (folder / "buffers.json").is_file():
        evidence = json.loads((folder / "buffers.json").read_text())
        need(evidence["source_sha256"] == evidence["collapsed_sha256"] == netlist, "Buffer collapse")
        extra_area = evidence["added_logic_mm2"]
        need(math.isclose(extra_area, evidence["buffers"] * evidence["cell_area_um2"] / 1e6), "Buffer area")
    else:
        need(seen["netlist.v"] == netlist, "Netlist identity")
    if "area.json" in seen:
        need(seen["area.json"] == inventory["mapped_area_json_sha256"], "Mapping identity")
    need(seen[f"{name}.txt.gz"] == point["trace_sha256"], "Activity identity")
    coverage = {k: int(v) for k, v in
                (r.split() for r in (folder / f"{name}.coverage").read_text().splitlines() if r.strip())}
    need(coverage.get("saif", 0) == info["selected_bits"] and info["mapped_q"] > 0, (name, coverage))
    rows = {}
    for row in (folder / f"{name}.power").read_text().splitlines():
        fields = row.split()
        if fields and fields[0] in ("Sequential", "Combinational", "Macro", "Clock", "Pad", "Total"):
            rows[fields[0]] = [float(x) for x in fields[1:5]]
    need(set(rows) == {"Sequential", "Combinational", "Macro", "Clock", "Pad", "Total"}, name)
    for i, total in enumerate(rows["Total"]):
        subtotal = sum(row[i] for kind, row in rows.items() if kind != "Total")
        need(math.isclose(subtotal, total, rel_tol=0.001), (name, subtotal, total))
    period = info["period_ps"] * 1e-12
    internal, switching, leakage, total = rows["Total"]
    # Report imported Liberty macro internal power just once. Retain any
    # activity-dependent macro-output switching in the total.
    macro = rows["Macro"]
    need(math.isclose(macro[0] * period * 1e12, inventory["clock_internal_pJ_per_cycle"],
                      rel_tol=0.001), (name, "macro clock term", macro[0]))
    need(math.isclose(macro[2] * 1e3, inventory["leakage_mW"], rel_tol=0.001), (name, "macro leakage"))
    need(math.isclose(internal + switching + leakage, total, rel_tol=0.001), name)
    return dict(buffers_mm2=extra_area, period_ns=period * 1e9, macro_internal_mW=1e3 * macro[0],
                other_dynamic_mW=1e3 * (internal + switching - macro[0]),
                dynamic_mW=1e3 * (internal + switching), leakage_mW=1e3 * leakage,
                clock_tree_mW=1e3 * rows["Clock"][3], total_mW=1e3 * total)


def compute(point, memory, power, case, rows):
    n, mode, cycles = point["tokens"], point["mode"], point["cycles"]
    need(cycles == int(case["cycles"]), "Incorrect E12 pair")
    area = memory["macro_plus_cell_area_mm2"] + power.get("buffers_mm2", 0.0)
    latency = cycles * power["period_ns"] * 1e-9 / 2
    watts = power["total_mW"] / 1000
    dynamic = power["dynamic_mW"] / 1000
    energy = watts * latency
    result = dict(tokens=n, mode=mode, pair_cycles=cycles, area_mm2=area, **power,
                  amortized_s_request=latency, requests_s=1 / latency, rows_s=rows / latency,
                  rows_s_mm2=rows / (latency * area), mJ_request=energy * 1e3,
                  rows_J=rows / energy, requests_J=1 / energy, edp_J_s=energy * latency,
                  pair_ddr_bytes=int(case["ddr_bytes"]), pair_l2_bytes=int(case["l2_bytes"]))
    # Sensitivities only. The factors are explicit user-adjustable assumptions.
    for factor in (0.75, 1.25):
        result[f"dynamic_x{factor}_mJ_request"] = 1e3 * latency * (watts + (factor - 1) * dynamic)
    for pj_bit in (10, 20, 40):
        result[f"external_{pj_bit}pJ_bit_mJ_request"] = int(case["ddr_bytes"]) * 4 * pj_bit * 1e-9
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("inventory", type=Path)
    ap.add_argument("activity", type=Path)
    ap.add_argument("summary", type=Path, help="E12 diagnostic summary.csv")
    for arm in ("native", "folded"):
        ap.add_argument(f"--{arm}", type=Path, nargs=2, required=True, metavar=("MAP_DIR", "POWER_DIR"))
    ap.add_argument("--csa64", action="store_true")
    a = ap.parse_args()
    memory = json.loads(a.inventory.read_text())
    data = json.loads(a.activity.read_text())
    with a.summary.open() as f:
        e12 = {(int(c["tokens"]), c["mode"]): c for c in csv.DictReader(f) if c["attention"] and int(c["attention"])}
    results = {}
    for point in data:
        key = (point["tokens"], point["mode"])
        arm = "native" if key[1] == "native" else "folded"
        m, p = getattr(a, arm)
        entry = memory[arm]
        digest = (m / "netlist.sha256").read_text().split()[0]
        power = read_case(p, point, entry, digest)
        need(key not in results, key)
        results[key] = compute(point, entry, power, e12[key], 16 if a.csa64 else 4)
    need(set(results) == {(n, mode) for n in ((32768,) if a.csa64 else (24576, 49152))
                          for mode in ("native", "idle", "serial", "mixed")}, "Case coverage")
    need(len({r["period_ns"] for r in results.values()}) == 1, "Different service periods")
    for (n, mode), result in results.items():
        baseline = results[n, "native"]
        for k in ("rows_s", "rows_s_mm2", "rows_J", "total_mW", "mJ_request", "edp_J_s"):
            result[f"{k}_over_native"] = result[k] / baseline[k]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(next(iter(results.values()))))
    writer.writeheader()
    writer.writerows(results.values())


if __name__ == "__main__":
    main()
