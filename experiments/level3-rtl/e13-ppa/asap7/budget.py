#!/usr/bin/env python3
"""Combine verified work, a digital graph and mutually exclusive memory models."""

from argparse import ArgumentParser
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import re

from events import PRIVATE, require

# The segmented design uses ordinary independently enabled 8-bit mats.
# The final four variants compare custom arrays against that same control.
VARIANTS = ("ordinary", "packed", "short", "local", "rank_id", "segmented",
            "q_only", "rank_only", "combined", "isolated_rank")
CUSTOM_Q = ("q_only", "combined")
CUSTOM_RANK = ("rank_only", "combined", "isolated_rank")


def choose(costs, probes, case, variant):
    c = costs["scenarios"][case]
    b = c["sram"].copy()
    if variant == "packed":
        b["key"] = c["optimized_key"]
    if variant not in ("ordinary", "packed"):
        b["key"] = probes["short_key"][case]
    if variant not in ("ordinary", "packed", "short"):
        b["query"] = c["optimized_query"]
    if variant == "rank_id":
        b["candidate"] = c["optimized_candidate"]
    if variant in ("segmented", "q_only"):
        b["candidate"] = c["optimized_segmented_candidate"]
    if variant in CUSTOM_Q:
        b["query"] = c["q_cim"]
    if variant in CUSTOM_RANK:
        b["candidate"] = c["selected_candidate_cim"]
    if variant == "isolated_rank":
        b["candidate"] = probes["isolated_candidate_cim"][case]
    return b


def wire_costs(banks, row, wires, charge):
    """Price only Q delivery and K distribution by replayed 0-to-1 transitions."""
    if wires is None or row["mode"] not in ("serial", "mixed"):
        return banks
    values = wires[str(row["tokens"])]
    require(values["cycles"][row["mode"]] == row["cycles"], "Different execution interval")
    require(values["rows_per_request"]*values["requests"] == row["rows"], "Different batch shape")
    reads = row["roles"]["query"]["read"]
    require(reads > 0 and charge > 0, "Empty query distribution")
    require(4*values["query_updates"] == reads, "Q issue and slice mismatch")
    require(3*values["key_updates"] == row["roles"]["key"]["read"], "K slot mismatch")
    query = banks["query"]
    require(query["width"] == 128, "Q geometry")
    # The model bills one 128-bit K lane per slice read. All four lanes see
    # the same complete 512-bit K update count, including padded tail keys.
    parts = query["events"]["read"]["components_pj"]
    delta = 0
    for name, component in (("key", "key_wire"), ("query", "delivery_wire")):
        rises = values[name+"_rises"]
        require(0 <= rises <= 512*values[name+"_updates"], name)
        delta += parts[component]*(rises/(128*reads*charge) - 1)
    price = query["read_pj"] + delta
    require(price > 0, "Nonpositive Q cost")
    return dict(banks, query=dict(query, read_pj=price, distribution_delta_pj=delta))


def bank_cost(b, counts, cycles, n, stress, ungated):
    bits = counts["written_bits"]
    require(0 <= bits <= counts["write"]*b["write_bits"], "Write mask out of bounds")
    area = n*b["area_um2"]
    read = sum(counts[k]*b[k + "_pj"] for k in ("read", "split_read", "export_read"))
    write = counts["write"]*b["write_fixed_pj"] + bits*b["write_per_bit_pj"]
    if stress and b["dual"]:
        area *= stress["area_um2"]
        read *= stress["read_pj_v2"]
        write *= stress["write_pj_v2"]
    extra = 0
    if ungated:
        active = sum(counts[k]*v["included_capture_clock_pj"] for k, v in b["events"].items())
        extra = n*b["ungated_internal_clock_pj"]*cycles - active
        require(extra >= -1e-5, "Overcharged capture clocks")
    return dict(area_um2=area, installed_bits=b["installed_bits"]*n,
                distribution_delta_pj=b.get("distribution_delta_pj", 0)*counts["read"],
                leakage_uw=b["leakage_uw"]*n, read_pj=read, write_pj=write,
                ungated_extra_pj=extra, dynamic_pj=read+write+extra)


def storage(row, variant, banks, stress=None, ungated=False):
    ledgers, total = {}, Counter()
    for role, counts in row["roles"].items():
        b = banks[role]
        n = b["count"] * (2 if role in PRIVATE else 1)
        entry = bank_cost(b, counts, row["cycles"], n, stress, ungated)
        ledgers[role] = entry
        total.update(entry)
        custom = (role == "query" and variant in CUSTOM_Q) or (role == "candidate" and variant in CUSTOM_RANK)
        total["custom_um2" if custom else "ordinary_um2"] += entry["area_um2"]
    return total, ledgers


def timing(folder, period):
    rules = (folder / "design_rules.rpt").read_text()
    log = (folder / "sta.log").read_text()
    slack = float(re.search(r"worst slack max ([-.\d]+)", log)[1])
    hold = float(re.search(r"worst slack min ([-.\d]+)", log)[1])
    electrical = ("(VIOLATED)" not in rules and rules.count("(MET)") >= 2
                  and not (folder / "setup.rpt").read_text().strip() and hold >= 0)
    launch = {}
    for f in folder.glob("from_*.rpt"):
        s = float(re.search(r"([-.\d]+)\s+slack \(", f.read_text())[1])
        launch[f.stem[5:]] = period - s
    return dict(checks=electrical, base=period-slack, launch=launch)


def period_bound(report, banks, nominal, roles):
    # Keep the nominal STA lower limit on period even when a replacement
    # reads faster. Only increase the bound. Interconnect and data-dependent
    # control changes beyond the interface need a separate implementation.
    constraints = [report["base"]]
    require(set(report["launch"]) == set(roles), "Uncovered SRAM timing paths")
    for role in roles:
        b = banks[role]
        delta = max(b["read_ps"], b["export_read_ps"], b["split_read_ps"]) - nominal[role]["read_ps"]
        constraints.extend([b["write_ps"], report["launch"][role]+delta])
        if role == "query":
            constraints.append(report["base"] + b["other_stage_wire_ps"])
    return max(constraints)


def clock_load(mapped, seq):
    """Input-pin load only. Ideal STA has no source cell on the clock port."""
    counts = json.loads((mapped / "area.json").read_text())["design"]["num_cells_by_type"]
    entries = {}
    for block in seq.read_text().split("\n  cell (")[1:]:
        name = block.partition(")")[0]
        if name not in counts:
            continue
        clocks = [v for v in block.split("\n    pin (")[1:] if re.search(r"clock\s*:\s*true;", v)]
        require(len(clocks) == 1, name)
        entries[name] = float(re.search(r"\bcapacitance\s*:\s*([\d.]+);", clocks[0])[1])*counts[name]
    require(entries and all(k in entries for k in counts if k.startswith(("DFF", "SDF", "ICG"))), "Clock coverage")
    # The timing view specifies 1 fF per external bank clock. Internal
    # captures have a separate, event-dependent cost in the storage model.
    external = sum(n for k, n in counts.items() if k.startswith("OB4RAM_"))
    return (sum(entries.values()) + external) * 0.7**2 / 1000


def manifest(path, name):
    value, = [line.split()[0] for line in path.read_text().splitlines()
              if line.strip() and Path(line.split(None, 1)[1]).name == name]
    return value


def digital(row, folder, mapped, load, seq, cost_sha256):
    name = f"{row['tokens']}-{row['mode']}"
    top, period = (folder / "settings").read_text().split()
    require(top == "openbpu4_cluster_top", "Expected a cluster")
    sample = json.loads((folder / (name + ".sample")).read_text())
    require(sample["cycles"] == row["cycles"] and sample["period_ps"] == int(period), "Time mismatch")
    trace = manifest(folder / "sample.sha256", name + ".txt.gz")
    require(trace == row["trace_sha256"], "Trace mismatch")
    require(manifest(folder / "sample.sha256", "costs.json") == cost_sha256, "SRAM model drift")
    coverage = dict(line.split() for line in (folder / (name + ".coverage")).read_text().splitlines() if line)
    require(int(coverage["saif"]) == sample["selected_bits"], "Incomplete SAIF import")
    values, = [v.split() for v in (folder / (name + ".power")).read_text().splitlines() if v.startswith("Total")]
    internal, switching, leak, total = map(float, values[1:5])
    require(abs(internal+switching+leak-total) < total*1e-5 and internal > 0 and switching > 0, "Power subtotal")
    logic = json.loads((load / "logic.json").read_text())
    require(set(logic["logical_banks"]) == set(row["roles"]), "Wrong arm")
    expected = manifest(load / "buffered.sha256", "netlist.v")
    require(manifest(folder / "inputs.sha256", "netlist.v") == expected, "Netlist drift")
    require(manifest(folder / "inputs.sha256", "area.json") == sha256((mapped / "area.json").read_bytes()).hexdigest(),
            "Different mapped designs")
    buffers = json.loads((load / "buffers.json").read_text())
    require(buffers["liberty_sha256"][seq.name] == sha256(seq.read_bytes()).hexdigest(), "Clock library drift")
    require(buffers["collapsed_sha256"] == buffers["source_sha256"] ==
            manifest(mapped / "netlist.sha256", "netlist.v"), "Source graph drift")
    require((folder / "image").read_text().strip() == (mapped / "image").read_text().strip(), "Tool image drift")
    ps = int(period)
    return dict(internal_w=internal, switching_w=switching, leakage_w=leak, clock_pj=clock_load(mapped, seq),
                mapped_um2=logic["logic_um2"], buffered_um2=logic["buffered_um2"],
                period_ps=ps, timing=timing(folder, ps), annotated=int(coverage["saif"]),
                unannotated=int(coverage["unannotated"]))


def estimate(row, digital, memory, bound, wire_factor, clock_factor):
    ps = digital["period_ps"]
    cycles = row["cycles"]
    seconds = cycles*ps*1e-12
    area = (digital["buffered_um2"]+memory["area_um2"])/1e6
    dyn = digital["internal_w"] + digital["switching_w"]*(1+wire_factor)
    clk = digital["clock_pj"]*clock_factor/ps
    arrays = memory["dynamic_pj"]/(cycles*ps)
    static = digital["leakage_w"] + memory["leakage_uw"]*1e-6
    total = dyn + clk + arrays + static
    duration = seconds/row["requests"]
    joules = duration*total
    rate = row["rows"]/seconds
    return dict(period_ps=ps, sta_min_period_ps=digital["timing"]["base"], timing_bound_ps=bound,
                electrical_checks=digital["timing"]["checks"],
                within_bound=ps >= bound and digital["timing"]["checks"],
                saif_pins=digital["annotated"], other_pins=digital["unannotated"],
                mapped_um2=digital["mapped_um2"], buffered_um2=digital["buffered_um2"],
                sram_um2=memory["ordinary_um2"], cim_um2=memory["custom_um2"],
                area_mm2=area, logic_dynamic_w=dyn, clock_w=clk, memory_dynamic_w=arrays,
                dynamic_w=dyn+clk+arrays, leakage_w=static, power_w=total,
                cycles=cycles, pair_ms=seconds*1e3, request_uj=joules*1e6,
                rows_s=rate, rows_s_mm2=rate/area, rows_j=rate/total,
                amortized_edp_uj_ms=joules*1e6*duration*1e3)


def write(path, rows):
    with path.open("w") as f:
        t = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        t.writeheader()
        t.writerows(rows)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("events", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--logic", type=Path, help="JSON with native/folded mapped, load, power and shared seq paths")
    p.add_argument("--stress", type=Path)
    p.add_argument("--wires", type=Path, help="Verified per-fixture rise counts from wires.py")
    args = p.parse_args()
    raw = (args.model / "costs.json").read_bytes()
    costs = json.loads(raw)
    probes = json.loads((args.model / "sensitivities.json").read_text())
    stress = json.loads(args.stress.read_text()) if args.stress else None
    wires = json.loads(args.wires.read_text()) if args.wires else None
    config = json.loads(args.logic.read_text()) if args.logic else None
    totals, components = [], []
    for row in json.loads(args.events.read_text()):
        native = row["mode"] == "native"
        if config:
            dirs = config["native" if native else "folded"]
            graph = digital(row, Path(dirs["power"]), Path(dirs["mapped"]), Path(dirs["load"]),
                            Path(config["seq"]), sha256(raw).hexdigest())
        for variant in (("ordinary",) if native else VARIANTS):
            # Cases isolate storage, transport and clock choices individually.
            for label, case, wire, clk, ungated in (
                    ("low", "low", 0, 1, False), ("nominal", "nominal", 0, 1, False),
                    ("high", "high", 0, 1, False), ("wire_clock", "nominal", 1, 2, False),
                    ("ungated", "nominal", 0, 1, True), ("dual_stress", "nominal", 0, 1, False),
                    ("uniform_wires", "nominal", 0, 1, False)):
                if label == "dual_stress" and not stress:
                    continue
                if label == "uniform_wires" and wires is None:
                    continue
                banks = choose(costs, probes, case, variant)
                if label != "uniform_wires" and wires is not None:
                    banks = wire_costs(banks, row, wires, costs["assumptions"][case]["charge"])
                memory, ledgers = storage(row, variant, banks, stress if label == "dual_stress" else None, ungated)
                key = dict(tokens=row["tokens"], mode=row["mode"], variant=variant, case=label)
                result = dict(**key, distribution_delta_pj=memory["distribution_delta_pj"],
                              memory_area_um2=memory["area_um2"], memory_uw=memory["leakage_uw"],
                              memory_pj=memory["dynamic_pj"], installed_bits=memory["installed_bits"])
                if config:
                    bound = period_bound(graph["timing"], banks, costs["scenarios"]["nominal"]["sram"], row["roles"])
                    result.update(estimate(row, graph, memory, bound, wire, clk))
                totals.append(result)
                if label == "nominal":
                    components.extend(dict(**key, role=role, **values) for role, values in ledgers.items())
    args.out.mkdir(parents=True, exist_ok=True)
    write(args.out / "totals.csv", totals)
    write(args.out / "roles.csv", components)


if __name__ == "__main__":
    main()
