#!/usr/bin/env python3
"""Check a fetched C12 point against the staged inputs and independently retained release."""
import argparse
import contextlib
import os
from pathlib import Path
import re
from c12_point import PERIOD, SLEW, SLOT, VERSION, digest, read, require, store, tcl, verify_graph

ROLES = dict(iram=2, l1d=8, l2=4, smem=64, tmem=32)
FOLDED = dict(candidate=16, key=4, masks=2, metadata=2, query=8)
DFF = "DFFHQNx1_ASAP7_75t_R"
WARNINGS = [13178, 13211, 13244, 13277, 13310, 13343, 13376, 14772, 14805, 14838]


@contextlib.contextmanager
def in_stage(path):
    here = Path.cwd()
    try:
        os.chdir(path)
        yield
    finally:
        os.chdir(here)


def one(pattern, text):
    values = re.findall(pattern, text, flags=re.M)
    require(len(values) == 1, (pattern, values[:3]))
    return values[0]


def paths(text, mode, count):
    blocks = text.split("Startpoint: ")[1:]
    require(len(blocks) == count, ("Path count", count, len(blocks)))
    for block in blocks:
        start = block.split()[0]
        end = one(r"^Endpoint: (\S+)", block)
        require(one(r"^Path Type: (\w+)", block) == mode and
                one(r"^Path Group: (\w+)", block) == "core", (start, end, mode))
        slack = float(one(r"^\s*([-\d.]+)\s+slack \(MET\)", block))
        require(slack >= 0, (start, end, slack))
        clocks = re.findall(r"^\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+clock core \(rise edge\)", block, re.M)
        require([tuple(map(float, c)) for c in clocks] ==
                [(SLEW, 0, 0), (SLEW, PERIOD, PERIOD) if mode == "max" else (SLEW, 0, 0)],
                (start, end, clocks))
        yield dict(start=start, end=end, slack_ps=slack), block


def ddr(text, mode, edge, expected):
    found = {}
    for row, block in paths(text, mode, 128):
        pin = row["end"] + "/D"
        data = block.split("data arrival time")[0]
        terminals = re.findall(r" ([\^v]) (\S+) \((\w+)\)\s*$", data, re.M)
        require(pin not in found and row["start"] == expected.get(pin), (pin, row["start"]))
        require(terminals[0] == (edge, row["start"], "in") and terminals[-1] == (edge, pin, DFF),
                (pin, terminals))
        require([p[2] for p in terminals[1:-1:2]] == ["INVxp67_ASAP7_75t_R", "INVx1_ASAP7_75t_R"]
                and len(terminals) == 6, (pin, terminals))
        found[pin] = row
    require(found.keys() == expected.keys(), "Incomplete DDR endpoint set")
    return min(found.values(), key=lambda r: r["slack_ps"])


def audit(prior, pair, stage, reports, arm):
    g = read(prior / "release.json")
    require(g["parent"] == digest(pair) == digest(stage / "pair.json") and
            digest(prior / "release.json") == digest(stage / "release.json"), "Release identity")
    evidence = read(pair)
    row = verify_graph(evidence, g, arm)
    control = evidence["arms"][arm]
    original = prior / row["run"]
    require(digest(str(original)+".audit.json") == row["audit"], "Parent audit")
    point = read(stage / "point.json")
    require(point == read(reports / "point.json") and
            (point["arm"], point["period_ps"], point["axi_slot_ps"], point["clock_slew_ps"]) ==
            (arm, PERIOD, SLOT, SLEW), "Point identity")
    require(set(point["inputs"]) == {p.name for p in stage.iterdir()
                                    if p.is_file() and p.name != "point.json"}, "Stage inventory")
    for f, h in point["inputs"].items():
        require(digest(stage / f) == h, f)
    require(digest(reports/"repair.json") == row["receipt"] and
            digest(reports/"plan.json") == row["plan"], "Receipt identity")
    receipt = read(reports/"repair.json")
    require(receipt["netlist_sha256"] == row["final_expanded_sha256"] and
            receipt["collapsed_sha256"] == row["baseline_expanded_sha256"], "Graph lineage")
    require(digest(reports/"interface.lib") == control["bank_view_sha256"], "Memory view")
    plan = read(reports/"plan.json")
    require(plan["arm"] == arm and plan["git_sha"] == VERSION, "Wrong arm")
    ref = original / "reference"
    for f in ["interface.lib", "banks.tcl"]:
        require(digest(reports/f) == digest(ref/f), f)
    tech = read(reports/"technology.json")
    reference = read(ref/"technology.json")
    for data in [tech, reference]:
        data["python"] = data["python"].split()[0]
    require(tech == reference and tech["sha256"] == control["executed_tech"], "Library or tool drift")
    with in_stage(stage):
        expected = tcl(plan)
    require((reports/"screen.tcl").read_text() == expected, "Unexpected effective constraints")
    log = (reports/"sta.log").read_text()
    require("Error" not in log and " time 1ps" in log and " capacitance 1fF" in log, "OpenSTA")
    warnings = re.findall(r"^Warning.*", log, re.M)
    require(warnings == [f"Warning 1212: work/SIMPLE.lib line {n}, timing group from output port."
                         for n in WARNINGS], warnings)
    require(one(r"^core\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*$", log)
            == ("3333.00", "0.00", "1666.50"), "Effective clock")
    for marker in ["IO_BITS 975 11638", "GLOBAL_PATHS_DONE", "LIBRARY_CHECKS_DONE",
                   "DDR_RECEIVERS 128", "DDR_DONE", "SCREEN_DONE"]:
        require(log.splitlines().count(marker) == 1, marker)
    for f in ["check_setup.rpt", "violations.rpt"]:
        require(not (reports/f).read_text().strip(), f)
    pulse = (reports/"pulse.txt").read_text().split()
    require(len(pulse) == 6 and pulse[:2] == ["Group", "Slack"] and set(pulse[2]) == {"-"}
            and pulse[3:] == ["No", "paths", "found."], "Unexpected pulse report")
    # In this build -violators also returns zero slack marked MET.
    status = (reports/"failing.txt").read_text().strip().splitlines()
    require(status[0] == "min_delay/hold group core" and not status[1] and
            status[2].split() == ["Required", "Actual"] and
            status[3].split() == ["Endpoint", "Delay", "Delay", "Slack"]
            and set(status[4]) == {"-"}, "Unexpected failure header")
    zero = {f"m_axi_{bus}addr[{i}]": "(output)" for bus in ("ar", "aw") for i in range(6)}
    zero.update({f"gen_core[{c}].core/u_iram/ram/g_iram.u_mem/wd[{i}]": "(OB4RAM_iram)"
                 for c in range(2) for i in range(64)})
    for line in status[5:]:
        name, cell, *fields = line.split()
        require(zero.pop(name, None) == cell and fields == ["0.000000"]*3 + ["(MET)"], line)
    require(not zero, "Missing zero-slack endpoints")
    banks = {k: re.findall(r"\{(\S+?)\}", v) for k, v in re.findall(
        r"^set banks\((\w+)\) \[list (.*)\]", (reports/"banks.tcl").read_text(), re.M)}
    roles = dict(ROLES, **(FOLDED if arm == "andante" else {}))
    require({k: len(set(v)) for k, v in banks.items()} == roles == control["bank_roles"], "Bank membership")
    require([(k, int(v)) for k, v in re.findall(r"^MACRO (\w+) (\d+) [1-9]\d*$", log, re.M)]
            == sorted(roles.items()), "Macro clocks")
    sinks = {p+"/"+cell+"/D": net for pair_sinks in plan["ddr_sinks"]
             for p, cell, _, _, net in pair_sinks}
    stats = {}
    for mode in ("max", "min"):
        worst, wns, tns = [float(one("^"+key+" "+mode+r" ([-\d.]+)$", log))
                           for key in ("worst slack", "wns", "tns")]
        require(worst >= 0 and tns == wns == 0, (worst, wns, tns))
        def query(name, count=1):
            report = (reports/(name+mode+".rpt")).read_text()
            if report.strip() == "No paths found." and name == "iram_smem_":
                return None
            return min((r for r, _ in paths(report, mode, count)), key=lambda r: r["slack_ps"])
        queries = {k: query(k+"_" if k else k, 1 if k else 100) for k in ("", "in", "ports", "reg")}
        require(abs(queries[""]["slack_ps"] - worst) < .001, "Worst slack discrepancy")
        queries["global"] = queries.pop("")
        for role in roles:
            for direction, key in (("from", "start"), ("to", "end")):
                tag = direction+"_"+role
                path = query(tag+"_")
                require(path[key] in banks[role], (tag, path))
                queries[tag] = path
        if mode == "max":
            queries["iram_smem"] = query("iram_smem_")
        for trans, edge in (("rise", "^"), ("fall", "v")):
            label = "ddr_"+trans
            queries[label] = ddr((reports/(label+"_"+mode+".rpt")).read_text(), mode, edge, sinks)
        stats[mode] = dict(worst_ps=worst, wns_ps=wns, tns_ps=tns, failing=0, paths=queries)
    return dict(schema="C12-conditional-point-v1", arm=arm, hardware=VERSION, graph=row["final_expanded_sha256"],
                period_ps=PERIOD, clock_slew_ps=SLEW, axi_slot_ps=SLOT, area_um2=row["total_um2"],
                banks=roles, zero_slack_hold=len(status)-5, ddr_checks=len(sinks)*4, timing=stats, warnings=warnings,
                sha256={f.name: digest(f) for f in sorted(reports.iterdir()) if f.is_file()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("prior", "pair", "stage", "reports"):
        parser.add_argument(key, type=Path)
    parser.add_argument("arm", choices=["native", "andante"])
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    store(args.output, audit(args.prior, args.pair, args.stage, args.reports, args.arm))
