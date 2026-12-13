#!/usr/bin/env python3
"""Check Vivado coverage separately from route status and clock slack."""

import argparse
import json
import math
import re
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def coverage(text):
    counts = {}
    for key, value in re.findall(r"checking (\w+) \((\d+)\)", text):
        require(counts.setdefault(key, int(value)) == int(value), f"conflicting {key}")
    for key in ("no_clock", "constant_clock", "pulse_width_clock", "unconstrained_internal_endpoints",
                "no_input_delay", "no_output_delay", "multiple_clock", "generated_clocks",
                "loops", "partial_input_delay", "partial_output_delay", "latch_loops"):
        require(key in counts, f"missing check_timing entry for {key}")
    return {key: val for key, val in counts.items() if val}


def timing(text):
    summary = re.search(r"Design Timing Summary.*?WNS\(ns\)[^\n]*TPWS Total Endpoints\s*\n"
                        r"[ \t-]+\n([^\n]+)", text, re.DOTALL)
    require(summary, "missing setup/hold/pulse summary")
    cols = summary.group(1).split()
    require(len(cols) == 12, f"incomplete timing summary {cols}")
    results = {}
    for i, kind in enumerate(("setup", "hold", "pulse")):
        worst, total, failing, endpoints = cols[4*i:4*i+4]
        require(math.isfinite(float(worst)) and math.isfinite(float(total)), f"invalid {kind} slack")
        require(0 <= int(failing) <= int(endpoints) and int(endpoints) > 0, f"invalid {kind} count")
        results[kind] = (float(worst), float(total), int(failing), int(endpoints))
    return results


def clock_binding(metadata, connections):
    design = metadata["system_diagram_metadata"]
    clocks = [c for c in design["xsa"]["clocks"] if str(c["id"]) == "2"]
    require(len(clocks) == 1, "platform clock ID 2")
    clock = clocks[0]
    source = "ii_level1_wire/ulp_m_aclk_ctrl_00"
    require(clock["type"] == "FIXED" and clock["orig_name"] == source.replace("/", "_") and
            float(clock["spec_frequency"]) == 50 and float(clock["spec_period"]) == 20,
            "wrong fixed clock metadata")
    name = "openbpu4_xrt_1"
    units = [(region, unit) for region in design["xclbin"]["user_regions"]
             for unit in region["compute_units"] if unit.get("cu_name") == name]
    require(len(units) == 1 and units[0][1]["kernel_name"] == "openbpu4_xrt", "wrong CU")
    region, unit = units[0]
    pins = [p for p in unit["clocks"] if p.get("port_name") == "ap_clk"]
    require(len(pins) == 1 and str(pins[0].get("id")) in {"2", "not_specified", "", "None"},
            "conflicting packaged CU clock")
    for edge in region.get("connectivity", []):
        a, b = edge["node1"], edge["node2"]
        if b.get("name") == name and b.get("port_name") == "ap_clk":
            require(a["type"] == "ip_clock" and f'{a["name"]}/{a["port_name"]}' == source,
                    "conflicting image clock driver")
    rows = re.findall(r"^Compute Unit: (\S+)\s*\nSource Pin: (\S+)\s*\nDestination Pin: (\S+)",
                      connections, re.MULTILINE)
    require([src for cu, src, dst in rows if cu == name and dst == name+"/ap_clk"] == [source],
            "missing or conflicting clock connection")


def check(directory, stage, mode):
    def read(suffix):
        data = (directory / f"{stage}.{suffix}").read_text()
        require(data.strip(), f"empty {stage}.{suffix}")
        return data

    require(not list(directory.glob("*.error")), "failed implementation report hook")
    require(stage != "routed" or mode == "engine", "linked designs require the final image")
    info = {}
    for line in read("status.tsv").splitlines():
        name, value = line.split("\t")
        require(name not in info and value, f"invalid status {line}")
        info[name] = value
    require(info["clock"] and abs(float(info["period_ns"]) - 20.0) < 0.001, "kernel clock")
    require(int(info["kernel_registers"]) > 0, "no kernel registers")
    if stage != "final":
        expected = (1035, 668) if mode == "engine" else (596, 785)
        require((int(info["data_inputs"]), int(info["outputs"])) == expected, "OOC port count")
        require(info["clock_site"] == "BUFGCE_X0Y116", "wrong OOC clock buffer")
    if mode != "engine":
        engines = [info[k] for k in info if re.fullmatch(r"engine\d+", k)]
        require(len(set(engines)) == len(engines) == (2 if mode == "folded" else 0),
                "wrong folded engine count")
        for i in (0, 1):
            require(int(info[f"core{i}_registers"]) > 0, "empty core")
            for delay in ("min", "max"):
                slack = float(info[f"core{i}_{delay}"])
                require(math.isfinite(slack) and (stage == "synth" or slack >= 0), "core timing")
    if stage == "final":
        require(mode in ("native", "folded"), "invalid linked design")
        require(abs(float(info["pcie_period_ns"]) - 4.0) < 0.001, "PCIe clock")
        for delay in ("min", "max"):
            paths = read(f"pcie.{delay}.rpt")
            require("Slack (MET)" in paths and "VIOLATED" not in paths, "PCIe timing path")
        read("dfx.rpt")
        require(int(info["dfx_errors"]) == 0, "DFX violation")
        read("slr.rpt")
        clock_binding(json.loads(read("system.json")), read("connections.txt"))
    detail = read("check_timing.rpt")
    read("clocks.rpt")
    text = read("timing.rpt")
    checks = coverage(text + "\n" + detail)
    values = timing(text)
    print(f"{stage} {mode} timing {values}, check_timing issues {checks}")
    require(not checks, "review every clock, path and port in the verbose timing report")
    if stage == "synth":
        print("OOC synthesis coverage only. Timing is estimated.")
        return
    require(info["fully_routed"] == "1" and info["route_errors"] == "0", "incomplete routing")
    require("Design State" in text and re.search(r"Design State\s*:\s*(?:Fully )?Routed\b", text), "not a routed report")
    for scope in ("global", "kernel"):
        for delay in ("min", "max"):
            slack = float(info[f"{scope}_{delay}"])
            require(math.isfinite(slack) and slack >= 0, f"negative {scope} {delay} slack")
    for kind, (worst, total, failing, _) in values.items():
        require(worst >= 0 and total == 0 and failing == 0, f"{kind} violation")
    print("PASS routed timing and coverage checks. Verify DFX, the image and board separately.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("stage", choices=("synth", "routed", "final"))
    parser.add_argument("mode", choices=("native", "engine", "folded"))
    args = parser.parse_args()
    check(args.directory, args.stage, args.mode)
