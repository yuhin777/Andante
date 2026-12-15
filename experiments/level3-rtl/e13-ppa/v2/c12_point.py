#!/usr/bin/env python3
"""Stage or time a verified C12 electrical graph on the H16 service timebase."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

PERIOD = 3333
SLOT = 5000
SLEW = 20
VERSION = "6a7785951f34d6fd123b3b878e759b75332fd267"
CONTROL = "5133c41fc7aa0c8c412773f5ff6aaf50573770113e21c47f5839640379735e06"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(f):
    h = hashlib.sha256()
    with Path(f).open("rb") as fp:
        for block in iter(lambda: fp.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read(f):
    return json.loads(Path(f).read_bytes())


def store(f, data):
    Path(f).write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def verify_graph(pair, graph, arm):
    require(graph["schema"] == "C12-graph-intervention-v1" and pair["schema"] == "C12-evidence-v1",
            "Wrong release schema")
    require(graph["hardware"] == pair["hardware"] == VERSION, "C12 hardware identity")
    require(arm in ("native", "andante"), "Unknown arm")
    control = pair["arms"][arm]
    cfg = control["parameters"]
    require(cfg == dict(NUM_CORES=2, DOT_P=2, L2_BYTES=131072, ENABLE_K32=1, ENABLE_DIRECT=1,
                        ENABLE_VEC=1, ENABLE_IDX=0, ENABLE_FOLD=int(arm == "andante"),
                        ATTENTION_ONLY=1), "C12 scope")
    require(pair["top"] == "openbpu4_cluster_top" and control["timing_sha256"] == CONTROL,
            "Original clock or top")
    run = pair["replays"]["c12-3333ps"]
    require(run["core_period_ps"] == PERIOD and graph["service_ps"] == run["axi_slot_ps"] == SLOT,
            "Service contract")
    for window in run["arms"].values():
        require(window["duration_ps"] == PERIOD * window["ticks"], "Wrong activity duration")
    row = graph["arms"][arm]
    require(row["baseline_expanded_sha256"] == control["timed_graph_expanded"], "Rollback parent")
    return row


def stage(args):
    prior, evidence = args.prior, args.pair
    graph = read(prior / "release.json")
    require(graph["parent"] == digest(evidence), "Mismatched parent")
    row = verify_graph(read(evidence), graph, args.arm)
    original = prior / row["run"]
    require(digest(original / "reference/plan.json") == row["plan"], "Plan identity")
    require(digest(original / "reference/allow.json") == row["selection_sha256"], "Selection")
    require(digest(str(original) + ".audit.json") == row["audit"], "Previous audit")
    require(not args.dest.exists(), "Fresh destination required")
    shutil.copytree(original, args.dest)
    shutil.copyfile(evidence, args.dest / "pair.json")
    shutil.copyfile(prior / "release.json", args.dest / "release.json")
    shutil.copyfile(__file__, args.dest / "c12_point.py")
    store(args.dest / "point.json", dict(arm=args.arm, period_ps=PERIOD, axi_slot_ps=SLOT,
          clock_slew_ps=SLEW, inputs={p.name: digest(p) for p in sorted(args.dest.iterdir())
                                    if p.is_file()}))


def tcl(plan):
    src = Path("reference/screen.tcl")
    require(digest(src) == CONTROL, "Unreviewed constraints")
    s = src.read_text().replace("create_clock -name core -period 2000 $clock_pin",
        f"create_clock -name core -period {PERIOD} $clock_pin\n"
        f"set_clock_transition {SLEW} [get_clocks core]\nreport_clock_properties")
    require(s.count("create_clock ") == s.count("set_clock_transition ") == 1, "Clock definition")
    s = s.replace('puts "SCREEN_DONE"', "")
    pos = s.index("    report_checks -from $starts")
    end = s.index("\n}", pos)
    s = s[:end] + "\n" + s[pos:end].replace("max", "min") + s[end:]
    sinks = plan["ddr_sinks"]
    pins = []
    require(len(sinks) == 64, "Missing DDR bit")
    for i, pair in enumerate(sinks):
        require(len(pair) == 2 and {r[0] for r in pair} == {"gen_core[0].core", "gen_core[1].core"},
                "DDR fanout")
        for parent, cell, lib, pin, net in pair:
            require(lib == "DFFHQNx1_ASAP7_75t_R" and pin == "D" and net == f"ddr_bytes_i[{i}]",
                    "Unknown DDR input binding")
            pins.append("{" + parent + "/" + cell + "/D}")
    require(len(set(pins)) == 128, "Duplicate DDR receiver")
    s += "\nset receivers [get_pins [list " + " ".join(pins) + "]]\n"
    return s + r"""
puts "DDR_RECEIVERS [llength $receivers]"
if {[llength $receivers] != 128} {error "Incomplete DDR coverage"}
foreach mode {max min} {
    foreach polarity {rise fall} {
        report_checks -${polarity}_to $receivers -path_delay $mode -group_path_count 128 \
            -endpoint_path_count 1 -digits 4 -fields {slew cap fanout input_pin} \
            > reports/ddr_${polarity}_$mode.rpt
    }
}
puts "DDR_DONE"
flush stdout
report_check_types -min_pulse_width -min_period -recovery -removal -violators -digits 6 > reports/pulse.txt
report_check_types -max_delay -min_delay -violators -max_count 2000 -format end -digits 6 > reports/failing.txt
puts "SCREEN_DONE"
"""


def run():
    from technology import STA, audit, same_technology
    point = read("point.json")
    for name, expected in point["inputs"].items():
        require(digest(name) == expected, name)
    graph = read("release.json")
    require(graph["parent"] == digest("pair.json"), "Pair binding")
    row = verify_graph(read("pair.json"), graph, point["arm"])
    require((point["period_ps"], point["axi_slot_ps"], point["clock_slew_ps"]) ==
            (PERIOD, SLOT, SLEW), "Stale configuration")
    subprocess.run([sys.executable, "-B", "root_repair.py", "patch"], check=True)
    out = Path("reports")
    require(digest(out / "repair.json") == row["receipt"], "Reconstructed graph evidence")
    require(digest("work/netlist.v") == row["final_expanded_sha256"], "Timing graph")
    require(same_technology(audit(out, Path("work")), read("reference/technology.json")),
            "Different technology")
    shutil.copyfile("point.json", out / "point.json")
    script = out / "screen.tcl"
    script.write_text(tcl(read(out / "plan.json")))
    with (out / "sta.log").open("w") as stream:
        subprocess.run([STA, "-no_init", "-threads", "4", "-exit", script],
                       env=dict(os.environ, TOP="openbpu4_cluster_top"),
                       stdout=stream, stderr=subprocess.STDOUT, check=True)
    log = (out / "sta.log").read_text()
    require("SCREEN_DONE" in log and "DDR_DONE" in log and "Error" not in log, "Incomplete STA")
    print("E13 point complete, verify timing and endpoint coverage separately.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("stage")
    setup.add_argument("prior", type=Path)
    setup.add_argument("pair", type=Path)
    setup.add_argument("arm", choices=["native", "andante"])
    setup.add_argument("dest", type=Path)
    commands.add_parser("run")
    options = parser.parse_args()
    stage(options) if options.command == "stage" else run()
