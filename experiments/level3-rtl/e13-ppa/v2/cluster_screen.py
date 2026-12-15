"""Run one continuous attention map and a reversible two-pass 2 ns cluster screen."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def check_inputs(arm):
    from partition import verify_arm
    from technology import digest
    for row in Path("SHA256SUMS").read_text().splitlines():
        expected, filename = row.split(maxsplit=1)
        require(digest(Path(filename)) == expected, filename)
    build = verify_arm(arm)
    require(build["parameters"].get("ATTENTION_ONLY") == 1, "Wrong execution profile")
    require(digest(Path("timing.tcl")) ==
            "c8d1c5b5fb1ba00c9445d9c2cd1cc64f1ce09d45fff872e606064a381dcf45bb",
            "Changed T4 timing contract")
    require(not Path("drivers.json").exists(), "Do not use historical isolation sites")
    return build


def prepare(arm, build):
    from control import combine
    from cross import repair
    from estimate import prepare_graph
    from technology import digest, save
    from cluster_map import reserve_output
    out, work = Path("reports"), Path("work")
    raw = out / arm
    tech = read(out / "technology.json")
    logic = read(raw / "logic.json")
    require(read(raw / "release.json") == build and logic["git_sha"] == build["git_sha"],
            "Different map")
    reserve_output(work / "netlist.v", logic["netlist_sha256"])
    prepare_graph(raw, work, tech)
    local = read(raw / "local8/buffers.json")
    src = work / "local8.v"
    (work / "netlist.v").rename(src)
    cross = repair(src, work, out, tech, local)
    combined = combine(logic, local, cross, tech)
    require(digest(work / "netlist.v") == combined["netlist_sha256"], "Different repaired graph")
    save(out / "buffers.json", combined)
    for name in ("interface.lib", "banks.tcl", "storage.json", "release.json", "graphs.json"):
        shutil.copyfile(raw / name, out / name)
    shutil.copyfile(raw / "local8/buffers.json", out / "local8.json")
    shutil.copyfile("SHA256SUMS", out / "inputs.sha256")
    shutil.copyfile(__file__, out / "cluster_screen.py")
    for name in ("timing.tcl", "diagnostics.tcl"):
        shutil.copyfile(name, out / name)
    storage = read(raw / "storage.json")
    census = dict(arm=arm, git_sha=build["git_sha"], cell_count=logic["digital_cells"] +
                  combined["buffers"] + storage["bank_count"], raw_um2=logic["area_um2"],
                  logic_um2=combined["area_um2"], bank_count=storage["bank_count"],
                  macro_um2=storage["scenarios"]["nominal"]["area_um2"],
                  repaired_sha256=digest(Path("cross.v.gz")),
                  mapped_sha256=digest(Path("graphs/netlist.v.gz")),
                  local_sha256=digest(Path("graphs/local8/netlist.v.gz")))
    save(out / "census.json", census)
    print("PREPARED", census, flush=True)
    return census


def queries(source):
    """Keep the original global timing and electrical checks ahead of diagnostic queries."""
    prefix, marker, _ = source.partition("if {[file exists reports/interface.lib]} {\n    source reports/banks.tcl")
    require(marker and prefix.count("report_worst_slack") == 1, "Changed global timing checks")
    check, = [s for s in source.splitlines() if s.endswith(" > reports/violations.rpt")]
    require(check.startswith("report_check_types -max_slew -max_capacitance -max_fanout "),
            "Changed library checks")
    require(prefix.count("-period 5000") == 1 and prefix.count("-group_path_count 10 ") == 1,
            "Review clock budget and report depth")
    prefix = prefix.replace("-period 5000", "-period 2000")
    prefix = prefix.replace("-group_path_count 10 ", "-group_path_count 100 ")
    return prefix + """
puts "GLOBAL_PATHS_DONE"
flush stdout
""" + check + """
puts "LIBRARY_CHECKS_DONE"
flush stdout
foreach mode {max min} {
    report_wns -$mode -digits 6
    report_tns -$mode -digits 6
    report_checks -from [all_inputs -no_clock] -path_delay $mode -digits 4 \\
        -fields {slew cap fanout input_pin} > reports/in_$mode.rpt
    report_checks -to [all_outputs] -path_delay $mode -digits 4 \\
        -fields {slew cap fanout input_pin} > reports/ports_$mode.rpt
    flush stdout
}
source reports/banks.tcl
foreach role [lsort [array names banks]] {
    set starts {}
    set ends {}
    foreach name $banks($role) {
        set pin [get_pins $name/clk]
        if {[llength $pin] != 1} {error "Bad clock pin $name"}
        lappend starts {*}$pin
        lappend ends {*}[get_pins $name/*]
    }
    if {$role eq "iram"} {set iram_start $starts}
    if {$role eq "smem"} {set smem_end $ends}
    puts "MACRO $role [llength $starts] [llength $ends]"
    flush stdout
    report_checks -from $starts -path_delay max -digits 4 \\
        -fields {slew cap fanout input_pin} > reports/from_${role}_max.rpt
    report_checks -to $ends -path_delay max -digits 4 \\
        -fields {slew cap fanout input_pin} > reports/to_${role}_max.rpt
}
report_checks -from $iram_start -to $smem_end -path_delay max -digits 4 \\
    -fields {slew cap fanout input_pin} > reports/iram_smem_max.rpt
"""


def time_graph(arm, build, limit):
    from cluster import TOP
    from flow import run
    from technology import STA, digest
    out = Path("reports")
    census = read(out / "census.json")
    require(census["arm"] == arm and read(out / "release.json") == build, "Different prepared arm")
    tech = read(out / "technology.json")
    require([h for name, h in tech["tools"].items() if name.endswith("/bin/sta")] == [digest(STA)],
            "Different STA binary")
    require(digest(out / "interface.lib") ==
            "e3aa3bf945dfa766c62ae962e73cf62a7cbc48ce16a551bb45c1b84388d1976b",
            "Changed T4 SRAM view")
    require(census["cell_count"] <= limit, "Review linked graph memory requirement")
    require(digest(Path("work/netlist.v")) == read(out / "buffers.json")["netlist_sha256"],
            "Different graph before STA")
    require(not (out / "sta.log").exists(), "Use fresh reports")
    script = queries(Path("timing.tcl").read_text())
    path = out / "screen.tcl"
    path.write_text(script + '\nputs "SCREEN_DONE"\n')
    run([STA, "-no_init", "-threads", "4", "-exit", path], out / "sta.log", dict(os.environ, TOP=TOP))
    log = (out / "sta.log").read_text()
    require("IO_BITS 975 11638" in log and "SCREEN_DONE" in log and "Error" not in log, "Incomplete STA")
    for mode in ("min", "max"):
        for family in ("", "reg_", "in_", "ports_"):
            require("slack (" in (out / f"{family}{mode}.rpt").read_text(), "Missing timing path")
    require(not (out / "check_setup.rpt").read_text().strip(), "Inspect check_setup.rpt")
    print("STA_COMPLETE", arm, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=("native", "andante"))
    p.add_argument("--phase", choices=("verify", "map", "prepare", "sta", "all"), default="verify")
    p.add_argument("--max-cells", type=int, required=False)
    args = p.parse_args()
    if args.phase in ("sta", "all"):
        require(args.max_cells is not None and args.max_cells > 0, "Set the host admission limit")
    build = check_inputs(args.arm)
    print("VERIFIED", build["git_sha"], args.arm, flush=True)
    for name in ("map", "prepare", "sta"):
        if args.phase not in ("all", name):
            continue
        begin = time.monotonic()
        if name == "map":
            subprocess.run([sys.executable, "-B", "cluster_map.py", args.arm], check=True)
        elif name == "prepare":
            prepare(args.arm, build)
        else:
            time_graph(args.arm, build, args.max_cells)
        print(name, "seconds", time.monotonic()-begin, flush=True)


if __name__ == "__main__":
    main()
