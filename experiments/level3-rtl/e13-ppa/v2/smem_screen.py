"""Calibrate a C5 Native SMEM to FP4 path and measure a paired production MMA engine replacement."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
import lzma
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

from module_screen import SEALS, digest, write
from router_link import CELL, PIN, declarations
from tracker_screen import ASYNC, C5, PREFIX, RTL, comparison, map_block, read, require

BASE = "836a9a421d414049dfa2c77007f50861fa951324"
ENGINE = "openbpu4_tc_mma_engine"
OWNER = "u_tensor.engine"
TOP = "smem_cut"
SOURCES = ["rtl/allegro/common/blackwell_fifo.sv", RTL + "openbpu4_pkg.sv",
           RTL + "openbpu4_tensor_pkg.sv", "rtl/openbpu4/v2/openbpu4_direct_fetch.sv",
           RTL + ENGINE + ".sv"]
SEAL = {k: h for k, h in C5.items() if not k.endswith(".rpt")}
SEAL.update({
    "reports/release.json": "6813b25c5b5bfd49a58cd309af01b9fa140be246ce2da1fa8bd6d925b8718b7c",
    "reports/from_smem_max.rpt": "2983d813d63779d5f117f02abb1fea013ed539c68dd6c02f8738008ba9e670fe",
})
RAM = {"smem": ("u_smem_fabric/u_smem", 32, 89), "tmem": ("u_tensor/tmem/mem", 16, 291)}


def extract(src):
    prefix = (PREFIX + "." + ASYNC).encode()
    selected = {}
    with gzip.open(src, "rb") as f:
        tail = b""
        while chunk := f.read(4 << 20):
            blocks = (tail + chunk).split(b"\nendmodule\n")
            tail = blocks.pop()
            for raw in blocks:
                h = re.search(rb"^module (\S+) ", raw[:1024], re.M)
                if h and prefix in h[1]:
                    name = h[1].split(prefix)[1].decode().lstrip(".")
                    if not name or name.startswith(("u_tensor", "u_smem_fabric")):
                        require(name not in selected, name)
                        selected[name] = raw.strip().decode() + "\nendmodule\n"
    require(len(selected) == 321, "Review C5 hierarchy")
    banks = selected["u_smem_fabric.u_smem"]
    for index in range(32):
        instance = banks.split(f"  \\bank[{index}].ram  (\n")[1].split("\n  );", 1)[0]
        require(f".rd(read_q[{32*index+31}:{32*index}])" in instance, "SMEM bank offset")
    require("assign tc_smem_rd_rsp[1028:5] = read_q;" in selected["u_smem_fabric"] and
            ".tc_smem_rd_rsp(tc_smem_rd_rsp)" in selected["u_tensor"], "SMEM payload offset")
    return selected


def wrapper(parts):
    """Bind the complete Tensor and SMEM fabric at the C5 subsystem boundary."""
    wires = defaultdict(list)
    body = []
    for inst in ("u_smem_fabric", "u_tensor"):
        kind, ports = declarations(parts[inst])
        binding = parts[""].split(f" {inst} (\n")[1].split("\n  );", 1)[0]
        links = dict(PIN.findall(binding))
        require(ports.keys() == links.keys() and links["rst_n"] == "_000_", inst)
        for port, net in links.items():
            if "'" in net:
                require(port.startswith("idx_") and re.fullmatch(r"\d+'b0+", net), net)
                continue
            require(re.fullmatch(r"\w+", net), net)
            wires[net].append(ports[port])
        body.append(f"  {kind} {inst} (\n{binding}\n  );\n")
    reset = {inst: (cell, ports) for cell, inst, ports in CELL.findall(parts[""])
             if inst in ("_373_", "_374_")}
    require(len(reset) == 2 and ".Y(_000_)" in reset["_374_"][1], "Check reset")
    for inst, (cell, ports) in reset.items():
        body.append(f"  {cell} {inst} (\n{ports}  );\n")
        for port, net in PIN.findall(ports):
            wires[net].append(("output" if port == "Y" else "input", ""))
    io, ext, decls = {"input": -1, "output": 0}, [], []
    for net, uses in wires.items():
        width = uses[0][1]
        outputs = sum(d == "output" for d, _ in uses)
        require(outputs <= 1 and all(w == width for _, w in uses), net)
        if net.startswith("tc_smem_"):
            require(len(uses) == 2 and outputs == 1, net)
        # idx_smem_rd_rsp is a direct alias of the entire SMEM data bus.
        # An external output load here would silently change every read.
        private = len(uses) > 1 or net.startswith("idx_")
        direction = "input" if outputs == 0 else "wire" if private else "output"
        if direction != "wire":
            ext.append(net)
            io[direction] += int(width.split(":")[0][1:]) + 1 if width else 1
        decls.append(f"  {direction} {width}{net};\n")
    require("idx_smem_rd_rsp" not in ext and "tc_smem_rd_rsp" not in ext, "SMEM aliases")
    head = f"module {TOP} (\n  " + ",\n  ".join(ext) + "\n);\n"
    return head + "".join(decls + body) + "endmodule\n", io


def slot_map(source):
    """Identify storage by data connectivity, independent of Yosys flop numbering."""
    fanout, sinks = defaultdict(list), defaultdict(list)
    for typ, inst, body in CELL.findall(source):
        pins = dict(PIN.findall(body))
        if typ.startswith("DFF"):
            sinks[pins["D"]].append(inst)
        else:
            output = pins.pop("Y")
            for node in pins.values():
                fanout[node].append(output)
    reached, exits = {}, Counter()
    for bit in range(1024):
        queue = [f"tc_smem_rd_rsp[{bit+5}]"]
        visited, slots = set(), set()
        for node in queue:
            if node in visited:
                continue
            visited.add(node)
            slots.update(sinks.get(node, ()))
            queue.extend(fanout.get(node, ()))
            if node not in fanout and node not in sinks:
                exits[node.split("[")[0]] += 1
        reached[bit] = sorted(slots)
    names = sorted({name for group in reached.values() for name in group})
    require(len(names) == 6144 and all(len(x) == 6 for x in reached.values()),
            "Expected four A and two B slot sinks per SMEM bit")
    return names, dict(slots_by_payload_bit=reached, combinational_leaves=exits)


def stage(args):
    here = Path(__file__).resolve().parent
    repo = here.parents[3]

    def git(*opts):
        return subprocess.check_output(["git", *opts], cwd=repo)

    rev = git("rev-parse", "--verify", "--end-of-options",
              (args.revision or "HEAD") + "^{commit}").decode().strip()
    git("merge-base", "--is-ancestor", BASE, rev)
    tools = args.archive / "tools-t4"
    manifest = tools / "SHA256SUMS"
    require(digest(manifest) == SEALS["tools-t4"], "T4 helpers")
    for path, h in SEAL.items():
        require(digest(args.artifacts / path) == h, path)
    dest = args.dest.resolve()
    dest.mkdir(parents=True)
    for line in manifest.read_text().splitlines():
        h, name = line.split(maxsplit=1)
        require(digest(tools / name) == h, name)
        shutil.copyfile(tools / name, dest / name)
    for name in ("module_screen.py", "router_link.py", "tracker_screen.py", "smem_screen.py"):
        shutil.copyfile(here / name, dest / name)
    for path in SEAL:
        if path.startswith("reports/"):
            shutil.copyfile(args.artifacts / path, dest / Path(path).name)
    ref = read(dest / "release.json")
    params = {k: ref["parameters"][k] for k in ("DOT_P", "ENABLE_DIRECT")}
    require(params == {"DOT_P": 2, "ENABLE_DIRECT": 1}, "Wrong production profile")
    cases = {}
    for case, sha in (("c10", BASE), ("c11", rev)):
        live = case == "c11" and args.worktree
        folder = dest / "design" / case
        folder.mkdir(parents=True)
        sources = []
        for source in SOURCES:
            file = folder / Path(source).name
            file.write_bytes((repo / source).read_bytes() if live else git("cat-file", "blob", sha + ":" + source))
            if case == "c10" or source != SOURCES[-1]:
                require(digest(file) == ref["sha256"][source], "Review changed " + source)
            sources.append(case + "/" + file.name)
        cases[case] = dict(top=ENGINE, git_sha=sha, worktree=live, sources=sources,
                           parameters=params, defines=["SYNTHESIS"], include_dirs=[], rtl_sha256=digest(file))
        print(case, sha, cases[case]["rtl_sha256"], params, flush=True)
    parts = extract(args.artifacts / "cross.v.gz")
    cut, io = wrapper(parts)
    (dest / "cut.v").write_text(cut)
    nstage = sum(text.count("  DFF") for n, text in parts.items() if n.endswith(".fp4.stage0"))
    require(nstage > 0, "No FP4 capture pins")
    (dest / "tensor.v.xz").write_bytes(lzma.compress(parts.pop("u_tensor").encode(), preset=2))
    parts.pop("")
    engine = [k for k in parts if k == OWNER or k.startswith(OWNER + ".")]
    require(len(engine) == 3, "Check direct fetch and FIFO")
    with lzma.open(dest / "c5.v.xz", "wb", preset=2) as f:
        for key in engine:
            f.write(parts.pop(key).encode())
    with lzma.open(dest / "fixed.v.xz", "wb", preset=2) as f:
        for text in parts.values():
            f.write(text.encode())
    write(dest / "link.json", dict(mode="fast", arm="native", period_ps=2000, source_c5=SEAL,
          routers=list(cases), cases=cases, io=io, fp4_stage0_bits=nstage, tool_manifest=SEALS["tools-t4"],
          inputs={str(p.relative_to(dest)): digest(p) for p in sorted(dest.rglob("*")) if p.is_file()}))


def engine_top(net):
    matches = [m for m in net.split("\nendmodule\n") if re.search(
        r"^module \\?openbpu4_tc_mma_engine(?:\$|\s|\()", m[:1024], re.M)]
    require(len(matches) == 1, "Review engine hierarchy")
    return matches[0] + "\nendmodule\n"


def timing_script(template, out, slots, continuous):
    require(template.count("-period 5000") == 1, "Clock template")
    pre, sep, rest = template.replace("-period 5000", "-period 2000").partition("    source reports/banks.tcl")
    tail = rest.split("report_clock_min_period\n", 1)
    require(sep and len(tail) == 2, "Memory queries")
    body = ""
    for role, (scope, count, _) in RAM.items():
        pins = " ".join(f"{{{scope}/bank[{n}].ram/g_{role}.u_mem}}" for n in range(count))
        body += f"    set banks({role}) [list {pins}]\n"
    body += r"""
    foreach role {smem tmem} {
        set starts($role) {}
        set ends($role) {}
        foreach name $banks($role) {
            set pin [get_pins $name/clk]
            if {[llength $pin] != 1} {error "Bad clock pin $name"}
            lappend starts($role) {*}$pin
            lappend ends($role) {*}[get_pins $name/*]
        }
        puts "MACRO $role [llength $starts($role)] [llength $ends($role)]"
        foreach mode {min max} {
            report_checks -from $starts($role) -path_delay $mode -fields {slew cap fanout input_pin} -digits 4 > reports/from_ROLE_$mode.rpt
            report_checks -to $ends($role) -path_delay $mode -fields {slew cap fanout input_pin} -digits 4 > reports/to_ROLE_$mode.rpt
        }
    }
}
proc sample {name args} {
    report_checks -digits 4 -fields {slew cap fanout input_pin} -path_delay max {*}$args > reports/$name.rpt
}
proc pin_by_name {name} {
    set pin [get_pins $name]
    if {[llength $pin] != 1} {error "Expected one $name"}
    return $pin
}
foreach name {SLOT_NAMES} {set marked($name) 1}
set engine {}
set launches {}
set captures {}
set fp4 {}
set dots {}
foreach pin [all_registers -clock_pins] {
    set name [get_full_name $pin]
    if {![string match u_tensor/engine/* $name]} {continue}
    lappend engine $pin
    set flop [lindex [split $name /] 2]
    if {[info exists marked($flop)]} {lappend launches $pin}
}
foreach pin [all_registers -data_pins] {
    set name [get_full_name $pin]
    if {[string match u_tensor/engine/* $name]} {
        set flop [lindex [split $name /] 2]
        if {[info exists marked($flop)]} {lappend captures $pin}
    } elseif {[string match u_tensor/dots/* $name]} {
        lappend dots $pin
        if {[string match u_tensor/dots/*.fp4/stage0/* $name]} {lappend fp4 $pin}
    }
}
puts "CENSUS [llength $engine] [llength $launches] [llength $captures] [llength $fp4] [llength $dots]"
sample smem_slots -from $starts(smem) -to $captures
sample smem_fp4 -from $starts(smem) -to $fp4
sample smem_dots -from $starts(smem) -to $dots
sample slots_fp4 -from $launches -to $fp4
sample slots_dots -from $launches -to $dots
sample engine_fp4 -from $engine -to $fp4
sample engine_dots -from $engine -to $dots
sample all_fp4 -to $fp4
set driver [pin_by_name {u_smem_fabric/u_smem/bank[24].ram/g_smem.u_mem/rd[5]}]
sample bit_slots -from $starts(smem) -through $driver -to $captures
sample bit_fp4 -from $starts(smem) -through $driver -to $fp4
""".replace("SLOT_NAMES", " ".join(slots)).replace("ROLE_", "$" + "{role}_")
    if continuous:
        body += """
sample calibration -from $starts(smem) -through $driver \
    -through [pin_by_name u_tensor/engine/_222570_/Y] -through [pin_by_name u_tensor/dots/_23366_/Y] \
    -to [pin_by_name {u_tensor/dots/g_lane[0].fp4/stage0/_1422_/D}]
"""
    text = pre + body + "report_clock_min_period\n" + tail[1]
    return text.replace("reports/", f"{out}/").replace(f"{out}/interface.lib", "reports/interface.lib")


def measure(case, lock, root, work, tech):
    from evidence import checks
    from flow import run as launch
    from paths import paths, summarize
    from technology import STA

    start = time.monotonic()
    out = root / case
    out.mkdir()
    continuous = case == "continuous"
    old = lzma.open("c5.v.xz", "rt").read()
    kind, ports = declarations(engine_top(old))
    source, area = (old, None) if continuous else map_block(lock["cases"][case], out / "engine", work, tech)
    engine = engine_top(source)
    new_kind, interface = declarations(engine)
    tensor = lzma.open("tensor.v.xz", "rt").read()
    require(interface == ports and tensor.count(kind + " ") == 1, "Changed engine pins")
    tensor = tensor.replace(kind + " ", new_kind + " ")
    slots, info = slot_map(engine)
    write(out / "slots.json", info)
    net = work / "netlist.v"
    with net.open("xb") as f:
        with lzma.open("fixed.v.xz", "rb") as src:
            shutil.copyfileobj(src, f)
        f.write(source.encode())
        f.write(tensor.encode())
        f.write(Path("cut.v").read_bytes())
    tcl = out / "screen.tcl"
    tcl.write_text(timing_script(Path("timing.tcl").read_text(), out, slots, continuous))
    prepared = time.monotonic()
    launch([STA, "-no_init", "-exit", tcl], out / "sta.log", dict(os.environ, TOP=TOP))
    log = (out / "sta.log").read_text()
    io = [int(x) for x in re.search(r"IO_BITS (\d+) (\d+)", log).groups()]
    counts = [int(x) for x in re.search(r"CENSUS (\d+) (\d+) (\d+) (\d+) (\d+)", log).groups()]
    require(io == [lock["io"][s] for s in ("input", "output")] and not re.search("^Error", log, re.M),
            "Review I/O or STA diagnostics")
    for role, (_, count, bits) in RAM.items():
        require(f"MACRO {role} {count} {count*bits}" in log, role + " pins")
    require(counts[1:4] == [6144, 6144, lock["fp4_stage0_bits"]] and counts[4] > counts[3] and
            (continuous or counts[0] == area["flops"]), "Check slot, engine and dots pin census")
    results = {}
    for p in sorted(out.glob("*.rpt")):
        if p.stem in ("violations", "stress", "check_setup"):
            continue
        r = next(paths(p), None)
        if r is None:
            require("No paths found" in p.read_text(), "Missing report " + p.name)
            results[p.stem] = None
            continue
        results[p.stem] = dict(start=r["start"], end=r["end"], slack_ps=r["slack"],
                               data_ps=r["rows"][-1]["arrival"], segments=summarize(r, period=2000)["segments"],
                               first_driver=next((row for row in r["rows"] if row["cap"] is not None), None))
    ref = comparison(out / "calibration.rpt", Path("from_smem_max.rpt")) if continuous else None
    required = ("max", "min", "reg_max", "reg_min", "from_smem_max", "to_smem_max", "from_tmem_max",
                "to_tmem_max", "smem_slots", "bit_slots", "slots_fp4", "slots_dots", "engine_fp4",
                "engine_dots", "all_fp4")
    bypass = case != "c11"
    leaves = info["combinational_leaves"]
    qualified = (all(results.get(n) for n in required) and (not continuous or ref["match"]) and
                 all(n in results and bool(results[n]) == bypass for n in ("smem_fp4", "bit_fp4", "smem_dots")) and
                 (leaves == {"fp4_beat": 2048} if bypass else not leaves))
    write(out / "summary.json", dict(family_qualified=qualified, calibration=ref,
          timing_model="ideal wires and clock, scalar memory interface", graph_sha256=digest(net),
          engine=area, io_bits=io, engine_flops=counts[0], slot_flops=counts[1], fp4_data_pins=counts[3],
          dot_data_pins=counts[4], paths=results, combinational_leaves=leaves,
          electrical=checks(out / "violations.rpt"), stress=checks(out / "stress.rpt"),
          setup_checks=(out / "check_setup.rpt").read_text().splitlines(),
          preparation_s=prepared-start, sta_s=time.monotonic()-prepared))
    print(case, "qualified", qualified, "leaves", leaves,
          {k: results[k] and results[k]["slack_ps"] for k in ("smem_fp4", "smem_slots", "slots_fp4", "all_fp4")},
          flush=True)
    net.unlink()
    return qualified


def run():
    from technology import audit, same_technology

    lock = read(Path("link.json"))
    for name, h in lock["inputs"].items():
        require(digest(Path(name)) == h, name)
    root, work = Path("reports"), Path("work")
    root.mkdir()
    work.mkdir()
    for name in ("link.json", "interface.lib", "from_smem_max.rpt", "cut.v"):
        shutil.copyfile(name, root / name)
    tech = audit(root, work)
    require(same_technology(tech, read(Path("technology.json"))), "Tool or library drift")
    status = {}
    for case in ("continuous", "c10", "c11"):
        status[case] = measure(case, lock, root, work, tech)
        write(root / "families.json", status)
    if not all(status.values()):
        print("Unqualified calibration or cut. Inspect the path reports before ranking.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    s = sub.add_parser("stage")
    s.add_argument("archive", type=Path)
    s.add_argument("artifacts", type=Path)
    s.add_argument("dest", type=Path)
    choice = s.add_mutually_exclusive_group(required=True)
    choice.add_argument("--revision")
    choice.add_argument("--worktree", action="store_true")
    sub.add_parser("run")
    args = parser.parse_args()
    if args.action == "stage":
        stage(args)
    else:
        run()
