"""Replay a C5 Native memory path and screen paired production control maps at 2 ns."""
import argparse
from collections import defaultdict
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
from router_link import CELL, PIN, declarations, gate

C9 = "44de0b43db2f896715d4d2a94e27761f8196eacc"
RTL = "rtl/openbpu4/baseline/"
PREFIX = "$openbpu4_cluster_top.gen_core[0].core"
ASYNC = "u_async_subsystem_top"
L1D = "u_l1d_cache"
BANKS = [f"{L1D}.gen_way[{w}].ram" for w in range(4)]
BLOCKS = ("tc_commit_tracker", "barrier_unit", "cmd_router")
TOP = "tracker_cut"
C5 = {
    "cross.v.gz": "72df537f7c7425b21e63cd9984c93f574dcda4730d70e4d9a6246438dbb90389",
    "reports/to_l1d_max.rpt": "df05c019fdf618d01189291542d208f5efd425af81723566222df7050ae03b71",
    "reports/interface.lib": "e3aa3bf945dfa766c62ae962e73cf62a7cbc48ce16a551bb45c1b84388d1976b",
    "reports/technology.json": "76cc1e13a10f71f56b6c8bef1f482b12bdde0988156124b46ec0e3a4e275d94a",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def extract(src):
    """Only keep the selected hart, its asynchronous glue, control and cache modules."""
    names = {"core", ASYNC, L1D, *BANKS, *(ASYNC + ".u_" + b for b in BLOCKS)}
    chosen = {}
    with gzip.open(src, "rb") as stream:
        tail = b""
        while chunk := stream.read(4 << 20):
            blocks = (tail + chunk).split(b"\nendmodule\n")
            tail = blocks.pop()
            for block in blocks:
                m = re.search(rb"^module (\S+) ", block[:1024], re.M)
                if m and PREFIX.encode() in m[1]:
                    name = m[1].decode().split(PREFIX)[1].lstrip(".") or "core"
                    if name in names:
                        require(name not in chosen, "Repeated module " + name)
                        chosen[name] = block.strip().decode() + "\nendmodule\n"
    require(chosen.keys() == names, names - chosen.keys())
    return chosen


def wrapper(parts):
    """Reproduce direct port bindings, the async gates and the fence owner with side loads."""
    signals, body, types, ports = defaultdict(list), [], {}, {}
    aliases = {"l1d_fence_done_i": "l1d_fence_done",
               "l1d_fence_req_ready": "cache_fence_req_ready",
               "memory_idle_o": "memory_idle", "cta_close_ack_o": "cta_close_ack"}

    def pin(name, direction, width=""):
        signals[name].append((direction, width))
        return name

    def instance(kind, inst, wires):
        args = ",\n    ".join(f".{k}({v})" for k, v in wires)
        body.append(f"  {kind} {inst} (\n    {args}\n  );\n")

    for name in [*(ASYNC + ".u_" + b for b in BLOCKS), L1D]:
        kind, table = declarations(parts[name])
        parent, _, inst = name.rpartition(".")
        types[inst], ports[inst] = kind, table
        connections = parts[parent or "core"].split(f" {inst} (\n")
        require(len(connections) == 2, inst)
        links = dict(PIN.findall(connections[1].split("\n  );", 1)[0]))
        require(table.keys() == links.keys(), inst + " connections")
        wires = []
        for port, (direction, width) in table.items():
            net = aliases.get(links[port], links[port])
            if net == "rsp_ready":
                net = "8'b11111111"
            elif net == "req_valid":
                pin("offers", "input", "[3:0] ")
                net = "{4'b0000, offers}"
            elif net == "req":
                require(width == "[1183:0] ", "Review custom request width")
                pin("payload", "input", "[147:0] ")
                net = "{" + ", ".join(["payload"] * 8) + "}"
            elif "'" not in net:
                require(re.fullmatch(r"\w+", net), net)
                pin(net, direction, width)
            wires.append((port, net))
        instance(kind, inst, wires)

    # Keep every parent combinational receiver on the local links. Only the
    # four fence-owner registers and associated control are needed in core.
    core_cells = {*range(156, 171), *range(179, 195), *range(202, 206)}
    for parent in (ASYNC, "core"):
        count = 0
        for cell, inst, block in CELL.findall(parts[parent]):
            if parent == "core" and (not inst.strip("_").isdigit() or
                                      int(inst.strip("_")) not in core_cells):
                continue
            count += 1
            wires = []
            for port, raw in PIN.findall(block):
                sig = aliases.get(raw, raw)
                direction = "output" if port in ("Y", "QN") else "input"
                if parent == ASYNC and sig.startswith("_") and sig != "_000_":
                    sig = "async" + sig
                bit = re.fullmatch(r"(\w+)\[(\d+)\]", sig)
                if bit and bit[1] in signals:
                    require(direction == "input" and signals[bit[1]][0][1], raw)
                    pin(bit[1], direction, signals[bit[1]][0][1])
                else:
                    if bit:
                        sig = f"side_{bit[1]}_{bit[2]}"
                    pin(sig, direction)
                wires.append((port, sig))
            instance(cell, ("async" if parent == ASYNC else "") + inst, wires)
        require(count == (224 if parent == ASYNC else len(core_cells)), parent + " cells")

    decls, external, io = [], [], {"input": -1, "output": 0}
    for sig, uses in signals.items():
        widths = {w for _, w in uses}
        drivers = sum(d == "output" for d, _ in uses)
        require(len(widths) == 1 and drivers <= 1, f"Inconsistent net {sig} {uses}")
        role = "input" if not drivers else "output" if len(uses) == 1 else "wire"
        width = uses[0][1]
        if role != "wire":
            external.append(sig)
            io[role] += int(width.split(":")[0][1:]) + 1 if width else 1
        decls.append(f"  {role} {width}{sig};\n")
    for name in ("commit_slot_count", "bar_can_arrive", "bar_router_rsp", "commit_req",
                 "l1d_fence_req_valid", "cache_fence_req_valid", "_077_", "_000_"):
        require(name in signals and name not in external, "Exposed link " + name)
    require(len(signals["_077_"]) == 5 and len(signals["l1d_fence_req_valid"]) == 4,
            "Fence side loads changed")
    text = f"module {TOP} (\n  " + ",\n  ".join(external) + "\n);\n"
    return text + "".join(decls + body) + "endmodule\n", dict(types=types, ports=ports, io=io)


def stage(args):
    here = Path(__file__).resolve().parent
    repo = here.parents[3]

    def git(*opts):
        return subprocess.check_output(["git", *opts], cwd=repo)

    rev = git("rev-parse", "--verify", "--end-of-options",
              (args.revision or "HEAD") + "^{commit}").decode().strip()
    git("merge-base", "--is-ancestor", C9, rev)
    tools = args.archive / "tools-t4"
    manifest = tools / "SHA256SUMS"
    require(digest(manifest) == SEALS["tools-t4"], "Changed T4 helpers")
    for path, h in C5.items():
        require(digest(args.artifacts / path) == h, path)
    dest = args.dest.resolve()
    dest.mkdir(parents=True)
    for line in manifest.read_text().splitlines():
        h, name = line.split(maxsplit=1)
        require(digest(tools / name) == h, name)
        shutil.copyfile(tools / name, dest / name)
    for name in ("module_screen.py", "router_link.py", "tracker_screen.py"):
        shutil.copyfile(here / name, dest / name)
    for path in C5:
        if path.startswith("reports/"):
            shutil.copyfile(args.artifacts / path, dest / Path(path).name)
    parts = extract(args.artifacts / "cross.v.gz")
    cut, meta = wrapper(parts)
    (dest / "cut.v").write_text(cut)
    for name in [*(ASYNC + ".u_" + b for b in BLOCKS), L1D, *BANKS]:
        (dest / (name + ".v.xz")).write_bytes(lzma.compress(parts[name].encode(), preset=3))
    cases = {}
    for case, sha in (("c9", C9), ("c10", rev)):
        folder = dest / "design" / case
        folder.mkdir(parents=True)
        live = case == "c10" and args.worktree
        for name in ["openbpu4_pkg.sv", *("openbpu4_" + b + ".sv" for b in BLOCKS)]:
            data = (repo / RTL / name).read_bytes() if live else git("cat-file", "blob", sha + ":" + RTL + name)
            (folder / name).write_bytes(data)
        require((folder / "openbpu4_pkg.sv").read_bytes() ==
                (dest / "design/c9/openbpu4_pkg.sv").read_bytes(), "Review package changes")
        cases[case] = {}
        for block in BLOCKS:
            top = "openbpu4_" + block
            src = top + ".sv"
            params = {}
            if block == "barrier_unit":
                params["ENABLE_IDX"] = 0
            if block == "cmd_router":
                params.update(ENABLE_VEC=1, ENABLE_DIRECT=1, ENABLE_K32=1, ENABLE_IDX=0,
                              ENABLE_FOLD=0, COMPACT_STATUS=1)
                if re.search(r"\bparameter\s+bit\s+ATTENTION_ONLY\b", (folder / src).read_text()):
                    params["ATTENTION_ONLY"] = 1
            cases[case][block] = dict(top=top, git_sha=sha, worktree=live, parameters=params,
                                      sources=[case + "/openbpu4_pkg.sv", case + "/" + src],
                                      defines=["SYNTHESIS"], include_dirs=[], rtl_sha256=digest(folder / src))
            print(case, block, sha[:8], digest(folder / src), params)
    lock = dict(arm="native", mode="fast", period_ps=2000, source_c5=C5,
                tool_manifest=SEALS["tools-t4"], routers=list(cases), cases=cases, cut=meta,
                inputs={str(p.relative_to(dest)): digest(p) for p in sorted(dest.rglob("*")) if p.is_file()})
    write(dest / "link.json", lock)


def map_block(release, out, work, tech):
    from cross import repair
    from flow import area_ledger, mapping
    from loads import build
    from partition import yosys

    out.mkdir(parents=True)
    write(out / "release.json", release)
    start = time.monotonic()
    yosys(out / "map", mapping(release).replace("reports/", f"{out}/").splitlines())
    mapped = time.monotonic()
    net = work / "netlist.v"
    top = release["top"]
    logic = area_ledger(read(out / "area.json"), tech, top)
    require(not any(c.startswith(("FAx", "HAx")) for c in logic["cell_counts"]),
            "Review SIMPLE output pin warnings before using these cells")
    logic.update(top=top, git_sha=release["git_sha"], netlist_sha256=digest(net))
    write(out / "logic.json", logic)
    with net.open("rb") as f, gzip.open(out / "netlist.v.gz", "wb", compresslevel=1) as raw:
        shutil.copyfileobj(f, raw)
    net.unlink()
    local = build(out, out / "local8", work, tech)
    net.unlink()
    before = out / "local8/netlist.v.gz"
    cross = repair(before, work, out, tech, local)
    before.unlink()
    (out / "local8/timing.tcl").unlink()
    Path("cross.v.gz").rename(out / "cross.v.gz")
    require(cross["collapsed_sha256"] == local["netlist_sha256"] and
            cross["netlist_sha256"] == digest(net), "Changed repaired graph")
    source = net.read_text()
    net.unlink()
    stats = dict(raw_um2=logic["area_um2"], area_um2=cross["logic_um2"], flops=logic["flops"],
                 local_buffers=local["buffers"], receiver_buffers=cross["buffers"],
                 map_s=mapped-start, repair_s=time.monotonic()-mapped)
    print(out, stats, flush=True)
    return source, stats


def script(template, out, fence, continuous):
    require(template.count("-period 5000") == 1, "Clock recipe changed")
    prefix, sep, rest = template.replace("-period 5000", "-period 2000").partition("    source reports/banks.tcl")
    tail = rest.split("report_clock_min_period\n", 1)
    require(sep and len(tail) == 2, "Check memory queries")
    banks = " ".join("{" + b.replace(".gen_way", "/gen_way") + "/g_l1d.u_mem}" for b in BANKS)
    # Keep max/min, setup diagnostics, library limits and stress checks.
    body = """
    set ends {}
    set starts {}
    foreach name [list BANK_NAMES] {
        set pin [get_pins $name/clk]
        if {[llength $pin] != 1} {error "Bad clock pin $name"}
        lappend starts {*}$pin
        lappend ends {*}[get_pins $name/*]
    }
    puts "MACRO l1d [llength $starts] [llength $ends]"
    foreach mode {min max} {
        report_checks -from $starts -path_delay $mode -fields {slew cap fanout input_pin} -digits 4 > reports/from_l1d_$mode.rpt
        report_checks -to $ends -path_delay $mode -fields {slew cap fanout input_pin} -digits 4 > reports/to_l1d_$mode.rpt
    }
}
proc sample {name args} {
    report_checks -path_delay max -fields {slew cap fanout input_pin} -digits 4 {*}$args > reports/$name.rpt
}
proc one_pin {name} {
    set pin [get_pins $name]
    if {[llength $pin] != 1} {error "Missing pin $name"}
    return $pin
}
set fence [one_pin FENCE_PIN]
foreach block {tc_commit_tracker barrier_unit cmd_router} {
    set launch($block) {}
    set data($block) {}
}
foreach group {clock_pins data_pins} {
    if {$group eq "clock_pins"} {set pins [all_registers -clock_pins]} else {set pins [all_registers -data_pins]}
    foreach pin $pins {
        if {[regexp {^u_(tc_commit_tracker|barrier_unit|cmd_router)/} [get_full_name $pin] unused block]} {
            if {$group eq "clock_pins"} {lappend launch($block) $pin} else {lappend data($block) $pin}
        }
    }
}
foreach block {tc_commit_tracker barrier_unit cmd_router} {
    puts "REGS $block [llength $launch($block)] [llength $data($block)]"
    sample $block -from $launch($block)
    sample $block-l1d -from $launch($block) -through $fence -to $ends
    foreach other {tc_commit_tracker barrier_unit cmd_router} {
        sample $block-$other -from $launch($block) -to $data($other)
    }
}
sample tracker_all_l1d -from $launch(tc_commit_tracker) -to $ends
sample all_fence -through $fence -to $ends
""".replace("BANK_NAMES", banks).replace("FENCE_PIN", fence)
    if continuous:
        body += """
sample calibration -from [one_pin u_tc_commit_tracker/_7844_/CLK] \
    -through [one_pin u_tc_commit_tracker/_7182_/Y] -through [one_pin u_barrier_unit/_13298_/Y] \
    -through $fence -to [one_pin {u_l1d_cache/gen_way[1].ram/g_l1d.u_mem/addr[4]}]
"""
    text = prefix + body + "report_clock_min_period\n" + tail[1]
    return text.replace("reports/", f"{out}/").replace(f"{out}/interface.lib", "reports/interface.lib")


def comparison(received, reference):
    """Require the same data path, transitions, loads and timing at the changed period."""
    from paths import paths
    got = next(paths(received), None)
    ref = next(paths(reference))
    if not got:
        return dict(match=False, reason="No calibration path")
    errors = []
    for i, (a, b) in enumerate(zip(ref["rows"], got["rows"])):
        name = a["name"].removeprefix("gen_core[0].core/").removeprefix(ASYNC + "/")
        if name != b["name"] or any(a[k] != b[k] for k in ("cell", "pin", "edge", "fanout")):
            errors.append(dict(row=i, expected=a, observed=b))
            continue
        for key in ("cap", "slew", "arrival", "delay"):
            if a[key] != b[key] and (a[key] is None or b[key] is None or abs(a[key]-b[key]) > .001):
                errors.append(dict(row=i, field=key, expected=a[key], observed=b[key]))
    gap = got["slack"] - (ref["slack"] - 3000)
    return dict(match=not errors and len(ref["rows"]) == len(got["rows"]) and abs(gap) < .001,
                reference_points=len(ref["rows"]), received_points=len(got["rows"]),
                slack_residual_ps=gap, mismatches=errors)


def measure(case, lock, root, work, tech):
    from evidence import checks
    from flow import run as launch
    from paths import paths, summarize
    from technology import STA

    out = root / case
    out.mkdir()
    continuous = case == "continuous"
    design = Path("cut.v").read_text()
    net = work / "netlist.v"
    ledger = {}
    start = time.monotonic()
    sources = []
    for block in BLOCKS:
        inst = "u_" + block
        if continuous:
            source = lzma.open(ASYNC + "." + inst + ".v.xz", "rt").read()
        else:
            source, ledger[block] = map_block(lock["cases"][case][block], out / block, work, tech)
        kind, ports = declarations(source)
        expected = lock["cut"]["types"][inst]
        require(design.count(expected + " ") == 1 and
                {k: list(v) for k, v in ports.items()} == lock["cut"]["ports"][inst],
                "Changed interface " + block)
        design = design.replace(expected + " ", kind + " ")
        sources.append(source)
    fence = "u_cmd_router/" + gate(sources[-1], "l1d_fence_req_valid")
    with net.open("xb") as f:
        for source in sources:
            f.write(source.encode())
        for name in (L1D, *BANKS):
            with lzma.open(name + ".v.xz", "rb") as src:
                shutil.copyfileobj(src, f)
        f.write(design.encode())
    (out / "cut.v").write_text(design)
    tcl = out / "screen.tcl"
    tcl.write_text(script(Path("timing.tcl").read_text(), out, fence, continuous))
    prepared = time.monotonic()
    launch([STA, "-no_init", "-exit", tcl], out / "sta.log", dict(os.environ, TOP=TOP))
    log = (out / "sta.log").read_text()
    bits = [int(x) for x in re.search(r"IO_BITS (\d+) (\d+)", log).groups()]
    regs = {b: [int(n), int(m)] for b, n, m in re.findall(r"REGS (\w+) (\d+) (\d+)", log)}
    require(not re.search("^Error", log, re.M) and "MACRO l1d 4 4388" in log and
            bits == [lock["cut"]["io"][k] for k in ("input", "output")] and
            all(min(regs[b]) > 0 for b in BLOCKS), "Check linked clocks, ports and SRAM coverage")
    if not continuous:
        require(all(regs[b][0] == ledger[b]["flops"] for b in BLOCKS), "Mapped register coverage")
    result = {}
    for p in sorted(out.glob("*.rpt")):
        if p.stem in ("violations", "stress", "check_setup"):
            continue
        r = next(paths(p), None)
        result[p.stem] = None if not r else dict(start=r["start"], end=r["end"], slack_ps=r["slack"],
            arrival_ps=r["rows"][-1]["arrival"], segments=summarize(r, period=2000)["segments"])
    required = ["max", "min", "reg_max", "reg_min", "from_l1d_max", "to_l1d_max", "all_fence",
                "tc_commit_tracker-barrier_unit", "cmd_router-l1d", "tc_commit_tracker-l1d"]
    cal = comparison(out / "calibration.rpt", Path("to_l1d_max.rpt")) if continuous else None
    ok = all(result.get(name) for name in required) and (not continuous or cal["match"])
    data = dict(family_qualified=ok, calibration=cal, paths=result, mappings=ledger,
                graph_sha256=digest(net), fence_driver=fence, io_bits=bits, register_pins=regs,
                preparation_s=prepared-start, sta_s=time.monotonic()-prepared,
                total_mapped_control_um2=sum(b["area_um2"] for b in ledger.values()) if ledger else None,
                electrical=checks(out / "violations.rpt"), stress=checks(out / "stress.rpt"),
                setup_checks=(out / "check_setup.rpt").read_text().splitlines())
    write(out / "summary.json", data)
    print(case, "qualified", ok, "tracker-l1d", result.get("tc_commit_tracker-l1d"),
          "control area", data["total_mapped_control_um2"], flush=True)
    net.unlink()
    return ok


def run():
    from technology import audit, same_technology

    lock = read(Path("link.json"))
    for name, expected in lock["inputs"].items():
        require(digest(Path(name)) == expected, name)
    root, work = Path("reports"), Path("work")
    root.mkdir()
    work.mkdir()
    for name in ("interface.lib", "link.json", "to_l1d_max.rpt"):
        shutil.copyfile(name, root / name)
    tech = audit(root, work)
    require(same_technology(tech, read(Path("technology.json"))), "Tool or technology drift")
    status = {}
    for case in ("continuous", "c9", "c10"):
        status[case] = measure(case, lock, root, work, tech)
        write(root / "families.json", status)
    if not all(status.values()):
        print("Unqualified calibration or path. Inspect reports before ranking.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    s = sub.add_parser("stage")
    s.add_argument("archive", type=Path, help="T4 timing closure archive")
    s.add_argument("artifacts", type=Path, help="Unmodified C5 Native 1214b artifacts directory")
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
