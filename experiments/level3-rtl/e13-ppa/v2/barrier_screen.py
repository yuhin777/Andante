"""Pair C5 and compact-status Router/Barrier maps through gated SIMT response capture."""
import argparse
import gzip
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

from module_screen import SEALS, digest, write

BASE = "875cd226061b32fb6118d444865cdb4cd32566c7"
RTL = "rtl/openbpu4/baseline/"
TOP = "ob4_barrier_screen"
COMMON = ("openbpu4_pkg.sv", "openbpu4_barrier_unit.sv")
ROUTER = "openbpu4_cmd_router.sv"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def stage(args):
    here = Path(__file__).resolve().parent
    repo = here.parents[3]

    def git(*opts):
        return subprocess.check_output(["git", *opts], cwd=repo)

    def rtl(name, rev):
        if args.worktree and rev != BASE:
            return (repo / RTL / name).read_bytes()
        return git("cat-file", "blob", rev + ":" + RTL + name)

    revision = git("rev-parse", "--verify", "--end-of-options",
                   (args.revision or "HEAD") + "^{commit}").decode().strip()
    git("merge-base", "--is-ancestor", BASE, revision)
    tools = args.archive / "tools-t4"
    manifest = tools / "SHA256SUMS"
    require(digest(manifest) == SEALS["tools-t4"], "Different timing helper manifest")
    dest = args.dest.resolve()
    dest.mkdir(parents=True)
    for row in manifest.read_text().splitlines():
        h, name = row.split(maxsplit=1)
        require(digest(tools / name) == h, name)
        shutil.copyfile(tools / name, dest / name)
    for name in ("module_screen.py", "barrier_screen.py"):
        shutil.copyfile(here / name, dest / name)
    design = dest / "design"
    design.mkdir()
    for name in COMMON:
        raw = rtl(name, BASE)
        require(rtl(name, revision) == raw, f"Review changed {name}")
        (design / name).write_bytes(raw)
    shutil.copyfile(here / "barrier_screen.sv", design / "barrier_screen.sv")
    variants = {}
    for case, rev, width in (("c5", BASE, 32), ("c8", revision, 2)):
        raw = rtl(ROUTER, rev)
        require((b"COMPACT_STATUS" in raw) == (width == 2), "Check Router profile")
        folder = design / case
        folder.mkdir()
        (folder / ROUTER).write_bytes(raw)
        sources = [*COMMON, case + "/" + ROUTER, "barrier_screen.sv"]
        variants[case] = dict(top=TOP, git_sha=rev, status_width=width, sources=sources,
                              sha256={s: digest(design / s) for s in sources},
                              parameters={"ENABLE_FOLD": int(args.arm == "andante")},
                              defines=["SYNTHESIS"] + (["OB4_COMPACT"] if width == 2 else []),
                              include_dirs=[], worktree=bool(case == "c8" and args.worktree))
    config = dict(arm=args.arm, block="barrier_capture", mode="fast",
                  tool_manifest=SEALS["tools-t4"], variants=variants,
                  inputs={str(p.relative_to(dest)): digest(p)
                          for p in sorted(dest.rglob("*")) if p.is_file()})
    write(dest / "screen.json", config)
    for case, data in variants.items():
        print(case, data["git_sha"], data["sha256"][case + "/" + ROUTER], data["status_width"])


def markers(net):
    """Locate actual standard-cell output pins on the Barrier response bus."""
    cells = re.compile(r"^  \w+_ASAP7_75t_R (\w+) \(\n((?:    \.\w+\(.*\),?\n)+)  \);", re.M)
    pins = {}
    for inst, body in cells.findall(net):
        for bit in re.findall(r"\.Y\(bar_router_rsp\[(\d+)\]\)", body):
            i = int(bit)
            if i < 33:
                name = "low" if i == 0 else "park" if i == 32 else "high"
                pins.setdefault(name, []).append(f"u_barrier/{inst}/Y")
    return pins


def timing_script(template, pins, out):
    require(template.count("-period 5000") == 1, "Changed clock template")
    base, mark, tail = template.replace("-period 5000", "-period 2000").partition(
        "# Report a separate uniform stress")
    require(mark, "Changed electrical ordering")
    body = """
set launches {}
set captures {}
foreach pin [all_registers -clock_pins] {
    if {[string match u_router/* [get_full_name $pin]]} {lappend launches $pin}
}
foreach pin [all_registers -data_pins] {
    if {[string match u_capture/* [get_full_name $pin]]} {lappend captures $pin}
}
puts "BARRIER_BITS [llength $launches] [llength $captures]"
proc sample {name args} {
    report_checks -path_delay max -fields {slew cap fanout input_pin} -digits 4 {*}$args > reports/$name.rpt
}
if {[llength $launches] && [llength $captures]} {
    sample capture -to $captures
    sample router_capture -from $launches -to $captures
    report_checks -path_delay min -fields {slew cap fanout input_pin} -digits 4 -to $captures > reports/capture_min.rpt
"""
    for key, group in sorted(pins.items()):
        names = " ".join(group)
        body += f"""
    set mark [get_pins {{{names}}}]
    if {{[llength $mark] == {len(group)}}} {{
        sample {key} -from $launches -through $mark -to $captures
    }}
"""
    return (base + body + "}\n" + mark + tail).replace("reports/", f"{out}/")


def measure(arm, release, out, work, tech):
    from cross import repair
    from evidence import checks, timing
    from flow import area_ledger, mapping, run as launch
    from loads import build
    from partition import yosys
    from paths import paths
    from technology import STA

    out.mkdir()
    write(out / "release.json", release)
    script = mapping(release).replace("reports/", f"{out}/")
    begin = time.monotonic()
    yosys(out / "map", script.splitlines())
    mapped = time.monotonic()
    net = work / "netlist.v"
    stats = json.loads((out / "area.json").read_text())
    logic = area_ledger(stats, tech, TOP)
    logic.update(top=TOP, git_sha=release["git_sha"], netlist_sha256=digest(net),
                 period_ps=2000, wire_model="ideal", clock_tree="ideal")
    write(out / "logic.json", logic)
    with net.open("rb") as src, gzip.open(out / "netlist.v.gz", "wb", compresslevel=1) as dst:
        shutil.copyfileobj(src, dst)
    net.unlink()
    local = build(out, out / "local8", work, tech)
    net.unlink()
    before = out / "local8/netlist.v.gz"
    cross = repair(before, work, out, tech, local)
    before.unlink()
    (out / "local8/timing.tcl").unlink()
    Path("cross.v.gz").rename(out / "cross.v.gz")
    pins = markers(net.read_text())
    write(out / "markers.json", pins)
    prepared = time.monotonic()
    tcl = out / "screen.tcl"
    tcl.write_text(timing_script(Path("timing.tcl").read_text(), pins, out))
    launch([STA, "-no_init", "-exit", tcl], out / "sta.log", dict(os.environ, TOP=TOP))
    log = (out / "sta.log").read_text()
    bits = [int(s) for s in re.search(r"IO_BITS (\d+) (\d+)", log).groups()]
    require("Error " not in log and sum(bits)+1 == stats["modules"]["\\" + TOP]["num_port_bits"],
            "Check STA connectivity")
    router, capture = map(int, re.search(r"BARRIER_BITS (\d+) (\d+)", log).groups())
    results = {}
    for p in sorted(out.glob("*.rpt")):
        if p.stem not in ("violations", "stress", "check_setup"):
            results[p.stem] = timing(p) if "slack (" in p.read_text() else None
    witness = {}
    for name, group in pins.items():
        if results.get(name):
            record = next(paths(out / (name + ".rpt")))
            witness[name] = [p for p in record["rows"] if p["name"] in group]
    expected = 8 * (7 + release["status_width"])
    qualified = bool(router and capture == expected and witness.get("high")
                     and all(results.get(k) for k in ("max", "min", "reg_max", "reg_min",
                                                      "capture", "capture_min", "router_capture",
                                                      "high", "low", "park")))
    summary = dict(top=TOP, arm=arm, mode="fast", io_bits=bits,
                   elapsed_s=dict(map=mapped-begin, prepare=prepared-mapped, sta=time.monotonic()-prepared),
                   area_um2=cross["logic_um2"], flops=logic["flops"], raw_area_um2=logic["area_um2"],
                   local_buffers=local["buffers"], receiver_buffers=cross["buffers"],
                   electrical=checks(out / "violations.rpt"), stress=checks(out / "stress.rpt"),
                   paths=results, markers=witness, capture_bits=capture, expected_capture_bits=expected,
                   family_qualified=qualified, setup_checks=(out / "check_setup.rpt").read_text().splitlines())
    write(out / "summary.json", summary)
    print(out, "qualified", qualified, "capture", capture, "high", results.get("high"),
          witness.get("high"), "max", results.get("max"), "area", summary["area_um2"], flush=True)
    net.unlink()
    return qualified


def run():
    from technology import audit

    config = json.loads(Path("screen.json").read_text())
    for name, h in config["inputs"].items():
        require(digest(Path(name)) == h, name)
    out, work = Path("reports"), Path("work")
    out.mkdir()
    work.mkdir()
    shutil.copyfile("screen.json", out / "screen.json")
    tech = audit(out, work)
    status = {}
    for name, release in config["variants"].items():
        status[name] = measure(config["arm"], release, out / name, work, tech)
    write(out / "families.json", status)
    if not all(status.values()):
        print("Unqualified path family. Inspect hierarchy, markers and capture reports before ranking.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    s = sub.add_parser("stage")
    s.add_argument("archive", type=Path)
    s.add_argument("dest", type=Path)
    s.add_argument("arm", choices=("native", "andante"))
    choice = s.add_mutually_exclusive_group(required=True)
    choice.add_argument("--revision")
    choice.add_argument("--worktree", action="store_true")
    sub.add_parser("run")
    args = p.parse_args()
    if args.action == "stage":
        stage(args)
    else:
        run()
