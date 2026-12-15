"""Replace only the Native SIMT request boundary with a matched mapped Router load."""
import json
import os
from pathlib import Path
import re
import shutil
import time

from router_link import declarations
from module_screen import TOP, write


def include(dest, config, design, src):
    if config["block"] != "simt" or config["arm"] != "native":
        raise ValueError("This cut omits Folded idx_present loads and is Native only")
    peer = json.loads((src / "screen.json").read_text())
    if peer["arm"] != "native" or peer["block"] != "router" or config["mode"] != peer["mode"]:
        raise ValueError("Use a matched Native Router")
    router = json.loads((src / "release.json").read_text())
    for name, h in design["sha256"].items():
        if name.endswith(("_pkg.sv", "openbpu4_cmd_router.sv")) and h != router["sha256"][name]:
            raise ValueError(f"Stale receiver source {name}")
    path = dest / "peer"
    path.mkdir()
    for name in ("area.json", "logic.json", "release.json", "netlist.v.gz", "cross.json"):
        shutil.copyfile(src / name, path / name)
    for file in (Path(__file__), Path(__file__).with_name("router_link.py")):
        shutil.copyfile(file, dest / file.name)


def top(src, expected):
    with src.open("rb") as f:
        for line in f:
            if line.startswith(b"module " + expected.encode() + b"("):
                module, ports = declarations((line + f.read(65536)).decode())
                if module == expected:
                    return ports
    raise ValueError(f"Missing {expected}")


def join(simt, router):
    extern = {}
    blocks = []
    for name, ports in (("simt", simt), ("router", router)):
        direction = "output" if name == "simt" else "input"
        if ports["req"] != (direction, "[1183:0] "):
            raise ValueError("Expected 8 x 148-bit broadcast")
        pins = []
        for pin, decl in ports.items():
            sig = pin if pin in ("clk", "req") else name + "_" + pin
            if pin != "req":
                extern[sig] = decl
            pins.append(f".{pin}({sig})")
        blocks.append(f"  {TOP[name]} {name} (" + ", ".join(pins) + ");")
    pre = "module request_cut(" + ", ".join(extern) + ");\n"
    for sig, (direction, width) in extern.items():
        pre += f"  {direction} {width}{sig};\n"
    return pre + "  wire [1183:0] req;\n" + "\n".join(blocks) + "\nendmodule\n"


def run(reports, work, tech):
    from evidence import checks, timing
    from flow import run as launch
    from loads import build
    from technology import STA, digest

    now = time.monotonic()
    out = reports / "request"
    out.mkdir()
    net = work / "netlist.v"
    simt = work / "simt.v"
    net.rename(simt)
    peer = Path("peer")
    known = json.loads((peer / "cross.json").read_text())
    buf = build(peer, out / "rebuilt", work, tech)
    if known["buffers"] or buf["netlist_sha256"] != known["netlist_sha256"]:
        raise ValueError("Repaired Router graph mismatch")
    (out / "rebuilt/netlist.v.gz").unlink()
    (out / "rebuilt/timing.tcl").unlink()
    wrapper = join(top(simt, TOP["simt"]), top(net, TOP["router"]))
    (out / "wrapper.v").write_text(wrapper)
    # Restrict diagnostics to actual mapped receiver pins on one broadcast bit.
    port = re.compile(r"^  \w+_ASAP7_75t_R (\w+) \(\n((?:    \.\w+\(.*\),?\n)+)  \);", re.M)
    pins = [f"router/{inst}/{pin}" for inst, block in port.findall(net.read_text())
            for pin in re.findall(r"\.(\w+)\(req\[1034\]\)", block)]
    if not pins:
        raise ValueError("Missing req[1034] load")
    base = Path("timing.tcl").read_text().split("check_setup -verbose")[0]
    if base.count("-period 5000") != 1:
        raise ValueError("Review constraint template")
    base = base.replace("-period 5000", "-period 2000")
    base = base.replace("read_verilog work/netlist.v", "read_verilog work/simt.v\nread_verilog work/netlist.v\n"
                        f"read_verilog {out}/wrapper.v")
    args = "-digits 4 -fields {slew cap fanout input_pin}"
    script = base + f"check_setup -verbose > {out}/check_setup.rpt\n"
    script += f"report_checks {args} -path_delay max > {out}/max.rpt\n"
    script += f"report_checks {args} -path_delay min > {out}/min.rpt\n"
    script += f"report_checks {args} -path_delay max -through [get_pins {{{' '.join(pins)}}}] > {out}/req.rpt\n"
    script += f"report_check_types -max_slew -max_capacitance -max_fanout -violators -digits 4 > {out}/violations.rpt\n"
    tcl = out / "request.tcl"
    tcl.write_text(script)
    launch([STA, "-no_init", "-exit", tcl], out / "sta.log", dict(os.environ, TOP="request_cut"))
    if "Error " in (out / "sta.log").read_text():
        raise ValueError("Link failure")
    summary = dict(elapsed_s=time.monotonic()-now, receiver_sha256=digest(net), simt_sha256=digest(simt),
                   electrical=checks(out / "violations.rpt"),
                   paths={name: timing(out / (name + ".rpt")) for name in ("max", "min", "req")})
    write(out / "summary.json", summary)
    print("Request link", summary, flush=True)
