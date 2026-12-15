"""Relink a screened Router to the pinned mapped TE, preserving query and barrier pin loads."""
import argparse
import gzip
import hashlib
import json
import lzma
import os
from pathlib import Path
import re
import shutil
import time

from module_screen import SEALS, digest, write

PARENT = "$openbpu4_cluster_top.gen_core[0].core.u_async_subsystem_top"
GRAPHS = {
    "native": "1960aa4e93597d8d0b11de0f367b1b2e62d09fa5e66c8634780aecad8188e473",
    "andante": "0476004f2b925036b5ade4900bc815ae6e05fb8deefacf8a9ce0f7509f6eec7b",
}
ENGINE = ".u_tensor.engine"
ROUTER = ".u_cmd_router"
SUPPORT = ("", ".u_tensor", ".u_tensor.g_vector.vector", ".u_barrier_unit")
LINKS = {"win_qry_rg", "win_qry_col", "win_qry_is_ld16", "vec_cmd", "vec_hazard",
         "mma_live_rd_overlap", "mma_live_wr_overlap", "mma_cmd", "mma_cmd_ready",
         "mma_cmd_valid", "mma_any_live"}
PORT = re.compile(r"^  (input|output) (\[\d+:\d+\] )?(\w+);$", re.M)
CELL = re.compile(r"^  (\w+_ASAP7_75t_R) (\w+) \(\n((?:    \.\w+\(.*\),?\n)+)  \);", re.M)
SINK = re.compile(r"vec_cmd\[\d+\]|bar_router_req_valid")
PIN = re.compile(r"\.(\w+)\((.*)\)")


def parts(src):
    """Read selected complete modules without holding the whole graph."""
    raw = hashlib.sha256()
    with src.open("rb") as f:
        while chunk := f.read(1 << 20):
            raw.update(chunk)
    data, offset = b"", 0
    with gzip.open(src, "rb") as f:
        while chunk := f.read(1 << 22):
            data += chunk
            while True:
                pos = data.find(b"\nendmodule\n", offset)
                if pos < 0:
                    if len(data) > 64 << 20:
                        data = data[-4096:]
                    offset = max(0, len(data) - 11)
                    break
                mod, data, offset = data[:pos+11], data[pos+11:], 0
                h = re.search(rb"^module (\S+) ", mod[:1024], re.M)
                if h and PARENT.encode() in h[1]:
                    key = h[1].decode().split(PARENT)[1]
                    if key in (*SUPPORT, ENGINE, ROUTER) or key.startswith(ENGINE + "."):
                        yield key, mod.strip().decode() + "\n"
    yield "hash", raw.hexdigest()


def declarations(source):
    source = source[re.search("^module ", source, re.M).start():]
    kind = re.match(r"module ([^( ]+)", source)[1]
    ports = {name: (direction, width or "") for direction, width, name in PORT.findall(source)}
    names = source.split("(", 1)[1].split(");", 1)[0]
    if [s.strip() for s in names.split(",")] != list(ports):
        raise ValueError(f"Port order mismatch in {kind}")
    return kind, ports


def wrapper(modules):
    top, local, body = {}, {}, []
    for scope, path in (("router", ROUTER), ("engine", ENGINE)):
        module, ports = declarations(modules[path])
        pins = []
        for name, (direction, width) in ports.items():
            sig = "mma_any_live" if name == "mma_any_live_i" else name
            if sig in LINKS or sig == "bar_router_req_valid":
                local.setdefault(sig, []).append((direction, width))
            else:
                if sig not in ("clk", "rst_n"):
                    sig = scope + "_" + name
                top[sig] = (direction, width)
            pins.append(f".{name}({sig})")
        body.append(f"  {module} {scope} (\n    " + ",\n    ".join(pins) + "\n  );")
    for sig in LINKS:
        if sorted(local[sig]) != [("input", local[sig][0][1]), ("output", local[sig][0][1])]:
            raise ValueError(f"Unmatched connection {sig}")
    # Keep actual gate inputs outside the cone. Side inputs are independent
    # timed ports. Their far-side consumers are outside the observation window.
    sinks = []
    for name in SUPPORT:
        for cell, inst, block in CELL.findall(modules[name]):
            connections = PIN.findall(block)
            if not any(SINK.fullmatch(v) for _, v in connections):
                continue
            wires = []
            for pin, sig in connections:
                if not SINK.fullmatch(sig):
                    sig = f"end_{len(sinks)}_{pin}"
                    top[sig] = ("output" if pin == "Y" else "input", "")
                wires.append(f".{pin}({sig})")
            sinks.append((name, inst, cell, connections))
            body.append(f"  {cell} sink_{len(sinks)-1} (" + ", ".join(wires) + ");")
    if not any(any(v == "vec_cmd[82]" for _, v in row[3]) for row in sinks):
        raise ValueError("Missing Vector load")
    if sum(v == "bar_router_req_valid" for row in sinks for _, v in row[3]) != 5:
        raise ValueError("Review Barrier load")
    header = "module coupled(" + ", ".join(top) + ");\n"
    for sig, (direction, width) in top.items():
        header += f"  {direction} {width}{sig};\n"
    for sig, wires in local.items():
        header += f"  wire {wires[0][1]}{sig};\n"
    return header + "\n".join(body) + "\nendmodule\n", sinks


def gate(src, net):
    drivers = [inst for _, inst, block in CELL.findall(src) if f".Y({net})" in block]
    if len(drivers) != 1:
        raise ValueError(f"Expected one combinational driver of {net}")
    return drivers[0] + "/Y"


def pack(path, data):
    if path.suffix == ".xz":
        path.write_bytes(lzma.compress(data.encode(), preset=4))
    else:
        with gzip.open(path, "wb", compresslevel=3) as f:
            f.write(data.encode())


def stage(args):
    archive, target = args.archive, args.dest
    target.mkdir(parents=True)
    tools = archive / "tools-t4"
    if digest(tools / "SHA256SUMS") != SEALS["tools-t4"]:
        raise ValueError("Different tool bundle")
    for item in (tools / "SHA256SUMS").read_text().splitlines():
        expected, name = item.split(maxsplit=1)
        if digest(tools / name) != expected:
            raise ValueError(f"Changed {name}")
        shutil.copyfile(tools / name, target / name)
    for src in (Path(__file__), Path(__file__).with_name("module_screen.py")):
        shutil.copyfile(src, target / src.name)
    modules = dict(parts(archive / f"t4-{args.arm}-prepare-a/cross.v.gz"))
    if modules.pop("hash") != GRAPHS[args.arm]:
        raise ValueError("Unexpected T4 graph")
    common = "".join(s for key, s in modules.items() if key.startswith(ENGINE))
    suffix = "xz" if args.xz else "gz"
    pack(target / f"engine.v.{suffix}", common)
    template, sinks = wrapper(modules)
    write(target / "loads.json", sinks)
    (target / "wrapper.v").write_text(template)
    pack(target / f"continuous.v.{suffix}", modules[ROUTER])
    config = dict(arm=args.arm, compression=suffix, parent=GRAPHS[args.arm], routers={},
                  overlap="engine/" + gate(modules[ENGINE], "mma_live_wr_overlap"),
                  vec="engine/" + gate(modules[ENGINE], "vec_hazard"))
    for src in args.reports:
        folder = src.parent.parent.name
        if not re.fullmatch(r"[a-zA-Z0-9_-]+", folder) or folder in config["routers"]:
            raise ValueError("Use distinct run directories")
        data = json.loads((src / "screen.json").read_text())
        if data["block"] != "router" or data["arm"] != args.arm:
            raise ValueError("Router / arm mismatch")
        changes = set(data["changed_from_t4"])
        known = {"rtl/openbpu4/baseline/openbpu4_" + k + ext for k, ext in (
            ("cmd_router", ".sv"), ("int_lane", ".sv"), ("simt_core", ".sv"),
            ("core_top", ".sv"), ("cluster_top", ".sv"), ("u250_wrapper", ".sv"), ("xrt", ".v"))}
        if changes - known:
            raise ValueError(f"Review changed sources {changes - known}")
        dst = target / folder
        dst.mkdir()
        for name in ("area.json", "logic.json", "release.json", "netlist.v.gz", "cross.json"):
            shutil.copyfile(src / name, dst / name)
        config["routers"][folder] = data["changed_from_t4"]
    config["inputs"] = {str(p.relative_to(target)): digest(p) for p in sorted(target.rglob("*")) if p.is_file()}
    write(target / "link.json", config)
    print("Staged", len(sinks), "receiver gates", config["overlap"], config["vec"], flush=True)


def run():
    from flow import run as launch
    from loads import build
    from paths import paths
    from technology import STA, audit, digest as file_digest

    config = json.loads(Path("link.json").read_text())
    for name, expected in config["inputs"].items():
        if digest(Path(name)) != expected:
            raise ValueError(f"Input mismatch {name}")
    reports, work = Path("reports"), Path("work")
    reports.mkdir()
    work.mkdir()
    for name in ("link.json", "loads.json", "wrapper.v"):
        shutil.copyfile(name, reports / name)
    tech = audit(reports, work)
    prefix = Path("timing.tcl").read_text().split("check_setup -verbose")[0]
    prefix = prefix.replace("-period 5000", "-period 2000")
    template = Path("wrapper.v").read_text()
    suffix = config.get("compression", "gz")
    unpack = lzma.open if suffix == "xz" else gzip.open
    with unpack(f"continuous.v.{suffix}", "rt") as f:
        old = f.read()
    data = {}
    for key in ["continuous", *config["routers"]]:
        dest = reports / key
        dest.mkdir()
        start = time.monotonic()
        if key == "continuous":
            router = old
        else:
            src = Path(key)
            expected = json.loads((src / "cross.json").read_text())
            local = build(src, dest / "rebuilt", work, tech)
            if expected["buffers"] or local["netlist_sha256"] != expected["netlist_sha256"]:
                raise ValueError("Repaired graph mismatch")
            (dest / "rebuilt/netlist.v.gz").unlink()
            (dest / "rebuilt/timing.tcl").unlink()
            router = (work / "netlist.v").read_text()
        old_kind, ports = declarations(old)
        new_kind, current = declarations(router)
        if current != ports or template.count(old_kind) != 1:
            raise ValueError("Router interface changed")
        net = work / "netlist.v"
        side = template.replace(old_kind, new_kind)
        with net.open("wb") as out, unpack(f"engine.v.{suffix}", "rb") as f:
            shutil.copyfileobj(f, out)
            out.write(router.encode())
            out.write(side.encode())
        bar = "router/" + gate(router, "bar_router_req_valid")
        groups = {"bar": [bar], "overlap": [config["overlap"], bar], "vec": [config["vec"], bar],
                  "hazard": [config["overlap"]]}
        script = prefix + f"check_setup -verbose > {dest}/check_setup.rpt\n"
        cmd = "report_checks -digits 4 -fields {slew cap fanout input_pin} "
        for label, pins in groups.items():
            for pin in pins:
                script += f"if {{[llength [get_pins {pin}]] != 1}} {{error \"Missing pin {pin}\"}}\n"
            script += cmd + "-path_delay max " + " ".join(f"-through [get_pins {p}]" for p in pins)
            script += f" > {dest}/{label}.rpt\n"
        for mode in ("max", "min"):
            script += cmd + f"-path_delay {mode} > {dest}/{mode}.rpt\n"
        script += f"report_check_types -max_slew -max_capacitance -max_fanout -violators -digits 4 > {dest}/violations.rpt\n"
        tcl = dest / "link.tcl"
        tcl.write_text(script)
        launch([STA, "-no_init", "-exit", tcl], dest / "sta.log", dict(os.environ, TOP="coupled"))
        if "Error " in (dest / "sta.log").read_text():
            raise ValueError("Coupled STA failed")
        result = dict(elapsed_s=time.monotonic()-start, graph_sha256=file_digest(net), groups={})
        for label in groups:
            rec = next(paths(dest / f"{label}.rpt"), None)
            if rec is None:
                result["groups"][label] = None
                continue
            marks = [r for r in rec["rows"] if r["name"] in {bar, config["overlap"], config["vec"]}]
            transitions = [a for a, b in zip(rec["rows"], rec["rows"][1:]) if
                           a["name"].startswith("router/") and b["name"].startswith("engine/")]
            result["groups"][label] = dict(start=rec["start"], marks=marks, transitions=transitions)
        data[key] = result
        write(reports / "summary.json", data)
        print(key, {g: row and [r["arrival"] for r in row["marks"]]
                    for g, row in result["groups"].items()}, flush=True)
        net.unlink()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    s = sub.add_parser("stage")
    s.add_argument("archive", type=Path)
    s.add_argument("dest", type=Path)
    s.add_argument("arm", choices=GRAPHS)
    s.add_argument("reports", type=Path, nargs="+")
    s.add_argument("--xz", action="store_true", help="Compress the two T4 reference inputs for transfer")
    sub.add_parser("run")
    args = p.parse_args()
    if args.action == "stage":
        stage(args)
    else:
        run()
