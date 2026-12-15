"""Opt-in post-map isolation of loaded, non-clock ASAP7 cluster drivers."""
import argparse
from bisect import bisect_left, bisect_right
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from root_repair_graph import INVERTERS, TOP, isolate, require, trace

BUFFER = "BUFx6f_ASAP7_75t_R"
TOOLS = "4bcf61fcc61a462a0d53ab2933a19785dffe06cc27174c27a467855817a52c2c"
AXES = "e0d247ec0b5a7e91bfacf6d7e139f78977c9b27bdbebd6e9415d329c015e19f7"
MEMORY = "e3aa3bf945dfa766c62ae962e73cf62a7cbc48ce16a551bb45c1b84388d1976b"
SCREENS = {"80b881cce4b7087f8de4ae32383bc8b61e5116ba574c32acd0bdf9db2323e8e4": 5000,
           "5133c41fc7aa0c8c412773f5ff6aaf50573770113e21c47f5839640379735e06": 2000}
VIEWS = {
    "AO": "b1ece108c0a2acd8d01c05cee6daee2834425037b1d9aad625d6f1dd640f1940",
    "INVBUF": "a4ceb32e418e1aac8667e28fbd8e9e46baf520180be4db075598a4d7c681a56e",
    "OA": "6529c6c72465cd133dfbfb03952327ab2774bb6aa4be866d78fd7bc6c58c9f6f",
    "SIMPLE": "fa92e6ab1481810602811b1eea54bc016a341f11fb5188d7512c026599adf038",
    "SEQ": "57a0b403485b99ebd676942af4673ac086b86c7c75fbdc3e5c0038501dd22ba3",
}


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for b in iter(lambda: stream.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def verify_tools(archive):
    tools = archive / "tools-t4"
    manifest = tools / "SHA256SUMS"
    require(sha(manifest) == TOOLS, "Unknown helper manifest")
    for row in manifest.read_text().splitlines():
        h, name = row.split(maxsplit=1)
        require(sha(tools / name) == h, name)
    return tools


def libraries(work):
    """Use Liberty directions and transition-specific pin loads, including clock roles."""
    from loads import directions
    roles = directions(work)
    library = {}
    for group, expected in VIEWS.items():
        path = work / (group + ".lib")
        require(sha(path) == expected, path)
        for block in path.read_text().split("\n  cell (")[1:]:
            cell = block.split(")")[0]
            if cell in INVERTERS:
                require('function : "!A";' in block and
                        roles[cell.encode()] == {b"A": b"input", b"Y": b"output"}, "Hold polarity")
            if cell == BUFFER:
                require('function : "A";' in block and
                        roles[cell.encode()] == {b"A": b"input", b"Y": b"output"}, "Buffer polarity")
            for section in block.split("\n    pin (")[1:]:
                pin = section.split(")")[0]
                props = {k: float(v) for k, v in re.findall(
                    r"^ +((?:rise_|fall_|max_)?capacitance|max_transition)\s*:\s*([^;]+);", section, re.M)}
                props["role"] = roles[cell.encode()][pin.encode()].decode()
                if props["role"] == "input":
                    # NLDM min and max loads differ for each transition.
                    pairs = re.findall(r"(rise|fall)_capacitance_range\s*\(([\d.]+),\s*([\d.]+)\);", section)
                    require({edge for edge, lo, hi in pairs} == {"rise", "fall"}, "Missing range " + cell)
                    for edge, lo, hi in pairs:
                        props[edge] = (float(lo), float(hi))
                if pin == "Y":
                    tables = []
                    for raw in re.findall(r"(?:rise|fall)_transition \(delay_template[^}]*", section):
                        x, y, *rows = [list(map(float, row.split(","))) for row in re.findall(r'"([^"]+)"', raw)]
                        require(len(rows) == len(x) and all(len(row) == len(y) for row in rows), cell)
                        tables.append((x, y, rows))
                    props["tables"] = tables
                library[cell, pin] = props
    return library


def observations(reports, axes):
    from paths import paths
    from closure_report import extrapolated

    refs = defaultdict(list)

    def add(name, record):
        stem, _, pin = name.rpartition("/")
        scope, _, inst = stem.rpartition("/")
        require(inst and pin, "Review boundary pin " + name)
        refs[scope.replace("/", "."), inst, pin].append(dict(pin=name, **record))

    for row in (reports / "violations.rpt").read_text().splitlines():
        if row.startswith("max "):
            kind = row[4:]
        if "(VIOLATED)" in row:
            name, limit, value, *_ = row.split()
            add(name, dict(kind=kind, value=float(value), limit=float(limit)))
    visible = []
    for path in sorted(reports.glob("*.rpt")):
        if path.name in ("check_setup.rpt", "violations.rpt", "stress.rpt"):
            continue
        for record in paths(path):
            for point in extrapolated(record, axes)["outside"]:
                if point["side"] == "high":
                    visible.append(dict(report=path.name, mode=record["mode"], **point))
                    add(point["pin"], dict(kind="high_" + point["quantity"], value=point["value"],
                                           limit=point["bounds"][1], report=path.name, mode=record["mode"]))
    return refs, visible


def loads_of(*receivers):
    return {mode: [sum(p[edge][i] for p in receivers) for edge in ("rise", "fall")]
            for i, mode in enumerate(("min", "max"))}


def bounds(cell, caps, lib, axes):
    """Bound output transition with adjacent load knots and all input slew rows."""
    lo, hi = min(caps["min"]), max(caps["max"])
    view = lib[cell, "Y"]
    values = []
    for x, y, rows in view["tables"]:
        if (lo < y[0] or hi > min(y[-1], view["max_capacitance"]) or
                [x[0], x[-1]] != axes[cell]["slew"] or [y[0], y[-1]] != axes[cell]["cap"]):
            return None
        a, b = bisect_right(y, lo)-1, bisect_left(y, hi)
        values.extend(v for row in rows for v in row[a:b+1])
    if not values or min(values) < 5 or max(values) > 320:
        return None
    return [min(values), max(values)]


def describe(index, group, lib, axes):
    key, blocked, evidence, pins = group
    reasons, sources, loads = [], [], []
    for pin in pins:
        scope, inst, cell, port, net = pin
        role = lib[cell, port]["role"]
        if role == "output":
            sources.append(pin)
        elif role == "input":
            loads.append(pin)
        else:
            blocked = True
    receivers = [lib[t, p] for _, _, t, p, _ in loads]
    caps = loads_of(*receivers)
    first = loads_of(lib[BUFFER, "A"])
    original = None
    if blocked:
        reasons.append("clock, literal, macro or external port")
    if len(sources) != 1 or sources[0][3] != "Y":
        reasons.append("not a unique combinational Y driver")
    else:
        scope, inst, cell, port, net = sources[0]
        if cell.startswith(("DFF", "SDFF", "LATCH", "ICG")) or not re.fullmatch(r"_\d+_", inst):
            reasons.append("sequential, clock or generated cell")
        original = bounds(cell, first, lib, axes)
        if not original:
            reasons.append("buffer input or original driver transition outside table")
    last = bounds(BUFFER, caps, lib, axes)
    if min(caps["min"]) < axes[BUFFER]["cap"][0]:
        reasons.append("light load or victim")
    elif not last or any(p.get("max_transition", 320) < last[1] for p in receivers):
        reasons.append("requires receiver-side splitting")
    for row in evidence:
        if row["kind"] == "capacitance" and abs(row["value"] - max(caps["max"])) > .002:
            reasons.append("reported and reconstructed loads disagree")
        if row["kind"] == "high_cap" and min(abs(row["value"]-c) for c in caps[row["mode"]]) > .002:
            reasons.append("reported arc load mismatch")
    return dict(id=index, key=key, drivers=sources, fanout=len(loads), load_ff=caps["max"],
                min_load_ff=caps["min"], driver_slew_bounds_ps=original, buffer_slew_bounds_ps=last,
                exclusions=sorted(set(reasons)), evidence=evidence, loads=loads)


def discover(args):
    tools = verify_tools(args.archive)
    sys.path.insert(0, str(tools.resolve()))
    from technology import same_technology

    start = time.monotonic()
    reports = args.artifacts / "reports"
    graph = args.graph or args.artifacts / "cross.v.gz"
    axes_path = args.archive / "preflight/axes.json"
    require(sha(axes_path) == AXES, "NLDM axes")
    axes = read(axes_path)
    lib = libraries(args.views or args.archive / "t3-andante-map-a/work")
    tech = read(reports / "technology.json")
    require(same_technology(tech, read(args.archive / "t4-native-receiver-a/reports/technology.json")),
            "Different timing tools or views")
    clock = SCREENS.get(sha(reports / "screen.tcl"))
    require(clock and sha(reports / "interface.lib") == MEMORY, "Unrecognized STA contract")
    census = read(reports / "census.json")
    digest = read(reports / "cross.json")["netlist_sha256"]
    require(sha(graph) == census["repaired_sha256"] and
            digest == read(reports / "buffers.json")["netlist_sha256"], "Graph identity")
    log = (reports / "sta.log").read_text()
    require("SCREEN_DONE" in log and "Error" not in log and
            not (reports / "check_setup.rpt").read_text().strip(), "Incomplete baseline")
    refs, high = observations(reports, axes)
    print("Tracing", len(refs), "pins on", census["arm"], census["git_sha"], flush=True)
    groups, direct = trace(graph, digest, refs, args.check_ddr)
    entries = [describe(i, group, lib, axes) for i, group in enumerate(groups)]
    hold_arcs = []
    if direct:
        dff = lib["DFFHQNx1_ASAP7_75t_R", "D"]
        for cell, receivers in zip(INVERTERS, ([lib[INVERTERS[1], "A"]], [dff, dff])):
            loads = loads_of(*receivers)
            envelope = bounds(cell, loads, lib, axes)
            require(envelope and all(p.get("max_transition", 320) >= envelope[1] for p in receivers),
                    "DDR hold load or transition outside tables")
            hold_arcs.append(dict(cell=cell, load_ff=loads, slew_bounds_ps=envelope))
    context = {p.name: sha(p) for p in sorted(reports.iterdir())
               if p.name in ("technology.json", "interface.lib", "screen.tcl", "banks.tcl", "census.json",
                             "buffers.json", "cross.json", "sta.log") or p.suffix == ".rpt"}
    proposed = [entry["id"] for entry in entries if not entry["exclusions"]]
    out = args.dest
    out.mkdir(parents=True)
    plan = out / "plan.json"
    save(plan, dict(arm=census["arm"], git_sha=census["git_sha"], period_ps=clock,
                    ddr_sinks=direct, ddr_arcs=hold_arcs, first_load_ff=loads_of(lib[BUFFER, "A"]),
                    parent_sha256=digest, graph_sha256=census["repaired_sha256"], reports=context,
                    buffer=BUFFER, area_um2=tech["area_um2"][BUFFER], high_samples=high, entries=entries))
    allow = out / "allow.json"
    save(allow, dict(plan_sha256=sha(plan), ids=proposed, hold_ddr=False))
    for record in entries:
        if record["id"] in proposed:
            print(record["id"], record["drivers"][0], record["fanout"], max(record["load_ff"]))
    print(len(entries), "nets", len(proposed), "proposals", len(high), "high samples",
          round(time.monotonic()-start, 1), "s")
    print("Review all sites. Current allow.json SHA256", sha(allow))


def selection(folder, whitelist):
    allow = read(folder / "allow.json")
    plan = read(folder / "plan.json")
    require(sha(folder / "allow.json") == whitelist and
            sha(folder / "plan.json") == allow["plan_sha256"], "Unreviewed list or changed discovery")
    ids, hold = allow["ids"], allow["hold_ddr"]
    require(type(hold) is bool and (not hold or (len(plan["ddr_sinks"]) == 64 and
            tuple(arc["cell"] for arc in plan["ddr_arcs"]) == INVERTERS)), "Missing DDR coverage")
    require(plan["buffer"] == BUFFER and "first_load_ff" in plan, "Repeat discovery with current cells")
    require(ids == sorted(set(ids)) and (ids or hold), "Require sorted unique sites or DDR hold")
    sites = []
    for idx in ids:
        require(type(idx) is int and 0 <= idx < len(plan["entries"]), "Bad site ID")
        row = plan["entries"][idx]
        require(row["id"] == idx and not row["exclusions"] and len(row["drivers"]) == 1,
                f"Excluded site {idx}")
        sites.append(row["drivers"][0])
    return plan, sites, hold


def stage(args):
    tools = verify_tools(args.archive)
    plan, sites, hold = selection(args.review, args.allow_sha256)
    dest = args.dest.resolve()
    dest.mkdir(parents=True)
    ref = dest / "reference"
    ref.mkdir()
    for name in ("allow.json", "plan.json"):
        shutil.copyfile(args.review / name, ref / name)
    for name, expected in plan["reports"].items():
        source = args.artifacts / "reports" / name
        require(sha(source) == expected, source)
        if name in ("technology.json", "census.json", "interface.lib", "banks.tcl",
                    "screen.tcl", "violations.rpt", "max.rpt", "min.rpt"):
            shutil.copyfile(source, ref / name)
    for name in ("root_repair.py", "root_repair_graph.py"):
        shutil.copyfile(Path(__file__).resolve().with_name(name), dest / name)
    shutil.copyfile(tools / "technology.py", dest / "technology.py")
    if not args.external_graph:
        graph = args.graph or args.artifacts / "cross.v.gz"
        require(sha(graph) == plan["graph_sha256"], "Incorrect graph")
        shutil.copyfile(graph, dest / "cross.v.gz")
    save(dest / "stage.json", dict(allow_sha256=args.allow_sha256, external_graph=args.external_graph,
         inputs={str(p.relative_to(dest)): sha(p) for p in sorted(dest.rglob("*")) if p.is_file()}))
    print("Staged", len(sites), "isolation sites, DDR hold", hold)


def execute(args):
    from technology import STA, audit, same_technology

    ref, out, work = Path("reference"), Path("reports"), Path("work")
    config = read(Path("stage.json"))
    for name, expected in config["inputs"].items():
        require(sha(Path(name)) == expected, name)
    plan, sites, hold = selection(ref, config["allow_sha256"])
    require(bool(args.graph) == config["external_graph"], "Use the staged graph input policy")
    graph = args.graph or Path("cross.v.gz")
    require(sha(graph) == plan["graph_sha256"] and plan["buffer"] == BUFFER, "Graph or cell mismatch")
    parent = read(ref / "census.json")
    tech = read(ref / "technology.json")
    count = len(sites) + 128*hold
    added = {BUFFER: len(sites), **{cell: 64*hold for cell in INVERTERS}}
    extra = sum(tech["area_um2"][cell]*n for cell, n in added.items())
    changed = parent["cell_count"] + count
    require(sha(ref / "screen.tcl") in SCREENS and sha(ref / "interface.lib") == MEMORY,
            "Unknown timing contract")
    if args.action == "run":
        require(changed <= args.max_cells, "Review STA memory admission")
    out.mkdir()
    work.mkdir()
    for name in ("screen.tcl", "interface.lib", "banks.tcl", "plan.json", "allow.json"):
        shutil.copyfile(ref / name, out / name)
    shutil.copyfile("stage.json", out / "stage.json")
    net = work / "netlist.v"
    receipt = isolate(graph, net, plan["parent_sha256"], sites, BUFFER, hold)
    receipt.update(parent_census=parent, added_cells=added, added_buffers=len(sites), added_hold_inverters=128*hold,
                   added_um2=extra, logic_um2=parent["logic_um2"]+extra,
                   total_um2=parent["logic_um2"]+parent["macro_um2"]+extra,
                   cell_count=changed, allow_sha256=config["allow_sha256"])
    save(out / "repair.json", receipt)
    print("Reversible patch", receipt, flush=True)
    if args.action != "run":
        return
    require(same_technology(audit(out, work), tech), "Reference technology changed")
    require(sha(net) == receipt["netlist_sha256"], "Different graph before timing")
    with (out / "sta.log").open("w") as f:
        subprocess.run([STA, "-no_init", "-threads", "4", "-exit", out / "screen.tcl"],
                       stdout=f, stderr=subprocess.STDOUT, check=True, env=dict(os.environ, TOP=TOP))
    log = (out / "sta.log").read_text()
    require("IO_BITS 975 11638" in log and "SCREEN_DONE" in log and "Error" not in log and
            not (out / "check_setup.rpt").read_text().strip(), "STA connectivity or diagnostics")
    for name in plan["reports"]:
        if name.endswith(".rpt"):
            require((out / name).is_file(), "Missing report " + name)
    for mode in ("min", "max"):
        for prefix in ("", "reg_", "in_", "ports_"):
            require("slack (" in (out / (prefix + mode + ".rpt")).read_text(), "Missing path")
    print("STA complete. Inspect electrical, setup, hold and NLDM reports.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)
    for action in ("discover", "stage", "patch", "run"):
        cmd = sub.add_parser(action)
        cmd.add_argument("--graph", type=Path)
        if action in ("discover", "stage"):
            cmd.add_argument("archive", type=Path)
            cmd.add_argument("artifacts", type=Path)
            if action == "discover":
                cmd.add_argument("--views", type=Path)
                cmd.add_argument("--check-ddr", action="store_true")
            else:
                cmd.add_argument("review", type=Path)
                cmd.add_argument("--allow-sha256", required=True)
                cmd.add_argument("--external-graph", action="store_true")
            cmd.add_argument("dest", type=Path)
        if action == "run":
            cmd.add_argument("--max-cells", type=int, required=True)
    args = p.parse_args()
    {"discover": discover, "stage": stage, "patch": execute, "run": execute}[args.action](args)
