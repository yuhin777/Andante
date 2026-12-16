"""Load-aware isolation and matched-polarity hold repair for buffered cluster maps."""
from bisect import bisect_left, bisect_right
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import shutil

from receivers import directions
from repair_graph import INVERTERS, TOP, isolate, require, trace
from technology import IMAGE_ROOT, LIBRARIES, ORFS, STA, digest, save

BUFFER = "BUFx6f_ASAP7_75t_R"
VIEWS = {
    "AO": "b1ece108c0a2acd8d01c05cee6daee2834425037b1d9aad625d6f1dd640f1940",
    "INVBUF": "a4ceb32e418e1aac8667e28fbd8e9e46baf520180be4db075598a4d7c681a56e",
    "OA": "6529c6c72465cd133dfbfb03952327ab2774bb6aa4be866d78fd7bc6c58c9f6f",
    "SIMPLE": "fa92e6ab1481810602811b1eea54bc016a341f11fb5188d7512c026599adf038",
    "SEQ": "57a0b403485b99ebd676942af4673ac086b86c7c75fbdc3e5c0038501dd22ba3",
}


def limits(work):
    """Use the common delay-table range across a cell's characterized transition arcs."""
    axes = {}
    for group in LIBRARIES:
        content = (work / (group + ".lib")).read_text()
        for cell in content.split("\n  cell (")[1:]:
            name = cell.split(")", 1)[0]
            pairs = re.findall(r"(?:cell_rise|cell_fall|rise_transition|fall_transition) "
                               r"\(delay_template[^)]+\)\s*\{\s*"
                               r'index_1 \("([^"]+)"\);\s*index_2 \("([^"]+)"\);', cell)
            if not pairs:
                continue
            def axis(s):
                seq = list(map(float, s.split(",")))
                require(sorted(seq) == seq and len(seq) > 1, "Unexpected table axis")
                return seq[0], seq[-1]
            ranges = {(axis(tran), axis(cap)) for tran, cap in pairs}
            require(len(ranges) == 1, f"Inspect timing arc axes for {name}")
            slew, cap = ranges.pop()
            axes[name] = dict(slew=list(slew), cap=list(cap))
    require(axes["INVx1_ASAP7_75t_R"] == dict(slew=[5, 320], cap=[0.72, 46.08]),
            "Unexpected INVx1 characterization")
    return axes


def libraries(work):
    """Use Liberty directions and transition-specific pin loads, including clock roles."""
    roles = directions(work)
    library = {}
    for group, expected in VIEWS.items():
        path = work / (group + ".lib")
        require(digest(path) == expected, path)
        for block in path.read_text().split("\n  cell (")[1:]:
            cell = block.split(")")[0]
            if cell in INVERTERS:
                require('function : "!A";' in block and
                        roles[cell.encode()] == {b"A": b"input", b"Y": b"output"}, "Hold polarity")
            if cell == BUFFER:
                require('function : "A";' in block and
                        roles[cell.encode()] == {b"A": b"input", b"Y": b"output"}, "Buffer polarity")
            area = float(re.search(r"\barea\s*:\s*([0-9.]+)", block)[1])
            for section in block.split("\n    pin (")[1:]:
                pin = section.split(")")[0]
                props = {k: float(v) for k, v in re.findall(
                    r"^ +((?:rise_|fall_|max_)?capacitance|max_transition)\s*:\s*([^;]+);", section, re.M)}
                props["area"] = area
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
        if cell.startswith(("DFF", "SDFF", "LATCH", "ICG")) or cell not in axes:
            reasons.append("sequential, clock or uncharacterized cell")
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


def timing_files(reports):
    """Bind the exact report set to the mapped summary including build and views."""
    required = ["summary.json", "sta.log", "pulse.txt", "failing.txt", "check_setup.rpt",
                "violations.rpt", "stress.rpt"]
    for mode in ("min", "max"):
        required.extend(f"{prefix}{mode}.rpt" for prefix in
                        ("", "in_", "reg_", "ports_", "ddr_rise_", "ddr_fall_", "iram_smem_"))
        for role in json.loads((reports / "summary.json").read_text())["banks"]:
            required.extend(f"{way}_{role}_{mode}.rpt" for way in ("from", "to"))
    return sorted(required)


def receipt(reports):
    return {name: digest(reports / name) for name in timing_files(reports)}


def baseline(reports, expected):
    actual = receipt(reports)
    token = hashlib.sha256(json.dumps(actual, sort_keys=True).encode()).hexdigest()
    if expected is None:
        require(json.loads((reports / "sta.json").read_text()) == actual, "Stale STA receipt")
    else:
        require(token == expected, "Archived timing receipt mismatch")
    return token


def screen(reports, period, axes):
    from repair_checks import ddr, observations
    summary = json.loads((reports / "summary.json").read_text())
    log = (reports / "sta.log").read_text()
    for line in log.splitlines():
        if "Warning" in line:
            require(re.fullmatch(r"Warning 1212: work/SIMPLE\.lib line \d+, timing group from output port\.", line),
                    "Unreviewed STA warning: " + line)
    blocks = re.findall(r"^MACRO (\w+) (\d+) [1-9]\d*$", log, re.M)
    require(len(blocks) == len(summary["banks"]) and
            {name: int(n) for name, n in blocks} == summary["banks"], "SRAM timing inventory")
    require(len(re.findall(r"^IO_BITS [1-9]\d* [1-9]\d*$", log, re.M)) == 1, "Missing cluster I/O")
    for name in ("pulse.txt", "failing.txt"):
        report = (reports / name).read_text()
        require("No paths found." in report or ("Slack" in report and
                re.search(r"\((?:VIOLATED|MET)\)", report)), "Incomplete checks in " + name)
    require("Error" not in log and not (reports / "check_setup.rpt").read_text().strip(),
            "Incomplete or unconstrained timing graph")
    clocks = re.findall(r"^core +([\d.]+) +[\d.]+ +[\d.]+ *$", log, re.M)
    require(list(map(float, clocks)) == [period], "Clock mismatch")
    metrics = {}
    for field in ("worst slack", "wns", "tns"):
        for mode in ("max", "min"):
            nums = re.findall(rf"^{field} {mode} (-?[\d.]+)$", log, re.M)
            require(len(nums) == 1, f"Missing or repeated {field} {mode}")
            metrics[field.replace(" ", "_") + "_" + mode] = float(nums[0])
    endpoints, bits, coverage = ddr(reports)
    refs, high = observations(reports, axes, timing_files(reports))
    counts = Counter(row["kind"] for group in refs.values() for row in group)
    def failures(name):
        return (reports / name).read_text().count("(VIOLATED)")
    passed = (not summary["bank_service_over_period"] and not bits and not refs and min(metrics.values()) >= 0 and
              not failures("pulse.txt") and not failures("failing.txt"))
    result = dict(period_ps=period, timing_ps=metrics, ddr=coverage, electrical_and_visible_arcs=counts,
                  failing_endpoints=failures("failing.txt"), pulse=failures("pulse.txt"),
                  met_at_zero=(reports / "failing.txt").read_text().count("0.000000 (MET)"),
                  stress_only=failures("stress.rpt"), printed_above_grid=len(high), passed=passed)
    return result, refs, endpoints, bits


def hold_guard(lib, axes):
    dff = lib["DFFHQNx1_ASAP7_75t_R", "D"]
    arcs = []
    for cell, receivers in zip(INVERTERS, ([lib[INVERTERS[1], "A"]], [dff, dff])):
        loads = loads_of(*receivers)
        envelope = bounds(cell, loads, lib, axes)
        require(envelope and all(p.get("max_transition", 320) >= envelope[1] for p in receivers),
                "DDR hold load or transition outside tables")
        arcs.append(dict(cell=cell, load_ff=loads, slew_bounds_ps=envelope))
    return arcs


def charge(summary, sites, bits, lib):
    counts = {BUFFER: len(sites), **{c: len(bits) for c in INVERTERS}}
    area = math.fsum(lib[c, "Y"]["area"] * n for c, n in counts.items())
    before = summary["logic"]["area_um2"] + summary["bank_um2"] + summary["buffers_um2"]
    require(math.isclose(before, summary["combined_um2"], abs_tol=1e-8), "Parent area mismatch")
    return dict(repair_cells=counts, repair_um2=area, combined_um2=before + area)


def check_project(build):
    require(build["target"] == "cluster" and build["buffered"] and build["top"] == TOP,
            "Expected a buffered cluster")
    for script in ("read.tcl", "constraints.tcl", "timing.tcl"):
        require(digest(Path(script)) == digest(Path(__file__).with_name(script)),
                "STA contract changed: " + script)


def prepare(build, dest, expected):
    """Copy only authenticated inputs, never stale power, physical or timing outputs."""
    check_project(build)
    reports, work = Path("reports"), Path("work")
    token = baseline(reports, expected)
    summary = json.loads((reports / "summary.json").read_text())
    require("repair_cells" not in summary, "Already repaired")
    require(summary["inputs_sha256"] == digest(Path("inputs.json")) and
            summary["banks"] == build["banks"], "Stale map")
    require(set(summary["views"]) == {f"work/{k}.lib" for k in LIBRARIES} |
            {"reports/banks.tcl", "reports/interface.lib"}, "Incomplete views")
    parent = summary["netlist_sha256"]
    graph = work / "netlist.v"
    axes, lib = limits(work), libraries(work)
    before, refs, endpoints, bits = screen(reports, build["period_ps"], axes)
    arcs = hold_guard(lib, axes) if bits else []
    print("Tracing", len(refs), "pins and", len(bits), "failing DDR bits", flush=True)
    groups, direct = trace(graph, parent, refs, endpoints if bits else {})
    entries = [describe(i, group, lib, axes) for i, group in enumerate(groups)]
    sites = [row["drivers"][0] for row in entries if not row["exclusions"]]
    print("Isolating", len(sites), "of", len(entries), "candidate nets", flush=True)
    require(not dest.exists(), "Use a fresh repair directory")
    dest.mkdir()
    out = dest / "reports"
    out.mkdir()
    (dest / "work").mkdir()
    for name, sha in {**json.loads(Path("inputs.json").read_text()), **summary["views"]}.items():
        require(Path(name).is_relative_to(".") and ".." not in Path(name).parts, "Unsafe path")
        target = dest / name
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(name, target)
        require(digest(target) == sha, f"Changed input {name}")
    shutil.copyfile("inputs.json", dest / "inputs.json")
    shutil.copyfile(reports / "technology.json", out / "technology.json")
    proof = isolate(graph, dest / "work/netlist.v", parent, sites, BUFFER, bits)
    plan = dict(parent_sha256=parent, original_combined_um2=summary["combined_um2"],
                receipt_sha256=token, before=before, drivers=entries, sites=sites,
                ddr_bits=sorted(bits), ddr_guard=arcs, ddr_direct=direct,
                ddr_endpoints={str(k): sorted(v) for k, v in endpoints.items()}, **proof)
    save(out / "repair.json", plan)
    save(out / "summary.json", dict(summary, **charge(summary, sites, bits, lib),
         parent_sha256=parent, repair_sha256=digest(out / "repair.json"),
         netlist_sha256=proof["netlist_sha256"]))
    print("Prepared", dest, proof, flush=True)


def qualify(build):
    """Qualify only a fresh rerun on the new digest. Retain negative results."""
    check_project(build)
    reports = Path("reports")
    summary = json.loads((reports / "summary.json").read_text())
    require(summary["repair_sha256"] == digest(reports / "repair.json"), "Changed repair plan")
    tech = json.loads((reports / "technology.json").read_text())
    require(digest(STA) == tech["tools"][str(IMAGE_ROOT / STA.relative_to(ORFS))], "STA executable mismatch")
    plan = json.loads((reports / "repair.json").read_text())
    require(plan["netlist_sha256"] == summary["netlist_sha256"] and
            plan["collapsed_sha256"] == summary["parent_sha256"], "Plan does not match graph")
    expected = charge(dict(summary, combined_um2=plan["original_combined_um2"]),
                      plan["sites"], plan["ddr_bits"], libraries(Path("work")))
    require(all(summary[k] == v for k, v in expected.items()), "Inconsistent repair charge")
    after, _, endpoints, _ = screen(reports, build["period_ps"], limits(Path("work")))
    require(all(set(map(tuple, plan["ddr_endpoints"][str(i)])) == row
                for i, row in endpoints.items()), "DDR endpoint change")
    result = dict(before=plan["before"], after=after, area_delta_um2=summary["repair_um2"],
                  bank_service_over_period=summary["bank_service_over_period"],
                  parent_sha256=summary["parent_sha256"], netlist_sha256=summary["netlist_sha256"],
                  sta_sha256=baseline(reports, None))
    save(reports / "closure.json", result)
    print(json.dumps(result, indent=2))
    require(after["passed"], "Residual timing or electrical failure. See reports/closure.json.")
