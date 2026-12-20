"""Optional ASAP7 cell sizing for the buffered, standalone paired-key scorer."""

from collections import Counter, defaultdict
import re

from graph import require
from technology import digest, save

BUF = "BUFx4_ASAP7_75t_R"
ROOT = "INVxp67_ASAP7_75t_R"
LEAF = "INVxp33_ASAP7_75t_R"
LOAD = "NOR3xp33_ASAP7_75t_R"
DRIVER = "NOR3x1_ASAP7_75t_R"
TOP = "openbpu4_fold_score"
CELL = re.compile(r"^  (\w+_ASAP7_75t_R) (\w+) \(\n([^;]+)\n  \);", re.M)
PIN = re.compile(r"    \.(\w+)\(([^)]+)\),?\n")


def selected_buffers(cells):
    """Follow only select and scan control signals. Stop at the data gates."""
    nets = {"scan_i": False, "key_sel_i": True}
    buffers = {}
    while True:
        count = len(nets)
        for inst, (kind, pins) in cells.items():
            if "Y" not in pins or pins["Y"] in nets:
                continue
            inputs = [x for k, x in pins.items() if k != "Y"]
            if inputs and all(x in nets for x in inputs):
                hot = any(nets[x] for x in inputs)
                nets[pins["Y"]] = hot
                if hot and kind == BUF and inst.startswith("__ob4_fanout_b"):
                    require(set(pins) == {"A", "Y"}, "Unexpected K buffer ports")
                    buffers[pins["Y"]] = (inst, pins["A"])
        if len(nets) == count:
            return buffers


def slice_plan(module, cells):
    # Replace complete two-level branches. The intermediate net must have
    # exactly one wire declaration, one driver and the listed child inputs.
    # Count all identifiers so an alias, output or non-cell tap cannot hide.
    buffers = selected_buffers(cells)
    children = defaultdict(list)
    for out, (_, src) in buffers.items():
        children[src].append(out)
    refs = Counter(re.findall(r"[\w$]+", module))
    plan = {}
    for net, (inst, src) in buffers.items():
        leaves = children.get(net, [])
        if src in buffers or not leaves or any(y in children for y in leaves):
            continue
        require(net.startswith("__ob4_fanout_n") and module.count(f"  wire {net};") == 1
                and refs[net] == len(leaves) + 2, f"Non-private K select branch {net}")
        plan[inst] = ROOT
        for y in leaves:
            plan[buffers[y][0]] = LEAF
    require(plan, "Expected two-level K selector branches in each slice")
    return plan


def load_plan(module, cells):
    # The high K return also drives the scale register enables. Size that
    # shared driver once, independent of the instance names chosen by ABC.
    signals = set(re.findall(r"\.load_key_i\((\w+)\)", module))
    roots = {p["A"] for k, p in cells.values() if k == BUF}
    shared = signals & roots
    plan = {n: DRIVER for n, (k, p) in cells.items() if k == LOAD and p["Y"] in shared}
    require(len(signals) == 2 and len(shared) == len(plan) == 1, "Review K load drivers")
    return plan


def transform(text):
    """Only change cell types. Preserve every instance, pin and wire."""
    chunks = text.split("\nmodule ")
    edits = []
    slices = 0
    for index, module in enumerate(chunks):
        name = module.partition("(")[0].strip().lstrip("\\")
        if name != TOP and not name.startswith("openbpu4_cim_d32$" + TOP + "."):
            continue
        cells = {}
        for kind, inst, body in CELL.findall(module):
            pins = dict(PIN.findall(body + "\n"))
            require(len(pins) == len(body.splitlines()), f"Review ports on {inst}")
            require(inst not in cells, f"Repeated cell {inst}")
            cells[inst] = kind, pins
        if name == TOP:
            plan = load_plan(module, cells)
        else:
            slices += 1
            plan = slice_plan(module, cells)
        for inst, after in plan.items():
            before = cells[inst][0]
            old = f"  {before} {inst} ("
            require(module.count(old) == 1, f"Ambiguous K cell {inst}")
            module = module.replace(old, f"  {after} {inst} (")
            edits.append((name, inst, before, after))
        chunks[index] = module
    require(slices == 4 and sum(e[3] == DRIVER for e in edits) == 1, "Expected one paired scorer")
    return "\nmodule ".join(chunks), edits


def tune(work, reports, summary, area):
    path = work / "netlist.v"
    tuned, edits = transform(path.read_text())
    previous = work / "buffered.v"
    path.rename(previous)
    path.write_text(tuned)
    logic = summary["logic"]
    for module, _, before, after in edits:
        delta = area[after] - area[before]
        if module == TOP:
            counts = logic["cell_counts"]
            counts[before] -= 1
            counts[after] = counts.get(after, 0) + 1
            logic["area_um2"] += delta
            for key in ("own_um2", "subtree_um2"):
                logic["hierarchy"][TOP][key] += delta
        else:
            # Added distribution cells remain charged outside Yosys logic.
            summary["buffers_um2"] += delta
    record = reports / "key_select.json"
    save(record, dict(parent_sha256=digest(previous), netlist_sha256=digest(path), changes=edits))
    summary["key_select_sha256"] = digest(record)
