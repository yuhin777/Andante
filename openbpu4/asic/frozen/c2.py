"""Apply paired-key selector sizing to a repaired dual-core cluster."""


from collections import Counter
from copy import deepcopy
import math
import re

import key_select as ks
from graph import require


TOP = "openbpu4_cluster_top"
ENGINE = (r"openbpu4_cluster_top\.gen_core\[([01])\]\.core\."
          r"u_async_subsystem_top\.gen_fold\.engine\.scorer")
SCORER = re.compile(r"openbpu4_fold_score\$" + ENGINE)
SLICE = re.compile(r"openbpu4_cim_d32\$" + ENGINE +
                   r"\.g_lane\[([01])\]\.unit\.g_slice\[([01])\]\.slice")
TAG = re.compile(rb"^module \\((?:openbpu4_cim_d32|openbpu4_fold_score)\$\S+) ", re.M)


def parse(module):
    cells = {}
    for kind, name, body in ks.CELL.findall(module):
        pins = dict(ks.PIN.findall(body+"\n"))
        require(name not in cells and len(pins) == len(body.splitlines()), name)
        cells[name] = kind, pins
    return cells


def load_plan(module, cells):
    """Resolve a high-lane driver even if generic repair already isolated it."""
    signals = set(re.findall(r"\.load_key_i\((\w+)\)", module))
    shared = signals & {p["A"] for k, p in cells.values() if k == ks.BUF}
    require(len(signals) == 2 and len(shared) == 1, "Expected one shared K-scale enable")
    target, = shared
    drivers = {p["Y"]:(n, k, p) for n, (k, p) in cells.items() if "Y" in p}
    inst, kind, pin = drivers[target]
    if inst.startswith("__ob4_root_iso_") and kind == "BUFx6f_ASAP7_75t_R":
        inst, kind, _ = drivers[pin["A"]]
    require(kind == ks.LOAD, f"Review high-lane K driver {inst} ({kind})")
    return {inst:ks.DRIVER}


def select(module, name):
    """Use the same two-inverter groups and high-lane resize as the score map."""
    cells = parse(module)
    plan = (load_plan(module, cells) if SCORER.fullmatch(name)
            else ks.slice_plan(module, cells))
    edits = [(name, inst, cells[inst][0], kind) for inst, kind in plan.items()]
    return resize(module, edits), edits


def resize(module, edits, reverse=False):
    pending = {inst:(new, old) if reverse else (old, new) for _, inst, old, new in edits}
    require(len(pending) == len(edits), "Repeated cell edit")

    def replace(m):
        if m[2] not in pending:
            return m[0]
        before, after = pending.pop(m[2])
        require(m[1] == before, f"Wrong cell type {m[2]}")
        return m[0].replace(before, after, 1)

    result = ks.CELL.sub(replace, module)
    require(not pending, "Cell edit did not match")
    return result


def bill(parent, tech, edits, netlist_sha256):
    """Keep ACT-B's BUFx4-only tally separate from explicit replacements."""
    summary = deepcopy(parent)
    summary["netlist_sha256"] = netlist_sha256
    logic = summary["logic"]
    hier = logic["hierarchy"]
    area = tech["area_um2"]
    changes = Counter()
    for mod, _, old, new in edits:
        changes[old] -= 1
        changes[new] += 1
        if old == ks.BUF:
            summary["buffers"] -= 1
            extra = summary["repair_cells"]
            extra[new] = extra.get(new, 0) + 1
        else:
            require((old, new) == (ks.LOAD, ks.DRIVER), "Unexpected driver replacement")
            counts = logic["cell_counts"]
            counts[old] -= 1
            counts[new] = counts.get(new, 0) + 1
            diff = area[new]-area[old]
            logic["area_um2"] += diff
            hier[mod]["own_um2"] += diff
            full = mod.split("$", 1)[1]
            for name, item in hier.items():
                path = name.rsplit("$", 1)[-1]
                if path == full or full.startswith(path+"."):
                    item["subtree_um2"] += diff
    summary["buffers_um2"] = summary["buffers"] * area[ks.BUF]
    summary["repair_um2"] = math.fsum(area[k]*v for k, v in summary["repair_cells"].items())
    summary["combined_um2"] = (logic["area_um2"] + summary["buffers_um2"] +
                               summary["repair_um2"] + summary["bank_um2"])
    expected = parent["combined_um2"] + math.fsum(area[k]*v for k, v in changes.items())
    require(math.isclose(summary["combined_um2"], expected, rel_tol=1e-11), "Area mismatch")
    return summary
