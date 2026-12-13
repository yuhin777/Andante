#!/usr/bin/env python3
"""Decompose a hierarchical mapped Yosys design by pricing every leaf once."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import re
import sys


def cost_table(lib, macro):
    costs = {}
    for block in re.split(r'\n    cell \("', lib.read_text())[1:]:
        name = block.partition('"')[0]
        if match := re.search(r'\barea\s*:\s*([0-9.]+)', block):
            costs[name] = (float(match[1]), 0.0)
    for name, record in json.loads(macro.read_text())["macros"].items():
        costs[name] = (0.0, record["area_um2"])
    return costs


def audit(stats, costs, top):
    modules = {name.lstrip("\\"): data for name, data in stats["modules"].items()}
    rows = {}

    def visit(module):
        if module in rows:
            raise ValueError(f"Expected module names specialized by instance, got {module} twice")
        children = Counter()
        local = Counter()
        for cell, n in modules[module]["num_cells_by_type"].items():
            if cell in modules:
                if n != 1:
                    raise ValueError(f"Expected one specialized child {cell}")
                children.update(visit(cell))
            else:
                logic, sram = costs[cell]
                local.update(logic=logic*n, sram=sram*n, cells=n, macros=n if sram else 0)
        total = local + children
        expected = modules[module].get("area", 0)
        if not math.isclose(total["logic"], expected, abs_tol=1e-3, rel_tol=1e-7):
            raise ValueError((module, total["logic"], expected))
        rows[module] = dict(module=module, direct_cells=local["cells"],
                            direct_logic_mm2=local["logic"] / 1e6,
                            direct_sram_mm2=local["sram"] / 1e6,
                            subtree_cells=total["cells"], macros=total["macros"],
                            logic_mm2=total["logic"] / 1e6, sram_mm2=total["sram"] / 1e6,
                            total_mm2=(total["logic"] + total["sram"]) / 1e6)
        return total

    design = visit(top)
    if set(rows) != set(modules) or design["cells"] != stats["design"]["num_cells"]:
        raise ValueError("Hierarchy does not cover all cells exactly once")
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("area", type=Path)
    p.add_argument("liberty", type=Path)
    p.add_argument("memory", type=Path)
    p.add_argument("--top", default="openbpu4_cluster_top")
    a = p.parse_args()
    table = audit(json.loads(a.area.read_text()), cost_table(a.liberty, a.memory), a.top)
    w = csv.DictWriter(sys.stdout, fieldnames=list(table[a.top]))
    w.writeheader()
    w.writerows(table.values())
