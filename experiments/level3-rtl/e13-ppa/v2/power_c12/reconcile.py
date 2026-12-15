"""Reconcile a bounded, flat OpenSTA power report against its exact leaf ownership."""
import argparse
import json
import math
from pathlib import Path

from activity import require, sha

GROUPS = ("Sequential", "Combinational", "Clock", "Macro", "Pad")
TERMS = ("internal", "switching", "leakage", "total")
# For nine-digit bounded reports. Never make the tolerance depend on the result.
REL_TOL = 2e-6


def compare(label, values, expected):
    for term, actual, target in zip(TERMS, values, expected, strict=True):
        require(math.isclose(actual, target, rel_tol=REL_TOL, abs_tol=1e-20),
                f"{label} {term} discrepancy in W, {actual} vs {target}")


def add(rows):
    return tuple(math.fsum(row[i] for row in rows) for i in range(len(TERMS)))


def table(path, groups):
    """Accept only the unwrapped nine-digit report format used by the testbench."""
    lines = path.read_text().splitlines()
    expected = (["Group"] if groups else []) + ["Internal", "Switching", "Leakage", "Total"]
    require(len(lines) >= 4 and lines[0].split() == expected and
            lines[1].split() == ["Power"] * 4 + ["(Watts)"] and set(lines[2]) == {"-"},
            f"Power units or format in {path}")
    rows = {}
    for line in lines[3:]:
        fields = line.split()
        if not fields or (groups and (set(line) == {"-"} or all(x.endswith("%") for x in fields))):
            continue
        require(len(fields) == (6 if groups else 5), f"Malformed power row in {path}")
        if groups:
            name, *terms, share = fields
            require(share.endswith("%"), "Missing group percentage")
        else:
            *terms, name = fields
        require(name not in rows, f"Duplicate power row {name}")
        watts = tuple(map(float, terms))
        require(all(math.isfinite(v) for v in watts), f"Nonfinite data for {name}")
        require(math.isclose(math.fsum(watts[:3]), watts[3], rel_tol=REL_TOL, abs_tol=1e-20),
                f"Component sum for {name}")
        rows[name] = watts
    return rows


def totals(path):
    data = table(path, True)
    require(set(data) == {*GROUPS, "Total"}, "Unexpected group set")
    compare("Group sum", add([data[g] for g in GROUPS]), data["Total"])
    return data


def reconcile(report, cells, owners):
    summary = totals(report)
    rows = table(cells, False)
    require(owners and set(rows) == set(owners) and set(owners.values()) <= set(GROUPS),
            "Invalid instance or owner coverage")
    checked = {}
    for group in GROUPS:
        subtotal = add([w for inst, w in rows.items() if owners[inst] == group])
        compare(group, subtotal, summary[group])
        checked[group] = subtotal
    combined = add(list(rows.values()))
    compare("Instance sum", combined, summary["Total"])
    return dict(instance_count=len(rows), recomputed_w=dict(zip(TERMS, combined)),
                group_w=checked, tool_w=summary["Total"], cells=sha(cells), report=sha(report),
                eligible_for_release=False)


def controls(reader, legacy):
    owners = {"pair": "Sequential", **{f"check{i}": "Combinational" for i in range(7)}}
    receipt = json.loads((reader / "reader.json").read_text())
    require(receipt["validated"] is True and receipt["failures"] == {} and
            set(receipt["switching_pj"]) == {"e12_native", "e12_mixed", "legacy_time", "signed_tc",
                                             "unsigned_tc", "whole", "part0", "part1", "part2"},
            "Reader not qualified")
    measurements, negatives = {}, {}
    for name in receipt["switching_pj"]:
        measurements[name] = reconcile(reader/name/"total.rpt", reader/name/"cells.rpt", owners)
    for arm in ("native", "andante"):
        path = legacy / f"v2-phys-power-{arm}-1214a/artifacts/reports/power.rpt"
        data = table(path, True)
        try:
            totals(path)
        except ValueError as exc:
            require(str(exc).startswith("Group sum"), str(exc))
            gap = [a - b for a, b in zip(add([data[k] for k in GROUPS]), data["Total"])]
            negatives[arm] = dict(sha256=sha(path), residual_w=dict(zip(TERMS, gap)), rejected=str(exc))
        else:
            raise ValueError(f"Historical discrepancy no longer reproduced for {arm}")
    return dict(bounded=measurements, rejected_legacy=negatives)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reader", type=Path)
    parser.add_argument("legacy", type=Path)
    args = parser.parse_args()
    print(json.dumps(controls(args.reader, args.legacy), indent=2, allow_nan=False))
