#!/usr/bin/env python3
"""Publish signed residuals before any optional external-reference stress test."""

from argparse import ArgumentParser
import csv
import json
from pathlib import Path


def compare(model, references):
    rows, stress = [], {}

    def add(name, use, metric, value, reference, scenario):
        if reference <= 0 or value <= 0:
            raise ValueError(metric)
        rows.append(dict(reference=name, use=use, scenario=scenario, metric=metric,
                         model=value, published=reference, error_pct=100*(value/reference - 1),
                         ratio_to_model=reference/value))

    anchor = references["dual"]
    for scenario, case in model["scenarios"].items():
        q = case["sram"]["query"]
        area = q["area_components_um2"]["cell"] / q["installed_bits"]
        for ref in references["bitcells"]:
            add(ref["name"], "geometry", "cell_um2", area, ref["cell_um2"], scenario)
        for name in ("512x64_2rw_mux2", "512x64_1r1w_mux2", "512x64_1r1w"):
            b = case["primitives"][name]
            if (b["words"], b["width"], b["dual"]) != (512, 64, True):
                raise ValueError("Unexpected calibration shape")
            for metric in ("area_um2", "read_ps", "read_pj", "write_pj"):
                add(anchor["name"], name, metric, b[metric], anchor[metric], scenario)
            if name == "512x64_2rw_mux2":
                for op in ("read", "write"):
                    add(anchor["name"], "two_active_ports", op + "_pj", 2*b[op + "_pj"], anchor[op + "_pj"], scenario)
            if name == "512x64_2rw_mux2" and scenario == "nominal":
                # The anchor has two full read/write ports and different voltage.
                # Expose its raw ratios as a portability stress, never as a fit
                # to all macros. Keep delay and supply assumptions explicit.
                for metric in ("area_um2", "read_ps", "read_pj", "write_pj"):
                    stress[metric] = anchor[metric]/b[metric]
                for metric in ("read_pj", "write_pj"):
                    stress[metric + "_v2"] = stress[metric]*(references["vdd"]/anchor["vdd"])**2
    return rows, stress


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("costs", type=Path)
    p.add_argument("references", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    rows, stress = compare(json.loads(args.costs.read_text()), json.loads(args.references.read_text()))
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "errors.csv").open("w") as f:
        table = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        table.writeheader()
        table.writerows(rows)
    (args.out / "dual-stress.json").write_text(json.dumps(stress, indent=2) + "\n")


if __name__ == "__main__":
    main()
