#!/usr/bin/env python3
"""Build the pinned circuit model and export bank costs in µm², ps, pJ and µW."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from banks import ALTERNATIVES, CASES, ENGINE, SHARED, Circuit, bank_cost, primitive, reference_2rw, selected_candidate
from build import LOCK, compile_model


def evaluate(circuit, sample, sweep):
    cases = {}
    for case in CASES:
        def cost(bank):
            return bank_cost(circuit, bank, case)

        d = cases[case] = {}
        if sample is not None:
            d["primitive"] = cost(sample)
        else:
            d["sram"] = {k: cost(b) for k, b in {**SHARED, **ENGINE}.items()}
            d.update({k: cost(b) for k, b in ALTERNATIVES.items()})
            # Independently decoded bytes need no custom circuit. Give their
            # full benefit to digital SRAM before assessing lane gating.
            d["optimized_segmented_candidate"] = d["candidate_cim"]
            d["selected_candidate_cim"] = selected_candidate(circuit, case)
        if sweep:
            benchmarks = [(128, 128), (256, 256), (512, 64), (128, 256), (256, 128), (128, 64)]
            sweep_data = d["primitives"] = {
                f"{r}x{c}": cost(primitive(r, c)) for r, c in benchmarks}
            sweep_data["512x64_1r1w"] = cost(primitive(512, 64, dual=True))
            sweep_data["512x64_1r1w_mux2"] = cost(primitive(512, 64, dual=True, post_mux=2))
            sweep_data["512x64_2rw_mux2"] = reference_2rw(circuit, case)
    return {"schema": 1, "commit": LOCK["commit"], "assumptions": CASES, "scenarios": cases}


def sensitivities(circuit):
    """One change at a time, anchored at the nominal scenario."""
    data = {}
    nominal = CASES["nominal"]
    probes = {
        "literal_barrier": dict(repair=False),
        "matched_delivery": dict(nearby_um=nominal["delivery_um"], lane_um=nominal["delivery_um"]),
        "ideal_bank_wires": dict(wire_scale=0, nearby_um=0, delivery_um=0, lane_um=0),
        "minimum_recharge": dict(read_recharge=1/7),
        "full_recharge": dict(read_recharge=1),
    }
    for name, settings in probes.items():
        data[name] = {"overrides": settings, "banks": {
            k: bank_cost(circuit, bank, "nominal", **settings)
            for k, bank in {**SHARED, **ENGINE, **ALTERNATIVES}.items()}}
    data["short_key"] = {
        case: bank_cost(circuit, replace(ENGINE["key"], rows=17), case) for case in CASES}
    data["isolated_candidate_cim"] = {
        case: selected_candidate(circuit, case, isolated=True) for case in CASES}
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Offline NeuroSim directory containing Buffer.cpp")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for evidence")
    parser.add_argument("--primitive", type=int, nargs=2, metavar=("WORDS", "WIDTH"))
    parser.add_argument("--mat-rows", type=int)
    parser.add_argument("--mat-cols", type=int)
    parser.add_argument("--dual", action="store_true", help="Concurrent 1R1W, distinct rows")
    parser.add_argument("--mask", type=int, default=0, help="Bits per write enable, zero for full word")
    parser.add_argument("--post-mux", type=int, default=1, help="Words per sensed row")
    parser.add_argument("--sweep", action="store_true", help="Also emit reference primitive banks")
    args = parser.parse_args()
    if not args.primitive and any((args.dual, args.mat_rows, args.mat_cols, args.mask, args.post_mux != 1)):
        parser.error("Set --primitive WORDS WIDTH to change mat shape, ports or masking")
    sample = (primitive(*args.primitive, args.mat_rows, args.mat_cols, args.dual, args.mask,
                        args.post_mux) if args.primitive else None)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as directory:
        exe = compile_model(Path(directory), args.source, out)
        circuit = Circuit(exe)
        costs = evaluate(circuit, sample, args.sweep)
        if sample is None:
            (out / "sensitivities.json").write_text(
                json.dumps(sensitivities(circuit), indent=2, allow_nan=False) + "\n")
    for name, data in (("costs", costs), ("mats", circuit.raw), ("args", sys.argv)):
        (out / f"{name}.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(f"Evaluated {len(circuit.raw)} mat configurations across {len(CASES)} scenarios.")


if __name__ == "__main__":
    main()
