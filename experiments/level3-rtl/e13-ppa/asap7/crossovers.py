#!/usr/bin/env python3
"""Determine how cheap each custom operation must be to beat gated digital SRAM."""

from argparse import ArgumentParser
import json
from pathlib import Path

from budget import choose, storage, wire_costs, write


def crossovers(row, costs, probes, case, period_ps, wires=None):
    def priced(name):
        banks = choose(costs, probes, case, name)
        return wire_costs(banks, row, wires, costs["assumptions"][case]["charge"]) if wires is not None else banks
    d = priced("segmented")
    _, baseline = storage(row, "segmented", d)
    for name, role, event in (("q_only", "query", "read"), ("rank_only", "candidate", "split_read"),
                              ("isolated_rank", "candidate", "split_read")):
        c = priced(name)
        _, ledger = storage(row, name, c)
        diff = ledger[role]["dynamic_pj"] - baseline[role]["dynamic_pj"]
        delta_leak = ledger[role]["leakage_uw"] - baseline[role]["leakage_uw"]
        delta_area = ledger[role]["area_um2"] - baseline[role]["area_um2"]
        duration_ps = row["cycles"]*period_ps
        penalty = diff + delta_leak*duration_ps*1e-6
        count = row["roles"][role][event]
        if not count:
            raise ValueError("An active pair is required")
        current = c[role][event + "_pj"]
        rate = 4 if role == "query" else 8
        if count % rate:
            raise ValueError("Partial group")
        # All other event types, leakage and the digital netlist remain fixed.
        threshold = current - penalty/count
        yield dict(tokens=row["tokens"], mode=row["mode"], case=case, variant=name,
                   period_ps=period_ps, groups=count//rate, bank_activations=count,
                   area_delta_um2=delta_area, dynamic_delta_pj=diff, leakage_delta_uw=delta_leak,
                   pair_delta_pj=penalty, digital_group_pj=d[role][event + "_pj"]*rate,
                   custom_group_pj=current*rate, parity_group_pj=threshold*rate,
                   parity_bank_pj=threshold, required_cut_pct=100*(1-threshold/current),
                   parity_extra_w=-penalty/duration_ps)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument("events", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--period-ps", type=int, default=5000)
    p.add_argument("--wires", type=Path, help="Use the same distribution basis as budget.py")
    a = p.parse_args()
    if a.period_ps <= 0:
        p.error("A positive period is required")
    costs, probes = (json.loads((a.model / name).read_text()) for name in ("costs.json", "sensitivities.json"))
    wires = json.loads(a.wires.read_text()) if a.wires else None
    rows = [item for row in json.loads(a.events.read_text()) if row["mode"] in ("serial", "mixed")
            for case in ("low", "nominal", "high")
            for item in crossovers(row, costs, probes, case, a.period_ps, wires)]
    write(a.out, rows)


if __name__ == "__main__":
    main()
