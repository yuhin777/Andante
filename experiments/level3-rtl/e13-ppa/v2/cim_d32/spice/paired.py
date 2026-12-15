"""Join a measured subset of the read path to the matching gate activity.

The matched gate power already contains the driven output nets. It lacks
input capacitance. Charge response pins only through the BSIM latch load,
and the external clock pins once through the gate ledger.
"""
import argparse
from pathlib import Path
import json
from statistics import mean, stdev

from compare import group, counts, digest
from lane import expected, PIN_FF, RAW_FF
from held import CUTS, first_key, trials

ALL = CUTS + ("sense",)


def ideal_charge(mode, i, q, b):
    """A control variate. Never add this load on top of simulated energy."""
    caps = RAW_FF if mode == "raw" else PIN_FF
    before, after = expected(i, b, mode), expected(q, b, mode)
    return 32 * .7**2 * sum(c for c, a, z in zip(caps, before, after) if z > a)


def paired(workload, path, power):
    spec = json.loads((path/"firstkey.json").read_text())
    assert spec == json.loads(json.dumps(first_key(workload, len(spec["csa"]["samples"]))))
    new = group(path)
    reuse = [json.loads(s) for s in (path/"reused.jsonl").read_text().splitlines()]
    rows = {e["key"]: e for e in new + reuse}
    assert len(rows) == len(new) + len(reuse) == len(list(trials(spec, ALL)))
    for key, cfg, _ in trials(spec, ALL):
        assert rows[key]["cfg"] == cfg and rows[key]["valid"], key
    gates = json.loads(power.read_text())
    result = {"sha256": {f.name: digest(f) for f in
                          (path/"firstkey.json", path/"data.jsonl", path/"reused.jsonl", power)}}
    population = first_key(workload, 0, population=True)
    for name, obs in spec.items():
        stats = {}
        energy, cv = {}, {}
        for mode in ALL:
            subset = [rows[f"{mode}-{i}-{q}-{b}"] for i, q, b in obs["samples"]]
            label = ("held_mask_" if mode == "raw" else "held_pp_") + name
            gate = gates[label]
            assert gate["cycles"] == 2000 and gate["external_other_pj"] == 0
            price = gate["charged_gate_pj"] * 1000
            front = [32 * r["total_fj"] for r in subset]
            energy[mode] = [price + x for x in front]
            pop = population[name]
            exact = sum(ideal_charge(mode, *k)*n for k, n in pop.items())/sum(pop.values())
            sampled = [ideal_charge(mode, *a) for a in obs["samples"]]
            cv[mode] = [e + exact - x for e, x in zip(energy[mode], sampled)]
            stats[mode] = dict(gate_fj=price, front_fj=mean(front),
                               cap_sample_fj=mean(sampled), cap_population_fj=exact,
                               adjusted_fj=mean(cv[mode]),
                               total_fj=mean(energy[mode]),
                               sampled_latch_clock_fj=32*mean(
                                   r["energy_fj"]["latch"] + r["energy_fj"]["pulse"]
                                   for r in subset))
        best = min(("near", "raw", "sense"), key=lambda m: stats[m]["total_fj"])
        for mode in ALL:
            for reference in ("near", "raw"):
                pairs = [a-b for a, b in zip(energy[mode], energy[reference])]
                adj = [a-b for a, b in zip(cv[mode], cv[reference])]
                stats[mode]["vs_"+reference] = dict(
                    adjusted_delta_fj=mean(adj), adjusted_se_fj=stdev(adj)/len(adj)**.5,
                    positive_pairs=sum(d > 0 for d in pairs),
                    delta_fj=mean(pairs), sample_se_fj=stdev(pairs)/len(pairs)**.5,
                    fraction=mean(pairs)/mean(energy[reference]),
                    equivalent_switched_ff=mean(pairs)/.7**2)
        result[name] = dict(draws=len(obs["samples"]), unadjusted_sample_minimum=best, cuts=stats)
    return result


def direct(workload, matrix, extension):
    # Replace only b=01,10 with repeated identical data, never a trace estimate.
    base = group(matrix)
    d = group(extension)
    assert len(d) == 96 and all(r["valid"] for r in d)
    table = {}
    for r in base + d:
        cfg = r["cfg"]
        mode, q, b = cfg["mode"], cfg["q"], cfg["b"]
        if mode in ("near", "sense", "clamp"):
            e = r["cycles"][1] if "cycles" in r else r
            table.setdefault(mode, {})[q, b] = e["total_fj"]
    result = {}
    for profile in ("csa", "dots3"):
        hist = counts(workload / profile)
        result[profile] = {m: sum(tbl[k]*n for k, n in hist.items()) * 32 / sum(hist.values())
                           for m, tbl in table.items()}
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("workload", "matrix", "direct", "paired", "power"):
        p.add_argument(arg, type=Path)
    a = p.parse_args()
    result = {"ideal_repeat_fj": direct(a.workload, a.matrix, a.direct),
              "first_key_fj": paired(a.workload, a.paired, a.power)}
    print(json.dumps(result, indent=2, allow_nan=False))
