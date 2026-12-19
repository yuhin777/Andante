"""Compare complete ACT-B pairs and recurring launch estimates using measured idle power."""

import argparse
import csv
import math
from pathlib import Path

from actb import PHASES, check, check_idle, load, technology
from ff_power import MODEL, check_d_charge
from ledger import DFF, reduce_window, standard_caps
from windows import ARMS, RESET

ARMS_BY_NAME = {name: labels for name, _, labels in ARMS.values()}
RUNNING = ("pair", "stage")


def check_windows(arm, w, receipts):
    """The active sub-window must be the second entire launch of this exact pair."""
    pair, stage, idle = (receipts[key] for key in PHASES)
    labels = ARMS_BY_NAME[arm]
    launches = w["launches"]
    check(w["arm"] == arm and [x["label"] for x in launches] == labels
          and w["label"] == stage["label"] == labels[1], "wrong launch sequence")
    check(w["reset_samples"] == w["begin"] == RESET and w["end"] == w["samples"]
          and w["end"] - RESET == w["total_steps"] == pair["steps"]
          and w["qualified_bits"] == pair["observations"] > 0, "pair bounds")
    check([x["status_end"] for x in launches] ==
          [x["start"] for x in launches[1:]] + [pair["steps"]], "host status boundaries")
    check(RESET < w["first"] == launches[1]["start"] + RESET
          and w["limit"] == launches[1]["status_end"] + RESET <= w["end"]
          and stage["segment"] == [w["first"], w["limit"]]
          and stage["steps"] == w["steps"] == w["limit"] - w["first"] > 0, "stage bounds")
    check(idle["parent_steps"] == pair["steps"]
          and stage["parent_tc"] == idle["parent_tc"] == pair["tc_sha256"], "parent activity")
    for record in receipts.values():
        check(record["trace_sha256"] == w["trace_sha256"] and
              all(record[k] == pair[k] for k in ("graph", "netlist", "state_nets", "flops",
                                                  "comb", "banks")), "mixed captures or maps")


def check_ff(price, path, phase, caps):
    """Bind the edge correction to the exact activity and priced FF scopes."""
    check(price.get("ff_model") == MODEL and technology.digest(path) == price["ff_sha256"],
          "missing or invalid FF correction, run ff_power.py")
    audit = load(path)
    check(audit["model"] == MODEL and audit["window"] == phase
          and all(price[k] == audit[k] for k in ("graph", "steps", "tc_sha256")),
          "FF correction from another window")
    # The ledger verifies the caps digest and the whole-cluster receiver sum.
    # An equal and opposite shift between FF owners also needs a local check.
    d_cap, = (cap for _, pin, cap in standard_caps(caps, {DFF}) if pin == "D")
    expected = {r["scope"]: r for r in price["scopes"] if r["kind"] == "ff"}
    for r in audit["scopes"]:
        row = expected.pop(r["scope"])
        check(row["cells"] == r["cells"] and row["internal_uJ"] == r["internal_uJ"],
              "unmatched FF charges")
        check_d_charge(row, r["D_tc"], d_cap)
        n = [r["N" + k] for k in ("00", "01", "10", "11")]
        check(min(n) >= 0 and sum(n) == r["cells"] * price["steps"]
              and n[0] + n[3] == r["D_tc"] and n[1] + n[3] == r["QN_high"]
              and n[2] + n[3] == r["D_high"], "FF joint histogram")
        close(r["internal_uJ"], math.fsum(r[k + "_fJ"] for k in ("rise", "fall", "d", "qn")) * 1e-9)
    check(not expected, "missing FF charges")
    return audit["timing_sha256"]


def reduce_arm(arm, window, summary, pins, caps, model, events, prices, receipts, *, saif_only=False):
    """Bind activity, receiver and pricing inputs before accepting any subtractions."""
    check_windows(arm, window, receipts)
    parked = receipts["idle"]
    proof = events["idle"] / "stability.tsv"
    check(technology.digest(proof) == parked["stability_sha256"], "idle proof digest")
    check_idle(proof, parked["parent_steps"], parked["warmup"], parked["steps"], parked["state_nets"])
    ledgers = {}
    timing = set()
    for phase in PHASES:
        record = receipts[phase]
        energy = prices[phase] / "energy.json"
        price = load(energy)
        if saif_only:
            check("ff_model" not in price and "ff_sha256" not in price, "expected raw SAIF control")
        else:
            timing.add(check_ff(price, energy.with_name("ff.json"), phase, caps))
            check(len(timing) == 1, "inconsistent FF timing across windows")
        folder = events[phase]
        files = dict(bank=folder / "banks.tsv", sinks=folder / "receivers.tsv",
                     pins=pins, bank_model=model)
        for key, path in files.items():
            check(technology.digest(path) == record[key + "_sha256"], f"wrong {phase} {key}")
        for key in ("steps", "tc_sha256", "graph", "netlist"):
            check(price[key] == record[key], f"wrong {phase} price {key}")
        ledgers[phase] = reduce_window(
            energy=energy, summary=summary, pins=pins, banks=model, caps=caps,
            receivers=files["sinks"], events=files["bank"], arm=arm, window=phase,
        )
        ledgers[phase]["pricing"] = {k: price[k] for k in
                                     ("sta_sha256", "table_sha256", "liberty_sha256", "voltage_v")}
        ledgers[phase]["pricing"]["ff_model"] = price.get("ff_model", "saif")
        ledgers[phase]["energy_sha256"] = technology.digest(energy)
    return dict(windows=window, receipts=receipts, ledgers=ledgers)


def read_arm(arm, root, priced, model, *, saif_only=False):
    events = {k: root / k for k in PHASES}
    prices = {k: priced / k for k in PHASES}
    receipts = {k: load(path / "measure.json") for k, path in events.items()}
    for k, path in events.items():
        check(technology.digest(path / "activity.tc") == receipts[k]["tc_sha256"],
              f"wrong {k} activity")
    return reduce_arm(arm, load(root / "windows.json"), root / "summary.json", root / "pins.json",
                      root / "tables/caps.txt", model, events, prices, receipts, saif_only=saif_only)


def close(a, b):
    check(math.isclose(a, b, rel_tol=2e-9, abs_tol=1e-10), f"unbalanced energy {a} vs {b}")


def percent(value, base):
    return 100 * value / base if base else None


def powers(ledger, unit):
    terms = ledger["terms_uJ"] if unit == "cluster" else ledger["owner_terms_uJ"].get(unit, {})
    leakage = terms.get("cell_leakage", 0) + terms.get("ram_leakage", 0)
    return math.fsum(terms.values()) / ledger["time_ms"], leakage / ledger["time_ms"]


def measurement(run, idle, unit, label):
    """Both dynamic and leakage can change between the running and parked states."""
    ms, n = run["time_ms"], run["requests"]
    power, leak = powers(run, unit)
    parked, standby = powers(idle, unit)
    total, baseline = power * ms, parked * ms
    active = total - baseline
    row = dict(
        arm=run["arm"], window=run["window"], unit=unit, launch=label,
        basis="pair_measurement" if run["window"] == "pair" else "steady_estimate",
        ticks=run["steps"], ms=ms, requests=n, ms_per_req=ms / n,
        dynamic_mW=power - leak, leakage_mW=leak, total_mW=power,
        idle_dynamic_mW=parked - standby, idle_leakage_mW=standby, idle_mW=parked,
        delta_dynamic_mW=(power - leak) - (parked - standby), delta_leakage_mW=leak - standby,
        active_mW=power - parked, total_uJ=total, baseline_uJ=baseline, active_uJ=active,
        total_uJ_req=total / n, baseline_uJ_req=baseline / n, active_uJ_req=active / n,
        idle_power_pct=percent(parked, power), baseline_energy_pct=percent(baseline, total),
        total_pct=percent(total, run["total_uJ"]),
        active_pct=percent(active, run["total_uJ"] - idle["total_mW"] * ms),
    )
    if unit == "cluster":
        row.update(total_req_J=1e6 * n / total if total > 0 else None,
                   active_req_J=1e6 * n / active if active > 0 else None, req_s=1000 * n / ms)
    return row


def savings(native, andante):
    """Split the baseline difference symmetrically into duration and idle-rate effects."""
    tn, ta = native["ms_per_req"], andante["ms_per_req"]
    pn, pa = native["idle_mW"], andante["idle_mW"]
    saved, base, active = (native[k] - andante[k] for k in
                           ("total_uJ_req", "baseline_uJ_req", "active_uJ_req"))
    duration = (pn + pa) * (tn - ta) / 2
    offset = (pn - pa) * (tn + ta) / 2
    close(saved, base + active)
    close(base, duration + offset)
    row = dict(window=native["window"], basis=native["basis"], unit=native["unit"],
               total_saved_uJ_req=saved, baseline_saved_uJ_req=base, active_saved_uJ_req=active,
               duration_uJ_req=duration, baseline_power_effect_uJ_req=offset,
               baseline_pct_savings=percent(base, saved), active_pct_savings=percent(active, saved))
    for kind in ("total", "active"):
        key = kind + "_uJ_req"
        n, a = native[key], andante[key]
        valid = n > 0 and a > 0
        row[kind + "_saved_pct"] = percent(n - a, n) if valid else None
        row[kind + "_efficiency_ratio"] = n / a if valid and row["unit"] == "cluster" else None
    return row


def compare(arms):
    check(arms["native"]["windows"]["control"] == arms["andante"]["windows"]["control"],
          "different capture revision, input or service")
    units = sorted(set.union(*(set(x["ledgers"]["pair"]["owners_uJ"]) for x in arms.values())))
    reference = arms["native"]["ledgers"]["pair"]
    systems, modules, differences = [], [], []
    for key in RUNNING:
        by_arm = {}
        for arm, data in arms.items():
            run, idle = data["ledgers"][key], data["ledgers"]["idle"]
            for x in (run, idle):
                check(x["pricing"] == reference["pricing"], "incompatible pricing")
                check(x["owners_uJ"].keys() == data["ledgers"]["pair"]["owners_uJ"].keys(),
                      "inconsistent physical owners")
            label = data["windows"]["label"] if key == "stage" else "full"
            rows = {u: measurement(run, idle, u, label) for u in [*units, "cluster"]}
            system = rows["cluster"]
            for field in ("total_uJ", "baseline_uJ", "active_uJ", "dynamic_mW", "leakage_mW",
                          "idle_dynamic_mW", "idle_leakage_mW", "active_mW"):
                close(math.fsum(rows[u][field] for u in units), system[field])
            systems.append(system)
            modules.extend(rows[u] for u in units)
            by_arm[arm] = rows
        differences.extend(savings(by_arm["native"][u], by_arm["andante"][u])
                           for u in [*units, "cluster"])
    return dict(systems=systems, modules=modules, savings=differences)


def idle_rows(arms):
    for arm, data in arms.items():
        ledger = data["ledgers"]["idle"]
        ms = ledger["time_ms"]
        for unit in [*sorted(ledger["owners_uJ"]), "cluster"]:
            total, leakage = powers(ledger, unit)
            yield dict(arm=arm, unit=unit, ticks=ledger["steps"], ms=ms,
                       dynamic_mW=total-leakage, leakage_mW=leakage, idle_mW=total,
                       dynamic_uJ=(total-leakage)*ms, leakage_uJ=leakage*ms, sample_uJ=total*ms)


def write(output, arms):
    tables = compare(arms)
    tables["idle"] = list(idle_rows(arms))
    output.mkdir()
    for name, rows in tables.items():
        with (output / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    technology.save(output / "ledgers.json", arms)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ARMS_BY_NAME:
        parser.add_argument("--" + name, type=Path, nargs=2, required=True, metavar=("EVENTS", "PRICES"))
    parser.add_argument("--banks", type=Path, required=True, help="Shared authenticated bank model")
    parser.add_argument("--output", type=Path, required=True, help="New comparison directory")
    parser.add_argument("--saif-only", action="store_true", help="Reproduce the historical control")
    args = parser.parse_args()
    write(args.output, {name: read_arm(name, *getattr(args, name), args.banks,
                                      saif_only=args.saif_only) for name in ARMS_BY_NAME})
