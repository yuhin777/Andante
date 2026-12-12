"""Revisit the eight reversals without treating every logical visit as a DRAM miss."""

from argparse import ArgumentParser
import csv
from itertools import product
import json
from pathlib import Path

from offline import curve_key, digest, make_curves
from model.sm120.frontend.prefill import PROFILES
from model.sm120.predict import ensure_engine_binary
from model.sm120.prefill import (Board, Demand, Delivery, ROWS, Scenario, interpolate,
                                 service_waves, simulate, tiles)

CASES = {"ernie": (131072, 262144), "kimi": (131072, 262144, 524288),
         "mistral": (131072, 262144, 524288)}


def budgets(scan, gather, solo_us, serial_us, dram_gbps):
    """Necessary steady-state conditions under the declared bandwidth, no overlap fit."""
    if not (scan > 0 and gather > 0 and 0 < solo_us < serial_us and dram_gbps > 0):
        raise ValueError("Invalid service or demand")
    cap = dram_gbps * 1000
    solo = min(gather, solo_us * cap)
    return dict(solo_ceiling_bytes=solo, all_gather_over_solo=gather / (solo_us * cap),
                max_scan_share_at_solo_ceiling=(serial_us * cap - solo) / scan,
                max_scan_share_without_gather=serial_us * cap / scan,
                gather_budget_at_full_scan_bytes=serial_us * cap - scan,
                gather_budget_in_solo_units=(serial_us * cap - scan) / solo)


def study(profile, length, board, native, demands, curves, engine):
    # Charge all head-group visits internally, including the repeated visits.
    # External demand is independent of the assumed delivery latency.
    case = Scenario("long_delay", cold=True)
    work, sums = tiles(profile, length, demands, board, case,
                       curves[curve_key(board, profile, case)])
    scan, gather = sums["scan_offer_bytes"], sums["consumer_offer_bytes"]
    fixed = scan - 1088 * sums["groups"]
    rest = native["rest_us"]
    limit = budgets(scan, gather, rest, native["total_us"], board.dram_gbps)
    common = dict(model=profile.name, length=length, scan_bytes=scan, nonkey_bytes=fixed,
                  gather_offer_bytes=gather, **native, **limit)
    rows = []
    full = service_waves(profile, board.sms, False)
    peak_gather = max(t[3] for t in work) * len(work)
    capacity = rest * board.dram_gbps * 1000 / peak_gather
    common_limit = min(1.0, capacity * full / service_waves(profile, board.sms, True))
    for fitted, b in product((False, True), (8, 32)):
        waves = service_waves(profile, board.sms, fitted)
        ratio = service_waves(profile, board.sms, False) / waves
        # Ensure even a full wave of the largest tile never stretches solo
        # service. A zero is an ideal limit and not a predicted miss rate.
        ext_limit = min(1.0, capacity * ratio)
        if peak_gather > rest * ratio * board.l2_gbps * 1000:
            raise ValueError("Internal demand cannot preserve standalone service")
        # Common points isolate the normalization change. Also test the
        # highest compatible traffic for the chosen normalization.
        fractions = [0, common_limit / 2, common_limit]
        if ext_limit - common_limit > 1e-12:
            fractions.append(ext_limit)
        for key_share, external in product((0, .25, .5, .75, 1), fractions):
            fraction = (fixed + key_share * (scan - fixed)) / scan
            delivery = Delivery(fraction, external, 128, fitted)
            results = {}
            for arm in ("P2", "P3"):
                results[arm] = simulate(engine, board, case, profile, work, rest, batch=b,
                                        overlap=arm == "P3", warm=4, epochs=12,
                                        delivery=delivery)["rows_per_s"]
            rows.append(dict(**common, B=b, service="waves" if fitted else "capacity",
                             solo_replay_ratio=service_waves(profile, board.sms, True) / waves,
                             key_share=key_share, gather_solo_units=external / ext_limit,
                             common_demand=int(external <= common_limit),
                             gather_external_bytes=external * gather,
                             scan_external_share=fraction, gather_external_share=delivery.gather,
                             **results, p3_over_p2=results["P3"] / results["P2"],
                             p3_over_serial_proxy=results["P3"] * native["total_us"] / (ROWS * 1e6)))
    return rows


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--calibration", type=Path, required=True)
    cli.add_argument("--footprints", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--workers", type=int, choices=range(1, 17), default=1)
    args = cli.parse_args()
    engine = ensure_engine_binary()
    paths = dict(engine=engine, calibration=args.calibration, footprints=args.footprints)
    hashes = {k: digest(p) for k, p in paths.items()}
    data = json.loads(args.calibration.read_bytes())
    footprints = json.loads(args.footprints.read_bytes())
    board = Board(**data["board"])
    curves = make_curves(board, args.workers)
    combined = []
    summaries = []
    for m, lengths in CASES.items():
        for n in lengths:
            print(m, n, flush=True)
            demands = [Demand(**x) for x in footprints[m][str(n)]["tiles"]]
            native = interpolate(data["anchors"][m], n)
            records = study(PROFILES[m], n, board, native, demands, curves, engine)
            combined.extend(records)
            # Endpoints and middle values are sensitivity scenarios, not bounds
            # on real hardware. Report every tested point in the accompanying CSV.
            summary = dict(records[0])
            for key in list(summary)[list(summary).index("B"):]:
                del summary[key]
            for b in (8, 32):
                values = [r["p3_over_serial_proxy"] for r in records if r["B"] == b]
                summary[f"min_B{b}"] = min(values)
                summary[f"max_B{b}"] = max(values)
                summary[f"reversal_B{b}"] = int(min(values) <= 1 < max(values))
            summaries.append(summary)
    if hashes != {k: digest(p) for k, p in paths.items()}:
        raise RuntimeError("Inputs changed during simulation")
    args.out.mkdir(parents=True)
    for filename, rows in (("grid", combined), ("thresholds", summaries)):
        with (args.out / (filename + ".csv")).open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    with (args.out / "inputs.json").open("x") as f:
        json.dump(dict(hashes=hashes, board=vars(board), pairs=len(combined),
                       scope="retrospective serial proxy, independent external demand stress"), f, indent=2)


if __name__ == "__main__":
    main()
