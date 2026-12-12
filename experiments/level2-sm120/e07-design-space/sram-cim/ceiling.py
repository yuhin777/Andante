"""Compare complete-request service with ideal overlap at matched concurrency.

Read only local E5 confirmation data. The extra bandwidth offers, producer
clocks and dispatch cost are scenarios. No counter is inferred from timing.
"""

import argparse
import csv
from dataclasses import asdict, replace
import json
from math import ceil, isfinite
from pathlib import Path
from statistics import median

from model.sm120.frontend.prefill import CIM_PROFILES, PROFILES, visible
from model.sm120.predict import ensure_engine_binary
from model.sm120.prefill import (
    Board, Delivery, Demand, LENGTHS, ROWS, Scenario, frame_ends, simulate, tiles,
)


def validate(records):
    expected = {(p, n, s) for p in PROFILES for n in LENGTHS for s in (200000, 300000, 400000)}
    keys = {(r["name"], r["length"], r["offset"]) for r in records}
    if keys != expected or len(keys) != len(records):
        raise ValueError("Expected all five profiles and three input offsets at each length")
    for n in LENGTHS:
        batches = {r["batch"] for r in records if r["length"] == n}
        if len(batches) != 1 or next(iter(batches)) <= 1:
            raise ValueError("Require common active request counts at each length")
    for r in records:
        if not all(isfinite(r[k]) and r[k] > 0 for k in
                   ("prepare", "convert", "attention", "native_rows_s", "high")):
            raise ValueError("Nonpositive or nonfinite service")


def collect(root):
    """Read the already audited E5 confirmation and verify the service join."""
    board = Board(**json.loads((root / "calibration.json").read_text())["board"])
    records = []
    with (root / "scored/by-input.csv").open() as f:
        for row in csv.DictReader(f):
            name, length = row["profile"], int(row["length"])
            offset, batch = int(row["offset"]), int(row["B"])
            data = json.loads((root / row["raw"] / "run.json").read_text())
            key = (name, length, offset)
            if (data["tier"] != "confirm" or data["rows"] != ROWS
                    or key != (data["workload"], data["context"], data["seed_offset"])
                    or data["device"]["sms"] != board.sms or batch <= 1):
                raise ValueError(f"Unexpected confirmation cell {key}")
            one, = (case for case in data["cases"] if case["batch"] == 1)
            full, = (case for case in data["cases"] if case["batch"] == batch)
            prep = [s for s in one["samples"] if s["arm"] == "serial"]
            rates = [full["rows_per_window"][-1] * 1e6 / s["window_us"][-1]
                     for s in full["samples"] if s["arm"] == row["steady_policy"]]
            convert = median(data["conversion"]["samples_us"])
            if (not (one["verified"] and full["verified"] and full["steady"]
                     and data["conversion"]["verified"])
                    or len(prep) != 21 or len(rates) != 21
                    or median(rates) != float(row["steady_rows_s"])
                    or convert != float(row["conversion_us"])):
                raise ValueError(f"Inconsistent measurements for {key}")
            records.append(dict(name=name, length=length, offset=offset, batch=batch,
                                native_rows_s=median(rates), high=float(row["steady_rows_s_high"]),
                                prepare=median(s["first_qk_us"] for s in prep), convert=convert,
                                attention=median(s["map_attention_us"] for s in prep)))
    validate(records)
    return dict(board=asdict(board), records=records)


def point(board, mhz, bandwidth):
    def scale(clocks):
        return ceil(clocks * mhz / board.mhz)
    return replace(board, mhz=mhz, launch=scale(board.launch), credits=160,
                   l2_cycles=scale(board.l2_cycles), dram_cycles=scale(board.dram_cycles),
                   l2_gbps=board.l2_gbps * bandwidth, dram_gbps=board.dram_gbps * bandwidth)


def geometry(profile, length):
    """Full traffic, including every GLM tail and every CSA head pass in tiles()."""
    frontier = range(length - ROWS + 1, length + 1)
    total = sum(visible(profile, n, n // 4 if profile.name == "csa" else None)
                for n in frontier)
    visits = {"csa": 640, "glm": 2048}
    # The cold scenario uses visits exclusively. One distinct entry is a lower bound.
    per_tile = visits[profile.name] * profile.rows + (12 if profile.name == "glm" else 0)
    return total * profile.heads / 16, [Demand(1, per_tile)] * (ROWS // profile.rows)


def study(inputs):
    validate(inputs["records"])
    base = Board(**inputs["board"])
    engine = ensure_engine_binary()
    # Name, indexer MHz, link scale, native service scale, prep offer as a
    # fraction of unscaled external service, and extra consumer service penalty.
    cases = (("light", 2407, 1, 1, .25, 1), ("nominal", 2407, 1, 1, .50, 1),
             ("busy", 2407, 1, 1, 1., 1), ("pressure", 2220, .90, 1.05, .50, 1),
             ("consumer", 2407, 1, 1, .50, 1.20),
             ("uncapped", 2407, 1, 1, .50, 1), ("half", 2407, 1, 1, .50, 1))
    for name, profile in CIM_PROFILES.items():
        for label, freq, bw, slow, share, grid in cases:
            board = point(base, freq, bw)
            scenario = Scenario(label, cold=True, consumer_scale=slow * grid)
            ends = frame_ends(profile, 8192, board.dram_cycles, board.credits)
            for length in LENGTHS:
                work, demand = geometry(profile, length)
                records, counts = tiles(profile, length, demand, board, scenario, ends)
                # Keep the reference ceiling at one engine on every SM,
                # including the half-width deployment control.
                dot = work / (board.sms * freq)
                cap = profile.heads * length // 262144
                producers = {"uncapped": board.sms, "half": cap // 2}.get(label, cap)
                actual_dot = work / (producers * freq)
                for d in inputs["records"]:
                    if (d["name"], d["length"]) != (name, length):
                        continue
                    rate = d["high"] if label == "pressure" else d["native_rows_s"]
                    native = ROWS * 1e6 / rate
                    setup = d["prepare"] + d["convert"]
                    prep_bytes = setup * share * base.dram_gbps * 1000
                    setup *= slow
                    attn = d["attention"] * slow * grid
                    # Full external traffic. No benefit for cache reuse or in-array matching.
                    capacity = board.dram_gbps * 1000
                    scan_time = counts["scan_offer_bytes"] / capacity
                    gather_time = counts["consumer_offer_bytes"] / capacity
                    memory = scan_time + gather_time + prep_bytes / capacity
                    # Keep the ideal at unpenalized full-grid consumer service.
                    ideal = max(dot, setup + d["attention"] * slow)
                    prep_floor = max(setup, prep_bytes / capacity)

                    def evaluate(overlap, prefetch):
                        delivery = Delivery(1., 1., ready_rows=ROWS, fit_solo_waves=True,
                                            request_local=True, producers=producers,
                                            prepare_us=setup if prefetch else 0,
                                            prepare_bytes=prep_bytes if prefetch else 0)
                        run = simulate(engine, board, scenario, profile, records, d["attention"],
                                       batch=d["batch"], overlap=overlap, warm=4, epochs=32,
                                       delivery=delivery)
                        # The finite window can borrow work from adjacent requests.
                        # Apply the steady capacity floors before the dispatch allowance.
                        raw = ROWS * 1e6 / run["rows_per_s"]
                        if not prefetch:
                            raw += prep_floor
                            floor = prep_floor + max(actual_dot, attn, scan_time + gather_time)
                        elif not overlap:
                            floor = prep_floor + max(actual_dot, scan_time) + max(attn, gather_time)
                        else:
                            floor = max(actual_dot, setup + attn, memory)
                        return 32 + max(raw, floor), max(0., floor - raw), run

                    duration, correction, run = evaluate(True, True)
                    serial, _, _ = evaluate(False, True)
                    separate, _, _ = evaluate(True, False)
                    yield dict(profile=name, length=length, offset=d["offset"], batch=d["batch"],
                               scenario=label, native_us=native, prep_us=setup, consumer_us=attn,
                               producers=producers, dot_us=dot, deployed_dot_us=actual_dot,
                               memory_us=memory, ideal_us=ideal, estimated_us=duration,
                               serial_us=serial, separate_setup_us=separate, correction_us=correction,
                               ceiling=native / ideal, speedup=native / duration,
                               attainment=ideal / duration, slack90_us=ideal / .90 - duration,
                               vs_serial=serial / duration, scan_bubbles=counts["bubbles"],
                               slots=run["peak_slots"], overlap=run["concurrent_cycles"] / run["cycles"],
                               pressure=run["pressure_cycles"] / run["cycles"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--collect", type=Path, help="Local E5 confirmation directory")
    source.add_argument("--inputs", type=Path, help="Services staged by --collect")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.collect:
        data = collect(args.collect)
        with args.out.open("x") as f:
            json.dump(data, f, indent=2, allow_nan=False)
    else:
        data = json.loads(args.inputs.read_text())
        result = list(study(data))
        if len(result) != len(CIM_PROFILES) * len(LENGTHS) * 3 * 7:
            raise ValueError("Incomplete CIM matrix")
        with args.out.open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=result[0])
            writer.writeheader()
            writer.writerows(result)


if __name__ == "__main__":
    main()
