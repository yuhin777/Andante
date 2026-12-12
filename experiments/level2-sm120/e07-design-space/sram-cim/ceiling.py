"""Compare complete-request service with ideal overlap at matched concurrency.

Read only local E5 confirmation data. The extra bandwidth offers, producer
clocks and dispatch cost are scenarios. No counter is inferred from timing.
"""

import argparse
import csv
from dataclasses import asdict, replace
import json
from functools import lru_cache
from math import ceil, isfinite
from pathlib import Path
from statistics import median

from model.sm120.frontend.prefill import CIM_FOUR_ROWS, CIM_PROFILES, PROFILES, visible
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
    """All eligible dots and every consumer visit before any assumed reuse."""
    frontier = range(length - ROWS + 1, length + 1)
    total = sum(visible(profile, n, n // 4 if profile.name == "csa" else None)
                for n in frontier)
    visits = {"csa": 640, "glm": 2048, "ernie": 2176, "kimi": 2048, "mistral": 2048}
    r = profile.rows
    # The cold path in tiles() uses visits, including all head passes. Each
    # complete group of four GLM rows also has 0 + 1 + 2 + 3 tail tokens.
    per_tile = r * visits[profile.name] + (6 * (r // 4) if profile.name == "glm" else 0)
    return total * profile.heads // 16, [Demand(1, per_tile)] * (ROWS // r)


# Fixed traffic targets, with a full-external control. The same consumer
# improvement must also be available to the native reference.
CASES = ("nominal", "unpaced", "cold", "pressure", "busy", "fast", "four_rows", "pair", "quad")


@lru_cache(maxsize=24)
def scan_ends(profile, latency, credits):
    return frame_ends(profile, profile.max_entries // 16, latency, credits)


def study(inputs):
    validate(inputs["records"])
    base = Board(**inputs["board"])
    if base.sms != 170:
        raise ValueError("Expected the 170-SM reference board")
    engine = ensure_engine_binary()
    for name, target in CIM_PROFILES.items():
        for label in CASES:
            pressure = label == "pressure"
            freq, bw, slow = (2220, .90, 1.05) if pressure else (2407, 1., 1.)
            profile = CIM_FOUR_ROWS[name] if label == "four_rows" else target
            board = point(base, freq, bw)
            if profile.rows == 4:
                board = replace(board, credits=320)
            # Only index keys and repeated BF16 KV reads get traffic discounts.
            key_share = {"pair": .50, "quad": .25}.get(label, .375)
            if label == "cold" or profile.k == 512:
                key_share = 1.
            repeated = name in ("kimi", "ernie")
            kv_share = .4 if repeated and label != "cold" else 1.
            keep = .75 if repeated and label == "fast" else 1.
            scenario = Scenario(label, cold=True, consumer_scale=slow * keep)
            ends = scan_ends(profile, board.dram_cycles, board.credits)
            for length in LENGTHS:
                work, demand = geometry(profile, length)
                records, counts = tiles(profile, length, demand, board, scenario, ends)
                dot = work / (board.sms * freq)
                inputs_at_length = [d for d in inputs["records"]
                                    if (d["name"], d["length"]) == (name, length)]
                # One software limit per shape, shared across all input offsets.
                # Let scans finish slightly ahead of the native service interval.
                budget = median(d["prepare"] + d["convert"] + d["attention"]
                                for d in inputs_at_length)
                width = 8 * ceil(1.05 * work / (2407 * budget * 8))
                producers = board.sms if label == "unpaced" else min(board.sms, width)
                scan = counts["scan_offer_bytes"]
                gather = counts["consumer_offer_bytes"]
                scan_ext = scan - (1 - key_share) * counts["key_bytes"]
                gather_ext = gather - (1 - kv_share) * counts["kv_bytes"]
                link = board.l2_gbps * 1000
                dram = board.dram_gbps * 1000
                for d in inputs_at_length:
                    rate = d["high"] if pressure else d["native_rows_s"]
                    native = ROWS * 1e6 / rate - (1 - keep) * d["attention"]
                    setup = d["prepare"] + d["convert"]
                    prep_bytes = setup * (1 if label == "busy" else .50) * base.dram_gbps * 1000
                    setup *= slow
                    attn = d["attention"] * slow * keep
                    l2_time = (scan + gather + prep_bytes) / link
                    dram_time = (scan_ext + gather_ext + prep_bytes) / dram
                    memory = max(l2_time, dram_time)
                    # An all-SM ideal independent of pacing, cache hits and tail waste.
                    ideal = max(dot, setup + attn)
                    prep_floor = max(setup, prep_bytes / dram)

                    def evaluate(overlap, prefetch):
                        # The serialized arm can fill every SM, even when software
                        # paces scans to leave room for a concurrent native grid.
                        active = producers if overlap else board.sms
                        delivery = Delivery(scan_ext / scan, gather_ext / gather,
                                            ready_rows=ROWS, fit_solo_waves=True,
                                            request_local=True, producers=active,
                                            prepare_us=setup if prefetch else 0,
                                            prepare_bytes=prep_bytes if prefetch else 0)
                        run = simulate(engine, board, scenario, profile, records, d["attention"],
                                       batch=d["batch"], overlap=overlap, warm=4, epochs=32,
                                       delivery=delivery)
                        # The finite window can borrow work from adjacent requests.
                        raw = ROWS * 1e6 / run["rows_per_s"]
                        if not prefetch:
                            raw += prep_floor
                            floor = prep_floor + max(work / (active * freq), attn,
                                                     (scan + gather) / link,
                                                     (scan_ext + gather_ext) / dram)
                        elif not overlap:
                            serial_dot = work / (min(active, len(records)) * freq)
                            floor = (prep_floor + max(serial_dot, scan / link, scan_ext / dram)
                                     + max(attn, gather / link, gather_ext / dram))
                        else:
                            floor = max(work / (active * freq), setup + attn, memory)
                        return 32 + max(raw, floor), max(0., floor - raw), run

                    duration, correction, run = evaluate(True, True)
                    serial, _, _ = evaluate(False, True)
                    separate, _, _ = evaluate(True, False)
                    yield dict(profile=name, length=length, offset=d["offset"], batch=d["batch"],
                               scenario=label, native_us=native, prep_us=setup, consumer_us=attn,
                               rows=profile.rows, producers=producers, peak_scans=run["peak_scans"],
                               mean_scans=run["scan_cycles"] / run["cycles"],
                               key_share=key_share, kv_share=kv_share,
                               key_bytes=counts["key_bytes"], kv_bytes=counts["kv_bytes"],
                               scan_ext=scan_ext, gather_ext=gather_ext, prep_bytes=prep_bytes,
                               dot_us=dot, paced_dot_us=work / (producers * freq),
                               l2_us=l2_time, dram_us=dram_time, memory_us=memory,
                               ideal_us=ideal, estimated_us=duration, serial_us=serial,
                               separate_setup_us=separate, correction_us=correction,
                               ceiling=native / ideal, speedup=native / duration,
                               link_ceiling=native / max(ideal, memory),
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
        if len(result) != len(CIM_PROFILES) * len(LENGTHS) * 3 * len(CASES):
            raise ValueError("Incomplete CIM matrix")
        with args.out.open("x", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=result[0])
            writer.writeheader()
            writer.writerows(result)


if __name__ == "__main__":
    main()
