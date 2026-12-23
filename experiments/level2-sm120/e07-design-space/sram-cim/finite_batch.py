"""Reproduce the measured Native and two projected finite-batch operator arms."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from math import isclose
from pathlib import Path

import ceiling
from sm120.model.frontend.prefill import CONTINUOUS_PROFILES, GroupTrace
from sm120.model.predict import ensure_engine_binary
from sm120.model.prefill import Board, Delivery, LENGTHS, ROWS, simulate, tiles

FIXTURE = "292d308a6a45c3bcc89eae39e083379e1dba986cceba0218e47a54101517334a"
SCORES = "08917de26296f3206b1bb562514138896892d19e1a47f5c089c0aebc2a85f3d9"


def key(r):
    return r["profile"], r["length"], r["offset"]


def study(engine, base, sample, traces, scenario):
    name, n, offset = key(sample)
    b = sample["batch"]
    board = ceiling.point(base, 2730, scenario)
    mhz = board.mhz
    profile = CONTINUOUS_PROFILES[name]
    _, visits = ceiling.geometry(profile, n)
    ends = ceiling.scan_ends(profile, board.dram_cycles, board.credits)
    records, counts = tiles(profile, n, visits, board, ends, traces=traces)
    scan, gather = counts["scan_offer_bytes"], counts["consumer_offer_bytes"]
    read, kv = ceiling.external_bytes(counts, *ceiling.traffic_shares(profile, scenario))
    setup = sample["prepare_us"] + sample["conversion_us"]
    attention = sample["consumer_us"]
    delivery = Delivery(read / scan, kv / gather, board.dram_cycles + 1, setup,
                        ceiling.preparation_bytes(base, setup))
    identity = dict(profile=name, length=n, batch=b, offset=offset, scenario=scenario)
    serial, pipeline = sample["native_serial_us"], sample["native_pipeline_us"]
    native = min(serial, pipeline)
    dispatch = b * ceiling.DISPATCH_US
    memory = b * max((scan + gather) / (board.l2_gbps * 1000),
                     (read + kv) / (board.dram_gbps * 1000))
    residence = sum(t[0] + t[1] for t in records)
    # Independent lower bounds guard against vanished traffic or work.
    floor = max(memory, b * attention, b * residence / (board.sms * mhz))
    row = dict(**identity, board=sample["board"], sha256=sample["sha256"],
               native_serial_us=serial, native_pipeline_us=pipeline, native_us=native,
               native_arm="serial" if serial <= pipeline else "pipeline",
               native_model_us=b * (sample["prepare_us"] + sample["index_us"] + attention),
               prepare_us=b * sample["prepare_us"], conversion_us=b * sample["conversion_us"],
               dispatch_us=dispatch, main_floor_us=b * attention, sparse_memory_floor_us=memory,
               index_floor_us=b * residence / (board.sms * mhz), index_bytes=b * scan,
               main_bytes=b * gather, index_external_bytes=b * read, main_external_bytes=b * kv,
               merges=b * counts["merges"], stop_cycles=b * counts["stop_cycles"])

    def run(batch, overlap):
        return simulate(engine, board, profile, records, attention, batch=batch,
                        overlap=overlap, warm=0, epochs=1, delivery=delivery, batch_barrier=True)

    # A single request exercises all visibility, dispatch and drain boundaries.
    solo = run(1, True)
    if solo != run(1, False):
        raise ValueError(f"Different isolated arms for {identity}")
    row["isolated_us"] = solo["cycles"] / mhz + ceiling.DISPATCH_US
    timelines = []
    for arm in ("serial", "async"):
        result = run(b, arm == "async")
        times = result["timeline"]
        core = result["cycles"] / mhz
        sparse = core - b * setup
        if (len(times) != b or not isclose(max(t["prepared"] for t in times) / mhz, b * setup)
                or not isclose(min(t["scan"] for t in times) / mhz, b * setup)
                or not isclose(max(t["complete"] for t in times) / mhz, core)
                or result["admissions"] != b * len(records) or result["reused"]
                or result["joins"] != b or result["completed_rows"] != b * ROWS
                or sparse + 1e-8 < floor):
            raise ValueError(f"Wrong batch window or missing work for {identity} {arm}")
        if arm == "serial" and not isclose(core, b * solo["cycles"] / mhz):
            raise ValueError(f"Serial batch differs from isolated requests for {identity}")
        for request, event in enumerate(times):
            timelines.append(dict(**identity, arm=arm, request=request,
                                  **{k + "_us": v / mhz for k, v in event.items()}))
        row[arm + "_us"] = core + dispatch
        row[arm + "_sparse_us"] = sparse
        row[arm + "_speedup"] = native / (core + dispatch)
        row[arm + "_overlap_us"] = result["concurrent_cycles"] / mhz
        row[arm + "_scan_loss_us"] = result["scan_pressure"] / mhz
        row[arm + "_main_loss_us"] = result["consumer_pressure"] / mhz
    row["scheduling"] = row["serial_us"] / row["async_us"]
    return row, timelines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("scores", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    payload = args.fixture.read_bytes()
    if (args.jobs < 1 or hashlib.sha256(payload).hexdigest() != FIXTURE
            or hashlib.sha256(args.scores.read_bytes()).hexdigest() != SCORES):
        raise ValueError("Check the frozen finite-batch inputs and positive worker count")
    data = json.loads(payload)
    board = Board(**data["board"])
    samples = data["services"]
    expected = {(p, n, o) for p in CONTINUOUS_PROFILES for n in LENGTHS for o in ceiling.OFFSETS}
    if ({key(x) for x in samples} != expected or len(samples) != len(expected)
            or board.sms != 170 or len(data["traces"]) != 39):
        raise ValueError("Incomplete fixture")
    engine = ensure_engine_binary()
    shared = ceiling.group_counts(args.scores, models=CONTINUOUS_PROFILES)

    def one(pair):
        sample, scenario = pair
        p, n, o = key(sample)
        if (p, n) in shared:
            traces = shared[p, n]
        else:
            raw = data["traces"][f"{p}-{n}-{o}"]
            traces = [GroupTrace(q, tuple(m), tuple(t)) for q, m, t in raw]
        return study(engine, board, sample, traces, scenario)

    batches, timelines = [], []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for row, events in pool.map(one, ((x, s) for x in samples for s in ("nominal", "cold"))):
            batches.append(row)
            timelines.extend(events)
    args.out.mkdir()
    for name, rows in (("batches", batches), ("timelines", timelines)):
        ceiling.write_schedule(args.out / f"{name}.csv", rows)
        print(name, len(rows), flush=True)


if __name__ == "__main__":
    main()
