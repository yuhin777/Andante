"""Model a finite sparse batch from prepared inputs through the last output.

Native comparisons are separate. This entry never reads a full-operator
duration, a steady rate or a preparation-stage time to calculate sparse time.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from math import isclose, isfinite
from pathlib import Path

import ceiling
from finite_batch import FIXTURE, SCORES, key
from sm120.model.frontend.prefill import CONTINUOUS_PROFILES, GroupTrace
from sm120.model.predict import ensure_engine_binary
from sm120.model.prefill import Board, Delivery, LENGTHS, ROWS, simulate, tiles


def adapter_bytes(profile):
    """One read and one write of these bytes in native/convert.py."""
    query = ROWS * (profile.heads // 16) * 1152
    suffix = ROWS // 4 if profile.name in ("glm", "csa") else ROWS
    return query, suffix // 16 * 1088


def study(engine, base, sample, traces, scenario):
    name, n, offset = key(sample)
    profile = CONTINUOUS_PROFILES[name]
    attention, conversion = sample["consumer_us"], sample["conversion_us"]
    if (scenario not in ("nominal", "cold") or sample["batch"] != (4 if n == 131072 else 8)
            or not all(isfinite(t) and t > 0 for t in (attention, conversion))):
        raise ValueError("Invalid prepared-batch service")
    board = ceiling.point(base, 2730, scenario)
    mhz = board.mhz
    _, visits = ceiling.geometry(profile, n)
    ends = ceiling.scan_ends(profile, board.dram_cycles, board.credits)
    records, counts = tiles(profile, n, visits, board, ends, traces=traces)
    scan, gather = counts["scan_offer_bytes"], counts["consumer_offer_bytes"]
    read, kv = ceiling.external_bytes(counts, *ceiling.traffic_shares(profile, scenario))
    query, suffix = adapter_bytes(profile)
    ids = ROWS * profile.k * 4
    if scan != query + counts["key_bytes"] + ids:
        raise ValueError("Unexpected producer traffic")
    # No preparation tasks or traffic. The measured byte copies run first
    # and never contend with a scan. Their elapsed time already includes I/O.
    delivery = Delivery(read / scan, kv / gather, board.dram_cycles + 1)
    memory = max((scan + gather) / (board.l2_gbps * 1000),
                 (read + kv) / (board.dram_gbps * 1000))
    index = sum(t[0] + t[1] for t in records) / (board.sms * mhz)
    batches, events = [], []
    for b in (1, sample["batch"]):
        identity = dict(profile=name, length=n, batch=b, offset=offset, scenario=scenario)
        row = dict(**identity, board=sample["board"], sha256=sample["sha256"],
                   prepare_us=0, conversion_us=b * conversion, dispatch_us=b * ceiling.DISPATCH_US,
                   conversion_query_bytes=b * query, conversion_suffix_bytes=b * suffix,
                   conversion_read_bytes=b * (query + suffix), conversion_write_bytes=b * (query + suffix),
                   id_write_bytes=b * ids, id_read_bytes=b * ids, index_bytes=b * scan,
                   main_bytes=b * gather, index_external_bytes=b * read, main_external_bytes=b * kv,
                   main_floor_us=b * attention, sparse_memory_floor_us=b * memory, index_floor_us=b * index,
                   merges=b * counts["merges"], stop_cycles=b * counts["stop_cycles"])
        for arm in ("serial", "async"):
            run = simulate(engine, board, profile, records, attention, batch=b, overlap=arm == "async",
                           warm=0, epochs=1, delivery=delivery, batch_barrier=True)
            core = run["cycles"] / mhz
            times = run["timeline"]
            if (len(times) != b or any(t["prepare"] or t["prepared"] for t in times)
                    or min(t["scan"] for t in times) != 0 or run["prep_pressure"] != 0
                    or max(t["complete"] for t in times) != run["cycles"]
                    or run["completed_rows"] != b * ROWS or run["joins"] != b
                    or run["reused"] or run["admissions"] != b * len(records)
                    or core + 1e-8 < b * max(memory, attention, index)):
                raise ValueError(f"Invalid prepared window for {identity} {arm}")
            for i, t in enumerate(times):
                events.append(dict(**identity, arm=arm, request=i,
                                   **{k + "_us": v / mhz for k, v in t.items()}))
            row[arm + "_core_us"] = core
            row[arm + "_no_copy_us"] = core + row["dispatch_us"]
            row[arm + "_us"] = row[arm + "_no_copy_us"] + row["conversion_us"]
            row[arm + "_overlap_us"] = run["concurrent_cycles"] / mhz
            row[arm + "_scan_loss_us"] = run["scan_pressure"] / mhz
            row[arm + "_main_loss_us"] = run["consumer_pressure"] / mhz
        if b == 1:
            if row["serial_us"] != row["async_us"] or row["async_overlap_us"]:
                raise ValueError("A single request cannot overlap with itself")
        elif not isclose(row["serial_us"], b * batches[0]["serial_us"], rel_tol=1e-10):
            raise ValueError("Serial execution must drain each complete request")
        row["scheduling"] = row["serial_us"] / row["async_us"]
        batches.append(row)
    return batches, events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path, help="Frozen v6 service and continuous trace fixture")
    parser.add_argument("scores", type=Path, help="Shared five-profile score stream")
    parser.add_argument("out", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    payload = args.fixture.read_bytes()
    if (args.jobs < 1 or hashlib.sha256(payload).hexdigest() != FIXTURE
            or hashlib.sha256(args.scores.read_bytes()).hexdigest() != SCORES):
        raise ValueError("Check the paired fixture, scores and positive worker count")
    data = json.loads(payload)
    board = Board(**data["board"])
    samples = data["services"]
    expected = {(p, n, o) for p in CONTINUOUS_PROFILES for n in LENGTHS for o in ceiling.OFFSETS}
    if board.sms != 170 or {key(x) for x in samples} != expected or len(samples) != len(expected):
        raise ValueError("Incomplete prepared-batch matrix")
    shared = ceiling.group_counts(args.scores, models=CONTINUOUS_PROFILES)
    engine = ensure_engine_binary()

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
        for rows, events in pool.map(one, ((x, s) for x in samples for s in ("nominal", "cold"))):
            batches.extend(rows)
            timelines.extend(events)
    args.out.mkdir()
    for name, rows in (("batches", batches), ("timelines", timelines)):
        ceiling.write_schedule(args.out / f"{name}.csv", rows)
        print(name, len(rows), flush=True)


if __name__ == "__main__":
    main()
