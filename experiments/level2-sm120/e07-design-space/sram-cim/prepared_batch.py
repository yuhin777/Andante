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
from statistics import median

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


# Across the original confirmations, hash the sorted (profile, length,
# offset, request-zero prepared input digest, request-zero winner digest).
REQUEST_ZERO = "2017365ac96097ce6b24fc9c571ea4e01db2322075e3441fe47bc430ddd93d20"


def positive(x):
    return type(x) in (int, float) and isfinite(x) and x > 0


def calibrated(sample, raw):
    """Use only verified B=1 serial Main and layout-copy samples as service."""
    name = sample["profile"]
    b = sample["batch"]
    device = raw["device"]
    if (raw["schema"] != "sm120.prepared.v1" or raw["boundary"] != "prepared_sparse"
            or raw["tier"] != "confirm" or raw["rows"] != ROWS
            or (raw["workload"], raw["context"], raw["seed_offset"]) != key(sample)
            or device["sms"] != 170 or device["gpu"] != "NVIDIA GeForce RTX 5090"
            or not device["uuid"] or len(raw["requests"]) != b
            or raw["counts"] != [1, b] or len(raw["cases"]) != 2):
        raise ValueError(f"Unexpected prepared confirmation for {key(sample)}")
    main = []
    pairs = {(i, arm) for i in range(21) for arm in ("serial", "pipeline")}
    for count, case in zip((1, b), raw["cases"], strict=True):
        rows = case["samples"]
        if (case["batch"] != count or case["finite_rows"] != count * ROWS
                or case["verified"] is not True or case["inputs_verified"] is not True
                or case["pairs"] != 21 or len(rows) != 42
                or {(r["pair"], r["arm"]) for r in rows} != pairs
                or any(not positive(r["unmarked_us"]) for r in rows)):
            raise ValueError(f"Invalid B={count} prepared window for {key(sample)}")
        if count == 1:
            for r in rows:
                if r["arm"] == "serial":
                    index, consumer, total = r["index_us"], r["map_attention_us"], r["marked_us"]
                    if not all(map(positive, (index, consumer, total))) or abs(index + consumer - total) > .5:
                        raise ValueError(f"Inconsistent B=1 stage times for {key(sample)}")
                    main.append(consumer)
    copy = raw["conversion"]
    profile = CONTINUOUS_PROFILES[name]
    q, suffix = adapter_bytes(profile)
    expected = dict(query_bytes=q, append_bytes=suffix, rows=ROWS, heads=profile.heads,
                    appended_keys=suffix // 68, logical_read_bytes=q + suffix,
                    logical_write_bytes=q + suffix, history_bytes=0, map_bytes=0,
                    implementation="five preallocated byte copies")
    if (copy["verified"] is not True or copy["requantize"] is not False
            or any(copy[k] != v for k, v in expected.items())
            or len(copy["samples_us"]) != 21 or not all(map(positive, copy["samples_us"]))):
        raise ValueError(f"Invalid prepared layout conversion for {key(sample)}")
    return median(main), median(copy["samples_us"])


def load_services(root, samples):
    """Bind the entire frozen matrix to a single prepared-input collection."""
    services, fingerprints = [], []
    for sample in samples:
        name, n, offset = key(sample)
        payload = (root / "confirmed" / str(offset) / str(n) / name / "run.json").read_bytes()
        raw = json.loads(payload)
        main, conversion = calibrated(sample, raw)
        first = raw["requests"][0]
        fingerprints.append((name, n, offset, first["inputs_sha256"], first["ids_sha256"]))
        services.append(dict(sample, consumer_us=main, conversion_us=conversion,
                             board=raw["device"]["uuid"], sha256=hashlib.sha256(payload).hexdigest(),
                             trace_board=sample["board"], trace_sha256=sample["sha256"]))
    if len({x["board"] for x in services}) != 1:
        raise ValueError("Expected one calibration device for the prepared matrix")
    data = json.dumps(sorted(fingerprints), separators=(",", ":")).encode()
    if hashlib.sha256(data).hexdigest() != REQUEST_ZERO:
        raise ValueError("Prepared inputs or winners differ from the frozen confirmations")
    return services


def study(engine, base, sample, traces, scenario, *, sweep=False):
    name, n, offset = key(sample)
    profile = CONTINUOUS_PROFILES[name]
    attention, conversion = sample["consumer_us"], sample["conversion_us"]
    if (scenario not in ("nominal", "cold") or sample["batch"] != (4 if n == 131072 else 8)
            or not all(map(positive, (attention, conversion)))):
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
    # Keep the acquisition batch on the original fixture. Each trial
    # restarts V6 so later work cannot affect a shorter batch's drain.
    sizes = range(1, 17) if sweep else (1, sample["batch"])
    for b in sizes:
        identity = dict(profile=name, length=n, batch=b, offset=offset, scenario=scenario)
        row = dict(**identity, board=sample["board"], sha256=sample["sha256"],
                   prepare_us=0, conversion_us=b * conversion, dispatch_us=b * ceiling.DISPATCH_US,
                   conversion_query_bytes=b * query, conversion_suffix_bytes=b * suffix,
                   conversion_read_bytes=b * (query + suffix), conversion_write_bytes=b * (query + suffix),
                   id_write_bytes=b * ids, id_read_bytes=b * ids, index_bytes=b * scan,
                   main_bytes=b * gather, index_external_bytes=b * read, main_external_bytes=b * kv,
                   main_floor_us=b * attention, sparse_memory_floor_us=b * memory, index_floor_us=b * index,
                   merges=b * counts["merges"], stop_cycles=b * counts["stop_cycles"])
        if "trace_sha256" in sample:
            row.update(trace_board=sample["trace_board"], trace_sha256=sample["trace_sha256"])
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
    parser.add_argument("--native-root", type=Path,
                        help="Use the complete prepared confirmation collection under ROOT/confirmed")
    parser.add_argument("--batch-sweep", action="store_true",
                        help="Replay each B from 1 to 16 under nominal traffic")
    args = parser.parse_args()
    if args.batch_sweep and args.native_root is None:
        parser.error("--batch-sweep requires the original prepared calibration")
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
    if args.native_root is not None:
        samples = load_services(args.native_root, samples)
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
        return study(engine, board, sample, traces, scenario, sweep=args.batch_sweep)

    scenarios = ("nominal",) if args.batch_sweep else ("nominal", "cold")
    batches, timelines = [], []
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for rows, events in pool.map(one, ((x, s) for x in samples for s in scenarios)):
            batches.extend(rows)
            timelines.extend(events)
    args.out.mkdir()
    for name, rows in (("batches", batches), ("timelines", timelines)):
        ceiling.write_schedule(args.out / f"{name}.csv", rows)
        print(name, len(rows), flush=True)


if __name__ == "__main__":
    main()
