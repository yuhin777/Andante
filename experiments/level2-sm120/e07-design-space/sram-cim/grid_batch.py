"""V7 prepared grid replay. Keep the V6 record and its original driver intact."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import replace
import hashlib
import json
from math import isclose, isfinite
from pathlib import Path

import ceiling
from finite_batch import FIXTURE, SCORES, key
from prepared_batch import adapter_bytes, load_services
from sm120.model.frontend.prefill import CONTINUOUS_PROFILES, GroupTrace
from sm120.model.predict import ensure_engine_binary
from sm120.model.prefill import Board, Delivery, Grid, LENGTHS, ROWS, simulate, tiles


def equal(a, b):
    if not isclose(a, b, rel_tol=1e-9, abs_tol=1e-6):
        raise ValueError(f"Service or conservation mismatch: {a} vs {b}")


def physical(board, t, l2, dram):
    """Feasible traffic at the target's measured isolated service.

    Counter transfers are observations on a proxy board. Project an infeasible
    observation to the largest feasible load, retaining both the raw bytes and
    the discrepancy. Never stretch the target calibration to fit a proxy.
    """
    if not all(isfinite(v) and v > 0 for v in (t, l2, dram)) or dram > l2:
        raise ValueError("Invalid physical counter transfer")
    return min(l2, board.l2_gbps * 1000 * t), min(dram, board.dram_gbps * 1000 * t)


def replay(engine, board, sample, traces, proxy, controls, pair, quad, sensitivity):
    name, n, offset = key(sample)
    profile = CONTINUOUS_PROFILES[name]
    mhz = board.mhz
    attention = sample["consumer_us"]
    if proxy["sha256"] != sample["sha256"]:
        raise ValueError("Different solo input calibration")
    raw_l2, raw_dram = (float(proxy[k]) for k in ("l2_bytes", "dram_bytes"))
    l2, dram = physical(board, attention, raw_l2, raw_dram)
    _, visits = ceiling.geometry(profile, n)
    ends = ceiling.scan_ends(profile, board.dram_cycles, board.credits)
    raw, counts = tiles(profile, n, visits, board, ends, traces=traces)
    query, suffix = adapter_bytes(profile)
    ids = ROWS * profile.k * 4
    kbytes = counts["key_bytes"]
    scan = query + kbytes + ids
    equal(scan, counts["scan_offer_bytes"])
    records, detail = [], []
    for i, (body, publication, offered, _) in enumerate(raw):
        records.append((body, publication, offered - ids // len(raw), l2 / len(raw)))
        detail.append(dict(workload=name, context=n, offset=offset, tile=i, body=body,
                           retirement=publication, read_bytes=records[-1][2]))
    spans = [r[0] + r[1] for r in raw]
    index = sum(spans) / (board.sms * mhz)
    read = query + kbytes * pair + ids
    memory = max((scan + l2) / (board.l2_gbps * 1000), (read + dram) / (board.dram_gbps * 1000))
    joins = board.dram_cycles + 1
    batches, events, probes = [], [], []

    def execute(batch, overlap, share=pair, priority=0, *, transfer=False):
        ingress, external = (raw_l2, raw_dram) if transfer else (l2, dram)
        demand = [(a, b, c, ingress / len(records)) for a, b, c, _ in records] if transfer else records
        delivery = Delivery((query + kbytes * share) / (scan - ids), external / ingress, joins)
        run = simulate(engine, board, profile, demand, attention, batch=batch, overlap=overlap,
                       warm=0, epochs=1, batch_barrier=True, delivery=delivery,
                       grid=Grid(ids // len(raw), board.dram_cycles, priority))
        if (run["peak_l2"] > 1 + 1e-9 or run["peak_dram"] > 1 + 1e-9 or run["reused"]
                or run["completed_rows"] != ROWS * batch or run["joins"] != batch
                or run["admissions"] != batch * len(raw) or run["prep_pressure"]):
            raise ValueError("Grid exceeded capacity or ownership")
        for k, v in dict(scan_l2=scan - ids, scan_dram=query + kbytes * share,
                         main_l2=ingress, main_dram=external, stores=ids).items():
            equal(run[k], batch * v)
        if not transfer:
            equal(run["main_alone"], 0)
        equal(run["scan_pressure"], run["scan_alone"] + run["scan_joint"])
        equal(run["consumer_pressure"], run["main_joint"] + run["main_alone"])
        timeline = run["timeline"]
        equal(max(t["complete"] for t in timeline), run["cycles"])
        equal(sum(t["complete"] - t["consume"] for t in timeline) / mhz,
              batch * attention + run["consumer_pressure"] / mhz)
        if not overlap or batch == 1:
            equal(run["main_joint"], 0)
            equal(run["scan_joint"], 0)
        return run

    for b in range(1, 17):
        identity = dict(profile=name, length=n, batch=b, offset=offset, scenario="nominal")
        control = controls[b]
        row = dict(**identity, l2_gbps=board.l2_gbps, dram_gbps=board.dram_gbps, model_version="V7", board=sample["board"], sha256=sample["sha256"],
                   trace_board=sample["trace_board"], trace_sha256=sample["trace_sha256"],
                   prepare_us=0, conversion_us=0, dispatch_us=control["chain_us"],
                   submit_only_us=control["submit_us"], fallback_conversion_us=b * sample["conversion_us"],
                   conversion_query_bytes=0, conversion_suffix_bytes=0,
                   conversion_read_bytes=0, conversion_write_bytes=0,
                   index_query_bytes=b * query, append_bytes=b * suffix, id_write_bytes=b * ids,
                   id_read_bytes=b * ids, index_bytes=b * scan, main_bytes=b * l2,
                   main_logical_bytes=b * counts["consumer_offer_bytes"],
                   index_external_bytes=b * read, main_external_bytes=b * dram,
                   proxy_l2_bytes=b * raw_l2, proxy_dram_bytes=b * raw_dram,
                   l2_excess_bytes=b * (raw_l2 - l2), dram_excess_bytes=b * (raw_dram - dram),
                   key_external_share=pair, main_floor_us=b * attention, sparse_memory_floor_us=b * memory,
                   index_floor_us=b * index, tile_min_cycles=min(spans), tile_max_cycles=max(spans),
                   merges=b * counts["merges"], stop_cycles=b * counts["stop_cycles"],
                   tile_launch_cycles=b * len(records) * board.launch, join_cycles=b * joins,
                   visibility_cycles_per_tile=board.dram_cycles)
        for arm in ("serial", "async"):
            run = execute(b, arm == "async")
            core = run["cycles"] / mhz
            if core + 1e-8 < b * max(memory, attention, index):
                raise ValueError("Resource floor violation")
            for i, t in enumerate(run["timeline"]):
                events.append(dict(**identity, arm=arm, request=i,
                                   **{k + "_us": v / mhz for k, v in t.items()}))
            row[arm + "_core_us"] = core
            row[arm + "_us"] = core + row["dispatch_us"]
            row[arm + "_overlap_us"] = run["concurrent_cycles"] / mhz
            row[arm + "_scan_loss_us"] = run["scan_pressure"] / mhz
            row[arm + "_main_loss_us"] = run["consumer_pressure"] / mhz
            row[arm + "_main_busy_us"] = b * attention + row[arm + "_main_loss_us"]
            row[arm + "_index_to_visible_us"] = max(t["visible"] for t in run["timeline"]) / mhz
            row[arm + "_first_us"] = min(t["complete"] for t in run["timeline"]) / mhz
            row[arm + "_scan_utilization"] = run["scan_cycles"] / (board.sms * run["cycles"])
            for k in ("scan_alone", "main_alone", "scan_joint", "main_joint", "l2_busy", "dram_busy",
                      "peak_l2", "peak_dram", "peak_scans", "scan_cycles", "stores", "scan_l2",
                      "scan_dram", "main_l2", "main_dram"):
                row[arm + "_" + k] = run[k]
        if b == 1:
            equal(row["serial_us"], row["async_us"])
        else:
            equal(row["serial_core_us"], b * batches[0]["serial_core_us"])
        row["scheduling"] = row["serial_us"] / row["async_us"]
        batches.append(row)
        if sensitivity and b in (sample["batch"], 16):
            for label, share, order in (("scan_first", pair, 1), ("main_first", pair, 2),
                                        ("four_neighbors", quad, 0), ("unadjusted_proxy", pair, 0)):
                alt = execute(b, True, share, order, transfer=label == "unadjusted_proxy")
                probes.append(dict(**identity, policy=label, key_external_share=share,
                                   async_us=alt["cycles"] / mhz + row["dispatch_us"],
                                   nominal_us=row["async_us"], main_alone_us=alt["main_alone"] / mhz))
    return batches, events, detail, probes


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--sensitivity", action="store_true")
    args = parser.parse_args()
    root = args.root
    payload = (root / "fixture.json").read_bytes()
    scores = root / "scores.bin"
    if (args.jobs < 1 or hashlib.sha256(payload).hexdigest() != FIXTURE
            or hashlib.sha256(scores.read_bytes()).hexdigest() != SCORES):
        raise ValueError("Unverified services or scores")
    data = json.loads(payload)
    board = ceiling.point(Board(**data["board"]), 2730, "nominal")
    rates = read(root / "ports.csv")
    ports = {r["port"]: float(r["gbps"]) for r in rates}
    if set(ports) != {"l2", "dram"} or len(rates) != 2:
        raise ValueError("Expected both isolated port measurements")
    board = replace(board, l2_gbps=ports["l2"], dram_gbps=ports["dram"])
    samples = load_services(root / "e4", data["services"])
    expected = {(p, n, o) for p in CONTINUOUS_PROFILES for n in LENGTHS for o in ceiling.OFFSETS}
    counters = read(root / "counters.csv")
    proxy = {(r["profile"], int(r["length"]), int(r["offset"])): r for r in counters}
    raw_control = read(root / "control.csv")
    controls = {int(r["batch"]): {k: float(r[k]) for k in ("submit_us", "chain_us")} for r in raw_control}
    if (set(proxy) != expected or len(counters) != len(expected) or len(samples) != len(expected)
            or {key(x) for x in samples} != expected or set(controls) != set(range(1, 17))
            or len(raw_control) != 16 or not all(0 < v < 1e6 for r in controls.values() for v in r.values())):
        raise ValueError("Invalid or incomplete calibration")
    scans = read(root / "scan.csv")

    def ratio(arm):
        rows = [int(x["dram_read"]) / int(x["l2_read"]) for x in scans if x["arm"] == arm]
        if len(rows) != 4 or not all(0 < x <= 1 for x in rows):
            raise ValueError("Invalid panel reuse capture")
        return max(rows)

    pair, quad = ratio("scan_pair"), ratio("scan_quad")
    shared = ceiling.group_counts(scores, models=CONTINUOUS_PROFILES)
    engine = ensure_engine_binary()

    def one(sample):
        p, n, o = key(sample)
        if (p, n) in shared:
            traces = shared[p, n]
        else:
            raw = data["traces"][f"{p}-{n}-{o}"]
            traces = [GroupTrace(q, tuple(m), tuple(t)) for q, m, t in raw]
        return replay(engine, board, sample, traces, proxy[key(sample)], controls, pair, quad, args.sensitivity)

    tables = [[], [], [], []]
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for result in pool.map(one, samples):
            for table, rows in zip(tables, result, strict=True):
                table.extend(rows)
    args.out.mkdir()
    for name, rows in zip(("batches", "timelines", "tiles", "sensitivity"), tables, strict=True):
        if rows:
            ceiling.write_schedule(args.out / (name + ".csv"), rows)
            print(name, len(rows), flush=True)


if __name__ == "__main__":
    main()
