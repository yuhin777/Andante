"""Compare complete-request service with ideal overlap at matched concurrency.

Read only local E5 confirmation data. The extra bandwidth offers, producer
clocks and dispatch cost are scenarios. No counter is inferred from timing.
"""

import argparse
from array import array
import csv
from dataclasses import asdict, replace
import json
from functools import lru_cache
from math import ceil, isfinite
from pathlib import Path
from statistics import median
import sys

from sm120.model.frontend.dma import cim_frame_ends
from sm120.model.frontend.prefill import CIM_PROFILES, GroupTrace, group_traces, visible
from sm120.model.predict import ensure_engine_binary
from sm120.model.prefill import Board, Delivery, ROWS, simulate, tiles

# The original score file covers only the five profiles swept at all lengths.
REFERENCE_PROFILES = ("csa", "glm", "ernie", "kimi", "mistral")
LENGTHS = (131072, 262144, 524288)
OFFSETS = (200000, 300000, 400000)
DISPATCH_US = 32


def validate(records):
    """Check the service matrix and return one representative SM clock in MHz."""
    expected = {(p, n, s) for p in REFERENCE_PROFILES for n in LENGTHS for s in OFFSETS}
    keys = {(r["name"], r["length"], r["offset"]) for r in records}
    if keys != expected or len(keys) != len(records):
        raise ValueError("Expected all five profiles and three input offsets at each length")
    for n in LENGTHS:
        batches = {r["batch"] for r in records if r["length"] == n}
        if len(batches) != 1 or next(iter(batches)) <= 1:
            raise ValueError("Require common active request counts at each length")
    for r in records:
        if type(r.get("sm_mhz")) is not int or r["sm_mhz"] <= 0:
            raise ValueError("Missing or invalid sm_mhz in services. Rerun --collect with E5 telemetry.")
        if not all(isfinite(r[k]) and r[k] > 0 for k in
                   ("prepare", "convert", "attention", "native_rows_s", "high")):
            raise ValueError("Nonpositive or nonfinite service")
    return median(r["sm_mhz"] for r in records)


def post_run_sm_mhz(case, device_uuid):
    """Read the common-batch SM clock using E5's device identity convention."""
    snapshot = case.get("after") or {}
    clock = snapshot.get("clocks.sm")
    uuid = snapshot.get("uuid", "").lower().removeprefix("gpu-")
    if not uuid or uuid != device_uuid.lower().removeprefix("gpu-"):
        raise ValueError("Post-run telemetry belongs to a different device or lacks a UUID")
    if not isinstance(clock, str) or not clock.isdecimal() or int(clock) <= 0:
        raise ValueError("Expected a positive post-run SM clock in MHz")
    return int(clock)


def confirmed_samples(case, arm):
    samples = [s for s in case["samples"] if s["arm"] == arm]
    if not case["verified"] or sorted(s["pair"] for s in samples) != list(range(21)):
        raise ValueError(f"Expected 21 verified {arm} samples at B={case['batch']}")
    return samples


def duration_median(values):
    if len(values) != 21 or not all(type(v) in (int, float) and isfinite(v) and v > 0 for v in values):
        raise ValueError("Expected 21 positive finite confirmation durations")
    return median(values)


def collect(root):
    """Read the already audited E5 confirmation and verify the service join."""
    board = Board(**json.loads((root / "calibration.json").read_text())["board"])
    records = []
    devices = set()
    with (root / "scored/by-input.csv").open() as f:
        for row in csv.DictReader(f):
            name, length = row["profile"], int(row["length"])
            offset, batch = int(row["offset"]), int(row["B"])
            data = json.loads((root / row["raw"] / "run.json").read_text())
            key = (name, length, offset)
            if (data["tier"] != "confirm" or data["rows"] != ROWS
                    or key != (data["workload"], data["context"], data["seed_offset"])
                    or data["device"]["sms"] != board.sms or batch <= 1
                    or data["device"]["gpu"] != "NVIDIA GeForce RTX 5090"):
                raise ValueError(f"Unexpected confirmation cell {key}")
            devices.add(data["device"]["uuid"].lower().removeprefix("gpu-"))
            if len(devices) != 1:
                raise ValueError("Mixed RTX 5090 devices in E5 confirmation")
            one, = (case for case in data["cases"] if case["batch"] == 1)
            full, = (case for case in data["cases"] if case["batch"] == batch)
            sm_mhz = post_run_sm_mhz(full, data["device"]["uuid"])
            serial = confirmed_samples(one, "serial")
            steady = confirmed_samples(full, row["steady_policy"])
            if (not full["steady"] or full["windows"] != [8, 32]
                    or full["rows_per_window"] != [n * batch * ROWS for n in (8, 32)]
                    or any(len(s["window_us"]) != 2 for s in steady)):
                raise ValueError(f"Invalid completion windows for {key}")
            # At fixed work the reciprocal preserves the middle of 21 observations.
            window = duration_median([s["window_us"][-1] for s in steady])
            rate = full["rows_per_window"][-1] * 1e6 / window
            convert = duration_median(data["conversion"]["samples_us"])
            if (not data["conversion"]["verified"] or data["conversion"]["history_bytes"] != 0
                    or rate != float(row["steady_rows_s"])
                    or convert != float(row["conversion_us"])):
                raise ValueError(f"Inconsistent measurements for {key}")
            records.append(dict(name=name, length=length, offset=offset, batch=batch, sm_mhz=sm_mhz,
                                steady_policy=row["steady_policy"], native_rows_s=rate,
                                high=float(row["steady_rows_s_high"]), convert=convert,
                                prepare=duration_median([s["first_qk_us"] for s in serial]),
                                index=duration_median([s["index_us"] for s in serial]),
                                attention=duration_median([s["map_attention_us"] for s in serial])))
    validate(records)
    return dict(board=asdict(board), records=records)


def point(board, nominal_mhz, label):
    if label not in CASES:
        raise ValueError(f"Unknown SRAM-CIM case {label}")
    # Keep the fixed-frequency controls comparable across runs.
    mhz = {"relaxed": 1500, "half_rate": 1000, "fast_clock": 2407,
           "pressure": 1500}.get(label, nominal_mhz)
    bandwidth = .90 if label == "pressure" else 1.

    def scale(clocks):
        return ceil(clocks * mhz / board.mhz)
    return replace(board, mhz=mhz, launch=scale(board.launch), credits=136,
                   l2_cycles=scale(board.l2_cycles), dram_cycles=scale(board.dram_cycles),
                   l2_gbps=board.l2_gbps * bandwidth, dram_gbps=board.dram_gbps * bandwidth)


def geometry(profile, length):
    """All eligible dots and every consumer visit before any assumed reuse."""
    frontier = range(length - ROWS + 1, length + 1)
    total = sum(visible(profile, n, n // 4 if profile.name == "csa" else None)
                for n in frontier)
    visits = {"csa": 640, "glm": 2048, "ernie": 2176}.get(profile.name, profile.k)
    r = profile.rows
    # Each complete group of four GLM rows also has 0 + 1 + 2 + 3 tail tokens.
    per_tile = r * visits + (6 * (r // 4) if profile.name == "glm" else 0)
    return total * profile.heads // 16, [per_tile] * (ROWS // r)


# Vary the local service clock. Native service stays in measured microseconds.
CASES = ("nominal", "relaxed", "half_rate", "fast_clock", "cold", "pressure",
         "descending", "all_pass", "scalar", "split2")


def frontiers(p, length):
    bounds = [visible(p, x, x // 4 if p.name == "csa" else None)
              for x in range(length - ROWS + 1, length + 1)]
    return [bounds[i:i+p.rows] for i in range(0, ROWS, p.rows)]


def group_counts(path, *, profiles=REFERENCE_PROFILES, lengths=LENGTHS, replay=group_traces,
                 models=CIM_PROFILES):
    """Use the exact native score file, in profiles.h order."""
    if set(profiles) - set(REFERENCE_PROFILES):
        raise ValueError("This profile requires per-offset E5 score replay")
    samples = {}
    with path.open("rb") as stream:
        for name in ("glm", "csa", "ernie", "kimi", "mistral"):
            p = models[name]
            scores = []
            for _ in range(p.rows):
                row = array("f")
                row.fromfile(stream, 524288)
                if sys.byteorder != "little":
                    row.byteswap()
                scores.append(row)
            if name in profiles:
                for n in lengths:
                    samples[name, n] = replay(p, scores, frontiers(p, n))
        if stream.read(1):
            raise ValueError("Excess score data")
    return samples


def selection(profile, length, samples, label):
    if label == "descending":
        return [GroupTrace(0, (), (0,) * profile.rows)] * (ROWS // profile.rows)
    if label == "all_pass":
        return group_traces(profile, None, frontiers(profile, length))
    return samples[profile.name, length]


@lru_cache(maxsize=24)
def scan_ends(profile, latency, credits):
    return cim_frame_ends(profile, profile.max_entries // 16, latency, credits)


def traffic_shares(profile, label):
    key_share = 1. if label == "cold" or profile.k == 512 else .375
    kv_share = .4 if profile.name in ("kimi", "ernie", "dots_bf") and label != "cold" else 1.
    return key_share, kv_share


def external_bytes(counts, key_share, kv_share):
    """Apply locality only to K and KV. Keep the two client offers separate."""
    return (counts["scan_offer_bytes"] - (1 - key_share) * counts["key_bytes"],
            counts["consumer_offer_bytes"] - (1 - kv_share) * counts["kv_bytes"])


def preparation_bytes(board, setup_us):
    return setup_us * .50 * board.dram_gbps * 1000


def study(inputs, samples, *, profiles=REFERENCE_PROFILES, lengths=LENGTHS, cases=CASES,
          models=CIM_PROFILES):
    nominal_mhz = validate(inputs["records"])
    base = Board(**inputs["board"])
    yield from schedule(base, nominal_mhz, inputs["records"], samples,
                        profiles=profiles, lengths=lengths, cases=cases, models=models)


def schedule(base, nominal_mhz, services, samples, *, profiles, lengths, cases=CASES,
             models=CIM_PROFILES):
    """Schedule a validated service set sharing one score trace per shape."""
    if base.sms != 170:
        raise ValueError("Expected the 170-SM reference board")
    engine = ensure_engine_binary()
    for name in profiles:
        profile = models[name]
        for label in cases:
            # Keep scoring, input data, native service and traffic fixed.
            split_ii = {"scalar": None, "split2": 2}.get(label, 1)
            pressure = label == "pressure"
            slow = 1.05 if pressure else 1.
            board = point(base, nominal_mhz, label)
            freq = board.mhz
            key_share, kv_share = traffic_shares(profile, label)
            ends = scan_ends(profile, board.dram_cycles, board.credits)
            join_cycles = board.dram_cycles + 1
            for length in lengths:
                work, visits = geometry(profile, length)
                traces = selection(profile, length, samples, label)
                records, counts = tiles(profile, length, visits, board, ends,
                                        traces=traces, split_ii=split_ii)
                residence = sum(t[0] + t[1] for t in records)
                dot = work / (board.sms * freq)
                inputs_at_length = [d for d in services
                                    if (d["name"], d["length"]) == (name, length)]
                scan = counts["scan_offer_bytes"]
                gather = counts["consumer_offer_bytes"]
                scan_ext, gather_ext = external_bytes(counts, key_share, kv_share)
                link = board.l2_gbps * 1000
                dram = board.dram_gbps * 1000
                for d in inputs_at_length:
                    rate = d["high"] if pressure else d["native_rows_s"]
                    native = ROWS * 1e6 / rate
                    setup = d["prepare"] + d["convert"]
                    prep_bytes = preparation_bytes(base, setup)
                    setup *= slow
                    attn = d["attention"] * slow
                    l2_time = (scan + gather + prep_bytes) / link
                    dram_time = (scan_ext + gather_ext + prep_bytes) / dram
                    memory = max(l2_time, dram_time)
                    # An all-SM ideal independent of pacing, cache hits and tail waste.
                    ideal = max(dot, setup + attn)
                    prep_floor = max(setup, prep_bytes / dram)

                    def evaluate(overlap, prefetch):
                        delivery = Delivery(scan_ext / scan, gather_ext / gather, join_cycles,
                                            prepare_us=setup if prefetch else 0,
                                            prepare_bytes=prep_bytes if prefetch else 0)
                        run = simulate(engine, board, profile, records, d["attention"],
                                       batch=d["batch"], overlap=overlap, warm=4, epochs=32,
                                       delivery=delivery, consumer_scale=slow)
                        # The finite window can borrow work from adjacent requests.
                        raw = ROWS * 1e6 / run["rows_per_s"]
                        if not prefetch:
                            raw += prep_floor
                            floor = prep_floor + max(residence / (board.sms * freq), attn,
                                                     (scan + gather) / link,
                                                     (scan_ext + gather_ext) / dram)
                        elif not overlap:
                            serial_dot = residence / (min(board.sms, len(records)) * freq)
                            floor = (prep_floor + max(serial_dot, scan / link, scan_ext / dram)
                                     + join_cycles / freq + max(attn, gather / link, gather_ext / dram))
                        else:
                            floor = max(residence / (board.sms * freq), setup + attn, memory)
                        return DISPATCH_US + max(raw, floor), max(0., floor - raw), run

                    duration, correction, run = evaluate(True, True)
                    serial, _, _ = evaluate(False, True)
                    separate, _, _ = evaluate(True, False)
                    yield dict(profile=name, length=length, offset=d["offset"], batch=d["batch"],
                               scenario=label, native_us=native, prep_us=setup, consumer_us=attn,
                               rows=profile.rows, producers=board.sms, peak_scans=run["peak_scans"],
                               mean_scans=run["scan_cycles"] / run["cycles"],
                               key_share=key_share, kv_share=kv_share,
                               key_bytes=counts["key_bytes"], kv_bytes=counts["kv_bytes"],
                               scan_ext=scan_ext, gather_ext=gather_ext, prep_bytes=prep_bytes,
                               mhz=freq, dot_us=dot, engine_us=residence / (board.sms * freq),
                               merges=counts["merges"], join_cycles=join_cycles,
                               joins=run["joins"], pauses=sum(t.pauses for t in traces),
                               appends=sum(t.appends for t in traces),
                               stop_cycles=counts["stop_cycles"], drain_cycles=counts["drain_cycles"],
                               dma_wait=counts["dma_wait"],
                               l2_us=l2_time, dram_us=dram_time, memory_us=memory,
                               ideal_us=ideal, estimated_us=duration, serial_us=serial,
                               separate_setup_us=separate, correction_us=correction,
                               ceiling=native / ideal, speedup=native / duration,
                               link_ceiling=native / max(ideal, memory),
                               attainment=ideal / duration, slack90_us=ideal / .90 - duration,
                               vs_serial=serial / duration,
                               slots=run["peak_slots"], overlap=run["concurrent_cycles"] / run["cycles"],
                               pressure=run["pressure_cycles"] / run["cycles"])


def write_schedule(path, rows):
    with path.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--collect", type=Path, help="Local E5 confirmation directory")
    source.add_argument("--inputs", type=Path, help="Services staged by --collect")
    parser.add_argument("--replay", type=Path, help="Directory with scores.bin")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.collect:
        data = collect(args.collect)
        with args.out.open("x") as f:
            json.dump(data, f, indent=2, allow_nan=False)
    else:
        data = json.loads(args.inputs.read_text())
        if not args.replay:
            parser.error("--inputs requires --replay from the native run")
        result = list(study(data, group_counts(args.replay / "scores.bin")))
        if len(result) != len(REFERENCE_PROFILES) * len(LENGTHS) * len(OFFSETS) * len(CASES):
            raise ValueError("Incomplete CIM matrix")
        write_schedule(args.out, result)


if __name__ == "__main__":
    main()
