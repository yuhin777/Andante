"""Run the E7 contention controls at the selected v4 operating point."""

import argparse
import csv
import json
from math import isclose
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory

from evidence import pair

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sram-cim"))
import ceiling
from compare import BATCH, KEYS, LENGTH, PROFILES, compare
from sm120.model.frontend.prefill import CIM_PROFILES, group_traces, pause_cycles, service
from sm120.model.prefill import Board, Delivery, ROWS, simulate, tiles

SCENARIOS = ("ideal", "nominal", "evidence", "adverse")


def spans(profile, bounds, trace, stops, body):
    """Split a v4 body at actual launches and pauses. Keep the startup once."""
    work = service(profile, bounds, trace=trace)
    frame = work.frame_cycles
    parts = [body - work.groups * frame - work.stall_cycles]
    last = 0
    stops = stops[:trace.pauses]
    if (len(stops) != trace.pauses
            or tuple(n for _, sizes in stops for n in sizes) != trace.merged):
        raise ValueError("Pause sizes do not match the selector trace")
    for group, merged in stops:
        if type(group) is not int or not 1 <= len(merged) <= profile.rows:
            raise ValueError("Invalid group position or paused row count")
        parts.extend(((group - last) * frame, pause_cycles(profile, merged)))
        last = group
    parts.append((work.groups - last) * frame)
    if min(parts) <= 0 or sum(parts) != body:
        raise ValueError("Invalid selector or key phase boundary")
    return " ".join(map(str, [len(parts), *parts]))


def segmented(profile, bounds, traces, stops_by_tile, records, counts):
    """Use one sequence of actual stop locations per tile."""
    phases = [spans(profile, b, t, stops, r[0])
              for b, t, stops, r in zip(bounds, traces, stops_by_tile, records, strict=True)]
    return records, counts, "\n".join(phases), profile


def shapes(board, scores):
    """Replay the same scores for every offset and inspect watermark sensitivity."""
    diagnostics = []

    def replay(profile, values, bounds):
        _, visits = ceiling.geometry(profile, LENGTH)
        ends = ceiling.scan_ends(profile, board.dram_cycles, board.credits)
        for drain in (False, True):
            stops = []
            traces = group_traces(profile, values, bounds, pauses_at=stops, drain_before_launch=drain)
            records, counts = tiles(profile, LENGTH, visits, board, ends, traces=traces)
            diagnostics.append(dict(profile=profile.name, drain_before_launch=drain,
                                    pauses=sum(t.pauses for t in traces),
                                    appends=sum(t.appends for t in traces), **counts))
            if not drain:
                shape = segmented(profile, bounds, traces, [stops] * len(traces), records, counts)
        return shape

    return ceiling.group_counts(scores, profiles=PROFILES, lengths=(LENGTH,), replay=replay), diagnostics


def check_traffic(counts, reference):
    """The aggregate memory floor cannot detect bytes shifted between clients."""
    scan, gather = ceiling.external_bytes(counts, reference["key_share"], reference["kv_share"])
    if (reference["key_bytes"] != counts["key_bytes"] or reference["kv_bytes"] != counts["kv_bytes"]
            or reference["scan_ext"] != scan or reference["gather_ext"] != gather):
        raise ValueError("Selected scan or consumer traffic differs from the replay")


def run_case(engine, board, shape, service_row, reference, scenario, params):
    name, offset = service_row["name"], service_row["offset"]
    records, counts, phases, profile = shape
    if profile.name != name:
        raise ValueError("Mismatched segmented service and native workload")
    scan, gather = counts["scan_offer_bytes"], counts["consumer_offer_bytes"]
    setup, attention = reference["prep_us"], reference["consumer_us"]
    delivery = Delivery(reference["scan_ext"] / scan, reference["gather_ext"] / gather,
                        board.dram_cycles + 1, setup, reference["prep_bytes"])
    ideal = scenario == "ideal"
    a = params.get("attention_loss", 0)
    k = 0 if scenario.endswith("_no_k") else params.get("extra_per_key_cycle", 0)
    with TemporaryDirectory() as temp:
        plan, stats = Path(temp) / "plan", Path(temp) / "stats"
        plan.write_text(f"{int(ideal)} {a} {k}\n{phases}\n")
        run = simulate(engine, board, profile, records, attention,
                       batch=BATCH, overlap=True, warm=4, epochs=32, delivery=delivery,
                       engine_args=(str(plan), str(stats)))
        s = json.loads(stats.read_text())

    cycles = run["cycles"]
    units = board.mhz * run["completed_rows"] / ROWS
    raw = cycles / units
    if (run["completed_rows"] != BATCH * 32 * ROWS or
            not isclose(s["attention"] / units, attention +
                        (s["attention_extra"] + s["pressure_attention"]) / units) or
            not isclose(s["prep"] / units, setup + s["pressure_prep"] / units)):
        raise ValueError(f"Native service accounting failed for {name}, {offset}, {scenario}")

    # In A, preparation still occupies both budgets. Only K and the
    # consumer have distinct budgets during their concurrent service.
    memory = reference["memory_us"]
    if ideal:
        prep = delivery.prepare_bytes
        memory = max((max(scan, gather) + prep) / (board.l2_gbps * 1000),
                     (max(reference["scan_ext"], reference["gather_ext"]) + prep)
                     / (board.dram_gbps * 1000))
    engine_us = sum(t[0] + t[1] for t in records) / (board.mhz * board.sms)
    floor = max(engine_us, setup + attention, memory)
    period = ceiling.DISPATCH_US + max(raw, floor)
    if not (s["key_joint"] > 0 and s["starts"] > 0):
        raise ValueError("Expected measured scan launches and K/consumer overlap")
    if scenario == "nominal":
        for actual, field in ((period, "estimated_us"), (engine_us, "engine_us"),
                              (run["scan_cycles"] / cycles, "mean_scans"),
                              (run["pressure_cycles"] / cycles, "pressure"),
                              (run["concurrent_cycles"] / cycles, "overlap"),
                              (run["joins"], "joins"), (run["peak_scans"], "peak_scans")):
            if not isclose(actual, reference[field], rel_tol=1e-9, abs_tol=1e-10):
                raise ValueError(f"Nominal mismatch for {name}, {offset}, {field}")
        # Use the original common-clock result for B, down to its last bit.
        # The segmented replay introduces additional floating-point edges.
        period = reference["estimated_us"]
    rate = ROWS * 1e6 / period
    idle = (cycles - s["attention"] - s["prep"]) / units
    return dict(profile=name, offset=offset, scenario=scenario, native_rows_s=service_row["native_rows_s"],
                period_us=period, rows_s=rate, speedup=rate / service_row["native_rows_s"],
                raw_us=raw, floor_us=floor, memory_us=memory, base_engine_us=engine_us,
                producer_us=run["scan_cycles"] / (units * board.sms),
                publication_us=sum(t[1] for t in records) / (board.mhz * board.sms),
                producer_excess_us=s["body_lost_sm"] / (units * board.sms),
                gross_k_us=s["extra_sm"] / (units * board.sms),
                prep_us=s["prep"] / units, attention_us=s["attention"] / units,
                attention_extra_us=s["attention_extra"] / units,
                attention_pressure_us=s["pressure_attention"] / units,
                prep_pressure_us=s["pressure_prep"] / units, native_idle_us=idle,
                body_joint=s["body_joint"] / cycles, key_joint=s["key_joint"] / cycles,
                attention_covered=s["key_joint"] / s["attention"],
                keys_covered=s["joint_sm"] / s["key_sm"],
                first_k_sites=s["starts"], aligned_first_k=s["aligned"] / s["starts"],
                multi_owner_joint=s["multi"] / s["key_joint"],
                over_128_joint=s["above_reference"] / s["key_joint"],
                mean_joint_sites=s["joint_sm"] / s["key_joint"],
                mean_scans=run["scan_cycles"] / cycles, peak_scans=run["peak_scans"])


def paired(cases):
    """Compute signed losses at fixed measured rows/s, before aggregation."""
    row = dict(profile=cases["ideal"]["profile"], offset=cases["ideal"]["offset"],
               native_rows_s=cases["ideal"]["native_rows_s"])
    for name in SCENARIOS:
        for key in ("rows_s", "speedup"):
            row[f"{name}_{key}"] = cases[name][key]
    for metric, to, base in (("nominal", "nominal", "ideal"), ("additional", "evidence", "nominal"),
                             ("total", "evidence", "ideal"), ("adverse", "adverse", "nominal")):
        row[metric + "_loss"] = 1 - cases[to]["speedup"] / cases[base]["speedup"]
    for name in ("evidence", "adverse"):
        on, off = cases[name], cases[name + "_no_k"]
        delta = on["period_us"] - off["period_us"]
        row[name + "_k_period_us"] = delta
        row[name + "_gross_k_us"] = on["gross_k_us"]
        row[name + "_hidden"] = 1 - delta / on["gross_k_us"] if on["gross_k_us"] else None
    return row


def parameters(h64, h32):
    settings = {}
    for heads, path, stress in ((64, h64, "sync"), (32, h32, "private")):
        data = json.loads(path.read_text())
        for name, condition in (("evidence", "random"), ("adverse", stress)):
            settings[heads, name] = pair(data, heads, condition)
    return settings


def sensitivities(engine, board, shape, service_row, reference, settings):
    """Transfer E4 parameters by index head count, holding the measured rate fixed."""
    check_traffic(shape[1], reference)
    heads = shape[3].heads
    cases = {}
    for scenario in ("nominal", "ideal", "evidence", "evidence_no_k", "adverse", "adverse_no_k"):
        params = {} if scenario in ("nominal", "ideal") else settings[
            heads, scenario.removesuffix("_no_k")]
        cases[scenario] = run_case(engine, board, shape, service_row, reference, scenario, params)
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("inputs", "scores", "selected", "h64", "h32", "engine", "out"):
        parser.add_argument("--" + arg, required=True, type=Path)
    args = parser.parse_args()
    inputs = json.loads(args.inputs.read_text())
    board = ceiling.point(Board(**inputs["board"]), ceiling.validate(inputs["records"]), "nominal")
    with args.selected.open(newline="") as f:
        selected = list(csv.DictReader(f))
    compare(inputs, selected)
    if len(selected) != len(KEYS):
        raise ValueError("Use the nine nominal rows from compare.py --save-schedule")
    refs = {}
    for row in selected:
        key = row["profile"], int(row["offset"])
        refs[key] = {k: float(v) for k, v in row.items() if k not in ("profile", "scenario")}
    services = {(r["name"], r["offset"]): r for r in inputs["records"] if r["length"] == LENGTH}

    settings = parameters(args.h64, args.h32)
    shapes_by_profile, feedback = shapes(board, args.scores)
    details, offsets = [], []
    for key in KEYS:
        name, offset = key
        shape = shapes_by_profile[name, LENGTH]
        cases = sensitivities(args.engine, board, shape, services[key], refs[key], settings)
        details.extend(cases.values())
        offsets.append(paired(cases))
        print(f"Checked {name} {offset}", flush=True)

    summary = []
    for name in PROFILES:
        group = [r for r in offsets if r["profile"] == name]
        values = {}
        for field in group[0]:
            if field in ("profile", "offset"):
                continue
            sample = [r[field] for r in group]
            values[field] = median(sample) if None not in sample else None
        summary.append(dict(profile=name, **values))
    args.out.mkdir()
    for key, rows in (("parameters", list(settings.values())), ("selector", feedback),
                      ("service", details), ("by-offset", offsets), ("medians", summary)):
        ceiling.write_schedule(args.out / (key + ".csv"), rows)


if __name__ == "__main__":
    main()
