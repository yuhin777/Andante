"""Replay the historical E7 study and optionally complete the four-length matrix."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from statistics import median
import sys

import ceiling
from compare import BATCH, compare_cell
from sm120.model.frontend.prefill import CIM_PROFILES, CONTINUOUS_PROFILES, GroupTrace, group_traces
from sm120.model.prefill import Board, ROWS, tiles

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "contention"))
sys.path.append(str(Path(__file__).resolve().parents[2] / "e05-operator/prefill/native"))
from extension import BATCHES, FIXTURES, NEW_SHAPES, ORIGINAL, check_geometry, check_trace, numeric_request

# Packed FP8 KV is stored as bytes. The BF16 consumer has four 32-head passes.
ADDITIONS = {m: (n, FIXTURES[m].heads, FIXTURES[m].kv) for m, n in ORIGINAL.items()}
NOMINAL_MHZ = 2730


def check_fixture(data, *, new=False):
    name, length, offset = data["workload"], data["context"], data["seed_offset"]
    key = name, length, offset
    device = data["device"]
    f = check_geometry(data)
    allowed = NEW_SHAPES if new else ORIGINAL.items()
    if offset not in ceiling.OFFSETS or (name, length) not in allowed:
        raise ValueError(f"Unexpected E5 workload or context for {key}")
    batch = BATCHES[length]
    seed = 713 if name == "csa" else 20261210
    if (device["gpu"] != "NVIDIA GeForce RTX 5090" or device["sms"] != 170
            or device["sm"] != [12, 0] or data["tier"] != "confirm" or data["rows"] != ROWS
            or data["counts"] != [1, batch] or data["spare"] != "one"
            or len(data["requests"]) != batch + 1 or data.get("capacity_stop")
            or data["request_pool"] != "cyclic_private_prefixes"):
        raise ValueError(f"Unexpected E5 confirmation or device for {key}")
    for i, q in enumerate(data["requests"]):
        if ((q["workload"], q["context"], q["seed"]) != (name, length, seed + offset + i * 97)
                or q["checked_sha256"] != q["results_sha256"] or not numeric_request(q, f)):
            raise ValueError(f"Unverified request {i} for {key}")
    if data["ids"]["sha256"] != data["requests"][0]["ids_sha256"]:
        raise ValueError(f"Request-zero ID mismatch for {key}")
    return key


def captured(data):
    """Request zero has independent FP32 scores and actual stop positions for each tile."""
    traces = [GroupTrace(n, tuple(merged), tuple(tails)) for n, merged, tails in data["trace"]]
    stops = data["stops"]
    if (len(traces) != ROWS // CIM_PROFILES[data["workload"]].rows or len(stops) != len(traces)
            or any(len(s) != t.pauses for s, t in zip(stops, traces, strict=True))):
        raise ValueError("Incomplete per-tile replay")
    return traces, stops


def audit_inputs(paths):
    """Require the full fixed-B E5 reports, including their development freezes."""
    audits = {}
    for path in paths:
        audit = json.loads(path.read_bytes())
        name = audit["model"]
        if (name not in ADDITIONS or name in audits or not audit.get("freeze_sha256")
                or (audit["steady"], audit["stages"], audit["batch"]) != ("pipeline", "serial", BATCH)
                or tuple(audit["offsets"]) != ceiling.OFFSETS):
            raise ValueError("Unexpected E5 audit, policy or offset roster")
        length = ADDITIONS[name][0]
        if set(audit["records"]) != {f"{o}/{length}" for o in (0, 100000, *ceiling.OFFSETS)}:
            raise ValueError(f"Incomplete E5 report for {name}")
        audits[name] = audit
    if audits.keys() != ADDITIONS.keys() or len({r["uuid"] for r in audits.values()}) != 1:
        raise ValueError("Require both E5 reports from the same new RTX 5090")
    return audits


def audited_service(raw, audits, *, new=False):
    """Recompute E5 stages, rates and intervals. Bind the replay to the exact same file."""
    from dispatch import dispatch
    from evaluate import norm, summarize

    data = json.loads(raw)
    name, length, offset = key = check_fixture(data, new=new)
    batch = BATCHES[length]
    check_trace(data, check_geometry(data))
    report = audits[name]
    sealed = report["records"][f"{offset}/{length}"][name]
    uuid = data["device"]["uuid"]
    if (hashlib.sha256(raw).hexdigest() != sealed["file_sha256"] or norm(uuid) != norm(report["uuid"])
            or dispatch(data) != sealed["dispatch"]):
        raise ValueError(f"E5 digest, device or dispatch mismatch for {key}")
    one, full = data["cases"]
    for b, case in ((1, one), (batch, full)):
        if (case["batch"] != b or not case["steady"] or case["pool"] != b + 1
                or any(norm(case[s]["uuid"]) != norm(uuid) for s in ("before", "after"))
                or summarize(case, "confirm") != sealed["cells"][str(b)]):
            raise ValueError(f"Pool, telemetry or paired measurements changed for {key}")
    serial = sealed["cells"]["1"]["serial"]
    pipeline = sealed["cells"][str(batch)]["pipeline"]
    conversion = data["conversion"]
    if (not conversion["verified"] or conversion["history_bytes"] != 0
            or ceiling.duration_median(conversion["samples_us"]) != sealed["conversion_us"]):
        raise ValueError(f"Invalid recurring conversion for {key}")
    record = dict(name=name, length=length, offset=offset, batch=batch,
                  sm_mhz=ceiling.post_run_sm_mhz(full, uuid), steady_policy="pipeline",
                  native_rows_s=pipeline["rows_s"], high=pipeline["median_95"][1],
                  convert=sealed["conversion_us"], prepare=serial["first_qk_us"],
                  index=serial["index_us"], attention=serial["map_attention_us"],
                  run_sha256=sealed["file_sha256"])
    return key, record, captured(data)


def additions(paths, reports):
    audits = audit_inputs(reports)
    cells = {}
    for path in paths:
        key, record, replay = audited_service(path.read_bytes(), audits)
        if key in cells:
            raise ValueError(f"Duplicate E5 input {key}")
        cells[key] = record, replay
    expected = {(name, n, o) for name, (n, _, _) in ADDITIONS.items() for o in ceiling.OFFSETS}
    if cells.keys() != expected:
        raise ValueError("Require all six E5 confirmations")
    return cells


def matrix_inputs(root):
    """Use only complete, frozen E5 check/pilot/confirmation records for all new shapes."""
    from extension import audit
    from evaluate import norm

    config = json.loads((root / "plan.json").read_bytes())
    expected_shapes = [dict(name=m, context=n, batch=BATCHES[n]) for m, n in NEW_SHAPES]
    if (config["shapes"] != expected_shapes or tuple(config["offsets"]) != ceiling.OFFSETS
            or (config["steady"], config["stages"], config["spare"]) != ("pipeline", "serial", "one")):
        raise ValueError("E5 plan does not cover the fixed-concurrency matrix")
    cells = {}
    for name, length in NEW_SHAPES:
        directory = root / f"{name}-{length}"
        raw_report = (directory / "400000-audit.json").read_bytes()
        report = json.loads(raw_report)
        uuid = report["uuid"]
        if (not norm(uuid) or norm(uuid) != norm(config["uuid"]) or report["model"] != name
                or report["manifest"] != config["manifest"] or
                (report["steady"], report["stages"], report["batch"]) !=
                ("pipeline", "serial", BATCHES[length])):
            raise ValueError(f"Invalid measurement policy for {name}, {length}")
        seal = json.loads((directory / "freeze.json").read_bytes())
        for path in (root / "plan.json", root / "bundle/manifest.json", root / "extension.py",
                     directory / "frozen.json"):
            if hashlib.sha256(path.read_bytes()).hexdigest() != seal[str(path.relative_to(root))]:
                raise ValueError(f"Changed E5 input {path}")
        expected = audit(root / "bundle", uuid, name, directory, directory / "frozen.json",
                         directory / "confirm", context=length)
        if expected != raw_report:
            raise ValueError(f"E5 archive differs from the final audit for {name}, {length}")
        for offset in ceiling.OFFSETS:
            path = directory / "confirm" / str(offset) / str(length) / name / "run.json"
            key, record, replay = audited_service(path.read_bytes(), {name: report}, new=True)
            if key != (name, length, offset):
                raise ValueError(f"Unexpected E5 confirmation at {path}")
            record["uuid"] = uuid
            cells[key] = record, replay
    return cells


def shared(profile, scores, bounds):
    """Preserve the five-profile score replay and its shared prefix stops."""
    stops = []
    traces = group_traces(profile, scores, bounds, pauses_at=stops)
    return traces, [stops] * len(traces)


def continuous_replay(data, raw, record):
    """Join a fresh reduction to its audited request-zero fixture and old trace."""
    name, length, offset = key = record["name"], record["length"], record["offset"]
    run = json.loads(raw)
    req = run["requests"][0]
    expected = dict(workload=name, context=length, seed_offset=offset,
                    run_sha256=hashlib.sha256(raw).hexdigest(),
                    pending=CONTINUOUS_PROFILES[name].pending,
                    weights_sha256=req["weights_sha256"], hidden_sha256=req["hidden_sha256"],
                    archived_inputs_sha256=req["inputs_sha256"], ids_sha256=req["ids_sha256"],
                    selected_score_bits_sha256=req["validation"]["selected_score_bits_sha256"])
    prior = json.dumps([run["trace"], run["stops"]], separators=(",", ":")).encode()
    if (expected["run_sha256"] != record["run_sha256"]
            or data.get("continuous") is not True
            or data.get("original_trace_verified") is not True
            or data.get("original_stops_verified") is not True
            or data.get("old_trace_sha256") != hashlib.sha256(prior).hexdigest()
            or any(data.get(field) != value for field, value in expected.items())
            or data.get("inputs_match") is not True
            or data.get("replay_inputs_sha256") != req["inputs_sha256"]):
        raise ValueError(f"Continuous trace does not match the E5 confirmation for {key}")
    check_trace(data, FIXTURES[name])
    return captured(data)


def continuous_cells(args, cells):
    """Recompute all shared scores and replace each of the 39 per-offset traces."""
    dense = ceiling.group_counts(args.scores, replay=shared, models=CONTINUOUS_PROFILES)
    paths = {}
    for path in args.runs:
        data = json.loads(path.read_bytes())
        paths[data["workload"], data["context"], data["seed_offset"]] = path
    for name, n in NEW_SHAPES:
        for o in ceiling.OFFSETS:
            paths[name, n, o] = args.matrix / f"{name}-{n}/confirm/{o}/{n}/{name}/run.json"
    updated = {}
    checks = []
    for key, (record, _) in cells.items():
        name, length, offset = key
        if key in paths:
            path = args.continuous_traces / f"{name}-{length}-{offset}.json"
            raw = path.read_bytes()
            data = json.loads(raw)
            replay = continuous_replay(data, paths[key].read_bytes(), record)
            checks.append(dict(profile=name, length=length, offset=offset,
                               trace_sha256=hashlib.sha256(raw).hexdigest(),
                               **{k: v for k, v in data.items() if k not in
                                  ("workload", "context", "seed_offset", "trace", "stops")}))
        else:
            replay = dense[key[:2]]
        updated[key] = record, replay
    if len(checks) != len(paths):
        raise ValueError("Incomplete per-offset score replay")
    ceiling.write_schedule(args.out / "trace-checks.csv", checks)
    return updated


def contention(engine, board, record, replay, reference, settings, *, models=CIM_PROFILES):
    import impact

    name, length = record["name"], record["length"]
    profile = models[name]
    _, visits = ceiling.geometry(profile, length)
    ends = ceiling.scan_ends(profile, board.dram_cycles, board.credits)
    traces, stops = replay
    records, counts = tiles(profile, length, visits, board, ends, traces=traces)
    shape = impact.segmented(profile, ceiling.frontiers(profile, length), traces, stops, records, counts)
    return impact.sensitivities(engine, board, shape, record, reference, settings)


def offset_rates(board, record, scenarios):
    """Expose misses of the native error tolerance as well as the nominal projections."""
    if record["steady_policy"] != "pipeline" or set(scenarios) != set(ceiling.CASES):
        raise ValueError("Expected a measured pipeline and every v4 control")
    nominal = scenarios["nominal"]
    row = compare_cell(board, record, nominal)
    row.update(run_sha256=record.get("run_sha256", ""), native_high_rows_s=record["high"],
               observed_sm_mhz=record["sm_mhz"], serialized=nominal["native_us"] / nominal["serial_us"])
    row["serialized_rows_s"] = ROWS * 1e6 / nominal["serial_us"]
    for label, case in scenarios.items():
        row[label] = case["speedup"]
        if label != "nominal":
            row[label + "_rows_s"] = ROWS * 1e6 / case["estimated_us"]
    return row


def medians(rates, paired):
    """Take medians of paired ratios. Retain B=4 rows without B=8 contention transfers."""
    groups = {}
    for row in rates:
        groups.setdefault((row["profile"], row["length"]), []).append(row)
    result = []
    for (name, length), group in groups.items():
        if sorted(r["offset"] for r in group) != list(ceiling.OFFSETS):
            raise ValueError("Missing or duplicate input offsets")
        batch, = {r["batch"] for r in group}
        row = dict(profile=name, length=length, batch=batch,
                   max_abs_error_pct=max(r["absolute_error_pct"] for r in group))
        row["within_5pct"] = row["max_abs_error_pct"] <= 5
        traced = name in ADDITIONS or (name, length) in NEW_SHAPES
        row["trace"] = "request zero per offset" if traced else "shared by shape"
        for field in ("native_rows_s", "estimate_rows_s", "andante_rows_s", *ceiling.CASES, "serialized"):
            row[field] = median(r[field] for r in group)
        for label in (*ceiling.CASES, "serialized"):
            if label != "nominal":
                row[label + "_rows_s"] = median(r[label + "_rows_s"] for r in group)
        transfer = "CSA transfer" if name == "csa" else "cross-workload CSA transfer"
        row["contention"] = transfer if batch == BATCH else None
        for label in ("ideal", "evidence", "adverse"):
            for field in (label + "_speedup", label + "_rows_s"):
                row[field] = (median(paired[name, length, r["offset"]][field] for r in group)
                              if batch == BATCH else None)
        result.append(row)
    return result


def main():
    import impact

    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("inputs", "scores", "reference", "h64", "h32", "engine", "out"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--audits", nargs=2, required=True, type=Path, help="Final E5 extension reports")
    parser.add_argument("--runs", nargs=6, required=True, type=Path, help="Six audited E5 run.json files")
    parser.add_argument("--matrix", type=Path, help="Verified E5 tree for the eleven additional shapes")
    parser.add_argument("--expanded-reference", type=Path, help="Archived 510-row schedule.csv")
    parser.add_argument("--continuous-traces", type=Path, help="New per-offset traces from replay_scores.py")
    parser.add_argument("--baseline-schedule", type=Path, help="Original full matrix schedule.csv")
    parser.add_argument("--jobs", type=int, default=1, help="Parallel independent B=8 replays")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.matrix and not args.expanded_reference:
        parser.error("--matrix requires --expanded-reference")
    if (bool(args.continuous_traces) != bool(args.baseline_schedule)
            or (args.continuous_traces and not args.matrix)):
        parser.error("Continuous issue requires --matrix, --continuous-traces and --baseline-schedule")
    inputs = json.loads(args.inputs.read_text())
    base = Board(**inputs["board"])
    if base.sms != 170 or ceiling.validate(inputs["records"]) != NOMINAL_MHZ:
        raise ValueError("Expected the original 170-SM calibration and 2730 MHz nominal point")
    board = ceiling.point(base, NOMINAL_MHZ, "nominal")
    settings = impact.parameters(args.h64, args.h32)
    extra = additions(args.runs, args.audits)
    old = ceiling.group_counts(args.scores, replay=shared)
    cells = {}
    for r in inputs["records"]:
        key = r["name"], r["length"], r["offset"]
        if r["batch"] != BATCHES[r["length"]]:
            raise ValueError(f"Unexpected historical batch for {key}")
        cells[key] = r, old[key[:2]]
    args.out.mkdir()
    schedule = list(ceiling.study(inputs, {k: v[0] for k, v in old.items()}))
    prior = args.out / "reference.csv"
    ceiling.write_schedule(prior, schedule)
    if prior.read_bytes() != args.reference.read_bytes():
        raise ValueError("Original v4 schedule changed")
    print(f"Reproduced {len(schedule)} original schedules byte for byte.", flush=True)

    def append(records):
        for key, (record, replay) in sorted(records.items()):
            schedule.extend(ceiling.schedule(base, NOMINAL_MHZ, [record], {key[:2]: replay[0]},
                                             profiles=[key[0]], lengths=[key[1]]))
            cells[key] = record, replay

    append(extra)
    if args.expanded_reference:
        prior = args.out / "expanded-reference.csv"
        ceiling.write_schedule(prior, schedule)
        if prior.read_bytes() != args.expanded_reference.read_bytes():
            raise ValueError("Original seven-profile schedule changed")
        print(f"Reproduced {len(schedule)} expanded schedules byte for byte.", flush=True)
    if args.matrix:
        new = matrix_inputs(args.matrix)
        append(new)
        expected = {(p, n, o) for p in CIM_PROFILES for n in BATCHES for o in ceiling.OFFSETS}
        if cells.keys() != expected:
            raise ValueError("Incomplete four-length study")
        ceiling.write_schedule(args.out / "new-services.csv", [record for record, _ in new.values()])
    models = CIM_PROFILES
    if args.continuous_traces:
        baseline = args.out / "baseline-schedule.csv"
        ceiling.write_schedule(baseline, schedule)
        if baseline.read_bytes() != args.baseline_schedule.read_bytes():
            raise ValueError("Full four-length baseline changed")
        print(f"Reproduced all {len(schedule)} baseline schedules byte for byte.", flush=True)
        models = CONTINUOUS_PROFILES
        cells = continuous_cells(args, cells)
        # Preserve historical row order and share the same score streams
        # only for the original five-profile, three-length sweep.
        samples = {key[:2]: replay[0] for key, (_, replay) in cells.items()
                   if key[0] in ceiling.REFERENCE_PROFILES and key[1] in ceiling.LENGTHS}
        schedule = list(ceiling.study(inputs, samples, models=models))
        for key, (record, replay) in cells.items():
            if key[:2] not in samples:
                schedule.extend(ceiling.schedule(base, NOMINAL_MHZ, [record], {key[:2]: replay[0]},
                                                 profiles=[key[0]], lengths=[key[1]], models=models))
    schedules = {k: {} for k in cells}
    for row in schedule:
        schedules[row["profile"], row["length"], row["offset"]][row["scenario"]] = row
    if len(schedule) != len(cells) * len(ceiling.CASES):
        raise ValueError("Incomplete or duplicated schedule")
    rates = [offset_rates(board, cells[k][0], scenarios) for k, scenarios in schedules.items()]
    ceiling.write_schedule(args.out / "schedule.csv", schedule)
    ceiling.write_schedule(args.out / "rates.csv", rates)

    def run_one(key):
        record, replay = cells[key]
        return key, contention(args.engine.resolve(), board, record, replay, schedules[key]["nominal"],
                               settings, models=models)

    paired, details = {}, []
    keys = [key for key, (record, _) in cells.items() if record["batch"] == BATCH]
    # Each engine has a private plan and statistics file. Keep the archive order.
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        for key, cases in pool.map(run_one, keys):
            paired[key] = dict(length=key[1], **impact.paired(cases))
            details.extend(dict(length=key[1], **case) for case in cases.values())
            print(f"Checked contention for {key}", flush=True)
    for label, rows in (("parameters", list(settings.values())), ("service", details),
                        ("by-offset", list(paired.values())), ("medians", medians(rates, paired))):
        ceiling.write_schedule(args.out / f"{label}.csv", rows)


if __name__ == "__main__":
    main()
