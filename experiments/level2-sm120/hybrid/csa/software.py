"""Replay the CSA fit, predict software variants and score held-out intervals."""

from copy import deepcopy
from hashlib import sha256
from importlib import import_module
from math import isfinite
from pathlib import Path
from statistics import mean, median
import sys
from uuid import UUID

# The experiment owns the E4 archive format and validation dependencies.
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
try:
    from model.hybrid.workloads.csa.software import CLOCK, CONTEXTS, OPT, group_index, predict
    from model.hybrid.workloads.csa import baseline as csa
    e4 = import_module("experiments.level2-sm120.e04-validation.rtx5090.csa.evaluate")
    check_boundary = import_module("experiments.level2-sm120.hybrid.csa.functional").check_boundary
finally:
    sys.path.pop(0)

oracle = e4.oracle


def _mapping_card(root, card):
    """Fit an independent sensitivity on a private copy of the checked card."""
    alternative = deepcopy(card)
    controls = root / "map-matpool/artifacts/data/controls"
    e4.calibrate_mapping(alternative, controls)
    return alternative


def _transfer_validation(root, card):
    """Apply unmodified Q2048 rates to the post-preparation seed-1009 controls."""
    controls = root / "map-matpool/artifacts/data/controls"
    cases = {}
    for k in (96, 384):
        for rows in (768, 1280):
            stem = f"b32-h{k}k-q{rows}"
            record = e4.read(controls / f"{stem}.json")
            oracle.validate_reference(record, map_control=True)
            if (record["length"], record["rows_per_request"], record["seed"]) != (1024*k, rows, 1009):
                raise ValueError("Mismatched independent control")
            observed = oracle.timings(record["marked"], ["index", "count_and_map", "attention",
                                                        "index_to_output"])
            work = csa.dispatch(32, rows, k * 1024)
            times = {}
            for g in csa.post_prepare(work, 32*rows):
                cycles = csa.service_cycles(g, card)
                times[g.phase] = times.get(g.phase, 0) + cycles
            times["index_to_output"] = sum(times.values())
            cases[stem] = _errors({n: t/csa.MHz for n, t in times.items()},
                                  {n: median(series) for n, series in observed.items()})
            cases[stem]["assumed_empty_exact"] = work["route"] == "long"
    return cases


def _series(record):
    samples = record["samples_ms"]
    if len(samples) != 21 or not all(type(t) in (int, float) and isfinite(t) and t > 0 for t in samples):
        raise ValueError("Expected 21 positive CUDA event samples")
    mid = median(samples)
    mad = median(abs(t - mid) for t in samples)
    if (mid, mad) != (record["median_ms"], record["mad_ms"]):
        raise ValueError("Invalid event summary")
    return mid


def _control(data, identity, full, *, marked=False):
    if data["identity"] != identity or data["environment"]["verified_sources"] != oracle.SOURCES:
        raise ValueError("Stock control workload mismatch")
    check_boundary(data, full, marked=marked)
    if data["expected_lse_sha256"] != data["actual_lse_sha256"] or len(data["actual_lse_sha256"]) != 64:
        raise ValueError("Stock LSE mismatch")
    results = data["results"]
    if len(data["graph_order"]) != 21 or any(
            sorted(order) != sorted(results) for order in data["graph_order"]):
        raise ValueError("Incomplete paired control")
    measured = {}
    for name, record in results.items():
        if record["correct"] is not True or record["occupancy"] != 1:
            raise ValueError(f"Unverified stock control {name}")
        measured[name] = _series(record)
    before, after = results["stock"], results[OPT]
    delta = median(a - b for a, b in zip(after["samples_ms"], before["samples_ms"], strict=True))
    if delta != after["minus_stock"]["median_ms"]:
        raise ValueError("Invalid paired stock delta")
    return dict(stock_ms=measured["stock"], optimized_ms=measured[OPT], paired_delta_ms=delta,
                fastest_measured=min(measured, key=measured.get), candidates_ms=measured,
                mad_ms={name: results[name]["mad_ms"] for name in ("stock", OPT)})


def _errors(predicted, observed):
    diff = {key: predicted[key] - value for key, value in observed.items()}
    return dict(predicted_us={k: predicted[k] for k in observed}, native_median_us=observed,
                signed_error_us=diff, absolute_error_us={k: abs(t) for k, t in diff.items()},
                signed_error_pct={k: 100 * t / observed[k] for k, t in diff.items() if observed[k]})


def _cancellation(errors):
    gross = sum(abs(t) for t in errors)
    net = sum(errors)
    return dict(sum_absolute_us=gross, net_us=net, cancelled_us=(gross - abs(net)) / 2)


def _board_uuid(record):
    env = record.get("environment")
    value = env.get("uuid") if isinstance(env, dict) else None
    if not isinstance(value, str) or not value.lower().startswith("gpu-"):
        raise ValueError("Missing or invalid B0 GPU UUID")
    try:
        device = UUID(value[4:])
    except ValueError as exc:
        raise ValueError("Invalid B0 GPU UUID") from exc
    if not device.int or value.lower() != f"gpu-{device}":
        raise ValueError("Invalid B0 GPU UUID")
    return f"GPU-{device}"


def _check_boards(fresh, archive):
    """Each sweep must cover all contexts on one distinct physical RTX 5090."""
    def board(records):
        if records.keys() != set(CONTEXTS):
            raise ValueError("Incomplete B0 board sweep")
        devices = {_board_uuid(record) for record in records.values()}
        if len(devices) != 1:
            raise ValueError("B0 sweep spans multiple GPUs")
        return devices.pop()

    if board(fresh) == board(archive):
        raise ValueError("B0 validation requires two distinct GPU UUIDs")


def _score(prediction, reference):
    report = oracle.compare(prediction, reference)
    report.update(_errors(report["predicted_us"], report["native_median_us"]))
    stages = report["signed_error_us"]
    report["cancellation"] = _cancellation([stages[k] for k in oracle.STAGES])
    for label in ("predicted", "native_median"):
        report[label + "_bottleneck"] = max(oracle.STAGES, key=report[label + "_us"].get)
    return report


def _index_profile(prediction, modeled, profile, native_index_us):
    launches = prediction["launches"]
    _, expected = csa.plan(1024, prediction["identity"]["length"])
    records = e4.kernels(profile)
    e4.match(expected, records)
    # Charge each exposed start-to-start interval once, as in E4 calibration.
    gaps = [b[3] - a[3] for a, b in zip(records, records[1:])]
    if min(gaps) <= 0:
        raise ValueError("Unordered index exposure")
    groups = group_index(launches[:-1], gaps)
    measured = {n: native_index_us * t / sum(groups.values()) for n, t in groups.items()}
    errors = _errors({n: t / csa.MHz for n, t in modeled.items()}, measured)
    errors["cancellation"] = _cancellation(errors["signed_error_us"].values())
    errors["grids"] = len(records)
    errors["profile_sha256"] = sha256(profile.read_bytes()).hexdigest()
    return errors


def _summary(reports, gates):
    rows = [reports[k] for k in CONTEXTS]
    errors = {k: [abs(r["signed_error_pct"][k]) for r in rows] for k in rows[0]["signed_error_pct"]}
    ratios = {}
    for span in gates:
        ratios[span] = []
        for left, right in zip(rows, rows[1:]):
            model = right["predicted_us"][span] / left["predicted_us"][span]
            native = right["native_median_us"][span] / left["native_median_us"][span]
            ratios[span].append(dict(native=native, model=model, signed_error_pct=100*(model/native-1)))
    return dict(mape_pct={k: mean(v) for k, v in errors.items()},
                max_abs_error_pct={k: max(v) for k, v in errors.items()},
                adjacent_context_ratios=ratios, passed=all(max(errors[k]) <= 10 for k in gates),
                gates=list(gates))


def _marked_index(data, full):
    check_boundary(full, True)
    _control(data, full["identity"], True, marked=True)
    if any(data[k] != full[k] for k in ("stock_build_sha256", "capture_sha256", "actual_lse_sha256")):
        raise ValueError("Marked B1 does not reproduce the reference fixture")
    intervals = {}
    for name, arm in data["results"].items():
        index = arm["index_to_output"]
        intervals[name] = _series(index)
        if any(t >= u for t, u in zip(index["samples_ms"], arm["samples_ms"], strict=True)):
            raise ValueError("Index interval must be inside the marked graph")
    return intervals[OPT]


def components(root, loop):
    """Read only untimed traces and paired frozen-ID calibration controls."""
    traces, controls, records = {}, {}, {}
    for k in CONTEXTS:
        traces[k] = e4.read(root / "traces" / f"b32-h{k}k-q1024.json")
        records[k] = e4.read(loop / f"fair03/artifacts/data/h{k}/stock.json")
        controls[k] = _control(records[k], traces[k]["identity"], False)
    return traces, controls, records


def evaluate(e4_root, loop, marked=None, *, verified_card):
    """Score the software estimates using a separately verified Q2048 card."""
    root, loop = Path(e4_root), Path(loop)
    card = verified_card
    map_card = _mapping_card(root, card)
    traces, controls, records = components(root, loop)
    predictions = predict(card, traces, controls, map_card)

    # Validation starts here. Neither native full-graph file is read by the fit.
    def sweep(folder):
        return {k: e4.read(folder / f"b32-h{k}k-q1024.json") for k in CONTEXTS}

    fresh_records = sweep(root / "matpool/artifacts/data/native")
    archive_records = sweep(root / "matrix/e1")
    _check_boards(fresh_records, archive_records)
    cases = {}
    for k, case in predictions.items():
        prediction = case["prediction"]
        b1 = case["B1"]
        stem = f"b32-h{k}k-q1024"
        fresh = _score(prediction, fresh_records[k])
        archive = _score(prediction, archive_records[k])
        profile = _index_profile(prediction, case["index_breakdown"],
                                 root / "matrix/profiles" / f"e1-{stem}.sqlite.gz",
                                 archive["native_median_us"]["index"])
        full = e4.read(loop / f"fair04/artifacts/data/h{k}/stock.json")
        if any(full[key] != records[k][key] for key in
               ("stock_build_sha256", "capture_sha256", "actual_lse_sha256")):
            raise ValueError("Consumer and full graph controls do not match")
        measured = _control(full, prediction["identity"], True)
        reference = fresh["native_median_us"]
        native = dict(B0=round(CLOCK * measured["stock_ms"]), B1=round(CLOCK * measured["optimized_ms"]),
                      complete=round(csa.MHz * reference["complete"]),
                      index_to_output=round(csa.MHz * reference["index_to_output"]))
        b1_reference = {"complete": measured["optimized_ms"] * 1000}
        if marked is not None:
            data = e4.read(Path(marked) / f"h{k}/stock.json")
            b1_reference["index_to_output"] = 1000 * _marked_index(data, full)
            native["B1_index_to_output"] = round(csa.MHz * b1_reference["index_to_output"])
        b1_test = _errors({n: b1[n] / csa.MHz for n in b1_reference}, b1_reference)
        if marked is not None:
            b1_test["index_capture"] = {name: data[name] for name in
                                        ("environment", "capture_sha256", "stock_build_sha256",
                                         "test_sha256", "index_boundary")}
        b1_test["passed"] = all(abs(x) <= 10 for x in b1_test["signed_error_pct"].values())
        diagnostic = dict(
            fresh=fresh, archive=archive, B1=b1_test, index_profile=profile,
            qk_source=prediction["estimated_edges"]["qk_source"],
            fallback_rows=prediction["work"]["fallback_rows"],
            visible_scores=prediction["work"]["visible_scores"],
            consumer=controls[k], full=measured, transfer_contexts=[j for j in CONTEXTS if j != k],
            consumer_validation=_errors({"consumer": b1["consumer"] / csa.MHz},
                                        {"consumer": controls[k]["optimized_ms"] * 1000}),
            b1_index_proxy_us=reference["index_to_output"] + 1000 * controls[k]["paired_delta_ms"],
            shared_index_error_us=fresh["signed_error_us"]["index"],
        )
        diagnostic["B1_component_cancellation"] = _cancellation([
            fresh["signed_error_us"]["prepare"], fresh["signed_error_us"]["index"],
            diagnostic["consumer_validation"]["signed_error_us"]["consumer"]])
        cases[k] = dict(B0=case["B0"], B1=b1, alternatives=case["alternatives"], native=native,
                        index_breakdown=case["index_breakdown"], diagnostics=diagnostic)

    validation = {name: _summary({k: case["diagnostics"][name] for k, case in cases.items()}, gates)
                  for name, gates in (("fresh", oracle.GATES), ("archive", oracle.GATES),
                                      ("B1", oracle.GATES if marked is not None else ("complete",)))}
    validation["passed"] = all(v["passed"] for v in validation.values())
    validation["B1_marked_available"] = marked is not None
    validation["retrospective"] = True
    validation["seed_1009_transfer"] = _transfer_validation(root, card)
    return dict(cases=cases, validation=validation, core_mhz=csa.MHz,
                calibration=dict(sources=card["sources"], anchors=card["anchors"],
                                 map_control=map_card["map_control"]))
