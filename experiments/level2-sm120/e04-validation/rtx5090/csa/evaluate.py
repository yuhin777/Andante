"""Fit Q2048 service rates, predict Q1024, then compare to independent E1 records."""

import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import runpy
import sqlite3
from statistics import median
import sys
import tempfile

if __package__:
    from .anchors import anchors
    from . import oracle
    from model.rtx5090.csa import baseline
else:
    from anchors import anchors
    import oracle

    sys.path.insert(0, str(Path(__file__).resolve().parents[5] / "model/rtx5090/csa"))
    import baseline


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, allow_nan=False, indent=2)
        f.write("\n")


def kernels(profile):
    raw = gzip.decompress(profile.read_bytes())
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "profile.sqlite"
        db.write_bytes(raw)
        conn = sqlite3.connect(f"{db.as_uri()}?immutable=1", uri=True)
        try:
            return list(conn.execute("""
                SELECT s.value, gridX*gridY*gridZ, blockX*blockY*blockZ, k.start, k.end
                FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName = s.id
                ORDER BY k.start
            """))
        finally:
            conn.close()


def match(schedule, records):
    for g, (name, ctas, threads, start, end) in zip(schedule, records, strict=True):
        if (g.kernel, g.ctas, g.threads) != (name, ctas, threads) or start >= end:
            raise ValueError(f"Unexpected graph activity at {g.name}")


def rates(matrix):
    """Use only the larger query count. No attention durations enter this fit."""
    samples = defaultdict(list)
    sources = {}
    for k in baseline.TRAIN_K:
        stem = f"b32-h{k}k-q2048"
        native = matrix / "e1" / f"{stem}.json"
        profile = matrix / "profiles" / f"e1-{stem}.sqlite.gz"
        point = read(native)
        identity = oracle.validate_reference(point)
        if (identity["batch"], identity["rows_per_request"], identity["length"]) != (32, 2048, k * 1024):
            raise ValueError(f"Unexpected calibration input {native}")
        for path in (native, profile):
            sources[path.name] = sha256(path.read_bytes()).hexdigest()
        _, schedule = baseline.plan(2048, k * 1024)
        rec = kernels(profile)
        match(schedule, rec)
        # Charge each exposed start-to-start interval once. PDL can overlap
        # two device activities, so summing their durations overcounts work.
        gaps = [b[3] - a[3] for a, b in zip(rec, rec[1:])]
        if min(gaps) <= 0:
            raise ValueError("Ambiguous PDL activity order")
        exposure = defaultdict(int)
        for g, gap in zip(schedule[:-1], gaps, strict=True):
            exposure[g.phase] += gap
        us = oracle.timings(point["marked"], exposure)
        for g, gap, record in zip(schedule[:-1], gaps, rec[:-1], strict=True):
            # An active EXACT is orders of magnitude longer than dispatch.
            # Keep this fit restricted to the empty-queue fast path.
            if g.name == "exact" and record[4] - record[3] > 5000:
                raise ValueError("Unexpected active EXACT in training data")
            phase_cycles = median(us[g.phase]) * baseline.MHz
            samples[g.name].append(phase_cycles * gap / exposure[g.phase] / g.units)
    return dict(training_rows=2048, training_k=list(baseline.TRAIN_K), core_mhz=baseline.MHz,
                sources=sources, cycles_per_unit={k: median(v) for k, v in samples.items()})


def calibrate_mapping(card, controls):
    """Interpolate one count-and-map cost across independent query counts."""
    samples = defaultdict(list)
    for k in (96, 384):
        for rows in (768, 1280):
            path = controls / f"b32-h{k}k-q{rows}.json"
            record = read(path)
            ident = oracle.validate_reference(record, map_control=True)
            if (ident["length"], ident["rows_per_request"]) != (k * 1024, rows):
                raise ValueError(f"Wrong map control {path}")
            card["sources"][path.name] = sha256(path.read_bytes()).hexdigest()
            series = oracle.timings(record["marked"], ["count_and_map"])
            samples[rows].append(median(series["count_and_map"]))
    # Q1024 is the midpoint. Preserve the Q2048 profile's count/map split.
    midpoint = (median(samples[768]) + median(samples[1280])) / 2
    rates = card["cycles_per_unit"]
    factor = midpoint * baseline.MHz / (32 * 1024 * (rates["count_ids"] + rates["map_batch"]))
    card["map_control"] = dict(rows=[768, 1280], history_k=[96, 384], seed=1009, scale=factor)
    for name in ("count_ids", "map_batch"):
        rates[name] *= factor


def validated_anchors(joined, q84, q86, holdout):
    intervals = anchors(joined, q84, q86)
    checker = Path(__file__).resolve().parents[1] / "rtx5090-joint/score-release-q1.py"
    check = runpy.run_path(str(checker))["score"]
    for n, directory in ((84, q84), (86, q86)):
        native = holdout / f"ref-q{n}"
        result = check(directory, native / "bf16.bin", native / "lse.bin", n,
                       holdout / "manifest.json", shared_word_service=True)
        if not result["numerics_pass"] or not result["launcher_pass"]:
            raise ValueError(f"Invalid raw attention output for Q{n}")
    return intervals


def score(predictions, references, profiles=None):
    result = {}
    for k in baseline.CONTEXTS:
        stem = f"b32-h{k}k-q1024"
        pred = read(predictions / f"{stem}.json")
        ref = read(references / f"{stem}.json")
        if (ref["batch"], ref["rows_per_request"], ref["length"]) != (32, 1024, k * 1024):
            raise ValueError(f"Unexpected held-out case {stem}")
        result[stem] = oracle.compare(pred, ref)
        if profiles is not None:
            profile = profiles / f"e1-{stem}.sqlite.gz"
            _, schedule = baseline.plan(1024, k * 1024)
            match(schedule, kernels(profile))
            for grid, modeled in zip(schedule, pred["launches"], strict=True):
                if (grid.phase, grid.name, grid.ctas, grid.units) != (
                        modeled["phase"], modeled["name"], modeled["ctas"], modeled["units"]):
                    raise ValueError(f"Prediction differs from the verified schedule at {grid.name}")
            result[stem]["profile"] = dict(grids=len(schedule), sha256=sha256(profile.read_bytes()).hexdigest())
    ratios = {}
    for span in oracle.GATES:
        points = list(result.values())
        for low, high in zip(points, points[1:]):
            native = high["native_median_us"][span] / low["native_median_us"][span]
            model = high["predicted_us"][span] / low["predicted_us"][span]
            ratios.setdefault(span, []).append(dict(native=native, model=model,
                                                     signed_error_pct=100 * (model / native - 1)))
    passed = all(x["passed"] for x in result.values())
    mape = {k: sum(abs(r["signed_error_pct"][k]) for r in result.values()) / len(result)
            for k in oracle.INTERVALS}
    return dict(cases=result, adjacent_context_ratios=ratios, mape_pct=mape, passed=passed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("fit")
    for name in ("matrix", "joined", "q84", "q86", "holdout", "output"):
        fit.add_argument(name, type=Path)
    fit.add_argument("--map-controls", type=Path, help="Optional independent Q768 and Q1280 sweeps")
    predict = sub.add_parser("predict")
    for name in ("calibration", "traces", "output"):
        predict.add_argument(name, type=Path)
    check = sub.add_parser("check")
    for name in ("predictions", "references", "output"):
        check.add_argument(name, type=Path)
    check.add_argument("--profiles", type=Path, help="Also check Q1024 grids against E1 Nsight exports")
    args = parser.parse_args()
    if args.command == "fit":
        card = rates(args.matrix)
        if args.map_controls:
            calibrate_mapping(card, args.map_controls)
        card["anchors"] = validated_anchors(args.joined, args.q84, args.q86, args.holdout)
        for label, folder in (("joined", args.joined), ("q84", args.q84), ("q86", args.q86)):
            for name in ("simulation.log", "identity.sha256"):
                card["sources"][f"{label}/{name}"] = sha256((folder / name).read_bytes()).hexdigest()
        save(args.output, card)
    elif args.command == "predict":
        card = read(args.calibration)
        args.output.mkdir()
        for k in baseline.CONTEXTS:
            name = f"b32-h{k}k-q1024.json"
            trace = read(args.traces / name)
            if trace["identity"]["length"] != k * 1024:
                raise ValueError(f"Wrong trace for {name}")
            save(args.output / name, baseline.predict(trace, card))
    else:
        report = score(args.predictions, args.references, args.profiles)
        save(args.output, report)
        if not report["passed"]:
            raise SystemExit("CSA latency gate failed")


if __name__ == "__main__":
    main()
