"""Score frozen active-kernel predictions against independent alternating native blocks."""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import median

def score(predictions, records, pairs, axis="rows", absolute_limit_pct=5):
    rows = sorted(predictions)
    by_block = {q: {} for q in rows}
    for item in records:
        q, b = item[axis], item["block"]
        if q not in by_block or b in by_block[q] or len(item["ns"]) != 21 or min(item["ns"]) <= 0:
            raise ValueError(f"Unexpected or duplicate block {b} for prefix {q}")
        by_block[q][b] = median(item["ns"]) / 1000
    summaries = []
    for q in rows:
        data = by_block[q]
        if set(data) != set(range(1, 22)):
            raise ValueError(f"Incomplete series for prefix {q}")
        ordered = sorted(data.values())
        hw, sim = median(ordered), predictions[q]
        error = 100*(sim/hw-1)
        summaries.append(dict({axis:q}, hardware_us=hw, simulated_us=sim, error_pct=error,
                              median_ci_us=[ordered[5], ordered[15]], block_range_us=[min(ordered), max(ordered)],
                              passed=abs(error) <= absolute_limit_pct))
    comparisons = []
    for a, b in pairs:
        ah, bh = by_block[a], by_block[b]
        hw = median(bh.values()) / median(ah.values())
        sim = predictions[b]/predictions[a]
        ratios = sorted(bh[i]/ah[i] for i in ah)
        low, high = ratios[5], ratios[15]
        direction = "increase" if low > 1.05 else "decrease" if high < 1/1.05 else "unresolved"
        error = 100*(sim/hw-1)
        comparisons.append(dict(pair=[a,b], hardware_ratio=hw, simulated_ratio=sim,
                                hardware_ratio_ci=[low,high], error_pct=error,
                                direction=direction, passed=abs(error)<=5 and
                                (direction=="unresolved" or ((sim>1) if direction=="increase" else (sim<1)))))
    return dict(cases=summaries, pairs=comparisons)


def verify_replay_outputs(directory, predictions, records):
    references = {}
    for rows, duration in predictions.items():
        replay = json.loads((directory / f"q{rows}" / "score.json").read_text())
        if (replay["ctas"] != 2 * rows or not replay["numerics_pass"]
                or not replay["launcher_pass"] or replay["active_us"] != duration):
            raise ValueError(f"Prediction differs from the verified replay for {rows} rows")
        references[rows] = (replay["native_bf16_sha256"], replay["native_lse_sha256"])
    for block in records:
        rows = block["rows"]
        if (block["bf16"], block["lse"]) != references[rows]:
            raise ValueError(f"Native block {block['block']} for {rows} rows differs from the frozen oracle")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("predictions", type=Path)
    p.add_argument("blocks", type=Path)
    p.add_argument("--axis", choices=["rows", "tiles"], default="rows")
    p.add_argument("--pair", nargs=2, type=int, required=True, action="append")
    p.add_argument("--absolute-limit-pct", type=float, default=5,
                   help="Per-case absolute percentage error limit (paired limit remains 5%%)")
    p.add_argument("--require-pass", action="store_true",
                   help="Exit unsuccessfully if any individual or paired timing gate fails")
    p.add_argument("--check-replays", type=Path, metavar="DIRECTORY",
                   help="For row prefixes, verify each qN/score.json against its prediction and native block hashes")
    args = p.parse_args()
    if args.check_replays and args.axis != "rows":
        p.error("--check-replays requires --axis rows")
    if not math.isfinite(args.absolute_limit_pct) or args.absolute_limit_pct < 0:
        p.error("--absolute-limit-pct must be finite and nonnegative")
    with args.predictions.open() as f:
        table = list(csv.DictReader(f))
    preds = {int(r[args.axis]):float(r["sim_us"]) for r in table}
    if len(preds)!=len(table) or not all(math.isfinite(v) and v>0 for v in preds.values()):
        raise ValueError("Expected one positive duration per prefix")
    records = [json.loads(s) for s in args.blocks.read_text().splitlines()]
    if args.check_replays:
        verify_replay_outputs(args.check_replays, preds, records)
    result = score(preds, records, args.pair, args.axis, args.absolute_limit_pct)
    print(json.dumps(result, indent=2))
    if args.require_pass and not all(r["passed"] for r in result["cases"] + result["pairs"]):
        raise SystemExit(1)

if __name__ == "__main__":
    main()
