"""Measure interior CSA intervals and check an eight-row prediction against 32 rows."""

import argparse
import json
from pathlib import Path
from statistics import mean

from matrix import BALANCE_ROWS, check_balance
from timing import analyze, require


def compare(times):
    """All three times must cover the same amount of work at the same boundary."""
    b, s, x = (times[arm] for arm in "BSX")
    return {"B": b, "S": s, "X": x, "B/S": b / s, "S/X": s / x, "B/X": b / x}


def stage_model(arms, observed, waves):
    """Conditional overlap limits at each observed boundary, with constant stage costs."""
    def rows(arm):
        return [row for h in arms[arm]["harts"] for row in h["rows"]]

    native, serial = rows("B"), rows("S")
    # Two K64 beats per D128 dot at DOT_P=2. The longest row fills its last group.
    peak = max(r["live"] for r in serial) * 64
    scan = mean(r["score_select"] for r in serial)
    attention = mean(r["attention"] for r in serial)
    stages = dict(native_index=mean(r["score"] + r["topk"] for r in native),
                  native_attention=mean(r["attention"] for r in native),
                  serial_scan=scan, serial_attention=attention, peak_dot=peak)

    def estimate(metric, clocks):
        times = observed[metric]
        return dict(clocks=clocks, speedup=times["B"] / clocks, attainment=clocks / times["X"])

    limits = {}
    for name, service in (("peak_dot", peak), ("serial_service", scan)):
        gap = max(service, attention)
        finite = service + (waves - 1) * gap + attention
        limits[name] = dict(launch=estimate("launch", finite))
        if "interval" in observed:
            limits[name]["interval"] = estimate("interval", gap)
    return dict(row_clocks=stages, ideal_overlap=limits)


def hart_window(run, hart):
    """Exclude both edge gaps. The last join in lookahead skips a submission."""
    rows = hart["rows"]
    require(len(rows) == run["meta"]["rows"] // 2, "unequal hart work")
    gaps = []
    for prev, row in zip(rows, rows[1:]):
        gap = row["attention_start"] - prev["attention_start"]
        require(row["attention_start"] >= prev["attention_done"] and gap == row["gap"] > 0,
                "bad consumer ordering")
        if run["meta"]["mode"] == "idx":
            admit = row["scan_events"]["admit"]["first"]
            if run["meta"]["serial"]:
                require(admit >= prev["attention_done"], "early serial submission")
            else:
                require(prev["publication"] < admit < prev["attention_start"],
                        "lookahead outside the publication-to-consumer window")
        gaps.append(gap)
    offset = hart["first_dot"] - run["first"]
    require(offset >= 0 and hart["fill"] + sum(gaps) + hart["drain"] == hart["sparse"],
            "invalid sparse partition")
    if len(gaps) == 1:
        return None
    return dict(offset=offset, fill=hart["fill"], first_gap=gaps[0], interior=gaps[1:-1],
                last_gap=gaps[-1], drain=hart["drain"], interval=mean(gaps[1:-1]))


def observe(arms, rows):
    """A fixed two-core assignment advances two rows per slowest-hart interval."""
    result = {k: compare({a: r[k] for a, r in arms.items()}) for k in ("launch", "sparse")}
    harts = {}
    for arm, run in arms.items():
        require(len(run["harts"]) == 2 and run["meta"]["rows"] == rows, "wrong interval shape")
        harts[arm] = [hart_window(run, h) for h in run["harts"]]
    if rows == 4:
        return result
    result["harts"] = harts
    result["interval"] = compare({a: max(h["interval"] for h in hh) for a, hh in harts.items()})
    return result


def forecast(anchor):
    """Only the eight-row observation is visible to this fit."""
    sparse, launch = {}, {}
    for arm, harts in anchor["harts"].items():
        require(all(len(h["interior"]) == 1 for h in harts), "need four waves per hart")
        # 16 waves have 15 gaps, two of which retain their measured edge costs.
        def endpoint(h, count):
            return (h["offset"] + h["fill"] + h["first_gap"] + count * h["interval"]
                    + h["last_gap"] + h["drain"])

        require(max(endpoint(h, 1) for h in harts) == anchor["sparse"][arm],
                "failed to reconstruct eight-row anchor")
        sparse[arm] = max(endpoint(h, 13) for h in harts)
        launch[arm] = sparse[arm] + (anchor["launch"][arm] - anchor["sparse"][arm])
    return dict(launch=compare(launch), sparse=compare(sparse), interval=anchor["interval"])


def report(data):
    """Keep the optional length check separate from the coefficients."""
    lengths = tuple(sorted({r["meta"]["rows"] for r in data["runs"]}))
    suites = {sizes: name for name, sizes in BALANCE_ROWS.items()}
    require(lengths in suites, "use balance, interval or interval-check in a fresh directory")
    check_balance(data, suites[lengths])
    by_name = {r["name"]: r for r in data["runs"]}
    groups = {c["rows"]: {a: by_name[name] for a, name in c["anchors"].items()}
              for c in data["comparisons"] if c["metric"] == "launch"}
    for arms in groups.values():
        for arm, run in arms.items():
            require(run["meta"]["config"] == ("c2i0" if arm == "B" else "c2i1"),
                    "wrong two-core simulator for schedule")

    def measured(rows):
        result = observe(groups[rows], rows)
        result["stage_model"] = stage_model(groups[rows], result, rows // 2)
        return result

    if lengths == (4,):
        return {"observed_4": measured(4)}
    anchor = measured(8)
    predicted = forecast(anchor)
    result = dict(observed_8=anchor, forecast_32=predicted)
    if 32 in groups:
        for arm, ref in groups[8].items():
            other = groups[32][arm]
            require(all(ref["meta"][k] == other["meta"][k] for k in
                        ("executable", "fixture", "sources", "config"))
                    and ref["consumer_sha256"] == other["consumer_sha256"],
                    "different builds or consumers across lengths")
        observed = measured(32)
        result["observed_32"] = observed
        result["relative_error_32"] = {
            k: {a: value / observed[k][a] - 1 for a, value in values.items()}
            for k, values in predicted.items()}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="one complete 48 Ki matrix with build.json")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    summary = report(analyze(args.root))
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        for section, table in summary.items():
            for key in ("launch", "sparse", "interval"):
                if key in table:
                    print(section, key, *(f"{k}={v:.6%}" if section == "relative_error_32"
                                          else f"{k}={v:.8g}" for k, v in table[key].items()))
            if "stage_model" in table:
                model = table["stage_model"]
                print(section, "row_clocks", *(f"{k}={v:.8g}" for k, v in model["row_clocks"].items()))
                for name, limits in model["ideal_overlap"].items():
                    for metric, ref in limits.items():
                        print(section, "ideal_overlap", name, metric,
                              f"speedup={ref['speedup']:.8g}", f"attainment={ref['attainment']:.6%}")
