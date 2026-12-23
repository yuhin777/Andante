"""Replay fixed H200 serving stages with matched prepared-input E5 ratios."""

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "level2-sm120"))
from confirmed import BATCHES, CASES, OFFSETS, check, close, digest, records, require, write

H200 = "20261221-four-model-h200-sxm-b16"
SWEEP = "20261221-four-model-h200-fixed-summary/fixed-sweep.csv"
MANIFEST_SHA = "6b00223d035368e2f429c0b6cd64d79277297f1a09cb34096fc9feffea0539d1"
SWEEP_SHA = "374f60d57ef22de6680954a9f3ed140e382e2625404a6f5755edb5f45afa73c5"
FIELDS = "model context_tokens within_config mode tp local_b microbatch clients".split()
FAMILIES = {"ax": "ax", "mistral": "mistral", "v32": "ax", "glm": "mistral"}
CONTROLS = ("native_pipeline", "native_barrier", "native_batched", "best_native")
SCENARIOS = {"nominal": "by-offset.csv", "cold": "external-by-offset.csv"}
V7_ANCHORS = {"nominal": "anchors/by-offset.csv"}


def clock(stages, clients, microbatch):
    """Steady closed-loop first-token latency in ns at fixed batch membership."""
    require(clients >= microbatch > 0 and clients % microbatch == 0, "Invalid population")
    return max(sum(stages), max(stages) * (clients // microbatch))


def fresh_layers(point):
    """Find intact index + MLA pairs in each pipeline stage. Keep reuse_mla fixed."""
    plan = point["ledger"]
    cuts = [0, *point["cuts"], len(plan)]
    pairs, counts = set(), []
    for a, b in zip(cuts, cuts[1:]):
        count = 0
        for j in range(a, b):
            name, duration, comm = plan[j]
            if name == "index":
                require(j+1 < b and plan[j+1][0] == "mla" and comm == plan[j+1][2] == "NONE",
                        "Split index/MLA or fused communication")
                pairs.add((duration, plan[j+1][1]))
                count += 1
            elif name == "mla":
                require(j > a and plan[j-1][0] == "index", "Orphan MLA")
        counts.append(count)
    require(len(pairs) == 1 and len(counts) == 4, "Expected uniform fresh layers and four stages")
    return sum(pairs.pop()), counts


def archived(root):
    """Validate both event controls and retain the stock stage backgrounds."""
    base = root / H200
    check(root / SWEEP, SWEEP_SHA)
    check(base / "archive.sha256", MANIFEST_SHA)
    manifest = {name: sha for sha, name in
                (line.split("  ", 1) for line in (base / "archive.sha256").read_text().splitlines())}
    check(base / "stages.csv", manifest["stages.csv"])
    stages = defaultdict(dict)
    with (base / "stages.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            key = tuple(row[f] for f in FIELDS)
            stages[key, row["arm"]][int(row["stage"])] = round(float(row["service_ms"]) * 1e6)
    stock, b1, errors = [], {}, []
    with (root / SWEEP).open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["evidence"] != "event simulation":
                continue
            arm = {"1.0": "native", "1.6": "fixed"}[row["factor"]]
            key = tuple(row[f] for f in FIELDS)
            costs = [stages[key, arm][i] for i in range(1, 5)]
            clients, m = int(row["clients"]), int(row["microbatch"])
            ns = clock(costs, clients, m)
            errors.append(abs(ns - round(float(row["ttft_ms"]) * 1e6)))
            require(abs(clients * 1e9 / ns / float(row["req_s"]) - 1) < 1e-5, "Rate mismatch")
            if arm != "native":
                continue
            rel = row["native_path"] + "/point.json"
            check(base / rel, manifest[rel])
            point = json.loads((base / rel).read_bytes())
            model, length, tp = group = (point["key"], point["length"], point["tp"])
            batch = int(row["local_b"])
            require(point["arm"] == "native" and point["clients"] == clients and point["m"] == m
                    and length == int(row["context_tokens"]) and tp == int(row["tp"])
                    and batch == math.ceil(m / point["dp"]), f"Wrong control {rel}")
            cost, counts = fresh_layers(point)
            if batch == 1:
                require(b1.setdefault(group, cost) == cost, "Inconsistent H200 B=1 reference")
            if batch in (1, BATCHES[length]):
                meta = dict(zip(FIELDS, key))
                meta.update(profile=FAMILIES[model], proxy=FAMILIES[model] != model,
                            load="fixed_N16" if row["mode"] == "low" else "full",
                            batch_class="single" if batch == 1 else "multi",
                            stock_path=row["native_path"], stock_sparse_ns=cost)
                stock.append((meta, group, costs, counts))
    require(len(errors) == 544 and max(errors) <= 4096 and len(stock) == 160, "H200 audit failed")
    print(f"Checked {len(errors)} event rows. Maximum TTFT discrepancy {max(errors)} ns.")
    print(f"Matched {len(stock)} stock configurations to the E5 length and local batch grid.")
    return [(meta, costs, counts, b1[group]) for meta, group, costs, counts in stock]


def times(row, scenario, key, *, v7=False):
    if v7:
        require(scenario == "nominal" and row.get("model_version") == "V7"
                and row.get("async_source") == "V7 model"
                and row.get("native_source") == row.get("best_native_source") == "measured"
                and int(row["rows_per_request"]) == 1024 and int(row["anchor_batch"]) == BATCHES[key[1]],
                f"Expected a nominal V7 anchor {key}")
        close(row["native_us"], row["native_b1_us" if key[-1] == 1 else "native_target_us"], key)
    else:
        require(row.get("model_version", "V6") == "V6"
                and row.get("async_source", "V6 model") == "V6 model",
                f"Expected an archived V6 pair {key}")
    require(row.get("native_arm") == "serial" and row["native_status"] == "measured"
            and row["scenario"] == scenario and row["native_board"] == row["service_board"],
            f"Expected verified single-stream E5 data for {scenario} {key}")
    t = {arm: float(row[arm + "_us"]) for arm in ("native", "serial", "async", *CONTROLS)}
    require(all(math.isfinite(x) and x > 0 for x in t.values()), f"Invalid time {key}")
    native = {"serial": t["native"], **{arm.removeprefix("native_"): t[arm] for arm in CONTROLS[:-1]}}
    require(min(native, key=native.get) == row["best_native_arm"], f"Wrong best arm {key}")
    close(t["best_native"], min(native.values()), key)
    for a, b in (("native", "serial"), ("serial", "async"), ("native", "async"), ("best_native", "async")):
        close(t[a] / t[b], row[a + "_over_" + b], key)
    if key[-1] == 1:
        close(t["serial"], t["async"], key)
    return t


def project(meta, costs, counts, one, t, *, v7=False):
    baseline = one * int(meta["local_b"])
    clients, m = int(meta["clients"]), int(meta["microbatch"])
    elapsed = {"stock": clock(costs, clients, m)}
    for arm, value in t.items():
        if v7 and arm in CONTROLS[:-1]:
            continue
        delta = round(baseline * value / t["native"]) - meta["stock_sparse_ns"]
        stages = [service + layers * delta for service, layers in zip(costs, counts, strict=True)]
        require(min(stages) > 0, "Nonpositive stage time")
        elapsed[arm] = clock(stages, clients, m)

    def report(arms):
        return {**{a + "_ttft_ms": elapsed[a] / 1e6 for a in arms},
                **{a + "_req_s": clients * 1e9 / elapsed[a] for a in arms},
                **{a + "_over_async": elapsed[a] / elapsed["async"] for a in arms if a != "async"}}

    core = report(("native", "serial", "async"))
    core["native_over_serial"] = elapsed["native"] / elapsed["serial"]
    if v7:
        return core, report(("best_native", "stock"))
    elapsed["fastest_available"] = min(elapsed["best_native"], elapsed["stock"])
    return core, report((*CONTROLS, "stock", "fastest_available"))


def run(results, e5, out, *, v7=False):
    stock = archived(results)
    if e5 is None:
        return
    primary, controls, paired = [], [], []
    native = {}
    scenarios = V7_ANCHORS if v7 else SCENARIOS
    for scenario, filename in scenarios.items():
        rows = records(e5 / filename)
        require(set(rows) == set(CASES), f"Incomplete E5 {scenario}")
        timings = {key: times(row, scenario, key, v7=v7) for key, row in rows.items()}
        for key, row in rows.items():
            source = tuple(row[k] for k in ("native_sha256", "calibration_sha256", "trace_sha256",
                                            "native_us", *(a + "_us" for a in CONTROLS)))
            require(source == native.setdefault(key, source), f"Different cold Native input {key}")
        for meta, costs, counts, one in stock:
            base = dict(meta, scenario=scenario, b1_sparse_ns=one)
            if v7:
                base.update(model_version="V7", async_source="V7 model")
            group, checks = [], []
            for offset in OFFSETS:
                key = (meta["profile"], int(meta["context_tokens"]), offset, int(meta["local_b"]))
                core, control = project(meta, costs, counts, one, timings[key], v7=v7)
                paired.append(dict(**base, offset=offset, best_native_arm=rows[key]["best_native_arm"],
                                   **core, **control))
                group.append(core)
                checks.append(control)
            for target, values in ((primary, group), (controls, checks)):
                target.append(dict(base, **{k: median(v[k] for v in values) for k in values[0]}))
    headline = []
    for r, extra in zip(primary, controls, strict=True):
        if (not r["proxy"] and r["scenario"] == "nominal" and r["within_config"] == "True"
                and r["context_tokens"] == "131072" and r["local_b"] == "4"):
            fields = ("best_native_over_async",) if v7 else (
                "best_native_over_async", "stock_over_async", "fastest_available_over_async")
            headline.append(dict(r, **{k: extra[k] for k in fields}))
    require(len(headline) == 6, "Expected two matching families under each load/placement policy")
    out.mkdir(parents=True)
    write(out, "headline.csv", headline)
    write(out, "summary.csv", primary)
    write(out, "controls.csv", controls)
    write(out, "by-offset.csv", paired)
    with (out / "inputs.json").open("x") as stream:
        json.dump({name: digest(e5 / name) for name in scenarios.values()}, stream, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="E15 results root")
    parser.add_argument("e5", type=Path, nargs="?", help="Verified four-arm E5 output")
    parser.add_argument("out", type=Path, nargs="?", help="Fresh output directory")
    parser.add_argument("--v7", action="store_true", help="Use only measured Native anchors from E5 V7")
    args = parser.parse_args()
    if (args.e5 is None) != (args.out is None):
        parser.error("Supply E5 and output together, or omit both for a stock audit")
    if args.v7 and args.e5 is None:
        parser.error("--v7 requires the E5 root and a new output directory")
    run(args.results, args.e5, args.out, v7=args.v7)
