"""Pair the unmodified V10 grid and the V11 trace feedback on matching inputs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from math import isclose
from pathlib import Path
import sys

from traffic import (args, check, coefficients, digest, historical, read, template, write)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import contention_sweep as cs
from sm120.model.heap import tiles


REFERENCE = "d2d6e294b7f7ff4230a43e4f7043b70d3133fe72a513312f3de45be94268a76d"
# One factor at a time, on the first 512 Ki seed in every family.
VARIANTS = {
    "small": dict(mib=64),
    "ways8": dict(ways=8),
    "seed": dict(seed=27),
    "dense": dict(stride=64),
    "fifo": dict(policy="fifo"),
    "admission": dict(slots=4096),
    "late": dict(latency=1278),
    "private": dict(variant="private"),
    "split": dict(variant="skew"),
    "row_order": dict(variant="sequential"),
    "two_cta": dict(lanes=340),
    "no_merge": dict(merge=0),
    "extra_pass": dict(passes=6),
    "dram80": {},
    "l280": {},
    "dominant": {},
}


def close(a, b, reason):
    check(isclose(a, b, rel_tol=1e-7, abs_tol=1e-3), (a, b, reason))


def validate(record, board, batch, scan, stores, main, floor, overlap):
    r = record
    check(r["joins"] == batch and r["admissions"] == 128 * batch and
          r["peak_scans"] == min(170, batch * 128 if overlap else 128) and
          not r["reused"] and not r["prep_pressure"], "admission")
    for k, v in [("scan_l2", scan), ("stores", stores), ("main_l2", main)]:
        close(r[k], batch*v, k)
    for k, rate in (("l2", board.l2_gbps), ("dram", board.dram_gbps)):
        total = r["main_" + k] + r["scan_" + k] + r["stores"]
        check(0 < r["peak_" + k] <= 1 + 1e-8 and
              total <= (r["cycles"] / board.mhz + 1e-6) * rate * 1000, k)
    for source, pressure in [("scan", "scan_pressure"), ("main", "consumer_pressure")]:
        close(r[pressure], r[source + "_alone"] + r[source + "_joint"], source)
        if not overlap or batch == 1:
            close(r[source + "_joint"], 0, source)
    busy = sum(t["complete"] - t["consume"] for t in r["timeline"])
    close(busy, batch * floor * board.mhz + r["consumer_pressure"], "solo time counted once")
    for t in r["timeline"]:
        check(t["visible"] < t["joined"] <= t["consume"] < t["complete"], "ID visibility")


def run(engine, maps, inputs, calibration, anchors, reference, out, workers, panel):
    check(digest(reference) == REFERENCE, "Wrong B8 V10 comparison")
    old, native, _, counters, _ = cs.inputs(inputs)
    historical(maps, inputs / "counters.csv")
    fit = coefficients(calibration)
    costs = {(r["profile"], int(r["length"]), int(r["offset"])): r for r in read(anchors)}
    ref = {(r["profile"], int(r["tokens"]), int(r["offset"])): r for r in read(reference)}
    check(ref.keys() == costs.keys() == counters.keys(), "Missing paired inputs")
    out.mkdir(parents=True, exist_ok=True)
    tasks = []
    for key in sorted(counters, key=lambda k: (-k[1], k[0], k[2])):
        if panel == "nominal":
            for b in ([8, 4] if key[1] == 131072 else [8]):
                tasks.extend((key, "base", b, flag) for flag in (True, False))
        elif panel == "sensitivity" and key[1:] == (524288, 200000):
            tasks.extend((key, scenario, 8, True) for scenario in VARIANTS)
        elif panel == "single" and key[2] == 200000:
            tasks.append((key, "base", 1, False))
        elif panel == "smoke" and key[1:] == (131072, 200000):
            tasks.append((key, "base", 8, True))
    check(tasks, "Empty panel")

    def execute(task):
        key, variant, b, overlap = task
        label = "-".join(map(str, (*key, variant, b, int(overlap))))
        name, length, offset = key
        request = (*key, b)
        one = old[(*key, 1)]
        observed = native[request]
        floor = float(one["main_floor_us"])
        base, v10, _, ledger, _ = cs.service(one, counters[key], cs.Scenario("nominal"), True)
        dispatch = float(old[request]["dispatch_us"])
        native_us = float(observed["native_us"])
        p = cs.CONTINUOUS_PROFILES[name]
        aux = fit[name]
        kv = int(costs[key]["kv_rounded"])
        ids = int(costs[key]["id_bytes"])
        new_l2 = kv + ids + sum(aux[:2])
        query = int(one["index_query_bytes"])
        scan = ledger["scan_l2"]
        flags = dict(batch=b, overlap=overlap, warm=0, epochs=1, batch_barrier=True)
        try:
            records, grid = tiles(p, length, base, ledger["main_l2"])
            r0 = cs.simulate(engine, base, p, records, floor, delivery=v10, grid=grid, **flags)
            validate(r0, base, b, scan, ids, ledger["main_l2"], floor, overlap)
            close(r0["scan_dram"], ledger["scan_dram"]*b, "V10 K")
            close(r0["main_dram"], ledger["main_dram"]*b, "V10 proxy")
            board = replace(base, l2_gbps=base.l2_gbps*(.8 if variant=="l280" else 1.),
                            dram_gbps=base.dram_gbps*(.8 if variant=="dram80" else 1.))
            records, grid = tiles(p, length, board, new_l2)
            if variant == "dominant":
                grid = replace(grid, per_source=False)
            # No legacy spill or historical per-key DRAM counters in the new arm.
            delivery = cs.Delivery(0, 0, v10.join_cycles)
            run_args = args(template(maps, key), aux, **VARIANTS.get(variant, {}))
            r = cs.simulate(engine, board, p, records, floor, delivery=delivery, grid=grid,
                            engine_args=run_args, **flags)
            validate(r, board, b, scan, ids, new_l2, floor, overlap)
            close(r["kv_rounded"], kv, "KV expansion")
            times = [q["cycles"]/base.mhz + dispatch for q in (r0, r)]
            if b == 8 and overlap:
                close(times[0], float(ref[key]["heap_async_modeled_us"]), "published V10 time")
                close(native_us, float(ref[key]["native_serial_measured_us"]), "Native source")
            row = dict(profile=name, length=length, offset=offset, batch=b, variant=variant,
                       arm="async" if overlap else "serial", native_us=native_us,
                       best_native_us=observed["best_native_us"], dispatch_us=dispatch,
                       main_solo_us=floor, query_bytes=b*query, k_l2=b*(scan-query))
            for prefix, values, elapsed in zip(("v10_", "v11_"), (r0, r), times):
                row[prefix+"us"] = elapsed
                row[prefix+"speedup"] = native_us/elapsed
                row[prefix+"k_fraction"] = (values["scan_dram"]/b-query)/(scan-query)
                for metric in ("scan_l2", "scan_dram", "main_l2", "main_dram", "stores",
                               "peak_l2", "peak_dram", "l2_busy", "dram_busy",
                               "scan_alone", "scan_joint", "main_alone", "main_joint",
                               "concurrent_cycles"):
                    row[prefix+metric] = values[metric]
            for f in ("full", "overlap", "kv_rounded", "effective_kv_fraction", "kv_fraction",
                      "k_reads", "k_fills", "k_hits", "k_joined", "k_retries",
                      "blocked", "relative_change", "max_bin_residual", "sampled_events", "seconds"):
                row[f] = r[f]
            row["change_pct"] = (times[1]/times[0]-1)*100
            with (out / (label + ".json")).open("x") as f:
                json.dump(dict(arguments=run_args, v10=r0, v11=r), f, allow_nan=False)
            return row
        except Exception as exc:
            raise RuntimeError(f"{label} {exc}") from exc

    with ThreadPoolExecutor(workers) as pool:
        rows = list(pool.map(execute, tasks))
    write(out / "runs.csv", rows)
    print(panel, len(rows), "verified pairs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("engine", "maps", "inputs", "calibration", "anchors", "reference", "out"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--panel", choices=("nominal", "sensitivity", "single", "smoke"),
                        default="nominal")
    run(**vars(parser.parse_args()))
