"""E5 cache sensitivity and ideal private ports, replaying the frozen V8 inputs.

Each physical sensitivity is a change to Andante. Native times remain the
original paired measurements. The optional transferred loss is a sensitivity,
never the nominal point. Python 3.11+ and the existing C++17 engine suffice.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import replace
import gzip
import io
import json
from math import isfinite
from pathlib import Path

import contention_sweep as v8
from confirmed import BATCHES, KEYS, OFFSETS, SHAPES, check, close, identity, require, write
from tile_audit import MHZ, TILES, same, timeline
from cache_thresholds import METRICS, analyze, extrema, thresholds


REFERENCE = "82c8b534816669f84c0d08581d3187da5559ad13c9a46972eb5efd3300b11b1c"
PORTS = "4e7f136c0f8407fc69107d7b8c543b1c48f2081639ec6546be5c4f7b613727b8"
# Retain both original V8 probe points in the denser sweeps. Below 60%
# DRAM, a full grid of ID writers approaches the event engine's reservation.
DRAM = {i / 40: {5: "dram_0875", 10: "dram_075"}.get(i, f"dram_loss_{i*25:03d}")
        for i in range(1, 17)}
L2 = {i / 1000: {250: "l2_075", 500: "l2_050"}.get(i, f"l2_loss_{i:03d}")
      for i in (125, 250, 375, 500, 625, 700)}
KEY = {i / 100: "k_cold" if i == 100 else f"k_external_{i}" for i in range(55, 101, 5)}
LOCAL = {i / 100: f"overlap_{i:03d}" for i in range(5, 101, 5)}
TAIL = {i / 100: f"persist_{i:03d}" for i in range(10, 101, 10)}
CURVES = {"dram_loss": DRAM, "l2_loss": L2, "k_external": KEY, "hit_loss": LOCAL, "persistent_loss": TAIL}


def cases(one, quad, ports):
    """Re-run all original labels. Only isolated bandwidths vary in the board transfer."""
    original = list(v8.scenarios(quad))
    labels = {s.name for s in original}
    yield from original
    for axis, points in (("dram", DRAM), ("l2", L2), ("key_share", KEY)):
        for value, name in points.items():
            if name not in labels:
                yield v8.Scenario(name, **{axis: value if axis == "key_share" else 1 - value})
    if ports:
        for suffix in ("", "_post"):
            yield v8.Scenario("target_ports" + suffix, l2=ports["L2" + suffix] / float(one["l2_gbps"]),
                              dram=ports["DRAM" + suffix] / float(one["dram_gbps"]))


def experiments(bound):
    yield "m0", 0., False
    for curve, persist in ((LOCAL, False), (TAIL, True)):
        for loss, name in curve.items():
            yield name, loss, persist
    if bound is not None:
        require(isfinite(bound) and 0 <= bound <= 1, "Expected a fractional read hit loss")
        yield "transfer", bound, False


def reference(path, quad):
    if not path:
        return {}
    check(path, REFERENCE)
    labels = {c.name for c in v8.scenarios(quad)}
    expected = {}
    with path.open(newline="") as stream:
        for r in csv.DictReader(stream):
            key = identity(r)
            tag = r["scenario"], key
            require(tag[0] in labels and key in v8.GRID and tag not in expected, f"Unexpected V8 row {tag}")
            expected[tag] = {f: float(r[f]) for f in ("serial_us", "async_us", "main_slowdown",
                             "scan_slowdown", "async_peak_l2", "async_peak_dram", *METRICS) if r[f]}
    require(len(expected) == len(labels) * len(v8.GRID), "Incomplete V8 reference")
    return expected


def residual(counter):
    """Separate read hits from writebacks, which can cross a range boundary."""
    l2, dram = (int(counter[f"{link}_read_bytes"]) for link in ("l2", "dram"))
    require(0 <= dram <= l2, "Negative read hit budget")
    return l2 - dram


def audited(run, base, grid):
    """Audit both traffic and the isolated reference under event-local pressure."""
    b = base["batch"]
    active, tail = (run.get(f, 0.) for f in ("concurrent_main_l2", "residual_main_l2"))
    exposed = (active + tail) / base["main_l2_bytes"]
    require(0 <= exposed <= 1 + 1e-9 and (grid.persist or tail == 0), "Impossible Main exposure")
    extra = run.get("extra_dram", 0.)
    close(extra, b * grid.extra_main_reads * exposed, "Extra read conservation")
    require(run["completed_rows"] == v8.ROWS * b and run["joins"] == b and not run["reused"]
            and run["admissions"] == TILES * b and not run["prep_pressure"], "Batch ownership")
    for f in ("scan_l2", "scan_dram", "main_l2", "main_dram", "stores"):
        close(run[f], base[f + "_bytes"] + (extra if f == "main_dram" else 0.), f)
    for link in ("l2", "dram"):
        scan, main = run["scan_" + link] + run["stores"], run["main_" + link]
        volume = max(scan, main) if grid.private_ports else scan + main
        peak = run["peak_" + link]
        require(0 <= peak <= 1 + 1e-9 and volume <= (1 + 1e-9) * peak * run["cycles"]
                * base[link + "_gbps"] * 1000 / MHZ, f"{link} capacity")
    for client, field in (("scan", "scan_pressure"), ("main", "consumer_pressure")):
        same(run[field] / MHZ, (run[client + "_alone"] + run[client + "_joint"]) / MHZ, field)
        if grid.private_ports or b == 1:
            same(run[client + "_joint"] / MHZ, 0, client)
    same(run["main_alone"] / MHZ, base["main_solo_us"] - base["main_floor_us"], "Solo charged twice")
    return extra


def alternate(engine, key, one, counter, tiles, nominal, native, settings):
    """Serial never overlaps. Reuse that exact V8 serial replay in these cases."""
    board, delivery, grid, _, _ = v8.service(one, counter, v8.Scenario("nominal"), True)
    profile = v8.CONTINUOUS_PROFILES[key[0]]
    records = [(*tile, float(one["proxy_l2_bytes"]) / TILES) for tile in tiles]
    for label, loss, persist in settings:
        control = replace(grid, private_ports=label == "m0", extra_main_reads=loss * residual(counter),
                          persist=persist)
        for b in v8.SIZES:
            base = nominal[b]
            run = v8.simulate(engine, board, profile, records, float(one["main_floor_us"]),
                              batch=b, overlap=True, warm=0, epochs=1, batch_barrier=True,
                              delivery=delivery, grid=control)
            extra = audited(run, base, control)
            core = run["cycles"] / MHZ
            loss_us = run["consumer_pressure"] / MHZ
            busy = base["main_floor_us"] + loss_us
            elapsed = core + base["dispatch_us"]
            events = [{f + "_us": v / MHZ for f, v in t.items()} for t in run["timeline"]]
            parts = timeline(dict(base, conversion_us=0, async_main_loss_us=loss_us, async_us=elapsed,
                                  async_core_us=core), events, "async")
            visible = parts["last_visible_us"]
            if control.private_ports:
                close(visible, base["scan_solo_us"], "Ideal scanner")
            if b == 1 or (not control.private_ports and not loss):
                close(elapsed, base["async_us"], "Changed zero-overlap service")
            row = dict(base, scenario=label, hit_loss=loss, persistent=int(persist),
                       concurrent_main_l2_bytes=run.get("concurrent_main_l2", ""),
                       residual_main_l2_bytes=run.get("residual_main_l2", ""),
                       extra_read_bytes=extra, main_dram_bytes=base["main_dram_bytes"] + extra,
                       main_busy_us=busy, main_slowdown=busy / base["main_solo_us"],
                       scan_visible_us=visible, scan_slowdown=visible / base["scan_solo_us"],
                       async_us=elapsed, async_overlap_us=run["concurrent_cycles"] / MHZ,
                       async_peak_l2=run["peak_l2"], async_peak_dram=run["peak_dram"])
            for f in ("scan_alone", "main_alone", "scan_joint", "main_joint", "l2_busy", "dram_busy"):
                row["async_" + f + "_us"] = run[f] / MHZ
            v8.compare(native[*key, b], row)
            yield row


def replay(engine, key, old, native, tiles, counter, static, settings, expected):
    def fixed(counts, panel):
        return v8.replay(engine, key, old, native, tiles, counts, panel, True)[0]

    one = old[*key, 1]
    rows = fixed(counter, static)
    if expected:
        for r in rows:
            tag = r["scenario"], identity(r)
            if tag in expected:
                for f, value in expected[tag].items():
                    close(r[f], value, (tag, f))
    # Cross-device read transfer is uncertain. Vary only the isolated read
    # count, keeping writes, logical addresses and the Main calibration fixed.
    reads = int(counter["dram_read_bytes"])
    for name, value in (("fewer_misses", .9 * reads), ("fewer_hits", reads + .1 * residual(counter))):
        rows.extend(fixed(dict(counter, dram_read_bytes=round(value)), [v8.Scenario(name)]))
    nominal = {r["batch"]: r for r in rows if r["scenario"] == "nominal"}
    rows.extend(alternate(engine, key, one, counter, tiles, nominal, native, settings))
    for row in rows:
        base = nominal[row["batch"]]
        row.setdefault("hit_loss", 0.)
        row.setdefault("persistent", 0)
        row.setdefault("extra_read_bytes", 0.)
        row.setdefault("concurrent_main_l2_bytes", "")
        row.setdefault("residual_main_l2_bytes", "")
        row["async_us_vs_nominal_pct"] = 100 * (row["async_us"] / base["async_us"] - 1)
        row["serial_us_vs_nominal_pct"] = 100 * (row["serial_us"] / base["serial_us"] - 1)
        row["total_dram_bytes"] = row["scan_dram_bytes"] + row["main_dram_bytes"] + row["stores_bytes"]
        before = base["scan_dram_bytes"] + base["main_dram_bytes"] + base["stores_bytes"]
        row["delta_dram_bytes"] = row["total_dram_bytes"] - before
        row["delta_dram_pct"] = 100 * row["delta_dram_bytes"] / before
        row["exposed_us"] = row["async_us"] - row["dispatch_us"] - row["main_busy_us"]
        for metric in METRICS:
            a, b = metric.split("_over_")
            row[metric + "_slack_us"] = row[a + "_us"] - row[b + "_us"] if row[metric] != "" else ""
    return {(r["scenario"], r["batch"]): r for r in rows}


def refine(limits):
    """Subdivide every sampled Kimi Best/A transition, including single-offset ones."""
    curves = {k: dict(v) for k, v in CURVES.items()}
    static, settings = [v8.Scenario("nominal")], []
    for axis, left, right in sorted({(r["axis"], r["left_pct"], r["right_pct"]) for r in limits
                                    if r["metric"] == "best_native_over_async" and r["transitions"]
                                    and (r["profile"], r["length"], r["batch"]) == ("kimi", 131072, 4)}):
        for i in range(1, 10):
            value = (left + i * (right - left) / 10) / 100
            label = f"fine_{axis}_{value:.8f}"
            curves[axis][value] = label
            if axis in ("hit_loss", "persistent_loss"):
                settings.append((label, value, axis == "persistent_loss"))
            else:
                field = {"dram_loss": "dram", "l2_loss": "l2", "k_external": "key_share"}[axis]
                static.append(v8.Scenario(label, **{field: value if field == "key_share" else 1 - value}))
    return {k: dict(sorted(v.items())) for k, v in curves.items()}, static, settings


def focus(out, engine, limits, groups, old, native, tiles, counters, jobs):
    curves, static, settings = refine(limits)

    def worker(off):
        key = "kimi", 131072, off
        return replay(engine, key, old, native, tiles[key], counters[key], static, settings, {})

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for extra in pool.map(worker, OFFSETS):
            for (label, b), row in extra.items():
                if b == 4 and label.startswith("fine_"):
                    groups.setdefault(label, []).append(row)
    refined, samples = [], []
    for index, off in enumerate((*OFFSETS, "median")):
        records = {label: v8.reduce_offsets(group) if off == "median" else group[index]
                   for label, group in groups.items()}
        refined.extend(r for r in thresholds(records, curves, off) if r["metric"] == "best_native_over_async")
        for axis, points in curves.items():
            for x, label in points.items():
                row = records[label]
                samples.append(dict(offset=off, axis=axis, pct=100*x, scenario=label,
                                    **{k: row[k] for k in ("async_us", "best_native_us",
                                                          "best_native_over_async", "delta_dram_bytes",
                                                          "delta_dram_pct")}))
    write(out, "kimi-brackets.csv", refined)
    write(out, "kimi-samples.csv", samples)


def run(root, out, jobs=4, ports_path=None, reference_path=None, hit_loss=None):
    require(jobs > 0, "Positive number of workers required")
    old, native, tiles, counters, quad = v8.inputs(root)
    expected = reference(reference_path, quad)
    ports = None
    if ports_path:
        check(ports_path, PORTS)
        ports = json.loads(ports_path.read_bytes())
    settings = list(experiments(hit_loss))
    first = old[*KEYS[0], 1]
    static = list(cases(first, quad, ports))
    names = [s.name for s in static] + ["fewer_misses", "fewer_hits"] + [s[0] for s in settings]
    require(len(set(names)) == len(names), "Duplicate scenario")
    engine = v8.ensure_engine_binary()

    def worker(key):
        one = old[*key, 1]
        require(all(one[k] == first[k] for k in ("l2_gbps", "dram_gbps", "key_external_share")),
                "Mixed base calibrations")
        return replay(engine, key, old, native, tiles[key], counters[key], static, settings, expected)

    out.mkdir(parents=True)
    manifest = dict(inputs=v8.INPUTS, reference=REFERENCE if expected else None,
                    ports=PORTS if ports else None, hit_loss=hit_loss, nominal="V8 per source",
                    scenarios=names, curves=CURVES)
    (out / "inputs.json").write_text(json.dumps(manifest, indent=2) + "\n")
    # Stream one shape at a time. Preserve every comparator and every offset.
    summaries = {name: [] for name in names}
    losses, limits, kimi = [], [], []
    focus_groups = None
    count = 0
    with gzip.GzipFile(out / "by-offset.csv.gz", "xb", compresslevel=3, mtime=0) as raw, \
            io.TextIOWrapper(raw, newline="") as stream, ThreadPoolExecutor(max_workers=jobs) as pool:
        workers = iter(pool.map(worker, KEYS))
        for p, n in SHAPES:
            shape = [next(workers) for _ in OFFSETS]
            for batch in v8.SIZES:
                groups = {name: [s[name, batch] for s in shape] for name in names}
                for group in groups.values():
                    if not count:
                        writer = csv.DictWriter(stream, fieldnames=list(group[0]))
                        writer.writeheader()
                    writer.writerows(group)
                    count += len(group)
                points = {name: v8.reduce_offsets(group) for name, group in groups.items()}
                analyze(points, groups, CURVES, limits, losses)
                if (p, n, batch) == ("kimi", 131072, 4):
                    focus_groups = groups
                for label, point in points.items():
                    summaries[label].append(point)
                    if (p, n, batch) == ("kimi", 131072, 4):
                        kimi.append(point)
            print("Completed", p, n, flush=True)
    require(count == len(v8.GRID) * len(names), "Incomplete replay")
    require(focus_groups is not None, "Missing Kimi anchor")
    print(out / "by-offset.csv.gz", count, "rows")
    write(out, "summary.csv", [r for rows in summaries.values() for r in rows])
    write(out, "scenarios.csv", [r for name, rows in summaries.items() for r in extrema(name, rows)])
    write(out, "break-even.csv", limits)
    write(out, "losses.csv", losses)
    write(out, "kimi-128-b4.csv", kimi)
    focus(out, engine, limits, focus_groups, old, native, tiles, counters, jobs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="The five staged V8 CSV inputs")
    parser.add_argument("output", type=Path)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--ports", type=Path, help="V8 disjoint-SM test-scores/ports.json")
    parser.add_argument("--reference", type=Path, help="Archived V8 final by-offset.csv for cross-checks")
    parser.add_argument("--hit-loss", type=float, help="Optional external transfer sensitivity in [0,1]")
    args = parser.parse_args()
    run(args.input, args.output, args.jobs, args.ports, args.reference, args.hit_loss)
