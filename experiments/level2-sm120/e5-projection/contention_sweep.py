"""Replay the frozen E5 request templates under shared-memory counterfactuals.

Stage from the main checkout's experiments/level2-sm120/e07-design-space/results.
Native timings stay fixed even in bandwidth sweeps. Each Andante arm changes
under the selected scenario. Pair every time ratio within an offset first.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
from statistics import median
import sys

from audit_inputs import SCAN_SHA, read
from measured_sweep import RATIOS, keyed
from sweep import BATCHES, GRID, KEYS, OFFSETS, SHAPES, SIZES, check, close, identity, require, write
from tile_audit import BLOCK, MHZ, ROWS, SMS, TILES, geometry, same, timeline

sys.path.insert(1, str(Path(__file__).resolve().parents[3]))
from sm120.model.frontend.prefill import CONTINUOUS_PROFILES
from sm120.model.predict import ensure_engine_binary
from sm120.model.prefill import Board, Delivery, Grid, simulate


AUDIT = "20261221-model-audit"
INPUTS = {
    f"{AUDIT}/study/tiles.csv": "0811e068eef00a9f4cf210d39ae74534202749def6172b4b178090b2d9bc9ffa",
    f"{AUDIT}/study/batches.csv": "4478140cba3afce3ae543e1fea3d53bd4af35bc7b38921bc7c5efc08827d55ea",
    f"{AUDIT}/tables/scan.csv": SCAN_SHA,
    f"{AUDIT}/tables/counters.csv": "beaf5d83d2a97a5dacddcf79495f03eec56d097d336d7cdc4017c8d2dc9fd51e",
    "20261221-serial-sweep/tables/by-offset.csv":
        "1371f0575f1ebb65cbbac621b5716f02c9e07adcc9cad8c912f679908ce8a976",
}


def stage(archive, out):
    for path, sha in INPUTS.items():
        check(archive / path, sha)
    out.mkdir(parents=True)
    for path in INPUTS:
        shutil.copyfile(archive / path, out / Path(path).name)


def validate_pair(key, old, native):
    require(identity(old) == key == identity(native)
            and old["scenario"] == native["scenario"] == "nominal"
            and old["model_version"] == native["model_version"] == "V7"
            and native["native_source"] == native["native_status"] == "measured"
            and native["native_arm"] == "serial" and float(native["native_us"]) > 0
            and old["board"] == native["service_board"] == native["native_board"]
            and old["sha256"] == native["calibration_sha256"]
            and old["trace_sha256"] == native["trace_sha256"], f"Unmatched sources {key}")
    for field in ("serial_us", "async_us", "dispatch_us", "main_floor_us"):
        close(old[field], native[field], key)
    for field in ("prepare_us", "conversion_us", "l2_excess_bytes", "dram_excess_bytes"):
        close(old[field], 0, key)
    anchor = key[-1] in (1, BATCHES[key[1]])
    require(native["best_native_source"] == ("measured" if anchor else "unavailable")
            and bool(native["best_native_us"]) == bool(native["best_native_over_async"]) == anchor,
            f"Wrong control coverage {key}")
    if anchor:
        fastest = min(float(native[f]) for f in ("native_us", "native_pipeline_us",
                                                 "native_barrier_us", "native_batched_us"))
        close(native["best_native_us"], fastest, key)
        close(native["best_native_over_async"], fastest / float(old["async_us"]), key)


def inputs(root):
    for path, sha in INPUTS.items():
        check(root / Path(path).name, sha)
    old = keyed(root / "batches.csv", GRID)
    native = keyed(root / "by-offset.csv", GRID)
    for key in GRID:
        validate_pair(key, old[key], native[key])
    counters = keyed(root / "counters.csv", set(KEYS),
                     lambda r: (r["profile"], int(r["length"]), int(r["offset"])))
    for key, row in counters.items():
        one = old[*key, 1]
        require(row["sha256"] == one["sha256"], f"Unmatched counter replay {key}")
        for link in ("dram", "l2"):
            reads, writes = (int(row[f"{link}_{op}_bytes"]) for op in ("read", "write"))
            close(reads + writes, one[f"proxy_{link}_bytes"], key)
    tiles = {key: [] for key in KEYS}
    for r in read(root / "tiles.csv"):
        key = r["workload"], int(r["context"]), int(r["offset"])
        require(key in tiles and int(r["tile"]) == len(tiles[key]), f"Unexpected tile {key}")
        tiles[key].append(tuple(int(r[f]) for f in ("body", "retirement", "read_bytes")))
    for (p, n, _), records in tiles.items():
        query = CONTINUOUS_PROFILES[p].heads // 16 * 1152 * ROWS // TILES
        require([r[2] for r in records] == [query + BLOCK * k for k in geometry(p, n)],
                f"Scan geometry mismatch {p} {n}")
    scans = read(root / "scan.csv")
    quad = max(int(r["dram_read"]) / int(r["l2_read"]) for r in scans if r["arm"] == "scan_quad")
    return old, native, tiles, counters, quad


@dataclass(frozen=True)
class Scenario:
    name: str
    l2: float = 1
    dram: float = 1
    key_share: float | None = None
    main: str = "proxy"
    priority: int = 0


def scenarios(quad):
    yield Scenario("v7")
    yield Scenario("nominal")
    yield Scenario("equal_client")
    yield Scenario("per_source")
    for label, factor in (("075", .75), ("125", 1.25)):
        yield Scenario("l2_" + label, l2=factor)
        yield Scenario("dram_" + label, dram=factor)
        yield Scenario("both_" + label, l2=factor, dram=factor)
    yield Scenario("l2_050", l2=.5)
    yield Scenario("dram_0875", dram=.875)
    yield Scenario("k_quad", key_share=quad)
    yield Scenario("k_cold", key_share=1.)
    yield Scenario("main_half_reads", main="half")
    yield Scenario("main_mid_reads", main="mid")
    yield Scenario("main_cold", main="cold")
    yield Scenario("cold_both", key_share=1., main="cold")
    yield Scenario("scan_first", priority=1)
    yield Scenario("main_first", priority=2)


def service(one, counter, case, per_source):
    """Use unmodified per-request bytes when reducing a port's capacity."""
    # V7 ceiling.point at 2730 MHz. The recorded tile already includes launch.
    board = Board(SMS, MHZ, 118, 1071, 136, 325, int(one["visibility_cycles_per_tile"]),
                  float(one["l2_gbps"]) * case.l2, float(one["dram_gbps"]) * case.dram)
    query = int(one["index_query_bytes"])
    ids = int(one["id_write_bytes"])
    scan = int(one["index_bytes"]) - ids
    share = float(one["key_external_share"]) if case.key_share is None else case.key_share
    external = query + (scan - query) * share
    main = float(one["proxy_l2_bytes"])
    reads, writes = (int(counter[f"dram_{op}_bytes"]) for op in ("read", "write"))
    # Writebacks can cross range boundaries. Hold the observed DRAM writes
    # fixed in both read-only perturbations. Cold is a total byte stress.
    dram = {"proxy": reads + writes, "half": reads / 2 + writes,
            "mid": (reads + int(counter["l2_read_bytes"])) / 2 + writes, "cold": main}[case.main]
    ledger = dict(scan_l2=scan, scan_dram=external, stores=ids, main_l2=main, main_dram=dram)
    # V7 averages the Q + K offer. The phase-aware model applies reuse to K only.
    legacy = case.name == "v7"
    delivery = Delivery(external / scan if legacy else share, dram / main, int(one["join_cycles"]))
    if case.name in ("equal_client", "per_source"):
        per_source = case.name == "per_source"
    grid = Grid(ids // TILES, board.dram_cycles, case.priority, query_bytes=0 if legacy else query // TILES,
                per_source=per_source and not (legacy or case.priority))
    return board, delivery, grid, ledger, share


def audit(run, b, ledger, arm, board, isolated_main, measured, control):
    """Check both link budgets, ownership, the complete service and the drain."""
    require(run["completed_rows"] == ROWS * b and run["joins"] == b
            and run["admissions"] == b * TILES and not run["reused"] and not run["prep_pressure"]
            and all(0 <= run["peak_" + k] <= 1 + 1e-9 for k in ("l2", "dram")),
            f"Invalid resource or completion state {arm} B={b}")
    for field, count in ledger.items():
        close(run[field], b * count, field)
    for link, rate in (("l2", board.l2_gbps), ("dram", board.dram_gbps)):
        traffic = sum(ledger[f] for f in (f"scan_{link}", f"main_{link}", "stores"))
        require(run["cycles"] / MHZ + 1e-7 >= b * traffic / (1000 * rate), f"{link} floor")
    same(run["main_alone"] / MHZ, isolated_main - b * measured, "Main isolated floor")
    same(run["consumer_pressure"] / MHZ, (run["main_alone"] + run["main_joint"]) / MHZ, "Main wait")
    same(run["scan_pressure"] / MHZ, (run["scan_alone"] + run["scan_joint"]) / MHZ, "Scan wait")
    if b == 1 or arm == "serial" or ledger["main_l2"] == 0:
        for f in ("scan_joint", "main_joint"):
            same(run[f] / MHZ, 0, f)
    core = run["cycles"] / MHZ
    row = {"batch": b, "main_floor_us": b * measured, "conversion_us": 0, "dispatch_us": control,
           arm + "_main_loss_us": run["consumer_pressure"] / MHZ,
           arm + "_core_us": core, arm + "_us": core + control}
    events = [{f + "_us": v / MHZ for f, v in t.items()} for t in run["timeline"]]
    return timeline(row, events, arm)


def compare(native, row):
    """The four-policy control is defined only at the simultaneous acquisitions."""
    row.update(native_source="measured RTX 5090 serial", andante_source="model prediction",
               native_us=float(native["native_us"]), best_native_us="", best_native_over_async="",
               v7_best_native_over_async="", best_native_source=native["best_native_source"])
    if native["best_native_source"] == "measured":
        row["best_native_us"] = float(native["best_native_us"])
        row["best_native_over_async"] = row["best_native_us"] / row["async_us"]
        row["v7_best_native_over_async"] = float(native["best_native_over_async"])
    for field in RATIOS:
        a, b = field.split("_over_")
        row[field] = row[a + "_us"] / row[b + "_us"]
    for field in ("serial_us", "async_us", *RATIOS):
        old = row["v7_" + field] = float(native[field])
        row[field + "_vs_v7_pct"] = 100 * (row[field] / old - 1)


def replay(engine, key, old, native, tiles, counter, cases, per_source):
    p, n, offset = key
    one = old[*key, 1]
    measured = float(one["main_floor_us"])
    profile = CONTINUOUS_PROFILES[p]
    solo_scan, results, events = {}, [], []
    for case in cases:
        board, delivery, grid, ledger, share = service(one, counter, case, per_source)
        main_solo = max(measured, ledger["main_l2"] / (1000 * board.l2_gbps),
                        ledger["main_dram"] / (1000 * board.dram_gbps))

        def execute(size, arm, control, *, isolated=False):
            # Preserve the issue/refill policy. Suppress only the Main offer to
            # measure Indexer time to last visibility without Main interference.
            traffic = dict(ledger, main_l2=0., main_dram=0.) if isolated else ledger
            demand = [(*tile, traffic["main_l2"] / TILES) for tile in tiles]
            run = simulate(engine, board, profile, demand, measured, batch=size, overlap=arm == "async",
                           warm=0, epochs=1, batch_barrier=True, delivery=delivery, grid=grid)
            parts = audit(run, size, traffic, arm, board, size * (measured if isolated else main_solo),
                          measured, control)
            return run, parts

        for b in SIZES:
            k = (*key, b)
            base = old[k]
            control = float(base["dispatch_us"])
            serial, _ = execute(b, "serial", control)
            joint, parts = execute(b, "async", control)
            # Isolated scan service depends only on these conditions.
            tag = b, board, share, case.name == "v7"
            if tag not in solo_scan:
                solo_scan[tag] = execute(b, "async", control, isolated=True)[1]["last_visible_us"]
            busy = b * measured + joint["consumer_pressure"] / MHZ
            row = dict(scenario=case.name, profile=p, length=n, batch=b, offset=offset,
                       per_source=int(grid.per_source), priority=grid.priority,
                       l2_gbps=board.l2_gbps, dram_gbps=board.dram_gbps, key_external_share=share,
                       **{name + "_bytes": b * v for name, v in ledger.items()},
                       dispatch_us=control, main_floor_us=b * measured, main_solo_us=b * main_solo,
                       main_busy_us=busy, main_slowdown=busy / (b * main_solo),
                       scan_solo_us=solo_scan[tag], scan_visible_us=parts["last_visible_us"],
                       scan_slowdown=parts["last_visible_us"] / solo_scan[tag],
                       serial_us=serial["cycles"] / MHZ + control, async_us=joint["cycles"] / MHZ + control,
                       async_overlap_us=joint["concurrent_cycles"] / MHZ,
                       async_peak_l2=joint["peak_l2"], async_peak_dram=joint["peak_dram"])
            for arm, run in (("serial", serial), ("async", joint)):
                for field in ("scan_alone", "main_alone", "scan_joint", "main_joint", "l2_busy", "dram_busy"):
                    row[f"{arm}_{field}_us"] = run[field] / MHZ
                if case.name == "v7":
                    close(row[arm + "_us"], base[arm + "_us"], k)
                    for field in ("scan_joint", "main_joint", "peak_l2", "peak_dram"):
                        same(run[field], float(base[arm + "_" + field]), f"V7 {field} {k}")
                if case.name == "nominal":
                    for i, t in enumerate(run["timeline"]):
                        events.append(dict(profile=p, length=n, batch=b, offset=offset, arm=arm,
                                           request=i, **{f + "_us": v / MHZ for f, v in t.items()}))
            if b == 1:
                serial_one = serial["cycles"]
                close(row["serial_us"], row["async_us"], k)
                close(row["scan_slowdown"], 1, k)
            close(serial["cycles"], b * serial_one, k)
            compare(native[k], row)
            results.append(row)
    return results, events


def reduce_offsets(rows):
    common = ("scenario", "profile", "length", "batch", "native_source", "andante_source", "best_native_source")
    base = rows[0]
    require([r["offset"] for r in rows] == list(OFFSETS)
            and all(r[f] == base[f] for f in common for r in rows), "Unpaired offsets")
    out = {f: base[f] for f in common}
    for f in base:
        if f not in common and f != "offset":
            out[f] = "" if base[f] == "" else median(r[f] for r in rows)
    return out


def ranges(label, points):
    """Extrema of individual three-offset medians. Keep deficits and crossings."""
    for scope, rows in (("all", points), ("multi", [r for r in points if r["batch"] > 1]),
                        ("multi_anchor", [r for r in points if r["batch"] == BATCHES[r["length"]]])):
        result = dict(scenario=label, scope=scope, configurations=len(rows))
        for f in (*RATIOS, "best_native_over_async", "scan_slowdown", "main_slowdown",
                  "async_us_vs_v7_pct", "async_us_vs_nominal_pct"):
            values = [r[f] for r in rows if r[f] != ""]
            result[f + "_min"] = min(values)
            result[f + "_max"] = max(values)
            if f in (*RATIOS, "best_native_over_async"):
                result[f + "_n"] = len(values)
                result[f + "_below_1"] = sum(v < 1 for v in values)
                result[f + "_new_losses"] = sum(r[f] != "" and r[f] < 1 <= r["v7_" + f] for r in rows)
                result[f + "_recovered"] = sum(r[f] != "" and r["v7_" + f] < 1 <= r[f] for r in rows)
        yield result


def run(root, out, jobs, per_source):
    require(jobs > 0, "Expected a positive worker count")
    old, native, tiles, counters, quad = inputs(root)
    cases = list(scenarios(quad))
    engine = ensure_engine_binary()

    def work(key):
        return replay(engine, key, old, native, tiles[key], counters[key], cases, per_source)

    table, events = {}, []
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        for rows, times in pool.map(work, KEYS):
            table.update({(r["scenario"], *identity(r)): r for r in rows})
            events.extend(times)
    require(len(table) == len(cases) * len(GRID), "Incomplete replay")
    require(len(events) == 2 * sum(k[-1] for k in GRID), "Incomplete nominal timeline")
    details, summary, envelope = [], [], []
    for case in cases:
        points = []
        for p, n in SHAPES:
            for b in SIZES:
                group = []
                for off in OFFSETS:
                    k = p, n, off, b
                    row = table[case.name, *k]
                    ref = table["nominal", *k]
                    row["async_us_vs_nominal_pct"] = 100 * (row["async_us"] / ref["async_us"] - 1)
                    group.append(row)
                details.extend(group)
                points.append(reduce_offsets(group))
        summary.extend(points)
        envelope.extend(ranges(case.name, points))
    out.mkdir(parents=True)
    write(out, "by-offset.csv", details)
    write(out, "summary.csv", summary)
    write(out, "scenarios.csv", envelope)
    write(out, "timelines.csv", events)
    (out / "inputs.json").write_text(json.dumps(dict(inputs=INPUTS, per_source=per_source), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    prepare = actions.add_parser("stage")
    prepare.add_argument("archive", type=Path)
    prepare.add_argument("out", type=Path)
    replay_cmd = actions.add_parser("run")
    replay_cmd.add_argument("root", type=Path)
    replay_cmd.add_argument("out", type=Path)
    replay_cmd.add_argument("--jobs", type=int, default=2)
    replay_cmd.add_argument("--per-source", action="store_true",
                            help="Use per-source max-min for nominal and sensitivity scenarios")
    args = parser.parse_args()
    if args.action == "stage":
        stage(args.archive, args.out)
    else:
        run(args.root, args.out, args.jobs, args.per_source)
