"""Audit finite prepared E5 sweeps and bound changes to Indexer tile scheduling.

Run with STUDY (batches.csv, timelines.csv, optionally tiles.csv) and a new
OUT directory. All bounds keep Main service, visibility, conversion and dispatch.
The four-row cases are relaxations. No alternate hardware latency is predicted.
"""

import argparse
import csv
import hashlib
from heapq import heapreplace
from math import ceil, isclose, isfinite
from pathlib import Path
from statistics import median

SMS, MHZ, JOIN = 170, 2730, 853 / 2730
ROWS, TILES, BLOCK = 1024, 128, 1088
L2, DRAM = 6246.17134341 * 1000, 1669.87321234 * 1000  # V6 bytes per microsecond
HEADS = dict(csa=64, glm=32, ernie=64, kimi=32, mistral=32, ax=64, dots_bf=64)
OFFSETS = (200000, 300000, 400000)
BATCHES = range(1, 17)
KEYS = [(p, 131072 << i, o) for p in HEADS for i in range(4) for o in OFFSETS]


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def same(x, y, reason):
    check(isfinite(x) and isclose(x, y, rel_tol=1e-9, abs_tol=1e-7), reason)


def read(path):
    with path.open(newline="") as stream:
        yield from csv.DictReader(stream)


def rates(row):
    """Use the V7 same-device probes. V6 embeds its original calibration."""
    if row.get("model_version", "V6") == "V6":
        check("l2_gbps" not in row and "dram_gbps" not in row, "Unexpected V6 link calibration")
        return L2, DRAM
    check(row["model_version"] == "V7" and "l2_gbps" in row and "dram_gbps" in row,
          "Missing V7 link calibration")
    l2, dram = 1000 * float(row["l2_gbps"]), 1000 * float(row["dram_gbps"])
    check(isfinite(l2) and 0 < dram <= l2, "Invalid link calibration")
    return l2, dram


def load(study, scenario):
    rows, times = {}, {}
    grid = {(*k, b) for k in KEYS for b in BATCHES}
    for name in ("batches", "timelines"):
        for r in read(study / (name + ".csv")):
            if r["scenario"] != scenario:
                continue
            key = r["profile"], int(r["length"]), int(r["offset"]), int(r["batch"])
            check(key in grid, f"Unexpected shape {key}")
            if name == "batches":
                check(key not in rows, f"Duplicate batch {key}")
                rows[key] = r
            else:
                arm, i = r["arm"], int(r["request"])
                tag = (*key, arm, i)
                check(arm in ("serial", "async") and 0 <= i < key[-1] and tag not in times,
                      f"Invalid request {tag}")
                times[tag] = {k: float(v) for k, v in r.items() if k.endswith("_us")}
    check(set(rows) == grid and len(times) == 2 * sum(k[-1] for k in grid),
          f"Incomplete {scenario} sweep")
    check(len({(r.get("model_version", "V6"), r["board"], rates(r)) for r in rows.values()}) == 1,
          "Expected one model, device and link calibration across all shapes")
    return rows, times


def load_tiles(path):
    """Optional one-request body + retirement from the same service template."""
    table, publication = {}, {}
    for r in read(path):
        key = (r.get("workload", r.get("profile")), int(r.get("context", r.get("length"))),
               int(r["offset"]))
        i = int(r["tile"])
        body, retirement = int(r["body"]), int(r["retirement"])
        tile = table.setdefault(key, [None] * TILES)
        check(0 <= i < TILES and tile[i] is None and min(body, retirement) > 0,
              f"Invalid tile {key} {i}")
        tile[i] = (body + retirement) / MHZ
        publication[key] = publication.get(key, 0) + retirement
    check(set(table) == set(KEYS) and all(None not in v for v in table.values()),
          "Incomplete service templates")
    return table, publication


def timeline(row, events, arm):
    """Partition elapsed time by the Main queue. Scan loss can overlap Main loss."""
    b = int(row["batch"])
    check(len(events) == b and events[0]["scan_us"] == 0, "Missing first scan")
    if b > 1 and arm == "async":
        check(events[1]["scan_us"] == 0, "Expected immediate cross-request refill")
    prev = busy = queued = 0.
    order = sorted(events, key=lambda t: t["consume_us"])
    check([t["joined_us"] for t in order] == sorted(t["joined_us"] for t in events),
          "Main no longer follows the ready queue")
    for i, t in enumerate(order):
        check(t["prepare_us"] == t["prepared_us"] == 0
              and 0 <= t["scan_us"] < t["visible_us"] < t["joined_us"]
              <= t["consume_us"] < t["complete_us"], "Invalid handoff")
        same(t["joined_us"] - t["visible_us"], JOIN, "Visibility delay changed")
        same(t["consume_us"], max(prev, t["joined_us"]), "Unexplained Main gap")
        if arm == "serial":
            check(t == events[i], "Serial order changed")
            same(t["scan_us"], prev, "Serial boundary changed")
        queued += t["consume_us"] - t["joined_us"]
        busy += t["complete_us"] - t["consume_us"]
        prev = t["complete_us"]
    first = order[0]["consume_us"]
    last = max(t["visible_us"] for t in order)
    same(prev, float(row[arm + "_core_us"]), "Missing drain")
    same(prev + float(row["conversion_us"]) + float(row["dispatch_us"]),
         float(row[arm + "_us"]), "Outside-core charge changed")
    loss = float(row[arm + "_main_loss_us"])
    same(busy, float(row["main_floor_us"]) + loss, "Main service mismatch")
    check(loss >= -1e-7 and prev >= busy + first - 1e-7, "Negative queue component")
    return dict(first_main_us=first, later_idle_us=max(0., prev - busy - first),
                last_visible_us=last, drain_after_visible_us=prev - last,
                mean_queue_us=queued / b, main_loss_us=loss)


def geometry(p, n):
    """Every half-tile has the same rounded prefix as its eight-row parent."""
    def groups(i):
        frontier = n - ROWS + i
        if p in ("csa", "glm"):
            frontier //= 4
        if p == "ernie":
            frontier -= 128
        return ceil(frontier / 16)

    full = [groups(i) for i in range(8, ROWS + 1, 8)]
    check(full == [groups(i) for i in range(4, ROWS, 8)], "Recompute split traffic")
    return full


def capacity(b):
    jobs = TILES * b
    waves = ceil(jobs / SMS)
    tail = jobs - (waves - 1) * SMS
    # Only split the final r parents if both halves fit on distinct sites.
    split = tail if 2 * tail <= SMS else 0
    return dict(waves=waves, tail=tail, occupancy=jobs / (waves * SMS),
                four_waves=ceil(2 * jobs / SMS), split_tiles=split)


def ideal_time(tile, b, main):
    """List scheduling diagnostic with measured-template durations, ignoring pressure."""
    free = [0.] * SMS
    ready = []
    for _ in range(b):
        last = 0.
        for duration in tile:
            done = free[0] + duration
            heapreplace(free, done)
            last = max(last, done)
        ready.append(last + JOIN)
    end = 0.
    for start in sorted(ready):
        end = max(end, start) + main
    return end


def bound(b, main, memory, work, shortest, longest, jobs=TILES):
    """A lower time bound over all orders with identical request templates.

    Before the j-th join at least j complete sets must have retired. One
    producer served ceil(j * jobs / SMS) jobs or more. Main still owes at
    least b - j + 1 whole grids. Each job occupies one site through stores.
    """
    return max(memory, max(max(longest, j * work, ceil(j * jobs / SMS) * shortest)
                           + JOIN + (b - j + 1) * main for j in range(1, b + 1)))


def pressure(row, parts, publication):
    """V7 cycle counters distinguish scan body, producer ownership and link use."""
    b = int(row["batch"])
    cycles = float(row["async_core_us"]) * MHZ
    scan, stores = float(row["async_scan_cycles"]), float(row["async_stores"])
    same(stores, float(row["id_write_bytes"]), "Missing ID writes")
    for link, suffix in (("l2", "_bytes"), ("dram", "_external_bytes")):
        same(float(row["async_scan_" + link]) + stores, float(row["index" + suffix]),
             f"Inconsistent producer {link} traffic")
        same(float(row["async_main_" + link]), float(row["main" + suffix]),
             f"Inconsistent Main {link} traffic")
    joint = float(row["async_scan_joint"])
    same((joint + float(row["async_scan_alone"])) / MHZ, float(row["async_scan_loss_us"]),
         "Inconsistent scan pressure")
    same(float(row["async_main_joint"]) / MHZ, parts["main_loss_us"], "Inconsistent Main pressure")
    # Each publication keeps its own producer busy after the scan body.
    # The measured producer window ends before the last join and Main drain.
    window = parts["last_visible_us"] * MHZ * SMS
    share = dict(owned_fraction=(scan + b * publication) / window,
                 publication_fraction=b * publication / window,
                 l2_saturated_fraction=float(row["async_l2_busy"]) / cycles,
                 dram_saturated_fraction=float(row["async_dram_busy"]) / cycles)
    check(all(-1e-9 <= x <= 1 + 1e-9 for x in share.values()), "Impossible V7 utilization")
    return dict(**share, scan_joint_us=joint / MHZ)


def analyze(key, row, solo, times, tile, publication=None):
    p, n, offset, b = key
    r = {k: float(v) for k, v in row.items() if k.endswith(("_bytes", "_us"))}
    check(all(isfinite(x) and x >= 0 for x in r.values()) and r["prepare_us"] == 0,
          f"Invalid charges {key}")
    for k in ("sha256", "trace_sha256", "board"):
        check(row[k] == solo[k], f"Service source changed {key}")
    # Dispatch is a batch-level input and need not scale with B.
    for k in ("main_floor_us", "index_floor_us", "conversion_us", "serial_core_us",
              "main_bytes", "main_external_bytes", "index_external_bytes"):
        same(r[k], b * float(solo[k]), f"Template changed {key} {k}")
    if b == 1:
        same(r["serial_us"], r["async_us"], "B=1 arms differ")
        check(r["async_overlap_us"] == 0 and times[*key, "serial", 0] == times[*key, "async", 0],
              "B=1 timeline mismatch")
    timeline(row, [times[*key, "serial", i] for i in range(b)], "serial")
    events = [times[*key, "async", i] for i in range(b)]
    parts = timeline(row, events, "async")
    one = times[p, n, offset, 1, "async", 0]

    shape = capacity(b)
    split = shape["split_tiles"]
    groups = geometry(p, n)
    k = 512 if p in ("csa", "glm") else 2048
    q = b * ROWS * (HEADS[p] // 16) * 1152
    ids = b * ROWS * k * 4
    key_bytes = b * BLOCK * sum(groups)
    extra = BLOCK * sum(groups[TILES - split:])
    check(q == r.get("index_query_bytes", r.get("conversion_query_bytes"))
          and ids == r["id_read_bytes"] == r["id_write_bytes"]
          and r["index_bytes"] == q + ids + key_bytes, f"Unexpected scan traffic {key}")
    spill = (r["index_external_bytes"] - q - ids) / key_bytes
    check(0 <= spill <= 1, "Invalid K traffic")
    l2, dram = rates(row)

    def memory(more, fraction=spill):
        # Hold the fitted K spill fraction constant for any duplicated reads.
        return max((r["main_bytes"] + r["index_bytes"] + more) / l2,
                   (r["main_external_bytes"] + r["index_external_bytes"] + fraction * more) / dram)

    same(memory(0), r["sparse_memory_floor_us"], f"Bandwidth floor changed {key}")
    # A second traffic source can only slow the same Main path. Its
    # isolated bandwidth penalty (if any) is already in this grid duration.
    main = one["complete_us"] - one["consume_us"]
    check(all(e["complete_us"] - e["consume_us"] >= main - 1e-6 for e in events),
          f"Faster than solo Main {key}")
    charge = r["dispatch_us"] + r["conversion_us"]
    index = r["index_floor_us"] / b
    mean = index * SMS / TILES
    # Even perfect selector service cannot skip the frame clocks and ID sends.
    frame = 16 * (HEADS[p] // 2)
    min8 = (groups[0] * frame + 16 * k) / MHZ
    min4 = (groups[0] * frame + 8 * k) / MHZ
    check(mean >= min8, "Invalid compulsory clocks")
    # B=1 starts all 128 tiles at zero. Its last publication upper-bounds
    # every solo duration. Without scan pressure this maximum is exact.
    peak = one["visible_us"]
    lo = max(min8, TILES * mean - (TILES - 1) * peak)
    hi = peak if float(solo["async_scan_loss_us"]) == 0 else mean
    detail = (pressure(row, parts, publication) if publication is not None
              and row.get("model_version") == "V7" else {})
    if tile:
        same(sum(tile) / SMS, index, f"Tile residence mismatch {key}")
        lo, hi = min(tile), max(tile)
        forward = ideal_time(tile, b, main) + charge
        reverse = ideal_time(tile[::-1], b, main) + charge
        check(forward <= r["async_us"] + 1e-6, f"Negative contention {key}")
        detail.update(forward_unshared_us=forward, reverse_unshared_us=reverse,
                      reverse_unshared_gain=forward / reverse,
                      sharing_exposure_us=max(0., r["async_us"] - forward))
    if "tile_min_cycles" in row:
        low, high = float(row["tile_min_cycles"]) / MHZ, float(row["tile_max_cycles"]) / MHZ
        if tile:
            same(low, lo, "Tile minimum changed")
            same(high, hi, "Tile maximum changed")
        lo, hi = low, high
    check(min8 <= lo <= mean + 1e-7 and mean <= hi + 1e-7 and hi <= peak + 1e-7,
          "Invalid tile bounds")
    if tile or "tile_min_cycles" in row:
        if float(solo["async_scan_loss_us"]) == 0:
            same(hi, peak, "Isolated publication mismatch")
    reorder = bound(b, main, memory(0), index, lo, hi) + charge
    check(r["async_us"] >= reorder - 1e-6, f"Current schedule violates floor {key}")

    # Fixed hardware masked down to four rows. Drop startup, all selector
    # work and publication latency except scalar export, favoring the split.
    masked = bound(b, main, memory(key_bytes), 0, min4, min4, TILES * 2) + charge
    cached = bound(b, main, memory(key_bytes, 0), 0, min4, min4, TILES * 2) + charge
    # Counterfactual perfect halving includes retirement. Total site work
    # stays fixed. Adaptive splits only the last r parents in the last request.
    half = bound(b, main, memory(key_bytes), index, lo / 2, hi / 2, TILES * 2) + charge
    if split:
        # Relax unsplit jobs into two half-duration jobs too. For the
        # stronger traffic bound, charge extra reads only on the last r.
        # Every request still has full jobs. Either one site executes W
        # full jobs or all sites execute W - 1 plus at least one child
        # somewhere. This applies even with nonuniform completion order.
        first = lo + JOIN + b * main
        adaptive = max(first, bound(b, main, memory(extra), index, lo / 2, hi / 2, TILES * 2)) + charge
        last = (shape["waves"] - 1) * lo + min4 + JOIN + main
        adaptive_mask = max(memory(extra), last, first) + charge
    else:
        adaptive = adaptive_mask = reorder

    elapsed = r["async_us"]
    return dict(profile=p, length=n, offset=offset, batch=b, scenario=row["scenario"],
                **shape, async_us=elapsed, async_per_request_us=elapsed / b,
                serial_over_async=r["serial_us"] / elapsed, **parts, main_floor_us=r["main_floor_us"],
                extra_main_loss_us=max(0., parts["main_loss_us"] - b * float(solo["async_main_loss_us"])),
                charge_us=charge, scan_loss_us=r["async_scan_loss_us"],
                overlap_us=r["async_overlap_us"], key_bytes=key_bytes, k_spill=spill,
                id_bytes=ids, adaptive_extra_key_bytes=extra, adaptive_extra_k_ratio=extra / key_bytes,
                memory_floor_us=memory(0), four_memory_floor_us=memory(key_bytes),
                adaptive_memory_floor_us=memory(extra), index_floor_us=index * b,
                tile_lower_us=lo, tile_mean_us=mean, tile_peak_lower_us=hi,
                equal_service_visible_us=shape["waves"] * mean,
                reorder_floor_us=reorder, reorder_gain_cap=elapsed / reorder,
                masked_four_floor_us=masked, masked_four_gain_cap=elapsed / masked,
                masked_four_cached_gain_cap=elapsed / cached,
                masked_tail_floor_us=adaptive_mask, masked_tail_gain_cap=elapsed / adaptive_mask,
                ideal_four_floor_us=half, ideal_four_gain_cap=elapsed / half,
                ideal_tail_floor_us=adaptive, ideal_tail_gain_cap=elapsed / adaptive, **detail)


def transition(prev, current, after):
    fields = ("profile", "length", "offset", "scenario")
    check(all(prev[k] == current[k] == after[k] for k in fields)
          and prev["batch"] + 1 == current["batch"] == after["batch"] - 1
          and prev["waves"] == current["waves"] == after["waves"] - 1,
          "Mismatched transition")
    out = {k: current[k] for k in fields + ("batch",)}
    for name, a, z in (("fill", prev, current), ("next", current, after)):
        out[name + "_per_request_gain"] = a["async_per_request_us"] / z["async_per_request_us"]
        for k in ("async_us", "last_visible_us", "drain_after_visible_us", "first_main_us",
                  "later_idle_us", "main_floor_us", "main_loss_us", "scan_loss_us", "charge_us"):
            out[name + "_delta_" + k] = z[k] - a[k]
    return out


def reduce_offsets(group):
    check(sorted(x["offset"] for x in group) == list(OFFSETS), "Unpaired offsets")
    labels = ("profile", "length", "batch", "scenario")
    base = group[0]
    check(all(r[k] == base[k] for r in group for k in labels), "Unpaired shapes")
    return {k: v if k in labels else median(r[k] for r in group)
            for k, v in base.items() if k != "offset"}


def audit(study, out, scenario="nominal", tiles=None):
    rows, times = load(study, scenario)
    inputs = [study / name for name in ("batches.csv", "timelines.csv")]
    if tiles is None and (study / "tiles.csv").is_file():
        tiles = study / "tiles.csv"
    templates, publication = {}, {}
    if tiles is not None:
        templates, publication = load_tiles(tiles)
        inputs.append(tiles)
    data = {(*k, b): analyze((*k, b), rows[*k, b], rows[*k, 1], times,
                             templates.get(k), publication.get(k))
            for k in KEYS for b in BATCHES}
    changes = {(*k, b): transition(data[*k, b - 1], data[*k, b], data[*k, b + 1])
               for k in KEYS for b in (5, 9, 13)}
    out.mkdir(parents=True)
    with (out / "inputs.sha256").open("x") as f:
        for path in inputs:
            with path.open("rb") as src:
                print(hashlib.file_digest(src, "sha256").hexdigest(), " " + path.name, file=f)
    for name, table in (("by-offset", data), ("transitions", changes)):
        groups = {}
        for (p, n, _, b), row in table.items():
            groups.setdefault((p, n, b), []).append(row)
        for target, records in ((name, list(table.values())),
                                (name + "-medians", [reduce_offsets(g) for g in groups.values()])):
            with (out / (target + ".csv")).open("x", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)
            print(target, len(records))
    source = "extrema" if "tile_min_cycles" in next(iter(rows.values())) else "compulsory clocks"
    print("Service source:", "per-tile" if templates else source)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--scenario", choices=("nominal", "cold"), default="nominal")
    parser.add_argument("--tiles", type=Path, help="Override the optional B=1 tiles.csv")
    args = parser.parse_args()
    audit(args.study, args.out, args.scenario, args.tiles)
