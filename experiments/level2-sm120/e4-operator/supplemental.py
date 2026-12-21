"""Verify prepared Native Serial prefixes missing from the frozen four-arm sweep.

From experiments/level2-sm120, run
    python3 -B e4-operator/supplemental.py ARCHIVE NEW_OUTPUT [--partial]

ARCHIVE is the main checkout's experiments/level2-sm120 directory. Only
fetch-capacity and fetch-fill* are eligible new measurements. Diagnostic
timing trials and provisional group data never supply a timing. The optional
oom-history.csv preserves every observed failure even after a successful retry. Use
--partial to enumerate remaining work before the final acquisition.
"""

import argparse
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
import re
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from confirmed import BATCHES, KEYS, PREPARED, check, digest, require, write
from measure import BUNDLE_SHA, PAIRS, interval, summarize
from matched import BUNDLE, CAMPAIGN, FETCH, audit, check_observations

BOARD = "GPU-ff6e7247-c113-249a-6aa2-57c3a0409501"
HELD = {("mistral", 131072, 400000), ("glm", 262144, 400000)}
HOLDOUT = PREPARED.with_name("20261221-model-audit")
SWEEP = PREPARED.with_name("20261221-serial-sweep")
HOLD_RECEIPT = "6bfefde046f1712a420086f768feb6c9112f49b1edc8ca06fc4a755b426b9255"
HOLD_DRIVER = "05919aaad12fcd189fa87c826979582732c0c1d257a7960721122230c7caed4f"
CAPACITY_DRIVER = "c3d02f3745f00c4e4abe7335312e9ef215b97d840c6cbeb7ddbc3199dbe8e621"
GROUP_DRIVER = "aa7555f2843281e6518a48c9d505688d96492139374ae5a36ce08825ec741ed7"
DEFERRED_DRIVER = "5f68bc8ae11361fabfd25b8262b8fb0b6aeadf130dff4e5d07455faa032ccc43"
SIZES = range(1, 17)


def read(path):
    return json.loads(path.read_bytes())


def anchors(archive):
    """Bind every prefix to its existing acquisition, including the unmeasured B rows."""
    root = archive / CAMPAIGN / FETCH
    signed, data = {}, {}
    for key in KEYS:
        p, n, o = key
        rel = f"confirmed/{o}/{n}/{p}/run.json"
        signed[rel] = digest(root / rel)
        log = read(root / rel)
        require(log["device"]["uuid"] == BOARD and log["bundle"] == BUNDLE,
                f"Wrong reference board or bundle {key}")
        data[key] = log, signed[rel]
    check_observations(signed)
    return data


def acquisition(root, held=False):
    """Validate receipts, all raw data files and the transferred driver and kernels."""
    manifest = root / "artifact-manifest.json"
    if held:
        check(manifest, HOLD_RECEIPT)
    receipt, meta = read(manifest), read(root / "run.json")
    require(receipt["status"] == "verified" and meta["state"] == "succeeded"
            and meta["exit_code"] == 0 and meta["request"]["mode"] == "benchmark"
            and meta["resources"]["devices"] == [0], f"Unverified job {root}")
    sources = meta["source_files"]
    bundle = sources["bundle/manifest.json"]["sha256"]
    driver = sources["validate_curve.py" if held else "serial_sweep.py"]["sha256"]
    require(bundle in (BUNDLE, BUNDLE_SHA), f"Unknown prepared package {root}")
    if held:
        require(driver == HOLD_DRIVER and bundle == BUNDLE, "Wrong holdout driver")
    else:
        expected = (CAPACITY_DRIVER,) if root.name == "fetch-capacity" else (GROUP_DRIVER, DEFERRED_DRIVER)
        require(driver in expected, f"Unknown driver {root}")
    # Check individual source files against the original immutable manifest.
    stage = root.parent / root.name.removeprefix("fetch-")
    check(stage / ("validate_curve.py" if held else "serial_sweep.py"), driver)
    check(stage / "bundle/manifest.json", bundle)
    check(stage / "native.sh", sources["native.sh"]["sha256"])
    if not held:
        check(stage / "matrix.txt", sources["matrix.txt"]["sha256"])
    for f, h in read(stage / "bundle/manifest.json").items():
        require(sources["bundle/" + f]["sha256"] == h, f"Changed bundle source {f}")
    files = receipt["files"]
    artifacts = root / "artifacts"
    data = {str(p.relative_to(artifacts)) for p in (artifacts / "data").rglob("*") if p.is_file()}
    require(data and data == {k for k in files if k.startswith("data/")}, f"Incomplete receipt {root}")
    checklist = artifacts / "inventory/output.sha256"
    check(checklist, files["inventory/output.sha256"]["sha256"])
    lines = checklist.read_text().splitlines()
    require(len(lines) == len(data) and set(lines) == {f"{files[rel]['sha256']}  {rel}" for rel in data},
            f"Different data inventory {root}")
    for rel in data:
        check(artifacts / rel, files[rel]["sha256"])
    return artifacts / "data", bundle, driver


def requests(records, anchor, key, seen):
    """Validate the signed overlap and consistency across independently staged pieces."""
    p, n, offset = key
    reference = anchor["requests"]
    first = reference[0]
    require(len(records) <= 16 and all(len({r[k] for r in records}) == len(records)
            for k in ("seed", "hidden_sha256", "inputs_sha256", "ids_sha256")), f"Reused inputs {key}")
    for i, r in enumerate(records):
        v = r["validation"]
        seed = (713 if p == "csa" else 20261210) + offset + 97*i
        require((r["workload"], r["context"], r["rows"], r["seed"]) == (p, n, 1024, seed)
                and all(r[k] == first[k] for k in ("contract", "weights_sha256"))
                and v["rows"] == 1024 and v["backend"] == first["validation"]["backend"]
                and r["maps_sha256"].keys() == first["maps_sha256"].keys()
                and r["checked_sha256"] == r["results_sha256"], f"Invalid private request {key} #{i}")
        hashes = [r[k + "_sha256"] for k in ("weights", "inputs", "hidden", "ids", "output", "results")]
        hashes.extend([v["selected_score_bits_sha256"], *r["maps_sha256"].values()])
        if p == "csa":
            hashes.append(r["lse_sha256"])
            require(v["unique_winner_lists"] == 1024 and v["ids_sha256"] == r["ids_sha256"]
                    and v["output_sha256"] == r["output_sha256"]
                    and v["attention"]["fp8_weight_bound_violations"] == 0
                    and v["lse"]["max_abs"] <= v["lse"]["atol"], f"CSA validation failed {key} #{i}")
        else:
            require(v["ids_exact"] is True and v["mapped_support_exact"] is True
                    and r["lse_sha256"] is None, f"DSA validation failed {key} #{i}")
        require(all(isinstance(x, str) and re.fullmatch("[a-f0-9]{64}", x) for x in hashes),
                f"Missing input, map, score or output hash {key} #{i}")
        identity = tuple(r[k] for k in audit.MATCH) + (v["selected_score_bits_sha256"],)
        if i < len(reference):
            ref = reference[i]
            expected = tuple(ref[k] for k in audit.MATCH) + (ref["validation"]["selected_score_bits_sha256"],)
            require(identity == expected, f"Different four-arm request {key} #{i}")
        require(identity == seen.setdefault((*key, i), identity), f"Inconsistent request fragment {key} #{i}")


def telemetry(case, device):
    stamps = []
    for name in ("before", "after"):
        x = case[name]
        require(x["uuid"] == BOARD and x["driver_version"] == device["driver"], "Different telemetry board")
        stamps.append(datetime.strptime(x["timestamp"], "%Y/%m/%d %H:%M:%S.%f"))
    require(stamps == sorted(stamps), "Invalid measurement interval")
    return stamps


def memory(stats):
    a, r, peak, high, free, total = (stats[k + "_bytes"] for k in
        ("allocated", "reserved", "peak", "peak_reserved", "free", "total"))
    require(all(type(x) is int for x in (a, r, peak, high, free, total))
            and 0 < a <= r <= high <= total and a <= peak <= high and 0 <= free <= total,
            "Invalid GPU memory counters")


def elapsed(case, b):
    """Only paired-indexed, finite, unmarked single-stream durations can enter the table."""
    require(type(case["batch"]) is int and case["batch"] == b and case["rows"] == case["finite_rows"] == b*1024
            and case["arms"] == ["serial"] and case["pairs"] == PAIRS and case["warmups"] == 10
            and case["verified"] is True and case["inputs_verified"] is True,
            f"Unverified serial case B={b}")
    samples = case["samples"]
    require(len(samples) == PAIRS and all(set(s) == {"pair", "arm", "unmarked_us"}
            and type(s["pair"]) is int and s["pair"] == i and s["arm"] == "serial"
            and interval(s["unmarked_us"]) for i, s in enumerate(samples)),
            f"Invalid unmarked serial observations B={b}")
    value = median(s["unmarked_us"] for s in samples)
    require(interval(case["serial_us"]) and value == case["serial_us"], f"Incorrect median B={b}")
    memory(case["memory"])
    require(case["peak_bytes"] == case["memory"]["peak_bytes"], f"Wrong memory peak B={b}")
    return value


def outcome(log):
    """Return the first observed failure size. A preparation failure can precede its target."""
    counts, done = log["counts"], log["completed"]
    require(counts and all(type(b) is int and b in SIZES for b in counts + done + log["not_run"])
            and counts == sorted(set(counts)) and done == counts[:len(done)]
            and len(log["cases"]) == len(done), "Unexpected prefix plan or partial results")
    size = len(log["requests"])
    require(size >= max(done, default=0), "Fewer private inputs than timed requests")
    if log["status"] == "ok":
        require(not log["not_run"] and log["oom"] is None and done == counts
                and size == log.get("pool_size", max(counts)), "Incomplete successful run")
        return None
    failure = log["oom"]
    require(log["status"] == "oom" and failure and failure["resident_requests"] == size
            and (failure["error"] == "OutOfMemoryError" or any(term in failure["message"].lower()
                 for term in ("cuda out of memory", "cuda error: out of memory", "cudaerrormemoryallocation"))),
            "Missing direct CUDA OOM evidence")
    batch = failure["batch"]
    require(type(batch) is int and batch in SIZES, "Invalid OOM size")
    if log.get("defer_capture") and failure["phase"] in ("prepare", "capture"):
        require(not done and log["not_run"] == [b for b in counts if b != batch],
                "Deferred pool failed before measurement")
        if failure["phase"] == "capture":
            require(size == batch == log["pool_size"] and type(failure["request"]) is int
                    and 0 <= failure["request"] < size, "Invalid full-pool capture OOM")
            return batch
        require(failure["request"] == size and batch == size+1 <= log["pool_size"],
                "Wrong deferred preparation frontier")
        return batch
    require(done == [b for b in counts if b < batch]
            and log["not_run"] == [b for b in counts if b > batch], "Wrong OOM completion frontier")
    if failure["phase"] == "prepare":
        require(failure["request"] == size < batch and (batch == size+1 or batch in counts),
                "Preparation OOM does not match resident requests")
        return size + 1
    require(failure["phase"] in ("precheck", "warmup", "measure", "postcheck")
            and failure["request"] is None and batch in counts and batch <= size, "Wrong OOM phase")
    return batch


def check_captures(folder, start, log, driver):
    """Only a complete pool may supply timed prefixes after deferred capture."""
    defer = log.get("defer_capture", False)
    require(type(defer) is bool and start.get("defer_capture", False) is defer
            and (not defer or driver == DEFERRED_DRIVER), f"Invalid deferred mode {folder}")
    captures = log.get("captures", [])
    count = len(log["requests"]) if defer else 0
    failure = log["oom"] or {}
    if defer and failure.get("phase") == "prepare":
        count = 0
    elif defer and failure.get("phase") == "capture":
        count = failure["request"]
    require(len(captures) == count and {p.name for p in folder.glob("capture*.json")} ==
            {f"capture{i}.json" for i in range(count)}, f"Missing or unexpected capture evidence {folder}")
    accepted = folder / ("fallback" if log.get("fallback") else "group")
    for i, info in enumerate(captures):
        memory(info)
        name = f"capture{i}.json"
        require(info["request"] == i and info["seed"] == log["requests"][i]["seed"]
                and type(info["added_bytes"]) is int and info["added_bytes"] >= 0
                and read(folder / name) == info == read(accepted / name), f"Invalid graph allocation {i}")


def verify_fragment(folder, key, ref, bundle, driver, seen):
    """Admit only committed top-level cases from the verified or rebuilt pool."""
    log = read(folder / "run.json")
    require(log["schema"] == "sm120.native_serial.v1" and log["tier"] == "confirm"
            and log["boundary"] == "prepared_sparse" and log["rows"] == 1024
            and (log["workload"], log["context"], log["seed_offset"]) == key
            and log["bundle"] == bundle and log["source_sha256"] == driver
            and all(log["device"][k] == ref["device"][k] for k in (*audit.ENV, "gpu", "sms", "sm")),
            f"Different protocol or device {folder}")
    failed = outcome(log)
    grouped = driver != CAPACITY_DRIVER
    start = read(folder / "start.json")
    check_captures(folder, start, log, driver)
    common = ("schema", "tier", "boundary", "workload", "context", "seed_offset", "rows",
              "bundle", "source_sha256", "device", "counts")
    require(all(start[k] == log[k] for k in common), f"Different acquisition plan {folder}")
    if grouped:
        require(start["pool_size"] == log["pool_size"] and start["workers"] == log["workers"]
                and start["fallback"] is False
                and start["verify_each"] is (log["verify_each"] and not log["fallback"]),
                f"Changed verification mode {folder}")
        require(type(log["pool_size"]) is int and max(log["counts"]) <= log["pool_size"] <= 16
                and type(log["workers"]) is int and 1 <= log["workers"] <= 6
                and type(log["verify_each"]) is bool and type(log["fallback"]) is bool
                and log["inputs_verified"] is bool(log["completed"])
                and (not log["fallback"] or log["verify_each"])
                and log["fallback"] == (folder / "group/rejected.json").is_file(),
                f"Unverified request pool {folder}")
        accepted = folder / ("fallback" if log["fallback"] else "group")
    requests(log["requests"], ref, key, seen)
    require(len(log["memory"]) == len(log["requests"]), f"Missing allocation records {folder}")
    for i, (request, info) in enumerate(zip(log["requests"], log["memory"], strict=True)):
        name = f"request{i}.json"
        memory(info)
        require(info["request"] == i and info["seed"] == request["seed"]
                and all(type(info[k]) is int and info[k] > 0 for k in ("input_bytes", "result_bytes", "added_bytes"))
                and read(folder / name) == {"record": request, "memory": info}
                and (not grouped or read(folder / name) == read(accepted / name)),
                f"Wrong resident request {i} in {folder}")
    require({p.name for p in folder.glob("request*.json")} ==
            {f"request{i}.json" for i in range(len(log["requests"]))}
            and {p.name for p in folder.glob("b*.json")} == {f"b{b}.json" for b in log["completed"]},
            f"Orphaned or missing cases in {folder}")
    require((folder / "oom.json").exists() == bool(failed)
            and (not failed or read(folder / "oom.json") == log["oom"]), f"Missing OOM record {folder}")
    values, times = {}, []
    for b, case in zip(log["completed"], log["cases"], strict=True):
        name = f"b{b}.json"
        require(case == read(folder / name), f"Changed observation {folder / name}")
        if grouped:
            require(case["verify_each"] is log["verify_each"] and type(case["verify_each"]) is bool
                    and dict(case, inputs_verified=False) == read(accepted / name),
                    f"Stale observation after verification {folder / name}")
        times.extend(telemetry(case, log["device"]))
        values[b] = elapsed(case, b)
    require(times == sorted(times), f"Out-of-order observations {folder}")
    return log, values, failed


def controls(archive, refs, seen):
    """Re-read both historical curves and retain only the single-stream non-anchor cases."""
    data, bundle, _ = acquisition(archive / HOLDOUT / "fetch-holdout", held=True)
    for key in sorted(HELD):
        p, n, off = key
        folder = data / p
        raw = folder / "requests.json"
        log = read(raw)
        ref, _ = refs[key]
        require(log["schema"] == "sm120.holdout.v1" and log["manifest"] == bundle
                and (log["workload"], log["context"], log["offset"]) == key
                and log["device"] == ref["device"] and len(log["requests"]) == 16,
                f"Wrong holdout data {key}")
        requests(log["requests"], ref, key, seen)
        times = []
        for b in SIZES:
            file = folder / f"b{b}.json"
            case = read(file)
            times.extend(telemetry(case, log["device"]))
            value = summarize(case, b)["native_serial_us"]
            if b not in (1, BATCHES[n]):
                yield (*key, b), (value, file, raw)
        require(times == sorted(times), f"Out-of-order holdout {key}")


def plan(path):
    """Parse the exact workload list consumed by the collection shell."""
    cli = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    cli.add_argument("--batches", nargs="+", type=int, default=SIZES)
    cli.add_argument("--skip", nargs="+", type=int, default=())
    cli.add_argument("--workers", type=int, default=4)
    cli.add_argument("--pool-size", type=int)
    cli.add_argument("--verify-each", action="store_true")
    cli.add_argument("--defer-capture", action="store_true")
    groups = {}
    for line in path.read_text().splitlines():
        p, n, off, *options = line.split()
        key = p, int(n), int(off)
        args = cli.parse_args(options)
        counts = sorted(set(args.batches) - set(args.skip))
        require(key in KEYS and key not in groups and counts and set(counts) <= set(SIZES)
                and len(set(args.batches)) == len(args.batches), f"Unexpected command {line}")
        groups[key] = counts, args.pool_size or max(counts), args.workers, args.verify_each, args.defer_capture
    return groups


def fragments(archive, refs, seen):
    root = archive / SWEEP
    for job in sorted(root.glob("fetch-*")):
        if job.name != "fetch-capacity" and not job.name.startswith("fetch-fill"):
            continue
        data, bundle, driver = acquisition(job)
        expected = plan(job.parent / job.name.removeprefix("fetch-") / "matrix.txt")
        folders = sorted(data.glob("*/*/*/run.json"))
        require(folders, f"No completed workload in {job}")
        for raw in folders:
            off, length, profile = raw.parent.relative_to(data).parts
            key = profile, int(length), int(off)
            require(key in refs and key not in HELD, f"Ineligible or repeated holdout {key}")
            ref, _ = refs[key]
            log, values, failed = verify_fragment(raw.parent, key, ref, bundle, driver, seen)
            counts, size, workers, verify_each, deferred = expected.pop(key)
            require(log["counts"] == counts and set(counts).isdisjoint({1, BATCHES[key[1]]}),
                    f"Different prefix plan or repeated anchor {key}")
            require(log.get("defer_capture", False) is deferred, f"Different capture schedule {key}")
            if driver != CAPACITY_DRIVER:
                require(log["pool_size"] == size and log["workers"] == workers
                        and verify_each is (log["verify_each"] and not log["fallback"]),
                        f"Different group settings {key}")
            if job.name == "fetch-capacity":
                require(key[1:] == (1048576, 200000) and log["counts"] == [16], "Unexpected capacity trial")
            yield key, raw, log, values, failed
        require(not expected, f"Missing workload in {job}")


def classify(b, successes, failures, anchor):
    """Never infer a smaller B from a failed larger B, or infer through a larger measured B."""
    if b in successes:
        time, case, raw = successes[b]
        return "measured", time, case, raw, ""
    for direct in (True, False):
        for size, phase, path in reversed(failures):
            if direct and b == size:
                return "oom", "", path, path, f"Observed CUDA OOM during {phase} at prefix {size}"
            if not direct and max([anchor, *successes]) < size < b and phase in ("prepare", "capture"):
                return "not_run", "", path, path, f"Inferred from {phase} OOM at smaller pool size {size}"
    return "missing", "", None, None, "No eligible timing or capacity evidence"


def collect(archive, history=None):
    refs = anchors(archive)
    seen, successes, failures = {}, defaultdict(dict), defaultdict(list)
    for (p, n, off, b), entry in controls(archive, refs, seen):
        successes[p, n, off][b] = entry
    for key, raw, log, values, failed in fragments(archive, refs, seen):
        for b, value in values.items():
            require(b not in successes[key], f"Two eligible timings for {key} B={b}")
            successes[key][b] = value, raw.with_name(f"b{b}.json"), raw
        if failed:
            failures[key].append((failed, log["oom"]["phase"], raw))
            if "prepare_oom" in log["oom"]:
                failure = log["oom"]["prepare_oom"]
                require(failure["phase"] == "prepare" and failure["request"] == len(log["requests"])
                        and failure["batch"] == failure["request"]+1, "Invalid secondary preparation failure")
                failures[key].append((failure["batch"], "prepare", raw))

    rows, coverage = [], []
    for key in KEYS:
        p, n, off = key
        source = "heldout" if key in HELD else "supplemental"
        groups = defaultdict(list)
        if history is not None:
            for size, phase, raw in failures[key]:
                log = read(raw)
                failure = log["oom"]
                if phase != failure["phase"]:
                    failure = failure["prepare_oom"]
                retry = successes[key].get(size)
                history.append(dict(profile=p, length=n, offset=off, failed_prefix=size, phase=phase,
                                    request_index=failure["request"], resident_requests=failure["resident_requests"],
                                    planned=" ".join(map(str, log["counts"])),
                                    defer_capture=log.get("defer_capture", False),
                                    raw=str(raw.relative_to(archive)), sha256=digest(raw),
                                    recovered=bool(retry),
                                    timing_raw=str(retry[1].relative_to(archive)) if retry else "",
                                    timing_sha256=digest(retry[1]) if retry else ""))
        for b in SIZES:
            if b in (1, BATCHES[n]):
                continue
            status, value, raw, request, reason = classify(b, successes[key], failures[key], BATCHES[n])
            rows.append(dict(profile=p, length=n, batch=b, offset=off, status=status,
                             native_serial_us=value, source=source, native_board=BOARD if raw else "",
                             native_sha256=digest(raw) if raw else "",
                             raw=str(raw.relative_to(archive)) if raw else "", reason=reason,
                             request_sha256=digest(request) if request else "", anchor_sha256=refs[key][1]))
            groups[status].append(b)
        coverage.append(dict(profile=p, length=n, offset=off, source=source, anchors=f"1 {BATCHES[n]}",
                             **{s: " ".join(map(str, groups[s])) for s in ("measured", "oom", "not_run", "missing")}))
    return rows, coverage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--partial", action="store_true", help="Report cases still missing during collection")
    args = parser.parse_args()
    history = []
    rows, coverage = collect(args.archive, history)
    missing = sum(r["status"] == "missing" for r in rows)
    require(args.partial or not missing, f"{missing} cases still need evidence. Use --partial for the work list")
    args.output.mkdir(parents=True)
    write(args.output, "supplemental.csv", rows)
    write(args.output, "coverage.csv", coverage)
    if history:
        write(args.output, "oom-history.csv", history)


if __name__ == "__main__":
    main()
