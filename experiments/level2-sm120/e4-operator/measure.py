"""Validate measured prepared-input batches against the historical request identities."""

import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median
import sys

from confirmed import (BATCHES, CASES, KEYS, PREPARED, SOURCES, check, digest,
                       native_reference, records, require)

NATIVE = Path(__file__).resolve().parents[1] / "e05-operator/prefill/native"
sys.path.insert(0, str(NATIVE))
from dispatch import dispatch

BUNDLE_SHA = "4a9914e53c97c4245018bfa5dba0a9873ea232c2dc7955563e035d5ccf5c19c0"
RECORDS_SHA = "cc9d0a54cd957620972025998fefcdd0e48add1e2b8a3905afe034d2e852884e"
PAIRS = 21
ARMS = ("serial", "pipeline")
MARKS = ("marked_us", "index_us", "map_attention_us")
IDENTITY = ("workload", "context", "rows", "seed", "contract", "weights_sha256", "inputs_sha256",
            "hidden_sha256", "ids_sha256", "maps_sha256")
ENVIRONMENT = ("uuid", "driver", "torch", "cuda", "triton", "flashinfer", "flashinfer_revision",
               "verified_sources")


def interval(x):
    return type(x) in (int, float) and math.isfinite(x) and x > 0


def summarize(case, batch):
    require(case["batch"] == batch and case["finite_rows"] == 1024 * batch and case["pairs"] == PAIRS
            and case["verified"] is True and case["inputs_verified"] is True,
            "Unverified or incomplete prepared case")
    samples = case["samples"]
    expected = [(i, arm) for i in range(PAIRS) for arm in (ARMS if i % 2 == 0 else ARMS[::-1])]
    require([(x["pair"], x["arm"]) for x in samples] == expected,
            "Need one serial and pipeline replay in each pair")
    for x in samples:
        marked = batch == 1 and x["arm"] == "serial"
        fields = ("unmarked_us", *MARKS) if marked else ("unmarked_us",)
        require(all(interval(x[k]) for k in fields), "Invalid CUDA interval")
        if marked:
            require(math.isclose(x["marked_us"], x["index_us"] + x["map_attention_us"],
                                 rel_tol=0, abs_tol=0.5), "Inconsistent same-run stage times")
    times = [median(x["unmarked_us"] for x in samples if x["arm"] == arm) for arm in ARMS]
    diagnostics = {k: median(x[k] for x in samples if x["arm"] == "serial") if batch == 1 else ""
                   for k in MARKS}
    return {**native_reference(*times), **diagnostics}


def check_inputs(log, previous, key):
    batch = BATCHES[key[1]]
    gpu = log["device"]
    require(log["schema"] == "sm120.prepared.v1" and log["tier"] == "confirm"
            and log["boundary"] == "prepared_sparse" and not log.get("capacity_stop")
            and (log["workload"], log["context"], log["seed_offset"]) == key and log["rows"] == 1024
            and log["counts"] == [1, batch] and len(log["requests"]) == batch and len(log["cases"]) == 2,
            f"Unexpected measurement boundary or shape {key}")
    require(gpu["gpu"] == "NVIDIA GeForce RTX 5090" and gpu["sm"] == [12, 0] and gpu["sms"] == 170
            and re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", gpu["uuid"]),
            f"Expected an RTX 5090 target for {key}")
    environment = tuple(gpu[k] for k in ENVIRONMENT)
    same = environment == tuple(previous["device"][k] for k in ENVIRONMENT)
    changed = []
    for i, request in enumerate(log["requests"]):
        old = previous["requests"][i]
        require(all(request[k] == old[k] for k in IDENTITY), f"Request mismatch {key} at {i}")
        require(request["validation"]["rows"] == 1024 and
                request["results_sha256"] == request["checked_sha256"] and
                re.fullmatch("[a-f0-9]{64}", request["results_sha256"]),
                f"Unverified output {key} at {i}")
        diff = any(request[k] != old[k] for k in ("results_sha256", "output_sha256", "lse_sha256"))
        require(not (same and diff), f"Output changed on the same target {key} at {i}")
        changed.append(diff)
    return same, changed


def conversion(info, previous):
    expected = {k: v for k, v in previous.items() if k != "samples_us"}
    require(all(info[k] == v for k, v in expected.items()) and info["verified"] is True
            and info["history_bytes"] == info["map_bytes"] == 0 and info["requantize"] is False
            and info["logical_read_bytes"] == info["logical_write_bytes"]
            == info["query_bytes"] + info["append_bytes"], "Invalid conversion payload")
    samples = info["samples_us"]
    require(len(samples) == PAIRS and all(interval(x) for x in samples), "Invalid conversion samples")
    return median(samples)


def check_artifacts(path, log, previous):
    ids = log["ids"]
    require(ids == previous["ids"] and ids["file"] == "first.i32"
            and ids["sha256"] == log["requests"][0]["ids_sha256"], f"Wrong ID identity {path}")
    check(path.with_name("first.i32"), ids["sha256"])
    if "trace" in previous:
        require(log["trace"] == previous["trace"] and log["stops"] == previous["stops"],
                f"Changed selector traffic {path}")
    require(dispatch(log) == log["dispatch_sha256"], f"Changed kernels {path}")


def measurements(archive):
    """Use the signed-off full-operator logs only for provenance and request identity."""
    root = archive / PREPARED
    rows = {}
    bundle = root / "ready/bundle"
    check(bundle / "manifest.json", BUNDLE_SHA)
    manifest = json.loads((bundle / "manifest.json").read_bytes())
    for name, sha in manifest.items():
        check(bundle / name, sha)
    for source, sha in SOURCES.items():
        index = archive / source / "measurements.csv"
        check(index, sha)
        for (p, n, offset, batch), record in records(index).items():
            key = p, n, offset
            require(batch == BATCHES[n] and (*key, batch) not in rows, f"Invalid source {key}")
            raw = index.parent / record["raw"]
            check(raw, record["sha256"])
            previous = json.loads(raw.read_bytes())
            path = root / "confirmed" / str(offset) / str(n) / p / "run.json"
            log = json.loads(path.read_bytes())
            require(log["source_hashes"] == manifest, f"Mixed acquisition revisions {key}")
            same, changed = check_inputs(log, previous, key)
            check_artifacts(path, log, previous)
            conversion_us = conversion(log["conversion"], previous["conversion"])
            for b, case in zip((1, batch), log["cases"], strict=True):
                require(case == json.loads(path.with_name(f"b{b}.json").read_bytes()),
                        f"Unmatched batch file {key} B={b}")
                rows[*key, b] = dict(profile=p, length=n, batch=b, offset=offset,
                                     native_board=log["device"]["uuid"], trace_board=record["board"],
                                     same_environment=same, changed_results=sum(changed[:b]),
                                     conversion_us=conversion_us, **summarize(case, b),
                                     raw=str(path.relative_to(root)),
                                     native_sha256=digest(path), trace_sha256=record["sha256"])
    require(set(rows) == set(CASES), f"Expected {len(KEYS)} paired confirmations")
    require(len({r["native_board"] for r in rows.values()}) == 1, "Mixed GPU targets")
    # Bind the timing observations themselves as well as the acquisition code.
    signed = {r["raw"]: r["native_sha256"] for r in rows.values()}
    lines = "".join(f"{signed[k]}  {k}\n" for k in sorted(signed))
    require(len(signed) == len(KEYS) and hashlib.sha256(lines.encode()).hexdigest() == RECORDS_SHA,
            "Prepared observations differ from the archived campaign")
    return rows


def validate_table(archive, operator):
    """Recompute the E4 table before comparing to or staging measured data."""
    data = records(operator / "by-offset.csv")
    expected = measurements(archive)
    require(data.keys() == expected.keys(), "Incomplete E4 table")
    for key, row in expected.items():
        require(data[key] == {k: str(v) for k, v in row.items()}, f"Changed E4 record {key}")
