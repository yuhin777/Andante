"""Pair the single-stream Native measurement with the frozen calibration run."""

import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from confirmed import BATCHES, CASES, GROUPS, KEYS, OFFSETS, PREPARED, check, close, records, require, write
from measure import measurements
import batched_report as audit

CAMPAIGN = PREPARED.with_name("20261221-native-batched")
FETCH = Path("fetch-matrixa/artifacts")
BUNDLE = "9ee3d14566be5f5c7b8b86696d3586a0ebf8535a7aa4eafc9c9ee094f0c2db4d"
RECORDS_SHA = "8b75ae00e8af48839957705f70b775dd57d1daa430557728326158a69db96f79"
TIMES = ("native_us", "native_serial_us", "native_pipeline_us", "native_barrier_us",
         "native_batched_us", "best_native_us", "prior_native_serial_us",
         "prior_native_pipeline_us", "prior_native_us")


def pair(key, row, prior):
    """Use a fixed primary arm even when a different measured schedule wins."""
    require(row["bundle"] == BUNDLE and row["same_environment"] == "True"
            and row["native_board"] == row["prior_board"] == prior["native_board"]
            and row["prior_sha256"] == prior["native_sha256"]
            and row["prior_optimized_arm"] == prior["native_arm"]
            and "confirmed/" + row["raw"] == prior["raw"], f"Different E4 acquisitions {key}")
    for a in ("serial", "pipeline"):
        close(row[f"prior_{a}_us"], prior[f"native_{a}_us"], key)
    close(row["prior_optimized_us"], prior["native_us"], key)
    times = {a: float(row[a + "_us"]) for a in audit.ARMS}
    best = min(times, key=times.get)
    require(best == row["best_arm"], f"Different four-arm selection {key}")
    close(times[best], row["best_us"], key)
    return dict(
        profile=key[0], length=key[1], offset=key[2], batch=key[3],
        native_arm="serial", native_us=times["serial"],
        **{f"native_{a}_us": t for a, t in times.items()},
        best_native_arm=best, best_native_us=times[best],
        prior_native_serial_us=prior["native_serial_us"], prior_native_pipeline_us=prior["native_pipeline_us"],
        prior_native_arm=prior["native_arm"], prior_native_us=prior["native_us"],
        native_board=row["native_board"], raw=str(FETCH / prior["raw"]), native_sha256=row["native_sha256"],
        calibration_board=prior["native_board"], calibration_raw=prior["raw"],
        calibration_sha256=prior["native_sha256"], conversion_us=prior["conversion_us"],
        map_attention_us=prior["map_attention_us"], trace_board=prior["trace_board"],
        trace_sha256=prior["trace_sha256"])


def check_observations(signed):
    """Bind the complete timing campaign independently of the transport receipt."""
    lines = "".join(f"{signed[k]}  {k}\n" for k in sorted(signed))
    require(len(signed) == len(KEYS) and audit.digest(lines.encode()) == RECORDS_SHA,
            "Four-arm observations differ from the archived campaign")


def matched(archive, directory):
    root = archive / CAMPAIGN
    manifest = root / "frozen/manifest.json"
    check(manifest, BUNDLE)
    for name, sha in json.loads(manifest.read_bytes()).items():
        check(manifest.parent / name, sha)
    receipt = json.loads((root / FETCH.parent / "artifact-manifest.json").read_bytes())
    require(receipt["status"] == "verified", "Unverified four-arm acquisition")
    signed = {}
    for p, n, off in KEYS:
        for filename in ("b1.json", f"b{BATCHES[n]}.json", "run.json"):
            rel = f"confirmed/{off}/{n}/{p}/{filename}"
            check(root / FETCH / rel, receipt["files"][rel]["sha256"])
            if filename == "run.json":
                signed[rel] = receipt["files"][rel]["sha256"]
    check_observations(signed)
    previous = measurements(archive)
    audit.report(root / FETCH / "confirmed", archive / PREPARED / "confirmed", directory)
    current = records(directory / "by-offset.csv")
    require(current.keys() == previous.keys(), "Mismatched Native campaigns")
    return {k: pair(k, current[k], previous[k]) for k in CASES}


def report(archive, output):
    output.mkdir(parents=True)
    data = matched(archive, output / "audit")
    rows = []
    for p, n, b in GROUPS:
        group = [data[p, n, o, b] for o in OFFSETS]
        rows.append(dict(profile=p, length=n, batch=b, native_arm="serial",
                         **{k: median(r[k] for r in group) for k in TIMES},
                         **{a + "_selections": sum(r["best_native_arm"] == a for r in group)
                            for a in audit.ARMS}))
    write(output, "by-offset.csv", list(data.values()))
    write(output, "summary.csv", rows)


def validate(archive, operator):
    data = records(operator / "by-offset.csv")
    with TemporaryDirectory() as tmp:
        expected = matched(archive, Path(tmp))
    require(data.keys() == expected.keys(), "Incomplete four-arm E4 table")
    for key, row in expected.items():
        require(data[key] == {k: str(v) for k, v in row.items()}, f"Changed E4 pairing {key}")
