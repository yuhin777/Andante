"""Verify the fresh 5080 workers and export Main KV maps plus separate counters."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

import numpy as np

from acquire import (BUNDLE, DEVICE, DRIVER, LENGTH, METRICS, OFFSET, PHASES, PROFILES,
                     ROWS, check, save, sha)
from sm120.model.v11 import main_trace as mt


def doc(path):
    return json.loads(path.read_bytes())


def counters(path):
    with path.open() as f:
        header, units, *data = csv.reader(s for s in f if s.startswith('"'))
    check(len(data) == len(PROFILES), "Incomplete NCU panel")
    result = {}
    for index, (name, row) in enumerate(zip(PROFILES, data)):
        check(row[header.index("Kernel Name")] == "range" and
              int(row[header.index("ID")]) == index, f"Invalid range {name}")
        values = {}
        for key, label in METRICS.items():
            j = header.index(label)
            unit, scale = ("sector", 32) if key.startswith("l") else ("byte", 1)
            check(units[j] == unit, f"Wrong unit {label}")
            values[key] = int(row[j].replace(",", "")) * scale
        check(min(values.values()) >= 0 and values["lr"] > 0 and values["dr"] > 0,
              f"Bad counts {name}")
        result[name] = values
    return result


def integrity(raw):
    expected = {}
    for line in (raw / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ")
        check(name not in expected, "Duplicate file")
        expected[name] = digest
    actual = {str(p.relative_to(raw)): sha(p) for p in raw.rglob("*")
              if p.is_file() and p.name != "SHA256SUMS"}
    check(expected == actual, "Raw evidence changed")
    status = doc(raw / "status.json")
    check(status["bundle"] == BUNDLE and status["solo_counters"] == DRIVER and
          status["acquire"] == sha(Path(__file__).with_name("acquire.py")), "Wrong sources")
    check(tuple(r["phase"] for r in status["phases"]) == PHASES and
          all(r["returncode"] == 0 for r in status["phases"]), "Failed acquisition")


def records(raw):
    cases, devices = {}, []
    for phase in PHASES:
        attempts = sorted((raw / phase).iterdir())
        check(attempts and (phase != "time" or len(attempts) == 1), "Wrong worker count")
        for attempt in attempts:
            device = doc(attempt / "device.json")
            check(device["uuid"] == DEVICE and device["sms"] == 84 and
                  device["l2_bytes"] == 64 * 1024**2, "Wrong device")
            devices.append(device)
            for index, name in enumerate(PROFILES):
                path = attempt / name
                r = doc(path / "record.json")
                req = r["request"]
                check(r["phase"] == phase and r["batch"] == 1 and r["warmups"] == 10 and
                      r["offset"] == OFFSET and r["stages"] == ["mapping", "attention"],
                      f"Wrong acquisition window {path}")
                check(req["workload"] == name and req["context"] == LENGTH and req["rows"] == ROWS
                      and req["seed"] == OFFSET + (713 if name == "csa" else 20261210),
                      f"Wrong case {path}")
                width, _, _, _ = mt.GEOMETRY[name]
                check(len(r["layout"]) == (2 if name == "csa" else 1) and
                      all(t["contiguous"] and t["alignment"] == 0 and
                          t["shape"][-1] * t["itemsize"] == width for t in r["layout"]),
                      f"Wrong backing store {path}")
                if phase == "time":
                    cases[name] = path, r
                else:
                    base = cases[name][1]
                    fields = ("contract", "seed", "weights_sha256", "hidden_sha256", "inputs_sha256",
                              "ids_sha256", "maps_sha256", "output_sha256", "lse_sha256", "results_sha256")
                    check(r["range_id"] == index and r["layout"] == base["layout"] and
                          all(req[k] == base["request"][k] for k in fields) and
                          req["validation"]["backend"] == base["request"]["validation"]["backend"],
                          f"Mismatch between time and profiling {path}")
    for key in ("torch", "triton", "flashinfer_revision", "python", "driver", "cuda"):
        check(len({d[key] for d in devices}) == 1, f"Inconsistent {key}")
    return cases


def mapping(folder, record, name):
    req = record["request"]
    width, passes, heads, kernel = mt.GEOMETRY[name]
    calls = record["attention"]
    check(record["dispatch"]["status"] == "recorded" and
          len(calls) == (passes if kernel == mt.SGLANG else 1) and
          all(k.startswith(kernel) for k in calls), f"Unexpected dispatch {name}")
    check(record["ids"]["sha256"] == req["ids_sha256"] and
          set(record["maps"]) == set(req["maps_sha256"]), "Missing input")
    count = 512 if name in ("csa", "glm") else 2048
    raw = mt._read(folder / "first.i32", req["ids_sha256"])
    ids = np.frombuffer(raw, dtype="<i4").reshape(ROWS, count)
    mapped = {}
    for field, digest in req["maps_sha256"].items():
        content = mt._read(folder / (field + ".i32"), digest)
        mapped[field] = np.frombuffer(content, dtype="<i4").reshape(ROWS, -1)
    # Export the GPU maps themselves. Independently rederive them with the
    # archived CPU mapping rules and require equality before serialization.
    if name == "csa":
        slots = np.concatenate((mapped["local"], mapped["compressed"] + 18 * 64), axis=1)
        addresses = (slots // 64) * (64 * width) + (slots % 64) * 576
    else:
        slots = mapped.get("mapped", ids)
        addresses = np.where(slots < 0, -1, slots * width)
    oracle, hashes = mt._physical(name, LENGTH, req["seed"], ids)
    check(hashes == req["maps_sha256"] and np.array_equal(addresses, oracle),
          f"CPU/GPU physical map mismatch {name}")
    check(addresses.shape == (ROWS, {"csa": 640, "glm": 2176, "ernie": 2176}.get(name, 2048)),
          f"Bad support width {name}")
    header = mt.HEADER.pack(mt.MAGIC, ROWS, addresses.shape[1], width, passes, heads, LENGTH, OFFSET)
    return header + addresses.astype("<u4").tobytes(), int(np.count_nonzero(addresses >= 0))


def export(raw, out, archive):
    integrity(raw)
    cases = records(raw)
    reps = [counters(raw / (phase + ".csv")) for phase in PHASES[1:]]
    known = {v["ids_sha256"] for v in mt._table(archive / mt.COUNTERS, mt.COUNTERS_SHA).values()}
    payloads, rows = {}, []
    for name in PROFILES:
        path, record = cases[name]
        req = record["request"]
        check(req["ids_sha256"] not in known, f"Existing ID trace {name}")
        known.add(req["ids_sha256"])
        samples = record["samples_ns"]
        check(len(samples) == 21 and all(math.isfinite(s) and s > 0 for s in samples),
              f"Invalid time samples {name}")
        t = statistics.median(samples)
        rel = f"maps/{name}-{LENGTH}-{OFFSET}.bin"
        payload, visits = mapping(path, record, name)
        payloads[rel] = payload
        width, passes, heads, _ = mt.GEOMETRY[name]
        rows.append(dict(profile=name, length=LENGTH, offset=OFFSET, rows=ROWS, record_bytes=width,
                         head_passes=passes, heads=heads, visits=visits, solo_ns=t, solo_us=t/1000,
                         **{k: statistics.mean(rep[name][k] for rep in reps) for k in METRICS},
                         **{f"rep{j}_{k}": rep[name][k] for j, rep in enumerate(reps, 1) for k in METRICS},
                         ids_sha256=req["ids_sha256"], maps_sha256=json.dumps(req["maps_sha256"], sort_keys=True),
                         map_sha256=hashlib.sha256(payload).hexdigest(), file=rel))
    (out / "maps").mkdir(parents=True)
    with (out / "maps/SHA256SUMS").open("x") as f:
        for row in rows:
            path = out / row["file"]
            mt._save(path, payloads[row["file"]])
            print(row["map_sha256"], path.name, file=f, sep="  ")
    with (out / "bench.csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    save(out / "manifest.json", dict(raw_manifest=sha(raw / "SHA256SUMS"),
         map_manifest=sha(out / "maps/SHA256SUMS"), bench=sha(out / "bench.csv"),
         exporter=sha(Path(__file__)), main_trace=sha(Path(mt.__file__))))
    print(f"Verified {len(rows)} independent Main fixtures and {len(rows)*len(reps)} ranges")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args()
    export(args.raw, args.out, args.archive)
