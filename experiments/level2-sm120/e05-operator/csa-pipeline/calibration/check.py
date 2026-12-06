#!/usr/bin/env python3
"""Recompute Native medians and E2 contention from validated Q1024 graph captures."""

import argparse
import json
import math
from pathlib import Path
from statistics import median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "e04-validation/csa"))
from audit import contention, read, require


def check(root, captures):
    fixture = read(root / "manifest.json")
    digests = read(root / "request-000/meta.json")["sha256"]
    expected = {k: digests[k + ".bin"] for k in ("ref_ids", "ref_extra", "ref_local", "native_out")}
    times, independent, rejected = [], {}, []
    env = None
    for path in captures:
        r = read(path)
        require(all(r[k] == fixture[k] for k in ("fixture_sha256", "seed", "length", "batch", "rows"))
                and (r["batch"], r["rows"]) == (1, 1024), f"{path} input mismatch")
        env = env or r["environment"]
        require(env == r["environment"] and env["verified_sources"] == fixture["environment"]["verified_sources"],
                f"{path} environment mismatch")
        prep = r["preparation"]
        for run in r["native"]:
            samples = run["samples_us"]
            require(run["replay_sha256"] == [expected, expected] and len(samples) == 21,
                    f"{path} failed replay check")
            for row in samples:
                require(all(math.isfinite(x) and x > 0 for x in row.values()) and
                        row["A"] <= row["B"] <= row["marked_C"], "invalid timing samples")
                require(abs(row["prepare"] + row["B"] - row["marked_C"]) < 0.1, "C accounting")
                if run["schedule"] == "whole":
                    require(abs(row["A"] + row["count_and_map"] + row["attention"] - row["B"]) < 0.1,
                            "B accounting")
            require(run["median_us"] == {k: median(s[k] for s in samples) for k in samples[0]}, "median")
            times.append(dict(preparation=prep, engine=run["engine"], schedule=run["schedule"],
                              group_rows=run["group_rows"], median_us=run["median_us"]))
        best = min(r["native"], key=lambda v: v["median_us"]["C"])
        require(r["fastest_tested"] == {k: best[k] for k in ("engine", "schedule", "group_rows", "median_us")},
                "fastest schedule")
        rejected.extend(dict(preparation=prep, **entry) for entry in r["rejected"])
        for engine, pair in r["e2"].items():
            key = f"{prep}/{engine}"
            require(key not in independent, "duplicate control")
            for mode in ("A", "B", "AB", "BA"):
                require(pair["replay_sha256"][mode] ==
                        {k: v for k, v in expected.items() if k != "native_out" or "B" in mode},
                        f"{mode} replay mismatch")
            independent[key] = contention(pair)
        require(set(r["e2"]) == {v["engine"] for v in r["native"]}, "incomplete E2 controls")
    times.sort(key=lambda v: v["median_us"]["C"])
    return dict(device=env["gpu"], length=fixture["length"], archive_input_match=fixture.get("archive_input_match"),
                fastest_tested=times[0], schedules=times, rejected=rejected, e2=independent)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("captures", type=Path, nargs="+")
    args = p.parse_args()
    print(json.dumps(check(args.root, args.captures), indent=2, allow_nan=False))
