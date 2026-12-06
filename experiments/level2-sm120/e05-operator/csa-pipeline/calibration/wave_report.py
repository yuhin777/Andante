"""Audit physical CSA wave probes. Use unmarked graphs for full operator time."""
import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import re
from statistics import median


def require(ok, why):
    if not ok:
        raise ValueError(why)


def summarize(data, sms):
    require(sms > 0, "invalid SM count")
    samples = defaultdict(list)
    for row in data:
        samples[int(row["sample"])].append(row)
    require(sorted(samples) == list(range(21)), "expected 21 complete samples")
    names = ("index_us", "map_us", "attention_us")
    spans = ("full_us", "marked_us", "prep_us")
    times, groups, layout = defaultdict(list), defaultdict(list), None
    for sample in samples.values():
        plan = [int(r["rows"]) for r in sample]
        require(sum(plan) == 1024 and min(plan) > 0 and (layout is None or plan == layout),
                "inconsistent coverage")
        layout = plan
        start = 0
        for i, r in enumerate(sample):
            require(int(r["group"]) == i and int(r["start"]) == start, "group sequence")
            require(all(math.isfinite(float(r[k])) and float(r[k]) > 0 for k in names + spans)
                    and all(r[k] == sample[0][k] for k in spans), "invalid sample")
            groups[i].append(r)
            start += plan[i]
        for k in spans:
            times[k].append(float(sample[0][k]))
        for k in names:
            times[k].append(sum(float(r[k]) for r in sample))
        # CSV values have six significant digits. Include rounding on all terms.
        parts = sum(times[k][-1] for k in names) + times["prep_us"][-1]
        require(math.isclose(parts, times["marked_us"][-1], rel_tol=2e-5), "inconsistent event spans")
    per_group = []
    for i, rows in enumerate(layout):
        per_group.append(dict(rows=rows, waves=math.ceil(2*rows/sms),
                              **{k: median(float(r[k]) for r in groups[i]) for k in names}))
    return dict(groups=per_group, waves=sum(g["waves"] for g in per_group),
                median={k: median(v) for k, v in times.items()},
                min_full_us=min(times["full_us"]), max_full_us=max(times["full_us"]))


def check(case):
    log = (case / "run.log").read_text()
    header = re.search(r"^length=(\d+) sms=(\d+) projection=(\d+)$", log, re.M)
    require(header and log.count("PASS unmarked and marked full replays") == 1, "missing replay")
    length, sms, projection = map(int, header.groups())
    hashes = []
    for name in ("plain", "marked"):
        root = case / name
        receipt = json.loads((root / "request-000/validation.json").read_text())
        require(receipt["rows"] == 1024 and all(receipt[k] == 0 for k in
                ("id_mismatches", "slot_mismatches", "bf16_bit_mismatches", "max_abs", "max_row_rel_l2")),
                "inexact replay")
        record = (root / "outputs.sha256").read_text().splitlines()
        files = {k: v for v, k in map(str.split, record)}
        require(len(record) == 4 and set(files) == {f"request-000/{k}.bin" for k in
                ("ids", "out", "local", "extra")} and all(re.fullmatch("[a-f0-9]{64}", s)
                for s in files.values()), "missing output fingerprints")
        hashes.append(files)
    require(hashes[0] == hashes[1], "marker perturbation changed results")
    with (case / "samples.csv").open() as f:
        return dict(length=length, sms=sms, projection=projection, outputs=hashes[0],
                    **summarize(csv.DictReader(f), sms))


def compare(cases):
    results, reference = {}, {}
    for path in cases:
        r = check(path)
        key = r["length"]
        identity = (r["sms"], r["projection"], r["outputs"])
        require(reference.setdefault(key, identity) == identity, "unmatched device geometry, code or output")
        require(path.name not in results, "duplicate case name")
        results[path.name] = r
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cases", type=Path, nargs="+")
    print(json.dumps(compare(ap.parse_args().cases), indent=2))
