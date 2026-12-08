"""Rebuild the DRAM and attention calibration inputs from independent RTX 5090 samples."""

import argparse
import csv
import json
from math import isfinite
from pathlib import Path
from statistics import median

from replay import E3, E4, digest, read

PREFIXES = E4.parent / "20261207-5090-validation-Xn8pM4uL/prefixes.json"
BLOCKS = E4.parent / "pr26-progress-20261205/final/04e478c/runner/blind/native/blocks.jsonl"
MANIFEST = E4.parent / "pr26-progress-20261205/blind/seed-642807/manifest.json"


def bandwidth(samples):
    values = {}
    with samples.open() as f:
        for r in csv.DictReader(f):
            if r["probe"] != "dram_copy":
                continue
            i = int(r.get("rep", r.get("sample")))
            duration = float(r.get("duration", r.get("elapsed")))
            if (i in values or r["unit"] != "ms" or not isfinite(duration) or duration <= 0
                    or int(r["work"]) != 8*96*1024**2):
                raise ValueError("Invalid copy sample")
            values[i] = int(r["work"]) / duration / 1e6
    if sorted(values) != list(range(13)):
        raise ValueError("Missing copy samples")
    return float(f"{median(values.values()):.7g}")


def prefixes(blocks, manifest):
    if digest(manifest) != "4b39e7d8cf1c331ca2833d66dc346a35784eeb48e3c1783079791615bbd71c5e":
        raise ValueError("Unregistered holdout")
    refs = read(manifest)["native_references"]
    data = [json.loads(line) for line in blocks.read_text().splitlines()]
    result = []
    for n in (84, 86):
        points = [r for r in data if r["rows"] == n]
        if sorted(r["block"] for r in points) != list(range(1, 22)):
            raise ValueError("Missing native blocks")
        for r in points:
            if (any(r[field] != refs[f"q{n}"][field] for field in ("bf16", "lse")) or
                    len(r["ns"]) != 21 or not all(isfinite(t) and t > 0 for t in r["ns"])):
                raise ValueError("Invalid prefix timing or output")
        us = median(median(r["ns"]) for r in points) / 1000
        result.append(dict(key=f"642807/{n}", baseline=dict(native_us=us)))
    return result


def reduce(archive, create=False):
    samples = archive / E3.with_name("samples.csv")
    blocks, manifest = archive / BLOCKS, archive / MANIFEST
    rate = bandwidth(samples)
    points = prefixes(blocks, manifest)
    if create:
        (archive / PREFIXES).parent.mkdir(parents=True, exist_ok=True)
        with (archive / E3).open("x") as f:
            csv.writer(f).writerows([["probe", "median", "unit"], ["dram_copy", rate, "GB/s"]])
        with (archive / PREFIXES).open("x") as f:
            json.dump(dict(checks=points), f, indent=2)
    measured = {r["key"]: r["baseline"]["native_us"] for r in read(archive / PREFIXES)["checks"]}
    with (archive / E3).open() as f:
        ref, = [r for r in csv.DictReader(f) if r["probe"] == "dram_copy"]
    if (rate != float(ref["median"]) or ref["unit"] != "GB/s"
            or any(r["baseline"]["native_us"] != measured[r["key"]] for r in points)):
        raise ValueError("Calibration disagrees with raw samples")
    return dict(dram_copy_gbs=rate, prefixes=points,
                sources={str(p.relative_to(archive)): digest(p) for p in (samples, blocks, manifest)})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path)
    cli.add_argument("--create", action="store_true", help="Write new calibration slots in a fresh archive")
    a = cli.parse_args()
    print(json.dumps(reduce(a.archive, a.create), indent=2))
