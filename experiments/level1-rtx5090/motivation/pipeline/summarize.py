"""Summarize randomized, paired graph timings and independent CUPTI kernel traces."""

import argparse
import csv
import json
from pathlib import Path
import random
from statistics import median, quantiles


def paired_statistics(row, key, differences, resamples):
    distribution = [median(differences[i] for i in sample) for sample in resamples]
    boundaries = quantiles(distribution, n=40, method="inclusive")
    row[key] = round(median(differences), 3)
    row[f"{key}_ci95_low"] = round(boundaries[0], 3)
    row[f"{key}_ci95_high"] = round(boundaries[-1], 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    rows = []
    for path in sorted(args.directory.glob("b*-q1024.json")):
        data = json.loads(path.read_text())
        trace = json.loads(path.with_stem(path.stem + "-trace").read_text())
        rounds = data["rounds"]
        assert len(rounds) == 21 and all(set(r) == set(trace) for r in rounds)
        rng = random.Random(713)
        resamples = [rng.choices(range(len(rounds)), k=len(rounds)) for _ in range(10_000)]
        for size in (128, 512):
            serial, overlap = f"serial{size}", f"overlap{size}"
            row = dict(shape=path.stem, group_rows=size, groups=trace[serial]["groups"])
            for stage in ("full_us", "tail_us"):
                for name, tag in (("whole", "whole"), (serial, "serial"), (overlap, "overlap")):
                    row[f"{tag}_{stage}"] = round(median(r[name][stage] for r in rounds), 3)
                saving = [r[serial][stage]-r[overlap][stage] for r in rounds]
                extra = [r[overlap][stage]-r["whole"][stage] for r in rounds]
                paired_statistics(row, f"paired_serial_minus_overlap_{stage}", saving, resamples)
                paired_statistics(row, f"paired_overlap_minus_whole_{stage}", extra, resamples)
            for name, tag in ((serial, "serial"), (overlap, "overlap")):
                row[f"{tag}_completion_interval_us"] = trace[name]["median_completion_interval_us"]
                row[f"{tag}_device_overlap_us"] = trace[name]["index_attention_device_overlap_us"]
            rows.append(row)
    with (args.directory / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
