"""Compare both schedules to the frozen V11 Ports run from PR 101."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from math import isclose
from pathlib import Path
import subprocess

from ..replay import ENGINE, MHZ, MODEL, Study, aggregate, checked, key, label, read, write_csv

BYTES = ("scan_l2", "scan_dram", "main_l2", "main_dram", "stores", "l2", "dram")
COUNTS = ("admissions", "joins", "completed_rows", "reused", "peak_slots", "peak_scans",
          "evicted", "evicted_all", "dirty", "sampled_events", "blocked", "visits", "kv_logical",
          "kv_rounded", "id_bytes", "k_reads", "k_hits", "k_retries", "k_fills", "k_joined",
          "kv_reads", "kv_hits", "kv_retries", "kv_fills", "kv_joined")


def fields(result):
    for k, v in result.items():
        if k == "seconds":  # Host simulation cost, outside the modeled timeline.
            continue
        if k == "timeline":
            for i, request in enumerate(v):
                for edge, cycles in request.items():
                    yield f"request_{i}_{edge}_us", cycles / MHZ
        elif k == "wall_cycles":
            for i, cycles in enumerate(v):
                yield f"pass_{i}_us", cycles / MHZ
        else:
            yield k, v


def compare(name, expected, actual):
    if name in COUNTS:
        ok = expected == actual
    else:
        absolute = .001 if name in BYTES else 1e-6 if name.endswith("_us") else 1e-10
        ok = isclose(expected, actual, rel_tol=1e-12, abs_tol=absolute)
    if not ok:
        raise ValueError(f"{name} expected {expected}, got {actual}")
    return abs(expected - actual)


def validate(study, out, workers):
    root = study.root / "20261224-v11-integration"
    ledger = checked(root / "SHA256SUMS",
                     "311d428e5d6e1325dda87bdf4fc769ec2379d7e0640bc0f79fc9e89966953001")
    hashes = {path: sha for sha, path in
              (line.split("  ", 1) for line in ledger.read_text().splitlines())}

    def frozen(schedule, filename):
        folder = "validated" if schedule == "async" else "serial"
        path = f"{folder}/{MODEL}/{filename}"
        return checked(root / path, hashes[path])

    tables = {}
    for schedule in ("async", "serial"):
        table = read(frozen(schedule, "cases.csv"))
        if len(table) != 84 or {key(r) for r in table} != set(study.native):
            raise ValueError(f"Incomplete {schedule} reference")
        tables[schedule] = {key(r): r for r in table}
        (out / schedule).mkdir()

    def check_case(job):
        schedule, case = job
        name = label(case)
        current = study.run(case, overlap=schedule == "async")
        (out / schedule / (name + ".json")).write_text(json.dumps(current, allow_nan=False) + "\n")
        prior = json.loads(frozen(schedule, name + ".json").read_text())
        summary = study.summary(case, current)
        ref = tables[schedule][case]
        identity = dict(profile=case[0], length=case[1], offset=case[2], model=MODEL, schedule=schedule)
        expected = dict(fields(prior))
        actual = dict(fields(current))
        if expected.keys() != actual.keys() or ref["model"] != MODEL or ref["schedule"] != schedule:
            raise ValueError(f"{name} {schedule} schema or identity mismatch")
        expected.update({k: float(ref[k]) for k in summary})
        actual.update(summary)
        differences = []
        for field, value in expected.items():
            try:
                error = compare(field, value, actual[field])
            except ValueError as exc:
                raise ValueError(f"{name} {schedule} {exc}") from exc
            differences.append(dict(identity, field=field, expected=value,
                                    actual=actual[field], abs_error=error))
        return dict(identity, **summary), differences

    cases = sorted(study.native, key=lambda c: (-c[1], c[0], c[2]))
    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(check_case, ((s, c) for c in cases for s in tables)))
    rows = [row for row, _ in results]
    errors = [row for _, group in results for row in group]
    write_csv(out / "cases.csv", rows)
    write_csv(out / "comparisons.csv", errors)
    for schedule, table in tables.items():
        panel = [r for r in rows if r["schedule"] == schedule]
        old = aggregate([dict(r, speedup=float(r["speedup"])) for r in table.values()])
        speedup = aggregate(panel)
        compare("speedup", old, speedup)
        print(schedule, len(panel), f"{old:.12f} -> {speedup:.12f}")
    print(len(errors), "comparisons passed,", sum(r["abs_error"] != 0 for r in errors),
          "nonzero differences")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    study = Study(args.archive)
    args.output.mkdir(parents=True)
    subprocess.run(["make", "-C", ENGINE.parent.parent, "test"], check=True)
    validate(study, args.output, args.workers)


if __name__ == "__main__":
    main()
