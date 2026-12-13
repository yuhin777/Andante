#!/usr/bin/env python3
"""Recheck the variable-clock replay and compare elapsed times at equal service."""
import argparse
import csv
import gzip
import hashlib
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "e12-kernel-performance" / "folded"))
from report import summarize  # noqa: E402


def need(ok, detail):
    if not ok:
        raise ValueError(detail)


def hashes(f):
    return {name: sha for sha, name in (row.split() for row in f.read_text().splitlines())}


def checks(src, ref, case, csa64=False):
    arm, mode, n, p, q = case.split()
    name = f"{mode}-{n}-{p}-{q}"
    if csa64:
        need(n == "32768", n)
    frozen = ref / (f"CSA-{n}-csa64" if csa64 else f"{n}-full")
    shape = ("CSA", 8) if csa64 else (None, 1)
    original = hashes(frozen / "inputs.sha256" if csa64 else ref / f"{n}-full.sha256")
    need(hashes(src / f"{n}.sha256") == {k: v for k, v in original.items() if k != "fixture"}, n)
    manifest = hashes(src / name / "samples.sha256")
    original = hashes(frozen / mode / "samples.sha256")
    need(set(manifest) == set(original), name)
    for file, sha in manifest.items():
        with gzip.open(src / name / (file + ".gz"), "rb") as f:
            digest = hashlib.sha256()
            for block in iter(lambda: f.read(1 << 20), b""):
                digest.update(block)
        need(digest.hexdigest() == sha, file)
    with tempfile.TemporaryDirectory() as temp:
        for suffix in (".log", ".check"):
            (Path(temp) / (mode + suffix)).symlink_to((src / (name + suffix)).resolve())
        row, launches = summarize(Path(temp), int(n), "full", mode, *shape)
    base, baseline = summarize(frozen, int(n), "full", mode, *shape)
    if p == q:
        del row["wall_s"], base["wall_s"]
        need(row == base and launches == baseline and manifest == original, f"Identity check {name}")
    other = "mixed" if arm == "0" else "native"
    control, _ = summarize(frozen, int(n), "full", other, *shape)
    cycles = row["cycles"]
    elapsed = cycles * int(q) / int(p)
    speedup = elapsed / control["cycles"] if arm == "0" else control["cycles"] / elapsed
    return dict(mode=mode, tokens=n, core_per_service=f"{p}/{q}", cycles=cycles, service_ticks=elapsed,
                reference_cycles=base["cycles"], other_mode=other, other_cycles=control["cycles"],
                folded_speedup=speedup, ddr_bytes=row["ddr_bytes"], l2_bytes=row["l2_bytes"],
                ar_wait=row["ar_wait"], raw_hash_matches=sum(sha == original[k] for k, sha in manifest.items()),
                raw_files=len(manifest))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("--csa64", action="store_true")
    args = parser.parse_args()
    rows = [checks(args.results, args.reference, case, args.csa64)
            for case in (args.results / "cases").read_text().splitlines()]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
