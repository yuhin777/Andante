#!/usr/bin/env python3
"""Require exact E12 reproduction before accepting technology-bound activity."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import gzip
import hashlib
import json


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def hashes(path):
    return {p: h for h, p in (line.split() for line in path.read_text().splitlines())}


def compare(folder, reference, mode, length, expected):
    log = folder / f"{mode}.log"
    baseline = reference / f"{mode}.log"
    rows = log.read_text().splitlines()
    totals = [r for r in rows if r.startswith("TOTAL ")]
    need(len(totals) == 1, log)
    cycles = int(totals[0].split()[2])

    def events(lines):
        return [line.rsplit(" ", 1)[0] if line.startswith("TOTAL ") else line
                for line in lines if not line.startswith(("MACRO ", "E13_EXPORT ", "E13_BITS "))]

    need(events(rows) == events(baseline.read_text().splitlines()), f"Event mismatch {log}")
    need(f"PASS {mode} {length} A+B" in (folder / f"{mode}.check").read_text(), log)
    manifest = hashes(folder / mode / "samples.sha256")
    need(manifest == hashes(reference / mode / "samples.sha256"), log)
    for name, expected_digest in manifest.items():
        with gzip.open(folder / mode / (name + ".gz"), "rb") as stream:
            h = hashlib.sha256()
            for block in iter(lambda: stream.read(1 << 20), b""):
                h.update(block)
        need(h.hexdigest() == expected_digest, name)
    sample = folder / mode / "activity.txt.gz"
    digest = hashlib.sha256(sample.read_bytes()).hexdigest()
    with gzip.open(sample, "rt") as activity:
        time, windows, pairs, bits = map(int, next(activity).split())
    need(time == cycles and 0 < pairs <= windows * 8 and bits > 0, "sample metadata")
    array_counts = {}
    for r in rows:
        if not r.startswith("MACRO "):
            continue
        _, name, ticks, reads, writes = r.split()
        need(name not in array_counts and int(ticks) == cycles, r)
        need(max(int(reads), int(writes)) <= cycles, r)
        array_counts[name] = (int(reads), int(writes))
    need(len(array_counts) == expected, (mode, len(array_counts), expected))
    metadata = {}
    written = {r.split()[1]: int(r.split()[2]) for r in rows if r.startswith("E13_BITS ")}
    if written:
        need(written.keys() == array_counts.keys(), "Missing write masks")
        exports = [int(r.split()[2]) for r in rows if r.startswith("E13_EXPORT ")]
        need(len(exports) == (0 if mode == "native" else 2), "Missing export counts")
        metadata["export_reads"] = sum(exports)
    aggregate = {}
    targets = [("iram", "iram"), ("smem", "u_smem"), ("tmem", "tmem"),
               ("l2", "u_l2_cache"), ("l1d", "u_l1d"), ("key", ".fetch."),
               ("query", ".scorer.g_slice"), ("metadata", ".scorer.meta_ram"),
               ("masks", ".selector.mask_ram"), ("candidate", ".selector.")]
    for name, values in array_counts.items():
        key = next((role for role, marker in targets if marker in name), None)
        need(key, name)
        c = aggregate.setdefault(key, Counter())
        c.update(instances=1, reads=values[0], writes=values[1])
        if written:
            c.update(written_bits=written[name])
    if mode == "idle":
        for key in ("key", "query", "metadata", "masks", "candidate"):
            need(aggregate[key]["reads"] + aggregate[key]["writes"] == 0, f"Idle {key} access")
    return dict(tokens=length, mode=mode, cycles=cycles, sampled_pairs=pairs,
                windows=windows, bits=bits, trace_sha256=digest, macro_enables=aggregate, **metadata)


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("activity", type=Path)
    ap.add_argument("reference", type=Path, help="Paired run's e12/out")
    ap.add_argument("inventory", type=Path, help="memory.json")
    ap.add_argument("--csa64", action="store_true")
    args = ap.parse_args()
    memory = json.loads(args.inventory.read_text())
    evidence = []
    for n in ((32768,) if args.csa64 else (24576, 49152)):
        ref = args.reference / (f"CSA-{n}-csa64" if args.csa64 else f"{n}-full")
        program = hashes(args.activity / f"{n}.sha256")
        frozen = hashes(ref / "inputs.sha256" if args.csa64 else args.reference / f"{n}-full.sha256")
        need(program == {k: v for k, v in frozen.items() if k != "fixture"}, n)
        for mode in ("native", "idle", "serial", "mixed"):
            expected = memory["native" if mode == "native" else "folded"]["instances"]
            evidence.append(compare(args.activity / str(n), ref,
                                    mode, n, expected))
    print(json.dumps(evidence, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
