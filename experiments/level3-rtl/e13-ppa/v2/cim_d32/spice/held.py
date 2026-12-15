"""Generate a paired sample of actual same-key D32-lane transitions."""
import argparse
import csv
import gzip
import hashlib
import json
import random
import shutil
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from sweep import run

CUTS = ("raw", "near", "split", "clamp")


def prepare(path, count):
    result = {}
    for name in ("csa", "dots3"):
        f = path / name / "transitions.csv.gz"
        dist = Counter()
        with gzip.open(f, "rt") as source:
            for e in csv.DictReader(source):
                if e["scope"] != "within":
                    continue
                k = int(e["k"])
                assert k == int(e["prev_k"])
                b = (2 if k & 6 else 0) + (k & 1)
                dist[int(e["prev_q"]), int(e["q"]), b] += int(e["count"])
        rng = random.Random("same-key-v1-" + name)
        draws = rng.choices(sorted(dist), weights=[dist[x] for x in sorted(dist)], k=count)
        result[name] = dict(population=sum(dist.values()), samples=draws,
                            sha256=hashlib.sha256(f.read_bytes()).hexdigest())
    return result


def first_key(path, count, population=False):
    """Match the 16 settled-gate streams in digital/power/power.py."""
    src = path / "tokens.hex"
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    assert digest == "f6dbb18775ebc5348739af8cad3b005a6a3fd1b0f16ac15f9492d0c5af8da7f5"
    words = [[int(n, 16) for n in line.split()] for line in src.read_text().splitlines()]
    res = {}
    for index, name in enumerate(("csa", "dots3")):
        dist = Counter()
        for desc in range(4):
            for sl in range(4):
                start = index*4096 + desc*1024 + sl
                block = words[start:start+512:4]
                assert len(block) == 128 and all(r[1] == block[0][1] and r[4] for r in block)
                for t in range(3, 128):
                    # The first observed state has no incoming SAIF transition.
                    prev = block[max(t-1, 3)][0]
                    curr, key = block[t][:2]
                    for j in range(0, 128, 4):
                        k = key >> j & 15
                        b = (2 if k & 6 else 0) + (k & 1)
                        dist[prev >> j & 15, curr >> j & 15, b] += 1
        assert sum(dist.values()) == 64000
        if population:
            res[name] = dist
            continue
        rng = random.Random("same-key-v1-" + name)
        draws = rng.choices(sorted(dist), weights=[dist[x] for x in sorted(dist)], k=count)
        res[name] = dict(population=sum(dist.values()), samples=draws, sha256=digest)
    return res


def trials(records, cuts=CUTS):
    unique = sorted(set(tuple(x) for e in records.values() for x in e["samples"]))
    for old, q, b in unique:
        for mode in cuts:
            yield f"{mode}-{old}-{q}-{b}", dict(mode=mode, q=q, b=b, old=[old, b],
                                               pin=True), (old, q, b) == unique[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--prepare", type=Path)
    parser.add_argument("--draws", type=int, default=64)
    parser.add_argument("--cpus", type=int, default=1)
    parser.add_argument("--first-key", action="store_true")
    parser.add_argument("--reuse", type=Path)
    args = parser.parse_args()
    cuts = CUTS + ("sense",) if args.first_key else CUTS
    if args.prepare:
        records = (first_key if args.first_key else prepare)(args.prepare, args.draws)
        with args.manifest.open("x") as f:
            print(json.dumps(records, indent=2), file=f)
        print("Paired decks", len(list(trials(records, cuts))))
    else:
        records = json.loads(args.manifest.read_text())
        shutil.copy(args.manifest, "reports")
        queue = list(trials(records, cuts))
        if args.reuse:
            from lane import deck
            # Reuse only identical matched decks in the same simulator build.
            candidates = {r["key"]: r for r in map(json.loads, args.reuse.read_text().splitlines())}
            selected = []
            for key, cfg, keep in queue:
                if key in candidates:
                    row = candidates[key]
                    assert row["cfg"] == cfg and row["valid"]
                    assert row["sha256"] == hashlib.sha256(deck(**cfg).encode()).hexdigest()
                    selected.append(row)
            print("Identical decks", len(selected), flush=True)
            queue = [t for t in queue if t[0] not in candidates]
            Path("reports/reused.jsonl").write_text("".join(json.dumps(r)+"\n" for r in selected))
        with ProcessPoolExecutor(args.cpus) as pool, Path("reports/data.jsonl").open("w") as f:
            for row in pool.map(run, queue):
                print(json.dumps(row, allow_nan=False), file=f, flush=True)
                print(row["key"], row.get("valid", "ERROR"), row.get("total_fj"), flush=True)
