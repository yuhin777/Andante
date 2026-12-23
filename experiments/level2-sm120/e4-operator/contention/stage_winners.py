"""Bind the ordered logical winner traces, before any backend-specific mapping."""
import argparse
from array import array
import csv
import hashlib
from pathlib import Path
import sys

from validate import require, write


def stage(archive, out):
    verified = archive / "e07-design-space/results/20261221-model-audit/tables/counters.csv"
    require(hashlib.sha256(verified.read_bytes()).hexdigest() ==
            "beaf5d83d2a97a5dacddcf79495f03eec56d097d336d7cdc4017c8d2dc9fd51e", "counter identity")
    capture = archive / "e05-operator/results/20261221-prepared-batch/gpu/artifacts/confirmed"
    out.mkdir()
    cases = []
    with verified.open() as f, (out / "ids.bin").open("xb") as data:
        for row in csv.DictReader(f):
            p, n, o = row["profile"], int(row["length"]), int(row["offset"])
            if o != 400000 or n not in (131072, 1048576):
                continue
            raw = (capture / str(o) / str(n) / p / "first.i32").read_bytes()
            digest = hashlib.sha256(raw).hexdigest()
            require(digest == row["ids_sha256"] and len(raw) == int(row["ids_bytes"]), "ID identity")
            ids = array("i", raw)
            require(sys.byteorder == "little" and ids.itemsize == 4 and
                    min(ids) >= 0 and max(ids) < n, "invalid index")
            cases.append(dict(case=p+"_"+str(n), profile=p, length=n, offset=o, words=len(ids),
                              minimum=min(ids), maximum=max(ids), sha256=digest))
            data.write(raw)
    require(len(cases) == 14 and len({r["case"] for r in cases}) == 14, "incomplete suite")
    write(out / "origins.csv", cases)
    # Keep 42 scanner and 42 consumer CTAs on each board. Cover the full
    # ordered list once, with the same isolated and delayed controls.
    lines = [f"{r['case']} 42 P 0 2 C 0 1 21 1 0 50 -50 145 {r['words']}" for r in cases]
    (out / "winners.txt").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    stage(args.archive, args.out)
