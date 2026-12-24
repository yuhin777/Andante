"""Check an archived acquisition against its preregistered cut and remote reduction."""

import argparse
from contextlib import redirect_stdout
import sys
from datetime import datetime
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

from design import check, sha
from freeze import doc, read, require
from reduce import reduce_panel


def audit(kit, solo, joint, predictions, result):
    require(solo, predictions, joint/"cut.json")
    manifest = kit/"manifest.json"
    for src in solo, joint:
        check(sha(src/"manifest.json") == sha(manifest), "Package manifest changed")
    for rel, digest in doc(manifest).items():
        check(sha(kit/rel) == digest, f"Package content changed at {rel}")
    times = [doc(solo/"config.json")["started"], (solo/"finished.utc").read_text().strip(),
             doc(joint/"cut.json")["frozen_utc"], doc(joint/"config.json")["started"],
             (joint/"finished.utc").read_text().strip()]
    utc = list(map(datetime.fromisoformat, times))
    check(all(a < b for a, b in zip(utc, utc[1:])), "Inconsistent host clock order")
    hashes = {}
    with TemporaryDirectory() as scratch:
        out = Path(scratch)/"replay"
        with redirect_stdout(sys.stderr):
            reduce_panel(solo, joint, out)
        for name in ("samples.csv", "placement.csv", "bench.csv"):
            hashes[name] = sha(out/name)
            check(hashes[name] == sha(result/name), f"Reduction differs for {name}")
    samples = read(result/"samples.csv")
    bench = read(result/"bench.csv")
    table = {(r["case"], r["mode"]): r for r in bench}
    controls = [float(v["i_ns"])/float(table[k, "I"]["i_ns"])
                for (k, m), v in table.items() if m == "control_I"]
    summary = dict(utc=times, package=sha(manifest), predictions=sha(predictions),
                   solo_ledger=sha(solo/"files.json"), joint_ledger=sha(joint/"files.json"),
                   results=hashes, cases=len(controls), design_rows=len(bench),
                   independent_rows=len(read(solo/"solos.csv")), trials=len(samples),
                   control_to_I=[min(controls), median(controls), max(controls)],
                   partition=doc(solo/"availability.json"))
    for mode in ("joint", "plus25", "minus25", "control_joint",
                 "control_plus25", "control_minus25"):
        rows = [r for r in samples if r["mode"] == mode]
        summary[mode] = dict(rows=len(rows), event_overlaps=sum(int(r["overlap_ns"])>0 for r in rows),
                             gate_overlaps=sum(int(r["gate_overlap_ns"])>0 for r in rows))
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("kit", "solo", "joint", "predictions", "result"):
        p.add_argument(arg, type=Path)
    print(json.dumps(audit(**vars(p.parse_args())), indent=2))
