"""Compare complete measured gate intervals with the programmed slope."""
from pathlib import Path
from statistics import median
import csv
import sys


def inspect(root, stretch):
    with (root/"scan.csv").open() as f:
        design = {r["case"]: r for r in csv.DictReader(f)}
    with (root/"samples.csv").open() as f:
        samples = list(csv.DictReader(f))
    for name, geom in design.items():
        p, keys, q, lag = (int(geom[k]) for k in ("p","keys","lag_quarters","lag_cycles"))
        target = stretch*8*p
        if lag != stretch*keys*p*q//4:
            raise ValueError(name)
        for series in ("time","order"):
            rows = [r for r in samples if r["case"]==name and r["series"]==series]
            if len(rows)!={"time":5,"order":2}[series]:
                raise ValueError((name,series))
            count = sum(int(r["gate_overlap_ns"]) > 0 for r in rows)
            out = dict(case=name,keys=keys,p=p,lag_quarters=q,lag_cycles=lag,
                       stretch=stretch,series=series,ranges=len(rows),overlapping=count,
                       intended_overlap=int(q<4),target_cycles_per_half=target)
            for field in ("gate_overlap_ns","gate_gap_ns","actual_lag_ns","missed_gate_pct"):
                out[field] = median(float(r[field]) for r in rows)
            for cohort in ("a","b"):
                # The envelope runs from the first to the last gate across
                # all 42 CTAs. Count intervals, excluding the initial gate.
                cycles = [(int(r[cohort+"_last_cycle"])-int(r[cohort+"_first_cycle"]))
                          /(keys//8-1) for r in rows]
                out[cohort+"_cycles_per_half"] = median(cycles)
                out[cohort+"_target_rate_pct"] = median(100*target/x for x in cycles)
            yield out


if __name__=="__main__":
    rows = list(inspect(Path(sys.argv[1]), 1)) + list(inspect(Path(sys.argv[2]), 4))
    with Path(sys.argv[3]).open("x") as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
