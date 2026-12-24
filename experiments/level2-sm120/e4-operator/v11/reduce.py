"""Verify raw E4 V11 observations and emit canonical long tables.

Usage: python3 -B reduce.py RAW_DIR OUTPUT_DIR
"""
from collections import defaultdict
import csv
import gzip
import hashlib
from pathlib import Path
from statistics import mean, median
import sys

from design import FIELDS, cases

MODES = ("I", "A", "IA", "AI", "joint", "plus", "minus")
COUNTERS = {"lr": "lts__t_sectors_op_read.sum", "lw": "lts__t_sectors_op_write.sum",
            "dr": "dram__bytes_op_read.sum", "dw": "dram__bytes_op_write.sum"}


def check(x, why):
    if not x:
        raise ValueError(why)


def integrity(root):
    for manifest in ("inputs.sha256", "outputs.sha256"):
        for row in (root / manifest).read_text().splitlines():
            h, name = row.split()
            check(hashlib.sha256((root / name).read_bytes()).hexdigest() == h, name)


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write(path, rows):
    with path.open("x") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def ranges(path):
    with gzip.open(path, 'rt') as f:
        header, units, *values = csv.reader(l for l in f if l.startswith('"'))
    for n, v in enumerate(values):
        check(int(v[header.index("ID")]) == n and v[header.index("Kernel Name")] == "range", n)
        item = {}
        for key, name in COUNTERS.items():
            idx = header.index(name)
            check(units[idx] == ("sector" if key[0] == "l" else "byte"), (name, units[idx]))
            item[key] = int(v[idx].replace(",", "")) * (32 if key[0] == "l" else 1)
            check(item[key] >= 0, (n, key))
        yield item


def parse(r, sm, reference):
    t = {k: int(v) for k,v in r.items() if k not in ("case", "mode")}
    name, mode = r["case"], r["mode"]
    check(t["unique_sm"] == sm, r)
    starts, finishes = [], []
    for arm in "ia":
        if mode == ("A" if arm == "i" else "I"):
            check(t[arm+"_end"] == 0 and t[arm+"_start"] == 0, r)
            continue
        start, end = t[arm+"_start"], t[arm+"_end"]
        check(0 <= start <= t[arm+"_last_start"] < end and
              start < t[arm+"_first_end"] <= end, r)
        starts.append(start)
        finishes.append(end)
        dg = t[arm+"_digest"]
        check(reference.setdefault((name,arm), dg) == dg, (name,mode,arm,dg))
    i, a = (t[p+"_end"] - t[p+"_start"] for p in "ia")
    elapsed = max(finishes) - min(starts)
    overlap = max(0, min(finishes) - max(starts)) if i*a else 0
    if mode in ("IA", "AI"):
        check(overlap == 0 and ((starts[0] < starts[1]) == (mode == "IA")), r)
    return dict(i_ns=i, a_ns=a, elapsed_ns=elapsed, overlap_ns=overlap,
                actual_lag_ns=starts[1]-starts[0] if i*a else 0)


def process(root, out):
    integrity(root)
    panel = (root/"cohort.txt").read_text().strip()
    design = list(cases(panel))
    rows = read(root/"design.csv")
    check(rows == [dict(zip(FIELDS, map(str,x))) for x in design], "bad panel")
    layouts = {s["case"]:s for s in rows}
    lag = {k:(int(pos),int(neg)) for k,pos,neg in
           [l.split() for l in (root/'offsets.txt').read_text().splitlines()]}
    check(set(lag) == set(layouts), "bad offsets")
    obs, ports, reference, raw = {}, [], {}, []
    for kind, reps in (("time",21), ("repeat",21), ("order",2)):
        items = read(root/(kind+".csv"))
        cnt = list(ranges(root/"counters.csv.gz")) if kind == "order" else []
        if kind == "order":
            check(len(cnt) == len(items), (len(cnt),len(items)))
        measured, pilot = defaultdict(dict), defaultdict(dict)
        for n, r in enumerate(items):
            name, mode, rep = r["case"], r["mode"], int(r["rep"])
            if name in ("L2_pre", "L2_post", "DRAM_pre", "DRAM_post"):
                check(kind != "order" and mode == "I", r)
                v = parse(r,84,reference)
            else:
                layout = layouts[name]
                sm = int(layout["n_"+mode.lower()]) if mode in ("I","A") else 84
                v = parse(r,sm,reference)
                off = lag[name][0] if mode == "plus" else lag[name][1] if mode == "minus" else 0
                check(int(r["lag_ns"]) == off and mode in MODES, r)
                if cnt:
                    v.update(cnt[n])
                if rep >= 0:
                    raw.append(dict(series=kind,case=name,mode=mode,rep=rep,lag_ns=off,
                                    **{**dict.fromkeys(COUNTERS,''),**v}))
            bucket = (pilot if rep < 0 else measured)[name,mode]
            check(rep not in bucket, r)
            bucket[rep] = v
        for (name,mode), values in measured.items():
            check(set(values) == set(range(reps)),(name,mode,len(values)))
            obs[kind,name,mode] = {k:median(r[k] for r in values.values()) for k in values[0]}
            if name not in layouts:
                size = (16*64 if name.startswith("L2") else 384)*(1<<20)
                time = obs[kind,name,mode]["i_ns"]
                ports.append(dict(series=kind,probe=name,read_bytes=size,ns=time,gbps=size/time))
        if kind == "time":
            for name in layouts:
                for j,mode in enumerate(("I","A")):
                    sample = pilot[name,mode]
                    check(set(sample) == set(range(-5,0)), (name,mode))
                    span = median(t["elapsed_ns"] for t in sample.values())
                    check(span//4 == (-1)**j * lag[name][j], (name, mode, span))
    check(len(ports)==8,"port count")
    summary = []
    for name, params in layouts.items():
        for mode in MODES:
            r, t, c = [obs[s,name,mode] for s in ("time","repeat","order")]
            off = lag[name][0] if mode=="plus" else lag[name][1] if mode=="minus" else 0
            summary.append(dict(case=name, mode=mode, **{k:v for k,v in params.items() if k!="case"},
                                lag_ns=off, **r, **{k:c[k] for k in COUNTERS}, repeats=21, profiles=2,
                                **{"repeat_"+k:v for k,v in t.items()},
                                **{"ncu_"+k:c[k] for k in r},
                                ncu_elapsed_shift_pct=100*(c["elapsed_ns"]/r["elapsed_ns"]-1)))
    out.mkdir(parents=True, exist_ok=False)
    write(out/"bench.csv", summary)
    write(out/"ports.csv", ports)
    write(out/"samples.csv", raw)
    print(panel, len(summary), "mode medians,", len(raw), "measurements")
    for link in ("L2","DRAM"):
        print(link,mean(x["gbps"] for x in ports if x["series"]=="time" and x["probe"].startswith(link)))


if __name__ == "__main__":
    process(Path(sys.argv[1]), Path(sys.argv[2]))
