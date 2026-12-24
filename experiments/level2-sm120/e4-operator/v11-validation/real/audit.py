"""Audit resource, launch and counter diagnostics without fitting the predictor."""

from collections import defaultdict
import csv
import json
import math
from pathlib import Path
from statistics import median, mean
import sys

from design import check, write


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def number(v):
    x = float(v)
    return int(x) if x.is_integer() else x


def summary(values):
    values = sorted(x for x in values if math.isfinite(x))
    return dict(n=len(values), min=values[0], median=median(values), mean=mean(values),
                p95=values[math.ceil(.95*len(values))-1], max=values[-1]) if values else dict(n=0)


def resident(path, row):
    """The common interval during which every warp of a CTA is executing."""
    stamp = json.loads(path.read_bytes())
    warps, n = stamp["warps"], int(row["warps"])
    check(len(warps) == 128, "Incomplete warp census")
    begins, ends, sms, edges = [], [], [], []
    for k in range(0,128,n):
        block = warps[k:k+n]
        check(len({x[3] for x in block}) == 1, "A block crossed SMs")
        sm = block[0][3]
        begin, end = max(x[0] for x in block), min(x[2] for x in block)
        check(end > begin, "Disjoint members of a block")
        begins.append(begin)
        ends.append(end)
        sms.append(sm)
        edges += [(begin,1,sm),(end,-1,sm)]
    counts = defaultdict(int)
    peak_cta = peak_sm = 0
    for t, sign, sm in sorted(edges):
        counts[sm] += sign
        peak_cta = max(peak_cta, sum(counts.values()))
        peak_sm = max(peak_sm, sum(v>0 for v in counts.values()))
    span = max(ends)-min(begins)
    return dict(case=row["case"], mode=row["mode"], distinct_sms=len(set(sms)), peak_sms=peak_sm,
                peak_ctas=peak_cta, cta_span_ns=span,
                common_ns=max(0,min(ends)-max(begins)),
                mean_live_ctas=sum(b-a for a,b in zip(begins,ends))/span,
                launch_span_ns=max(begins)-min(begins), start_ns=min(begins)-stamp["epoch"],
                end_ns=max(ends)-stamp["epoch"],
                wave_delay_ns=median(x[0] for x in warps[64:])-median(x[0] for x in warps[:64]),
                commanded_delay_ns=int(row.get("split_delay_ns", 0)))


def audit(raw, out):
    root = next((raw / "time").iterdir())
    events = read(root / "events.csv")
    passed = read(out / "passes.csv")
    paired = read(out / "direction.csv")
    bench = read(out / "bench.csv")
    lookup = {(r["case"],r["mode"]):r for r in bench}
    check(len(lookup) == len(bench), "Repeated mode")
    stamps, launch = [], []
    # Event timestamps have origin start.record. Scanner timestamps have
    # origin named epoch, slightly earlier. Only use the latter diagnostically.
    for r in events:
        key = r["case"], r["mode"]
        if int(r["rep"]) < 0 or key not in lookup:
            continue
        a,b,c,d,e,f = (int(r[k]) for k in ("i0","i1","a0","a1","k_start","k_end"))
        launch.append(dict(case=key[0], mode=key[1], rep=r["rep"], lag_ns=r["lag_ns"],
            i_ns=b-a, a_ns=d-c, elapsed_ns=max(b,d)-(min(a,c) if b and d else max(a,c)),
            overlap_ns=max(0,min(b,d)-max(a,c)), actual_lag_ns=c-a if b and d else 0,
            gate_ns=f-e, gate_minus_event_ns=e-a if b else 0,
            gate_overlap_ns=max(0,min(f,d)-max(e,c)),
            distinct_sms=len(set(r["sm_ids"].split())), launch_span_ns=r["launch_span_ns"]))
        if r["rep"] == "0" and b and not key[1].startswith("control_"):
            t = resident(root / ("-".join(key)+".json"), lookup[key])
            check(t["distinct_sms"] == launch[-1]["distinct_sms"], "SM census mismatch")
            stamps.append(t)
    real = {"joint", "plus25", "minus25", "plus75", "minus75"}
    stats = dict(device=json.loads((root / "device.json").read_bytes()),
                 ncu_replays=len(list((raw / "counter").iterdir())),
                 event_rows=len(events), range_count=len(passed), row_count=len(bench),
                 invalid_active_hits=sum(r["mode"]!="control_I" and
                                         not math.isfinite(float(r["hit_pct"])) for r in bench))
    for key, modes in (("joint", {"joint"}), ("real", real), ("serial", {"IA","AI"}),
                       ("control", {"control_"+m for m in real}), ("I", {"I"}), ("A", {"A"})):
        sample = [r for r in bench if r["mode"] in modes]
        group = dict(modes=len(sample))
        stats[key] = group
        for field in ("overlap_ns","active_overlap_ns","i_wait_proxy_ns","i_sm_count",
                      "i_launch_span_ns","ncu_elapsed_shift_pct","ncu_overlap_shift_ns"):
            group[field] = summary(number(r[field]) for r in sample)
        group["abs_ncu_elapsed_shift_pct"] = summary(abs(float(r["ncu_elapsed_shift_pct"])) for r in sample)
        group["abs_signed_release_error_ns"] = summary(abs(number(r["lag_ns"])-
                                                          number(r["actual_lag_ns"])) for r in sample)
        group["no_active_overlap"] = sum(number(r["active_overlap_ns"])==0 for r in sample)
        for field in ("elapsed_shift_pct", "overlap_shift_pct_of_pass1_wall"):
            group["pass_abs_"+field] = summary(abs(number(r[field])) for r in passed if r["mode"] in modes)
        for field in ("peak_ctas", "peak_sms", "mean_live_ctas", "launch_span_ns", "wave_delay_ns"):
            group["rep0_"+field] = summary(number(r[field]) for r in stamps if r["mode"] in modes)
    for target in ("I", "A"):
        part = [r for r in paired if r["target"] == target]
        stats["direction_"+target] = {k:summary(number(r[k]) for r in part) for k in
            ("delta_dr", "delta_lr", "delta_dr_pct_of_lr", "delta_hit_pct", "delta_elapsed_ns_pct",
             "delta_i_control_ns_pct")}
        stats["direction_"+target]["positive_both"] = sum(min(number(r["delta_rep1_dr"]),
            number(r["delta_rep2_dr"]))>0 for r in part if "delta_rep2_dr" in r)
    write(out/"residency.csv", stamps)
    write(out/"samples.csv", launch)
    with (out / "audit.json").open("x") as f:
        print(json.dumps(stats, indent=2, allow_nan=False), file=f)


if __name__ == "__main__":
    audit(Path(sys.argv[1]), Path(sys.argv[2]))
