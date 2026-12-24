"""Acquisition quality checks only. Neither durations nor counters are fit here."""

import csv
import json
import math
from pathlib import Path
from statistics import median
import sys

from design import check, sha, write


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def summary(values):
    a=sorted(x for x in values if math.isfinite(x))
    return dict(count=len(a), minimum=a[0], median=median(a),
                p95=a[math.ceil(.95*len(a))-1], maximum=a[-1])


def audit(root,tag,panel):
    work=root/tag
    raw=work/"artifacts/out"
    run=json.loads((work/"run.json").read_bytes())
    check(run["state"]=="succeeded" and run["archive"]["status"]=="verified", "Run status")
    for name,item in run["archive"]["files"].items():
        p=work/"artifacts"/name
        check(sha(p)==item["sha256"] and p.stat().st_size==item["size"],f"Changed {p}")
    for line in (root/(tag+"-source.sha256")).read_text().splitlines():
        digest,name=line.split("  ")
        check(sha(root/(tag+"-source")/name)==digest, "Staged files changed")
    dest=root/panel
    bench=read(dest/"bench.csv")
    samples=read(dest/"samples.csv")
    checks=read(dest/"placement.csv")
    by_case={(r["case"],r["mode"]):r for r in bench}
    summary_rows=[]
    for r in checks:
        case=r["case"]
        i,a,b=map(int,(r["i_zone"],r["a_zone"],r["intersection"]))
        row=by_case[case,"I"]
        isolated=row["policy"]=="green"
        check((b==0 and i+a==84) if isolated else (i==a==b==84),"Overlap or missing placement")
        zones=json.loads((raw/"time"/(case+"-zones.json")).read_bytes())
        for trial,pair in enumerate(zones["samples"]):
            for arm,trace in zip(("I","A"),pair):
                coverage=len({v[0] for v in trace})
                mhz=median(v[3]*1000/(v[2]-v[1]) for v in trace)
                summary_rows.append(dict(case=case,trial=trial,arm=arm,count=coverage,
                    expected=i if arm=="I" else a,cycles_per_us=mhz))
    write(dest/"collectors.csv",summary_rows)
    activity=read(dest/"solo-activity.csv")
    report=dict(start=run["started_at"],finish=run["finished_at"],timing_samples=len(samples),
        condition_count=len(checks),mode_count=len(bench),solo_kernel_windows=len(activity),
        probe_trials=len(summary_rows),
        partial_probes=sum(r["count"]!=r["expected"] for r in summary_rows))
    modes=("joint","plus25","minus25")
    for n in (8,64):
        for policy in ("shared","green"):
            eligible=[r for r in bench if r["policy"]==policy and int(r["n_i"])==n]
            for group,names in (("concurrent",modes),("control",tuple("control_"+m for m in modes)),
                                ("simultaneous",("joint",))):
                selected=[r for r in eligible if r["mode"] in names]
                fields=("active_overlap_ns","overlap_ns","i_wait_proxy_ns","rep0_peak_sms",
                        "i_sm_count","i_clock_mhz","i_launch_span_ns")
                stats={field:summary(float(r[field]) for r in selected) for field in fields}
                stats.update(conditions=len(selected),no_active_overlap=sum(
                    float(r["active_overlap_ns"])==0 for r in selected))
                stats["abs_release_error_ns"]=summary(abs(float(r["actual_lag_ns"])-float(r["lag_ns"]))
                                                       for r in selected)
                report[f"{policy}{n}_{group}"]=stats
    with (raw/"monitor.csv").open() as f:
        rows=list(csv.reader(f))
    check(rows and "clocks.current.sm" in rows[0][1],"Missing clocks")
    valid=[int(r[1].split()[0]) for r in rows[1:] if len(r)>=2 and r[1].split()[0].isdigit()]
    report["gpu_clock_log_mhz"]=summary(valid)
    with (dest/"audit.json").open("x") as f:
        print(json.dumps(report,indent=2,allow_nan=False),file=f)
    print(report["probe_trials"],"probe trials,",report["partial_probes"],"partial")


if __name__=="__main__":
    audit(Path(sys.argv[1]),*sys.argv[2:])
