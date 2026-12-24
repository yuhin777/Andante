"""Cross-panel acquisition checks and descriptive statistics, for scoring only."""

from collections import defaultdict
import hashlib
import json
from pathlib import Path
from statistics import median
import sys

from audit import read, summary
from design import check, groups, sha, write

PANELS = {"test": ("t1", 507, 60), "wide": ("w1", 225, 60),
          "split": ("p1", 225, 60), "paced": ("q1", 150, 40)}
JOINT = {"joint", "plus25", "minus25", "plus75", "minus75"}


def verify(root, panel, identities, digests, stream_log):
    tag, n, e = PANELS[panel]
    src, data = root / (tag+"-source"), root / panel
    worker = root / tag
    check(json.loads((worker / "run.json").read_bytes())["state"] == "succeeded", "GPU status")
    for line in (root / (tag+"-source.sha256")).read_text().splitlines():
        digest, name = line.split("  ")
        check(sha(src / name) == digest, f"Source mismatch {panel} {name}")
    raw = worker / "artifacts/out"
    check(sha(raw / "solos.csv") == sha(data / "solos.csv") == sha(root / (tag+"-early.csv")),
          "Early timing and verified export disagree")
    time = next((raw / "time").iterdir())
    for path in time.glob("*.bin.json"):
        x = json.loads(path.read_bytes())
        check(identities.setdefault(path.name, x)==x, f"Consumer inputs changed {path}")
    conditions = read(src / "design.csv")
    for r in conditions:
        if r["mode"] != "I":
            continue
        # The allocation covers the smallest fan for the entire fixture.
        # torch.random_ need not preserve a prefix across differently sized calls.
        fan = min(int(x["fan"]) for x in conditions if x["key"] == r["key"])
        nbytes = int(r["history_stride"])*(128//fan)
        case = r["case"]
        warp = json.loads((time / (case+"-I.json")).read_bytes())["warps"]
        payload = [v[4] for v in warp]
        logical = [payload[64*(i%2)+i//2] for i in range(128)] if "split_delay_ns" in r else payload
        checksum = hashlib.sha256(str(logical).encode()).hexdigest()
        key = case,nbytes
        check(digests.setdefault(key, checksum) == checksum, "Same allocation changed contents")
        base = next(v for (name,_),v in digests.items() if name == case)
        stream_log.append(dict(panel=panel, case=case, allocation_bytes=nbytes, minimum_fan=fan,
                               logical_warp_checksum=checksum, matches_primary=int(checksum==base)))
    bench = read(data / "bench.csv")
    check(len(bench)==n and len(read(data / "evictions.csv"))==e, f"Incorrect panel {panel}")
    check(len(read(data / "passes.csv")) == 2*(n+e), "Wrong number of ranges")
    check(len(read(data / "samples.csv")) == 11*n, "Wrong number of samples")
    report = json.loads((data / "audit.json").read_bytes())
    check(report["ncu_replays"] == 2, "Wrong number of application replays")
    check(report["serial"]["active_overlap_ns"]["max"]==0, "Unexpected serial kernel overlap")
    return bench, report


def diagnostics(root, panel, bench):
    census = {(r["case"], r["mode"]):r for r in read(root / panel / "residency.csv")}
    sample = defaultdict(list)
    for r in read(root / panel / "samples.csv"):
        sample[r["case"],r["mode"]].append(r)
    by_mode = {(r["case"],r["mode"]):r for r in bench}
    for r in bench:
        case, mode = key = r["case"], r["mode"]
        if key not in census:
            continue
        blocks = groups(r["profile"], int(r["length"]))
        p = int(r["p"])
        delay = int(r.get("split_delay_ns", 0))
        check(int(r["k_bytes"]) == 1088*sum(blocks), "K bytes")
        first = max(blocks)*2*8*p*1000//2730 + delay
        d = census[key]
        observed = float(d["wave_delay_ns"])
        gate_delay = float(r["i_gate_span_ns"])
        c = by_mode.get((case, "control_"+mode))
        a = by_mode[case,"A"]
        i = by_mode[case,"I"]
        status = dict(panel=panel, case=case, mode=mode, profile=r["profile"],
                      length=r["length"], fan=r["fan"], p=p, command_ns=delay,
                      deadline_span_ns=first, observed_gate_span_ns=gate_delay,
                      gate_vs_ideal=gate_delay / first, late_fraction=float(r["late_fraction"]),
                      mean_slip_ns=float(r["mean_slip_ns"]), observed_wave_ns=observed,
                      wave_error_ns=observed-delay, rep0_peak_sms=d["peak_sms"],
                      event_overlap_ns=r["overlap_ns"], active_overlap_ns=r["active_overlap_ns"],
                      gate_overlap_ns=median(int(x["gate_overlap_ns"]) for x in sample[key]),
                      launch_wait_ns=r["i_wait_proxy_ns"],
                      read_k_bytes=int(r["k_bytes"]), solo_l2_read_bytes=float(i["lr"]),
                      solo_dram_read_bytes=float(i["dr"]),
                      solo_l2_vs_k_pct=100*(float(i["lr"])/int(i["k_bytes"])-1),
                      solo_dram_vs_k_pct=100*float(i["dr"])/int(i["k_bytes"]),
                      control_a_vs_solo_pct=100*(float(c["a_ns"])/float(a["a_ns"])-1)
                      if c and mode in JOINT else "",
                      real_a_vs_control_pct=100*(float(r["a_ns"])/float(c["a_ns"])-1)
                      if c and mode in JOINT else "")
        yield status


def main(root, dest):
    dest.mkdir(parents=True)
    identities, digests, complete, stream_log = {}, {}, [], []
    reports = {}
    for panel in PANELS:
        bench, report = verify(root, panel, identities, digests, stream_log)
        records = list(diagnostics(root, panel, bench))
        complete.extend(records)
        info = {}
        for title, modes in (("lone", {"I"}), ("concurrent", JOINT), ("joint", {"joint"}),
                             ("attention_first", {"minus25","minus75"})):
            subset = [r for r in records if r["mode"] in modes]
            info[title] = {}
            for field in ("gate_vs_ideal", "late_fraction", "mean_slip_ns",
                          "solo_l2_vs_k_pct", "solo_dram_vs_k_pct",
                          "control_a_vs_solo_pct", "real_a_vs_control_pct", "launch_wait_ns"):
                info[title][field] = summary(float(r[field]) for r in subset if r[field]!="")
            info[title]["wave_abs_error_ns"] = summary(abs(r["wave_error_ns"]) for r in subset)
        reports[panel] = info
    check(len(identities)==28, "Consumer identity census")
    write(dest / "reader-checks.csv", stream_log)
    write(dest / "census.csv", complete)
    with (dest / "census.json").open("x") as f:
        print(json.dumps(reports, allow_nan=False, indent=2), file=f)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
