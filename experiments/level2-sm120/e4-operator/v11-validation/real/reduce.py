"""Validate physical input identity, timing, activity and counters independently."""

import argparse
from collections import defaultdict
import csv
import gzip
import json
from pathlib import Path
from statistics import median, mean

from design import BUNDLE, GPU, METRICS, check, rows, sha, write


def doc(path):
    return json.loads(path.read_bytes())


def integrity(raw):
    check((raw / "exit").read_text().strip() == "0", "Acquisition failed")
    expected = {s.split("  ")[1]: s.split("  ")[0] for s in
                (raw / "SHA256SUMS").read_text().splitlines()}
    actual = {"./"+str(p.relative_to(raw)): sha(p) for p in raw.rglob("*")
              if p.is_file() and p.name != "SHA256SUMS"}
    check(actual == expected, "Raw evidence changed")


def counts(path):
    with gzip.open(path, "rt") as f:
        header, units, *records = csv.reader(line for line in f if line.startswith('"'))
    for i, rec in enumerate(records):
        check(rec[header.index("Kernel Name")] == "range" and int(rec[header.index("ID")]) == i,
              "Invalid range ID")
        v = {}
        for k, label in METRICS.items():
            j = header.index(label)
            check(units[j] == ("sector" if k.startswith("l") else "byte"), f"Bad unit {label}")
            v[k] = int(rec[j].replace(",", "")) * (32 if k in ("lr", "lw") else 1)
        check(min(v.values()) >= 0,
              f"Invalid counter {i}")
        yield v


def evictions(plan):
    out = []
    for p in plan:
        if p["deep"] and p["state"] == "cold" and p["mode"] in ("I", "A"):
            for condition in ("idle", "other"):
                out.append(dict(p, mode=f"evict_{p['mode']}_{condition}"))
    return out


def metrics(row, config, pi, pa):
    mode = row["mode"]
    mode = mode.split("_")[1] if mode.startswith("evict_") else mode.removeprefix("control_")
    a, b, c, d = (int(row[k]) for k in ("i0", "i1", "a0", "a1"))
    lag = int(row["lag_ns"])
    pct = config["lag_pct"]
    check(lag == (pi*pct//100 if pct >= 0 else -(pa*(-pct)//100)), "Release changed")
    check(b > a >= 0 if mode != "A" else a == b == 0, "I span")
    check(d > c >= 0 if mode != "I" else c == d == 0, "A span")
    check((mode != "IA" or b <= c) and (mode != "AI" or d <= a), "Serial ordering")
    first = min(a, c) if b and d else max(a, c)
    sms = list(map(int, row["sm_ids"].split()))
    check(len(sms) == (config["n_i"] if b else 0), "SM tracing")
    k0, k1, k2 = (int(row[k]) for k in ("k_start", "k_last", "k_end"))
    check((not b) or 0 < k0 <= k1 <= k2, "Kernel ordering")
    return dict(i_ns=b-a, a_ns=d-c, elapsed_ns=max(b,d)-first,
                overlap_ns=max(0,min(b,d)-max(a,c)), actual_lag_ns=c-a if b and d else 0,
                i_sm_count=len(set(sms)), i_launch_span_ns=int(row["launch_span_ns"]),
                i_cta_ns=k2-k0, i_gate_span_ns=k1-k0, i_control_ns=int(row["condition_ns"]),
                i_wait_proxy_ns=k0-a if b else 0, max_slip_ns=int(row["max_slip_ns"]),
                mean_slip_ns=float(row["mean_slip_ns"]), late_fraction=float(row["late_fraction"]))


def read_events(path, lookup, pilots, checks, reps, counters=None):
    observed, h = defaultdict(dict), defaultdict(list)
    with path.open() as f:
        events = list(csv.DictReader(f))
    if counters is not None:
        check(len(counters) == len(events), "Counter count")
    for i, row in enumerate(events):
        case, mode = row["case"], row["mode"]
        key = case, mode
        rep = int(row["rep"])
        check(i == int(row["order"]), "Event order")
        cfg = lookup[key]
        check(rep not in observed[key], "Duplicate repetition")
        v = metrics(row, cfg, *pilots[case])
        if v["i_ns"] and not mode.startswith("control_"):
            digest = row["i_digest"]
            check(digest and digest == checks.setdefault((cfg["key"], cfg["fan"]), digest),
                  f"K stream changed {key}")
        if rep < 0:
            check(counters is None and mode in ("I", "A"), "Invalid pilot")
            h[key].append(v["elapsed_ns"])
        else:
            if counters is not None:
                v.update(counters[i])
            observed[key][rep] = v
    if counters is None:
        for name, pilot in pilots.items():
            for arm, value in zip(("I", "A"), pilot):
                check(len(h[name,arm]) == 5 and median(h[name,arm]) == value, "Pilot mismatch")
    check(observed.keys() == lookup.keys(), f"Missing points in {path}")
    for key, records in observed.items():
        check(set(records) == set(range(reps)), f"Missing repetitions {key}")
    return observed


def aggregate(values):
    return {k: median(v[k] for v in values.values()) for k in values[0]}


def activities(path, plan, sources, bundle):
    import sys
    sys.path.insert(0, str(bundle))
    from dispatch import attention

    by_case, parsed = defaultdict(list), {}
    for row in plan:
        by_case[row["case"]].append(row)
    for line in path.read_text().splitlines():
        record = json.loads(line)
        case, kernels = record["case"], record["kernels"]
        kernels.sort(key=lambda x: x["begin"])
        starts = [j for j, k in enumerate(kernels) if "mark_epoch" in k["name"]]
        check(len(starts) == len(by_case[case]), f"Missing common start {case}")
        for j, p in zip(starts, by_case[case]):
            mode = p["mode"].removeprefix("control_")
            trace = []
            for k in kernels[j+1:]:
                if "sweep_data" in k["name"] or "mark_epoch" in k["name"]:
                    break
                if "lag_delay" not in k["name"]:
                    trace.append(k)
            i = [k for k in trace if "index_reader" in k["name"]]
            a = [k for k in trace if "index_reader" not in k["name"] and
                 not k["name"].startswith(("Memcpy", "Memset", "[memory]"))]
            check(len(i) == int(mode != "A"), f"Wrong scanner dispatch {case}")
            if mode != "I":
                backend = sources[p["key"]]["request"]["validation"]["backend"]
                calls = attention(p["profile"], backend, [k["name"] for k in a])
                if p["profile"] in ("glm", "ernie", "csa"):
                    symbol = "map_batch" if p["profile"] == "csa" else "map_ids_kernel"
                    check(any(symbol in k["name"] for k in a), f"Missing mapping {case}")
            else:
                calls = []
                check(not a, f"Extraneous kernels {case}")
            start, end = (i[0]["begin"], i[0]["end"]) if i else (0, 0)
            # Merge intervals to avoid counting any overlapping device events twice.
            merged = []
            for k in a:
                if merged and k["begin"] <= merged[-1][1]:
                    merged[-1][1] = max(merged[-1][1], k["end"])
                else:
                    merged.append([k["begin"], k["end"]])
            active = sum(b-a for a,b in merged)
            overlap = sum(max(0, min(end,b)-max(start,a)) for a,b in merged)
            parsed[case,p["mode"]] = dict(active_overlap_ns=round(overlap*1000),
                active_i_ns=round((end-start)*1000), active_a_ns=round(active*1000),
                active_lag_ns=round((merged[0][0]-start)*1000) if i and merged else 0,
                attention_calls=len(calls))
    check(len(parsed) == len(plan), "Incomplete activity audit")
    return parsed


def verify(raw, src, sources):
    identity = {}
    for phase in ("time", "counter"):
        attempts = sorted((raw / phase).iterdir())
        check(attempts and (phase != "time" or len(attempts) == 1), "No complete worker")
        for folder in attempts:
            meta = doc(folder / "device.json")
            check(meta["uuid"] == GPU and meta["sms"] == 84 and meta["bundle"] == BUNDLE and
                  meta["resident"] >= 1 and meta["local"] == 0, "Device or resources mismatch")
            for key, source in sources.items():
                actual = doc(folder / (source["file"]+".json"))
                request = source["request"]
                check(actual["map_sha256"] == source["map_sha256"] and
                      actual["ids_sha256"] == request["ids_sha256"] and
                      actual["maps_sha256"] == request["maps_sha256"] and
                      actual == identity.setdefault(key, actual), f"Input/output changed {key}")
    return sorted((raw / "time").iterdir())[0], sorted((raw / "counter").iterdir())


def replays(ncu, lookup, pilots, checks, panel, counters):
    """Check the deterministic row-to-range join across all app replays."""
    trials, transitions = [], []
    signature = None
    for folder in ncu:
        path = folder / "events.csv"
        with path.open() as f:
            records = list(csv.DictReader(f))
        current = [tuple(r[k] for k in ("case","mode","rep","order","lag_ns","i_digest"))
                   for r in records]
        if signature is None:
            signature = current
        check(current == signature, f"Replay join changed {folder}")
        trials.append(read_events(path, lookup, pilots, checks, 1 if panel == "smoke" else 2,
                                  counters))
    for case, mode, rep, order, lag, digest in signature:
        row = dict(case=case, mode=mode, rep=rep, order=order, lag_ns=lag, i_digest=digest)
        series = [result[case,mode][int(rep)] for result in trials]
        for metric in ("i_ns", "a_ns", "elapsed_ns", "overlap_ns", "actual_lag_ns",
                       "i_sm_count", "i_wait_proxy_ns", "i_launch_span_ns", "i_control_ns"):
            values = [r[metric] for r in series]
            row.update({f"pass{j}_{metric}":v for j,v in enumerate(values, 1)})
            row[f"span_{metric}"] = max(values)-min(values)
        row["elapsed_shift_pct"] = 100*(series[-1]["elapsed_ns"]/series[0]["elapsed_ns"]-1)
        row["overlap_shift_pct_of_pass1_wall"] = 100*(
            series[-1]["overlap_ns"]-series[0]["overlap_ns"])/series[0]["elapsed_ns"]
        transitions.append(row)
    return trials, transitions


def directional(probes):
    """Compare target-only ranges after the other client vs. a clock-delay."""
    pairs = defaultdict(dict)
    for r in probes:
        _, target, treatment = r["mode"].split("_")
        pairs[r["case"], target][treatment] = r
    for (case, target), arms in pairs.items():
        p, q = arms["idle"], arms["other"]
        row = {k:p[k] for k in ("case", "profile", "length", "fan", "k_bytes")}
        row["target"] = target
        for k in ("i_control_ns", "elapsed_ns", *METRICS, "hit_pct"):
            row[f"idle_{k}"] = p[k]
            row[f"other_{k}"] = q[k]
            row[f"delta_{k}"] = q[k]-p[k]
        for metric in ("lr", "dr", "elapsed_ns", "i_control_ns"):
            row[f"delta_{metric}_pct"] = (100*(q[metric]/p[metric]-1)
                                         if p[metric] > 0 else float("nan"))
        # A percentage of target L2 reads remains defined on fully cached histories.
        row["delta_dr_pct_of_lr"] = 100*(q["dr"]-p["dr"])/p["lr"]
        for j in range(1, p["profiles"]+1):
            for metric in ("lr", "dr", "l2_read_hit_sectors"):
                key = f"rep{j}_{metric}"
                row[f"delta_{key}"] = q[key]-p[key]
        yield row


def main(panel, src, raw, out, solos_only):
    integrity(raw)
    out.mkdir(parents=True, exist_ok=True)
    sources = doc(src / "sources.json")
    pilots = doc(raw / "pilots.json")
    if panel == "wide":
        from wide import rows as wide_rows
        plan = list(wide_rows(panel))
    elif panel == "split":
        from split import rows as split_rows
        plan = list(split_rows(panel))
    elif panel == "paced":
        from paced import rows as paced_rows
        plan = list(paced_rows(panel))
    elif panel == "paired":
        from paired import rows as paired_rows
        plan = list(paired_rows(panel))
    else:
        plan = list(rows(panel))
    with (src / "design.csv").open() as f:
        check(list(csv.DictReader(f)) == [{k:str(v) for k,v in r.items()} for r in plan],
              "Acquisition plan mismatch")
    ex = evictions(plan)
    lookup = {(p["case"],p["mode"]): p for p in plan+ex}
    check(len(sources) == len({r["key"] for r in plan}), "Source count")
    time, ncu = verify(raw, src, sources)
    checks = {}
    measurements = read_events(time / "events.csv", lookup, pilots, checks, 2 if panel=="smoke" else 11)
    solos = []
    for key, p in lookup.items():
        if p["mode"] in ("I", "A", "control_I"):
            pi, pa = pilots[p["case"]]
            v = aggregate(measurements[key])
            solos.append(dict(**p, pilot_i_ns=pi, pilot_a_ns=pa, i_ns=v["i_ns"],
                              a_ns=v["a_ns"], elapsed_ns=v["elapsed_ns"]))
    if solos_only:
        if (out / "solos.csv").exists():
            with (out / "solos.csv").open() as f:
                check(list(csv.DictReader(f)) == [{k:str(v) for k,v in r.items()} for r in solos],
                      "Early solo export does not match independent reduction")
        else:
            write(out/"solos.csv", solos)
        (out/"pilots.json").write_text(json.dumps(pilots, indent=2)+"\n")
        print("Published only solo timings and pilot release commands")
        return

    with (out / "solos.csv").open() as f:
        check(list(csv.DictReader(f)) == [{k:str(v) for k,v in r.items()} for r in solos],
              "Solo timing table changed")
    counters = list(counts(raw / "counters.csv.gz"))
    if (raw / "solos.csv").is_file():
        check((raw / "solos.csv").read_bytes() == (out / "solos.csv").read_bytes(),
              "On-device timing export changed")
    trials, transitions = replays(ncu, lookup, pilots, checks, panel, counters)
    replicas = trials[0]
    active = activities(time / "activity.jsonl", plan, sources, src / "bundle")
    main_rows, probes = [], []
    for key, p in lookup.items():
        pi, pa = pilots[p["case"]]
        pct = p["lag_pct"]
        lag = pi*pct//100 if pct >= 0 else -(pa*(-pct)//100)
        measured = aggregate(measurements[key])
        profiled = aggregate(dict(enumerate(v for trial in trials for v in trial[key].values())))
        counts_mean = {k:mean(x[k] for x in replicas[key].values()) for k in METRICS}
        # Nsight can collect lookup hits on a separate application replay.
        # The zero-payload control has no meaningful K-sector hit ratio.
        valid = all(0 < v["lr"] and v["lr"] >= 32*v["l2_read_hit_sectors"]
                    for v in replicas[key].values())
        hit_pct = (100*32*counts_mean["l2_read_hit_sectors"]/counts_mean["lr"]
                   if valid and p["mode"] != "control_I" else float("nan"))
        row = dict(**p, lag_ns=lag, pilot_i_ns=pi, pilot_a_ns=pa, **measured, **counts_mean,
                   hit_pct=hit_pct, repeats=len(measurements[key]), profiles=len(replicas[key]),
                   **{"ncu_"+k:v for k,v in profiled.items() if k not in METRICS},
                   **{f"rep{j+1}_{k}":v[k] for j,v in replicas[key].items() for k in METRICS},
                   ncu_elapsed_shift_pct=100*(profiled["elapsed_ns"]/measured["elapsed_ns"]-1),
                   ncu_overlap_shift_ns=profiled["overlap_ns"]-measured["overlap_ns"])
        if key in active:
            main_rows.append({**row,**active[key]})
        else:
            probes.append(row)
    write(out/"bench.csv", main_rows)
    write(out/"evictions.csv", probes)
    write(out/"direction.csv", list(directional(probes)))
    write(out/"passes.csv", transitions)
    print(len(sources), "fixtures,", len(main_rows), "modes,", len(probes), "conditioned probes,",
          len(counters), "NCU ranges")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", choices=("smoke", "test", "wide", "split", "paced", "paired"))
    for arg in ("src", "raw", "out"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--solos-only", action="store_true")
    main(**vars(parser.parse_args()))
