#!/usr/bin/env python3
"""Derive per-hart timing, matched ratios and a separately labeled prefill forecast."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

HART = ("issued fp mma_live window dxa k64 k16 idx_dots idx_busy mma_window mma_fp "
        "window_fp idx_busy_k16 hazard wb first_dot last_store").split()
OVERLAP = "worker_fp worker_fp_dot worker_fp_window triple idx_dot_k16".split()
SCAN = "rank response request arrival ack grant merge close key admit dot".split()
PHASES = ("qk", "softmax", "pv", "output")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def div(x, y):
    return (x + y - 1) // y


def events(path):
    """Parse rising-edge probes. PC marker times are issue edges."""
    names = defaultdict(lambda: defaultdict(list))
    harts, scans, overlaps = {}, defaultdict(list), {}
    total = None
    for line in path.read_text().splitlines():
        words = line.split()
        if not words:
            continue
        tag = words[0]
        if tag == "E":
            names[int(words[2])][words[4].removeprefix("csa_")].append(int(words[1]))
        elif tag in ("H", "O"):
            fields, table = (HART, harts) if tag == "H" else (OVERLAP, overlaps)
            require(len(words) == 2 + len(fields), line)
            table[int(words[1])] = dict(zip(fields, map(int, words[2:])))
        elif tag == "X":
            h, ordinal, *values = map(int, words[1:])
            require(ordinal == len(scans[h]) and len(values) == len(SCAN)*3, line)
            scans[h].append({k: dict(zip(("first", "last", "count"), values[3*i:3*i+3]))
                             for i, k in enumerate(SCAN)})
        elif tag == "TOTAL":
            total = dict(zip(("launch", "read_bytes", "write_bytes", "hits", "misses"),
                             map(int, words[1:])))
    require(total and len(harts) == len(overlaps), f"partial trace {path}")
    for h in harts:
        harts[h].update(overlaps[h])
    return total, harts, names, scans


def check_scan(scan, live, p):
    g = div(live, 16)
    counts = dict(rank=live, request=72+17*g, response=72+17*g, key=17*g, dot=g*32*(64//p),
                  grant=16, ack=16, merge=div(live, 256), close=div(live, 256), admit=1, arrival=1)
    for key, expected in counts.items():
        require(scan[key]["count"] == expected, f"{key} count for J={live}: {scan[key]}")
    require(scan["admit"]["first"] < scan["dot"]["first"] <= scan["dot"]["last"]
            < scan["rank"]["last"] <= scan["merge"]["last"] < scan["grant"]["first"]
            and scan["ack"]["last"] == scan["arrival"]["first"], "IDX publication order")


def summarize(path):
    meta = json.loads((path / "run.json").read_text())
    require(meta["status"] == "pass", f"unvalidated replay {path}")
    for file, digest in meta["hashes"].items():
        if file not in ("input.bin", "output.bin") or (path / file).exists():
            require(hashlib.sha256((path / file).read_bytes()).hexdigest() == digest, file)
    require("PASS " in (path / "check.log").read_text(), f"failed oracle {path}")
    code = (path / "code.bin").read_bytes()
    require(len(code) == 32768, "bad IRAM size")
    total, harts, names, scans = events(path / "events.log")
    total["consumer_sha256"] = hashlib.sha256(code[0x4004:]).hexdigest()
    n, rows, history = meta["cores"], meta["rows"], meta["history"]
    batches = meta.get("attn_batches", 4)
    require(batches in (1, 2, 3, 4), f"bad attn_batches {batches}")
    native, full = meta["mode"] == "native", not meta["index_only"]
    p = 2 if n == 2 else 4
    require(set(harts) == set(range(n)), "hart count")
    active = min(n, rows)
    for h, data in harts.items():
        if h >= active:
            require(not (data["first_dot"] or data["last_store"] or data["k16"]), "idle hart")
            continue
        e = names[h]
        live = [(history-rows+r+1)//4 for r in range(h, rows, n)]
        t = len(live)
        require(len(e["row_done"]) == len(e["export"]) == t, "missing row")
        require(data["first_dot"] > 0 and bool(data["last_store"]) == full, "timing boundary")
        require(data["k16"] == int(full)*t*2*640*512*(16*batches)//(16*p), "K16 count")
        data["live"] = live
        data["rows"] = detail = []
        if native:
            blocks = sum(div(j, 64) for j in live)
            require(data["k64"] == blocks*8192//p and not data["idx_dots"], "native K64 count")
            require(len(e["mma_block"]) == blocks, "lost MMA block")
            require(len(e["reduce_block"]) == blocks*meta["workers"], "worker count")
            require(len(e["read_block"]) == blocks*int(meta["staged"]), "reader count")
        else:
            require(data["idx_dots"] == sum(div(j, 16)*32*(64//p) for j in live)
                    and not data["k64"], "IDX K64 count")
            require(len(scans[h]) == t, "IDX job count")
        cursor = 0
        for i, j in enumerate(live):
            item = dict(live=j, export=e["export"][i])
            if native:
                b, w = div(j, 64), meta["workers"]
                first_worker = e["reduce_block"][cursor*w]
                last_worker = e["reduce_done"][(i+1)*w-1]
                item.update(start=e["native"][i], scores_ready=e["scores_ready"][i],
                            score=e["scores_ready"][i]-e["native"][i],
                            mma_span=e["producer_done"][i]-e["producer"][i],
                            worker_span=last_worker-first_worker,
                            first_worker=first_worker, last_worker=last_worker,
                            topk=e["selected"][i]-e["topk"][i],
                            worker_fence_minus_mma_return=last_worker-e["producer_done"][i])
                if meta["staged"]:
                    item["reader_span"] = e["reader_done"][i]-e["read_block"][cursor]
                if b > 1:
                    item["block_interval"] = (e["reduce_block"][(cursor+b-1)*w]-first_worker)/(b-1)
                cursor += b
            else:
                scan = scans[h][i]
                check_scan(scan, j, p)
                end = scan["arrival"]["first"]
                item.update(start=e["submit"][i], scan_events=scan,
                            score_select=end-scan["dot"]["first"]+1,
                            publication=end, join_lag=e["published"][i]-end,
                            publish_control=e["export"][i]-e["published"][i])
                require(item["join_lag"] >= 0, "joined before publication")
            if full:
                if i == 0:
                    require(len(e["attention"]) == len(e["attention_done"]) == t, "missing attention")
                    for k in PHASES:
                        require(len(e[k]) == t*batches, f"bad {k} marker count")
                start, done = e["attention"][i], e["attention_done"][i]
                item.update(attention_start=start, attention_done=done, attention=done-start,
                            translation=e["qk"][batches*i]-start, export_control=start-item["export"])
                for phase in PHASES:
                    item[phase] = 0
                for batch in range(batches):
                    markers = [e[k][i*batches+batch] for k in PHASES]
                    markers.append(e["qk"][i*batches+batch+1] if batch + 1 < batches else done)
                    for k, a, z in zip(PHASES, markers, markers[1:]):
                        require(a < z, "out-of-order attention markers")
                        item[k] += z-a
                require(item["translation"] + sum(item[k] for k in PHASES) == done-start,
                        "attention partition")
                if i:
                    prev = detail[-1]
                    item["gap"] = start-prev["attention_start"]
                    item["exposed_after_attention"] = start-prev["attention_done"]
                    if not native:
                        item["scan_attention_intersection"] = max(0, min(prev["attention_done"], end+1)
                                                  - max(prev["attention_start"], scan["admit"]["first"]))
                        if meta["serial"]:
                            require(not item["scan_attention_intersection"], "overlap in serialized control")
            detail.append(item)
        if full:
            data["fill"] = detail[0]["attention_start"] - data["first_dot"]
            data["drain"] = data["last_store"] + 1 - detail[-1]["attention_start"]
            data["sparse"] = data["last_store"]+1-data["first_dot"]
            require(data["fill"]+sum(r["gap"] for r in detail[1:])+data["drain"] == data["sparse"],
                    "sparse partition")
    total.update(harts=list(harts.values())[:active], first=min(harts[h]["first_dot"] for h in range(active)))
    if full:
        total["last"] = max(h["last_store"] for h in harts.values())
        total["sparse"] = total["last"] + 1 - total["first"]
        require(0 < total["sparse"] <= total["launch"], "bad sparse interval")
    return {"name": path.name, "meta": meta, **total}


def project(run, target=128):
    """Replay-measured fill, per-hart warm interval and final drain.

    Use the measured block cadence for the native scoring span and the
    measured IDX group cadence for visible work. The measured schedules
    cover only the final two waves. Selection and locality are empirical.
    """
    meta = run["meta"]
    n, history = meta["cores"], meta["history"]
    require(n in (1, 2, 4) and meta["rows"] == 2*n and history in (32768, 131072), "anchor shape")
    require(target >= 2*n and target <= 128 and target % n == 0, "projection shape")
    endpoints = []
    for h, data in enumerate(run["harts"]):
        a, b = data["rows"]
        count = target//n
        # J differs by at most 32 across the final 128 original positions.
        # Native still executes a complete final 64-Key packet on every row.
        live = [(history-target+r+1)//4 for r in range(h, target, n)]
        require(all(div(j, 64) == div(b["live"], 64) for j in live), "changed native panel count")
        fill, step, drain = data["fill"], b["gap"], data["drain"]
        ticks = data["first_dot"] - run["first"] + fill + (count-1)*step + drain
        adjustment = 0
        if meta["mode"] == "idx":
            if not meta["serial"]:
                # Only the first join in a two-wave run submits a successor.
                # Each added nonterminal join pays that control cost again.
                extra = a["publish_control"] - b["publish_control"]
                require(extra >= 0, "unexpected submission cost")
                adjustment += (count-2)*extra
            for i, j in enumerate(live):
                ref = b if i else a
                dots = ref["scan_events"]["dot"]
                groups = div(ref["live"], 16)
                period = (dots["last"]-dots["first"]+1)/groups
                delta = (div(j, 16)-groups)*period
                # A shorter scan cannot remove time already hidden by attention.
                exposed = ref["score_select"] if not i or meta["serial"] else max(
                    0, ref["publication"] + 1 - a["attention_done"])
                adjustment += max(-exposed, delta)
        else:
            # Scale only the vector-dependent rank work. A change in candidate
            # distribution, compaction path or tie pattern needs a new trace.
            for i, j in enumerate(live):
                ref = b if i else a
                adjustment += ref["topk"] * (div(j, 8)/div(ref["live"], 8)-1)
        endpoints.append(round(ticks + adjustment))
    if target == 2*n:
        require(max(endpoints) == run["sparse"], "anchor reconstruction")
    return max(endpoints)


def compare(runs):
    groups = defaultdict(dict)
    for run in runs:
        m = run["meta"]
        if (m["index_only"] or m["ties"] or m["staged"] or m["rescan"] or m["enable_idx"]
                or m["workers"] != 4 or (m["mode"] == "native" and m["serial"])):
            continue
        key = m["cores"], m["history"], m["rows"], m.get("attn_batches", 4)
        arm = "B" if m["mode"] == "native" else "S" if m["serial"] else "X"
        require(arm not in groups[key], f"duplicate arm {key} {arm}")
        groups[key][arm] = run
    report = []
    for (n, history, rows, attn_batches), arms in sorted(groups.items()):
        if not {"B", "X"}.issubset(arms):
            continue
        require(len({r["meta"]["hashes"]["input.bin"] for r in arms.values()}) == 1,
                "unmatched input images")
        require(all(r["meta"]["sources"] == arms["B"]["meta"]["sources"]
                    for r in arms.values()), "mixed source revisions")
        require(len({r["consumer_sha256"] for r in arms.values()}) == 1, "different consumer images")
        require(len({r["meta"]["fixture"] for r in arms.values()}) == 1, "mixed host oracles")
        if "S" in arms:
            require(arms["S"]["meta"]["executable"] == arms["X"]["meta"]["executable"],
                    "different IDX simulators")
        for metric in ("launch", "sparse", "projection"):
            if metric == "projection":
                if n not in (2, 4) or rows != 2*n or history not in (32768, 131072):
                    continue
                for r in arms.values():
                    project(r, rows)
                times = {a: project(r) for a, r in arms.items()}
            else:
                times = {a: r[metric] for a, r in arms.items()}
            item = dict(cores=n, history=history, rows=128 if metric == "projection" else rows,
                        attn_batches=attn_batches,
                        metric=metric, anchors={a: r["name"] for a, r in arms.items()}, **times)
            item["B/X"] = times["B"]/times["X"]
            if "S" in times:
                item["B/S"] = times["B"]/times["S"]
                item["S/X"] = times["S"]/times["X"]
            report.append(item)
    return report


def analyze(root):
    runs = [summarize(path.parent) for path in sorted(root.glob("*/run.json"))]
    require(runs, "no measured runs")
    inventory = root / "build.json"
    if inventory.exists():
        build = json.loads(inventory.read_text())
        for run in runs:
            m = run["meta"]
            require(m["executable"] == build["executables"][m["config"]], "simulator changed")
            require(m["fixture"] == build["fixture"], "host oracle changed")
            for path, digest in build["inputs"].items():
                if Path(path).name in m["sources"]:
                    require(m["sources"][Path(path).name] == digest, f"build mismatch {path}")
    table = compare(runs)
    # The one-core three-row case is held out from the two-row fit.
    holdout_groups = defaultdict(dict)
    for run in runs:
        m = run["meta"]
        if (m["cores"] != 1 or m["rows"] not in (2, 3) or m["history"] not in (32768, 131072)
                or m["index_only"] or m["ties"] or m["staged"] or m["rescan"] or m["enable_idx"]
                or m["workers"] != 4 or (m["mode"] == "native" and m["serial"])):
            continue
        arm = "native" if m["mode"] == "native" else "serial" if m["serial"] else "idx"
        key = m["history"], m.get("attn_batches", 4), arm
        require(m["rows"] not in holdout_groups[key], f"duplicate holdout {key} rows={m['rows']}")
        holdout_groups[key][m["rows"]] = run
    holdout = []
    for (history, attn_batches, arm), pair in sorted(holdout_groups.items()):
        anchor, observed = pair.get(2), pair.get(3)
        if anchor and observed:
            require(all(anchor["meta"][k] == observed["meta"][k] for k in
                        ("sources", "fixture", "executable", "history", "mode", "serial",
                         "cores", "workers", "staged", "rescan", "ties"))
                    and anchor["meta"].get("attn_batches", 4) == observed["meta"].get("attn_batches", 4)
                    and anchor["consumer_sha256"] == observed["consumer_sha256"],
                    "holdout mismatch")
            predicted = project(anchor, target=3)
            holdout.append(dict(history=history, attn_batches=attn_batches, arm=arm,
                                predicted=predicted, observed=observed["sparse"],
                                relative_error=predicted/observed["sparse"]-1))
    return dict(runs=runs, comparisons=table, holdout=holdout, build_inventory=inventory.exists())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="parent directory containing completed replay directories")
    p.add_argument("--json", action="store_true")
    args = p.parse_args()
    report = analyze(args.root)
    if args.json:
        print(json.dumps(report, indent=2))
        return
    show_batches = any(r["meta"].get("attn_batches", 4) != 4 for r in report["runs"])
    for r in report["runs"]:
        batches = (("batches", r["meta"].get("attn_batches", 4))
                   if show_batches and not r["meta"]["index_only"] else ())
        print(r["name"], *batches, "launch", r["launch"], "sparse", r.get("sparse", "-"))
    for row in report["holdout"]:
        print("holdout", row)
    for row in report["comparisons"]:
        batches = ("batches", row["attn_batches"]) if show_batches else ()
        print(row["metric"], row["cores"], row["history"], row["rows"], *batches,
              *(f"{k}={v:.6g}" for k, v in row.items() if "/" in k))


if __name__ == "__main__":
    main()
