#!/usr/bin/env python3
"""Derive per-hart timing, matched speedups, and multi-job holdout checks for MSA (mode=0)."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

HART = ("issued fp mma_live window dxa k64 k16 idx_dots idx_busy mma_window mma_fp "
        "window_fp idx_busy_k16 hazard wb first_dot last_store").split()
OVERLAP = "worker_fp worker_fp_dot worker_fp_window triple idx_dot_k16".split()
SCAN = "rank response request arrival ack grant merge close key admit dot".split()
PHASES = ("qk", "softmax", "pv", "combine", "output")
# The original f1389fd producer had neither a reducer warp nor a topk marker.
SINGLE_WARP_PRODUCER = "3d50e6f45e48f491def7d88e44df495d6bf6219f5fc9735488bb975263af2e2f"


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
            names[int(words[2])][words[4].removeprefix("msa_")].append(int(words[1]))
        elif tag in ("H", "O"):
            fields, table = (HART, harts) if tag == "H" else (OVERLAP, overlaps)
            require(len(words) == 2 + len(fields), line)
            table[int(words[1])] = dict(zip(fields, map(int, words[2:])))
        elif tag == "X":
            h, ordinal, *values = map(int, words[1:])
            require(ordinal == len(scans[h]) and len(values) == len(SCAN) * 3, line)
            scans[h].append({
                k: dict(zip(("first", "last", "count"), values[3 * i:3 * i + 3]))
                for i, k in enumerate(SCAN)
            })
        elif tag == "TOTAL":
            total = dict(zip(("launch", "read_bytes", "write_bytes", "hits", "misses"),
                             map(int, words[1:])))
    require(total and len(harts) == len(overlaps), f"partial trace {path}")
    for h in harts:
        harts[h].update(overlaps[h])
    return total, harts, names, scans


def check_scan(scan, blocks, rows, p):
    exp_rows = (rows + 1) // 2
    if blocks == 0:
        counts = dict(rank=0, request=0, response=0, key=0, dot=0,
                      grant=exp_rows, ack=exp_rows, merge=0, close=0, admit=1, arrival=1)
        for key, expected in counts.items():
            require(scan[key]["count"] == expected, f"{key} count for b=0: {scan[key]}")
        require(scan["admit"]["first"] < scan["grant"]["first"]
                and scan["ack"]["last"] == scan["arrival"]["first"], "IDX publication order (b=0)")
        return

    groups = 8 * blocks
    setup = ((rows + 7) & ~7) + ((rows + 15) >> 4)
    chunks = (rows + p - 1) // p
    counts = dict(
        rank=blocks * rows,
        request=setup + 17 * groups,
        response=setup + 17 * groups,
        key=17 * groups,
        dot=groups * 32 * chunks,
        grant=exp_rows,
        ack=exp_rows,
        merge=blocks,
        close=blocks,
        admit=1,
        arrival=1,
    )
    for key, expected in counts.items():
        require(scan[key]["count"] == expected, f"{key} count for b={blocks} R={rows}: {scan[key]}")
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

    n, blocks, rows = meta["cores"], meta["blocks"], meta["rows"]
    jobs = meta.get("jobs", n)
    k_sel = meta.get("k_sel", 4)
    require(1 <= k_sel <= 16, f"bad k_sel {k_sel}")
    native, full = meta["mode"] == "native", not meta["index_only"]
    single_warp = ("build_records" not in meta and
                   meta["sources"].get("producer.S") == SINGLE_WARP_PRODUCER)
    p = 2 if n == 2 else 4
    require(set(harts) == set(range(n)), "hart count")
    active = min(n, jobs)
    live_keys = 128 * blocks

    for h, data in harts.items():
        if h >= active:
            require(not (data["first_dot"] or data["last_store"] or data["k16"] or data["k64"]
                         or data["idx_dots"]), "idle hart")
            continue
        e = names[h]
        job_ids = list(range(h, jobs, n))
        t = len(job_ids)
        require(len(e["row_done"]) == len(e["export"]) == t, "missing job")
        if blocks > 0:
            require(data["first_dot"] > 0, "missing K64 dot marker")
        require(bool(data["last_store"]) == full, "timing boundary")
        require(data["k16"] == int(full) * t * rows * k_sel * 64 * 256 // p, "K16 count")
        data["jobs"] = job_ids
        data["rows"] = detail = []

        if native:
            require(data["k64"] == t * 2 * live_keys * 8 * ((rows + 7) // 8) // p
                    and not data["idx_dots"], "native K64 count")
            require(len(e["mma_block"]) == t * blocks, "lost MMA block")
            require(len(e["native"]) == len(e["producer"]) == len(e["selected"])
                    == len(e["producer_done"]) == t, "producer boundary count")
            if not single_warp:
                require(len(e["reduce_block"]) == t * blocks, "lost reduce block")
                require(len(e["reduce_done"]) == (t if blocks > 0 else 0), "reducer boundary count")
                require(len(e["topk"]) == t, "topk boundary count")
        else:
            require(data["idx_dots"] == t * 2 * live_keys * ((rows + p - 1) // p)
                    and not data["k64"], "IDX K64 count")
            require(len(scans[h]) == t, "IDX job count")

        for i, jid in enumerate(job_ids):
            item = dict(job_id=jid, blocks=blocks, rows=rows, export=e["export"][i])
            if native:
                start, selected, done = e["producer"][i], e["selected"][i], e["producer_done"][i]
                require(start < selected < done < item["export"], "out-of-order native producer markers")
                item.update(start=e["native"][i], topk_export_span=selected - start)
                if single_warp:
                    item["producer_to_done_span"] = done - start
                else:
                    topk = e["topk"][i]
                    require(start < topk < selected, "out-of-order topk marker")
                    item.update(producer_span=topk - start, topk_span=selected - topk)
                    if blocks > 0:
                        item["reduce_span"] = e["reduce_done"][i] - e["reduce_block"][i * blocks]
            else:
                scan = scans[h][i]
                check_scan(scan, blocks, rows, p)
                end = scan["arrival"]["first"]
                dot_start = scan["dot"]["first"] if blocks > 0 else scan["admit"]["first"]
                item.update(
                    start=e["submit"][i],
                    scan_events=scan,
                    score_select=end - dot_start + 1,
                    publication=end,
                    join_lag=e["published"][i] - end,
                    publish_control=e["export"][i] - e["published"][i],
                )
                require(item["join_lag"] >= 0, "joined before publication")
            if full:
                if i == 0:
                    require(len(e["attention"]) == len(e["attention_done"]) == t, "missing attention")
                    require(len(e["row_start"]) == len(e["output"]) == t * rows, "bad attention row count")
                    for k in ("qk", "softmax", "pv", "combine"):
                        require(len(e[k]) == t * rows * k_sel, f"bad {k} marker count")
                start, done = e["attention"][i], e["attention_done"][i]
                item.update(
                    attention_start=start,
                    attention_done=done,
                    attention=done - start,
                    export_control=start - item["export"],
                    translation=0,
                    qk=0,
                    softmax=0,
                    pv=0,
                    combine=0,
                    output=0,
                )
                for r in range(rows):
                    row_idx = i * rows + r
                    rs_t = e["row_start"][row_idx]
                    qk0 = e["qk"][row_idx * k_sel]
                    if r == 0:
                        require(start < rs_t, "out-of-order row_start")
                        item["translation"] += rs_t - start
                    require(rs_t < qk0, "out-of-order qk")
                    item["translation"] += qk0 - rs_t
                    for ks in range(k_sel):
                        k_idx = row_idx * k_sel + ks
                        markers = [e[k][k_idx] for k in ("qk", "softmax", "pv", "combine")]
                        markers.append(e["qk"][k_idx + 1] if ks + 1 < k_sel else e["output"][row_idx])
                        for phase, a_t, z_t in zip(("qk", "softmax", "pv", "combine"), markers, markers[1:]):
                            require(a_t < z_t, f"out-of-order {phase} markers")
                            item[phase] += z_t - a_t
                    out_t = e["output"][row_idx]
                    row_end = e["row_start"][row_idx + 1] if r + 1 < rows else done
                    require(out_t < row_end, "out-of-order output marker")
                    item["output"] += row_end - out_t
                require(item["translation"] + sum(item[k] for k in PHASES) == done - start,
                        "attention partition")
                if i:
                    prev = detail[-1]
                    item["gap"] = start - prev["attention_start"]
                    item["exposed_after_attention"] = start - prev["attention_done"]
                    if not native:
                        item["scan_attention_intersection"] = max(
                            0,
                            min(prev["attention_done"], end + 1)
                            - max(prev["attention_start"], scan["admit"]["first"]),
                        )
                        if meta["serial"]:
                            require(not item["scan_attention_intersection"],
                                    "overlap in serialized control")
            detail.append(item)
        if full and blocks > 0:
            data["fill"] = detail[0]["attention_start"] - data["first_dot"]
            data["drain"] = data["last_store"] + 1 - detail[-1]["attention_start"]
            data["sparse"] = data["last_store"] + 1 - data["first_dot"]
            require(data["fill"] + sum(r["gap"] for r in detail[1:]) + data["drain"] == data["sparse"],
                    "sparse partition")

    total.update(
        harts=[harts[h] for h in range(active)],
        first=min(harts[h]["first_dot"] for h in range(active)) if blocks > 0 else 0,
    )
    if full:
        total["last"] = max(harts[h]["last_store"] for h in range(active))
        if blocks > 0:
            total["sparse"] = total["last"] + 1 - total["first"]
            require(0 < total["sparse"] <= total["launch"], "bad sparse interval")
    return {"name": path.name, "meta": meta, **total}


def project(run, target=8):
    """Project sparse active window from a 2-wave-per-hart anchor run to target total jobs."""
    meta = run["meta"]
    n, blocks, rows = meta["cores"], meta["blocks"], meta["rows"]
    jobs = meta.get("jobs", n)
    require(not meta["index_only"] and blocks > 0, "projection requires full run with blocks > 0")
    require(jobs == 2 * n, f"anchor requires 2 jobs per core (got jobs={jobs}, cores={n})")
    require(target >= 2 * n and target % n == 0, "projection target must be a multiple >= 2*cores")
    endpoints = []
    count = target // n
    for data in run["harts"]:
        a, b = data["rows"]
        fill, step, drain = data["fill"], b["gap"], data["drain"]
        ticks = data["first_dot"] - run["first"] + fill + (count - 1) * step + drain
        adjustment = 0
        if meta["mode"] == "idx" and not meta["serial"]:
            extra = a["publish_control"] - b["publish_control"]
            require(extra >= 0, "unexpected submission cost")
            adjustment += (count - 2) * extra
        endpoints.append(round(ticks + adjustment))
    if target == jobs:
        require(max(endpoints) == run["sparse"], "anchor reconstruction mismatch")
    return max(endpoints)


def shape(meta):
    return (meta["cores"], meta["blocks"], meta["rows"], meta.get("jobs", meta["cores"]),
            bool(meta.get("distinct_kv", False)), meta.get("k_sel", 4),
            meta["index_only"], meta["ties"])


def arm(meta):
    if meta["enable_idx"]:
        require(meta["mode"] == "native", "Idle-IDX requires a native image")
        return "idle"
    if meta["mode"] == "native":
        require(not meta["serial"], "--serial requires an IDX image")
        return "B"
    require(meta["mode"] == "idx", "unknown replay mode")
    return "S" if meta["serial"] else "X"


def verified_build(meta):
    if "build_records" not in meta:
        return False
    sim = meta["build_records"]["simulator"]
    host = meta["build_records"]["fixture"]
    cfg = f"c{meta['cores']}i{int(meta['mode'] == 'idx' or meta['enable_idx'])}"
    dot_p, l2_bytes = (2, 131072) if meta["cores"] == 2 else (4, 262144)
    require(sim["config"] == meta["config"] == cfg and sim["executable"] == meta["executable"]
            and (sim["dot_p"], sim["l2_bytes"]) == (dot_p, l2_bytes), "incorrect simulator identity")
    require(host["executable"] == meta["fixture"], "incorrect fixture identity")
    require(meta["ctas_per_core"] == 1, "expected one persistent CTA per core")
    for record in (sim, host):
        for path, digest in record["common"]["inputs"].items():
            name = Path(path).name
            if name in meta["sources"]:
                require(meta["sources"][name] == digest, f"build mismatch {path}")
    return True


def matched(runs, *, same_input=True):
    """Validate identities that must agree across a pair (or B/S/X triple)."""
    base = runs[0]
    verified = verified_build(base["meta"])
    by_config = {}
    for run in runs:
        m = run["meta"]
        require(verified_build(m) == verified, "mixed verified and historical builds")
        if same_input:
            require(m["hashes"]["input.bin"] == base["meta"]["hashes"]["input.bin"],
                    "unmatched input images")
        require(m["sources"] == base["meta"]["sources"], "mixed source revisions")
        require(m["fixture"] == base["meta"]["fixture"], "mixed host oracles")
        require(run["consumer_sha256"] == base["consumer_sha256"], "different consumer images")
        cfg = (m["cores"], m["mode"] == "idx" or m["enable_idx"])
        require(by_config.setdefault(cfg, m["executable"]) == m["executable"],
                "different simulators for one configuration")
        if verified:
            rec, ref = m["build_records"], base["meta"]["build_records"]
            require(rec["simulator"]["common"] == ref["simulator"]["common"] and
                    rec["fixture"] == ref["fixture"] and m["host"] == base["meta"]["host"],
                    "mixed build inputs or replay hosts")
    return "verified" if verified else "unverified (historical)"


def compare(runs):
    groups = defaultdict(dict)
    for run in runs:
        m = run["meta"]
        tag = arm(m)
        if tag == "idle":
            continue
        key = shape(m)
        require(tag not in groups[key], f"duplicate arm {key} {tag}")
        groups[key][tag] = run

    report = []
    for (n, blocks, rows, jobs, distinct_kv, k_sel, index_only, ties), arms in sorted(groups.items()):
        if not {"B", "X"}.issubset(arms):
            continue
        status = matched(list(arms.values()))
        metrics = ("launch",) if index_only or blocks == 0 else ("launch", "sparse")
        for metric in metrics:
            times = {a: r[metric] for a, r in arms.items()}
            item = dict(
                cores=n, blocks=blocks, rows=rows, jobs=jobs, distinct_kv=distinct_kv,
                k_sel=k_sel, index_only=index_only, ties=ties, metric=metric,
                build_provenance=status, anchors={a: r["name"] for a, r in arms.items()}, **times,
            )
            item["B/X"] = times["B"] / times["X"]
            if "S" in times:
                item["B/S"] = times["B"] / times["S"]
                item["S/X"] = times["S"] / times["X"]
            report.append(item)
    return report


def idle_controls(runs):
    bases = {shape(r["meta"]): r for r in runs if arm(r["meta"]) == "B"}
    controls = []
    for idle in runs:
        if arm(idle["meta"]) != "idle":
            continue
        key = shape(idle["meta"])
        require(key in bases, f"missing native match for Idle-IDX {idle['name']}")
        base = bases[key]
        status = matched([base, idle])
        require(base["meta"]["hashes"]["code.bin"] == idle["meta"]["hashes"]["code.bin"],
                "different native images in Idle-IDX control")
        require(base["launch"] == idle["launch"] and base["first"] == idle["first"],
                f"non-zero Idle-IDX delta between {base['name']} and {idle['name']}")
        controls.append(dict(native=base["name"], idle=idle["name"], launch=idle["launch"],
                             first=idle["first"], build_provenance=status))
    return controls


def analyze(root):
    runs = [summarize(path.parent) for path in sorted(root.glob("*/run.json"))]
    require(runs, "no measured runs")
    verified = {verified_build(r["meta"]) for r in runs}
    require(len(verified) == 1, "mixed verified and historical runs")
    status = "verified" if True in verified else "unverified (historical)"
    inventory = root / "build.json"
    if inventory.exists():
        build = json.loads(inventory.read_text())
        for run in runs:
            m = run["meta"]
            cfg = m["config"]
            if build.get("version") == 2:
                require(verified == {True} and m["build_records"] ==
                        {"fixture": build["fixture"], "simulator": build["simulators"][cfg]},
                        "run differs from matrix build records")
            else:
                require(verified == {False}, "historical inventory for verified run")
                require(m["executable"] == build["executables"][cfg], "simulator changed")
                require(m["fixture"] == build["fixture"], "host oracle changed")
                for path, digest in build["inputs"].items():
                    if Path(path).name in m["sources"]:
                        require(m["sources"][Path(path).name] == digest, f"build mismatch {path}")

    table = compare(runs)

    # Holdout: 1-core Q=2 -> Q=3 projection across native, serial IDX, overlapped IDX.
    holdout_groups = defaultdict(dict)
    for run in runs:
        m = run["meta"]
        jobs = m.get("jobs", m["cores"])
        if (m["cores"] != 1 or jobs not in (2, 3) or m["blocks"] != 128 or m["rows"] != 8
                or m["index_only"] or m["ties"] or m["enable_idx"]
                or bool(m.get("distinct_kv", False))
                or (m["mode"] == "native" and m["serial"])):
            continue
        arm = "native" if m["mode"] == "native" else "serial" if m["serial"] else "idx"
        key = m["blocks"], m["rows"], m.get("k_sel", 4), arm
        require(jobs not in holdout_groups[key], f"duplicate holdout {key} jobs={jobs}")
        holdout_groups[key][jobs] = run

    holdout = []
    for (blocks, rows, k_sel, arm), pair in sorted(holdout_groups.items()):
        anchor, observed = pair.get(2), pair.get(3)
        if anchor and observed:
            matched([anchor, observed], same_input=False)
            predicted = project(anchor, target=3)
            holdout.append(dict(
                blocks=blocks,
                rows=rows,
                k_sel=k_sel,
                arm=arm,
                build_provenance=status,
                predicted=predicted,
                observed=observed["sparse"],
                relative_error=predicted / observed["sparse"] - 1,
            ))

    return dict(runs=runs, comparisons=table, idle_controls=idle_controls(runs), holdout=holdout,
                build_inventory=inventory.exists(), build_provenance=status)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="parent directory containing completed replay directories")
    p.add_argument("--json", action="store_true")
    args = p.parse_args()
    report = analyze(args.root)
    if args.json:
        print(json.dumps(report, indent=2))
        return
    print("Build provenance:", report["build_provenance"])
    for r in report["runs"]:
        m = r["meta"]
        kv = "distinct" if m.get("distinct_kv") else "shared"
        print(r["name"], f"c{m['cores']}j{m.get('jobs', m['cores'])}b{m['blocks']}r{m['rows']}",
              kv, "launch", r["launch"], "sparse", r.get("sparse", "-"))
    for row in report["idle_controls"]:
        print("Idle-IDX", row)
    for row in report["holdout"]:
        print("holdout", row)
    for row in report["comparisons"]:
        kv = "distinct" if row["distinct_kv"] else "shared"
        print("index-only" if row["index_only"] else "full", "ties" if row["ties"] else "dense",
              row["metric"], f"c{row['cores']}j{row['jobs']}b{row['blocks']}r{row['rows']}", kv,
              *(f"{k}={v:.6g}" for k, v in row.items() if "/" in k))


if __name__ == "__main__":
    main()
