"""Join raw prepared-operator measurements. Keep NCU separate from normal timing."""
from collections import defaultdict
import csv
import gzip
import json
from statistics import median, mean

SETUPS = ("warm_pair", "cold_pair", "warm_common")
STARTS = ("joint", "plus", "minus")
MODES = ("I", "A", "IA", "AI", *STARTS, "mathI", "mathA", "empty")
LINKS = dict(lr="lts__t_sectors_op_read.sum", lw="lts__t_sectors_op_write.sum",
             dr="dram__bytes_op_read.sum", dw="dram__bytes_op_write.sum")


def check(cond, why):
    if not cond:
        raise ValueError(why)


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def load(path):
    return json.loads(path.read_text())


def activity(root):
    """Intersection with the union of graph operations on the consumer stream, in us."""
    for line in (root / "activity.jsonl").read_text().splitlines():
        item = json.loads(line)
        groups = []
        for x in sorted(item.get("kernels", []), key=lambda t: t["begin"]):
            if x["name"].startswith("condition("):
                groups.append([x])
            elif groups:
                groups[-1].append(x)
        modes = item.get("modes", [])
        if len(groups) != 5 or len(modes) != 5:
            yield dict(key=item["key"], mode="unavailable", ops=0, scan_us="", main_us="", joint_us="")
            continue
        for m, group in zip(modes, groups, strict=True):
            s = [x for x in group if x["name"].startswith("scan(")]
            check(len(s) == 1, "scan kernel count")
            i = s[0]
            # Gate and flush share the scanner stream. Discard the preconditioning replay,
            # delay kernels and the trace DtoH after synchronization.
            graph = [x for x in group if x["stream"] != i["stream"]
                     and not x["name"].startswith(("delay(", "Memcpy DtoH"))]
            check(graph and len({x["stream"] for x in graph}) == 1, str(graph))
            # CUPTI can report overlapping tails for adjacent same-stream activities.
            # Use the union even for sub-microsecond timestamp inversions.
            intervals = []
            for x in graph:
                if intervals and x["begin"] <= intervals[-1][1]:
                    intervals[-1][1] = max(intervals[-1][1], x["end"])
                else:
                    intervals.append([x["begin"],x["end"]])
            ov = sum(max(0, min(i["end"], hi)-max(i["begin"], lo)) for lo,hi in intervals)
            check(m != "IA" or ov == 0, "serial kernel overlap")
            yield dict(key=item["key"], mode=m, ops=len(graph), scan_us=i["end"]-i["begin"],
                       main_us=sum(hi-lo for lo,hi in intervals), joint_us=ov)


def captures(root):
    with gzip.open(root/"counters.csv.gz", "rt") as f:
        r = csv.DictReader(s for s in f if s.startswith('"'))
        units = next(r)
        check(all(units[k] == ("sector" if x.startswith("l") else "byte")
                  for x, k in LINKS.items()), "counter units")
        for j, row in enumerate(r):
            check(row["Kernel Name"] == "range" and int(row["ID"]) == j, "NCU range index")
            yield {x: int(row[k])*(32 if x.startswith("l") else 1) for x, k in LINKS.items()}


def group(root, phase, tags, digests):
    r = read(root/(phase+".csv"))
    profile = phase == "counter"
    if profile:
        for row, traffic in zip(r, captures(root), strict=True):
            row.update(traffic)
    observed = defaultdict(list)
    for j, t in enumerate(r):
        check(int(t["order"]) == j, "range order")
        if int(t["rep"]) < 0:
            continue
        k, g, m = [t[s] for s in ("key", "setup", "mode")]
        if t["i_digest"]:
            tag = k, g == "warm_common"
            check(digests.setdefault(tag, t["i_digest"]) == t["i_digest"], "cross-run scanner digest")
        vals = {x: float(y) for x, y in t.items() if x not in ("key", "setup", "mode", "sm_ids", "i_digest")}
        vals.update(sm_count=len(set(t["sm_ids"].split())), i=vals["i1"]-vals["i0"],
                    a=vals["a1"]-vals["a0"], offset=vals["a0"]-vals["i0"])
        vals["i_wait"] = vals["i"]-vals["i_cta_ns"]
        if m in ("AI", "IA"):
            check(vals["overlap_ns"] == 0, "serial overlap")
        observed[k, g, m].append(vals)
    check(set(observed) == {(k,g,m) for k in tags for g in SETUPS for m in MODES}, "coverage")
    for key, rows in observed.items():
        check(sorted(t["rep"] for t in rows) == list(range(2 if profile else 21)), str(key))
        check(len({t["lag"] for t in rows}) == 1, "lag drift")
    return observed


def summarize(records):
    result = {}
    for key, rows in sorted(records.items()):
        t = dict(zip(("key", "setup", "mode"), key, strict=True))
        for field in ("i", "a", "elapsed", "lag", "offset", "sm_count", "overlap_ns", "i_cta_ns",
                      "i_q_ns", "i_launch_span", "i_wait", "k_window_ns", "k_median_ns"):
            t[field] = median(r[field] for r in rows)
        t["intersections"] = sum(r["overlap_ns"] > 0 for r in rows)
        for field in ("i", "a", "elapsed"):
            t[field+"_mad_pct"] = median(abs(r[field]/t[field]-1)*100 for r in rows) if t[field] else 0
        if "dr" in rows[0]:
            for field in LINKS:
                t[field] = mean(r[field] for r in rows)
                for r in rows:
                    t[field+str(int(r["rep"]))] = r[field]
            t["l2"] = t["lr"] + t["lw"]
            t["dram"] = t["dr"] + t["dw"]
        result[key] = t
    return result


def differences(counts, timing):
    for (k,g,m), r in counts.items():
        if m not in STARTS:
            continue
        for order in ("IA","AI"):
            t = dict(key=k, setup=g, mode=m, order=order, primary=int(order == ("AI" if m=="minus" else "IA")))
            solo_i, solo_a, serial = (counts[k,g,x] for x in ("I","A",order))
            ref = timing[k,g,m]
            for field in (*LINKS, "l2", "dram"):
                total = solo_i[field]+solo_a[field]
                for name, val in (("history",serial[field]-total), ("overlap",r[field]-serial[field]),
                                  ("excess",r[field]-total)):
                    t[field+"_"+name] = val
                    t[field+"_"+name+"_pct"] = 100*val/total if total else ""
                t[field+"_sum"] = total
            for j in "01":
                f = "dr"+j
                t["dr_overlap_pct"+j] = 100*(r[f]-serial[f])/(solo_i[f]+solo_a[f])
            for field in ("overlap_ns", "i", "a", "elapsed", "offset", "i_cta_ns", "sm_count", "intersections"):
                t[field] = ref[field]
                t["ncu_"+field] = r[field]
            t["ncu_span_change_pct"] = 100*(r["elapsed"]/ref["elapsed"]-1)
            t["ncu_overlap_change_pp"] = 100*(r["overlap_ns"]/min(r["i"],r["a"])
                                               -ref["overlap_ns"]/min(ref["i"],ref["a"]))
            t["main_residual"] = solo_a["lr"] - solo_a["dr"]
            yield t
