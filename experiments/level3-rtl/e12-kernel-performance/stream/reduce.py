"""Validate and reduce continuous E12 replays. No estimates or stitched runs."""
from collections import defaultdict
from hashlib import sha256
import argparse
import csv
import gzip
import json
from pathlib import Path
from statistics import mean
from string import ascii_uppercase
import sys
import tarfile

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from report import AXI, HART, JOIN, STATES, V2, fields, hashes, require
from ddr import inspect

HEADS = dict(csa=64, glm=64, ernie=64, kimi=96, mistral=64, dots3=128, axk2=64)
RATE = 300_000_000


def parse(log, names, mode):
    markers = defaultdict(lambda: defaultdict(list))
    stages, total, service = {}, None, []
    with log.open() as stream:
        for line in stream:
            kind, label, *data = line.split()
            if kind == "SERVICE":
                service.append([label, *data])
            elif kind == "TOTAL":
                require(label == mode and total is None, "extra or mismatched total")
                total, wall = int(data[0]), float(data[1])
            elif kind == "PC":
                if data[2] == "submit":
                    require(int(data[-2]) == (2 if label.startswith("mixed") else 0),
                            label+" wrong submit warp")
                    markers[label, int(data[0])]["submit"].append(int(data[1]))
                elif data[-2] == "0":
                    markers[label, int(data[0])][data[2]].append(int(data[1]))
            elif kind == "JOIN":
                require(label not in stages, "duplicate join")
                stages[label] = dict(join=fields(JOIN, data), cores=[{}, {}])
            elif kind == "AXI":
                stages[label]["axi"] = fields(AXI, data)
            elif kind in ("HART", "STATE", "V2"):
                core = stages[label]["cores"][int(data[0])]
                core[kind] = fields(dict(HART=HART, STATE=STATES, V2=V2)[kind], data[1:])
            elif kind == "BANK":
                if data[1] == "4":
                    stages[label]["cores"][int(data[0])]["d"] = sum(map(int, data[2:]))
            elif kind == "ACTIVITY":
                continue
            else:
                raise ValueError(line)
    require(service == [[mode, "core_thirds_ps=10000", "slot_thirds_ps=15000",
                         "deadline_ticks=80000000"]], "wrong service")
    require(list(stages) == names and total and wall > 0, "incomplete stream")
    return stages, markers, total, wall


def expected_main(profile, heads):
    # Counts per hart, including masked Main tiles. Two rows, eight heads per batch.
    # Per M8 tile, count K16 beats, K32 beats, MMA accepts, commits and
    # the exact operation mix of the vector unit (mulmax, pack, update).
    batches = heads // 8
    if profile == "csa":
        tiles = 20*batches
        per_tile = (128*64+8*128, 28*128, 164, 9, 7, 8, 8)
    elif profile in ("kimi", "ernie", "dots3"):
        tiles = 2*batches*(68 if profile == "ernie" else 64)
        per_tile = (72*64+32*128, 0, 104, 2, 0, 1, 0)
    else:
        tiles = 2*batches*(34 if profile == "glm" else 32)
        k16 = 128 if profile == "glm" else 144
        per_tile = (k16*64, 32*128, k16+32, 9, 0, 8, 8)
    return tuple(tiles*v for v in per_tile)


def counters(stage, name, profile, length, heads, indexing, main, resident):
    j, axi = stage["join"], stage["axi"]
    require(j["preload_bytes"] == 32768 and j["start"] < j["done"] < j["status_end"], name)
    native = name.startswith("native")
    fold = indexing and not native
    h = 32 if profile in ("glm", "kimi", "mistral") else 64
    k = 512 if profile in ("glm", "csa") else 2048
    def keys(r):
        visible = length-3+r
        return visible//4 if k == 512 else visible-128*(profile == "ernie")
    padded = (keys(3)+63)//64*64
    k16, k32, accepted, commits, *vec = expected_main(profile, heads if main else 0)
    out = defaultdict(int)
    for c, core in enumerate(stage["cores"]):
        u, v, s = core["HART"], core["V2"], core["STATE"]
        require(u["instructions"] == s["issue"] == sum(v[f"warp{i}"] for i in range(8)), "issue")
        require(v["accepted"] == u["mma_accept"], "MMA acceptance")
        require(v["vec_done"] == v["mulmax"]+v["pack"]+v["update"], "vector retirement")
        for kind in ("k16", "k32", "k64"):
            require(v[kind] == v[kind+"_return"], kind+" drain")
        beats = v["k16"]+v["k32"]
        require(v["k64"] == 2*padded*h*native, "Native padded score beats")
        require((v["k16"],v["k32"]) == (k16,k32), "incorrect Main head or tile count")
        require([v[k] for k in ("mulmax", "pack", "update")] == vec, "vector operation mix")
        require(v["accepted"] == accepted+v["k64"]//64 and
                v["commit"] == commits+native*2*(padded//64), "MMA command counts")
        require(v["pop"] == v["end_slice"] == v["slice_return"] and
                v["pop"]*16 == beats+v["k64"] and v["pop"]*8 == v["d_ack"] == core["d"],
                "dot/slice conservation")
        groups = (keys(2*c+1)+15)//16*fold
        require(u["fold_issue"] == 32*groups*h and
                u["fold_live"] == sum(keys(2*c+i)*h for i in range(2))*fold, "Folded work")
        require(u["idx_start"] == int(fold) and
                u["fold_retire"] == j[f"fold{c}"] == (k//8)*fold, "writer ACKs")
        require(u["groups"] == groups and
                u["service"] == u["groups"]*(2104 if h == 64 else 1080), "group timing")
        if fold:
            require(u["fold_last"]+1-u["fold_start"] == u["fold_busy"], "busy interval")
        else:
            require(u["fold_busy"] == 0, "unexpected active Indexer")
        concurrent = axi["concurrent"+str(c)]
        require(0 <= concurrent <= u["main_while_fold_busy"] <= beats and
                concurrent <= u["fold_live"] and u["main_while_fold_busy"] <= u["fold_busy"]*fold,
                "overlap")
        for key in ("fold_busy", "fold_issue", "fold_live", "fold_merge", "fold_wait",
                    "instructions", "main_while_fold_busy", "tma_wait", "l1r_wait", "idx_wait"):
            out[key] += u[key]
        for key in ("k16", "k32", "k64", "executing", "vec_busy", "smem_mask_bytes",
                    "tmem_mask_bytes", "accepted", "commit", "no_credit", "a_unavailable",
                    "b_unavailable", "c_unavailable"):
            out[key] += v[key]
        for key, value in s.items():
            out["state_"+key] += value
        out["live_overlap"] += concurrent
    for key in ("preload_bytes", "read_bytes", "write_bytes", "ar_denied", "aw_denied",
                "w_denied", "l2_hit", "l2_alloc", "l2_join", "l2_read_full"):
        out[key] = j[key]
    out["strobe_bytes"] = axi["strobe_bytes"]
    out["elapsed"] = j["status_end"] - j["start"]
    output_bytes = main*4*heads*(1024+4*(profile == "csa"))
    scratch_bytes = native*(not resident)*16*padded
    list_bytes = 16*k*(fold or not heads)
    require(axi["strobe_bytes"] == output_bytes+scratch_bytes+list_bytes, "DDR publication")
    return dict(out)


def windows(markers, stage, label, main, native, scan):
    times = []
    j = stage["join"]
    spans = {sum(core["STATE"].values()) for core in stage["cores"]}
    require(len(spans) == 1, "core run lengths")
    first = j["done"]-spans.pop()
    require(j["start"] < first < j["done"], "execution window")
    for c, core in enumerate(stage["cores"]):
        m = markers[label, c]
        require(all(first <= t < j["done"] for group in m.values() for t in group),
                label+" PC outside execution")
        require(bool(m["submit"]) == scan and
                (not scan or m["submit"][-1] < core["HART"]["fold_start"] <=
                 core["HART"]["fold_last"] < j["done"]), label+" submit and join")
        x, sel, ready = m["csa_native"], m["csa_selected"], m["csa_scores_ready"]
        enter, done, row = m["csa_attention"], m["csa_attention_done"], m["csa_row_done"]
        require(len(enter) == len(done) == len(row) == 2*main, label+" Main markers")
        require(len(sel) == 2*native and len(x) == len(ready) and
                (len(x) in (1, 2) if native else not x), label+" Native markers")
        sources = sel if native else m["csa_reload"]
        if len(x) == 1:  # One R-B producer and two selectors before either Main.
            sel = sel[-1:]
            sources = sel + m["csa_handoff"]
        if not main:
            sources = []
        require(len(sources) == len(enter) and all(a < b for a,b in zip(sources,enter)),
                label+" list transfers")
        duration = lambda a, b: sum(y-x for x, y in zip(a, b))
        require(all(a < b < d for a,b,d in zip(enter,done,row)) and
                all(a < b < d for a,b,d in zip(x,ready,sel)), "noncausal markers")
        if main:
            require(row[0] < sources[1] < enter[1] and
                    (len(x) != 2 or row[0] < x[1]), label+" prematurity")
        times.append(dict(score=duration(x,ready), select=duration(ready,sel),
                          index=duration(x,sel), main=duration(enter,done),
                          transfer=duration(sources,enter),
                          last_main=max(done,default=0), last_selected=max(sel,default=0)))
    critical = max(range(2), key=lambda c: (times[c]["last_main"],times[c]["last_selected"]))
    w = times[critical].copy()
    w["critical_hart"] = critical
    w["execute_start"] = first
    if scan:
        start = min(c["HART"]["fold_start"] for c in stage["cores"])
        end = max(c["HART"]["fold_last"] for c in stage["cores"])+1
        require(stage["join"]["start"] < start < end <= stage["join"]["done"], label+" scan")
        w.update(index=end-start, first_busy=start, end_busy=end)
    return w


def rollup(stages):
    def total(k):
        return sum(s["counters"][k] for s in stages)
    elapsed = total("elapsed")
    capacity = 2*elapsed
    main = total("k16")+total("k32")
    traffic = sum(total(k) for k in ("preload_bytes","read_bytes","write_bytes"))
    return dict(ticks=elapsed, main_beat_util=main/capacity, native_index_util=total("k64")/capacity,
                tc_issue_util=(main+total("k64"))/capacity, fold_live_util=total("fold_live")/capacity,
                tc_executing=total("executing")/capacity, fold_padded_util=total("fold_issue")/capacity,
                fold_busy_util=total("fold_busy")/capacity, simt_issue_util=total("instructions")/capacity,
                vector_busy_util=total("vec_busy")/capacity, warp_wait_fraction=total("state_warp_waiting")/capacity,
                live_overlap_per_main=total("live_overlap")/main if main else None,
                busy_overlap_per_main=total("main_while_fold_busy")/main if main else None,
                live_overlap_per_fold=total("live_overlap")/total("fold_live") if total("fold_live") else None,
                bus_bytes=traffic, bus_GB_s=traffic*RATE/elapsed/1e9,
                l2_miss_alloc=total("l2_alloc"), l2_hits=total("l2_hit"), l2_join=total("l2_join"),
                fold_merge=total("fold_merge"), fold_wait=total("fold_wait"))


def arm(ev, mode, index, profile, length, n, heads):
    native = mode == "native"
    manifest = hashes(ev/(mode+".sha256"))
    resident = "scores0.bin" in manifest
    require(resident == ("scores1.bin" in manifest), "incomplete local scores")
    labels = list(ascii_uppercase[:n])
    names = ([("native" if native else "scan")+q for q in labels] if native or index else
             ["scanA"]+["mixed"+q for q in labels[:-1]]+["attend"+labels[-1]])
    serial = mode == "serial"
    if serial:
        names = [kind+q for q in labels for kind in ("scan", "attend")]
    stages, marks, ticks, seconds = parse(ev/(mode+".log"), names, mode)
    require("PASS" in (ev/(mode+".check")).read_text(), mode+" oracle")
    end, events = 26, []
    for label, stage in stages.items():
        j = stage["join"]
        main = not (index or label.startswith("scan"))
        scanning = not native and not label.startswith("attend")
        require(end == j["start"], "noncontiguous clock")
        end = j["status_end"]
        w = windows(marks,stage,label,main,native,scanning)
        cnt = counters(stage,label,profile,length,heads,scanning or native,main,resident)
        if native:
            for c in range(2):
                require((f"raw{c}.bin" in manifest) == (len(marks[label,c]["csa_native"]) == 1),
                        "R-B score traces")
        events.append(dict(label=label, start=j["start"], done=j["done"], status=end,
                           counters=cnt, windows=w))
    require(end == ticks, "truncated drain")
    idx = events[::2] if serial else events[:n]
    completed = events[1::2] if serial else events[-n:]
    cuts = [s["status"] for s in completed]
    latency = [c["status"]-i["start"] for c,i in zip(completed,idx)]
    result = dict(ticks=ticks, wall_s=seconds, complete_ticks=cuts,
                  scan_only_end=events[0]["status"] if not (native or index) else None,
                  transfer_ticks=mean(x["windows"]["transfer"] for x in completed) if heads else None,
                  latency_ticks=latency, mean_latency_ticks=mean(latency),
                  index_ticks=mean(x["windows"]["index"] for x in idx),
                  main_ticks=mean(x["windows"]["main"] for x in completed) if heads else None,
                  launches=events, launch_stats=rollup(events))
    if n >= 2:
        result.update(fill=cuts[0], interior=cuts[-2]-cuts[0], drain=ticks-cuts[-2])
    if n >= 3:
        spans = [b-a for a,b in zip(cuts,cuts[1:-1])]
        require(sum(spans) == result["interior"], "interior partition")
        stats = rollup(events[2:-2] if serial else completed[1:-1])
        require(stats["ticks"] == result["interior"], "interior accounting")
        count = len(spans)
        prefix = sorted({1, count//2, count} | {2**i for i in range(count.bit_length())})
        rates = {k:k*RATE/sum(spans[:k]) for k in prefix if k}
        result.update(interior_stats=stats, intervals=spans, rate_by_count=rates,
                      interval_min_ticks=min(spans), interval_max_ticks=max(spans),
                      interior_index_ticks=mean(x["windows"]["index"] for x in (idx[1:-1] if serial else completed[1:-1])),
                      interior_main_ticks=mean(x["windows"]["main"] for x in completed[1:-1]) if heads else None,
                      interior_transfer_ticks=mean(x["windows"]["transfer"] for x in completed[1:-1]) if heads else None,
                      interior_latency_ticks=mean(latency[1:-1]),
                      requests_per_s=rates[count], interval_mean_ticks=mean(spans),
                      completed_rows_per_s=4*rates[count] if heads==HEADS[profile] else None,
                      half_to_final_drift=abs(rates[count]/rates[count//2]-1) if count>=2 else None)
    return result


def reference(inputs, raw, family):
    """Check captured hashes against independent streams saved before either replay."""
    for c in range(2):
        if family == "csa":
            for key in ("main", "masses"):
                require(inputs[f"./{key}_expected{c}.bin"] == raw[0][f"{key}{c}.bin"], key)
        elif family in ("fp8","token"):
            for arm, prefix in enumerate(["native-", "folded-"]):
                for key in ("dots", "copies", "main", "masses", "loads", "maploads",
                            "ranks" if arm else "ids"):
                    file = f"{key}{c}.bin"
                    expected = prefix+file if key in ("dots","copies") else file
                    require(inputs["./expected/"+expected] == raw[arm][file], "reference "+file)
            if family == "fp8" and "scores0.bin" in raw[0]:
                require(inputs[f"./expected/scores{c}.bin"] == raw[0][f"scores{c}.bin"], "SMEM scores")
    if family in ("fp8","token") and "scores0.bin" in raw[0]:
        require(inputs["./expected/attention.bin"] == raw[0]["output.bin"], "Native reference DDR")


def analyze(ev, archives=None):
    lines = (ev/"commands.log").read_text().splitlines()
    require(lines[-1] == "VERIFIED_PAIR" and len(lines[0].split()) == 6, "unverified pair")
    _, family, profile, length, n, heads = lines[0].split()
    length, n, heads = map(int, (length,n,heads))
    index = family == "index"
    require(index == (heads == 0) and 0 <= heads <= HEADS[profile] and heads%8 == 0, "wrong scope")
    inputs = hashes(ev/"inputs.sha256")
    require(sha256((ev/"layout.h").read_bytes()).hexdigest() == inputs["./layout.h"],"layout")
    images = json.loads((ev/"images.json").read_text())
    require(bool(images["main"]) == bool(heads), "Main scope")
    triplet = (ev/"serial.log").is_file()
    if triplet:
        require(family == "csa" and heads and n >= 1, "invalid serial control")
    with tarfile.open(ev/"programs.tgz") as tar:
        labels = ascii_uppercase[:n]
        expected = {"native"+c for c in labels} | (
            {"scan"+c for c in labels} if index else
            {"scanA","attend"+labels[-1]} | {"mixed"+c for c in labels[:-1]})
        if triplet:
            expected.update(kind+c for c in labels for kind in ("scan", "attend"))
        require(set(images["images"]) == expected, "launch image manifest")
        for name, record in images["images"].items():
            code = tar.extractfile(name+"/code.bin").read()
            symbols = tar.extractfile(name+"/kernel.nm").read()
            require(sha256(symbols).hexdigest() == inputs["./"+name+"/kernel.nm"],"symbols")
            require(sha256(code).hexdigest() == record["sha256"] == inputs["./"+name+"/code.bin"],
                    "image mismatch")
            if heads and not name.startswith("scan"):
                require(inputs["./"+name+"/main.bin"] == images["main"], "Main mismatch")
    a,b = [arm(ev,mode,index,profile,length,n,heads) for mode in ("native","mixed")]
    for key in ("k16","k32"):
        require([s["counters"][key] for s in a["launches"]] ==
                [s["counters"][key] for s in b["launches"][-n:]], "unequal Main work")
    raw = [hashes(ev/(mode+".sha256")) for mode in ("native","mixed")]
    reference(inputs, raw, family)
    for name in ("main","masses","loads","maploads"):
        for c in range(2):
            file = f"{name}{c}.bin"
            require(raw[0][file] == raw[1][file], file+" mismatch")
    extra = {}
    if triplet:
        serial = arm(ev, "serial", False, profile, length, n, heads)
        for key in ("k16", "k32"):
            require([s["counters"][key] for s in a["launches"]] ==
                    [s["counters"][key] for s in serial["launches"][1::2]], "unequal serial Main work")
        require(hashes(ev/"serial.sha256") == raw[1], "serial/async payload mismatch")
        extra = dict(serial=serial, hardware_speedup=a["ticks"]/serial["ticks"],
                     scheduling_speedup=serial["ticks"]/b["ticks"])
    if index and "scores0.bin" in raw[0]:
        require(raw[0]["output.bin"] == raw[1]["output.bin"], "DDR list mismatch")
    scope = "index" if index else "full" if heads == HEADS[profile] else "partial"
    baseline = "R-B" if "raw0.bin" in raw[0] else "U" if "scores0.bin" in raw[0] else "DDR"
    requests = None
    if archives:
        job = next(p.name[len("ob4-stream-"):] for p in ev.parents if p.name.startswith("ob4-stream-"))
        name = "pilot" if ev.name == "evidence" else ev.name
        with gzip.open(archives/job/(name+".gz"), "rb") as f:
            meta = inspect(f)
        requests = meta["request_sha256"]
        require(len(set(requests)) == n and meta["input"] == inputs["./input.bin"] and
                meta["outputs"] == [r["output.bin"] for r in raw], "DDR receipt")
    return dict(profile=profile, length=length, n=n, heads=heads, scope=scope, baseline=baseline,
                request_sha=requests,
                input_sha=inputs["./input.bin"], main_sha=images["main"],
                native=a, quad=b, finite_speedup=a["ticks"]/b["ticks"],
                interior_speedup=b["requests_per_s"]/a["requests_per_s"] if n>=3 else None,
                evidence=str(ev), **extra)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("evidence",type=Path,nargs="+")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--archives",type=Path,help="Optional directory of DDR change records by run")
    args = p.parse_args()
    results = [analyze(path,args.archives) for path in args.evidence]
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out/"metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")
    rows = []
    for result in results:
        for name in ("native", "serial", "quad"):
            if name not in result:
                continue
            data = result[name]
            fields_out = {k:v for k,v in result.items() if k not in ("native","serial","quad","request_sha")}
            fields_out["arm"] = name
            fields_out.update({k:v for k,v in data.items() if not isinstance(v,(dict,list))})
            for key in ("launch_stats","interior_stats"):
                fields_out.update({key+"_"+k:v for k,v in data.get(key,{}).items()})
            rows.append(fields_out)
    with (args.out/"arms.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f, list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
