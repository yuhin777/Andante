"""Check one complete single-launch RTL replay per arm and print a JSON record.

Run python3 -B trace.py CASE [--mode native|serial|mixed] after replay.sh.
All intervals are half-open core-clock intervals. PC ticks denote issue. An
END_WARP is a per-warp event, never proof of CTA, scan or command completion.
"""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
from typing import NamedTuple

MODES = ("native", "serial", "mixed")
PROFILES = dict(csa=("csa",), token=("dots3", "kimi", "ernie"), fp8=("glm", "mistral", "axk2"))
# Wire order in Host::print_counters. Keep this reader usable with just the
# one-launch evidence and no Verilator, Git or toolchain dependencies.
JOIN = """start done status_end preload_bytes read_bytes write_bytes ar_denied aw_denied w_denied
          r_pending b_pending tma0 tma1 l1r0 l1r1 l1w0 l1w1 idx0 idx1 fold0 fold1
          l2_write l2_hit l2_alloc l2_join l2_install l2_fill l2_read_full l2_write_full"""
AXI = "strobe_bytes r_denied b_denied concurrent0 concurrent1"
HART = """fold_start fold_last fold_busy fold_issue fold_live fold_wait fold_merge groups service
          main_while_fold_busy instructions fp_start wide fp4 tma_live window_live mma_live
          waiting smem_blocked gmem_blocked pending exec hazard wb_stall fp_denied idx_start
          mma_accept l1w_wait l1r_wait tma_wait idx_wait fold_wait_store fold_retire"""
# Only the control markers are saved. All PC lines contribute to ordering checks.
CONTROL = set("""start_warp end_warp submit csa_native csa_producer csa_producer_done csa_worker
                 csa_worker_ready csa_scores_ready csa_topk csa_selected csa_handoff csa_reload
                 csa_attention csa_output csa_attention_done csa_row_done csa_issuer csa_issuer_done""".split())


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def fields(names, values):
    keys = names.split()
    require(len(keys) == len(values) and all(x.isdecimal() for x in values), f"Malformed {keys[0]} record")
    return dict(zip(keys, map(int, values)))


class Marker(NamedTuple):
    tick: int
    symbol: str
    warp: int
    k64: int
    k16: int
    k32: int
    issued: int


def read_trace(lines, mode, ctas, scan_rows, deadline=500000000):
    name = "one_" + mode
    service = f"SERVICE {mode} core_thirds_ps=10000 slot_thirds_ps=15000 deadline_ticks={deadline}"
    require(next(lines, "").strip() == service, "Unexpected RTL service")
    require(next(lines, "").strip() == f"COMMAND {name} {ctas} {scan_rows}", "Wrong command or launch bounds")
    groups, edges = [[], []], [[], []]
    ended = [set(), set()]
    previous = [Marker(0, "", 0, 0, 0, 0, 0)] * 2
    last_tick = -1
    for line in lines:
        kind, label, *data = line.split()
        if kind == "JOIN":
            require(label == name, "Wrong command completion")
            join = fields(JOIN, data)
            break
        if kind in ("INDEX", "NORM"):
            require(data, f"Missing {kind} tick")
            c, tick = int(label), int(data[0])
            require(c in (0, 1), "Invalid monitor hart")
            if kind == "INDEX":
                require(len(data) == 2 and int(data[1]) == 1-len(edges[c]) % 2
                        and (not edges[c] or tick > edges[c][-1]), "Unpaired INDEX transition")
                edges[c].append(tick)
            else:
                # Numerical state is independently checked by normalizer.py.
                require(len(data) == 17, "Malformed NORM record")
        else:
            require(kind == "PC" and label == name and len(data) == 12, f"Unexpected event {line[:100]}")
            c, tick, symbol = int(data[0]), int(data[1]), data[2]
            k64, k16, issued, _, _, _, _, warp, k32 = map(int, data[3:])
            require(c in (0, 1) and 0 <= warp <= 2, "Invalid PC owner")
            prev = previous[c]
            require(tick > prev.tick and issued > prev.issued and k64 >= prev.k64
                    and k16 >= prev.k16 and k32 >= prev.k32, f"PC or counter regression on hart {c}")
            marker = previous[c] = Marker(tick, symbol, warp, k64, k16, k32, issued)
            if symbol == "start_warp":
                groups[c].append([])
                ended[c].clear()
            require(groups[c] and warp not in ended[c], f"PC outside warp lifetime on hart {c}")
            if symbol in ("end_warp", "csa_issuer_done"):
                ended[c].add(warp)
            if symbol in CONTROL:
                groups[c][-1].append(marker)
        require(tick >= last_tick, "Event time regression")
        last_tick = tick
    else:
        raise ValueError("Missing command completion")
    require(0 < join["start"] < last_tick < join["done"] < join["status_end"]
            and join["preload_bytes"] == 32768, "Bad timing or incomplete IRAM preload")

    def record(prefix, n):
        words = next(lines, "").split()
        keys = prefix.split()
        require(words[:len(keys)] == keys and len(words) == len(keys)+n, f"Expected {prefix}")
        return words[len(keys):]

    axi = fields(AXI, record(f"AXI {name}", 5))
    harts = []
    for c in (0, 1):
        h = fields(HART, record(f"HART {name} {c}", 33))
        states = list(map(int, record(f"STATE {name} {c}", 12)))
        v = list(map(int, record(f"V2 {name} {c}", 45)))
        banks = [list(map(int, record(f"BANK {name} {c} {i}", 32 if i < 2 else 16))) for i in range(5)]
        require(h["instructions"] == states[0] == sum(v[-8:]) >= previous[c].issued
                and v[:3] == v[3:6] and sum(banks[4]) == v[34] and v[16] == h["mma_accept"]
                and h["wide"] == v[0] and h["fp4"] == v[2], f"Inconsistent hart {c} counters")
        h.update(k16=v[0], k32=v[1], k64=v[2], simt_cycles=sum(states),
                 live_main_beats=axi.pop(f"concurrent{c}"))
        harts.append(h)
    total, seconds = record(f"TOTAL {mode}", 2)
    require(int(total) == join["status_end"] and math.isfinite(float(seconds)) and float(seconds) > 0,
            "Invalid simulation total")
    require(all(line.startswith("ACTIVITY ") for line in lines), "Extra event or command")
    return join, axi, harts, groups, edges


def schedule(mode, batch, paired):
    # kind, request, local row ordinal, number of participating warps
    if mode == "mixed":
        yield "scan", 0, 0, 1
        for j in range(batch-1):
            yield "mixed", j, 0, 3
        yield "main", batch-1, 0, 2
        return
    for j in range(batch):
        if mode == "native":
            yield "native", j, 0, 3
            if not paired:
                yield "native", j, 1, 3
        else:
            yield "scan", j, 0, 1
            yield "main", j, 0, 2
        if j+1 < batch:
            yield "join", j, 0, 1


def warp_markers(records, plan, paired, heads, context):
    kind, _, _, warps = plan
    native = kind == "native"
    row = ["csa_attention"] + ["csa_output"]*(heads//8) + ["csa_attention_done", "csa_row_done"]
    owner = ["start_warp"]
    if native:
        owner += ["csa_native", "csa_producer", "csa_producer_done", "csa_scores_ready"]
        owner += ["csa_topk", "csa_selected"]*(2 if paired else 1) + row
        if paired:
            owner += ["csa_handoff"] + row
    elif kind == "scan":
        owner += ["submit"]
    elif kind != "join":
        owner += ["csa_reload", *row]*2
    expected = [owner + ["end_warp"]]
    workers = ["csa_worker", "csa_worker_ready"] if native else []
    if warps >= 2:
        # The text symbol takes precedence over the END_WARP opcode at this PC.
        expected.append(workers + ["csa_issuer", "csa_issuer_done"])
    if warps == 3:
        expected.append((workers if native else ["submit"]) + ["end_warp"])
    require(records[0].symbol == "start_warp" and all(x.warp < warps for x in records), context)
    for w, symbols in enumerate(expected):
        seen = [m.symbol for m in records if m.warp == w]
        require(seen == symbols, f"{context} warp {w} control markers {seen} expected {symbols}")
    return {key: [x for x in records if x.symbol == key] for key in CONTROL}


def duration(intervals):
    return sum(b-a for a, b in intervals)


def intersection(a, b):
    return max(a[0], b[0]), min(a[1], b[1])


def union(intervals):
    total = last = 0
    for start, end in sorted(intervals):
        total += max(0, end-max(start, last))
        last = max(last, end)
    return total


def inspect_hart(c, mode, cfg, plan, groups, edges, h, join):
    native, paired, batch = mode == "native", cfg["stream_rb"], cfg["batch"]
    context = f"{mode} hart {c}"
    require(len(groups) == len(plan) and len(edges) == 2*batch*(not native), context+" CTA or scan count")
    busy = list(zip(edges[::2], edges[1::2]))
    require(h["fold_busy"] == duration(busy) and h["idx_start"] == len(busy)
            and h["fold_retire"] == join[f"fold{c}"] == len(busy)*cfg["index_topk"]//8
            and (h["fold_start"], h["fold_last"]) == ((edges[0], edges[-1]-1) if busy else (0, 0)),
            context+" Folded busy or write receipts")
    rows = [[] for _ in range(batch)]
    ctas, native_i, k64 = [], [], 0
    for i, (p, records) in enumerate(zip(plan, groups)):
        kind, req, offset, warps = p
        label = f"{context} CTA {i} ({kind} request {req})"
        m = warp_markers(records, p, paired, cfg["heads"], label)
        start = records[0].tick
        stop = groups[i+1][0].tick if i+1 < len(groups) else join["done"]
        require(join["start"] < start < records[-1].tick < stop, label+" issue window")
        entry = dict(kind=kind, request=req, warps=warps, start=start, last_warp_issue=records[-1].tick,
                     to_next_start_or_done=stop-start)
        ctas.append(entry)
        if m["submit"]:
            target = req + (kind == "mixed")
            submit = m["submit"][0].tick
            first, end = busy[target]
            require(start < submit < first < end <= stop, label+" INDEX outside scan-bearing CTA")
            entry.update(index_request=target, submit=submit, submit_to_busy=first-submit,
                         index=[first, end], index_cycles=end-first)
        if kind == "native":
            first = m["csa_native"][0]
            ready = m["csa_scores_ready"][0]
            selected = m["csa_selected"][-1]
            require(first.k64 < ready.k64 == selected.k64, label+" Native K64 producer")
            k64 += ready.k64-first.k64
            native_i.append((first.tick, selected.tick))
            entry.update(index_request=req, index=[first.tick, selected.tick], index_cycles=selected.tick-first.tick,
                         score_cycles=ready.tick-first.tick, select_cycles=selected.tick-ready.tick)
        if not m["csa_attention"]:
            continue
        sources = ([m["csa_selected"][-1], *m["csa_handoff"]] if native else m["csa_reload"])
        for r, (source, begin, end, done) in enumerate(zip(sources, m["csa_attention"],
                                                          m["csa_attention_done"], m["csa_row_done"])):
            row = c+2*(offset+r) if native else 2*c+r
            require(source.tick < begin.tick < end.tick < done.tick and
                    (native or busy[req][1] <= start), label+" early Main")
            require(begin.k64 == end.k64 and end.k16 > begin.k16, label+" invalid Main beats")
            rows[req].append(dict(row=row, transfer=[source.tick, begin.tick], main=[begin.tick, end.tick],
                                  row_done=done.tick, k16=end.k16-begin.k16, k32=end.k32-begin.k32))
    require(all(len(x) == 2 for x in rows), context+" missing row")
    for key in ("k16", "k32"):
        require(sum(r[key] for pair in rows for r in pair) == h[key], context+" Main beat outside row")
    require(k64 == h["k64"] and (k64 > 0) == native, context+" K64 outside Native producer")
    overlap = []
    for j in range(batch-1):
        fragments = [intersection(busy[j+1], r["main"]) for r in rows[j]] if mode == "mixed" else []
        overlap.append([x for x in fragments if x[0] < x[1]])
    simultaneous = sum(duration(x) for x in overlap)
    require(0 <= h["live_main_beats"] <= min(h["main_while_fold_busy"], h["fold_live"])
            and h["main_while_fold_busy"] <= simultaneous, context+" invalid Folded/Main concurrency")
    if mode == "mixed" and batch > 1:
        require(h["live_main_beats"] > 0 and all(overlap), context+" missing cross-request overlap")
    h.update(main_cycles=sum(duration(r["main"] for r in pair) for pair in rows),
             list_transfer_cycles=sum(duration(r["transfer"] for r in pair) for pair in rows),
             index_cycles=duration(busy or native_i), busy_main_window_cycles=simultaneous,
             first_issue=ctas[0]["start"], join_windows=sum(x["to_next_start_or_done"] for x in ctas
                                                         if x["kind"] == "join"))
    return dict(counters=h, ctas=ctas, rows=rows, next_index_in_main=overlap)


def boundaries(mode, cores, batch):
    # Request work is globally serialized in both control arms. The harts
    # need not retire their join warps on the same tick.
    results = []
    for j in range(batch-1):
        if mode == "mixed":
            spans = [x for core in cores for x in core["next_index_in_main"][j]]
            results.append(dict(main_request=j, index_request=j+1, overlap_cycles=union(spans)))
            continue
        def find(c, req, is_join):
            return [x for x in cores[c]["ctas"] if x["request"] == req and (x["kind"] == "join") == is_join]
        last = max(find(c, j, False)[-1]["last_warp_issue"] for c in (0, 1))
        joins = [find(c, j, True)[0] for c in (0, 1)]
        first = min(find(c, j+1, False)[0]["start"] for c in (0, 1))
        require(last < max(x["start"] for x in joins) < min(x["last_warp_issue"] for x in joins) < first,
                f"{mode} cross-hart rendezvous violation before request {j+1}")
        results.append(dict(request=j, last_work_warp_issue=last, next_request_start=first,
                            intervening_cycles=first-last-1))
    return results


def keys(model, length):
    return length//4 if model in ("glm", "csa") else length-128*(model == "ernie")


def check_folded_work(model, n, scans, harts):
    # STREAMING issues both members of every nonempty key pair per row. The
    # frozen full-phase schedule issued all 16 phases in each group.
    # Match a complete two-hart schedule, including the 56-edge tail
    # per group even when that tail overlaps the next group's issues.
    require(131 <= n <= 1048576 and len(harts) == 2, "Invalid four-row scan shape")
    width = 32 if model in ("glm", "mistral", "kimi") else 64
    streaming, frozen, observed = [], [], []
    for c, h in enumerate(harts):
        visible = [keys(model, n-3+2*c+r) for r in (0, 1)]
        groups = scans*((visible[1]+15)//16)
        live = scans*sum(visible)*width
        issue = scans*2*width*sum((v+1)//2 for v in visible)
        streaming.append((groups, live, issue, issue+56*groups))
        frozen.append((groups, live, 32*groups*width, (32*width+56)*groups))
        observed.append((h["groups"], h["fold_live"], h["fold_issue"], h["service"]))
    require(observed == streaming or (n <= 524288 and observed == frozen),
            f"Folded workload mismatch at {n} tokens: {observed}")


def check_work(cfg, model, mode, harts):
    b, n = cfg["batch"], cfg["history"]
    scans = b if mode != "native" else 0
    check_folded_work(model, n, scans, harts)
    width = 32 if model in ("glm", "mistral", "kimi") else 64
    padded = (keys(model, n)+63)//64*64
    for c, h in enumerate(harts):
        require(h["k64"] == (b-scans)*2*width*padded, f"{mode} hart {c} Native score beats")


def publication(cfg, model, mode):
    # One 32-bit publish and one 32-bit peer restore per hart at a
    # rendezvous. These are useful strobe bytes, not 64-byte AXI beats.
    b = cfg["batch"]
    count = keys(model, cfg["history"])
    # The Native producer stores full 64-key blocks, even at the causal
    # tail. TopK sees only the live prefix. Track both portions below.
    scratch = mode == "native" and count > 8192
    visible = sum(keys(model, cfg["history"]-r) for r in range(4))
    return dict(output=4*b*cfg["heads"]*(1024+4*(model == "csa")),
                selected_ids=16*b*cfg["index_topk"]*(mode != "native"),
                score_scratch_live=4*b*visible*scratch,
                score_scratch_masked=4*b*(4*count-visible)*scratch,
                rendezvous=16*(b-1)*(mode != "mixed"))


def replay(case, mode, cfg, model):
    image = cfg["images"]["one_"+mode]
    plan = list(schedule(mode, cfg["batch"], cfg["stream_rb"]))
    static = [warps for kind, _, local, warps in plan
              if not (kind == "native" and cfg["family"] == "token" and local)]
    require(image["start_warps"] == static and image["expected_ctas_per_hart"] == len(plan) and
            image["scan_rows"] == (0 if mode == "native" else cfg["batch"]*4) and
            image["hashes"]["code.bin"] == image["sha256"] and image["hashes"]["main.bin"] == cfg["main"],
            mode+" image mismatch")
    ev = case / "evidence"
    require((ev/(mode+".exit")).read_text().strip() == "0", mode+" failed replay")
    check = (ev/(mode+".check")).read_text()
    # csa/build.sh maps fitting Native cases to the resident score oracle.
    alias = "(?:native|resident)" if mode == "native" and model == "csa" and cfg["history"] <= 32768 else mode
    require(re.search(rf"^PASS\b.*\b{alias}\b", check, re.M) and not re.search(r"\bFAIL(?:ED)?\b", check),
            mode+" missing oracle receipt")
    path = ev / (mode+".log")
    deadline = 4000000000*cfg["batch"] if cfg["history"] > 524288 else 500000000
    with path.open() as lines:
        join, axi, harts, groups, edges = read_trace(lines, mode, len(plan), image["scan_rows"], deadline)
    cores = [inspect_hart(c, mode, cfg, plan, groups[c], edges[c], harts[c], join) for c in (0, 1)]
    check_work(cfg, model, mode, harts)
    boundary = boundaries(mode, cores, cfg["batch"])
    start, done, end = (join.pop(k) for k in ("start", "done", "status_end"))
    # TOTAL counts from tick 0 after reset, including the capability read and configuration.
    traffic = sum(join[k] for k in ("preload_bytes", "read_bytes", "write_bytes"))
    payload = publication(cfg, model, mode)
    require(0 < axi["strobe_bytes"] == sum(payload.values()) <= join["write_bytes"]
            and join["read_bytes"] > 0 and all(join[k] % 64 == 0 for k in ("read_bytes", "write_bytes")),
            f"{mode} AXI strobe bytes {axi['strobe_bytes']} expected {payload}")
    row_marks = [r for core in cores for pair in core["rows"] for r in pair]
    return dict(image_sha256=image["sha256"], log_sha256=sha256(path.read_bytes()).hexdigest(),
                ctas_per_hart=len(plan), scan_rows=image["scan_rows"], start=start, done=done, status_end=end,
                batch_cycles=end, batch_us=end/300, launch_cycles=end-start, configuration_cycles=start,
                command_to_done_cycles=done-start,
                status_cycles=end-done, start_to_first_issue=min(h["first_issue"] for h in harts)-start,
                last_warp_issue_to_done=done-max(core["ctas"][-1]["last_warp_issue"] for core in cores),
                traffic=dict(**join, **axi, bus_bytes=traffic, bus_GB_s=traffic*0.3/end,
                             **{f"expected_{k}_bytes": n for k, n in payload.items()}),
                main_union_cycles=union(r["main"] for r in row_marks),
                transfer_union_cycles=union(r["transfer"] for r in row_marks),
                index_union_cycles=union(x["index"] for core in cores for x in core["ctas"] if "index" in x),
                boundaries=boundary, harts=cores,
                busy_main_window_union_cycles=union(x for core in cores for pair in core["next_index_in_main"]
                                                    for x in pair),
                live_main_hart_beats=sum(h["live_main_beats"] for h in harts))


def audit(case, mode=None):
    family, model, history, batch, heads = (case/"shape").read_text().split()
    cfg = json.loads((case/"images.json").read_text())
    require(cfg["index_topk"] == (512 if model in ("glm", "csa") else 2048) and
            model in PROFILES[family] and family == cfg["family"] and int(history) == cfg["history"]
            and 1 <= int(batch) == cfg["batch"] <= 26 and int(heads) == cfg["heads"] and int(heads)%8 == 0
            and (not cfg["stream_rb"] or family == "csa"), "Shape or provenance mismatch")
    runs = {m: replay(case, m, cfg, model) for m in ([mode] if mode else MODES)}
    out = dict(family=family, model=model, batch=cfg["batch"], heads=cfg["heads"], history=cfg["history"],
               stream_rb=cfg["stream_rb"], input_sha256=cfg["input_sha256"], main_sha256=cfg["main"],
               core_mhz=300, axi_slot_ps=5000, modes=runs,
               definitions=[
                   "Prepared inputs, tick 0 after reset through status readback. Request IDs start at zero.",
                   "Batch includes capability and configuration. Launch starts just before the CTA-count write.",
                   "Per-hart Main spans csa_attention to csa_attention_done. Transfer starts at the ID marker.",
                   "Native Index spans csa_native to final csa_selected per producer. Folded Index uses busy edges.",
                   "Overlap intersects next-request busy and current Main on the same hart. Union counts a tick once.",
                   "Stage unions may overlap. They do not partition the batch or include every control cycle.",
                   "AXI strobe totals are measured. Their breakdown follows the prepared layout and join protocol.",
                   "Live beats count concurrent useful score issues and Main beats summed across harts.",
                   "PC issue markers do not expose CTA close ACK, DDR visibility or a global same-request barrier.",
                   "Rows follow the audited program order. Exact address and arithmetic validation is separate."])
    if not mode:
        n, s, a = (runs[m]["batch_cycles"] for m in MODES)
        out["speedup"] = dict(native_over_serial=n/s, serial_over_async=s/a, native_over_async=n/a)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    parser.add_argument("--mode", choices=MODES)
    args = parser.parse_args()
    try:
        print(json.dumps(audit(args.case, args.mode), indent=2, sort_keys=True))
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
