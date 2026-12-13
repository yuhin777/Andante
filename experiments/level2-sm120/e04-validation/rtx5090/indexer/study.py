"""Audit packet-level diagnostics and compare matched prepared windows."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from analyze import overlap, read_case, records, require, timing
from layouts import CASES, NETWORKS, VARIANTS, layout
from replay import sha
from window import forecast


def distribution(values):
    """Nearest-rank P95. Keep medians fractional for an even population."""
    return dict(mean=float(np.mean(values)), median=float(np.median(values)),
                p95=int(np.percentile(values, 95, method="inverted_cdf")), maximum=int(np.max(values)))


def routers(log, variant, count):
    rows = list(records(log, "andante_router"))
    nets = {r["net"]: r for r in rows}
    require(len(rows) == 2 and set(nets) == {"Req", "Reply"}, "Missing grant counters")
    for key, r in nets.items():
        request = key == "Req"
        require((r["voq"], r["multi"], r["relative"]) ==
                (request and variant == "request-voq", not (request and variant == "single"),
                 not request and variant == "reply-rr"), "Unexpected arbitration")
        require(r["grants"] == count and r["ticks"] > 0, "Grant/packet mismatch")
        r["wait_mean"] = r["wait"] / count
        r["conflicts_per_tick"] = r["conflicts"] / r["ticks"]
    return nets


def delivery(issued, committed, start, frame, stats):
    """Reconstruct first-free edges from actual commit order, independently of the DMA."""
    issue = issued.reshape(-1, 34).astype(np.int64)
    ready = committed.reshape(-1, 34).max(axis=1).astype(np.int64) + 1
    useful = np.arange(len(ready)) * frame
    delay = np.maximum.accumulate(ready - useful)
    ends = useful + frame + delay
    previous = np.r_[start, issue[:-1, -1] + 1]
    previous[4:] = np.maximum(previous[4:], ends[:-4])
    require(np.all(issue[:, 0] >= previous) and np.all(np.diff(issue) > 0),
            "Issue before refill or multiple issues on an edge")
    retries = int(np.sum(issue[:, -1] - previous + 1 - 34))
    gaps = np.diff(delay)
    returns = np.sort(committed)
    require(np.all(returns[1:] > returns[:-1]), "Multiple writes on one edge")
    live = np.arange(1, issued.size + 1) - np.searchsorted(returns, issued, side="right")
    require((delay[0]-start, delay[-1]-delay[0], np.count_nonzero(gaps),
             np.max(np.flatnonzero(gaps)+1, initial=0), retries, ends[-1]-start,
             int(returns[-1])+1-start, live.max()) ==
            tuple(stats[k] for k in ("initial", "recurring", "gaps", "last_gap",
                                     "retries", "elapsed", "last_reply", "peak")),
            "Reconstructed DMA counters differ")
    return ends


def decode(address):
    """Independent sparse-5090 decoder for byte addresses, including the IPOLY hash."""
    # addrdec.cc inserts the four chip bits at bit 8. Linear DRAM bank
    # indexing uses bit 7 followed by bits 16..18. Fold the seven equations
    # for 128 destinations in hashing.cc into shifts of the 256-byte index.
    x = address >> 8
    bank = ((address >> 7) & 1) | ((address >> 15) & 14)
    seed = ((x & 15) << 3) | (bank & 7)
    sub = seed ^ (x << 3) ^ x ^ (x >> 3)
    for shift in range(6, 13):
        sub ^= x >> shift
    sub &= 127
    return sub // 8, bank, sub


def blocked(sm, sub, issue, wait, prior, full):
    """Idle destination ticks while a different destination blocks this input.

    Only valid on an isolated FIFO scan with multi-grant. No native grants
    occur during that interval, and core and request clocks advance together.
    Exclude destinations which may have had no receiving capacity.
    """
    # Shift all ticks by -1 so the earliest grant is at the normalized push tick.
    push = issue.astype(np.int64)
    granted = push + wait
    head = push + prior
    # Independently reconstruct head eligibility. A preceding lower
    # destination can expose this packet during the same output walk.
    order = np.lexsort((push, sm))
    prev = np.roll(order, 1)
    eligible = np.where(sm[prev] == sm[order], granted[prev] + (sub[prev] >= sub[order]), 0)
    eligible[0] = 0
    require(np.array_equal(head[order], np.maximum(push[order], eligible)),
            "Incorrect FIFO predecessor delay")
    # Keep older packets from this same input to this same output ahead.
    # A grant to that output consumes the whole output tick.
    pair = sm * 128 + sub
    order = np.lexsort((push, pair))
    older = order[:-1]
    later = order[1:]
    same = pair[older] == pair[later]
    ready = push.copy()
    ready[later[same]] = np.maximum(push[later[same]], granted[older[same]] + 1)
    require(np.all(ready <= head), "Invalid FIFO order")
    # One sorted array of grant ticks with a disjoint range per destination.
    base = sub.astype(np.int64) * (granted.max() + 2)
    busy = np.sort(base + granted)
    require(np.all(np.diff(busy) > 0), "Multiple grants to one output")
    safe = ~np.isin(sub, full)
    at_head = np.searchsorted(busy, base + head)
    losses = np.searchsorted(busy, base + granted) - at_head
    require(np.all(losses[safe] == (granted - head)[safe]), "Unexplained FIFO loss")
    idle = head - ready - (at_head - np.searchsorted(busy, base + ready))
    idle[~safe] = 0
    return idle


def check_stream(address, access, issue, commit, request, reply, destinations):
    """A cold pool needs a read for each distinct sector, even when misses merge."""
    reads = np.bincount(address[access == 2], minlength=destinations)
    require(np.all(reads > 0), "Cold sector without a read command")
    # The router advances before SM injection. Zero wait grants on the next edge.
    grant = issue.astype(np.int64) + 1 + request
    require(np.all(commit[1:] >= commit[:-1]) and np.all(grant + reply < commit),
            "Impossible grant or commit order")
    return grant


def exposure(push, grant, write, ends):
    """Split recurring waits at first-free boundaries, without charging hidden work."""
    deadlines = ends[:-1]

    def overdue(events):
        last = events.reshape(-1, 34)[1:].max(axis=1)
        return np.maximum(0, last + 1 - deadlines)

    sent, served, ready = map(overdue, (push, grant, write))
    require(np.all(sent <= served) and np.all(served <= ready), "Invalid stage order")
    return dict(submitting=int(sent.sum()), awaiting_grant=int((served-sent).sum()),
                after_grant=int((ready-served).sum()))


def check_delivery(index, issue, grant, commit, release, sites, frame):
    # Restore the issue sequence from replies that can arrive out of order.
    ordered = np.empty((len(issue), 3), dtype=np.int64)
    ordered[index] = np.column_stack((issue, grant, commit))
    for row, s in zip(ordered.reshape(128, -1, 3), sites):
        push, served, write = row.T
        ends = delivery(push, write, release + s["skew"], frame, s)
        s["exposure"] = exposure(push, served, write, ends)
        require(sum(s["exposure"].values()) == s["recurring"], "Invalid stall decomposition")


def packets(path, case, log):
    """Decode one little-endian Scan::record row per direct-fill write."""
    variant, scan = case["study"], case["scan"]
    spec = CASES[case["case"]]
    owners, offset, plan = layout(variant, spec.frame)
    sectors = spec.groups * 34
    raw = path / "sectors.bin"
    packed = path / "sectors.bin.gz"
    require(raw.is_file() != packed.is_file(), "Expected one sector trace")
    with (raw.open("rb") if raw.is_file() else gzip.open(packed, "rb")) as stream:
        rows = stream.read()
    digest = hashlib.sha256(rows).hexdigest()
    require(digest == case.get("sectors_sha256", digest), "Sector trace digest mismatch")
    a = np.frombuffer(rows, dtype="<u4").reshape(-1, 12)
    sm, seq, address, chip, bank, sub, issue, commit, req, prior, reply, access = a.T
    require(len(a) == 128 * sectors and np.all(sm < 170) and np.all(seq < sectors),
            "Unexpected SM or sequence")
    rank = (sm * 128 + 169) // 170
    require(np.all(rank < 128) and np.all(rank * 170 // 128 == sm), "Unknown SM")
    index = rank * sectors + seq
    require(np.all(np.bincount(index, minlength=len(a)) == 1), "Duplicate or missing tag")
    _, owner, rotation = np.array(plan).T
    expected = owner[rank] * sectors + seq // 34 * 34 + (seq + rotation[rank]) % 34
    require(np.array_equal(address, expected), "Unexpected sector address")
    physical = scan["base"] + np.arange(owners * sectors, dtype=np.uint64) * 32
    for observed, predicted in zip((chip, bank, sub), decode(physical)):
        require(np.array_equal(predicted[address], observed), "Address decode mismatch")
    require(np.all((access >= 1) & (access <= 3)), "Unknown cache outcome")
    hits, reads, merged = np.bincount(access, minlength=4)[1:].tolist()
    require(reads == scan["dram_reads"] and merged <= case["global_mshr_hits"],
            "K service mismatch")
    grant = check_stream(address, access, issue, commit, req, reply, len(physical))
    require(np.all(issue >= scan["release"]) and np.all(commit < scan["finish"]) and
            np.all(prior <= req), "Impossible queue or commit time")
    require(np.unique(grant * 128 + sub).size == len(a), "Two grants to one output")
    if variant == "single":
        require(np.unique(grant * 170 + sm).size == len(a), "Two grants from one input")
    if variant == "request-voq":
        require(not prior.any(), "FIFO predecessor under VOQ")
    for net, wait in (("Req", req), ("Reply", reply)):
        r = case["routers"][net]
        require(int(wait.sum()) <= r["wait"] and int(wait.max()) <= r["longest"],
                "K wait exceeds all traffic")
        r["native_mean"] = (r["wait"] - int(wait.sum())) / (r["grants"] - len(a))
    check_delivery(index, issue, grant, commit, scan["release"], case["sites"], spec.frame)
    hol = None
    router = case["routers"]["Req"]
    if spec.held and router["multi"] and not router["voq"]:
        top, = re.findall(r"^Req_Network_max_output_occupancy_top = (.+)$", log, re.M)
        peaks = {int(k)-170: int(v) for k, v in (pair.split(":") for pair in top.split())}
        full = [k for k, v in peaks.items() if v >= 512]
        if len(full) == len(peaks):
            full = list(range(128))  # No bound for unlisted outputs.
        idle = blocked(sm, sub, issue, req, prior, full)
        hol = dict(excluded=full, ticks=distribution(idle), affected=int(np.count_nonzero(idle)))
    # Time bins count submitted demand, before crossbar scheduling. Report
    # bank counts on actual reads separately from logical destination counts.
    bins = (issue - scan["release"]) // 1024
    windows = np.bincount(bins * 128 + sub, minlength=(int(bins.max())+1)*128).reshape(-1, 128)
    g0 = np.bincount(sub[seq < 34], minlength=128)
    return dict(allocation=scan["base"]-offset, owners=owners, direct_hits=hits,
                sha256=digest,
                read_commands=reads, merged_or_forwarded=merged,
                request=distribution(req), reply=distribution(reply), hol=hol,
                predecessor=None if variant == "request-voq" else distribution(prior),
                issue_to_write=distribution(commit-issue),
                first_group=g0.tolist(), channels=np.bincount(chip, minlength=16).tolist(),
                read_channels=np.bincount(chip[access == 2], minlength=16).tolist(),
                banks=np.bincount(bank[access == 2], minlength=16).tolist(),
                subpartitions=np.bincount(sub, minlength=128).tolist(),
                issue_windows=windows.tolist())


def measure(root, native, name, variant):
    path = root / f"{variant}-{name}"
    log = (path / "simulation.log").read_text()
    result = read_case(root, native, name, variant, log=log)
    result["routers"] = routers(log, variant, result["memory"]["l2_accesses"])
    hits = re.findall(r"L2_cache_stats_breakdown\[\w+\]\[MSHR_HIT\] = (\d+)", log)
    global_hits, = re.findall(r"L2_cache_stats_breakdown\[GLOBAL_ACC_R\]\[MSHR_HIT\] = (\d+)", log)
    result["mshr_hits"] = sum(map(int, hits))
    result["global_mshr_hits"] = int(global_hits)
    require(all(r["ticks"] == result["total_cycles"] for r in result["routers"].values()),
            "Router clock mismatch")
    if "scan" in result:
        sites = result["sites"]
        result["stalls"] = {key: distribution([s[key] for s in sites]) for key in
                            ("initial", "recurring", "retries", "elapsed")}
        result["critical"] = max(sites, key=lambda s: s["elapsed"] + s["skew"])
        result["packets"] = packets(path, result, log)
    return result


def study(root, native, board, variants, frame):
    cases, comparisons = {}, {}
    solo, joint = ("D", "J") if frame == 576 else ("DH32", "H32")
    for v in variants:
        baseline = v if v in NETWORKS else "uniform"
        if baseline + "-off85" not in cases:
            a = measure(root, native, "off85", baseline)
            a["timing"] = timing(native, {85: a}, [])["cases"][0]
            if baseline == "uniform":
                require(a["timing"]["passed"], "Calibrated attention control outside timing gate")
            cases[baseline + "-off85"] = a
        a = cases[baseline + "-off85"]
        d = cases[v + "-" + solo] = measure(root, native, solo, v)
        j = cases[v + "-" + joint] = measure(root, native, joint, v)
        require(d["scan"]["release"] == j["first_issue"] == a["first_issue"],
                "Unmatched launch boundary")
        require(d["cpus"] == j["cpus"], "Different CPU sets within pair")
        comparisons[v] = dict(observed=overlap(a, j, d))
        if board is not None:
            owners, _, plan = layout(v, frame)
            comparisons[v]["forecast"] = forecast(board, a["active_cycles"],
                                                   [s for s, _, _ in plan], owners, frame)
    if frame == 576 and "uniform" in variants and (root / "uniform-D85").exists():
        held = cases["uniform-D85"] = measure(root, native, "D85", "uniform")
        d = cases["uniform-D"]
        require(held["scan"] == d["scan"] and held["sites"] == d["sites"] and
                held["packets"]["sha256"] == d["packets"]["sha256"], "Different held scan")
    for field in ("board_sha256", "app_sha256", "runtime_sha256", "observer_sha256"):
        require(len({r[field] for r in cases.values()}) == 1, f"Unmatched {field}")
    for ctas in (2, 170):
        require(len({(c["bf16_sha256"], c["lse_sha256"]) for c in cases.values()
                     if c["ctas"] == ctas}) <= 1, "Different outputs for the same prefix")
    require(len({c["packets"]["allocation"] for c in cases.values() if "scan" in c}) == 1,
            "Moved native allocation boundary")
    return dict(comparisons=comparisons, cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("native", type=Path)
    parser.add_argument("--board", type=Path, help="Add a v4 forecast using E5 calibration or E7 services")
    parser.add_argument("variants", choices=VARIANTS, nargs="+")
    parser.add_argument("--frame", type=int, choices=(576, 320), default=576)
    args = parser.parse_args()
    board = json.loads(args.board.read_text())["board"] if args.board else None
    result = study(args.cases, args.native, board, args.variants, args.frame)
    if args.board:
        result["board_input_sha256"] = sha(args.board)
    print(json.dumps(result, allow_nan=False, separators=(",", ":")))
