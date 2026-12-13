"""Check complete paired replays and report core-clock intervals and memory traffic."""

import argparse
import json
from pathlib import Path
import re
import runpy

from replay import BLOCKS, CAPTURE, JOINT, ROOT, ROWS, sha
from layouts import description, layout

STEPS = {"setup": ("stock1", "off1", "smoke"), "A": ("stock85", "off85"),
         "D": ("D",), "J": ("J",), "P": ("P",)}
OPTIONAL = ("DP", "DH32", "H32", "stock86", "J-phase", "P-phase", "H32-phase")
REFERENCE = runpy.run_path(str(JOINT / "score-release-q1.py"))
TIMING = runpy.run_path(str(ROOT / "score-prefix.py"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def records(log, label):
    for line in re.findall(rf"^{label} (.*)$", log, re.M):
        fields = dict(token.split("=", 1) for token in line.split())
        yield {key: v if key in ("mode", "net") else int(v) for key, v in fields.items()}


def traffic(log):
    # One accepted L2 access excludes retries and the overlapping MSHR_HIT
    # classification. Count actual column commands once per DRAM controller.
    result = {}
    for field in ("accesses", "misses", "pending_hits", "reservation_fails"):
        count, = re.findall(rf"^L2_total_cache_{field} = (\d+)$", log, re.M)
        result["l2_" + field] = int(count)
    # The staged profile carries one 32 B sector per packet. Cross-check
    # per-cluster sums instead of the router's shared parallel push count.
    for side in ("mem_to_simt", "simt_to_mem"):
        packets, = re.findall(rf"^icnt_total_pkts_{side}=(\d+)$", log, re.M)
        require(int(packets) == result["l2_accesses"], f"Unbalanced {side} traffic")
    stalls, = re.findall(r"^gpu_stall_dramfull = (\d+)$", log, re.M)
    result["partition_backpressure"] = int(stalls)
    banks = re.findall(r"^n_cmd=.* n_req=(\d+) n_rd=(\d+) n_rd_L2_A=(\d+) "
                       r"n_write=(\d+) n_wr_bk=(\d+) ", log, re.M)
    require(len(banks) == 16, "Incomplete DRAM controller statistics")
    requests, reads, alloc, writes, wb = (sum(map(int, c)) for c in zip(*banks))
    require(requests == reads + alloc + writes + wb, "Incomplete DRAM service")
    result.update(dram_reads=reads + alloc, dram_writes=writes + wb)
    return result


def scan(log, name, score, memory, study=None):
    bind, = records(log, "andante_bind")
    end, = records(log, "andante_done")
    sites = list(records(log, "andante_sm"))
    frame = 320 if "H32" in name else 576
    phase = frame // 2 if name.endswith("-phase") else 0
    groups = 6 if name == "smoke" else 184320 // frame
    default = "private" if name.startswith(("P", "DP")) else "uniform"
    owners, offset, plan = layout(study or default, frame)
    distinct = groups * 34 * owners
    count = groups * 34 * 128
    require((bind["mode"], bind["frame"], bind["groups"], bind["phase"]) ==
            (name, frame, groups, phase), "Unexpected scan settings")
    require(bind["base"] > offset and (bind["base"] - offset) % 128 == 0 and
            bind["limit"] - bind["base"] == distinct * 32, "Invalid scan range")
    require(len(sites) == 128, "Incomplete producer set")
    for i, s in enumerate(sites):
        require((s["sm"], s["skew"]) == (i * 170 // 128, plan[i][0]),
                f"Invalid producer mapping at {i}")
        require(s["issued"] == s["returned"] == groups * 34 and
                s["completed"] == groups and 0 < s["peak"] <= 136, f"Unbalanced DMA at {i}")
        require(s["retries"] == s["conflicts"] + s["full"] and
                0 <= s["gaps"] <= s["last_gap"] < groups and
                bool(s["gaps"]) == bool(s["recurring"]) and s["gaps"] <= s["recurring"],
                f"Invalid stalls at {i}")
        require(s["elapsed"] == groups * frame + s["initial"] + s["recurring"] and
                0 < s["last_reply"] <= s["elapsed"] - frame, f"Invalid frame timing at {i}")

    release, finish = end["release"], end["finish"]
    require(end["l2_accesses"] == count <= memory["l2_accesses"] and
            distinct <= end["dram_reads"] <= min(count, memory["dram_reads"]),
            "Invalid key traffic")
    require(finish - release == max(s["skew"] + s["elapsed"] for s in sites)
            and finish <= score["total_cycles"], "Invalid scan completion")
    if name.startswith("D"):
        require(finish == score["first_issue"], "Isolated scan overlapped a CTA")
    else:
        require(release == score["first_issue"] + phase, "Invalid concurrent release")
    progress = list(records(log, "andante_progress"))
    require([p["cycle"] for p in progress] == list(range(50000, score["total_cycles"] + 1, 50000)),
            "Missing scan progress")
    for p in progress:
        require(0 <= p["issued"] - p["returned"] == p["outstanding"] <= 128 * 136
                and 0 <= p["returned"] <= p["issued"] <= count
                and 0 <= p["groups"] * 34 <= p["returned"]
                and 0 <= p["retired"] <= score["ctas"],
                "Inconsistent progress")
    totals = {key: sum(s[key] for s in sites) for key in
              ("issued", "returned", "completed", "initial", "recurring", "gaps",
               "retries", "conflicts", "full", "elapsed")}
    return dict(end, base=bind["base"], cycles=finish-release, logical_bytes=count*32,
                outstanding=totals["issued"]-totals["returned"],
                peak=max(s["peak"] for s in sites), producer_totals=totals,
                stalled_sites=sum(s["gaps"] > 0 for s in sites),
                last_gap_group=max(s["last_gap"] for s in sites),
                drain=finish-release-max(s["skew"]+s["last_reply"] for s in sites))


def read_case(directory, native, name, study=None):
    path = directory / (f"{study}-{name}" if study else name)
    require((path / "simulation.exit").read_text().strip() == "0", f"Failed replay {name}")
    score = json.loads((path / "score.json").read_text())
    rows = ROWS[name.removesuffix("-phase")]
    ref = native / f"block-01-q{rows}"
    checked = REFERENCE["score"](path, ref / "bf16.bin", ref / "lse.bin", rows,
                                 shared_word_service=True)
    require(checked["launcher_pass"] and checked["numerics_pass"] and
            all(score[k] == v for k, v in checked.items()), f"Unverified outputs in {name}")
    require(score["case"] == name and score["manifest_sha256"] == CAPTURE and
            score["blocks_sha256"] == BLOCKS and len(set(score["cpus"])) == 8 and
            all(score[k+"_sha256"] == sha(path / (k+".bin")) for k in ("bf16", "lse")),
            f"Inconsistent evidence in {name}")
    log = (path / "simulation.log").read_text()
    memory = traffic(log)
    result = dict(score, memory=memory)
    require(score.get("study") == study, "Unexpected diagnostic mode")
    if name.startswith(("stock", "off")):
        pattern = "^andante_(?!router )" if study else "^andante_"
        require(not re.search(pattern, log, re.M), "Unexpected scan on a control")
    else:
        if study:
            require((path / "layout.txt").read_text() ==
                    description(study, 320 if "H32" in name else 576), "Unexpected layout")
        result["scan"] = scan(log, name, score, memory, study)
    return result


def overlap(attention, joint, isolated=None):
    key = joint["scan"]
    first, end = joint["first_issue"], joint["retired"]
    span = max(end, key["finish"]) - first
    result = dict(attention_ratio=joint["active_cycles"]/attention["active_cycles"],
                  attention_finish=end-first, scan_finish=key["finish"]-first,
                  overlap=max(0, min(end, key["finish"])-key["release"]), makespan=span)
    if isolated is not None:
        solo = isolated["scan"]["cycles"]
        serial = attention["active_cycles"] + solo
        result.update(scan_ratio=key["cycles"]/solo, serial=serial,
                      serial_over_joint=serial/span, saved_fraction=1-span/serial)
    result["investigate"] = (result["attention_ratio"] > 1.05 or
                             result.get("scan_ratio", 1) > 1.05 or key["stalled_sites"] > 0)
    return result


def analyze(directory, native, through="P"):
    names = []
    for step, cases in STEPS.items():
        names.extend(cases)
        if step == through:
            break
    if through == "P":
        names.extend(k for k in OPTIONAL if (directory / k).exists())
    require(sha(native / "blocks.jsonl") == BLOCKS, "Unknown timing archive")
    data = {name: read_case(directory, native, name) for name in names}
    controls = {}
    base = data["smoke"]["scan"]["base"]
    predictions = {}
    for name, case in data.items():
        stock = name.startswith("stock")
        source = data["stock1" if stock else "off1"]
        require(case["app_sha256"] == data["stock1"]["app_sha256"] and
                case["runtime_sha256"] == source["runtime_sha256"] and
                case["observer_sha256"] == source["observer_sha256"],
                f"Changed application or runtime in {name}")
        rows = case["ctas"] // 2
        original = data[f"stock{rows}"]
        for field in ("bf16_sha256", "lse_sha256"):
            require(case[field] == original[field], f"Output mismatch in {name}")
        if not name.startswith("D"):
            require(case["first_issue"] == data["stock1"]["first_issue"],
                    f"Different launch latency in {name}")
        if stock:
            predictions[rows] = case["active_us"]
        if name.startswith("off"):
            for field in ("ctas", "active_cycles", "total_cycles", "first_issue", "retired", "memory"):
                require(case[field] == original[field], f"Disabled {name} changed {field}")
        if "scan" in case:
            require(case["scan"]["base"] == base, "Different K allocation")
            if name.startswith("D"):
                require(case["scan"]["release"] == original["first_issue"], "Unexpected D release")
            elif name != "smoke":
                control = {"J": "D", "P": "DP", "H32": "DH32"}[name.removesuffix("-phase")]
                controls[name] = overlap(original, case, data.get(control))
    pairs = []
    if "stock86" in data:
        require(data["stock86"]["cpus"] == data["stock85"]["cpus"], "Wave affinity mismatch")
        pairs.append((85, 86))
    blocks = [json.loads(line) for line in (native / "blocks.jsonl").read_text().splitlines()]
    blocks = [b for b in blocks if b["rows"] in predictions]
    for block in blocks:
        case = data[f"stock{block['rows']}"]
        for field in ("bf16", "lse"):
            require(block[field] == case[f"native_{field}_sha256"], "Native reference changed")
    timing = TIMING["score"](predictions, blocks, pairs, absolute_limit_pct=10)
    return dict(timing=timing, comparisons=controls, cases=data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("native", type=Path)
    parser.add_argument("--through", choices=STEPS, default="P")
    args = parser.parse_args()
    result = analyze(args.cases, args.native, args.through)
    print(json.dumps(result, indent=2, allow_nan=False))
    if not all(r["passed"] for r in result["timing"]["cases"] + result["timing"]["pairs"]):
        raise SystemExit("Native timing outside the protocol limits")
