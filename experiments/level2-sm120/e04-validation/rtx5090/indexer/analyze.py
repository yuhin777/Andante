"""Check complete paired replays and report core-clock intervals and memory traffic."""

import argparse
import json
from pathlib import Path
import re
import runpy

from layouts import CASES, description, launch, layout
from replay import BLOCKS, CAPTURE, REFERENCE, ROOT, sha

STEPS = {"setup": ("stock1", "off1", "smoke"), "A": ("stock85", "off85"),
         "D": ("D",), "J": ("J",), "P": ("P",)}
OPTIONAL = ("DP", "DH32", "H32", "stock86", "J-phase", "P-phase", "H32-phase", "drain")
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
    banks = re.findall(r"^L2_cache_bank\[(\d+)\]: Access = (\d+), Miss = (\d+), "
                       r"Miss_rate = \S+, Pending_hits = (\d+), Reservation_fails = (\d+)$", log, re.M)
    require([int(row[0]) for row in banks] == list(range(128)), "Incomplete L2 subpartitions")
    result = {}
    for col, field in enumerate(("accesses", "misses", "pending_hits", "reservation_fails"), 1):
        count, = re.findall(rf"^L2_total_cache_{field} = (\d+)$", log, re.M)
        require(int(count) == sum(int(row[col]) for row in banks), f"Inconsistent L2 {field}")
        result["l2_" + field] = int(count)
    require(result["l2_misses"] <= result["l2_accesses"], "Impossible L2 misses")
    # The staged profile carries one 32 B sector per packet. Cross-check
    # per-cluster sums instead of the router's shared parallel push count.
    for side in ("mem_to_simt", "simt_to_mem"):
        packets, = re.findall(rf"^icnt_total_pkts_{side}=(\d+)$", log, re.M)
        require(int(packets) == result["l2_accesses"], f"Unbalanced {side} traffic")
    stalls, = re.findall(r"^gpu_stall_dramfull = (\d+)$", log, re.M)
    result["partition_backpressure"] = int(stalls)
    controllers = re.findall(r"^n_cmd=.* n_req=(\d+) n_rd=(\d+) n_rd_L2_A=(\d+) "
                             r"n_write=(\d+) n_wr_bk=(\d+) ", log, re.M)
    require(len(controllers) == 16, "Incomplete DRAM controller statistics")
    result.update(dram_reads=0, dram_writes=0)
    for row in controllers:
        requests, reads, alloc, writes, wb = map(int, row)
        require(requests == reads + alloc + writes + wb, "Incomplete DRAM service")
        result["dram_reads"] += reads + alloc
        result["dram_writes"] += writes + wb
    return result


def check_progress(log, score, release, finish, count):
    progress = list(records(log, "andante_progress"))
    require([p["cycle"] for p in progress] == list(range(50000, score["total_cycles"] + 1, 50000)),
            "Missing scan progress")
    for i, p in enumerate(progress):
        require(0 <= p["issued"] - p["returned"] == p["outstanding"] <= 128 * 136
                and 0 <= p["returned"] <= p["issued"] <= count
                and 0 <= p["groups"] * 34 <= p["returned"]
                and 0 <= p["retired"] <= score["ctas"],
                "Inconsistent progress")
        if i:
            require(all(p[k] >= progress[i - 1][k] for k in ("issued", "returned", "groups", "retired")),
                    "Progress went backwards")
        if p["cycle"] <= score["first_issue"]:
            require(p["retired"] == 0, "CTA retired before launch")
        if p["cycle"] > score["retired"]:
            require(p["retired"] == score["ctas"], "Missing CTA after retirement")
        if p["cycle"] >= finish:
            require(p["returned"] == count == p["groups"] * 34, "Incomplete scan at finish")
        elif p["cycle"] <= release:
            require(p["issued"] == 0, "Traffic before release")
        else:
            require(p["issued"] > 0, "No scan progress")


def scan(log, name, score, memory, study=None):
    bind, = records(log, "andante_bind")
    end, = records(log, "andante_done")
    sites = list(records(log, "andante_sm"))
    case = CASES[name]
    frame, groups, phase = case.frame, case.groups, case.phase
    owners, offset, plan = layout(study or case.variant, frame)
    distinct = groups * 34 * owners
    count = groups * 34 * 128
    require((bind["mode"], bind["frame"], bind["groups"], bind["phase"]) ==
            (name, frame, groups, phase), "Unexpected scan settings")
    require(bind.get("held", int(case.held)) == int(case.held), "Wrong CTA gate")
    require(bind["base"] > offset and (bind["base"] - offset) % 128 == 0 and
            bind["limit"] - bind["base"] == distinct * 32, "Invalid scan range")
    require(len(sites) == 128, "Incomplete producer set")
    for i, s in enumerate(sites):
        require((s["sm"], s["skew"]) == (i * 170 // 128, plan[i][0]),
                f"Invalid producer mapping at {i}")
        require(s["issued"] == s["returned"] == groups * 34 and
                s["completed"] == groups and 0 < s["peak"] <= 136, f"Unbalanced DMA at {i}")
        require(min(s["conflicts"], s["full"], s["initial"]) >= 0 and
                s["retries"] == s["conflicts"] + s["full"] and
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
    if case.held:
        require(finish == score["first_issue"], "Isolated scan overlapped a CTA")
    else:
        require(release == score["first_issue"] + phase, "Invalid concurrent release")
    if name == "drain":
        require(score["retired"] < release, "Drain control did not outlive attention")
    check_progress(log, score, release, finish, count)
    totals = {key: sum(s[key] for s in sites) for key in
              ("issued", "returned", "completed", "initial", "recurring", "gaps",
               "retries", "conflicts", "full", "elapsed")}
    summary = dict(end, base=bind["base"], cycles=finish-release, logical_bytes=count*32,
                   outstanding=totals["issued"]-totals["returned"],
                   peak=max(s["peak"] for s in sites), producer_totals=totals,
                   stalled_sites=sum(s["gaps"] > 0 for s in sites),
                   last_gap_group=max(s["last_gap"] for s in sites),
                   drain=finish-release-max(s["skew"]+s["last_reply"] for s in sites))
    return summary, sites


def verify_launch(path, score, name, study, log):
    run = json.loads((path / "run.json").read_text())
    case = CASES[name]
    switches, plan = launch(name, study)
    fields = {"case", "cpus", "command", "app_sha256", "runtime_sha256", "observer_sha256",
              "manifest_sha256", "blocks_sha256"}
    if study:
        fields.add("study")
    # Earlier evidence used built-in launch modes and an optional layout file.
    # Only the new simulator logs the hold flag and requires a complete plan.
    legacy = plan is not None and not re.search(r"^andante_bind .* held=\d+$", log, re.M)
    if legacy:
        switches["ANDANTE_SCAN"] = name
        if study:
            switches["ANDANTE_LAYOUT"] = "layout.txt"
            require((path / "layout.txt").read_text() == description(study, case.frame),
                    "Unexpected archived layout")
    elif plan:
        require((path / "scan.txt").read_text() == plan, "Unexpected scan plan")
        if study:
            require("sectors_sha256" in score, "Missing trace digest")
    if study or (plan and not legacy) or "switches" in score:
        fields.add("switches")
        require(score.get("switches") == switches, "Unexpected runtime switches")
    require(set(run) == fields and all(k in score and score[k] == v for k, v in run.items()),
            "Inconsistent launch settings")
    cpus, cmd = run["cpus"], run["command"]
    require(run["case"] == name and run.get("study") == study and
            len(cpus) == len(set(cpus)) == 8 and all(type(c) is int and c >= 0 for c in cpus)
            and len(cmd) >= 3 and cmd[-1] == str(case.rows) and Path(cmd[-2]).name == "seed-713"
            and Path(cmd[-3]).name == "attention_sim", "Wrong launch or CPU set")
    require(run["manifest_sha256"] == CAPTURE and run["blocks_sha256"] == BLOCKS and
            run["observer_sha256"] == sha(path / "observer.so") and
            all(re.fullmatch("[a-f0-9]{64}", run[k+"_sha256"]) for k in ("app", "runtime")),
            "Unverified replay identity")
    wall = score["wall_seconds"]
    require(0 < wall < 2100 and (path / "wall.txt").read_text().strip() == f"{wall:.3f}",
            "Invalid elapsed time or budget exceeded")


def read_case(directory, native, name, study=None, *, log=None):
    path = directory / (f"{study}-{name}" if study else name)
    require((path / "simulation.exit").read_text().strip() == "0", f"Failed replay {name}")
    score = json.loads((path / "score.json").read_text())
    if log is None:
        log = (path / "simulation.log").read_text()
    verify_launch(path, score, name, study, log)
    rows = CASES[name].rows
    ref = native / f"block-01-q{rows}"
    checked = REFERENCE["score"](path, ref / "bf16.bin", ref / "lse.bin", rows,
                                 shared_word_service=True)
    require(checked["launcher_pass"] and checked["numerics_pass"] and
            all(score[k] == v for k, v in checked.items()) and
            all(score[k+"_sha256"] == sha(path / (k+".bin")) for k in ("bf16", "lse")),
            f"Unverified outputs in {name}")
    result = dict(score, memory=traffic(log))
    if not CASES[name].frame:
        pattern = "^andante_(?!router )" if study else "^andante_"
        require(not re.search(pattern, log, re.M), "Unexpected scan on a control")
    else:
        result["scan"], result["sites"] = scan(log, name, score, result["memory"], study)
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


def timing(native, controls, pairs):
    """Use the same frozen numerical references and block medians for every baseline."""
    path = native / "blocks.jsonl"
    require(sha(path) == BLOCKS, "Unknown timing archive")
    blocks = [json.loads(line) for line in path.read_text().splitlines()]
    blocks = [b for b in blocks if b["rows"] in controls]
    for block in blocks:
        case = controls[block["rows"]]
        for field in ("bf16", "lse"):
            require(block[field] == case[f"native_{field}_sha256"], "Native reference changed")
    predictions = {q: c["active_us"] for q, c in controls.items()}
    return TIMING["score"](predictions, blocks, pairs, absolute_limit_pct=10)


def analyze(directory, native, through="P"):
    names = []
    for step, cases in STEPS.items():
        names.extend(cases)
        if step == through:
            break
    if through == "P":
        names.extend(k for k in OPTIONAL if (directory / k).exists())
    data = {name: read_case(directory, native, name) for name in names}
    require(data["stock1"]["runtime_sha256"] != data["off1"]["runtime_sha256"],
            "Stock and disabled controls use the same library")
    if "drain" in data:
        require(data["drain"]["retired"] == data["stock1"]["retired"],
                "Delayed scan changed attention retirement")
    controls = {}
    base = data["smoke"]["scan"]["base"]
    stock_cases = {}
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
        if not CASES[name].held:
            require(case["first_issue"] == data["stock1"]["first_issue"],
                    f"Different launch latency in {name}")
        if stock:
            stock_cases[rows] = case
        if name.startswith("off"):
            for field in ("ctas", "active_cycles", "total_cycles", "first_issue", "retired", "memory"):
                require(case[field] == original[field], f"Disabled {name} changed {field}")
        if "scan" in case:
            require(case["scan"]["base"] == base, "Different K allocation")
            if CASES[name].held:
                require(case["scan"]["release"] == original["first_issue"], "Unexpected D release")
            elif rows == 85:
                control = {"J": "D", "P": "DP", "H32": "DH32"}[name.removesuffix("-phase")]
                controls[name] = overlap(original, case, data.get(control))
    pairs = []
    if "stock86" in data:
        require(data["stock86"]["cpus"] == data["stock85"]["cpus"], "Wave affinity mismatch")
        pairs.append((85, 86))
    return dict(timing=timing(native, stock_cases, pairs), comparisons=controls, cases=data)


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
