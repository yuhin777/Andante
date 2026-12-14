#!/usr/bin/env python3
"""Check a finite E12 pair and reduce observed counters at a common clock."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import tarfile

from phases import ORDERS, require
from taps import probes


JOIN = """start done status_end preload_bytes read_bytes write_bytes ar_denied aw_denied w_denied
          r_pending b_pending tma0 tma1 l1r0 l1r1 l1w0 l1w1 idx0 idx1 fold0 fold1
          l2_write l2_hit l2_alloc l2_join l2_install l2_fill l2_read_full l2_write_full"""
AXI = "strobe_bytes r_denied b_denied concurrent0 concurrent1"
HART = """fold_start fold_last fold_busy fold_issue fold_live fold_wait fold_merge groups service
          main_while_fold_busy instructions fp_start wide fp4 tma_live window_live mma_live
          waiting smem_blocked gmem_blocked pending exec hazard wb_stall fp_denied idx_start
          mma_accept l1w_wait l1r_wait tma_wait idx_wait fold_wait_store fold_retire"""
STATES = """issue fp_denied hazard wb_stall exec_other available closing_or_idle
            warp_waiting pending smem_blocked gmem_blocked other"""
V2 = """k16 k32 k64 k16_return k32_return k64_return pop end_slice slice_return guard executing
        a_unavailable b_unavailable c_unavailable no_credit queue_not_ready accepted raw_denied
        raw_grant stripe_fill stripe_write copy_denied copy_fire vec_smem_denied vec_smem_grant
        mulmax pack update vec_launch vec_busy vec_done commit smem_mask_bytes tmem_mask_bytes
        d_ack f_write_lanes x_write_lanes warp0 warp1 warp2 warp3 warp4 warp5 warp6 warp7"""
BANKS = ("smem_read", "smem_write", "tmem_read", "tmem_write", "d_grant")


def fields(keys, values):
    keys = keys.split()
    require(len(keys) == len(values), f"bad record for {keys[0]}")
    return dict(zip(keys, map(int, values)))


def hashes(path):
    pairs = (line.split(maxsplit=1) for line in path.read_text().splitlines())
    return {name: sha for sha, name in pairs}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def parse(path, mode):
    launches, active = {}, []
    total = seconds = None
    for line in path.read_text().splitlines():
        words = line.split()
        if not words or words[0] == "PC":
            continue
        kind, name, *data = words
        if kind == "JOIN":
            require(name not in launches, "repeated launch")
            launches[name] = dict(join=fields(JOIN, data), cores=[{}, {}])
        elif kind == "AXI":
            launches[name]["axi"] = fields(AXI, data)
        elif kind in ("HART", "STATE", "V2", "BANK"):
            core = launches[name]["cores"][int(data[0])]
            if kind == "BANK":
                idx = int(data[1])
                require(len(data) == (34 if idx < 2 else 18), "bad bank count")
                core[BANKS[idx]] = list(map(int, data[2:]))
            else:
                core[kind] = fields(dict(HART=HART, STATE=STATES, V2=V2)[kind], data[1:])
        elif kind == "ACTIVITY":
            active.append(dict(item.split("=", 1) for item in [name, *data]))
        elif kind == "TOTAL":
            require(total is None and name == mode, "ambiguous total")
            total, seconds = int(data[0]), float(data[1])
    require(tuple(launches) == ORDERS[mode] and total, "wrong launch sequence or missing total")
    return launches, total, seconds, active


def check_core(core, label, index, history, batches):
    """Count physical padded positions separately from causal useful positions."""
    h, v, state = core["HART"], core["V2"], core["STATE"]
    dots = history == 14336
    native = label.startswith("native")
    folded = label in ("scanA", "mixed")
    rows = [2*index, 2*index+1] if folded else [index, index+2]
    keys = (lambda r: history-3+r) if dots else (lambda r: (history-3+r)//4)
    padded = 2*64*keys(3)
    live = sum(keys(r)*64 for r in rows)
    tiles = 0 if label == "scanA" else (128 if dots else 20*batches)
    k16 = tiles * ((72*64 + 32*128) if dots else (128*64 + 8*128))
    k32 = 0 if dots else tiles*28*128
    expected = {"k16": k16, "k32": k32, "k64": padded if native else 0}
    where = f"{label} core {index}"
    for key, expected_count in expected.items():
        require(v[key] == v[key+"_return"] == expected_count, f"{where} {key} conservation")
    beats = sum(expected.values())
    require(v["end_slice"]*16 == beats and v["end_slice"] == v["slice_return"] == v["pop"],
            f"{where} slice lifecycle")
    require(v["pop"]*8 == v["d_ack"] == sum(core["d_grant"]), f"{where} D ACK")
    require(h["instructions"] == state["issue"] == sum(v[f"warp{i}"] for i in range(8)),
            f"{where} instructions")
    require(h["wide"] == k16 and h["fp4"] == v["k64"] and h["mma_accept"] == v["accepted"],
            f"{where} counter aliases")
    require(v["vec_done"] == v["mulmax"] + v["pack"] + v["update"], f"{where} vector drain")
    if not dots:
        require((v["mulmax"], v["pack"], v["update"]) == (7*tiles, 8*tiles, 8*tiles),
                f"{where} vector operations")
    require(h["fold_issue"] == padded*folded and h["fold_live"] == live*folded, f"{where} Folded live")
    require(h["groups"] == keys(3)//16*folded and h["service"] == h["groups"]*2170,
            f"{where} Folded groups")
    if folded:
        require(h["fold_last"]-h["fold_start"]+1 == h["fold_busy"], f"{where} Folded interval")
    useful64 = 2*live if folded or native else 0
    return Counter(k16_positions=2*k16, k32_positions=2*k32, k64_useful_positions=useful64,
                   k64_padded_positions=2*padded if folded or native else 0,
                   main_tiles=tiles, instructions=h["instructions"], commits=v["commit"],
                   smem_read_bytes=4*sum(core["smem_read"]), smem_write_bytes=v["smem_mask_bytes"],
                   tmem_read_bytes=16*sum(core["tmem_read"]), tmem_write_bytes=v["tmem_mask_bytes"],
                   d_acks=v["d_ack"], direct_grants=v["raw_grant"], direct_copies=v["copy_fire"],
                   vector_commands=v["vec_done"], vector_lane_launches=8*v["vec_launch"],
                   short_guard_stalls=v["guard"], fold_merge=h["fold_merge"], fold_groups=h["groups"])


def inspect_toggle_file(path, total, folded, boundary):
    # The sample immediately before the first non-reset edge has no predecessor.
    expected = {name: width for name, width in probes(folded, boundary)}
    count, ones, transitions = Counter(), 0, 0
    with gzip.open(path, "rt") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            name = row["path"]
            require(count[name] == int(row["packed_bit"]), "gap in packed bus")
            count[name] += 1
            samples, t1, tc, first, last = (int(row[k]) for k in
                ("samples", "ones", "transitions", "first", "last"))
            require(samples == total and 0 <= t1 <= total and 0 <= tc < total, "bad activity")
            require(first ^ last == tc % 2 and tc <= 2*min(t1, total-t1), "impossible transitions")
            require(tc or t1 == first*total, "constant bit duration")
            ones += t1
            transitions += tc
    require(dict(count) == expected, "incorrect activity coverage")
    return dict(signals=len(count), bits=sum(count.values()), ones=ones, transitions=transitions)


def check_activity(files, launches, total, active, mixed, full):
    events, banks, addresses = defaultdict(dict), [], []
    for row in active:
        c = int(row["core"])
        if row["type"] == "bank":
            b = {k: (v if k == "role" else int(v)) for k, v in row.items() if k != "type"}
            r, w, both = b["read"], b["write"], b["simultaneous"]
            require(0 <= both <= min(r, w) and r+w-both <= total, "invalid bank overlap")
            require(0 <= b["write_bits"] <= b["word_bits"]*w, "write mask")
            expected_bytes = b["write_bits"]//8 if b["word_bits"] % 8 == 0 else 0
            require(b["mask_bytes"] == expected_bytes and
                    (b["word_bits"] % 8 or b["write_bits"] % 8 == 0), "mask bytes")
            if b["role"] == "iram":
                require(b["read"] + b["write"] == total and b["write"] == 4096*len(launches),
                        "IRAM preload or idle service")
            banks.append(b)
        elif row["type"] == "event":
            require(row["name"] not in events[c], "duplicate event")
            events[c][row["name"]] = int(row["count"])
        else:
            require(row["type"] == "address", "unknown activity record")
            changes, toggles = int(row["changes"]), int(row["toggles"])
            require(0 <= changes < total and changes <= toggles <= changes*int(row["bits"]),
                    "asynchronous address changes")
            addresses.append(row)
    expected_ports = {(-1, "l2_return", 0, 4), (-1, "l2_payload", 0, 4)}
    expected_ports.update((-1, "l2_tag", p, 9) for p in range(8 if mixed else 6))
    for c in (0, 1):
        expected_ports.update([(c, "xf_rs1", 0, 8), (c, "xf_rs2", 1, 8),
                               (c, "f_rs3", 2, 8), (c, "l1_tag", 0, 6)])
    ports = {(int(a["core"]), a["role"], int(a["port"]), int(a["bits"])) for a in addresses}
    require(ports == expected_ports and len(ports) == len(addresses), "address port coverage")
    require(len(banks) == (188 if mixed else 156), "missing bank")
    require(len({(x["core"], x["role"], x["bank"]) for x in banks}) == len(banks), "duplicate bank")
    e = events[-1]
    require(e["samples"] == total, "window length")
    def charge(what):
        return sum(l["join"][what] for l in launches.values())
    require(e["axi_ar"] == e["axi_r"] == (charge("read_bytes")+charge("preload_bytes"))//64,
            "AXI read closure")
    require(e["axi_aw"] == e["axi_w"] == e["axi_b"] == charge("write_bytes")//64,
            "AXI write closure")
    require(e["axi_w_mask_bytes"] == sum(l["axi"]["strobe_bytes"] for l in launches.values()),
            "AXI strobe mismatch")
    require(e["run_cycles"] == sum(l["run_cycles"] for l in launches.values()), "core window")
    for c in (0, 1):
        x = events[c]
        require(x["vec_slot_acquire"] == x["vec_slot_release"] and
                x["vec_wr_grants"] == x["vec_wr_acks"], "vector ownership or ACK")
        def access(role, field):
            return sum(b[field] for b in banks if b["core"] == c and b["role"] == role)
        if mixed:
            require(x["fold_start"] == x["fold_writer_join"] == 2 and
                    x["fold_writer_lines"] == x["fold_writer_retires"] ==
                    sum(l["cores"][c]["HART"]["fold_retire"] for l in launches.values()),
                    f"core {c} publication")
            require(x["fold_k_fill"] == x["fold_k_release"] and
                    x["fold_split"] == x["fold_mask_feedback"], "Folded release")
            require(access("fold_candidate", "read") ==
                    8*x["fold_split"]+x["fold_copy_read"]+x["fold_export_live"], "candidate reads")
            require(access("fold_candidate", "write") ==
                    x["fold_append"]+x["fold_copy_write"], "candidate writes")
        for role in ("smem", "tmem"):
            for field in ("read", "write"):
                actual = {b["bank"]: b[field] for b in banks if b["core"] == c and b["role"] == role}
                expected = {i: sum(l["cores"][c][role+"_"+field][i] for l in launches.values())
                            for i in range(32 if role == "smem" else 16)}
                require(expected == actual, f"{role} bank {field} mismatch")
            expected = sum(l["cores"][c]["V2"][role+"_mask_bytes"] for l in launches.values())
            require(access(role, "mask_bytes") == expected, role+" byte mask")
    boundary = "smem_same_row" in events[0]
    require(boundary or not full, "missing cluster activity probes")
    per_core = (80 if mixed else 53) + int(boundary)*(3 if mixed else 2)
    require({k: len(v) for k, v in events.items()} == {-1: 20, 0: per_core, 1: per_core},
            "event coverage")
    if boundary:
        for c in (0, 1):
            require(events[c]["smem_same_row"] == events[c]["tmem_same_row"] == 0,
                    "physical SMEM/TMEM conflict")
            if mixed:
                require(events[c]["fold_mask_same_row"] == 0, "Folded mask conflict")
    bits = inspect_toggle_file(files/"activity.tsv.gz", total, mixed, boundary)
    return dict(events=events, banks=banks, async_addresses=addresses, toggles=bits)


def check_programs(folder, inputs):
    with tarfile.open(folder/"programs.tgz", "r:gz") as archive:
        images, mains = {}, set()
        for name in ("nativeA", "nativeB", "scanA", "scanB", "attendA", "attendB", "mixed"):
            image = archive.extractfile(name+"/code.bin").read()
            require(len(image) == 32768 and sha256(image) == inputs[name+"/code.bin"], name)
            images[name] = sha256(image)
            if name.startswith("scan"):
                continue
            table = archive.extractfile(name+"/kernel.nm").read().decode().splitlines()
            start, = [int(line.split()[0], 16)-0x80000000 for line in table if line.endswith(" T csa_attention")]
            # The linker places .attention last. Early diagnostics archived
            # the padded IRAM image. Subsequent builds also keep .attention.
            key = name+"/main.bin"
            main = image[start:]
            if key in inputs:
                main = archive.extractfile(key).read()
                require(sha256(main) == inputs[key] and image[start:].startswith(main), key)
                require(not any(image[start+len(main):]), "unexpected code after Main")
            mains.add(sha256(main))
        require(len(mains) == 1, "consumer differs across launches")
        return dict(code_sha256=images, common_main_sha256=mains.pop(), padded=key not in inputs)


def arm(folder, mode, history, batches):
    launches, total, seconds, active = parse(folder/(mode+".log"), mode)
    mixed = mode == "mixed"
    first, last = (("mixed", "attendB") if mixed else ("nativeA", "nativeB"))
    checks = (folder/(mode+".check")).read_text().strip().splitlines()
    require(checks[-1].startswith("PASS ") and mode in checks[-1], mode+" correctness")
    if history != 14336:
        require(f"Main={8*batches} " in checks[-1] and "checked_masses=1 checked_maploads=1" in checks[-1],
                "missing required CSA probes")
    summary = Counter()
    start = previous = next(iter(launches.values()))["join"]["start"]
    for label, launch in launches.items():
        join, axi = launch["join"], launch["axi"]
        require(join["start"] == previous < join["done"] < join["status_end"], "join order")
        require(join["preload_bytes"] == 32768, "missing program bytes")
        previous = join["status_end"]
        launch["elapsed"] = previous - join["start"]
        for key in ("read_bytes", "write_bytes", "preload_bytes"):
            require(join[key] % 64 == 0, "short AXI line")
            summary[key] += join[key]
        summary["strobe_bytes"] += axi["strobe_bytes"]
        run_clocks = set()
        for c, core in enumerate(launch["cores"]):
            run_clocks.add(sum(core["STATE"].values()))
            summary.update(check_core(core, label, c, history, batches))
        require(len(run_clocks) == 1, "core windows disagree")
        launch["run_cycles"] = run_clocks.pop()
        require(0 < launch["run_cycles"] <= launch["elapsed"], "bad run length")
    require(total == previous == start + sum(l["elapsed"] for l in launches.values()), "time closure")
    summary["transferred_bytes"] = summary["read_bytes"]+summary["preload_bytes"]+summary["write_bytes"]
    summary["active_heads"] = 8*batches
    summary["logical_head_visits"] = 8*(8*batches)*(2048 if history == 14336 else 640)
    summary["physical_kv_visits"] = 8*(2048 if history == 14336 else 640*(batches//2))
    directory = folder/mode
    traces = hashes(directory/"samples.sha256")
    result = dict(ticks=total, configuration=start, completed_A=launches[first]["join"]["status_end"],
                  completed_B=launches[last]["join"]["status_end"], totals=summary, launches=launches,
                  wall_seconds=seconds, checker=checks[-1], raw_sha256=traces)
    if active:
        result["activity"] = check_activity(directory, launches, total, active, mixed, history == 90112)
    return result


def analyze(folder):
    env = dict(item.split("=") for item in (folder/"environment").read_text().splitlines()[-1].split())
    history, batches = int(env["HISTORY"]), int(env["HEAD_BATCHES"])
    inputs = hashes(folder/"inputs.sha256")
    programs = check_programs(folder, inputs)
    pair = {mode: arm(folder, mode, history, batches) for mode in ORDERS}
    native, mixed = pair["native"], pair["mixed"]
    for c in (0, 1):
        for kind in ("main", "masses", "maploads", "loads"):
            key = f"{kind}{c}.bin"
            signature = native["raw_sha256"][key]
            require(signature == mixed["raw_sha256"][key], "unequal Main stream "+key)
            if history != 14336 and kind in ("main", "masses"):
                require(signature == inputs[f"{kind}_expected{c}.bin"], "frozen reference "+key)
    for key in ("k16_positions", "k32_positions", "k64_useful_positions", "k64_padded_positions",
                "direct_grants", "direct_copies", "vector_commands", "main_tiles"):
        require(native["totals"][key] == mixed["totals"][key], "unequal workload "+key)
    require(native["configuration"] == mixed["configuration"], "different common configuration")
    full = history == 90112 and batches == 8
    if full:
        require(all("activity" in a for a in pair.values()), "full run requires both activity windows")
    measurements = dict(native_over_andante=native["ticks"]/mixed["ticks"],
                        saved_ticks=native["ticks"]-mixed["ticks"])
    if full:
        measurements["finite_rows_per_tick"] = {k: 8/v["ticks"] for k, v in pair.items()}
    return dict(scope="full CSA" if full else "diagnostic", environment=env, programs=programs,
                input_sha256=inputs, arms=pair, common_clock=measurements)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    print(json.dumps(analyze(parser.parse_args().evidence), indent=2))
