#!/usr/bin/env python3
"""Check a finite E12 pair and reduce observed counters at a common clock."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
from itertools import groupby
import json
from pathlib import Path
import re
import struct
import sys
import tarfile

from phases import ORDERS, launch_order, read, require, symbol_aliases

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'openbpu4/sim'))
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
    result = {}
    for line in path.read_text().splitlines():
        sha, name = line.split(maxsplit=1)
        require(name not in result and re.fullmatch("[0-9a-f]{64}", sha), f"bad digest entry {name}")
        result[name] = sha
    return result


def check_streams(traces, resident=False):
    # A pair of equally truncated manifests would otherwise compare equal.
    kinds = ("copies", "dots", "ids", "loads", "main", "maploads", "masses", "ranks")
    expected = {f"{name}{c}.bin" for name in kinds for c in (0, 1)} | {"output.bin"}
    if resident:
        expected.update(("scores0.bin", "scores1.bin"))
    require(set(traces) == expected, "raw stream manifest")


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
    require(tuple(launches) == launch_order(mode) and total, "wrong launch sequence or missing total")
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
    # One Native 64-key panel issues 8 octets x 8 K64 commands, then
    # commits once. Main uses one QK commit and one per PV group.
    panels = 2*(keys(3)//64) if native else 0
    commands = panels*64 + tiles*(72+32 if dots else 128+28+8)
    commits = panels + tiles*(2 if dots else 9)
    require(v["accepted"] == commands and v["commit"] == commits, f"{where} MMA or commit count")
    require(v["vec_done"] == v["mulmax"] + v["pack"] + v["update"], f"{where} vector drain")
    vectors = (0, tiles, 0) if dots else (7*tiles, 8*tiles, 8*tiles)
    require((v["mulmax"], v["pack"], v["update"]) == vectors, f"{where} vector operations")
    require(h["fold_issue"] == padded*folded and h["fold_live"] == live*folded, f"{where} Folded live")
    require(h["groups"] == keys(3)//16*folded and h["service"] == h["groups"]*2104,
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


def check_tag_sram(bank, events, total):
    """Reconcile the single 1RW port over a drained E12 window."""
    require((bank["core"], bank["bank"], bank["word_bits"], bank["async_ports"]) == (-1, 0, 196, 0),
            "L2 tag SRAM geometry")
    require(not bank["simultaneous"] and bank["write_bits"] == 49 * bank["write"],
            "L2 tag 1RW port or mask")
    tag = {k.removeprefix("l2_tag_"): v for k, v in events.items() if k.startswith("l2_tag_")}
    names = """read write issue_read issue_install deferred_install deferred deferred_read
               direct_write deferred_write patch_live patch_commit"""
    require(set(tag) == set(names.split()) and all(0 <= v <= total for v in tag.values()),
            "L2 tag event coverage")
    require(bank["read"] == tag["read"] == tag["issue_read"] == events["l2_accept"] ==
            sum(events[k] for k in ("l2_read_hit", "l2_alloc", "l2_join", "l2_write")),
            "L2 tag admission or retirement")
    # An installation can coincide with a new lookup or replace a pending
    # update on the same edge the older update reaches the SRAM.
    require(bank["write"] == tag["write"] == events["l2_install"] ==
            tag["direct_write"] + tag["deferred_write"], "L2 tag installation")
    require(tag["deferred_write"] == tag["issue_install"] + tag["deferred_install"] and
            tag["deferred"] == tag["deferred_read"] + tag["deferred_write"] and
            tag["deferred_read"] + tag["issue_install"] <= tag["read"], "L2 tag deferral")
    require(tag["patch_commit"] <= min(tag["patch_live"], tag["read"]), "L2 tag patch")


def check_folded_banks(core, banks, x):
    """Reconcile physical transactions over a complete, drained E12 window."""
    def lanes(role, count, width, grain):
        rows = [b for b in banks if b["core"] == core and b["role"] == role]
        require({b["bank"] for b in rows} == set(range(count)) and
                all(b["word_bits"] == width and b["write_bits"] == grain*b["write"] and
                    b["async_ports"] == 0 and (role == "fold_mask" or not b["simultaneous"])
                    for b in rows), f"core {core} {role} bank geometry or access")
        return rows

    # A live even key accounts for a paired read, even if issued second.
    # Archived single-key traces have no even-key counter.
    paired = "fold_even_live" in x
    live, programmed = x["fold_score_live"], x["fold_q_scale"]
    require(live == x["fold_mul"] + x["fold_fma"] and
            programmed == x["fold_q_weight"] and 18*programmed == 16*x["fold_q_lines"],
            "Folded score or Q programming")
    reads = x["fold_even_live"] if paired else live
    require(reads <= live <= 2*reads, "Folded live key coverage")
    q = lanes("fold_q", 4, 128, 128)
    meta, = lanes("fold_meta", 1, 64, 32)
    require(all(b["read"] == reads and b["write"] == programmed for b in q) and
            meta["read"] == reads and meta["write"] == 2*programmed, "Folded Q or metadata access")
    keys = lanes("fold_k", 2, 512, 512)
    groups = x["fold_k_fill"]
    require(groups == x["fold_k_release"] and
            sum(b["write"] for b in keys) == 17*groups and
            sum(b["read"] for b in keys) == 3*(8 if paired else 16)*groups, "Folded K slot access")

    candidates = lanes("fold_candidate", 8, 51, 51)
    splits = x["fold_split"]
    require(all(b["read"] >= splits for b in candidates) and
            sum(b["read"] for b in candidates) ==
            8*splits + x["fold_copy_read"] + x["fold_export_live"], "candidate reads")
    require(sum(b["write"] for b in candidates) == x["fold_append"] + x["fold_copy_write"],
            "candidate writes")
    # Each of the 32 split passes per merge has one read without feedback.
    mask, = lanes("fold_mask", 1, 16, 16)
    require(mask["read"] == mask["write"] == splits == x["fold_mask_feedback"] and
            mask["simultaneous"] + 32*x["fold_merge_start"] == splits and
            0 <= x["fold_split_high"] <= x["fold_split_active"] <= 8*splits, "Folded split masks")


def check_activity(files, launches, total, active, enabled, full, rf=(8, 64), *, idle=False):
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
                    "address changes")
            addresses.append(row)
    expected_ports = {(-1, "l2_return", 0, 4), (-1, "l2_payload", 0, 4)}
    tags = [b for b in banks if b["role"] in ("l2tag", "l2_tag")]
    sync = any(b["role"] == "l2tag" for b in tags)
    if sync:
        require(len(tags) == 1, "L2 tag SRAM count")
        check_tag_sram(tags[0], events[-1], total)
        expected_ports.add((-1, "l2tag", 0, 9))
    else:
        # Earlier captures used four asynchronous ways with a common probe count.
        require(len(tags) == 4 and {(b["core"], b["bank"], b["word_bits"]) for b in tags}
                == {(-1, way, 49) for way in range(4)}, "L2 tag way coverage")
        require(all(b["read"] == 0 and b["write_bits"] == 49*b["write"] for b in tags),
                "L2 tag access counts")
        tag_ports = tags[0]["async_ports"]
        require(tag_ports in ((1, 5, 8) if enabled else (1, 3, 5, 6)) and
                all(b["async_ports"] == tag_ports for b in tags), "L2 tag probe coverage")
        expected_ports.update((-1, "l2_tag", p, 9) for p in range(tag_ports))
    for c in (0, 1):
        expected_ports.update([(c, "xf_rs1", 0, rf[0]), (c, "xf_rs2", 1, rf[0]),
                               (c, "f_rs3", 2, rf[0]), (c, "l1_tag", 0, 6)])
        for role, width in (("x_rf", 64), ("f_rf", rf[1])):
            lanes = [b for b in banks if b["core"] == c and b["role"] == role]
            require({b["bank"] for b in lanes} == set(range(8)) and
                    all(b["word_bits"] == width and b["write_bits"] == width*b["write"]
                        for b in lanes), f"{role} physical width")
    ports = {(int(a["core"]), a["role"], int(a["port"]), int(a["bits"])) for a in addresses}
    require(ports == expected_ports and len(ports) == len(addresses), "address port coverage")
    require(len(banks) == (184 if enabled else 152) + len(tags), "missing bank")
    require(len({(x["core"], x["role"], x["bank"]) for x in banks}) == len(banks), "duplicate bank")
    e = events[-1]
    require(e["samples"] == total, "window length")
    def charge(what):
        return sum(l["join"][what] for l in launches.values())
    if sync:
        require(e["l2_accept"] == sum(charge(port+str(c)) for c in (0, 1)
                                      for port in ("tma", "l1r", "l1w", "idx", "fold")) and
                e["l2_install"] == charge("l2_install"), "L2 tag request or fill totals")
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
        if enabled:
            if idle:
                require(not any(v for k, v in x.items() if k.startswith("fold_")),
                        "unexpected Folded activity while idle")
                require(not any(b["read"] or b["write"] for b in banks
                                if b["core"] == c and b["role"].startswith("fold_")),
                        "unexpected Folded bank access while idle")
            require(x["fold_start"] == x["fold_writer_join"] == (0 if idle else 2) and
                    x["fold_writer_lines"] == x["fold_writer_retires"] ==
                    sum(l["cores"][c]["HART"]["fold_retire"] for l in launches.values()),
                    f"core {c} publication")
            for event, field in (("fold_score_issue", "fold_issue"), ("fold_score_live", "fold_live"),
                                 ("fold_k_fill", "groups")):
                require(x[event] == sum(l["cores"][c]["HART"][field] for l in launches.values()),
                        f"core {c} {event} launch total")
            check_folded_banks(c, banks, x)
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
    paired = "fold_even_live" in events[0]
    require(paired == ("fold_even_live" in events[1]) and (enabled or not paired),
            "inconsistent Folded key counters")
    per_core = (80 + int(paired) if enabled else 53) + int(boundary)*(3 if enabled else 2)
    require({k: len(v) for k, v in events.items()} == {-1: 31 if sync else 20, 0: per_core, 1: per_core},
            "event coverage")
    if boundary:
        for c in (0, 1):
            require(events[c]["smem_same_row"] == events[c]["tmem_same_row"] == 0,
                    "physical SMEM/TMEM conflict")
            if enabled:
                require(events[c]["fold_mask_same_row"] == 0, "Folded mask conflict")
    bits = inspect_toggle_file(files/"activity.tsv.gz", total, enabled, boundary)
    result = dict(events=events, banks=banks, async_addresses=addresses, toggles=bits)
    if sync:
        result["sync_addresses"] = [a for a in addresses if a["role"] == "l2tag"]
        result["async_addresses"] = [a for a in addresses if a["role"] != "l2tag"]
    return result


def check_schedule(main, table, schedule):
    """Verify explicit CSA options against the linked code, including the exponent loop."""
    symbols = {x.split()[2] for x in table if " T csa_" in x}
    require(("csa_qk_join" in symbols) == (schedule in ("overlap", "combined")) and
            ("csa_next_map" in symbols) == (schedule in ("map", "combined")),
            "CSA schedule markers")
    # The unrolled mass code has either four quartets or two octets.
    # Ignore scalar conversions and register selection, but check every
    # run of adjacent FCVT.W.S instructions with RNE.
    conversions = (word & 0xfff0707f == 0xc0000053 for word, in struct.iter_unpack("<I", main))
    runs = [sum(group) for match, group in groupby(conversions) if match]
    expected = [8, 8] if schedule in ("exp8", "combined") else [4]*4
    require(schedule in ("reference", "exp8", "map", "overlap", "combined") and
            [n for n in runs if n > 1] == expected, "CSA exponent schedule")


def check_programs(folder, inputs, schedule=None, archive_name="programs.tgz"):
    with tarfile.open(folder/archive_name, "r:gz") as archive:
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
            if schedule is not None:
                check_schedule(main, table, schedule)
            mains.add(sha256(main))
        require(len(mains) == 1, "consumer differs across launches")
        return dict(code_sha256=images, common_main_sha256=mains.pop(), padded=key not in inputs)


def check_publication(launch, label, index, history, pcs):
    """A and B are independent. Neither launch may borrow the other's writer retirements."""
    h, join = launch["cores"][index]["HART"], launch["join"]
    # The wrapper stays in EXECUTE from the end of preload until done.
    # STATE counts each of those edges once, including the final one.
    done = join["done"]
    first = done - sum(launch["cores"][index]["STATE"].values())
    where = f"{label} core {index}"
    folded = label in ("scanA", "mixed")
    # Two rows per core. Each line contains sixteen 32-bit IDs.
    lines = 2*(2048 if history == 14336 else 512)//16 if folded else 0
    require(h["idx_start"] == int(folded) and h["fold_retire"] == join[f"fold{index}"] == lines,
            f"{where} Folded publication")
    if folded:
        submit = pcs[0 if label == "scanA" else 2, "submit"]
        require(submit and first <= submit[0].tick <= submit[-1].tick < h["fold_start"] <=
                h["fold_last"] < done, f"{where} Folded execution outside launch")
    else:
        require(h["fold_busy"] == 0, f"{where} unexpected Folded work")
    if label != "scanA":
        # arm() checks that start equals the previous checked status end.
        # This bounds reload A after scan A and reload B after the mixed join.
        begin = pcs[0, "native" if label.startswith("native") else "reload"]
        end = pcs[0, "row_done"]
        require(len(begin) == len(end) == 2 and first <= begin[0].tick < end[0].tick <
                begin[1].tick < end[1].tick < done, f"{where} consumer outside launch")
    require(all(first <= edge.tick < done for events in pcs.values() for edge in events),
            f"{where} PC outside execution")


def service(folder, mode):
    env = dict(item.split("=") for item in (folder/"environment").read_text().splitlines()[-1].split())
    keys = {"RF_ADDR_BITS", "F_WORD_BITS", "OB4_CORE_PS", "AXI_SLOT_PS"}
    require(not keys.intersection(env) or keys.issubset(env), "incomplete service metadata")
    rf = int(env.get("RF_ADDR_BITS", 8)), int(env.get("F_WORD_BITS", 64))
    require(rf in ((7, 32), (8, 64)), "unknown register profile")
    ps = int(env.get("OB4_CORE_PS", 5000))
    require(ps in (2000, 2500, 3333, 5000) and int(env.get("AXI_SLOT_PS", 5000)) == 5000,
            "invalid AXI service settings")
    records = [x.split() for x in (folder/(mode+".log")).read_text().splitlines()
               if x.startswith("SERVICE ")]
    require(len(records) == int(ps != 5000), "missing or unexpected service record")
    if records:
        require(records[0] == ["SERVICE", mode, f"core_ps={ps}", "slot_ps=5000",
                               "deadline_ticks=80000000"],
                "clock metadata mismatch")
    return rf, ps


def arm(folder, mode, history, batches):
    rf, ps = service(folder, mode)
    log = folder/(mode+".log")
    launches, total, seconds, active = parse(log, mode)
    resident = mode in ("resident", "resident_idle")
    idle = mode in ("idle", "resident_idle")
    if resident or idle:
        require(history == 24576 and batches in (2, 4) and rf == (7, 32), "Native control profile")
    archive_name = "resident-programs.tgz" if resident else "programs.tgz"
    pcs, _, _ = read(log, symbol_aliases(folder, archive_name))
    mixed = mode == "mixed"
    first, last = (("mixed", "attendB") if mixed else ("nativeA", "nativeB"))
    checks = (folder/(mode+".check")).read_text().strip().splitlines()
    require(checks[-1].startswith("PASS ") and mode in checks[-1], mode+" correctness")
    if resident or idle:
        require(checks[-1].startswith(f"PASS {mode} {history} A+B rows=8 H=64 D=128 k=512 "),
                "Native control checker mode")
    if history != 14336:
        require(f"Main={8*batches} " in checks[-1] and "checked_masses=1 checked_maploads=1" in checks[-1],
                "missing required CSA probes")
    summary = Counter()
    start = previous = next(iter(launches.values()))["join"]["start"]
    for label, launch in launches.items():
        join, axi = launch["join"], launch["axi"]
        require(join["start"] == previous < join["done"] < join["status_end"], "join order")
        require(join["preload_bytes"] == 32768, "missing program bytes")
        if idle:
            require(not any(join[key] for key in ("idx0", "idx1", "fold0", "fold1")) and
                    not (axi["concurrent0"] or axi["concurrent1"]), "unexpected index transfer while idle")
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
            check_publication(launch, label, c, history, pcs[label][c])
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
    check_streams(traces, resident)
    result = dict(ticks=total, configuration=start, completed_A=launches[first]["join"]["status_end"],
                  completed_B=launches[last]["join"]["status_end"], totals=summary, launches=launches,
                  wall_seconds=seconds, checker=checks[-1], raw_sha256=traces)
    if rf == (7, 32):
        require(active, "missing attention activity counters")
        result["simulated_time_ps"] = total * ps
        result["issue_per_core_tick"] = [
            sum(l["cores"][c]["STATE"]["issue"] for l in launches.values()) /
            sum(l["run_cycles"] for l in launches.values()) for c in (0, 1)]
    if active:
        result["activity"] = check_activity(directory, launches, total, active, mixed or idle,
                                            history == 90112 or resident or idle, rf, idle=idle)
    return result


def profile(env):
    history, batches = int(env["HISTORY"]), int(env["HEAD_BATCHES"])
    dots = history == 14336
    require(history in (14336, 24576, 90112) and int(env.get("DOTS3", dots)) == int(dots)
            and batches in ((1,) if dots else (2, 4, 8)), "invalid workload profile")
    return history, batches


def check_dots3(folder, inputs, pair):
    """Mirror the per-core stream names used by dots3/fixture.cpp."""
    expected = hashes(folder/"dots3-inputs.sha256")
    require(expected["input.bin"] == inputs["input.bin"], "BF16 input image")
    for mode, arm_data in pair.items():
        native = mode == "native"
        prefix = "native-" if native else "folded-"
        for kind in ("main", "masses", "maploads", "loads", "ids" if native else "ranks", "dots", "copies"):
            for c in (0, 1):
                key = f"{kind}{c}.bin"
                oracle = (prefix if kind in ("dots", "copies") else "") + key
                require(arm_data["raw_sha256"][key] == expected["expected/"+oracle],
                        f"{mode} frozen BF16 {key}")


def analyze(folder):
    env = dict(item.split("=") for item in (folder/"environment").read_text().splitlines()[-1].split())
    history, batches = profile(env)
    inputs = hashes(folder/"inputs.sha256")
    schedule = env.get("CSA_SCHEDULE")
    if history == 14336:
        require(schedule in (None, "reference"), "CSA option on BF16 run")
        schedule = None
    programs = check_programs(folder, inputs, schedule)
    pair = {mode: arm(folder, mode, history, batches) for mode in ORDERS}
    if history == 14336:
        check_dots3(folder, inputs, pair)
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
