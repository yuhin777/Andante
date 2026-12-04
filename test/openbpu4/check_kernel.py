#!/usr/bin/env python3
"""Verify architectural retirement and transaction edges from the same run."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

from kernel import BASE, fp32, product, result


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_c_dependencies(accepts, retires, transactions):
    # Resolve recycled physical records to the specific accepted command.
    acknowledgements = [dict() for _ in accepts]
    reads = [dict() for _ in accepts]
    for kind, cycle, fields in transactions:
        record = int(fields["id"])
        owners = [i for i, (start, tag) in enumerate(accepts)
                  if tag == record and start <= cycle <= retires[i][0]]
        require(len(owners) == 1, f"{kind} at {cycle} has no unique owner for record {record}")
        command = owners[0]
        bank = int(fields["bank"])
        row = bank % 8
        if kind == "ACK":
            output = acknowledgements[command]
            block = int(fields["slice"])
            expected_bank = (((block >> 4) ^ block) & 1)*8 + int(fields["row"])
            require(bank == expected_bank, f"wrong D ACK bank for slice {block}, row {row}")
        else:
            output = reads[command]
            # D is at column zero. Invert the physical bank and word address.
            group, column_pair = divmod(int(fields["addr"]), 64)
            block = 16*group + 2*column_pair + ((bank // 8) ^ (group & 1))
            require(column_pair < 8, f"C read outside D tile at cycle {cycle}")
        require((block, row) not in output, f"duplicate {kind} command {command}, {block}/{row}")
        output[block, row] = cycle

    expected = {(block, row) for block in range(64) for row in range(8)}
    live_reads = []
    for command, ack in enumerate(acknowledgements):
        require(ack.keys() == expected, f"command {command} incomplete D ACK coverage")
        if command not in (1, 3):
            require(not reads[command], f"overwrite command {command} read C")
            continue
        require(reads[command].keys() == expected, f"command {command} incomplete C grant coverage")
        producer = acknowledgements[command-1]
        for block in range(64):
            last_ack = max(producer[block, row] for row in range(8))
            first_read = min(reads[command][block, row] for row in range(8))
            require(last_ack < first_read,
                    f"command {command} slice {block}: first C grant {first_read}, last D ACK {last_ack}")
        live_reads.append(sum(edge < retires[command-1][0] for edge in reads[command].values()))
    require(all(live_reads), "no C grant observed while the preceding command was live")
    print(f"PASS 2560 D write ACKs, 1024 dependent C read grants, "
          f"{live_reads} grants while the respective producer was live")


def check_overlap(timeline, arrivals, done, begins, ends, records, held, transactions):
    first_batch = ["first", "accumulate"]
    probe = ["probe_first", "probe_second", "overwrite"]
    for names, first_done in ((first_batch, done[0]), (probe[:2], done[2])):
        earlier, younger = names
        require(arrivals[earlier] < arrivals[younger] < first_done and
                timeline[earlier] < timeline[younger] < first_done,
                f"{younger} accepted at {arrivals[younger]}, retired at {timeline[younger]}, "
                f"oldest completion at {first_done}")
    require(begins[0][0] < arrivals["first"] and
            done[1] < arrivals["sum_wait"] <= timeline["sum_wait"] < timeline["sum_column0"] and
            timeline["sum_copy63"] < arrivals["probe_first"], "two-panel wait or readback ordering")
    require(arrivals["overwrite"] == done[2]+1 < done[3] < done[4] <
            arrivals["overwrite_wait"] <= timeline["overwrite_wait"] < timeline["overwrite_column0"] and
            timeline["overwrite_copy63"] <= ends[0][0], f"full queue reuse and drain: {done}")
    accepts = records["ACCEPT"]
    retires = records["RETIRE"]
    require([cycle for cycle, _ in accepts] == [arrivals[k] for k in first_batch + probe],
            f"backend accept edges differ from host requests: {accepts}")
    require([cycle for cycle, _ in retires] == done, f"backend retirement edges: {retires}")
    ids = [record for _, record in accepts]
    require(ids == [record for _, record in retires] and ids[0] != ids[1] and
            ids[2] != ids[3] and ids[2] == ids[4], f"record order: {accepts} / {retires}")
    require(held and arrivals["probe_second"] < held[0][0] < done[2],
            f"third request was not held while both records were live: {held[:1]}")
    require(held == [(cycle, 3072, 4096) for cycle in range(held[0][0], done[2]+1)],
            "third launch changed operands, disappeared, or left backpressure early")
    check_c_dependencies(accepts, retires, transactions)
    print(f"PASS OpenBPU4 queue: launch admissions {[arrivals[k] for k in first_batch + probe]}, "
          f"completions {done}, third held {held[0][0]}..{held[-1][0]}, records {ids}; "
          "2048 accumulated and 2048 overwritten FP32 values with dependent copies")


def window_word(lane, slot):
    return (0x9a020000 + slot*0x10100) ^ ((lane << 11) | lane)


def check_windows(timeline, arrivals, trace):
    # Each host PC must own exactly one completed backend transfer. A scalar
    # read selects one column after draining the aligned 16-column window.
    cases = [("store_window", 495, True), ("load_window", 495, False)]
    cases.extend((f"scalar{i}", (495+i) & ~15, False) for i in range(16))
    cases.extend((name, base, False) for name, base in (
        ("load_shifted", 496), ("load_before_release", 495), ("fresh_load", 495)))
    require(len(trace["WIN"]) == len(cases), f"unexpected window request count {len(trace['WIN'])}")
    matched = defaultdict(int)
    for (event, base, store), (request, fields) in zip(cases, trace["WIN"]):
        require(arrivals[event] <= request <= timeline[event] and int(fields["base"]) == base and
                int(fields["store"]) == store, f"{event} window request mismatch at {request}")
        kind = "WDATA" if store else "RDATA"
        beats = [(edge, f) for edge, f in trace[kind] if request <= edge <= timeline[event]]
        require(len(beats) == 16, f"{event} transferred {len(beats)} beats")
        matched[kind] += len(beats)
        for slot, (edge, payload) in enumerate(beats):
            require(request < edge and (slot == 0 or beats[slot-1][0] < edge),
                    f"{event} unordered beat {slot}")
            column = base + slot
            # TMEM contents outside written columns are unspecified at this port.
            # The adapter masks their architectural GET results.
            if event != "fresh_load" and 495 <= column <= 510:
                words = sum(window_word(lane, column-495) << (32*lane) for lane in range(32))
                require(int(payload["data"], 16) == words, f"{event} raw beat {slot} payload")
        if store:
            require(len(trace["WDONE"]) == 1, f"store completions: {trace['WDONE']}")
            complete, status = trace["WDONE"][0]
            require(beats[-1][0] < complete <= timeline[event] and int(status["status"], 16) == 0,
                    "store retired before backend completion or returned an error")
            # Columns 495..510 cover five physical four-cell words per row.
            # Each bank supplies two row halves for every word.
            for bank in range(16):
                grants, acks = ([edge for edge, f in trace[label]
                                 if int(f["mask"], 16) & (1 << bank)]
                                for label in ("WGRANT", "WACK"))
                require(len(grants) == len(acks) == 10 and
                        all(request < grant < ack < complete for grant, ack in zip(grants, acks)),
                        f"bank {bank}: store completion {complete}, grants {grants}, ACKs {acks}")
    require(all(len(trace[kind]) == matched[kind] for kind in ("WDATA", "RDATA")),
            "unexpected backend window beats")
    print("PASS x16 raw lane words: one load request / 16 beats for 512 words; "
          "the same scalar reads used 16 requests / 256 beats")
    print(f"LD16 admission through last GET copy {timeline['get_copy15'] - arrivals['load_window']} "
          f"cycles; scalar READ admission through last copy {timeline['scalar_copy15'] - arrivals['scalar0']}")


def check_mxfp4(timeline, arrivals, records, done, windows):
    from mxfp4 import SCALE_A, SCALE_B, SCALE_WINDOW, scale

    accepted = [edge for edge, _ in records["ACCEPT"]]
    require(accepted == [arrivals["mx_first"], arrivals["mx_acc"]] and len(done) == 2,
            f"MXFP4 backend admissions/completions {accepted}/{done}")
    require(timeline["write_scales"] < accepted[0] < done[0] < arrivals["mx_first_wait"] and
            timeline["mx_partial_copy63"] < accepted[1] < done[1] < arrivals["mx_acc_wait"],
            "MXFP4 scale publication or result read ordering")
    stores = [(edge, f) for edge, f in windows["WIN"] if int(f["store"])]
    require(len(stores) == 1 and int(stores[0][1]["base"]) == SCALE_WINDOW and
            len(windows["WDATA"]) == 16 and len(windows["WDONE"]) == 1,
            "expected one 16-beat scale window store")
    for slot, (edge, payload) in enumerate(windows["WDATA"]):
        kind = {SCALE_A: 0, SCALE_B: 1, SCALE_B+1: 2}.get(SCALE_WINDOW + slot)
        words = [(scale(row, kind) if kind is not None else 0x8383) for row in range(32)]
        packed = sum(word << (32*row) for row, word in enumerate(words))
        require(int(payload["data"], 16) == packed, f"incorrect E8M0 scale payload at {edge}")
    print(f"PASS MXFP4: signed K64 overwrite and accumulation, 4096 Vortex-oracle FP32 values "
          f"and dependent copies; admissions {accepted}, completions {done}")


def check_panel_dma(timeline, arrivals, trace, records, done, begins, ends):
    from panel_dma import LOCAL, SOURCES, panel_bytes

    copies = (("copy_first", 0, 0), ("copy_second", 1, 1), ("copy_third", 2, 0),
              ("copy_probe_first", 0, 1), ("copy_probe_second", 1, 0))
    starts, finishes = trace["CPSTART"], trace["CPDONE"]
    require(len(starts) == len(finishes) == len(copies), f"copy count {starts}/{finishes}")
    require(len(trace["DRAM_READ"]) == 48*len(copies) and
            len(trace["DRAM_BEAT"]) == 384*len(copies) and len(trace["CPWRITE"]) == 24*len(copies),
            "wrong global burst, response beat or scratch write count")
    for (name, panel, buffer), (start, fields), (finish, _) in zip(copies, starts, finishes):
        source, dest, data = SOURCES[panel], LOCAL[buffer], panel_bytes(panel)
        require(start == arrivals[name] <= timeline[name] < finish and
                int(fields["src"], 16) == source and int(fields["dst"], 16) == dest,
                f"{name} start {start}, finish {finish}, descriptor {fields}")
        bursts, beats, writes = ([(c, f) for c, f in trace[k] if start <= c <= finish]
                                 for k in ("DRAM_READ", "DRAM_BEAT", "CPWRITE"))
        require([int(f["addr"], 16) for _, f in bursts] == list(range(source, source+3072, 64)) and
                all(int(f["cmd"]) == 2 for _, f in bursts), f"{name} burst address or type")
        require(len(beats) == 384 and len(writes) == 24, f"{name} short transfer")
        for i, (cycle, beat) in enumerate(beats):
            require(int(beat["addr"], 16) == source + i*8 and
                    int(beat["data"], 16) == int.from_bytes(data[i*8:i*8+8], "little") and
                    bursts[i//8][0] < cycle, f"{name} global response beat {i} at {cycle}")
        for i, (cycle, write) in enumerate(writes):
            require(int(write["line"]) == dest//128 + i and
                    int(write["data"], 16) == int.from_bytes(data[i*128:i*128+128], "little") and
                    beats[i*16+15][0] <= cycle, f"{name} scratch write {i} at {cycle}")
        require(writes[-1][0] == finish, f"{name} completion differs from final physical write")
    require(len(done) == 3 and [edge for edge, _ in records["ACCEPT"]] ==
            [arrivals[key] for key in ("panel_first", "panel_second", "panel_third")],
            f"unexpected MMA admission/completion {records['ACCEPT']}/{done}")
    for i, key in enumerate(("copied_first", "copied_second", "copied_third")):
        require(finishes[i][0] < arrivals[key], f"{key} returned before data reached scratch")
    overlap = []
    concurrent_beats = []
    for i, (edge, record) in enumerate(records["ACCEPT"]):
        issued = [(c, int(f["slice"])) for c, f in trace["DOTISSUE"]
                  if edge < c < done[i] and int(f["id"]) == record]
        require([sl for _, sl in issued] == list(range(64)), f"panel {i} dot issue sequence")
        if i < 2:
            start, finish = starts[i+1][0], finishes[i+1][0]
            overlap.append(sum(start < c < finish for c, _ in issued))
            concurrent_beats.append(sum(issued[0][0] <= c <= issued[-1][0] and start < c <= finish
                                        for c, _ in trace["DRAM_BEAT"]))
    require(all(overlap) and all(concurrent_beats),
            f"copy and dot issue did not overlap: {overlap} issues / {concurrent_beats} bus beats")
    reads = [c for c, f in trace["SMREAD"] if arrivals["panel_first"] <= c <= done[0] and
             0 <= int(f["line"]) < 24]
    overwritten = [c for c, f in trace["CPWRITE"]
                   if starts[2][0] <= c <= finishes[2][0] and int(f["line"]) < 24]
    require(reads and max(reads) < min(overwritten), "low buffer overwritten before last operand fetch")
    held = trace["CPHOLD"]
    require(held and starts[3][0] < held[0][0] < finishes[3][0] and
            [c for c, _ in held] == list(range(held[0][0], starts[4][0])) and
            all(int(f["src"], 16) == SOURCES[1] and int(f["dst"], 16) == 0 for _, f in held) and
            starts[4][0] == finishes[3][0]+1, "second copy did not hold and enter next free edge")
    require(finishes[4][0] < ends[0][0] < begins[1][0] <= timeline["fresh_copy_wait"] < ends[1][0],
            "live copy crossed CTA release")
    print(f"PASS three BF16 panels: 2048 exact accumulated FP32 values and copies; "
          f"{overlap} dot issues and {concurrent_beats} bus beats during the overlap, last low read {max(reads)}, "
          f"first reused low write {min(overwritten)}; five copies / 240 bursts / 1920 beats / 120 lines")


def check_barrier_case(events, image, commits, requests_warp, begins, ends, done, dma, finished, allocations):
    by_event = {event: pc for pc, event in events.items()}
    require(len(begins) == 5 and len(ends) == 2, f"warp allocation or CTA release {begins}/{ends}")
    require(all(i == ends[0][1] and c < ends[0][0] for c, i in begins[:4]) and
            ends[0][0] < begins[4][0] < ends[1][0] < finished[0] and begins[4][1] == ends[1][1],
            f"CTA lifetimes {begins}/{ends}")

    def records(name):
        return commits[by_event[name]]

    def by_warp(name):
        result = defaultdict(list)
        for edge, fields in records(name):
            result[int(fields["warp"])].append((edge, int(fields["data"], 16)))
        return result

    def want_lanes(data, expected, message):
        words = [(data >> (32*lane)) & 0xffffffff for lane in range(32)]
        require(words == expected, f"{message} lane bits {words[:2]} / {expected[:2]}")

    for name in ("start_four", "fresh_start", "fresh_end", "mat4x4"):
        require(len(records(name)) == 1, f"{name} did not retire once")
    # Derive the physical-to-CTA mapping from the architectural TID result.
    mappings = {}
    for warp, values in by_warp("cta_tid").items():
        require(len(values) == 1, f"repeated TID for warp {warp}")
        data = values[0][1]
        first = data & 0xffffffff
        want_lanes(data, list(range(first, first+32)), f"TID warp {warp}")
        require(first in (0, 32, 64, 96), f"TID base {first}")
        for name, expected in (("lane_tid", list(range(32))), ("thread_base", [first]*32)):
            components = by_warp(name)[warp]
            require(len(components) == 1, f"{name} count for warp {warp}")
            want_lanes(components[0][1], expected, f"{name} warp {warp}")
        mappings[warp] = first
    require(set(mappings.values()) == {0, 32, 64, 96}, f"incomplete CTA warp mapping: {mappings}")
    require(len(allocations) == 5 and dict(allocations[:4]) == {w: base//32 for w, base in mappings.items()},
            f"physical allocations disagree with TIDs: {allocations} / {mappings}")
    producer = next(w for w, base in mappings.items() if base == 0)
    consumers = set(mappings) - {producer}
    expect_once_all = ("private_set", "arrive_pair", "private_before", "arrive_again", "private_after", "end_four")
    for name in expect_once_all:
        grouping = by_warp(name)
        require(set(grouping) == set(mappings) and all(len(v) == 1 for v in grouping.values()),
                f"{name} did not retire once per warp")
    for name in ("expect_pair", "bind_copy", "bound_copy", "copy_wait", "bind_mma", "bound_mma", "producer_load"):
        grouping = by_warp(name)
        require(set(grouping) == {producer} and len(grouping[producer]) == 1, f"{name} producer ownership")
        want_lanes(grouping[producer][0][1], [0]*32, name)

    for pc, name in events.items():
        word = image[(pc-BASE)//4]
        for _, fields in commits[pc]:
            require(int(fields["insn"], 16) == word, f"{name}: retired wrong instruction")
            if word & 127 == 0x5b:
                require(int(fields["rd"]) == ((word >> 7) & 31) and int(fields["mask"], 16) == 0xffffffff,
                        f"{name}: wrong destination or mask")
        if word & 127 == 0x5b:
            # One accepted request per architectural instruction, including each retry of TEST.
            encoded_op = ((word >> 25) << 3) | ((word >> 12) & 7)
            requests = defaultdict(list)
            for edge, op, warp in requests_warp[pc]:
                require(op == encoded_op, f"{name} request opcode")
                requests[warp].append(edge)
            outcomes = by_warp(name)
            require(set(outcomes) == set(requests) and all(len(v) == len(requests[w]) for w, v in outcomes.items()),
                    f"{name}: request/retirement count by warp")
            for w, v in outcomes.items():
                require(all(req <= wb for req, (wb, _) in zip(requests[w], v)), f"{name}: status before request")
    require(len(done) == 1 and len(dma["CPDONE"]) == 1, f"expected one bound MMA and copy, got {done}/{dma['CPDONE']}")
    tags = [(edge, int(f["op"]), int(f["warp"]), int(f["tag"], 16)) for edge, f in dma["TAG"]]
    expected_tags = [(requests_warp[by_event[k]][0][0], op, producer, 8)
                     for k, op in (("bound_copy", 8), ("bound_mma", 1))]
    require(tags == expected_tags, f"one-shot slot-zero tags: {tags}")
    credits = [(edge, int(f["op"]), int(f["slot"])) for edge, f in dma["CREDIT"]]
    require(credits == [(dma["CPDONE"][0][0], 8, 0), (done[0], 1, 0)], f"raw slot credits: {credits}")
    expected_phase_changes = []
    readback_values = 0
    for warp, base in mappings.items():
        private = [1000+base+lane for lane in range(32)]
        want_lanes(by_warp("private_before")[warp][0][1], private, "SET preserved through phase")
        expected_after = [result(lane, 0) for lane in range(32)] if warp == producer else private
        want_lanes(by_warp("private_after")[warp][0][1], expected_after, "sibling LD clobbered slots")
        want_lanes(by_warp("private_set")[warp][0][1], [0]*32, "SET warp status")
        for column in range(64):
            expected = [result(row, column) for row in range(32)]
            for suffix in ("column", "copy"):
                name = f"barrier_d_{suffix}{column}"
                values = by_warp(name)[warp]
                require(len(values) == 1, f"{name} count warp {warp}")
                want_lanes(values[0][1], expected, f"{name} warp {warp}")
            readback_values += len(expected)
    phases = [(0, "arrive_pair", "test_pair", [done[0], dma["CPDONE"][0][0]]),
              (1, "arrive_again", "test_again", [])]
    for phase, phasesel, test, extra in phases:
        arrivals = requests_warp[by_event[phasesel]]
        transition = max([edge for edge, _, _ in arrivals] + extra)
        expected_phase_changes.append((transition + 1, 1 - phase))
        pending_consumers = set()
        for warp, values in by_warp(phasesel).items():
            want_lanes(values[0][1], [phase]*32, f"{phasesel}: warp {warp} preedge phase")
        for warp in mappings:
            tests = [c for c, _, w in requests_warp[by_event[test]] if w == warp]
            results = by_warp(test)[warp]
            require(tests and tests[-1] > transition, f"{test}: warp {warp} did not observe phase")
            for i, (edge, (_, data)) in enumerate(zip(tests, results)):
                changed = int(edge > transition)
                want_lanes(data, [changed]*32, f"{test}: warp {warp} edge {edge}, phase edge {transition}")
                require(changed == int(i + 1 == len(tests)), "poll exited early or kept polling after change")
                if not changed and warp in consumers:
                    pending_consumers.add(warp)
        if phase == 0:
            require(pending_consumers == consumers, f"consumers missed pending phase {pending_consumers}")
    require([(edge, int(f["bits"], 16)) for edge, f in dma["PHASE"]] == expected_phase_changes,
            f"phase edges do not follow arrivals and raw completions: {dma['PHASE']}")
    for fresh, expected in (("fresh_phase", 0), ("fresh_slot", 0xffffffff), ("fresh_tile", 0xffffffff)):
        values = records(fresh)
        require(len(values) == 1 and begins[4][0] <= values[0][0] <= ends[1][0], f"{fresh} outside fresh CTA")
        want_lanes(int(values[0][1]["data"], 16), [expected]*32, fresh)
    print(f"PASS four physical warps {mappings} and {readback_values} exact D cells with dependent copies; "
          "two bound transactions, two barrier phase changes, private staging and fresh CTA")


def check(build, mode):
    events = {int(pc): event for pc, event in
              json.loads((build / "events.json").read_text()).items()}
    image = [int(word, 16) for word in (build / "kernel.hex").read_text().splitlines()]
    commits = defaultdict(list)
    requests = defaultdict(list)
    requests_warp = defaultdict(list)
    allocations = []
    begins, ends, done, finished = [], [], [], []
    records = defaultdict(list)
    held = []
    transactions = []
    windows = defaultdict(list)
    dma = defaultdict(list)
    for line in (build / "kernel.log").open():
        match = re.search(r"\bOB4_(WB|REQ|DONE|ACCEPT|RETIRE|FULL|ACK|CREAD|WIN|WDATA|RDATA|WDONE|WGRANT|WACK|TAG|CREDIT|PHASE|CPSTART|CPWRITE|CPDONE|CPHOLD|DOTISSUE|SMREAD|DRAM_READ|DRAM_BEAT|CTA_BEGIN|CTA_END|KERNEL_PASS)\b", line)
        if not match:
            continue
        fields = dict(re.findall(r"(\w+)=\s*([0-9a-fA-F]+)", line[match.end():]))
        cycle = int(fields["cycle"])
        kind = match[1]
        if kind == "KERNEL_PASS":
            finished.append(cycle)
        elif kind == "DONE":
            done.append(cycle)
        elif kind in ("ACCEPT", "RETIRE"):
            records[kind].append((cycle, int(fields["id"])))
        elif kind in ("ACK", "CREAD"):
            transactions.append((kind, cycle, fields))
        elif kind in ("WIN", "WDATA", "RDATA", "WDONE", "WGRANT", "WACK"):
            windows[kind].append((cycle, fields))
        elif kind in ("TAG", "CREDIT", "PHASE", "CPSTART", "CPWRITE", "CPDONE", "CPHOLD", "DOTISSUE", "SMREAD", "DRAM_READ", "DRAM_BEAT"):
            dma[kind].append((cycle, fields))
        elif kind == "FULL":
            held.append((cycle, int(fields["a"], 16), int(fields["b"], 16)))
        elif kind == "CTA_BEGIN":
            begins.append((cycle, int(fields["id"])))
            if mode == "barrier":
                allocations.append((int(fields["warp"]), int(fields["ordinal"])))
        elif kind == "CTA_END":
            ends.append((cycle, int(fields["id"])))
        else:
            pc = int(fields["pc"], 16)
            if kind == "REQ":
                require(pc in events, f"unexpected custom request at {pc:x}")
                requests[pc].append((cycle, int(fields["op"])))
                if mode == "barrier":
                    requests_warp[pc].append((cycle, int(fields["op"]), int(fields["warp"])))
            elif pc in events:
                require(int(fields["insn"], 16) == image[(pc-BASE)//4],
                        f"retired wrong instruction at {pc:x}")
                commits[pc].append((cycle, fields))

    require(len(finished) == 1, "program never reached its MAT4X4-dependent success path")
    if mode == "barrier":
        check_barrier_case(events, image, commits, requests_warp, begins, ends, done, dma, finished, allocations)
        return
    if mode == "baseline":
        print(f"PASS OpenBPU3 MAT4X4 packed FP16 result (cycle {finished[0]})")
        return

    begin_ids = [tag for _, tag in begins]
    cta_count = 2 if mode in ("integrated", "window", "dma") else 1
    require(len(begins) == len(ends) == cta_count, f"CTA begins/ends {begins}/{ends}")
    require(begin_ids == [tag for _, tag in ends], f"CTA ownership {begins}/{ends}")
    if cta_count == 2:
        require(begins[0][0] < ends[0][0] < begins[1][0] < ends[1][0],
                "CTA allocation and release overlapped")
    timeline = {}
    arrivals = {}
    for pc, event in events.items():
        require(len(commits[pc]) == 1, f"{event} at {pc:x} retired {len(commits[pc])} times")
        cycle, fields = commits[pc][0]
        timeline[event] = cycle
        data = int(fields["data"], 16)
        lanes = [(data >> (32*i)) & 0xffffffff for i in range(32)]
        require(int(fields["warp"]) == 0, f"wrong physical warp for {event}")
        word = image[(pc-BASE)//4]
        if word & 127 == 0x5b:
            require(len(requests[pc]) == 1, f"{event} at {pc:x} requests {requests[pc]}")
            req_cycle, op = requests[pc][0]
            arrivals[event] = req_cycle
            encoded_op = ((word >> 25) << 3) | ((word >> 12) & 7)
            require(op == encoded_op and req_cycle <= cycle,
                    f"{event} request metadata or ordering at {pc:x}")
            require(int(fields["rd"]) == (word >> 7) & 31, f"wrong destination for {event}")
        if event in ("start", "start2", "nested_start", "end", "end2", "mat4x4"):
            continue
        require(int(fields["mask"], 16) == 0xffffffff, f"{event} mask {fields['mask']}")
        if event == "tid":
            expected = list(range(32))
        elif event.startswith("attention_"):
            _, op, index, *_ = event.split("_")
            results = {
                "min": (0xff800000, 0xc0400000, 0x80000000, 0x80000000,
                        0x3fa00000, 0x3fa00000, 0x7fc00000),
                "max": (0x41880000, 0xbf400000, 0, 0,
                        0x3fa00000, 0x3fa00000, 0x7fc00000),
                "cancelrne": (0,),
                "cancelrdn": (0x80000000,),
                "sub": (0xbf1e6455, 0x3f1e6455, 0x3f1e6455, 0xbf3504f3),
            }
            expected = [results[op][int(index)]] * 32
        elif event.startswith("fma_"):
            if event.startswith("fma_zero_infinity"):
                expected = [0x7fc00000] * 32
            elif event.startswith("fma_mixed"):
                expected = [fp32(6.5 if lane % 2 else 0.5) for lane in range(32)]
            else:
                expected = [fp32(0.5)] * 32
        elif event == "independent":
            expected = list(range(73, 105))
        elif tile_word := re.fullmatch(r"(?:column|copy)(\d+)", event):
            column = int(tile_word[1])
            expected = [result(row, column) for row in range(32)]
        elif re.fullmatch(r"(sum|overwrite)_(column|copy)\d+", event):
            column = int(re.search(r"\d+$", event)[0])
            expected = [fp32(product(row, column, 1) +
                             (product(row, column, 0) if event.startswith("sum_") else 0))
                        for row in range(32)]
        elif mode == "d-base" and (tile := re.fullmatch(
                r"(low_initial|high_initial|low_final|high_final)_(column|copy)(\d+)", event)):
            column = int(tile[3])
            # Coefficients count the appearances of each distinct K panel.
            weights = {"low_initial": (1, 0), "high_initial": (0, 1),
                       "low_final": (1, 1), "high_final": (0, 2)}
            low, high = weights[tile[1]]
            expected = [fp32(low*product(row, column, 0) + high*product(row, column, 1))
                        for row in range(32)]
        elif mode == "dma" and (tile := re.fullmatch(r"dma_sum_(column|copy)(\d+)", event)):
            column = int(tile[2])
            expected = [fp32(sum(product(row, column, panel) for panel in range(3)))
                        for row in range(32)]
        elif mode == "mx" and (tile := re.fullmatch(r"mx_(partial|final)_(column|copy)(\d+)", event)):
            from mxfp4 import expected as mx_expected
            expected = [mx_expected(row, int(tile[3]), tile[1] == "final") for row in range(32)]
        elif mode == "window" and (slot := re.fullmatch(r"(get|scalar)(_copy)?(\d+)", event)):
            expected = [window_word(lane, int(slot[3])) for lane in range(32)]
        elif event in ("get_divergent", "get_mixed_range"):
            expected = [window_word(lane, lane%16) if event == "get_divergent" or lane < 16
                        else 0xffffffff for lane in range(32)]
        elif event.startswith("shifted"):
            slot = int(event.removeprefix("shifted"))
            expected = [window_word(lane, slot+1) if slot < 15 else 0xffffffff for lane in range(32)]
        elif event == "fresh_read" or event.startswith("invalid_"):
            expected = [0xffffffff] * 32
        else:
            expected = [0] * 32
        for lane, (observed, want) in enumerate(zip(lanes, expected)):
            require(observed == want,
                    f"{event} lane {lane} cycle {cycle}: got {observed:08x}, expected {want:08x}")

    if mode == "dma":
        check_panel_dma(timeline, arrivals, dma, records, done, begins, ends)
        return
    if mode == "mx":
        check_mxfp4(timeline, arrivals, records, done, windows)
        return
    if mode == "attention-arithmetic":
        print("PASS FP32 extrema and subtraction on all lanes and dependent copies")
        return
    if mode == "fma-zero":
        print("PASS FP32 fused multiply-add: signed zero, mixed lanes and zero times infinity")
        return
    if mode == "window":
        require(not records["ACCEPT"] and not done, "unexpected MMA for window transfer")
        check_windows(timeline, arrivals, windows)
        return
    if mode == "d-base":
        launches = ("low_first", "high_first", "low_acc", "high_acc")
        require([edge for edge, _ in records["ACCEPT"]] == [arrivals[k] for k in launches],
                f"wrong backend admissions: {records['ACCEPT']}")
        require(len(done) == 4 and done == [edge for edge, _ in records["RETIRE"]],
                f"wrong backend completions: {done}")
        require(arrivals["high_first"] < done[0] < done[1] < arrivals["placement_wait"] and
                arrivals["high_acc"] < done[2] < done[3] < arrivals["accum_wait"] and
                timeline["low_final_copy63"] < ends[0][0], f"tile wait or CTA ordering: {done}")
        print("PASS D=4 and D=448: 8192 FP32 values and dependent copies, "
              "eight rejected requests, four backend completions")
        return
    if mode == "queue":
        require(len(done) == 5, f"expected five backend completions, got {done}")
        check_overlap(timeline, arrivals, done, begins, ends, records, held, transactions)
        return
    require(len(done) == 3, f"expected one backend completion per MMA, got {done}")
    if mode == "cross-k":
        require(begins[0][0] <= timeline["first"] < done[0] < timeline["first_wait"] <
                timeline["accumulate"] < done[1] < timeline["sum_wait"] <
                timeline["sum_column0"] <= timeline["sum_copy63"] < timeline["overwrite"] <
                done[2] < timeline["overwrite_wait"] < timeline["overwrite_column0"] <=
                timeline["overwrite_copy63"] <= ends[0][0], f"cross-K ordering: {done}")
        print("PASS OpenBPU4 cross-K: 48 warp stores, 2048 accumulated FP32 values and "
              "2048 overwritten FP32 values, including dependent copies")
        print(f"launch WB {timeline['first']}/{timeline['accumulate']}/{timeline['overwrite']}, "
              f"backend completions {done}")
        return

    require(timeline["launch"] < timeline["independent"] < done[0] < timeline["wait"],
            f"independent commit or wait crossed completion boundary: {done[0]}")
    require(timeline["wait"] < timeline["nested_start"] < timeline["column0"] and
            timeline["copy63"] < timeline["launch2"], "TMEM read order")
    require(arrivals["launch2"] < arrivals["launch3"] < done[1] and
            timeline["launch2"] < timeline["launch3"] < done[1] < done[2] < ends[0][0],
            f"consecutive launch or CTA drain failed: completions {done}")
    require(begins[1][0] <= timeline["fresh_wait"] < timeline["fresh_read"] <= ends[1][0],
            "stale-read probe ran outside the fresh CTA")
    print("PASS OpenBPU4 MAT4X4, 24 warp stores, 2048 exact FP32 loads and dependent copies, "
          "three MMA completions, two CTA releases")
    print(f"launch WB {timeline['launch']}, independent WB {timeline['independent']}, "
          f"backend completion {done[0]}, wait WB {timeline['wait']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("attention-arithmetic", "fma-zero", "baseline", "integrated", "cross-k", "queue", "d-base", "window", "mx", "dma", "barrier"))
    parser.add_argument("build", type=Path)
    args = parser.parse_args()
    check(args.build, args.mode)
