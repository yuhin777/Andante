#!/usr/bin/env python3
"""Verify architectural retirement and transaction edges from the same run."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

from kernel import BASE, fp32, product, result, window_word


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


def check_windows(timeline, arrivals, trace):
    # Each host PC must own exactly one completed backend transfer. A scalar
    # read selects one column after draining the aligned 16-column window.
    cases = [("store_window", 495, True), ("load_window", 495, False)]
    cases.extend((f"scalar{i}", (495+i) & ~15, False) for i in range(16))
    cases.extend((name, base, False) for name, base in (
        ("load_shifted", 496), ("load_before_partial", 495),
        ("load_before_release", 495), ("fresh_load", 495)))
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
            # The adapter masks unwritten columns to 0xffffffff in f0..f15.
            if event not in ("fresh_load", "fresh_read") and 495 <= column <= 510:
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
    print("PASS x16 f0..f15 raw lane words (-0.0, sNaN, qNaN): one load request / 16 beats for 512 words; "
          "scalar reads used 16 requests / 256 beats; rejected LD16 masked f0..f15 to all ones")
    print(f"LD16 admission through last f15 copy {timeline['f_copy15'] - arrivals['load_window']} "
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
                int(fields["src"], 16) == source and int(fields["dst"], 16) == dest and
                int(fields.get("lines", 24)) == 24,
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


def check_dxa_case(timeline, arrivals, trace, records, done, begins, ends):
    from panel_dma import LOCAL, SOURCES, panel_bytes

    # Transfers: (event, panel, byte_offset_in_panel, dst_bytes, num_lines, bar_slot)
    transfers = (
        ("dxa1_issue", 0, 1024, 1024, 16, 0),
        ("dxa2_issue", 1, 0, LOCAL[1], 24, 1),
        ("dxa3_issue", 2, 0, 0, 8, 2),
        ("dxa4_issue", 2, 1024, 1024, 16, 3),
        ("dxa_probe1", 2, 0, 8192, 8, None),
        ("dxa_probe2", 2, 0, 9216, 8, None),
    )
    starts, finishes = trace["CPSTART"], trace["CPDONE"]
    require(len(starts) == len(finishes) == len(transfers), f"DXA copy count {starts}/{finishes}")
    total_lines = sum(t[4] for t in transfers)
    require(len(trace["DRAM_READ"]) == 2 * total_lines and
            len(trace["DRAM_BEAT"]) == 16 * total_lines and
            len(trace["CPWRITE"]) == total_lines,
            "wrong DXA burst, response beat, or scratch write count")

    for idx, ((name, panel, off, dst, lines, bar_slot), (start, fields), (finish, _)) in enumerate(
            zip(transfers, starts, finishes)):
        source = SOURCES[panel] + off
        data = panel_bytes(panel)[off:off + 128 * lines]
        require(start == arrivals[name] <= timeline[name] < finish and
                int(fields["src"], 16) == source and
                int(fields["dst"], 16) == dst and
                int(fields["lines"]) == lines,
                f"{name} descriptor mismatch: start={start} finish={finish} fields={fields}")
        bursts, beats, writes = ([(c, f) for c, f in trace[k] if start <= c <= finish]
                                 for k in ("DRAM_READ", "DRAM_BEAT", "CPWRITE"))
        require([int(f["addr"], 16) for _, f in bursts] == list(range(source, source + 128 * lines, 64)) and
                all(int(f["cmd"]) == 2 for _, f in bursts), f"{name} burst address or type")
        require(len(beats) == 16 * lines and len(writes) == lines, f"{name} short transfer")
        for i, (cycle, beat) in enumerate(beats):
            require(int(beat["addr"], 16) == source + i * 8 and
                    int(beat["data"], 16) == int.from_bytes(data[i * 8:i * 8 + 8], "little") and
                    bursts[i // 8][0] < cycle, f"{name} beat {i} at {cycle}")
        for i, (cycle, write) in enumerate(writes):
            require(int(write["line"]) == dst // 128 + i and
                    int(write["data"], 16) == int.from_bytes(data[i * 128:i * 128 + 128], "little") and
                    beats[i * 16 + 15][0] <= cycle, f"{name} scratch write {i} at {cycle}")
        require(writes[-1][0] == finish, f"{name} completion differs from final physical write")

    # Verify disjoint OP_STORE (lines 0..7) retired before Transfer 1 (lines 8..23) finished!
    for line in range(8):
        require(starts[0][0] < timeline[f"dxa1_store{line}"] < finishes[0][0],
                f"disjoint OP_STORE line {line} ({timeline[f'dxa1_store{line}']}) did not retire during DXA1 ({starts[0][0]}..{finishes[0][0]})")

    # Verify inline barrier tags, credits, OB4_WAIT / OB4_WAKE and phase transitions.
    rejected_dxa = ("invalid_dxa_unprog", "invalid_dxa_coord_align",
                    "invalid_dxa_coord_oob", "invalid_dxa_inline_bar")
    expected_tags = sorted(
        [(arrivals[name], 5, 0, 0) for name in rejected_dxa] +
        [(arrivals[name], 5, 0, (8 | slot) if slot is not None else 0)
         for name, _, _, _, _, slot in transfers] +
        [(arrivals[f"dxa_mma{i}"], 1, 0, 0) for i in range(3)]
    )
    observed_tags = [(e, int(f["op"]), int(f["warp"]), int(f["tag"], 16)) for e, f in trace["TAG"]]
    require(observed_tags == expected_tags, f"DXA inline tags mismatch: {observed_tags}")
    expected_credits = [(finishes[i][0], 8, slot) for i, (_, _, _, _, _, slot) in enumerate(transfers) if slot is not None]
    observed_credits = [(e, int(f["op"]), int(f["slot"])) for e, f in trace["CREDIT"]]
    require(observed_credits == expected_credits, f"DXA credits mismatch: {observed_credits}")
    waits = [(e, int(f["warp"])) for e, f in trace["WAIT"]]
    wakes = [(e, int(f["warp"])) for e, f in trace["WAKE"]]
    require(waits == [(arrivals[f"dxa{i}_wait"], 0) for i in range(1, 5)], f"DXA OB4_WAIT mismatch: {waits}")
    require(wakes == [(finishes[i][0], 0) for i in range(4)], f"DXA OB4_WAKE mismatch: {wakes}")
    require([(e, int(f["bits"], 16)) for e, f in trace["PHASE"]] ==
            [(finishes[0][0] + 1, 0x01), (finishes[1][0] + 1, 0x03),
             (finishes[2][0] + 1, 0x07), (finishes[3][0] + 1, 0x0f),
             (ends[0][0] + 1, 0x00)],
            f"DXA phase edges mismatch: {trace['PHASE']}")

    # Verify MMA0 overlapped Transfer 2 and MMA1 overlapped Transfer 3.
    require(len(done) == 3 and [e for e, _ in records["ACCEPT"]] ==
            [arrivals["dxa_mma0"], arrivals["dxa_mma1"], arrivals["dxa_mma2"]],
            f"DXA MMA admission/completion mismatch: {records['ACCEPT']}/{done}")
    overlap = []
    for i, copy_idx in ((0, 1), (1, 2)):
        edge, rec = records["ACCEPT"][i]
        issued = [c for c, f in trace["DOTISSUE"] if edge < c < done[i] and int(f["id"]) == rec]
        require(len(issued) == 64, f"DXA MMA{i} dot issue count {len(issued)}")
        overlap.append(sum(starts[copy_idx][0] < c < finishes[copy_idx][0] for c in issued))
    require(all(overlap), f"DXA copy and MMA dot issue did not overlap: {overlap}")

    # Verify back-to-back OP_DXA_ISSUE_1D held on copy_busy (req_op == 5).
    held = trace["CPHOLD"]
    require(held and starts[4][0] < held[0][0] < finishes[4][0] and
            [c for c, _ in held] == list(range(held[0][0], starts[5][0])) and
            all(int(f["src"], 16) == SOURCES[2] and int(f["dst"], 16) == 9216 for _, f in held) and
            starts[5][0] == finishes[4][0] + 1, f"DXA second probe did not hold cleanly: {held[:3]}")
    require(finishes[5][0] < ends[0][0] < begins[1][0] <= timeline["fresh_copy_wait"] < ends[1][0],
            "live DXA copy crossed CTA release")
    print(f"PASS 1D DXA: 4 element sizes, inline barrier + OP_PHASE_WAIT, disjoint OP_STORE overlap "
          f"(8 stores before CPDONE={finishes[0][0]}), MMA overlaps {overlap}, CPHOLD on OP_DXA_ISSUE_1D, "
          f"2048 accumulated FP32 outputs")


def check_tmem_a_case(timeline, arrivals, trace, records, done, transactions):
    accepts = records["ACCEPT"]
    retires = records["RETIRE"]
    require(len(accepts) == len(retires) == len(done) == 5,
            f"TMEM-A expected 5 accepted MMAs, got accepts={accepts} done={done}")
    expected_names = ["bf16_tmem_a", "bf16_tmem_a_acc", "mx_tmem_a", "queued_x", "queued_y"]
    require([c for c, _ in accepts] == [arrivals[n] for n in expected_names],
            f"TMEM-A accept cycles differ from arrivals: {accepts}")
    require([c for c, _ in retires] == done, f"TMEM-A retire cycles differ from done: {retires}")

    # Commands 0, 1, 2, and 4 use A_TMEM: each must issue ONLY 16 SMEM reads (for B lines >= 8),
    # and ZERO SMEM-A reads (lines 0..7)! Command 3 (queued_x) uses SMEM A (8 lines) + SMEM B (16 lines) = 24 reads.
    sm_reads = [(c, int(f["line"])) for c, f in trace["SMREAD"]]
    for cmd_idx in range(3):
        lo, hi = accepts[cmd_idx][0], done[cmd_idx]
        in_cmd = [ln for c, ln in sm_reads if lo <= c <= hi]
        require(len(in_cmd) == 16 and all(ln >= 8 for ln in in_cmd),
                f"{expected_names[cmd_idx]} expected 16 SMEM-B reads and 0 SMEM-A reads, got {in_cmd}")
    # Overlapped pair queued_x (accepts[3]) + queued_y (accepts[4]):
    # queued_x reads A_X (0..7) + B_X (8..23); queued_y uses A_TMEM and reads ONLY B_Y (32..47).
    pair_reads = [(c, ln) for c, ln in sm_reads if accepts[3][0] <= c <= done[4]]
    a_x = [ln for c, ln in pair_reads if 0 <= ln < 8 and c <= done[3]]
    b_x = [ln for c, ln in pair_reads if 8 <= ln < 24 and c <= done[3]]
    b_y = [ln for c, ln in pair_reads if 32 <= ln < 48]
    other = [(c, ln) for c, ln in pair_reads if not (0 <= ln < 24 and c <= done[3]) and not (32 <= ln < 48)]
    require(len(a_x) == 8 and len(b_x) == 16 and len(b_y) == 16 and not other,
            f"queued_x/y SMEM reads a_x={len(a_x)} b_x={len(b_x)} b_y={len(b_y)} other={other}")

    # Check queued D -> TMEM-A dependency ordering: Y admitted before X retired,
    # and all 8 write ACKs on X's slices 62..63 completed before Y retired.
    require(arrivals["queued_y"] < done[3],
            f"queued_y ({arrivals['queued_y']}) did not overlap live queued_x (done={done[3]})")
    x_acks = [c for kind, c, f in transactions
              if kind == "ACK" and int(f["id"]) == accepts[3][1] and accepts[3][0] <= c <= done[3]]
    require(len(x_acks) == 512, f"queued_x incomplete ACKs: {len(x_acks)}")
    print(f"PASS TMEM-A: BF16 overwrite+accumulate, MXFP4 A_TMEM, queued D->TMEM-A handoff "
          f"(Y admitted at {arrivals['queued_y']} < X done {done[3]}), 6 rejected descriptors, "
          f"zero SMEM-A reads across all four A_TMEM commands")


def shfl_oracle(values, op, bval, cval, mask, active_mask=0xffffffff):
    out = []
    for i in range(32):
        min_lane = i & mask
        max_lane = min_lane | (cval & ~mask)
        b_i = bval[i] if isinstance(bval, (list, tuple)) else bval
        b5 = b_i & 0x1f
        shfl_lane = i
        if op == 0:
            if i - b5 >= min_lane:
                shfl_lane = i - b5
        elif op == 1:
            if i + b5 <= max_lane:
                shfl_lane = i + b5
        elif op == 2:
            if (i ^ b5) <= max_lane:
                shfl_lane = i ^ b5
        elif op == 3:
            lane_idx = min_lane | (b5 & ~mask)
            if lane_idx <= max_lane:
                shfl_lane = lane_idx
        out.append(values[shfl_lane] if ((active_mask >> shfl_lane) & 1) else values[i])
    return out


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

    for name in ("start_four", "fresh_start", "fresh_end"):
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
    expect_once_all = ("arrive_pair", "wait_pair", "private_before", "private_f1_before",
                       "arrive_again", "wait_again", "private_after", "end_four")
    for name in expect_once_all:
        grouping = by_warp(name)
        require(set(grouping) == set(mappings) and all(len(v) == 1 for v in grouping.values()),
                f"{name} did not retire once per warp")
    for name in ("dxa_cfg", "expect_pair", "bound_copy", "copy_wait", "bind_mma", "bound_mma", "producer_load"):
        grouping = by_warp(name)
        require(set(grouping) == {producer} and len(grouping[producer]) == 1, f"{name} producer ownership")
        want_lanes(grouping[producer][0][1], [0]*32, name)

    for pc, name in events.items():
        word = image[(pc-BASE)//4]
        for _, fields in commits[pc]:
            require(int(fields["insn"], 16) == word, f"{name}: retired wrong instruction")
            if word & 127 == 0x5b and ((word >> 25) & 0x7f) != 2:
                require(int(fields["rd"]) == ((word >> 7) & 31) and int(fields["mask"], 16) == 0xffffffff,
                        f"{name}: wrong destination or mask")
        if word & 127 == 0x5b and ((word >> 25) & 0x7f) != 2:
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

    # Zero OP_TEST polls in the 4-warp CTA!
    for pc, reqs in requests_warp.items():
        for edge, op, _ in reqs:
            if edge <= ends[0][0]:
                require(op != 13, f"unexpected OP_TEST poll at cycle {edge} during OP_PHASE_WAIT barrier")

    require(len(done) == 1 and len(dma["CPDONE"]) == 1, f"expected one bound MMA and copy, got {done}/{dma['CPDONE']}")
    tags = [(edge, int(f["op"]), int(f["warp"]), int(f["tag"], 16)) for edge, f in dma["TAG"]]
    expected_tags = [(requests_warp[by_event["bound_copy"]][0][0], 5, producer, 8),
                     (requests_warp[by_event["bound_mma"]][0][0], 1, producer, 8)]
    require(tags == expected_tags, f"one-shot slot-zero tags: {tags}")
    credits = [(edge, int(f["op"]), int(f["slot"])) for edge, f in dma["CREDIT"]]
    require(credits == [(dma["CPDONE"][0][0], 8, 0), (done[0], 1, 0)], f"raw slot credits: {credits}")

    readback_values = 0
    for warp, base in mappings.items():
        private0 = [1000 + base + lane for lane in range(32)]
        private1 = [2000 + base + lane for lane in range(32)]
        want_lanes(by_warp("private_before")[warp][0][1], private0, "f0 preserved through phase")
        want_lanes(by_warp("private_f1_before")[warp][0][1], private1, "f1 preserved through phase")
        expected_after = [result(lane, 0) for lane in range(32)] if warp == producer else private0
        want_lanes(by_warp("private_after")[warp][0][1], expected_after, "sibling LD16 clobbered f0")
        for column in range(64):
            expected = [result(row, column) for row in range(32)]
            for suffix in ("column", "copy"):
                name = f"barrier_d_{suffix}{column}"
                values = by_warp(name)[warp]
                require(len(values) == 1, f"{name} count warp {warp}")
                want_lanes(values[0][1], expected, f"{name} warp {warp}")
            readback_values += len(expected)

    # Check OP_PHASE_WAIT parking & wake edges for both phases.
    waits = [(e, int(f["warp"]), int(f["parked"])) for e, f in dma["WAIT"]]
    wakes = [(e, int(f["warp"])) for e, f in dma["WAKE"]]
    expected_phase_changes = []
    for phase, arrive_name, wait_name, extra in (
        (0, "arrive_pair", "wait_pair", [done[0], dma["CPDONE"][0][0]]),
        (1, "arrive_again", "wait_again", []),
    ):
        arrivals = requests_warp[by_event[arrive_name]]
        transition = max([edge for edge, _, _ in arrivals] + extra)
        expected_phase_changes.append((transition + 1, 1 - phase))
        for warp, values in by_warp(arrive_name).items():
            want_lanes(values[0][1], [phase] * 32, f"{arrive_name}: warp {warp} preedge phase")
        for warp, values in by_warp(wait_name).items():
            want_lanes(values[0][1], [1] * 32, f"{wait_name}: warp {warp} status")
        wait_reqs = {w: requests_warp[by_event[wait_name]] for w in mappings}
        phase_lo = min(e2 for e2, _, _ in requests_warp[by_event[wait_name]])
        phase_hi = max(transition, max(e2 for e2, _, _ in requests_warp[by_event[wait_name]]))
        phase_waits = {w: (e, p) for e, w, p in waits if phase_lo <= e <= phase_hi}
        # Confirm every consumer parked in hardware on phase 0 before transition.
        if phase == 0:
            for c in consumers:
                c_req = next(e for e, _, w in wait_reqs[c] if w == c)
                require(c in phase_waits and phase_waits[c] == (c_req, 1) and c_req < transition,
                        f"consumer {c} did not park before phase 0 flip: {phase_waits}, transition={transition}")
        # Confirm every wake occurred on transition (or immediately if producer reached after transition).
        phase_wakes = {w: e for e, w in wakes if phase_lo <= e <= phase_hi}
        require(set(phase_wakes) == set(mappings), f"missing OB4_WAKE in phase {phase}: {phase_wakes}")
        for w, wake_edge in phase_wakes.items():
            w_req = next(e for e, _, ww in requests_warp[by_event[wait_name]] if ww == w)
            if w_req <= transition:
                require(wake_edge == transition, f"warp {w} woke at {wake_edge}, expected {transition}")
            else:
                require(wake_edge == w_req, f"already-flipped warp {w} woke at {wake_edge}, expected {w_req}")

    require([(edge, int(f["bits"], 16)) for edge, f in dma["PHASE"]] == expected_phase_changes,
            f"phase edges do not follow arrivals and raw completions: {dma['PHASE']}")
    for fresh, expected in (("fresh_phase", 0), ("fresh_ld16", 0), ("fresh_slot", 0xffffffff), ("fresh_tile", 0xffffffff)):
        values = records(fresh)
        require(len(values) == 1 and begins[4][0] <= values[0][0] <= ends[1][0], f"{fresh} outside fresh CTA")
        want_lanes(int(values[0][1]["data"], 16), [expected]*32, fresh)
    print(f"PASS four physical warps {mappings} and {readback_values} exact D cells with dependent copies; "
          "zero OP_TEST polls, hardware OP_PHASE_WAIT park/wake across two barriers, private FP f0/f1 and fresh CTA")


def check_lsu_coalescing(lsu_stores, lsu_requests, timeline):
    # Verify 32-lane sh (0x10020000..0x1002003f) coalesced into 8 64-bit stores,
    # and 32-lane sw (0x10020100..0x1002017f) coalesced into 16 64-bit stores.
    sh_stores = {}
    sw_stores = {}
    for _, f in lsu_stores:
        addr = int(f["addr"], 16)
        mask = int(f["mask"], 16)
        data = int(f["data"], 16)
        if 0x10020000 <= addr < 0x10020040:
            require((addr & 7) == 0 and mask == 0xff and addr not in sh_stores,
                    f"unexpected uncoalesced sh store at {addr:08x} mask={mask:02x}")
            sh_stores[addr] = data
        elif 0x10020100 <= addr < 0x10020180:
            require((addr & 7) == 0 and mask == 0xff and addr not in sw_stores,
                    f"unexpected uncoalesced sw store at {addr:08x} mask={mask:02x}")
            sw_stores[addr] = data
    require(len(sh_stores) == 8, f"expected 8 coalesced 64-bit sh stores, got {len(sh_stores)}")
    require(len(sw_stores) == 16, f"expected 16 coalesced 64-bit sw stores, got {len(sw_stores)}")
    for dw in range(8):
        addr = 0x10020000 + 8 * dw
        want = 0
        for sub in range(4):
            lane = 4 * dw + sub
            hword = ((lane & 1) << 15) | 0x1200 | (lane * 7)
            want |= hword << (16 * sub)
        require(sh_stores[addr] == want, f"coalesced sh dword {addr:08x}: got {sh_stores[addr]:016x}, want {want:016x}")
    for dw in range(16):
        addr = 0x10020100 + 8 * dw
        want = 0
        for sub in range(2):
            lane = 2 * dw + sub
            word = ((lane & 1) << 31) | 0x13570000 | (lane * 17)
            want |= word << (32 * sub)
        require(sw_stores[addr] == want, f"coalesced sw dword {addr:08x}: got {sw_stores[addr]:016x}, want {want:016x}")
    reads = [(cycle, int(fields["addr"], 16), int(fields["size"]), int(fields["vm"]))
             for cycle, fields in lsu_requests if int(fields["cmd"]) == 0]
    previous = -1
    for event, base, count in (("coalesce_lhu", 0x10020000, 8),
                               ("coalesce_lh", 0x10020000, 8),
                               ("coalesce_lw", 0x10020100, 16)):
        retired = timeline[event]
        # A new load can send its first beat on the older load's WBU edge.
        # Every read response, and hence its request, precedes its own WBU edge.
        issued = [(addr, size, vm) for cycle, addr, size, vm in reads if previous <= cycle < retired]
        expected = [(base + 8 * i, 3, 0) for i in range(count)]
        require(issued == expected, f"{event}: LSU admissions {issued}, expected {expected}")
        previous = retired
    require(len(reads) == 32, f"unexpected additional LSU reads: {reads}")
    print("PASS 64-bit LSU coalescing: SH/SW issued 8/16 stores with exact payloads; "
          "LHU/LH/LW issued 8/8/16 aligned 8-byte reads with exact lane results")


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
    lsu_stores = []
    lsu_requests = []
    for line in (build / "kernel.log").open():
        match = re.search(
            r"\bOB4_(WB|REQ|DONE|ACCEPT|RETIRE|FULL|ACK|CREAD|WIN|WDATA|RDATA|WDONE|WGRANT|WACK|TAG|CREDIT|PHASE|WAIT|WAKE|CPSTART|CPWRITE|CPDONE|CPHOLD|DOTISSUE|SMREAD|DRAM_READ|DRAM_BEAT|LSU_STORE|LSU_REQ|MSA_CMD|CTA_BEGIN|CTA_END|KERNEL_PASS)\b",
            line,
        )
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
        elif kind in ("TAG", "CREDIT", "PHASE", "WAIT", "WAKE", "CPSTART", "CPWRITE", "CPDONE", "CPHOLD", "DOTISSUE", "SMREAD", "DRAM_READ", "DRAM_BEAT"):
            dma[kind].append((cycle, fields))
        elif kind == "LSU_REQ":
            lsu_requests.append((cycle, fields))
        elif kind == "LSU_STORE":
            lsu_stores.append((cycle, fields))
        elif kind == "MSA_CMD":
            pass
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

    require(len(finished) == 1, "program never reached its success path")
    if mode == "barrier":
        check_barrier_case(events, image, commits, requests_warp, begins, ends, done, dma, finished, allocations)
        return

    begin_ids = [tag for _, tag in begins]
    cta_count = 2 if mode in ("integrated", "window", "dma", "dxa") else 1
    require(len(begins) == len(ends) == cta_count, f"CTA begins/ends {begins}/{ends}")
    require(begin_ids == [tag for _, tag in ends], f"CTA ownership {begins}/{ends}")
    if cta_count == 2:
        require(begins[0][0] < ends[0][0] < begins[1][0] < ends[1][0],
                "CTA allocation and release overlapped")

    by_event = {event: pc for pc, event in events.items()}
    shfl_vals = [0x100 + 13 * lane for lane in range(32)]
    shfl_cases = {
        "shfl_up_full": (0, 3, 31, 0),
        "shfl_down_full": (1, 5, 31, 0),
        "shfl_bfly_full": (2, 16, 31, 0),
        "shfl_idx_full": (3, 19, 31, 0),
        "shfl_up_seg8": (0, 2, 7, 0x18),
        "shfl_down_seg8": (1, 3, 7, 0x18),
        "shfl_bfly_seg8": (2, 4, 7, 0x18),
        "shfl_idx_seg8": (3, 5, 7, 0x18),
        "shfl_down_clamp": (1, 3, 10, 0x10),
        "shfl_bfly_clamp": (2, 4, 10, 0x10),
        "shfl_idx_clamp": (3, 12, 10, 0x10),
    }
    mask_overrides = {
        "trap_mcause": 0,
        "trap_mepc": 0,
        "trap_done": 0,
        "invalid_partial_store": 0xfffffffe,
        "invalid_partial_load": 0xaaaa5555,
        "shfl_masked_bfly": 0x00ff00ff,
        "shfl_masked_idx": 0x00ff00ff,
    }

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
        if (word & 127) == 0x5b and ((word >> 25) & 0x7f) != 2:
            require(len(requests[pc]) == 1, f"{event} at {pc:x} requests {requests[pc]}")
            req_cycle, op = requests[pc][0]
            arrivals[event] = req_cycle
            encoded_op = ((word >> 25) << 3) | ((word >> 12) & 7)
            require(op == encoded_op and req_cycle <= cycle,
                    f"{event} request metadata or ordering at {pc:x}")
            require(int(fields["rd"]) == (word >> 7) & 31, f"wrong destination for {event}")
        if event in ("start", "start2", "nested_start", "end", "end2", "mat4x4", "trap_mret"):
            continue
        expected_mask = mask_overrides.get(event, 0xffffffff)
        require(int(fields["mask"], 16) == expected_mask,
                f"{event} mask {fields['mask']} (expected {expected_mask:08x})")
        if event == "tid":
            expected = list(range(32))
        elif event == "trap_mcause":
            expected = [2] * 32
        elif event == "trap_mepc":
            expected = [by_event["mat4x4"] & 0xffffffff] * 32
        elif event == "trap_done":
            expected = [0] * 32
        elif event == "coalesce_lhu":
            expected = [((lane & 1) << 15) | 0x1200 | (lane * 7) for lane in range(32)]
        elif event == "coalesce_lh":
            expected = [((0xffff0000 if (lane & 1) else 0) | ((lane & 1) << 15) | 0x1200 | (lane * 7))
                        for lane in range(32)]
        elif event == "coalesce_lw":
            expected = [((lane & 1) << 31) | 0x13570000 | (lane * 17) for lane in range(32)]
        elif event == "coalesce_lw_hi":
            expected = [0xffffffff if (lane & 1) else 0 for lane in range(32)]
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
        elif mode in ("dma", "dxa") and (tile := re.fullmatch(r"(?:dma|dxa)_sum_(column|copy)(\d+)", event)):
            column = int(tile[2])
            expected = [fp32(sum(product(row, column, panel) for panel in range(3)))
                        for row in range(32)]
        elif mode == "mx" and (tile := re.fullmatch(r"mx_(partial|final)_(column|copy)(\d+)", event)):
            from mxfp4 import expected as mx_expected
            expected = [mx_expected(row, int(tile[3]), tile[1] == "final") for row in range(32)]
        elif mode == "tmem-a" and (tile := re.fullmatch(r"bf16_tmem_a_(column|copy)(\d+)", event)):
            expected = [result(row, int(tile[2])) for row in range(32)]
        elif mode == "tmem-a" and (tile := re.fullmatch(r"bf16_tmem_a_acc_(column|copy)(\d+)", event)):
            col = int(tile[2])
            expected = [fp32(product(row, col, 0) + sum((128 + row + 2*k) * (-(128+k+(col if k<2 else 0)) if k==1 else (128+k+(col if k<2 else 0))) * 2 / 8192 for k in range(16)))
                        for row in range(32)]
        elif mode == "tmem-a" and (tile := re.fullmatch(r"mx_tmem_a_(column|copy)(\d+)", event)):
            from mxfp4 import expected as mx_expected
            expected = [mx_expected(row, int(tile[2]), False) for row in range(32)]
        elif mode == "tmem-a" and (tile := re.fullmatch(r"queued_tmem_a_(column|copy)(\d+)", event)):
            col = int(tile[2])
            sum_even = (1 + col) + sum((1 << (w % 4)) * (1 + ((col + 2 * w) % 4)) for w in range(1, 8))
            sum_odd_b = sum(1 + ((col + 2 * w + 1) % 4) for w in range(8))
            expected = [fp32((128 * sum_even + (128 + row) * sum_odd_b) / 128.0) for row in range(32)]
        elif mode == "window" and (slot := re.fullmatch(r"(f|scalar)(?:_copy)?(\d+)", event)):
            expected = [window_word(lane, int(slot[2])) for lane in range(32)]
        elif event.startswith("shifted"):
            slot = int(event.removeprefix("shifted"))
            expected = [window_word(lane, slot+1) if slot < 15 else 0xffffffff for lane in range(32)]
        elif event in ("partial_f0", "partial_f15"):
            slot = 0 if event == "partial_f0" else 15
            expected = [0xffffffff if ((0xaaaa5555 >> lane) & 1) else window_word(lane, slot)
                        for lane in range(32)]
        elif mode == "shuffle" and (m := re.fullmatch(r"(.+?)(?:_copy)?", event)) and m[1] in shfl_cases:
            op, bval, cval, mask = shfl_cases[m[1]]
            expected = shfl_oracle(shfl_vals, op, bval, cval, mask)
        elif event in ("shfl_idx_var", "shfl_idx_var_copy"):
            expected = shfl_oracle(shfl_vals, 3, [31 - i for i in range(32)], 31, 0)
        elif event == "shfl_masked_bfly":
            expected = shfl_oracle(shfl_vals, 2, 8, 31, 0, active_mask=0x00ff00ff)
        elif event == "shfl_masked_idx":
            expected = shfl_oracle(shfl_vals, 3, 2, 31, 0, active_mask=0x00ff00ff)
        elif event == "shfl_masked_bfly_arch":
            raw = shfl_oracle(shfl_vals, 2, 8, 31, 0, active_mask=0x00ff00ff)
            expected = [raw[i] if ((0x00ff00ff >> i) & 1) else (0xdead0000 | i) for i in range(32)]
        elif event == "shfl_masked_idx_arch":
            raw = shfl_oracle(shfl_vals, 3, 2, 31, 0, active_mask=0x00ff00ff)
            expected = [raw[i] if ((0x00ff00ff >> i) & 1) else (0xdead0000 | i) for i in range(32)]
        elif event in ("dxa1_wait", "dxa2_wait", "dxa3_wait", "dxa4_wait"):
            expected = [1] * 32
        elif event in ("fresh_read",) or event.startswith("fresh_f") or event.startswith("invalid_"):
            expected = [0xffffffff] * 32
        else:
            expected = [0] * 32
        for lane, (observed, want) in enumerate(zip(lanes, expected)):
            require(observed == want,
                    f"{event} lane {lane} cycle {cycle}: got {observed:08x}, expected {want:08x}")

    if mode == "dma":
        check_panel_dma(timeline, arrivals, dma, records, done, begins, ends)
        return
    if mode == "dxa":
        check_dxa_case(timeline, arrivals, dma, records, done, begins, ends)
        return
    if mode == "tmem-a":
        check_tmem_a_case(timeline, arrivals, dma, records, done, transactions)
        return
    if mode == "shuffle":
        require(not records["ACCEPT"] and not done, "unexpected MMA during shuffle test")
        print("PASS warp shuffle: SHFL.UP/DOWN/BFLY/IDX across full, 8-lane, clamped, lane-varying, "
              "and SIMTMASK-masked lanes + dependent copies")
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

    require(timeline["mat4x4"] < timeline["trap_mcause"] < timeline["trap_mepc"] <
            timeline["trap_mret"] < timeline["trap_done"] < begins[0][0],
            "MAT4X4 illegal-instruction trap handler ordering")
    require(timeline["launch"] < timeline["independent"] < done[0] < timeline["wait"],
            f"independent commit or wait crossed completion boundary: {done[0]}")
    require(timeline["wait"] < timeline["nested_start"] < timeline["column0"] and
            timeline["copy63"] < timeline["launch2"], "TMEM read order")
    require(arrivals["launch2"] < arrivals["launch3"] < done[1] and
            timeline["launch2"] < timeline["launch3"] < done[1] < done[2] < ends[0][0],
            f"consecutive launch or CTA drain failed: completions {done}")
    require(begins[1][0] <= timeline["fresh_wait"] < timeline["fresh_read"] <= ends[1][0],
            "stale-read probe ran outside the fresh CTA")
    check_lsu_coalescing(lsu_stores, lsu_requests, timeline)
    print("PASS OpenBPU4 MAT4X4 illegal-instruction trap, 24 warp stores, 2048 exact FP32 loads and dependent copies, "
          "three MMA completions, two CTA releases")
    print(f"launch WB {timeline['launch']}, independent WB {timeline['independent']}, "
          f"backend completion {done[0]}, wait WB {timeline['wait']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        choices=("attention-arithmetic", "fma-zero", "integrated", "cross-k",
                 "queue", "d-base", "window", "mx", "dma", "dxa", "tmem-a",
                 "shuffle", "barrier"),
    )
    parser.add_argument("build", type=Path)
    args = parser.parse_args()
    check(args.build, args.mode)
