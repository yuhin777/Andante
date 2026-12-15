"""Describe and cross-check the pre-edge boundary stream and event sideband."""

from collections import Counter
from hashlib import sha256
from itertools import zip_longest
import json
from pathlib import Path
import sys

INPUTS = [
    ("rst_n", 1),
    ("abort_i", 1),
    ("start_i", 1),
    ("probe_i", 1),
    ("reject_i", 1),
    ("rows_i", 11),
    ("ddr_bytes_i", 64),
    ("smem_ready_i", 1),
    ("smem_rsp_valid_i", 1),
    ("smem_rsp_i", 1024),
    ("rd_ready_i", 1),
    ("rsp_valid_i", 1),
    ("rsp_i", 516),
    ("wr_ready_i", 1),
    ("wr_retire_i", 1),
]
OUTPUTS = [
    ("next_o", 10),
    ("complete_o", 1),
    ("done_o", 1),
    ("ok_o", 1),
    ("smem_intent_o", 1),
    ("active_tile_o", 9),
    ("busy_o", 1),
    ("rd_valid_o", 1),
    ("rd_o", 61),
    ("rsp_ready_o", 1),
    ("wr_valid_o", 1),
    ("wr_addr_o", 64),
    ("wr_data_o", 512),
    ("fault_o", 1),
    ("fault_row_o", 1),
    ("fault_id_o", 19),
    ("fault_head_o", 6),
]
EVENTS = """group_start group_done release issue live rank_valid input_wait merge
            append split read_bank write_bank export_live export_word
            q_wr scale_wr weight_wr""".split()


def unpack(value, ports):
    result = {}
    for name, width in reversed(ports):
        result[name] = value & ((1 << width) - 1)
        value >>= width
    assert value == 0
    return result


def describe(name):
    path, side = Path(name + ".hex"), Path(name + ".events")
    digest, side_digest = sha256(), sha256()
    counts, phase_cycles = Counter(), Counter()
    begin = start = end = descriptor = active = None
    groups, merges = [], []
    phase = None
    spans = []
    pending, stores = 0, 0
    event_ports = [(key, 1) for key in EVENTS]
    with path.open("rb") as trace, side.open("rb") as events:
        for i, (row, event) in enumerate(zip_longest(trace, events)):
            assert row and event
            digest.update(row)
            side_digest.update(event)
            drive, expected, mask = (int(x, 16) for x in row.split())
            x = unpack(drive, INPUTS)
            y = unpack(expected, OUTPUTS)
            flags = unpack(int(event), event_ports)
            assert expected & ~mask == 0
            assert x["rst_n"] == bool(i) and not x["abort_i"] and not x["reject_i"]
            assert not y["fault_o"] and not y["active_tile_o"]
            compare = {k: (1 << w) - 1 for k, w in OUTPUTS}
            if not y["rd_valid_o"]:
                compare["rd_o"] = 0
            if not y["wr_valid_o"]:
                compare["wr_addr_o"] = compare["wr_data_o"] = 0
            if not y["done_o"]:
                compare["ok_o"] = 0
            compare["fault_row_o"] = compare["fault_id_o"] = compare["fault_head_o"] = 0
            assert (not i and mask == 0) or (i and unpack(mask, OUTPUTS) == compare)
            if x["probe_i"]:
                assert begin is None
                begin = i
            if x["smem_rsp_valid_i"]:
                assert descriptor is None
                descriptor = x["smem_rsp_i"]
            if x["start_i"]:
                assert start is None and y["done_o"] and y["ok_o"]
                start = i
            if start is not None and i > start and not y["busy_o"] and end is None:
                end = i
            if begin is None or end is not None:
                assert not (any(flags.values()) or pending or stores or y["busy_o"])
                continue

            counts.update(flags)
            rd = y["rd_valid_o"] & x["rd_ready_i"]
            rsp = x["rsp_valid_i"] & y["rsp_ready_o"]
            wr = y["wr_valid_o"] & x["wr_ready_i"]
            pending += rd - rsp
            stores += wr - x["wr_retire_i"]
            assert 0 <= pending <= 1 and 0 <= stores <= 16
            counts.update(
                read_accept=rd,
                read_return=rsp,
                write_accept=wr,
                write_retire=x["wr_retire_i"],
                read_blocked=y["rd_valid_o"] - rd,
                write_blocked=y["wr_valid_o"] - wr,
                smem_blocked=y["smem_intent_o"] * (1 - x["smem_ready_i"]),
                outstanding_read=pending,
                outstanding_write=bool(stores),
            )
            if flags["group_start"]:
                assert active is None
                active = i
            if flags["merge"] and phase != "merge":
                merges.append(i)
            step = (
                "descriptor"
                if start is None
                else (
                    "submit"
                    if i == start
                    else (
                        "score"
                        if active is not None
                        else (
                            "merge"
                            if flags["merge"]
                            else "input_wait" if flags["input_wait"] else "drain"
                        )
                    )
                )
            )
            if phase != step:
                spans.append([step, i, i + 1])
                phase = step
            else:
                spans[-1][2] = i + 1
            phase_cycles[step] += 1
            if flags["group_done"]:
                assert i - active + 1 == 2170
                groups.append([active, i + 1])
                active = None

    assert begin == 5 and start == 11 and end == i + 1 - 8
    assert sum(phase_cycles.values()) == end - begin and active is None
    valid = [(descriptor >> n) & 0xFFFFFFFF for n in (256, 288)]
    assert descriptor >> 320 == 0 and descriptor >> 224 & 0xFFFFFFFF == 10
    ng = (max(valid) + 15) // 16
    assert ng == len(groups) == counts["group_start"] == counts["release"]
    assert counts["read_accept"] == counts["read_return"] == 144 + ng * 17
    assert counts["write_accept"] == counts["write_retire"] == 64
    assert counts["write_blocked"] == 128 and counts["read_blocked"] > 0
    assert counts["smem_blocked"] == 2
    assert counts["q_wr"] == 512 and counts["scale_wr"] == counts["weight_wr"] == 128
    assert counts["live"] == 64 * sum(valid) and counts["issue"] == ng * 16 * 128
    assert counts["rank_valid"] == sum(valid)
    assert counts["export_word"] == 1024
    assert counts["export_live"] == sum(min(x, 512) for x in valid)
    assert counts["merge"] > 0 if name != "tiny" else counts["merge"] == 0
    assert counts["merge"] == phase_cycles["merge"]
    # Split reads all eight banks in parallel. All other bank accesses use one lane.
    counts["candidate_reads"] = counts["read_bank"] + 7 * counts["split"]
    counts["candidate_writes"] = counts["write_bank"]
    counts["compaction_writes"] = counts["write_bank"] - counts["append"]
    counts["compaction_reads"] = (
        counts["read_bank"] - counts["split"] - counts["export_live"]
    )
    counts["masks_read"] = counts["masks_write"] = counts["split"]
    counts["query_read"] = 4 * counts["live"]
    counts["metadata_read"] = counts["live"]
    counts["key_read"] = ng * 16 * 3
    counts["key_write"] = ng * 17
    return dict(
        name=name,
        inputs=INPUTS,
        outputs=OUTPUTS,
        events=EVENTS,
        samples=i + 1,
        begin=begin,
        start=start,
        end=end,
        cycles=end - begin,
        heads=64,
        k=512,
        bounds=valid,
        counters=counts,
        phase_cycles=phase_cycles,
        spans=spans,
        groups=groups,
        merge_begins=merges,
        sha256=digest.hexdigest(),
        events_sha256=side_digest.hexdigest(),
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions to verify the trace")
    name = sys.argv[1]
    data = describe(name)
    Path(name + ".json").write_text(json.dumps(data, indent=2) + "\n")
    print(name, data["cycles"], data["phase_cycles"], data["counters"])
