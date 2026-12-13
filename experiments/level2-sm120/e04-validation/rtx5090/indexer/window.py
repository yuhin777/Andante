"""Apply the v4 delivery and bandwidth equations to one prepared E4 window.

The attention wave belongs to another request. This calculation excludes
request scheduling, Q programming, selection, export, publication and joins.
"""

import argparse
from collections import deque
import json
from math import ceil, inf, isfinite
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[5]))
from model.sm120.frontend.dma import cim_frame_ends
from model.sm120.frontend.prefill import CIM_PROFILES
from model.sm120.prefill import Board, _PAYLOAD


MHZ = 2895
SITES = 128


def forecast(board, attention, skews, owners, frame=576, phase=0):
    """Use solo Q85 active clocks and 128 wall-clock offsets from scan release."""
    board = Board(**board)
    if (board.sms != 170 or frame not in (576, 320) or not 1 <= owners <= SITES
            or type(owners) is not int or not isfinite(attention) or attention <= 0
            or type(phase) is not int or phase < 0 or len(skews) != SITES
            or any(type(s) is not int or s < 0 for s in skews)):
        raise ValueError("Invalid E4 window")
    # H32 changes only the key stream. Both cases retain the same CSA consumer.
    profile = CIM_PROFILES["csa" if frame == 576 else "kimi"]
    groups = 184320 // frame
    latency = ceil(board.dram_cycles * MHZ / board.mhz)
    service = cim_frame_ends(profile, groups, latency, 136)[-1]
    # Same logical offers as model/sm120/prefill.py::tiles, restricted to
    # K and 85 rows of Q, output, LSE, KV visits and compressed IDs.
    item, heads, passes = _PAYLOAD["csa"]
    k = CIM_PROFILES["csa"].k
    payload = 85 * (heads * (2 * (512 + 512) + 4) + (128 + k) * passes * item + k * 4)
    reads = groups * 1088 / service
    gathers = payload / attention
    l2 = board.l2_gbps * 1000 / MHZ
    dram = board.dram_gbps * 1000 / MHZ
    # Both isolated offers must fit even under the all-external assumption.
    if max(SITES * reads, gathers) > min(l2, dram):
        raise ValueError("Solo service would already be bandwidth limited")
    solo_scan = service + max(skews)

    def joint(spill):
        # Match runtime/prefill.hpp. Starts occur in wall time (tw), while
        # scan and CTA service finish in virtual time (tc). Equal producer
        # durations preserve FIFO completion order for any start sequence.
        starts = deque(sorted(phase + s for s in skews))
        due = deque()
        native = attention
        tw = tc = peak_l2 = peak_dram = 0.
        while starts or due or native < inf:
            while starts and starts[0] <= tw:
                starts.popleft()
                due.append(tc + service)
            scan = len(due) * reads
            cta = gathers if native < inf else 0.
            link = (scan + cta) / l2
            external = (spill * scan + cta) / dram
            peak_l2 = max(peak_l2, link)
            peak_dram = max(peak_dram, external)
            scale = max(1., link, external)
            finish = min(native, due[0] if due else inf)
            elapsed = (finish - tc) * scale
            if starts and starts[0] - tw < elapsed:
                tc += (starts[0] - tw) / scale
                tw = starts[0]
                continue
            tc = finish
            tw += elapsed
            if native == tc:
                attention_end = tw
                native = inf
            while due and due[0] == tc:
                due.popleft()
                scan_end = tw
        span = max(attention_end, scan_end)
        return dict(key_spill=spill, l2_factor=peak_l2, dram_factor=peak_dram,
                    scale=max(1., peak_l2, peak_dram), attention_finish=attention_end,
                    scan_finish=scan_end, scan_cycles=scan_end-phase, makespan=span,
                    overlap=max(0., min(attention_end, scan_end)-phase),
                    attention_ratio=attention_end/attention, scan_ratio=(scan_end-phase)/solo_scan,
                    serial_over_joint=(attention+solo_scan)/span)

    return dict(mhz=MHZ, frame=frame, groups=groups, owners=owners, phase=phase,
                latency=latency, service=service, key_bytes=SITES*groups*1088,
                consumer_bytes=payload, solo_attention=attention, solo_scan=solo_scan,
                all_external=joint(1.), unique_keys=joint(owners/SITES))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("services", type=Path, help="Archived E7 services.json or its board object")
    parser.add_argument("attention", type=int, help="Matching simulated Q85 active clocks")
    parser.add_argument("--owners", type=int, default=1, help="Distinct disjoint K ranges")
    parser.add_argument("--frame", type=int, choices=(576, 320), default=576)
    parser.add_argument("--phase", type=int, default=0)
    parser.add_argument("--skews", type=Path, help="JSON array of wall-clock offsets, default E4 stagger")
    args = parser.parse_args()
    data = json.loads(args.services.read_text())
    offsets = (json.loads(args.skews.read_text()) if args.skews else
               [i * args.frame // SITES for i in range(SITES)])
    result = forecast(data.get("board", data), args.attention, offsets, args.owners,
                      args.frame, args.phase)
    print(json.dumps(result, indent=2, allow_nan=False))
