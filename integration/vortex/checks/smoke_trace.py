#!/usr/bin/env python3
"""Check command lifetimes at the Vortex consumer edges, including a negative control."""

import argparse
from collections import deque
from pathlib import Path


def fields(line):
    return dict(item.split("=", 1) for item in line.split()[1:])


def read_trace(path):
    ctas = []
    edges = {}
    for line in path.read_text().splitlines():
        if line.startswith("VBW_EDGE "):
            row = fields(line)
            edges.setdefault(int(row["tick"]), []).append(row)
        elif line.startswith("VBW_CTA "):
            ctas.append((edges, fields(line)))
            edges = {}
    return ctas


def check_barriers(commands, transfers):
    if len(commands) != len(transfers) or not commands:
        raise ValueError(f"{len(commands)} acceptances, {len(transfers)} barrier deliveries")
    for cmd, tx in zip(commands, transfers):
        if int(cmd["tick"]) >= int(tx["tick"]) or cmd["bar"] != tx["addr"]:
            raise ValueError(f'barrier order at tick {tx["tick"]}: expected {cmd["bar"]}, saw {tx["addr"]}')


def check_trace(ctas):
    if len(ctas) != 4:
        raise ValueError(f"expected four per-CTA metric summaries, saw {len(ctas)}")
    dependent_pair = False
    warp_progress = []
    window_only_dxa = []
    inverted = False
    for edges, metrics in ctas:
        pending = deque()
        commands, transfers = [], []
        issues, releases = 0, 0
        window = False
        for tick, rows in edges.items():
            live = any(cmd["status"] == "0" for cmd in pending)
            # Count pre-edge ownership for both an accept and a release on this edge.
            for row in rows:
                event = row["event"]
                if event == "dxa_issue":
                    issues += int(live)
                    if window and not live:
                        window_only_dxa.append(tick)
                elif event == "txbar" and row["mma"] == "0":
                    releases += int(live)
                elif event == "alu_issue" and row["wid"] == "2" and len(pending) == 2:
                    if all(cmd["status"] == "0" for cmd in pending) and any(
                        r["event"] == "cmd_stall" and r["wid"] == "0" for r in rows
                    ):
                        warp_progress.append(tick)
                elif event == "cmd":
                    if bool(int(row["live"])) != live or len(pending) >= 2:
                        raise ValueError(f"incorrect live records before acceptance at tick {tick}")
                    if live and row["status"] == "0" and int(row["flags"], 16) & 2:
                        dependent_pair |= any(row["d"] == cmd["d"] for cmd in pending if cmd["status"] == "0")
                    commands.append(row)
            for row in rows:
                if row["event"] == "txbar" and row["mma"] == "1":
                    if not pending:
                        raise ValueError(f"unsolicited barrier delivery at tick {tick}")
                    transfers.append(row)
                    pending.popleft()
                elif row["event"] == "window":
                    window = True
                elif row["event"] == "win_beat" and row["beat"] == "15":
                    window = False
            pending.extend(row for row in rows if row["event"] == "cmd")
        check_barriers(commands, transfers)
        if (issues, releases) != (int(metrics["dxa_iss"]), int(metrics["dxa_rel"])):
            raise ValueError(f'DXA overlap mismatch in CTA {metrics["epoch"]}; expected {issues}/{releases}')
        if metrics["epoch"] == "1":
            if int(metrics["tcu_dxa_wins"]) <= 0:
                raise ValueError("no simultaneous TC-vs-DXA port contention")
            # L1 and malformed M must be live together and use distinct barriers.
            for i in range(1, len(commands) - 1):
                l1, malformed, l2 = commands[i - 1:i + 2]
                if (l1["status"], malformed["status"], l2["status"]) != ("0", "ffffffff", "0"):
                    continue
                target = [l1["bar"], malformed["bar"], l2["bar"]]
                if len(set(target)) != 3 or int(malformed["tick"]) >= int(transfers[i - 1]["tick"]):
                    continue
                print(f"L1/M/L2 accepted {[r['tick'] for r in (l1, malformed, l2)]}, "
                      f"delivered {[r['tick'] for r in transfers[i - 1:i + 2]]} to {target}")
                swapped = [r.copy() for r in transfers]
                swapped[i - 1]["addr"], swapped[i]["addr"] = swapped[i]["addr"], swapped[i - 1]["addr"]
                try:
                    check_barriers(commands, swapped)
                except ValueError as error:
                    print(f"Negative control rejected swapped L1/M consumer addresses: {error}")
                    inverted = True
                break
    if not (dependent_pair and warp_progress and window_only_dxa and inverted):
        raise ValueError(f"missing coverage: dependent={dependent_pair}, warp2={warp_progress}, "
                         f"window-only DXA={window_only_dxa}, barrier inversion={inverted}")
    print(f"PASS live same-D accumulate, warp 2 ALU issue during third-launch stall {warp_progress}, "
          f"window-only DXA excluded at {window_only_dxa}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    check_trace(read_trace(parser.parse_args().log))
