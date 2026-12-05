"""Check per-lane 448-byte transactions from the bulk-read-lanes probe."""
import argparse
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path


def check(directory, single):
    with (directory / "tma.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    by_tx = defaultdict(list)
    for row in rows:
        by_tx[int(row["tx_uid"])].append(row)
    expected = ([(0, 0), (1, 0)] if single else
                [(0, i) for i in range(32)] + [(1, i) for i in (1, 5, 17, 31)])
    starts = [row for row in rows if row["event"] == "NEW"]
    assert len(starts) == len(by_tx) == len(expected), "wrong number of lane transactions"
    base_src = min(int(row["src"], 16) for row in starts)
    base_dst = min(int(row["dst"], 16) for row in starts)
    barriers = {row["mbar"] for row in starts}
    assert len(barriers) == 1, "changed completion barrier"
    actual = []
    for tx_rows in by_tx.values():
        events = Counter(r["event"] for r in tx_rows)
        for event in ("NEW", "COMPLETE", "ARRIVE"):
            assert events[event] == 1, f"{event} count for {tx_rows[0]['tx_uid']}"
        start, complete, arrive = (next(r for r in tx_rows if r["event"] == event)
                                   for event in ("NEW", "COMPLETE", "ARRIVE"))
        addr = int(start["src"], 16)
        offset = addr - base_src
        phase, lane = divmod(offset // 448, 32)
        assert offset % 448 == 0 and int(start["lane"]) == int(start["tid"]) == lane
        assert int(start["dst"], 16) == base_dst + lane * 448
        assert int(start["size"]) == int(complete["bytes_completed"]) == int(arrive["bytes_completed"]) == 448
        assert arrive["mbar"] == start["mbar"] and int(arrive["cycle"]) >= int(complete["cycle"])
        issues = [r for r in tx_rows if r["event"] == "MF_ISSUE"]
        responses = [r for r in tx_rows if r["event"] == "MF_RESPONSE"]
        assert sorted((int(r["mf_addr"], 16), int(r["mf_size"])) for r in issues) == [
            (addr + k, 32) for k in range(0, 448, 32)]
        assert Counter(r["mf_uid"] for r in responses) == Counter(r["mf_uid"] for r in issues)
        assert int(complete["issued_mf"]) == int(complete["received_mf"]) == 14
        actual.append((phase, lane))
    assert sorted(actual) == expected, "missing or duplicated active lane"
    simulation = (directory / "simulation.log").read_text()
    assert "words=7168 mismatches=0" in simulation
    cycles = int(re.search(r"^gpu_tot_sim_cycle = (\d+)$", simulation, re.M)[1])
    print(f"{directory.name} transactions={len(starts)} sectors={14*len(starts)} "
          f"bytes={448*len(starts)} cycles={cycles}")
    return cycles


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before_single", type=Path)
    parser.add_argument("after_single", type=Path)
    parser.add_argument("after_multi", type=Path)
    args = parser.parse_args()
    before_cycles = check(args.before_single, True)
    after_cycles = check(args.after_single, True)
    assert before_cycles == after_cycles, "one-lane timing changed"
    check(args.after_multi, False)
