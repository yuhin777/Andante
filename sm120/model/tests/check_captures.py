"""Read-only paired model validation on prepared rows and the held-out rows."""

from argparse import ArgumentParser
from array import array
from csv import DictReader
from hashlib import sha256
import json
from pathlib import Path
import sys

from sm120.model.frontend.dma import cim_frame_ends
from sm120.model.frontend.heap import SharedHeap, publish
from sm120.model.frontend.prefill import CONTINUOUS_PROFILES, group_traces, service
from sm120.model.heap import Config, estimate, replay
from sm120.model.prefill import Board, preload

# Use the same 136 credits and fixed issue latency on both sides. The board's
# conversion fields are unused here. No grid demand or time conversion applies.
BOARD = Board(128, 1000, 118, 1071, 136, 325, 852, 1024, 1024)


def load(path, record, suffix):
    data = path.with_suffix("." + suffix).read_bytes()
    if sha256(data).hexdigest() != record["sha256"][suffix]:
        raise ValueError(f"Unexpected digest for {path}.{suffix}")
    values = array("i" if suffix == "ids" else "I", data)
    if sys.byteorder == "big":
        values.byteswap()
    return values


def control(config, bounds, values, width):
    """Run the existing continuous selector on the same physical shape and scores."""
    shape = (2 * config.period, config.k)
    p = next(x for x in CONTINUOUS_PROFILES.values() if (x.heads, x.k) == shape)
    scores = []
    for row, end in enumerate(bounds):
        bits = array("I", (x ^ (0x80000000 if x >> 31 else 0xffffffff)
                           for x in values[row * width:row * width + end]))
        scores.append(array("f", bits.tobytes()))
    trace, = group_traces(p, scores, [bounds])
    s = service(p, bounds, trace=trace)
    latency = BOARD.dram_cycles
    ends = cim_frame_ends(p, s.groups, latency, BOARD.credits)
    body = BOARD.launch + preload(s.query_bytes // 32, latency, BOARD.credits) + ends[-1] + 1
    retirement = p.tail_cycles + 1 + p.rows + 2 * p.rows * p.k + s.drain_cycles + latency
    return body + s.stall_cycles + retirement, s.stall_cycles


def check(path, record):
    config = Config(record["heads"], record["k"])
    width = record["width"]
    bounds = load(path, record, "valid").tolist()
    values = load(path, record, "ranks")
    ids = load(path, record, "ids")
    if (bounds != record["valid"] or len(bounds) != 8 or len(values) != 8 * width
            or len(ids) != 8 * config.k or max(bounds) > width):
        raise ValueError(f"Unexpected shape for {path}")

    tile = replay(config, bounds, BOARD, lambda r, i: values[r * width + i], ranks=True)
    for r, winners in enumerate(tile.ids):
        if winners != tuple(ids[r * config.k:(r + 1) * config.k]):
            raise AssertionError(f"Incorrect selection in {path} row {r}")
    t = tile.timing
    worst = estimate(config, bounds, BOARD)
    if (t.scan != worst.scan or t.drain > worst.drain or t.scan.supply_wait
            or tile.candidates != sum(bounds)):
        raise AssertionError(f"Invalid cycle bound for {path}")
    base, stops = control(config, bounds, values, width)
    return dict(name=record["name"], candidates=tile.candidates, ids=len(ids),
                accepts=tile.accepted, peak=tile.fifo_peak, credits=tile.fifo_credits,
                body=t.scan.body, drain=t.drain, retirement=t.retirement,
                cycles=t.publication.reusable, budget=worst.publication.reusable,
                control=base, control_stops=stops)


def check_site(root: Path, site: Path):
    """Compare the selector alone at the archived harness's time origin.

    The old harness asserts finish on the final eligible transfer. It times
    the first valid output before any holds and records cumulative wait.
    """
    locked = {r["name"]: r for r in map(json.loads, (root / "lockbox.jsonl").read_text().splitlines())}
    for depth in (9, 11):
        checked = 0
        with (site / f"site{depth}.csv").open() as stream:
            for case in DictReader(stream):
                p, k, n = (int(case[x]) for x in ("period", "k", "n"))
                if case["mode"] != "0" or p < 16:
                    continue
                label = case["case"]
                cfg = Config(2 * p, k)
                values = None
                if label in locked:
                    path = root / "lockbox" / label
                    values = load(path, locked[label], "ranks")
                    bounds = load(path, locked[label], "valid")
                    slots = (max(bounds) + 15) // 16 * 16
                elif label in ("same", "rise"):
                    bounds = [n if label == "same" else max(0, n - 7 + r) for r in range(8)]
                    slots = n
                else:
                    raise ValueError(f"Unexpected forward case {label}")
                heap = SharedHeap(cfg)
                last = 0
                for i in range(slots):
                    base = i * p + (8 if i + 1 == slots else p)
                    for r, bound in enumerate(bounds):
                        if i < bound:
                            last = base + r
                            rank = 0x80000000 + (i if label == "rise" else 0)
                            if values is not None:
                                rank = values[r * n + i]
                            heap.push(cfg.clear + last, r, i, rank)
                start, _ = heap.close(cfg.clear + last, 8)
                pub = publish(cfg, bounds, start, 1)
                expected = dict(last_in=last, first_out=pub.windows[0][0] + 1 - cfg.clear,
                                done=pub.reusable - cfg.clear + int(case["output_wait"]),
                                peak=heap.peak, blocked=0)
                if any(int(case[x]) != v for x, v in expected.items()):
                    raise AssertionError((case, expected))
                checked += 1
        if checked != 15:
            raise AssertionError(f"Incomplete selector checks for depth {depth}")
        print(f"K{1 << depth} matched {checked} forward selector schedules", flush=True)


def main(root: Path):
    for name in ("contiguous", "math", "log", "lockbox"):
        folder = "lockbox" if name == "lockbox" else "contiguous"
        for line in (root / (name + ".jsonl")).read_text().splitlines():
            record = json.loads(line)
            print(json.dumps(check(root / folder / record["name"], record)), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Archived E05 exact-index run directory")
    parser.add_argument("--site", type=Path, help="Also compare original E13 site CSV timings")
    args = parser.parse_args()
    if args.site:
        check_site(args.archive, args.site)
    main(args.archive)
