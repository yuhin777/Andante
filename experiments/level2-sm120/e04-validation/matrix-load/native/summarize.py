"""Calculate achieved LDSM payload per SM cycle for CUDA event and kernel intervals."""
from collections import defaultdict
import gzip
import json
from pathlib import Path
import re
import sys
from statistics import median

from extract_profile import clock_samples


def rates(points):
    return {f"{a}-{b}": (points[b]["bytes_per_sm"] - points[a]["bytes_per_sm"]) /
                        (points[b]["median_cycles"] - points[a]["median_cycles"])
            for a, b in [(4, 16), (128, 256)]}


def summarize(records):
    series = defaultdict(list)
    epochs = {}
    with gzip.open(records / "clocks.csv.gz", "rt") as stream:
        clocks = list(clock_samples(stream))
    events = (records / "events.log").read_text()
    pattern = (r"start [\d.]+ round=(\d+) loops=(\d+)\n"
               r"access=2 sms=84 blocks=1008 threads=256 loops=\2 payload_bytes=(\d+)\n"
               r"event_ms ([\d. ]+)\nmedian_ms [\d.]+\n"
               r"PASS 258048 output lanes and all 4 packed components\nstop ([\d.]+) round=\1 loops=\2")
    for batch, length, size, times, finish in re.findall(pattern, events):
        loops, run = int(length), int(batch)
        assert int(size) == 84 * 12 * 256 * loops * 8 * 16
        sampled = [mhz for stamp, mhz in clocks if float(finish) - 0.5 <= stamp <= float(finish)]
        assert len(sampled) >= 10
        mhz = median(sampled)
        elapsed = [float(v) * 1000 for v in times.split()]
        assert len(elapsed) == 10 and (run, loops) not in epochs
        epochs[run, loops] = dict(median_cycles=median(elapsed) * mhz, bytes_per_sm=int(size) // 84)
        series[loops].extend((us, us * mhz) for us in elapsed)
    assert len(epochs) == 16 and all(len(s) == 40 for s in series.values())
    profile = json.loads((records / "kernel-activities.json").read_text())
    kernels = {}
    for length, trace in profile.items():
        kernels[int(length)] = [((s["end_ns"] - s["start_ns"]) / 1000,
                                 (s["end_ns"] - s["start_ns"]) * s["sm_mhz"] / 1000)
                                for s in trace["samples"]]

    def describe(data):
        points = {}
        for loops, values in sorted(data.items()):
            us, cycles = zip(*values)
            points[loops] = dict(bytes_per_sm=12 * 256 * loops * 8 * 16, samples=len(us),
                                 median_us=median(us), range_us=[min(us), max(us)], median_cycles=median(cycles))
        return dict(lengths=points, slope_bytes_per_sm_cycle=rates(points))

    return dict(cuda_events=describe(series), kernel_activity=describe(kernels),
                event_slopes_by_round=[rates({k: epochs[run, k] for k in series}) for run in range(1, 5)])


if __name__ == "__main__":
    records = Path(sys.argv[1]) if len(sys.argv) == 2 else Path(__file__).parent / "results"
    print(json.dumps(summarize(records), indent=2))
