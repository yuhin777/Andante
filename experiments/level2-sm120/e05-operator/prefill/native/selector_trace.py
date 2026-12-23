"""Reduce request zero's dense E5 score oracle to E7 selector events before timing."""

from ctypes import CDLL, c_int, c_void_p
from functools import lru_cache
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np


@lru_cache(maxsize=1)
def reducer():
    with TemporaryDirectory() as tmp:
        lib = Path(tmp) / "trace.so"
        subprocess.run(["c++", "-O3", "-std=c++17", "-fPIC", "-shared",
                        str(Path(__file__).with_suffix(".cpp")), "-o", str(lib)], check=True)
        trace = CDLL(str(lib)).trace
    trace.argtypes = [c_int, c_int, c_int, c_int, c_int, c_void_p, c_void_p, c_void_p, c_int]
    trace.restype = c_int
    return trace


def reduce_tile(scores, ids, end, *, heads=64, continuous=False):
    """End is the last query's exclusive bound in index keys, after pooling or exclusion."""
    if (type(continuous) is not bool or scores.ndim != 2 or scores.shape[0] != 8 or scores.shape[1] > 1048576
            or ids.shape not in ((8, 512), (8, 2048)) or heads not in (32, 64)
            or type(end) is not int or not 0 < end <= scores.shape[1]
            or scores.dtype != np.float32 or ids.dtype != np.int32
            or not scores.flags.c_contiguous or not ids.flags.c_contiguous
            or not np.isfinite(scores).all()):
        raise ValueError("Expected eight contiguous, finite FP32 rows and int32 winners")
    # At most one stop per 480 appends, at most three integers per merge.
    out = np.empty(8 + 3 * 8 * (1 + scores.shape[1] // 480), np.int32)
    n = reducer()(scores.shape[1], end, heads, ids.shape[1], int(continuous),
                  scores.ctypes.data, ids.ctypes.data, out.ctypes.data, len(out))
    if n < 8:
        raise ValueError(f"Selector replay failed at frontier {end}, code {n}")
    data = out[:n].tolist()
    stops, merged = [], []
    pos = 0
    while pos < n - 8:
        group, count = data[pos:pos + 2]
        sizes = data[pos + 2:pos + 2 + count]
        merged.extend(sizes)
        stops.append([group, sizes])
        pos += 2 + count
    if pos != n - 8:
        raise ValueError("Incomplete selector trace")
    return [len(stops), merged, data[-8:]], stops


class Collector:
    def __init__(self, length, *, continuous=False):
        self.length = length
        self.continuous = continuous
        self.scores = None
        self.next_row = 0
        self.traces = []
        self.stops = []

    def add(self, first, dense, ids, *, heads, ratio, local=0):
        pos = first % 8
        if (first != self.next_row or first >= 1024 or not 0 < len(dense) <= 8 - pos
                or (ratio, local) not in ((4, 0), (1, 0), (1, 128))
                or ids.shape != (1024, 512 if ratio == 4 else 2048)
                or dense.shape != (len(dense), self.length // ratio)):
            raise ValueError("Unexpected score tile or frontier")
        if self.scores is None:
            self.scores = np.empty((8, self.length // ratio), np.float32)
        values = dense.cpu().numpy()
        if values.dtype != np.float32:
            raise ValueError("Expected ordered binary32 scores")
        self.scores[pos:pos + len(dense)] = values
        self.next_row += len(dense)
        if pos + len(dense) == 8:
            start = first - pos
            winners = ids[start:start + 8].contiguous().cpu().numpy()
            end = (self.length - 1024 + self.next_row - local) // ratio
            trace, stops = reduce_tile(self.scores, winners, end, heads=heads, continuous=self.continuous)
            self.traces.append(trace)
            self.stops.append(stops)

    def finish(self):
        if len(self.traces) != 128:
            raise ValueError("Incomplete score replay")
        return self.traces, self.stops
