"""Extract the last ten timed kernel activities from each Nsight Systems database."""
import csv
import datetime as dt
import hashlib
import json
from pathlib import Path
import sqlite3
import sys


def clock_samples(stream):
    for row in csv.DictReader(stream, skipinitialspace=True):
        utc = dt.datetime.strptime(row["timestamp"], "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=dt.timezone.utc)
        yield utc.timestamp(), int(row["clocks.current.sm [MHz]"].split()[0])


def extract(profile):
    with (profile / "clocks.csv").open() as stream:
        clocks = list(clock_samples(stream))
    output = {}
    for loops in (4, 16, 128, 256):
        path = profile / f"loops-{loops}.sqlite"
        with sqlite3.connect(path) as db:
            epoch, = db.execute("SELECT utcEpochNs FROM TARGET_INFO_SESSION_START_TIME").fetchone()
            sm_count, = db.execute("SELECT numMultiprocessors FROM TARGET_INFO_CUDA_DEVICE").fetchone()
            assert sm_count == 84
            query = """
                SELECT k.start, k.end, k.gridId, k.correlationId, s.value, k.gridX, k.blockX,
                       k.registersPerThread, k.staticSharedMemory
                FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON k.shortName=s.id
                ORDER BY k.start DESC LIMIT 10"""
            rows = list(reversed(db.execute(query).fetchall()))
        assert len(rows) == 10 and all(row[4:] == ("bandwidth", 1008, 256, 45, 4096) for row in rows)
        assert "PASS 258048" in (profile / f"loops-{loops}.log").read_text()
        samples = []
        for start, end, grid, correlation, *_ in rows:
            mid = (epoch + (start + end) / 2) / 1e9
            stamp, mhz = min(clocks, key=lambda x: abs(x[0] - mid))
            assert abs(stamp - mid) < 0.05
            samples.append(dict(grid_id=grid, correlation_id=correlation, start_ns=start, end_ns=end,
                                nearest_clock_epoch_s=stamp, sm_mhz=mhz))
        output[loops] = dict(sqlite_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                             session_epoch_ns=epoch, samples=samples)
    return output


if __name__ == "__main__":
    print(json.dumps(extract(Path(sys.argv[1])), indent=2))
