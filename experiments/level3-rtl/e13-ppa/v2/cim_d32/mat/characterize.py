"""Raw nibble read versus local retention at equal input load."""
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"spice"))
from sweep import run


def tasks():
    for mode in ("raw6", "raw"):
        for depth in (16, 128):
            for q in range(16):
                for prev in (None, 0, 15):
                    cfg = dict(mode=mode, q=q, b=1, rows=depth, pin=True)
                    if prev is not None:
                        cfg.update(old=[prev, 1])
                    yield f"{mode}-{depth}-{q}-{prev}", cfg, q == 5 and depth == 16
            for prev in (None, 0, 15):
                cfg = dict(mode=mode, q=15, b=0, rows=depth, pin=True)
                if prev is not None:
                    cfg.update(old=[prev, 1])
                yield f"{mode}-{depth}-skip-{prev}", cfg, False
            for prev in (1, 5, 10, 14):
                cfg = dict(mode=mode, q=5, b=1, rows=depth, pin=True, old=[prev, 1])
                yield f"{mode}-{depth}-5-{prev}", cfg, False


if __name__ == "__main__":
    with ProcessPoolExecutor(int(sys.argv[1])) as pool, Path("reports/data.jsonl").open("w") as f:
        for item in pool.map(run, tasks()):
            print(json.dumps(item, allow_nan=False), file=f, flush=True)
            print(item["key"], item.get("valid", "ERROR"), item.get("total_fj"), flush=True)
