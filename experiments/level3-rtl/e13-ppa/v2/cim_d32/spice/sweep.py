"""Sample dynamic operation, closure of precharge and next capture aperture."""
import argparse
import json
import hashlib
import math
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from cards import simulate
from lane import NAMES, MODES, RAILS, VDD, deck, expected, outputs


def measure(path, mode, q, b, rows=16, repeat=False, **kw):
    with (path / "sample").open() as f:
        names = next(f).split()
        wave = dict(zip(names, zip(*[list(map(float, l.split())) for l in f])))
    if repeat:
        assert abs(wave["time"][-1]*1e12 - 5133) < .01
        slices = []
        for offset in (0, 3333):
            ts = [t * 1e12-offset for t in wave["time"]]
            subset = [j for j, x in enumerate(ts) if 0 <= x <= 1800.0001]
            part = {name: [v[j] for j in subset] for name, v in wave.items()}
            slices.append(metrics(part, [ts[j] for j in subset], mode, q, b, rows))
        return dict(cycles=slices, valid=all(r["valid"] for r in slices))
    return metrics(wave, [t * 1e12 for t in wave["time"]], mode, q, b, rows)


def metrics(wave, ts, mode, q, b, rows):
    assert ts[0] <= 5 and abs(ts[-1] - 1800) < 5
    assert all(math.isfinite(a) for vec in wave.values() for a in vec)
    assert all(a < b for a, b in zip(ts, ts[1:]))
    window = [i for i, t in enumerate(ts) if 850 <= t <= 940]
    assert len(window) >= 5
    held = "i(vlatch)" in wave
    if held:
        window = [j for j, t in enumerate(ts) if 920 <= t <= 1800.01]
    prefix = "y" if held else ""
    outs = [wave[f"v({prefix}{out})"] for out in outputs(mode)]
    bits = expected(q, b, mode)
    margin = [min((v[i] if bit else VDD - v[i]) for i in window)
              for v, bit in zip(outs, bits)]
    # Delay to the last excursion from the 20/80 band, upper sampled bound.
    bad = [i for i, t in enumerate(ts) if 457.5 <= t <= (1795 if held else 940) and any(
        (v[i] if bit else VDD - v[i]) < .8 * VDD for v, bit in zip(outs, bits))]
    cell = [(wave[f"v(q{rows-1}_{i}{c})"], (q >> i & 1) ^ bool(c))
            for i in range(4) for c in ("", "b") if f"v(q{rows-1}_{i}{c})" in wave]
    guard = min(min(v if b0 else VDD - v for v in vec) for vec, b0 in cell)
    final = min((v[-1] if b0 else VDD - v[-1]) for v, b0 in cell)
    restore = min(v[-1] for k, v in wave.items() if k.startswith("v(bl"))
    energy, idle = {}, {}
    for rail in RAILS + (("latch", "pulse") if held else ()):
        currents = wave[f"i(v{rail})"]
        energy[rail] = -1000 * VDD * sum(
            (ts[i] - ts[i-1]) * (currents[i] + currents[i-1]) / 2
            for i in range(1, len(ts)))
        j = next(i for i, t in enumerate(ts) if t >= 1660)
        idle[rail] = -1e9 * VDD * sum(
            (ts[i] - ts[i-1]) * (currents[i] + currents[i-1]) / 2
            for i in range(j+1, len(ts))) / (ts[-1] - ts[j])
    return dict(energy_fj=energy, post_nw=idle, total_fj=sum(energy.values()),
                n=len(ts), aperture_v=margin, store_v=guard, final_v=final, precharge_v=restore,
                valid=min(*margin, final, restore) >= .8 * VDD and guard > .5 * VDD,
                delay_ps=ts[bad[-1]+1] - 457.5 if bad else 0,
                aperture_nodes={k: [min(v[i] for i in window), max(v[i] for i in window)]
                                for k, v in wave.items() if k.startswith(("v(bl", "v(vs"))})


def run(task):
    key, cfg, save = task
    s = deck(**cfg)
    path = Path("reports") / key
    res = dict(key=key, cfg=cfg, sha256=hashlib.sha256(s.encode()).hexdigest(),
               fets=sum(line.startswith("N") for line in s.splitlines()))
    t = time.time()
    try:
        simulate(path, s)
        res.update(measure(path, **cfg))
        if not save:
            shutil.rmtree(path)
    except Exception as e:
        res.update(error=str(e))
        if not save and (path/"sample").exists():
            (path/"sample").unlink()
    res.update(seconds=time.time()-t)
    return res


def tasks(group):
    if group in ("matrix", "six"):
        modes = MODES[-2:] if group == "six" else MODES[:-2]
        for mode in modes:
            for q in range(16):
                for b in range(4):
                    yield f"{mode}-{q}-{b}", dict(mode=mode, q=q, b=b, pin=True), (q, b) in ((15, 3), (15, 1))
    elif group == "direct":
        for q in range(16):
            for b in range(4):
                yield f"sense-{q}-{b}", dict(mode="sense", q=q, b=b, pin=True), q == 3 and b == 3
                if b in (1, 2):
                    yield f"prime-{q}-{b}", dict(mode="clamp", q=q, b=b,
                                                  pin=True, repeat=True), False
    elif group == "repeat":
        for mode in MODES:
            for q, b in [(15, 1), (15, 3), (3, 2), (5, 1)]:
                yield f"{mode}-{q}-{b}", dict(mode=mode, q=q, b=b, pin=True,
                                               prior=True, repeat=True), q == 15 and b == 1
    elif group == "stress":
        for mode in MODES:
            for q, b in [(15, 1), (15, 2), (0, 3), (5, 3), (3, 3)]:
                for corner, temp in (("TT", 25), ("SS", 85), ("FF", 0)):
                    cfg = dict(mode=mode, q=q, b=b, pin=True, prior=True,
                               corner=corner, temp=temp)
                    yield f"{mode}-{q}-{b}-{corner}", cfg, q == 15 and b == 1 and corner == "TT"
    elif group == "sanity":
        for mode in MODES:
            for i, change in enumerate([{}, dict(full=True), dict(pin=False), dict(cap=.08),
                                        dict(cap=.02), dict(length=21), dict(step=1),
                                        dict(rows=32), dict(rows=128), dict(midcap=0),
                                        dict(solver="trap")]):
                cfg = dict(mode=mode, q=15, b=3, pin=True)
                cfg.update(change)
                yield f"{mode}-{i}", cfg, False
            if mode in ("near", "split", "clamp", "sixnear"):
                for rows in (32, 128):
                    for q, b in ((3, 3), (5, 3), (15, 1), (0, 3)):
                        yield f"{mode}-{rows}-{q}-{b}", dict(mode=mode, q=q, b=b, rows=rows,
                                                              pin=True), False
    else:
        raise ValueError(group)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("matrix", "six", "direct", "repeat", "stress", "sanity"))
    parser.add_argument("cpus", type=int)
    args = parser.parse_args()
    with ProcessPoolExecutor(args.cpus) as pool, Path("reports/data.jsonl").open("w") as f:
        for row in pool.map(run, tasks(args.group)):
            print(json.dumps(row, allow_nan=False), file=f, flush=True)
            print(row["key"], round(row["seconds"], 3), row.get("valid", "ERROR"),
                  row.get("total_fj"), flush=True)
