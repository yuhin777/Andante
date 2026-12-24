"""Register and fit Main read/write traffic on the 5080 independently of time."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import subprocess


FIELDS = ("l2_read_bytes", "l2_write_bytes", "dram_read_bytes", "dram_write_bytes")
EMPTY = (0, 0, 0, 0)
REF = "beaf5d83d2a97a5dacddcf79495f03eec56d097d336d7cdc4017c8d2dc9fd51e"
SUMS = "ab2112f92eea638cc2d004b0504d3ed224d54987d0f31bcfc3a442efe7fe254e"
AUX = ("read", "write", "writeback", "cold_read")


def check(test, why):
    if not test:
        raise ValueError(why)


def write(path, rows):
    rows = list(rows)
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def select(row):
    return row["profile"], int(row["length"]), int(row["offset"])


def historical(maps, path):
    check(digest(path) == REF and digest(maps / "SHA256SUMS") == SUMS, "Frozen input mismatch")
    table = {select(r): r for r in read(path)}
    sums = [row.split() for row in (maps / "SHA256SUMS").read_text().splitlines()]
    check(len(sums) == 85 and len(table) == 84, "Missing requests")
    for sha, name in sums:
        check(digest(maps / name) == sha, name)
    for r in read(maps / "manifest.csv"):
        n, length, offset = r["file"][:-4].split("-")
        ref = table[n, int(length), int(offset)]
        for k in ("ids_sha256", "maps_sha256", "replays_sha256", "visits"):
            check(r[k] == ref[k], k)
    return table


def template(maps, key):
    return maps / "{}-{}-{}.bin".format(*key)


def training(key):
    return key[1] in (131072, 262144) and key[2] == 200000


def args(path, aux, *, policy="lru", mib=96, ways=16, stride=256, seed=13, merge=32,
         slots=16384, latency=852, lanes=170, variant="base", passes=3):
    return tuple(map(str, (path, policy, mib, ways, stride, seed, merge, slots, latency,
                           lanes, variant, passes, *aux)))


def solo(engine, path, aux, **kw):
    # A deterministic arrival prior (2.73 GHz normalization), never the
    # profiled span or the measured DRAM bytes of the scored request.
    import struct
    with path.open("rb") as f:
        _, rows, cols, width, passes, _, _, _ = struct.unpack("<8I", f.read(32))
    duration = rows * cols * width * passes * 2.73 / 911.4752071876343
    cfg = dict(mib=64, lanes=84, stride=64)
    cmd = [engine, "solo", *args(path, aux, **(cfg | kw))]
    raw = subprocess.check_output(cmd, text=True, input=str(duration))
    return json.loads(raw)


def calibrate(engine, maps, table, profile):
    keys = sorted(k for k in table if k[0] == profile and training(k))
    check(len(keys) == 2, profile)
    raw = [solo(engine, template(maps, k), EMPTY) for k in keys]
    # Separate cold ID ingress, rounded KV loads and residual range traffic.
    # Clamp the residual of each direction to its own L2 traffic.
    read_l2 = max(0, mean(int(table[k][FIELDS[0]]) - q["kv_rounded"] - q["id_bytes"]
                          for k, q in zip(keys, raw)))
    write = mean(int(table[k][FIELDS[1]]) for k in keys)
    wb = min(write, mean(int(table[k][FIELDS[3]]) for k in keys))
    raw = [solo(engine, template(maps, k), (read_l2, write, wb, 0)) for k in keys]
    left = mean(int(table[k][FIELDS[2]]) - q["kv_rounded"] * q["kv_fraction"] - q["id_bytes"]
                for k, q in zip(keys, raw))
    return dict(profile=profile, read=read_l2, write=write, writeback=wb,
                cold_read=min(read_l2, max(0, left)), raw_residual=left)


def coefficients(path):
    return {r["profile"]: tuple(float(r[k]) for k in AUX) for r in read(path)}


def predict(engine, maps, key, aux, **kw):
    q = solo(engine, template(maps, key), aux, **kw)
    rd, wr, wb, cold = aux
    lr = q["kv_rounded"] + q["id_bytes"] + rd
    dr = q["kv_fraction"] * q["kv_rounded"] + q["id_bytes"] + cold
    return dict(profile=key[0], length=key[1], offset=key[2], **q,
                **{"pred_" + field: v for field, v in zip(FIELDS, (lr, wr, dr, wb))})


def score(row, obs):
    for f in FIELDS:
        value = float(obs[f])
        check(value > 0, f)
        row["obs_" + f] = value
        row["err_" + f] = 100 * (row["pred_" + f] / value - 1)
    for link in ("l2", "dram"):
        for kind in ("pred_", "obs_"):
            row[kind + link] = sum(row[kind + link + "_" + op + "_bytes"] for op in ("read", "write"))
        row["err_" + link] = 100 * (row["pred_" + link] / row["obs_" + link] - 1)
    for kind in ("pred_", "obs_"):
        row[kind + "reuse"] = 1 - row[kind + "dram_read_bytes"] / row[kind + "l2_read_bytes"]
    row["reuse_err_pp"] = 100 * (row["pred_reuse"] - row["obs_reuse"])
    return row


def run(engine, maps, original, out, workers):
    table = historical(maps, original)
    profiles = sorted(set(k[0] for k in table))
    out.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(workers) as pool:
        write(out / "calibration.csv",
              pool.map(lambda p: calibrate(engine, maps, table, p), profiles))
        fit = coefficients(out / "calibration.csv")

        def diagnostic(k):
            pred = predict(engine, maps, k, fit[k[0]])
            check(pred["kv_logical"] == int(table[k]["kv_bytes"]), "Logical records")
            return dict(panel="calibration" if training(k) else "archive", **score(pred, table[k]))

        write(out / "historical.csv", pool.map(diagnostic, sorted(table)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("engine", "maps", "original", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    run(**vars(p.parse_args()))
