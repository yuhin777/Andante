"""Reduce untimed 5080 captures to verified per-tile KV demand."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from model.sm120.frontend.prefill import PROFILES, mapped_ids
from model.sm120.prefill import LENGTHS, ROWS

# Pin implementation descriptions emitted by the versioned native drivers.
_BACKENDS = {
    "csa": "46d6090c948dc528cc8bfdd3251ac0d7160b4f53b8d4d6b4794167df60a8608a",
    "ernie": "bdb354dfcbfc8cd3c0f5ef769b0f985af52c648e48c91a392914bb9ff4df2b4b",
    "glm": "e43ba2e0f50c84de5a6d9b8d303a0ce4053c96ce8b21b24742ae50ff8ff04132",
    "kimi": "9bd0518309b62c6ddc1e79eb490f79818cc969c92b8dcaa6f55ffc4e13744a32",
    "mistral": "1b4343cc6e09634ce12805c06bcce9f1234174049d1f7fa45f5d2b3b36b8a6b7",
}


def verify(ok, label):
    if not ok:
        raise ValueError(f"Capture mismatch: {label}")


def read_array(directory, spec, shape, dtype="<i4"):
    name = spec["file"]
    verify(Path(name).name == name and spec["shape"] == list(shape) and spec["dtype"] == dtype,
           name)
    raw = (directory / name).read_bytes()
    verify(len(raw) == 4 * shape[0] * shape[1] and sha256(raw).hexdigest() == spec["sha256"], name)
    return struct.iter_unpack(f"<{shape[1]}{dtype[1]}", raw)


def page_slots(ids, table):
    result = tuple(table[x // 64] * 64 + x % 64 for x in ids)
    verify(min(result) >= 0, "page table")
    return result


def reduce_capture(directory, profile, length, sources):
    name = profile.name
    raw = (directory / (name + ".json")).read_bytes()
    data = json.loads(raw)
    device, checks = data["device"], data["validation"]
    verify(data["workload"] == name and data["context"] == length and data["rows"] == ROWS
           and data["batch"] == 1 and data["topk"] == profile.k and data["mode"] == "check"
           and data["inputs"] == "prepared" and data["replay_exact"] is True
           and checks["rows"] == ROWS and checks["selected_score_bits_sha256"]
           and data["seed"] == (713 if name == "csa" else 20261210)
           and sha256(checks["backend"].encode()).hexdigest() == _BACKENDS[name]
           and data["source_hashes"] == sources and device["sms"] == 84
           and device["name"] == "NVIDIA GeForce RTX 5080" and device["capability"] == [12, 0],
           name)
    ids = read_array(directory, data["ids"], (ROWS, profile.k))
    maps = data["mappings"]
    if name == "csa":
        attn = checks["attention"]
        verify(checks["ids_sha256"] == data["ids"]["sha256"]
               and checks["slots_sha256"] == maps["compressed"]["sha256"]
               and checks["output_sha256"] == data["output_sha256"]
               and attn["relative_rms"] <= attn["relative_rms_limit"]
               and attn["archive_tolerance_misses"] <= attn["elements"] * attn["archive_miss_fraction_limit"],
               "CSA validation")
        verify(checks["lse"]["sink_included"] and checks["lse"]["base"] == 2
               and checks["lse"]["max_abs"] <= checks["lse"]["atol"]
               and checks["attention"]["fp8_weight_bound_violations"] == 0, name)
        read_array(directory, data["lse"], (ROWS, 64), "<f4")
        local = read_array(directory, maps["local"], (ROWS, 128))
        compressed = read_array(directory, maps["compressed"], (ROWS, 512))
        table_l = next(read_array(directory, maps["table_local"], (1, length // 64)))
        table_c = next(read_array(directory, maps["table_compressed"], (1, length // 256)))
    else:
        verify(all(checks[k] is True for k in ("ids_exact", "mapped_support_exact", "scores_exact"))
               and checks["attention_heads"] == (96 if name == "kimi" else 64), name)
        if name in ("glm", "ernie"):
            mapped = read_array(directory, maps["mapped"], (ROWS, 2176))
        else:
            verify(not maps, name)

    distinct_main, distinct_local = set(), set()
    tiles, visits = [], 0
    for row, words in enumerate(ids):
        n = length - ROWS + row + 1
        selected, window = mapped_ids(profile, n, words, n // 4 if name == "csa" else None)
        if name == "csa":
            selected, window = page_slots(selected, table_c), page_slots(window, table_l)
            verify(selected == next(compressed) and window == next(local), (name, row))
        elif name in ("glm", "ernie"):
            selected, window = selected + window, ()
            verify(selected + (-1,) * (2176 - len(selected)) == next(mapped), (name, row))
        distinct_main.update(selected)
        distinct_local.update(window)
        visits += len(selected) + len(window)
        if (row + 1) % profile.rows == 0:
            tiles.append(dict(distinct=len(distinct_main) + len(distinct_local), visits=visits))
            distinct_main.clear()
            distinct_local.clear()
            visits = 0
    return dict(manifest_sha256=sha256(raw).hexdigest(), ids_sha256=data["ids"]["sha256"],
                backend=checks["backend"], seed=data["seed"], tiles=tiles)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captures", type=Path, required=True)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    sources = json.loads(args.sources.read_bytes())
    results = {name: {str(n): reduce_capture(args.captures / str(n), profile, n, sources)
                      for n in LENGTHS} for name, profile in PROFILES.items()}
    with args.out.open("x") as f:
        json.dump(results, f, indent=2, sort_keys=True)
        f.write("\n")


if __name__ == "__main__":
    main()
