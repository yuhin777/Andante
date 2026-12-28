"""Build per-request Main KV templates from the frozen V10 prepared fixtures.

Run python -m sm120.model.v11.main_trace --help from the worktree root.
The templates contain pool-relative byte offsets. Allocation bases are unknown.
"""

import argparse
import csv
import hashlib
import io
import itertools
import json
import math
from pathlib import Path
import struct

import numpy as np


MAGIC = 0x31314D41
HEADER = struct.Struct("<8I")
INVALID = 0xFFFFFFFF
ROWS = 1024
LENGTHS = (131072, 262144, 524288, 1048576)
OFFSETS = (200000, 300000, 400000)
# KV record width, head passes, Main heads, recorded kernel prefix.
SWAP = "void sparse_mla_prefill_swapab_kernel"
DUAL = "void sparse_mla_prefill_mg_dual_kernel"
SGLANG = "_sparse_mla_prefill_kernel"
GEOMETRY = {
    "ax": (656, 1, 64, SWAP),
    "csa": (584, 2, 64, DUAL),
    "dots_bf": (1152, 4, 128, SGLANG),
    "ernie": (1152, 4, 64, "sparse_mla_kernel"),
    "glm": (528, 1, 64, SWAP),
    "kimi": (1152, 3, 96, SGLANG),
    "mistral": (656, 1, 64, SWAP),
}
GRID = tuple(itertools.product(GEOMETRY, LENGTHS, OFFSETS))
OP = Path("level2-sm120/e05-operator/results")
SPACE = Path("level2-sm120/e07-design-space/results")
COUNTERS = SPACE / "20261222-contention/input/counters.csv"
COUNTERS_SHA = "beaf5d83d2a97a5dacddcf79495f03eec56d097d336d7cdc4017c8d2dc9fd51e"
FOOTPRINT = OP / "20261222-cache/history/tables/footprint.csv"
FOOTPRINT_SHA = "4acbc1ba10a5f6e7aa83505382600df3317ef187ba76d8017ce1f1138b3896ea"


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _read(path, expected):
    data = path.read_bytes()
    _check(_sha(data) == expected, f"Digest mismatch for {path}")
    return data


def _table(path, expected):
    rows = list(csv.DictReader(io.StringIO(_read(path, expected).decode("utf8"))))
    table = {(r["profile"], int(r["length"]), int(r["offset"])): r for r in rows}
    _check(len(rows) == len(GRID) and table.keys() == set(GRID), f"Wrong grid in {path}")
    return table


def _philox(thread, seed, block=0):
    """Philox4x32-10 for the CUDA page shuffler's small integer seeds."""
    mask = (1 << 32) - 1
    a, b, c, d = block, 0, thread, 0
    x, y = seed, 0
    for _ in range(10):
        left, right = a * 0xD2511F53, c * 0xCD9E8D57
        a, b = (right >> 32) ^ b ^ x, right & mask
        c, d = (left >> 32) ^ d ^ y, left & mask
        x, y = (x + 0x9E3779B9) & mask, (y + 0xBB67AE85) & mask
    return a, b, c, d


def _pages(n, seed):
    """Replay torch 2.11 CUDA randperm(int32) only for the compact CSA grid."""
    _check(n in (18, 512, 1024, 2048, 4096), "Unsupported compact page count")
    bits = math.ceil(math.log2(n - (6 * n * n + 1) / (12 * math.log(0.9))))
    x, y, _, _ = _philox(np.arange(n, dtype=np.uint64), seed)
    # random_(INT_MIN, INT_MAX) combines the first two 32-bit lanes.
    # 2**32 == 1 mod (2**32-1), and the signed base vanishes below bit 31.
    keys = ((x + y) % (2**32 - 1)) & (2**bits - 1)
    pages = np.argsort(keys, kind="stable").astype("<i4")
    ties = np.flatnonzero(np.diff(keys[pages]) == 0)
    # The authenticated fixtures contain at most pairs. Refuse to generalize
    # the two-element Fisher-Yates path to arbitrary CUDA RNG configurations.
    _check(not np.any(np.diff(ties) == 1), "Unsupported multiway page-key tie")
    for i in ties:
        if _philox(int(i), seed, block=1)[0] % 2 == 0:
            pages[i], pages[i + 1] = pages[i + 1], pages[i]
    return pages


def _physical(profile, length, seed, ids):
    """Recreate the kernel input maps before packing addresses."""
    visible = np.arange(length - ROWS + 1, length + 1, dtype="<i4")[:, None]
    ratio = 4 if profile in ("glm", "csa") else 1
    frontier = (visible - (128 if profile == "ernie" else 0)) // ratio
    _check(np.all(ids[:, :1] >= 0) and np.all(ids[:, -1:] < frontier)
           and np.all(ids[:, 1:] > ids[:, :-1]), "Invalid sorted candidate support")
    lane = np.arange(128, dtype="<i4")
    if profile == "csa":
        # Compact local pool holds 18 pages. Keep the original pool-relative
        # slots for hashing before assigning non-overlapping address ranges.
        local = visible - 128 - (length - 1152) + lane
        local = _pages(18, seed + 11)[local // 64] * 64 + local % 64
        extra = _pages(length // 256, seed + 13)[ids // 64] * 64 + ids % 64
        maps = {"local": _sha(local), "compressed": _sha(extra)}
        slots = np.concatenate((local, extra + 1152), axis=1)
        return slots // 64 * 37376 + slots % 64 * 576, maps
    width = GEOMETRY[profile][0]
    if profile in ("glm", "ernie"):
        body = (ids[:, :, None] * ratio + np.arange(ratio, dtype="<i4")).reshape(ROWS, -1)
        tail = frontier * ratio + lane
        tail[tail >= visible] = -1
        slots = np.concatenate((body, tail), axis=1)
        return np.where(slots < 0, -1, slots * width), {"mapped": _sha(slots)}
    return ids * width, {}


def footer(address):
    """CSA scale bytes start separately within the same page as the payload."""
    return address // 37376 * 37376 + 36864 + address % 37376 // 576 * 8


def _union(starts, width, size):
    """Size of the distinct aligned sectors or lines touched by sorted records."""
    last = (starts + (576 if width == 584 else width) - 1) // size
    first = starts // size
    count = int((last - first + 1).sum()) - np.count_nonzero(last[:-1] == first[1:])
    if width == 584:
        count += 1 + np.count_nonzero(np.diff(footer(starts) // size))
    return int(count * size)


def _fixture(archive, profile, length, offset, ref):
    case = f"{offset}/{length}/{profile}"
    folder = archive / OP / "20261221-prepared-batch/gpu/artifacts/confirmed" / case
    run = json.loads(_read(folder / "run.json", ref["sha256"]))
    first = run["requests"][0]
    seed = offset + (713 if profile == "csa" else 20261210)
    _check((run["schema"], run["boundary"], run["tier"]) ==
           ("sm120.prepared.v1", "prepared_sparse", "confirm"), f"Wrong fixture {case}")
    _check((run["workload"], run["context"], run["seed_offset"], run["rows"]) ==
           (profile, length, offset, ROWS) and run["device"]["uuid"] == ref["uuid_5090"],
           f"Wrong source {case}")
    _check((first["workload"], first["context"], first["seed"], first["rows"]) ==
           (profile, length, seed, ROWS), f"Wrong request {case}")
    width, passes, heads, kernel = GEOMETRY[profile]
    kernels = [k for k in run["dispatch"]["kernels"] if "sparse_mla" in k]
    _check(len(kernels) == (passes if kernel == SGLANG else 1)
           and all(k.startswith(kernel) for k in kernels)
           and (profile == "csa" or first["validation"]["heads"] == heads),
           f"Wrong attention dispatch {case}")
    cols = 512 if profile in ("glm", "csa") else 2048
    digest = ref["ids_sha256"]
    _check(run["ids"] == dict(file="first.i32", sha256=digest, dtype="<i4", shape=[ROWS, cols])
           and first["ids_sha256"] == digest, f"Wrong ID metadata {case}")
    raw = _read(folder / "first.i32", digest)
    ids = np.frombuffer(raw, dtype="<i4").reshape(ROWS, cols)

    # Bind the exact request-zero addresses to the historical 5080 replay.
    # No measured time, traffic or performance ratio enters the template.
    path = archive / SPACE / "20261221-model-audit/calibration" / ref["raw"]
    replay = json.loads(_read(path.with_suffix(".json"), ref["replays_sha256"]))
    row = replay["cases"][int(ref["range_id"])]
    fields = ("workload", "context", "seed", "contract", "ids_sha256", "maps_sha256")
    _check(replay["device"]["uuid"] == ref["uuid_5080"] and replay["address_replay"]
           and replay["stages"] == ["mapping", "attention"] and replay["batch"] == 1
           and row["key"] == case and row["reference_sha256"] == ref["sha256"]
           and all(row["request"][k] == first[k] for k in fields), f"Wrong replay {case}")
    addresses, maps = _physical(profile, length, seed, ids)
    _check(maps == first["maps_sha256"] == json.loads(ref["maps_sha256"]),
           f"Wrong physical map {case}")
    visits = int(np.count_nonzero(addresses != -1))
    _check((width, passes, visits) == tuple(int(ref[k]) for k in
           ("record_bytes", "head_passes", "visits")), f"Wrong layout {case}")
    words = addresses.astype("<u4", copy=False)
    header = HEADER.pack(MAGIC, ROWS, words.shape[1], width, passes, heads, length, offset)
    return header + words.tobytes()


def build(archive: Path, profile: str, length: int, offset: int) -> bytes:
    """Return one verified template. Pass the top-level archive directory."""
    key = profile, length, offset
    _check(key in GRID, f"Unknown projection case {key}")
    ref = _table(archive / COUNTERS, COUNTERS_SHA)[key]
    data = _fixture(archive, *key, ref)
    # Verify the serialized offsets against archived set cardinalities.
    hist = _table(archive / FOOTPRINT, FOOTPRINT_SHA)[key]
    words = np.frombuffer(data, dtype="<u4", offset=HEADER.size)
    # A direct sort avoids allocating a hash table for millions of offsets.
    valid = words[words != INVALID]
    valid.sort()
    starts = valid[np.r_[True, valid[1:] != valid[:-1]]]
    width = GEOMETRY[profile][0]
    _check(starts.size == int(hist["kv_unique"])
           and _union(starts, width, 32) == int(hist["mapped_32B_union_B"])
           and _union(starts, width, 128) == int(hist["mapped_128B_union_B"]),
           f"Wrong physical footprint {key}")
    return data


def _save(path, data):
    if path.exists():
        _read(path, _sha(data))
    else:
        with path.open("xb") as fh:
            fh.write(data)
        _read(path, _sha(data))


def export(archive, out):
    """Write all 84 immutable templates, a provenance table and checksums."""
    refs = _table(archive / COUNTERS, COUNTERS_SHA)
    out.mkdir(parents=True, exist_ok=True)
    manifest = io.StringIO()
    sums = []
    writer = csv.writer(manifest, lineterminator="\n")
    writer.writerow(("file", "bytes", "sha256", "run_sha256", "ids_sha256", "maps_sha256",
                     "replays_sha256", "slots_per_row", "width", "passes", "heads", "visits"))
    for key in GRID:
        name = "{}-{}-{}.bin".format(*key)
        data = build(archive, *key)
        _save(out / name, data)
        digest = _sha(data)
        ref = refs[key]
        writer.writerow((name, len(data), digest, ref["sha256"], ref["ids_sha256"],
                         ref["maps_sha256"], ref["replays_sha256"],
                         *HEADER.unpack_from(data)[2:6], ref["visits"]))
        sums.append(f"{digest}  {name}\n")
    payload = manifest.getvalue().encode()
    _save(out / "manifest.csv", payload)
    sums.append(f"{_sha(payload)}  manifest.csv\n")
    _save(out / "SHA256SUMS", "".join(sums).encode())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True, help="Main checkout archive directory")
    parser.add_argument("--out", type=Path, required=True, help="Run-specific maps/ directory")
    args = parser.parse_args()
    export(args.archive, args.out)
    print(f"Verified {len(GRID)} Main KV templates in {args.out}")
