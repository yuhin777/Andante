"""Check E12 input images and ordered winners before either U250 launch.

Run fixtures.py INPUT PROFILE and retain the JSON alongside both board logs.
This checks the supplied scores against the lists, not the arithmetic that
produced the scores. Digests detect reused payloads, not statistical dependence.
"""
import argparse
import hashlib
import json
import math
import mmap
import re
import struct
import subprocess
from pathlib import Path


# Main heads, index heads, Top-K, bytes per KV record (per page for CSA).
PROFILES = {
    "csa": (64, 64, 512, 37376), "glm": (64, 32, 512, 528),
    "ernie": (64, 64, 2048, 1152), "kimi": (96, 32, 2048, 1152),
    "dots3": (128, 64, 2048, 1152), "mistral": (64, 32, 2048, 656),
    "axk2": (64, 64, 2048, 656),
}

# Independent extents of the four-row layouts at exactly 2^20 original
# tokens. Check the count before opening the image or reading any records.
ARENA_MIB_1M = dict(csa=169, glm=555, mistral=746, axk2=746,
                    ernie=1242, kimi=1242, dots3=1242)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check_shape(profile, length, count, size):
    require(1 <= count <= 26 and (1 << 24) <= size <= (1 << 32) and size % (64*count) == 0,
            "invalid DDR aperture or request count")
    if length == 1048576:
        require(size == count * (ARENA_MIB_1M[profile] << 20), "wrong 1 Mi-token request size")
        return
    require((count == 6 and length in (131072, 262144, 524288)) or
            (count == 2 and length == 90112 and profile == "csa") or
            (count == 1 and length == 8192 and profile in ("kimi", "dots3")),
            "expected a full-head stream or board correctness case")


def layout(root):
    # Resolve conditional layouts without running the fixture or its generator.
    macros = subprocess.check_output(["c++", "-E", "-dM", "-x", "c++", "-"],
                                     input='#include "layout.h"\n', cwd=root, universal_newlines=True)
    return {k: int(v, 0) for k, v in re.findall(
        r"^#define (\w+) (0x[\da-fA-F]+|\d+)[uU]?$", macros, re.M)}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def winners(raw, lists, live, k, label):
    scores = struct.unpack(f"<{len(raw)//4}f", raw)
    ids = struct.unpack(f"<{k}I", lists)
    require(all(map(math.isfinite, scores)), f"{label} nonfinite score")
    require(ids[-1] < live and all(a < b for a, b in zip(ids, ids[1:])),
            f"{label} noncausal, duplicated or unordered ID")
    # Prove membership in linear time. All k listed pairs reach their minimum.
    # If any unlisted pair also reaches it, the list omitted a better winner.
    cutoff, last = min((scores[i], i) for i in ids)
    count = sum(scores[i] > cutoff or (scores[i] == cutoff and i >= last) for i in range(live))
    require(count == k, f"{label} wrong Top-K or tie break")
    return dict(live=live, first_id=ids[0], last_id=ids[-1], cutoff=cutoff,
                cutoff_id=last, scores_sha256=digest(raw), ids_sha256=digest(lists))


def csa_kv(mem, h, j):
    # Hash only populated logical pages, undoing each request's physical
    # permutation. Different page addresses alone cannot prove different data.
    pages, stride = h["GLOBAL_PAGES"], h["KV_STRIDE"]
    length = h["HISTORY"]
    require(pages >= length//256 and pages & (pages-1) == 0, "invalid CSA page count")
    require(h["LOCAL_MAP"] + length//16 <= h["GLOBAL_MAP"] and
            h["GLOBAL_MAP"] + 4*pages <= h["SINK"] and h["SINK"]+256 <= h["LOCAL_KV"] and
            h["LOCAL_KV"] + 8*stride <= h["GLOBAL_KV"] and
            h["GLOBAL_KV"] + pages*stride <= h["QUERY"], "overlapping CSA pools")
    global_kv, local_kv = hashlib.sha256(), hashlib.sha256()
    for p in range(length//256):
        page, = struct.unpack_from("<I", mem, h["GLOBAL_MAP"] + p*4)
        require(page == p ^ (p >> 1) ^ ((j*(pages//2+1)) & (pages-1)),
                f"request {j} global page {p}")
        pos = h["GLOBAL_KV"] + page*stride
        global_kv.update(mem[pos:pos+stride])
    # Union of the four causal local windows. Ignore the unused ring slots.
    for token in range(length-131, length):
        p, lane = divmod(token, 64)
        page, = struct.unpack_from("<I", mem, h["LOCAL_MAP"] + p*4)
        require(page == (5*p+3+j) % 8, f"request {j} local page {p}")
        pos = h["LOCAL_KV"] + page*stride
        local_kv.update(mem[pos+576*lane:pos+576*(lane+1)])
        local_kv.update(mem[pos+36864+8*lane:pos+36864+8*lane+7])
    return dict(main_kv=global_kv.hexdigest(), local_kv=local_kv.hexdigest())


def request(root, profile, h, mem, j):
    main, heads, k, stride = PROFILES[profile]
    length, arena = h["HISTORY"], h["REQUEST_BYTES"]
    csa = profile == "csa"
    window = 128 if profile == "ernie" else 0
    live = [(length-3+r)//4 if k == 512 else length-3+r-window for r in range(4)]
    n = live[-1]
    base = (1 << 32) + j*arena
    q, key, ids = h["INDEX_Q"], h["INDEX_K"], h["INDEX_IDS"]
    scores, pitch = h["SCORES"], 1 << h["SCORE_LOG2"]
    query, output = h["QUERY"], h["OUTPUT"]
    q_size = main * (1024 if csa or profile == "glm" else 1152)
    q_pitch = 128*1152 if stride == 1152 else q_size
    o_pitch = (128 if stride == 1152 else 64)*1024
    require(q == 4096 and key == 65536 and key+68*n <= scores and 4*n <= pitch and
            scores+4*pitch <= ids and ids+16*k <= h["LOCAL_MAP" if csa else "GLOBAL_MAP"] and
            query+4*q_pitch <= output and output+4*o_pitch <= (h["LSE"] if csa else arena) and
            (not csa or h["LSE"]+1024 <= arena), "overlapping request regions")
    require(mem[ids:ids+16*k] == b"\xa5"*(16*k), f"request {j} prefilled IDs")
    for tile in range(2):
        off = tile*128
        desc = struct.unpack_from("<3Q4I", mem, off)
        flags = 8 + 2*(heads == 64) + (k == 2048)
        expect = (base+q+144*heads*tile, base+key, base+ids+8*k*tile, n//16, flags,
                  live[2*tile], live[2*tile+1])
        require(desc == expect and not any(mem[off+40:off+128]),
                f"request {j} descriptor {tile}, observed {desc}, expected {expect}")
    if csa:
        hashes = csa_kv(mem, h, j)
    else:
        mapping, kv = h["GLOBAL_MAP"], h["GLOBAL_KV"]
        require(mapping+4*length+(4*main if window else 0) <= kv and kv+stride*length <= query,
                "overlapping token regions")
        entries = struct.iter_unpack("<I", bytes(mem[mapping:mapping+4*length]))
        require(all(i == t for i, (t,) in enumerate(entries)), f"request {j} identity map")
        hashes = dict(main_kv=digest(mem[kv:kv+stride*length]))
    queries = hashlib.sha256()
    for r in range(4):
        start = query + r*q_pitch
        queries.update(mem[start:start+q_size])
    hashes.update(index_q=digest(mem[q:q+4*heads*72]), index_k=digest(mem[key:key+n*68]),
                  main_q=queries.hexdigest())

    score_file = root/f"scores{j}.bin" if csa else root/"expected/scores.bin"
    id_file = root/f"expected_ids{j}.bin" if csa else root/"expected/ids.bin"
    count = 1 if csa else h["REQUEST_COUNT"]
    require(score_file.stat().st_size == count*16*n and id_file.stat().st_size == count*16*k,
            "incorrect score or ID file length")
    rows = []
    with score_file.open("rb") as values, id_file.open("rb") as lists:
        if not csa:
            values.seek(j*16*n)
            lists.seek(j*16*k)
        for r, bound in enumerate(live):
            rows.append(winners(values.read(n*4), lists.read(k*4), bound, k, f"request {j} row {r}"))
    return dict(request=j, logical_base=hex(base), payload_sha256=hashes, rows=rows)


def verify(root, profile):
    h = layout(root)
    main, heads, k, stride = PROFILES[profile]
    length, count, arena = h["HISTORY"], h["REQUEST_COUNT"], h["REQUEST_BYTES"]
    check_shape(profile, length, count, count*arena)
    require(h["DDR_BASE"] == 1 << 32 and h["SUFFIX_ROWS"] == 4 and h["HEAD_BATCHES"]*8 == main
            and h.get("MAIN_HEADS", 64) == main and h["INDEX_HEADS"] == heads and
            h["INDEX_TOPK"] == k and h["KV_STRIDE"] == stride and
            h.get("WINDOW", 0) == (128 if profile == "ernie" else 0), "profile or head mismatch")
    records = []
    with (root/"input.bin").open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as image:
        require(len(image) == count*arena, "input size disagrees with layout")
        for j in range(count):
            with memoryview(image)[j*arena:(j+1)*arena] as mem:
                records.append(request(root, profile, h, mem, j))
        checksum = digest(image)
    for key in records[0]["payload_sha256"]:
        require(len({r["payload_sha256"][key] for r in records}) == count,
                f"reused {key} payload across requests")
    return dict(profile=profile, history=length, requests=count, request_bytes=arena,
                main_heads=main, index_heads=heads, top_k=k, input_sha256=checksum,
                layout_sha256=digest((root/"layout.h").read_bytes()), records=records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("profile", choices=PROFILES)
    args = parser.parse_args()
    print(json.dumps(verify(args.input, args.profile), indent=2, allow_nan=False))
