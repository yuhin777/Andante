#!/usr/bin/env python3
"""Reconstruct logical visits and physical pages from accepted E12 requests."""
import argparse
import gzip
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct

from phases import require
from report import hashes


# Arena size, score rows, external IDs, local map, global map, local page
# pool, global page pool and query region. The BF16 case has one identity map.
REGIONS = {
    24576: (1 << 24, 0x100000, 0x140000, 0x150000, 0x151000, 0x180000, 0x200000, 0xc00000),
    90112: (1 << 25, 0x200000, 0x280000, 0x290000, 0x292000, 0x300000, 0x380000, 0x1800000),
    14336: (1 << 25, 0x110000, 0x160000, 0x180000, 0x180000, 0x200000, 0x200000, 0x1300000),
}


def analyze(folder):
    env = dict(item.split("=") for item in (folder/"environment").read_text().splitlines()[-1].split())
    history, batches = int(env["HISTORY"]), int(env["HEAD_BATCHES"])
    stride, scores, ids, local_map, global_map, local, pool, query = REGIONS[history]
    bf16 = history == 14336
    cohorts = 1 if bf16 else batches//2
    top = 2048 if bf16 else 512
    n = top if bf16 else top+128
    result = {"arena_bytes_per_request": stride, "logical_visits_per_head_row": n,
              "cohorts_per_row": cohorts, "active_heads": 8*batches}
    for mode in ("native", "mixed"):
        directory = folder/mode
        expected = hashes(directory/"samples.sha256")
        sizes, counts = Counter(), Counter()
        physical, logical = set(), set()
        per_request = [Counter(), Counter()]
        for core in (0, 1):
            def trace(prefix, fmt):
                name = f"{prefix}{core}.bin"
                data = gzip.decompress((directory/(name+".gz")).read_bytes())
                require(hashlib.sha256(data).hexdigest() == expected[name], name+" digest")
                return list(struct.iter_unpack(fmt, data))

            maps = trace("maploads", "<I")
            residual = trace("loads", "<I")
            require(len(maps) == 4*n*cohorts and len(residual) == (0 if bf16 else 9*len(maps)),
                    "incorrect lane access count")
            kv = []
            for addr, metadata in trace("copies", "<II"):
                req, relative = divmod(addr, stride)
                require(req < 2, "cross-arena copy")
                length = 128*(metadata & 1023)
                if relative < 0x10000:
                    kind = "index_q"
                elif relative < scores:
                    kind = "index_k"
                elif relative < ids:
                    kind = "score_pass"
                    if (relative-scores) % (131072 if history == 90112 else 65536) == 0:
                        per_request[req]["score_passes"] += 1
                elif relative < local_map:
                    kind = "id_reload"
                elif relative >= query:
                    kind = "main_q"
                else:
                    require(local <= relative < query, "unclassified DMA source")
                    if bf16:
                        require(length == 1152 and (relative-pool) % 1152 == 0, "BF16 pitch")
                        kind = "bf16_kv"
                    else:
                        require(length in (128, 384), "CSA fragment size")
                        if length == 128:
                            require(kv and kv[-1]+448 == addr, "rotary fragment address")
                        kind = "rotary_kv" if length == 128 else "fp8_kv"
                    if length != 128:
                        kv.append(addr)
                counts[kind] += 1
                sizes[kind] += length
            require(len(kv) == len(maps), "one page lookup per gather visit")
            for ordinal, ((map_addr,), addr) in enumerate(zip(maps, kv)):
                req, rel = divmod(addr, stride)
                row = core+2*((ordinal//(n*cohorts)) % 2)
                require(req == ordinal//(2*n*cohorts) == map_addr//stride, "wrong request")
                key = "local" if rel < pool else "global"
                base = local_map if key == "local" else global_map
                page, align = divmod(map_addr % stride - base, 4)
                require(page >= 0 and not align, "page word")
                if bf16:
                    slot = (rel-pool)//1152
                    require(page == slot < history-3+row, "BF16 identity lookup")
                else:
                    slot, offset = divmod(rel-(local if key == "local" else pool), 37376)
                    position, byte = divmod(offset, 576)
                    require(not byte and position < 64, "CSA page record")
                    if key == "local":
                        require(slot == ((5*page+3+req) & 7), "local page permutation")
                        require(page*64+position == history-4-127+row+ordinal%n, "local order")
                    else:
                        salt = 257 if history == 90112 else 129
                        require(slot == (page ^ (page >> 1) ^ (salt*req)), "compressed page permutation")
                        require(page*64+position < (history-3+row)//4, "compressed causal bound")
                    # Trace order is 64 sets of eight scalar residual reads,
                    # then one footer access for each of the same 64 visits.
                    tile, j = divmod(ordinal, 64)
                    off = tile*576+8*j
                    require(all(residual[off+k][0] == addr+384+8*k for k in range(8)), "residual read")
                    footer = req*stride + (local if key == "local" else pool) + slot*37376 + 36864
                    require(residual[tile*576+512+j][0] == footer+position*8, "footer read")
                logical.add((req, key, page))
                physical.add((req, key, slot))
                per_request[req][key+"_visits"] += 1
        require(sizes["id_reload"] == (0 if mode == "native" else 8*4*top), "ID traffic")
        require((sizes["score_pass"] > 0) == (mode == "native"), "score pass assignment")
        for req in range(2):
            require(per_request[req]["global_visits"] == top*cohorts*4, "missing selected entries")
            require(per_request[req]["local_visits"] == (0 if bf16 else 128*cohorts*4), "local window")
            for key in ("local", "global"):
                unit = "entries" if bf16 else "pages"
                for name, values in [("logical", logical), ("physical", physical)]:
                    per_request[req][f"distinct_{name}_{key}_{unit}"] = sum(
                        r == req and region == key for r, region, _ in values)
        result[mode] = dict(tma_operations=counts, requested_tma_bytes=sizes, request=per_request,
                            scalar_map_bytes=n*4*cohorts*8,
                            scalar_residual_and_footer_bytes=0 if bf16 else n*9*8*cohorts*8)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    print(json.dumps(analyze(parser.parse_args().evidence), indent=2))
