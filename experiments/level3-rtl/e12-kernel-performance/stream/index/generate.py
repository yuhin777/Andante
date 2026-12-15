"""Bind the existing bounded MXFP4 oracle to one independently built shape."""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5] / "openbpu4"
PROFILES = {
    "glm": (32, 512), "csa": (64, 512), "ernie": (64, 2048), "kimi": (32, 2048),
    "mistral": (32, 2048), "dots3": (64, 2048), "axk2": (64, 2048),
}


def layout(profile, length, requests, scores, ties=False):
    if not 1 <= requests <= 26 or length < 131:
        raise ValueError("need 1..26 requests and at least 131 original tokens")
    heads, k = PROFILES[profile]
    remote = profile == "ernie"
    live = length // 4 if k == 512 else length - 128 * remote
    keys = (live + 63) // 64 * 64
    if live > (131072 if k == 512 else 524288):
        raise ValueError("live bound exceeds the Folded descriptor limit")
    if scores == "auto":
        scores = "unroll4" if keys <= 8192 else "ddr"
    local = scores != "ddr"
    if local and keys > 8192:
        raise ValueError("SMEM score and histogram overlap")
    resident = local or (k == 512 and keys <= 12288)
    stride = (4 * keys - 1).bit_length()
    score_base = (0x10000 + 68 * keys + 4095) & -4096
    ids = score_base + (4 << stride)
    # The production XRT wrapper rejects DDR apertures below 16 MiB.
    arena = max(1 << 24, 1 << (ids + 16 * k + 4095).bit_length())
    live_expr = "((n)/4)" if k == 512 else "((n)-128)" if remote else "(n)"
    return f"""#pragma once
#define PROFILE "{profile}"
#define HISTORY {length}
#define INDEX_HEADS {heads}
#define INDEX_TOPK {k}
#define INDEX_LIVE(n) {live_expr}
#define INDEX_KEYS(n) ((INDEX_LIVE(n)+63)/64*64)
#define REMOTE_ONLY {int(remote)}
#define WORKERS 2
#define CSA_K INDEX_TOPK
#define CSA_TOPK_12K {int(resident)}
#define CSA_SMEM_SCORES {int(local)}
#define CSA_HIST4 {int(scores == "unroll4")}
{"#define LOCAL_SCORE_OFFSET 0x4000" if local else ""}
#define TIES {int(ties)}
#define SUFFIX_ROWS 4
#define HEAD_BATCHES 0
#define DDR_BASE 0x100000000
#define REQUEST_COUNT {requests}
#define REQUEST_BYTES {arena:#x}
#define INDEX_Q 0x001000
#define INDEX_K 0x010000
#define SCORES {score_base:#x}
#define SCORE_LOG2 {stride}
#define INDEX_IDS {ids:#x}
#define LIST 0x0800e000
#define LOCAL_MAP REQUEST_BYTES
#define LOCAL_KV REQUEST_BYTES
#define SINK REQUEST_BYTES
#define QUERY REQUEST_BYTES
"""


def oracle():
    # Select the shared reference helpers from the fixed CSA harness.
    source = (ROOT / "sim/fixture.cpp").read_text()
    consumer = (ROOT / "test/kernel/reference/consumer_ref.h").read_text()
    chunks = [source[source.index("namespace {"):source.index("static_assert(max_keys")],
              source[source.index("void check("):source.index("unsigned query_offset")],
              source[source.index("using Dot ="):source.index('#include "../test/kernel/reference/k32_ref.h"')],
              consumer[consumer.index("unsigned score_passes("):consumer.index("void check_addresses(")]]
    text = "\n".join(chunks)
    for old, new in [
        ("return INDEX_KEYS(length - rows + row + 1)", "return INDEX_LIVE(length - rows + row + 1)"),
        ("ids.resize(k);", "ids.resize(k, UINT32_MAX);"),
        ("if (live <= 12288) return 1;", """if (CSA_SMEM_SCORES || live <= k) return 0;
    if (live <= (CSA_TOPK_12K ? 12288u : 8192u)) return 1;"""),
        ("requests = REQUEST_COUNT, batches = HEAD_BATCHES", "requests = REQUEST_COUNT"),
    ]:
        if text.count(old) != 1:
            raise ValueError(f"unexpected reference source at {old}")
        text = text.replace(old, new)
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("profile", choices=PROFILES)
    parser.add_argument("length", type=int)
    parser.add_argument("requests", type=int)
    parser.add_argument("scores", choices=["auto", "unroll4", "scalar", "ddr"], default="auto", nargs="?")
    parser.add_argument("--ties", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "layout.h").write_text(layout(args.profile, args.length, args.requests, args.scores, args.ties))
    (args.out / "oracle.h").write_text(oracle())
