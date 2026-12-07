"""Extract native math from a read-only, pinned FlashInfer include tree."""

import argparse
from hashlib import sha256
from pathlib import Path


def read(root, name, digest):
    path = root / "flashinfer/attention/sparse_mla_sm120/kernels/fp8_prefill" / name
    source = path.read_bytes()
    if sha256(source).hexdigest() != digest:
        raise ValueError(f"Wrong FlashInfer revision for {path}")
    return source.decode().splitlines(keepends=True)


def adapt(root, out):
    mg = read(root, "prefill_mg.cuh", "6b00b65da4fc6f97dfd41c0a8d677ebb3d36202f9c6a2f78c410c351fc17931b")
    xv = read(root, "xv_rope_mma.cuh", "557ca13ad1c149414e8c6357ea0f9b3702c4375fac143ff21e02d4b10c077255")
    sm = read(root, "smem_layout.cuh", "149405520938a9ccdc8da8c76ad194434e2cb2166a072d43a0e06817a0c2ea29")
    out.mkdir(parents=True, exist_ok=True)

    def emit(name, source, first, last, changes=()):
        # Preserve the upstream notice. Ranges are inclusive, one-based lines
        # in the verified source. No parsing heuristics or fuzzy patching.
        body = "".join(source[first - 1:last])
        for before, after, count in changes:
            if body.count(before) != count:
                raise ValueError(f"Unexpected {before!r} count in {name}")
            body = body.replace(before, after)
        notice = "".join(source[:source.index("#pragma once\n")])
        (out / (name + ".inc")).write_text(notice + body)

    # Use the native shared accessors in a private namespace. Compress the
    # unused second KV slot for N=1. Both weight parities remain live.
    emit("layout", sm, 118, 233, [
        ("SMEM_MBAR_KV = 2 *", "SMEM_MBAR_KV = panels *", 1),
        ("OFF_KV1 + SMEM_KV_BUF", "OFF_KV0 + panels * SMEM_KV_BUF", 1),
        ("OFF_KV_SC1 + SMEM_KV_SCALE_BUF", "OFF_KV_SC0 + panels * SMEM_KV_SCALE_BUF", 1),
        ("? 2 * TILE_BI * sizeof(uint64_t)", "? panels * TILE_BI * sizeof(uint64_t)", 1),
    ])
    emit("query", mg, 258, 297)
    emit("attention", mg, 374, 709, [("sm.kv_scale_buf(ti & 1)", "sm.kv_scale_buf(slot)", 5)])
    # Replace only the XV source lookup between these two native fragments.
    emit("rope_weights", xv, 142, 162)
    emit("rope_mma", xv, 190, 209)
    emit("epilogue", mg, 730, 855)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("include", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    adapt(args.include, args.out)
