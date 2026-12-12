"""R=4 adaptation of 31e2373, andante/pr56/kimi/panel.py, for isolated controls."""

import triton
import triton.language as tl


@triton.jit
def pressure_panel(keys, scales, checksums, first, H: tl.constexpr, Q: tl.constexpr,
                   BANDED: tl.constexpr, COPIES: tl.constexpr):
    # Keep the archived 512-key tile, eight tiles per band and eight warps.
    # Banded traversal changes the query group fastest. The other controls
    # walk one group's full history before advancing the group.
    tiles: tl.constexpr = triton.cdiv(H, 512)
    groups: tl.constexpr = Q // 4
    for i in range(tl.program_id(0), groups * 8, tl.num_programs(0)):
        task = first + i
        if BANDED:
            group = task % groups
            tile = task // groups
        else:
            group = task // tiles
            tile = task % tiles
        row = group * 4
        pos = tile * 512 + tl.arange(0, 512)
        key = (group % COPIES) * H + pos
        valid = pos < H - Q + row + 4
        words = tl.load(keys + key[:, None] * 16 + tl.arange(0, 16)[None, :],
                        mask=valid[:, None], other=0, cache_modifier=".cg")
        scale = tl.load(scales + key, mask=valid, other=0, cache_modifier=".cg")
        per_key = tl.sum(words.to(tl.uint32), axis=1) + scale.to(tl.uint32)
        for lane in tl.static_range(4):
            values = tl.where(pos < H - Q + row + lane + 1, per_key, 0)
            checksum = tl.sum(values.to(tl.uint32), axis=0)
            tl.store(checksums + (row + lane) * tiles + tile, checksum.to(tl.int32))
