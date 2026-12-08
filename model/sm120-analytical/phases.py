"""Untimed dual-cache DSV4 H64 resource counts and pass dependencies.

All work is in warp operations, shared bytes and collective events. See
phases.md for source lines, static branch bounds and service assumptions.
"""
from collections import Counter

from schema import Unsupported


WARPS = 8
GROUPS = 2
CHUNKS = 7
WG = WARPS * GROUPS
K_STEPS = 448 // 16
D2_STEPS = 64 // 32


def atomic_bank_rounds(instructions, lanes_per_word):
    """Signed shared maxima on contiguous words, one bank per word."""
    # A lane update reads and writes one word. Same-word atomic updates
    # cannot broadcast. Retire at most one such lane per bank per round.
    return instructions * max(2, lanes_per_word)


def _service(h, work, *, chain=0, scalar_loads=0, bank_extra=0):
    """Single resident CTA. Bank rounds constrain service, never payload."""
    tensor = sum(work.get(k, 0) / h[k + "_rate"] for k in ("bf16", "fp8"))
    alu = ("ffma", "imad", "shuffle", "sfu")
    issue = (sum(work.get(k, 0) for k in alu) + work.get("other", 0)) / h["issue_rate"]
    bank_width = h["shared_banks"] * h["bank_word"]
    return max(tensor + issue, chain,
               (work["shared"] + bank_extra * bank_width) / h["shared_bw"],
               scalar_loads * bank_width / h["shared_scalar_bw"],
               *(work.get(k, 0) / h[k + "_rate"] for k in alu))


def _pass_cycles(h, tiles, depth, setup, body, finish):
    """Within-pass double buffer, with a one-slot persistent variant."""
    math = setup
    issued, retired = [], []
    for t in range(tiles):
        # Stage index zero immediately, index one after issuing zero, then
        # prefetch t+1 at the start of the iteration issuing t.
        index_start = 0 if t == 0 else issued[max(0, t-2)]
        if t > depth:
            index_start = max(index_start, retired[t-1-depth] + h["barrier"])
        free = retired[t-depth] + h["barrier"] if t >= depth else 0
        issue = max(index_start + h["l2_latency"], free, issued[-1] if t else 0)
        issued.append(issue)
        # The timed primitive includes a wait. The independently measured
        # ready-wait path bounds a late reader. AddressReady is a second gate.
        ready = issue + max(h["bulk448"], h["l2_latency"])
        math = max(math + h["mbarrier"], ready) + h["barrier"] + body
        retired.append(math)
    return math + finish


def native_h64(hw, rows, panels, *, persistent_depth=0, persistent_ctas=None,
               rescale_groups=None):
    """Return grid work, per-CTA dependency cycles and source diagnostics.

    panels counts executed 64-entry tiles across both 32-head passes.
    rescale_groups optionally counts group/panel pairs taking the rescale
    branch in untimed execution. Every math warp sees the same 16 heads.
    """
    if (type(rows) is not int or rows < 1 or type(panels) is not int or panels % 2 or
            not 4*rows <= panels <= 20*rows):
        raise Unsupported("H64 requires two passes with 2 to 10 dual-cache tiles each")
    passes = 2 * rows
    persistent = persistent_depth != 0
    if (type(persistent_depth) is not int or persistent_depth not in (0, 1, 2) or
            (persistent and (type(persistent_ctas) is not int or not 1 <= persistent_ctas <= rows))
            or (not persistent and persistent_ctas is not None)):
        raise Unsupported("invalid persistent H64 depth or CTA count")
    ctas = persistent_ctas if persistent else passes
    depth = persistent_depth or 2
    if rescale_groups is None:
        rescale_groups = panels * GROUPS
    if type(rescale_groups) is not int or not 0 <= rescale_groups <= panels * GROUPS:
        raise Unsupported("invalid H64 rescale group count")

    # Producer issues indexed 448-byte bulk copies plus footer and address
    # stores. It overlaps the math path and competes for grid resources.
    producer = dict(imad=2 * 4, other=2 * 5, shared=64 * (448 + 8 + 8))
    # Q copy, register preload of rotary slices, initial running maxima.
    setup = dict(other=2 * 32 * 512 // 32 + WG * 4 + 1,
                 shared=32 * 512 * 2 + WARPS * 32 * 64 * 2 + 32 * 4)
    # Per K step and warp, one shared B fragment feeds two Q groups.
    # 2 LDS, 2 FP8x2 -> half2, 4 half -> float, 2 BF16x2 conversions.
    qk = dict(bf16=WG * (K_STEPS + 4), shuffle=WG * 4,
              ffma=WARPS * K_STEPS * 4 + WG * (4 + 4 + 6),
              other=WARPS * (K_STEPS * (10 + GROUPS) + 2*CHUNKS + 1 + 8 + 2) + WG * 2,
              shared=WARPS * 32 * 448 * 2 + 64 * (448 + 7 + 8) + 32 * WARPS * 4)
    # One warp reduces eight partial maxima and computes alpha per head.
    maximum = dict(ffma=8 + 1 + 1, sfu=1, other=CHUNKS + 1 + 8 + 3,
                   shared=32 * (CHUNKS + 1 + 8 + 3) * 4)
    # The probability, warp sum and atomicMax loops precede normalization.
    # Each conditional group rescales 7*4 + 4 outputs and two row sums.
    rescale = WARPS * (CHUNKS * 4 + 4 + 2)
    atomics = WG * CHUNKS * 2
    # gid = lane >> 2. Each instruction addresses eight consecutive
    # words with four updates per word. Payload already includes two rounds.
    atomic_rounds = atomic_bank_rounds(atomics, 4)
    weights = dict(ffma=WG * (4 + 6 + 2 + CHUNKS * 6),
                   sfu=WG * 4, shuffle=WG * 4,
                   other=WARPS * CHUNKS * 4 + WG * 4 + atomics,
                   shared=64 * 7 + WARPS * 32 * 2 * 4 + atomics * 32 * 8)
    normalize = dict(ffma=CHUNKS * 2, other=CHUNKS * 2, shared=32 * CHUNKS * 8)
    # A new W parity may be written during the previous chunk's read.
    pack = dict(ffma=WG * 8, sfu=WG * 2, other=WG * (2 + 4 + 4),
                shared=WARPS * 32 * 4 + 32 * 64)
    d2 = WARPS * D2_STEPS
    xv = dict(fp8=WG * D2_STEPS, ffma=WG * 4,
              other=d2 * (8 + 6 + GROUPS) + WG * 2,
              shared=64 * 64 + WARPS * 32 * 64 + WARPS * 32 * 4)
    # Native XV reads the published pointers again. The persistent design
    # overlays the released FP8 data with the retained rotary payload.
    rope_store = dict(other=WG * (4 + 4) + (WARPS * 8 if persistent else 0),
                      shared=32 * 64 * 2 + (8192 if persistent else 0))
    rope = dict(bf16=WG * 4, other=WG * 4 + WARPS * 4 * (4 + 2 + (0 if persistent else 4)),
                shared=WARPS * 32 * 64 * 2 + (8192 if persistent else WARPS * 64 * 8))
    # Deferred row sum, two sink-aware groups, staging and vector output.
    finish = dict(ffma=8 + WG * (2 * 4 + 32) + GROUPS * 7,
                  sfu=WG * 4 + GROUPS * 3,
                  other=WG * (2 + 2 + 4 + 32 + 32 + 4 + 4) + 8 + 1 + GROUPS * 4,
                  shared=2 * WARPS * 32 * 4 + 32 * 4 + WARPS * 32 * 8 +
                  2 * 32 * 512 * 2 + 32 * 8)

    work = Counter()
    for count, phase in ((passes, setup), (panels, producer), (panels, qk),
                         (panels, maximum), (panels, weights), (panels, normalize),
                         (panels * CHUNKS, pack), (panels * CHUNKS, xv),
                         (panels, rope_store), (panels, rope), (passes, finish)):
        work.update({k: count * v for k, v in phase.items()})
    work["ffma"] += rescale_groups * rescale
    # CTA initialization, Q groups + preload, deferred sum + output, then
    # 13 math barriers and two counted handoffs per panel. BulkReady is separate.
    work["barriers"] = ctas + passes * (3 + 5) + panels * (13 + 2)

    def cost(phase, **kwargs):
        return _service(hw, phase, **kwargs)

    bar = hw["barrier"]
    init = cost(setup, bank_extra=WG * 4 * 4 * 7) + 3 * bar
    # FP8 W writes overlap prior XV reads only within one barrier interval.
    middle = {k: pack.get(k, 0) + xv.get(k, 0) for k in pack.keys() | xv.keys()}
    d2_limits = dict(chain=D2_STEPS * hw["fp8_latency"], scalar_loads=d2 * 8,
                     bank_extra=d2 * 8 * 2 - 64*64 // 128)  # two rounds per D2 LDS
    body = (cost(qk, chain=K_STEPS * hw["bf16_latency"],
                 scalar_loads=WARPS * K_STEPS * 2) +
            cost(maximum, chain=10 * hw["ffma_latency"]) +
            cost(dict(weights, ffma=weights["ffma"] + rescale_groups * rescale / panels),
                 bank_extra=atomic_rounds - 2*atomics) +
            cost(normalize) + cost(pack) + (CHUNKS-1) * cost(middle, **d2_limits) +
            cost(xv, **d2_limits) + cost(rope_store, bank_extra=WG * 4 * 8 - 32*64*2 // 128) +
            cost(rope, chain=4 * hw["bf16_latency"] + (0 if persistent else hw["l2_latency"]),
                 bank_extra=WG * 4 * 4 * 7) +
            13 * bar)
    tail = cost(finish, bank_extra=WG * 32 * 8 - 32*512*2 // 128) + 5 * bar

    # Grid summaries imply a mean CTA. Interpolate adjacent integer pass
    # lengths so a fractional final tile cannot trigger a whole extra fill.
    n, rem = divmod(panels, passes)

    def duration(t):
        return _pass_cycles(hw, t, depth, init, body, tail)

    cycles = bar + ((passes-rem)*duration(n) + (rem*duration(n+1) if rem else 0)) / ctas
    stats = dict(attention_passes=passes, attention_bulk_waits=panels,
                 # QK issues eight 4-byte instructions, four lanes per
                 # token. XV issues sixteen 2-byte instructions with eight
                 # lanes sharing a half sector. Count padded tile geometry.
                 attention_qk_rope_references=panels*WARPS*8*8,
                 attention_xv_rope_references=0 if persistent else panels*WARPS*16*4,
                 attention_rope_sectors=panels*64*4*(1 if persistent else 2),
                 attention_math_barriers=passes * 8 + panels * 13,
                 attention_handoffs=panels * 2, attention_rescale_groups=rescale_groups,
                 attention_atomic_updates=panels * atomics * 32,
                 attention_atomic_bank_rounds=panels * atomic_rounds,
                 attention_d2_lds=panels * CHUNKS * d2 * 8,
                 attention_d2_prmt=panels * CHUNKS * d2 * 6,
                 attention_dequantized=panels * WARPS * K_STEPS * 4 * 32)
    return dict(work), cycles, stats
