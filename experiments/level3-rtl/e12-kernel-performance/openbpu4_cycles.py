"""OpenBPU4 prepared-input predictions. See doc/andante-openbpu4/analysis.md."""

from functools import lru_cache

# Predicted spacing between dependent issues with no competing writebacks.
FP, DIV, CVT, NCP = 16, 36, 10, 6
ISSUE, TAGS = 2, 8
# CTL includes two edges for the final selector handoff to export.
LD, ST, CTL, MERGE = 40, 56, 96, 7168


def wave(k, gap, rounds=1):
    """Issue k independent chains in round order, then drain this class."""
    assert 1 <= k <= TAGS and rounds >= 1
    return (rounds - 1) * max(ISSUE * k, gap) + ISSUE * (k - 1) + gap


def fpga_wave(k, gap, rounds=1):
    """The P=2 divider needs eight batches and writes on the even edge 42."""
    if gap != DIV:
        return wave(k, gap, rounds)
    assert 1 <= k <= TAGS and rounds >= 1
    return (rounds - 1) * max(8 * k, 44) + 8 * (k - 1) + 44


def serial(k, gap, rounds=1):
    """0cdb125, one active warp blocked until the previous result is accepted."""
    return k * rounds * gap


def historical(k, gap, rounds=1):
    """Earlier per-instruction hypothesis applied to the same instruction mix."""
    return k * rounds * {FP: 18, DIV: 38, CVT: 12, NCP: 8}[gap]


@lru_cache(None)
def software(wave_cost):
    def a(k, r=1):
        return wave_cost(k, FP, r)

    def n(k, r=1):
        return wave_cost(k, NCP, r)

    def divide(k):
        return wave_cost(k, DIV)

    def exp(k):
        # Staged cutoff/range constants share the four scratch FPRs at k=4.
        reloads = n(3) if k == 4 else 0
        return (reloads + n(k) + a(k, 2) + wave_cost(k, CVT, 2)
                + a(k, 9) + 2 * n(k) + 24 * k)

    collapse = n(4) + n(2) + n(1)

    def logits(length):
        # Max pass, exponentials with ordered FP32 sum, BF16 packing.
        return (length // 8 * (a(8) + n(8)) + collapse
                + length // 4 * (a(4, 2) + exp(4) + a(1, 4))
                + length // 8 * (n(8) + 8 * 16))

    return dict(
        scale_a=n(2) + 2 * 8, scale_b=4 * (n(8) + 8 * 8),
        pair=n(8) + a(4, 3) + 4 * 24,
        tree=2 * (2 * n(4) + a(4)) + n(4) + 4 * 16,
        exp4=exp(4), logit_c=logits(640),
        normalize=divide(8), pack=n(8) + 8 * 16,
        sink=exp(1) + 2 * a(1) + n(1) + 8,
        lse=(a(2) + 12 * a(1) + 2 * divide(1) + wave_cost(1, CVT)
             + 2 * n(1) + 16),
    )


def div(x, y):
    return (x + y - 1) // y


def dma(lines, d):
    return lines * d + 16 if lines else 0


def train(n, load, use):
    return load + (n - 1) * max(load, use) + use if n else 0


def scan(live, lanes, d, slots=2, merge=MERGE):
    # Excludes the explicitly serialized CTL per submission.
    lines = 72
    export = 36 * 16
    if not live:
        return export
    groups = div(live, 16)
    cadence = 136 + 32 * (64 // lanes)
    work = cadence + 2
    load = dma(17, d)
    step = max(load, work) if slots == 2 else load + work
    first = dma(lines, d) + load + work
    # Charge the entire reservation, even on direct append or a short tail.
    assert merge <= 16 * cadence
    done = 0
    for start in range(0, groups, 16):
        close = first + (min(start + 16, groups) - 1) * step
        done = max(done, close) + merge
    return done + export


def top512(live):
    """First two regions append. Later regions select on the live prefix."""
    cycles = 0
    for base in range(0, live, 256):
        count = min(256, live - base)
        if base < 512:
            cycles += 16 * div(count, 8)
        else:
            vectors = div(512 + count, 8)
            cycles += 8 * (32 * vectors + 16 * 32) + 96 * vectors
    return cycles


def native(live, p, d, sw):
    blocks = div(live, 128)
    use = (dma(136, d) + 32 + 10 * ST + 8 * sw["scale_a"] + sw["scale_b"] + 2 * 32
           + 16384 // p + 64 * LD + 1024 * 4 + 16 * (8 * sw["pair"] + sw["tree"]))
    return CTL + dma(72, d) + blocks * use + top512(live) + 576


def attention(p, d, sw):
    # Both arms run identical attention over 640 CSA entries.
    raw = dma(256, d) + 16 * 8
    qk = train(40, raw, 8192 // p + 32 * (128 + 32))
    pv = train(40, raw, 8192 // p + 16 * (512 + 32))
    windows = 80 * (3 * LD + ST) + 64 * LD
    scalar = (2 * (sw["logit_c"] + sw["sink"] + sw["lse"])
              + 160 * sw["normalize"] + 128 * sw["pack"])
    batch = dma(256, d) + qk + pv + windows + scalar + dma(514, d)
    return 128 + dma(644, max(d, 16)) + 640 * 8 + 4 * batch


def pair(a, ax, i, ix):
    # Consume at the mixed rates until one stage finishes.
    if ax <= ix:
        return ax + div((ix - ax) * i, ix)
    return ix + div((ax - ix) * a, ax)


def predict(n, p, kib, decode=False, lanes=None,
            slow=1, slots=2, merge=MERGE, cost=None):
    assert (n, p) in ((4, 4), (2, 2)) and kib in (32, 128, 512)
    lanes = p if lanes is None else lanes
    assert lanes in (2, 4) and lanes <= p
    if cost is None:
        cost = fpga_wave if p == 2 else wave
    sw = software(cost)
    H = kib * 1024
    active = 1 if decode else n
    d = max(4, 2 * active) * slow
    dx = 4 * active * slow
    a = attention(p, d, sw)
    ax = attention(p, dx, sw)
    results = []
    for core in range(active):
        if decode:
            jobs = [H // 4]
        else:
            jobs = [(q + 1) // 4 for q in range(H - 128 + core, H, n)]
        t = len(jobs)
        b = s = floor = mixed = fixed = 0
        for j, live in enumerate(jobs):
            i = scan(live, lanes, d, slots, merge)
            ix = scan(live, lanes, dx, slots, merge)
            b += native(live, p, d, sw) + a
            s += CTL + i + a
            lines = 17 * div(live, 16) + 72
            issue = div(live, 32) * 8 * 512 // p
            floor += max(issue, 2 * active * lines) + a
            if j == 0:
                fill = i
            else:
                mixed += pair(a, ax, i, ix)
                fixed += max(ax, ix)
        x = CTL * t + fill + mixed + a
        results.append((b, s, x, floor, CTL * t + fill + fixed + a,
                        fill, mixed, a, t, ax))
    return tuple(map(max, zip(*results)))


def check():
    # With no bypass a tag through edge (gap - 1) is free at gap.
    for k in range(1, TAGS + 1):
        for gap in (FP, DIV, CVT, NCP):
            free = [0] * TAGS
            ready = [0] * k
            issue = -ISSUE
            for r in range(1, 10):
                for i in range(k):
                    issue = max(issue + ISSUE, ready[i], min(free))
                    ready[i] = issue + gap
                    free[free.index(min(free))] = ready[i]
                assert wave(k, gap, r) == max(ready)
        # Keep write visibility (issue + 43) distinct from the first
        # available even execute edge (issue + 44) in the shared divider.
        visible = [0] * k
        next_input = 0
        for r in range(1, 10):
            for i in range(k):
                issue = max(next_input, div(visible[i], ISSUE) * ISSUE)
                visible[i] = issue + 43
                next_input = issue + 8
            assert fpga_wave(k, DIV, r) == div(max(visible), ISSUE) * ISSUE
    assert top512(512) == 1024 and top512(513) == 1024 + 8 * (65 * 32 + 512) + 65 * 96
    for n in (4, 2):
        for decode in (False, True):
            for kib in (32, 128):
                b, s, x, floor, _, fill, _, a, t, _ = predict(n, n, kib, decode)
                old = predict(n, n, kib, decode, cost=serial)
                assert old[5] == fill and old[8] == t
                assert old[1] - s == old[3] - floor == t * (old[7] - a)
                assert floor <= b and old[0] >= b and old[2] >= x
                if t == 1:
                    assert s == x == CTL + fill + a


def report():
    print("Predicted software cycles P=4", software(wave))
    print("Predicted software cycles P=2", software(fpga_wave))
    for decode in (False, True):
        for n in (4, 2):
            for kib in (32, 128):
                b, s, x, f, fixed, fill, mixed, a, t, ax = predict(n, n, kib, decode)
                old = predict(n, n, kib, decode, cost=serial)
                prior = predict(n, n, kib, decode, cost=historical)
                print("C", n, "D" if decode else "P", kib, b, s, x, f, fixed,
                      fill, mixed, a, t, ax, "B/X, F/X, S/X",
                      *(round(v / x, 4) for v in (b, f, s)), "0cdb125 B, X", old[0], old[2],
                      "historical B, X", prior[0], prior[2])
    for n in (4, 2):
        for w in (2, 4):
            if w <= n:
                print("width C", n, w, predict(n, n, 128, lanes=w)[2])
        for opt in (dict(slots=1), dict(slow=2)):
            print("variant C", n, opt, predict(n, n, 128, **opt)[:3])
        print("long", n, predict(n, n, 512)[:3])
        print("long sensitivity", n, predict(n, n, 512, lanes=2)[2],
              scan(131072, n, 4 * n), attention(n, 4 * n, software(fpga_wave if n == 2 else wave)))


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csa-rtl", type=Path, help="calibrate with verified E12 replay directories")
    args = parser.parse_args()
    check()
    if args.csa_rtl:
        from csa.timing import analyze
        calibration = analyze(args.csa_rtl)
        for row in calibration["holdout"]:
            print("Holdout", row)
        for row in calibration["comparisons"]:
            print(row)
    else:
        print("Analytical reference. Use --csa-rtl for the executable CSA schedule.")
        report()
