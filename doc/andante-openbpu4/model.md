# Reproducing the cycle estimates

This executable arithmetic accompanies the [derivation](analysis.md). Copy the single Python 3 block into a temporary file and run it with the standard library. It consumes no measurements and generates no repository artifacts. Use the default constants for the tables. A step is one core clock shared by the cluster.

The [scalar service assumptions](analysis.md#scalar-service) distinguish the single-instruction warp FPU from the dedicated IDX reducer. The scheduler follows the critical core, using the service class for the participating cores throughout each interval. Equal work per core is exact for the tabulated MSA shapes. CSA positions differ slightly across cores. Compute every local sequence, charge the nominal number of contenders even for the last straggler and take the maximum for each arm. `B` is the matched native schedule. `S` serializes the new producer with the consumer. `X` overlaps them. `F` replaces native indexing by its ideal issue or independent-cold-read floor in the same serial schedule. This deliberately aggressive sensitivity omits all native reduction and selection overhead.

```python
# CTL includes two edges for the final selector handoff to export.
LD, ST, CTL = 40, 56, 96
MERGE = 7168
# Predicted warp costs, including dispatch and writeback.
FP, DIV, CVT, NCP = 18, 38, 12, 8
EXP = 11 * FP + 2 * CVT + 3 * NCP + 24
LOGIT = 4 * FP + EXP + 2 * NCP + 16
DIM = DIV + 2 * NCP + 16
MASS = 2 * EXP + 5 * FP + NCP + 16
SINK = EXP + 2 * FP + NCP + 8
LSE = 14 * FP + 2 * DIV + CVT + 2 * NCP + 16
SCALE = NCP + 8
PAIR = 2 * NCP + 3 * FP + 24
TREE = 5 * NCP + 2 * FP + 16


def div(x, y):
    return (x + y - 1) // y


def dma(lines, d):
    return lines * d + 16 if lines else 0


def train(n, load, use):
    return load + (n - 1) * max(load, use) + use if n else 0


def scan(mode, live, rows, lanes, d, slots=2, merge=MERGE):
    # Excludes the explicitly serialized CTL per submission.
    msa = mode == "M"
    lines = 8 * div(rows, 8) + div(rows, 16) if msa else 72
    export = 36 * (div(rows, 2) if msa else 16)
    if not live:
        return export
    groups = div(live, 16)
    cadence = 16 + 32 * div(rows, lanes) if msa else 136 + 32 * (64 // lanes)
    work = cadence if msa else cadence + 2
    load = dma(17, d)
    step = max(load, work) if slots == 2 else load + work
    first = dma(lines, d) + load + work
    end = first + (groups - 1) * step
    if msa:
        return end + 36 * rows + export
    # Charge the entire reservation, even on direct append or a short tail.
    assert merge <= 16 * cadence
    done = 0
    for start in range(0, groups, 16):
        close = first + (min(start + 16, groups) - 1) * step
        done = max(done, close) + merge
    return done + export


def native(mode, live, rows, p, d):
    blocks = div(live, 128)
    if mode == "M":
        w = div(rows, 8)
        setup = dma(8 * w + div(rows, 16), d) + w * (ST + 2 * SCALE)
        use = (32 + 2 * ST + 32 * SCALE
               + w * (2048 // p + 8 * LD + 128 * NCP + NCP + 32 * 12))
        return CTL + setup + train(blocks, dma(136, d) + 32, use) + 36 * div(rows, 2)
    use = (dma(136, d) + 32 + 10 * ST + 48 * SCALE + 2 * 32
           + 16384 // p + 64 * LD + 1024 * 4 + 64 * (8 * PAIR + TREE))
    return CTL + dma(72, d) + blocks * use + div(live, 256) * 8 * MERGE + 576


def attention(mode, rows, p, d):
    # The study shapes always have 16 MSA blocks or 640 CSA entries.
    if mode == "M":
        phase = train(4, dma(128, d) + 16, 4096 // p + 32)
        block = 2 * phase + 48 * LD + 256 * (LOGIT + DIM)
        combine = 256 * (FP + 15 * 3 * FP) + 2 * 15 * MASS
        finish = 256 * (DIV + NCP + 8)
        return rows * (128 + dma(64, d) + 16 * block + combine + finish + dma(128, d))
    raw = dma(256, d) + 16 * 8
    qk = train(40, raw, 8192 // p + 32 * (128 + 32))
    pv = train(40, raw, 8192 // p + 16 * (512 + 32))
    windows = 80 * (3 * LD + ST) + 64 * LD
    scalar = 1280 * (LOGIT + DIV) + 2 * (SINK + LSE) + 1024 * (NCP + 8)
    batch = dma(256, d) + qk + pv + windows + scalar + dma(514, d)
    return 128 + dma(644, max(d, 16)) + 640 * 8 + 4 * batch


def pair(a, ax, i, ix):
    # Consume at the mixed rates until one stage finishes.
    if ax <= ix:
        return ax + div((ix - ax) * i, ix)
    return ix + div((ax - ix) * a, ax)


def predict(mode, n, p, kib, decode=False, rows=32, lanes=None,
            slow=1, slots=2, merge=MERGE):
    assert mode in ("M", "C") and (n, p) in ((4, 4), (2, 2))
    assert rows in (8, 16, 32) and kib in (32, 128, 512)
    lanes = p if lanes is None else lanes
    assert lanes in (1, 2, 4) and lanes <= p and (mode == "M" or lanes >= 2)
    H = kib * 1024
    msa = mode == "M"
    active = 1 if decode and not msa else n
    r = rows if msa and not decode else 1
    d = max(4, 2 * active) * slow
    dx = 4 * active * slow
    a = attention(mode, r, p, d)
    ax = attention(mode, r, p, dx)
    results = []
    for core in range(active):
        if msa:
            jobs = [H - 128] * ((4 // n) * (1 if decode else 128 // r))
        elif decode:
            jobs = [H // 4]
        else:
            jobs = [(q + 1) // 4 for q in range(H - 128 + core, H, n)]
        t = len(jobs)
        b = s = floor = mixed = fixed = 0
        for j, live in enumerate(jobs):
            i = scan(mode, live, r, lanes, d, slots, merge)
            ix = scan(mode, live, r, lanes, dx, slots, merge)
            b += native(mode, live, r, p, d) + a
            s += CTL + i + a
            lines = 17 * div(live, 16) + (8 * div(r, 8) + div(r, 16) if msa else 72)
            issue = div(live, 32) * (div(r, 8) if msa else 8) * 512 // p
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


for mode in ("M", "C"):
    for n in (4, 2):
        for decode in (False, True):
            for kib in (32, 128):
                b, s, x, f, fixed, *stages = predict(mode, n, n, kib, decode)
                print(mode, n, "D" if decode else "P", kib, b, s, x,
                      round(b / x, 3), round(f / x, 3), fixed, *stages)
        for w in ([1, 2, 4] if mode == "M" else [2, 4]):
            if w <= n:
                print("width", mode, n, w, predict(mode, n, n, 128, lanes=w)[2])
        for opt in (dict(slots=1), dict(slow=2)):
            print("variant", mode, n, opt, predict(mode, n, n, 128, **opt)[:3])
        if mode == "M":
            for r in (8, 16, 32):
                print("rows", n, r, predict(mode, n, n, 128, rows=r)[:3])
        else:
            print("long", n, predict(mode, n, n, 512)[:3])
            print("long sensitivity", n, predict(mode, n, n, 512, lanes=2)[2],
                  scan(mode, 131072, 1, n, 4*n), attention(mode, 1, n, 4*n))
```

The final four fields are summed mixed time, isolated final attention, job count and mixed-rate attention time. The preceding field is isolated first scan. Separate column maxima in CSA are diagnostics, so rounded stage sums need not reproduce a maximum if different cores dominate. The `fixed` column retains mixed service for the whole pair. The `slow` option dilates request spacing while holding arithmetic constant. The `slots=1` option serializes Key refill and use. For `lanes < P`, model a narrower logical scheduler with more chunks, repacked lane indices and matching reduction routing. Merely masking physical lanes without changing the schedule would drop work. Keep native dot width and attention unchanged. This sensitivity does not introduce a supported RTL profile.

The model is scoped to prepared E12-sized inputs and the indicated long-context sensitivity, with all lists full. It uses padded native 128-Key work on a CSA tail. The empty-scan path in `scan` describes publication only. Tiny jobs, diagnostic mode, partial attention panels, extra CTA transitions and actual cache hits require the event accounting in the [validation plan](verification.md).
