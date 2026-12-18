"""Lightweight deterministic checks for event.cpp. Run with Python 3.11.

Generate tiny combinational/sequential circuits with the actual boundary sizes
and bank dimensions. This is a simulator unit test, not an RTL measurement.
No network, synthesis, graph extractor or platform-specific library is used.
"""

from collections import Counter
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import hashlib
import os
import subprocess

HERE = Path(__file__).resolve().parent
REF = HERE.parent / "gates.cpp"
DIMS = {
    "iram": (4096, 64),
    "l1d": (64, 512),
    "l2": (512, 512),
    "tmem": (256, 128),
    "smem": (512, 32),
    "key": (17, 512),
    "candidate": (640, 51),
    "metadata": (128, 64),
    "masks": (320, 16),
    "query": (128, 128),
    "l2tag": (512, 196),
}
# Independent enable fields above the data bus avoid aliasing tag and metadata.
TAG_BASE, TAG_MASK, META_MASK = 912, 944, 948
FOLD = Counter(key=2, candidate=8, metadata=1, masks=1, query=4)
BASE = Counter(iram=2, l1d=8, l2=4, tmem=32, smem=64)
DUAL = {"smem", "tmem", "masks"}
N = 36


def bits(x, n):
    return [(x >> j) & 1 for j in range(n)]


def word(values):
    return sum(bit << j for j, bit in enumerate(values))


def text(*args):
    return " ".join(map(str, args))


def fixture(mode):
    rng = Random(39713)
    cluster = mode != "fold"
    ni, no = (975, 4214) if cluster else (1626, 691)
    inv = {"fold": FOLD, "native": BASE, "andante": BASE + FOLD + FOLD}[
        mode.removesuffix("-sync")
    ]
    if mode.endswith("-sync"):
        inv = inv + Counter(l2tag=1)
    pi = list(range(3, ni + 3))
    q = list(range(pi[-1] + 1, pi[-1] + 49))
    nn = q[-1] + 1
    bank_lines = []
    banks = []
    active = {}
    for k, n in inv.items():
        depth, width = DIMS[k]
        aw = (depth - 1).bit_length()
        for i in range(n):
            rd = list(range(nn, nn + width))
            nn += width
            j = TAG_BASE if k == "l2tag" else 32 * list(DIMS).index(k)
            re, we = pi[j : j + 2] if not i else (0, 0)
            ra = pi[j + 2 : j + 2 + aw]
            wa = pi[j + 15 : j + 15 + aw] if k in DUAL else ra
            if k == "l2tag":
                mask = pi[TAG_MASK : TAG_MASK + 4]
            elif cluster and k == "metadata":
                mask = pi[META_MASK : META_MASK + 8]
            elif k == "tmem":
                mask = [pi[321 + i // 4] for i in range(16)]
            elif k in ("l1d", "l2", "smem"):
                mask = pi[321 : 321 + width // 8]
            else:
                mask = [int(k != "metadata" or t < 4) for t in range((width + 7) // 8)]
            wd = pi[400 : 400 + width]
            banks.append((k, rd))
            if not i:
                active[k] = (j, rd)
            bank_lines.append(
                text(k, depth, width, aw, re, we, *ra, *wa, *mask, *wd, *rd)
            )
    # Keep a direct Q loop, a Q chain, several common D values, fanout to
    # repeated pins, a 6-input gate, and a reconvergent path of unequal depth.
    gates = []

    def add(lut, inputs):
        nonlocal nn
        gates.append((nn, lut, inputs))
        nn += 1
        return nn - 1

    r0 = next(iter(active.values()))[1][1]
    g0 = add(6, [pi[0], pi[1]])
    g1 = add(2, [g0])
    g2 = add(6, [g0, g1])
    g3 = add(0xF0F06FDEAB3C5209, [r0, q[0], q[2], pi[3], pi[3], g2])
    choices = (
        pi[:80] + pi[400:420] + q + [g0, g1, g2, g3, 0, 1] + [rd[0] for k, rd in banks]
    )
    for _ in range(236):
        n = rng.randint(1, 6)
        choices.append(add(rng.getrandbits(1 << n), rng.choices(choices, k=n)))
    d = [q[0], q[0], q[1], g3, g3, r0, 0, 1, pi[400], g0] + choices[-(len(q) - 10) :]
    gallery = [0, 1, *q, *[g[0] for g in gates]] + [
        p for _, bus in active.values() for p in bus
    ]
    po = (gallery + rng.choices(gallery, k=no))[:no]
    graph = [
        text(nn, ni, no, len(q), len(gates), len(banks)),
        text(*pi),
        text(*po),
        *[text(x, y) for x, y in zip(d, q)],
        *[text(out, lut, len(a), *a) for out, lut, a in gates],
        *bank_lines,
    ]
    drives = []
    for e in range(N):
        x = bits(rng.getrandbits(ni), ni)
        if 17 <= e < 26:
            x = drives[-1].copy()
        if e % 5 == 0:
            x[320:385] = bits((1 << 65) - 1, 65)
        x[321] = 1
        for k, (j, rd) in active.items():
            depth, width = DIMS[k]
            if k == "l2tag":
                # Keep the previous read response through a write and an idle
                # edge. Fill all four ways, then alternate the two end rows.
                cmd = (0, 1, "r", 2, 0, "r", 4, 8, "r", "r", 1, "r")[e % 12]
                lane = 0 if cmd == "r" else cmd
                x[j : j + 2] = [int(cmd == "r"), int(lane != 0)]
                x[j + 2 : j + 14] = bits(depth - 1 if e % 12 < 9 else 0, 12)
                x[TAG_MASK : TAG_MASK + 4] = bits(lane, 4)
                continue
            # Include reset sample zero with both controls asserted.
            r, w = {
                0: (int(e == 0), int(e == 0)),
                1: (0, 1),
                2: (1, 0),
                3: (1, int(k in DUAL)),
                4: (0, 1),
                5: (1, 0),
                7: (0, 1),
                8: (1, 0),
            }.get(e % 12, (0, 0))
            x[j : j + 2] = [r, w]
            x[j + 2 : j + 14] = bits(depth - 1 if e % 12 < 5 else 0, 12)
            x[j + 15 : j + 27] = bits(
                0 if e % 12 == 3 or e % 12 >= 5 else depth - 1, 12
            )
        if cluster:
            x[META_MASK : META_MASK + 8] = bits(0xf0 if e % 2 else 0x0f, 8)
            if e == 7:
                # The byte-masked cache data banks may write disjoint bytes.
                x[321:385] = bits(1 | (1 << 6), 64)
        drives.append(x)

    def golden(seed):
        v = [0] * nn
        v[1] = 1
        for p in q:
            v[p] = seed
        for _, rd in banks:
            for p in rd:
                v[p] = seed
        mem = {k: {} for k in active}
        trace = []
        history = []
        counts = []
        for e, x in enumerate(drives):
            v[pi[0] : pi[-1] + 1] = x
            for out, lut, a in gates:
                v[out] = (lut >> word(v[p] for p in a)) & 1
            history.append(bytes(v))
            valid = ((1 << no) - 1) ^ (0xA5A5 << ((e * 51) % 500))
            y = word(v[p] for p in po) & valid
            trace.append(f"{word(x):X} {y:x} {valid:x}")
            next_q = [1 - v[p] for p in d]
            events = {}
            if e:
                for k, (j, rd) in active.items():
                    depth, width = DIMS[k]
                    r, w = x[j : j + 2]
                    ra = word(x[j + 2 : j + 14])
                    wa = word(x[j + 15 : j + 27]) if k in DUAL else ra
                    assert not (r and w and ra == wa)
                    data = mem[k]
                    if r:
                        v[rd[0] : rd[-1] + 1] = data.get(ra, [seed] * width)
                    enabled = 0
                    if w and k == "l2tag":
                        row = data.setdefault(wa, [seed] * width)
                        lanes = x[TAG_MASK : TAG_MASK + 4]
                        assert sum(lanes) == 1
                        start = 49 * lanes.index(1)
                        row[start : start + 49] = x[400 + start : 449 + start]
                        enabled = 49
                    elif w:
                        row = data.setdefault(wa, [seed] * width)
                        for b in range(width):
                            if k == "metadata":
                                enable = x[META_MASK + b // 8] if cluster else b < 32
                            elif k in ("l1d", "l2", "smem", "tmem"):
                                enable = x[321 + b // (32 if k == "tmem" else 8)]
                            else:
                                enable = True
                            if enable:
                                row[b] = x[400 + b]
                                enabled += 1
                    events[k] = (r, w, enabled, r * w)
            counts.append(events)
            for p, b in zip(q, next_q):
                v[p] = b
        return trace, history, counts

    return graph, banks, active, golden


def run(tmp):
    def compile_one(src, name):
        subprocess.run(
            [os.environ.get("CXX", "c++"), "-std=c++17", "-O2", src, "-o", tmp / name],
            check=True,
        )

    compile_one(HERE / "event.cpp", "event-check")
    compile_one(REF, "event-dense")

    def check(exe, seed, lo, hi):
        return subprocess.run(
            [
                tmp / exe,
                "event-graph",
                "event-trace",
                "event-counts",
                str(seed),
                str(N),
                str(lo),
                str(hi),
                "event-banks",
            ],
            cwd=tmp,
            text=True,
            capture_output=True,
        )

    def put(g, t):
        (tmp / "event-graph").write_text("\n".join(g) + "\n")
        (tmp / "event-trace").write_text("\n".join(t) + "\n")

    passed = 0
    rejected = 0
    for mode in ["fold", "native", "andante", "native-sync", "andante-sync"]:
        graph, banks, active, golden = fixture(mode)
        for seed in range(2):
            trace, history, counts = golden(seed)
            put(graph, trace)
            for lo, hi in [(1, N), (4, N), (5, 6), (12, 27)]:
                want = []
                prev = history[lo - 1]
                for states in zip(prev, *history[lo:hi]):
                    high = sum(states[1:])
                    tc = sum(a != b for a, b in zip(states, states[1:]))
                    want.append(text(tc, high))
                costs = []
                for k, rd in banks:
                    v = (
                        [sum(row[k][i] for row in counts[lo:hi]) for i in range(4)]
                        if rd == active[k][1]
                        else [0] * 4
                    )
                    costs.append(text(k, *v))
                logs = []
                for exe in (
                    ["event-check", "event-dense"]
                    if mode == "fold"
                    else ["event-check"]
                ):
                    r = check(exe, seed, lo, hi)
                    assert r.returncode == 0, (r.stdout, r.stderr)
                    assert (tmp / "event-counts").read_text().splitlines() == want, (
                        mode,
                        seed,
                        lo,
                        hi,
                        "TC/high",
                    )
                    assert (tmp / "event-banks").read_text().splitlines() == costs, (
                        mode,
                        seed,
                        lo,
                        hi,
                        "banks",
                    )
                    logs.append(r.stdout)
                assert len(set(logs)) == 1
                passed += 1

        def reject(diagnostic, ret=1, g=graph, t=trace):
            nonlocal rejected
            put(g, t)
            r = check("event-check", 1, 4, N - 1)
            assert r.returncode == ret and diagnostic in r.stderr, (
                mode,
                diagnostic,
                r.stderr,
            )
            rejected += 1

        def change(e, offset, size, val):
            result = trace.copy()
            x, y, m = result[e].split()
            x = (int(x, 16) & ~(((1 << size) - 1) << offset)) | (val << offset)
            result[e] = (
                f"{x:x} 0 0"  # Isolate invalid memory controls from changed observers.
            )
            return result

        bad = trace.copy()
        x, y, m = bad[-1].split()
        bad[-1] = f"{x} {int(y,16)^1:x} {m}"
        reject("mismatch sample", 2, t=bad)
        reject("short trace", t=trace[:-1])
        reject("extra samples", t=trace + trace[:1])
        malformed = graph.copy()
        ram = malformed[-1].split()
        ram[-1] = ram[-2]
        malformed[-1] = text(*ram)
        reject("multiple drivers", g=malformed)
        malformed = graph.copy()
        gate = malformed[51].split()
        gate[-1] = malformed[52].split()[0]
        malformed[51] = text(*gate)
        reject("non-topological", g=malformed)
        single = "key" if mode == "fold" else "l2"
        reject(single + " illegal bank", t=change(1, active[single][0], 2, 3))
        for k in active.keys() & DUAL:
            reject(k + " illegal bank", t=change(1, active[k][0], 2, 3))
        if "key" in active:
            reject("key illegal bank", t=change(2, active["key"][0] + 2, 5, 31))
            reject("key illegal bank", t=change(1, active["key"][0] + 2, 5, 31))
        if mode != "fold":
            reject("invalid write mask", t=change(1, 321, 64, 0))
        if mode.startswith("andante"):
            for m in (0, 0x33, 0xff):
                reject("metadata invalid write mask", t=change(1, META_MASK, 8, m))
        # Drop the final mask pin, including the three-bit end of a 51-bit
        # candidate and a partial 32-bit TMEM cell. Other masks remain valid.
        for k in active.keys() & {"candidate", "query", "key", "masks", "tmem", "iram"}:
            pos = next(i for i, row in enumerate(graph) if row.startswith(k + " "))
            ram = graph[pos].split()
            last = 6 + 2*int(ram[3]) + (int(ram[2])-1)//8
            ram[last] = "0"
            # All write groups must be enabled before corrupting one pin.
            reject(k + " invalid write mask", g=graph[:pos] + [text(*ram)] + graph[pos+1:],
                   t=change(1, 321, 64, (1 << 64)-1))
        if "l2tag" in active:
            reject("l2tag illegal bank", t=change(1, TAG_BASE, 2, 3))
            for m in (0, 3, 15):
                reject("l2tag invalid write mask", t=change(1, TAG_MASK, 4, m))
            # l2tag is the last bank and carries two copies of one address.
            reject("unexpected bank role or count", g=graph[:-2] + [graph[-1]] * 2)
            for index, val, reason in [
                (0, "l2", "unexpected bank role or count"),
                (1, 511, "bad l2tag geometry"),
                (2, 195, "bad l2tag geometry"),
                (3, 10, "bad l2tag geometry"),
                (6 + 9, 0, "different addresses on 1RW SRAM"),
            ]:
                ram = graph[-1].split()
                assert ram[0] == "l2tag"
                ram[index] = val
                reject(reason, g=graph[:-1] + [text(*ram)])
        print("PASS", mode, graph[0], "two seeds, four windows, all nets and banks")
    print(
        "PASS",
        passed,
        "event replay windows including 8 unchanged dense comparisons,",
        rejected,
        "rejected corruptions",
    )
    for p in [HERE / "event.cpp", REF, Path(__file__)]:
        print(hashlib.sha256(p.read_bytes()).hexdigest(), p.name)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    with TemporaryDirectory(prefix="event-fixture-") as name:
        run(Path(name))
