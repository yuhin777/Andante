"""Drive tb_quad and tb_pair from the arithmetic and ownership contracts.

The frozen and paired-key schedules share one numerical oracle. The candidate
trace also supplies the complete key expected at each live issue.
"""
from collections import Counter
import ctypes
import json
import random
import struct

from quad_inputs import Evidence, PROFILES, require, sha


# E2M1 decoded in half units. An integer product is in quarter units.
HALF = (0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12)


def order(heads):
    # Each eight-head group visits odd heads then even heads, two slots per head.
    return [(slot & 1, (slot // 16) * 8 + (slot & 6) + int(not slot & 8))
            for slot in range(2 * heads)]


def vector(word):
    return [HALF[x] for b in word for x in (b & 15, b >> 4)]


def asfloat(x):
    return struct.unpack("<f", struct.pack("<I", x))[0]


def bits(x):
    return struct.unpack("<I", struct.pack("<f", x))[0]


def fp(x):
    return ctypes.c_float(x).value


def aligned(x, shift):
    # A signed arithmetic right shift would round negative terms down.
    if shift >= 0:
        return x << shift
    magnitude = abs(x) >> -shift
    return -magnitude if x < 0 else magnitude


def k64(sums, active, exp, base, c):
    field = (c >> 23) & 255
    require(field != 255, "nonfinite C")
    ce = max(1, field) - 127
    e = max([ce] + [exp[s] for s in (base, base+1) if active >> s & 1])
    cm = ((field != 0) << 23) | (c & 0x7fffff)
    # Accumulate integer values at exponent e - 35. Align each D16
    # separately, including both halves of a cancelling active block.
    total = aligned(-cm if c >> 31 else cm, 12 + ce - e)
    for i in range(2 * base, 2 * base + 4):
        total += aligned(sums[i], 33 + exp[i // 2] - e)
    if not total:
        return 0
    sign = (total < 0) << 31
    top = abs(total).bit_length() - 1
    power = top + e - 35
    require(power <= 127, "nonfinite dot")
    mant = aligned(abs(total), 23 - top - max(0, -126 - power))
    return sign | (max(0, power + 127) << 23) | (mant & 0x7fffff)


def arithmetic(q, k):
    terms = [a*b for a, b in zip(vector(q[:64]), vector(k[:64]))]
    sums = [sum(terms[i:i+16]) for i in range(0, 128, 16)]
    active = sum(int(any(terms[32*s:32*s+32])) << s for s in range(4))
    exp = [q[s+64] + k[s+64] - 254 for s in range(4)]
    require(255 not in q[64:68] + k[64:68], "live scale")
    lo = k64(sums, active, exp, 0, 0)
    hi = k64(sums, active, exp, 2, lo)
    return sum((x & 8191) << (13*i) for i, x in enumerate(sums)), active, lo, hi


def encode(record, widths):
    value = 0
    for key, w in widths.items():
        v = record.get(key, 0)
        require(0 <= v < 1 << w, key)
        value = (value << w) | v
    return value


# Fields are listed most significant first, matching tb_pair.sv.
DRIVE = dict(reset_n=1, clear=1, q_wr=1, s_wr=1, w_wr=1, start=1, h64=1,
             addr=7, slice=2, payload=128, group=15, bounds=40, key_data=512)
OBS = dict(rd=1, line=5, issue=1, live=1, release=1, done=1, rank_valid=1,
           rank_row=1, rank_id=19, rank=32, fault=1, fault_row=1, fault_id=19, fault_head=6,
           partial_valid=1, partial=104, active=4, low_valid=1, low=32, high_valid=1, high=32)


def integer(data):
    return int.from_bytes(data, "little")


def slices(dest):
    path = dest/"slice.hex"
    stats = Counter()
    rng = random.Random(0xD32128)
    bank = {}
    pipe = {}
    resident = None
    pairs = set()
    with path.open("w") as f:

        def tick(addr=0, data=None, key=None, read=False, clear=False):
            nonlocal resident
            t = stats["cycles"]
            row = 0
            if clear:
                stats["clears"] += 1
                stats["killed"] += len(pipe)
                pipe.clear()
            else:
                require(not read or (key is None and data is None), "exclusive read")
                if data is not None:
                    bank[addr] = data
                    stats["writes"] += 1
                if key is not None:
                    resident = key
                    stats["loads"] += 1
                if read:
                    stats["reads"] += 1
                    row = bank[addr]
                    codes = [(row >> (4*j) & 15, resident >> (4*j) & 15) for j in range(32)]
                    pairs.update(codes)
                    terms = [HALF[q]*HALF[k] for q, k in codes]
                    a, b = sum(terms[:16]), sum(terms[16:])
                    stats["cancel_active"] += int(any(terms) and a == b == 0)
                    stats["positive_max"] += int(2304 in (a, b))
                    stats["negative_max"] += int(-2304 in (a, b))
                    pipe[t+3] = int(any(terms)) << 26 | (b & 8191) << 13 | (a & 8191)
            valid = int(t in pipe)
            stats["observed"] += valid
            fields = [int(clear), int(data is not None), int(read), addr, data or 0,
                    int(key is not None), key or 0, row, valid, pipe.pop(t, 0)]
            print(*(f"{v:x}" for v in fields), file=f)
            stats["cycles"] += 1

        tick(clear=True)
        mult = int("1"*32, 16)
        # Start with all K lanes disabled, so retained lanes are unknown.
        tick(0, rng.getrandbits(128), int("80"*16, 16))
        tick(0, read=True)
        for i in range(128):
            tick(i, mult*(i & 15) if i < 16 else rng.getrandbits(128))
        for k in [int("f7"*16, 16), *(mult*i for i in range(16))]:
            tick(key=k)
            for i in range(16):
                tick(i, read=True)
        for i in range(128):
            tick(i, read=True)
        # Clear must suppress all simultaneous commands and all in-flight owners.
        for count in (1, 2, 3):
            for i in range(count):
                tick(33+i, read=True)
            tick(33, 0, 0, True, True)
            tick(33, read=True)
        # Read then write/load at +1, new read at +2. Test gaps and abort.
        for i in range(128):
            tick(i, read=True)
            tick(i, rng.getrandbits(128), rng.getrandbits(128))
            tick(i, read=True)
        for _ in range(2048):
            address = rng.randrange(128)
            op = rng.randrange(32)
            if op < 21:
                tick(address, read=True)
            elif op < 26:
                tick(address, rng.getrandbits(128))
            elif op < 30:
                tick(key=rng.getrandbits(128))
            else:
                tick(clear=op == 31)
        for _ in range(4):
            tick()
    require(len(pairs) == 256 and stats["observed"]+stats["killed"] == stats["reads"], "slice domain")
    require(all(stats[k] for k in ("positive_max", "negative_max", "cancel_active")), "signed cases")
    return dict(stats, sha256=sha(path), pairs=len(pairs))


def exact(q, k, heads, fma):
    # The numerical oracle computes two K64s and four ordered FP lanes.
    # odd/even launch order interleaves lanes but does not reorder FP additions.
    products = []
    terms = []
    for h in range(heads):
        value = arithmetic(q[h], k)
        products.append(value)
        x = 0. if value[3] >> 31 else asfloat(value[3])
        terms.append((x, asfloat(integer(q[h][68:]))))
    lanes = [0.]*4
    for j in range(0, heads, 2):
        odd = fp(terms[j+1][0]*terms[j+1][1])
        term = fma(*terms[j], odd)
        i = (j // 2) % 4
        lanes[i] = fp(lanes[i]+term)
    value = fp(fp(lanes[0]+lanes[1])+fp(lanes[2]+lanes[3]))
    code = (~bits(value) & 0xffffffff) if value < 0 else bits(value) | 0x80000000
    return products, code


def edge(f, x, expected, key=None):
    require(x.keys() <= DRIVE.keys() and expected.keys() <= OBS.keys(), "bench signal")
    mask = {k: (1 << OBS[k])-1 for k in expected}
    fields = [encode(x, DRIVE), encode(expected, OBS), encode(mask, OBS)]
    if key is not None:
        fields.append(key)
    print(*(f"{v:x}" for v in fields), file=f)


def keyline(keys, line):
    if line == 16:
        return integer(b"".join(k[64:68] for k in keys))
    a = (line % 8)*2
    s = 32*(line // 8)
    return integer(keys[a][s:s+32]+keys[a+1][s:s+32])


def group(f, fma, q, k, h, group_id, bounds, archived=None,
          fault=None, interrupt=None, program=True, shared=False):
    require(len(q) == 128 and len(k) == 16 and len(bounds) == 2, "group")
    base = 16*group_id
    setup = 2 if shared else 4
    length = 2*h if shared else 4+2*h
    end = 16*length + (56 if shared else 58)
    # Both traces use the same oracle. The staggered high half requests
    # its K line later and the complete D128 partial probe moves to E+8.
    partial_delay = 8 if shared else 4
    slots = order(h)
    out = [dict(rd=0, issue=0, live=0, release=0, done=0, rank_valid=0, fault=0,
              partial_valid=0, low_valid=0, high_valid=0) for _ in range(end)]
    stats = Counter()
    ranks = {}
    issue_keys = {}
    common = dict(reset_n=1, h64=int(h == 64), group=group_id, bounds=bounds[0]+(bounds[1] << 20))
    idle = out[0].copy()
    # Program one whole slice per edge, followed by both metadata writes.
    # Do not write an unowned row. H32 keeps the original 64-entry stride.
    for row in range(2):
        if not program or bounds[row] <= base:
            continue
        for head in range(h):
            addr = 64*row+head
            a = q[addr]
            for j in range(6):
                payload = integer(a[j*16:j*16+16] if j < 4 else a[64+(j-4)*4:68+(j-4)*4])
                x = dict(common, addr=addr, slice=j % 4, payload=payload, q_wr=int(j < 4),
                       s_wr=int(j == 4), w_wr=int(j == 5))
                edge(f, x, idle, 0 if shared else None)
                stats["cycles"] += 1
                stats["program_edges"] += 1
    for phase in range(16):
        t = phase*length
        if not shared or phase % 2 == 0:
            pair = phase // 2
            reads = (((0, 16), (1, pair), (6, 8+pair)) if shared else
                     ((0, pair), (1, 8+pair), (2, 16)))
            for i, line in reads:
                out[t+i].update(rd=1, line=line)
        # C12 scores a single key on both rows. The candidate scores an
        # adjacent pair on one row and then reuses that pair on the other.
        owners = ([(phase & ~1, phase & 1), (phase | 1, phase & 1)] if shared else
                  [(phase, 0), (phase, 1)])
        computed = {}
        for lane, (key, row) in enumerate(owners):
            if base+key < bounds[row] and not fault:
                computed[lane], rank = exact(q[64*row:64*row+h], k[key], h, fma)
                at = t+length+(54 if shared else 56)+lane
                out[at].update(rank_valid=1, rank_row=row, rank_id=base+key, rank=rank)
                require((key, row) not in ranks, "duplicate rank")
                ranks[key, row] = rank
        for j, (position, head) in enumerate(slots):
            e = t+setup+j
            # Traverse each pair in opposite directions on successive heads.
            lane = (0, 1, 1, 0)[j % 4] if shared else position
            key, row = owners[lane]
            live = int(key+base < bounds[row])
            out[e].update(issue=1, live=live)
            if shared and live:
                issue_keys[e] = integer(k[key][:64])
            if live and not fault:
                part, flag, low, high = computed[lane][head]
                out[e+partial_delay].update(partial_valid=1, partial=part, active=flag)
                out[e+12].update(low_valid=1, low=low)
                out[e+20].update(high_valid=1, high=high)
    out[14*length+7 if shared else end-59]["release"] = 1
    out[end-1]["done"] = 1
    if archived is not None:
        # The archived words are in key-major, then row-major order.
        require([ranks[owner] for owner in sorted(ranks)] == archived, "H64 archived rank words")
    if fault:
        interrupt = setup + (13 if fault == "collision" else 1)
        fault_row, fault_key = 0, base
        if fault == "collision":
            # Both first issues have a +1 product. Only the second overflows.
            # Its low result wins over the bad scale issued twelve edges after the first.
            for t in range(setup, interrupt-partial_delay+1):
                out[t+partial_delay].update(partial_valid=1, partial=int(t < setup+2)*4, active=int(t < setup+2))
            out[setup+12].update(low_valid=1, low=bits(2.**126))
            out[setup+13].update(low_valid=1, low=0x7f800000)
            fault_row, fault_key = (0, base+1) if shared else (1, base)
        out[interrupt].update(fault=1, fault_row=fault_row, fault_id=fault_key, fault_head=1)
    hold = 0
    for t, y in enumerate(out):
        x = dict(common, start=int(t == 0), key_data=hold, clear=int(t == interrupt))
        edge(f, x, y, issue_keys.get(t, 0) if shared else None)
        stats["cycles"] += 1
        for s in ("issue", "live", "rank_valid", "release", "done", "fault",
                  "partial_valid", "low_valid", "high_valid"):
            stats[s] += y[s]
        if t == interrupt:
            stats["aborts"] += 1
            break
        if y["rd"]:
            hold = keyline(k, y["line"])
    return stats


def vec(nibbles, scales):
    x = bytearray(64)
    for i, v in nibbles.items():
        x[i // 2] |= v << (4*(i % 2))
    return bytes(x)+bytes(scales.get(i, 127) for i in range(4))+struct.pack("<f", 1)


def witnesses():
    # Expected values from openbpu4/test/folded/score/arithmetic.h.
    # Include cancellation with a live block and with an inactive block.
    a = vec({0: 2, 1: 2, 32: 2}, {})
    yield a, vec({0: 2, 1: 10, 32: 2}, {1: 79}), 0, 0
    yield a, vec({2: 2, 32: 2}, {1: 79}), 0x27800000, 0x27800000
    yield (vec({0: 2, 64: 2, 96: 2}, {2: 0}), vec({0: 10, 64: 2, 96: 2}, {2: 254, 3: 92}),
           0xbf800000, 0x2e000000)
    yield vec({0: 2, 32: 2, 64: 2, 96: 2}, {}), vec({0: 2, 32: 3, 64: 10}, {1: 103}), 0x3f800000, 0
    yield vec({0: 2}, {0: 0}), vec({0: 10}, {0: 104}), 0x80000000, 0
    yield vec({0: 2}, {0: 0}), vec({0: 2}, {0: 105}), 1, 1
    top = vec(dict.fromkeys(range(128), 7), {})
    yield top, top, bits(2304.), bits(4608.)
    yield vec({0: 2, 1: 2, 32: 2, 48: 2}, {}), vec({0: 2, 1: 10, 32: 2, 48: 2}, {1: 91}), 0, 0
    yield vec({0: 2, 32: 1}, {0: 0, 1: 0}), vec({0: 2, 32: 9}, {0: 105, 1: 92}), 1, 1


def scorer(e13, dest):
    # Require single-rounding FP32 multiply-add only for the paired test.
    fma = ctypes.CDLL(None).fmaf
    fma.argtypes = [ctypes.c_float] * 3
    fma.restype = ctypes.c_float
    path = dest/"score.hex"
    candidate = dest/"shared.hex"
    stats = Counter()
    groups = {}

    def add(label, *args, **kwargs):
        d = group(f, fma, *args, **kwargs)
        shared = group(candidate_file, fma, *args, **kwargs, shared=True)
        # Keep each pair of traces aligned at launch. The old scorer
        # takes longer. Check the candidate remains idle in the gap.
        gap = d["cycles"] - shared["cycles"]
        require(gap >= 0, "negative pad " + label)
        for _ in range(gap):
            edge(candidate_file, dict(reset_n=1), dict(rd=0, issue=0, live=0, release=0,
                 done=0, rank_valid=0, fault=0, partial_valid=0, low_valid=0, high_valid=0), 0)
        if not d["aborts"]:
            require(all(d[k] == v for k, v in shared.items() if k != "cycles"),
                    "logical work mismatch " + label)
        d.update({"shared_" + k: v for k, v in shared.items()})
        groups[label] = dict(d, first_cycle=stats["cycles"])
        stats.update(d)

    proof = json.loads((e13/"20261215-v2-cim-d32/workload/inputs.json").read_text())
    e12 = e13.parent.parent/"e12-kernel-performance/results"
    with path.open("w") as f, candidate.open("w") as candidate_file:
        edge(f, dict(reset_n=0), {})
        edge(candidate_file, dict(reset_n=0), {}, 0)
        stats["cycles"] += 1
        for name in PROFILES:
            ev = Evidence(e12, name, proof[name])
            inputs = ev.requests()
            for c in range(2):
                stream = ev.raw(f"ranks{c}.bin")
                offset = 0
                for req, (queries, keys, b) in enumerate(inputs):
                    bounds = b[2*c:2*c+2]
                    q = queries[c*128:c*128+128]
                    for base in (0, ev.keys-16):
                        start = offset+sum(min(base, l) for l in bounds)
                        size = sum(min(16, max(0, l-base)) for l in bounds)
                        retained = list(struct.unpack_from("<"+str(size)+"I", stream, 4*start))
                        for h in (64, 32):
                            label = f"{name}-r{req}-c{c}-h{h}-base{base}"
                            add(label, q, keys[base:base+16], h, base // 16, bounds,
                                retained if h == 64 else None)
                            if h == 64:
                                stats["archive_ranks"] += len(retained)
                    offset += sum(bounds)
                require(offset*4 == len(stream), "ranks extent")

        # Additional guard cases: a masked invalid scale, no live row and
        # live invalid metadata on an all-zero key. Include complete drain.
        z = bytes(64)+bytes([127]*4)+struct.pack("<f", 1)
        poison = bytes(64)+bytes([255]*4)+struct.pack("<f", 1)
        add("all-masked", [poison]*128, [poison]*16, 32, 0, (0, 0))
        add("invalid-masked", [z]*64+[poison]*64, [z]+[poison]*15, 32, 0, (1, 0))
        add("invalid-live", [z]*128, [poison]*16, 32, 0, (16, 16), fault="scale")
        bad_weight = z[:68]+struct.pack("<I", 0x7f800000)
        add("invalid-weight", [bad_weight]*128, [z]*16, 32, 0, (16, 16), fault="weight")
        finite = vec({0: 2}, {0: 190})
        overflow = vec({0: 2}, {0: 254})
        clash = [z]*128
        clash[1], clash[65], clash[4] = finite, overflow, poison
        require(order(32)[12] == (0, 4), "younger fault address")
        add("collision", clash, [finite, overflow]+[z]*14, 32, 0, (16, 16),
            fault="collision")
        for i, (a, b, lo, hi) in enumerate(witnesses()):
            require(arithmetic(a, b)[2:] == (lo, hi), "independent K64 witness "+str(i))
            add(f"witness-{i}", [a]*128, [b]*16, 32, 0, (1, 0))
        for stop in (1, 6, 15, 25, 40, 1060):
            add(f"abort-{stop}", q, keys[:16], 32, 0, (16, 16), interrupt=stop, program=stop == 1)
        add("restart", q, keys[:16], 32, 0, (16, 16), program=False)
    return dict(stats, groups=groups, sha256=sha(path), shared_sha256=sha(candidate))
