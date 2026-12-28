"""Generate independent D32 vectors for tb_quad."""
from collections import Counter
from hashlib import sha256
import random


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


# E2M1 decoded in half units. An integer product is in quarter units.
HALF = (0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12)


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
