"""Plan two-core E12 launches. Optionally emit prepared index bytes and CPU oracles."""

import argparse
import json
from pathlib import Path
import random
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "test/openbpu4_andante"))
import folded
import mxfp4_contract as ref

ROWS = 4
REQUEST_COUNTS = (1, 2, 4, 8)
# (profile, original Ki tokens, number of attention heads). Always score all heads.
CASES = {
    "csa24": ("csa", 24, 8),
    "csa12": ("csa", 12, 8),
    "csa48": ("csa", 48, 8),
    "csa24x16": ("csa", 24, 16),
    "csa48x16": ("csa", 48, 16),
    "csa192x64": ("csa", 192, 64),
    "ernie20": ("ernie", 20, 8),
    "kimi32": ("kimi", 32, 8),
    "mistral32": ("mistral", 32, 8),
    "glm144": ("glm", 144, 8),
}


def labels(requests):
    if requests not in REQUEST_COUNTS:
        raise ValueError("expected 1, 2, 4 or 8 independent requests")
    return "ABCDEFGH"[:requests]


def launches(requests=2):
    """Each list is an independent run. Adjacent entries require a successful join."""
    def step(scan=None, consume=None, native=None):
        return dict(scan=scan, consume=consume, native=native, scan_rows=ROWS if scan else 0)

    names = labels(requests)
    mixed = [step(scan=names[0])]
    mixed.extend(step(scan=b, consume=a) for a, b in zip(names, names[1:]))
    mixed.append(step(consume=names[-1]))
    return {
        "native": [step(native=a) for a in names],
        "serial": [item for a in names for item in (step(scan=a), step(consume=a))],
        "mixed": mixed,
    }


def plan(profile, ki, heads, first=0, requests=2):
    full = 96 if profile == "kimi" else 64
    if not (0 <= first < first + heads <= full) or first % 8 or heads % 8:
        raise ValueError("select complete, in-range eight-head batches")
    length = ki * 1024
    tiles = folded.request(profile, length, ROWS)
    groups = max(t.groups for t in tiles)
    h, k = ref.PROFILES[profile]
    bounds = [v for t in tiles for v in t.bounds]
    if min(bounds) <= k:
        raise ValueError("require selection on every row")
    # Pack disjoint index images. Each starts with two 128-byte SMEM snapshots.
    q_offset = 128 * len(tiles)
    k_offset = q_offset + ROWS * h * 72
    id_offset = (k_offset + groups * 1088 + 127) & -128
    span = id_offset + 4 * ROWS * k
    images = {}
    for i, label in enumerate(labels(requests)):
        base = ref.DDR + i * span
        images[label] = dict(base=base, q=base+q_offset, keys=base+k_offset, ids=base+id_offset,
                             end=base+span, seed=0xA11D0000+i)
    return dict(profile=profile, tokens=length, rows=ROWS, index_heads=h, k=k, bounds=bounds,
                scan_capability=1, expected_ctas_per_core=1, ddr_base=ref.DDR,
                min_scan_ddr_bytes=max(16 * 1024**2, requests * span),
                attention_heads=list(range(first, first + heads)), full_heads=full,
                pool_blocks=groups, images=images, launches=launches(requests),
                score_clocks_per_core=[t.groups * folded.group_clocks(h) for t in tiles])


# Pack eight independent sign bits into four bytes of E2M1 (+1 or -1).
OCTETS = [sum((2 | (((x >> j) & 1) << 3)) << (4*j) for j in range(8)).to_bytes(4, "little")
          for x in range(256)]


def pack(vectors, weights=None):
    for i in range(0, len(vectors), 16):
        block = b"".join(OCTETS[x] for v in vectors[i:i+16] for x in v.to_bytes(16, "little"))
        block += bytes([127]) * 64
        if weights is not None:
            block += struct.pack("<16f", *weights[i:i+16])
        yield ref.half_planes(block)


def scores(q, weights, keys, bound):
    """All products, dot partials and weighted sums are small exact integers."""
    terms = list(zip(q, weights, strict=True))
    return [sum(w * max(0, 128 - 2 * (x ^ key).bit_count()) for x, w in terms)
            for key in keys[:bound]]


def fixture(spec, label):
    """Return one loadable index image, reference ID bytes and host-only row checks."""
    layout = spec["images"][label]
    rng = random.Random(layout["seed"])
    profile, length, h = spec["profile"], spec["tokens"], spec["index_heads"]
    q = [rng.getrandbits(128) for _ in range(ROWS * h)]
    weights = [rng.choice((-1, 1)) * rng.randint(1, 127) for _ in q]
    keys = [rng.getrandbits(128) for _ in range(16 * spec["pool_blocks"])]
    tiles = folded.request(profile, length, ROWS)
    snapshots, golden, checks = bytearray(), bytearray(), []
    for t, tile in enumerate(tiles):
        data = folded.descriptor(tile, t, layout["q"], layout["keys"], layout["ids"],
                                 spec["pool_blocks"])
        if folded.validate(data, ROWS, t) != tile:
            raise ValueError("descriptor mismatch")
        snapshots.extend(data)
        values = []
        for r, v in enumerate(tile.bounds):
            i = (2*t + r) * h
            values.append(scores(q[i:i+h], weights[i:i+h], keys, v))
        ids, merges = folded.select(tile, values)
        for r, row in enumerate(ids):
            # Independent full sort. Larger logical IDs win ties.
            order = sorted(range(len(values[r])), key=lambda j: (values[r][j], j))
            if row != sorted(order[-tile.k:]):
                raise ValueError("selection mismatch")
            golden.extend(struct.pack(f"<{tile.k}i", *row))
            n = length - ROWS + 2*t + r + 1
            checks.append(dict(n=n, visits=list(ref.visits(profile, n, row)),
                               merges=[(g, count, last) for g, rr, count, last in merges if rr == r]))
    image = snapshots + b"".join(pack(q, weights)) + b"".join(pack(keys))
    image.extend(bytes(layout["ids"] - layout["base"] - len(image)))
    image.extend(b"\xa5" * len(golden))
    if len(image) != layout["end"] - layout["base"]:
        raise ValueError("bad image size")
    return image, golden, checks


def emit(spec, root):
    root.mkdir(parents=True, exist_ok=False)
    for label in spec["images"]:
        image, ids, checks = fixture(spec, label)
        (root / f"{label}.bin").write_bytes(image)
        (root / f"{label}.expected.ids").write_bytes(ids)
        (root / f"{label}.expected.json").write_text(json.dumps(checks) + "\n")
    (root / "plan.json").write_text(json.dumps(spec, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES, nargs="?", default="csa24")
    parser.add_argument("--ki", type=int, help="override original context for a calibration run")
    parser.add_argument("--first-head", type=int, default=0)
    parser.add_argument("--requests", type=int, choices=REQUEST_COUNTS, default=2,
                        help="number of independent four-row requests in each schedule")
    parser.add_argument("--emit", type=Path, help="new local directory for index images and oracles")
    args = parser.parse_args()
    profile, ki, heads = CASES[args.case]
    spec = plan(profile, ki if args.ki is None else args.ki, heads, args.first_head, args.requests)
    if args.emit:
        emit(spec, args.emit)
    else:
        print(json.dumps(spec, indent=2))
