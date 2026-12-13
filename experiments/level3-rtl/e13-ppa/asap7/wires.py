#!/usr/bin/env python3
"""Reconstruct settled 0→1 transitions on two 512-bit folded CSA operand buses.

Use retained E12 out directories. K counts the full key_bits_q word including
scheduled but masked keys. Q counts all four live resident_q slices together.
Both buses start at zero per core for the two-state replay and hold across
tiles and requests. These counts exclude glitches, clocks and internal SRAM
nodes. They do not imply a wire length, capacitance or physical energy.
"""

from argparse import ArgumentParser
import csv
from dataclasses import dataclass
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "test/openbpu4_andante"))
import folded

LENGTHS = (8192, 16384, 24576, 32768, 49152)
MODES = ("serial", "mixed")
ARENA = 1 << 24


def require(test, message):
    if not test:
        raise ValueError(message)


@dataclass
class Bus:
    previous: int = 0
    rises: int = 0
    updates: int = 0

    def send(self, words, repeats=1):
        """Charge the initial transition once and each wrap between copies."""
        if not repeats:
            return
        first, last = words[0], words[-1]
        inside = sum((b & ~a).bit_count() for a, b in zip(words, words[1:]))
        self.rises += (first & ~self.previous).bit_count() + repeats * inside
        self.rises += (repeats - 1) * (first & ~last).bit_count()
        self.updates += repeats * len(words)
        self.previous = last


def vector(image, base, i, stride):
    # Each 16-vector block holds two 512-byte data planes followed by scales
    # and, for Q only, weights. Each plane supplies two 128-bit slices.
    start = base + (i // 16) * stride + (i % 16) * 32
    halves = image[start:start+32] + image[start+512:start+544]
    require(len(halves) == 64, "Short FP4 vector")
    return int.from_bytes(halves, "little")


def issue_queries(bus, words, bounds):
    # The first key's sequence repeats once per key until a row is masked.
    # Held slots do not advance the Q array output register.
    order = [(r, h) for _, key, r, h in folded.q_issues(64) if key == 0]
    first, last = min(bounds), max(bounds)
    for key, copies in ((0, first), (first, last - first)):
        bus.send([words[64*r + h] for r, h in order if key < bounds[r]], copies)


def reconstruct(image, tokens, rows):
    q = [Bus(), Bus()]
    k = [Bus(), Bus()]
    for req in range(2):
        base = req * ARENA
        for i, tile in enumerate(folded.request("csa", tokens, rows)):
            desc = image[base+128*i:base+128*(i+1)]
            require(folded.validate(desc, rows, i, len(image)) == tile, "Causal bounds")
            q0, k0, ids = (int.from_bytes(desc[s:s+8], "little") - (1 << 32) for s in (0, 8, 16))
            require(q0 == base + 0x1000 + 144*tile.heads*i, "Query offset")
            require(k0 == base + (0x10000 if rows == 4 else 0x20000), "Key offset")
            require(ids == base + (0x140000 if rows == 4 else 0x460000) + 8*tile.k*i, "ID offset")
            # Each core keeps its own state. The two half-word writes affect
            # disjoint bits, so composing the whole key preserves rise counts.
            k[i % 2].send([vector(image, k0, j, 1088) for j in range(16*tile.groups)])
            issue_queries(q[i % 2], [vector(image, q0, j, 1152) for j in range(128)], tile.bounds)
    return dict(key_rises=sum(b.rises for b in k), key_updates=sum(b.updates for b in k),
                query_rises=sum(b.rises for b in q), query_updates=sum(b.updates for b in q))


def input_digest(image, rows, heads):
    # The E12 fixture fills all output destinations with 0xa5 before execution.
    # Recover the initial image hash by restoring only the committed ID, BF16
    # and LSE regions. All source bytes, descriptors and guards stay unchanged.
    data = bytearray(image)
    for base in (0, ARENA):
        ids = base + (0x140000 if rows == 4 else 0x460000)
        data[ids:ids+rows*2048] = b"\xa5" * (rows*2048)
        for row in range(rows):
            output = base + 0xd00000 + 65536*row
            lse = base + 0xe00000 + 256*row
            data[output:output+1024*heads] = b"\xa5" * (1024*heads)
            data[lse:lse+4*heads] = b"\xa5" * (4*heads)
    return sha256(data).hexdigest()


def digest(manifest, name):
    hashes = [h for h, path in (l.split() for l in manifest.read_text().splitlines()) if path == name]
    require(len(hashes) == 1, f"Expected one {name} in {manifest}")
    return hashes[0]


def case(folder, n, rows):
    heads = 8 if rows == 4 else 64
    manifest = folder.with_suffix(".sha256") if rows == 4 else folder / "inputs.sha256"
    source = digest(manifest, "input.bin")
    with (folder.parent / "summary.csv").open() as stream:
        cases = [r for r in csv.DictReader(stream) if r["simulation"] == "full" and
                 int(r["tokens"]) == n and r["mode"] in MODES]
    require(sorted(r["mode"] for r in cases) == sorted(MODES), f"Need both folded runs for {n}")
    for module in ("score", "fetch", "engine"):
        path = f"rtl/openbpu4/folded/openbpu4_fold_{module}.sv"
        require(digest(folder.parent / "source.sha256", path) == sha256((ROOT / path).read_bytes()).hexdigest(),
                f"Review changed {module} before using its issue order")
    results = []
    for row in cases:
        mode = row["mode"]
        expected = f"PASS {mode} {n} A+B rows={rows*2} H=64 D=128 k=512 {heads} attention heads + LSE"
        require(expected in (folder / f"{mode}.check").read_text().splitlines(), f"{folder} {mode}")
        image = gzip.decompress((folder / mode / "output.bin.gz").read_bytes())
        result = sha256(image).hexdigest()
        require(len(image) == 2*ARENA and result == digest(folder / mode / "samples.sha256", "output.bin"),
                f"Output mismatch for {mode}")
        require(input_digest(image, rows, heads) == source, f"Input mismatch for {mode}")
        counts = reconstruct(image, n, rows)
        require(counts["key_updates"] == 16*int(row["groups"]), "K group count")
        require(counts["query_updates"] == int(row["live"]), "Q issue count")
        results.append(dict(**counts, input_sha256=source, output_sha256=result))
    require(results[0] == results[1], f"Serialized and mixed differ for {n}")
    return dict(**results[0], requests=2, rows_per_request=rows,
                cycles={r["mode"]: int(r["cycles"]) for r in cases})


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("out", nargs="+", type=Path, help="E12 frozen or CSA64 out directory")
    parser.add_argument("--tokens", nargs="+", type=int, choices=LENGTHS, help="Default to all present pairs")
    args = parser.parse_args()
    results = {}
    for n in args.tokens or LENGTHS:
        rows = 4 if n in (24576, 49152) else 16
        name = f"{n}-full" if rows == 4 else f"CSA-{n}-csa64"
        folders = [d / name for d in args.out if (d / name).is_dir()]
        if not folders and not args.tokens:
            continue
        require(len(folders) == 1 and str(n) not in results, f"Expected one paired case for {n}")
        results[str(n)] = case(folders[0], n, rows)
    require(results, "No supported E12 pairs")
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
