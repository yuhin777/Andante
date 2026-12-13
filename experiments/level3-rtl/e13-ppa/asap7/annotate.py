#!/usr/bin/env python3
"""Map sampled RTL bits onto preserved cell pins and synchronous SRAM outputs."""

from argparse import ArgumentParser
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import re
import sys

from banks import shapes
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "activity"))
from drivers import index
from saif import instance_paths, convert


def alias(role, name):
    """Return the direct logical read register and its packed bit offset."""
    direct = {"iram": "fetch_q", "metadata": "meta_q", "query": "resident_q",
              "masks": "masks_q", "l1d": "data_rdata_q", "l2": "data_rdata_q"}
    if role in direct:
        return name.rsplit(".", 1)[0] + "." + direct[role], 0
    suffix, signal, width = {
        "smem": (r"\.u_smem\.bank", "read_q", 32),
        "tmem": (r"\.mem\.bank", "rd_data", 128),
        "key": (r"\.g_key", "read_q", 512),
        "candidate": (r"\.g_bank", "bank_data", 51),
    }[role]
    match = re.fullmatch(r"(.+)" + suffix + r"\[(\d+)\]\.ram", name)
    if not match:
        raise ValueError(f"Unexpected {role} path {name}")
    return match[1] + "." + signal, width*int(match[2])


def banks(stats, top, paths, out):
    widths = {role: w for role, _, _, w, _ in shapes()}
    totals = Counter()
    for module, info in stats["modules"].items():
        for cell, count in info["num_cells_by_type"].items():
            if not cell.startswith("OB4RAM_"):
                continue
            if count != 1:
                raise ValueError(cell)
            name = module.split("$" + top + ".")[1]
            role = cell.removeprefix("OB4RAM_")
            path = "/".join((*paths[name], "g_" + role + ".u_mem"))
            signal, base = alias(role, name)
            for i in range(widths[role]):
                out.write(f"{signal}[{base+i}]\t{path}/rd[{i}]\n")
            totals[role] += widths[role]
    return totals


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("mapped", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("samples", nargs="+", type=Path, help="Name each input CASE.txt.gz")
    p.add_argument("--period-ps", type=int, default=5000)
    p.add_argument("--prefix", default="")
    p.add_argument("--shared", action="store_true",
                   help="Use the bus-name and width intersection when combining replay bindings")
    args = p.parse_args()
    top = (args.mapped / "top").read_text().strip()
    stats = json.loads((args.mapped / "area.json").read_text())
    paths = instance_paths(stats, top)
    pins = Path("drivers.tsv")
    args.out.mkdir(parents=True, exist_ok=True)
    # The fanout check proves that original cell names and pin identities
    # survive insertion. Index the unbuffered graph to follow adjacent QN/INV.
    with gzip.open(args.mapped / "netlist.v.gz", "rt") as src, pins.open("w") as out:
        counts = index(src, paths, top, out)
        counts["bank_output_bits"] = banks(stats, top, paths, out)
    (args.out / "drivers.json").write_text(json.dumps(counts, indent=2) + "\n")
    shared = None
    if args.shared:
        for sample in args.samples:
            with gzip.open(sample, "rt") as f:
                next(f)
                buses = {(a, int(w)) for a, w, _ in (line.split(maxsplit=2) for line in f)}
                shared = buses if shared is None else shared & buses
        if not shared:
            raise ValueError("No shared activity buses")
    expected = None
    for sample in args.samples:
        name = sample.name.removesuffix(".txt.gz")
        saif = Path(name + ".saif")
        with saif.open("w") as stream:
            result = convert(sample, stats, stream, args.period_ps, top, args.prefix, pins, shared)
        signature = hashlib.sha256()
        matched = Counter()
        with saif.open() as stream:
            for line in stream:
                if line.startswith("(INSTANCE g_") and ".u_mem\n" in line:
                    role = line.split("g_", 1)[1].split(".u_mem")[0]
                if line.startswith("(rd["):
                    matched[role] += 1
                if not line.startswith("(DURATION"):
                    signature.update(line.split(" (T0", 1)[0].encode())
        result.update(bank_output_bits=matched, pin_signature=signature.hexdigest())
        if expected is not None and expected != signature.digest():
            raise ValueError("Separate STA sessions required for different pin sets")
        expected = signature.digest()
        (args.out / f"{name}.sample").write_text(json.dumps(result, indent=2) + "\n")
        print(name, result, flush=True)


if __name__ == "__main__":
    main()
