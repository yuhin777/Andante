"""Extract D transition times and QN loads once per repaired ACT-B map."""

import argparse
import gzip
import math
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from actb import HERE, TOP, check, load, technology
from ledger import DFF

sha = technology.digest


def timing(netlist, tables, tc, energy, dest, width):
    ref = load(energy)
    check(sha(technology.STA) == ref["sta_sha256"], "OpenSTA executable")
    check(sha(netlist) == ref["netlist"] and sha(tc) == ref["tc_sha256"], "map or activity")
    dest.mkdir()
    with TemporaryDirectory(dir=dest) as scratch:
        tmp = Path(scratch)
        for name in ("cells.txt", "pins.txt", "banks.txt", "caps.txt"):
            check(sha(tables / name) == ref["table_sha256"][name], name)
            shutil.copyfile(tables / name, tmp / name)
        (tmp / "work").mkdir()
        libs = technology.libraries(technology.NLDM, tmp / "work")
        check(libs["sha256"] == ref["liberty_sha256"], "wrong technology")
        subprocess.run([os.environ.get("CXX", "c++"), "-std=c++17", "-O3",
                        HERE / "project.cpp", "-o", tmp / "project"], check=True)
        subprocess.run(["./project", netlist, "pins.txt", TOP, tc, str(ref["steps"]),
                        width, "--ff-only"], cwd=tmp, check=True)
        graph = tmp / "priced.graph"
        check(sha(graph) == ref["graph"], "graph mismatch")
        with graph.open() as f:
            nets, _, _, nf, _, _ = map(int, f.readline().split())
        check(nf == ref["counts"][DFF], "flop census")
        shutil.copyfile(tmp / "scopes.tsv", dest / "scopes.tsv")
        with (tmp / "flops.tsv").open("rb") as src, gzip.open(dest / "flops.tsv.gz", "wb") as dst:
            shutil.copyfileobj(src, dst)
        seen = set()
        parts = []
        with gzip.open(dest / "timing.tsv.gz", "wb") as dst:
            for d in sorted(tmp.glob("part-*"), key=lambda p: int(p.name[5:])):
                lo, hi, count, context, _, _ = map(int, (d / "coverage.txt").read_text().split())
                print("STA", lo, hi, count, context, flush=True)
                log = dest / (d.name + ".log")
                with log.open("w") as out:
                    subprocess.run([technology.STA, "-no_init", "-exit", HERE / "ff_timing.tcl"],
                                   cwd=d, stdout=out, stderr=subprocess.STDOUT, check=True)
                for line in log.read_text().splitlines():
                    check(not any(t in line for t in ("Error", "Fatal", "Warning"))
                          or line.startswith("Warning 1212: ../work/SIMPLE.lib"), line)
                before = len(seen)
                with (d / "timing.tsv").open("rb") as f:
                    for row in f:
                        key, rise, fall, cap = row.split()
                        q = int(key)
                        check(lo <= q < hi and q not in seen, "duplicate or misassigned QN")
                        check(all(0 <= float(x) < math.inf for x in (rise, fall, cap)), "bad load/slew")
                        seen.add(q)
                        dst.write(row)
                check(len(seen) - before == count, "missing timing")
                parts.append(dict(begin=lo, end=hi, targets=count, context=context,
                                  digests={n: sha(d / n) for n in
                                           ("rx.v", "loads.tcl", "charge.tsv", "timing.tsv")}))
                shutil.rmtree(d)
        check(len(seen) == nf, "incomplete extraction")
        meta = {k: ref[k] for k in ("sta_sha256", "netlist", "graph", "liberty_sha256",
                                    "table_sha256", "period_ps", "voltage_v")}
        technology.save(dest / "timing.json", dict(
            **meta, nets=nets, flops=nf, parts=parts, source=sha(energy),
            files={n: sha(dest / n) for n in ("flops.tsv.gz", "timing.tsv.gz", "scopes.tsv")},
            code={n: sha(HERE / n) for n in ("ff_timing.py", "ff_timing.tcl", "project.cpp", "design.hpp")},
        ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("netlist", "tables", "tc", "energy", "dest"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--width", default="@3520000")
    args = parser.parse_args()
    timing(*(getattr(args, k).resolve() for k in ("netlist", "tables", "tc", "energy", "dest")),
           args.width)
