"""Project settled activity through complete electrical cones. Charge each mapped cell once."""

import argparse
import json
import math
import os
import re
import shutil
import subprocess
from collections import Counter, defaultdict
from pathlib import Path

from tables import make, technology

if not __debug__:
    raise RuntimeError("Run with Python assertions enabled")

HERE = Path(__file__).resolve().parent


def sha(p):
    return technology.digest(p)


def coverage(d, n):
    head = True
    hdr = []
    actual = 0
    with (d / "observed").open("w") as out, (d / "annotated.rpt").open() as f:
        for line in f:
            if head:
                if line.strip() == "Annotated pins:":
                    head = False
                else:
                    hdr.extend(line.split())
            elif line.strip():
                label, ident = line.split()
                assert label == "saif"
                print(ident, file=out)
                actual += 1
    assert actual == n and hdr == ["saif", str(n), "unannotated", "0"], (actual, n, hdr)
    generated = 0
    with (d / "expected").open("w") as out, (d / "pins.saif").open() as f:
        for l in f:
            key = ""
            if l.startswith("(INSTANCE ") and not l.startswith("(INSTANCE dut"):
                key = l.split()[1] + "/"
            for pin in re.findall(r"\((\w+) \(T0 ", l):
                print(key + pin, file=out)
                generated += 1
    assert generated == n
    for name in ["observed", "expected"]:
        subprocess.run(
            ["sort", "-S", "150M", "-o", name + ".txt", name],
            env=dict(os.environ, LC_ALL="C"),
            check=True,
            cwd=d,
        )
    assert sha(d / "observed.txt") == sha(d / "expected.txt")
    return sha(d / "expected.txt")


def price(d, types, scopes, steps):
    lo, hi, n, all_n, ports, pins = map(int, (d / "coverage.txt").read_text().split())
    print(d, lo, hi, n, all_n, ports, pins, flush=True)
    with (d / "sta.log").open("w") as f:
        result = subprocess.run(
            [technology.STA, "-no_init", "-exit", "../tile.tcl"],
            cwd=d,
            stdout=f,
            stderr=subprocess.STDOUT,
            check=False,
        )
    log = (d / "sta.log").read_text()
    if result.returncode or re.search(r"Error|Fatal", log):
        print(log[-1400:])
        raise ValueError(d)
    extra = [
        l
        for l in log.splitlines()
        if "Warning" in l and not l.startswith("Warning 1212: ../work/SIMPLE.lib")
    ]
    assert not extra, extra[:3]
    proof = coverage(d, pins)
    bill = defaultdict(Counter)
    kind = Counter()
    selected = {}
    with (d / "charge.tsv").open() as f:
        for l in f:
            i, o, k, work = l.split()
            i = int(i)
            o = int(o)
            typ = types[int(k)]
            assert lo <= i < hi and i not in selected and o in scopes
            assert math.isfinite(float(work)) and float(work) >= 0
            selected[i] = (o, typ, float(work))
    assert len(selected) == n
    with (d / "cells.rpt").open() as f:
        for _ in range(3):
            next(f)
        for row in f:
            ai, sw, lk, pow, name = row.split()
            assert name.startswith("g")
            i = int(name[1:])
            o, t, act = selected.pop(i)
            a, b, c, y = map(float, [ai, sw, lk, pow])
            assert all(map(math.isfinite, [a, b, c, y])) and math.isclose(
                a + b + c, y, rel_tol=3e-5, abs_tol=1e-14
            )
            kind[t] += 1
            block = bill[
                o,
                "ff"
                if t.startswith("DFF")
                else "buf"
                if t.startswith("BUF")
                else "logic",
            ]
            block["cells"] += 1
            block["input_switch_uJ"] += act * 0.245e-9
            block["internal_uJ"] += a * 3333 * steps * 1e-6
            block["sta_output_switch_uJ"] += b * 3333 * steps * 1e-6
            block["leakage_uJ"] += c * 3333 * steps * 1e-6
    assert not selected
    rec = {
        "begin": lo,
        "end": hi,
        "targets": n,
        "replicated": all_n - n,
        "ports": ports,
        "annotations": pins,
        "coverage": proof,
        "sha256": {
            nm: sha(d / nm)
            for nm in [
                "rx.v",
                "pins.saif",
                "charge.tsv",
                "loads.tcl",
                "cells.rpt",
                "annotated.rpt",
                "sta.log",
            ]
        },
    }
    return rec, bill, kind


def run(opt):
    top = opt.top
    recipe = json.loads(opt.receipt.read_bytes())
    trace = json.loads(opt.trace.read_bytes())
    model = json.loads(opt.banks.read_bytes())
    steps = recipe["steps"]
    assert type(steps) is int and 0 < steps <= 2**32 - 1
    assert sha(opt.netlist) == recipe["netlist"] and sha(opt.tc) == recipe["tc_sha256"]
    if not opt.project_only:
        assert sha(technology.STA) == opt.sta_sha256, (
            "Supply a qualified OpenSTA hash from the technology receipt"
        )
    netlist = opt.netlist.resolve()
    activity = opt.tc.resolve()
    dst = opt.dest.resolve()
    dst.mkdir()
    os.chdir(dst)
    make(trace, model, Path("tables"))
    for n in ("cells.txt", "banks.txt", "caps.txt"):
        shutil.copyfile(Path("tables") / n, n)
    shutil.copyfile(HERE / "tile.tcl", "tile.tcl")
    Path("work").mkdir()
    tech = technology.libraries(technology.NLDM, Path("work"))
    subprocess.run(
        [
            os.environ.get("CXX", "c++"),
            "-std=c++17",
            "-O3",
            HERE / "project.cpp",
            "-o",
            "project",
        ],
        check=True,
    )
    subprocess.run(
        ["./project", netlist, "tables/pins.txt", top, activity, str(steps), opt.width],
        check=True,
    )
    assert sha(Path("priced.graph")) == recipe["graph"]
    assert sha(netlist) == recipe["netlist"] and sha(activity) == recipe["tc_sha256"]
    types = [l.split()[0] for l in Path("cells.txt").read_text().splitlines()]
    scopes = {
        int(i): name
        for i, name in [
            line.split() for line in Path("scopes.tsv").read_text().splitlines()
        ]
    }
    assert scopes[0] == top
    counts = {
        k: int(n)
        for k, n in [
            l.split() for l in Path("priced.graph.counts").read_text().splitlines()
        ]
    }
    census = {k: v for k, v in counts.items() if not k.startswith("OB4RAM_")}
    gates = sum(census.values())
    standard_dff = census.get("DFFHQNx1_ASAP7_75t_R", 0)
    with Path("priced.graph").open() as f:
        nets, pi, po, nf, ng, nb = map(int, f.readline().split())
    assert nf == standard_dff == recipe["flops"] and ng == gates - nf == recipe["comb"]
    assert nb == sum(counts.values()) - gates == recipe["banks"]
    assert pi + 3 <= nets and po > 0
    manifest = {
        "steps": steps,
        "netlist": recipe["netlist"],
        "graph": recipe["graph"],
        "tc_sha256": recipe["tc_sha256"],
        "counts": census,
        "liberty_sha256": tech["sha256"],
        "period_ps": 3333,
        "voltage_v": 0.7,
        "table_sha256": {p.name: sha(p) for p in Path("tables").iterdir()},
    }
    technology.save(Path("inputs.json"), manifest)
    if opt.project_only:
        return
    seen = Counter()
    ledger = defaultdict(Counter)
    pieces = []
    for d in sorted(Path(".").glob("part-*"), key=lambda p: int(p.name[5:])):
        record, bill, inv = price(d, types, scopes, steps)
        assert (not pieces or pieces[-1]["end"] <= record["begin"]) and record[
            "end"
        ] <= nets
        pieces.append(record)
        seen.update(inv)
        for key, terms in bill.items():
            ledger[key].update(terms)
        if not opt.keep_parts:
            shutil.rmtree(d)
    assert seen == census
    totals = Counter()
    for row in ledger.values():
        totals.update(row)
    assert totals["cells"] == gates
    technology.save(
        Path("energy.json"),
        dict(
            **manifest,
            coverage=pieces,
            sta_sha256=opt.sta_sha256,
            totals=totals,
            scopes=[
                dict(scope=scopes[k], kind=t, **v)
                for (k, t), v in sorted(ledger.items())
            ],
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ["trace", "banks", "netlist", "tc", "receipt", "dest"]:
        cli.add_argument(field, type=Path)
    cli.add_argument(
        "--top",
        choices=["openbpu4_cluster_top", "openbpu4_fold_boundary"],
        default="openbpu4_cluster_top",
    )
    cli.add_argument(
        "--width",
        default="@3520000",
        help="Compact driver count per part, or @ followed by a context budget",
    )
    cli.add_argument("--keep-parts", action="store_true")
    cli.add_argument("--project-only", action="store_true")
    cli.add_argument("--sta-sha256")
    run(cli.parse_args())
