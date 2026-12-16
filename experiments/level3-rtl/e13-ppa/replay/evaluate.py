"""Run full, settled Folded gate replay in a sealed, staged ORFS working set."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from graphlib import TopologicalSorter
from pathlib import Path
import gzip, hashlib, json, math, re, shutil, subprocess, sys
from technology import YOSYS, STA, NLDM, libraries, digest, save

TOP = "openbpu4_fold_boundary"
DIMS = {
    "metadata": (128, 64),
    "query": (128, 128),
    "key": (17, 512),
    "candidate": (640, 51),
    "masks": (320, 16),
}
CYCLE = 3333
OUTPUT_LOAD = 3.898


def run(*args):
    subprocess.run(args, check=True)


def cells(work):
    # Only process the technology files authenticated by technology.libraries.
    tech = libraries(NLDM)
    lib = {}
    for path in sorted(work.glob("*.lib")):
        for block in path.read_text().split("\n  cell (")[1:]:
            name = block.split(")")[0]
            inputs = {}
            outputs = {}
            for pin in block.split("\n    pin (")[1:]:
                n = pin.split(")")[0]
                if "direction : input;" in pin:
                    inputs[n] = float(
                        re.search(r"\n      capacitance\s*:\s*([0-9.]+);", pin)[1]
                    )
                elif "direction : output;" in pin:
                    f = re.search(r'\bfunction\s*:\s*"([^"]+)";', pin)
                    if f:
                        outputs[n] = f[1]
            if len(outputs) != 1:
                continue
            y, expr = next(iter(outputs.items()))
            if name == "DFFHQNx1_ASAP7_75t_R":
                assert y == "QN" and set(inputs) == {"D", "CLK"}
                lut = None
            else:
                if (
                    not inputs
                    or len(inputs) > 6
                    or not re.fullmatch(r"[() ~!*+&|^A-E123]+", expr)
                ):
                    continue
                expr = expr.replace("!", "~").replace("*", "&").replace("+", "|")
                co = compile(expr, "<liberty>", "eval")
                lut = sum(
                    (
                        eval(
                            co,
                            {"__builtins__": {}},
                            {n: (i >> j) & 1 for j, n in enumerate(inputs)},
                        )
                        & 1
                    )
                    << i
                    for i in range(1 << len(inputs))
                )
            lib[name] = (inputs, y, lut)
    return lib, tech


def block(name):
    for prefix, group in [
        ("ctrl.", "controller"),
        ("engine.selector.", "selector"),
        ("engine.fetch.", "fetch"),
        ("engine.scorer.g_slice[", "d32"),
        ("engine.scorer.meta_ram", "meta"),
        ("engine.scorer.acc_add.", "acc"),
        ("engine.scorer.mul_fma.", "mul"),
        ("engine.scorer.high.", "k64"),
        ("engine.scorer.low.", "k64"),
        ("engine.scorer.", "scorer_parent"),
        ("engine.", "engine"),
    ]:
        if name.startswith(prefix):
            return group
    raise ValueError("unknown instance " + name)


def num(n):
    if isinstance(n, int):
        assert n >= 2
        return n
    if n not in ("0", "1"):
        raise ValueError("unbound pin " + str(n))
    return int(n)


def bus(ports, names):
    assert all(len(ports[k]) == w for k, w in names)
    return sum((ports[k] for k, _ in reversed(names)), [])


def graph(arm, run_info, meta, lib, tech, folder):
    raw = gzip.decompress(Path("../" + arm + ".v.gz").read_bytes())
    assert hashlib.sha256(raw).hexdigest() == run_info["netlist_sha256"]
    Path("boundary.v").write_bytes(raw)
    # Flatten only, without synthesis or any change to the set of leaf cells.
    ref = Counter(re.findall(r"^  (\w+_ASAP7_75t_R) ", raw.decode(), re.M))
    run(
        str(YOSYS),
        "-q",
        "-p",
        "read_verilog boundary.v; flatten -noscopeinfo; write_json flat.json",
    )
    m = json.load(open("flat.json"))["modules"][TOP]
    ports = {k: list(map(num, v["bits"])) for k, v in m["ports"].items()}
    pi, po = [bus(ports, meta[k]) for k in ("inputs", "outputs")]
    (clk,) = ports["clk"]
    assert len(pi) == len(set(pi)) == 1626 and len(po) == 691
    assert (
        set(ports)
        == {"clk"} | dict(meta["inputs"]).keys() | dict(meta["outputs"]).keys()
    )
    banks = []
    rams = set()
    dff = {}
    comb = {}
    drivers = {}
    sinks = Counter()
    groups = {}
    pins = {}
    bank_caps = Counter()

    def bit(n):
        return "1'b" + str(n) if n < 2 else "clk" if n == clk else "n" + str(n)

    for name, c in m["cells"].items():
        typ = c["type"]
        cx = {k: list(map(num, vs)) for k, vs in c["connections"].items()}
        if typ.startswith("OB4RAM_"):
            role = typ.removeprefix("OB4RAM_")
            depth, width = DIMS[role]
            aw = (depth - 1).bit_length()
            assert cx["clk"] == [clk] and len(cx["rd"]) == len(cx["wd"]) == width
            assert (
                len(cx["mask"]) == (width + 7) // 8
                and len(cx["re"]) == len(cx["we"]) == 1
            )
            ra, wa = (
                (cx["ra"], cx["wa"]) if role == "masks" else (cx["addr"], cx["addr"])
            )
            assert len(ra) == len(wa) == aw
            banks.append(
                [
                    role,
                    depth,
                    width,
                    aw,
                    *cx["re"],
                    *cx["we"],
                    *ra,
                    *wa,
                    *cx["mask"],
                    *cx["wd"],
                    *cx["rd"],
                ]
            )
            rams.update(cx["rd"])
            for k, vs in cx.items():
                if k != "rd":
                    bank_caps.update(vs)
            continue
        ins, y, lut = lib[typ]
        assert set(cx) == set(ins) | {y} and all(len(v) == 1 for v in cx.values())
        n = cx[y][0]
        assert n > 1 and n not in drivers
        drivers[n] = typ
        pins[n] = {k: v[0] for k, v in cx.items()}
        groups[n] = block(name)
        for k, cap in ins.items():
            sinks[cx[k][0]] += cap
        if lut is None:
            assert cx["CLK"] == [clk]
            dff[n] = cx["D"][0]
        else:
            comb[n] = lut, [cx[k][0] for k in ins]
    assert Counter(b[0] for b in banks) == run_info["banks"]
    assert len(rams) == sum(b[2] for b in banks)
    assert Counter(drivers.values()) == ref and len(dff) == run_info["flops"]
    # Yosys counts the memory leaves in its pre-buffer cell total.
    assert len(drivers) + len(banks) == run_info["cells"] + run_info["buffers"]
    area = math.fsum(tech["area_um2"][t] for t in drivers.values())
    assert abs(area - run_info["area_um2"] - run_info["buffers_um2"]) < 1e-5
    inp = {*pi, *rams, clk}
    assert not inp.intersection(drivers) and len(inp) == len(pi) + len(rams) + 1
    assert set(sinks) | set(bank_caps) | set(po) <= inp | set(drivers) | {0, 1}
    nn = max(inp | set(drivers)) + 1
    order = [
        n
        for n in TopologicalSorter(
            {n: a for n, (lut, a) in comb.items()}
        ).static_order()
        if n in comb
    ]
    assert len(order) == len(comb)
    print("graph", arm, len(dff), len(order), Counter(groups.values()), flush=True)
    with open("graph", "w") as f:
        print(nn, len(pi), len(po), len(dff), len(order), len(banks), file=f)
        print(*pi, file=f)
        print(*po, file=f)
        for n, d in dff.items():
            print(d, n, file=f)
        for n in order:
            lut, a = comb[n]
            print(n, lut, len(a), *a, file=f)
        for b in banks:
            print(*b, file=f)
    # Apply output loads once on each driven output bit, keeping ties out of the projection.
    outputs = set(po) & set(drivers)
    assert len(outputs) == sum(n in drivers for n in po) and not (set(po) & inp)

    def wires(seq):
        return ",".join(map(bit, sorted(seq)))

    with open("rx.v", "w") as f:
        print(
            "module receiver(" + wires(inp | outputs) + ");",
            "input " + wires(inp) + ";",
            "output " + wires(outputs) + ";",
            "wire " + wires(set(drivers) - outputs) + ";",
            sep="\n",
            file=f,
        )
        for n, c in pins.items():
            print(
                drivers[n]
                + " g"
                + str(n)
                + " ("
                + ", ".join("." + k + "(" + bit(v) + ")" for k, v in c.items())
                + ");",
                file=f,
            )
        print("endmodule", file=f)
    save(
        folder / "ports.json",
        dict(
            inputs=sorted(inp),
            outputs=sorted(outputs),
            clock=clk,
            area_um2=area,
            constant_output_bits=len(po) - len(outputs),
            banks=banks,
            graph_sha256=digest(Path("graph")),
            receiver_sha256=digest(Path("rx.v")),
        ),
    )
    with gzip.open(folder / "nets.tsv.gz", "wt", compresslevel=2) as f:
        for n in sorted(inp | set(drivers)):
            group = groups.get(n, "clock" if n == clk else "ram" if n in rams else "in")
            print(
                n,
                drivers.get(n, "port"),
                group,
                sinks[n],
                bank_caps[n],
                file=f,
                sep="\t",
            )
    return nn, clk, pins, inp, outputs


def price(rec, steps, tally, clk, pins, inp, outputs):
    duration = steps * CYCLE

    def bit(n):
        return "clk" if n == clk else "n" + str(n)

    def annot(k, n):
        tc, high = tally[n]
        hi = int(high * CYCLE)
        assert 0 <= hi <= duration
        return f"({k} (T0 {duration-hi})(T1 {hi})(TX 0)(TC {tc})(IG 0))"

    expected = {bit(n) for n in inp | outputs}
    with open("exact.saif", "w") as f:
        print(
            '(SAIFILE\n(SAIFVERSION "2.0")\n(DIRECTION "backward")\n(DESIGN )\n(DIVIDER /)\n(TIMESCALE 1 ps)\n(DURATION '
            + str(duration)
            + ")\n(INSTANCE dut\n(NET",
            file=f,
        )
        for n in sorted(inp | outputs):
            print(annot(bit(n), n), file=f)
        print(")", file=f)
        for n, c in pins.items():
            expected.update(f"g{n}/{k}" for k in c)
            values = " ".join(annot(k, v) for k, v in c.items())
            print(f"(INSTANCE g{n} (NET {values}))", file=f)
        print("))", file=f)
    Path("power.tcl").write_text(
        """foreach group {AO INVBUF OA SIMPLE SEQ} {read_liberty ../lib/$group.lib}
read_verilog rx.v
link_design receiver
create_clock -name core -period 3333 [get_ports clk]
set_clock_transition 20 [get_clocks core]
set_input_transition 20 [all_inputs -no_clock]
set_load 3.898 [all_outputs]
read_saif -scope dut exact.saif
report_activity_annotation -report_annotated > annotated.rpt
report_power -digits 10 > power.rpt
report_power -instances [get_cells *] -digits 9 > cells.rpt
"""
    )
    with (rec / "sta.log").open("w") as f:
        subprocess.run(
            [str(STA), "-no_init", "-exit", "power.tcl"],
            stdout=f,
            stderr=subprocess.STDOUT,
            check=True,
        )
    shutil.copyfile("power.rpt", rec / "power.rpt")
    header, body = Path("annotated.rpt").read_text().split("Annotated pins:\n")
    got = {l.split()[1] for l in body.splitlines() if l.split()[0] == "saif"}
    assert (
        got == expected
        and len(got) == len(body.splitlines())
        and header.split() == ["saif", str(len(got)), "unannotated", "0"]
    )
    save(
        rec / "id.json",
        dict(
            steps=steps,
            duration_ps=duration,
            gates=len(pins),
            annotated=len(got),
            sha256={
                n: digest(Path(n))
                for n in [
                    "graph",
                    "rx.v",
                    "exact.saif",
                    "cells.rpt",
                    "annotated.rpt",
                    "power.tcl",
                    "tc",
                ]
            },
        ),
    )
    for name in ("cells.rpt", "annotated.rpt", "tc"):
        with gzip.open(rec / (name + ".gz"), "wb", compresslevel=2) as g:
            g.write(Path(name).read_bytes())
    print(
        rec,
        len(got),
        next(
            s
            for s in Path("power.rpt").read_text().splitlines()
            if s.startswith("Total")
        ),
        flush=True,
    )


def one(arm, job, output, lib, tech):
    import os

    folder = output / arm
    folder.mkdir()
    Path(arm).mkdir()
    os.chdir(arm)
    first = None
    for label in job["cases"]:
        meta = json.load(open("../" + label + ".json"))
        if first is None:
            first = meta
            nn, clk, pins, inp, outputs = graph(
                arm, job["runs"][arm], meta, lib, tech, folder
            )
        assert all(first[k] == meta[k] for k in ("inputs", "outputs"))
        with gzip.open("../" + label + ".hex.gz", "rb") as g, open("trace", "wb") as f:
            shutil.copyfileobj(g, f)
        assert digest(Path("trace")) == meta["sha256"]
        for seed in job["seeds"]:
            rec = folder / (label + "-" + str(seed))
            rec.mkdir()
            steps = meta["end"] - meta["begin"]
            run(
                "../replay",
                "graph",
                "trace",
                "tc",
                str(seed),
                str(meta["samples"]),
                str(meta["begin"]),
                str(meta["end"]),
                str(rec / "banks.tsv"),
            )
            tally = [
                tuple(map(int, line.split()))
                for line in Path("tc").read_text().splitlines()
            ]
            assert len(tally) == nn and all(
                0 <= a <= steps and 0 <= b <= steps for a, b in tally
            )
            assert tally[0] == (0, 0) and tally[1] == (0, steps)
            tally[clk] = (2 * steps, steps / 2)
            price(rec, steps, tally, clk, pins, inp, outputs)


def main():
    if not __debug__:
        raise ValueError("Run with assertions enabled")
    p = argparse.ArgumentParser()
    p.add_argument("--arm", choices=("c12", "quad"))
    args = p.parse_args()
    output = Path("evidence").resolve()
    if args.arm is None:
        output.mkdir()
        Path("lib").mkdir()
        tech = libraries(NLDM, Path("lib"))
        save(output / "technology.json", tech)
        run("g++", "-std=c++17", "-O3", "-march=native", "gates.cpp", "-o", "replay")
        with ThreadPoolExecutor(2) as pool:
            list(
                pool.map(
                    lambda a: run(sys.executable, "-B", "-u", __file__, "--arm", a),
                    ("c12", "quad"),
                )
            )
        print("PASS both arms")
    else:
        lib, tech = cells(Path("lib"))
        one(args.arm, json.load(open("job.json")), output, lib, tech)


if __name__ == "__main__":
    main()
