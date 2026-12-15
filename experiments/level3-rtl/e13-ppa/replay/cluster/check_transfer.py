"""Exercise transfer on a small mapped graph with actual event simulation."""

import argparse
import json
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

from verify_transfer import digest

if not __debug__:
    raise RuntimeError("Enable Python assertions")
here = Path(__file__).resolve().parent
args = argparse.ArgumentParser()
args.add_argument(
    "tables", type=Path, help="Directory containing cells.txt and banks.txt"
)
args.add_argument(
    "--save", type=Path, help="Optional fresh directory to retain microcase artifacts"
)
opt = args.parse_args()
cluster, tables = here, opt.tables.resolve()
base = ["cells.txt", "pins.txt", "banks.txt", "openbpu4_fold_boundary"]
window = (73, 4, 73)
selected = [3, 54]


def language(repair, root=True, hold=True):
    scalar = """module core (clk, ddr_bytes_i, data, y);
  input clk;
  input [63:0] ddr_bytes_i;
  input data;
  output [2:0] y;
  wire [2:0] q;
  wire root;
  DFFHQNx1_ASAP7_75t_R q0 (.D(ddr_bytes_i[3]), .CLK(clk), .QN(q[0]));
  DFFHQNx1_ASAP7_75t_R q1 (.D(ddr_bytes_i[54]), .CLK(clk), .QN(q[1]));
  DFFHQNx1_ASAP7_75t_R q2 (.D(ddr_bytes_i[21]), .CLK(clk), .QN(q[2]));
  XOR2xp5_ASAP7_75t_R orig (.A(data), .B(q[0]), .Y(root));
  assign y = { q[2:1], root };
endmodule
"""
    if repair and root:
        scalar = scalar.replace("  XOR2", "  wire prebuf;\n  XOR2").replace(
            ".Y(root));",
            ".Y(prebuf));\n  BUFx6f_ASAP7_75t_R __ob4_root_iso_7 (.A(prebuf), .Y(root));",
        )
    main = """module openbpu4_fold_boundary (clk, ddr_bytes_i, payload, observed);
  input clk;
  input [63:0] ddr_bytes_i;
  input [1561:0] payload;
  output [690:0] observed;
  wire [2:0] out0;
  wire [2:0] out1;
"""
    for i in range(16):
        main += f"  wire [15:0] rd{i};\n"
    arg = "ddr_bytes_i"
    if repair and hold:
        arg = "held"
        main += "  wire [63:0] mid;\n  wire [63:0] held;\n"
        for i in range(64):
            if i in selected:
                main += f"""  INVxp67_ASAP7_75t_R __ob4_ddr_inv_{i} (.A(ddr_bytes_i[{i}]), .Y(mid[{i}]));
  INVx1_ASAP7_75t_R __ob4_ddr_out_{i} (.A(mid[{i}]), .Y(held[{i}]));
"""
            else:
                main += f"  assign held[{i}] = ddr_bytes_i[{i}];\n"
    for i in range(2):
        main += f"  core c{i} (.clk(clk), .ddr_bytes_i({arg}), .data(payload[{i}]), .y(out{i}));\n"
    zero = "9'b000000000"
    for i in range(16):
        main += f"""  OB4RAM_masks mem{i} (.clk(clk), .re(payload[5]), .we(payload[6]), .ra({zero}), .wa({zero}),
    .mask(2'b11), .wd(payload[31:16]), .rd(rd{i}));
"""
    main += (
        "  assign observed = { 668'b"
        + "0" * 668
        + ", out0[0], rd0, out1, out0 };\nendmodule\n"
    )
    return main + scalar


def records(seed):
    rng = random.Random(647)
    q = [seed] * 3
    mem = held = 65535 * seed
    for i in range(window[0]):
        ddr = rng.getrandbits(64)
        # Non-symmetric high counts catch a complement bug, including both DC rails.
        ddr = (ddr & ~(1 << 54)) | ((i % 7 == 0) << 54)
        word = rng.getrandbits(16)
        low = rng.getrandbits(2)
        re, we = (i % 3 == 0), (i % 3 == 1)
        v = (ddr << 1562) | (word << 16) | (we << 6) | (re << 5) | low
        y = [(q[2] << 2) | (q[1] << 1) | (q[0] ^ ((low >> k) & 1)) for k in range(2)]
        result = ((y[0] & 1) << 22) | (held << 6) | (y[1] << 3) | y[0]
        yield f"{v:x} {result:x} {(1 << 691) - 1:x}\n"
        if i and re:
            held = mem
        if i and we:
            mem = word
        q = [1 - ((ddr >> k) & 1) for k in (3, 54, 21)]


def run(*cmd, save=None, reject=None):
    p = subprocess.run(cmd, cwd=tmp, text=True, capture_output=True, check=False)
    if reject is not None:
        assert p.returncode and reject in p.stderr, (cmd, reject, p.stdout, p.stderr)
    else:
        assert not p.returncode, (cmd, p.stdout, p.stderr)
    if save:
        (tmp / save).write_text(p.stdout)
    return p.stdout


def replay(tag, v, seed):
    graph = tag + ".graph"
    run("./graph", v, *base, graph)
    result = run(
        "./event",
        graph,
        "trace",
        tag + ".tc",
        str(seed),
        *map(str, window),
        tag + ".banks",
    )
    assert "PASS 73 samples, 50443 checked bits, 69 priced intervals" in result, result
    run("./sinks", v, *base, tag + ".repeat", tag + ".tc", "69", save=tag + ".tsv")
    assert (tmp / graph).read_bytes() == (tmp / (tag + ".repeat")).read_bytes()
    with (tmp / graph).open() as f:
        _, _, _, nf, ng, nb = map(int, f.readline().split())
    meta = {
        "flops": nf,
        "comb": ng,
        "banks": nb,
        "steps": 69,
        "netlist": digest(tmp / v),
        "graph": digest(tmp / graph),
        "bank_sha256": digest(tmp / (tag + ".banks")),
        "tc_sha256": digest(tmp / (tag + ".tc")),
        "sinks_sha256": digest(tmp / (tag + ".tsv")),
    }
    (tmp / (tag + ".json")).write_text(json.dumps(meta))
    return meta


def test():
    for prog, path in [("transfer", here / "transfer.cpp")] + [
        (p, cluster / (p + ".cpp")) for p in ("event", "graph", "sinks")
    ]:
        run(
            os.getenv("CXX", "c++"),
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Wpedantic",
            "-I" + str(cluster),
            path,
            "-o",
            prog,
        )
    (tmp / "pins.txt").write_text("i ddr_bytes_i 64\ni payload 1562\no observed 691\n")
    for f in ["cells.txt", "banks.txt"]:
        (tmp / f).write_bytes((tables / f).read_bytes())
    (tmp / "old.v").write_text(language(False))
    for seed in (0, 1):
        (tmp / "trace").write_text("".join(records(seed)))
        old = "base" + str(seed)
        replay(old, "old.v", seed)
        for variant, root, hold in [
            ("none", False, False),
            ("buf", True, False),
            ("ddr", False, True),
            ("both", True, True),
        ]:
            tag = f"{variant}{seed}"
            out = "m" + tag
            v = tag + ".v"
            (tmp / v).write_text(language(True, root, hold))
            ref = replay(tag, v, seed)
            run("./transfer", "old.v", v, *base, old + ".tc", "69", out)
            assert digest(tmp / (out + ".graph")) == ref["graph"]
            run(
                sys.executable,
                "-B",
                here / "verify_transfer.py",
                "old.v",
                v,
                old + ".tc",
                old + ".json",
                old + ".banks",
                out,
                "--post-sha256",
                ref["netlist"],
                "--post-tc",
                tag + ".tc",
                "--post-banks",
                tag + ".banks",
                "--pre-sinks",
                old + ".tsv",
                "--post-sinks",
                tag + ".tsv",
                save=out + ".receipt.json",
            )
            proof = json.loads((tmp / (out + ".proof.json")).read_bytes())
            assert (
                proof["root_buffers"] == 2 * root
                and proof["ddr_pairs"] == 2 * hold
                and proof["ddr_d_pins"] == 4 * hold
            )
            print(
                "PASS",
                tag,
                proof["post_nodes"],
                "nodes",
                proof["endpoints"],
                "pins",
                ref["tc_sha256"],
            )
    src = language(True)
    bad = [
        (
            ".A(ddr_bytes_i[3]), .Y(mid[3])",
            ".A(ddr_bytes_i[54]), .Y(mid[3])",
            "wrong DDR source bit",
        ),
        (".A(mid[3]), .Y(held[3])", ".A(mid[54]), .Y(held[3])", "incompatible DDR"),
        (".ddr_bytes_i(held)", ".ddr_bytes_i(ddr_bytes_i)", "repair bypass"),
        (
            "INVxp67_ASAP7_75t_R __ob4_ddr_inv_3",
            "INVx1_ASAP7_75t_R __ob4_ddr_inv_3",
            "incorrect inserted type",
        ),
        (
            "BUFx6f_ASAP7_75t_R __ob4_root_iso_7",
            "INVx1_ASAP7_75t_R __ob4_root_iso_7",
            "incorrect inserted type",
        ),
        ("__ob4_root_iso_7", "no_marker", "unexpected cell replacement"),
        ("__ob4_root_iso_7", "__ob4_root_iso_7x", "bad unsigned"),
        (
            "assign y = { q[2:1], root }",
            "assign y = { q[2:1], prebuf }",
            "repair bypass",
        ),
        (".A(data), .B(q[0])", ".A(q[0]), .B(data)", "receiver mismatch"),
        (".A(prebuf), .Y(root)", ".A(data), .Y(root)", "buffer must isolate"),
        ("q2 (.D(ddr_bytes_i[21])", "q2 (.D(ddr_bytes_i[22])", "receiver mismatch"),
        (
            "q2 (.D(ddr_bytes_i[21]), .CLK(clk)",
            "q2 (.D(ddr_bytes_i[21]), .CLK(data)",
            "unexpected clock",
        ),
        ("out0[0], rd0", "out1[0], rd0", "different original source"),
        (".mask(2'b11)", ".mask(2'b10)", "receiver mismatch"),
        (".wd(payload[31:16])", ".wd(payload[32:17])", "receiver mismatch"),
        ("OB4RAM_masks mem0", "OB4RAM_masks renamed", "unexpected cell replacement"),
    ]
    for a, b, err in bad:
        assert a in src, a
        (tmp / "bad.v").write_text(src.replace(a, b, 1))
        run("./transfer", "old.v", "bad.v", *base, "base0.tc", "69", "bad", reject=err)
    run(
        "./transfer",
        "old.v",
        "both0.v",
        *base,
        "base0.tc",
        "68",
        "bad",
        reject="impossible",
    )
    run(
        "./transfer",
        "old.v",
        "both0.v",
        *base,
        "base0.tc",
        "69",
        "mboth0",
        reject="fresh output",
    )
    meta = json.loads((tmp / "base0.json").read_bytes())
    for key in [
        "flops",
        "banks",
        "comb",
        "sinks_sha256",
        "netlist",
        "graph",
        "tc_sha256",
    ]:
        (tmp / "tampered.json").write_text(json.dumps({**meta, key: 0}))
        run(
            sys.executable,
            "-B",
            here / "verify_transfer.py",
            "old.v",
            "both0.v",
            "base0.tc",
            "tampered.json",
            "base0.banks",
            "mboth0",
            "--post-sha256",
            digest(tmp / "both0.v"),
            "--pre-sinks",
            "base0.tsv",
            "--post-sinks",
            "both0.tsv",
            reject="AssertionError",
        )
    print("PASS", len(bad) + 9, "fail-closed controls")


print("design.hpp", digest(cluster / "design.hpp"))
print("transfer.cpp", digest(here / "transfer.cpp"))
if opt.save:
    tmp = opt.save.resolve()
    tmp.mkdir()
    test()
else:
    with tempfile.TemporaryDirectory(prefix="check-", dir=here) as folder:
        tmp = Path(folder)
        test()
