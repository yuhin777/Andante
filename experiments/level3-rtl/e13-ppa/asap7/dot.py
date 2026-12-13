#!/usr/bin/env python3
"""Check an ASAP7 32-product slice and measure every settled cell output."""

from argparse import ArgumentParser
from collections import defaultdict
import gzip
import json
from pathlib import Path
import random
import re
import subprocess

from banks import SOURCES
from events import require
from hashlib import sha256


def cell_models(lib, types):
    definitions, outputs = [], {}
    for f in sorted(lib.glob("asap7sc7p5t_*_RVT_TT_nldm_2*.lib*")):
        data = gzip.decompress(f.read_bytes()).decode() if f.suffix == ".gz" else f.read_text()
        for block in data.split("\n  cell (")[1:]:
            cell = block.partition(")")[0]
            if cell not in types:
                continue
            pins = {}
            for part in block.split("\n    pin (")[1:]:
                pins[part.partition(")")[0]] = part
            names = [n for n, v in pins.items() if "direction : input;" in v]
            y, = [n for n, v in pins.items() if "direction : output;" in v]
            expr = re.search(r'\bfunction\s*:\s*"([^"]+)"', pins[y])[1]
            if cell == "DFFHQNx1_ASAP7_75t_R":
                require(y == "QN" and expr == "IQN" and re.search(
                    r'next_state\s*:\s*"!D"', block) and re.search(r'clocked_on\s*:\s*"CLK"', block), cell)
                logic = "always @(posedge CLK) QN <= ~D;"
                decl = "reg "
            else:
                require(re.fullmatch(r"[\w ()*!+]+", expr) and y == "Y", cell)
                logic = "assign Y = " + expr.replace("*", "&").replace("+", "|").replace("!", "~") + ";"
                decl = ""
            outputs[cell] = y
            definitions.append(f"module {cell}(input {', '.join(names)}, output {decl}{y}); {logic} endmodule")
    require(set(outputs) == types, types - set(outputs))
    return "\n".join(definitions), outputs


def vectors(count, repeat):
    # Values in half-units. Compare signed sums in exact quarter-units.
    rng = random.Random(0xE213)
    q = [rng.getrandbits(128) for _ in range(128)]

    def decode(x):
        return (0, 1, 2, 3, 4, 6, 8, 12)[x & 7] * (-1 if x & 8 else 1)

    seen = set()
    lines = []
    for i in range(count + 4):
        if i % repeat == 0:
            k = rng.getrandbits(128)
        step = i % 128
        # Frozen H64 issue order. The query row occupies the high address bit.
        head = ((step >> 4) << 3) | (((step >> 1) & 3) << 1) | (0 if step & 8 else 1)
        addr = ((step & 1) << 6) | head
        terms = []
        for lane in range(32):
            a, b = (x >> (4*lane) & 15 for x in (q[addr], k))
            seen.add((a, b))
            terms.append(decode(a)*decode(b))
        result = ((int(any(terms)) << 26) | ((sum(terms[16:]) & 8191) << 13) | (sum(terms[:16]) & 8191))
        lines.append(f"{addr:02x}{k:032x}{result:07x}")
    require(len(seen) == 256, "Incomplete FP4 coverage")
    Path("query.hex").write_text("".join(f"{word:032x}\n" for word in q))
    Path("vectors.hex").write_text("\n".join(lines) + "\n")


def testbench(ports, count):
    samples = ",\n    ".join("dut." + name for name, _ in ports)
    return f"""module OB4RAM_query(input clk, re, we, input [6:0] addr, input [127:0] wd,
  input [15:0] mask, output reg [127:0] rd);
  reg [127:0] mem [0:127];
  always @(posedge clk) begin
    if (we) mem[addr] <= wd;
    if (re) rd <= mem[addr];
    if ((we && re) || (we && !(&mask))) $fatal(1,"Illegal query port request");
  end
endmodule
module test;
  bit clk, read_i, write_i;
  bit [6:0] addr_i;
  bit [127:0] data_i, key_i;
  wire active_o, rtl_active;
  wire [25:0] partial_o, rtl_partial;
  openbpu4_slice_probe dut (.*);
  openbpu4_fold_score_slice rtl (.active_o(rtl_active), .partial_o(rtl_partial), .*);
  reg [127:0] query [0:127];
  reg [163:0] vec [0:{count+3}];
  wire [{len(ports)-1}:0] settled = {{
    {samples}
  }};
  integer f;
  initial begin
    $readmemh("query.hex", query);
    $readmemh("vectors.hex", vec);
    f=$fopen("state.txt","w");
    write_i=1;
    for (int i=0;i<128;i++) begin
      addr_i=i; data_i=query[i]; #1 clk=1; #1 clk=0;
    end
    write_i=0; read_i=1; data_i=0;
    for (int i=0;i<{count+4};i++) begin
      addr_i=vec[i][162:156]; key_i=vec[i][155:28];
      #1 clk=1; #1 clk=0;
      if (i>=3) begin
        if ({{active_o,partial_o}} !== vec[i-3][26:0] ||
            {{rtl_active,rtl_partial}} !== vec[i-3][26:0]) $fatal(1,"Mismatch at %d",i);
        $fdisplay(f,"%b",settled);
      end
    end
    $fclose(f);
    $display("PASS FP4 RTL, mapped slice and integer oracle");
    $finish;
  end
endmodule
"""


def measure(paths, label, count, period):
    pins = defaultdict(list)
    states = Path("state.txt").read_bytes().splitlines()
    require(len(states) == count+1 and all(len(s) == len(paths) and not s.strip(b"01") for s in states),
            "Unknown or incomplete settled state")
    for name, column in zip(paths, zip(*states)):
        values = bytes(column)
        high = values[1:].count(b"1")
        tc = values.count(b"10") + values.count(b"01")
        path, _, pin = name.rpartition("/")
        pins[path].append(f"({pin} (T0 {(count-high)*period})(T1 {high*period})(TX 0)(TC {tc})(IG 0))")
    with Path(label + ".saif").open("w") as stream:
        print(f"""(SAIFILE (SAIFVERSION "2.0") (DIRECTION "backward") (DESIGN )
(DIVIDER /) (TIMESCALE 1 ps) (DURATION {period*count})
(INSTANCE dut""", file=stream)
        stack = []
        for path, nets in sorted(pins.items()):
            parts = path.split("/") if path else []
            n = 0
            while n < min(len(parts), len(stack)) and parts[n] == stack[n]:
                n += 1
            print(")"*(len(stack)-n), file=stream)
            for part in parts[n:]:
                print(f"(INSTANCE {part}", file=stream)
            print("(NET", *nets, ")", sep="\n", file=stream)
            stack = parts
        print(")"*(len(stack)+2), file=stream)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("graph", type=Path)
    p.add_argument("lib", type=Path)
    args = p.parse_args()
    require(sha256(args.source.read_bytes()).hexdigest() == SOURCES["openbpu4_fold_score"], "RTL drift")
    original = args.source.read_text().split("module openbpu4_fold_score_slice (")[1].split("endmodule")[0]
    rtl = "module openbpu4_fold_score_slice (" + original + "endmodule\n"
    graph = args.graph.read_text()
    parts = ["module " + n + graph.split("module " + n, 1)[1].split("endmodule")[0] + "endmodule"
             for n in (r"\openbpu4_slice_probe ", r"\ob4_logical_bank$openbpu4_fold_engine.scorer.g_slice[0].slice.query_ram ")]
    cells = []
    for prefix, part in zip(("", "query_ram/"), parts):
        for kind, inst in re.findall(r"^  (\w+_ASAP7_75t_R) (\w+) \($", part, re.M):
            cells.append((kind, prefix + inst))
    definitions, outputs = cell_models(args.lib, {t for t, _ in cells})
    pins = [(inst.replace("/", ".") + "." + outputs[t], inst + "/" + outputs[t]) for t, inst in cells]
    pins.extend((f"resident_q[{i}]", f"query_ram/g_query.u_mem/rd[{i}]") for i in range(128))
    for port, width in (("addr_i", 7), ("read_i", 1), ("write_i", 1), ("key_i", 128), ("data_i", 128)):
        for i in range(width):
            key = port + (f"[{i}]" if width > 1 else "")
            pins.append((key, key))
    count = 4096
    Path("test.sv").write_text("\n".join([definitions, *parts, rtl, testbench(pins, count)]))
    subprocess.run(["iverilog", "-g2012", "-s", "test", "-o", "probe", "test.sv"], check=True)
    for label, repeat in (("independent", 1), ("reuse", 128)):
        vectors(count, repeat)
        subprocess.run(["vvp", "probe"], check=True)
        measure([k for _, k in pins], label, count, 5000)
    print(json.dumps(dict(digital_cells=len(cells), sampled_outputs=len(pins), pairs=count)))


if __name__ == "__main__":
    main()
