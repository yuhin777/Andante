#!/usr/bin/env python3
"""Cross-check the logical interfaces against a pinned LambdaPDK checkout."""

import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess

from banks import shapes

REVISION = "2589cc8875f5377e6ddbb69612abec5781f3997e"
ROOT = "lambdapdk/asap7/libs/fakeram7"


def inventory(root):
    kinds, duplicates, manifest = defaultdict(list), defaultdict(list), {}
    for model in sorted(root.glob("verilog/fakeram7_*.v")):
        name = model.stem
        kind, depth, width = re.fullmatch(r"fakeram7_(sp|dp|tdp)_(\d+)x(\d+)", name).groups()
        d, w = int(depth), int(width)
        kinds[kind].append((d, w, name))
        lib = root / "nldm" / (name + ".lib")
        for path in (model, lib, root / "lef" / (name + ".lef")):
            manifest[str(path.relative_to(root))] = sha256(path.read_bytes()).hexdigest()
        src = model.read_text()
        if not all(re.search(pattern, src) for pattern in (
                rf"parameter BITS\s*=\s*{w};", rf"parameter WORD_DEPTH\s*=\s*{d};",
                r"input\s+\[BITS-1:0\]\s+w_mask_in", r"rd_out\w* <= 'x;")):
            raise ValueError(name)
        # Detect aliases as a quality check. Never feed these values to the cost model.
        view = lib.read_text()
        leak = re.search(r"\bcell_leakage_power\s*:\s*([^;]+);", view)[1]
        clock = re.findall(r"(?:rise|fall)_power\(\w+_clkslew\)\s*\{[^}]*?values\s*\(([^)]+)", view)
        if not clock:
            raise ValueError(f"No clock table for {name}")
        duplicates[kind, leak, tuple(clock)].append(name)
    if {k: len(v) for k, v in kinds.items()} != {"sp": 15, "dp": 15, "tdp": 15}:
        raise ValueError("Review LambdaPDK catalog changes")
    return kinds, [g for g in duplicates.values() if len(g) > 1], manifest


def choose(options, depth, width):
    # Use a single row decoder per logical bank. Round depth up and stripe width.
    bits, slices, d, w, cell = min((d * w * ((width + w - 1) // w),
                                   (width + w - 1) // w, d, w, name)
                                  for d, w, name in options if d >= depth)
    return dict(cell=cell, width_slices=slices, depth=d, width=w, installed_bits=bits)


def bench(role, kind, depth, width, mapping):
    cell = mapping["cell"]
    w, count = mapping["width"], mapping["width_slices"]
    total = w * count
    aw = (mapping["depth"] - 1).bit_length()
    if kind == "sp":
        pins = ".clk(clk), .ce_in(re|we), .we_in(we), .addr_in(we?wa:ra), .wd_in(data), .w_mask_in(be), .rd_out(q)"
    else:
        clocks = (".clk(clk), .ce_in(re|we)" if kind == "dp" else
                  ".clk_A(clk), .ce_in_A(re), .clk_B(clk), .ce_in_B(we)")
        pins = clocks + """,
      .we_in_A(1'b0), .addr_in_A(ra), .wd_in_A({W{1'b0}}), .w_mask_in_A({W{1'b0}}), .rd_out_A(q),
      .we_in_B(we), .addr_in_B(wa), .wd_in_B(data), .w_mask_in_B(be), .rd_out_B()"""
    return f"""module test_{role}_{kind}(output bit done);
  localparam integer W={w}, N={width}, P={total}, D={depth};
  bit clk, re, we, valid;
  bit [{aw-1}:0] ra, wa;
  bit [N-1:0] wd, mask, expected, reference [0:D-1];
  wire [P-1:0] data_all = P'(wd), mask_all = P'(mask);
  wire [P-1:0] raw;
  logic [N-1:0] held;
  wire [N-1:0] rd = valid ? raw[N-1:0] : held;
  for (genvar i=0; i<{count}; i++) begin
    wire [W-1:0] data = data_all[i*W+:W], be = mask_all[i*W+:W];
    wire [W-1:0] q;
    {cell} u_mem ({pins});
    assign raw[i*W+:W] = q;
  end
  // Raw FakeRAM emits X when disabled and can update on writes.
  always @(posedge clk) begin
    if (valid) held <= raw[N-1:0];
    valid <= re;
  end
  task automatic step(input bit r, input integer a, input bit wr, input integer b);
    begin
      re=r; ra=a; we=wr; wa=b;
      if (re) expected=reference[ra];
      if (we) reference[wa]=(reference[wa]&~mask)|(wd&mask);
      #1 clk=1; #1 clk=0;
      if (!re && !we && raw !== {{P{{1'bx}}}}) $fatal(1, "CE behavior changed");
      if ((re || !$isunknown(held)) && rd !== expected) $fatal(1, "%m data mismatch %d", a);
    end
  endtask
  initial begin
    mask='1;
    for (int i=0; i<D; i++) begin wd={{N{{1'b1}}}} ^ i; step(0,0,1,i); end
    for (int i=0; i<D; i++) step(1,i,0,0);
    step(0,0,0,0);
    if (rd !== expected) $fatal(1, "Disabled read lost the word");
    for (int i=0; i<D; i++) begin
      wd=~reference[i];
      for (int j=0; j<N; j++) mask[j]=((j/8+i)%2)==0;
      step({int(kind != "sp")},(i+1)%D,1,i);
    end
    for (int i=D-1; i>=0; i--) step(1,i,0,0);
    step(0,0,0,0);
    $display("PASS {role} {kind} {cell} {count}");
    done=1;
  end
endmodule
"""


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkout", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    repo, out = args.checkout.resolve(), args.out.resolve()
    rev = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
    if rev != REVISION:
        raise ValueError("Unexpected LambdaPDK revision")
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--", ROOT], cwd=repo, check=True)
    views = repo / ROOT
    kinds, collisions, hashes = inventory(views)
    out.mkdir(parents=True, exist_ok=True)
    tests, instances, rows = [], [], []
    for role, banks, d, w, dual in shapes():
        for kind in (("dp", "tdp") if dual else ("sp",)):
            opt = choose(kinds[kind], d, w)
            rows.append(dict(role=role, banks=banks, interface=kind, words=d, bits=w, **opt))
            tests.append(bench(role, kind, d, w, opt))
            instances.append(f"  test_{role}_{kind} t{len(instances)}(done[{len(instances)}]);")
    (out / "catalog.json").write_text(json.dumps(dict(revision=rev, hashes=hashes, mappings=rows,
                                                      repeated_power_signatures=collisions), indent=2) + "\n")
    (out / "test.sv").write_text("".join(tests) + f"module test;\n  wire [{len(tests)-1}:0] done;\n"
                                 + "\n".join(instances) + """
  initial begin wait (&done); $display("PASS ALL"); $finish; end
  initial begin #100000; $fatal(1, "timeout"); end
endmodule
""")
    (out / "models.f").write_text("".join(str(views / "verilog" / (cell + ".v")) + "\n"
                                          for cell in sorted({r["cell"] for r in rows})))


if __name__ == "__main__":
    main()
