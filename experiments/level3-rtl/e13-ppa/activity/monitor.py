#!/usr/bin/env python3
"""Generate a passive monitor for the pinned E12 Verilator 5.020 build."""
from pathlib import Path
import re
import sys


def instrument(out):
    src = Path("experiments/level3-rtl/e12-kernel-performance/folded")
    cpp = (src / "sim.cpp").read_text()
    for anchor, replacement in (
        ('#include "layout.h"', '#include "layout.h"\n#include "activity.h"'),
        ("    Vtb_folded d;", "    Vtb_folded d;\n    Activity activity{d};"),
        ("        if (d.run_o) monitor();",
         "        if (d.ap_rst_n) activity.sample(tick);\n        if (d.run_o) monitor();"),
        ('        save(output/"output.bin",mem);',
         '        activity.finish((output/"activity.txt").string(), tick);\n        save(output/"output.bin",mem);'),
    ):
        if cpp.count(anchor) != 1:
            raise ValueError(f"Review E12 hook {anchor}")
        cpp = cpp.replace(anchor, replacement)
    (out / "driver.cpp").write_text(cpp)
    model = out / "sram_model.sv"
    sram = model.read_text()
    assert sram.count("endmodule") == 3
    model.write_text(sram.replace("endmodule", """  // Count physical array enables over the complete interval after reset.
  longint unsigned reads = 0, writes = 0, clocks = 0;
  always_ff @(posedge clk1) begin
    if ($root.tb_folded.ap_rst_n) begin
      clocks <= clocks + 64'd1;
      if (!csb1) reads <= reads + 64'd1;
      if (!csb0) writes <= writes + 64'd1;
    end
  end
  final $display("MACRO %m %0d %0d %0d", clocks, reads, writes);
endmodule"""))
    # Expose the full cluster input vectors even when they alias wrapper nets.
    top = Path("rtl/openbpu4/baseline/openbpu4_cluster_top.sv").read_text().split(");", 1)[0]
    probes = []
    for line in top.splitlines():
        m = re.match(r"  input logic\s*(\[\d+:0\])?\s*([^;]+)", line)
        if not m:
            continue
        for port in m[2].rstrip(",").split(","):
            port = port.strip()
            if port != "clk":
                probes.append(f"  wire {m[1] or ''} probe_{port} /*verilator public_flat_rd*/ = dut.kernel.cluster.{port};")
    assert len(probes) >= 20
    tb = out / "tb_folded.sv"
    tb.write_text(tb.read_text().replace("endmodule", "\n".join(probes) + "\nendmodule"))


def generate(obj):
    header = obj / "Vtb_folded___024root.h"
    prefix = "tb_folded__DOT__dut__DOT__kernel__DOT__cluster__DOT__"
    ports = "tb_folded__DOT__probe_"
    records = []
    for line in header.read_text().splitlines():
        m = re.fullmatch(r"\s*(?:VlUnpacked<)?(?:[CSIQ]Data|VlWide<\d+>)/\*(\d+):0\*/(?:, (\d+)>)? (tb_folded__\w+);", line)
        if not m:
            continue
        width, depth, raw = int(m[1]) + 1, int(m[2] or 1), m[3]
        if raw.startswith(ports):
            name = raw[len(ports):]
        elif raw.startswith(prefix):
            name = raw[len(prefix):].replace("__DOT__", ".").replace("__BRA__", "[").replace("__KET__", "]")
            if "__V" in name or "__05" in name or ".sram." in name:
                continue
        else:
            continue
        records.append((raw, name, width, depth))
    if len(records) < 100 or not any(n == "m_axi_rdata" for _, n, _, _ in records):
        raise RuntimeError("Verilator header format or probe names changed")
    with (obj / "bind.cpp").open("w") as out:
        print('#include "Vtb_folded.h"\n#include "Vtb_folded___024root.h"\n#include "activity.h"', file=out)
        print("Activity::Activity(const Vtb_folded& d) {", file=out)
        for raw, name, width, depth in records:
            print(f'  add("{name}", &d.rootp->{raw}, {width}, sizeof(d.rootp->{raw})/{depth}, {depth});', file=out)
        print("  previous.resize(bits); changes.resize(bits); highs.resize(bits); next(0);\n}", file=out)
    print(f"Sampling {len(records)} named RTL buses, {sum(w*d for _, _, w, d in records)} bits")


if __name__ == "__main__":
    {"instrument": instrument, "generate": generate}[sys.argv[1]](Path(sys.argv[2]))
