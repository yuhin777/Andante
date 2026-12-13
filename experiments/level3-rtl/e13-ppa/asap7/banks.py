#!/usr/bin/env python3
"""Generate one exact, synchronous logical boundary per payload bank."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "memory"))
from bind import FILES, SOURCES, overlay
from inventory import COMMON, ENGINE


def shapes():
    for name, count, words, width, *_, contract in COMMON + ENGINE:
        yield name, count, words, width, contract.startswith("1R1W")


def ports(words, width, dual):
    aw = (words - 1).bit_length()
    yield "clk", 1
    yield "re", 1
    yield "we", 1
    yield "ra" if dual else "addr", aw
    if dual:
        yield "wa", aw
    yield "wd", width
    yield "mask", (width + 7) // 8
    yield "rd", width


def generate(out):
    out.mkdir(parents=True, exist_ok=True)
    files = [str(out / "bank.sv")]
    seen = set()
    for entry in FILES.read_text().splitlines():
        path = Path(entry)
        if path.stem in SOURCES:
            if path.stem in seen:
                raise ValueError(path)
            seen.add(path.stem)
            entry = str(out / path.name)
            # Reuse the fingerprinted read-enable and sampling contract only.
            source = overlay(path).replace("ob4_sky130_bank", "ob4_logical_bank")
            if path.stem == "openbpu4_fold_select":
                if source.count("endmodule") != 1:
                    raise ValueError("Review the export counter location")
                source = source.replace("endmodule", """`ifndef SYNTHESIS
  longint unsigned export_reads = 0;
  always_ff @(posedge clk) begin
    if ($root.tb_folded.ap_rst_n && export_issue && export_live)
      export_reads <= export_reads + 64'd1;
  end
  final $display("E13_EXPORT %m %0d", export_reads);
`endif
endmodule""")
            Path(entry).write_text(source)
        files.append(entry)
    if seen != set(SOURCES):
        raise ValueError("Incomplete memory overlay")
    (out / "files.f").write_text("\n".join(files) + "\n")
    (out / "bank.sv").write_bytes(Path(__file__).with_name("bank.sv").read_bytes())
    decls, instances, duals = [], [], []
    for role, _, words, width, dual in shapes():
        geometry = f"WORDS == {words} && WIDTH == {width}"
        if dual:
            duals.append(f"({geometry})")
        names = list(ports(words, width, dual))
        pins = [("output" if key == "rd" else "input") +
                (f" [{n-1}:0]" if n > 1 else "") + f" {key}" for key, n in names]
        cell = f"OB4RAM_{role}"
        decls.append(f"(* blackbox *) module {cell}(" + ", ".join(pins) + ");\nendmodule")
        pins = [".addr(we ? wa : ra)" if key == "addr" else f".{key}" for key, n in names]
        instances.append(f"if ({geometry}) begin : g_{role}\n    {cell} u_mem (" +
                         ", ".join(pins) + ");\n  end")
    (out / "macros.v").write_text("\n".join(decls) + "\n")
    (out / "ports.svh").write_text("  " + " else ".join(instances)
                                   + ' else $error("Unknown logical SRAM geometry");\n')
    (out / "dual.svh").write_text("  localparam bit DUAL = " + " || ".join(duals) + ";\n")
    common = sum(r[1] for r in COMMON)
    total = common + 2 * sum(r[1] for r in ENGINE)
    (out / "counts.json").write_text(json.dumps({"native": {"instances": common},
                                                "folded": {"instances": total}}) + "\n")
    bench = Path("experiments/level3-rtl/e12-kernel-performance/folded/tb_folded.sv")
    source = bench.read_text()
    if source.count(".bank[b].mem[{") != 1:
        raise ValueError("Check the SMEM list probe")
    (out / bench.name).write_text(source.replace(".bank[b].mem[{", ".bank[b].ram.mem[{"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    generate(parser.parse_args().out)
