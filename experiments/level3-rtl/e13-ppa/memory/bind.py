#!/usr/bin/env python3
"""Bind the frozen cluster's synchronous arrays to SKY130 1RW1R macros."""

import argparse
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
FILES = Path("rtl/openbpu4/baseline/files.f")
MACROS = ((64, 256), (80, 64), (128, 256))

# Fail on any source drift. Review each affected sampling contract before
# updating its fingerprint. Only these seven bodies get generated overlays.
SOURCES = {
    "blackwell_banked_sram": "48ce3819ed61c0242a9398903f6436aa0ee6a6d2ac35bb5a3ebc6666958eba8d",
    "openbpu4_iram": "663dd13aa069ccec19d527c0767a18413930c51b35bc4b6399dfaad0673f1c27",
    "openbpu4_l1d_cache": "40417867880906076e62a002274622690605f7f2df3583b9d1d3f178dbd1d341",
    "openbpu4_l2_cache": "180e28bcd56200b0ed7d24a603810833ceec40b8bbe7dbdf92076919fd62bcec",
    "openbpu4_fold_fetch": "83dd2e152c2e0173e76674ebb85597b50a355b6d6738b007f9773b04a52bbd9c",
    "openbpu4_fold_score": "9e91af06d8f1567ca09ca668344fc1e8719c70711caff573af2a086f372a2dad",
    "openbpu4_fold_select": "f83dc657e471ae75acbba4a565fc8f1f004e121c529d6c6c1f2f1fe440e8e3a3",
}


def overlay(path, packed=False):
    """Exchange only the array and the original read register."""
    name = path.stem
    if sha256(path.read_bytes()).hexdigest() != SOURCES[name]:
        raise ValueError(f"Review the changed memory contract in {path} before binding")
    source = path.read_text()

    def replace(start, end, new):
        nonlocal source
        left = source.index(start)
        right = source.index(end, left + len(start))
        source = source[:left] + new + source[right:]

    if name == "blackwell_banked_sram":
        replace("    logic [WORD_W-1:0] mem", "`ifndef SYNTHESIS", """    ob4_sky130_bank #(.WORDS(DEPTH), .WIDTH(WORD_W)) ram (
      .clk, .re(read_enable[b]), .ra(read_addr[b]), .rd(read_q[b]),
      .we(write_enable[b]), .wa(write_addr[b]), .wd(write_data[b]), .mask(write_byte_mask[b])
    );
""")
    elif name == "openbpu4_iram":
        replace("  logic [63:0] mem", "  assign instr_o", """  logic [63:0] fetch_q;
  logic upper_q;
  ob4_sky130_bank #(.WORDS(4096), .WIDTH(64)) ram (
    .clk, .re(!we_i), .ra(fetch_i[12:1]), .rd(fetch_q),
    .we(we_i), .wa(addr_i), .wd(wdata_i), .mask('1)
  );
  always_ff @(posedge clk) upper_q <= fetch_i[0];
""")
    elif name in ("openbpu4_l1d_cache", "openbpu4_l2_cache"):
        words, addr = ("64", "set_idx") if name == "openbpu4_l1d_cache" else ("Sets", "index")
        replace('    (* ram_style = "block" *) logic [511:0] data_mem', "\n", "")
        replace("    always_ff @(posedge clk) begin\n      if (data_re)", "  end\n\n", f"""    ob4_sky130_bank #(.WORDS({words}), .WIDTH(512)) ram (
      .clk, .re(data_re), .ra({addr}), .rd(data_rdata_q),
      .we(data_we), .wa(data_waddr), .wd(data_wdata), .mask(data_wstrb)
    );
""")
    elif name == "openbpu4_fold_fetch" and packed:
        replace("  for (genvar s = 0; s < 2; s++) begin : g_key",
                "    always_ff @(posedge clk) begin\n      if (!rst_n", """  ob4_packed_keys ram (
    .clk, .re(key_rd_i), .rslot(slot_i), .ra(key_line_i), .rd(read_q),
    .we(k_commit), .wslot(fill_q[0]), .wa(line_q), .wd(rsp_i.data)
  );
  for (genvar s = 0; s < 2; s++) begin : g_key
""")
    elif name == "openbpu4_fold_fetch":
        replace("    logic [511:0] lines", "    always_ff @(posedge clk) begin\n      if (!rst_n", """    wire wr = k_commit && fill_q[0] == s;
    ob4_sky130_bank #(.WORDS(17), .WIDTH(512)) ram (
      .clk, .re(!wr && key_rd_i && slot_i == s), .ra(key_line_i), .rd(read_q[s]),
      .we(wr), .wa(line_q), .wd(rsp_i.data), .mask('1)
    );
""")
    elif name == "openbpu4_fold_score":
        replace("  logic [63:0] metadata", "  logic [31:0] ks_q", """  logic [63:0] meta_q;
  wire meta_wr = scale_wr_i || weight_wr_i;
  ob4_sky130_bank #(.WORDS(128), .WIDTH(64)) meta_ram (
    .clk, .re(!meta_wr && live_o), .ra(issue_addr), .rd(meta_q),
    .we(meta_wr), .wa(q_addr_i), .wd({2{q_data_i[31:0]}}),
    .mask(scale_wr_i ? 8'h0f : 8'hf0)
  );
""")
        replace("    if (scale_wr_i) metadata", "    weight_q <=", """    if (!meta_wr && live_o) ks_q <= key_scale_q;
""")
        replace("  logic [127:0] rows", "  logic signed [8:0] term_q", """  logic [127:0] resident_q, key_q;
  ob4_sky130_bank #(.WORDS(128), .WIDTH(128)) query_ram (
    .clk, .re(!write_i && read_i), .ra(addr_i), .rd(resident_q),
    .we(write_i), .wa(addr_i), .wd(data_i), .mask('1)
  );
""")
        replace("    if (write_i) rows", "    for (int i = 0; i < 32; i++)", """    if (!write_i && read_i) key_q <= key_i;
""")
    elif name == "openbpu4_fold_select":
        if packed:
            replace("  for (genvar lane = 0; lane < 8; lane++) begin : g_bank",
                    "  end\n  assign src_record", """  for (genvar p = 0; p < 4; p++) begin : g_pair
    wire selected = bank_index[2:1] == p;
    ob4_packed_candidates ram (
      .clk, .re(read_bank && (split || selected)), .we(write_bank && selected),
      .addr(bank_addr), .lane(bank_index[0]), .split,
      .wd(write_data), .rd(bank_data[p*2 +: 2])
    );
""")
        else:
            replace('    (* ram_style = "block" *) logic [50:0] records', "  end\n  assign src_record", """    wire wr = write_bank && bank_index[2:0] == lane;
    ob4_sky130_bank #(.WORDS(640), .WIDTH(51)) ram (
      .clk, .re(!wr && read_bank && (split || bank_index[2:0] == lane)),
      .ra(bank_addr), .rd(bank_data[lane]),
      .we(wr), .wa(bank_addr), .wd(write_data), .mask('1)
    );
""")
        replace("  logic [15:0] masks [320];", "  always_comb begin", """  logic [15:0] masks_q;
  logic [7:0] active, high, high_q;
  ob4_sky130_bank #(.WORDS(320), .WIDTH(16)) mask_ram (
    .clk, .re(split), .ra(split_q), .rd(masks_q),
    .we(split_valid_q[0]), .wa(split_addr_q), .wd({high, active ^ high}), .mask('1)
  );
""")
        replace("      masks_q <= masks[split_q];", "      split_addr_q <=", "")
        replace("      masks[split_addr_q] <=", "      high_q <=", "")
    return source


def macro(width, depth, simulation):
    aw = (depth - 1).bit_length()
    header = f"""module sky130_sram_1rw1r_{width}x{depth}_8 (
  input clk0, csb0, web0, input [{width//8-1}:0] wmask0,
  input [{aw-1}:0] addr0, input [{width-1}:0] din0, output [{width-1}:0] dout0,
  input clk1, csb1, input [{aw-1}:0] addr1, output [{width-1}:0] dout1
);
"""
    if not simulation:
        return "(* blackbox *) " + header + "endmodule\n"
    return header + f"""  // Cycle abstraction restricted to this binding. See the timed model check.
  logic [{width-1}:0] mem [0:{depth-1}];
  logic [{width-1}:0] read_q;
  always_ff @(posedge clk0) begin
    assert (!web0);
    if (!csb0) begin
      for (int i = 0; i < {width//8}; i++)
        if (wmask0[i]) mem[addr0][8*i+:8] <= din0[8*i+:8];
    end
  end
  always_ff @(posedge clk1) begin
    if (!csb1) read_q <= mem[addr1];
    else read_q <= 'x;
  end
  assign dout0 = 'x;
  assign dout1 = read_q;
endmodule
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--packed", action="store_true",
                        help="Share K rows and candidate half-words within each folded engine")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "bank.sv").write_bytes((HERE / "bank.sv").read_bytes())
    files = [str(out / "bank.sv")]
    if args.packed:
        (out / "packed.sv").write_bytes((HERE / "packed.sv").read_bytes())
        files.append(str(out / "packed.sv"))
    seen = set()
    for entry in FILES.read_text().splitlines():
        path = Path(entry)
        if path.stem in SOURCES:
            if path.stem in seen:
                raise ValueError(f"Duplicate binding for {path}")
            seen.add(path.stem)
            (out / path.name).write_text(overlay(path, args.packed))
            entry = str(out / path.name)
        files.append(entry)
    if seen != set(SOURCES):
        raise ValueError(f"Missing modules: {set(SOURCES) - seen}")
    (out / "files.f").write_text("\n".join(files) + "\n")
    # Passive E12 list probe reads words 448 through 511 of each SMEM
    # bank, all in physical depth slice 1. Observe the actual macro model.
    bench = Path("experiments/level3-rtl/e12-kernel-performance/folded/tb_folded.sv")
    if bench.exists():
        source = bench.read_text()
        probes = {"5'd28": "4'd12", "3'd7": "2'd3"}
        for logical, physical in probes.items():
            probe = ".bank[b].mem[{" + logical + ",list_line_i}]"
            if source.count(probe) == 1:
                bound = (".bank[b].ram.g_row[1].g_col[0].g_64.sram.mem[{"
                         + physical + ",list_line_i}][31:0]")
                (out / bench.name).write_text(source.replace(probe, bound))
                break
        else:
            raise ValueError(f"Review the E12 SMEM probe in {bench}")
    for filename, sim in (("macros.v", False), ("sram_model.sv", True)):
        (out / filename).write_text("\n".join(macro(w, d, sim) for w, d in MACROS))


if __name__ == "__main__":
    main()
