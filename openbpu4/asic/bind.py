"""Exchange payload arrays for the reviewed synchronous ASIC interfaces."""
from hashlib import sha256

# Fingerprint the actual fragments removed by the binding. Unrelated logic
# and surrounding comments may evolve without silently changing RAM behavior.
SOURCES = {
    "blackwell_banked_sram": "a8526090c45ce9c6fbab4b2fcfa108d6e3b258603194fcbabcd03baa74d59f61",
    "openbpu4_iram": "8bb271da4bd873aac5c936af4fa2d0cd6fde65300a4f010447c49b5ec8e4fb45",
    "openbpu4_l1d_cache": "d8a0c51327805b8575825e84e25439817a96d86ab692106656736857657e7507",
    "openbpu4_l2_cache": "23900fab267f84ad670a31e325be62fa927e6cff498389b357dfbec0f59569af",
    "openbpu4_fold_fetch": "da1f6aef31437995d23f1649d428d2e0d55b7906b00c2b3985cb39ba293c58ea",
    "openbpu4_fold_score": "6e8fa27fba803abd3a1cd3377951f62df78968841857f2f7b1ca794ade5c9f12",
    "openbpu4_cim_d32": "6abfa5b155c33c2d05892eed843d3d72784e51961ee2ac5f11b0e2c6baa22a9b",
    "openbpu4_cim_topk_bank": "9e2d623356a0caa123db4de2c43de31a176cbc9e1bd0b05b248ced460976171f",
    "openbpu4_fold_select": "e6153b0ae0b3d43612d396fcdc459e4a143355de42f8248f932166f58a8cfe64",
}


def overlay(path):
    """Exchange only the array and the original read register."""
    name = path.stem
    signature = sha256()
    source = path.read_text()

    def replace(start, end, new):
        nonlocal source
        if source.count(start) != 1:
            raise ValueError(f"Ambiguous SRAM binding site {start!r} in {name}")
        left = source.index(start)
        right = source.index(end, left + len(start))
        signature.update(source[left:right].encode() + b"\0")
        source = source[:left] + new + source[right:]

    if name == "blackwell_banked_sram":
        replace("    logic [WORD_W-1:0] mem", "`ifndef SYNTHESIS", """    ob4_logical_bank #(.WORDS(DEPTH), .WIDTH(WORD_W)) ram (
      .clk, .re(read_enable[b]), .ra(read_addr[b]), .rd(read_q[b]),
      .we(write_enable[b]), .wa(write_addr[b]), .wd(write_data[b]), .mask(write_byte_mask[b])
    );
""")
    elif name == "openbpu4_iram":
        replace("  logic [63:0] mem", "  assign instr_o", """  logic [63:0] fetch_q;
  logic upper_q;
  ob4_logical_bank #(.WORDS(4096), .WIDTH(64)) ram (
    .clk, .re(!we_i), .ra(fetch_i[12:1]), .rd(fetch_q),
    .we(we_i), .wa(addr_i), .wd(wdata_i), .mask('1)
  );
  always_ff @(posedge clk) upper_q <= fetch_i[0];
""")
    elif name in ("openbpu4_l1d_cache", "openbpu4_l2_cache"):
        words = "64" if name == "openbpu4_l1d_cache" else "Sets"
        replace('    (* ram_style = "block" *) logic [511:0] data_mem', "\n", "")
        replace("    always_ff @(posedge clk) begin\n      if (data_re)", "  end\n\n", f"""    ob4_logical_bank #(.WORDS({words}), .WIDTH(512)) ram (
      .clk, .re(data_re), .ra(data_addr), .rd(data_rdata_q),
      .we(data_we), .wa(data_addr), .wd(data_wdata), .mask(data_wstrb)
    );
""")
    elif name == "openbpu4_fold_fetch":
        replace("    logic [511:0] lines", "    always_ff @(posedge clk) begin\n      if (!rst_n", """    wire wr = k_commit && fill_q[0] == s;
    ob4_logical_bank #(.WORDS(17), .WIDTH(512)) ram (
      .clk, .re(!wr && key_rd_i && slot_i == s), .ra(key_line_i), .rd(read_q[s]),
      .we(wr), .wa(line_q), .wd(rsp_i.data), .mask('1)
    );
""")
    elif name == "openbpu4_fold_score":
        replace("  logic [63:0] metadata", "  logic [31:0] ks_q", """  logic [63:0] meta_q;
  wire meta_wr = scale_wr_i || weight_wr_i;
  ob4_logical_bank #(.WORDS(128), .WIDTH(64)) meta_ram (
    .clk, .re(!meta_wr && live_o), .ra(issue_addr), .rd(meta_q),
    .we(meta_wr), .wa(q_addr_i), .wd({2{q_data_i[31:0]}}),
    .mask(scale_wr_i ? 8'h0f : 8'hf0)
  );
""")
        replace("    if (scale_wr_i) metadata", "      ks_q <=", """    if (!meta_wr && live_o) begin
""")
    elif name == "openbpu4_cim_d32":
        replace("  logic [127:0] rows", "  wire signed [8:0] term", """  logic [127:0] resident_q, key_q;
  ob4_logical_bank #(.WORDS(128), .WIDTH(128)) query_ram (
    .clk, .re(!write_i && read_i), .ra(addr_i), .rd(resident_q),
    .we(write_i), .wa(addr_i), .wd(data_i), .mask('1)
  );
""")
        # Keep the independent key load and both quad stages on their original edges.
        replace("    // E. Retain the full Q", "    if (load_key_i) key_q <=", "")
    elif name == "openbpu4_cim_topk_bank":
        # Keep the local rank and mask logic on the registered read output.
        replace('  (* ram_style = "block" *) logic [50:0] records', "\n\n", """  ob4_logical_bank #(.WORDS(640), .WIDTH(51)) ram (
    .clk, .re(!write_i && read_i), .ra(addr_i), .rd(data_o),
    .we(write_i), .wa(addr_i), .wd(data_i), .mask('1)
  );""")
    elif name == "openbpu4_fold_select":
        replace("  logic [15:0] masks [320];", "  for (genvar lane", """  logic [15:0] masks_q;
  logic [7:0] high, low, high_q;
  ob4_logical_bank #(.WORDS(320), .WIDTH(16)) mask_ram (
    .clk, .re(split), .ra(split_q), .rd(masks_q),
    .we(split_valid_q[0]), .wa(split_addr_q), .wd({high, low}), .mask('1)
  );
""")
        replace("      masks_q <= masks[split_q];", "      split_addr_q <=", "")
        replace("      masks[split_addr_q] <=", "      high_q <=", "")
    if signature.hexdigest() != SOURCES[name]:
        raise ValueError(f"Changed {name} SRAM contract: review {signature.hexdigest()}")
    if name == "openbpu4_l2_cache":
        start = '  (* ram_style = "block" *) logic [3:0][57:SetW] tag_mem'
        end = "  for (genvar w = 0; w < 4; w++) begin : gen_way"
        left = source.index(start)
        right = source.index(end, left)
        if sha256(source[left:right].encode()).hexdigest() != "8f23fdded2e5b8df2370906fc426d3b01c42512a7b749f39961e55abc90f57f4":
            raise ValueError("Changed synchronous Tag contract")
        source = source[:left] + """  ob4_logical_bank #(.WORDS(Sets), .WIDTH(196)) tags (
    .clk, .re(tag_re), .we(tag_we_any), .ra(tag_addr), .wa(tag_addr),
    .wd(tag_wdata), .mask(tag_mask), .rd(tag_data_q)
  );

""" + source[right:]
    return source
