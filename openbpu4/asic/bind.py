"""Exchange payload arrays for the reviewed synchronous ASIC interfaces."""
from hashlib import sha256

# Fingerprint the actual fragments removed by the binding. Unrelated logic
# and surrounding comments may evolve without silently changing RAM behavior.
SOURCES = {
    "blackwell_banked_sram": "a8526090c45ce9c6fbab4b2fcfa108d6e3b258603194fcbabcd03baa74d59f61",
    "openbpu4_iram": "8bb271da4bd873aac5c936af4fa2d0cd6fde65300a4f010447c49b5ec8e4fb45",
    "openbpu4_l1d_cache": "d8a0c51327805b8575825e84e25439817a96d86ab692106656736857657e7507",
    "openbpu4_l2_cache": "23900fab267f84ad670a31e325be62fa927e6cff498389b357dfbec0f59569af",
    "openbpu4_stream_fetch": "b037e03d7fe02cd3c2113a0979f0dc0c99b6f2e8f560c9d21aeecd62c794103a",
    "openbpu4_fold_score": "3708b9d63e98d1ea6b5bcf732b54b7e206c44746f5169576ffed55b13758adf8",
    "openbpu4_cim_d32": "6abfa5b155c33c2d05892eed843d3d72784e51961ee2ac5f11b0e2c6baa22a9b",
    "openbpu4_heap": "ae9c9db294e9e8354f39626f6e5da4dbeeec726488b0278f4feda36a304c2553",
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
    elif name == "openbpu4_stream_fetch":
        replace("    logic [511:0] lines", "    always_ff @(posedge clk) begin\n      if (!rst_n", """    wire wr = k_commit && k_slot == s;
    ob4_logical_bank #(.WORDS(17), .WIDTH(512)) ram (
      .clk, .re(!wr && key_rd_i && group_i[0] == s), .ra(key_line_i), .rd(read_q[s]),
      .we(wr), .wa(k_line), .wd(rsp_i.data), .mask('1)
    );
""")
    elif name == "openbpu4_fold_score":
        replace("  logic [63:0] metadata", "  logic [31:0] ks_q", """  logic [63:0] meta_q;
  wire meta_wr = scale_wr_i || weight_wr_i;
  ob4_logical_bank #(.WORDS(128), .WIDTH(64)) meta_ram (
    .clk, .re(!meta_wr && meta_rd), .ra(issue_addr), .rd(meta_q),
    .we(meta_wr), .wa(q_addr_i), .wd({2{q_data_i[31:0]}}),
    .mask(scale_wr_i ? 8'h0f : 8'hf0)
  );
""")
        replace("    if (scale_wr_i) metadata", "    if (live_o) ks_q", "")
    elif name == "openbpu4_cim_d32":
        replace("  logic [127:0] rows", "  wire signed [8:0] term", """  logic [127:0] resident_q, key_q;
  ob4_logical_bank #(.WORDS(128), .WIDTH(128)) query_ram (
    .clk, .re(!write_i && read_i), .ra(addr_i), .rd(resident_q),
    .we(write_i), .wa(addr_i), .wd(data_i), .mask('1)
  );
""")
        # Keep the independent key load and both quad stages on their original edges.
        replace("    // E. Retain the full Q", "    if (load_key_i) key_q <=", "")
    elif name == "openbpu4_heap":
        # Replicate the data input. Each write enable controls exactly one sibling.
        replace("    logic [103:0] mem [1024];", "  end\n\n`ifndef SYNTHESIS", """    ob4_logical_bank #(.WORDS(1024), .WIDTH(104)) ram (
      .clk, .re(read), .ra(addr), .rd(data_o[b]),
      .we(|write), .wa(addr), .wd({2{data}}), .mask(write)
    );
""")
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
