// AXI4-Lite launch, instruction preload, error drain and restart without reset.
module tb_u250 #(parameter bit ENABLE_IDX = 1'b0, parameter bit ENABLE_FOLD = 1'b0);
  localparam logic [63:0] Code = 64'h5_4000_0000;
  logic clk = 1'b0;
  logic rst_n;
  always #5 clk = !clk;
  logic           s_axi_control_awvalid;
  logic           s_axi_control_awready;
  logic [11:0]    s_axi_control_awaddr;
  logic           s_axi_control_wvalid;
  logic           s_axi_control_wready;
  logic [31:0]    s_axi_control_wdata;
  logic [3:0]     s_axi_control_wstrb;
  logic           s_axi_control_bvalid;
  logic           s_axi_control_bready;
  logic [1:0]     s_axi_control_bresp;
  logic           s_axi_control_arvalid;
  logic           s_axi_control_arready;
  logic [11:0]    s_axi_control_araddr;
  logic           s_axi_control_rvalid;
  logic           s_axi_control_rready;
  logic [31:0]    s_axi_control_rdata;
  logic [1:0]     s_axi_control_rresp;
  logic           m_axi_arvalid;
  logic           m_axi_arready;
  logic [3:0]     m_axi_arid;
  logic [63:0]    m_axi_araddr;
  logic [7:0]     m_axi_arlen;
  logic [2:0]     m_axi_arsize;
  logic [1:0]     m_axi_arburst;
  logic           m_axi_rvalid;
  logic           m_axi_rready;
  logic [3:0]     m_axi_rid;
  logic [511:0]   m_axi_rdata;
  logic [1:0]     m_axi_rresp;
  logic           m_axi_rlast;
  logic           m_axi_awvalid;
  logic           m_axi_awready;
  logic [3:0]     m_axi_awid;
  logic [63:0]    m_axi_awaddr;
  logic [7:0]     m_axi_awlen;
  logic [2:0]     m_axi_awsize;
  logic [1:0]     m_axi_awburst;
  logic           m_axi_wvalid;
  logic           m_axi_wready;
  logic [511:0]   m_axi_wdata;
  logic [63:0]    m_axi_wstrb;
  logic           m_axi_wlast;
  logic           m_axi_bvalid;
  logic           m_axi_bready;
  logic [3:0]     m_axi_bid;
  logic [1:0]     m_axi_bresp;

  openbpu4_xrt #(.ENABLE_IDX(ENABLE_IDX), .ENABLE_FOLD(ENABLE_FOLD)) dut (
    .ap_clk(clk),
    .ap_rst_n(rst_n),
    .m_axi_gmem_arvalid(m_axi_arvalid),
    .m_axi_gmem_arready(m_axi_arready),
    .m_axi_gmem_arid(m_axi_arid),
    .m_axi_gmem_araddr(m_axi_araddr),
    .m_axi_gmem_arlen(m_axi_arlen),
    .m_axi_gmem_arsize(m_axi_arsize),
    .m_axi_gmem_arburst(m_axi_arburst),
    .m_axi_gmem_rvalid(m_axi_rvalid),
    .m_axi_gmem_rready(m_axi_rready),
    .m_axi_gmem_rid(m_axi_rid),
    .m_axi_gmem_rdata(m_axi_rdata),
    .m_axi_gmem_rresp(m_axi_rresp),
    .m_axi_gmem_rlast(m_axi_rlast),
    .m_axi_gmem_awvalid(m_axi_awvalid),
    .m_axi_gmem_awready(m_axi_awready),
    .m_axi_gmem_awid(m_axi_awid),
    .m_axi_gmem_awaddr(m_axi_awaddr),
    .m_axi_gmem_awlen(m_axi_awlen),
    .m_axi_gmem_awsize(m_axi_awsize),
    .m_axi_gmem_awburst(m_axi_awburst),
    .m_axi_gmem_wvalid(m_axi_wvalid),
    .m_axi_gmem_wready(m_axi_wready),
    .m_axi_gmem_wdata(m_axi_wdata),
    .m_axi_gmem_wstrb(m_axi_wstrb),
    .m_axi_gmem_wlast(m_axi_wlast),
    .m_axi_gmem_bvalid(m_axi_bvalid),
    .m_axi_gmem_bready(m_axi_bready),
    .m_axi_gmem_bid(m_axi_bid),
    .m_axi_gmem_bresp(m_axi_bresp),
    .*
  );

  task automatic tick;
    @(negedge clk);
  endtask

  // Alternate address-first and data-first writes. Hold off B after both
  // handshakes, including when a command is rejected while already running.
  task automatic csr_write(input logic [11:0] addr, input logic [31:0] value,
                           input logic [1:0] resp = 2'b00, input logic [3:0] mask = 4'hf);
    s_axi_control_awaddr = addr;
    s_axi_control_wdata = value;
    s_axi_control_wstrb = mask;
    for (int half = 0; half < 2; half++) begin
      s_axi_control_awvalid = addr[2] == half[0];
      s_axi_control_wvalid = !s_axi_control_awvalid;
      #1;
      if (!(s_axi_control_awvalid ? s_axi_control_awready : s_axi_control_wready))
        $fatal(1, "Unready CSR write at %h", addr);
      tick();
    end
    s_axi_control_awvalid = 1'b0;
    s_axi_control_wvalid = 1'b0;
    repeat (2) begin
      tick();
      if (!s_axi_control_bvalid || s_axi_control_bresp != resp)
        $fatal(1, "Unexpected B at %h: got %d, expected %d", addr, s_axi_control_bresp, resp);
    end
    s_axi_control_bready = 1'b1;
    tick();
    s_axi_control_bready = 1'b0;
  endtask

  task automatic csr_send_aw(input logic [11:0] addr);
    s_axi_control_awaddr = addr;
    s_axi_control_awvalid = 1'b1;
    #1;
    if (!s_axi_control_awready) $fatal(1, "Unready split CSR AW at %h", addr);
    tick();
    s_axi_control_awvalid = 1'b0;
  endtask

  task automatic csr_send_w(input logic [31:0] value, input logic [3:0] mask = 4'hf);
    s_axi_control_wdata = value;
    s_axi_control_wstrb = mask;
    s_axi_control_wvalid = 1'b1;
    #1;
    if (!s_axi_control_wready) $fatal(1, "Unready split CSR W");
    tick();
    s_axi_control_wvalid = 1'b0;
  endtask

  task automatic csr_expect_b(input logic [1:0] resp);
    repeat (2) begin
      tick();
      if (!s_axi_control_bvalid || s_axi_control_bresp != resp)
        $fatal(1, "Unexpected split B: got %d, expected %d", s_axi_control_bresp, resp);
    end
    s_axi_control_bready = 1'b1;
    tick();
    s_axi_control_bready = 1'b0;
  endtask

  task automatic csr_read(input logic [11:0] addr, output logic [31:0] result,
                          input logic [1:0] resp = 0);
    s_axi_control_araddr = addr;
    s_axi_control_arvalid = 1'b1;
    if (!s_axi_control_arready) $fatal(1, "Unready CSR read at %h", addr);
    tick();
    s_axi_control_arvalid = 1'b0;
    result = s_axi_control_rdata;
    tick();
    if (!s_axi_control_rvalid || s_axi_control_rresp != resp || s_axi_control_rdata != result)
      $fatal(1, "Stalled CSR read changed at %h", addr);
    s_axi_control_rready = 1'b1;
    tick();
    s_axi_control_rready = 1'b0;
  endtask

  // Keep ARVALID high across three reads. The first two sample the same
  // register on opposite sides of a write while the first response stalls.
  task automatic csr_read_sequence;
    s_axi_control_araddr = 12'h030;
    s_axi_control_arvalid = 1'b1;
    if (!s_axi_control_arready) $fatal(1, "First CSR read blocked");
    tick();
    if (!s_axi_control_rvalid || s_axi_control_rdata != 0 || s_axi_control_rresp != 0 ||
        s_axi_control_arready) $fatal(1, "Missing first CSR response");
    csr_write(12'h030, 32'd64);
    if (!s_axi_control_rvalid || s_axi_control_rdata != 0 || s_axi_control_rresp != 0 ||
        s_axi_control_arready) $fatal(1, "Write changed the stalled CSR response");
    s_axi_control_rready = 1'b1;
    #1;
    if (s_axi_control_arready) $fatal(1, "RREADY raised ARREADY before the clock edge");
    tick();
    if (s_axi_control_rvalid || !s_axi_control_arready) $fatal(1, "Read slot did not reopen");
    tick();
    if (!s_axi_control_rvalid || s_axi_control_rdata != 32'd64 || s_axi_control_rresp != 0 ||
        s_axi_control_arready) $fatal(1, "Second CSR read missed the write");
    s_axi_control_araddr = 12'hffc;
    tick();
    if (s_axi_control_rvalid || !s_axi_control_arready) $fatal(1, "Third CSR read blocked");
    tick();
    s_axi_control_arvalid = 1'b0;
    if (!s_axi_control_rvalid || s_axi_control_rresp != 2'b10 || s_axi_control_arready)
      $fatal(1, "Missing SLVERR for unmapped CSR");
    tick();
    s_axi_control_rready = 1'b0;
    if (s_axi_control_rvalid || !s_axi_control_arready) $fatal(1, "Extra CSR response");
  endtask

  task automatic preload(input int line, input logic error, input logic spin);
    while (!m_axi_arvalid) tick();
    repeat (2) begin
      if (!m_axi_arvalid || m_axi_araddr != Code + 64'(line)*64 || m_axi_arlen != 0 ||
          m_axi_arid != 0 || m_axi_arsize != 6 || m_axi_arburst != 1)
        $fatal(1, "Bad or unstable preload AR at line %0d", line);
      tick();
    end
    m_axi_arready = 1'b1;
    tick();
    m_axi_arready = 1'b0;
    // JAL x0,+0x4000 reaches the completion PC. JAL x0,0 times out.
    m_axi_rdata = {8{64'h0000006f_0000006f}};
    if (line == 0 && !spin) m_axi_rdata[31:0] = 32'h0000406f;
    m_axi_rvalid = 1'b1;
    m_axi_rresp = error ? 2'b10 : 2'b00;
    if (!m_axi_rready) $fatal(1, "Missing preload RREADY");
    tick();
    m_axi_rvalid = 1'b0;
    m_axi_rresp = '0;
    if (!error) begin
      for (int w = 0; w < 8; w++) begin
        if (m_axi_arvalid || !dut.kernel.cluster.iram_preload_we_i ||
            dut.kernel.cluster.iram_preload_addr_i != {line[8:0], w[2:0]} ||
            dut.kernel.cluster.iram_preload_wdata_i != m_axi_rdata[64*w +: 64] ||
            dut.kernel.cluster.core_run_en_i) $fatal(1, "Bad I-RAM write at %0d:%0d", line, w);
        tick();
      end
    end
  endtask

  task automatic result(input logic [3:0] error, input logic [63:0] addr);
    logic [31:0] value;
    do csr_read(12'h000, value); while (!value[1] || !value[2]);
    csr_read(12'h038, value);
    if (value != 32'(error)) $fatal(1, "Expected fault %0d, got %h", error, value);
    csr_read(12'h040, value);
    if (value != addr[31:0]) $fatal(1, "Wrong low fault address");
    csr_read(12'h044, value);
    if (value != addr[63:32]) $fatal(1, "Wrong high fault address");
    csr_read(12'h03c, value);
    if ((value & 32'h0003_0300) != 32'h0003_0300) $fatal(1, "Done before drain");
    if (error == 0) begin
      if (value[1:0] != 2'b11) $fatal(1, "Lost final core status");
      csr_read(12'h064, value);
      if (value != {ENABLE_IDX, ENABLE_FOLD, 30'h1f1f}) $fatal(1, "Lost engine idle bits");
    end
  endtask

  // Inject simultaneous fault indications at the cluster arbiter. The
  // real numeric detector is exercised separately by the RV64 job suite.
  task automatic check_priority(input logic same_hart);
    logic [31:0] value;
    csr_write(12'h000, 1);
    csr_read(12'h068, value);
    if (value != 0) $fatal(1, "Launch retained an old IDX cookie");
    for (int n = 0; n < 512; n++) preload(n, 0, 1);
    force dut.kernel.cluster.idx_error = 2'b01;
    force dut.kernel.cluster.idx_detail = {57'd0, 32'hfeca_1234, 16'h1a2b, 6'd59, 3'd2};
    force dut.kernel.cluster.errors = same_hart ? 8'h04 : 8'h40;
    force dut.kernel.cluster.bad_addr = {64'd0, 64'h8000_0030};
    force dut.kernel.cluster.l2_axi_err_valid_o = 1'b1;
    tick();
    release dut.kernel.cluster.idx_error;
    release dut.kernel.cluster.idx_detail;
    release dut.kernel.cluster.errors;
    release dut.kernel.cluster.bad_addr;
    release dut.kernel.cluster.l2_axi_err_valid_o;
    result(same_hart ? 4'd4 : 4'd8, same_hart ? 64'h8000_0030 : 64'h0800_ff80);
    csr_read(12'h068, value);
    if (value != (same_hart ? 32'd0 : 32'hfeca_1234)) $fatal(1, "Winning cookie");
    csr_read(12'h06c, value);
    if (value != (same_hart ? 32'd0 : {7'd0, 16'h1a2b, 6'd59, 3'd2}))
      $fatal(1, "Winning fault location");
  endtask

  always_ff @(posedge clk) begin
    if (rst_n && (m_axi_awvalid || m_axi_wvalid)) $fatal(1, "Unexpected DDR write");
  end
  initial begin
    #700000;
    $fatal(1, "U250 test timed out");
  end
  initial begin
    logic [31:0] value;
    rst_n = 1'b0;
    s_axi_control_awvalid = 1'b0;
    s_axi_control_wvalid = 1'b0;
    s_axi_control_bready = 1'b0;
    s_axi_control_arvalid = 1'b0;
    s_axi_control_rready = 1'b0;
    m_axi_arready = 1'b0;
    m_axi_rvalid = 1'b0;
    m_axi_rresp = '0;
    m_axi_rid = '0;
    m_axi_rlast = 1'b1;
    m_axi_awready = 1'b1;
    m_axi_wready = 1'b1;
    m_axi_bvalid = 1'b0;
    m_axi_bresp = '0;
    m_axi_bid = '0;
    repeat (3) tick();
    rst_n = 1'b1;
    tick();
    if (ENABLE_FOLD) begin
      csr_read(12'h02c, value);
      if (value != '0) $fatal(1, "Expected disabled scan at reset");
      // Strobes must merge before range validation. Keep the previous
      // value on error, even for a write to a reserved upper byte.
      csr_write(12'h02c, 32'hffff_04ff, 0, 4'b0010);
      csr_write(12'h02c, 32'd1, 2'b10, 4'b0001);
      csr_write(12'h02c, 32'h0100_0000, 2'b10, 4'b1000);
      csr_read(12'h02c, value);
      if (value != 32'd1024) $fatal(1, "Incorrect byte merge or rejected row count");
      csr_write(12'h02c, 32'd0, 0, 4'b0010);
    end else begin
      // Both native and revision 1 reserve the folded row-count address.
      csr_write(12'h02c, 32'd4, 2'b10);
      csr_read(12'h02c, value, 2'b10);
      if (value != '0) $fatal(1, "Unexpected row count in disabled build");
    end
    csr_write(12'h000, 1, 2'b10); // Zero DDR aperture.
    csr_write(12'h020, 32'h0100_0000);
    csr_write(12'h010, 32'hffff_ffc0);
    csr_write(12'h014, 32'hffff_ffff);
    csr_write(12'h000, 1, 2'b10); // Code end overflows.
    csr_write(12'h010, Code[31:0]);
    csr_write(12'h014, Code[63:32]);
    csr_write(12'h018, 32'h81);
    csr_write(12'h000, 1, 2'b10); // Data not aligned.
    csr_write(12'h018, 32'h80, 0, 4'b0001);
    csr_read_sequence();
    // Sweep both complete banks, including the last high words and holes.
    for (int i = 0; i <= 12'h868; i += 4) begin
      if (i == 'h68 || i == 'h6c || i >= 'h400) begin
        logic mapped;
        mapped = ((ENABLE_IDX || ENABLE_FOLD) && (i < 'h400 || (i >= 'h800 && i <= 'h864))) ||
                 (ENABLE_IDX && i >= 'h400 && i < 'h800 && i % 512 < 'h1d0);
        csr_read(12'(i), value, mapped ? 2'b00 : 2'b10);
        if (value != 0) $fatal(1, "Nonzero initial IDX CSR at %h", i);
      end
    end
    csr_read(12'h401, value, 2'b10);
    csr_write(12'h400, 1, 2'b10);
    csr_write(12'h068, 1, 2'b10);
    if (m_axi_arvalid) $fatal(1, "Rejected launch started preload");

    csr_write(12'h000, 1);
    csr_write(12'h000, 1, 2'b10);
    csr_write(12'h014, 0, 2'b10);
    csr_read(12'h014, value);
    if (value != Code[63:32]) $fatal(1, "Busy write changed the code address");
    preload(0, 0, 0);
    preload(1, 1, 0);
    result(5, Code + 64);
    if (m_axi_arvalid) $fatal(1, "Failed preload issued another AR");

    for (int run = 0; run < 2; run++) begin
      csr_write(12'h000, 1);
      csr_read(12'h000, value);
      if (value[3:1] != 0) $fatal(1, "Stale completion on restart");
      for (int n = 0; n < 512; n++) preload(n, 0, !run[0]);
      // The final busy edge can accept AW and W just as EXECUTE exits.
      while (!dut.kernel.done) tick();
      s_axi_control_awaddr = '0;
      s_axi_control_wdata = 1;
      s_axi_control_wstrb = '1;
      s_axi_control_awvalid = 1'b1;
      s_axi_control_wvalid = 1'b1;
      tick();
      s_axi_control_awvalid = 1'b0;
      s_axi_control_wvalid = 1'b0;
      tick();
      if (!s_axi_control_bvalid || s_axi_control_bresp != 2'b10 || m_axi_arvalid)
        $fatal(1, "Busy restart accepted on entry to IDLE");
      s_axi_control_bready = 1'b1;
      tick();
      s_axi_control_bready = 1'b0;
      result(run[0] ? 4'd0 : 4'd7, '0);
      csr_read(12'h048, value);
      if (value == 0 || (!run[0] && value < 64)) $fatal(1, "Invalid execution count");
    end

    // Split busy-to-idle AW+W must reject with SLVERR without mutating CSRs or launching.
    csr_write(12'h000, 1);
    preload(0, 0, 0);
    while (!m_axi_arvalid) tick();
    if (dut.kernel.idle) $fatal(1, "Expected busy wrapper during preload");
    csr_send_aw(12'h014);
    preload(1, 1, 0);
    result(5, Code + 64);
    if (!dut.kernel.idle || s_axi_control_bvalid || m_axi_arvalid)
      $fatal(1, "Split AW completed early before W");
    csr_send_w(32'hdead_beef);
    csr_expect_b(2'b10);
    csr_read(12'h014, value);
    if (value != Code[63:32] || m_axi_arvalid)
      $fatal(1, "Split busy-to-idle write altered code address or launched");

    csr_write(12'h000, 1);
    for (int n = 0; n < 512; n++) preload(n, 0, 0);
    if (dut.kernel.idle) $fatal(1, "Expected busy wrapper in EXECUTE");
    csr_send_aw(12'h000);
    result(0, '0);
    if (!dut.kernel.idle || s_axi_control_bvalid || m_axi_arvalid)
      $fatal(1, "Split start AW completed early before W");
    csr_send_w(32'd1);
    csr_expect_b(2'b10);
    csr_read(12'h000, value);
    if (value[3:1] != 3'b111 || m_axi_arvalid)
      $fatal(1, "Split busy-to-idle start launched unintentionally");

    csr_write(12'h000, 1);
    preload(0, 0, 0);
    while (!m_axi_arvalid) tick();
    if (dut.kernel.idle) $fatal(1, "Expected busy wrapper for split W");
    csr_send_w(32'd1);
    preload(1, 1, 0);
    result(5, Code + 64);
    if (!dut.kernel.idle || s_axi_control_bvalid || m_axi_arvalid)
      $fatal(1, "Split W completed early before AW");
    csr_send_aw(12'h000);
    csr_expect_b(2'b10);
    csr_read(12'h000, value);
    if (value[3:1] != 3'b111 || m_axi_arvalid)
      $fatal(1, "Split busy-to-idle W-then-AW launched unintentionally");
    csr_write(12'h014, Code[63:32]);
    if (ENABLE_FOLD) begin
      csr_write(12'h000, 1);
      preload(0, 0, 0);
      csr_send_w(32'd3);
      preload(1, 1, 0);
      result(5, Code + 64);
      csr_send_aw(12'h02c);
      csr_expect_b(2'b10);
      csr_read(12'h02c, value);
      if (value != 0) $fatal(1, "Split write modified scan rows across busy-to-idle");
    end
    if (ENABLE_IDX || ENABLE_FOLD) begin
      check_priority(1'b0);
      check_priority(1'b1);
    end
    if (ENABLE_IDX) begin
      // Realistic replays do not reach 2^32 events. Exercise each high
      // word decoder with distinct values at the ends of the banks.
      force dut.kernel.idx_totals = {64'h12345678_9abcdef0, 3008'd0};
      force dut.kernel.idx_snapshots = {4288'd0, 64'hfedcba98_76543210};
      force dut.kernel.l2_idx_perf = {768'd0, 64'h5a5a5a5a_a5a5a5a5};
      csr_read(12'h600, value);
      if (value != 32'h9abcdef0) $fatal(1, "Run low");
      csr_read(12'h604, value);
      if (value != 32'h12345678) $fatal(1, "Run high");
      csr_read(12'h5cc, value);
      if (value != 32'hfedcba98) $fatal(1, "Snapshot high");
      csr_read(12'h864, value);
      if (value != 32'h5a5a5a5a) $fatal(1, "L2 high");
      release dut.kernel.idx_totals;
      release dut.kernel.idx_snapshots;
      release dut.kernel.l2_idx_perf;
    end
    $display("PASS tb_u250");
    $finish;
  end
endmodule
