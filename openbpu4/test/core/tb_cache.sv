// Directed edge checks for the private cache and the shared DDR bridge.
module tb_cache #(parameter bit ENABLE_FOLD = 1'b0);
  import openbpu4_pkg::*;
  localparam logic [57:0] Base = DdrBase[63:6];
  localparam logic [63:0] Device = 64'h2_1000_0000;
  logic clk = 1'b0;
  always #5 clk = !clk;
  logic rst_n, launch_clear_i, abort_i;
  logic [63:0] data_buffer_i;
  logic lsu_gmem_req_valid, lsu_gmem_req_ready, lsu_gmem_rsp_valid, lsu_gmem_rsp_ready;
  lsu_gmem_req_t lsu_gmem_req;
  lsu_gmem_rsp_t lsu_gmem_rsp;
  logic l2_rd_req_valid, l2_rd_req_ready, l2_rd_rsp_valid, l2_rd_rsp_ready;
  l1d_l2_rd_req_t l2_rd_req;
  l1d_l2_rd_rsp_t l2_rd_rsp;
  logic l2_wr_req_valid, l2_wr_req_ready, l2_core_wr_drained_i;
  l1d_l2_wr_req_t l2_wr_req;
  logic fence_req_valid, fence_req_ready, fence_done_o, l1d_drained_o;
  openbpu4_l1d_cache l1 (.*);

  logic [1:0] tma_rd_req_valid, tma_rd_req_ready, tma_rd_rsp_valid, tma_rd_rsp_ready;
  tma_l2_rd_req_t [1:0] tma_rd_req;
  tma_l2_rd_rsp_t [1:0] tma_rd_rsp;
  logic [1:0] l1d_rd_req_valid, l1d_rd_req_ready, l1d_rd_rsp_valid, l1d_rd_rsp_ready;
  l1d_l2_rd_req_t [1:0] l1d_rd_req;
  l1d_l2_rd_rsp_t [1:0] l1d_rd_rsp;
  logic [1:0] l1d_wr_req_valid, l1d_wr_req_ready, l2_core_wr_drained_o;
  l1d_l2_wr_req_t [1:0] l1d_wr_req;
  logic l2_drained_o, l2_axi_err_valid_o, l2_axi_err_is_wr_o;
  logic [63:0] l2_axi_err_addr_o;
  logic [31:0] l2_hit_cnt_o, l2_miss_cnt_o, l2_tma_hit_cnt_o, l2_l1d_hit_cnt_o;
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
  logic [1:0] idx_rd_req_valid, idx_rd_req_ready, idx_rd_rsp_valid, idx_rd_rsp_ready;
  idx_l2_rd_req_t [1:0] idx_rd_req;
  idx_l2_rd_rsp_t [1:0] idx_rd_rsp;
  logic [831:0] l2_idx_perf_o;
  openbpu4_l2_cache #(.NUM_CORES(2), .L2_BYTES(131072), .ENABLE_FOLD(ENABLE_FOLD)) l2 (
    .fold_wr_valid('0), .fold_wr_ready(), .fold_wr_retire(), .fold_wr_req('0), .*);

  // Only the enabled L2 has these registers. Release the preload before
  // any AXI handshake so that both carries come from the actual counters.
  logic seed_bytes = 0;
  if (ENABLE_FOLD) begin : gen_seed
    initial begin
      @(posedge seed_bytes);
      force l2.gen_perf.rd_bytes_q = 64'hffff_ffc0;
      force l2.gen_perf.wr_bytes_q = 64'hffff_ffc0;
      #1;
      release l2.gen_perf.rd_bytes_q;
      release l2.gen_perf.wr_bytes_q;
    end
  end

  task automatic tick;
    @(negedge clk);
  endtask

  task automatic check(input logic cond, input string msg);
    if (cond !== 1'b1) $fatal(1, "At %0t: %s", $time, msg);
  endtask

  task automatic lsu(input logic store, input logic [63:0] addr, input logic [63:0] value);
    lsu_gmem_req = '0;
    lsu_gmem_req.is_write = store;
    lsu_gmem_req.lane_mask = 8'b1;
    lsu_gmem_req.addr[0] = addr;
    lsu_gmem_req.wdata[0] = value;
    lsu_gmem_req_valid = 1'b1;
    #1;
  endtask

  // Each helper advances only through the external acceptance edge.
  // The owner can retire on the next edge, even if the source is gone.
  task automatic tma(input logic core, input logic [57:0] line, input logic [2:0] tag);
    tma_rd_req_valid[core] = 1'b1;
    tma_rd_req[core] = {line, tag};
    #1;
    check(tma_rd_req_ready[core], "expected TMA admission");
    tick();
    tma_rd_req_valid[core] = 1'b0;
    check(l2.pending_q && !l2.grant.write && l2.grant.line == line &&
          l2.grant.core == core && l2.grant.dest.tag == tag && !l2_drained_o, "TMA slot owner");
  endtask

  task automatic idx(input logic [57:0] line, input logic [2:0] tag);
    idx_rd_req_valid[0] = 1'b1;
    idx_rd_req[0] = {line, tag};
    #1;
    check(idx_rd_req_ready[0], "expected Folded admission");
    tick();
    idx_rd_req_valid[0] = 1'b0;
    check(l2.pending_q && !l2.grant.write && l2.grant.line == line &&
          l2.grant.core == 0 && l2.grant.dest.tag == tag && !l2_drained_o, "Folded slot owner");
  endtask

  task automatic write_line(input logic core, input logic [57:0] line, input logic [7:0] value);
    l1d_wr_req_valid[core] = 1'b1;
    l1d_wr_req[core] = {line, 504'b0, value, 64'd1};
    #1;
    check(l1d_wr_req_ready[core], "expected L2 write admission");
    tick();
    l1d_wr_req_valid[core] = 1'b0;
    check(l2.pending_q && l2.grant.write && l2.grant.line == line && l2.grant.core == core &&
          !l2_core_wr_drained_o[core] && !l2_drained_o, "write slot owner");
  endtask

  task automatic fresh_run;
    check(l2_drained_o, "launch requires drain");
    abort_i = 1'b0;
    launch_clear_i = 1'b1;
    tick();
    launch_clear_i = 1'b0;
    #1;
    check(l2_drained_o && l2_hit_cnt_o == 0 && l2_miss_cnt_o == 0 &&
          l2_idx_perf_o == '0, "fresh L2");
  endtask

  // Exercise independent row selects with 64 active bytes per access.
  task automatic full_line(input bit store, input logic [57:0] line, input logic [511:0] value);
    lsu_gmem_req.is_write = store;
    lsu_gmem_req.lane_mask = '1;
    lsu_gmem_req.size = '1;
    lsu_gmem_req.wdata = value;
    for (int i = 0; i < 8; ++i) lsu_gmem_req.addr[i] = {line,3'(i),3'd0};
    lsu_gmem_req_valid = 1;
    #1;
  endtask

  task automatic l1_read(input logic [57:0] line, input logic [511:0] value, input bit miss);
    full_line(0,line,0);
    check(lsu_gmem_req_ready, "full-line load");
    tick();
    lsu_gmem_req_valid = 0;
    if (miss) begin
      check(l2_rd_req_valid && l2_rd_req.line_addr == line, "refill line");
      tick();
      l2_rd_rsp = {value,1'b0};
      l2_rd_rsp_valid = 1;
      tick();
      l2_rd_rsp_valid = 0;
    end
    check(!l2_rd_req_valid && lsu_gmem_rsp_valid && lsu_gmem_rsp == {8'hff,value},
          "private array readback");
    tick();
  endtask

  task automatic l1_collision;
    localparam logic [57:0] First = Base + 3, Second = Base + 67, Other = Base + 56;
    localparam logic [511:0] A = {8{64'h1234_5678_9abc_def0}}, B = {8{64'hcafe_1133_5577_99bb}};
    rst_n = 0;
    tick();
    rst_n = 1;
    l1_read(First,A,1);
    l1_read(Second,B,1);
    full_line(0,Other,0);
    check(lsu_gmem_req_ready, "other set load");
    tick();
    lsu_gmem_req_valid = 0;
    check(l2_rd_req_valid && l2_rd_req.line_addr == Other, "other set miss");
    tick();
    l2_rd_rsp = {~B,1'b0};
    l2_rd_rsp_valid = 1;
    full_line(1,Second,~A);
    check(lsu_gmem_req_ready && l1.gen_way[0].way_refill && l1.gen_way[1].way_store &&
          (&l1.gen_way[0].data_wstrb) && (&l1.gen_way[1].data_wstrb), "different-way store plus refill");
    tick();
    lsu_gmem_req_valid = 0;
    l2_rd_rsp_valid = 0;
    check(lsu_gmem_rsp_valid && lsu_gmem_rsp == {8'hff,~B} &&
          l2_wr_req_valid && l2_wr_req == {Second,~A,64'hffff_ffff_ffff_ffff}, "two row transfers");
    tick();
    l1_read(First,A,0);
    l1_read(Second,~A,0);
    l1_read(Other,~B,0);
    // A fresh store cannot leak through a simultaneous fence or local reset.
    fence_req_valid = 1;
    full_line(1,Second,A);
    check(!lsu_gmem_req_ready && !l1.gen_way[1].data_we, "fence denied a fresh store");
    tick();
    fence_req_valid = 0;
    rst_n = 0;
    #1;
    check(!l1.gen_way[1].data_we && !l2_wr_req_valid, "reset suppresses pending store");
    tick();
    rst_n = 1;
    lsu_gmem_req_valid = 0;
    #1;
    check(l1d_drained_o && !l2_wr_req_valid, "no private store after reset");
  endtask

  task automatic return_miss(input logic [57:0] line, input logic [511:0] value);
    tma(0,line,1);
    check(l2.alloc && !m_axi_arvalid, "allocation follows read admission");
    tick();
    check(m_axi_arvalid && m_axi_araddr == Device + ({line,6'd0} - DdrBase), "shared miss");
    m_axi_rid = m_axi_arid;
    tick();
    m_axi_rvalid = 1;
    m_axi_rdata = value;
    tick();
    m_axi_rvalid = 0;
    #1;
    check(l2.install && l2.fill_set == line[8:0], "pending shared installation");
  endtask

  // A RAW dependency delays retirement. Keep the write alive across W then AW.
  task automatic l2_raw;
    localparam logic [57:0] Line = Base + 12;
    localparam logic [511:0] Data = {8{64'h89ab_cdef_4567_0123}};
    fresh_run();
    return_miss(Line,Data);
    tick();
    check(tma_rd_rsp_valid[0] && tma_rd_rsp[0].data == Data, "RAW seed");
    tick();
    m_axi_awready = 0;
    m_axi_wready = 1;
    write_line(1,Line,8'hd1);
    l1d_rd_req[0].line_addr = Line;
    l1d_rd_req_valid[0] = 1;
    #1;
    check(l1d_rd_req_ready[0] && m_axi_awvalid && m_axi_wvalid && m_axi_wstrb == 1 &&
          m_axi_wdata[7:0] == 8'hd1 && l2.gen_way[0].way_wr_hit, "read admission with W");
    m_axi_bid = m_axi_awid;
    tick();
    l1d_rd_req_valid = '0;
    l1d_rd_req = '0;
    #1;
    check(m_axi_awvalid && !m_axi_wvalid && l2.pending_q && l2.hazard && !l2.accept &&
          l1d_rd_rsp_valid == 0 && l2_core_wr_drained_o == 1, "RAW held for AW");
    m_axi_awready = 1;
    tick();
    m_axi_bvalid = 1;
    #1;
    check(l2.pending_q && l2.hazard && !l2.accept && !l1d_rd_rsp_valid[0] &&
          l2_core_wr_drained_o == 1 && !l2_drained_o, "RAW blocked through B edge");
    tick();
    m_axi_bvalid = 0;
    #1;
    check(l2.read_hit && l2_core_wr_drained_o == 3 && !l2_drained_o && !l1d_rd_rsp_valid[0],
          "first legal RAW commit after B");
    tick();
    check(l1d_rd_rsp_valid == 1 && l1d_rd_rsp[0] == {Data[511:8],8'hd1,1'b0} &&
          l2_hit_cnt_o == 1 && l2_miss_cnt_o == 1, "single masked RAW reply");
    tick();
    check(l2_drained_o && !m_axi_arvalid, "RAW drained");
  endtask

  task automatic l2_collision;
    localparam logic [57:0] Old = Base + 9, New = Base + 498;
    localparam logic [511:0] A = {8{64'h9b14_7315_cabc_a751}}, B = {8{64'hdec0_de00_f00d_1234}};
    tma_rd_rsp_ready = '1;
    for (int kill = 0; kill < 2; ++kill) begin
      fresh_run();
      return_miss(Old,A);
      tick();
      check(tma_rd_rsp_valid == 1 && tma_rd_rsp[0].data == A, "seed shared row");
      tick();
      return_miss(New,kill != 0 ? ~B : B);
      l1d_wr_req[1] = {Old,~A,64'hffff_ffff_ffff_ffff};
      l1d_wr_req_valid[1] = 1;
      abort_i = 1'(kill);
      #1;
      // An empty slot can accept during installation. The fill still owns the SRAM.
      check(l1d_wr_req_ready[1] == !abort_i && !l2.accept && !l2.gen_way[0].way_wr_hit &&
            l2.gen_way[0].data_we == !abort_i && l2.gen_way[0].tag_we == !abort_i,
            "fill priority and kill");
      tick();
      if (abort_i) begin
        l1d_wr_req_valid = 0;
        check(l2_drained_o && l2.valid_q[New[8:0]] == 0 && tma_rd_rsp_valid == 0 &&
              !m_axi_awvalid && !m_axi_wvalid, "no installation or admission on abort");
        fresh_run();
        check(!l2.install && !m_axi_awvalid && !m_axi_wvalid, "no stale retry on relaunch");
      end else begin
        l1d_wr_req_valid = 0;
        l1d_wr_req[1] = '0;
        #1;
        check(tma_rd_rsp_valid == 1 && tma_rd_rsp[0].data == B && l2.pending_q &&
              l2.gen_way[0].way_wr_hit && !l2.gen_way[0].tag_we, "held hit wins after installation");
        check(m_axi_awvalid && m_axi_wvalid && m_axi_awaddr == Device + 9*64 &&
              m_axi_wdata == ~A && (&m_axi_wstrb), "whole shared write-through");
        m_axi_bid = m_axi_awid;
        tick();
        m_axi_bvalid = 1;
        tick();
        m_axi_bvalid = 0;
        tma(0,Old,2);
        check(l2.read_hit && !tma_rd_rsp_valid[0], "hit returns after retirement");
        tma(0,New,3);
        check(tma_rd_rsp_valid == 1 && tma_rd_rsp[0] == {3'd2,~A,1'b0}, "updated shared row");
        tick();
        check(tma_rd_rsp_valid == 1 && tma_rd_rsp[0] == {3'd3,B,1'b0}, "filled shared row");
        tick();
        check(l2_hit_cnt_o == 2 && l2_drained_o, "both shared rows hit");
      end
    end
  endtask

  initial begin
    #10000;
    $fatal(1, "cache test timed out");
  end

  initial begin
    rst_n = 1'b0;
    launch_clear_i = 1'b0;
    abort_i = 1'b0;
    data_buffer_i = Device;
    lsu_gmem_req_valid = 1'b0;
    lsu_gmem_req = '0;
    lsu_gmem_rsp_ready = 1'b0;
    l2_rd_req_ready = 1'b1;
    l2_rd_rsp_valid = 1'b0;
    l2_rd_rsp = '0;
    l2_wr_req_ready = 1'b0;
    l2_core_wr_drained_i = 1'b1;
    fence_req_valid = 1'b0;
    idx_rd_req_valid = '0;
    idx_rd_req = '0;
    idx_rd_rsp_ready = '0;
    tma_rd_req_valid = '0;
    tma_rd_req = '0;
    tma_rd_rsp_ready = '0;
    l1d_rd_req_valid = '0;
    l1d_rd_req = '0;
    l1d_rd_rsp_ready = '1;
    l1d_wr_req_valid = '0;
    l1d_wr_req = '0;
    m_axi_arready = 1'b1;
    m_axi_rvalid = 1'b0;
    m_axi_rlast = 1'b1;
    m_axi_rid = '0;
    m_axi_rdata = '0;
    m_axi_rresp = '0;
    m_axi_awready = 1'b0;
    m_axi_wready = 1'b0;
    m_axi_bvalid = 1'b0;
    m_axi_bid = '0;
    m_axi_bresp = '0;
    repeat (2) tick();
    rst_n = 1'b1;
    fresh_run();

    // A refill reserves the response slot and interlocks a same-line store.
    lsu(0, DdrBase + 3, 0);
    check(lsu_gmem_req_ready, "first load");
    tick();
    lsu(1, DdrBase + 3, 64'hba);
    // Merge two same-address lanes. The newer lane wins.
    lsu_gmem_req.lane_mask = 8'b11;
    lsu_gmem_req.addr[1] = DdrBase + 3;
    lsu_gmem_req.wdata[1] = 64'h6a;
    #1;
    check(!lsu_gmem_req_ready && l2_rd_req_valid && l2_rd_req.line_addr == Base, "RAW interlock");
    tick();
    l2_rd_rsp_valid = 1'b1;
    l2_rd_rsp.data = {8{64'h0123_4567_89ab_cdef}};
    tick();
    l2_rd_rsp_valid = 1'b0;
    check(lsu_gmem_rsp_valid && lsu_gmem_rsp.rdata[0] == 64'h89, "byte extraction");
    lsu_gmem_rsp_ready = 1'b1;
    check(!lsu_gmem_req_ready, "store blocked through refill delivery");
    tick();
    #1;
    check(lsu_gmem_req_ready, "store hit");
    tick();
    check(l2_wr_req_valid && l2_wr_req.wstrb == 8 && l2_wr_req.wdata[31:24] == 8'h6a,
          "higher lane wins");
    // A locked head cannot merge. Later stores to its distinct tail can.
    lsu(1, DdrBase + 4, 64'haa);
    tick();
    lsu(1, DdrBase + 5, 64'hbb);
    tick();
    lsu(0, DdrBase, 0);
    lsu_gmem_req.size[0] = 3;
    lsu_gmem_req.lane_mask = 3;
    lsu_gmem_req.addr[1] = DdrBase + 64;
    l2_wr_req_ready = 1'b1;
    lsu_gmem_rsp_ready = 1'b0;
    #1;
    check(!lsu_gmem_req_ready && l2_wr_req.wstrb == 8, "head stable and load blocked");
    tick();
    check(!lsu_gmem_req_ready && l2_wr_req.wstrb == 64'h30 &&
          l2_wr_req.wdata[47:32] == 16'hbbaa, "tail merge");
    tick();
    check(lsu_gmem_req_ready, "load after final pop");
    tick();
    lsu_gmem_req_valid = 1'b0;
    repeat (3) begin
      check(lsu_gmem_rsp_valid && lsu_gmem_rsp.lane_mask == 1 &&
            lsu_gmem_rsp.rdata[0] == 64'h0123_bbaa_6aab_cdef && !l2_rd_req_valid,
            "hit backpressure reserves replay slot");
      tick();
    end
    lsu_gmem_rsp_ready = 1'b1;
    tick();
    check(l2_rd_req_valid && l2_rd_req.line_addr == Base + 1, "ascending replay miss");
    tick();
    l2_rd_rsp_valid = 1'b1;
    // The returning line at set 1 owns way zero's write port, even for
    // an otherwise independent hit at set zero. Retry on the next edge.
    lsu(1, DdrBase, 64'h42);
    check(!lsu_gmem_req_ready, "same-way write port conflict across sets");
    tick();
    l2_rd_rsp_valid = 1'b0;
    #1;
    check(lsu_gmem_req_ready, "same-way retry");
    check(lsu_gmem_rsp_valid && lsu_gmem_rsp.lane_mask == 2 &&
          lsu_gmem_rsp.rdata[1] == 64'hef, "second group delivered once");
    tick();
    lsu_gmem_req_valid = 1'b0;
    check(l2_wr_req_valid && l2_wr_req.wdata[7:0] == 8'h42, "exactly one retry store");
    l2_core_wr_drained_i = 1'b0;
    fence_req_valid = 1'b1;
    tick();
    fence_req_valid = 1'b0;
    repeat (3) tick();
    check(!fence_done_o && !l1d_drained_o, "fence waits for lower writes");
    l2_core_wr_drained_i = 1'b1;
    tick();
    check(fence_done_o, "fence completed");
    tick();
    lsu(0, DdrBase, 0);
    tick();
    lsu_gmem_req_valid = 1'b0;
    check(l2_rd_req_valid, "fence invalidated resident data");
    tick();
    l2_rd_rsp_valid = 1'b1;
    tick();
    l2_rd_rsp_valid = 1'b0;
    tick();
    check(l1d_drained_o, "private cache drained");

    // Hold the oldest entry until all four slots are occupied. A matching
    // tail still merges. A fifth line requires a concurrent head transfer.
    l2_wr_req_ready = 1'b0;
    for (int i = 1; i <= 4; i++) begin
      lsu(1, DdrBase + 64'(i)*64, 64'(i));
      check(lsu_gmem_req_ready, "fill private write buffer");
      tick();
    end
    lsu(1, DdrBase + 257, 64'h55);
    check(lsu_gmem_req_ready, "merge into full tail");
    tick();
    lsu(1, DdrBase + 320, 64'h66);
    check(!lsu_gmem_req_ready, "fifth line waits");
    l2_wr_req_ready = 1'b1;
    #1;
    check(lsu_gmem_req_ready && l2_wr_req.line_addr == Base + 1, "simultaneous pop and push");
    tick();
    lsu_gmem_req_valid = 1'b0;
    for (int i = 2; i <= 5; i++) begin
      check(l2_wr_req_valid && l2_wr_req.line_addr == Base + 58'(i), "private FIFO order");
      if (i == 4) check(l2_wr_req.wdata[15:0] == 16'h5504, "full merge data");
      tick();
    end
    check(l1d_drained_o, "write buffer wrap drained");
    lsu(0, DdrBase + 320, 0);
    tick();
    lsu_gmem_req_valid = 1'b0;
    check(l2_rd_req_valid, "no write allocation on a store miss");
    tick();
    l2_rd_rsp_valid = 1'b1;
    tick();
    l2_rd_rsp_valid = 1'b0;
    tick();

    // One primary and two secondaries. A same-edge R still joins, and
    // independent destinations transfer together despite a stalled primary.
    tma(0, Base, 0);
    check(l2.alloc && !m_axi_arvalid, "first read is in the lookup slot");
    tma(1, Base, 3);
    check(m_axi_arvalid && m_axi_araddr == Device && m_axi_arid == 0 &&
          m_axi_arlen == 0 && m_axi_arsize == 6 && m_axi_arburst == 1, "translated AR");
    check(l2.join_miss, "secondary retires with AR");
    tma(0, Base, 2);
    m_axi_rvalid = 1'b1;
    m_axi_rdata = 512'h12345678;
    #1;
    check(l2.join_miss && m_axi_rready, "secondary retires with R");
    tick();
    m_axi_rvalid = 1'b0;
    tick();
    check(tma_rd_rsp_valid == 3 && tma_rd_rsp[0].burst_tag == 0 &&
          tma_rd_rsp[1].burst_tag == 3 && tma_rd_rsp[1].data == m_axi_rdata, "parallel fanout");
    l1d_wr_req[1] = {Base, 512'hbe, 64'd1};
    l1d_wr_req_valid[1] = 1'b1;
    #1;
    check(!l1d_wr_req_ready[1] && l2_miss_cnt_o == 1 && !m_axi_arvalid, "pinned fill hazard");
    tick();
    tma_rd_rsp_ready = '1;
    tick();
    check(tma_rd_rsp_valid == 1 && tma_rd_rsp[0].burst_tag == 2 &&
          tma_rd_rsp[0].data == m_axi_rdata, "second reply to same port");
    check(l1d_wr_req_ready[1], "release on final enqueue");
    tick();
    l1d_wr_req_valid = '0;
    check(m_axi_awvalid && m_axi_wvalid && m_axi_awaddr == Device && m_axi_awid == 0 &&
          m_axi_awlen == 0 && m_axi_awsize == 6 && m_axi_awburst == 1 &&
          m_axi_wdata == 512'hbe && m_axi_wstrb == 1 && m_axi_wlast, "write-through hit");
    // Keep the original split-channel and same-core simultaneous B + write case.
    // A separate case exercises a same-line read held inside the slot through B.
    m_axi_wready = 1'b1;
    tick();
    check(!m_axi_wvalid && m_axi_awvalid, "W before AW");
    m_axi_awready = 1'b1;
    tick();
    m_axi_bvalid = 1'b1;
    #1;
    check(l2_core_wr_drained_o == 1 && m_axi_bready, "lower write pending through B");
    write_line(1, Base + 4, 8'hab);
    m_axi_bvalid = 1'b0;
    l1d_rd_req[0].line_addr = Base;
    l1d_rd_req_valid[0] = 1'b1;
    #1;
    check(l2_core_wr_drained_o == 1 && l1d_rd_req_ready[0], "balanced pending count");
    tick();
    l1d_rd_req_valid = '0;
    check(!l1d_rd_rsp_valid[0] && l2.read_hit, "L1D hit in lookup slot");
    tick();
    check(l1d_rd_rsp_valid == 1 && l1d_rd_rsp[0].data == 512'h123456be &&
          l2_hit_cnt_o == 1 && l2_l1d_hit_cnt_o == 1, "masked L2 update");
    m_axi_bid = 1;
    m_axi_bvalid = 1'b1;
    tick();
    m_axi_bvalid = 1'b0;
    check(l2_drained_o, "complete write drain");

    // Two preselected invalid victims alias. A retry held behind the full
    // secondary slot must recheck tags after the second fill evicts the first.
    fresh_run();
    tma(0, Base, 0);
    tma(0, Base, 1);
    tma(1, Base + 512, 0);
    tma(0, Base, 2);
    #1;
    check(l2.pending_q && !l2.accept && l2.has_miss && !l2.can_join &&
          m_axi_arvalid && m_axi_arid == 1, "full secondary slot");
    tick();
    m_axi_rid = 0;
    m_axi_rvalid = 1'b1;
    m_axi_rdata = 512'h11;
    tick();
    m_axi_rid = 1;
    m_axi_rdata = 512'h22;
    tick();
    m_axi_rvalid = 1'b0;
    check(tma_rd_rsp[0].burst_tag == 0 && tma_rd_rsp[0].data == 512'h11, "first fill");
    tick();
    check(tma_rd_rsp_valid[1] && tma_rd_rsp[1].data == 512'h22, "second fill");
    tick();
    check(tma_rd_rsp_valid[0] && tma_rd_rsp[0].burst_tag == 1 &&
          tma_rd_rsp[0].data == 512'h11 && l2.alloc && !l2.read_hit &&
          l2.grant.dest.tag == 2, "evicted secondary");
    tick();
    check(m_axi_arvalid && m_axi_araddr == Device && l2_miss_cnt_o == 3, "retry becomes miss");
    tick();
    m_axi_rid = 0;
    m_axi_rvalid = 1'b1;
    m_axi_rdata = 512'h33;
    tick();
    m_axi_rvalid = 1'b0;
    tick();
    check(tma_rd_rsp_valid[0] && tma_rd_rsp[0].burst_tag == 2 &&
          tma_rd_rsp[0].data == 512'h33, "fresh retry data");
    tick();

    // Exercise every ID and return in reverse order, one primary per tag.
    fresh_run();
    for (int i = 0; i < 16; i++) begin
      tma(i[3], Base + 58'(i), i[2:0]);
      if (i == 0) check(!m_axi_arvalid, "no AR before first allocation");
      else check(m_axi_arvalid && m_axi_arid == 4'(i-1), "lowest available read ID");
    end
    tick();
    check(m_axi_arvalid && m_axi_arid == 15, "last pipelined read ID");
    tick();
    for (int i = 15; i >= 0; i--) begin
      m_axi_rvalid = 1'b1;
      m_axi_rid = i[3:0];
      m_axi_rdata = 512'(i);
      tick();
      m_axi_rvalid = 1'b0;
      tick();
      check(tma_rd_rsp_valid[i[3]] && tma_rd_rsp[i[3]].burst_tag == i[2:0] &&
            tma_rd_rsp[i[3]].data == 512'(i), "out-of-order read ID");
    end
    tick();
    check(l2_drained_o && l2_miss_cnt_o == 16, "all read IDs returned");
    for (int i = 0; i < 16; i++) begin
      write_line(i[3], Base + 58'(i), i[7:0]);
      check(m_axi_awvalid && m_axi_wvalid && m_axi_awid == i[3:0], "write FIFO order");
    end
    tick();
    for (int i = 15; i >= 0; i--) begin
      m_axi_bvalid = 1'b1;
      m_axi_bid = i[3:0];
      tick();
    end
    m_axi_bvalid = 1'b0;
    check(l2_drained_o, "all write IDs returned");

    if (ENABLE_FOLD) begin
      fresh_run();
      seed_bytes = 1;
      #2;
      m_axi_wready = 0;
      m_axi_awready = 1;
      m_axi_arready = 1;
      idx_rd_rsp_ready = '1;
      idx(Base + 4, 0);
      write_line(1, Base + 5, 8'h77);
      tick();
      check(m_axi_wvalid && m_axi_wstrb == 1 && !m_axi_awvalid &&
            l2_idx_perf_o[127:0] == {2{64'hffff_ffc0}}, "AW and stalled W");
      m_axi_rvalid = 1;
      m_axi_rid = 0;
      m_axi_wready = 1;
      #1;
      check(m_axi_rready && m_axi_wvalid, "simultaneous R and W");
      tick();
      m_axi_rvalid = 0;
      m_axi_bvalid = 1;
      m_axi_bid = 0;
      tick();
      m_axi_bvalid = 0;
      tick();
      check(l2_drained_o && l2_idx_perf_o[127:0] == {2{64'h1_0000_0000}},
            "64-bit R and partial-strobe W byte counters");

      // Same core and line, distinct clients. A secondary can still join on R.
      fresh_run();
      idx_rd_rsp_ready = '1;
      tma(0, Base, 6);
      tick();
      check(m_axi_arvalid && m_axi_arid == 0, "shared TMA miss AR");
      idx(Base, 1);
      m_axi_rvalid = 1;
      m_axi_rid = 0;
      m_axi_rdata = 512'h1100;
      #1;
      check(l2.join_miss && m_axi_rready, "Folded join retires with R");
      tick();
      m_axi_rvalid = 0;
      tick();
      check(tma_rd_rsp_valid == 1 && tma_rd_rsp[0] == {3'd6, 512'h1100, 1'b0} &&
            idx_rd_rsp_valid == 1 && idx_rd_rsp[0] == {3'd1, 512'h1100, 1'b0},
            "distinct TMA/Folded tags in a shared fill");
      tick();
      check(l2_drained_o, "no spurious fanout");

      // A primary and secondary on one Folded port take separate grants.
      idx(Base + 1, 2);
      idx(Base + 1, 3);
      check(m_axi_arvalid && l2.join_miss, "Folded secondary on AR");
      tick();
      m_axi_rvalid = 1;
      m_axi_rdata = 512'h2200;
      tick();
      m_axi_rvalid = 0;
      tick();
      idx_rd_rsp_ready[0] = 0;
      repeat (2) begin
        check(idx_rd_rsp_valid == 1 && idx_rd_rsp[0] == {3'd2, 512'h2200, 1'b0},
              "stalled primary Folded reply");
        tick();
      end
      idx_rd_rsp_ready[0] = 1;
      tick();
      check(idx_rd_rsp_valid == 1 && idx_rd_rsp[0] == {3'd3, 512'h2200, 1'b0},
            "same-edge transfer and refill");
      idx(Base, 0);
      idx_rd_rsp_ready[0] = 0;
      tma(1, Base + 1, 5);
      check(idx_rd_rsp_valid[0] && !tma_rd_rsp_valid[1], "first Folded hit precedes TMA");
      tick();
      check(tma_rd_rsp_valid[1] && tma_rd_rsp[1].data == 512'h2200 &&
            idx_rd_rsp_valid[0] && idx_rd_rsp[0] == {3'd0, 512'h1100, 1'b0},
            "stalled Folded hit survives a later hit");
      idx_rd_rsp_ready[0] = 1;
      tick();
      check(l2_drained_o && l2_hit_cnt_o == 2 && l2_l1d_hit_cnt_o == 0 && l2_tma_hit_cnt_o == 1,
            "Folded hit must not inflate L1D subtotal");
      check(l2_idx_perf_o == {64'd0, 64'd1, 64'd1, 64'd0, 64'd1, 64'd1,
                              64'd0, 64'd0, 64'd2, 64'd2, 64'd1, 64'd128, 64'd0},
            "source counts and extra fanout grants");
    end else begin
      check(l2_idx_perf_o == '0 && idx_rd_req_ready == '0 && idx_rd_rsp_valid == '0,
            "disabled Folded port");
    end

    // Abort must preserve a held AR and whichever write half has stalled.
    for (int side = 0; side < 2; side++) begin
      fresh_run();
      m_axi_arready = 1'b0;
      m_axi_awready = side[0];
      m_axi_wready = !side[0];
      if (ENABLE_FOLD) idx(Base, 0);
      else tma(0, Base, 0);
      write_line(1, Base + 1, 8'h77);
      tick();
      abort_i = 1'b1;
      l1d_rd_req_valid = '1;
      idx_rd_req_valid = {2{ENABLE_FOLD}};
      repeat (3) begin
        #1;
        check(!l2_drained_o && m_axi_arvalid && m_axi_araddr == Device &&
              m_axi_awvalid == !side[0] && m_axi_wvalid == side[0] &&
              l1d_rd_req_ready == 0 && tma_rd_rsp_valid == 0 &&
              idx_rd_req_ready == 0 && idx_rd_rsp_valid == 0, "abort keeps split obligations");
        tick();
      end
      l1d_rd_req_valid = '0;
      idx_rd_req_valid = '0;
      m_axi_arready = 1'b1;
      m_axi_awready = 1'b1;
      m_axi_wready = 1'b1;
      tick();
      check(!l2_drained_o && !m_axi_arvalid && !m_axi_awvalid && !m_axi_wvalid,
            "outstanding R and B");
      m_axi_rvalid = 1'b1;
      m_axi_bvalid = 1'b1;
      m_axi_rid = 0;
      m_axi_bid = 0;
      m_axi_rresp = side[0] ? 2'd0 : 2'd2;
      m_axi_bresp = 2'd2;
      #1;
      check(m_axi_rready && m_axi_bready && l2_axi_err_valid_o &&
            l2_axi_err_is_wr_o == side[0] && l2_axi_err_addr_o == DdrBase + 64'(side*64),
            "physical fault address and R priority");
      tick();
      m_axi_rvalid = 1'b0;
      m_axi_bvalid = 1'b0;
      m_axi_rresp = '0;
      m_axi_bresp = '0;
      check(l2_drained_o && tma_rd_rsp_valid == 0 && idx_rd_rsp_valid == 0, "abort drain");
      if (ENABLE_FOLD)
        check(l2_idx_perf_o[127:0] == {64'd64, 64'd64}, "count R and partial W through abort");
    end
    fresh_run();
    l1_collision();
    l2_raw();
    l2_collision();
    $display("PASS tb_cache Fold=%b, independent refill rows, fill priority and abort",
             ENABLE_FOLD);
    $finish;
  end
endmodule
