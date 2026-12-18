// Drive both real L1Ds and both folded ports. Observe ownership only at
// the client and AXI interfaces, including writes whose B responses cross.
module tb_fold_l2;
  import openbpu4_pkg::*;
  localparam logic [57:0] Base = DdrBase[63:6];
  localparam logic [63:0] Device = 64'h4_1000_0000;
  localparam logic [511:0] Original = {8{64'h1234_abcd_ffff_0000}};
  logic clk = 0, rst_n, launch_clear_i, cancel;
  always #10 clk = !clk;
  logic [1:0] fold_wr_valid, fold_wr_ready, fold_wr_retire;
  l1d_l2_wr_req_t [1:0] fold_wr_req;
  logic [1:0] tma_rd_req_valid, tma_rd_req_ready, tma_rd_rsp_valid;
  tma_l2_rd_req_t [1:0] tma_rd_req;
  tma_l2_rd_rsp_t [1:0] tma_rd_rsp;
  logic [1:0] idx_rd_req_valid, idx_rd_req_ready, idx_rd_rsp_valid, idx_rd_rsp_ready;
  idx_l2_rd_req_t [1:0] idx_rd_req;
  idx_l2_rd_rsp_t [1:0] idx_rd_rsp;
  logic [1:0] l1d_rd_req_valid, l1d_rd_req_ready, l1d_rd_rsp_valid, l1d_rd_rsp_ready;
  l1d_l2_rd_req_t [1:0] l1d_rd_req;
  l1d_l2_rd_rsp_t [1:0] l1d_rd_rsp;
  logic [1:0] l1d_wr_req_valid, l1d_wr_req_ready, l2_core_wr_drained_o;
  l1d_l2_wr_req_t [1:0] l1d_wr_req;
  logic [1:0] store_valid, store_ready, fence, fence_ready, fence_done, drained;
  lsu_gmem_req_t [1:0] store;
  logic l2_drained_o, l2_axi_err_valid_o, l2_axi_err_is_wr_o;
  logic [63:0] l2_axi_err_addr_o;
  logic [31:0] l2_hit_cnt_o, l2_miss_cnt_o, l2_tma_hit_cnt_o, l2_l1d_hit_cnt_o;
  logic [831:0] l2_idx_perf_o;
  logic m_axi_arvalid, m_axi_arready, m_axi_rvalid, m_axi_rready;
  logic m_axi_awvalid, m_axi_awready, m_axi_wvalid, m_axi_wready, m_axi_wlast;
  logic m_axi_bvalid, m_axi_bready;
  logic [3:0] m_axi_arid, m_axi_rid, m_axi_awid, m_axi_bid;
  logic [63:0] m_axi_araddr, m_axi_awaddr, m_axi_wstrb;
  logic [7:0] m_axi_arlen, m_axi_awlen;
  logic [2:0] m_axi_arsize, m_axi_awsize;
  logic [1:0] m_axi_arburst, m_axi_rresp, m_axi_awburst, m_axi_bresp;
  logic [511:0] m_axi_rdata, m_axi_wdata;

  for (genvar c = 0; c < 2; c++) begin : clients
    openbpu4_l1d_cache l1 (
      .clk, .rst_n, .lsu_gmem_req_valid(store_valid[c]), .lsu_gmem_req_ready(store_ready[c]),
      .lsu_gmem_req(store[c]), .lsu_gmem_rsp_valid(), .lsu_gmem_rsp_ready(1'b1), .lsu_gmem_rsp(),
      .l2_rd_req_valid(l1d_rd_req_valid[c]), .l2_rd_req_ready(l1d_rd_req_ready[c]),
      .l2_rd_req(l1d_rd_req[c]), .l2_rd_rsp_valid(l1d_rd_rsp_valid[c]),
      .l2_rd_rsp_ready(l1d_rd_rsp_ready[c]), .l2_rd_rsp(l1d_rd_rsp[c]),
      .l2_wr_req_valid(l1d_wr_req_valid[c]), .l2_wr_req_ready(l1d_wr_req_ready[c]),
      .l2_wr_req(l1d_wr_req[c]), .l2_core_wr_drained_i(l2_core_wr_drained_o[c]),
      .fence_req_valid(fence[c]), .fence_req_ready(fence_ready[c]),
      .fence_done_o(fence_done[c]), .l1d_drained_o(drained[c])
    );
  end
  openbpu4_l2_cache #(.NUM_CORES(2), .L2_BYTES(131072), .ENABLE_FOLD(1), .SHARE_LOOKUPS(1'b1)) l2 (
    .data_buffer_i(Device), .abort_i(cancel || l2_axi_err_valid_o),
    .m_axi_rlast(1'b1), .tma_rd_rsp_ready(2'b11), .*
  );

  function automatic logic [511:0] pattern(input int line);
    // Make every byte position observable, including the high end of the line.
    logic [511:0] value;
    for (int i = 0; i < 64; ++i) value[8*i+:8] = 8'(3*i + 7*line + 1);
    return value;
  endfunction
  function automatic l1d_l2_wr_req_t full_write(input int line);
    return {Base + 58'(line), pattern(line), 64'hffff_ffff_ffff_ffff};
  endfunction
  task automatic tick;
    @(negedge clk);
  endtask
  task automatic check(input logic ok, input string msg);
    if (ok !== 1'b1) $fatal(1, "%0t: %s", $time, msg);
  endtask
  task automatic fresh;
    check(l2_drained_o && &drained, "launch before drain");
    cancel = 0;
    launch_clear_i = 1;
    tick();
    launch_clear_i = 0;
    #1;
    check(l2_drained_o && l2_idx_perf_o == 0 && l2_hit_cnt_o == 0 &&
          l2_miss_cnt_o == 0, "new launch state");
  endtask
  // Admission reads the Tag set. Let the client change its payload while
  // the registered owner resolves the hit or allocates a miss at N+1.
  task automatic request(input logic core, input int line);
    idx_rd_req[core] = {Base + 58'(line), 3'd0};
    idx_rd_req_valid = 2'd1 << core;
    #1;
    check(idx_rd_req_ready == idx_rd_req_valid, "IDX read admission");
    tick();
    idx_rd_req_valid = 0;
    idx_rd_req[core] = '1;
    check(!l2_drained_o && idx_rd_rsp_valid == 0 && !m_axi_arvalid, "IDX lookup pending");
  endtask
  task automatic miss(input int line);
    tick();
    check(m_axi_arvalid && m_axi_araddr == Device + 64'(line)*64 &&
          m_axi_arlen == 0 && m_axi_arsize == 6 && m_axi_arburst == 1, "IDX miss");
    m_axi_rid = m_axi_arid;
  endtask
  task automatic fill(input int line);
    request(1,line);
    miss(line);
    tick();
    m_axi_rvalid = 1;
    tick();
    m_axi_rvalid = 0;
    tick();
    check(idx_rd_rsp_valid == 2 && idx_rd_rsp[1] == {3'b0,m_axi_rdata,1'b0}, "read reply");
    tick();
    check(l2_drained_o, "unexpected second reply");
  endtask
  task automatic admit(input logic core, input int line);
    fold_wr_req[core] = full_write(line);
    fold_wr_valid = 2'd1 << core;
    #1;
    check(fold_wr_ready == fold_wr_valid, "ID store admission");
    tick();
    fold_wr_valid = 0;
  endtask
  // Lines 0 and 2 are private stores to opposite ends of cached lines.
  // All other lines carry full-width ID lists.
  task automatic send(input int line, input int split, output logic [3:0] id);
    logic [511:0] expected;
    logic [63:0] strobe;
    expected = pattern(line);
    strobe = line == 0 ? 64'hff : line == 2 ? 64'hff00_0000_0000_0000 : '1;
    check(m_axi_awvalid && m_axi_wvalid && m_axi_awaddr == Device + 64'(line)*64 &&
          m_axi_awlen == 0 && m_axi_awsize == 6 && m_axi_awburst == 1, "AW FIFO order");
    id = m_axi_awid;
    check(m_axi_wstrb == strobe && m_axi_wlast, "wrong write mask");
    for (int i = 0; i < 64; ++i)
      if (strobe[i]) check(m_axi_wdata[8*i+:8] == expected[8*i+:8], "wrong write source");
    if (split != 0) begin
      m_axi_awready = split == 1;
      m_axi_wready = split == 2;
      tick();
      repeat (3) begin
        check(m_axi_awvalid == (split == 2) && m_axi_wvalid == (split == 1) &&
              !l2_drained_o, "stalled write changed obligations");
        tick();
      end
    end
    m_axi_awready = 1;
    m_axi_wready = 1;
    tick();
    m_axi_awready = 0;
    m_axi_wready = 0;
  endtask
  task automatic respond(input logic [3:0] id, input logic [1:0] owner,
                         input logic [1:0] grants = 0);
    m_axi_bvalid = 1;
    m_axi_bid = id;
    #1;
    check(m_axi_bready && fold_wr_retire == owner && !l2_drained_o, "BID routing");
    check(fold_wr_ready == grants && tma_rd_req_ready == 0, "wrong admission on B");
    tick();
    m_axi_bvalid = 0;
    #1;
    check(fold_wr_retire == 0, "duplicate retirement");
  endtask

  logic [3:0] ids [0:16];
  initial begin
    #20000;
    $fatal(1, "L2 test timed out");
  end
  initial begin
    rst_n = 0;
    launch_clear_i = 0;
    cancel = 0;
    idx_rd_req_valid = 0;
    idx_rd_req = '0;
    idx_rd_rsp_ready = '1;
    tma_rd_req_valid = 0;
    tma_rd_req = '0;
    fold_wr_valid = 0;
    fold_wr_req = '0;
    store_valid = 0;
    store = '0;
    fence = 0;
    m_axi_arready = 1;
    m_axi_rvalid = 0;
    m_axi_rid = 0;
    m_axi_rdata = Original;
    m_axi_rresp = 0;
    m_axi_awready = 0;
    m_axi_wready = 0;
    m_axi_bvalid = 0;
    m_axi_bid = 0;
    m_axi_bresp = 0;
    repeat (2) tick();
    rst_n = 1;
    fresh();

    // Index reads populate L2. Both L1Ds miss locally. The independent
    // write cursor still starts at core 0.
    for (int i = 0; i < 4; ++i) fill(i);
    for (int c = 0; c < 2; ++c) begin
      store[c].is_write = 1;
      store[c].lane_mask = 1;
      store[c].addr[0] = DdrBase + 64'(c)*184;
      store[c].size[0] = 3;
      store[c].wdata[0] = 64'(pattern(2*c) >> (448*c));
      fold_wr_req[c] = full_write(2*c+1);
    end
    store_valid = 3;
    #1;
    check(store_ready == 3, "L1 store admission");
    tick();
    store_valid = 0;
    fold_wr_valid = 3;
    for (int i = 0; i < 4; ++i) begin
      #1;
      check({fold_wr_ready[1],l1d_wr_req_ready[1],fold_wr_ready[0],l1d_wr_req_ready[0]} ==
            (4'd1 << i), "simultaneous store arbitration");
      tick();
      if (i[0]) fold_wr_valid[i[1]] = 0;
    end
    check(l2_core_wr_drained_o == 0 && fence_ready == 3, "both native writers live");
    fence = 3;
    tick();
    fence = 0;
    for (int i = 0; i < 4; ++i) send(i, i == 1 ? 1 : i == 3 ? 2 : 0, ids[i]);
    check(!m_axi_awvalid && !m_axi_wvalid && fence_done == 0, "native B still pending");
    respond(ids[0],0);
    check(l2_core_wr_drained_o == 1 && fence_done == 0, "native hart 0 released");
    tick();
    check(fence_done == 1 && !l2_drained_o, "native fence waited for an IDX or peer B");

    // After four writes the reader has priority. A RAW hazard holds the
    // admitted TMA request in the slot through B, blocking the next writer.
    tma_rd_req[1] = {Base + 58'd1, 3'd5};
    tma_rd_req_valid = 2;
    fold_wr_req[1] = full_write(4);
    fold_wr_valid = 2;
    #1;
    check(tma_rd_req_ready == 2 && fold_wr_ready == 0, "RAW read admission");
    tick();
    tma_rd_req_valid = 0;
    tma_rd_req[1] = '1;
    respond(ids[2],0);
    check(fold_wr_ready == 0 && tma_rd_rsp_valid == 0 && !m_axi_arvalid, "RAW slot held");
    tick();
    check(fence_done == 2 && l2_core_wr_drained_o == 3 && !l2_drained_o,
          "native fence accounting independent of fold writers");
    check(tma_rd_rsp_valid == 0 && !m_axi_arvalid, "oldest writer still pending");
    respond(ids[1],1);
    check(tma_rd_rsp_valid == 0 && !m_axi_arvalid, "RAW blocked through B");
    // Resolve the read, admit line 4 and retire core 1's line 3 together.
    respond(ids[3],2,2);
    fold_wr_valid = 0;
    check(tma_rd_rsp_valid == 2 && tma_rd_rsp[1] == {3'd5,pattern(1),1'b0},
          "read updated IDX hit");
    send(4,0,ids[4]);
    respond(ids[4],2);
    // Check both partial stores and a second full-line hit through a
    // different read port, including a stalled hit response.
    for (int i = 0; i < 4; ++i) begin
      logic [511:0] value;
      value = pattern(i);
      if (i == 0) value[511:64] = Original[511:64];
      if (i == 2) value[447:0] = Original[447:0];
      idx_rd_rsp_ready = 0;
      request(0,i);
      tick();
      repeat (2) begin
        check(idx_rd_rsp_valid == 1 && idx_rd_rsp[0] == {3'b0,value,1'b0}, "cached hit data");
        tick();
      end
      idx_rd_rsp_ready = 3;
      tick();
    end
    check(l2_hit_cnt_o == 5 && l2_miss_cnt_o == 4 && l2_tma_hit_cnt_o == 1 &&
          l2_idx_perf_o[127:0] == {64'd256,64'd320}, "write bytes and hits");
    m_axi_rdata = pattern(4);
    fill(4); // The write miss did not allocate.
    m_axi_rdata = Original;

    // A held writer cannot overtake a resolving read or its primary miss.
    // The enqueued reply keeps its snapshot through a later write.
    request(1,5);
    fold_wr_req[0] = full_write(5);
    fold_wr_valid = 1;
    idx_rd_rsp_ready = 0;
    #1;
    check(fold_wr_ready == 0, "writer bypassed resolving read");
    miss(5);
    check(fold_wr_ready == 0, "writer bypassed MSHR");
    tick();
    m_axi_rvalid = 1;
    #1;
    check(fold_wr_ready == 0, "writer admitted on R");
    tick();
    m_axi_rvalid = 0;
    check(fold_wr_ready == 0, "writer admitted on install");
    tick();
    check(fold_wr_ready == 1 && idx_rd_rsp_valid == 2, "writer after enqueue");
    tick();
    fold_wr_valid = 0;
    send(5,0,ids[0]);
    respond(ids[0],1);
    check(idx_rd_rsp_valid == 2 && idx_rd_rsp[1] == {3'b0,Original,1'b0} &&
          !l2_drained_o, "stalled reply lost the pre-write line");
    idx_rd_rsp_ready = 3;
    tick();

    // Use every BID. A seventeenth held line must wait through the edge
    // freeing an ID, then inherit that slot with its new owner.
    fresh();
    for (int i = 0; i < 16; ++i) begin
      admit(i[0],i+32);
      send(i+32,0,ids[i]);
      check(l2_core_wr_drained_o == 3, "IDX pressure touched native counts");
    end
    fold_wr_req[0] = full_write(48);
    fold_wr_valid = 1;
    #1;
    check(fold_wr_ready == 0, "accepted a seventeenth live store");
    respond(ids[5],2);
    check(fold_wr_ready == 1, "ID not reusable after retirement");
    tick();
    fold_wr_valid = 0;
    send(48,0,ids[16]);
    check(ids[16] == ids[5], "wrong slot reused");
    for (int i = 16; i >= 0; --i) if (i != 5) respond(ids[i],i[0] ? 2'd2 : 2'd1);
    check(l2_drained_o && l2_idx_perf_o[63:0] == 17*64, "missing ID or lost write beat");

    // Cancel on either half of a split transfer or exactly on B. Retry at
    // the same physical addresses. AXI remains live while core returns stop.
    for (int mode = 0; mode < 4; ++mode) begin
      fresh();
      m_axi_arready = 0;
      request(1,0);
      miss(0);
      admit(0,1);
      m_axi_bid = m_axi_awid;
      m_axi_awready = mode[0];
      m_axi_wready = !mode[0];
      tick();
      cancel = mode < 2;
      fold_wr_valid = {2{cancel}};
      repeat (3) begin
        #1;
        check(m_axi_arvalid && m_axi_araddr == Device && m_axi_awvalid == !mode[0] &&
              m_axi_wvalid == mode[0] && !l2_drained_o && fold_wr_ready == 0, "split drain");
        tick();
      end
      fold_wr_valid = 0;
      m_axi_arready = 1;
      m_axi_awready = 1;
      m_axi_wready = 1;
      tick();
      m_axi_awready = 0;
      m_axi_wready = 0;
      m_axi_rvalid = 1;
      m_axi_bvalid = 1;
      m_axi_rresp = mode == 1 ? 2'd0 : 2'd2;
      m_axi_bresp = mode == 2 ? 2'd0 : 2'd2;
      fold_wr_valid = 1;
      #1;
      check(m_axi_rready && m_axi_bready && !l2_drained_o && fold_wr_retire == 0 &&
            fold_wr_ready == 0 && l2_axi_err_valid_o && l2_axi_err_is_wr_o == (mode == 1) &&
            l2_axi_err_addr_o == DdrBase + (mode == 1 ? 64'd64 : 64'd0), "fault priority");
      tick();
      cancel = 1;
      fold_wr_valid = 0;
      m_axi_bvalid = 0;
      m_axi_rvalid = 0;
      m_axi_bresp = 0;
      m_axi_rresp = 0;
      #1;
      check(l2_drained_o && idx_rd_rsp_valid == 0 && l2_idx_perf_o[127:0] == {2{64'd64}},
            "aborted read or write leaked into a client");
    end
    fresh();
    fill(0);
    admit(0,1);
    send(1,0,ids[0]);
    respond(ids[0],1);
    check(l2_drained_o, "restart did not drain");
    $display("PASS tb_fold_l2: two native fences, split writes, 16 BIDs, four aborts, restart");
    $finish;
  end
endmodule
