// Registered one-probe lookup. Exercise the production parameter setting.
// The external transaction suite separately verifies simultaneous offers and pressure.
module tb_l2_shared #(parameter bit Fold = 1'b1);
  import openbpu4_pkg::*;
  localparam logic [57:0] Base = DdrBase[63:6];
  localparam logic [63:0] Device = 64'h2_4000_0000;
  logic clk = 0;
  always #20 clk = !clk;
  logic rst_n, launch_clear_i, abort_i;
  logic [1:0] tma_rd_req_valid, l1d_rd_req_valid, idx_rd_req_valid;
  logic [1:0] l1d_wr_req_valid, fold_wr_valid;
  tma_l2_rd_req_t [1:0] tma_rd_req;
  l1d_l2_rd_req_t [1:0] l1d_rd_req;
  idx_l2_rd_req_t [1:0] idx_rd_req;
  l1d_l2_wr_req_t [1:0] l1d_wr_req, fold_wr_req;
  logic m_axi_arready, m_axi_rvalid, m_axi_bvalid, m_axi_awready, m_axi_wready;
  logic [3:0] m_axi_rid, m_axi_bid;
  logic [511:0] m_axi_rdata;

  typedef struct packed {
    logic [1:0] t_ready, l_ready, i_ready, w_ready, f_ready, retired;
    logic [1:0] t_valid, l_valid, i_valid, drained;
    logic idle, error, ar, aw, w, r, b;
    logic [31:0] hits, misses, t_hits, l_hits;
    logic [831:0] perf;
  } status_t;
  typedef struct packed {
    status_t s;
    tma_l2_rd_rsp_t [1:0] t;
    l1d_l2_rd_rsp_t [1:0] l;
    idx_l2_rd_rsp_t [1:0] i;
    logic [3:0] arid, awid;
    logic [63:0] araddr, awaddr, strb, error_addr;
    logic [7:0] arlen, awlen;
    logic [2:0] arsize, awsize;
    logic [1:0] arburst, awburst;
    logic [511:0] data;
    logic last, error_wr;
  } result_t;
  result_t o;
  openbpu4_l2_cache #(
    .NUM_CORES(2), .L2_BYTES(131072), .ENABLE_FOLD(Fold), .SHARE_LOOKUPS(1'b1)
  ) dut (
    .abort_i, .data_buffer_i(Device),
    .tma_rd_rsp_ready('1), .l1d_rd_rsp_ready('1), .idx_rd_rsp_ready({2{Fold}}),
    .tma_rd_req_ready(o.s.t_ready), .tma_rd_rsp_valid(o.s.t_valid), .tma_rd_rsp(o.t),
    .l1d_rd_req_ready(o.s.l_ready), .l1d_rd_rsp_valid(o.s.l_valid), .l1d_rd_rsp(o.l),
    .idx_rd_req_ready(o.s.i_ready), .idx_rd_rsp_valid(o.s.i_valid), .idx_rd_rsp(o.i),
    .l1d_wr_req_ready(o.s.w_ready), .fold_wr_ready(o.s.f_ready), .fold_wr_retire(o.s.retired),
    .l2_core_wr_drained_o(o.s.drained), .l2_drained_o(o.s.idle),
    .l2_hit_cnt_o(o.s.hits), .l2_miss_cnt_o(o.s.misses),
    .l2_tma_hit_cnt_o(o.s.t_hits), .l2_l1d_hit_cnt_o(o.s.l_hits),
    .l2_idx_perf_o(o.s.perf), .l2_axi_err_valid_o(o.s.error),
    .l2_axi_err_is_wr_o(o.error_wr), .l2_axi_err_addr_o(o.error_addr),
    .m_axi_arvalid(o.s.ar), .m_axi_arid(o.arid), .m_axi_araddr(o.araddr),
    .m_axi_arlen(o.arlen), .m_axi_arsize(o.arsize), .m_axi_arburst(o.arburst),
    .m_axi_rready(o.s.r), .m_axi_rlast(1'b1), .m_axi_rresp(2'b00),
    .m_axi_awvalid(o.s.aw), .m_axi_awid(o.awid), .m_axi_awaddr(o.awaddr),
    .m_axi_awlen(o.awlen), .m_axi_awsize(o.awsize), .m_axi_awburst(o.awburst),
    .m_axi_wvalid(o.s.w), .m_axi_wdata(o.data), .m_axi_wstrb(o.strb),
    .m_axi_wlast(o.last), .m_axi_bready(o.s.b), .m_axi_bresp(2'b00), .*
  );

  // The address at this edge belongs to the last accepted request, even if all
  // inputs are now idle or a different valid request is blocked by a fill.
  logic known;
  logic [8:0] last_set;
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      known <= 0;
      last_set <= 0;
    end else begin
      assert (!o.s.error);
      assert ($onehot0({o.s.t_ready,o.s.l_ready,o.s.i_ready,o.s.w_ready,o.s.f_ready}));
      if (known) assert (dut.probe_set[0] == last_set) else $fatal(1, "incorrect registered set");
      if (tma_rd_req_valid[0] && o.s.t_ready[0]) begin
        known <= 1;
        last_set <= tma_rd_req[0].line_addr[8:0];
      end
      if (l1d_wr_req_valid[1] && o.s.w_ready[1]) last_set <= l1d_wr_req[1].line_addr[8:0];
      if (tma_rd_req_valid[1] && o.s.t_ready[1]) last_set <= tma_rd_req[1].line_addr[8:0];
      if (idx_rd_req_valid[1] && o.s.i_ready[1]) last_set <= idx_rd_req[1].line_addr[8:0];
    end
  end

  task automatic tick;
    @(negedge clk);
  endtask
  task automatic read0(input int n, input logic [2:0] tag);
    tma_rd_req[0] = {Base + 58'(n),tag};
    tma_rd_req_valid[0] = 1;
    #1;
    assert (o.s.t_ready[0]);
    tick();
    tma_rd_req_valid[0] = 0;
    tma_rd_req[0] = '1;
  endtask
  task automatic beat(input int id);
    m_axi_rvalid = 1;
    m_axi_rid = 4'(id);
    m_axi_rdata = {8{64'd20 + 64'(id)}};
    #1;
    assert (o.s.r);
    tick();
    m_axi_rvalid = 0;
  endtask
  task automatic check_reply(input int id);
    #1;
    assert (o.s.t_valid == 1 && o.t[0] == {3'(id+1),{8{64'd20 + 64'(id)}},1'b0});
    assert (!o.s.i_valid[1] && !o.s.t_ready[1] && !o.s.i_ready[1]);
  endtask

  // Both misses reserve the first empty way. They install on adjacent edges.
  // The second tag must supersede the row forwarded for the first install.
  task automatic same_set;
    localparam int Row = 37;
    localparam logic [57:0] First = Base + 58'(Row), Next = First + 58'd512;
    launch_clear_i = 1;
    tick();
    launch_clear_i = 0;
    read0(Row,1);
    read0(Row+512,2);
    assert (o.s.ar && o.arid == 0);
    tick();
    assert (o.s.ar && o.arid == 1);
    tick();
    beat(0);
    tma_rd_req[1] = {Next,3'd5};
    tma_rd_req_valid[1] = 1;
    #1;
    assert (o.s.t_ready[1] && dut.install && dut.tag_re && !dut.tag_we_any);
    beat(1);
    tma_rd_req_valid[1] = 0;
    tma_rd_req[1] = '1;
    #1;
    assert (o.s.t_valid == 1 && o.t[0] == {3'd1,{8{64'd20}},1'b0});
    assert (dut.install && dut.tag_deferred_q && dut.tag_we_any && !dut.tag_re &&
            dut.tag_addr == 9'(Row) && dut.tag_mask == 1 && dut.tag_wdata == {4{First[57:9]}});
    tick();
    assert (o.s.t_valid == 1 && o.t[0] == {3'd2,{8{64'd21}},1'b0});
    assert (dut.tag_deferred_q && dut.tag_we_any && dut.tag_mask == 1 &&
            dut.tag_wdata == {4{Next[57:9]}} && dut.tag_patch_q[0] && !dut.tag_patch_hit_q[0]);
    assert (dut.read_hit && !dut.alloc) else $fatal(1, "newer tag lost to older patch");
    tick();
    assert (o.s.t_valid == 2 && o.t[1] == {3'd5,{8{64'd21}},1'b0});
    tick();
    assert (o.s.idle && !dut.tag_deferred_q && o.s.misses == 2 && o.s.hits == 1);

    // Exercise each remaining mask bit and re-read every line after all writes.
    for (int w = 1; w < 4; w++) begin
      read0(Row+512*(w+1),3'(w));
      tick();
      assert (o.s.ar && o.arid == 0);
      tick();
      m_axi_rdata = {8{64'd21 + 64'(w)}};
      m_axi_rid = 0;
      m_axi_rvalid = 1;
      tick();
      m_axi_rvalid = 0;
      #1;
      assert (dut.tag_we_any && !dut.tag_re && dut.tag_addr == 9'(Row) &&
              dut.tag_mask == (4'd1 << w)) else $fatal(1, "wrong physical mask");
      tick();
      assert (o.s.t_valid == 1 && o.t[0] == {3'(w),{8{64'd21+64'(w)}},1'b0});
      tick();
    end
    for (int w = 0; w < 4; w++) begin
      read0(Row+512*(w+1),3'(w));
      tick();
      assert (o.s.t_valid == 1 && o.t[0] == {3'(w),{8{64'd21+64'(w)}},1'b0});
    end
    tick();
    assert (o.s.idle && o.s.misses == 5 && o.s.hits == 5);
  endtask

  initial begin
    #10000;
    $fatal(1, "pipeline test timeout");
  end

  initial begin
    localparam int Hot = 11;
    localparam logic [511:0] Seed = {8{64'h1234_5678_cdef_fabc}};
    rst_n = 0;
    launch_clear_i = 0;
    abort_i = 0;
    tma_rd_req_valid = 0;
    l1d_rd_req_valid = 0;
    idx_rd_req_valid = 0;
    l1d_wr_req_valid = 0;
    fold_wr_valid = 0;
    tma_rd_req = '0;
    l1d_rd_req = '0;
    idx_rd_req = '0;
    l1d_wr_req = '0;
    fold_wr_req = '0;
    m_axi_arready = 1;
    m_axi_awready = 1;
    m_axi_wready = 1;
    m_axi_rvalid = 0;
    m_axi_rid = 0;
    m_axi_rdata = 0;
    m_axi_bvalid = 0;
    m_axi_bid = 0;
    repeat (2) tick();
    rst_n = 1;
    assert ($bits(dut.probe_set) == 9);

    // Abort between the client handshake and AR allocation. No bus obligation exists.
    read0(Hot,0);
    abort_i = 1;
    #1;
    assert (!o.s.ar && !o.s.idle && !o.s.t_ready[0]);
    tick();
    assert (o.s.idle && !o.s.ar && !o.s.t_valid[0] && o.s.misses == 0);
    abort_i = 0;
    launch_clear_i = 1;
    tick();
    launch_clear_i = 0;
    tma_rd_req = '0;
    repeat (2) tick();
    assert (o.s.idle && !o.s.ar && !o.s.t_valid[0]);

    // Reuse the canceled tag and install a full line for a later masked update.
    read0(Hot,0);
    tick();
    assert (o.s.ar && o.arid == 0 && o.araddr == Device + 64'(Hot)*64);
    tick();
    m_axi_rdata = Seed;
    m_axi_rvalid = 1;
    tick();
    m_axi_rvalid = 0;
    tick();
    assert (o.s.t_valid == 1 && o.t[0] == {3'd0,Seed,1'b0});
    tick();
    assert (o.s.idle && o.s.misses == 1);

    // The three misses return on consecutive clocks. The store enters with R0,
    // AW/W fire with R1, and B fires with R2. The store cannot update SRAM yet.
    for (int j = 0; j < 3; j++) begin
      read0(20+j,3'(j+1));
      if (j == 0) assert (!o.s.ar);
      if (j != 0) assert (o.s.ar && o.arid == 4'(j-1) && o.araddr == Device + (64'd19 + 64'(j))*64);
    end
    tick();
    assert (o.s.ar && o.arid == 2 && o.araddr == Device + 22*64);
    tick();
    l1d_wr_req_valid[1] = 1;
    l1d_wr_req[1] = {Base + 58'(Hot),512'h5e,64'd1};
    #1;
    assert (o.s.w_ready == 2);
    beat(0);
    l1d_wr_req_valid = 0;
    l1d_wr_req = '1;
    // Offer a new set during the bank conflict. Preserve valid through admission.
    tma_rd_req[1] = {Base + 58'd20,3'd5};
    idx_rd_req[1] = {Base + 58'd20,3'd0};
    tma_rd_req_valid[1] = !Fold;
    idx_rd_req_valid[1] = Fold;
    #1;
    assert (o.s.aw && o.s.w && o.awid == 0 && o.awaddr == Device + 64'(Hot)*64 &&
            o.data == 512'h5e && o.strb == 1 && o.last && !o.s.drained[1]);
    assert (!o.s.t_ready[1] && !o.s.i_ready[1]);
    beat(1);
    check_reply(0);
    m_axi_bvalid = 1;
    #1;
    assert (o.s.b && !o.s.aw && !o.s.w && !o.s.drained[1]);
    beat(2);
    m_axi_bvalid = 0;
    check_reply(1);
    assert (dut.wr_live_q == 0 && !o.s.drained[1] && !o.s.idle)
      else $fatal(1, "early fence after B while the write is blocked");
    tick();
    assert (o.s.t_valid == 1 && o.t[0] == {3'd3,{8{64'd22}},1'b0});
    assert (!o.s.drained[1] && o.s.t_ready[1] == !Fold && o.s.i_ready[1] == Fold);
    tick();
    tma_rd_req_valid = 0;
    idx_rd_req_valid = 0;
    idx_rd_req = '1;
    assert (o.s.drained == 3 && !o.s.idle && !o.s.t_valid[1] && !o.s.i_valid[1]);
    // The replacement and the hot read are consecutive hits at different sets.
    tma_rd_req[1] = {Base + 58'(Hot),3'd6};
    tma_rd_req_valid[1] = 1;
    #1;
    assert (o.s.t_ready == 2);
    tick();
    tma_rd_req_valid = 0;
    tma_rd_req = '0;
    if (Fold) begin
      assert (o.s.i_valid == 2 && o.i[1] == {3'd0,{8{64'd20}},1'b0} && o.s.t_valid == 0);
    end else begin
      assert (o.s.t_valid == 2 && o.t[1] == {3'd5,{8{64'd20}},1'b0} && o.s.i_valid == 0);
    end
    tick();
    assert (o.s.t_valid == 2 && o.t[1] == {3'd6,Seed[511:8],8'h5e,1'b0} && o.s.i_valid == 0);
    tick();
    assert (o.s.idle && o.s.hits == 2 && o.s.misses == 4 && o.s.l_hits == 0);
    same_set();
    $display("PASS tb_l2_shared Fold=%b canceled lookup, held set, post-B fence, consecutive hits, same-set fills, four masks",Fold);
    $finish;
  end
endmodule
