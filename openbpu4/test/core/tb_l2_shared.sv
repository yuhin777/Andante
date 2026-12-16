// Two-core differential test. Each core owns its source credits.
// Requests stay asserted through their acceptance edge. Every reader drains.
module tb_l2_shared #(parameter bit Fold = 1'b1);
  import openbpu4_pkg::*;
  localparam logic [57:0] Base = DdrBase[63:6];
  localparam logic [63:0] Device = 64'h2_4000_0000;
  logic clk = 0;
  always #20 clk = !clk;
  logic rst_n, launch_clear_i;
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
  result_t o [2];
  for (genvar a = 0; a < 2; a++) begin : gen_arm
    openbpu4_l2_cache #(
      .NUM_CORES(2), .L2_BYTES(131072), .ENABLE_FOLD(Fold), .SHARE_LOOKUPS(a == 1)
    ) dut (
      .abort_i(1'b0), .data_buffer_i(Device),
      .tma_rd_rsp_ready('1), .l1d_rd_rsp_ready('1), .idx_rd_rsp_ready({2{Fold}}),
      .tma_rd_req_ready(o[a].s.t_ready), .tma_rd_rsp_valid(o[a].s.t_valid), .tma_rd_rsp(o[a].t),
      .l1d_rd_req_ready(o[a].s.l_ready), .l1d_rd_rsp_valid(o[a].s.l_valid), .l1d_rd_rsp(o[a].l),
      .idx_rd_req_ready(o[a].s.i_ready), .idx_rd_rsp_valid(o[a].s.i_valid), .idx_rd_rsp(o[a].i),
      .l1d_wr_req_ready(o[a].s.w_ready), .fold_wr_ready(o[a].s.f_ready), .fold_wr_retire(o[a].s.retired),
      .l2_core_wr_drained_o(o[a].s.drained), .l2_drained_o(o[a].s.idle),
      .l2_hit_cnt_o(o[a].s.hits), .l2_miss_cnt_o(o[a].s.misses),
      .l2_tma_hit_cnt_o(o[a].s.t_hits), .l2_l1d_hit_cnt_o(o[a].s.l_hits),
      .l2_idx_perf_o(o[a].s.perf), .l2_axi_err_valid_o(o[a].s.error),
      .l2_axi_err_is_wr_o(o[a].error_wr), .l2_axi_err_addr_o(o[a].error_addr),
      .m_axi_arvalid(o[a].s.ar), .m_axi_arid(o[a].arid), .m_axi_araddr(o[a].araddr),
      .m_axi_arlen(o[a].arlen), .m_axi_arsize(o[a].arsize), .m_axi_arburst(o[a].arburst),
      .m_axi_rready(o[a].s.r), .m_axi_rlast(1'b1), .m_axi_rresp(2'b00),
      .m_axi_awvalid(o[a].s.aw), .m_axi_awid(o[a].awid), .m_axi_awaddr(o[a].awaddr),
      .m_axi_awlen(o[a].awlen), .m_axi_awsize(o[a].awsize), .m_axi_awburst(o[a].awburst),
      .m_axi_wvalid(o[a].s.w), .m_axi_wdata(o[a].data), .m_axi_wstrb(o[a].strb),
      .m_axi_wlast(o[a].last), .m_axi_bready(o[a].s.b), .m_axi_bresp(2'b00), .*
    );
  end

  // A functional comparison alone cannot detect a lost idle hold.
  assert property (@(posedge clk) disable iff (!rst_n)
      $past(rst_n) && !(|{tma_rd_req_valid, l1d_rd_req_valid, idx_rd_req_valid,
                          l1d_wr_req_valid, fold_wr_valid})
      |-> $stable(gen_arm[1].dut.probe_set)) else $fatal(1, "idle tag set changed");

  logic [1:0][7:0] t_busy;
  logic [1:0] l_busy, i_busy;
  logic [15:0] pending;
  logic [63:0] address [16];
  status_t sampled;
  always_ff @(posedge clk) begin
    sampled <= o[0].s;
    if (!rst_n || launch_clear_i) begin
      t_busy <= '0;
      l_busy <= '0;
      i_busy <= '0;
      pending <= '0;
    end else begin
      assert (o[0].s === o[1].s) else $fatal(1, "control mismatch at %0t", $time);
      assert (!o[0].s.error);
      if (o[0].s.ar)
        assert ({o[0].arid,o[0].araddr,o[0].arlen,o[0].arsize,o[0].arburst} ===
                {o[1].arid,o[1].araddr,o[1].arlen,o[1].arsize,o[1].arburst});
      if (o[0].s.aw)
        assert ({o[0].awid,o[0].awaddr,o[0].awlen,o[0].awsize,o[0].awburst} ===
                {o[1].awid,o[1].awaddr,o[1].awlen,o[1].awsize,o[1].awburst});
      if (o[0].s.w)
        assert ({o[0].data,o[0].strb,o[0].last} === {o[1].data,o[1].strb,o[1].last});
      if (o[0].s.ar && m_axi_arready) begin
        assert (!pending[o[0].arid]);
        pending[o[0].arid] <= 1'b1;
        address[o[0].arid] <= o[0].araddr;
      end
      if (m_axi_rvalid) begin
        assert (pending[m_axi_rid] && o[0].s.r);
        pending[m_axi_rid] <= 1'b0;
      end
      for (int c = 0; c < 2; c++) begin
        if (tma_rd_req_valid[c]) assert (!t_busy[c][tma_rd_req[c].burst_tag]);
        if (l1d_rd_req_valid[c]) assert (!l_busy[c]);
        if (idx_rd_req_valid[c]) assert (!i_busy[c] && !fold_wr_valid[c]);
        if (o[0].s.t_ready[c]) t_busy[c][tma_rd_req[c].burst_tag] <= 1'b1;
        if (o[0].s.l_ready[c]) l_busy[c] <= 1'b1;
        if (o[0].s.i_ready[c]) i_busy[c] <= 1'b1;
        if (o[0].s.t_valid[c]) begin
          assert (o[0].t[c] === o[1].t[c] && t_busy[c][o[0].t[c].burst_tag]);
          t_busy[c][o[0].t[c].burst_tag] <= 1'b0;
        end
        if (o[0].s.l_valid[c]) begin
          assert (o[0].l[c] === o[1].l[c] && l_busy[c]);
          l_busy[c] <= 1'b0;
        end
        if (o[0].s.i_valid[c]) begin
          assert (o[0].i[c] === o[1].i[c] && i_busy[c]);
          i_busy[c] <= 1'b0;
        end
      end
    end
  end

  task automatic tick;
    @(negedge clk);
    tma_rd_req_valid &= ~sampled.t_ready;
    l1d_rd_req_valid &= ~sampled.l_ready;
    idx_rd_req_valid &= ~sampled.i_ready;
    l1d_wr_req_valid &= ~sampled.w_ready;
    fold_wr_valid &= ~sampled.f_ready;
    m_axi_rvalid = 0;
    m_axi_bvalid = 0;
  endtask
  task automatic tma(input int c, input int line, input int tag);
    tma_rd_req[c] = {Base + 58'(line), 3'(tag)};
    tma_rd_req_valid[c] = 1;
  endtask
  task automatic l1d(input int c, input int line);
    l1d_rd_req[c].line_addr = Base + 58'(line);
    l1d_rd_req_valid[c] = 1;
  endtask
  task automatic idx(input int c, input int line);
    idx_rd_req[c] = {Base + 58'(line), 3'd0};
    idx_rd_req_valid[c] = 1;
  endtask
  task automatic reply;
    assert (|pending);
    for (int i = 0; i < 16; i++) if (pending[i]) m_axi_rid = 4'(i);
    m_axi_rdata = {8{address[m_axi_rid]}};
    m_axi_rvalid = 1;
  endtask
  task automatic drain;
    #1;
    while (!o[0].s.idle || |{tma_rd_req_valid, l1d_rd_req_valid, idx_rd_req_valid}) begin
      if (|pending) reply();
      tick();
    end
    assert (!(|{t_busy, l_busy, i_busy, pending}));
  endtask
  task automatic restart;
    drain();
    launch_clear_i = 1;
    tick();
    launch_clear_i = 0;
  endtask
  task automatic expect_idx(input int c, input int line);
    #1;
    assert (o[0].s.i_ready[c]);
    tick();
    assert (o[0].s.i_valid[c] && o[0].i[c].data == {8{Device + 64'(line)*64'd64}});
  endtask

  initial begin
    #100000;
    $fatal(1, "shared lookup test timeout");
  end
  initial begin
    rst_n = 0;
    launch_clear_i = 0;
    tma_rd_req_valid = 0;
    l1d_rd_req_valid = 0;
    idx_rd_req_valid = 0;
    fold_wr_valid = 0;
    l1d_wr_req_valid = 0;
    tma_rd_req = '0;
    l1d_rd_req = '0;
    idx_rd_req = '0;
    l1d_wr_req = '0;
    fold_wr_req = '0;
    m_axi_arready = 1;
    m_axi_awready = 0;
    m_axi_wready = 0;
    m_axi_rvalid = 0;
    m_axi_bvalid = 0;
    m_axi_rid = 0;
    m_axi_bid = 0;
    m_axi_rdata = '0;
    repeat (2) tick();
    rst_n = 1;
    if (Fold) check_folded();
    else check_native();
    $finish;
  end

  task automatic check_native;
    // An idle input can change even when no read is offered.
    tma(0, 513, 0);
    drain();
    l1d(0, 1);
    drain();
    l1d(1, 2);
    drain();
    tma_rd_req[0].line_addr = Base + 58'd20;
    l1d_rd_req[1].line_addr = Base + 58'd30;
    tick();

    // All TMA tags are live. Both independent L1D hits can bypass
    // the full miss table on consecutive edges.
    for (int n = 0; n < 16; n++) begin
      tma(n%2, 32+n, n/2);
      tick();
    end
    tick();
    assert (&pending);
    l1d(0, 1);
    l1d(1, 2);
    repeat (2) begin
      tick();
      assert ($onehot(sampled.l_ready) && sampled.l_ready == o[0].s.l_valid);
    end
    drain();

    // Wake the late write lookup on each core. Reuse the line on the
    // first legal edge after the B response and check the byte strobes.
    for (int c = 0; c < 2; c++) begin
      l1d_wr_req[c] = {Base + 58'(c) + 58'd1, {64{8'h5a}}, 64'hff};
      l1d_wr_req_valid[c] = 1;
      tick();
      assert (sampled.w_ready[c]);
      m_axi_bid = o[0].awid;
      m_axi_awready = 1;
      m_axi_wready = 1;
      tick();
      assert (sampled.aw && sampled.w);
      tma(c, c+1, 7);
      m_axi_bvalid = 1;
      tick();
      assert (!sampled.t_ready[c]);
      tick();
      assert (sampled.t_ready[c] && o[0].s.t_valid[c]);
      assert (o[0].t[c].data == {{7{Device + (64'(c) + 64'd1)*64'd64}}, {8{8'h5a}}});
      drain();
    end
    $display("PASS tb_l2_shared Native idle reuse, full miss table and masked write hits");
  endtask

  task automatic check_folded;
    logic [3:0] first, second;
    for (int c = 0; c < 2; c++) begin
      restart();
      // Install a different tag first. The next two lines have equal
      // upper tags, but occupy different ways in sets one and two.
      idx(c, 513);
      drain();
      idx(c, 1);
      drain();
      // Keep the same tag and change only the set. Unqualified payloads
      // can change during idle. On the next edge a lookup must use the
      // new request even if the previous address also hits.
      idx(c, 2);
      drain();
      for (int idle = 0; idle < 4; idle++) begin
        tma_rd_req[c] = {Base + 58'd40 + 58'(idle), 3'd0};
        l1d_rd_req[c] = {Base + 58'd50 + 58'(idle)};
        idx_rd_req[c] = {Base + 58'd60 + 58'(idle), 3'd0};
        tick();
      end
      assert (!(|{sampled.t_ready, sampled.l_ready, sampled.i_ready}));
      idx(c, 1);
      expect_idx(c, 1);
      drain();

      // Prime the rotation with an L1D hit. Reuse first the borrowed
      // probe (3+0), then the fifth probe (3+2), in either direction.
      for (int peer = 0; peer < 2; peer++) begin
        for (int line = 2; line >= 1; line--) begin
          l1d(c, 3-line);
          drain();
          tma(c, 31, 0);
          l1d(c, 32);
          idx(c, line);
          if (peer == 1) begin
            tma(1-c, 33, 0);
            l1d(1-c, 34);
          end
          expect_idx(c, line);
          drain();
        end
      end

      restart();
      idx(c, 1);
      drain();
      // Seven outstanding TMA reads here, eight on the peer, plus its
      // L1D. Four credits remain, distributed 3+1. The borrowed IDX probe
      // must find the only hit even though all sixteen IDs are occupied.
      for (int i = 0; i < 15; i++) begin
        tma(i < 7 ? c : 1-c, 10+i, i < 7 ? i : i-7);
        tick();
        assert (|sampled.t_ready);
      end
      l1d(1-c, 25);
      tick();
      tick();
      assert (&pending);
      tma(c, 26, 7);
      l1d(c, 27);
      idx(c, 1);
      idx(1-c, 28);
      expect_idx(c, 1);
      reply();
      tick();
      assert (!(|{sampled.t_ready, sampled.l_ready, sampled.i_ready}));
      tick();
      assert (!(|{sampled.t_ready, sampled.l_ready, sampled.i_ready}));
      tick();
      assert (|{sampled.t_ready, sampled.l_ready, sampled.i_ready});
      drain();

      // Select the third reader with six offers. An ordinary hit primes
      // the rotation just before this core's write and IDX positions.
      l1d(c, 1);
      drain();
      for (int k = 0; k < 2; k++) begin
        tma(k, 10+k, 0);
        l1d(k, 12+k);
        idx(k, k == c ? 1 : 14);
      end
      expect_idx(c, 1);
      drain();

      // Five simultaneous offers can coexist with fifteen live misses.
      // The overflow reader takes the last slot, blocking four misses.
      for (int i = 0; i < 14; i++) begin
        tma(i%2, 40+i, i/2);
        tick();
      end
      l1d(1-c, 54);
      tick();
      l1d(c, 1);
      tick();
      tick();
      assert ($countones(pending) == 15);
      tma(c, 55, 7);
      tma(1-c, 56, 7);
      l1d(c, 57);
      idx(c, 58);
      idx(1-c, 59);
      tick();
      assert (sampled.i_ready[c]);
      tick();
      assert (&pending && !(|{sampled.t_ready, sampled.l_ready, sampled.i_ready}));
      drain();
    end

    // Two TMA tags on a single line need separate fill grants. A blocked
    // third waiter retries on the first eligible edge after both grants.
    restart();
    tma(0, 70, 0);
    tick();
    tma(0, 70, 1);
    tick();
    assert (sampled.t_ready[0]);
    idx(0, 70);
    reply();
    tick();
    assert (!sampled.i_ready[0]);
    tick();
    assert (!sampled.i_ready[0] && o[0].s.t_valid[0] && o[0].t[0].burst_tag == 0);
    tick();
    assert (!sampled.i_ready[0] && o[0].s.t_valid[0] && o[0].t[0].burst_tag == 1);
    expect_idx(0, 70);
    drain();

    // Two writers hit different resident lines. Split AW/W in opposite
    // directions and retire in reverse order. RAW waits through the B edge.
    idx(1, 71);
    drain();
    l1d_wr_req[0] = {Base + 58'd70, {64{8'h5a}}, 64'hff};
    fold_wr_req[1] = {Base + 58'd71, {64{8'ha5}}, 64'hffff_ffff_ffff_ffff};
    l1d_wr_req_valid = 1;
    fold_wr_valid = 2;
    tick();
    assert (sampled.w_ready == 1);
    tick();
    assert (sampled.f_ready == 2);
    first = o[0].awid;
    m_axi_wready = 1;
    tick();
    assert (o[0].s.aw && !o[0].s.w);
    m_axi_wready = 0;
    m_axi_awready = 1;
    tick();
    second = o[0].awid;
    assert (first != second);
    tick();
    assert (!o[0].s.aw && o[0].s.w);
    m_axi_wready = 1;
    tick();
    idx(0, 70);
    tma(1, 71, 7);
    m_axi_bvalid = 1;
    m_axi_bid = second;
    tick();
    assert (sampled.retired == 2 && !(|{sampled.i_ready, sampled.t_ready}));
    m_axi_bvalid = 1;
    m_axi_bid = first;
    tick();
    assert (sampled.t_ready == 2 && !sampled.i_ready[0]);
    assert (o[0].s.t_valid[1] && o[0].t[1].data == {64{8'ha5}});
    tick();
    assert (sampled.i_ready == 1 && o[0].s.i_valid[0]);
    assert (o[0].i[0].data == {{7{Device + 64'd4480}}, {8{8'h5a}}});
    drain();
    $display("PASS tb_l2_shared: idle reuse, 3+0, 3+1, 3+2, 3+3, 16 IDs, fill retries, split writes");
  endtask
endmodule
