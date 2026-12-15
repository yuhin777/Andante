// Compare observable cache traffic with an ascending-lane byte model.
module tb_l1d_parallel;
  import openbpu4_pkg::*;
  logic clk = 1'b0;
  always #5 clk = !clk;
  logic rst_n, lsu_gmem_req_valid, lsu_gmem_req_ready;
  logic lsu_gmem_rsp_valid, lsu_gmem_rsp_ready;
  lsu_gmem_req_t lsu_gmem_req;
  lsu_gmem_rsp_t lsu_gmem_rsp;
  logic l2_rd_req_valid, l2_rd_req_ready, l2_rd_rsp_valid, l2_rd_rsp_ready;
  l1d_l2_rd_req_t l2_rd_req;
  l1d_l2_rd_rsp_t l2_rd_rsp;
  logic l2_wr_req_valid, l2_wr_req_ready, l2_core_wr_drained_i;
  l1d_l2_wr_req_t l2_wr_req;
  logic fence_req_valid, fence_req_ready, fence_done_o, l1d_drained_o;
  openbpu4_l1d_cache dut (.*);

  // Four different tags in one set exercise all four ways and full-line
  // address comparisons, including lanes with identical low address bits.
  logic [511:0] model [4];
  int trials = 0;

  task automatic tick;
    @(negedge clk);
  endtask

  task automatic exercise(input lsu_gmem_req_t op, input bit stall);
    l1d_l2_wr_req_t writes [4];
    lsu_gmem_rsp_t replies [4];
    int order [4];
    int groups, tag, off;
    groups = 0;
    for (int t = 0; t < 4; t++) begin
      writes[t] = '0;
      replies[t] = '0;
    end
    for (int i = 0; i < 8; i++) begin
      if (op.lane_mask[i]) begin
        tag = int'(op.addr[i][13:12]);
        off = int'(op.addr[i][5:0]);
        if (replies[tag].lane_mask == 0) begin
          order[groups] = tag;
          groups++;
          writes[tag].line_addr = op.addr[i][63:6];
        end
        replies[tag].lane_mask[i] = 1'b1;
        for (int b = 0; b < (1 << op.size[i]); b++) begin
          writes[tag].wstrb[off+b] = 1'b1;
          writes[tag].wdata[8*(off+b) +: 8] = op.wdata[i][8*b +: 8];
          model[tag][8*(off+b) +: 8] = op.wdata[i][8*b +: 8];
        end
      end
    end
    // Read the final image after all overlapping stores have taken effect.
    for (int i = 0; i < 8; i++) begin
      if (op.lane_mask[i]) begin
        tag = int'(op.addr[i][13:12]);
        off = int'(op.addr[i][5:0]);
        for (int b = 0; b < (1 << op.size[i]); b++) begin
          replies[tag].rdata[i][8*b +: 8] = model[tag][8*(off+b) +: 8];
        end
      end
    end

    lsu_gmem_req = op;
    lsu_gmem_req_valid = 1'b1;
    l2_wr_req_ready = !stall;
    #1;
    if (!lsu_gmem_req_ready) $fatal(1, "trial %0d: store admission", trials);
    tick();
    lsu_gmem_req_valid = 1'b0;
    lsu_gmem_req = '0;
    if (stall) begin
      repeat (groups) begin
        if (!l2_wr_req_valid || l2_wr_req !== writes[order[0]])
          $fatal(1, "trial %0d: stalled head", trials);
        tick();
      end
      l2_wr_req_ready = 1'b1;
    end
    for (int g = 0; g < groups; g++) begin
      if (!l2_wr_req_valid || l2_wr_req !== writes[order[g]])
        $fatal(1, "trial %0d: write group %0d got %h want %h", trials, g,
               l2_wr_req, writes[order[g]]);
      tick();
    end
    if (!l1d_drained_o) $fatal(1, "trial %0d: extra store traffic", trials);

    lsu_gmem_req = op;
    lsu_gmem_req.is_write = 1'b0;
    lsu_gmem_req_valid = 1'b1;
    lsu_gmem_rsp_ready = !stall;
    #1;
    if (!lsu_gmem_req_ready) $fatal(1, "trial %0d: load admission", trials);
    tick();
    lsu_gmem_req_valid = 1'b0;
    lsu_gmem_req = '0;
    if (stall) begin
      if (!lsu_gmem_rsp_valid || lsu_gmem_rsp !== replies[order[0]])
        $fatal(1, "trial %0d: stalled hit", trials);
      tick();
      lsu_gmem_rsp_ready = 1'b1;
    end
    for (int g = 0; g < groups; g++) begin
      if (!lsu_gmem_rsp_valid || lsu_gmem_rsp !== replies[order[g]])
        $fatal(1, "trial %0d: load group %0d got %h want %h", trials, g,
               lsu_gmem_rsp, replies[order[g]]);
      tick();
    end
    if (!l1d_drained_o) $fatal(1, "trial %0d: extra load traffic", trials);

    // Probe every byte of the first group, including unstrobed neighbors.
    lsu_gmem_req.lane_mask = '1;
    lsu_gmem_req.size = '1;
    for (int i = 0; i < 8; i++) begin
      lsu_gmem_req.addr[i] = {writes[order[0]].line_addr, 3'(i), 3'b0};
    end
    lsu_gmem_req_valid = 1'b1;
    tick();
    lsu_gmem_req_valid = 1'b0;
    if (!lsu_gmem_rsp_valid || lsu_gmem_rsp !== {8'hff, model[order[0]]})
      $fatal(1, "trial %0d: resident line mismatch", trials);
    tick();
    trials++;
  endtask

  initial begin
    #500000;
    $fatal(1, "L1D steering timeout");
  end

  initial begin
    lsu_gmem_req_t op;
    rst_n = 1'b0;
    lsu_gmem_req_valid = 1'b0;
    lsu_gmem_req = '0;
    lsu_gmem_rsp_ready = 1'b1;
    l2_rd_req_ready = 1'b1;
    l2_rd_rsp_valid = 1'b0;
    l2_rd_rsp = '0;
    l2_wr_req_ready = 1'b1;
    l2_core_wr_drained_i = 1'b1;
    fence_req_valid = 1'b0;
    repeat (2) tick();
    rst_n = 1'b1;

    for (int t = 0; t < 4; t++) begin
      lsu_gmem_req_valid = 1'b1;
      lsu_gmem_req.lane_mask = '1;
      for (int i = 0; i < 8; i++) begin
        model[t][64*i +: 64] = {$urandom, $urandom};
        lsu_gmem_req.addr[i] = DdrBase + (64'(t) << 12) + 64'(i)*8;
        lsu_gmem_req.size[i] = 2'd3;
      end
      tick();
      lsu_gmem_req_valid = 1'b0;
      if (!l2_rd_req_valid || l2_rd_req.line_addr != lsu_gmem_req.addr[0][63:6])
        $fatal(1, "expected cold miss");
      tick();
      l2_rd_rsp_valid = 1'b1;
      l2_rd_rsp.data = model[t];
      tick();
      l2_rd_rsp_valid = 1'b0;
      if (!lsu_gmem_rsp_valid || lsu_gmem_rsp !== {8'hff, model[t]})
        $fatal(1, "refill data mismatch");
      tick();
    end

    // Every legal offset at every width on every lane, including byte 63.
    for (int i = 0; i < 8; i++) begin
      for (int s = 0; s < 4; s++) begin
        for (int b = 0; b < 64; b += 1 << s) begin
          op = '0;
          op.is_write = 1'b1;
          op.lane_mask = 8'b1 << i;
          op.addr[i] = DdrBase + 64'(b);
          op.size[i] = 2'(s);
          op.wdata[i] = {$urandom, $urandom};
          exercise(op, 1'b0);
        end
      end
    end

    // Bias collisions toward a single doubleword, then scatter across ways.
    for (int n = 0; n < 1024; n++) begin
      op = '0;
      op.is_write = 1'b1;
      op.lane_mask = n[0] ? 8'hff : 8'($urandom_range(255, 1));
      for (int i = 0; i < 8; i++) begin
        logic [5:0] off;
        logic [1:0] tag;
        tag = n[2] ? 2'($urandom) : 2'(n >> 3);
        off = n[1] ? 6'($urandom) : {n[5:3], 3'($urandom)};
        op.size[i] = 2'($urandom);
        off = (off >> op.size[i]) << op.size[i];
        op.addr[i] = DdrBase + {50'b0, tag, 6'b0, off};
        op.wdata[i] = {$urandom, $urandom};
      end
      exercise(op, n[3]);
    end
    $display("PASS tb_l1d_parallel (%0d store/load pairs)", trials);
    $finish;
  end
endmodule
