// Compare every grant edge with a serial byte-addressed model. Keep each
// unaccepted request stable, including while a previous LSU group replays.
module tb_smem_parallel import openbpu4_pkg::*; #(parameter bit ENABLE_IDX = 1'b0) ();
  logic clk = 1'b0;
  always #5 clk = !clk;
  logic rst_n;
  logic tc_smem_rd_req_valid, tc_smem_rd_req_ready, tc_smem_rd_rsp_valid, tc_smem_rd_rsp_ready;
  tc_smem_rd_req_t tc_smem_rd_req;
  tc_smem_rd_rsp_t tc_smem_rd_rsp;
  logic dxa_smem_wr_valid, dxa_smem_wr_ready, dxa_smem_wr_ack_valid;
  logic [8:0] dxa_smem_wr_row;
  logic [1023:0] dxa_smem_wr_data;
  logic [1:0] dxa_smem_wr_tag, dxa_smem_wr_ack_tag;
  logic idx_smem_rd_req_valid, idx_smem_rd_req_ready, idx_smem_rd_rsp_valid;
  logic [8:0] idx_smem_rd_req;
  logic [1023:0] idx_smem_rd_rsp;
  logic idx_smem_wr_valid, idx_smem_wr_ready, idx_smem_wr_ack_valid, idx_store_o;
  idx_smem_wr_req_t idx_smem_wr;
  logic lsu_smem_req_valid, lsu_smem_req_ready, lsu_smem_rsp_valid, lsu_smem_rsp_ready;
  lsu_smem_req_t lsu_smem_req;
  lsu_smem_rsp_t lsu_smem_rsp;
  logic smem_lsu_wr_drained_o, smem_drained_o;
  openbpu4_smem_fabric #(.ENABLE_IDX(ENABLE_IDX)) dut (.*);

  logic [1023:0] mem [512];
  lsu_smem_req_t pending;
  lsu_smem_rsp_t reply;

  task automatic check_edge(input int cycle);
    logic tc, dx, ir, iw, dx_ready, ir_ready, iw_ready, space, ready;
    logic [31:0] rd, wr;
    logic [31:0][8:0] ra, wa;
    logic [31:0][3:0] be;
    logic [31:0][31:0] wd;
    logic [7:0] grant;
    lsu_smem_req_t req;
    #1;
    tc = tc_smem_rd_req_valid;
    dx_ready = !tc || dxa_smem_wr_row != tc_smem_rd_req.line;
    dx = dx_ready && dxa_smem_wr_valid;
    ir_ready = ENABLE_IDX && !tc && !(dx && dxa_smem_wr_row == idx_smem_rd_req);
    iw_ready = ENABLE_IDX && !dx && !(tc && tc_smem_rd_req.line == idx_smem_wr.row);
    ir = ir_ready && idx_smem_rd_req_valid;
    iw = iw_ready && idx_smem_wr_valid;
    space = reply.lane_mask == '0 || lsu_smem_rsp_ready;
    ready = pending.lane_mask == '0 && space;
    if ({tc_smem_rd_req_ready, dxa_smem_wr_ready, idx_smem_rd_req_ready,
         idx_smem_wr_ready, idx_store_o, lsu_smem_req_ready} !==
        {1'b1, dx_ready, ir_ready, iw_ready, iw, ready})
      $fatal(1, "cycle %0d request handshake", cycle);
    if (smem_lsu_wr_drained_o !== !((pending.is_write && |pending.lane_mask) ||
                                   (lsu_smem_req_valid && lsu_smem_req.is_write)))
      $fatal(1, "cycle %0d store drain", cycle);

    rd = {32{tc || ir}};
    ra = {32{tc ? tc_smem_rd_req.line : idx_smem_rd_req}};
    wr = {32{dx || iw}};
    wa = {32{dx ? dxa_smem_wr_row : idx_smem_wr.row}};
    be = {128{dx || iw}};
    wd = dx ? dxa_smem_wr_data : idx_smem_wr.data;
    req = ready && lsu_smem_req_valid ? lsu_smem_req : pending;
    if (space) reply = '0;
    grant = '0;
    for (int i = 0; i < 8; i++) begin
      int addr, len;
      logic [8:0] row;
      logic ok;
      addr = int'(req.addr[i]);
      len = 1 << req.size[i];
      row = req.addr[i][15:7];
      ok = req.lane_mask[i] && (req.is_write || space);
      // Probe every byte before reserving any part of the lane. A deferred
      // store retains precedence over any later intersecting byte interval.
      for (int j = 0; j < i; j++) begin
        int lo, hi;
        lo = int'(req.addr[j]);
        hi = lo + (1 << req.size[j]);
        if (req.is_write && req.lane_mask[j] && !grant[j] && addr < hi && lo < addr + len)
          ok = 1'b0;
      end
      for (int k = 0; k < len; k++) begin
        int b;
        b = ((addr + k) >> 2) & 31;
        if (req.is_write) begin
          if ((rd[b] && ra[b] == row) ||
              (wr[b] && (wa[b] != row || be[b][(addr+k) & 3]))) ok = 1'b0;
        end else if ((wr[b] && wa[b] == row) || (rd[b] && ra[b] != row) || tc || ir)
          ok = 1'b0;
      end
      if (ok) begin
        grant[i] = 1'b1;
        for (int k = 0; k < len; k++) begin
          int b, by;
          b = ((addr + k) >> 2) & 31;
          by = (addr + k) & 3;
          if (req.is_write) begin
            wr[b] = 1'b1;
            wa[b] = row;
            be[b][by] = 1'b1;
            wd[b][8*by+:8] = req.wdata[i][8*k+:8];
          end else begin
            rd[b] = 1'b1;
            ra[b] = row;
            reply.lane_mask[i] = 1'b1;
            reply.rdata[i][8*k+:8] = mem[row][8*((addr+k) & 127)+:8];
          end
        end
      end
    end
    pending = req;
    pending.lane_mask = req.lane_mask & ~grant;
    if (dut.granted !== grant || dut.read_enable !== rd || dut.write_enable !== wr)
      $fatal(1, "cycle %0d grants %h/%h, reads %h/%h, writes %h/%h", cycle,
             dut.granted, grant, dut.read_enable, rd, dut.write_enable, wr);
    for (int b = 0; b < 32; b++) begin
      if ((rd[b] && dut.read_addr[b] !== ra[b]) ||
          (wr[b] && (dut.write_addr[b] !== wa[b] || dut.write_byte_mask[b] !== be[b])))
        $fatal(1, "cycle %0d bank %0d address or mask", cycle, b);
      for (int k = 0; k < 4; k++) begin
        if (be[b][k]) begin
          if (dut.write_data[b][8*k+:8] !== wd[b][8*k+:8])
            $fatal(1, "cycle %0d bank %0d byte %0d data", cycle, b, k);
          mem[wa[b]][32*b+8*k+:8] = wd[b][8*k+:8];
        end
      end
    end
    @(negedge clk);
    if ({tc_smem_rd_rsp_valid, dxa_smem_wr_ack_valid, idx_smem_rd_rsp_valid,
         idx_smem_wr_ack_valid, lsu_smem_rsp_valid} !== {tc, dx, ir, iw, |reply.lane_mask} ||
        (tc && tc_smem_rd_rsp !== {mem[tc_smem_rd_req.line], tc_smem_rd_req.tag}) ||
        (dx && dxa_smem_wr_ack_tag !== dxa_smem_wr_tag) ||
        (ir && idx_smem_rd_rsp !== mem[idx_smem_rd_req]) ||
        (lsu_smem_rsp_valid && lsu_smem_rsp !== reply))
      $fatal(1, "cycle %0d response or ACK, LSU mask %h/%h", cycle,
             lsu_smem_rsp.lane_mask, reply.lane_mask);
    if (smem_drained_o !== !(tc || dx || ir || iw || |reply.lane_mask || |pending.lane_mask))
      $fatal(1, "cycle %0d fabric drain", cycle);
    tc_smem_rd_req_valid = 1'b0;
    if (dx) dxa_smem_wr_valid = 1'b0;
    if (iw) idx_smem_wr_valid = 1'b0;
    if (ir) idx_smem_rd_req_valid = 1'b0;
    if (ready) lsu_smem_req_valid = 1'b0;
  endtask

  task automatic random_requests();
    logic [3:0] group;
    group = 4'($urandom);
    lsu_smem_rsp_ready = $urandom_range(3) != 0;
    tc_smem_rd_req_valid = $urandom_range(3) == 0;
    tc_smem_rd_req = {9'($urandom_range(3)), 5'($urandom)};
    if (!dxa_smem_wr_valid) begin
      dxa_smem_wr_valid = $urandom_range(3) == 0;
      dxa_smem_wr_row = 9'($urandom_range(3));
      dxa_smem_wr_tag = 2'($urandom);
      for (int b = 0; b < 32; b++) dxa_smem_wr_data[32*b+:32] = $urandom;
    end
    if (ENABLE_IDX && !idx_smem_rd_req_valid && !idx_smem_wr_valid) begin
      idx_smem_rd_req_valid = $urandom_range(4) == 0;
      idx_smem_wr_valid = !idx_smem_rd_req_valid && $urandom_range(4) == 0;
      idx_smem_rd_req = 9'($urandom_range(3));
      idx_smem_wr.row = 9'($urandom_range(3));
      for (int b = 0; b < 32; b++) idx_smem_wr.data[32*b+:32] = $urandom;
    end
    if (!lsu_smem_req_valid) begin
      lsu_smem_req_valid = 1'b1;
      lsu_smem_req.is_write = 1'($urandom);
      lsu_smem_req.lane_mask = 8'($urandom) | 8'h01;
      for (int i = 0; i < 8; i++) begin
        logic [15:0] addr;
        addr = {9'($urandom_range(3)), group, 3'($urandom)};
        if ($urandom_range(3) == 0) addr = 16'($urandom);
        lsu_smem_req.size[i] = 2'($urandom);
        lsu_smem_req.addr[i] = addr & (16'hffff << lsu_smem_req.size[i]);
        lsu_smem_req.wdata[i] = {$urandom, $urandom};
      end
    end
  endtask

  localparam int RandomEnd = 532 + 5000;
  localparam int Readback = RandomEnd + 32;
  initial begin
    rst_n = 1'b0;
    tc_smem_rd_rsp_ready = 1'b1;
    tc_smem_rd_req_valid = 1'b0;
    tc_smem_rd_req = '0;
    dxa_smem_wr_valid = 1'b0;
    dxa_smem_wr_row = '0;
    dxa_smem_wr_data = '0;
    dxa_smem_wr_tag = '0;
    idx_smem_rd_req_valid = 1'b0;
    idx_smem_rd_req = '0;
    idx_smem_wr_valid = 1'b0;
    idx_smem_wr = '0;
    lsu_smem_rsp_ready = 1'b1;
    lsu_smem_req_valid = 1'b0;
    lsu_smem_req = '0;
    pending = '0;
    reply = '0;
    repeat (2) @(negedge clk);
    rst_n = 1'b1;
    for (int c = 0; c <= Readback + 512; c++) begin
      lsu_smem_rsp_ready = 1'b1;
      if (c < 512) begin
        dxa_smem_wr_valid = 1'b1;
        dxa_smem_wr_row = c[8:0];
        for (int b = 0; b < 32; b++) dxa_smem_wr_data[32*b+:32] = $urandom;
      end else if (c >= 532 && c < RandomEnd) random_requests();
      else if (c >= Readback && c < Readback + 512) begin
        if (c == Readback && !smem_drained_o) $fatal(1, "failed to drain");
        tc_smem_rd_req_valid = 1'b1;
        tc_smem_rd_req.line = 9'(c - Readback);
      end else case (c)
        512: begin
          // Bank 1 blocks lane 1's pair. Lane 2 must not get ahead of it
          // at byte 0. Lane 3 can use bank 0 at a different row immediately.
          lsu_smem_req_valid = 1'b1;
          lsu_smem_req.is_write = 1'b1;
          lsu_smem_req.lane_mask = 8'hff;
          lsu_smem_req.addr = {16'd11, 16'd10, 16'd9, 16'd8, 16'd256, 16'd0, 16'd0, 16'd132};
          lsu_smem_req.size = {8'd0, 2'd2, 2'd0, 2'd3, 2'd2};
          for (int i = 0; i < 8; i++) lsu_smem_req.wdata[i] = {$urandom, $urandom};
        end
        515: begin
          // Broadcast the pair and one subword. Hold this reply over TC
          // reads, then replace it with the replayed different-row load.
          lsu_smem_req_valid = 1'b1;
          lsu_smem_req.is_write = 1'b0;
          lsu_smem_req.lane_mask = 8'h0f;
          lsu_smem_req.addr = {64'd0, 16'd128, 16'd6, 16'd0, 16'd0};
          lsu_smem_req.size = {8'd0, 2'd3, 2'd1, 2'd3, 2'd3};
        end
        516, 517: begin
          lsu_smem_rsp_ready = 1'b0;
          tc_smem_rd_req_valid = 1'b1;
          tc_smem_rd_req.line = c[8:0];
        end
        519: begin
          // A DXA request losing to TC releases the port to IDX.
          tc_smem_rd_req_valid = 1'b1;
          tc_smem_rd_req.line = 9'd2;
          dxa_smem_wr_valid = 1'b1;
          dxa_smem_wr_row = 9'd2;
          idx_smem_wr_valid = ENABLE_IDX;
          idx_smem_wr.row = 9'd3;
          idx_smem_wr.data = '1;
        end
        520: begin
          idx_smem_rd_req_valid = ENABLE_IDX;
          idx_smem_rd_req = 9'd2;
        end
        522: begin
          // Suppress just the first contender with TC. All remaining
          // doublewords, including banks 30 and 31, must issue together.
          tc_smem_rd_req_valid = 1'b1;
          tc_smem_rd_req.line = 9'd0;
          lsu_smem_req_valid = 1'b1;
          lsu_smem_req.is_write = 1'b1;
          lsu_smem_req.lane_mask = '1;
          lsu_smem_req.size = '1;
          for (int i = 0; i < 8; i++) lsu_smem_req.addr[i] = 16'(192 + 8*i);
          lsu_smem_req.addr[0] = 16'd72;
        end
        default: ;
      endcase
      check_edge(c);
    end
    if (!smem_drained_o) $fatal(1, "final response did not drain");
    $display("PASS SMEM parallel arbitration, replay and full readback (IDX=%b)", ENABLE_IDX);
    $finish;
  end
endmodule
