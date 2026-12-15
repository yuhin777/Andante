// Private 16 KiB write-through cache. One response slot also reserves refill space.
module openbpu4_l1d_cache
  import openbpu4_pkg::*;
(
  input  logic            clk,
  input  logic            rst_n,
  input  logic            lsu_gmem_req_valid,
  output logic            lsu_gmem_req_ready,
  input  lsu_gmem_req_t   lsu_gmem_req,
  output logic            lsu_gmem_rsp_valid,
  input  logic            lsu_gmem_rsp_ready,
  output lsu_gmem_rsp_t   lsu_gmem_rsp,
  output logic            l2_rd_req_valid,
  input  logic            l2_rd_req_ready,
  output l1d_l2_rd_req_t  l2_rd_req,
  input  logic            l2_rd_rsp_valid,
  output logic            l2_rd_rsp_ready,
  input  l1d_l2_rd_rsp_t  l2_rd_rsp,
  output logic            l2_wr_req_valid,
  input  logic            l2_wr_req_ready,
  output l1d_l2_wr_req_t  l2_wr_req,
  input  logic            l2_core_wr_drained_i,
  input  logic            fence_req_valid,
  output logic            fence_req_ready,
  output logic            fence_done_o,
  output logic            l1d_drained_o
);

  typedef enum logic [1:0] {ST_RUN, ST_DRAIN_LSU_WB, ST_WAIT_L2, ST_FLASH_CLR} fence_t;
  fence_t fence_q;

  logic [63:0][3:0] valid_q;
  logic [63:0][2:0] plru_q;
  logic [3:0][51:0] way_tags;
  logic [3:0][511:0] way_rdata;
  lsu_gmem_req_t replay_q, req;
  logic [7:0] remaining_q, group_mask;
  logic [57:0] target;
  logic [5:0] set_idx;
  logic [3:0] hits;
  logic [1:0] hit_way;
  logic [7:0][63:0] lane_data;
  logic [7:0][7:0] lane_bytes, lane_words;
  logic [511:0] store_data;
  logic [63:0] store_mask;
  logic replay, service, load, store, can_service, port_busy, wb_match;

  // Keep the MSHR reserved until the last cycle of the reply, including stalls.
  logic refill_q, sent_q, refill_match;
  logic [57:0] miss_line_q;
  logic [1:0] miss_way_q;
  logic [7:0] miss_lanes_q;
  logic [7:0][5:0] miss_off_q, offsets;
  logic [7:0][1:0] miss_size_q;

  // Hold synchronous BRAM read metadata for 1-cycle hit delivery and stall stability.
  logic rsp_is_refill_q;
  logic [1:0] rsp_way_q;
  logic [7:0] rsp_lanes_q;
  logic [7:0][5:0] rsp_off_q;
  logic [7:0][1:0] rsp_size_q;
  logic [511:0] refill_data_q, rsp_line;

  // The occupied interval [head, next) defines validity. The head is locked
  // from its first presentation, so only a distinct tail can ever merge.
  l1d_l2_wr_req_t wb_q [4];
  logic [1:0] head_q, next_q, tail;
  logic [2:0] count_q;
  logic pop, push, merge;

  // Each tree bit points to the less recently used child.
  function automatic logic [1:0] victim(input logic [3:0] valid, input logic [2:0] tree);
    logic [1:0] way;
    way = {tree[2], tree[2] ? tree[1] : tree[0]};
    for (int i = 3; i >= 0; i--) begin
      if (!valid[i]) way = 2'(i);
    end
    return way;
  endfunction

  function automatic logic [2:0] touch(input logic [2:0] tree, input logic [1:0] way);
    logic [2:0] next_tree;
    next_tree = tree;
    next_tree[2] = !way[1];
    next_tree[way[1] ? 1 : 0] = !way[0];
    return next_tree;
  endfunction

  function automatic lsu_gmem_rsp_t unpack_line(
      input logic [7:0][63:0] line, input logic [7:0] mask,
      input logic [7:0][5:0] off, input logic [7:0][1:0] size);
    lsu_gmem_rsp_t rsp;
    logic [63:0] dword;
    logic [31:0] word;
    logic [15:0] half;
    rsp = '0;
    rsp.lane_mask = mask;
    for (int i = 0; i < 8; i++) begin
      // Each stage halves the selection width. Natural alignment lets the
      // upper bits of each result bypass the narrower selectors.
      dword = line[off[i][5:3]];
      word = off[i][2] ? dword[63:32] : dword[31:0];
      half = off[i][1] ? word[31:16] : word[15:0];
      if (mask[i]) begin
        rsp.rdata[i][7:0] = off[i][0] ? half[15:8] : half[7:0];
        if (size[i] >= 2'd1) rsp.rdata[i][15:8] = half[15:8];
        if (size[i] >= 2'd2) rsp.rdata[i][31:16] = word[31:16];
        if (size[i] == 2'd3) rsp.rdata[i][63:32] = dword[63:32];
      end
    end
    return rsp;
  endfunction

  assign replay = |remaining_q;
  assign l2_rd_req_valid = refill_q && !sent_q;
  assign l2_rd_req.line_addr = miss_line_q;
  assign l2_rd_rsp_ready = 1'b1;
  assign l2_wr_req_valid = count_q != 0;
  assign l2_wr_req = wb_q[head_q];
  assign pop = l2_wr_req_valid && l2_wr_req_ready;
  assign tail = next_q - 2'd1;

  always_comb begin
    req = replay ? replay_q : lsu_gmem_req;
    if (replay) req.lane_mask = remaining_q;
    target = '0;
    for (int i = 7; i >= 0; i--) begin
      if (req.lane_mask[i]) target = req.addr[i][63:6];
    end
    set_idx = target[5:0];

    for (int i = 0; i < 8; i++) begin
      offsets[i] = req.addr[i][5:0];
      group_mask[i] = req.lane_mask[i] && req.addr[i][63:6] == target;
    end
    wb_match = 1'b0;
    for (int k = 0; k < 4; k++) begin
      if (3'(k) < count_q && wb_q[head_q + 2'(k)].line_addr == target) wb_match = 1'b1;
    end
    merge = count_q > 1 && wb_q[tail].line_addr == target;
    refill_match = refill_q && miss_line_q == target;
  end

  // Replicate the low, naturally aligned element within one doubleword.
  // Only its local byte enables and one doubleword select depend on address.
  always_comb begin
    for (int i = 0; i < 8; i++) begin
      lane_words[i] = {8{group_mask[i]}} & (8'b1 << offsets[i][5:3]);
      case (req.size[i])
        2'd0: begin
          lane_data[i] = {8{req.wdata[i][7:0]}};
          lane_bytes[i] = 8'h01 << offsets[i][2:0];
        end
        2'd1: begin
          lane_data[i] = {4{req.wdata[i][15:0]}};
          lane_bytes[i] = 8'h03 << {offsets[i][2:1], 1'b0};
        end
        2'd2: begin
          lane_data[i] = {2{req.wdata[i][31:0]}};
          lane_bytes[i] = offsets[i][2] ? 8'hf0 : 8'h0f;
        end
        default: begin
          lane_data[i] = req.wdata[i];
          lane_bytes[i] = 8'hff;
        end
      endcase
    end
  end

  // Resolve conflicts per destination byte. Only the highest requesting
  // lane drives the OR tree, even for partially overlapping store widths.
  always_comb begin
    for (int b = 0; b < 64; b++) begin
      logic [7:0] writers, selected;
      for (int i = 0; i < 8; i++) begin
        writers[i] = lane_words[i][b/8] && lane_bytes[i][b%8];
      end
      store_mask[b] = |writers;
      selected = '0;
      for (int i = 0; i < 8; i++) begin
        if (writers[i] && !(|(writers >> (i+1)))) begin
          selected |= lane_data[i][8*(b%8) +: 8];
        end
      end
      store_data[8*b +: 8] = selected;
    end
  end

  always_comb begin
    hit_way = '0;
    for (int w = 0; w < 4; w++) begin
      hits[w] = valid_q[set_idx][w] && way_tags[w] == target[57:6];
      if (hits[w]) hit_way = 2'(w);
    end
    port_busy = l2_rd_rsp_valid && (|hits) && hit_way == miss_way_q;
    if (req.is_write) begin
      can_service = !refill_match && !port_busy && (merge || count_q < 4 || pop);
    end else begin
      can_service = !wb_match && !refill_q && (!lsu_gmem_rsp_valid || lsu_gmem_rsp_ready);
    end
    lsu_gmem_req_ready = !replay && fence_q == ST_RUN && !fence_req_valid && can_service;
    service = (replay ? can_service : lsu_gmem_req_valid && lsu_gmem_req_ready) &&
              (|group_mask);
    store = service && req.is_write;
    load = service && !req.is_write;
    push = store && !merge;
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      head_q <= '0;
      next_q <= '0;
      count_q <= '0;
    end else begin
      if (pop) head_q <= head_q + 2'd1;
      if (push) begin
        wb_q[next_q] <= {target, store_data, store_mask};
        next_q <= next_q + 2'd1;
      end else if (store) begin
        for (int b = 0; b < 64; b++) begin
          if (store_mask[b]) wb_q[tail].wdata[8*b +: 8] <= store_data[8*b +: 8];
        end
        wb_q[tail].wstrb <= wb_q[tail].wstrb | store_mask;
      end
      count_q <= count_q + 3'(push) - 3'(pop);
    end
  end

  for (genvar w = 0; w < 4; w++) begin : gen_way
    (* ram_style = "distributed" *) logic [51:0] tag_mem [0:63];
    (* ram_style = "block" *) logic [511:0] data_mem [0:63];
    logic [511:0] data_rdata_q;
    logic way_refill, way_store, tag_we, data_re, data_we;
    logic [5:0] data_addr;
    logic [511:0] data_wdata;
    logic [63:0] data_wstrb;

    assign way_refill = l2_rd_rsp_valid && (miss_way_q == 2'(w));
    assign way_store = store && hits[w];
    assign tag_we = rst_n && way_refill;
    assign data_re = rst_n && load && hits[w];
    assign data_we = rst_n && (way_refill || way_store);
    // Each data bank has a single row. A refill blocks loads, but a
    // store to a different way can still use its own lookup row.
    assign data_addr = way_refill ? miss_line_q[5:0] : set_idx;
    assign data_wdata = way_refill ? l2_rd_rsp.data : store_data;
    assign data_wstrb = way_refill ? 64'hFFFF_FFFF_FFFF_FFFF : store_mask;

`ifndef SYNTHESIS
    always_ff @(posedge clk) if (rst_n) begin
      assert (!(data_re && data_we));
      if (data_re || way_store) assert (!way_refill && data_addr == set_idx);
      if (way_refill) assert (data_we && data_addr == miss_line_q[5:0]);
    end
`endif

    assign way_tags[w] = tag_mem[set_idx];
    assign way_rdata[w] = data_rdata_q;

    always_ff @(posedge clk) begin
      if (tag_we) tag_mem[miss_line_q[5:0]] <= miss_line_q[57:6];
    end

    always_ff @(posedge clk) begin
      if (data_re) data_rdata_q <= data_mem[data_addr];
      if (data_we) begin
        for (int b = 0; b < 64; b++) begin
          if (data_wstrb[b]) data_mem[data_addr][8*b +: 8] <= data_wdata[8*b +: 8];
        end
      end
    end
  end

  assign fence_req_ready = fence_q == ST_RUN;
  assign fence_done_o = fence_q == ST_FLASH_CLR;
  assign l1d_drained_o = fence_req_ready && !replay && !refill_q &&
                         count_q == 0 && !lsu_gmem_rsp_valid && l2_core_wr_drained_i;
  assign rsp_line = rsp_is_refill_q ? refill_data_q : way_rdata[rsp_way_q];
  assign lsu_gmem_rsp = unpack_line(rsp_line, rsp_lanes_q, rsp_off_q, rsp_size_q);

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      fence_q <= ST_RUN;
      valid_q <= '0;
      plru_q <= '0;
      remaining_q <= '0;
      refill_q <= 1'b0;
      sent_q <= 1'b0;
      lsu_gmem_rsp_valid <= 1'b0;
      rsp_is_refill_q <= 1'b0;
      rsp_way_q <= '0;
      rsp_lanes_q <= '0;
      rsp_off_q <= '0;
      rsp_size_q <= '0;
    end else begin
      case (fence_q)
        ST_RUN: if (fence_req_valid) fence_q <= ST_DRAIN_LSU_WB;
        ST_DRAIN_LSU_WB: if (count_q == 0 && !refill_q && !replay) fence_q <= ST_WAIT_L2;
        ST_WAIT_L2: if (l2_core_wr_drained_i) begin
          valid_q <= '0;
          fence_q <= ST_FLASH_CLR;
        end
        default: fence_q <= ST_RUN;
      endcase

      if (service) begin
        if (!replay) replay_q <= req;
        remaining_q <= req.lane_mask & ~group_mask;
      end
      if (lsu_gmem_rsp_valid && lsu_gmem_rsp_ready) begin
        lsu_gmem_rsp_valid <= 1'b0;
        refill_q <= 1'b0;
      end
      if (l2_rd_req_valid && l2_rd_req_ready) sent_q <= 1'b1;
      if (load && !(|hits)) begin
        refill_q <= 1'b1;
        sent_q <= 1'b0;
        miss_line_q <= target;
        miss_way_q <= victim(valid_q[set_idx], plru_q[set_idx]);
        miss_lanes_q <= group_mask;
        miss_off_q <= offsets;
        miss_size_q <= req.size;
      end
      if (l2_rd_rsp_valid) begin
        valid_q[miss_line_q[5:0]][miss_way_q] <= 1'b1;
        plru_q[miss_line_q[5:0]] <= touch(plru_q[miss_line_q[5:0]], miss_way_q);
        refill_data_q <= l2_rd_rsp.data;
        rsp_is_refill_q <= 1'b1;
        rsp_lanes_q <= miss_lanes_q;
        rsp_off_q <= miss_off_q;
        rsp_size_q <= miss_size_q;
        lsu_gmem_rsp_valid <= 1'b1;
      end else if (load && |hits) begin
        plru_q[set_idx] <= touch(plru_q[set_idx], hit_way);
        rsp_is_refill_q <= 1'b0;
        rsp_way_q <= hit_way;
        rsp_lanes_q <= group_mask;
        rsp_off_q <= offsets;
        rsp_size_q <= req.size;
        lsu_gmem_rsp_valid <= 1'b1;
      end
    end
  end

`ifndef SYNTHESIS
  assert property (@(posedge clk) disable iff (!rst_n) fence_done_o |=> valid_q == '0);
  assert property (@(posedge clk) disable iff (!rst_n)
      l2_wr_req_valid && !l2_wr_req_ready |=> l2_wr_req_valid && $stable(l2_wr_req));
  assert property (@(posedge clk) disable iff (!rst_n)
      lsu_gmem_rsp_valid && !lsu_gmem_rsp_ready |=> lsu_gmem_rsp_valid && $stable(lsu_gmem_rsp));
  always_ff @(posedge clk) begin
    if (rst_n) begin
      if (service) assert ($onehot0(hits));
      if (store) assert (!port_busy && !refill_match);
      if (l2_rd_rsp_valid) assert (refill_q && sent_q && !l2_rd_rsp.err && !lsu_gmem_rsp_valid);
      if (fence_done_o) assert (count_q == 0 && l2_core_wr_drained_i && valid_q == '0);
      if (l2_rd_req_valid) begin
        for (int i = 0; i < 4; i++) begin
          if (3'(i) < count_q) assert (wb_q[head_q + 2'(i)].line_addr != miss_line_q);
        end
      end
    end
  end
`endif
endmodule
