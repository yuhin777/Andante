// One read and one write per bank, never to the same word.
module openbpu4_smem_fabric import openbpu4_pkg::*; #(
  parameter bit ENABLE_IDX = 1'b0
) (
  input logic clk, rst_n,
  input logic tc_smem_rd_req_valid,
  output logic tc_smem_rd_req_ready,
  input tc_smem_rd_req_t tc_smem_rd_req,
  output logic tc_smem_rd_rsp_valid,
  input logic tc_smem_rd_rsp_ready,
  output tc_smem_rd_rsp_t tc_smem_rd_rsp,
  input logic dxa_smem_wr_valid,
  output logic dxa_smem_wr_ready,
  input logic [8:0] dxa_smem_wr_row,
  input logic [1023:0] dxa_smem_wr_data,
  input logic [1:0] dxa_smem_wr_tag,
  output logic dxa_smem_wr_ack_valid,
  output logic [1:0] dxa_smem_wr_ack_tag,
  input logic idx_smem_rd_req_valid,
  output logic idx_smem_rd_req_ready,
  input logic [8:0] idx_smem_rd_req,
  output logic idx_smem_rd_rsp_valid,
  output logic [1023:0] idx_smem_rd_rsp,
  input logic idx_smem_wr_valid,
  output logic idx_smem_wr_ready,
  input idx_smem_wr_req_t idx_smem_wr,
  output logic idx_smem_wr_ack_valid, idx_store_o,
  input logic lsu_smem_req_valid,
  output logic lsu_smem_req_ready,
  input lsu_smem_req_t lsu_smem_req,
  output logic lsu_smem_rsp_valid,
  input logic lsu_smem_rsp_ready,
  output lsu_smem_rsp_t lsu_smem_rsp,
  output logic smem_lsu_wr_drained_o, smem_drained_o
);
  logic [31:0] read_enable, write_enable;
  logic [31:0][8:0] read_addr, write_addr;
  logic [31:0][31:0] read_q, write_data;
  logic [31:0][3:0] write_byte_mask;
  logic [4:0] tc_tag_q;
  logic idx_read_fire, full_read, full_write;
  logic [8:0] read_row, write_row;
  logic tc_fire, dxa_fire, lsu_fire, replay, rsp_space;
  lsu_smem_req_t replay_req_q, work;
  logic [7:0] active, granted, remaining_q, load_mask_q;
  logic [7:0][6:0] offsets_q;
  logic [7:0][1:0] sizes_q;
  logic held_q;
  lsu_smem_rsp_t held_rsp_q, fresh_rsp;

  blackwell_banked_sram #(.BANKS(32), .DEPTH(512), .WORD_W(32)) u_smem (
    .clk, .read_enable, .read_addr, .read_q,
    .write_enable, .write_addr, .write_data, .write_byte_mask
  );

  assign tc_smem_rd_req_ready = 1'b1;
  assign tc_fire = tc_smem_rd_req_valid && tc_smem_rd_req_ready;
  assign tc_smem_rd_rsp = {read_q, tc_tag_q};
  assign dxa_smem_wr_ready = !tc_fire || tc_smem_rd_req.line != dxa_smem_wr_row;
  assign dxa_fire = dxa_smem_wr_valid && dxa_smem_wr_ready;
  // A DXA offer that lost to TC leaves the write port available.
  assign idx_smem_rd_req_ready = ENABLE_IDX && !tc_fire &&
                                 !(dxa_fire && dxa_smem_wr_row == idx_smem_rd_req);
  assign idx_smem_wr_ready = ENABLE_IDX && !dxa_fire &&
                             !(tc_fire && tc_smem_rd_req.line == idx_smem_wr.row);
  assign idx_read_fire = idx_smem_rd_req_valid && idx_smem_rd_req_ready;
  assign idx_store_o = idx_smem_wr_valid && idx_smem_wr_ready;
  assign idx_smem_rd_rsp = read_q;
  assign full_read = tc_fire || idx_read_fire;
  assign full_write = dxa_fire || idx_store_o;
  assign read_row = idx_read_fire ? idx_smem_rd_req : tc_smem_rd_req.line;
  assign write_row = idx_store_o ? idx_smem_wr.row : dxa_smem_wr_row;
  assign replay = |remaining_q;
  assign rsp_space = !lsu_smem_rsp_valid || lsu_smem_rsp_ready;
  assign lsu_smem_req_ready = !replay && rsp_space;
  assign lsu_fire = lsu_smem_req_valid && lsu_smem_req_ready;
  assign work = replay ? replay_req_q : lsu_smem_req;
  assign active = replay ? remaining_q : (lsu_fire ? work.lane_mask : 8'd0);
  assign smem_lsu_wr_drained_o = !(replay && replay_req_q.is_write) &&
                                 !(lsu_smem_req_valid && lsu_smem_req.is_write);
  assign smem_drained_o = !tc_smem_rd_rsp_valid && !dxa_smem_wr_ack_valid &&
                          !idx_smem_rd_rsp_valid && !idx_smem_wr_ack_valid &&
                          !replay && !lsu_smem_rsp_valid;

  function automatic logic [3:0] byte_mask(input logic [1:0] size, offset);
    case (size)
      2'd0: return 4'h1 << offset;
      2'd1: return 4'h3 << offset;
      default: return 4'hf;
    endcase
  endfunction

  // Probe both banks of a doubleword before granting either. Lower lanes
  // establish the row and byte ownership seen by the remaining lanes.
  always_comb begin
    read_enable = {32{full_read}};
    read_addr = {32{read_row}};
    write_enable = {32{full_write}};
    write_addr = {32{write_row}};
    write_data = idx_store_o ? idx_smem_wr.data : dxa_smem_wr_data;
    write_byte_mask = {128{full_write}};
    granted = '0;
    for (int i = 0; i < 8; i++) begin
      logic [4:0] bank, upper;
      logic [8:0] row;
      logic [3:0] mask;
      logic [31:0] data;
      logic pair, allow_lane;
      bank = work.addr[i][6:2];
      upper = bank | 5'd1;
      row = work.addr[i][15:7];
      mask = byte_mask(work.size[i], work.addr[i][1:0]);
      data = work.wdata[i][31:0] << {work.addr[i][1:0], 3'd0};
      pair = work.size[i] == 2'd3;
      if (work.is_write) begin
        allow_lane = !full_write && !(full_read && read_row == row) &&
                     (!write_enable[bank] || (write_addr[bank] == row &&
                      (write_byte_mask[bank] & mask) == '0)) && (!pair || !write_enable[upper]);
        // A deferred doubleword still precedes a later overlapping store.
        for (int j = 0; j < i; j++) begin
          if (active[j] && !granted[j] && work.addr[j][15:3] == work.addr[i][15:3] &&
              (pair || work.size[j] == 2'd3 ||
               (work.addr[j][2] == work.addr[i][2] &&
                (byte_mask(work.size[j], work.addr[j][1:0]) & mask) != '0)))
            allow_lane = 1'b0;
        end
        if (active[i] && allow_lane) begin
          granted[i] = 1'b1;
          write_enable[bank] = 1'b1;
          write_addr[bank] = row;
          write_byte_mask[bank] = write_byte_mask[bank] | mask;
          for (int b = 0; b < 4; b++)
            if (mask[b]) write_data[bank][8*b+:8] = data[8*b+:8];
          if (pair) begin
            write_enable[upper] = 1'b1;
            write_addr[upper] = row;
            write_byte_mask[upper] = 4'hf;
            write_data[upper] = work.wdata[i][63:32];
          end
        end
      end else begin
        allow_lane = rsp_space && !full_read && !(full_write && write_row == row) &&
                     (!read_enable[bank] || read_addr[bank] == row) &&
                     (!pair || !read_enable[upper] || read_addr[upper] == row);
        if (active[i] && allow_lane) begin
          granted[i] = 1'b1;
          read_enable[bank] = 1'b1;
          read_addr[bank] = row;
          if (pair) begin
            read_enable[upper] = 1'b1;
            read_addr[upper] = row;
          end
        end
      end
    end
  end

  // Grant metadata and SRAM output both arrive at g+1. Save the complete
  // response on the first stalled edge, before a TC read can overwrite it.
  always_comb begin
    fresh_rsp = '0;
    fresh_rsp.lane_mask = load_mask_q;
    for (int i = 0; i < 8; i++) begin
      logic [4:0] bank;
      logic [31:0] word;
      bank = offsets_q[i][6:2];
      word = read_q[bank] >> {offsets_q[i][1:0], 3'd0};
      if (load_mask_q[i]) begin
        case (sizes_q[i])
          2'd0: fresh_rsp.rdata[i] = {56'd0, word[7:0]};
          2'd1: fresh_rsp.rdata[i] = {48'd0, word[15:0]};
          2'd2: fresh_rsp.rdata[i] = {32'd0, word};
          2'd3: fresh_rsp.rdata[i] = {read_q[{bank[4:1], 1'b1}], word};
          default: fresh_rsp.rdata[i] = '0;
        endcase
      end
    end
  end
  assign lsu_smem_rsp_valid = held_q || (|load_mask_q);
  assign lsu_smem_rsp = held_q ? held_rsp_q : fresh_rsp;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      remaining_q <= '0;
      load_mask_q <= '0;
      held_q <= 1'b0;
      tc_smem_rd_rsp_valid <= 1'b0;
      dxa_smem_wr_ack_valid <= 1'b0;
      idx_smem_rd_rsp_valid <= 1'b0;
      idx_smem_wr_ack_valid <= 1'b0;
    end else begin
      remaining_q <= active & ~granted;
      if (lsu_fire && (|(active & ~granted))) replay_req_q <= lsu_smem_req;
      tc_smem_rd_rsp_valid <= tc_fire;
      if (tc_fire) tc_tag_q <= tc_smem_rd_req.tag;
      dxa_smem_wr_ack_valid <= dxa_fire;
      idx_smem_rd_rsp_valid <= idx_read_fire;
      idx_smem_wr_ack_valid <= idx_store_o;
      if (dxa_fire) dxa_smem_wr_ack_tag <= dxa_smem_wr_tag;
      held_q <= !rsp_space;
      if (!rsp_space && !held_q) held_rsp_q <= fresh_rsp;
      load_mask_q <= work.is_write ? '0 : granted;
      if (!work.is_write && (|granted)) begin
        sizes_q <= work.size;
        for (int i = 0; i < 8; i++) offsets_q[i] <= work.addr[i][6:0];
      end
    end
  end

`ifndef SYNTHESIS
  for (genvar b = 0; b < 32; b++) begin : gen_row_check
    assert property (@(posedge clk) disable iff (!rst_n)
                     !(read_enable[b] && write_enable[b] && read_addr[b] == write_addr[b]));
  end
  assert property (@(posedge clk) disable iff (!rst_n) 1'b1 |=>
                   {idx_smem_rd_rsp_valid, idx_smem_wr_ack_valid} ==
                   $past({idx_read_fire, idx_store_o}));
  if (ENABLE_IDX) begin : gen_idx_checks
    assert property (@(posedge clk) disable iff (!rst_n)
                     !(idx_smem_rd_req_valid && idx_smem_wr_valid));
    assert property (@(posedge clk) disable iff (!rst_n)
                     tc_fire && dxa_smem_wr_valid && tc_smem_rd_req.line == dxa_smem_wr_row &&
                     idx_smem_wr_valid && idx_smem_wr.row != dxa_smem_wr_row |-> idx_store_o);
  end
  assert property (@(posedge clk) disable iff (!rst_n) tc_smem_rd_rsp_valid |-> tc_smem_rd_rsp_ready);
  assert property (@(posedge clk) disable iff (!rst_n) tc_fire |=> tc_smem_rd_rsp_valid);
  assert property (@(posedge clk) disable iff (!rst_n) dxa_fire |=> dxa_smem_wr_ack_valid);
  assert property (@(posedge clk) disable iff (!rst_n) lsu_smem_rsp_valid && !lsu_smem_rsp_ready |=>
                   lsu_smem_rsp_valid && $stable(lsu_smem_rsp));
`endif
endmodule
