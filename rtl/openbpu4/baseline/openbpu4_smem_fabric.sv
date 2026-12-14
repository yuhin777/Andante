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
  input logic tma_smem_wr_valid,
  output logic tma_smem_wr_ready,
  input logic [8:0] tma_smem_wr_row,
  input logic [1023:0] tma_smem_wr_data,
  input logic [1:0] tma_smem_wr_tag,
  output logic tma_smem_wr_ack_valid,
  output logic [1:0] tma_smem_wr_ack_tag,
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
  logic tc_fire, tma_fire, lsu_fire, replay, rsp_space;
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

  // Select physical rows from intent, including on a canceled edge.
  // Reset qualifies transfers and SRAM enables only. Feeding a qualified
  // grant into conflict detection would reconnect abort to every address.
  wire tc_pick = tc_smem_rd_req_valid;
  wire tma_free = !tc_pick || tc_smem_rd_req.line != tma_smem_wr_row;
  wire tma_pick = tma_smem_wr_valid && tma_free;
  wire idx_read_free = ENABLE_IDX && !tc_pick &&
                       !(tma_pick && tma_smem_wr_row == idx_smem_rd_req);
  wire idx_write_free = ENABLE_IDX && !tma_pick &&
                        !(tc_pick && tc_smem_rd_req.line == idx_smem_wr.row);
  wire idx_read_pick = idx_smem_rd_req_valid && idx_read_free;
  wire idx_write_pick = idx_smem_wr_valid && idx_write_free;

  assign tc_smem_rd_req_ready = rst_n;
  assign tc_fire = rst_n && tc_pick;
  assign tc_smem_rd_rsp = {read_q, tc_tag_q};
  assign tma_smem_wr_ready = rst_n && tma_free;
  assign tma_fire = rst_n && tma_pick;
  assign idx_smem_rd_req_ready = rst_n && idx_read_free;
  assign idx_smem_wr_ready = rst_n && idx_write_free;
  assign idx_read_fire = rst_n && idx_read_pick;
  assign idx_store_o = rst_n && idx_write_pick;
  assign idx_smem_rd_rsp = read_q;
  assign full_read = tc_pick || idx_read_pick;
  assign full_write = tma_pick || idx_write_pick;
  assign read_row = idx_read_pick ? idx_smem_rd_req : tc_smem_rd_req.line;
  assign write_row = idx_write_pick ? idx_smem_wr.row : tma_smem_wr_row;
  assign replay = |remaining_q;
  assign rsp_space = !lsu_smem_rsp_valid || lsu_smem_rsp_ready;
  assign lsu_smem_req_ready = rst_n && !replay && rsp_space;
  assign lsu_fire = lsu_smem_req_valid && lsu_smem_req_ready;
  assign work = replay ? replay_req_q : lsu_smem_req;
  assign active = replay ? remaining_q :
                  ((lsu_smem_req_valid && rsp_space) ? work.lane_mask : 8'd0);
  assign smem_lsu_wr_drained_o = !(replay && replay_req_q.is_write) &&
                                 !(lsu_smem_req_valid && lsu_smem_req.is_write);
  assign smem_drained_o = !tc_smem_rd_rsp_valid && !tma_smem_wr_ack_valid &&
                          !idx_smem_rd_rsp_valid && !idx_smem_wr_ack_valid &&
                          !replay && !lsu_smem_rsp_valid;

  function automatic logic [3:0] byte_mask(input logic [1:0] size, offset);
    case (size)
      2'd0: return 4'h1 << offset;
      2'd1: return 4'h3 << offset;
      default: return 4'hf;
    endcase
  endfunction

  // Decode the lane footprints once. Natural alignment puts the low word of
  // every doubleword in the even bank. Zero unused bytes before the crossbar.
  logic [7:0][8:0] lane_row;
  logic [7:0][4:0] lane_bank;
  logic [7:0][3:0] lane_mask;
  logic [7:0][1:0][31:0] lane_data;
  logic [7:0] pair, row_blocked;
  logic [7:0][7:0] row_conflict, byte_conflict;
  logic [7:0] selected;

  always_comb begin
    for (int i = 0; i < 8; i++) begin
      logic [31:0] shifted;
      lane_row[i] = work.addr[i][15:7];
      lane_bank[i] = work.addr[i][6:2];
      pair[i] = work.size[i] == 2'd3;
      lane_mask[i] = byte_mask(work.size[i], work.addr[i][1:0]);
      shifted = work.wdata[i][31:0] << {work.addr[i][1:0], 3'd0};
      for (int k = 0; k < 4; k++)
        lane_data[i][0][8*k+:8] = shifted[8*k+:8] & {8{lane_mask[i][k]}};
      lane_data[i][1] = pair[i] ? work.wdata[i][63:32] : lane_data[i][0];
      row_blocked[i] = work.is_write ?
          ((tc_pick && tc_smem_rd_req.line == lane_row[i]) ||
           (idx_read_pick && idx_smem_rd_req == lane_row[i])) :
          ((tma_pick && tma_smem_wr_row == lane_row[i]) ||
           (idx_write_pick && idx_smem_wr.row == lane_row[i]));
    end
  end

  // A lower lane owns a different row only if selected. An older store to
  // the same byte takes precedence even when its other bank forced replay.
  always_comb begin
    row_conflict = '0;
    byte_conflict = '0;
    for (int i = 0; i < 8; i++) begin
      for (int j = 0; j < i; j++) begin
        logic common_bank, same_row;
        common_bank = lane_bank[i][4:1] == lane_bank[j][4:1] &&
                      (pair[i] || pair[j] || lane_bank[i][0] == lane_bank[j][0]);
        same_row = lane_row[i] == lane_row[j];
        row_conflict[i][j] = common_bank && !same_row;
        byte_conflict[i][j] = common_bank && same_row && |(lane_mask[i] & lane_mask[j]);
      end
    end
  end

  // Only the eight selection bits are ordered. A full-line request on the
  // same port suppresses the whole group, independent of lane arbitration.
  always_comb begin
    selected = '0;
    for (int i = 0; i < 8; i++)
      selected[i] = active[i] && !row_blocked[i] &&
                    !(work.is_write && |(active & byte_conflict[i])) &&
                    !(|(selected & row_conflict[i]));
    granted = selected & {8{work.is_write ? !full_write : (rsp_space && !full_read)}};
  end

  // Every selected lane at a bank has the same row. Store payloads are
  // one-hot per byte, so a masked OR also handles disjoint subword stores.
  always_comb begin
    for (int b = 0; b < 32; b++) begin
      logic [7:0] hit;
      logic [8:0] row;
      logic [3:0] mask;
      logic [31:0] data;
      row = '0;
      mask = '0;
      data = '0;
      for (int i = 0; i < 8; i++) begin
        hit[i] = selected[i] && lane_bank[i][4:1] == b[4:1] &&
                 (pair[i] || lane_bank[i][0] == b[0]);
        row |= lane_row[i] & {9{hit[i]}};
        mask |= lane_mask[i] & {4{hit[i]}};
        data |= lane_data[i][b[0]] & {32{hit[i]}};
      end
      read_enable[b] = rst_n && (full_read || (!work.is_write && rsp_space && (|hit)));
      read_addr[b] = full_read ? read_row : row;
      write_enable[b] = rst_n && (full_write || (work.is_write && (|hit)));
      write_addr[b] = full_write ? write_row : row;
      write_byte_mask[b] = full_write ? 4'hf : (work.is_write ? mask : 4'd0);
      write_data[b] = full_write ?
          (idx_write_pick ? idx_smem_wr.data[32*b+:32] : tma_smem_wr_data[32*b+:32]) : data;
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
      tma_smem_wr_ack_valid <= 1'b0;
      idx_smem_rd_rsp_valid <= 1'b0;
      idx_smem_wr_ack_valid <= 1'b0;
    end else begin
      remaining_q <= active & ~granted;
      if (lsu_fire && (|(active & ~granted))) replay_req_q <= lsu_smem_req;
      tc_smem_rd_rsp_valid <= tc_fire;
      if (tc_fire) tc_tag_q <= tc_smem_rd_req.tag;
      tma_smem_wr_ack_valid <= tma_fire;
      idx_smem_rd_rsp_valid <= idx_read_fire;
      idx_smem_wr_ack_valid <= idx_store_o;
      if (tma_fire) tma_smem_wr_ack_tag <= tma_smem_wr_tag;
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
  // Reset includes the local abort edge. Old combinational intent may
  // remain visible, but no SRAM action or new credit can cross that edge.
  assert property (@(posedge clk) !rst_n |->
                   !(tc_fire || tma_fire || idx_read_fire || idx_store_o || lsu_fire ||
                     (|read_enable) || (|write_enable)));
  assert property (@(posedge clk) !rst_n |=>
                   !(tc_smem_rd_rsp_valid || tma_smem_wr_ack_valid || idx_smem_rd_rsp_valid ||
                     idx_smem_wr_ack_valid || lsu_smem_rsp_valid || (|remaining_q)));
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
                     tc_fire && tma_smem_wr_valid && tc_smem_rd_req.line == tma_smem_wr_row &&
                     idx_smem_wr_valid && idx_smem_wr.row != tma_smem_wr_row |-> idx_store_o);
  end
  assert property (@(posedge clk) disable iff (!rst_n) tc_smem_rd_rsp_valid |-> tc_smem_rd_rsp_ready);
  assert property (@(posedge clk) disable iff (!rst_n) tc_fire |=> tc_smem_rd_rsp_valid);
  assert property (@(posedge clk) disable iff (!rst_n) tma_fire |=> tma_smem_wr_ack_valid);
  assert property (@(posedge clk) disable iff (!rst_n) lsu_smem_rsp_valid && !lsu_smem_rsp_ready |=>
                   lsu_smem_rsp_valid && $stable(lsu_smem_rsp));
`endif
endmodule
