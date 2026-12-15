module blackwell_tc_scale_b_snapshot
  import blackwell_async_pkg::*;
  import blackwell_tc_pkg::*;
  import blackwell_tmem_pkg::*;
(
  input logic clk,
  input logic rst_n,
  input logic [15:0] epoch_i,
  input mma_live_t [2:0] live_i,
  input logic start_valid,
  output logic start_ready,
  input prepare_t start_payload,
  input logic release_valid,
  output logic release_ready,
  input async_id_t release_payload,
  output logic [127:0] rd_req_valid,
  input logic [127:0] rd_req_ready,
  output tmem_rd_req_t rd_req_payload[128],
  input logic [127:0] rd_rsp_valid,
  output logic [127:0] rd_rsp_ready,
  input tmem_rd_rsp_t rd_rsp_payload[128],
  input logic [3:0][71:0] query,
  output logic [3:0][256:0] view,
  output logic [2:0] ready,
  output logic [2:0] quiescent,
  output logic drained_o
);
  typedef struct packed {
    async_id_t  id;
    logic [1:0] rec;
    logic [8:0] base;
    logic [3:0] columns;
    logic [1:0] scale_id;
    logic [2:0] factors;
  } context_t;
  context_t ctx[2];
  logic [1:0] active, complete;
  logic [31:0] cells[2][32][8];
  logic [2:0] needed[2];
  logic [1:0][31:0][2:0] sent, received;
  logic req_found, req_bank, req_lock, held_bank;
  logic [4:0] req_lane, held_lane;
  logic [1:0] req_atom, held_atom;
  logic [1:0] release_match;
  logic [3:0] new_columns;
  assign new_columns = 4'd2 << start_payload.cmd.n_code;
`ifndef SYNTHESIS
  logic legal_start, start_live;
  always_comb begin
    start_live = 0;
    for (int i = 0; i < 3; i++)
    start_live |= live_i[i].valid && live_i[i].rec == start_payload.rec &&
        live_i[i].id == start_payload.cmd.id;
    legal_start = start_live && start_payload.cmd.id.epoch == epoch_i &&
        start_payload.cmd.n_code < 3 && start_payload.cmd.scale_b < 512 &&
        start_payload.cmd.scale_b + 32'(new_columns) <= 512 && start_payload.cmd.scale_vec != 0 &&
        int'(start_payload.cmd.scale_b_id) + (1 << (start_payload.cmd.scale_vec - 1)) <= 4;
  end
  always_ff @(posedge clk) if (rst_n) begin
    if (start_valid) assert (legal_start);
    if (release_valid) assert ($onehot(release_match));
    assert (rd_rsp_valid[127:32] == 0) else $fatal(1, "TC_SCALE_B_RETURN_LANE");
  end
`endif
  always_comb begin
    ready = 0;
    quiescent = '1;
    for (int b = 0; b < 2; b++) begin
      needed[b] = 0;
      for (int c = 0; c < 8; c++)
      if (c < ctx[b].columns) needed[b][(int'(ctx[b].base[1:0])+c)/4] = 1;
      complete[b] = active[b];
      for (int r = 0; r < 32; r++) complete[b] &= (received[b][r] & needed[b]) == needed[b];
      if (active[b]) begin
        ready[ctx[b].rec] = complete[b];
        quiescent[ctx[b].rec] = complete[b];
      end
    end
  end
  assign start_ready = !active[start_payload.bank];
  for (genvar b = 0; b < 2; b++) begin : g_release_match
    assign release_match[b] = complete[b] && ctx[b].id == release_payload;
  end
  assign release_ready = (|release_match);
  assign drained_o = active == 0;

  always_comb begin
    logic [15:0] req_byte_mask;
    logic [3:0]  col_pos;
    logic [3:0]  byte_idx;

    req_byte_mask = 16'd0;
    col_pos       = 4'd0;
    byte_idx      = 4'd0;
    req_found     = req_lock;
    req_bank      = held_bank;
    req_lane      = held_lane;
    req_atom      = held_atom;
    for (int i = 0; i < 3; i++)
    for (int b = 0; b < 2; b++)
    for (int r = 0; r < 32; r++)
    for (int a = 0; a < 3; a++)
    if (!req_found && live_i[i].valid && active[b] && ctx[b].id == live_i[i].id &&
        needed[b][a] && !sent[b][r][a]) begin
      req_found = 1;
      req_bank = 1'(b);
      req_lane = 5'(r);
      req_atom = 2'(a);
    end
    rd_req_valid = 0;
    rd_rsp_ready = '1;
    for (int l = 0; l < 128; l++) rd_req_payload[l] = '0;
    if (req_found) begin
      for (int c = 0; c < 8; c++) begin
        col_pos = {2'b0, ctx[req_bank].base[1:0]} + 4'(c);
        for (int g = 0; g < 4; g++) begin
          if (4'(c) < ctx[req_bank].columns && 3'(g) < ctx[req_bank].factors &&
              col_pos[3:2] == req_atom) begin
            byte_idx = {col_pos[1:0], 2'b00} + {2'b00, ctx[req_bank].scale_id} + 4'(g);
            req_byte_mask[byte_idx] = 1'b1;
          end
        end
      end
      rd_req_valid[{2'b0, req_lane}] = 1'b1;
      rd_req_payload[{2'b0, req_lane}].tag = '{ctx[req_bank].id, 4'd4, {9'b0, req_lane, req_atom}};
      rd_req_payload[{2'b0, req_lane}].lane = {2'b0, req_lane};
      rd_req_payload[{2'b0, req_lane}].word = ctx[req_bank].base[8:2] + {5'b0, req_atom};
      rd_req_payload[{2'b0, req_lane}].byte_mask = req_byte_mask;
    end
  end

  always_comb begin
    logic [1:0] row_hi;
    logic [2:0] col_idx;

    row_hi  = 2'd0;
    col_idx = 3'd0;
    view    = '0;
    for (int q = 0; q < 4; q++) begin
      row_hi  = query[q][4:3];
      col_idx = query[q][7:5];
      for (int b = 0; b < 2; b++) begin
        if (complete[b] && ctx[b].id == query[q][71:14] && (query[q][2:0] == 3'd0) &&
            (query[q][13:8] == {1'b0, query[q][7:3]}) &&
            ({1'b0, query[q][7:5]} < ctx[b].columns)) begin
          view[q][256] = 1'b1;
          for (int j = 0; j < 8; j++) begin
            view[q][32*j+:32] = cells[b][{row_hi, 3'(j)}][col_idx];
          end
        end
      end
    end
  end

  // Per-cell independent 32-bit storage updates keep Verilator loop semantics
  // clean and avoid monolithic multi-kilobit packed-vector mux chains in Yosys.
  for (genvar bk = 0; bk < 2; bk++) begin : g_cell_bank
    for (genvar l = 0; l < 32; l++) begin : g_cell_lane
      wire        rsp_bank_hit = rd_rsp_valid[l]
                                 && ((active[1] && rd_rsp_payload[l].tag.id == ctx[1].id) == 1'(bk));
      wire [1:0]  rsp_atom     = rd_rsp_payload[l].tag.token[1:0];
      for (genvar c = 0; c < 8; c++) begin : g_cell_col
        logic [3:0]  col_pos;
        logic        cell_we;
        logic [31:0] cell_wdata;
        always_comb begin
          logic [3:0] byte_idx;
          byte_idx   = 4'd0;
          col_pos    = {2'b0, ctx[bk].base[1:0]} + 4'(c);
          cell_we    = rsp_bank_hit && (4'(c) < ctx[bk].columns) && (col_pos[3:2] == rsp_atom);
          cell_wdata = 32'd0;
          for (int g = 0; g < 4; g++) begin
            byte_idx = {col_pos[1:0], 2'b00} + {2'b00, ctx[bk].scale_id} + 4'(g);
            if (3'(g) < ctx[bk].factors) begin
              cell_wdata[g*8+:8] = rd_rsp_payload[l].data[byte_idx*8+:8];
            end
          end
        end
        always_ff @(posedge clk) begin
          if (rst_n && cell_we) begin
            cells[bk][l][c] <= cell_wdata;
          end
        end
      end
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      active <= 0;
      req_lock <= 0;
    end else begin
      if (start_valid && start_ready) begin
        ctx[start_payload.bank] <= '{
            start_payload.cmd.id,
            start_payload.rec,
            start_payload.cmd.scale_b[8:0],
            new_columns,
            start_payload.cmd.scale_b_id,
            3'(1 << (start_payload.cmd.scale_vec - 1))
        };
        active[start_payload.bank] <= 1;
        sent[start_payload.bank] <= '0;
        received[start_payload.bank] <= '0;
      end
      if (release_valid && release_ready)
        for (int b = 0; b < 2; b++) if (release_match[b]) active[b] <= 0;
      req_lock <= req_found && !rd_req_ready[7'(req_lane)];
      if (req_found) begin
        held_bank <= req_bank;
        held_lane <= req_lane;
        held_atom <= req_atom;
        if (rd_req_ready[7'(req_lane)]) sent[req_bank][req_lane][req_atom] <= 1;
      end
      for (int l = 0; l < 32; l++) begin
        if (rd_rsp_valid[l]) begin
          logic b;
          logic [1:0] a;
          b = active[1] && rd_rsp_payload[l].tag.id == ctx[1].id;
          a = rd_rsp_payload[l].tag.token[1:0];
`ifndef SYNTHESIS
          assert (active[b] && ctx[b].id == rd_rsp_payload[l].tag.id &&
                  rd_rsp_payload[l].tag.client == 4 && rd_rsp_payload[l].tag.token[15:2] == 14'(l) &&
                  a < 3 && sent[b][l][a] && !received[b][l][a]);
`endif
          received[b][l][a] <= 1'b1;
        end
      end
    end
  end
endmodule
