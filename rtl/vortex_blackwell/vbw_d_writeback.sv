// 8-entry D writeback FIFO, 8-credit issue accounting, and per-bank partial-
// head retry engine. Reserves a credit on dot issue, enqueues fixed-latency
// dot results on e+5, issues 8-bank writes strictly from the FIFO head, and
// returns each credit on e+1 after the head's final bank write grant on e.

`default_nettype none

module vbw_d_writeback
  import vbw_pkg::*;
#(
  parameter int TC_WR_TAG_W = $bits(vbw_tc_wr_tag_t)
) (
  input  logic                                    clk,
  input  logic                                    rst_n,

  // Dot issue credit handshake and record lifecycle
  input  logic                                    dot_issue_fire_i,
  output logic                                    credit_avail_o,
  output logic [3:0]                              credits_o,
  input  logic                                    rec_accept_valid_i,
  input  logic                                    rec_accept_id_i,
  input  logic                                    rec_retire_valid_i,
  input  logic                                    rec_retire_id_i,
  output logic [NUM_RECORDS-1:0]                  d_grants_done_o,

  // Dot array response input (enqueues unconditionally into reserved slot)
  input  logic                                    dot_rsp_valid_i,
  input  vbw_slice_tag_t                          dot_rsp_tag_i,
  input  logic [DOT_ROWS-1:0][DOT_COLS-1:0][31:0] dot_rsp_data_i,

  // Per-bank TC write channel (to vbw_tmem_partition)
  output logic [TMEM_BANKS-1:0]                   tc_wr_req_valid,
  input  logic [TMEM_BANKS-1:0]                   tc_wr_req_ready,
  output logic [TMEM_BANKS-1:0][TMEM_ADDR_W-1:0]  tc_wr_req_addr,
  output logic [TMEM_BANKS-1:0][TMEM_WORD_W-1:0]  tc_wr_req_data,
  output logic [TMEM_BANKS-1:0][3:0]              tc_wr_req_cell_en,
  output logic [TMEM_BANKS-1:0][TC_WR_TAG_W-1:0]  tc_wr_req_tag
);
  typedef struct packed {
    vbw_slice_tag_t                          tag;
    logic [DOT_ROWS-1:0][DOT_COLS-1:0][31:0] data;
  } d_entry_t;

  localparam int D_ENTRY_W = $bits(d_entry_t);
  localparam int D_CNT_W   = $clog2(D_FIFO_DEPTH + 1);

  d_entry_t                fifo_in_entry;
  logic [D_ENTRY_W-1:0]    fifo_out_raw;
  d_entry_t                fifo_out_entry;
  logic                    fifo_in_ready;
  logic                    head_valid;
  logic [D_CNT_W-1:0]      fifo_occupancy;

  logic [3:0]              credits_q, credits_d;
  logic [DOT_ROWS-1:0]     pending_mask_q, pending_mask_d;
  logic [NUM_RECORDS-1:0][6:0] d_entries_granted_q, d_entries_granted_d;

  logic [DOT_ROWS-1:0]     granted_row_mask;
  logic [DOT_ROWS-1:0]     rem_row_mask;
  logic                    head_done;

  assign fifo_in_entry  = '{tag: dot_rsp_tag_i, data: dot_rsp_data_i};
  assign fifo_out_entry = d_entry_t'(fifo_out_raw);

  blackwell_fifo #(
    .WIDTH  (D_ENTRY_W),
    .DEPTH  (D_FIFO_DEPTH),
    .COUNT_W(D_CNT_W)
  ) u_d_fifo (
    .clk        (clk),
    .rst_n      (rst_n),
    .in_valid   (dot_rsp_valid_i),
    .in_ready   (fifo_in_ready),
    .in_payload (D_ENTRY_W'(fifo_in_entry)),
    .out_valid  (head_valid),
    .out_ready  (head_done),
    .out_payload(fifo_out_raw),
    .occupancy  (fifo_occupancy)
  );

  // Credit availability depends solely on registered credits_q (returns on e+1)
  assign credit_avail_o = (credits_q != 4'd0);
  assign credits_o      = credits_q;

  for (genvar gr = 0; gr < NUM_RECORDS; gr++) begin : gen_grants_done
    assign d_grants_done_o[gr] = (d_entries_granted_q[gr] == 7'd64);
  end

  // Pure Moore head-of-FIFO write request emission and separate ready handshake
  logic [1:0] head_rg;
  logic [3:0] head_j;
  logic [8:0] head_col;
  logic       head_grp;
  logic [7:0] head_waddr;

  assign head_rg    = fifo_out_entry.tag.slice_idx[5:4];
  assign head_j     = fifo_out_entry.tag.slice_idx[3:0];
  assign head_col   = fifo_out_entry.tag.d_base_col + {3'd0, head_j, 2'b00};
  assign head_grp   = head_col[2] ^ head_rg[0];
  assign head_waddr = {head_rg, head_col[8:3]};

  always_comb begin
    logic [3:0]     bk;
    vbw_tc_wr_tag_t wr_tag;

    bk                = 4'd0;
    wr_tag            = '0;
    tc_wr_req_valid   = '0;
    tc_wr_req_addr    = '0;
    tc_wr_req_data    = '0;
    tc_wr_req_cell_en = '0;
    tc_wr_req_tag     = '0;

    for (int r = 0; r < DOT_ROWS; r++) begin
      bk                    = {head_grp, 3'(r)};
      wr_tag                = '{
        rec_id:     fifo_out_entry.tag.rec_id,
        slice_idx:  fifo_out_entry.tag.slice_idx,
        row_in_grp: 3'(r)
      };
      tc_wr_req_valid[bk]   = head_valid && pending_mask_q[r];
      tc_wr_req_addr[bk]    = head_waddr;
      tc_wr_req_data[bk]    = {
        fifo_out_entry.data[r][3],
        fifo_out_entry.data[r][2],
        fifo_out_entry.data[r][1],
        fifo_out_entry.data[r][0]
      };
      tc_wr_req_cell_en[bk] = 4'b1111;
      tc_wr_req_tag[bk]     = TC_WR_TAG_W'(wr_tag);
    end
  end

  always_comb begin
    logic [3:0] bk;

    bk               = 4'd0;
    granted_row_mask = '0;
    for (int r = 0; r < DOT_ROWS; r++) begin
      bk                  = {head_grp, 3'(r)};
      granted_row_mask[r] = tc_wr_req_valid[bk] && tc_wr_req_ready[bk];
    end

    rem_row_mask = pending_mask_q & ~granted_row_mask;
    head_done    = head_valid && (rem_row_mask == 8'h00);

    // Partial-head retry holds only outstanding words; full grant resets mask
    if (!head_valid || head_done) begin
      pending_mask_d = 8'hFF;
    end else begin
      pending_mask_d = rem_row_mask;
    end

    case ({dot_issue_fire_i, head_done})
      2'b10:   credits_d = credits_q - 4'd1;
      2'b01:   credits_d = credits_q + 4'd1;
      default: credits_d = credits_q;
    endcase

    d_entries_granted_d = d_entries_granted_q;
    if (rec_retire_valid_i) begin
      d_entries_granted_d[rec_retire_id_i] = 7'd0;
    end
    if (rec_accept_valid_i) begin
      d_entries_granted_d[rec_accept_id_i] = 7'd0;
    end
    if (head_done) begin
      d_entries_granted_d[fifo_out_entry.tag.rec_id] =
          d_entries_granted_q[fifo_out_entry.tag.rec_id] + 7'd1;
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      credits_q           <= 4'(D_FIFO_DEPTH);
      pending_mask_q      <= 8'hFF;
      d_entries_granted_q <= '0;
    end else begin
      credits_q           <= credits_d;
      pending_mask_q      <= pending_mask_d;
      d_entries_granted_q <= d_entries_granted_d;
    end
  end

  logic _unused_ok;
  assign _unused_ok = &{1'b0, fifo_in_ready, fifo_occupancy, head_col[1:0],
                        fifo_out_entry.tag.d_base_col[1:0]};

`ifndef SYNTHESIS
  logic [3:0] assert_inflight_q, assert_inflight_d;

  always_comb begin
    case ({dot_issue_fire_i, dot_rsp_valid_i})
      2'b10:   assert_inflight_d = assert_inflight_q + 4'd1;
      2'b01:   assert_inflight_d = assert_inflight_q - 4'd1;
      default: assert_inflight_d = assert_inflight_q;
    endcase
  end

  initial begin
    assert (TC_WR_TAG_W == $bits(vbw_tc_wr_tag_t))
      else $fatal(1, "vbw_d_writeback: TC_WR_TAG_W must equal $bits(vbw_tc_wr_tag_t)");
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      assert_inflight_q <= 4'd0;
    end else begin
      assert_inflight_q <= assert_inflight_d;

      assert (credits_q <= 4'(D_FIFO_DEPTH))
        else $error("vbw_d_writeback: credit counter overflow (%0d)", credits_q);
      assert ((credits_q + assert_inflight_q + 4'(fifo_occupancy)) == 4'(D_FIFO_DEPTH))
        else $error("vbw_d_writeback: credit conservation violated (cred=%0d inf=%0d occ=%0d)",
                    credits_q, assert_inflight_q, fifo_occupancy);
      if (dot_issue_fire_i) begin
        assert (credits_q != 4'd0)
          else $error("vbw_d_writeback: dot issue fired with zero credits");
      end
      if (dot_rsp_valid_i) begin
        assert (fifo_in_ready && (fifo_occupancy < D_CNT_W'(D_FIFO_DEPTH)))
          else $error("vbw_d_writeback: D FIFO full on dot_rsp_valid_i");
      end
      if (head_done) begin
        assert (d_entries_granted_q[fifo_out_entry.tag.rec_id] < 7'd64)
          else $error("vbw_d_writeback: granted >64 D slices for record %0d",
                      fifo_out_entry.tag.rec_id);
        assert (!(rec_accept_valid_i && (fifo_out_entry.tag.rec_id == rec_accept_id_i)))
          else $error("vbw_d_writeback: head_done collided with rec_accept on same record");
        assert (!(rec_retire_valid_i && (fifo_out_entry.tag.rec_id == rec_retire_id_i)))
          else $error("vbw_d_writeback: head_done collided with rec_retire on same record");
      end
    end
  end
`endif
endmodule

`default_nettype wire
