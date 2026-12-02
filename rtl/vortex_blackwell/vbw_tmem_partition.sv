// 64 KiB (16-bank x 256-word x 128-bit) 1R1W TMEM partition wrapping
// blackwell_banked_sram with:
//   - Write-first per-bank round-robin arbitration across TC and NUM_WIN_PORTS
//     window clients, with zero combinational loop to reads or responses.
//   - Per-bank same-word RW deferral (read masked whenever it targets the
//     same word as a write granted on that bank on the same edge).
//   - Exact L_rd = 3 grant-to-dot-usable read latency via registered SRAM
//     inputs and a per-bank depth-3 bypassable skid buffer + 3 read credits.
//   - Fixed L_ACK write acknowledgement pipeline feeding a per-bank depth-16
//     bypassable ACK FIFO + 16 write credits.

`default_nettype none

module vbw_tmem_partition
  import vbw_pkg::*;
#(
  parameter int L_ACK              = DEFAULT_L_ACK,
  parameter int NUM_WIN_PORTS      = 1,
  parameter int TC_RD_TAG_W        = $bits(vbw_tc_rd_tag_t),
  parameter int TC_WR_TAG_W        = $bits(vbw_tc_wr_tag_t),
  parameter int WIN_RD_TAG_W       = 6,
  parameter int WIN_WR_TAG_W       = 2,
  parameter bit ENABLE_TEST_STALLS = 1'b0
) (
  input  logic                                            clk,
  input  logic                                            rst_n,

  // Tensor Core per-bank read channel
  input  logic [TMEM_BANKS-1:0]                           tc_rd_req_valid,
  output logic [TMEM_BANKS-1:0]                           tc_rd_req_ready,
  input  logic [TMEM_BANKS-1:0][TMEM_ADDR_W-1:0]          tc_rd_req_addr,
  input  logic [TMEM_BANKS-1:0][TC_RD_TAG_W-1:0]          tc_rd_req_tag,
  output logic [TMEM_BANKS-1:0]                           tc_rd_rsp_valid,
  input  logic [TMEM_BANKS-1:0]                           tc_rd_rsp_ready,
  output logic [TMEM_BANKS-1:0][TMEM_WORD_W-1:0]          tc_rd_rsp_data,
  output logic [TMEM_BANKS-1:0][TC_RD_TAG_W-1:0]          tc_rd_rsp_tag,

  // Tensor Core per-bank write channel
  input  logic [TMEM_BANKS-1:0]                           tc_wr_req_valid,
  output logic [TMEM_BANKS-1:0]                           tc_wr_req_ready,
  input  logic [TMEM_BANKS-1:0][TMEM_ADDR_W-1:0]          tc_wr_req_addr,
  input  logic [TMEM_BANKS-1:0][TMEM_WORD_W-1:0]          tc_wr_req_data,
  input  logic [TMEM_BANKS-1:0][3:0]                      tc_wr_req_cell_en,
  input  logic [TMEM_BANKS-1:0][TC_WR_TAG_W-1:0]          tc_wr_req_tag,
  output logic [TMEM_BANKS-1:0]                           tc_wr_ack_valid,
  input  logic [TMEM_BANKS-1:0]                           tc_wr_ack_ready,
  output logic [TMEM_BANKS-1:0][TC_WR_TAG_W-1:0]          tc_wr_ack_tag,

  // Register-window per-bank read channels
  input  logic [NUM_WIN_PORTS-1:0][TMEM_BANKS-1:0]                  win_rd_req_valid,
  output logic [NUM_WIN_PORTS-1:0][TMEM_BANKS-1:0]                  win_rd_req_ready,
  input  logic [NUM_WIN_PORTS-1:0][TMEM_BANKS-1:0][TMEM_ADDR_W-1:0] win_rd_req_addr,
  input  logic [NUM_WIN_PORTS-1:0][TMEM_BANKS-1:0][WIN_RD_TAG_W-1:0] win_rd_req_tag,
  output logic [NUM_WIN_PORTS-1:0][TMEM_BANKS-1:0]                  win_rd_rsp_valid,
  input  logic [NUM_WIN_PORTS-1:0][TMEM_BANKS-1:0]                  win_rd_rsp_ready,
  output logic [NUM_WIN_PORTS-1:0][TMEM_BANKS-1:0][TMEM_WORD_W-1:0] win_rd_rsp_data,
  output logic [NUM_WIN_PORTS-1:0][TMEM_BANKS-1:0][WIN_RD_TAG_W-1:0] win_rd_rsp_tag,

  // Register-window per-bank write channels
  input  logic [NUM_WIN_PORTS-1:0][TMEM_BANKS-1:0]                  win_wr_req_valid,
  output logic [NUM_WIN_PORTS-1:0][TMEM_BANKS-1:0]                  win_wr_req_ready,
  input  logic [NUM_WIN_PORTS-1:0][TMEM_BANKS-1:0][TMEM_ADDR_W-1:0] win_wr_req_addr,
  input  logic [NUM_WIN_PORTS-1:0][TMEM_BANKS-1:0][TMEM_WORD_W-1:0] win_wr_req_data,
  input  logic [NUM_WIN_PORTS-1:0][TMEM_BANKS-1:0][3:0]             win_wr_req_cell_en,
  input  logic [NUM_WIN_PORTS-1:0][TMEM_BANKS-1:0][WIN_WR_TAG_W-1:0] win_wr_req_tag,
  output logic [NUM_WIN_PORTS-1:0][TMEM_BANKS-1:0]                  win_wr_ack_valid,
  input  logic [NUM_WIN_PORTS-1:0][TMEM_BANKS-1:0]                  win_wr_ack_ready,
  output logic [NUM_WIN_PORTS-1:0][TMEM_BANKS-1:0][WIN_WR_TAG_W-1:0] win_wr_ack_tag,

  // Optional per-bank stall injection inputs (active only when ENABLE_TEST_STALLS == 1)
  input  logic [TMEM_BANKS-1:0]                           test_rd_stall_i,
  input  logic [TMEM_BANKS-1:0]                           test_rd_rsp_stall_i,
  input  logic [TMEM_BANKS-1:0]                           test_wr_stall_i,
  input  logic [TMEM_BANKS-1:0]                           test_wr_ack_stall_i,

  // Instrumentation and grant-mask outputs
  output logic [TMEM_BANKS-1:0]                           tc_rd_grant_o,
  output logic [NUM_WIN_PORTS-1:0][TMEM_BANKS-1:0]        win_rd_grant_o,
  output logic [TMEM_BANKS-1:0]                           tc_wr_grant_o,
  output logic [NUM_WIN_PORTS-1:0][TMEM_BANKS-1:0]        win_wr_grant_o,
  output logic [TMEM_BANKS-1:0]                           same_word_defer_o
);
  localparam int NUM_CLIENTS    = 1 + NUM_WIN_PORTS;
  localparam int CLIENT_W       = $clog2(NUM_CLIENTS);
  localparam int IDX_W          = CLIENT_W + 1;
  localparam int MAX_RD_TAG_W   = (TC_RD_TAG_W >= WIN_RD_TAG_W) ? TC_RD_TAG_W : WIN_RD_TAG_W;
  localparam int MAX_WR_TAG_W   = (TC_WR_TAG_W >= WIN_WR_TAG_W) ? TC_WR_TAG_W : WIN_WR_TAG_W;
  localparam int ACK_FIFO_DEPTH = 16;
  localparam int ACK_PTR_W      = 4;
  localparam int ACK_CNT_W      = 5;
  localparam int RD_SKID_DEPTH  = 3;
  localparam int RD_PTR_W       = 2;
  localparam int RD_CNT_W       = 2;

  // SRAM interface wires gathered from per-bank registers
  logic [TMEM_BANKS-1:0]                    sram_rd_en;
  logic [TMEM_BANKS-1:0][TMEM_ADDR_W-1:0]   sram_rd_addr;
  logic [TMEM_BANKS-1:0][TMEM_WORD_W-1:0]   sram_read_q;

  logic [TMEM_BANKS-1:0]                    sram_wr_en;
  logic [TMEM_BANKS-1:0][TMEM_ADDR_W-1:0]   sram_wr_addr;
  logic [TMEM_BANKS-1:0][TMEM_WORD_W-1:0]   sram_wr_data;
  logic [TMEM_BANKS-1:0][TMEM_WORD_W/8-1:0] sram_wr_mask;

  blackwell_banked_sram #(
    .BANKS (TMEM_BANKS),
    .DEPTH (TMEM_DEPTH),
    .WORD_W(TMEM_WORD_W)
  ) u_sram (
    .clk            (clk),
    .read_enable    (sram_rd_en & {TMEM_BANKS{rst_n}}),
    .write_enable   (sram_wr_en & {TMEM_BANKS{rst_n}}),
    .read_addr      (sram_rd_addr),
    .write_addr     (sram_wr_addr),
    .read_q         (sram_read_q),
    .write_data     (sram_wr_data),
    .write_byte_mask(sram_wr_mask)
  );

  for (genvar gb = 0; gb < TMEM_BANKS; gb++) begin : gen_bank
    // -------------------------------------------------------------------------
    // Per-bank flattened client vectors (0 = TC, 1..NUM_WIN_PORTS = Window)
    // -------------------------------------------------------------------------
    logic [NUM_CLIENTS-1:0]                    wr_req_vld_vec;
    logic [NUM_CLIENTS-1:0]                    wr_req_rdy_vec;
    logic [NUM_CLIENTS-1:0][TMEM_ADDR_W-1:0]   wr_req_addr_vec;
    logic [NUM_CLIENTS-1:0][TMEM_WORD_W-1:0]   wr_req_data_vec;
    logic [NUM_CLIENTS-1:0][3:0]               wr_req_cen_vec;
    logic [NUM_CLIENTS-1:0][MAX_WR_TAG_W-1:0]  wr_req_tag_vec;

    logic [NUM_CLIENTS-1:0]                    rd_req_vld_vec;
    logic [NUM_CLIENTS-1:0]                    rd_req_rdy_vec;
    logic [NUM_CLIENTS-1:0][TMEM_ADDR_W-1:0]   rd_req_addr_vec;
    logic [NUM_CLIENTS-1:0][MAX_RD_TAG_W-1:0]  rd_req_tag_vec;

    assign wr_req_vld_vec[0]   = tc_wr_req_valid[gb];
    assign wr_req_addr_vec[0]  = tc_wr_req_addr[gb];
    assign wr_req_data_vec[0]  = tc_wr_req_data[gb];
    assign wr_req_cen_vec[0]   = tc_wr_req_cell_en[gb];
    assign wr_req_tag_vec[0]   = MAX_WR_TAG_W'(tc_wr_req_tag[gb]);
    assign tc_wr_req_ready[gb] = wr_req_rdy_vec[0];
    assign tc_wr_grant_o[gb]   = tc_wr_req_valid[gb] && tc_wr_req_ready[gb];

    assign rd_req_vld_vec[0]   = tc_rd_req_valid[gb];
    assign rd_req_addr_vec[0]  = tc_rd_req_addr[gb];
    assign rd_req_tag_vec[0]   = MAX_RD_TAG_W'(tc_rd_req_tag[gb]);
    assign tc_rd_req_ready[gb] = rd_req_rdy_vec[0];
    assign tc_rd_grant_o[gb]   = tc_rd_req_valid[gb] && tc_rd_req_ready[gb];

    for (genvar gp = 0; gp < NUM_WIN_PORTS; gp++) begin : gen_win_client
      assign wr_req_vld_vec[gp+1]     = win_wr_req_valid[gp][gb];
      assign wr_req_addr_vec[gp+1]    = win_wr_req_addr[gp][gb];
      assign wr_req_data_vec[gp+1]    = win_wr_req_data[gp][gb];
      assign wr_req_cen_vec[gp+1]     = win_wr_req_cell_en[gp][gb];
      assign wr_req_tag_vec[gp+1]     = MAX_WR_TAG_W'(win_wr_req_tag[gp][gb]);
      assign win_wr_req_ready[gp][gb] = wr_req_rdy_vec[gp+1];
      assign win_wr_grant_o[gp][gb]   = win_wr_req_valid[gp][gb] && win_wr_req_ready[gp][gb];

      assign rd_req_vld_vec[gp+1]     = win_rd_req_valid[gp][gb];
      assign rd_req_addr_vec[gp+1]    = win_rd_req_addr[gp][gb];
      assign rd_req_tag_vec[gp+1]     = MAX_RD_TAG_W'(win_rd_req_tag[gp][gb]);
      assign win_rd_req_ready[gp][gb] = rd_req_rdy_vec[gp+1];
      assign win_rd_grant_o[gp][gb]   = win_rd_req_valid[gp][gb] && win_rd_req_ready[gp][gb];
    end

    // -------------------------------------------------------------------------
    // Write path: independent round-robin arbiter, SRAM commit stage,
    // L_ACK fixed pipeline, and depth-16 bypassable ACK FIFO.
    // -------------------------------------------------------------------------
    logic                    bank_wr_en_q;
    logic [TMEM_ADDR_W-1:0]  bank_wr_addr_q;
    logic [TMEM_WORD_W-1:0]  bank_wr_data_q;
    logic [15:0]             bank_wr_mask_q;

    assign sram_wr_en[gb]   = bank_wr_en_q;
    assign sram_wr_addr[gb] = bank_wr_addr_q;
    assign sram_wr_data[gb] = bank_wr_data_q;
    assign sram_wr_mask[gb] = bank_wr_mask_q;

    logic [CLIENT_W-1:0]     wr_rr_q, wr_rr_d;
    logic [ACK_CNT_W-1:0]    ack_credits_q, ack_credits_d;
    logic                    wr_can_grant;
    logic [NUM_CLIENTS-1:0]  wr_cand_vld;
    logic                    wr_win_valid;
    logic [CLIENT_W-1:0]     wr_win_id;
    logic                    wr_grant;
    logic [TMEM_ADDR_W-1:0]  wr_win_addr;
    logic [TMEM_WORD_W-1:0]  wr_win_data;
    logic [3:0]              wr_win_cen;
    logic [MAX_WR_TAG_W-1:0] wr_win_tag;
    logic [15:0]             wr_win_byte_mask;

    assign wr_can_grant = (ack_credits_q != ACK_CNT_W'(0))
                          && !(ENABLE_TEST_STALLS && test_wr_stall_i[gb]);

    always_comb begin
      logic [IDX_W-1:0]    sum_idx;
      logic [CLIENT_W-1:0] cand_idx;

      sum_idx        = '0;
      cand_idx       = '0;
      wr_cand_vld    = '0;
      wr_win_valid   = 1'b0;
      wr_win_id      = '0;
      wr_win_addr    = '0;
      wr_win_data    = '0;
      wr_win_cen     = '0;
      wr_win_tag     = '0;
      wr_req_rdy_vec = '0;
      wr_rr_d        = wr_rr_q;

      for (int c = 0; c < NUM_CLIENTS; c++) begin
        wr_cand_vld[c] = wr_can_grant && wr_req_vld_vec[c];
      end

      for (int off = 0; off < NUM_CLIENTS; off++) begin
        sum_idx = {1'b0, wr_rr_q} + IDX_W'(off);
        if (sum_idx >= IDX_W'(NUM_CLIENTS)) begin
          cand_idx = CLIENT_W'(sum_idx - IDX_W'(NUM_CLIENTS));
        end else begin
          cand_idx = sum_idx[CLIENT_W-1:0];
        end
        for (int c = 0; c < NUM_CLIENTS; c++) begin
          if (!wr_win_valid && (cand_idx == CLIENT_W'(c)) && wr_cand_vld[c]) begin
            wr_win_valid = 1'b1;
            wr_win_id    = CLIENT_W'(c);
          end
        end
      end

      for (int c = 0; c < NUM_CLIENTS; c++) begin
        if (wr_win_valid && (wr_win_id == CLIENT_W'(c))) begin
          wr_req_rdy_vec[c] = 1'b1;
          wr_win_addr       = wr_req_addr_vec[c];
          wr_win_data       = wr_req_data_vec[c];
          wr_win_cen        = wr_req_cen_vec[c];
          wr_win_tag        = wr_req_tag_vec[c];
        end
      end

      if (wr_win_valid) begin
        if (wr_win_id == CLIENT_W'(NUM_CLIENTS - 1)) begin
          wr_rr_d = '0;
        end else begin
          wr_rr_d = wr_win_id + CLIENT_W'(1);
        end
      end
    end

    assign wr_grant = wr_win_valid;
    assign wr_win_byte_mask = {
      {4{wr_win_cen[3]}},
      {4{wr_win_cen[2]}},
      {4{wr_win_cen[1]}},
      {4{wr_win_cen[0]}}
    };

    // Fixed L_ACK ACK pipeline + depth-16 bypassable ACK FIFO
    logic [L_ACK-1:0]                            ack_pipe_vld_q;
    logic [L_ACK-1:0][CLIENT_W-1:0]              ack_pipe_client_q;
    logic [L_ACK-1:0][MAX_WR_TAG_W-1:0]          ack_pipe_tag_q;

    logic [ACK_FIFO_DEPTH-1:0][CLIENT_W-1:0]     ack_fifo_client_q;
    logic [ACK_FIFO_DEPTH-1:0][MAX_WR_TAG_W-1:0] ack_fifo_tag_q;
    logic [ACK_PTR_W-1:0]    ack_fifo_rd_ptr_q, ack_fifo_rd_ptr_d;
    logic [ACK_PTR_W-1:0]    ack_fifo_wr_ptr_q, ack_fifo_wr_ptr_d;
    logic [ACK_CNT_W-1:0]    ack_fifo_count_q,  ack_fifo_count_d;

    logic                    ack_fifo_empty;
    logic                    ack_head_vld;
    logic [CLIENT_W-1:0]     ack_head_client;
    logic [MAX_WR_TAG_W-1:0] ack_head_tag;
    logic                    ack_out_vld;
    logic                    ack_sel_ready;
    logic                    ack_fire;
    logic                    ack_fifo_push;
    logic                    ack_fifo_pop;

    assign ack_fifo_empty  = (ack_fifo_count_q == ACK_CNT_W'(0));
    assign ack_head_vld    = ack_fifo_empty ? ack_pipe_vld_q[L_ACK-1] : 1'b1;
    assign ack_head_client = ack_fifo_empty
        ? ack_pipe_client_q[L_ACK-1]
        : ack_fifo_client_q[ack_fifo_rd_ptr_q];
    assign ack_head_tag    = ack_fifo_empty
        ? ack_pipe_tag_q[L_ACK-1]
        : ack_fifo_tag_q[ack_fifo_rd_ptr_q];
    assign ack_out_vld     = ack_head_vld && !(ENABLE_TEST_STALLS && test_wr_ack_stall_i[gb]);

    assign tc_wr_ack_valid[gb] = ack_out_vld && (ack_head_client == CLIENT_W'(0));
    assign tc_wr_ack_tag[gb]   = ack_head_tag[TC_WR_TAG_W-1:0];

    for (genvar gp = 0; gp < NUM_WIN_PORTS; gp++) begin : gen_win_ack
      assign win_wr_ack_valid[gp][gb] = ack_out_vld && (ack_head_client == CLIENT_W'(gp + 1));
      assign win_wr_ack_tag[gp][gb]   = ack_head_tag[WIN_WR_TAG_W-1:0];
    end

    always_comb begin
      ack_sel_ready = 1'b0;
      if (ack_head_client == CLIENT_W'(0)) begin
        ack_sel_ready = tc_wr_ack_ready[gb];
      end else begin
        for (int p = 0; p < NUM_WIN_PORTS; p++) begin
          if (ack_head_client == CLIENT_W'(p + 1)) begin
            ack_sel_ready = win_wr_ack_ready[p][gb];
          end
        end
      end

      ack_fire      = ack_out_vld && ack_sel_ready;
      ack_fifo_push = ack_pipe_vld_q[L_ACK-1] && !(ack_fifo_empty && ack_fire);
      ack_fifo_pop  = !ack_fifo_empty && ack_fire;

      ack_fifo_wr_ptr_d = ack_fifo_push ? (ack_fifo_wr_ptr_q + ACK_PTR_W'(1)) : ack_fifo_wr_ptr_q;
      ack_fifo_rd_ptr_d = ack_fifo_pop  ? (ack_fifo_rd_ptr_q + ACK_PTR_W'(1)) : ack_fifo_rd_ptr_q;

      case ({ack_fifo_push, ack_fifo_pop})
        2'b10:   ack_fifo_count_d = ack_fifo_count_q + ACK_CNT_W'(1);
        2'b01:   ack_fifo_count_d = ack_fifo_count_q - ACK_CNT_W'(1);
        default: ack_fifo_count_d = ack_fifo_count_q;
      endcase

      case ({wr_grant, ack_fire})
        2'b10:   ack_credits_d = ack_credits_q - ACK_CNT_W'(1);
        2'b01:   ack_credits_d = ack_credits_q + ACK_CNT_W'(1);
        default: ack_credits_d = ack_credits_q;
      endcase
    end

    always_ff @(posedge clk) begin
      if (!rst_n) begin
        wr_rr_q           <= '0;
        bank_wr_en_q      <= 1'b0;
        bank_wr_addr_q    <= '0;
        bank_wr_mask_q    <= '0;
        ack_pipe_vld_q    <= '0;
        ack_pipe_client_q <= '0;
        ack_pipe_tag_q    <= '0;
        ack_fifo_rd_ptr_q <= '0;
        ack_fifo_wr_ptr_q <= '0;
        ack_fifo_count_q  <= '0;
        ack_credits_q     <= ACK_CNT_W'(ACK_FIFO_DEPTH);
      end else begin
        wr_rr_q      <= wr_rr_d;
        bank_wr_en_q <= wr_grant;
        if (wr_grant) begin
          bank_wr_addr_q <= wr_win_addr;
          bank_wr_mask_q <= wr_win_byte_mask;
        end

        ack_pipe_vld_q[0] <= wr_grant;
        if (wr_grant) begin
          ack_pipe_client_q[0] <= wr_win_id;
          ack_pipe_tag_q[0]    <= wr_win_tag;
        end
        for (int st = 1; st < L_ACK; st++) begin
          ack_pipe_vld_q[st] <= ack_pipe_vld_q[st-1];
          if (ack_pipe_vld_q[st-1]) begin
            ack_pipe_client_q[st] <= ack_pipe_client_q[st-1];
            ack_pipe_tag_q[st]    <= ack_pipe_tag_q[st-1];
          end
        end

        ack_fifo_rd_ptr_q <= ack_fifo_rd_ptr_d;
        ack_fifo_wr_ptr_q <= ack_fifo_wr_ptr_d;
        ack_fifo_count_q  <= ack_fifo_count_d;
        ack_credits_q     <= ack_credits_d;
      end
    end

    // Unreset bulk write payload and ACK FIFO storage
    always_ff @(posedge clk) begin
      if (rst_n && wr_grant) begin
        bank_wr_data_q <= wr_win_data;
      end
      if (rst_n && ack_fifo_push) begin
        ack_fifo_client_q[ack_fifo_wr_ptr_q] <= ack_pipe_client_q[L_ACK-1];
        ack_fifo_tag_q[ack_fifo_wr_ptr_q]    <= ack_pipe_tag_q[L_ACK-1];
      end
    end

    // -------------------------------------------------------------------------
    // Read path: write-first same-word deferral, round-robin arbiter,
    // registered SRAM read inputs, and depth-3 bypassable skid buffer.
    // -------------------------------------------------------------------------
    logic                    bank_rd_en_q;
    logic [TMEM_ADDR_W-1:0]  bank_rd_addr_q;

    assign sram_rd_en[gb]   = bank_rd_en_q;
    assign sram_rd_addr[gb] = bank_rd_addr_q;

    logic [CLIENT_W-1:0]     rd_rr_q, rd_rr_d;
    logic [RD_CNT_W-1:0]     rd_credit_q, rd_credit_d;
    logic                    rd_can_grant;
    logic [NUM_CLIENTS-1:0]  rd_raw_cand_vld;
    logic [NUM_CLIENTS-1:0]  rd_same_word;
    logic [NUM_CLIENTS-1:0]  rd_cand_vld;
    logic                    raw_rd_win_valid;
    logic                    raw_rd_win_same_word;
    logic                    rd_win_valid;
    logic [CLIENT_W-1:0]     rd_win_id;
    logic                    rd_grant;
    logic [TMEM_ADDR_W-1:0]  rd_win_addr;
    logic [MAX_RD_TAG_W-1:0] rd_win_tag;

    assign rd_can_grant = (rd_credit_q != RD_CNT_W'(0))
                          && !(ENABLE_TEST_STALLS && test_rd_stall_i[gb]);

    always_comb begin
      logic [IDX_W-1:0]    sum_idx;
      logic [CLIENT_W-1:0] cand_idx;

      sum_idx              = '0;
      cand_idx             = '0;
      rd_raw_cand_vld      = '0;
      rd_same_word         = '0;
      rd_cand_vld          = '0;
      raw_rd_win_valid     = 1'b0;
      raw_rd_win_same_word = 1'b0;
      rd_win_valid         = 1'b0;
      rd_win_id            = '0;
      rd_win_addr          = '0;
      rd_win_tag           = '0;
      rd_req_rdy_vec       = '0;
      rd_rr_d              = rd_rr_q;

      for (int c = 0; c < NUM_CLIENTS; c++) begin
        rd_raw_cand_vld[c] = rd_can_grant && rd_req_vld_vec[c];
        rd_same_word[c]    = wr_grant && (rd_req_addr_vec[c] == wr_win_addr);
        rd_cand_vld[c]     = rd_raw_cand_vld[c] && !rd_same_word[c];
      end

      for (int off = 0; off < NUM_CLIENTS; off++) begin
        sum_idx = {1'b0, rd_rr_q} + IDX_W'(off);
        if (sum_idx >= IDX_W'(NUM_CLIENTS)) begin
          cand_idx = CLIENT_W'(sum_idx - IDX_W'(NUM_CLIENTS));
        end else begin
          cand_idx = sum_idx[CLIENT_W-1:0];
        end
        for (int c = 0; c < NUM_CLIENTS; c++) begin
          if (!raw_rd_win_valid && (cand_idx == CLIENT_W'(c)) && rd_raw_cand_vld[c]) begin
            raw_rd_win_valid     = 1'b1;
            raw_rd_win_same_word = rd_same_word[c];
          end
          if (!rd_win_valid && (cand_idx == CLIENT_W'(c)) && rd_cand_vld[c]) begin
            rd_win_valid = 1'b1;
            rd_win_id    = CLIENT_W'(c);
          end
        end
      end

      for (int c = 0; c < NUM_CLIENTS; c++) begin
        if (rd_win_valid && (rd_win_id == CLIENT_W'(c))) begin
          rd_req_rdy_vec[c] = 1'b1;
          rd_win_addr       = rd_req_addr_vec[c];
          rd_win_tag        = rd_req_tag_vec[c];
        end
      end

      if (rd_win_valid) begin
        if (rd_win_id == CLIENT_W'(NUM_CLIENTS - 1)) begin
          rd_rr_d = '0;
        end else begin
          rd_rr_d = rd_win_id + CLIENT_W'(1);
        end
      end
    end

    assign rd_grant              = rd_win_valid;
    assign same_word_defer_o[gb] = raw_rd_win_valid && raw_rd_win_same_word;

    // SRAM read metadata pipeline + depth-3 bypassable skid buffer
    logic [CLIENT_W-1:0]     sram_rd_client_q;
    logic [MAX_RD_TAG_W-1:0] sram_rd_tag_q;

    logic                    sram_out_vld_q;
    logic [CLIENT_W-1:0]     sram_out_client_q;
    logic [MAX_RD_TAG_W-1:0] sram_out_tag_q;

    logic [RD_SKID_DEPTH-1:0][CLIENT_W-1:0]     skid_client_q;
    logic [RD_SKID_DEPTH-1:0][MAX_RD_TAG_W-1:0] skid_tag_q;
    logic [RD_SKID_DEPTH-1:0][TMEM_WORD_W-1:0]  skid_data_q;
    logic [RD_PTR_W-1:0]     skid_rd_ptr_q, skid_rd_ptr_d;
    logic [RD_PTR_W-1:0]     skid_wr_ptr_q, skid_wr_ptr_d;
    logic [RD_CNT_W-1:0]     skid_count_q,  skid_count_d;

    logic                    skid_empty;
    logic [CLIENT_W-1:0]     skid_rd_client;
    logic [MAX_RD_TAG_W-1:0] skid_rd_tag;
    logic [TMEM_WORD_W-1:0]  skid_rd_data;
    logic                    rd_head_vld;
    logic [CLIENT_W-1:0]     rd_head_client;
    logic [MAX_RD_TAG_W-1:0] rd_head_tag;
    logic [TMEM_WORD_W-1:0]  rd_head_data;
    logic                    rd_rsp_out_vld;
    logic                    rd_rsp_sel_ready;
    logic                    rd_rsp_fire;
    logic                    skid_push;
    logic                    skid_pop;

    assign skid_empty = (skid_count_q == RD_CNT_W'(0));

    always_comb begin
      case (skid_rd_ptr_q)
        2'd0: begin
          skid_rd_client = skid_client_q[0];
          skid_rd_tag    = skid_tag_q[0];
          skid_rd_data   = skid_data_q[0];
        end
        2'd1: begin
          skid_rd_client = skid_client_q[1];
          skid_rd_tag    = skid_tag_q[1];
          skid_rd_data   = skid_data_q[1];
        end
        default: begin
          skid_rd_client = skid_client_q[2];
          skid_rd_tag    = skid_tag_q[2];
          skid_rd_data   = skid_data_q[2];
        end
      endcase

      rd_head_vld    = skid_empty ? sram_out_vld_q    : 1'b1;
      rd_head_client = skid_empty ? sram_out_client_q : skid_rd_client;
      rd_head_tag    = skid_empty ? sram_out_tag_q    : skid_rd_tag;
      rd_head_data   = skid_empty ? sram_read_q[gb]   : skid_rd_data;
      rd_rsp_out_vld = rd_head_vld && !(ENABLE_TEST_STALLS && test_rd_rsp_stall_i[gb]);
    end

    always_comb begin
      rd_rsp_sel_ready = 1'b0;
      if (rd_head_client == CLIENT_W'(0)) begin
        rd_rsp_sel_ready = tc_rd_rsp_ready[gb];
      end else begin
        for (int p = 0; p < NUM_WIN_PORTS; p++) begin
          if (rd_head_client == CLIENT_W'(p + 1)) begin
            rd_rsp_sel_ready = win_rd_rsp_ready[p][gb];
          end
        end
      end

      rd_rsp_fire = rd_rsp_out_vld && rd_rsp_sel_ready;
      skid_push   = sram_out_vld_q && !(skid_empty && rd_rsp_fire);
      skid_pop    = !skid_empty && rd_rsp_fire;

      skid_wr_ptr_d = skid_push
          ? ((skid_wr_ptr_q == 2'd2) ? 2'd0 : (skid_wr_ptr_q + 2'd1))
          : skid_wr_ptr_q;
      skid_rd_ptr_d = skid_pop
          ? ((skid_rd_ptr_q == 2'd2) ? 2'd0 : (skid_rd_ptr_q + 2'd1))
          : skid_rd_ptr_q;

      case ({skid_push, skid_pop})
        2'b10:   skid_count_d = skid_count_q + 2'd1;
        2'b01:   skid_count_d = skid_count_q - 2'd1;
        default: skid_count_d = skid_count_q;
      endcase

      case ({rd_grant, rd_rsp_fire})
        2'b10:   rd_credit_d = rd_credit_q - 2'd1;
        2'b01:   rd_credit_d = rd_credit_q + 2'd1;
        default: rd_credit_d = rd_credit_q;
      endcase
    end

    assign tc_rd_rsp_valid[gb] = rd_rsp_out_vld && (rd_head_client == CLIENT_W'(0));
    assign tc_rd_rsp_data[gb]  = rd_head_data;
    assign tc_rd_rsp_tag[gb]   = rd_head_tag[TC_RD_TAG_W-1:0];

    for (genvar gp = 0; gp < NUM_WIN_PORTS; gp++) begin : gen_win_rsp
      assign win_rd_rsp_valid[gp][gb] = rd_rsp_out_vld && (rd_head_client == CLIENT_W'(gp + 1));
      assign win_rd_rsp_data[gp][gb]  = rd_head_data;
      assign win_rd_rsp_tag[gp][gb]   = rd_head_tag[WIN_RD_TAG_W-1:0];
    end

    always_ff @(posedge clk) begin
      if (!rst_n) begin
        rd_rr_q           <= '0;
        bank_rd_en_q      <= 1'b0;
        bank_rd_addr_q    <= '0;
        sram_rd_client_q  <= '0;
        sram_rd_tag_q     <= '0;
        sram_out_vld_q    <= 1'b0;
        sram_out_client_q <= '0;
        sram_out_tag_q    <= '0;
        skid_rd_ptr_q     <= '0;
        skid_wr_ptr_q     <= '0;
        skid_count_q      <= '0;
        rd_credit_q       <= RD_CNT_W'(RD_SKID_DEPTH);
      end else begin
        rd_rr_q      <= rd_rr_d;
        bank_rd_en_q <= rd_grant;
        if (rd_grant) begin
          bank_rd_addr_q   <= rd_win_addr;
          sram_rd_client_q <= rd_win_id;
          sram_rd_tag_q    <= rd_win_tag;
        end

        sram_out_vld_q <= bank_rd_en_q;
        if (bank_rd_en_q) begin
          sram_out_client_q <= sram_rd_client_q;
          sram_out_tag_q    <= sram_rd_tag_q;
        end

        skid_rd_ptr_q <= skid_rd_ptr_d;
        skid_wr_ptr_q <= skid_wr_ptr_d;
        skid_count_q  <= skid_count_d;
        rd_credit_q   <= rd_credit_d;
      end
    end

    // Unreset bulk read skid buffer storage
    always_ff @(posedge clk) begin
      if (rst_n && skid_push) begin
        case (skid_wr_ptr_q)
          2'd0: begin
            skid_client_q[0] <= sram_out_client_q;
            skid_tag_q[0]    <= sram_out_tag_q;
            skid_data_q[0]   <= sram_read_q[gb];
          end
          2'd1: begin
            skid_client_q[1] <= sram_out_client_q;
            skid_tag_q[1]    <= sram_out_tag_q;
            skid_data_q[1]   <= sram_read_q[gb];
          end
          default: begin
            skid_client_q[2] <= sram_out_client_q;
            skid_tag_q[2]    <= sram_out_tag_q;
            skid_data_q[2]   <= sram_read_q[gb];
          end
        endcase
      end
    end

`ifndef SYNTHESIS
    int assert_rd_grants_cnt;
    int assert_wr_grants_cnt;
    int assert_ack_pipe_cnt;

    always_comb begin
      assert_rd_grants_cnt = 0;
      assert_wr_grants_cnt = 0;
      for (int c = 0; c < NUM_CLIENTS; c++) begin
        assert_rd_grants_cnt = assert_rd_grants_cnt + int'(rd_req_rdy_vec[c]);
        assert_wr_grants_cnt = assert_wr_grants_cnt + int'(wr_req_rdy_vec[c]);
      end
      assert_ack_pipe_cnt = 0;
      for (int st = 0; st < L_ACK; st++) begin
        assert_ack_pipe_cnt = assert_ack_pipe_cnt + int'(ack_pipe_vld_q[st]);
      end
    end

    always_ff @(posedge clk) begin
      if (rst_n) begin
        assert (assert_rd_grants_cnt <= 1)
          else $error("vbw_tmem_partition: bank %0d granted multiple reads", gb);
        assert (assert_wr_grants_cnt <= 1)
          else $error("vbw_tmem_partition: bank %0d granted multiple writes", gb);
        if (rd_grant && wr_grant) begin
          assert (rd_win_addr != wr_win_addr)
            else $error("vbw_tmem_partition: bank %0d same-word RW grant", gb);
        end

        assert ((3'(rd_credit_q) + 3'(bank_rd_en_q) + 3'(sram_out_vld_q)
                 + 3'(skid_count_q)) == 3'd3)
          else $error("vbw_tmem_partition: bank %0d rd credit accounting mismatch", gb);
        if (rd_grant) begin
          assert (rd_credit_q != RD_CNT_W'(0))
            else $error("vbw_tmem_partition: bank %0d rd credit underflow", gb);
        end
        if (skid_push) begin
          assert (skid_count_q < RD_CNT_W'(RD_SKID_DEPTH))
            else $error("vbw_tmem_partition: bank %0d read skid overflow", gb);
        end
        if (skid_pop) begin
          assert (skid_count_q != RD_CNT_W'(0))
            else $error("vbw_tmem_partition: bank %0d read skid underflow", gb);
        end

        assert (ack_credits_q <= ACK_CNT_W'(ACK_FIFO_DEPTH))
          else $error("vbw_tmem_partition: bank %0d ack credit overflow", gb);
        assert (ack_fifo_count_q <= ACK_CNT_W'(ACK_FIFO_DEPTH))
          else $error("vbw_tmem_partition: bank %0d ack FIFO count overflow", gb);
        assert ((int'(ack_credits_q) + assert_ack_pipe_cnt + int'(ack_fifo_count_q))
                == ACK_FIFO_DEPTH)
          else $error("vbw_tmem_partition: bank %0d ack credit accounting mismatch", gb);
        if (wr_grant) begin
          assert (ack_credits_q != ACK_CNT_W'(0))
            else $error("vbw_tmem_partition: bank %0d ack credit underflow", gb);
        end
        if (ack_fifo_push) begin
          assert (ack_fifo_count_q < ACK_CNT_W'(ACK_FIFO_DEPTH))
            else $error("vbw_tmem_partition: bank %0d ack FIFO overflow", gb);
        end
        if (ack_fifo_pop) begin
          assert (ack_fifo_count_q != ACK_CNT_W'(0))
            else $error("vbw_tmem_partition: bank %0d ack FIFO underflow", gb);
        end
      end
    end
`endif
  end

  logic _unused_ok;
  assign _unused_ok = &{
    1'b0,
    test_rd_stall_i,
    test_rd_rsp_stall_i,
    test_wr_stall_i,
    test_wr_ack_stall_i
  };

`ifndef SYNTHESIS
  initial begin
    assert (L_ACK >= 2)
      else $fatal(1, "vbw_tmem_partition: L_ACK must be >= 2");
    assert (NUM_WIN_PORTS >= 1)
      else $fatal(1, "vbw_tmem_partition: NUM_WIN_PORTS must be >= 1");
    assert (TC_RD_TAG_W >= 1 && TC_WR_TAG_W >= 1 && WIN_RD_TAG_W >= 1 && WIN_WR_TAG_W >= 1)
      else $fatal(1, "vbw_tmem_partition: tag widths must be >= 1");
  end
`endif
endmodule

`default_nettype wire
