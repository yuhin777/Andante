// U250 two-core kernel. The AXI4-Lite register map is documented below.
module openbpu4_u250_wrapper
  import openbpu4_pkg::*;
#(parameter bit ATTENTION_ONLY = 1'b0,
  parameter bit ENABLE_K32 = 1'b0,
  parameter bit ENABLE_DIRECT = 1'b0,
  parameter bit ENABLE_VEC = 1'b0,
  parameter bit ENABLE_FOLD = 1'b0, parameter bit ENABLE_IDX = 1'b0) (
  input  logic           clk,
  input  logic           rst_n,
  input  logic           s_axi_control_awvalid,
  output logic           s_axi_control_awready,
  input  logic [11:0]    s_axi_control_awaddr,
  input  logic           s_axi_control_wvalid,
  output logic           s_axi_control_wready,
  input  logic [31:0]    s_axi_control_wdata,
  input  logic [3:0]     s_axi_control_wstrb,
  output logic           s_axi_control_bvalid,
  input  logic           s_axi_control_bready,
  output logic [1:0]     s_axi_control_bresp,
  input  logic           s_axi_control_arvalid,
  output logic           s_axi_control_arready,
  input  logic [11:0]    s_axi_control_araddr,
  output logic           s_axi_control_rvalid,
  input  logic           s_axi_control_rready,
  output logic [31:0]    s_axi_control_rdata,
  output logic [1:0]     s_axi_control_rresp,
  output logic           m_axi_arvalid,
  input  logic           m_axi_arready,
  output logic [3:0]     m_axi_arid,
  output logic [63:0]    m_axi_araddr,
  output logic [7:0]     m_axi_arlen,
  output logic [2:0]     m_axi_arsize,
  output logic [1:0]     m_axi_arburst,
  input  logic           m_axi_rvalid,
  output logic           m_axi_rready,
  input  logic [3:0]     m_axi_rid,
  input  logic [511:0]   m_axi_rdata,
  input  logic [1:0]     m_axi_rresp,
  input  logic           m_axi_rlast,
  output logic           m_axi_awvalid,
  input  logic           m_axi_awready,
  output logic [3:0]     m_axi_awid,
  output logic [63:0]    m_axi_awaddr,
  output logic [7:0]     m_axi_awlen,
  output logic [2:0]     m_axi_awsize,
  output logic [1:0]     m_axi_awburst,
  output logic           m_axi_wvalid,
  input  logic           m_axi_wready,
  output logic [511:0]   m_axi_wdata,
  output logic [63:0]    m_axi_wstrb,
  output logic           m_axi_wlast,
  input  logic           m_axi_bvalid,
  output logic           m_axi_bready,
  input  logic [3:0]     m_axi_bid,
  input  logic [1:0]     m_axi_bresp
);

  // Register byte offsets. All 64-bit values use the low word first.
  // 00: bit 0 start (write one), 1 done, 2 idle, 3 ready (read).
  // 10: code_buffer, 18: data_buffer, 20: ddr_bytes, 28: expected CTAs
  // per core (32 bits), 30: timeout_cycles. Writes while busy return SLVERR.
  // 38: first_err[3:0], core_id[8]. 3c: cores_idle[1:0], L1D drained[9:8],
  // L2 drained[16], preload drained[17]. 40: err_addr, 48: elapsed_cycles.
  // 50/54/58/5c: L2 hits, primary misses, TMA hits, L1D hits. 60: total CTAs.
  // 64: core 0/1 scheduler, MMA, TMA, barrier and window idle in bits 4:0/12:8.
  // 100/200: core 0/1 run counters, +80: last CTA. Each bank contains
  // core_perf_t, least significant word first, starting with cta_releases.
  localparam int PerfWords = $bits(core_perf_t) / 32;
  typedef enum logic [2:0] {IDLE, PRE_AR, PRE_R, PRE_COPY, EXECUTE, FAILED} state_t;
  state_t state_q;
  logic [63:0] code_q, data_q, bytes_q, timeout_q;
  logic [31:0] ctas_q, merged_rows;
  logic [10:0] scan_rows_q;
  logic [64:0] code_end, data_end;
  logic [8:0] line_q;
  logic [2:0] word_q;
  logic [511:0] beat_q;
  logic [63:0] preload_addr;
  logic preload, preload_error, done, idle, config_ok, launch;
  logic aw_q, w_q, aw_fire, w_fire, write_pair, write_ok, start, accepted_idle_q;
  logic [1:0][4:0] engines_idle;
  logic [11:0] awaddr_q;
  logic [31:0] wdata_q, wmask_q, read_data;
  logic read_ok, perf_sel;
  logic [4:0] perf_word;
  logic [PerfWords-1:0][31:0] perf_bank;
  logic [3:0] first_err;
  logic err_core;
  logic [63:0] err_addr, elapsed;
  logic [31:0] hits, misses, tma_hits, l1d_hits;
  logic [1:0] cores_idle, l1d_drained;
  logic l2_drained;
  core_perf_t [1:0] totals, snapshots;
  idx_totals_t [1:0] idx_totals;
  idx_snapshot_t [1:0] idx_snapshots;
  idx_fault_info_t idx_fault;
  logic [12:0][63:0] l2_idx_perf;
  logic [5:0] idx_field;
  logic [63:0] idx_value;

  logic l2_arvalid, l2_rready;
  logic [3:0] l2_arid;
  logic [63:0] l2_araddr;
  logic [7:0] l2_arlen;
  logic [2:0] l2_arsize;
  logic [1:0] l2_arburst;

  assign code_end = {1'b0, code_q} + 65'd32768;
  assign data_end = {1'b0, data_q} + {1'b0, bytes_q};
  assign config_ok = (code_q[5:0] | data_q[5:0] | bytes_q[5:0]) == 0 &&
                     bytes_q >= 64'h0100_0000 && bytes_q <= 64'h1_0000_0000 &&
                     code_end <= (65'd1 << 64) && data_end <= (65'd1 << 64);
  assign idle = state_q == IDLE && l2_drained && (&l1d_drained);

  // Capture each half independently. Keep the configuration unchanged
  // from launch through the last outstanding R/B, including failed runs.
  assign s_axi_control_awready = !aw_q && !s_axi_control_bvalid;
  assign s_axi_control_wready = !w_q && !s_axi_control_bvalid;
  assign aw_fire = s_axi_control_awvalid && s_axi_control_awready;
  assign w_fire = s_axi_control_wvalid && s_axi_control_wready;
  assign write_pair = aw_q && w_q;
  assign start = awaddr_q == 12'h000 && wmask_q[0] && wdata_q[0];
  assign launch = write_pair && start && write_ok;
  assign write_ok = accepted_idle_q && idle && (!start || config_ok) &&
      ((ENABLE_FOLD && awaddr_q == 12'h02c && merged_rows <= 32'd1024) ||
       awaddr_q inside {12'h000, 12'h010, 12'h014, 12'h018, 12'h01c, 12'h020,
                        12'h024, 12'h028, 12'h030, 12'h034});

  function automatic logic [31:0] merge_bytes(input logic [31:0] old);
    return (old & ~wmask_q) | (wdata_q & wmask_q);
  endfunction

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      accepted_idle_q <= 1'b0;
      aw_q <= 1'b0;
      w_q <= 1'b0;
      s_axi_control_bvalid <= 1'b0;
      code_q <= '0;
      data_q <= '0;
      bytes_q <= '0;
      ctas_q <= '0;
      timeout_q <= '0;
    end else begin
      // Require the wrapper to be idle at every arriving write half and on decode.
      if (aw_fire || w_fire) begin
        accepted_idle_q <= (!aw_q && !w_q) ? idle : (accepted_idle_q && idle);
      end
      if (aw_fire) begin
        aw_q <= 1'b1;
        awaddr_q <= s_axi_control_awaddr;
      end
      if (w_fire) begin
        w_q <= 1'b1;
        wdata_q <= s_axi_control_wdata;
        for (int b = 0; b < 4; b++) wmask_q[8*b +: 8] <= {8{s_axi_control_wstrb[b]}};
      end
      if (s_axi_control_bready) s_axi_control_bvalid <= 1'b0;
      if (write_pair) begin
        aw_q <= 1'b0;
        w_q <= 1'b0;
        s_axi_control_bvalid <= 1'b1;
        s_axi_control_bresp <= write_ok ? 2'b00 : 2'b10;
        if (write_ok) begin
          case (awaddr_q)
            12'h010: code_q[31:0] <= merge_bytes(code_q[31:0]);
            12'h014: code_q[63:32] <= merge_bytes(code_q[63:32]);
            12'h018: data_q[31:0] <= merge_bytes(data_q[31:0]);
            12'h01c: data_q[63:32] <= merge_bytes(data_q[63:32]);
            12'h020: bytes_q[31:0] <= merge_bytes(bytes_q[31:0]);
            12'h024: bytes_q[63:32] <= merge_bytes(bytes_q[63:32]);
            12'h028: ctas_q <= merge_bytes(ctas_q);
            12'h030: timeout_q[31:0] <= merge_bytes(timeout_q[31:0]);
            12'h034: timeout_q[63:32] <= merge_bytes(timeout_q[63:32]);
            default: ; // CONTROL is decoded by the launch FSM.
          endcase
        end
      end
    end
  end

  // Isolate the optional register so the native build has no row state
  // even with the wrapper and cluster synthesized as separate hierarchies.
  if (ENABLE_FOLD) begin : gen_scan_rows
    assign merged_rows = merge_bytes({21'd0,scan_rows_q});
    always_ff @(posedge clk) begin
      if (!rst_n) scan_rows_q <= '0;
      else if (write_pair && write_ok && awaddr_q == 12'h02c)
        scan_rows_q <= merged_rows[10:0];
    end
  end else begin : gen_no_scan_rows
    assign merged_rows = '0;
    assign scan_rows_q = '0;
  end

  // Accept one read at a time. The response handshake frees the slot for
  // the following cycle, keeping ARREADY independent of the RREADY input.
  assign s_axi_control_arready = !s_axi_control_rvalid;
  always_comb begin
    perf_word = s_axi_control_araddr[6:2];
    perf_sel = (s_axi_control_araddr[11:10] == 2'b00) &&
               (s_axi_control_araddr[9:8] inside {2'b01, 2'b10}) &&
               (s_axi_control_araddr[1:0] == 2'b00) &&
               (perf_word < 5'(PerfWords));
    perf_bank = s_axi_control_araddr[7] ? snapshots[s_axi_control_araddr[9]]
                                        : totals[s_axi_control_araddr[9]];
    // Each 64-bit field is little endian. Field zero is at the MSB
    // of its packed IDX bank, unlike the native perf_word ordering.
    idx_field = s_axi_control_araddr[8:3];
    idx_value = '0;
    read_ok = 1'b1;
    case (s_axi_control_araddr)
      12'h000: read_data = {28'b0, idle, idle, done, 1'b0};
      12'h010: read_data = code_q[31:0];
      12'h014: read_data = code_q[63:32];
      12'h018: read_data = data_q[31:0];
      12'h01c: read_data = data_q[63:32];
      12'h020: read_data = bytes_q[31:0];
      12'h024: read_data = bytes_q[63:32];
      12'h028: read_data = ctas_q;
      12'h030: read_data = timeout_q[31:0];
      12'h034: read_data = timeout_q[63:32];
      12'h038: read_data = {23'b0, err_core, 4'b0, first_err};
      12'h03c: read_data = {14'b0, !preload, l2_drained, 6'b0, l1d_drained, 6'b0, cores_idle};
      12'h040: read_data = err_addr[31:0];
      12'h044: read_data = err_addr[63:32];
      12'h048: read_data = elapsed[31:0];
      12'h04c: read_data = elapsed[63:32];
      12'h050: read_data = hits;
      12'h054: read_data = misses;
      12'h058: read_data = tma_hits;
      12'h05c: read_data = l1d_hits;
      12'h060: read_data = totals[0].cta_releases + totals[1].cta_releases;
      12'h064: read_data = {ENABLE_IDX, ENABLE_FOLD, 17'b0, engines_idle[1], 3'b0, engines_idle[0]};
      default: begin
        read_ok = perf_sel;
        read_data = perf_sel ? perf_bank[perf_word] : 32'b0;
        if ((ENABLE_IDX || ENABLE_FOLD) && s_axi_control_araddr[1:0] == 0) begin
          if (ENABLE_FOLD && s_axi_control_araddr == 12'h02c) begin
            read_ok = 1'b1;
            read_data = {21'd0,scan_rows_q};
          end else if (s_axi_control_araddr == 12'h068 || s_axi_control_araddr == 12'h06c) begin
            read_ok = 1'b1;
            read_data = s_axi_control_araddr[2] ? {7'd0, idx_fault[24:0]} : idx_fault.cookie;
          end else if (ENABLE_IDX && s_axi_control_araddr[11:10] == 2'b01 && idx_field < 6'd58) begin
            read_ok = 1'b1;
            if (idx_field < 6'd24)
              idx_value = idx_totals[s_axi_control_araddr[9]][23 - int'(idx_field)];
            else
              idx_value = idx_snapshots[s_axi_control_araddr[9]][6'd57 - idx_field];
            read_data = s_axi_control_araddr[2] ? idx_value[63:32] : idx_value[31:0];
          end else if (s_axi_control_araddr[11:7] == 5'h10 && idx_field[3:0] < 4'd13) begin
            read_ok = 1'b1;
            idx_value = l2_idx_perf[12 - int'(idx_field[3:0])];
            read_data = s_axi_control_araddr[2] ? idx_value[63:32] : idx_value[31:0];
          end
        end
      end
    endcase
  end
  always_ff @(posedge clk) begin
    if (!rst_n) begin
      s_axi_control_rvalid <= 1'b0;
    end else if (s_axi_control_arvalid && s_axi_control_arready) begin
      s_axi_control_rvalid <= 1'b1;
      s_axi_control_rdata <= read_data;
      s_axi_control_rresp <= read_ok ? 2'b00 : 2'b10;
    end else if (s_axi_control_rready) begin
      s_axi_control_rvalid <= 1'b0;
    end
  end

  // There is only one preload ID in flight. The read master changes owners
  // after the last word has been written or the failing response consumed.
  assign preload = state_q inside {PRE_AR, PRE_R, PRE_COPY};
  assign preload_addr = code_q + {49'b0, line_q, 6'b0};
  assign preload_error = state_q == PRE_R && m_axi_rvalid && m_axi_rresp != 0;
  assign m_axi_arvalid = preload ? state_q == PRE_AR : l2_arvalid;
  assign m_axi_arid = preload ? 4'b0 : l2_arid;
  assign m_axi_araddr = preload ? preload_addr : l2_araddr;
  assign m_axi_arlen = preload ? 8'b0 : l2_arlen;
  assign m_axi_arsize = preload ? 3'd6 : l2_arsize;
  assign m_axi_arburst = preload ? 2'd1 : l2_arburst;
  assign m_axi_rready = preload ? state_q == PRE_R : l2_rready;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      state_q <= IDLE;
      line_q <= '0;
      word_q <= '0;
    end else begin
      case (state_q)
        IDLE: if (launch) begin
          state_q <= PRE_AR;
          line_q <= '0;
        end
        PRE_AR: if (m_axi_arready) state_q <= PRE_R;
        PRE_R: if (m_axi_rvalid) begin
          if (preload_error) state_q <= FAILED;
          else begin
            state_q <= PRE_COPY;
            beat_q <= m_axi_rdata;
            word_q <= '0;
          end
        end
        PRE_COPY: begin
          if (word_q == 3'd7) begin
            state_q <= line_q == 9'd511 ? EXECUTE : PRE_AR;
            line_q <= line_q + 9'd1;
          end
          word_q <= word_q + 3'd1;
        end
        default: if (done) state_q <= IDLE;
      endcase
    end
  end

  openbpu4_cluster_top #(.ATTENTION_ONLY(ATTENTION_ONLY), .ENABLE_K32(ENABLE_K32), .ENABLE_DIRECT(ENABLE_DIRECT), .ENABLE_VEC(ENABLE_VEC),
    .NUM_CORES(2), .DOT_P(2), .L2_BYTES(131072), .ENABLE_IDX(ENABLE_IDX), .ENABLE_FOLD(ENABLE_FOLD)
  ) cluster (
    .idx_totals_o(idx_totals), .idx_snapshot_o(idx_snapshots),
    .l2_idx_perf_o(l2_idx_perf), .idx_fault_info_o(idx_fault),
    .clk, .rst_n, .launch_clear_i(launch), .core_run_en_i(state_q == EXECUTE),
    .preload_drained_i(!preload), .preload_err_valid_i(preload_error),
    .preload_err_addr_i(preload_addr), .code_buffer_i(code_q), .data_buffer_i(data_q),
    .scan_rows_i(scan_rows_q), .ddr_bytes_i(bytes_q), .expected_ctas_per_core_i(ctas_q), .timeout_cycles_i(timeout_q),
    .iram_preload_we_i(state_q == PRE_COPY), .iram_preload_addr_i({line_q, word_q}),
    .iram_preload_wdata_i(beat_q[64*word_q +: 64]),
    .m_axi_arvalid(l2_arvalid), .m_axi_arready(!preload && m_axi_arready),
    .m_axi_arid(l2_arid), .m_axi_araddr(l2_araddr), .m_axi_arlen(l2_arlen),
    .m_axi_arsize(l2_arsize), .m_axi_arburst(l2_arburst),
    .m_axi_rvalid(!preload && m_axi_rvalid), .m_axi_rready(l2_rready),
    .m_axi_rid, .m_axi_rdata, .m_axi_rresp, .m_axi_rlast,
    .m_axi_awvalid, .m_axi_awready, .m_axi_awid, .m_axi_awaddr, .m_axi_awlen,
    .m_axi_awsize, .m_axi_awburst, .m_axi_wvalid, .m_axi_wready, .m_axi_wdata,
    .m_axi_wstrb, .m_axi_wlast, .m_axi_bvalid, .m_axi_bready, .m_axi_bid, .m_axi_bresp,
    .cluster_done_o(done), .first_err_o(first_err), .err_core_id_o(err_core),
    .err_addr_o(err_addr), .perf_counters_o(totals), .per_cta_snapshot_o(snapshots),
    .l2_hit_cnt_o(hits), .l2_miss_cnt_o(misses), .l2_tma_hit_cnt_o(tma_hits),
    .l2_l1d_hit_cnt_o(l1d_hits), .elapsed_cycles_o(elapsed), .cores_idle_o(cores_idle),
    .engines_idle_o(engines_idle),
    .l1d_drained_o(l1d_drained), .l2_drained_o(l2_drained)
  );

`ifndef SYNTHESIS
  always_ff @(posedge clk) begin
    if (rst_n && preload) begin
      assert (!l2_arvalid && !m_axi_awvalid && !m_axi_wvalid);
      if (state_q == PRE_R && m_axi_rvalid) assert (m_axi_rlast && m_axi_rid == 0);
    end
  end
`endif
endmodule
