// Packed transactions share a single definition across the SIM and FPGA profiles.
// Lane zero and byte zero occupy the least significant slices of packed arrays.
package openbpu4_pkg;
  localparam logic [63:0] IramBase = 64'h8000_0000;
  localparam logic [63:0] SmemBase = 64'h0800_0000;
  localparam logic [63:0] DdrBase  = 64'h1_0000_0000;
  localparam logic [63:0] DonePc   = 64'h8000_4000;

  typedef struct packed {
    logic [1:0] funct7_lo;
    logic [2:0] funct3;
    logic [4:0] rd;
    logic [7:0] simt_mask;
    logic rs1_uniform, rs2_uniform;
    logic [63:0] rs1, rs2;
  } custom2_req_t;

  typedef struct packed {
    logic [2:0] wid;
    logic [4:0] rd;
    logic is_async_win, park_warp;
    logic [31:0] status;
  } custom2_sync_rsp_t;

  typedef struct packed {
    logic [2:0] wid;
    logic [4:0] rd;
    logic [7:0] lane_mask;
    logic [511:0] data;
  } async_ireg_wr_t;

  typedef struct packed {
    logic [2:0] wid;
    logic [3:0] freg_idx;
    logic [7:0] lane_mask;
    logic set_dirty_fs;
    logic [255:0] data32;
  } win_freg_wr_t;

  typedef struct packed {
    logic [2:0] wid;
    logic [3:0] freg_idx;
  } win_freg_rd_req_t;

  typedef struct packed {
    logic [2:0] wid;
    logic [1:0] fmt, n_code;
    logic a_tmem, accum;
    logic [1:0] a_rg;
    logic [15:0] a_addr, b_offset;
    logic [1:0] d_rg;
    logic [8:0] d_col;
    logic [1:0] sa_rg;
    logic [8:0] sa_col;
    logic [1:0] sb_rg;
    logic [8:0] sb_col;
    logic [2:0] layout;
    logic [5:0] pitch;
    logic [8:0] footer_line;
    logic [2:0] scale_idx;
  } mma_cmd_t;

  typedef struct packed {
    logic [2:0] wid;
    logic [4:0] rd;
    logic [2:0] op;
    logic [10:0] x, y, z;
    logic [15:0] smem;
    logic [2:0] scale_idx;
    logic mode, slot;
    logic [31:0] floor_bits;
  } vec_cmd_t;

  typedef struct packed {
    logic [2:0] wid;
    logic [3:0] bar_slot;
  } commit_req_t;

  typedef struct packed {
    logic [2:0] wid;
    logic [4:0] rd;
    logic [1:0] op, rg;
    logic [8:0] col;
  } win_cmd_t;

  typedef struct packed {
    logic busy, is_st16;
    logic [1:0] rg;
    logic [8:0] col_lo, col_hi;
  } win_active_t;

  typedef struct packed {
    logic [1:0] elem_log2;
    logic [9:0] tile_lines;
    logic [31:0] total_bursts;
    logic [63:0] global_base;
  } tma_desc_t;

  typedef struct packed {
    logic [2:0] slot;
    tma_desc_t desc;
  } tma_desc_wr_t;

  typedef struct packed {
    logic [63:0] global_addr;
    logic [8:0] smem_row;
    logic [9:0] tile_lines;
    logic bar_en;
    logic [3:0] bar_slot;
  } tma_issue_req_t;

  typedef struct packed {
    logic [3:0] bar_slot;
    logic [16:0] bytes;
  } tma_complete_tx_t;

  typedef struct packed {
    logic [2:0] op, wid;
    logic [3:0] slot;
    logic [23:0] arg;
  } bar_router_req_t;

  typedef struct packed {
    logic legal, park_warp;
    logic [31:0] status;
  } bar_router_rsp_t;

  typedef struct packed {
    logic [57:0] line_addr;
    logic [2:0] burst_tag;
  } tma_l2_rd_req_t;

  typedef struct packed {
    logic [2:0] burst_tag;
    logic [511:0] data;
    logic err;
  } tma_l2_rd_rsp_t;

  typedef struct packed {
    logic [57:0] line_addr;
  } l1d_l2_rd_req_t;

  typedef struct packed {
    logic [511:0] data;
    logic err;
  } l1d_l2_rd_rsp_t;

  typedef struct packed {
    logic [57:0] line_addr;
    logic [511:0] wdata;
    logic [63:0] wstrb;
  } l1d_l2_wr_req_t;

  typedef struct packed {
    logic [8:0] line;
    logic [4:0] tag;
  } tc_smem_rd_req_t;

  typedef struct packed {
    logic [1023:0] data;
    logic [4:0] tag;
  } tc_smem_rd_rsp_t;

  typedef struct packed {
    logic [8:0] row;
    logic [1:0] tag;
    logic [1023:0] data;
  } tma_smem_wr_req_t;

  typedef struct packed {
    logic is_write;
    logic [7:0] lane_mask;
    logic [7:0][15:0] addr;
    logic [7:0][1:0] size;
    logic [7:0][63:0] wdata;
  } lsu_smem_req_t;

  typedef struct packed {
    logic is_write;
    logic [7:0] lane_mask;
    logic [7:0][63:0] addr;
    logic [7:0][1:0] size;
    logic [7:0][63:0] wdata;
  } lsu_gmem_req_t;

  typedef struct packed {
    logic [7:0] lane_mask;
    logic [7:0][63:0] rdata;
  } lsu_smem_rsp_t;
  typedef lsu_smem_rsp_t lsu_gmem_rsp_t;

  // IDX keeps the TMA line format, with an independent source and tag space.
  typedef tma_l2_rd_req_t idx_l2_rd_req_t;
  typedef tma_l2_rd_rsp_t idx_l2_rd_rsp_t;
  typedef struct packed {
    logic [2:0] wid;
    logic [4:0] rd;
    logic [3:0] slot;
    logic dest, parity;
  } idx_probe_ctx_t;
  typedef struct packed {
    logic [2:0] wid;
    logic [3:0] slot;
    logic dest, parity;
  } idx_start_t;
  typedef struct packed {
    logic [8:0] row;
    logic [1023:0] data;
  } idx_smem_wr_req_t;
  typedef struct packed {
    logic [5:0] zero;
    logic key_slot;
    logic [4:0] chunk;
    logic high;
    logic [3:0] t;
  } idx_dot_tag_t;
  typedef struct packed {
    logic [31:0] cookie;
    logic [15:0] group;
    logic [5:0] lane;
    logic [2:0] field;
  } idx_fault_info_t;
  typedef struct packed {
    logic [15:0] total_groups;
    logic [19:0] live_keys_j;
    logic [57:0] qval_line, qscale_line, weight_line, kval_line, kscale_line;
  } idx_job_cfg_t;
  typedef struct packed {
    logic [15:0] group;
    logic slot;
    logic [4:0] live;
  } idx_grp_req_t;
  typedef struct packed {
    logic valid;
    logic [15:0] group;
    logic [5:0] lane;
    logic [2:0] field;
  } idx_num_fault_t;
  typedef struct packed {
    logic [31:0] base_id;
    logic [4:0] count;
  } idx_csa_rsv_t;

  typedef struct packed {
    logic [63:0] idx_accept_cnt, idx_reject_cnt, idx_groups_cnt;
    logic [63:0] idx_smem_rd_cnt, idx_smem_wr_cnt, idx_smem_ack_cnt, idx_arrive_cnt;
    logic [63:0] stall_setup_fetch_cycles, stall_sink_cycles, stall_smem_grant_cycles;
  } idx_ctrl_perf_t;
  typedef struct packed {
    logic [63:0] l2_rd_req_bytes, l2_rd_rsp_bytes;
    logic [63:0] stall_tag_busy_cycles, stall_l2_req_cycles, stall_miss_wait_cycles;
  } idx_fetch_perf_t;
  typedef struct packed {
    logic [63:0] k64_fires, useful_lanes, stall_missing_operand_cycles;
    logic [63:0] stall_native_prio_cycles, stall_hi_bank_credit_cycles;
  } idx_issue_perf_t;
  typedef struct packed {
    logic [63:0] csa_regions_done, winner_count;
    logic [63:0] select_busy_cycles, rsv_backpressure_cycles;
  } idx_select_perf_t;

  // The first named field of each bank maps to its lowest CSR address.
  typedef logic [23:0][63:0] idx_totals_t;
  typedef logic [33:0][63:0] idx_snapshot_t;
  typedef struct packed {
    logic [63:0] ts_idx_admit, ts_first_key_rsp, ts_last_key_rsp;
    logic [63:0] ts_first_dot_issue, ts_last_dot_issue, ts_last_sel_close;
    logic [63:0] ts_last_sel_merge, ts_last_smem_grant, ts_last_smem_ack, ts_barrier_wake;
  } idx_time_t;
  typedef struct packed {
    logic [63:0] idx_submit_accept_cnt, idx_submit_reject_cnt;
    logic [63:0] idx_rd_req_cnt, idx_rd_rsp_cnt, idx_rd_req_bytes, idx_rd_bytes;
    logic [63:0] idx_k64_beat_cnt, idx_k64_useful_lane_cnt;
    logic [63:0] native_k16_beat_cnt, native_k64_beat_cnt, simul_k16_idx_k64_cnt;
    logic [63:0] idx_groups_cnt, idx_csa_regions_cnt, idx_winners_cnt;
    logic [63:0] idx_smem_wr_cnt, idx_smem_wr_ack_cnt, idx_arrive_cnt;
    logic [63:0] stall_no_tag_cnt, stall_l2_wait_cnt, stall_missing_op_cnt;
    logic [63:0] stall_native_prio_cnt, stall_reduce_select_cnt;
    logic [63:0] stall_smem_grant_cnt, stall_no_slot_cnt;
    idx_time_t timestamps;
    logic [6:0] stall_reason_mask;
  } idx_perf_t;

  // The lowest word in each CSR bank holds the CTA release count.
  typedef struct packed {
    logic [31:0] mma_to_store_cycles, mma_window_cycles, tma_mma_cycles;
    logic [31:0] gmem_fences, smem_fences, phase_tests, phase_waits;
    logic [31:0] expected_bytes, commits, barrier_flips;
    logic [31:0] d_words, fp4_beats, wide_beats, mma_commands;
    logic [31:0] tma_lines, tma_bursts, tma_commands, cta_releases;
  } core_perf_t;
endpackage
