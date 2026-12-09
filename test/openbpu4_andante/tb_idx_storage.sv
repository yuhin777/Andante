// Stress the two-region selector independently of dot and memory service time.
module tb_idx_storage import openbpu4_pkg::*;
#(parameter int unsigned DOT_P = 4);
  logic clk, rst_n, cta_clear, cta_active_i, job_init_valid;
  idx_job_cfg_t job_cfg;
  logic csa_rsv_valid_i, csa_rsv_ready_o;
  idx_csa_rsv_t csa_rsv_payload_i;
  logic exp_row_start_i;
  logic [3:0] exp_row_idx_i;
  logic exp_word_valid_o, exp_row_done_o, select_drained_o;
  logic [4:0] exp_word_idx_o;
  logic [31:0] exp_word_data_o;
  logic msa_blk_ready_valid_i;
  idx_msa_blk_t msa_blk_ready_i;
  logic [5:0] msa_max_rd_addr_o;
  logic [31:0] msa_max_rd_data_i;
  logic [1:0] msa_bank_rel_o;
  logic csa_rank_wr_valid_i, csa_rank_wr_last_grp_i;
  logic [31:0] csa_rank_wr_data_i;
  logic sel_close_o, sel_merge_o;
  logic [9:0] sel_winners_o;
  idx_select_perf_t idx_select_perf_o;
  logic [31:0] expected [512];
  logic [31:0] sample [32];
  int closes, merges;
  logic probe_done, fetch_done;

  openbpu4_idx_select #(.DOT_P(DOT_P)) dut (.*);
  tb_idx_probe #(.DOT_P(DOT_P)) probes (.clk, .rst_n, .done(probe_done));
  tb_idx_tags #(.DOT_P(DOT_P)) tags (.clk, .rst_n, .done(fetch_done));
  assign msa_max_rd_data_i = sample[msa_max_rd_addr_o[4:0]];
  initial clk = 1'b0;
  always #5 clk = ~clk;
  initial #2500000 $fatal(1, "storage timeout");

  always_ff @(posedge clk) begin
    if (!rst_n || job_init_valid) begin
      closes <= 0;
      merges <= 0;
    end else begin
      if (sel_close_o) closes <= closes + 1;
      if (sel_merge_o) merges <= merges + 1;
      if (job_cfg.live_keys_j == '0 && (dut.w_rd_en || dut.w_wr_en || dut.r_rd_en || dut.r_wr_en))
        $fatal(1, "empty job touched a memory");
    end
  end

  task automatic start_job(input logic [1:0] mode, input int rows, input int forced_id, input int keys);
    if (!select_drained_o) $fatal(1, "selector not drained before admission");
    job_cfg = '0;
    job_cfg.mode = mode;
    job_cfg.rows = 6'(rows);
    job_cfg.forced_block = 12'(forced_id);
    job_cfg.live_keys_j = 20'(keys);
    job_cfg.total_groups = 16'((keys + 15) / 16);
    job_init_valid = 1'b1;
    @(negedge clk);
    job_init_valid = 1'b0;
    for (int k = 0; k < 512; k++) expected[k] = '1;
  endtask

  task automatic check_export(input int nrows, input int winners);
    for (int r = 0; r < nrows; r++) begin
      if (!select_drained_o) $fatal(1, "export before drain");
      exp_row_idx_i = 4'(r);
      for (int e = 0; e < 34; e++) begin
        exp_row_start_i = e == 0;
        #1;
        if (sel_winners_o !== (e == 0 && r == 0 ? 10'(winners) : 10'd0))
          $fatal(1, "winner credit row %0d edge %0d", r, e);
        if (exp_word_valid_o !== (e >= 2) || exp_row_done_o !== (e == 33))
          $fatal(1, "export timing row %0d edge %0d", r, e);
        if (e >= 2 && (exp_word_idx_o !== 5'(e-2) || exp_word_data_o !== expected[32*r+e-2]))
          $fatal(1, "row %0d word %0d expected %h got %h", r, e-2, expected[32*r+e-2], exp_word_data_o);
        @(negedge clk);
      end
    end
  endtask

  // Count strictly better (rank, ID) pairs independently of SRAM regions.
  function automatic logic [31:0] score(input int id, input bit tied);
    if (tied) return 32'h8000_0000;
    return 32'h8000_0000 ^ (32'((id * 829 + 19) % 211) * 32'h0080_21b7);
  endfunction

  task automatic csa(input int keys, input bit tied);
    int count, kept, better;
    start_job(2'd1, 1, 0, keys);
    kept = 0;
    for (int id = 0; id < keys; id++) begin
      better = 0;
      for (int j = 0; j < keys; j++) begin
        if (score(j, tied) > score(id, tied) || (score(j, tied) == score(id, tied) && j > id))
          better++;
      end
      if (better < 512) begin
        expected[kept] = id;
        kept++;
      end
    end
    for (int base = 0; base < keys; base += 16) begin
      count = keys - base < 16 ? keys - base : 16;
      csa_rsv_payload_i = {base, 5'(count)};
      csa_rsv_valid_i = 1'b1;
      #1;
      while (!csa_rsv_ready_o) @(negedge clk);
      @(negedge clk);
      csa_rsv_valid_i = 1'b0;
      for (int k = 0; k < count; k++) begin
        csa_rank_wr_valid_i = 1'b1;
        csa_rank_wr_last_grp_i = base + k == keys - 1;
        csa_rank_wr_data_i = score(base+k, tied);
        #1;
        if (keys == 499 && csa_rank_wr_last_grp_i && !(sel_close_o && sel_merge_o))
          $fatal(1, "concurrent close and release");
        if (sel_close_o != (csa_rank_wr_last_grp_i || (base+k)%256 == 255))
          $fatal(1, "unexpected close at %0d", base+k);
        @(negedge clk);
      end
      csa_rank_wr_valid_i = 1'b0;
      csa_rank_wr_last_grp_i = 1'b0;
    end
    while (!select_drained_o) @(negedge clk);
    if (merges != (keys+255)/256 || closes != merges) $fatal(1, "lost region for %0d keys", keys);
    check_export(16, kept);
  endtask

  task automatic handoff(input int b, input int rows, input int edges);
    msa_blk_ready_i = {12'(b), b[0], 6'(rows)};
    msa_blk_ready_valid_i = 1'b1;
    @(negedge clk);
    msa_blk_ready_valid_i = 1'b0;
    for (int e = 1; e <= edges; e++) begin
      #1;
      if (msa_max_rd_addr_o[5] != b[0] ||
          msa_bank_rel_o !== (e == edges ? (2'd1 << b[0]) : 2'b00))
        $fatal(1, "MSA bank or release mismatch at block %0d edge %0d", b, e);
      @(negedge clk);
    end
    if (!select_drained_o || merges != b+1 || closes != merges) $fatal(1, "lost block");
  endtask

  task automatic msa();
    start_job(2'd0, 3, 17, 17*128);
    for (int b = 0; b < 17; b++) begin
      sample[0] = b == 0 || b == 4 ? 32'hbf80_0000 : (b < 15 ? 32'd0 : 32'h3f80_0000);
      sample[1] = b[0] ? 32'h8000_0000 : 32'd0;
      sample[2] = 32'h3f80_0000 + b;
      handoff(b, 3, b < 15 ? 3 : 36+17+36);
    end
    for (int k = 0; k < 15; k++) begin
      expected[k] = k < 3 ? k+1 : k+2;
      expected[16+k] = k;
      expected[32+k] = k+2;
    end
    for (int row = 0; row < 3; row++) expected[row*16+15] = 17;
    check_export(2, 45);
  endtask

  task automatic e14(input bit replace_id);
    start_job(2'd2, 1, 2, 384);
    sample[0] = 32'h8000_0000;
    handoff(0, 1, 1);
    sample[0] = replace_id ? 32'h3f80_0000 : 32'd0;
    handoff(1, 1, replace_id ? 8 : 3);
    expected[17] = sample[0];
    sample[0] = 32'hbf80_0000;
    handoff(2, 1, 1);
    expected[0] = 32'(replace_id);
    expected[1] = 2;
    expected[16] = 0;
    expected[18] = sample[0];
    for (int k = 19; k < 32; k++) expected[k] = '0;
    check_export(1, 1);
  endtask

  initial begin
    rst_n = 1'b0;
    cta_active_i = 1'b1;
    cta_clear = 1'b0;
    job_init_valid = 1'b0;
    job_cfg = '0;
    exp_row_start_i = 1'b0;
    csa_rsv_valid_i = 1'b0;
    csa_rsv_payload_i = '0;
    msa_blk_ready_valid_i = 1'b0;
    csa_rank_wr_valid_i = 1'b0;
    csa_rank_wr_last_grp_i = 1'b0;
    repeat (3) @(negedge clk);
    rst_n = 1'b1;
    start_job(2'd0, 3, 0, 0);
    for (int k = 0; k < 3; k++) expected[16*k] = 0;
    check_export(2, 0);
    csa(0, 0);
    csa(1, 0);
    // 15 full groups and three more ranks close exactly 259 edges after
    // the first region closes, coinciding with its last direct-append write.
    csa(499, 0);
    csa(512, 0);
    csa(513, 1);
    csa(1025, 0);
    if (idx_select_perf_o.rsv_backpressure_cycles == '0) $fatal(1, "no rank backpressure");
    msa();
    e14(0);
    e14(1);
    cta_clear = 1'b1;
    @(negedge clk);
    cta_clear = 1'b0;
    if (idx_select_perf_o != '0) $fatal(1, "counter clear");
    wait (probe_done && fetch_done);
    $display("PASS IDX storage DOT_P=%0d", DOT_P);
    $finish;
  end
endmodule

// Hold Visit 2 off after the read response and overwrite the input bus.
// The original line must remain authoritative for every validation step.
module tb_idx_probe import openbpu4_pkg::*;
#(parameter int unsigned DOT_P = 4) (input logic clk, rst_n, output logic done);
  logic admit, admitted, cancel, launch_clear_i;
  idx_num_fault_t issue_num_fault_i, reduce_num_fault_i;
  logic idx_probe_req, idx_probe_done, idx_probe_ok, idx_probe_abort;
  logic idx_busy_o, idx_drained_o, idx_arrive_valid;
  logic [3:0] idx_arrive_slot;
  logic idx_smem_rd_req_valid, idx_smem_rd_req_ready, idx_smem_rd_rsp_valid, idx_smem_wr_valid;
  logic [8:0] idx_smem_rd_req;
  logic [1023:0] idx_smem_rd_rsp, desc;
  idx_smem_wr_req_t idx_smem_wr;
  logic job_init_valid, grp_fetch_req_valid, grp_exec_start, csa_rsv_valid, exp_row_start;
  idx_job_cfg_t job_cfg;
  idx_grp_req_t grp_fetch_req, grp_exec_cfg;
  idx_csa_rsv_t csa_rsv_payload;
  logic [3:0] exp_row_idx, ctrl_stall_mask_o;
  logic idx_err_valid_o;
  idx_fault_info_t idx_fault_info_o;
  idx_ctrl_perf_t idx_ctrl_perf_o;
  localparam logic [63:0] Limit = DdrBase + 64'h100_0000;
  openbpu4_idx_ctrl #(.DOT_P(DOT_P)) dut (
    .rst_n(rst_n && !cancel && !launch_clear_i), .platform_rst_n(rst_n), .abort_i(cancel),
    .cta_active_i(1'b1), .cta_clear(1'b0), .ddr_bytes_i(64'h100_0000),
    .idx_start_valid(admit), .idx_start('0), .idx_smem_wr_ready(1'b1),
    .idx_smem_wr_ack_valid(1'b0), .grp_fetch_req_ready(1'b1), .setup_ready_i(1'b1),
    .slot_ready_i(2'b01), .slot_busy_i('0), .fetch_drained_i(1'b1), .grp_exec_done_i(1'b0),
    .msa_bank_ready_i('1),
    .issue_drained_i(1'b1), .reduce_drained_i(1'b1), .csa_rsv_ready(1'b1),
    .select_drained_i(1'b1), .exp_word_valid(1'b0), .exp_word_idx('0), .exp_word_data('0),
    .exp_row_done_i(1'b0), .*
  );

  always @(posedge clk) begin
    if (rst_n && !admit && !admitted && (idx_busy_o || idx_smem_wr_valid || idx_arrive_valid || grp_exec_start ||
                  grp_fetch_req_valid || csa_rsv_valid || job_init_valid || idx_err_valid_o))
      $fatal(1, "rejected probe caused a side effect");
  end
  task automatic probe(input bit legal, input bit accept = 1'b0);
    idx_probe_req = 1'b1;
    @(negedge clk);
    idx_probe_req = 1'b0;
    repeat (2) begin
      if (!idx_smem_rd_req_valid || idx_smem_rd_req != 9'd511 || idx_drained_o)
        $fatal(1, "descriptor request");
      @(negedge clk);
    end
    idx_smem_rd_req_ready = 1'b1;
    @(negedge clk);
    idx_smem_rd_req_ready = 1'b0;
    idx_smem_rd_rsp = desc;
    idx_smem_rd_rsp_valid = 1'b1;
    @(negedge clk);
    idx_smem_rd_rsp_valid = 1'b0;
    idx_smem_rd_rsp = ~desc;
    repeat (6) begin
      if (idx_probe_done || idx_smem_rd_req_valid) $fatal(1, "premature probe completion");
      @(negedge clk);
    end
    repeat (3) begin
      if (!idx_probe_done || idx_probe_ok !== legal) $fatal(1, "validation mismatch %h", desc);
      @(negedge clk);
    end
    // A late barrier mismatch can also reject a legal descriptor.
    idx_probe_abort = !accept;
    admit = accept;
    @(negedge clk);
    admitted = accept;
    admit = 1'b0;
    idx_probe_abort = 1'b0;
    if (idx_drained_o == accept || idx_probe_done) $fatal(1, "probe not released");
  endtask
  initial begin
    done = 1'b0;
    idx_probe_req = 1'b0;
    idx_probe_abort = 1'b0;
    admit = 1'b0;
    admitted = 1'b0;
    cancel = 1'b0;
    launch_clear_i = 1'b0;
    issue_num_fault_i = '0;
    reduce_num_fault_i = '0;
    idx_smem_rd_req_ready = 1'b0;
    idx_smem_rd_rsp_valid = 1'b0;
    wait (rst_n);
    @(negedge clk);
    desc = '0;
    desc[15:0] = 16'd1;
    desc[31:24] = 8'd3;
    probe(1);
    desc[1023] = 1'b1;
    probe(0);
    desc[1023] = 1'b0;
    desc[63:32] = 32'hffff_ffff;
    probe(0);
    desc[63:32] = 32'd126;
    probe(0);
    desc[63:32] = 32'd0;
    desc[191:128] = DdrBase;
    probe(0);
    desc[63:32] = 32'd128;
    desc[255:192] = DdrBase;
    desc[383:320] = Limit - 64'd8192;
    desc[447:384] = Limit - 64'd512;
    probe(1);
    desc[383:320] = Limit - 64'd8128;
    probe(0);
    desc[383:320] = 64'hffff_ffff_ffff_ffc0;
    probe(0);
    desc[31:16] = 16'h0101;
    desc[63:32] = 32'd3;
    desc[95:64] = 32'd1;
    desc[319:256] = DdrBase;
    desc[383:320] = Limit - 64'd2048;
    probe(1);
    desc[383:320] = Limit - 64'd1024;
    probe(0);
    if (idx_ctrl_perf_o.idx_reject_cnt != 64'd10 || idx_ctrl_perf_o.idx_smem_rd_cnt != 64'd10)
      $fatal(1, "probe accounting");
    // The core resets on the fault edge. Both the bypassed result and the
    // retained tuple must use the original cookie and lowest (group,lane,field).
    desc[383:320] = Limit - 64'd2048;
    desc[127:96] = 32'hcafe_0123;
    for (int lane = 0; lane < 2; lane++) begin
      probe(1, 1);
      @(negedge clk);
      if (!grp_exec_start || !csa_rsv_valid) $fatal(1, "missing reservation on start");
      repeat (20) @(negedge clk);
      cancel = 1'b1;
      issue_num_fault_i = {1'b1, 16'd0, 6'(lane), 3'd2};
      reduce_num_fault_i = {1'b1, 16'd0, 6'd0, 3'd3};
      #1;
      if (!idx_err_valid_o || idx_fault_info_o !== {32'hcafe_0123, 16'd0, 6'd0,
                                                     lane == 0 ? 3'd2 : 3'd3})
        $fatal(1, "fault priority or bypass");
      @(negedge clk);
      issue_num_fault_i = '0;
      reduce_num_fault_i = '0;
      repeat (2) @(negedge clk);
      if (idx_err_valid_o || idx_fault_info_o !== {32'hcafe_0123, 16'd0, 6'd0,
                                                    lane == 0 ? 3'd2 : 3'd3})
        $fatal(1, "fault lost on core reset");
      cancel = 1'b0;
      admitted = 1'b0;
      launch_clear_i = 1'b1;
      @(negedge clk);
      launch_clear_i = 1'b0;
      if (idx_fault_info_o != '0) $fatal(1, "fault survived launch");
    end
    done = 1'b1;
  end
endmodule

// Drive four live tags, deliberately return lines out of order, then read
// each operand back by destination. No tag can bypass the response edge.
module tb_idx_tags import openbpu4_pkg::*;
#(parameter int unsigned DOT_P = 4) (input logic clk, rst_n, output logic done);
  logic job_init_valid, grp_fetch_req_valid, grp_fetch_req_ready;
  idx_job_cfg_t job_cfg;
  idx_grp_req_t grp_fetch_req;
  logic setup_ready_o, fetch_drained_o;
  logic [1:0] slot_ready_o, slot_busy_o, slot_release_i;
  logic op_sram_rd_en_i;
  logic [6:0] op_sram_rd_addr_i;
  logic [511:0] op_sram_rd_data_o;
  logic idx_rd_req_valid, idx_rd_req_ready, idx_rd_rsp_valid, idx_rd_rsp_ready;
  idx_l2_rd_req_t idx_rd_req;
  idx_l2_rd_rsp_t idx_rd_rsp;
  idx_fetch_perf_t idx_fetch_perf_o;
  logic [1:0] fetch_stall_mask_o;
  logic key_rsp_o;

  openbpu4_idx_fetch #(.DOT_P(DOT_P)) dut (.cta_active_i(1'b1), .cta_clear(1'b0), .*);

  function automatic logic [57:0] line(input int plane, input int k);
    if (plane == 0) begin
      if (k < 64) return 58'd100 + 58'(k);
      if (k < 68) return 58'd200 + 58'($unsigned(k-64));
      return 58'd300 + 58'($unsigned(k-68));
    end
    if (k == 16) return 58'd500 + 58'($unsigned(plane-1));
    return 58'd400 + 58'($unsigned(8*(plane-1) + (k/8)*16 + k%8));
  endfunction

  task automatic stream(input int plane, input int length, input int addr);
    int sent, received, age, grant, reply;
    logic [3:0] pending, unavailable;
    logic [57:0] mapping [4];
    logic held;
    idx_l2_rd_req_t old_offer;
    sent = 0;
    received = 0;
    age = 0;
    pending = '0;
    held = 1'b0;
    if (idx_rd_req_valid) $fatal(1, "unstaged first request");
    while (received < length) begin
      idx_rd_req_ready = age % 7 != 5;
      reply = -1;
      if (age >= 6 && (age % 3 != 0 || sent == length)) begin
        for (int t = 0; t < 4; t++) if (pending[t]) reply = t;
      end
      idx_rd_rsp_valid = reply >= 0;
      if (reply >= 0) begin
        idx_rd_rsp.burst_tag = 3'(reply);
        idx_rd_rsp.data = {454'd0, mapping[reply]};
      end
      #1;
      if (held && (!idx_rd_req_valid || idx_rd_req != old_offer)) $fatal(1, "changed offer");
      if (key_rsp_o != (reply >= 0 && plane != 0) || !idx_rd_rsp_ready) $fatal(1, "reply routing");
      held = idx_rd_req_valid && !idx_rd_req_ready;
      old_offer = idx_rd_req;
      unavailable = pending;
      if (idx_rd_req_valid) begin
        if (idx_rd_req.burst_tag[2] || pending[idx_rd_req.burst_tag[1:0]] ||
            idx_rd_req.line_addr != line(plane, sent)) $fatal(1, "bad tag or line %0d/%0d", plane, sent);
        unavailable[idx_rd_req.burst_tag[1:0]] = 1'b1;
        if (idx_rd_req_ready) begin
          mapping[idx_rd_req.burst_tag[1:0]] = idx_rd_req.line_addr;
          pending[idx_rd_req.burst_tag[1:0]] = 1'b1;
          sent++;
        end
      end
      grant = -1;
      for (int t = 3; t >= 0; t--) if (!unavailable[t]) grant = t;
      if (reply >= 0) begin
        pending[reply] = 1'b0;
        received++;
      end
      @(negedge clk);
      if (!held && (idx_rd_req_valid != (sent < length && grant >= 0) ||
          (idx_rd_req_valid && idx_rd_req.burst_tag != 3'(grant)))) $fatal(1, "tag reuse timing");
      if ((plane == 0 ? setup_ready_o : slot_ready_o[plane-1]) != (received == length))
        $fatal(1, "readiness before or after final reply");
      age++;
    end
    idx_rd_rsp_valid = 1'b0;
    op_sram_rd_en_i = 1'b1;
    for (int k = 0; k < length; k++) begin
      op_sram_rd_addr_i = 7'(addr+k);
      @(negedge clk);
      if (op_sram_rd_data_o !== {454'd0, line(plane, k)}) $fatal(1, "operand %0d", addr+k);
    end
    op_sram_rd_en_i = 1'b0;
  endtask

  initial begin
    done = 1'b0;
    job_init_valid = 1'b0;
    grp_fetch_req_valid = 1'b0;
    grp_fetch_req = '0;
    slot_release_i = '0;
    op_sram_rd_en_i = 1'b0;
    idx_rd_req_ready = 1'b0;
    idx_rd_rsp_valid = 1'b0;
    idx_rd_rsp = '0;
    job_cfg = '0;
    job_cfg.mode = 2'd1;
    job_cfg.rows = 6'd1;
    job_cfg.live_keys_j = 20'd17;
    job_cfg.total_groups = 16'd2;
    job_cfg.qval_line = 58'd100;
    job_cfg.qscale_line = 58'd200;
    job_cfg.weight_line = 58'd300;
    job_cfg.kval_line = 58'd400;
    job_cfg.kscale_line = 58'd500;
    wait (rst_n);
    @(negedge clk);
    job_init_valid = 1'b1;
    @(negedge clk);
    job_init_valid = 1'b0;
    stream(0, 72, 0);
    for (int s = 0; s < 2; s++) begin
      grp_fetch_req = {16'(s), s[0], s == 0 ? 5'd16 : 5'd1};
      grp_fetch_req_valid = 1'b1;
      #1;
      if (!grp_fetch_req_ready) $fatal(1, "free slot blocked");
      @(negedge clk);
      grp_fetch_req_valid = 1'b0;
      stream(s+1, 17, 72+17*s);
    end
    slot_release_i = 2'b10;
    #1;
    if (grp_fetch_req_ready) $fatal(1, "slot release bypass");
    @(negedge clk);
    if (!grp_fetch_req_ready || slot_busy_o != 2'b01) $fatal(1, "slot still busy");
    slot_release_i = 2'b01;
    @(negedge clk);
    slot_release_i = '0;
    if (!fetch_drained_o || idx_fetch_perf_o.l2_rd_req_bytes != 64'd6784 ||
        idx_fetch_perf_o.l2_rd_rsp_bytes != 64'd6784 || idx_fetch_perf_o.stall_tag_busy_cycles == '0)
      $fatal(1, "fetch accounting");
    done = 1'b1;
  end
endmodule
