// Isolate the issue/reduce contract with a one-edge SRAM and a five-edge
// tagged dot source. The dedicated Vortex arithmetic runs at full rate.
module tb_idx_compute
  import openbpu4_pkg::*;
#(parameter int unsigned DOT_P = 4);
  logic clk, reset_n, cta_clear, job_init_valid, grp_exec_start;
  idx_job_cfg_t job_cfg;
  idx_grp_req_t grp_exec_cfg;
  idx_num_fault_t issue_fault, reduce_fault;
  idx_issue_perf_t perf;
  idx_msa_blk_t block_out;
  logic issue_idle, reduce_idle, done, handoff, rank_valid, rank_last;
  logic [31:0] rank_data, max_data;
  logic [5:0] max_addr;
  logic [1:0] msa_free, msa_rel, bank_free, slot_rel;
  logic bank_alloc, bank_par, rd_en, valid, ready, dot_valid, block_credit;
  logic [6:0] rd_addr;
  logic [511:0] ram [0:105], rd_data;
  logic [DOT_P-1:0][31:0] bank_weights;
  logic [17+33*DOT_P-1:0] dot;
  logic [2:0] lanes, stalls;
  logic [4:0] pipe_valid;
  idx_dot_tag_t [4:0] tags;
  logic [DOT_P-1:0][31:0] returned;
  typedef struct packed {
    idx_dot_tag_t tag;
    logic [DOT_P-1:0][255:0] a;
    logic [255:0] b;
    logic [DOT_P-1:0][15:0] sa;
    logic [15:0] sb;
    logic [DOT_P-1:0][31:0] c;
  } beat_t;
  beat_t beat;
  typedef enum logic [1:0] {NORMAL, BAD_SCALE, OVERFLOW, TREE_OVERFLOW} scenario_t;
  scenario_t scenario;
  wire abort_now = issue_fault.valid || reduce_fault.valid;
  wire rst_n = reset_n && !abort_now;
  wire [DOT_P-1:0] returned_mask = dot[32*DOT_P+:DOT_P];

  openbpu4_idx_issue #(.DOT_P(DOT_P)) issue (
    .clk, .rst_n, .abort_i(abort_now), .cta_active_i(1'b1), .cta_clear,
    .job_init_valid, .job_cfg, .grp_exec_start, .grp_exec_cfg,
    .issue_num_fault_o(issue_fault), .issue_drained_o(issue_idle),
    .op_sram_rd_en_o(rd_en), .op_sram_rd_addr_o(rd_addr), .op_sram_rd_data_i(rd_data),
    .idx_fp4_beat_valid(valid), .idx_fp4_beat_ready(ready), .idx_fp4_beat(beat),
    .idx_fp4_rsp_valid(pipe_valid[4]), .idx_fp4_rsp({tags[4], returned}),
    .hi_bank_free_i(block_credit ? 2'b00 : bank_free), .hi_bank_alloc_valid_o(bank_alloc),
    .hi_bank_alloc_par_o(bank_par), .hi_bank_weights_o(bank_weights),
    .dot_rsp_valid_o(dot_valid), .dot_rsp_o(dot), .idx_issue_perf_o(perf),
    .useful_lanes_inc_o(lanes), .issue_stall_mask_o(stalls)
  );
  openbpu4_idx_reduce #(.DOT_P(DOT_P)) reduce (
    .clk, .rst_n, .cta_clear, .job_init_valid, .job_cfg, .grp_exec_start, .grp_exec_cfg,
    .grp_exec_done_o(done), .reduce_num_fault_o(reduce_fault), .reduce_drained_o(reduce_idle),
    .slot_release_o(slot_rel), .hi_bank_free_o(bank_free), .hi_bank_alloc_valid_i(bank_alloc),
    .hi_bank_alloc_par_i(bank_par), .hi_bank_weights_i(bank_weights),
    .dot_rsp_valid_i(dot_valid), .dot_rsp_i(dot),
    .msa_bank_free_o(msa_free), .msa_blk_ready_valid_o(handoff), .msa_blk_ready_o(block_out),
    .msa_max_rd_addr_i(max_addr), .msa_max_rd_data_o(max_data), .msa_bank_rel_i(msa_rel),
    .csa_rank_wr_valid_o(rank_valid), .csa_rank_wr_last_grp_o(rank_last),
    .csa_rank_wr_data_o(rank_data)
  );
  always_ff @(posedge clk) begin
    if (rd_en) rd_data <= ram[rd_addr];
    if (!rst_n) pipe_valid <= '0;
    else pipe_valid <= {pipe_valid[3:0], valid && ready};
    tags <= {tags[3:0], beat.tag};
  end

  function automatic logic [31:0] weight(input int v);
    case (v)
      0: return 32'h3f80_0001;
      1: return scenario == OVERFLOW ? 32'h7f7f_ffff : 32'hc040_0002;
      2: return 32'h0000_0001;
      3: return 32'hbf80_0000;
      63: return 32'h4000_0000;
      default: return 32'h3f80_0000;
    endcase
  endfunction
  function automatic logic [31:0] partial(input int v, k);
    return 32'h4000_0000 + 32'(16*v + k);
  endfunction
  function automatic logic [31:0] dot_value(input idx_dot_tag_t tag, input int p);
    int v, k;
    v = int'(tag.chunk)*DOT_P + p;
    k = int'(tag.t);
    // Poison all inactive positions, including the tail of a short group.
    if (k >= int'(grp_exec_cfg.live) || (job_cfg.mode != 1 && v >= int'(job_cfg.rows)))
      return 32'h7fc0_0000;
    if (!tag.high) begin
      if (scenario == BAD_SCALE && k == 12 && p == 1) return 32'h7f80_0000;
      return partial(v, k);
    end
    if (job_cfg.mode != 1) begin
      if (v == 0 && grp_exec_cfg.group[2:0] == 7 && k == 15) return 32'h8000_0000;
      if (v <= 1) return k == 1 ? 32'hbf80_0000 : 32'hc000_0000;
      return 32'h3f80_0000 + 32'(16*v + k);
    end
    if (scenario == OVERFLOW && v == 1) return 32'h4000_0000;
    if (scenario == TREE_OVERFLOW && k == 1)
      return (v == 4 || v == 8) ? 32'h7f7f_ffff : 32'd0;
    case (k)
      0: return 32'hbf80_0000;
      1: return v == 0 ? 32'h4040_0000 : v == 1 ? 32'h3f80_0000 : 32'd0;
      2, 3: return v == k ? 32'h3f80_0000 : 32'd0;
      default: return ((v >= 4 && v < 4+k) || v == 63) ? 32'h3f80_0000 : 32'd0;
    endcase
  endfunction
  always_comb begin
    for (int p = 0; p < DOT_P; p++) returned[p] = dot_value(tags[4], p);
  end

  // The cancellation example distinguishes a fused result of -2^-23
  // from the zero produced by rounding both products separately.
  function automatic logic [31:0] expected_rank(input int k);
    case (k)
      0: return 32'h8000_0000;
      1: return 32'h4bff_ffff;
      2: return 32'h8000_0001;
      3: return 32'h407f_ffff;
      default: begin
        if (k+2 < 8) return 32'hc080_0000 + (k-2)*32'h0020_0000;
        if (k+2 < 16) return 32'hc100_0000 + (k-6)*32'h0010_0000;
        return 32'hc180_0000 + (k-14)*32'h0008_0000;
      end
    endcase
  endfunction

  task automatic tick();
    #2;
    clk = 1'b1;
    #2;
    clk = 1'b0;
    #1;
  endtask

  task automatic init_job(input int mode, rows, groups, input scenario_t which);
    scenario = which;
    job_cfg = '0;
    job_cfg.mode = 2'(mode);
    job_cfg.rows = 6'(rows);
    job_cfg.total_groups = 16'(groups);
    job_cfg.last_chunk = 5'(((mode == 1 ? 64 : rows)-1)/DOT_P);
    for (int v = 0; v < 64; v++) begin
      for (int z = 0; z < 2; z++)
        ram[8*(v/8) + 4*z + (v%8)/2][256*(v%2)+:256] = {224'd0, 32'(2*v+z+1)};
      ram[64+v/16][32*(v%16)+:32] = {16'(32'h2000+v), 16'(32'h1000+v)};
      ram[68+v/16][32*(v%16)+:32] = weight(v);
    end
    for (int s = 0; s < 2; s++) begin
      for (int k = 0; k < 16; k++) begin
        for (int z = 0; z < 2; z++)
          ram[72+17*s+8*z+k/2][256*(k%2)+:256] = {224'd0, 32'(100*s+2*k+z+1)};
        ram[88+17*s][32*k+:32] = {16'(32'h4000+k), 16'(32'h3000+k)};
      end
    end
    if (which == BAD_SCALE) ram[88][31:16] = 16'hff7f;
    job_init_valid = 1'b1;
    tick();
    job_init_valid = 1'b0;
  endtask

  task automatic start_group(input int g, live);
    assert (issue_idle);
    grp_exec_cfg = {16'(g), g[0], 5'(live)};
    grp_exec_start = 1'b1;
    tick();
    grp_exec_start = 1'b0;
  endtask

  task automatic check_beat(input int b);
    int k, z, v, live_lanes;
    k = b%16;
    z = (b/16)%2;
    live_lanes = 0;
    assert (beat.tag == {6'd0, grp_exec_cfg.slot, 5'(b/32), 5'(b)});
    if (k < int'(grp_exec_cfg.live)) begin
      assert (beat.b == {224'd0, 32'(100*int'(grp_exec_cfg.slot)+2*k+z+1)});
      assert (beat.sb == (job_cfg.mode == 2 ? 16'h7f7f : 16'(32'h3000+4096*z+k)));
    end
    for (int p = 0; p < DOT_P; p++) begin
      v = (b/32)*DOT_P+p;
      if (k < int'(grp_exec_cfg.live) && (job_cfg.mode == 1 || v < int'(job_cfg.rows))) begin
        live_lanes++;
        assert (beat.a[p] == {224'd0, 32'(2*v+z+1)});
        assert (beat.sa[p] == (job_cfg.mode == 2 ? 16'h807e : 16'(32'h1000+4096*z+v)));
        assert (beat.c[p] == (z == 1 ? partial(v,k) : 32'd0));
      end
      if (bank_alloc) assert (bank_weights[p] == weight(v));
    end
    assert (bank_alloc == (job_cfg.mode == 1 && b%32 == 16));
    assert (lanes == 3'(live_lanes));
  endtask

  task automatic run_group(input int g, live, input bit with_stalls);
    int b, total, finish, t_last, nstall, rk;
    bit csa;
    csa = job_cfg.mode == 1;
    total = (int'(job_cfg.last_chunk)+1)*32;
    b = 0;
    nstall = 0;
    start_group(g, live);
    if (!csa && g != 0 && g%8 == 0) msa_rel = 2'b01 << !g[3];
    for (int rel = 0; rel < total+400; rel++) begin
      block_credit = with_stalls && rel == 28;
      ready = !(with_stalls && (rel == 11 || rel == 12 || rel == 28 ||
                                 rel == 29 || rel == 45 || rel == 46 || rel == 90));
      #1;
      assert (!abort_now && !handoff);
      if (rel < 10) begin
        assert (!valid && stalls == 3'b100);
        if (job_cfg.mode == 2 && rel < 3) assert (!rd_en);
      end else if (block_credit) begin
        assert (b == 16 && !valid && !rd_en && !bank_alloc && stalls == 3'b001);
        nstall++;
      end else if (b < total) begin
        assert (valid);
        if (ready) begin
          check_beat(b);
          b++;
        end else begin
          assert (!rd_en && !bank_alloc && stalls == 3'b010 && lanes == 0);
          nstall++;
        end
      end else begin
        assert (!valid && !rd_en && stalls == 0);
      end
      if (dot_valid) begin
        for (int p = 0; p < DOT_P; p++)
          assert (returned_mask[p] == (int'(tags[4].t) < live &&
                 (csa || int'(tags[4].chunk)*DOT_P+p < int'(job_cfg.rows))));
      end
      t_last = 15+total+nstall;
      finish = csa ? t_last+119 : t_last-1;
      rk = rel-t_last-103;
      assert (rank_valid == (csa && rk >= 0 && rk < live));
      if (rank_valid) begin
        assert (rank_data == expected_rank(rk))
          else $fatal(1, "Key %0d rank %08x expected %08x", rk, rank_data, expected_rank(rk));
        assert (rank_last == (rk+1 == live && g+1 == int'(job_cfg.total_groups)));
      end
      assert (done == (rel == finish));
      assert (slot_rel == (done ? (2'b01 << g[0]) : 2'b00));
      tick();
      if (rel == 0) msa_rel = 2'b00;
      if (rel == finish) break;
    end
    assert (b == total && issue_idle);
    if (csa) assert (reduce_idle);
    if (!csa && g%8 == 7) begin
      assert (handoff && block_out == {12'(g/8), g[3], job_cfg.rows} && !msa_free[g[3]]);
      for (int row = 0; row < int'(job_cfg.rows); row++) begin
        max_addr = {g[3], 5'(row)};
        #1;
        assert (max_data == (row == 0 ? 32'd0 :
                            row == 1 ? 32'hbf80_0000 : 32'h3f80_0000 + 32'(16*row+15)));
      end
      // Keep the bank owned through handoff, then release during startup
      // of the next group (or on an idle edge for the last block).
      if (g+1 == int'(job_cfg.total_groups)) begin
        tick();
        msa_rel = 2'b01 << g[3];
      end
    end
  endtask

  initial begin
    clk = 0;
    reset_n = 0;
    block_credit = 0;
    ready = 1;
    cta_clear = 0;
    job_init_valid = 0;
    grp_exec_start = 0;
    msa_rel = 0;
    max_addr = 0;
    tick();
    reset_n = 1;
    init_job(1, 1, 2, NORMAL);
    // Two groups contribute (16+5) * 128 useful lanes. Cross the low
    // word on the last active beat, then check the next CTA starts at zero.
    force issue.idx_issue_perf_o.useful_lanes = 64'h1_0000_0000 - 64'd2688;
    #1;
    release issue.idx_issue_perf_o.useful_lanes;
    run_group(0, 16, 0);
    run_group(1, 5, 1);
    assert (perf.k64_fires == (DOT_P == 4 ? 64'd1024 : 64'd2048) && perf.useful_lanes == 64'h1_0000_0000);
    assert (perf.stall_hi_bank_credit_cycles == 1);
    assert (perf.stall_missing_operand_cycles == 20 && perf.stall_native_prio_cycles == 6);
    for (int mode = 0; mode <= 2; mode += 2) begin
      init_job(mode, mode == 0 ? DOT_P+1 : 1, mode == 0 ? 16 : 24, NORMAL);
      for (int g = 0; g < int'(job_cfg.total_groups); g++) begin
        run_group(g, 16, 0);
      end
      tick();
      msa_rel = '0;
      assert (reduce_idle);
    end
    cta_clear = 1;
    tick();
    cta_clear = 0;
    assert (perf == '0);

    // The pending offer becomes faulty only when native priority yields.
    // A second, independent fault on the due low return survives reset.
    init_job(1, 1, 1, BAD_SCALE);
    start_group(0, 16);
    repeat (26) tick();
    ready = 0;
    #1;
    assert (valid && !abort_now && !bank_alloc && !rd_en);
    tick();
    ready = 1;
    #1;
    assert (issue_fault == {1'b1, 16'd0, 6'd0, 3'd1});
    assert (dot_valid && reduce_fault == {1'b1, 16'd0, 6'd1, 3'd3});
    assert (!valid && !bank_alloc && !rd_en && !done && slot_rel == 0);
    tick();
    assert (issue_idle && reduce_idle && !abort_now);

    // Finite input operands produce infinity on the first odd MUL.
    init_job(1, 1, 1, OVERFLOW);
    start_group(0, 16);
    repeat (54) begin
      assert (!abort_now);
      tick();
    end
    assert (reduce_fault == {1'b1, 16'd0, 6'd0, 3'd4} && !valid && !rank_valid);
    tick();
    assert (issue_idle && reduce_idle && !abort_now);
    // The final tree add for Key 1 overflows exactly when Key 0 would
    // publish. Both partial sums are finite and no earlier fault is due.
    init_job(1, 1, 1, TREE_OVERFLOW);
    start_group(0, 16);
    repeat (118+32*(64/DOT_P)) begin
      assert (!abort_now && !rank_valid);
      tick();
    end
    assert (reduce_fault == {1'b1, 16'd0, 6'd1, 3'd4} && !rank_valid && !done);
    tick();
    assert (issue_idle && reduce_idle && !abort_now);
    $display("PASS IDX compute DOT_P=%0d", DOT_P);
    $finish;
  end
endmodule
