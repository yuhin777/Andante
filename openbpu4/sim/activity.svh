// Passive observation for tb_v2. The host calls final() once after the last
// status read. One sample represents the signals consumed on that rising edge.
// Only the initial host reset is excluded. Core reset, launch clear, idle,
// preload and inter-launch gaps remain inside the common sample window.
// Shared banks have core=-1. The record keys are independent of print order.
`ifndef SYNTHESIS
`define ACT_CLUSTER dut.kernel.cluster
`define ACT_L2 `ACT_CLUSTER.u_l2_cache
`define ACT_CORE `ACT_CLUSTER.gen_core[c].core
`define ACT_SIMT `ACT_CORE.u_simt_core
`define ACT_ASYNC `ACT_CORE.u_async_subsystem_top
`define ACT_TENSOR `ACT_ASYNC.u_tensor
`define ACT_MMA `ACT_TENSOR.engine
`define ACT_VEC `ACT_TENSOR.g_vector.vector
`define ACT_DIRECT `ACT_MMA.g_fetch.fetch
`define ACT_L1 `ACT_CORE.u_l1d_cache
`define ACT_SM `ACT_ASYNC.u_smem_fabric
`define ACT_TM `ACT_TENSOR.tmem
`define ACT_DIV `ACT_SIMT.fpu.fpu.g_fdivsqrt
`define ACT_FOLD `ACT_ASYNC.gen_fold.engine
`define ACT_SELECT `ACT_FOLD.selector

// Keep counts local to a single event or bank. No waveform, callbacks,
// output ports, or writes into the observed hierarchy.
`define ACT_SUM(ID, CORE, ENABLE, AMOUNT) \
  if (1) begin : activity_``ID \
    logic [63:0] count; \
    always_ff @(posedge ap_clk) begin \
      if (!ap_rst_n) count <= '0; \
      else if (ENABLE) count <= count + 64'(AMOUNT); \
    end \
    final $display("ACTIVITY type=event core=%0d name=%s count=%0d", CORE, `"ID`", count); \
  end
`define ACT_EVENT(ID, CORE, ENABLE) `ACT_SUM(ID, CORE, ENABLE, 1)

// read counts explicit synchronous array enables. An asynchronous port
// has no read grant. Its address transitions are recorded once per shared
// bus below. write_bits is exact even on a non-byte-wide RAM. mask_bytes
// counts enabled byte lanes on byte-addressable words and is zero for
// whole-word tags and records whose width is not a multiple of eight.
`define ACT_BANK(ROLE, CORE, BANK, WIDTH, ASYNC, RE, WE, WRITE_BITS) \
  if (1) begin : activity_``ROLE \
    logic [63:0] reads, writes, bits_written, simultaneous; \
    always_ff @(posedge ap_clk) begin \
      if (!ap_rst_n) begin \
        reads <= '0; \
        writes <= '0; \
        bits_written <= '0; \
        simultaneous <= '0; \
      end else begin \
        if (RE) reads <= reads + 64'd1; \
        if ((RE) && (WE)) simultaneous <= simultaneous + 64'd1; \
        if (WE) begin \
          writes <= writes + 64'd1; \
          bits_written <= bits_written + 64'(WRITE_BITS); \
        end \
      end \
    end \
    final $display("ACTIVITY type=bank core=%0d role=%s bank=%0d word_bits=%0d async_ports=%0d read=%0d write=%0d write_bits=%0d mask_bytes=%0d simultaneous=%0d", \
                   CORE, `"ROLE`", BANK, WIDTH, ASYNC, reads, writes, bits_written, \
                   ((WIDTH) % 8 == 0) ? bits_written >> 3 : 64'd0, simultaneous); \
  end

// Ungated asynchronous addresses are sampled even when no instruction or
// lookup is valid. The first sample establishes a reference for transitions.
// No implication about post-synthesis port replication or glitch activity.
`define ACT_ADDR(ROLE, CORE, PORT, WIDTH, ADDRESS) \
  if (1) begin : activity_addr_``ROLE \
    logic [WIDTH-1:0] prev; \
    logic seen; \
    logic [63:0] changes, toggles; \
    wire [WIDTH-1:0] current_addr = ADDRESS; \
    always_ff @(posedge ap_clk) begin \
      if (!ap_rst_n) begin \
        changes <= '0; \
        toggles <= '0; \
        seen <= 1'b0; \
      end else begin \
        seen <= 1'b1; \
        prev <= current_addr; \
        if (seen && prev != current_addr) begin \
          changes <= changes + 64'd1; \
          toggles <= toggles + 64'($countones(prev ^ current_addr)); \
        end \
      end \
    end \
    final $display("ACTIVITY type=address core=%0d role=%s port=%0d bits=%0d changes=%0d toggles=%0d", \
                   CORE, `"ROLE`", PORT, WIDTH, changes, toggles); \
  end

  // XRT uses one synchronous 512 by 196 tag bank. The write-payload RAM
  // stores the full 512-bit data plus the 64-bit strobe at every allocation.
  `ACT_EVENT(samples, -1, 1'b1)
  `ACT_EVENT(run_cycles, -1, run_o)
  `ACT_EVENT(axi_ar, -1, m_axi_gmem_arvalid && m_axi_gmem_arready)
  `ACT_EVENT(axi_r,  -1, m_axi_gmem_rvalid && m_axi_gmem_rready)
  `ACT_EVENT(axi_aw, -1, m_axi_gmem_awvalid && m_axi_gmem_awready)
  `ACT_EVENT(axi_w,  -1, m_axi_gmem_wvalid && m_axi_gmem_wready)
  `ACT_EVENT(axi_b,  -1, m_axi_gmem_bvalid && m_axi_gmem_bready)
  `ACT_SUM(axi_w_mask_bytes, -1, m_axi_gmem_wvalid && m_axi_gmem_wready,
           $countones(m_axi_gmem_wstrb))
  `ACT_EVENT(axi_ar_wait, -1, m_axi_gmem_arvalid && !m_axi_gmem_arready)
  `ACT_EVENT(axi_r_wait,  -1, m_axi_gmem_rvalid && !m_axi_gmem_rready)
  `ACT_EVENT(axi_aw_wait, -1, m_axi_gmem_awvalid && !m_axi_gmem_awready)
  `ACT_EVENT(axi_w_wait,  -1, m_axi_gmem_wvalid && !m_axi_gmem_wready)
  `ACT_EVENT(axi_b_wait,  -1, m_axi_gmem_bvalid && !m_axi_gmem_bready)
  `ACT_EVENT(l2_accept, -1, `ACT_L2.issue)
  `ACT_EVENT(l2_read_hit, -1, `ACT_L2.read_hit)
  `ACT_EVENT(l2_join, -1, `ACT_L2.join_miss)
  `ACT_EVENT(l2_alloc, -1, `ACT_L2.alloc)
  `ACT_EVENT(l2_install, -1, `ACT_L2.install)
  `ACT_EVENT(l2_fill, -1, `ACT_L2.fill)
  `ACT_EVENT(l2_write, -1, `ACT_L2.wr_accept)
  `ACT_BANK(l2_return, -1, 0, 512, 1, 1'b0, `ACT_L2.returned_data_we, 512)
  `ACT_BANK(l2_payload, -1, 0, 576, 1, 1'b0, `ACT_L2.wr_payload_we, 576)
  `ACT_ADDR(l2_return, -1, 0, 4, `ACT_L2.fill_id)
  `ACT_ADDR(l2_payload, -1, 0, 4, `ACT_L2.wr_id)
  // Sample the physical 1RW address, not the registered lookup index.
  // The four active-high mask bits enable independent 49-bit tag slices.
  `ACT_BANK(l2tag, -1, 0, 196, 0, `ACT_L2.tag_re, `ACT_L2.tag_we_any,
            64'd49 * 64'($countones(`ACT_L2.tag_mask)))
  `ACT_ADDR(l2tag, -1, 0, 9, `ACT_L2.tag_addr)
  `ACT_EVENT(l2_tag_issue_install, -1, `ACT_L2.issue && `ACT_L2.install)
  `ACT_EVENT(l2_tag_deferred_install, -1, `ACT_L2.tag_deferred_q && `ACT_L2.install)
  `ACT_EVENT(l2_tag_deferred, -1, `ACT_L2.tag_deferred_q)
  `ACT_EVENT(l2_tag_deferred_read, -1, `ACT_L2.tag_deferred_q && `ACT_L2.tag_re)
  `ACT_EVENT(l2_tag_issue_read, -1, `ACT_L2.issue && `ACT_L2.tag_re)
  `ACT_EVENT(l2_tag_read, -1, `ACT_L2.tag_re)
  `ACT_EVENT(l2_tag_write, -1, `ACT_L2.tag_we_any)
  `ACT_EVENT(l2_tag_patch_live, -1, `ACT_L2.pending_q && (|`ACT_L2.tag_patch_q))
  `ACT_EVENT(l2_tag_patch_commit, -1, `ACT_L2.accept && (|`ACT_L2.tag_patch_q))
  `ACT_EVENT(l2_tag_deferred_write, -1, `ACT_L2.tag_deferred_q && `ACT_L2.tag_we_any)
  `ACT_EVENT(l2_tag_direct_write, -1, !`ACT_L2.tag_deferred_q && `ACT_L2.tag_we_any)
  // Track the unserved logical installation independently. A new installation
  // may replace it on the very edge that writes the previous one to SRAM.
  if (1) begin : activity_tag_owner
    logic pending, aborted_update;
    logic [3:0] mask;
    logic [57:0] line;
    wire [3:0] way_enable = {`ACT_L2.gen_way[3].tag_we, `ACT_L2.gen_way[2].tag_we,
                             `ACT_L2.gen_way[1].tag_we, `ACT_L2.gen_way[0].tag_we};
    wire [57:0] fill_line = `ACT_L2.miss_q[`ACT_L2.fill_id].line;
    wire [57:0] selected = pending ? line : fill_line;
    always_ff @(posedge ap_clk) begin
      // Abort freezes the pending update until clear invalidates the cache.
      // Only an abort seen with this update permits clear to discard it.
      aborted_update <= `ACT_L2.rst_n && `ACT_L2.abort_i && pending;
      if (`ACT_L2.rst_n) assert (pending == `ACT_L2.tag_deferred_q);
      if (!`ACT_L2.rst_n || `ACT_L2.launch_clear_i) begin
        if (`ACT_L2.rst_n) assert (!pending || aborted_update);
        pending <= 1'b0;
      end else if (!`ACT_L2.abort_i) begin
        assert (`ACT_L2.tag_re == `ACT_L2.issue);
        assert (`ACT_L2.tag_we_any == (!`ACT_L2.issue && (pending || `ACT_L2.install)));
        if (`ACT_L2.tag_re) assert (`ACT_L2.tag_addr == `ACT_L2.incoming.line[8:0]);
        if (`ACT_L2.tag_we_any) begin
          assert ($onehot(`ACT_L2.tag_mask));
          assert (`ACT_L2.tag_mask == (pending ? mask : way_enable));
          assert (`ACT_L2.tag_addr == selected[8:0]);
          assert (`ACT_L2.tag_wdata == {4{selected[57:9]}});
        end
        if (`ACT_L2.install) begin
          assert ($onehot(way_enable) && !(pending && `ACT_L2.issue));
          mask <= way_enable;
          line <= fill_line;
          pending <= pending || `ACT_L2.issue;
        end else if (`ACT_L2.tag_we_any) begin
          pending <= 1'b0;
        end
      end
    end
  end
  for (genvar w = 0; w < 4; ++w) begin : activity_l2_way
    `define ACT_WAY `ACT_L2.gen_way[w]
    `ACT_BANK(l2_data, -1, w, 512, 0, `ACT_WAY.data_re, `ACT_WAY.data_we,
              8 * $countones(`ACT_WAY.data_wstrb))
    `undef ACT_WAY
  end

  for (genvar c = 0; c < 2; ++c) begin : activity_core
    // IRAM unconditionally reads on non-write edges, even in reset gaps.
    // Integer x0 is excluded by the local write condition on each lane.
    `ACT_BANK(iram, c, 0, 64, 0, !`ACT_CORE.u_iram.we_i, `ACT_CORE.u_iram.we_i, 64)
    // The attention file drops the high warp tag and stores only the
    // payload of each NaN-boxed single. Check against the physical arrays.
    initial begin
      assert ($size(`ACT_SIMT.gen_rf[0].x_mem) == 128);
      assert ($size(`ACT_SIMT.gen_rf[0].f_mem) == 128);
      assert ($bits(`ACT_SIMT.gen_rf[0].f_mem[0]) == 32);
    end
    wire [6:0] addr_a = {`ACT_SIMT.wid[1:0], `ACT_SIMT.rs1};
    wire [6:0] addr_b = {`ACT_SIMT.wid[1:0], `ACT_SIMT.rs2};
    wire [6:0] addr_c = {`ACT_SIMT.wid[1:0], `ACT_SIMT.rs3};
    `ACT_ADDR(xf_rs1, c, 0, 7, addr_a)
    `ACT_ADDR(xf_rs2, c, 1, 7, addr_b)
    `ACT_ADDR(f_rs3, c, 2, 7, addr_c)
    for (genvar b = 0; b < 8; ++b) begin : rf_lane
      `ACT_BANK(x_rf, c, b, 64, 2, 1'b0,
                `ACT_SIMT.x_we && `ACT_SIMT.x_wmask[b] && `ACT_SIMT.x_waddr[4:0] != 0, 64)
      `ACT_BANK(f_rf, c, b, 32, 3, `ACT_SIMT.rst_n && `ACT_SIMT.win_freg_rd_req_valid,
                `ACT_SIMT.f_we && `ACT_SIMT.f_wmask[b], 32)
    end
    `ACT_ADDR(l1_tag, c, 0, 6, `ACT_L1.set_idx)
    for (genvar w = 0; w < 4; ++w) begin : l1_way
      `define ACT_WAY `ACT_L1.gen_way[w]
      `ACT_BANK(l1_tag, c, w, 52, 1, 1'b0, `ACT_WAY.tag_we, 52)
      `ACT_BANK(l1_data, c, w, 512, 0, `ACT_WAY.data_re, `ACT_WAY.data_we,
                8 * $countones(`ACT_WAY.data_wstrb))
      `undef ACT_WAY
    end
    wire [31:0] sm_conflict;
    wire [15:0] tm_conflict;
    for (genvar b = 0; b < 32; ++b) begin : smem_bank
      assign sm_conflict[b] = `ACT_SM.read_enable[b] && `ACT_SM.write_enable[b] &&
                              `ACT_SM.read_addr[b] == `ACT_SM.write_addr[b];
      `ACT_BANK(smem, c, b, 32, 0, `ACT_SM.read_enable[b], `ACT_SM.write_enable[b],
                8 * $countones(`ACT_SM.write_byte_mask[b]))
    end
    for (genvar b = 0; b < 16; ++b) begin : tmem_bank
      assign tm_conflict[b] = `ACT_TM.rd_en_q[b] && `ACT_TM.wr_en_q[b] &&
                              `ACT_TM.rd_addr_q[b] == `ACT_TM.wr_addr_q[b];
      `ACT_BANK(tmem, c, b, 128, 0, `ACT_TM.rd_en_q[b], `ACT_TM.wr_en_q[b],
                8 * $countones(`ACT_TM.wr_mask_q[b]))
    end

    `ACT_SUM(smem_same_row, c, |sm_conflict, $countones(sm_conflict))
    `ACT_SUM(tmem_same_row, c, |tm_conflict, $countones(tm_conflict))

    // These are interface handshakes or operation counts, distinct from
    // physical bank activations. L2 receives all five clients across both arms.
    `ACT_EVENT(l2_tma_rd, c, `ACT_CORE.tma_l2_rd_req_valid && `ACT_CORE.tma_l2_rd_req_ready)
    `ACT_EVENT(l2_l1_rd, c, `ACT_CORE.l2_rd_req_valid && `ACT_CORE.l2_rd_req_ready)
    `ACT_EVENT(l2_l1_wr, c, `ACT_CORE.l2_wr_req_valid && `ACT_CORE.l2_wr_req_ready)
    `ACT_SUM(l2_l1_wr_bytes, c, `ACT_CORE.l2_wr_req_valid && `ACT_CORE.l2_wr_req_ready,
             $countones(`ACT_CORE.l2_wr_req.wstrb))
    `ACT_EVENT(l2_idx_rd, c, `ACT_CORE.idx_rd_req_valid && `ACT_CORE.idx_rd_req_ready)
    `ACT_EVENT(l2_fold_wr, c, `ACT_CORE.fold_wr_valid && `ACT_CORE.fold_wr_ready)
    `ACT_EVENT(l1_lookup, c, `ACT_L1.service)
    `ACT_EVENT(l1_replay, c, `ACT_L1.replay && `ACT_L1.service)
    `ACT_EVENT(smem_replay, c, `ACT_SM.replay)
    `ACT_EVENT(smem_tc, c, `ACT_SM.tc_fire)
    `ACT_EVENT(smem_tma, c, `ACT_SM.tma_fire)
    `ACT_EVENT(smem_lsu, c, `ACT_SM.lsu_fire)
    `ACT_SUM(tmem_same_word_banks, c, |`ACT_TM.same_word_defer_o, $countones(`ACT_TM.same_word_defer_o))

    // DOT_P=2. Both positions are consumed on each accepted native beat.
    // A returned partial dot or slice does not count as an additional launch.
    `ACT_SUM(bf16_positions, c, `ACT_MMA.wide_beat_o && !`ACT_MMA.cmd.fmt[0], 2)
    `ACT_SUM(fp16_positions, c, `ACT_MMA.wide_beat_o && `ACT_MMA.cmd.fmt[0], 2)
    `ACT_SUM(k32_positions, c, `ACT_MMA.k32_beat, 2)
    `ACT_SUM(mxfp4_positions, c, `ACT_MMA.fp4_beat_o, 2)
    `ACT_EVENT(direct_footer, c, `ACT_DIRECT.grant && `ACT_DIRECT.footer_q)
    `ACT_EVENT(direct_rows, c, `ACT_DIRECT.grant && !`ACT_DIRECT.footer_q)
    `ACT_SUM(direct_scale_lanes, c, `ACT_DIRECT.write_word && `ACT_DIRECT.layout_q == 3'd1, 8)
    `ACT_SUM(direct_widen_lanes, c, `ACT_DIRECT.write_word && `ACT_DIRECT.layout_q == 3'd3, 8)
    `ACT_EVENT(direct_write_0, c, `ACT_DIRECT.write_word && !`ACT_DIRECT.fill_q)
    `ACT_EVENT(direct_write_1, c, `ACT_DIRECT.write_word && `ACT_DIRECT.fill_q)
    `ACT_EVENT(direct_copy_0, c, `ACT_DIRECT.copy && !`ACT_DIRECT.drain_q)
    `ACT_EVENT(direct_copy_1, c, `ACT_DIRECT.copy && `ACT_DIRECT.drain_q)

    // Every vector arithmetic launch activates all eight lanes. BF16 PACK
    // bypasses the FMA. In paired UPDATE each rounded prior and its dependent
    // FMA are separate operations. The MAX publication writes only one cell.
    `ACT_SUM(vec_mulmax_lanes, c, `ACT_VEC.launch && `ACT_VEC.mulmax, 8)
    `ACT_SUM(vec_pack_e4m3_lanes, c, `ACT_VEC.launch && `ACT_VEC.pack_e4m3, 8)
    `ACT_SUM(vec_pack_bf16_lanes, c, `ACT_VEC.launch && `ACT_VEC.pack_bf16, 8)
    `ACT_SUM(vec_prior_lanes, c, `ACT_VEC.launch && `ACT_VEC.update_pair && !`ACT_VEC.fma, 8)
    `ACT_SUM(vec_fma_lanes, c, `ACT_VEC.launch && `ACT_VEC.fma, 8)
    `ACT_SUM(vec_scale_lanes, c, `ACT_VEC.launch && `ACT_VEC.active_o.op == 4 && `ACT_VEC.active_o.mode, 8)
    `ACT_SUM(vec_rd_grants, c, |`ACT_VEC.rd_fire, $countones(`ACT_VEC.rd_fire))
    `ACT_SUM(vec_wr_grants, c, |`ACT_VEC.wr_fire, $countones(`ACT_VEC.wr_fire))
    `ACT_SUM(vec_wr_bytes, c, |`ACT_VEC.wr_fire,
             $countones(`ACT_VEC.wr_fire) * (`ACT_VEC.write_max ? 4 : 16))
    `ACT_SUM(vec_rd_denials, c, |`ACT_VEC.win_rd_req_valid,
             $countones(`ACT_VEC.win_rd_req_valid & ~`ACT_VEC.win_rd_req_ready))
    `ACT_SUM(vec_wr_denials, c, |`ACT_VEC.win_wr_req_valid,
             $countones(`ACT_VEC.win_wr_req_valid & ~`ACT_VEC.win_wr_req_ready))
    `ACT_SUM(vec_wr_acks, c, |`ACT_VEC.win_wr_ack_valid, $countones(`ACT_VEC.win_wr_ack_valid))
    `ACT_EVENT(vec_publish, c, `ACT_ASYNC.vec_publish)
    `ACT_EVENT(vec_slot_acquire, c, `ACT_VEC.done_o && `ACT_VEC.pack_e4m3)
    `ACT_EVENT(vec_slot_release, c, `ACT_VEC.done_o && `ACT_VEC.update_pair)
    `ACT_EVENT(vec_output_wait, c, `ACT_VEC.busy_o && `ACT_VEC.front < `ACT_VEC.num_reads &&
               !`ACT_VEC.output_credit)

    // The integer divider runs all eight lanes in lockstep. The independent
    // shared FP DIV/SQRT serializer has one physical PE for DOT_P=2. Count
    // actual enable/mask separately from useful valid, unmasked batches.
    `ACT_EVENT(idiv_start, c, `ACT_SIMT.div_start)
    `ACT_EVENT(idiv_busy, c, `ACT_SIMT.div_busy)
    `ACT_EVENT(idiv_retire, c, `ACT_SIMT.div_done && `ACT_SIMT.div_accept)
    wire fp_pe_step = !`ACT_DIV.pe_ser.reset && `ACT_DIV.pe_enable;
    wire fp_pe_masked = fp_pe_step && `ACT_DIV.pe_mask_out[0];
    wire fp_pe_live = fp_pe_masked && `ACT_DIV.pe_ser.valid_in;
    `ACT_EVENT(fp_div_pe_enable, c, fp_pe_step)
    `ACT_EVENT(fp_div_pe_mask, c, fp_pe_masked)
    `ACT_EVENT(fp_div_lanes, c, fp_pe_live && !`ACT_DIV.g_units[0].fdiv_sqrt_unit.is_sqrt)
    `ACT_EVENT(fp_sqrt_lanes, c, fp_pe_live && `ACT_DIV.g_units[0].fdiv_sqrt_unit.is_sqrt)
    `ACT_EVENT(fp_div_wait, c, `ACT_DIV.pe_ser.valid_in && !`ACT_DIV.pe_enable)
    `ACT_EVENT(fp_div_requests, c, `ACT_DIV.pe_ser.valid_in && `ACT_DIV.pe_ser.ready_in)
    `ACT_EVENT(fp_div_returns, c, `ACT_DIV.pe_ser.valid_out && `ACT_DIV.pe_ser.ready_out)
    `ACT_EVENT(cta_drain, c, `ACT_SIMT.closing_q)
    `ACT_EVENT(cta_release, c, `ACT_CORE.perf_release_o)

    if (ENABLE_FOLD) begin : folded
      // Match each single-port RAM's write-before-read condition. The
      // 64-bit metadata array accepts independent low or high 32-bit writes.
      for (genvar s = 0; s < 4; ++s) begin : q_slice
        `define ACT_Q `ACT_FOLD.scorer.g_lane[s/2].unit.g_slice[s%2].slice
        `ACT_BANK(fold_q, c, s, 128, 0, `ACT_Q.read_i && !`ACT_Q.write_i, `ACT_Q.write_i, 128)
        `undef ACT_Q
      end
      wire meta_wr = `ACT_FOLD.scale_wr || `ACT_FOLD.weight_wr;
      `ACT_BANK(fold_meta, c, 0, 64, 0, `ACT_FOLD.scorer.meta_rd && !meta_wr, meta_wr, 32)
`ifdef OB4_FROZEN_C2
      for (genvar s = 0; s < 2; ++s) begin : key_slot
        wire key_we = `ACT_FOLD.fetch.k_commit && `ACT_FOLD.fetch.fill_q[0] == 1'(s);
        wire key_re = `ACT_FOLD.key_rd && `ACT_FOLD.fetch.slot_i == 1'(s) && !key_we;
        `ACT_BANK(fold_k, c, s, 512, 0, key_re, key_we, 512)
      end
      for (genvar b = 0; b < 8; ++b) begin : candidate_bank
        wire rd = `ACT_SELECT.g_bank[b].unit.read_i;
        wire wr = `ACT_SELECT.g_bank[b].unit.write_i;
        `ACT_BANK(fold_candidate, c, b, 51, 0, rd, wr, 51)
      end
      `ACT_EVENT(fold_mask_same_row, c, `ACT_SELECT.split && `ACT_SELECT.split_valid_q[0] &&
                 `ACT_SELECT.split_q == `ACT_SELECT.split_addr_q)
      `ACT_BANK(fold_mask, c, 0, 16, 0, `ACT_SELECT.split, `ACT_SELECT.split_valid_q[0], 16)
      `ACT_EVENT(fold_k_fill, c, `ACT_FOLD.fetch.k_commit && `ACT_FOLD.fetch.line_q == 5'd16)
`else
      wire [1:0] complete_slot;
      for (genvar s = 0; s < 2; ++s) begin : key_slot
        wire key_we = `ACT_FOLD.fetch.k_commit && `ACT_FOLD.fetch.k_slot == 1'(s);
        wire key_re = `ACT_FOLD.key_rd && `ACT_FOLD.group_q[0] == 1'(s);
        assign complete_slot[s] = key_we && `ACT_FOLD.fetch.g_key[s].received_q == 5'd16;
        `ACT_BANK(fold_k, c, s, 512, 0, key_re, key_we, 512)
      end
      `ACT_EVENT(fold_k_fill, c, |complete_slot)
      for (genvar i = 1; i <= 11; ++i) begin : heap_level
        `define LEVEL `ACT_SELECT.heap.g_level[i]
        `ACT_BANK(fold_heap, c, i, i == 1 ? 51 : 102, 0, `LEVEL.rd, |`LEVEL.wr,
                  51*$countones(`LEVEL.wr))
        `undef LEVEL
      end
      `ACT_BANK(fold_scratch, c, 0, 19, 0, `ACT_SELECT.order_ids.scratch_rd,
                `ACT_SELECT.order_ids.scratch_wr, 19)
`endif
      `ACT_EVENT(fold_start, c, `ACT_FOLD.start_i)
      `ACT_EVENT(fold_q_lines, c, `ACT_FOLD.rd_valid_o && `ACT_FOLD.rd_ready_i && `ACT_FOLD.fetch.query_q)
      `ACT_EVENT(fold_q_scale, c, `ACT_FOLD.scale_wr)
      `ACT_EVENT(fold_q_weight, c, `ACT_FOLD.weight_wr)
      `ACT_EVENT(fold_k_release, c, `ACT_FOLD.release_key)
      `ACT_EVENT(fold_score_issue, c, `ACT_FOLD.issue)
      `ACT_EVENT(fold_score_live, c, `ACT_FOLD.live)
      `ACT_EVENT(fold_even_live, c, `ACT_FOLD.live && !`ACT_FOLD.scorer.issue_key[0])
      `ACT_EVENT(fold_mul, c, `ACT_FOLD.scorer.hi.live && `ACT_FOLD.scorer.hi.head[0])
      `ACT_EVENT(fold_fma, c, `ACT_FOLD.scorer.hi.live && !`ACT_FOLD.scorer.hi.head[0])
      `ACT_EVENT(fold_add, c, `ACT_FOLD.scorer.add_tag.owner.live)
      `ACT_EVENT(fold_rank, c, `ACT_FOLD.rank_valid)
`ifdef OB4_FROZEN_C2
      `ACT_EVENT(fold_append, c, `ACT_SELECT.append)
      `ACT_EVENT(fold_merge_start, c, `ACT_SELECT.begin_merge)
      `ACT_EVENT(fold_split, c, `ACT_SELECT.split)
      `ACT_SUM(fold_split_active, c, `ACT_SELECT.split_valid_q[0], $countones(`ACT_SELECT.high | `ACT_SELECT.low))
      `ACT_SUM(fold_split_high, c, `ACT_SELECT.split_valid_q[0], $countones(`ACT_SELECT.high))
      `ACT_EVENT(fold_mask_feedback, c, `ACT_SELECT.split_valid_q[0])
      `ACT_EVENT(fold_copy_read, c, `ACT_SELECT.read_bank && !`ACT_SELECT.split && !`ACT_SELECT.export_issue)
      `ACT_EVENT(fold_copy_write, c, `ACT_SELECT.write_bank && !`ACT_SELECT.append)
      `ACT_EVENT(fold_export_live, c, `ACT_SELECT.export_issue && `ACT_SELECT.export_live)
      `ACT_EVENT(fold_export_pad, c, `ACT_SELECT.export_issue && !`ACT_SELECT.export_live)
`else
      `ACT_EVENT(fold_heap_pop, c, `ACT_SELECT.pop)
      `ACT_EVENT(fold_heap_accepted, c, `ACT_SELECT.accepted)
      `ACT_EVENT(fold_order_start, c, `ACT_SELECT.order_start)
`endif
      `ACT_EVENT(fold_words, c, `ACT_FOLD.word_valid && `ACT_FOLD.word_ready)
      `ACT_EVENT(fold_writer_lines, c, `ACT_FOLD.wr_fire)
      `ACT_EVENT(fold_writer_retires, c, `ACT_FOLD.wr_retire_i)
      `ACT_EVENT(fold_writer_wait, c, `ACT_FOLD.busy_o && `ACT_FOLD.waiting_b_q)
      `ACT_EVENT(fold_writer_join, c, `ACT_FOLD.waiting_b_q && `ACT_FOLD.wr_retire_i &&
                 `ACT_FOLD.wr_pending_q == 5'd1)
    end
  end
`undef ACT_ADDR
`undef ACT_BANK
`undef ACT_EVENT
`undef ACT_SUM
`undef ACT_SELECT
`undef ACT_FOLD
`undef ACT_DIV
`undef ACT_TM
`undef ACT_SM
`undef ACT_L1
`undef ACT_DIRECT
`undef ACT_VEC
`undef ACT_MMA
`undef ACT_TENSOR
`undef ACT_ASYNC
`undef ACT_SIMT
`undef ACT_CORE
`undef ACT_L2
`undef ACT_CLUSTER
`endif
