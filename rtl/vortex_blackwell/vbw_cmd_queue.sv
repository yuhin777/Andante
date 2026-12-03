// Two-record in-order MMA command queue and barrier retirement controller.
// Accepts up to two descriptors (legal or malformed), schedules slice issue
// in strict acceptance order (skipping malformed records), and delivers
// completion barrier events in acceptance order with next-edge record reuse.

`default_nettype none

module vbw_cmd_queue
  import vbw_pkg::*;
#(
  parameter int BAR_ADDR_W      = 8,
  parameter int LOCAL_MEM_BYTES = 65536
) (
  input  logic                                    clk,
  input  logic                                    rst_n,

  // MMA launch interface
  input  logic                                    cmd_req_valid,
  output logic                                    cmd_req_ready,
  input  logic                                    cmd_tmask0,
  input  logic [31:0]                             cmd_a,
  input  logic [31:0]                             cmd_b,
  input  logic [31:0]                             cmd_d,
  input  logic [31:0]                             cmd_flags,
  input  logic [31:0]                             cmd_scale_a,
  input  logic [31:0]                             cmd_scale_b,
  input  logic [31:0]                             cmd_rs2_reserved,
  input  logic [BAR_ADDR_W-1:0]                   cmd_bar_addr,
  output logic [31:0]                             cmd_rsp_status,

  // CTA transaction barrier event output (in-order, stable until transfer)
  output logic                                    bar_ev_valid,
  input  logic                                    bar_ev_ready,
  output logic [BAR_ADDR_W-1:0]                   bar_ev_addr,
  output logic                                    bar_ev_rec_o,

  // Status and coordination outputs to engine
  output vbw_cmd_rec_t [NUM_RECORDS-1:0]          rec_o,
  output logic                                    head_o,
  output logic [1:0]                              count_o,
  output logic                                    exec_valid_o,
  output logic                                    exec_rec_o,
  output logic [5:0]                              exec_slice_o,
  output logic                                    rec_accept_valid_o,
  output logic                                    rec_accept_id_o,
  output logic                                    rec_accept_malformed_o,
  output logic                                    rec_retire_valid_o,
  output logic                                    rec_retire_id_o,
  output logic                                    busy_o,

  // Feedback inputs from execution and drain pipelines
  input  logic                                    dot_issue_fire_i,
  input  logic [NUM_RECORDS-1:0]                  acks_done_i
);
  vbw_cmd_rec_t [NUM_RECORDS-1:0]                 rec_q, rec_d;
  logic [NUM_RECORDS-1:0][BAR_ADDR_W-1:0]         bar_addr_q, bar_addr_d;
  logic [NUM_RECORDS-1:0]                         exec_done_q, exec_done_d;
  logic                                           head_q, head_d;
  logic [1:0]                                     count_q, count_d;
  logic [5:0]                                     exec_slice_q, exec_slice_d;

  logic desc_legal;
  logic tail_idx;
  logic tail_head_inv;
  logic cmd_req_fire;
  logic bar_ev_fire;
  logic head_drain_done;
  logic head_exec_elig;
  logic tail_exec_elig;

  assign desc_legal = vbw_desc_legal(
    cmd_tmask0,
    cmd_a,
    cmd_b,
    cmd_d,
    cmd_flags,
    cmd_scale_a,
    cmd_scale_b,
    cmd_rs2_reserved,
    32'(LOCAL_MEM_BYTES)
  );

  // Ready depends strictly on registered occupancy: a record retired on edge e
  // decrements count_q on e and becomes available to accept on edge e+1.
  assign cmd_req_ready          = (count_q < 2'd2);
  assign cmd_rsp_status         = desc_legal ? 32'd0 : INVALID_U32;
  assign tail_idx               = head_q ^ count_q[0];
  assign tail_head_inv          = ~head_q;
  assign cmd_req_fire           = cmd_req_valid && cmd_req_ready;

  // All 512 write ACKs imply all 64 dot issues and all 512 D write grants.
  assign head_drain_done        = acks_done_i[head_q];
  assign bar_ev_valid           = (count_q != 2'd0)
                                  && (rec_q[head_q].is_malformed || head_drain_done);
  assign bar_ev_addr            = bar_addr_q[head_q];
  assign bar_ev_rec_o           = head_q;
  assign bar_ev_fire            = bar_ev_valid && bar_ev_ready;

  // Select oldest valid legal record that has not yet issued all 64 slices.
  // Computing directly from head_q ensures a successor executes immediately
  // even while an older legal or malformed record waits for barrier transfer.
  assign head_exec_elig         = (count_q >= 2'd1)
                                  && !rec_q[head_q].is_malformed
                                  && !exec_done_q[head_q];
  assign tail_exec_elig         = (count_q == 2'd2)
                                  && !rec_q[tail_head_inv].is_malformed
                                  && !exec_done_q[tail_head_inv];

  assign exec_valid_o           = head_exec_elig || tail_exec_elig;
  assign exec_rec_o             = head_exec_elig ? head_q : tail_head_inv;
  assign exec_slice_o           = exec_slice_q;

  assign rec_o                  = rec_q;
  assign head_o                 = head_q;
  assign count_o                = count_q;
  assign rec_accept_valid_o     = cmd_req_fire;
  assign rec_accept_id_o        = tail_idx;
  assign rec_accept_malformed_o = !desc_legal;
  assign rec_retire_valid_o     = bar_ev_fire;
  assign rec_retire_id_o        = head_q;
  assign busy_o                 = (count_q != 2'd0);

  always_comb begin
    rec_d        = rec_q;
    bar_addr_d   = bar_addr_q;
    exec_done_d  = exec_done_q;
    head_d       = head_q;
    count_d      = count_q;
    exec_slice_d = exec_slice_q;

    // Retire oldest record on barrier event transfer
    if (bar_ev_fire) begin
      rec_d[head_q]       = '0;
      exec_done_d[head_q] = 1'b0;
      head_d              = ~head_q;
    end

    // Accept new descriptor into tail_idx (guaranteed != head_q when retiring)
    if (cmd_req_fire) begin
      rec_d[tail_idx].valid        = 1'b1;
      rec_d[tail_idx].is_malformed = !desc_legal;
      rec_d[tail_idx].is_fp4       = desc_legal ? cmd_flags[0]     : 1'b0;
      rec_d[tail_idx].acc_en       = desc_legal ? cmd_flags[1]     : 1'b0;
      rec_d[tail_idx].a_from_tmem  = desc_legal ? cmd_flags[4]     : 1'b0;
      rec_d[tail_idx].a_smem_line  = (desc_legal && !cmd_flags[4]) ? cmd_a[15:7]      : 9'd0;
      rec_d[tail_idx].b_smem_line  = desc_legal                    ? cmd_b[15:7]      : 9'd0;
      rec_d[tail_idx].a_tmem_col   = (desc_legal &&  cmd_flags[4]) ? cmd_a[8:0]       : 9'd0;
      rec_d[tail_idx].d_tmem_col   = desc_legal                    ? cmd_d[8:0]       : 9'd0;
      rec_d[tail_idx].scale_a_col  = (desc_legal &&  cmd_flags[0]) ? cmd_scale_a[8:0] : 9'd0;
      rec_d[tail_idx].scale_b_col  = (desc_legal &&  cmd_flags[0]) ? cmd_scale_b[8:0] : 9'd0;
      bar_addr_d[tail_idx]         = cmd_bar_addr;
      exec_done_d[tail_idx]        = !desc_legal;
    end

    case ({cmd_req_fire, bar_ev_fire})
      2'b10:   count_d = count_q + 2'd1;
      2'b01:   count_d = count_q - 2'd1;
      default: count_d = count_q;
    endcase

    // Advance executing slice cursor on accepted dot issue beat
    if (exec_valid_o && dot_issue_fire_i) begin
      if (exec_slice_q == 6'd63) begin
        exec_done_d[exec_rec_o] = 1'b1;
        exec_slice_d            = 6'd0;
      end else begin
        exec_slice_d            = exec_slice_q + 6'd1;
      end
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      rec_q        <= '0;
      bar_addr_q   <= '0;
      exec_done_q  <= '0;
      head_q       <= 1'b0;
      count_q      <= 2'd0;
      exec_slice_q <= 6'd0;
    end else begin
      rec_q        <= rec_d;
      bar_addr_q   <= bar_addr_d;
      exec_done_q  <= exec_done_d;
      head_q       <= head_d;
      count_q      <= count_d;
      exec_slice_q <= exec_slice_d;
    end
  end

`ifndef SYNTHESIS
  logic                  bar_ev_hold_q;
  logic [BAR_ADDR_W-1:0] bar_ev_addr_hold_q;
  logic                  bar_ev_rec_hold_q;

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      bar_ev_hold_q      <= 1'b0;
      bar_ev_addr_hold_q <= '0;
      bar_ev_rec_hold_q  <= 1'b0;
    end else begin
      if (bar_ev_hold_q) begin
        assert (bar_ev_valid)
          else $error("vbw_cmd_queue: bar_ev_valid dropped before transfer");
        assert (bar_ev_addr == bar_ev_addr_hold_q)
          else $error("vbw_cmd_queue: bar_ev_addr changed before transfer");
        assert (bar_ev_rec_o == bar_ev_rec_hold_q)
          else $error("vbw_cmd_queue: bar_ev_rec_o changed before transfer");
      end
      bar_ev_hold_q      <= bar_ev_valid && !bar_ev_ready;
      bar_ev_addr_hold_q <= bar_ev_addr;
      bar_ev_rec_hold_q  <= bar_ev_rec_o;

      assert (count_q <= 2'd2)
        else $error("vbw_cmd_queue: count_q out of range");
      if (dot_issue_fire_i) begin
        assert (exec_valid_o)
          else $error("vbw_cmd_queue: dot_issue_fire_i asserted without exec_valid_o");
      end
      if (cmd_req_fire && bar_ev_fire) begin
        assert (tail_idx != head_q)
          else $error("vbw_cmd_queue: simultaneous accept and retire targeted same record");
      end
      if (exec_valid_o && dot_issue_fire_i && bar_ev_fire) begin
        assert (exec_rec_o != head_q)
          else $error("vbw_cmd_queue: retiring record was still executing");
      end
      if ((count_q != 2'd0) && !rec_q[head_q].is_malformed && acks_done_i[head_q]) begin
        assert (exec_done_q[head_q])
          else $error("vbw_cmd_queue: acks_done asserted before exec_done on head record");
      end
    end
  end
`endif
endmodule

`default_nettype wire
