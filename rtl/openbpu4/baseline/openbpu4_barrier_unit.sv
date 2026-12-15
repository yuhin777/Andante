// Aggregate all sources before testing for a phase transition.
module openbpu4_barrier_unit import openbpu4_pkg::*; #(
  parameter bit ENABLE_IDX = 1'b0
) (
  input logic clk, rst_n, cta_clear,
  input logic idx_start_valid,
  input idx_start_t idx_start,
  input logic idx_arrive_valid,
  input logic [3:0] idx_arrive_slot,
  output logic [15:0] idx_claimable_o, bar_parity_o, idx_locked_o,
  output logic idx_waiter_wake_o,
  input logic bar_router_req_valid,
  input bar_router_req_t bar_router_req,
  output bar_router_rsp_t bar_router_rsp,
  input logic [7:0] commit_deliver_valid,
  input logic [7:0][3:0] commit_deliver_slot,
  input logic [15:0][3:0] commit_slot_count_i,
  input logic tma_complete_tx_valid,
  input tma_complete_tx_t tma_complete_tx,
  input logic [15:0] tma_bar_slot_busy_i,
  output logic [15:0] bar_valid_o, bar_can_arrive_o,
  output logic [15:0][24:0] bar_tx_bytes_o,
  output logic [7:0] warp_waiting_o, warp_woke_o,
  output logic bar_drained_o, bar_quiet_o,
  output logic [15:0] phase_flip_o
);
  typedef struct packed {
    logic valid, parity;
    logic [7:0] initial_count, remaining;
    logic signed [24:0] balance;
  } slot_t;
  slot_t [15:0] slot_q, slot_d;
  logic [7:0] waiting_q, waiting_d;
  logic [7:0][15:0] waiting_for;
  logic [7:0][3:0] wait_slot_q, wait_slot_d;
  logic [15:0][3:0] deliveries;
  logic [15:0][25:0] balance_next;
  logic [3:0] target;
  logic [2:0] op, wid;
  logic [23:0] arg;
  logic legal, init_ok, credit_ok, test_ok, wait_ok, fits, credit_zero;
  logic [15:0] waiter, selected, return_flip;
  logic [24:0] prior_bytes;
  logic signed [25:0] prior_ext, credit, target_debit, credited_balance;

  function automatic logic [3:0] delivery_count(input logic [7:0] hits);
    logic [3:0][1:0] pairs;
    for (int p = 0; p < 4; p++)
      pairs[p] = {1'b0, hits[2*p]} + {1'b0, hits[2*p+1]};
    return (4'(pairs[0]) + 4'(pairs[1])) + (4'(pairs[2]) + 4'(pairs[3]));
  endfunction

  assign {op, wid, target, arg} = bar_router_req;
  assign warp_waiting_o = waiting_q;
  assign bar_quiet_o = !(|waiting_q) && !(|commit_deliver_valid) &&
                       !tma_complete_tx_valid && !(|idx_locked_o);
  assign bar_drained_o = bar_quiet_o && !bar_router_req_valid;
  assign idx_waiter_wake_o = ENABLE_IDX && idx_arrive_valid && waiter[idx_arrive_slot] &&
                             phase_flip_o[idx_arrive_slot];

  always_ff @(posedge clk) begin
    if (!rst_n || cta_clear || !ENABLE_IDX) idx_locked_o <= '0;
    else if (idx_start_valid) idx_locked_o <= 16'b1 << idx_start.slot;
    else if (idx_arrive_valid) idx_locked_o <= '0;
  end

  always_comb begin
    waiter = '0;
    for (int w = 0; w < 8; w++) begin
      waiting_for[w] = waiting_q[w] ? 16'd1 << wait_slot_q[w] : '0;
      waiter |= waiting_for[w];
    end
    for (int s = 0; s < 16; s++) begin
      logic [7:0] hits;
      for (int r = 0; r < 8; r++)
        hits[r] = commit_deliver_valid[r] && commit_deliver_slot[r] == 4'(s);
      deliveries[s] = delivery_count(hits);
      bar_valid_o[s] = slot_q[s].valid;
      bar_tx_bytes_o[s] = slot_q[s].balance;
      bar_parity_o[s] = slot_q[s].parity;
      idx_claimable_o[s] = ENABLE_IDX && slot_q[s].valid &&
                           slot_q[s].initial_count == 8'd1 && slot_q[s].remaining == 8'd1 &&
                           slot_q[s].balance == 25'sd0 && commit_slot_count_i[s] == '0 &&
                           !tma_bar_slot_busy_i[s] && !waiter[s] && !idx_locked_o[s];
      bar_can_arrive_o[s] = slot_q[s].valid && !idx_locked_o[s] &&
                            slot_q[s].remaining > {4'd0, commit_slot_count_i[s]};
    end
  end

  // Select one pre-edge balance. A negative balance can accept any
  // 24-bit credit. Otherwise its complement is the remaining headroom.
  // A simultaneous debit cannot rescue an overflowing expectation.
  assign selected = 16'd1 << target;
  always_comb begin
    prior_bytes = '0;
    for (int s = 0; s < 16; s++)
      prior_bytes |= slot_q[s].balance & {25{selected[s]}};
  end
  assign fits = prior_bytes[24] || arg <= ~prior_bytes[23:0];
  assign init_ok = op == 3'd0 && arg[23:8] == '0 && arg[7:0] != '0 && !waiter[target] &&
                   !tma_bar_slot_busy_i[target] && commit_slot_count_i[target] == '0 &&
                   !idx_locked_o[target];
  assign credit_ok = fits && ((op == 3'd1 && bar_valid_o[target] && !idx_locked_o[target]) ||
                              (op == 3'd2 && bar_can_arrive_o[target]));
  assign test_ok = op == 3'd3 && bar_valid_o[target] && arg[23:1] == '0;
  assign wait_ok = op == 3'd4 && bar_valid_o[target] && arg[23:1] == '0 && !waiting_q[wid];
  assign legal = init_ok || credit_ok || test_ok || wait_ok;

  // Form the zero test in parallel with the target mux. Only the
  // selected slot can use the credit path, and only on a real grant.
  assign prior_ext = $signed({prior_bytes[24], prior_bytes});
  assign credit = $signed({2'b00, arg});
  assign target_debit = tma_complete_tx_valid && tma_complete_tx.bar_slot == target ?
                        $signed({9'b0, tma_complete_tx.bytes}) : 26'sd0;
  assign credit_zero = prior_ext == target_debit - credit;
  assign credited_balance = prior_ext + credit - target_debit;

  always_comb begin
    slot_d = slot_q;
    phase_flip_o = '0;
    for (int s = 0; s < 16; s++) begin
      logic fire, apply_credit, idx_arrive, arrive, credit_flip;
      logic [7:0] remaining;
      logic signed [25:0] prior, debit, balance;
      fire = bar_router_req_valid && selected[s];
      apply_credit = fire && credit_ok;
      idx_arrive = ENABLE_IDX && idx_arrive_valid && idx_arrive_slot == 4'(s);
      arrive = idx_arrive || (apply_credit && op == 3'd2);
      remaining = slot_q[s].remaining - {4'd0, deliveries[s]};
      prior = $signed({slot_q[s].balance[24], slot_q[s].balance});
      debit = tma_complete_tx_valid && tma_complete_tx.bar_slot == 4'(s) ?
              $signed({9'b0, tma_complete_tx.bytes}) : 26'sd0;
      balance = apply_credit ? credited_balance : prior - debit;
      balance_next[s] = balance;
      // A locked Indexer slot excludes explicit arrivals through the final ACK.
      return_flip[s] = slot_q[s].valid && remaining == {7'd0, idx_arrive} && prior == debit;
      credit_flip = slot_q[s].valid && remaining == {7'd0, idx_arrive || op == 3'd2} &&
                    credit_zero;
      if (fire && init_ok) begin
        slot_d[s] = {1'b1, 1'b0, arg[7:0], arg[7:0], 25'd0};
      end else begin
        slot_d[s].remaining = arrive ? remaining - 8'd1 : remaining;
        slot_d[s].balance = balance[24:0];
        phase_flip_o[s] = apply_credit ? credit_flip : return_flip[s];
        if (phase_flip_o[s]) begin
          slot_d[s].parity = !slot_q[s].parity;
          slot_d[s].remaining = slot_q[s].initial_count;
        end
      end
    end
  end

  always_comb begin
    waiting_d = waiting_q;
    wait_slot_d = wait_slot_q;
    // INIT cannot overwrite a slot with a waiter. Its saved phase
    // equals the current parity until the first flip, which releases it.
    for (int w = 0; w < 8; w++) begin
      warp_woke_o[w] = |(waiting_for[w] & phase_flip_o);
      if (warp_woke_o[w]) waiting_d[w] = 1'b0;
    end

    // WAIT observes post-return parity even during preview. It cannot
    // add credit, so neither park nor waiter allocation needs fits.
    bar_router_rsp.legal = legal;
    bar_router_rsp.park_warp = wait_ok && (bar_parity_o[target] ^ return_flip[target]) == arg[0];
    bar_router_rsp.status[31:1] = {31{!legal}};
    bar_router_rsp.status[0] = !legal || wait_ok || (op == 3'd2 && bar_parity_o[target]) ||
                               (test_ok && bar_parity_o[target] != arg[0]);
    if (bar_router_req_valid && bar_router_rsp.park_warp) begin
      waiting_d[wid] = 1'b1;
      wait_slot_d[wid] = target;
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n || cta_clear) begin
      slot_q <= '0;
      waiting_q <= '0;
      wait_slot_q <= '0;
    end else begin
      slot_q <= slot_d;
      waiting_q <= waiting_d;
      wait_slot_q <= wait_slot_d;
    end
  end

`ifndef SYNTHESIS
  // Independent widened arithmetic and saved phases check the shared
  // headroom test and the flip-only wake path against the slot contract.
  logic [7:0] wait_phase_q;
  wire signed [25:0] sum = $signed({slot_q[target].balance[24], slot_q[target].balance}) +
                           $signed({2'b00, arg});
  always_ff @(posedge clk) begin
    if (!rst_n || cta_clear) wait_phase_q <= '0;
    else if (bar_router_req_valid && bar_router_rsp.park_warp) wait_phase_q[wid] <= arg[0];
  end
  assert property (@(posedge clk) disable iff (!rst_n)
                   fits == (sum <= 26'sd16777215) && credit_zero == (sum == target_debit));
  assert property (@(posedge clk) disable iff (!rst_n) legal && op == 3'd4 |->
                   bar_router_rsp.park_warp == (slot_d[target].parity == arg[0]));
  assert property (@(posedge clk) disable iff (!rst_n) $onehot0(idx_locked_o));
  if (ENABLE_IDX) begin : gen_lock_checks
    assert property (@(posedge clk) disable iff (!rst_n) idx_start_valid |->
                     !(|idx_locked_o) && idx_claimable_o[idx_start.slot] &&
                     bar_parity_o[idx_start.slot] == idx_start.parity);
    assert property (@(posedge clk) disable iff (!rst_n) idx_arrive_valid |->
                     idx_locked_o[idx_arrive_slot] && phase_flip_o[idx_arrive_slot]);
    assert property (@(posedge clk) disable iff (!rst_n) idx_arrive_valid |=> !(|idx_locked_o));
  end
  for (genvar s = 0; s < 16; s++) begin : gen_bounds
    assert property (@(posedge clk) disable iff (!rst_n) idx_locked_o[s] |->
                     deliveries[s] == '0 && !(tma_complete_tx_valid && tma_complete_tx.bar_slot == 4'(s)) &&
                     !(bar_router_req_valid && legal && target == 4'(s) && op <= 3'd2));
    assert property (@(posedge clk) disable iff (!rst_n)
                     deliveries[s] <= commit_slot_count_i[s] &&
                     {4'b0, commit_slot_count_i[s]} <= slot_q[s].remaining);
    assert property (@(posedge clk) disable iff (!rst_n)
                     balance_next[s][25] == balance_next[s][24]);
    assert property (@(posedge clk) disable iff (!rst_n) slot_q[s].valid |->
                     slot_q[s].initial_count != '0 &&
                     (slot_q[s].remaining != '0 || slot_q[s].balance != '0));
  end
  for (genvar w = 0; w < 8; w++) begin : gen_wait
    assert property (@(posedge clk) disable iff (!rst_n)
                     waiting_q[w] |-> slot_q[wait_slot_q[w]].valid &&
                     slot_q[wait_slot_q[w]].parity == wait_phase_q[w]);
    assert property (@(posedge clk) disable iff (!rst_n)
                     warp_woke_o[w] == (waiting_q[w] &&
                     slot_d[wait_slot_q[w]].parity != wait_phase_q[w]));
    assert property (@(posedge clk) disable iff (!rst_n) warp_woke_o[w] |=> !waiting_q[w]);
  end
  assert property (@(posedge clk) disable iff (!rst_n) tma_complete_tx_valid |->
                   bar_valid_o[tma_complete_tx.bar_slot] && tma_bar_slot_busy_i[tma_complete_tx.bar_slot]);
  assert property (@(posedge clk) disable iff (!rst_n) cta_clear |->
                   waiting_q == '0 && commit_slot_count_i == '0 && tma_bar_slot_busy_i == '0 &&
                   idx_locked_o == '0 && !(ENABLE_IDX && (idx_start_valid || idx_arrive_valid)));
`endif
endmodule
