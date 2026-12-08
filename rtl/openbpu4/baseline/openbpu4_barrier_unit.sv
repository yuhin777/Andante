// Aggregate all sources before testing for a phase transition.
module openbpu4_barrier_unit import openbpu4_pkg::*; (
  input logic clk, rst_n, cta_clear,
  input logic bar_router_req_valid,
  input bar_router_req_t bar_router_req,
  output bar_router_rsp_t bar_router_rsp,
  input logic [7:0] commit_deliver_valid,
  input logic [7:0][3:0] commit_deliver_slot,
  input logic [15:0][3:0] commit_slot_count_i,
  input logic dxa_complete_tx_valid,
  input dxa_complete_tx_t dxa_complete_tx,
  input logic [15:0] dxa_bar_slot_busy_i,
  output logic [15:0] bar_valid_o, bar_can_arrive_o,
  output logic [15:0][24:0] bar_tx_bytes_o,
  output logic [7:0] warp_waiting_o, warp_woke_o,
  output logic bar_drained_o,
  output logic [15:0] phase_flip_o
);
  typedef struct packed {
    logic valid, parity;
    logic [7:0] initial_count, remaining;
    logic signed [24:0] balance;
  } slot_t;
  slot_t [15:0] slot_q, slot_d;
  logic [7:0] waiting_q, waiting_d, wait_phase_q, wait_phase_d;
  logic [7:0][3:0] wait_slot_q, wait_slot_d;
  logic [15:0][3:0] deliveries;
  logic [15:0][25:0] balance_next;
  logic [3:0] target;
  logic [2:0] op, wid;
  logic [23:0] arg;
  logic legal, has_waiter;
  logic signed [25:0] sum;

  assign {op, wid, target, arg} = bar_router_req;
  assign warp_waiting_o = waiting_q;
  assign bar_drained_o = !(|waiting_q) && !(|commit_deliver_valid) &&
                         !dxa_complete_tx_valid && !bar_router_req_valid;

  always_comb begin
    deliveries = '0;
    for (int r = 0; r < 8; r++) begin
      if (commit_deliver_valid[r])
        deliveries[commit_deliver_slot[r]] = deliveries[commit_deliver_slot[r]] + 4'd1;
    end
    for (int s = 0; s < 16; s++) begin
      bar_valid_o[s] = slot_q[s].valid;
      bar_tx_bytes_o[s] = slot_q[s].balance;
      bar_can_arrive_o[s] = slot_q[s].valid &&
                            slot_q[s].remaining > {4'd0, commit_slot_count_i[s]};
    end
  end

  // Check the pre-edge count and balance, including reservations that retire now.
  always_comb begin
    has_waiter = 1'b0;
    for (int w = 0; w < 8; w++)
      if (waiting_q[w] && wait_slot_q[w] == target) has_waiter = 1'b1;
    sum = $signed({slot_q[target].balance[24], slot_q[target].balance}) +
          $signed({2'b00, arg});
    case (op)
      3'd0: legal = arg[23:8] == '0 && arg[7:0] != '0 && !has_waiter &&
                    !dxa_bar_slot_busy_i[target] && commit_slot_count_i[target] == '0;
      3'd1: legal = bar_valid_o[target] && sum <= 26'sd16777215;
      3'd2: legal = bar_can_arrive_o[target] && sum <= 26'sd16777215;
      3'd3: legal = bar_valid_o[target] && arg[23:1] == '0;
      3'd4: legal = bar_valid_o[target] && arg[23:1] == '0 && !waiting_q[wid];
      default: legal = 1'b0;
    endcase
  end

  always_comb begin
    slot_d = slot_q;
    phase_flip_o = '0;
    for (int s = 0; s < 16; s++) begin
      logic apply_req, arrive;
      logic signed [25:0] credit, debit, balance;
      apply_req = bar_router_req_valid && legal && target == 4'(s);
      arrive = apply_req && op == 3'd2;
      credit = apply_req && (op == 3'd1 || op == 3'd2) ? $signed({2'b00, arg}) : 26'sd0;
      debit = dxa_complete_tx_valid && dxa_complete_tx.bar_slot == 4'(s) ?
              $signed({9'b0, dxa_complete_tx.bytes}) : 26'sd0;
      balance = $signed({slot_q[s].balance[24], slot_q[s].balance}) + credit - debit;
      balance_next[s] = balance;
      if (apply_req && op == 3'd0) begin
        slot_d[s] = {1'b1, 1'b0, arg[7:0], arg[7:0], 25'd0};
      end else begin
        slot_d[s].remaining = slot_q[s].remaining - {4'd0, deliveries[s]} - {7'd0, arrive};
        slot_d[s].balance = balance[24:0];
        if (slot_q[s].valid && slot_d[s].remaining == '0 && balance == 26'sd0) begin
          phase_flip_o[s] = 1'b1;
          slot_d[s].parity = !slot_q[s].parity;
          slot_d[s].remaining = slot_q[s].initial_count;
        end
      end
    end
  end

  always_comb begin
    waiting_d = waiting_q;
    wait_slot_d = wait_slot_q;
    wait_phase_d = wait_phase_q;
    for (int w = 0; w < 8; w++) begin
      warp_woke_o[w] = waiting_q[w] && slot_d[wait_slot_q[w]].parity != wait_phase_q[w];
      if (warp_woke_o[w]) waiting_d[w] = 1'b0;
    end

    bar_router_rsp = {legal, 1'b0, legal ? 32'd0 : 32'hffff_ffff};
    if (legal) begin
      case (op)
        3'd2: bar_router_rsp.status[0] = slot_q[target].parity;
        3'd3: bar_router_rsp.status[0] = slot_q[target].parity != arg[0];
        3'd4: begin
          bar_router_rsp.status = 32'd1;
          bar_router_rsp.park_warp = slot_d[target].parity == arg[0];
          if (bar_router_req_valid && bar_router_rsp.park_warp) begin
            waiting_d[wid] = 1'b1;
            wait_slot_d[wid] = target;
            wait_phase_d[wid] = arg[0];
          end
        end
        default: ;
      endcase
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n || cta_clear) begin
      slot_q <= '0;
      waiting_q <= '0;
      wait_slot_q <= '0;
      wait_phase_q <= '0;
    end else begin
      slot_q <= slot_d;
      waiting_q <= waiting_d;
      wait_slot_q <= wait_slot_d;
      wait_phase_q <= wait_phase_d;
    end
  end

`ifndef SYNTHESIS
  for (genvar s = 0; s < 16; s++) begin : gen_bounds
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
    assert property (@(posedge clk) disable iff (!rst_n) warp_woke_o[w] |=> !waiting_q[w]);
  end
  assert property (@(posedge clk) disable iff (!rst_n) dxa_complete_tx_valid |->
                   bar_valid_o[dxa_complete_tx.bar_slot] && dxa_bar_slot_busy_i[dxa_complete_tx.bar_slot]);
  assert property (@(posedge clk) disable iff (!rst_n) cta_clear |->
                   waiting_q == '0 && commit_slot_count_i == '0 && dxa_bar_slot_busy_i == '0);
`endif
endmodule
