// A late grant must only select the credited result. COMMIT deliveries and
// TMA completions act independently of a winning, rejected or losing offer.
module tb_v2_barrier import openbpu4_pkg::*; #(parameter bit ENABLE_IDX = 1'b0) ();
  localparam logic [2:0] Init = 0, Expect = 1, Arrive = 2, Test = 3, Wait = 4;
  logic clk = 0, rst_n = 0;
  logic bar_router_req_valid;
  bar_router_req_t bar_router_req;
  bar_router_rsp_t bar_router_rsp;
  logic [7:0] commit_deliver_valid, warp_waiting_o, warp_woke_o;
  logic [7:0][3:0] commit_deliver_slot;
  logic [15:0][3:0] commit_slot_count_i;
  logic tma_complete_tx_valid;
  tma_complete_tx_t tma_complete_tx;
  logic [15:0] tma_bar_slot_busy_i, phase_flip_o, bar_parity_o;
  logic [15:0][24:0] bar_tx_bytes_o;
  logic [3:0] slot;
  logic idx_start_valid, idx_arrive_valid, idx_waiter_wake_o;
  idx_start_t idx_start;
  logic [3:0] idx_arrive_slot;
  logic [15:0] idx_claimable_o, idx_locked_o;
  openbpu4_barrier_unit #(.ENABLE_IDX(ENABLE_IDX)) dut (
    .cta_clear(1'b0),
    .bar_valid_o(), .bar_can_arrive_o(), .bar_quiet_o(), .bar_drained_o(), .*
  );

  task automatic drive(input logic [2:0] op, input logic [23:0] arg,
                       input logic valid = 1, input logic commit = 0,
                       input logic [16:0] debit = 0, input logic [2:0] wid = 0);
    bar_router_req_valid = valid;
    bar_router_req = {op, wid, slot, arg};
    commit_deliver_valid = 8'(commit);
    commit_deliver_slot = {8{slot}};
    commit_slot_count_i = '0;
    commit_slot_count_i[slot] = 4'(commit);
    tma_complete_tx_valid = debit != 0;
    tma_complete_tx = {slot, debit};
    tma_bar_slot_busy_i = '0;
    tma_bar_slot_busy_i[slot] = debit != 0;
    #1;
  endtask

  task automatic tick;
    #2 clk = 1;
    #2 clk = 0;
    #1;
  endtask

  task automatic setup_waiter(input logic [7:0] count, input logic [23:0] credit);
    drive(Init, {16'd0, count});
    assert (bar_router_rsp.legal);
    tick();
    drive(Expect, credit);
    assert (bar_router_rsp.legal && !bar_parity_o[slot]);
    tick();
    drive(Wait, 0, 1, 0, 0, 3);
    assert (bar_router_rsp.park_warp);
    tick();
    assert (warp_waiting_o == 8'h08);
  endtask

  task automatic flip;
    assert (phase_flip_o == (16'd1 << slot) && warp_woke_o == 8'h08);
    tick();
    drive(Test, 0);
    assert (bar_parity_o[slot] && bar_tx_bytes_o[slot] == 0 && bar_router_rsp.status == 1);
    assert (!phase_flip_o[slot] && (warp_waiting_o | warp_woke_o) == 0);
    tick();
  endtask

  task automatic parallel_returns;
    // Eight deliveries and an explicit ninth arrival wake both waiters.
    setup_waiter(9, 0);
    drive(Wait, 0, 1, 0, 0, 6);
    tick();
    drive(Init, 1);
    assert (!bar_router_rsp.legal && warp_waiting_o == 8'h48);
    tick();
    drive(Arrive, 128, 1, 0, 128);
    commit_deliver_valid = '1;
    commit_slot_count_i[slot] = 8;
    #1;
    assert (bar_router_rsp.legal && warp_woke_o == 8'h48 && phase_flip_o == (16'd1 << slot));
    tick();
    drive(Test, 0);
    assert (warp_waiting_o == 0 && bar_parity_o[slot] && dut.slot_q[slot].remaining == 9);

    // No ninth reservation. Reject ARRIVE but honor all eight deliveries.
    setup_waiter(8, 128);
    drive(Arrive, 0, 1, 0, 128);
    commit_deliver_valid = '1;
    commit_slot_count_i[slot] = 8;
    #1;
    assert (!bar_router_rsp.legal);
    flip();

    // Overflow suppresses only the offered credit, even on a flip edge.
    setup_waiter(1, 128);
    drive(Expect, 24'hff_ffff, 1, 1, 128);
    assert (!bar_router_rsp.legal);
    flip();

    // W3 cannot replace its own waiter. On the flip W4 joins the new
    // phase while the old waiter leaves, then wakes on the next flip.
    setup_waiter(1, 128);
    drive(Wait, 0, 1, 0, 0, 3);
    assert (!bar_router_rsp.legal && !bar_router_rsp.park_warp);
    tick();
    drive(Wait, 1, 1, 1, 128, 4);
    assert (bar_router_rsp.park_warp && warp_woke_o == 8'h08);
    tick();
    drive(Arrive, 0);
    assert (warp_waiting_o == 8'h10 && warp_woke_o == 8'h10 && bar_router_rsp.status == 1);
    tick();
    assert (warp_waiting_o == 0 && !bar_parity_o[slot]);
  endtask

  task automatic indexer_return;
    logic [3:0] other;
    other = slot ^ 4'd8;
    slot = other;
    setup_waiter(4, 128);
    slot ^= 4'd8;
    drive(Init, 1);
    tick();
    drive(Test, 0, 0);
    idx_start = {3'd2,slot,2'b00};
    idx_start_valid = 1;
    assert (idx_claimable_o[slot]);
    tick();
    idx_start_valid = 0;
    drive(Wait, 0, 1, 0, 0, 1);
    assert (bar_router_rsp.park_warp && idx_locked_o[slot]);
    tick();

    // A final Indexer ACK and native returns flip two independent slots.
    // W1 and W3 wake. W4's WAIT sees the flip without parking.
    drive(Wait, 0, 1, 0, 0, 4);
    idx_arrive_valid = 1;
    idx_arrive_slot = slot;
    commit_deliver_valid = 8'haa;
    commit_deliver_slot = {8{other}};
    commit_slot_count_i[other] = 4;
    tma_complete_tx_valid = 1;
    tma_complete_tx = {other,17'd128};
    tma_bar_slot_busy_i[other] = 1;
    #1;
    assert (phase_flip_o == ((16'd1 << slot) | (16'd1 << other)) &&
            warp_woke_o == 8'h0a && idx_waiter_wake_o && bar_router_rsp == {2'b10,32'd1});
    tick();
    idx_arrive_valid = 0;
    drive(Test, 0);
    assert (idx_locked_o == 0 && warp_waiting_o == 0 && idx_claimable_o[slot]);
    tick();
  endtask

  initial begin
    idx_start_valid = 0;
    idx_start = '0;
    idx_arrive_valid = 0;
    idx_arrive_slot = 0;
    slot = 0;
    drive(Init, 0, 0);
    tick();
    rst_n = 1;
    for (int s = 0; s < 16; s++) begin
      slot = 4'(s);
      // An older waiter wakes only on the actual transition. A speculative
      // EXPECT must not suppress the autonomous flip when the grant is lost.
      setup_waiter(1, 128);
      drive(Expect, 128, 0, 1, 128);
      flip();
      setup_waiter(1, 128);
      drive(Expect, 128, 1, 1, 128);
      assert (bar_router_rsp.legal && !phase_flip_o[slot] && !warp_woke_o[3]);
      tick();
      drive(Expect, 0, 0, 0, 128);
      assert (bar_tx_bytes_o[slot] == 128 && dut.slot_q[slot].remaining == 0);
      flip();

      setup_waiter(2, 0);
      drive(Arrive, 128, 1, 1, 128);
      assert (bar_router_rsp.legal && bar_router_rsp.status == 0);
      flip();
      setup_waiter(1, 0);
      drive(Expect, 0, 0, 0, 128);
      tick();
      drive(Arrive, 256, 1, 0, 128);
      assert ($signed(bar_tx_bytes_o[slot]) == -25'sd128);
      flip();

      // With identical returns TEST reads pre-edge parity and WAIT sees
      // post-edge parity without installing a new waiter.
      setup_waiter(1, 128);
      drive(Test, 0, 1, 1, 128);
      assert (bar_router_rsp.legal && bar_router_rsp.status == 0);
      flip();
      setup_waiter(1, 128);
      drive(Wait, 0, 1, 1, 128);
      assert (bar_router_rsp.legal && !bar_router_rsp.park_warp && bar_router_rsp.status == 1);
      flip();

      // Same-edge debit cannot make a credit overflowing the old balance legal.
      drive(Init, 1);
      tick();
      drive(Expect, 24'hff_ffff);
      tick();
      drive(Expect, 1, 1, 0, 128);
      assert (!bar_router_rsp.legal && bar_router_rsp.status == '1);
      tick();
      assert (bar_tx_bytes_o[slot] == 25'h0ff_ff7f);
      parallel_returns();
      if (ENABLE_IDX) indexer_return();
    end

    // Reach the signed lower bound using maximum-length TMA transfers.
    setup_waiter(1, 0);
    drive(Test, 0, 0, 0, 17'd65536);
    repeat (256) tick();
    drive(Expect, 24'hff_ffff);
    assert (bar_tx_bytes_o[slot] == 25'h100_0000 && bar_router_rsp.legal);
    tick();
    drive(Arrive, 1);
    assert (bar_tx_bytes_o[slot] == '1 && bar_router_rsp.legal);
    flip();
    $display("PASS V2 barriers, all slots, preview, grant, TMA, COMMIT, phase, overflow, IDX=%b",ENABLE_IDX);
    $finish;
  end
endmodule
