// CTA phase state. A BIND reserves one registered event for this warp's next launch.
`default_nettype none

module openbpu4_phases (
  input  logic        clk, rst_n, cta_clear,
  input  logic [1:0]  wid,
  input  logic [3:0]  op,
  input  logic [2:0]  slot,
  input  logic [31:0] argument,
  input  logic        apply_op, consume_binding,
  input  logic [3:0]  mma_credit, copy_credit,
  output logic        op_legal,
  output logic [31:0] op_result,
  output logic [3:0]  issued_tag
);
  localparam logic [3:0] EXPECT_OP = 4'd10, ARRIVE = 4'd11, BIND = 4'd12, TEST_OP = 4'd13;
  logic [7:0] phase_q, phase_d;
  logic [7:0][3:0] arrived_q, arrived_d;
  logic [7:0][2:0] participants_q, participants_d;
  logic [7:0][5:0] pending_q, pending_d, unbound_q, unbound_d;
  logic [3:0][3:0] binding_q;

  assign issued_tag = binding_q[wid];
  always_comb begin
    op_result = '0;
    case (op)
      EXPECT_OP: op_legal = argument <= (32'd32 - 32'(pending_q[slot]));
      ARRIVE: begin
        op_legal = (argument >= 32'd1) && (argument <= 32'd4) && !arrived_q[slot][wid]
                && ((participants_q[slot] == 0) || (participants_q[slot] == argument[2:0]));
        op_result = 32'(phase_q[slot]);
      end
      BIND: op_legal = !issued_tag[3] && (unbound_q[slot] != 0);
      TEST_OP: begin
        op_legal = argument <= 32'd1;
        op_result = 32'(phase_q[slot] != argument[0]);
      end
      default: op_legal = 1'b0;
    endcase
  end

  // All sources contribute on the same edge, including two completions for one slot.
  always_comb begin
    phase_d = phase_q;
    arrived_d = arrived_q;
    participants_d = participants_q;
    unbound_d = unbound_q;
    for (int i = 0; i < 8; i++) begin
      pending_d[i] = pending_q[i] - 6'(mma_credit == {1'b1, 3'(i)})
                                  - 6'(copy_credit == {1'b1, 3'(i)});
      if (apply_op && slot == 3'(i)) begin
        case (op)
          EXPECT_OP: begin
            pending_d[i] = pending_d[i] + argument[5:0];
            unbound_d[i] = unbound_q[i] + argument[5:0];
          end
          ARRIVE: begin
            arrived_d[i][wid] = 1'b1;
            participants_d[i] = argument[2:0];
          end
          BIND: unbound_d[i] = unbound_q[i] - 6'd1;
          default: ;
        endcase
      end
      if ((participants_d[i] != 0) && (3'($countones(arrived_d[i])) == participants_d[i])
          && (pending_d[i] == 0)) begin
        phase_d[i] = !phase_q[i];
        arrived_d[i] = '0;
        participants_d[i] = '0;
      end
    end
  end

  always_ff @(posedge clk) begin
    if (!rst_n || cta_clear) begin
      phase_q <= '0;
      arrived_q <= '0;
      participants_q <= '0;
      pending_q <= '0;
      unbound_q <= '0;
      binding_q <= '0;
    end else begin
      phase_q <= phase_d;
      arrived_q <= arrived_d;
      participants_q <= participants_d;
      pending_q <= pending_d;
      unbound_q <= unbound_d;
      if (apply_op && op == BIND) binding_q[wid] <= {1'b1, slot};
      if (consume_binding) binding_q[wid] <= '0;
    end
  end

`ifndef SYNTHESIS
  for (genvar i = 0; i < 8; i++) begin : gen_phase_bounds
    assert property (@(posedge clk) disable iff (!rst_n)
                     pending_q[i] <= 6'd32 && unbound_q[i] <= pending_q[i]);
  end
`endif
endmodule

`default_nettype wire
