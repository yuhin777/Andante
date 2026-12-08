// The cluster holds the memory lock across the entire instruction and drains
// buffered stores before releasing it. Each lane sees all lower lanes' writes.
module openbpu4_amo import openbpu4_pkg::*; (
  input logic clk, rst_n, cta_clear,
  input logic start_i, global_i,
  input logic [2:0] wid_i,
  input logic [4:0] funct5_i,
  input lsu_gmem_req_t op_i,
  input logic invalidate_global_i, invalidate_local_i,
  output logic busy_o, done_o,
  output logic [7:0][63:0] result_o,
  output logic req_valid,
  input logic req_ready,
  output lsu_gmem_req_t req,
  input logic rsp_valid,
  output logic rsp_ready,
  input lsu_gmem_rsp_t rsp
);
  localparam logic [4:0] Lr = 5'b00010, Sc = 5'b00011;
  typedef enum logic [2:0] {Idle, SelectLane, Read, WaitData, Write} state_t;
  state_t state_q;
  lsu_gmem_req_t op_q;
  logic [4:0] fn_q;
  logic [2:0] wid_q, lane;
  logic global_q;
  logic [63:0] store_q, addr, old_value, operand;
  logic is_word, sc_ok, lane_done;

  // One reservation per SIMT thread. Natural alignment makes bit 2 the only
  // possible distinction between two words in the same doubleword.
  typedef struct packed {
    logic is_global, is_word;
    logic [63:2] tag;
  } reservation_t;
  reservation_t reservation_q [64];
  logic [63:0] valid_q;
  logic [5:0] owner;
  reservation_t current;

  function automatic logic [63:0] extend(input logic [63:0] data, input logic word_op);
    return word_op ? {{32{data[31]}}, data[31:0]} : data;
  endfunction

  function automatic logic [63:0] modify(
      input logic [4:0] fn, input logic [63:0] a, b);
    // Sign extension also preserves unsigned order among 32-bit operands.
    case (fn)
      5'b00000: return a + b;
      5'b00001: return b;
      5'b00100: return a ^ b;
      5'b01000: return a | b;
      5'b01100: return a & b;
      5'b10000: return $signed(a) < $signed(b) ? a : b;
      5'b10100: return $signed(a) > $signed(b) ? a : b;
      5'b11000: return a < b ? a : b;
      5'b11100: return a > b ? a : b;
      default:  return '0;
    endcase
  endfunction

  always_comb begin
    lane = '0;
    for (int i = 7; i >= 0; i--) begin
      if (op_q.lane_mask[i]) lane = 3'(i);
    end
    addr = op_q.addr[lane];
    is_word = op_q.size[lane] == 2'd2;
    owner = {wid_q, lane};
    current = {global_q, is_word, addr[63:2]};
    sc_ok = valid_q[owner] && reservation_q[owner] == current &&
            !(global_q ? invalidate_global_i : invalidate_local_i);
    old_value = extend(rsp.rdata[lane], is_word);
    operand = extend(op_q.wdata[lane], is_word);

    req = '0;
    req.lane_mask = 8'b1 << lane;
    req.is_write = state_q == Write;
    req.addr[lane] = addr;
    req.size[lane] = op_q.size[lane];
    req.wdata[lane] = is_word ? {32'b0, store_q[31:0]} : store_q;
  end
  assign lane_done = (state_q == Write && req_ready) ||
                     (state_q == WaitData && rsp_valid && fn_q == Lr) ||
                     (state_q == SelectLane && fn_q == Sc && !sc_ok);
  assign busy_o = state_q != Idle;
  assign req_valid = state_q == Read || state_q == Write;
  assign rsp_ready = state_q == WaitData;

  always_ff @(posedge clk) begin
    if (!rst_n || cta_clear) begin
      state_q <= Idle;
      done_o <= 1'b0;
    end else begin
      done_o <= 1'b0;
      if (lane_done) begin
        op_q.lane_mask[lane] <= 1'b0;
        if (state_q == SelectLane) result_o[lane] <= 64'd1;
        if (state_q == WaitData) result_o[lane] <= old_value;
        if (op_q.lane_mask == req.lane_mask) begin
          state_q <= Idle;
          done_o <= 1'b1;
        end else begin
          state_q <= SelectLane;
        end
      end else begin
        case (state_q)
          Idle: if (start_i) begin
            op_q <= op_i;
            fn_q <= funct5_i;
            wid_q <= wid_i;
            global_q <= global_i;
            result_o <= '0;
            if (|op_i.lane_mask) state_q <= SelectLane;
            else done_o <= 1'b1;
          end
          SelectLane: begin
            if (fn_q == Sc) begin
              store_q <= operand;
              state_q <= Write;
            end else begin
              state_q <= Read;
            end
          end
          Read: if (req_ready) state_q <= WaitData;
          WaitData: if (rsp_valid) begin
            result_o[lane] <= old_value;
            store_q <= modify(fn_q, old_value, operand);
            state_q <= Write;
          end
          default: state_q <= state_q;
        endcase
      end
    end
  end

  // Every SC consumes its own reservation, including a failed attempt. A
  // successful store also invalidates all overlapping reservations on fire.
  for (genvar i = 0; i < 64; i++) begin : gen_reservation
    wire invalidate = reservation_q[i].is_global ? invalidate_global_i : invalidate_local_i;
    wire overlap = reservation_q[i].is_global == global_q &&
                   reservation_q[i].tag[63:3] == addr[63:3] &&
                   (!reservation_q[i].is_word || !is_word || reservation_q[i].tag[2] == addr[2]);
    always_ff @(posedge clk) begin
      if (!rst_n || cta_clear) begin
        valid_q[i] <= 1'b0;
      end else if (state_q == WaitData && rsp_valid && fn_q == Lr && owner == 6'(i)) begin
        reservation_q[i] <= current;
        valid_q[i] <= !(global_q ? invalidate_global_i : invalidate_local_i);
      end else if (invalidate || (state_q == SelectLane && fn_q == Sc && owner == 6'(i)) ||
                   (state_q == Write && req_ready && overlap)) begin
        valid_q[i] <= 1'b0;
      end
    end
  end

`ifndef SYNTHESIS
  assert property (@(posedge clk) disable iff (!rst_n || cta_clear)
                   req_valid && !req_ready |=> req_valid && $stable(req));
  always_ff @(posedge clk) begin
    if (rst_n && rsp_ready && rsp_valid) assert (rsp.lane_mask == req.lane_mask);
  end
`endif
endmodule
