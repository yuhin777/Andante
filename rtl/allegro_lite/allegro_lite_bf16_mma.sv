// One row-major 16x16x16 BF16 MMA. Bases are word-aligned byte addresses.
// A read has one response. A store transfers when the memory request fires.
// The caller owns the three tile regions until completion and orders writes
// before making completion visible to other scratchpad users.
module allegro_lite_bf16_mma
  import blackwell_dot_pkg::*;
(
  input  logic clk,
  input  logic rst_n,
  input  logic cmd_valid,
  output logic cmd_ready,
  input  logic [31:0] cmd_a_addr,
  input  logic [31:0] cmd_b_addr,
  input  logic [31:0] cmd_d_addr,
  input  logic cmd_accumulate,
  output logic done_valid,
  input  logic done_ready,
  output logic mem_req_valid,
  input  logic mem_req_ready,
  output logic mem_req_write,
  output logic [31:0] mem_req_addr,
  output logic [31:0] mem_req_wdata,
  input  logic mem_rsp_valid,
  output logic mem_rsp_ready,
  input  logic [31:0] mem_rsp_rdata
);
  typedef enum logic [3:0] {
    Idle, ReadB, WaitB, ReadA, WaitA, ReadD, WaitD, IssueDot, CollectDot, StoreD, Done
  } state_t;
  state_t state;
  logic [31:0] a_base, b_base, d_base;
  logic accumulate;
  logic [6:0] b_word;
  logic [2:0] a_word;
  logic [3:0] row, col;
  // Load the prior FP32 row only for an accumulating command. Compute in
  // place, then drain the whole row through the single scratchpad port.
  logic [31:0] accum_row [16];

  // B is reused for all rows. Each read supplies consecutive columns at one k.
  logic [1:0][15:0] b_tile [16][8];
  logic [1:0][15:0] a_row [8];
  wide_req_t dot_req;
  logic dot_ready, dot_valid;
  logic [31:0] dot_result;

  always_comb begin
    dot_req = '0;
    dot_req.c = accumulate ? accum_row[col] : 32'b0;
    for (int k = 0; k < 16; k++) begin
      dot_req.a[k] = wide_decode({16'b0, a_row[k/2][k%2]}, 4'd1, 1'b0);
      dot_req.b[k] = wide_decode({16'b0, b_tile[k][col[3:1]][col[0]]}, 4'd1, 1'b0);
    end
  end

  blackwell_f16tf32_dot dot (
    .clk, .rst_n,
    .req_valid(state == IssueDot), .req_ready(dot_ready), .req_payload(dot_req),
    .rsp_valid(dot_valid), .rsp_ready(state == CollectDot),
    .rsp_payload(dot_result)
  );

  always_comb begin
    cmd_ready = state == Idle;
    done_valid = state == Done;
    mem_rsp_ready = state inside {WaitB, WaitA, WaitD};
    mem_req_valid = 1'b0;
    mem_req_write = 1'b0;
    mem_req_addr = '0;
    mem_req_wdata = '0;
    case (state)
      ReadB: begin
        mem_req_valid = 1'b1;
        mem_req_addr = b_base + {23'b0, b_word, 2'b00};
      end
      ReadA: begin
        mem_req_valid = 1'b1;
        mem_req_addr = a_base + {23'b0, row, a_word, 2'b00};
      end
      ReadD, StoreD: begin
        mem_req_valid = 1'b1;
        mem_req_write = state == StoreD;
        mem_req_addr = d_base + {22'b0, row, col, 2'b00};
        mem_req_wdata = accum_row[col];
      end
      default: ;
    endcase
  end

  always_ff @(posedge clk) begin
    if (!rst_n) begin
      state <= Idle;
    end else begin
      case (state)
        Idle: if (cmd_valid) begin
          a_base <= cmd_a_addr;
          b_base <= cmd_b_addr;
          d_base <= cmd_d_addr;
          accumulate <= cmd_accumulate;
          b_word <= '0;
          a_word <= '0;
          row <= '0;
          col <= '0;
          state <= ReadB;
        end
        ReadB: if (mem_req_ready) state <= WaitB;
        WaitB: if (mem_rsp_valid) begin
          b_tile[b_word[6:3]][b_word[2:0]] <= mem_rsp_rdata;
          b_word <= b_word + 7'd1;
          state <= (&b_word) ? ReadA : ReadB;
        end
        ReadA: if (mem_req_ready) state <= WaitA;
        WaitA: if (mem_rsp_valid) begin
          a_row[a_word] <= mem_rsp_rdata;
          a_word <= a_word + 3'd1;
          if (&a_word) state <= accumulate ? ReadD : IssueDot;
          else state <= ReadA;
        end
        ReadD: if (mem_req_ready) state <= WaitD;
        WaitD: if (mem_rsp_valid) begin
          accum_row[col] <= mem_rsp_rdata;
          col <= col + 4'd1;
          state <= (&col) ? IssueDot : ReadD;
        end
        IssueDot: if (dot_ready) state <= CollectDot;
        CollectDot: if (dot_valid) begin
          accum_row[col] <= dot_result;
          col <= col + 4'd1;
          state <= (&col) ? StoreD : IssueDot;
        end
        StoreD: if (mem_req_ready) begin
          col <= col + 4'd1;
          if (&col) begin
            row <= row + 4'd1;
            state <= (&row) ? Done : ReadA;
          end
        end
        Done: if (done_ready) state <= Idle;
        default: state <= Idle;
      endcase
    end
  end
endmodule
