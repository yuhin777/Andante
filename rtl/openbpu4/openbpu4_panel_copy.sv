// Copy one 3072-byte panel from 48 ordered 64-byte bursts to 24 scratchpad lines.
`default_nettype none

module openbpu4_panel_copy (
  input  logic          clk,
  input  logic          rst_n,
  input  logic          cta_clear,
  input  logic          start,
  input  logic [31:0]   global_base,
  input  logic [8:0]    local_base_line,
  output logic          busy,
  output logic [8:0]    first_line,
  output logic          line_write,
  output logic [8:0]    line_address,
  output logic [1023:0] line_data,
  output logic          done,
  output logic          dma_req_valid,
  input  logic          dma_req_ready,
  output logic [31:0]   dma_req_addr,
  input  logic          dma_rsp_valid,
  output logic          dma_rsp_ready,
  input  logic [63:0]   dma_rsp_data,
  input  logic          dma_rsp_last
);
  typedef enum logic [1:0] {IDLE, REQUEST, RECEIVE} state_e;
  state_e state_q;
  logic [4:0] line_q;
  logic [3:0] word_q;
  logic [14:0][63:0] words_q;
  logic rsp_fire;

  assign busy = state_q != IDLE;
  assign dma_req_valid = state_q == REQUEST;
  assign dma_rsp_ready = state_q == RECEIVE;
  assign rsp_fire = dma_rsp_valid && dma_rsp_ready;
  assign line_write = rsp_fire && dma_rsp_last && (word_q == 4'd15);
  assign line_address = first_line + 9'(line_q);
  assign line_data = {dma_rsp_data, words_q};
  assign done = line_write && (line_q == 5'd23);

  always_ff @(posedge clk) begin
    if (!rst_n || cta_clear) begin
      state_q <= IDLE;
      dma_req_addr <= '0;
      first_line <= '0;
      line_q <= '0;
      word_q <= '0;
    end else begin
      case (state_q)
        IDLE: if (start) begin
          dma_req_addr <= global_base;
          first_line <= local_base_line;
          line_q <= '0;
          word_q <= '0;
          state_q <= REQUEST;
        end
        REQUEST: if (dma_req_ready) state_q <= RECEIVE;
        RECEIVE: if (rsp_fire) begin
          word_q <= word_q + 4'd1;
          if (line_write) line_q <= line_q + 5'd1;
          if (done) state_q <= IDLE;
          else if (dma_rsp_last) begin
            dma_req_addr <= dma_req_addr + 32'd64;
            state_q <= REQUEST;
          end
        end
        default: state_q <= IDLE;
      endcase
    end
  end

  always_ff @(posedge clk) begin
    if (rsp_fire && word_q != 4'd15) words_q[word_q] <= dma_rsp_data;
  end

`ifndef SYNTHESIS
  assert property (@(posedge clk) disable iff (!rst_n)
                   rsp_fire |-> (dma_rsp_last == (word_q[2:0] == 3'd7)));
  assert property (@(posedge clk) disable iff (!rst_n)
                   dma_req_valid && !dma_req_ready |=> dma_req_valid && $stable(dma_req_addr));
`endif
endmodule

`default_nettype wire
