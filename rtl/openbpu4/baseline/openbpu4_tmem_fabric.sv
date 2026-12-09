module openbpu4_tmem_fabric
  import openbpu4_pkg::*;
  import openbpu4_tensor_pkg::*;
#(parameter bit ENABLE_TEST_STALLS = 0) (
  input logic clk,
  input logic rst_n,
  input logic cta_clear,
  input logic mma_valid_set_en,
  input logic [1:0] mma_valid_d_rg,
  input logic [8:0] mma_valid_d_col,
  input logic [1:0] mma_valid_n_code,
  output logic [3:0][511:0] valid_map_o,
  output logic [15:0] same_word_defer_o,
  output logic drained_o,
  input logic win_st16_valid_set_en,
  input logic [1:0] win_st16_rg,
  input logic [8:0] win_st16_base,
  input logic [15:0] tc_d_wr_req_valid,
  output logic [15:0] tc_d_wr_req_ready,
  input tc_d_wr_req_t [15:0] tc_d_wr_req,
  output logic [15:0] tc_d_wr_ack_valid,
  input logic [15:0] tc_d_wr_ack_ready,
  output tc_d_wr_ack_t [15:0] tc_d_wr_ack,
  input logic [15:0] tc_c_rd_req_valid,
  output logic [15:0] tc_c_rd_req_ready,
  input tc_c_rd_req_t [15:0] tc_c_rd_req,
  output logic [15:0] tc_c_rd_rsp_valid,
  input logic [15:0] tc_c_rd_rsp_ready,
  output tc_c_rd_rsp_t [15:0] tc_c_rd_rsp,
  input logic [15:0] tc_scale_rd_req_valid,
  output logic [15:0] tc_scale_rd_req_ready,
  input tc_scale_rd_req_t [15:0] tc_scale_rd_req,
  output logic [15:0] tc_scale_rd_rsp_valid,
  input logic [15:0] tc_scale_rd_rsp_ready,
  output tc_scale_rd_rsp_t [15:0] tc_scale_rd_rsp,
  input logic [15:0] tc_a_rd_req_valid,
  output logic [15:0] tc_a_rd_req_ready,
  input tc_a_rd_req_t [15:0] tc_a_rd_req,
  output logic [15:0] tc_a_rd_rsp_valid,
  input logic [15:0] tc_a_rd_rsp_ready,
  output tc_a_rd_rsp_t [15:0] tc_a_rd_rsp,
  input logic [15:0] win_rd_req_valid,
  output logic [15:0] win_rd_req_ready,
  input win_rd_req_t [15:0] win_rd_req,
  output logic [15:0] win_rd_rsp_valid,
  input logic [15:0] win_rd_rsp_ready,
  output win_rd_rsp_t [15:0] win_rd_rsp,
  input logic [15:0] win_wr_req_valid,
  output logic [15:0] win_wr_req_ready,
  input win_wr_req_t [15:0] win_wr_req,
  output logic [15:0] win_wr_ack_valid,
  input logic [15:0] win_wr_ack_ready,
  output win_wr_ack_t [15:0] win_wr_ack
);
  logic [3:0][511:0] mma_set, st_set;
  always_comb begin
    mma_set = '0;
    st_set = '0;
    if (mma_valid_set_en) begin
      case (mma_valid_n_code)
        2'd0: mma_set[mma_valid_d_rg][mma_valid_d_col+:8] = '1;
        2'd1: mma_set[mma_valid_d_rg][mma_valid_d_col+:16] = '1;
        2'd2: mma_set[mma_valid_d_rg][mma_valid_d_col+:32] = '1;
        default: ;
      endcase
    end
    if (win_st16_valid_set_en) st_set[win_st16_rg][win_st16_base+:16] = '1;
  end
  always_ff @(posedge clk) begin
    if (!rst_n || cta_clear) valid_map_o <= '0;
    else valid_map_o <= valid_map_o | mma_set | st_set;
  end

  logic [15:0] rd_en_q, wr_en_q, bank_busy;
  logic [15:0][7:0] rd_addr_q, wr_addr_q;
  logic [15:0][127:0] wr_data_q, rd_data;
  logic [15:0][15:0] wr_mask_q;
  blackwell_banked_sram #(.BANKS(16), .DEPTH(256), .WORD_W(128)) mem (
    .clk, .read_enable(rd_en_q), .write_enable(wr_en_q),
    .read_addr(rd_addr_q), .write_addr(wr_addr_q), .read_q(rd_data),
    .write_data(wr_data_q), .write_byte_mask(wr_mask_q)
  );
  assign drained_o = !(|bank_busy);

  // A bank owns one ordered return stream in each direction. Put the client
  // selector in the tag so a stalled return cannot be overtaken by another client.
  for (genvar b = 0; b < 16; b++) begin : g_bank
    logic wr_can, wr_grant, rd_can, rd_grant;
    tc_d_wr_req_t wr;
    logic [2:0] ack_v_q;
    logic [2:0][8:0] ack_q;
    logic ack_valid, ack_ready, ack_busy;
    logic [8:0] ack;
    assign tc_d_wr_req_ready[b] = wr_can;
    assign win_wr_req_ready[b] = wr_can && !tc_d_wr_req_valid[b];
    assign wr_grant = wr_can && (tc_d_wr_req_valid[b] || win_wr_req_valid[b]);
    assign wr = tc_d_wr_req_valid[b] ? tc_d_wr_req[b] :
        {win_wr_req[b].addr, win_wr_req[b].cell_en, win_wr_req[b].data, 2'b00, win_wr_req[b].tag};

    logic [3:0][7:0] addr;
    logic [3:0][8:0] rtag;
    logic [3:0] request, same_word, grant;
    logic [1:0] sel;
    logic [10:0] rd_tag_q, out_tag_q;
    logic out_v_q, rsp_valid, rsp_ready, rsp_busy;
    logic [1:0] client;
    logic [8:0] tag;
    logic [127:0] data;
    assign addr = {win_rd_req[b].addr, tc_a_rd_req[b].addr, tc_scale_rd_req[b].addr,
                   tc_c_rd_req[b].addr};
    assign rtag = {3'b000, win_rd_req[b].tag, 2'b00, tc_a_rd_req[b].tag,
                   tc_scale_rd_req[b].tag, 3'b000, tc_c_rd_req[b].tag};
    assign request = {win_rd_req_valid[b], tc_a_rd_req_valid[b],
                      tc_scale_rd_req_valid[b], tc_c_rd_req_valid[b]};
    always_comb begin
      grant = '0;
      sel = '0;
      for (int i = 0; i < 4; i++) begin
        same_word[i] = wr_grant && addr[i] == wr.addr;
        if (rd_can && request[i] && !same_word[i] && !(|grant)) begin
          grant[i] = 1'b1;
          sel = i[1:0];
        end
      end
    end
    assign same_word_defer_o[b] = |(same_word & request);
    assign rd_grant = |grant;
    assign {win_rd_req_ready[b], tc_a_rd_req_ready[b],
            tc_scale_rd_req_ready[b], tc_c_rd_req_ready[b]} = grant;

    always_ff @(posedge clk) begin
      if (!rst_n || cta_clear) begin
        rd_en_q[b] <= 1'b0;
        wr_en_q[b] <= 1'b0;
        out_v_q <= 1'b0;
        ack_v_q <= '0;
      end else begin
        wr_en_q[b] <= wr_grant;
        rd_en_q[b] <= rd_grant;
        out_v_q <= rd_en_q[b];
        ack_v_q <= {ack_v_q[1:0], wr_grant};
      end
      if (wr_grant) begin
        wr_addr_q[b] <= wr.addr;
        wr_data_q[b] <= wr.data;
        for (int c = 0; c < 4; c++) wr_mask_q[b][4*c+:4] <= {4{wr.cell_en[c]}};
      end
      if (rd_grant) begin
        rd_addr_q[b] <= addr[sel];
        rd_tag_q <= {sel, rtag[sel]};
      end
      out_tag_q <= rd_tag_q;
      ack_q <= {ack_q[1:0], !tc_d_wr_req_valid[b], wr.tag};
    end

    if (ENABLE_TEST_STALLS) begin : g_elastic
      openbpu4_tmem_return #(.WIDTH(139), .DEPTH(3)) reads (
        .clk, .rst_n(rst_n && !cta_clear), .reserve(rd_grant), .available(rd_can),
        .in_valid(out_v_q), .in_data({out_tag_q, rd_data[b]}),
        .out_valid(rsp_valid), .out_ready(rsp_ready), .out_data({client, tag, data}),
        .busy(rsp_busy)
      );
      openbpu4_tmem_return #(.WIDTH(9), .DEPTH(16), .REUSE(1'b1)) writes (
        .clk, .rst_n(rst_n && !cta_clear), .reserve(wr_grant), .available(wr_can),
        .in_valid(ack_v_q[2]), .in_data(ack_q[2]),
        .out_valid(ack_valid), .out_ready(ack_ready), .out_data(ack), .busy(ack_busy)
      );
    end else begin : g_fixed
      assign wr_can = 1'b1;
      assign rd_can = 1'b1;
      assign {client, tag, data} = {out_tag_q, rd_data[b]};
      assign rsp_valid = out_v_q;
      assign ack_valid = ack_v_q[2];
      assign ack = ack_q[2];
      assign rsp_busy = 1'b0;
      assign ack_busy = 1'b0;
    end
    assign bank_busy[b] = rd_en_q[b] || out_v_q || (|ack_v_q) || rsp_busy || ack_busy;
    assign tc_d_wr_ack_valid[b] = ack_valid && !ack[8];
    assign win_wr_ack_valid[b] = ack_valid && ack[8];
    assign tc_d_wr_ack[b] = ack[7:0];
    assign win_wr_ack[b] = ack[5:0];
    assign ack_ready = ack[8] ? win_wr_ack_ready[b] : tc_d_wr_ack_ready[b];

    assign tc_c_rd_rsp_valid[b] = rsp_valid && client == 2'd0;
    assign tc_scale_rd_rsp_valid[b] = rsp_valid && client == 2'd1;
    assign tc_a_rd_rsp_valid[b] = rsp_valid && client == 2'd2;
    assign win_rd_rsp_valid[b] = rsp_valid && client == 2'd3;
    assign tc_c_rd_rsp[b] = {data, tag[5:0]};
    assign tc_scale_rd_rsp[b] = {data, tag};
    assign tc_a_rd_rsp[b] = {data, tag[6:0]};
    assign win_rd_rsp[b] = {data, tag[5:0]};
    always_comb begin
      case (client)
        2'd0: rsp_ready = tc_c_rd_rsp_ready[b];
        2'd1: rsp_ready = tc_scale_rd_rsp_ready[b];
        2'd2: rsp_ready = tc_a_rd_rsp_ready[b];
        default: rsp_ready = win_rd_rsp_ready[b];
      endcase
    end
`ifndef SYNTHESIS
    always_ff @(posedge clk) if (rst_n && !cta_clear) begin
      assert ($onehot0(grant) && !(rd_grant && wr_grant && addr[sel] == wr.addr));
      assert (!(tc_d_wr_req_valid[b] && tc_d_wr_req_ready[b] &&
                win_wr_req_valid[b] && win_wr_req_ready[b]));
      if (!ENABLE_TEST_STALLS) begin
        assert (!rsp_valid || rsp_ready);
        assert (!ack_valid || ack_ready);
      end
    end
`endif
  end
`ifndef SYNTHESIS
  always_ff @(posedge clk) if (rst_n) begin
    if (cta_clear) assert (drained_o);
    if (mma_valid_set_en)
      assert (mma_valid_n_code <= 2'd2 &&
              {1'b0, mma_valid_d_col} + (10'd8 << mma_valid_n_code) <= 10'd512);
    if (win_st16_valid_set_en) assert (win_st16_base <= 9'd496);
  end
`endif
endmodule

// The grant reserves room for a future arrival, including cycles in the SRAM
// pipeline. Bypass an empty queue only when the sink takes the arriving item.
module openbpu4_tmem_return #(
  parameter int unsigned WIDTH = 9,
  parameter int unsigned DEPTH = 16,
  parameter bit REUSE = 0
) (
  input logic clk, rst_n, reserve,
  output logic available,
  input logic in_valid,
  input logic [WIDTH-1:0] in_data,
  output logic out_valid,
  input logic out_ready,
  output logic [WIDTH-1:0] out_data,
  output logic busy
);
  localparam int W = $clog2(DEPTH+1);
  logic [W-1:0] count_q;
  logic queued, space;
  logic [WIDTH-1:0] head;
  assign busy = count_q != '0;
  assign available = count_q < W'(DEPTH) || (REUSE && out_valid && out_ready);
  assign out_valid = queued || in_valid;
  assign out_data = queued ? head : in_data;
  blackwell_fifo #(.DEPTH(DEPTH), .WIDTH(WIDTH)) fifo (
    .clk, .rst_n, .in_valid(in_valid && (queued || !out_ready)), .in_ready(space),
    .in_payload(in_data), .out_valid(queued), .out_ready, .out_payload(head), .occupancy()
  );
  always_ff @(posedge clk) begin
    if (!rst_n) count_q <= '0;
    else count_q <= count_q + W'(reserve) - W'(out_valid && out_ready);
  end
`ifndef SYNTHESIS
  always_ff @(posedge clk) if (rst_n) assert (!in_valid || space);
`endif
endmodule
