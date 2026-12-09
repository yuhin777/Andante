// Check every active span before either memory port sees the request.
module openbpu4_lsu_decode import openbpu4_pkg::*; (
  input logic [31:0] instr_i,
  input logic [7:0] mask_i,
  input logic [7:0][63:0] base_i, data_i,
  input logic [63:0] ddr_bytes_i,
  output lsu_gmem_req_t mem_o,
  output logic global_o,
  output logic [3:0] error_o,
  output logic [63:0] bad_addr_o
);
  wire atomic = instr_i[6:0] == 7'h2f;
  wire store = instr_i[5];
  wire [1:0] size = instr_i[13:12];
  wire [11:0] imm = store ? {instr_i[31:25], instr_i[11:7]} : instr_i[31:20];
  wire [63:0] offset = atomic ? 64'b0 : {{52{imm[11]}}, imm};
  always_comb begin
    logic seen;
    logic [63:0] addr;
    logic [64:0] limit;
    logic in_smem, in_ddr, unaligned;
    mem_o.is_write = store;
    mem_o.lane_mask = mask_i;
    mem_o.wdata = data_i;
    error_o = '0;
    bad_addr_o = '0;
    seen = 1'b0;
    global_o = 1'b0;
    for (int i = 0; i < 8; ++i) begin
      addr = base_i[i] + offset;
      limit = {1'b0, addr} + (65'd1 << size);
      in_smem = addr >= SmemBase && limit <= {1'b0, SmemBase} + 65'h10000;
      in_ddr = addr >= DdrBase && limit <= {1'b0, DdrBase} + {1'b0, ddr_bytes_i};
      unaligned = |(addr[2:0] & ((3'b1 << size) - 1'b1));
      mem_o.addr[i] = addr;
      mem_o.size[i] = size;
      if (mask_i[i] && error_o == 0) begin
        if ((!in_smem && !in_ddr) || (seen && in_ddr != global_o) || unaligned) begin
          error_o = (addr < SmemBase || (addr >= SmemBase + 64'h10000 && addr < DdrBase))
                    ? 4'd3 : 4'd2;
          bad_addr_o = addr;
        end
        global_o = in_ddr;
        seen = 1'b1;
      end
    end
  end
endmodule
