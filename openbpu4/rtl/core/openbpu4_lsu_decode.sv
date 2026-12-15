// Check every active span before either memory port sees the request.
module openbpu4_lsu_decode import openbpu4_pkg::*; #(
  parameter bit ROUTE_ONLY = 1'b0
) (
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
  wire [2:0] align_mask = (3'd1 << size) - 3'd1;

  // Last legal start = DdrBase + ddr_bytes_i - access width. DdrBase
  // is 4 GiB, so a borrow from the low word cancels the high increment.
  // Keep the carry above bit 63 for apertures reaching past address space.
  wire [32:0] last_lo = {1'b0, ddr_bytes_i[31:0]} - (33'd1 << size);
  wire [32:0] end_hi = {1'b0, ddr_bytes_i[63:32]} + {1'b0, DdrBase[63:32]};
  wire [32:0] last_hi = last_lo[32] ? {1'b0, ddr_bytes_i[63:32]} : end_hi;

  logic [7:0] smem_tag, ddr_tag, in_ddr, mmio, unaligned, fault, first_bad;
  always_comb begin
    mem_o.is_write = store;
    mem_o.lane_mask = mask_i;
    mem_o.wdata = data_i;
    for (int i = 0; i < 8; ++i) begin
      logic [63:0] addr;
      addr = base_i[i] + offset;
      mem_o.addr[i] = addr;
      mem_o.size[i] = size;
      // An aligned 1/2/4/8-byte access starting in the 64 KiB SMEM
      // aperture always fits. A straddling access already fails alignment.
      smem_tag[i] = addr[63:16] == SmemBase[63:16];
      ddr_tag[i] = addr >= DdrBase;
      mmio[i] = !smem_tag[i] && !ddr_tag[i];
      unaligned[i] = |(addr[2:0] & align_mask);
      in_ddr[i] = ddr_tag[i] &&
                  ({1'b0, addr[63:32]} < last_hi ||
                   ({1'b0, addr[63:32]} == last_hi && addr[31:0] <= last_lo[31:0]));
    end
  end

  // Only lanes before the first fault need to agree on the aperture.
  // Compare tags in parallel, independently of the DDR span check.
  for (genvar i = 0; i < 8; ++i) begin : gen_fault
    localparam logic [7:0] Earlier = (8'd1 << i) - 8'd1;
    wire mixed = ddr_tag[i] ? |(mask_i & Earlier & smem_tag) :
                              |(mask_i & Earlier & ddr_tag);
    assign fault[i] = mask_i[i] && (unaligned[i] || mixed || (!smem_tag[i] && !in_ddr[i]));
    assign first_bad[i] = fault[i] && !(|(fault & Earlier));
  end

  // Admission requires every active lane to fit the same aperture.
  // An empty mask satisfies both reductions and cannot fault.
  wire all_smem = &(~mask_i | smem_tag);
  wire all_ddr = &(~mask_i | in_ddr);
  wire any_fault = (|(mask_i & unaligned)) || !(all_smem || all_ddr);

  // ROUTE_ONLY consumers use global_o only on legal requests. This
  // keeps lane ordering and DDR span checks off the aperture select.
  // Generic consumers also see the first failing lane's in-range bit.
  assign global_o = ROUTE_ONLY ? (|(mask_i & ddr_tag)) :
                                 (|(in_ddr & ((|fault) ? first_bad : mask_i)));
  assign error_o = {2'b00, any_fault, |(mmio & first_bad)};
  always_comb begin
    bad_addr_o = '0;
    for (int i = 0; i < 8; ++i)
      bad_addr_o |= mem_o.addr[i] & {64{first_bad[i]}};
  end
endmodule
