// One 1RW bank stores {rank, ID}. The selector supplies the split index
// and old branch masks aligned with the synchronous read response.
module openbpu4_cim_topk_bank (
  input  logic clk, read_i, write_i,
  input  logic [9:0] addr_i,
  input  logic [50:0] data_i,
  output logic [50:0] data_o,
  input  logic [11:0] index_i, count_i,
  input  logic [4:0] bit_i,
  input  logic branch_i,
  input  logic [1:0] masks_i,
  output logic high_o, low_o
);
  (* ram_style = "block" *) logic [50:0] records [640];
  always_ff @(posedge clk) begin
    if (write_i) records[addr_i] <= data_i;
    else if (read_i) data_o <= records[addr_i];
  end

  wire active = bit_i == 5'd31 ? index_i < count_i : masks_i[branch_i];
  wire [31:0] rank = data_o[50:19];
  assign high_o = active && rank[bit_i];
  assign low_o = active && !rank[bit_i];
endmodule
