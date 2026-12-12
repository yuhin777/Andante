// Ordinary SRAM control. Return all 32 records for a shared external comparator.
module rank_bank (
    input  logic         clk,
    input  logic         read_row,
    input  logic         program_row,
    input  logic [4:0]   addr,
    input  logic [31:0]  live,
    input  logic [127:0] digits,
    output logic [159:0] records
);
    logic [159:0] rows [0:23];
    always_ff @(posedge clk) begin
        assert (!(read_row && program_row));
        if (read_row || program_row) assert (addr < 5'd24);
        if (read_row) records <= rows[addr];
        if (program_row) begin
            for (int i = 0; i < 32; i++)
                rows[addr][5*i +: 5] <= {live[i], digits[4*i +: 4]};
        end
    end
endmodule
