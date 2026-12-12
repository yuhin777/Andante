// One selected SRAM-BCAM row returns 32 independent 5-bit matches.
// Behavioral interface model. Replace with characterized black boxes for PPA.
// Responses are registered and held until the next match.
module match_bank (
    input  logic         clk,
    input  logic         search,
    input  logic         program_row,
    input  logic [6:0]   addr,
    input  logic [3:0]   key,
    input  logic [31:0]  live,
    input  logic [127:0] digits,
    output logic [31:0]  hit
);
    logic [4:0] cells [0:103][0:31];
    always_ff @(posedge clk) begin
        if (program_row || search) assert (addr < 7'd104);
        assert (!(search && program_row));
        for (int i = 0; i < 32; i++) begin
            if (program_row) cells[addr][i] <= {live[i], digits[4*i +: 4]};
            if (search) hit[i] <= cells[addr][i] == {1'b1, key};
        end
    end
endmodule
