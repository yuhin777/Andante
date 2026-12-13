// Behavioral digital SRAM-CIM slice. Preserve the two signed 16-term partials
// for native alignment, with lanes 0..15 in sum_lo and 16..31 in sum_hi.
// One enabled edge programs a row or computes with it. The next enabled edge
// can consume the registered result and access the same row again.
module q_slice (
    input  logic               clk, rst, step,
    input  logic               program_row, compute,
    input  logic [4:0]         addr,
    input  logic [127:0]       q_in, key,
    output logic               valid, any_product,
    output logic signed [12:0] sum_lo, sum_hi
);
    logic [127:0] rows [0:31];

    // Twice the magnitude of each E2M1 code. Decode the broadcast key once.
    function automatic logic [3:0] magnitude(input logic [2:0] code);
        case (code)
            3'd0: magnitude = 4'd0;
            3'd1: magnitude = 4'd1;
            3'd2: magnitude = 4'd2;
            3'd3: magnitude = 4'd3;
            3'd4: magnitude = 4'd4;
            3'd5: magnitude = 4'd6;
            3'd6: magnitude = 4'd8;
            3'd7: magnitude = 4'd12;
        endcase
    endfunction

    // The resident fraction and implicit leading bit gate two partial products
    // locally. The exponent chooses a fixed shift. Both signs of zero give zero.
    function automatic logic signed [8:0] product(input logic [3:0] q, k);
        logic [3:0] km, fraction, leading;
        logic [5:0] partial;
        logic [7:0] mag;
        km = magnitude(k[2:0]);
        fraction = km & {4{q[0]}};
        leading = km & {4{|q[2:1]}};
        partial = {2'b00, fraction} + {1'b0, leading, 1'b0};
        case (q[2:1])
            2'd2: mag = {1'b0, partial, 1'b0};
            2'd3: mag = {partial, 2'b00};
            default: mag = {2'b00, partial};
        endcase
        product = (q[3] ^ k[3]) ? -$signed({1'b0, mag}) : $signed({1'b0, mag});
    endfunction

    // Each product fits in nine signed bits. Each partial ranges from -2304 to 2304.
    // A cancelled block still participates in scale alignment.
    logic [31:0] active_terms;
    logic signed [8:0] term [0:31];
    logic signed [12:0] pair_sum [0:15], quad_sum [0:7], oct_sum [0:3];
    always_comb begin
        for (int i = 0; i < 32; i++) begin
            term[i] = product(rows[addr][4*i +: 4], key[4*i +: 4]);
            active_terms[i] = |term[i];
        end
        for (int i = 0; i < 16; i++)
            pair_sum[i] = $signed({{4{term[2*i][8]}}, term[2*i]})
                        + $signed({{4{term[2*i+1][8]}}, term[2*i+1]});
        for (int i = 0; i < 8; i++) quad_sum[i] = pair_sum[2*i] + pair_sum[2*i+1];
        for (int i = 0; i < 4; i++) oct_sum[i] = quad_sum[2*i] + quad_sum[2*i+1];
    end

    // Reset discards the response and inhibits writes. The owner must program
    // every live row before use. A frozen slice accepts neither operation.
    always_ff @(posedge clk) begin
        if (rst) begin
            valid <= 1'b0;
            any_product <= 1'b0;
            sum_lo <= 13'sd0;
            sum_hi <= 13'sd0;
        end else if (step) begin
            assert (!(program_row && compute));
            if (program_row) rows[addr] <= q_in;
            valid <= compute;
            if (compute) begin
                any_product <= |active_terms;
                sum_lo <= oct_sum[0] + oct_sum[1];
                sum_hi <= oct_sum[2] + oct_sum[3];
            end
        end
    end
endmodule
