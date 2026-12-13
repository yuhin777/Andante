// Stream eligible candidates in increasing ID order within each row.
// Start latches the budget. End follows the last input and flushes all rows.
// Eight rows of k IDs are emitted in row order, padded with signed -1.
module shortlist (
    input  logic clk, rst,
    input  logic start_valid, large_k,
    output logic start_ready,
    input  logic in_valid,
    output logic in_ready,
    input  logic [2:0] in_row,
    input  logic [31:0] in_rank,
    input  logic [18:0] in_id,
    input  logic end_valid,
    output logic end_ready,
    output logic out_valid,
    input  logic out_ready,
    output logic [31:0] out_id
);
    typedef enum logic [3:0] {
        IDLE, SCAN, CHECK_ROW, COUNT, DRAIN, CHOOSE, FETCH, PACK, READ_ID, SEND_ID
    } state_t;
    state_t state;
    logic [11:0] k, size [0:7];
    logic [31:0] cutoff [0:7];
    logic [2:0] row;
    logic [4:0] rank_bit;
    logic [11:0] pos, dst, need, skip;
    logic [31:0] threshold;
    logic [11:0] ones;
    logic flushing;

    assign start_ready = !rst && state == IDLE;
    assign in_ready = !rst && state == SCAN;
    assign end_ready = in_ready && !in_valid;
    assign out_valid = !rst && state == SEND_ID;

    // A split addresses 32 records with an aligned base. Other operations
    // select one lane. No candidate rank leaves this memory during a merge.
    logic [5:0] group_ones;
    logic [18:0] id;
    logic higher, equal;
    wire append = in_valid && in_ready &&
                  (size[in_row] < k || in_rank >= cutoff[in_row]);
    wire keep = higher || (equal && skip == 0);
    wire split = state == COUNT && pos < size[row];
    wire [4:0] tail = (pos[11:5] == size[row][11:5]) ? size[row][4:0] : 5'd0;
    wire [2:0] bank_row = state == SCAN ? in_row : row;
    wire [11:0] index = state == SCAN ? size[in_row] : (state == PACK ? dst : pos);
    wire [14:0] addr = {1'b0,bank_row,11'b0} + {3'b0,bank_row,9'b0} + {3'b0,index};
    assign out_id = pos < size[row] ? {13'b0,id} : 32'hffff_ffff;

    record_cim store (
        .clk(clk), .rst(rst), .addr(addr), .data({in_rank,in_id}),
        .append(append), .split(split), .group_idx(pos[11:5]),
        .tail(tail), .rank_bit(rank_bit), .threshold(threshold),
        .ones(group_ones), .fetch(state == FETCH), .higher(higher), .equal(equal),
        .compare_en(state == PACK), .copy_en(state == PACK && keep),
        .send_id(out_valid && pos < size[row]),
        .export_id(state == READ_ID && pos < size[row]), .id(id)
    );

    always_ff @(posedge clk) begin
        if (rst) begin
            state <= IDLE;
        end else begin
            // A full append or a final row check sets up pass zero directly.
            if (state == SCAN || state == CHECK_ROW) begin
                pos <= 12'd0;
                dst <= 12'd0;
                rank_bit <= 5'd31;
                ones <= 12'd0;
                threshold <= 32'd0;
                need <= k;
            end
            case (state)
                IDLE: if (start_valid) begin
                    k <= large_k ? 12'd2048 : 12'd512;
                    for (int r = 0; r < 8; r++) begin
                        size[r] <= 12'd0;
                        cutoff[r] <= 32'hffff_ffff;
                    end
                    flushing <= 1'b0;
                    state <= SCAN;
                end
                SCAN: begin
                    if (append) begin
                        // The minimum of the first k is a safe lower bound.
                        if (size[in_row] < k && in_rank < cutoff[in_row])
                            cutoff[in_row] <= in_rank;
                        size[in_row] <= size[in_row] + 12'd1;
                        if (size[in_row] == k + 12'd511) begin
                            row <= in_row;
                            skip <= 12'd512;
                            state <= COUNT;
                        end
                    end else if (end_valid && end_ready) begin
                        row <= 3'd0;
                        flushing <= 1'b1;
                        state <= CHECK_ROW;
                    end
                end
                CHECK_ROW: begin
                    if (size[row] > k) begin
                        skip <= size[row] - k;
                        state <= COUNT;
                    end else begin
                        row <= row + 3'd1;
                        if (row == 3'd7) state <= READ_ID;
                    end
                end
                // The first count returns two edges after the first issue.
                // Stay in COUNT for one empty issue, then drain the last count.
                COUNT: begin
                    if (pos >= 12'd64) ones <= ones + {6'd0,group_ones};
                    if (split) pos <= pos + 12'd32;
                    else state <= DRAIN;
                end
                DRAIN: begin
                    ones <= ones + {6'd0,group_ones};
                    state <= CHOOSE;
                end
                CHOOSE: begin
                    // skip = number of live candidates minus need. Choosing
                    // zero removes exactly 'ones' from both operands.
                    assert (need != 0 && ones <= need + skip);
                    threshold <= {threshold[30:0],ones >= need};
                    if (ones >= need) skip <= ones - need;
                    else need <= need - ones;
                    ones <= 12'd0;
                    pos <= 12'd0;
                    if (rank_bit == 0) state <= FETCH;
                    else begin
                        rank_bit <= rank_bit - 5'd1;
                        state <= COUNT;
                    end
                end
                // Read before writing, even if source and destination coincide.
                FETCH: state <= PACK;
                PACK: begin
                    assert (dst <= pos);
                    if (equal && skip != 0) skip <= skip - 12'd1;
                    if (keep) dst <= dst + 12'd1;
                    if (pos + 12'd1 == size[row]) begin
                        assert (dst + {11'b0,keep} == k);
                        size[row] <= k;
                        cutoff[row] <= threshold;
                        pos <= 12'd0;
                        if (flushing) begin
                            row <= row + 3'd1;
                            state <= row == 3'd7 ? READ_ID : CHECK_ROW;
                        end else state <= SCAN;
                    end else begin
                        pos <= pos + 12'd1;
                        state <= FETCH;
                    end
                end
                READ_ID: state <= SEND_ID;
                SEND_ID: if (out_ready) begin
                    if (pos + 12'd1 == k) begin
                        pos <= 12'd0;
                        row <= row + 3'd1;
                        state <= row == 3'd7 ? IDLE : READ_ID;
                    end else begin
                        pos <= pos + 12'd1;
                        state <= READ_ID;
                    end
                end
                default: state <= IDLE;
            endcase
        end
    end
endmodule
