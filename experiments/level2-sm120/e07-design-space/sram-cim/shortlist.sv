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
        IDLE, SCAN, CHECK_ROW, COUNT, WALK, FETCH, PACK, READ_ID, SEND_ID
    } state_t;
    state_t state;
    logic [11:0] k, size [0:7];
    logic [31:0] cutoff [0:7];
    logic [2:0] row, plane;
    logic [11:0] pos, dst, need, skip;
    logic [31:0] threshold, prefix_mask;
    logic [11:0] hist [0:15];
    logic [3:0] digit;
    logic chosen, flushing;

    assign start_ready = !rst && state == IDLE;
    assign in_ready = !rst && state == SCAN;
    assign end_ready = in_ready && !in_valid;
    assign out_valid = !rst && state == SEND_ID;

    // One port, synchronous reads. Hold the returned word while SEND_ID stalls.
    // Row stride is 2560 = 2048 + 512 in both modes.
    logic [50:0] response;
    wire [31:0] rank_q = response[50:19];
    wire [3:0] bucket = rank_q[{plane, 2'b00} +: 4];
    wire append = in_valid && in_ready &&
                  (size[in_row] < k || in_rank >= cutoff[in_row]);
    wire keep = (rank_q > threshold) || (rank_q == threshold && skip == 0);
    wire write_back = state == PACK && keep;
    wire read_word = (state == COUNT && pos < size[row]) || state == FETCH ||
                     (state == READ_ID && pos < size[row]);
    wire [2:0] bank_row = state == SCAN ? in_row : row;
    wire [11:0] index = state == SCAN ? size[in_row] : (state == PACK ? dst : pos);
    wire [14:0] addr = {1'b0,bank_row,11'b0} + {3'b0,bank_row,9'b0} + {3'b0,index};
    assign out_id = pos < size[row] ? {13'b0,response[18:0]} : 32'hffff_ffff;

    record_ram store (
        .clk(clk), .addr(addr), .response(response),
        .read_en(!rst && read_word), .write_en(!rst && (append || write_back)),
        .data(append ? {in_rank,in_id} : response)
    );

    // Walk from the largest digit down. Shifting all sixteen times clears
    // the hist for the next pass and keeps a fixed bin on the need path.
    always_ff @(posedge clk) begin
        if (rst) begin
            for (int i = 0; i < 16; i++) hist[i] <= 12'd0;
        end else if (state == WALK) begin
            hist[0] <= 12'd0;
            for (int i = 1; i < 16; i++) hist[i] <= hist[i-1];
        end else if (state == COUNT && pos != 0 && (rank_q & prefix_mask) == threshold) begin
            for (int i = 0; i < 16; i++)
                if (bucket == i[3:0]) hist[i] <= hist[i] + 12'd1;
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            state <= IDLE;
        end else begin
            // A full append or a final row check sets up pass zero directly.
            if (state == SCAN || state == CHECK_ROW) begin
                pos <= 12'd0;
                dst <= 12'd0;
                plane <= 3'd7;
                prefix_mask <= 32'd0;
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
                            state <= COUNT;
                        end
                    end else if (end_valid && end_ready) begin
                        row <= 3'd0;
                        flushing <= 1'b1;
                        state <= CHECK_ROW;
                    end
                end
                CHECK_ROW: begin
                    if (size[row] > k) state <= COUNT;
                    else begin
                        row <= row + 3'd1;
                        if (row == 3'd7) state <= READ_ID;
                    end
                end
                // Issue N reads and drain the last return on edge N+1.
                COUNT: begin
                    if (pos == size[row]) begin
                        pos <= 12'd0;
                        digit <= 4'd15;
                        chosen <= 1'b0;
                        state <= WALK;
                    end else pos <= pos + 12'd1;
                end
                WALK: begin
                    if (!chosen) begin
                        if (hist[15] >= need) begin
                            threshold[{plane, 2'b00} +: 4] <= digit;
                            skip <= hist[15] - need;
                            chosen <= 1'b1;
                        end else need <= need - hist[15];
                    end
                    if (digit == 0) begin
                        assert (chosen || hist[15] >= need);
                        prefix_mask <= {4'hf,prefix_mask[31:4]};
                        if (plane == 0) state <= FETCH;
                        else begin
                            plane <= plane - 3'd1;
                            state <= COUNT;
                        end
                    end else digit <= digit - 4'd1;
                end
                // Read before writing, even if source and destination coincide.
                FETCH: state <= PACK;
                PACK: begin
                    assert (dst <= pos);
                    if (rank_q == threshold && skip != 0) skip <= skip - 12'd1;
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
