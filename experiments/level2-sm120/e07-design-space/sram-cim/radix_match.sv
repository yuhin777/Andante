// Exact threshold for 512 or 2048 old winners and 1..1280 new ranks.
// Active edges advance only on step. A digit read always returns on the
// next physical edge. Consume done on step, optionally starting a new merge.
module radix_match #(
    parameter bit USE_CAM = 1'b1
) (
    input  logic clk, rst, start, step, large_k,
    input  logic [10:0] run_count,
    output logic busy, done,
    output logic [31:0] threshold,
    output logic [11:0] skip,
    output logic rd, cam_search, cam_write,
    output logic [2:0] plane,
    output logic [6:0] line_index,
    input  logic [127:0] digits
);
    logic [7:0] pos, span;
    logic [4:0] tail;
    logic [3:0] digit;
    logic [11:0] need;
    logic chosen;
    logic [11:0] counts [0:15];
    logic [103:0] alive;
    logic issue, walk, advance;
    logic [6:0] j1, j2, j3, j4;
    logic [31:0] mask1, mask2, mask3, mask4, returned, match_result;
    logic valid1, valid2, valid3, valid4, valid5, held;
    logic classify, valid_hot, valid_q4, valid_q16;
    logic [127:0] data4, saved;
    logic [15:0] beat_mask;
    logic [63:0] beat_data;
    logic [15:0] hot [0:15];
    logic [2:0] q4 [0:15][0:3];
    logic [4:0] q16 [0:15];

    assign advance = busy && step && !rst;
    assign issue = advance && !pos[0] && (pos < span);
    assign cam_search = issue && (plane != 0) && alive[pos[7:1]];
    assign cam_write = advance && valid5 && (plane != 7);
    // One port searches on even active edges and writes on odd ones.
    wire [6:0] addr = cam_write ? j4 : pos[7:1];
    if (USE_CAM) begin : cam
        match_bank bank (
            .clk(clk), .search(cam_search), .program_row(cam_write), .addr(addr),
            .key(threshold[3:0]), .live(mask4), .digits(data4), .hit(returned)
        );
    end else begin : sram
        logic [159:0] records;
        rank_bank bank (
            .clk(clk), .read_row(cam_search), .program_row(cam_write), .addr(addr),
            .live(mask4), .digits(data4), .records(records)
        );
        for (genvar lane = 0; lane < 32; lane++) begin : compare
            assign returned[lane] = records[5*lane +: 5] == {1'b1,threshold[3:0]};
        end
    end
    assign match_result = (plane == 0) ? mask1 : returned;
    assign rd = advance && valid2;
    assign line_index = j2;
    assign classify = valid4 || valid5;
    assign beat_mask = valid4 ? mask4[15:0] : mask4[31:16];
    assign beat_data = valid4 ? data4[63:0] : data4[127:64];

    // Capture a pending physical response once, even when the pipeline stops.
    always_ff @(posedge clk) begin
        if (rst || !busy || advance) held <= 1'b0;
        else if (valid3 && !held) begin
            held <= 1'b1;
            saved <= digits;
        end
    end

    always_ff @(posedge clk) begin
        if (rst || !busy) begin
            valid1 <= 1'b0;
            valid2 <= 1'b0;
            valid3 <= 1'b0;
            valid4 <= 1'b0;
            valid5 <= 1'b0;
            valid_hot <= 1'b0;
            valid_q4 <= 1'b0;
            valid_q16 <= 1'b0;
        end else if (advance) begin
            // +0 search. Pass zero reseeds all line flags, including the tail.
            j1 <= pos[7:1];
            valid1 <= issue && ((plane == 0) || cam_search);
            for (int i = 0; i < 32; i++)
                mask1[i] <= (pos != span - 8'd2) || (tail == 0) || (i[4:0] < tail);
            // +1 A miss kills the line even though its bank record is stale.
            if (valid1) alive[j1] <= |match_result;
            j2 <= j1;
            valid2 <= valid1 && (|match_result);
            mask2 <= match_result;
            // +2 request current digit. +3 hold until both halves have issued.
            j3 <= j2;
            valid3 <= valid2;
            mask3 <= mask2;
            if (valid3) begin
                j4 <= j3;
                data4 <= held ? saved : digits;
                mask4 <= mask3;
            end
            // +4 low half. +5 high half and bank write sample the old line
            // even when the next response replaces it on the same edge.
            valid4 <= valid3;
            valid5 <= valid4;
            valid_hot <= classify;
            valid_q4 <= valid_hot;
            valid_q16 <= valid_q4;
        end
    end

    // Fold each line over 16 lanes. Consecutive beats can all hit one bin.
    // Shift the counters to keep a 16-way mux out of the need feedback path.
    for (genvar d = 0; d < 16; d++) begin : histogram
        logic [11:0] lower;
        if (d == 0) begin : zero_bin
            assign lower = '0;
        end else begin : prior_bin
            assign lower = counts[d-1];
        end
        always_ff @(posedge clk) begin
            if (advance && classify) begin
                for (int i = 0; i < 16; i++)
                    hot[d][i] <= beat_mask[i] && (beat_data[4*i +: 4] == d[3:0]);
            end
            if (advance && valid_hot) begin
                for (int i = 0; i < 4; i++)
                    q4[d][i] <= {2'b0,hot[d][4*i]} + {2'b0,hot[d][4*i+1]}
                              + {2'b0,hot[d][4*i+2]} + {2'b0,hot[d][4*i+3]};
            end
            if (advance && valid_q4)
                q16[d] <= {2'b0,q4[d][0]} + {2'b0,q4[d][1]}
                        + {2'b0,q4[d][2]} + {2'b0,q4[d][3]};
            if (rst) counts[d] <= '0;
            else if (advance && walk) counts[d] <= lower;
            else if (advance && valid_q16)
                counts[d] <= counts[d] + {7'b0,q16[d]};
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            busy <= 1'b0;
            done <= 1'b0;
            pos <= '0;
            plane <= '0;
            span <= '0;
            walk <= 1'b0;
        end else if (step) begin
            done <= 1'b0;
            if (!busy && start) begin
                assert (run_count >= 1 && run_count <= 1280);
                // Latch both budget-dependent quantities on this edge only.
                span <= (large_k ? 8'd128 : 8'd32)
                      + {1'b0,run_count[10:5],1'b0} + {6'b0,|run_count[4:0],1'b0};
                tail <= run_count[4:0];
                pos <= '0;
                plane <= '0;
                threshold <= '0;
                skip <= '0;
                need <= large_k ? 12'd2048 : 12'd512;
                digit <= 4'd15;
                chosen <= 1'b0;
                busy <= 1'b1;
            end else if (busy) begin
                assert (!(walk && valid_q16));
                assert (!(valid4 && valid5));
                if (cam_write) assert (pos[0] && !cam_search);
                if (rd) assert ({line_index,1'b0} < span);
                pos <= pos + 8'd1;
                // Decode a step early. The registered walk bit drives the bins.
                if (pos == span + 8'd9) walk <= 1'b1;
                if (walk) begin
                    digit <= digit - 4'd1;
                    if (!chosen) begin
                        if (counts[15] >= need) begin
                            threshold <= {threshold[27:0],digit};
                            skip <= counts[15] - need;
                            chosen <= 1'b1;
                        end else need <= need - counts[15];
                    end
                    if (digit == 0) begin
                        assert (chosen || (counts[15] >= need));
                        chosen <= 1'b0;
                        pos <= '0;
                        walk <= 1'b0;
                        if (plane == 3'd7) begin
                            done <= 1'b1;
                            busy <= 1'b0;
                        end else plane <= plane + 3'd1;
                    end
                end
            end
        end
    end
endmodule
