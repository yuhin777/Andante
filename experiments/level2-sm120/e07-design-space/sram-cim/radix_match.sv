// Exact threshold engine for one merge. Feed N=ceil((k+b)/32) lines.
// A synchronous request on edge e supplies digits for capture at edge e+1.
// The input response may change after that edge even during a priority stall.
// Accept start only when !busy && step. Hold done until the next stepped edge.
module radix_match #(
    parameter bit USE_CAM = 1'b1
) (
    input  logic clk, rst, start, step, large_k,
    input  logic [9:0] run_count,
    output logic busy, done,
    output logic [31:0] threshold,
    output logic [11:0] skip,
    output logic rd, cam_search, cam_write,
    output logic [2:0] plane,
    output logic [6:0] line_index,
    input  logic [127:0] digits
);
    logic [6:0] n, pos;
    logic [4:0] tail;
    logic [3:0] walk_digit;
    logic [11:0] need;
    logic chosen;
    logic [11:0] counts [0:15];
    logic [87:0] alive;
    logic issue, walk, advance;
    logic [6:0] j1, j2, j3, j4;
    logic [31:0] mask1, mask2, mask3, mask4, returned, match_result;
    localparam int RESPONSE_BITS = USE_CAM ? 32 : 160;
    logic [RESPONSE_BITS-1:0] response [0:3];
    logic [RESPONSE_BITS-1:0] selected;
    logic valid1, valid2, valid3, valid4, held;
    logic valid5, valid6, valid7, valid8;
    logic [127:0] data4, saved;
    logic [31:0] hot [0:15];
    logic [2:0] q4 [0:15][0:7];
    logic [4:0] q16 [0:15][0:1];
    logic [5:0] q32 [0:15];
    logic [6:0] initial_lines;

    // The k old winners occupy full lines. Round only the 1..768 new ranks up.
    assign initial_lines = (large_k ? 7'd64 : 7'd16) + {2'b0,run_count[9:5]} + {6'b0,|run_count[4:0]};
    assign advance = busy && step && !rst;
    assign issue = advance && (pos < n);
    assign walk = (pos >= n + 7'd8);
    // During the walk pos - n - 8 runs from 0 to 15 modulo 16.
    assign walk_digit = 4'd15 - (pos[3:0] - n[3:0] - 4'd8);
    assign cam_search = (issue && (plane != 3'd0)) ? alive[pos] : 1'b0;
    assign cam_write = advance && valid4 && (plane != 7);
    assign selected = response[j1[2:1]];
    if (USE_CAM) begin : match_output
        assign returned = selected;
    end else begin : external_compare
        for (genvar lane = 0; lane < 32; lane++) begin : compare
            assign returned[lane] = selected[5*lane +: 5] == {1'b1, threshold[3:0]};
        end
    end
    assign match_result = (plane == 0) ? mask1 : returned;
    assign rd = advance && valid2;
    assign line_index = j2;

    // j and j-4 select opposite banks. Each bank takes one operation per edge.
    for (genvar b = 0; b < 4; b++) begin : banks
        logic we, se;
        logic [4:0] a;
        assign we = cam_write && (j4[2:1] == b[1:0]);
        assign se = cam_search && (pos[2:1] == b[1:0]);
        assign a = we ? {j4[6:3],j4[0]} : {pos[6:3],pos[0]};
        if (USE_CAM) begin : cam
            match_bank bank (
                .clk(clk), .search(se), .program_row(we), .addr(a),
                .key(threshold[3:0]), .live(mask4), .digits(data4), .hit(response[b])
            );
        end else begin : sram
            rank_bank bank (
                .clk(clk), .read_row(se), .program_row(we), .addr(a),
                .live(mask4), .digits(data4), .records(response[b])
            );
        end
    end

    // A stopped pipeline must still capture a pending external SRAM return.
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
            valid6 <= 1'b0;
            valid7 <= 1'b0;
            valid8 <= 1'b0;
        end else if (advance) begin
            // +0 issue, +1 select the bank response, +2 issue the digit read.
            j1 <= pos;
            valid1 <= issue && ((plane == 0) || cam_search);
            mask1 <= ((pos == n - 7'd1) && (tail != 0))
                     ? ((32'd1 << tail) - 32'd1) : 32'hffffffff;
            j2 <= j1;
            valid2 <= valid1 && (|match_result);
            mask2 <= match_result;
            // +3 accept the response, +4 replace this line in the working set.
            j3 <= j2;
            valid3 <= valid2;
            mask3 <= mask2;
            j4 <= j3;
            valid4 <= valid3;
            if (valid3) data4 <= held ? saved : digits;
            mask4 <= mask3;
            valid5 <= valid4;
            valid6 <= valid5;
            valid7 <= valid6;
            valid8 <= valid7;
        end
    end

    // Pass zero seeds every current line, independent of the preceding merge.
    // Later passes clear the line flag even when no CAM write takes place.
    always_ff @(posedge clk) begin
        if (advance && valid1) alive[j1] <= |match_result;
    end

    // +4 classify, +5/+6/+7 popcount, +8 accumulate. Retain data on
    // empty slots. Only valid increments reach the counters.
    for (genvar d = 0; d < 16; d++) begin : histogram
        always_ff @(posedge clk) begin
            if (advance && valid4) begin
                for (int i = 0; i < 32; i++)
                    hot[d][i] <= mask4[i] && (data4[4*i +: 4] == d[3:0]);
            end
            if (advance && valid5) begin
                for (int i = 0; i < 8; i++)
                    q4[d][i] <= {2'b0,hot[d][4*i]} + {2'b0,hot[d][4*i+1]}
                              + {2'b0,hot[d][4*i+2]} + {2'b0,hot[d][4*i+3]};
            end
            if (advance && valid6) begin
                for (int i = 0; i < 2; i++)
                    q16[d][i] <= {2'b0,q4[d][4*i]} + {2'b0,q4[d][4*i+1]}
                               + {2'b0,q4[d][4*i+2]} + {2'b0,q4[d][4*i+3]};
            end
            if (advance && valid7)
                q32[d] <= {1'b0,q16[d][0]} + {1'b0,q16[d][1]};

            if (rst || (advance && walk && (walk_digit == d[3:0])))
                counts[d] <= '0;
            else if (advance && valid8)
                counts[d] <= counts[d] + {6'b0,q32[d]};
        end
    end

    always_ff @(posedge clk) begin
        if (rst) begin
            busy <= 1'b0;
            done <= 1'b0;
            pos <= '0;
            plane <= '0;
            n <= '0;
        end else begin
            if (step) done <= 1'b0;
            if (!busy && start && step) begin
                assert (run_count >= 1 && run_count <= 768);
                n <= initial_lines;
                tail <= run_count[4:0];
                pos <= '0;
                plane <= '0;
                threshold <= '0;
                skip <= '0;
                need <= large_k ? 12'd2048 : 12'd512;
                chosen <= 1'b0;
                busy <= 1'b1;
            end else if (advance) begin
                assert (!(walk && valid8));
                if (cam_write && cam_search) assert (pos[2:1] != j4[2:1]);
                if (rd) assert (line_index < n);
                pos <= pos + 7'd1;
                // Consume the old count on the edge that clears it. The
                // first covering bin fixes the digit for the rest of the walk.
                if (walk && !chosen) begin
                    if (counts[walk_digit] >= need) begin
                        threshold <= {threshold[27:0],walk_digit};
                        skip <= counts[walk_digit] - need;
                        chosen <= 1'b1;
                    end else need <= need - counts[walk_digit];
                end
                if (pos == n + 7'd23) begin
                    assert (chosen || (counts[0] >= need));
                    chosen <= 1'b0;
                    pos <= '0;
                    if (plane == 3'd7) begin
                        done <= 1'b1;
                        busy <= 1'b0;
                    end else plane <= plane + 3'd1;
                end
            end
        end
    end
endmodule
