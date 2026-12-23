// Behavioral record SRAM-CIM. A split senses one rank bit across a group
// of 32 records, partitions its live lanes locally and returns one count.
// All scalar operations share the same array port with split.
module record_cim (
    input  logic        clk, rst,
    input  logic        append, split, fetch, copy_en, export_id,
    input  logic        compare_en, send_id,
    input  logic [14:0] addr,
    input  logic [51:0] data,
    input  logic [6:0]  group_idx,
    input  logic [4:0]  rank_bit, tail,
    input  logic [31:0] threshold,
    output logic [5:0]  ones,
    output logic        higher, equal,
    output logic [19:0] id
);
    // 640 physical groups. The 80 scratch entries belong to the merging
    // query only. Bit 31 reseeds every addressed group, even after reset.
    logic [51:0] records [0:639][0:31];
    logic [31:0] zeros_mask [0:79], ones_mask [0:79];
    logic [31:0] lo, hi, active, sensed, hits_q;
    logic [51:0] source;
    wire [9:0] group_addr = addr[14:5];
    wire [4:0] lane = addr[4:0];

    always_comb begin
        active = 32'd0;
        sensed = 32'd0;
        if (split && !rst) begin
            if (rank_bit == 5'd31) begin
                // A zero tail means a complete group.
                for (int i = 0; i < 32; i++) active[i] = tail == 0 || i[4:0] < tail;
            end else begin
                active = threshold[0] ? ones_mask[group_idx] : zeros_mask[group_idx];
            end
            for (int i = 0; i < 32; i++)
                sensed[i] = records[group_addr][i][6'd20 + {1'b0,rank_bit}];
        end
        hi = active & sensed;
        lo = active & ~sensed;
    end

    // Issue on e, reduce on e+1, sample on e+2. A stale count has no
    // owner until the controller has issued two groups of a new pass.
    always_ff @(posedge clk) begin
        if (rst) begin
            hits_q <= 32'd0;
            ones <= 6'd0;
        end else begin
            assert ($onehot0({append, split, fetch, copy_en, export_id}));
            if (append || split || fetch || copy_en || export_id)
                assert (addr < 15'd20480);
            ones <= 6'($countones(hits_q));
            if (split) begin
                assert (lane == 0 && group_idx < 7'd80);
                zeros_mask[group_idx] <= lo;
                ones_mask[group_idx] <= hi;
                hits_q <= hi;
            end else if (append || copy_en) begin
                records[group_addr][lane] <= append ? data : source;
            end else if (fetch || export_id) begin
                source <= records[group_addr][lane];
            end
        end
    end

    // During compaction the rank and ID stay in the local source latch.
    // Only the ID is used by the export handshake.
    assign higher = compare_en && source[51:20] > threshold;
    assign equal = compare_en && source[51:20] == threshold;
    assign id = send_id ? source[19:0] : 20'd0;
endmodule
