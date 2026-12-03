`include "VX_define.vh"

// Drive the patched Vortex scoreboard through its normal ibuffer ports.
// Warp 0 continuously supplies single-uop MMAs with discarded status. Warp
// 1 supplies an x16 window after the sticky arbiter has selected warp 0.
module window_fairness_tb import VX_gpu_pkg::*; ();
    logic clk = 0;
    logic reset = 1;
    always #1 clk = ~clk;

    VX_ibuffer_if ibuf[PER_ISSUE_WARPS]();
    VX_writeback_if wb();
    VX_scoreboard_if issued();
    logic [3:0] next_beat;
    logic window_pending, window_queued;
    logic [1:0] service_left;
    logic [31:0] mma_count, edges;
    wire unit_idle = service_left == 0;
    wire accepted = issued.valid && issued.ready;
    wire [NUM_EX_UNITS-1:0] fu_release = NUM_EX_UNITS'(accepted) << EX_TCU;
    assign issued.ready = unit_idle;
    assign wb.valid = 0;
    assign wb.data = '0;

    VX_scoreboard dut (
        .clk, .reset, .blackwell_unit_idle(unit_idle), .fu_release,
        .writeback_if(wb), .ibuffer_if(ibuf), .scoreboard_if(issued)
    );

    for (genvar w = 0; w < PER_ISSUE_WARPS; ++w) begin : g_input
        assign ibuf[w].valid = !reset && ((w == 0) || (w == 1 && window_pending));
        always_comb begin
            ibuf[w].data = '0;
            ibuf[w].data.ex_type = EX_TCU;
            ibuf[w].data.op_type = w == 0 ? INST_BLACKWELL_MMA : INST_BLACKWELL_LD;
            ibuf[w].data.tmask = '1;
            ibuf[w].data.used_rs[0] = w == 0 || next_beat == 0;
            ibuf[w].data.used_rs[1] = w == 0;
            ibuf[w].data.fu_lock = w == 0 || next_beat == 0;
            ibuf[w].data.fu_unlock = w == 0 || next_beat == 15;
            if (w == 1) begin
                ibuf[w].data.wb = 1;
                ibuf[w].data.rd = make_reg_num(REG_TYPE_F, RV_REGS_BITS'(next_beat));
                ibuf[w].data.op_args.tcu.step_m = next_beat;
            end
        end
    end

    initial begin
        repeat (3) @(negedge clk);
        reset = 0;
    end

    always_ff @(posedge clk) begin
        if (reset) begin
            next_beat <= '0;
            window_pending <= 0;
            window_queued <= 0;
            service_left <= '0;
            mma_count <= 0;
            edges <= 0;
        end else begin
            edges <= edges + 1;
            // A finite-service consumer accepts one operation per four cycles.
            if (accepted) service_left <= 3;
            else if (!unit_idle) service_left <= service_left - 1'b1;
            if (accepted && issued.data.op_type == INST_BLACKWELL_MMA) begin
                mma_count <= mma_count + 1;
                if (mma_count == 2) window_pending <= 1;
            end
            if (ibuf[1].valid && ibuf[1].ready) begin
                window_queued <= 1;
                next_beat <= next_beat + 1'b1;
                if (next_beat == 15) window_pending <= 0;
            end
            if (accepted && issued.data.op_type == INST_BLACKWELL_LD) begin
                assert (window_queued && mma_count >= 3 && ibuf[0].valid)
                    else $fatal(1, "missing sustained MMA pressure");
                if (issued.data.op_args.tcu.step_m == 0)
                    $display("Window beat 0 accepted at edge %0d after %0d MMAs", edges, mma_count);
                if (issued.data.op_args.tcu.step_m == 15) begin
                    $display("PASS window completed at edge %0d with an MMA continuously offered", edges);
                    $finish;
                end
            end
            if (edges == 256)
                $fatal(1, "window starved under sustained MMA pressure (%0d MMAs accepted)", mma_count);
        end
    end
endmodule
