// Compare the paired profile with the unmodified RV64D path on the complete
// legal single-precision instruction set. Use the same patched Vortex in both.
module tb_fp_profile;
  typedef logic [7:0][63:0] lanes_t;
  typedef struct packed {
    logic legal, src_int, dst_int, b, c, ready, busy, done, warp_busy;
    logic [31:0] x_busy, f_busy;
    logic [2:0] alloc;
  } status_t;
  typedef struct packed {
    logic [2:0] tag, wid;
    logic [4:0] rd, flags;
    logic [7:0] mask;
    logic fp;
    lanes_t data;
  } response_t;
  logic clk = 0, rst_n, start_i, accept_i;
  always #5 clk = !clk;
  logic [31:0] instr_i;
  logic [2:0] wid_i, frm_i;
  logic [7:0] mask_i;
  lanes_t a_i, b_i, c_i;
  status_t s[2];
  response_t r[2];
  for (genvar k = 0; k < 2; k++) begin : g
    openbpu4_simt_fpu #(.SHARE_PES(1'b1), .ATTENTION_ONLY(k == 1)) dut (
      .clk, .rst_n, .start_i, .accept_i, .instr_i, .wid_i, .frm_i, .mask_i, .a_i, .b_i, .c_i,
      .legal_o(s[k].legal), .src_int_o(s[k].src_int), .dst_int_o(s[k].dst_int),
      .uses_b_o(s[k].b), .uses_c_o(s[k].c), .ready_o(s[k].ready),
      .busy_o(s[k].busy), .done_o(s[k].done), .warp_busy_o(s[k].warp_busy),
      .x_busy_o(s[k].x_busy), .f_busy_o(s[k].f_busy),
      .wb_wid_o(r[k].wid), .wb_rd_o(r[k].rd), .wb_mask_o(r[k].mask),
      .wb_fp_o(r[k].fp), .result_o(r[k].data), .flags_o(r[k].flags)
    );
    assign s[k].alloc = dut.alloc_tag;
    assign r[k].tag = dut.rsp_tag;
  end

  localparam logic [31:0] Bits[32] = '{
    32'h00000000, 32'h80000000, 32'h3f800000, 32'hbf800000,
    32'h7f800000, 32'hff800000, 32'h7fc12345, 32'hff812345,
    32'h00000001, 32'h80000001, 32'h007fffff, 32'h00800000,
    32'h00800001, 32'h00ffffff, 32'h7f7fffff, 32'hff7fffff,
    32'h3f7fffff, 32'h3f800001, 32'h3fc00000, 32'hbfc00000,
    32'h4f000000, 32'h4f800000, 32'h5f000000, 32'h5f800000,
    32'hcf000000, 32'hdf000000, 32'h3f000000, 32'h40000000,
    32'h40400000, 32'h00000003, 32'h807fffff, 32'hffffffff
  };
  localparam int Kinds = 28, Total = 10*Kinds+2;
  task automatic prepare(input int id);
    int kind, pass;
    logic [4:0] fn, rs2;
    logic [2:0] rm;
    logic [6:0] opcode;
    kind = id % Kinds;
    pass = id / Kinds;
    wid_i = 3'(id % 4);
    mask_i = pass < 5 ? 8'hff : 8'h81 | 8'(id * 39);
    frm_i = 3'(pass % 5);
    rm = pass < 5 ? frm_i : 3'd7;
    fn = 5'd3;
    rs2 = 5'd2;
    opcode = 7'h53;
    case (kind)
      0,1,2,3: opcode = 7'h43 + 7'(kind*4); // all four fused signs
      4,5,6,7: fn = 5'(kind-4); // add, sub, mul, div
      8: begin fn = 5'h0b; rs2 = 0; end // sqrt
      9,10,11: begin fn = 5'h04; rm = 3'(kind-9); end // sign
      12,13: begin fn = 5'h05; rm = 3'(kind-12); end // min/max
      14,15,16: begin fn = 5'h14; rm = 3'(kind-14); end // compare
      17,18,19,20: begin fn = 5'h18; rs2 = 5'(kind-17); end // W, WU, L, LU
      21,22,23,24: begin fn = 5'h1a; rs2 = 5'(kind-21); end
      25,26: begin fn = 5'h1c; rs2 = 0; rm = 3'(kind-25); end // MV.X.W, CLASS
      default: begin fn = 5'h1e; rs2 = 0; rm = 0; end // MV.W.X
    endcase
    instr_i = {fn, 2'b00, rs2, 5'd1, rm, 5'(id), opcode};
    for (int i = 0; i < 8; i++) begin
      // Raw X inputs and malformed boxes must not be conflated with each other.
      a_i[i] = {((kind >= 21 && kind <= 25) || kind == 27 || pass == 4)
                ? Bits[(id+i+11)%32] : 32'hffff_ffff, Bits[(pass*8+i)%32]};
      b_i[i] = {32'hffff_ffff, Bits[(pass*5+i+3)%32]};
      c_i[i] = {32'hffff_ffff, Bits[(pass*3+i+17)%32]};
    end
    if (id == Total-2) begin
      // Mixed NV, DZ, OF, UF and NX, including signed ties at the minimum
      // subnormal and exactly representable subnormal / normal transitions.
      instr_i = {5'h03, 2'b00, 5'd2, 5'd1, 3'd0, 5'd6, 7'h53};
      mask_i = 8'hff;
      b_i = {8{64'hffff_ffff_4000_0000}};
      a_i[0] = 64'hffff_ffff_0000_0001;
      a_i[1] = 64'hffff_ffff_8000_0003;
      a_i[2] = 64'hffff_ffff_0080_0000;
      a_i[3] = 64'hffff_ffff_007f_ffff;
      a_i[4] = 64'hffff_ffff_7f7f_ffff;
      b_i[4] = 64'hffff_ffff_3f00_0000;
      a_i[5] = 64'hffff_ffff_0000_0000;
      b_i[5] = 64'hffff_ffff_0000_0000;
      a_i[6] = 64'hffff_ffff_bf80_0000;
      b_i[6] = 64'hffff_ffff_0000_0000;
      a_i[7] = 64'hffff_ffff_0100_0000;
    end
    if (id == Total-1) begin
      // Round the RNE midpoint up to the smallest normal. The seven masked
      // 0/0 lanes must not raise NV. Check the patched HAS_D carry and flags.
      instr_i = {5'h03, 2'b00, 5'd2, 5'd1, 3'd0, 5'd7, 7'h53};
      mask_i = 8'h80;
      a_i = {8{64'hffff_ffff_0000_0000}};
      b_i = a_i;
      a_i[7] = 64'hffff_ffff_00ff_ffff;
      b_i[7] = 64'hffff_ffff_4000_0000;
    end
  endtask

  int ids[8];
  logic [7:0] pending;
  logic [16:0] meta[8];
  lanes_t raw[8];
  initial begin
    int sent, received, stalls, overlaps, id;
    logic [2:0] tag;
    sent = 0;
    received = 0;
    stalls = 0;
    overlaps = 0;
    pending = '0;
    rst_n = 0;
    start_i = 0;
    accept_i = 0;
    prepare(0);
    repeat (4) @(negedge clk);
    rst_n = 1;
    // The excluded formats are decoder probes only, never launched.
    instr_i = 32'h02000053; // FADD.D
    @(posedge clk);
    assert (s[0].legal && !s[1].legal);
    @(negedge clk);
    instr_i = 32'h40100053; // FCVT.S.D
    @(posedge clk);
    assert (s[0].legal && !s[1].legal);
    @(negedge clk);
    for (int cycle = 0; cycle < 50000; cycle++) begin
      if (sent < Total) prepare(sent);
      start_i = sent < Total && s[0].ready;
      accept_i = (cycle % 19) >= 9;
      @(posedge clk);
      assert (s[0] === s[1] && s[0].legal && s[0].busy == (|pending))
        else $fatal(1, "control cycle=%0d sent=%0d instr=%h", cycle, sent, instr_i);
      if (s[0].done) begin
        tag = r[0].tag;
        id = ids[tag];
        assert (pending[tag] && meta[tag] == {r[0].wid,r[0].rd,r[0].mask,r[0].fp});
        assert (r[0] === r[1])
          else $fatal(1, "response cycle=%0d id=%0d tag=%0d generic=%h paired=%h",
                      cycle, id, tag, r[0], r[1]);
        if (id == Total-2) assert (r[0].flags == 5'h1f);
        if (id == Total-1)
          assert (r[0].data[7] == 64'hffff_ffff_0080_0000 && r[0].flags == 5'h03)
            else $fatal(1, "FDIV carry result=%h flags=%h", r[0].data[7], r[0].flags);
        if (id % Kinds == 25 || id % Kinds == 27)
          for (int i = 0; i < 8; i++) if (r[0].mask[i]) begin
            assert (r[0].flags == 0 && r[0].data[i] ==
                    {{32{r[0].fp || raw[tag][i][31]}},raw[tag][i][31:0]});
          end
        if (accept_i) begin
          pending[tag] = 0;
          received++;
        end else stalls++;
      end
      if (start_i) begin
        tag = s[0].alloc;
        assert (!pending[tag]);
        if (|pending) overlaps++;
        pending[tag] = 1;
        ids[tag] = sent;
        meta[tag] = {wid_i, instr_i[11:7], mask_i, !s[0].dst_int};
        raw[tag] = a_i;
        sent++;
      end
      @(negedge clk);
      if (received == Total) begin
        assert (sent == Total && stalls > 0 && overlaps > 0 && !(|pending) &&
                !s[0].busy && !s[1].busy && !s[0].done && !s[1].done);
        $display("PASS tb_fp_profile requests=%0d stalls=%0d overlaps=%0d cycles=%0d",
                 received, stalls, overlaps, cycle + 1);
        $finish;
      end
    end
    $fatal(1, "timeout sent=%0d received=%0d", sent, received);
  end
endmodule
