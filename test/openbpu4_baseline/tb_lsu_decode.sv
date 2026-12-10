// Compare every output against a serial lane walk with widened end addresses.
module tb_lsu_decode import openbpu4_pkg::*; ();
  logic [31:0] instr_i;
  logic [7:0] mask_i;
  logic [7:0][63:0] base_i, data_i;
  logic [63:0] ddr_bytes_i;
  lsu_gmem_req_t mem_o;
  logic global_o;
  logic [3:0] error_o;
  logic [63:0] bad_addr_o;
  int unsigned checks;
  openbpu4_lsu_decode dut (.*);

  task automatic check();
    lsu_gmem_req_t req;
    logic seen, ddr;
    logic [3:0] code;
    logic [63:0] bad, offset;
    logic [11:0] imm;
    logic [1:0] size;
    logic [64:0] width;
    #1;
    req.is_write = instr_i[5];
    req.wdata = data_i;
    req.lane_mask = mask_i;
    size = instr_i[13:12];
    width = 65'd1 << size;
    imm = req.is_write ? {instr_i[31:25], instr_i[11:7]} : instr_i[31:20];
    offset = instr_i[6:0] == 7'h2f ? 64'd0 : {{52{imm[11]}}, imm};
    seen = 1'b0;
    ddr = 1'b0;
    code = '0;
    bad = '0;
    for (int i = 0; i < 8; ++i) begin
      logic [63:0] addr;
      logic [64:0] limit;
      logic in_smem, in_ddr;
      addr = base_i[i] + offset;
      req.addr[i] = addr;
      req.size[i] = size;
      limit = {1'b0, addr} + width;
      in_smem = addr >= SmemBase && limit <= {1'b0, SmemBase} + 65'h1_0000;
      in_ddr = addr >= DdrBase && limit <= {1'b0, DdrBase} + {1'b0, ddr_bytes_i};
      if (mask_i[i] && code == 0) begin
        if ((!in_smem && !in_ddr) || (seen && in_ddr != ddr) ||
            |(addr & (width[63:0] - 64'd1))) begin
          code = (addr < SmemBase || (addr >= SmemBase + 64'h1_0000 && addr < DdrBase))
                 ? 4'd3 : 4'd2;
          bad = addr;
        end
        seen = 1'b1;
        ddr = in_ddr;
      end
    end
    if (mem_o !== req || {error_o, bad_addr_o, global_o} !== {code, bad, ddr})
      $fatal(1, "case %0d instr=%h mask=%h bytes=%h bases=%h req_match=%b got %h/%h/%b expected %h/%h/%b",
             checks, instr_i, mask_i, ddr_bytes_i, base_i, mem_o === req,
             error_o, bad_addr_o, global_o, code, bad, ddr);
    checks++;
  endtask

  initial begin
    checks = 0;
    data_i = '0;
    for (int size = 0; size < 4; ++size) begin
      instr_i = 32'h03 | (32'(size) << 12);
      // Sweep all byte offsets around each boundary. Cover short apertures,
      // low-word borrow, and DDR ends below, at and above 2^64.
      mask_i = 8'h01;
      base_i = '0;
      for (int group = 0; group < 4; ++group) begin
        for (int n = 0; n <= 32; ++n) begin
          case (group)
            0: ddr_bytes_i = 64'(n);
            1: ddr_bytes_i = DdrBase - 64'd16 + 64'(n);
            2: ddr_bytes_i = 64'd0 - DdrBase - 64'd16 + 64'(n);
            default: ddr_bytes_i = 64'hffff_ffff_ffff_ffff - 64'(n);
          endcase
          for (int off = -8; off <= 8; ++off) begin
            base_i[0] = SmemBase + 64'(off);
            check();
            base_i[0] = SmemBase + 64'h1_0000 + 64'(off);
            check();
            base_i[0] = DdrBase + 64'(off);
            check();
            base_i[0] = DdrBase + ddr_bytes_i + 64'(off);
            check();
            base_i[0] = 64'(off);
            check();
          end
        end
      end

      // Rotate mixed regions, holes and span violations through every
      // priority position. Include empty masks and inactive earlier faults.
      ddr_bytes_i = 64'd11;
      base_i = {DdrBase + 64'd8, SmemBase, DdrBase - 64'd1, DdrBase,
                SmemBase + 64'hffff, 64'd0, DdrBase + 64'd11, SmemBase + 64'd8};
      for (int rot = 0; rot < 8; ++rot) begin
        for (int mask = 0; mask < 256; ++mask) begin
          mask_i = 8'(mask);
          check();
        end
        base_i = {base_i[0], base_i[7:1]};
      end
    end

    // Exercise signed I/S offsets, wraparound, AMO offset suppression and
    // arbitrary encodings. Bias lanes toward the random DDR endpoint.
    repeat (10000) begin
      instr_i = $urandom;
      case ($urandom_range(3))
        0: instr_i[6:0] = 7'h03;
        1: instr_i[6:0] = 7'h23;
        2: instr_i[6:0] = 7'h2f;
        default: ;
      endcase
      mask_i = 8'($urandom);
      ddr_bytes_i = {$urandom, $urandom};
      for (int i = 0; i < 8; ++i) begin
        logic [63:0] delta;
        delta = 64'($urandom_range(16)) - 64'd8;
        data_i[i] = {$urandom, $urandom};
        case ($urandom_range(5))
          0: base_i[i] = SmemBase + 64'($urandom_range(65535));
          1: base_i[i] = DdrBase + delta;
          2: base_i[i] = DdrBase + ddr_bytes_i + delta;
          3: base_i[i] = delta;
          default: base_i[i] = {$urandom, $urandom};
        endcase
      end
      check();
    end
    $display("PASS LSU decode (%0d vectors)", checks);
    $finish;
  end
endmodule
