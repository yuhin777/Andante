// Complement the baseline's widened-end lane walk. Generate final addresses
// first, then work backwards through signed I/S immediates. Check the fast
// routing and abort predicates independently of ordered fault reporting.
module tb_v2_lsu import openbpu4_pkg::*; ();
  logic [31:0] instr_i;
  logic [7:0] mask_i;
  logic [7:0][63:0] base_i, data_i, address;
  logic [63:0] ddr_bytes_i;
  lsu_gmem_req_t mem_o, route_mem;
  logic global_o, route_global;
  logic [3:0] error_o, route_error;
  logic [63:0] bad_addr_o, route_bad;
  int unsigned checks, legal, mixed, mmio, distinct_fault_routes;
  logic [7:0] saw_mmio, saw_oob, saw_global_fault;
  openbpu4_lsu_decode dut (.*);
  openbpu4_lsu_decode #(.ROUTE_ONLY(1'b1)) route (
    .instr_i, .mask_i, .base_i, .data_i, .ddr_bytes_i,
    .mem_o(route_mem), .global_o(route_global),
    .error_o(route_error), .bad_addr_o(route_bad)
  );

  task automatic check(input logic [1:0] size);
    logic [63:0] bytes, bad, offset;
    logic [11:0] imm;
    logic [7:0] ddr;
    logic [3:0] code;
    logic seen, global_ref;
    int unsigned lane;
    bytes = 64'd1 << size;
    case (checks[1:0])
      0: imm = 12'h800;
      1: imm = 12'h7ff;
      2: imm = 12'hfff;
      default: imm = 12'h001;
    endcase
    offset = {{52{imm[11]}},imm};
    if (checks[2]) instr_i = {imm[11:5],5'd1,5'd2,1'b0,size,imm[4:0],7'h23};
    else instr_i = {imm,5'd2,1'b0,size,5'd1,7'h03};
    for (int i = 0; i < 8; i++) base_i[i] = address[i] - offset;
    #1;

    seen = 0;
    global_ref = 0;
    code = 0;
    bad = 0;
    lane = 0;
    for (int i = 0; i < 8; i++) begin
      logic local_start, fits, device, misaligned;
      ddr[i] = address[i] >= DdrBase;
      local_start = address[i] - SmemBase < 64'd65536;
      // Subtract before comparing to avoid end-address wrap. A short
      // aperture must reject even the access starting at DdrBase.
      fits = ddr[i] && ddr_bytes_i >= bytes &&
             address[i] - DdrBase <= ddr_bytes_i - bytes;
      device = !ddr[i] && !local_start;
      misaligned = (address[i] & (bytes - 64'd1)) != 0;
      if (mask_i[i] && code == 0) begin
        if (device) code = 3;
        else if (misaligned || (!local_start && !fits)) code = 2;
        else if (seen && global_ref != fits) begin
          code = 2;
          mixed++;
        end
        // On a fault global_o reports this lane's in-range DDR status.
        global_ref = fits;
        seen = 1;
        if (code != 0) begin
          bad = address[i];
          lane = i;
        end
      end
    end
    if (mem_o.addr !== address || {bad_addr_o,error_o,global_o} !== {bad,code,global_ref} ||
        dut.any_fault !== (|error_o) || error_o[1] !== (|error_o) ||
        (code == 0 && (global_o !== (|(mask_i & ddr)) ||
                       global_o !== (|(mask_i & dut.ddr_tag)))))
      $fatal(1, "vector=%0d insn=%h mask=%h bytes=%h addr=%h got %0d/%h/%b expected %0d/%h/%b",
             checks, instr_i, mask_i, ddr_bytes_i, address, error_o, bad_addr_o, global_o,
             code, bad, global_ref);
    if (route_mem !== mem_o || {route_bad,route_error} !== {bad,code} ||
        route_global !== (|(mask_i & ddr)) || (code == 0 && route_global !== global_ref))
      $fatal(1, "route vector=%0d insn=%h mask=%h bytes=%h addr=%h got %0d/%h/%b expected %0d/%h/%b",
             checks, instr_i, mask_i, ddr_bytes_i, address, route_error, route_bad, route_global,
             code, bad, |(mask_i & ddr));
    if (code != 0 && route_global != global_ref) distinct_fault_routes++;
    if (code == 0) legal++;
    else if (code == 3) begin
      mmio++;
      saw_mmio[lane] = 1'b1;
    end else begin
      saw_oob[lane] = 1'b1;
      if (global_ref) saw_global_fault[lane] = 1'b1;
    end
    checks++;
  endtask

  initial begin
    logic [7:0][63:0] targets;
    logic [63:0] bytes, last;
    checks = 0;
    legal = 0;
    mixed = 0;
    mmio = 0;
    distinct_fault_routes = 0;
    saw_mmio = 0;
    saw_oob = 0;
    saw_global_fault = 0;
    data_i = '0;
    for (int size = 0; size < 4; size++) begin
      bytes = 64'd1 << size;
      // Cross zero (modulo 2^64) and 4 GiB in both directions with
      // every signed immediate choice in both I and S encodings.
      // Poison other lanes with independent MMIO and mixed accesses.
      ddr_bytes_i = '1;
      address = {DdrBase + DdrBase, SmemBase - 64'd1, SmemBase + 64'd65536,
                 SmemBase, DdrBase - bytes, DdrBase, 64'd0, 64'd0 - bytes};
      for (int m = 0; m < 256; m++) begin
        mask_i = 8'(m);
        repeat (8) check(2'(size));
      end
      // All 4^8 lane strings, with a poisoned inactive lane and two
      // choices for the faulting symbol. Include the empty mask.
      ddr_bytes_i = 256;
      for (int mode = 0; mode < 2; mode++) begin
        for (int pattern = 0; pattern < 65536; pattern++) begin
          for (int i = 0; i < 8; i++) begin
            mask_i[i] = pattern[2*i+:2] != 0;
            case (pattern[2*i+:2])
              0: address[i] = 64'(i);
              1: address[i] = SmemBase + 64'(8*i);
              2: address[i] = DdrBase + 64'(8*i);
              3: address[i] = mode == 0 ? DdrBase - (64'(i) + 64'd1) :
                              DdrBase + ddr_bytes_i + 64'(8*i);
            endcase
          end
          check(2'(size));
        end
      end
      // Sweep all ordered pairs of active positions with masked holes.
      // Cross low-word borrow and apertures that end at or beyond 2^64.
      for (int group = 0; group < 4; group++) begin
        for (int delta = 0; delta <= 16; delta++) begin
          case (group)
            0: ddr_bytes_i = 64'(delta);
            1: ddr_bytes_i = DdrBase + 64'(delta) - 64'd8;
            2: ddr_bytes_i = 64'(delta) - DdrBase - 64'd8;
            default: ddr_bytes_i = ~64'(delta);
          endcase
          last = DdrBase + ddr_bytes_i - bytes;
          targets = {64'd0 - bytes, last + 64'd1, last, DdrBase + 64'd1, DdrBase,
                     SmemBase + 64'd65536 - bytes, SmemBase + 64'd1, SmemBase - 64'd1};
          for (int i = 0; i < 8; i++) begin
            for (int j = i+1; j < 8; j++) begin
              mask_i = (8'd1 << i) | (8'd1 << j);
              for (int pair = 0; pair < 64; pair++) begin
                address = '0;
                address[i] = targets[pair[5:3]];
                address[j] = targets[pair[2:0]];
                check(2'(size));
              end
            end
          end
        end
      end
    end
    assert (checks == 4 * (8*256 + 2*65536 + 4*17*28*64) && mmio > 0);
    assert (distinct_fault_routes > 0);
    assert (&saw_mmio && &saw_oob && &saw_global_fault && legal > 0 && mixed > 0);
    $display("PASS LSU fast predicates, %0d vectors, %0d legal, %0d mixed, %0d MMIO, %0d distinct fault routes",
             checks, legal, mixed, mmio, distinct_fault_routes);
    $finish;
  end
endmodule
