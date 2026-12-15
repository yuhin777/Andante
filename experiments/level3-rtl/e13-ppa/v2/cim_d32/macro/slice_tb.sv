module slice_tb;
  logic clk, clear_i, write_i, read_i, load_key_i;
  logic [6:0] addr_i;
  logic [127:0] data_i, key_i, old_k;
  logic [127:0] row, unmasked, held;
  logic known;
  logic [26:0] wanted;
  logic is_live;
  wire [23:0] valid;
  wire [26:0] result [0:23];
  wire [127:0] sensed [0:23];
  for (genvar topology=0; topology<3; topology++) begin : topology_test
    for (genvar arm=0; arm<8; arm++) begin : variant
      localparam int ID = 8*topology+arm;
      localparam int MODE = arm==0 ? 0 : arm==7 ? 9 : (arm==1 || arm==4) ? 15 :
                            (arm==2 || arm==5) ? 26 : 27;
      d32_macro #(.MODE(MODE),.TOPOLOGY(topology),.HOLD_ZERO(arm>=4 && arm<=6)) dut (
        .clk,.clear_i,.write_i,.read_i,.addr_i,.data_i,.load_key_i,.key_i,
        .valid_o(valid[ID]),.active_o(result[ID][26]),.partial_o(result[ID][25:0])
      );
      assign sensed[ID] = dut.response;
    end
  end

  integer f, rc, cycles;
  logic [127:0] physical;
  initial begin
    f=$fopen("slice.hex","r");
    if (f==0) $fatal(1,"Missing input");
    clk=0;
    cycles=0;
    known='0;
    while (!$feof(f)) begin
      rc=$fscanf(f,"%h %h %h %h %h %h %h %h %h %h",clear_i,write_i,read_i,
                 addr_i,data_i,load_key_i,key_i,row,is_live,wanted);
      if (rc==10) begin
        #1;
        if (!clear_i) begin
          if (read_i) begin
            unmasked=row;
            for (int i=0; i<32; i++) begin
              if (|old_k[4*i+:3]) held[4*i+:4]=row[4*i+:4];
            end
            known='1;
          end
          if (load_key_i) old_k=key_i;
        end
        clk=1;
        #1;
        if (!clear_i && write_i) begin
          // Observe actual all-bit programming, including reverse wiring.
          for (int i=0; i<16; i++) physical[64+4*i+:4]=data_i[4*(31-i)+:4];
          if (topology_test[2].variant[3].dut.split.half[1].bank.words[addr_i] !== physical[127:64])
            $fatal(1,"Mirror programming at t=%0d",cycles);
        end
        for (int j=0; j<24; j++) begin
          if (valid[j] !== is_live || (is_live && result[j] !== wanted))
            $fatal(1,"Token t=%0d variant=%0d actual=%h/%h expected=%h/%h",
                   cycles,j,valid[j],result[j],is_live,wanted);
          if (known && sensed[j] !== ((j%8>=4 && j%8<=6) ? held : unmasked))
            $fatal(1,"Sense response t=%0d variant=%0d",cycles,j);
        end
        clk=0;
        cycles++;
      end else if (!$feof(f)) $fatal(1,"Malformed input");
    end
    $fclose(f);
    $display("PASS slice arms=24 cycles=%0d",cycles);
    $finish;
  end
endmodule
