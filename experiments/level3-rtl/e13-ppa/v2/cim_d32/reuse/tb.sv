// File-driven pre-edge comparisons. Inputs and expectations are serialized in
// the same port order for all local and registered-broadcast variants.
module tb #(parameter integer BASE=0);
  logic clk;
  logic [889:0] stimulus;
  logic [333:0] expected, mask;
  wire [333:0] observed [0:1];
  wire clear_i,load_i,issue_i,row_i,first_i,wb_i,wb_row_i;
  wire [1:0] leg_i,slot_i,add_slot_i,lane_i,op_i,wb_slot_i;
  wire [255:0] payload_i;
  wire [31:0] scale_i,madd_i,result_i;
  wire [3:0] prefix_i;
  wire [511:0] response_i;
  wire [2:0] destination_i;
  assign {clear_i,load_i,leg_i,slot_i,payload_i,scale_i,issue_i,prefix_i,response_i,
          add_slot_i,lane_i,op_i,row_i,first_i,madd_i,wb_i,wb_row_i,wb_slot_i,
          destination_i,result_i}=stimulus;
  for (genvar i=0;i<2;i++) begin : dut
    wire read_o,valid_o;
    wire [127:0] enable_o;
    wire [31:0] kscale_o,lhs_o,rhs_o;
    wire [103:0] partial_o;
    wire [3:0] active_o;
    reuse #(.MODE(BASE+i)) u (.*);
    assign observed[i]={read_o,enable_o,kscale_o,partial_o,active_o,valid_o,lhs_o,rhs_o};
  end
  integer file,rc,cycle;
  initial begin
    clk=0;
    cycle=0;
    file=$fopen("edges.hex","r");
    if (file==0) $fatal(1,"no vectors");
    while (!$feof(file)) begin
      rc=$fscanf(file,"%h %h %h\n",stimulus,expected,mask);
      if (rc!=3) $fatal(1,"vector error");
      #1;
      for (integer i=0;i<2;i++) begin
        if ((observed[i]&mask)!==(expected&mask)) begin
          $display("got %h expected %h",observed[i]&mask,expected&mask);
          $fatal(1,"MODE=%0d cycle=%0d",BASE+i,cycle);
        end
      end
      #1 clk=1;
      #1 clk=0;
      cycle=cycle+1;
    end
    $display("PASS local and capture m=%0d clocks=%0d",1<<(BASE/2),cycle);
    $finish;
  end
endmodule
