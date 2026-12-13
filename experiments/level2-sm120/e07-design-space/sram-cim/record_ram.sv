// One synchronous read or write. A stalled reader retains its last response.
module record_ram (
    input  logic        clk, read_en, write_en,
    input  logic [14:0] addr,
    input  logic [50:0] data,
    output logic [50:0] response
);
    logic [50:0] records [0:20479];
    always_ff @(posedge clk) begin
        if (write_en || read_en) assert (addr < 15'd20480);
        assert (!(read_en && write_en));
        if (write_en) records[addr] <= data;
        else if (read_en) response <= records[addr];
    end
endmodule
