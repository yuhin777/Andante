// Yosys $_MUX4_ selects A, B, C, D with {T, S} = 0, 1, 2, 3.
module \$_MUX4_ (input A, B, C, D, S, T, output Y);
  sky130_fd_sc_hd__mux4_1 _TECHMAP_REPLACE_ (
    .A0(A), .A1(B), .A2(C), .A3(D), .S0(S), .S1(T), .X(Y)
  );
endmodule
