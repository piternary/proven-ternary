// MUST FAIL (unsupported logic): uses Verilog '+' instead of the proven cells
module tmac_cand #(parameter W = 4, parameter A = 8) (
    input  [7:0]       w,
    input  [8*W-1:0]   x,
    input  [2*A-1:0]   acc_in,
    output [2*A-1:0]   acc_out
);
    assign acc_out = acc_in + x[2*W-1:0];
endmodule
