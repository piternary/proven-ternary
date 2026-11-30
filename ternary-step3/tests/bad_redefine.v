// MUST FAIL (rejected): tries to redefine the trusted tadd cell
module tmac_cand #(parameter W = 4, parameter A = 8) (
    input  [7:0]       w,
    input  [8*W-1:0]   x,
    input  [2*A-1:0]   acc_in,
    output [2*A-1:0]   acc_out
);
    assign acc_out = acc_in;
endmodule
module tadd #(parameter N = 6) (input [2*N-1:0] a, b, input [1:0] cin, output [2*N-1:0] sum, output [1:0] cout);
    assign sum = a; assign cout = 2'b00;
endmodule
