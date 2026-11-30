// MUST FAIL (loop): the final adder's carry-out feeds its own carry-in
module tmac_cand #(parameter W = 4, parameter A = 8) (
    input  [7:0]       w,
    input  [8*W-1:0]   x,
    input  [2*A-1:0]   acc_in,
    output [2*A-1:0]   acc_out
);
    wire [2*W-1:0] p0, p1, p2, p3, s01, s23;
    wire [2*W+1:0] s;
    wire [1:0] c01, c23, cs, unused;
    trit_scale #(.N(W)) m0 (.w(w[1:0]), .x(x[0*2*W +: 2*W]), .y(p0));
    trit_scale #(.N(W)) m1 (.w(w[3:2]), .x(x[1*2*W +: 2*W]), .y(p1));
    trit_scale #(.N(W)) m2 (.w(w[5:4]), .x(x[2*2*W +: 2*W]), .y(p2));
    trit_scale #(.N(W)) m3 (.w(w[7:6]), .x(x[3*2*W +: 2*W]), .y(p3));
    tadd #(.N(W))   a01 (.a(p0), .b(p1), .cin(2'b00), .sum(s01), .cout(c01));
    tadd #(.N(W))   a23 (.a(p2), .b(p3), .cin(2'b00), .sum(s23), .cout(c23));
    tadd #(.N(W+1)) aS  (.a({c01, s01}), .b({c23, s23}), .cin(2'b00), .sum(s), .cout(cs));
    tadd #(.N(A)) aO (.a(acc_in), .b({{(2*(A-W-2)){1'b0}}, cs, s}), .cin(unused), .sum(acc_out), .cout(unused));
endmodule
