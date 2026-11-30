module tmac_cand #(parameter W = 4, parameter A = 8) (
    input  [7:0]       w,           // 4 weights x 2 bits, w3 in the top bits
    input  [8*W-1:0]   x,           // 4 activations x W trits, x0 in the low bits
    input  [2*A-1:0]   acc_in,
    output [2*A-1:0]   acc_out
);
    localparam PAD = 2*(A-W);
    wire [2*W-1:0] p0, p1, p2, p3;
    wire [2*A-1:0] s01, s23, s;
    wire [1:0] c0, c1, c2, c3;
    wire [2*A-1:0] cs01, cs23, cs;

    trit_scale #(.N(W)) m0 (.w(w[1:0]), .x(x[0*2*W +: 2*W]), .y(p0));
    trit_scale #(.N(W)) m1 (.w(w[3:2]), .x(x[1*2*W +: 2*W]), .y(p1));
    trit_scale #(.N(W)) m2 (.w(w[5:4]), .x(x[2*2*W +: 2*W]), .y(p2));
    trit_scale #(.N(W)) m3 (.w(w[7:6]), .x(x[3*2*W +: 2*W]), .y(p3));

    tadd #(.N(A)) a01 (.a({{PAD{1'b0}}, p0}), .b({{2*A-2{1'b0}}, p1[1:0]}), .cin(2'b00), .sum(s01), .cout(c0));
    tadd #(.N(A)) a23 (.a({{PAD{1'b0}}, p2}), .b({{2*A-2{1'b0}}, p3[1:0]}), .cin(2'b00), .sum(s23), .cout(c1));
    tadd #(.N(A)) aCS01 (.a({{PAD{1'b0}}, s01}), .b({{2*A-2{1'b0}}, c0[1:0]}), .cin(2'b00), .sum(cs01), .cout(c2));
    tadd #(.N(A)) aCS23 (.a({{PAD{1'b0}}, s23}), .b({{2*A-2{1'b0}}, c1[1:0]}), .cin(2'b00), .sum(cs23), .cout(c3));
    tadd #(.N(A)) aCS  (.a({{PAD{1'b0}}, cs01}), .b({{2*A-2{1'b0}}, cs23[1:0]}), .cin(2'b00), .sum(s), .cout(c2));
    tadd #(.N(A)) aO  (.a({{PAD{1'b0}}, acc_in}), .b({{2*A-2{1'b0}}, s[1:0]}), .cin(2'b00), .sum(acc_out), .cout(c3));
endmodule
