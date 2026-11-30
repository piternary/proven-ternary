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
    wire [1:0] c01, c23, c24;
    wire [1:0] carry;

    trit_scale #(.N(W)) m0 (.w(w[1:0]), .x(x[0*2*W +: 2*W]), .y(p0));
    trit_scale #(.N(W)) m1 (.w(w[3:2]), .x(x[1*2*W +: 2*W]), .y(p1));
    trit_scale #(.N(W)) m2 (.w(w[5:4]), .x(x[2*2*W +: 2*W]), .y(p2));
    trit_scale #(.N(W)) m3 (.w(w[7:6]), .x(x[3*2*W +: 2*W]), .y(p3));

    trit_add1 a01 (.a(p0), .b(p1), .cin(2'b00), .sum(s01), .cout(c0));
    trit_add1 a23 (.a(p2), .b(p3), .cin(2'b00), .sum(s23), .cout(c1));
    trit_add1 aS  (.a(s01), .b(s23), .cin(2'b00), .sum(s), .cout(c2));
    trit_add1 aO  (.a(acc_in), .b(s), .cin(2'b00), .sum(acc_out), .cout(c3));

    // Compress the carries to reduce the carry chain
    trit_add1 c01 (.a(c0), .b(c1), .cin(2'b00), .sum(c01), .cout(c02));
    trit_add1 c23 (.a(c2), .b(c3), .cin(2'b00), .sum(c23), .cout(c24));

    // Shift the carries to align with the accumulator
    assign carry = c02 | c24;
    assign acc_out[A-1:A-2] = carry;
    assign acc_out[A-3:A-2] = 2'b00;
endmodule
