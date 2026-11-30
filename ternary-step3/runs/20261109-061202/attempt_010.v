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
    wire [2:0] sum_csa;

    trit_scale #(.N(W)) m0 (.w(w[1:0]), .x(x[0*2*W +: 2*W]), .y(p0));
    trit_scale #(.N(W)) m1 (.w(w[3:2]), .x(x[1*2*W +: 2*W]), .y(p1));
    trit_scale #(.N(W)) m2 (.w(w[5:4]), .x(x[2*2*W +: 2*W]), .y(p2));
    trit_scale #(.N(W)) m3 (.w(w[7:6]), .x(x[3*2*W +: 2*W]), .y(p3));

    tadd #(.N(A)) a01 (.a({{PAD{1'b0}}, p0}), .b({{PAD{1'b0}}, p1}), .cin(2'b00), .sum(s01), .cout(c0));
    tadd #(.N(A)) a23 (.a({{PAD{1'b0}}, p2}), .b({{PAD{1'b0}}, p3}), .cin(2'b00), .sum(s23), .cout(c1));
    tadd #(.N(A)) aS  (.a(s01), .b(s23), .cin(2'b00), .sum(s), .cout(c2));

    // Compress the carries using a carry-save adder
    trit_add1 ca0 (.a(c0), .b(c1), .cin(c2), .sum(sum_csa[1:0]), .cout(c0));
    trit_add1 ca1 (.a(2'b00), .b(sum_csa[1:0]), .cin(2'b00), .sum(sum_csa[2]), .cout(c1));

    // Accumulate the carries
    assign acc_out[2*A-1] = acc_in[2*A-1] + s[2*A-1] + c1;
    assign acc_out[2*A-2:0] = acc_in[2*A-2:0] + s[2*A-2:0] + {A-1{c1}};
endmodule
