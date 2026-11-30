// Ternary multiply-and-add (MAC) unit: the core operation of a ternary AI model.
//
//   acc_out = acc_in + w0*x0 + w1*x1 + w2*x2 + w3*x3
//
//   w0..w3 : weights, one trit each (-1, 0, +1), as in BitNet-style models
//   x0..x3 : activations, W trits each
//   acc    : accumulator, A trits
//
// Widening a balanced ternary number needs no sign extension: just pad
// with zero trits on the left.
//
// Two versions of the same unit:
//   tmac_chain - adds the four products one after another (reference)
//   tmac_tree  - adds them in pairs, then combines (shorter critical path,
//                the kind of optimisation an AI might propose)

module tmac_chain #(parameter W = 4, parameter A = 8) (
    input  [7:0]       w,           // 4 weights x 2 bits, w3 in the top bits
    input  [8*W-1:0]   x,           // 4 activations x W trits
    input  [2*A-1:0]   acc_in,
    output [2*A-1:0]   acc_out
);
    localparam PAD = 2*(A-W);
    wire [2*W-1:0] p [0:3];
    wire [2*A-1:0] s [0:4];
    assign s[0] = acc_in;

    genvar k;
    generate
        for (k = 0; k < 4; k = k + 1) begin : lane
            trit_scale #(.N(W)) mul (.w(w[2*k+1:2*k]), .x(x[2*W*k +: 2*W]), .y(p[k]));
            wire [1:0] unused_carry;
            tadd #(.N(A)) add (.a(s[k]), .b({{PAD{1'b0}}, p[k]}), .cin(2'b00),
                               .sum(s[k+1]), .cout(unused_carry));
        end
    endgenerate

    assign acc_out = s[4];
endmodule

// L-lane dot product, the reference for bigger units (BitNet-style layers):
//   acc_out = acc_in + w0*x0 + ... + w(L-1)*x(L-1)
// Same method as tmac_chain: add the products one after another.
module tdot_chain #(parameter L = 16, parameter W = 4, parameter A = 12) (
    input  [2*L-1:0]     w,         // L weights x 2 bits, w0 in the low bits
    input  [2*W*L-1:0]   x,         // L activations x W trits, x0 in the low bits
    input  [2*A-1:0]     acc_in,
    output [2*A-1:0]     acc_out
);
    localparam PAD = 2*(A-W);
    wire [2*A-1:0] s [0:L];
    assign s[0] = acc_in;

    genvar k;
    generate
        for (k = 0; k < L; k = k + 1) begin : lane
            wire [2*W-1:0] p;
            wire [1:0] unused_carry;
            trit_scale #(.N(W)) mul (.w(w[2*k+1:2*k]), .x(x[2*W*k +: 2*W]), .y(p));
            tadd #(.N(A)) add (.a(s[k]), .b({{PAD{1'b0}}, p}), .cin(2'b00),
                               .sum(s[k+1]), .cout(unused_carry));
        end
    endgenerate

    assign acc_out = s[L];
endmodule

// M-row tile: M dot products over the SAME L activations, a slice of one BitNet layer:
//   acc_out[m] = acc_in[m] + w[m][0]*x0 + ... + w[m][L-1]*x(L-1),   m = 0 .. M-1
// Weight w[m][k] is the trit at w[2*(m*L+k) +: 2]. Row m of acc_in / acc_out is
// [2*A*m +: 2*A]. The reference simply uses M separate tdot_chain units.
module ttile_chain #(parameter M = 4, parameter L = 16, parameter W = 4, parameter A = 12) (
    input  [2*M*L-1:0]   w,
    input  [2*W*L-1:0]   x,
    input  [2*A*M-1:0]   acc_in,
    output [2*A*M-1:0]   acc_out
);
    genvar m;
    generate
        for (m = 0; m < M; m = m + 1) begin : row
            tdot_chain #(.L(L), .W(W), .A(A)) dot (.w(w[2*L*m +: 2*L]), .x(x),
                .acc_in(acc_in[2*A*m +: 2*A]), .acc_out(acc_out[2*A*m +: 2*A]));
        end
    endgenerate
endmodule

module tmac_tree #(parameter W = 4, parameter A = 8) (
    input  [7:0]       w,
    input  [8*W-1:0]   x,
    input  [2*A-1:0]   acc_in,
    output [2*A-1:0]   acc_out
);
    localparam PAD = 2*(A-W);
    wire [2*W-1:0] p0, p1, p2, p3;
    wire [2*A-1:0] s01, s23, s, out;
    wire [1:0] c0, c1, c2, c3;

    trit_scale #(.N(W)) m0 (.w(w[1:0]), .x(x[0*2*W +: 2*W]), .y(p0));
    trit_scale #(.N(W)) m1 (.w(w[3:2]), .x(x[1*2*W +: 2*W]), .y(p1));
    trit_scale #(.N(W)) m2 (.w(w[5:4]), .x(x[2*2*W +: 2*W]), .y(p2));
`ifdef BUG_MAC
    // deliberate mistake: lane 3 uses weight w1 instead of w3
    trit_scale #(.N(W)) m3 (.w(w[3:2]), .x(x[3*2*W +: 2*W]), .y(p3));
`else
    trit_scale #(.N(W)) m3 (.w(w[7:6]), .x(x[3*2*W +: 2*W]), .y(p3));
`endif

    // pairwise adds run in parallel, then combine, then add the accumulator
    tadd #(.N(A)) a01 (.a({{PAD{1'b0}}, p0}), .b({{PAD{1'b0}}, p1}), .cin(2'b00), .sum(s01), .cout(c0));
    tadd #(.N(A)) a23 (.a({{PAD{1'b0}}, p2}), .b({{PAD{1'b0}}, p3}), .cin(2'b00), .sum(s23), .cout(c1));
    tadd #(.N(A)) aS  (.a(s01), .b(s23),       .cin(2'b00), .sum(s),   .cout(c2));
    tadd #(.N(A)) aO  (.a(acc_in), .b(s),      .cin(2'b00), .sum(out), .cout(c3));

    assign acc_out = out;
endmodule
