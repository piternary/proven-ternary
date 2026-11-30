// MUST FAIL: off by one (the last adder adds a carry-in of +1)
module tdot_cand #(parameter L = 16, parameter W = 4, parameter A = 12) (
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
            tadd #(.N(A)) add (.a(s[k]), .b({{PAD{1'b0}}, p}), .cin((k == L-1) ? 2'b01 : 2'b00),
                               .sum(s[k+1]), .cout(unused_carry));
        end
    endgenerate

    assign acc_out = s[L];
endmodule
