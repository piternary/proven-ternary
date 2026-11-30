// Basic balanced ternary building blocks.
// Each trit is 2 bits: 2'b00 = 0, 2'b01 = +1, 2'b10 = -1 (2'b11 unused).
// A number of N trits is a 2N-bit vector, most significant trit first:
//   value = t[N-1]*3^(N-1) + ... + t[1]*3 + t[0]

// 1-trit full adder (the reference adder from step 1)
module trit_add1 (
    input  [1:0] a, b, cin,
    output [1:0] sum, cout
);
    function automatic signed [2:0] val(input [1:0] t);
        val = (t == 2'b01) ? 3'sd1 : (t == 2'b10) ? -3'sd1 : 3'sd0;
    endfunction
    function automatic [1:0] enc(input signed [2:0] v);
        enc = (v == 3'sd1) ? 2'b01 : (v == -3'sd1) ? 2'b10 : 2'b00;
    endfunction

    wire signed [2:0] total = val(a) + val(b) + val(cin);   // -3 .. +3
    assign cout = (total >= 3'sd2) ? 2'b01 : (total <= -3'sd2) ? 2'b10 : 2'b00;
    assign sum  = enc(total - val(cout) - val(cout) - val(cout));
endmodule

// Multiply one trit by one weight trit (-1, 0 or +1).
// Balanced ternary needs no multiplier circuit:
//   w = +1 -> pass t through
//   w =  0 -> zero
//   w = -1 -> negate t, which just swaps the two bits (01 <-> 10)
module trit_mul1 (
    input  [1:0] w, t,
    output [1:0] y
);
`ifdef BUG_CELL
    // deliberate mistake: forgets to negate when w = -1
    assign y = (w == 2'b01) ? t :
               (w == 2'b10) ? t : 2'b00;
`else
    assign y = (w == 2'b01) ? t :
               (w == 2'b10) ? {t[0], t[1]} : 2'b00;
`endif
endmodule

// Multiply an N-trit number by one weight trit: one trit_mul1 per trit
module trit_scale #(parameter N = 4) (
    input  [1:0]     w,
    input  [2*N-1:0] x,
    output [2*N-1:0] y
);
    genvar i;
    generate
        for (i = 0; i < N; i = i + 1) begin : g
            trit_mul1 m (.w(w), .t(x[2*i+1:2*i]), .y(y[2*i+1:2*i]));
        end
    endgenerate
endmodule

// Select one of three trits by a select trit: the building block of carry-select adders
// (compute a result for every possible carry in parallel, then pick the right one).
//   s = -1 -> a,   s = 0 -> b,   s = +1 -> c
module trit_sel3 (
    input  [1:0] s, a, b, c,
    output [1:0] y
);
`ifdef BUG_SEL
    // deliberate mistake: the -1 and +1 choices are swapped
    assign y = (s == 2'b10) ? c : (s == 2'b01) ? a : b;
`else
    assign y = (s == 2'b10) ? a : (s == 2'b01) ? c : b;
`endif
endmodule

// 1-trit pipeline register: q takes the value of d at every rising clock edge.
// The provers treat it as a wire (q = d) and separately check that every path from an
// input to an output passes the same number of registers, so the pipelined design gives
// exactly the proven result, that many clock cycles later. No reset: the output is valid
// once the pipeline has filled (after `latency` clock cycles).
module trit_reg (
    input        clk,
    input  [1:0] d,
    output reg [1:0] q
);
    always @(posedge clk) q <= d;
endmodule
