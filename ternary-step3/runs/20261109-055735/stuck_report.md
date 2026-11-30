# Stuck report: the local model failed several times in a row

Paste this into Claude Code and ask for a review of the direction.

## Current best (delay 23, area 84)

```verilog
// Starting point for the AI loop: the step-2 tmac_tree, renamed to tmac_cand.
// Adds the four products in pairs, then adds the accumulator.
// Every adder is full accumulator width (A trits).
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

    trit_scale #(.N(W)) m0 (.w(w[1:0]), .x(x[0*2*W +: 2*W]), .y(p0));
    trit_scale #(.N(W)) m1 (.w(w[3:2]), .x(x[1*2*W +: 2*W]), .y(p1));
    trit_scale #(.N(W)) m2 (.w(w[5:4]), .x(x[2*2*W +: 2*W]), .y(p2));
    trit_scale #(.N(W)) m3 (.w(w[7:6]), .x(x[3*2*W +: 2*W]), .y(p3));

    tadd #(.N(A)) a01 (.a({{PAD{1'b0}}, p0}), .b({{PAD{1'b0}}, p1}), .cin(2'b00), .sum(s01), .cout(c0));
    tadd #(.N(A)) a23 (.a({{PAD{1'b0}}, p2}), .b({{PAD{1'b0}}, p3}), .cin(2'b00), .sum(s23), .cout(c1));
    tadd #(.N(A)) aS  (.a(s01), .b(s23), .cin(2'b00), .sum(s), .cout(c2));
    tadd #(.N(A)) aO  (.a(acc_in), .b(s), .cin(2'b00), .sum(acc_out), .cout(c3));
endmodule
```

## Failed attempt 1

```verilog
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

    trit_scale #(.N(W)) m0 (.w(w[1:0]), .x(x[0*2*W +: 2*W]), .y(p0));
    trit_scale #(.N(W)) m1 (.w(w[3:2]), .x(x[1*2*W +: 2*W]), .y(p1));
    trit_scale #(.N(W)) m2 (.w(w[5:4]), .x(x[2*2*W +: 2*W]), .y(p2));
    trit_scale #(.N(W)) m3 (.w(w[7:6]), .x(x[3*2*W +: 2*W]), .y(p3));

    tadd #(.N(A)) a01 (.a({{PAD{1'b0}}, p0}), .b({{PAD{1'b0}}, p1}), .cin(2'b00), .sum(s01), .cout(c0));
    tadd #(.N(A)) a23 (.a({{PAD{1'b0}}, p2}), .b({{PAD{1'b0}}, p3}), .cin(2'b00), .sum(s23), .cout(c1));
    tadd #(.N(A)) aS  (.a(s01), .b(s23), .cin(2'b00), .sum(s), .cout(c2));

    // Compress the sum and carry to reduce the number of trit_add1 cells
    wire [2*A-1:0] s_compressed;
    wire [1:0] c_compressed;

    trit_add1 aS_compressed (.a(s), .b(2'b00), .cin(c2), .sum(s_compressed), .cout(c_compressed));

    // Final addition with the accumulator
    tadd #(.N(A)) aO  (.a(acc_in), .b(s_compressed), .cin(c_compressed), .sum(acc_out), .cout(c3));
endmodule

```

Verdict:

```
Compile check failed (fix these before the proof can run):
design.v:25: warning: Port 1 (a) of trit_add1 expects 2 bits, got 12.
design.v:25:        : Pruning 10 high bits of the expression.
design.v:25: warning: Port 4 (sum) of trit_add1 expects 2 bits, got 12.
design.v:25:        : Padding 10 high bits of the expression.
```

## Failed attempt 2

```verilog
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

    trit_scale #(.N(W)) m0 (.w(w[1:0]), .x(x[0*2*W +: 2*W]), .y(p0));
    trit_scale #(.N(W)) m1 (.w(w[3:2]), .x(x[1*2*W +: 2*W]), .y(p1));
    trit_scale #(.N(W)) m2 (.w(w[5:4]), .x(x[2*2*W +: 2*W]), .y(p2));
    trit_scale #(.N(W)) m3 (.w(w[7:6]), .x(x[3*2*W +: 2*W]), .y(p3));

    tadd #(.N(A)) a01 (.a({{PAD{1'b0}}, p0}), .b({{PAD{1'b0}}, p1}), .cin(2'b00), .sum(s01), .cout(c0));
    tadd #(.N(A)) a23 (.a({{PAD{1'b0}}, p2}), .b({{PAD{1'b0}}, p3}), .cin(2'b00), .sum(s23), .cout(c1));
    tadd #(.N(A)) aS  (.a(s01), .b(s23), .cin(2'b00), .sum(s), .cout(c2));

    // Compress the sum and carry to reduce the number of trit_add1 cells
    wire [1:0] s_compressed;
    wire [1:0] c_compressed;

    // Use a carry-save adder to compress the sum and carry
    trit_add1 aS_compressed (.a(s[1:0]), .b(2'b00), .cin(c2), .sum(s_compressed), .cout(c_compressed));

    // Final addition with the accumulator
    trit_add1 aO  (.a(acc_in[1:0]), .b(s_compressed), .cin(c_compressed), .sum(acc_out[1:0]), .cout(c3));

    // Shift the result to the left to match the full 2*A-bit width
    assign acc_out[2*A-1:2] = acc_in[2*A-3:0];
endmodule

```

Verdict:

```
STRUCTURAL PROOF: FAILED - counterexample:
         w0 = 1
         w1 = 1
         w2 = 0
         w3 = 1
         x0 = -2
         x1 = 3
         x2 = 2
         x3 = 4
     acc_in = 227
  chain_out = 232
   tree_out = -47
```

## Failed attempt 3

```verilog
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

    trit_scale #(.N(W)) m0 (.w(w[1:0]), .x(x[0*2*W +: 2*W]), .y(p0));
    trit_scale #(.N(W)) m1 (.w(w[3:2]), .x(x[1*2*W +: 2*W]), .y(p1));
    trit_scale #(.N(W)) m2 (.w(w[5:4]), .x(x[2*2*W +: 2*W]), .y(p2));
    trit_scale #(.N(W)) m3 (.w(w[7:6]), .x(x[3*2*W +: 2*W]), .y(p3));

    tadd #(.N(A)) a01 (.a({{PAD{1'b0}}, p0}), .b({{PAD{1'b0}}, p1}), .cin(2'b00), .sum(s01), .cout(c0));
    tadd #(.N(A)) a23 (.a({{PAD{1'b0}}, p2}), .b({{PAD{1'b0}}, p3}), .cin(2'b00), .sum(s23), .cout(c1));
    tadd #(.N(A)) aS  (.a(s01), .b(s23), .cin(2'b00), .sum(s), .cout(c2));

    // Compress the sum and carry using multiple trit_add1 blocks
    wire [1:0] s_compressed;
    wire [1:0] c_compressed;

    trit_add1 aS_compressed1 (.a(s[1:0]), .b(2'b00), .cin(c2), .sum(s_compressed), .cout(c_compressed));

    // Final addition with the accumulator
    trit_add1 aO  (.a(acc_in[1:0]), .b(s_compressed), .cin(c_compressed), .sum(acc_out[1:0]), .cout(c3));

    // Shift the result to the left to match the full 2*A-bit width
    assign acc_out[2*A-1:2] = acc_in[2*A-3:0];
endmodule

```

Verdict:

```
STRUCTURAL PROOF: FAILED - counterexample:
         w0 = 1
         w1 = 1
         w2 = 0
         w3 = 1
         x0 = -2
         x1 = 3
         x2 = 2
         x3 = 4
     acc_in = 227
  chain_out = 232
   tree_out = -47
```

## Failed attempt 4

```verilog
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
    wire [1:0] s_compressed;
    wire [1:0] c_compressed;

    trit_scale #(.N(W)) m0 (.w(w[1:0]), .x(x[0*2*W +: 2*W]), .y(p0));
    trit_scale #(.N(W)) m1 (.w(w[3:2]), .x(x[1*2*W +: 2*W]), .y(p1));
    trit_scale #(.N(W)) m2 (.w(w[5:4]), .x(x[2*2*W +: 2*W]), .y(p2));
    trit_scale #(.N(W)) m3 (.w(w[7:6]), .x(x[3*2*W +: 2*W]), .y(p3));

    tadd #(.N(A)) a01 (.a({{PAD{1'b0}}, p0}), .b({{PAD{1'b0}}, p1}), .cin(2'b00), .sum(s01), .cout(c0));
    tadd #(.N(A)) a23 (.a({{PAD{1'b0}}, p2}), .b({{PAD{1'b0}}, p3}), .cin(2'b00), .sum(s23), .cout(c1));
    tadd #(.N(A)) aS  (.a(s01), .b(s23), .cin(2'b00), .sum(s), .cout(c2));

    // Compress the sum and carry using multiple trit_add1 blocks
    trit_add1 aS_compressed1 (.a(s[1:0]), .b(2'b00), .cin(c2), .sum(s_compressed), .cout(c_compressed));

    // Final addition with the accumulator
    trit_add1 aO  (.a(acc_in[1:0]), .b(s_compressed), .cin(c_compressed), .sum(acc_out[1:0]), .cout(c3));

    // Shift the result to the left to match the full 2*A-bit width
    assign acc_out[2*A-1:2] = acc_in[2*A-3:0];
endmodule

```

Verdict:

```
STRUCTURAL PROOF: FAILED - counterexample:
         w0 = 1
         w1 = 1
         w2 = 0
         w3 = 1
         x0 = -2
         x1 = 3
         x2 = 2
         x3 = 4
     acc_in = 227
  chain_out = 232
   tree_out = -47
```

## Failed attempt 5

```verilog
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
    wire [1:0] s_compressed;
    wire [1:0] c_compressed;

    trit_scale #(.N(W)) m0 (.w(w[1:0]), .x(x[0*2*W +: 2*W]), .y(p0));
    trit_scale #(.N(W)) m1 (.w(w[3:2]), .x(x[1*2*W +: 2*W]), .y(p1));
    trit_scale #(.N(W)) m2 (.w(w[5:4]), .x(x[2*2*W +: 2*W]), .y(p2));
    trit_scale #(.N(W)) m3 (.w(w[7:6]), .x(x[3*2*W +: 2*W]), .y(p3));

    tadd #(.N(A)) a01 (.a({{PAD{1'b0}}, p0}), .b({{PAD{1'b0}}, p1}), .cin(2'b00), .sum(s01), .cout(c0));
    tadd #(.N(A)) a23 (.a({{PAD{1'b0}}, p2}), .b({{PAD{1'b0}}, p3}), .cin(2'b00), .sum(s23), .cout(c1));
    tadd #(.N(A)) aS  (.a(s01), .b(s23), .cin(2'b00), .sum(s), .cout(c2));

    // Compress the sum and carry using multiple trit_add1 blocks
    trit_add1 aS_compressed1 (.a(s[1:0]), .b(2'b00), .cin(c2), .sum(s_compressed), .cout(c_compressed));

    // Final addition with the accumulator
    trit_add1 aO  (.a(acc_in[1:0]), .b(s_compressed), .cin(c_compressed), .sum(acc_out[1:0]), .cout(c3));

    // Shift the result to the left to match the full 2*A-bit width
    assign acc_out[2*A-1:2] = acc_in[2*A-3:0];
endmodule

```

Verdict:

```
STRUCTURAL PROOF: FAILED - counterexample:
         w0 = 1
         w1 = 1
         w2 = 0
         w3 = 1
         x0 = -2
         x1 = 3
         x2 = 2
         x3 = 4
     acc_in = 227
  chain_out = 232
   tree_out = -47
```

