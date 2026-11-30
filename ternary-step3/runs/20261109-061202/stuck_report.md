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
    wire [2*A-1:0] cs01, cs23, cs;

    trit_scale #(.N(W)) m0 (.w(w[1:0]), .x(x[0*2*W +: 2*W]), .y(p0));
    trit_scale #(.N(W)) m1 (.w(w[3:2]), .x(x[1*2*W +: 2*W]), .y(p1));
    trit_scale #(.N(W)) m2 (.w(w[5:4]), .x(x[2*2*W +: 2*W]), .y(p2));
    trit_scale #(.N(W)) m3 (.w(w[7:6]), .x(x[3*2*W +: 2*W]), .y(p3));

    tadd #(.N(A)) a01 (.a({{PAD{1'b0}}, p0}), .b({{PAD{1'b0}}, p1}), .cin(2'b00), .sum(s01), .cout(c0));
    tadd #(.N(A)) a23 (.a({{PAD{1'b0}}, p2}), .b({{PAD{1'b0}}, p3}), .cin(2'b00), .sum(s23), .cout(c1));
    tadd #(.N(A)) aCS01 (.a(s01), .b(c0), .cin(2'b00), .sum(cs01), .cout(c2));
    tadd #(.N(A)) aCS23 (.a(s23), .b(c1), .cin(2'b00), .sum(cs23), .cout(c3));
    tadd #(.N(A)) aCS  (.a(cs01), .b(cs23), .cin(2'b00), .sum(s), .cout(c2));
    tadd #(.N(A)) aO  (.a(acc_in), .b(s), .cin(2'b00), .sum(acc_out), .cout(c3));
endmodule

```

Verdict:

```
Compile check failed (fix these before the proof can run):
design.v:20: warning: Port 2 (b) of tadd expects 12 bits, got 2.
design.v:20:        : Padding 10 high bits of the port.
design.v:21: warning: Port 2 (b) of tadd expects 12 bits, got 2.
design.v:21:        : Padding 10 high bits of the port.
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
    wire [2*A-1:0] cs01, cs23, cs;

    trit_scale #(.N(W)) m0 (.w(w[1:0]), .x(x[0*2*W +: 2*W]), .y(p0));
    trit_scale #(.N(W)) m1 (.w(w[3:2]), .x(x[1*2*W +: 2*W]), .y(p1));
    trit_scale #(.N(W)) m2 (.w(w[5:4]), .x(x[2*2*W +: 2*W]), .y(p2));
    trit_scale #(.N(W)) m3 (.w(w[7:6]), .x(x[3*2*W +: 2*W]), .y(p3));

    tadd #(.N(A)) a01 (.a({{PAD{1'b0}}, p0}), .b({{PAD{1'b0}}, p1}), .cin(2'b00), .sum(s01), .cout(c0));
    tadd #(.N(A)) a23 (.a({{PAD{1'b0}}, p2}), .b({{PAD{1'b0}}, p3}), .cin(2'b00), .sum(s23), .cout(c1));
    tadd #(.N(A)) aCS01 (.a({{PAD{1'b0}}, s01}), .b({{PAD{1'b0}}, c0}), .cin(2'b00), .sum(cs01), .cout(c2));
    tadd #(.N(A)) aCS23 (.a({{PAD{1'b0}}, s23}), .b({{PAD{1'b0}}, c1}), .cin(2'b00), .sum(cs23), .cout(c3));
    tadd #(.N(A)) aCS  (.a({{PAD{1'b0}}, cs01}), .b({{PAD{1'b0}}, cs23}), .cin(2'b00), .sum(s), .cout(c2));
    tadd #(.N(A)) aO  (.a({{PAD{1'b0}}, acc_in}), .b({{PAD{1'b0}}, s}), .cin(2'b00), .sum(acc_out), .cout(c3));
endmodule

```

Verdict:

```
Compile check failed (fix these before the proof can run):
design.v:20: warning: Port 1 (a) of tadd expects 12 bits, got 20.
design.v:20:        : Pruning 8 high bits of the expression.
design.v:20: warning: Port 2 (b) of tadd expects 12 bits, got 10.
design.v:20:        : Padding 2 high bits of the port.
design.v:21: warning: Port 1 (a) of tadd expects 12 bits, got 20.
design.v:21:        : Pruning 8 high bits of the expression.
design.v:21: warning: Port 2 (b) of tadd expects 12 bits, got 10.
design.v:21:        : Padding 2 high bits of the port.
design.v:22: warning: Port 1 (a) of tadd expects 12 bits, got 20.
design.v:22:        : Pruning 8 high bits of the expression.
design.v:22: warning: Port 2 (b) of tadd expects 12 bits, got 20.
design.v:22:        : Pruning 8 high bits of the expression.
design.v:23: warning: Port 1 (a) of tadd expects 12 bits, got 20.
design.v:23:        : Pruning 8 high bits of the expression.
design.v:23: warning: Port 2 (b) of tadd expects 12 bits, got 20.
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

```

Verdict:

```
Compile check failed (fix these before the proof can run):
design.v:20: warning: Port 1 (a) of tadd expects 12 bits, got 20.
design.v:20:        : Pruning 8 high bits of the expression.
design.v:21: warning: Port 1 (a) of tadd expects 12 bits, got 20.
design.v:21:        : Pruning 8 high bits of the expression.
design.v:22: warning: Port 1 (a) of tadd expects 12 bits, got 20.
design.v:22:        : Pruning 8 high bits of the expression.
design.v:23: warning: Port 1 (a) of tadd expects 12 bits, got 20.
design.v:23:        : Pruning 8 high bits of the expression.
```

## Failed attempt 4

```verilog
module tmac_cand #(parameter W = 4, parameter A = 8) (
    input  [7:0]       w,           // 4 weights x 2 bits, w3 in the top bits
    input  [8*W-1:0]   x,           // 4 activations x W trits, x0 in the low bits
    input  [2*A-1:0]   acc_in,
    output [2*A-1:0]   acc_out
);
    localparam PAD = A - W;
    wire [2*W-1:0] p0, p1, p2, p3;
    wire [2*A-1:0] s01, s23, s;
    wire [1:0] c0, c1, c2, c3;

    trit_scale #(.N(W)) m0 (.w(w[1:0]), .x(x[0*2*W +: 2*W]), .y(p0));
    trit_scale #(.N(W)) m1 (.w(w[3:2]), .x(x[1*2*W +: 2*W]), .y(p1));
    trit_scale #(.N(W)) m2 (.w(w[5:4]), .x(x[2*2*W +: 2*W]), .y(p2));
    trit_scale #(.N(W)) m3 (.w(w[7:6]), .x(x[3*2*W +: 2*W]), .y(p3));

    tadd #(.N(A)) a01 (.a({{PAD{1'b0}}, p0}), .b({{2*A-2{1'b0}}, p1[1:0]}), .cin(2'b00), .sum(s01), .cout(c0));
    tadd #(.N(A)) a23 (.a({{PAD{1'b0}}, p2}), .b({{2*A-2{1'b0}}, p3[1:0]}), .cin(2'b00), .sum(s23), .cout(c1));
    tadd #(.N(A)) aS  (.a({{PAD{1'b0}}, s01}), .b({{2*A-2{1'b0}}, c0[1:0]}), .cin(2'b00), .sum(s), .cout(c2));
    tadd #(.N(A)) aO  (.a({{PAD{1'b0}}, acc_in}), .b({{2*A-2{1'b0}}, s[1:0]}), .cin(2'b00), .sum(acc_out), .cout(c3));
endmodule

```

Verdict:

```
Compile check failed (fix these before the proof can run):
design.v:17: warning: Port 1 (a) of tadd expects 12 bits, got 8.
design.v:17:        : Padding 4 high bits of the port.
design.v:18: warning: Port 1 (a) of tadd expects 12 bits, got 8.
design.v:18:        : Padding 4 high bits of the port.
design.v:19: warning: Port 1 (a) of tadd expects 12 bits, got 16.
design.v:19:        : Pruning 4 high bits of the expression.
design.v:20: warning: Port 1 (a) of tadd expects 12 bits, got 16.
design.v:20:        : Pruning 4 high bits of the expression.
```

## Failed attempt 5

```verilog
module tmac_cand #(parameter W = 4, parameter A = 8) (
    input  [7:0]       w,           // 4 weights x 2 bits, w3 in the top bits
    input  [8*W-1:0]   x,           // 4 activations x W trits, x0 in the low bits
    input  [2*A-1:0]   acc_in,
    output [2*A-1:0]   acc_out
);
    localparam PAD = A - W;
    wire [2*W-1:0] p0, p1, p2, p3;
    wire [2*A-1:0] s01, s23, s;
    wire [1:0] c0, c1, c2, c3;

    trit_scale #(.N(W)) m0 (.w(w[1:0]), .x(x[0*2*W +: 2*W]), .y(p0));
    trit_scale #(.N(W)) m1 (.w(w[3:2]), .x(x[1*2*W +: 2*W]), .y(p1));
    trit_scale #(.N(W)) m2 (.w(w[5:4]), .x(x[2*2*W +: 2*W]), .y(p2));
    trit_scale #(.N(W)) m3 (.w(w[7:6]), .x(x[3*2*W +: 2*W]), .y(p3));

    tadd #(.N(A)) a01 (.a({{PAD{1'b0}}, p0}), .b({{2*A-2{1'b0}}, p1[1:0]}), .cin(2'b00), .sum(s01), .cout(c0));
    tadd #(.N(A)) a23 (.a({{PAD{1'b0}}, p2}), .b({{2*A-2{1'b0}}, p3[1:0]}), .cin(2'b00), .sum(s23), .cout(c1));
    tadd #(.N(A)) aS  (.a({{PAD{1'b0}}, s01}), .b({{2*A-2{1'b0}}, c0[1:0]}), .cin(2'b00), .sum(s), .cout(c2));
    tadd #(.N(A)) aO  (.a({{PAD{1'b0}}, acc_in}), .b({{2*A-2{1'b0}}, s[1:0]}), .cin(2'b00), .sum(acc_out), .cout(c3));
endmodule

```

Verdict:

```
Compile check failed (fix these before the proof can run):
design.v:17: warning: Port 1 (a) of tadd expects 12 bits, got 8.
design.v:17:        : Padding 4 high bits of the port.
design.v:18: warning: Port 1 (a) of tadd expects 12 bits, got 8.
design.v:18:        : Padding 4 high bits of the port.
design.v:19: warning: Port 1 (a) of tadd expects 12 bits, got 16.
design.v:19:        : Pruning 4 high bits of the expression.
design.v:20: warning: Port 1 (a) of tadd expects 12 bits, got 16.
design.v:20:        : Pruning 4 high bits of the expression.
```

