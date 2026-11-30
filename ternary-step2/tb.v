// Simulation: random valid inputs on the 6-trit adder and the MAC
// (both versions), checked against ordinary integer arithmetic.
`timescale 1ns/1ps
module tb;
    localparam N = 6, W = 4, A = 8, RUNS = 20000;

    // ---- helpers ----
    function [1:0] rand_trit(input integer r);       // r in 0..2 -> 0, +1, -1
        rand_trit = (r == 0) ? 2'b00 : (r == 1) ? 2'b01 : 2'b10;
    endfunction
    function integer tval(input [1:0] t);
        tval = (t == 2'b01) ? 1 : (t == 2'b10) ? -1 : 0;
    endfunction

    // ---- adder ----
    reg  [2*N-1:0] a, b;  reg [1:0] cin;
    wire [2*N-1:0] sum;   wire [1:0] cout;
    tadd #(.N(N)) add_u (.a(a), .b(b), .cin(cin), .sum(sum), .cout(cout));

    // ---- MAC ----
    reg  [7:0] w;  reg [8*W-1:0] x;  reg [2*A-1:0] acc;
    wire [2*A-1:0] out_chain, out_tree;
    tmac_chain #(.W(W), .A(A)) mc (.w(w), .x(x), .acc_in(acc), .acc_out(out_chain));
    tmac_tree  #(.W(W), .A(A)) mt (.w(w), .x(x), .acc_in(acc), .acc_out(out_tree));

    integer run, i, k, va, vb, vs, vx, vacc, want, errors, safe, p3;

    // value of a trit vector (n trits)
    task automatic value(input [255:0] v, input integer n, output integer res);
        integer j;
        begin
            res = 0;
            for (j = n-1; j >= 0; j = j - 1) res = res * 3 + tval(v[2*j +: 2]);
        end
    endtask

    initial begin
        errors = 0;
        p3 = 1; for (i = 0; i < N; i = i + 1) p3 = p3 * 3;
        safe = (3**A - 1)/2 - 4*((3**W - 1)/2);

        for (run = 0; run < RUNS; run = run + 1) begin
            // adder
            for (i = 0; i < N; i = i + 1) begin
                a[2*i +: 2] = rand_trit($urandom % 3);
                b[2*i +: 2] = rand_trit($urandom % 3);
            end
            cin = rand_trit($urandom % 3);
            #1;
            value(a, N, va); value(b, N, vb); value(sum, N, vs);
            if (va + vb + tval(cin) != vs + p3 * tval(cout)) begin
                errors = errors + 1;
                if (errors < 5) $display("ADDER WRONG: %0d + %0d + %0d", va, vb, tval(cin));
            end

            // MAC (accumulator kept in the no-overflow range)
            for (k = 0; k < 4; k = k + 1) w[2*k +: 2] = rand_trit($urandom % 3);
            for (i = 0; i < 4*W; i = i + 1) x[2*i +: 2] = rand_trit($urandom % 3);
            vacc = safe + 1;
            while (vacc > safe || vacc < -safe) begin
                for (i = 0; i < A; i = i + 1) acc[2*i +: 2] = rand_trit($urandom % 3);
                value(acc, A, vacc);
            end
            #1;
            want = vacc;
            for (k = 0; k < 4; k = k + 1) begin
                value(x >> (2*W*k), W, vx);
                want = want + tval(w[2*k +: 2]) * vx;
            end
            value(out_chain, A, vs);
            if (vs != want || out_tree !== out_chain) begin
                errors = errors + 1;
                if (errors < 5) $display("MAC WRONG: expected %0d, chain %0d, tree differs: %0d",
                                         want, vs, out_tree !== out_chain);
            end
        end

        if (errors == 0) $display("SIMULATION PASS: %0d random adder + %0d random MAC tests", RUNS, RUNS);
        else             $display("SIMULATION FAIL: %0d errors", errors);
        $finish;
    end
endmodule
