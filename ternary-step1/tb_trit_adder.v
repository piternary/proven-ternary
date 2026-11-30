// Testbench: tries all 27 valid input combinations on both versions
// and checks the maths: a + b + cin == 3*cout + sum
`timescale 1ns/1ps
module tb;
    reg  [1:0] a, b, cin;
    wire [1:0] s_ref, c_ref, s_opt, c_opt;

    trit_adder_ref r (.a(a), .b(b), .cin(cin), .sum(s_ref), .cout(c_ref));
    trit_adder_opt o (.a(a), .b(b), .cin(cin), .sum(s_opt), .cout(c_opt));

    function integer val(input [1:0] t);
        val = (t == 2'b01) ? 1 : (t == 2'b10) ? -1 : 0;
    endfunction

    reg [1:0] codes [0:2];
    integer i, j, k, tests, errors, lhs;

    initial begin
        codes[0] = 2'b00; codes[1] = 2'b01; codes[2] = 2'b10;   // 0, +1, -1
        tests = 0; errors = 0;
        for (i = 0; i < 3; i = i + 1)
        for (j = 0; j < 3; j = j + 1)
        for (k = 0; k < 3; k = k + 1) begin
            a = codes[i]; b = codes[j]; cin = codes[k];
            #1;
            tests = tests + 1;
            lhs = val(a) + val(b) + val(cin);
            if (lhs != 3*val(c_ref) + val(s_ref)) begin
                errors = errors + 1;
                $display("REF WRONG: %0d %0d %0d -> cout=%0d sum=%0d",
                         val(a), val(b), val(cin), val(c_ref), val(s_ref));
            end
            if (lhs != 3*val(c_opt) + val(s_opt)) begin
                errors = errors + 1;
                $display("OPT WRONG: %0d %0d %0d -> cout=%0d sum=%0d",
                         val(a), val(b), val(cin), val(c_opt), val(s_opt));
            end
        end
        if (errors == 0) $display("SIMULATION PASS: %0d/%0d combinations correct", tests, tests);
        else             $display("SIMULATION FAIL: %0d errors", errors);
        $finish;
    end
endmodule
