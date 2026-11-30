// Formal check: a solver proves these hold for EVERY possible input,
// rather than testing a list of cases.
module check (input [1:0] a, b, cin);
    wire [1:0] s_ref, c_ref, s_opt, c_opt;

    trit_adder_ref r (.a(a), .b(b), .cin(cin), .sum(s_ref), .cout(c_ref));
    trit_adder_opt o (.a(a), .b(b), .cin(cin), .sum(s_opt), .cout(c_opt));

    function automatic signed [3:0] val(input [1:0] t);
        val = (t == 2'b01) ? 4'sd1 : (t == 2'b10) ? -4'sd1 : 4'sd0;
    endfunction

    wire signed [3:0] lhs = val(a) + val(b) + val(cin);
    wire signed [3:0] rhs = val(c_ref) + val(c_ref) + val(c_ref) + val(s_ref);

    always @* begin
        // Only valid trits are fed in (2'b11 is never used)
        assume (a != 2'b11 && b != 2'b11 && cin != 2'b11);

        // 1. The reference does the right maths
        assert (lhs == rhs);
        assert (s_ref != 2'b11 && c_ref != 2'b11);

        // 2. The optimised version is identical to the reference
        assert (s_opt == s_ref && c_opt == c_ref);
    end
endmodule
