// Formal check for the N-trit adder, for EVERY possible input:
//   value(a) + value(b) + cin == value(sum) + 3^N * cout
module check_add #(parameter N = 6) (
    input [2*N-1:0] a, b,
    input [1:0]     cin
);
    wire [2*N-1:0] sum;
    wire [1:0]     cout;
    tadd #(.N(N)) dut (.a(a), .b(b), .cin(cin), .sum(sum), .cout(cout));

    function automatic signed [15:0] tval(input [1:0] t);
        tval = (t == 2'b01) ? 16'sd1 : (t == 2'b10) ? -16'sd1 : 16'sd0;
    endfunction
    function automatic signed [15:0] nval(input [2*N-1:0] v);   // value of N trits
        integer i;
        begin
            nval = 16'sd0;
            for (i = N-1; i >= 0; i = i - 1)
                nval = (nval <<< 1) + nval + tval(v[2*i +: 2]);
        end
    endfunction
    function automatic valid(input [2*N-1:0] v);          // no 2'b11 trits
        integer i;
        begin
            valid = 1;
            for (i = 0; i < N; i = i + 1)
                if (v[2*i +: 2] == 2'b11) valid = 0;
        end
    endfunction

    localparam signed [15:0] POW = 3 ** N;
    wire signed [15:0] carry_val = (cout == 2'b01) ? POW : (cout == 2'b10) ? -POW : 16'sd0;

    always @* begin
        assume (valid(a) && valid(b) && cin != 2'b11);
        assert (nval(a) + nval(b) + tval(cin) == nval(sum) + carry_val);
        assert (valid(sum) && cout != 2'b11);
    end
endmodule
