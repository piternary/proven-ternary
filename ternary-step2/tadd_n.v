// N-trit balanced ternary adder: chain of N 1-trit adders (ripple carry).
//   value(a) + value(b) + cin = value(sum) + 3^N * cout
module tadd #(parameter N = 6) (
    input  [2*N-1:0] a, b,
    input  [1:0]     cin,
    output [2*N-1:0] sum,
    output [1:0]     cout
);
    wire [2*N+1:0] c;            // carry trit between stages
    assign c[1:0] = cin;

    genvar i;
    generate
        for (i = 0; i < N; i = i + 1) begin : stage
            wire [1:0] carry_in;
`ifdef BUG_ADD
            // deliberate mistake: carry into trit 3 is dropped
            assign carry_in = (i == 3) ? 2'b00 : c[2*i+1:2*i];
`else
            assign carry_in = c[2*i+1:2*i];
`endif
            trit_add1 u (
                .a(a[2*i+1:2*i]), .b(b[2*i+1:2*i]), .cin(carry_in),
                .sum(sum[2*i+1:2*i]), .cout(c[2*i+3:2*i+2])
            );
        end
    endgenerate

    assign cout = c[2*N+1:2*N];
endmodule
