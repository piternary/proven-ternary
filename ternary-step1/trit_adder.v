// Balanced ternary full adder: a + b + cin = 3*cout + sum
//
// Each trit is stored in 2 bits:
//   2'b00 =  0
//   2'b01 = +1
//   2'b10 = -1
//   2'b11 = unused (never a valid input)
//
// Two versions of the same circuit:
//   trit_adder_ref - written as plain arithmetic, easy to read and trust
//   trit_adder_opt - a 27-entry lookup table, the kind of "optimised"
//                    rewrite an AI might produce. On an FPGA each output
//                    bit fits in one 6-input LUT.
// The proofs check that the two always agree.

module trit_adder_ref (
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

module trit_adder_opt (
    input      [1:0] a, b, cin,
    output reg [1:0] sum, cout
);
    always @* begin
        case ({a, b, cin})
            6'b000000: {cout, sum} = 4'b0000;  // +0 +0 +0 = +0
            6'b000001: {cout, sum} = 4'b0001;  // +0 +0 +1 = +1
            6'b000010: {cout, sum} = 4'b0010;  // +0 +0 -1 = -1
            6'b000100: {cout, sum} = 4'b0001;  // +0 +1 +0 = +1
            6'b000101: {cout, sum} = 4'b0110;  // +0 +1 +1 = +2
            6'b000110: {cout, sum} = 4'b0000;  // +0 +1 -1 = +0
            6'b001000: {cout, sum} = 4'b0010;  // +0 -1 +0 = -1
            6'b001001: {cout, sum} = 4'b0000;  // +0 -1 +1 = +0
            6'b001010: {cout, sum} = 4'b1001;  // +0 -1 -1 = -2
            6'b010000: {cout, sum} = 4'b0001;  // +1 +0 +0 = +1
            6'b010001: {cout, sum} = 4'b0110;  // +1 +0 +1 = +2
            6'b010010: {cout, sum} = 4'b0000;  // +1 +0 -1 = +0
            6'b010100: {cout, sum} = 4'b0110;  // +1 +1 +0 = +2
`ifdef BUG
            6'b010101: {cout, sum} = 4'b0101;  // deliberate mistake: claims +1+1+1 = +4
`else
            6'b010101: {cout, sum} = 4'b0100;  // +1 +1 +1 = +3
`endif
            6'b010110: {cout, sum} = 4'b0001;  // +1 +1 -1 = +1
            6'b011000: {cout, sum} = 4'b0000;  // +1 -1 +0 = +0
            6'b011001: {cout, sum} = 4'b0001;  // +1 -1 +1 = +1
            6'b011010: {cout, sum} = 4'b0010;  // +1 -1 -1 = -1
            6'b100000: {cout, sum} = 4'b0010;  // -1 +0 +0 = -1
            6'b100001: {cout, sum} = 4'b0000;  // -1 +0 +1 = +0
            6'b100010: {cout, sum} = 4'b1001;  // -1 +0 -1 = -2
            6'b100100: {cout, sum} = 4'b0000;  // -1 +1 +0 = +0
            6'b100101: {cout, sum} = 4'b0001;  // -1 +1 +1 = +1
            6'b100110: {cout, sum} = 4'b0010;  // -1 +1 -1 = -1
            6'b101000: {cout, sum} = 4'b1001;  // -1 -1 +0 = -2
            6'b101001: {cout, sum} = 4'b0010;  // -1 -1 +1 = -1
            6'b101010: {cout, sum} = 4'b1000;  // -1 -1 -1 = -3
            default:   {cout, sum} = 4'b0000;  // invalid input
        endcase
    end
endmodule
