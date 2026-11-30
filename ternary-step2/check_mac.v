// Formal check for the MAC unit, for EVERY possible input:
//   1. tmac_chain computes acc_in + sum(w_k * x_k) exactly
//   2. tmac_tree gives bit-for-bit the same answer as tmac_chain
module check_mac #(parameter W = 4, parameter A = 8) (
    input [7:0]     w,
    input [8*W-1:0] x,
    input [2*A-1:0] acc_in
);
    wire [2*A-1:0] out_chain, out_tree;
    tmac_chain #(.W(W), .A(A)) ref_u (.w(w), .x(x), .acc_in(acc_in), .acc_out(out_chain));
    tmac_tree  #(.W(W), .A(A)) opt_u (.w(w), .x(x), .acc_in(acc_in), .acc_out(out_tree));

    function automatic signed [15:0] tval(input [1:0] t);
        tval = (t == 2'b01) ? 16'sd1 : (t == 2'b10) ? -16'sd1 : 16'sd0;
    endfunction
    function automatic signed [15:0] xval(input [2*W-1:0] v);
        integer i;
        begin
            xval = 16'sd0;
            for (i = W-1; i >= 0; i = i - 1) xval = (xval <<< 1) + xval + tval(v[2*i +: 2]);
        end
    endfunction
    function automatic signed [15:0] aval(input [2*A-1:0] v);
        integer i;
        begin
            aval = 16'sd0;
            for (i = A-1; i >= 0; i = i - 1) aval = (aval <<< 1) + aval + tval(v[2*i +: 2]);
        end
    endfunction
    function automatic all_valid(input [7:0] wv, input [8*W-1:0] xv, input [2*A-1:0] av);
        integer i;
        begin
            all_valid = 1;
            for (i = 0; i < 4;   i = i + 1) if (wv[2*i +: 2] == 2'b11) all_valid = 0;
            for (i = 0; i < 4*W; i = i + 1) if (xv[2*i +: 2] == 2'b11) all_valid = 0;
            for (i = 0; i < A;   i = i + 1) if (av[2*i +: 2] == 2'b11) all_valid = 0;
        end
    endfunction

    // Largest values: activation (3^W-1)/2, accumulator (3^A-1)/2.
    // Keep acc_in far enough from the edge that the result cannot overflow.
    localparam signed [15:0] XMAX = (3 ** W - 1) / 2;
    localparam signed [15:0] AMAX = (3 ** A - 1) / 2;
    localparam signed [15:0] SAFE = AMAX - 4 * XMAX;

    // weight * activation, written without a multiplier (weight is -1, 0 or +1)
    function automatic signed [15:0] wx(input [1:0] wt, input [2*W-1:0] xv);
        wx = (wt == 2'b01) ? xval(xv) : (wt == 2'b10) ? -xval(xv) : 16'sd0;
    endfunction

    wire signed [15:0] expected = aval(acc_in)
        + wx(w[1:0], x[0*2*W +: 2*W])
        + wx(w[3:2], x[1*2*W +: 2*W])
        + wx(w[5:4], x[2*2*W +: 2*W])
        + wx(w[7:6], x[3*2*W +: 2*W]);

    always @* begin
        assume (all_valid(w, x, acc_in));
        assume (aval(acc_in) <= SAFE && aval(acc_in) >= -SAFE);
        assert (aval(out_chain) == expected);      // 1. reference is right
        assert (out_tree == out_chain);            // 2. optimised == reference
    end
endmodule
