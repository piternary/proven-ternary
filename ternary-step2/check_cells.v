// Bit-exact proofs of the basic cells, over every input.
// Everything bigger is proven on top of these facts ("contracts"):
//   trit_add1:  a + b + cin = sum + 3*cout,     outputs are valid trits
//   trit_mul1:  y = w * t,                      output is a valid trit
//   trit_sel3:  y = a, b or c for s = -1, 0, +1, output is a valid trit
module check_cells (input [1:0] a, b, cin, w, t, s, sa, sb, sc);
    wire [1:0] sum, cout, y, ys;
    trit_add1 add (.a(a), .b(b), .cin(cin), .sum(sum), .cout(cout));
    trit_mul1 mul (.w(w), .t(t), .y(y));
    trit_sel3 sel (.s(s), .a(sa), .b(sb), .c(sc), .y(ys));

    function automatic signed [3:0] v(input [1:0] x);
        v = (x == 2'b01) ? 4'sd1 : (x == 2'b10) ? -4'sd1 : 4'sd0;
    endfunction

    always @* begin
        assume (a != 2'b11 && b != 2'b11 && cin != 2'b11 && w != 2'b11 && t != 2'b11);
        assume (s != 2'b11 && sa != 2'b11 && sb != 2'b11 && sc != 2'b11);
        assert (v(a) + v(b) + v(cin) == v(sum) + v(cout) + v(cout) + v(cout));
        assert (sum != 2'b11 && cout != 2'b11);
        assert (v(y) == v(w) * v(t));
        assert (y != 2'b11);
        assert (v(ys) == ((v(s) == -4'sd1) ? v(sa) : (v(s) == 4'sd0) ? v(sb) : v(sc)));
        assert (ys != 2'b11);
    end
endmodule
