module tmac_cand #(parameter W = 4, parameter A = 8) (
    input  [7:0]       w,
    input  [8*W-1:0]   x,
    input  [2*A-1:0]   acc_in,
    output [2*A-1:0]   acc_out
);
    localparam PAD = 2*(A-W);
    wire [2*W-1:0] p0, p1, p2, p3;
    wire [2*W-1:0] s01, s23;
    wire [2*A-1:0] s_temp;
    wire [1:0] c0, c1, c2;

    trit_scale #(.N(W)) m0 (.w(w[1:0]), .x(x[0*2*W +: 2*W]), .y(p0));
    trit_scale #(.N(W)) m1 (.w(w[3:2]), .x(x[1*2*W +: 2*W]), .y(p1));
    trit_scale #(.N(W)) m2 (.w(w[5:4]), .x(x[2*2*W +: 2*W]), .y(p2));
    trit_scale #(.N(W)) m3 (.w(w[7:6]), .x(x[3*2*W +: 2*W]), .y(p3));

    tadd #(.N(W)) a01 (.a({{PAD{1'b0}}, p0}), .b({{PAD{1'b0}}, p1}), .cin(2'b00), .sum(s01), .cout(c0));
    tadd #(.N(W)) a23 (.a({{PAD{1'b0}}, p2}), .b({{PAD{1'b0}}, p3}), .cin(2'b00), .sum(s23), .cout(c1));

    // Combine partial sums with carries - use W+1 width to handle carry at position W
    wire [2*(W+1)-1:0] combined_a = {{c1}, {s23}};
    wire [2*(W+1)-1:0] combined_b = {{c0}, {s01}};
    tadd #(.N(W+1)) aS (.a(combined_a), .b(combined_b), .cin(2'b00), .sum(s_temp), .cout(c2));

    tadd #(.N(A)) aO (.a(acc_in), .b(s_temp), .cin(2'b00), .sum(acc_out), .cout(c2));
endmodule
