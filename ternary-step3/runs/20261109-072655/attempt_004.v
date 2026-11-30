module tmac_cand #(parameter W = 4, parameter A = 8) (
    input  [7:0]       w,
    input  [8*W-1:0]   x,
    input  [2*A-1:0]   acc_in,
    output [2*A-1:0]   acc_out
);
    localparam PAD = 2*(A-W);

    wire [2*W-1:0] p0, p1, p2, p3;
    wire [1:0] c0, c1, c2, c3;

    trit_scale #(.N(W)) m0 (.w(w[1:0]), .x(x[0*2*W +: 2*W]), .y(p0));
    trit_scale #(.N(W)) m1 (.w(w[3:2]), .x(x[1*2*W +: 2*W]), .y(p1));
    trit_scale #(.N(W)) m2 (.w(w[5:4]), .x(x[2*2*W +: 2*W]), .y(p2));
    trit_scale #(.N(W)) m3 (.w(w[7:6]), .x(x[3*2*W +: 2*W]), .y(p3));

    tadd #(.N(A)) a01 (.a({{PAD{1'b0}}, p0}), .b({{PAD{1'b0}}, p1}), .cin(2'b00), .sum(s01), .cout(c0));
    tadd #(.N(A)) a23 (.a({{PAD{1'b0}}, p2}), .b({{PAD{1'b0}}, p3}), .cin(2'b00), .sum(s23), .cout(c1));

    wire [2*(A-1)-1:0] s;
    tadd #(.N(A-1)) aS (.a(s01[2*A-3:2]), .b(s23[2*A-3:2]), .cin(2'b00), .sum(s), .cout(c2));

    wire [2*(A-1)-1:0] sum_partial;
    tadd #(.N(A-1)) aSO (.a(s), .b({c0, c1}), .cin(2'b00), .sum(sum_partial), .cout(c3));

    wire [PAD*2-1:0] zero_acc = {{PAD{1'b0}}, {PAD{1'b0}}};
    tadd #(.N(A)) aO (.a(acc_in), .b({zero_acc, sum_partial}), .cin(2'b00), .sum(acc_out), .cout());
endmodule
