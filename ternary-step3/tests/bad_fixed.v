// MUST FAIL (Yosys error): fixed widths, no W/A parameters
module tmac_cand (input [7:0] w, input [31:0] x, input [15:0] acc_in, output [15:0] acc_out);
    assign acc_out = acc_in;
endmodule
