#!/usr/bin/env python3
"""Check the engine's converters (engine/eng_conv.v) on EVERY possible input, in iverilog (~1 min):
  int8_to_trits: all 256 bytes; each 12-bit result must equal eng_data's own encoding of that activation
                 (the format the x memory has always used and that the board has checked);
  acc_to_int:    all 3^14 = 4,782,969 valid 14-trit accumulator codes, streamed one per clock through its
                 4-stage pipeline, against an integer reference in the testbench; 400 random codes are
                 also decoded by eng_data.acc_rows on the PC; every code with an invalid trit (11) in any of
                 the 14 positions must raise `bad`.
Planted: with --plant, the reference uses 3^7 = 2186 for the high half (a wrong constant): must FAIL.
    python3 engine/conv_check.py [--plant]          (run from ternary-step3/)  Written 18 Nov 2026."""
import os, re, subprocess, sys, time
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "engine"))
import eng_data as D

TB = r"""`timescale 1ns/1ps
module tb;
    reg clk = 0;
    reg [7:0] b; wire [11:0] t;
    int8_to_trits u8 (.b(b), .t(t));
    reg [27:0] c = 0; wire signed [31:0] y; wire bad;
    acc_to_int ua (.clk(clk), .c(c), .y(y), .bad(bad));
    integer i, k, n, errs, ebad, total, v, e0, e1, e2, nrand, p;
    integer d [0:13];
    reg [27:0] cs [0:1023];
    initial begin
        for (i = 0; i < 256; i = i + 1) begin b = i; #1; $display("T8 %0d %h", i, t); end
        // all valid codes: base-3 counter over 14 digits (digit 0, 1, 2 = trit 0, +1, -1)
        for (k = 0; k < 14; k = k + 1) d[k] = 0;
        errs = 0; total = 0; e0 = 0; e1 = 0; ebad = 0;
        for (n = 0; n < 4782969 + 3; n = n + 1) begin
            if (n < 4782969) begin
                v = 0; c = 0; p = 1;
                for (k = 0; k < 14; k = k + 1) begin
                    c[2*k +: 2] = d[k] == 0 ? 2'b00 : d[k] == 1 ? 2'b01 : 2'b10;
                    v = v + (d[k] == 0 ? 0 : d[k] == 1 ? 1 : -1) * p;
                    p = p * ((k == 6) ? {k7} : 3);
                end
                k = 0;
                while (k < 14) begin d[k] = d[k] + 1; if (d[k] == 3) begin d[k] = 0; k = k + 1; end else k = 14; end
            end
            clk = 1; #1; clk = 0; #1;
            if (n >= 3) begin          // y after this edge = the code set three steps earlier (4-stage pipeline)
                total = total + 1;
                if (y !== e2) begin if (errs < 5) $display("MISMATCH y %0d want %0d", y, e2); errs = errs + 1; end
                if (bad !== 1'b0) ebad = ebad + 1;
            end
            e2 = e1; e1 = e0; e0 = v;
        end
        $display("ACC total %0d errors %0d bad_raised %0d", total, errs, ebad);
        // random codes for the PC-side decode
        $readmemh("rand.hex", cs);
        for (i = 0; i < {nrand}; i = i + 1) begin
            c = cs[i]; repeat (4) begin clk = 1; #1; clk = 0; #1; end
            $display("R %h %0d", cs[i], y);
        end
        // invalid code 11 at each position (the rest random valid)
        for (k = 0; k < 14; k = k + 1) begin
            c = cs[k]; c[2*k +: 2] = 2'b11; repeat (4) begin clk = 1; #1; clk = 0; #1; end
            $display("BAD %0d %b", k, bad);
        end
        $finish;
    end
endmodule
"""


def main():
    plant = "--plant" in sys.argv
    work = os.path.join(HERE, "engine", "sim", "conv")
    os.makedirs(work, exist_ok=True)
    rng = np.random.default_rng(5)
    nrand = 400
    vals = rng.integers(-(3 ** 14 - 1) // 2, (3 ** 14 - 1) // 2 + 1, nrand)
    vals[:4] = [(3 ** 14 - 1) // 2, -(3 ** 14 - 1) // 2, 0, -1]
    codes = [int(D.bits_to_words(D.code(D.trits(np.array([v]), 14)), 1)[0, 0]) for v in vals]
    open(os.path.join(work, "rand.hex"), "w").write("\n".join(f"{c:07x}" for c in codes) + "\n")
    open(os.path.join(work, "conv_tb.v"), "w").write(
        TB.replace("{k7}", "2186" if plant else "3").replace("{nrand}", str(nrand)))
    t0 = time.time()
    p = subprocess.run(["iverilog", "-g2005", "-o", "conv.vvp", "-s", "tb", "conv_tb.v", "../../eng_conv.v"],
                       cwd=work, capture_output=True, text=True)
    if p.returncode:
        sys.exit("iverilog failed:\n" + p.stderr[-2000:])
    out = subprocess.run(["vvp", "-n", "conv.vvp"], cwd=work, capture_output=True, text=True, timeout=1800).stdout
    ok = True
    # int8 -> trits against eng_data's encoding (a lane of x_words)
    t8 = dict((int(a), int(h, 16)) for a, h in re.findall(r"^T8 (\d+) (\w+)", out, re.M))
    want8 = {b: int(D.bits_to_words(D.code(D.trits(np.array([b - 256 if b >= 128 else b]), D.WT)), 1)[0, 0])
             for b in range(256)}
    bad8 = [b for b in range(256) if t8.get(b) != want8[b]]
    good = len(t8) == 256 and not bad8
    ok &= good
    print(f"  {'ok  ' if good else 'FAIL'}  int8 -> 6 trits: all 256 activations equal eng_data's encoding"
          + ("" if good else f" (wrong: {bad8[:5]})"))
    m = re.search(r"ACC total (\d+) errors (\d+) bad_raised (\d+)", out)
    good = bool(m) and int(m.group(1)) == 3 ** 14 and int(m.group(2)) == 0 and int(m.group(3)) == 0
    ok &= good
    print(f"  {'ok  ' if good else 'FAIL'}  14 trits -> int32: all {3 ** 14:,} valid codes exact, `bad` never raised"
          + ("" if good else f" ({m.groups() if m else out[-500:]})"))
    rr = re.findall(r"^R (\w+) (-?\d+)", out, re.M)
    got = np.array([int(v) for _, v in rr])
    acc = D.acc_rows(np.array([[int(h, 16), 0, 0, 0] for h, _ in rr], dtype=np.uint32).reshape(-1, D.AW))[::D.M]
    good = len(rr) == nrand and np.array_equal(got, vals) and np.array_equal(acc, vals)
    ok &= good
    print(f"  {'ok  ' if good else 'FAIL'}  {nrand} random codes (and the extremes +-{(3 ** 14 - 1) // 2}): "
          f"converter = eng_data.acc_rows = the value")
    bads = re.findall(r"^BAD (\d+) (\S+)", out, re.M)
    good = len(bads) == 14 and all(b == "1" for _, b in bads)
    ok &= good
    print(f"  {'ok  ' if good else 'FAIL'}  invalid trit code 11 in each of the 14 positions raises `bad`")
    print(f"CONVERTER CHECK: {'ALL PASS' if ok else 'FAILED'} ({time.time() - t0:.0f} s)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
