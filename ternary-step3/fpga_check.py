#!/usr/bin/env python3
"""
Reality check for the score: synthesize designs to 6-input FPGA LUTs (like the KV260's)
with Yosys and compare LUT count and logic depth with the judge's delay x area model.

    python3 fpga_check.py                       # the dot16 reference designs
    python3 fpga_check.py runs/xxx/best.tdl ...  # any dot16 TDL files
"""
import os, re, subprocess, sys, tempfile
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ".")
import judge, tdl
judge.use("dot16")
W, A, L = 6, 21, 16
designs = sys.argv[1:] or ["designs/dot16_chain.tdl", "designs/dot16_tree.tdl", "designs/dot16_deepseek_wallace.tdl",
           "designs/dot16_deepseek_tree.tdl", "designs/dot16_carry_select.tdl"]
print(f"{'design':34} {'model delay':>11} {'model area':>10} {'model':>6} | {'LUTs':>5} {'LUT depth':>9} {'score':>7}")
for d in designs:
    v = tdl.compile_tdl(open(d).read(), d, L, "tdot_cand")
    with tempfile.TemporaryDirectory(dir=".") as t:
        t = os.path.relpath(t); f = os.path.join(t, "d.v"); open(f, "w").write(v)
        m = judge.metrics("tdot_cand", W, A, extra=[f])     # same function as the judge's score
    print(f"{os.path.basename(d):34} {m['delay']:>11} {m['area']:>10} {m['delay']*m['area']:>6} | "
          f"{m['luts']:>5} {m['lut_depth']:>9} {judge.score(m):>7}")
