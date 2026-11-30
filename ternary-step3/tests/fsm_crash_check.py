#!/usr/bin/env python3
"""Pipelined designs must synthesize (found 13 Nov 2026): Yosys 0.52's FSM_EXTRACT took the
pipeline registers of designs/hw16_cse_pipe3.tdl for state machines and segfaulted, which
would crash the judge on any similar candidate. Both flows now skip FSM extraction:
1. the LUT6 flow (judge.fpga_metrics) must finish on that design;
2. the ECP5 flow (pnr.COARSE) must not contain the fsm pass.
About 1 minute."""
import os, re, sys
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ".")
sys.path.insert(0, "pnr")
import judge, tdl, pnr

judge.use("hw16")
w, a = judge.METRIC_SIZE
bad = 0
gen = os.path.join("pnr", "out", "_test_fsm.v")
os.makedirs(os.path.dirname(gen), exist_ok=True)
src = "designs/hw16_cse_pipe3.tdl"
open(gen, "w").write(tdl.compile_tdl(open(src).read(), src, judge.lanes_count(), judge.TOP, judge.ROWS, True))
try:
    m = judge.fpga_metrics(judge.TOP, w, a, [gen])
    print(f"  ok    LUT6 synthesis of {src} finishes ({m['luts']} LUTs, depth {m['lut_depth']})")
except RuntimeError as e:
    print(f"  WRONG LUT6 synthesis of {src} failed:\n{str(e)[-400:]}")
    bad += 1
finally:
    os.remove(gen)
if re.search(r"(^|;)\s*fsm\b", pnr.COARSE):
    print("  WRONG the ECP5 flow (pnr.COARSE) still runs fsm")
    bad += 1
else:
    print("  ok    the ECP5 flow (pnr.COARSE) skips fsm")
sys.exit(1 if bad else 0)
