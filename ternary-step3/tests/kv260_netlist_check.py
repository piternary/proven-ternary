#!/usr/bin/env python3
"""The KV260 score must never come from a netlist that computes something else (14 Nov 2026).
1. The tree design through Vivado (synthesis, place, route; placer strategy Default): its
   routed netlist must match the formula in xsim (pnr.vivado.measure raises otherwise).
2. The same routed netlist checked against expected results with ONE bit flipped (input 3,
   output bit 7) must be reported as wrong at exactly that input and bit: the check really
   compares, it can't pass by accident.
About 8 minutes (one Vivado run)."""
import os, shutil, sys
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ".")
sys.path.insert(0, "pnr")
import judge, tdl, vivado

judge.use("hw16")
w, a = judge.METRIC_SIZE
L, M = judge.lanes_count(), judge.ROWS
nx, nacc = 2 * w * L, 2 * a * M
out = os.path.join("pnr", "out_vivado", "_test_kv260_check")
os.makedirs(out, exist_ok=True)
gen = os.path.join(out, "design.v")
open(gen, "w").write(tdl.compile_tdl(open("designs/hw16_tree.tdl").read(), "designs/hw16_tree.tdl",
                                     L, judge.TOP, M, True))
vec = judge.chip_vectors()
bad = 0
try:
    r = vivado.measure(gen, out, judge.LIB, judge.TOP, L, M, w, a, False, vec, log=lambda s: None,
                       directives=("Default",), keep_net=True)
    print(f"  ok    routed KV260 netlist of hw16_tree matches the formula ({r['luts']} LUTs, {r['fmax']} MHz)")
    planted = list(vec)
    planted[3] = (planted[3][0], planted[3][1] ^ (1 << 7))
    msg = vivado.simulate(out, [os.path.join(out, "net_Default.v")], nx + nacc, nacc, planted, "xsim")
    ok = bool(msg) and msg.startswith("input 3:") and "[7]" in msg
    bad += not ok
    print(f"  {'ok   ' if ok else 'WRONG'} planted wrong expected bit caught in the routed netlist"
          + ("" if ok else f": {msg}"))
except RuntimeError as e:
    bad += 1
    print(f"  WRONG KV260 flow failed: {str(e)[-600:]}")
shutil.rmtree(out, ignore_errors=True)
sys.exit(1 if bad else 0)
