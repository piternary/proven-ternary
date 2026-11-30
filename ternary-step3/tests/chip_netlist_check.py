#!/usr/bin/env python3
"""The chip score must never come from a netlist that computes something else.
Yosys 0.52's stock synth_ecp5 miscompiles our trit adders (cmp2lut bug, found 13 Nov 2026):
1. the stock flow's netlist of the (proven) tree design must be REJECTED by
   pnr.verify_netlist, at the first input;
2. the flow the judge uses (pnr.synth_script, without cmp2lut) must pass the same check.
About 5 minutes (two ECP5 syntheses of hw16, no place and route)."""
import os, subprocess, sys
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ".")
sys.path.insert(0, "pnr")
import judge, tdl, pnr

judge.use("hw16")
w, a = judge.METRIC_SIZE
L, M = judge.lanes_count(), judge.ROWS
nx, nacc = 2 * w * L, 2 * a * M
out = os.path.join("pnr", "out", "_test_netlist_check")
os.makedirs(out, exist_ok=True)
gen, wrap, net = (os.path.join(out, n) for n in ("design.v", "wrap.v", "net.json"))
open(gen, "w").write(tdl.compile_tdl(open("designs/hw16_tree.tdl").read(), "designs/hw16_tree.tdl",
                                     L, judge.TOP, M, True))
open(wrap, "w").write(pnr.WRAP.format(ni=nx + nacc, no=nacc, nx=nx, top=judge.TOP, w=w, a=a, clk=""))
vec = judge.chip_vectors()

bad = 0
for stock, want_ok, what in ((True, False, "stock synth_ecp5 (cmp2lut bug): wrong netlist caught"),
                             (False, True, "judge's flow (no cmp2lut): netlist matches the formula")):
    y = subprocess.run(["yosys", "-q", "-p", f"read_verilog {' '.join(judge.LIB)} {gen} {wrap}; "
                        + pnr.synth_script(net, stock)], capture_output=True, text=True, timeout=3600,
                       preexec_fn=judge._cap_memory)
    if y.returncode != 0:
        print(f"  WRONG {what}: synthesis failed\n{(y.stderr or y.stdout)[-500:]}")
        bad += 1
        continue
    r = pnr.verify_netlist(net, out, nx + nacc, nacc, vec)
    ok = (r is None) == want_ok and (want_ok or r.startswith("input 0:"))
    bad += not ok
    print(f"  {'ok   ' if ok else 'WRONG'} {what}" + ("" if ok else f"\n    {r}"))

for f in os.listdir(out):
    os.remove(os.path.join(out, f))
os.rmdir(out)
sys.exit(1 if bad else 0)
