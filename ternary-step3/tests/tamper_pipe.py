#!/usr/bin/env python3
"""Pipeline registers (reg / trit_reg) must not open a hole in the judge.
1. A register clocked by anything but the design's clk input is rejected by the prover
   (a data-clocked register does not behave like "one cycle later").
2. A register on a problem scored by LUTs x depth is rejected: registers are free there
   and would cut the depth for nothing. (Since 14 Nov 2026 every hard-wired problem is
   chip-scored, so the test uses hw64 with its chip score switched off.)
3. The clocked simulation really checks timing: the correct pipelined design, simulated
   with the wrong latency (2 cycles instead of 1), must fail with real wrong values
   (otherwise the clocked simulation would not check timing)."""
import os, re, subprocess, sys
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ".")
import judge
import tdl

bad = 0
def result(ok, what, out=""):
    global bad
    bad += not ok
    print(f"  {'ok   ' if ok else 'WRONG'} {what}" + ("" if ok else "\n" + out[-1500:]))


judge.use("hw16")
src = open("designs/hw16_pipe.tdl").read()
good_v = tdl.compile_tdl(src, "designs/hw16_pipe.tdl", judge.lanes_count(), judge.TOP, judge.ROWS, True)
open("_tamper_pipe_good.v", "w").write(good_v)

# 1. one register clocked from a data bit
v = good_v.replace("trit_reg u (.clk(clk),", "trit_reg u (.clk(x[0]),", 1)
assert v != good_v
open("_tamper_pipe.v", "w").write(v)
p = subprocess.run([sys.executable, "../ternary-step2/prove.py", "hw", "--weights", judge.HW,
                    "--w", "2", "--a", "6", "--candidate", "_tamper_pipe.v", "--top", judge.TOP],
                   capture_output=True, text=True)
out = p.stdout + p.stderr
result(p.returncode != 0 and "clk" in out and "SUCCESS" not in out,
       "register clocked by a data bit: rejected by the prover", out)

# 2. a register on a problem scored by LUTs x depth: hw64 with its chip score switched off
judge.PROBLEMS["hw64_lut"] = dict(judge.PROBLEMS["hw64"], chip=False)
judge.use("hw64_lut")
t = open("designs/hw64_tree.tdl").read()
t2, n = re.subn(r"^acc_out0 = add\(acc0, (\w+)\)$", r"rr0 = reg(\1)\nra0 = reg(acc0)\nacc_out0 = add(ra0, rr0)",
                t, count=1, flags=re.M)
assert n == 1
open("_tamper_pipe64.tdl", "w").write(t2)
r = judge.judge("_tamper_pipe64.tdl")
result(not r["proven"] and r["stage"] == "pipeline", "reg on a LUTs x depth problem (hw64 without chip score): rejected",
       r.get("message", ""))

# 3. the simulation checks timing
judge.use("hw16")
ok1, text1 = judge.simulate("_tamper_pipe_good.v", 1)
ok2, text2 = judge.simulate("_tamper_pipe_good.v", 2)
result(ok1, "pipelined design simulated with its latency 1: correct", text1)
result(not ok2 and "SIM MISMATCH" in text2 and "design gave x" not in text2,
       "same design simulated with latency 2: wrong (real) values found", text2)

for f in ("_tamper_pipe.v", "_tamper_pipe_good.v", "_tamper_pipe64.tdl", "_tamper_pipe64.gen.v",
          "_tamper_pipe64.hints.json"):
    if os.path.exists(f):
        os.remove(f)
sys.exit(1 if bad else 0)
