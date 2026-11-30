#!/usr/bin/env python3
"""The tile prover with pipeline registers (engine cores, 18 Nov 2026) must reject wrong designs.
Starts from the generated 4x16 engine core (proven), plants one fault at a time, and requires the
prover to FAIL each one for the right reason; the unmodified core must still pass.
   1. unbalanced pipeline: one product's top trit skips its register
   2. two products swapped between rows 0 and 1 (each multiplies the other row's weight)
   3. row 3's final select with ah-1 / ah+1 swapped (wrong only when the carry is +-1)"""
import os, re, subprocess, sys
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ".")
sys.path.insert(0, "engine")
import tdl, gen_eng

src, lat = gen_eng.generate(4, 16)


def prove(text, w=2, a=6):
    v = tdl.compile_full(text, "tamper", 16, "eng_core", 4, False, True)[0]
    open("_tamper_eng.v", "w").write(v)
    p = subprocess.run([sys.executable, "../ternary-step2/prove.py", "tile", "--rows", "4", "--lanes", "16",
                        "--w", str(w), "--a", str(a), "--candidate", "_tamper_eng.v", "--top", "eng_core"],
                       capture_output=True, text=True)
    return p.returncode == 0 and "STRUCTURAL PROOF: SUCCESS" in p.stdout, p.stdout + p.stderr


def plant(text, old, new):
    assert text.count(old) == 1, old
    return text.replace(old, new)


bad = 0
def result(ok, what, out=""):
    global bad
    bad += not ok
    print(f"  {'ok   ' if ok else 'WRONG'} {what}" + ("" if ok else "\n" + out[-1500:]))


ok, out = prove(src)
result(ok and f"LATENCY={lat}" in out, f"unmodified core: proven, latency {lat}", out)
ok, out = prove(plant(src, "p2_5h_d1 = reg(p2_5h)", "p2_5h_d1 = lo(p2_5h, 1)"))
result(not ok and "Unbalanced pipeline" in out, "one register removed (row 2, lane 5): rejected as unbalanced", out)
t = plant(plant(src, "p0_3 = mul(w0_3, x3)", "p0_3 = mul(w1_3, x3)"), "p1_3 = mul(w1_3, x3)", "p1_3 = mul(w0_3, x3)")
ok, out = prove(t)
result(not ok, "products of rows 0 and 1 swapped (lane 3): rejected", out)
m = re.search(r"^z3h = sel\((\S+), (\S+), (\S+), (\S+)\)$", src, re.M)
ok, out = prove(plant(src, m.group(0), f"z3h = sel({m.group(1)}, {m.group(4)}, {m.group(3)}, {m.group(2)})"))
result(not ok and "row 3" in out, "row 3's final select swapped: rejected at row 3", out)
os.remove("_tamper_eng.v")
sys.exit(1 if bad else 0)
