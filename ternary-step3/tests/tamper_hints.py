#!/usr/bin/env python3
"""The tile prover must not trust hints: wrong hints on a CORRECT design must be rejected."""
import json, os, subprocess, sys
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ".")
import judge
judge.use("tile4x16")
r = judge.judge("designs/tile4_lut2.tdl")          # writes .gen.v and .hints.json
assert r["proven"], r["message"]
base = "designs/tile4_lut2"
h = json.load(open(base + ".hints.json"))
def edit(f):
    c = json.loads(json.dumps(h)); f(c); return c
cases = {
    "wrong lanes": edit(lambda c: c[13].update(lanes=[10, 12])),
    "wrong row": edit(lambda c: c[13].update(row=0)),
    "block left out": edit(lambda c: c.pop(0)),
    "hint on an x-only value": edit(lambda c: c[0].update(net="v_sp0")),
    "block counted twice": edit(lambda c: c.append(dict(c[0]))),
}
bad = 0
for name, hh in cases.items():
    json.dump(hh, open("_tamper.json", "w"))
    p = subprocess.run([sys.executable, "../ternary-step2/prove.py", "tile", "--rows", "4", "--lanes", "16",
                        "--w", "2", "--a", "6", "--candidate", base + ".gen.v", "--top", "ttile_cand",
                        "--hints", "_tamper.json"], capture_output=True, text=True)
    ok = p.returncode != 0
    bad += not ok
    print(f"  {'ok   ' if ok else 'WRONG'} tampered hints rejected: {name}")
os.remove("_tamper.json")
sys.exit(1 if bad else 0)
