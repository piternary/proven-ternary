#!/usr/bin/env python3
"""The hard-wired prover must not trust hints (claimed sums of activations).
1. A WRONG design whose hints claim the right answer must still be rejected.
2. A CORRECT design with damaged hints must still be proven: each damaged hint is
   reported and ignored, never used.
3. The same for multi-part chunk claims (#@claim, skewed designs from gen_hw.py skew modes):
   a wrong skewed design is rejected with honest or lying claims; damaged claims on a
   correct skewed design are ignored (including an offset that tries to run code)."""
import json, os, subprocess, sys
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, ".")
import judge
judge.use("hw16")
WEIGHTS = judge.HW
C = json.load(open(WEIGHTS))["weights"]
right0 = {str(k): v for k, v in enumerate(C[0]) if v}     # the true row-0 sum


def prove(gen_v, hints):
    json.dump(hints, open("_tamper_hw.json", "w"))
    p = subprocess.run([sys.executable, "../ternary-step2/prove.py", "hw", "--weights", WEIGHTS,
                        "--w", "2", "--a", "6", "--candidate", gen_v, "--top", "thw_cand",
                        "--hints", "_tamper_hw.json"], capture_output=True, text=True)
    return p.returncode == 0 and "STRUCTURAL PROOF: SUCCESS" in p.stdout, p.stdout + p.stderr


CLAIMS_ONLY = "--claims-only" in sys.argv     # section 3 only: no synthesis, ~1 min (regression --quick)
bad = 0
def result(ok, what, out=""):
    global bad
    bad += not ok
    print(f"  {'ok   ' if ok else 'WRONG'} {what}" + ("" if ok else "\n" + out[-1500:]))


if not CLAIMS_ONLY:
    # 1. Wrong design (row 0, lane 3 added with the wrong sign), hints claiming it is right.
    r = judge.judge("tests/bad_hw_sign.tdl")          # writes .gen.v and .hints.json
    result(not r["proven"] and "row 0 gives a wrong result" in r["message"], "wrong design, honest hints: rejected")
    h = json.load(open("tests/bad_hw_sign.hints.json"))
    root0 = h[0]["net"]
    lies = {
        "row-0 sum claimed right": [dict(x, form=right0) if x["net"] == root0 else x for x in h],
        "acc_out0 claimed right": h + [{"net": "v___out0", "form": right0}],
        "acc_out0 claimed = row-0 sum only": [{"net": "v___out0", "form": right0}],
    }
    for name, hh in lies.items():
        ok, out = prove("tests/bad_hw_sign.gen.v", hh)
        result(not ok and "row 0 gives a wrong result" in out, f"wrong design, lying hints rejected: {name}")

    # 2. Correct design, damaged hints: still proven, the damage reported and ignored.
    r = judge.judge("designs/hw16_csel.tdl")
    result(r["proven"], "correct design, honest hints: proven", r.get("message", ""))
    h = json.load(open("designs/hw16_csel.hints.json"))
    first = h[0]
    off_by_one = dict(first["form"]); k0 = next(iter(off_by_one)); off_by_one[k0] *= -1
    damaged = {
        "a coefficient flipped": [dict(first, form=off_by_one)] + h[1:],
        "acc-dependent value claimed": h + [{"net": "v_low0", "form": right0}],
        "wire that doesn't exist": h + [{"net": "v_nothing", "form": right0}],
        "lane that doesn't exist": h + [{"net": first["net"], "form": {"99": 1}}],
    }
    for name, hh in damaged.items():
        ok, out = prove("designs/hw16_csel.gen.v", hh)
        result(ok and "Ignored" in out, f"correct design, damaged hint ignored: {name}", out)

# 3. Multi-part chunk claims (17-18 Nov 2026). Compiled and proven directly (no chip run).
import tdl


def compile_hw16(src):
    v, hints = tdl.compile_full(open(src).read(), src, judge.lanes_count(), judge.TOP, judge.ROWS, True)
    gen = src[:-4] + ".gen.v"
    open(gen, "w").write(v)
    return gen, hints


gen, hs = compile_hw16("tests/bad_hw_skew_sign.tdl")
ok, out = prove(gen, hs)
result(not ok and "row 5 gives a wrong result" in out, "wrong skewed design, honest claims: rejected", out)
row5 = {str(k): v for k, v in enumerate(C[5]) if v}
ok, out = prove(gen, hs + [{"parts": [["v___out5", "0"]], "form": row5}])
result(not ok and "row 5 gives a wrong result" in out, "wrong skewed design, lying claim on row 5's output: rejected", out)
gen, hs = compile_hw16("designs/hw16_cse_skew4.tdl")
ok, out = prove(gen, hs)
result(ok and f"Hints: {len(hs)} of {len(hs)} proven" in out, "correct skewed design, honest claims: all proven and used", out)
c0 = next(x for x in hs if "parts" in x and len(x["parts"]) >= 2)
flip = dict(c0["form"]); kf = next(iter(flip)); flip[kf] *= -1
damaged = {
    "chunk offset off by one": [dict(c0, parts=[c0["parts"][0], [c0["parts"][1][0], c0["parts"][1][1] + "+1"]] + c0["parts"][2:])],
    "a chunk dropped": [dict(c0, parts=c0["parts"][:-1])],
    "a coefficient flipped": [dict(c0, form=flip)],
    "chunk that doesn't exist": [dict(c0, parts=[["v_nothing", "0"]] + c0["parts"][1:])],
    "offset that tries to run code": [dict(c0, parts=[[c0["parts"][0][0], "__import__('os').getcwd()"]] + c0["parts"][1:])],
}
for name, hh in damaged.items():
    ok, out = prove(gen, hh + hs)
    result(ok and "Ignored" in out, f"correct skewed design, damaged claim ignored: {name}", out)

os.remove("_tamper_hw.json")
sys.exit(1 if bad else 0)
