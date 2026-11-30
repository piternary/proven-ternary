#!/usr/bin/env python3
"""
Independent cross-check: the slow, monolithic bit-level proof (like step 1),
for small sizes only. It shares no code with prove.py's structural method,
so agreement between the two is good evidence both are right.

Usage:
    python3 bitlevel.py adder 3 [BUG_ADD]
    python3 bitlevel.py mac   2 4 [BUG_MAC]     # W=2 activation trits, A=4 accumulator trits
"""
import os
import subprocess
import sys
import tempfile

import z3

YOSYS = os.environ.get("YOSYS", "yosys")
# Yosys splits commands on spaces: work from this folder with relative paths
os.chdir(os.path.dirname(os.path.abspath(__file__)))
what = sys.argv[1]
if what == "adder":
    top, params, rest = "check_add", {"N": sys.argv[2]}, sys.argv[3:]
else:
    top, params, rest = "check_mac", {"W": sys.argv[2], "A": sys.argv[3]}, sys.argv[4:]
defines = " ".join(f"-D{d}" for d in rest)

help_text = subprocess.run([YOSYS, "-h", "chformal"], capture_output=True, text=True).stdout
lower = "chformal -lower; " if "-lower" in help_text else ""
chp = " ".join(f"chparam -set {k} {v} {top};" for k, v in params.items())

with tempfile.TemporaryDirectory(dir=".") as tmp_abs:
    tmp = os.path.relpath(tmp_abs)
    smt = os.path.join(tmp, "b.smt2")
    subprocess.run([YOSYS, "-q", "-p",
        f"read_verilog -formal {defines} trit_lib.v tadd_n.v tmac.v check_add.v check_mac.v; "
        f"{chp} prep -top {top}; {lower}memory_map; flatten; opt -fast; write_smt2 -wires {smt}"],
        check=True)
    text = open(smt).read()

# chparam renames the module; find the state sort Yosys used
import re
mod = re.search(r"\(declare-sort \|(.+?)_s\| 0\)", text).group(1)
base = text + f"\n(declare-fun s () |{mod}_s|)\n"


def sat(extra):
    sv = z3.Solver()
    sv.from_string(base + extra)
    return sv.check() == z3.sat


# Sanity: the assumptions must be consistent. (That the assertions are live
# is shown by the BUG_* runs, which must FAIL - the Makefile runs both.)
if not sat(f"(assert (|{mod}_u| s))"):
    print("SANITY CHECK FAILED: the assumptions contradict each other, stopping.")
    sys.exit(3)
# Assertions must not have been dropped in translation: they must appear in the file
if text.count("yosys-smt2-assert") == 0:
    print("SANITY CHECK FAILED: no assertions survived translation, stopping.")
    sys.exit(3)
ok = not sat(f"(assert (|{mod}_u| s)) (assert (not (|{mod}_a| s)))")
label = f"{what} {' '.join(f'{k}={v}' for k, v in params.items())} {defines}".strip()
print(f"BIT-LEVEL {label}: {'SUCCESS' if ok else 'FAILED (counterexample exists)'}")
sys.exit(0 if ok else 1)
