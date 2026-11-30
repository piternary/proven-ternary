#!/usr/bin/env python3
"""
Prove the ternary adder correct with Z3.

Yosys translates the Verilog circuit into pure logic (an SMT-LIB2 file).
Z3 then searches for ANY input that satisfies the assumptions but breaks
an assertion. If none exists ("unsat"), the design is proven correct for
every possible input. If one exists, Z3 prints it as a counterexample.

Usage:
    python3 prove_z3.py          # check the normal design
    python3 prove_z3.py --bug    # check the version with a planted mistake
"""
import os
import subprocess
import sys

import z3

BUG = "--bug" in sys.argv
SMT_FILE = "check_bug.smt2" if BUG else "check.smt2"


def to_trit(bits: int) -> str:
    return {0b00: "0", 0b01: "+1", 0b10: "-1"}.get(bits, "invalid")


YOSYS = os.environ.get("YOSYS", "yosys")

# Newer Yosys (0.36+) stores assertions as $check cells. They must be
# converted ("lowered") first, or some versions silently drop them.
help_text = subprocess.run([YOSYS, "-h", "chformal"],
                           capture_output=True, text=True).stdout
lower = "chformal -lower; " if "-lower" in help_text else ""

# 1. Turn the Verilog into logic Z3 can read
define = "-DBUG " if BUG else ""
script = (
    f"read_verilog -formal {define}trit_adder.v check.v; "
    f"prep -top check; {lower}memory_map; flatten; opt -fast; "
    f"write_smt2 -wires {SMT_FILE}"
)
subprocess.run([YOSYS, "-q", "-p", script], check=True)

base = open(SMT_FILE).read() + "\n(declare-fun s () |check_s|)\n"


def satisfiable(extra: str) -> bool:
    s = z3.Solver()
    s.from_string(base + extra)
    return s.check() == z3.sat


# 2. Sanity checks, so a hollow proof can't pass:
#    - the assertions must be able to fail when invalid inputs are allowed
#      (if they can't, they were lost in translation and proving is pointless)
#    - the assumptions must not contradict each other
if not satisfiable("(assert (not (|check_a| s)))"):
    print("SANITY CHECK FAILED: the assertions can never fail, so they were")
    print("probably dropped during translation. Any 'proof' would be meaningless.")
    sys.exit(3)
if not satisfiable("(assert (|check_u| s))"):
    print("SANITY CHECK FAILED: the assumptions contradict each other.")
    sys.exit(3)
print("Sanity checks passed: assertions are active, assumptions are consistent.")

# 3. The real question: is there an input where the assumptions hold
#    but an assertion fails?
smt = open(SMT_FILE).read()
smt += """
(declare-fun s () |check_s|)
(assert (|check_u| s))           ; assumptions hold (valid trits only)
(assert (not (|check_a| s)))     ; ...but some assertion fails
(declare-const in_a   (_ BitVec 2))
(declare-const in_b   (_ BitVec 2))
(declare-const in_cin (_ BitVec 2))
(assert (= in_a   (|check_n a| s)))
(assert (= in_b   (|check_n b| s)))
(assert (= in_cin (|check_n cin| s)))
"""

solver = z3.Solver()
solver.from_string(smt)
result = solver.check()

print(f"Design: {'WITH planted bug' if BUG else 'normal'}")
if result == z3.unsat:
    print("Z3 PROOF: SUCCESS - no input can break the design.")
    print("  - reference adder matches a + b + cin = 3*cout + sum")
    print("  - optimised lookup-table adder is identical to the reference")
    sys.exit(0)
elif result == z3.sat:
    m = solver.model()
    vals = {}
    for name in ("in_a", "in_b", "in_cin"):
        vals[name] = m.eval(z3.BitVec(name, 2), model_completion=True).as_long()
    print("Z3 PROOF: FAILED - counterexample found:")
    print(f"  a = {to_trit(vals['in_a'])},  b = {to_trit(vals['in_b'])},  "
          f"cin = {to_trit(vals['in_cin'])}")
    sys.exit(1)
else:
    print("Z3 could not decide (unknown).")
    sys.exit(2)
