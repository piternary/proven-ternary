# Step 1 — Balanced ternary adder: simulate and prove

A 1-trit balanced ternary full adder (a + b + cin = 3·cout + sum), written twice:

- `trit_adder_ref` — plain arithmetic, easy to trust
- `trit_adder_opt` — a 27-entry lookup table, standing in for an "AI-optimised" rewrite

Each trit uses 2 bits: `00` = 0, `01` = +1, `10` = −1 (`11` unused).

## Files

| File | What it does |
|---|---|
| `trit_adder.v` | Both adder versions (plus a planted bug behind `-DBUG`) |
| `tb_trit_adder.v` | Simulation: tries all 27 inputs |
| `check.v` | Formal properties: maths is right, and opt == ref |
| `prove_z3.py` | Yosys turns the circuit into logic, Z3 proves it |
| `Makefile` | Shortcuts |

## Run

```
make sim     # simulation, all 27 cases
make prove   # Yosys built-in solver proof
make z3      # Z3 proof
make all     # all three
make bug     # same checks on the planted mistake: all should FAIL
             # and point to the input +1, +1, +1
make clean
```

## Why `make bug` matters

A proof that can never fail proves nothing. The bug target shows the checks
catch a single wrong entry out of 27 and give the exact failing input. That
counterexample is what gets fed back to the AI in the full loop:

AI writes design → solver checks it against the reference → counterexample back to the AI → repeat until proven.
