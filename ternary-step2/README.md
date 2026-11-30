# Step 2 — Multi-trit adder and ternary MAC unit

Building up from the 1-trit adder in step 1 to the core operation of a ternary AI model:

```
acc_out = acc_in + w0*x0 + w1*x1 + w2*x2 + w3*x3
```

The weights `w` are single trits (−1, 0, +1), as in BitNet-style models. Each trit is
2 bits: `00` = 0, `01` = +1, `10` = −1.

## Files

| File | What it is |
|---|---|
| `trit_lib.v` | The two basic cells: `trit_add1` (1-trit adder) and `trit_mul1` (weight × trit), plus `trit_scale` (weight × N-trit number) |
| `tadd_n.v` | `tadd`: N-trit adder, a chain of `trit_add1` cells |
| `tmac.v` | Two versions of the MAC: `tmac_chain` (reference, adds one after another) and `tmac_tree` (optimised, adds in pairs) |
| `tb.v` | Simulation: 20,000 random tests each on the adder and the MAC |
| `check_cells.v` | Bit-exact properties of the two cells |
| `check_add.v`, `check_mac.v` | Bit-level properties for the slow cross-check |
| `prove.py` | The compositional prover (see below) |
| `bitlevel.py` | Independent slow prover, small sizes only, for cross-checking |

## Run

```
make all          # simulation + full proof
make big          # 81-trit adder and 16x40-trit MAC, to show it scales
make crosscheck   # slow bit-level method must agree with prove.py
make bug          # three planted mistakes, one per level: all must FAIL
```

## How the proof works, and why

A single bit-level proof of the whole circuit gets roughly 10x slower per extra trit:
in testing, a 5-trit adder took 95 s and a 6-trit one did not finish. So `prove.py`
proves the circuit in layers, the way chip designers verify large designs:

1. **Cells (bit-exact).** Z3 proves the two cells over every input:
   `a + b + cin = sum + 3*cout` and `y = w * t`.
2. **Adder, from cells.** Yosys extracts how the cells are wired. Each cell is replaced
   by its proven contract, every trit becomes an integer in {−1, 0, +1}, and Z3 proves
   the adder with ordinary integer arithmetic. An 81-trit adder takes under a second.
3. **MAC, from adders.** The same idea one level up: each proven adder becomes a single
   contract, so the MAC proof works with whole numbers.

`prove.py all` runs all three levels. Running a higher level alone assumes the levels
below it, which is why `make bug` shows that `BUG_CELL` is only caught at level 1.

## Guards against hollow proofs

- **Sanity checks.** Before proving, the prover confirms that the assumptions don't
  contradict each other and that the property isn't trivially true.
- **Planted bugs.** `make bug` must fail at every level, with a counterexample.
- **Independent cross-check.** `make crosscheck` compares against the slow bit-level
  method, which shares no code with `prove.py`. They agreed on all 10 test cases.

## The MAC's one assumption

The accumulator must have room for the result. The proof assumes
`|acc_in| <= (3^A − 1)/2 − 4·(3^W − 1)/2`, so adding four products can't overflow.
If you set A too small for W, the sanity check stops with
"assumptions contradict each other". That's correct: there is no safe input.
