# Step 3: the AI loop

A local model (qwen2.5-coder 7B on the GTX 1070, via Ollama) proposes new layouts of
the 4-lane ternary MAC. The step-2 prover checks each one against `tmac_chain`.
Only proven designs are scored, and only better ones are kept.

```
          +-------------+  Verilog  +----------------------------------+
          | local model | --------> | judge.py                         |
          |  (Ollama)   |           |  0. lint (iverilog, clear errors)|
          +-------------+           |  1. prove.py at 3 sizes  <- TRUST|
                 ^                  |  2. score: delay, then area      |
                 |                  +----------------------------------+
                 +--- counterexample / error / score ---------+
```

## Run

```
cd ternary-step3
make test                 # 19 checks: good designs accepted, bad ones rejected (~20 s)
make judge FILE=designs/narrow_tree.v
make loop                 # 20 attempts, about 30 s each
make loop ITERS=100
```

The Ollama server must be running (`ollama list` should answer). Each run saves
everything in `runs/<date-time>/`:

| File | What |
|---|---|
| `attempt_NNN.v` | every design the model wrote |
| `log.jsonl` | the model's full reply and the verdict, one line per attempt |
| `best.v` | the best proven design so far |
| `stuck_report.md` | written after 5 failures in a row: paste it to Claude for a review |

## Problems

| `--problem` | What | Starting design | Yardsticks (W=6, A=21) |
|---|---|---|---|
| `mac4` (default) | 4-lane MAC, `acc + w0*x0 + ... + w3*x3` | `baseline_chain.tdl` 2160 | narrow tree 920, **DeepSeek 858** |
| `dot16` | 16-lane dot product, as in a BitNet-style layer | `dot16_chain.tdl` 12096 | `dot16_tree.tdl` 3050, DeepSeek `dot16_deepseek_tree.tdl` 3025, carry-select `dot16_carry_select.tdl` 2030 |

**Select cell.** `trit_sel3` picks one of three trits by a select trit (a for −1, b for 0,
c for +1). It is proven bit-exactly like the other cells. In TDL it is `sel(s, a, b, c)`,
and the constants `1` and `-1` are available. It enables **carry-select adders**: the high
part of a sum is computed for every possible carry in parallel, and the low part's carry
picks the right one. That replaces a long ripple, so delay drops from 25 to 14 on dot16.

```
python3 loop.py --api --problem dot16 --iters 10 --budget 600000
python3 judge.py --problem dot16 designs/dot16_tree.tdl
```

**How 16 lanes are proven.** The 4-lane proof case-splits on every weight's sign, which
takes 3^L cases: 1 s at 4 lanes, 64 s at 8, and it never finishes at 16. So `prove.py mac
--lanes L` works in two layers:
1. **Products, checked structurally:** every product trit must come from a proven
   multiply cell wired straight to weight `w_k` and a trit of activation `x_k`.
2. **Adder network, proven by Z3 with every product trit free:**
   `acc_out = acc + sum of products` must hold for *every* product value, so it also
   holds for the real ones. This is plain linear arithmetic: 0.3 s at 16 lanes.

A failure is turned into a concrete counterexample (all weights +1, each activation
equal to its product) and re-checked on the full circuit. Every accepted design, for
either problem, also gets an **independent random simulation** in iverilog against the
formula, which shares no code with the prover. A disagreement is reported as a prover bug.

## Paid API (DeepSeek)

`--api` uses DeepSeek's pay-as-you-go API instead of the local model. The model is
`deepseek-flash` (DeepSeek-V4.1-Flash), and the address is `https://api.deepseek.com`.

**One-time setup.** Create a key at platform.deepseek.com and add credit. Then store the
key so that only you can read it. Never paste the key into a chat or a file in this
project.

```
read -rsp "DeepSeek API key: " k && printf 'export DEEPSEEK_API_KEY=%s\n' "$k" > ~/.config/deepseek.env && chmod 600 ~/.config/deepseek.env; unset k; echo
echo 'source ~/.config/deepseek.env' >> ~/.bashrc
source ~/.config/deepseek.env
```

**Run:**

```
python3 loop.py --api --iters 20                  # stops at 1,000,000 tokens by default
python3 loop.py --api --iters 50 --budget 300000  # a smaller cap
```

Each attempt uses roughly 1,500–3,000 tokens, more if the model reasons at length. The
loop shows the running total and stops *before* starting an attempt once the budget is
used. At DeepSeek's November 2026 Flash prices ($0.15–0.30 per million input tokens,
$0.60–1.20 per million output, cheaper off-peak), the default 1,000,000-token cap costs
well under $1. Check the current prices on DeepSeek's pricing page.

An invalid key stops the loop at once (HTTP 401) without using any tokens. An empty
balance stops it with HTTP 402.

## TDL: the trit-level language the model writes (default)

Small models kept getting Verilog bit widths wrong: each trit is 2 bits, and they lost
track. So by default the model writes **TDL**, which counts in trits, and `tdl.py`
compiles it to Verilog with every width worked out:

```
p0 = mul(w0, x0)        # weight x activation
p1 = mul(w1, x1)
s01 = add(p0, p1)       # one trit wider than its inputs, automatically
...
r = add(acc, s)
acc_out = r
```

Operations: `mul`, `add` (with an optional 1-trit carry-in), `csa` (carry-save: three
numbers into two, with no ripple), `lo`/`hi` (split off trits), `shift`, `join`. Run
`python3 tdl.py` for the full list. `python3 tdl.py file.tdl` prints the Verilog.

**The compiler is not trusted.** The judge lints and proves the *generated Verilog*,
exactly like hand-written Verilog. A compiler bug can only make a proof fail, never let
a wrong design through. `judge.py` accepts `.tdl` files directly.

`make loop` uses TDL and starts from `designs/baseline_chain.tdl`. For raw Verilog,
use `python3 loop.py --lang verilog`.

## The rules a design must follow

One module, `tmac_cand`, with the same ports and `W`/`A` parameters as `tmac_chain`,
built **only** from the proven blocks: `tadd`, `trit_add1`, `trit_mul1` (or
`trit_scale`). Plain wiring is allowed, but Verilog arithmetic is not. This is what
lets the fast layered proof work, and it means a design can't slip in unverified logic.

The prover rejects:
- redefining a trusted cell, or using `` `include `` (it can't swap in a fake adder)
- any logic that isn't a proven block (`Unsupported logic '$add'`)
- **combinational loops.** A loop could make the cell equations unsolvable for some
  inputs, and the proof would then pass for those inputs while checking nothing.
  Without loops, every input has exactly one solution, so the proof is real.
- a floating (unconnected) input on any block. An unconnected *output*, like `.cout()`, is fine.
- a port wired at the wrong width
- wrong results, with a counterexample

## The score

Measured at W=6, A=21 (roughly 8-bit activations and a 32-bit accumulator):

- **delay** is the longest chain of 1-trit adder cells from an input to `acc_out`. A
  `tadd` of n trits is a ripple chain of n cells. Multiply cells count as 0, because they
  are only a bit swap or a zero.
- **area** is the number of 1-trit adder cells.

| Design | Delay | Area |
|---|---|---|
| `tmac_chain` (reference) | 24 | 84 |
| `tmac_tree` / `designs/baseline_tree.v` (loop starts here) | 23 | 84 |
| `designs/narrow_tree.v` / `narrow_tree.tdl` (hand-written) | 23 | 40 |
| `designs/baseline_chain.tdl` (TDL loop starts here) | 24 | 90 |
| `designs/csa_tree.tdl` (carry-save) | 24 | 42 |

Delay can't go much below 22 with ripple adders: the top output trit depends on the
bottom input trits, and a carry moves only one trit per cell. So the real gains are in
area. A larger task, such as 16 lanes, gives the model more room.
