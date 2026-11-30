#!/usr/bin/env python3
"""
The AI loop: a local model proposes MAC designs, the formal prover judges them.

    python3 loop.py                         # 20 attempts with qwen2.5-coder:7b
    python3 loop.py --iters 50 --model qwen2.5-coder:7b
    python3 loop.py --seed designs/narrow_tree.v

Each attempt:
  1. The model gets the task, the rules, the current best design and its score,
     plus the verdict on its previous attempt.
  2. Its Verilog goes to judge.py, which runs the trusted step-2 prover.
  3. Proven and better -> new best. Otherwise the error or counterexample goes
     back to the model.
After --stuck failed attempts in a row, the loop writes stuck_report.md (for a
Claude review) and restarts the conversation from the best design.

Everything is saved in runs/<date-time>/: every attempt, the verdicts (log.jsonl)
and best.v. Needs the Ollama server running (ollama serve).
"""
import argparse
import datetime
import json
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.request

import judge

OLLAMA = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")

SYSTEM = """You are a hardware designer working on balanced ternary arithmetic circuits in Verilog.
Every design you write is checked by a formal proof, so it must be exactly correct.
Reply with one short paragraph explaining your idea, then the complete design in a single
```verilog code block. Nothing after the code block."""

TASK = """## Encoding
One trit = 2 bits: 2'b00 = 0, 2'b01 = +1, 2'b10 = -1 (2'b11 never used).
An N-trit number is a 2N-bit vector, least significant trit in the low 2 bits:
value = t[0] + 3*t[1] + 9*t[2] + ...  Negative numbers need no sign bit.
Widening a number: pad with zero trits on the LEFT (2'b00 per trit). No sign extension.

## The function to implement
acc_out = acc_in + w0*x0 + w1*x1 + w2*x2 + w3*x3
  w: 8 bits = 4 weight trits (w0 = w[1:0], w1 = w[3:2], w2 = w[5:4], w3 = w[7:6])
  x: 4 activations of W trits each (x0 = x[2*W-1:0], x1 = the next 2*W bits, ...)
  acc_in, acc_out: A trits. The sum is guaranteed to fit in A trits.

## Required interface (exactly this, with W and A as parameters)
module tmac_cand #(parameter W = 4, parameter A = 8) (
    input  [7:0]       w,
    input  [8*W-1:0]   x,
    input  [2*A-1:0]   acc_in,
    output [2*A-1:0]   acc_out
);

## Building blocks you may instantiate (already proven correct; do NOT redefine them)
trit_add1 (.a, .b, .cin, .sum, .cout)   all [1:0], one trit each
    a + b + cin = sum + 3*cout.  Delay 1, area 1.  Also usable as a 3-input
    carry-save compressor: three trits in, a sum trit (same position) and a carry
    trit (one position higher) out.
tadd #(.N(n)) (.a, .b, .sum [2n-1:0], .cin, .cout [1:0])
    value(a) + value(b) + cin = value(sum) + 3^n * cout.  A ripple chain of n trit_add1
    cells: area n, sum trit i is ready 1 step after trit i-1. Using cout as an extra
    top trit gives an (n+1)-trit result: {cout, sum}.
trit_mul1 (.w, .t, .y)   all [1:0]: y = w * t.  Delay 0, area 0.
trit_scale #(.N(n)) (.w [1:0], .x [2n-1:0], .y [2n-1:0]): y = w * x, n trit_mul1 cells.

## Rules (the checker rejects anything else)
- Define exactly ONE module, tmac_cand. No other modules, no `include.
- Only instantiate the blocks above. Use assign/concatenation only for wiring and
  constant zero trits. NO Verilog arithmetic (+ - * etc.), no if/case/always.
- Must work for any W >= 2 and A >= W + 3 (checked at W,A = 2,6 and 4,8 and 6,21).
  Write widths in terms of W and A. generate/for loops are allowed.
- No feedback loops: a block's output must not feed back into its own inputs.

## Score = FPGA LUTs x logic depth (lower is better), measured at W=6, A=21
Your design is synthesized to 6-input FPGA lookup tables. The score is the number of LUTs
times the longest path in LUTs. Adder cells fed only constant zeros cost nothing (they are
optimised away). As a guide: a trit_add1 cell is a few LUTs, and a carry chain of n cells
is roughly n LUT levels deep.
For reference: adding the products one by one (tmac_chain) scores 347 LUTs x 17 = 5899.

## Ideas worth trying
- Partial sums of products need far fewer than A trits.
- A trit_add1 row can compress three numbers into two (sum + shifted carry) without
  any carry ripple; only one final adder then needs to ripple.
- The final add with acc_in needs A trits, but the top part of acc_in only receives
  a single carry trit.
"""


SYSTEM_TDL = """You are a hardware designer working on balanced ternary arithmetic circuits.
You write designs in TDL, a small trit-level design language. Every design is checked by
a formal proof, so it must be exactly correct.
Reply with one short paragraph explaining your idea, then the complete program in a single
```tdl code block. Nothing after the code block.
While you reason, write every complete candidate program in its own ```tdl block. If you
run out of space before answering, your last complete ```tdl draft will be checked."""

TASK_TDL = """## The function to implement
acc_out = acc + @SUM@
All values are balanced ternary numbers (digits -1, 0, +1). The weights @WS@ are single
trits. The activations @XS@ are W trits each. acc is A trits. The result is guaranteed
to fit in A trits; if your final value is wider, its extra top trits are dropped.

## TDL: one operation per line, '#' starts a comment
    name = op(args)          arguments must be names, never nested operations
    s, k = csa(a, b, c)      the only operation with two results
    acc_out = name           exactly once: the result (acc_out = op(args) also works)
Inputs: @WS@ (1 trit each), @XS@ (W trits each), acc (A trits).
The literals 0, 1 and -1 can be used as any argument (1-trit constants).
Each name can be defined only once.

Operations. Widths are in trits and are worked out for you:
    mul(w, v)       w * v, where w is a 1-trit value          width of v          area 0
    add(a, b)       a + b, ripple-carry adder                  max(a,b) + 1        area max(a,b)
    add(a, b, c)    a + b + c, where c is a 1-trit value       max(a,b) + 1        area max(a,b)
    csa(a, b, c)    s + k = a + b + c with NO carry ripple:    s: max(a,b,c)       area max(a,b,c)
    csa(a, b)       same as csa(a, b, 0)
    sel(s, a, b, c) a if s = -1, b if s = 0, c if s = +1;     max(a,b,c)          area max(a,b,c)
                    s is a 1-trit value. Delay 1, all trits at once.
                    one row of 1-trit adders, delay 1          k: max(a,b,c) + 1
    lo(v, n)        the low n trits of v                       n                   area 0
    hi(v, n)        v without its low n trits                  width(v) - n        area 0
    shift(v, n)     v * 3^n                                    width(v) + n        area 0
    join(a, b)      a + 3^width(a) * b (b's trits above a's)   width(a) + width(b) area 0
n may use W, A, numbers, + - * and parentheses, e.g. lo(acc, W+2).

## How csa works (important)
csa does NOT give the sum. It gives two numbers whose SUM is a + b + c. You must keep
BOTH results and add them together eventually. Dropping k loses carries and is wrong.
Example: computing t = p0 + p1 + p2 + p3
    s, k = csa(p0, p1, p2)      # s + k = p0 + p1 + p2
    s2, k2 = csa(s, k, p3)      # s2 + k2 = p0 + p1 + p2 + p3
    t = add(s2, k2)             # one ripple add at the end

## Timing
add of width n is a ripple chain: output trit i is ready one step after trit i-1, so a
wide add is slow. csa and sel take 1 step for all trits at once. mul, lo, hi, shift and
join take 0.

## Carry-select (how sel beats a long ripple)
A wide add is slow because the carry must ripple all the way up. Instead, split it: add
the low part, and meanwhile compute the high part for EVERY possible incoming carry
(-1, 0, +1) in parallel. When the low part's carry c is known, pick with sel:
    low = add(a_lo, b_lo)            # n+1 trits
    low_sum = lo(low, n)
    c = hi(low, n)                   # 1-trit carry into the high part
    hm = add(a_hi, b_hi, -1)         # high part if the carry is -1
    h0 = add(a_hi, b_hi)             # ... if it is 0
    hp = add(a_hi, b_hi, 1)          # ... if it is +1
    high = sel(c, hm, h0, hp)
    r = join(low_sum, high)
Splitting into more than two blocks shortens the delay further, at the cost of area.

## Score = FPGA LUTs x logic depth (lower is better), measured at W=6, A=21
Your design is synthesized to 6-input FPGA lookup tables (like a real FPGA board). The
score is the number of LUTs times the longest path in LUTs. You also get a quick model of
the same design: delay = longest chain of 1-trit cells, area = number of 1-trit cells.
Use the model to reason, but the FPGA score decides. Adder cells fed only constant zeros
cost nothing on the FPGA (they are optimised away). Fewer LUTs and fewer levels both help.
@REF@

## Must work for any W >= 2 and A >= W + 3 (checked at W,A = 2,6 and 4,8 and 6,21)
"""

IDEAS_TDL = [
    "Add the products in a tree (pairs first) instead of one after another.",
    "Keep partial sums narrow: add the products together first, and only then add acc.",
    "Use csa to compress three values into two with no carry ripple, then a single add.",
    "Split acc with lo/hi: add the products into only the low trits of acc, then add the "
    "1-trit carry into the high trits (add(hi_part, carry)) and join the parts.",
    "Use the third argument of add (a 1-trit carry-in) to absorb a 1-trit value for free.",
    "Feed acc into a csa together with two other values, so it is absorbed without a ripple.",
    "Replace the final wide add with a carry-select adder (see 'Carry-select'): split it into "
    "a low and a high block and pick the high block with sel.",
    "Share activation-only values (sums/differences of activations, negations) across all "
    "rows, and let each row select with its weights; count the sel cost honestly.",
    "Share a different grouping: three lanes per group, or only sums (not differences).",
    "Use a carry-select adder with three or more blocks, each picked by the carry of the "
    "block below it, so no carry ripples more than a few trits.",
    "Balance the blocks of a carry-select adder: the low block should finish at about the "
    "same time as the high blocks it selects between.",
]

# When the model repeats itself, give it one concrete direction at a time.
IDEAS = [
    "Make the two pairwise adders only W trits wide (tadd #(.N(W))), and use each one's "
    "cout as an extra top trit, {cout, sum}, so the partial sum is W+1 trits.",
    "Add the two partial sums with a tadd only W+1 trits wide, not A trits.",
    "Use a generate loop of trit_add1 cells to compress three products into two numbers "
    "(sum trits at position i, carry trits at position i+1), then add those two.",
    "Split the final add: add the low trits of acc_in with a narrow tadd, then send its "
    "cout into the cin of a second tadd that handles the high trits of acc_in (b = zero trits).",
    "Use the cin input of an adder to absorb one extra trit instead of spending an adder on it.",
    "Add acc_in early (in the first adder) instead of last, and check whether the path gets shorter.",
]


def ask(model, messages, temperature, ctx, think):
    """Returns (answer, thinking). Thinking models (e.g. qwen3.5) reason first; Ollama
    returns that reasoning separately, and it counts toward the context size."""
    req_body = {"model": model, "messages": messages, "stream": False,
                "options": {"temperature": temperature, "num_ctx": ctx}}
    if think != "default":
        req_body["think"] = think == "on"
    req = urllib.request.Request(f"{OLLAMA}/api/chat", data=json.dumps(req_body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=1800) as r:
            msg = json.load(r)["message"]
            return msg.get("content", ""), msg.get("thinking", "")
    except urllib.error.URLError as e:
        sys.exit(f"Can't reach Ollama at {OLLAMA} ({e}). Start it with: ollama serve")


class Budget:
    """Token counter for paid APIs. Stops the loop before the cap is passed."""
    def __init__(self, cap):
        self.cap, self.prompt, self.completion = cap, 0, 0
        self.last_finish = ""

    def add(self, usage):
        # Billed output = everything that isn't prompt. DeepSeek counts reasoning inside
        # completion_tokens; Vertex reports it separately (completion 6 + reasoning 34 in
        # a 14 Nov 2026 test), so take total - prompt when the total is given.
        p = usage.get("prompt_tokens", 0)
        self.prompt += p
        self.completion += (usage["total_tokens"] - p if "total_tokens" in usage
                            else usage.get("completion_tokens", 0))

    @property
    def total(self):
        return self.prompt + self.completion

    def __str__(self):
        return f"{self.total:,} tokens ({self.prompt:,} in, {self.completion:,} out)"


# --provider: API address, key variable (read from the environment, e.g. after
# `source ~/.config/deepseek.env` or `source ~/.config/gemini.env`) and default model.
PROVIDERS = {
    "deepseek": ("https://api.deepseek.com", "DEEPSEEK_API_KEY", "deepseek-flash"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "GEMINI_API_KEY", "gemini-4-hydrogen"),
    "vertex": (None, None, "google/gemini-4-hydrogen"),     # Google Cloud credit; login: ADC file
}
KEY_VAR = "DEEPSEEK_API_KEY"
ADC = os.path.expanduser("~/.config/gcloud/application_default_credentials.json")


class VertexAuth:
    """Vertex AI (Google Cloud credit): a one-hour access token from the user's
    application-default login (authorized_user file made by `gcloud auth application-default
    login`), renewed 10 minutes before it runs out. Nothing is printed or saved."""
    def __init__(self, path=ADC):
        self.c = json.load(open(path))
        if self.c.get("type") != "authorized_user":
            sys.exit(f"{path}: expected an authorized_user login file, found {self.c.get('type')}")
        self.project, self.tok, self.until = self.c["quota_project_id"], None, 0

    def __call__(self):
        if time.time() > self.until - 600:
            import urllib.parse
            d = json.load(urllib.request.urlopen(urllib.request.Request(
                "https://oauth2.googleapis.com/token", data=urllib.parse.urlencode({
                    "client_id": self.c["client_id"], "client_secret": self.c["client_secret"],
                    "refresh_token": self.c["refresh_token"], "grant_type": "refresh_token"}).encode()),
                timeout=60))
            self.tok, self.until = d["access_token"], time.time() + int(d.get("expires_in", 3600))
        return self.tok

    def base_url(self):
        return (f"https://aiplatform.googleapis.com/v1/projects/{self.project}"
                "/locations/global/endpoints/openapi")


def ask_api(base_url, key, model, messages, temperature, budget, effort=None):
    """OpenAI-compatible chat API (DeepSeek, Gemini's OpenAI endpoint, or Ollama's /v1 for testing).
    Returns (answer, reasoning). The key is only ever sent to base_url."""
    body = {"model": model, "messages": messages, "temperature": temperature, "stream": False}
    if effort:
        body["reasoning_effort"] = effort        # DeepSeek: low / high / max; Gemini: low / medium / high
    for attempt in range(4):
        token = key() if callable(key) else key          # Vertex: renewed access token
        req = urllib.request.Request(f"{base_url.rstrip('/')}/chat/completions",
                                     data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json",
                                              "Authorization": f"Bearer {token}"})
        try:
            with urllib.request.urlopen(req, timeout=1800) as r:
                data = json.load(r)
            break
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:300]
            if e.code in (401, 403):
                sys.exit(f"API rejected the key (HTTP {e.code}): {detail}\n"
                         f"Check {KEY_VAR}.")
            if e.code == 402:
                sys.exit(f"API says the account has no balance left (HTTP 402): {detail}")
            if e.code in (429, 500, 502, 503) and attempt < 3:
                print(f"      API busy (HTTP {e.code}), retrying in {20 * (attempt + 1)} s")
                time.sleep(20 * (attempt + 1))
                continue
            sys.exit(f"API error HTTP {e.code}: {detail}")
        except urllib.error.URLError as e:
            if attempt < 3:
                time.sleep(10)
                continue
            sys.exit(f"Can't reach the API at {base_url} ({e}).")
    budget.add(data.get("usage", {}))
    choice = data["choices"][0]
    budget.last_finish = choice.get("finish_reason", "")
    msg = choice["message"]
    return msg.get("content") or "", msg.get("reasoning_content") or ""


def extract_verilog(reply):
    blocks = re.findall(r"```(?:verilog|systemverilog|v)?\s*\n(.*?)```", reply, re.S)
    for b in reversed(blocks):
        if "module tmac_cand" in b:
            return b.strip() + "\n"
    if "module tmac_cand" in reply and "endmodule" in reply:   # no fences at all
        start = reply.index("module tmac_cand")
        return reply[start:reply.rindex("endmodule") + len("endmodule")] + "\n"
    return None


def extract_tdl(reply):
    blocks = re.findall(r"```[a-zA-Z]*\s*\n(.*?)```", reply, re.S)
    for b in reversed(blocks):
        if "acc_out" in b:
            return b.strip() + "\n"
    return None


def describe(m):
    if "chip_ns" in m and m.get("chip") == "kv260":
        return (f"score {judge.score(m)} (KV260 chip: {m['luts_chip']} LUTs, {m['ffs']} FFs, "
                f"{m['chip_ns']} ns clock period, max clock {m['fmax_med']:.1f} MHz; LUT6 synthesis "
                f"{m['luts']} LUTs x depth {m['lut_depth']}; model delay {m['delay']}, area {m['area']})")
    if "chip_ns" in m:
        return (f"score {judge.score(m)} (real chip: {m['cells']} logic cells x {m['chip_ns']} ns "
                f"clock period, max clock {m['fmax_med']:.1f} MHz; LUT6 synthesis {m['luts']} LUTs "
                f"x depth {m['lut_depth']}; model delay {m['delay']}, area {m['area']})")
    if m.get("chip_skipped"):
        return (f"not placed on the chip: {m['luts']} LUTs is over 1.5x the best design's "
                f"(LUT6 depth {m['lut_depth']}; model delay {m['delay']}, area {m['area']})")
    return (f"score {judge.score(m)} (FPGA {m['luts']} LUTs x depth {m['lut_depth']}; "
            f"model delay {m['delay']}, area {m['area']})")


def task_tdl(lanes, rows=None):
    """The TDL task text for a given number of lanes (and rows, for tiles)."""
    if rows and judge.HW:
        return task_hw(lanes, rows)
    if rows:
        return task_tile(lanes, rows)
    if lanes == 4:
        ref = ("For reference, the narrowest simple adder tree scores 245 LUTs x 18 = 4410 "
               "(model: delay 23, area 40).")
    else:
        ref = (f"For reference, adding the {lanes} products one after another scores 1277 LUTs "
               f"x 29 = 37033 (model: delay 36, area 336). With {lanes} lanes, how the products "
               f"are combined (trees, carry-save rows, carry-select, which widths) makes a big "
               f"difference.")
    return (TASK_TDL.replace("@SUM@", " + ".join(f"w{k}*x{k}" for k in range(min(lanes, 4)))
                             + (f" + ... + w{lanes - 1}*x{lanes - 1}" if lanes > 4 else ""))
            .replace("@WS@", f"w0..w{lanes - 1}").replace("@XS@", f"x0..x{lanes - 1}")
            .replace("@REF@", ref))


def task_hw(lanes, rows):
    """The task for a hard-wired layer: constant weights, given as a matrix."""
    C = json.load(open(judge.HW))["weights"]
    t = task_tdl(lanes)
    pic = "\n".join(f"    row {m:2}: " + "".join({-1: "-", 0: ".", 1: "+"}[v] for v in r)
                    + f"   ({sum(1 for v in r if v)} nonzero)" for m, r in enumerate(C))
    t = t.replace(
        t[t.index("## The function to implement"):t.index("## TDL:")],
        f"""## The function to implement: a HARD-WIRED layer of a real trained model
The weights are constants from BitNet b1.58 2B4T (layer 0, q_proj, rows and columns 0..{lanes - 1}).
They are baked into the hardware, so there are NO weight inputs. For every row m:
    acc_out<m> = acc<m> + sum over lanes k of C[m][k] * x<k>
with C[m][k] given below ('+' = +1, '-' = -1, '.' = 0; column k = lane k, k = 0..{lanes - 1}):
{pic}
So a '.' lane is simply left out of that row, a '+' lane is added, and a '-' lane is added
negated: neg(x<k>) is free (it only swaps wires). All rows share the activations x0..x{lanes - 1}
(W trits each); each row has its own acc<m> (A trits) and output acc_out<m>. Each result fits
in A trits; extra top trits are dropped.

""")
    t = t.replace("    acc_out = name           exactly once: the result (acc_out = op(args) also works)",
                  f"    acc_out0 = name ... acc_out{rows - 1} = name   each exactly once (acc_out0 = op(args) also works)")
    t = t.replace(f"Inputs: w0..w{lanes - 1} (1 trit each), x0..x{lanes - 1} (W trits each), acc (A trits).",
                  f"Inputs: x0..x{lanes - 1} (W trits each, shared by all rows), acc0..acc{rows - 1} (A trits). "
                  f"There are no weight inputs and no mul is needed.")
    ref_start = t.index("For reference, adding the")
    ref_end = t.index("\n\n", ref_start)
    t = t[:ref_start] + (
        "For reference: a pairwise adder tree per row plus a plain add with acc scores "
        "4956 LUTs x 20 = 99120; the same with a carry-select add with acc scores "
        "5357 x 14 = 74998 (the current best).\n"
        "## Sharing between rows: the open question\n"
        "Rows can share work: if several rows need the same partial sum (for example "
        "x2 + x7, or x3 - x9, or a sum of three lanes with the same signs), compute it ONCE and "
        "use it in every row that needs it. Look at the matrix for pairs (and larger groups) "
        "of lanes that appear together with the same relative signs in many rows. Every add "
        "you save is about 4 LUTs per trit. Note the sign trick: x_a - x_b serves rows with "
        "(+,-) and, negated with neg, rows with (-,+).") + t[ref_end:]
    if judge.CHIP:
        a, b = t.index("## Score = FPGA LUTs x logic depth"), t.index("## Sharing between rows")
        if judge.CHIP == "kv260":
            t = t[:a] + KV260_SCORE + PIPELINING + (KV260_REF if judge.PROBLEM == "hw16" else "") + t[b:]
        else:
            t = t[:a] + CHIP_SCORE + PIPELINING + CHIP_REF + t[b:]
    return t


CHIP_SCORE = """## Score = logic cells x clock period on a REAL chip (lower is better), at W=6, A=21
Your design is placed and routed on a real FPGA (Lattice ECP5-85F, open-source nextpnr),
with registers on all inputs and outputs. The score is the area (logic cells; the chip has
one flip-flop per logic cell, so pipeline registers count only through the cells they use)
times the clock period in ns (1000 / max clock in MHz), median of 5 measurements. One
design's score varies ~7-11% between measurements, so a design must beat the best by 3%.
Every synthesized netlist is also checked by simulation before it is scored.
On this chip about 2/3 of the critical path is WIRING between cells, 1/3 logic. The chip
uses 4-input LUTs: one trit adder cell needs several of them, so area matters a lot.
You also see a LUT6 synthesis (LUTs x depth) and a quick model (delay = longest chain of
1-trit cells, area = number of 1-trit cells) as guides only. Designs with more than 1.5x
the LUTs of the best are not placed (they can't win).

"""
PIPELINING = """## Pipelining: reg(v)
    reg(v)          v, one clock cycle later (a register)       width of v          area 0*
The clock period is the slowest path BETWEEN registers, so registers in the middle of the
design can raise the clock speed. Rule (checked by the prover): every path from an input
(x or acc) to acc_out must pass through the SAME number of registers, or values from
different cycles would be mixed. Example with one stage: rr = reg(row_sum), ra = reg(acc),
acc_out = add(ra, rr). (*A register uses a flip-flop that sits next to the logic cells,
so it is nearly free when the cell's logic is used anyway.)

"""
KV260_SCORE = """## Score = area x clock period on the REAL target chip (lower is better), at W=6, A=21
Your design is placed and routed by AMD Vivado on the KV260's FPGA (Zynq UltraScale+ XCK26:
6-input LUTs, 2 flip-flops per LUT), with registers on all inputs and outputs. Area =
max(LUTs, flip-flops / 2); score = area x clock period in ns (1000 / max clock in MHz),
median of 5 placer strategies (one design's score spreads 4-10% between them), so a design
must beat the best by 3%. Every routed netlist is checked by simulation before it is scored.
Long delay chains of registers are cheap here (Vivado packs them into LUT shift registers).
You also see a LUT6 synthesis (LUTs x depth) and a quick model (delay = longest chain of
1-trit cells, area = number of 1-trit cells) as guides only. Designs with more than 1.5x
the LUTs of the best are not placed (they can't win).

"""
KV260_REF = """For reference (KV260, official rules):
- The current best, score 9115 (5381 LUTs, 4762 FFs, 590 MHz, latency 7): DIGIT-SKEWED
  pipelining (it is the seed you are given). Every value is split into chunks: the low W-1
  trits, then chunks of 4 trits. Chunk i is computed one clock after chunk i-1, using the
  carry (1 trit) registered from chunk i-1, so each stage is a short add of a few trits.
  Shared signed lane pairs as below; each row's tree adds chunks the same way; the add with
  acc: acc's low part goes into the chunked add, acc's high part through sel(carry, high-1,
  high, high+1) with high-1 / high+1 computed one stage earlier. Every output is de-skewed
  (registers on the early chunks) so all rows have the same latency. Values are trimmed to
  W + ceil(log3 n) trits for a sum of n terms.
- The previous designs below were tuned BEFORE skewing (score ~12400 = old best):
- Six stages (latency 5), two designs TIED at about 12400: (a) shared signed lane pairs
  (+-xi +-xj built once, used by every row that needs them; a negated copy is free), each
  row's adder tree with a register after EVERY tree level (chained when a value crosses
  several), reg on the row sum, then the low W trits of the add with acc and acc's high part
  -1 / +1 computed alongside, then the next 3 trits with that carry and sel(carry, high-1,
  high, high+1): ~5290 LUTs, ~3880 FFs, ~427 MHz. (b) found by you in an earlier run: the
  same, but the add with acc as low W+3 trits of acc + the row sum, register the low sum and
  the 1-trit carry, then acc's high part + that carry in its own stage (no -1/+1 select):
  ~4790 LUTs, ~2800 FFs, ~385-395 MHz.
- Four stages (tree cut after depth 2; low W+3 trits of the add; acc's high trits + carry):
  ~5240 LUTs at ~285 MHz = ~18400.
- No registers: tree + carry-select add ~5450 LUTs at ~153 MHz = ~35500; plain tree + add
  ~5380 LUTs at ~145 MHz = ~37000.
Open: fewer LUTs and flip-flops at the same clock (better sharing: more rows per shared
value, sums of 3 lanes; fewer de-skew registers; smaller chunk widths only where they pay).
## Claim lines (#@claim): optional proof hints
The seed contains lines like `#@claim +x2 -x4 = p1_r5@0 + p1_r8@W-1`: "value(p1_r5) +
value(p1_r8) * 3^(W-1) = x2 - x4". The prover proves each claim and then uses it to split
the proof into small pieces; a wrong claim is simply ignored, but a design whose proof
takes too long is rejected, so keep claims correct when you change the chunks (or delete
the ones you are unsure about). Offsets may use W, A, digits, + - * ( ).
"""
CHIP_REF = """For reference (real chip, 5 measurements each):
- The current best (found by you in an earlier run): the six-stage design below, but the
  add with acc done as in four-stage designs (low W+3 trits of acc + the row sum, register
  the low sum and the 1-trit carry, then acc's high part + that carry in its own stage), no
  high-1 / high+1 select. 2923 trit registers, 11965 cells at 72.4 MHz = score 165213.
- The previous best, six stages (latency 5): shared signed lane pairs (+-xi +-xj built
  once, used by every row that needs them; a negated copy is free), then each row's adder
  tree with a register after EVERY tree level (each value crossing a level boundary gets a
  reg, chained when it crosses several), reg on the row sum; then the low W trits of the add
  with acc, and acc's high part -1 and +1 computed alongside; then the next 3 trits with
  that carry, and sel(carry, high-1, high, high+1). acc's parts get registers so every path
  crosses 5. 3355 trit registers, 12323 cells at 71.9 MHz = score 171487.\n  (Cutting registers to ~2260 dropped the clock to 49 MHz: 266585.)
- The same six stages without sharing: 13878 cells at 72.1 MHz = 192557 (sharing saves
  cells once the design is pipelined).
- Sharing + four stages (tree cut after depth 2; low W+3 trits of the add; acc's high
  trits + carry): 10387 cells at 55.4 MHz = 187496. Without sharing: 11680 cells at
  57.7 MHz = 202426.
- One register stage (reg on the row sum and acc, then the add with acc): about 310000.
- No registers: tree + carry-select add 16326 cells at 35.4 MHz = 460671; plain tree + add
  14846 cells at 30.6 MHz = 485642; a carry-save (csa) tree per row 13449 cells at
  27.0 MHz = 497747 (csa trees are slow here).
Registers are cheap on this chip (the flip-flop beside each logic cell), so cuts help.
Open: better sharing (more rows per shared value, sums of 3 lanes), fewer registers on
acc (it is only needed at the end), better-balanced stages.
"""


def task_tile(lanes, rows):
    """The task for an M-row tile: the same TDL, several outputs sharing the activations."""
    t = task_tdl(lanes)
    t = t.replace(
        t[t.index("## The function to implement"):t.index("## TDL:")],
        f"""## The function to implement: a {rows}-row tile (one slice of a BitNet layer)
For every row m = 0..{rows - 1}:
    acc_out<m> = acc<m> + w<m>_0*x0 + w<m>_1*x1 + ... + w<m>_{lanes - 1}*x{lanes - 1}
All rows use the SAME activations x0..x{lanes - 1} (W trits each). Each row has its own
weights w<m>_0..w<m>_{lanes - 1} (single trits) and its own acc<m> (A trits). Each result is
guaranteed to fit in A trits; extra top trits are dropped.

""")
    t = t.replace("    acc_out = name           exactly once: the result (acc_out = op(args) also works)",
                  f"    acc_out0 = name ... acc_out{rows - 1} = name   each exactly once (acc_out0 = op(args) also works)")
    t = t.replace(f"Inputs: w0..w{lanes - 1} (1 trit each), x0..x{lanes - 1} (W trits each), acc (A trits).",
                  f"Inputs: w0_0..w{rows - 1}_{lanes - 1} (weight of row m, lane k is w<m>_<k>; 1 trit each), "
                  f"x0..x{lanes - 1} (W trits each, shared), acc0..acc{rows - 1} (A trits).")
    ref_start = t.index("For reference, adding the")
    ref_end = t.index("\n\n", ref_start)
    t = t[:ref_start] + (
        "For reference: the plain chain per row scores 5134 LUTs x 29 = 148886; the best "
        "single-row design used once per row (no sharing) scores 3120 x 15 = 46800.\n"
        "## Sharing between rows: the open question\n"
        "Values that depend only on the activations (for example x_a + x_b, x_a - x_b, "
        "neg(x_a)) can be computed ONCE and used by every row. A row can then pick, with sel and "
        "its own weights as selectors, the right combination instead of computing it. Watch "
        "out: sel cells cost LUTs too. A straightforward version (per lane pair: share x_a+x_b "
        "and x_a-x_b; each row picks with 4 sels) scores 3529 x 16 = 56464, which is WORSE than "
        "no sharing. Whether and how sharing can pay off is exactly what to find out.\n"
        "A value chosen by a weight (sel with a weight as its first argument, or mul by a weight) "
        "must use only weights of ONE row, and that row's lanes.") + t[ref_end:]
    return t


def fresh_conversation(best_src, best_m, lang="verilog"):
    if lang == "tdl":
        return [{"role": "system", "content": SYSTEM_TDL},
                {"role": "user", "content": task_tdl(judge.lanes_count(), judge.ROWS) + "\n## Current best design (proven), score: "
                 + describe(best_m) + "\n```tdl\n" + best_src + "```\n\n"
                 "Write an improved TDL program with a lower score."}]
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": TASK + "\n## Current best design (proven), score: "
             + describe(best_m) + "\n```verilog\n" + best_src + "```\n\n"
             "Write an improved tmac_cand with a lower score."}]


def write_stuck_report(path, best_src, best_m, recent):
    with open(path, "w") as f:
        f.write("# Stuck report: the local model failed several times in a row\n\n")
        f.write("Paste this into Claude Code and ask for a review of the direction.\n\n")
        f.write(f"## Current best ({describe(best_m)})\n\n```\n{best_src}```\n\n")
        for i, (src, verdict) in enumerate(recent, 1):
            f.write(f"## Failed attempt {i}\n\n```\n{src or '(no design found)'}\n```\n\n")
            f.write(f"Verdict:\n\n```\n{verdict}\n```\n\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="default: qwen2.5-coder:7b (local), deepseek-flash (with --api)")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--problem", choices=list(judge.PROBLEMS), default="mac4",
                    help="mac4: 4-lane MAC (default); dot16: 16-lane dot product")
    ap.add_argument("--lang", choices=["tdl", "verilog"], default="tdl",
                    help="what the model writes: trit-level TDL (default) or raw Verilog")
    ap.add_argument("--seed", help="starting design (default: designs/baseline_chain.tdl "
                                   "or designs/baseline_tree.v)")
    ap.add_argument("--stuck", type=int, default=5, help="failures in a row before a stuck report")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--ctx", type=int, default=8192, help="context size in tokens (thinking models need more)")
    ap.add_argument("--api", action="store_true",
                    help="use a paid OpenAI-compatible API instead of local Ollama (see --provider). "
                         "The key is read from DEEPSEEK_API_KEY or GEMINI_API_KEY.")
    ap.add_argument("--provider", choices=list(PROVIDERS), default="deepseek",
                    help="with --api: deepseek (default), gemini (AI Studio key) or vertex (Google Cloud "
                         "credit, login file ~/.config/gcloud/application_default_credentials.json)")
    ap.add_argument("--base-url", help="API address (default: the provider's)")
    ap.add_argument("--effort", choices=["low", "medium", "high", "max"],
                    help="with --api: reasoning effort (DeepSeek: low/high/max; Gemini: low/medium/high)")
    ap.add_argument("--budget", type=int, default=1_000_000,
                    help="with --api: stop once this many tokens have been used (default 1,000,000)")
    ap.add_argument("--think", choices=["default", "on", "off"], default="default",
                    help="reasoning mode for thinking models such as qwen3.5")
    args = ap.parse_args()
    budget, api_key = Budget(args.budget), None
    global KEY_VAR
    if args.api:
        url, KEY_VAR, model = PROVIDERS[args.provider]
        args.model = args.model or model
        if args.provider == "vertex":
            KEY_VAR = f"the login in {ADC}"
            api_key = VertexAuth()
            api_key()                                    # fail now, not after the seed's judging
            url = api_key.base_url()
        else:
            api_key = os.environ.get(KEY_VAR, "").strip()
        args.base_url = args.base_url or url
        if not api_key:
            sys.exit(f"--api --provider {args.provider} needs your key in the {KEY_VAR} environment variable\n"
                     f"(source ~/.config/{args.provider}.env first). See README.md, section 'Paid API'.")
        print(f"Using the paid API at {args.base_url}, model {args.model}, "
              f"budget {args.budget:,} tokens.")
    else:
        args.model = args.model or "qwen2.5-coder:7b"
    tdl_mode = args.lang == "tdl"
    ext = ".tdl" if tdl_mode else ".v"
    judge.use(args.problem)
    if args.problem != "mac4" and not tdl_mode:
        sys.exit("Only TDL is supported for the bigger problems (use --lang tdl).")
    seed_path = args.seed or (judge.PROBLEMS[args.problem]["seed"] if tdl_mode else "designs/baseline_tree.v")
    if not seed_path.endswith(ext):
        sys.exit(f"--lang {args.lang} needs a {ext} seed, got {seed_path}")
    extract = extract_tdl if tdl_mode else extract_verilog
    ideas = IDEAS_TDL if tdl_mode else IDEAS
    no_code = ("No ```tdl block containing 'acc_out' was found." if tdl_mode else
               "No ```verilog block containing 'module tmac_cand' was found.")

    run = os.path.join("runs", datetime.datetime.now().strftime("%Y%m%d-%H%M%S"))
    os.makedirs(run)
    log = open(os.path.join(run, "log.jsonl"), "a")
    best_file = os.path.join(run, "best" + ext)

    print(f"Judging the seed design {seed_path} ...")
    seed = judge.judge(seed_path)
    if not seed["proven"]:
        sys.exit(f"The seed design doesn't pass the prover:\n{seed['message']}")
    best_src, best_m = open(seed_path).read(), seed["metrics"]
    shutil.copy(seed_path, best_file)
    print(f"Seed: {describe(best_m)}.  Model: {args.model}.  Problem: {args.problem}.  "
          f"Language: {args.lang}.  Saving to {run}/\n")

    messages = fresh_conversation(best_src, best_m, args.lang)
    fails, recent, accepted = 0, [], 0
    seen = {" ".join(best_src.split()): "the current best design"}
    # verdicts by exact program text (whitespace ignored): an identical program is the same
    # design, so its verdict is reused instead of judging it again (~20 min on the chip).
    cache = {" ".join(best_src.split()): seed}
    idea = 0
    for it in range(1, args.iters + 1):
        t0 = time.time()
        if args.api:
            if budget.total >= args.budget:
                print(f"Stopping: token budget reached ({budget}). Raise it with --budget.")
                break
            reply, thinking = ask_api(args.base_url, api_key, args.model, messages,
                                      args.temperature, budget, args.effort)
        else:
            reply, thinking = ask(args.model, messages, args.temperature, args.ctx, args.think)
        src = extract(reply)
        from_reasoning = False
        if src is None and thinking:
            # The model ran out of output while reasoning and never wrote its answer.
            # Use the last complete draft from its reasoning: safe, because the judge
            # proves every design, whatever its source.
            src = extract(thinking)
            from_reasoning = src is not None
        cand = os.path.join(run, f"attempt_{it:03d}{ext}")
        if src is None:
            verdict = {"proven": False, "stage": "format", "message": no_code}
        else:
            open(cand, "w").write(src)
            k = " ".join(src.split())
            if k in cache:
                verdict = cache[k]
                print(f"      identical to {seen.get(k, 'an earlier attempt')}: verdict reused, not judged again")
            else:
                verdict = judge.judge(cand, lut_limit=1.5 * best_m["luts"] if judge.CHIP else None)
                cache[k] = verdict
        secs = time.time() - t0

        improved = verdict["proven"] and judge.better(verdict["metrics"], best_m)
        if verdict["proven"]:
            accepted += 1
            status = "PROVEN" + (", NEW BEST" if improved else ", not better")
            status += " [from reasoning]" if from_reasoning else ""
            status += f" ({describe(verdict['metrics'])})"
        else:
            status = f"rejected at {verdict['stage']}: {verdict['message'].splitlines()[0][:90]}"
        cut = " (CUT OFF: output limit reached)" if args.api and budget.last_finish == "length" else ""
        used = f"  [{budget.total:,} tokens so far]{cut}" if args.api else ""
        print(f"[{it:3}/{args.iters}] {secs:5.0f}s  {status}{used}", flush=True)
        log.write(json.dumps({"iter": it, "seconds": round(secs, 1), "file": cand if src else None,
                              "reply": reply, "thinking": thinking,
                              "finish": budget.last_finish if args.api else None, **verdict}) + "\n")
        log.flush()

        if improved:
            seen[" ".join(src.split())] = f"attempt {it} (the current best design)"
            best_src, best_m = src, verdict["metrics"]
            shutil.copy(cand, best_file)
            fails, recent = 0, []
            messages = fresh_conversation(best_src, best_m, args.lang)
            continue
        key = " ".join(src.split()) if src else None
        repeat = seen.get(key) if key else None
        if key and not repeat:
            seen[key] = f"attempt {it}"
        if verdict["proven"]:
            fails, recent = 0, []
            tip = ideas[idea % len(ideas)]
            idea += 1
            same = (f"It is identical to {repeat}. " if repeat else
                    "It has the same score as the best, so it is essentially the same structure. "
                    if verdict["metrics"] == best_m else "")
            feedback = (f"The checker PROVED that design correct, but its score ({describe(verdict['metrics'])}) "
                        f"does not beat the best ({describe(best_m)}). {same}Do not resubmit it.\n"
                        f"Change the structure using this idea: {tip}")
        else:
            fails += 1
            recent.append((src, verdict["message"]))
            again = (f"\n\nThat program is IDENTICAL to {repeat}, which was already rejected. "
                     "Change it." if repeat else "")
            feedback = (f"The checker REJECTED that design ({verdict['stage']}):\n{verdict['message']}"
                        f"{again}\n\nFix it and send the complete corrected program.")
        if fails >= args.stuck:
            report = os.path.join(run, "stuck_report.md")
            write_stuck_report(report, best_src, best_m, recent[-args.stuck:])
            print(f"      {fails} failures in a row: wrote {report}, restarting from the best design")
            fails, recent = 0, []
            messages = fresh_conversation(best_src, best_m, args.lang)
            continue
        # keep the context short: task + last attempt + verdict
        messages = messages[:2] + [{"role": "assistant", "content": reply},
                                   {"role": "user", "content": feedback}]

    print(f"\nDone: {accepted}/{args.iters} attempts proven correct. Best: {describe(best_m)}")
    print(f"Best design: {best_file}")
    if args.api:
        print(f"API usage: {budget}")


if __name__ == "__main__":
    main()
