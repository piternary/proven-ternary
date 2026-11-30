#!/usr/bin/env python3
"""
Judge for AI-proposed MAC designs.

A candidate is a Verilog file holding one module, tmac_cand, with the same ports
and parameters as tmac_chain. The judge:

  0. Lints it with iverilog: port-width mismatches and undeclared wires are rejected
     with a clear message (a convenience for the model, not part of the proof).
  1. Proves it equal to tmac_chain (acc_in + w0*x0 + ... + w3*x3) at several sizes,
     using the trusted step-2 prover (ternary-step2/prove.py). Nothing here can
     override that verdict: the judge only runs it and reads its answer.
  2. Only if every proof passes, scores it:
       delay = longest chain of 1-trit adder cells from any input to the output
               (a tadd of N trits is a ripple chain of N cells; multiply cells
               are just a bit swap or a zero, so they count as 0)
       area  = number of 1-trit adder cells in total
       (a trit_sel3 select cell counts like an adder cell: delay 1, area 1)
     score = area x delay. Lower is better (ties: lower delay wins).

Usage:
    python3 judge.py designs/narrow_tree.v
    python3 judge.py --problem dot16 designs/dot16_chain.tdl
"""
import json
import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)                       # Yosys can't take paths with spaces: stay relative
STEP2 = os.path.relpath(os.path.join(HERE, "..", "ternary-step2"))
LIB = [os.path.join(STEP2, f) for f in ("trit_lib.v", "tadd_n.v", "tmac.v")]
PROVER = os.path.join(STEP2, "prove.py")
# The problems the loop can work on. Sizes are (activation trits W, accumulator trits A).
PROBLEMS = {
    "mac4":  {"top": "tmac_cand", "lanes": None, "refs": ["tmac_chain", "tmac_tree"],
              "seed": "designs/baseline_chain.tdl"},
    "dot16": {"top": "tdot_cand", "lanes": 16, "refs": ["tdot_chain"],
              "seed": "designs/dot16_chain.tdl"},
    "tile4x16": {"top": "ttile_cand", "lanes": 16, "rows": 4, "refs": ["ttile_chain"],
                 "seed": "designs/tile4_rows_csel.tdl"},
    # A real trained layer, hard-wired: BitNet b1.58 2B4T, layer 0 q_proj, rows/cols 0..15.
    "hw16": {"top": "thw_cand", "lanes": 16, "rows": 16, "refs": [],
             "weights": "weights/bitnet2b4t_l0_qproj_16x16.json",
             "seed": "designs/hw16_cse_skew4.tdl", "ref_tdl": ["designs/hw16_tree.tdl", "designs/hw16_csel.tdl"],
             # Official score measured on a real chip (user's choice, 12 Nov 2026): see CHIP.
             # Since 14 Nov 2026 the KV260's own FPGA (Vivado); before that the Lattice ECP5.
             "chip": "kv260"},
    # Same layer, rows/cols 0..63. A row sum of up to 64 terms needs W+4 trits, so the two
    # small proof sizes get one more accumulator trit (A > W+4 keeps carry-select possible).
    "hw64": {"top": "thw_cand", "lanes": 64, "rows": 64, "refs": [],
             "weights": "weights/bitnet2b4t_l0_qproj_64x64.json",
             "sizes": [(2, 7), (4, 9), (6, 21)], "sim_size": (4, 9),
             # Official best (18 Nov 2026) is designs/hw64_cse_skew4.tdl (149543), but at 777 KB it
             # is too large to give to an AI model; the loop's hw64 seed stays the small csel.
             "seed": "designs/hw64_csel.tdl", "ref_tdl": ["designs/hw64_tree.tdl", "designs/hw64_csel.tdl"],
             # KV260 since 14 Nov 2026 (hw64 never routed on the ECP5). One hw64 measurement
             # takes ~45 min (synthesis 27 min), so 3 placer strategies instead of 5.
             "chip": "kv260", "kv260_directives": ("Default", "Explore", "AltSpreadLogic_high")},
}
YOSYS = DEFAULT_YOSYS = "yosys"      # the synthesis tool used for the official FPGA score
# Real-chip score (problems with "chip": True): place and route on a Lattice ECP5-85F with
# nextpnr (pnr/pnr.py), score = logic cells x clock period in ns (1000 / median Fmax over
# CHIP_SEEDS). On this chip ~3/4 of the critical path is wiring, which LUTs x depth ignores.
# The LUT6 synthesis still runs first as a cheap pre-filter (see judge(lut_limit=...)).
CHIP_SEEDS = (1, 2, 3, 4, 5)         # 5 measurements: one score varies 7-11% between them
CHIP_MARGIN = 0.03                   # a chip design must beat the best by 3% to count as better
CHIP = False                         # False, "ecp5" (pnr/pnr.py) or "kv260" (pnr/vivado.py)
# KV260 (AMD XCK26, Vivado; user's choice 14 Nov 2026): area = max(CLB LUTs, design FFs / 2)
# (2 flip-flops per LUT), score = area x clock period in ns, median over placer strategies
# (pnr/vivado.py DIRECTIVES; Vivado is deterministic, so strategies play the role of seeds;
# measured spread 4-10%), clock target KV260_PERIOD (keep it below what designs reach: at
# 2.5 ns the best designs stopped near 400 MHz). Same 3% margin (CHIP_MARGIN).
KV260_PERIOD = 1.6
YOSYS_MEM = 24 * 1024 ** 3           # hard memory cap for one synthesis run (hw64 needs ~15 GB):
                                     # past it Yosys fails cleanly instead of freezing the PC


def _cap_memory():
    import resource
    _, hard = resource.getrlimit(resource.RLIMIT_AS)
    cap = YOSYS_MEM if hard == resource.RLIM_INFINITY else min(YOSYS_MEM, hard)
    resource.setrlimit(resource.RLIMIT_AS, (cap, hard))    # never above an existing limit
SIZES = DEFAULT_SIZES = [(2, 6), (4, 8), (6, 21)]
METRIC_SIZE = (6, 21)                # roughly 8-bit activations, 32-bit accumulator
SIM_SIZE, SIM_RUNS = (4, 8), 300
DEFAULT_SIM_SIZE = SIM_SIZE     # independent random simulation of accepted designs
PROBLEM, TOP, LANES, ROWS, HW = "mac4", "tmac_cand", None, None, None


def use(problem):
    """Select the problem: 'mac4' (4-lane MAC, the default) or 'dot16' (16-lane dot product)."""
    global PROBLEM, TOP, LANES, ROWS, HW
    if problem not in PROBLEMS:
        sys.exit(f"Unknown problem {problem!r}: choose from {', '.join(PROBLEMS)}")
    PROBLEM, TOP, LANES = problem, PROBLEMS[problem]["top"], PROBLEMS[problem]["lanes"]
    ROWS = PROBLEMS[problem].get("rows")
    HW = PROBLEMS[problem].get("weights")
    global SIZES, SIM_SIZE, YOSYS, CHIP
    CHIP = PROBLEMS[problem].get("chip", False)
    if CHIP is True:
        CHIP = "ecp5"
    YOSYS = PROBLEMS[problem].get("yosys", DEFAULT_YOSYS)
    SIZES = PROBLEMS[problem].get("sizes", DEFAULT_SIZES)
    SIM_SIZE = PROBLEMS[problem].get("sim_size", DEFAULT_SIM_SIZE)
    import tdl
    tdl.SIZES = SIZES                # the compiler checks widths at the same sizes


def params_set():
    """chparam settings for the current problem's modules."""
    if HW:
        return ""                    # hard-wired modules only have W and A
    return (f" -set L {LANES}" if LANES else "") + (f" -set M {ROWS}" if ROWS else "")


def lanes_count():
    return LANES or 4


LINT_REJECT = ("error", "implicit definition", "expects", "Pruning", "Padding", "Unable to bind")


def lint(cand, w, a):
    """Fast iverilog check with all warnings on. Width mismatches and undeclared wires
    are almost always mistakes, and the messages are much clearer than a counterexample.
    Returns a list of problems (empty = clean)."""
    lp = [] if HW else ([f"-P{TOP}.L={LANES}"] if LANES else []) + ([f"-P{TOP}.M={ROWS}"] if ROWS else [])
    r = subprocess.run(["iverilog", "-g2012", "-Wall", "-o", os.devnull, "-s", TOP,
                        f"-P{TOP}.W={w}", f"-P{TOP}.A={a}"] + lp + LIB[:2] + [cand],
                       capture_output=True, text=True, timeout=60)
    lines = (r.stdout + r.stderr).splitlines()
    bad = [l.replace(cand, "design.v") for l in lines if any(k in l for k in LINT_REJECT)]
    if r.returncode != 0 and not bad:
        bad = [l.replace(cand, "design.v") for l in lines[-10:]] or ["iverilog failed"]
    return bad


LAST_LATENCY = [0]          # pipeline latency reported by the last successful proof


def prove(cand, w, a, hints=None):
    """Run the trusted prover. Returns (proven, text)."""
    if HW:
        cmd = ["hw", "--weights", HW] + (["--hints", hints] if hints else [])
    elif ROWS:
        cmd = ["tile", "--rows", str(ROWS), "--lanes", str(LANES)] + (["--hints", hints] if hints else [])
    else:
        cmd = ["mac"] + (["--lanes", str(LANES)] if LANES else [])
    r = subprocess.run([sys.executable, PROVER] + cmd + ["--w", str(w), "--a", str(a),
                        "--candidate", cand, "--top", TOP],
                       capture_output=True, text=True, timeout=600)
    text = (r.stdout + r.stderr).strip()
    proven = r.returncode == 0 and "STRUCTURAL PROOF: SUCCESS" in text
    lat = re.search(r"\(LATENCY=(\d+)\)", text)
    LAST_LATENCY[0] = int(lat.group(1)) if lat else 0
    return proven, text


def netlist(top, w, a, extra=()):
    with tempfile.TemporaryDirectory(dir=".") as tmp_abs:
        out = os.path.join(os.path.relpath(tmp_abs), "net.json")
        script = (f"read_verilog {' '.join(LIB + list(extra))}; "
                  f"blackbox tadd trit_add1 trit_mul1 trit_sel3 trit_reg; "
                  f"chparam -set W {w} -set A {a}{params_set()} {top}; "
                  f"hierarchy -top {top}; "
                  f"proc; flatten; opt; opt_clean; write_json {out}")
        subprocess.run(["yosys", "-q", "-p", script], check=True, capture_output=True)
        mods = json.load(open(out))["modules"]
    # chparam renames the module: "$paramod\top\W=..." or "$paramod$<hash>\top"
    names = [m for m in mods if m == top or (m.startswith("$paramod") and
             (m.endswith(f"\\{top}") or f"\\{top}\\" in m))]
    if len(names) != 1:
        raise RuntimeError(f"could not find {top} in netlist modules {list(mods)}")
    name = names[0]
    return mods[name]


def metrics(top, w, a, extra=()):
    """Delay and area under the ripple model described at the top of this file."""
    mod = netlist(top, w, a, extra)
    arr = {}                                         # bit -> arrival time

    def t(bits):                                     # arrival of a trit (2 bits)
        return max(arr.get(b, 0) if not isinstance(b, str) else 0 for b in bits)

    def trits(bits):
        return [bits[i:i + 2] for i in range(0, len(bits), 2)]

    def put(bits, time):
        for b in bits:
            if not isinstance(b, str):
                arr[b] = time

    inputs = {b for p in mod["ports"].values() if p["direction"] == "input" for b in p["bits"]}
    outputs_of = {}
    for name, c in mod["cells"].items():
        if c["type"] in ("trit_add1", "trit_mul1", "tadd", "trit_sel3", "trit_reg"):
            outs = {"trit_add1": ("sum", "cout"), "trit_mul1": ("y",), "tadd": ("sum", "cout"),
                    "trit_sel3": ("y",), "trit_reg": ("q",)}
            outputs_of[name] = [b for p in outs[c["type"]] for b in c["connections"][p]]
    ready = set(inputs)
    todo = dict(mod["cells"])
    area = muls = regs = 0
    reg_in = 0                                       # latest arrival at any register input
    while todo:
        progress = False
        for name, c in list(todo.items()):
            if c["type"] == "$scopeinfo":
                del todo[name]
                continue
            con = c["connections"]
            ins = [b for p, bits in con.items() if p not in ("sum", "cout", "y", "q") for b in bits]
            if not all(isinstance(b, str) or b in ready for b in ins):
                continue
            if c["type"] == "trit_reg":                # a new pipeline stage starts here
                reg_in = max(reg_in, t(con["d"]))
                put(con["q"], 0)
                regs += 1
            elif c["type"] == "trit_mul1":
                put(con["y"], t(con["w"] + con["t"]))
                muls += 1
            elif c["type"] == "trit_sel3":
                put(con["y"], t(con["s"] + con["a"] + con["b"] + con["c"]) + 1)
                area += 1
            elif c["type"] == "trit_add1":
                put(con["sum"] + con["cout"], t(con["a"] + con["b"] + con["cin"]) + 1)
                area += 1
            elif c["type"] == "tadd":
                carry = t(con["cin"])
                for ta, tb, ts in zip(trits(con["a"]), trits(con["b"]), trits(con["sum"])):
                    carry = max(t(ta), t(tb), carry) + 1
                    put(ts, carry)
                put(con["cout"], carry)
                area += len(con["sum"]) // 2
            ready.update(outputs_of.get(name, []))
            del todo[name]
            progress = True
        if not progress:
            raise RuntimeError(f"cannot time cells {list(todo)} (loop or unknown cell type)")
    delay = max(t(mod["ports"]["acc_out"]["bits"]), reg_in)   # longest stage
    m = {"delay": delay, "area": area, "mul_cells": muls, "regs": regs}
    m.update(fpga_metrics(top, w, a, extra))
    return m


def fpga_metrics(top, w, a, extra=()):
    """The official score's inputs: synthesize the whole design (cells included, nothing
    abstracted) to 6-input FPGA LUTs with Yosys, then take the LUT count and the logic
    depth (longest path, in LUTs). Deterministic; about 1 s at 4 lanes, 10 s at 16.
    -nofsm (13 Nov 2026): Yosys 0.52's FSM_EXTRACT took pipeline registers for state machines
    (each feeds only the adder cells' comparisons) and segfaulted on hw16_cse_pipe3. A design
    with no registers has no FSM to extract, so unpipelined scores are unchanged."""
    script = (f"read_verilog {' '.join(LIB + list(extra))}; chparam -set W {w} -set A {a}{params_set()} {top}; "
              f"synth -top {top} -flatten -nofsm -lut 6; opt_clean; stat; ltp -noff")
    r = subprocess.run([YOSYS, "-p", script], capture_output=True, text=True, timeout=1800,
                       preexec_fn=_cap_memory)
    if r.returncode != 0:
        raise RuntimeError(f"FPGA synthesis failed: {YOSYS} exited with code {r.returncode} "
                           f"(negative = killed by a signal, e.g. -11 is a crash)\n" + (r.stderr or r.stdout)[-500:])
    out = r.stdout
    luts = re.findall(r"\$lut\s+(\d+)", out)
    depth = re.findall(r"Longest topological path in \S+ \(length=(\d+)\)", out)
    if not luts or not depth:
        raise RuntimeError("FPGA synthesis gave no LUT count or depth:\n" + out[-500:])
    return {"luts": int(luts[-1]), "lut_depth": int(depth[-1])}


def chip_vectors(n=10, seed=1):
    """Inputs and exact expected outputs for checking a chip netlist (pnr.verify_netlist),
    at METRIC_SIZE, as wrapper bit vectors: input = x bits, then acc bits above them;
    result = acc_out bits. Trit +1 = 01, -1 = 10. Computed here in Python from the weights,
    sharing nothing with the prover or the Verilog. Includes all-zero and extreme inputs."""
    import random
    rnd = random.Random(seed)
    C = json.load(open(HW))["weights"]
    M, L = len(C), len(C[0])
    w, a = METRIC_SIZE
    xmax, amax = (3 ** w - 1) // 2, (3 ** a - 1) // 2

    def enc(v, n):
        bits = 0
        for i in range(n):
            t = ((v + 1) % 3) - 1
            v = (v - t) // 3
            bits |= (1 if t == 1 else 2 if t == -1 else 0) << (2 * i)
        assert v == 0
        return bits

    vecs = []
    for k in range(n):
        if k == 0:
            xs = [0] * L
        elif k in (1, 2):
            xs = [(xmax if k == 1 else -xmax)] * L
        else:
            xs = [rnd.randint(-xmax, xmax) for _ in range(L)]
        ins, outs = 0, 0
        for i, x in enumerate(xs):
            ins |= enc(x, w) << (2 * w * i)
        for m in range(M):
            s = sum(C[m][i] * xs[i] for i in range(L))
            room = amax - sum(1 for c in C[m] if c) * xmax          # acc + s must fit in A trits
            acc = 0 if k == 0 else (room if k == 1 else -room if k == 2 else rnd.randint(-room, room))
            ins |= enc(acc, a) << (2 * w * L + 2 * a * m)
            outs |= enc(acc + s, a) << (2 * a * m)
        vecs.append((ins, outs))
    return vecs


def kv260_directives():
    sys.path.insert(0, os.path.join(HERE, "pnr"))
    import vivado
    return tuple(PROBLEMS[PROBLEM].get("kv260_directives", vivado.DIRECTIVES))


def chip_metrics(design_v, out):
    """The real-chip measurement for the current problem (CHIP): ECP5 or KV260."""
    return (kv260_metrics if CHIP == "kv260" else ecp5_metrics)(design_v, out)


def kv260_metrics(design_v, out):
    """Vivado on the KV260's XCK26 (pnr/vivado.py): one synthesis, then place and route with
    each placer strategy; every routed netlist is simulated against chip_vectors(). Reports
    the median measurement: cells = area = max(LUTs, design FFs / 2), luts_chip, ffs,
    fmax_med, chip_ns, scores_each."""
    sys.path.insert(0, os.path.join(HERE, "pnr"))
    import vivado
    w, a = METRIC_SIZE
    r = vivado.measure(design_v, out, LIB, TOP, lanes_count(), ROWS, w, a,
                       "trit_reg" in open(design_v).read(), chip_vectors(), log=lambda s: None,
                       directives=kv260_directives(), period=KV260_PERIOD)
    for f in ("synth.dcp",):
        try:
            os.remove(os.path.join(out, f))              # large; reports and logs are kept
        except OSError:
            pass
    return {"luts_chip": r["luts"], "ffs": r["ffs"], "cells": max(r["luts"], r["ffs"] / 2),
            "fmax_med": r["fmax"], "chip_ns": r["ns"], "chip": "kv260",
            "fmax": [x["fmax"] for x in r["each"]], "scores_each": [x["score_luts_ffs"] for x in r["each"]]}


def ecp5_metrics(design_v, out):
    """Place and route on the ECP5 (see CHIP_SEEDS). Each seed is a separate measurement:
    its own synthesis variant (see pnr.variant_file: synthesis alone moves results by
    5-9%) and its own placement seed. The measurement with the median score is reported:
    cells (the area: logic cells, or the design's own flip-flops if there are more of them
    - each ECP5 logic cell has its own flip-flop), luts_chip (logic cells), ffs (design registers, not the test wrapper's), fmax_med, chip_ns
    (its clock period); fmax and scores_each list every measurement."""
    sys.path.insert(0, os.path.join(HERE, "pnr"))
    import pnr
    w, a = METRIC_SIZE
    r = pnr.place_and_route(design_v, out, LIB, TOP, lanes_count(), ROWS, w, a, CHIP_SEEDS, _cap_memory,
                            clocked="trit_reg" in open(design_v).read(), vectors=chip_vectors())
    try:
        os.remove(os.path.join(out, "net.json"))          # large; reports and logs are kept
    except OSError:
        pass
    r["luts_chip"] = r["cells"]
    r["cells"] = max(r["luts_chip"], r["ffs"])
    r["fmax_med"] = r["fmax_med_run"]
    r["chip_ns"] = round(1000 / r["fmax_med"], 3)
    return r


REF_CACHE = os.path.join("runs", "ref_cache.json")


def reference_metrics():
    """Metrics of the reference designs, cached in runs/ref_cache.json (slow with the chip
    score). The cache key covers everything the result depends on: the problem, sizes,
    seeds, the reference files, the cell library, the weights, judge/tdl/pnr sources and
    the tool versions, so any change re-measures."""
    import hashlib
    files = (PROBLEMS[PROBLEM].get("ref_tdl", []) + LIB + [__file__, os.path.join(HERE, "tdl.py"),
             os.path.join(HERE, "pnr", "pnr.py"), os.path.join(HERE, "pnr", "vivado.py")] + ([HW] if HW else []))
    tools = [subprocess.run([YOSYS, "-V"], capture_output=True, text=True).stdout]
    if CHIP == "kv260":
        sys.path.insert(0, os.path.join(HERE, "pnr"))
        import vivado
        viv = vivado.find_vivado()
        tools.append(subprocess.run([viv, "-version"], capture_output=True, text=True, env=vivado.vivado_env()).stdout
                     if viv else "no vivado")
        tools.append([KV260_PERIOD, kv260_directives()])
    elif CHIP:
        tools.append(subprocess.run(["nextpnr-ecp5", "--version"], capture_output=True, text=True).stdout
                     + subprocess.run(["nextpnr-ecp5", "--version"], capture_output=True, text=True).stderr)
    h = hashlib.sha256(json.dumps([PROBLEM, METRIC_SIZE, CHIP, CHIP_SEEDS, CHIP_MARGIN, PROBLEMS[PROBLEM]["refs"],
                                   tools]).encode())
    for f in files:
        h.update(open(f, "rb").read())
    key = h.hexdigest()
    try:
        cache = json.load(open(REF_CACHE))
    except (OSError, ValueError):
        cache = {}
    if key in cache:
        return cache[key]
    refs = _measure_references()
    cache[key] = refs
    os.makedirs("runs", exist_ok=True)
    json.dump(cache, open(REF_CACHE, "w"), indent=1)
    return refs


def _measure_references():
    w, a = METRIC_SIZE
    refs = {r: metrics(r, w, a) for r in PROBLEMS[PROBLEM]["refs"]}
    for f in PROBLEMS[PROBLEM].get("ref_tdl", []):     # reference designs written in TDL
        import tdl
        with tempfile.TemporaryDirectory(dir=".") as t:
            v = os.path.join(os.path.relpath(t), "ref.v")
            open(v, "w").write(tdl.compile_tdl(open(f).read(), f, lanes_count(), TOP, ROWS, bool(HW)))
            name = os.path.basename(f)[:-4]
            refs[name] = metrics(TOP, w, a, extra=[v])
            if CHIP:
                refs[name].update(chip_metrics(v, os.path.join("pnr", "out_vivado" if CHIP == "kv260" else "out", name)))
    return refs


TB = """`timescale 1ns/1ps
module tb_sim;
    localparam M = @M@, L = @L@, W = @W@, A = @A@, RUNS = @RUNS@;
    reg [2*M*L-1:0] w;  reg [2*W*L-1:0] x;  reg [2*A*M-1:0] acc;  wire [2*A*M-1:0] out;
    @TOP@ @PARAMS@ dut (.w(w), .x(x), .acc_in(acc), .acc_out(out));
    function integer tv(input [1:0] t); tv = (t == 2'b01) ? 1 : (t == 2'b10) ? -1 : 0; endfunction
    function [1:0] rt(input integer r); rt = (r == 0) ? 2'b00 : (r == 1) ? 2'b01 : 2'b10; endfunction
    function integer val(input [1023:0] v, input integer n);
        integer j; begin val = 0; for (j = n-1; j >= 0; j = j - 1) val = val*3 + tv(v[2*j +: 2]); end
    endfunction
    integer run, i, k, m, want, got, errors, safe, va;
    initial begin
        errors = 0;
        safe = (3**A - 1)/2 - L*((3**W - 1)/2);
        for (run = 0; run < RUNS; run = run + 1) begin
            for (k = 0; k < M*L; k = k + 1) w[2*k +: 2] = rt($urandom % 3);
            for (i = 0; i < L*W; i = i + 1) x[2*i +: 2] = rt($urandom % 3);
            for (m = 0; m < M; m = m + 1) begin
                va = safe + 1;
                while (va > safe || va < -safe) begin
                    for (i = 0; i < A; i = i + 1) acc[2*(A*m+i) +: 2] = rt($urandom % 3);
                    va = val(acc >> (2*A*m), A);
                end
            end
            #1;
            for (m = 0; m < M; m = m + 1) begin
                want = val(acc >> (2*A*m), A);
                for (k = 0; k < L; k = k + 1)
                    want = want + tv(w[2*(m*L+k) +: 2]) * val(x >> (2*W*k), W);
                got = val(out >> (2*A*m), A);
                if (got !== want) begin
                    errors = errors + 1;
                    if (errors < 4) $display("SIM MISMATCH row %0d: expected %0d, design gave %0d", m, want, got);
                end
            end
        end
        if (errors == 0) $display("SIM PASS"); else $display("SIM FAIL: %0d of %0d", errors, RUNS*M);
        $finish;
    end
endmodule
"""


def hw_testbench(w, a, latency=0):
    """Testbench for a hard-wired layer: the weights are written into it as constants.
    With latency k > 0 (a pipelined design) it feeds a NEW random input every clock cycle
    and checks each output against the input given k cycles earlier, so a wrong latency
    or data from mixed cycles shows up as a mismatch."""
    C = json.load(open(HW))["weights"]
    M, L = len(C), len(C[0])
    lines = [f"        C[{m * L + k}] = {C[m][k]};" for m in range(M) for k in range(L)]
    clk_port = ".clk(clk), " if latency else ""
    return f"""`timescale 1ns/1ps
module tb_sim;
    localparam M = {M}, L = {L}, W = {w}, A = {a}, RUNS = {SIM_RUNS}, LAT = {latency};
    reg clk = 0;
    reg [2*W*L-1:0] x;  reg [2*A*M-1:0] acc;  wire [2*A*M-1:0] out;
    reg [2*W*L-1:0] xs [0:RUNS-1];  reg [2*A*M-1:0] accs [0:RUNS-1];
    {TOP} #(.W(W), .A(A)) dut ({clk_port}.x(x), .acc_in(acc), .acc_out(out));
    function integer tv(input [1:0] t); tv = (t == 2'b01) ? 1 : (t == 2'b10) ? -1 : 0; endfunction
    function [1:0] rt(input integer r); rt = (r == 0) ? 2'b00 : (r == 1) ? 2'b01 : 2'b10; endfunction
    function integer val(input [2047:0] v, input integer n);
        integer j; begin val = 0; for (j = n-1; j >= 0; j = j - 1) val = val*3 + tv(v[2*j +: 2]); end
    endfunction
    integer C [0:M*L-1];
    integer run, i, k, m, nz, want, got, errors, safe, va, c, v;
    initial begin
{chr(10).join(lines)}
        errors = 0;
        for (run = 0; run < RUNS; run = run + 1) begin
            for (i = 0; i < L*W; i = i + 1) x[2*i +: 2] = rt($urandom % 3);
            for (m = 0; m < M; m = m + 1) begin
                nz = 0;
                for (k = 0; k < L; k = k + 1) if (C[m*L+k] != 0) nz = nz + 1;
                safe = (3**A - 1)/2 - nz*((3**W - 1)/2);
                va = safe + 1;
                while (va > safe || va < -safe) begin
                    for (i = 0; i < A; i = i + 1) acc[2*(A*m+i) +: 2] = rt($urandom % 3);
                    va = val(acc >> (2*A*m), A);
                end
            end
            xs[run] = x;  accs[run] = acc;
        end
        for (c = 0; c < RUNS + (LAT > 0 ? LAT - 1 : 0); c = c + 1) begin
            if (c < RUNS) begin x = xs[c]; acc = accs[c]; end
            #1;
            if (LAT > 0) begin clk = 1; #1; clk = 0; #1; end
            v = (LAT > 0) ? c - LAT + 1 : c;          // the input this output belongs to
            if (v >= 0 && v < RUNS) begin
                for (m = 0; m < M; m = m + 1) begin
                    want = val(accs[v] >> (2*A*m), A);
                    for (k = 0; k < L; k = k + 1) want = want + C[m*L+k] * val(xs[v] >> (2*W*k), W);
                    got = val(out >> (2*A*m), A);
                    if (got !== want) begin
                        errors = errors + 1;
                        if (errors < 4) $display("SIM MISMATCH row %0d (input %0d, latency %0d): expected %0d, design gave %0d",
                                                 m, v, LAT, want, got);
                    end
                end
            end
        end
        if (errors == 0) $display("SIM PASS"); else $display("SIM FAIL: %0d of %0d", errors, RUNS*M);
        $finish;
    end
endmodule
"""


def simulate(cand, latency=0):
    """Independent check: random inputs in iverilog, compared with the formula itself.
    Shares no code with the prover, so a prover bug can't hide a wrong design."""
    w, a = SIM_SIZE
    L = lanes_count()
    if ROWS:
        params = f"#(.M({ROWS}), .L({L}), .W({w}), .A({a}))"
    else:
        params = (f"#(.L({L}), .W({w}), .A({a}))" if LANES else f"#(.W({w}), .A({a}))")
    tb = hw_testbench(w, a, latency) if HW else (TB.replace("@M@", str(ROWS or 1)).replace("@L@", str(L)).replace("@W@", str(w)).replace("@A@", str(a))
            .replace("@RUNS@", str(SIM_RUNS)).replace("@TOP@", TOP).replace("@PARAMS@", params))
    with tempfile.TemporaryDirectory(dir=".") as tmp_abs:
        tmp = os.path.relpath(tmp_abs)
        tb_file, exe = os.path.join(tmp, "tb_sim.v"), os.path.join(tmp, "sim")
        open(tb_file, "w").write(tb)
        r = subprocess.run(["iverilog", "-g2012", "-o", exe, tb_file] + LIB[:2] + [cand],
                           capture_output=True, text=True, timeout=120)
        if r.returncode != 0:
            return False, "simulation build failed: " + (r.stdout + r.stderr)[-300:]
        r = subprocess.run(["vvp", "-n", exe], capture_output=True, text=True, timeout=600)
    out = r.stdout
    return "SIM PASS" in out, out.strip()


def judge(cand, lut_limit=None):
    """Returns a dict: proven (bool), stage, message, metrics (if proven)."""
    cand = os.path.relpath(os.path.abspath(cand))
    hints = None
    if cand.endswith(".tdl"):
        # trit-level program: compile to Verilog first. The compiler is not trusted:
        # everything below checks the Verilog it produced.
        import tdl
        try:
            verilog, hint_list = tdl.compile_full(open(cand).read(), cand, lanes_count(), TOP, ROWS, bool(HW))
        except tdl.TDLError as e:
            return {"proven": False, "stage": "tdl", "message": f"TDL error: {e}"}
        base_name = cand[:-4]
        cand = base_name + ".gen.v"
        open(cand, "w").write(verilog)
        if ROWS and hint_list:
            hints = base_name + ".hints.json"
            json.dump(hint_list, open(hints, "w"), indent=1)
    if "trit_reg" in open(cand).read() and not CHIP:
        # Registers are free in LUTs x depth (and cut the depth), so that score can't judge
        # a pipelined design. Only problems scored on the real chip count their cost.
        return {"proven": False, "stage": "pipeline",
                "message": "Pipeline registers (reg) are only allowed on problems scored on "
                           "a real chip (hw16, hw64): LUTs x depth can't account for them."}
    for w, a in SIZES:
        problems = lint(cand, w, a)
        if problems:
            return {"proven": False, "stage": f"lint W={w} A={a}",
                    "message": "Compile check failed (fix these before the proof can run):\n"
                               + "\n".join(problems[:15])}
    for w, a in SIZES:
        try:
            ok, text = prove(cand, w, a, hints)
        except subprocess.TimeoutExpired:
            return {"proven": False, "stage": f"proof W={w} A={a}",
                    "message": "The prover timed out (over 10 minutes)."}
        if not ok:
            # keep the part that explains the failure
            lines = [l for l in text.splitlines()
                     if not l.startswith(("Sanity", "Proving", "  (assumes"))
                     and "contract: proven" not in l]
            return {"proven": False, "stage": f"proof W={w} A={a}",
                    "message": "\n".join(lines[-25:])}
    ok, text = simulate(cand, LAST_LATENCY[0])
    if not ok:
        return {"proven": False, "stage": "simulation",
                "message": "PROVER/SIMULATION DISAGREEMENT - the proof passed but random "
                           "simulation found wrong results. Treat as a prover bug and "
                           "investigate.\n" + text}
    w, a = METRIC_SIZE
    m = metrics(TOP, w, a, extra=[cand])
    msg = (f"PROVEN at sizes {SIZES}. At W={w}, A={a}: "
           f"delay {m['delay']}, area {m['area']} adder cells (model {m['delay'] * m['area']}); "
           f"FPGA {m['luts']} LUTs x depth {m['lut_depth']}")
    if not CHIP:
        msg += f" = score {score(m)}."
    elif lut_limit is not None and m["luts"] > lut_limit:
        # pre-filter: far bigger than the best design, so not worth the slow placement
        m["chip_skipped"] = True
        msg += (f". Not placed on the chip: {m['luts']} LUTs is more than 1.5x the best "
                f"design's, so it can't be better.")
    else:
        try:
            stem = os.path.splitext(cand)[0]
            kv = CHIP == "kv260"
            out = (stem + ("_kv260" if kv else "_pnr") if cand.startswith("runs" + os.sep)  # loop attempts
                   else os.path.join("pnr", "out_vivado" if kv else "out", os.path.basename(stem).replace(".gen", "")))
            m.update(chip_metrics(cand, out))
        except (RuntimeError, subprocess.TimeoutExpired) as e:
            return {"proven": False, "stage": "chip", "message": f"Place and route failed: {e}"}
        if m["ffs"]:
            msg += f"; pipelined: latency {LAST_LATENCY[0]}, {m['regs']} trit registers"
        if CHIP == "kv260":
            msg += (f"; real chip (KV260): {m['luts_chip']} LUTs, {m['ffs']} design FFs, max clock "
                    f"{m['fmax_med']:.1f} MHz = score {score(m)} (max(LUTs, FFs/2) x ns; median of "
                    f"{len(m['scores_each'])} placer strategies {', '.join(str(x) for x in m['scores_each'])}).")
        else:
            msg += (f"; real chip (ECP5): {m['cells']} logic cells, max clock {m['fmax_med']:.1f} MHz "
                    f"= score {score(m)} (cells x ns; median of {len(m['scores_each'])} measurements "
                    f"{', '.join(str(x) for x in m['scores_each'])}).")
    return {"proven": True, "stage": "done", "metrics": m, "message": msg}


def score(m):
    """Problems with "chip": logic cells x clock period in ns on the real ECP5 (place and
    route), lower is better (since 12 Nov 2026). Designs skipped by the pre-filter have no
    chip score. Other problems:
    The official score (since 10 Nov 2026): FPGA LUTs x logic depth, lower is better.
    It is real synthesis output, so it can't be gamed by the delay model's simplifications.
    Before that, the score was the cell model's area x delay (still reported as 'model')."""
    if "chip_ns" in m:
        return round(m["cells"] * m["chip_ns"])
    if m.get("chip_skipped"):
        return None
    return m["luts"] * m["lut_depth"]


def better(m, best):
    if CHIP:
        # measurement noise: one design's score spreads 7-11% over 5 measurements, so a
        # small "win" is not believed
        return "chip_ns" in m and score(m) < (1 - CHIP_MARGIN) * score(best)
    return (score(m), m["lut_depth"], m["luts"]) < (score(best), best["lut_depth"], best["luts"])


def main():
    argv = sys.argv[1:]
    if len(argv) == 3 and argv[0] == "--problem":
        use(argv[1])
        argv = argv[2:]
    if len(argv) != 1:
        sys.exit(__doc__)
    sys.argv = [sys.argv[0]] + argv
    ref = reference_metrics()
    w, a = METRIC_SIZE
    print(f"Reference designs at W={w}, A={a}:")
    for k, v in ref.items():
        print(f"  {k:11} model delay {v['delay']:3} area {v['area']:3} | FPGA {v['luts']:5} LUTs "
              f"depth {v['lut_depth']:3}" + ((f" | KV260 {v['luts_chip']} LUTs, {v['fmax_med']:.1f} MHz"
                                              if v.get("chip") == "kv260" else
                                              f" | chip {v['cells']} cells, {v['fmax_med']:.1f} MHz")
                                             if "chip_ns" in v else "") + f" | score {score(v):6}")
    print(f"\nJudging {sys.argv[1]} ...")
    r = judge(sys.argv[1])
    if r["proven"]:
        m = r["metrics"]
        print(f"VERDICT: ACCEPTED - {r['message']}")
        best_name = min(ref, key=lambda k: score(ref[k]))
        if better(m, ref[best_name]):
            print(f"  This beats {best_name}.")
        elif CHIP and "chip_ns" in m and score(m) < score(ref[best_name]):
            print(f"  Lower than {best_name}'s {score(ref[best_name])}, but by less than the "
                  f"{CHIP_MARGIN:.0%} noise margin: not counted as better.")
        sys.exit(0)
    print(f"VERDICT: REJECTED at {r['stage']}")
    print("  " + r["message"].replace("\n", "\n  "))
    sys.exit(1)


if __name__ == "__main__":
    main()
