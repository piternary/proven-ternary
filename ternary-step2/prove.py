#!/usr/bin/env python3
"""
Compositional prover for balanced ternary circuits.

Level 1 - cells (bit-exact):
    Z3 proves the two basic cells correct over every 2-bit input:
        trit_add1:  a + b + cin = sum + 3*cout
        trit_mul1:  y = w * t
Level 2 - adders, from cells (any size):
    Yosys extracts how the cells are wired together. Each cell is replaced
    by its proven contract, every trit becomes an integer in {-1, 0, +1},
    and Z3 proves the whole circuit with plain integer arithmetic. This
    scales to large designs, where a single bit-level proof blows up.
Level 3 - MAC, from adders and multiply cells:
    The same idea one level up: each proven adder becomes a single
    contract, so the MAC proof works with whole numbers, not trits.

Usage:
    python3 prove.py cells
    python3 prove.py adder --n 24
    python3 prove.py adder --n 24 --define BUG_ADD
    python3 prove.py mac --w 4 --a 8
    python3 prove.py mac --w 4 --a 8 --define BUG_MAC
    python3 prove.py all                  # every level, no gaps
"""
import argparse
import itertools
import json
import re
import os
import subprocess
import sys
import tempfile

import z3

YOSYS = os.environ.get("YOSYS", "yosys")
# Yosys splits commands on spaces, so paths like "My Projects/..." break it.
# Work from this script's folder and hand Yosys short relative paths only.
CALLER_DIR = os.getcwd()   # where the user ran us from, for --candidate paths
os.chdir(os.path.dirname(os.path.abspath(__file__)))
FULL_CHAIN = False
SOURCES = ["trit_lib.v", "tadd_n.v", "tmac.v"]
CELLS = ("trit_add1", "trit_mul1")


def run_yosys(script):
    r = subprocess.run([YOSYS, "-q", "-p", script], capture_output=True, text=True)
    if r.returncode != 0:
        errors = [l for l in (r.stdout + r.stderr).splitlines() if "ERROR" in l or "rror:" in l]
        print("YOSYS ERROR: the design could not be read or elaborated.")
        for l in (errors or (r.stdout + r.stderr).splitlines()[-10:]):
            print(f"  {l}")
        sys.exit(4)


def lower_cmd():
    """Newer Yosys stores assertions as $check cells: lower them first."""
    out = subprocess.run([YOSYS, "-h", "chformal"], capture_output=True, text=True).stdout
    return "chformal -lower; " if "-lower" in out else ""


def defines(args):
    return " ".join(f"-D{d}" for d in args.define)


RESERVED = {"trit_add1", "trit_mul1", "trit_sel3", "trit_scale", "tadd", "tmac_chain", "tmac_tree", "tdot_chain", "ttile_chain",
            "check_cells", "check_add", "check_mac"}


def candidate_sources(args):
    """An outside design file (e.g. from the AI loop), read last so it can't change ours."""
    path = getattr(args, "candidate", None)
    if not path:
        return []
    path = os.path.join(CALLER_DIR, path)
    if not os.path.isfile(path):
        sys.exit(f"Candidate file not found: {path}")
    rel = os.path.relpath(os.path.abspath(path))
    if " " in rel:
        sys.exit(f"Candidate path {rel!r} contains a space, which Yosys can't handle.")
    import re
    text = open(path).read()
    if "`include" in text:
        print("CANDIDATE REJECTED: `include is not allowed (only the trusted library may be used).")
        sys.exit(4)
    names = re.findall(r"^\s*(?:macro)?module\s+(\w+)", text, re.M)
    if names != [args.top]:
        print(f"CANDIDATE REJECTED: the file must define exactly one module, '{args.top}' "
              f"(found {names or 'none'}).")
        if RESERVED & set(names):
            print(f"  Redefining the trusted cells {sorted(RESERVED & set(names))} is not allowed.")
        sys.exit(4)
    return [rel]


# --------------------------------------------------------------------------
# Level 1: bit-exact cell proof
# --------------------------------------------------------------------------
def prove_cells(args):
    with tempfile.TemporaryDirectory(dir=".") as tmp_abs:
        tmp = os.path.relpath(tmp_abs)
        smt_file = os.path.join(tmp, "cells.smt2")
        run_yosys(
            f"read_verilog -formal {defines(args)} trit_lib.v check_cells.v; "
            f"prep -top check_cells; {lower_cmd()}memory_map; flatten; opt -fast; "
            f"write_smt2 -wires {smt_file}"
        )
        base = open(smt_file).read() + "\n(declare-fun s () |check_cells_s|)\n"

    def sat(extra):
        solver = z3.Solver()
        solver.from_string(base + extra)
        return solver.check() == z3.sat

    if not sat("(assert (not (|check_cells_a| s)))"):
        fail_sanity("the cell assertions can never fail, so they were lost in translation.")
    if not sat("(assert (|check_cells_u| s))"):
        fail_sanity("the cell assumptions contradict each other.")
    print("Sanity checks passed.")

    if sat("(assert (|check_cells_u| s)) (assert (not (|check_cells_a| s)))"):
        print("CELL PROOF: FAILED - a basic cell breaks its contract.")
        sys.exit(1)
    print("CELL PROOF: SUCCESS (bit-exact, every input)")
    print("  trit_add1:  a + b + cin = sum + 3*cout")
    print("  trit_mul1:  y = w * t")
    print("  trit_sel3:  y = a, b or c for s = -1, 0, +1")
    return True


# --------------------------------------------------------------------------
# Level 2: structural proof from the netlist
# --------------------------------------------------------------------------
class Netlist:
    """A circuit made only of trit_add1 / trit_mul1 cells, as integer constraints."""

    def __init__(self, top, params, args, prefix, abstract=CELLS):
        self.prefix = prefix
        self.adder_widths = set()  # widths of tadd blocks used as proven contracts
        self.constraints = []
        self.trit_of_pair = {}     # (bit, bit) -> z3 Int
        self.bit_owner = {}        # bit -> pair, to catch misaligned wiring
        self.driven = set()
        self.ports = {}
        self.cells = []            # (name, input trits, output trits), for the loop check
        self.muls = []             # (name, w, t, y, constraint) for each trit_mul1
        self.regs = []             # (name, d, q) for each trit_reg (pipeline register)
        self.clk_bit = None        # the module's 1-bit clock input, if it has one
        self.latency = 0           # registers on every input -> output path (checked)

        with tempfile.TemporaryDirectory(dir=".") as tmp_abs:
            tmp = os.path.relpath(tmp_abs)
            json_file = os.path.join(tmp, "net.json")
            chparams = "; ".join(f"chparam -set {k} {v} {top}" for k, v in params.items())
            run_yosys(
                f"read_verilog {defines(args)} {' '.join(SOURCES + candidate_sources(args))}; "
                f"blackbox {' '.join(abstract)}; "
                f"{chparams}; hierarchy -top {top}; proc; flatten; opt; opt_clean; "
                f"write_json {json_file}"
            )
            modules = json.load(open(json_file))["modules"]
            # chparam renames the module, e.g. "$paramod\tmac_chain\A=..."
            names = [m for m in modules if m == top or m.startswith(f"$paramod\\{top}\\")]
            if len(names) != 1:
                sys.exit(f"Could not find module {top} in the netlist (found {list(modules)}).")
            module = modules[names[0]]

        # top-level ports
        for name, port in module["ports"].items():
            bits = port["bits"]
            if name == "clk":
                # The clock is the only 1-bit port and drives only register clock pins
                # (checked in _cell). Any data use of it would pair it with another bit
                # into a trit that nothing drives, which is rejected below.
                if port["direction"] != "input" or len(bits) != 1 or isinstance(bits[0], str):
                    sys.exit(f"Port 'clk' of {top} must be a 1-bit input.")
                self.clk_bit = bits[0]
                continue
            trits = [self.trit(bits[i:i + 2], f"{name}{i // 2}") for i in range(0, len(bits), 2)]
            self.ports[name] = (port["direction"], trits)
            if port["direction"] == "input":
                for t in trits:
                    if not isinstance(t, int):
                        self.driven.add(base(t))
                        self.constraints.append(z3.And(t >= -1, t <= 1))

        self.module = module
        self.cell_cons = {}        # cell name -> its constraints (for block lemmas)
        # cells -> contracts
        for cname, cell in module["cells"].items():
            first = len(self.constraints)
            self._cell(cname, cell, top, abstract)
            self.cell_cons[cname] = self.constraints[first:]

        # every internal trit must be driven by exactly one input or cell
        for pair, var in self.trit_of_pair.items():
            if base(var) not in self.driven:
                sys.exit(f"Trit {var} in {top} is never driven: broken wiring.")
        self.check_no_loops(top)
        self.check_pipeline(top)


    def _cell(self, cname, cell, top, abstract):
        kind, con = cell["type"], cell["connections"]

        if kind == "$scopeinfo":
            return             # newer Yosys: naming info left by flatten, no logic
        if kind == "trit_add1":
            (a,), (b,), (cin,) = (self.port(cname, con, p, 1) for p in ("a", "b", "cin"))
            (s,), (co,) = (self.port(cname, con, p, 1, output=True) for p in ("sum", "cout"))
            self.constraints.append(a + b + cin == s + 3 * co)
            self.cells.append((cname, [a, b, cin], [s, co]))
        elif kind == "tadd":
            # a whole N-trit adder, used through its own proven contract.
            # Every port must be exactly as wide as the adder really is (N), or the
            # contract would describe arithmetic the hardware doesn't do.
            if "N" not in cell.get("parameters", {}):
                sys.exit(f"Adder {cname} in {top} has no explicit N: write tadd #(.N(...)).")
            n = int(cell["parameters"]["N"], 2)
            a = self.port(cname, con, "a", n)
            b = self.port(cname, con, "b", n)
            (cin,) = self.port(cname, con, "cin", 1)
            s = self.port(cname, con, "sum", n, output=True)
            (co,) = self.port(cname, con, "cout", 1, output=True)
            self.adder_widths.add(n)
            self.constraints.append(value(a) + value(b) + cin == value(s) + 3 ** n * co)
            self.cells.append((cname, a + b + [cin], s + [co]))
        elif kind == "trit_mul1":
            (w,), (t,) = (self.port(cname, con, p, 1) for p in ("w", "t"))
            (y,) = self.port(cname, con, "y", 1, output=True)
            mul = y == z3.If(w == 1, t, z3.If(w == -1, -t, 0))
            self.constraints.append(mul)
            self.muls.append((cname, w, t, y, mul))
            self.cells.append((cname, [w, t], [y]))
        elif kind == "trit_reg":
            # A register. Proved as a wire (q = d): sound because check_pipeline makes
            # every input -> output path cross the same number of registers.
            clk = con.get("clk", [])
            if self.clk_bit is None or clk != [self.clk_bit]:
                sys.exit(f"Register {cname} in {top} is not clocked by the module's 'clk' input. "
                         f"Every register must be driven directly by clk. Rejected.")
            (d,) = self.port(cname, con, "d", 1)
            (q,) = self.port(cname, con, "q", 1, output=True)
            self.constraints.append(q == d)
            self.regs.append((cname, d, q))
            self.cells.append((cname, [d], [q]))
        elif kind == "trit_sel3":
            (sl,), (a,), (b,), (c,) = (self.port(cname, con, p, 1) for p in ("s", "a", "b", "c"))
            (y,) = self.port(cname, con, "y", 1, output=True)
            self.constraints.append(y == z3.If(sl == -1, a, z3.If(sl == 0, b, c)))
            self.cells.append((cname, [sl, a, b, c], [y]))
        else:
            sys.exit(f"Unsupported logic '{kind}' in {top}: the structural prover only "
                     f"handles circuits built from {abstract}. Use a bit-level proof instead.")

    def check_no_loops(self, top):
        """Reject combinational loops. With a loop, the cell equations can have no
        solution for some inputs, and Z3 would 'prove' the property for those inputs
        while checking nothing. Without loops, every contract is a total function of
        its inputs, so every input has exactly one solution and the proof is real."""
        driver = {}
        for i, (_, _, outs) in enumerate(self.cells):
            for t in outs:
                driver[base(t)] = i
        deps = [{driver[base(t)] for t in ins if not isinstance(t, int) and base(t) in driver}
                for _, ins, _ in self.cells]
        state = [0] * len(self.cells)            # 0 new, 1 on the stack, 2 done
        for start in range(len(self.cells)):
            if state[start]:
                continue
            stack = [(start, iter(deps[start]))]
            state[start] = 1
            while stack:
                node, it = stack[-1]
                nxt = next(it, None)
                if nxt is None:
                    state[node] = 2
                    stack.pop()
                elif state[nxt] == 1:
                    loop = [self.cells[n][0] for n, _ in stack]
                    sys.exit(f"Combinational loop in {top} through cells {loop}: "
                             f"a cell's output feeds back into its own input. Rejected, "
                             f"because a loop can make the proof hollow.")
                elif state[nxt] == 0:
                    state[nxt] = 1
                    stack.append((nxt, iter(deps[nxt])))

    def check_pipeline(self, top):
        """Pipeline registers are proved as wires. That is only right if every path from
        an input to an output crosses the SAME number of registers k: then each value is
        a function of the inputs from one single earlier cycle, and the outputs at cycle
        t equal the proven function of the inputs at cycle t - k (once t >= k).
        Each trit gets a stage (registers crossed since the inputs); constants have no
        stage and fit any. A cell whose inputs come from different stages mixes data
        from different cycles: rejected. All outputs must have the same stage k."""
        if not self.regs:
            return
        stage = {}                                   # trit name -> stage
        for name, (direction, trits) in self.ports.items():
            if direction == "input":
                for t in trits:
                    if not isinstance(t, int):
                        stage[base(t)] = 0
        regs = {c for c, _, _ in self.regs}
        todo = list(self.cells)
        while todo:                                  # no loops (checked), so this ends
            later = []
            for cname, ins, outs in todo:
                names = [base(t) for t in ins if not isinstance(t, int)]
                if any(n not in stage for n in names):
                    later.append((cname, ins, outs))
                    continue
                st = {stage[n] for n in names} - {None}
                if len(st) > 1:
                    sys.exit(f"Unbalanced pipeline in {top}: cell {cname} combines values "
                             f"that crossed {sorted(st)} registers, i.e. data from different "
                             f"clock cycles. Every input -> output path must cross the same "
                             f"number of registers. Rejected.")
                s0 = st.pop() if st else None
                for t in outs:
                    stage[base(t)] = s0 + 1 if (cname in regs and s0 is not None) else s0
            if len(later) == len(todo):
                sys.exit(f"Could not order the cells of {top} for the pipeline check. Rejected.")
            todo = later
        out = {stage.get(base(t)) for name, (direction, trits) in self.ports.items()
               if direction == "output" for t in trits if not isinstance(t, int)} - {None}
        if len(out) > 1:
            sys.exit(f"Unbalanced pipeline in {top}: outputs come after {sorted(out)} registers. "
                     f"All outputs must have the same latency. Rejected.")
        self.latency = out.pop() if out else 0
        print(f"  Pipeline: every input -> output path crosses {self.latency} register(s); "
              f"outputs are valid {self.latency} clock cycle(s) after the inputs.")

    def port(self, cname, con, name, ntrits, output=False):
        """The trits on one port of a cell, after checking its width.
        An unconnected output is legal: it gets a fresh variable that still obeys the
        cell's contract but is seen by nothing. An unconnected input is floating: rejected."""
        bits = con.get(name, [])
        if not bits:
            if not output:
                sys.exit(f"Input '{name}' of cell {cname} is unconnected (floating): broken wiring.")
            fresh = []
            for i in range(ntrits):
                t = z3.Int(f"{self.prefix}{cname}.{name}{i}_unconnected")
                self.constraints.append(z3.And(t >= -1, t <= 1))
                fresh.append(t)
            return fresh
        if len(bits) != 2 * ntrits:
            sys.exit(f"Port '{name}' of cell {cname} is {len(bits)} bits wide but must be "
                     f"{2 * ntrits} ({ntrits} trits): width mismatch.")
        pairs = [bits[i:i + 2] for i in range(0, len(bits), 2)]
        return [self.output(p) for p in pairs] if output else [self.trit(p) for p in pairs]

    def trit(self, bits, hint=None):
        """Map a 2-bit wire to an integer trit (or a constant)."""
        b0, b1 = bits
        if isinstance(b0, str) or isinstance(b1, str):
            if isinstance(b0, str) and isinstance(b1, str):
                code = (b0, b1)
                if code == ("0", "0"):
                    return 0
                if code == ("1", "0"):
                    return 1
                if code == ("0", "1"):
                    return -1
            sys.exit(f"Constant or partly-constant trit {bits} is not a valid trit.")
        pair = (b0, b1)
        if pair not in self.trit_of_pair and (b1, b0) in self.trit_of_pair:
            # The same two wires read in swapped order. In this encoding (01 = +1,
            # 10 = -1, 00 = 0) swapping the bits is exactly negation: free in hardware.
            return -self.trit_of_pair[(b1, b0)]
        if pair not in self.trit_of_pair:
            for b in pair:
                if b in self.bit_owner and self.bit_owner[b] != pair:
                    sys.exit("Wiring splits a trit across two signals: use a bit-level proof.")
                self.bit_owner[b] = pair
            name = f"{self.prefix}{hint or f't{b0}'}"
            self.trit_of_pair[pair] = z3.Int(name)
        return self.trit_of_pair[pair]

    def output(self, bits):
        t = self.trit(bits)
        if isinstance(t, int):
            sys.exit("A cell output is tied to a constant: broken wiring.")
        if base(t) in self.driven:
            sys.exit(f"Trit {base(t)} is driven by two sources: broken wiring.")
        self.driven.add(base(t))
        self.constraints.append(z3.And(t >= -1, t <= 1))
        return t


def base(t):
    """Name of the variable behind a trit, looking through a negation (swapped wires)."""
    if z3.is_app_of(t, z3.Z3_OP_UMINUS):
        t = t.arg(0)
    return str(t)


def value(trits):
    """Integer value of a balanced ternary number (least significant trit first)."""
    return z3.Sum([t * 3 ** i for i, t in enumerate(trits)]) if trits else z3.IntVal(0)


def fail_sanity(msg):
    print(f"SANITY CHECK FAILED: {msg}")
    print("Any 'proof' would be meaningless, so stopping here.")
    sys.exit(3)


def check(circuit, assumptions, prop, inputs):
    """Prove circuit & assumptions => prop, with checks against hollow proofs."""
    s = z3.Solver()
    s.add(circuit + assumptions)
    if s.check() != z3.sat:
        fail_sanity("the circuit constraints and assumptions contradict each other.")
    s = z3.Solver()
    s.add(z3.Not(prop))
    if s.check() != z3.sat:
        fail_sanity("the property is always true on its own, so it checks nothing.")
    print("Sanity checks passed.")

    s = z3.Solver()
    s.add(circuit + assumptions + [z3.Not(prop)])
    r = s.check()
    if r == z3.unsat:
        return None
    if r == z3.sat:
        m = s.model()
        return {name: m.eval(expr, model_completion=True) for name, expr in inputs.items()}
    print("Z3 could not decide (unknown).")
    sys.exit(2)


def trits_str(trits, model_value):
    sym = {1: "+", 0: "0", -1: "-"}
    return "".join(sym[model_value(t)] for t in reversed(trits))


def adder_proof(n, args):
    net = Netlist("tadd", {"N": n}, args, prefix="")
    a, b = net.ports["a"][1], net.ports["b"][1]
    s, cin, cout = net.ports["sum"][1], net.ports["cin"][1][0], net.ports["cout"][1][0]

    prop = value(a) + value(b) + cin == value(s) + 3 ** n * cout
    inputs = {"a": value(a), "b": value(b), "cin": cin,
              "sum": value(s), "cout": cout,
              "a+b+cin": value(a) + value(b) + cin,
              "circuit": value(s) + 3 ** n * cout}
    print(f"Proving {n}-trit adder from its cells ({len(net.constraints)} constraints)...")
    return check(net.constraints, [], prop, inputs)


def prove_adder(args):
    cex = adder_proof(args.n, args)
    report(cex, f"value(a) + value(b) + cin = value(sum) + 3^{args.n} * cout")


def prove_mac(args):
    if args.lanes:
        return prove_dot(args)          # many lanes: the scalable two-layer proof
    w_trits, a_trits = args.w, args.a
    lanes = 4
    ref, params = "tmac_chain", {"W": w_trits, "A": a_trits}
    # Level 3: the MAC is built from whole adders (tadd) and multiply cells.
    # Each adder is used through its contract, which is proven first.
    # A design may use whole adders (tadd), single adder cells (trit_add1, e.g. for
    # carry-save trees) and multiply cells. All three have proven contracts.
    blocks = ("tadd", "trit_add1", "trit_mul1", "trit_sel3")
    chain = Netlist(ref, params, args, prefix="chain_", abstract=blocks)
    tree = Netlist(args.top, params, args, prefix="tree_", abstract=blocks)

    for n in sorted(chain.adder_widths | tree.adder_widths):
        cex = adder_proof(n, args)
        if cex is not None:
            print(f"The {n}-trit adder used inside the MAC is wrong, so the MAC proof stops here:")
            report(cex, "")
        print(f"  {n}-trit adder contract: proven.")

    # both versions must have the same ports, and see the same inputs
    tie = []
    for port in ("w", "x", "acc_in", "acc_out"):
        if port not in tree.ports:
            sys.exit(f"{args.top} has no port '{port}'.")
        if len(tree.ports[port][1]) != len(chain.ports[port][1]):
            sys.exit(f"Port '{port}' of {args.top} is {len(tree.ports[port][1])} trits wide, "
                     f"but {ref}'s is {len(chain.ports[port][1])}: interface mismatch.")
    for port in ("w", "x", "acc_in"):
        for p, q in zip(chain.ports[port][1], tree.ports[port][1]):
            tie.append(p == q)

    w = chain.ports["w"][1]
    x = chain.ports["x"][1]
    acc = chain.ports["acc_in"][1]
    out_chain = chain.ports["acc_out"][1]
    out_tree = tree.ports["acc_out"][1]
    if len(w) != lanes or len(x) != lanes * w_trits:
        sys.exit(f"{ref} does not have {lanes} lanes of {w_trits} trits.")
    xs = [x[k * w_trits:(k + 1) * w_trits] for k in range(lanes)]

    xmax = (3 ** w_trits - 1) // 2
    amax = (3 ** a_trits - 1) // 2
    safe = amax - lanes * xmax
    no_overflow = [value(acc) <= safe, value(acc) >= -safe]

    # w[k] is a trit, so write w*x as a case split instead of a product.
    # A product of two variables is nonlinear integer arithmetic, which Z3 has
    # no complete method for: it can hang forever, depending on the Z3 version.
    def times(wk, v):
        return z3.If(wk == 1, v, z3.If(wk == -1, -v, 0))
    expected = value(acc) + z3.Sum([times(w[k], value(xs[k])) for k in range(lanes)])
    prop = z3.And(value(out_chain) == expected,     # 1. reference is right
                  value(out_tree) == value(out_chain))  # 2. optimised == reference

    inputs = {f"w{k}": w[k] for k in range(lanes)}
    inputs.update({f"x{k}": value(xs[k]) for k in range(lanes)})
    inputs["acc_in"] = value(acc)
    inputs["chain_out"] = value(out_chain)
    inputs["tree_out"] = value(out_tree)

    n_cons = len(chain.constraints) + len(tree.constraints)
    print(f"Proving MAC: {lanes} lanes, {w_trits}-trit activations, {a_trits}-trit accumulator "
          f"({n_cons} constraints)...")
    cex = check(chain.constraints + tree.constraints + tie, no_overflow, prop, inputs)
    report(cex, f"{ref} = acc_in + w0*x0 + ... + w{lanes - 1}*x{lanes - 1}\n"
                f"  {args.top} gives the same result as {ref}\n"
                "  (equal values means identical bits: balanced ternary has one\n"
                "   representation per number)")


def prove_dot(args):
    """L-lane dot product  acc_out = acc_in + w0*x0 + ... + w(L-1)*x(L-1),
    proven in two layers so that it scales to many lanes:

    1. Products (structural check): every product trit w_k * x_k[i] must come from a
       proven trit_mul1 cell wired straight to weight w_k and activation trit x_k[i].
    2. Adder network (Z3): each product trit becomes a FREE trit y_k[i], and Z3 proves
       acc_out = acc_in + sum_k sum_i 3^i * y_k[i]  for EVERY choice of the y's.
       The real circuit has y_k[i] = w_k * x_k[i] (the cell contract, proven at level 1),
       and sum_i 3^i * w_k * x_k[i] = w_k * x_k, so the formula follows.
    Step 2 is plain linear arithmetic. The 4-lane proof instead case-splits on every
    weight's sign, which takes 3^L cases (1 s at 4 lanes, 64 s at 8, never at 16)."""
    L, W, A = args.lanes, args.w, args.a
    blocks = ("tadd", "trit_add1", "trit_mul1", "trit_sel3")
    net = Netlist(args.top, {"L": L, "W": W, "A": A}, args, prefix="", abstract=blocks)

    for n in sorted(net.adder_widths):
        cex = adder_proof(n, args)
        if cex is not None:
            print(f"The {n}-trit adder used inside the design is wrong, so the proof stops here:")
            report(cex, "")
        print(f"  {n}-trit adder contract: proven.")

    for port, n in {"w": L, "x": L * W, "acc_in": A, "acc_out": A}.items():
        if port not in net.ports:
            sys.exit(f"{args.top} has no port '{port}'.")
        if len(net.ports[port][1]) != n:
            sys.exit(f"Port '{port}' of {args.top} is {len(net.ports[port][1])} trits wide, "
                     f"but must be {n}: interface mismatch.")
    w, x = net.ports["w"][1], net.ports["x"][1]
    acc, out = net.ports["acc_in"][1], net.ports["acc_out"][1]
    w_index = {str(t): k for k, t in enumerate(w)}
    x_index = {str(t): (j // W, j % W) for j, t in enumerate(x)}

    # Layer 1: find the product trits
    prod, same = {}, []
    for cname, wt, t, y, _ in net.muls:
        if isinstance(wt, int) or str(wt) not in w_index:
            sys.exit(f"Multiply cell {cname}: its weight input must be one of the weights "
                     f"w0..w{L - 1}, wired directly. Rejected.")
        if isinstance(t, int) or str(t) not in x_index:
            sys.exit(f"Multiply cell {cname}: its other input must be an activation trit, "
                     f"wired directly. Rejected.")
        k, (kk, i) = w_index[str(wt)], x_index[str(t)]
        if k != kk:
            sys.exit(f"Multiply cell {cname} multiplies weight w{k} with activation x{kk}: "
                     f"each activation must be multiplied by its own weight.")
        if (k, i) in prod:
            same.append(y == prod[(k, i)])      # the same product computed twice
        else:
            prod[(k, i)] = y
    missing = [f"w{k}*x{k}[trit {i}]" for k in range(L) for i in range(W) if (k, i) not in prod]
    if missing:
        sys.exit(f"Product trit(s) never computed: {', '.join(missing[:6])}"
                 f"{' ...' if len(missing) > 6 else ''}. Every product trit must be used.")
    print(f"  Products: all {L * W} product trits come from multiply cells wired to the "
          f"right weight and activation.")

    # Layer 2: the adder network, with every product trit free
    mul_ids = {id(m[4]) for m in net.muls}
    linear = [c for c in net.constraints if id(c) not in mul_ids] + same
    P = [z3.Sum([prod[(k, i)] * 3 ** i for i in range(W)]) for k in range(L)]
    xmax, amax = (3 ** W - 1) // 2, (3 ** A - 1) // 2
    safe = amax - L * xmax
    no_overflow = [value(acc) <= safe, value(acc) >= -safe]
    prop = value(out) == value(acc) + z3.Sum(P)
    inputs = {f"y{k}_{i}": prod[(k, i)] for k in range(L) for i in range(W)}
    inputs.update({f"acc{i}": t for i, t in enumerate(acc)})
    print(f"Proving {L}-lane dot product, {W}-trit activations, {A}-trit accumulator "
          f"({len(linear)} linear constraints)...")
    cex = check(linear, no_overflow, prop, inputs)
    if cex is None:
        report(None, f"{args.top}: acc_out = acc_in + w0*x0 + ... + w{L - 1}*x{L - 1}\n"
                     f"  (products proven structurally, adder network proven for every product value)")

    # A failure: make it concrete. Weights all +1 and each activation equal to its
    # product reproduce exactly the products Z3 found. Re-run the FULL circuit on that.
    s = z3.Solver()
    s.add(net.constraints)
    for k in range(L):
        s.add(w[k] == 1)
        for i in range(W):
            s.add(x[k * W + i] == cex[f"y{k}_{i}"])
    for i, t in enumerate(acc):
        s.add(t == cex[f"acc{i}"])
    if s.check() != z3.sat:
        sys.exit("Proof failed, and the circuit has no consistent behaviour on the "
                 "counterexample inputs: broken design. Rejected.")
    m = s.model()
    xs = [m.eval(value(x[k * W:(k + 1) * W]), model_completion=True).as_long() for k in range(L)]
    a = m.eval(value(acc), model_completion=True).as_long()
    got = m.eval(value(out), model_completion=True).as_long()
    want = a + sum(xs)
    if got == want:
        sys.exit("Proof failed for free product values, but not on the concrete inputs. "
                 "The design probably uses activations or weights outside the multiply "
                 "cells. Rejected.")
    print("STRUCTURAL PROOF: FAILED - counterexample (all weights +1):")
    for k in range(L):
        print(f"  {'x' + str(k):>9} = {xs[k]}")
    print(f"  {'acc_in':>9} = {a}")
    print(f"  {'expected':>9} = {want}")
    print(f"  {'circuit':>9} = {got}")
    sys.exit(1)


def prove_tile(args):
    """M-row tile:  acc_out[m] = acc_in[m] + sum_k w[m][k] * x[k], every row sharing x.

    Like prove_dot, but the per-lane products may be built in any way, for example
    "lookup" designs that precompute x_a + x_b and x_a - x_b once and let each row's
    weights SELECT the right combination. The proof has three layers:

    1. Blocks. A block is a vector of trits that should equal a known partial sum
       sum_{k in G} w[m][k] * x[k] for one row m and a small lane group G. Blocks are:
         - products from trit_mul1 cells wired to w[m][k] and x[k] (found structurally),
         - vectors named by --hints (from the TDL compiler; hints are NOT trusted:
           every one is proven here, and a wrong hint can only make the proof fail).
    2. Block lemmas. Each hinted block is proven on its own cone of cells, for every one
       of the 3^|G| weight combinations of its group (Z3, all activations symbolic).
    3. Adder network. With every block value FREE (bounded by |G| * max|x|, which the
       lemma implies), Z3 proves acc_out[m] = acc_in[m] + sum of row m's blocks.
       Each row's blocks must cover every lane exactly once.
    Sound: layer 3 holds for all block values, so also for the real ones, and those
    equal the partial sums by layer 2, which add up to the formula by the coverage check."""
    M, L, W, A = args.rows, args.lanes, args.w, args.a
    # trit_reg: pipeline registers (engine cores, 18 Nov 2026), proved as wires; sound by the
    # Netlist's check_pipeline (every input -> output path crosses the same number of them).
    blocks = ("tadd", "trit_add1", "trit_mul1", "trit_sel3", "trit_reg")
    net = Netlist(args.top, {"M": M, "L": L, "W": W, "A": A}, args, prefix="", abstract=blocks)
    for n in sorted(net.adder_widths):
        cex = adder_proof(n, args)
        if cex is not None:
            print(f"The {n}-trit adder used inside the design is wrong, so the proof stops here:")
            report(cex, "")
        print(f"  {n}-trit adder contract: proven.")

    for port, n in {"w": M * L, "x": L * W, "acc_in": M * A, "acc_out": M * A}.items():
        if port not in net.ports:
            sys.exit(f"{args.top} has no port '{port}'.")
        if len(net.ports[port][1]) != n:
            sys.exit(f"Port '{port}' of {args.top} is {len(net.ports[port][1])} trits wide, "
                     f"but must be {n}: interface mismatch.")
    w, x = net.ports["w"][1], net.ports["x"][1]
    acc, out = net.ports["acc_in"][1], net.ports["acc_out"][1]
    w_index = {str(t): (j // L, j % L) for j, t in enumerate(w)}
    x_index = {str(t): (j // W, j % W) for j, t in enumerate(x)}
    acc_names = {str(t) for t in acc}
    xmax, amax = (3 ** W - 1) // 2, (3 ** A - 1) // 2

    # which cell drives each trit, and each cell's inputs
    driver, cell_ins = {}, {}
    for cname, ins, outs in net.cells:
        cell_ins[cname] = ins
        for t in outs:
            driver[base(t)] = cname

    def cone(trits):
        """All cells in the fan-in of these trits (stopping at the module's inputs)."""
        seen, todo = set(), [base(t) for t in trits if not isinstance(t, int)]
        while todo:
            c = driver.get(todo.pop())
            if c and c not in seen:
                seen.add(c)
                todo += [base(t) for t in cell_ins[c] if not isinstance(t, int)]
        return seen

    def trits_of(bits):
        return [net.trit(bits[i:i + 2]) for i in range(0, len(bits), 2)]

    # Layer 1a: hinted blocks
    hinted = []
    for h in (json.load(open(os.path.join(CALLER_DIR, args.hints))) if args.hints else []):
        nn = net.module.get("netnames", {}).get(h["net"])
        if nn is None:
            sys.exit(f"Hint names '{h['net']}', which is not a wire in {args.top}.")
        tr = trits_of(nn["bits"])
        hinted.append({"name": h["net"], "row": int(h["row"]), "lanes": sorted(set(h["lanes"])),
                       "trits": tr, "cone": cone(tr)})
    in_hinted = set().union(*[b["cone"] for b in hinted]) if hinted else set()

    # Layer 1b: products from multiply cells that are not inside a hinted block
    prod, same = {}, []
    for cname, wt, t, y, _ in net.muls:
        if cname in in_hinted:
            continue
        if isinstance(wt, int) or str(wt) not in w_index:
            sys.exit(f"Multiply cell {cname}: its weight input must be one of the weights, "
                     f"wired directly (or be inside a hinted block). Rejected.")
        if isinstance(t, int) or str(t) not in x_index:
            sys.exit(f"Multiply cell {cname}: its other input must be an activation trit, "
                     f"wired directly (or be inside a hinted block). Rejected.")
        (m, k), (kk, i) = w_index[str(wt)], x_index[str(t)]
        if k != kk:
            sys.exit(f"Multiply cell {cname} multiplies weight w[{m}][{k}] with activation x{kk}: "
                     f"each activation must be multiplied by its own lane's weight.")
        if (m, k, i) in prod:
            same.append(y == prod[(m, k, i)])
        else:
            prod[(m, k, i)] = y
    mul_blocks = {}
    for (m, k, i), y in prod.items():
        mul_blocks.setdefault((m, k), {})[i] = y
    for (m, k), ys in mul_blocks.items():
        if sorted(ys) != list(range(W)):
            sys.exit(f"Row {m}, lane {k}: only trits {sorted(ys)} of the product are computed.")

    # coverage: every row's blocks cover every lane exactly once
    cover = {m: [] for m in range(M)}
    for b in hinted:
        if not 0 <= b["row"] < M or any(not 0 <= k < L for k in b["lanes"]):
            sys.exit(f"Hint {b['name']} names a row or lane that doesn't exist.")
        cover[b["row"]] += b["lanes"]
    for (m, k) in mul_blocks:
        cover[m].append(k)
    for m in range(M):
        if sorted(cover[m]) != list(range(L)):
            dup = sorted({k for k in cover[m] if cover[m].count(k) > 1})
            miss = sorted(set(range(L)) - set(cover[m]))
            sys.exit(f"Row {m}: the blocks don't cover each lane exactly once "
                     f"(missing lanes {miss}, lanes counted twice {dup}). Rejected.")
    print(f"  Blocks: {len(mul_blocks)} single-lane products from multiply cells, "
          f"{len(hinted)} hinted blocks; every row covers all {L} lanes once.")

    # Layer 2: prove each hinted block over every weight combination of its group
    def lane_x(k):
        return value(x[k * W:(k + 1) * W])
    x_range = [z3.And(t >= -1, t <= 1) for t in x]
    for b in hinted:
        ws_used = {w_index[str(t)] for c in b["cone"] for t in cell_ins[c]
                   if not isinstance(t, int) and base(t) in w_index}
        bad_w = [mk for mk in ws_used if mk[0] != b["row"] or mk[1] not in b["lanes"]]
        if bad_w:
            sys.exit(f"Hinted block {b['name']} depends on weights {sorted(bad_w)} outside its "
                     f"row {b['row']} / lanes {b['lanes']}. Rejected.")
        if any(base(t) in acc_names for c in b["cone"] for t in cell_ins[c] if not isinstance(t, int)):
            sys.exit(f"Hinted block {b['name']} depends on acc_in. Rejected.")
        cons = [c for cn in b["cone"] for c in net.cell_cons[cn]] + x_range
        wv = {k: w[b["row"] * L + k] for k in b["lanes"]}
        for combo in itertools.product((-1, 0, 1), repeat=len(b["lanes"])):
            s = z3.Solver()
            s.add(cons)
            s.add([wv[k] == c for k, c in zip(b["lanes"], combo)])
            want = z3.Sum([c * lane_x(k) for k, c in zip(b["lanes"], combo)]) if combo else z3.IntVal(0)
            s.add(value(b["trits"]) != want)
            if s.check() != z3.unsat:
                m = s.model()
                xs = {f"x{k}": m.eval(lane_x(k), model_completion=True) for k in b["lanes"]}
                got = m.eval(value(b["trits"]), model_completion=True)
                print(f"BLOCK PROOF: FAILED - {b['name']} (row {b['row']}, lanes {b['lanes']}) "
                      f"with weights {dict(zip(b['lanes'], combo))} and {xs}: "
                      f"gives {got}, should be {m.eval(want, model_completion=True)}")
                sys.exit(1)
    if hinted:
        print(f"  Block lemmas: all {len(hinted)} hinted blocks proven for every weight combination.")

    # Layer 3: the adder network, every block value free. Rows are independent (each
    # output row is driven only by its own fan-in), so each row is proven on its own cone:
    # one combined query makes Z3 juggle all rows' case splits at once and blows up.
    drop = in_hinted | {m[0] for m in net.muls if m[0] not in in_hinted}
    row_sum, row_facts = {m: [] for m in range(M)}, {m: [] for m in range(M)}
    for b in hinted:
        v = value(b["trits"])
        row_facts[b["row"]] += [z3.And(t >= -1, t <= 1) for t in b["trits"] if not isinstance(t, int)]
        row_facts[b["row"]] += [v <= len(b["lanes"]) * xmax, v >= -len(b["lanes"]) * xmax]
        row_sum[b["row"]].append(v)
    for (m, k), ys in mul_blocks.items():
        row_facts[m] += [z3.And(ys[i] >= -1, ys[i] <= 1) for i in range(W)]
        row_sum[m].append(z3.Sum([ys[i] * 3 ** i for i in range(W)]))
    safe = amax - L * xmax
    for m in range(M):
        a_m, o_m = acc[m * A:(m + 1) * A], out[m * A:(m + 1) * A]
        cone_m = cone(o_m)
        linear = [c for cn in cone_m if cn not in drop for c in net.cell_cons[cn]] + same
        no_overflow = [value(a_m) <= safe, value(a_m) >= -safe]
        prop = value(o_m) == value(a_m) + z3.Sum(row_sum[m])
        inputs = {f"acc_in[{m}]": value(a_m), f"acc_out[{m}]": value(o_m),
                  f"row{m}_blocks": z3.Sum(row_sum[m])}
        print(f"Proving row {m} of the {M}x{L} tile, {W}-trit activations, {A}-trit accumulator "
              f"({len(linear)} constraints)...")
        cex = check(linear + row_facts[m], no_overflow, prop, inputs)
        if cex is not None:
            print(f"STRUCTURAL PROOF: FAILED - row {m}'s adder network is wrong:")
            for k, v in cex.items():
                print(f"  {k:>14} = {v}")
            print("  (acc_out should equal acc_in plus the row's block sum)")
            sys.exit(1)
    report(None, f"{args.top}: acc_out[m] = acc_in[m] + sum_k w[m][k]*x[k] for all {M} rows"
                 + (f"; pipelined: outputs at cycle t+{net.latency} from inputs at cycle t "
                    f"(LATENCY={net.latency})" if net.latency else ""))


def prove_hw(args):
    """Hard-wired layer: the weights are CONSTANTS baked into the hardware (one trained
    model), given by --weights (a JSON file with a "weights" matrix of -1/0/+1: one row
    per output, one column per input lane). The design has no weight inputs:
        acc_out[m] = acc_in[m] + sum_k C[m][k] * x[k]
    With constant weights the claim is plain linear arithmetic, proven row by row on each
    output's own fan-in cone. Overflow assumption per row: |acc_in[m]| plus the largest
    possible weighted sum fits in A trits (the same rule the testbench uses).

    Optional --hints (from the TDL compiler, NOT trusted): vectors claimed to equal a
    fixed sum of activations, [{net, form: {lane: coeff}}]. Each claim is proven first,
    smallest cone first, from the cells' contracts and the claims already proven. Later
    proofs stop at proven vectors and use the proven equation instead of the cells
    behind them, which keeps every Z3 query small. Sound: every fact used is either a
    cell contract or an already proven claim, so all facts hold in the real circuit.
    A claim that fails (or takes too long) is reported and simply not used."""
    C = json.load(open(os.path.join(CALLER_DIR, args.weights)))["weights"]
    M, L, W, A = len(C), len(C[0]), args.w, args.a
    if any(len(r) != L or any(v not in (-1, 0, 1) for v in r) for r in C):
        sys.exit("The weights file must hold a rectangular matrix of -1, 0, +1.")
    blocks = ("tadd", "trit_add1", "trit_mul1", "trit_sel3", "trit_reg")
    net = Netlist(args.top, {"W": W, "A": A}, args, prefix="", abstract=blocks)
    for n in sorted(net.adder_widths):
        cex = adder_proof(n, args)
        if cex is not None:
            print(f"The {n}-trit adder used inside the design is wrong, so the proof stops here:")
            report(cex, "")
        print(f"  {n}-trit adder contract: proven.")
    if "w" in net.ports:
        sys.exit(f"{args.top} has a weight input 'w', but a hard-wired design has no weights "
                 f"as inputs. Rejected.")
    for port, n in {"x": L * W, "acc_in": M * A, "acc_out": M * A}.items():
        if port not in net.ports:
            sys.exit(f"{args.top} has no port '{port}'.")
        if len(net.ports[port][1]) != n:
            sys.exit(f"Port '{port}' of {args.top} is {len(net.ports[port][1])} trits wide, "
                     f"but must be {n}: interface mismatch.")
    x, acc, out = net.ports["x"][1], net.ports["acc_in"][1], net.ports["acc_out"][1]
    driver, cell_ins = {}, {}
    for cname, ins, outs in net.cells:
        cell_ins[cname] = ins
        for t in outs:
            driver[base(t)] = cname

    def cone(trits):
        seen, todo = set(), [base(t) for t in trits if not isinstance(t, int)]
        while todo:
            c = driver.get(todo.pop())
            if c and c not in seen:
                seen.add(c)
                todo += [base(t) for t in cell_ins[c] if not isinstance(t, int)]
        return seen

    xmax, amax = (3 ** W - 1) // 2, (3 ** A - 1) // 2
    x_range = [z3.And(t >= -1, t <= 1) for t in x]

    def lane_x(k):
        return value(x[k * W:(k + 1) * W])

    def trit_range(trits):
        return [z3.And(t >= -1, t <= 1) for t in trits if not isinstance(t, int)]

    proven = []                   # (set of trit names, facts): claims already proven
    leaf_of = {}                  # trit name -> indexes into proven of every vector holding it

    def cut_cone(trits):
        """Cells in the fan-in of these trits, stopping at trits of proven vectors.
        Returns the cell constraints plus the proven facts at the cut."""
        seen, used, todo = set(), set(), []
        for t in trits:
            if not isinstance(t, int):
                todo.append(base(t))
        while todo:
            b = todo.pop()
            if b in leaf_of:
                used.update(leaf_of[b])
                continue
            c = driver.get(b)
            if c and c not in seen:
                seen.add(c)
                todo += [base(t) for t in cell_ins[c] if not isinstance(t, int)]
        return ([c for cn in seen for c in net.cell_cons[cn]] +
                [f for i in sorted(used) for f in proven[i][1]])

    def size_val(expr):
        """A hint's chunk offset (W, A, numbers, + - *) at this proof's size; None if invalid."""
        if not re.fullmatch(r"[\sWA0-9+\-*()]+", str(expr)):
            return None
        try:
            return int(eval(str(expr), {"__builtins__": {}}, {"W": W, "A": A}))
        except Exception:
            return None

    hints = json.load(open(os.path.join(CALLER_DIR, args.hints))) if args.hints else []
    claims = []
    netnames = net.module.get("netnames", {})
    for h in hints:
        form = {int(k): int(c) for k, c in h.get("form", {}).items()}
        # one vector ({net, form}) or several chunks ({parts: [[net, offset], ...], form}):
        # the claim is  sum_i value(part_i) * 3^offset_i == sum_k form[k] * x_k
        parts = h["parts"] if "parts" in h else [[h.get("net"), 0]]
        name = "+".join(str(p[0]) for p in parts)
        trs, offs = [], []
        for p in parts:
            nn, off = netnames.get(p[0]) if isinstance(p, list) and len(p) == 2 else None, \
                size_val(p[1]) if isinstance(p, list) and len(p) == 2 else None
            if nn is None or off is None or off < 0:
                trs = None
                break
            trs.append([net.trit(nn["bits"][i:i + 2]) for i in range(0, len(nn["bits"]), 2)])
            offs.append(off)
        if not trs or any(not 0 <= k < L for k in form):
            print(f"  Hint {name}: not a wire, a bad offset, or a lane that doesn't exist. Ignored.")
            continue
        claims.append((len(cone([t for tr in trs for t in tr])), len(claims), name, trs, offs, form))
    n_ok = 0
    for _, _, name, trs, offs, form in sorted(claims):
        want = z3.Sum([c * lane_x(k) for k, c in form.items()] or [z3.IntVal(0)])
        allt = [t for tr in trs for t in tr]
        val = z3.Sum([value(tr) * 3 ** o for tr, o in zip(trs, offs)])
        cons = cut_cone(allt) + x_range + trit_range(allt)
        s = z3.Solver()
        s.set("timeout", 20000)
        s.add(cons)
        r = s.check()
        if r == z3.unsat:
            fail_sanity(f"the constraints behind hint {name} contradict each other.")
        if r == z3.sat:
            s.add(val != want)
            r = s.check()
        if r != z3.unsat:
            print(f"  Hint {name}: {'wrong' if r == z3.sat else 'not decided in time'}. Ignored.")
            continue
        n_ok += 1
        proven.append(({base(t) for t in allt if not isinstance(t, int)},
                       [val == want] + trit_range(allt)))
        for b in proven[-1][0]:
            leaf_of.setdefault(b, []).append(len(proven) - 1)
    if claims:
        print(f"  Hints: {n_ok} of {len(claims)} proven and used to split the proof.")

    for m in range(M):
        a_m, o_m = acc[m * A:(m + 1) * A], out[m * A:(m + 1) * A]
        nz = sum(1 for v in C[m] if v)
        safe = amax - nz * xmax
        cons = cut_cone(o_m) + x_range + trit_range(a_m)
        want = value(a_m) + z3.Sum([C[m][k] * value(x[k * W:(k + 1) * W]) for k in range(L) if C[m][k]]
                                   or [z3.IntVal(0)])
        prop = value(o_m) == want
        inputs = {f"x{k}": value(x[k * W:(k + 1) * W]) for k in range(L)}
        inputs.update({"acc_in": value(a_m), "expected": want, "circuit": value(o_m)})
        print(f"Proving row {m} ({nz} nonzero weights), {W}-trit activations, {A}-trit accumulator "
              f"({len(cons)} constraints)...")
        cex = check(cons, [value(a_m) <= safe, value(a_m) >= -safe], prop, inputs)
        if cex is not None:
            print(f"STRUCTURAL PROOF: FAILED - row {m} gives a wrong result:")
            for k, v in cex.items():
                if not k.startswith("x") or str(v) != "0":      # inputs: show the nonzero ones
                    print(f"  {k:>9} = {v}")
            print(f"  (row {m} weights: {''.join({-1: '-', 0: '.', 1: '+'}[v] for v in C[m])})")
            sys.exit(1)
    report(None, f"{args.top}: acc_out[m] = acc_in[m] + sum_k C[m][k]*x[k] for all {M} rows "
                 f"(weights from {args.weights})" +
                 (f"; pipelined: outputs at cycle t+{net.latency} from inputs at cycle t "
                  f"(LATENCY={net.latency})" if net.latency else ""))


def report(cex, claim):
    if cex is None:
        print("STRUCTURAL PROOF: SUCCESS - holds for every valid input.")
        print(f"  {claim}")
        if not FULL_CHAIN:
            print("  (assumes the cell contracts: 'prove.py all' proves those too)")
        sys.exit(0)
    print("STRUCTURAL PROOF: FAILED - counterexample:")
    for name, val in cex.items():
        print(f"  {name:>9} = {val}")
    sys.exit(1)


def prove_all(args):
    """Cells, then the adder from cells, then the MAC from adders: no gaps."""
    global FULL_CHAIN
    FULL_CHAIN = True
    print("== Level 1: cells (bit-exact)")
    prove_cells(args)
    print("\n== Level 2: adder, from cells")
    cex = adder_proof(args.n, args)
    if cex is not None:
        report(cex, "")
    print(f"  {args.n}-trit adder: proven.")
    print("\n== Level 3: MAC, from adders and multiply cells")
    prove_mac(args)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["cells", "adder", "mac", "tile", "hw", "all"])
    ap.add_argument("--n", type=int, default=24, help="adder width in trits")
    ap.add_argument("--w", type=int, default=4, help="MAC activation width in trits")
    ap.add_argument("--a", type=int, default=8, help="MAC accumulator width in trits")
    ap.add_argument("--define", action="append", default=[], help="Verilog define, e.g. BUG_ADD")
    ap.add_argument("--candidate", help="extra Verilog file holding the design to check (mac/tile)")
    ap.add_argument("--rows", type=int, default=4, help="tile: number of output rows M")
    ap.add_argument("--weights", help="hw: JSON file with the hard-wired weight matrix")
    ap.add_argument("--hints", help="tile: JSON list of blocks [{net, row, lanes}] (checked, not trusted)")
    ap.add_argument("--top", default="tmac_tree", help="MAC design to check against the reference")
    ap.add_argument("--lanes", type=int, help="L-lane dot product: check against tdot_chain "
                                              "(default: the 4-lane tmac_chain)")
    args = ap.parse_args()
    if args.what == "tile":
        args.lanes = args.lanes or 16
    if args.what == "hw" and not args.weights:
        sys.exit("hw needs --weights FILE")
    {"cells": prove_cells, "adder": prove_adder, "mac": prove_mac, "tile": prove_tile,
     "hw": prove_hw, "all": prove_all}[args.what](args)


if __name__ == "__main__":
    main()
