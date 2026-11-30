#!/usr/bin/env python3
"""
TDL: a tiny trit-level design language for MAC layouts, compiled to Verilog.

The model writes designs in whole trits, and this compiler works out every bit width.
The Verilog it produces is checked by the same judge and prover as hand-written
Verilog, so the compiler is NOT trusted: a compiler bug can only make a proof fail,
never make a wrong design pass.

Program: one statement per line, '#' starts a comment.
    name = op(args)
    s, k = csa(a, b, c)
    acc_out = name                      (exactly once: the result)
    acc_out = op(args)                  (also allowed)
The literals 0, 1 and -1 can be used as any argument: 1-trit constants.

Inputs: w0 w1 ... (1 trit each), x0 x1 ... (W trits each), acc (A trits).
4 lanes (w0..w3, x0..x3) for the MAC problem, 16 (w0..w15, x0..x15) for dot16.

Operations (widths in trits, worked out automatically):
    mul(w, v)       w * v, where w is a 1-trit value         width of v       area 0
    add(a, b)       a + b, ripple adder                       max(a,b) + 1     area max(a,b)
    add(a, b, c)    a + b + c, where c is a 1-trit carry-in   max(a,b) + 1     area max(a,b)
    csa(a, b, c)    two results s, k with s + k = a + b + c,  s: max(a,b,c)    area max(a,b,c)
                    with no carry ripple (one row of cells)   k: max(a,b,c)+1
    sel(s, a, b, c) a if s = -1, b if s = 0, c if s = +1      max(a,b,c)       area max(a,b,c)
                    (s is a 1-trit value; delay 1, all trits at once)
    neg(v)          -v (swaps the two bits of every trit)     width of v       area 0
    lo(v, n)        the low n trits of v                      n                area 0
    hi(v, n)        v without its low n trits                 width(v) - n     area 0
    shift(v, n)     v * 3^n (n zero trits added at the bottom) width(v) + n    area 0
    join(a, b)      a + 3^width(a) * b (b's trits above a's)  width(a)+width(b) area 0
    reg(v)          v, one clock cycle later (pipeline register,  width of v       registers
                    hard-wired problems only). Every path from inputs to outputs must
                    cross the same number of reg, or the prover rejects the design.
n may use W, A, numbers, + - * and parentheses, e.g. lo(acc, W+2).

    python3 tdl.py designs/narrow_tree.tdl          # print the Verilog
    python3 tdl.py designs/narrow_tree.tdl -o out.v
"""
import re
import sys

SIZES = [(2, 6), (4, 8), (6, 21)]          # same sizes the judge proves at
NAME = r"[A-Za-z_][A-Za-z0-9_]*"
RESERVED = {"W", "A", "acc_out", "mul", "add", "csa", "sel", "neg", "lo", "hi", "shift", "join",
            "reg", "clk"}


class TDLError(Exception):
    pass


def mx(*xs):
    """Verilog constant expression for the maximum."""
    out = f"({xs[0]})"
    for x in xs[1:]:
        out = f"(({out}) > ({x}) ? ({out}) : ({x}))"
    return out


def unlit(arg):
    """A size argument is a number, never a constant trit: undo the literal mapping."""
    return {"__zero": "0", "__one": "1", "__mone": "-1"}.get(arg, arg)


def size_expr(text, line):
    if not re.fullmatch(r"[\sWA0-9+\-*()]+", text):
        raise TDLError(f"line {line}: '{text}' is not a valid size (use W, A, numbers, + - *)")
    try:
        vals = tuple(eval(text, {"__builtins__": {}}, {"W": w, "A": a}) for w, a in SIZES)
    except Exception:
        raise TDLError(f"line {line}: can't work out the size '{text}'")
    return f"({text})", vals


class Compiler:
    def __init__(self, lanes=4, top="tmac_cand", rows=None, hardwired=False, pipelined=False):
        self.lanes, self.top, self.rows, self.hardwired = lanes, top, rows, hardwired
        self.pipelined = pipelined   # reg allowed with weight inputs (engine cores, 18 Nov 2026)
        self.inputs = inputs_for(lanes, rows, hardwired)
        self.results = {}      # output name (acc_out, or acc_out0..) -> value name
        self.op_of, self.args_of = {}, {}   # for the weight-block hints
        self.width = {}        # name -> (verilog width expr, numeric widths at SIZES)
        self.used = set()
        self.claims = []       # '#@claim' hints (hard-wired only): checked by the prover, not trusted
        self.defined_at = {}   # name -> line, for the unused-value check
        self.body = []
        self.result = None
        self.n = 0
        self.uses_clk = False
        for name, w in self.inputs.items():
            self.width[name] = (f"L_{name}", tuple(eval(w, {}, {"W": a, "A": b}) for a, b in SIZES))
            self.body.append(f"    localparam integer L_{name} = {w};")
        # the literals 0, 1 and -1, usable as any argument: 1-trit constants
        for cname, code in (("__zero", "2'b00"), ("__one", "2'b01"), ("__mone", "2'b10")):
            self.width[cname] = (f"L_{cname}", (1,) * len(SIZES))
            self.body += [f"    localparam integer L_{cname} = 1;", f"    wire [1:0] v_{cname} = {code};"]
        for k in range(lanes):
            self.body.append(f"    wire [2*W-1:0] v_x{k} = x[{k}*2*W +: 2*W];")
        if rows:
            for m in range(rows):
                for k in range(0 if hardwired else lanes):
                    j = m * lanes + k
                    self.body.append(f"    wire [1:0] v_w{m}_{k} = w[{2 * j + 1}:{2 * j}];")
                self.body.append(f"    wire [2*A-1:0] v_acc{m} = acc_in[2*A*{m} +: 2*A];")
        else:
            for k in range(lanes):
                self.body.append(f"    wire [1:0] v_w{k} = w[{2 * k + 1}:{2 * k}];")
            self.body.append("    wire [2*A-1:0] v_acc = acc_in;")

    # ---- helpers ----
    def get(self, name, line):
        if "(" in name or ")" in name:
            raise TDLError(f"line {line}: arguments must be names, not nested operations. "
                           f"Put each operation on its own line: t = op(...), then use t")
        if not re.fullmatch(NAME, name):
            raise TDLError(f"line {line}: '{name}' is not a valid name")
        if name not in self.width:
            raise TDLError(f"line {line}: '{name}' is used before it is defined")
        self.used.add(name)
        return self.width[name]

    def define(self, name, wexpr, vals, line):
        if name in RESERVED or name in self.inputs or (name.startswith("__") and not name.startswith("__out")) \
                or re.fullmatch(r"acc_out\d*", name):
            raise TDLError(f"line {line}: '{name}' is a reserved name")
        if name in self.width:
            raise TDLError(f"line {line}: '{name}' is already defined (each name once)")
        if min(vals) < 1:
            raise TDLError(f"line {line}: '{name}' would be {min(vals)} trits wide at some size")
        self.width[name] = (f"L_{name}", vals)
        self.defined_at[name] = line
        self.body.append(f"    localparam integer L_{name} = {wexpr};")
        self.body.append(f"    wire [2*L_{name}-1:0] v_{name};")

    def padded(self, src, n_expr):
        """A copy of src zero-extended to n_expr trits (zero trits on the left)."""
        self.n += 1
        p = f"pad{self.n}"
        self.body.append(f"    wire [2*({n_expr})-1:0] {p} = v_{src};")
        return p

    def one_trit(self, name, line, what):
        if self.get(name, line)[1] != (1,) * len(SIZES):
            raise TDLError(f"line {line}: {what} must be a 1-trit value, but '{name}' is "
                           f"{self.width[name][1]} trits at the test sizes")

    # ---- statements ----
    def statement(self, text, line):
        m = re.fullmatch(rf"(acc_out\d*)\s*=\s*({NAME})", text)
        if m:
            self.set_result(m.group(1), m.group(2), line)
            return
        m = re.fullmatch(r"(acc_out\d*)\s*=\s*(\w+)\s*\((.*)\)", text)
        if m:          # acc_out = op(...): same as  __out = op(...)  then  acc_out = __out
            tmp = f"__out{m.group(1)[7:]}"
            self.statement(f"{tmp} = {m.group(2)}({m.group(3)})", line)
            self.set_result(m.group(1), tmp, line)
            return
        m = re.fullmatch(rf"({NAME})\s*,\s*({NAME})\s*=\s*csa\s*\((.*)\)", text)
        if m:
            a = self.args(m.group(3))
            self.csa(m.group(1), m.group(2), a, line)
            for n in (m.group(1), m.group(2)):
                self.op_of[n], self.args_of[n] = "csa", a
            return
        m = re.fullmatch(rf"({NAME})\s*=\s*(\w+)\s*\((.*)\)", text)
        if not m:
            raise TDLError(f"line {line}: can't read '{text}'. Expected 'name = op(args)', "
                           f"'s, k = csa(a, b, c)' or 'acc_out = name'")
        name, op, args = m.group(1), m.group(2), self.args(m.group(3))
        ops = {"mul": self.mul, "add": self.add, "sel": self.sel, "neg": self.neg, "lo": self.lo, "hi": self.hi,
               "shift": self.shift, "join": self.join, "reg": self.reg}
        if op == "csa":
            raise TDLError(f"line {line}: csa gives two results: write 's, k = csa(a, b, c)'")
        if op not in ops:
            raise TDLError(f"line {line}: unknown operation '{op}' (have: {', '.join(ops)}, csa)")
        ops[op](name, args, line)
        self.op_of[name], self.args_of[name] = op, args

    def outputs(self):
        return [f"acc_out{m}" for m in range(self.rows)] if self.rows else ["acc_out"]

    def set_result(self, out, name, line):
        if out not in self.outputs():
            raise TDLError(f"line {line}: '{out}' is not an output here "
                           f"(outputs: {', '.join(self.outputs())})")
        if out in self.results:
            raise TDLError(f"line {line}: {out} is assigned twice")
        self.get(name, line)
        self.results[out] = name

    def weight_of(self, name):
        """(row, lane) if name is a weight input, else None."""
        mm = re.fullmatch(r"w(\d+)_(\d+)", name) if self.rows else re.fullmatch(r"w(\d+)", name)
        if not mm or name not in self.inputs:
            return None
        return (int(mm.group(1)), int(mm.group(2))) if self.rows else (0, int(mm.group(1)))

    def hints(self):
        """Weight blocks for the tile prover: values SELECTED by weights (sel with a weight
        as selector, mul by a weight, neg of such), built only from weight-free data or
        smaller blocks. The outermost ones are hints. Hints are checked, not trusted."""
        sup, block = {}, {}
        def support(n):
            if n not in sup:
                w = self.weight_of(n)
                sup[n] = {w} if w else set().union(*[support(a) for a in self.args_of.get(n, [])])
            return sup[n]
        def is_block(n):
            if n not in block:
                op, a = self.op_of.get(n), self.args_of.get(n, [])
                data = {"mul": a[1:], "sel": a[1:], "neg": a}.get(op)
                sel_by_w = op in ("mul", "sel") and self.weight_of(a[0]) is not None
                block[n] = bool(data is not None and (sel_by_w or (op == "neg" and is_block(a[0])))
                                and all(not support(d) or is_block(d) for d in data))
            return block[n]
        consumers = {}
        for n, a in self.args_of.items():
            for x in a:
                consumers.setdefault(x, []).append(n)
        out = []
        for n in self.op_of:
            if not is_block(n) or self.op_of[n] == "mul":
                continue           # plain products are found by the prover itself
            top = n in self.results.values() or any(not is_block(c) for c in consumers.get(n, []))
            rows = {r for r, _ in support(n)}
            if top and len(rows) == 1:
                out.append({"net": f"v_{n}", "row": rows.pop(), "lanes": sorted(k for _, k in support(n))})
        return out

    def hw_hints(self):
        """Hard-wired designs: values the compiler can show equal a fixed sum of activations,
        sum_k c_k * x_k (built from x by add and neg, and lo where the compiler can show
        nothing is cut off at any test size). Only values at the edge of that purely
        additive part are listed: where a value is truncated by lo, or used together with
        acc. The prover proves each claim before using it to split the proof into small
        pieces, and ignores any it can't prove: hints are checked, not trusted."""
        xmax = [(3 ** w - 1) // 2 for w, _ in SIZES]
        form = {"__zero": {}}
        for k in range(self.lanes):
            form[f"x{k}"] = {k: 1}
        for n, op in self.op_of.items():         # definition order: arguments come first
            a = self.args_of[n]
            parts = [form.get(v) for v in a]
            r = None
            if op == "add" and all(p is not None for p in parts):
                r = {}
                for p in parts:
                    for k, c in p.items():
                        r[k] = r.get(k, 0) + c
                r = {k: c for k, c in r.items() if c}
            elif op == "reg" and parts[0] is not None:
                r = parts[0]                     # the same sum, one cycle later
            elif op == "neg" and parts[0] is not None:
                r = {k: -c for k, c in parts[0].items()}
            elif op == "lo" and parts[0] is not None:
                bound = sum(abs(c) for c in parts[0].values())
                if all(bound * xm <= (3 ** n_ - 1) // 2 for xm, n_ in zip(xmax, self.width[n][1])):
                    r = parts[0]
            if r is not None:
                form[n] = r
        consumers = {}
        for n, a in self.args_of.items():
            for v in a:
                consumers.setdefault(v, []).append(n)
        def edge(n):          # used by lo, or by something that is not a pure sum of x
            return n in self.results.values() or any(
                self.op_of[c] == "lo" or c not in form or (self.op_of[c] in ("neg", "reg") and edge(c))
                for c in consumers.get(n, []))
        return [{"net": f"v_{n}", "form": {str(k): c for k, c in sorted(form[n].items())}}
                for n, op in self.op_of.items() if op in ("add", "lo") and n in form and edge(n)]

    def claim(self, text, line):
        """'#@claim +x2 -x4 = a@0 + b@W-1 + c@W-1+4': the named values, each times 3^offset, add up to
        the sum of activations on the left. A hint for the prover (which proves it before
        using it); here only the names, lanes and offsets are checked."""
        if not self.hardwired:
            raise TDLError(f"line {line}: #@claim is only for hard-wired problems")
        if "=" not in text:
            raise TDLError(f"line {line}: #@claim needs 'sum of activations = value@offset + ...'")
        lhs, rhs = text.split("=", 1)
        form = {}
        for sign, coef, k in re.findall(r"([+-]?)\s*(\d*)\s*\*?\s*x(\d+)", lhs):
            k = int(k)
            if k >= self.lanes:
                raise TDLError(f"line {line}: #@claim names lane x{k}, which doesn't exist")
            form[k] = form.get(k, 0) + (-1 if sign == "-" else 1) * (int(coef) if coef else 1)
        if re.sub(r"[+-]?\s*\d*\s*\*?\s*x\d+", "", lhs).strip():
            raise TDLError(f"line {line}: can't read the sum '{lhs.strip()}' in #@claim")
        parts = []
        for item in re.split(r"\s\+\s", rhs.strip()):        # parts are joined by ' + ' (offsets have no spaces)
            if "@" not in item:
                raise TDLError(f"line {line}: each part of a #@claim is value@offset")
            name, off = (t.strip() for t in item.split("@", 1))
            if name not in self.width:
                raise TDLError(f"line {line}: #@claim names '{name}', which isn't defined (yet)")
            _, vals = size_expr(off, line)
            if any(v < 0 for v in vals):
                raise TDLError(f"line {line}: negative offset '{off}' in #@claim")
            parts.append([f"v_{name}", off])
        self.claims.append({"parts": parts, "form": {str(k): c for k, c in sorted(form.items()) if c}})

    @staticmethod
    def args(text):
        """Split arguments. The literals 0, 1, -1 become built-in 1-trit constants."""
        if not text.strip():
            return []
        lit = {"0": "__zero", "1": "__one", "-1": "__mone", "+1": "__one"}
        return [lit.get(a.strip(), a.strip()) for a in text.split(",")]

    def need(self, args, counts, op, line):
        if len(args) not in counts:
            raise TDLError(f"line {line}: {op} takes {' or '.join(map(str, counts))} arguments, got {len(args)}")

    def mul(self, name, args, line):
        self.need(args, (2,), "mul", line)
        wt, v = args
        self.one_trit(wt, line, "the first argument of mul (the weight)")
        lw, vals = self.get(v, line)
        self.define(name, lw, vals, line)
        self.body.append(f"    trit_scale #(.N({lw})) u_{name} (.w(v_{wt}), .x(v_{v}), .y(v_{name}));")

    def add(self, name, args, line):
        self.need(args, (2, 3), "add", line)
        (la, va), (lb, vb) = self.get(args[0], line), self.get(args[1], line)
        cin = "2'b00"
        if len(args) == 3:
            self.one_trit(args[2], line, "the carry-in (third argument of add)")
            cin = f"v_{args[2]}"
        n = f"N_{name}"
        self.body.append(f"    localparam integer {n} = {mx(la, lb)};")
        self.define(name, f"{n} + 1", tuple(max(x, y) + 1 for x, y in zip(va, vb)), line)
        pa, pb = self.padded(args[0], n), self.padded(args[1], n)
        self.body.append(f"    tadd #(.N({n})) u_{name} (.a({pa}), .b({pb}), .cin({cin}), "
                         f".sum(v_{name}[2*{n}-1:0]), .cout(v_{name}[2*{n}+1:2*{n}]));")

    def csa(self, s, k, args, line):
        self.need(args, (2, 3), "csa", line)
        if len(args) == 2:
            args = args + ["__zero"]          # csa(a, b) means csa(a, b, 0)
        ws = [self.get(a, line) for a in args]
        n = f"N_{s}"
        self.body.append(f"    localparam integer {n} = {mx(*(w[0] for w in ws))};")
        nv = tuple(max(t) for t in zip(*(w[1] for w in ws)))
        self.define(s, n, nv, line)
        self.define(k, f"{n} + 1", tuple(x + 1 for x in nv), line)
        pa, pb, pc = (self.padded(a, n) for a in args)
        self.body += [
            f"    assign v_{k}[1:0] = 2'b00;",
            f"    genvar i_{s};",
            f"    generate for (i_{s} = 0; i_{s} < {n}; i_{s} = i_{s} + 1) begin : g_{s}",
            f"        trit_add1 u (.a({pa}[2*i_{s} +: 2]), .b({pb}[2*i_{s} +: 2]), .cin({pc}[2*i_{s} +: 2]),",
            f"                     .sum(v_{s}[2*i_{s} +: 2]), .cout(v_{k}[2*i_{s}+2 +: 2]));",
            "    end endgenerate",
        ]

    def sel(self, name, args, line):
        """sel(s, a, b, c): a if s = -1, b if s = 0, c if s = +1 (s is a 1-trit value).
        One trit_sel3 cell per trit: delay 1, area width."""
        self.need(args, (4,), "sel", line)
        self.one_trit(args[0], line, "the select input (first argument of sel)")
        ws = [self.get(a, line) for a in args[1:]]
        n = f"N_{name}"
        self.body.append(f"    localparam integer {n} = {mx(*(w[0] for w in ws))};")
        self.define(name, n, tuple(max(t) for t in zip(*(w[1] for w in ws))), line)
        pa, pb, pc = (self.padded(a, n) for a in args[1:])
        self.body += [
            f"    genvar i_{name};",
            f"    generate for (i_{name} = 0; i_{name} < {n}; i_{name} = i_{name} + 1) begin : g_{name}",
            f"        trit_sel3 u (.s(v_{args[0]}), .a({pa}[2*i_{name} +: 2]), .b({pb}[2*i_{name} +: 2]),",
            f"                     .c({pc}[2*i_{name} +: 2]), .y(v_{name}[2*i_{name} +: 2]));",
            "    end endgenerate",
        ]

    def neg(self, name, args, line):
        """neg(v) = -v: swap the two bits of every trit (01 <-> 10). Wiring only: free."""
        self.need(args, (1,), "neg", line)
        lv, vv = self.get(args[0], line)
        self.define(name, lv, vv, line)
        self.body += [
            f"    genvar i_{name};",
            f"    generate for (i_{name} = 0; i_{name} < {lv}; i_{name} = i_{name} + 1) begin : g_{name}",
            f"        assign v_{name}[2*i_{name} +: 2] = {{v_{args[0]}[2*i_{name}], v_{args[0]}[2*i_{name}+1]}};",
            "    end endgenerate",
        ]

    def lo(self, name, args, line):
        self.need(args, (2,), "lo", line)
        lv, vv = self.get(args[0], line)
        ne, nv = size_expr(unlit(args[1]), line)
        p = self.padded(args[0], mx(lv, ne))     # so lo(v, n) works even if n > width(v)
        self.define(name, ne, nv, line)
        self.body.append(f"    assign v_{name} = {p}[2*{ne}-1:0];")

    def hi(self, name, args, line):
        self.need(args, (2,), "hi", line)
        lv, vv = self.get(args[0], line)
        ne, nv = size_expr(unlit(args[1]), line)
        if any(n < 1 for n in nv):
            raise TDLError(f"line {line}: hi(v, n) needs n >= 1")
        self.define(name, f"{lv} - {ne}", tuple(a - b for a, b in zip(vv, nv)), line)
        self.body.append(f"    assign v_{name} = v_{args[0]}[2*{lv}-1:2*{ne}];")

    def shift(self, name, args, line):
        self.need(args, (2,), "shift", line)
        lv, vv = self.get(args[0], line)
        ne, nv = size_expr(unlit(args[1]), line)
        if any(n < 1 for n in nv):
            raise TDLError(f"line {line}: shift(v, n) needs n >= 1")
        self.define(name, f"{lv} + {ne}", tuple(a + b for a, b in zip(vv, nv)), line)
        self.body.append(f"    assign v_{name} = {{v_{args[0]}, {{(2*{ne}){{1'b0}}}}}};")

    def join(self, name, args, line):
        self.need(args, (2,), "join", line)
        (la, va), (lb, vb) = self.get(args[0], line), self.get(args[1], line)
        self.define(name, f"{la} + {lb}", tuple(x + y for x, y in zip(va, vb)), line)
        self.body.append(f"    assign v_{name} = {{v_{args[1]}, v_{args[0]}}};")

    def reg(self, name, args, line):
        """reg(v): v delayed by one clock cycle (one trit_reg per trit)."""
        if not (self.hardwired or self.pipelined):
            raise TDLError(f"line {line}: reg (pipeline registers) is only available for "
                           f"hard-wired problems (hw16)")
        self.need(args, (1,), "reg", line)
        lv, vv = self.get(args[0], line)
        self.define(name, lv, vv, line)
        self.uses_clk = True
        self.body += [
            f"    genvar i_{name};",
            f"    generate for (i_{name} = 0; i_{name} < {lv}; i_{name} = i_{name} + 1) begin : g_{name}",
            f"        trit_reg u (.clk(clk), .d(v_{args[0]}[2*i_{name} +: 2]), .q(v_{name}[2*i_{name} +: 2]));",
            "    end endgenerate",
        ]

    def header(self):
        if self.hardwired:                   # weights are constants: no weight input
            return [f"module {self.top} #(parameter W = 4, parameter A = 8) (",
                    f"    input  [2*W*{self.lanes}-1:0] x,"]
        if self.top == "tmac_cand":          # the original 4-lane MAC interface
            return ["module tmac_cand #(parameter W = 4, parameter A = 8) (",
                    "    input  [7:0]       w,",
                    "    input  [8*W-1:0]   x,"]
        if self.rows:
            return [f"module {self.top} #(parameter M = {self.rows}, parameter L = {self.lanes}, "
                    f"parameter W = 4, parameter A = 8) (",
                    "    input  [2*M*L-1:0] w,",
                    "    input  [2*W*L-1:0] x,"]
        return [f"module {self.top} #(parameter L = {self.lanes}, parameter W = 4, parameter A = 8) (",
                "    input  [2*L-1:0]   w,",
                "    input  [2*W*L-1:0] x,"]

    def verilog(self, source_name):
        missing_out = [o for o in self.outputs() if o not in self.results]
        if missing_out:
            raise TDLError(f"the program never sets {', '.join(missing_out)} "
                           f"(add a line '{missing_out[0]} = <name>')")
        results = set(self.results.values())
        # Every input and every computed value must be used. An unused value is either
        # wasted area or, far more often, a lost part of the sum (e.g. a dropped csa carry).
        missing = [n for n in self.inputs if n not in self.used]
        if missing:
            raise TDLError(f"input(s) {', '.join(missing)} are never used, so the result "
                           f"can't be right: every weight, activation and acc must be used")
        unused = [n for n in self.defined_at if n not in self.used and n not in results]
        if unused:
            where = ", ".join(f"'{n}' (line {self.defined_at[n]})" for n in unused)
            raise TDLError(f"{where} computed but never used. That part of the sum is lost. "
                           f"With csa, BOTH results (s and k) must be used later")
        assigns = []
        for o in self.outputs():
            r = self.results[o]
            p = self.padded(r, mx(f"L_{r}", "A"))
            if self.rows:
                assigns.append(f"    assign acc_out[2*A*{o[7:]} +: 2*A] = {p}[2*A-1:0];")
            else:
                assigns.append(f"    assign acc_out = {p}[2*A-1:0];")
        width = (f"2*A*{self.rows}" if self.hardwired else "2*A*M") if self.rows else "2*A"
        head = self.header()
        if self.uses_clk:
            head.insert(1, "    input              clk,")
        return "\n".join([
            f"// Generated by tdl.py from {source_name}. Do not edit: edit the .tdl file.",
            *head,
            f"    input  [{width}-1:0] acc_in,",
            f"    output [{width}-1:0] acc_out",
            ");",
            *self.body,
            *assigns,
            "endmodule",
        ]) + "\n"


def inputs_for(lanes, rows=None, hardwired=False):
    if rows:
        ins = {} if hardwired else {f"w{m}_{k}": "1" for m in range(rows) for k in range(lanes)}
        ins.update({f"x{k}": "W" for k in range(lanes)})
        ins.update({f"acc{m}": "A" for m in range(rows)})
        return ins
    ins = {f"w{k}": "1" for k in range(lanes)}
    ins.update({f"x{k}": "W" for k in range(lanes)})
    ins["acc"] = "A"
    return ins


def compile_full(text, source_name="design.tdl", lanes=4, top="tmac_cand", rows=None, hardwired=False,
                 pipelined=False):
    """TDL source -> (Verilog text, hints). Raises TDLError with a line number on mistakes."""
    c = Compiler(lanes, top, rows, hardwired, pipelined)
    for i, raw in enumerate(text.splitlines(), 1):
        if raw.lstrip().startswith("#@claim"):
            c.claim(raw.lstrip()[len("#@claim"):], i)
            continue
        stmt = raw.split("#")[0].strip()
        if stmt:
            c.statement(stmt, i)
    v = c.verilog(source_name)
    return v, (c.hw_hints() + c.claims if hardwired else c.hints())


def compile_tdl(text, source_name="design.tdl", lanes=4, top="tmac_cand", rows=None, hardwired=False):
    return compile_full(text, source_name, lanes, top, rows, hardwired)[0]


def main():
    if len(sys.argv) not in (2, 4) or (len(sys.argv) == 4 and sys.argv[2] != "-o"):
        sys.exit(__doc__)
    try:
        v = compile_tdl(open(sys.argv[1]).read(), sys.argv[1])
    except TDLError as e:
        sys.exit(f"TDL ERROR: {e}")
    if len(sys.argv) == 4:
        open(sys.argv[3], "w").write(v)
    else:
        print(v, end="")


if __name__ == "__main__":
    main()
