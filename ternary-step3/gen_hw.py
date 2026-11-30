"""Generate hard-wired TDL designs from a weights file (untrusted: the judge proves the result).

    python3 gen_hw.py weights/bitnet2b4t_l0_qproj_64x64.json tree  > designs/hw64_tree.tdl
    python3 gen_hw.py weights/bitnet2b4t_l0_qproj_64x64.json csel  > designs/hw64_csel.tdl
    python3 gen_hw.py weights/bitnet2b4t_l0_qproj_64x64.json cse   > designs/hw64_cse.tdl

tree : per row, zero weights left out, -1 weights via neg (free wiring), pairwise adder
       tree over the nonzero terms, then one add with acc. Nothing shared between rows.
csel : the same tree, then a carry-select final add with acc (low part SPLIT trits wide).
wallace: no sharing; carry-save (csa) tree per row, one add, then carry-select.
csew : cse sharing, then a carry-save tree per row instead of the adder tree.
         (12 Nov 2026, hw16: wallace 89610, csew 79728, both WORSE than cse 66612: LUT6
         mapping already makes short ripple adders shallow, so csa only adds area.)
pipe : the tree, with a pipeline register stage between each row's adder tree and its
       add with acc (acc delayed one cycle to match). Latency 1. hw16 only (real-chip score).
pipe_lo: one stage cut inside the final add: tree + low part of the add with acc, then
       (next cycle) acc's high trits + the carry. Fewer registers than pipe. Latency 1.
pipe2: three stages, latency 2: the tree | the low S trits of the add with acc | acc's high
       trits + the carry (13 Nov 2026).
pipe3: four stages, latency 3: the tree cut after depth 2 (TREE_CUT), then as pipe2.
pipe6: six stages, latency 5: the tree cut after every level (TREE_CUTS), then the add
       with acc in two stages (low W trits; next 3 trits + a select of acc's high part +-1).
cse_pipe3: cse sharing between rows, then pipe3's four stages.
cse_pipe6: cse sharing, then pipe6's six stages.
deep / cse_deep: (14 Nov 2026) a register after EVERY level of the deepest row's tree, then
       the add with acc as DeepSeek's hw16 design does it (low SPLIT trits + the row sum,
       register low sum and 1-trit carry, then acc's high part + carry): no -1/+1 select.
       Latency = tree depth + 1. Meant for hw64 (rows of 22-55 terms).
skew / cse_skew: (17 Nov 2026) digit-skewed pipelining. Every value is kept as chunks: chunk 0 is
       W-1 trits, the others 3 trits (so the program is the same at every proof size), and chunk
       i is ready one clock after chunk i-1. An add works on one chunk per clock and hands its
       carry on through a register, so no adder in any stage is longer than W-1 (or 3+1) trits,
       whatever the total width (hw64 cse_deep's slowest stage was a 10-trit ripple). Values are
       kept only as wide as their bound needs: W + ceil(log3(terms)) trits. The add with acc
       uses the same chunks; acc's high part takes the final carry through a select of
       ah-1 / ah / ah+1 (made in the first stage). All rows are delayed to one latency.
cse  : common sub-expressions first: repeatedly build the signed lane pair (+-xi +-xj) that
       the most rows need, once, and let every row use it (a negated copy is free). Then
       each row adds its remaining terms with a width-aware tree and a carry-select add.
"""
import json
import math
import sys
from collections import Counter


def load(path):
    C = json.load(open(path))["weights"]
    return C, len(C), len(C[0])


class Prog:
    def __init__(self):
        self.lines, self.negs = [], set()

    def term(self, k, s):
        """+-x_k as a TDL name."""
        if s > 0:
            return f"x{k}"
        if k not in self.negs:
            self.negs.add(k)
            self.lines.append(f"nx{k} = neg(x{k})")
        return f"nx{k}"


def tree(prog, row, items, width, cut=None):
    """Add items (name, width-in-terms) with a tree that always joins the two narrowest
    values (Huffman style): keeps every adder as narrow as possible and depth low.
    cut=d: a pipeline register on every value made at depth <= d and used above d (the
    root counts as used above), so every leaf-to-root path crosses exactly one."""
    import heapq
    heap = [(w, i, n) for i, (n, w) in enumerate(items)]
    heapq.heapify(heap)
    k = 0
    adds = []
    while len(heap) > 1:
        w1, _, a = heapq.heappop(heap)
        w2, _, b = heapq.heappop(heap)
        k += 1
        name = f"r{row}_{k}"
        adds.append((name, a, b))
        heapq.heappush(heap, (max(w1, w2) + 1, 10_000 + k, name))
    root = heap[0][2] if heap else None
    if cut is None:
        prog.lines += [f"{n} = add({a}, {b})" for n, a, b in adds]
        return root
    cuts = (cut,) if isinstance(cut, int) else tuple(cut)
    depth = {n: w for n, w in items}           # a shared pair (cse) is already one add deep
    for n, a, b in adds:
        depth[n] = max(depth[a], depth[b]) + 1
    chain = {}                                 # v -> its register chain, one per cut crossed

    def use(v, user_depth):
        k = sum(1 for c in cuts if depth[v] <= c < user_depth)
        ch = chain.setdefault(v, [])
        while len(ch) < k:
            q = f"q{row}_{sum(map(len, chain.values())) + 1}"
            prog.lines.append(f"{q} = reg({ch[-1] if ch else v})")
            ch.append(q)
        return ch[k - 1] if k else v
    for n, a, b in adds:
        prog.lines.append(f"{n} = add({use(a, depth[n])}, {use(b, depth[n])})")
    return use(root, 10 ** 9) if root else None


def wallace(prog, row, items):
    """Carry-save tree: each level groups the values in threes (narrowest together) and
    replaces each triple by csa's two results (no carry ripple), until two are left;
    then one ordinary add. Returns the root name."""
    items = [(w, n) for n, w in items]
    k = 0
    while len(items) > 2:
        items.sort()
        nxt = []
        while len(items) >= 3:
            (w1, a), (w2, b), (w3, c) = items[:3]
            items = items[3:]
            k += 1
            s_, c_ = f"r{row}_s{k}", f"r{row}_c{k}"
            prog.lines.append(f"{s_}, {c_} = csa({a}, {b}, {c})")
            nxt += [(max(w1, w2, w3), s_), (max(w1, w2, w3) + 1, c_)]
        items = nxt + items
    if len(items) == 1:
        return items[0][1]
    name = f"r{row}_root"
    prog.lines.append(f"{name} = add({items[0][1]}, {items[1][1]})")
    return name


def final(prog, m, root, mode, split):
    if root is None:
        prog.lines.append(f"acc_out{m} = acc{m}")
    elif mode == "tree":
        prog.lines.append(f"acc_out{m} = add(acc{m}, {root})")
    elif mode == "pipe":
        # one pipeline stage: the adder tree, then (next clock cycle) the add with acc.
        # acc is delayed by one register too, so both inputs come from the same cycle.
        prog.lines += [f"rr{m} = reg({root})", f"ra{m} = reg(acc{m})",
                       f"acc_out{m} = add(ra{m}, rr{m})"]
    elif mode == "pipe_lo":
        # one stage, cut INSIDE the final add: the tree plus the low S trits of the add with
        # acc, then (next cycle) the high trits of acc plus that carry. Only the low sum,
        # the carry and acc's high trits are registered (A+1 trits a row, not A + root).
        S = split
        prog.lines += [f"t{m} = lo({root}, {S})", f"al{m} = lo(acc{m}, {S})", f"ah{m} = hi(acc{m}, {S})",
                       f"low{m} = add(al{m}, t{m})", f"ls{m} = lo(low{m}, {S})", f"c{m} = hi(low{m}, {S})",
                       f"lsr{m} = reg(ls{m})", f"cr{m} = reg(c{m})", f"ahr{m} = reg(ah{m})",
                       f"h{m} = add(ahr{m}, cr{m})", f"hs{m} = lo(h{m}, A-({S}))",
                       f"acc_out{m} = join(lsr{m}, hs{m})"]
    elif mode in ("pipe2", "pipe3") or mode.startswith("pipeN"):
        # the final add cut in two stages: low S trits with acc's low part, register the low
        # sum, the carry and acc's high part; then acc's high part plus the carry. acc is
        # delayed to meet the tree's output (1 register in pipe2, 2 in pipe3: the tree is cut).
        S, d = split, (1 if mode == "pipe2" else 2 if mode == "pipe3" else int(mode[5:]))
        L = prog.lines
        L += [f"rt{m} = reg({root})"]
        L += [f"al{m} = lo(acc{m}, {S})", f"ah{m} = hi(acc{m}, {S})"]
        a_l, a_h = f"al{m}", f"ah{m}"
        for i in range(d):
            L += [f"al{m}_{i} = reg({a_l})", f"ah{m}_{i} = reg({a_h})"]
            a_l, a_h = f"al{m}_{i}", f"ah{m}_{i}"
        L += [f"t{m} = lo(rt{m}, {S})", f"low{m} = add({a_l}, t{m})",
              f"ls{m} = lo(low{m}, {S})", f"c{m} = hi(low{m}, {S})",
              f"lsr{m} = reg(ls{m})", f"cr{m} = reg(c{m})", f"ahr{m} = reg({a_h})",
              f"h{m} = add(ahr{m}, cr{m})", f"hs{m} = lo(h{m}, A-({S}))",
              f"acc_out{m} = join(lsr{m}, hs{m})"]
    elif mode == "pipe6":
        # six stages: the tree cut at every level (TREE_CUTS), reg on the row sum, then
        # stage A: low W trits of the add, and acc's high part -1 / +1 (for a select),
        # stage B: the next 3 trits with that carry, and the select of the high part.
        S, d, L = split, len(TREE_CUTS) + 1, prog.lines
        L += [f"rt{m} = reg({root})", f"t{m} = lo(rt{m}, {S})",
              f"t{m}a = lo(t{m}, W)", f"t{m}b = hi(t{m}, W)",
              f"a{m}a = lo(acc{m}, W)", f"a{m}r = hi(acc{m}, W)"]
        L += [f"a{m}b = lo(a{m}r, ({S})-W)", f"ah{m} = hi(a{m}r, ({S})-W)"]
        va, vb, vh = f"a{m}a", f"a{m}b", f"ah{m}"
        for i in range(d):
            L += [f"a{m}a_{i} = reg({va})", f"a{m}b_{i} = reg({vb})", f"ah{m}_{i} = reg({vh})"]
            va, vb, vh = f"a{m}a_{i}", f"a{m}b_{i}", f"ah{m}_{i}"
        L += [f"s{m}a = add({va}, t{m}a)", f"l{m}a = lo(s{m}a, W)", f"c{m}a = hi(s{m}a, W)",
              f"hm{m} = add({vh}, -1)", f"hp{m} = add({vh}, 1)",
              f"l{m}ar = reg(l{m}a)", f"c{m}ar = reg(c{m}a)", f"t{m}br = reg(t{m}b)", f"a{m}br = reg({vb})",
              f"hmr{m} = reg(hm{m})", f"ahr{m} = reg({vh})", f"hpr{m} = reg(hp{m})",
              f"s{m}b = add(a{m}br, t{m}br, c{m}ar)", f"l{m}b = lo(s{m}b, ({S})-W)", f"c{m}b = hi(s{m}b, ({S})-W)",
              f"h{m} = sel(c{m}b, hmr{m}, ahr{m}, hpr{m})", f"hs{m} = lo(h{m}, A-({S}))",
              f"lo{m} = join(l{m}ar, l{m}b)", f"acc_out{m} = join(lo{m}, hs{m})"]
    else:
        S = split
        prog.lines += [f"t{m} = lo({root}, {S})", f"al{m} = lo(acc{m}, {S})", f"ah{m} = hi(acc{m}, {S})",
                       f"low{m} = add(al{m}, t{m})", f"ls{m} = lo(low{m}, {S})", f"c{m} = hi(low{m}, {S})",
                       f"hm{m} = add(ah{m}, -1)", f"hp{m} = add(ah{m}, 1)",
                       f"h{m} = sel(c{m}, hm{m}, ah{m}, hp{m})", f"hs{m} = lo(h{m}, A-({S}))",
                       f"acc_out{m} = join(ls{m}, hs{m})"]


TREE_CUT = 2      # pipe3: register the adder tree after depth 2
TREE_CUTS = (1, 2, 3)   # pipe6: register after every tree level


def huffman_depth(items):
    """Depth of tree()'s Huffman tree over items (name, start depth): the same pairing rule."""
    import heapq
    heap = [(w, i, w) for i, (_, w) in enumerate(items)]
    heapq.heapify(heap)
    k = 0
    while len(heap) > 1:
        w1, _, d1 = heapq.heappop(heap)
        w2, _, d2 = heapq.heappop(heap)
        k += 1
        heapq.heappush(heap, (max(w1, w2) + 1, 10_000 + k, max(d1, d2) + 1))
    return heap[0][2] if heap else 0


def generate(path, mode):
    C, M, L = load(path)
    # the row sum is at most nz * xmax < 3^(W+s)/2 with s = ceil(log3(max nz)) + 1 spare
    split = f"W+{math.ceil(math.log(max(sum(1 for v in r if v) for r in C), 3))}"
    prog = Prog()
    rows = [[(k, v) for k, v in enumerate(r) if v] for r in C]
    shared = {}                                   # name -> width (in "adder levels")
    sharing = mode in ("cse", "csew", "cse_pipe3", "cse_pipe6", "cse_deep")
    if not sharing:
        rowterms = [[(prog.term(k, s), 0) for k, s in r] for r in rows]
    else:
        # signed terms per row as {(k, s)}; canonical pair: first lane positive
        work = [dict(r) for r in rows]           # lane -> sign, still to be summed
        rowterms = [[] for _ in rows]
        n = 0
        while True:
            cnt = Counter()
            for r in work:
                ks = sorted(r)
                for i, a in enumerate(ks):
                    for b in ks[i + 1:]:
                        cnt[(a, b, r[a] * r[b])] += 1
            if not cnt:
                break
            (a, b, rel), c = cnt.most_common(1)[0]
            if c < 2:
                break
            n += 1
            name = f"p{n}"
            prog.lines.append(f"{name} = add({prog.term(a, 1)}, {prog.term(b, rel)})")
            neg_name = None
            for m, r in enumerate(work):
                if a in r and b in r and r[a] * r[b] == rel:
                    if r[a] > 0:
                        rowterms[m].append((name, 1))
                    else:
                        if neg_name is None:
                            neg_name = f"n{name}"
                            prog.lines.append(f"{neg_name} = neg({name})")
                        rowterms[m].append((neg_name, 1))
                    del r[a], r[b]
        for m, r in enumerate(work):
            rowterms[m] += [(prog.term(k, s), 0) for k, s in sorted(r.items())]
    if mode in ("deep", "cse_deep"):
        # cut after EVERY tree level of the deepest row; shallower rows' sums are carried
        # through the remaining cuts by chained registers (tree(): use(root, ...))
        D = max(huffman_depth(r) for r in rowterms)
        deep_cuts = tuple(range(1, D))
    for m in range(M):
        if mode in ("deep", "cse_deep"):
            root = tree(prog, m, rowterms[m], 0, cut=deep_cuts)
            final(prog, m, root, f"pipeN{len(deep_cuts) + 1}", split)
            continue
        if mode in ("wallace", "csew"):
            root = wallace(prog, m, rowterms[m])
        else:
            cut = {"pipe3": TREE_CUT, "cse_pipe3": TREE_CUT, "pipe6": TREE_CUTS, "cse_pipe6": TREE_CUTS}.get(mode)
            root = tree(prog, m, rowterms[m], 0, cut=cut)
        fm = {"cse_pipe3": "pipe3", "cse_pipe6": "pipe6"}.get(mode, mode)
        final(prog, m, root, fm if fm in ("tree", "pipe", "pipe_lo", "pipe2", "pipe3", "pipe6") else "csel", split)
    head = [f"# Generated by gen_hw.py ({mode}) from {path}: {M} rows x {L} lanes, hard-wired.",
            f"# Zero weights left out, -1 weights via neg (free). Carry-select split: {split}."]
    if sharing:
        head.append(f"# {n} shared signed lane pairs, each built once and used by >= 2 rows.")
    return "\n".join(head + prog.lines) + "\n"


# ----------------------------------------------------------------------------- skew modes

def _clog3(n):
    e = 0
    while 3 ** e < n:
        e += 1
    return e


SKEW_CH = 3      # width of the chunks above chunk 0 (set by the mode name: skew4 -> 4)


def _rest_widths(rest):
    """Chunk widths above chunk 0 (W-1 trits) for `rest` more trits: CH, CH, ..., remainder."""
    out = []
    while rest > 0:
        out.append(min(SKEW_CH, rest))
        rest -= SKEW_CH
    return out


class SV:
    """A skewed value: chunk names (chunk 0 is W-1 trits wide, then widths w[1:]); chunk i is
    ready (registered) at clock T + i; n = number of x terms it sums (bounds its magnitude);
    form = {lane: coeff}, the sum of activations it equals (for the prover's claims)."""
    def __init__(self, ch, w, T, n, form=None):
        self.ch, self.w, self.T, self.n, self.form = ch, w, T, n, form or {}

    def shifts(self):
        """Trit offset of each chunk as a size expression: 0, W-1, W-1+w1, ..."""
        out, acc = ["0"], 0
        for wi in self.w[1:]:
            out.append(f"W-1+{acc}" if acc else "W-1")
            acc += wi
        return out[:len(self.ch)]


class Skew:
    def __init__(self, prog):
        self.p, self.k, self.dl, self.ng = prog, 0, {}, {}

    def new(self, base):
        self.k += 1
        return f"{base}{self.k}"

    def line(self, name, expr):
        self.p.lines.append(f"{name} = {expr}")
        return name

    def delay(self, v, d):
        """v delayed by d clocks (register chains are shared between users)."""
        ch = self.dl.setdefault(v, [])
        while len(ch) < d:
            ch.append(self.line(f"{v}_d{len(ch) + 1}", f"reg({ch[-1] if ch else v})"))
        return ch[d - 1] if d else v

    def neg(self, sv):
        names = []
        for c in sv.ch:
            if c not in self.ng:
                self.ng[c] = self.line(f"n_{c}", f"neg({c})")
            names.append(self.ng[c])
        return SV(names, sv.w, sv.T, sv.n, {k: -c for k, c in sv.form.items()})

    def leaf(self, x):
        """x (W trits) at clock 0: chunk 0 = low W-1 trits now, chunk 1 = top trit one clock later."""
        c0 = self.line(f"{x}l", f"lo({x}, W-1)")
        c1 = self.line(f"{x}h", f"hi({x}, W-1)")
        return SV([c0, self.delay(c1, 1)], ["W-1", 1], 0, 1, {int(x[1:]): 1})

    def add(self, a, b, tag):
        T = max(a.T, b.T) + 1
        n = a.n + b.n
        w = ["W-1"] + _rest_widths(1 + _clog3(n))
        out, carry = [], None
        for i, wi in enumerate(w):
            ops = [self.delay(v.ch[i], T - 1 - v.T) for v in (a, b) if i < len(v.ch)]
            top = i == len(w) - 1
            if not ops and carry is None:
                raise ValueError("value narrower than its own layout")
            if len(ops) == 2 or carry is not None:
                ops += ["0"] * (2 - len(ops))
                r = self.line(self.new(f"{tag}s"), f"add({ops[0]}, {ops[1]}" + (f", {carry})" if carry else ")"))
                widest = max((v.w[i] for v in (a, b) if i < len(v.w) and i > 0), default=0)
                if i == 0 or (not top and max(widest, 1 if carry else 0) + 1 > wi):   # may carry out
                    lo_ = self.line(self.new(f"{tag}l"), f"lo({r}, {wi})")
                    carry = self.line(self.new(f"{tag}c"), f"reg({self.line(self.new(f'{tag}k'), f'hi({r}, {wi})')})")
                else:                            # fits (top chunk: exact by the bound), no carry out
                    lo_ = self.line(self.new(f"{tag}l"), f"lo({r}, {wi})")
                    carry = None
            else:                                # a single chunk passes through
                lo_ = self.line(self.new(f"{tag}l"), f"lo({ops[0]}, {wi})")
            out.append(self.line(self.new(f"{tag}r"), f"reg({lo_})"))
        form = dict(a.form)
        for k, c in b.form.items():
            form[k] = form.get(k, 0) + c
        sv = SV(out, w, T, n, {k: c for k, c in form.items() if c})
        self.claim(sv)
        return sv

    def claim(self, sv):
        """A prover hint as a TDL comment: the chunks, weighted by 3^offset, equal this sum of
        activations. Checked by the prover before use, never trusted."""
        lhs = " ".join(f"{'+' if c > 0 else '-'}{abs(c) if abs(c) != 1 else ''}x{k}" for k, c in sorted(sv.form.items()))
        rhs = " + ".join(f"{c}@{sh}" for c, sh in zip(sv.ch, sv.shifts()))
        self.p.lines.append(f"#@claim {lhs} = {rhs}")


def row_tree(sk, items, m):
    """One row's terms (skewed values) added by a timing-aware Huffman tree: earliest first."""
    import heapq
    heap = [(v.T, v.n, i, v) for i, v in enumerate(items)]
    heapq.heapify(heap)
    j = 0
    while len(heap) > 1:
        _, _, _, a = heapq.heappop(heap)
        _, _, _, b = heapq.heappop(heap)
        j += 1
        v = sk.add(a, b, f"r{m}_{j}_")
        heapq.heappush(heap, (v.T, v.n, 10_000 + j, v))
    return heap[0][3]


def acc_add(sk, m, root):
    # add with acc: acc's low chunks follow the root's layout; the final carry goes into
    # acc's high part by selecting ah-1 / ah / ah+1 (made in the first stage)
    S = f"W+{sum(root.w[1:]) - 1}"                       # (W-1) + sum(rest) = W + e
    Tf = root.T + 1
    a_lo = []
    acc_rest = sk.line(f"z{m}ar", f"lo(acc{m}, {S})")
    a_lo.append(sk.line(f"z{m}ac0", f"lo({acc_rest}, W-1)"))
    rem = sk.line(f"z{m}aq0", f"hi({acc_rest}, W-1)")
    for i, wi in enumerate(root.w[1:], 1):
        last = i == len(root.w) - 1
        a_lo.append(rem if last else sk.line(f"z{m}ac{i}", f"lo({rem}, {wi})"))
        if not last:
            rem = sk.line(f"z{m}aq{i}", f"hi({rem}, {wi})")
    ah = sk.line(f"z{m}ah", f"hi(acc{m}, {S})")
    acc_sv = SV(a_lo, root.w, 0, 0)
    out, carry = [], None
    for i, wi in enumerate(root.w):
        x = sk.delay(acc_sv.ch[i], Tf - 1 + i)
        y = sk.delay(root.ch[i], Tf - 1 - root.T)
        r = sk.line(f"z{m}fs{i}", f"add({x}, {y}" + (f", {carry})" if carry else ")"))
        lo_ = sk.line(f"z{m}fl{i}", f"lo({r}, {wi})")
        carry = sk.line(f"z{m}fc{i}", f"reg({sk.line(f'z{m}fk{i}', f'hi({r}, {wi})')})")
        out.append(sk.line(f"z{m}fr{i}", f"reg({lo_})"))
    tc = Tf + len(root.w) - 1                 # the clock at which the final carry is used
    # one copy of acc's high part is delayed; ah-1 and ah+1 are made one stage before use
    ahd = sk.delay(ah, tc - 1)
    hm = sk.line(f"z{m}hmr", f"reg({sk.line(f'z{m}hm', f'add({ahd}, -1)')})")
    hp = sk.line(f"z{m}hpr", f"reg({sk.line(f'z{m}hp', f'add({ahd}, 1)')})")
    ah1 = sk.delay(ah, tc)
    h = sk.line(f"z{m}h", f"sel({carry}, {hm}, {ah1}, {hp})")
    hl = sk.line(f"z{m}hl", f"lo({h}, A-({S}))")
    hr = sk.line(f"z{m}hr", f"reg({hl})")
    F = tc + 1                                # everything of this row ready at clock F
    return (m, out, Tf, hr, F)


def align_outputs(sk, prog, finals):
    """Delay every row to one latency, join its chunks into acc_out<m>; returns the latency."""
    Fmax = max(f[4] for f in finals if f)
    for f in finals:
        if f is None:
            continue
        m, out, Tf, hr, F = f
        extra = Fmax - F
        parts = [sk.delay(c, F - (Tf + i) + extra) for i, c in enumerate(out)] + [sk.delay(hr, extra)]
        acc = parts[0]
        for j, pnext in enumerate(parts[1:], 1):
            acc = sk.line(f"z{m}o{j}", f"join({acc}, {pnext})")
        prog.lines.append(f"acc_out{m} = {acc}")
    for m, f in enumerate(finals):
        if f is None:
            prog.lines.append(f"acc_out{m} = " + sk.delay(f"acc{m}", Fmax))
    return Fmax


def generate_skew(path, sharing):
    C, M, L = load(path)
    prog = Prog()
    sk = Skew(prog)
    leaves = {}

    def term(k, s):
        if k not in leaves:
            leaves[k] = sk.leaf(f"x{k}")
        return leaves[k] if s > 0 else sk.neg(leaves[k])
    rows = [[(k, v) for k, v in enumerate(r) if v] for r in C]
    rowterms = [[] for _ in rows]
    npairs = 0
    if sharing:
        work = [dict(r) for r in rows]
        while True:
            cnt = Counter()
            for r in work:
                ks = sorted(r)
                for i, a in enumerate(ks):
                    for b in ks[i + 1:]:
                        cnt[(a, b, r[a] * r[b])] += 1
            if not cnt:
                break
            (a, b, rel), c = cnt.most_common(1)[0]
            if c < 2:
                break
            npairs += 1
            pv = sk.add(term(a, 1), term(b, rel), f"p{npairs}_")
            for m, r in enumerate(work):
                if a in r and b in r and r[a] * r[b] == rel:
                    rowterms[m].append(pv if r[a] > 0 else sk.neg(pv))
                    del r[a], r[b]
        for m, r in enumerate(work):
            rowterms[m] += [term(k, s) for k, s in sorted(r.items())]
    else:
        rowterms = [[term(k, s) for k, s in r] for r in rows]
    finals = [None if not rowterms[m] else acc_add(sk, m, row_tree(sk, rowterms[m], m)) for m in range(M)]
    Fmax = align_outputs(sk, prog, finals)
    head = [f"# Generated by gen_hw.py ({'cse_skew' if sharing else 'skew'}) from {path}: {M} rows x {L} lanes.",
            f"# Digit-skewed pipeline: chunks of W-1 then {SKEW_CH} trits, one chunk per clock; latency {Fmax}."]
    if sharing:
        head.append(f"# {npairs} shared signed lane pairs.")
    return "\n".join(head + prog.lines) + "\n"


if __name__ == "__main__":
    if len(sys.argv) != 3 or (sys.argv[2] not in ("tree", "csel", "cse", "wallace", "csew", "pipe", "pipe_lo", "pipe2", "pipe3", "pipe6", "cse_pipe3", "cse_pipe6", "deep", "cse_deep")
                              and sys.argv[2].rstrip("0123456789") not in ("skew", "cse_skew")):
        sys.exit(__doc__)
    if sys.argv[2].rstrip("0123456789") in ("skew", "cse_skew"):
        sk_mode = sys.argv[2]
        if sk_mode.rstrip("0123456789") != sk_mode:
            SKEW_CH = int(sk_mode[len(sk_mode.rstrip("0123456789")):])
        sys.stdout.write(generate_skew(sys.argv[1], sk_mode.startswith("cse_")))
    else:
        sys.stdout.write(generate(sys.argv[1], sys.argv[2]))
